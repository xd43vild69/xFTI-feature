"""Feature Store assembly, versioning, and snapshotting."""

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from feature_pipeline.application import image_service, quality_service
from feature_pipeline.application.caption_service import inject_trigger_word, swap_trigger_word
from feature_pipeline.application.image_service import compute_image_metrics
from feature_pipeline.domain.models import (
    ConceptGroup,
    DatasetManifest,
    DatasetSample,
    IngestionRun,
    SourceKind,
)
from feature_pipeline.domain.validators import validate_sample
from feature_pipeline.infrastructure import ingestion_repository as repo
from feature_pipeline.infrastructure.storage import (
    copy_images_into,
    read_caption_for_image,
    scan_raw_folder,
    write_caption_sidecar,
)


def build_sample(image_path: str, trigger_word: str) -> DatasetSample:
    """Turn one image on disk into a captioned, measured, validated sample."""
    original_caption = read_caption_for_image(image_path)
    caption = inject_trigger_word(original_caption, trigger_word)
    metrics = compute_image_metrics(image_path)

    sample = DatasetSample(
        sample_id=str(uuid.uuid4()),
        image_path=image_path,
        caption=caption,
        original_caption=original_caption,
        metrics=metrics,
    )
    errors = validate_sample(sample)
    sample.is_valid = not errors
    sample.validation_errors = errors
    return sample


def ingest_concept_from_folder(
    folder_path: str, concept_id: str, concept_name: str, trigger_word: str
) -> ConceptGroup:
    """Scan a raw folder, build a validated DatasetSample per image, and group them."""
    return ConceptGroup(
        concept_id=concept_id,
        concept_name=concept_name,
        trigger_word=trigger_word,
        samples=[build_sample(path, trigger_word) for path in scan_raw_folder(folder_path)],
    )


def create_ingestion_run(
    folder_path: str,
    concept_name: str,
    trigger_word: str,
    source_kind: SourceKind,
    run_id: str | None = None,
    concept_id: str | None = None,
) -> IngestionRun:
    """Ingest a folder into a standalone, identifiable run.

    Each call mints a fresh `run_id` so re-scanning a concept adds a run instead of
    overwriting the previous one.
    """
    run_id = run_id or str(uuid.uuid4())
    concept = ingest_concept_from_folder(
        folder_path=folder_path,
        concept_id=concept_id or str(uuid.uuid4()),
        concept_name=concept_name,
        trigger_word=trigger_word,
    )

    return IngestionRun(
        run_id=run_id,
        source_path=folder_path,
        source_kind=source_kind,
        concept=concept,
    )


def clone_ingestion_run(
    source: IngestionRun,
    destination: str,
    concept_name: str,
    trigger_word: str,
    run_id: str | None = None,
    concept_id: str | None = None,
    include_excluded: bool = False,
) -> IngestionRun:
    """Copy an existing run's images and captions into a new, fully independent run.

    The counterpart to `create_ingestion_run` for "start from what I already curated".
    Re-importing the source folder would lose every caption edit; pointing a second run
    at the same files would make the two datasets share pixels, so deleting one would
    gut the other. This copies the bytes into `destination` (a folder the new run owns)
    and takes the captions from the database rather than from the .txt sidecars, since
    those are only rewritten on export and can lag behind what the user last typed.

    What survives the copy and what doesn't:

    - Captions come from `caption` (the edited one), re-triggered when the clone takes a
      different trigger word, and become the clone's `original_caption` too — the clone
      is a fresh import, so "what it was imported with" is what it was cloned with.
    - `metrics` are copied verbatim rather than recomputed: the files are byte-identical,
      so pHash/dHash/colorhash/sharpness cannot have changed, and recomputing them would
      re-decode every image for no gain. Validation *is* re-run, because the rules may
      have moved since the source was imported.
    - Curation verdicts (duplicate/excluded/flagged) do not carry over. The clone is its
      own dataset and gets its own quality pass; inheriting a duplicate flag computed
      against a different set of samples would be a verdict about another dataset.
    - Excluded samples are left behind unless `include_excluded` is set, so a clone does
      not silently resurrect images the user rejected.
    """
    run_id = run_id or str(uuid.uuid4())
    old_trigger = source.concept.trigger_word

    originals = [s for s in source.concept.samples if include_excluded or not s.is_excluded]
    # Keyed by path, which is unique within a run — `append_images_to_run` is the only
    # way to add to one and it refuses a path the run already holds.
    new_path_by_source = dict(
        copy_images_into([s.image_path for s in originals], destination, concept_name)
    )

    samples: list[DatasetSample] = []
    for original in originals:
        new_path = new_path_by_source.get(original.image_path)
        if new_path is None:  # source file vanished; copy_images_into skipped it
            continue

        caption = swap_trigger_word(original.caption, old_trigger, trigger_word)
        write_caption_sidecar(new_path, caption, keep_backup=False)

        sample = DatasetSample(
            sample_id=str(uuid.uuid4()),
            image_path=new_path,
            caption=caption,
            original_caption=caption,
            metrics=original.metrics.model_copy(),
        )
        errors = validate_sample(sample)
        sample.is_valid = not errors
        sample.validation_errors = errors
        samples.append(sample)

    return IngestionRun(
        run_id=run_id,
        source_path=destination,
        source_kind="clone",
        concept=ConceptGroup(
            concept_id=concept_id or str(uuid.uuid4()),
            concept_name=concept_name,
            trigger_word=trigger_word,
            samples=samples,
        ),
    )


def append_images_to_run(
    run: IngestionRun,
    image_paths: list[str],
    duplicate_threshold: int = quality_service.DEFAULT_PHASH_THRESHOLD,
) -> list[DatasetSample]:
    """Add images to an already-curated run, in place, and return the ones added.

    The counterpart to `create_ingestion_run` for the "I forgot one" case. Re-scanning
    the concept would mint a whole new run, and with it new sample ids, discarding the
    exclusions, edited captions and duplicate verdicts the run already carries — so a
    single missing image would cost re-curating the dataset.

    Paths the run already holds are skipped rather than added twice, which keeps the
    operation safe to repeat with the same files.

    Each new image is compared against what the run already holds, including earlier
    images from this same batch, so an accidental re-upload arrives already flagged.
    That is O(new x existing); the quality step's O(n^2) sweep stays the authority on
    the dataset as a whole, and re-running it can still cluster these differently.
    """
    already_present = {_resolved(s.image_path) for s in run.concept.samples}
    added: list[DatasetSample] = []

    for image_path in image_paths:
        if _resolved(image_path) in already_present:
            continue

        sample = build_sample(image_path, run.concept.trigger_word)
        sample.is_duplicate = any(
            quality_service.perceptual_distance(sample, other) <= duplicate_threshold
            for other in run.concept.samples
            if not other.is_excluded
        )

        run.concept.samples.append(sample)
        already_present.add(_resolved(image_path))
        added.append(sample)

    return added


def revalidate_samples(samples: list[DatasetSample]) -> int:
    """Recompute is_valid/validation_errors in place, and return how many changed.

    Validation runs once, at ingestion, and its verdict is what's stored — so a
    sample imported before a validation rule changed keeps the old rule's verdict
    until this runs. Meant as a one-off correction after a rule change, not
    something called on every render.
    """
    changed = 0
    for sample in samples:
        errors = validate_sample(sample)
        is_valid = not errors
        if is_valid != sample.is_valid or errors != sample.validation_errors:
            sample.is_valid = is_valid
            sample.validation_errors = errors
            changed += 1
    return changed


def revalidate_all_runs(conn: sqlite3.Connection) -> int:
    """Re-check every sample of every stored run against the current validation rules.

    A one-off correction for a validation rule change: samples keep the verdict
    computed when they were imported, so a rule made stricter or looser afterward
    otherwise never reaches datasets that already existed. Returns how many
    samples' verdicts actually changed.
    """
    total_changed = 0
    for summary in repo.list_ingestion_runs(conn):
        run = repo.load_ingestion_run(conn, summary.run_id)
        if run is None:
            continue
        changed = revalidate_samples(run.concept.samples)
        if changed:
            repo.save_ingestion_run(conn, run)
            total_changed += changed
    return total_changed


def append_images(
    conn: sqlite3.Connection,
    run: IngestionRun,
    image_paths: list[str],
    duplicate_threshold: int = quality_service.DEFAULT_PHASH_THRESHOLD,
) -> list[DatasetSample]:
    """`append_images_to_run`, persisted: adds images to `run` in place and saves it.

    Image files must already exist on disk at `image_paths` (a caller that receives
    uploads or raw bytes is responsible for writing them first — this only assembles
    samples and persists the run).
    """
    added = append_images_to_run(run, image_paths, duplicate_threshold)
    if added:
        repo.save_ingestion_run(conn, run)
    return added


def oversized_samples(
    samples: list[DatasetSample], max_side: int = image_service.MAX_TRAINING_SIDE
) -> list[DatasetSample]:
    """Samples whose stored dimensions exceed `max_side` on their longest side.

    Read off the stored metrics rather than the files, so listing candidates costs
    nothing — the images are only opened once the user asks for the resize.
    """
    return [
        s
        for s in samples
        if image_service.is_oversized(s.metrics.width, s.metrics.height, max_side)
    ]


def recoverable_samples(samples: list[DatasetSample], max_side: int) -> list[DatasetSample]:
    """Samples an earlier normalization shrank below `max_side` that their original can refill.

    A sample normalized to 1024 is no longer "oversized" for 1280, but its original still holds
    the pixels: re-deriving it against `max_side` gives it back up to that limit. Only samples
    whose original is known qualify; one without it has nothing larger to go back to.
    """
    return [
        s
        for s in samples
        if s.derived_max_side is not None
        and s.derived_max_side < max_side
        and s.source_image_path
        and not image_service.is_oversized(s.metrics.width, s.metrics.height, max_side)
    ]


def default_normalize_side(samples: list[DatasetSample]) -> int:
    """The limit a run was last normalized to, or the 1024 baseline if it never was."""
    used = [s.derived_max_side for s in samples if s.derived_max_side in image_service.NORMALIZE_SIDES]
    return max(used) if used else image_service.MAX_TRAINING_SIDE


def normalization_candidates(
    samples: list[DatasetSample], max_side: int = image_service.MAX_TRAINING_SIDE
) -> list[DatasetSample]:
    """What normalizing to `max_side` would change: the oversized, then the recoverable."""
    return oversized_samples(samples, max_side) + recoverable_samples(samples, max_side)


@dataclass(frozen=True)
class DerivationOutcome:
    """Per-sample record of one rewrite (rotation, downscale, or both).

    `source_size` is the *original* file's dimensions, not the ones the sample
    carried going in — a second edit re-derives from that original, so reporting
    the intermediate size would describe a file that no longer exists anywhere.
    """

    sample_id: str
    filename: str
    source_size: tuple[int, int]
    new_size: tuple[int, int]
    rotation_degrees: int = 0
    error: str = ""


def _rederive(
    conn: sqlite3.Connection,
    sample: DatasetSample,
    destination_dir: str,
    *,
    rotation_degrees: int,
    max_side: int | None,
) -> DerivationOutcome:
    """Rebuild one sample's file from its original, and persist what changed.

    The single funnel for every hub-side pixel edit, and the reason a sample records
    where it came from: both callers pass the *absolute* transform (total rotation,
    final size limit) against `origin_path` rather than an increment against the
    current file. Three rotations and a downscale therefore cost one decode and one
    encode, not four of each — which on a JPEG is the difference between one
    generation of loss and four.

    The sample keeps its identity — same `sample_id`, same caption, same curation
    flags — and gains new pixels. Everything the file decides is recomputed:
    dimensions, aspect ratio, all three perceptual hashes and sharpness are functions
    of the pixels, so leaving them would have duplicate detection compare a stored
    hash of one image against a live hash of another. Note pHash and dHash are not
    rotation-invariant, so a rotated sample legitimately leaves its duplicate cluster.
    Validation re-runs too, since the resolution rule reads those dimensions.

    A file that fails to open or write is reported in its own outcome and left
    entirely alone, so one unreadable image never aborts a batch.
    """
    origin = sample.origin_path
    filename = Path(origin).name

    try:
        result = image_service.apply_transform(
            origin,
            destination_dir,
            rotation_degrees=rotation_degrees,
            max_side=max_side,
        )
        metrics = image_service.compute_image_metrics(result.output_path)
    except (OSError, ValueError) as exc:
        return DerivationOutcome(
            sample_id=sample.sample_id,
            filename=filename,
            source_size=(sample.metrics.width, sample.metrics.height),
            new_size=(sample.metrics.width, sample.metrics.height),
            rotation_degrees=sample.rotation_degrees,
            error=str(exc),
        )

    sample.image_path = result.output_path
    sample.metrics = metrics
    sample.rotation_degrees = rotation_degrees % 360
    # NULL means "no downscale in this derivation": an original that already fits the limit
    # (a recovered 1024 sample whose source is smaller than the new limit) records none.
    sample.derived_max_side = (
        max_side
        if max_side is not None and image_service.is_oversized(result.source_width, result.source_height, max_side)
        else None
    )
    # Only once the rewrite succeeded, and only if this is the first one: a sample
    # that came back to its original file (rotated full circle, never downscaled)
    # still needs to remember where that file is for the next edit.
    if result.rewritten and not sample.source_image_path:
        sample.source_image_path = origin

    errors = validate_sample(sample)
    sample.is_valid = not errors
    sample.validation_errors = errors
    repo.update_sample_image(conn, sample)

    return DerivationOutcome(
        sample_id=sample.sample_id,
        filename=filename,
        source_size=(result.source_width, result.source_height),
        new_size=(result.width, result.height),
        rotation_degrees=sample.rotation_degrees,
    )


def rotate_sample(
    conn: sqlite3.Connection,
    sample: DatasetSample,
    destination_dir: str,
    quarter_turns: int,
) -> DerivationOutcome:
    """Turn one sample by `quarter_turns` × 90° counter-clockwise (negative = clockwise).

    Applied as a new *total* rotation against the original file rather than as a turn
    of the current one, so the accumulated angle is the only thing that grows. The
    downscale the sample already had is carried over in the same pass — rotating a
    normalized image must not quietly restore it to full resolution.
    """
    return _rederive(
        conn,
        sample,
        destination_dir,
        rotation_degrees=sample.rotation_degrees + 90 * quarter_turns,
        max_side=sample.derived_max_side,
    )


def normalize_samples(
    conn: sqlite3.Connection,
    samples: list[DatasetSample],
    destination_dir: str,
    max_side: int = image_service.MAX_TRAINING_SIDE,
) -> list[DerivationOutcome]:
    """Bring samples to `max_side` on their longest side and repoint them at the copies.

    Oversized samples are downscaled; samples an earlier, tighter normalization shrank are
    re-derived from their original, which gives them back up to `max_side` (moving a run from
    1024 to 1280 must not leave it at 1024). Samples already at their best for `max_side` are
    skipped rather than re-encoded, and any rotation is preserved through the rewrite.

    Sharpness changes by construction: `compute_sharpness` reduces to a fixed 512px
    before measuring, and a 4000px source reaching that size through one Lanczos pass
    is not the same as reaching it through two. The ranking stays usable because it is
    only ever compared within a run — but a half-normalized run is a mixed population,
    which is the argument for normalizing all of them or none.
    """
    outcomes: list[DerivationOutcome] = []

    for sample in normalization_candidates(samples, max_side):
        outcomes.append(
            _rederive(
                conn,
                sample,
                destination_dir,
                rotation_degrees=sample.rotation_degrees,
                max_side=max_side,
            )
        )

    return outcomes


def _resolved(image_path: str) -> str:
    """Absolute, symlink-free form of a path, for comparing two references to a file."""
    return str(Path(image_path).resolve())


def compute_content_hash(samples: list[DatasetSample]) -> str:
    """Fingerprint of what a training run would actually see.

    Built from the (pHash, caption) pair of every active sample, sorted so the hash
    does not depend on scan order. That covers both ways a dataset stops being the
    same dataset — an image entering or leaving, and a caption being edited — while
    reading nothing back off disk. Two exports of visually identical but re-encoded
    files hash the same, which is the intended tolerance.
    """
    active = sorted(
        (s.metrics.phash, s.caption) for s in samples if not s.is_excluded
    )
    digest = hashlib.sha256()
    for phash, caption in active:
        digest.update(phash.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(caption.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def build_manifest(concept: ConceptGroup, version: str, dataset_name: str) -> DatasetManifest:
    """Assemble a comparable snapshot of a curated ConceptGroup.

    `dataset_name` is the export destination rather than the concept name: the same
    concept can be exported under different folder names, and the manifest records
    what was written where.
    """
    samples = concept.samples
    active = [s for s in samples if not s.is_excluded]

    return DatasetManifest(
        dataset_name=dataset_name,
        version=version,
        concept_name=concept.concept_name,
        trigger_word=concept.trigger_word,
        total_samples=len(active),
        # The stored flag, like the context bar uses — not a fresh O(n²) clustering.
        duplicate_count=sum(1 for s in active if s.is_duplicate),
        aspect_ratio_distribution=quality_service.aspect_ratio_distribution(samples),
        orientation_distribution=quality_service.orientation_distribution(samples),
        median_sharpness=quality_service.median_sharpness(samples),
        caption_word_stats=quality_service.caption_length_stats(samples),
        content_hash=compute_content_hash(samples),
    )


@dataclass(frozen=True)
class RenameResult:
    old_name: str
    old_trigger: str
    new_trigger: str
    captions_changed: int


def rename_dataset(conn: sqlite3.Connection, run_id: str, new_name: str) -> RenameResult:
    """Rename a dataset and keep its trigger word equal to the new name.

    The trigger word follows the name: the concept's `trigger_word` becomes the new
    name, and every caption carrying the old trigger is re-triggered with it, so the
    database never says one thing while the captions teach another. Raises ValueError,
    before changing anything, when another dataset already uses the new name as its
    trigger word — two datasets sharing a trigger would train into each other.

    Captions are rewritten with `swap_trigger_word`; the ones that already read right
    are not written at all. Files on disk (the exported folder and its sidecars) are
    the caller's, since they depend on the training runtime this layer does not know.
    """
    new_name = new_name.strip()
    run = repo.load_ingestion_run(conn, run_id)
    if run is None:
        raise ValueError(f"Unknown dataset run: {run_id}")

    collision = repo.find_trigger_word_collision(conn, run_id, new_name)
    if collision:
        raise ValueError(
            f"'{new_name}' ya es la palabra clave del dataset '{collision}'. "
            "Elige otro nombre."
        )

    old_name = run.concept.concept_name
    old_trigger = run.concept.trigger_word
    changed = 0
    if old_trigger != new_name:
        for sample in run.concept.samples:
            caption = swap_trigger_word(sample.caption, old_trigger, new_name)
            if caption != sample.caption:
                repo.update_sample_caption(conn, sample.sample_id, caption)
                changed += 1

    repo.rename_concept_and_run(conn, run_id, new_name)
    repo.update_run_trigger_word(conn, run_id, new_name)
    return RenameResult(old_name, old_trigger, new_name, changed)
