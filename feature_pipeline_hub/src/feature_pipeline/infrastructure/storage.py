"""Local filesystem management: raw ingestion scanning and processed-dataset caching.

Writing curated output to `data/processed/` lands in Iteración 4 (Exportador).
"""

import os
import shutil
import tempfile
from pathlib import Path

from feature_pipeline.domain.naming import standardized_stem

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def data_dir() -> Path:
    """Base data folder (uploads live under `raw/`), overridable via FTI_DATA_DIR."""
    override = os.environ.get("FTI_DATA_DIR")
    return Path(override) if override else Path(__file__).resolve().parents[3] / "data"


def raw_data_dir() -> Path:
    """Folder where uploaded datasets are kept, overridable via FTI_DATA_DIR."""
    raw_dir = data_dir() / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir


def scan_raw_folder(folder_path: str) -> list[str]:
    """List image file paths found under a raw ingestion folder (non-recursive)."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"'{folder_path}' is not a valid directory")

    return sorted(
        str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def scan_caption_files(folder_path: str) -> list[str]:
    """List .txt caption file paths in a raw folder (non-recursive).

    The mirror of `scan_raw_folder`: ingestion only ever looks up captions from an
    image, so a .txt whose image is missing or has an unsupported extension is
    otherwise invisible. Returns an empty list for a folder that is gone, since
    this is used for reporting rather than ingestion.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        return []

    return sorted(str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt")


def read_caption_for_image(image_path: str) -> str:
    """Read the .txt caption accompanying an image, or return an empty string if missing."""
    caption_path = Path(image_path).with_suffix(".txt")
    if caption_path.exists():
        return caption_path.read_text(encoding="utf-8").strip()
    return ""


def write_caption_sidecar(image_path: str, caption: str, keep_backup: bool = True) -> str:
    """Write the .txt caption next to its image, backing up any previous one once.

    Written via a temp file and os.replace so an interrupted run never leaves a
    half-written caption. The first overwrite keeps the original as .txt.bak —
    subsequent ones don't, so the backup always holds the pre-AI caption. Mirrors
    what LoRAlab's recaption script does to the same folders.
    """
    caption_path = Path(image_path).with_suffix(".txt")
    backup_path = caption_path.with_suffix(".txt.bak")

    if keep_backup and caption_path.exists() and not backup_path.exists():
        shutil.copyfile(caption_path, backup_path)

    temp_path = caption_path.with_suffix(".txt.tmp")
    temp_path.write_text(caption, encoding="utf-8")
    os.replace(temp_path, caption_path)

    return str(caption_path)


def _available_stem(taken: set[str], stem: str) -> str:
    """A stem no file in the folder uses yet, suffixed `-1`, `-2`… on collision.

    A safety net rather than the normal path: `standardized_stem` combined with
    `next_standard_index` should already hand out a free name, but this still
    guards against a stray file — one dropped in by hand, or left over from before
    the standardized scheme — happening to occupy it.
    """
    if stem not in taken:
        return stem

    index = 1
    while f"{stem}-{index}" in taken:
        index += 1
    return f"{stem}-{index}"


def _pair_uploads(uploaded_files: list) -> tuple[list[tuple], list]:
    """Split uploads into (image, same-stem caption or None) pairs, plus orphan captions.

    Mirrors how ingestion looks up a caption: by stem, next to the image. A .txt
    with no image of that stem in the same batch has nothing to attach to, so it's
    kept aside and written under its own name rather than silently dropped. Multiple
    images sharing a stem (e.g. `photo.png` and `photo.jpg` dropped together) are all
    preserved in upload order rather than overwriting each other.
    """
    images: list[tuple[str, object]] = []
    captions: dict[str, object] = {}

    for uploaded_file in uploaded_files:
        path = Path(uploaded_file.name)
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append((path.stem, uploaded_file))
        elif path.suffix.lower() == ".txt":
            captions[path.stem] = uploaded_file

    used_stems: set[str] = set()
    pairs: list[tuple[object, object | None]] = []
    for stem, image in images:
        caption = captions.get(stem)
        if caption is not None:
            used_stems.add(stem)
        pairs.append((image, caption))

    orphan_captions = [cap for stem, cap in captions.items() if stem not in used_stems]
    return pairs, orphan_captions


def _write_standardized(
    uploaded_files: list, folder: Path, concept_name: str, start_index: int
) -> list[str]:
    """Write uploads as `<concept_slug>_NNNN.ext`, images numbered in upload order.

    A same-stem `.txt` uploaded alongside an image takes that image's new stem, so
    the pair still matches under `read_caption_for_image`'s by-stem lookup.
    """
    pairs, orphan_captions = _pair_uploads(uploaded_files)
    taken = {path.stem for path in folder.iterdir() if path.is_file()}
    written: list[str] = []
    index = start_index

    for image, caption in pairs:
        stem = _available_stem(taken, standardized_stem(concept_name, index))
        taken.add(stem)
        index += 1

        image_path = folder / f"{stem}{Path(image.name).suffix}"
        image_path.write_bytes(image.getbuffer())
        written.append(str(image_path))

        if caption is not None:
            (folder / f"{stem}.txt").write_bytes(caption.getbuffer())

    for caption in orphan_captions:
        stem = _available_stem(taken, Path(caption.name).stem)
        taken.add(stem)
        (folder / f"{stem}.txt").write_bytes(caption.getbuffer())

    return written


def save_uploaded_files(uploaded_files: list, concept_name: str, destination: str | None = None) -> str:
    """Save Streamlit UploadedFile objects to a folder, named `<concept_slug>_NNNN.ext`.

    Args:
        uploaded_files: List of streamlit.UploadedFile objects from st.file_uploader
        concept_name: The dataset's concept name, source of the standardized stem —
            every image lands under one naming scheme regardless of what it was
            called on the user's machine, which is what later lets a raw filename
            be traced back to its position in the dataset.
        destination: Target folder; defaults to a temporary one. Runs that must
            outlive the session pass a folder under `data/raw/`, since /tmp gets
            swept and would break previews of older ingestions.

    Returns:
        Path to the folder containing the uploaded files
    """
    if destination is None:
        folder = Path(tempfile.mkdtemp(prefix="fti_upload_"))
    else:
        folder = Path(destination)
        folder.mkdir(parents=True, exist_ok=True)

    _write_standardized(uploaded_files, folder, concept_name, start_index=1)
    return str(folder)


def append_uploaded_files(
    uploaded_files: list, folder: str, concept_name: str, start_index: int
) -> list[str]:
    """Save uploads into a folder that already holds files, and return what was written.

    Continues the standardized numbering from `start_index` — the caller works out
    what that is from the samples the run already has, since a dataset started
    before this naming scheme, or one mixed with files added outside the app,
    won't have a count that matches what's on disk.

    `save_uploaded_files` owns the folder it writes to, so a name collision there
    cannot happen. Adding to a curated run is the opposite case: overwriting would
    swap the bytes under a sample that is already captioned, measured and
    validated, while its stored metrics went on describing the old image — so a
    collision here still falls back to a `-1`, `-2`… suffix instead of replacing
    anything.
    """
    destination = Path(folder)
    destination.mkdir(parents=True, exist_ok=True)
    return _write_standardized(uploaded_files, destination, concept_name, start_index)


def copy_images_into(
    image_paths: list[str], destination: str, concept_name: str, start_index: int = 1
) -> list[tuple[str, str]]:
    """Copy image files into `destination`, renamed `<concept_slug>_NNNN.ext`.

    Returns (source_path, new_path) pairs in the order given. A source that is no
    longer on disk is skipped rather than raising, so cloning a dataset whose folder
    has partly disappeared still produces the images that survived.

    Captions are deliberately not copied: the caller owns them. A clone writes the
    caption the database holds — the edited one, possibly re-triggered — rather than
    whatever .txt happens to sit next to the source image.
    """
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    taken = {path.stem for path in folder.iterdir() if path.is_file()}

    copied: list[tuple[str, str]] = []
    index = start_index

    for source_path in image_paths:
        source = Path(source_path)
        if not source.is_file():
            continue

        stem = _available_stem(taken, standardized_stem(concept_name, index))
        taken.add(stem)
        index += 1

        target = folder / f"{stem}{source.suffix.lower()}"
        shutil.copy2(source, target)
        copied.append((source_path, str(target)))

    return copied


def run_upload_dir(run_id: str) -> str:
    """Per-run folder under `data/raw/` for files uploaded through the UI."""
    return str(raw_data_dir() / run_id)


def run_derived_dir(run_id: str) -> str:
    """Per-run folder for images the hub rewrote — rotated, downscaled, or both.

    A subfolder of `run_upload_dir` rather than a sibling, so `delete_run` already
    reclaims it: it wipes `data/raw/<run_id>/` whole. Keeping the copies here (rather
    than beside the originals) means a run ingested by path never has a file written
    into the user's own folder, whatever its source_kind.

    One file per sample at most: a derivation keeps the source's filename, so
    re-deriving overwrites rather than accumulating a copy per edit.
    """
    return str(Path(run_upload_dir(run_id)) / "derived")


def delete_managed_folder(folder_path: str) -> bool:
    """Delete a folder only if it lives under `data/raw/`.

    Guards against wiping a user's own source folder when deleting a run that was
    ingested by path rather than uploaded.
    """
    folder = Path(folder_path).resolve()
    raw_dir = raw_data_dir().resolve()

    if folder == raw_dir or raw_dir not in folder.parents or not folder.is_dir():
        return False

    shutil.rmtree(folder)
    return True


def training_runtime_dir() -> Path:
    """Root for the self-contained training environment (model, venv, datasets).

    Lives inside the project by default, gitignored — overridable via
    app settings or FTI_TRAINING_RUNTIME_DIR for machines that keep it on another disk.
    """
    from feature_pipeline.infrastructure.app_settings import resolve_training_runtime_dir

    return resolve_training_runtime_dir()


def training_dataset_dir(name: str) -> Path:
    """Where an exported dataset lives, ready for the training scripts to consume."""
    return training_runtime_dir() / "datasets" / name


def clear_training_dataset_dir(name: str) -> None:
    """Wipe a training dataset folder before a fresh export, if it exists.

    Guarded to only ever touch paths under training_runtime/datasets/ — this
    folder is entirely ours (unlike data/raw/, nothing external reads it), so a
    fresh export is free to remove whatever was there before, including a stale
    curation_report.json from a previous export of the same concept.
    """
    target = training_dataset_dir(name).resolve()
    datasets_root = (training_runtime_dir() / "datasets").resolve()

    if datasets_root not in target.parents:
        raise ValueError(f"Refusing to clear a path outside training_runtime/datasets/: {target}")

    if target.is_dir():
        shutil.rmtree(target)
