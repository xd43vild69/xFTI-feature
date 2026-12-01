"""AI recaptioning: turn worker output into captions ready to store.

The model returns a JSON object of fixed slots rather than prose (see
domain/caption_schema.py for why). This module is where that reply becomes a
caption: parsed into slots, assembled in a fixed order, then given the
normalisation and trigger word this project expects, so an AI caption ends up
indistinguishable in shape from a hand-written one.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from pydantic import ValidationError

from feature_pipeline.application.caption_service import (
    inject_trigger_word,
    strip_trigger_word,
)
from feature_pipeline.domain.caption_schema import (
    CaptionMode,
    CaptionSchemaError,
    assemble_caption,
    parse_slots,
    revise_instruction_for,
)
from feature_pipeline.domain.models import DatasetSample
from feature_pipeline.domain.worker_contracts import (
    CaptionEvent,
    ErrorEvent,
    FailedEvent,
    LoadedEvent,
    recaption_event_adapter,
)
from feature_pipeline.infrastructure import recaption_runner


@dataclass(frozen=True)
class RecaptionProgress:
    """One step of a batch: model loaded, an image captioned, or something failed."""

    kind: str  # "loaded" | "caption" | "error" | "failed"
    sample_id: str = ""
    caption: str = ""
    message: str = ""
    device: str = ""
    seconds: float = 0.0


def recaption_samples(
    samples: list[DatasetSample],
    trigger_word: str,
    mode: CaptionMode = "subject",
    revise: bool = False,
) -> Iterator[RecaptionProgress]:
    """Recaption `samples` under `mode`, yielding progress as each image comes back.

    With `revise`, each image is shown its current caption (trigger word removed) and
    asked to correct only what the picture contradicts, instead of writing a fresh one.
    A sample with no caption is captioned fresh.

    Yields rather than returns because a batch is slow enough (a few seconds of
    model load plus roughly two seconds per image) that the UI needs to show
    movement instead of freezing.
    """
    if not samples:
        return

    by_path = {sample.image_path: sample for sample in samples}

    kwargs: dict = {}
    if revise:
        revisions = {
            path: revise_instruction_for(mode, strip_trigger_word(sample.caption, trigger_word))
            for path, sample in by_path.items()
            if sample.caption.strip()
        }
        if revisions:
            kwargs["instructions"] = revisions

    for raw in recaption_runner.run_recaption(list(by_path), mode, **kwargs):
        # The runner is a dumb transport: it forwards every JSON object the worker
        # prints. Validating here is what turns that stream into the documented
        # protocol; anything that does not match it is worker noise and is dropped.
        try:
            event = recaption_event_adapter.validate_python(raw)
        except ValidationError:
            continue

        if isinstance(event, LoadedEvent):
            yield RecaptionProgress(kind="loaded", device=event.device, seconds=event.seconds)

        elif isinstance(event, CaptionEvent):
            sample = by_path.get(event.path)
            if sample is None:
                continue

            # Parse before injecting: inject_trigger_word normalises, and
            # normalize_caption's whitelist drops `{`, `}`, `:` and `"` — running it
            # first would shred the JSON this is trying to read.
            try:
                caption = assemble_caption(parse_slots(event.caption, mode))
            except CaptionSchemaError as exc:
                # Reported rather than salvaged, so the sample keeps the caption it
                # already had. Re-running the batch over just the failures is cheap;
                # a caption assembled from a misread reply would be indistinguishable
                # from a good one once it is in the dataset.
                yield RecaptionProgress(
                    kind="error", sample_id=sample.sample_id, message=str(exc)
                )
                continue

            yield RecaptionProgress(
                kind="caption",
                sample_id=sample.sample_id,
                caption=inject_trigger_word(caption, trigger_word),
                seconds=event.seconds,
            )

        elif isinstance(event, ErrorEvent):
            sample = by_path.get(event.path)
            yield RecaptionProgress(
                kind="error",
                sample_id=sample.sample_id if sample else "",
                message=event.message,
            )

        elif isinstance(event, FailedEvent):
            yield RecaptionProgress(kind="failed", message=event.message)
