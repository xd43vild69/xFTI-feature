"""AI recaptioning: turn worker output into captions ready to store.

The model returns a JSON object of fixed slots rather than prose (see
domain/caption_schema.py for why). This module is where that reply becomes a
caption: parsed into slots, assembled in a fixed order, then given the
normalisation and trigger word this project expects, so an AI caption ends up
indistinguishable in shape from a hand-written one.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from feature_pipeline.application.caption_service import (
    inject_trigger_word,
    strip_trigger_word,
)
from feature_pipeline.domain.caption_schema import (
    CaptionMode,
    CaptionSchemaError,
    add_instruction_for,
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

    kind: str  # "loaded" | "caption" | "unchanged" | "error" | "failed"
    sample_id: str = ""
    caption: str = ""
    message: str = ""
    device: str = ""
    seconds: float = 0.0


# How a recaption treats the caption an image already has.
RecaptionMethod = Literal["scratch", "add", "revise"]

# What caption_history records for each, so "Deshacer caption" covers all three and the
# history says which one wrote a caption.
HISTORY_SOURCE: dict[RecaptionMethod, str] = {
    "scratch": "recaption",
    "add": "recaption_add",
    "revise": "revise",
}


def merge_addition(existing: str, addition: str) -> str:
    """The phrases of `addition` that `existing` does not already say, joined by commas.

    A model asked to cover only what is missing still repeats itself now and then; a
    phrase already present in the caption (any casing) is dropped so the caption does not
    say the same thing twice. Empty when nothing is new, which the caller reports as an
    unchanged caption rather than writing the same text back.
    """
    have = existing.lower()
    kept: list[str] = []
    for phrase in addition.split(","):
        phrase = phrase.strip(" .")
        if phrase and phrase.lower() not in have and phrase.lower() not in (k.lower() for k in kept):
            kept.append(phrase)
    return ", ".join(kept)


def recaption_samples(
    samples: list[DatasetSample],
    trigger_word: str,
    mode: CaptionMode = "subject",
    method: RecaptionMethod = "scratch",
) -> Iterator[RecaptionProgress]:
    """Recaption `samples` under `mode`, yielding progress as each image comes back.

    `method` decides what happens to the caption an image already has. `scratch` ignores
    it and writes a new one. `add` shows the model the current caption (trigger word
    removed), asks only for what it leaves out, and appends that to the end. `revise`
    shows the same and asks the model to correct only what the picture contradicts. A
    sample with no caption is captioned from scratch under any method.

    Yields rather than returns because a batch is slow enough (a few seconds of
    model load plus roughly two seconds per image) that the UI needs to show
    movement instead of freezing.
    """
    if not samples:
        return

    by_path = {sample.image_path: sample for sample in samples}
    existing = {
        sample.sample_id: strip_trigger_word(sample.caption, trigger_word).strip(" ,")
        for sample in samples
    }

    kwargs: dict = {}
    if method != "scratch":
        build = add_instruction_for if method == "add" else revise_instruction_for
        instructions = {
            path: build(mode, existing[sample.sample_id])
            for path, sample in by_path.items()
            if existing[sample.sample_id]
        }
        if instructions:
            kwargs["instructions"] = instructions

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

            current = existing[sample.sample_id]
            if method == "add" and current:
                # Joined after parsing and before the trigger goes in, like every other
                # path: the trigger is injected once, onto the whole caption.
                addition = merge_addition(current, caption)
                if not addition:
                    yield RecaptionProgress(
                        kind="unchanged", sample_id=sample.sample_id,
                        message="Nada nuevo que añadir.",
                    )
                    continue
                caption = f"{current}, {addition}"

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
