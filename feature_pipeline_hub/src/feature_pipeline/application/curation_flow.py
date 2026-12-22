"""The decisions behind the curation screen's flow, kept apart from Streamlit.

Two questions the screen answers in several places and used to answer differently each
time: *which images does this action touch* (one scope for every batch verb, instead of a
selector inside each dialog), and *what should the operator do next* (the one primary
action, which follows the dataset's state instead of staying where it was left).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")

SCOPE_SELECTED = "selected"
SCOPE_SHOWN = "shown"
SCOPE_ALL = "all"
SCOPES = (SCOPE_SELECTED, SCOPE_SHOWN, SCOPE_ALL)

# What the next-step banner asks the screen to do. Plain strings: the screen branches on
# them, and they are what the tests pin.
STEP_CAPTION = "caption"
STEP_NORMALIZE = "normalize"
STEP_DUPLICATES = "duplicates"
STEP_INVALID = "invalid"
STEP_DONE = "done"


def default_scope(selected_count: int) -> str:
    """The scope to start from: the selection when there is one, otherwise what is on screen.

    Not "all": a batch verb with nothing deliberately chosen should reach what the
    operator is looking at, not silently every image in the dataset.
    """
    return SCOPE_SELECTED if selected_count else SCOPE_SHOWN


def scope_after_selection_change(current: str, previous_count: int, selected_count: int) -> str:
    """Follow the selection without overriding a choice the operator made on purpose.

    Ticking the first image moves the scope to the selection, and clearing the last one
    moves it back to what is shown. Any other change leaves their pick alone — including
    "all", which they chose and may keep while ticking boxes.
    """
    if previous_count == 0 and selected_count > 0:
        return SCOPE_SELECTED
    if previous_count > 0 and selected_count == 0 and current == SCOPE_SELECTED:
        return SCOPE_SHOWN
    return current


def resolve_scope(
    scope: str,
    *,
    selected: Sequence[T],
    shown: Sequence[T],
    everything: Sequence[T],
) -> list[T]:
    if scope == SCOPE_SELECTED:
        return list(selected)
    if scope == SCOPE_ALL:
        return list(everything)
    return list(shown)


@dataclass(frozen=True)
class NextStep:
    key: str
    count: int = 0


def next_step(*, no_caption: int, oversized: int, duplicates: int, invalid: int) -> NextStep:
    """The one thing most worth doing now, in the order a dataset gets cleaned.

    Captions first, because recaptioning reads the pixels and every later step is cheaper
    on text that exists; then size, which changes the pixels the other checks read; then
    the two that need a judgement rather than a batch — duplicates and invalid files.
    All four at zero means the curation pass is finished.
    """
    if no_caption:
        return NextStep(STEP_CAPTION, no_caption)
    if oversized:
        return NextStep(STEP_NORMALIZE, oversized)
    if duplicates:
        return NextStep(STEP_DUPLICATES, duplicates)
    if invalid:
        return NextStep(STEP_INVALID, invalid)
    return NextStep(STEP_DONE)
