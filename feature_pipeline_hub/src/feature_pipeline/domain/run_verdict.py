"""The operator's judgement of a finished training run.

Loss cannot say whether a LoRA looks like its subject, so the only ground truth about
which run (and which checkpoint) turned out well is a person's verdict after trying the
weights. Recording it is what lets the history answer "which step usually wins" and
"which settings work for a dataset this size" instead of guessing from loss curves.

A verdict is one rating, optionally the checkpoint that was best, tags from a closed
vocabulary (so they can be counted — free text cannot), and a note. Pure validation, no I/O.
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Closed on purpose: the point of a tag is that two runs can share it. Keys are stored;
# labels are for display.
TAGS: dict[str, str] = {
    "rigid": "Rígido (poca flexibilidad)",
    "weak_likeness": "Poco parecido",
    "copies_background": "Copia fondos o ropa",
    "artifacts": "Artefactos / quemado",
    "great_likeness": "Muy buen parecido",
    "flexible": "Flexible con prompts distintos",
}


class RunVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rating: int = Field(ge=1, le=5)
    # None = no checkpoint was worth keeping (distinct from "did not say").
    best_step: int | None = Field(default=None, ge=0)
    tags: tuple[str, ...] = ()
    note: str = Field(default="", max_length=1000)

    @field_validator("tags")
    @classmethod
    def _known_tags(cls, tags: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [tag for tag in tags if tag not in TAGS]
        if unknown:
            raise ValueError(f"unknown verdict tag(s): {', '.join(unknown)}")
        return tuple(dict.fromkeys(tags))  # de-duplicated, order kept


def parse(stored: dict) -> RunVerdict | None:
    """The verdict from a stored blob, or None if there is none or it cannot be read."""
    if not stored:
        return None
    try:
        return RunVerdict.model_validate(stored)
    except ValueError:
        return None


def stars(verdict: RunVerdict) -> str:
    return "★" * verdict.rating + "☆" * (5 - verdict.rating)
