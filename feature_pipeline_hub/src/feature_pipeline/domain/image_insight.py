"""Putting the two per-image readings side by side.

`image_loss` says how hard an image was *to learn* in one training; `image_diversity` says how
*replaceable* it is inside the dataset. Alone, each is ambiguous: a hard image may be a rare
pose worth protecting or a mislabelled photo worth fixing, and an easy one may be essential or
one of five near-copies. Together they separate those cases:

* **protect** — hard to learn *and* unique. Nothing else shows this look and the model is
  still struggling with it: do not drop it, and consider adding more like it.
* **inspect** — hard to learn *but not unique*. Its siblings were learned and it was not, so
  what sets it apart is not its content: a caption that disagrees with the picture, a bad
  crop, an artefact. The first place to look for a problem.
* **spare** — easy to learn *and* redundant. Learned early and duplicated by others; the safest
  candidates to leave out if the set needs trimming.

Everything else is left unlabelled on purpose: most images are neither. Like both inputs it
points at where to look and decides nothing.

Pure: verdict strings in, a label per sample out.
"""

from collections.abc import Mapping
from typing import Literal

Insight = Literal["protect", "inspect", "spare"]

# image_loss.Verdict values that mean "the model has not caught up with its peers".
_HARD = frozenset({"stuck", "hard"})


def combine(
    diversity_verdicts: Mapping[str, str], loss_verdicts: Mapping[str, str]
) -> dict[str, Insight]:
    """Label the samples present in *both* readings; the rest cannot be crossed."""
    labels: dict[str, Insight] = {}
    for sample_id, diversity in diversity_verdicts.items():
        loss = loss_verdicts.get(sample_id)
        if loss is None:
            continue
        hard = loss in _HARD
        if hard and diversity == "unique":
            labels[sample_id] = "protect"
        elif hard and diversity != "unique":
            labels[sample_id] = "inspect"
        elif loss == "healthy" and diversity == "redundant":
            labels[sample_id] = "spare"
    return labels
