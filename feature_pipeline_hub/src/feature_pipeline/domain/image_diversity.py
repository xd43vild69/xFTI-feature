"""How much each image of a dataset adds that the others do not already carry.

Two views of one question, from a vector per image (the vision tower's reading of its
content — pose, shot, scene, clothing, light — see workers/image_embed_worker.py):

* **Redundancy.** An image with a near twin in the set teaches the LoRA the same thing
  twice; the twin's loss falls together with its own, and the pair is over-weighted in
  every epoch. Near-duplicate *groups* make that visible: keep one, or caption the pair
  differently.
* **Coverage.** An image whose closest neighbour is far away is the only one showing its
  angle, background or lighting. Dropping it would shrink what the model can be asked for.

They are one number read from both ends — the similarity to the nearest *other* image.
(Facility-location coverage, the usual formalisation, reduces to exactly this when every
image covers itself fully, so there is no reason to dress it up.)

Raw cosine between these vectors lives in a narrow band (about 0.77–0.95 here) because
every photo shares a large common component. Subtracting the dataset mean first spreads it
to roughly -0.35…0.62, where "very similar" means something. The group threshold was read
off three real datasets (30, 34 and 40 images) and checked by eye: the groups it forms are
images sharing one kind of shot (rear full-body, close-up portrait), which is what a LoRA
over-learns when it sees it many times per epoch. They are indicative — this says where
to look, never that an image is good or bad.

Pure: floats in, small frozen dataclasses out.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Centered-cosine similarity at or above which two images count as near-duplicates and
# are grouped. About two pairs per 30 images in the datasets above.
GROUP_THRESHOLD = 0.5
# Redundant / unique are judged against the dataset itself, because how similar "similar"
# is depends on the set: a shoot with one background has a nearest-neighbour median of
# ~0.65, a mixed one ~0.35. So an image is redundant when its nearest neighbour is among
# the closest QUANTILE of the set's, and unique when it is among the farthest — but only
# if that also clears an absolute bar, so a set with no twins at all flags no twins, and a
# set with no outliers flags no outliers.
EDGE_QUANTILE = 0.15
REDUNDANT_FLOOR = 0.45  # nearest neighbour at least this similar, whatever the quantile says
UNIQUE_CEILING = 0.45   # nearest neighbour at most this similar, whatever the quantile says
# Centering a handful of vectors says nothing: the mean is the whole signal.
MIN_IMAGES = 6

Verdict = Literal["redundant", "unique", "typical"]


@dataclass(frozen=True)
class ImageDiversity:
    sample_id: str
    nearest_id: str
    nearest_similarity: float
    verdict: Verdict
    # Index into DiversityReport.groups, or None for an image with no near twin.
    group: int | None


@dataclass(frozen=True)
class DiversityReport:
    images: list[ImageDiversity]
    # Near-duplicate groups, each a list of sample ids (always two or more).
    groups: list[list[str]]

    def by_id(self) -> dict[str, ImageDiversity]:
        return {image.sample_id: image for image in self.images}


def analyze(sample_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> DiversityReport | None:
    """Score every image, or None when there are too few (or unusable) vectors to say anything."""
    if len(sample_ids) != len(vectors) or len(sample_ids) < MIN_IMAGES:
        return None
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        return None

    centered = matrix - matrix.mean(axis=0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms < 1e-9):  # an image identical to the dataset mean has no direction
        return None
    centered /= norms
    similarity = centered @ centered.T
    np.fill_diagonal(similarity, -math.inf)
    nearest = similarity.argmax(axis=1)

    nn_values = similarity[np.arange(len(sample_ids)), nearest]
    redundant_at = max(REDUNDANT_FLOOR, float(np.quantile(nn_values, 1.0 - EDGE_QUANTILE)))
    unique_at = min(UNIQUE_CEILING, float(np.quantile(nn_values, EDGE_QUANTILE)))

    group_of = _group(similarity)
    groups: dict[int, list[str]] = {}
    for index, root in enumerate(group_of):
        if root is not None:
            groups.setdefault(root, []).append(sample_ids[index])
    ordered_roots = sorted(groups, key=lambda root: -len(groups[root]))
    position = {root: i for i, root in enumerate(ordered_roots)}

    images = []
    for index, sample_id in enumerate(sample_ids):
        root = group_of[index]
        nn_similarity = float(similarity[index, nearest[index]])
        images.append(
            ImageDiversity(
                sample_id=sample_id,
                nearest_id=sample_ids[int(nearest[index])],
                nearest_similarity=nn_similarity,
                verdict=_verdict(nn_similarity, redundant_at, unique_at),
                group=position[root] if root is not None else None,
            )
        )
    return DiversityReport(images=images, groups=[groups[root] for root in ordered_roots])


def _verdict(nearest_similarity: float, redundant_at: float, unique_at: float) -> Verdict:
    if nearest_similarity >= redundant_at:
        return "redundant"
    if nearest_similarity <= unique_at:
        return "unique"
    return "typical"


def _group(similarity: np.ndarray) -> list[int | None]:
    """Union-find over pairs at or above GROUP_THRESHOLD; singletons map to None."""
    count = similarity.shape[0]
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    rows, cols = np.where(np.triu(similarity, 1) >= GROUP_THRESHOLD)
    for a, b in zip(rows.tolist(), cols.tolist(), strict=True):
        parent[find(a)] = find(b)

    sizes: dict[int, int] = {}
    for node in range(count):
        sizes[find(node)] = sizes.get(find(node), 0) + 1
    return [find(node) if sizes[find(node)] > 1 else None for node in range(count)]
