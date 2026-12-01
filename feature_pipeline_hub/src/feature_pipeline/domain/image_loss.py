"""Reading image_loss.csv: which images the model is not learning.

The aggregate loss in `train_log.csv` says whether a run is learning; it cannot say
*which* images are holding it back. The trainer writes one row per image every time it is
trained on (`workers/krea2/metrics.py`, `ImageLossLog`), and this module turns those rows
into a ranking an operator can act on: this caption is probably wrong, this photo does not
belong.

Two things make a raw per-image loss misleading, and both are handled here:

**Noise level.** The same image reads several times higher at high sigma than at low
sigma, and each draw is random, so comparing raw losses compares luck. Each row is divided
by the median of its peers drawn at a similar sigma.

**Time.** Every image's loss falls as the run learns, so an image trained on in epoch 2
is not comparable with one from epoch 40. The peer median is therefore taken per
(epoch, sigma bin) — a *relative* loss near 1.0 means "as hard as its peers were at that
moment". An image is only worth flagging if it sits well above its peers across several
epochs, which is also why a single bad draw never flags anything.

What this deliberately does not do is call an image bad. A relative loss that stays high
means the model cannot fit that caption to that picture; the cause may be a wrong caption,
a mislabelled photo, or a perfectly good but rare pose that is simply hard. Telling those
apart is the operator's job, and the ranking exists to point at where to look.

Pure, in the same split as `checkpoint_log`: this knows the file's format, the
application layer opens it.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from feature_pipeline.domain.train_log import percentile

# Mirror of krea2.metrics.IMAGE_LOSS_COLUMNS. Duplicated rather than imported because
# `workers/` is not on the hub's sys.path; tests/workers/test_krea2_metrics.py pins the
# two copies together.
IMAGE_LOSS_COLUMNS = ("step", "epoch", "name", "sigma", "loss")

# With flip_x the trainer's cache holds `img_001` and `img_001__flip` as separate entries.
# They are one picture with one caption, so they are one row here.
FLIP_SUFFIX = "__flip"

# "hard" is an image that clears the stuck test but would take the flagged share past
# half the dataset. Flagging most of a dataset says the *run* is the problem — rank,
# learning rate, the data as a whole — not that most of it is mislabelled, so only the
# worst half is called stuck and the rest are named for what they are.
Verdict = Literal["stuck", "hard", "healthy", "insufficient"]

# Defaults, chosen so a small dataset is not flagged wholesale: robust z of 2 is roughly
# the top 2% of a normal population, and three epochs is the fewest that can show a trend.
DEFAULT_Z_THRESHOLD = 2.0
DEFAULT_MIN_EPOCHS = 3
DEFAULT_SIGMA_BINS = 4
# An image that is still closing the gap on its peers is not stuck, however high it sits.
# "Closing" means a drop bigger than both this fraction of where it started and the
# noise in the measurement itself (see _improved), so a lucky draw is not mistaken for
# progress and an unlucky one is not mistaken for a plateau.
DEFAULT_MIN_IMPROVEMENT = 0.10
# At most this share of the ranked images is ever called stuck.
MAX_STUCK_SHARE = 0.5
# A (epoch, sigma bin) cell with fewer rows than this has too few peers for its median to
# mean anything, and falls back to the whole run's median for that sigma bin.
_MIN_CELL_ROWS = 3

_MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class ImageLossRecord:
    """One image, trained on once."""

    step: int
    epoch: int
    name: str
    sigma: float
    loss: float


class ImageLossEntry(BaseModel):
    """One image's standing relative to the rest of the dataset."""

    model_config = ConfigDict(frozen=True)

    name: str
    # Epochs in which the image was trained on at least once.
    epochs_observed: int
    # Mean relative loss over the whole run, and over its last half.
    mean_relative: float
    recent_relative: float
    # How far above its peers it sits, in robust standard deviations. None until there
    # are enough epochs to say.
    robust_z: float | None
    # Fractional drop in relative loss from the first third of its observations to the
    # last third. Positive means it is catching up with its peers.
    improvement: float | None
    verdict: Verdict
    # (epoch, mean relative loss) — what the UI plots.
    relative_by_epoch: tuple[tuple[int, float], ...]


class ImageLossSummary(BaseModel):
    """The whole ranking, hardest image first."""

    model_config = ConfigDict(frozen=True)

    image_count: int
    epoch_count: int
    observation_count: int
    stuck_count: int
    z_threshold: float
    entries: tuple[ImageLossEntry, ...]


def image_key(name: str) -> str:
    """The picture a cache entry belongs to: a mirrored variant is its source image."""
    return name[: -len(FLIP_SUFFIX)] if name.endswith(FLIP_SUFFIX) else name


def _positional_columns(row: Sequence[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(IMAGE_LOSS_COLUMNS)}


def _parse_row(row: Sequence[str], columns: dict[str, int]) -> ImageLossRecord | None:
    try:
        step = int(float(row[columns["step"]]))
        epoch = int(float(row[columns["epoch"]]))
        name = row[columns["name"]].strip()
        sigma = float(row[columns["sigma"]])
        loss = float(row[columns["loss"]])
    except (KeyError, IndexError, ValueError):
        return None
    if not name or not math.isfinite(loss) or not math.isfinite(sigma) or loss < 0:
        return None
    return ImageLossRecord(step=step, epoch=epoch, name=name, sigma=sigma, loss=loss)


def parse_rows(rows: Iterable[Sequence[str]]) -> list[ImageLossRecord]:
    """Read CSV cells into records, skipping whatever cannot be read.

    Columns are located by header name with a positional fallback, and nothing raises —
    the same contract as `checkpoint_log.parse_rows`: the writer is expected to be killed.
    """
    columns: dict[str, int] | None = None
    records: list[ImageLossRecord] = []

    for row in rows:
        if not row or all(not cell.strip() for cell in row):
            continue

        if any(cell.strip().lower() == "step" for cell in row):
            columns = {name.strip().lower(): i for i, name in enumerate(row)}
            continue

        record = _parse_row(row, columns if columns is not None else _positional_columns(row))
        if record is not None:
            records.append(record)

    return records


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    result = percentile(ordered, 0.5)
    return result if result is not None else 0.0


def _bin_edges(sigmas: Sequence[float], bins: int) -> list[float]:
    """Upper edges of `bins - 1` quantile bins, so each holds a similar number of rows."""
    ordered = sorted(sigmas)
    edges: list[float] = []
    for i in range(1, bins):
        edge = percentile(ordered, i / bins)
        if edge is not None:
            edges.append(edge)
    return edges


def _bin_of(sigma: float, edges: Sequence[float]) -> int:
    for index, edge in enumerate(edges):
        if sigma <= edge:
            return index
    return len(edges)


def _relative_losses(
    records: Sequence[ImageLossRecord], bins: int
) -> list[float]:
    """Each row's loss divided by the median of its peers at the same epoch and sigma."""
    edges = _bin_edges([r.sigma for r in records], bins)
    binned = [_bin_of(r.sigma, edges) for r in records]

    by_cell: dict[tuple[int, int], list[float]] = defaultdict(list)
    by_bin: dict[int, list[float]] = defaultdict(list)
    for record, bin_index in zip(records, binned):
        by_cell[(record.epoch, bin_index)].append(record.loss)
        by_bin[bin_index].append(record.loss)

    bin_medians = {b: _median(v) for b, v in by_bin.items()}
    cell_medians = {
        cell: _median(v) for cell, v in by_cell.items() if len(v) >= _MIN_CELL_ROWS
    }

    relative: list[float] = []
    for record, bin_index in zip(records, binned):
        reference = cell_medians.get((record.epoch, bin_index), bin_medians[bin_index])
        relative.append(record.loss / reference if reference > 0 else 1.0)
    return relative


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _stdev_sq(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = _mean(values)
    return sum((v - center) ** 2 for v in values) / (len(values) - 1)


def _improved(values: Sequence[float], min_improvement: float) -> tuple[float, bool]:
    """(fractional drop, whether it is real) from the first third of an image's epochs
    to the last third.

    Real means the drop clears *both* the floor `min_improvement` of where it started
    and the standard error of the difference between the two thirds. A single epoch is
    one random noise draw per image, so two thirds of three epochs each can differ by
    chance alone; without the second condition a noisy image reads as improving and a
    steady one as flat depending on luck.
    """
    third = max(1, len(values) // 3)
    head, tail = values[:third], values[-third:]
    first, last = _mean(head), _mean(tail)
    drop = (first - last) / first if first > 0 else 0.0
    noise = math.sqrt(_stdev_sq(head) / len(head) + _stdev_sq(tail) / len(tail))
    return drop, (first - last) >= max(min_improvement * max(first, 0.0), noise)


def _robust_z(values: Sequence[float]) -> list[float]:
    """Distance from the population median in MAD-derived standard deviations.

    The median/MAD pair, not mean/stdev, because the images being looked for are exactly
    the outliers that would inflate a stdev and hide themselves.
    """
    center = _median(values)
    spread = _median([abs(v - center) for v in values]) * _MAD_TO_SIGMA
    if spread <= 0:
        return [0.0 for _ in values]
    return [(v - center) / spread for v in values]


def stuck_names(summary: ImageLossSummary) -> list[str]:
    """The images worth acting on, hardest first."""
    return [e.name for e in summary.entries if e.verdict == "stuck"]


def summarize(
    records: Sequence[ImageLossRecord],
    *,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_epochs: int = DEFAULT_MIN_EPOCHS,
    sigma_bins: int = DEFAULT_SIGMA_BINS,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    max_stuck_share: float = MAX_STUCK_SHARE,
) -> ImageLossSummary | None:
    """Rank the dataset by how badly the model is fitting each image.

    None when there is nothing to rank — an empty log, or one with a single image, where
    "relative to the others" has no meaning. Never raises.
    """
    if not records:
        return None

    relative = _relative_losses(records, max(1, sigma_bins))

    per_image: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record, value in zip(records, relative):
        per_image[image_key(record.name)][record.epoch].append(value)

    if len(per_image) < 2:
        return None

    # (epoch, mean relative loss) per image, in epoch order.
    series: dict[str, list[tuple[int, float]]] = {
        name: [(epoch, _mean(values)) for epoch, values in sorted(by_epoch.items())]
        for name, by_epoch in per_image.items()
    }

    # Score only the images with enough epochs; the rest are "insufficient" and take no
    # part in the population statistics either, so a half-observed image cannot move
    # the bar for the others.
    scored = [name for name, points in series.items() if len(points) >= min_epochs]
    recent: dict[str, float] = {}
    for name in scored:
        points = series[name]
        recent[name] = _mean([v for _, v in points[len(points) // 2:]])
    z_by_name = dict(zip(scored, _robust_z([recent[n] for n in scored]))) if scored else {}

    entries: list[ImageLossEntry] = []
    for name, points in series.items():
        values = [v for _, v in points]
        half = values[len(values) // 2:]
        z = z_by_name.get(name)

        improvement: float | None = None
        verdict: Verdict = "insufficient"
        if z is not None:
            improvement, improving = _improved(values, min_improvement)
            verdict = "stuck" if z >= z_threshold and not improving else "healthy"

        entries.append(ImageLossEntry(
            name=name,
            epochs_observed=len(points),
            mean_relative=_mean(values),
            recent_relative=_mean(half),
            robust_z=z,
            improvement=improvement,
            verdict=verdict,
            relative_by_epoch=tuple(points),
        ))

    # Scored images first, hardest on top; the unscored ones trail in name order.
    entries.sort(key=lambda e: (e.robust_z is None, -(e.robust_z or 0.0), e.name))

    # Only the worst of the stuck are called stuck: the list is already hardest-first.
    cap = max(1, int(len(scored) * max_stuck_share)) if scored else 0
    kept = 0
    for index, entry in enumerate(entries):
        if entry.verdict != "stuck":
            continue
        kept += 1
        if kept > cap:
            entries[index] = entry.model_copy(update={"verdict": "hard"})

    return ImageLossSummary(
        image_count=len(entries),
        epoch_count=len({r.epoch for r in records}),
        observation_count=len(records),
        stuck_count=sum(1 for e in entries if e.verdict == "stuck"),
        z_threshold=z_threshold,
        entries=tuple(entries),
    )
