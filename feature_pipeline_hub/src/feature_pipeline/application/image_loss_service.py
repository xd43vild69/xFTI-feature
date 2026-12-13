"""Turning the trainer's image names back into the samples they came from.

`image_loss.csv` names each image by the stem of the file the trainer read, which is
the file `export_service._write_flat_dataset` wrote: the sample's own filename, or —
when two samples in a run share one — the stem with `__<first 8 of sample_id>` added.
That is deterministic, so no mapping needs to be stored; it is rebuilt here from the
samples themselves.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path

from feature_pipeline.domain.image_loss import ImageLossSummary
from feature_pipeline.domain.models import DatasetSample

_COLLISION_MARK = "__"


def locate_samples(
    names: Iterable[str], samples: Iterable[DatasetSample]
) -> dict[str, DatasetSample]:
    """Map trainer image names to samples; a name that matches nothing is left out.

    An exact stem wins over the collision form, and a collision-form name is only
    accepted when the sample id's prefix agrees, so two samples that share a filename
    are never confused with one another.
    """
    by_stem: dict[str, list[DatasetSample]] = {}
    for sample in samples:
        by_stem.setdefault(Path(sample.image_path).stem, []).append(sample)

    located: dict[str, DatasetSample] = {}
    for name in names:
        exact = by_stem.get(name, [])
        if len(exact) == 1:
            located[name] = exact[0]
            continue
        stem, mark, suffix = name.rpartition(_COLLISION_MARK)
        if mark:
            for candidate in by_stem.get(stem, []):
                if candidate.sample_id.startswith(suffix):
                    located[name] = candidate
                    break
        elif exact:
            # Several samples share this stem and the trainer's name carries no id:
            # it cannot be told which one was meant, so none is claimed.
            continue
    return located


def tiers_for(
    located: Mapping[str, DatasetSample], names: Iterable[str], tier: str = "bad"
) -> dict[str, str]:
    """sample_id -> tier, for the named images that could be located."""
    return {located[n].sample_id: tier for n in names if n in located}


def verdicts_by_sample(
    summary: ImageLossSummary, samples: Iterable[DatasetSample]
) -> dict[str, str]:
    """{sample_id: loss verdict} for every ranked image that maps back to a sample.

    Entries the ranking could not judge ("insufficient": too few epochs) are left out:
    "healthy" is a claim that the image was compared and kept up, and those were not.
    """
    located = locate_samples([entry.name for entry in summary.entries], samples)
    return {
        located[entry.name].sample_id: entry.verdict
        for entry in summary.entries
        if entry.name in located and entry.verdict != "insufficient"
    }
