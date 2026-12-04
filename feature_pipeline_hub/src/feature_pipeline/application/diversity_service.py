"""Which images of a dataset are redundant and which are the only ones of their kind.

Glue between the vision-tower worker (embeds), the vector store (remembers) and
domain.image_diversity (judges). Only the images that will actually train are compared —
an excluded image costs nothing in the dataset, so it neither shadows nor is shadowed.
"""

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass

from feature_pipeline.domain import image_diversity
from feature_pipeline.domain.models import DatasetSample
from feature_pipeline.infrastructure import embedding_repository, image_embed_runner


@dataclass(frozen=True)
class EmbedProgress:
    kind: str  # "loaded" | "embedded" | "error" | "failed"
    sample_id: str = ""
    message: str = ""
    device: str = ""


def _key(sample: DatasetSample) -> str:
    return embedding_repository.content_key(
        phash=sample.metrics.phash,
        dhash=sample.metrics.dhash,
        width=sample.metrics.width,
        height=sample.metrics.height,
    )


def included(samples: list[DatasetSample]) -> list[DatasetSample]:
    return [s for s in samples if not s.is_excluded]


def missing_samples(conn: sqlite3.Connection, samples: list[DatasetSample]) -> list[DatasetSample]:
    """The included samples whose stored vector is absent or computed from other pixels."""
    pool = included(samples)
    current = embedding_repository.load_current(conn, {s.sample_id: _key(s) for s in pool})
    return [s for s in pool if s.sample_id not in current]


def embed_samples(
    conn: sqlite3.Connection, samples: list[DatasetSample]
) -> Iterator[EmbedProgress]:
    """Embed whatever is missing, storing each vector as it arrives."""
    todo = missing_samples(conn, samples)
    if not todo:
        return
    by_path = {s.image_path: s for s in todo}
    for event in image_embed_runner.run_embedding(list(by_path)):
        kind = event.get("event")
        if kind == "loaded":
            yield EmbedProgress("loaded", device=str(event.get("device", "")))
        elif kind == "embedding":
            sample = by_path.get(str(event.get("path", "")))
            vector = event.get("vector")
            if sample is not None and isinstance(vector, list):
                embedding_repository.save(conn, {sample.sample_id: (_key(sample), vector)})
                yield EmbedProgress("embedded", sample_id=sample.sample_id)
        elif kind == "error":
            sample = by_path.get(str(event.get("path", "")))
            yield EmbedProgress(
                "error", sample_id=sample.sample_id if sample else "", message=str(event.get("message", ""))
            )
        elif kind == "failed":
            yield EmbedProgress("failed", message=str(event.get("message", "")))


def diversity_report(
    conn: sqlite3.Connection, samples: list[DatasetSample]
) -> image_diversity.DiversityReport | None:
    """The report from stored vectors, or None if too few images have a current one."""
    pool = included(samples)
    current = embedding_repository.load_current(conn, {s.sample_id: _key(s) for s in pool})
    ready = [s for s in pool if s.sample_id in current]
    if len(ready) < image_diversity.MIN_IMAGES:
        return None
    return image_diversity.analyze([s.sample_id for s in ready], [current[s.sample_id] for s in ready])
