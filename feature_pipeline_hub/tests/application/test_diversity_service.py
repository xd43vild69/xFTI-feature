import numpy as np
import pytest

from feature_pipeline.application import diversity_service
from feature_pipeline.domain.models import DatasetSample, ImageMetrics
from feature_pipeline.infrastructure import embedding_repository, image_embed_runner
from feature_pipeline.infrastructure.database import get_connection


@pytest.fixture
def conn(tmp_path):
    connection = get_connection(str(tmp_path / "t.db"))
    connection.execute("PRAGMA foreign_keys = OFF")
    yield connection
    connection.close()


def _sample(i, excluded=False):
    return DatasetSample(
        sample_id=f"s{i}", image_path=f"/img/{i}.png", caption="c", original_caption="c",
        metrics=ImageMetrics(width=64, height=64, aspect_ratio=1.0, format="PNG", phash=f"p{i}", dhash=f"d{i}"),
        is_excluded=excluded,
    )


def _events(samples):
    rng = np.random.default_rng(0)
    yield {"event": "loaded", "device": "cuda"}
    for s in samples:
        yield {"event": "embedding", "path": s.image_path, "vector": (rng.normal(size=16) + 4).tolist()}
    yield {"event": "done"}


def test_only_missing_included_samples_are_embedded_and_stored(conn, monkeypatch):
    samples = [_sample(i) for i in range(8)] + [_sample(8, excluded=True)]
    sent = []

    def fake(paths, environment=None):
        sent.append(list(paths))
        return _events([s for s in samples if s.image_path in paths])

    monkeypatch.setattr(image_embed_runner, "run_embedding", fake)
    first = list(diversity_service.embed_samples(conn, samples))
    assert sum(e.kind == "embedded" for e in first) == 8
    assert "/img/8.png" not in sent[0]

    # A second pass has nothing to do: the worker is not even launched.
    assert list(diversity_service.embed_samples(conn, samples)) == []
    assert len(sent) == 1
    assert diversity_service.diversity_report(conn, samples) is not None


def test_changed_pixels_are_re_embedded(conn, monkeypatch):
    samples = [_sample(i) for i in range(6)]
    embedding_repository.save(
        conn, {s.sample_id: (diversity_service._key(s), [1.0, 2.0]) for s in samples}
    )
    assert diversity_service.missing_samples(conn, samples) == []
    samples[2].metrics = samples[2].metrics.model_copy(update={"phash": "rotated"})
    assert [s.sample_id for s in diversity_service.missing_samples(conn, samples)] == ["s2"]


def test_too_few_vectors_gives_no_report(conn):
    assert diversity_service.diversity_report(conn, [_sample(i) for i in range(3)]) is None
