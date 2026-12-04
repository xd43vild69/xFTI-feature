import numpy as np

from feature_pipeline.domain import image_diversity as idv


def _cloud(n: int, dim: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim)) + 5.0  # a big shared component, like real embeddings


def test_too_few_images_say_nothing():
    assert idv.analyze(["a", "b", "c"], _cloud(3).tolist()) is None


def test_mismatched_inputs_and_nan_say_nothing():
    vectors = _cloud(8)
    assert idv.analyze(["a"] * 7, vectors.tolist()) is None
    vectors[0, 0] = float("nan")
    assert idv.analyze([str(i) for i in range(8)], vectors.tolist()) is None


def test_a_near_twin_is_redundant_and_grouped():
    vectors = _cloud(10)
    vectors[7] = vectors[2] + np.random.default_rng(1).normal(scale=0.05, size=vectors.shape[1])
    ids = [f"s{i}" for i in range(10)]
    report = idv.analyze(ids, vectors.tolist())
    assert report is not None
    by_id = report.by_id()
    assert by_id["s2"].nearest_id == "s7" and by_id["s7"].nearest_id == "s2"
    assert by_id["s2"].verdict == by_id["s7"].verdict == "redundant"
    assert report.groups == [["s2", "s7"]] or report.groups == [["s7", "s2"]]
    assert by_id["s2"].group == by_id["s7"].group == 0
    assert all(by_id[i].group is None for i in ids if i not in ("s2", "s7"))


def test_an_outlier_is_unique():
    vectors = _cloud(12)
    vectors[5] = _cloud(1, seed=99)[0] * -1 + 12  # points elsewhere
    ids = [f"s{i}" for i in range(12)]
    report = idv.analyze(ids, vectors.tolist())
    assert report is not None
    assert report.by_id()["s5"].verdict == "unique"


def test_shared_offset_does_not_hide_differences():
    # Without centering these would all sit above 0.95 cosine and look redundant.
    report = idv.analyze([str(i) for i in range(10)], _cloud(10).tolist())
    assert report is not None
    assert not report.groups
    assert all(image.nearest_similarity < idv.REDUNDANT_FLOOR for image in report.images)


def test_groups_chain_through_union():
    base = _cloud(10)
    noise = np.random.default_rng(3).normal(scale=0.05, size=(3, base.shape[1]))
    base[1], base[2], base[3] = base[0] + noise[0], base[0] + noise[1], base[0] + noise[2]
    report = idv.analyze([f"s{i}" for i in range(10)], base.tolist())
    assert report is not None and len(report.groups) == 1 and len(report.groups[0]) == 4


def test_a_homogeneous_set_still_has_its_own_outliers():
    # Every image is a variation of one base, so all are similar in absolute terms; the
    # farthest ones are still the unique ones of *this* set.
    rng = np.random.default_rng(5)
    base = rng.normal(size=24) + 5
    vectors = base + rng.normal(scale=0.6, size=(20, 24))
    vectors[3] += rng.normal(scale=2.0, size=24)
    report = idv.analyze([str(i) for i in range(20)], vectors.tolist())
    assert report is not None
    assert report.by_id()["3"].verdict == "unique"


def test_verdicts_never_cover_more_than_the_edge_quantile_each_side():
    report = idv.analyze([str(i) for i in range(40)], _cloud(40, seed=7).tolist())
    assert report is not None
    flagged = sum(i.verdict != "typical" for i in report.images)
    assert flagged <= 2 * (idv.EDGE_QUANTILE * 40 + 1)
