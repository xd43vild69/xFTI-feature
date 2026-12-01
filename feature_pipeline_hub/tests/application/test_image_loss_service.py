from feature_pipeline.application.image_loss_service import locate_samples, tiers_for
from feature_pipeline.domain.models import DatasetSample, ImageMetrics


def _sample(sample_id, path):
    return DatasetSample(
        sample_id=sample_id, image_path=path, caption="c", original_caption="c",
        metrics=ImageMetrics(width=1, height=1, aspect_ratio=1.0, format="PNG", phash="ab"),
    )


def test_a_name_resolves_to_the_sample_with_that_stem():
    a, b = _sample("aaaa1111", "/x/one.png"), _sample("bbbb2222", "/x/two.jpg")

    assert locate_samples(["two", "missing"], [a, b]) == {"two": b}


def test_the_collision_form_picks_the_sample_whose_id_matches():
    a = _sample("aaaa1111xx", "/run/a/img.png")
    b = _sample("bbbb2222xx", "/run/b/img.png")

    located = locate_samples(["img__bbbb2222"], [a, b])

    assert located == {"img__bbbb2222": b}


def test_an_ambiguous_plain_name_claims_nothing():
    a, b = _sample("aaaa1111", "/run/a/img.png"), _sample("bbbb2222", "/run/b/img.png")

    assert locate_samples(["img"], [a, b]) == {}


def test_tiers_cover_only_what_was_located():
    a = _sample("aaaa1111", "/x/one.png")
    located = locate_samples(["one", "ghost"], [a])

    assert tiers_for(located, ["one", "ghost"]) == {"aaaa1111": "bad"}
