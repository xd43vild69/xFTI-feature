import pytest
from pydantic import ValidationError

from feature_pipeline.domain import run_verdict as rv


def test_valid_verdict_round_trips_through_a_stored_dict():
    verdict = rv.RunVerdict(rating=4, best_step=900, tags=("rigid", "rigid", "flexible"), note="ok")
    assert verdict.tags == ("rigid", "flexible")
    assert rv.parse(verdict.model_dump(mode="json")) == verdict


@pytest.mark.parametrize("rating", [0, 6])
def test_rating_is_one_to_five(rating):
    with pytest.raises(ValidationError):
        rv.RunVerdict(rating=rating)


def test_unknown_tag_is_rejected():
    with pytest.raises(ValidationError):
        rv.RunVerdict(rating=3, tags=("sparkly",))


def test_parse_tolerates_empty_and_garbage():
    assert rv.parse({}) is None
    assert rv.parse({"rating": "lots"}) is None


def test_stars():
    assert rv.stars(rv.RunVerdict(rating=2)) == "★★☆☆☆"
