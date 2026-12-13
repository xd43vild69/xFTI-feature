from feature_pipeline.domain import image_insight as ins


def test_the_three_crossings():
    diversity = {"a": "unique", "b": "typical", "c": "redundant", "d": "redundant", "e": "unique"}
    loss = {"a": "stuck", "b": "hard", "c": "healthy", "d": "stuck", "e": "healthy"}
    assert ins.combine(diversity, loss) == {
        "a": "protect", "b": "inspect", "c": "spare", "d": "inspect",
    }


def test_samples_missing_from_either_reading_are_not_labelled():
    assert ins.combine({"a": "unique", "x": "redundant"}, {"a": "hard", "y": "healthy"}) == {"a": "protect"}


def test_easy_and_typical_is_nothing_to_say():
    assert ins.combine({"a": "typical"}, {"a": "healthy"}) == {}
