import pytest

from feature_pipeline.application import curation_flow as flow


def test_scope_defaults_to_the_selection_when_there_is_one_else_what_is_shown():
    assert flow.default_scope(3) == flow.SCOPE_SELECTED
    assert flow.default_scope(0) == flow.SCOPE_SHOWN


@pytest.mark.parametrize(
    ("current", "previous", "now", "expected"),
    [
        (flow.SCOPE_SHOWN, 0, 1, flow.SCOPE_SELECTED),  # first tick follows the selection
        (flow.SCOPE_ALL, 0, 1, flow.SCOPE_SELECTED),
        (flow.SCOPE_SELECTED, 2, 0, flow.SCOPE_SHOWN),  # clearing the last one steps back
        (flow.SCOPE_ALL, 2, 0, flow.SCOPE_ALL),  # a deliberate "all" is kept
        (flow.SCOPE_ALL, 2, 3, flow.SCOPE_ALL),  # ticking more does not override it
        (flow.SCOPE_SHOWN, 2, 3, flow.SCOPE_SHOWN),
        (flow.SCOPE_SELECTED, 0, 0, flow.SCOPE_SELECTED),
    ],
)
def test_scope_follows_the_selection_without_overriding_a_deliberate_choice(
    current, previous, now, expected
):
    assert flow.scope_after_selection_change(current, previous, now) == expected


def test_resolve_scope_picks_the_matching_group():
    selected, shown, everything = ["a"], ["a", "b"], ["a", "b", "c"]

    def pick(scope):
        return flow.resolve_scope(scope, selected=selected, shown=shown, everything=everything)

    assert pick(flow.SCOPE_SELECTED) == ["a"]
    assert pick(flow.SCOPE_SHOWN) == ["a", "b"]
    assert pick(flow.SCOPE_ALL) == ["a", "b", "c"]


def test_next_step_follows_the_order_a_dataset_is_cleaned():
    def step(**kw):
        counts = {"no_caption": 0, "oversized": 0, "duplicates": 0, "invalid": 0, **kw}
        return flow.next_step(**counts)

    assert step(no_caption=5, oversized=2, duplicates=3, invalid=1) == flow.NextStep(
        flow.STEP_CAPTION, 5
    )
    assert step(oversized=2, duplicates=3, invalid=1) == flow.NextStep(flow.STEP_NORMALIZE, 2)
    assert step(duplicates=3, invalid=1) == flow.NextStep(flow.STEP_DUPLICATES, 3)
    assert step(invalid=1) == flow.NextStep(flow.STEP_INVALID, 1)
    assert step() == flow.NextStep(flow.STEP_DONE)
