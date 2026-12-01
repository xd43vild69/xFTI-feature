"""Reading image_loss.csv and ranking the images the model is not fitting.

The ranking is only worth having if it does not cry wolf: a noisy draw must not flag an
image, an image that is catching up must not be flagged however high it starts, and the
trend of the whole run — every image's loss falls — must not read as every image being
bad. These tests build runs where the answer is known and check that the normalization
recovers it.
"""

import random

from feature_pipeline.domain.image_loss import (
    IMAGE_LOSS_COLUMNS,
    ImageLossRecord,
    image_key,
    parse_rows,
    stuck_names,
    summarize,
)


def make_run(*, images=12, epochs=10, bad=(), catching_up=(), seed=1):
    """A run where loss falls with epochs and with lower sigma; `bad` images sit at 3x."""
    rng = random.Random(seed)
    records = []
    step = 0
    for epoch in range(1, epochs + 1):
        for i in range(images):
            name = f"img_{i:02d}"
            sigma = rng.uniform(0.05, 0.95)
            base = (1.0 / epoch**0.3) * (0.5 + sigma)
            factor = 1.0
            if name in bad:
                factor = 3.0
            elif name in catching_up:
                factor = 3.0 - 2.0 * (epoch - 1) / (epochs - 1)
            loss = base * factor * rng.uniform(0.9, 1.1)
            step += 1
            records.append(ImageLossRecord(step, epoch, name, sigma, loss))
    return records


def by_name(summary):
    return {e.name: e for e in summary.entries}


# ── parsing ─────────────────────────────────────────────────────────────────

def test_columns_are_located_by_header_name():
    header = ["loss", "name", "epoch", "step", "sigma"]
    records = parse_rows([header, ["0.5", "a", "2", "10", "0.3"]])

    assert records == [ImageLossRecord(10, 2, "a", 0.3, 0.5)]


def test_a_log_with_no_header_falls_back_to_writer_order():
    records = parse_rows([["10", "2", "a", "0.3", "0.5"]])

    assert records[0].name == "a"
    assert records[0].loss == 0.5


def test_a_torn_last_row_and_nonfinite_values_are_skipped():
    rows = [list(IMAGE_LOSS_COLUMNS), ["1", "1", "a", "0.3", "0.5"],
            ["2", "1", "b", "0.3", "nan"], ["3", "1", "c", "0.3"], [""], ["4", "1", "", "0.3", "0.2"]]

    assert [r.name for r in parse_rows(rows)] == ["a"]


def test_a_flipped_variant_is_the_same_picture():
    assert image_key("img_001__flip") == "img_001"
    assert image_key("img_001") == "img_001"


# ── ranking ─────────────────────────────────────────────────────────────────

def test_an_empty_or_single_image_log_has_nothing_to_rank():
    assert summarize([]) is None
    assert summarize([ImageLossRecord(1, 1, "only", 0.5, 0.5)] * 5) is None


def test_a_persistently_hard_image_is_flagged_and_ranked_first():
    summary = summarize(make_run(bad={"img_03"}))

    entries = by_name(summary)
    assert entries["img_03"].verdict == "stuck"
    assert summary.entries[0].name == "img_03"
    assert summary.stuck_count == 1


def test_a_uniformly_falling_loss_flags_nothing():
    """Every image improves over the run; that is learning, not a problem."""
    summary = summarize(make_run())

    assert summary.stuck_count == 0


def test_an_image_that_is_catching_up_is_not_stuck():
    summary = summarize(make_run(catching_up={"img_05"}))

    assert by_name(summary)["img_05"].verdict == "healthy"
    assert by_name(summary)["img_05"].improvement > 0.1


def test_noise_level_alone_does_not_flag_an_image():
    """An image drawn at high sigma every time reads high in raw loss, but so do its
    peers at that sigma; relative to them it is ordinary."""
    records = make_run()
    shifted = [
        ImageLossRecord(r.step, r.epoch, r.name,
                        0.95 if r.name == "img_00" else r.sigma,
                        r.loss * (1.9 if r.name == "img_00" else 1.0))
        for r in records
    ]

    assert by_name(summarize(shifted))["img_00"].verdict != "stuck"


def test_too_few_epochs_is_insufficient_rather_than_a_verdict():
    summary = summarize(make_run(epochs=2, bad={"img_03"}))

    assert all(e.verdict == "insufficient" for e in summary.entries)
    assert all(e.robust_z is None for e in summary.entries)


def test_flipped_variants_fold_into_one_entry():
    records = make_run(images=6)
    records += [ImageLossRecord(r.step, r.epoch, r.name + "__flip", r.sigma, r.loss)
                for r in records if r.name == "img_00"]

    summary = summarize(records)

    assert summary.image_count == 6
    assert "img_00__flip" not in by_name(summary)


# ── noise and the cap ───────────────────────────────────────────────────────

def test_a_noisy_image_with_no_real_trend_is_not_called_improving():
    """Three epochs of wide scatter can differ between thirds by luck alone; the drop
    must clear the measurement's own noise, not just 10%."""
    records = []
    for epoch in range(1, 10):
        for i in range(10):
            loss = 1.0 * (0.9 + 0.2 * ((epoch * 7 + i) % 5) / 4)
            records.append(ImageLossRecord(epoch, epoch, f"img_{i}", 0.5, loss))
    wobble = [3.0, 2.0, 4.0, 1.5, 3.5, 2.2, 3.8, 1.8, 3.0]
    records = [r if r.name != "img_0" else
               ImageLossRecord(r.step, r.epoch, r.name, r.sigma, wobble[r.epoch - 1] * r.loss)
               for r in records]

    assert by_name(summarize(records))["img_0"].verdict == "stuck"


def test_flagging_is_capped_and_the_overflow_is_called_hard():
    """Four clearly bad images of twelve with a quarter cap: the worst three are stuck,
    the fourth is named hard rather than flagged."""
    bad = {"img_00", "img_01", "img_02", "img_03"}
    summary = summarize(make_run(bad=bad), z_threshold=1.5, max_stuck_share=0.25)

    verdicts = sorted(e.verdict for e in summary.entries if e.name in bad)
    assert verdicts == ["hard", "stuck", "stuck", "stuck"]
    assert summary.stuck_count == 3
    assert len(stuck_names(summary)) == 3


def test_when_most_of_a_dataset_is_bad_the_median_moves_and_nothing_is_flagged():
    """Relative ranking cannot see a problem the majority shares; that is by design,
    and why the cap exists for the opposite failure."""
    bad = {f"img_{i:02d}" for i in range(8)}

    assert summarize(make_run(bad=bad)).stuck_count == 0
