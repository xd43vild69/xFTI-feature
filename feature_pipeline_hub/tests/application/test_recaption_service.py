import json

from feature_pipeline.application import recaption_service
from feature_pipeline.domain.models import DatasetSample, ImageMetrics


def _sample(sample_id: str, image_path: str, caption: str = "old caption") -> DatasetSample:
    return DatasetSample(
        sample_id=sample_id,
        image_path=image_path,
        caption=caption,
        original_caption=caption,
        metrics=ImageMetrics(
            width=512, height=512, aspect_ratio=1.0, format="PNG", phash="abcd1234"
        ),
    )


def _subject_reply(**overrides) -> str:
    """What the worker hands back: the model's JSON object, verbatim."""
    slots = {
        "shot": "medium shot",
        "pose": "standing facing camera",
        "clothing": "black leather jacket",
        "background": "plain gray studio background",
        "lighting": "soft studio lighting",
        "tattoos_visible": False,
    }
    slots.update(overrides)
    return json.dumps(slots)


def _fake_runner(events):
    def run_recaption(image_paths, mode, environment=None, instructions=None):
        run_recaption.calls.append(
            {"paths": list(image_paths), "mode": mode, "instructions": instructions}
        )
        yield from events

    run_recaption.calls = []
    return run_recaption


def test_captions_are_matched_back_to_their_sample(monkeypatch):
    samples = [_sample("s1", "/data/a.png"), _sample("s2", "/data/b.png")]
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [
                {"event": "loaded", "device": "cuda", "seconds": 4.5},
                {
                    "event": "caption",
                    "path": "/data/b.png",
                    "caption": _subject_reply(),
                    "seconds": 2.0,
                },
            ]
        ),
    )

    results = list(recaption_service.recaption_samples(samples, trigger_word=""))

    assert [r.kind for r in results] == ["loaded", "caption"]
    assert results[1].sample_id == "s2"
    assert results[1].caption == (
        "medium shot, standing facing camera, black leather jacket, "
        "plain gray studio background, soft studio lighting"
    )


def test_trigger_word_is_injected_into_ai_captions(monkeypatch):
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [{"event": "caption", "path": "/data/a.png", "caption": _subject_reply()}]
        ),
    )

    results = list(
        recaption_service.recaption_samples([_sample("s1", "/data/a.png")], trigger_word="sks_style")
    )

    assert results[0].caption.startswith("sks_style, medium shot")


def test_trigger_word_is_not_duplicated(monkeypatch):
    # A trigger word that legitimately turns up inside a slot — the assembled
    # caption already carries it, so nothing gets prepended.
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [{"event": "caption", "path": "/data/a.png", "caption": _subject_reply()}]
        ),
    )

    results = list(
        recaption_service.recaption_samples([_sample("s1", "/data/a.png")], trigger_word="studio")
    )

    assert results[0].caption.startswith("medium shot")
    assert results[0].caption.count("studio") == 2  # the two slots, no prepended copy


def test_a_malformed_reply_is_reported_as_an_error_for_that_sample(monkeypatch):
    samples = [_sample("s1", "/data/a.png"), _sample("s2", "/data/b.png")]
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [
                {"event": "caption", "path": "/data/a.png", "caption": "Sure! Here you go."},
                {"event": "caption", "path": "/data/b.png", "caption": _subject_reply()},
            ]
        ),
    )

    results = list(recaption_service.recaption_samples(samples, trigger_word=""))

    # The bad one is reported and skipped — s1 keeps whatever caption it had —
    # while the rest of the batch still lands.
    assert [r.kind for r in results] == ["error", "caption"]
    assert results[0].sample_id == "s1"
    assert results[1].sample_id == "s2"


def test_scenery_mode_assembles_the_scenery_schema(monkeypatch):
    reply = json.dumps(
        {
            "perspective": "wide angle shot",
            "setting": "modern minimalist living room",
            "architecture": "exposed concrete walls and wooden ceiling beams",
            "objects": "low linen sofa, ceramic vase, floor lamp",
            "lighting": "soft morning light",
        }
    )
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner([{"event": "caption", "path": "/data/a.png", "caption": reply}]),
    )

    results = list(
        recaption_service.recaption_samples(
            [_sample("s1", "/data/a.png")], trigger_word="", mode="scenery"
        )
    )

    assert results[0].caption == (
        "wide angle shot, modern minimalist living room, "
        "exposed concrete walls and wooden ceiling beams, "
        "low linen sofa, ceramic vase, floor lamp, soft morning light"
    )


def test_location_mode_assembles_the_location_schema(monkeypatch):
    reply = json.dumps(
        {
            "time_of_day": "golden hour",
            "weather": "sunny",
            "lighting": "natural light",
            "perspective": "wide angle shot",
            "transient_objects": "people walking",
        }
    )
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner([{"event": "caption", "path": "/data/a.png", "caption": reply}]),
    )

    results = list(
        recaption_service.recaption_samples(
            [_sample("s1", "/data/a.png")], trigger_word="", mode="location"
        )
    )

    assert results[0].caption == (
        "golden hour, sunny, natural light, wide angle shot, people walking"
    )


def test_a_failed_image_is_reported_without_aborting_the_batch(monkeypatch):
    samples = [_sample("s1", "/data/a.png"), _sample("s2", "/data/b.png")]
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [
                {"event": "error", "path": "/data/a.png", "message": "OSError: broken image"},
                {"event": "caption", "path": "/data/b.png", "caption": _subject_reply()},
            ]
        ),
    )

    results = list(recaption_service.recaption_samples(samples, trigger_word=""))

    assert [r.kind for r in results] == ["error", "caption"]
    assert results[0].sample_id == "s1"
    assert "broken image" in results[0].message


def test_worker_failure_surfaces_as_a_failed_event(monkeypatch):
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner([{"event": "failed", "message": "exited with code 1"}]),
    )

    results = list(
        recaption_service.recaption_samples([_sample("s1", "/data/a.png")], trigger_word="")
    )

    assert results[0].kind == "failed"
    assert "exited with code 1" in results[0].message


def test_unknown_paths_are_ignored(monkeypatch):
    monkeypatch.setattr(
        recaption_service.recaption_runner,
        "run_recaption",
        _fake_runner(
            [{"event": "caption", "path": "/data/ghost.png", "caption": _subject_reply()}]
        ),
    )

    results = list(
        recaption_service.recaption_samples([_sample("s1", "/data/a.png")], trigger_word="")
    )

    assert results == []


def test_the_mode_reaches_the_runner(monkeypatch):
    runner = _fake_runner([])
    monkeypatch.setattr(recaption_service.recaption_runner, "run_recaption", runner)

    list(
        recaption_service.recaption_samples(
            [_sample("s1", "/data/a.png")], trigger_word="", mode="location"
        )
    )

    assert runner.calls[0]["mode"] == "location"
    assert runner.calls[0]["paths"] == ["/data/a.png"]


def test_an_empty_batch_never_starts_the_worker(monkeypatch):
    runner = _fake_runner([])
    monkeypatch.setattr(recaption_service.recaption_runner, "run_recaption", runner)

    assert list(recaption_service.recaption_samples([], trigger_word="")) == []
    assert runner.calls == []


def test_revise_sends_each_image_its_own_caption_without_the_trigger(monkeypatch):
    samples = [
        _sample("s1", "/data/a.png", caption="ohwx, standing in a red coat"),
        _sample("s2", "/data/b.png", caption=""),
    ]
    runner = _fake_runner([])
    monkeypatch.setattr(recaption_service.recaption_runner, "run_recaption", runner)

    list(recaption_service.recaption_samples(samples, "ohwx", method="revise"))

    sent = runner.calls[0]["instructions"]
    assert set(sent) == {"/data/a.png"}
    assert "standing in a red coat" in sent["/data/a.png"]
    assert "ohwx" not in sent["/data/a.png"]


def test_from_scratch_sends_no_per_image_prompts(monkeypatch):
    runner = _fake_runner([])
    monkeypatch.setattr(recaption_service.recaption_runner, "run_recaption", runner)

    list(recaption_service.recaption_samples([_sample("s1", "/data/a.png")], ""))

    assert runner.calls[0]["instructions"] is None


def _caption_event(path: str, reply: str) -> dict:
    return {"event": "caption", "path": path, "caption": reply, "seconds": 1.0}


def _run(monkeypatch, samples, events, method, trigger="ohwx"):
    runner = _fake_runner(events)
    monkeypatch.setattr(recaption_service.recaption_runner, "run_recaption", runner)
    results = list(recaption_service.recaption_samples(samples, trigger, method=method))
    return runner, [r for r in results if r.kind != "loaded"]


def test_from_scratch_replaces_the_old_caption_and_ignores_it(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx, an old caption")]

    runner, results = _run(
        monkeypatch, samples, [_caption_event("/data/a.png", _subject_reply())], "scratch"
    )

    assert runner.calls[0]["instructions"] is None
    assert results[0].caption.startswith("ohwx, medium shot")
    assert "old caption" not in results[0].caption


def test_add_sends_the_current_caption_and_appends_only_what_is_new(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx, medium shot, soft studio lighting")]
    reply = _subject_reply(
        shot="", lighting="", pose="standing facing camera", clothing="black leather jacket",
        background="",
    )

    runner, results = _run(monkeypatch, samples, [_caption_event("/data/a.png", reply)], "add")

    prompt = runner.calls[0]["instructions"]["/data/a.png"]
    assert "medium shot, soft studio lighting" in prompt and "ohwx" not in prompt
    assert results[0].kind == "caption"
    assert results[0].caption == (
        "ohwx, medium shot, soft studio lighting, standing facing camera, black leather jacket"
    )
    assert results[0].caption.count("ohwx") == 1


def test_add_drops_phrases_the_caption_already_says(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx, medium shot, standing facing camera")]
    reply = _subject_reply(
        shot="Medium shot", pose="standing facing camera", clothing="red coat",
        background="", lighting="",
    )

    _, results = _run(monkeypatch, samples, [_caption_event("/data/a.png", reply)], "add")

    assert results[0].caption == "ohwx, medium shot, standing facing camera, red coat"


def test_add_with_nothing_new_leaves_the_caption_alone(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx, medium shot")]
    reply = _subject_reply(
        shot="medium shot", pose="", clothing="", background="", lighting="",
    )

    _, results = _run(monkeypatch, samples, [_caption_event("/data/a.png", reply)], "add")

    assert [r.kind for r in results] == ["unchanged"]
    assert results[0].sample_id == "s1"


def test_add_on_an_image_with_no_caption_writes_one_from_scratch(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx")]

    runner, results = _run(
        monkeypatch, samples, [_caption_event("/data/a.png", _subject_reply())], "add"
    )

    assert runner.calls[0]["instructions"] is None
    assert results[0].caption.startswith("ohwx, medium shot")


def test_revise_still_replaces_with_the_models_corrected_caption(monkeypatch):
    samples = [_sample("s1", "/data/a.png", caption="ohwx, a blue coat")]

    runner, results = _run(
        monkeypatch, samples, [_caption_event("/data/a.png", _subject_reply())], "revise"
    )

    assert "a blue coat" in runner.calls[0]["instructions"]["/data/a.png"]
    assert results[0].caption.startswith("ohwx, medium shot")


def test_history_source_tells_the_three_methods_apart():
    assert recaption_service.HISTORY_SOURCE == {
        "scratch": "recaption", "add": "recaption_add", "revise": "revise",
    }


def test_merge_addition_keeps_new_phrases_in_order_and_skips_repeats():
    merged = recaption_service.merge_addition(
        "medium shot, red coat", "Red coat, plain background, plain background, soft light."
    )

    assert merged == "plain background, soft light"
    assert recaption_service.merge_addition("a, b", "A, B") == ""
