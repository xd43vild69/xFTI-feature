"""Continuing an earlier LoRA on a new pod: the state comes back sealed, goes up again, and is checked."""

import json
from pathlib import Path

import pytest

from feature_pipeline.application.remote_preflight import check_resume
from feature_pipeline.infrastructure.remote_output import resume_state_files
from feature_pipeline.orchestrator.run import execute_run

from .helpers import Behavior, FakeRunpod, make_config, make_deps, safetensors_bytes

STATE = {
    "current_step.txt": b"40",
    "optimizer.pt": b"OPTIMIZER-MOMENTS",
    "resume_checkpoint/adapter_model.safetensors": safetensors_bytes(b"A" * 32),
    "resume_checkpoint/adapter_config.json": json.dumps({"r": 32}).encode(),
}


def _first_run(tmp_path, **output):
    cfg = make_config(tmp_path)
    if output:
        cfg = cfg.model_copy(update={"output": cfg.output.model_copy(update=output)})
    deps, _ = make_deps(tmp_path, FakeRunpod(), Behavior(resume_files=STATE))
    return execute_run(cfg, deps), cfg


def _second_config(tmp_path, first_cfg, resume_dir, **training):
    cfg = first_cfg.model_copy(update={
        "run": first_cfg.run.model_copy(update={"name": "t-002", "resume_from": str(resume_dir)}),
        "training": {**first_cfg.training, **training},
    })
    return cfg


def test_a_run_saves_the_state_needed_to_continue_it_beside_its_result(tmp_path):
    result, cfg = _first_run(tmp_path)
    resume = Path(cfg.output.dir) / "t-001.resume"
    assert result.ok and result.resume_dir == resume
    assert {p.relative_to(resume).as_posix(): p.read_bytes() for p in resume.rglob("*") if p.is_file()} == STATE


def test_saving_the_resume_state_can_be_turned_off(tmp_path):
    result, cfg = _first_run(tmp_path, keep_resume_state=False)
    assert result.ok and result.resume_dir is None
    assert not (Path(cfg.output.dir) / "t-001.resume").exists()


def test_a_later_run_finds_the_earlier_state_in_its_output_folder_before_training(tmp_path):
    _, first = _first_run(tmp_path)
    behavior = Behavior()
    cfg = _second_config(tmp_path, first, Path(first.output.dir) / "t-001.resume", total_steps=100)
    deps, _ = make_deps(tmp_path, FakeRunpod(), behavior)
    result = execute_run(cfg, deps)
    assert result.ok
    assert behavior.seen_at_train is not None and set(STATE) <= set(behavior.seen_at_train)


def test_a_resume_state_altered_in_transit_stops_the_run_before_any_training(tmp_path):
    _, first = _first_run(tmp_path)
    behavior = Behavior(tamper_resume_upload=True)
    cfg = _second_config(tmp_path, first, Path(first.output.dir) / "t-001.resume", total_steps=100)
    deps, _ = make_deps(tmp_path, FakeRunpod(), behavior)
    result = execute_run(cfg, deps)
    assert not result.ok
    assert behavior.seen_at_train is None  # the trainer never started


def test_the_state_the_pod_will_not_vouch_for_is_not_offered(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name, payload in STATE.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(payload)
    assert len(resume_state_files(out)) == 4
    (out / "current_step.txt").unlink()  # the marker is written last: without it the save did not finish
    assert resume_state_files(out) == []


# ── preflight ───────────────────────────────────────────────────────────────


def _state_dir(tmp_path, step=40, rank=32, skip=()):
    d = tmp_path / "state"
    for name, payload in STATE.items():
        if name in skip:
            continue
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        data = payload
        if name == "current_step.txt":
            data = str(step).encode()
        if name.endswith("adapter_config.json"):
            data = json.dumps({"r": rank}).encode()
        (d / name).write_bytes(data)
    return d


def _check(tmp_path, state, **training):
    base = make_config(tmp_path)
    cfg = base.model_copy(update={"run": base.run.model_copy(update={"resume_from": str(state)}),
                                  "training": {**base.training, **training}})
    return check_resume(cfg)


def test_no_resume_means_no_checks(tmp_path):
    assert check_resume(make_config(tmp_path)) == []


def test_a_consistent_resume_passes(tmp_path):
    checks = _check(tmp_path, _state_dir(tmp_path), total_steps=100)
    assert all(c.status != "fail" for c in checks) and any(c.id == "resume.state" for c in checks)


def test_resume_fails_when_there_is_nothing_left_to_train(tmp_path):
    ids = [c.id for c in _check(tmp_path, _state_dir(tmp_path, step=40), total_steps=40)]
    assert "resume.steps" in ids


def test_resume_fails_on_a_rank_the_trainer_would_silently_discard(tmp_path):
    ids = [c.id for c in _check(tmp_path, _state_dir(tmp_path, rank=16), total_steps=100)]
    assert "resume.rank" in ids


def test_resume_fails_on_an_incomplete_state(tmp_path):
    ids = [c.id for c in _check(tmp_path, _state_dir(tmp_path, skip=("optimizer.pt",)), total_steps=100)]
    assert ids == ["resume.files"]


ATTN = ["attn1.to_q", "attn2.to_out.0"]


@pytest.mark.parametrize(("targets", "only_attn", "accepted"), [
    (ATTN, False, False),
    (ATTN, True, True),
    ([*ATTN, "ff.net.0.proj", "ff.net.2"], False, True),
    ([*ATTN, "ff.net.0.proj", "ff.net.2"], True, False),
])
def test_a_resume_must_train_the_layers_the_saved_adapter_has(tmp_path, targets, only_attn, accepted):
    state = _state_dir(tmp_path)
    (state / "resume_checkpoint/adapter_config.json").write_text(json.dumps({"r": 32, "target_modules": targets}))
    checks = _check(tmp_path, state, total_steps=100, lora_only_attn=only_attn)
    assert ("resume.targets" in {c.id for c in checks if c.status == "fail"}) is not accepted
