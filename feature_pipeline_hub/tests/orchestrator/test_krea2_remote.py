"""Remote training of Krea 2: the same pod pipeline as LTX 2.3, with its own trainer, repos and files."""

import json
import tarfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from feature_pipeline.application.remote_init import REMOTE_TRAINING_KREA2, run_init
from feature_pipeline.application.remote_preflight import check_training, load_config
from feature_pipeline.domain.remote_config import DEFAULT_REPOS, RemoteRunConfig
from feature_pipeline.infrastructure.remote_package import (
    CURATION_OVERRIDES,
    CURATION_REPORT,
    package_dataset,
    rename_curation_report,
)
from feature_pipeline.orchestrator import job
from feature_pipeline.pod.model_plan import plan
from tests.application.test_remote_init import RECIPIENT, Script, _answers, fake_run
from tests.fake_images import png_bytes
from tests.orchestrator.helpers import make_config, plain_encrypt

KREA_TRAINING = {"total_steps": 50, "activation_offload": False}


def _krea(tmp_path: Path, **training) -> RemoteRunConfig:
    data = make_config(tmp_path).model_dump()
    data["run"]["model"] = "krea2"
    data["huggingface"]["repos"] = []
    data["training"] = {**KREA_TRAINING, **training}
    return RemoteRunConfig.model_validate(data)


# config


def test_a_config_without_a_model_is_an_ltx_run_as_before(tmp_path):
    cfg = make_config(tmp_path)
    assert cfg.run.model == "ltx23"
    assert cfg.huggingface.repos == DEFAULT_REPOS["ltx23"]


def test_krea2_takes_its_own_single_repo(tmp_path):
    assert _krea(tmp_path).huggingface.repos == ["AcademiaSD/Krea-2-NF4-for-LoRA-Training"]


def test_a_repo_list_of_the_wrong_length_for_the_model_is_rejected(tmp_path):
    data = _krea(tmp_path).model_dump()
    data["huggingface"]["repos"] = DEFAULT_REPOS["ltx23"]
    with pytest.raises(ValidationError, match="krea2"):
        RemoteRunConfig.model_validate(data)


# job


def test_the_krea2_job_carries_krea2_settings_and_no_paths(tmp_path):
    j = job.build_job(_krea(tmp_path, lora_target="attn+ff", lora_rank=64, lora_alpha=64,
                            target_area=1280 * 1280), "d")
    assert j["model"] == "krea2"
    assert j["hf_repos"] == {"model": "AcademiaSD/Krea-2-NF4-for-LoRA-Training"}
    assert j["precache"]["target_area"] == 1280 * 1280
    assert j["train"]["lora_target"] == "attn+ff" and j["train"]["lora_rank"] == 64
    assert j["train"]["checkpoint_prefix"] == "t-001"
    assert "project_name" not in j["train"] and "low_vram_12gb" not in j["train"]
    for settings in (j["precache"], j["train"]):
        assert not {"model_id", "dataset_path", "cache_dir", "output_dir"} & set(settings)


def test_the_ltx_job_names_its_model_too(tmp_path):
    assert job.build_job(make_config(tmp_path), "d")["model"] == "ltx23"


# preflight


def test_preflight_validates_training_against_the_krea2_config(tmp_path):
    checks = check_training(_krea(tmp_path))
    assert all(c.status != "fail" for c in checks)
    assert "valid Krea 2 config" in checks[0].message


def test_an_ltx_only_key_is_not_a_valid_krea2_config(tmp_path):
    checks = check_training(_krea(tmp_path, project_name="x"))
    assert checks[0].status == "fail" and "Krea 2" in checks[0].message


def test_krea2_activation_offload_left_on_fails_like_ltx(tmp_path):
    data = _krea(tmp_path).model_dump()
    data["training"] = {"total_steps": 50}  # TrainingConfig defaults activation_offload to True
    checks = check_training(RemoteRunConfig.model_validate(data))
    assert [c.id for c in checks if c.status == "fail"] == ["training.vram_flags"]


# pod download plan


def test_krea2_downloads_everything_but_the_transformer_first_then_only_the_transformer():
    stage1, stage2 = plan("krea2", {"model": "org/krea"})
    assert [(d.repo, d.allow) for d in stage1] == [("org/krea", None)]
    assert {"weights/*", "LoRAs/*"} <= set(stage1[0].ignore)
    assert [(d.repo, d.allow) for d in stage2] == [("org/krea", ["weights/*"])]


def test_ltx_plan_is_unchanged():
    stage1, stage2 = plan("ltx23", {"base": "b", "nf4": "n"})
    assert [d.repo for d in stage1] == ["b", "n"] and [d.repo for d in stage2] == ["b", "n"]


# curation files


def _curated(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    for name in ("maria_01", "maria_02", "excluded"):
        (root / f"{name}.png").write_bytes(png_bytes())
        (root / f"{name}.txt").write_text("c")
    (root / CURATION_REPORT).write_text(json.dumps({
        "images": {
            "maria_01": {"score": 1.0, "file": "maria_01.png", "path": "/home/someone/maria_01.png"},
            "maria_02": {"score": 0.0, "file": "maria_02.png"},
            "excluded": {"score": 0.0, "file": "excluded.png"},
        },
        "auto_threshold": 0.5, "mode": "face", "weights": {"priority": 1.5, "good": 1.0, "bad": 0.5},
        "baselines": ["maria_01.png"], "scanner_note": "Maria, from the trip",
    }))
    (root / CURATION_OVERRIDES).write_text(json.dumps({"threshold": 0.4, "groups": {"maria_02": "good"}}))
    return root


def _archive_json(archive: Path, name: str) -> dict:
    with tarfile.open(archive) as t:
        member = t.extractfile(name)
        assert member is not None
        return json.loads(member.read())


def test_curation_files_travel_renamed_and_stripped_when_asked(tmp_path):
    root = _curated(tmp_path)
    pkg = package_dataset(root, ["excluded.png"], "age1x", tmp_path / "ds.tar", encryptor=plain_encrypt,
                          include_curation=True)
    opaque = {Path(v).stem: Path(k).stem for k, v in pkg.names.items() if k.endswith(".png")}
    report = _archive_json(pkg.archive, CURATION_REPORT)
    assert set(report["images"]) == {opaque["maria_01"], opaque["maria_02"]}
    assert report["images"][opaque["maria_01"]] == {"score": 1.0, "file": f"{opaque['maria_01']}.png"}
    assert report["baselines"] == [f"{opaque['maria_01']}.png"]
    assert report["weights"]["bad"] == 0.5
    text = json.dumps(report) + json.dumps(_archive_json(pkg.archive, CURATION_OVERRIDES))
    assert "maria" not in text and "someone" not in text and "trip" not in text
    assert _archive_json(pkg.archive, CURATION_OVERRIDES) == {"threshold": 0.4, "groups": {opaque["maria_02"]: "good"}}


def test_curation_files_stay_home_by_default(tmp_path):
    pkg = package_dataset(_curated(tmp_path), [], "age1x", tmp_path / "ds.tar", encryptor=plain_encrypt)
    with tarfile.open(pkg.archive) as t:
        assert CURATION_REPORT not in t.getnames()


def test_a_renamed_report_resolves_the_same_groups_in_the_trainer():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))
    from krea2.curation import load_weights  # noqa: E402

    report = {"images": {"a": {"score": 1.0, "file": "a.png"}, "b": {"score": 0.0, "file": "b.png"}},
              "auto_threshold": 0.5, "mode": "face", "baselines": ["a.png"]}
    renamed = rename_curation_report(report, {"a": "00001", "b": "00002"}, {"a.png": "00001.png", "b.png": "00002.png"})
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        Path(d, CURATION_REPORT).write_text(json.dumps(renamed))
        weights, _ = load_weights(d, ["00001", "00002"])
    assert weights == {"00001": 1.5, "00002": 0.5}


# init


def test_init_with_krea2_writes_the_krea2_template(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    target = tmp_path / "remote.toml"
    run_init(Script(_answers(tmp_path)), target, which=lambda _: "/x", run=fake_run, advanced=True, model="krea2")
    config = load_config(target)
    assert config.run.model == "krea2"
    assert config.huggingface.repos == DEFAULT_REPOS["krea2"]
    assert config.training == {"total_steps": 50, **REMOTE_TRAINING_KREA2}
    assert all(c.status != "fail" for c in check_training(config))
    assert RECIPIENT in target.read_text()
