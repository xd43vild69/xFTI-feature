import json
import subprocess
from pathlib import Path

from feature_pipeline.pod.env_report import MARKER, evaluate, gather_env

GOOD = {"torch": "2.8.0", "torch_cuda": "12.8", "cuda_available": True, "capability": "120",
        "arch_list": ["sm_80", "sm_90", "sm_120"], "bnb_nf4": "ok", "ram_gb": 120.0,
        "disk_free_gb": 200.0, "shm_free_gb": 8.0}


def _ids(problems, level):
    return {p.id for p in problems if p.level == level}


def test_a_good_environment_has_no_problems():
    assert evaluate(GOOD, archive_bytes=50 * 10**6) == []


def test_torch_without_kernels_for_the_gpu_is_a_failure_that_names_both_sides():
    # cu126 builds stop at sm_90: the reason the local venv cannot be used on a 5090.
    info = {**GOOD, "torch": "2.14.1+cu126", "torch_cuda": "12.6", "arch_list": ["sm_80", "sm_86", "sm_90"]}
    problems = evaluate(info, archive_bytes=0)
    assert _ids(problems, "fail") == {"arch"}
    assert "sm_120" in problems[0].message and "2.14.1+cu126" in problems[0].message


def test_an_ada_card_runs_on_sm86_kernels_but_blackwell_does_not_run_on_hopper_ones():
    # Found by running the probe on the local 4070 Ti: its sm_89 is absent from the list.
    ada = {**GOOD, "capability": "89", "arch_list": ["sm_80", "sm_86", "sm_90"]}
    assert evaluate(ada, archive_bytes=0) == []
    blackwell = {**GOOD, "capability": "120", "arch_list": ["sm_80", "sm_90", "sm_100"]}
    assert _ids(evaluate(blackwell, archive_bytes=0), "fail") == {"arch"}


def test_ptx_for_the_capability_counts_as_usable():
    assert evaluate({**GOOD, "arch_list": ["sm_90", "compute_120"]}, archive_bytes=0) == []


def test_no_torch_or_no_cuda_stops_at_once():
    assert _ids(evaluate({"torch_error": "ModuleNotFoundError"}, archive_bytes=0), "fail") == {"torch"}
    assert _ids(evaluate({**GOOD, "cuda_available": False}, archive_bytes=0), "fail") == {"cuda"}


def test_nf4_kernel_error_is_a_failure():
    info = {**GOOD, "bnb_nf4": "error: RuntimeError: CUDA Setup failed"}
    assert _ids(evaluate(info, archive_bytes=0), "fail") == {"bitsandbytes"}


def test_shm_too_small_for_the_dataset_fails():
    assert _ids(evaluate({**GOOD, "shm_free_gb": 0.05}, archive_bytes=10**8), "fail") == {"shm"}


def test_disk_minimum_is_only_enforced_when_asked():
    assert evaluate({**GOOD, "disk_free_gb": 50}, archive_bytes=0) == []
    assert _ids(evaluate({**GOOD, "disk_free_gb": 50}, archive_bytes=0, min_free_disk_gb=150), "fail") == {"disk"}


def test_low_ram_is_a_warning_not_a_failure():
    assert _ids(evaluate({**GOOD, "ram_gb": 32.0}, archive_bytes=0), "warn") == {"ram"}


def test_gather_parses_the_probe_and_adds_host_numbers(tmp_path):
    payload = {"torch": "2.8.0", "cuda_available": True}
    run = lambda *a, **k: subprocess.CompletedProcess(a, 0, f"noise\n{MARKER}{json.dumps(payload)}\n", "")  # noqa: E731
    info = gather_env(tmp_path, tmp_path / "shm", python="py", run=run)
    assert info["torch"] == "2.8.0" and info["disk_free_gb"] > 0 and "shm_free_gb" in info


def test_gather_reports_a_broken_probe_instead_of_raising(tmp_path):
    silent = lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "boom")  # noqa: E731
    assert "torch_error" in gather_env(tmp_path, tmp_path / "shm", python="py", run=silent)

    def missing(*a, **k):
        raise FileNotFoundError

    assert gather_env(tmp_path, tmp_path / "shm", python="py", run=missing)["torch_error"] == "probe failed"


def test_ram_is_the_container_limit_not_the_hosts(tmp_path):
    from feature_pipeline.pod.env_report import available_ram_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       394813440 kB\n")  # ~376 GB host
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text(str(31 * 1024**3) + "\n")
    assert available_ram_gb(meminfo, cg) == 31.0


def test_ram_falls_back_to_the_host_when_nothing_limits_it(tmp_path):
    from feature_pipeline.pod.env_report import available_ram_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       33554432 kB\n")  # 32 GB
    cg = tmp_path / "cg"
    cg.mkdir()
    assert available_ram_gb(meminfo, cg) == 32.0  # no cgroup files
    (cg / "memory.max").write_text("max\n")
    assert available_ram_gb(meminfo, cg) == 32.0


def test_a_cgroup_v1_limit_is_read_and_its_unlimited_sentinel_ignored(tmp_path):
    from feature_pipeline.pod.env_report import available_ram_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       394813440 kB\n")
    cg = tmp_path / "cg"
    (cg / "memory").mkdir(parents=True)
    (cg / "memory/memory.limit_in_bytes").write_text(str(16 * 1024**3))
    assert available_ram_gb(meminfo, cg) == 16.0
    (cg / "memory/memory.limit_in_bytes").write_text("9223372036854771712")
    assert available_ram_gb(meminfo, cg) == 376.5


def test_ram_is_unknown_when_neither_source_can_be_read(tmp_path):
    from feature_pipeline.pod.env_report import available_ram_gb

    assert available_ram_gb(tmp_path / "nope", tmp_path / "nocg") is None


def test_too_little_ram_stops_a_run_that_trains_before_the_download():
    problems = evaluate({**GOOD, "ram_gb": 34.5}, archive_bytes=0, min_ram_gb=48)
    assert _ids(problems, "fail") == {"ram"} and not _ids(problems, "warn")


def test_ram_is_only_a_warning_when_no_minimum_is_asked():
    assert _ids(evaluate({**GOOD, "ram_gb": 34.5}, archive_bytes=0), "warn") == {"ram"}
    assert not _ids(evaluate({**GOOD, "ram_gb": 64.0}, archive_bytes=0, min_ram_gb=48), "fail")


def test_models_already_on_a_reused_pod_count_toward_the_disk_the_run_needs():
    # 200 GB disk, 104 GB of models from an earlier run: 90 GB are free, but nothing more has to be downloaded.
    reused = {**GOOD, "disk_free_gb": 90.0, "model_present_gb": 104.0}
    assert evaluate(reused, archive_bytes=0, min_free_disk_gb=140) == []
    # The same free space on a fresh pod, where everything still has to be downloaded, is a real shortage.
    fresh = {**GOOD, "disk_free_gb": 90.0, "model_present_gb": 0.0}
    problems = evaluate(fresh, archive_bytes=0, min_free_disk_gb=140)
    assert _ids(problems, "fail") == {"disk"} and "already here" in problems[0].message


def test_gather_reports_how_much_model_is_already_downloaded(tmp_path):
    silent = lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "")  # noqa: E731
    work = tmp_path / "work"
    (work / "model" / "sub").mkdir(parents=True)
    (work / "model" / "sub" / "w.bin").write_bytes(b"x" * 3_000_000)
    assert gather_env(work, tmp_path / "shm", python="py", run=silent)["model_present_gb"] == 0.0  # 3 MB
    (work / "model" / "big.bin").write_bytes(b"x" * 200_000_000)
    assert gather_env(work, tmp_path / "shm", python="py", run=silent)["model_present_gb"] == 0.2
    (tmp_path / "fresh").mkdir()  # a fresh pod: the work folder exists, there is no model folder yet
    assert gather_env(tmp_path / "fresh", tmp_path / "shm2", python="py", run=silent)["model_present_gb"] == 0.0
