import json

from feature_pipeline.application import training_service


def _write_manifest(tmp_path, monkeypatch, config):
    monkeypatch.setenv("FTI_TRAINING_RUNTIME_DIR", str(tmp_path))
    cache = tmp_path / "cache" / "ds"
    cache.mkdir(parents=True)
    (cache / "cache_manifest.json").write_text(json.dumps({"version": 1, "config": config}))


def test_the_cached_resolution_is_read_from_the_manifest(tmp_path, monkeypatch):
    _write_manifest(tmp_path, monkeypatch, {"target_area": 512 * 512})

    assert training_service.cached_target_area("ds") == 512 * 512


def test_a_manifest_that_predates_the_resolution_key_reads_as_unknown(tmp_path, monkeypatch):
    _write_manifest(tmp_path, monkeypatch, {"multiple": 16})

    assert training_service.cached_target_area("ds") is None


def test_no_cache_or_a_broken_manifest_reads_as_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("FTI_TRAINING_RUNTIME_DIR", str(tmp_path))
    assert training_service.cached_target_area("ds") is None

    cache = tmp_path / "cache" / "ds"
    cache.mkdir(parents=True)
    (cache / "cache_manifest.json").write_text("{not json")
    assert training_service.cached_target_area("ds") is None


def test_an_ltx23_cache_reports_its_resolution_from_cache_info(tmp_path, monkeypatch):
    monkeypatch.setenv("FTI_TRAINING_RUNTIME_DIR", str(tmp_path))
    cache = tmp_path / "cached_data_ltx23" / "ds"
    cache.mkdir(parents=True)
    (cache / "cache_info.json").write_text(json.dumps({"target_area": 512 * 512}))

    assert training_service.cached_target_area("ds", "ltx23") == 512 * 512
    assert training_service.cached_target_area("ds") is None
