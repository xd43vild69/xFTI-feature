import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from feature_pipeline.infrastructure.remote_output import (
    SealedOutput,
    receive_output,
    seal_outputs,
    select_output_files,
)
from feature_pipeline.infrastructure.remote_package import PackageError


@contextmanager
def plain_encrypt(recipient, out_path):
    with out_path.open("wb") as f:
        yield f


@contextmanager
def plain_decrypt(identity_path, archive):
    with archive.open("rb") as f:
        yield f


@contextmanager
def wrong_key(identity_path, archive):
    raise PackageError("age could not decrypt the archive (wrong key or corrupt file)")
    yield  # pragma: no cover


def _run_dir(tmp_path: Path) -> Path:
    d = tmp_path / "pod_out"
    d.mkdir()
    for i, name in enumerate(["lora_step_200.safetensors", "lora_step_400.safetensors"]):
        (d / name).write_bytes(b"WEIGHTS-" + name.encode())
        os.utime(d / name, (1000 + i, 1000 + i))
    (d / "train_log.csv").write_text("step,loss\n1,0.5\n")
    (d / "log.txt").write_text("done")
    # Things that must never come back: previews reconstruct training data.
    (d / "preview_400.png").write_bytes(b"PREVIEW")
    (d / "preview_400.mp4").write_bytes(b"PREVIEW")
    (d / "optimizer.pt").write_bytes(b"OPT")
    (d / "resume_checkpoint").mkdir()
    (d / "resume_checkpoint" / "adapter_model.safetensors").write_bytes(b"x")
    return d


def _seal(tmp_path, **kw):
    out = _run_dir(tmp_path)
    sealed = tmp_path / "result.age"
    return out, sealed, seal_outputs(out, "age1x", sealed, encryptor=plain_encrypt, **kw)


def test_only_weights_and_logs_are_selected(tmp_path):
    names = {p.name for p in select_output_files(_run_dir(tmp_path))}
    assert names == {"lora_step_200.safetensors", "lora_step_400.safetensors", "train_log.csv", "log.txt"}


def test_latest_only_keeps_the_newest_weights_and_the_logs(tmp_path):
    names = {p.name for p in select_output_files(_run_dir(tmp_path), latest_only=True)}
    assert names == {"lora_step_400.safetensors", "train_log.csv", "log.txt"}


def test_a_run_with_no_weights_is_not_sealed(tmp_path):
    d = tmp_path / "o"
    d.mkdir()
    (d / "log.txt").write_text("crashed")
    with pytest.raises(PackageError, match="no LoRA"):
        seal_outputs(d, "age1x", tmp_path / "r.age", encryptor=plain_encrypt)


def test_roundtrip_places_verified_files_and_reports_hashes(tmp_path):
    out, sealed, report = _seal(tmp_path)
    dest = tmp_path / "local" / "run-001"
    got = receive_output(sealed, report, tmp_path / "id", dest, decryptor=plain_decrypt)
    assert (dest / "lora_step_400.safetensors").read_bytes() == (out / "lora_step_400.safetensors").read_bytes()
    assert not (dest / "preview_400.png").exists()
    assert set(got.files) == {p.name for p in select_output_files(out)}
    assert not dest.with_name("run-001.incoming").exists()


def test_report_survives_json(tmp_path):
    _, _, report = _seal(tmp_path)
    assert SealedOutput.from_json(report.to_json()) == report
    with pytest.raises(PackageError):
        SealedOutput.from_json("not json")


def test_a_corrupted_download_is_rejected_before_decrypting(tmp_path):
    _, sealed, report = _seal(tmp_path)
    data = bytearray(sealed.read_bytes())
    data[len(data) // 2] ^= 0xFF
    sealed.write_bytes(bytes(data))
    calls = []

    @contextmanager
    def spy(identity_path, archive):
        calls.append(1)
        yield archive.open("rb")

    with pytest.raises(PackageError, match="hash mismatch"):
        receive_output(sealed, report, tmp_path / "id", tmp_path / "d", decryptor=spy)
    assert calls == [] and not (tmp_path / "d").exists()


def test_a_truncated_download_is_rejected_by_size(tmp_path):
    _, sealed, report = _seal(tmp_path)
    sealed.write_bytes(sealed.read_bytes()[:-10])
    with pytest.raises(PackageError, match="size mismatch"):
        receive_output(sealed, report, tmp_path / "id", tmp_path / "d", decryptor=plain_decrypt)


def test_wrong_key_leaves_nothing_behind(tmp_path):
    _, sealed, report = _seal(tmp_path)
    dest = tmp_path / "d"
    with pytest.raises(PackageError, match="decrypt"):
        receive_output(sealed, report, tmp_path / "id", dest, decryptor=wrong_key)
    assert not dest.exists() and not dest.with_name("d.incoming").exists()


def test_a_manifest_that_is_not_the_one_reported_is_rejected(tmp_path):
    _, sealed, report = _seal(tmp_path)
    forged = SealedOutput(report.file, report.size, report.sha256, "0" * 64, report.file_count)
    dest = tmp_path / "d"
    with pytest.raises(PackageError, match="not the one"):
        receive_output(sealed, forged, tmp_path / "id", dest, decryptor=plain_decrypt)
    assert not dest.exists()


def test_a_non_empty_destination_is_refused_and_untouched(tmp_path):
    _, sealed, report = _seal(tmp_path)
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "keep.txt").write_text("previous run")
    with pytest.raises(PackageError, match="not empty"):
        receive_output(sealed, report, tmp_path / "id", dest, decryptor=plain_decrypt)
    assert (dest / "keep.txt").read_text() == "previous run"
