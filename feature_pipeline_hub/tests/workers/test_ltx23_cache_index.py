"""Unit tests for ltx23.cache_index scanning and path resolution."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))

from ltx23.cache_index import (
    get_text_cache_paths,
    has_valid_cache,
    scan_cache_directory,
)


def test_get_text_cache_paths() -> None:
    video_p, audio_p = get_text_cache_paths("/tmp/cache", "sample_01", max_text_tokens=256)
    assert video_p == "/tmp/cache/sample_01_video_textmt256_reg128_v2.pt"
    assert audio_p == "/tmp/cache/sample_01_audio_textmt256_reg128_v2.pt"


def test_scan_cache_directory(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    assert not has_valid_cache(str(cache_dir))

    # Create dummy video + audio files
    (cache_dir / "sample_01_video_latent.pt").write_bytes(b"dummy")
    (cache_dir / "sample_01_audio_latent.pt").write_bytes(b"dummy")
    (cache_dir / "sample_01_info.json").write_text("{}", encoding="utf-8")

    entries = scan_cache_directory(str(cache_dir))
    assert len(entries) == 1
    assert entries[0].name == "sample_01"
    assert has_valid_cache(str(cache_dir))


from ltx23.cache_index import (  # noqa: E402
    latent_is_current,
    orphan_cache_files,
    prompt_is_current,
    prompt_meta,
    text_cache_files,
)

_SAMPLE_FILES = [
    "a_video_latent.pt",
    "a_audio_latent.pt",
    "a_info.json",
    "a_prompt_structure.json",
    "a_prompt_meta.json",
    "a_prompt_root_0.pt",
    "a_prompt_root_1.pt",
    "a_video_textmt384_reg128_v2.pt",
    "a_audio_textmt384_reg128_v2.pt",
]


def test_a_caption_that_changed_is_not_current() -> None:
    meta = prompt_meta("vu_fc_v11, portrait", 1024)
    assert prompt_is_current(meta, "vu_fc_v11, portrait", 1024)
    # The case that trained the last LTX run on a renamed trigger word.
    assert not prompt_is_current(meta, "vu_fc_v11_1, portrait", 1024)
    assert not prompt_is_current(meta, "vu_fc_v11, portrait", 512)


def test_a_cache_with_no_record_of_its_caption_is_re_encoded() -> None:
    assert not prompt_is_current(None, "anything", 1024)


def test_a_latent_from_another_resolution_is_not_current() -> None:
    info = {"width": 512, "height": 512, "num_frames": 1}
    assert latent_is_current(info, 512, 512, 1)
    assert not latent_is_current(info, 1024, 1024, 1)
    assert not latent_is_current(info, 512, 512, 9)
    assert not latent_is_current(None, 512, 512, 1)


def test_text_cache_files_cover_encoder_and_connector_outputs_only() -> None:
    files = _SAMPLE_FILES + ["a_1_prompt_structure.json", "_neg_root_0.pt"]
    assert text_cache_files(files, "a") == sorted([
        "a_prompt_structure.json",
        "a_prompt_meta.json",
        "a_prompt_root_0.pt",
        "a_prompt_root_1.pt",
        "a_video_textmt384_reg128_v2.pt",
        "a_audio_textmt384_reg128_v2.pt",
    ])


def test_orphans_are_files_of_samples_no_longer_in_the_dataset() -> None:
    gone = [f.replace("a_", "a_1_", 1) for f in _SAMPLE_FILES]
    shared = ["cache_info.json", "_neg_root_0.pt", "_neg_video_text.pt", "_custom_structure.json"]
    files = _SAMPLE_FILES + gone + shared + ["notes.txt"]
    # "a" is alive and is a prefix of the removed "a_1": its files must survive, a_1's must not.
    assert orphan_cache_files(files, {"a"}) == sorted(gone)
    assert orphan_cache_files(files, {"a", "a_1"}) == []
