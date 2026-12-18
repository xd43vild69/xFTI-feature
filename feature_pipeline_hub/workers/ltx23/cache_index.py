"""Cache indexing and path resolution for LTX 2.3 multimodal cached data.

Free of torch, so this module can be tested and type-checked in the hub environment.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Collection, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class CacheEntry:
    """Metadata and paths for one cached sample."""

    name: str
    video_path: str
    audio_path: str
    info_path: str | None
    prompt_structure_path: str | None
    video_text_path: str
    audio_text_path: str


def get_text_cache_paths(cache_dir: str, base: str, max_text_tokens: int = 0) -> tuple[str, str]:
    """Derive cached precomputed connector output paths for a sample prefix."""
    prefix = base if base.endswith("_") else f"{base}_"
    tag = f"mt{int(max_text_tokens or 0)}_reg128_v2"
    video_text_path = os.path.join(cache_dir, f"{prefix}video_text{tag}.pt")
    audio_text_path = os.path.join(cache_dir, f"{prefix}audio_text{tag}.pt")
    return video_text_path, audio_text_path


def scan_cache_directory(cache_dir: str, max_text_tokens: int = 0) -> list[CacheEntry]:
    """Scan cache directory and return all valid cached entries for LTX 2.3."""
    if not os.path.isdir(cache_dir):
        return []

    entries: list[CacheEntry] = []
    files = sorted(os.listdir(cache_dir))

    for filename in files:
        if not filename.endswith("_video_latent.pt"):
            continue

        base = filename[:-len("_video_latent.pt")]
        video_path = os.path.join(cache_dir, filename)
        audio_path = os.path.join(cache_dir, f"{base}_audio_latent.pt")

        if not os.path.exists(audio_path):
            continue

        raw_info = os.path.join(cache_dir, f"{base}_info.json")
        info_path: str | None = raw_info if os.path.exists(raw_info) else None

        raw_structure = os.path.join(cache_dir, f"{base}_prompt_structure.json")
        prompt_structure_path: str | None = raw_structure if os.path.exists(raw_structure) else None

        video_text_path, audio_text_path = get_text_cache_paths(cache_dir, base, max_text_tokens)

        entries.append(
            CacheEntry(
                name=base,
                video_path=video_path,
                audio_path=audio_path,
                info_path=info_path,
                prompt_structure_path=prompt_structure_path,
                video_text_path=video_text_path,
                audio_text_path=audio_text_path,
            )
        )

    return entries


def has_valid_cache(cache_dir: str) -> bool:
    """Return True if the cache directory contains at least one complete entry."""
    return len(scan_cache_directory(cache_dir)) > 0


# ── Staleness: what a re-run of the pre-cache must redo ─────────────────────
#
# The pre-cache used to reuse any file that existed. That kept a cache built at one
# resolution when a run asked for another, and kept the text embeddings of a caption
# after the caption changed (a renamed trigger word stayed in every embedding while the
# .txt files said otherwise). These decide reuse from what each file was built *from*.

PROMPT_META_SUFFIX = "_prompt_meta.json"

# Per-sample files the pre-cache writes, and the trainer's connector outputs beside them,
# as the part of the filename after "<base>_".
_SAMPLE_SUFFIX = re.compile(
    r"^(?:video_latent\.pt|audio_latent\.pt|info\.json|prompt_structure\.json|prompt_meta\.json"
    r"|prompt_root_[0-9_]+\.pt|video_text.*\.pt|audio_text.*\.pt)$"
)
_TEXT_SUFFIX = re.compile(
    r"^(?:prompt_structure\.json|prompt_meta\.json|prompt_root_[0-9_]+\.pt|video_text.*\.pt|audio_text.*\.pt)$"
)


_SHARED_FILES = frozenset({"cache_info.json", "cache_info.json.tmp"})


def _belongs_to(name: str, base: str, suffix: re.Pattern[str]) -> bool:
    prefix = f"{base}_"
    return name.startswith(prefix) and suffix.match(name[len(prefix):]) is not None


def prompt_meta(prompt: str, max_sequence_length: int) -> dict[str, object]:
    """What a sample's cached text embedding was encoded from."""
    return {"prompt": prompt, "max_sequence_length": int(max_sequence_length)}


def prompt_is_current(meta: Mapping[str, object] | None, prompt: str, max_sequence_length: int) -> bool:
    """True if a cached embedding was encoded from exactly this prompt and length.

    A cache with no record (built before this existed) is not current: re-encoding costs
    seconds per caption, reusing a wrong one costs a training run.
    """
    return meta is not None and dict(meta) == prompt_meta(prompt, max_sequence_length)


def latent_is_current(info: Mapping[str, object] | None, width: int, height: int, num_frames: int) -> bool:
    """True if a cached latent was encoded at this bucket size and frame count."""
    if info is None:
        return False
    return (
        info.get("width") == int(width)
        and info.get("height") == int(height)
        and info.get("num_frames") == int(num_frames)
    )


def text_cache_files(filenames: Iterable[str], base: str) -> list[str]:
    """Every cached text file of one sample: encoder output and the trainer's connector output."""
    return sorted(n for n in filenames if _belongs_to(n, base, _TEXT_SUFFIX))


def orphan_cache_files(filenames: Iterable[str], bases: Collection[str]) -> list[str]:
    """Per-sample cache files whose sample is no longer in the dataset.

    The trainer loads every `*_video_latent.pt` in the folder, so a sample removed from
    the dataset would otherwise keep being trained on. Shared files (`_neg_*`, `_custom_*`,
    `cache_info.json`) are never touched.
    """
    out = []
    for name in filenames:
        if name.startswith("_") or name in _SHARED_FILES:
            continue
        if any(_belongs_to(name, b, _SAMPLE_SUFFIX) for b in bases):
            continue
        # A per-sample file of some sample that is gone: its name still ends in one of
        # the known suffixes after an underscore.
        parts = name.split("_")
        if any(_SAMPLE_SUFFIX.match("_".join(parts[i:])) for i in range(1, len(parts))):
            out.append(name)
    return sorted(out)
