"""One line per run in a JSONL file: what happened, never what was in it.

The record is a closed dataclass, so a key, a token, a path of the dataset or a caption has
no field to land in. File hashes of the resulting LoRA are recorded (they identify it
without revealing it).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AuditRecord:
    run_name: str
    started_at: str  # ISO 8601, UTC
    outcome: str  # e.g. "completed", "failed", "slow_network", "bad_environment", "deadline", "pod_kept"
    attempts: int = 0
    pod_ids: list[str] = field(default_factory=list)
    gpu: str = ""
    duration_seconds: float = 0.0
    cost_estimate_usd: float = 0.0
    download_mbps: float | None = None
    lora_files: dict[str, str] = field(default_factory=dict)  # filename -> sha256
    manifest_digest: str = ""
    pod_destroyed: bool = False
    destruction_confirmed: bool = False
    notes: list[str] = field(default_factory=list)


def append_record(path: Path, record: AuditRecord) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(record), sort_keys=True, ensure_ascii=False)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_records(path: Path) -> list[dict[str, object]]:
    path = path.expanduser()
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
