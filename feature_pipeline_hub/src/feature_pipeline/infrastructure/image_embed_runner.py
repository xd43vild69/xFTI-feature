"""Launches the image-embedding worker in the training runtime and streams its events.

Same arrangement as recaption_runner.py — and the same environment: the Qwen3-VL weights
and the interpreter that has torch are the training runtime's, so this reuses
`recaption_runner.resolve_environment` rather than locating them a second time.
"""

import json
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path

from feature_pipeline.infrastructure.recaption_runner import (
    RecaptionEnvironment,
    RecaptionUnavailable,
    resolve_environment,
)

WORKER = Path(__file__).resolve().parents[3] / "workers" / "image_embed_worker.py"


class EmbeddingUnavailable(RuntimeError):
    """The environment that would run the embedding worker is not ready."""


def check_available() -> RecaptionEnvironment:
    try:
        environment = resolve_environment()
    except RecaptionUnavailable as exc:
        raise EmbeddingUnavailable(str(exc)) from exc
    if not WORKER.is_file():
        raise EmbeddingUnavailable(f"Embedding worker script is missing at {WORKER}")
    return environment


def run_embedding(
    image_paths: list[str], environment: RecaptionEnvironment | None = None
) -> Iterator[dict]:
    """Embed `image_paths`, yielding the worker's events as they arrive."""
    env = environment or check_available()
    run_id = str(uuid.uuid4())
    job = json.dumps(
        {"text_encoder_dir": str(env.model_dir), "images": image_paths, "run_id": run_id}
    )
    process = subprocess.Popen(
        [str(env.python), str(WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(WORKER.parent),
    )
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(job)
    process.stdin.close()

    for line in process.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue  # library progress bars and warnings share stdout

    process.wait()
    if process.returncode != 0:
        stderr = (process.stderr.read() if process.stderr else "").strip()
        tail = "\n".join(stderr.splitlines()[-8:])
        yield {
            "event": "failed",
            "message": f"Embedding worker exited with code {process.returncode}.\n{tail}",
            "run_id": run_id,
        }
