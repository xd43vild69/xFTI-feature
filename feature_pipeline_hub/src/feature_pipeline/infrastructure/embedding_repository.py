"""Persisted image embeddings (`sample_embeddings`), one vector per sample.

Vectors are float32 blobs: small (10 KB each at 2560 dims), lossless enough for a cosine
and independent of any pickle format.
"""

import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone

import numpy as np

# Bump when the worker's embedding recipe changes: older vectors then read as stale.
MODEL_TAG = "qwen3vl-4b-vision-mean-v1"


def content_key(*, phash: str, dhash: str, width: int, height: int) -> str:
    """What the stored vector was computed from. Changes whenever the pixels do."""
    return f"{phash}|{dhash}|{width}x{height}"


def save(
    conn: sqlite3.Connection, vectors: Mapping[str, tuple[str, list[float]]]
) -> None:
    """Store {sample_id: (content_key, vector)}, replacing any earlier vector."""
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (sample_id, MODEL_TAG, key, np.asarray(vector, dtype=np.float32).tobytes(), now)
        for sample_id, (key, vector) in vectors.items()
    ]
    with conn:
        conn.executemany(
            """
            INSERT INTO sample_embeddings (sample_id, model_tag, content_key, vector, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                model_tag = excluded.model_tag, content_key = excluded.content_key,
                vector = excluded.vector, created_at = excluded.created_at
            """,
            rows,
        )


def load_current(
    conn: sqlite3.Connection, keys: Mapping[str, str]
) -> dict[str, list[float]]:
    """Vectors for the samples in `keys` ({sample_id: content_key}) that are still current.

    A missing row, another model's row or a row computed from different pixels is simply
    absent from the result — the caller embeds whatever is not returned.
    """
    if not keys:
        return {}
    found: dict[str, list[float]] = {}
    ids = list(keys)
    for start in range(0, len(ids), 500):  # stay under SQLite's variable limit
        chunk = ids[start : start + 500]
        marks = ",".join("?" * len(chunk))
        for row in conn.execute(
            f"SELECT sample_id, content_key, vector FROM sample_embeddings "
            f"WHERE model_tag = ? AND sample_id IN ({marks})",
            (MODEL_TAG, *chunk),
        ):
            if row["content_key"] == keys[row["sample_id"]]:
                found[row["sample_id"]] = np.frombuffer(row["vector"], dtype=np.float32).tolist()
    return found
