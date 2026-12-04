"""SQLite schema and connection handling for local metadata tracking during curation.

CRUD over these tables lives in `ingestion_repository`.
"""

import os
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    concept_id TEXT PRIMARY KEY,
    concept_name TEXT NOT NULL,
    trigger_word TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL,
    concept_name TEXT NOT NULL,
    trigger_word TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    import_duration_seconds REAL,
    import_error_count INTEGER DEFAULT 0,
    recaption_duration_seconds REAL,
    recaption_error_count INTEGER DEFAULT 0,
    quality_duration_seconds REAL,
    export_duration_seconds REAL,
    export_error_count INTEGER DEFAULT 0,
    cost_estimate REAL
);

CREATE TABLE IF NOT EXISTS samples (
    sample_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    caption TEXT NOT NULL,
    original_caption TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    aspect_ratio REAL NOT NULL,
    image_format TEXT NOT NULL DEFAULT '',
    phash TEXT NOT NULL,
    dhash TEXT NOT NULL DEFAULT '',
    colorhash TEXT NOT NULL DEFAULT '',
    sharpness REAL NOT NULL DEFAULT 0,
    is_duplicate BOOLEAN NOT NULL DEFAULT 0,
    is_excluded BOOLEAN NOT NULL DEFAULT 0,
    is_valid BOOLEAN NOT NULL DEFAULT 1,
    validation_errors TEXT NOT NULL DEFAULT '[]',
    is_flagged BOOLEAN NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_samples_run_id ON samples(run_id);

-- Every time a caption was overwritten by something other than the person typing it
-- (AI recaption, a revision, a restore): what it said before and what it says now.
-- Kept apart from `samples` because a sample has one caption but a history of them,
-- and because the point is to be able to undo a recaption that made things worse.
CREATE TABLE IF NOT EXISTS caption_history (
    change_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    caption_before TEXT NOT NULL,
    caption_after TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_caption_history_sample ON caption_history(sample_id);

-- The vision tower's reading of each image (workers/image_embed_worker.py), kept so the
-- diversity report does not re-run the model on every visit. `content_key` stamps the
-- pixels it was computed from: a rotated or normalised image gets a new one, which is how
-- a stale vector is told from a current one without comparing files.
CREATE TABLE IF NOT EXISTS sample_embeddings (
    sample_id TEXT PRIMARY KEY REFERENCES samples(sample_id) ON DELETE CASCADE,
    model_tag TEXT NOT NULL,
    content_key TEXT NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    version_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
    version_tag TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    exported_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- One row per launched training_runner subprocess: pre-cache, train, progressive
-- phase, or curation scoring. `pid` + `status` are how the GPU lock (only one
-- heavy job at a time) and the live log/loss-chart panel find their process
-- across reruns and browser reloads, without keeping anything in memory.
CREATE TABLE IF NOT EXISTS training_runs (
    training_run_id TEXT PRIMARY KEY,
    dataset_run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    pid INTEGER NOT NULL,
    log_path TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_seconds REAL,
    gpu_seconds REAL,
    cost_estimate REAL,
    error_message TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_training_runs_status ON training_runs(status);
"""


def default_db_path() -> str:
    """Path of the local curation database, overridable via FTI_DB_PATH."""
    override = os.environ.get("FTI_DB_PATH")
    if override:
        return override

    db_path = Path(__file__).resolve().parents[3] / "data" / "feature_pipeline.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(db_path)


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and the schema in place."""
    conn = sqlite3.connect(db_path or default_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    create_tables(conn)
    return conn


# Columns added after the first databases were created. CREATE TABLE IF NOT EXISTS
# leaves existing tables untouched, so they are backfilled here instead.
SAMPLE_COLUMN_MIGRATIONS = {
    "dhash": "TEXT NOT NULL DEFAULT ''",
    "colorhash": "TEXT NOT NULL DEFAULT ''",
    "is_excluded": "BOOLEAN NOT NULL DEFAULT 0",
    "is_flagged": "BOOLEAN NOT NULL DEFAULT 0",
    "sharpness": "REAL NOT NULL DEFAULT 0",
    # Provenance for images the hub rewrote (rotation, downscaling). `file_path` is
    # whatever the pipeline currently uses; these three say what it was derived from
    # and how, so an edit re-derives from the untouched original in a single
    # re-encode instead of stacking a JPEG generation per click. Empty
    # `source_file_path` means file_path *is* the original and nothing was applied.
    "source_file_path": "TEXT NOT NULL DEFAULT ''",
    "rotation_degrees": "INTEGER NOT NULL DEFAULT 0",
    # NULL means "no downscale in this sample's derivation" — distinct from 0, and
    # the reason it is stored rather than inferred: an image that happens to sit
    # under the limit is indistinguishable from one deliberately left at full size.
    "derived_max_side": "INTEGER",
}

# Telemetry columns added once workers/_telemetry.py started emitting
# worker_finished/worker_failed events (see workers/_telemetry.py and
# training_runner.read_lifecycle_event).
TRAINING_RUN_COLUMN_MIGRATIONS = {
    "duration_seconds": "REAL",
    "gpu_seconds": "REAL",
    "cost_estimate": "REAL",
    "error_message": "TEXT NOT NULL DEFAULT ''",
    # A snapshot of domain.train_log.summarize() taken when the process was
    # finalized. Persisted rather than re-read on demand because output_dir is
    # shared across a resume lineage: once a later launch appends to the same
    # train_log.csv, no amount of re-reading recovers where *this* launch ended.
    # steps_executed gets its own column — it is the one figure the panel, the
    # MCP server and any future query all want — and the rest ride along as one
    # blob, the same shape config_json already has on this table.
    "steps_executed": "INTEGER",
    "metrics_json": "TEXT NOT NULL DEFAULT '{}'",
    # The same treatment for domain.checkpoint_log.summarize(): one row per
    # checkpoint the run wrote, with the wall-clock span that led to it. Its own
    # column rather than a key inside metrics_json, because the two files are read
    # independently and either can be present without the other.
    "checkpoint_metrics_json": "TEXT NOT NULL DEFAULT '{}'",
    # The operator's verdict on the finished run (domain.run_verdict): rating, best
    # checkpoint step, tags. Its own column, written by its own statement, so a status
    # change or a metrics refresh can never erase it.
    "verdict_json": "TEXT NOT NULL DEFAULT '{}'",
    # Experiment-fork lineage (see application/training_service.fork_training).
    # fork_parent_run_id + fork_step is the sibling key: two branches are only
    # comparable when both match. branch_label is the one human-readable axis a
    # comparison chart's legend needs. dataset_content_hash is what proves a
    # "control" branch really was byte-identical to its parent's dataset, and it
    # lives here rather than in config_json because TrainSettings forbids extra
    # keys. weight_profile_json is the three tier VALUES for this experiment; the
    # per-image tier ASSIGNMENT is not duplicated here — it lives in the branch's
    # own curation_report.json on disk, which is the file the trainer actually read.
    "fork_parent_run_id": "TEXT NOT NULL DEFAULT ''",
    "fork_step": "INTEGER",
    "branch_label": "TEXT NOT NULL DEFAULT ''",
    "dataset_content_hash": "TEXT NOT NULL DEFAULT ''",
    "weight_profile_json": "TEXT NOT NULL DEFAULT '{}'",
}

# Per-step telemetry for ingestion runs: durations, error counts, and a cost
# estimate aggregated from training time (see ui/components/observability_panel.py).
INGESTION_RUN_COLUMN_MIGRATIONS = {
    "import_duration_seconds": "REAL",
    "import_error_count": "INTEGER DEFAULT 0",
    "recaption_duration_seconds": "REAL",
    "recaption_error_count": "INTEGER DEFAULT 0",
    "quality_duration_seconds": "REAL",
    "export_duration_seconds": "REAL",
    "export_error_count": "INTEGER DEFAULT 0",
    "cost_estimate": "REAL",
}


def create_tables(conn: sqlite3.Connection) -> None:
    """Create the curation tables if they don't already exist, then migrate columns."""
    conn.executescript(SCHEMA)
    _migrate_columns(conn, "samples", SAMPLE_COLUMN_MIGRATIONS)
    _migrate_columns(conn, "training_runs", TRAINING_RUN_COLUMN_MIGRATIONS)
    _migrate_columns(conn, "ingestion_runs", INGESTION_RUN_COLUMN_MIGRATIONS)
    conn.commit()


def _migrate_columns(conn: sqlite3.Connection, table: str, migrations: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}

    for column, definition in migrations.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
