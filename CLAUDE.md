# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Git: no commits until the user says so

**Never run `git commit` (or amend, cherry-pick, or anything else that creates a commit) unless the user has explicitly told you to commit in this conversation.** Making a change, passing the tests, or finishing a step is not permission. Leave the work uncommitted in the working tree and say what is pending; the user decides when it is committed. A commit the user asked for earlier does not authorize later ones: ask each time.

## Commands

All commands run from `feature_pipeline_hub/` (the actual project root; the repo root only holds the worktree/README wrapper):

```bash
cd feature_pipeline_hub

# Run the app
uv run streamlit run ui/app.py     # or: uv run python main.py

# Run the MCP server (stdio transport, for agent tool-calling — see mcp_server/server.py)
uv run python -m mcp_server

# Tests (pytest, no markers/config beyond testpaths=["tests"])
uv run pytest
uv run pytest tests/infrastructure/test_ingestion_repository.py
uv run pytest tests/infrastructure/test_ingestion_repository.py::test_saving_a_run_registers_its_concept -v

# Type-check (mypy, strict, Pydantic-aware — [tool.mypy] in pyproject.toml)
uv run mypy
```

There is no configured linter/formatter (no ruff/black in `pyproject.toml`) — don't invent lint commands. `mypy` **is** configured (`[tool.mypy]`, with the `pydantic.mypy` plugin) and scoped to `src/feature_pipeline` and `mcp_server` only — not `ui/` (Streamlit typing is noisy) and and the torch-free modules under `workers/krea2/` (listed individually in `files`), but not the rest of `workers/`. CI (`.github/workflows/python-app.yml`) runs both `mypy` and `pytest` on every push/PR to `main`; a red mypy run blocks the same as a red test run.

One-time provisioning of the training runtime (large model copy + dedicated venv), only needed before Step 5 (Train) or AI recaptioning in Step 2 work:

```bash
FTI_LORALAB_ROOT=/path/to/AcademiaSD_LoRAlab-Krea2 ./scripts/setup_training_runtime.sh
```

## Architecture

Streamlit app for curating LoRA training datasets (Krea 2 / Qwen3-VL), structured as Clean Architecture layers under `src/feature_pipeline/`:

- **`domain/`** — Pydantic models (`models.py`: `DatasetSample`, `ConceptGroup`, `IngestionRun`, `DatasetManifest`) and pure validation (`validators.py`, `worker_contracts.py`, `cost.py`). No I/O.
- **`application/`** — business logic, one service module per pipeline step (`dataset_service`, `caption_service`, `image_service`, `quality_service`, `recaption_service`, `export_service`, `training_service`). Depends on domain + infrastructure interfaces, not on Streamlit.
- **`infrastructure/`** — SQLite persistence (`database.py`, `ingestion_repository.py`, `training_repository.py`, `version_repository.py`), filesystem (`storage.py`, `hf_exporter.py`), and subprocess launchers (`recaption_runner.py`, `training_runner.py`).
- **`ui/`** — Streamlit-only code: `app.py` wires top-level navigation, `state.py` is the sole bridge between UI session state and the SQLite-backed application layer (every DB read/write from the UI goes through `state.py`), `steps/` are thin page wrappers, `components/` hold the actual panel logic.
- **`workers/`** — standalone scripts run as **separate processes in a different Python environment** (`training_runtime/venv`, not the hub's own env): `precache_worker.py` is byte-for-byte upstream and must stay that way — don't add instrumentation inside its body. `train_worker.py` has diverged deliberately: it is being split into the `krea2/` package (see below), so it no longer diffs against upstream at all. `_telemetry.py` wraps their `__main__` entrypoints from the outside to emit structured JSON-lines lifecycle events without touching the vendored code. `recaption_worker.py` / `caption_qwen3vl.py` run Qwen3-VL captioning the same way.
- **`workers/krea2/`** — the trainer, split out of `train_worker.py` (2264 → 935 lines). `train_worker.py` stays put as the entrypoint: `training_service.py` launches it by path, and running it as a *script* is what puts `workers/` on `sys.path` so `krea2` and `_telemetry` resolve — don't turn it into a module or move it.

  The package splits by **whether a module imports torch**, not by theme. Torch-free (`config`, `cache_index`, `curation`, `sampling`, `schedule`, `metrics`, `checkpoints`) are listed individually in mypy's `files` and tested by `tests/workers/`; the rest (`dataset`, `math_ops`, `quantization`, `lora_io`, `ema`, `preview`, `state`, `offload`, `chunking`) need the training runtime. Keep that line — it is the only reason any of this is reachable from CI.

  `config.load_config()` returns a **frozen** `TrainConfig`; pass it explicitly rather than reintroducing module globals. The original reassigned 21 of them after first definition, so any `from ... import COMPACT_TEXT` captured whichever value existed at import time with nothing failing loudly — the dataclass makes that unrepresentable. `train_worker.py` still keeps read-only aliases onto it for the loop's benefit.

### Verifying a change to the trainer

Nothing under `workers/` runs in CI beyond the torch-free modules, so these are run by hand — all three, after any change to `krea2/` or the loop:

```bash
training_runtime/venv/bin/python tests/workers/golden/capture_config.py --check
```
```bash
training_runtime/venv/bin/python tests/workers/golden/capture_behavior.py --check
```
```bash
./tests/workers/golden/smoke_run.sh check
```

The first two compare ~100 recorded values (config resolution, tensor math, samplers, EMA, curation, checkpointing) against baselines captured before the refactor. The third runs 12 real training steps on the GPU and compares `train_log.csv` — it is the only thing covering the loop itself. Drop `--check` / use `record` to re-baseline, and only when a behavior change is intended and understood.

A fourth, needed only when touching the warm-start path (see *Forking mid-run* below), covers a seam the others cannot: the hub stages `warm_start.json` with no torch installed and the trainer reads it with torch and PEFT, so no single interpreter sees both ends. It needs no GPU.

```bash
training_runtime/venv/bin/python tests/workers/golden/verify_warm_start.py
```

Two more cover the VRAM paths the smoke run never reaches, because both default off. Run them when touching `krea2/offload.py`, `krea2/chunking.py` or the checkpointing setup in `train_worker.py`. Both need a GPU.

```bash
training_runtime/venv/bin/python tests/workers/golden/verify_offload_checkpoint.py
```
```bash
training_runtime/venv/bin/python tests/workers/golden/verify_ffn_chunking.py
```

### Training at 1280² on 12 GB: `activation_offload` + `ffn_chunks`

Measured on a 4070 Ti (rank 48, attn+ff, fp32 LoRA): 1280² OOMs with either setting alone and runs with both. Peak is 11.21 GB at `ffn_chunks: 4` (~13.9 s/step) and 11.47 GB at `ffn_chunks: 2` (~12.8 s/step).

- **`activation_offload`** routes block checkpointing through `krea2.offload.offloaded_checkpoint`. `save_on_cpu` by itself never reaches the per-block inputs, because non-reentrant checkpointing holds them by reference, and without them offloaded the forward alone OOMs. Gradients are bit-identical to standard checkpointing.
- **The peak is not where it looks.** It lands at the *end* of the backward: the fp32 LoRA grads are complete (~0.7 GB) and the last block's recompute plus backward adds ~3.2 GB on top. By then, standard checkpointing has already released nearly every input, so offloading alone does not move the peak.
- **`ffn_chunks`** (`krea2.chunking`) attacks that transient. It splits the SwiGLU along the sequence, with a nested checkpoint per chunk. The split runs outside `torch.compile`, because dynamo 2.14 asserts on the nested checkpoint. It is not bit-identical, but it stays within the noise bf16 already adds; the measurements are in `verify_ffn_chunking.py`.
- **Only the worker reads `ffn_chunks` so far.** `TrainSettings`, `TrainingConfig` and the UI do not carry it yet.

The smoke run compares by tolerance, not diff: the loop is **not bit-reproducible against itself** (`cudnn.benchmark` picks kernels by timing, TF32 is on, reductions are unordered). Measured drift on unchanged code is ~3e-4 on loss and ~2% on grad_norm. See `tests/workers/golden/compare_smoke.py`.
- **`mcp_server/`** (hub root, not under `src/`) — a `FastMCP` server exposing the pipeline as tools for autonomous agents (LangGraph etc.), stdio transport, no auth (the app has none anywhere). `server.py` tools are thin wrappers over `application/`/`infrastructure/` — never reimplement business logic here. Runs as its own process against the same SQLite DB, same per-operation-connection convention as `ui/state.py`.

### Two process boundaries, two purposes

- **`recaption_runner.py`**: short-lived, streaming. Launches the recaption worker with `subprocess.Popen` + pipes, yields parsed JSON-line events as they arrive, blocks until exit. Used for interactive per-batch captioning (seconds to ~1-2s/image).
- **`training_runner.py`**: long-lived, detached. Launches pre-cache/train with `start_new_session=True`, output redirected to a log file, returns `(pid, log_path)` immediately without waiting. Designed to survive Streamlit restarting or the browser closing. Progress is recovered later by tailing the log file and reading a `training_run_id` row from SQLite — never by holding anything in memory. `read_lifecycle_event()` reads only the last ~4KB of the log to find the final `worker_finished`/`worker_failed` JSON line cheaply, even for multi-hour logs.

Pre-cache runs blocking (`training_service._run_precache_blocking`, minutes, has a timeout) before training is launched detached (`_launch_train`) — see `training_service.start_training`, used by the UI. The MCP server can't block a tool call for that long, so it uses the non-blocking split instead: `launch_precache` (fire-and-forget) + `precache_status` (poll) + `launch_train` (the public wrapper around `_launch_train`) — same underlying subprocess launch, just not chained together in one call.

### Structured captioning (AI recaption)

Recaptioning does not ask the VLM for prose. It asks for a **JSON object of fixed slots** and assembles the caption from them in Python, because of how a LoRA divides labour: what the caption *describes* stays conditioned on that text and steerable at inference, and what it *omits* is absorbed into the trigger word. So `subject` mode describes shot/pose/clothing/background/lighting and says nothing about face, hair or build; `location` mode inverts it — transient things (hour, weather, light, passers-by) in, architecture and style out. Asked for free prose, a VLM always ends up narrating the face; the schema plus an explicit prohibition is what holds the line. Technique ported from xLoralizerPro's `backend/normalizer.py`.

The schemas, prompts, parsing and assembly all live in `domain/caption_schema.py`, deliberately: nothing under `workers/` runs in CI, so `recaption_worker.py` is only a relay — the hub sends the resolved instruction down (the prompt travels as text because `feature_pipeline` is not importable from the training runtime's interpreter) and gets the model's raw reply back untouched. `recaption_service` parses it. **Parse before `inject_trigger_word`**: that calls `normalize_caption`, whose whitelist eats `{`, `}`, `:` and `"`.

Qwen3-VL runs through `transformers.generate`, which has no grammar-constrained decoding (Ollama's `format: json`), so a malformed reply is expected occasionally — `parse_slots` raises `CaptionSchemaError` and the service reports that one image as an error, leaving its existing caption alone, rather than salvaging a half-read object. `caption_qwen3vl.py` stays a verbatim port of LoRAlab's apart from two **additive** kwargs on `generate_caption` (`instruction`, `deterministic`); omit both and its behavior is byte-for-byte upstream's.

### Which images the model is not learning (`image_loss.csv`)

A fourth CSV in `output_dir`, one row per image per micro-step (`krea2.metrics.ImageLossLog`; `step, epoch, name, sigma, loss`). Separate from `train_log.csv` for the same reason `checkpoint_log.csv` is: different cardinality, and the smoke run diffs `train_log.csv`. The trainer computes it from a detached copy of the loss (the optimized loss is untouched), keeps the values on the GPU until the accumulation window closes, and skips caption-dropout steps — an empty prompt says nothing about an image's own caption. `step` is the step the window closed on, not the micro-step.

`domain/image_loss.py` ranks it. Each loss is divided by the median of its peers **at the same epoch and sigma bin**, so a falling loss and a lucky noise draw both cancel; an image is `stuck` only if it sits ≥2 robust σ above its peers over the second half of the run *and* its drop is not larger than both 10% and the measurement's own standard error. At most half of the ranked images are ever `stuck`; the overflow is `hard`. It flags where to look, never that an image is bad — a rare pose is hard for good reasons. A dataset where most images share the problem flags nothing, by design (the median moves).

Acting on it, both from the Metrics page's **Images** tab: `recaption_service.recaption_samples(..., revise=True)` shows each image its current caption (trigger stripped) and asks the VLM to change only what the picture contradicts — per-image prompts travel as `instructions` in the worker job, so those run one image at a time; and `train_panel.set_branch_tiers` puts the images in tier `bad` on the branch form, which the existing `curation_report.json` mechanism trains at the lower weight. Trainer names map back to samples through `image_loss_service.locate_samples` (the export keeps the source filename; collisions append `__<sample_id[:8]>`). Every AI caption rewrite is recorded in `caption_history`, and `state.restore_previous_caption` undoes the last one.

### What each image adds (redundancy and coverage)

Independent of any training: it compares the dataset's images with each other. `workers/image_embed_worker.py` (a relay, like `recaption_worker.py`, run in the training venv) reads each image through Qwen3-VL's vision tower and returns the mean of its output tokens; `application/diversity_service.py` stores them in `sample_embeddings` (keyed by sample, stamped with a `content_key` of phash/dhash/size so a rotated or normalised image is re-read and an untouched one never is) and `domain/image_diversity.py` judges them. The Metrics page's **Images** tab shows it under the loss ranking; the two answer different questions (loss: how hard to learn; this: how replaceable).

Raw cosine between these vectors sits in a narrow band because every photo shares a large common component, so the vectors are **centered on the dataset mean first**. After that, "redundant" and "unique" are judged against the set itself — the closest and farthest 15% of nearest-neighbour similarities, each also needing an absolute bar (0.45) — because how similar "similar" is depends on the set: a one-background shoot has a nearest-neighbour median near 0.65, a mixed one near 0.35. Fixed thresholds were tried first and labelled a homogeneous set as having no unique image at all. Groups (union-find at centered cosine 0.5) are *similar shots*, not byte-level duplicates — checked by eye, they are images sharing one kind of shot, which is what a LoRA over-learns. It points at where to look and changes nothing; excluding stays in Curate. The **With this training** tab crosses it with the loss ranking (`domain/image_insight.py`): hard-and-unique is *protect*, hard-but-not-unique is *inspect* (what sets it apart is probably a caption or crop problem, not its content), healthy-and-redundant is *spare*; the rest are left unlabelled on purpose. Bump `embedding_repository.MODEL_TAG` when the worker's recipe changes so stored vectors read as stale.

### Resuming a training run

The trainer already knows how to resume: `krea2.state.CheckpointManager` restores adapter, optimizer, EMA, RNG and sampler position from `output_dir`, and its signal handlers checkpoint on SIGINT/SIGTERM/SIGHUP — so the UI's "Stop training" (which `training_runner.stop_process` sends as SIGINT) leaves a resumable checkpoint behind.

What makes a launch a resume is therefore **only** which `output_dir` it gets. `_launch_train` mints a fresh one per run, so a normal launch always starts at step 0; `resume_training` reuses the original run's `output_dir` while allocating a new run_dir for its own `settings.json`/`log.txt`, so the earlier log isn't truncated and each launch still gets one `training_runs` row. `krea2.metrics` opens the CSVs in append mode for exactly this case, so `train_log.csv` stays continuous across restarts — which is why `training_log_csv_path` reads `output_dir` out of the stored settings instead of deriving it from the log's location.

### What the trainer writes, and where the time comes from

Three CSVs land in `output_dir`. `train_log.csv` and `val_log.csv` are per optimizer update; `checkpoint_log.csv` is one row per `.safetensors` actually written (`krea2.metrics.CheckpointLog`, called from `CheckpointManager.save()` *after* the write succeeded, so a save that no-opped on `step <= 0` or re-entrancy never invents an interval).

The third exists because neither of the first two carries wall-clock time: `train_log.csv`'s `secs` column times a single micro-step and is sampled only on update steps, so summing it undercounts by roughly `grad_accum_steps`. "How long did this run take to reach step N" is only answerable from `checkpoint_log.csv`.

Its clock is **per launch** — `_last_mark` starts when `CheckpointLog` is constructed, so the first span of a resumed run is timed from the moment the process came back up, never from the previous launch's last save. `steps_delta` goes non-positive at the resume seam, and `domain/checkpoint_log.py` drops those spans from its medians while keeping them in the totals. The medians also exclude `interrupt` and `final` spans: both are partial by construction, and averaging them in would report the typical checkpoint as cheaper than any checkpoint ever was.

The `launch_id` column is what separates the two processes' spans in a file a resume appended to. It comes from `FTI_RUN_ID` — the same value `workers/_telemetry.py` stamps on the lifecycle events in `log.txt`, so the two can be cross-referenced — falling back to a local uuid outside the hub. It deliberately does **not** reuse `cfg.run_id`: `checkpoints.belongs_to_run` (called from `krea2/state.py`) discards a checkpoint whose `run_id.txt` does not match, and `resume_training` mints a fresh uuid per relaunch, so writing that field would make every resume silently restart at step 0.

`train_worker.save_checkpoint_now` is the single funnel for every save (cadence, signals, OOM, non-finite gradient, final) and is what tags each row's `reason` — instrument there, not at the individual call sites. The hub reads it through `training_service.read_checkpoint_log_summary` and persists the summary to `training_runs.checkpoint_metrics_json`, mirroring `metrics_json` in every respect; the Metrics page's **Checkpoints** tab renders it.

These figures are per *training*, never aggregated across a dataset: every `start_training` mints its own `output_dir`, so each launch writes its own `checkpoint_log.csv` and gets its own `training_runs` row. `observability_panel._select_lineage` is what lets an operator reach the older ones — without it the page only ever showed `lineages[0]`.

Runs that predate the log are recovered rather than written off. `infrastructure/checkpoint_files.py` reads each `.safetensors`' mtime plus the `step`/`epoch`/`ss_num_train_images` in its header — parsing the 8-byte length + JSON prologue by hand, so the hub needs neither torch nor the safetensors package — and `checkpoint_log.reconstruct` turns those into spans. It is the last resort behind the live CSV and the stored blob, and the summary carries `is_reconstructed` so the UI can say so.

Two things make the reconstruction honest rather than approximate. Passing the launches' `started_at` anchors each launch's first span to when that process started, so a resumed run does not bill the hours it lay dead (12 minutes, on the run this was built against). And `{prefix}_FINAL.safetensors` is merged with the `_step_N` file at the same step — they are the same weights written seconds apart, and two rows would invent a checkpoint that took no time. What it cannot fix: the first span of every launch also contains the model and cache load, worth about 40s against 731s spans.

Adding a column to `train_log.csv` would break `tests/workers/golden/compare_smoke.py`, which diffs it against a recorded baseline — that is why this is a separate file rather than two more columns.

A resume carries every hyperparameter over untouched except `total_steps`: the saved adapter was shaped by the original rank/alpha and `lora_io.load_lora_weights` exits rather than load a mismatch. `total_steps` must be raised above the checkpoint's step or the trainer reports "nothing to do" — `resume_training` rejects that up front. `find_resume_points` decides what is offerable using `checkpoint_step`, which mirrors `CheckpointManager.has_checkpoint()`; keep the two in agreement. It returns **one point per `output_dir`, not per row** — a resume reuses its parent's directory, so a lineage of N launches shares one checkpoint, and the newest row is the one kept because its config carries whatever `total_steps` was last raised to.

The per-step `Krea2_LoRA_step_N.safetensors` files are **not** resume points — `lora_io.export_lora` rewrites keys to the `transformer.*` layout inference loaders want, which `set_peft_model_state_dict` won't take back. Only `resume_checkpoint/` (written by `save_pretrained`, PEFT layout) plus `optimizer.pt` and `current_step.txt` can be resumed from.

### Forking mid-run: why warm starts exist

`CheckpointManager._save_adapter` and `_save_run_state` overwrite `resume_checkpoint/` and `optimizer.pt` **in place** on every save, so a run keeps exactly one restorable state — its last. A finished 3000-step run offers step 3000 and nothing else, however many `_step_N` exports sit beside it. Forking mid-run is the whole point of experiment branches, so those exports are the only way to reach step 900, and `find_fork_points` offers them as a second kind of point.

The key rewrite above is invertible, and that is what makes this possible without torch: `data_offsets` in a safetensors header are relative to the start of the blob, so `checkpoint_files.rewrite_export_to_resume_layout` renames keys in the header and copies the tensor bytes through verbatim. The inverse (`transformer.X.lora_A.default.weight` → `base_model.model.X.lora_A.weight`) is a verified bijection against a real export: 528 tensors, key set identical to the `resume_checkpoint` PEFT wrote for the same run, every tensor bit-identical once loaded. Both files are bf16, so a warm start loses **no weight fidelity** — it loses the optimizer moments, the RNG streams, the sampler position and the EMA shadow, and nothing else.

`materialize_warm_start` stages that into a branch's `output_dir` and writes `warm_start.json` **last**, the same commit-last ordering `current_step.txt` has, and for the same reason. It deliberately writes neither `optimizer.pt` nor `current_step.txt`: their absence is what keeps `has_checkpoint()`/`checkpoint_step()` answering "nothing restorable here", which is true. The marker is what gates `CheckpointManager._restore_warm_start` — without it a missing `optimizer.pt` keeps meaning "no checkpoint", so a run interrupted between the adapter write and the optimizer write can never come back as a silent cold restart.

What this costs the experiment: a warm-started branch has a cold Adam, so its first stretch is unsettled while the second-moment estimates rebuild. Sibling branches off the same point are **all** equally cold, so comparing them to each other stays valid — the delta is still the data intervention. Comparing one against the *parent's* own curve past that step is not, which is why the UI states it and pushes a control branch. The `kind` field on `ResumePoint` is what keeps the two apart; `find_resume_points` still returns only `"exact"` points, and resume must never be offered a warm one.

### Image derivation: rotation and resolution normalization (curation step)

Two hub-side pixel edits share one pipeline, `image_service.apply_transform`: EXIF orientation resolved into the pixels, then rotation, then downscale to 1024px or 1280px on the longest side (`image_service.NORMALIZE_SIDES`; 1280 is the largest side the Krea 2 pre-cache produces, for runs that train at 1280²). The order is fixed — scaling before rotating would fit the wrong axis to the limit. Lanczos does the resampling, the same filter `precache_worker.vae_latent` uses to fit an image to its latent bucket, so doing it earlier makes the reduction reviewable rather than different. No sharpening pass: an unsharp mask would put halos into the pixels the VAE encodes, and a LoRA learns halos as readily as it learns the subject. Rotation is `Image.transpose`, an exact permutation — the only thing that can cost quality is the re-encode.

Which is why a sample records **where it came from and what was applied**, in three `samples` columns: `source_file_path`, `rotation_degrees`, `derived_max_side` (NULL = no downscale in this sample's derivation, deliberately distinct from a sample that merely fits). `dataset_service._rederive` is the single funnel for both operations, and both pass the *absolute* transform against `sample.origin_path` rather than an increment against the current file. Four rotations plus a normalize therefore cost one decode and one encode, not five of each — on a JPEG, one generation of loss instead of five. A sample with no `source_file_path` predates this and falls back to its current file.

The absolute transform is also what lets the limit go *up*: a sample normalized to 1024 is not oversized for 1280, so `dataset_service.recoverable_samples` offers it separately and `normalize_samples` re-derives it from the original — moving a run to 1280 refills those images instead of leaving them at 1024 (and never upscales: an original under the limit comes back at its own size, with `derived_max_side` NULL). The UI keeps the chosen limit per run in session state; after a restart `default_normalize_side` reads it back off the largest `derived_max_side` in the run, so a 1280 run is not flagged as oversized against 1024.

Derived files land in `data/raw/<run_id>/derived/` under the source's filename (so re-deriving overwrites rather than accumulating) and the sample is repointed there; the original is never touched, whatever the run's `source_kind` — that folder is a subdirectory of `run_upload_dir`, so `delete_run` already reclaims it. Everything the pixels decide is recomputed (dimensions, aspect ratio, all three hashes, sharpness) and validation re-runs, persisted through `repo.update_sample_image`, which touches only those columns so captions and curation flags survive. pHash and dHash are **not** rotation-invariant, so a rotated sample legitimately leaves its duplicate cluster.

Sharpness changes by construction — `compute_sharpness` reduces to 512px before measuring, and reaching that through two Lanczos passes is not the same as reaching it through one. The ranking stays usable because it is only compared within a run, which is the argument for normalizing all of a run's oversized images rather than some.

`make_square_thumbnail` applies `exif_transpose`, and that is not cosmetic: `render_original_image` hands the file to the browser, which honours the orientation tag. Without it the grid shows a phone photo on its side while the zoom view shows it upright, and an operator reaching for the rotate buttons would be correcting a discrepancy that only ever existed in the thumbnail. `compute_image_metrics` and `describe_original` still report stored orientation, so an EXIF-tagged image's landscape/portrait bucket in the statistics does not match what the grid draws.

### The image vault (`infrastructure/vault.py`, page `🔐 Bóveda`)

Optional encryption at rest for the images and everything that decodes back into them: `data/raw/`, `training_runtime/datasets/`, `cache/` and `cached_data_ltx23/` (VAE latents reconstruct the training images). LoRAs, the model and the DB stay out. It is a gocryptfs folder (`~/.xfti-cifrado`, mounted at `~/xfti-boveda`); xFTI only drives the binary and passes the password on stdin, never on argv or disk. Each data folder, once moved in, is a symlink into the mount, so every stored absolute path keeps working.

- **Fail closed.** While unmounted the mount point is mode 0o500 (opened to 0o700 only for the mount, because fusermount needs write access), so with the vault locked a write through those symlinks fails with `PermissionError` instead of creating plaintext beside it. `ui/app.py` also shows nothing but the vault page while it is `LOCKED` or `UNVERIFIED`.
- **No vault, no gate.** `status()` is `NONE` until `gocryptfs.conf` exists, and xFTI behaves as before.
- **Creation is three checks**, because a mistyped password loses every image: the password twice; the master key shown once and pasted back from wherever it was saved; a real unlock with the password. Only then is `.xfti-vault` written inside it, and `move_into_vault` refuses a vault without that marker, so nothing is ever moved into one that might not open again. A vault that never received a file can be discarded from the UI; one that did, cannot.
- **`move_into_vault`** copies, compares file count and bytes, and only then deletes the original. It is not a forensic wipe: on an unencrypted SSD the old blocks can linger.
- Unlocking is machine-wide, not per browser session: anything running as the user can read the mount until it is locked. `lock()` refuses while a worker still has a file open (fusermount reports busy), rather than pulling it out from under a training run.

### Runs, concepts, and versions (SQLite: `feature_pipeline.db`)

- A `concept` is a named dataset (concept_name + trigger_word). An `ingestion_run` is one import of that concept — re-scanning the same concept creates a **new** run rather than overwriting the old one, so runs stay independently selectable in the UI. `run_id`, not `concept_id`, is what the UI selects on.
- A run's `source_kind` is `folder` (points at a path the user owns — `delete_managed_folder` refuses to clean it up), `upload` or `clone` (both own a folder under `data/raw/<run_id>/`). `dataset_service.clone_ingestion_run` copies an existing run's bytes into a new folder and takes captions from the DB rather than the `.txt` sidecars, which only get rewritten on export — the clone is fully independent, so it drops the source's duplicate/excluded/flagged verdicts and re-runs validation, but copies `metrics` verbatim since the files are byte-identical.
- `samples` belong to a run and carry validation state, perceptual hashes (phash/dhash/colorhash), sharpness, and duplicate/exclude/flag flags.
- `dataset_versions` are export snapshots (materialized flat training folders) with a `manifest_json` used to diff "did this export actually change anything" (`dataset_service.compute_content_hash` hashes sorted (phash, caption) pairs of non-excluded samples).
- `training_runs` track every launched subprocess (precache/train/progressive/curate-scoring): pid, log path, status, and telemetry (duration, GPU-seconds, cost estimate) backfilled by `training_service.finalize_dead_run` once the process exits.
- Schema lives entirely in `database.py`; new columns are added via the `*_COLUMN_MIGRATIONS` dicts (`ALTER TABLE ... ADD COLUMN`), never by editing `CREATE TABLE IF NOT EXISTS` in place, since that leaves pre-existing DBs unchanged.
- Per-step telemetry (`ingestion_runs.import_duration_seconds` etc., read by the observability panel) is written by `ui/step_telemetry.py record_step()`. It does an `UPDATE ... WHERE run_id = ?`, so the corresponding `ingestion_runs` row **must already exist** (i.e. `state.save_run()` must have run first) or the update silently matches zero rows.

### SQLite connection pattern

Connections are **opened per operation, never cached**, because Streamlit reruns can land on different threads and a `sqlite3.Connection` isn't safe to share across them. `ui/state.py` wraps every call in its own `_db()` context manager; the same pattern (`get_connection()` → use → `close()`) is used anywhere else in the codebase that touches the DB directly (e.g. `step_telemetry.py`).

### Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `FTI_TRAINING_RUNTIME_DIR` | Model weights, dataset, cache, and venv shared by recaptioning + training | `feature_pipeline_hub/training_runtime` |
| `FTI_TRAINING_PYTHON` | Interpreter for training/recaption workers | `<FTI_TRAINING_RUNTIME_DIR>/venv/bin/python` |
| `FTI_DB_PATH` | SQLite metadata DB | `feature_pipeline_hub/data/feature_pipeline.db` |
| `FTI_DATA_DIR` | Base dir for raw dataset uploads | `feature_pipeline_hub/data` |
| `FTI_RUN_ID` | Set by the launcher (not the user) so a worker's telemetry events carry its own run id | — |
| `FTI_NOTIFY_URL` | Opt-in: the training worker POSTs a plain-text outcome (ntfy-compatible, `Title` header) here when a train run finishes or fails — the only way to hear about it with the browser closed. Sends outcome, duration and run id, nothing about the dataset | unset (off) |
| `FTI_VAULT_CIPHER_DIR` / `FTI_VAULT_MOUNT_DIR` | The image vault's ciphertext folder and its mount point | `~/.xfti-cifrado` / `~/xfti-boveda` |

### UI conventions worth knowing before touching `ui/`

- The 5 pipeline steps (Import → Curate → Quality → Export → Train) plus a Metrics page are `st.Page`s registered in `ui/app.py`; `state.py` exposes their paths as constants (`IMPORT_STEP`, etc.) rather than hardcoding path strings elsewhere.
- `state.require_active_run()` is the shared "no dataset selected" guard used by steps 2-4.
- Caption editor widgets are **versioned** (`caption_widget_key` / `CAPTION_VERSIONS_KEY`): a keyed Streamlit widget ignores new `value=` on rerun, so any code path that edits a caption from outside its own widget (batch replace, AI recaption, quality panel quick-edit) must bump that sample's version counter or the UI will show stale text.
- Training's live monitoring dashboard uses `@st.fragment(run_every="5s")` to auto-refresh without rerunning the whole page.
