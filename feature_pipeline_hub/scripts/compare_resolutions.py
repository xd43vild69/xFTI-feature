#!/usr/bin/env python
"""Train the same dataset at several resolutions and put the results side by side.

    uv run python scripts/compare_resolutions.py <dataset> [--areas 512,768] [--steps 300]

`<dataset>` is a folder under training_runtime/datasets (image + .txt pairs, the shape
the hub's export step writes). Each resolution gets its own cache and its own output
directory, and every other setting is held identical — hyperparameters, seed, step
count, dataset, preview prompts and seeds — so what differs between the runs is the
resolution and nothing else. The settings are those of the 768 preset in
ui/components/train_panel.py.

What it reports, and what it deliberately does not:

* **Comparable:** pre-cache time, training time, seconds per step, peak VRAM, and the
  preview images, which are generated at one fixed size for every run. The previews are
  the only measure of quality here.
* **Not comparable:** the loss. A 512² latent has a quarter of the tokens of a 1024² one,
  so the MSE averages over a different number of positions and different noise
  statistics. Loss from different resolutions must never be ranked against each other,
  which is why this script prints each run's loss in its own column and says so.

The previews rotate through the prompts, one per `preview_every` steps, so each prompt is
rendered once, at a different point in training. The same prompt is rendered at the same
step in every run, so the images pair up across resolutions even though they do not pair
up across prompts.

Runs the real workers as subprocesses in the training runtime's interpreter, one after
the other. Nothing here touches the hub's database.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUB / "src"))

from feature_pipeline.application import training_service  # noqa: E402
from feature_pipeline.domain.worker_contracts import PrecacheSettings, TrainSettings  # noqa: E402
from feature_pipeline.infrastructure import training_runner  # noqa: E402

PREVIEW_STEPS = 20
PREVIEW_CFG = 3.5


def pick_prompts(dataset: Path, count: int) -> list[str]:
    """Captions of images spread evenly through the dataset: in-distribution prompts."""
    captions = [
        text
        for text in (p.read_text(encoding="utf-8").strip() for p in sorted(dataset.glob("*.txt")))
        if text
    ]
    if not captions:
        raise SystemExit(f"No .txt captions found in {dataset}")
    count = min(count, len(captions))
    stride = len(captions) / count
    return [captions[int(i * stride)] for i in range(count)]


def trigger_of(caption: str) -> str:
    return caption.split(",")[0].strip()


def side(area: int) -> int:
    return int(round(area ** 0.5))


def run_worker(python: Path, script: Path, env_name: str, settings: dict, run_dir: Path) -> float:
    """Run one worker to completion; return wall seconds. Raises with the log's tail."""
    run_dir.mkdir(parents=True, exist_ok=True)
    settings_path = run_dir / "settings.json"
    settings_path.write_text(json.dumps(settings, indent=2))
    log_path = run_dir / "log.txt"

    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [str(python), "-u", str(script)],
            stdout=log, stderr=subprocess.STDOUT,
            env={**__import__("os").environ, env_name: str(settings_path)},
        )
    elapsed = time.monotonic() - started
    if result.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
        raise SystemExit(f"{script.name} failed ({result.returncode}) — {log_path}\n{tail}")
    return elapsed


def read_train_log(output_dir: Path) -> dict:
    with (output_dir / "train_log.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    secs = [float(r["secs"]) for r in rows]
    # The first rows carry compile and warm-up; the median of the back half is the
    # steady-state figure.
    steady = secs[len(secs) // 2:]
    return {
        "median_seconds_per_step": statistics.median(steady),
        "peak_vram_gb": max(float(r["vram_peak_gb"]) for r in rows),
        "final_loss_avg": float(rows[-1]["loss_avg"]),
        "buckets": sorted({f'{r["bucket_h"]}x{r["bucket_w"]}' for r in rows}),
    }


def build_grid(results: list[dict], out_dir: Path) -> Path | None:
    """One row per preview step, one column per resolution, same prompt along a row."""
    from PIL import Image, ImageDraw

    steps = sorted({int(p.stem.split("_")[-1]) for r in results
                    for p in Path(r["output_dir"]).glob("preview_step_*.png")})
    if not steps:
        return None

    cell, label_h = 384, 22
    sheet = Image.new("RGB", (cell * len(results), (cell + label_h) * len(steps)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, result in enumerate(results):
        for row, step in enumerate(steps):
            y = row * (cell + label_h)
            draw.text((col * cell + 6, y + 4), f'{result["side"]}²  step {step}', fill="black")
            path = Path(result["output_dir"]) / f"preview_step_{step}.png"
            if path.exists():
                img = Image.open(path).convert("RGB").resize((cell, cell), Image.LANCZOS)
                sheet.paste(img, (col * cell, y + label_h))
    path = out_dir / "previews_compare.png"
    sheet.save(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help="folder name under training_runtime/datasets")
    parser.add_argument("--areas", default="512,768", help="comma-separated side lengths")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--preview-size", type=int, default=768,
                        help="pixels per side of every preview, whatever the training size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = training_runner.resolve_environment(target_model="krea2")
    dataset = training_service.dataset_dir_for(args.dataset)
    if not dataset.is_dir():
        raise SystemExit(f"No dataset at {dataset}")

    prompts = pick_prompts(dataset, args.prompts)
    trigger = trigger_of(prompts[0])
    sides = [int(s) for s in args.areas.split(",")]
    preview_every = max(1, args.steps // len(prompts))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = env.runtime_dir / "runs" / "compare_resolutions" / f"{args.dataset}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_prompts = [
        {"prompt": text, "seed": 1234 + i, "steps": PREVIEW_STEPS, "cfg": PREVIEW_CFG,
         "width": args.preview_size, "height": args.preview_size}
        for i, text in enumerate(prompts)
    ]

    results: list[dict] = []
    for px in sides:
        area = px * px
        cache_dir = out_dir / f"cache_{px}"
        output_dir = out_dir / f"out_{px}"
        print(f"\n=== {px}² ===", flush=True)

        precache = PrecacheSettings(
            model_id=str(env.model_dir), dataset_path=str(dataset), cache_dir=str(cache_dir),
            trigger_word=trigger, target_area=area,
        ).model_dump()
        precache["sample_prompts"] = sample_prompts
        precache_seconds = run_worker(
            env.python, training_service.PRECACHE_SCRIPT_KREA2, "PRECACHE_SETTINGS_PATH",
            precache, out_dir / f"precache_{px}",
        )
        print(f"  pre-cache: {precache_seconds:.0f}s", flush=True)

        train = TrainSettings(
            model_id=str(env.model_dir), dataset_path=str(dataset), cache_dir=str(cache_dir),
            output_dir=str(output_dir), trigger_word=trigger, checkpoint_prefix=f"cmp{px}",
            total_steps=args.steps, lr=1.5e-4, lora_rank=48, lora_alpha=48, save_every=args.steps,
            seed=args.seed, lora_target="attn+ff", optimizer="adamw8bit",
            loraplus_lr_ratio=3.0, activation_offload=False, compile_transformer=True,
        ).model_dump()
        train.update({"csv_log": True, "preview_every": preview_every,
                      "preview_source": "prompts", "preview_steps": PREVIEW_STEPS,
                      "preview_cfg": PREVIEW_CFG, "max_checkpoints_to_keep": 1})
        train_seconds = run_worker(
            env.python, training_service.TRAIN_SCRIPT_KREA2, "TRAIN_SETTINGS_PATH",
            train, out_dir / f"train_{px}",
        )
        print(f"  training:  {train_seconds:.0f}s", flush=True)

        results.append({
            "side": px, "output_dir": str(output_dir),
            "precache_seconds": round(precache_seconds, 1),
            "train_wall_seconds": round(train_seconds, 1),
            **read_train_log(output_dir),
        })

    grid = build_grid(results, out_dir)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    lines = [
        f"# Resolution comparison — {args.dataset}, {args.steps} steps, seed {args.seed}",
        "",
        "| Resolution | Pre-cache | Training | s/step (steady) | Peak VRAM | Final loss* |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f'| {r["side"]}² | {r["precache_seconds"]:.0f}s | {r["train_wall_seconds"]:.0f}s | '
            f'{r.get("median_seconds_per_step", float("nan")):.2f} | '
            f'{r.get("peak_vram_gb", float("nan")):.1f} GB | {r.get("final_loss_avg", float("nan")):.4f} |'
        )
    lines += ["", "*Loss is **not** comparable across resolutions (different token counts and noise "
              "statistics); read it only down a column. Quality is judged from the previews."]
    if grid:
        lines += ["", f"Previews, same prompt along each row: {grid}"]
    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nAll files in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
