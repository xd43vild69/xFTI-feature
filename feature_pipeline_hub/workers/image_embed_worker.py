"""Standalone image-embedding worker — runs under the training runtime's virtualenv.

Same arrangement as recaption_worker.py: the hub has no torch, so this is launched as a
subprocess against training_runtime/venv, loads the Qwen3-VL-4B vision tower once, embeds
the images it is given and exits (which releases the VRAM). It is a relay: it returns one
raw vector per image and does no judging. What "redundant" or "unique" means is decided
in the hub (domain/image_diversity.py), where it is covered by CI.

The embedding is the mean of the vision tower's output tokens, L2-normalised. That is the
same representation Qwen3-VL's language model reads when it describes the picture — i.e.
what the caption model considers the *content* of the image (pose, scene, clothing, light),
which is the axis a LoRA's dataset needs to cover.

Protocol: a JSON job on stdin, JSON Lines events on stdout.

    job    {"text_encoder_dir": str, "images": [str], "run_id": str}
    events {"event": "loaded",    "device": str, "seconds": float, ...}
           {"event": "embedding", "path": str, "vector": [float], ...}
           {"event": "error",     "path": str, "message": str, ...}
           {"event": "done",      "embedded": int, "failed": int, ...}
"""

import json
import sys
import time

_run_id = ""


def _emit(**event) -> None:
    print(json.dumps({"timestamp": time.time(), "run_id": _run_id, **event}), flush=True)


def main() -> int:
    global _run_id
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    job = json.load(sys.stdin)
    _run_id = str(job.get("run_id", ""))

    import torch
    from PIL import Image
    from caption_qwen3vl import _cap_image, load_captioner

    started = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model, processor = load_captioner(job["text_encoder_dir"], device=device, dtype=torch.bfloat16)
    _emit(event="loaded", device=device, seconds=round(time.time() - started, 1))

    embedded = failed = 0
    for path in job["images"]:
        try:
            with Image.open(path) as opened:
                image = _cap_image(opened, megapixels=0.5)
            inputs = processor.image_processor(images=[image], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
            grid = inputs["image_grid_thw"].to(device)
            with torch.no_grad():
                out = model.model.get_image_features(pixel_values, grid)
            tokens = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            tokens = torch.cat(list(tokens), dim=0) if isinstance(tokens, (list, tuple)) else tokens
            vector = tokens.float().mean(dim=0)
            vector = vector / vector.norm().clamp_min(1e-8)
            _emit(event="embedding", path=path, vector=[round(v, 6) for v in vector.cpu().tolist()])
            embedded += 1
        except Exception as exc:  # one bad file must not sink the batch
            _emit(event="error", path=path, message=f"{type(exc).__name__}: {exc}")
            failed += 1
    _emit(event="done", embedded=embedded, failed=failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
