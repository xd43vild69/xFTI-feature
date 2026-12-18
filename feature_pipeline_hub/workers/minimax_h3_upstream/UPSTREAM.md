# minimax_h3_upstream

Verbatim copy of the MiniMax-H3 trainer from
<https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio> (MIT, see `LICENSE`),
pinned to commit `2e7fd559fdb7a427f108dc19e73cbbc42411c72d` (also in `.upstream_sha`).

**Do not edit the `.py` files here.** `SHA256SUMS` records the upstream bytes; to check:

```bash
cd workers/minimax_h3_upstream && sha256sum -c SHA256SUMS
```

Changes belong in a wrapper (`_telemetry`-style, from the outside) or in a later
`workers/minimax_h3/` package, exactly as was done for `krea2/` and `ltx23/`.

## Files

| File | Role |
|---|---|
| `1_pre_cache_MiniMaxH3.py` | Pre-cache: text embeddings (Qwen3-VL layer 50) and VAE latents, once |
| `2_train_lora_MiniMaxH3.py` | Trainer (NF4 + block swap, fp32 LoRA) |
| `0_caption_MiniMaxH3.py` | Captioner (Qwen3-VL-4B); optional |
| `block_swap`, `cache_names`, `console_stream`, `gpu_stats`, `i18n`, `lora_options`, `preview_progress`, `preview_prompts`, `project_layout`, `settings_limits`, `text_io`, `training_metrics` | Sibling modules the scripts import by name; they resolve because the script's own directory is `sys.path[0]` |
| `README_MiniMaxH3.md` | Upstream's measurements and design notes |

## How they are configured

Env vars, not argv: `LORALAB_PRECACHE_CONFIG` / `LORALAB_TRAIN_CONFIG` point at a JSON
file that overrides the script's `DEFAULTS`.

## Not vendored on purpose

- `minimaxh3image_model` (only the MiniMax-H3 *Image* variant needs it).
- `melband/` (vocal separation, no licence stated upstream).
- `i18n` expects `GUI/locales/*.json` next to the project root; missing, it falls back to English.

## Environment (differs from the hub's main venv)

Upstream pins `diffusers` to a main commit (`5378870…`: no release has the MiniMax-H3
classes) and `transformers>=5.17`. It asks for torch cu130, which needs NVIDIA driver 580+;
this machine has 550, so `training_runtime/venv_minimax_h3` uses cu126 instead.
Kept separate so Krea 2 and LTX 2.3 keep their own diffusers.
