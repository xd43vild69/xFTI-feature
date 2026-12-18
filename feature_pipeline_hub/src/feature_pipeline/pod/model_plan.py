"""What the pod downloads, in two stages, and why that is less than the app downloads.

The app fetches both repos whole (~115 GB). Reading the workers shows each stage needs less:

* pre-cache loads the pipeline with `transformer=None`, so the 38 GB bf16 transformer is
  not read. It does read the base text encoder (48.7 GB, quantized to 4 bit as it loads),
  the connectors, VAEs, vocoder and tokenizer. It only checks that the NF4 `index.json`
  exists.
* training reads the base transformer (loaded for its structure, then overwritten from the
  NF4 weights) and the connectors, and the NF4 `weights/`. It loads no text encoder or VAE
  (previews are off).
* `text_encoder_NF4/` of the NF4 repo is read by neither, and is never downloaded.

Staging also means a bad token or a missing license fails on the first, smaller download.
Both workers call `ensure_ltx23_model_downloaded` and would fetch everything unfiltered if
`model_index.json` or `index.json` were missing, so stage one fetches both.
"""

from __future__ import annotations

from dataclasses import dataclass

NEVER = ["*.msgpack", "*.h5", "*.bin"]


@dataclass(frozen=True)
class Download:
    repo: str
    allow: list[str] | None
    ignore: list[str]


def precache_downloads(base_repo: str, nf4_repo: str) -> list[Download]:
    return [
        Download(base_repo, None, [*NEVER, "transformer/*"]),
        Download(nf4_repo, ["index.json"], NEVER),
    ]


def train_downloads(base_repo: str, nf4_repo: str) -> list[Download]:
    return [
        Download(base_repo, ["transformer/*"], NEVER),
        Download(nf4_repo, ["weights/*", "index.json"], NEVER),
    ]
