"""Configuration of a remote (RunPod) training run. Pure validation, no I/O.

The file never holds a secret: credentials are named by the environment variable that
carries them, and key material by the path it lives at. A value that looks like a pasted
token is rejected instead of silently accepted, because this file is meant to be versioned.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Names, not values: a pasted token fails this long before it could be stored anywhere.
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# An age X25519 recipient: "age1" + 58 characters of the bech32 alphabet (no 1, b, i, o).
_AGE_RECIPIENT = re.compile(r"^age1[02-9ac-hj-np-z]{58}$")

# What a secret looks like when it ends up in a text file by mistake.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("age private key", re.compile(r"AGE-SECRET-KEY-[0-9A-Z]+")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

MAX_RUNTIME_HOURS_LIMIT = 12.0
MIN_CONTAINER_DISK_GB = 150
# A run that stops after the pre-cache never downloads the transformer: the base model without it
# is 63.3 GB, plus the cache. Measured, not guessed; see docs/REMOTE_TRAINING.md.
MIN_PRECACHE_DISK_GB = 90


# Which trainer a remote run uses. Each one pulls its own Hugging Face repos; `huggingface.repos`
# left empty takes these, in the order the pod's download plan expects them.
ModelArch = Literal["ltx23", "krea2"]
DEFAULT_REPOS: dict[str, list[str]] = {
    # base model, then the NF4 weights
    "ltx23": ["diffusers/LTX-2.3-Diffusers", "AcademiaSD/LTX23_NF4"],
    # one repo holds the text encoder, the VAE and the pre-quantized NF4 transformer (~16 GB)
    "krea2": ["AcademiaSD/Krea-2-NF4-for-LoRA-Training"],
}
REPO_COUNT: dict[str, int] = {model: len(repos) for model, repos in DEFAULT_REPOS.items()}


def find_secrets(text: str) -> list[str]:
    """Names of the secret kinds found in `text`; never the matched content."""
    return [name for name, pattern in SECRET_PATTERNS if pattern.search(text)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunSection(_Strict):
    name: str
    # Absent in a remote.toml written before Krea 2 could train remotely: those were all LTX runs.
    model: ModelArch = "ltx23"
    # "smoke" is the short validation run: few steps, and a dataset with no real data.
    mode: Literal["smoke", "full"] = "smoke"
    # "precache" ends the run once the cache is built: no transformer download, no training. It
    # exists to validate network, environment and encryption cheaply, and only for smoke runs.
    stop_after: Literal["full", "precache"] = "full"
    # A `<run>.resume` folder an earlier run left beside its result: continue that LoRA instead of
    # starting at step 0. [training] total_steps must be higher than the step it stopped at.
    resume_from: str = ""

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str) -> str:
        if not _RUN_NAME.match(v):
            raise ValueError("use letters, digits, '.', '_' or '-' (max 64, not starting with a symbol)")
        return v


class DatasetSection(_Strict):
    path: str
    # Paths relative to `path` (a file or a folder) that must never leave this machine.
    exclude: list[str] = Field(default_factory=list)


class OutputSection(_Strict):
    dir: str
    # Fetch each LoRA as the trainer writes it, not only the sealed result at the end.
    stream_checkpoints: bool = True
    # Also bring back what a later run needs to continue this one (adapter, optimizer, step).
    keep_resume_state: bool = True


class CryptoSection(_Strict):
    # The private key stays on this machine; only the public recipient goes to the pod.
    age_identity: str
    age_recipient: str

    @field_validator("age_recipient")
    @classmethod
    def _recipient(cls, v: str) -> str:
        if v.startswith("AGE-SECRET-KEY-"):
            raise ValueError("this is a PRIVATE key; put its path in age_identity and the public 'age1...' here")
        if v.startswith("age1pq1"):
            raise ValueError("this is a post-quantum key and the pod's age (1.1.1) cannot use it; "
                             "generate a classic one with `age-keygen -pq=false -o <file>`")
        if not _AGE_RECIPIENT.match(v):
            raise ValueError("not an age public key ('age1' followed by 58 characters)")
        return v


class RunpodSection(_Strict):
    # Only Secure Cloud is accepted; the type exists so a Community value fails loudly.
    cloud: Literal["secure"] = "secure"
    gpu: str = "NVIDIA GeForce RTX 5090"
    container_disk_gb: int = Field(default=200, ge=MIN_PRECACHE_DISK_GB, le=2000)
    max_price_per_hour: float = Field(gt=0)
    max_runtime_hours: float = Field(default=4.0, gt=0, le=MAX_RUNTIME_HOURS_LIMIT)
    image: str
    api_key_env: str = "RUNPOD_API_KEY"
    # Measured on the pod before the large downloads; below this (or if the projected
    # download exceeds the fraction of the time limit) the pod is destroyed and nothing trains.
    min_download_mbps: float = Field(default=100.0, ge=0)
    max_download_fraction: float = Field(default=0.4, gt=0, le=1)
    # The trainer loads the 38 GB bf16 transformer into RAM before swapping in the NF4 weights. A pod
    # below this is rejected BEFORE the ~107 GB download (not after hours of it) in a run that trains.
    # A run that stops after the pre-cache does not apply it: how much that stage needs is unmeasured.
    min_ram_gb: float = Field(default=48.0, ge=0)
    # How many pods to try when one is rejected (slow network or unusable environment).
    max_attempts: int = Field(default=2, ge=1, le=5)
    # What bootstrap.sh installs for torch. Empty keeps the base image's torch; the test
    # ladder decides these, e.g. "torch==2.14.1 torchvision==0.29.1" and a cu128 index.
    torch_spec: str = ""
    torch_index: str = ""

    @field_validator("image")
    @classmethod
    def _pinned_image(cls, v: str) -> str:
        if "@sha256:" in v:
            return v
        name, sep, tag = v.rpartition(":")
        if not sep or "/" in tag or not tag:
            raise ValueError("pin a version tag or digest; an image without one resolves to 'latest'")
        if tag == "latest":
            raise ValueError("'latest' is not allowed; pin a version tag or digest")
        return v

    @field_validator("api_key_env")
    @classmethod
    def _env_name(cls, v: str) -> str:
        return _check_env_name(v)


class SshSection(_Strict):
    private_key: str


class HuggingfaceSection(_Strict):
    token_env: str = "HF_TOKEN"
    # What the pod downloads. Empty takes the run's model's DEFAULT_REPOS (the ones the local app uses).
    repos: list[str] = Field(default_factory=list)

    @field_validator("token_env")
    @classmethod
    def _env_name(cls, v: str) -> str:
        return _check_env_name(v)


class SafetySection(_Strict):
    # On a failed run, pull the last checkpoint and the log (encrypted) before destroying.
    download_on_failure: bool = True
    # If that download itself fails, ask before destroying the only copy of the work.
    confirm_before_destroy_on_download_error: bool = True
    audit_log: str = "~/.xfti/runs.jsonl"
    # The 12 GB flags exist for the local 4070 Ti; on a 5090 they only make it slower.
    allow_low_vram_flags: bool = False


def _check_env_name(v: str) -> str:
    if not _ENV_NAME.match(v):
        raise ValueError(
            "this is the NAME of an environment variable (e.g. HF_TOKEN), not its value"
        )
    return v


class RemoteRunConfig(_Strict):
    run: RunSection
    dataset: DatasetSection
    output: OutputSection
    crypto: CryptoSection
    runpod: RunpodSection
    ssh: SshSection
    huggingface: HuggingfaceSection = Field(default_factory=HuggingfaceSection)
    safety: SafetySection = Field(default_factory=SafetySection)
    # Validated against the run's model's training config (LTX23TrainingConfig or TrainingConfig) by
    # the application layer; kept as a plain mapping here because the domain does not import from it.
    training: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _phases_and_disk(self) -> "RemoteRunConfig":
        if not self.huggingface.repos:
            self.huggingface.repos = list(DEFAULT_REPOS[self.run.model])
        elif len(self.huggingface.repos) != REPO_COUNT[self.run.model]:
            raise ValueError(
                f"[huggingface] repos for {self.run.model} lists {REPO_COUNT[self.run.model]} repo(s) "
                f"({', '.join(DEFAULT_REPOS[self.run.model])}); leave it out to use those")
        if self.run.stop_after != "full" and self.run.mode != "smoke":
            raise ValueError("stop_after is only for smoke runs: a real run must go all the way through")
        if self.run.stop_after == "full" and self.runpod.container_disk_gb < MIN_CONTAINER_DISK_GB:
            raise ValueError(
                f"container_disk_gb must be at least {MIN_CONTAINER_DISK_GB} for a run that trains "
                f"(at least {MIN_PRECACHE_DISK_GB} with stop_after = \"precache\")")
        return self
