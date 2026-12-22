#!/usr/bin/env bash
# Prepare the pod: age, then the Python environment. Run once, after the code bundle is
# extracted to /opt/xfti and its SHA-256 has been checked by the orchestrator.
#
# It reads no secret and writes no data: it only installs packages. Everything that can
# change between tests is a variable, so trying another torch needs no code change:
#
#   XFTI_VENV           where the venv goes                      (default /workspace/venv)
#   XFTI_TORCH_SPEC     e.g. "torch==2.14.1 torchvision==0.29.1" (empty: keep the image's torch)
#   XFTI_TORCH_INDEX    e.g. https://download.pytorch.org/whl/cu128
#   XFTI_REQUIREMENTS   requirements file (default: requirements.lock if present, else requirements.txt)
#   XFTI_PYTHON         interpreter to build the venv from       (default python3)
#
# The venv sees the image's packages (--system-site-packages), so a torch that ships with the
# image is used as is, and one installed here shadows it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${XFTI_VENV:-/workspace/venv}"
PYTHON="${XFTI_PYTHON:-python3}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1

# age first: nothing is encrypted or decrypted without it, and it is cheaper to stop here.
bash "$HERE/ensure_age.sh"

if [ -n "${XFTI_REQUIREMENTS:-}" ]; then
    REQ="$XFTI_REQUIREMENTS"
elif [ -f "$HERE/requirements.lock" ]; then
    REQ="$HERE/requirements.lock"
else
    REQ="$HERE/requirements.txt"
fi

echo "bootstrap: venv=$VENV python=$("$PYTHON" --version 2>&1) requirements=$REQ"
"$PYTHON" -m venv --system-site-packages "$VENV"
PIP=("$VENV/bin/python" -m pip install --quiet)

if [ -n "${XFTI_TORCH_SPEC:-}" ]; then
    echo "bootstrap: installing torch: $XFTI_TORCH_SPEC (index: ${XFTI_TORCH_INDEX:-default})"
    # shellcheck disable=SC2086  # the spec is a space-separated list on purpose
    "${PIP[@]}" $XFTI_TORCH_SPEC ${XFTI_TORCH_INDEX:+--index-url "$XFTI_TORCH_INDEX"}
else
    echo "bootstrap: keeping the torch of the base image"
fi

if [[ "$REQ" == *.lock ]]; then
    # --no-deps: the lock already lists every dependency with its hash (torch excepted, which is the
    # image's or XFTI_TORCH_SPEC's); without it pip could still resolve and fetch something unlisted.
    "${PIP[@]}" --require-hashes --no-deps -r "$REQ"
else
    "${PIP[@]}" -r "$REQ"
fi

# Fail here, with the package name, rather than ten minutes into a download.
"$VENV/bin/python" - <<'PY'
import importlib
for name in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "peft",
             "bitsandbytes", "safetensors", "huggingface_hub", "numpy", "PIL"):
    importlib.import_module(name)
print("bootstrap: imports ok")
PY
echo "bootstrap: done. Use XFTI_WORKER_PYTHON=$VENV/bin/python"
