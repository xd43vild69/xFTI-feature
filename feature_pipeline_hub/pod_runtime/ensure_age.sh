#!/usr/bin/env bash
# Make sure `age` and `age-keygen` exist before anything is encrypted or any secret is sent.
# The official RunPod images do not ship them (age 1.1.1 from apt on Ubuntu 24.04 is what the
# first test pod got). It reads no secret and touches no data.
#
#   XFTI_APT_GET   package tool to use (default apt-get; tests replace it)
#
# Fails loudly if age is still missing afterwards: better here than after the upload.
set -euo pipefail

APT_GET="${XFTI_APT_GET:-apt-get}"

have_age() { command -v age >/dev/null 2>&1 && command -v age-keygen >/dev/null 2>&1; }

if have_age; then
    echo "ensure_age: already installed"
    exit 0
fi

echo "ensure_age: installing age with $APT_GET"
"$APT_GET" update -qq || echo "ensure_age: warning: package index update failed, trying the install anyway"
DEBIAN_FRONTEND=noninteractive "$APT_GET" install -y -qq age

if ! have_age; then
    echo "ensure_age: age is still missing after the install; refusing to continue" >&2
    exit 1
fi
echo "ensure_age: installed"
