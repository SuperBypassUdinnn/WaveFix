#!/usr/bin/env bash
# research/setup_roformer.sh - Bootstrap the isolated melband-denoise research venv
# at research/venvs/roformer with torch (CPU) plus the imports the vendored UVR
# roformer_native code needs (beartype, rotary_embedding_torch, einops, librosa,
# pyyaml, numpy). The WaveFix MAIN venv stays dependency-free: torch and the
# roformer dependency stack live only in this venv.
#
# The runner research/scripts/roformer_runner.py is launched with this venv's
# python by the SubprocessAdapter (registry entry melband-denoise).
#
# Idempotent: re-running is safe and re-installs nothing already present.
#
# Environment: PYTHON  (interpreter used to create the venv; default python3.11)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/research/venvs/roformer"
PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[*] creating roformer venv at $VENV_DIR ($PYTHON)"
  "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

echo "[*] upgrading pip in roformer venv"
# NOTE: pip downloads of torch wheels can be extremely slow on this machine even
# on a fast network; prefer uv when available (uv pip installs far faster).
if command -v uv >/dev/null 2>&1; then pip() { uv pip --python "$VENV_PYTHON" "$@" 2>/dev/null || uv pip "$@"; }; fi
"$VENV_PY" -m pip install --quiet --upgrade pip

echo "[*] installing torch (CPU wheel) in roformer venv"
"$VENV_PY" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch

echo "[*] installing roformer_native import dependencies in roformer venv"
"$VENV_PY" -m pip install --quiet beartype rotary_embedding_torch einops librosa pyyaml numpy

echo "[*] roformer venv ready: $VENV_PY"
"$VENV_PY" -c "import torch; print('torch', torch.__version__)"
"$VENV_PY" -c "import librosa, einops, beartype, rotary_embedding_torch, yaml; print('roformer deps OK')"
