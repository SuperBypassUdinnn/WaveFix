#!/usr/bin/env bash
# research/setup_gtcrn.sh - Bootstrap the isolated GTCRN research venv at
# research/venvs/gtcrn with torch (CPU), numpy, einops. The WaveFix MAIN venv
# stays dependency-free: torch/numpy/einops live only in this venv.
#
# The runner research/scripts/gtcrn_runner.py is launched with this venv's
# python by the SubprocessAdapter (registry entry gtcrn).
#
# Idempotent: re-running is safe and re-installs nothing already present.
#
# Environment: PYTHON  (interpreter used to create the venv; default python3.11)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/research/venvs/gtcrn"
PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[*] creating gtcrn venv at $VENV_DIR ($PYTHON)"
  "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

echo "[*] upgrading pip in gtcrn venv"
# NOTE: pip downloads of torch wheels can be extremely slow on this machine even
# on a fast network; prefer uv when available (uv pip installs far faster).
if command -v uv >/dev/null 2>&1; then pip() { uv pip --python "$VENV_PYTHON" "$@" 2>/dev/null || uv pip "$@"; }; fi
"$VENV_PY" -m pip install --quiet --upgrade pip

echo "[*] installing torch (CPU wheel) in gtcrn venv"
"$VENV_PY" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch

echo "[*] installing gtcrn runner dependencies in gtcrn venv"
"$VENV_PY" -m pip install --quiet numpy einops

echo "[*] gtcrn venv ready: $VENV_PY"
"$VENV_PY" -c "import torch, numpy, einops; print('gtcrn deps OK')"
