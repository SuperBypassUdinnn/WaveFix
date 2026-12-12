#!/usr/bin/env bash
# research/setup_demucs.sh - Bootstrap the isolated Demucs separation venv
# at research/venvs/demucs with torch (CPU) plus `pip demucs` (MIT, upstream
# facebookresearch/demucs). The WaveFix MAIN venv stays dependency-free: torch,
# torchaudio, and demucs live only in this venv.
#
# The runner research/scripts/demucs_runner.py is launched with this venv's
# python by the SubprocessAdapter (registry entry demucs). htdemucs separation
# weights (~150 MB) are fetched by demucs itself on first run into the user
# HF cache (~/.cache/huggingface/hub/models--adefossez--HTDemucs) and are
# never committed to git.
#
# Idempotent: re-running is safe and re-installs nothing already present.
#
# Environment: PYTHON  (interpreter used to create the venv; default python3.11)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/research/venvs/demucs"
PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[*] creating demucs venv at $VENV_DIR ($PYTHON)"
  "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

echo "[*] installing torch (CPU wheel) + demucs in demucs venv"
# NOTE: pip downloads of torch wheels can be extremely slow on this machine even
# on a fast network; prefer uv when available (uv pip installs far faster).
if command -v uv >/dev/null 2>&1; then pip() { uv pip --python "$VENV_PYTHON" "$@" 2>/dev/null || uv pip "$@"; }; fi
"$VENV_PY" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch
"$VENV_PY" -m pip install --quiet demucs numpy

echo "[*] demucs venv ready: $VENV_PY"
"$VENV_PY" -c "import demucs; from demucs.pretrained import get_model; print('demucs', demucs.__version__)"
