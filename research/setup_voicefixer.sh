#!/usr/bin/env bash
# research/setup_voicefixer.sh - Bootstrap the isolated VoiceFixer research venv
# at research/venvs/voicefixer with torch (CPU) plus voicefixer and its runtime
# dependencies (librosa, torchlibrosa, matplotlib, pyyaml, ...). The WaveFix
# MAIN venv stays dependency-free: voicefixer and its stack live only in this
# venv.
#
# The runner research/scripts/voicefixer_runner.py is launched with this venv's
# python by the SubprocessAdapter (registry entry voicefixer).
#
# VoiceFixer restores degraded speech (denoise + dereverb + super-res + declip)
# at 44.1 kHz. It is an offline whole-clip model; see research/scripts/
# voicefixer_runner.py for the chunk-buffering design.
#
# VoiceFixer weights (analysis + vocoder checkpoints, ~625 MB) are NOT
# downloaded here: they are fetched from Zenodo (record 5600188, CC-BY-4.0)
# into ~/.cache/voicefixer/ on first VoiceFixer use and are never committed.
# The e2e test skips unless those weights are already cached.
#
# A placeholder weights location is created under the WaveFix cache so the
# core ensure_weights() gate resolves without downloading DeepFilterNet
# weights; VoiceFixer itself resolves its own weights at ~/.cache/voicefixer/
# inside the runner.
#
# Idempotent: re-running is safe and re-installs nothing already present.
#
# Environment: PYTHON  (interpreter used to create the venv; default python3.11)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/research/venvs/voicefixer"
PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[*] creating voicefixer venv at $VENV_DIR ($PYTHON)"
  "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

echo "[*] upgrading pip in voicefixer venv"
# NOTE: pip downloads of torch wheels can be extremely slow on this machine even
# on a fast network; prefer uv when available (uv pip installs far faster).
if command -v uv >/dev/null 2>&1; then pip() { uv pip --python "$VENV_PY" "$@" 2>/dev/null || uv pip "$@"; }; fi
"$VENV_PY" -m pip install --quiet --upgrade pip

echo "[*] installing torch (CPU wheel) in voicefixer venv"
"$VENV_PY" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch

echo "[*] installing voicefixer in voicefixer venv (pulls librosa, torchlibrosa, matplotlib, pyyaml, ...)"
"$VENV_PY" -m pip install --quiet voicefixer

echo "[*] creating placeholder weights location for the core weights gate"
mkdir -p "$HOME/.cache/WaveFix/voicefixer/checkpoints"

echo "[*] voicefixer venv ready: $VENV_PY"
"$VENV_PY" -c "import torch, librosa, yaml; print('voicefixer deps OK')"
"$VENV_PY" -c "import voicefixer; print('voicefixer import OK')"
