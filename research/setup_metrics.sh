#!/usr/bin/env bash
# research/setup_metrics.sh - Bootstrap the isolated metrics research venv
# at research/venvs/metrics with the optional DNSMOS/PESQ dependencies
# (onnxruntime, torch, torchaudio, pesq) plus the imports the in-repo
# ``df`` package needs (loguru, soundfile, libdf) and the ONNX model
# downloader (requests), so the MAIN venv stays dependency-free.
# Idempotent: re-running is safe and re-installs nothing already present.
#
# The venv targets python3.11 because the bundled ``libdf`` pyo3 extension
# (main venv site-packages) is a cpython-311 shared object and
# ``df.scripts.dnsmos_v2`` imports ``df.io``/``df.scripts.dnsmos`` which pull
# in the full ``df`` package (config, enhance, libdf).
#
# Environment: PYTHON  (interpreter used to create the venv; default python3.11)
#
# Build notes (updated on every run):
#   - pesq 0.0.4: installed OK (wheel builds cleanly on this host's python3)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/research/venvs/metrics"
PYTHON="${PYTHON:-python3.11}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[*] creating metrics venv at $VENV_DIR ($PYTHON)"
  "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
PY_MINOR="$("$VENV_PY" -c "import sys; print(sys.version_info.minor)")"

echo "[*] upgrading pip in metrics venv"
# NOTE: pip downloads of torch wheels can be extremely slow on this machine even
# on a fast network; prefer uv when available (uv pip installs far faster).
if command -v uv >/dev/null 2>&1; then pip() { uv pip --python "$VENV_PYTHON" "$@" 2>/dev/null || uv pip "$@"; }; fi
"$VENV_PY" -m pip install --quiet --upgrade pip

echo "[*] installing onnxruntime + torch/torchaudio (CPU wheels) in metrics venv"
"$VENV_PY" -m pip install --quiet onnxruntime
"$VENV_PY" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch torchaudio

PESQ_NOTE="pesq 0.0.4: installed OK"
if ! "$VENV_PY" -m pip install --quiet pesq loguru soundfile requests; then
  PESQ_NOTE="pesq 0.0.4: BUILD FAILED on this host -> DNSMOS-only metrics venv (pesq_score stays MetricUnavailable)"
  echo "[!] $PESQ_NOTE" >&2
fi

# Make the in-repo libdf pyo3 extension importable from the metrics venv.
SITE_DIR="$VENV_DIR/lib/python3.$PY_MINOR/site-packages"
LIBDF_SRC="$ROOT_DIR/.venv/lib/python3.$PY_MINOR/site-packages/libdf"
if [ -e "$LIBDF_SRC" ] && [ ! -e "$SITE_DIR/libdf" ]; then
  echo "[*] symlinking libdf from main venv into metrics venv"
  ln -s "$LIBDF_SRC" "$SITE_DIR/libdf"
fi

echo "[*] metrics venv ready: $VENV_PY"
"$VENV_PY" -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__)"
"$VENV_PY" -c "import torch; print('torch', torch.__version__)" 2>/dev/null || true
"$VENV_PY" -c "import importlib.metadata as m; print('pesq', m.version('pesq'))" 2>/dev/null || true
