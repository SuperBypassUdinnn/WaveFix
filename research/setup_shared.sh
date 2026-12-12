#!/usr/bin/env bash
# Idempotent bootstrap for the SHARED research venv (research/venvs/shared).
#
# One venv serves ALL research runners (roformer, gtcrn, demucs, voicefixer,
# metrics) — the per-family venvs were merged because no hard dependency
# conflicts materialized and disk space matters (uv hard-links identical
# wheels from its cache, so the shared torch costs near-zero extra space).
#
# NOTE: pip downloads of torch wheels can be pathologically slow on this
# machine even on a fast network; uv is the proven fast path.
set -euo pipefail

RESEARCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$RESEARCH_DIR/venvs/shared"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required (https://docs.astral.sh/uv/); pip is pathologically slow for torch wheels here." >&2
    exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv "$VENV" --python 3.12
fi

# Core: torch CUDA (matches the main .venv wheel -> hardlinked by uv),
# plus every runner's requirements resolved together.
uv pip install --python "$VENV/bin/python" \
    torch==2.14.0 \
    numpy==1.26.4 \
    onnxruntime \
    pesq \
    demucs \
    voicefixer \
    soundfile \
    scipy \
    librosa \
    beartype \
    einops \
    rotary-embedding-torch \
    loguru \
    faster-whisper

# pip resolves torchaudio's strict torch pin away from 2.14, so install the
# wheel without deps after the main resolve (uv keeps torch 2.14 intact).
uv pip install --python "$VENV/bin/python" --no-deps torchaudio==2.11.0

# The metrics shim imports df.eval.metrics, which reaches df.io -> libdf.
# Reuse the CPython-3.12 wheel the main venv builds (same interpreter).
WHEEL=$(ls "$RESEARCH_DIR"/../target/wheels/deepfilterlib-*cp312*.whl 2>/dev/null | head -1)
if [[ -n "$WHEEL" ]]; then
    uv pip install --python "$VENV/bin/python" --reinstall-package deepfilterlib "$WHEEL"
else
    echo "note: build the pyDF wheel first (maturin build --release -m pyDF/Cargo.toml -i .venv/bin/python) if this venv must import df"
fi

echo "Shared research venv ready: $VENV/bin/python"
echo "Registry subprocess entries point at: research/venvs/shared/bin/python"
