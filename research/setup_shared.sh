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
    uv venv "$VENV" --python 3.11
fi

# Core: torch CUDA (matches the main .venv wheel -> hardlinked by uv),
# plus every runner's requirements resolved together.
uv pip install --python "$VENV/bin/python" \
    torch==2.13.0 \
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
    rotary-embedding-torch

echo "Shared research venv ready: $VENV/bin/python"
echo "Registry subprocess entries point at: research/venvs/shared/bin/python"
