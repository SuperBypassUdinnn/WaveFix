#!/usr/bin/env bash
# Idempotent bootstrap for the TTS re-synthesis stack (XTTS-v2).
#
# Installs coqui-tts (the maintained fork of unmaintained `TTS`) into a DEDICATED
# research venv (research/venvs/tts, Python 3.12), NOT the shared venv.
#
# REASON FOR DEDICATED VENV: coqui-tts 0.28.0 requires numpy>=2.x and pulls in a
# heavy transformer/tensorboard stack. The shared venv (research/venvs/shared)
# pins numpy==1.26.4 and librosa==0.10.2 for the roformer/gtcrn/demucs/voicefixer
# runners; installing coqui-tts there upgraded numpy to 2.5.5 and changed librosa,
# a real dependency conflict. Per the task brief, the conflict was not forced — a
# dedicated venv is the fallback (recorded in research/LICENSES.md and the task
# report). torch==2.14.0+cu130 is hardlinked from the uv cache, so the extra venv
# costs near-zero additional disk space.
#
# XTTS-v2 weights (~1.5 GB) download to the HF cache on first use; they are never
# committed. XTTS-v2 is Coqui Public Model License (CPML) — NON-COMMERCIAL,
# research-only per spec 6.3; it can never be a bundled default. See research/LICENSES.md.
#
# Usage: source or run this script; it requires uv.
set -euo pipefail

RESEARCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$RESEARCH_DIR/venvs/tts"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required (https://docs.astral.sh/uv/)." >&2
    exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv "$VENV" --python 3.12
fi

uv pip install --python "$VENV/bin/python" coqui-tts

echo "TTS stack ready: $VENV/bin/python (coqui-tts / XTTS-v2, dedicated venv, research-only)"
