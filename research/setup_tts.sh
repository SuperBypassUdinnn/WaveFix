#!/usr/bin/env bash
# Idempotent bootstrap for the TTS re-synthesis stack (chatterbox-tts, Indonesian).
#
# Installs chatterbox-tts 0.1.1 into a DEDICATED research venv
# (research/venvs/tts, Python 3.12), NOT the shared venv.
#
# REASON FOR DEDICATED VENV: chatterbox-tts pulls torch 2.6 + transformers 4.46.3
# + librosa/soundfile/etc. The shared venv (research/venvs/shared) pins
# numpy==1.26.4 and librosa==0.10.2 for the roformer/gtcrn/demucs/voicefixer
# runners; installing chatterbox-tts there would disturb that stack. A dedicated
# venv is the fallback (recorded in research/LICENSES.md). torch 2.6.0+cu124 is
# hardlinked from the uv cache, so the extra venv costs near-zero additional disk
# space. uv only — never raw pip.
#
# NOTES ON PINS: chatterbox-tts 0.1.1 requires transformers==4.46.3; the model
# card's transformers==4.44.2 is unsatisfiable with the package and was dropped in
# favor of the package's own pin (recorded in the task report). torch 2.6.0 (this
# dedicated venv) differs from the repo baseline torch 2.14; the venv is isolated
# so the baseline is unaffected.
#
# Chatterbox-TTS-Indonesian weights (~532 MB) download to the HF cache on first
# use; they are never committed. Code: MIT (resemble-ai/chatterbox); base weights:
# MIT (ResembleAI/chatterbox); fine-tune: Apache-2.0
# (grandhigh/Chatterbox-TTS-Indonesian). See research/LICENSES.md.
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

uv pip install --python "$VENV/bin/python" chatterbox-tts==0.1.1 transformers==4.46.3

echo "TTS stack ready: $VENV/bin/python (chatterbox-tts 0.1.1 / grandhigh/Chatterbox-TTS-Indonesian, dedicated venv, research-only)"
