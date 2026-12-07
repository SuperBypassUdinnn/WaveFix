#!/usr/bin/env bash
# research/scripts/download_bs_roformer_denoise.sh - Acquire the bs-roformer-denoise
#   weights (Band-Split RoFormer checkpoint, MSST-community release) for track C
#   research. Weights are NOT committed to git; they live in the user cache:
#     ~/.cache/WaveFix/models/bs-roformer-denoise/model.ckpt
#
# Source (official, pinned at download time):
#   https://huggingface.co/MrDense267/BS_Roformer_FNF2/resolve/main/model.ckpt
# License: CC-BY-SA-4.0 (per HF model card, access date 2026-12-08) — research-only;
#   share-alike weights must not become bundled defaults (spec 6.3).
# License ledger: research/LICENSES.md row `bs-roformer-denoise` was written
#   BEFORE the first download.
#
# Idempotent: re-running verifies the local copy against the recorded sha256 and
#   re-downloads only on mismatch or absence. A missing/empty EXPECTED_SHA256
#   means "trust an existing file and print its checksum for the header record".
#
# Post-download record:
#   bytes: 613634277  sha256: 1c63cb63a8d6b2996470b612ab83b4ed353518b95819bc3772ecd77577803313
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${WAVEFIX_CACHE:-$HOME/.cache/WaveFix/models}"
MODEL_DIR="$CACHE_ROOT/bs-roformer-denoise"
WEIGHT_URL="https://huggingface.co/MrDense267/BS_Roformer_FNF2/resolve/main/model.ckpt"
WEIGHT_FILE="model.ckpt"
EXPECTED_SHA256="1c63cb63a8d6b2996470b612ab83b4ed353518b95819bc3772ecd77577803313"

mkdir -p "$MODEL_DIR"
WEIGHT_PATH="$MODEL_DIR/$WEIGHT_FILE"

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

need_download=1
if [ -f "$WEIGHT_PATH" ] && [ -s "$WEIGHT_PATH" ]; then
  if [ -n "$EXPECTED_SHA256" ]; then
    actual="$(sha256_of "$WEIGHT_PATH")"
    if [ "$actual" = "$EXPECTED_SHA256" ]; then
      echo "[*] bs-roformer-denoise weights already present and verified: $WEIGHT_PATH"
      need_download=0
    else
      echo "[!] checksum mismatch for $WEIGHT_PATH (expected $EXPECTED_SHA256, got $actual); re-downloading"
      rm -f "$WEIGHT_PATH"
    fi
  else
    echo "[*] bs-roformer-denoise weights already present: $WEIGHT_PATH ($(sha256_of "$WEIGHT_PATH"))"
    echo "[!] EXPECTED_SHA256 is unset; record the printed checksum in this script's header"
    need_download=0
  fi
fi

if [ "$need_download" = 1 ]; then
  echo "[*] downloading bs-roformer-denoise weights from $WEIGHT_URL"
  echo "[*] target: $WEIGHT_PATH"
  curl -L --fail --retry 3 --connect-timeout 30 --max-time 7200 \
    -o "$WEIGHT_PATH.part" "$WEIGHT_URL"
  mv "$WEIGHT_PATH.part" "$WEIGHT_PATH"
  echo "[*] download complete: $(wc -c < "$WEIGHT_PATH") bytes, sha256=$(sha256_of "$WEIGHT_PATH")"
  echo "[!] record bytes + sha256 in this script's post-download record and set EXPECTED_SHA256"
fi

echo "[*] bs-roformer-denoise weights ready: $WEIGHT_PATH"
