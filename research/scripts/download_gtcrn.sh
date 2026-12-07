#!/usr/bin/env bash
# research/scripts/download_gtcrn.sh - Acquire the gtcrn weights (official GTCRN
#   repo checkpoint, ICASSP 2024 paper) for track C research. Weights are NOT
#   committed to git; they live in the user cache:
#     ~/.cache/WaveFix/models/gtcrn/model_trained_on_dns3.tar
#
# Source (official, pinned at download time):
#   https://github.com/Xiaobin-Rong/gtcrn/raw/main/checkpoints/model_trained_on_dns3.tar
# License: MIT (repo LICENSE, Copyright 2024 Rong Xiaobin, access date 2026-12-08).
# License ledger: research/LICENSES.md row `gtcrn` was written BEFORE the first
#   download.
#
# Idempotent: re-running verifies the local copy against the recorded sha256 and
#   re-downloads only on mismatch or absence. A missing/empty EXPECTED_SHA256
#   means "trust an existing file and print its checksum for the header record".
#
# Post-download record:
#   bytes: 579819  sha256: a630d992cf792daf4ce2bb5bcf9c4d389f740a8f09c6e0971184697fe6371b79
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${WAVEFIX_CACHE:-$HOME/.cache/WaveFix/models}"
MODEL_DIR="$CACHE_ROOT/gtcrn"
WEIGHT_URL="https://github.com/Xiaobin-Rong/gtcrn/raw/main/checkpoints/model_trained_on_dns3.tar"
WEIGHT_FILE="model_trained_on_dns3.tar"
EXPECTED_SHA256="a630d992cf792daf4ce2bb5bcf9c4d389f740a8f09c6e0971184697fe6371b79"

mkdir -p "$MODEL_DIR"
WEIGHT_PATH="$MODEL_DIR/$WEIGHT_FILE"

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

need_download=1
if [ -f "$WEIGHT_PATH" ] && [ -s "$WEIGHT_PATH" ]; then
  if [ -n "$EXPECTED_SHA256" ]; then
    actual="$(sha256_of "$WEIGHT_PATH")"
    if [ "$actual" = "$EXPECTED_SHA256" ]; then
      echo "[*] gtcrn weights already present and verified: $WEIGHT_PATH"
      need_download=0
    else
      echo "[!] checksum mismatch for $WEIGHT_PATH (expected $EXPECTED_SHA256, got $actual); re-downloading"
      rm -f "$WEIGHT_PATH"
    fi
  else
    echo "[*] gtcrn weights already present: $WEIGHT_PATH ($(sha256_of "$WEIGHT_PATH"))"
    echo "[!] EXPECTED_SHA256 is unset; record the printed checksum in this script's header"
    need_download=0
  fi
fi

if [ "$need_download" = 1 ]; then
  echo "[*] downloading gtcrn weights from $WEIGHT_URL"
  echo "[*] target: $WEIGHT_PATH"
  curl -L --fail --retry 3 --connect-timeout 30 --max-time 7200 \
    -o "$WEIGHT_PATH.part" "$WEIGHT_URL"
  mv "$WEIGHT_PATH.part" "$WEIGHT_PATH"
  echo "[*] download complete: $(wc -c < "$WEIGHT_PATH") bytes, sha256=$(sha256_of "$WEIGHT_PATH")"
  echo "[!] record bytes + sha256 in this script's post-download record and set EXPECTED_SHA256"
fi

echo "[*] gtcrn weights ready: $WEIGHT_PATH"
