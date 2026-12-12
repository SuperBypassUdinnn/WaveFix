#!/usr/bin/env bash
# research/scripts/build_curated_set.sh - Build the R1 curated bench fixture set.
#
# Controller ruling (1): build the curated set once into
#   ~/.cache/WaveFix/datasets/curated/ with a LICENSES.md row recorded before
#   any acquisition, and verify the dataset license via web tools.
#
# PRIMARY DATASET: a public noisy/clean speech subset was the first choice.
# Its license could not be verified through the available web tools (web search
# returned HTTP 402), so per the documented fallback the set is a documented
# synthetic+public-domain mix: clean speech drawn from the bundled CC0 freesound
# asset `assets/clean_freesound_33711.wav` (CC0 / public domain, freesound,
# verified 2026-12-08, already recorded in research/LICENSES.md), overlaid with
# CC0 freesound noise (`assets/noise_freesound_2530.wav`,
# `assets/noise_freesound_573577.wav`) at rotated SNRs, plus synthetic
# segmentation. Synthetic additions are public-domain-equivalent. No external
# download is performed, so there is no upstream URL to pin; the row in
# research/LICENSES.md documents the sources, license, and fallback rationale.
#
# Outputs (user cache, NOT committed to git):
#   ~/.cache/WaveFix/datasets/curated/{clean,noisy}/<nnn>.wav   enhance pairs
#   ~/.cache/WaveFix/datasets/curated/sep_mix_<nnn>.wav          separation mix
#   ~/.cache/WaveFix/datasets/curated/sep_vocals_<nnn>.wav       reference stems
#   ~/.cache/WaveFix/datasets/curated/sep_instrumental_<nnn>.wav
#   ~/.cache/WaveFix/datasets/curated/bench_fixtures.json         relative paths
# Committed manifest (absolute cache paths, this machine):
#   research/manifests/curated.json
#
# Idempotent: re-running regenerates the set and the manifests.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CACHE_DIR="${WAVEFIX_CACHE:-$HOME/.cache/WaveFix/datasets/curated}"
CLEAN_SRC="$REPO_ROOT/assets/clean_freesound_33711.wav"
NOISE_SRC_A="$REPO_ROOT/assets/noise_freesound_2530.wav"
NOISE_SRC_B="$REPO_ROOT/assets/noise_freesound_573577.wav"
NUM_ENHANCE=12
NUM_SEP=2
CLIP_S=5
SEED=42

mkdir -p "$CACHE_DIR/clean" "$CACHE_DIR/noisy"

echo "[*] build_curated_set: curated set -> $CACHE_DIR"
echo "[*] source clean:   $CLEAN_SRC"
echo "[*] source noise A: $NOISE_SRC_A"
echo "[*] source noise B: $NOISE_SRC_B"
echo "[*] note: synthetic+public-domain fallback (primary public dataset license not verifiable via available web tools); see research/LICENSES.md row 'curated bench dataset'"

export REPO_ROOT CACHE_DIR CLEAN_SRC NOISE_SRC_A NOISE_SRC_B NUM_ENHANCE NUM_SEP CLIP_S SEED
python3 - "$CACHE_DIR" <<'PYEOF'
import json, os, sys
import numpy as np
import wave

cache_dir = sys.argv[1]
repo_root = os.environ["REPO_ROOT"]
clean_src = os.environ["CLEAN_SRC"]
noise_a = os.environ["NOISE_SRC_A"]
noise_b = os.environ["NOISE_SRC_B"]
num_enhance = int(os.environ["NUM_ENHANCE"])
num_sep = int(os.environ["NUM_SEP"])
clip_s = int(os.environ["CLIP_S"])
seed = int(os.environ["SEED"])


def read_wav(path):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"only PCM16 wav supported, got sampwidth {sw} for {path}")
    a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return a.reshape(-1, ch).T, sr  # [C, T]


def write_wav(path, audio, sr):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    inter = np.ascontiguousarray(pcm.T).tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(int(audio.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(inter)


clean, sr = read_wav(clean_src)
noise_a, _ = read_wav(noise_a)
noise_b, _ = read_wav(noise_b)
noise_a_mono = noise_a.mean(axis=0, keepdims=True)  # [1, T]

clip_len = clip_s * sr
rng = np.random.default_rng(seed)
entries = []


def rand_segment(src, length):
    total = src.shape[1]
    if total <= length:
        out = np.zeros((src.shape[0], length), dtype=src.dtype)
        out[:, :total] = src
        return out
    start = int(rng.integers(0, total - length))
    return src[:, start:start + length]


def snr_scale(clean_seg, noise_seg, snr_db):
    cp = float(np.sum(clean_seg ** 2))
    npow = float(np.sum(noise_seg ** 2))
    scale = np.sqrt(cp / (npow + 1e-12)) * (10.0 ** (-snr_db / 20.0))
    return scale


snrs = [0.0, 5.0, 10.0]

for i in range(num_enhance):
    seg = rand_segment(clean, clip_len)
    noise_src = noise_a_mono if i % 2 == 0 else noise_b
    nseg = rand_segment(noise_src, clip_len)
    snr = snrs[i % len(snrs)]
    noisy = seg + nseg * snr_scale(seg, nseg, snr)
    peak = max(float(np.abs(seg).max()), float(np.abs(noisy).max()), 1e-9)
    if peak > 1.0:
        seg = seg / peak
        noisy = noisy / peak
    clean_name = f"clean/{i+1:03d}.wav"
    noisy_name = f"noisy/{i+1:03d}.wav"
    write_wav(os.path.join(cache_dir, clean_name), seg.astype(np.float32), sr)
    write_wav(os.path.join(cache_dir, noisy_name), noisy.astype(np.float32), sr)
    entries.append({
        "name": f"curated-enhance-{i+1:03d}",
        "noisy": noisy_name,
        "clean": clean_name,
    })

for i in range(num_sep):
    vocals = rand_segment(clean, clip_len)
    instrumental = rand_segment(noise_a_mono if i % 2 == 0 else noise_b, clip_len)
    mix = vocals + instrumental
    peak = max(float(np.abs(vocals).max()), float(np.abs(instrumental).max()), float(np.abs(mix).max()), 1e-9)
    if peak > 1.0:
        vocals = vocals / peak
        instrumental = instrumental / peak
        mix = mix / peak
    base = f"sep-{i+1:03d}"
    write_wav(os.path.join(cache_dir, f"{base}_mix.wav"), mix.astype(np.float32), sr)
    write_wav(os.path.join(cache_dir, f"{base}_vocals.wav"), vocals.astype(np.float32), sr)
    write_wav(os.path.join(cache_dir, f"{base}_instrumental.wav"), instrumental.astype(np.float32), sr)
    entries.append({
        "name": f"curated-sep-{i+1:03d}",
        "noisy": f"{base}_mix.wav",
        "stems": {"vocals": f"{base}_vocals.wav", "instrumental": f"{base}_instrumental.wav"},
    })

manifest_rel = os.path.join(cache_dir, "bench_fixtures.json")
with open(manifest_rel, "w", encoding="utf-8") as f:
    json.dump(entries, f, ensure_ascii=False, indent=2)

# Committed manifest (absolute cache paths) next to the other research manifests.
committed = os.path.join(repo_root, "research", "manifests", "curated.json")
abs_entries = []
for e in entries:
    ae = dict(e)
    if "noisy" in ae:
        ae["noisy"] = os.path.join(cache_dir, ae["noisy"])
    if "clean" in ae:
        ae["clean"] = os.path.join(cache_dir, ae["clean"])
    if "stems" in ae:
        ae["stems"] = {k: os.path.join(cache_dir, v) for k, v in ae["stems"].items()}
    abs_entries.append(ae)
with open(committed, "w", encoding="utf-8") as f:
    json.dump(abs_entries, f, ensure_ascii=False, indent=2)

print(f"[*] wrote {len(entries)} entries -> {manifest_rel}")
print(f"[*] committed manifest -> {committed}")
print(f"[*] enhance entries: {num_enhance}, separation entries: {num_sep}, sample rate: {sr} Hz, clip: {clip_s} s")
PYEOF
