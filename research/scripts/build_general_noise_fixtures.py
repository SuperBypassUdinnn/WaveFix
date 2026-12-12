#!/usr/bin/env python3
# Purpose: build_general_noise_fixtures — deterministic general-noise fixture
#   generator for track C research (R1.1-a). Mixes the in-repo clean speech
#   with each in-repo noise at 0/5/10 dB SNR and writes 48 kHz mono PCM_16
#   wav pairs to ``~/.cache/WaveFix/datasets/general-noise/`` plus a bench
#   format manifest at ``research/manifests/general-noise.json``.
# Data & Logic Flow: read assets/clean_freesound_33711.wav (48 kHz mono) and
#   assets/noise_freesound_2530.wav (48 kHz stereo, take channel 0) and
#   assets/noise_freesound_573577.wav (48 kHz mono, 4.9 s); per noise, trim
#   (seeded random offset) or tile (loop) to the clean length; scale the noise
#   so 10*log10(mean(clean^2)/mean(noise^2)) equals the target SNR over the
#   mixed window; noisy = clean + scaled noise; write PCM_16 wavs and one
#   manifest entry per (noise, snr) pair, all referencing the same clean wav.
#   numpy default_rng(20261208) makes every output byte-identical across runs.
# Key Components: load_mono_48k, fit_to_length, scale_to_snr, write_wav,
#   build_pairs, write_manifest, main.

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = REPO_ROOT / "assets"
CLEAN_ASSET = ASSETS / "clean_freesound_33711.wav"
NOISE_ASSETS = {
    "noise_freesound_2530": ASSETS / "noise_freesound_2530.wav",
    "noise_freesound_573577": ASSETS / "noise_freesound_573577.wav",
}
SNR_DBS = (0, 5, 10)
SEED = 20261208
TARGET_SR = 48000
CACHE_DIR = Path.home() / ".cache" / "WaveFix" / "datasets" / "general-noise"
MANIFEST = REPO_ROOT / "research" / "manifests" / "general-noise.json"


def load_mono_48k(path: Path) -> np.ndarray:
    """Load one channel of a 48 kHz wav as a float64 mono array."""
    data, sr = sf.read(str(path), dtype="float64")
    if sr != TARGET_SR:
        raise ValueError(f"{path}: expected {TARGET_SR} Hz, got {sr} Hz")
    if data.ndim == 2:
        # Stereo sources mono-convert by taking channel 0.
        data = data[:, 0]
    return np.ascontiguousarray(data, dtype=np.float64)


def fit_to_length(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Trim or tile ``noise`` to exactly ``n`` samples deterministically."""
    if len(noise) >= n:
        start = int(rng.integers(0, len(noise) - n + 1))
        return noise[start : start + n]
    reps = math.ceil(n / len(noise))
    return np.tile(noise, reps)[:n]


def scale_to_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale ``noise`` so the clean/noise power ratio equals ``snr_db``."""
    clean_power = float(np.mean(clean**2))
    noise_power = float(np.mean(noise**2))
    if noise_power <= 0.0:
        return noise.copy()
    target_power = clean_power / (10.0 ** (snr_db / 10.0))
    return noise * math.sqrt(target_power / noise_power)


def write_wav(path: Path, audio: np.ndarray) -> None:
    """Write mono 48 kHz PCM_16 wav; deterministic for identical input."""
    sf.write(str(path), audio, TARGET_SR, subtype="PCM_16")


def build_pairs(clean: np.ndarray, rng: np.random.Generator) -> list[dict[str, str]]:
    """Mix clean with each noise at each SNR; write wavs; return manifest entries."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_wav(CACHE_DIR / "clean_freesound_33711.wav", clean)
    entries: list[dict[str, str]] = []
    clean_stem = "clean_freesound_33711"
    for noise_stem, noise_path in NOISE_ASSETS.items():
        noise = fit_to_length(load_mono_48k(noise_path), len(clean), rng)
        for snr_db in SNR_DBS:
            scaled = scale_to_snr(clean, noise, float(snr_db))
            noisy = clean + scaled
            noisy_name = f"{clean_stem}__{noise_stem}__snr{int(snr_db)}.wav"
            write_wav(CACHE_DIR / noisy_name, noisy)
            entries.append(
                {
                    "name": f"general-noise_{noise_stem}_snr{int(snr_db)}",
                    "noisy": str(CACHE_DIR / noisy_name),
                    "clean": str(CACHE_DIR / "clean_freesound_33711.wav"),
                }
            )
    return entries


def write_manifest(entries: list[dict[str, str]]) -> None:
    """Write the bench-format manifest with absolute paths into the cache."""
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    missing = [p for p in (CLEAN_ASSET, *NOISE_ASSETS.values()) if not p.is_file()]
    if missing:
        names = ", ".join(str(p) for p in missing)
        print(f"ERR_ASSETS: repo assets absent, skipping mixing: {names}", file=sys.stderr)
        return 1
    clean = load_mono_48k(CLEAN_ASSET)
    rng = np.random.default_rng(SEED)
    entries = build_pairs(clean, rng)
    write_manifest(entries)
    print(f"wrote {len(entries)} pairs + clean reference to {CACHE_DIR}")
    print(f"manifest: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
