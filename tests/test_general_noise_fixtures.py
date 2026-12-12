# Purpose: General-noise fixture test for track C research (R1.1-a).
#   Runs the committed generator, loads research/manifests/general-noise.json
#   via df.eval.fixtures.load_fixtures, asserts >= 6 pairs, 48 kHz mono audio
#   with matching noisy/clean lengths, SNR within tolerance of each target,
#   and byte-stable regeneration under the fixed seed. Skips mixing when the
#   repo-root assets/ is absent.
# Key Components: test_general_noise_manifest_loads_six_pairs,
#   test_general_noise_pair_lengths_and_format, test_general_noise_snr_matches_target,
#   test_general_noise_regeneration_is_byte_stable.

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "assets"
SCRIPT = REPO_ROOT / "research" / "scripts" / "build_general_noise_fixtures.py"
MANIFEST = REPO_ROOT / "research" / "manifests" / "general-noise.json"
CACHE_DIR = Path.home() / ".cache" / "WaveFix" / "datasets" / "general-noise"
SNR_DBS = (0, 5, 10)
NOISE_STEMS = ("noise_freesound_2530", "noise_freesound_573577")
TOL_DB = 0.5
TARGET_SR = 48000

REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)
# Imported after the path fix above; DeepFilterNet/df must be importable via
# PYTHONPATH (set by the verification gate) or the repo-root sys.path entry.
from df.eval.fixtures import load_fixtures  # noqa: E402


def _expected_entries() -> set[str]:
    return {f"general-noise_{stem}_snr{snr}" for stem in NOISE_STEMS for snr in SNR_DBS}


def _expected_snr(name: str) -> int:
    return int(name.rsplit("_snr", 1)[1])


def _run_generator() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=REPO_ROOT, text=True, capture_output=True
    )
    assert res.returncode == 0, f"generator failed:\n{res.stderr}\n{res.stdout}"


def _snapshot() -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in sorted(CACHE_DIR.glob("*.wav"))}


skip_if_no_assets = pytest.mark.skipif(
    not ASSETS.is_dir(),
    reason="repo-root assets/ absent: nothing to mix",
)


@skip_if_no_assets
def test_general_noise_manifest_loads_six_pairs() -> None:
    _run_generator()
    assert MANIFEST.is_file(), f"manifest missing: {MANIFEST}"
    fixtures = load_fixtures(MANIFEST)
    assert len(fixtures) >= 6, f"expected >= 6 fixtures, got {len(fixtures)}"
    names = {f.name for f in fixtures}
    assert _expected_entries() <= names, f"missing entries: {_expected_entries() - names}"
    for f in fixtures:
        assert f.noisy.is_file(), f"noisy wav missing: {f.noisy}"
        assert f.clean.is_file(), f"clean wav missing: {f.clean}"
        assert str(f.noisy).startswith(str(CACHE_DIR))
        assert str(f.clean).startswith(str(CACHE_DIR))


@skip_if_no_assets
def test_general_noise_pair_lengths_and_format() -> None:
    _run_generator()
    fixtures = load_fixtures(MANIFEST)
    assert fixtures, "no fixtures loaded"
    clean_ref = None
    for f in fixtures:
        noisy, noisy_sr = sf.read(str(f.noisy))
        clean, clean_sr = sf.read(str(f.clean))
        assert noisy_sr == clean_sr == TARGET_SR, f"bad sample rate: {f.name}"
        assert noisy.ndim == 1 and clean.ndim == 1, f"not mono: {f.name}"
        assert len(noisy) == len(clean) > 0, f"length mismatch: {f.name}"
        clean_ref = clean
    assert clean_ref is not None
    assert len(clean_ref) == 508591, f"unexpected clean length: {len(clean_ref)}"


@skip_if_no_assets
def test_general_noise_snr_matches_target() -> None:
    _run_generator()
    fixtures = load_fixtures(MANIFEST)
    for f in fixtures:
        if f.name not in _expected_entries():
            continue
        noisy, _ = sf.read(str(f.noisy))
        clean, _ = sf.read(str(f.clean))
        noise = noisy - clean
        measured = 10.0 * math.log10(float(np.mean(clean**2)) / float(np.mean(noise**2)))
        assert abs(measured - _expected_snr(f.name)) <= TOL_DB, (
            f"snr drift for {f.name}: measured {measured:.2f} dB"
        )


@skip_if_no_assets
def test_general_noise_regeneration_is_byte_stable() -> None:
    _run_generator()
    first = _snapshot()
    manifest_first = MANIFEST.read_bytes()
    _run_generator()
    second = _snapshot()
    assert second == first, "regenerated wavs are not byte-identical to first run"
    assert MANIFEST.read_bytes() == manifest_first, "manifest is not byte-stable"
    assert set(second) == {
        CACHE_DIR / "clean_freesound_33711.wav",
        *(
            CACHE_DIR / f"clean_freesound_33711__{stem}__snr{snr}.wav"
            for stem in NOISE_STEMS
            for snr in SNR_DBS
        ),
    }
