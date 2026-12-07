# Purpose: Fixture-manifest test for the research track (track C).
# Data & Logic Flow: stage the bundled audio pair next to
#   ``research/manifests/bundled.json``, then assert
#   ``df.eval.fixtures.load_fixtures`` resolves ``noisy``/``clean`` relative to
#   the manifest dir, returns 1 fixture, and carries non-empty audio.
#   Skips when the repo-root ``assets/`` is absent (nothing to stage).
# Key Components: test_load_bundled_fixtures_resolves_relative_to_manifest.

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from df.eval.fixtures import Fixture, load_fixtures

MANIFEST = Path("research/manifests/bundled.json")
REPO_ASSETS = Path("assets")
MANIFEST_ASSETS = MANIFEST.parent / "assets"


def _stage_bundled_assets() -> None:
    """Copy the bundled wavs next to the manifest so paths resolve."""
    MANIFEST_ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("noisy_snr0.wav", "clean_freesound_33711.wav"):
        dst = MANIFEST_ASSETS / name
        if not dst.exists():
            shutil.copyfile(REPO_ASSETS / name, dst)


skip_if_no_assets = pytest.mark.skipif(
    not REPO_ASSETS.is_dir(),
    reason="repo-root assets/ absent: nothing to stage next to the manifest",
)


@skip_if_no_assets
def test_load_bundled_fixtures_resolves_relative_to_manifest() -> None:
    assert MANIFEST.is_file(), f"manifest missing: {MANIFEST}"
    _stage_bundled_assets()

    fixtures = load_fixtures(MANIFEST)
    assert len(fixtures) == 1
    f = fixtures[0]
    assert isinstance(f, Fixture)
    assert f.name == "bundled"
    assert f.noisy == (MANIFEST.parent / "assets/noisy_snr0.wav").resolve()
    assert f.clean == (MANIFEST.parent / "assets/clean_freesound_33711.wav").resolve()
    assert f.noisy.read_bytes(), f"noisy audio empty: {f.noisy}"
    assert f.clean.read_bytes(), f"clean audio empty: {f.clean}"
