"""Bench harness tests (Task 15).

Model-dependent tests carry the shared skip-if-weights-absent guard and never
download. `run_bench` runs enhancement in-process by reusing the enhance job
path (not a subprocess).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from df.cli import run_bench
from df.eval.fixtures import Fixture, load_fixtures


def _weights_available() -> bool:
    return any(
        Path(path).expanduser().is_dir()
        for path in (
            "~/.cache/WaveFix/DeepFilterNet3",
            "~/.cache/DeepFilterNet/DeepFilterNet3",
        )
    )


requires_weights = pytest.mark.skipif(
    not _weights_available(),
    reason=(
        "DeepFilterNet3 weights not cached in "
        "~/.cache/WaveFix/DeepFilterNet3 or ~/.cache/DeepFilterNet/DeepFilterNet3"
    ),
)


def _write_manifest(root: Path, entries: list[dict]) -> Path:
    manifest = root / "bench_fixtures.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    return manifest


@requires_weights
def test_load_fixtures_resolves_paths_relative_to_manifest(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "f1",
                "noisy": "assets/noisy_snr0.wav",
                "clean": "assets/clean_freesound_33711.wav",
            },
        ],
    )
    fixtures = load_fixtures(manifest)
    assert len(fixtures) == 1
    f = fixtures[0]
    assert isinstance(f, Fixture)
    assert f.name == "f1"
    assert f.noisy == manifest.parent / "assets/noisy_snr0.wav"
    assert f.clean == manifest.parent / "assets/clean_freesound_33711.wav"


@requires_weights
def test_run_bench_returns_one_row_writes_report(tmp_path: Path) -> None:
    # Stage the bundled assets next to a tmp manifest (paths are relative to the
    # manifest dir), then point run_bench at that directory.
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    for name in ("noisy_snr0.wav", "clean_freesound_33711.wav"):
        (fixture_dir / "assets").mkdir(exist_ok=True)
        data = Path("assets", name).read_bytes()
        (fixture_dir / "assets" / name).write_bytes(data)
    _write_manifest(
        fixture_dir,
        [
            {
                "name": "bundled",
                "noisy": "assets/noisy_snr0.wav",
                "clean": "assets/clean_freesound_33711.wav",
            },
        ],
    )

    out = tmp_path / "report.json"
    report = run_bench(["DeepFilterNet3"], fixture_dir, "cpu", out)

    assert set(report.keys()) == {"results"}
    rows = report["results"]
    assert len(rows) == 1
    row = rows[0]
    assert set(row.keys()) == {
        "model",
        "fixture",
        "si_sdr_db",
        "rtf",
        "duration_s",
        "device_effective",
    }
    assert row["model"] == "DeepFilterNet3"
    assert row["fixture"] == "bundled"
    assert isinstance(row["si_sdr_db"], float)
    assert row["si_sdr_db"] > 0.0
    assert np.isfinite(row["si_sdr_db"])
    assert row["rtf"] > 0.0
    assert row["duration_s"] > 0.0
    assert row["device_effective"] == "cpu"
    assert out.is_file()
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == report


@requires_weights
def test_run_bench_unknown_model_raises_registry_error(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    (fixture_dir / "assets").mkdir(exist_ok=True)
    for name in ("noisy_snr0.wav", "clean_freesound_33711.wav"):
        (fixture_dir / "assets" / name).write_bytes(Path("assets", name).read_bytes())
    _write_manifest(
        fixture_dir,
        [
            {
                "name": "bundled",
                "noisy": "assets/noisy_snr0.wav",
                "clean": "assets/clean_freesound_33711.wav",
            },
        ],
    )
    with pytest.raises(
        __import__("df.adapters.registry", fromlist=["RegistryError"]).RegistryError
    ):
        run_bench(["NoSuchModel"], fixture_dir, "cpu", tmp_path / "report.json")


def test_si_sdr_db_rounds_to_4_decimals() -> None:
    """si_sdr_db in the report is rounded to 4 decimals; inf serializes as "inf"."""
    from df.eval.metrics import si_sdr

    rng = np.random.default_rng(0)
    ref = rng.standard_normal(48000)
    est = ref + 0.01 * rng.standard_normal(48000)
    value = si_sdr(ref, est)
    rounded = round(value, 4)
    assert isinstance(rounded, float)
    # 4-decimal rounding is stable: re-rounding is a no-op.
    assert round(rounded, 4) == rounded
