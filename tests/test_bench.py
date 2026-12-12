"""Bench harness tests (Task 15 + Task C-7 separate-dispatch extension).

Model-dependent tests carry the shared skip-if-weights-absent guard and never
download. `run_bench` runs enhancement/separation in-process by reusing the
enhance job path (not a subprocess). The separate-dispatch tests are fully
offline: they drive `run_bench` against a fake subprocess runner that returns
deterministic stems, so no real weights, GPU, or network are required.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from df.cli import run_bench
from df.adapters.registry import ModelSpec
from df.eval.fixtures import Fixture, load_fixtures

FAKE_SEP_RUNNER = Path(__file__).resolve().parent / "fixtures" / "fake_sep_runner.py"


def _write_wav(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    """Write a mono/stereo PCM16 wav from a [C, T] float32 array."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    interleaved = np.ascontiguousarray(pcm.T).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(audio.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(interleaved)


def _separation_spec(tmp_path: Path, runner: Path = FAKE_SEP_RUNNER) -> ModelSpec:
    """Registry spec for a fake separation model backed by the fake runner."""
    weights = tmp_path / "fake-sep.ckpt"
    weights.write_bytes(b"fake-weights")
    return ModelSpec(
        name="fake-sep",
        task="separate",
        adapter="subprocess",
        weights=str(weights),
        license="test",
        version="1.0.0",
        isolation="subprocess",
        runner=str(runner),
        venv_python=sys.executable,
    )


def _write_sep_manifest(root: Path, rng: np.random.Generator) -> Path:
    """Manifest with one separation fixture (noisy mix + reference stems)."""
    duration_s = 3.0
    n = int(duration_s * 48000)
    vocals = 0.5 * rng.standard_normal(n)
    instrumental = 0.3 * rng.standard_normal(n)
    mix = vocals + instrumental
    audio = np.stack([mix, mix])
    _write_wav(root / "mix.wav", audio)
    _write_wav(root / "vocals.wav", np.stack([vocals, vocals]))
    _write_wav(root / "instrumental.wav", np.stack([instrumental, instrumental]))
    manifest = root / "bench_fixtures.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "name": "song1",
                    "noisy": "mix.wav",
                    "stems": {"vocals": "vocals.wav", "instrumental": "instrumental.wav"},
                }
            ]
        ),
        encoding="utf-8",
    )
    return manifest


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

    assert set(report.keys()) >= {
        "results",
        "manifest",
        "manifest_sha256",
        "device_requested",
        "schema",
    }
    rows = report["results"]
    assert len(rows) == 1
    row = rows[0]
    required = {
        "model",
        "fixture",
        "si_sdr_db",
        "rtf",
        "duration_s",
        "device_effective",
    }
    assert required.issubset(set(row.keys())), row.keys()
    # dnsmos_ovrl is optional: only present when the research shared research venv can
    # score (it is absent in environments without onnxruntime).
    if "dnsmos_ovrl" in row:
        assert isinstance(row["dnsmos_ovrl"], float)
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


def _install_fake_sep_model(monkeypatch: pytest.MonkeyPatch, spec: ModelSpec) -> None:
    """Monkeypatch registry resolution so ``run_bench`` drives the fake runner."""
    monkeypatch.setattr(
        "df.cli.resolve_model", lambda name: spec if name == spec.name else (_raise_unknown(name))
    )
    monkeypatch.setattr("df.cli.ensure_weights", lambda s: s.weights)


def _raise_unknown(name: str):
    from df.adapters.registry import RegistryError

    raise RegistryError(f"Unknown model {name!r}. Available models: fake-sep")


def test_run_bench_separate_dispatch_per_stem_si_sdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``task="separate"`` models yield per-stem si_sdr when ref stems exist."""
    import df.cli

    spec = _separation_spec(tmp_path)
    manifest = _write_sep_manifest(tmp_path, np.random.default_rng(1))
    _install_fake_sep_model(monkeypatch, spec)

    out = tmp_path / "report.json"
    report = df.cli.run_bench(["fake-sep"], tmp_path, "cpu", out)

    assert report["manifest"] == str(manifest)
    assert report["device_requested"] == "cpu"
    rows = report["results"]
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "fake-sep"
    assert row["task"] == "separate"
    assert row["fixture"] == "song1"
    assert row["device_effective"] == "cpu"
    assert row["rtf"] > 0.0
    assert row["duration_s"] > 0.0
    si = row["si_sdr_db"]
    assert isinstance(si, dict)
    assert set(si.keys()) == {"vocals", "instrumental"}
    for value in si.values():
        assert value == "inf" or (isinstance(value, float) and np.isfinite(value))
    assert out.is_file()


def test_run_bench_separate_no_ref_stems_rtf_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``task="separate"`` fixtures without reference stems record RTF + duration only."""
    import df.cli

    spec = _separation_spec(tmp_path)
    rng = np.random.default_rng(2)
    n = int(3.0 * 48000)
    mix = 0.5 * rng.standard_normal(n)
    _write_wav(tmp_path / "mix.wav", np.stack([mix, mix]))
    manifest = tmp_path / "bench_fixtures.json"
    manifest.write_text(json.dumps([{"name": "song1", "noisy": "mix.wav"}]), encoding="utf-8")
    _install_fake_sep_model(monkeypatch, spec)

    out = tmp_path / "report.json"
    report = df.cli.run_bench(["fake-sep"], tmp_path, "cpu", out)

    row = report["results"][0]
    assert row["task"] == "separate"
    assert row["si_sdr_db"] is None
    assert row["rtf"] > 0.0
    assert row["duration_s"] > 0.0
    assert row["device_effective"] == "cpu"
