"""Cascade runner tests (Task C-8).

Fully offline: two fake subprocess runners (see ``tests/fixtures/``) chain their
output forward, so no real weights, GPU, or network are required. One runner
speaks 48000 Hz, the other 44100 Hz, which exercises the "resample inserted only
when stage rates differ" rule.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research" / "scripts"))

from cascade_runner import run_cascade  # noqa: E402  (cascade_runner exists only after implementation)

from df.adapters.registry import ModelSpec

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE_A = FIXTURES / "fake_cascade_runner_a.py"  # 48000 Hz, gain 0.5
FAKE_B = FIXTURES / "fake_cascade_runner_b.py"  # 44100 Hz, gain 2.0


def _write_wav(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    """Write a mono/stereo PCM16 wav from a [C, T] float32 array."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    interleaved = np.ascontiguousarray(pcm.T).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(audio.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(interleaved)


def _cascade_spec(tmp_path: Path, name: str, runner: Path) -> ModelSpec:
    """Registry spec for a fake enhance model backed by a fake runner."""
    weights = tmp_path / f"{name}.ckpt"
    weights.write_bytes(b"fake-weights")
    return ModelSpec(
        name=name,
        task="enhance",
        adapter="subprocess",
        weights=str(weights),
        license="test",
        version="1.0.0",
        isolation="subprocess",
        runner=str(runner),
        venv_python=sys.executable,
    )


def _install_cascade_models(monkeypatch, specs: list[ModelSpec]) -> None:
    """Monkeypatch registry resolution so ``run_cascade`` drives the fake runners."""
    by_name = {spec.name: spec for spec in specs}

    def resolve(name: str):
        if name in by_name:
            return by_name[name]
        from df.adapters.registry import RegistryError

        raise RegistryError(f"Unknown model {name!r}. Available models: {', '.join(by_name)}")

    monkeypatch.setattr("cascade_runner.resolve_model", resolve)


def _write_enhance_manifest(tmp_path: Path, name: str, wav: Path) -> Path:
    manifest = tmp_path / "bench_fixtures.json"
    manifest.write_text(
        json.dumps([{"name": name, "noisy": str(wav), "clean": str(wav)}]),
        encoding="utf-8",
    )
    return manifest


def _samples_from_log(log_path: Path) -> list[int]:
    return [int(line) for line in log_path.read_text(encoding="utf-8").split()]


def test_cascade_feeds_output_forward_without_resample_when_rates_match(
    tmp_path: Path, monkeypatch
) -> None:
    """48000 -> 48000 chain (two distinct models on the same 48000 Hz runner):
    the combined gain is a constant scale, so si_sdr vs the clean copy is inf,
    both stages run at 48000, and no resample is inserted anywhere."""
    spec_a = _cascade_spec(tmp_path, "fake-cascade-a", FAKE_A)
    spec_a2 = _cascade_spec(tmp_path, "fake-cascade-a-2", FAKE_A)
    _install_cascade_models(monkeypatch, [spec_a, spec_a2])

    log = tmp_path / "sr.txt"
    monkeypatch.setenv("CASCADE_TEST_SR_LOG_A", str(log))

    rng = np.random.default_rng(7)
    n = int(3.0 * 48000)
    audio = np.stack([0.4 * rng.standard_normal(n)] * 2)
    wav = tmp_path / "noisy.wav"
    _write_wav(wav, audio)
    manifest = _write_enhance_manifest(tmp_path, "song1", wav)
    out = tmp_path / "report.json"

    report = run_cascade([["fake-cascade-a", "fake-cascade-a-2"]], manifest, "cpu", out)

    assert out.is_file()
    assert report["results"]
    row = report["results"][0]
    assert row["chain"] == "fake-cascade-a -> fake-cascade-a-2"
    assert row["fixture"] == "song1"
    assert row["device_effective"] == "cpu"
    assert row["rtf"] > 0.0
    assert row["duration_s"] > 0.0
    assert row["si_sdr_db"] == "inf"  # constant gain cancels in si_sdr
    assert [stage["model"] for stage in row["stages"]] == ["fake-cascade-a", "fake-cascade-a-2"]
    assert all(stage["device_effective"] == "cpu" for stage in row["stages"])
    assert all(stage["sample_rate"] == 48000 for stage in row["stages"])
    # Same sample rate throughout: no resample inserted anywhere.
    assert log.is_file()
    assert _samples_from_log(log) == [48000, 48000]


def test_cascade_inserts_resample_only_when_stage_rates_differ(tmp_path: Path, monkeypatch) -> None:
    """48000 -> 44100 chain: stage A runs at 48000, stage B is fed a resampled
    44100 signal (log shows 44100 only), and the 0.5 * 2.0 gains still cancel
    after resampling (resampling is linear), so si_sdr vs the clean resampled to
    44100 is inf."""
    spec_a = _cascade_spec(tmp_path, "fake-cascade-a", FAKE_A)
    spec_b = _cascade_spec(tmp_path, "fake-cascade-b", FAKE_B)
    _install_cascade_models(monkeypatch, [spec_a, spec_b])

    log_a = tmp_path / "sr_a.txt"
    log_b = tmp_path / "sr_b.txt"
    monkeypatch.setenv("CASCADE_TEST_SR_LOG_A", str(log_a))
    monkeypatch.setenv("CASCADE_TEST_SR_LOG_B", str(log_b))

    rng = np.random.default_rng(11)
    n = int(3.0 * 48000)
    audio = np.stack([0.4 * rng.standard_normal(n)] * 2)
    wav = tmp_path / "noisy.wav"
    _write_wav(wav, audio)
    manifest = _write_enhance_manifest(tmp_path, "song1", wav)
    out = tmp_path / "report.json"

    report = run_cascade([["fake-cascade-a", "fake-cascade-b"]], manifest, "cpu", out)

    row = report["results"][0]
    # Resampling is linear: 0.5 * 2.0 cancels (bit-exact on this build), so
    # si_sdr vs the clean resampled to 44100 is "inf" or near-perfect finite.
    si = row["si_sdr_db"]
    assert si == "inf" or (isinstance(si, float) and np.isfinite(si) and si > 40.0)
    stages = row["stages"]
    assert stages[0]["sample_rate"] == 48000
    assert stages[1]["sample_rate"] == 44100
    assert _samples_from_log(log_a) == [48000]
    assert _samples_from_log(log_b) == [44100]


def test_cascade_single_stage_passes_through(tmp_path: Path, monkeypatch) -> None:
    """A single-model chain behaves like a plain enhance bench row."""
    spec_a = _cascade_spec(tmp_path, "fake-cascade-a", FAKE_A)
    _install_cascade_models(monkeypatch, [spec_a])

    log_a = tmp_path / "sr_a.txt"
    monkeypatch.setenv("CASCADE_TEST_SR_LOG_A", str(log_a))

    rng = np.random.default_rng(3)
    n = int(2.0 * 48000)
    audio = np.stack([0.3 * rng.standard_normal(n)] * 2)
    wav = tmp_path / "noisy.wav"
    _write_wav(wav, audio)
    manifest = _write_enhance_manifest(tmp_path, "song1", wav)
    out = tmp_path / "report.json"

    report = run_cascade([["fake-cascade-a"]], manifest, "cpu", out)

    row = report["results"][0]
    assert row["chain"] == "fake-cascade-a"
    assert row["si_sdr_db"] == "inf"  # si_sdr is scale-invariant: 0.5 * x vs x is "inf"
    assert row["rtf"] > 0.0
    assert row["duration_s"] > 0.0
    assert len(row["stages"]) == 1
    assert row["stages"][0]["sample_rate"] == 48000
    assert _samples_from_log(log_a) == [48000]
