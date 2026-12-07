# Purpose: Test the ffmpeg I/O boundary helpers in df/io.py:
#   ensure_wav_input (pass through .wav, ffmpeg-decode anything else to a wav)
#   and encode_output (save_audio for .wav, ffmpeg-encode from a temp wav by
#   output suffix). Both raise AudioError on ffmpeg failure with the stderr
#   tail attached.
# Data & Logic Flow: tests shell out to ffmpeg to encode assets/noisy_snr0.wav
#   to a .flac fixture in tmp_path, then round-trip through the helpers and
#   assert readable output via soundfile.info; corrupt input must raise
#   AudioError. All ffmpeg-dependent tests skip only when ffmpeg is absent.
# Key Components: test_ensure_wav_input_decodes_flac,
#   test_ensure_wav_input_wav_passthrough_any_case,
#   test_ensure_wav_input_corrupt_raises_audioerror,
#   test_encode_output_wav_and_flac.

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from df.io import AudioError, ensure_wav_input, encode_output, load_audio

FIXTURE = Path("assets/noisy_snr0.wav")
FFMPEG = shutil.which("ffmpeg")


def _ffmpeg_encode(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-i", str(src), str(dst)], capture_output=True, check=True)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg binary not found on PATH")
def test_ensure_wav_input_decodes_flac(tmp_path: Path) -> None:
    flac = tmp_path / "in.flac"
    _ffmpeg_encode(FIXTURE, flac)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    out = ensure_wav_input(flac, workdir)
    assert out == workdir / "in.wav"
    assert out.is_file()
    assert sf.info(str(out)).frames > 0


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg binary not found on PATH")
def test_ensure_wav_input_wav_passthrough_any_case(tmp_path: Path) -> None:
    upper = tmp_path / "in.WAV"
    upper.write_bytes(FIXTURE.read_bytes())
    assert ensure_wav_input(upper, tmp_path) == upper
    lower = tmp_path / "in.wav"
    lower.write_bytes(FIXTURE.read_bytes())
    assert ensure_wav_input(lower, tmp_path) == lower


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg binary not found on PATH")
def test_ensure_wav_input_corrupt_raises_audioerror(tmp_path: Path) -> None:
    bad = tmp_path / "bad.flac"
    bad.write_bytes(b"not audio")
    with pytest.raises(AudioError):
        ensure_wav_input(bad, tmp_path)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg binary not found on PATH")
def test_encode_output_wav_and_flac(tmp_path: Path) -> None:
    audio, info = load_audio(str(FIXTURE))
    sr = info.sample_rate
    expected_frames = sf.info(str(FIXTURE)).frames

    wav_out = tmp_path / "out.wav"
    encode_output(audio, sr, wav_out)
    assert wav_out.is_file()
    assert sf.info(str(wav_out)).frames == expected_frames

    flac_out = tmp_path / "out.flac"
    encode_output(audio, sr, flac_out)
    assert flac_out.is_file()
    assert sf.info(str(flac_out)).frames == expected_frames
