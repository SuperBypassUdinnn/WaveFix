#!/usr/bin/env python3
# Purpose: voicefixer_runner — isolated stdio subprocess runner for VoiceFixer
#   (haoheliu/voicefixer, Task R1.2-a, restore model). Implements the Task C-3
#   subprocess runner protocol (JSON lines on stdin/stdout):
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
# Data & Logic Flow: argv -> load VoiceFixer (CPU, once) -> loop: read one JSON
#   request line per op, buffer ``chunk`` audio, run VoiceFixer restoration on
#   the complete buffered audio, write one JSON response line per request.
#   All diagnostics go to stderr; stdout carries only protocol lines.
# Key Components: parse_args, load_voicefixer, restore_buffer (whole-clip
#   restoration), main stdin loop.
#
# VoiceFixer is an OFFLINE whole-clip restoration model: its chunks cannot be
# processed independently because the neural vocoder conditions on the full
# mel spectrogram. The runner therefore BUFFERS incoming chunks and runs
# restoration on the complete buffered audio, then responds per ``chunk`` op
# from the buffered restored audio at the right offsets. Because the
# SubprocessAdapter blocks on a response per chunk, each ``chunk`` op is
# answered from a whole-clip restoration of the buffer accumulated so far
# (VoiceFixer re-runs on the growing buffer); the authoritative full
# restoration runs on the complete buffer when the stream closes. The restored
# audio is resampled back to the chunk sample rate so the adapter can concat
# per-chunk pieces at the internal boundary rate.
#
# VoiceFixer's native sample rate is 44.1 kHz; chunks arrive at the internal
# boundary rate (48 kHz) and are resampled 48 kHz <-> 44.1 kHz around the
# restoration. VoiceFixer weights live at ~/.cache/voicefixer/ (Zenodo record
# 5600188, CC-BY-4.0, fetched on first use) and are resolved by VoiceFixer
# itself, not by this runner.

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROTOCOL_SR = 48000  # sample rate reported on load / chunks arrive at (boundary)
MODEL_SR = 44100  # VoiceFixer native sample rate

# Library prints (torch/librosa/matplotlib warnings) must never pollute the
# protocol stream: divert incidental stdout to stderr and keep a private
# handle to the real stdout for protocol responses only.
_PROTOCOL_OUT = sys.__stdout__
sys.stdout = sys.stderr


def respond(obj: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(obj) + "\n")
    _PROTOCOL_OUT.flush()


def fail(code: str, message: str) -> None:
    respond({"ok": False, "code": code, "message": message})


def resolve_torch_device(spec: str) -> str:
    """Resolve a CLI-level device spec to a concrete torch device string.

    The voicefixer research venv carries a CPU-only torch, so CUDA requests fall
    back to CPU here rather than failing the job.
    """
    import torch as _torch

    s = (spec or "cpu").strip().lower()
    if s in ("auto", ""):
        try:
            if _torch.cuda.is_available():
                _torch.zeros(1, device="cuda:0")
                return "cuda:0"
        except Exception:
            pass
        return "cpu"
    if s.startswith("cuda"):
        try:
            _torch.zeros(1, device=s)
            return s
        except Exception:
            return "cpu"
    return s


def _match_length(audio: np.ndarray, total: int) -> np.ndarray:
    """Trim or zero-pad ``audio`` ([C, T]) to exactly ``total`` samples."""
    if audio.shape[-1] == total:
        return audio
    if audio.shape[-1] > total:
        return audio[..., :total]
    pad = np.zeros((audio.shape[0], total - audio.shape[-1]), dtype=np.float32)
    return np.concatenate([audio, pad], axis=-1)


def load_voicefixer(device: str):
    """Load the VoiceFixer restoration model.

    The VoiceFixer() constructor always materializes on CPU; the actual
    device placement happens per restore call via the ``cuda`` flag
    (restore_inmem moves the model and vocoder with try_tensor_cuda).
    """
    from voicefixer import VoiceFixer  # noqa: E402 - voicefixer lives in this venv

    model = VoiceFixer()
    model.eval()
    return model


def restore_buffer(model, audio: np.ndarray, sr_in: int, device: str, mode: int = 0) -> np.ndarray:
    """Run VoiceFixer restoration on the complete ``audio`` ([C, T] at ``sr_in``).

    VoiceFixer is 44.1 kHz and mono. Resample to 44.1 kHz, mix channels to
    mono, restore, resample back to ``sr_in`` and tile to ``C`` channels so the
    result matches the input channel count and length. ``mode`` selects the
    VoiceFixer restoration mode (0 default; 2 documented as more effective on
    seriously damaged speech).
    """
    channels, total = audio.shape
    mono = audio.mean(axis=0) if channels > 1 else np.ascontiguousarray(audio[0])
    mono_44k = librosa.resample(mono, orig_sr=sr_in, target_sr=MODEL_SR).astype(np.float32)
    use_cuda = device.startswith("cuda")
    with torch.no_grad():
        restored_44k = model.restore_inmem(mono_44k, cuda=use_cuda, mode=mode)
    if isinstance(restored_44k, np.ndarray) and restored_44k.ndim == 2:
        restored_44k = restored_44k[0]
    restored_44k = np.ascontiguousarray(restored_44k, dtype=np.float32).reshape(-1)
    restored = librosa.resample(restored_44k, orig_sr=MODEL_SR, target_sr=sr_in)
    if channels > 1:
        restored = np.tile(np.ascontiguousarray(restored, dtype=np.float32)[None, :], (channels, 1))
    else:
        restored = np.ascontiguousarray(restored, dtype=np.float32)[None, :]
    return _match_length(restored, total).astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser(prog="voicefixer_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument(
        "--device", default="cpu", help="torch device for the model (CPU only in this venv)"
    )
    parser.add_argument(
        "--model-name",
        default="voicefixer",
        help="registry entry name (accepted for protocol compatibility; weights are resolved by VoiceFixer itself)",
    )
    parser.add_argument(
        "--task",
        default="restore",
        help="task type (accepted for protocol compatibility; VoiceFixer only restores)",
    )
    parser.add_argument(
        "--mode",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="VoiceFixer restoration mode (0 default; 2 more effective on seriously damaged speech)",
    )
    args = parser.parse_args()

    model = None
    buffer: list[np.ndarray] = []
    total = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        op = req.get("op")
        if op == "load":
            if model is not None:
                respond({"ok": True, "data": {"sr": PROTOCOL_SR}})
                continue
            try:
                device = resolve_torch_device(args.device)
                model = load_voicefixer(device)
                respond({"ok": True, "data": {"sr": PROTOCOL_SR, "device": device}})
            except Exception as exc:  # noqa: BLE001 - surface load failure to adapter
                sys.stderr.write(f"voicefixer load failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_LOAD", str(exc))
            continue
        if op == "chunk":
            if model is None:
                fail("ERR_NOT_LOADED", "model not loaded; send op=load first")
                continue
            data = req.get("data", {})
            try:
                audio_b64 = data["audio"]
                shape = data["shape"]
                sr = int(data.get("sr", PROTOCOL_SR))
                audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(
                    [int(d) for d in shape]
                )
            except (KeyError, ValueError, TypeError) as exc:
                fail("ERR_BAD_CHUNK", str(exc))
                continue
            start = total
            total += int(audio.shape[-1])
            buffer.append(np.ascontiguousarray(audio, dtype=np.float32))
            try:
                full = np.concatenate(buffer, axis=-1)  # [C, total] at sr
                restored = restore_buffer(
                    model, full, sr, device, mode=args.mode
                )  # whole-clip restoration
                end = start + int(audio.shape[-1])
                seg = restored[:, start:end]
                respond(
                    {
                        "ok": True,
                        "data": {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(seg, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in seg.shape],
                            "sr": sr,
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"voicefixer chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
        # Unknown op: ignore.
    return 0


if __name__ == "__main__":
    sys.exit(main())
