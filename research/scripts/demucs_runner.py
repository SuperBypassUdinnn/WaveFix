#!/usr/bin/env python3
# Purpose: demucs_runner — isolated stdio subprocess runner for the Demucs
#   separation baseline (Task C-6). Implements the Task C-3 subprocess runner
#   protocol (JSON lines on stdin/stdout), extended with the multi-output form:
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"stems": {"<stem-name>": {"audio": <base64 float32 LE>,
#           "shape": [C,T], "sr": <int>}, ...}}}
#   Returns at least `vocals` and `no_vocals` per the Task 5 multi-output form;
#   stem names come from the Demucs model sources plus the derived no_vocals
#   stem. Every stem is trimmed/padded to the input length, so each stem carries
#   exactly input-length samples. Demucs (MIT) and torch live in the isolated
#   research/venvs/demucs venv (see research/setup_demucs.sh); the WaveFix main
#   venv stays dependency-free. htdemucs weights are fetched by demucs on first
#   run into the user HF cache and never committed to git.
# Data & Logic Flow: argv -> demucs Separator/model (loaded once at op=load) ->
#   loop: read one JSON request line, upmix chunk to stereo, separate via
#   demucs apply_model, emit {"vocals": pred, "no_vocals": mix - vocals} stem
#   dict per chunk; write one JSON response line per request.
# Key Components: parse_args, load_model, separate_chunk, main stdin loop.

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_NAME = "htdemucs"
DEVICE_DEFAULT = "cpu"
OVERLAP = 0.25


# Library prints (torch/attention warnings) must never pollute the
# protocol stream: divert incidental stdout to stderr and keep a
# private handle to the real stdout for protocol responses only.
_PROTOCOL_OUT = sys.__stdout__
sys.stdout = sys.stderr


def respond(obj: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(obj) + "\n")
    _PROTOCOL_OUT.flush()


def fail(code: str, message: str) -> None:
    respond({"ok": False, "code": code, "message": message})


def _load_model(device: str, model_name: str = MODEL_NAME):
    # Imported inside the runner venv only; demucs is not a main-venv dep.
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    # The registry entry name (e.g. ``demucs``) need not equal a valid demucs
    # model/bag name (``htdemucs``); fall back to the default bundle when the
    # requested name is not loadable.
    try:
        model = get_model(model_name)
    except Exception:
        model = get_model(MODEL_NAME)
    return model, apply_model, int(getattr(model, "samplerate", 44100))


def _fix_length(tensor: torch.Tensor, total: int) -> torch.Tensor:
    """Trim or right-pad ``tensor`` [..., T] to exactly ``total`` samples."""
    length = tensor.shape[-1]
    if length == total:
        return tensor
    if length > total:
        return tensor[..., :total]
    pad = torch.zeros(*tensor.shape[:-1], total - length, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad], dim=-1)


def separate_chunk(model, apply_model, device, audio: np.ndarray, sr: int) -> dict:
    """Separate one chunk ``audio`` [C, T] float32 at ``sr``.

    Returns {"<stem>": {"audio": bytes, "shape": [C, T], "sr": sr}, ...} with
    at least ``vocals`` and ``no_vocals`` (mix minus vocals), each
    input-length.
    """
    channels, total = audio.shape
    device_torch = torch.device(device)
    if channels == 1:
        mix = np.concatenate([audio, audio], axis=0)  # mono -> stereo
    elif channels >= 2:
        mix = audio[:2]
    else:
        mix = audio
    tensor = torch.from_numpy(np.ascontiguousarray(mix, dtype="<f4"))[None].to(
        device_torch
    )  # [1, 2, T]

    with torch.no_grad():
        sources = apply_model(
            model, tensor, device=device_torch, split=True, overlap=OVERLAP, progress=False
        )  # [1, S, 2, T]
    sources = sources[0]  # [S, 2, T]
    mix_t = torch.from_numpy(np.ascontiguousarray(mix, dtype="<f4")).to(device_torch)  # [2, T]

    stems: dict[str, dict] = {}
    source_names = list(getattr(model, "sources", []) or [])
    vocals_idx = source_names.index("vocals") if "vocals" in source_names else None

    def _emit(name: str, stem_t: torch.Tensor) -> None:
        stem = _fix_length(stem_t.detach().cpu(), total).numpy().astype(np.float32)
        stems[name] = {
            "audio": base64.b64encode(np.ascontiguousarray(stem, dtype="<f4").tobytes()).decode(
                "ascii"
            ),
            "shape": [int(d) for d in stem.shape],
            "sr": int(sr),
        }

    if vocals_idx is not None:
        vocals = sources[vocals_idx]
        _emit("vocals", vocals)
        _emit("no_vocals", mix_t - vocals)
    else:
        # Fallback: expose every model stem as-is.
        for index, name in enumerate(source_names):
            _emit(name, sources[index])
    return stems


def main() -> int:
    parser = argparse.ArgumentParser(prog="demucs_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument("--device", default=DEVICE_DEFAULT, help="torch device for the model")
    parser.add_argument("--model", default=MODEL_NAME, help="demucs model name/bag")
    parser.add_argument(
        "--model-name",
        default=None,
        help="alias for --model (used by the SubprocessAdapter)",
    )
    parser.add_argument(
        "--task",
        default="separate",
        help="task type (accepted for protocol compatibility)",
    )
    args = parser.parse_args()

    model = None
    apply_model = None
    model_sr = 44100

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
                respond({"ok": True, "data": {"sr": model_sr}})
                continue
            try:
                model_name = args.model_name or args.model
                model, apply_model, model_sr = _load_model(args.device, model_name)
                model.to(torch.device(args.device))
                respond({"ok": True, "data": {"sr": model_sr}})
            except Exception as exc:  # noqa: BLE001 - surface load failure to adapter
                sys.stderr.write(f"demucs load failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_LOAD", str(exc))
            continue
        if op == "chunk":
            if model is None or apply_model is None:
                fail("ERR_NOT_LOADED", "model not loaded; send op=load first")
                continue
            data = req.get("data", {})
            try:
                audio_b64 = data["audio"]
                shape = data["shape"]
                sr = int(data.get("sr", model_sr))
                audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(
                    [int(d) for d in shape]
                )
            except (KeyError, ValueError, TypeError) as exc:
                fail("ERR_BAD_CHUNK", str(exc))
                continue
            try:
                stems = separate_chunk(model, apply_model, args.device, audio, sr)
                respond({"ok": True, "data": {"stems": stems}})
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"demucs chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
        # Unknown op: ignore.
    return 0


if __name__ == "__main__":
    sys.exit(main())
