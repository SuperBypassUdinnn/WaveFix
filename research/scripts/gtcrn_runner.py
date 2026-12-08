#!/usr/bin/env python3
# Purpose: gtcrn_runner — isolated stdio subprocess runner for the GTCRN
#   speech-enhancement model (general-noise, DNS3 lineage; Task R1.1-b).
#   Implements the Task C-3 subprocess runner protocol (JSON lines on stdin/stdout):
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#   The runner loads the PyTorch checkpoint once (persistent process) and enhances at the
#   model's ACTUAL sample rate (16 kHz, pinned from GTCRN's ERB fs=16000 and official
#   Xiaobin-Rong/gtcrn infer.py). The CLI boundary performs 48 kHz -> 16 kHz -> 48 kHz resampling.
# Data & Logic Flow: argv -> load GTCRN from vendored third_party.gtcrn and weights
#   -> loop: read JSON request, per-channel STFT -> model mask -> ISTFT -> JSON response.
# Key Components: GTCRN (imported from third_party.gtcrn), load_model, enhance_chunk, main stdin loop.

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

from third_party.gtcrn import GTCRN  # noqa: E402 - importable only after the sys.path insert above (vendored third-party root)

MODEL_NAME = "gtcrn"
MODEL_SR = 16000
REGISTRY = REPO_ROOT / "models" / "registry.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "WaveFix" / "models"

N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512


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


def _resolve_registry_spec(model_name: str) -> dict:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else [data]
    for entry in entries:
        if entry.get("name") == model_name:
            return entry
    raise RuntimeError(f"{model_name!r} not found in {REGISTRY}")


def _resolve_weights(spec: dict) -> Path:
    weights = spec.get("weights")
    candidates: list[Path] = []
    if weights:
        candidates.append(Path(weights).expanduser())
    candidates.append(CACHE_MODELS_DIR / Path(spec.get("weights", f"{model_name_ckpt(spec)}")).name)
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(f"no weights file found for {spec.get('name')} (tried {candidates})")


def model_name_ckpt(spec: dict) -> str:
    return spec.get("name", MODEL_NAME) + ".tar"


def resolve_torch_device(spec: str) -> str:
    """Resolve a CLI-level device spec ("auto"|"cpu"|"cuda[:N]") to a concrete
    torch device string using THIS venv's torch capabilities. "auto" is
    GPU-first with CPU fallback (the runner's torch may be CPU-only)."""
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


def load_model(device: str, weights_path: Path) -> GTCRN:
    model = GTCRN().to(device).eval()
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    if hasattr(model, "reset_state"):
        model.reset_state()
    return model


def _stft(sig: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    return torch.stft(sig, N_FFT, HOP_LENGTH, WIN_LENGTH, win, return_complex=True)


def _istft(spec_c: torch.Tensor, win: torch.Tensor, length: int) -> torch.Tensor:
    return torch.istft(spec_c, N_FFT, HOP_LENGTH, WIN_LENGTH, win, length=length)


def enhance_chunk(model: GTCRN, audio: np.ndarray, sr: int) -> np.ndarray:
    """Enhance audio chunk [C, T] float32 at 16 kHz."""
    device = next(model.parameters()).device
    win = torch.hann_window(N_FFT).pow(0.5).to(device)
    channels, total = audio.shape
    outs = []
    for c in range(channels):
        sig = torch.from_numpy(np.ascontiguousarray(audio[c], dtype=np.float32)).to(device)
        spec_c = _stft(sig, win)
        spec_ri = torch.view_as_real(spec_c.contiguous())[None]
        with torch.no_grad():
            out = model(spec_ri)[0]
        out_c = torch.view_as_complex(out.contiguous())
        outs.append(_istft(out_c, win, total).detach().cpu().numpy())
    return np.stack(outs, axis=0).astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser(prog="gtcrn_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument("--device", default="cpu", help="torch device for the model")
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="registry entry name (gtcrn)",
    )
    parser.add_argument("--weights", default=None, help="override checkpoint path")
    parser.add_argument(
        "--task",
        default="enhance",
        help="task type (enhance = single output)",
    )
    args = parser.parse_args()

    model = None
    model_sr = MODEL_SR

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
                if args.weights:
                    weights_path = Path(args.weights).expanduser()
                else:
                    weights_path = _resolve_weights(_resolve_registry_spec(args.model_name))
                model = load_model(resolve_torch_device(args.device), weights_path)
                respond({"ok": True, "data": {"sr": model_sr}})
            except Exception as exc:  # noqa: BLE001 - surface load failure
                sys.stderr.write(f"gtcrn load failed: {exc}\n")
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
                audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(
                    [int(d) for d in shape]
                )
            except (KeyError, ValueError, TypeError) as exc:
                fail("ERR_BAD_CHUNK", str(exc))
                continue
            try:
                enhanced = enhance_chunk(model, audio, int(data.get("sr", model_sr)))
                respond(
                    {
                        "ok": True,
                        "data": {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(enhanced, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in enhanced.shape],
                            "sr": model_sr,
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"gtcrn chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
    return 0


if __name__ == "__main__":
    sys.exit(main())
