#!/usr/bin/env python3
# Purpose: clearvoice_runner — isolated stdio subprocess runner for the
#   ClearVoice MossFormer2_SE_48K 48 kHz speech-enhancement model (track C,
#   Task R1.3-b). Implements the Task C-3 subprocess runner protocol (JSON
#   lines on stdin/stdout):
#     in:  {"op": "load", "device": "cpu"|"cuda"|"auto"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#   The runner loads the PyTorch checkpoint once (persistent process) and
#   enhances at the model's native sample rate (48 kHz, pinned from the
#   ClearVoice MossFormer2_SE_48K inference config: sampling_rate 48000,
#   win_len 1920, win_inc 384, fft_len 1920). Native 48 kHz in/out — no
#   boundary resample is needed for 48 kHz input; output length matches
#   input length exactly.
# Data & Logic Flow: argv -> resolve weights (registry / cache / HF auto-fetch
#   alibabasglab/MossFormer2_SE_48K) -> build ClearVoice args -> load
#   MossFormer2_SE_48K once -> loop: read JSON request, per-channel fbank +
#   deltas -> model mask -> masked STFT -> iSTFT -> JSON response.
# Key Components: load_model, enhance_chunk (per-channel at 48 kHz), main
#   stdin loop. ClearVoice itself (modelscope/ClearerVoice-Studio, Apache-2.0)
#   is imported from the shared research venv.

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Library prints (tqdm, torch load messages, ClearVoice diagnostics) must
# never pollute the protocol stream: divert incidental stdout to stderr and
# keep a private handle to the real stdout for protocol responses only.
_PROTOCOL_OUT = sys.__stdout__
sys.stdout = sys.stderr

from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K  # noqa: E402
from clearvoice.utils.misc import compute_fbank, istft, stft  # noqa: E402
import torchaudio.functional as F  # noqa: E402 - deltas for the fbank features

MODEL_NAME = "mossformer2-se-48k"
CLEARVOICE_MODEL = "MossFormer2_SE_48K"
MODEL_SR = 48000
REGISTRY = REPO_ROOT / "models" / "registry.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "WaveFix" / "models"
WEIGHTS_DIR = CACHE_MODELS_DIR / "mossformer2-se-48k"
WEIGHTS_FILE = WEIGHTS_DIR / "last_best_checkpoint.pt"
HF_REPO_ID = "alibabasglab/MossFormer2_SE_48K"

# ClearVoice MossFormer2_SE_48K inference config (clearvoice/clearvoice/config/inference/MossFormer2_SE_48K.yaml).
ARGS = SimpleNamespace(
    sampling_rate=48000,
    win_len=1920,
    win_inc=384,
    fft_len=1920,
    win_type="hamming",
    num_mels=60,
    network=CLEARVOICE_MODEL,
    one_time_decode_length=20,
    decode_window=4,
    task="speech_enhancement",
)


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


def resolve_torch_device(spec: str) -> str:
    """Resolve a CLI-level device spec to a concrete torch device string,
    GPU-first with CPU fallback (GTX 1650 class hosts may lack VRAM)."""
    import torch as _torch

    s = (spec or "auto").strip().lower()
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


def _ensure_weights() -> Path:
    """Return the checkpoint path, auto-fetching from Hugging Face once if
    absent (offline runs must pre-stage weights; the e2e test skips when
    weights are missing and never downloads)."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if WEIGHTS_FILE.is_file():
        return WEIGHTS_FILE
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_REPO_ID, local_dir=str(WEIGHTS_DIR))
    except Exception as exc:  # noqa: BLE001 - surface fetch failure at load time
        raise RuntimeError(f"weights not found at {WEIGHTS_FILE} and HF fetch failed: {exc}")
    if not WEIGHTS_FILE.is_file():
        raise RuntimeError(f"HF fetch for {HF_REPO_ID} did not produce {WEIGHTS_FILE}")
    return WEIGHTS_FILE


def load_model(device: str) -> torch.nn.Module:
    model = MossFormer2_SE_48K(ARGS).model
    weights_path = _ensure_weights()
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    pretrained = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    state = model.state_dict()
    for key in state.keys():
        if key in pretrained and state[key].shape == pretrained[key].shape:
            state[key] = pretrained[key]
        elif (
            key.replace("module.", "") in pretrained
            and state[key].shape == pretrained[key.replace("module.", "")].shape
        ):
            state[key] = pretrained[key.replace("module.", "")]
        elif (
            "module." + key in pretrained and state[key].shape == pretrained["module." + key].shape
        ):
            state[key] = pretrained["module." + key]
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def _match_length(audio: np.ndarray, total: int) -> np.ndarray:
    """Trim or zero-pad ``audio`` ([C, T]) to exactly ``total`` samples."""
    if audio.shape[-1] == total:
        return audio
    if audio.shape[-1] > total:
        return audio[..., :total]
    pad = np.zeros((audio.shape[0], total - audio.shape[-1]), dtype=np.float32)
    return np.concatenate([audio, pad], axis=-1)


def enhance_chunk(model: torch.nn.Module, device: str, audio: np.ndarray) -> np.ndarray:
    """Enhance audio chunk [C, T] float32 at the native 48 kHz rate, one
    channel at a time (MossFormer2_SE_48K is mono), preserving length."""
    channels, total = audio.shape
    outs = []
    with torch.no_grad():
        for c in range(channels):
            sig = torch.from_numpy(
                np.ascontiguousarray(audio[c], dtype=np.float32)
            )  # [T], raw [-1,1]
            sig_wav = (
                sig * 32768.0
            )  # MAX_WAV_VALUE-normalized waveform (upstream feeds this to both fbank and stft)
            fbanks = compute_fbank(sig_wav.unsqueeze(0), ARGS)  # [frames, 60]
            fbank_tr = torch.transpose(fbanks, 0, 1)
            fbank_delta = F.compute_deltas(fbank_tr)
            fbank_delta_delta = F.compute_deltas(fbank_delta)
            fbank_delta = torch.transpose(fbank_delta, 0, 1)
            fbank_delta_delta = torch.transpose(fbank_delta_delta, 0, 1)
            fbanks = torch.cat([fbanks, fbank_delta, fbank_delta_delta], dim=1)  # [frames, 180]
            fbanks = fbanks.unsqueeze(0).to(device)  # [1, frames, 180]
            out_list = model(fbanks)
            pred_mask = out_list[-1]  # [1, frames, 961]
            pred_mask = pred_mask.permute(2, 1, 0)  # [961, frames, 1]
            spectrum = stft(sig_wav, ARGS)  # [961, frames, 2], multiplied waveform like upstream
            masked_spec = spectrum.cpu() * pred_mask.detach().cpu()
            masked_spec_complex = masked_spec[:, :, 0] + 1j * masked_spec[:, :, 1]
            out_c = istft(masked_spec_complex, ARGS, slen=sig.shape[0])
            outs.append(_match_length(out_c.cpu().numpy().reshape(1, -1), total).reshape(-1))
    return np.stack(outs, axis=0).astype(np.float32, copy=False) / 32768.0


def main() -> int:
    parser = argparse.ArgumentParser(prog="clearvoice_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument(
        "--device", default="auto", help="torch device for the model (auto|cpu|cuda)"
    )
    parser.add_argument("--model-name", default=MODEL_NAME, help="registry entry name")
    parser.add_argument("--weights", default=None, help="override checkpoint path")
    parser.add_argument("--task", default="enhance", help="task type (enhance = single output)")
    args = parser.parse_args()

    model = None
    device = None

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
                respond({"ok": True, "data": {"sr": MODEL_SR}})
                continue
            try:
                device = resolve_torch_device(args.device)
                if args.weights:
                    import shutil

                    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.copy(args.weights, WEIGHTS_FILE)
                model = load_model(device)
                respond({"ok": True, "data": {"sr": MODEL_SR}})
            except Exception as exc:  # noqa: BLE001 - surface load failure
                sys.stderr.write(f"clearvoice load failed: {exc}\n")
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
                enhanced = enhance_chunk(model, device, audio)
                respond(
                    {
                        "ok": True,
                        "data": {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(enhanced, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in enhanced.shape],
                            "sr": MODEL_SR,
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"clearvoice chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
    return 0


if __name__ == "__main__":
    sys.exit(main())
