#!/usr/bin/env python3
# Purpose: roformer_runner — isolated stdio subprocess runner for the
#   melband-denoise research model (Task C-4). Implements the Task C-3
#   subprocess runner protocol (JSON lines on stdin/stdout):
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#   On ``--load`` it resolves the melband-denoise registry spec (weights path
#   with ~/.cache/WaveFix/models/ fallback), builds the vendored MelBandRoformer
#   from the UVR config YAML, loads the checkpoint, and keeps the model alive
#   across chunk transactions. All diagnostics go to stderr; stdout carries only
#   protocol lines.
# Data & Logic Flow: argv -> load model (once) -> loop: read one JSON request
#   line, run sliding-window (8 s window / 2 s overlap) overlap-add inference
#   for ``chunk`` ops, write one JSON response line per request.
# Key Components: parse_args, load_model, respond, enhance_chunk (overlap-add),
#   main stdin loop.

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from third_party.roformer import MelBandRoformer  # noqa: E402

MODEL_NAME = "melband-denoise"
REGISTRY = REPO_ROOT / "models" / "registry.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "WaveFix" / "models"
CONFIG_NAME = "model_mel_band_roformer_denoise.yaml"
WINDOW_S = 8.0
OVERLAP_S = 2.0


class _ConfigLoader(yaml.SafeLoader):
    """YAML loader that accepts the ``!!python/tuple`` tag used by UVR configs."""


_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, suffix, node: tuple(loader.construct_sequence(node)),
)


def respond(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def fail(code: str, message: str) -> None:
    respond({"ok": False, "code": code, "message": message})


def _resolve_registry_spec() -> dict:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else [data]
    for entry in entries:
        if entry.get("name") == MODEL_NAME:
            return entry
    raise RuntimeError(f"{MODEL_NAME!r} not found in {REGISTRY}")


def _resolve_weights(spec: dict) -> Path:
    weights = spec.get("weights")
    candidates: list[Path] = []
    if weights:
        candidates.append(Path(weights).expanduser())
    candidates.append(CACHE_MODELS_DIR / Path(spec.get("weights", MODEL_NAME + ".ckpt")).name)
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(f"no weights file found for {MODEL_NAME} (tried {candidates})")


def _resolve_config(weights_path: Path) -> Path:
    # UVR layout: <ckpt_dir>/model_data/mdx_c_configs/<config_name>.yaml
    explicit = weights_path.parent / "model_data" / "mdx_c_configs" / CONFIG_NAME
    if explicit.is_file():
        return explicit
    # Fallback: look next to the checkpoint.
    next_to = weights_path.with_name(CONFIG_NAME)
    if next_to.is_file():
        return next_to
    raise RuntimeError(f"config {CONFIG_NAME} not found near {weights_path}")


def load_model(device: str):
    spec = _resolve_registry_spec()
    weights_path = _resolve_weights(spec)
    config_path = _resolve_config(weights_path)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.load(f, Loader=_ConfigLoader)
    model_cfg = config.get("model", config)
    model_cfg = dict(model_cfg)
    # Force deterministic, single-stem inference settings regardless of training
    # flags present in the config.
    model_cfg["num_stems"] = 1
    model_cfg["match_input_audio_length"] = False

    model = MelBandRoformer(**model_cfg)
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, int(config.get("audio", {}).get("sample_rate", config.get("model", {}).get("sample_rate", 44100)))


def _to_stereo(seg: np.ndarray) -> np.ndarray:
    if seg.shape[0] == 1:
        return np.concatenate([seg, seg], axis=0)
    return seg


def enhance_chunk(model, device, audio: np.ndarray, sr: int) -> np.ndarray:
    """Sliding-window (8 s / 2 s overlap) overlap-add inference.

    Input ``audio`` is [C, T] float32 at ``sr``. Output is [C, T] float32.
    """
    channels, total = audio.shape
    device_torch = torch.device(device)
    win = int(WINDOW_S * sr)
    hop = int((WINDOW_S - OVERLAP_S) * sr)
    if win <= 0:
        win = total
    hop = max(hop, 1)

    out = np.zeros((channels, total), dtype=np.float32)
    wsum = np.zeros((total,), dtype=np.float32)
    window = np.hanning(win).astype(np.float32)

    start = 0
    while start < total:
        end = min(start + win, total)
        seg = audio[:, start:end]
        if seg.shape[1] < win:
            pad = np.zeros((channels, win - seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=1)

        seg_st = _to_stereo(seg)  # [2, win] (mono duplicated for stereo model)
        tensor = torch.from_numpy(seg_st[None]).to(device_torch)  # [1, 2, win]

        with torch.no_grad():
            recon = model(tensor)  # [1, 1, 2, win] (num_stems == 1)
        recon = recon.detach().cpu().numpy()
        mono = recon[0, 0, 0]  # [win], channel 0 of stem 0

        length = end - start
        out[:, start:end] += (mono[:length] * window[:length])[None, :]
        wsum[start:end] += window[:length]
        start += hop

    out /= np.maximum(wsum, 1e-8)[None, :]
    return out.astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser(prog="roformer_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument("--device", default="cpu", help="torch device for the model")
    parser.add_argument("--weights", default=None, help="override checkpoint path")
    parser.add_argument("--config", default=None, help="override config YAML path")
    args = parser.parse_args()

    model = None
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
                device = args.device
                if args.weights:
                    # Temporary override path for direct invocation testing.
                    pass
                model, model_sr = load_model(device)
                respond({"ok": True, "data": {"sr": model_sr}})
            except Exception as exc:  # noqa: BLE001 - surface load failure to adapter
                sys.stderr.write(f"roformer load failed: {exc}\n")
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
                sr = int(data.get("sr", model_sr))
                audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(
                    [int(d) for d in shape]
                )
            except (KeyError, ValueError, TypeError) as exc:
                fail("ERR_BAD_CHUNK", str(exc))
                continue
            try:
                enhanced = enhance_chunk(model, args.device, audio, sr)
                respond(
                    {
                        "ok": True,
                        "data": {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(enhanced, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in enhanced.shape],
                            "sr": sr,
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"roformer chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
        # Unknown op: ignore.
    return 0


if __name__ == "__main__":
    sys.exit(main())
