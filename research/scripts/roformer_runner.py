#!/usr/bin/env python3
# Purpose: roformer_runner — isolated stdio subprocess runner for UVR roformer
#   models (melband-denoise enhance, Task C-4; roformer-sep separation,
#   Task C-6). Implements the Task C-3 subprocess runner protocol (JSON lines
#   on stdin/stdout), extended with the multi-output form:
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out (single-stem): {"ok": true, "data": {"audio": <base64 float32 LE>,
#           "shape": [C,T], "sr": <int>}}
#     out (multi-stem):  {"ok": true, "data": {"stems": {"<stem-name>": {"audio":
#           <base64 float32 LE>, "shape": [C,T], "sr": <int>}, ...}}}
#   --model-name selects the registry entry (melband-denoise | roformer-sep).
#   Multi-stem separation (task == "separate") emits a stem dict whose names
#   come from the config YAML (training.instruments, target_instrument): the
#   model predicts the target instrument and every other stem is mix - target.
#   Every stem keeps exactly input-length samples.
# Data & Logic Flow: argv -> load model (once, selected by --model-name) ->
#   loop: read one JSON request line, run sliding-window (8 s window / 2 s
#   overlap) overlap-add inference for ``chunk`` ops, write one JSON response
#   line per request. All diagnostics go to stderr; stdout carries only
#   protocol lines.
# Key Components: parse_args, load_model, enhance_chunk (overlap-add, single
#   or multi-stem), main stdin loop.

from __future__ import annotations

import argparse
import base64
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from third_party.roformer import BSRoformer, MelBandRoformer  # noqa: E402

MODEL_NAME = "melband-denoise"
REGISTRY = REPO_ROOT / "models" / "registry.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "WaveFix" / "models"
DEFAULT_CONFIG_NAME = "model_mel_band_roformer_denoise.yaml"
RESOLVED_DEVICE = "cpu"
WINDOW_S = 8.0
OVERLAP_S = 2.0


class _ConfigLoader(yaml.SafeLoader):
    """YAML loader that accepts the ``!!python/tuple`` tag used by UVR configs."""


_ConfigLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, suffix, node: tuple(loader.construct_sequence(node)),
)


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
    candidates.append(CACHE_MODELS_DIR / Path(spec.get("weights", model_name_ckpt(spec))).name)
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(f"no weights file found for {spec.get('name')} (tried {candidates})")


def model_name_ckpt(spec: dict) -> str:
    return spec.get("name", MODEL_NAME) + ".ckpt"


def _resolve_config(weights_path: Path) -> Path:
    # UVR layout: <ckpt_dir>/model_data/mdx_c_configs/<config_name>.yaml. For a
    # separation ckpt the config YAML shares the ckpt's stem; fall back to the
    # denoise config name next to the checkpoint, then the historical default.
    stem_name = f"{weights_path.stem}.yaml"
    candidates = [
        weights_path.parent / "model_data" / "mdx_c_configs" / stem_name,
        weights_path.parent / "model_data" / "mdx_c_configs" / DEFAULT_CONFIG_NAME,
        weights_path.with_name(stem_name),
        weights_path.with_name(DEFAULT_CONFIG_NAME),
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(f"config not found near {weights_path} (tried {candidates})")


def _model_class(config: dict):
    """Pick BSRoformer vs MelBandRoformer by the band-splitting key present in
    the config model section (BSRoformer uses ``freqs_per_bands``; MelBandRoformer
    uses ``num_bands``)."""
    model_cfg = config.get("model", config)
    if "freqs_per_bands" in model_cfg:
        return BSRoformer
    return MelBandRoformer


def _model_cfg(config: dict, model_class) -> dict:
    model_cfg = dict(config.get("model", config))
    # Force deterministic, single-head inference settings regardless of training
    # flags present in the config: the model predicts one (target) stem head.
    model_cfg["num_stems"] = 1
    model_cfg["match_input_audio_length"] = False
    # Drop keys the chosen constructor does not accept (e.g. freqs_per_bands on
    # MelBandRoformer, num_bands on BSRoformer) so one yaml can drive either
    # architecture unchanged.
    accepted = set(inspect.signature(model_class.__init__).parameters)
    return {k: v for k, v in model_cfg.items() if k in accepted}


def _separation_plan(config: dict) -> tuple[list[str], str] | None:
    """Return (instruments, target_instrument) when the config declares a
    multi-stem separation setup, else None."""
    training = config.get("training") or {}
    instruments = training.get("instruments")
    target = training.get("target_instrument")
    if isinstance(instruments, list) and len(instruments) > 1 and target:
        return [str(i) for i in instruments], str(target)
    return None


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


def load_model(device: str, model_name: str):
    spec = _resolve_registry_spec(model_name)
    weights_path = _resolve_weights(spec)
    config_path = _resolve_config(weights_path)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.load(f, Loader=_ConfigLoader)
    model_class = _model_class(config)
    model = model_class(**_model_cfg(config, model_class))
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.to(device).eval()
    sr = int(
        config.get("audio", {}).get(
            "sample_rate", config.get("model", {}).get("sample_rate", 44100)
        )
    )
    return model, sr, _separation_plan(config)


def _to_stereo(seg: np.ndarray) -> np.ndarray:
    if seg.shape[0] == 1:
        return np.concatenate([seg, seg], axis=0)
    return seg


def _overlap_add_stems(
    model, device_torch, audio: np.ndarray, sr: int, stems: list[str], target: str
) -> dict[str, np.ndarray]:
    """Sliding-window (8 s / 2 s overlap) overlap-add inference for several
    stems at once.

    The model predicts the ``target`` stem; every other stem is mix - target.
    Input ``audio`` is [C, T] float32 at ``sr`` (stereo, mono pre-duplicated by
    the caller). Output maps stem name -> [C, T] float32, all input-length.
    """
    channels, total = audio.shape
    win = int(WINDOW_S * sr)
    hop = int((WINDOW_S - OVERLAP_S) * sr)
    if win <= 0:
        win = total
    hop = max(hop, 1)
    window = np.hanning(win).astype(np.float32)

    out = {name: np.zeros((channels, total), dtype=np.float32) for name in stems}
    wsum = np.zeros((total,), dtype=np.float32)

    start = 0
    while start < total:
        end = min(start + win, total)
        seg = audio[:, start:end]
        if seg.shape[1] < win:
            pad = np.zeros((channels, win - seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=1)

        tensor = torch.from_numpy(seg[None]).to(device_torch)  # [1, C, win]
        with torch.no_grad():
            recon = model(tensor)  # [1, 1, C, win] (num_stems == 1)
        pred = recon.detach().cpu().numpy()[0, 0]  # [C, win] target stem

        length = end - start
        seg_mix = seg[:, :length]
        win_w = window[:length]
        pred_t = pred[:, :length]  # trim prediction to the actual (unpadded) span
        for name in stems:
            stem_seg = pred_t if name == target else seg_mix - pred_t
            out[name][:, start:end] += stem_seg * win_w
        wsum[start:end] += win_w
        start += hop

    safe_wsum = np.maximum(wsum, 1e-8)
    return {name: (out[name] / safe_wsum[None, :]).astype(np.float32, copy=False) for name in stems}


def enhance_chunk(
    model,
    device: str,
    audio: np.ndarray,
    sr: int,
    task: str,
    plan: tuple[list[str], str] | None,
) -> np.ndarray | dict[str, np.ndarray]:
    """Run one chunk through the model.

    ``task == "enhance"``: single-stem output, returns [C, T] float32 (channel 0
    of the prediction). ``task == "separate"``: multi-stem output, returns
    {stem_name: [C, T] float32} per ``plan`` (only when the config declares a
    separation setup). Input ``audio`` is [C, T] float32 at ``sr``; output
    matches input length.
    """
    device_torch = torch.device(device)
    channels, total = audio.shape

    if task != "separate" or plan is None:
        seg_st = _to_stereo(audio)
        return _enhance_single(model, device_torch, seg_st, sr, total)

    stems, target = plan
    seg_st = _to_stereo(audio)
    separated = _overlap_add_stems(model, device_torch, seg_st, sr, stems, target)
    if channels == 1:
        # Mono input: collapse each stereo stem to channel 0, keep [1, T].
        return {name: stem[[0], :] for name, stem in separated.items()}
    return separated


def _enhance_single(model, device_torch, seg_st: np.ndarray, sr: int, total: int) -> np.ndarray:
    win = int(WINDOW_S * sr)
    hop = int((WINDOW_S - OVERLAP_S) * sr)
    if win <= 0:
        win = seg_st.shape[1]
    hop = max(hop, 1)

    out = np.zeros((seg_st.shape[0], total), dtype=np.float32)
    wsum = np.zeros((total,), dtype=np.float32)
    window = np.hanning(win).astype(np.float32)

    start = 0
    while start < total:
        end = min(start + win, total)
        seg = seg_st[:, start:end]
        if seg.shape[1] < win:
            pad = np.zeros((seg_st.shape[0], win - seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=1)

        tensor = torch.from_numpy(seg[None]).to(device_torch)  # [1, 2, win]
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
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="registry entry name (melband-denoise | roformer-sep)",
    )
    parser.add_argument("--weights", default=None, help="override checkpoint path")
    parser.add_argument("--config", default=None, help="override config YAML path")
    parser.add_argument(
        "--task",
        default="enhance",
        help="task type: enhance (single output) or separate (multi-stem dict)",
    )
    args = parser.parse_args()

    model = None
    plan = None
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
                device = resolve_torch_device(args.device)
                if args.weights:
                    # Temporary override path for direct invocation testing.
                    pass
                model, model_sr, plan = load_model(device, args.model_name)
                global RESOLVED_DEVICE
                RESOLVED_DEVICE = device
                respond({"ok": True, "data": {"sr": model_sr, "device": device}})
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
                enhanced = enhance_chunk(model, RESOLVED_DEVICE, audio, sr, args.task, plan)
                if isinstance(enhanced, dict):
                    stems = {}
                    for name, stem in enhanced.items():
                        stems[name] = {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(stem, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in stem.shape],
                            "sr": sr,
                        }
                    respond({"ok": True, "data": {"stems": stems}})
                else:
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
