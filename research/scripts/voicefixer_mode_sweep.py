#!/usr/bin/env python3
# Purpose: VoiceFixer mode sweep (Task R1.3-a). Restores each input with
#   VoiceFixer modes 0/1/2 via restore_buffer, scores DNSMOS OVRL on every
#   output, and writes listening copies to the WaveFix cache. Emits a JSON
#   report (docs/reports/r13-voicefixer-modes.json) with a verdict table.
# Data & Logic Flow: args -> manifest inputs (video3 + general-noise pairs) ->
#   load VoiceFixer once -> per (input, mode): restore_buffer -> save wav to
#   ~/.cache/WaveFix/datasets/r13-listening/ -> dnsmos_ovrl -> report JSON.
#   Listening files live in the cache only (never committed); the report
#   records their cache paths.
# Key Components: main, load_inputs, restore_and_score, dnsmos_ovrl.
#
# VoiceFixer is an offline whole-clip model; restore_buffer buffers the full
# clip and restores it in one pass per mode. Device falls back to CPU in this
# venv (CPU-only torch).

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.scripts.voicefixer_runner import restore_buffer  # noqa: E402

MODES = (0, 1, 2)
MANIFESTS = [
    REPO_ROOT / "research" / "manifests" / "video3.json",
    REPO_ROOT / "research" / "manifests" / "general-noise.json",
]
REPORT_PATH = REPO_ROOT / "docs" / "reports" / "r13-voicefixer-modes.json"
DEFAULT_LISTENING_DIR = Path.home() / ".cache" / "WaveFix" / "datasets" / "r13-listening"
ONNX_MODEL = Path.home() / ".cache" / "WaveFix" / "sig_bak_ovr.onnx"
DNSMOS_SR = 16000
INPUT_LENGTH = 9.01  # matches df.scripts.dnsmos_v2
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_SESSION = None


def load_inputs() -> list[dict]:
    """Collect (name, noisy_path, clean_path) from the research manifests."""
    inputs: list[dict] = []
    seen: set[str] = set()
    for manifest in MANIFESTS:
        for entry in json.loads(manifest.read_text()):
            name = entry["name"]
            if name in seen:
                continue
            seen.add(name)
            inputs.append(
                {
                    "name": name,
                    "noisy": entry["noisy"],
                    "clean": entry.get("clean"),
                    "source": manifest.name,
                }
            )
    return inputs


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Linear-interpolation resample of mono audio to 16 kHz (numpy only)."""
    if sr == DNSMOS_SR:
        return np.asarray(audio, dtype=np.float64).reshape(-1).astype(np.float32, copy=False)
    source = np.asarray(audio, dtype=np.float64).reshape(-1)
    duration = len(source) / sr
    target_len = max(1, int(round(duration * DNSMOS_SR)))
    x_src = np.linspace(0.0, 1.0, len(source), endpoint=False)
    x_dst = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_dst, x_src, source).astype(np.float32)


def _ort_session() -> ort.InferenceSession:
    global _SESSION
    if _SESSION is None:
        providers = ["CPUExecutionProvider", "CUDAExecutionProvider"]
        try:
            _SESSION = ort.InferenceSession(str(ONNX_MODEL), providers=providers)
        except Exception:
            _SESSION = ort.InferenceSession(str(ONNX_MODEL), providers=["CPUExecutionProvider"])
    return _SESSION


def dnsmos_ovrl(audio: np.ndarray, sr: int) -> float | None:
    """DNSMOS OVRL of ``audio`` (mono, any sr) via the cached ONNX model.

    Replicates df.scripts.dnsmos_v2.dnsmos_local (INPUT_LENGTH=9.01, 1 s hops,
    P_SIG/P_BAK/P_OVR polynomial fit; OVL uses P_BAK per the repo implementation).
    Best-effort: returns None if scoring fails.
    """
    try:
        session = _ort_session()
        mono = np.asarray(audio, dtype=np.float64).reshape(-1)
        if mono.ndim != 1:
            mono = mono.reshape(-1)
        if sr != DNSMOS_SR:
            mono = _resample_to_16k(mono, sr)
        min_len = int(INPUT_LENGTH * DNSMOS_SR) + DNSMOS_SR
        if len(mono) < min_len:
            mono = np.pad(mono, (0, min_len - len(mono)), mode="wrap")
        if len(mono) < DNSMOS_SR:
            return None
        if len(mono) < INPUT_LENGTH * DNSMOS_SR:
            mono = np.pad(mono, (0, int(INPUT_LENGTH * DNSMOS_SR - len(mono))), mode="wrap")
        num_hops = int(np.floor(len(mono) / DNSMOS_SR) - INPUT_LENGTH) + 1
        if num_hops <= 0:
            return None
        hop_len = DNSMOS_SR
        seg_sig, seg_bak, seg_ovr = [], [], []
        input_name = session.get_inputs()[0].name
        for idx in range(num_hops):
            seg = mono[int(idx * hop_len) : int((idx + INPUT_LENGTH) * hop_len)]
            if len(seg) < INPUT_LENGTH * DNSMOS_SR:
                continue
            feats = np.array(seg, dtype="float32")[np.newaxis, :]
            sig_raw, bak_raw, ovr_raw = session.run(None, {input_name: feats})[0][0]
            seg_sig.append(float(P_SIG(sig_raw)))
            seg_bak.append(float(P_BAK(bak_raw)))
            seg_ovr.append(float(P_OVR(ovr_raw)))
        if not seg_ovr:
            return None
        return float(np.mean(seg_ovr))
    except Exception:  # DNSMOS is best-effort for the sweep
        return None


def restore_and_score(
    model, audio: np.ndarray, sr: int, mode: int
) -> tuple[np.ndarray, float | None]:
    """Restore ``audio`` with VoiceFixer ``mode`` and return (audio, DNSMOS OVRL)."""
    restored = restore_buffer(model, audio, sr, "cpu", mode=mode)
    return restored, dnsmos_ovrl(restored, sr)


def main() -> int:
    parser = argparse.ArgumentParser(prog="voicefixer_mode_sweep")
    parser.add_argument(
        "--modes",
        type=int,
        nargs="*",
        default=list(MODES),
        help="VoiceFixer modes to sweep (default: 0 1 2)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPORT_PATH),
        help="report JSON output path",
    )
    parser.add_argument(
        "--listening-dir",
        type=str,
        default=str(DEFAULT_LISTENING_DIR),
        help="cache dir for listening copies (not committed)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device (CPU only in this venv)",
    )
    args = parser.parse_args()

    listening_dir = Path(args.listening_dir)
    listening_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    inputs = load_inputs()
    from voicefixer import VoiceFixer  # noqa: E402

    model = VoiceFixer()
    model.eval()

    results: list[dict] = []
    for mode in args.modes:
        for entry in inputs:
            audio, sr = librosa.load(entry["noisy"], sr=None, mono=False)
            if audio.ndim == 1:
                audio = audio[None, :]
            restored, dnsmos = restore_and_score(model, audio, sr, mode)

            stem = Path(entry["noisy"]).stem
            out_name = f"{stem}_mode{mode}.wav"
            out_path = listening_dir / out_name
            data = restored.T if restored.shape[0] > 1 else restored[0]
            sf.write(str(out_path), data, sr)

            results.append(
                {
                    "input": entry["name"],
                    "source": entry["source"],
                    "noisy": entry["noisy"],
                    "clean": entry["clean"],
                    "mode": int(mode),
                    "sr": int(sr),
                    "duration_s": round(float(audio.shape[-1] / sr), 3),
                    "dnsmos_ovrl": round(float(dnsmos), 4) if dnsmos is not None else None,
                    "listening_file": str(out_path),
                }
            )
            mark = f"{dnsmos:.4f}" if dnsmos is not None else "None"
            print(f"{entry['name']:48s} mode={mode} dnsmos_ovrl={mark}", flush=True)

    # Verdict table: best mode per input by DNSMOS OVRL.
    by_input: dict[str, list[dict]] = {}
    for r in results:
        by_input.setdefault(r["input"], []).append(r)
    verdict = {}
    for name, rows in by_input.items():
        best = max(rows, key=lambda r: r["dnsmos_ovrl"] or -1.0)
        verdict[name] = {
            "best_mode": int(best["mode"]),
            "best_dnsmos_ovrl": best["dnsmos_ovrl"],
            "modes": {int(r["mode"]): r["dnsmos_ovrl"] for r in rows},
        }

    report = {
        "task": "R1.3-a",
        "title": "VoiceFixer mode sweep on muffled segments",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "model": "voicefixer (haoheliu/voicefixer 0.1.3, Zenodo 5600188 CC-BY-4.0)",
        "device": args.device,
        "modes": [int(m) for m in args.modes],
        "inputs": [r["input"] for r in results],
        "results": results,
        "verdict": verdict,
        "note": "Listening files are cached under ~/.cache/WaveFix/datasets/r13-listening/ and are NOT committed; paths above are cache paths.",
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
