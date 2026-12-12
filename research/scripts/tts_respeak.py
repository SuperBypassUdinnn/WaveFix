#!/usr/bin/env python3
# Purpose: tts_respeak — XTTS-v2 voice cloning / re-synthesis probe. Re-synthesizes
#   TEXT in the original speaker's voice cloned from a reference clip (speaker_wav)
#   and writes a 24 kHz mono WAV. Emits a single JSON result to stdout only
#   (diagnostics and progress go to stderr, protocol hygiene as in asr_probe).
#   XTTS-v2 (Coqui, CPML — non-commercial, research-only per spec 6.3) natively
#   supports Indonesian (id) and can never be a bundled default.
# Data & Logic Flow: argv -> tts_respeak() -> TTS("tts_models/multilingual/multi-dataset/xtts_v2")
#   (lazy load, HF cache download on first use, COQUI_TOS_AGREED=1 consent required)
#   -> tts_to_file(text, speaker_wav, language, file_path) -> soundfile.info(out_path)
#   -> JSON {model, license, device, language, text, speaker_wav, out_path,
#   sample_rate, channels, duration_seconds, frames, chars} on stdout.
# Key Components: tts_respeak() (synthesize + return result dict), main() (CLI).
#   Device ladder: CUDA float16 first, then CPU fallback (XTTS-v2 fp16 may OOM a
#   4 GB card; the effective device is recorded in the result, never raised to
#   the caller as OOM).

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_LANGUAGE = "id"
DEFAULT_DEVICE = "auto"


def tts_respeak(
    text: str,
    speaker_wav: str | Path,
    out_path: str | Path,
    language: str = DEFAULT_LANGUAGE,
    device: str = DEFAULT_DEVICE,
) -> dict:
    """Re-synthesize ``text`` in the speaker's voice cloned from ``speaker_wav``.

    Uses XTTS-v2 (Coqui Public Model License — non-commercial, research-only).
    Requires COQUI_TOS_AGREED=1 (explicit CPML consent) before the model loads.
    The model is loaded lazily (heavy HF download on first use), never at module
    import, so importing this module for offline tests needs neither TTS nor torch.

    Returns ``{"model", "license", "device", "language", "text", "speaker_wav",
    "out_path", "sample_rate", "channels", "duration_seconds", "frames", "chars"}``.
    """
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        raise RuntimeError(
            "XTTS-v2 is Coqui Public Model License (CPML) — non-commercial, "
            "research-only. Set COQUI_TOS_AGREED=1 to consent and proceed."
        )
    from TTS.api import TTS
    import torch
    import soundfile as sf

    resolved_device = device
    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    # Device ladder: a 4 GB card cannot hold XTTS-v2 in float16 (CUDA OOM), so
    # fall back to CPU. Never raises OOM to the caller; the effective choice is
    # reflected in the returned result.
    last_error: Exception | None = None
    tts = None
    candidates: list[tuple[str, bool]] = (
        [("cuda", True), ("cpu", False)] if resolved_device == "cuda" else [("cpu", False)]
    )
    for cand_device, gpu in candidates:
        try:
            tts = TTS(XTTS_MODEL, gpu=gpu)
            resolved_device = cand_device
            break
        except Exception as error:  # OOM / unsupported device -> try next
            last_error = error
            continue
    if tts is None:
        raise RuntimeError(f"could not load XTTS-v2 ({XTTS_MODEL}): {last_error}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tts.tts_to_file(
        text=text,
        speaker_wav=str(speaker_wav),
        language=language,
        file_path=str(out_path),
    )
    info = sf.info(str(out_path))
    return {
        "model": XTTS_MODEL,
        "license": "CPML (non-commercial, research-only)",
        "device": resolved_device,
        "language": language,
        "text": text,
        "speaker_wav": str(speaker_wav),
        "out_path": str(out_path),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "duration_seconds": round(float(info.duration), 3),
        "frames": int(info.frames),
        "chars": len(text),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tts_respeak",
        description="XTTS-v2 voice cloning / re-synthesis (research-only, CPML non-commercial): "
        "synthesize TEXT cloned from SPEAKER_WAV into OUT_PATH.",
    )
    parser.add_argument("text", help="text to synthesize (e.g. Indonesian 'Halo semua orang')")
    parser.add_argument("speaker_wav", help="clean reference clip (speaker voice to clone)")
    parser.add_argument("out_path", help="output WAV path")
    parser.add_argument(
        "--language", default=DEFAULT_LANGUAGE, help="BCP-47 language code (default: id)"
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="auto|cuda|cpu (default: auto)")
    args = parser.parse_args(argv)

    try:
        result = tts_respeak(
            args.text, args.speaker_wav, args.out_path,
            language=args.language, device=args.device,
        )
    except Exception as error:  # model load / IO failures -> stderr + non-zero exit
        print(f"error: {error}", file=sys.stderr)
        return 3

    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
