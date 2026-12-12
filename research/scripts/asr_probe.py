#!/usr/bin/env python3
# Purpose: asr_probe — word-level ASR transcription probe backed by
#   faster-whisper (large-v3). Emits per-word timestamps and confidence as
#   JSON to stdout only (diagnostics and progress go to stderr, protocol
#   hygiene as in other runners). Also carries a small Levenshtein word-level
#   WER scorer exposed through --compare, which transcribes a reference audio
#   and a hypothesis audio and scores the hypothesis against the reference.
# Data & Logic Flow: argv -> WhisperModel("large-v3", CUDA-first with CPU
#   fallback) -> transcribe(audio, language=..., word_timestamps=True) ->
#   segments[].words [{word, start, end, probability}] -> text + detected
#   language -> JSON on stdout. --compare: two transcribes, hypothesis word
#   list vs reference word list -> substitution/deletion/insertion counts and
#   the WER rate (S + D + I) / N.
# Key Components: probe() (one-file transcription with word timestamps),
#   wer() (word-level WER with edit counts), score_pair() (compare mode),
#   main() (CLI: single audio or --compare REF HYP, --language, --json-out).

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_MODEL = "large-v3"
DEFAULT_DEVICE = "auto"
WHISPER_SAMPLE_RATE = 16000


def _levenshtein(a: list[str], b: list[str]) -> int:
    """Levenshtein edit distance between two word lists (case-insensitive)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca.lower() == cb.lower() else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def wer(reference: list[str], hypothesis: list[str]) -> dict:
    """Word-level WER of ``hypothesis`` against ``reference``.

    Returns substitution/deletion/insertion counts, the number of correct
    reference words, and the WER rate ``(S + D + I) / N`` with N = number of
    reference words (1.0 when the reference is empty). The rate equals the
    Levenshtein distance divided by N; counts use a deterministic backtrace.
    """
    ref = [w.lower() for w in reference]
    hyp = [w.lower() for w in hypothesis]
    n = len(ref)
    m = len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
        ):
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    correct = n - subs - dels
    rate = (subs + dels + ins) / n if n else 1.0
    return {
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "correct": correct,
        "reference_words": n,
        "hypothesis_words": m,
        "wer": round(rate, 4),
    }


def probe(
    audio_path: str | Path,
    language: str | None = None,
    model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
) -> dict:
    """Transcribe ``audio_path`` with word-level timestamps and confidence.

    Returns ``{"words": [{"word", "start", "end", "probability"}], "text",
    "language"}``. The model is loaded lazily here (heavy download on first
    use), never at module import.
    """
    from faster_whisper import WhisperModel

    resolved_device = device
    if resolved_device == "auto":
        import torch

        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    # Device/compute-type ladder: a 4 GB card cannot hold large-v3 in float16
    # (CUDA OOM), so fall back to int8 on CUDA, then CPU int8. Never raises
    # OOM to the caller; the effective choice is reflected in settings.
    last_error: Exception | None = None
    whisper_model = None
    candidates: list[tuple[str, str]] = []
    if resolved_device == "cuda":
        candidates = [("cuda", "float16"), ("cuda", "int8"), ("cpu", "int8")]
    else:
        candidates = [("cpu", "int8")]
    for cand_device, cand_compute in candidates:
        try:
            whisper_model = WhisperModel(model, device=cand_device, compute_type=cand_compute)
            resolved_device = cand_device
            break
        except Exception as error:  # OOM / unsupported compute type -> try next
            last_error = error
            continue
    if whisper_model is None:
        raise RuntimeError(f"could not load WhisperModel {model}: {last_error}")
    # Heavy imports are local so importing this module for the offline WER
    # tests does not require soundfile/scipy/faster_whisper.
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    # Load audio with soundfile + scipy (bypasses PyAV, which faster-whisper
    # 1.2.1 calls with the removed `metadata_errors` kwarg on av>=19).
    # Whisper expects 16 kHz mono float32; resample when needed.
    audio, sr = sf.read(str(audio_path), always_2d=True, dtype="float32")
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1, keepdims=True)
    audio = audio[:, 0]
    if sr != WHISPER_SAMPLE_RATE:
        audio = resample_poly(audio, WHISPER_SAMPLE_RATE, sr).astype(np.float32)
    segments, info = whisper_model.transcribe(
        audio,
        language=language,
        task="transcribe",
        word_timestamps=True,
        vad_filter=False,
        beam_size=5,
    )
    words: list[dict] = []
    text_parts: list[str] = []
    for segment in segments:
        text_parts.append(segment.text)
        for word in segment.words or []:
            words.append(
                {
                    "word": word.word,
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "probability": round(float(word.probability), 4),
                }
            )
    return {
        "words": words,
        "text": " ".join(part.strip() for part in text_parts if part.strip()),
        "language": info.language,
    }


def score_pair(reference_audio: str, hypothesis_audio: str, **kwargs) -> dict:
    """Transcribe reference and hypothesis audio, return both probes plus WER."""
    reference = probe(reference_audio, **kwargs)
    hypothesis = probe(hypothesis_audio, **kwargs)
    ref_words = [word["word"] for word in reference["words"]]
    hyp_words = [word["word"] for word in hypothesis["words"]]
    return {
        "reference": reference,
        "hypothesis": hypothesis,
        "wer": wer(ref_words, hyp_words),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asr_probe",
        description="Word-level ASR probe (faster-whisper large-v3): transcribe audio or compare two files with word-level WER.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("audio", nargs="?", help="audio file to transcribe")
    mode.add_argument(
        "--compare",
        nargs=2,
        metavar=("REFERENCE", "HYPOTHESIS"),
        help="transcribe REFERENCE then HYPOTHESIS and score HYPOTHESIS against REFERENCE (word-level WER)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="BCP-47 language code, e.g. id for Indonesian (default: auto-detect)",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="faster-whisper model (default: large-v3)"
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="auto|cuda|cpu (default: auto)")
    parser.add_argument("--json-out", type=Path, help="also write the JSON result to this file")
    args = parser.parse_args(argv)

    try:
        if args.compare:
            reference, hypothesis = args.compare
            result = score_pair(
                reference,
                hypothesis,
                language=args.language,
                model=args.model,
                device=args.device,
            )
        else:
            result = probe(args.audio, language=args.language, model=args.model, device=args.device)
    except Exception as error:  # model load / IO failures -> stderr + non-zero exit
        print(f"error: {error}", file=sys.stderr)
        return 3

    payload = json.dumps(result, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
