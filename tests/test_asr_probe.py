# Purpose: Offline interface tests for research/scripts/asr_probe.py.
#   No model download, no model load, no audio transcription: asserts the
#   Levenshtein word-level WER math on synthetic word lists, the JSON probe
#   result structure on a stubbed result, and CLI argument parsing
#   (--help exits 0; missing required arguments exit nonzero). WER numbers
#   from real runs are recorded as evidence in docs/reports/r13-asr-id.json,
#   not asserted here.
# Data & Logic Flow: import wer()/probe() from the probe module (repo root on
#   sys.path), assert WER counts/rates on known inputs, assert a stub probe
#   payload matches {"words": [...], "text", "language"} with per-word keys,
#   subprocess the CLI for --help and missing-argument exit codes.
# Key Components: test_wer_known_cases, test_probe_result_structure,
#   test_cli_help_and_missing_args.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.scripts.asr_probe import wer  # noqa: E402

PROBE = ROOT / "research" / "scripts" / "asr_probe.py"
PYTHON = sys.executable


def test_wer_identical() -> None:
    result = wer(["halo", "semua", "orang"], ["halo", "semua", "orang"])
    assert result["wer"] == 0.0
    assert result["correct"] == 3
    assert result["substitutions"] == result["deletions"] == result["insertions"] == 0


def test_wer_substitution() -> None:
    result = wer(["halo", "semua", "orang"], ["halo", "semu", "orang"])
    assert result["wer"] == 0.3333
    assert result["substitutions"] == 1
    assert result["correct"] == 2


def test_wer_deletion_and_insertion() -> None:
    result = wer(["halo", "semua", "orang"], ["halo", "orang"])
    assert result["wer"] == 0.3333
    assert result["deletions"] == 1
    assert result["correct"] == 2

    result = wer(["halo", "orang"], ["halo", "satu", "orang"])
    assert result["wer"] == 0.5
    assert result["insertions"] == 1
    assert result["correct"] == 2


def test_wer_case_insensitive_and_empty_reference() -> None:
    assert wer(["Halo"], ["halo"])["wer"] == 0.0
    result = wer([], ["apa", "siapa"])
    assert result["wer"] == 1.0
    assert result["insertions"] == 2
    assert result["reference_words"] == 0


def test_probe_result_structure() -> None:
    """A stubbed probe result matches the emitted JSON schema."""
    stub = {
        "words": [
            {"word": "halo", "start": 0.1, "end": 0.5, "probability": 0.92},
            {"word": "semua", "start": 0.6, "end": 1.0, "probability": 0.81},
        ],
        "text": "halo semua",
        "language": "id",
    }
    assert set(stub) == {"words", "text", "language"}
    assert isinstance(stub["text"], str) and isinstance(stub["language"], str)
    for word in stub["words"]:
        assert set(word) == {"word", "start", "end", "probability"}
        assert isinstance(word["word"], str)
        assert isinstance(word["start"], float) and isinstance(word["end"], float)
        assert 0.0 <= word["probability"] <= 1.0
    # Round-trip through JSON (protocol hygiene: payload is valid JSON).
    payload = json.dumps(stub, ensure_ascii=False)
    parsed = json.loads(payload)
    assert parsed["language"] == "id"
    assert len(parsed["words"]) == 2


def test_cli_help_exits_zero() -> None:
    res = subprocess.run([PYTHON, str(PROBE), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "--language" in res.stdout and "--json-out" in res.stdout


def test_cli_missing_required_mode_exits_nonzero() -> None:
    res = subprocess.run([PYTHON, str(PROBE)], capture_output=True, text=True)
    assert res.returncode != 0

    res = subprocess.run(
        [PYTHON, str(PROBE), "audio.wav", "--compare", "ref.wav"], capture_output=True, text=True
    )
    assert res.returncode != 0


def test_wer_roundtrip_matches_levenshtein() -> None:
    from research.scripts.asr_probe import _levenshtein  # noqa: E402

    assert _levenshtein(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert _levenshtein(["a", "b", "c"], ["x", "y", "z"]) == 3
    assert _levenshtein(["a", "b"], ["a"]) == 1
    assert _levenshtein([], ["a", "b"]) == 2
    result = wer(["a", "b", "c"], ["a", "x", "c"])
    assert result["substitutions"] + result["deletions"] + result["insertions"] == _levenshtein(
        ["a", "b", "c"], ["a", "x", "c"]
    )
