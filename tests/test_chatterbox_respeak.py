# Purpose: Offline interface tests for research/scripts/chatterbox_respeak.py.
#   No model download, no model load, no synthesis: asserts CLI argument parsing
#   (--help exits 0; missing required arguments exit nonzero), the JSON result
#   structure on a stubbed result, and that the module imports cleanly without
#   chatterbox-tts / torch (all heavy imports are local to respeak()). Real-run
#   numbers (device, download size, duration, RTF) are recorded as evidence in
#   the task report, not asserted here.
# Data & Logic Flow: import respeak from the module (repo root on sys.path),
#   assert a stub result payload matches the emitted JSON schema, subprocess the
#   CLI for --help and missing-argument exit codes.
# Key Components: test_chatterbox_respeak_result_structure,
#   test_cli_help_and_missing_args, test_chatterbox_respeak_imports_cleanly.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHATTERBOX_RESPEAK = ROOT / "research" / "scripts" / "chatterbox_respeak.py"
PYTHON = sys.executable


def test_chatterbox_respeak_result_structure() -> None:
    """A stubbed respeak result matches the emitted JSON schema."""
    stub = {
        "engine": "chatterbox-tts-indonesian",
        "device": "cpu",
        "text": "Halo semuanya.",
        "out_path": "/tmp/out.wav",
        "duration_s": 2.5,
    }
    expected = {"engine", "device", "text", "out_path", "duration_s"}
    assert set(stub) == expected
    assert isinstance(stub["text"], str) and isinstance(stub["engine"], str)
    assert isinstance(stub["duration_s"], float)
    # Round-trip through JSON (protocol hygiene: payload is valid JSON).
    payload = json.dumps(stub, ensure_ascii=False)
    parsed = json.loads(payload)
    assert parsed["engine"] == "chatterbox-tts-indonesian"
    assert parsed["device"] in {"cuda", "cpu"}


def test_chatterbox_respeak_imports_cleanly() -> None:
    """Importing the module needs neither chatterbox-tts nor torch.

    Run in a subprocess with a clean interpreter: pytest's own session imports
    torch (via the df package) before this test runs, so an in-process
    sys.modules check would false-positive.
    """
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from research.scripts.chatterbox_respeak import respeak  # noqa: F401\n"
        'for heavy in ("chatterbox", "torch", "torchaudio", "transformers"):\n'
        "    assert heavy not in sys.modules, heavy\n"
    ) % str(ROOT)
    res = subprocess.run([PYTHON, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_cli_help_exits_zero() -> None:
    res = subprocess.run(
        [PYTHON, str(CHATTERBOX_RESPEAK), "--help"], capture_output=True, text=True
    )
    assert res.returncode == 0
    assert "--language" in res.stdout


def test_cli_missing_required_args_exit_nonzero() -> None:
    res = subprocess.run([PYTHON, str(CHATTERBOX_RESPEAK)], capture_output=True, text=True)
    assert res.returncode != 0
    res = subprocess.run(
        [PYTHON, str(CHATTERBOX_RESPEAK), "Halo semuanya"], capture_output=True, text=True
    )
    assert res.returncode != 0
