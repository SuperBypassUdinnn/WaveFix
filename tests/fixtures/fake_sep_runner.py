#!/usr/bin/env python3
"""Fake separation runner for offline bench tests.

Implements the Task C-3 subprocess runner protocol (JSON lines on stdin/stdout)
and returns deterministic two-stem output (vocals / instrumental) so
``run_bench``'s ``task="separate"`` dispatch can be exercised without any real
weights, GPU, or network. Persists across chunks (reads stdin until EOF).
"""

from __future__ import annotations

import base64
import json
import sys

import numpy as np

SR = 48000


def respond(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def fail(code: str, message: str) -> None:
    respond({"ok": False, "code": code, "message": message})


def _stem_bytes(audio: np.ndarray) -> dict:
    return {
        "audio": base64.b64encode(np.ascontiguousarray(audio, dtype="<f4").tobytes()).decode(
            "ascii"
        ),
        "shape": [int(d) for d in audio.shape],
        "sr": SR,
    }


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            fail("ERR_PROTOCOL", "invalid json line")
            continue
        op = req.get("op")
        if op == "load":
            respond({"ok": True, "data": {"sr": SR}})
            continue
        if op == "chunk":
            data = req.get("data", {})
            audio_b64 = data.get("audio")
            shape = data.get("shape")
            if audio_b64 is None or shape is None:
                fail("ERR_PROTOCOL", "chunk missing audio/shape")
                continue
            chunk = (
                np.frombuffer(base64.b64decode(audio_b64), dtype="<f4")
                .reshape([int(d) for d in shape])
                .astype(np.float32, copy=False)
            )
            stems = {
                "vocals": (chunk * 0.9).astype(np.float32, copy=False),
                "instrumental": (chunk * 0.3).astype(np.float32, copy=False),
            }
            respond(
                {
                    "ok": True,
                    "data": {"stems": {name: _stem_bytes(stem) for name, stem in stems.items()}},
                }
            )
            continue
        fail("ERR_UNKNOWN", f"unknown op {op!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
