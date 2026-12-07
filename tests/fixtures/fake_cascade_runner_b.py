#!/usr/bin/env python3
"""Fake cascade runner stage B for offline cascade bench tests.

Implements the Task C-3 subprocess runner protocol (JSON lines on stdin/stdout)
and returns the input scaled by 2.0 at a fixed sample rate (44100), logging the
sample rate of every received chunk request to the path in
$CASCADE_TEST_SR_LOG_B so tests can assert whether a resample was inserted
upstream. Persists across chunks (reads stdin until EOF).
"""

from __future__ import annotations

import base64
import json
import os
import sys

import numpy as np

SR = 44100
GAIN = 2.0
LOG_ENV = "CASCADE_TEST_SR_LOG_B"


def respond(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> int:
    log_path = os.environ.get(LOG_ENV)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            respond({"ok": False, "code": "ERR_PROTOCOL", "message": "invalid json line"})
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
                respond(
                    {"ok": False, "code": "ERR_PROTOCOL", "message": "chunk missing audio/shape"}
                )
                continue
            chunk = (
                np.frombuffer(base64.b64decode(audio_b64), dtype="<f4")
                .reshape([int(d) for d in shape])
                .astype(np.float32, copy=False)
            )
            sr = int(data.get("sr", SR))
            if log_path:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(f"{sr}\n")
            out = (chunk * GAIN).astype(np.float32, copy=False)
            respond(
                {
                    "ok": True,
                    "data": {
                        "audio": base64.b64encode(
                            np.ascontiguousarray(out, dtype="<f4").tobytes()
                        ).decode("ascii"),
                        "shape": [int(d) for d in out.shape],
                        "sr": sr,
                    },
                }
            )
            continue
        respond({"ok": False, "code": "ERR_UNKNOWN", "message": f"unknown op {op!r}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
