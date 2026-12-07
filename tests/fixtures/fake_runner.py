#!/usr/bin/env python3
"""Fake subprocess runner for SubprocessAdapter tests.

Echoes each chunk scaled by 0.5 and includes a persisted counter in every
response to prove the runner stays alive across chunks of one job.
Protocol (JSON lines on stdin/stdout):
  in:  {"op": "load", "device": "cpu"}
  out: {"ok": true, "data": {"sr": 48000, "counter": 0}}
  in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [...], "sr": 48000}}
  out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [...], "sr": 48000, "counter": N}}
  in:  {"op": "chunk", "data": {"audio": ..., "shape": [...], "sr": 48000, "crash": true}}
  out: (none; writes to stderr and exits 1 to simulate a runner crash)
"""

from __future__ import annotations

import base64
import json
import sys

import numpy as np

counter = 0


def respond(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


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
        counter = 0
        respond({"ok": True, "data": {"sr": 48000, "counter": counter}})
        continue
    if op == "chunk":
        data = req.get("data", {})
        if data.get("crash"):
            sys.stderr.write("runner crashed on purpose\n")
            sys.stderr.flush()
            sys.exit(1)
        audio = np.frombuffer(base64.b64decode(data["audio"]), dtype="<f4").reshape(data["shape"])
        counter += 1
        out = (audio * 0.5).astype(np.float32)
        respond(
            {
                "ok": True,
                "data": {
                    "audio": base64.b64encode(out.tobytes()).decode("ascii"),
                    "shape": list(out.shape),
                    "sr": int(data.get("sr", 48000)),
                    "counter": counter,
                },
            }
        )
        continue
