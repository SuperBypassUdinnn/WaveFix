# Purpose: SubprocessAdapter — a ModelAdapter that drives a model through an
#   isolated subprocess runner, keeping the runner process alive across chunks
#   of one job (stateless per-chunk spawns are a defect).
# Data & Logic Flow: load(device) spawns `<venv_python> <runner> --load --device
#   <device>` and keeps stdin/stdout pipes open; process_chunk(chunk)
#   serializes the float32 chunk as base64 little-endian bytes plus shape/sr,
#   writes one JSON request line `{"op": "chunk", "data": {...}}` to the
#   runner's stdin and reads one JSON response line `{"ok": true, "data": ...}`
#   or `{"ok": false, "code": "ERR_..."}` from stdout; a runner crash surfaces
#   AudioError carrying the stderr tail; close() terminates the runner.
# Key Components: SubprocessAdapter (ModelAdapter subclass).

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from df.adapters.base import ModelAdapter, ModelInfo
from df.adapters.registry import ModelSpec
from df.config import config
from df.io import AudioError

REPO_ROOT = Path(__file__).resolve().parents[3]


class SubprocessAdapter(ModelAdapter):
    """ModelAdapter that runs a model in an isolated subprocess runner."""

    def __init__(self, spec: ModelSpec) -> None:
        if spec.isolation != "subprocess":
            raise ValueError(
                f"SubprocessAdapter requires isolation='subprocess', got {spec.isolation!r}"
            )
        if not spec.runner or not spec.venv_python:
            raise ValueError(
                "SubprocessAdapter requires spec.runner and spec.venv_python to be set"
            )
        self.spec = spec
        runner = spec.runner
        venv_python = spec.venv_python
        if runner and not os.path.isabs(runner):
            runner = str(REPO_ROOT / runner)
        if venv_python and not os.path.isabs(venv_python):
            venv_python = str(REPO_ROOT / venv_python)
        self._runner = runner
        self._venv_python = venv_python
        self.info = ModelInfo(
            spec.name,
            spec.task,
            0,
            spec.isolation,
            ("cpu",),
            spec.license,
            spec.version,
        )
        self._proc: subprocess.Popen[str] | None = None
        self._device: str | None = None
        self.sample_rate: int = 0

    @property
    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def load(self, device: str) -> None:
        if self._alive:
            return
        # The CLI resolves the internal sample rate via df.config.ModelParams,
        # so ensure the df config is loaded (defaults) before any chunk is
        # processed. DFN3's init_df does this; the subprocess runner does not.
        config.use_defaults(allow_reload=True)
        try:
            spawn_cmd = [self._venv_python, self._runner, "--load", "--device", device]
            # The runner selects its registry entry (and thus its weights/config) via
            # --model-name; spec.name is that entry. melband-denoise keeps the built-in
            # default; roformer-sep needs it to load its separation config.
            if self.spec.name:
                spawn_cmd += ["--model-name", self.spec.name]
            # --task selects single output (enhance) vs multi-stem dict (separate).
            spawn_cmd += ["--task", self.spec.task]
            # --mode selects the VoiceFixer restoration mode (default "0").
            if self.spec.mode:
                spawn_cmd += ["--mode", str(self.spec.mode)]
            self._proc = subprocess.Popen(
                spawn_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise AudioError(
                f"failed to spawn runner {self._runner}: {exc}"
            ) from exc
        self._device = device
        # Ack load so a dead runner surfaces immediately at load time; capture
        # sample_rate from the runner if it reports one.
        try:
            resp = self._transact({"op": "load", "device": device})
        except AudioError:
            self.close()
            raise
        data = resp.get("data", {}) if isinstance(resp, dict) else {}
        sr = data.get("sr") if isinstance(data, dict) else None
        if sr is not None:
            try:
                self.sample_rate = int(sr)
            except (TypeError, ValueError):
                self.sample_rate = 0

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        payload = {
            "audio": base64.b64encode(
                np.ascontiguousarray(chunk, dtype="<f4").tobytes()
            ).decode("ascii"),
            "shape": [int(d) for d in chunk.shape],
            "sr": self.sample_rate,
        }
        try:
            resp = self._transact({"op": "chunk", "data": payload})
        except AudioError:
            raise
        if not isinstance(resp, dict) or not resp.get("ok"):
            code = resp.get("code", "ERR_UNKNOWN") if isinstance(resp, dict) else "ERR_UNKNOWN"
            raise AudioError(f"runner error: {code}")
        data = resp.get("data", {})
        stems = data.get("stems")
        if isinstance(stems, dict):
            # Multi-output form (separation models): {"<stem>": {audio, shape, sr}}.
            result: dict[str, np.ndarray] = {}
            for name, entry in stems.items():
                if not isinstance(entry, dict):
                    raise AudioError(f"runner response stem {name!r} missing audio/shape data")
                audio_b64 = entry.get("audio")
                shape = entry.get("shape")
                if audio_b64 is None or shape is None:
                    raise AudioError(f"runner response stem {name!r} missing audio/shape data")
                result[str(name)] = (
                    np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(shape)
                ).astype(np.float32, copy=False)
            return result
        audio_b64 = data.get("audio")
        shape = data.get("shape")
        if audio_b64 is None or shape is None:
            raise AudioError("runner response missing audio/shape data")
        audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(shape)
        return audio.astype(np.float32, copy=False)

    def _transact(self, request: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise AudioError("subprocess runner is not running; call load(device) first")
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            # Runner died mid-job; surface its stderr tail.
            raise AudioError("runner died mid-job: " + self._stderr_tail())
        # Read until a JSON response line arrives; tolerate incidental
        # non-JSON lines (library warnings) that escaped the runner's
        # stdout isolation, without re-sending the request.
        while True:
            line = proc.stdout.readline()
            if not line:
                rc = proc.poll()
                raise AudioError(
                    f"runner exited (rc={rc}) during transaction: {self._stderr_tail()}"
                )
            stripped = line.strip()
            if stripped.startswith("{"):
                return json.loads(stripped)

    def _stderr_tail(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            _, err = self._proc.communicate(timeout=3)
            err = err or ""
        except subprocess.TimeoutExpired:
            self._proc.kill()
            _, err = self._proc.communicate()
            err = err or ""
        return "\n".join(err.splitlines()[-5:])

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        except OSError:
            pass
