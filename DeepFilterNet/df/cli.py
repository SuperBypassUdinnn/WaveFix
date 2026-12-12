# Purpose: `wavefix` command-line interface — the agent-facing command surface
#   for WaveFix (spec section 5.4). Task 10 core: the `enhance` command with a
#   machine-readable JSON-lines protocol; `models` subcommands and the Task 15
#   `bench` evaluation harness are also dispatched here.
# Data & Logic Flow: argv -> argparse -> per-file job: registry model
#   resolution -> device resolution (GPU-first auto with CPU fallback) ->
#   ffmpeg input decode -> load/resample to 48 kHz -> file-level chunk plan ->
#   adapter.process_chunk per chunk (progress events) -> concat -> resample
#   back -> encode by output suffix -> sidecar metrics JSON. Events go to
#   stdout when --json is set; human-readable progress goes to stderr otherwise.
#   The `models` family reads the registry (list) and resolves one model
#   (info: weights path via ensure_weights, sample rate, device support).
#   `bench` runs in-process enhancement per (model, fixture), collects si_sdr
#   (ref=clean, est=enhanced) and RTF, and writes a report JSON.
# Key Components: main(argv), run(), emit(), write_sidecar(), _cmd_enhance(),
#   run_bench(), _cmd_bench(), _cmd_models(), _cmd_models_list(),
#   _cmd_models_info(), _build_adapter(), _fail(); stable exit codes (0 ok, 2
#   usage, 3 model, 4 I/O, 5 cancelled) and ERR_* error codes.

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from df.chunker import plan_chunks, validate_chunk_size
from df.adapters.registry import (
    RegistryError,
    ensure_weights,
    load_registry,
    resolve_model,
)
from df.device import resolve_device
from df.enhance import ModelParams
from df.eval import si_sdr
from df.eval.fixtures import Fixture, load_fixtures
from df.io import AudioError, ensure_wav_input, encode_output, load_audio, resample

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_OK = 0
EXIT_FATAL = 1
EXIT_USAGE = 2
EXIT_MODEL = 3
EXIT_IO = 4
EXIT_CANCELLED = 5


def _df_sr() -> int:
    """Internal sample rate, resolved lazily (config loads at first use)."""
    return ModelParams().sr


def emit(event: dict, json_mode: bool) -> None:
    """Emit one protocol line: JSON to stdout, human text to stderr."""
    if json_mode:
        print(json.dumps(event, ensure_ascii=False), flush=True)
        return
    kind = event.get("event")
    if kind == "error":
        print(f"error: [{event.get('code')}] {event.get('message')}", file=sys.stderr)
    elif kind == "progress":
        print(
            f"{event.get('percent', 0):5.1f}% "
            f"(chunk {event.get('chunk_index') + 1}/{event.get('total_chunks')})",
            file=sys.stderr,
        )
    elif kind == "result_final":
        print(
            f"done: {event.get('output')} (rtf {event.get('rtf'):.3f}, "
            f"device {event.get('device_effective')})",
            file=sys.stderr,
        )
    else:
        print(
            f"{kind}: {json.dumps({k: v for k, v in event.items() if k != 'event'})}",
            file=sys.stderr,
        )


def write_sidecar(out_path: Path, meta: dict) -> Path:
    """Write the per-file metrics sidecar next to the enhanced output."""
    path = Path(str(out_path) + ".wavefix.json")
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _fail(code: str, message: str, json_mode: bool, file: str | None = None) -> int:
    """Emit an error event and return the mapped exit code.

    When ``file`` is given (batch mode) the event carries a ``"file"`` key so
    consumers can attribute the error to a specific input.
    """
    event = {"event": "error", "code": code, "message": message}
    if file is not None:
        event["file"] = file
    emit(event, json_mode)
    return {
        "ERR_USAGE": EXIT_USAGE,
        "ERR_MODEL": EXIT_MODEL,
        "ERR_IO": EXIT_IO,
        "ERR_CANCELLED": EXIT_CANCELLED,
        "ERR_DEVICE": EXIT_MODEL,
    }[code]


class _DeviceError(Exception):
    """Raised when model loading fails without a fallback path."""


def _build_adapter(spec, args):
    """Construct the concrete adapter named by the registry spec.

    For ``dfn3`` adapters the spec's weights are resolved through
    ``ensure_weights`` (WaveFix cache, legacy cache, or upstream download) and
    handed to the adapter so ``load()`` initializes ``init_df`` from that model
    directory. A ``weights`` of ``None`` keeps the bundled-default behavior.
    """
    from df.adapters.dfn3 import DFN3Adapter
    from df.adapters.subprocess import SubprocessAdapter

    if spec.adapter == "dfn3":
        weights_dir = ensure_weights(spec)
        return DFN3Adapter(
            post_filter=bool(args.pf),
            atten_lim_db=args.atten_lim,
            weights_dir=weights_dir,
        )
    if spec.adapter == "subprocess":
        return SubprocessAdapter(spec)
    raise RegistryError(f"unknown adapter type {spec.adapter!r} for {spec.name!r}")


def _load_with_fallback(spec, args, json_mode, job_id, device_str):
    """Load the adapter on device_str; CUDA failures fall back to CPU.

    Returns (adapter, device_effective) or raises _DeviceError with the
    ERR_DEVICE message when even CPU cannot load.
    """
    adapter = _build_adapter(spec, args)
    try:
        adapter.load(device_str)
        return adapter, device_str
    except Exception as error:  # noqa: BLE001 - any CUDA init failure falls back
        if not device_str.startswith("cuda"):
            raise _DeviceError(f"model load failed on {device_str}: {error}")
        emit(
            {
                "event": "warning",
                "code": "WARN_DEVICE_FALLBACK",
                "message": f"device {device_str} failed ({error}); falling back to cpu",
            },
            json_mode,
        )
        adapter = _build_adapter(spec, args)
        adapter.load("cpu")
        return adapter, "cpu"


def _output_path_for(args, input_path: str, is_batch: bool) -> Path:
    """Output path for one batch input.

    In batch mode ``-o`` is an output directory and outputs are named
    ``<stem>_enhanced.wav``. In single-file mode ``-o`` is the output file
    itself. Without ``-o`` the output sits next to the input.
    """
    src = Path(input_path)
    if args.out:
        if is_batch:
            return Path(args.out) / (src.stem + "_enhanced.wav")
        return Path(args.out)
    return src.with_name(src.stem + "_enhanced.wav")


def _enhance_one(
    args, spec, device, weights, adapter, device_effective, input_path, out_path, cancel
) -> int:
    """Enhance one input file (per-file job). Returns a stable exit code.

    Single-file mode and batch mode both route through here. A single bad
    file emits ``error`` (with ``"file"``) and returns EXIT_IO; the caller
    decides whether the batch continues.
    """
    json_mode = bool(args.json)
    job_id = uuid.uuid4().hex[:12]
    input_path = Path(input_path)

    if not input_path.is_file():
        return _fail(
            "ERR_IO", f"input file not found: {input_path}", json_mode, file=str(input_path)
        )

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return _fail(
            "ERR_IO",
            f"cannot create output dir for {out_path}: {error}",
            json_mode,
            file=str(input_path),
        )

    workdir = Path(tempfile.mkdtemp(prefix="wavefix-"))
    try:
        # The adapter load brings the model config up (df.config), which the
        # later _df_sr()/load_audio calls depend on.
        try:
            wav = ensure_wav_input(input_path, workdir)
        except AudioError as error:
            return _fail("ERR_IO", str(error), json_mode, file=str(input_path))
        try:
            audio, meta = load_audio(str(wav), sr=_df_sr())
        except AudioError as error:
            # A bad input still reports a per-file job_started, then the error.
            emit(
                {
                    "event": "job_started",
                    "job_id": job_id,
                    "input": str(input_path),
                    "model": spec.name,
                    "device_effective": device_effective,
                    "total_chunks": 0,
                },
                json_mode,
            )
            return _fail("ERR_IO", str(error), json_mode, file=str(input_path))
        except Exception as error:  # corrupt / unreadable audio (e.g. torchaudio RuntimeError)
            emit(
                {
                    "event": "job_started",
                    "job_id": job_id,
                    "input": str(input_path),
                    "model": spec.name,
                    "device_effective": device_effective,
                    "total_chunks": 0,
                },
                json_mode,
            )
            return _fail(
                "ERR_IO", f"cannot read {input_path}: {error}", json_mode, file=str(input_path)
            )

        if args.chunk == "auto":
            mode, size_s = "auto", 60
        else:
            try:
                size_s = validate_chunk_size(int(args.chunk))
            except ValueError as error:
                return _fail("ERR_USAGE", str(error), json_mode, file=str(input_path))
            mode = "preset"
        chunks = plan_chunks(audio.shape[-1], _df_sr(), mode, size_s)

        emit(
            {
                "event": "job_started",
                "job_id": job_id,
                "input": str(input_path),
                "model": spec.name,
                "device_effective": device_effective,
                "total_chunks": len(chunks),
            },
            json_mode,
        )

        pieces: list[np.ndarray] = []
        total = 0

        def _sigint_handler(signum, frame):
            cancel["flag"] = True

        previous_handler = signal.signal(signal.SIGINT, _sigint_handler)
        try:
            for index, (start, end) in enumerate(chunks):
                if cancel["flag"]:
                    return _fail(
                        "ERR_CANCELLED", "cancelled by user", json_mode, file=str(input_path)
                    )
                emit(
                    {
                        "event": "progress",
                        "job_id": job_id,
                        "chunk_index": index,
                        "total_chunks": len(chunks),
                        "percent": (index / len(chunks)) * 100.0,
                    },
                    json_mode,
                )
                chunk = audio[:, start:end].numpy().astype(np.float32)
                t0 = time.time()
                try:
                    out_chunk = adapter.process_chunk(chunk)
                except torch.cuda.OutOfMemoryError as error:
                    if not device_effective.startswith("cuda"):
                        raise
                    emit(
                        {
                            "event": "warning",
                            "code": "WARN_DEVICE_FALLBACK",
                            "message": f"cuda OOM ({error}); falling back to cpu",
                        },
                        json_mode,
                    )
                    adapter.close()
                    adapter = _build_adapter(spec, args)
                    adapter.load("cpu")
                    device_effective = "cpu"
                    out_chunk = adapter.process_chunk(chunk)
                elapsed = time.time() - t0
                chunk_seconds = (end - start) / _df_sr()
                total += elapsed
                pieces.append(np.asarray(out_chunk, dtype=np.float32))
                emit(
                    {
                        "event": "chunk_done",
                        "job_id": job_id,
                        "chunk_index": index,
                        "rtf": elapsed / chunk_seconds if chunk_seconds else 0.0,
                    },
                    json_mode,
                )
            if cancel["flag"]:
                return _fail("ERR_CANCELLED", "cancelled by user", json_mode, file=str(input_path))
            enhanced = torch.from_numpy(np.concatenate(pieces, axis=-1))
            out_audio = resample(enhanced, _df_sr(), meta.sample_rate)
            encode_output(out_audio, meta.sample_rate, out_path)
            duration_s = audio.shape[-1] / _df_sr()
            rtf = total / duration_s if duration_s else 0.0
            sidecar = write_sidecar(
                out_path,
                {
                    "model": spec.name,
                    "weights": weights,
                    "device_effective": device_effective,
                    "duration_s": round(duration_s, 4),
                    "rtf": round(rtf, 4),
                    "sample_rate": int(meta.sample_rate),
                    "chunks": len(chunks),
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            emit(
                {
                    "event": "result_final",
                    "job_id": job_id,
                    "input": str(input_path),
                    "output": str(out_path),
                    "model": spec.name,
                    "device_effective": device_effective,
                    "duration_s": round(duration_s, 4),
                    "rtf": round(rtf, 4),
                    "sidecar": str(sidecar),
                },
                json_mode,
            )
            return EXIT_OK
        except KeyboardInterrupt:
            return _fail("ERR_CANCELLED", "cancelled by user", json_mode, file=str(input_path))
        finally:
            signal.signal(signal.SIGINT, previous_handler)
    except AudioError as error:
        return _fail("ERR_IO", str(error), json_mode, file=str(input_path))
    except FileNotFoundError as error:
        return _fail("ERR_IO", str(error), json_mode, file=str(input_path))
    except OSError as error:
        return _fail("ERR_IO", str(error), json_mode, file=str(input_path))
    finally:
        for stale in workdir.glob("*"):
            stale.unlink(missing_ok=True)
        workdir.rmdir()


class _BenchArgs:
    """Throwaway namespace for adapter construction without CLI args."""

    pf = False
    atten_lim = None


def _bench_enhance_one(adapter, audio, sr: int) -> tuple:
    """Enhance ``audio`` ([C, T] tensor at ``sr``) in-process, reusing the
    enhance job's chunk loop. Returns (enhanced_tensor, rtf, duration_s)."""
    chunks = plan_chunks(audio.shape[-1], sr, "auto", 60)
    pieces: list = []
    total = 0.0
    for start, end in chunks:
        t0 = time.time()
        chunk = audio[:, start:end].numpy().astype(np.float32)
        out_chunk = adapter.process_chunk(chunk)
        elapsed = time.time() - t0
        total += elapsed
        pieces.append(np.asarray(out_chunk, dtype=np.float32))
    enhanced = torch.from_numpy(np.concatenate(pieces, axis=-1))
    duration_s = audio.shape[-1] / sr
    rtf = total / duration_s if duration_s else 0.0
    return enhanced, rtf, duration_s


def _mono(tensor) -> np.ndarray:
    """Collapse a [C, T] tensor to a 1-D float64 numpy array (channel 0)."""
    array = tensor.numpy().astype(np.float64)
    if array.ndim > 1:
        array = array[0]
    return array.reshape(-1)


def _si_sdr_db(clean, enhanced) -> float | str:
    """SI-SDR dB between clean and enhanced, trimmed to the shorter length.

    Returns ``round(value, 4)`` for finite values, or the string ``"inf"`` when
    the estimate is an exact scaled copy of the reference (JSON has no
    Infinity literal; strict parsers reject it).
    """
    ref = _mono(clean)
    est = _mono(enhanced)
    n = min(ref.shape[0], est.shape[0])
    ref, est = ref[:n], est[:n]
    value = si_sdr(ref, est)
    if value == float("inf"):
        return "inf"
    return round(value, 4)


def _metrics_venv_python() -> str | None:
    """Path to the isolated research metrics venv python, or None if absent.

    DNSMOS/PESQ live in ``research/venvs/metrics`` (onnxruntime/pesq) and are
    deliberately never installed in the main venv, so optional metric scoring
    shells out to that interpreter when available and degrades gracefully
    otherwise.
    """
    for name in ("bin/python", "bin/python3"):
        candidate = REPO_ROOT / "research" / "venvs" / "metrics" / name
        if candidate.is_file():
            return str(candidate)
    return None


def _dnsmos_ovrl(enhanced: np.ndarray, sr: int, metrics_venv: str | None) -> float | None:
    """DNSMOS OVRL of ``enhanced`` ([C, T] tensor at ``sr``) via the metrics venv.

    Returns ``None`` when the metrics venv is unavailable or scoring fails, so
    the caller can omit the metric rather than fail the whole bench run.
    """
    if metrics_venv is None:
        return None
    payload = {
        "audio": base64.b64encode(
            np.ascontiguousarray(enhanced.numpy(), dtype="<f4").tobytes()
        ).decode("ascii"),
        "shape": [int(d) for d in enhanced.shape],
        "sr": int(sr),
    }
    script = (
        "import base64,json,os,sys\n"
        "import numpy as np\n"
        'dfp=os.environ.get("WAVEFIX_DF_PYTHONPATH")\n'
        "if dfp:\n"
        "    sys.path.insert(0, dfp)\n"
        "from df.eval.metrics import dnsmos_score\n"
        "req=json.load(sys.stdin)\n"
        'audio=np.frombuffer(base64.b64decode(req["audio"]),dtype="<f4").reshape(req["shape"]).astype(np.float64)\n'
        'print(repr(float(dnsmos_score(None, audio, int(req["sr"])))))\n'
    )
    env = dict(os.environ)
    env["WAVEFIX_DF_PYTHONPATH"] = str(REPO_ROOT / "DeepFilterNet")
    try:
        result = subprocess.run(
            [metrics_venv, "-c", script],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:  # noqa: BLE001 - metrics venv is best-effort
        pass
    return None


def _stem_match(ref_stems: dict[str, Path], est_name: str) -> str | None:
    """Map an estimated stem name to a reference stem key, case-insensitively.

    Direct matches win; ``no_vocals``/``other`` fall back to ``instrumental``
    (mix-minus-vocals is the instrumental proxy). Returns None when no ref
    stem matches, so that stem is skipped.
    """
    key = est_name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in ref_stems:
        return key
    if key in ("no_vocals", "non_vocals", "other", "accompaniment"):
        for ref in ref_stems:
            if ref.strip().lower().replace(" ", "_").replace("-", "_") in (
                "instrumental",
                "accompaniment",
            ):
                return ref
    return None


def _per_stem_si_sdr(
    enhanced: dict[str, np.ndarray], fixture: Fixture, sr: int
) -> dict[str, float | str] | None:
    """Per-stem SI-SDR between estimated stems and the fixture's reference stems.

    Returns ``None`` when the fixture provides no reference stems (the caller
    then records RTF + duration only). Otherwise maps each matched reference
    stem key to its SI-SDR (``"inf"`` or rounded float, see ``_si_sdr_db``).
    """
    if not fixture.stems:
        return None
    out: dict[str, float | str] = {}
    for est_name, est_tensor in enhanced.items():
        match = _stem_match(fixture.stems, est_name)
        if match is None:
            continue
        ref_path = fixture.stems[match]
        ref_audio, _ = load_audio(str(ref_path), sr=sr)
        out[match] = _si_sdr_db(ref_audio, est_tensor)
    return out or None


def _bench_separate_one(adapter, audio, sr: int) -> tuple[dict[str, np.ndarray], float, float]:
    """Separate ``audio`` ([C, T] tensor at ``sr``) chunk-by-chunk.

    Reuses the enhance job's chunk loop. Returns (stem-name -> enhanced tensor,
    rtf, duration_s). Every stem keeps input length (runner contract).
    """
    chunks = plan_chunks(audio.shape[-1], sr, "auto", 60)
    pieces: dict[str, list] = {}
    total = 0.0
    for start, end in chunks:
        t0 = time.time()
        chunk = audio[:, start:end].numpy().astype(np.float32)
        out_chunk = adapter.process_chunk(chunk)
        elapsed = time.time() - t0
        total += elapsed
        if not isinstance(out_chunk, dict):
            raise AudioError(
                f"separation model {getattr(adapter, 'spec', None)} returned a single array, expected a stem dict"
            )
        for name, stem in out_chunk.items():
            pieces.setdefault(name, []).append(np.asarray(stem, dtype=np.float32))
    enhanced = {
        name: torch.from_numpy(np.concatenate(parts, axis=-1)) for name, parts in pieces.items()
    }
    duration_s = audio.shape[-1] / sr
    rtf = total / duration_s if duration_s else 0.0
    return enhanced, rtf, duration_s


def run_bench(models: list, fixture_dir: Path, device: str, out: Path) -> dict:
    """Run in-process bench over ``models`` x fixtures and write report JSON.

    Dispatches on each model's registry ``task``: ``enhance`` models are scored
    against the fixture ``clean`` reference (si_sdr + optional DNSMOS + RTF);
    ``separate`` models return stem dicts and are scored per reference stem
    (per-stem si_sdr when the fixture provides reference stems, RTF +
    duration only otherwise).

    Returns ``{"schema", "generated_at", "device_requested", "manifest",
    "manifest_sha256", "results": [...]}``. Unknown model names raise
    ``RegistryError``; invalid device specs raise ``ValueError``.
    """
    fixture_path = Path(fixture_dir)
    if fixture_path.is_dir():
        fixture_path = fixture_path / "bench_fixtures.json"
    out = Path(out)
    fixtures = load_fixtures(fixture_path)
    manifest_sha = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    device_resolved = resolve_device(device)
    metrics_venv = _metrics_venv_python()
    results: list = []
    device_effective = "cpu"
    for model_name in models:
        spec = resolve_model(model_name)
        if spec.adapter == "dfn3":
            weights = ensure_weights(spec)
        elif spec.weights:
            weights = ensure_weights(spec)  # returns spec.weights when it exists
        else:
            weights = None  # runner resolves weights itself (e.g. demucs htdemucs from HF cache)
        if weights:
            weights_ok = Path(weights).is_dir() or Path(weights).is_file()
            if not weights_ok:
                raise RegistryError(f"weights not found at {weights}")
        adapter, device_effective = _load_with_fallback(
            spec, _BenchArgs(), False, uuid.uuid4().hex[:12], str(device_resolved)
        )
        try:
            sr = _df_sr()
            for fixture in fixtures:
                noisy, meta = load_audio(str(fixture.noisy), sr=sr)
                if spec.task == "separate":
                    enhanced, rtf, duration_s = _bench_separate_one(adapter, noisy, sr)
                    results.append(
                        {
                            "model": spec.name,
                            "task": "separate",
                            "fixture": fixture.name,
                            "si_sdr_db": _per_stem_si_sdr(enhanced, fixture, sr),
                            "rtf": round(rtf, 4),
                            "duration_s": round(duration_s, 4),
                            "device_effective": device_effective,
                        }
                    )
                else:
                    if fixture.clean is None:
                        # Separation-only fixture: no clean reference, so an
                        # enhance model cannot be scored here; skip it.
                        continue
                    clean, _ = load_audio(str(fixture.clean), sr=sr)
                    enhanced, rtf, duration_s = _bench_enhance_one(adapter, noisy, sr)
                    row = {
                        "model": spec.name,
                        "fixture": fixture.name,
                        "si_sdr_db": _si_sdr_db(clean, enhanced),
                        "rtf": round(rtf, 4),
                        "duration_s": round(duration_s, 4),
                        "device_effective": device_effective,
                    }
                    dnsmos = _dnsmos_ovrl(enhanced, sr, metrics_venv)
                    if dnsmos is not None:
                        row["dnsmos_ovrl"] = round(dnsmos, 4)
                    results.append(row)
        finally:
            adapter.close()
    report = {
        "schema": "wavefix.r1.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "device_requested": device,
        "manifest": str(fixture_path),
        "manifest_sha256": manifest_sha,
        "results": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _cmd_enhance(args) -> int:
    """Enhance one input file, or a directory/manifest batch of files.

    Modes (exactly one must be given):
      - single file:       positional ``input``
      - directory batch:   ``--input-dir DIR``
      - manifest batch:    ``--manifest FILE`` (JSON array, relative to manifest dir)

    Returns EXIT_OK when every file succeeded, EXIT_IO if any I/O error
    occurred, EXIT_CANCELLED if the batch was cancelled.
    """
    json_mode = bool(args.json)

    try:
        spec = resolve_model(args.model)
    except RegistryError as error:
        return _fail("ERR_MODEL", str(error), json_mode)

    try:
        device = resolve_device(args.device)
    except ValueError as error:
        return _fail("ERR_USAGE", f"invalid --device {args.device!r}: {error}", json_mode)

    try:
        weights = ensure_weights(spec)
    except RegistryError as error:
        return _fail("ERR_MODEL", str(error), json_mode)
    if not Path(weights).exists():
        return _fail("ERR_MODEL", f"weights not found at {weights}", json_mode)

    # Resolve the input list for the chosen mode.
    inputs: list[str] = []
    if args.input_dir and args.manifest:
        return _fail("ERR_USAGE", "use either --input-dir or --manifest, not both", json_mode)
    if args.input_dir:
        in_dir = Path(args.input_dir)
        if not in_dir.is_dir():
            return _fail("ERR_IO", f"input directory not found: {in_dir}", json_mode)
        inputs = [str(p) for p in sorted(in_dir.iterdir()) if p.is_file()]
    elif args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            return _fail("ERR_IO", f"manifest not found: {manifest_path}", json_mode)
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            return _fail("ERR_IO", f"cannot read manifest {manifest_path}: {error}", json_mode)
        if not isinstance(entries, list):
            return _fail("ERR_IO", f"manifest must be a JSON array: {manifest_path}", json_mode)
        base = manifest_path.parent
        inputs = [str(base / entry) for entry in entries]
    elif args.input is not None:
        inputs = [args.input]
    else:
        return _fail("ERR_USAGE", "provide an input file, --input-dir, or --manifest", json_mode)

    if not inputs:
        return _fail("ERR_USAGE", "no input files to enhance", json_mode)

    # Load the adapter once; reused by every per-file job.
    try:
        adapter, device_effective = _load_with_fallback(
            spec, args, json_mode, uuid.uuid4().hex[:12], str(device)
        )
    except _DeviceError as error:
        return _fail("ERR_DEVICE", str(error), json_mode)

    cancel = {"flag": False}
    previous_handler = signal.signal(
        signal.SIGINT, lambda signum, frame: cancel.__setitem__("flag", True)
    )
    try:
        is_batch = bool(args.input_dir or args.manifest)
        any_io_error = False
        for input_path in inputs:
            if cancel["flag"]:
                break
            out_path = _output_path_for(args, input_path, is_batch)
            rc = _enhance_one(
                args,
                spec,
                device,
                weights,
                adapter,
                device_effective,
                input_path,
                out_path,
                cancel,
            )
            if rc == EXIT_CANCELLED:
                return EXIT_CANCELLED
            if rc == EXIT_IO:
                any_io_error = True
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    if cancel["flag"]:
        return EXIT_CANCELLED
    if any_io_error:
        return EXIT_IO
    return EXIT_OK


def _cmd_bench(args) -> int:
    """`wavefix bench`: run in-process enhancement bench over fixtures.

    Prints a markdown comparison table (human mode) or the report JSON
    (--json), and always writes the report file to ``-o``/``--out``.
    """
    json_mode = bool(args.json)
    try:
        report = run_bench(args.models, Path(args.fixtures), args.device, Path(args.out))
    except RegistryError as error:
        return _fail("ERR_MODEL", str(error), json_mode)
    except ValueError as error:
        return _fail("ERR_USAGE", str(error), json_mode)
    if json_mode:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print("| model | fixture | si_sdr_db | rtf | duration_s | device_effective |")
        print("| --- | --- | --- | --- | --- | --- |")
        for row in report["results"]:
            si = row["si_sdr_db"]
            si_text = si if isinstance(si, str) else f"{si:.4f}"
            print(
                f"| {row['model']} | {row['fixture']} | {si_text} | {row['rtf']:.4f} | "
                f"{row['duration_s']:.4f} | {row['device_effective']} |"
            )
    return EXIT_OK


class _InfoArgs:
    """Throwaway namespace for adapter construction without CLI args."""

    pf = False
    atten_lim = None


def _cmd_models(args) -> int:
    """`wavefix models` dispatch: list | info."""
    if args.subcommand == "list":
        return _cmd_models_list(args)
    if args.subcommand == "info":
        return _cmd_models_info(args)
    return EXIT_USAGE


def _cmd_models_list(args) -> int:
    """List registered models: one line per model (name task license isolation)."""
    json_mode = bool(args.json)
    rows = [
        {
            "name": spec.name,
            "task": spec.task,
            "license": spec.license,
            "isolation": spec.isolation,
        }
        for spec in load_registry()
    ]
    if json_mode:
        print(json.dumps(rows, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['name']}  {row['task']}  {row['license']}  {row['isolation']}")
    return EXIT_OK


def _cmd_models_info(args) -> int:
    """Detail for one model: weights path (via ensure_weights), sample rate,
    device support. Unknown name exits 3 with ERR_MODEL.
    """
    json_mode = bool(args.json)
    try:
        spec = resolve_model(args.name)
    except RegistryError as error:
        return _fail("ERR_MODEL", str(error), json_mode)

    weights = ensure_weights(spec)
    adapter = _build_adapter(spec, _InfoArgs())
    info = {
        "name": spec.name,
        "task": spec.task,
        "license": spec.license,
        "isolation": spec.isolation,
        "version": spec.version,
        "weights": weights,
        "sample_rate": adapter.info.sample_rate,
        "device_support": list(adapter.info.device_support),
    }
    if json_mode:
        print(json.dumps(info, ensure_ascii=False))
    else:
        for key in (
            "name",
            "task",
            "license",
            "isolation",
            "version",
            "weights",
            "sample_rate",
            "device_support",
        ):
            print(f"{key}: {info[key]}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the wavefix argument parser (enhance core; more later)."""
    parser = argparse.ArgumentParser(prog="wavefix")
    sub = parser.add_subparsers(dest="command")
    enhance = sub.add_parser("enhance", help="enhance noisy audio files")
    models = sub.add_parser("models", help="model registry queries")
    models_sub = models.add_subparsers(dest="subcommand", required=True)
    models_list = models_sub.add_parser("list", help="list registered models")
    models_list.add_argument("--json", action="store_true", help="JSON output")
    models_info = models_sub.add_parser("info", help="show detail for one model")
    models_info.add_argument("name", type=str, help="model name")
    models_info.add_argument("--json", action="store_true", help="JSON output")
    bench = sub.add_parser("bench", help="run evaluation bench over fixtures")
    bench.add_argument(
        "--fixtures",
        type=str,
        required=True,
        help="fixture directory containing bench_fixtures.json",
    )
    bench.add_argument("--models", type=str, nargs="+", required=True, help="model names to bench")
    bench.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda:N")
    bench.add_argument("--json", action="store_true", help="JSON output")
    bench.add_argument("-o", "--out", type=str, required=True, help="report JSON file")
    enhance.add_argument(
        "input", type=str, nargs="?", default=None, help="input audio file (single-file mode)"
    )
    enhance.add_argument(
        "--input-dir", type=str, default=None, help="directory of input audio files (batch mode)"
    )
    enhance.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="JSON array of input paths, relative to the manifest's directory",
    )
    enhance.add_argument(
        "-o", "--out", type=str, default=None, help="output file, or output directory in batch mode"
    )
    enhance.add_argument("-m", "--model", type=str, default="DeepFilterNet3")
    enhance.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda:N")
    enhance.add_argument("--chunk", type=str, default="auto", help="auto|SECONDS (5..600)")
    enhance.add_argument("--json", action="store_true", help="JSON-lines protocol")
    enhance.add_argument("--atten-lim", type=int, default=None)
    enhance.add_argument("--pf", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point returning a stable process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return int(error.code or EXIT_USAGE) if error.code else EXIT_USAGE
    if args.command is None:
        parser.print_usage(sys.stderr)
        return EXIT_USAGE
    if args.command == "enhance":
        return _cmd_enhance(args)
    if args.command == "models":
        return _cmd_models(args)
    if args.command == "bench":
        return _cmd_bench(args)
    return EXIT_USAGE


def run() -> None:
    """Console-script entry point."""
    sys.exit(main())


if __name__ == "__main__":
    run()
