#!/usr/bin/env python3
# Purpose: cascade_runner — Task C-8 R2 cascade bench runner.
#   Chains registered model adapters in-process: stage N output feeds stage
#   N+1 at the same sample rate, inserting ``df.io.resample`` only when stage
#   sample rates differ. Reuses ``df.eval.fixtures`` (``load_fixtures``) and
#   the C-7 bench conventions (``_si_sdr_db`` si_sdr vs clean, optional DNSMOS
#   via the isolated metrics venv, RTF + duration) and emits the R2 report
#   shape ``{"results": [{"chain", "fixture", "si_sdr_db", "dnsmos_ovrl",
#   "rtf", "duration_s", "device_effective", "stages"]}`` wrapped in per-manifest
#   run entries (manifest + manifest_sha256) like the R1 reports.
# Data & Logic Flow: argv (chains, fixtures, device, out) -> resolve registry
#   specs -> build + load adapters (CUDA -> CPU fallback per stage) -> per
#   fixture: load noisy at the internal df sample rate, then per stage
#   resample-when-needed + enhance chunk loop -> score final output vs the
#   clean reference at the final stage's sample rate -> write report JSON.
# Key Components: run_cascade (chains adapters and scores one fixture set),
#   _enhance_chunks (per-stage chunk loop reusing the enhance job's chunk plan),
#   main (CLI: --chain, --fixtures, --device, --out).

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from df.adapters.registry import RegistryError, resolve_model  # noqa: E402
from df.cli import (  # noqa: E402
    _BenchArgs,
    _dnsmos_ovrl,
    _df_sr,
    _load_with_fallback,
    _metrics_venv_python,
    _si_sdr_db,
)
from df.config import config  # noqa: E402
from df.device import resolve_device  # noqa: E402
from df.eval.fixtures import load_fixtures  # noqa: E402
from df.io import AudioError, load_audio, resample  # noqa: E402

SCHEMA = "wavefix.r2.v1"


def _enhance_chunks(adapter, audio: np.ndarray, sr: int) -> tuple[torch.Tensor, float, float]:
    """Enhance ``audio`` ([C, T] at ``sr``) chunk-by-chunk like the enhance job.

    Returns (enhanced tensor, inference_seconds, duration_s). Reuses
    ``df.chunker.plan_chunks`` with the 60 s ``auto`` plan used by
    ``df.cli._bench_enhance_one``.
    """
    from df.chunker import plan_chunks

    chunks = plan_chunks(audio.shape[-1], sr, "auto", 60)
    pieces: list[np.ndarray] = []
    total = 0.0
    for start, end in chunks:
        t0 = time.time()
        chunk = np.ascontiguousarray(audio[:, start:end], dtype=np.float32)
        out_chunk = adapter.process_chunk(chunk)
        total += time.time() - t0
        pieces.append(np.asarray(out_chunk, dtype=np.float32))
    enhanced = torch.from_numpy(np.concatenate(pieces, axis=-1))
    duration_s = audio.shape[-1] / sr
    return enhanced, total, duration_s


def _load_chain(spec_names: list[str], device_str: str) -> list[dict]:
    """Resolve, build, and load one chain of adapters; return per-stage info."""
    stages: list[dict] = []
    for name in spec_names:
        spec = resolve_model(name)
        adapter, device_effective = _load_with_fallback(
            spec, _BenchArgs(), False, uuid.uuid4().hex[:12], str(device_str)
        )
        stage_sr = int(adapter.sample_rate) or int(adapter.info.sample_rate)
        stages.append(
            {
                "spec": spec,
                "adapter": adapter,
                "device_effective": device_effective,
                "sample_rate": stage_sr,
            }
        )
    # Re-pin the df train DEVICE after every stage load: a subprocess runner's
    # load() calls config.use_defaults(allow_reload=True), which clobbers the
    # DEVICE pin an in-process DFN stage set at its own load(). Features and
    # model must agree on the device at process_chunk time, so restore the pin
    # for every in-process stage once the whole chain is loaded.
    for stage in stages:
        if stage["spec"].isolation == "in_process":
            config.set("DEVICE", stage["device_effective"], str, "train")
    return stages


def _close_chain(stages: list[dict]) -> None:
    for stage in stages:
        stage["adapter"].close()


def _run_chain_on_fixture(stages: list[dict], fixture, metrics_venv, df_sr: int) -> dict:
    """Run one fixture through one adapter chain and score the result."""
    noisy, _ = load_audio(str(fixture.noisy), sr=df_sr)
    current = noisy
    current_sr = df_sr
    inference_total = 0.0
    try:
        for stage in stages:
            adapter = stage["adapter"]
            stage_sr = stage["sample_rate"]
            if stage_sr != current_sr:
                current = resample(current, current_sr, stage_sr)
                current_sr = stage_sr
            audio_np = np.ascontiguousarray(current.numpy(), dtype=np.float32)
            enhanced, stage_seconds, _ = _enhance_chunks(adapter, audio_np, stage_sr)
            current = enhanced
            inference_total += stage_seconds
        row: dict = {
            "si_sdr_db": None,
            "dnsmos_ovrl": None,
        }
        if fixture.clean is not None:
            clean, _ = load_audio(str(fixture.clean), sr=current_sr)
            row["si_sdr_db"] = _si_sdr_db(clean, current)
        dnsmos = _dnsmos_ovrl(current, current_sr, metrics_venv)
        if dnsmos is not None:
            row["dnsmos_ovrl"] = round(dnsmos, 4)
        duration_s = noisy.shape[-1] / df_sr
        row["rtf"] = round(inference_total / duration_s, 4) if duration_s else 0.0
        row["duration_s"] = round(duration_s, 4)
        seen_devices: list[str] = []
        for stage in stages:
            dev = stage["device_effective"]
            if dev not in seen_devices:
                seen_devices.append(dev)
        row["device_effective"] = ", ".join(seen_devices)
        row["stages"] = [
            {
                "model": stage["spec"].name,
                "device_effective": stage["device_effective"],
                "sample_rate": stage["sample_rate"],
            }
            for stage in stages
        ]
        return row
    finally:
        pass  # adapters stay loaded across fixtures; run_cascade closes the chain


def run_cascade(
    chains: list[list[str]], fixtures: str | Path, device: str, out: str | Path
) -> dict:
    """Benchmark every chain over every fixture manifest and write a report.

    ``chains`` is a list of model-name lists (one chain per entry). ``fixtures``
    is a manifest file or a directory containing ``bench_fixtures.json`` (as in
    ``df.cli.run_bench``). Each (chain, manifest) pair emits one run entry with
    result rows shaped ``{chain, fixture, si_sdr_db, dnsmos_ovrl, rtf,
    duration_s, device_effective, stages}``.
    """
    fixture_path = Path(fixtures)
    if fixture_path.is_dir():
        fixture_path = fixture_path / "bench_fixtures.json"
    fixtures_abs = fixture_path.resolve()
    manifest_sha = hashlib.sha256(fixtures_abs.read_bytes()).hexdigest()
    # The df config must be loaded before ModelParams/_df_sr() is used (the
    # subprocess runner's load() does the same; the in-process DFN3 adapter
    # does it via init_df). Load defaults here so the very first stage works
    # even before any adapter loads.
    config.use_defaults(allow_reload=True)
    device_resolved = resolve_device(device)
    df_sr = _df_sr()
    metrics_venv = _metrics_venv_python()
    fixtures = load_fixtures(fixtures_abs)

    results: list[dict] = []
    for chain in chains:
        chain_label = " -> ".join(chain)
        stages = _load_chain(chain, str(device_resolved))
        try:
            for fixture in fixtures:
                row = _run_chain_on_fixture(stages, fixture, metrics_venv, df_sr)
                results.append(
                    {
                        "chain": chain_label,
                        "fixture": fixture.name,
                        **row,
                    }
                )
        finally:
            _close_chain(stages)

    report = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "device_requested": device,
        "manifest": str(fixtures_abs),
        "manifest_sha256": manifest_sha,
        "results": results,
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cascade_runner", description="R2 cascade bench runner")
    parser.add_argument(
        "--chain",
        action="append",
        default=[],
        help="model chain as comma-separated model names (repeatable, e.g. --chain melband-denoise,dereverb-bs-roformer)",
    )
    parser.add_argument(
        "--fixtures",
        type=str,
        required=True,
        help="fixture manifest file or directory with bench_fixtures.json",
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="auto|cpu|cuda:N (default: auto)"
    )
    parser.add_argument("-o", "--out", type=str, required=True, help="report JSON file")
    args = parser.parse_args(argv)

    chains: list[list[str]] = []
    for entry in args.chain:
        names = [name.strip() for name in entry.split(",") if name.strip()]
        if names:
            chains.append(names)
    if not chains:
        print("error: at least one --chain is required", file=sys.stderr)
        return 2

    try:
        run_cascade(chains, args.fixtures, args.device, args.out)
    except (RegistryError, ValueError, AudioError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
