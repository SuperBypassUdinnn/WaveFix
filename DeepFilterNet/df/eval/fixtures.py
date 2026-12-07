# Purpose: Fixture manifest loader for the Task 15 bench harness.
# Data & Logic Flow: load_fixtures(manifest_path) reads a ``bench_fixtures.json``
#   array of ``{"name", "noisy", "clean"}`` entries whose ``noisy``/``clean``
#   paths are relative to the manifest's directory, resolves them against the
#   manifest dir, and returns ``Fixture`` dataclasses carrying absolute paths.
#   run_bench (df.cli) consumes ``list[Fixture]`` to drive in-process
#   enhancement and SI-SDR/RTF measurement per (model, fixture).
# Key Components: Fixture (frozen dataclass: name, noisy, clean); load_fixtures.
#
# Serialization note: ``si_sdr`` can return float("inf") for identical or purely
# scaled signals. JSON has no Infinity literal and strict parsers reject it, so
# the bench report serializes infinite si_sdr as the string "inf" and finite
# values rounded to 4 decimals (see df.cli.run_bench).

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Fixture:
    """One bench fixture: a name plus noisy/clean audio paths."""

    name: str
    noisy: Path
    clean: Path


def load_fixtures(manifest_path: Path) -> list[Fixture]:
    """Load a ``bench_fixtures.json`` manifest and resolve paths relative to it.

    ``manifest_path`` points at a JSON array of
    ``{"name": str, "noisy": str, "clean": str}`` entries. ``noisy`` and
    ``clean`` are resolved against the manifest's parent directory and stored
    as absolute ``Path`` objects on the returned ``Fixture`` instances.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"fixture manifest not found: {manifest_path}")
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"cannot parse fixture manifest {manifest_path}: {error}") from error
    if not isinstance(entries, list):
        raise ValueError(f"fixture manifest must be a JSON array: {manifest_path}")

    base = manifest_path.parent
    fixtures: list[Fixture] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest entry {index} must be an object: {manifest_path}")
        name = entry.get("name")
        noisy = entry.get("noisy")
        clean = entry.get("clean")
        if not name or not noisy or not clean:
            raise ValueError(f"manifest entry {index} needs name/noisy/clean: {manifest_path}")
        fixtures.append(
            Fixture(
                name=str(name),
                noisy=(base / str(noisy)).resolve(),
                clean=(base / str(clean)).resolve(),
            )
        )
    return fixtures
