# Purpose: Fixture manifest loader for the Task 15 bench harness.
# Data & Logic Flow: load_fixtures(manifest_path) reads a ``bench_fixtures.json``
#   array of ``{"name", "noisy", "clean"}`` (enhance) or
#   ``{"name", "noisy", "stems": {...}}`` (separation) entries whose audio
#   paths are relative to the manifest's directory (absolute paths are honored
#   as-is), resolves them against the manifest dir, and returns ``Fixture``
#   dataclasses carrying absolute paths. run_bench (df.cli) consumes
#   ``list[Fixture]`` to drive in-process enhancement/separation and
#   SI-SDR/RTF measurement per (model, fixture).
# Key Components: Fixture (frozen dataclass: name, noisy, clean, stems);
#   load_fixtures.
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
    """One bench fixture: a name, noisy input, and an optional clean reference.

    For separation fixtures ``clean`` is ``None`` and ``stems`` maps each
    reference stem name to its absolute audio path (e.g. ``{"vocals": ...,
    "instrumental": ...}``). Enhance fixtures carry ``clean`` and have
    ``stems == None``.
    """

    name: str
    noisy: Path
    clean: Path | None = None
    stems: dict[str, Path] | None = None


def _resolve_entry_path(base: Path, value: str) -> Path:
    """Resolve one manifest audio path: relative paths against ``base``,
    absolute paths unchanged."""
    return (
        Path(value).expanduser().resolve()
        if Path(value).is_absolute()
        else (base / value).resolve()
    )


def load_fixtures(manifest_path: Path) -> list[Fixture]:
    """Load a ``bench_fixtures.json`` manifest and resolve paths relative to it.

    ``manifest_path`` points at a JSON array of entries. Enhance entries are
    ``{"name": str, "noisy": str, "clean": str}``. Separation entries are
    ``{"name": str, "noisy": str, "stems": {str: str}}`` (clean reference
    stems keyed by stem name). ``noisy`` (and ``clean``) are resolved against
    the manifest's parent directory unless absolute; absolute paths are used
    as-is. Returns ``Fixture`` dataclasses carrying absolute paths.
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
        stems_raw = entry.get("stems")
        if not name or not noisy:
            raise ValueError(f"manifest entry {index} needs name/noisy: {manifest_path}")
        stems: dict[str, Path] | None = None
        if isinstance(stems_raw, dict):
            stems = {str(k): _resolve_entry_path(base, str(v)) for k, v in stems_raw.items()}
        clean_path = _resolve_entry_path(base, str(clean)) if clean is not None else None
        fixtures.append(
            Fixture(
                name=str(name),
                noisy=_resolve_entry_path(base, str(noisy)),
                clean=clean_path,
                stems=stems,
            )
        )
    return fixtures
