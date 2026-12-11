# Purpose: Model registry — pluggable model discovery and resolution for the
#   WaveFix core pipeline. Discovers models from the bundled models/registry.json
#   manifest and from JSON manifests dropped into the WaveFix user cache dir,
#   resolves models by exact name or by existing path, and ensures weights are
#   present via the WaveFix cache, a one-time copy from the legacy DeepFilterNet
#   cache, or a maybe_download_model download as last resort.
# Data & Logic Flow: load_registry() merges the bundled manifest with user-cache
#   manifests (user entries override bundled ones by name); resolve_model()
#   performs an exact name match against the registry, or treats the input as a
#   path that must exist and returns a spec whose weights point at it;
#   ensure_weights() returns a weights directory, prefering the WaveFix cache,
#   then shutil.copytree from legacy_cache_dir()/<name>, then downloading.
# Key Components: ModelSpec (frozen dataclass), RegistryError, load_registry,
#   resolve_model, ensure_weights.

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from df.enhance import maybe_download_model
from df.utils import get_cache_dir, legacy_cache_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_REGISTRY = REPO_ROOT / "models" / "registry.json"


class RegistryError(Exception):
    """Raised when a model cannot be resolved; the message lists available names."""


@dataclass(frozen=True)
class ModelSpec:
    """Describes a registered model and where its weights live."""

    name: str
    task: str
    adapter: str
    weights: str | None  # None = bundled default
    license: str
    version: str
    isolation: str
    runner: str | None = None
    venv_python: str | None = None
    criterion_class: str = ""
    evidence: str = ""
    # VoiceFixer restoration mode; empty means "do not pass --mode" so runners
    # that have no such flag (gtcrn, demucs, roformer) are unaffected.
    mode: str = ""


def _spec_from_dict(data: dict) -> ModelSpec:
    return ModelSpec(
        name=data["name"],
        task=data["task"],
        adapter=data["adapter"],
        weights=data.get("weights"),
        license=data["license"],
        version=data["version"],
        isolation=data["isolation"],
        runner=data.get("runner"),
        venv_python=data.get("venv_python"),
        criterion_class=data.get("criterion_class", ""),
        evidence=data.get("evidence", ""),
        mode=str(data["mode"]) if data.get("mode") is not None else "",
    )


def load_registry() -> list[ModelSpec]:
    """Load the bundled models/registry.json plus user-cache JSON manifests.

    Bundled entries load first; manifests in the WaveFix user cache dir override
    bundled entries by name and append new ones. Returns a list of ModelSpec.
    """
    by_name: dict[str, ModelSpec] = {}
    order: list[str] = []

    def add(data: dict) -> None:
        spec = _spec_from_dict(data)
        if spec.name not in by_name:
            order.append(spec.name)
        by_name[spec.name] = spec  # user-cache manifests override bundled

    if BUNDLED_REGISTRY.is_file():
        data = json.loads(BUNDLED_REGISTRY.read_text())
        entries = data if isinstance(data, list) else [data]
        for entry in entries:
            add(entry)

    cache_dir = get_cache_dir()
    if cache_dir and os.path.isdir(cache_dir):
        for manifest in sorted(Path(cache_dir).glob("*.json")):
            try:
                data = json.loads(manifest.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            entries = data if isinstance(data, list) else [data]
            for entry in entries:
                add(entry)

    return [by_name[name] for name in order]


def resolve_model(name_or_path: str) -> ModelSpec:
    """Resolve a model by exact name or by an existing path.

    Exact name matches return the registry spec (weights None for bundled
    defaults). An existing path returns a spec whose weights point at it.
    Anything else raises RegistryError listing available names.
    """
    specs = load_registry()
    names = ", ".join(repr(spec.name) for spec in specs) or "<none>"

    for spec in specs:
        if spec.name == name_or_path:
            return spec

    path = Path(name_or_path)
    if path.exists():
        return ModelSpec(
            name=path.name,
            task="enhance",
            adapter="dfn3",
            weights=str(path),
            license="",
            version="",
            isolation="in_process",
            runner=None,
            venv_python=None,
        )

    raise RegistryError(f"Unknown model {name_or_path!r}. Available models: {names}")


def ensure_weights(spec: ModelSpec) -> str:
    """Return a directory holding spec's weights.

    Order: WaveFix cache (<cache>/<name>) if it already holds weights
    (config.ini or checkpoints/), else a one-time shutil.copytree from the
    legacy DeepFilterNet cache (<legacy>/<name>), else maybe_download_model.
    """
    if spec.weights and os.path.exists(spec.weights):
        # weights may be a single checkpoint file (e.g. a roformer ckpt) or a
        # model directory; either is acceptable as the resolved weights location.
        return spec.weights

    weights_dir = os.path.join(get_cache_dir(), spec.name)
    if os.path.isfile(os.path.join(weights_dir, "config.ini")) or os.path.isdir(
        os.path.join(weights_dir, "checkpoints")
    ):
        return weights_dir

    legacy = legacy_cache_dir()
    if legacy is not None:
        legacy_model = os.path.join(legacy, spec.name)
        if os.path.isdir(legacy_model):
            shutil.copytree(legacy_model, weights_dir)
            return weights_dir

    return maybe_download_model(spec.name)
