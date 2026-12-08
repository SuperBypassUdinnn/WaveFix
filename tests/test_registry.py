"""Model registry tests: bundled manifest, resolution, cache fallback (offline).

All tests monkeypatch appdirs.user_cache_dir so they never touch the real
~/.cache or the network.
"""

import json
from pathlib import Path

import pytest

from df.adapters.registry import (
    ModelSpec,
    RegistryError,
    ensure_weights,
    load_registry,
    resolve_model,
)

EXPECTED_DFN3 = ModelSpec(
    name="DeepFilterNet3",
    task="enhance",
    adapter="dfn3",
    weights=None,
    license="MIT",
    version="0.5.7",
    isolation="in_process",
    criterion_class="live",
    evidence="docs/reports/r1-enhance.json (model=DeepFilterNet3, enhance rows)",
)

EXPECTED_DFN2 = ModelSpec(
    name="DeepFilterNet2",
    task="enhance",
    adapter="dfn3",
    weights=None,
    license="MIT",
    version="2.0.0",
    isolation="in_process",
    criterion_class="",
    evidence="research track C R1.1 DFN2 baseline comparison (weights downloaded via ensure_weights -> maybe_download_model)",
)


ADOPTED_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("melband-denoise", "offline", "docs/reports/r11-general-noise.json"),
    ("demucs", "offline", "docs/reports/r1-separation.json"),
    ("roformer-sep", "offline", "docs/reports/r1-separation.json"),
)


def _patch_cache(monkeypatch, tmp_path):
    monkeypatch.setattr("appdirs.user_cache_dir", lambda name: str(tmp_path / name))


def _manifest(path: Path, spec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))


def test_load_registry_returns_bundled_deepfilternet3(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    specs = load_registry()
    assert EXPECTED_DFN3 in specs


@pytest.mark.parametrize("name,expected_class,evidence_report", ADOPTED_ENTRIES)
def test_adopted_entry_resolves_with_criterion_class(
    tmp_path, monkeypatch, name, expected_class, evidence_report
):
    _patch_cache(monkeypatch, tmp_path)
    spec = resolve_model(name)
    assert spec.criterion_class == expected_class
    assert spec.evidence.startswith(evidence_report)


def test_every_registry_spec_carries_criterion_class_and_evidence(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    specs = load_registry()
    assert specs
    for spec in specs:
        assert isinstance(spec.criterion_class, str)
        assert isinstance(spec.evidence, str)


def test_user_cache_manifest_overrides_bundled(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    _manifest(
        tmp_path / "WaveFix" / "DeepFilterNet3.json",
        {
            "name": "DeepFilterNet3",
            "task": "enhance",
            "adapter": "dfn3",
            "weights": None,
            "license": "MIT",
            "version": "9.9.9",
            "isolation": "in_process",
        },
    )
    specs = load_registry()
    assert [s for s in specs if s.name == "DeepFilterNet3"] == [
        ModelSpec(
            name="DeepFilterNet3",
            task="enhance",
            adapter="dfn3",
            weights=None,
            license="MIT",
            version="9.9.9",
            isolation="in_process",
        )
    ]


def test_resolve_model_by_name(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    assert resolve_model("DeepFilterNet3") == EXPECTED_DFN3


def test_resolve_model_deepfilternet2_returns_spec(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    assert resolve_model("DeepFilterNet2") == EXPECTED_DFN2


def test_ensure_weights_deepfilternet2_downloads_by_name(tmp_path, monkeypatch):
    """A named non-DFN3 DFN-family model resolves via maybe_download_model(spec.name)."""
    _patch_cache(monkeypatch, tmp_path)
    spec = resolve_model("DeepFilterNet2")

    downloaded: list[str] = []

    def fake_download(name: str = "DeepFilterNet3") -> str:
        downloaded.append(name)
        target = tmp_path / "WaveFix" / name
        target.mkdir(parents=True)
        (target / "config.ini").write_text("[model]\n")
        return str(target)

    monkeypatch.setattr("df.adapters.registry.maybe_download_model", fake_download)

    weights = ensure_weights(spec)

    assert weights == str(tmp_path / "WaveFix" / "DeepFilterNet2")
    assert Path(weights).is_dir()
    assert downloaded == ["DeepFilterNet2"]


def test_resolve_model_unknown_raises_with_available_names(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    with pytest.raises(RegistryError) as exc:
        resolve_model("nope")
    assert "DeepFilterNet3" in str(exc.value)


def test_resolve_model_by_existing_path_sets_weights(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    spec = resolve_model(str(tmp_path))
    assert spec.weights == str(tmp_path)
    assert spec.name == tmp_path.name


def test_resolve_model_missing_path_raises(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    with pytest.raises(RegistryError):
        resolve_model(str(tmp_path / "does-not-exist"))


def test_ensure_weights_uses_wavefix_cache_when_populated(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    model_dir = tmp_path / "WaveFix" / "DeepFilterNet3"
    model_dir.mkdir(parents=True)
    (model_dir / "config.ini").write_text("[model]\n")

    downloader_called: list[str] = []

    def boom(name: str = "DeepFilterNet3") -> str:
        downloader_called.append(name)
        raise RuntimeError("must not download")

    monkeypatch.setattr("df.adapters.registry.maybe_download_model", boom)

    assert ensure_weights(EXPECTED_DFN3) == str(model_dir)
    assert downloader_called == []


def test_ensure_weights_copies_from_legacy_cache_copy_on_first_run(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)
    legacy_model = tmp_path / "DeepFilterNet" / "DeepFilterNet3"
    legacy_model.mkdir(parents=True)
    (legacy_model / "config.ini").write_text("[model]\n")
    (legacy_model / "checkpoints").mkdir()

    downloader_called: list[str] = []

    def boom(name: str = "DeepFilterNet3") -> str:
        downloader_called.append(name)
        raise RuntimeError("must not download")

    monkeypatch.setattr("df.adapters.registry.maybe_download_model", boom)

    weights = ensure_weights(EXPECTED_DFN3)

    assert weights == str(tmp_path / "WaveFix" / "DeepFilterNet3")
    assert Path(weights).is_dir()
    assert (Path(weights) / "config.ini").is_file()
    assert (Path(weights) / "checkpoints").is_dir()
    assert downloader_called == []


def test_ensure_weights_downloads_as_last_resort(tmp_path, monkeypatch):
    _patch_cache(monkeypatch, tmp_path)

    downloaded: list[str] = []

    def fake_download(name: str = "DeepFilterNet3") -> str:
        downloaded.append(name)
        target = tmp_path / "WaveFix" / name
        target.mkdir(parents=True)
        return str(target)

    monkeypatch.setattr("df.adapters.registry.maybe_download_model", fake_download)

    assert ensure_weights(EXPECTED_DFN3) == str(tmp_path / "WaveFix" / "DeepFilterNet3")
    assert downloaded == ["DeepFilterNet3"]
