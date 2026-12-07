"""WaveFix cache dir resolution: primary WaveFix cache with legacy fallback probe."""

import df.utils as u


def test_get_cache_dir_prefers_wavefix(monkeypatch, tmp_path):
    monkeypatch.setattr("appdirs.user_cache_dir", lambda name: str(tmp_path / name))
    assert u.get_cache_dir().endswith("WaveFix")


def test_legacy_cache_dir_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("appdirs.user_cache_dir", lambda name: str(tmp_path / name))
    assert u.legacy_cache_dir() is None


def test_legacy_cache_dir_found_when_present(monkeypatch, tmp_path):
    monkeypatch.setattr("appdirs.user_cache_dir", lambda name: str(tmp_path / name))
    (tmp_path / "DeepFilterNet").mkdir()
    assert u.legacy_cache_dir() == str(tmp_path / "DeepFilterNet")
