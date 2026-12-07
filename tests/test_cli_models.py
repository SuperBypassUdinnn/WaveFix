"""CLI tests for `df.cli models` (Task 13).

Model-dependent tests carry the skip-if-weights-absent guard and never download.
These tests run the CLI through `df.cli.main(argv)`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from df.cli import main


def _weights_available() -> bool:
    return any(
        Path(path).expanduser().is_dir()
        for path in (
            "~/.cache/WaveFix/DeepFilterNet3",
            "~/.cache/DeepFilterNet/DeepFilterNet3",
        )
    )


requires_weights = pytest.mark.skipif(
    not _weights_available(),
    reason=(
        "DeepFilterNet3 weights not cached in "
        "~/.cache/WaveFix/DeepFilterNet3 or ~/.cache/DeepFilterNet/DeepFilterNet3"
    ),
)


def test_models_list_json(capsys) -> None:
    rc = main(["models", "list", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    models = json.loads(captured.out)
    assert isinstance(models, list)
    assert any(m["name"] == "DeepFilterNet3" and m["task"] == "enhance" for m in models)


@requires_weights
def test_models_info_resolves_weights(capsys) -> None:
    rc = main(["models", "info", "DeepFilterNet3", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    info = json.loads(captured.out)
    assert info["name"] == "DeepFilterNet3"
    assert Path(info["weights"]).is_dir()


def test_models_info_unknown_exit_3(capsys) -> None:
    rc = main(["models", "info", "nope"])
    assert rc == 3
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert "ERR_MODEL" in text
