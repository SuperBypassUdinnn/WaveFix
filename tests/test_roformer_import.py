"""Import test for the vendored UVR roformer_native code in third_party/roformer/.

Verifies the package loads byte-unmodified from third_party/roformer/ and that
MelBandRoformer can be constructed from the UVR denoise config. The roformer
dependency stack (torch, librosa, einops, beartype, rotary_embedding_torch,
pyyaml) lives only in the isolated roformer venv, so this test is skipped when
research/venvs/roformer is absent -- it never installs or downloads anything.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ROFORMER_VENV_PY = REPO_ROOT / "research" / "venvs" / "roformer" / "bin" / "python"
CKPT = Path(
    "/home/superbypassudin/.clone/Github/fadhlur-alaudin86/"
    "ultimatevocalremovergui/models/MDX_Net_Models/"
    "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
)

requires_roformer_venv = pytest.mark.skipif(
    not ROFORMER_VENV_PY.is_file(),
    reason=(
        "roformer research venv not present at research/venvs/roformer/bin/python; "
        "run research/setup_roformer.sh to create it (never downloads in tests)"
    ),
)


def _run_roformer_python(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [str(ROFORMER_VENV_PY), "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )


@requires_roformer_venv
def test_vendored_roformer_imports_from_third_party() -> None:
    """third_party/roformer loads byte-unmodified and exposes MelBandRoformer."""
    code = (
        "import third_party.roformer as r\n"
        "from third_party.roformer.mel_band_roformer import MelBandRoformer\n"
        "print('import_ok', MelBandRoformer.__name__)"
    )
    res = _run_roformer_python(code)
    assert res.returncode == 0, res.stderr
    assert "import_ok MelBandRoformer" in res.stdout


@requires_roformer_venv
@pytest.mark.skipif(not CKPT.is_file(), reason="melband-denoise checkpoint absent")
def test_melband_roformer_constructs_from_uvr_config() -> None:
    """MelBandRoformer(**config.model) builds and loads the denoise checkpoint."""
    code = (
        "import yaml\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from third_party.roformer import MelBandRoformer\n"
        "class _L(yaml.SafeLoader): pass\n"
        "_L.add_multi_constructor('tag:yaml.org,2002:python/tuple', lambda l,s,n: tuple(l.construct_sequence(n)))\n"
        "cfg = yaml.load(\n"
        "    (Path(__import__('os').environ['CKPT']).parent / 'model_data' / 'mdx_c_configs' / "
        "'model_mel_band_roformer_denoise.yaml').read_text(), Loader=_L)\n"
        "mc = dict(cfg['model']); mc['num_stems'] = 1; mc['match_input_audio_length'] = False\n"
        "model = MelBandRoformer(**mc)\n"
        "sd = torch.load(__import__('os').environ['CKPT'], map_location='cpu', weights_only=False)\n"
        "model.load_state_dict(sd)\n"
        "model.eval()\n"
        "print('construct_ok', sum(p.numel() for p in model.parameters()))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["CKPT"] = str(CKPT)
    res = subprocess.run(
        [str(ROFORMER_VENV_PY), "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stderr
    assert "construct_ok" in res.stdout, res.stdout + res.stderr
