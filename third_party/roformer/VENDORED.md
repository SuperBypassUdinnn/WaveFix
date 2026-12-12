# Vendored UVR roformer_native model definitions

## Purpose

Byte-unmodified copies of the Ultimate Vocal Remover (UVR) `lib_v5/roformer_native/`
model-definition modules, used by the research-track `melband-denoise` subprocess
adapter (`research/scripts/roformer_runner.py`) to build the mel-band RoFormer
and load its checkpoint. Vendored so the WaveFix main venv stays dependency-free
and the roformer inference runs in an isolated per-family venv.

## Data & Logic Flow

- `third_party/roformer/__init__.py` re-exports `BSRoformer`, `BSConformer`,
  `MelBandRoformer`, `MelBandConformer`.
- `research/scripts/roformer_runner.py` imports `MelBandRoformer` from this
  package, constructs it from the UVR config YAML (`model_mel_band_roformer_denoise.yaml`),
  loads the checkpoint state dict, and runs sliding-window overlap-add inference.

## Key Components

Vendored modules (exact copies, unmodified):
- `__init__.py`, `attend.py`, `mel_band_roformer.py`, `bs_roformer.py`,
  `bs_conformer.py`, `mel_band_conformer.py`

## Origin

- Repository: https://github.com/Anjok07/ultimatevocalremovergui
- Commit: `6f40ebca8b52457065bfa003e82f194d7bc8507b` (2026-10-05)
- Source path: `lib_v5/roformer_native/`
- Files vendored: `__init__.py`, `attend.py`, `mel_band_roformer.py`,
  `bs_roformer.py`, `bs_conformer.py`, `mel_band_conformer.py`

## License

MIT. See the UVR repository `LICENSE` and the WaveFix `LICENSE-MIT`/`LICENSE-APACHE`.
The roformer code itself is distributed under the MIT license by upstream; the
`research/LICENSES.md` ledger records the confirmed license text for the
`melband-denoise` model asset.

## Integrity

These files must remain byte-identical to upstream. The import test in
`tests/test_roformer_import.py` verifies the package loads from
`third_party/roformer/` and that `MelBandRoformer` can be constructed from the
UVR config. Do not reformat or edit vendored files.
