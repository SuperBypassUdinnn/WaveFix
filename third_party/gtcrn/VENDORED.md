# Vendored GTCRN model definition

## Purpose

Byte-unmodified copy of `gtcrn.py` from the official Xiaobin-Rong/gtcrn repository, used by the research-track GTCRN subprocess runner (`research/scripts/gtcrn_runner.py`) to build the GTCRN model architecture and load its checkpoint. Vendored so the WaveFix main venv stays dependency-free and the GTCRN inference runs in an isolated per-family venv.

## Data & Logic Flow

- `third_party/gtcrn/__init__.py` re-exports `GTCRN`.
- `research/scripts/gtcrn_runner.py` imports `GTCRN` from `third_party.gtcrn`, loads the checkpoint (`model_trained_on_dns3.tar`), and executes stdio subprocess inference over 16 kHz audio chunks.

## Key Components

Vendored modules:
- `gtcrn.py` (exact copy, byte-unmodified)
- `__init__.py` (re-exports `GTCRN`)

## Origin

- Repository: https://github.com/Xiaobin-Rong/gtcrn
- Commit: `502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73` (2026-08-03)
- Source file: `gtcrn.py`

## License

MIT License (Copyright (c) 2024 Rong Xiaobin). See the upstream repository `LICENSE` and WaveFix `research/LICENSES.md`.

## Integrity

This file (`gtcrn.py`) must remain byte-identical to upstream. Do not reformat or edit vendored code.
