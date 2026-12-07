# Changelog

All notable changes to WaveFix are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is semver.

## [0.1.0] - 2026-12-07

### Added

- WaveFix hard fork identity: product, CLI (`wavefix`), and GUI (WaveFix Studio) naming per the approved design spec.
- Repository governance: `AGENTS.md`, `CODING_STANDARDS.md`, agent rules and skills, planning structure, verification pipeline with pre-commit hooks, and a scoped CI quality gate.
- Design spec and implementation plan for the WaveFix transformation (`docs/superpowers/`).

### Changed

- Version lineage restarts at 0.1.0; upstream DeepFilterNet history and MIT attribution remain in place.

### Removed

- Legacy Flet GUI (`gui/`, packaging specs, CI workflow) pending the WaveFix Studio rebuild.
- Unused pretrained weight archives; the embedded ONNX exports (`DeepFilterNet3_onnx`, `DeepFilterNet3_ll_onnx`) are retained for the Rust runtime.
