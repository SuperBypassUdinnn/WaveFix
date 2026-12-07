# WaveFix Hard Fork & Product Transformation - Design Spec

- **Date**: 2026-12-06
- **Status**: Approved (design interview complete; awaiting implementation plan)
- **Origin**: User-directed brainstorming after project-scaffold governance adoption (F-001)
- **Supersedes**: the Flet GUI direction in `2026-09-28-deepfilternet-gui-design.md` (that GUI is replaced, not evolved)

## 1. Summary

This repository becomes **WaveFix**, a hard fork of Rikorose/DeepFilterNet that
grows into a speech-and-audio restoration product: denoise, restoration/fix
(dereverb and repair), and separation, delivered through an agent-facing CLI
(`wavefix`) and a modern desktop GUI (**WaveFix Studio**, Electron + React).
The core is generalized behind a `ModelAdapter` interface and a model registry
so strong third-party models that are architecturally incompatible with
DeepFilterNet (waveform-domain, diffusion, different sample rates, separation
networks) become first-class citizens.

The three work streams are decomposed and sequenced:

1. **Sub-project A (foundation)**: product identity surface, `ModelAdapter` +
   registry, the `wavefix` CLI with native inference features, and the
   evaluation harness v1.
2. **Sub-project B**: WaveFix Studio consumes the CLI contract via subprocess.
3. **Track C (parallel research)**: benchmark single models, then cascade
   experiments (rough denoise -> residual removal -> restoration), then adopt
   winners into the registry.

## 2. Background and Rationale

- The existing pipeline (libDF Rust core + `df` PyTorch stack + pyDF bindings)
  is solid and verified: DeepFilterNet3 enhances a 10.6 s file in ~1.5 s
  (RT factor ~0.14) on `cuda:0`, with +13.97 dB SI-SDR improvement on
  `assets/noisy_snr0.wav`.
- The Flet GUI accumulated structural problems and will be deleted and rebuilt
  from scratch; a hard requirement is agent-drivable accessibility and native
  (non-screenshot) visual/state analysis.
- media-studio's `ms audio clean` integration is currently broken on three
  points (detection, venv path, invocation) and silently falls back to FFmpeg;
  a stable machine-readable CLI fixes that class of integration permanently.
- The user wants the product to exceed DeepFilterNet's scope: restoration and
  enhancement for speech/podcast content, plus separation; and to adopt strong
  models even when they do not fit the DFN architecture.

Key assets already available locally:

- 5 Roformer checkpoints inside the local UVR clone
  (`~/.clone/Github/<user>/ultimatevocalremovergui/`) spanning separation,
  dereverb, and speech denoise: `melband_roformer_inst_v2` (1.5 GB),
  `BandSplit-Roformer_SW` (667 MB), `bs_roformer_ep_317_sdr_12.9755` (610 MB),
  `dereverb_bs_roformer` (195 MB), and
  `denoise_mel_band_roformer_aufr33_sdr_27.9959` (871 MB, speech denoise), plus
  MIT inference code in `lib_v5/bs_roformer` and `lib_v5/roformer_native`.
- DeepFilterNet3 pretrained weights in `models/` and the appdirs cache.

## 3. Product Identity

| Aspect | Decision |
| :--- | :--- |
| Product name | **WaveFix** (chosen over Sonavera; communicates restore/fix + enhance, not only denoise) |
| CLI | `wavefix` (entry point in the `df` package during Phase 0-1; internal module renames happen later) |
| GUI app | **WaveFix Studio** (Electron + React/TypeScript) |
| Python package / PyPI | `wavefix` (registered at first release; install via pip/pipx) |
| Version | Restarts at **0.1.0**; upstream lineage stays visible via git history and license attribution |
| Model cache | `~/.cache/WaveFix/models/`; read-fallback to `~/.cache/DeepFilterNet/` (copy-on-first-run) so no model re-download |
| Licensing posture | Upstream MIT/LICENSE-APACHE/LICENSE-MIT files are preserved as legal attribution; product identity (README, badges, docs, UI) becomes WaveFix. Model weights are evaluated case-by-case before entering the registry. |
| GitHub repository | Renamed to the WaveFix identity (manual user action; checklist item) |
| Python floor | 3.11+ |
| GUI distribution | Linux first: build dir + AppImage + deb via electron-builder; Windows/macOS later |

Naming rule during the transition: user-facing names are WaveFix immediately;
internal package/crate names (`df`, `libDF`, `pyDF`) are renamed opportunistically
as each is touched by implementation work. Documentation never hardcodes the old
product name in user-facing surfaces.

## 4. Phasing and Decomposition

| Phase | Scope | Depends on |
| :--- | :--- | :--- |
| **A0 - Identity surface** | README/SETUP rewrite, VERSION 0.1.0, CHANGELOG.md, cache dir + fallback, CI workflow names/badges, CLI entry name, docs updates | - |
| **A1 - Adapter + registry** | `ModelAdapter` protocol, DFN3 adapter wrapping the existing pipeline, registry manifest and resolution, regression tests proving byte-identical output vs the current pipeline | A0 |
| **A2 - CLI `wavefix`** | Commands, JSON-lines protocol, device auto/fallback, ffmpeg I/O, batch + sidecar metrics, file-level chunking, `models` subcommands | A1 |
| **A3 - Harness v1** | Fixture sets, metric runners (SI-SDR/PESQ/STOI/DNSMOS/RTF), `wavefix bench`, baseline report for DFN3 | A2 |
| **B - WaveFix Studio** | Electron app consuming the CLI subprocess contract | A2 (A3 optional for metrics viewer) |
| **C1 - Single-model research** | R1 benchmark of enhance + separation candidates | A3 |
| **C2 - Cascade research** | R2 multi-stage experiments (rough denoise -> residual -> restoration/dereverb) | C1 |
| **C3 - Adoption & separation adapters** | Winners enter the registry; separation/dereverb adapters (Roformer via vendored `lib_v5` code, Demucs baseline) ship through the same contract | C1 (C2 optional) |

Each sub-project gets its own implementation plan and feature log under
`docs/backlog/features/`, tracked from `.planning/README.md` (Plan 02 umbrella).

## 5. Core Architecture

### 5.1 ModelAdapter (the single model contract)

New package module `df/adapters/`. Every model - DeepFilterNet3 today, third-party
models later - is consumed exclusively through this interface by the CLI, the GUI,
the registry, and the benchmark harness:

- **Metadata properties**: `name`, `task` (`enhance` | `restore` | `separate`),
  `sample_rate`, `chunk_requirements`, `device_support` (`cpu`, `cuda`),
  `isolation` (`in_process` | `subprocess`), `license`, `version`.
- **Processing contract**: `load(device)` plus **streaming chunk processing**
  (chunk in, chunk out). File-level chunking, progress reporting, and
  cancellation in the CLI therefore apply uniformly to every model. Multi-output
  models (separation) return a stem-name-to-array mapping.
- **First adapter**: DeepFilterNet3 wraps the existing `df.enhance` pipeline.
  A regression test asserts its output is identical to the current
  `df/enhance.py` result on the `assets/noisy_snr0.wav` fixture.

### 5.2 Registry

- Manifest listing models: name, task, weights path, config, license, version.
  Sources: bundled entries, `~/.cache/WaveFix/models/`, and explicit paths.
- Resolution via `wavefix -m name|path` (name wins exact match; path must point
  to an adapter-recognizable model directory/manifest).

### 5.3 Hybrid isolation

- In-process is the default; adapters whose dependencies conflict with the main
  environment (e.g. different torch majors) declare `isolation: subprocess` in
  their manifest and run in a per-model-family venv speaking the **same
  JSON-lines protocol** over stdio.
- Cascades (research track) are compositions of adapters, so stage chaining
  needs no new contract.

### 5.4 CLI `wavefix` (`df/cli.py`)

Commands: `enhance` (core), `models list` / `models info`, `bench` (harness);
`separate` and `restore` arrive with their adapters. Key flags:

- `--json`: machine protocol, **one JSON object per line**: `job_started`,
  `progress`, `chunk_done`, `warning` (non-fatal notices, e.g. device fallback,
  with `WARN_*` codes), `result_final` (metrics + sidecar path),
  `error` (with stable `ERR_*` codes). Without the flag: human-readable output.
- `--device auto|cpu|cuda:N`: `auto` is GPU-first with CPU fallback when CUDA
  init or an OOM fails; the effective device is reported in `result_final`.
- `--chunk auto|preset-seconds`: file-level planner (adapted from
  `gui/core/chunker.py` into `df`), auto-chunking above 120 s, cancellation at
  chunk boundaries. Model-inference-level chunking is deferred until profiling
  shows a real memory need.
- Multi-format I/O through ffmpeg at the boundary (48 kHz stays the internal
  rate); batch via folder or manifest; per-file sidecar `<file>.wavefix.json`
  (model, device, RTF, duration, sample rate).
- Stable exit codes: 0 success, 2 usage, 3 model error, 4 I/O error,
  5 cancelled, 1 reserved for unexpected fatal errors.

The JSON-lines contract is the integration surface for external agents and
integrators (e.g. media-studio) as well as WaveFix Studio.

## 6. Research Track (C)

### 6.1 Harness

- `wavefix bench` plus runner scripts; fixtures: bundled `assets/`, a curated
  20-50 clip noisy/clean set, and standard public test sets (managed download,
  per-set license curation).
- Metrics: SI-SDR, PESQ, STOI, DNSMOS, RTF per device. Output: comparison
  tables plus raw per-run JSON.

### 6.2 Rounds

1. **R1 single models** - enhance task: DeepFilterNet3 (baseline), FullSubNet,
   DCCRN, GTCRN, MossFormer2, the locally available MelBand Roformer-denoise
   (`denoise_mel_band_roformer_aufr33_sdr_27.9959`), and BS-Roformer-denoise
   (downloaded during R1; source and weights license verified then).
   Separation task: local MelBand/BandSplit Roformer checkpoints plus Demucs
   as baseline.
2. **R2 cascade** - rough denoise -> residual removal ->
   restoration/dereverb (the local `dereverb_bs_roformer` checkpoint fits
   here); cascades are benchmarked against the best single model.
3. **R3 adoption** - winners enter the registry under two criterion classes:
   `live` (quality gain + RTF <= 1.0 on GPU) and `offline` (maximum quality,
   no RTF constraint).

### 6.3 Licensing

Code vendored from UVR's `lib_v5` (MIT) carries attribution. Every weights file
is license-checked per case before registry entry; research-only or
non-commercial weights may be benchmarked but cannot become bundled defaults.

## 7. WaveFix Studio (B)

- **Stack**: Electron + React + TypeScript.
- **MVP features**: file import (dialog + drag-drop), enhance with progress and
  cancellation (subprocess `wavefix --json`), waveform + spectrogram before/after,
  A/B playback compare, batch queue, presets + model selector, job history with
  sidecar metrics viewer.
- **i18n**: Indonesian + English dictionaries with parity; system-locale default,
  switchable in settings.
- **Agent bridge**: remote debugging (CDP) enabled on a local port; every control
  carries ARIA roles/labels plus `data-testid`; E2E via **Playwright Electron**.
  Native (non-screenshot) agent analysis reads the DOM/state; Chromium also
  exposes AT-SPI for user-facing accessibility.
- **Packaging**: electron-builder targets `dir`, `AppImage`, `deb` (Linux first).
- The legacy Flet GUI (`gui/`, packaging specs, `dist/`) is deleted when track B
  starts; it remains in git history.

## 8. Testing and Verification

- **Core/CLI**: pytest unit tests plus JSON-lines contract tests; real E2E CLI
  runs on fixtures verifying events, sidecars, and exit codes; a regression test
  pins DFN3-adapter output equality with the pre-fork pipeline.
- **GUI**: Playwright Electron E2E driving real enhancement on a fixture.
- **Research**: harness smoke test on the bundled fixture; full benchmarks are
  manual/local (GPU, large downloads) with results committed as reports.
- **Governance**: existing gates stay in force (`verify_pipeline.py`, doc-drift,
  backlog parity, pre-commit two-axis code review, E2E co-evolution mandate).

## 9. Migration and Compatibility

- Model cache: WaveFix cache dir is primary; the old DeepFilterNet cache is read
  as a fallback (copy-on-first-run), so no re-download.
- Legacy Flet GUI: deleted at track B start (git history preserves it); its
  packaging specs (`deepfilter-gui.spec`, `DeepFilterNet-GUI.spec`) and `dist/`
  artifacts go with it.
- PyPI publishing: the upstream wheel-release workflow is adapted to publish
  `wavefix` when the package is registered.
- Internal renames (`df`, `libDF`, `pyDF`): deferred, opportunistic, never mixed
  into feature commits.
- The training stack is frozen (kept, not maintained as product surface).

## 10. Explicit Non-Goals

- Real-time microphone streaming in the GUI (the upstream LADSPA/PipeWire plugin
  stays available but is not product surface).
- Maintaining mergeability with upstream.
- A new training pipeline; training/fine-tuning was explicitly rejected for the
  research approach (eval-first).
- Windows/macOS GUI distribution in the first release.
- Bundling research-only/non-commercial weights as defaults.

## 11. Risks and Mitigations

| Risk | Mitigation |
| :--- | :--- |
| Adapter interface designed before enough real models validate it | DFN3 first, then a second real adapter (Demucs or a roformer) before track B binds the GUI to the contract; interface changes before that are cheap |
| Roformer weights licenses unclear | Case-by-case verification gate in R1/R3; research-only weights stay out of defaults |
| Electron bundle size / maintenance | Linux-first targets, standard electron-builder setup, no native modules beyond runtime needs |
| GPU variability across user machines | `auto` device mode with CPU fallback is itself a tested feature; sidecar metrics record the effective device |
| Scope sprawl across three streams | Hard phase gates in section 4; each phase lands behind the governance gates with its own feature log |

## 12. Decisions Record (from the design interview)

| # | Decision |
| :--- | :--- |
| 1 | Decomposition: CLI first, GUI second, research in parallel; this umbrella spec fixes the shared contracts, each sub-project gets its own implementation plan |
| 2 | GUI: Electron + React/TS (DOM/CDP agent-native analysis, AT-SPI retained) |
| 3 | GUI-core integration: subprocess CLI + JSON-lines |
| 4 | Research: eval harness first, including staged cascade experiments |
| 5 | Fork posture: hard fork, own product, diverge freely |
| 6 | Product name: WaveFix (verified free on PyPI/npm; trivial unrelated GitHub name collisions only) |
| 7 | Rebrand depth: surface first, internal names follow the code that gets touched |
| 8 | Compatibility layer: ModelAdapter + hybrid isolation (in-process default, subprocess for dependency conflicts) |
| 9 | Product scope: audio restoration suite, speech-first, plus separation via capability-level adoption (no wholesale UVR import) |
| 10 | Versioning: restart at 0.1.0 |
| 11 | GUI MVP scope: visualizations, batch queue, presets/model selector, history/metrics viewer |
| 12 | Agent bridge: CDP + semantic DOM + Playwright |
| 13 | GUI languages: bilingual Indonesian + English |
| 14 | Model licenses: case-by-case |
| 15 | Research phases: single-model first, cascade second |
| 16 | Adoption criteria: two classes - `live` (RTF <= 1 GPU) and `offline` (max quality) |
| 17 | Separation: capability via adapter (Demucs baseline, local Roformer checkpoints) |
| 18 | Eval fixtures: bundled assets + curated set + standard public test sets |
| 19 | GUI distribution: Linux first (dir/AppImage/deb) |
| 20 | CLI distribution: PyPI package `wavefix` |
| 21 | Python floor: 3.11+ |
| 22 | Architecture approach: staged single-contract (A) |
| 23 | BS-Roformer-denoise added to R1 enhance candidates (downloaded during research) |
| 24 | MelBand Roformer-denoise (`denoise_mel_band_roformer_aufr33_sdr_27.9959`, local download) added to R1 enhance candidates |

