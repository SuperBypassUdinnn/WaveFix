# DeepFilterNet Architecture & System Design

## 1. Overview

DeepFilterNet is a low-complexity speech enhancement (noise suppression) framework
for full-band audio (48 kHz) built on deep filtering. The repository is a
multi-language monorepo: a Rust DSP core (`libDF`) with Python bindings (`pyDF`,
`pyDF-data`), a PyTorch training/evaluation stack (`DeepFilterNet/df`), a
real-time LADSPA plugin (`ladspa`), pretrained models (`models/`), and the
WaveFix Studio desktop app (planned, see `.planning/README.md`).

- **Mode**: `monorepo`
- **Active Stacks**: `rust, python`
- **Database Architecture**: `none`
- **Infrastructure Architecture**: `none` (GitHub Actions CI only)

## 2. High-Level Component Topology

```text
[audio in] -> [load / resample to 48 kHz] -> [STFT (libDF)]
    -> [ERB + spectral features] -> [DeepFilterNet3 model] -> [deep filtering / mask]
    -> [ISTFT (libDF)] -> [resample back] -> [enhanced audio out]

Rust core:         libDF             STFT/ISTFT, ERB features, tract/ONNX runtime, wav I/O
Python bindings:   pyDF, pyDF-data   pyo3 wrappers (processing loop, dataset loading)
PyTorch stack:     DeepFilterNet/df  training, evaluation, enhance CLI, config/checkpoints
Real-time plugin:  ladspa            PipeWire filter-chain integration for live denoise
Demo:              demo (Rust CLI demo)
Pretrained models: models/           embedded ONNX exports for the Rust runtime
```

Boundary rules:

- `libDF` owns all DSP primitives. No other component reimplements STFT, ERB, or
  synthesis math; wrappers call into it.
- `DeepFilterNet/df` owns training, evaluation, and the Python enhance CLI. It
  consumes DSP through `pyDF` (`libdf`) and model parameters from the model's
  own `config.ini`.
- `demo/` is a consumer of the enhance pipeline. It imports `libdf`; it never
  re-implements DSP or model loading. The planned WaveFix Studio app consumes
  the pipeline through the `wavefix` CLI subprocess contract (spec section 5.4).
- `models/` is the single source of pretrained weights. The Python side resolves
  them through the appdirs cache (`~/.cache/WaveFix`, with read-fallback to the
  legacy `~/.cache/DeepFilterNet`); the Rust side embeds the ONNX export at
  build time (`libDF/src/tract.rs`).

## 3. Cross-Cutting Invariants

1. **Internal sample rate is 48 kHz.** Resampling happens only at input/output
   boundaries (`df/io.py::load_audio` / `save_audio`), never inside processing loops.
2. **Model config is the single source of model parameters.** FFT size, hop size,
   and ERB bands come from the loaded model's `config.ini`; call sites never
   hardcode them.
3. **CLI boundaries are machine-readable.** Exit codes plus stderr diagnostics;
   no interactive prompts inside library code.
4. **No hidden state in processing paths.** Audio flows through explicit
   tensors/arrays; global mutable state is forbidden in the enhance path.
5. **E2E co-evolution.** Behavioral changes to the enhance pipeline update the
   GUI E2E suites and fixture expectations in the same change (see `AGENTS.md`).
6. **Metric provider boundary.** Optional speech-quality metrics in
   ``df.eval.metrics`` (DNSMOS via onnxruntime, PESQ via pesq) are lazy-import
   wrappers that run in the isolated ``research/venvs/metrics`` venv
   (``research/setup_metrics.sh``). The main venv stays dependency-free:
   onnxruntime/pesq are never added to its requirements, and provider behavior
   is verified through a subprocess shim invoking the metrics venv's python.
7. **Research fixtures live in cache:** deterministic fixture generators under
   ``research/scripts/`` write audio to ``~/.cache/WaveFix/datasets/``
   (git-ignored cache) and commit only bench manifests under
   ``research/manifests/``.

## 4. Planned Boundaries (roadmap)

The active epic (dual-mode GUI/CLI, native inference features, model research)
is being specified in `.planning/`; the boundaries below are proposals until the
approved spec lands:

- **CLI inference service**: a stable agent-facing command surface with explicit
  device selection (GPU-first, CPU fallback), chunking controls, and structured
  output (per-chunk `progress`/`chunk_done` events; SIGINT sets a cancel flag
  checked at chunk boundaries, yielding exit 5 / `ERR_CANCELLED` without
  writing output or sidecar).
- **GUI**: rebuilt on a modern framework with agent-drivable accessibility
  (native accessibility tree, scriptable inspection; no screenshot-only
  verification), consuming the same core pipeline as the CLI.
- **Model registry**: pluggable model discovery and evaluation, with documented
  quality metrics above the bundled DeepFilterNet3 baseline.

## 5. Core Architecture — Model Layer

### 5.1 ModelAdapter protocol

The single model contract is implemented in `df/adapters/`: `ModelInfo` carries model metadata (name, task, sample_rate, isolation, device_support, license, version) and `ModelAdapter` defines the `load(device)` / `process_chunk(chunk)` / `close()` interface consumed uniformly by the CLI, GUI, registry, and benchmark harness. A concrete `DFN3Adapter` for DeepFilterNet3 is implemented in `df/adapters/dfn3.py`. `DFN3Adapter.load(device)` pins `self.device` and moves the model there; `process_chunk` computes strictly on that pinned device and never re-targets `get_device()`, so an explicit `load("cpu")` is honored even when config resolves CUDA. The adapter is weights-aware: `load()` calls `init_df(model_base_dir=<dir>)` from the spec's resolved weights directory (e.g. DeepFilterNet2, whose own config.ini/checkpoints drive ModelParams), and falls back to the bundled-default DeepFilterNet3 when `weights` is `None`.

### 5.2 Model registry (implemented)

The model registry lives in `df/adapters/registry.py` with the bundled manifest in `models/registry.json` (JSON; pyyaml is not a dependency of this repo). `ModelSpec` pins name, task, adapter, weights (None = bundled default), license, version, and isolation; adopted entries additionally carry `criterion_class` (`live` | `offline`) and `evidence` (report path + row); `RegistryError` reports unknown models by listing available names. `load_registry()` merges the bundled manifest with JSON manifests dropped into the WaveFix user cache dir (user entries override bundled ones by name); `resolve_model()` matches by exact name or by an existing path; `ensure_weights()` returns a weights directory, prefering the WaveFix cache, then a one-time `shutil.copytree` from the legacy DeepFilterNet cache (`legacy_cache_dir()`), then `df.enhance.maybe_download_model` as last resort. Registry lookups and weight resolution run offline by default; tests monkeypatch `appdirs.user_cache_dir` and never touch the real cache or the network. The `wavefix` console script (`df.cli:run`) exposes `models list` (one line per model: name, task, license, isolation) and `models info NAME` (weights path via `ensure_weights`, sample rate, device support); both honor `--json`, and unknown model names exit 3 with `ERR_MODEL`.

### 5.3 Subprocess runtime (implemented)

`df/adapters/subprocess.py` implements `SubprocessAdapter(ModelAdapter)`, which runs a model in an isolated subprocess via a dedicated runner (`<venv_python> <runner> --load --device <device>` — all subprocess entries share the single interpreter `research/venvs/shared/bin/python`, bootstrapped by `research/setup_shared.sh`), keeping the runner alive across chunks of one job; `process_chunk` exchanges one JSON request/response line per chunk with a base64 float32 little-endian payload, and `close` terminates the runner.

### 5.4 Device resolution

Device selection for the CLI inference path lives in `df/device.py`. `resolve_device(spec="auto")` picks CUDA when `torch.cuda.is_available()` and a 1-element tensor allocates on `cuda:0` without raising, otherwise CPU; `"cpu"` passes through; `"cuda"`/`"cuda:N"` are validated via `torch.device()` with a CUDA index range check, and invalid specs raise `ValueError`.

FFmpeg boundary helpers live in `df/io.py`: `ensure_wav_input(path, workdir)` returns `.wav` inputs (any case) as-is and ffmpeg-decodes anything else to `workdir/<stem>.wav`, while `encode_output(audio, sr, out_path)` writes `.wav` via `save_audio` and ffmpeg-encodes any other suffix from a temporary wav; both raise the module's `AudioError` with the ffmpeg stderr tail on nonzero exit.


## 6. Eval & Bench Harness

### 6.1 Metrics (harness note)

Metric computation consumed by the Task 15 bench harness lives in `df/eval/`: `si_sdr` is implemented dependency-free in `df/eval/metrics.py`, while `pesq_score`, `stoi_score` and `dnsmos_score` are thin optional wrappers that raise `MetricUnavailable` when pesq/pystoi/onnxruntime are missing. `available_metrics()` always includes `si_sdr` and adds optional metrics only when importable; `df/eval/` falls under the `DeepFilterNet/df/**` architecture contract codePaths. `df/eval/__init__.py` carries the standard architecture header (Purpose / Data & Logic Flow / Key Components) per the repo code file hygiene rule.

Bench harness (Task 15): `df/eval/fixtures.py` provides `Fixture` and `load_fixtures()` for the `bench_fixtures.json` manifest (array of `{name, noisy, clean}` enhance entries or `{name, noisy, stems}` separation entries relative to the manifest dir; absolute paths honored); `df.cli.run_bench()` drives in-process enhancement/separation per (model, fixture), dispatching on the model registry `task`: `enhance` models score si_sdr (ref=clean, est=enhanced, rounded to 4 decimals; infinite serialized as `"inf"`) plus optional DNSMOS via the isolated metrics venv and RTF; `separate` models return stem dicts and score per-stem si_sdr against reference stems when the fixture provides them (RTF + duration only otherwise). `wavefix bench` writes the report JSON `{"schema", "generated_at", "device_requested", "manifest", "manifest_sha256", "results": [...]}` plus a markdown table. `df/eval/` and `df/cli.py` fall under the `DeepFilterNet/df/**` architecture contract codePaths.

## 7. Model Research Track

Track C (model research) uses `research/` as its scratch workspace: `research/manifests/bundled.json` is a `bench_fixtures.json`-format fixture manifest for the bundled asset pair, consumed unchanged by `df.eval.fixtures.load_fixtures` (paths resolve relative to the manifest dir). `research/LICENSES.md` is the license ledger and `research/CANDIDATES.md` seeds the candidate model ledger (DFN3 baseline done; melband-denoise, bs-roformer-denoise, gtcrn, fullsubnet, dccrn, mossformer2, demucs, roformer-sep in various states). The melband-denoise candidate is wired into the model registry as a `subprocess`-isolated adapter backed by the vendored UVR roformer_native code in `third_party/roformer/` and the `research/scripts/roformer_runner.py` stdio runner. `research/**` and `third_party/**` fall under the `architecture` contract codePaths in `docs/contracts/doc-contracts.json`. Nothing in `research/` is part of the shipping pipeline. Candidate wave-2 acquisitions (bs-roformer-denoise, gtcrn) are downloaded into `~/.cache/WaveFix/models/` only after a `research/LICENSES.md` row records source, license, and verification date; weights are never committed. The gtcrn candidate is now wired as a `subprocess`-isolated enhance adapter in `models/registry.json`, backed by `research/scripts/gtcrn_runner.py` (torch CPU, 16 kHz), Research venv bootstrap scripts prefer `uv` over pip (torch-wheel downloads are pathologically slow via pip on this machine). Subprocess runners resolve CLI-level device specs (`auto`) inside their own venv, GPU-first with CPU fallback, since each research venv may carry a CPU-only torch.
Task C-6 adds the `separate` task type: `demucs` (htdemucs, `vocals`/`no_vocals`) and `roformer-sep` (local BandSplit/melband ckpts per `research/CANDIDATES.md`) are wired as `subprocess`-isolated adapters in `models/registry.json`, backed by `research/scripts/demucs_runner.py` and `research/scripts/roformer_runner.py`; nothing in `research/` is part of the shipping pipeline. Task C-8 adds `research/scripts/cascade_runner.py`, which chains registered enhance adapters in-process (stage N output into stage N+1 at the same sample rate, resampling only when stage rates differ) and writes R2 cascade reports shaped `{"schema","generated_at","host","device_requested","manifest","manifest_sha256","results":[{"chain","fixture","si_sdr_db","dnsmos_ovrl","rtf","duration_s","device_effective","stages"]}]`; `models/registry.json` gains the research-only `dereverb-bs-roformer` entry (subprocess adapter via `roformer_runner.py`, not bundled as a default).
- gtcrn adapter: the model definition is vendored byte-exact under `third_party/gtcrn/` (MIT, Xiaobin-Rong/gtcrn) and the runner output is asserted equivalent to the upstream inference path in `tests/test_gtcrn_adapter.py`.
- voicefixer adapter (`research/scripts/voicefixer_runner.py`): the model and vocoder run on the resolved device via `restore_inmem`'s cuda flag (offline whole-clip buffering, task `restore`). The registry `mode` field is opt-in: only entries that declare it receive `--mode`, so runners without that flag (gtcrn, demucs, roformer) are unaffected.
- R1.1-d (speech-denoise roformer search): closed negative — web/HF search found no DNS-trained MelBand/BS-Roformer speech-denoise checkpoint with a workable license ("Sucialus" has 0 GitHub results; all HF melband-roformer-denoise hits are aufr33 music reuploads); negative result recorded in research/CANDIDATES.md.
- R1.2-a (VoiceFixer restore): `voicefixer` (haoheliu/voicefixer, MIT code / CC-BY-4.0 weights on Zenodo 5600188) is wired as a `subprocess`-isolated `restore` adapter in `models/registry.json`, backed by `research/scripts/voicefixer_runner.py` (44.1 kHz offline whole-clip restoration; runner buffers chunks and restores the complete audio at close). VoiceFixer weights live at `~/.cache/voicefixer/` (fetched on first use), are never committed, and nothing in `research/` is part of the shipping pipeline.
- R1.2-b (position A/B): `research/scripts/cascade_runner.py` now re-pins the df train `DEVICE` config after a chain loads (a subprocess stage's `config.use_defaults()` clobbers an in-process stage's pin, which mixed `DFN -> voicefixer` chains otherwise run on mismatched devices) and runs the `voicefixer`, `DeepFilterNet2 -> voicefixer`, `DeepFilterNet3 -> voicefixer`, `DeepFilterNet2`, and `DeepFilterNet3` chains on `research/manifests/video3.json` (no clean, DNSMOS only) and `research/manifests/general-noise.json` (si_sdr + DNSMOS); evidence in `docs/reports/r12-position.json` with `docs/reports/r12-summary.md`.
- R1.3-a (VoiceFixer mode sweep): `restore_buffer` accepts a `mode` argument threaded from a `--mode` runner flag (default 0) and the registry `voicefixer` entry carries an optional `mode` field (default `"0"`); modes 0/1/2 were swept on `video3` and `general-noise` with DNSMOS, evidence in `docs/reports/r13-voicefixer-modes.json`.
- R1.3-b (mossformer2-se-48k): ClearVoice-Studio (Alibaba SG Lab) MossFormer2_SE_48K, native 48 kHz speech enhancement, Apache-2.0 code (modelscope/ClearerVoice-Studio) and Apache-2.0 weights (huggingface.co/alibabasglab/MossFormer2_SE_48K), wired as a subprocess-isolated enhance adapter via research/scripts/clearvoice_runner.py with registry entry mossformer2-se-48k (candidate, research-only, not part of the shipping pipeline; weights auto-fetch to ~/.cache/WaveFix/models/mossformer2-se-48k/ on first run, never committed).
- R1.3-c (ASR word-recovery spike): `research/scripts/asr_probe.py` transcribes audio with faster-whisper large-v3 (word_timestamps=True, per-word probability) and emits `{"words": [{"word", "start", "end", "probability"}], "text", "language"}` as stdout-only JSON, plus a `--compare` mode scoring hypothesis vs reference with a dependency-free Levenshtein word-level WER; `tests/test_asr_probe.py` covers the WER math, probe JSON structure, and CLI parsing offline (no model load). Evidence for Indonesian general-noise fixtures at snr0/snr5/snr10 (clean vs noisy vs DeepFilterNet2- vs mossformer2-denoised) in docs/reports/r13-asr-id.json and docs/reports/r13-asr-id.md; nothing in research/ is part of the shipping pipeline. faster-whisper is bootstrapped into research/venvs/shared by research/setup_shared.sh (uv, never raw pip); large-v3 weights (~3 GB) load from the HF cache on first use and are never committed.
- R1.3-d (TTS re-synthesis spike, round 2 pivot — XTTS-v2 rejected): XTTS-v2 (Coqui, CPML non-commercial) supports no Indonesian ('id') and crashes under TTS 0.28.0 / transformers 5.x on both devices; `research/scripts/tts_respeak.py` + `tests/test_tts_respeak.py` are retained as-is (offline interface tests only) and the row is marked REJECTED in research/LICENSES.md / research/CANDIDATES.md. Pivot: `research/scripts/chatterbox_respeak.py` exposes `respeak(text, speaker_wav, out_path, language="id")` backed by grandhigh/Chatterbox-TTS-Indonesian (Apache-2.0 fine-tune of the MIT-licensed ResembleAI/chatterbox base; zero-shot cloning from an audio prompt) and emits a single stdout-only JSON result `{"engine", "device", "text", "out_path", "duration_s"}`; `tests/test_chatterbox_respeak.py` covers the JSON schema and CLI parsing offline (no model load, no download). Weights (~532 MB) download to the HF cache on first use and are never committed; nothing in research/ is part of the shipping pipeline.
