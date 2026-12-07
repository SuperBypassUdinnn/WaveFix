# WaveFix Sub-project A (Foundation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the WaveFix identity surface, the `ModelAdapter` + registry layer, the `wavefix` CLI (JSON-lines protocol, device auto/fallback, ffmpeg I/O, file-level chunking, batch + sidecar metrics, `models` subcommands), and the evaluation harness v1 with a committed DFN3 baseline report.

**Architecture:** An adapter-first contract layer inside the existing `df` package: every model is consumed through `ModelAdapter`; the CLI is the only product surface (GUI and research tracks bind to it later, per spec phases B and C).

**Tech Stack:** Python 3.11+ (`.venv`), PyTorch 2.13, numpy, soundfile/torchaudio I/O, ffmpeg for non-wav formats, pytest; JSON manifests (stdlib; pyyaml is not in the venv).

**Spec:** `docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md` (phases A0-A3; sections 3-5.4, 6.1, 8-9)

## Global Constraints

- Python floor 3.11+. Run all gates through the venv: `.venv/bin/python scripts/verify_pipeline.py --fast`.
- Internal processing sample rate is 48 kHz; resample only at I/O boundaries (`df/io.py`).
- User-facing name is WaveFix / `wavefix`; internal names `df`, `libDF`, `pyDF` stay unchanged in this plan.
- `VERSION` becomes `0.1.0`; new `CHANGELOG.md` (Keep a Changelog format).
- Registry/manifests are JSON (stdlib); no new runtime dependencies in this plan.
- CLI exit codes: 0 success, 1 reserved, 2 usage, 3 model error, 4 I/O error, 5 cancelled.
- JSON-lines events: `job_started`, `progress`, `chunk_done`, `warning`, `result_final`, `error` (with stable `ERR_*` codes: `ERR_USAGE`, `ERR_MODEL`, `ERR_IO`, `ERR_CANCELLED`, `ERR_DEVICE`).
- Model cache: `~/.cache/WaveFix/` primary; `~/.cache/DeepFilterNet/` read-fallback with copy-on-first-run.
- Documentation drift gate: any commit touching `DeepFilterNet/df/**` or `scripts/**` must stage a matching `docs/ARCHITECTURE.md` or `README.md` update in the same commit.
- Tests live in `tests/` (fork suite; the pipeline runs `pytest tests -q -m "not slow"` with `PYTHONPATH=DeepFilterNet`). Model-loading tests run against the real DFN3 weights already in the local cache.
- Commits: Conventional Commits, plain text, concise. Work happens on branch `feature/A-wavefix-foundation`.
- Full-mode `verify_pipeline.py` is not green (vulture upstream findings, F-001 section 4); the gate for every task is `--fast` plus the task's own tests.
- After the Cargo.lock refresh (commit `a9a0654`), the pipeline's cargo invocations
  switch to `--locked` (build and test) so any future lock drift fails loudly
  instead of being silently re-resolved.

## Review Focus

- Corrupt or non-wav input that ffmpeg cannot decode: CLI must fail with `ERR_IO`, exit 4, and write no output file. (Pinned in Task 10.)
- CUDA reported available but init or inference fails (broken driver, OOM): `--device auto` must fall back to CPU, complete the job, and report `device_effective=cpu` plus a `warning` event. (Pinned in Task 10.)
- Unknown `-m` model name: exit 3, `ERR_MODEL`, message lists available model names. (Pinned in Task 10.)
- Output path whose parent does not exist or is unwritable: exit 4, `ERR_IO`, message names the path, no partial files left. (Pinned in Task 10.)
- SIGINT mid-job: exit 5, `ERR_CANCELLED`, no partially written output or sidecar. (Pinned in Task 11.)

## File Structure

| File | Responsibility |
| :--- | :--- |
| `VERSION`, `CHANGELOG.md` | Product version restart and history |
| `README.md` | WaveFix identity, attribution, quickstart |
| `df/utils.py` (modify) | `get_cache_dir()` -> WaveFix cache; `legacy_cache_dir()` |
| `df/chunker.py` (new) | File-level chunk planner (ported from `gui/core/chunker.py`) |
| `df/adapters/__init__.py`, `base.py` | `ModelInfo`, `ModelAdapter` protocol |
| `df/adapters/dfn3.py` | DeepFilterNet3 adapter wrapping `df.enhance` |
| `df/adapters/registry.py`, `models/registry.json` | Model manifest, resolution, cache fallback |
| `df/device.py` | Device resolution (auto/cpu/cuda:N) |
| `df/io.py` (modify) | ffmpeg helpers: `ensure_wav_input()`, `encode_output()` |
| `df/cli.py` | `wavefix` CLI: `enhance`, `models list/info`, `bench` |
| `df/eval/metrics.py`, `df/eval/fixtures.py` | SI-SDR/RTF metrics; fixture manifest loader |
| `tests/test_*.py` (new, ~10 files) | One suite per component |
| `docs/reports/bench-dfn3-bundled.json` | Committed baseline report |
| `docs/backlog/features/F-002-wavefix-foundation.md` | Feature execution log |

---

### Task 0: Branch and feature log

**Files:**
- Create: `docs/backlog/features/F-002-wavefix-foundation.md`

**Interfaces:**
- Produces: branch `feature/A-wavefix-foundation`; F-002 log with parent plan link and unchecked checklist.

- [ ] **Step 1:** `git checkout -b feature/A-wavefix-foundation`
- [ ] **Step 2:** Create `F-002-wavefix-foundation.md`: parent plan `.planning/README.md` (Plan 02 umbrella), spec link, status `In Progress`, checklist mirroring Tasks 1-16.
- [ ] **Step 3:** Baseline gate: `.venv/bin/python scripts/verify_pipeline.py --fast` exits 0.
- [ ] **Step 4:** Commit: `git commit -m "docs(backlog): open F-002 wavefix foundation feature log"` (only the feature log file).

### Task 1: Version restart and changelog

**Files:**
- Modify: `VERSION`
- Create: `CHANGELOG.md`

**Interfaces:**
- Produces: `VERSION` = `0.1.0`; `CHANGELOG.md` with `## [0.1.0] - 2026-12-07` / `### Added` noting the WaveFix hard fork and governance layer.

- [ ] **Step 1:** Write `VERSION` = `0.1.0`. Create `CHANGELOG.md` with the 0.1.0 entry (hard fork, WaveFix identity, adapter/registry/CLI/harness planned per spec).
- [ ] **Step 2:** Verify: `cat VERSION` prints `0.1.0`.
- [ ] **Step 3:** Commit: `chore(identity): restart version at 0.1.0 and add changelog`.

### Task 2: README rebrand

**Files:**
- Modify: `README.md`

**Interfaces:**
- Produces: README leads with WaveFix identity; "Attribution" section credits Rikorose/DeepFilterNet (MIT) and UVR/MSST ecosystem; quickstart temporarily documents `PYTHONPATH=DeepFilterNet .venv/bin/python DeepFilterNet/df/enhance.py` and a "CLI lands in 0.1.0" note for `wavefix`.

- [ ] **Step 1:** Rewrite the README header/intro/usage sections; keep upstream installation and training sections intact below a "Legacy / upstream documentation" divider.
- [ ] **Step 2:** Verify: `grep -c "WaveFix" README.md` >= 5; upstream credit section present.
- [ ] **Step 3:** Commit: `docs(readme): rebrand to WaveFix`.

### Task 3: WaveFix cache dir with legacy fallback

**Files:**
- Modify: `df/utils.py` (`get_cache_dir`, lines 232-246), `docs/ARCHITECTURE.md` (cache line in section 2)
- Test: `tests/test_cache_dir.py`

**Interfaces:**
- Consumes: `appdirs.user_cache_dir` (already imported inside `get_cache_dir`).
- Produces: `get_cache_dir() -> str` returning the WaveFix cache; `legacy_cache_dir() -> str | None` returning `user_cache_dir("DeepFilterNet")` when it exists on disk, else `None`.

- [ ] **Step 1: Write the failing test**

```python
def test_get_cache_dir_prefers_wavefix(monkeypatch, tmp_path):
    import df.utils as u
    monkeypatch.setattr(u, "user_cache_dir", lambda name: str(tmp_path / name))
    assert u.get_cache_dir().endswith("WaveFix")
    assert u.legacy_cache_dir() is None  # old dir does not exist

def test_legacy_cache_dir_found(monkeypatch, tmp_path):
    import df.utils as u
    monkeypatch.setattr(u, "user_cache_dir", lambda name: str(tmp_path / name))
    (tmp_path / "DeepFilterNet").mkdir()
    assert u.legacy_cache_dir() == str(tmp_path / "DeepFilterNet")
```

Note: `get_cache_dir` imports `user_cache_dir` inside the function from `appdirs`; restructure it to import the module (`import appdirs`) so the monkeypatch target `df.utils.appdirs.user_cache_dir` works. Adjust the tests to patch `df.utils.appdirs.user_cache_dir` accordingly.

- [ ] **Step 2:** Run `pytest tests/test_cache_dir.py -q` -> FAIL (WaveFix not returned).
- [ ] **Step 3:** Implement per the Produces block; update `docs/ARCHITECTURE.md` cache wording (`~/.cache/WaveFix` primary, legacy read-fallback).
- [ ] **Step 4:** Run again -> PASS. Then `.venv/bin/python scripts/verify_pipeline.py --fast` -> exit 0.
- [ ] **Step 5:** Commit `df/utils.py`, `tests/test_cache_dir.py`, `docs/ARCHITECTURE.md`: `feat(cache): wavefix cache dir with legacy read-fallback`.

### Task 4: CI test dependencies

**Files:**
- Modify: `.github/workflows/ci.yml` (install step)

**Interfaces:**
- Produces: the `verify` job installs torch/torchaudio (CPU wheel index), `flet`, `soundfile`, `loguru`, `appdirs`, `maturin`, then builds the `pyDF` extension (`maturin develop --release -m pyDF/Cargo.toml`) so `pytest tests` can actually collect in CI.

- [ ] **Step 1:** Extend the "Install Python linters and test tools" step (or add a step before the pipeline run) with the installs and the `maturin develop` build; keep `ruff vulture pytest` first.
- [ ] **Step 2:** Verify locally: the same commands succeed in a scratch sense is out of scope; assert the workflow YAML parses by keeping the edit minimal and running `.venv/bin/python scripts/verify_pipeline.py --fast` (must stay exit 0). Full CI proof lands on push (record as NOT PERFORMED here with the blocker "CI runs remotely").
- [ ] **Step 3:** Commit: `ci: install runtime deps and build pyDF extension for the pytest gate`.

### Task 5: ModelAdapter protocol

**Files:**
- Create: `df/adapters/__init__.py`, `df/adapters/base.py`
- Test: `tests/test_adapters_base.py`

**Interfaces:**
- Produces (used by Tasks 6, 7, 10, 15):

```python
@dataclass(frozen=True)
class ModelInfo:
    name: str
    task: str                      # "enhance" | "restore" | "separate"
    sample_rate: int
    isolation: str                 # "in_process" | "subprocess"
    device_support: tuple[str, ...]  # subset of ("cpu", "cuda")
    license: str
    version: str

class ModelAdapter(ABC):
    info: ModelInfo
    @abstractmethod
    def load(self, device: str) -> None: ...
    @abstractmethod
    def process_chunk(self, chunk: np.ndarray) -> np.ndarray | dict[str, np.ndarray]: ...
    def close(self) -> None:  # default no-op
```

- [ ] **Step 1: Write the failing test** - a `FakeAdapter(ModelAdapter)` with `info = ModelInfo("fake", "enhance", 48000, "in_process", ("cpu",), "MIT", "0")`; assert `load("cpu")` stores the device, `process_chunk` echoes the array, `close()` is a no-op, and instantiating a subclass that skips `process_chunk` raises `TypeError`.
- [ ] **Step 2:** Run `pytest tests/test_adapters_base.py -q` -> FAIL (module missing).
- [ ] **Step 3:** Implement `base.py` per the Produces block.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit with a one-line `docs/ARCHITECTURE.md` touch (section 5.1 note "implemented in df/adapters"): `feat(adapters): model adapter protocol`.

### Task 6: DeepFilterNet3 adapter

**Files:**
- Create: `df/adapters/dfn3.py`
- Test: `tests/test_dfn3_adapter.py`

**Interfaces:**
- Consumes: `df.enhance.init_df(model_base_dir=None, post_filter=False, log_level="ERROR", log_file=None)` -> `(model, df_state, suffix, epoch)`; `df.enhance.enhance(model, df_state, torch.from_numpy(chunk), pad=True)`; Task 5 protocol.
- Produces: `DFN3Adapter` with `info = ModelInfo("DeepFilterNet3", "enhance", 48000, "in_process", ("cpu", "cuda"), "MIT", "0.5.7")`; `load(device: str)` calls `init_df` then moves the model to the torch device; `process_chunk(chunk: np.ndarray) -> np.ndarray` (float32 mono/stereo `[C, T]`) delegating to `enhance(..., pad=True)`; attribute `sample_rate` from `df_state.sr()`.

- [ ] **Step 1: Write the failing tests** (real weights; assets fixture):

```python
def test_single_chunk_matches_direct_enhance():
    audio, _ = load_audio("assets/noisy_snr0.wav", sr=48000)  # df.io
    adapter = DFN3Adapter(); adapter.load("cpu")
    out = adapter.process_chunk(audio.numpy())
    model, df_state, _, _ = init_df(log_level="ERROR", log_file=None)
    expected = enhance(model, df_state, audio, pad=True).cpu().numpy()
    np.testing.assert_array_equal(out, expected)
```

Plus: `test_chunked_processing_shapes` - split the fixture into 3 chunks via `df.chunker` (Task 7 dependency is later, so split with numpy slicing), process each, assert concat length equals input length and dtype float32; `test_info_fields` pins every `ModelInfo` value above.

- [ ] **Step 2:** Run `pytest tests/test_dfn3_adapter.py -q` -> FAIL (module missing).
- [ ] **Step 3:** Implement `dfn3.py` per the Produces block.
- [ ] **Step 4:** Run again -> PASS (uses local model cache; no download).
- [ ] **Step 5:** Commit: `feat(adapters): deepfilternet3 adapter with regression equality test`.

### Task 7: Chunker port + registry

**Files:**
- Create: `df/chunker.py` (port of `gui/core/chunker.py` verbatim logic), `df/adapters/registry.py`, `models/registry.json`
- Modify: `docs/ARCHITECTURE.md` (registry note)
- Test: `tests/test_chunker.py`, `tests/test_registry.py`

**Interfaces:**
- Consumes: `maybe_download_model(name)` from `df.enhance` (default DFN3 weights); `legacy_cache_dir()` from Task 3.
- Produces (used by Tasks 10-15):

```python
def validate_chunk_size(seconds: int) -> int          # 5..600, ValueError otherwise
def plan_chunks(n_samples: int, sr: int, mode: str, size_s: int = 60) -> list[tuple[int, int]]

@dataclass(frozen=True)
class ModelSpec:
    name: str; task: str; adapter: str; weights: str | None   # None = bundled default
    license: str; version: str; isolation: str

class RegistryError(Exception): ...                    # message lists available names

def load_registry() -> list[ModelSpec]                 # bundled models/registry.json + user cache manifests
def resolve_model(name_or_path: str) -> ModelSpec      # exact name match; path must exist; else RegistryError
def ensure_weights(spec: ModelSpec) -> str             # default DFN3: WaveFix cache, legacy fallback (copy), else download
```

`models/registry.json` initial content: one entry `{"name": "DeepFilterNet3", "task": "enhance", "adapter": "dfn3", "weights": null, "license": "MIT", "version": "0.5.7", "isolation": "in_process"}`.

- [ ] **Step 1: Write failing tests.** Chunker: port the assertions from `tests/gui/test_chunker.py` (auto threshold 120 s, preset bounds 5..600, invalid mode ValueError). Registry: `resolve_model("DeepFilterNet3")` returns the spec; `resolve_model("nope")` raises `RegistryError` with `"DeepFilterNet3"` in the message; `resolve_model("/abs/path")` with an existing tmp dir returns a spec with `weights` set; `ensure_weights` copies from a monkeypatched legacy cache into the WaveFix cache (copy-on-first-run) before falling back to download.
- [ ] **Step 2:** Run `pytest tests/test_chunker.py tests/test_registry.py -q` -> FAIL.
- [ ] **Step 3:** Implement per the Produces block; `ensure_weights` uses `shutil.copytree` for the legacy copy.
- [ ] **Step 4:** Run again -> PASS; `verify_pipeline.py --fast` exit 0.
- [ ] **Step 5:** Commit `df/chunker.py`, `df/adapters/registry.py`, `models/registry.json`, both tests, `docs/ARCHITECTURE.md`: `feat(registry): chunker port and model registry with cache fallback`.

### Task 8: Device resolution

**Files:**
- Create: `df/device.py`
- Test: `tests/test_device.py`

**Interfaces:**
- Produces (used by Task 10): `resolve_device(spec: str = "auto") -> torch.device`. `"auto"`: `cuda` when `torch.cuda.is_available()` and a 1-element tensor allocates on `cuda:0` without raising, else `cpu`. `"cpu"` -> `torch.device("cpu")`. `"cuda"` / `"cuda:N"` -> validated via `torch.device(spec)`; invalid index/type raises `ValueError` (CLI maps to `ERR_USAGE`, exit 2).

- [ ] **Step 1: Write the failing tests** (monkeypatch `torch.cuda.is_available` and `torch.Tensor.cuda` to force both branches): auto->cuda when available, auto->cpu when not, explicit `cpu`/`cuda` pass through, `resolve_device("cuda:9")` raises ValueError when fewer devices, `resolve_device("tpu")` raises ValueError.
- [ ] **Step 2:** Run `pytest tests/test_device.py -q` -> FAIL.
- [ ] **Step 3:** Implement per the Produces block.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit with README quickstart touch (device flag documented): `feat(device): auto gpu-first device resolution with cpu fallback`.

### Task 9: ffmpeg I/O helpers

**Files:**
- Modify: `df/io.py` (append two helpers)
- Test: `tests/test_io_ffmpeg.py`

**Interfaces:**
- Consumes: `ffmpeg` on PATH (present on this machine).
- Produces (used by Task 10):

```python
def ensure_wav_input(path: Path, workdir: Path) -> Path
    # .wav (any case) -> returned as-is; else ffmpeg-decode to workdir/<stem>.wav;
    # decode failure raises AudioError (existing df.io exception)
def encode_output(audio: Tensor, sr: int, out_path: Path) -> Path
    # .wav -> save_audio; else write temp wav then ffmpeg-encode by output suffix
```

- [ ] **Step 1: Write the failing tests.** Encode a fixture with `ffmpeg` to `.flac` in tmp (shell out in the test via `subprocess.run(["ffmpeg", "-y", "-i", "assets/noisy_snr0.wav", tmp/"in.flac"])`, skip with `pytest.skip` only if ffmpeg binary is absent); `ensure_wav_input` on that flac returns an existing wav in workdir; `ensure_wav_input` on a corrupt file (`tmp/"bad.flac"` = b"not audio") raises `AudioError`; `encode_output(..., out.wav)` writes a readable wav; `encode_output(..., out.flac)` writes a file whose `soundfile.info` reads the same sample count.
- [ ] **Step 2:** Run `pytest tests/test_io_ffmpeg.py -q` -> FAIL.
- [ ] **Step 3:** Implement the two helpers (subprocess `ffmpeg -y -i ...`, `capture_output=True`; raise `AudioError` with stderr tail on nonzero).
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit with `docs/ARCHITECTURE.md` I/O invariant touch: `feat(io): ffmpeg input decode and output encode helpers`.

### Task 10: CLI core - `enhance`, JSON-lines, device, exit codes

**Files:**
- Create: `df/cli.py`
- Test: `tests/test_cli_enhance.py`

**Interfaces:**
- Consumes: Tasks 5-9 (`DFN3Adapter`, `load_registry`, `resolve_model`, `ensure_weights`, `resolve_device`, `ensure_wav_input`, `encode_output`, `plan_chunks`), `df.io.load_audio/save_audio`, `df.enhance.ModelParams`.
- Produces (used by Tasks 11-15): `main(argv: list[str]) -> int` and `run()` entry (`if __name__ == "__main__"`); event emitters `emit(obj: dict)` (one JSON object per line to stdout); sidecar writer `write_sidecar(out_path: Path, meta: dict) -> Path` producing `<out>.wavefix.json` with `{model, device_effective, duration_s, rtf, sample_rate, chunks, finished_at}`; argparse surface: `wavefix enhance IN [-o OUT] [-m NAME|PATH] [--device auto|cpu|cuda:N] [--chunk auto|SECONDS] [--json] [--atten-lim N] [--pf]`.

Event shapes (exact keys):
- `{"event": "job_started", "job_id": str, "input": str, "model": str, "device_effective": str, "total_chunks": int}`
- `{"event": "progress", "job_id": str, "chunk_index": int, "total_chunks": int, "percent": float}`
- `{"event": "chunk_done", "job_id": str, "chunk_index": int, "rtf": float}`
- `{"event": "warning", "code": str, "message": str}`
- `{"event": "result_final", "job_id": str, "input": str, "output": str, "model": str, "device_effective": str, "duration_s": float, "rtf": float, "sidecar": str}`
- `{"event": "error", "code": "ERR_USAGE|ERR_MODEL|ERR_IO|ERR_CANCELLED|ERR_DEVICE", "message": str}`

Behavior pinned: output written once at end via `encode_output` (SIGINT before that leaves no output); `--device auto` CUDA failure at load or `torch.cuda.OutOfMemoryError` during processing falls back to CPU: reload adapter, emit `warning` with `WARN_DEVICE_FALLBACK`, continue, report effective device; unknown model -> `ERR_MODEL` exit 3 (message includes available names); bad usage -> `ERR_USAGE` exit 2; unreadable/corrupt input -> `ERR_IO` exit 4; unwritable output parent -> `ERR_IO` exit 4 naming the path. Human mode (no `--json`) prints the same progress to stderr as text and nothing to stdout.

- [ ] **Step 1: Write the failing tests.** (a) happy path: `main(["enhance", "assets/noisy_snr0.wav", "-o", str(tmp_out), "-m", "DeepFilterNet3", "--json", "--device", "cpu"])` returns 0; captured stdout parses as JSON lines; first event `job_started`, last `result_final`; output file and sidecar exist; sidecar JSON has `device_effective=cpu`. (b) unknown model returns 3 and stderr/stdout error event contains `ERR_MODEL` and `"DeepFilterNet3"`. (c) missing input file returns 4 with `ERR_IO`. (d) output parent created under a read-only dir (chmod 0o500 tmp subdir) returns 4 with `ERR_IO`. (e) `main([])` returns 2. (f) device fallback: with `--device cuda`, monkeypatch `torch.cuda.is_available` to True and `DFN3Adapter.process_chunk` to raise `torch.cuda.OutOfMemoryError` on first call then succeed -> exit 0, a `warning` event with code `WARN_DEVICE_FALLBACK`, `result_final.device_effective == "cpu"`.
- [ ] **Step 2:** Run `pytest tests/test_cli_enhance.py -q` -> FAIL (module missing).
- [ ] **Step 3:** Implement `df/cli.py` per the pinned behavior.
- [ ] **Step 4:** Run again -> PASS; also run the real CLI once: `PYTHONPATH=DeepFilterNet .venv/bin/python -m df.cli enhance assets/noisy_snr0.wav -o /tmp/opencode/wf-smoke --json` -> events visible, exit 0.
- [ ] **Step 5:** Commit with README quickstart update (real `wavefix` usage): `feat(cli): wavefix enhance command with json-lines protocol`.

### Task 11: Chunk progress and SIGINT cancellation

**Files:**
- Modify: `df/cli.py` (chunk loop + signal handling)
- Test: `tests/test_cli_cancel.py`

**Interfaces:**
- Consumes: Task 10 `main`, `df.chunker.plan_chunks`; Task 6 adapter `process_chunk`.
- Produces: chunked processing wired into `enhance`: `progress` + `chunk_done` events per chunk; SIGINT sets a cancel flag checked between chunks; on cancel: `error` event `ERR_CANCELLED`, exit 5, no output/sidecar written.

- [ ] **Step 1: Write the failing tests.** (a) Generate a >120 s noisy wav in tmp (silence plus noise via numpy, sr 48000); run `main(["enhance", long, "-o", out, "--json", "--device", "cpu"])` (real DFN3; mark `@pytest.mark.slow`? no - keep unmarked, ~6 s at RT 0.14... 120 s audio ~17 s CPU; acceptable) -> events include `chunk_done` with `chunk_index` 0..N-1 and `total_chunks` >= 2; output exists. (b) Cancel: monkeypatch the adapter's `process_chunk` to raise `KeyboardInterrupt` on the second chunk -> exit 5, error event `ERR_CANCELLED`, output file absent, sidecar absent.
- [ ] **Step 2:** Run `pytest tests/test_cli_cancel.py -q` -> FAIL (no chunk events / no cancel handling).
- [ ] **Step 3:** Implement: chunk loop emits `progress` before and `chunk_done` after each chunk; `signal.signal(SIGINT, handler)` sets flag; between chunks, if flag: emit `error ERR_CANCELLED`, return 5. Real SIGINT delivery covered by (b)'s injected KeyboardInterrupt path plus a manual smoke note.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit: `feat(cli): chunk progress and sigint cancellation with exit code 5`.

### Task 12: Batch, manifest, sidecar variations

**Files:**
- Modify: `df/cli.py` (batch mode)
- Test: `tests/test_cli_batch.py`

**Interfaces:**
- Consumes: Task 10/11 internals.
- Produces: `wavefix enhance --input-dir DIR [-o OUT]` and `wavefix enhance --manifest FILE [-o OUT]` (JSON array of input paths, relative to the manifest's directory); per-file `job_started`/`result_final`; one sidecar per output; a directory job never aborts the whole batch for a single bad file: that file emits `error` (with `"file"` key) and the batch continues; final exit is 0 if all files succeeded, 4 if any I/O error occurred.

- [ ] **Step 1: Write the failing tests.** tmp dir with two wavs (one real fixture copy, one corrupt `b"junk"` named `.wav`): batch run -> both `result_final`/`error` events present, good file's output + sidecar exist, exit 4; manifest variant with a JSON list -> same result; per-file events carry the right `input` values.
- [ ] **Step 2:** Run `pytest tests/test_cli_batch.py -q` -> FAIL.
- [ ] **Step 3:** Implement per the Produces block.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit with README batch example: `feat(cli): batch directory and manifest processing with per-file sidecars`.

### Task 13: `models` subcommands and entry point

**Files:**
- Modify: `df/cli.py`, `DeepFilterNet/pyproject.toml` (`[tool.poetry.scripts]` add `wavefix = "df.cli:run"`)
- Test: `tests/test_cli_models.py`

**Interfaces:**
- Consumes: Task 7 `load_registry`.
- Produces: `wavefix models list` -> one line per model `name  task  license  isolation`; `wavefix models info NAME` -> multi-line detail (weights path resolved via `ensure_weights`, sample rate, device support). Both honor `--json` (array of objects on stdout).

- [ ] **Step 1: Write the failing tests.** `models list --json` parses to a list containing `DeepFilterNet3` with `task == "enhance"`; `models info DeepFilterNet3 --json` object has `weights` pointing to an existing directory; `models info nope` exits 3 with `ERR_MODEL`.
- [ ] **Step 2:** Run `pytest tests/test_cli_models.py -q` -> FAIL.
- [ ] **Step 3:** Implement subcommands + pyproject entry point.
- [ ] **Step 4:** Run again -> PASS; smoke: `PYTHONPATH=DeepFilterNet .venv/bin/python -c "from df.cli import run"` imports cleanly.
- [ ] **Step 5:** Commit: `feat(cli): models list and info subcommands with wavefix entry point`.

### Task 14: Metrics module

**Files:**
- Create: `df/eval/__init__.py`, `df/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (used by Task 15): `si_sdr(ref: np.ndarray, est: np.ndarray) -> float` (scale-invariant SDR in dB; returns `float("inf")` for identical signals); `pesq_score`, `stoi_score`, `dnsmos_score` optional helpers that raise `MetricUnavailable("pip install pesq pystoi / onnxruntime")` when the dependency is missing; `available_metrics() -> list[str]` (always includes `si_sdr`; others only when importable).

- [ ] **Step 1: Write the failing tests.** `si_sdr(x, x)` is inf; `si_sdr(x, 2*x)` is inf (scale invariance); `si_sdr(clean, clean + 0.01*noise)` > 20 dB on the fixture pair; `available_metrics()` contains `si_sdr`; `pesq_score` raises `MetricUnavailable` in this venv (pesq not installed).
- [ ] **Step 2:** Run `pytest tests/test_metrics.py -q` -> FAIL.
- [ ] **Step 3:** Implement per the Produces block.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Commit: `feat(eval): si-sdr metric and optional metric helpers`.

### Task 15: Fixture loader + `bench` command + baseline report

**Files:**
- Create: `df/eval/fixtures.py`, `docs/reports/bench-dfn3-bundled.json`
- Modify: `df/cli.py` (bench subcommand), `docs/ARCHITECTURE.md` (harness note)
- Test: `tests/test_bench.py`

**Interfaces:**
- Consumes: Task 10 CLI internals (in-process enhance run), Task 14 `si_sdr`.
- Produces: fixture manifest format `bench_fixtures.json` (array of `{"name": str, "noisy": "path", "clean": "path"}`, relative to the manifest dir); `load_fixtures(manifest_path: Path) -> list[Fixture]`; `run_bench(models: list[str], fixture_dir: Path, device: str, out: Path) -> dict` producing `{"results": [{"model", "fixture", "si_sdr_db", "rtf", "duration_s", "device_effective"}]}`; CLI `wavefix bench --fixtures DIR --models NAME... [--device auto] [--json] -o REPORT.json` prints a markdown comparison table (human) or the report JSON (`--json`) and writes the report file.

- [ ] **Step 1: Write the failing tests.** tmp manifest pointing `noisy` at `assets/noisy_snr0.wav` and `clean` at `assets/clean_freesound_33711.wav`; `run_bench(["DeepFilterNet3"], ...)` returns one result row with finite positive `si_sdr_db`, `0 < rtf`, and writes the report file; unknown model in bench -> `RegistryError`.
- [ ] **Step 2:** Run `pytest tests/test_bench.py -q` -> FAIL.
- [ ] **Step 3:** Implement `fixtures.py` + bench subcommand.
- [ ] **Step 4:** Run again -> PASS.
- [ ] **Step 5:** Generate the committed baseline: run bench over the bundled assets with DFN3 on `auto`, write `docs/reports/bench-dfn3-bundled.json`, and record the headline numbers in `F-002`. Commit: `feat(bench): evaluation harness v1 with dfn3 baseline report`.

### Task 16: Wrap-up verification and feature log completion

**Files:**
- Modify: `docs/backlog/features/F-002-wavefix-foundation.md`, `.planning/README.md` (Plan 02 status note: sub-project A complete)

- [ ] **Step 1:** Run the full local gate: `.venv/bin/python scripts/verify_pipeline.py --fast` (exit 0) and `pytest tests -q` (all green).
- [ ] **Step 2:** Real E2E smoke (recorded in F-002): single file, flac input, batch dir, cancel path, `models list` - each with exit code and event checks.
- [ ] **Step 3:** Fill F-002 verification matrix; set status `Merged` for the sub-project A scope; update Plan 02 status line.
- [ ] **Step 4:** Commit: `docs(backlog): complete F-002 sub-project A verification`.

## Deferred to later plans (per spec decomposition)

- Sub-project B (WaveFix Studio) and track C research rounds (R1 benchmark runs, R2 cascade, R3 adoption) get their own plans after A lands; the harness and CLI contract built here are their inputs.
- Curated fixture set assembly and public test set downloads with per-set license curation happen at C1 start (spec 6.1); this plan's harness runs on the bundled assets.
- PyPI publishing workflow adaptation happens when the `wavefix` package is registered (spec 9).
- Legacy Flet GUI deletion happens at track B start (spec 7).




