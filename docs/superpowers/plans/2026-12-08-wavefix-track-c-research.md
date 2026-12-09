# WaveFix Track C (Model Research) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the model research track end to end: benchmark open-source candidates against the DeepFilterNet3 baseline on a shared fixture set (R1), benchmark staged cascades (R2), and adopt winners into the WaveFix registry through proper adapters (R3).

**Architecture:** Research models run through the same `ModelAdapter` contract as Task 5/6, with dependency-conflicting models isolated as **subprocess adapters** (per-family venvs speaking the same JSON-lines protocol over stdio, spec 5.3). Benchmarking reuses `wavefix bench`; new metric providers (DNSMOS, PESQ) plug into `df.eval.metrics`. Vendored third-party inference code lives under `third_party/` with license attribution; weights stay out of git in `~/.cache/WaveFix/models/`.

**Tech Stack:** Python 3.11 (main venv), per-family research venvs (torch 2.x variants as required), ffmpeg, onnxruntime (DNSMOS), optional pesq; existing `df.eval` harness from sub-project A.

**Spec:** `docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md` (sections 5.3, 6, 9) — phases C1-C3.

## Global Constraints

- Licensing gate (spec 6.3, decision 14): every weights file gets a `research/LICENSES.md` row (source URL, license, verification date) BEFORE its benchmark results are accepted into a committed report. Research-only/non-commercial weights may be benchmarked but never become bundled defaults.
- All candidate models run through the `ModelAdapter` contract; no benchmark script may bypass the adapter layer.
- No new dependencies in the MAIN venv; research dependencies live in per-family venvs under `research/venvs/` (git-ignored).
- Weights and datasets live under `~/.cache/WaveFix/models/` and `~/.cache/WaveFix/datasets/` (git-ignored); committed artifacts are reports, manifests, and license records only.
- `research/LICENSES.md` and `research/CANDIDATES.md` are committed; every candidate has an entry before its first run.
- Benchmark reports are committed under `docs/reports/` as JSON + a markdown summary; each records host, device, date, and exact fixture manifest hash.
- Doc-drift contract: commits touching `DeepFilterNet/df/**` stage a `docs/ARCHITECTURE.md`/`README.md` touch; `research/**` and `third_party/**` are added to the architecture contract's codePaths in this plan's first commit.
- Tests: new unit tests in `tests/` run offline with skip guards for weights/models; long benchmark RUNS are manual with committed evidence (spec 8).
- Branch: `feature/C-model-research` from `main`. Commits: Conventional Commits, plain text.

## Review Focus

- A subprocess adapter that streams chunks must preserve chunk-boundary continuity: a stateless per-chunk subprocess call would produce audible seams — the protocol requires the runner process to persist across chunks of one job (pinned in Task 4, test in Task 4).
- License rows must exist before results are committed — a report referencing an unlicensed weights file is a process defect (checked in Task 2/7 reviews).
- Vendored third-party code must not be modified (bugfixes upstream, not in-tree) — diffs inside `third_party/` are a review defect (Task 5).
- Cascade runs must feed stage N output into stage N+1 at the SAME sample rate (resample at boundaries only) — pinned in Task 8.
- Report JSON must record `device_effective` per run; a GPU-vs-CPU comparison table mixing devices without labels is a defect (Task 7).

## File Structure

| File | Responsibility |
| :--- | :--- |
| `research/LICENSES.md` | Per-weights license records (source, license, verified date) |
| `research/CANDIDATES.md` | Candidate registry: id, task, repo/weights URLs, venv family, status |
| `research/manifests/*.json` | Fixture manifests for bench (bundled, curated, public) |
| `research/venvs/<family>/` | Per-family virtualenvs (git-ignored) |
| `research/setup_<family>.sh` | Idempotent venv bootstrap scripts |
| `third_party/roformer/` | Vendored MIT roformer model code (UVR `lib_v5/roformer_native` lineage) + `LICENSES.md` pointer |
| `DeepFilterNet/df/adapters/subprocess.py` | Generic subprocess adapter runtime (JSON-lines stdio) |
| `DeepFilterNet/df/adapters/research/*.py` | Thin per-candidate adapter definitions (manifest-level) |
| `research/scripts/download_*.sh` | Managed weight/dataset downloads with checksum notes |
| `docs/reports/r1-*.json`, `r1-summary.md`, `r2-*.json` | Committed benchmark evidence |

---

### Task C-0: Branch and feature log

**Files:**
- Create: `docs/backlog/features/F-003-model-research.md`

**Interfaces:**
- Produces: branch `feature/C-model-research` (from `main`); F-003 log with parent plan/spec links, status `In Progress`, checklist mirroring Tasks C-1..C-10.

- [ ] **Step 1:** `git checkout -b feature/C-model-research main`
- [ ] **Step 2:** Create F-003 per the Interfaces block; run the baseline gate (`.venv/bin/python scripts/verify_pipeline.py --fast`, exit 0).
- [ ] **Step 3:** Commit `docs(backlog): open F-003 model research feature log`.

### Task C-1: Research workspace, license ledger, fixture manifests

**Files:**
- Create: `research/LICENSES.md`, `research/CANDIDATES.md`, `research/manifests/bundled.json`, `research/README.md`
- Modify: `docs/contracts/doc-contracts.json` (add `research/**`, `third_party/**` to architecture codePaths), `docs/ARCHITECTURE.md` (research track note)
- Test: `tests/test_fixtures_manifest.py`

**Interfaces:**
- Produces: `research/manifests/bundled.json` — the existing bench manifest format (`[{"name", "noisy", "clean"}]`) with the bundled asset pair; fixture-manifest loader already landed in sub-project A (`df.eval.fixtures.load_fixtures`) consumes it unchanged.

- [ ] **Step 1:** Create the four research files. `bundled.json` references `assets/noisy_snr0.wav` (noisy) and `assets/clean_freesound_33711.wav` (clean). `CANDIDATES.md` seeds rows: DFN3 (baseline, done), `melband-denoise` (local ckpt, task enhance), `bs-roformer-denoise` (to download), `gtcrn` (to acquire), `fullsubnet`/`dccrn`/`mossformer2` (stretch, wave 2), `demucs` (separation baseline), `roformer-sep` (separation, local ckpts). `LICENSES.md` seeds the DFN3 MIT row with verification date.
- [ ] **Step 2:** Write the failing test asserting `load_fixtures("research/manifests/bundled.json")` resolves both paths relative to the manifest dir and returns 1 fixture with non-empty audio (skip when `assets/` absent).
- [ ] **Step 3:** Run `PYTHONPATH=DeepFilterNet .venv/bin/python -m pytest tests/test_fixtures_manifest.py -q` -> PASS; then gate `.venv/bin/python scripts/verify_pipeline.py --fast` -> exit 0.
- [ ] **Step 4:** Commit `chore(research): research workspace, license ledger, fixture manifests`.

### Task C-2: Metrics extension — DNSMOS + PESQ providers

**Files:**
- Create: `research/setup_metrics.sh`, `tests/test_dnsmos_provider.py`
- Modify: `DeepFilterNet/df/eval/metrics.py` (add `dnsmos_score`/`pesq_score` real implementations behind lazy imports — the `MetricUnavailable` scaffolding from sub-project A stays as the fallback)

**Interfaces:**
- Consumes: repo's `DeepFilterNet/df/scripts/dnsmos_v2.py` (DNSMOS ONNX inference; requires `onnxruntime`), optional `pesq` package.
- Produces: `dnsmos_score(ref_clean, est, sr) -> float` computing DNSMOS OVRL of the ESTIMATED signal (resampled to 16 kHz inside the provider when needed); real implementations raise `MetricUnavailable` only when onnxruntime/pesq is genuinely absent in the active interpreter; `available_metrics()` reflects actual availability.

- [ ] **Step 1:** `research/setup_metrics.sh` creates `research/venvs/metrics` and installs `onnxruntime` + `pesq` (record wheel/build outcome in the script header comment; if `pesq` fails to build on this host, mark it DEFERRED in the script and proceed with DNSMOS only).
- [ ] **Step 2:** Write the failing provider tests: DNSMOS runs against a short synthetic wav inside the metrics venv interpreter (`research/venvs/metrics/bin/python -m pytest` or a subprocess shim — skip with reason when the venv is absent, so main-suite runs stay green offline).
- [ ] **Step 3:** Implement the real providers (lazy imports preserve the main-venv contract); verify via the metrics venv; main gate stays exit 0.
- [ ] **Step 4:** Commit `feat(eval): dnsmos and pesq metric providers behind research venv`.

### Task C-3: Subprocess adapter runtime

**Files:**
- Create: `DeepFilterNet/df/adapters/subprocess.py`, `tests/test_subprocess_adapter.py`
- Modify: `docs/ARCHITECTURE.md` (5.3 note: subprocess runtime implemented)

**Interfaces:**
- Consumes: `ModelAdapter` protocol (Task 5); the JSON-lines event vocabulary of the CLI (subprocess speaks the same shapes over stdio).
- Produces: `SubprocessAdapter(ModelAdapter)` — constructed from a `ModelSpec` whose manifest carries `runner: <python script path>` and `venv_python: <path>`; `ModelSpec` gains optional `runner: str | None` and `venv_python: str | None` fields (registry schema extension; `load_registry` tolerates the new keys), and only specs with `isolation == "subprocess"` require them. `load(device)` spawns `<venv_python> <runner> --load --device <device>` and keeps the process alive; `process_chunk(chunk)` writes one JSON request line (`{"op": "chunk", "data": <base64 float32 little-endian, shape, sr>}`) and reads one response line (`{"ok": true, "data": ...}` or `{"ok": false, "code": "ERR_..."}`); `close()` terminates the runner. The runner persists across chunks of one job (chunk-boundary continuity is the contract — a stateless per-chunk spawn is a defect).

- [ ] **Step 1:** Write the failing tests using a FAKE runner script (a tiny python file under `tests/fixtures/fake_runner.py` that echoes chunks back scaled by 0.5 and keeps state to prove process persistence — e.g. sums a running counter it includes in the response): (a) chunk continuity — two process_chunk calls return responses carrying the persisted counter; (b) load/close lifecycle; (c) runner crash mid-job surfaces as `AudioError` with the runner's stderr tail; (d) binary payload round-trips exactly (base64 float32).
- [ ] **Step 2:** Run `PYTHONPATH=DeepFilterNet .venv/bin/python -m pytest tests/test_subprocess_adapter.py -q` -> FAIL (module missing).
- [ ] **Step 3:** Implement `subprocess.py` per the Produces block.
- [ ] **Step 4:** Run again -> PASS; gate exit 0.
- [ ] **Step 5:** Commit `feat(adapters): subprocess adapter runtime with persistent stdio protocol`.

### Task C-4: Vendor roformer code + MelBand-denoise subprocess adapter

**Files:**
- Create: `third_party/roformer/` (vendored files + `third_party/roformer/VENDORED.md`), `research/setup_roformer.sh`, `research/scripts/roformer_runner.py`, `models/registry.json` (add `melband-denoise` entry, isolation subprocess), `research/LICENSES.md` (melband-denoise row)
- Test: `tests/test_roformer_adapter.py`

**Interfaces:**
- Consumes: Task C-3 runtime; local checkpoint `~/.cache/Github` is NOT assumed — the ckpt path is resolved from the registry entry's `weights` (absolute local path pinned in `CANDIDATES.md`: `~/.clone/Github/<user>/ultimatevocalremovergui/models/MDX_Net_Models/denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt`, config `.../model_data/mdx_c_configs/model_mel_band_roformer_denoise.yaml`) with a fallback to `~/.cache/WaveFix/models/`.
- Produces: `melband-denoise` runnable end to end: `wavefix enhance IN -m melband-denoise --json` produces an enhanced wav through the subprocess adapter on the roformer venv (torch per `research/setup_roformer.sh`).

- [ ] **Step 1:** Vendor UVR `lib_v5/roformer_native/{mel_band_roformer.py,bs_roformer.py,attend.py,...}` (only files the model defs import, verified by import test) into `third_party/roformer/` UNMODIFIED, with `VENDORED.md` recording origin repo, commit, and MIT license. Write `research/setup_roformer.sh` (venv + torch CPU/CUDA + requirements).
- [ ] **Step 2:** Write `research/scripts/roformer_runner.py` — a stdio runner implementing the Task C-3 protocol: `--load` reads the registry weights path + the UVR config YAML, builds the mel-band roformer, loads the ckpt; `chunk` ops run sliding-window inference with overlap-add (window/overlap pinned from the model config; window 8 s, overlap 2 s documented as the research default) — the runner owns continuity, so per-chunk seams are bounded by the overlap.
- [ ] **Step 3:** Write the failing test (skip-if-ckpt-absent): subprocess adapter end to end on the bundled fixture — output shape equals input shape, finite samples, and `wavefix enhance -m melband-denoise --json` (via `main()`) returns 0 with `result_final`. Run -> FAIL, implement -> PASS.
- [ ] **Step 4:** Add the LICENSES.md row (source: UVR model distribution; license verified this task — record the actual license text found; if non-permissive, the row notes `research-only`) and the CANDIDATES.md status flip.
- [ ] **Step 5:** Gate exit 0; commit `feat(research): melband-denoise subprocess adapter on vendored roformer code`.

### Task C-5: Candidate acquisition wave 2 (downloads + license verification)

**Files:**
- Create: `research/scripts/download_bs_roformer_denoise.sh`, `research/scripts/download_gtcrn.sh`, `research/CANDIDATES.md`/`LICENSES.md` updates
- Test: `tests/test_candidates_manifest.py` (parses CANDIDATES.md table and asserts every row with status `acquired` has a LICENSES.md row)

**Interfaces:**
- Produces: downloaded weights under `~/.cache/WaveFix/models/<candidate-id>/` for: `bs-roformer-denoise` (exact source pinned at download time in the script header; MSST-community release), `gtcrn` (official repo weights). FullSubNet/DCCRN/MossFormer2 rows stay `planned` (wave 2 stretch — explicitly out of R1 scope if their license checks stall).

- [x] **Step 1:** For each candidate: locate the official weights URL + license, record both in the download script header AND `LICENSES.md` BEFORE downloading; download with checksum note; flip CANDIDATES.md status to `acquired`.
- [x] **Step 2:** Commit the scripts + ledger updates (weights stay out of git): `chore(research): acquire bs-roformer-denoise and gtcrn weights with license records`.

### Task C-6: Separation adapters (Demucs + local roformer separation)

**Files:**
- Create: `research/setup_demucs.sh`, `research/scripts/demucs_runner.py`, registry entries (`demucs`, `roformer-sep`), `tests/test_separation_adapters.py`
- Modify: `docs/ARCHITECTURE.md` (task type note: separate)

**Interfaces:**
- Produces: separation via the same subprocess runtime, but `process_chunk` returns `dict[str, np.ndarray]` (stem -> audio) per the Task 5 protocol. Demucs runs from its own venv (pip `demucs`, MIT); `roformer-sep` reuses the Task C-4 runner against the local separation ckpts (multi-stem output mapping: vocals/other/instrumentals per model config).

- [ ] **Step 1:** Write failing tests (skip-if-weights-absent): demucs runner on the bundled fixture returns at least `vocals` + `no_vocals` stems with input-length samples; roformer-sep smoke (ckpt present) returns its configured stems.
- [ ] **Step 2:** Implement runners + registry entries; run -> PASS.
- [ ] **Step 3:** Gate exit 0; commit `feat(research): separation adapters (demucs baseline, roformer multi-stem)`.

### Task C-7: R1 benchmark execution + consolidated report

**Files:**
- Create: `research/manifests/curated.json` + curated fixture acquisition (`research/scripts/build_curated_set.sh`: 20-50 noisy/clean pairs — sourced from the public test set subset; every source recorded in LICENSES.md), `docs/reports/r1-enhance.json`, `docs/reports/r1-separation.json`, `docs/reports/r1-summary.md`
- Modify: F-003 feature log (created in Task C-0)

**Interfaces:**
- Consumes: `wavefix bench` per candidate; the new metrics providers; fixture manifests.
- Produces: committed JSON reports (one per candidate family) + `r1-summary.md` comparison table (model x fixture-set x metric, device-labeled) against the DFN3 baseline.

- [ ] **Step 1:** Build the curated set (script downloads the public subset once into `~/.cache/WaveFix/datasets/`, records license rows, writes `curated.json`).
- [ ] **Step 2:** Run R1: enhance — `DeepFilterNet3` (baseline), `melband-denoise`, `bs-roformer-denoise`, `gtcrn` (each: si_sdr + DNSMOS + RTF on gpu and cpu, all three fixture manifests); separation — `demucs`, `roformer-sep` (SDR proxy via si_sdr per stem against the curated stems where available, RTF). Separation benchmarking requires extending `run_bench`/bench to dispatch on the adapter's task type: `separate` adapters return stem dicts, and per-stem metrics are collected when the fixture manifest provides reference stems (fixtures without reference stems record RTF + duration only).
- [ ] **Step 3:** Commit evidence + summary with per-run device labels and manifest hashes: `docs(research): R1 benchmark reports`.

### Task C-8: R2 cascade experiments

**Files:**
- Create: `research/scripts/cascade_runner.py` (chains adapters in-process order: stage N output -> stage N+1 input at the same sample rate), `docs/reports/r2-cascade.json`, `docs/reports/r2-summary.md`
- Test: `tests/test_cascade_runner.py` (fake subprocess runners: two-stage chain feeds output forward at one sample rate; resample inserted only when stage rates differ)

**Interfaces:**
- Produces: cascade definitions as JSON (`{"stages": ["melband-denoise", "dereverb-bs-roformer"]}`), benchmarked against the best single model from R1 on the curated + bundled fixtures.

- [ ] **Step 1:** Write the failing chain test (fake runners) -> implement `cascade_runner.py` -> PASS.
- [ ] **Step 2:** Run R2 cascades (denoise -> residual cleanup -> dereverb using the local `dereverb_bs_roformer` ckpt; plus single-best comparisons), commit reports: `docs(research): R2 cascade benchmark reports`.

### Task C-9: R3 adoption into the registry

**Files:**
- Modify: `models/registry.json` (winners promoted with criterion class `live`/`offline` recorded in the entry), `research/CANDIDATES.md` (status `adopted`), `docs/ARCHITECTURE.md` (registry contents), `README.md` (model table)
- Test: `tests/test_registry.py` extension (adopted entries resolve; class field present)

**Interfaces:**
- Consumes: R1/R2 reports (acceptance: `live` = quality gain over DFN3 + RTF <= 1.0 GPU; `offline` = max quality, RTF unconstrained; license per-case gate re-checked).

- [ ] **Step 1:** Write the failing registry-class test -> add `criterion_class` to adopted entries -> PASS.
- [ ] **Step 2:** Promote winners; update docs; commit `feat(registry): adopt R1/R2 winners with criterion classes`.

### Task C-10: Wrap-up — F-003 completion + research summary

**Files:**
- Modify: `docs/backlog/features/F-003-model-research.md` (verification matrix + evidence), `.planning/README.md` (Plan 02 status: track C complete)

- [ ] **Step 1:** Full gates (`pytest tests -q`, `verify_pipeline.py --fast`); record R1/R2 headline outcomes in F-003; update Plan 02 status.
- [ ] **Step 2:** Commit `docs(backlog): complete F-003 model research verification`.

## R1.1 addendum — general-noise experiment wave (user-directed, 2026-12-08)

User observation: `melband-denoise` (aufr33) is a MUSIC-noise specialist — on
general/environmental noise (wind) it removes nothing. R1.1 therefore tests
models from the DNS-lineage (general-noise training, like DFN3) on
general-noise fixtures built deterministically from in-repo assets.

### Task R1.1-a: general-noise fixture generator + manifest

**Files:**
- Create: `research/scripts/build_general_noise_fixtures.py`, `research/manifests/general-noise.json`
- Test: `tests/test_general_noise_fixtures.py`

**Interfaces:**
- Consumes: `assets/clean_freesound_33711.wav` (clean speech), `assets/noise_freesound_2530.wav` (34 s stereo), `assets/noise_freesound_573577.wav` (5 s mono).
- Produces: deterministic synthetic mixtures (clean speech + each noise at 0/5/10 dB SNR, seeded RNG, 48 kHz mono wav pairs) written to `~/.cache/WaveFix/datasets/general-noise/` with `research/manifests/general-noise.json` in the existing bench manifest format; generator is idempotent (same seed -> same files).

- [ ] **Step 1:** Write the failing test: generator produces >= 6 pairs, manifest loads via `load_fixtures`, audio lengths match, regeneration is byte-stable (same seed). Skip mixing when `assets/` absent.
- [ ] **Step 2:** Implement the generator (numpy mixing at target SNR: scale noise to achieve 10*log10(signal power / noise power) over the mixture window); run it; commit `feat(research): general-noise fixture generator and manifest`.

### Task R1.1-b: gtcrn runner + registry entry

**Files:**
- Create: `research/setup_gtcrn.sh`, `research/scripts/gtcrn_runner.py`, registry entry `gtcrn`
- Test: extend `tests/test_separation_adapters.py` or new `tests/test_gtcrn_adapter.py`

**Interfaces:**
- Consumes: Task C-3 subprocess runtime; acquired gtcrn weights (MIT, DNS3 = general-noise training) under `~/.cache/WaveFix/models/gtcrn/`.
- Produces: `gtcrn` runnable end to end through `wavefix enhance -m gtcrn --json` (subprocess isolation; gtcrn is a real-time 48k->16k? model — pin the model's actual SR from its config in the runner and resample at the boundary like every other adapter).

- [ ] **Step 1:** Write the failing e2e test (skip-if-weights/venv-absent, never download): `main(["enhance", fixture, "-m", "gtcrn", "--json", "--device", "cpu"])` returns 0 with `result_final`.
- [ ] **Step 2:** Implement `setup_gtcrn.sh` + runner (gtcrn inference per its official repo usage; chunk continuity via the runner's internal state like the roformer runner) -> PASS.
- [ ] **Step 3:** Gate exit 0; commit `feat(research): gtcrn subprocess adapter (general-noise DNS lineage)`.

### Task R1.1-c: DFN2 comparison baseline

**Files:**
- Modify: `models/registry.json` (add `DeepFilterNet2` entry, adapter `dfn3`, weights resolved via `maybe_download_model("DeepFilterNet2")` from upstream), `research/CANDIDATES.md`
- Test: `tests/test_registry.py` extension

**Interfaces:**
- Consumes: `DFN3Adapter` — extend `load()` to accept the spec's `weights` dir (init_df(model_base_dir=weights) when weights resolve to a directory) so one adapter serves the DFN family.

- [ ] **Step 1:** Write the failing test: `resolve_model("DeepFilterNet2")` returns a spec whose weights flow into the adapter (skip-if-weights-absent e2e like Task 6).
- [ ] **Step 2:** Implement weights-aware load -> PASS; commit `feat(adapters): dfn family weights-aware loading for DFN2 baseline`.

### Task R1.1-d: speech-denoise roformer search (conditional)

**Files:**
- Modify: `research/CANDIDATES.md`, `research/LICENSES.md`; conditional runner work only if a true DNS-trained roformer denoise ckpt is found with a workable license.

- [ ] **Step 1:** Web-search for DNS-trained MelBand/BS-Roformer speech-denoise checkpoints (community MSST releases); record findings in CANDIDATES.md with URLs + licenses. If none is found with a clear license, close this task with the negative result recorded (that IS the deliverable).
- [ ] **Step 2:** If found: reuse the Task C-4 runner pattern for the new ckpt; commit accordingly.

### Task R1.1-e: R1.1 benchmark + honest adoption decision

**Files:**
- Modify: `docs/reports/r11-general-noise.json`, `docs/reports/r11-summary.md`, `models/registry.json` (possible demotion/re-label of `melband-denoise` to a music-noise specialist note), F-003

- [ ] **Step 1:** Run R1.1 bench: all runnable enhance models on `general-noise.json` (+ bundled for continuity), cpu+gpu labeled.
- [ ] **Step 2:** Commit reports + adoption decision: `docs(research): R1.1 general-noise benchmark reports`.

## R1.2 addendum — speech restoration cycle (user-directed, 2026-12-08)

User finding after listening tests on real videos: the muffling of dialogue in
heavy-noise segments originates in the RAW recording (wind masked the speech),
not in DFN2's suppression — DFN2 is judged good enough as a denoiser. The
needed capability is RESTORATION of masked speech, with the auditable
word-prediction pipeline (ASR + voice-cloned re-synthesis) as a later cycle.
Videos are pure dialogue (no music bed to preserve).

### Task R1.2-a: VoiceFixer onboarding + restore adapter

**Files:**
- Create: `research/setup_voicefixer.sh`, `research/scripts/voicefixer_runner.py`, registry entry `voicefixer` (task `restore`, isolation subprocess), `research/LICENSES.md`/`research/CANDIDATES.md` rows, `tests/test_voicefixer_adapter.py`
- Modify: `docs/ARCHITECTURE.md` (restore task type note)

**Interfaces:**
- Consumes: Task C-3 subprocess runtime; VoiceFixer (hablah/VoiceFixer, MIT code — weights license verified and recorded BEFORE first run per the licensing gate; target: `pip install voicefixer` in a dedicated venv `research/venvs/voicefixer`).
- Produces: `voicefixer` runnable end to end: `wavefix enhance IN -m voicefixer --json` returns 0, output 44.1 kHz resampled at the boundary; e2e test skip-if-model-absent (first use downloads weights into the venv's model dir — allowed only behind the existing skip-guard pattern on this machine).

- [ ] **Step 1:** Verify the VoiceFixer license (code + weights) via web research; record rows BEFORE first run; `research/setup_voicefixer.sh` builds the venv.
- [ ] **Step 2:** Write the failing e2e test (skip-guarded): `main(["enhance", fixture, "-m", "voicefixer", "--json", "--device", "cpu"])` returns 0 with `result_final`; output is finite speech-length audio at the boundary sample rate.
- [ ] **Step 3:** Implement `voicefixer_runner.py` (stdio protocol, model SR pinned from VoiceFixer's output spec 44.1 kHz, chunk continuity: VoiceFixer is an offline whole-clip model — the runner buffers chunks and runs restoration on complete audio at close, responding per chunk from the restored result; documented in the runner header) -> PASS.
- [ ] **Step 4:** Gate exit 0; commit `feat(research): voicefixer restore adapter (offline)`.

### Task R1.2-b: position A/B — DFN2 -> voicefixer vs voicefixer alone

**Files:**
- Create: `docs/reports/r12-position.json`, `docs/reports/r12-summary.md`
- Modify: F-003 (R1.2 evidence)

**Interfaces:**
- Consumes: cascade runner (C-8) for chains; `wavefix bench` conventions (DNSMOS-only rows for real video audio — no clean reference; si_sdr + DNSMOS on general-noise fixtures which have references).

- [ ] **Step 1:** Run the position A/B on: (1) video3 real audio (the muffled-dialogue case, DNSMOS-only), (2) general-noise fixtures at 0 dB SNR (si_sdr + DNSMOS): configs = `voicefixer` alone, `DeepFilterNet2 -> voicefixer`, `DeepFilterNet3 -> voicefixer`, `DeepFilterNet2` alone (control), `DeepFilterNet3` alone (control).
- [ ] **Step 2:** Commit reports `docs(research): R1.2 position A/B reports`; present the table + output files to the user for the LISTENING decision (per-user judgment on muffled-dialogue segments is the acceptance gate; DNSMOS is advisory only).

## R1.3 addendum — artifact reduction + word recovery (user-directed, 2026-12-09)

Listening verdict on R1.2: DFN2 -> voicefixer preferred over voicefixer-alone,
but both remain artifact-heavy/robotic, and missing-word restoration does not
exist yet. R1.3 attacks both: cheaper VoiceFixer mode sweep, a stronger
48 kHz restoration/denoise backbone (MossFormer2_SE_48K, Apache-2.0), and the
auditable word-recovery spikes (ASR + TTS, Indonesian).

### Task R1.3-a: VoiceFixer mode sweep on muffled segments

**Files:**
- Create: `docs/reports/r13-voicefixer-modes.json` (+ outputs to cache)

**Interfaces:**
- Consumes: the voicefixer runner (mode parameter passed through as `mode=0/1/2`; mode 2 is documented by VoiceFixer as "more effective on seriously damaged speech").

- [ ] **Step 1:** Extend the voicefixer runner to accept a `--mode` argument (default 0); run modes 0/1/2 on video3 and on the 0 dB general-noise fixtures; DNSMOS + listening files into `~/.cache/WaveFix/datasets/r13-listening/` (committed report references the cache paths).
- [ ] **Step 2:** Commit `docs(research): R1.3-a voicefixer mode sweep`.

### Task R1.3-b: MossFormer2_SE_48K onboarding

**Files:**
- Create: `research/setup_clearvoice.sh`, `research/scripts/clearvoice_runner.py`, registry entry `mossformer2-se-48k` (task enhance, isolation subprocess), `tests/test_clearvoice_adapter.py`, LICENSES/CANDIDATES rows
- Modify: `docs/ARCHITECTURE.md` (candidate note)

**Interfaces:**
- Consumes: Task C-3 subprocess runtime; ClearVoice-Studio (Alibaba, Apache-2.0) `MossFormer2_SE_48K` — native 48 kHz, trained on ~876 h of real-world noisy speech; expects its own venv (torch; model weights auto-fetch from the framework or pinned URLs).

- [ ] **Step 1:** Verify the ClearVoice-Studio license (Apache-2.0) + weight provenance; record rows BEFORE first run; `setup_clearvoice.sh` builds `research/venvs/clearvoice` (prefer uv).
- [ ] **Step 2:** Write the failing e2e test (skip-guarded): `wavefix enhance IN -m mossformer2-se-48k --json` returns 0, output 48 kHz speech-length finite audio.
- [ ] **Step 3:** Implement `clearvoice_runner.py` (stdio protocol; native 48 kHz — no boundary resample needed for 48 kHz input) -> PASS.
- [ ] **Step 4:** Gate exit 0; commit `feat(research): mossformer2-se-48k subprocess adapter (48k restoration backbone)`.

### Task R1.3-c: ASR word-recovery spike (Indonesian, extreme SNR)

**Files:**
- Create: `research/setup_asr.sh` (faster-whisper large-v3 in the research venv), `research/scripts/asr_probe.py` (word-level timestamps + confidence), `docs/reports/r13-asr-id.json`
- Test: `tests/test_asr_probe.py` (offline: a tiny synthetic "speech" is not feasible without a TTS — instead the probe runs against bundled fixture audio and asserts the probe interface + confidence reporting structure; WER numbers are recorded as evidence, not asserted)

**Interfaces:**
- Produces: `asr_probe(audio, sr) -> {"words": [{"word", "start", "end", "probability"}], "text", "language"}` — run on the general-noise 0 dB fixtures with the CLEAN references as the oracle: compute word-level WER/correctness at 0 dB vs clean-audio transcription. The spike answers: how reliable is word prediction at extreme masking, per word?

- [ ] **Step 1:** `setup_asr.sh` installs faster-whisper (large-v3) into the shared research venv or a dedicated one; record the model download size.
- [ ] **Step 2:** Write the probe + run it on the 0 dB general-noise fixtures AND on the denoised outputs (DFN2, melband): the comparison answers "does denoising before ASR improve word recovery?" (the R1.3 cascade question).
- [ ] **Step 3:** Commit evidence `docs(research): R1.3-c ASR word-recovery spike (Indonesian, 0 dB)`.

### Task R1.3-d: TTS re-synthesis spike (XTTS-v2, Indonesian, research-only)

**Files:**
- Create: `research/setup_tts.sh` (XTTS-v2 — NON-COMMERCIAL license, research-only per spec 6.3), `research/scripts/tts_respeak.py`
- Test: `tests/test_tts_respeak.py` (offline interface test; the actual cloning run is evidence)

**Interfaces:**
- Produces: `tts_respeak(text, speaker_wav, out_path)` — re-synthesizes flagged words in the original speaker's voice from a reference clip. XTTS-v2 (Coqui, CPML non-commercial) natively supports Indonesian.

- [ ] **Step 1:** Setup script + LICENSES row (non-commercial, research-only); implement the interface; smoke: synthesize one Indonesian sentence cloned from a clean reference clip -> listening file.
- [ ] **Step 2:** Commit `feat(research): tts respeak spike (xtts-v2, research-only)`.

### Task R1.3-e: composition A/B + listening decision

**Files:**
- Create: `docs/reports/r13-summary.md` + listening files in cache

**Interfaces:**
- Consumes: everything above — the candidate compositions for the user to listen to on video3's muffled segments: (1) DFN2 default (control), (2) DFN2 -> best voicefixer mode, (3) mossformer2-se-48k alone, (4) DFN2 -> mossformer2, (5) any of the above + respeak on flagged words.

- [ ] **Step 1:** Compose + run; commit summary; present the listening set to the user (acceptance gate: human listening on muffled segments; DNSMOS advisory).

## Deferred to later plans

- Sub-project B (WaveFix Studio) keeps its own plan; the GUI's model selector consumes the registry built here.
- Wave-2 candidates (FullSubNet, DCCRN, MossFormer2) enter R1 as stretch rows; if their license checks or venv builds stall, they stay `planned` without blocking C-7..C-10.
- Public dataset full download (beyond the curated subset) is deferred until a benchmark needs it; license curation precedes any download.


