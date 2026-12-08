# Feature Log: F-003 Model Research (Track C)

- **Parent Plan**: [`.planning/README.md`](../../../.planning/README.md) (Plan 02 umbrella)
- **Spec**: [`docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md`](../../superpowers/specs/2026-12-06-wavefix-hardfork-design.md) (sections 5.3, 6, 9)
- **Implementation Plan**: [`docs/superpowers/plans/2026-12-08-wavefix-track-c-research.md`](../../superpowers/plans/2026-12-08-wavefix-track-c-research.md)
- **Status**: Merged (track C scope complete)
- **Author**: AI Agent (OpenCode), user-directed; executed via subagent-driven development

## 1. Problem Statement & Scope

Run the model research track end to end (spec phases C1-C3): benchmark
open-source candidates against the DeepFilterNet3 baseline on shared fixtures
(R1), benchmark staged cascades (R2), and adopt winners into the WaveFix
registry through proper adapters with per-case license verification (R3).

## 2. Implementation Checklist

- [x] Task C-0: branch + this feature log (this commit).
- [x] Task C-1: research workspace, license ledger, fixture manifests.
- [x] Task C-2: DNSMOS + PESQ metric providers (research venv).
- [x] Task C-3: subprocess adapter runtime (persistent stdio protocol).
- [x] Task C-4: vendor roformer code + MelBand-denoise subprocess adapter.
- [x] Task C-5: candidate acquisition wave 2 (bs-roformer-denoise, gtcrn).
- [x] Task C-6: separation adapters (demucs baseline, roformer multi-stem).
- [x] Task C-7: R1 benchmark execution + consolidated reports
  (committed `docs/reports/r1-enhance.json`, `r1-separation.json`,
  `r1-summary.md`; see `.superpowers/sdd/2026-12-08-wavefix-track-c-research/task-C-7-report.md`).
- [x] Task C-8: R2 cascade experiments + reports.
- [x] Task C-9: R3 adoption into the registry (criterion classes).
- [x] Task C-10: wrap-up verification + feature log completion.

## 3. Objective Verification Matrix

| Command | Result | Notes |
| :--- | :--- | :--- |
| `.venv/bin/python scripts/verify_pipeline.py --fast` | PASS (exit 0) | gate for every task; final run at Task C-10 |
| `pytest tests -q` | PASS (91 tests) | final full suite, Task C-10 |

### Headline outcomes (R1/R2, evidence in docs/reports/)

- Enhance R1: DFN3 baseline si_sdr 20.0149 dB (bundled), RTF 0.0884 (cuda:0);
  melband-denoise adopted `offline` (RTF 2.36-2.55, offline-only); FNF2
  benchmarked reference-only, rejected (voice-extraction semantics); gtcrn
  acquired, runner deferred (R1.1).
- Separation R1: demucs + roformer-sep adopted `offline` (roformer-sep vocals
  si_sdr up to 20.2833 dB).
- R2 cascade (melband-denoise -> dereverb-bs-roformer): +0.0021/+0.398 dB at
  ~2x RTF; dereverb stage near-identity on these fixtures; cascade not adopted
  for default pipelines.
- Licensing: research-only weights (roformer ckpts, FNF2) recorded in
  research/LICENSES.md; none bundled as defaults.

### Headline outcomes (R1/R2, evidence in docs/reports/)

- Enhance R1: DFN3 baseline si_sdr 20.0149 dB (bundled), RTF 0.0884 (cuda:0);
  melband-denoise adopted `offline` (RTF 2.36-2.55, offline-only); FNF2
  benchmarked reference-only, rejected (voice-extraction semantics); gtcrn
  acquired, runner deferred (R1.1).
- Separation R1: demucs + roformer-sep adopted `offline` (roformer-sep vocals
  si_sdr up to 20.2833 dB).
- R2 cascade (melband-denoise -> dereverb-bs-roformer): +0.0021/+0.398 dB at
  ~2x RTF — dereverb stage near-identity on these fixtures; cascade not
  adopted for default pipelines.
- Licensing: research-only weights (roformer ckpts, FNF2) recorded in
  research/LICENSES.md; none bundled as defaults.
