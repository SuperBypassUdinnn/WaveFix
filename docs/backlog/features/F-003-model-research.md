# Feature Log: F-003 Model Research (Track C)

- **Parent Plan**: [`.planning/README.md`](../../../.planning/README.md) (Plan 02 umbrella)
- **Spec**: [`docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md`](../../superpowers/specs/2026-12-06-wavefix-hardfork-design.md) (sections 5.3, 6, 9)
- **Implementation Plan**: [`docs/superpowers/plans/2026-12-08-wavefix-track-c-research.md`](../../superpowers/plans/2026-12-08-wavefix-track-c-research.md)
- **Status**: In Progress
- **Author**: AI Agent (OpenCode), user-directed; executed via subagent-driven development

## 1. Problem Statement & Scope

Run the model research track end to end (spec phases C1-C3): benchmark
open-source candidates against the DeepFilterNet3 baseline on shared fixtures
(R1), benchmark staged cascades (R2), and adopt winners into the WaveFix
registry through proper adapters with per-case license verification (R3).

## 2. Implementation Checklist

- [ ] Task C-0: branch + this feature log (this commit).
- [ ] Task C-1: research workspace, license ledger, fixture manifests.
- [ ] Task C-2: DNSMOS + PESQ metric providers (research venv).
- [ ] Task C-3: subprocess adapter runtime (persistent stdio protocol).
- [ ] Task C-4: vendor roformer code + MelBand-denoise subprocess adapter.
- [ ] Task C-5: candidate acquisition wave 2 (bs-roformer-denoise, gtcrn).
- [ ] Task C-6: separation adapters (demucs baseline, roformer multi-stem).
- [x] Task C-7: R1 benchmark execution + consolidated reports
  (committed `docs/reports/r1-enhance.json`, `r1-separation.json`,
  `r1-summary.md`; see `.superpowers/sdd/2026-12-08-wavefix-track-c-research/task-C-7-report.md`).
- [ ] Task C-8: R2 cascade experiments + reports.
- [ ] Task C-9: R3 adoption into the registry (criterion classes).
- [ ] Task C-10: wrap-up verification + feature log completion.

## 3. Objective Verification Matrix

| Command | Result | Notes |
| :--- | :--- | :--- |
| `.venv/bin/python scripts/verify_pipeline.py --fast` | PASS (baseline) | gate for every task |
| `pytest tests -q` | PASS (baseline, 64 tests) | recorded at Task C-0 |
