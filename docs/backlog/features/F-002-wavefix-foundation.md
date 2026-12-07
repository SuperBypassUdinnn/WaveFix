# Feature Log: F-002 WaveFix Foundation (Sub-project A)

- **Parent Plan**: [`.planning/README.md`](../../../.planning/README.md) (Plan 02 umbrella)
- **Spec**: [`docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md`](../../superpowers/specs/2026-12-06-wavefix-hardfork-design.md)
- **Implementation Plan**: [`docs/superpowers/plans/2026-12-07-wavefix-foundation-subproject-a.md`](../../superpowers/plans/2026-12-07-wavefix-foundation-subproject-a.md)
- **Status**: Merged (sub-project A scope complete)
- **Author**: AI Agent (OpenCode), user-directed; executed via subagent-driven development

## 1. Problem Statement & Scope

Build the WaveFix foundation (spec phases A0-A3): identity surface (done during
the rebrand), `ModelAdapter` protocol + registry, the `wavefix` CLI (JSON-lines
protocol, device auto/fallback, ffmpeg I/O, file-level chunking, batch +
sidecar metrics, `models` subcommands), and the evaluation harness v1 with a
committed DFN3 baseline report.

## 2. Implementation Checklist

- [x] Identity surface (Tasks 1-3): VERSION 0.1.0 + CHANGELOG, README rebrand, WaveFix cache dir with legacy fallback — landed via rebrand commits before SDD execution.
- [x] Task 0: branch + this feature log (this commit).
- [x] Task 4: CI test dependencies (+ workflow_dispatch, cargo --locked).
- [x] Task 5: ModelAdapter protocol.
- [x] Task 6: DeepFilterNet3 adapter with regression equality test.
- [x] Task 7: chunker port + registry with cache fallback.
- [x] Task 8: device resolution.
- [x] Task 9: ffmpeg I/O helpers.
- [x] Task 10: CLI core (enhance, JSON-lines, device, exit codes).
- [x] Task 11: chunk progress + SIGINT cancellation.
- [x] Task 12: batch, manifest, sidecars.
- [x] Task 13: `models` subcommands + `wavefix` entry point.
- [x] Task 14: metrics module.
- [x] Task 15: fixture loader + `bench` + baseline report.
- [x] Task 16: wrap-up verification + feature log completion.

## 3. Objective Verification Matrix

| Command | Result | Notes |
| :--- | :--- | :--- |
| `pytest tests -q` | PASS (63 tests) | final full suite, Task 16 |
| `.venv/bin/python scripts/verify_pipeline.py --fast` | PASS (exit 0) | gate for every task; final run at Task 16 |
| `wavefix bench` (DFN3, auto, bundled assets) | si_sdr 20.0149 dB, RTF 0.1308, duration 10.5956 s, device cuda:0 | committed at docs/reports/bench-dfn3-bundled.json |

### E2E smoke evidence (Task 16, real runs)

- Single file wav: `result_final` with sidecar, exit 0 (Task 10 smoke).
- FLAC input via ffmpeg boundary: enhanced WAV + sidecar written, RTF 0.0192.
- Batch `--input-dir` (2 files): 2 `result_final` events, per-file sidecars.
- `models list`: one line per registered model.
- Cancel path: covered by `tests/test_cli_cancel.py` (exit 5, ERR_CANCELLED, no output/sidecar).
- Remote CI: NOT PERFORMED — GitHub Actions dormant post-transfer (needs Actions-tab wake or workflow_dispatch run).
