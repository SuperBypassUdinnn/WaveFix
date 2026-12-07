# DeepFilterNet Planning Roadmap

## 1. Executive Summary

This directory holds the technical plans for this DeepFilterNet fork. The
immediate work is governance adoption (Plan 01), followed by a large
customization epic that is currently in brainstorming: a dual-mode product
(modern GUI for users, agent-facing CLI for fast inference and integration),
native inference features (chunking, GPU-first/CPU-fallback device modes), and
research into additional open-source models that outperform the bundled
DeepFilterNet3 baseline.

---

## 2. Plan Catalog & Execution Sequence

```mermaid
graph TD
    P1["01: Governance & Verification Baseline"] --> P2["02: Dual-Mode GUI/CLI, Native Features, Model Research (brainstorming)"]
```

| Plan | Document | Status | Core Objective |
| :--- | :--- | :--- | :--- |
| **01** | [`01-architecture-mvp.md`](./01-architecture-mvp.md) | In Progress | Adopt project-scaffold governance, verification pipeline, hooks, and CI gate. |
| **02** | [`../docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md`](../docs/superpowers/specs/2026-12-06-wavefix-hardfork-design.md) | In Progress (sub-project A complete; B and C pending) | WaveFix hard fork: identity, ModelAdapter/registry, `wavefix` CLI, WaveFix Studio, research track. |

---

## 3. Definition of Done (repo-wide)

1. **Automated Quality Verification**: `python3 scripts/verify_pipeline.py`
   passes; zero blocking lint or dead-code findings; backlog parity and doc
   drift gates green.
2. **Governance**: `project-scaffold audit .` reports zero FAIL.
3. **Behavioral changes**: verified with co-evolved unit and E2E tests; for
   enhance-pipeline changes, record RT factor and SNR/SI-SDR deltas against the
   `assets/noisy_snr0.wav` baseline so audio quality regressions are visible.
4. **Secrets**: never committed; model weights stay in `models/` or the appdirs
   cache, never in git LFS-by-accident.

---

## 4. Planning Lifecycle & Archiving Governance

### Hybrid Planning Hierarchy

- **Epic & Architectural Roadmaps (`.planning/`)**: high-level technical
  specifications and cross-cutting plans (`NN-name.md`).
- **Feature Execution Logs (`docs/backlog/features/`)**: task-level logs
  (`F-XXX-name.md`) tied to specific issues, linking to parent plans in
  `.planning/`.

### Plan Lifecycle Statuses

1. `Draft`: architectural exploration or planning alignment in progress.
2. `Backlog`: approved plan awaiting implementation priority.
3. `In Progress`: active development under feature branches.
4. `Merged`: all child work merged; retained in root `.planning/` until release.
5. `Archived`: moved to `.planning/archive/<version>/` upon milestone release.
