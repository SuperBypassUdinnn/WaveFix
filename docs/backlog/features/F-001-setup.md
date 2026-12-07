# Feature Log: F-001 Repository Governance & Scaffolding Adoption

- **Parent Plan**: [`.planning/01-architecture-mvp.md`](../../../.planning/01-architecture-mvp.md)
- **Target Issue**: none (local governance adoption on this fork; no tracker issue)
- **Status**: In Progress
- **Author**: AI Agent (OpenCode), user-directed

## 1. Problem Statement & Scope

This fork previously had no agent governance layer: no `AGENTS.md`, no coding
standards document, no verification pipeline, no planning hierarchy. Large
upcoming customizations (dual-mode GUI/CLI, native inference features, model
research) need objective gates before implementation starts. Scope: apply the
project-scaffold blueprint, adapted surgically to the existing Rust/Python
monorepo layout without reformatting or moving upstream code.

## 2. Implementation Checklist

- [x] `project-scaffold init` (monorepo, rust+python, no db/infra); generated
      skeleton dirs `native-rust/`, `backend-python/` removed as unused.
- [x] Generated template content adapted to repo reality: real component
      topology in `docs/ARCHITECTURE.md`, contract map pointing at actual source
      dirs, honest reserved `docs/api/openapi.yaml`, VERSION aligned to 0.5.7,
      CODEOWNERS set to the fork owner, CI gate scoped to avoid duplicating the
      existing `rust_lint.yml` / `python_lint.yml` / `test_df.yml` matrices.
- [x] `scripts/verify_pipeline.py` pytest invocation switched to
      `sys.executable -m pytest` so the gate runs inside the project venv.
- [x] Pipeline environment pins: `PYO3_PYTHON` (pyo3 0.20 rejects the system
      Python 3.14; the venv runs 3.11), `PYTHONPATH=DeepFilterNet` for pytest
      (the `df` package lives in that dir), `cargo build --exclude
      DeepFilterDataLoader` (hdf5-sys panics on system HDF5 2.3.0), pytest and
      vulture scoped away from `.worktrees/`.
- [x] Lint baseline pinned in root `pyproject.toml` (`[tool.ruff]` select
      E4/E7/E9/F) so the gate is deterministic regardless of ruff defaults; the
      format gate is scoped to `scripts/` + `tests/` (fork-maintained support
      code) and one unused import fixed, with no mass reformat of the upstream
      core tree (`libDF`, `DeepFilterNet/df`, `pyDF*`).
- [x] Git hooks installed (`core.hooksPath = .githooks`).
- [x] `python3 scripts/verify_pipeline.py --fast` passes (exit 0).
- [x] `project-scaffold audit .` zero FAIL (see matrix).

## 3. Objective Verification Matrix

| Command | Result | Notes |
| :--- | :--- | :--- |
| `project-scaffold audit .` (before) | FAIL | 6 FAIL / 14 WARN baseline |
| `project-scaffold audit .` (after) | PASS | 0 FAIL; remaining WARNs documented below |
| `python3 scripts/verify_pipeline.py --fast` | PASS | ruff, ruff format (scripts+tests), pytest (tests/), cargo fmt, cargo build, doc drift all green |

## 4. Known Limitations / Follow-ups

- Full-mode `verify_pipeline.py` is not yet green: vulture reports ~75 upstream
  findings (60% confidence, mostly model-config attributes) that need a curated
  `whitelist.py`, and `cargo clippy --all-features` / `cargo test` have not been
  exercised locally. Curation lands with epic 02 alongside the code it touches.
- GitHub rulesets for `main` / `release/*` / `hotfix/*` (Tier R) still need
  manual configuration in the repository settings; the audit reports this as a
  WARN.
