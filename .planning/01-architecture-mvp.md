# Plan 01: Repository Governance & Verification Baseline

- **Status**: In Progress (applied, not yet committed)
- **Parent**: `.planning/README.md` (roadmap)
- **Origin**: User-directed adoption of the project-scaffold governance blueprint.

## 1. Objective

Adopt the project-scaffold governance layer for this fork so that the upcoming
large customizations (dual-mode GUI/CLI, native inference features, model
research) run behind objective quality gates from the first commit.

## 2. Scope

- `AGENTS.md`, `CODING_STANDARDS.md`, `opencode.jsonc`, `VERSION`
- `.agents/rules/` and `.agents/skills/` (code-review, feature-dev-workflow)
- `.planning/` catalog and this plan; `docs/backlog/features/F-001-setup.md`
- `docs/ARCHITECTURE.md`, `docs/README.md`, `docs/contracts/doc-contracts.json`,
  `docs/api/openapi.yaml` (reserved contract surface)
- `scripts/verify_pipeline.py`, `scripts/doc_drift_check.py`,
  `scripts/sync_backlog_status.py`, `scripts/install_git_hooks.sh`
- `.githooks/pre-commit`, `.github/workflows/ci.yml`, `.github/CODEOWNERS`,
  `.github/pull_request_template.md`

## 3. Acceptance Criteria

- [x] `project-scaffold audit .` reports zero FAIL (remaining WARNs documented in F-001).
- [x] `python3 scripts/verify_pipeline.py --fast` passes.
- [x] Git hooks installed (`core.hooksPath = .githooks`).
- [x] Upstream core code (`libDF`, `DeepFilterNet/df`, `pyDF*`) is neither
      reformatted nor restructured by this adoption; only fork-maintained
      support code (`scripts/`, `tests/`) was formatted, plus one unused import
      fix.

## 3a. Known Limitations

Full-mode pipeline (blocking vulture, clippy, cargo test, E2E) is deferred to
epic 02: vulture needs a curated whitelist for ~75 upstream findings, and the
managed test environments do not exist yet. See F-001 section 4.

## 4. Out of Scope

GUI rewrite, native inference features (chunking, device modes), and model
research. These form the next epic and are pending a brainstorming spec
(Plan 02).
