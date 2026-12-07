# Architecture & Coding Rules — DeepFilterNet

Canonical system rules for code quality, architectural consistency, and agent discipline.

- **Mode**: `monorepo`
- **Active Stacks**: `rust, python`
- **Database**: `none`
- **Infrastructure**: `none`

---

## 1. Karpathy Behavioral Invariants (MANDATORY)

Every AI worker and human contributor must adhere to these 4 principles:
1. **Think Before Coding**: Explicitly surface assumptions, inspect the codebase before asking questions, and state trade-offs.
2. **Simplicity First (KISS & YAGNI)**: Implement the minimum code that solves the problem. Never introduce speculative abstractions, unrequested features, or unnecessary indirection.
3. **Surgical Changes**: Restrict code edits strictly to target symbols. Never modify adjacent lines, reformat untouched code, or refactor unrelated files.
4. **Goal-Driven Execution**: Define objective verification commands before applying changes and iterate until all checks pass.

---

## 2. File Hygiene & Architecture Headers

1. **Top-of-File Architecture Header**: Every non-trivial source file must begin with an architectural header comment detailing:
   - `Purpose`: Why the file exists and its primary responsibility.
   - `Data & Logic Flow`: High-level summary of inputs, processing pipeline, and outputs.
   - `Key Components`: Primary structs, classes, handlers, or services.
2. **Visual Breathing Room**: Maintain 2 blank lines between major functions, classes, structs, endpoint handlers, and distinct logic sections.

---

## 3. Contract-First Development

1. **Command & Config Contracts**: The CLI surface (`DeepFilterNet/df/enhance.py`, `deep-filter`) and the model `config.ini` schema are the repository's public contracts. A change to flags, exit codes, output naming, or config keys updates the governing doc (`docs/ARCHITECTURE.md`, `docs/api/`) in the same commit. `docs/api/openapi.yaml` is reserved for the planned agent-facing service contracts.
2. **No Persistence Without an ADR**: This repository has no database. Introducing any persistence layer requires an ADR in `docs/decisions/` first.
3. **Machine-Readable Errors**: CLI and library boundaries report failures through exit codes plus structured stderr diagnostics (stable `ERR_...`-style prefixes where applicable); never rely on stdout prose for error branching.

---

## 4. Entrypoint Decomposition & Interface Seams

1. **Thin Entrypoint**: CLI entrypoints (`run()` in `df/enhance.py`, Rust binaries) stay thin: argument parsing, one wiring call into the pipeline, and process exit handling. Feature wiring (model load, device selection, chunking) is constructed exactly once and passed through.
2. **Interface Seams**: Every external integration that can vary at runtime (compute device: GPU-first with CPU fallback; model backend: PyTorch vs ONNX/tract; audio I/O backend) is consumed through a factory/selector function; backend selection lives inside that selector, never as inline `switch`/`if` blocks sprinkled through call sites.
