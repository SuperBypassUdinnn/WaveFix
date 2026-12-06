# Coding Standards — DeepFilterNet

Canonical repository coding standards evaluated during the `code-review` **Standards** axis and human code review.

- **Mode**: `monorepo`
- **Active Stacks**: `rust, python`

## Scope and Non-Duplication Rule

- Reserve this document for **judgement calls**, cross-file consistency, architectural conventions, and explicit overrides that automated tools cannot verify.
- Do **not** duplicate mechanical formatting, import-order, or syntax rules already enforced by `scripts/verify_pipeline.py` and stack linters. If a recurring mistake can be caught deterministically, add a linter rule or CI check instead of prose here.

## Cross-Stack Standards

### 1. Naming and Intent
- Name functions, types, modules, and error codes after the domain concept they represent.
- Avoid vague catch-all names (`util`, `helper`, `misc`, `common`, `data`) when a specific responsibility exists.

### 2. Module Boundaries and Dependencies
- Respect the domain boundaries in `docs/ARCHITECTURE.md` and `.agents/rules/architecture.md`.
- Keep transport/UI layers decoupled from core domain logic and persistence implementations.

### 3. Error Handling and Observability
- Handle errors explicitly with actionable context; never swallow errors silently.
- Emit structured, machine-readable error codes (`ERR_...`) at API boundaries and keep secrets and PII out of logs and error messages.

### 4. Testing Expectations
- Cover happy paths, boundary/error paths, and bug regressions for behavioral changes.
- Keep unit tests deterministic and isolated; assert observable behavior rather than private implementation details.

### 5. Change Discipline and Scope
- Keep changes surgical and scoped to the task; avoid speculative abstractions (KISS/YAGNI).
- Do not mix unrelated formatting sweeps or refactors into feature or bugfix commits.

### 6. Single Source of Truth for Critical Calculations
- DSP math that more than one component needs (STFT framing and delay compensation, ERB band mapping, chunk boundaries, loudness measurement) lives in one tested canonical implementation: `libDF` for Rust, `df`/`libdf` for Python consumers.
- A duplicate inline copy of such math anywhere else (GUI, CLI, scripts) is a blocking Standards-axis finding: extract and invoke the canonical implementation instead. The function that runs must be the one that is tested.

## Stack-Specific Standards

### Rust

- Model fallibility with Result and the ? operator; unwrap and expect are for tests and prototypes only, never library paths.
- Make invalid states unrepresentable: prefer enums, newtypes, and borrows the compiler can check over runtime checks.
- Keep unsafe blocks minimal, documented, and confined to audited modules; every unsafe block carries a safety comment.
- Accept Cow, str, and slice parameters over owned types; return owned data and let callers decide lifetimes.

### Python

- Annotate public functions, methods, and boundary data structures with explicit types.
- Use `pathlib.Path` for filesystem paths instead of string concatenation or hardcoded `/` separators.
- Raise and catch specific exception types with actionable context; never use bare `except:` or swallow errors silently.
- Avoid mutable default arguments and hidden module-level state; inject external dependencies for deterministic testing.

## Fowler Smell Baseline Overrides

`code-review` applies a Fowler code-smell baseline heuristic by default. Document deliberate repository patterns here when a smell warning should be suppressed:

| Smell | Permitted Context / Rationale |
| :--- | :--- |
| *(none yet)* | Add explicit overrides as architecture decisions require them. |
