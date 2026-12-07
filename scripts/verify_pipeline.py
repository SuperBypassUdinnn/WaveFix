#!/usr/bin/env python3
"""verify_pipeline.py - Automated multi-stack quality verification runner for DeepFilterNet."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

failures = 0

# Directories the format gate covers. Deliberately scoped to fork-maintained
# support code during the governance adoption: the legacy upstream tree
# (DeepFilterNet/df, pyDF, pyDF-data) predates the gate and must not be
# mass-reformatted by adoption; files there get formatted as the epic touches
# them, and this list expands then. `gui/` is excluded because a full rewrite
# (planning epic 02) will replace it.
FORMAT_CHECK_PATHS = ("scripts", "tests")


def run_check(
    cmd: list[str], cwd: Path | None = None, name: str = "", env: dict[str, str] | None = None
) -> bool:
    global failures
    label = name or " ".join(cmd)
    cwd_str = str(cwd) if cwd else "."
    print(f"[*] Running {label} in {cwd_str}...", flush=True)
    try:
        res = subprocess.run(cmd, check=False, cwd=cwd, text=True, capture_output=True, env=env)
        if res.returncode != 0:
            print(f"[FAIL] {label} failed with code {res.returncode}:", file=sys.stderr)
            if res.stdout:
                print(res.stdout, file=sys.stderr)
            if res.stderr:
                print(res.stderr, file=sys.stderr)
            failures += 1
            return False
        else:
            print(f"[PASS] {label}")
            return True
    except FileNotFoundError:
        print(f"[WARN] Command {cmd[0]} not found. Skipping {label}.")
        return True


def warn_dead_code_skip(tool: str) -> None:
    print(f"[WARN] {tool} not found; install it to activate the dead-code gate.")


def report_dead_code(label: str, findings: list[str], block: bool) -> None:
    # Report dead-code findings: block (count a failure) in full mode, warn in --fast.
    global failures
    if not findings:
        print(f"[PASS] {label}")
        return
    if block:
        print(f"[FAIL] Dead-code findings in {label} (blocking):", file=sys.stderr)
        for line in findings:
            print(line, file=sys.stderr)
        failures += 1
    else:
        print(f"[WARN] Dead-code findings in {label} (warning only in --fast):")
        for line in findings:
            print(line)


def run_dead_code(
    cmd: list[str], cwd: Path | None = None, name: str = "", block: bool = False
) -> None:
    # Run a dead-code analyzer; findings block in full mode, warn in --fast.
    label = name or " ".join(cmd)
    print(f"[*] Dead-code scan: {label}...", flush=True)
    try:
        res = subprocess.run(cmd, check=False, cwd=cwd, text=True, capture_output=True)
    except FileNotFoundError:
        warn_dead_code_skip(cmd[0])
        return
    if res.returncode == 0:
        print(f"[PASS] {label}")
        return
    output = (res.stdout or "") + (res.stderr or "")
    report_dead_code(label, output.splitlines(), block)


def run_e2e_checks(root: Path, fast: bool) -> None:
    if fast:
        print("[INFO] Fast mode: skipping E2E suite.")
        return
    skip_parts = {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        ".dart_tool",
        "build",
        "dist",
    }
    ran = False

    e2e_dirs = sorted(
        p
        for pattern in ("tests/e2e", "*/tests/e2e")
        for p in root.glob(pattern)
        if p.is_dir() and not any(part in skip_parts for part in p.relative_to(root).parts)
    )
    for e2e_dir in e2e_dirs:
        has_py_tests = any(
            f.is_file() and not any(part in skip_parts for part in f.relative_to(e2e_dir).parts)
            for pattern in ("**/test_*.py", "**/*_test.py")
            for f in e2e_dir.glob(pattern)
        )
        if not has_py_tests:
            rel_e2e = e2e_dir.relative_to(root).as_posix()
            print(f"[INFO] {rel_e2e}/ has no Python tests; skipping pytest E2E run.")
            continue
        pkg_root = e2e_dir.parent.parent
        label = "e2e pytest"
        if pkg_root != root:
            label = f"e2e pytest ({pkg_root})"
        run_check(
            [sys.executable, "-m", "pytest", "tests/e2e", "-q"],
            cwd=pkg_root,
            name=label,
        )
        ran = True

    pw_configs = sorted(
        p
        for pattern in ("playwright.config.*", "*/playwright.config.*")
        for p in root.glob(pattern)
        if p.is_file() and not any(part in skip_parts for part in p.relative_to(root).parts)
    )
    seen_pw_dirs: set[Path] = set()
    for cfg in pw_configs:
        pkg_root = cfg.parent
        if pkg_root in seen_pw_dirs:
            continue
        seen_pw_dirs.add(pkg_root)
        label = "e2e playwright"
        if pkg_root != root:
            label = f"e2e playwright ({pkg_root})"
        run_check(["npx", "playwright", "test"], cwd=pkg_root, name=label)
        ran = True

    e2e_script = root / "scripts" / "e2e_test.sh"
    if e2e_script.is_file():
        run_check(["bash", "scripts/e2e_test.sh"], cwd=root, name="e2e script")
        ran = True

    if not ran:
        print("[INFO] No E2E suite detected; skipping.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated quality verification pipeline.")
    parser.add_argument(
        "--fast", action="store_true", help="Fast iteration mode (skips heavy suites)"
    )
    parser.add_argument("--skip-vuln", action="store_true", help="Skip vulnerability scanning")
    args = parser.parse_args()
    fast_mode = args.fast

    # Python checks
    if shutil.which("ruff"):
        run_check(["ruff", "check", "."], name="ruff check")
        run_check(
            ["ruff", "format", "--check", *FORMAT_CHECK_PATHS],
            name=f"ruff format ({', '.join(FORMAT_CHECK_PATHS)})",
        )
    unit_py_tests = [
        p
        for pattern in ("**/test_*.py", "**/*_test.py")
        for p in Path(".").glob(pattern)
        if not any(
            part in {".git", ".venv", "venv", "node_modules", ".worktrees", "worktrees"}
            for part in p.parts
        )
        and not any(p.parts[i : i + 2] == ("tests", "e2e") for i in range(len(p.parts) - 1))
    ]
    if shutil.which("pytest") and unit_py_tests:
        # Scoped to the fork-maintained tests/ suite. The upstream eval tests
        # under DeepFilterNet/ need an installed `df` package plus heavy eval
        # dependencies (matplotlib, pesq, ...); they run through CI's
        # test_df.yml workflow and manual PYTHONPATH runs, not this fast gate.
        pytest_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "-q",
            "--ignore=tests/e2e",
            "--ignore-glob=*/tests/e2e",
        ]
        if fast_mode:
            pytest_cmd.extend(["-m", "not slow"])
        # The repo's `df` package lives in DeepFilterNet/ (see SETUP.md); tests
        # import it directly, so the suite needs that dir on PYTHONPATH.
        pytest_env = {
            **os.environ,
            "PYTHONPATH": (
                f"{Path('DeepFilterNet').resolve()}"
                f"{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            ),
        }
        run_check(pytest_cmd, name="pytest", env=pytest_env)

    # Python dead-code gate (vulture; whitelist false positives in a whitelist.py
    # passed as an extra argument, or --exclude patterns, with rationale comments)
    if shutil.which("vulture"):
        run_dead_code(
            [
                "vulture",
                "--exclude",
                "*venv*,*build*,*dist*,*node_modules*,*worktrees*",
                ".",
            ],
            name="vulture dead-code",
            block=not fast_mode,
        )
    else:
        warn_dead_code_skip("vulture")

    # Rust checks (fmt gates both tiers; clippy -D warnings is the dead-code
    # gate in full mode, build warnings are advisory in fast mode).
    # Coverage boundary: dead_code never fires for pub items in a library
    # crate (external API is alive by definition); it catches unused private
    # items and all other lint warnings.
    # PYO3_PYTHON pins the pyo3 extension build (pyDF) to the interpreter
    # running this pipeline; without it pyo3 may probe a system Python that is
    # newer than its supported maximum (e.g. 3.14 vs PyO3 0.20 max 3.12).
    cargo_env = {**os.environ, "PYO3_PYTHON": sys.executable}
    if shutil.which("cargo"):
        run_check(
            ["cargo", "fmt", "--all", "--", "--check"],
            name="cargo fmt",
        )
        if not fast_mode:
            run_dead_code(
                [
                    "cargo",
                    "clippy",
                    "--all-targets",
                    "--all-features",
                    "--",
                    "-D",
                    "warnings",
                ],
                name="cargo clippy (-D warnings)",
                block=True,
                env=cargo_env,
            )
            run_check(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--all-targets",
                    "--workspace",
                    "--exclude",
                    "DeepFilterDataLoader",
                ],
                name="cargo test",
                env=cargo_env,
            )
        else:
            # DeepFilterDataLoader (pyDF-data) is excluded: its hdf5-sys build
            # script panics against the system HDF5 2.3.0 on this machine, and
            # the dataloader is optional for inference. Revisit when the crate
            # supports newer HDF5 or a vendored static build is wired.
            run_check(
                ["cargo", "build", "--locked", "--workspace", "--exclude", "DeepFilterDataLoader"],
                name="cargo build",
                env=cargo_env,
            )
    else:
        warn_dead_code_skip("cargo")

    # Documentation consistency gate
    doc_check = Path("scripts/doc_drift_check.py")
    if doc_check.exists():
        run_check([sys.executable, str(doc_check), "--check"], name="doc drift check")
    else:
        print("[WARN] scripts/doc_drift_check.py not found. Skipping documentation drift gate.")

    # End-to-end verification gate
    run_e2e_checks(Path("."), fast_mode)

    if failures > 0:
        print(f"\nVerification FAILED with {failures} error(s).", file=sys.stderr)
        return 1
    print("\nAll verification checks PASSED successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
