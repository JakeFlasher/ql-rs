#!/usr/bin/env python3
"""Read-only correctness gates; --full adds release/parity and requires cargo-deny.

Report publication is explicit: scripts/sync_benchmarks.py --execute.
--clean asserts Git status; it never removes or repairs files.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from local_dependencies import verify as verify_local_dependencies

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], *, quiet: bool = False) -> None:
    print("+", " ".join(command), flush=True)
    env = os.environ.copy()
    env.pop("QL_WRITE_BENCH_REPORT", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL if quiet else None)


def require_no_duplicate_dependencies() -> None:
    result = subprocess.run(["cargo", "tree", "--locked", "-d", "-e", "normal"], cwd=ROOT, check=True, capture_output=True, text=True)
    if result.stdout.strip():
        raise SystemExit("duplicate normal dependencies detected:\n" + result.stdout)


def require_clean() -> None:
    status = subprocess.run(["git", "--no-optional-locks", "status", "--short"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if status:
        raise SystemExit("verification completed but the worktree is not clean:\n" + status)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also run release tests, parity benchmarks and terminal smoke; require cargo-deny")
    parser.add_argument("--clean", action="store_true", help="assert a clean Git worktree after checks")
    args = parser.parse_args(argv)
    try:
        verify_local_dependencies(ROOT)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"local dependency verification failed: {error}") from error
    deny = shutil.which("cargo-deny")
    if args.full and not deny:
        raise SystemExit("--full requires cargo-deny; install the version documented in CI")
    run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"])
    run(["bash", "-n", "scripts/restore_local_dependencies.sh"])
    run(["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"], quiet=True)
    require_no_duplicate_dependencies()
    run(["cargo", "fmt", "--all", "--", "--check"])
    run(["cargo", "test", "--workspace", "--locked", "--quiet"])
    run(["cargo", "clippy", "--workspace", "--all-targets", "--all-features", "--locked", "--", "-D", "warnings"])
    run(["env", "RUSTDOCFLAGS=-D warnings", "cargo", "doc", "--workspace", "--no-deps", "--locked"])
    run([sys.executable, "-B", "scripts/sync_benchmarks.py", "--check"])
    if deny:
        run(["cargo", "deny", "--workspace", "--locked", "check", "--hide-inclusion-graph", "all"])
    else:
        print("SKIP cargo-deny: lighter local verification only; --full and CI require it")
    if args.full:
        run(["cargo", "test", "--workspace", "--release", "--locked", "--no-fail-fast"])
        run(["cargo", "run", "-p", "ql-benches", "--release", "--locked", "--", "--scale", "1"])
        run(["cargo", "run", "-p", "ql-terminal", "--release", "--locked", "--", "--frames", "1", "--plain"])
    if args.clean:
        require_clean()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
