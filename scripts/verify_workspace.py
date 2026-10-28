#!/usr/bin/env python3
"""Run the small, high-signal verification gates for the ql-rs workspace.

The default path intentionally avoids the long release test and benchmark
workloads.  Use ``--full`` for the release gate used before a tagged commit.
No source or generated report is modified by the fast checks.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PINNED_LOCAL_REPOS = {
    "implied-vol": "c0ecb7c45d144ccebf5b411fef6568030cebd04a",
    "volsurf": "d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee",
}


def run(command: list[str], *, quiet: bool = False) -> None:
    print("+", " ".join(command))
    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL if quiet else None,
    )


def require_local_inputs() -> None:
    missing = [
        ROOT / "repos" / name
        for name in PINNED_LOCAL_REPOS
        if not (ROOT / "repos" / name / "Cargo.toml").is_file()
    ]
    if missing:
        names = ", ".join(str(path.relative_to(ROOT)) for path in missing)
        raise SystemExit(
            "missing ignored path dependencies: "
            f"{names}. Restore the pinned local research dependencies before building."
        )
    for name, revision in PINNED_LOCAL_REPOS.items():
        path = ROOT / "repos" / name
        try:
            actual = subprocess.run(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"{path.relative_to(ROOT)} is not a usable git checkout") from exc
        if actual != revision:
            raise SystemExit(
                f"{path.relative_to(ROOT)} is at {actual}, expected pinned commit {revision}; "
                "run scripts/restore_local_dependencies.sh"
            )
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--short", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise SystemExit(
                f"{path.relative_to(ROOT)} has tracked modifications; restore the pinned checkout"
            )


def require_no_duplicate_dependencies() -> None:
    """Keep the lockfile's dependency graph free of duplicate normal crates.

    This is intentionally separate from cargo-deny: cargo-deny reports the
    policy view, while `cargo tree -d` is the direct graph invariant that
    protects compile time and proc-macro consistency. Platform-specific
    duplicates are outside the default workspace target and are not hidden by
    this check.
    """
    result = subprocess.run(
        ["cargo", "tree", "-d", "-e", "normal"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        raise SystemExit(
            "duplicate normal dependencies detected; inspect `cargo tree -d -e normal`\n"
            + result.stdout
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run all-features clippy, release tests, and the scale-1 benchmark sync",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="require a clean git worktree after all checks",
    )
    args = parser.parse_args()
    if args.full and args.clean:
        parser.error(
            "--clean cannot be combined with --full: the full benchmark sync intentionally "
            "updates generated reports"
        )

    require_local_inputs()
    run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"],
        quiet=True,
    )
    require_no_duplicate_dependencies()
    run(["cargo", "fmt", "--all", "--", "--check"])
    run(["cargo", "check", "--workspace", "--all-targets"])
    run(["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"])
    run(["env", "RUSTDOCFLAGS=-D warnings", "cargo", "doc", "--workspace", "--no-deps"])

    if shutil.which("cargo-deny"):
        run(["cargo", "deny", "--workspace", "check", "--hide-inclusion-graph", "all"])
    else:
        print("SKIP cargo-deny: install cargo-deny to run deny.toml policy checks")

    if args.full:
        run([
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ])
        run(["cargo", "test", "--workspace", "--release", "--no-fail-fast"])
        run([sys.executable, "scripts/sync_benchmarks.py", "--execute", "--scale", "1"])

    if args.clean:
        status = subprocess.run(
            ["git", "status", "--short"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        if status:
            print(status, file=sys.stderr)
            raise SystemExit("verification completed but the worktree is not clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
