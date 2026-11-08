#!/usr/bin/env python3
"""Run the high-signal verification gates for the ql-rs workspace.

The default path runs formatting, the quiet workspace test suite, clippy,
documentation, and policy checks.  Use --full for the additional release
test and benchmark-sync workload.  No source or generated report is modified
by the default checks.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PINNED_LOCAL_REPOS = {
    "implied-vol": "c0ecb7c45d144ccebf5b411fef6568030cebd04a",
    "volsurf": "d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee",
}


def run(command: list[str], *, quiet: bool = False) -> None:
    print("+", " ".join(command), flush=True)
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


def require_architectural_invariants() -> None:
    """Fail fast on the workspace-wide structural contracts.

    These checks are intentionally built into the verifier rather than left to
    an external grep script: they run before any expensive cargo command and
    keep accidental hashing, source sprawl, lint suppressions, and registry
    drift from re-entering the tree.
    """
    require_repository_hygiene()
    source_files = sorted((ROOT / "crates").rglob("*.rs"))
    forbidden = (
        "HashMap",
        "HashSet",
        "std::hash",
        "core::hash",
        "Hasher",
        "DefaultHasher",
        "BuildHasher",
        "RandomState",
        "FxHash",
        "AHash",
        "SipHash",
        "fnv",
        "FNV_",
        "include!(",
        "#[path =",
        # Match lint names directly so multi-line and comma-combined
        # `allow(...)` attributes cannot bypass this gate.
        "unused_imports",
        "clippy::assign_op_pattern",
        "clippy::needless_range_loop",
    )
    violations: list[str] = []
    for path in source_files:
        text = path.read_text(encoding="utf-8")
        # Derive/impl checks operate on comment-stripped source so a prose
        # example cannot masquerade as an implementation (or hide a
        # multi-line derive behind a comment boundary).
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL)
        relative = path.relative_to(ROOT)
        for token in forbidden:
            if token in text:
                violations.append(f"{relative}: forbidden token {token!r}")
        # Hash derives/impls can be split over lines and are therefore checked
        # with whitespace-tolerant expressions rather than a literal token.
        if re.search(r"#\s*\[\s*derive\s*\([^)]*\bHash\b[^)]*\)\s*\]", code, re.DOTALL):
            violations.append(f"{relative}: forbidden Hash derive")
        if re.search(r"\bimpl\b[^{;]*\bHash\b\s+for\b", code, re.DOTALL):
            violations.append(f"{relative}: forbidden Hash impl")
        if re.search(r"\b__\w*_module_\w*\b", text):
            violations.append(f"{relative}: sidecar module identifier")
        if re.search(r"\buse\s+ql_[a-z0-9_]+\s+as\s+_;", text):
            violations.append(f"{relative}: dummy ql_* crate import")
        if "src" in relative.parts and re.search(r"#\s*\[\s*test\s*\]", text):
            violations.append(f"{relative}: #[test] is forbidden under crate src/")

    for src in sorted((ROOT / "crates").glob("*/src")):
        for directory in src.rglob("*"):
            if directory.is_dir():
                violations.append(
                    f"{directory.relative_to(ROOT)}: nested source directory"
                )
    if violations:
        raise SystemExit("architectural invariant failure:\n" + "\n".join(violations))

    # Keep Cargo's test graph to one integration executable per crate.  Any
    # library or executable unit-test harness is redundant and recompiles the
    # same target during every workspace test run.
    crate_dirs = sorted(path for path in (ROOT / "crates").iterdir() if path.is_dir())
    required_crates = {"ccb"}
    present_crates = {path.name for path in crate_dirs}
    missing_required = sorted(required_crates - present_crates)
    if missing_required:
        violations.append(
            "workspace: required CB crate(s) missing: " + ", ".join(missing_required)
        )
    integration_roots = 0
    for crate_dir in crate_dirs:
        manifest_path = crate_dir / "Cargo.toml"
        if not manifest_path.is_file():
            violations.append(f"{crate_dir.relative_to(ROOT)}: missing Cargo.toml")
            continue
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        lib = manifest.get("lib")
        if not isinstance(lib, dict) or lib.get("test") is not False:
            violations.append(f"{manifest_path.relative_to(ROOT)}: [lib] must set test = false")
        binaries = manifest.get("bin", [])
        if isinstance(binaries, dict):
            binaries = [binaries]
        for binary in binaries:
            if binary.get("test") is not False:
                violations.append(
                    f"{manifest_path.relative_to(ROOT)}: binary {binary.get('name')!r} "
                    "must set test = false"
                )
        has_binary_sources = (crate_dir / "src" / "main.rs").is_file() or (
            crate_dir / "src" / "bin"
        ).is_dir()
        if has_binary_sources:
            expected_bins: list[str] = []
            if (crate_dir / "src" / "main.rs").is_file():
                expected_bins.append(crate_dir.name)
            bin_dir = crate_dir / "src" / "bin"
            if bin_dir.is_dir():
                expected_bins.extend(path.stem for path in bin_dir.glob("*.rs"))
            declared_by_name = {
                entry.get("name"): entry
                for entry in binaries
                if isinstance(entry, dict) and entry.get("name")
            }
            for name in expected_bins:
                entry = declared_by_name.get(name)
                if entry is None or entry.get("test") is not False:
                    violations.append(
                        f"{manifest_path.relative_to(ROOT)}: binary {name!r} must set test = false"
                    )
        tests_dir = crate_dir / "tests"
        roots = sorted(tests_dir.glob("*.rs")) if tests_dir.is_dir() else []
        if len(roots) != 1:
            violations.append(
                f"{tests_dir.relative_to(ROOT)}: expected exactly one integration-test root, found {len(roots)}"
            )
        else:
            integration_roots += 1
            expected_name = f"{crate_dir.name.removeprefix('ql-').replace('-', '_')}_suite.rs"
            if roots[0].name != expected_name:
                violations.append(
                    f"{tests_dir.relative_to(ROOT)}: expected canonical {expected_name!r}, "
                    f"found {roots[0].name!r}"
                )
    if integration_roots != len(crate_dirs):
        violations.append(
            f"workspace: expected one integration-test root for each of {len(crate_dirs)} crates"
        )
    if violations:
        raise SystemExit("architectural invariant failure:\n" + "\n".join(violations))

    # Every source file must belong to the Rust module graph.  Sidecar files
    # that happen to compile only through include!/path tricks are forbidden:
    # they make rustdoc, tooling, and ownership boundaries non-deterministic.
    for crate_dir in sorted((ROOT / "crates").iterdir()):
        src = crate_dir / "src"
        if not src.is_dir():
            continue
        declared: set[str] = set()
        for source in src.rglob("*.rs"):
            text = source.read_text(encoding="utf-8")
            declared.update(re.findall(r"\bmod\s+([A-Za-z_]\w*)\s*;", text))
        for source in src.rglob("*.rs"):
            relative = source.relative_to(src)
            if relative.name in {"lib.rs", "main.rs"} or "bin" in relative.parts:
                continue
            if source.stem not in declared:
                violations.append(
                    f"{source.relative_to(ROOT)}: orphan source file; no mod {source.stem}; declaration"
                )
    if violations:
        raise SystemExit("architectural invariant failure:\n" + "\n".join(violations))

    lib_text = (ROOT / "crates" / "ql-benches" / "src" / "lib.rs").read_text(
        encoding="utf-8"
    )
    suite_count_match = re.search(
        r"pub\s+const\s+SUITE_COUNT\s*:\s*usize\s*=\s*(\d+)\s*;", lib_text
    )
    suite_count = int(suite_count_match.group(1)) if suite_count_match else 0
    if suite_count <= 0:
        raise SystemExit("registry invariant failure: SUITE_COUNT must be positive")
    names_match = re.search(
        r"pub\s+const\s+SUITE_NAMES\s*:[^=]+?=\s*\[(.*?)\];", lib_text, re.DOTALL
    )
    suite_ids = [
        int(value) for value in re.findall(r'"(\d+)_', names_match.group(1))
    ] if names_match else []
    if suite_ids != list(range(1, suite_count + 1)):
        raise SystemExit(
            f"registry invariant failure: suite IDs must be contiguous 1..={suite_count}"
        )

    tabs_text = (ROOT / "crates" / "ql-terminal" / "src" / "tabs.rs").read_text(
        encoding="utf-8"
    )
    tab_count_match = re.search(r"TAB_COUNT\s*:\s*usize\s*=\s*(\d+)\s*;", tabs_text)
    tab_count = int(tab_count_match.group(1)) if tab_count_match else 0
    if tab_count <= 0:
        raise SystemExit("registry invariant failure: TabId::TAB_COUNT must be positive")
    all_match = re.search(
        r"pub\s+const\s+ALL\s*:\s*\[Self;[^]]+\]\s*=\s*\[(.*?)\];", tabs_text, re.DOTALL
    )
    variants = (
        re.findall(r"\b(?:Self|TabId)::([A-Za-z_]\w*)", all_match.group(1))
        if all_match else []
    )
    if len(variants) != tab_count or len(set(variants)) != tab_count:
        raise SystemExit(
            "registry invariant failure: TabId::ALL must contain "
            f"{tab_count} distinct variants, found {len(variants)} entries"
        )

    api_contracts = (ROOT / "docs" / "API_FAILURE_CONTRACTS.md").read_text(encoding="utf-8")
    integration = api_contracts.find("## Integration rule")
    if integration >= 0:
        tail = api_contracts[integration:]
        if any(line.lstrip().startswith("|") for line in tail.splitlines()):
            raise SystemExit("architectural invariant failure: API contract table row follows Integration rule")


# Registry IDs identify reproducible benchmarks; project-history labels do not.
HISTORICAL_MARKERS = re.compile(
    r"\b(?:stage|phase|round|milestone|plan|pass)\s*\d+\b|"
    r"\b(?:phase|round|milestone|plan|pass)\d+_|"
    r"\bpe-\d+\b|suite[\s_-]*\d+|\bsection\s+162\b|"
    r"chinese-convertible-bond-data-research|"
    r"ARCHITECTURAL_DEBT_REMEDIATION_PLAN|ENGINEERING_ADVERSARIAL_REVIEW",
    re.IGNORECASE,
)


def require_repository_hygiene() -> None:
    """Reject historical project labels without banning financial terminology."""
    paths = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    for directory in ("crates", "docs", "knowledge_base"):
        paths.extend(path for path in (ROOT / directory).rglob("*") if path.is_file())
    violations = []
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        contents = path.read_text(encoding="utf-8", errors="replace")
        for first_line, text in ((0, str(relative)), (1, contents)):
            for match in HISTORICAL_MARKERS.finditer(text):
                # IFRS 9 credit stages are domain terms, not project labels.
                # Two-stage announcement labels use Stage-1/Stage-2, which
                # deliberately do not match the project-label expression.
                prefix = text[text.rfind("\n", 0, match.start()) + 1:match.start()]
                if re.fullmatch(r"stage\s*[123]", match.group(), re.IGNORECASE) and re.search(
                    r"\bIFRS\s*9\b", prefix, re.IGNORECASE
                ):
                    continue
                number = first_line + text.count("\n", 0, match.start())
                violations.append(f"{relative}:{number}: historical marker {match.group()!r}")
    if violations:
        raise SystemExit("repository hygiene failure:\n" + "\n".join(violations))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run release tests and the scale-1 benchmark sync",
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
    require_architectural_invariants()
    run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"])
    run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"],
        quiet=True,
    )
    require_no_duplicate_dependencies()
    run(["cargo", "fmt", "--all", "--", "--check"])
    run(["cargo", "test", "--workspace", "--quiet"])
    run(
        [
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ]
    )
    run(["env", "RUSTDOCFLAGS=-D warnings", "cargo", "doc", "--workspace", "--no-deps"])

    if shutil.which("cargo-deny"):
        run(["cargo", "deny", "--workspace", "check", "--hide-inclusion-graph", "all"])
    else:
        print("SKIP cargo-deny: install cargo-deny to run deny.toml policy checks")

    if args.full:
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
