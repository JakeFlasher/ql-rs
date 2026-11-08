#!/usr/bin/env python3
"""Restore or verify the ignored, revision-pinned Cargo path dependencies."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def pins(root: Path) -> dict[str, dict[str, str]]:
    entries = tomllib.loads((root / "scripts/local_dependencies.toml").read_text())
    if not entries:
        raise ValueError("local dependency pins are empty")
    for name, entry in entries.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or not isinstance(entry, dict):
            raise ValueError(f"invalid dependency name or entry: {name}")
        if set(entry) != {"url", "revision"} or not isinstance(entry["url"], str) or not entry["url"]:
            raise ValueError(f"invalid dependency URL/fields: {name}")
        if not isinstance(entry["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
            raise ValueError(f"invalid dependency revision: {name}")
    return entries


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(path), *args], text=True
    ).strip()


def require_checkout(path: Path) -> None:
    if path.is_symlink() or (path / ".git").is_symlink() or not (path / ".git").exists():
        raise ValueError(f"{path} is not a local git checkout; refusing to overwrite it")
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
        raise ValueError(f"{path} is not a checkout root")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"{path} has tracked or untracked modifications; refusing to overwrite them")


def require_gitfile_owner(path: Path) -> None:
    """A gitfile must point to metadata associated with this working tree.

    Submodules record core.worktree; linked worktrees have a gitdir backpointer.
    Unassociated separate-git-dir layouts are ambiguous and are refused, not repaired.
    """
    gitfile = path / ".git"
    if not gitfile.is_file():
        return
    contents = gitfile.read_text().rstrip("\r\n")
    if not contents.startswith("gitdir: ") or not contents[8:]:
        raise ValueError(f"{gitfile} is not a valid gitfile; refusing to use it")
    gitdir = path / contents[8:]
    if gitdir.is_symlink() or not gitdir.is_dir():
        raise ValueError(f"{gitfile} does not point to a local Git directory; refusing to use it")
    gitdir = gitdir.resolve()
    if (gitdir / "commondir").exists():
        backlink = gitdir / "gitdir"
        if backlink.is_symlink() or not backlink.is_file():
            raise ValueError(f"{gitfile} has no regular worktree backpointer; refusing to use it")
        owner = (gitdir / backlink.read_text().rstrip("\r\n")).resolve()
        expected = gitfile.resolve()
    else:
        # Parse this file without includes or index access. Do not inherit a
        # dependency's cwd for Git's repository setup.
        configured = subprocess.run(
            ["git", "--no-optional-locks", "config", "--file", str(gitdir / "config"),
             "--no-includes", "--path", "--null", "--get", "core.worktree"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if configured.returncode == 1:
            raise ValueError(f"{gitfile} has no local core.worktree association; refusing to use it")
        configured.check_returncode()
        owner = (gitdir / configured.stdout.removesuffix("\0")).resolve()
        expected = path.resolve()
    if owner != expected:
        raise ValueError(f"{gitfile} is associated with {owner}, not {expected}; refusing to use it")


def preflight(root: Path, entries: dict[str, dict[str, str]], *, allow_empty: bool) -> None:
    repos = root / "repos"
    if repos.is_symlink():
        raise ValueError(f"{repos} is a symlink; refusing to use it")
    paths = [repos / name for name in entries]
    # Scan every destination before invoking Git, even for an earlier safe checkout.
    for path in paths:
        if path.is_symlink() or (path / ".git").is_symlink():
            raise ValueError(f"{path} or its .git entry is a symlink; refusing to use it")
    existing = [path for path in paths if not (
        allow_empty and (not path.exists() or (path.is_dir() and not any(path.iterdir())))
    )]
    for path in existing:
        require_gitfile_owner(path)
    for path in existing:
        require_checkout(path)


def verify(root: Path) -> None:
    entries = pins(root)
    preflight(root, entries, allow_empty=False)
    for name, pin in entries.items():
        path = root / "repos" / name
        actual = git(path, "rev-parse", "HEAD")
        if actual != pin["revision"]:
            raise ValueError(f"{path} is at {actual}, expected {pin['revision']}; run scripts/restore_local_dependencies.sh")
        if not (path / "Cargo.toml").is_file():
            raise ValueError(f"{path} has no Cargo.toml")


def restore(root: Path) -> None:
    entries = pins(root)
    preflight(root, entries, allow_empty=True)
    for name, pin in entries.items():
        path = root / "repos" / name
        if not path.exists() or not any(path.iterdir()):
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--no-checkout", pin["url"], str(path)], check=True)
        elif git(path, "rev-parse", "HEAD") == pin["revision"]:
            continue
        present = subprocess.run(["git", "-C", str(path), "cat-file", "-e", f"{pin['revision']}^{{commit}}"], stderr=subprocess.DEVNULL)
        if present.returncode:
            git(path, "fetch", "--depth=1", "origin", pin["revision"])
        git(path, "checkout", "--detach", "--quiet", "--no-overwrite-ignore", pin["revision"])
    verify(root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    try:
        (restore if args.restore else verify)(ROOT)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")
    print("local dependency pins verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
