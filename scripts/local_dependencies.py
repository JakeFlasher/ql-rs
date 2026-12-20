#!/usr/bin/env python3
"""Clone missing Cargo path dependencies; leave existing directories untouched."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def _existing_directory(path: Path, role: str) -> bool:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"refusing dependency {role}: {path}")
    return path.is_dir()


def restore(root: Path) -> None:
    entries = tomllib.loads((root / "scripts/local_dependencies.toml").read_text())
    repos = root / "repos"
    _existing_directory(repos, "container")
    for name, pin in entries.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"dependency name must be a single directory name: {name}")
        path = repos / name
        if _existing_directory(path, "destination"):
            print(f"Leaving existing directory untouched: {path}")
            continue
        repos.mkdir(parents=True, exist_ok=True)
        # A failed checkout must not leave a directory that the next run skips.
        with TemporaryDirectory(dir=repos) as staging:
            checkout = Path(staging) / name
            subprocess.run(
                ["git", "clone", "--no-checkout", "--", pin["url"], checkout], check=True
            )
            subprocess.run(
                ["git", "-C", checkout, "checkout", "--detach", "--quiet", pin["revision"]],
                check=True,
            )
            if not _existing_directory(path, "destination"):
                checkout.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        restore(ROOT)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
