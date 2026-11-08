#!/usr/bin/env python3
"""Clone missing Cargo path dependencies; leave existing directories untouched."""
import argparse
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def restore(root: Path) -> None:
    entries = tomllib.loads((root / "scripts/local_dependencies.toml").read_text())
    repos = root / "repos"
    if repos.is_symlink() or (repos.exists() and not repos.is_dir()):
        raise ValueError(f"refusing dependency container: {repos}")
    for name, pin in entries.items():
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"dependency name must be a single directory name: {name}")
        path = repos / name
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"refusing dependency destination: {path}")
        if path.exists():
            print(f"Leaving existing directory untouched: {path}")
            continue
        repos.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--no-checkout", "--", pin["url"], str(path)], check=True
        )
        subprocess.run(
            ["git", "-C", str(path), "checkout", "--detach", "--quiet", pin["revision"]],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        restore(ROOT)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
