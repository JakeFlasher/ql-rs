#!/usr/bin/env python3
"""Validate the canonical scorecard, or explicitly regenerate it with --execute.

There are no duplicate scorecards. IDs are checked by the native Rust registry,
not by parsing Rust source. Check mode never compares new wall-clock timings.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("crates/ql-benches/BENCHMARK_RESULTS.md")
HEADER = "| Benchmark ID | Architectural Comparison | Rust Baseline (ns/op) | Optimized Rust (ns/op) | Speedup (x) | Parity Diff |"


def validate_summary(document: str) -> None:
    """Validate numerical cells/summary locally; native validation owns ID order."""
    try:
        lines = document.splitlines()
        start = lines.index(HEADER)
        if lines[start + 1] != "|---|---|---:|---:|---:|---:|":
            raise ValueError("invalid table separator")
        rows = []
        index = start + 2
        while index < len(lines) and lines[index].startswith("|"):
            fields = [f.strip() for f in lines[index].split("|")]
            if len(fields) != 8 or fields[0] or fields[-1] or not fields[1] or not fields[2]:
                raise ValueError("malformed report row")
            for field in fields[3:5]:
                match = re.fullmatch(r"(.+) \(IQR (.+)\)", field)
                if not match:
                    raise ValueError("malformed timing")
                median, iqr = map(float, match.groups())
                if not (math.isfinite(median) and median > 0 and math.isfinite(iqr) and iqr >= 0):
                    raise ValueError("invalid timing")
            if not fields[5].endswith("x"):
                raise ValueError("malformed speedup")
            speedup, parity = float(fields[5][:-1]), float(fields[6])
            if not (math.isfinite(speedup) and speedup > 0 and math.isfinite(parity) and parity >= 0):
                raise ValueError("invalid speedup/parity")
            rows.append((speedup, parity))
            index += 1
        if not rows or lines[index] != "":
            raise ValueError("empty table or missing summary separator")
        summary = lines[index + 1]
        pattern = (rf"Summary: {len(rows)} benchmark suites; speedups range from \*\*(.+)x\*\* to \*\*(.+)x\*\* "
                   r"\(median \*\*(.+)x\*\*, mean \*\*(.+)x\*\*\)\. All parity checks pass their domain tolerances; latest suite parity is \*\*(.+)\*\*\.")
        match = re.fullmatch(pattern, summary)
        if not match:
            raise ValueError("missing or malformed summary")
        actual = list(map(float, match.groups()))
        speeds = sorted(r[0] for r in rows)
        expected = [speeds[0], speeds[-1], speeds[len(speeds)//2], sum(speeds)/len(speeds), rows[-1][1]]
        # Reports round timings to two decimals; never compare fresh measurements.
        for i, (a, e) in enumerate(zip(actual, expected)):
            if not math.isfinite(a) or abs(a-e) > (0.011 if i < 4 else 0.0):
                raise ValueError("inconsistent report summary")
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid benchmark report: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="regenerate the canonical scorecard")
    mode.add_argument("--check", action="store_true", help="read-only validation (the default)")
    parser.add_argument("--scale", type=int, default=5)
    args = parser.parse_args(argv)
    if args.scale <= 0:
        parser.error("--scale must be greater than zero")
    env = os.environ.copy()
    env.pop("QL_WRITE_BENCH_REPORT", None)
    command = ["cargo", "run", "-p", "ql-benches", "--release", "--locked", "--"]
    if args.execute:
        subprocess.run(command + ["--write-report", "--scale", str(args.scale)], cwd=ROOT, env=env, check=True)
    try:
        validate_summary((ROOT / REPORT).read_text())
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    subprocess.run(command + ["--check-report", str(REPORT)], cwd=ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
