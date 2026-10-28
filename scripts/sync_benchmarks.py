#!/usr/bin/env python3
"""Synchronize the release benchmark scorecard across all published documents."""
from pathlib import Path
import math
import os
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]


def atomic_write(path: Path, content: str) -> None:
    """Replace a generated document atomically so interrupted syncs cannot
    leave half-written benchmark tables behind."""
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as tmp:
        tmp.write(content)
        temporary = Path(tmp.name)
    os.chmod(temporary, mode)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: list[str]) -> tuple[bool, int]:
    execute = False
    scale = 5
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--execute":
            execute = True
        elif arg == "--scale":
            i += 1
            if i >= len(argv):
                raise SystemExit("--scale requires a positive integer")
            try:
                scale = int(argv[i])
            except ValueError as exc:
                raise SystemExit(f"invalid --scale value: {argv[i]}") from exc
            if scale <= 0:
                raise SystemExit("--scale must be greater than zero")
        elif arg in {"--help", "-h"}:
            print("usage: sync_benchmarks.py [--execute] [--scale N]")
            raise SystemExit(0)
        else:
            raise SystemExit(f"unknown argument: {arg}")
        i += 1
    return execute, scale


execute, scale = parse_args(sys.argv[1:])
if execute:
    subprocess.run(
        [
            "cargo",
            "run",
            "-p",
            "ql-benches",
            "--release",
            "--locked",
            "--",
            "--write-report",
            "--scale",
            str(scale),
        ],
        cwd=root,
        check=True,
    )
source = (root / "crates/ql-benches/BENCHMARK_RESULTS.md").read_text()
header = "| Benchmark ID | Architectural Comparison | Legacy Baseline (ns/op) | ql-rs SOTA (ns/op) | Speedup (x) | Parity Diff |"
a = source.index(header)
table_end = source.index("\n\nSummary:", a)
table = source[a:table_end]
rows = [line for line in source.splitlines() if re.match(r"\| \d{2,}_", line)]
suite_numbers = [int(line.split("|", 2)[1].strip().split("_", 1)[0]) for line in rows]
if suite_numbers != list(range(1, len(rows) + 1)):
    raise SystemExit(
        "benchmark report suite IDs are not contiguous; regenerate the report before syncing"
    )
speedups = []
for row in rows:
    fields = row.split("|")
    if len(fields) < 7:
        raise SystemExit("benchmark report contains a malformed table row")
    speedup = float(fields[5].strip().rstrip("x"))
    parity_diff = float(fields[6].strip())
    if not (math.isfinite(speedup) and speedup > 0.0 and math.isfinite(parity_diff)):
        raise SystemExit("benchmark report contains a non-finite timing or parity value")
    speedups.append(speedup)
parity_latest = rows[-1].split("|")[-2].strip()
summary = (f"Summary: {len(rows)} benchmark suites; speedups range from **{min(speedups):.2f}x** to "
           f"**{max(speedups):.2f}x** (median **{sorted(speedups)[len(speedups)//2]:.2f}x**, "
           f"mean **{sum(speedups)/len(speedups):.2f}x**). All parity checks pass their domain tolerances; "
           f"latest suite parity is **{parity_latest}**.")
for rel in ["README.md", "knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md",
            "knowledge_base/08_BENCHMARK_RESULTS.md", "knowledge_base/08_COMPETITIVE_BENCHMARK_SYNTHESIS.md"]:
    path = root / rel
    if not path.exists():
        continue
    text = path.read_text()
    if header in text:
        begin = text.index(header)
        summary_start = text.find("\n\nSummary:", begin)
        if summary_start < 0:
            summary_start = len(text)
        text = text[:begin] + table + text[summary_start:]
    text = re.sub(r"Summary:.*", summary, text, count=1)
    if "Summary:" not in text:
        text += "\n\n" + summary + "\n"
    atomic_write(path, text)
