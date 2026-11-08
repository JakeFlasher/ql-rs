# Benchmark methodology

The [canonical scorecard](../crates/ql-benches/BENCHMARK_RESULTS.md) is the only
published timing table. Its stable IDs and order are owned by
[the Rust registry](../crates/ql-benches/src/lib.rs); workload implementations,
seeds, tolerances and iteration counts are in
[the catalogue](../crates/ql-benches/src/catalog.rs).

## What is measured

Both baseline and optimized implementations are Rust code in this workspace.
Examples include day-by-day versus packed calendars, boxed versus contiguous
cashflows, bump/recalibrate versus IFT, and cold versus incremental portfolio
valuation. This is not a timed comparison against external QuantLib, Strata,
ORE or RustQuant. The neutral table headings describe those two Rust paths;
the public `ComparisonRow` field names remain compatible.

The harness warms workloads and reports sample medians and interquartile ranges
in nanoseconds per operation. Configurations are workload-owned; `--scale` sets
repetition scaling. The executable defaults to 5, and the Cargo bench adapter
retains scale 5 and accepts Cargo's own arguments. Hardware, compiler, thermal
state and concurrent work affect timings. Noisy speedups are not correctness
gates; timing thresholds remain opt-in through `QL_RUN_TIMING_GATES`.

## Numerical evidence

Every registered workload checks domain-specific parity. Some comparisons use
independent algorithms or financial identities; others compare f64 and AD
execution of the same generic formula with central differences. Cross-domain
rows can combine several outputs into one checksum. Such agreement checks AD
consistency and selected regressions, not independent validation of every
formula, all input domains, or the financial assumptions behind a literature
label. Crate tests retain separate error, limiting-case and derivative oracles.

## Checking and publishing

```sh
# Stdout only, with report-writing environment switch absent:
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Read-only shape/summary validation and native full-ID/order validation:
python3 -B scripts/sync_benchmarks.py --check
# Explicit regeneration, including timing changes for review:
python3 -B scripts/sync_benchmarks.py --execute --scale 5
# Cargo forwards custom flags to the selected harness-free target:
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --write-report
```

`--write-report` on either Rust entry point, or the presence of
`QL_WRITE_BENCH_REPORT` (including an empty value), explicitly publishes the
canonical report. Select `--bench quant_benchmarks` when passing custom flags,
so Cargo does not forward them to its library test harness. Both entry points share formatting, registry validation and
atomic replacement, including the summary. Existing text after the summary is
retained. Malformed existing reports are rejected rather than guessing where a
footer starts. Missing destination directories are errors, not skipped outputs.

The synchronizer is import-safe and defaults to read-only validation; there are
no duplicate tables to synchronize. Check mode validates stored numbers but
never compares newly measured timing cells for equality. Default/full workspace
verification clears the writing environment switch, and CI uses `--full --clean`.
