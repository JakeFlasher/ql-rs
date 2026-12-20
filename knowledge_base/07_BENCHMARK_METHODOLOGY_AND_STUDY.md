# Benchmark methodology

The [catalogue](../crates/ql-benches/src/catalog.rs) defines 210 ordered
workloads. The [scorecard](../crates/ql-benches/BENCHMARK_RESULTS.md) records
the results of the last published run, which included all 210 timing ratios.

## Measurements

Both baseline and optimized implementations are Rust code in this workspace.
Examples include day-by-day versus packed calendars, boxed versus contiguous
cashflows, bump/recalibrate versus IFT, and cold versus incremental portfolio
valuation. External QuantLib, Strata, ORE and RustQuant are not timed here.

The harness reports sample medians and interquartile ranges in nanoseconds
per operation. Warmup and sample counts vary by workload. A single sample
has zero interquartile range and gives no estimate of timing variability.
The executable and Cargo bench adapter both default to `--scale 5`.

Thirteen workloads run the same calculation twice. Reports label these
rows as repeatability checks and show both timings. Speedup summaries use
the 197 comparisons between distinct implementations. For an even count,
the median is the midpoint of the two central observations.

## Numerical parity

Workloads compare outputs within domain-specific tolerances. Some use
independent algorithms or financial identities. Others compare AD with
central differences of the same formula. A repeatability check can detect
inconsistent output but cannot establish formula accuracy. A combined
checksum can hide offsetting errors. Crate tests cover individual identities,
limiting cases and sensitivities.

The default tests include the 20 extended parity workloads. Run the 15
hardware-dependent speedup thresholds on an idle machine with one test
thread. Each threshold uses a warmup and five samples.

```sh
cargo test -p ql-benches --release --locked extended_timing_thresholds -- --ignored --test-threads=1 --nocapture
```

## Run and publish

```sh
# Print measurements
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Replace the generated scorecard
cargo run -p ql-benches --release --locked -- --write-report --scale 5
# The Cargo adapter accepts the same publication flag
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --write-report
```

Both entry points share the runner and replace the generated scorecard only
when `--write-report` is supplied.
