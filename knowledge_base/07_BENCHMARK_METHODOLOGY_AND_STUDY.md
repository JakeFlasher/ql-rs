# Benchmark methodology

The [catalogue](../crates/ql-benches/src/catalog.rs) defines 210 ordered
workloads. The [scorecard](../crates/ql-benches/BENCHMARK_RESULTS.md) records
the results of the last published `--scale 5` run, with speedup ratios for the
197 distinct-implementation comparisons and repeatability timings for the
remaining 13 workloads.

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

Workloads 200–210 pre-allocate validated regulatory/ECL/DCC-GARCH/IRRBB
fixtures outside the timed closures and compare 6-parameter central differences
against single-pass `Dual<6>` AD with `black_box` inputs and componentwise
`patch_row_parity`, while Workload 195 runs converged `WDRO`/`EVaR` conic KKT
IFT (`max_iterations = 256`, `duality_gap < 1e-10`) against central
differences. The published scorecard reflects the last explicit `--write-report`
run; pass `--extended` to the CLI to execute the 25 extended parity workloads.

## Numerical parity

Workloads compare outputs within domain-specific tolerances. Some use
independent algorithms or financial identities. Others compare AD with
central differences of the same formula. A repeatability check can detect
inconsistent output but cannot establish formula accuracy. Workloads 28–150
time a combined checksum, then compare each output and its four derivatives
outside the timed loop. The reported difference includes the largest component
error. Crate tests cover individual identities, limiting cases and sensitivities.

The default tests include the 25 extended parity workloads. Run the 20
hardware-dependent speedup thresholds on an idle machine with one test
thread. Each threshold uses a warmup and five samples.

```sh
cargo test -p ql-benches --release --locked extended_timing_thresholds -- --ignored --test-threads=1 --nocapture
```

## Run and publish

```sh
# Print measurements
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --scale 1
# Replace the generated scorecard
cargo run -p ql-benches --release --locked -- --write-report --scale 5
# The Cargo adapter accepts the same publication flag
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --write-report
```

Both entry points share the runner and replace the generated scorecard only
when `--write-report` is supplied.
