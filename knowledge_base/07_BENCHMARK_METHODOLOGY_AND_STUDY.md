# Benchmark methodology

The [scorecard](../crates/ql-benches/BENCHMARK_RESULTS.md) records timings for
[the catalogue's](../crates/ql-benches/src/catalog.rs) 209 ordered workloads, seeds,
tolerances and iteration counts.

## Measurements

Both baseline and optimized implementations are Rust code in this workspace.
Examples include day-by-day versus packed calendars, boxed versus contiguous
cashflows, bump/recalibrate versus IFT, and cold versus incremental portfolio
valuation. External QuantLib, Strata, ORE and RustQuant are not timed here.

The harness warms workloads and reports sample medians and interquartile ranges
in nanoseconds per operation. `--scale` sets repetition scaling; both the
executable and Cargo bench adapter default to 5. Hardware, compiler, thermal
state and concurrent work affect timings. Use timings to investigate performance,
not to decide numerical correctness.

## Numerical parity

Every workload compares results within domain-specific tolerances. Some use
independent algorithms or financial identities; others compare AD with central
differences of the same generic formula. Cross-domain rows can combine outputs
into one numerical sum, so agreement does not independently test every formula
or constituent sensitivity. Crate tests retain separate error, limiting-case
and derivative cases.

## Run and publish

```sh
# Print measurements only:
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Replace the generated scorecard:
cargo run -p ql-benches --release --locked -- --write-report --scale 5
# The Cargo adapter accepts the same explicit publication flag:
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --write-report
```

Both entry points share the numerical runner and report writer. Publication
replaces the generated scorecard; keep handwritten measurement notes separately.
