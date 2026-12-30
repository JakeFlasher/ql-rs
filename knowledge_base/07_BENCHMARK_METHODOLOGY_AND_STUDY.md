# Benchmark methodology

The [catalog](../crates/ql-benches/src/catalog/registry.rs) defines 210 ordered
workloads. The [published scorecard](../crates/ql-benches/BENCHMARK_RESULTS.md)
records an earlier measurement. Its header omits the scale and source revision.
Some display names, inputs and parity checks have since changed. Use the
workload ID to find the current calculation, then check the selected fields,
units and weights before comparing measurements across revisions.

## Measurements

Both baseline and optimized implementations are Rust code in this workspace.
Examples include day-by-day versus packed calendars, boxed versus contiguous
cashflows, bump/recalibrate versus IFT, and cold versus incremental portfolio
valuation. Timings cover only these Rust implementations.

The harness reports sample medians and interquartile ranges in nanoseconds
per operation. Warmup and sample counts vary by workload. A single sample
has zero interquartile range and gives no estimate of timing variability.
The executable and Cargo bench adapter both default to `--scale 5`.

Speedup summaries use the 210 distinct-implementation comparisons in the
canonical catalog. The harness excludes synthetic `"Repeatability only · "`
rows. For an even count, the median is the midpoint of the two central
observations. Workload 14 compares 16,384 Philox paths with 1,024 antithetic
Sobol pairs and a Brownian bridge. Its ratio measures those two sampling
budgets. An equal-accuracy comparison would also need an error study.

Workloads 184–210 compare distinct algorithms—including central differences
against single-pass `Dual<N>` AD with `black_box` inputs and componentwise
`patch_row_parity`, bumped FD against 8-lane SIMD AMC-CG `FullRegressionVjp`
AAD (`186`), full 4D Hessian FD against analytical Chebyshev Tensor-Train
derivatives (`196`), converged `WDRO`/`EVaR` conic KKT IFT (`195`,
`max_iterations = 256`, `duality_gap < 1e-10`), and exhaustive 256-candidate
Basel Endgame Pillar-1 scanning against certified interval Branch-and-Bound
with `Dual2<8>` winner sensitivity (`199`). Pass `--extended` to the CLI to
execute the 36 extended parity workloads.

## Numerical parity

Workloads compare outputs within domain-specific tolerances. Some use
independent algorithms or financial identities. Others compare AD with
central differences of the same formula. A repeatability check can detect
inconsistent output but cannot establish formula accuracy.

Workloads 01–05, 07–13, 15–27 and 168–177 retain components
from the timed runs. The timings include writing those values. Comparison
happens afterward. For the deterministic cases, the harness reuses buffers
and checks the final evaluation. Workload 08 changes the spot on every tick.
It retains the book value, equity delta and rate buckets for every tick,
including warmups, so storage grows with the tick count.

| Workload | Examples of retained values |
|---|---|
| 01, 02 | Each of 64 calendar ranges and 64 yield scenarios |
| 12 | Expected initial margin and its 95th percentile at all 12 dates, with the time grid and MVA |
| 17 | Each of 32 caplets and its four derivatives |
| 20, 22 | The 12 weights and 90 Jacobian entries in 20. The smile value, seven quote vegas, eight weights and an 8 × 16 Jacobian in 22 |
| 25–27 | Separate volatility and time sensitivities, execution, FX, mortgage, correlation and allocation results |
| 168–177 | Requested price and risk components including selected diagonal and mixed second derivatives |

These comparisons use the component units before checksum weights. In
workload 26 the scalar bumps are $10^{-6}$ for the target redemption
forward, $10^{-7}$ for execution risk aversion and $10^{-5}$ elsewhere.

Workloads 28–150 pass the inputs through `black_box` and time a combined
checksum. After timing, the [comparison helper](../crates/ql-benches/src/catalog/macros_and_helpers.rs)
checks each output and its four derivatives. At scale 1, each workload
evaluates 386 pairs including this last check. One pair consists of nine
scalar calls and one `Dual<4>` call. For the 65 workloads that return a weighted sum,
the check covers all 790 weighted contributions as well as the 65 totals.
The reported difference includes the largest component error, even when
two errors cancel in a total. Crate tests cover individual identities,
limiting cases and sensitivities.

The default tests include the 36 extended parity workloads. Run the 20
hardware-dependent speedup thresholds on an idle machine with one test
thread. Each threshold uses a warmup and five samples.

```sh
cargo test -p ql-benches --release --locked extended_timing_thresholds -- --ignored --test-threads=1 --nocapture
```

## Run and publish

For a quick parity check, start with `catalog_smoke`. The CLI still runs
expensive calibrations at `--scale 1`. Run the extended set separately.
Record the revision, toolchain, scale, thread count and machine alongside any
timings that will be compared.

```sh
cargo test -p ql-benches --release --locked --test catalog_smoke
# Print measurements
cargo run -p ql-benches --release --locked -- --scale 1
cargo run -p ql-benches --release --locked -- --extended --scale 1
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --scale 1
# Replace the generated scorecard
cargo run -p ql-benches --release --locked -- --write-report --scale 5
# The Cargo adapter accepts the same publication flag
cargo bench -p ql-benches --locked --bench quant_benchmarks -- --write-report
```

Both entry points share the runner and replace the generated scorecard only
when `--write-report` is supplied.
