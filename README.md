# ql-rs

Rust libraries for pricing, calibration, portfolio risk and automatic
differentiation (AD). Many pricing functions accept `f64`, forward-mode
`Dual` or `Dual2`, and reverse-mode tape variables. Selected engines also
support SIMD.

## Build, test and run

Use Git, Bash, Python 3.11+ and rustup. The [pinned Rust nightly](rust-toolchain.toml)
supports portable SIMD and `min_specialization` for `f64` tape storage. From
the repository root, restore the two local Cargo dependencies, run the
calendar tests and price a forward-start call.

```sh
bash scripts/restore_local_dependencies.sh
cargo test --locked -p ql-time
cargo run --release --locked -p ql-vol --example forward_start_bounds
```

Restoration clones missing [pinned revisions](scripts/local_dependencies.toml)
into `repos/`. It leaves existing directories untouched, including local edits
and incomplete clones. The other research checkouts, `books/` and `papers/`
are optional.

To inspect the desk workstation, print one plain-text frame. Replace
`--dump-frame` with `--snapshot` for five market scenarios, `--frames 10`
for ten ticks, `--scenario <name>` to select a scenario directly, or
`--desk <name>` to render a standalone specialized desk. Omit `--plain` for
ANSI rendering.
The frame flags adjusted inputs, default curves and prior portfolio marks.
Unavailable tab metrics display as `n/a`.

```sh
cargo run --release --locked -p ql-terminal -- --dump-frame --plain
cargo run --release --locked -p ql-terminal -- --desk orea --plain
```

## Find a crate

| Task | Crates | Coverage |
|---|---|---|
| Work with dates and cashflows | [ql-time](crates/ql-time), [ql-instruments](crates/ql-instruments) | Calendars, schedules, day counts, coupons, swaps and fixing histories |
| Compute prices and derivatives | [ql-ad](crates/ql-ad), [ql-math](crates/ql-math) | Scalar and SIMD tapes, implicit differentiation, interpolation, quadrature and solvers |
| Build market inputs | [ql-curves](crates/ql-curves), [ql-vol](crates/ql-vol) | Multi-curve bootstrapping, forward rates, volatility surfaces and option bounds |
| Choose a model | [ql-models](crates/ql-models), [ql-levy](crates/ql-levy) | Stochastic volatility, jump processes and Fourier pricing |
| Choose a numerical engine | [ql-pde](crates/ql-pde), [ql-mc](crates/ql-mc), [ql-dml](crates/ql-dml) | Finite differences, simulation, variance reduction, regression and hedging |
| Price rates and bonds | [ql-rates](crates/ql-rates), [ql-fixed-income](crates/ql-fixed-income), [ql-inflation](crates/ql-inflation) | Swaptions, overnight rates, yield analytics, linkers and inflation options |
| Model default and conversion | [ql-credit](crates/ql-credit), [ccb](crates/ccb) | CDS, credit portfolios, Chinese convertible and exchangeable bond lifecycles |
| Price cross-asset products | [ql-fx](crates/ql-fx), [ql-commodities](crates/ql-commodities), [ql-exotics](crates/ql-exotics) | Currency conversion, cross-currency swaps, energy contracts and path-dependent options |
| Define a payoff | [ql-scripting](crates/ql-scripting) | Script parsing, compilation, simulation and adjoint evaluation |
| Measure and manage risk | [ql-xva](crates/ql-xva), [ql-portfolio](crates/ql-portfolio) | Exposure, margin, capital, backtesting, stress, allocation and execution |
| Explore results | [ql-terminal](crates/ql-terminal), [ql-benches](crates/ql-benches) | Desk scenarios, numerical parity checks and timings |

See the [architecture guide](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
for individual models and the [API failure contracts](docs/API_FAILURE_CONTRACTS.md)
for fallible entry points, validation and compatibility behavior.

## Examples

Run any example with `cargo run --release --locked -p <crate> --example <name>`.

| Crate | Examples | What to compare |
|---|---|---|
| [ql-vol](crates/ql-vol/examples) | `forward_start_bounds` | Fitted prices and bid–ask bounds |
| [ql-mc](crates/ql-mc/examples) | `asian_mlmc`, `digital_mlmc`, `nested_mlmc` | Multilevel estimators, draw budgets and sampling error |
| [ql-mc](crates/ql-mc/examples) | `rare_digital`, `continuous_barrier_rare`, `double_barrier_corridor`, `two_asset_worst_of_barrier` | Rare-event proposals and barrier crossing probabilities |
| [ql-portfolio](crates/ql-portfolio/examples) | `straddle_tail`, `collar_tail`, `dispersion_tail`, `importance_var_es` | Quadratic approximations, full repricing and importance-weighted VaR and expected shortfall |

## Tests and documentation

For a focused run, replace `ql-time` in the test command above with the
crate you are changing. The workspace tests cover mathematical identities,
boundary cases, convergence and sensitivities. The Python tests use temporary
local Git repositories.

```sh
cargo test --workspace --locked
python3 -B -m unittest discover -s scripts -p test_restore_local_dependencies.py
cargo doc --workspace --locked --no-deps
```

Some engines implement simplified proxies. Agreement between AD and finite
differences checks the derivative of the implemented formula. See the
[numerical assumptions](knowledge_base/04_SOTA_QUANT_COMPUTING_PARADIGMS.md),
[approximation formulas](docs/ANALYTICAL_APPROXIMATIONS.md) and
[research guide](knowledge_base/README.md) for model scope and references.

## Benchmarks

The harness runs 210 ordered workloads. Thirteen repeat the same calculation
to check repeatability and are excluded from speedup summaries. A separate
registry covers 25 additional parity checks. See the
[methodology](knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md) and
[generated scorecard](crates/ql-benches/BENCHMARK_RESULTS.md).

```sh
# Print measurements
cargo run -p ql-benches --release --locked -- --scale 1
cargo run -p ql-benches --release --locked -- --extended --scale 1
cargo bench -p ql-benches --locked
# Replace the scorecard only when publishing results
cargo run -p ql-benches --release --locked -- --write-report --scale 5
```
