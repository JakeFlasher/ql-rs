# Rust quantitative-finance design comparisons

Scope: selected source interfaces at the revisions below. No external test suite
or production deployment is certified here. A source file's existence does not
prove it is exported or reachable; a commented-out test is not a failed test run.

| Inspected source | Design topic | Relevance to this workspace |
|---|---|---|
| [RustQuant `8a7e038c`](https://github.com/avhz/RustQuant/tree/8a7e038c7563e77bf5f5a973ef673316a40f3b3d) | Separate autodiff, cashflow, time and pricing crates | Compare module reachability and the integration of schedules with pricing, not line-count rankings. |
| [quantsupport `89c183d7`](https://github.com/jmelo11/quantsupport/tree/89c183d747db095fcc606ebdfb9fd8dd93e04b77) | Scalar traits, tape and scripted products | Explicit contracts and market data; unsafe tape ownership requires its own soundness review. |
| [rateslib `1c4e6f06`](https://github.com/attack68/rateslib/tree/1c4e6f060e1b251f166221a03323336c295ba68a) | Dual/Dual2 and calibrated curves | Mapping parameter sensitivities back to market quotes with calibration Jacobians. |
| [stochastic-rs `d354b5fb`](https://github.com/rust-dd/stochastic-rs/tree/d354b5fb39cac818c8c89d727d4db8ad5e57c1a3) | Stochastic-process and simulation APIs | Batching, reproducible random draws and model-specific simulation choices. |
| [OptionStratLib `9578b141`](https://github.com/joaquinbejar/OptionStratLib/tree/9578b1414b26b321df26aa0d3eee4fc38191bac5) | Option analytics and strategy APIs | Product/risk boundaries and numerical input contracts. |
| [implied-vol `c0ecb7c4`](https://github.com/nakashima-hikaru/implied-vol/tree/c0ecb7c45d144ccebf5b411fef6568030cebd04a) | Implied-volatility inversion | Pinned Cargo path dependency; verify solver behavior at supported boundaries. |
| [volsurf `d085ab7a`](https://github.com/volsurf-rs/volsurf/tree/d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee) | Volatility surfaces and interpolation | Pinned Cargo path dependency; surface conventions and arbitrage diagnostics. |

## Integration lessons

A collection of pricing functions is different from a contract-resolution and
market-data system. Dates, schedules, fixings and collateral conventions must
flow into the numerical kernel explicitly. Public types and error behavior are
more informative than raw source or test counts.

AD architecture also has several independent choices: forward/reverse mode,
scalar genericity, tape storage, lifetime boundaries, and treatment of solvers.
A fast microbenchmark in one component does not settle all of them. The ql-rs
implementation is described in the [architecture guide](05_BLUEPRINT_MODERN_RUST_QUANTLIB.md).

Only `implied-vol` and `volsurf` are build dependencies. Their revision pins are
owned by [local_dependencies.toml](../scripts/local_dependencies.toml), not this
comparison table. Other checkouts are optional research material.
