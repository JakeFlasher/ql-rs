# Rust quantitative-finance design comparisons

Selected source interfaces and design comparisons at the linked revisions.

| Inspected source | Design topic | Relevance to this workspace |
|---|---|---|
| [RustQuant `8a7e038c`](https://github.com/avhz/RustQuant/tree/8a7e038c7563e77bf5f5a973ef673316a40f3b3d) | Separate autodiff, cashflow, time and pricing crates | Integration of schedules with pricing across crate boundaries. |
| [quantsupport `89c183d7`](https://github.com/jmelo11/quantsupport/tree/89c183d747db095fcc606ebdfb9fd8dd93e04b77) | Scalar traits, tape and scripted products | Explicit contracts and market data; unsafe tape ownership requires its own soundness review. |
| [rateslib `1c4e6f06`](https://github.com/attack68/rateslib/tree/1c4e6f060e1b251f166221a03323336c295ba68a) | Dual/Dual2 and calibrated curves | Mapping parameter sensitivities back to market quotes with calibration Jacobians. |
| [stochastic-rs `d354b5fb`](https://github.com/rust-dd/stochastic-rs/tree/d354b5fb39cac818c8c89d727d4db8ad5e57c1a3) | Stochastic-process and simulation APIs | Batching, reproducible random draws and model-specific simulation choices. |
| [OptionStratLib `9578b141`](https://github.com/joaquinbejar/OptionStratLib/tree/9578b1414b26b321df26aa0d3eee4fc38191bac5) | Option analytics and strategy APIs | Product/risk boundaries and numerical input contracts. |
| [implied-vol `c0ecb7c4`](https://github.com/nakashima-hikaru/implied-vol/tree/c0ecb7c45d144ccebf5b411fef6568030cebd04a) | Implied-volatility inversion | Pinned Cargo path dependency; verify solver behavior at supported boundaries. |
| [volsurf `d085ab7a`](https://github.com/volsurf-rs/volsurf/tree/d085ab7ab58f90bbf2c8923e36ee1924b2ee0bee) | Volatility surfaces and interpolation | Pinned Cargo path dependency; surface conventions and arbitrage diagnostics. |

## Where the dependencies enter

Of the projects listed above, `implied-vol` and `volsurf` are Cargo path
dependencies. The [restore manifest](../scripts/local_dependencies.toml)
specifies the revisions for new clones. Existing local directories can
contain a different revision. Check their Git state when reproducing a result.

- [Implied volatility](../crates/ql-vol/src/implied.rs) uses Black and normal
  inversion routines. ql-rs handles the undiscounted time value and lifts
  derivatives through the inverse price equation. Compare the
  [Black](../crates/ql-vol/tests/black_tails.rs) and
  [normal](../crates/ql-vol/tests/bachelier_tails.rs) tail tests.
- [Surface APIs](../crates/ql-vol/src/surface.rs) expose smile and surface
  types from `volsurf`. The [stripper tests](../crates/ql-vol/tests/option_surface_stripper.rs)
  check implied volatilities recovered from market price slices.

The [architecture guide](05_BLUEPRINT_MODERN_RUST_QUANTLIB.md) follows the
separate decisions about dates, generic scalars, tapes and calibration risk.
