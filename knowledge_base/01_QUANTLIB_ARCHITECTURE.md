# C++ QuantLib and ORE architecture: contracts and trade-offs

Design comparisons with [QuantLib at bf35b19a](https://github.com/lballabio/QuantLib/tree/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b), Open Source Risk Engine (`ORE` / `QuantExt` / `OREAnalytics`), and OpenGamma `Strata`.

## Domain structure worth retaining

QuantLib separates contractual instruments from pricing engines. Its time and
cashflow layers encode schedules, business-day adjustment, stubs, fixing dates,
ex-coupon periods and day-count conventions. Those conventions are substantive
financial behavior, not incidental object-oriented plumbing. In particular,
Actual/Actual ICMA needs reference periods; overnight coupons distinguish
lookback, lockout and observation-shift rules.

The numerical layers separate term structures and calibration helpers from
models, stochastic processes and engines. Finite-difference pricing separates
meshers, operators, boundary/step conditions and splitting schemes. At the
institutional risk layer, `OREAnalytics` separates portfolio analytics
(for example, CRIF-based ISDA SIMM, computation-graph AAD XVA, and
zero-to-par risk/stress conversion) from product pricers, while `QuantExt`
and `Strata` keep regional, cross-asset, and structured conventions explicit
(such as cross-asset factor models, regional OIS/CDI/BMA calendars and
compounding rules, and path-dependent FX/equity/commodity schedules). See
the [workspace blueprint](05_BLUEPRINT_MODERN_RUST_QUANTLIB.md) for the
full crate-by-crate inventory.

## State and dispatch

- [Observable/LazyObject](https://github.com/lballabio/QuantLib/tree/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/patterns)
  supports lazy recalculation and notifications. Updates can invalidate a graph
  of dependent objects; cost depends on graph shape and observer configuration.
- [Instrument and engine interfaces](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/instrument.hpp)
  include cached results and runtime argument/result checks. A const valuation
  interface need not imply absence of internal mutation. Sharing mutable
  engines across threads requires attention to ownership and build settings.
- [Settings](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/settings.hpp)
  and fixing repositories provide ambient context. Explicit valuation dates
  and market snapshots make scenario and exposure calculations easier to isolate.
- The central `Real` alias and virtual interfaces differ from per-kernel scalar
  generics. Rust monomorphization allows f64, forward duals and reverse variables
  to coexist, but it can increase compilation time and generated code size.
- Polymorphic cashflow legs prioritize extensibility. Resolved contiguous arrays
  can reduce indirection in repeated pricing, at the cost of additional lowering
  logic and carefully maintained event/convention contracts.
- Monolithic translation units slow incremental compilation and obscure domain
  ownership. Keeping every Rust `src/*.rs` file below 5,000 lines across
  focused domain submodules preserves clear module boundaries, while fallible
  `<T: Real>` kernels guard active AD tape state with
  `TapeScope::rollback_on_err`.

These trade-offs motivate ql-rs's explicit resolved contracts, immutable market
inputs, generic numerical kernels, modular crate layout and per-portfolio cache.
