# C++ QuantLib and ORE architecture: contracts and trade-offs

Design comparisons with [QuantLib at 156c70ecb](https://github.com/lballabio/QuantLib/tree/156c70ecb) and Open Source Risk Engine (`ORE/QuantExt`).

## Domain structure worth retaining

QuantLib separates contractual instruments from pricing engines. Its time and
cashflow layers encode schedules, business-day adjustment, stubs, fixing dates,
ex-coupon periods and day-count conventions. Those conventions are substantive
financial behavior, not incidental object-oriented plumbing. In particular,
Actual/Actual ICMA needs reference periods; overnight coupons distinguish
lookback, lockout and observation-shift rules.

The numerical layers separate term structures and calibration helpers from
models, stochastic processes and engines. Finite-difference pricing separates
meshers, operators, boundary/step conditions and splitting schemes.

## State and dispatch

- [Observable/LazyObject](https://github.com/lballabio/QuantLib/tree/2bcbddf312d9f783f26e7cad76c14dcd6f06f6e8/ql/patterns)
  supports lazy recalculation and notifications. Updates can invalidate a graph
  of dependent objects; cost depends on graph shape and observer configuration.
- [Instrument and engine interfaces](https://github.com/lballabio/QuantLib/blob/2bcbddf312d9f783f26e7cad76c14dcd6f06f6e8/ql/instrument.hpp)
  include cached results and runtime argument/result checks. A const valuation
  interface need not imply absence of internal mutation. Sharing mutable
  engines across threads requires attention to ownership and build settings.
- [Settings](https://github.com/lballabio/QuantLib/blob/2bcbddf312d9f783f26e7cad76c14dcd6f06f6e8/ql/settings.hpp)
  and fixing repositories provide ambient context. Explicit valuation dates
  and market snapshots make scenario and exposure calculations easier to isolate.
- The central `Real` alias and virtual interfaces differ from per-kernel scalar
  generics. Rust monomorphization allows f64, forward duals and reverse variables
  to coexist, but it can increase compilation time and generated code size.
- Polymorphic cashflow legs prioritize extensibility. Resolved contiguous arrays
  can reduce indirection in repeated pricing, at the cost of additional lowering
  logic and carefully maintained event/convention contracts.

These trade-offs motivate ql-rs's explicit resolved contracts, immutable market
inputs, generic numerical kernels and per-portfolio cache.
