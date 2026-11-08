# C++ QuantLib architecture: contracts and trade-offs

Scope: source inspection of [QuantLib at bf35b19a](https://github.com/lballabio/QuantLib/tree/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b).
These observations are about that revision and selected APIs, not a claim that
all QuantLib configurations behave identically or cannot be modernized.

## Domain structure worth retaining

QuantLib separates contractual instruments from pricing engines. Its time and
cashflow layers encode schedules, business-day adjustment, stubs, fixing dates,
ex-coupon periods and day-count conventions. Those conventions are substantive
financial behavior, not incidental object-oriented plumbing. In particular,
Actual/Actual ICMA needs reference periods; overnight coupons distinguish
lookback, lockout and observation-shift rules.

The numerical layers separate term structures and calibration helpers from
models, stochastic processes and engines. Finite-difference pricing separates
meshers, operators, boundary/step conditions and splitting schemes. The test
suite is useful comparative evidence, but this workspace's benchmark harness
does not execute it or certify equivalent product coverage.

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

These trade-offs motivate ql-rs's explicit resolved contracts, immutable market
inputs, generic numerical kernels and per-portfolio cache. They do not establish
universal speedups, thread-safety failures, or financial superiority.
