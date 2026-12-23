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
institutional risk layer, `OREAnalytics` cleanly separates portfolio analytics
(CRIF-based ISDA SIMM and IM Schedule, pathwise dynamic SIMM and SA-CCR/SA-CVA
CRIF generation, Standardized Market Risk Capital, multi-state credit-rating NPV
aggregation, CSA collateral accounts, netting-set XVA allocation, regression and
Delta-Gamma VaR Dynamic Initial Margin, stochastic-credit wrong-way-risk XVA,
multi-rating credit migration, computation-graph AAD XVA, zero-to-par
sensitivity conversion, EWMA historical scenario generation, par-to-zero stress
conversion, constituent credit-index CS01/JTD decomposition, Taylor P&L explain,
and VaR/ES/SIMM backtesting) from product pricers, while `QuantExt` and `Strata`
keep regional, cross-asset, and structured conventions explicit
(Jarrow–Yildirim 2F inflation and shifted CIR++ credit with factor projection,
state-conditional cross-asset implied term structures and LGM equity options,
Andersen–Buffum defaultable equity jump-diffusion, KLS shifted-SABR PDE
densities, Carr–Madan static-arbitrage checks, and put–call-parity option
surface stripping, ANBIMA Business/252 CDI compounding, Deliverable Swap Future
receiver-swap normalization, arithmetic-average OIS `rate_cutoff` lock-out,
weekly Wednesday SIFMA/BMA resets, Bermudan knock-out swaps and rate digitals,
LGM callable/putable risky bonds and multi-issuer bond baskets,
front-end-protected credit index options, seasoned commodity APO/spread/swaption
schedules, APO volatility surfaces, and average-basis forward curves, MtM-reset
XCCY swaps, FX KIKO/KOKI barriers, and calendar/event FX vol time weighting,
path-dependent accumulator/TARF redemption caps, worst-of basket swaps,
strike-resettable options, forward volatility agreements, auto-delta hedging,
multi-leg notice periods, and bond TRS/repo settlement lags).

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
  ownership. Keeping every Rust `src/*.rs` file modularized below 5,000 lines
  across focused domain submodules (including `tape/*`, `calibration/*`,
  `risk/*`, `cdo/*`, `barrier/*`, `cliquet_extensible/*`, `convertible_bond/*`,
  `mbs_and_cpi/*`, `equity/*`, `allocation/*`, `risk_measures/*`, `afv/*`,
  `clause_redemption_reset/*`, and `relative_value/*`, alongside
  collateral/WWR, execution, and econometrics modules) preserves clear module
  boundaries, while fallible `<T: Real>` kernels guard active AD tape state
  with `TapeScope::rollback_on_err`.

These trade-offs motivate ql-rs's explicit resolved contracts, immutable market
inputs, generic numerical kernels, modular crate layout and per-portfolio cache.
