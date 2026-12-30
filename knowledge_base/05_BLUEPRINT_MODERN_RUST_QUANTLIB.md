# From contract to portfolio risk

Start with the [crate map](../README.md#find-a-crate) to find the owning library.
This guide follows the inputs, prices and sensitivities that cross crate
boundaries. It uses two swap workflows because a dated contract with historical
fixings and a projection-only calibration instrument need different inputs.

```text
contract + calendars  →  schedules, fixings and payment dates
quotes + conventions  →  calibrated curves and surfaces
resolved cashflows + market + engine  →  price and local risk
local risk + calibration derivatives  →  quote risk
scenario prices + settlement and netting rules  →  exposure and margin
```

## Price a dated swap

1. Build a [`VanillaSwapSpec`](../crates/ql-instruments/src/swap.rs) with the
   effective and termination dates, calendar, tenors, payment convention,
   day counters and side. `ql-time` generates the schedules. A stub may need
   a coupon reference period to calculate interest.
2. Use `try_resolve_dated` with the rate index and coupon forecast convention.
   The resulting `DatedIborSwap` retains fixing, accrual and payment dates.
   At pricing, pass an `IndexMarket` with the as-of date, `IndexFixings`,
   `FixingPolicy`, projection curve and its clock. Pass the discount curve,
   discount clock and `SwapValuationDates` separately.
3. Check entitlement before requesting past fixings. A paid coupon contributes
   neither cash nor a fixing requirement. A fixed but unpaid coupon still
   needs discounting. A historical rate carries no projection-curve risk.
   A future floating payment can depend on both curves.
4. For a payer receiving the floating leg, subtract the fixed leg from the
   floating leg. With a nonzero fixed annuity, reinserting the reported par
   fixed rate should produce zero NPV. The
   [dated swap tests](../crates/ql-instruments/tests/dated_ibor_swap.rs)
   check both sides, a fair spread and bucket sensitivities.

For a projection-only swap whose curves share a reference date,
`VanillaSwapSpec::try_resolve` stores the dates, notionals, fractions and
precomputed times in two [`ResolvedCouponLeg`](../crates/ql-instruments/src/legs.rs)
values. Keep the rows of these parallel arrays aligned. Resolve again if the
calendar, schedule or reference date changes. Repricing with a new rate at the
same dates can reuse the schedule.

## Reprice a calibration instrument as a trade

The [multi-curve portfolio](../crates/ql-portfolio/src/multicurve_dag.rs)
represents calibration inputs and priced positions separately.

- Create a `MultiCurveGroupSpec` and add instrument and quote pairs in feed
  order. For example, an overnight curve can use a deposit and OIS swaps.
  A `MultiCurveInstrument::DiscountedIrs` can solve for a second curve while
  discounting on the first. Its pillar curve identifies the parameter being
  fitted. Keep quote transforms, instruments and reference dates together.
- Put the group into a `MultiCurveMarketSnapshot`. Its `RiskFactorLayout`
  locates each group’s quotes and the direct factors for FX, equities,
  volatilities and correlations. A model setting can invalidate prices
  without having its own quote bucket. LGM reversion is one example.
- Create a `MultiCurveTrade::MultiCurveIrsSwap` at the par quote. Match the
  curve indices, dates, frequencies and day counters to the helper. Changing
  only the notional should rescale cash and quote risk together. A 1 bp shift
  in a decimal rate is 0.0001. Check the instrument’s native quote units before
  applying that shift.

The [projection helper](../crates/ql-curves/src/bootstrap.rs) calculates
interest per unit notional. For an index period `[a,b]` and projection
reference date `r`, let `u = max(a,r)`. With projection discounts `P`, the
contribution before discounting is

```text
(P(u) / P(b) − 1) × index_fraction(a,b) / index_fraction(u,b).
```

The curve clock locates `P`. The index clock annualizes the projected growth.
For a future period the fraction ratio is one. For a crossing period this
projection-only convention applies the remaining-period rate to the full
accrual. A coupon still due with no remaining projection period needs another
source of rate information. Use the dated workflow for actual fixings.
The discount reference date determines whether a payment has settled.

## Differentiate the price

[`MultiCurveSystem`](../crates/ql-curves/src/multicurve_system.rs) solves the
calibration equations. If `F(θ,q) = 0` is regular at the solution, the parameter
Jacobian satisfies `Fθ × dθ/dq = −Fq`. Use `try_jacobian_dtheta_dq` to inspect it.
The quote Hessian includes both the curvature of the valuation and the curvature
of the calibrated parameters. Bump the input quote and recalibrate when checking
either order by finite differences. A bump to a fixed curve node tests a
different derivative.

[`ql-ad`](../crates/ql-ad/src) carries values through the kernels in `ql-math`
and the pricers. Choose the derivative representation at the call site.

| Need | Representation | Check |
|---|---|---|
| A price or a reference calculation | `f64` | Units, sign and analytical limits |
| A small set of forward sensitivities | `Dual<N>` or `Dual2<N>` | Directional slopes and mixed curvature |
| A derivative of a differentiated function | `Jet1<T>` | Request the full `Real::derivative_order()` including the inner type |
| Many input derivatives of a scalar output | `TapeVar` and `TapeScope` | Independent variables with identical values can have different risk |
| Independent scenarios or paths | SIMD kernels where supported | Branches, inactive and trailing lanes, reduction order |

Primal comparisons decide financial branches. Use `Real::same_value_and_risk`
when combining equal inputs could otherwise discard different derivatives.
Use `TapeScope::probe` for trial evaluations whose records must be discarded,
and `TapeScope::rollback_on_err` for a checked calculation whose successful
result belongs to the caller’s tape. See the [implicit calibration](../crates/ql-ad/tests/implicit_calibration.rs)
and [checkpoint](../crates/ql-ad/tests/checkpoint_sweep.rs) tests.

## Update a portfolio

The smaller [`PortfolioDag`](../crates/ql-portfolio/src/dag.rs) consumes
`MarketSnapshot` and uses `CurveCacheFingerprint` for the curve system.
Compare `try_evaluate_portfolio_typed` with `try_evaluate_portfolio_uncached_typed`
after a quote, contract or market-data change.

`MultiCurvePortfolioDag::evaluate_portfolio` returns NPV and quote deltas.
`evaluate_with_quote_hessian` also requests the second-order matrix.
The engine validates the snapshot and unique trade IDs, stages changed curve
groups and valuations in parallel, then maps the local derivatives into the
current layout. It accumulates results in caller order. It updates the market,
cache and rebuild counters only after checking the aggregate and the counters.
A price cached without a Hessian may need recomputation for the second call.

The [multi-curve tests](../crates/ql-portfolio/tests/multicurve_dag.rs) change
one input at a time, reorder trades, compare warm and fresh results and check
that rejected changes leave the last usable marks intact. For a P&L explanation,
also check that consecutive snapshots refer to the same instruments in each
bucket. The same number of quotes can describe different contracts.

## Choose a pricing engine

Use the contractual terms and the available market data to choose the engine.
`ql-models` supplies stochastic dynamics, `ql-vol` surfaces and inversion, and
`ql-levy` characteristic functions and transform prices. `ql-pde` evolves a
grid and `ql-mc` samples paths. Test spatial and temporal refinement separately.
For a simulation, keep the path stream, observation schedule and estimator
fixed when comparing prices or Greeks. `ql-dml` adds regression, hedging and
statistical estimates. Its primal-dual FBSDE gap is a signed diagnostic subject
to sampling and discretization error.

`ql-rates`, `ql-fixed-income` and `ql-inflation` handle rate options, bonds
and indexed cashflows. `ql-credit` models default and migration. `ccb` resolves
convertible and exchangeable bond terms, including exercise priority, notice
and delivery. `ql-fx`, `ql-commodities` and `ql-exotics` cover currency,
commodity and path-dependent products. See the
[validation guide](08_MODEL_VALIDATION.md) for engine-specific identities
and the [numerical methods](04_SOTA_QUANT_COMPUTING_PARADIGMS.md) for algorithms.

## Follow a scripted payment into exposure

[`ql-scripting`](../crates/ql-scripting/src) parses a chronological event
program. `compile_dsl_fuzzy` checks the schedule and slot requirements.
A single-path evaluator can call a discount-factor function at a supplied time.
Batch regression is needed for `Exercise` and `CondExp`. A positive smoothing
width changes the payoff near a decision boundary.

For a `SavineDslNote` or a CAM scripted trade, check every branch with
`DslEvent::validate_payment_times`. A payoff fixed at year one and paid at
year 1.5 uses the year-one observation and remains an unpaid claim until
settlement. The low-level evaluator also supports synthetic state probes.
Those internal discount times have no contractual entitlement meaning.

[`CrossAssetAmcCubeEngine`](../crates/ql-xva/src/cam_amc_cube.rs) prices
trades on simulated scenarios. A [`NpvCube`](../crates/ql-xva/src/cube.rs)
indexes netting sets, observation times and paths. Keep the legal set,
reporting currency, collateral agreement, payment dates and margin timing
explicit before calculating XVA or capital. Generated SIMM sensitivities
must match the requested Call or Post side.

## Read the result

`ql-terminal` renders a market scenario and can flag prior marks or unavailable
results. A weighted tab score may combine different display units. Use the
individual report for a monetary price or a regulatory amount.
`ql-benches` compares implementations under a fixed workload. A parity check
tests numerical agreement for that workload. Economic validation also needs
independent identities or reference prices.

For public error behavior see the [failure contracts](../docs/API_FAILURE_CONTRACTS.md).
For the scope of named estimates see the [approximation notes](../docs/ANALYTICAL_APPROXIMATIONS.md).
For the workload registry and timing protocol see the [benchmark methodology](07_BENCHMARK_METHODOLOGY_AND_STUDY.md).
