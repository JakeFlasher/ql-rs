# Model validation examples

Start with the model's contract, then check a case whose answer follows
from a separate calculation. Each section links to the executable tests
and to the paper, market notice or source implementation used to check
the convention. The [analytical notes](../docs/ANALYTICAL_APPROXIMATIONS.md)
give the assumptions behind the dashboard examples. The
[API guide](../docs/API_FAILURE_CONTRACTS.md) covers typed errors and
compatibility entry points.

Run a linked suite by using its file stem as the test target. For example,

```sh
cargo test --locked -p ql-ad --test ad_suite
cargo test --locked -p ccb --test ccb_limit_vwap_suite
cargo test --locked -p ql-xva --test frtb_ima_attribution_suite
```

## Prices, dates and exercise

**Market calendars.** [The dated controls](../crates/ql-time/tests/confirmed_market_dates.rs)
record specific closures and extraordinary trading days. The
[calendar comparison](../crates/ql-time/tests/wave14_calendars.rs)
tests these exceptions separately and retains the original C++ masks
for other dates.

* Istanbul counts half sessions. A cancelled session counts as closed.
  Check the [equity schedules](https://borsaistanbul.com/en/official-holidays)
  and [February 2023 suspension](https://www.kap.org.tr/tr/Bildirim/1111497).
* Russian settlement uses a five-weekday calendar with the applicable
  [holiday transfers](https://www.cbr.ru/eng/other/holidays/). An exchange
  trade date can cover only some markets. For example,
  [MOEX on 9 March 2022](https://www.moex.com/n44768) requires a more
  specific calendar to infer an individual equity's availability.
* For Toshkent check [exchange notice 4451](https://www.uzse.uz/boards/4451?locale=ru)
  and the [2026 working-day transfers](https://www.president.uz/ru/lists/view/8832).
  Where no separate exchange bulletin is available, the calendar uses
  published shifts for the five-day working week.
* One-off events include [South Africa's 2019 election](https://www.gov.za/sites/default/files/gcis_document/201902/42250proc9.pdf)
  and [Botswana's December 2021 and January 2022 closures](https://www.bse.co.bw/wp-content/uploads/2021/12/28-DECEMBER-2021-04-JANUARY-2022-DECLARED-PUBLIC-HOLIDAYS-AND-NON-TRADING-DAYS-ON-THE-BSE.pdf).

[Exchange calendars in the Americas](../crates/ql-time/tests/americas_calendar.rs)
and [Europe](../crates/ql-time/tests/european_calendars.rs) also check the
sessions immediately before and after each closure. A trading-day exception
does not by itself change the bank settlement calendar.

| Market | Dates and independent evidence |
|---|---|
| Mexico | [CNBV, Article 1 VI](https://sidof.segob.gob.mx/notas/docFuente/5159251) adds 17 September 2010. The next session after 15 September was 20 September. |
| São Paulo | [B3 historical quotations](https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/cotacoes-historicas/) show no session on 20 November 2006 or 12 June 2014. [B3's 2020 notice](https://www.b3.com.br/pt_br/noticias/funcionamento-da-b3-8AE490C97215B74E0172959F18F11323.htm) keeps 9 July and 20 November open. |
| Santiago | [Law 19.668](https://www.bcn.cl/leychile/Navegar/imprimir?idNorma=160270&idVersion=2000-03-10) and the [2007 change](https://www.dt.gob.cl/portal/1627/w3-article-94670.html) distinguish the Corpus Christi Mondays in 2000–06 from the 16 July holiday. [Two additional closures](https://www.dt.gob.cl/portal/1627/w3-article-98314.html) fall on 17 and 20 September 2010. |
| Vienna | The [2018 index calendar](https://www.wienerborse.at/indizes/indexberechnung/berechnungskalender/berechnungskalender-2018/#page=1) and [2019 trading change](https://www.wienerborse.at/en/news/vienna-stock-exchange-news/vienna-stock-exchange-extends-trading-schedule-from-2019-onwards/) support the holiday regime change. The 2017, 2018 and 2019 trading calendars have 247, 247 and 252 sessions respectively. |
| Prague and Zagreb | [Prague's calendar](https://www.pse.cz/userfiles/related_documents/en/trading-calendar-PSE2020.pdf) closes 31 December 2020. [Zagreb's resolution](https://zse.hr/UserDocsImages/euro/2022-09-08%20-%20Resolution%20on%20amendments%20to%20the%20trading%20calendar%20in%202022.pdf?vel=145793) closes 29–30 December 2022 for the euro conversion. |

**Floating coupons and scaled settlement.** For projection discount factors $P^f$, the simple
index forward is $(P^f(a)/P^f(b)-1)/\tau_{index}(a,b)$. Evaluate the
curve on its own time scale. Use the index day count for the denominator.
For a projection-only coupon crossing the projection reference date, use
that reference date for the remaining forward. Apply the rate to the full
index accrual. Exclude payments on or before the discount reference date.
A contract requiring a historical fixing must supply it.
[Reprice at the calibration quote](../crates/ql-portfolio/tests/multicurve_dag.rs)
with an ACT/360 index and an ACT/365F curve. Revalue again with an
empty cache after changing one curve, an FX quote or trade order.
Compare [Bianchetti, equations 4–5 and 13–15](https://arxiv.org/pdf/0905.2770v4#page=8)
and [Strata's index forecast](https://github.com/OpenGamma/Strata/blob/171b1c3c9347e36534f014779064b1ff1bc19216/modules/pricer/src/main/java/com/opengamma/strata/pricer/rate/DiscountIborIndexRates.java#L154-L187).

**Quote identity.** [The P&L tests](../crates/ql-portfolio/tests/orea_par_pnl_and_backtest.rs)
reject a historical comparison after the one- and two-year instruments
change places. Reordering the quotes with their helpers can preserve price
while assigning the shocks to the wrong sensitivities. In
[the par stress tests](../crates/ql-portfolio/tests/scenario_and_par_stress.rs)
a custom price of 2.0 points represents 2%. For the same payoff the first
and second sensitivities per point equal the decimal-rate sensitivities
divided by 100 and 10,000 respectively.

The [institutional desk](../crates/ql-terminal/tests/institutional_orea_desk.rs)
can also compare two same-day valuations with every quoted value held fixed.
Change one LGM reversion or the swap fixed-leg day count. Check that the
quote contribution is zero and that the unexplained amount matches the
sum of independently repriced trade changes. With simultaneous market
moves, `explain_stress` requires the same definitions as `explain_clean`.

**Weekly resets.** Under [Fannie Mae 31398ACB6 section 8(d)](https://capitalmarkets.fanniemae.com/media/1351/display#page=3)
the Wednesday determination and Thursday reset roll independently.
In July 2007 both fall on Thursday the 5th. In the
[frozen-coupon test](../crates/ql-instruments/tests/bma_calibration_and_frozen_coupon.rs)
a 4% fixing applies for seven of 92 days and 3.57% for the other 85.
The average exceeds 72% of a 5% LIBOR fixing and suppresses the coupon.
[Ordinary BMA averaging](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/cashflows/averagebmacoupon.cpp#L49-L80)
uses consecutive index value dates.

**Settlement.** [The OIS/IBOR settlement suite](../crates/ql-instruments/tests/settlement_flows.rs)
verifies notional-scale preservation, opposite-sign ex-coupon carry,
holiday SOFR four-day simple deposits, distinct BCB DI close and
availability cuts, second-order scaled cash risk, and `TapeScope` rollback
on true cash overflow.

**Calls and puts.** In [the convertible controls](../crates/ccb/tests/afv_settlement.rs),
a senior call at 120 caps a put at 150. When conversion delivers 140 in
shares, the holder gets 140. Contractual accrued cash of 6 raises that
package to 146. Base the coupon on principal still outstanding at the
election. A later principal repayment leaves it unchanged. For 100 shares
outstanding, 10 base shares, 20 make-whole shares, no treasury shares
and a stock price of 14, [the block dilution check](../crates/ccb/tests/ccb_lifecycle_suite.rs)
gives $30 \times 14 \times 100 / 130$. See the
[exercise equations and notice clock](../docs/ANALYTICAL_APPROXIMATIONS.md#convertible-calls-and-conversion).

**Pending delivery.** With a fixed-claim call, default through the final
conversion close takes precedence over that close and applies recovery to
the outstanding principal. A later default through payment uses the dirty
cash claim. A cash-only election fixes the claim immediately. The
[notice tests](../crates/ccb/tests/afv_settlement.rs) count trading sessions
over 252. Use a continuing-bond engine for intervening installments or
rights. [Grau, Forsyth and Vetzal, section 3.1](https://cs.uwaterloo.ca/~paforsyt/call_notice.pdf#page=5)
distinguish announcement and redemption. The recovery basis here follows
the [institutional game](../crates/ccb/tests/ccb_lifecycle_suite.rs).
For an existing holding, roll the lifecycle with its cash and delivery
history. A fresh resolution initializes the original face.

**Closing history.** A [published call waiver](https://static.cninfo.com.cn/finalpage/2024-12-10/1221978907.PDF#page=3)
uses eligible trading closes and restarts the count at the first close
after the waiver. In [the VWAP engine](../crates/ccb/tests/ccb_limit_vwap_suite.rs),
turnover and volume set the reset price. Resolved closing prices seed each
exercise counter. An absent history starts empty. A weekend-only call
cannot redeem a 200 cash claim at 120. With a known quote, interpolate the
continuation before comparing today's claims. If a reset can take effect
today, perform that comparison for each possible strike before weighting
the outcomes by approval probability. Point-date resets, mandatory
exchanges, make-whole awards, and defaults on non-trading days roll to the
`Following` session. Future decisions still require mesh convergence
checks.

**Multi-block lending cash ledger.** In [the governance suite](../crates/ccb/tests/ccb_governance_suite.rs),
post-record-date bond transfers record the coupon once and settle
subsequent exercise ex-coupon so the coupon cannot be paid twice. A
caller-supplied `claim_id` beginning with `"default:"` cannot bypass
default recovery haircuts, and opening states skip historical coupons
with `payment_date < valuation_date`. Cash growth, large-principal
repayment, default pro-rata caps, and clean-put accrued rebasing use
exact `BigRational` scaling so settled `Fen` amounts fit without `u128`
overflow, while duplicate, unknown, or late coupon record dates are
rejected.

**Inflation-linked bonds.** A nominal call at 105 and an indexed put at
95 can cross when the CPI ratio reaches 1.15. [Both pricing paths](../crates/ql-inflation/tests/sv_jy_inflation.rs)
reject mixed units at a simultaneous exercise. Same-unit rights need a
common discount and a put strike no greater than the call strike.

**Autocalls.** In [the path checks](../crates/ql-exotics/tests/exotics_suite.rs),
keep the initial fixing unchanged when bumping today's stock. At a trigger
of $90/110$ the quotient of spot 90 and fixing 110 is a contact. Premature
rounding of the reciprocal can change the coupon. Check coupon memory and
termination separately. [Chakrabarti et al., section 5.1](https://arxiv.org/pdf/2012.03819#page=15)
give an example of a fixed-reference autocall.

## Numerical controls

**Derivatives.** A value-dependent branch must see the same quotient in
ordinary and differentiated evaluation. In binary64, `1.5 / 10 > 0.15`
is false. Compare the [scalar tests](../crates/ql-ad/tests/ad_suite.rs)
with [CppAD's value evaluation](https://github.com/coin-or/CppAD/blob/dad61a54c56366b07e8dd8181f41f27edd5e28c8/include/cppad/core/div.hpp#L12-L17).
Test every derivative lane explicitly. A `Jet1` over `Dual` carries a
mixed second derivative. Over `Dual2` it can require three orders.
Use [the nested checks](../crates/ql-ad/tests/jet.rs) and
[checkpoint tests](../crates/ql-ad/tests/checkpoint_sweep.rs) to verify
that a rejected trial restores the caller's recording.

**Scripted cash.** In [the script tests](../crates/ql-scripting/tests/multi_ccy_simd_amc_aad.rs)
sum payments of `1e16 × S`, `0.5 × S²` and `−1e16 × S` at unit FX and
unit discount. At `S = 1` the result, delta and curvature are 0.5, 1 and 1.
The compiler carries rounding residuals within a payment group. It rounds
the nested block or event before combining it with the next subtotal.
A single residual can still lose information across several extreme scales.
The [payment-date controls](../crates/ql-portfolio/tests/multicurve_dag.rs)
reject even an unselected branch that settles before observing the price.
Compare [ORE's payment handler](https://github.com/OpenSourceRisk/Engine/blob/9453346261be64ca8cc9348f28b0a7d908bbeef7/OREData/ored/scripting/scriptengine.cpp#L733-L747)
and [Ogita, Rump and Oishi, section 4](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf#page=9).

**Matrix exponentials.** Set `A = 4J` where every entry of the five-by-five
matrix `J` is one. Since `J² = 5J`, each off-diagonal entry of `exp(A)`
equals `expm1(20)/5`. The [matrix tests](../crates/ql-math/tests/mvn_expm_aaa.rs)
exercise scaling by the 1-norm of 20, as well as derivatives with input
directions of very different magnitude.

**Primal-dual diagnostics.** In [the FBSDE tests](../crates/ql-dml/tests/nonlinear_fbsde.rs)
a one-step martingale stock starts at one, volatility is 0.5 and the driver
is `−0.5y + abs(z)`. The implicit Euler value for terminal stock is
`(1 + 0.5)/1.5 = 1`. Combining a continuous drift change with an implicit
discount gives `exp(0.5)/1.5`, about 1.09915, even before sampling.
The signed gap can reflect this difference. The comparison assumptions
in [Bender, Schweizer and Zhuo, section 2](https://arxiv.org/pdf/1310.3694)
matter when interpreting the two estimates.

**Option tails.** The direct [Black formula in PyFENG](https://github.com/PyFE/PyFENG/blob/c3e2e21fdcb0a54e2f82186524a98321f1802b5c/pyfeng/bsm.py#L32-L61)
is useful at ordinary scales. Near cancellation, compare a direct
positive-payoff integral in higher precision, put–call parity and a
price-to-volatility round trip. A rounded zero option value can retain
representable risk. The [Black](../crates/ql-vol/tests/black_tails.rs)
and [normal](../crates/ql-vol/tests/bachelier_tails.rs) fixtures cover
short expiries, tiny time value and changes of cash units.

**Displaced and indexed prices.** For a cash premium just below the cap,
compute the remaining distance before rounding the displaced forward.
[Optionlet](../crates/ql-vol/tests/optionlet_model.rs) and
[year-on-year](../crates/ql-inflation/tests/yoy_optionlet_stripper.rs)
inversions test this boundary. In [the CPI surface tests](../crates/ql-inflation/tests/cpi_vol_surface_and_dodgson_kainth.rs)
move a trade's base level by one representable step. Even near a
zero annual strike, standalone and coupon valuations should agree on the
same growth and on which base supplies the sensitivity.

**ABCD trough and variance surfaces.** In [the ABCD cancellation tests](../crates/ql-vol/tests/abcd_cancellation.rs),
`AbcdFunction` resolves stationary-trough sign at the last quote increment
($u^* = 1/c - a/b$) and preserves positive trough minima, definite
integrals, variances, and `Dual2` curvature against 112-digit references
(Rebonato, 2002). In [the piecewise variance surface tests](../crates/ql-vol/tests/piecewise_variance_surface.rs),
`PiecewiseBlackVarianceSurface` preserves annual calendar slopes
(`dw_dt`), Dupire local volatility, and `Dual2` quote/time cross-risk
across adjacent `next_up()` tenors and subnormal clocks while restricting
coincident-knot risk to the minimizing tenors.

**Spreads.** With identical legs, the call payoff is exactly
$\max(-K,0)$. A projected exercise rule must compete with always and
never exercising. This is a deliberate correction to
[QuantLib's Bjerksund–Stensland approximation](https://github.com/lballabio/QuantLib/blob/9e995ba5dd561efac84c52935e3418df62ce23b4/ql/pricingengines/basket/bjerksundstenslandspreadengine.cpp#L35-L62).
Compare the [dated strips](../crates/ql-commodities/tests/kluge_spread_and_dated_options.rs)
with the [lower-bound fixtures](../crates/ql-commodities/tests/spread_reports.rs)
and [Caldana and Fusai, Table 1](https://openaccess.city.ac.uk/id/eprint/5993/1/general_closed_form_Spread_option_v0_18_proof.pdf).
The legacy Dempster–Hong report uses the one-dimensional conditional
lognormal control in [the paper](https://www.statslab.cam.ac.uk/~mrt31/CFR/publications/content/papers/ghspread.pdf).
It does no FFT. The reported difference from Kirk is measured at the
same inputs. For bivariate integration compare the published cases in
[Choi, section 6.1](https://arxiv.org/pdf/1805.03172#page=16) and condition
on the other leg as an independent check. The new
[`PearsonQuadrature::Automatic` default](../crates/ql-exotics/src/spread_engines.rs)
integrates over relevant exercise regions. The explicitly selected rules
retain their supplied integration controls.

**Energy spikes and Kluge spreads.** The [jump-process tests](../crates/ql-commodities/tests/power_vpp_jump_ou.rs)
integrate seasonal OU variance over a step and compare two adjacent steps
with their union. At a seasonal minimum the leading term is
$\pi^2\Delta t^3/3$. For many jumps, compare the price against a
Poisson/Erlang mixture before testing the exercise grid.

In the [Kluge spread tests](../crates/ql-commodities/tests/kluge_spread_and_dated_options.rs)
project the centered gas state onto the power state and a residual.
Perfect instantaneous correlation collapses a state dimension only when
the OU decay rates also agree. With different rates the residual retains
a drift depending on the first state. See [Reisinger, Theorem 3.1](https://arxiv.org/pdf/1605.06348)
for the limitations of local diffusion stencils.

Check refinement even when the solver returns a finite price. In the
two-exercise fixture with unit correlation and active spikes, conditioning
on the first jump state gives 0.08611707. A coarse 10-step grid with 11 spike
nodes gives about 0.10578, above the sum of the two European prices.
With 160 steps, 121 diffusion nodes and 161 spike nodes the result is 0.08645.
The coarse grid does not provide a price bound.

**Macroeconomic equilibrium and SDF controls.**

* [Consumption-preference tests](../crates/ql-models/tests/consumption_preferences.rs)
  verify Campbell–Cochrane, Epstein–Zin/Weil across unit EIS, Abel,
  Routledge–Zin state ties, Tallarini wealth Euler equations,
  [Yogo](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/0506.pdf#page=53)
  durable-consumption CCAPM reductions,
  [Constantinides](https://static.stevereads.com/papers_to_read/habit_formation_equity_premium.pdf#page=15)/Sundaresan
  internal-habit Sharpe parity and infeasibility rollback, and
  Hansen–Sargent–Tallarini drift distortion.
* [Production-identity tests](../crates/ql-models/tests/production_identities.rs)
  check nominal-debt repricing, [Belo–Lin–Bazdresch](https://www.anderson.ucla.edu/documents/sites/about/clubs/asam/3-Labor-Hiring-Investment-and-Stock-Return-Predictability-in-the-Cross-Section.pdf#page=17)
  marginal factor $q$ with 1% monthly quit replacement,
  [Belo–Lin–Vitorino](https://www.maria-ana-vitorino.com/docs/BeloLinVitorino2014.pdf#page=10)
  brand marginal $q$ and value share, [Kuehn–Simutin–Wang](https://www.ecgi.global/sites/default/files/A%20Labor%20Capital%20Asset%20Pricing%20Model.pdf#page=16)
  job-finding rates, [Eisfeldt–Papanikolaou](https://dimitris-papanikolaou.github.io/website/assets/papers/OrganizationCapital.pdf#page=15)
  negative frontier-shock exposure, and [Lin–Palazzo–Yang](https://business.gwu.edu/sites/g/files/zaxdzs5326/files/Xiaoji%20Lin%20-%20GWSB%20Finance%20Department%202018%20Seminar%20Series%20paper.pdf#page=14)
  vintage capital inversion with tape rollback.
* [Intermediary-cycle tests](../crates/ql-models/tests/intermediary_cycles.rs)
  validate [Drechsler–Savov–Schnabl](https://pages.stern.nyu.edu/~asavov/alexisavov/Alexi_Savov_files/DepositsChannel.pdf#page=16)
  CES deposit flows and verify the [Jermann–Quadrini (2012)](https://faculty.marshall.usc.edu/Vincenzo-Quadrini/papers/CSpap.pdf#page=7)
  linearized binding-enforcement $4\times 4$ SDA solver against an
  independent complex-step eigenvalue reference, `Dual2`/reverse-tape
  Hessians, independent shock additivity, and rollback on inadmissible
  inputs.
* [Wachter controls](../crates/ql-models/tests/analytical_valuation.rs)
  test a single fixed disaster size. For the unlevered consumption claim,
  $P/D=1/\beta$ and $b_{\rm eq}=0$. For [the power-dividend claim](https://doi.org/10.1111/jofi.12018)
  with annual consumption growth 0.0252, $\beta=0.012$, leverage 2.6
  and a fixed 25% contraction, the test gives $b_{\rm eq}=-10.99012381$
  and an instantaneous premium of 0.04962054. Replacing only the contraction
  with 22% makes the perpetual integral diverge. This differs from a model
  using the paper's empirical distribution of disaster sizes.
* [Long-run-risk tests](../crates/ql-models/tests/long_run_risk.rs) and
  [the calibration example](../crates/ql-models/tests/analytical_valuation.rs)
  solve for the consumption and market price coefficients separately.
  The [Bansal, Kiku and Yaron calibration](https://cfr.ivo-welch.info/published/papers/cfr-005.pdf#page=11)
  gives 161.7408, 204.7240 and 276.0317 bp per year from contemporaneous
  growth, long-run growth and variance news. Their sum, 642.4965 bp, can be
  checked against the [replication notebook](https://github.com/killianpzk/long-run-risks-replication/blob/4b54865656f61f29f02314350dad6f8e766db533/Replication_Project_LongRunRisks_Pliszczak.ipynb).
  When several market roots exist, the solver selects the first increasing
  crossing.

**Credit tranches, ISDA bootstrap and JLT migration.**

* [Tranche tests](../crates/ql-credit/tests/affine_and_structural_cdo.rs)
  partition the portfolio loss into nonoverlapping layers. Expected loss
  in each layer lies between zero and its width. The Gamma integrated
  hazard is a large-pool construction related to
  [Mai, example 4.3.4](https://mediatum.ub.tum.de/doc/969547/868035.pdf#page=102).
  The Gaussian large-pool calculation uses the expected-loss definition
  of leverage in [Gibson](https://www.federalreserve.gov/pubs/feds/2004/200436/200436pap.pdf).
  Equity correlation relief is the negative correlation derivative of
  equity loss. Under Duffie–Gârleanu affine jump intensities, terminal
  loss support endpoints wipe out tranches within `[0, L_min]` and leave
  tranches in `[g, 1]` with zero expected loss. Under Duffie–Saita–Wang
  doubly-stochastic OU covariates, Cox survival strictly exceeds the
  plug-in marginal proxy ($\mathbb{E}[e^{-H}] > e^{-\mathbb{E}[H]}$) by
  Jensen's inequality for nonzero covariate volatility.
* [Hawkes count tests](../crates/ql-credit/tests/hawkes_dynamic_contagion_suite.rs)
  compare the numerical first moment with the model's expected count.
  A transform inverted at $n$ equally spaced frequencies returns the
  distribution of $C\bmod n$. The mass can still sum to one when large
  counts wrap around. In exact arithmetic the mean deficit divided by
  $n$ is $E[\lfloor C/n\rfloor]$, an upper bound on $\Pr(C\ge n)$.
  A caller requesting only a prefix receives the corresponding unconditional
  probabilities. See [Errais, Giesecke and Goldberg, equations 32–35](https://kaygiesecke.com/pdfs/affine-point-processes-and-portfolio-credit-risk-published-2010.pdf#page=11)
  for tranche payoffs and count inversion.
* [Dated CDS bootstrap tests](../crates/ql-credit/tests/dated_cds_bootstrap.rs)
  distinguish step-in coupons from same-day upfront cash. With a one-year
  zero-coupon contract, unit discounting, recovery of 0.2 and upfront
  `0.8_f64.next_down()`, the remaining loss gap is $2^{-54}$ using the
  exact binary64 inputs. Retain the gap to check the hazard and the
  quote derivative $2^{54}$.
* [JLT migration tests](../crates/ql-credit/tests/jlt_migration.rs) verify
  fractional recovery of Treasury, small step-ups and sparse multi-jump
  default paths. The absorbing row has no active risk. Compare conditional
  live rating weights and survival separately near certain default. With
  zero recovery and a 1,000 per year hazard, a one-year survival probability
  rounds to zero. A risk-free rate of −1,000 still leaves the risky zero at
  par. An active transition between disconnected ratings leaves this
  identity unchanged.
* [Base-correlation tests](../crates/ql-credit/tests/credit_suite.rs) fit
  both [DJ CDX tranche quotes](../docs/ANALYTICAL_APPROXIMATIONS.md#compact-credit-reports)
  at 2% annual hazard, 40% recovery and 3% discount rate. Direct integration
  of conditional capped loss against a standard normal gives correlations
  0.4857342902 and 0.6801455498. Linear interpolation and differencing
  the two equity legs give a 2–5% spread of 695.904686 bp. The slope
  with respect to the equity coupon is 0.2550371853 in matching rate units.
  A 150 bp equity coupon without the upfront payment is infeasible.

**Volatility.** For a one-year Merton contract with 52 returns, 20%
diffusion volatility, 2.615% carry and 0.65 jumps per year with log size
$N(-0.08,0.12^2)$, the [variance strike](../docs/ANALYTICAL_APPROXIMATIONS.md#volatility-and-variance-strikes)
is 0.05352000085942. Its square root is 23.13439%. Independently
integrating $2\mathbb E[V\exp(-u^2 V)]/\sqrt{\pi}$ over $u\geq0$
gives a volatility strike of 22.52027%. The [desk test](../crates/ql-terminal/tests/workstation_commodity_fx_and_vol.rs)
also checks 31% diffusion volatility. The [model controls](../crates/ql-vol/tests/forward_variance_reports.rs)
cover the no-jump atom, rare jumps, high intensity and one-sided risk.

The [realized-variation controls](../crates/ql-dml/tests/realized_variation.rs)
use the signed first return autocovariance $-a^2$ in
[Xiu's noise model](https://doi.org/10.1016/j.jeconom.2010.07.002).
At unit horizon $RV=IV+2na^2$, so $RV=0.96$, $n=3600$ and covariance
$-0.00012$ give $IV=0.096$. The covariance sensitivity is $7200$.
Quarticity sets the sampling error $\sqrt{2IQ/M}$. The
[range-covariance tests](../crates/ql-dml/tests/econometrics.rs) check
the triangular identity with 252-session annualization. The
[Markovian rough-volatility approximation](../crates/ql-models/tests/models_suite.rs)
matches $T^{2H}$ at the quoted expiry. This normalization alone does
not match every lag of the rough kernel. The
[skew-stickiness controls](../docs/ANALYTICAL_APPROXIMATIONS.md#rough-volatility-and-the-skew-stickiness-ratio)
distinguish the finite-factor and power-law limits.

## Capital and collateral

These checks apply to the stated Basel chapter versions and portfolio
inputs. The caller determines legal netting, collateral eligibility,
clearing exemptions and local supervisory treatment. Amounts in a single
calculation use one reporting currency.

**Buffers.** Use the smallest of CET1, Tier 1 and total capital surpluses
after their respective minimum requirements when computing available
risk-based headroom. The [buffer tests](../crates/ql-xva/tests/capital_buffers.rs)
probe both sides of each distribution band. For a G-SIB, compare the
risk-based and leverage-based restrictions and apply the stricter one.
For the same group, [RBC40.18–19](https://www.bis.org/committees/bcbs/basel-framework/standard/rbc/40/inforce/2019-12-15/published/2019-12-15)
uses the larger G-SIB or D-SIB surcharge in the risk-based test. Only the
G-SIB rate enters the half-sized leverage buffer. The calculation excludes
TLAC shortfalls. See [RBC30](https://www.bis.org/committees/bcbs/basel-framework/standard/rbc/30/inforce/2019-12-15/published/2019-12-15) and [LEV40](https://www.bis.org/committees/bcbs/basel-framework/standard/lev/40/inforce/2023-01-01/published/2020-03-27).

**Replacement cost and leverage.** Keep these quantities distinct.

| Calculation | Independent check |
|---|---|
| Margined SA-CCR | Calculate the margined and unmargined alternatives separately. Return replacement cost (RC) and potential future exposure (PFE) from the alternative with lower exposure at default (EAD). The [binding calculation](../crates/ql-xva/tests/xva_suite.rs) satisfies $EAD=1.4(RC+PFE)$. |
| Bermudan swaption | Exercise dates 1 and 2 years with a physical swap starting in 1.5 years give supervisory start 1 and option expiry 2. Pricing retains the swap's actual dates. [The opening builder](../crates/ql-xva/tests/dynamic_capital_kva.rs) needs signed marks before calculating collateral. |
| Leverage | For one eligible set with mark $V$, qualifying cash variation margin $M$ received by the bank and supplied PFE, add $1.4[\max(V-M,0)+PFE]$ to the nonduplicated base. An asset of 10, VM of 5 and PFE of 4 add 12.6. Posting 5 instead adds 26.6. [Independent collateral and unsettled calls](../crates/ql-xva/tests/dynamic_capital_kva.rs) do not count as transferred cash VM. |

See [CRE52.2, .10–14, .23 and .42](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05) and
[LEV30.14–16 and .24–27](https://www.bis.org/committees/bcbs/basel-framework/standard/lev/30/inforce/2023-01-01/published/2020-03-27). Compare the
[ORE aggregation](https://github.com/OpenSourceRisk/Engine/blob/9453346261be64ca8cc9348f28b0a7d908bbeef7/OREAnalytics/orea/engine/saccrcalculator.cpp#L272-L280)
and [Berrahoui, Islah and Kenyon, section 2.1](https://arxiv.org/pdf/1902.08405#page=4)
for the role of signed collateral.

**Collateral decisions.** In [the optimizer](../crates/ql-portfolio/tests/sa_cva_collateral_bnb.rs),
allocating desk inventory means posting it. For funding secured by
securities, measure exposure from the borrower's side. Reversing hedge
lots reverses marks, direction and signed sensitivities. Notional, fees,
market RWA and per-lot credit costs stay gross. Recompute the longest
remaining derivative after every decision for an unmargined Basel set.
The haircut uses the [CRE52.10 FAQ](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05) and
[CRE22.59](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/22/inforce/2023-01-01/published/2020-11-26)
with caps of 250 business days and 100%. Using 250 days per year,
retaining fractional days and using the supplied interval for an empty
set are local conventions.

**Margin transfers.** In the [rating-state snapshot](../crates/ql-portfolio/tests/smrc_and_multistate_npv.rs),
a 160 mark and a 30 receive threshold imply a 130 call. With a minimum
transfer of 10, transfer 130. At 40% recovery the default loss is 18.
A call of exactly 10 also transfers in full. Compare [CSA paragraph 2](https://www.sec.gov/Archives/edgar/data/1549785/000119312512420744/d420297dex103.htm).
Held independent collateral is separate. A supplied balance already
includes it. [Generated SIMM records](../crates/ql-xva/tests/dynamic_simm_and_crif.rs)
must match the selected Call or Post side. In mirrored records and FX
aliases, equal cash with independent active shocks is ambiguous. Verify the
derivatives of initial margin as well as the initial margin itself.

**Market risk.** The [desk and attribution controls](../crates/ql-xva/tests/frtb_ima_attribution_suite.rs)
distinguish three tests.

1. [MAR31.13](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/31/inforce/2023-01-01/published/2020-06-05) counts distinct observation days. In the
   fixed 365-day window use either 100 days or 24 days with four or more
   in every 90-day window. Retain the longest gap for diagnostics.
2. [MAR32.9 Table 1 and .18](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27) distinguish bank-wide
   multipliers from desk eligibility. Seven, eight and nine exceptions
   give 1.83, 1.88 and 1.92. The changes above 1.5 are 0.33, 0.38 and
   0.42. For each desk, take the larger exception count across actual
   and hypothetical P&L. An entirely absent actual series means 250
   unavailable observations. A constant rank series has no defined
   Spearman correlation.
3. [MAR33.42–45](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05) uses an additive backtesting change.
   Include default risk charge in eligible model capital $J$. With
   eligible standardized capital $B$ and amber share $x$, the surcharge
   is $H=0.5x\max(B-J,0)$. The amber share uses the sum of standalone
   standardised charges. For joint ineligible charge $C_U$ and all-desk
   standardised charge $A$, check $\min(J+H+C_U,A)+\max(J-B,0)$.
   A single desk must reproduce its standalone charge. When the two
   groups' standardised charges are additive this simplifies to
   $J+H+C_U$. Recompute the inputs in each attribution subset.

For curvature, a tie in both charge and signed sum selects down under
[MAR21.5](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/21/inforce/2023-01-01/published/2026-03-23). Compare the
[ORE implementation](https://github.com/OpenSourceRisk/Engine/blob/9453346261be64ca8cc9348f28b0a7d908bbeef7/OREAnalytics/orea/frtb/frtbcalculator.cpp#L328-L347).
At exactly 80% overlap, two equal-width tranches do not satisfy the
strict common-pool threshold in [MAR21.68](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/21/inforce/2023-01-01/published/2026-03-23).
See the [securitisation tests](../crates/ql-xva/tests/frtb_sec_ctp_suite.rs).

**Bail-in.** In the [credit tests](../crates/ql-credit/tests/credit_suite.rs),
loss of 80 against 120 of CET1 leaves 40. Reaching a target of 100 takes
20 of AT1, 10 of Tier 2 and 30 of senior debt. Of 40 senior claims,
10 survive. A stock award worth 6 gives recovery of 40% and a cash
shortfall of 8 against liquidation proceeds of 24. Repeat this [calculation](../docs/ANALYTICAL_APPROXIMATIONS.md#bank-resolution)
with a large senior balance. A recovery ratio that rounds to one can
coexist with a positive cash shortfall. Check each class separately.

**Other capital measures.**

* With fewer than five years of losses and no supervisory override,
  [operational risk](../crates/ql-xva/tests/operational_risk_sma.rs) uses
  the Business Indicator Component. Validate and report observed losses
  even when they do not set capital. See [OPE25.10](https://www.bis.org/committees/bcbs/basel-framework/81449/chapter.pdf#page=5).
* In [the cryptoasset example](../crates/ql-xva/tests/cryptoasset_exposures.rs),
  a Group 2a adjusted notional of 10 with maturity factor 0.5 gives an
  add-on of $0.32\times 10\times 0.5=1.60$. Option notionals require
  prior delta adjustment. With total Group 2 exposure of 100 and Tier 1
  of 8,500, the gross excess is 15. The risk-weighted amount is
  $1200+(1250-1200)15/85=1208.8235\ldots$. See
  [SCO60.98 and .117–119](https://www.bis.org/committees/bcbs/basel-framework/81565/chapter.pdf#page=34).
* A post-haircut liquid asset portfolio of 100, 85 and 50 with no unwind
  has at most $100/0.60$ of eligible stock. Check the [liquidity calculator](../crates/ql-xva/tests/liquidity_ratios.rs)
  against the [consolidated calculation](../crates/ql-xva/tests/basel_endgame.rs).
  Apply the [asset caps](https://www.bis.org/committees/bcbs/basel-framework/standard/lcr/30/inforce/2019-12-15/published/2020-06-05)
  separately from the [inflow cap](https://www.bis.org/committees/bcbs/basel-framework/standard/lcr/40/inforce/2019-12-15/published/2023-03-30).

## Statistical diagnostics

* [The market-risk backtester](../crates/ql-portfolio/tests/orea_par_pnl_and_backtest.rs)
  has a separate historical traffic-light schedule. For a standalone
  Kupiec test count all $n$ outcomes. [Christoffersen, pages 845–847](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf#page=7)
  conditions the joint likelihood on the first observation. Its coverage
  and independence terms use the same $n-1$ transitions.
* With constant expected shortfall $E$, average loss $L$ on exceptions,
  exception frequency $h$ and nominal tail probability $a$,
  [Acerbi and Székely](https://www.msci.com/documents/10199/238916/Research_Insight_Backtesting_Expecting_Shortfall_December_2014.pdf#page=5)
  give $Z_2=1-hL/(aE)$. For $L=3.92$, $E=3.45$, $h=0.029$ and
  $a=0.025$, this gives about $-0.31803$. Rates in the dashboard are
  scenarios. Standardization requires a sampling law.
* [Conditional correlation](../crates/ql-dml/tests/dcc_garch.rs) is invariant
  to a fixed positive scaling of a standardized series. With two observations
  the centered residuals are opposites. Preserve their magnitude in the
  variance recursion. See [Engle, equations 15, 21 and 23](https://faculty.washington.edu/ezivot/econ589/EngleDCCJBES.pdf#page=3).
  In the [forecast tests](../crates/ql-dml/tests/econometrics.rs), the
  two-observation fractional model sets earlier log variances to the
  supplied mean. At zero fractional order check the AR(1) limit.
  The same suite checks Andrews–Ploberger–Hansen (1994, 1997) 15%-trim
  `SupW`/`AveW`/`ExpW` statistics and interior profile maxima, Hansen
  (2005) SPA recentered bivariate Gaussian strict upper tails,
  symmetric-forcing Patton (2006) SJC tail bounds, unclamped Linton–Whang
  quantilograms, exact $\min(N, T)$ Bai–Ng (2002) `ICp2` penalties
  (`PCp2 = NaN` for $k > 0$), Bollerslev–Tauchen–Zhou (2009)
  `VRP = IV - RV`, and Gu–Kelly–Xiu (2020) pooled $R^2_{\mathrm{OOS}}$
  against a zero forecast.
* [Deep and signature hedging controls](../crates/ql-dml/tests/deep_and_signature_hedging_suite.rs)
  verify `ql_vol`-delegated BSM and Leland benchmarks (including zero-strike
  puts), stale `SignatureHedgingModel` config/layout validation,
  cancellation-free quadratic impact/basket/holding-gain reductions,
  centered large-$\eta$ `SmoothCvar` scalar and IFT accuracy (constant-cash
  invariance and $\alpha/(2\eta)$ variance asymptotics up to
  $\eta = 10^{250}$), and 4th-order `Jet1<Jet1<Dual2<1>>>` IFT parity for
  both `try_solve_signature_hedging_ift` and `try_solve_dbdp_ift`.
* [Queue-reactive LOB checks](../crates/ql-portfolio/tests/queue_reactive_lob_suite.rs)
  verify `simulate_lob_event_log_1d` under subnormal intensities: rescaled
  `race_rates` prevent `q = 0` underflow and spurious `MarketOrder` draws
  when `r_mo == 0`, infinite waiting times censor to
  `LobEventKind::SojournOnly`, and clock stalls (`t + dt == t`) return
  `QueueReactiveLobError::NonFinite` before checking `max_events`
  (Huang, Lehalle and Rosenbaum, 2015).
