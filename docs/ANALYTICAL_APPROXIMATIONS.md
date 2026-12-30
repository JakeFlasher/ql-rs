# Cross-domain analytical approximation notes

Terminal tab 148 and benchmark 150 combine twelve outputs with different
units. The weighted sum is a diagnostic checksum. Use the individual reports
for prices, returns and risk. The numerical coefficients in the illustrative
examples are local choices. The twelve kernels on tab 148 offer `validate()`.
Check the [failure contracts](API_FAILURE_CONTRACTS.md) for other APIs.

## Cross-domain analytical kernels

1. **Macro yield.** The example uses an annual, zero-coupon yield
   \[
   y_T=r_t+\tfrac12\pi_t+\tfrac14 x_t+0.01\gamma T+0.2\ell_t.
   \]
   The inflation sensitivity is $1/2$. Differentiating $P=(1+y_T)^{-T}$
   gives modified duration $T/(1+y_T)$ and convexity
   $T(T+1)/(1+y_T)^2$. The example takes its factor names from
   [Ang and Piazzesi (2003)](https://web.stanford.edu/~piazzesi/AP.pdf).
   The risk measures use [price derivatives with respect to the quoted yield](https://github.com/lballabio/QuantLib/blob/9e995ba5dd561efac84c52935e3418df62ce23b4/ql/cashflows/cashflows.cpp#L1146-L1167).
2. **Forward variance.** For the Heston inputs to the Bergomi dashboard, set
   $x=\kappa T$. The forward variance and expected cumulative variance are
   \[
   v_T=\theta+(v_0-\theta)e^{-x},\qquad
   I_T=T\left[\theta+(v_0-\theta)\frac{1-e^{-x}}{x}\right].
   \]
   At $x=0$ the ratio is one, so $I_T=v_0T$. The time derivative of $I_T$
   is $v_T$. The report gives $\sqrt{v_T}$ for forward volatility and reports
   the skew proxy $\nu\rho/(1+x)$ separately. See
   [Gatheral and Keller-Ressel, Example 2.10](https://arxiv.org/pdf/1801.06416#page=6).
3. **Credit capital.** For homogeneous default probability $p$, mean
   loss given default $L$, asset correlation $\rho$ and confidence $\alpha$,
   let $z=\Phi^{-1}(\alpha)$ and
   \[
     q(z)=\Phi\left(\frac{\Phi^{-1}(p)+\sqrt{\rho}\,z}{\sqrt{1-\rho}}\right).
   \]
   The expected loss is $Lp$. The asymptotic unexpected capital is $L(q-p)$.
   In `GordyAsrfGranularitySpec`, `granularity_adjustment` now specifies
   the sum $H$ of squared exposure shares. With independent recovery
   standard deviation $\sigma_R$ conditional on default, the conditional
   loss variance and first-order adjustment are
   \[
     V(z)=H[L^2q(1-q)+\sigma_R^2q],\qquad
     A=-\frac{1}{2\phi(z)}\frac{d}{dz}
        \left[\frac{\phi(z)V(z)}{Lq'(z)}\right].
   \]
   `economic_capital` includes $A$, and `tail_loss` is $Lq+A$.
   This expansion requires small residual risk. At $H=0$ it reduces
   to the one-factor limit. The checked API rejects a finite independent
   pool with a random default count and any adjusted loss outside support.
   See [Gordy and Marrone, equations 4 and 11](https://www.federalreserve.gov/pubs/feds/2010/201037/201037pap.pdf#page=5)
   and [Emmer and Tasche, equation 2.16](https://arxiv.org/pdf/cond-mat/0302402#page=8).
   Supervisory asset-class rules and maturity adjustments are separate.
4. **Margin-period exposure.** During $\tau$ years, collateral is frozen at
   $cM$ for signed mark $M$. With $Z$ standard normal and independent
   default at constant intensity $\lambda$, this single-period model gives
   \[
   E=\mathbb E[(M(1-c)+\sigma_E\sqrt{\tau}\,Z)^+],\qquad
   \mathrm{CVA}=\mathrm{LGD}\,(1-e^{-\lambda\tau})E .
   \]
   `epe` is $E$ and `discounted_exposure` is the survival-weighted
   $e^{-\lambda\tau}E$. There is no separate interest rate in the inputs.
   See [Pykhtin on close-out timing and the margin period](https://www.bayes.citystgeorges.ac.uk/__data/assets/pdf_file/0004/719383/Bayes-Workshop-2023Pykhtin.pdf#page=21).
5. **Barrier with rebate.** The one-wall example takes the zero-slope limit
   of a [Kunitomo–Ikeda boundary](https://doi.org/10.1111/j.1467-9965.1992.tb00033.x).
   At zero rates and dividends, let $\tau_H$ be the first time $S_t\ge H$.
   Continuous monitoring gives an up-and-out call plus cash $R$ at first hit
   \[
   V=\mathbb E[(S_T-K)^+\,\mathbf 1_{\{\tau_H>T\}}]+R\,\Pr(\tau_H\le T).
   \]
   An initially breached contract pays $R$. For $S_0<H$ and zero strike,
   stopping the asset at the barrier gives $V=S_0+(R-H)\Pr(\tau_H\le T)$.
6. **Convenience yield.** The one-year futures example fixes the funding
   rate at 2% and the risk-neutral long-run yield at the current yield $y$.
   With $B(u)=\int_0^u e^{-\kappa t}dt$, log carry is
   \[
   b=0.02-y+\tfrac12\sigma_y^2\int_0^1B(u)^2du
                -\rho\sigma_S\sigma_y\int_0^1B(u)du .
   \]
   The futures price is $S e^b$, the basis is $S\,\operatorname{expm1}(b)$
   and the annual convenience flow is $Sy$. Instantaneous futures variance
   is $(\sigma_S-\rho\sigma_y B(1))^2+(1-\rho^2)\sigma_y^2B(1)^2$.
   At $\kappa=0$ the two integrals are $1/3$ and $1/2$ respectively.
   See [Schwartz, equations 14–20](https://roycheng.cn/files/papers/paper_schwartz_1997.pdf#page=6)
   and the [independent futures formula in schwartz97](https://github.com/cran/schwartz97/blob/859ce8cb17f1c1b1c0c8914ff16bf55726567b05/R/schwartz97internals.R#L64-L81).
7. **Yield shock.** A signed shift $q$ of the expected rate path moves
   the quoted annual yield from $y$ to $y+q$ at fixed term premium $\ell$.
   For modified duration $D$ and convexity $C$ at the quoted maturity,
   the duration effect is $-Dq$ and the approximate fractional price change
   is $-Dq+Cq^2/2$. This scenario takes the shock as an input. See the
   [rate decomposition in Bauer and Rudebusch](https://www.frbsf.org/wp-content/uploads/sites/4/wp11-21bk.pdf#page=12).
8. **FX spot forecast.** Quote spot $S$ in domestic currency per unit of
   foreign currency. The covered-interest-parity forward is
   $F=S\exp((r_d-r_f)h)$. The scenario gives $\hat S=F\exp((c+\pi)h)$
   and simple excess return $\hat S/F-1=\operatorname{expm1}((c+\pi)h)$.
   The carry adjustment $ch$ and risk premium $\pi h$ are signed log
   contributions. A forecast equal to the forward has zero excess return
   even when rates differ. See [Bekaert and Hodrick, pp. 117–118](https://business.columbia.edu/sites/default/files-efs/imce-uploads/rhodrick/biasesinmeasurement.pdf#page=3).
9. **Position size and risk allocation.** Maximize $\mu w-\gamma\sigma^2w^2/2$
   over $[-L,L]$. Clip $\mu/(\gamma\sigma^2)$ to that interval for a positive
   penalty. With zero penalty, choose the favorable endpoint or zero if
   indifferent. The amount $A=Cw$ earns $A\mu$. The Euler contribution to
   portfolio volatility is $A\sigma\rho$ and the diversification benefit is
   $|A|\sigma-A\sigma\rho$. The correlation applies to the unscaled position.
   See [Kalkbrener (2005)](https://doi.org/10.1111/j.1467-9965.2005.00227.x)
   for the allocation principles.
10. **Trading cost.** For signed quantity $Q$, transient and permanent
    price impact per share $\kappa$ and $\gamma$, resilience $\rho$ and
    time $T$, the risk-neutral policy trades $B=Q/(2+\rho T)$ at each
    endpoint and $\rho B$ per unit time in between. The net cost is
    \[
        J=\frac{\gamma Q^2}{2}+\frac{\kappa Q^2}{2+\rho T}.
    \]
    The liquidity input is $\kappa$. In the example, 1,000 shares move
    the transient quote by 0.015. Volatility drops out under risk neutrality.
    See [Obizhaeva and Wang, equation 31](https://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf#page=17)
    and the [net cost on page 19](https://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf#page=19).
11. **Realized variance and quarticity.** For $M$ equally spaced intervals
    on a unit horizon, the adjusted variance and its standard error are
    \[
    \widehat V=RV-\omega b+0.01d,\qquad
    \widehat{\mathrm{SE}}=\sqrt{2IQ/M}.
    \]
    The local adjustments use noise variance $\omega$, bandwidth $b$ and
    drift $d$. Realized quarticity $IQ$ measures sampling uncertainty
    under the continuous-process assumptions of
    [Barndorff-Nielsen and Shephard, equations (20)–(21)](https://shephard.scholars.harvard.edu/sites/g/files/omnuum7741/files/jae02.pdf#page=12).
12. **Consumption risk.** Under constant relative risk aversion $\gamma$
    the annualized premium is $\gamma\,\mathrm{Cov}(d\log C,dR_m)/dt$.
    The price of consumption risk is $\lambda=\gamma\sigma_c$ and the
    discount factor follows $dM/M=-r\,dt-\lambda\,dW_c$. The expected
    terminal discount is $e^{-rT}$. Quoting $r$ fixes the discount drift
    even when mean consumption growth changes. Only the return projected
    on the consumption shock is identified. Its Sharpe ratio is
    $\lambda$ times the sign of covariance, with zero at zero exposure.
    The terminal assumes one common shock for consumption and equity.
    See [Breeden, equations 17′–20](https://breesefine7110.tulane.edu/wp-content/uploads/sites/16/2015/10/Breeden-Consumption-CAPM.pdf#page=11)
    and the [continuous-time covariance and Sharpe relations](https://www.lorenzonaranjo.com/class-materials/asset-pricing/continuous-time-asset-pricing/consumption-based-asset-pricing.html).

The [benchmark methodology](../knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md)
explains the numerical comparison. Agreement between AD and finite differences
can establish sensitivity consistency even when the economic model is approximate.

## Volatility and variance strikes

For $n$ equal intervals, set $V=\sum_i \log^2(S_i/S_{i-1})/T$ with
$T=n\Delta t$ in years. A variance swap quotes $\mathbb E[V]$ and a
volatility swap quotes $\mathbb E[\sqrt V]$. The latter cannot exceed
$\sqrt{\mathbb E[V]}$. Tab 62 and benchmark 64 use the volatility strike.

Under Merton jump diffusion let $\lambda$ be the annual arrival rate,
$J\sim N(\mu,\delta^2)$ a log jump and $\sigma$ the diffusion volatility.
The continuous variance strike is $\sigma^2+\lambda(\mu^2+\delta^2)$.
The sampled strike adds $\Delta t\,b^2$, where
$b=r-q-\sigma^2/2-\lambda(\exp(\mu+\delta^2/2)-1-\mu)$ is annual mean
log return. For the volatility strike, use the transform in
[Broadie and Jain, equations 35–39](https://www.columbia.edu/~mnb2/broadie/Assets/variance_swaps_jumps_200903.pdf#page=11).
Condition each return on its Poisson count, take the Laplace transform
of its square and raise that transform to the $n$th power. The
[integration code](../crates/ql-vol/src/forward_and_varswap/jump.rs)
uses bounded count quadrature at high intensities.

The Cui–Kirkby–Nguyen scenario instead has square-root variance, 4% carry
and zero leverage. It uses the [squared-return identity](https://arxiv.org/pdf/1305.7092#page=8)
for variance. Its volatility field uses a second-order expansion with
integrated variance dispersion and leading conditional sampling noise.
It can be inaccurate when dispersion is large. A negative estimate is
unavailable. The [variance tests](../crates/ql-vol/tests/variance_term_structure.rs)
separate the exact Gaussian strike from this approximation.

## Rough volatility and the skew-stickiness ratio

`ql_models::evaluate_bayer_friz_gatheral_markovian_rough` uses a common
Brownian driver for the factors. For the quoted expiry $T$, keep the decay
rates $\gamma_i$ and set $w_i\propto\gamma_i^{1/2-H}$ with a common multiplier
chosen so that
\[
  \int_0^T\left(\sum_i w_i e^{-\gamma_i u}\right)^2du
  =\sum_{i,j}w_iw_j\frac{1-e^{-(\gamma_i+\gamma_j)T}}{\gamma_i+\gamma_j}
  =T^{2H}.
\]
This matches the integrated square of $\sqrt{2H}\,u^{H-1/2}$ before the
volatility-of-volatility loading. It includes all cross terms. Weights can
therefore differ between expiry quotes. This equality alone gives no
guarantee of a common path law across expiries.

The separate `ql_vol` power-kernel quote uses
$\eta u^{H-1/2} e^{-\lambda u}/\Gamma(H+1/2)$. With flat initial variance,
the untempered leading skew-stickiness ratio is $H+3/2$. A fixed smooth sum
of exponentials approaches 2 at short expiries. See
[Friz and Gatheral, Lemma 5.4 and Corollary 5.6](https://arxiv.org/pdf/2406.16131#page=9).
Both smile calculations use a local expansion through second order in the
loading, based on the [total variance polynomial](https://arxiv.org/pdf/2609.17869#page=4).
The ratio includes the [first-order correction](https://github.com/fbourgey/ssr/blob/8ade55e57f1142f13b3ece3710a02893d7fdb378/src/ssr/rough_bergomi.py#L748-L806).
If the expansion gives a finite nonpositive volatility away from the money,
the power-kernel report uses $10^{-6}$ and the Markovian price uses $10^{-8}$.
Treat such a quote as evidence that the expansion has left its useful range.

## Heston–Hull–White Fourier domain

The [Grzelak–Oosterlee H1–HW approximation, section 3](https://ir.cwi.nl/pub/18534/18534D.pdf#page=9)
replaces the spot–rate covariance loading by a deterministic function of time.
The undated engine fixes the exponential decay at the variance mean-reversion
speed. The dated engine fits the decay and can also integrate the expected
square root of variance directly.

The correction multiplies the Heston transform by
$\exp[-(u^2+iu)A/2]$, where $A$ includes both rate variance and the covariance
term. For stochastic variance, $A<0$ produces quadratic growth in the log
modulus that overwhelms Heston damping at high frequencies. Increasing the
COS term count can then make the price diverge. The checked engines reject
that approximation even when the three-factor correlation matrix is valid.
For these parameters use the full model, for example
`ql_pde::try_price_hhw3d_adi`, and check mesh convergence.

For deterministic variance only the sum of integrated spot variance and $A$
must be nonnegative. At perfect negative correlation with constant spot
volatility $s=\eta_r/\kappa_r$, the volatility that remains is
$s\exp(-\kappa_r t)$. Integrating its square directly preserves this
small exposure when the two long-run loadings cancel.

## Convertible calls and conversion

An exercise close first pays that day's contractual cashflows. The
voluntary conversion package includes stock plus the eligible cash accrual
on the remaining principal. Add make-whole shares at the specified election
before applying dilution. These shares do not transfer to later elections;
under the fixed-claim notice approximation, a point-date elective make-whole
award on the final conversion close attaches to that close, whereas an
intermediate positive award strictly between announcement and that close
returns `CbPricingError::UnsupportedClause` because it requires a third
election. A contract granting enhanced conversion throughout a redemption
period would need that period explicitly. Compare the [additional-share
provisions in section 14.03](https://www.sec.gov/Archives/edgar/data/1666071/000119312520251291/d16452dex41.htm)
and [QuantLib's immediate exercise sequence](https://github.com/lballabio/QuantLib/blob/9e995ba5dd561efac84c52935e3418df62ce23b4/ql/pricingengines/bond/discretizedconvertible.cpp#L145-L216).

For continuation $V$, conversion $C$, put $P$ and immediate cash call $K$,
a senior issuer call gives $\min(\max(V,P,C),\max(K,C))$. A senior put gives
$\max(P,\min(\max(V,C),\max(K,C)))$. Apply only available rights. Default
and forced settlement preempt the voluntary choices. A PERCS or DECS
schedule supplies a mandatory payoff. Plain earlier elections remain
possible under a fixed-ratio contract with a future mandatory date.

A positive lifecycle roll consumes offers through the closing date. The
historical ledger remains available for an explicit replay. A fractional
exposure date moves the start of the conditional tree and leaves later
dates on their ACT/365 clock. The buyer remains exposed until payment.
Payment, forced settlement and known default close the corresponding claim.

The fixed-claim notice approximation locks the ordinary conversion ratio
and pre-notice parameters at announcement and rescales the settlement quote
to the post-decision balance. Later installments belong to the
continuing-bond model. The delayed strike still includes any contractual
clean-to-dirty adjustment at payment, and triggered maturity-ending call
windows require `notice_days` remaining exchange sessions before maturity.
With no credit loss, no dividends and no further events, cash $K$ due after
$T$ years and an eligible exchange of $m$ shares ending at $t\le T$
(including any elective make-whole shares awarded on that final close) have
value
\[
  K e^{-rT} + m\,\mathrm{Call}_{BS}
      \left(S,\frac{K e^{-r(T-t)}}{m},t,r,\sigma\right).
\]
The implementation compares this with immediate conversion. The notice
clock uses 252 sessions per year. Expiry at announcement leaves only cash
discounted to the scheduled date and the immediate election. A call
without conversion rights at announcement fixes a cash claim. If a known
default occurs on or before the final allowed conversion close, it preempts
conversion onto recovery of the post-decision outstanding principal; a
later default applies recovery to the locked cash claim. The credit
extension discounts the cash at the local risky rate and values the option
with the local stock dynamics. For explicit continuing rights, intervening
payments and resets, use the delivery policy engines. See [Grau, Forsyth
and Vetzal, sections 3.1 and 5.3.1](https://cs.uwaterloo.ca/~paforsyt/call_notice.pdf#page=5).

## Debt modification

For one fixed, noncallable payment schedule, let $B$ be the present value
of the original remaining payments and $F$ the net modification-date fee
paid to the lender. With $V(r)$ the new payments discounted at the original
effective rate, compare
\[
  \frac{|V(r)+F-B|}{B} \ge 0.10 .
\]
An amount received from the lender enters with a negative sign. Third-party
costs fall outside this test. Floating rates, embedded rights and successive
modifications require further analysis under [FASB staff paper on Topic 470,
paragraphs 38–40](https://storage.fasb.org/10-28-20_FASB_staff_paper_on_Topic_470_FINAL.pdf#page=8).

The country risk example takes carrying value as $B$ and uses continuous
rates. For a substantial change its gain is carrying amount less the
market PV of the replacement debt and the fee. The firm has unit equity
beta. The domestic revenue share measures exposure relative to a fully
domestic firm. Multiply the net sovereign spread by the ratio of equity
to government bond volatility to get the [country premium](https://pages.stern.nyu.edu/adamodar/New_Home_Page/valquestions/CountryRisk.htm).
Tab 40 and benchmark 42 use 3% as the original effective rate and show the
cash-flow change as a fraction. The [January 2026 coverage table](https://pages.stern.nyu.edu/adamodar/New_Home_Page/datafile/ratings.html)
supplies an illustrative 89 bp spread for a large nonfinancial firm with
four times interest coverage. The scenario shock moves that spread and
the sovereign quote. Current risk-free rates enter the cost of equity
and replacement value only.

The annual-payment report computes $B$ from the original schedule. For a
fractional term it continues the annual annuity formula. A change in the
fair value of an existing conversion option is tested separately against
the pre-change carrying amount. Only an increase reduces the basis for
the prospective effective yield. The smooth weight uses the larger test
ratio and is a sensitivity diagnostic. The report shows the potential
gain and creditor concession independently of accounting classification.

## Bank resolution

In the [resolution scenario](../crates/ql-credit/src/structural_and_migration.rs),
the loss $L$ uses opening CET1 $E$ first. To reach target capital $T$,
creditors must absorb $(L+T-E)^+$, subject to available principal.
Deduct AT1 and then Tier 2 capacity before allocating any loss to senior
total loss-absorbing capacity (TLAC). The scenario treats AT1 as a
write-down and Tier 2 and senior bail-in as conversion. At conversion it
cancels the old equity, following the [Swiss Federal Council's discussion
of article 30b](https://www.newsd.admin.ch/newsd/message/attachments/87002.pdf#page=125).
The separate `ql_fixed_income` tree prices contingent claims over time.

For senior face $S>0$, converted principal $X$, aggregate market value
$M$ of the stock delivered to that class and liquidation haircut $h$,
\[
  \mathrm{recovery}=\frac{S-X+M}{S}, \qquad
  \mathrm{shortfall}=(X-M-hS)^+ .
\]
This illustration values surviving debt at par. The shortfall compares
class proceeds with the [liquidation counterfactual](https://www.newsd.admin.ch/newsd/message/attachments/87002.pdf#page=133).
An actual compensation decision requires the relevant valuations. The
[FSB valuation guidance](https://www.fsb.org/uploads/P210618-1.pdf#page=14)
distinguishes the size of the loss from the market value of new shares.
The old share count and conversion discount cannot supply $M$. After a
conversion, use the [checked method](API_FAILURE_CONTRACTS.md#optimization-simulation-and-model-calibration)
with an explicit mark. Zero is a valid valuation.

## Compact credit reports

The three homogeneous contagion examples share a finite default-count
process. With $k$ defaults among $N$ names, the next transition rate is
$(N-k)\lambda_k$. Each default consumes $L/N$ of portfolio notional at
loss given default $L$. For $A<D$ divide the loss in $[A,D]$ by $D-A$.
The spread equates expected protection with premium on surviving tranche
notional at period ends. The examples assume zero interest and no premium
accrued on default. With no contagion the count is binomial. With no
starting hazard and no prior defaults, the protection leg is zero.

| Scenario | Survivor hazard | Extra assumptions |
|---|---|---|
| Local intensity | $\lambda_0(1+\alpha Lk/N)$ | The slope multiplies realized loss. |
| Markov contagion | $\lambda_0\exp(\beta k/N)$ | Interpolate adjoining default states for a fractional count. The index jump includes default settlement and the observed relative spread shock times the pre-default par spread and post-default risky annuity. |
| Additive contagion | $\lambda_0+k\Delta\lambda$ | Each additional default raises each survivor's hazard by the same increment. |

The examples use 125 names and 20 premium periods. The first two assume
five years. The second uses 60% LGD and detachment $\min(A+0.03,1)$.
The last takes maturity from the contract. Use the checked functions with
`HomogeneousCdoGrid` for other assumptions. See [Herbertsson, paper 2](https://gupea.ub.gu.se/server/api/core/bitstreams/7bd3df66-b209-43be-b53f-011c028396a5/content#page=70),
[Arnsdorf and Halperin, equations 7–14](https://arxiv.org/pdf/0901.3398#page=6)
and [Cousin, Jeanblanc and Laurent, equations 2.25–2.27](https://www.acousin.net/Docs/Book_Hedging_root_V1_1.pdf#page=50).

The separate event-count examples have no finite pool input.
[Errais, Giesecke and Goldberg](https://kaygiesecke.com/pdfs/affine-point-processes-and-portfolio-credit-risk-published-2010.pdf#page=11)
uses the supplied mean loss as a fixed mark. The first-loss field is
expected loss on the layer in portfolio units. The portfolio count itself
is uncapped. The [Azizpour, Giesecke and Schwenkler](https://kaygiesecke.com/pdfs/import-20261109-exploring.pdf)
illustration conditions on constant macro and frailty rates. It reports
expected loss above attachment up to 100%, in basis points of portfolio
notional per year. Both models admit a critical or supercritical branching
ratio at finite horizons. Decay must be positive, intensities and excitation
nonnegative. With zero loss per arrival and positive detachment, the right
derivative of first loss with respect to the mark is the expected count.

The following reports use different loss laws and payment schedules.
Each spread is protection PV divided by the unit-spread fee PV.

- In the [Frey–Backhaus mean-field model](https://statmath.wu.ac.at/~frey/publications/frey-backhaus-credit-derivatives.pdf#page=5),
  the survivor hazard is $\lambda_0+\alpha m$ at default fraction $m$.
  The five-year layer ends at $\min(A+0.05,1)$. Prior losses are sunk.
  The index hedge compares infinitesimal default gains at fixed coupons
  under [equation 16](https://statmath.wu.ac.at/~frey/publications/frey-backhaus-hedging-CDOs.pdf#page=10).
- In the [Longstaff–Rajan scenario](https://www.nber.org/system/files/working_papers/w12210/w12210.pdf#page=19),
  three independent Poisson arrivals remove 0.48%, 6% and 35% of the
  **remaining** pool. Premium accrues continuously at zero interest.
  The zero-horizon spread is instantaneous expected tranche loss per year.
- In the survival Clayton model, the shared frailty $Y$ has unit scale
  and shape $1/\theta$. Cumulative conditional hazard is
  $Y[\exp(\theta\lambda t)-1]$. At $\theta=0$ defaults are independent.
  Twenty equal periods split the quoted maturity. Discount protection to
  the midpoint and premium on average outstanding face to the payment date.

The legacy
`evaluate_mortensen_intensity_gamma_structural_cdo_tranche` name refers
to a large homogeneous pool with a common Gamma process. At time $t$ in
years its shape is $\nu t/5$ and scale $5a\lambda/\nu$. Add deterministic
cumulative hazard $(1-a)\lambda t$. See [Mai,
example 4.3.4](https://mediatum.ub.tum.de/doc/969547/868035.pdf#page=102)
for the Gamma process and [Mortensen, section 2.2](https://w4.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=6)
for a related finite-pool model with affine jump-diffusion intensities.
The scenario fixes loss given default at 60% and interest at zero. Each
of 20 quarters contributes its increase in expected tranche loss and
one quarter of its average outstanding face. The zero-intensity default
correlation uses the continuous limit.

`evaluate_gibson_synthetic_cdo_tranche_correlation_leverage` calculates
Gaussian one-factor expected losses and leverage per unit of tranche face.
Equity correlation relief is the negative correlation derivative of the
base loss. Compare [Gibson's expected-loss leverage](https://www.federalreserve.gov/pubs/feds/2004/200436/200436pap.pdf)
and the [Gaussian large-pool implementation in QuantLib](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/experimental/credit/gaussianlhplossmodel.cpp#L85-L114).
At zero correlation the loss is deterministic. At unit correlation all
names default together. The relief can diverge at those endpoints.
When checking adjacent attachments, work in pool cash before dividing by
the tranche width.

**Base correlation.** Tab 26 and benchmark 28 use the five-year DJ CDX
quotes from [Mortensen, equation 23 and Table 2](https://w4.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=31)
on an illustrative annual grid. The 0–3% tranche costs 40% of tranche face
up front plus 500 bp per year. The 3–7% tranche pays 312.5 bp per year.
The scenario refits both equity correlations at the supplied rate and
hazard before interpolating to price the 2–5% tranche. See the
[calibration controls](../knowledge_base/08_MODEL_VALIDATION.md#numerical-controls).

- **Duffie–Gârleanu affine jump CDO tranche**
  (`evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche`, Tab 64 / Bench 66).
  Values a bullet discounted homogeneous large-pool terminal layer loss
  $L_T = g(1 - e^{-iT - H}) \in [g(1 - e^{-iT}), g]$ via exact Abate–Whitt
  Fourier–Euler Laplace inversion of $\mathbb{E}[e^{-zH}]$ with a
  convexity-safe Chernoff shift and exact support endpoints.
- **Duffie–Saita–Wang doubly-stochastic OU survival**
  (`evaluate_duffie_saita_wang_stochastic_covariate_survival`, Tab 72 / Bench 74).
  Computes the exact integrated marginal hazard $\bar{H}$ alongside
  fourth-order Chin–Chen $T_A^{(4)}$ plus Richardson Cox survival
  $\mathbb{E}[e^{-H}]$, using Gauss–Hermite quadrature in moderate- to
  high-reversion regimes and a backward trapezoidal log-hazard grid in
  large-volatility regimes.

## Macro term structure, realized volatility and equilibrium models

- **GHZ Taylor-rule term structure.**
  `ql_curves::try_evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure`
  applies the [Gallmeyer, Hollifield and Zin §3.3](https://red-files-public.s3.amazonaws.com/meetpapers/2005/paper_676.pdf#page=15)
  affine recursion with zero-intercept AR(1) annual inflation, policy-rate
  smoothing $\rho$ toward $r + \tau\pi$, and risk-neutral inflation
  innovation shift $-\sigma^2\lambda$. Without the lagged nominal rate and
  inflation persistence, `evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure`
  identifies only the 1–2 year term premium and returns `NaN` for
  unidentified yields.
- **Rudebusch–Wu.** `ql_curves::evaluate_rudebusch_wu_macro_taylor_yield_curve`
  evaluates a one-time inflation and output-gap shock from zero initial
  slope and policy residual at a fixed target level, using
  [Rudebusch and Wu, Table 2](https://glennrudebusch.com/wp-content/uploads/2008_EJ_Rudebusch-Wu_A-Macro-Finance-Model-of-the-Term-Structure-Monetary-Policy-and-the-Economy.pdf#page=12)
  feedback weights ($1.253$, $0.20$), AR(1) residual persistence ($0.975$),
  monthly innovation scale ($0.00559$), and drift tilt $-\lambda$ times
  slope over 120 months.
- **DCC-GARCH and realized-volatility forecasts.**
  `ql_dml::try_evaluate_dcc_garch` runs Engle's (2002) two-stage
  DCC-GARCH(1,1) recursion after subtracting sample means, keeping
  constant-return series at zero cross-correlation with their univariate
  forecast variance and using observation-space Gram norms for nearly
  hedged books. In the Barndorff-Nielsen–Veraart illustration, the
  change in spot variance is measured against a known baseline. The
  single-block bias correction subtracts $2\hat\sigma_t^4/K$. The tail
  index remains unavailable. The Corsi–Mittnik–Pigorsch log-RV forecast
  assumes standardized symmetric NIG innovations ($\delta=\alpha$).
  The log correction for the level mean is
  $\alpha^2(1-\sqrt{1-h/\alpha^2})$. That moment diverges for
  $\sqrt h>\alpha$. The upper 95% quantile uses numerical inversion
  with a cumulant expansion at large $\alpha$.
- **Disaster recovery and resilience.** The three Gabaix equity reports
  use the conditional premium in [equations 14–15](https://pages.stern.nyu.edu/~xgabaix/papers/tenPuzzles.pdf#page=16).
  With arrival probability $p$, consumption recovery $B$, dividend recovery
  $F$ and common diffusion scale $\sigma$, the premium conditional on no
  disaster is $\gamma\sigma^2+pB^{-\gamma}(1-F)$. An independently
  specified resilience deviation subtracts from that premium. The current
  probability already enters the jump term. Its deviation from the baseline
  also changes the price. A nonpositive discount spread leaves the price
  unavailable.
- **Stochastic disaster intensity.** [Wachter (2013)](https://doi.org/10.1111/jofi.12018)
  uses unit EIS and a CIR arrival intensity. The implementation uses one
  fixed contraction per disaster and the smaller wealth-loading root in
  equation 11. `WachterDisasterVolatilitySpec::try_with_time_preference`
  sets equal normal-time drifts $\mu_D=\mu$. This retains dividend
  leverage in the diffusion and in the jump. The short form takes
  $\beta=0.012$ per year. For the power claim $D=C^\phi$ in equation 15,
  call `try_with_growth_and_discount(mu, beta)`. Here $\mu$ is the annual
  drift of $dC/C$ in normal times. The difference in drifts becomes
  $(\phi-1)(\mu+\phi\sigma_c^2/2)$.
  The equity loading is the price-weighted average of the strip loadings
  from equations A26–A27. Integration uses 24-point Gauss–Legendre panels,
  a short-horizon expansion and the limiting exponential tail when needed.
  A nonintegrable stream or invalid Riccati discriminant fails the checked
  calculation.
- **Jermann–Quadrini (2012) enforcement-constraint economy.**
  `evaluate_jermann_quadrini_financial_shocks_enforcement_sdf` solves the
  quarterly linearized binding-enforcement production economy of
  [Jermann and Quadrini, Table 2](https://faculty.marshall.usc.edu/Vincenzo-Quadrini/papers/CSpap.pdf#page=7)
  (steady hours $0.30$, independent log TFP and enforcement innovations)
  via a $4\times 4$ structure-preserving doubling algorithm (SDA) for the
  closed-loop policy and equity return recursion, leaving risk measures
  `NaN` on inadmissible steady states or unstable solutions.

The [long-run risk family](../crates/ql-models/src/macro_asset_pricing/long_run_risks_and_disasters.rs)
also exposes conditional calculations when the abbreviated report cannot
identify a return. The [fiscal rule](https://red-files-public.s3.amazonaws.com/meetpapers/2012/paper_565.pdf#page=24)
takes a policy response and signed growth gap. [Gourio's capital response](https://faculty.econ.ucdavis.edu/faculty/kdsalyer/LECTURES/Ecn235a/PresentationPapersF11/guorio_risk_cycles.pdf#page=9)
requires an investment benchmark. [Ai's aggregate wealth premium](https://www.hengjieai.com/uploads/1/0/6/6/106628821/01_information_quality.pdf#page=14)
requires a technology volatility and a log-linearization coefficient.
See the [checked entry points](API_FAILURE_CONTRACTS.md#credit-calibration-and-portfolio-methods)
and [equilibrium tests](../knowledge_base/08_MODEL_VALIDATION.md#numerical-controls).

## High-frequency estimates and loss functions

Daily realized variance, variance per observation and annual variance have
different units. Use the same horizon for a forecast and its target. The
dashboard annualizes variance and covariance with 252 sessions when the
output requests annual units. A volatility uses the square root of that
factor. The [realized-variation tests](../crates/ql-dml/tests/realized_variation.rs)
cover the following distinctions.

- In a one-day constant-noise example, level noise has variance $\omega^2$
  and return noise has variance $2\omega^2$. The lag-one return
  autocovariance supplied to the Xiu estimator is $-\omega^2$.
  The Bandi–Russell optimal number of samples satisfies
  $M^3=IQ/(2\omega^2)^2$. Subtract $2M\omega^2$ from the sparse realized
  variance before annualization. Session length converts this count to a
  sampling interval. See the [Federal Reserve exposition, equations 7–9](https://www.federalreserve.gov/pubs/ifdp/2007/905/ifdp905.htm).
- [Aït-Sahalia and Mykland](../crates/ql-dml/src/econometrics/microstructure_noise_rv.rs)
  give a leading full-information variance of $2\sigma^4/n$ for the
  diffusion variance estimator. With random sampling times, the extra
  cost of integrating out durations depends on the duration law. Its
  first two moments alone do not identify that cost.
- In the [cojump tests](../crates/ql-dml/tests/realized_covariance.rs),
  compare raw power sums at two meshes before interpreting a ratio.
  Covariance from portfolios $X+Y$ and $X-Y$ is a quarter of the
  difference in their variances. Common-jump covariation and continuous
  covariation can have different signs.
- [The jump examples](../crates/ql-dml/tests/jump_variation.rs) distinguish a
  realized statistic from its probability limit. For example, with only
  process parameters the Todorov–Tauchen example reports the limiting
  activity signature. The Podolskij–Ziggel score averages over the wild
  multiplier conditional on the supplied data. With no drawn multipliers,
  it cannot reproduce a particular randomized test.
- For observed variance $y$ and forecast $h$, use
  $L(y,h)=y/h-\log(y/h)-1$. A positive $L(y,h_2)-L(y,h_1)$ favors
  forecast one. The separate composite score fixes the weights at
  $L(y,h)+10^4(y-h)^2$ in decimal variance units. Changing units changes
  that weighting. See [Patton, Proposition 4](https://public.econ.duke.edu/~ap172/Patton_robust_JoE_forthcoming.pdf#page=7)
  and the [forecast tests](../crates/ql-dml/tests/econometrics.rs).

## Dashboard data and units

A tab combines several weighted outputs for display. Only the individual
contributions have financial units. Read the [tab definitions](../crates/ql-terminal/src/tabs.rs)
and [market inputs](../crates/ql-terminal/src/workstation_metrics/helpers.rs)
alongside the [validation examples](../knowledge_base/08_MODEL_VALIDATION.md).
The benchmark IDs are stable even where the display labels now describe a
narrower calculation. A missing required mark makes the aggregate unavailable.

### Rates, FX and credit

| Tab | Interpretation |
|---|---|
| 26–28 | The [base-correlation case](#compact-credit-reports) uses annual payments. The two cross-currency swaps use 1.10 domestic units per foreign unit. The separate barrier examples have strikes on a 100-point scale. |
| 40 | The Taylor-rule curve uses annual decimal rates, a decimal output gap and diffusion scales of 1% and 0.5% per square root of a year. The floor applies to the current policy diagnostic. The [debt change](#debt-modification) is a fraction. The [resolution](#bank-resolution) terms are the CET1 loss and the total amount drawn from creditors, each divided by 1,000 of opening risk-weighted assets. |
| 50, 54 | A seasoned overnight coupon compounds the realized and projected spans. Early payment of a term rate also needs time to fixing. The two rates of a differential swap reset together and pay on the same date. Identical legs with zero FX risk have zero value. |
| 58, 62 | The off-the-run minus on-the-run spread uses continuous coupons and is in basis points. The three-factor OU term premium uses independent mean-reverting factors and an equal split of their long-run level. |
| 74, 78 | The cycle-return scenario uses a ten-year exposure. The policy-purchase scenario floors each future shadow rate before averaging. A purchase of one percentage point of GDP shifts the shadow level by −45 bp and the premium by −120 bp. Annual rate diffusion is 2%. |
| 92, 93 | The yield principal components define the spanning-null scenario. A single predictor observation cannot supply the [bootstrap](https://www.frbsf.org/wp-content/uploads/wp2015-15.pdf). [Survey endpoints](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr775.pdf) support a ten-year rate expectation. The premium also requires an observed yield. |
| 95, 96 | The nominal bond premium is the annualized one-quarter premium on a ten-year bond, in percentage points. The [quarterly calibration](https://people.duke.edu/~rb7/bio/eh_lrr.pdf.pdf#page=22) uses 0.00109 and 0.00111 shock scales before scenario shifts. In the [currency basis example](https://www.econstor.eu/bitstream/10419/40176/1/481304045.pdf#page=8) a positive quoted basis is deducted from the foreign coupon. Fit the foreign collateral rate at five years. The wedge is the receive-foreign value on one curve minus the par value on the fitted curves. |
| 99, 107, 126 | Policy and near-unit-root examples report expectations. The survey inflation factor changes ten-year expected inflation while today's nominal yield uses only spanned factors. |
| 111, 115, 129, 139, 145 | Tab 111 reports mezzanine expected loss as a percentage of tranche face. A terminal loss alone cannot determine a fee leg. The [credit reports](#compact-credit-reports) specify the distinct timing assumptions for the mean-field, Poisson, Gamma and Gaussian examples. Tab 145 uses the mezzanine loss. |
| 134, 136 | The switching FX forecast is a percentage change. The [Clark–West test](https://users.ssc.wisc.edu/~cengel/IMF/ClarkWest2007.pdf) needs realized outcomes and paired forecasts. A zero-rate commitment for $H$ years removes $\max(r,0)\min(H/T,1)$ from the expected rate. The [supply scenario](https://www.federalreserve.gov/pubs/feds/2004/200448/200448pap.pdf#page=37) assumes that removing duration share $q$ removes $q$ times the 60 bp premium. |
| 138, 140 | The [Kuttner surprise](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr99.pdf#page=7) is the negative change in the futures price, divided by the remaining month fraction. A price drop of 8.5 bp at midmonth implies a 17 bp surprise. The [US–Japan model](https://business.columbia.edu/sites/default/files-efs/pubfiles/1565/character.pdf) uses three predictors. Rates and yield gaps are annual decimals. Lagged excess and forecast returns are log returns over their respective periods. |

### Portfolio, econometric and commodity inputs

| Tab | Interpretation |
|---|---|
| 39, 44 | The creation edge deducts the fee and half the quoted ETF spread. Trading utility discounts the next-period change in reward and charges transaction costs immediately. Bilateral funding and exposure profiles are piecewise constant until the first default. |
| 52, 62 | The ESTAR half-life uses the local persistence. Missing wing variance is a **variance**. The Broadie–Jain contribution is [expected volatility](#volatility-and-variance-strikes). |
| 55, 62, 73 | The inventory weight in 55 and 73 is $\exp(-I/I^*)$, using excess inventory and the physical buffer respectively. In 62 the mean-reverting demand shortfall is in annual yield units. A [full storage equilibrium](https://sulawesi.tepper.cmu.edu/papers/Eq_forward/EquilibriumForward-JF-June-2000.pdf#page=6) additionally needs an endogenous inventory policy and demand function. |
| 60, 68, 71 | Bai–Ng `ICp2` uses the candidate's residual variance. `PCp2` needs a separate variance estimate for a positive factor count. The break statistic integrates a stylized Wald profile. The SPA score uses a recentered bivariate Gaussian tail, displayed as a percentage. |
| 74, 75, 77 | The variance premium is implied minus realized variance on the same horizon. Pooled out-of-sample $R^2$ uses a zero forecast. The variance-managed weight divides a scale by lagged variance. Mean, variance, lagged variance and scale are all monthly, each obtained from the annual input by dividing by 12. |
| 79, 81, 95, 99 | The estimation-loss, MAXSER response, corrected predictive slope and posterior alpha are intermediate quantities. The supplied statistics do not identify a fitted portfolio. The GPP skew is the 25-delta put volatility less the 25-delta call volatility. |
| 82, 128 | One traded candidate and three monthly benchmarks enter the spanning regression with variance divisor $T$. The joint test uses a minimum-variance portfolio with annualized mean 4% and volatility 10%. |
| 96, 97 | The Bekaert–Hoerova premium is in variance points. Credit loss applies to the unsecured amount and funding applies after deducting reusable collateral. The sentiment example equally weights the management and performance factor spreads. |
| 100, 140 | Storage convenience yield is in basis points. The metals report uses $100[\log(F/S)-rT]$ in percentage points. The power-price scenario adds $14d^2\nu/(1+1.35I)$ dollars per MWh to the [gas cost implied by the heat rate](https://www.eia.gov/TodayinEnergy/detail.php?id=9911). Load shock $d$, capacity tightness $\nu$ and inventory $I$ are normalized. |
| 110, 124, 146 | The loss backtest uses the unconditional Acerbi–Székely `Z₂` statistic. Xiu uses signed lag-one autocovariance. The random sampling diagnostic reports the [cost of discreteness](#high-frequency-estimates-and-loss-functions). |

### Consumption, production and pricing kernels

| Tab | Interpretation |
|---|---|
| 49, 55, 57 | Campbell–Cochrane uses $B=0$. The habit shock vanishes at and above the surplus cutoff while mean reversion still affects the short rate. The Epstein–Zin arithmetic Hansen–Jagannathan bound is the coefficient of variation of the discount factor. The lognormal endowment tree solves $v=\mathbb E[MD'/D]\, (1+v)$ for price over dividends. [Zero covariance](https://jonsteinsson.com/teaching/ConsAssetPricing.pdf#page=28) leaves implied risk aversion unidentified. |
| 69, 71, 72 | Wachter uses $\beta=0.012$, equal normal-time drifts and unit EIS. The volatility-paradox scenario fixes the price-slope schedule. Pástor–Veronesi reports the return at the announcement in percentage points. Patton's SJC example uses symmetric forcing. |
| 75, 77 | The deposit demand calculation calls `try_with_household_preferences(0.25, 1.10, 1.0)` with zero management and loan-spread costs. In Gertler–Karadi, leverage is unbounded for $\mu\geq\lambda$ and the public financing share must be in `[0,1)`. |
| 93, 95, 96, 98, 100 | Hiring, investment and advertising use monthly flows. Marginal labor and capital $q$ include 1% monthly quit replacement and capital purchase cost. Organization capital uses [Table III, panel B](https://dimitris-papanikolaou.github.io/website/assets/papers/OrganizationCapital.pdf). The vintage ratio uses 2.8% quarterly depreciation and 2% annual log frontier growth. Job finding is matches per seeker per month. Brand capital contributes marginal $q$ plus its share of firm value. |
| 97, 104, 109–111 | Quarterly debt uses a 0.3 policy response at zero growth gap. Housing collateral uses the Table V slope −4.30 times normalized scarcity. Tallarini uses unit EIS, fixed labor and full depreciation. Generalized disappointment aversion leaves equality unpenalized. The housing-composition example uses 1936–2001 correlations and 16.56% stock volatility. |
| 123, 124, 127, 130 | The quarterly enforcement model reports the financial-shock equity premium in basis points. The dividend-strip kernel uses one quarter and Table 2 means. Yogo uses Table II panel A, EIS 0.024 and durable share 0.827. The monetary habit model supplies local risk aversion. Bond premia also need consumption–money growth covariance. |
| 136, 137, 139, 140 | The Abel dividend stream must converge. Galí uses a 1.5% time preference rate and a 0.75 consumption–dividend correlation. The ambiguity illustration uses Backus–Routledge–Zin preferences. Weil quotes $\ln\mathbb E[R]-\ln R_f$ under iid lognormal growth. |
| 141, 144–146 | Constantinides uses 1% interest, 3.7% time preference and 16.5% stock volatility. In Hansen–Sargent–Tallarini sample length affects detection error. The short rate needs `try_with_mean_log_growth`. The limited-sharing case assumes 17% equity volatility and 2% trend growth. Sundaresan sets $a=b$ and annual wealth volatility to `0.16 + 0.2 * credit_bump`. |

The regulatory calculators cover their documented inputs and rule versions.
Local implementation, legal netting eligibility, exemptions and supervisory
approval require separate review.
