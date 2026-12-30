# Numerical methods, differentiation and model assumptions

This guide describes mathematical patterns used in the workspace, with their
limits. The [reference guide](06_LITERATURE_AND_REFERENCES.md) provides literature.
Individual APIs and tests define the implemented approximations and boundaries.

## Forward and reverse AD

For \(f:\mathbb R^N\to\mathbb R^M\), forward mode evaluates Jacobian-vector
products and reverse mode evaluates vector-Jacobian products. Full derivatives
usually need N forward seeds or M reverse seeds. Actual cost depends on active
operations, storage and sparsity.
`Dual<N>` stores tangents, `Dual2<N>` stores a gradient and dense Hessian, and
`TapeVar` records reverse operations. Dense second-order storage is quadratic in
lane count and is distinct from a two-direction hyper-dual representation.
Arithmetic on tangent and Hessian rows runs in 8-, 4- and 2-wide portable-SIMD
chunks. Non-finite operands and divisors outside a safe exponent range take the
scalar path, and the parity tests require bit-identical results between the two.

`Jet1` adds one tangent order. A `Jet1<Dual2<N>>` calculation can therefore
request a third derivative. Use `Real::derivative_order()` when deciding how
many orders to propagate. Equality and ordering of `Dual` and `Dual2` compare
the primal value. Use `into_parts()` to test values and every derivative lane.
Use `same_value_and_risk` before replacing two expressions with one. Two
equal spot quotes can carry different tangents or refer to different tape
variables. Conversely, opposite weights on the same recorded variable
cancel before either can erase an earlier adjoint.
See the [AD contracts](../docs/API_FAILURE_CONTRACTS.md#calendars-curves-and-core-services)
for implicit solves, tape rollback and trial evaluations.

[The tape implementation](../crates/ql-ad/src/tape.rs) uses indexed arena data
and a thread-local active recording scope with guards, alongside an 8-lane
portable-SIMD tape (`ArenaTape<F64x8>`, `TapeVar8`, `SimdTapeScope`,
`SimdAdjointAccumulator`). `TapeScope::start_recording` and
`SimdTapeScope::start_recording` replace only the active scope while preserving
suspended outer `TapeGuard`/`SimdTapeGuard` frames on the guard stack.
Marks/rewinds support repeated path work, and
`TapeScope::rollback_on_err` / `SimdTapeScope::rollback_on_err` restore the
active tape length whenever a fallible kernel returns `Err`, preventing leaked
nodes across error paths. Portable-SIMD lanes share a unified pure-SIMD FDLIBM
rational `simd_erfc_exact` / `simd_erf_exact` ($\le 2\text{ ULP}$ across normal and
subnormal binary64 inputs) across `Simd<f64, N>` and `TapeVar8`, paired with
Cody–Waite / degree-13 Estrin `simd_exp`, double-double `simd_pow`, pure-SIMD
`exp_m1`, `ln_1p`, `tan`/`atan`/`atan2`, `sinh`/`cosh`, Acklam+Halley
`inv_norm_cdf`, and `smooth_heaviside_c2` on `TapeVar8`. In `ql-xva`,
`CgXvaEngine` provides full-tape (`cg_xva_sensi`), prefix-checkpointed
$O(1\text{-path})$ (`cg_xva_checkpoint`, with Danskin Bermudan LSMC and
`IftSystemSensitivity` par-quote pullbacks), and 8-lane SIMD prefix-checkpointed
(`cg_xva_simd_aad`) reverse-mode AAD for bilateral CVA, DVA, FCA, FBA, and MVA
with respect to multi-currency zero curves, FX spots, hazard pillars, funding
spreads, and `IrLgm1f`/`FxBs` volatilities (including clean cashflow-adjusted
P&L increments and `MvaDimMode::ConditionalRegression` pathwise regression-DIM
via `try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim`, alongside extended
`CgXvaTradeSpec` / `CgXvaMarketExtensions` coverage for `FxOption` (`CamFxOption`), `MtmResetXccy`, `Zciis`, and `Cds` (`CamSingleNameCds`)
(`cg_xva_extensions`) wired with multi-bucket `ql_models::LgmSwaptionVegaParConverter`
(`CgXvaIrLgmGridSpec`) and `CcLgmFxOptionVegaParConverter`);
pathwise adjoint accuracy still assumes fixed Monte Carlo draws and locally
smooth payoffs. Seeds, draw order, tape lifetime and reduction order are part of
reproducible sensitivity calculations.

## Implicit differentiation of calibration

At a differentiable converged root \(F(\theta(q),q)=0\) with nonsingular
\(F_\theta\),

\[
J=\frac{d\theta}{dq}=-F_\theta^{-1}F_q.
\]

For a scalar price, solve \(F_\theta^T w=V_\theta^T\) and propagate
\(-F_q^T w\), adding any direct quote dependence of V. This differentiates the
root equation rather than the iterative solver trace. Singular roots,
nonconvergence, changing active sets and exercise ties require explicit policies.

For \(V=V(\theta)\) and \(F(\theta,q)=f(\theta)-q\), the quote Hessian is

\[
\nabla_q^2 V=J^T\left(V_{\theta\theta}
-\sum_m w_m F_{m,\theta\theta}\right)J.
\]

This reduced formula assumes no mixed or second quote derivatives in F and no
direct quote dependence in V. General systems also need those terms. Calibration
curvature can matter even when V is linear in discount factors.

For weighted least squares with residuals \(r_i=P_i(\theta)-q_i\), fixed weights W
and stationarity \(G=J_P^TWr=0\),

\[
G_\theta=J_P^TWJ_P+\sum_i w_i r_i P_{i,\theta\theta},\qquad
G_q=-J_P^TW.
\]

Dropping the residual-Hessian term is the Gauss–Newton approximation. Accurate
local derivatives still depend on convergence, conditioning and the chosen model.

In staged multi-curve and FX/XCCY calibration (`ql-curves::composite_spline_solver`),
stage \(s\) solves \(G^{(s)}(\theta^{(s)},\theta^{(<s)}(q),q)=0\) over hybrid cubic
log-discount B-splines, central-bank meeting steps, and turn-window spikes. When
stage dependencies form a DAG, block-triangular forward substitution propagates
\(d\theta/dq\) across stages without assembling a monolithic global Jacobian, and
second-order `Dual2` Cross-Gamma augments the reduced quote Hessian above with the
mixed quote-parameter (\(F_{\theta q}\)) and upstream-stage curvature contractions.
This assumes fixed spline knots, meeting dates and turn windows, nonsingular stage
blocks \(G^{(s)}_{\theta^{(s)}}\), and \(C^2\) residuals at the converged root;
roughness-penalized overdetermined stages differentiate the penalized normal
equations rather than exact pillar interpolation.

Given zero-rate or hazard-rate pillars \(z\in\mathbb R^N\) and fair par rates or
par CDS spreads \(c^{\mathrm{par}}(z)\in\mathbb R^N\) with Jacobian
\(J_{rc}=\partial c_r^{\mathrm{par}}/\partial z_c\), `ZeroToParConverter`
(`ql-portfolio::par_sensitivity_and_pnl`) maps zero sensitivities to par
sensitivities via \(\delta_{\mathrm{par}}=J^{-T}\delta_{\mathrm{zero}}\) and
par stress scenarios via \(\Delta z=J^{-1}\Delta c^{\mathrm{par}}\), preserving
first-order P&L invariance \(\delta_{\mathrm{zero}}^T\Delta z=\delta_{\mathrm{par}}^T\Delta c^{\mathrm{par}}\);
optional diagonal-floor or Tikhonov regularization trades controlled bias for
invertibility when benchmark pillars are weakly conditioned. Analogously,
`CcLgmFxOptionVegaParConverter` (`ql-models::cross_asset_model`)
inverts the lower-triangular Jacobian
\(J_{ij}=\partial\sigma_{\mathrm{imp}}(T_i)/\partial\sigma_{\mathrm{FX},j}\)
(including cross-currency IR–FX correlation terms) by exact forward substitution.
Using cached `MultiCurvePortfolioDag` `Dual2` factor jets, `PnlExplainEngine`
decomposes clean full-revaluation P&L \(V(t_0,m_1)-V(t_0,m_0)\) into first-order
delta \(\nabla_q V\cdot\Delta q\), second-order diagonal and cross gamma
\(\tfrac{1}{2}\Delta q^T H_q V\,\Delta q\), and time-step theta/roll-down
\(V(t_1,m_0)-V(t_0,m_0)+\mathrm{CF}_{t_0\to t_1}\), isolating higher-order
unexplained residuals.

For multi-step historical simulation and stress testing
(`ql-portfolio::scenario_and_par_stress`), `HistoricalScenarioGenerator` applies
holding-period (`mpor_steps` \(= m\)) returns of historical market factor \(q_t\)
(`Absolute`: \(q_{t+m}-q_t\), `Relative`: \(q_{t+m}/q_t - 1\), or `Log`:
\(\ln(q_{t+m}/q_t)\)) onto the base market, with optional Hull–White EWMA
volatility scaling \(r_t^{\mathrm{scaled}} = r_t\,\hat\sigma_{\mathrm{cur}}/\hat\sigma_t\)
from one-step returns \(r_t\) and current/historical volatilities
\(\hat\sigma_{\mathrm{cur}}, \hat\sigma_t\) defined by
\(\hat\sigma_{t+1}^2 = \lambda\hat\sigma_t^2 + (1-\lambda)r_t^2\)
(\(\lambda\in(0,1)\); multi-step windows \(m>1\) scale by the RMS window
volatility). `ParStressScenarioConverter` maps named par IR/CDS curve shocks
\(\Delta c^{\mathrm{par}}\) both via first-order inverse-Jacobian projection
\(\Delta z_{\mathrm{lin}} = J^{-1}\Delta c^{\mathrm{par}}\) and via exact
nonlinear damped-Newton re-bootstrap solving
\(c^{\mathrm{par}}(z_0 + \Delta z_{\mathrm{ex}}) = c^{\mathrm{par}}(z_0) + \Delta c^{\mathrm{par}}\)
(propagating stressed IR discount curves into linked credit curves via
`CreditDiscountLink::SnapshotCurve`), exposing the par-to-zero convexity residual
between exact and linearized portfolio values \(V_{\mathrm{ex}} - V_{\mathrm{lin}}\).
Relative and log returns require strictly positive levels, and exact re-bootstrap
falls back to Tikhonov regularization only when intermediate Jacobians become
ill-conditioned.

## Constrained allocation, spectral shrinkage and risk budgeting

For box-constrained Markowitz allocation, a locally unchanged active set permits
a reduced KKT solve. With bound indices B and free indices F:

\[
\begin{bmatrix}\gamma\Sigma_{FF}&1\\1^T&0\end{bmatrix}
\begin{bmatrix}w_F\\\nu\end{bmatrix}
=\begin{bmatrix}\mu_F-\gamma\Sigma_{FB}w_B\\1-1^Tw_B\end{bmatrix}.
\]

Bound sensitivities must be carried through \(w_B\). In general box- and
equality-constrained strictly convex quadratic programs
(`ql_ad::try_solve_box_equality_qp_ift`), given free indices \(F\) and active
bound indices \(B\), provided \(E_F\) has full row rank, \(Z_F^T H_{FF} Z_F \succ 0\)
on \(\ker(E_F)\), and strict complementarity holds on \(B\), one or two
fixed-Jacobian Newton–IFT sweeps against the primal \(f64\) reduced KKT matrix
recover exact first- and second-order (`Dual`, `Dual2`, `TapeVar`) sensitivities
with respect to \((H, c, E, d, \ell, u)\) while rejecting active-set kinks
(`DegenerateActiveSet`). Multi-period constrained
convex allocation (`ql-portfolio::schur_allocation`) extends active-face KKT
implicit differentiation to coupled horizon weights with box, leverage and \(L^1\)
turnover penalties. Classical derivatives exist only in the interior of a fixed
active face; at face switches where a bound or zero-trade turnover deadband
activates or deactivates, the optimal policy is piecewise smooth (directionally
differentiable) rather than classically differentiable. Risk budgeting instead uses
\(\Sigma y-b/y=0\), with Jacobian \(\Sigma+\operatorname{diag}(b_i/y_i^2)\),
and normalizes \(w=y/(1^Ty)\). Positive budgets and suitable covariance conditions
are needed for the usual convexity argument.

For nonlinear spectral covariance shrinkage (`ql-portfolio::spectral_shrinkage`),
a symmetric sample covariance \(S=U\operatorname{diag}(\lambda)U^T\) maps to
\(\hat\Sigma=U\operatorname{diag}(d(\lambda))U^T\) (`QIS`, `LIS`, `GIS`, or
Epanechnikov `ANS`, including the singular \(p > n_{\mathrm{eff}}\) Ledoit–Wolf
2022 §4.3 `LIS`/`GIS` regime with exact block Loewner VJP across the null
subspace). Given a symmetrized upstream cotangent \(\bar\Sigma\) and
\(\tilde{\bar\Sigma}=U^T\bar\Sigma U\), the Daleckii–Krein / Loewner VJP
(`loewner_spectral_vjp`) sets \(\bar S=U\tilde{\bar S}U^T\) with diagonal entries
\(\tilde{\bar S}_{ii}=\sum_k(\partial d_k/\partial\lambda_i)\tilde{\bar\Sigma}_{kk}\)
from cross-spectrum shrinkage coupling and off-diagonal entries
\(\tilde{\bar S}_{ij}=L_{ij}\tilde{\bar\Sigma}_{ij}\) with
\(L_{ij}=(d_i-d_j)/(\lambda_i-\lambda_j)\) for \(i\neq j\). In the confluent limit
\(|\lambda_i-\lambda_j|\to 0\), difference quotients cancel catastrophically and are
replaced by the analytical derivative limit, which requires \(d\) to be
continuously differentiable on the spectrum.

## Differential learning and PCA

A differential regression loss combines value and derivative labels:

\[
L=\mathbb E[(\hat V(X)-Y)^2]
+\lambda\sum_j a_j\mathbb E[(\partial_j\hat V(X)-Z_j)^2].
\]

Differential PCA studies \(\mathbb E[\nabla Y\nabla Y^T]\), whereas classical PCA
studies state covariance. Gradient scaling, noisy labels and discontinuous
payoffs affect both procedures. No fixed sample-efficiency multiplier or
explained-risk percentage follows from using AD labels. See Glasserman and
Karmarkar's [discontinuous-payoff discussion](https://arxiv.org/abs/2512.05301).

For discontinuous payoffs \(g(X_T)\) (`ql-dml::discontinuous_dml`), naive pathwise
tangents vanish almost surely and miss Dirac boundary terms. Likelihood-ratio
(`LRM`) labels \(g(X_T)\nabla_\theta\log p(X_T\mid X_0)\) are unbiased when a
smooth transition density \(p\) justifies differentiating under the integral sign,
and leave-one-out (`LOO`) control variates subtract out-of-fold baselines without
introducing in-sample score correlation bias. For discrete barriers over \(M\)
monitoring steps, differentiating only the first-step transition density
(`FirstStepBarrierLrm`) keeps score variance at \(O(1/\Delta t_1)\) rather than
the \(O(M/\Delta t)\) blow-up of full-path Euler score sums, whereas hybrid `PW-LR`
mollifies kinks over width \(\varepsilon\) to trade controlled smoothing bias for
lower variance. Joint value-delta-gamma surrogates (`SecondOrderTwinNet`,
`GammaDiffPolynomialRegressor`) remain limited by heavy-tailed second-order score
variance on short horizons.

## PDE, trees and simulation

ADI splitting writes a multidimensional operator as a mixed-derivative part and
unidirectional parts. Douglas, Craig–Sneyd, Modified Craig–Sneyd and
Hundsdorfer–Verwer have different accuracy/stability conditions; MCS is not
unconditionally stable for arbitrary parameters. Nonuniform grids, boundary
conditions and damping of nonsmooth initial data matter. Independent directional
tridiagonal solves can be batched, but row alignment and pivot policies must
match the discretization. See [Haentjens and in 't Hout](https://arxiv.org/abs/1111.4087).

A calibrated short-rate tree fits successive curve discounts by forward state
prices before rollback. An additive short-rate shift can satisfy
\(\alpha_m=\log(\sum_jQ_{m,j}e^{-x_j\Delta t}/P(0,t_{m+1}))/\Delta t\).
Exercise order, accrued coupons and mapping irregular dates onto tree steps
remain financial conventions, not storage details. For 1F Linear Gaussian Markov
multi-leg Bermudan options (`ql-rates::multileg_lgm_solvers`),
`LgmConvolutionSolver` rolls numeraire-deflated values \(U(t)=V(t)/N(t,z)\)
backward between exercise dates in single exact Gaussian steps via Hagan
piecewise-linear or Gauss–Hermite quadrature on \([-s_x\sqrt{\zeta(t)},+s_x\sqrt{\zeta(t)}]\),
whereas `LgmFdSolver` solves \(\partial_t U+\frac{1}{2}\alpha(t)^2\partial_{zz}U=0\)
with Crank–Nicolson stepping and Rannacher implicit-Euler half-steps at exercise
discontinuities; grid half-width \(s_x\), quadrature order, and interpolation rule
determine numerical discretization error. The same 1F LGM framework prices
Bermudan/American callable and putable risky bonds
(`ql-fixed-income::lgm_callable_and_bond_basket::NumericLgmCallableBondEngine`)
via Gauss–Hermite convolution or Crank–Nicolson + Rannacher rollback under
either stepwise survival plus midpoint default recovery (`StepSurvivalRecovery`)
or ORE effective bond discounting
\(P_{\mathrm{eff}}(0,t)=P_{\mathrm{ref}}(0,t)e^{-st}Q(0,t)^{1-R}\), with
optional smooth exercise (`smooth_exercise_eps`), IFT-lifted
`solve_implied_bond_spread` (`Dual`/`Dual2`/`ArenaTape`), and multi-issuer
`DatedBondBasket` jump-to-default aggregation
\(w_i\,\mathrm{FX}_i\,(V_{i,\mathrm{dirty}}-R_i N_i)\). For Bermudan knock-out
interest rate swaps (`ql-rates::knockout_swap_and_rate_digital::DatedKnockOutSwap`),
1F LGM backward Gaussian convolution locates each monotone barrier state root
\(z_k^*\) (`RemainingSwapRate` or `IborFixing`) by primal Brent + Newton + 1D
IFT lift and integrates survival and knock-out rebate domains separately via
boundary-split Gauss–Legendre panels over natural cubic splines, avoiding
step-function grid smearing while preserving exact Leibniz boundary derivatives.

For shifted-SABR forward densities (`ql-vol::kls_sabr_pde_and_arbitrage`),
`KlsSabrPdeDensity` takes initial forward \(F_0\), displacement \(s\) with
\(F_0 + s > 0\), volatility scale \(\alpha > 0\), CEV exponent \(\beta\in[0,1]\),
vol-of-vol \(\nu\ge 0\), and correlation \(\rho\in(-1,1)\), mapping shifted
forwards \(F + s > 0\) through effective coordinates

\[
y(F)=\int_{F_0}^{F}\frac{du}{(u+s)^\beta},\qquad
z(y)=\frac{1}{\nu}\ln\!\left(\frac{\sqrt{1+2\rho\zeta+\zeta^2}+\zeta+\rho}{1+\rho}\right),
\qquad \zeta=\frac{\nu y}{\alpha},
\]

using smooth analytic series across \(\beta\to 1\) and \(\zeta\to 0\). It
advances interior cell probability masses \(Q_j\) (at cell nodes \(F_j\)) and
absorbing boundary masses \((P_L,P_R)\) on \([F_{\min},F_{\max}]\)
(\(F_{\min}\ge -s\)) via four Rannacher implicit-Euler substeps followed by
two-stage \(L\)-stable Lawson–Swayne DIRK steps (\(\theta=1-\sqrt{2}/2\),
extrapolation weights \(c_2=\sqrt{2}+1\), \(c_1=-\sqrt{2}\)) with exponential
drift factor \(\exp(\rho\nu\alpha\Gamma(F)t)\), where
\(\Gamma(F)=[(F+s)^\beta-(F_0+s)^\beta]/(F-F_0)\) (smoothly extended to
\(\beta(F_0+s)^{\beta-1}\) at \(F=F_0\)). The conservative flux scheme preserves
unit mass \(\sum_j Q_j+P_L+P_R=1\) and the discrete martingale identity
\(\sum_j F_j Q_j+F_{\min}P_L+F_{\max}P_R=F_0\), pairs moment-exact intra-cell
linear densities with IFT-lifted implied volatilities, and depends on grid width
and step counts for continuous-limit convergence.

Alongside the PDE solver, `CarrMadanMarginalProbability` and `CarrMadanSurface`
check undiscounted calls \(C_i=C(T,K_i)\) on strictly increasing strikes
\(K_0<\dots<K_{M-1}\) with forward \(F\) and discrete slopes
\(d_j=(C_j-C_{j-1})/(K_j-K_{j-1})\) (\(j=1,\dots,M-1\)) for intrinsic bounds
\(C_i\ge (F-K_i)_+\), call-spread bounds \(-1\le d_j\le 0\), butterfly convexity
\(d_j\ge d_{j-1}\) (giving discrete probabilities \(p_0=1+d_1\),
\(p_j=d_{j+1}-d_j\) for \(1\le j\le M-2\), and \(p_{M-1}=-d_{M-1}\) summing to
\(1\)), and across expiries \(T_k<T_{k+1}\) calendar-spread monotonicity of
\(C(T_k,K(m))/(F(T_k)+s)\) along forward-moneyness rays
\(m=(K+s)/(F(T)+s)\) (or \(C(T_k,F(T_k)+m)\) under Bachelier normal quotes).
Discrete checks certify static arbitrage freedom on the tested grid up to
tolerance, not arbitrary off-grid interpolations.

For equity-credit coupling (`ql-models::dejd::DefaultableEquityJumpDiffusion`),
Andersen–Buffum defaultable equity jump-diffusion evolves

\[
\frac{\mathrm{d}S_t}{S_{t^-}}=\bigl(r(t)-q(t)+\eta h(t,S_{t^-})\bigr)\,\mathrm{d}t
+\sigma(t)\,\mathrm{d}W_t-\eta\,\mathrm{d}N_t,\qquad
h(t,S)=h_0(t)\left(\frac{S_0}{S}\right)^p,
\]

with elasticity \(p\ge 0\) (smoothly \(C^\infty\) wing-capped at
`max_hazard_rate`) and fractional jump-to-recovery loss \(\eta\in[0,1]\).
Scharfetter–Gummel exponentially-fitted log-spot operators paired with Rannacher
implicit-Euler and Crank–Nicolson stepping support both backward PDE valuation
(injecting the post-default recovery source
\(h(t,S)\,V_{\mathrm{BS}}((1-\eta)S,K,T-t)\), which reduces to \(0\) for calls
and \(h(t,S)KP(t,T)\) for puts at \(\eta=1\)) and conservative forward
Fokker–Planck density evolution preserving \(Q(0,T)+P_{\mathrm{def}}(0,T)=1\)
(tracking post-default shifted masses when \(\eta<1\)). Sequential
piecewise-constant \((h_0(t_k),\sigma(t_k))\) calibration uses an exact Merton
analytic fast path at \((p=0,\eta=1)\) or `Alternating`/`Simultaneous`
log-Newton Fokker–Planck solves lifted through \(2\times 2\) strip IFT
Jacobians; grid resolution, wing cap, and time steps govern discretization error
for \(p>0\).

Longstaff–Schwartz learns a continuation policy and evaluates it on separate
paths. Pathwise differentiation with a frozen policy is not automatically an
unbiased derivative of the optimal-stopping value. Primal/dual bounds require
appropriate martingales; finite-sample estimates have statistical error.
For non-Markovian drivers such as fractional Brownian motion and rough Bergomi
(`ql-mc::signature_stopping`), truncating Chen's time-augmented iterated-integral
path signature \(S^{\le N}(X)_{0,t}\) (or its Lyndon-word Lie log-signature) supplies
history-aware basis functions for primal stopping and discrete Itô signature
martingales \(M_t=\sum_k\langle\ell,S^{\le N}_{0,t_k}\rangle\Delta W_{t_k}\) for
non-nested dual upper bounds ([Bayer, Pelizzari & Schoenmakers](https://arxiv.org/abs/2312.03444)).
Duality holds for any integrable martingale in expectation, but finite
truncation (`1 <= N <= 16` within `MAX_SIGNATURE_DIMENSION = 131_072`), discrete
exercise/quadrature grids, and finite regression samples leave a positive
primal-dual gap and statistical estimation error.
Philox, Sobol, Brownian bridges and antithetics address different aspects of
simulation. Randomized-QMC error estimates require the stated randomization.

## Discontinuities, scripts and autocallables

Flat payoff bytecode avoids repeated AST traversal and makes inputs explicit.
In the Savine-style DSL pipeline (`ql-scripting::parser`, `domain_passes`), outward-rounded
IEEE-754 interval abstract interpretation (`analyze_script_domains`) propagates sound
envelopes across arithmetic and conditional blocks to fold provably dead branches
(`fold_constant_conditions`) before lowering live discontinuities into $C^2$ quintic
Hermite indicators (`CompiledMultiAssetScript`). A smooth indicator of half-width
\(\varepsilon\) changes a discontinuous payoff into a differentiable approximation: compare
widths, grids and independent estimators rather than treating a smooth Greek as an exact
discontinuous-payoff Greek. Likelihood-ratio methods offer a different bias/variance
trade-off when their transition-density assumptions hold.

In multi-currency cross-asset XVA simulation (`ql-models::cross_asset_model`,
`ql-xva::cam_amc_cube`), evolving Linear Gaussian Markov (`LGM1F`) interest-rate states,
log-FX spots, Dodgson–Kainth or Jarrow–Yildirim inflation, Gaussian or shifted CIR++
credit, equity, and Schwartz commodity factors under the domestic numeraire
\(N_0(t,z_0(t))\) admits exact Gaussian transitions over arbitrary time steps for
linear and log-linear factors. In `ql-models::cross_asset_model::jy_and_cirpp`,
`InfJyComponent` couples nominal and real LGM1F states \(z_n, z_r\) (with factor
loadings and volatilities \((H_n,\alpha_n)\), \((H_r,\alpha_r)\)) and log-CPI
\(y_I=\ln(I(t)/I_0)\) (spot volatility \(\sigma_I\)) under \(\mathbb{Q}^{N_0}\)
with PSD \(3\times 3\) correlations \((\rho_{nr},\rho_{nI},\rho_{rI})\),
deterministic real-rate drift
\(\gamma_r(u)=-H_r(u)\alpha_r(u)^2+\rho_{nr}H_n(u)\alpha_n(u)\alpha_r(u)-\rho_{rI}\alpha_r(u)\sigma_I(u)\),
piecewise 16-point Gauss–Legendre transition kernels
\(X(t_1)=AX(t_0)+m+L\xi\) (state \(X=[z_n,z_r,y_I]^T\), transition \(A\), drift
\(m\), Cholesky factor \(L\), \(\xi\sim\mathcal{N}(0,I_3)\)), and exact
year-on-year convexity exponent

\[
C(t;S,T)=\bigl(H_r(S)-H_r(T)\bigr)\int_t^S\!\Bigl[(H_r(S)-H_r(u))\alpha_r(u)^2
-\rho_{nr}(H_n(S)-H_n(u))\alpha_n(u)\alpha_r(u)
-\rho_{rI}\alpha_r(u)\sigma_I(u)\Bigr]du,
\]

giving \(\mathbb{E}_t^{\mathbb{Q}^T}[I(T)/I(S)]=\frac{P_r(t,T)/P_n(t,T)}{P_r(t,S)/P_n(t,S)}e^{C(t;S,T)}\)
for nominal and real zero bonds \(P_n, P_r\), while ZCIIS and YoY caplets/floorlets
price analytically in Black-76 with sequential piecewise-constant \(\sigma_I\)
calibration (quadratic strip root or coupled Brent + 1D IFT).

For stochastic credit and dimensional reduction within the same framework,
`CrCirppComponent` models hazard intensity \(\lambda(t)=y(t)+\psi(t)\) via
\(dy_t=\kappa(\theta-y_t)\,dt+\sigma\sqrt{y_t}\,dW_t\) (mean reversion
\(\kappa>0\), long-run level \(\theta>0\), volatility \(\sigma\ge 0\), initial
state \(y_0>0\)) and deterministic shift \(\psi(t)\) whose integral
\(\Psi(t_0,t_1)=\int_{t_0}^{t_1}\psi(u)\,du\) fits market survival pillars
identically at \(t=0\), yielding affine conditional survival
\(S(t,T\mid y_t)=e^{-\Psi(t,T)}A_{\mathrm{CIR}}(t,T)e^{-B_{\mathrm{CIR}}(t,T)y_t}\).
Path stepping uses positivity-preserving Andersen QE (\(C^2\) quintic blending
across variance-to-squared-mean ratio \(\psi_{\mathrm{QE}}\in[1.2,1.8]\) with a
smooth softplus floor for AD continuity) or Brigo–Alfonsi (\(\kappa\Delta t<1.9\)),
and European single-name CDS options decompose via Jamshidian's 1D-IFT-lifted
critical state \(y^*\) into noncentral \(\chi^2\) terms plus optional
non-knock-out front-end protection. `ProjectedCrossAssetModel` extracts a
lower-dimensional `CrossAssetModel` retaining domestic currency `0`, requested
components, their exact PSD correlation submatrix, and `state_embedding_map`,
preserving marginal Gaussian step moments identically without simulating unused
factors. Given a realized horizon state at \(t\ge 0\),
`CrossAssetImpliedTermStructures`
(`ql-models::cross_asset_model::implied_ts_and_lgm_eq`) exposes conditional
LGM-1F yield curves (`CamImpliedYieldCurve`:
\(P_i(t,T\mid z_i(t))=\frac{P_i(0,T)}{P_i(0,t)}\exp\bigl(-(H_i(T)-H_i(t))z_i(t)-\frac{1}{2}(H_i(T)^2-H_i(t)^2)\zeta_i(t)\bigr)\)),
JY conditional real bonds, forward CPI, and YoY ratios, CIR++ conditional
survival/hazard rates, conditional European swaption volatilities
(`CamImpliedSwaptionVol` via Jamshidian decomposition on
\(\Delta\zeta_i=\zeta_i(T_{\mathrm{exp}})-\zeta_i(t)\), falling back in the
short-expiry, zero-variance, or deep-OTM \(|x^*(K)|/\sqrt{\Delta\zeta}>8\)
regimes to an IFT-lifted zero-variance Jamshidian root \(x^*(K)\) with Varadhan
asymptotics \(\frac{K-F}{x^*(K)}\bar\alpha\) or
\(\frac{\ln((K+s)/(F+s))}{x^*(K)}\bar\alpha\)), and coupled FX/equity forward
variances (`CamImpliedFxVol`, `CamImpliedEqVol` via knot-split 16-point
Gauss–Legendre integration). Within the same model,
`AnalyticCrossAssetLgmEqEngine` prices European equity options in closed form
across `Native`, `Composite` (integrating equity, FX, and settlement-IR
covariance), and `Quanto` (multiplying the equity forward by
\(\exp(-\mathrm{Cov}_{t_0,T}(\ln S_T^{\mathrm{fwd}},\ln X_{i\to d,T}^{\mathrm{fwd}}))\))
conventions. Two-pass out-of-sample American Monte Carlo (`CrossAssetAmcCubeEngine`)
regresses numeraire-deflated cashflows \(V/N_0\) onto standardized polynomial bases
so martingale orthogonality holds without discounting bias before scaling by
\(N_0(t_m,z_0(t_m))\) into horizon mark-to-market cubes; finite basis degree, ridge
regularization, and finite training paths leave controlled projection and
statistical error.

Worst-of autocallables combine a smooth minimum with coupon, call and knock-in
gates. `price_worst_of_autocallable_reverse_aad_typed` computes all spot, vol,
rate, and Cholesky correlation sensitivities in a single reverse `ArenaTape`
sweep, while legacy `price_worst_of_autocallable_aad` preserves chunked
`Dual<16>` lanes. The separate DML Cholesky adjoint has a different
implementation and error policy.

## Regulatory attribution, anticipated BSDEs and interval branch-and-bound

Empirical Expected Shortfall \(\operatorname{ES}_\alpha(w)\) is convex and
piecewise linear in trade weights \(w\). Away from VaR order-statistic ties, a
single reverse sweep across the `FRTB-IMA` `ACR` / `IMCC` / `SES` / `DRC`
scenario DAG (`ql-xva::frtb_ima_attribution::attribute_frtb_ima_acr_dag`) yields
exact Euler trade attributions. At VaR ties, \(\operatorname{ES}_\alpha\) is
non-smooth and naive tie permutations include algebraically infeasible extreme
points; `analyze_es_clarke_subdifferential` solves two-phase Bland-simplex linear
programs to retain only perturbation-realizable extreme vertices of the Clarke
subdifferential \(\partial_C\operatorname{ES}_\alpha(w)\). Across desks, discrete
`PLAT` zone surcharges and non-smooth maxima break local Euler additivity, where
stratified antithetic Shapley sampling (`allocate_frtb_ima_shapley_stratified`)
allocates incremental coalition capital instead.

Coupled XVA and `KVA` (`ql-xva::xva_bsde_simm`) involve backward drivers that
depend on conditional expectations of future margin and capital. The explicit
backward Anticipated BSDE (`ABSDE`) formulation (`solve_anticipated_bsde_xva`)
replaces iterative Picard sweeps with one backward regression pass, trading outer
iteration cost against basis-approximation bias. From two independent continuation
draws \(Y_p^{(1)},Y_p^{(2)}\) simulated from identical step-\(k\) Markov states
\(X_{p,k}\), the twin-MC cross-product
\(\hat E_k^2=\frac{1}{P}\sum_{p=1}^P(\hat g_k(X_{p,k})-Y_p^{(1)})(\hat g_k(X_{p,k})-Y_p^{(2)})\)
(`certify_absde_twin_mc_error`) is an unbiased estimator of the conditional \(L^2\)
regression error \(\mathbb E[(\hat g_k(X_k)-\mathbb E[Y\mid X_k])^2]\) without
\(O(P^2)\) nested simulation, though finite-sample realizations can be slightly
negative when true projection error is small relative to path noise.

Discrete trade compression, clearing routing and hedge-lot co-optimization across
`SA-CCR`, `SA-CVA`, `FRTB-SA`/`CTP`, `FRTB-IMA` and `QCCP` (`ql-portfolio`,
`ql-xva`) prunes subtrees using outward-rounded IEEE-754 interval enclosures
(directed ULP bounds on quadratic forms, square roots and selective `ES` order
statistics). Outward rounding certifies global optimality of the discrete integer
decision for the implemented algebraic capital objective at fixed scenario and
sensitivity inputs; it does not bound model-specification error, and `Dual2` quote
sensitivities at the winning node assume the discrete optimal regime remains
locally invariant.

CRIF-based ISDA SIMM (`v2.6`–`v2.8`) and BCBS-IOSCO IM Schedule engines
(`ql-xva::crif_simm`) propagate `<T: Real>` derivatives through risk-weight,
concentration-threshold, and curvature \(\lambda(\theta)\) formulas; local
derivatives are piecewise smooth and exhibit kinks at concentration thresholds
and zero-sensitivity boundaries. Pathwise CSA collateral accounts
(`ql-xva::collateral_and_allocation`) enforce explicit MPoR lag conventions
(`CollateralLagMode`), thresholds, and MTAs before Pykhtin–Rosen marginal Euler
allocation decomposes netting-set CVA, DVA, FCA, and FBA additively across trades
via conditional exposure contributions \(\mathbb E[V_i(t)\mathbf 1_{\{E(t)>0\}}]\)
(alongside relative-fair-value and incremental-standalone methods).

For forward Dynamic Initial Margin (`ql-xva::dim_and_dynamic_credit_xva`),
`RegressionDimCalculator` runs two-stage polynomial ridge regression on simulated
MPOR value changes \(\Delta V_k(\omega)\) over standardized state basis
\(\phi(X_{t_k})\), estimating conditional drift \(\hat\mu_k(X_{t_k})\) and
conditional squared-residual variance \(\hat v_k(X_{t_k})\). A smooth positive
variance floor \(v_{\mathrm{pos}}=\tfrac{1}{2}(v+\sqrt{v^2+\epsilon^2})+\epsilon_{\min}\)
(\(\epsilon,\epsilon_{\min}>0\)) preserves AD smoothness and yields pathwise
\(\mathrm{DIM}(t_k,\omega)=z_\alpha\sqrt{v_{\mathrm{pos}}(t_k,\omega)}\,h_{\mathrm{scale}}\)
at confidence \(\alpha\in(0.5,1)\) and horizon multiplier \(h_{\mathrm{scale}}\)
(`NormalParametric` \(z_\alpha=\Phi^{-1}(\alpha)\) or `EmpiricalStandardized`
residual quantiles), with optional \(t_0\) anchor scaling
\(\mathrm{IM}_0/\overline{\mathrm{DIM}}(t_0)\), DIM-reduced positive exposure
\((E-\mathrm{DIM})_+\), and time-integrated MVA
\(\sum_k s_{\mathrm{IM}}(t_k)P(0,t_k^*)S(t_k^*)\overline{\mathrm{DIM}}(t_k)\Delta t_k\)
(for IM funding spread \(s_{\mathrm{IM}}\), discount factor \(P\), survival
weight \(S\), and step \(\Delta t_k\)). `DynamicDeltaVarDimCalculator` evaluates
pathwise parametric Delta-Gamma-Normal VaR from factor sensitivities
\((\delta,\Gamma)\) (symmetrized \(\tilde\Gamma=\tfrac{1}{2}(\Gamma+\Gamma^T)\))
and PSD MPOR factor covariance \(\Sigma\) via \(A=\tilde\Gamma\Sigma\):
\(\mu=\tfrac{1}{2}\operatorname{tr}(A)\),
\(\sigma^2=\delta^T\Sigma\delta+\tfrac{1}{2}\operatorname{tr}(A^2)\),
skewness \(\gamma_1=[\operatorname{tr}(A^3)+3\delta^T\Sigma\tilde\Gamma\Sigma\delta]/\sigma^3\),
and excess kurtosis
\(\gamma_2=[3\operatorname{tr}(A^4)+12(\tilde\Gamma\Sigma\delta)^T\Sigma(\tilde\Gamma\Sigma\delta)]/\sigma^4\)
across `DeltaNormal`, `DeltaGammaNormal`, `DeltaGammaCornishFisherSkew`, and
`DeltaGammaCornishFisherFull` (the Cornish–Fisher expansions are asymptotic and
can lose monotonicity under extreme kurtosis).

For stochastic-credit wrong-way risk and portfolio credit migration in the same
module, `DynamicCreditXvaCalculator` aggregates exposures jointly against
correlated pathwise counterparty and own survival cubes
\(S_C(t_k,\omega)=\exp(-\int_0^{t_k}\lambda_C(u,\omega)\,du)\) and
\(S_B(t_k,\omega)\) (from `CirPlusPlus`, `OrnsteinUhlenbeck`, or `Lognormal`
hazard intensities \(\lambda_C,\lambda_B\)) using pathwise default increments
\((S_C(t_{k-1},\omega)-S_C(t_k,\omega))_+\), separating unilateral/bilateral CVA,
DVA, FCA, FBA, and MVA from the marginal-survival benchmark `independent_cva`
(built from path-averaged \(\bar S_C(t_k)\)) to quantify wrong-way-risk uplift
\(\mathrm{CVA}-\mathrm{CVA}_{\mathrm{ind}}\). `CreditMigrationCalculator` scales
an \(R\times R\) stochastic rating transition matrix \(P\) (final row absorbing
Default) to horizon \(T\) via discrete powers \(P^n\), matrix-logarithm generator
\(\exp(QT)\) (Newton matrix square root with non-negative off-diagonal projection
when \(P\) is not strictly embeddable), or explicit \(Q\), and maps Gaussian
single- or multi-factor copula latent returns
\(Z_i=w_i^T F+\sqrt{1-w_i^T\Sigma_F w_i}\,\varepsilon_i\) (for obligor loadings
\(w_i\), factor correlation \(\Sigma_F\), systematic factors \(F\), and
idiosyncratic shock \(\varepsilon_i\)) across ordered probit thresholds
\(\Phi^{-1}(\sum_{j\ge r}P_{r_0,j}(T))\) from initial rating \(r_0\) to separate
carry, mark-to-market migration P&L, default-only P&L, Credit VaR, and Credit ES.

Complementing regression and Delta-VaR DIM proxies,
`PathwiseDynamicSimmCalculator` (`ql-xva::dynamic_simm_and_smrc`) evaluates full
ISDA SIMM (`v2.6`–`v2.8`) per `(time, path)` node from structured
`PathwiseSensitivitySlice` or CRIF grids, applies optional smooth \(t_0\) anchor
scaling (using a scale-normalized cubic blend that equals \(1\) with zero slope
at vanishing model \(t_0\) IM and matches
\(\mathrm{IM}_{0,\mathrm{actual}}/\mathrm{IM}_{0,\mathrm{model}}\) away from
zero), tracks expected and empirical peak quantile DIM profiles, and integrates
MVA \(\int s_f(t)P(0,t)Q_B(t)\overline{\mathrm{IM}}(t)\,dt\) via
`Trapezoidal`, `LeftEndpoint`, or `RightEndpoint` quadrature. Alongside it,
`SaCcrSaCvaCrifGenerator` normalizes ISO currencies (`CNH` \(\to\) `CNY`) and FX
pairs to emit deterministic sorted `Call`/`Post`-signed CRIF tables and
bank-perspective Basel MAR50 `SaCvaSpec` factor inputs (splitting cross-currency
`FXVol` equally across both non-calculation currencies).

For portfolio-level standardized capital and discrete credit-rating migration
aggregation (`ql-portfolio::smrc_and_multistate_npv`), `SmrcCapitalCalculator`
maps IR, FX (major/minor), equity, commodity, and IG/HY credit notionals into
supervisory maturity-band risk weights \(w_b\), aggregates directional net and
gross weighted charges via \(w_{\mathrm{net}}|\sum W_i|+w_{\mathrm{gross}}\sum|W_i|\)
(default \(0.4\,\mathrm{Net}+0.6\,\mathrm{Gross}\), with optional smooth
\(|\cdot|\) \(\sqrt{x^2+\epsilon^2}-\epsilon\)), and scales capital to RWA.
`MultiStateNpvAggregator` aggregates trade valuations across \(K\ge 2\) discrete
rating states (final state \(K-1\) absorbing default) over single snapshots or
multi-horizon `MultiStatePortfolioCube` inputs: it nets pre-default close-out
values \(E_{\mathrm{NS}}=\sum_i E_i\) across each netting set before applying
exposure-weighted recovery \(\bar R\) and signed CSA collateral \(C_0\)
(\(U_{\mathrm{NS}}=(E_{\mathrm{NS}}-C_0)_+\),
\(V_{\mathrm{NS}}^{\mathrm{def}}=E_{\mathrm{NS}}-(1-\bar R)U_{\mathrm{NS}}\)),
and computes migration P&L \(\Delta V_s=V_{\mathrm{net},s}-V_{\mathrm{net},s_0}\),
expected migration adjustment, exact discrete migration VaR and Expected
Shortfall (splitting VaR ties proportionally to state probabilities while
conserving \(\sum_s w_s^{\mathrm{ES}}=1\) across AD lanes), and trade
contributions that reconcile to portfolio ES. Fixed collateral terms can
break the positive homogeneity needed for an Euler allocation.

Regulatory market-risk and bilateral SIMM backtesting
(`ql-portfolio::market_risk_backtest`) combines exact Binomial-CDF Basel
traffic-light zones, Kupiec unconditional coverage \(LR_{\mathrm{uc}}\)
(\(\chi^2_1\)), Christoffersen Markov conditional coverage
\(LR_{\mathrm{cc}}=LR_{\mathrm{uc},2:n}+LR_{\mathrm{ind}}\) (\(\chi^2_2\)), and
Acerbi–Szekely Expected Shortfall tests
\(Z_1=1-\frac{1}{N_{\mathrm{exc}}}\sum_{I_t=1}L_t/\mathrm{ES}_t\) and
\(Z_2=1-\frac{1}{N(1-c)}\sum_{t=1}^N L_t I_t/\mathrm{ES}_t\).
The standalone Kupiec test uses all \(n\) observations.
[Christoffersen's conditional test](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf)
conditions on the first observation, so both likelihood ratios use the
remaining \(n-1\) outcomes. Small-sample
exception counts limit statistical power and do not independently diagnose
tail-shape misspecification beyond the tested confidence level.

## Additional model families

- In `ql-math::mvn_expm_aaa`, `mvn_rectangle_cdf` and `mvt_rectangle_cdf` use
  marginal formulas and bivariate quadrature for up to two constrained
  coordinates. Higher dimensions use Genz (1992)
  separation-of-variables randomized Halton QMC for $d \ge 3$, switching to the
  complementary upper-tail form $\Phi(-a)-\Phi(-b)$ whenever $a > 0$ to avoid
  $1-1$ cancellation and preserve tail derivatives.
- `AaaRationalApproximant::fit`
  runs greedy Loewner-SVD barycentric fitting bounded to `rem.len() >= m` and
  restricts full-node barycentric Lagrange fallback to small grids ($n \le 12$
  or when no rational candidate exists).
- The [matrix exponential](../crates/ql-math/src/mvn_expm_aaa/matrix_exp.rs)
  uses a `[13/13]` Padé approximant with scaling and squaring. Scaling uses
  the balanced matrix 1-norm. The largest entry alone can underestimate
  growth by the dimension of a dense matrix. `expm_frechet1` propagates
  a direction with `Dual<1>` and `expm_frechet2` propagates mixed directions
  with `Jet1<Dual<1>>` through the same kernel. The solve reuses its primal
  inverse for each derivative correction.
- The bivariate Student-$t$ CDF uses analytic partial derivatives.
  $\partial_h T_{2,\nu}$ is a Student-$t$
  density times a conditional $t_{\nu+1}$ CDF, and the Plackett identity
  $\partial_\rho T_{2,\nu}=(2\pi\sqrt{1-\rho^2})^{-1}(1+Q/\nu)^{-\nu/2}$
  with $Q=(h^2-2\rho hk+k^2)/(1-\rho^2)$ gives the correlation derivative
  without finite differences. For finite $0 < \nu < 10^{50}$ the primal
  kernel integrates this identity with tanh-sinh quadrature. Substituting
  $\rho=-\cos\theta$ cancels the endpoint singularity. The exact centered
  orthant uses the arcsine formula. Larger $\nu$ use the normal limit.
- Survival-damped Vanna–Volga single-barrier jets (`ql-fx::vv_barrier`):
  propagates an exact truncated 2D Taylor quotient-ring jet `BarrierJet<T>`
  modulo $\langle ds^2, ds\,dv^2, dv^3 \rangle$ over `<T: Real>` to obtain exact
  $(\partial_S, \partial_\sigma, \partial_{S\sigma}, \partial_{\sigma\sigma})$
  sensitivities across `f64`, `Dual`, `Dual2`, and `TapeVar` without
  finite-difference bump noise.
- The [JLT credit migration engine](../crates/ql-credit/src/structural_and_migration.rs)
  removes the common default intensity, then evaluates a power series at
  $\|Q\Delta t\|_\infty\le 1/4$ before repeated squaring. It tracks log survival,
  conditional live ratings and default probability per year. An active transition
  with zero current probability can make conditional derivatives overflow.
  In that case the engine propagates joint probabilities with a common scale.
- SLV particle calibration approximates
  \(L(t,S)=\sigma_{Dup}(t,S)/\sqrt{\mathbb E[V_t\mid S_t=S]}\).
  Kernel bandwidth, finite particles and martingale projection introduce
  approximation choices; derivatives may hold those choices fixed.
- Rough Bergomi uses a Volterra Gaussian driver and
  \(V_t=\xi_0(t)\exp(\eta\widetilde W_t^H-\eta^2t^{2H}/2)\). Alongside flat-$\xi_0$
  `ql-models::rough::rbergomi_hybrid_mc_price`, `ql-models::rbergomi_turbo` adds
  piecewise-constant forward variance curves $\xi_0(t)$, generic `<T: Real>`
  Hurst $H \in (0, 0.5)$, $O(N\log N)$ radix-2 FFT Volterra convolution, and
  2-fold cross-fitted McCrickerd–Pakkanen turbocharged control variates with
  smooth scale-aware ridge regularization. Hybrid head/tail discretization and
  conditional pricing reduce error/variance under their assumptions, not by a
  universal factor.
- Stretched-Brownian Bass local volatility and multi-marginal MOT
  (`ql-vol::bass_lv_and_multiperiod_mot`): `BassLocalVolSurface` constructs a
  continuous-time martingale $S_{T_k}=f_k(W_k)$ across $M \ge 2$ convex-ordered
  slices via variance-scale-switched Gauss–Hermite heat-kernel fixed-point
  iteration and SVD-lifted IFT without Dupire $\partial_{KK}C$ division, while
  `solve_multiperiod_mot_bounds` computes entropic Sinkhorn-Newton sub- and
  super-replication bounds with per-component gauge pinning, SVD KKT IFT AD, and
  product-grid `microlp` LP certification.
- Multi-rank Chebyshev Tensor-Train Cross (`ql-dml::chebyshev_tensor_train`):
  `ChebyshevTensorTrain` builds multi-rank Chebyshev-Lobatto TT cores via
  two-site DMRG-Cross, Maxvol pivoting, TT-SVD rounding, and mode-2 DCT-I,
  yielding analytical gradients, diagonal Gammas, and non-zero off-diagonal
  cross-Gammas generically over `<T: Real>`.
- Joint SPX–VIX dispersion-constrained MOT and Schrödinger bridge
  (`ql-vol::joint_spx_vix_mot`): enforces discrete SPX($T_1$) and SPX($T_2$)
  marginals, VIX($T_1$) marginals, conditional SPX martingality, and the exact
  CBOE log-contract dispersion constraint via Bregman orthogonalization,
  Dulmage–Mendelsohn tight Hall-cut pruning, exact algebraic gauge-nullspace
  pinning, reduced Schur-complement Newton, factored 1-/2-pass SVD IFT AD, and
  full-grid `microlp` LP sub-/super-replication certification.
- 8-lane SIMD AAD multi-asset basket Bermudan LSMC and structured autocallables
  (`ql-mc::simd_aad_basket_and_autocall`): streams `PhiloxAntithetic`, `Philox`,
  `SobolBridge`, and `BurleyOwenBridge` paths through prefix-checkpointed
  `ArenaTape<F64x8>` chunks with $O(N_{\mathrm{prefix}}+N_{\mathrm{chunk}})$
  memory across `FrozenPolicyDanskin` and `FullRegressionVjp` ($C^2$ Hermite
  exercise smoothing + Stage-2b training pullback) and structured payoffs
  (`StepDownAutocall`, `PhoenixMemory`, `Snowball`, `Lizard`, `BermudanCallable`).
- [Signature and deep hedging](../crates/ql-dml/src/deep_and_signature_hedging.rs)
  share path features and risk measures. A strategy linear in fixed signature
  features has convex path losses under convex trading costs. The monotone
  `Entropic` and `SmoothCvar` objectives preserve convexity under that
  composition. `QuadraticMse` includes a variance penalty. It is convex for
  affine path losses but can lose convexity under nonlinear costs.
  `try_solve_signature_hedging_ift` differentiates a local optimality system.
  `DeepHedgingMlpEngine` trains a nonconvex policy using checkpointed
  eight-lane reverse sweeps.
- Displaced-skew Stochastic-Volatility Cheyette (`ql-rates::sv_cheyette_swaption_cms`):
  combines Andersen–Piterbarg projection, branch-cut-free complex
  Riccati–Lewis European swaption pricing (with per-strike bucketed shifted
  contours and $C^2$ quintic smootherstep blending), `Jet1<T>` 1-/2-pass
  overdetermined smile IFT calibration, 2D $(x, V)$ HV-ADI PDE Bermudan / CMS /
  CMS-spread pricing, and 3-state Andersen-QE MC/LSMC cross-verification.
- Self-exciting Hawkes and exogenous macro dynamic contagion credit
  (`ql-credit::hawkes_dynamic_contagion`): solves complex affine Riccati ODEs
  (with exact equilibrium tail stepping for stiff fast mean reversion) for
  `Fixed`, `DiscreteTable`, `Exponential`, and `Gamma` severities, pricing CDO
  tranches and $k$-th-to-default swaps via multi-shock count-FFT or compact
  exponentially-damped COS with unified Compound-Poisson / Gamma-mixture
  control variates, Ogata thinning MC, constituent thinning, Contagion WWR-CVA,
  and primal-anchored 1-/2-pass IFT calibration.
- Filtered Historical Simulation CCP initial margin and EMIR APC
  (`ql-xva::fhs_ccp_margin`): pairs `Ewma`, `Garch11`, and `Unfiltered`
  volatility filters (`FactorLevel` and $\|\Delta\|_2$-normalized
  `PortfolioLevel`, with forecast-only `vol_floor`) with smooth Harrell–Davis
  VaR, coherent PAVA spectral Expected Shortfall, EMIR RTS 153/2013 Art. 28
  anti-procyclicality mechanisms (`MarginBuffer`, `StressedWeight`,
  `LookbackFloor`), exact `<T: Real>` Euler allocations, and rolling margin-path
  procyclicality diagnostics.
- Multi-meeting central-bank hike and short-rate spike RFR options
  (`ql-rates::rfr_spike_hike`): couples discrete `MeetingJump` / regime-switching
  `MarkovMeetingChain` policy moves with deterministic `ScheduledSpike` and
  stochastic `PoissonSpike` repo/turn spikes over a Gaussian short-rate core,
  evaluating OIS discounts, compounded forwards, SOFR futures, and caplet/floorlet
  strips via exact mixture integration and Fourier/atom extraction alongside
  scale-invariant multi-start sigma calibration with 1-/2-pass IFT AD.
- Multilevel Monte Carlo Greeks for discontinuous payoffs
  (`ql-mc::mlmc_greeks`): combines Giles–Szpruch antithetic Milstein coupling on
  correlated multi-asset GBM baskets and full-truncation Heston with
  first-macro-step likelihood-ratio scores (Willard-conditioned for Heston),
  Burgos–Giles vibrato splitting and Giles–Haji-Ali adaptive branching for
  digitals, and Giles Brownian-bridge survival with exact first-step product-rule
  LRM for continuous knock-out barriers on top of `ql-mc::mlmc::adaptive_mlmc_with_cost`.
- Signature-based stochastic volatility (`ql-models::signature_vol`): represents
  instantaneous volatility $\sigma_t = \langle \ell, \operatorname{Sig}^{\le N}(t, X)_{0,t} \rangle$
  over an OU primary process, derives the exact closed lower-triangular
  polynomial-signature generator $A$ and PSD quadratic form
  $\operatorname{VIX}_T^2(\omega) = \ell^\top Q(\omega; T, \Delta)\ell$ via
  `ql-math::expm_real` / scaling-and-squaring $\Phi_1(\Delta)$ (plus a compact
  pure-$X$ polynomial specialization up to quintic OU), prices SPX strips by
  log-sum-exp-stabilized Romano–Touzi conditional Black–Scholes, and jointly
  calibrates SPX + VIX quotes via Levenberg–Marquardt with 1-/2-pass IFT AD.
- Queue-reactive limit order book CTMC analytics
  (`ql-portfolio::queue_reactive_lob`): models Huang–Lehalle–Rosenbaum (2015)
  Model I and coupled 2D Bodor–Carlier (2024) queue-reactive dynamics via
  row/column-equilibrated banded LU with 2-pass linear-solve IFT AD, delivering
  exact mid-price move probabilities and hitting times, FIFO queue-position fill
  times, uniformized/binary-squared finite-horizon and 2D/3D competing-risk fill
  probabilities, HLR Proposition 1 product-form and 2D reflecting/regenerating
  stationary distributions, Poisson MLE calibration with large-queue tail
  pooling, and deterministic `PhiloxRng` Gillespie verification.
- Multivariate factor-subordinated Lévy and Hurd–Zhou 2D Fourier pricing
  (`ql-levy::multi_asset_fourier`): `MultiAssetFactorLevy` / `FactorLevyProcess2D`
  compose arbitrary `LevyModel<T>` factors with exact risk-neutral drift
  compensators and signed strip certification, pricing spreads via Nyquist-resolved
  2D Gauss–Legendre or $O(N^2\log N)$ 2D radix-2 / Bluestein Chirp-Z FFT with
  holomorphic complex Lanczos $\ln\Gamma(z)$, $K=0$ bivariate exchanges via 1D
  $S_2$-numeraire Esscher–Lewis quadrature, and 1D IFT implied correlation /
  spread volatility.
- Diamond-forest implied-variance expansions (`ql-vol::forest_and_zabr`) are
  asymptotic small-vol-of-vol / short-maturity series rather than globally
  convergent representations, and magic-strike swap fixed points approximate
  attainable variance/gamma/power swaps up to finite stencil order.
- Certified forward-centered COS pricing (`ql-models::contour_and_certified_cos::try_certified_cos_price_strip`)
  bounds truncation range and series length from characteristic-function moments,
  whereas `ql-models::cos` and `ql-models::ptd_heston_and_asian` use exact fourth
  cumulants $c_4$ (smoothly floored at the Black–Scholes limit) within
  Fang–Oosterlee cumulant truncation and `ql-levy::cos` retains a cumulant
  heuristic; Riesz B-spline `PROJ`/`BPROJ`/`APROJ`/`CTMC-PROJ` (`ql-levy::proj`)
  instead projects transition densities onto compactly supported dual spline
  frames. `CosHestonEngine::price` advances the COS put coefficients with a
  re-anchored phasor recurrence and, for first-order AD scalars, evaluates a
  pure-`f64` forward pass with a holomorphic reverse sweep; `Dual2`, tiny
  $\sigma_v$, large $\lvert\rho\rvert$ or small $\lvert z\rvert$ fall back to the
  generic kernel. The matrix-Riccati QRH engine likewise runs Redheffer doubling
  in `Complex<f64>` and lifts first-order lanes through a holomorphic adjoint.
  `bergomi_2f_implied_vol_strip_bg` computes the strike-independent
  Bergomi–Guyon smile moments once per expiry and reuses them across a strip.
- Generalized forward-market models decay RFR volatility inside accrual periods;
  randomized Hull–White (`ql-rates::cheyette_smile_and_rfr::RandomizedHullWhite`)
  generates swaption skews/smiles via finite Gauss–Hermite mean-reversion mixtures;
  CMS, swaption and inflation convexity corrections remain model-specific.
  Duration-adjusted CMS TSR replication (`ql-rates::dsf_cdi_and_cms_tsr`) imposes
  \(\mathbb E^A[P(T,T_p)/A(T)]=P(0,T_p)/A(0)\) under linear or exponential
  annuity mappings over Normal or Shifted-SABR smiles (handling the removable
  singularity at \(S=0\) on \(1+S>0\)), while Deliverable Swap Futures apply
  exact LGM1F daily-margining drift shift
  \(\int_0^{T_d}(H(T_d)-H(u))\alpha(u)^2\,du\). Arithmetic-average overnight swaps
  (`ql-rates::average_ois_and_bma::DatedAverageOis`) apply `rate_cutoff` lock-out
  and optional exact 1F HW/LGM1F payment-measure timing convexity on each unfixed
  sub-period \([t_j,t_{j+1}]\) paid at \(T_p\ge t_{j+1}\) (with LGM1F factor
  loading \(H\) and cumulative variance \(\zeta\)),
  \(\mathbb{E}_0^{\mathbb{Q}^{T_p}}[P(t_j,t_{j+1})^{-1}]=\frac{P(0,t_j)}{P(0,t_{j+1})}\exp\!\bigl(-(H(t_{j+1})-H(t_j))(H(T_p)-H(t_{j+1}))\zeta(t_j)\bigr)\),
  while `DatedFixedBmaSwap` partitions coupons into clipped Wednesday-fixed,
  Thursday-to-Thursday weekly SIFMA/BMA intervals (`bma_weekly_resets`) to compute
  calendar-day-weighted average rates and `implied_bma_ratio` against an optional
  taxable curve.
- Commodity APOs, spread options, and swaptions (`ql-commodities::apo_spread_and_swaption`):
  `DatedCommodityApo` separates seasoned realized average \(A_{\mathrm{acc}}\)
  (for gearing \(g\), spread \(s\), strike \(K\)) into effective strike
  \(K_{\mathrm{eff}}=(K-s)/g-A_{\mathrm{acc}}\) and matches Turnbull–Wakeman
  lognormal moments \((M_1,M_2)\) under `TermFuturesVol`, `TermFuturesVolMatrix`,
  or curve-consistent Schwartz-1F log-futures covariance
  \(\sigma^2 e^{-\kappa(T_i+T_j-2t_{\min})}t_{\min}\,\mathrm{decay\_ratio}(2\kappa t_{\min})\)
  (where \(t_{\min}=\min(t_i,t_j)\) and \(\mathrm{decay\_ratio}(x)=(1-e^{-x})/x\),
  extended smoothly to \(1\) at \(x=0\)); live discrete knock-out barriers require
  CRN Philox Monte Carlo. `DatedCommoditySpreadOption` evaluates single-future or
  Asian spreads \(\max(0,\eta[w_1 L_1-w_2 L_2-K])\) (option sign \(\eta\in\{\pm 1\}\),
  leg weights \(w_1,w_2\), leg averages \(L_1,L_2\)) via 1D conditional
  Gauss–Hermite (splitting at crossing roots for tight conditional volatility and
  lifting \(|\rho|=1\) roots by 1D IFT) alongside Kirk's approximation.
  `DatedCommoditySwaption` decomposes European swaptions with expiry \(T_e\),
  futures maturities \(T_m\), discounted notional weights \(W_m\), forwards
  \(F_m\), and fixed prices \(K_m\) under Schwartz-1F (\(\beta_m=e^{-\kappa(T_m-T_e)}\),
  \(v_x=\sigma^2 T_e\,\mathrm{decay\_ratio}(2\kappa T_e)\)) via Jamshidian's
  IFT-lifted critical state \(x^*\) solving
  \(\sum_m W_m F_m e^{\beta_m x^*-\frac{1}{2}\beta_m^2 v_x}=\sum_m W_m K_m\) into
  weighted Black futures options (cross-checked by `price_gauss_hermite`).
- Put–call-parity option surface stripping (`ql-vol::option_surface_stripper`):
  `OptionSurfaceStripper` recovers per-expiry \((D(T_i), F(T_i))\) from paired
  calls and puts via \(C(K_j)-P(K_j)=D(T_i)(F(T_i)-K_j)\) (known \(D\) with
  AD-differentiable near-ATM Gaussian weighting, known \(F\) OLS through origin,
  or joint OLS regression), enforces put–call parity and strict no-arbitrage
  price bounds, selects OTM options with single-sided ORE fallback, and inverts
  `ShiftedLognormal` or `Normal` implied volatilities by safeguarded
  Halley/Newton polishing plus 1D IFT into a 2D `StrippedVolSurface`
  (`LinearVariance` or `BilinearVol` time interpolation).
- Commodity APO volatility surfaces and regional/grade basis forward curves
  (`ql-commodities::apo_surface_and_basis_curve`): `CommodityApoSurface` derives
  two-moment Turnbull–Wakeman shifted-lognormal APO smiles along shifted
  moneyness \(m=(K+\delta)/(\bar F_m+\delta)\) from
  \(\operatorname{Var}(A_m)=\sum_{j,k}w_jw_k(F_j+\delta)(F_k+\delta)(e^{\rho_{jk}\sigma_j\sigma_k\min(t_j,t_k)}-1)\)
  with inter-contract correlation \(\rho(\tau_j,\tau_k)=e^{-\beta|\tau_j-\tau_k|}\),
  bridging directly from a matching `ShiftedLognormal` `StrippedVolSurface`.
  `CommodityBasisPriceCurve` combines base forwards with `PiecewiseConstant` or
  `PiecewiseLinear` basis spreads (`Additive`, `Subtractive`, `Multiplicative`),
  and `CommodityAverageBasisPriceCurve::bootstrap` solves basis pillars
  sequentially to reprice arithmetic- or discount-weighted average-basis swaps
  \(\sum_j w_{k,j}(F_{\mathrm{loc}}(t_{k,j})-F_{\mathrm{base}}(t_{k,j}))=\bar B_k\)
  (sign-flipped for `Subtractive`) with exact `<T: Real>` differentiation.
- MtM-reset XCCY swaps, FX KIKO/KOKI barriers, and FX vol time weighting
  (`ql-fx::mtm_reset_xccy_kiko_and_vol_weight`): `DatedMtmResetXccyBasisSwap`
  and `DatedMtmResetXccyFixFloatSwap` separate the constant-notional foreign leg,
  FX-linked domestic coupons, and period-start/end notional resets
  \(N_{d,i}=N_f X(t_{\mathrm{fix},i},t_{\mathrm{val},i})\) using historical
  fixings or multi-curve forward FX
  \(X_{\mathrm{spot}}P_{f,\mathrm{xccy}}(t_{\mathrm{spot}},d)/P_{d,\mathrm{disc}}(t_{\mathrm{spot}},d)\),
  while `MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve` solves foreign
  XCCY collateral pillars in primal `f64`/`Dual<1>` and lifts tangents/adjoints
  by 1D IFT. `DatedFxKikoBarrierOption` values continuous-monitoring
  `IndependentKiAndKo` (single-KO minus double-KO decomposition) and sequential
  `SequentialKiThenKo`/`SequentialKoThenKi` barriers via 16-point composite
  Gauss–Legendre strong-Markov first-hitting reflection-density quadrature
  under constant-carry Black–Scholes dynamics. `FxVolTimeWeighting` accumulates
  weekday weights, multi-center holiday fractions, and event variance jumps into
  effective variance time \(w(t)\) and interpolates FX Black volatility linearly
  in weighted total variance
  \(\sigma(t)^2 t=\sigma_1^2 t_1+\frac{w(t)-w(t_1)}{w(t_2)-w(t_1)}(\sigma_2^2 t_2-\sigma_1^2 t_1)\).
- Smile-adjusted rate digitals (`ql-rates::knockout_swap_and_rate_digital::RateDigitalCallSpreadEngine`):
  prices cash- and asset-or-nothing Ibor optionlet and European swaption digitals
  (`CashLumpSum`, `CashIrrAnnuity`, `PhysicalAnnuity`) across `Flat`,
  `LinearSkew`, `QuadraticSmile`, `ShiftedSabr`, and `NormalSabr` smiles by
  combining flat-vol valuation with analytical smile-slope replication
  \(\mp w_K\mathrm{Vega}_{\mathrm{van}}(K)\partial_K\sigma(K)\) (\(w_K=1\)
  cash-or-nothing, \(w_K=K\) asset-or-nothing; exact \(\partial_K\sigma\) via
  generic `StrikeJet<T>` including ATM SABR series) alongside explicit symmetric
  call-spread replication (`price_via_call_spread(eps)`). Under `CashIrrAnnuity`,
  the cash annuity factor \(A_{\mathrm{IRR}}(F)\) scales the forward-rate digital
  without an additional cash-annuity strike-derivative convexity term.
- Worst-of basket swaps, strike-resettable options, FVAs, and auto-delta hedging
  (`ql-exotics::worstof_resettable_fva_and_autohedge`): `DatedWorstOfBasketSwap`
  uses asset-major Cholesky Sobol QMC (Philox fallback beyond
  `MAX_SOBOL_DIMENSION`) with optional logistic/softplus/LSE-min smoothing for
  pathwise AD across memory coupons, autocalls, and `European`/`Bermudan`
  knock-in puts (smoothing trades bias for derivative variance).
  `DatedStrikeResettableOption` combines exact Gray–Whaley bivariate-normal
  valuation for a single future reset with 1D homogeneity-reduced not-a-knot
  cubic-spline backward quadrature for multi-date ratchets.
  `DatedForwardVolatilityAgreement` evaluates `ForwardStraddlePriceDiff`
  (`Forward` or `Spot` strike basis) and `ForwardVolDiff` with optional
  lognormal vol-of-vol convexity adjustment
  \(\sigma_{\mathrm{fwd}}\exp(-\frac{1}{8}\xi^2 t_1)\).
  `AnalyticAutoDeltaHedgedOptionEngine` computes exact discrete self-financing
  delta-hedged European P&L with proportional transaction costs \(\kappa\),
  gamma-theta-variance attribution
  \(\frac{1}{2}\Gamma_{k-1}S_{k-1}^2\bigl((\Delta S_k/S_{k-1})^2-\sigma_h^2\Delta t_k\bigr)\)
  compounded to maturity, and analytical \(\mathbb{Q}\)-expected P&L when
  \(\kappa=0\).
- Accumulators/decumulators and target redemption forwards
  (`ql-exotics::accumulator_and_tarf`): `DatedAccumulator` (with `guaranteed_fixings`,
  discrete knock-out, and `PeriodEnd` or `ImmediateAtKnockOut` settlement) prices
  via 1D Markov log-spot cubic-spline backward quadrature and CRN Monte Carlo
  (optional \(C^2\) barrier smoothing); `DatedTarf` (with per-period
  `DownsideKnockIn`/`Range` barriers and `ExactCap`/`FullFinalCoupon`/`KnockOutNoFinalPay`
  rules) tracks normalized accrued positive gain \(u=(A-A_0)/(T_{\mathrm{cap}}-A_0)\in[0,1]\)
  (current accrual \(A\), initial accrual \(A_0\), cap \(T_{\mathrm{cap}}\))
  via 2D \((S,A)\) bicubic-spline backward quadrature and CRN Monte Carlo (using a
  \(C^3\) smooth cap integral when target smoothing \(\varepsilon>0\)); grid density
  and smoothing width govern discretization bias vs pathwise derivative variance.
- Credit index swaps, FEP options, and constituent decomposition
  (`ql-credit::index_cds_and_decomposition`): `DatedIndexCds` weights surviving
  constituents (\(f_{\mathrm{surv}}=\sum_{i\notin\mathcal{D}} w_i\) outside the
  settled-default set \(\mathcal{D}\)) and calibrates a homogeneous hazard
  multiplier \(\beta>0\) (\(Q_i^{\mathrm{adj}}(0,t)=Q_i(0,t)^\beta\)) to market
  NPV or spread to \(<10^{-12}\) via 1D IFT across `Dual`/`Dual2`/`TapeVar`.
  `DatedIndexCdsOption` adds discounted Front-End Protection
  \(\mathrm{FEP}=P(0,T_e)\bigl[\mathrm{FEP}_{\mathrm{real}}+\sum_{i\notin\mathcal{D}} w_i(1-R_i)(1-Q_i(0,T_e))\bigr]\)
  (for expiry \(T_e\), realized unit FEP \(\mathrm{FEP}_{\mathrm{real}}\), and
  constituent recoveries \(R_i\)) to unit forward protection \(V_{\mathrm{prot}}^{\mathrm{fwd}}\)
  over forward risky annuity \(A_{\mathrm{fwd}}\) to form the FEP-adjusted forward
  spread \((V_{\mathrm{prot}}^{\mathrm{fwd}}+\mathrm{FEP})/A_{\mathrm{fwd}}\)
  under `BlackLognormal` or `BachelierNormal` (with IFT implied-vol inversion), and
  `decompose_credit_index_sensitivities` computes single-name `JTD` and pillar `CS01`
  by reverse-mode AAD (`ExactConstituentAd`) or weighted index projection with exact
  `total_index_cs01` conservation.
- SABR FX delta smiles (`ql-fx::sabr_fx_smile`) inherit Hagan small-time
  lognormal expansion limits, require branch selection on non-monotone
  premium-adjusted call deltas, and distinguish sticky-strike from sticky-delta
  spot sensitivities.
- Structured credit (`ql-credit::rpa_and_cls`) prices Risk Participation
  Agreements by Hull–White Jamshidian or Bachelier swaptionlet decomposition over
  monitoring intervals (including callable underlyings under both `HullWhite1F`
  and `BachelierNormal` via root-split conditional quadrature with 1D IFT) and
  prices Collateralized Bond Obligations by deterministic Philox 1-factor
  Gaussian-copula waterfall simulation; pairwise/dispersion variance swaps and
  outperformance options (`ql-exotics::pairwise_var_and_outperformance`) require
  no-arbitrage variance inputs, PSD 2- or 3-factor spot/FX correlations, and
  explicit treatment of deterministic zero-vol kinks.
- Monotone-convex forwards preserve pillar integrals; positivity depends on inputs
  and enforcement options. Meeting-date OIS curves encode scheduled jumps.
- eSSVI butterfly and calendar constraints, model-free VIX strip replication and
  model-based VIX prices (including 4-factor Markovian `PDV` joint SPX/VIX in
  `ql-models::pdv_four_factor`) are distinct checks and calculations.
- Parisian barriers reset an excursion clock; cumulative Parasian barriers
  retain occupation time. `ql-exotics::ctmc_parisian` implements the
  [Zhang–Li](https://arxiv.org/abs/2107.06605) piecewise-uniform CTMC excursion
  Laplace solver (\(O(mn)\) \(2\times 2\) Schur-complement tridiagonal reduction and
  Euler inversion) and [Liu–Yang–Zhang](https://arxiv.org/abs/2503.11053) American
  Parisian stopping, whereas `ql-exotics::parisian` retains a separate discrete
  excursion-clock lattice.
- Multi-venue Chinese convertible HJB-PIDE (`ccb::pide::regime_delisting_lending`)
  couples venue price-limit cages, a 20-day Parisian delisting clock, exact `i128`
  `Fen` conversion settlement, and post-2024 short-margin frictions via Howard
  policy iteration; linearized IFT Greeks assume a locally fixed optimal control.
- XVA depends on netting, collateral lag, default dependence, funding conventions
  and unpaid cashflows. `compute_bilateral_xva` is the bilateral funding entry
  point.
- Mean-CVaR smoothing changes the excess-loss hinge; Volterra cross-impact
  propagators and multi-asset Obizhaeva–Wang execution (`ql-portfolio::propagator_execution`)
  require symmetric positive-definite Fredholm/Nyström kernels to preclude
  round-trip price manipulation. Shrinkage and robust allocation address estimation
  error without eliminating model risk.
- Dated Brownian-bridge barriers and saddlepoint importance-sampling mixtures:
  `EquityPathScenario::{log_barrier_probabilities, double_log_barrier_probabilities, curved_log_barrier_probabilities, curved_double_log_barrier_probabilities, two_asset_log_barrier_probabilities}`
  (`ql-mc::dated_lognormal_path`) assume intra-cell log-spot drift is affine in
  each asset's integrated variance clock so pinned intra-cell bridges are
  invariant to physical drift and Girsanov translations (`DatedGaussianTilt`,
  `DatedGaussianMixture::estimate_stratified`); `double_log_barrier_probabilities`
  and `curved_double_log_barrier_probabilities` (piecewise-linear log-barriers
  interpolated linearly in integrated variance across internal knots) switch at
  the Jacobi self-dual threshold \(H^2/\Delta v = \pi\) between paired Kelvin
  reflections and the Dirichlet Fourier \(\sin\)-eigenfunction dual, while
  `two_asset_log_barrier_probabilities` maps constant-correlation intra-cell
  clearances to a planar wedge of angle \(\beta=\arccos(-\rho_{\mathrm{eff}})\)
  and switches on \(z=r_0 r_1 \le 1.5\) or \(z \beta^2 \le \pi\) between the
  Iyengar–Metzler Fourier–Bessel series (using Olver's uniform asymptotic Bessel
  expansion for narrow wedges \(\nu_1 = \pi/\beta \ge 28\), or \(\nu_1 \ge 18\)
  at \(z \ge 80\)) and the cancellation-free Carslaw–Sommerfeld reflection +
  diffraction dual. In `ql-portfolio::risk_measures`, single- and indefinite
  multi-factor quadratic saddlepoint tilts (`GaussianQuadraticTilt`,
  `MultiFactorQuadraticTilt`, pitched either to a fixed threshold or automatically
  to confidence \(\alpha\) via `try_lugannani_rice_quantile` /
  `try_quadratic_tilt_for_confidence` when \(1-\alpha < \lim_{x\to\mu_Q^+} P_{\mathrm{LR}}(x)\))
  compress concave eigen-modes (\(v_k < 1\)), so unmodeled full-repricing tails
  require an original-law (`None`) defensive mixture component
  (`GaussianQuadraticMixture`, `MultiFactorQuadraticMixture`, with optional
  lower-bounded simplex second-moment minimization via `try_optimize_component_masses`)
  to cap \(\log(dP/dQ_{\mathrm{mix}})\le \ln(S/m_{\mathrm{orig}})\);
  `lugannani_rice_tail_probability` approximates the quadratic proxy tail, while
  `try_estimate_{component,shared}_var_es` rely on positive loss density at the
  true \(\alpha\)-quantile and mixture coverage of active loss modes for
  asymptotic Sun–Hong ES standard errors and Glasserman inverted-band VaR CIs.

- Multi-currency cross-asset Heston stochastic volatility
  (`ql-models::cross_asset_model::heston_sv`): extends the domestic-numeraire
  LGM1F `CrossAssetModel` with `FxHestonComponent` and `EqHestonComponent`
  CIR variances (`CrossAssetHestonModel`), pairing Grzelak–Oosterlee
  \(\mathbb{E}[\sqrt{v(t)}]\) affine-Riccati projection and Fang–Oosterlee COS
  pricing (`Native`, `Composite`, `Quanto`) with Levenberg–Marquardt + `Dual`/`Dual2`
  IFT smile calibration (via `ForwardJet` nested derivative propagation),
  state-conditional implied Heston smiles (`CamImpliedFxHestonSmile`,
  `CamImpliedEqHestonSmile`), and Andersen-QE multi-currency path stepping with
  smooth pole-capped centered variance MGFs.
- 2D Bates/Kou SVJ ADI-PIDE (`ql-pde::svj_pide`): solves 2D log-spot/variance
  Heston + Merton/Kou compound-Poisson PIDEs via Hundsdorfer–Verwer / Modified
  Craig–Sneyd ADI with FFT jump-integral fixed-point splitting, Salmi–Toivanen
  American LCP complementarity enforcement, exact non-local jump-overshoot
  single/double barrier rebates, forward-start cliquet/Napoleon path-dependent
  backward induction, and an independent Andersen-QE + compound-Poisson MC
  verifier.
- 3F hybrid cross-currency callable PRDC & Bermudan swaptions
  (`ql-fx::xccy_prdc_3f`): couples domestic/foreign LGM1F short rates with
  flat-lognormal, displaced-diffusion, or quadratic local-vol FX skew under
  3D Hundsdorfer–Verwer ADI PDE and 3F LSMC verifiers for callable/FX-KO/TARN
  PRDCs and constant- or MtM-resetting cross-currency Bermudan swaptions.
- 2F correlated rate–credit SSRD callable/putable/make-whole bonds
  (`ql-fixed-income::stochastic_credit_callable_bond`): couples 1F LGM short
  rates and shifted CIR++ hazard intensity via correlation \(\rho_{r\lambda}\)
  on 2D HV-ADI PDE grids with exact `Date`-gated coupon/redemption/exercise
  entitlement, M-matrix \(\Delta t\) guards, independent zero-correlation
  Riccati analytical and 2F MC verifiers, and `Dual`/`Dual2` IFT OAS/OAD/OAC
  sensitivity extraction.
- 2F seasonal Schwartz–Smith gas storage & swing (`ql-commodities::schwartz_smith_storage_swing_2f`):
  combines seasonal futures curves with 2F short-term/equilibrium
  \((\chi_t, \xi_t)\) HV-ADI PDE inventory/volume dynamic programming (including
  ratchet injection/withdrawal limits, losses, fees, and take-or-pay penalties),
  two-pass out-of-sample LSMC + Rogers martingale dual upper bounds, and
  `Dual`/`Dual2` IFT futures/options calibration.
- Collateralized MPoR-CSA, correlated `CrLgm1f` WWR/RWR, pathwise SA-CCR `KVA`,
  cached pre-deal incremental $\Delta\mathrm{XVA}$, and KKT-IFT compression
  (`ql-xva::cg_xva_csa_wwr_predeal`): extends `CgXvaEngine` across generic
  `<T: Real>` and 8-lane `ArenaTape<F64x8>` SIMD AAD with lagged VM balances
  (asymmetric thresholds/MTAs, Danskin or $C^2$ smoothstep MTA gates, unpaid
  MPoR cashflow gaps, and `ColVA`), correlated `CrLgm1f` pathwise survival
  entering all seven XVA components (`CVA`, `DVA`, `FCA`, `FBA`, `ColVA`,
  `MVA`, `KVA`) with credit-vol and correlation adjoints, pathwise SA-CCR + CVA
  RWA `KVA`, exact-conservation single-pass Pykhtin–Rosen Euler trade
  allocation, `CgXvaBaseNettingCache` $O(N_{\mathrm{deal}})$ incremental
  $\Delta\mathrm{XVA}$ + SIMD AAD + par-quote/swaption-vega pullbacks, and
  DV01/FX-neutral `BoxEqualityQpSpec` KKT-IFT portfolio compression.
- Two-factor displaced-skew SV-Cheyette (`ql-rates::qg2f_sv_cms_bermudan`):
  two OIS factors with $0<\kappa_1<\kappa_2$, a symmetric $2\times 2$
  auxiliary state $Y_t$ and one CIR variance reconstruct bonds exactly as
  $P^d(t,T)=\frac{P^d(0,T)}{P^d(0,t)}\exp(-G^\top x_t-\tfrac12 G^\top Y_t G)$,
  with forward curves carried by deterministic multiplicative basis ratios.
  European swaptions and CMS spreads use Markovian projection and complex
  Riccati–Lewis pricing; Bermudan swaptions and callable CMS steepeners use 3D
  HV-ADI and 6-state smooth-QE Monte Carlo with two-pass LSMC lower and
  Andersen–Broadie upper bounds. Projection, grid and regression errors are
  separate from sampling error.
- Affine stochastic-volatility Jarrow–Yildirim inflation
  (`ql-inflation::sv_jy_inflation`): one CIR variance scales nominal, real and
  CPI drivers. A fourth-order commutator-free Riccati solver supplies ZC CPI,
  forward-start YoY and ZCIIS swaption characteristic functions for COS and
  Lewis pricing, with a removable-singularity series as $\xi_v\to 0^+$.
  Bermudan ZCIIS/YYIIS swaptions and callable floored linkers use HV-ADI with
  Rannacher damping and smooth-QE LSMC; OAS sensitivities come from a 1D IFT.
- Local-stochastic correlation (`ql-exotics::lsc_dispersion_and_autocall`):
  constituents follow their Dupire local volatilities, and correlation mixes a
  strictly SPD base matrix with a one-factor term,
  $\Sigma=(1-\lambda)R^{(0)}+\lambda\mathbf 1\mathbf 1^\top$ with
  $\lambda(t,I_t,\alpha_t)\in[0,\lambda_{\max}]\subset[0,1)$ driven by the index
  level and a Jacobi correlation factor $\alpha_t$, so increments need one
  Cholesky factor at $t=0$ and $O(d)$ work per step. The Langnau quantile and
  Guyon particle calibrators fit the correlation leverage to the index smile by
  Gyöngy Markovian projection; the particle method adds kernel-bandwidth and
  finite-particle error. Dispersion, realized-correlation, worst-of autocallable
  and barrier payoffs share 8-lane SIMD AAD.
- Top-down Markovian credit loss (`ql-credit::markov_loss_smile`): defaults
  $N_t$ and a diffusive spread factor $X_t$ with default-time jumps drive
  intensity $\lambda_n(t,x)=(N-n)a(t,n)\psi(x)$ and logistic downturn LGD. The
  forward equation uses an exponentially fitted conservative generator and an
  $L$-stable two-stage Lawson–Swayne DIRK solved by M-matrix Thomas sweeps,
  which keeps probabilities non-negative with unit mass; the backward equation
  is its exact discrete transpose, so forward and backward prices satisfy the
  same tower identity. Tranches, forward-starting tranches, tranche swaptions
  and CDX option smiles share this surface.
- Capital-integrated XVA (`ql-xva::dynamic_capital_kva`): pathwise CRE52
  SA-CCR runs on `CrossAssetModel` paths, and MAR50 SA-CVA/BA-CVA comes from a
  differential ridge surrogate trained on pathwise CVA values and state
  gradients, avoiding nested simulation. Together with the `RBC20.11` output
  floor and `LEV30` leverage ratio, these capital paths feed an
  Albanese–Crépey KVA recursion with an FCA reserve deduction. Surrogate degree,
  ridge weight and $C^2$ smoothing of capital kinks are model choices; the
  `FrozenSurrogate` adjoint holds the fitted surrogate fixed, whereas
  `FullRegressionVjp` differentiates through its normal equations.
- Three-currency FX triangle local correlation (`ql-fx::fx_triangle_local_corr`):
  two pairs against a common domestic numeraire carry Dupire local
  volatilities, and the cross-pair local correlation $\rho_{\mathrm{loc}}(t,z)$
  follows from a Gyöngy projection using the density
  $d\mathbb Q_2/d\mathbb Q_0=e^{y_t}$, coupled to a conservative 2D HV-ADI
  Fokker–Planck solve. Correlations are smoothly clamped below
  `FX_TRIANGLE_DEFAULT_RHO_MAX`. Dual-currency exotics use backward ADI or SIMD
  Monte Carlo with Brownian-bridge barrier survival; Margrabe, Stulz, quanto and
  corridor closed forms check the flat-smile limit.
- Systemic clearing and fire sales (`ql-portfolio::systemic_clearing_firesale`):
  Eisenberg–Noe / Rogers–Veraart clearing with bankruptcy costs is coupled to
  overlapping-portfolio price impact, leverage or cash-shortfall deleveraging
  and a CCP default-fund waterfall. Monotone Tarski iteration from above and
  below gives the greatest and least clearing equilibria, so a gap between them
  signals self-fulfilling multiplicity. Sensitivities differentiate the active
  regime with a fixed M-matrix Jacobian and are undefined at a regime switch.
- Hierarchical Brownian-bridge multilevel QMC (`ql-mc::mlqmc`): level $\ell$
  refines the coarse bridge with conditional midpoints placed on new Sobol
  coordinates, so the coarse path reuses the exact prefix of the fine path's
  coordinates. Correlated GBM and local-volatility baskets use antithetic
  Milstein coupling, Heston uses a $C^2$-blended QE step, and conditional
  pre-integration smooths basket, Asian, digital and barrier payoffs. Level
  variances come from at least eight scrambled replicates, and samples are
  doubled where variance per cost is largest. The allocation checks the
  effective randomizations across levels. In QuantLib's Burley construction
  two different integer seeds can yield the same first four scrambled
  coordinates. Treating copies as independent understates uncertainty.
  QMC rates depend on payoff smoothness and effective dimension.
- Coupled nonlinear and doubly reflected FBSDEs (`ql-dml::nonlinear_fbsde`):
  Bergman borrowing/lending, endogenous initial-margin XVA, Knightian
  ambiguity and Cole–Hopf quadratic drivers act on correlated GBM or OU
  states in up to 30 dimensions, with optional lower and upper obstacles.
  Deep backward dynamic programming and Bender–Denk projection give primal
  values. `try_evaluate_fbsde_primal_dual` evaluates out-of-sample estimates
  with a shifted diffusion and implicit funding discount. The signed gap
  includes sampling and time-discretization error and can be negative.
  It cannot certify policy error. Stepwise IFT differentiates through each
  converged slice. Eight-lane SIMD AAD holds the fitted policy fixed.
- NIG, Sato and time-changed Lévy (`ql-levy::time_changed_and_sato`):
  self-decomposable Sato processes scale a base Lévy law as $T^\gamma$, and
  Carr–Wu time changes integrate a CIR activity clock with leverage. COS
  truncation is certified from exponential moments, so pricing fails rather
  than extrapolates outside the moment strip or past the CIR explosion horizon
  $T^*(\eta)$. Joint surface calibration reports IFT sensitivities from the
  second-order optimality conditions; Sato `BPROJ`/`APROJ` and CIR `CTMC-BPROJ`
  price barriers, Bermudans, Asians and cliquets.

Independent identities and financial limits complement AD/FD comparisons. The
[benchmark methodology](07_BENCHMARK_METHODOLOGY_AND_STUDY.md) explains why a
combined sensitivity checksum is not proof of each constituent formula.
