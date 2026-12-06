# Numerical methods, differentiation and model assumptions

This guide describes mathematical patterns used in the workspace, with their
limits. The [reference guide](06_LITERATURE_AND_REFERENCES.md) provides literature;
individual APIs and tests define the implemented approximations and boundaries.

## Forward and reverse AD

For \(f:\mathbb R^N\to\mathbb R^M\), forward mode evaluates Jacobian-vector
products and reverse mode evaluates vector-Jacobian products. Full derivatives
usually need N forward seeds or M reverse seeds. Actual cost depends on active
operations, storage and sparsity; there is no universal constant speedup.
`Dual<N>` stores tangents, `Dual2<N>` stores a gradient and dense Hessian, and
`TapeVar` records reverse operations. Dense second-order storage is quadratic in
lane count and is distinct from a two-direction hyper-dual representation.

[The tape implementation](../crates/ql-ad/src/tape.rs) uses indexed arena data
and a thread-local active recording scope with guards. Marks/rewinds support
repeated path work, and `TapeScope::rollback_on_err` restores the active tape
length whenever a fallible `<T: Real>` kernel returns `Err`, preventing leaked
nodes across error paths. In `ql-xva::cg_xva_sensi`, `CgXvaEngine` isolates a
single-backward-sweep `ArenaTape` computation graph via `TapeScope::guard` to
differentiate bilateral CVA, DVA, FCA, FBA, and MVA proxies with respect to
multi-currency zero curves, FX spots, hazard pillars, and funding spreads; pathwise
adjoint accuracy still assumes fixed Monte Carlo draws and locally smooth payoffs.
It is not a promise that every engine uses a SIMD tape or shares a pre-recorded
prefix across threads. Seeds, draw order, tape lifetime and reduction order are
part of reproducible sensitivity calculations.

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

## Constrained allocation, spectral shrinkage and risk budgeting

For box-constrained Markowitz allocation, a locally unchanged active set permits
a reduced KKT solve. With bound indices B and free indices F:

\[
\begin{bmatrix}\gamma\Sigma_{FF}&1\\1^T&0\end{bmatrix}
\begin{bmatrix}w_F\\\nu\end{bmatrix}
=\begin{bmatrix}\mu_F-\gamma\Sigma_{FB}w_B\\1-1^Tw_B\end{bmatrix}.
\]

Bound sensitivities must be carried through \(w_B\). Multi-period constrained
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
Epanechnikov `ANS`). Given a symmetrized upstream cotangent \(\bar\Sigma\) and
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
determine numerical discretization error.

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
Duality holds for any integrable martingale in expectation, but truncation at
level \(N\le 4\), discrete exercise/quadrature grids, and finite regression samples
leave a positive primal-dual gap and statistical estimation error.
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
log-FX spots, Dodgson–Kainth inflation, Gaussian credit, equity, and Schwartz commodity
factors under the domestic numeraire \(N_0(t,z_0(t))\) admits an integration-by-parts
exact Gaussian transition over arbitrary time steps for linear and log-linear factors.
Two-pass out-of-sample American Monte Carlo (`CrossAssetAmcCubeEngine`) regresses
numeraire-deflated cashflows \(V/N_0\) onto standardized polynomial bases so martingale
orthogonality holds without discounting bias before scaling by \(N_0(t_m,z_0(t_m))\) into
horizon mark-to-market cubes; finite basis degree, ridge regularization, and finite
training paths leave controlled projection and statistical error.

Worst-of autocallables combine a smooth minimum with coupon, call and knock-in
gates. The current `price_worst_of_autocallable_aad` implementation uses chunked
`Dual<16>` lanes, including correlation derivatives through local Cholesky; its
name does not imply one reverse sweep. The separate DML Cholesky adjoint has a
different implementation and error policy.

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

Regulatory market-risk and bilateral SIMM backtesting
(`ql-portfolio::market_risk_backtest`) combines exact Binomial-CDF Basel
traffic-light zones, Kupiec unconditional coverage \(LR_{\mathrm{uc}}\)
(\(\chi^2_1\)), Christoffersen Markov conditional coverage
\(LR_{\mathrm{cc}}=LR_{\mathrm{uc}}+LR_{\mathrm{ind}}\) (\(\chi^2_2\)), and
Acerbi–Szekely Expected Shortfall tests
\(Z_1=1-\frac{1}{N_{\mathrm{exc}}}\sum_{I_t=1}L_t/\mathrm{ES}_t\) and
\(Z_2=1-\frac{1}{N(1-c)}\sum_{t=1}^N L_t I_t/\mathrm{ES}_t\). Small-sample
exception counts limit statistical power and do not independently diagnose
tail-shape misspecification beyond the tested confidence level.

## Additional model families

- SLV particle calibration approximates
  \(L(t,S)=\sigma_{Dup}(t,S)/\sqrt{\mathbb E[V_t\mid S_t=S]}\).
  Kernel bandwidth, finite particles and martingale projection introduce
  approximation choices; derivatives may hold those choices fixed.
- Rough Bergomi uses a Volterra Gaussian driver and
  \(V_t=\xi_0(t)\exp(\eta\widetilde W_t^H-\eta^2t^{2H}/2)\).
  Hybrid head/tail discretization and conditional pricing reduce error/variance
  under their assumptions, not by a universal factor.
- Diamond-forest implied-variance expansions (`ql-vol::forest_and_zabr`) are
  asymptotic small-vol-of-vol / short-maturity series rather than globally
  convergent representations, and magic-strike swap fixed points approximate
  attainable variance/gamma/power swaps up to finite stencil order.
- Certified forward-centered COS pricing (`ql-models::contour_and_certified_cos::try_certified_cos_price_strip`)
  bounds truncation range and series length from characteristic-function moments,
  whereas legacy `ql-models::cos` and `ql-levy::cos` use cumulant heuristics; Riesz
  B-spline `PROJ`/`BPROJ`/`APROJ`/`CTMC-PROJ` (`ql-levy::proj`) instead projects
  transition densities onto compactly supported dual spline frames.
- Generalized forward-market models decay RFR volatility inside accrual periods;
  randomized Hull–White (`ql-rates::cheyette_smile_and_rfr::RandomizedHullWhite`)
  generates swaption skews/smiles via finite Gauss–Hermite mean-reversion mixtures;
  CMS, swaption and inflation convexity corrections remain model-specific.
  Duration-adjusted CMS TSR replication (`ql-rates::dsf_cdi_and_cms_tsr`) imposes
  \(\mathbb E^A[P(T,T_p)/A(T)]=P(0,T_p)/A(0)\) under linear or exponential
  annuity mappings over Normal or Shifted-SABR smiles (handling the removable
  singularity at \(S=0\) on \(1+S>0\)), while Deliverable Swap Futures apply
  exact LGM1F daily-margining drift shift
  \(\int_0^{T_d}(H(T_d)-H(u))\alpha(u)^2\,du\).
- SABR FX delta smiles (`ql-fx::sabr_fx_smile`) inherit Hagan small-time
  lognormal expansion limits, require branch selection on non-monotone
  premium-adjusted call deltas, and distinguish sticky-strike from sticky-delta
  spot sensitivities.
- Structured credit (`ql-credit::rpa_and_cls`) prices Risk Participation
  Agreements by Hull–White Jamshidian or Bachelier swaptionlet decomposition over
  monitoring intervals and prices Collateralized Bond Obligations by deterministic
  Philox 1-factor Gaussian-copula waterfall simulation; pairwise/dispersion
  variance swaps and outperformance options (`ql-exotics::pairwise_var_and_outperformance`)
  require no-arbitrage variance inputs, PSD 2- or 3-factor spot/FX correlations,
  and explicit treatment of deterministic zero-vol kinks.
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

Independent identities and financial limits complement AD/FD comparisons. The
[benchmark methodology](07_BENCHMARK_METHODOLOGY_AND_STUDY.md) explains why a
combined sensitivity checksum is not proof of each constituent formula.
