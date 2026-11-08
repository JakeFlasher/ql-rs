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
repeated path work. It is not a promise that every engine uses a SIMD tape or
shares a pre-recorded prefix across threads. Seeds, draw order, tape lifetime
and reduction order are part of reproducible sensitivity calculations.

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

## Constrained allocation and risk budgeting

For box-constrained Markowitz allocation, a locally unchanged active set permits
a reduced KKT solve. With bound indices B and free indices F:

\[
\begin{bmatrix}\gamma\Sigma_{FF}&1\\1^T&0\end{bmatrix}
\begin{bmatrix}w_F\\\nu\end{bmatrix}
=\begin{bmatrix}\mu_F-\gamma\Sigma_{FB}w_B\\1-1^Tw_B\end{bmatrix}.
\]

Bound sensitivities must be carried through \(w_B\). At active-set transitions,
classical derivatives may not exist. Risk budgeting instead uses
\(\Sigma y-b/y=0\), with Jacobian \(\Sigma+\operatorname{diag}(b_i/y_i^2)\),
and normalizes \(w=y/(1^Ty)\). Positive budgets and suitable covariance conditions
are needed for the usual convexity argument.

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
remain financial conventions, not storage details.

Longstaff–Schwartz learns a continuation policy and evaluates it on separate
paths. Pathwise differentiation with a frozen policy is not automatically an
unbiased derivative of the optimal-stopping value. Primal/dual bounds require
appropriate martingales; finite-sample estimates have statistical error.
Philox, Sobol, Brownian bridges and antithetics address different aspects of
simulation. Randomized-QMC error estimates require the stated randomization.

## Discontinuities, scripts and autocallables

Flat payoff bytecode avoids repeated AST traversal and makes inputs explicit.
A smooth indicator, such as a call-spread approximation of width 2 epsilon,
changes a discontinuous payoff into a differentiable approximation. Compare
widths, grids and independent estimators rather than treating a smooth Greek as
an exact discontinuous-payoff Greek. Likelihood-ratio methods offer a different
bias/variance trade-off when their transition-density assumptions hold.

Worst-of autocallables combine a smooth minimum with coupon, call and knock-in
gates. The current `price_worst_of_autocallable_aad` implementation uses chunked
`Dual<16>` lanes, including correlation derivatives through local Cholesky; its
name does not imply one reverse sweep. The separate DML Cholesky adjoint has a
different implementation and error policy.

## Additional model families

- SLV particle calibration approximates
  \(L(t,S)=\sigma_{Dup}(t,S)/\sqrt{\mathbb E[V_t\mid S_t=S]}\).
  Kernel bandwidth, finite particles and martingale projection introduce
  approximation choices; derivatives may hold those choices fixed.
- Rough Bergomi uses a Volterra Gaussian driver and
  \(V_t=\xi_0(t)\exp(\eta\widetilde W_t^H-\eta^2t^{2H}/2)\).
  Hybrid head/tail discretization and conditional pricing reduce error/variance
  under their assumptions, not by a universal factor.
- Generalized forward-market models decay RFR volatility inside accrual periods;
  CMS, swaption and inflation convexity corrections remain model-specific.
- Monotone-convex forwards preserve pillar integrals; positivity depends on inputs
  and enforcement options. Meeting-date OIS curves encode scheduled jumps.
- eSSVI butterfly and calendar constraints, model-free VIX strip replication and
  model-based VIX prices are distinct checks and calculations.
- Parisian barriers reset an excursion clock; cumulative Parasian barriers
  retain occupation time. The [Zhang–Li Markov framework](https://arxiv.org/abs/2107.06605)
  is related literature, not a claim that every lattice here is that algorithm.
- XVA depends on netting, collateral lag, default dependence, funding conventions
  and unpaid cashflows. `compute_bilateral_xva` is the bilateral funding entry
  point. FRTB/SIMM analytics are not a guarantee of regulatory compliance.
- Mean-CVaR smoothing changes the excess-loss hinge; transient-impact execution
  depends on resilience and liquidity assumptions. Shrinkage and robust
  allocation address estimation error without eliminating model risk.

Independent identities and financial limits complement AD/FD comparisons. The
[benchmark methodology](07_BENCHMARK_METHODOLOGY_AND_STUDY.md) explains why a
combined sensitivity checksum is not proof of each constituent formula.
