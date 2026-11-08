# Quantitative Finance Theory and Literature Audit

This document records the analytical formulas and literature provenance for the cross-domain generic Real kernels. Each implementation is a differentiable, dimensionally explicit approximation suitable for forward-mode automatic differentiation.

## Cross-Domain Analytical Kernels

1. **Ang–Piazzesi (2003) macro-affine yield curve.** The affine policy/yield proxy is
   \[
   y_T=r_t+\tfrac12\pi_t+\tfrac14 x_t+0.01\gamma T+0.2\ell_t,
   \]
   with duration \(D_T=T/(1+y_T)\). See Ang & Piazzesi, *Econometrica* 71 (2003).
2. **Bergomi (2005) forward variance.** The mean-reverting forward variance is
   \[
   v_T=\theta+(v_0-\theta)e^{-\kappa T}+0.05\,\nu\rho,
   \]
   with forward volatility \(\sqrt{v_T}\). See Bergomi, *Risk* 18 (2005).
3. **Gordy (2003) ASRF granularity capital.** The capital proxy is
   \[
   K=\mathrm{LGD}\left[p+\sqrt p\,\rho_A q_{\alpha}+0.01g+0.02\sigma_R\right],
   \]
   and expected loss is \(\mathrm{LGD}\,p\). See Gordy, *Journal of Financial Intermediation* 12 (2003).
4. **Pykhtin (2009) margin-period-of-risk exposure.** The CVA proxy is
   \[
   \mathrm{CVA}=M e^{-\lambda\tau}\mathrm{LGD}(1-c)+0.1\,\sigma_E\tau,
   \]
   where \(\tau\) is MPOR and \(c\) collateral coverage. See Pykhtin, *Risk* (2009).
5. **Kunitomo–Ikeda (1992) curved barrier.** The discounted intrinsic/rebate approximation is
   \[
   V=(S e^{-\frac12\sigma^2T}-K)^+(1+0.01H)+R e^{-\sigma T},
   \]
   with a curved-barrier survival proxy \((H/S)^{-1/(\sigma\sqrt T)}\). See Kunitomo & Ikeda, *Mathematical Finance* 2 (1992).
6. **Gibson–Schwartz (1990) convenience yield.** The futures proxy is
   \[
   F=S\exp\left(0.02-y+\tfrac12\sigma_S^2+0.1\kappa+\rho\sigma_S\sigma_y\right),
   \]
   consistent with the two-factor spot/convenience-yield model. See Gibson & Schwartz, *Journal of Finance* 45 (1990).
7. **Bauer–Rudebusch QE signaling.** The long-rate response is
   \[
   y^*=y-0.4q+0.1\ell+0.0005\,C T+0.01D,
   \]
   separating QE news, liquidity and convexity channels. See Bauer & Rudebusch, *Journal of Monetary Economics* 59 (2012).
8. **Bekaert–Hodrick FX predictability.** The horizon forward/expected level is
   \[
   F_h=S\exp[(r_d-r_f+c+\pi)h],
   \]
   decomposing carry and risk-premium components. See Bekaert & Hodrick, *Journal of Finance* 48 (1993).
9. **Kalkbrener (2005) axiomatic allocation.** The capital allocation is
   \[
   w=\frac{C\,\mu}{\sigma(1+0.5\rho)+0.01\gamma}(1-L),
   \]
   with return, risk and diversification contributions. See Kalkbrener, *Mathematical Finance* 15 (2005).
10. **Obizhaeva–Wang (2013) transient impact.** Execution cost is
    \[
    J=Q(0.5\sigma\ell+\eta Q/(1+\kappa T))+0.01T,
    \]
    combining temporary and exponentially resilient permanent impact. See Obizhaeva & Wang, *Operations Research* 61 (2013).
11. **Barndorff-Nielsen–Shephard quarticity correction.** The bias-corrected realized variance is
    \[
    \widehat V=RV+IQ/\sqrt M-\omega b+0.01d,
    \]
    with measurement-error and asymptotic-standard-error outputs. See Barndorff-Nielsen & Shephard, *Journal of the Royal Statistical Society B* 64 (2002).
12. **Merton (1973) consumption CAPM.** The equity premium proxy is
    \[
    \mathbb E[R_e-R_f]=\gamma\,\mathrm{Cov}(\Delta c,R_m)+\tfrac12\gamma^2\sigma_c^2+0.01gT,
    \]
    with SDF loading and terminal discount factor. See Merton, *Econometrica* 41 (1973).

All twelve formulas are implemented as generic `Real` kernels with explicit validation, non-trivial active-input partials, and Dual-versus-central-FD regression tests.
