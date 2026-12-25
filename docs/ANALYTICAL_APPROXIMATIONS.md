# Cross-domain analytical approximation notes

These formulas describe the implemented cross-domain generic `Real` proxies, not a derivation or reproduction of the named literature models. Coefficients and extra terms belong to these approximations.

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
   inspired by spot/convenience-yield modeling, not the complete two-factor solution. See Gibson & Schwartz, *Journal of Finance* 45 (1990).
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
    \mathbb E[R_e-R_f]=\gamma\,\mathrm{Cov}(\Delta c,R_m)+\tfrac12\gamma\sigma_c^2+0.01gT+0.001r_f,
    \]
    with implemented SDF loading \(-\gamma g+r_fT\), terminal discount factor \(\exp(-r_fT-\gamma gT)\), and Sharpe proxy equal to the premium divided by \(\sigma_c+10^{-6}\). These are code-level approximations, not an assertion that Merton derived this formula.

The separate `validate()` methods are opt-in: the evaluation functions do not call them. Some validators check only finite values; others add a horizon or other limited domain guard. They are not complete economic-domain checks. The registered cross-domain workload checks combined outputs and AD/central-FD consistency; it does not independently prove all twelve formulas or each report field. See the [methodology](../knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md).

## Additional Numerical and Regulatory Kernels

The workspace also exposes checked numerical and regulatory kernels grouped by
domain:

- **Rates & Inflation:** Multi-curve stochastic-volatility RFR Forward Market
  Model (`fmm_rfr_sv`), 2F Andersen–Piterbarg swap-rate/CMS-spread Markovian
  projection and complex Riccati–Lewis pricing (`qg2f_sv_cms_bermudan`), 2D G2++
  FFT/Bluestein Bermudan convolution and Cheyette–CIR COS smiles
  (`g2_cheyette_fft_and_hybrid`), `LgmSwaptionVegaParConverter`, dated 3-factor
  Jarrow–Yildirim inflation (`dated_jy3f`), inflation spline/LPI calibration,
  4th-order commutator-free (`CF4-AMS`) complex Riccati ZC-CPI, forward-start
  YoY, and ZCIIS swaption COS and Lewis transforms with $\xi_v \to 0^+$ series
  (`sv_jy_inflation`), 2F correlated rate–credit `LGM1F + Shifted CIR++` SSRD
  callable/putable/make-whole bonds with IFT OAS
  (`stochastic_credit_callable_bond`), and Davidson–Levin multi-path stochastic
  Hull–White Agency MBS and CMO waterfall OAS/KRD (`mbs_cmo_stochastic`).
- **Cross-Asset, FX & Volatility:** Multi-currency cross-asset Heston stochastic
  volatility (`FxHestonComponent`, `EqHestonComponent`, Grzelak–Oosterlee
  affine-Riccati + COS + IFT smile calibration, and Andersen-QE MC),
  `CosHestonEngine::price` re-anchored phasor and holomorphic first-order
  adjoint, Ikonen–Toivanen 2D American Heston LCP and generic `<T: Real>` 3D
  Heston–Hull–White HV ADI (`hhw_fd`, `Fd3dHestonHullWhiteEngine`), 2D Bates/Kou
  SVJ ADI-PIDE with Salmi–Toivanen LCP, jump-overshoot barriers, and
  forward-start cliquet/Napoleon (`svj_pide`), Gatheral–Jusselin–Rosenbaum
  lifted QRH matrix-Riccati SPX/VIX pricing with Redheffer doubling (`SDA`)
  holomorphic first-order adjoint (`qrh_matrix_riccati`), exact CIR non-central
  $\chi^2$ Heston/Bates VIX futures and options
  (`try_price_heston_bates_vix_exact_chi2`), strike-hoisted
  `bergomi_2f_implied_vol_strip_bg`, global eSSVI/MOT, 2D ADI Fokker–Planck FX
  Heston-SLV calibration with 3D `(x, v, A)` FX TARF ADI/PDE and QE-MC
  companions (`fx_slv_tarf_adi`), 3F hybrid Dom/For LGM1F + skew FX
  callable/FX-KO/TARN PRDC and Constant/MtM XCCY Bermudan swaptions
  (`xccy_prdc_3f`), and 3-currency FX triangle Radon–Nikodym
  ($d\mathbb{Q}_2/d\mathbb{Q}_0 = e^{y_t}$) Gyöngy local-correlation projection
  (`FX_TRIANGLE_DEFAULT_RHO_MAX` smooth clamp) with 2D Fokker–Planck PDE
  (`fx_triangle_local_corr`).
- **Credit, Exotics & Commodities:** 2D top-down `BSLP` Scharfetter–Gummel +
  Krekel logistic downturn-LGD Lawson–Swayne DIRK credit loss surfaces
  (`markov_loss_smile`), post-Big-Bang fixed-coupon CDS swaptions
  (`try_price_dated_fixed_coupon_cds_option`), $O(d)$ convex-factor Jacobi
  correlation and Langnau quantile / Guyon particle Gyöngy Markovian projections
  for dispersion and worst-of autocallables (`lsc_dispersion_and_autocall`), 2F
  seasonal Schwartz–Smith gas storage and swing HV-ADI PDE + LSMC/Rogers dual
  (`schwartz_smith_storage_swing_2f`), Fang–Oosterlee COS Lévy–OU/jump pricing,
  and continuous-action / Brown–Smith–Sun stochastic primal-dual BESS storage
  SDP.
- **Monte Carlo, Lévy & DML:** Multivariate MVN/MVT QMC, analytical
  `bivariate_student_t_cdf` Plackett/conditional-$t_{\nu+1}$ jet (with Plackett
  integral for $\nu < 0.5$), and Padé matrix-exponential jets; moment-certified
  NIG / Sato / Carr–Wu CIR-TCLP COS, degree-4 Taylor-ring cumulants, and
  `sinh`-mesh `CTMC-BPROJ` (`time_changed_and_sato`); adaptive MLMC and
  hierarchical Brownian-bridge MLQMC with conditional Gaussian pre-integration,
  intra-step Brownian-bridge survival, and $C^2$-blended QE Heston coupling
  (`mlqmc`); compiled SoA/AMC-CG scripting (`CondExp` and `Exercise` LSMC on
  `F64x8`); Chebyshev TT-cross surrogates, Engle DCC-GARCH(1,1) covariance
  forecasting, and `DBDP` / Bender–Denk polynomial, random-feature, and
  Chebyshev-TT continuation surrogates with Fenchel–Legendre primal-dual FBSDE
  bounds (`nonlinear_fbsde`).
- **XVA, Systemic & Regulatory Capital:** 8-lane SIMD `CgXvaEngine` IR/FX vega
  AAD, multi-bucket par-swaption vega conversion,
  `FxOption`/`MtmResetXccy`/`Zciis`/`Cds` netting-set exposure, pathwise
  conditional regression-DIM, MPoR-CSA `ColVA`, correlated `CrLgm1f`
  stochastic-credit WWR/RWR, pathwise SA-CCR `KVA`, single-pass Pykhtin–Rosen
  Euler trade allocation, cached $O(N_{\mathrm{deal}})$ pre-deal incremental
  $\Delta\mathrm{XVA}$ + 8-lane SIMD AAD, and KKT-IFT portfolio compression
  (`cg_xva_csa_wwr_predeal`); dynamic pathwise capital KVA with
  Hermite/Chebyshev differential ridge CVA surrogate
  (`try_fit_differential_cva_surrogate`), $C^2$ / homogeneous-$C^2$ capital kink
  smoothing, and Albanese–Crépey fungible-reserve recursion
  (`dynamic_capital_kva`); Eisenberg–Noe / Rogers–Veraart Tarski greatest/least
  clearing equilibria with exponential/clipped-linear fire-sale impact and CCP
  waterfall (`systemic_clearing_firesale`); CSDC/C-ROSS solvency, WDRO/EVaR,
  Basel Endgame Pillar-1 ratios/BnB, OPE25 operational-risk SMA, LCR/NSFR
  liquidity ratios, scenario-weighted IFRS 9 ECL, Basel RBC30/LEV40
  capital-buffer conservation bands, RMA60 physical/transition climate stress
  proxies, SCO60 cryptoasset exposure treatment, SCO40 G-SIB scoring, LEX
  large-exposure limits, checked SRP31 IRRBB, CRE20 standardised credit-risk
  weights, CRE22 credit-risk mitigation, and voluntary climate-disclosure
  financed-emissions indicators.

Legacy compatibility kernels (`QrhLiftedRiccati` flat-average-variance SPX
wrapper, `MbsPathOasSpec` single-ramp CMO wrapper, and
`try_calibrate_fx_lsv_fokker_planck` closed-form bivariate Gaussian leverage
wrapper) remain alongside the exact solvers for backward compatibility and are
explicitly distinguished in [the API failure contracts](API_FAILURE_CONTRACTS.md).
Public APIs retain checked inputs and deterministic `f64` primal anchors;
regulatory modules are checked domain engines rather than claims of
jurisdiction-specific supervisory completeness.
