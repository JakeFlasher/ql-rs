# Literature and References

These references connect mathematical topics to workspace modules. “Informs” means related or inspirational literature, not a claim that the full paper algorithm is implemented or independently validated.

## AAD, IFT, DML, and contract languages

1. **Giles Glasserman 2005 Smoking Adjoints Fast MC Greeks** — AAD for Monte Carlo: reverse propagation makes a path payoff gradient independent of the number of risk inputs. Implemented by ql-ad::ArenaTape and the ql-mc pathwise tape.

2. **Capriotti Giles 2010 Fast Correlation Greeks AAD** — Adjoint Cholesky factorization and correlation derivatives. Implemented in ql-dml::cholesky_aad.

3. **Henrard 2011 AAD Calibration Implicit Function Theorem** — IFT calibration relation dtheta/dq = -Jtheta^-1 Jq. Used by ql-curves, ql-credit, ql-inflation, ql-fx, ql-rates, and ql-commodities.

4. **Huge Savine 2020 Differential Machine Learning** — Differential regression augments value observations with pathwise Greeks. Implemented by ql-dml::regression.

5. **Huge Savine 2025 Axes That Matter Differential PCA** — Differential PCA extracts payoff-relevant gradient axes rather than state covariance axes. Implemented by ql-dml::pca.

6. **Moses Churavy 2020 Enzyme LLVM Autodiff** — LLVM-level reverse differentiation motivates scalar-generic kernels and explicit tape boundaries in ql-ad.

7. **Liang et al 2025 ad trait Rust Autodiff** — Trait-based Rust AD design informs ql-ad::Real, Dual, Dual2, TapeVar, and SimdReal.

8. **Margossian 2019 Review of Automatic Differentiation** — Forward/reverse mode complexity and checkpointing provide the AD design criteria used throughout ql-rs.

9. **Bianchetti 2009 Two Curves One Price MultiCurve** — OIS discounting and tenor forwarding separation informs ql-curves and ql-instruments.

10. **PeytonJones Eber Seward 2000 Composing Contracts** — Algebraic contract combinators motivate ql-scripting AST construction and event semantics.

11. **Bahr Berthold Elsman 2015 Symbolic Financial Contracts** — Symbolic causality and contract rewriting motivate ql-scripting declarative products.

12. [Glasserman & Karmarkar, *Differential ML with a Difference* (2025; revised 2026)](https://arxiv.org/abs/2512.05301) — Derivative-label bias for discontinuous payoffs, leave-one-out Likelihood-Ratio (`LOO-LRM`) and Chen–Glasserman (2007) first-step barrier estimators, and second-order differential regression implemented in `ql-dml::discontinuous_dml` (`generate_terminal_lrm_dataset`, `generate_first_step_barrier_lrm_dataset`, `generate_euler_discontinuous_dataset`, `SecondOrderTwinNet`, `GammaDiffPolynomialRegressor`).

13. **Darbyshire 2023 Pricing and Trading Interest Rate Derivatives** — Hybrid cubic log-discount B-spline + central-bank meeting step + turn-window multi-curve construction and chained second-order adjoint Implicit Function Theorem Cross-Gamma inform `ql-curves::composite_spline_solver` (`CompositeDiscountCurve`, `ChainedMultiCurveSystem`, `solve_chained_multicurve_system`).

## PDE, Monte Carlo, COS, and RQMC

1. [Haentjens & in ’t Hout, *ADI finite difference schemes for the Heston–Hull–White PDE* (2011 preprint; 2012 publication)](https://arxiv.org/abs/1111.4087) and [Haentjens & in ’t Hout (2013)](https://arxiv.org/abs/1309.0110) — The `ql-pde::hhw_fd` backward solver uses the three-direction Hundsdorfer–Verwer scheme on a log-spot, variance and centered-rate mesh, defaulting to Ikonen–Toivanen operator-splitting LCP (`HhwAmericanMethod::IkonenToivanen`) for American exercise alongside explicit payoff projection (`HhwAmericanMethod::Projection`), plus European Heston control-variate prices and Greeks (`HhwControlledGreeks`).

2. **Duering et al 2015 High Order ADI Stochastic Vol** — High-order compact mixed-derivative discretization informs ql-pde non-uniform stencils and cross terms.

3. **Oancea et al 2019 Functional Accelerating American MC** — Parallel regression and functional-array AMC patterns inform ql-mc::AmcEngine.

4. [Le Floc’h, *More Robust Pricing of European Options Based on Fourier Cosine Series Expansions* (2020)](https://arxiv.org/abs/2005.13248) — Local-PDF identity for COS expansions. Separately, [Junike & Pankrashkin, *Precise option pricing by the COS method—How to choose the truncation range* (2021/2022)](https://arxiv.org/abs/2109.01030) derives a moment-based truncation and series-length bound implemented in `ql-models::contour_and_certified_cos::try_certified_cos_price_strip`, whereas legacy `ql-models::cos` and `ql-levy::cos` retain cumulant heuristics that must not be attributed to that guarantee.

5. **Heston Simulation Methods Comparison 2025** — QE versus Euler simulation in Feller-violating regimes informs ql-mc::HestonQeSimulator.

6. **Lakhany Zhang 2021 ISDA SIMM Least Squares MC** — Least-squares SIMM aggregation informs ql-xva::simm and ql-dml risk aggregation.

7. **Abi Jaber 2019 Lifting the Heston Model** — Exponential-factor Markovian lift of the fractional kernel informs ql-models::rough.

8. **Burley 2020 Practical Hash Based Owen Scrambling** — Laine–Karras hash-based nested Owen scrambling informs ql-mc::BurleyOwenSobol.

9. [Giles, *Multilevel Monte Carlo methods*, §§2–3](https://people.maths.ox.ac.uk/gilesm/files/acta15.pdf) and the [reference allocation loop](https://github.com/louisaslett/mlmc/blob/815804cc76e4233536fa29808616f44a82e3547d/R/mlmc.R#L202-L238) motivate `ql_mc::adaptive_mlmc_with_diagnostics`. Both adaptive estimators assume first-order weak convergence. `adaptive_mlmc_with_cost` uses mean observed work per correction. Rare events missed by a pilot can make the estimated standard error zero. The `digital_mlmc` example integrates out the same final Brownian increment in both payoffs as in [Giles, §3.5](https://people.maths.ox.ac.uk/gilesm/files/mcqmc06.pdf#page=13). `nested_mlmc` uses shared fine and coarse pilots in a variant of [Giles & Haji-Ali, Algorithm 1](https://arxiv.org/pdf/1802.05016#page=9).

10. [Rhee & Glynn, §2](https://web.stanford.edu/~glynn/papers/2015/RheeG15.pdf) motivate single-term randomization. `ql_mc::randomized_mlmc` puts the remaining geometric probability on the final level. Its expectation is the finite-grid price.

11. [Wesołowski et al., Theorem 3.1](https://arxiv.org/pdf/2304.07034#page=8) and [stratallo](https://github.com/cran/stratallo/blob/431bdb399c7208dcf65c8af7495d0025eaf3c7f2/R/alg_rna-sga-coma.R#L141-L170) give the continuous allocation used by `pilot_mlmc_with_cost` after expressing level sizes in work units. Integer rounding is heuristic. The independent pilot fixes all production counts. `pilot_mlmc_with_work_limit` reserves each correction’s declared worst-case cost.

12. [Hoeffding, Theorems 2–3 and §5](https://userpages.cs.umbc.edu/lomonaco/f08/643/hwk643/Hoeffding.pdf#page=4) motivates `MlmcPilotReport::sampling_radius`. Averaging over disjoint pairings bounds the aggregate variance even when the observed correction variance is zero.

13. [Glasserman et al., Eq. 4](https://informs-sim.org/wsc98papers/091.PDF#page=2) give the Gaussian translation in `DatedGaussianTilt::estimate_importance`, whose shifted second moment is studied in [Jourdain & Lelong](https://arxiv.org/pdf/0811.1496#page=2). The defensive pair specializes [Thin et al., Eqs. 1–3](https://arxiv.org/pdf/2103.10943#page=3) and their [orbit weights](https://github.com/Achillethin/NEO_non_equilibrium_sampling/blob/a0701f26b0c47734170d95794b64b1139d8dc5d1/models/evidence.py#L287-L297) to the reflection Z ↦ h − Z. Its variance reduction per independent draw can cost two payoff evaluations. `DatedGaussianMixture` extends this to multi-component proposals following [He & Owen](https://arxiv.org/pdf/1411.3954#page=8) and [Elvira et al.](https://arxiv.org/pdf/1505.05391#page=2) on mixture design and deterministic mixture weights, comparable to [PyPMC's mixture density](https://github.com/pypmc/pypmc/blob/9e0ab49f0efacafd676f0f25301cddfc66f96aac/pypmc/sampler/importance_sampling.py#L331-L365); unlike drawing one independent sample per proposal in [Sbert & Elvira, Eq. 3.12](https://arxiv.org/pdf/1903.11908#page=8), averaging all components on shared normals induces cross-component dependence. Following [Elvira et al., *Generalized Multiple Importance Sampling*](https://arxiv.org/pdf/1511.03095), `DatedGaussianMixture::estimate_stratified` instead uses independent per-stratum streams and matches balance-heuristic weights to deterministic stratum counts, removing multinomial label-allocation variance while permitting unequal tail budgets.

14. [Glasserman, Heidelberger & Shahabuddin, Eqs. 1.19–1.22](https://business.columbia.edu/sites/default/files-efs/pubfiles/1394/Glasserman_importance_sampling_and_strat.pdf#page=13) motivate `try_quadratic_tilt`. Matching the tilted mean loss to the threshold minimizes an upper bound on the second moment. For full repricing (`GaussianQuadraticTilt::try_repricing_draw`, `straddle_tail`), [Glasserman, Heidelberger & Shahabuddin's event-containment argument](https://staff.fnwi.uva.nl/a.khedher/winterschool/3glasserman.pdf#page=21) bounds the weight on true losses only when the repriced tail is contained in the proxy tail; `try_repricing_draw` returns the unconditional likelihood ratio to weight the full repriced indicator (compare [full-loss indicator under proxy sampling](https://github.com/KevinCazzolato/Monte-Carlo-Estimation-of-Value-at-Risk-Why-Variance-Reduction-Often-Fails/blob/89c1aaa1d354177b9671f40c2043c73559b70bee/Delta_method_classes.py#L129-L163)). Unlike [fixed-expiry spot-increment straddle delta-gamma](https://github.com/vivek-v-rao/Delta-Gamma/blob/80b70153ca6520d5cca121d767ec05e1342eebf6/xdelta_gamma.py#L145-L182), `straddle_tail` expands the repriced straddle in the Gaussian log shock, so delta also enters the quadratic coefficient. Following [Hesterberg](https://doi.org/10.1080/00401706.1995.10484303) and [Owen & Zhou](https://statweb.stanford.edu/~owen/reports/safeis.pdf), `GaussianQuadraticMixture` (`collar_tail`) mixes quadratic tilts with an original-law defensive component—optionally paired with a secondary wing tilt—to restore a global likelihood-ratio bound and reduce variance on repriced losses missed by a single local proxy. `MultiFactorQuadraticLossSpec`, `MultiFactorQuadraticTilt`, and `MultiFactorQuadraticMixture` (`dispersion_tail`) extend the same Glasserman–Heidelberger–Shahabuddin (2000, *Management Science* 46(10):1349–1364) saddlepoint tilting and defensive mixtures to symmetric indefinite multi-factor delta-gamma losses via orthogonal diagonalization. For analytical tail probabilities and automatic threshold pitching, `lugannani_rice_tail_probability` implements the cancellation-free saddlepoint approximation of Lugannani, R. & Rice, S. (1980), "Saddle point approximation for the distribution of the sum of independent random variables," *Advances in Applied Probability* 12(2):475–490, and `try_lugannani_rice_quantile` / `try_quadratic_tilt_for_confidence` invert it to target confidence $\alpha$ without manual proxy threshold tuning; `try_optimize_component_masses` minimizes the convex random-component MIS second moment over the lower-bounded simplex following [He & Owen](https://arxiv.org/pdf/1411.3954#page=8) and [Owen & Zhou](https://statweb.stanford.edu/~owen/reports/safeis.pdf). For importance-weighted Value-at-Risk and Expected Shortfall (`ImportanceTailRiskEstimate`, `try_estimate_component_var_es`, `try_estimate_shared_var_es`, `importance_var_es`), the Rockafellar & Uryasev (2000, *Journal of Risk* 2(3):21–41; cf. item 37 below) CVaR representation and the importance-sampling VaR/CVaR asymptotics of Sun, L. & Hong, L. J. (2010), "Asymptotic representations for importance-sampling estimators of value-at-risk and conditional value-at-risk," *Operations Research* 58(4):1029–1040 motivate weighted quantile inversion, tail-excess averaging, and asymptotic standard errors.

15. Beaglehole, D. R., Dybvig, P. H. & Zhou, G. (1997), "Going to Extremes: Correcting Simulation Bias in Exotic Option Valuation," *Journal of Financial and Quantitative Analysis* 32(4):505–528; Gobet, E. (2000), "Weak approximation of killed diffusion using Euler schemes," *Stochastic Processes and their Applications* 87(2):167–197; Broadie, M., Glasserman, P. & Kou, S. (1997), "A Continuity Correction for Discrete Barrier Options," *Mathematical Finance* 7(4):325–349; Pötzelberger, K. & Wang, L. (2001), "Boundary crossing probability for Brownian motion," *Journal of Applied Probability* 38(1):152–164; and Kunitomo, N. & Ikeda, M. (1992), "Pricing options with curved boundaries," *Mathematical Finance* 2(4):275–298 — Intra-cell continuous Brownian-bridge survival and hitting probabilities (`EquityPathScenario::log_barrier_probabilities`, `continuous_barrier_rare`) remove discrete monitoring bias under `DatedGaussianTilt` and `DatedGaussianMixture` when intra-cell log-spot drift is affine in integrated variance; Broadie–Glasserman–Kou (1997) characterizes the discrete-versus-continuous barrier gap, while Pötzelberger–Wang (2001) and Kunitomo–Ikeda (1992) underpin two-sided corridor Jacobi-dual reflection/eigenfunction and variance-interpolated curved bridge probabilities (`EquityPathScenario::{double_log_barrier_probabilities, curved_log_barrier_probabilities, curved_double_log_barrier_probabilities}`, `double_barrier_corridor`). For correlated two-asset continuous worst-of and joint barriers (`EquityPathScenario::two_asset_log_barrier_probabilities`, `two_asset_worst_of_barrier`), Iyengar, S. (1985), "Hitting lines with two-dimensional Brownian motion," *SIAM Journal on Applied Mathematics* 45(6):983–989 and Metzler, A. (2010), "On the first passage problem for correlated Brownian motion," *Journal of Applied Probability* 47(4):1159–1170 give the planar-wedge transformation and Fourier–Bessel eigenfunction series, paired for large radial product with the Carslaw–Sommerfeld wedge reflection-diffraction dual.

## Option quotes and dependence risk

- [Davis & Hobson, §§3–4](https://warwick.ac.uk/fac/sci/statistics/staff/academic-research/hobson/publications/range.pdf) give the convex-envelope construction behind `ql_vol::repair_call_quotes`. A finite upper bound on spot divided by forward and a common normalized bid–ask widening specify the repair objective.
- A call slope jump is a butterfly probability. The [orientation determinant](https://www.cs.cmu.edu/~quake/robust.html) and [accurate dot products](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf) help resolve near-collinear quotes. Equal normalized calls across dates restrict martingale paths at that strike, as in [Beiglböck, Nutz & Touzi, Proposition 2.3 and Theorem 3.2](https://www.math.columbia.edu/~mnutz/docs/MOTduality.pdf#page=8).
- [Beiglböck, Henry-Labordère & Penkner, §4.2](https://arxiv.org/abs/1106.5929) supply the forward-start straddle benchmark for `ql_ad::try_transport_bounds`. [Guo & Obłój](https://arxiv.org/abs/1710.07911) discuss discretization. [De March, §3.3](https://arxiv.org/abs/1812.11104) develops the entropic dual. With fixed marginals, maximizing entropy in `try_entropy_martingale` is a [martingale Schrödinger bridge](https://www.math.columbia.edu/~mnutz/docs/martingaleSBpotentials.pdf) relative to independence. Near equal call prices, the solver directly matches the cost of crossing the strike.
- [Liang et al.](https://arxiv.org/abs/2603.24605) study martingale transport with bid–ask uncertainty. `CallQuoteSlice::payoff_bounds` trades the quoted calls on a common finite grid, with dynamic forward holdings. See also the [primal flow formulation](https://github.com/Charlie-Karstan/spx-asian-mot/blob/41e68d7987a561261cc83aa56f53481f1bd50ff0/robust_pricing/asian/solver.py#L119-L215).
- [Glasserman & Yang, §§2–3](https://www.financialresearch.gov/working-papers/files/OFRwp-2015-16_Wrong-Way-Risk-in-Measuring-Counterparty-Risk.pdf) couple whole market paths with default times. The unrestricted unilateral CVA stresses can use future exposure information. `tempered_unilateral_cva` varies the strength of dependence with a relative-entropy penalty against independence. Following [Backhoff et al., Proposition 2.4](https://arxiv.org/pdf/1606.04062#page=4), `causal_unilateral_cva_bounds` requires a common default rule for paths sharing a history.
- [Patton, Ziegel & Chen, Eq. 6](https://public.econ.duke.edu/~ap172/Patton_Ziegel_Chen_JoE_2019.pdf#page=3) give the FZ0 score for joint VaR and expected shortfall forecasts. `try_fz0_score` takes signed P&L and positive loss forecasts. [Ziegel et al., Proposition 2.1](https://arxiv.org/pdf/1705.04537#page=4) motivates `try_es_murphy_diagram`, which compares the second family of elementary scores across thresholds.
- [Gordy & Juneja, Eq. 3 and Proposition 2](https://www.federalreserve.gov/pubs/feds/2008/200821/200821pap.pdf#page=8) give the leading nested VaR bias and variance. `try_var_allocation` accounts for the local slope of the conditional noise variance. The signed bias excludes finite outer-sample effects.
- [Ahmadi-Javid & Fallah-Tafti](https://arxiv.org/abs/1708.05713) study portfolio EVaR. Under [type-infinity Wasserstein ambiguity, Proposition 6.16](https://optimization-online.org/wp-content/uploads/2024/11/DRO-1.pdf#page=110), moving each return vector against the portfolio by radius $r$ raises every loss by $r\lVert w\rVert_2$. Cash additivity gives the same increment in `solve_wdro_evar`.

## XVA, rates, rough volatility, credit, inflation, FX, commodities, RFR, and risk

1. **Kenyon Green 2014 Efficient XVA Management Regression** — Regression exposure cubes unify CVA, DVA, FVA and margin valuation. Implemented in ql-xva.

2. **Albanese Crepey 2020 XVA Analysis Balance Sheet** — Netting-set and balance-sheet XVA architecture informs ql-xva::NpvCube and CSA metrics.

3. **Zeron Ruiz 2018 Dynamic Initial Margin SIMM Chebyshev** — Chebyshev model-space interpolation for dynamic SIMM/MVA informs ql-xva::chebyshev.

4. **El Euch Rosenbaum 2019 Characteristic Function Rough Heston** — Fractional Riccati representation and short-time skew inform ql-models rough COS tests.

5. **Kerkhof 2005 Inflation Derivatives Explained** — CPI lags, daily interpolation, seasonality, ZCIIS, YYIIS, and YoY inflation caps/floors inform ql-inflation.

6. **Bossens Rayee Skantzos Deelstra 2010 Vanna Volga FX Derivatives** — Sticky-delta 25D RR/BF inversion and Vanna–Volga correction inform ql-fx.

7. [ISDA CDS Standard Model documentation](https://cdsmodel.com/documentation.html) — Reference conventions for protection, premium, accrual-on-default and calibration in ql-credit; see also [White, *Pricing and Risk Management of Credit Default Swaps*](https://quant.opengamma.io/Pricing-and-Risk-Management-of-Credit-Default-Swaps-OpenGamma.pdf) for piecewise exponential integrals and quote-space risk. This is not a claim of complete ISDA implementation/version conformance.

8. **Gairat Gorovoy Shcherbakov 2025 Explicit Local Vol Cheyette Models** — Explicit 1F/2F Cheyette local variance equations and Breeden–Litzenberger short-rate density calibration inform `ql-rates::cheyette` and `ql-rates::cheyette_smile_and_rfr` (`explicit_cheyette_1f_local_variance_exact`, `explicit_cheyette_2f_local_variance`, `calibrate_cheyette_short_rate_density`).

9. **Fontana 2023 Caplet Pricing Affine Models Alternative RFR** — Forward-looking vs. backward-looking RFR caplets/floorlets, Jensen's inequality $V_{\text{cpl}}^{\text{bwd}} \ge V_{\text{cpl}}^{\text{fwd}}$, affine Hull–White / CIR++ jump RFR caplet strips, term-basis caplets, and 1M/3M RFR futures inform `ql-rates::rfr` and `ql-rates::cheyette_smile_and_rfr::price_affine_rfr_caplet_strip`.

10. **Acerbi Tasche 2002 On the Coherence of Expected Shortfall** — Universal coherence of Expected Shortfall on general (continuous and discontinuous) loss distributions and exact quantile tail correction inform ql-portfolio::risk_measures.

11. **Baran 2016 Post Crisis Valuation OIS Cross Currency Basis Swaps** — Collateralized OIS discounting, Constant-Notional Cross-Currency Basis Swap (`XCCS`) curve bootstrapping ($DF_{f,\text{CSA}}$ from $DF_{d,\text{OIS}}$, $DF_{f,\text{OIS}}$, and $BS_n$), and FX swap points inform ql-fx::xccs.

12. **Acerbi Tasche 2002 Expected Shortfall Natural Coherent Alternative** — Order-statistic estimator, sub-additivity, and Euler component risk allocation for Expected Shortfall (CVaR) inform ql-portfolio::risk_measures.

13. **Willems 2020 SABR Smiles for RFR Caplets** — Closed-form effective SABR parameters $(\hat{\alpha}, \beta, \hat{\rho}, \hat{\nu})$ for backward-looking compounded-in-arrears RFR caplets both before and inside the accrual period inform ql-rates::rfr.

14. **Turfus RomeroBermudez 2023 Analytic RFR Option Pricing Smile Skew** — Hull–White and quadratic-skew short-rate pricing kernels and effective term variance for compounded RFR caplets and swaptions inform ql-rates::rfr.

15. **Grzelak Oosterlee 2011 Heston Stochastic Interest Rates** — Closed-form affine approximation of the Heston–Hull–White (`H1-HW` and `H2-HW`) characteristic function with non-zero equity–rate correlation $\rho_{Sr}$ informs `ql-models::hybrid::CosHestonHullWhiteEngine`.

16. **Li Deng Zhou 2008 Multi Asset Spread Option Pricing** — Second-order exercise-boundary approximation and Extended Kirk formula for 2-asset and multi-asset spread and basket options inform `ql-exotics::basket_rainbow::DengLiZhouSpreadBasketEngine`.

17. [Choi, *Sum of All Black–Scholes–Merton Models* (2018)](https://arxiv.org/abs/1805.03172) — For a signed arithmetic basket, `ql-exotics::choi_basket` integrates out one normal factor analytically and assigns quadrature orders to the residual factors by singular value. Its node budget limits work, not pricing error. For the distinct geometric **average-strike** payoff, see [Devreese, Lemmens & Tempere, §II](https://arxiv.org/abs/0906.4456) for the joint-normal law; `ql-exotics::try_price_discrete_geometric_average_strike` uses discrete fixings rather than continuous monitoring.

18. **GriveauBillion Richard Roncalli 2013 Fast Risk Parity Portfolios** — Cyclical Coordinate Descent (CCD) and Spinu Newton–Cholesky optimization on the strictly convex risk-budgeting potential $\frac{1}{2} y^\top \Sigma y - \sum_i b_i \ln y_i$ inform `ql-portfolio::allocation`.

19. **Bruder Roncalli 2012 Risk Budgeting Approach** — Risk Budgeting Euler decomposition $RC_i = w_i (\Sigma w)_i / \sqrt{w^\top \Sigma w}$, closed-form bivariate solution, and volatility ordering $\sigma_{\text{MV}} \le \sigma_{\text{RB}} \le \sigma_{\text{WB}}$ inform `ql-portfolio::allocation`.

20. **He Litterman 1999 Intuition Behind Black Litterman Portfolios** — CAPM equilibrium implied excess returns $\Pi = \delta \Sigma w_{\text{mkt}}$ and Bayesian posterior view-tilting $(\mu_{\text{BL}}, \Sigma_{\text{BL}})$ inform `ql-portfolio::allocation::BlackLittermanSpec`.

21. **BaroneAdesi Whaley 1987 Efficient Analytic Approximation American Options** — Quadratic free-boundary early-exercise approximation and critical spot $S^*$ root-finding for American calls and puts inform `ql-instruments::american`.

22. **Miemiec 2014 Pricing CMS Spread Options QuantLib** — Shifted-lognormal Gauss–Hermite conditioning and Linear-TSR convexity adjustment for CMS spread coupons, caplets, floorlets, and collars inform `ql-rates::cms_spread`.

23. **Blondel et al 2021 Efficient Modular Implicit Differentiation** — Second-order optimality Implicit Function Theorem $\partial \theta^* / \partial q = -(\nabla^2_{\theta\theta} L)^{-1} \nabla^2_{\theta q} L$ including the residual-Hessian term $\sum_i r_i \nabla^2_{\theta\theta} \hat{y}_i(\theta^*)$ and active-set KKT differentiation inform `ql-models::calibration`, `ql-vol::surface` (`CalibratedSabrSmile`, `CalibratedSviSmile`), and `ql-portfolio::allocation` (`BoxConstrainedMarkowitzSpec`).

24. [Bayer & Stemper, *Deep calibration of rough stochastic volatility models* (2018)](https://arxiv.org/abs/1810.03399) — Background on learned calibration maps; not proof of a neural calibration implementation in ql-models.

25. **Agrawal et al 2019 Differentiable Convex Optimization Layers** — Differentiating through constrained quadratic/convex optimization layers via active-set KKT conditions informs `ql-portfolio::allocation::try_box_constrained_markowitz_weights`.

26. **Gatheral Jacquier 2014 Arbitrage Free SVI Volatility Surfaces** — Durrleman butterfly arbitrage condition $g(k) = (1 - \frac{k w'(k)}{2w(k)})^2 - \frac{w'(k)^2}{4}(\frac{1}{w(k)} + \frac{1}{4}) + \frac{w''(k)}{2} \ge 0$, Roger Lee wing slope bound $b(1 + |\rho|) \le 2$, and arbitrage-free SVI calibration inform `ql-vol::surface` (`svi_durrleman_g`, `CalibratedSviSmile`).

27. **Green Kenyon Dennis 2014 KVA Capital Valuation Adjustment** — Counterparty credit risk capital profiles $K_{\text{CCR}}(t)$, Basel III SA-CCR Exposure-at-Default $\text{EAD} = 1.4(\text{RC} + \text{multiplier}\times\text{AddOn}^{\text{agg}})$, and Capital Valuation Adjustment (`compute_sa_ccr_ead`, `compute_kva`) inform `ql-xva`.

28. **Brigo Vrins 2018 Disentangling Wrong Way Risk CVA** — Wrong-Way Risk CVA/DVA exposure-intensity coupling and survival-calibrated pathwise hazard rates $\lambda_c(t_k, \omega) = \exp(a_k + b_{\text{wwr}} w(t_k, \omega))$ inform `ql-xva::compute_xva_with_wwr`. For one horizon, `try_lognormal_cva` uses the [truncated Gaussian moment identity](https://jbds.isdsa.org/jbds/article/download/9/3/8#page=5). It conditions on default by the horizon. [Vrins, §3.2](https://arxiv.org/pdf/1605.05100#page=15) conditions on default at a given time. `try_lognormal_cva_profile` values survival differences with right-endpoint exposure as in [ORE’s CVA increment](https://github.com/OpenSourceRisk/Engine/blob/9453346261be64ca8cc9348f28b0a7d908bbeef7/OREAnalytics/orea/aggregation/dynamiccreditxvacalculator.cpp#L74-L88).

29. **Warin 2012 Hedging Swing Contract on Gas Market** — 1F mean-reverting Ornstein–Uhlenbeck log-spot trinomial tree calibrated to `CommodityFuturesCurve` and 2D backward dynamic programming ("Forest of Trees") with mandatory take-or-pay exercise constraints inform `ql-commodities` (`SwingOptionSpec`, `price_swing_option`).

30. **Yamakami Takeuchi 2022 Bermudan Swaption Two Factor Hull White** — Single-curve and dual-curve (OIS discount / IBOR-RFR forward) Bermudan swaption backward induction and affine bond reconstruction inform `ql-rates::swaption` (`BermudanSwaption`, `HullWhiteBermudanTreeEngine`, `Fd1dHullWhiteBermudanEngine`).

31. **Baeuerle Riess 2015 Gas Storage Valuation Multinomial Tree LSM** — Markov Decision Process backward induction over inventory grid $v \in [0, V_{\max}]$ with injection/withdrawal rate limits, proportional loss factors, and unit costs on a recombining spot tree informs `ql-commodities` (`GasStorageSpec`, `price_gas_storage`).

32. **McCrickerd Pakkanen 2018 Turbocharging MC Rough Bergomi** — Hybrid scheme for Riemann–Liouville fractional Brownian motion $\widetilde{W}_t^H = \sqrt{2H}\int_0^t (t-s)^{H-1/2}dW_s^{(1)}$ with exact singular $2\times 2$ head covariance, optimal power-law weights $b_m$, and Romano–Touzi conditional Black–Scholes variance reduction informs `ql-models::rough` (`RoughBergomiParams`, `rbergomi_hybrid_mc_price`).

33. **Cozma Mariapragassam Reisinger 2018 SLV Particle Method** — McKean–Vlasov kernel-smoothing particle calibration of the Gyöngy leverage surface $L(t, S) = \sigma_{\text{Dup}}(t, S)/\sqrt{\mathbb{E}[V_t \mid S_t = S]}$ in hybrid local-stochastic volatility models informs `ql-models::slv` (`calibrate_slv_particle_leverage`, `price_slv_european_mc`).

34. **Reisinger Tsianni 2025 Particle System Heston SLV** — Propagation of chaos, Nadaraya–Watson quartic biweight / Gaussian kernel regularization, and martingale projection for calibrated Heston-type SLV particle systems inform `ql-models::slv`.

35. **Alfonsi Fruth Schied 2010 Optimal Execution Transient Impact** — Obizhaeva–Wang transient limit-order-book resilience $G(t-s) = \theta_0 e^{-\rho(t-s)}$, U-shaped boundary-block optimal execution schedules, and Almgren–Chriss permanent/temporary impact trajectories inform `ql-portfolio::execution` (`try_almgren_chriss_execution`, `try_obizhaeva_wang_execution`).

36. **Bichuch Capponi Sturm 2018 Arbitrage Free XVA Funding** — Arbitrage-free nonlinear XVA BSDEs/PDEs under asymmetric borrowing/lending funding rates ($r_f^+ \ne r_f^-$) and collateral rates ($r_c$), decomposing bilateral valuation into CVA, DVA, FCA, and FBA under their model assumptions, inform `ql-xva` (`BilateralFundingSpec`, `compute_bilateral_xva`).

37. **Rockafellar Uryasev 2000 Optimization of CVaR** — Auxiliary convex functional $F_\alpha(w, \zeta) = \zeta + \frac{1}{(1-\alpha)S}\sum_{s=1}^S [-R_s^\top w - \zeta]_+$ for simultaneous Value-at-Risk ($\zeta^*$) and Expected Shortfall ($\text{CVaR}_\alpha$) minimization informs `ql-portfolio::allocation` (`MeanCvarSpec`, `try_mean_cvar_weights`).

38. **LopezSalas 2024 PDEs Generalized Forward Market Model** — Generalized Forward Market Model (FMM / BGM) for forward-looking IBOR and backward-looking compounded-in-arrears RFR rates with decaying in-accrual volatility $\gamma_i(t) = (T_{i+1}-t)/(T_{i+1}-T_i)$, Hunter–Jäckel–Joshi predictor–corrector drift, and TARN/Callable Range Accrual pricing inform `ql-rates::lmm`.

39. [Li & Xing, *Capital allocation under the Fundamental Review of Trading Book* (2018; revised 2019)](https://arxiv.org/abs/1801.07358) — Liquidity-horizon capital allocation background for ql-xva. This is not a Tasche paper or a complete specification of all FRTB calculations.

40. [Mingone, equations (5)–(6)](https://arxiv.org/abs/2204.00312) and [Gatheral & Jacquier, Theorem 4.2](https://arxiv.org/abs/1204.0646) inform `ql_vol::calibrate_global_essvi`. Its strict sufficient region requires increasing ATM variance and wing slopes, decreasing $\psi/\theta$, and both butterfly caps. Calendar comparisons hold log-forward moneyness fixed.

41. **Jacquier Martini Muguruza 2018 VIX Futures Rough Bergomi** — Forward variance strip representation of the CBOE VIX index and VIX futures under stochastic and rough volatility models inform `ql-models::vix` (`replicate_cboe_vix_index`, `heston_bates_vix_future_and_option_price`).

42. **Horvath Jacquier Tankov 2020 Volatility Options Rough Vol** — VIX call and put option pricing and martingale forward-variance bounds under affine Heston/Bates and rough volatility dynamics inform `ql-models::vix`.

43. [Zhang & Li, *A General Approach for Parisian Stopping Times under Markov Processes* (2021)](https://arxiv.org/abs/2107.06605) — Piecewise-Uniform CTMC generator discretization, excursion Laplace systems, $O(mn)$ $2\times 2$ Schur-complement tridiagonal reduction, and Abate–Whitt Euler inversion implemented in `ql-exotics::ctmc_parisian` (`price_ctmc_parisian`, `price_ctmc_parisian_richardson`, `price_ctmc_double_parisian`); the legacy `ql-exotics::parisian` module retains a separate discrete excursion-clock lattice.

44. [Bayer, Pelizzari & Schoenmakers, *Primal and dual optimal stopping with signatures* (2023)](https://arxiv.org/abs/2312.03444) — Truncated Chen path signatures, Lyndon-word Lie log-signatures, and non-nested discrete Itô signature martingale duality for non-Markovian and rough processes implemented in `ql-mc::signature_stopping` (`compute_path_signatures`, `extract_log_signature_lyndon`, `solve_signature_primal_dual_bounds`, `price_signature_bermudan_option`) alongside Rogers (2002) and Andersen–Broadie (2004) Markovian duality in `ql-mc::andersen_broadie`.

45. **Silotto Scaringi Bianchetti 2021 XVA Model Risk MPoR** — Andersen, Pykhtin & Sokol (2017) Margin Period of Risk (`MPoR`) lookback variation margin lag and unpaid contractual trade cashflow spikes inform `ql-xva::metrics` (`MporCollateralSpec`, `compute_mpor_xva`, `price_contingent_cds`).

46. **Ledoit Wolf 2012 Nonlinear Shrinkage Covariance Matrices** — Ledoit & Wolf (2004, 2012) optimal finite-sample Frobenius covariance shrinkage (`ledoit_wolf_shrinkage`) and Goldfarb–Iyengar (2003) robust ellipsoidal Markowitz portfolio optimization (`try_robust_markowitz_weights`) inform `ql-portfolio::allocation`.

47. **Andersen & Lake, *Robust High-Precision Option Pricing by Fourier Transforms: Contour Deformations and Double-Exponential Quadrature* (2019)** — Optimal angled complex Fourier contours paired with `ExpSinh` quadrature avoiding characteristic-function branch cuts, implemented in `ql-models::contour_and_certified_cos::try_price_optimal_contour_strip`.

48. **Alòs, Gatheral & Radoičić, *Exponentiation of conditional expectations under stochastic volatility* (2020)**, [Friz, Gatheral & Radoičić, *Forests, cumulants, martingales* (2020/2022)](https://arxiv.org/abs/2002.01448), & [Bourgey & Gatheral, *Demystifying the Bergomi–Guyon expansion* (2026)](https://arxiv.org/abs/2609.17869) — Exact rational nonlinear-heat diamond-tree forest expansion of total implied variance implemented in `ql-vol::forest_and_zabr` (`ForestPolynomialTable`, `Bergomi2FDiamondModel`, `RoughBergomiDiamondModel`, `evaluate_forest_implied_vol`).

49. **Fukasawa & Gatheral** (implied-volatility variance-swap transformations; [arXiv:2105.05359](https://arxiv.org/abs/2105.05359)) & [Bourgey & Gatheral, *Magic strikes for variance and gamma contracts, and other attainable claims* (2026)](https://arxiv.org/abs/2609.33913) — Fixed-point magic-strike evaluation of variance, gamma, and power swaps with `ift_lift_1d` sensitivities (`solve_magic_strike_swap`), paired with Andreasen–Huge 1-step shifted ZABR Dupire PDE smiles (`solve_zabr_dupire_smile`) in `ql-vol::forest_and_zabr`.

50. **Guyon & Lekeufack, *Volatility Is (Mostly) Path-Dependent* (2023)**, [Gazzani & Guyon, *Pricing and Calibration in the 4-Factor Path-Dependent Volatility Model* (2024/2025)](https://arxiv.org/abs/2406.02319), & [Dugo, Giorgio & Pigato, *Multivariate Rough Volatility* (2024)](https://arxiv.org/abs/2412.14353) — 10-parameter Markovian `4FPDV` joint SPX/VIX pricing and IFT calibration plus multivariate rough OU (`mfOU`) cross-covariance and Diebold–Yilmaz volatility spillovers implemented in `ql-models::pdv_four_factor` (`FourFactorPdvParams`, `try_price_pdv_spx_vix_joint`, `calibrate_pdv_spx_vix_ift`, `try_mfou_cross_covariance_and_spillover`).

51. [Van der Zwaard, Grzelak & Oosterlee, *On the Hull–White model with volatility smile for Valuation Adjustments* (2024)](https://arxiv.org/abs/2403.14841) — Randomized Hull–White (`rHW`) Gauss–Hermite mean-reversion mixture swaption smiles, IFT co-terminal calibration, and Fokker–Planck simulation implemented in `ql-rates::cheyette_smile_and_rfr` (`RandomizedHullWhite`, `price_rhw_swaption_strip`, `simulate_rhw_fokker_planck_mc`, `calibrate_rhw_coterminal_smiles`).

52. [Liu, Yang & Zhang, *Pricing American Parisian Options under General Time-Inhomogeneous Markov Models* (2025)](https://arxiv.org/abs/2503.11053) — Coupled dynamic-programming and excursion-Laplace CTMC valuation of American Parisian options implemented in `ql-exotics::ctmc_parisian::price_ctmc_american_parisian`.

53. **Kirkby (2015, 2016, 2017)** (*SIAM J. Financial Math.* 6(1) `PROJ`; 7(1) `APROJ`; *Occupation Time Derivatives* `BPROJ`) & **Cui, Kirkby & Nguyen (2018)** (*CTMC-PROJ*) — Dual linear/cubic Riesz B-spline density projection, circulant Toeplitz FFT occupation-time pricing, Benhamou-shifted arithmetic Asian recursion, and variance-grid `CTMC-PROJ` stochastic-volatility Asians implemented in `ql-levy::proj` (`project_levy_transition_density`, `price_proj_occupation`, `price_aproj_arithmetic_asian`, `price_ctmc_proj_sv_arithmetic_asian`).

54. **Hull & White (2004)** (*Valuation of a CDO and an $n$-th to Default CDS Without Monte Carlo Simulation*, Double-$t$ factor copula & mean-preserving loss bucketing) & **Laurent & Gregory (2005)** (*Basket Default Swaps, CDOs and Factor Copulas*, characteristic-function lattice FFT) — Heterogeneous multi-name copula loss aggregation, inhomogeneous $k$-th-to-default baskets, credit index swaptions, and arbitrage-free monotone-concave `ETL` bespoke CDO mapping implemented in `ql-credit::bespoke_copula` (`FactorCopulaFamily`, `hull_white_mean_preserving_bucketing`, `laurent_gregory_lattice_fft`, `price_copula_cdo_tranche`, `price_inhomogeneous_kth_to_default`, `price_credit_index_swaption`, `calibrate_arbitrage_free_etl_surface`, `price_bespoke_cdo_tranche`).

55. [Burnecki, Giuricich & Palmowski, *Valuation of contingent convertible catastrophe bonds – the case for equity conversion* (2018)](https://arxiv.org/abs/1804.07997) — Three-factor Longstaff Double-Square-Root (`DSR`) short-rate and Palmowski–Rolski tilted-severity `CocoCat` bond valuation implemented in `ql-fixed-income::cococat` (`IlCocoCatSpec`, `price_il_cococat_bond`, `simulate_il_cococat_mc`).

56. **Ledoit & Wolf (2020, 2022)** (*Analytical Nonlinear Shrinkage of Large-Dimensional Covariance Matrices*, *Ann. Statist.* 48(5) `ANS`; *Quadratic Shrinkage for Large Covariance Matrices*, *J. Financial Econ.* 143(1) `QIS`/`LIS`/`GIS`) — Analytical nonlinear spectral covariance shrinkage and Daleckii–Krein / Loewner divided-difference VJPs implemented in `ql-portfolio::spectral_shrinkage` (`ShrinkageMethod`, `shrink_covariance_matrix`, `loewner_spectral_vjp`).

57. [Abi Jaber, Neuman & Tuschmann, *Optimal Portfolio Choice with Cross-Impact Propagators* (2024)](https://arxiv.org/abs/2403.10273) — Multi-asset Nyström/Fredholm Volterra cross-impact propagator execution with no-price-manipulation SPD verification implemented in `ql-portfolio::propagator_execution::solve_multi_asset_propagator_execution`.

58. [Ackermann, Kruse & Urusov, *Multi-asset optimal trade execution with stochastic cross-effects: An Obizhaeva–Wang-type framework* (2025)](https://arxiv.org/abs/2503.05594) — Closed-form non-diagonal multi-asset Obizhaeva–Wang liquidation implemented in `ql-portfolio::propagator_execution::solve_closed_form_multi_asset_ow`.

59. [Guéant, Lehalle & Fernandez-Tapia, *Dealing with the Inventory Risk: A solution to the market making problem* (2011/2013)](https://arxiv.org/abs/1105.3115) — Spectral matrix-exponential solution and Rayleigh–Schrödinger / Loewner AD sensitivities for inventory-constrained market making implemented in `ql-portfolio::propagator_execution::solve_glft_spectral_market_making`.

60. [Sui, *Exact Trade-Level Attribution of FRTB-IMA Capital* (2026)](https://arxiv.org/abs/2609.32238) — Single-reverse-pass `FRTB-IMA` DAG capital attribution, two-phase Bland-Simplex LP filtering of Clarke subdifferential extreme vertices at VaR ties, and outward-rounded selective interval Expected Shortfall repricing implemented in `ql-xva::frtb_ima_attribution` (`attribute_frtb_ima_acr_dag`, `analyze_es_clarke_subdifferential`, `enclose_es_selective_interval`).

61. [Scaringi & Bianchetti, *Sharpening Shapley Allocation: from Basel 2.5 to FRTB* (2025)](https://arxiv.org/abs/2511.12391) — Exact bitmask and stratified antithetic coalition Shapley allocation of `FRTB-IMA` `ACR` across trading desks implemented in `ql-xva::frtb_ima_attribution::allocate_frtb_ima_shapley_stratified`.

62. [Aichele, Cialenco, Jelito & Pitera, *Expected shortfall estimation and capital coverage under overlapping scenarios* (2026)](https://arxiv.org/abs/2610.41624) — Overlapping liquidity-horizon Expected Shortfall estimation informing Basel `MAR30–33` `FRTB-IMA` (`IMCC`, `RFET`, `NMRF SES`, `PLAT`, `ACR`) in `ql-xva::frtb_ima` (`try_compute_basel_frtb_ima`), paired with Basel `CRE40–44` / `MAR21–22` securitization and `CTP` capital in `ql-xva::frtb_sec_ctp` and joint interval branch-and-bound in `ql-portfolio::frtb_ctp_ima_bnb`.

63. [Abbas-Turki, Crépey, Li & Saadeddine, *An Explicit Scheme for Pathwise XVA Computations* (2024)](https://arxiv.org/abs/2401.13314) — Single-sweep explicit backward Anticipated BSDE (`ABSDE`) coupled `CA + KVA` valuation, twin-MC $L^2$ regression error certification, and dynamic pathwise 6-class SIMM `MVA` with `ZeroToParJacobian` pullback and CRR Art. 105 `AVA` implemented in `ql-xva::xva_bsde_simm` (`solve_anticipated_bsde_xva`, `certify_absde_twin_mc_error`, `compute_pathwise_dynamic_simm_mva`, `compute_crr_art105_ava_mori`).

## Reference repositories

| Repository | Role in ql-rs design |
|---|---|
| `repos/QuantLib` | Canonical C++ contracts, conventions, analytic engines, and regression references. |
| `repos/RustQuant` | Rust crate boundaries and schedule/pricing integration. |
| `repos/quantsupport` | Unified scalar traits, AAD tape, scripting, and immutable stores. |
| `repos/rateslib` | Manifold-shared Dual/Dual2 and global multi-curve IFT patterns. |
| `repos/stochastic-rs` | SIMD/GPU stochastic-process and PDE patterns. |
| `repos/OptionStratLib` | Rust option analytics and risk API comparisons. |
| `repos/volsurf` | Volatility surface conventions and arbitrage checks. |
| `repos/implied-vol` | Robust Jäckel-style implied-volatility inversion. |
| `repos/CompFinance` | Savine block-arena AAD and path checkpointing. |
| `repos/Scripting` | Flat opcode compilation and Fuzzy AAD payoff evaluation. |

## Classic analytical references

[Barone-Adesi & Whaley, equations (19) and (24)](https://doi.org/10.1111/j.1540-6261.1987.tb02569.x) define the call and put exercise boundaries used by the BAW and Ju engines in `ql_instruments`. The current spot determines which side of a boundary applies. See also [QuantLib's critical-price solver](https://github.com/lballabio/QuantLib/blob/bf35b19a4f3ffdfa2dcb2f0b48a82ef8a675371b/ql/pricingengines/vanilla/baroneadesiwhaleyengine.cpp#L74-L164).

The engines also follow Black (1976), Heston (1993), Merton (1976), Kou (2002), Madan–Carr–Chang (1998), Carr–Geman–Madan–Yor (2002), Fang–Oosterlee (2008), Barone-Adesi–Whaley (1987), Bjerksund–Stensland (1993, 2002), Ju–Zhong (1999), Reiner–Rubinstein (1991), Broadie–Glasserman–Kou (1997), Ikeda–Kunitomo (1992), Geske (1979), Rubinstein (1991), Stulz (1982), Zhang (1995), Levy (1992), Longstaff (1990), Drezner (1978), Genz (2004), Turnbull–Wakeman (1991), Demeterfi–Derman–Kamal–Zou (1999), Goldman–Sosin–Gatto (1979), Conze–Viswanathan (1991), Margrabe (1978), Kirk (1995), Li–Deng–Zhou (2008), Schwartz–Smith (2000), Tsiveriotis–Fernandes (1998), Vasicek (2002), Andersen–Sidenius–Basu (2003), Castagna–Mercurio (2007), Brigo–Mercurio (2006), Lyashenko–Mercurio (2019), Willems (2020), He–Litterman (1999), Bruder–Roncalli (2012), Spinu (2013), Rockafellar–Uryasev (2000), Acerbi–Tasche (2002), and ISDA SIMM methodology.

## Additional simulation and allocation references

- [Kalicanin Dimitrov, Malyarenko, Dimitrov & Ni, *Almost-Exact Simulation Scheme for Heston-type Models: Bermudan and American Option Pricing* (submitted December 2025)](https://arxiv.org/abs/2601.00815) — Double-Heston almost-exact simulation (`AES`) implemented in `ql-models::contour_and_certified_cos::try_simulate_double_heston_aes`.
- [Cotton, *Schur Complementary Allocation: A Unification of Hierarchical Risk Parity and Minimum Variance Portfolios* (2024)](https://arxiv.org/abs/2411.05807) — Unclamped Schur-complement Hierarchical Minimum Variance (`HMV`) and Sherman–Morrison Vecchia knot Nested Clustered Optimization (`NCO`), paired with Boyd et al. (2017) multi-period constrained convex allocation in `ql-portfolio::schur_allocation` (`solve_hierarchical_minimum_variance`, `solve_vecchia_knot_nco`, `solve_multi_period_convex_allocation`).
- [Ayache, Forsyth & Vetzal, *Valuation of Convertible Bonds with Credit Risk* (2003)](https://doi.org/10.3905/jod.2003.319208) — Coupled cash/equity state separation informing `ql-fixed-income::dated_convertible` and `ccb::afv`.
- [O'Kane, *Introduction to Asset Swaps* (2000)](https://www.sfu.ca/~rjones/econ482/readings/OKane_2000_IntroAssetSwaps.pdf) and [Berd, *Recovery Swaps* / survival-and-recovery bond valuation (2009)](https://arxiv.org/abs/0912.4623) — Par vs market asset-swap financing and conditional FRP bond delivery informing `ql-rates::dated_asset_swap` and `ql-credit::dated_risky_bond`.
- Clark, *Foreign Exchange Option Pricing: A Practitioner's Guide* (2011) — Spot/forward and premium-adjusted FX delta conventions, broker strangle calibration, and smile-damped barrier adjustments informing `ql-fx::{black_delta, clark_strangle, vv_barrier, vv_double_barrier}`.
- Hagan, *Convexity Conundrums: Pricing CMS Swaps, Caps, and Floors* (2003) & *Callable Libor Exotics* / irregular swaption co-initial replication — Analytical, numerical, and normalized static-replication CMS convexity adjustments and irregular swaption basket decomposition informing `ql-rates::{dated_cms, dated_hagan_cms, hagan_shift, dated_nonstandard_swaption}` and `ql-fixed-income::dated_cms_bond`.
- Andersen & Piterbarg, *Interest Rate Modeling* (2010) & Caspers (2013–2015) — Piecewise-parameter 1F Gaussian short-rate (`DatedGsrModel`), `OptionletStripper2` / `DatedCmsMarket`, nonstandard and float-float Bermudan swaption pricing, and delta-gamma calibrating swaption baskets implemented in `ql-rates::{dated_gsr, dated_nonstandard_swaption, dated_tenor_vol}`.
- Hagan, Kumar, Lesniewski & Woodward, *Arbitrage-Free SABR* (2014) & Kahale, *An Arbitrage-Free Interpolation of Volatilities* (2004) — Conservative Lawson–Swayne forward Fokker–Planck PDE density with absorption (`NoArbSabrSmile`) and $C^2$ convex call-price smile repair (`KahaleSmileSection`) implemented in `ql-vol`.
- Andersen, Lake & Offengenden, *High-Performance American Option Pricing* (`QD+` / `QD-FP`, 2016) — Super-fast quadratic approximation and Gauss–Legendre Volterra fixed-point exercise boundary iteration implemented in `ql-exotics::qd_american`.
- Večer, *A New PDE Approach for Pricing Arithmetic Average Asian Options* (2001, 2002) — One-dimensional auxiliary-state PDE for continuous and discrete arithmetic Asian options (fixed/floating strike, newly started/seasoned, European/American) implemented in `ql-pde::fd_asian_vecer`.
- Grzelak, Witteveen, Suárez-Taboada & Oosterlee, *The Stochastic Collocation Monte Carlo Sampler* (2019) — Gauss–Hermite barycentric Lagrange inverse-CDF mapping (`StochasticCollocationInvCdf`) implemented in `ql-mc::rng_qmc_ext`.
- Kluge, *Pricing Swing Options and other Electricity Derivatives* (2006) & Geman & Roncoroni, *Understanding the Fine Structure of Electricity Prices* (2006) — Mean-reverting seasonal OU + exponential spikes (`ExtOuWithJumpsParams`, `GemanRoncoroniParams`), finite-difference PIDE storage/swing engines, and Virtual Power Plant (`VPP`) dynamic programming implemented in `ql-commodities`.
- Credit Suisse First Boston, *CreditRisk+* (1997) & Martin, Thompson & Browne, *Taking to the Saddle* (2001) — Exact Poisson–Gamma sector recurrence (`CreditRiskPlus`) and cumulant-generating saddlepoint portfolio loss (`SaddlePointLossModel`) implemented in `ql-credit::portfolio_loss_ext`.

## Statutory, accounting, statistical, climate, crypto, systemic-concentration, credit and IRRBB references

64. [Basel Committee OPE25 Standardised approach](https://www.bis.org/committees/bcbs/basel-framework/standard/ope/25/inforce/2023-01-01/published/2022-12-08) — Business Indicator Component, 12%/15%/18% marginal BIC, ten-year loss component, 0.8-power ILM and RWA are implemented in `ql-xva::operational_risk_sma`.
65. [Basel III Liquidity Coverage Ratio](https://www.bis.org/committees/bcbs/basel-framework/standard/lcr?allChapters=true) and [Net Stable Funding Ratio](https://www.bis.org/committees/bcbs/basel-framework/standard/nsf?allChapters=true) — configurable HQLA haircuts/caps, 75% inflow cap, and explicit ASF/RSF factors are implemented in `ql-xva::liquidity_ratios`.
66. [IFRS 9 impairment project summary](https://www.ifrs.org/content/dam/ifrs/project/fi-impairment/ifrs-standard/published-documents/project-summary-july-2014.pdf) — forward-looking scenario-weighted 12-month/lifetime expected credit loss and net-basis Stage-3 interest are implemented in `ql-credit::ifrs9_ecl`.

67. [Basel RBC30 capital buffers](https://www.bis.org/committees/bcbs/basel-framework/standard/rbc/30/inforce/2027-01-01/published/2023-11-08) and [Basel leverage ratio](https://www.bis.org/committees/bcbs/basel-framework/standard/lev?allChapters=true) — CET1/Tier 1/total-capital minima, RBC30.4 conservation bands, countercyclical/systemic/Pillar 2 buffers, and the LEV40.2 G-SIB leverage surcharge inform `ql-xva::capital_buffers`.

68. [Engle, *Dynamic Conditional Correlation* (2002)](https://doi.org/10.1198/073500102288618487) — Two-stage univariate GARCH standardisation and DCC recursion inform `ql-dml::dcc_garch`, including one-step conditional covariance and portfolio variance forecasts.

69. [Basel RMA60 climate-related financial risks](https://www.bis.org/committees/bcbs/basel-consolidated-guidelines/module/rma/60) — Physical and transition risk drivers, capital/liquidity adequacy, severe-but-plausible scenario analysis, and short/long horizons inform `ql_portfolio::climate_scenario::try_evaluate_climate_stress`; the implementation is a deterministic sensitivity proxy, not a calibrated climate-economy model.

70. [Basel SCO60 cryptoasset exposures](https://www.bis.org/committees/bcbs/basel-framework/standard/sco/60/inforce/2026-01-01/published/2024-11-27) — Group 1a/1b/2a/2b classification, 32%/120% Group 2a SA-CCR parameters, 1250% Group 2b treatment, HQLA restrictions, and 1%/2% Tier 1 exposure limits inform `ql_xva::cryptoasset_exposures::try_evaluate_cryptoasset_exposures`; SA-CCR is explicitly represented as a transparent proxy.

71. [Basel SCO40 G-SIB systemic-importance methodology](https://www.bis.org/committees/bcbs/basel-framework/standard/sco/40/inforce/2027-01-01/published/2026-10-16) — Five equally weighted systemic categories, normalized basis-point indicators, substitutability cap, 130-bps cutoff, and 100-bps buckets inform `ql_portfolio::gsib_score::try_evaluate_gsib_score`.

72. [Basel large exposures framework](https://www.bis.org/committees/bcbs/basel-framework/standard/lex) — Connected-counterparty aggregation, 10% reporting threshold, 25% Tier 1 general limit, and LEX40 G-SIB-to-G-SIB limit inform `ql_xva::large_exposures::try_evaluate_large_exposures`.

73. [Basel SRP31 IRRBB](https://www.bis.org/committees/bcbs/basel-framework/standard/srp/31/inforce/2026-01-01/published/2024-07-16) and [SRP98 application guidance](https://www.bis.org/committees/bcbs/basel-framework/standard/srp/98/inforce/2026-01-01/published/2024-07-16) — six prescribed EVE shocks, two NII shocks, and the 15% Tier 1 supervisory outlier threshold inform `ql_curves::irrbb_checked::try_evaluate_bcbs_d368_six_scenario_irrbb`.
74. [Basel CRE20 standardised approach: individual exposures](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/20/inforce/2023-01-01/published/2025-06-10) — sovereign, bank ECRA/SCRA, corporate, residential LTV, retail, equity and other-asset risk weights, provisions and a transparent financial-collateral haircut proxy inform `ql_xva::credit_risk_standardized::try_evaluate_standardized_credit_risk`.
75. [Basel framework for voluntary disclosure of climate-related financial risks](https://www.bis.org/publications/framework-the-voluntary-disclosure-climate-related-financial-risks) — flexible quantitative indicators and explicit data limitations inform `ql_portfolio::climate_disclosure::try_evaluate_climate_disclosure`, including financed Scope 1/2/3 emissions, coverage, carbon intensity, risk scores and sector concentration.
76. [Basel CRE22 standardised approach: credit risk mitigation](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/22/inforce/2023-01-01/published/2020-11-26) — simple collateral floors, comprehensive supervisory haircuts, maturity-mismatch adjustment and guarantee substitution inform `ql_xva::credit_risk_mitigation::try_evaluate_credit_risk_mitigation`.
