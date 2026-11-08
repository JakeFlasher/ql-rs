# Literature and References

These references connect mathematical topics to workspace modules. “Informs” means related or inspirational literature, not a claim that the full paper algorithm is implemented or independently validated. Local PDF filenames are not bibliographic evidence; builds and documentation do not require a local research library.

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

12. [Glasserman & Karmarkar, *Differential ML with a Difference* (2025; revised 2026)](https://arxiv.org/abs/2512.05301) — Discusses derivative-label bias for discontinuous payoffs and alternative estimators; relevant to ql-dml, not authored by Huge & Savine.

## PDE, Monte Carlo, COS, and RQMC

1. [Haentjens & in ’t Hout, *ADI finite difference schemes for the Heston–Hull–White PDE* (2011 preprint; 2012 publication)](https://arxiv.org/abs/1111.4087) — ADI scheme design and parameter-dependent stability/accuracy, relevant to ql-pde.

2. **Duering et al 2015 High Order ADI Stochastic Vol** — High-order compact mixed-derivative discretization informs ql-pde non-uniform stencils and cross terms.

3. **Oancea et al 2019 Functional Accelerating American MC** — Parallel regression and functional-array AMC patterns inform ql-mc::AmcEngine.

4. [Le Floc’h, *More Robust Pricing of European Options Based on Fourier Cosine Series Expansions* (2020)](https://arxiv.org/abs/2005.13248) — The actual identity of the corresponding local PDF. Separately, [Junike & Pankrashkin, *Precise option pricing by the COS method—How to choose the truncation range* (2021/2022)](https://arxiv.org/abs/2109.01030) derives a truncation criterion; the cumulant heuristics in ql-models/ql-levy must not be attributed to that guarantee.

5. **Heston Simulation Methods Comparison 2025** — QE versus Euler simulation in Feller-violating regimes informs ql-mc::HestonQeSimulator.

6. **Lakhany Zhang 2021 ISDA SIMM Least Squares MC** — Least-squares SIMM aggregation informs ql-xva::simm and ql-dml risk aggregation.

7. **Abi Jaber 2019 Lifting the Heston Model** — Exponential-factor Markovian lift of the fractional kernel informs ql-models::rough.

8. **Burley 2020 Practical Hash Based Owen Scrambling** — Laine–Karras hash-based nested Owen scrambling informs ql-mc::BurleyOwenSobol.

## XVA, rates, rough volatility, credit, inflation, FX, commodities, RFR, and risk

1. **Kenyon Green 2014 Efficient XVA Management Regression** — Regression exposure cubes unify CVA, DVA, FVA and margin valuation. Implemented in ql-xva.

2. **Albanese Crepey 2020 XVA Analysis Balance Sheet** — Netting-set and balance-sheet XVA architecture informs ql-xva::NpvCube and CSA metrics.

3. **Zeron Ruiz 2018 Dynamic Initial Margin SIMM Chebyshev** — Chebyshev model-space interpolation for dynamic SIMM/MVA informs ql-xva::chebyshev.

4. **El Euch Rosenbaum 2019 Characteristic Function Rough Heston** — Fractional Riccati representation and short-time skew inform ql-models rough COS tests.

5. **Kerkhof 2005 Inflation Derivatives Explained** — CPI lags, daily interpolation, seasonality, ZCIIS, YYIIS, and YoY inflation caps/floors inform ql-inflation.

6. **Bossens Rayee Skantzos Deelstra 2010 Vanna Volga FX Derivatives** — Sticky-delta 25D RR/BF inversion and Vanna–Volga correction inform ql-fx.

7. [ISDA CDS Standard Model documentation](https://cdsmodel.com/documentation.html) — Reference conventions for protection, premium, accrual-on-default and calibration in ql-credit. This is not a claim of complete ISDA implementation/version conformance.

8. **Gairat Gorovoy Shcherbakov 2025 Explicit Local Vol Cheyette Models** — Explicit Cheyette local variance equations inform ql-rates::cheyette.

9. **Fontana 2023 Caplet Pricing Affine Models Alternative RFR** — Forward-looking vs. backward-looking RFR caplets/floorlets, Jensen's inequality $V_{\text{cpl}}^{\text{bwd}} \ge V_{\text{cpl}}^{\text{fwd}}$, term-basis caplets, and 1M/3M RFR futures inform ql-rates::rfr.

10. **Acerbi Tasche 2002 On the Coherence of Expected Shortfall** — Universal coherence of Expected Shortfall on general (continuous and discontinuous) loss distributions and exact quantile tail correction inform ql-portfolio::risk_measures.

11. **Baran 2016 Post Crisis Valuation OIS Cross Currency Basis Swaps** — Collateralized OIS discounting, Constant-Notional Cross-Currency Basis Swap (`XCCS`) curve bootstrapping ($DF_{f,\text{CSA}}$ from $DF_{d,\text{OIS}}$, $DF_{f,\text{OIS}}$, and $BS_n$), and FX swap points inform ql-fx::xccs.

12. **Acerbi Tasche 2002 Expected Shortfall Natural Coherent Alternative** — Order-statistic estimator, sub-additivity, and Euler component risk allocation for Expected Shortfall (CVaR) inform ql-portfolio::risk_measures.

13. **Willems 2020 SABR Smiles for RFR Caplets** — Closed-form effective SABR parameters $(\hat{\alpha}, \beta, \hat{\rho}, \hat{\nu})$ for backward-looking compounded-in-arrears RFR caplets both before and inside the accrual period inform ql-rates::rfr.

14. **Turfus RomeroBermudez 2023 Analytic RFR Option Pricing Smile Skew** — Hull–White and quadratic-skew short-rate pricing kernels and effective term variance for compounded RFR caplets and swaptions inform ql-rates::rfr.

15. **Grzelak Oosterlee 2011 Heston Stochastic Interest Rates** — Closed-form affine approximation of the Heston–Hull–White (`H1-HW` and `H2-HW`) characteristic function with non-zero equity–rate correlation $\rho_{Sr}$ informs `ql-models::hybrid::CosHestonHullWhiteEngine`.

16. **Li Deng Zhou 2008 Multi Asset Spread Option Pricing** — Second-order exercise-boundary approximation and Extended Kirk formula for 2-asset and multi-asset spread and basket options inform `ql-exotics::basket_rainbow::DengLiZhouSpreadBasketEngine`.

17. **Choi 2018 Sum of All BSM Models Basket Spread Options** — Factor-rotated Gauss–Hermite quadrature and moment-matching benchmarks for multi-asset BSM basket and spread options inform `ql-exotics::basket_rainbow`.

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

28. **Brigo Vrins 2018 Disentangling Wrong Way Risk CVA** — Wrong-Way Risk CVA/DVA exposure-intensity coupling and survival-calibrated pathwise hazard rates $\lambda_c(t_k, \omega) = \exp(a_k + b_{\text{wwr}} w(t_k, \omega))$ inform `ql-xva::compute_xva_with_wwr`.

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

40. **Mingone 2022 No Arbitrage Global Parametrization eSSVI** — Hendriks–Martini (2017) / Mingone (2022) global arbitrage-free Extended SSVI (`eSSVI`) parameterization, slice butterfly bounds $\psi_i(1 + |\rho_i|) \le \min(4, \sqrt{4\theta_i(1+|\rho_i|)})$, and cross-maturity calendar monotonicity inform `ql-vol::surface` (`AdEssviSurface`, `CalibratedEssviSurface`).

41. **Jacquier Martini Muguruza 2018 VIX Futures Rough Bergomi** — Forward variance strip representation of the CBOE VIX index and VIX futures under stochastic and rough volatility models inform `ql-models::vix` (`replicate_cboe_vix_index`, `heston_bates_vix_future_and_option_price`).

42. **Horvath Jacquier Tankov 2020 Volatility Options Rough Vol** — VIX call and put option pricing and martingale forward-variance bounds under affine Heston/Bates and rough volatility dynamics inform `ql-models::vix`.

43. [Zhang & Li, *A General Approach for Parisian Stopping Times under Markov Processes* (2021)](https://arxiv.org/abs/2107.06605) — CTMC stopping-time approximations related to the excursion-clock problem. ql-exotics uses its own lattice/MC approximations, not a demonstrated reproduction of this method.

44. **Primal Dual Optimal Stopping Signatures 2023** — Rogers (2002) and Andersen–Broadie (2004) Doob–Meyer martingale duality and simultaneous primal lower / dual upper bounds $[L_0, U_0]$ for Bermudan and American options inform `ql-mc::andersen_broadie` (`AndersenBroadieBounds`, `andersen_broadie_primal_dual_bounds`).

45. **Silotto Scaringi Bianchetti 2021 XVA Model Risk MPoR** — Andersen, Pykhtin & Sokol (2017) Margin Period of Risk (`MPoR`) lookback variation margin lag and unpaid contractual trade cashflow spikes inform `ql-xva::metrics` (`MporCollateralSpec`, `compute_mpor_xva`, `price_contingent_cds`).

46. **Ledoit Wolf 2012 Nonlinear Shrinkage Covariance Matrices** — Ledoit & Wolf (2004, 2012) optimal finite-sample Frobenius covariance shrinkage (`ledoit_wolf_shrinkage`) and Goldfarb–Iyengar (2003) robust ellipsoidal Markowitz portfolio optimization (`try_robust_markowitz_weights`) inform `ql-portfolio::allocation`.

## Reference repositories

| Repository | Role in ql-rs design |
|---|---|
| `repos/QuantLib` | Canonical C++ contracts, conventions, analytic engines, and regression references. |
| `repos/RustQuant` | Comparative Rust audit and identification of completeness gaps. |
| `repos/quantsupport` | Unified scalar traits, AAD tape, scripting, and immutable stores. |
| `repos/rateslib` | Manifold-shared Dual/Dual2 and global multi-curve IFT patterns. |
| `repos/stochastic-rs` | SIMD/GPU stochastic-process and PDE patterns. |
| `repos/OptionStratLib` | Rust option analytics and risk API comparisons. |
| `repos/volsurf` | Volatility surface conventions and arbitrage checks. |
| `repos/implied-vol` | Robust Jäckel-style implied-volatility inversion. |
| `repos/CompFinance` | Savine block-arena AAD and path checkpointing. |
| `repos/Scripting` | Flat opcode compilation and Fuzzy AAD payoff evaluation. |

## Classic analytical references

The engines also follow Black (1976), Heston (1993), Merton (1976), Kou (2002), Madan–Carr–Chang (1998), Carr–Geman–Madan–Yor (2002), Fang–Oosterlee (2008), Barone-Adesi–Whaley (1987), Bjerksund–Stensland (1993, 2002), Ju–Zhong (1999), Reiner–Rubinstein (1991), Broadie–Glasserman–Kou (1997), Ikeda–Kunitomo (1992), Geske (1979), Rubinstein (1991), Stulz (1982), Zhang (1995), Levy (1992), Longstaff (1990), Drezner (1978), Genz (2004), Turnbull–Wakeman (1991), Demeterfi–Derman–Kamal–Zou (1999), Goldman–Sosin–Gatto (1979), Conze–Viswanathan (1991), Margrabe (1978), Kirk (1995), Li–Deng–Zhou (2008), Schwartz–Smith (2000), Tsiveriotis–Fernandes (1998), Vasicek (2002), Andersen–Sidenius–Basu (2003), Castagna–Mercurio (2007), Brigo–Mercurio (2006), Lyashenko–Mercurio (2019), Willems (2020), He–Litterman (1999), Bruder–Roncalli (2012), Spinu (2013), Rockafellar–Uryasev (2000), Acerbi–Tasche (2002), and ISDA SIMM methodology.

## Additional simulation and allocation references

- [Kalicanin Dimitrov, Malyarenko, Dimitrov & Ni, *Almost-Exact Simulation Scheme for Heston-type Models: Bermudan and American Option Pricing* (submitted December 2025)](https://arxiv.org/abs/2601.00815). This is the identity of the local file labelled as Goutte/double-Heston; it does not establish the provenance of the workspace's Double Heston COS engine.
- [Cotton, *Schur Complementary Allocation: A Unification of Hierarchical Risk Parity and Minimum Variance Portfolios* (2024)](https://arxiv.org/abs/2411.05807). Related allocation literature, not evidence for a finance paper at arXiv 2609.11718.

## Optional local-library provenance cautions

The following filenames do not identify the documents they contain. They are
local-only assets; the bibliography above uses primary references instead.
No local file needs to be renamed, downloaded or removed to build the workspace.

| Local lookup label | Document identity / limitation |
|---|---|
| `26_Brigo_Capponi_2010_Credit_Default_Swaps_Hazard_Rate_Calibration.pdf` | Hetényi, rigid-rotor mean-field theory (arXiv 0911.3780); unrelated to CDS. |
| `44_Jacquier_et_al_2024_Deep_Calibration_Rough_Vol.pdf` | Sánchez-Jiménez et al., structured-light precision in oil paintings; unrelated to volatility calibration. |
| `63_General_Approach_Parisian_Stopping_Times_Markov_Processes_2021.pdf` | van den Eijnden et al., neutron-star X-ray binary radio census (arXiv 2107.05286); unrelated to Parisian pricing. |
| `haentjens_inthout_2011_heston_hull_white_pde.pdf` | Sonnenfeld et al., dark-matter contraction / Salpeter IMF (arXiv 1111.4215); use the Haentjens–in ’t Hout primary reference above. |
| `schur_bridge_nested_clustered_optimization_2026.pdf` | Mao & Zhou, regular Landsberg metrics (arXiv 2609.11718); unrelated to portfolio allocation. |
| `17_Junike_Pankrashkin_2022_Precise_COS_Truncation_Range.pdf` | Le Floc’h (arXiv 2005.13248), not Junike–Pankrashkin. |
| `19_Huge_Savine_2025_Differential_ML_With_A_Difference.pdf` | Glasserman & Karmarkar (arXiv 2512.05301), not Huge–Savine. |
| `59_Tasche_2018_Capital_Allocation_FRTB_Expected_Shortfall.pdf` | Li & Xing (arXiv 1801.07358), not Tasche. |
| `goutte_2026_double_heston_simulation_option_pricing.pdf` | Kalicanin Dimitrov et al. (arXiv 2601.00815), not Goutte. |
