# ql-rs

A 24-crate Rust quantitative-finance workspace with scalar-generic pricing (`f64`,
SIMD, forward `Dual`/`Dual2`, reverse `ArenaTape`), implicit-differentiation (`IFT`)
calibration, PDE/COS/FFT/Monte Carlo engines, Chinese convertible and exchangeable
bond (`ccb`) analytics, counterparty and regulatory capital engines, branch-and-bound
portfolio optimization, a terminal desk workstation, and a 210-suite benchmark harness.

## Scope

- **Core pricing and calibration:** simultaneous/cyclic `MultiCurveSystem`
  (`GlobalBootstrap`) and chained composite B-spline / meeting-step / turn-window
  multi-curve calibration with `Dual2` quote Hessians, global IBOR/RFR/BMA index
  presets, Hagan–West `ConvexMonotoneInterpolator`, composable spreaded / composite /
  spliced / implied / quanto / Smith–Wilson yield adapters, convexity-adjusted
  `DatedOvernightFutureRateHelper` (CME 1M/3M SOFR), `TimeBasket` pillar bucketing,
  and FX swap, constant-notional fixed-vs-floating XCCY, and `FxReset` discounting
  (`Dual2` IFT Cross-Gamma); 1D/2D interpolators, adaptive quadratures/ODEs, root
  solvers with IFT, derivative-free/quasi-Newton/global optimizers, and copulas;
  seeded random-feature ridge surrogates; settlement-aware fixed, floating-rate,
  CMS-rate, callable/OAS (`TreeCallableFixedRateBondEngine`,
  `BlackCallableFixedRateBondEngine`, `NumericLgmCallableBondEngine` with IFT
  `solve_implied_bond_spread`), multi-issuer bond baskets (`DatedBondBasket`),
  convertible, catastrophe (`BetaCatRisk`),
  CPI-linked (`DatedCpiBondCurveHelper`), issuer-risky FRP, and European bond /
  bond-future options (`DatedBondOption`, `DatedBondFutureOption`), `DatedBondTrs`
  and `DatedBondRepo` (accrual & discounting), nonlinear fitted bond curves
  (NSS/splines/polynomials with `Dual2` optimality IFT), dated bond forwards,
  compounded-fixed OIS, domestic IBOR/OIS/funding basis,
  zero-coupon/multi-reset/sub-period/arithmetic-OIS (`DatedAverageOis` with lock-out
  and LGM1F convexity)/weekly-reset BMA (`DatedFixedBmaSwap`) swaps, Brazilian `BrlCdiSwap`,
  `DeliverableSwapFuture` (with LGM1F daily-margining convexity), `DatedFlexiSwap`
  and `DatedBalanceGuaranteedSwap`, bilateral `CvaSwap`
  (`CounterpartyAdjSwapEngine`), equity total-return swaps, perpetual futures, and
  Z-spread analytics; dated risky asset swaps, `RiskParticipationAgreement` /
  `TreasuryLockRpa`, `CreditLinkedSwap`, `DatedCboSpec` tranche waterfalls,
  `CreditRisk+` / saddlepoint portfolio loss, dated ISDA, `MidPoint` / `Integral`
  forward-starting CDS, `DatedIndexCds` (with homogeneous hazard-multiplier basis
  calibration), FEP `DatedIndexCdsOption`, constituent CS01/JTD decomposition
  (`decompose_credit_index_sensitivities`), multi-trait `PiecewiseDefaultCurve`
  calibration, and Nth-to-default baskets; 1F `DatedGsrModel`, `IrLgm1fParametrization`, and
  `DatedMarkovFunctional`, `DatedMultiLegOption` (`LgmConvolutionSolver` &
  `LgmFdSolver`), 1F LGM Bermudan knock-out swaps (`DatedKnockOutSwap`),
  smile-adjusted Ibor/swaption rate digitals (`DatedRateDigitalOption`,
  `RateDigitalCallSpreadEngine`), `Gaussian1d` cap/floor and Jamshidian swaptions,
  nonstandard/float-float/Hagan irregular swaptions, European/SABR-cube and
  HW1F-memory/G2++ tree and 1D/2D FD (`FdHullWhiteSwaptionEngine`,
  `FdG2SwaptionEngine`) Bermudan/American swaptions, adapted multi-notice physical
  Treasury forward delivery, discrete-tenor forward, constant-maturity and co-terminal
  swap market models with changing numeraires, joint fine-caplet/coarse-swaption
  calibration, portfolio pathwise risk, and callable-swap exercise with held-out
  regression and nested dual bounds, tenor-basis optionlet/CMS strippers, and
  digital/range-accrual/quanto/CMS-spread/`DurationAdjustedCmsCoupon` (TSR)/stripped/sticky-ratchet
  coupons; seasonal ZCIIS/YoY/CPI curves, quarterly/monthly indices,
  `CpiCapFloorTermVolSurface`, 1F Dodgson–Kainth (`DodgsonKainthModel`),
  forward-starting `DatedForwardCpiCapFloor`, `DatedCpiLeg`, and YoY optionlet
  strippers; multi-currency `CrossAssetModel` (`CrossAssetStepPropagator`,
  Jarrow–Yildirim 2F inflation `InfJyComponent`, shifted CIR++ credit
  `CrCirppComponent`, `ProjectedCrossAssetModel`, state-conditional implied term
  structures `CrossAssetImpliedTermStructures` / `CamImpliedYieldCurve` /
  `CamImpliedSwaptionVol` / `CamImpliedFxVol` / `CamImpliedEqVol`,
  `AnalyticCcLgmFxOptionEngine`, `CcLgmFxOptionVegaParConverter`, and
  native/composite/quanto `AnalyticCrossAssetLgmEqEngine`); Andersen–Buffum
  `DefaultableEquityJumpDiffusion` (`DEJD`) backward PDE, forward Fokker–Planck,
  and IFT calibration; Andreasen–Huge local/implied volatility
  calibration, Kahale, HKLW no-arbitrage SABR, KLS shifted-SABR PDE density
  (`KlsSabrPdeDensity`), Carr–Madan static-arbitrage slice/surface diagnostics
  (`CarrMadanMarginalProbability`, `CarrMadanSurface`), put–call-parity
  Call/Put option surface stripping (`OptionSurfaceStripper`,
  `StrippedVolSurface`), bounded-support call quote repair and two-expiry
  martingale price bounds with executable hedges, ABCD, SVI/eSSVI/SABR/ZABR,
  and diamond-forest volatility surfaces with magic-strike swaps; ISO
  currency/rounding/`Money` ledger, MtM FX-resetting cross-currency swaps and
  AD-IFT foreign-curve bootstrapping (`DatedMtmResetXccyBasisSwap`,
  `DatedMtmResetXccyFixFloatSwap`, `MtmResetXccyBasisHelper`), FX sticky-delta
  and `SabrFxDeltaSmileSection` surfaces, calendar/event `FxVolTimeWeighting`,
  simultaneous/sequential FX KIKO/KOKI barriers (`DatedFxKikoBarrierOption`),
  and Vanna–Volga single/double barriers; physical energy swaps,
  seasoned Turnbull–Wakeman/MC/Cardano APOs (`DatedCommodityApo`), APO
  volatility surfaces (`CommodityApoSurface`), regional/grade basis and
  sequential average-basis forward curves (`CommodityBasisPriceCurve`,
  `CommodityAverageBasisPriceCurve`), calendar and
  cross-commodity spread options (`DatedCommoditySpreadOption`), Schwartz-1F
  Jamshidian swaptions (`DatedCommoditySwaption`), heat-rate/density spread strips,
  3D Kluge–ExtOU spark-spread PIDE, Kluge/Geman–Roncoroni spiky power models, and
  VPP/swing/storage FD/DP engines; small-$\sigma_v$ Heston, PTD-Heston, `AnalyticH1HW` /
  `McHestonHullWhiteEngine`, `BatesDoubleExp` / `BatesDetJump`, Double-Heston AES,
  `HestonSlvMcModel` particle SLV, 1-/2-unfinished sampled Heston nonlinear variance
  options, `DatedPairwiseVarianceSwap` / `DispersionSwapSpec`,
  `DatedOutperformanceOption`, Heston forward-start options, locally and globally
  clipped cliquets and discrete fixed- and floating-strike geometric and arithmetic
  Asians with dated fixings, CEV/GJR-GARCH/CLV/CIR/Extended-CIR/Generalized-HW models, optimal-contour and Junike-certified COS, 4-factor PDV joint SPX/VIX, Riesz
  B-spline Lévy `PROJ`/`BPROJ`/`APROJ`/`CTMC-PROJ`, explicit Cheyette / randomized
  Hull–White / affine RFR rates, heterogeneous factor-copula bespoke CDOs and
  arbitrage-free `ETL` surfaces, Andersen–Lake `QD+`/`QD-FP` American, Suo–Wang /
  Ikeda–Kunitomo / Perturbative / Binary / Quanto / Hart–Ross soft / Heynen–Kat
  partial-time / two-asset barriers, dated full and partial-time lookbacks,
  Bjerksund–Stensland / Operator-Splitting / Pearson / Gaussian-Copula spread engines,
  Piecewise-Uniform CTMC Parisian, dated accumulators/decumulators
  (`DatedAccumulator`) and 2D Markov/MC target redemption forwards (`DatedTarf`),
  worst-of basket performance swaps (`DatedWorstOfBasketSwap`), single- and
  multi-date strike-resettable options (`DatedStrikeResettableOption`), forward
  volatility agreements (`DatedForwardVolatilityAgreement`), discrete
  auto-delta-hedged European P&L attribution (`AnalyticAutoDeltaHedgedOptionEngine`),
  dated compound/chooser/holder- and writer-extensible equity decisions,
  forward-start and quanto-forward vanilla options, Choi adaptive arithmetic basket/Asian quadrature, 1D/2D `FdBlackScholesBarrierEngine`
  (`FdmPointHistoryCondition` discrete-dividend knock-in) / `FdHestonBarrierEngine` /
  `FdBlackScholesAsianEngine` / PCA `FdNdimBlackScholesVanillaEngine` / Večer Asian PDE,
  Fokker–Planck RND and Heston-SLV / Bates / SABR / 2D TR-BDF2/ADI finite differences,
  Sobol/Halton/Faure/Burley/collocation/Ziggurat MC and path-signature / out-of-sample
  LSMC optimal stopping, three-factor Heston–Hull–White ADI with fixed dividends and
  exercise, Likelihood-Ratio / Malliavin discontinuous DML, and structured fixed income
  including `CocoCat` bonds.
- **Chinese convertible and exchangeable bonds (`ccb`):** immutable SSE/SZSE contract and
  calendar resolution, Tsiveriotis–Fernandes / CRR trees, AFV PDE, LSMC, continuous-time
  jump/VWAP-reset/halt-queue/price-cage PIDE and panel IFT calibration, multi-venue
  price-limit regimes (`MainBoard`, `ChiNextStar`, `BSE ±30%`, `RiskWarningST ±5%`,
  `DelistedNeeq`) with `20`-day Parisian delisting cascades, SZSE Guideline No. 15
  lockup/repurchase `Fen` accounting, post-2024 securities-lending nonlinear HJB-PIDE,
  bondholder governance (cliff locks, M&A compensation, A-H Connect, buybacks, CSRC
  Orders 180 and 219), and statutory restructuring / insolvency (EBL reorganization, EB
  trust margin, substantive consolidation, capital-reserve conversion, SPC 2022).
- **Counterparty risk, regulatory capital, and portfolio optimization:** bilateral XVA,
  multi-currency `CrossAssetAmcCubeEngine` (2-pass out-of-sample LSMC under the
  domestic `LGM1F` numeraire across swaps, XCCY/`FxReset`, ZCIIS, Bermudans, FX
  TARFs, and Savine DSL scripts with static outward-rounded fuzzy-domain passes),
  reverse-mode AAD computation-graph XVA (`CgXvaEngine`), pathwise CSA collateral
  account simulation and Pykhtin–Rosen Euler netting-set XVA allocation, two-stage
  ridge regression and parametric Delta-Gamma-Normal VaR Dynamic Initial Margin
  (`RegressionDimCalculator`, `DynamicDeltaVarDimCalculator`) and pathwise
  ISDA SIMM Dynamic Initial Margin with MVA (`PathwiseDynamicSimmCalculator`),
  deterministic SA-CCR/SA-CVA CRIF generation (`SaCcrSaCvaCrifGenerator`),
  lognormal wrong-way CVA for a single horizon or a dated exposure profile,
  stochastic-credit XVA and unilateral CVA bounds with optional
  scenario trees (`DynamicCreditXvaCalculator`), weighted entropic value-at-risk
  allocation with per-scenario return shocks (`solve_wdro_evar`), multi-rating
  Gaussian-copula credit migration (`CreditMigrationCalculator`),
  Standardized Market Risk Capital (`SmrcCapitalCalculator`), multi-state
  credit-rating NPV and discrete migration risk aggregation
  (`MultiStateNpvAggregator`, `MultiStatePortfolioCube`),
  explicit backward Anticipated BSDE (`ABSDE`) coupled `CA + KVA` with twin-MC $L^2$
  error certificates, CRIF ISDA SIMM `v2.6`–`v2.8` and BCBS-IOSCO IM Schedule
  (`try_evaluate_crif_simm_portfolio`, `try_evaluate_im_schedule`), dynamic pathwise
  6-class SIMM `MVA` (`ZeroToParJacobian`), CRR Art. 105 `AVA`, `SA-CCR`, `BA-CVA`,
  `SA-CVA`, `FRTB-SbM + RRAO + MAR22 DRC`, Basel `CRE40–44` / `MAR21–22`
  securitization and `CTP` `SbM + DRC`, Basel `MAR30–33` `FRTB-IMA` (`IMCC`, `RFET`,
  `NMRF SES`, `PLAT`, single-pass DAG Clarke subdifferential attribution, stratified
  Shapley allocation, selective interval `ES`), and `CRE54` / NFRA `QCCP` capital,
  paired with `PortfolioDag`, multi-currency `MultiCurvePortfolioDag` (`Dual2`
  Cross-Gamma) caching, `ZeroToParConverter`, EWMA-scaled
  `HistoricalScenarioGenerator`, linearized and exact nonlinear re-bootstrapped
  `ParStressScenarioConverter`, `Dual2` full-reval vs Taylor `PnlExplainEngine`,
  Basel traffic-light / Kupiec / Christoffersen / Acerbi–Szekely
  `MarketRiskBacktester`, joint VaR/ES scoring (`try_fz0_score`), empirical
  ES Murphy diagrams and nested VaR allocation,
  nonlinear spectral shrinkage (`QIS`/`LIS`/`GIS`/`ANS`),
  Schur-complement `HMV` / Vecchia knot `NCO` / multi-period convex allocation,
  Volterra propagator / multi-asset Obizhaeva–Wang / spectral `GLFT` execution, and
  outward-rounded interval branch-and-bound (`BnB`) co-optimizing `SA-CCR`, `SA-CVA`,
  `FRTB-SA`, `FRTB-CTP`, `FRTB-IMA`, and `QCCP` capital with `Dual2` quote sensitivities.
- **Climate and credit analytics:** Basel RMA60 physical/transition stress proxies,
  voluntary climate-disclosure financed-emissions and risk indicators, CRE20
  standardised credit-risk RWA with ratings and residential LTV bands, and CRE22
  simple/comprehensive collateral and guarantee substitution.
- **Workstation and benchmarks:** `ql-terminal` renders a 153-tab Braille/ANSI risk
  workstation and live regulatory, cross-asset, and institutional risk panels
  (`FrtbQccpWorkstation`, `FrtbDrcWorkstation`, `FrtbCtpImaWorkstation`,
  `CrossAssetXvaWorkstation`, `InstitutionalOreaDesk` Tab `#151`,
  `CrossAssetDimTarfDesk` Tab `#152`, and
  `TabId::CamImpliedDynamicSimmMtmXccyLgmCallableDesk` Tab `#153`);
  `ql-benches` runs 210 canonical statistical timing and numerical-parity suites
  plus 20 extended parity suites (`extended_parity_suite_registry`).

## Build, test and run

Use the toolchain in [rust-toolchain.toml](rust-toolchain.toml), Python 3.11+ and
Git. Clone the two Cargo path dependencies at the revisions in
[local_dependencies.toml](scripts/local_dependencies.toml):

```sh
bash scripts/restore_local_dependencies.sh
cargo test --workspace --locked
cargo run -p ql-terminal --release --locked -- --frames 1 --plain
```

Restoration leaves existing directories untouched, including local edits and
incomplete clones. Adjust those manually when needed. `books/`, `papers/` and
other reference checkouts are optional research assets, not build inputs.

For a focused development cycle, use `cargo test -p <crate> --locked`.
The examples compare fitted and bid–ask bounds for a forward-start call,
price Asian and digital calls with multilevel Monte Carlo, and use observed
inner draw counts to plan nested simulations. The nested example covers both
adaptive error targeting and fixed-level estimation with a separate pilot.
It compares estimated work with a hard draw limit and reports a sampling
error bound for bounded corrections. The five-sigma digital compares Gaussian
shifts, reflected pairs and conditional pricing at equal payoff counts;
dated paths also support Gaussian mixture proposals, including
deterministic-count stratified mixture sampling, and intra-cell continuous
Brownian-bridge one-sided and two-sided corridor barrier survival and hitting
probabilities (`EquityPathScenario::log_barrier_probabilities`,
`EquityPathScenario::double_log_barrier_probabilities`,
`EquityBarrierDirection`, `BridgeBarrierProbabilities`) under
`DatedGaussianTilt` and `DatedGaussianMixture` (`continuous_barrier_rare`,
`double_barrier_corridor`). The straddle tail example
uses a quadratic-tilt proposal for full portfolio repricing alongside the
quadratic proxy, the collar tail example compares single, defensive and
two-wing mixed-covariance quadratic-tilt mixtures, and the dispersion tail
example extends saddlepoint tilts and defensive mixtures to indefinite
multi-factor delta-gamma losses (`MultiFactorQuadraticLossSpec`,
`MultiFactorQuadraticTilt`, `MultiFactorQuadraticMixture`), alongside
cancellation-free Lugannani–Rice saddlepoint tail probabilities
(`lugannani_rice_tail_probability`) and importance-weighted Value-at-Risk and
Expected Shortfall (`ImportanceTailRiskEstimate`,
`try_estimate_component_var_es`, `try_estimate_shared_var_es`,
`importance_var_es`).

```sh
cargo run --release --locked -p ql-vol --example forward_start_bounds
cargo run --release --locked -p ql-mc --example asian_mlmc
cargo run --release --locked -p ql-mc --example digital_mlmc
cargo run --release --locked -p ql-mc --example nested_mlmc
cargo run --release --locked -p ql-mc --example rare_digital
cargo run --release --locked -p ql-mc --example continuous_barrier_rare
cargo run --release --locked -p ql-mc --example double_barrier_corridor
cargo run --release --locked -p ql-portfolio --example straddle_tail
cargo run --release --locked -p ql-portfolio --example collar_tail
cargo run --release --locked -p ql-portfolio --example dispersion_tail
cargo run --release --locked -p ql-portfolio --example importance_var_es
```

Numerical tests cover identities, boundary/error cases, convergence and
AD/finite-difference comparisons. Restoration tests use temporary local repositories:

```sh
python3 -B -m unittest discover -s scripts -p test_restore_local_dependencies.py
```

## Architecture and numerical scope

- [Architecture and 24-crate map](knowledge_base/05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
- [API failure and compatibility contracts](docs/API_FAILURE_CONTRACTS.md)
- [Numerical methods and assumptions](knowledge_base/04_SOTA_QUANT_COMPUTING_PARADIGMS.md)
- [Cross-domain approximation formulas](docs/ANALYTICAL_APPROXIMATIONS.md)
- [Research navigation and references](knowledge_base/README.md)

Some literature-inspired kernels are simplified proxies. AD agreement tests
differentiation of the implemented function; independent identities and limiting
cases test its mathematical behavior.

## Benchmarks

The [scorecard](crates/ql-benches/BENCHMARK_RESULTS.md) compares Rust baselines
with optimized Rust implementations across 210 suites. See the
[methodology](knowledge_base/07_BENCHMARK_METHODOLOGY_AND_STUDY.md) for workloads
and interpretation.

```sh
# Print measurements without changing the scorecard:
cargo run -p ql-benches --release --locked -- --scale 1
cargo bench -p ql-benches --locked
# Publish a new scorecard explicitly:
cargo run -p ql-benches --release --locked -- --write-report --scale 5
```
