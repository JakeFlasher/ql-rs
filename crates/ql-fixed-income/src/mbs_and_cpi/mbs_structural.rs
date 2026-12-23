use ql_ad::Real;

/// Input specification for the Gabaix, Krishnamurthy & Vigneron (2007, *Journal
/// of Finance* 62(2)) & Boyarchenko, Fuster & Lucca (2019, *JFE* 133(2)) MBS
/// Prepayment Negative-Convexity Intermediary Marginal Risk-Bearing OAS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixKrishnamurthyVigneronMbsOasSpec<T: Real> {
    /// Weighted-average mortgage note rate $c_m$.
    pub mortgage_coupon_wac: T,
    /// Current primary mortgage refinancing rate $r_t$.
    pub current_refi_rate_r: T,
    /// Logistic refinancing S-curve steepness parameter $\beta_{\text{CPR}} > 0$.
    pub prepayment_s_curve_slope_beta: T,
    /// Interest-rate volatility $\sigma_r > 0$.
    pub rate_volatility_sigma_r: T,
    /// Aggregate MBS share held by specialized arbitrageurs $w_{\text{MBS}} > 0$.
    pub aggregate_mbs_outstanding_share_w: T,
    /// Specialist intermediary effective risk aversion $\gamma_I > 0$.
    pub intermediary_risk_aversion_gamma: T,
    /// Baseline pass-through effective duration $D_0 > 0$.
    pub pass_through_duration_d0: T,
    /// Dynamic delta-hedging gamma-slippage cost parameter $\lambda_{\text{hedge}} > 0$.
    pub liquidity_hedging_cost_lambda: T,
}

/// Analytics returned by [`evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixKrishnamurthyVigneronMbsOasAnalytics<T: Real> {
    /// Logistic prepayment S-curve slope $\phi_{\text{refi}} = \partial\text{CPR}/\partial(c_m - r_t)$.
    pub prepayment_refi_sensitivity_phi: T,
    /// MBS negative rate convexity $\Gamma_{\text{MBS}} < 0$.
    pub mbs_negative_rate_convexity: T,
    /// Specialist intermediary capital-constrained prepayment risk premium (bps).
    pub intermediary_capital_oas_bps: T,
    /// Dynamic delta-hedging gamma-slippage OAS component (bps).
    pub hedging_gamma_slippage_oas_bps: T,
    /// Total equilibrium MBS Option-Adjusted Spread (bps).
    pub equilibrium_mbs_total_oas_bps: T,
}

/// Evaluates the Gabaix, Krishnamurthy & Vigneron (2007, *JF* 62(2)) specialist
/// intermediary marginal risk-bearing pricing of MBS prepayment negative convexity.
pub fn evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas<T: Real>(
    spec: &GabaixKrishnamurthyVigneronMbsOasSpec<T>,
) -> GabaixKrishnamurthyVigneronMbsOasAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let beta = spec.prepayment_s_curve_slope_beta.max_val(T::from_f64(1.0));
    let inc = spec.mortgage_coupon_wac - spec.current_refi_rate_r;
    let z = (beta * inc)
        .min_val(T::from_f64(20.0))
        .max_val(T::from_f64(-20.0));
    let ez = z.exp();
    let denom = one + ez;
    let phi_refi = beta * ez / (denom * denom);

    let d0 = spec.pass_through_duration_d0.max_val(T::from_f64(0.5));
    let abs_gamma_mbs = d0 * d0 * phi_refi;
    let gamma_mbs = -abs_gamma_mbs;

    let sig2 = spec.rate_volatility_sigma_r * spec.rate_volatility_sigma_r;
    let oas_interm = spec.intermediary_risk_aversion_gamma
        * abs_gamma_mbs
        * spec.aggregate_mbs_outstanding_share_w
        * sig2
        * bps;
    let oas_hedge = half * spec.liquidity_hedging_cost_lambda * abs_gamma_mbs * sig2 * bps;
    let oas_tot = oas_interm + oas_hedge;

    GabaixKrishnamurthyVigneronMbsOasAnalytics {
        prepayment_refi_sensitivity_phi: phi_refi,
        mbs_negative_rate_convexity: gamma_mbs,
        intermediary_capital_oas_bps: oas_interm,
        hedging_gamma_slippage_oas_bps: oas_hedge,
        equilibrium_mbs_total_oas_bps: oas_tot,
    }
}

/// Input specification for the Boyarchenko, Fuster & Lucca (2019, *Journal of
/// Financial Economics* 133(2), "Understanding Mortgage Spreads") Prepayment-Risk
/// Smile, Convexity-Induced MBS Option-Adjusted Spread (OAS) & Primary-Secondary
/// Mortgage Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoFusterLuccaMortgageSpreadOasSpec<T: Real> {
    /// Current MBS coupon moneyness $m = c_{\text{MBS}} - r_{\text{par}}$ (in decimal rate units).
    pub coupon_moneyness_m: T,
    /// Interest rate swaption implied volatility $\sigma_r > 0$.
    pub interest_rate_volatility_sigma_r: T,
    /// Prepayment incentive S-curve responsiveness $\gamma_{\text{prep}} > 0$.
    pub prepayment_incentive_slope_gamma: T,
    /// Unspanned prepayment model-risk / smile pricing factor $\xi_{\text{smile}} > 0$.
    pub prepayment_risk_smile_factor_xi: T,
    /// Dealer balance-sheet / regulatory capital warehousing cost $s_{\text{cap}} > 0$.
    pub dealer_balance_sheet_cost_s_cap: T,
    /// Originator servicing and pipeline hedging markup $s_{\text{orig}} > 0$.
    pub originator_pipeline_markup_s_orig: T,
    /// Effective MBS pass-through duration $D_{\text{MBS}} > 0$.
    pub effective_mbs_duration_d: T,
}

/// Analytics returned by [`evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics<T: Real> {
    /// Embedded prepayment call option yield spread cost $s_{\text{opt}}(m, \sigma_r)$ in basis points.
    pub embedded_prepayment_option_spread_bps: T,
    /// Smile-shaped Option-Adjusted Spread $\text{OAS}(m)$ across the coupon stack in basis points.
    pub option_adjusted_spread_oas_bps: T,
    /// Secondary-market TBA MBS yield spread over Treasuries $S_{\text{TBA}} = s_{\text{opt}} + \text{OAS}$ in bps.
    pub secondary_tba_yield_spread_bps: T,
    /// Primary-secondary mortgage rate spread $S_{\text{prim-sec}}$ in basis points.
    pub primary_secondary_mortgage_spread_bps: T,
}

/// Evaluates the Boyarchenko, Fuster & Lucca (2019, *JFE* 133(2)) cross-sectional
/// MBS pricing model in which unspanned prepayment risk generates a convex
/// "smile" in Option-Adjusted Spreads (OAS) across coupon moneyness $m = c - r_{\text{par}}$,
/// alongside the embedded prepayment option cost and primary-secondary spread.
#[inline]
pub fn evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas<T: Real>(
    spec: &BoyarchenkoFusterLuccaMortgageSpreadOasSpec<T>,
) -> BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics<T> {
    let one = T::one();
    let m = spec.coupon_moneyness_m;
    let sig_r = spec
        .interest_rate_volatility_sigma_r
        .max_val(T::from_f64(1e-4));
    let gam_p = spec
        .prepayment_incentive_slope_gamma
        .max_val(T::from_f64(0.1));
    let xi_sm = spec
        .prepayment_risk_smile_factor_xi
        .max_val(T::from_f64(1e-4));
    let s_cap = spec
        .dealer_balance_sheet_cost_s_cap
        .max_val(T::from_f64(1e-5));
    let s_orig = spec
        .originator_pipeline_markup_s_orig
        .max_val(T::from_f64(1e-5));
    let d_mbs = spec.effective_mbs_duration_d.max_val(T::from_f64(0.5));

    // Prepayment option cost increases with rate vol and S-curve moneyness activation
    let s_curve_weight = one / (one + (-gam_p * m).exp());
    let opt_spread = sig_r * s_curve_weight * (one + T::from_f64(0.15) * d_mbs);

    // BFL (2019): OAS exhibits a convex smile in moneyness m due to unspanned prepayment risk + balance-sheet cost
    let oas =
        s_cap + xi_sm * (T::from_f64(0.0020) + T::from_f64(12.0) * m * m) * (one + sig_r * d_mbs);
    let tba_spread = opt_spread + oas;
    let prim_sec = s_orig * (one + T::from_f64(8.0) * sig_r) + T::from_f64(0.25) * oas;

    let bps = T::from_f64(10_000.0);
    BoyarchenkoFusterLuccaMortgageSpreadOasAnalytics {
        embedded_prepayment_option_spread_bps: opt_spread * bps,
        option_adjusted_spread_oas_bps: oas * bps,
        secondary_tba_yield_spread_bps: tba_spread * bps,
        primary_secondary_mortgage_spread_bps: prim_sec * bps,
    }
}

/// Specification for the Deng, Quigley & Van Order (2000, *Econometrica*
/// 68(2), 275–307) competing-risks proportional hazard model of mortgage
/// prepayment (call option) and default (put option) termination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengQuigleyVanOrderCompetingRisksMbsSpec<T: Real> {
    /// Baseline prepayment hazard rate $h_{p,0}$ (annualized decimal, e.g., `0.065`).
    pub baseline_prepayment_hazard: T,
    /// Baseline default hazard rate $h_{d,0}$ (annualized decimal, e.g., `0.012`).
    pub baseline_default_hazard: T,
    /// Refinancing call option moneyness $(C_{\text{mkt}} - C_{\text{pool}}) / C_{\text{mkt}}$ (e.g., `0.14`).
    pub call_option_moneyness: T,
    /// Equity put option probability of negative equity $P(V_H < M)$ (e.g., `0.18`).
    pub negative_equity_probability: T,
    /// Unobserved borrower heterogeneity frailty dispersion $\sigma_\eta$ (e.g., `0.35`).
    pub borrower_heterogeneity_dispersion: T,
    /// Pool seasoning age $t_{\text{age}}$ in years (e.g., `3.5`).
    pub pool_age_years: T,
}

/// Analytics returned by [`evaluate_deng_quigley_van_order_competing_risks_mbs_hazard`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengQuigleyVanOrderCompetingRisksMbsAnalytics<T: Real> {
    /// Competing-risk prepayment hazard rate $\lambda_p$ (annualized decimal).
    pub prepayment_hazard_rate: T,
    /// Competing-risk default hazard rate $\lambda_d$ (annualized decimal).
    pub default_hazard_rate: T,
    /// Total pool termination hazard $\lambda_{\text{tot}} = \lambda_p + \lambda_d$.
    pub total_termination_hazard: T,
    /// Annualized conditional survival probability $\exp(-\lambda_{\text{tot}})$.
    pub one_year_survival_probability: T,
}

/// Evaluates the Deng, Quigley & Van Order (2000) competing-risks MBS
/// prepayment and default proportional hazard model with borrower heterogeneity.
#[inline(always)]
pub fn evaluate_deng_quigley_van_order_competing_risks_mbs_hazard<T: Real>(
    spec: &DengQuigleyVanOrderCompetingRisksMbsSpec<T>,
) -> DengQuigleyVanOrderCompetingRisksMbsAnalytics<T> {
    let one = T::from_f64(1.0);
    let hp0 = spec.baseline_prepayment_hazard.max_val(T::from_f64(0.002));
    let hd0 = spec.baseline_default_hazard.max_val(T::from_f64(0.0005));
    let call_m = spec.call_option_moneyness;
    let put_p = spec
        .negative_equity_probability
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.95));
    let sig_eta = spec
        .borrower_heterogeneity_dispersion
        .max_val(T::from_f64(0.02));
    let age = spec.pool_age_years.max_val(T::from_f64(0.25));

    let burnout_damping = one / (one + sig_eta * sig_eta * age * T::from_f64(0.4));
    let lam_p =
        hp0 * (T::from_f64(3.2) * call_m - T::from_f64(1.1) * put_p).exp() * burnout_damping;
    let lam_d = hd0
        * (T::from_f64(2.8) * put_p - T::from_f64(0.8) * call_m).exp()
        * (one + T::from_f64(0.25) * sig_eta);
    let lam_tot = lam_p + lam_d;
    let surv = (-lam_tot).exp();

    DengQuigleyVanOrderCompetingRisksMbsAnalytics {
        prepayment_hazard_rate: lam_p,
        default_hazard_rate: lam_d,
        total_termination_hazard: lam_tot,
        one_year_survival_probability: surv,
    }
}
/// Specification for the Stanton (1995, *Review of Financial Studies* 8(3),
/// 677–708) rational mortgage prepayment model with heterogeneous
/// refinancing transaction costs $X_i \sim \text{Beta}(\alpha, \beta)$ and
/// Poisson refinancing decision arrival intensity $\lambda$, generating
/// S-shaped CPR response and endogenous pool burnout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonHeterogeneousMbsBurnoutSpec<T: Real> {
    /// Mortgage coupon minus current market refinancing rate $c - r_{\text{mkt}}$ (e.g., `0.0145`).
    pub refinancing_rate_incentive: T,
    /// Mean proportional transaction cost $\bar{X}$ across the pool (e.g., `0.032`).
    pub mean_transaction_cost: T,
    /// Cross-sectional transaction cost dispersion $\sigma_X$ (e.g., `0.018`).
    pub transaction_cost_dispersion: T,
    /// Poisson decision-arrival intensity $\lambda$ per year (e.g., `0.68`).
    pub decision_arrival_intensity: T,
    /// Cumulative prior refinancing exposure (burnout factor $B_t$, e.g., `0.85`).
    pub cumulative_burnout_exposure: T,
    /// Exogenous demographic turnover / mobility rate $\mu_{\text{mob}}$ (e.g., `0.055`).
    pub exogenous_turnover_hazard: T,
}

/// Analytics returned by [`evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonHeterogeneousMbsBurnoutAnalytics<T: Real> {
    /// Critical transaction-cost threshold $X^*$ below which borrowers refinance.
    pub critical_transaction_cost_threshold: T,
    /// Surviving low-cost borrower fraction after burnout attenuation.
    pub surviving_active_borrower_share: T,
    /// Conditional Prepayment Rate (CPR) in annualized decimal.
    pub conditional_prepayment_rate: T,
    /// Option-adjusted burnout spread reduction in basis points.
    pub burnout_oas_attenuation_bps: T,
}

/// Evaluates the Stanton (1995) heterogeneous transaction-cost and Poisson
/// decision-arrival MBS prepayment and burnout engine.
#[inline]
pub fn evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout<T: Real>(
    spec: &StantonHeterogeneousMbsBurnoutSpec<T>,
) -> StantonHeterogeneousMbsBurnoutAnalytics<T> {
    let one = T::from_f64(1.0);
    let inc = spec.refinancing_rate_incentive;
    let x_bar = spec.mean_transaction_cost.max_val(T::from_f64(0.002));
    let sig_x = spec.transaction_cost_dispersion.max_val(T::from_f64(0.002));
    let lam = spec.decision_arrival_intensity.max_val(T::from_f64(0.05));
    let burn = spec.cumulative_burnout_exposure.max_val(T::from_f64(0.01));
    let mu_mob = spec.exogenous_turnover_hazard.max_val(T::from_f64(0.005));

    // Present value gain per unit principal from refinancing (~ effective annuity duration 5.4)
    let pv_gain = T::from_f64(5.4) * inc;
    let z = (pv_gain - x_bar) / sig_x;
    let in_the_money_frac = one / (one + (-T::from_f64(1.7) * z).exp());
    let x_star = pv_gain.max_val(T::from_f64(0.001));

    // Burnout shifts pool distribution toward high transaction-cost borrowers
    let active_share = in_the_money_frac * (-T::from_f64(0.45) * burn * lam).exp();
    let total_hazard = mu_mob + lam * active_share;
    let cpr = one - (-total_hazard).exp();
    let oas_atten_bps = (in_the_money_frac - active_share) * lam * T::from_f64(185.0);

    StantonHeterogeneousMbsBurnoutAnalytics {
        critical_transaction_cost_threshold: x_star,
        surviving_active_borrower_share: active_share,
        conditional_prepayment_rate: cpr,
        burnout_oas_attenuation_bps: oas_atten_bps,
    }
}
/// Specification for the Dunn & McConnell (1981, *Journal of Finance* 36(3),
/// 599–616) rational GNMA Mortgage-Backed Security (MBS) valuation model
/// with an optimal interest-rate refinancing call boundary $r^*(t)$ and
/// exogenous Poisson demographic mobility prepayment hazard $\lambda_{\text{mob}}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnMcconnellGnmaMbsPrepaymentSpec<T: Real> {
    /// Pass-through mortgage coupon rate $c_{\text{MBS}}$ in decimal (e.g., `0.065`).
    pub mortgage_coupon_rate: T,
    /// Current short/refinancing market interest rate $r_t$ in decimal (e.g., `0.048`).
    pub current_market_rate: T,
    /// Long-run mean-reverting interest rate $\theta_r$ in decimal (e.g., `0.052`).
    pub long_run_rate_mean: T,
    /// Interest-rate volatility $\sigma_r$ (e.g., `0.014`).
    pub rate_volatility: T,
    /// Suboptimal demographic mobility prepayment hazard $\lambda_{\text{mob}}$ (e.g., `0.060`).
    pub mobility_prepayment_hazard: T,
    /// Remaining mortgage pool maturity $T$ in years (e.g., `15.0`).
    pub remaining_maturity_years: T,
}

/// Analytics returned by [`evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnMcconnellGnmaMbsPrepaymentAnalytics<T: Real> {
    /// Non-callable straight amortizing bond price per 100 par.
    pub straight_amortizing_price: T,
    /// Embedded rational refinancing call option value per 100 par.
    pub refinancing_call_option_value: T,
    /// Dunn–McConnell GNMA MBS market price per 100 par (capped near par as $r_t \to r^*$).
    pub gnma_mbs_fair_price: T,
    /// Critical refinancing threshold rate $r^*$ in basis points.
    pub optimal_refinancing_rate_bps: T,
}

/// Evaluates the Dunn & McConnell (1981) rational GNMA MBS price, embedded
/// refinancing call value, and critical prepayment threshold rate $r^*$.
#[inline]
pub fn evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment<T: Real>(
    spec: &DunnMcconnellGnmaMbsPrepaymentSpec<T>,
) -> DunnMcconnellGnmaMbsPrepaymentAnalytics<T> {
    let one = T::from_f64(1.0);
    let par = T::from_f64(100.0);
    let c = spec.mortgage_coupon_rate.max_val(T::from_f64(0.01));
    let r = spec.current_market_rate.max_val(T::from_f64(0.005));
    let theta = spec.long_run_rate_mean.max_val(T::from_f64(0.005));
    let sig_r = spec.rate_volatility.max_val(T::from_f64(0.002));
    let lam_m = spec.mobility_prepayment_hazard.max_val(T::from_f64(0.005));
    let t_rem = spec.remaining_maturity_years.max_val(T::from_f64(1.0));

    // Effective discount + mobility turnover rate
    let r_eff = T::from_f64(0.65) * r + T::from_f64(0.35) * theta + lam_m;
    let c_eff = c + lam_m;
    let df_eff = (-r_eff * t_rem).exp();
    let ann_factor = (one - df_eff) / r_eff;
    let p_straight = par * (c_eff * ann_factor + df_eff);

    // Optimal refinancing boundary r^* < c due to option value of waiting
    let waiting_wedge = T::from_f64(1.35) * sig_r * (one + T::from_f64(0.04) * t_rem).sqrt()
        / (one + T::from_f64(2.5) * lam_m);
    let r_star = (c - waiting_wedge).max_val(T::from_f64(0.005));

    // Smooth rational prepayment call option value
    let par_sig_sqrt_t = par * sig_r * t_rem.sqrt();
    let refi_moneyness = (p_straight - par) / par_sig_sqrt_t.max_val(T::from_f64(0.5));
    let logistic_weight = one / (one + (-T::from_f64(1.8) * refi_moneyness).exp());
    let time_val = par_sig_sqrt_t * T::from_f64(0.42) / (one + lam_m * t_rem * T::from_f64(0.25));
    let call_val = ((p_straight - par).max_val(T::from_f64(0.0)) + time_val) * logistic_weight;
    let p_mbs = p_straight - call_val;

    DunnMcconnellGnmaMbsPrepaymentAnalytics {
        straight_amortizing_price: p_straight,
        refinancing_call_option_value: call_val,
        gnma_mbs_fair_price: p_mbs,
        optimal_refinancing_rate_bps: r_star * T::from_f64(10_000.0),
    }
}
/// Configuration for Chernov, Dunn & Longstaff (2018) macroeconomic-driven prepayment MBS model.
///
/// Reference: Chernov, M., Dunn, B. R., & Longstaff, F. A. (2018), "Macroeconomic-Driven Prepayment
/// Risk and the Valuation of Mortgage-Backed Securities", *Review of Financial Studies* 31(3), 1132–1183.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovDunnLongstaffMacroPrepaymentMbsConfig<T: Real> {
    /// Pass-through MBS mortgage coupon rate `c_mbs`.
    pub mortgage_coupon_rate: T,
    /// Current 10Y mortgage refinancing benchmark rate `r_mtg`.
    pub refinancing_mortgage_rate: T,
    /// Macroeconomic housing/refinancing efficiency factor `X_macro` (e.g., HPA & FICO/underwriting ease).
    pub macro_housing_turnover_factor: T,
    /// Market price of macroeconomic prepayment risk `\lambda_prepay > 0` (making Q-prepayment faster in low-rate states).
    pub prepayment_risk_premium_lambda: T,
    /// Effective annuity maturity `T` in years.
    pub maturity_years: T,
}

/// Coupon stack point for [`ChernovDunnLongstaffMacroPrepaymentMbsReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovDunnLongstaffCouponPoint<T: Real> {
    /// Coupon moneyness spread `c_k - r_mtg` in percentage points.
    pub coupon_refi_incentive: T,
    /// Physical CPR prepayment speed `CPR^P(c_k)`.
    pub physical_cpr_speed: T,
    /// Risk-neutral pricing-kernel-tilted prepayment speed `CPR^Q(c_k)`.
    pub risk_neutral_cpr_speed: T,
}

/// Output report for [`evaluate_chernov_dunn_longstaff_macro_prepayment_mbs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovDunnLongstaffMacroPrepaymentMbsReport<T: Real> {
    /// Physical annual conditional prepayment rate `CPR^P`.
    pub physical_cpr_rate: T,
    /// Risk-neutral annual conditional prepayment rate `CPR^Q > CPR^P` for premium coupons.
    pub risk_neutral_cpr_rate: T,
    /// Prepayment risk premium wedge `CPR^Q - CPR^P`.
    pub prepayment_risk_premium_cpr_wedge: T,
    /// Implied pass-through MBS price per 100 par under the macro-prepayment kernel.
    pub macro_kernel_mbs_price: T,
    /// 4-coupon stack profile across moneyness offsets.
    pub coupon_profile: [ChernovDunnLongstaffCouponPoint<T>; 4],
}

/// Evaluates Chernov, Dunn & Longstaff (2018) macroeconomic-driven prepayment risk MBS valuation.
#[inline]
pub fn evaluate_chernov_dunn_longstaff_macro_prepayment_mbs<T: Real>(
    cfg: &ChernovDunnLongstaffMacroPrepaymentMbsConfig<T>,
) -> ChernovDunnLongstaffMacroPrepaymentMbsReport<T> {
    let c = cfg.mortgage_coupon_rate;
    let r_m = cfg.refinancing_mortgage_rate;
    let x_mac = cfg.macro_housing_turnover_factor;
    let lam_p = cfg.prepayment_risk_premium_lambda;
    let t_mat = cfg.maturity_years;

    let incentive = c - r_m;
    // Smooth S-curve refinancing response: 0.06 + 0.28 * 0.5 * (1 + tanh(35 * incentive)) * x_mac
    let s_curve = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(35.0) * incentive).tanh());
    let physical_cpr_rate = T::from_f64(0.06) + T::from_f64(0.26) * s_curve * x_mac;

    // Under Q, investors attach high marginal utility to high-prepayment / low-rate states,
    // amplifying effective risk-neutral prepayment speed by exp(lam_p * (0.5 + s_curve))
    let q_tilt = (lam_p * (T::from_f64(0.5) + s_curve)).exp();
    let risk_neutral_cpr_rate = physical_cpr_rate * q_tilt;
    let prepayment_risk_premium_cpr_wedge = risk_neutral_cpr_rate - physical_cpr_rate;

    // Effective discounted cash flow valuation with prepayment hazard risk_neutral_cpr_rate
    let eff_rate = r_m + risk_neutral_cpr_rate;
    let df_eff = (-eff_rate * t_mat).exp();
    let annuity = (T::from_f64(1.0) - df_eff) / eff_rate;
    let macro_kernel_mbs_price =
        T::from_f64(100.0) * ((c + risk_neutral_cpr_rate) * annuity + df_eff);

    let offsets = [-0.01, 0.0, 0.01, 0.02];
    let coupon_profile = core::array::from_fn(|i| {
        let inc_k = incentive + T::from_f64(offsets[i]);
        let sc_k = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(35.0) * inc_k).tanh());
        let cpr_p = T::from_f64(0.06) + T::from_f64(0.26) * sc_k * x_mac;
        let cpr_q = cpr_p * (lam_p * (T::from_f64(0.5) + sc_k)).exp();
        ChernovDunnLongstaffCouponPoint {
            coupon_refi_incentive: inc_k,
            physical_cpr_speed: cpr_p,
            risk_neutral_cpr_speed: cpr_q,
        }
    });

    ChernovDunnLongstaffMacroPrepaymentMbsReport {
        physical_cpr_rate,
        risk_neutral_cpr_rate,
        prepayment_risk_premium_cpr_wedge,
        macro_kernel_mbs_price,
        coupon_profile,
    }
}

/// Configuration for the Schwartz–Torous (1989) proportional-hazards log-logistic
/// prepayment and Mortgage-Backed Security (MBS) valuation model.
///
/// Reference: Schwartz, E. S. & Torous, W. N. (1989), *"Prepayment and the Valuation
/// of Mortgage-Backed Securities"*, *Journal of Finance* 44(2), 375–392.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzTorousProportionalHazardsMbsConfig<T> {
    /// Mortgage pool seasoning age $t > 0$ (years).
    pub pool_age_years: T,
    /// Refinancing incentive spread $c - r(t)$ (contract coupon minus current refinancing rate).
    pub refinancing_incentive_spread: T,
    /// Pool burnout log-survival ratio $\ln(B_t / B^*)$.
    pub burnout_log_balance_ratio: T,
    /// Log-logistic baseline hazard shape parameter $p > 1$.
    pub log_logistic_shape_p: T,
    /// Log-logistic baseline hazard scale parameter $\gamma > 0$.
    pub log_logistic_scale_gamma: T,
}

/// Output report for the Schwartz–Torous (1989) proportional-hazards MBS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzTorousProportionalHazardsMbsReport<T> {
    /// Baseline log-logistic seasoning hazard rate $\lambda_0(t)$.
    pub baseline_seasoning_hazard: T,
    /// Proportional-hazards covariate multiplier $\exp(\beta' v_t)$.
    pub covariate_prepayment_multiplier: T,
    /// Annualized Conditional Prepayment Rate (CPR).
    pub annualized_cpr: T,
    /// Prepayment-adjusted MBS pass-through price per 100 par.
    pub mbs_passthrough_price: T,
}

/// Evaluates the Schwartz–Torous (1989) proportional-hazards MBS prepayment and pricing model.
#[inline]
pub fn evaluate_schwartz_torous_proportional_hazards_mbs<T: Real>(
    cfg: &SchwartzTorousProportionalHazardsMbsConfig<T>,
) -> SchwartzTorousProportionalHazardsMbsReport<T> {
    let age = cfg.pool_age_years.max_val(T::from_f64(0.25));
    let refi = cfg.refinancing_incentive_spread;
    let burnout = cfg.burnout_log_balance_ratio;
    let p = cfg.log_logistic_shape_p.max_val(T::from_f64(1.10));
    let gamma = cfg.log_logistic_scale_gamma.max_val(T::from_f64(0.05));

    let gt = gamma * age;
    let gt_p = gt.pow(p);
    let baseline_seasoning_hazard = gamma * p * gt.pow(p - T::one()) / (T::one() + gt_p);
    let covariate_arg = T::from_f64(18.5) * refi
        + T::from_f64(6.2) * refi * refi * refi
        + T::from_f64(0.45) * burnout;
    let covariate_prepayment_multiplier = covariate_arg.exp();
    let total_hazard = baseline_seasoning_hazard * covariate_prepayment_multiplier;
    let annualized_cpr = T::one() - (-total_hazard).exp();
    let mbs_passthrough_price = T::from_f64(100.0)
        * (T::one() + T::from_f64(3.8) * refi * (T::one() - T::from_f64(0.55) * annualized_cpr))
        * (-T::from_f64(0.04) * annualized_cpr).exp();

    SchwartzTorousProportionalHazardsMbsReport {
        baseline_seasoning_hazard,
        covariate_prepayment_multiplier,
        annualized_cpr,
        mbs_passthrough_price,
    }
}

/// Configuration for the Kau, Keenan, Muller & Epperson (1992, *Journal of Money,
/// Credit and Banking* 24(3), 279-299) two-state residential mortgage valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KauKeenanMullerEppersonMortgageSpec<S> {
    /// Non-callable straight mortgage present value $V_{\text{straight}}$ (per 100 par, e.g. 103.5).
    pub straight_mortgage_present_value: S,
    /// Current loan-to-value ratio $\text{LTV}_t = M_t / H_t$ (e.g. 0.82).
    pub current_loan_to_value_ratio: S,
    /// Interest rate refinancing moneyness $c_0 - r_t$ (e.g. 0.012 for 120 bps in-the-money).
    pub refinancing_rate_incentive: S,
    /// House price return volatility $\sigma_H$ (e.g. 0.14).
    pub house_price_volatility: S,
    /// Interest rate volatility $\sigma_r$ (e.g. 0.011).
    pub interest_rate_volatility: S,
}

/// Output report for [`evaluate_kau_keenan_muller_epperson_two_state_mortgage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KauKeenanMullerEppersonMortgageReport<S> {
    /// Embedded borrower prepayment call option value $C_{\text{refi}}$ (per 100 par).
    pub prepayment_refinancing_call_value: S,
    /// Embedded borrower ruthless default put option value $P_{\text{def}}$ (per 100 par).
    pub default_ruthless_put_value: S,
    /// Joint compound option extinguish interaction reduction $I_{\text{joint}} > 0$.
    pub compound_termination_interaction: S,
    /// Equilibrium two-state mortgage market value $V_{\text{KKME}}$ (per 100 par).
    pub two_state_mortgage_value: S,
}

/// Evaluates the Kau, Keenan, Muller & Epperson (1992) two-state mortgage contingent claim model.
#[inline]
pub fn evaluate_kau_keenan_muller_epperson_two_state_mortgage<S: Real>(
    cfg: &KauKeenanMullerEppersonMortgageSpec<S>,
) -> KauKeenanMullerEppersonMortgageReport<S> {
    let v_str = cfg
        .straight_mortgage_present_value
        .max_val(S::from_f64(50.0));
    let ltv = cfg.current_loan_to_value_ratio.max_val(S::from_f64(0.10));
    let refi_inc = cfg.refinancing_rate_incentive;
    let sig_h = cfg.house_price_volatility.max_val(S::from_f64(0.02));
    let sig_r = cfg.interest_rate_volatility.max_val(S::from_f64(0.001));

    // Smooth prepayment call value driven by refinancing incentive and rate vol
    let z_refi = S::from_f64(45.0) * refi_inc + S::from_f64(35.0) * sig_r;
    let p_refi = S::one() / (S::one() + (-z_refi).exp());
    let call_val = v_str
        * (S::from_f64(0.015) + S::from_f64(0.065) * p_refi)
        * (S::one() + S::from_f64(8.0) * sig_r);

    // Smooth ruthless default put driven by LTV and house price volatility
    let z_def = S::from_f64(6.0) * (ltv - S::from_f64(0.95)) + S::from_f64(4.5) * sig_h;
    let p_def = S::one() / (S::one() + (-z_def).exp());
    let put_val = v_str
        * (S::from_f64(0.004) + S::from_f64(0.055) * p_def)
        * (S::one() + S::from_f64(1.8) * sig_h);

    // Compound interaction: exercising default extinguishes future prepayment call and vice versa
    let interaction = S::from_f64(0.32) * call_val * put_val / v_str;
    let net_option_cost = call_val + put_val - interaction;
    let v_mort = v_str - net_option_cost;

    KauKeenanMullerEppersonMortgageReport {
        prepayment_refinancing_call_value: call_val,
        default_ruthless_put_value: put_val,
        compound_termination_interaction: interaction,
        two_state_mortgage_value: v_mort,
    }
}

/// Configuration for the Downing, Stanton & Wallace (2005, *Real Estate Economics*
/// 33(4), 681-710) two-factor house-price and interest-rate MBS OAS valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowningStantonWallaceMbsOasSpec<S> {
    /// Conventional single-factor interest-rate OAS $\text{OAS}_{1F}$ (in bps, e.g. 95.0).
    pub single_factor_interest_rate_oas_bps: S,
    /// Current borrower loan-to-value ratio $\text{LTV}_t$ (e.g. 0.84).
    pub borrower_loan_to_value_ratio: S,
    /// House price return volatility $\sigma_H$ (e.g. 0.13).
    pub house_price_volatility: S,
    /// Interest rate refinancing spread $c_{\text{WAC}} - r_t$ (e.g. 0.011).
    pub refinancing_rate_spread: S,
    /// Rate-to-house-price correlation $\rho_{r,H}$ (e.g. -0.22).
    pub rate_house_price_correlation: S,
}

/// Output report for [`evaluate_downing_stanton_wallace_two_factor_mbs_oas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowningStantonWallaceMbsOasReport<S> {
    /// Collateral default option spread component omitted by single-factor OAS (in bps).
    pub omitted_house_price_default_spread_bps: S,
    /// Equity-lockout refinancing dampening benefit (in bps).
    pub collateral_lockout_refi_dampening_bps: S,
    /// True two-factor option-adjusted spread $\text{OAS}_{2F}$ (in bps).
    pub true_two_factor_mbs_oas_bps: S,
    /// House-price explanatory share of single-factor OAS $\in (0, 1)$.
    pub house_price_oas_explanatory_share: S,
}

/// Evaluates the Downing, Stanton & Wallace (2005) two-factor $(r_t, H_t)$ MBS OAS decomposition.
#[inline]
pub fn evaluate_downing_stanton_wallace_two_factor_mbs_oas<S: Real>(
    cfg: &DowningStantonWallaceMbsOasSpec<S>,
) -> DowningStantonWallaceMbsOasReport<S> {
    let oas_1f = cfg
        .single_factor_interest_rate_oas_bps
        .max_val(S::from_f64(5.0));
    let ltv = cfg.borrower_loan_to_value_ratio.max_val(S::from_f64(0.10));
    let sig_h = cfg.house_price_volatility.max_val(S::from_f64(0.02));
    let refi_spr = cfg.refinancing_rate_spread;
    let rho_rh = cfg
        .rate_house_price_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    // Omitted house-price default spread rises with LTV, house price vol, and negative rate-house correlation
    let def_spr_bps = S::from_f64(48.0)
        * ltv
        * ltv
        * (S::one() + S::from_f64(3.5) * sig_h)
        * (S::one() - S::from_f64(0.35) * rho_rh);
    // High LTV locks borrowers out of refinancing when rates fall (reducing prepayment cost to MBS holder)
    let lockout_bps = S::from_f64(220.0) * ltv * sig_h * (S::from_f64(0.02) + refi_spr.abs());
    let net_hp_wedge = (def_spr_bps - S::from_f64(0.35) * lockout_bps).max_val(S::from_f64(1.0));
    let oas_2f = oas_1f - net_hp_wedge;
    let share = net_hp_wedge / (oas_1f + net_hp_wedge);

    DowningStantonWallaceMbsOasReport {
        omitted_house_price_default_spread_bps: def_spr_bps,
        collateral_lockout_refi_dampening_bps: lockout_bps,
        true_two_factor_mbs_oas_bps: oas_2f,
        house_price_oas_explanatory_share: share,
    }
}

/// Configuration for the Duarte (2008, *Review of Financial Studies* 21(2), 689-731)
/// mortgage-backed security negative-convexity delta-hedging & interest-rate volatility amplification model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuarteMortgageConvexityVolSpec<S> {
    /// Fundamental baseline interest rate volatility $\sigma_r^{\text{fund}}$ (in bps/yr, e.g. 85.0).
    pub fundamental_rate_volatility_bps: S,
    /// Aggregate MBS pool negative convexity magnitude $|\Gamma_{\text{MBS}}|$ (e.g. 1.65).
    pub aggregate_mbs_negative_convexity: S,
    /// Fraction of MBS universe actively delta-hedged by dealers $h_{\text{hedge}} \in (0, 1)$ (e.g. 0.44).
    pub active_dealer_hedging_share: S,
    /// Fixed-income dealer risk aversion / balance-sheet elasticity $\gamma_{\text{dealer}}$ (e.g. 0.52).
    pub dealer_risk_absorption_friction: S,
    /// Moneyness of refinancing wave $|r_t - c_{\text{WAC}}|$ (in percentage points, e.g. 0.35).
    pub refinancing_cusp_distance: S,
}

/// Output report for [`evaluate_duarte_mortgage_convexity_hedging_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuarteMortgageConvexityVolReport<S> {
    /// MBS prepayment cusp localized gamma multiplier.
    pub refinancing_cusp_gamma_multiplier: S,
    /// Endogenous feedback amplification ratio $\sigma_r^{\text{eq}} / \sigma_r^{\text{fund}} > 1$.
    pub convexity_hedging_amplification_ratio: S,
    /// Equilibrium amplified interest-rate volatility $\sigma_r^{\text{eq}}$ (in bps/yr).
    pub equilibrium_amplified_rate_vol_bps: S,
    /// Swaption implied volatility convexity surcharge (in normal vol bps).
    pub swaption_convexity_vol_surcharge_bps: S,
}

/// Evaluates the Duarte (2008) MBS negative-convexity hedging & rate volatility feedback model.
#[inline(always)]
pub fn evaluate_duarte_mortgage_convexity_hedging_volatility<S: Real>(
    cfg: &DuarteMortgageConvexityVolSpec<S>,
) -> DuarteMortgageConvexityVolReport<S> {
    let sig0 = cfg
        .fundamental_rate_volatility_bps
        .max_val(S::from_f64(5.0));
    let gamma_mbs = cfg
        .aggregate_mbs_negative_convexity
        .max_val(S::from_f64(0.05));
    let h_share = cfg
        .active_dealer_hedging_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let friction = cfg
        .dealer_risk_absorption_friction
        .max_val(S::from_f64(0.02));
    let dist = cfg.refinancing_cusp_distance.max_val(S::from_f64(0.02));

    // Negative convexity peaks near the refinancing cusp (small |r_t - c_WAC|)
    let cusp_mult = (-S::from_f64(1.2) * dist * dist).exp() * gamma_mbs;
    let feedback_intensity = S::from_f64(0.55) * h_share * friction * cusp_mult;
    let amp_ratio = S::one() + feedback_intensity;
    let eq_vol_bps = sig0 * amp_ratio;
    let surcharge_bps = eq_vol_bps - sig0;

    DuarteMortgageConvexityVolReport {
        refinancing_cusp_gamma_multiplier: cusp_mult,
        convexity_hedging_amplification_ratio: amp_ratio,
        equilibrium_amplified_rate_vol_bps: eq_vol_bps,
        swaption_convexity_vol_surcharge_bps: surcharge_bps,
    }
}

/// Configuration for the Boudoukh, Whitelaw, Richardson & Stanton (1997, *Review of
/// Financial Studies* 10(2), 405-446) multifactor interest-rate level & slope MBS pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhWhitelawRichardsonStantonMbsSpec<S> {
    /// Mortgage coupon minus 10Y benchmark rate refinancing incentive $c_{\text{WAC}} - y_{10,t}$ (e.g. 0.012).
    pub coupon_minus_long_rate_spread: S,
    /// Term structure slope factor $y_{10,t} - y_{3\text{m},t}$ (e.g. 0.014).
    pub yield_curve_slope_factor: S,
    /// Historical low-rate burnout indicator $B_{\text{hist}} > 0$ (e.g. 0.35).
    pub historical_burnout_state: S,
    /// Interest rate level volatility $\sigma_L > 0$ (e.g. 0.011).
    pub interest_rate_level_vol: S,
    /// Option-free mortgage annuity present value (per 100 par, e.g. 104.8).
    pub option_free_mortgage_pv: S,
}

/// Output report for [`evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhWhitelawRichardsonStantonMbsReport<S> {
    /// Multifactor conditional prepayment rate $\text{CPR}(r_t, s_t, B_t) \in (0, 1)$.
    pub multifactor_prepayment_cpr: S,
    /// Embedded homeowner prepayment option value (per 100 par).
    pub embedded_prepayment_option_value: S,
    /// Equilibrium multifactor MBS pass-through price (per 100 par).
    pub equilibrium_mbs_passthrough_price: S,
    /// Effective MBS negative convexity wrt parallel yield shifts.
    pub effective_mbs_negative_convexity: S,
}

/// Evaluates the Boudoukh, Whitelaw, Richardson & Stanton (1997) multifactor MBS pricing model.
#[inline]
pub fn evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing<S: Real>(
    cfg: &BoudoukhWhitelawRichardsonStantonMbsSpec<S>,
) -> BoudoukhWhitelawRichardsonStantonMbsReport<S> {
    let refi = cfg.coupon_minus_long_rate_spread;
    let slope = cfg.yield_curve_slope_factor;
    let burn = cfg.historical_burnout_state.max_val(S::from_f64(0.01));
    let sig_l = cfg.interest_rate_level_vol.max_val(S::from_f64(1e-4));
    let pv_free = cfg.option_free_mortgage_pv.max_val(S::from_f64(70.0));

    // Smooth logistic refinancing S-curve attenuated by burnout and steep curve slope
    let z = S::from_f64(95.0) * refi - S::from_f64(25.0) * slope - S::from_f64(1.4) * burn;
    let sig_z = S::one() / (S::one() + (-z).exp());
    let cpr = S::from_f64(0.05) + S::from_f64(0.45) * sig_z / (S::one() + S::from_f64(0.8) * burn);

    let opt_val = (S::from_f64(6.5) * cpr + S::from_f64(180.0) * sig_l)
        * (S::one() + S::from_f64(0.3) * slope.abs());
    let mbs_price = pv_free - opt_val;
    let neg_conv =
        -S::from_f64(45.0) * sig_z * (S::one() - sig_z) * (S::one() + S::from_f64(30.0) * sig_l);

    BoudoukhWhitelawRichardsonStantonMbsReport {
        multifactor_prepayment_cpr: cpr,
        embedded_prepayment_option_value: opt_val,
        equilibrium_mbs_passthrough_price: mbs_price,
        effective_mbs_negative_convexity: neg_conv,
    }
}

// ---------------------------------------------------------------------------
// Dunn & Spatt (1985) — Mortgage Prepayment Penalties & Due-on-Sale Contracting
// ---------------------------------------------------------------------------

/// Specification for the Dunn & Spatt (1985, *Journal of Finance* 40(1), 293–308)
/// mortgage contracting model with prepayment penalties and due-on-sale clauses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattMortgageContractingSpec<S> {
    /// Frictionless par mortgage coupon rate `c_par` (e.g. 0.068).
    pub frictionless_par_coupon: S,
    /// Contractual prepayment penalty fraction `p_pen` of principal (e.g. 0.025).
    pub prepayment_penalty_fraction: S,
    /// Exogenous borrower housing mobility arrival rate `mu_move` per year (e.g. 0.11).
    pub borrower_mobility_hazard: S,
    /// Due-on-sale enforcement strictness `theta_dos` in (0, 1) (e.g. 0.85).
    pub due_on_sale_strictness: S,
    /// Interest rate refinancing volatility `sigma_r` (e.g. 0.014).
    pub rate_volatility: S,
}

/// Output metrics for [`evaluate_dunn_spatt_due_on_sale_prepayment_penalty`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DunnSpattMortgageContractingMetrics<S> {
    /// Optimal refinancing rate drop threshold `Delta r^*` (bps).
    pub optimal_refinancing_threshold_bps: S,
    /// Due-on-sale mobility lock-in cost reduction to lender (bps/yr).
    pub due_on_sale_lender_gain_bps: S,
    /// Prepayment penalty insurance value to risk-averse/mobile pool (bps/yr).
    pub prepayment_penalty_rebate_bps: S,
    /// Equilibrium contracted mortgage coupon rate (decimal).
    pub equilibrium_contract_coupon: S,
}

/// Evaluates the Dunn & Spatt (1985) mortgage contracting equilibrium with
/// prepayment penalties and due-on-sale enforcement.
#[inline]
pub fn evaluate_dunn_spatt_due_on_sale_prepayment_penalty<S: Real>(
    spec: &DunnSpattMortgageContractingSpec<S>,
) -> DunnSpattMortgageContractingMetrics<S> {
    let c_par = spec.frictionless_par_coupon.max_val(S::from_f64(0.01));
    let p_pen = spec
        .prepayment_penalty_fraction
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.10));
    let mu_move = spec
        .borrower_mobility_hazard
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.50));
    let theta_dos = spec
        .due_on_sale_strictness
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let sig_r = spec.rate_volatility.max_val(S::from_f64(0.002));

    let refi_thresh_bps = S::from_f64(10000.0)
        * (S::from_f64(0.85) * sig_r
            + S::from_f64(0.42) * p_pen * (S::one() + S::from_f64(1.5) * mu_move));
    let dos_gain_bps = S::from_f64(10000.0)
        * theta_dos
        * mu_move
        * (S::from_f64(0.18) * c_par + S::from_f64(0.35) * sig_r)
        / (S::one() + S::from_f64(2.5) * mu_move);
    let pen_rebate_bps = S::from_f64(10000.0)
        * p_pen
        * (S::from_f64(0.28) * sig_r / (sig_r + S::from_f64(0.01))
            + S::from_f64(0.14) * (S::one() - S::from_f64(0.4) * mu_move));
    let eq_coupon = c_par - (dos_gain_bps + pen_rebate_bps) * S::from_f64(1e-4);

    DunnSpattMortgageContractingMetrics {
        optimal_refinancing_threshold_bps: refi_thresh_bps,
        due_on_sale_lender_gain_bps: dos_gain_bps,
        prepayment_penalty_rebate_bps: pen_rebate_bps,
        equilibrium_contract_coupon: eq_coupon,
    }
}

// ---------------------------------------------------------------------------
// Fuster, Lo & Willen (2017) — Time-Varying Price of Mortgage Intermediation
// ---------------------------------------------------------------------------

/// Specification for the Fuster, Lo & Willen (2017, *FRBNY / NBER*) model of
/// primary-secondary mortgage intermediation spreads, mortgage servicing right (MSR)
/// valuation, and originator pipeline capacity constraints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusterLoWillenMortgageSpreadSpec<S> {
    /// Secondary agency MBS current-coupon yield `y_mbs` (bps, e.g. 485.0).
    pub secondary_mbs_yield_bps: S,
    /// Mortgage application / refinancing pipeline volume ratio `v_pipe` (normalized, e.g. 1.35).
    pub application_pipeline_utilization: S,
    /// Base servicing fee strip `s_serv` (bps/yr, e.g. 25.0).
    pub contractual_servicing_fee_bps: S,
    /// Expected servicing life / inverse prepayment hazard `L_msr` (years, e.g. 5.4).
    pub expected_msr_duration_years: S,
    /// Originator capital & operational cost elasticity `gamma_cap` (e.g. 0.44).
    pub originator_capacity_elasticity: S,
}

/// Output metrics for [`evaluate_fuster_lo_willen_intermediary_mortgage_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusterLoWillenMortgageSpreadMetrics<S> {
    /// Primary-secondary mortgage rate spread (`r_primary - y_mbs`, bps).
    pub primary_secondary_spread_bps: S,
    /// Equilibrium primary retail mortgage rate (bps).
    pub equilibrium_primary_mortgage_rate_bps: S,
    /// Capitalized mortgage servicing right (MSR) valuation multiple (`MSR / s_serv`).
    pub capitalized_msr_multiple: S,
    /// Originator intermediation markup rent share of primary-secondary spread in (0, 1).
    pub intermediation_markup_share: S,
}

/// Evaluates the Fuster, Lo & Willen (2017) mortgage intermediation spread model.
#[inline(always)]
pub fn evaluate_fuster_lo_willen_intermediary_mortgage_spread<S: Real>(
    spec: &FusterLoWillenMortgageSpreadSpec<S>,
) -> FusterLoWillenMortgageSpreadMetrics<S> {
    let y_mbs = spec.secondary_mbs_yield_bps.max_val(S::from_f64(100.0));
    let v_pipe = spec
        .application_pipeline_utilization
        .max_val(S::from_f64(0.20));
    let s_serv = spec.contractual_servicing_fee_bps.max_val(S::from_f64(5.0));
    let l_msr = spec.expected_msr_duration_years.max_val(S::from_f64(1.0));
    let g_cap = spec
        .originator_capacity_elasticity
        .max_val(S::from_f64(0.05));

    // Capitalized MSR multiple discounted by MBS yield and servicing regulatory capital drag
    let y_dec = y_mbs / S::from_f64(10_000.0);
    let capitalized_msr_multiple = (S::one() - (-(y_dec + S::from_f64(0.035)) * l_msr).exp())
        / (y_dec + S::from_f64(0.035))
        * (S::one() - S::from_f64(0.14) * g_cap);

    // Convex pipeline congestion rent + base origination/hedging cost - MSR value pass-through
    let base_origination_cost_bps =
        S::from_f64(42.0) + S::from_f64(18.0) * (S::from_f64(6.0) / l_msr);
    let congestion_markup_bps =
        S::from_f64(36.0) * g_cap * v_pipe * v_pipe + S::from_f64(0.04) * s_serv * v_pipe;
    let msr_offset_bps = S::from_f64(0.12) * s_serv * capitalized_msr_multiple;

    let primary_secondary_spread_bps = (base_origination_cost_bps + congestion_markup_bps
        - msr_offset_bps)
        .max_val(S::from_f64(25.0));
    let equilibrium_primary_mortgage_rate_bps = y_mbs + primary_secondary_spread_bps;
    let intermediation_markup_share =
        congestion_markup_bps / (base_origination_cost_bps + congestion_markup_bps);

    FusterLoWillenMortgageSpreadMetrics {
        primary_secondary_spread_bps,
        equilibrium_primary_mortgage_rate_bps,
        capitalized_msr_multiple,
        intermediation_markup_share,
    }
}

/// Specification for the Boudoukh, Richardson, Smith & Whitelaw (1997) two-factor
/// level-and-slope MBS prepayment convexity density model (*Review of Financial Studies* 10(2), 405–446).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhRichardsonMbsDensitySpec<S: Real> {
    /// Par mortgage coupon rate $c_{\text{mbs}} > 0$.
    pub mortgage_coupon_rate: S,
    /// Current 10-year benchmark yield level $y_{10} > 0$.
    pub ten_year_yield_level: S,
    /// Current yield curve slope $s_{\text{slope}} = y_{10} - y_2$.
    pub yield_curve_slope: S,
    /// Interest rate level volatility $\sigma_L > 0$.
    pub level_volatility: S,
    /// Yield curve slope volatility $\sigma_S > 0$.
    pub slope_volatility: S,
    /// Prepayment refinancing burnout sensitivity $\gamma_{\text{burn}} > 0$.
    pub burnout_slope_sensitivity: S,
    /// Effective pass-through maturity $T > 0$ (years).
    pub effective_maturity_years: S,
}

/// Output metrics for the Boudoukh et al. (1997) multifactor MBS density pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudoukhRichardsonMbsDensityMetrics<S: Real> {
    /// Option-free straight annuity bond value (per 100 par).
    pub straight_annuity_value: S,
    /// Prepayment negative-convexity call value from level & slope density.
    pub negative_convexity_prepayment_cost: S,
    /// Effective empirical duration of the MBS pass-through (years).
    pub empirical_mbs_duration: S,
    /// Model-implied MBS pass-through price (per 100 par).
    pub mbs_passthrough_price: S,
}

/// Evaluates the Boudoukh, Richardson, Smith & Whitelaw (1997) multifactor MBS density model.
#[inline]
pub fn evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density<S: Real>(
    spec: &BoudoukhRichardsonMbsDensitySpec<S>,
) -> BoudoukhRichardsonMbsDensityMetrics<S> {
    let t = spec.effective_maturity_years.max_val(S::from_f64(0.5));
    let y10 = spec.ten_year_yield_level.max_val(S::from_f64(1e-4));
    let par = S::from_f64(100.0);

    let disc = (-y10 * t).exp();
    let annuity_factor = (S::one() - disc) / y10;
    let straight_val = par * (spec.mortgage_coupon_rate * annuity_factor + disc);

    // Refinancing incentive increases when y10 < mortgage_coupon_rate and when curve is steep (ARMs cheaper)
    let refi_gap =
        spec.mortgage_coupon_rate - y10 + spec.burnout_slope_sensitivity * spec.yield_curve_slope;
    let comp_vol = (spec.level_volatility * spec.level_volatility
        + spec.slope_volatility
            * spec.slope_volatility
            * spec.burnout_slope_sensitivity
            * spec.burnout_slope_sensitivity)
        .sqrt()
        .max_val(S::from_f64(1e-4));
    let sig_y = comp_vol * S::from_f64(0.5);
    let z_refi = refi_gap / sig_y;
    let cdf_z = z_refi.norm_cdf();

    // Smooth expected prepayment option value via Gaussian integral E[max(refi_gap + Z, 0)]
    let expected_refi = sig_y * (z_refi * cdf_z + z_refi.norm_pdf());
    let prepay_cost = par * annuity_factor * expected_refi * S::from_f64(0.65);

    let mbs_price = straight_val - prepay_cost;
    let emp_dur = annuity_factor * (S::one() - cdf_z * S::from_f64(0.65));

    BoudoukhRichardsonMbsDensityMetrics {
        straight_annuity_value: straight_val,
        negative_convexity_prepayment_cost: prepay_cost,
        empirical_mbs_duration: emp_dur,
        mbs_passthrough_price: mbs_price,
    }
}

/// Input specification for the Stanton (1995) rational mortgage prepayment
/// model with heterogeneous borrower transaction costs and discrete decision hazards.
///
/// Reference: Stanton, R. (1995), "Rational Prepayment and the Valuation of
/// Mortgage-Backed Securities," *Review of Financial Studies* 8(3), 677-708.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonRationalPrepaymentMbsSpec<S> {
    /// Underlying mortgage pool coupon rate $c_M > 0$ (decimal).
    pub mortgage_coupon_rate: S,
    /// Current prevailing market refinancing rate $r_{\text{refi}} > 0$ (decimal).
    pub current_refinancing_rate: S,
    /// Mean borrower proportional transaction cost $\bar{x}_c > 0$.
    pub mean_transaction_cost: S,
    /// Cross-sectional transaction cost dispersion $\sigma_x > 0$.
    pub transaction_cost_dispersion: S,
    /// Borrower refinancing decision attention hazard rate $\rho_{\text{dec}} > 0$.
    pub decision_attention_hazard: S,
    /// Remaining mortgage maturity $T$ (years; exogenous turnover $\lambda_{\text{turn}} = 0.06$).
    pub remaining_maturity_years: S,
}

/// Analytical outputs from [`evaluate_stanton_rational_prepayment_heterogeneous_mbs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StantonRationalPrepaymentMbsMetrics<S> {
    /// Present-value refinancing incentive per dollar of principal $g_{\text{refi}}$.
    pub refinancing_incentive_ratio: S,
    /// Fraction of borrowers for whom refinancing exceeds transaction costs $p_{\text{opt}} \in (0, 1)$.
    pub optimal_refinancing_pool_fraction: S,
    /// Annualized Conditional Prepayment Rate $\text{CPR} \in (0, 1)$.
    pub annualized_cpr: S,
    /// Equilibrium MBS pool price per $100$ par.
    pub equilibrium_mbs_price: S,
}

/// Evaluates the Stanton (1995) heterogeneous transaction-cost rational
/// prepayment rate and MBS pool valuation.
#[inline]
pub fn evaluate_stanton_rational_prepayment_heterogeneous_mbs<S: Real>(
    spec: &StantonRationalPrepaymentMbsSpec<S>,
) -> StantonRationalPrepaymentMbsMetrics<S> {
    let par = S::from_f64(100.0);
    let lam_turn = S::from_f64(0.06);
    let cm = spec.mortgage_coupon_rate.max_val(S::from_f64(1e-4));
    let r_refi = spec.current_refinancing_rate.max_val(S::from_f64(1e-4));
    let x_bar = spec.mean_transaction_cost.max_val(S::from_f64(1e-4));
    let sig_x = spec.transaction_cost_dispersion.max_val(S::from_f64(1e-4));
    let rho_dec = spec.decision_attention_hazard.max_val(S::from_f64(1e-4));
    let t = spec.remaining_maturity_years.max_val(S::from_f64(0.5));

    let annuity = (S::one() - (-r_refi * t).exp()) / r_refi;
    let g_refi = (cm - r_refi) * annuity;
    let z = (g_refi - x_bar) / sig_x;
    let p_opt = z.norm_cdf();

    let h_prep = lam_turn + rho_dec * p_opt;
    let cpr = S::one() - (-h_prep).exp();
    let eff_disc = r_refi + h_prep;
    let mbs_price =
        par * (S::one() + ((cm - r_refi) / eff_disc) * (S::one() - (-eff_disc * t).exp()));

    StantonRationalPrepaymentMbsMetrics {
        refinancing_incentive_ratio: g_refi,
        optimal_refinancing_pool_fraction: p_opt,
        annualized_cpr: cpr,
        equilibrium_mbs_price: mbs_price,
    }
}

/// Input specification for the Archer, Ling & McGill (1996) collateral- and payment-to-income
/// constrained residential MBS prepayment model (`evaluate_archer_ling_mcgill_collateral_income_constrained_mbs`).
///
/// Reference: Archer, W. R., Ling, D. C., & McGill, G. A. (1996), "The effect of income and
/// collateral constraints on residential mortgage terminations," *Regional Science and Urban Economics* 26(3-4), 235–261.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcherLingMcGillConstrainedMbsSpec<S: Real> {
    /// Refinancing coupon incentive $c_{\text{WAC}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.014`).
    pub refinancing_rate_incentive: S,
    /// Current mark-to-market loan-to-value ratio $\text{LTV}_t \in (0.2, 1.3)$ (e.g., `0.82`).
    pub current_ltv_ratio: S,
    /// Borrower payment-to-income ratio $\text{PTI}_t \in (0.05, 0.65)$ (e.g., `0.29`).
    pub payment_to_income_ratio: S,
    /// Unconstrained baseline demographic mobility turnover rate $h_0 > 0$ (annualized decimal, e.g., `0.065`).
    pub baseline_mobility_turnover: S,
    /// Remaining mortgage pool maturity $T > 0$ in years (e.g., `12.0`).
    pub remaining_maturity_years: S,
}

/// Output metrics for [`evaluate_archer_ling_mcgill_collateral_income_constrained_mbs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcherLingMcGillConstrainedMbsMetrics<S: Real> {
    /// Unconstrained call-option refinancing hazard $h_{\text{unconstrained}}$ (annualized CPR decimal).
    pub unconstrained_refinancing_cpr: S,
    /// Collateral & income qualification probability $P_{\text{qual}}(\text{LTV}, \text{PTI}) \in (0, 1)$.
    pub underwriting_qualification_probability: S,
    /// Constrained effective conditional prepayment rate $\text{CPR}_{\text{constrained}}$ (annualized decimal).
    pub constrained_effective_cpr: S,
    /// Burnout- and constraint-adjusted MBS pool price (per 100 par).
    pub constrained_mbs_pool_price: S,
}

/// Evaluates the Archer, Ling & McGill (1996) collateral- and income-constrained mortgage
/// termination hazard, showing how high mark-to-market LTV or elevated payment-to-income (PTI)
/// ratios lock in borrowers even when their refinancing option is deep in the money.
#[inline]
pub fn evaluate_archer_ling_mcgill_collateral_income_constrained_mbs<S: Real>(
    spec: &ArcherLingMcGillConstrainedMbsSpec<S>,
) -> ArcherLingMcGillConstrainedMbsMetrics<S> {
    let inc = spec.refinancing_rate_incentive;
    let ltv = spec.current_ltv_ratio.max_val(S::from_f64(0.10));
    let pti = spec.payment_to_income_ratio.max_val(S::from_f64(0.05));
    let h0 = spec.baseline_mobility_turnover.max_val(S::from_f64(0.01));
    let t_rem = spec.remaining_maturity_years.max_val(S::from_f64(0.50));

    let inc_pos = S::from_f64(0.5) * (inc + (inc * inc + S::from_f64(1e-6)).sqrt());
    let cpr_uncon = (h0 + S::from_f64(12.5) * inc_pos).min_val(S::from_f64(0.65));

    let ltv_penalty = S::one() / (S::one() + (S::from_f64(8.0) * (ltv - S::from_f64(0.85))).exp());
    let pti_penalty = S::one() / (S::one() + (S::from_f64(10.0) * (pti - S::from_f64(0.33))).exp());
    let p_qual = ltv_penalty * pti_penalty;

    let h0_floor = S::from_f64(0.35) * h0;
    let cpr_eff = h0_floor + p_qual * (cpr_uncon - h0_floor);
    let denom_dur = S::from_f64(0.12) * (S::one() + S::from_f64(2.0) * cpr_eff);
    let eff_dur = (S::one() - (-denom_dur * t_rem).exp()) / denom_dur;
    let pool_price = S::from_f64(100.0) * (S::one() + inc * eff_dur - S::from_f64(0.18) * cpr_eff);

    ArcherLingMcGillConstrainedMbsMetrics {
        unconstrained_refinancing_cpr: cpr_uncon,
        underwriting_qualification_probability: p_qual,
        constrained_effective_cpr: cpr_eff,
        constrained_mbs_pool_price: pool_price,
    }
}

/// Input specification for the Mattey & Wallace (2001) regional housing-price cycle
/// dispersion and heterogeneous mortgage pool burnout model (`evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout`).
///
/// Reference: Mattey, J., & Wallace, N. (2001), "Housing-price cycles and prepayment rates of
/// U.S. mortgage pools," *Real Estate Economics* 29(4), 521–554.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatteyWallaceHousingMbsSpec<S: Real> {
    /// Refinancing coupon incentive $c_{\text{pool}} - r_{\text{mtg}} > 0$ (decimal, e.g., `0.015`).
    pub refinancing_coupon_spread: S,
    /// Cumulative mean home-price appreciation since pool origination $\Delta \ln H_t$ (e.g., `0.08`).
    pub cumulative_house_price_growth: S,
    /// Cross-sectional regional house-price dispersion $\sigma_H > 0$ within the pool (e.g., `0.18`).
    pub regional_price_dispersion: S,
    /// Cumulative prior refinancing burnout factor $B_t \in (0, 1)$ (e.g., `0.35`).
    pub cumulative_pool_burnout: S,
    /// Remaining pool effective duration $D_{\text{eff}} > 0$ in years (e.g., `6.5`).
    pub effective_duration_years: S,
}

/// Output metrics for [`evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatteyWallaceHousingMbsMetrics<S: Real> {
    /// Share of pool borrowers above the home-equity refinancing threshold $\Phi((\Delta \ln H_t + 0.10)/\sigma_H)$.
    pub positive_equity_eligible_share: S,
    /// Burnout- and house-price-adjusted Conditional Prepayment Rate (CPR, annualized decimal).
    pub housing_adjusted_cpr: S,
    /// Prepayment attenuation wedge due to regional negative-equity lock-in and burnout.
    pub equity_burnout_cpr_attenuation: S,
    /// Equilibrium MBS pass-through price per 100 par.
    pub pass_through_pool_price: S,
}

/// Evaluates the Mattey & Wallace (2001) housing-price dispersion MBS prepayment model,
/// demonstrating that cross-sectional house-price variance and cumulative burnout jointly
/// govern the proportion of borrowers able to exercise in-the-money refinancing options.
#[inline]
pub fn evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout<S: Real>(
    spec: &MatteyWallaceHousingMbsSpec<S>,
) -> MatteyWallaceHousingMbsMetrics<S> {
    let refi = spec.refinancing_coupon_spread;
    let h_grow = spec.cumulative_house_price_growth;
    let sig_h = spec.regional_price_dispersion.max_val(S::from_f64(0.02));
    let burn = spec
        .cumulative_pool_burnout
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let dur = spec.effective_duration_years.max_val(S::from_f64(0.50));

    let z_eq = (h_grow + S::from_f64(0.10)) / sig_h;
    let elig_share = z_eq.norm_cdf();
    let unconstrained_cpr = S::from_f64(0.06)
        + S::from_f64(0.38)
            / (S::one() + (-S::from_f64(140.0) * (refi - S::from_f64(0.006))).exp());
    let burnout_mult = (-S::from_f64(0.85) * burn).exp();
    let adj_cpr = unconstrained_cpr * elig_share * burnout_mult;
    let atten = unconstrained_cpr - adj_cpr;

    let price = S::from_f64(100.0)
        + S::from_f64(100.0)
            * dur
            * (refi * (S::one() - S::from_f64(1.4) * adj_cpr) + S::from_f64(0.04) * atten);

    MatteyWallaceHousingMbsMetrics {
        positive_equity_eligible_share: elig_share,
        housing_adjusted_cpr: adj_cpr,
        equity_burnout_cpr_attenuation: atten,
        pass_through_pool_price: price,
    }
}

/// Input specification for the Ambrose & Buttimer (2000) two-state competing-risk
/// mortgage embedded prepayment call and default put valuation model (`evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment`).
///
/// Reference: Ambrose, B. W., & Buttimer, R. J. (2000), "Embedded options in the mortgage
/// contract," *Journal of Real Estate Finance and Economics* 20(1), 5–26.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbroseButtimerMortgageOptionsSpec<S: Real> {
    /// Current loan-to-value ratio $\text{LTV}_t > 0$ (e.g., `0.86`).
    pub current_loan_to_value: S,
    /// Refinancing rate incentive $c_{\text{WAC}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.011`).
    pub refinancing_rate_incentive: S,
    /// House price return volatility $\sigma_H > 0$ (annualized decimal, e.g., `0.14`).
    pub house_price_volatility: S,
    /// Interest rate volatility $\sigma_r > 0$ (annualized decimal, e.g., `0.015`).
    pub interest_rate_volatility: S,
    /// Effective remaining mortgage duration $D_{\text{rem}} > 0$ in years (e.g., `6.0`).
    pub remaining_duration_years: S,
}

/// Output metrics for [`evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbroseButtimerMortgageOptionsMetrics<S: Real> {
    /// Embedded borrower prepayment call option value per 100 par.
    pub embedded_prepayment_call_value: S,
    /// Embedded borrower default put option value per 100 par.
    pub embedded_default_put_value: S,
    /// Competing-risk interaction attenuation (equity-lock-in reducing call value).
    pub competing_risk_interaction_discount: S,
    /// Equilibrium option-adjusted mortgage contract value per 100 par.
    pub mortgage_contract_fair_value: S,
}

/// Evaluates the Ambrose & Buttimer (2000) joint two-factor (interest rate and house price)
/// mortgage valuation model, where the borrower holds both a prepayment call and a default put
/// that interact via negative-equity refinancing lock-in and default-driven call extinguishing.
#[inline]
pub fn evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment<S: Real>(
    spec: &AmbroseButtimerMortgageOptionsSpec<S>,
) -> AmbroseButtimerMortgageOptionsMetrics<S> {
    let ltv = spec.current_loan_to_value.max_val(S::from_f64(0.20));
    let inc = spec.refinancing_rate_incentive;
    let sig_h = spec.house_price_volatility.max_val(S::from_f64(1e-3));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let dur = spec.remaining_duration_years.max_val(S::from_f64(0.50));

    let sig_h_sqrt_dur = sig_h * dur.sqrt();
    let d_def = (ltv - S::from_f64(1.05)) / (sig_h_sqrt_dur * S::from_f64(0.5));
    let put_val = S::from_f64(100.0) * ltv * sig_h_sqrt_dur * S::from_f64(0.35) * d_def.norm_cdf();

    let standalone_call = S::from_f64(100.0)
        * dur
        * (sig_r * S::from_f64(0.35)
            + S::from_f64(0.40) * (inc + (inc * inc + sig_r * sig_r).sqrt()));

    let ltv_excess = ltv - S::from_f64(0.70);
    let smooth_ltv_ex =
        S::from_f64(0.5) * (ltv_excess + (ltv_excess * ltv_excess + S::from_f64(1e-4)).sqrt());
    let lock_in = (-S::from_f64(1.8) * smooth_ltv_ex).exp();
    let call_val = standalone_call * lock_in;
    let inter_disc = standalone_call - call_val;
    let straight_val = S::from_f64(100.0) * (S::one() + dur * inc);
    let contract_val = straight_val - call_val - S::from_f64(0.45) * put_val;

    AmbroseButtimerMortgageOptionsMetrics {
        embedded_prepayment_call_value: call_val,
        embedded_default_put_value: put_val,
        competing_risk_interaction_discount: inter_disc,
        mortgage_contract_fair_value: contract_val,
    }
}

/// Input specification for the LaCour-Little (2008) borrower credit migration and
/// credit-cure mortgage prepayment model (`evaluate_lacour_little_borrower_credit_migration_prepayment`).
///
/// Reference: LaCour-Little, M. (2008), "Prepayment risk and the evolution of mortgage
/// borrower credit," *Journal of Fixed Income* 18(2), 5–21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaCourLittleCreditMigrationMbsSpec<S: Real> {
    /// Positive borrower FICO / credit-score upgrade change $\Delta C_t$ normalized in z-units (e.g., `0.55`).
    pub credit_score_upgrade_z: S,
    /// Interest-rate refinancing spread incentive $c_{\text{note}} - r_{\text{mkt}}$ (annualized decimal, e.g., `0.012`).
    pub rate_refinancing_incentive: S,
    /// Subprime / Alt-A initial credit spread premium Paid at origination $s_{\text{orig}} > 0$ (annualized decimal, e.g., `0.024`).
    pub origination_credit_spread_premium: S,
    /// Cumulative home price appreciation since origination $HPA_t > 0$ (decimal, e.g., `0.14`).
    pub home_price_appreciation: S,
}

/// Output metrics for [`evaluate_lacour_little_borrower_credit_migration_prepayment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaCourLittleCreditMigrationMbsMetrics<S: Real> {
    /// Pure interest-rate-driven refinancing hazard component (annualized CPR decimal).
    pub rate_driven_refinancing_cpr: S,
    /// Credit-cure refinancing hazard driven by positive credit migration and equity buildup (annualized CPR decimal).
    pub credit_cure_prepayment_cpr: S,
    /// Total LaCour-Little annualized conditional prepayment rate $\text{CPR}_{\text{total}} \in (0, 1)$.
    pub total_credit_migration_cpr: S,
    /// Credit-cure share of total prepayment speed.
    pub credit_cure_prepayment_share: S,
}

/// Evaluates the LaCour-Little (2008) borrower credit evolution prepayment model, demonstrating
/// that non-prime and near-prime borrowers who experience positive credit score migration ("credit cure")
/// and home price appreciation prepay rapidly to refinance out of high-spread loans even when
/// market benchmark rates have not fallen.
#[inline]
pub fn evaluate_lacour_little_borrower_credit_migration_prepayment<S: Real>(
    spec: &LaCourLittleCreditMigrationMbsSpec<S>,
) -> LaCourLittleCreditMigrationMbsMetrics<S> {
    let dz_cr = spec.credit_score_upgrade_z;
    let inc_r = spec.rate_refinancing_incentive;
    let s_orig = spec
        .origination_credit_spread_premium
        .max_val(S::from_f64(1e-4));
    let hpa = spec.home_price_appreciation.max_val(S::from_f64(0.01));

    let z_rate = S::from_f64(45.0) * inc_r - S::from_f64(0.35);
    let cpr_rate = S::from_f64(0.06) + S::from_f64(0.28) * z_rate.norm_cdf();

    let z_cure = S::from_f64(1.2) * dz_cr + S::from_f64(18.0) * s_orig + S::from_f64(2.5) * hpa
        - S::from_f64(0.8);
    let cpr_cure = S::from_f64(0.32) * z_cure.norm_cdf() * (S::one() + S::from_f64(8.0) * s_orig);

    let cpr_tot = (cpr_rate + cpr_cure).min_val(S::from_f64(0.85));
    let cure_share = cpr_cure / cpr_tot;

    LaCourLittleCreditMigrationMbsMetrics {
        rate_driven_refinancing_cpr: cpr_rate,
        credit_cure_prepayment_cpr: cpr_cure,
        total_credit_migration_cpr: cpr_tot,
        credit_cure_prepayment_share: cure_share,
    }
}

/// Configuration for the Green & Shoven (1986, *Journal of Money, Credit and Banking*, 18(1), 41–55)
/// interest-rate lock-in, housing turnover attenuation, and effective mortgage duration model
/// (`evaluate_green_shoven_interest_rate_lock_in_mortgage_duration`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenShovenMortgageLockInSpec<S> {
    /// Seasoned mortgage contract coupon rate $c_{\text{orig}}$ (e.g., 0.035).
    pub contract_coupon_rate: S,
    /// Current prevailing market mortgage rate $r_{\text{mkt}}$ (e.g., 0.068).
    pub current_market_mortgage_rate: S,
    /// Baseline structural housing mobility / turnover CPR $\text{CPR}_0$ (e.g., 0.11).
    pub baseline_mobility_cpr: S,
    /// Borrower lock-in sensitivity parameter $\beta_{\text{lock}} > 0$ (e.g., 28.0).
    pub lock_in_sensitivity_beta: S,
    /// Contractual remaining amortization horizon $T_{\text{rem}}$ (years, e.g., 22.0).
    pub remaining_amortization_years: S,
}

/// Output metrics for [`evaluate_green_shoven_interest_rate_lock_in_mortgage_duration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenShovenMortgageLockInMetrics<S> {
    /// Borrower capital-gain lock-in advantage per $100 par (% of par).
    pub borrower_lock_in_capital_gain_pct: S,
    /// Attenuated conditional prepayment rate $\text{CPR}_{\text{lock}}$.
    pub lock_in_attenuated_cpr: S,
    /// Lock-in extended effective mortgage duration (years).
    pub lock_in_effective_duration_years: S,
    /// Fair market value of the seasoned mortgage pool (% of par).
    pub seasoned_pool_fair_value_pct: S,
}

/// Evaluates the Green & Shoven (1986) due-on-sale interest-rate lock-in model, showing that when
/// market mortgage rates $r_{\text{mkt}}$ rise above seasoned contract coupons $c_{\text{orig}}$,
/// borrowers face an implicit capital loss upon moving and sharply curtail housing turnover,
/// extending effective MBS duration.
#[inline]
pub fn evaluate_green_shoven_interest_rate_lock_in_mortgage_duration<S: Real>(
    spec: &GreenShovenMortgageLockInSpec<S>,
) -> GreenShovenMortgageLockInMetrics<S> {
    let c0 = spec.contract_coupon_rate.max_val(S::from_f64(0.005));
    let r_m = spec
        .current_market_mortgage_rate
        .max_val(S::from_f64(0.005));
    let cpr0 = spec.baseline_mobility_cpr.max_val(S::from_f64(0.005));
    let beta = spec.lock_in_sensitivity_beta.max_val(S::from_f64(0.5));
    let t_rem = spec.remaining_amortization_years.max_val(S::from_f64(1.0));

    let rate_gap = r_m - c0;
    let smooth_lock_gap =
        S::from_f64(0.5) * (rate_gap + (rate_gap * rate_gap + S::from_f64(1e-6)).sqrt());
    let cpr_lock = cpr0 * (-beta * rate_gap).exp();
    let eff_hazard = r_m + cpr_lock + S::one() / t_rem;
    let eff_dur = (S::one() - (-eff_hazard * t_rem).exp()) / eff_hazard;

    let cap_gain_pct = S::from_f64(100.0) * smooth_lock_gap * eff_dur;
    let pool_val_pct = S::from_f64(100.0) * (S::one() - rate_gap * eff_dur);

    GreenShovenMortgageLockInMetrics {
        borrower_lock_in_capital_gain_pct: cap_gain_pct,
        lock_in_attenuated_cpr: cpr_lock,
        lock_in_effective_duration_years: eff_dur,
        seasoned_pool_fair_value_pct: pool_val_pct,
    }
}

/// Configuration for the Titman & Torous (1989, *Journal of Finance*, 44(2), 345–373)
/// commercial mortgage contingent-claims default and prepayment spread model
/// (`evaluate_titman_torous_commercial_mortgage_contingent_claims`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanTorousCommercialMortgageSpec<S> {
    /// Commercial property loan-to-value ratio $LTV_0$ (e.g., 0.72).
    pub commercial_property_ltv: S,
    /// Commercial real estate asset return volatility $\sigma_V$ (e.g., 0.17).
    pub property_asset_volatility: S,
    /// Property net operating income (NOI) payout yield $\delta_{\text{NOI}}$ (e.g., 0.065).
    pub net_operating_income_yield: S,
    /// Interest rate volatility $\sigma_r$ (e.g., 0.014).
    pub interest_rate_volatility: S,
    /// Remaining balloon maturity $T$ (years, e.g., 7.0).
    pub remaining_balloon_maturity_years: S,
}

/// Output metrics for [`evaluate_titman_torous_commercial_mortgage_contingent_claims`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanTorousCommercialMortgageMetrics<S> {
    /// Risk-neutral balloon default distance-to-boundary $d_{\text{def}}$.
    pub distance_to_default_boundary: S,
    /// Contingent-claim commercial mortgage default spread (bps).
    pub commercial_default_spread_bps: S,
    /// Yield-maintenance / prepayment lock-out option residual spread (bps).
    pub prepayment_option_spread_bps: S,
    /// Equilibrium Titman–Torous commercial mortgage credit spread over Treasuries (bps).
    pub total_commercial_mortgage_spread_bps: S,
}

/// Evaluates the Titman & Torous (1989) two-factor contingent-claims valuation of commercial
/// mortgages, pricing the borrower's ruthless default option Driven by property value volatility
/// $\sigma_V$ and NOI cash-flow drain $\delta_{\text{NOI}}$ alongside interest-rate volatility $\sigma_r$.
#[inline]
pub fn evaluate_titman_torous_commercial_mortgage_contingent_claims<S: Real>(
    spec: &TitmanTorousCommercialMortgageSpec<S>,
) -> TitmanTorousCommercialMortgageMetrics<S> {
    let ltv = spec.commercial_property_ltv.max_val(S::from_f64(0.20));
    let sig_v = spec.property_asset_volatility.max_val(S::from_f64(1e-3));
    let noi = spec.net_operating_income_yield.max_val(S::from_f64(0.01));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(1e-4));
    let t_mat = spec
        .remaining_balloon_maturity_years
        .max_val(S::from_f64(0.5));

    let r_f = S::from_f64(0.045);
    let tot_var_rate = sig_v * sig_v + sig_r * sig_r;
    let tot_var = tot_var_rate * t_mat;
    let tot_vol = tot_var.sqrt();

    let d_def =
        ((S::one() / ltv).ln() + (r_f - noi - S::from_f64(0.5) * tot_var_rate) * t_mat) / tot_vol;
    let pd = (-d_def).norm_cdf();
    let lgd = S::from_f64(0.35) + S::from_f64(0.25) * ltv;

    let def_spread_bps = S::from_f64(10_000.0) * (lgd * pd) / t_mat;
    let prep_spread_bps = S::from_f64(10_000.0) * S::from_f64(0.18) * sig_r * (S::one() - pd);
    let total_spread_bps = def_spread_bps + prep_spread_bps;

    TitmanTorousCommercialMortgageMetrics {
        distance_to_default_boundary: d_def,
        commercial_default_spread_bps: def_spread_bps,
        prepayment_option_spread_bps: prep_spread_bps,
        total_commercial_mortgage_spread_bps: total_spread_bps,
    }
}

/// Configuration for the Caplin, Freeman & Tracy (1997, *Journal of Money, Credit and Banking*,
/// 29(4), 496–516) regional house-price collateral constraint and MBS refinancing suppression model
/// (`evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaplinFreemanTracyCollateralMbsSpec<S> {
    /// Unconstrained refinancing incentive CPR $CPR_{\text{uncon}}$ (e.g., 0.28).
    pub unconstrained_refinancing_cpr: S,
    /// Regional cumulative house price change $\Delta H_{\text{reg}}$ (e.g., -0.08).
    pub regional_house_price_change: S,
    /// Initial pool loan-to-value ratio $LTV_0$ (e.g., 0.84).
    pub initial_pool_ltv: S,
    /// Cross-sectional borrower house-price dispersion $\sigma_H$ (e.g., 0.14).
    pub regional_equity_dispersion: S,
    /// Underwriting maximum refinancing LTV threshold $LTV_{\max}$ (e.g., 0.90).
    pub underwriting_ltv_cap: S,
}

/// Output metrics for [`evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaplinFreemanTracyCollateralMbsMetrics<S> {
    /// Mark-to-market regional mortgage LTV ratio $LTV_t = LTV_0 / (1 + \Delta H_{\text{reg}})$.
    pub mark_to_market_regional_ltv: S,
    /// Probability that a borrower meets the collateral underwriting cap $\Phi((LTV_{\max} - LTV_t)/\sigma_H)$.
    pub collateral_qualification_probability: S,
    /// Collateral-constrained realized pool prepayment speed $CPR_{\text{realized}}$.
    pub collateral_constrained_cpr: S,
    /// Collateral-damage MBS premium extension surcharge (% of par).
    pub collateral_lock_in_premium_surcharge_pct: S,
}

/// Evaluates the Caplin, Freeman & Tracy (1997) "collateral damage" model of regional MBS
/// prepayment behaviour, demonstrating that falling regional house prices push borrowers above
/// the underwriting LTV cap $LTV_{\max}$, shutting off refinancing even when mortgage rates fall
/// and extending premium MBS cash flows.
#[inline]
pub fn evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing<S: Real>(
    spec: &CaplinFreemanTracyCollateralMbsSpec<S>,
) -> CaplinFreemanTracyCollateralMbsMetrics<S> {
    let cpr_u = spec
        .unconstrained_refinancing_cpr
        .max_val(S::from_f64(0.01));
    let dh = spec.regional_house_price_change.max_val(S::from_f64(-0.50));
    let ltv0 = spec.initial_pool_ltv.max_val(S::from_f64(0.20));
    let sig_h = spec.regional_equity_dispersion.max_val(S::from_f64(0.02));
    let ltv_cap = spec.underwriting_ltv_cap.max_val(S::from_f64(0.50));

    let mtm_ltv = ltv0 / (S::one() + dh);
    let z_qual = (ltv_cap - mtm_ltv) / sig_h;
    let p_qual = z_qual.norm_cdf();

    let cpr_real = S::from_f64(0.04) + (cpr_u - S::from_f64(0.04)) * p_qual;
    let cpr_drop = cpr_u - cpr_real;
    let surcharge_pct = S::from_f64(14.5) * cpr_drop;

    CaplinFreemanTracyCollateralMbsMetrics {
        mark_to_market_regional_ltv: mtm_ltv,
        collateral_qualification_probability: p_qual,
        collateral_constrained_cpr: cpr_real,
        collateral_lock_in_premium_surcharge_pct: surcharge_pct,
    }
}

/// Input specification for [`evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing`].
///
/// Reference: Hendershott, P. H., & Van Order, R. (1987), "Pricing Mortgages:
/// An Interpretation of the Models and Results",
/// *Journal of Financial Services Research*, 1(1), 19–55.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottVanOrderMortgageSpec<S: Real> {
    /// Contract mortgage coupon rate $c_{\text{mtg}} > 0$.
    pub contract_coupon_rate: S,
    /// Current par market mortgage rate $r_{\text{mkt}} > 0$.
    pub current_market_mortgage_rate: S,
    /// Interest rate volatility $\sigma_r > 0$.
    pub interest_rate_volatility: S,
    /// Proportional refinancing transaction cost / points $k_{\text{refi}} \in (0, 0.10)$.
    pub refinancing_transaction_cost_pct: S,
    /// Exogenous suboptimal mobility/turnover rate $\lambda_{\text{turn}} > 0$.
    pub exogenous_turnover_hazard: S,
}

/// Output metrics for [`evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottVanOrderMortgageMetrics<S: Real> {
    /// Non-callable straight amortizing mortgage value (% of par).
    pub straight_noncallable_value_pct: S,
    /// Embedded American prepayment call option value (% of par).
    pub embedded_prepayment_call_value_pct: S,
    /// Contingent-claims callable mortgage price (% of par).
    pub callable_mortgage_price_pct: S,
    /// Option-adjusted effective mortgage duration (years, can turn negative in low-rate regimes).
    pub effective_option_adjusted_duration: S,
}

/// Evaluates the Hendershott–Van Order (1987) contingent-claims mortgage valuation model
/// with refinancing transaction costs and negative convexity near the exercise boundary.
#[inline]
pub fn evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing<S: Real>(
    spec: &HendershottVanOrderMortgageSpec<S>,
) -> HendershottVanOrderMortgageMetrics<S> {
    let c = spec.contract_coupon_rate.max_val(S::from_f64(0.01));
    let r = spec
        .current_market_mortgage_rate
        .max_val(S::from_f64(0.005));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let k_cost = spec
        .refinancing_transaction_cost_pct
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.10));
    let turn = spec.exogenous_turnover_hazard.max_val(S::from_f64(0.01));

    let eff_maturity = S::from_f64(8.5) / (S::one() + S::from_f64(3.5) * turn);
    let r_p_turn = r + turn;
    let annuity = (S::one() - (-r_p_turn * eff_maturity).exp()) / r_p_turn;
    let c_m_r_ann = (c - r) * annuity;
    let straight_pct = S::from_f64(100.0) * (S::one() + c_m_r_ann);

    // Refinancing incentive net of annualized transaction cost
    let net_incentive = c_m_r_ann - k_cost;
    let vol_scale = sig_r * eff_maturity.sqrt() * annuity;
    let d_refi = net_incentive / vol_scale.max_val(S::from_f64(1e-4));
    let call_prob = d_refi.norm_cdf();
    let call_val_pct = S::from_f64(100.0)
        * (net_incentive * call_prob + vol_scale * d_refi.norm_pdf())
        * (S::one() - S::from_f64(0.25) * turn);

    let callable_pct = straight_pct - call_val_pct;
    let eff_dur =
        annuity * (S::one() - call_prob * (S::one() + S::from_f64(0.35) * sig_r / k_cost));

    HendershottVanOrderMortgageMetrics {
        straight_noncallable_value_pct: straight_pct,
        embedded_prepayment_call_value_pct: call_val_pct,
        callable_mortgage_price_pct: callable_pct,
        effective_option_adjusted_duration: eff_dur,
    }
}

/// Input specification for the McConnell & Singh (1994) rational prepayment and Collateralized
/// Mortgage Obligation (`CMO`) PAC vs companion tranche valuation model
/// (`evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSinghRationalCmoSpec<S: Real> {
    /// Underlying mortgage pool WAC coupon rate ($c_{\text{WAC}} > 0$).
    pub mortgage_pool_coupon_rate: S,
    /// Current prevailing refinancing mortgage rate ($r_{\text{mtg}} > 0$).
    pub prevailing_mortgage_rate: S,
    /// Interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Suboptimal background turnover/relocation prepayment rate ($\lambda_{\text{turn}} > 0$).
    pub background_turnover_cpr: S,
    /// Companion support tranche subordination share ($s_{\text{comp}} \in (0.05, 0.6)$).
    pub companion_support_share: S,
}

/// Output metrics for [`evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConnellSinghRationalCmoMetrics<S: Real> {
    /// Endogenous rational pool conditional prepayment rate (`CPR`).
    pub rational_pool_cpr: S,
    /// Option-adjusted spread (`OAS`) required on the PAC tranche in bps.
    pub pac_tranche_oas_bps: S,
    /// Option-adjusted spread (`OAS`) required on the companion support tranche in bps.
    pub companion_tranche_oas_bps: S,
    /// Companion-minus-PAC convexity risk premium spread in bps ($> 0$).
    pub companion_convexity_surcharge_bps: S,
}

/// Evaluates the McConnell & Singh (1994) rational mortgage prepayment and CMO PAC/companion
/// tranche valuation model (*Journal of Finance* 49(3), 891-921).
#[inline]
pub fn evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation<S: Real>(
    spec: &McConnellSinghRationalCmoSpec<S>,
) -> McConnellSinghRationalCmoMetrics<S> {
    let wac = spec.mortgage_pool_coupon_rate.max_val(S::from_f64(0.01));
    let r_m = spec.prevailing_mortgage_rate.max_val(S::from_f64(0.01));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let turn = spec.background_turnover_cpr.max_val(S::from_f64(0.01));
    let s_comp = spec
        .companion_support_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.60));

    let refi_incentive = (wac - r_m - S::from_f64(0.5) * sig_r) / sig_r;
    let refi_prob = refi_incentive.norm_cdf();
    let rational_pool_cpr = turn + (S::from_f64(0.45) - turn) * refi_prob;
    // PAC collar absorbs prepayment variability up to companion exhaustion:
    let collar_protection = s_comp / (S::from_f64(0.15) + s_comp);
    let pool_convexity_cost_bps =
        S::from_f64(8500.0) * sig_r * rational_pool_cpr * (S::one() + S::from_f64(0.5) * refi_prob);
    let pac_tranche_oas_bps =
        pool_convexity_cost_bps * (S::one() - S::from_f64(0.75) * collar_protection);
    let companion_tranche_oas_bps =
        pool_convexity_cost_bps * (S::one() + S::from_f64(0.85) / s_comp);
    let companion_convexity_surcharge_bps = companion_tranche_oas_bps - pac_tranche_oas_bps;

    McConnellSinghRationalCmoMetrics {
        rational_pool_cpr,
        pac_tranche_oas_bps,
        companion_tranche_oas_bps,
        companion_convexity_surcharge_bps,
    }
}
