use ql_ad::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GairatPolalaCheyetteCapletSpec<T: Real = f64> {
    pub forward_rate: T,
    pub strike_rate: T,
    pub fixing_time_t1: T,
    pub payment_time_t2: T,
    pub mean_reversion_kappa: T,
    pub initial_sigma0: T,
    pub initial_skew_b: T,
    pub target_atm_normal_vol: T,
    pub target_otm_normal_vol: T,
    pub discount_factor_t2: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GairatPolalaCheyetteCapletReport<T: Real = f64> {
    pub deterministic_auxiliary_y_bar: T,
    pub bond_vol_factor_b: T,
    pub pre_calibration_normal_vol: T,
    pub calibrated_sigma0: T,
    pub calibrated_skew_b: T,
    pub calibrated_normal_vol: T,
    pub bachelier_caplet_pv: T,
    pub calibration_rmse: T,
}
// (1 - exp(-x))/x, with generic tangents at x = 0.
pub(crate) fn decay_integral_ratio<T: Real>(x: T) -> T {
    if x.val().abs() < 1.0 {
        let mut term = T::one();
        let mut sum = term;
        for n in 1..=24 {
            term *= -x / (n + 1) as f64;
            sum += term;
        }
        sum
    } else {
        (T::one() - (-x).exp()) / x
    }
}

/// Positive-forward local-vol approximation; finite strikes may lie on either side.
/// Panics on invalid times, negative kappa or nonpositive calibration targets.
pub fn evaluate_gairat_polala_cheyette_local_vol_caplet<T: Real>(
    s: &GairatPolalaCheyetteCapletSpec<T>,
) -> GairatPolalaCheyetteCapletReport<T> {
    assert!(
        [
            s.forward_rate,
            s.strike_rate,
            s.fixing_time_t1,
            s.payment_time_t2,
            s.mean_reversion_kappa,
            s.initial_sigma0,
            s.initial_skew_b,
            s.target_atm_normal_vol,
            s.target_otm_normal_vol,
            s.discount_factor_t2,
        ]
        .iter()
        .all(|x| x.all_lanes_finite()),
        "finite caplet inputs required"
    );
    assert!(
        s.forward_rate.val() > 0.0
            && s.fixing_time_t1.val() >= 0.0
            && s.payment_time_t2.val() > s.fixing_time_t1.val()
            && s.mean_reversion_kappa.val() >= 0.0
            && s.initial_sigma0.val() >= 0.0
            && s.target_atm_normal_vol.val() > 0.0
            && s.target_otm_normal_vol.val() > 0.0
            && s.discount_factor_t2.val() > 0.0,
        "positive forward, accrual, target vols and discount; nonnegative fixing time, kappa and sigma required"
    );
    let k = s.mean_reversion_kappa;
    let t = s.fixing_time_t1;
    let tau = s.payment_time_t2 - t;
    let q_over_t = decay_integral_ratio(k * t * 2.0);
    let q = t * q_over_t;
    let unit_y_over_t = q_over_t
        * (T::one()
            + s.initial_skew_b * s.initial_skew_b * s.initial_sigma0 * s.initial_sigma0 * q * 1.5);
    let y = t * s.initial_sigma0 * s.initial_sigma0 * unit_y_over_t;
    let b = tau * decay_integral_ratio(k * tau);
    let scale = (T::one() + tau * s.forward_rate) / tau * b;
    let dk_rel = (s.strike_rate - s.forward_rate) / s.forward_rate;
    let pre = scale
        * s.initial_sigma0
        * unit_y_over_t.sqrt()
        * (T::one() + s.initial_skew_b * b * dk_rel * 0.5);
    // ATM does not identify skew. Nearby strikes use a signed denominator floor.
    let dk_safe = if dk_rel.val().abs() < 1e-6 {
        T::from_f64(if dk_rel.val() < 0.0 { -1e-6 } else { 1e-6 })
    } else {
        dk_rel
    };
    let atm_target = s.target_atm_normal_vol;
    let cal_skew = if dk_rel.val() == 0.0 {
        T::zero()
    } else {
        (s.target_otm_normal_vol / atm_target - T::one()) * 2.0 / (b * dk_safe)
    };
    // Work per unit fixing time to retain the exact t1 = 0 limit.
    let y_target_over_t = (atm_target / scale) * (atm_target / scale);
    let disc_y = (T::one() + cal_skew * cal_skew * t * y_target_over_t * 6.0).sqrt();
    let u_over_t = y_target_over_t * 2.0 / (T::one() + disc_y);
    let cal_sigma = (u_over_t / q_over_t).sqrt();
    let atm_cal = scale * (u_over_t * (T::one() + cal_skew * cal_skew * t * u_over_t * 1.5)).sqrt();
    let cal_vol = atm_cal * (T::one() + cal_skew * b * dk_rel * 0.5);
    let intrinsic = s.forward_rate - s.strike_rate;
    let pv = s.discount_factor_t2
        * tau
        * if t.val() == 0.0 {
            intrinsic.max_val(T::zero())
        } else {
            let std_n = cal_vol * t.sqrt();
            let d = intrinsic / std_n;
            intrinsic * d.norm_cdf() + std_n * d.norm_pdf()
        };
    let rmse = (((cal_vol - s.target_otm_normal_vol) * (cal_vol - s.target_otm_normal_vol)
        + (atm_cal - s.target_atm_normal_vol) * (atm_cal - s.target_atm_normal_vol))
        / T::from_f64(2.0)
        + T::from_f64(1e-24))
    .sqrt();
    GairatPolalaCheyetteCapletReport {
        deterministic_auxiliary_y_bar: y,
        bond_vol_factor_b: b,
        pre_calibration_normal_vol: pre,
        calibrated_sigma0: cal_sigma,
        calibrated_skew_b: cal_skew,
        calibrated_normal_vol: cal_vol,
        bachelier_caplet_pv: pv,
        calibration_rmse: rmse,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJusselinQuadraticRoughHestonSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub hurst_h: T,
    pub weight_a: T,
    pub asymmetry_center_b: T,
    pub floor_variance_c: T,
    pub initial_state_z0: T,
    pub kernel_eta: T,
    pub mean_reversion_lambda: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJusselinQuadraticRoughHestonReport<T: Real = f64> {
    pub instantaneous_variance_v0: T,
    pub variance_feedback_slope: T,
    pub zumbach_time_reversal_asymmetry: T,
    pub qrh_atm_implied_vol: T,
    pub qrh_atm_skew: T,
    pub qrh_atm_curvature: T,
    pub qrh_strike_implied_vol: T,
    pub qrh_call_price: T,
}
pub fn evaluate_gatheral_jusselin_quadratic_rough_heston<T: Real>(
    s: &GatheralJusselinQuadraticRoughHestonSpec<T>,
) -> GatheralJusselinQuadraticRoughHestonReport<T> {
    let v = s.weight_a
        * (s.initial_state_z0 - s.asymmetry_center_b)
        * (s.initial_state_z0 - s.asymmetry_center_b)
        + s.floor_variance_c;
    let slope = T::from_f64(2.0) * s.weight_a * (s.initial_state_z0 - s.asymmetry_center_b);
    let h_plus = s.hurst_h + T::from_f64(0.5);
    let t_h = s.expiry.max_val(T::from_f64(1e-8)).pow(h_plus);
    let mr_damp = T::one()
        / (T::one()
            + s.mean_reversion_lambda.max_val(T::zero()) * t_h
            + T::from_f64(0.5) * s.mean_reversion_lambda * s.mean_reversion_lambda * t_h * t_h);
    let gamma_h32 = T::from_f64(0.886226925452758)
        * (T::one() + T::from_f64(0.45) * s.hurst_h + T::from_f64(0.15) * s.hurst_h * s.hurst_h);
    let asym = s.weight_a * s.asymmetry_center_b * s.kernel_eta * t_h * mr_damp
        / (gamma_h32 * v.max_val(T::from_f64(1e-8)));
    let v_eff = s.floor_variance_c + (v - s.floor_variance_c) * mr_damp;
    let atm = v_eff.max_val(T::from_f64(1e-12)).sqrt();
    let skew = slope * s.kernel_eta * mr_damp / (T::from_f64(2.0) * atm.max_val(T::from_f64(1e-8)));
    let curv = T::from_f64(2.0) * s.weight_a * s.kernel_eta * s.kernel_eta * mr_damp;
    let k = (s.strike / s.forward.max_val(T::from_f64(1e-8))).ln();
    let iv =
        (atm * (T::one() + skew * k + T::from_f64(0.5) * curv * k * k)).max_val(T::from_f64(1e-8));
    let vs = iv * s.expiry.sqrt();
    let d1 = (-k + T::from_f64(0.5) * iv * iv * s.expiry) / vs.max_val(T::from_f64(1e-8));
    let d2 = d1 - vs;
    let call = s.forward * d1.norm_cdf() - s.strike * d2.norm_cdf();
    GatheralJusselinQuadraticRoughHestonReport {
        instantaneous_variance_v0: v,
        variance_feedback_slope: slope,
        zumbach_time_reversal_asymmetry: asym,
        qrh_atm_implied_vol: atm,
        qrh_atm_skew: skew,
        qrh_atm_curvature: curv,
        qrh_strike_implied_vol: iv,
        qrh_call_price: call,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchilitSloanDechowDichevQualitySpec<T: Real = f64> {
    pub revenue_0: T,
    pub revenue_1: T,
    pub cogs_0: T,
    pub cogs_1: T,
    pub accounts_receivable_0: T,
    pub accounts_receivable_1: T,
    pub inventory_0: T,
    pub inventory_1: T,
    pub accounts_payable_0: T,
    pub accounts_payable_1: T,
    pub net_operating_assets_0: T,
    pub net_operating_assets_1: T,
    pub net_income_1: T,
    pub cfo_prev: T,
    pub cfo_curr: T,
    pub cfo_next: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchilitSloanDechowDichevQualityReport<T: Real = f64> {
    pub days_sales_outstanding_1: T,
    pub days_inventory_on_hand_1: T,
    pub days_payable_outstanding_1: T,
    pub cash_conversion_cycle_0: T,
    pub cash_conversion_cycle_1: T,
    pub ccc_deterioration_days: T,
    pub sloan_balance_sheet_accrual_ratio: T,
    pub cash_flow_accrual_ratio: T,
    pub dechow_dichev_accrual_residual: T,
    pub schilit_shenanigan_composite_z: T,
}
pub fn evaluate_schilit_sloan_dechow_dichev_earnings_quality<T: Real>(
    s: &SchilitSloanDechowDichevQualitySpec<T>,
) -> SchilitSloanDechowDichevQualityReport<T> {
    let cogs1_safe = s.cogs_1.max_val(T::from_f64(1e-8));
    let cogs0_safe = s.cogs_0.max_val(T::from_f64(1e-8));
    let dso1 =
        T::from_f64(365.0) * s.accounts_receivable_1 / s.revenue_1.max_val(T::from_f64(1e-8));
    let dio1 = T::from_f64(365.0) * s.inventory_1 / cogs1_safe;
    let dpo1 = T::from_f64(365.0) * s.accounts_payable_1 / cogs1_safe;
    let ccc1 = dso1 + dio1 - dpo1;
    let dso0 =
        T::from_f64(365.0) * s.accounts_receivable_0 / s.revenue_0.max_val(T::from_f64(1e-8));
    let dio0 = T::from_f64(365.0) * s.inventory_0 / cogs0_safe;
    let dpo0 = T::from_f64(365.0) * s.accounts_payable_0 / cogs0_safe;
    let ccc0 = dso0 + dio0 - dpo0;
    let noa_avg = (s.net_operating_assets_1 + s.net_operating_assets_0) / T::from_f64(2.0);
    let noa_avg_safe = noa_avg.abs().max_val(T::from_f64(1e-8));
    let sloan = (s.net_operating_assets_1 - s.net_operating_assets_0) / noa_avg_safe;
    let cfo_ratio = (s.net_income_1 - s.cfo_curr)
        / (s.net_income_1.abs() + noa_avg.abs()).max_val(T::from_f64(1e-8));
    let delta_wc = (s.accounts_receivable_1 - s.accounts_receivable_0)
        + (s.inventory_1 - s.inventory_0)
        - (s.accounts_payable_1 - s.accounts_payable_0);
    let wc_accrual_scaled = delta_wc / noa_avg_safe;
    let dd_pred = (T::from_f64(0.20) * s.cfo_prev - T::from_f64(0.50) * s.cfo_curr
        + T::from_f64(0.20) * s.cfo_next)
        / noa_avg_safe;
    let resid =
        ((wc_accrual_scaled - dd_pred) * (wc_accrual_scaled - dd_pred) + T::from_f64(1e-24)).sqrt();
    let ccc_diff = ((ccc1 - ccc0) * (ccc1 - ccc0) + T::from_f64(1e-24)).sqrt();
    let sloan_abs = (sloan * sloan + T::from_f64(1e-24)).sqrt();
    let cfo_abs = (cfo_ratio * cfo_ratio + T::from_f64(1e-24)).sqrt();
    let z = ccc_diff / T::from_f64(365.0) + sloan_abs + cfo_abs + resid;
    SchilitSloanDechowDichevQualityReport {
        days_sales_outstanding_1: dso1,
        days_inventory_on_hand_1: dio1,
        days_payable_outstanding_1: dpo1,
        cash_conversion_cycle_0: ccc0,
        cash_conversion_cycle_1: ccc1,
        ccc_deterioration_days: ccc1 - ccc0,
        sloan_balance_sheet_accrual_ratio: sloan,
        cash_flow_accrual_ratio: cfo_ratio,
        dechow_dichev_accrual_residual: resid,
        schilit_shenanigan_composite_z: z,
    }
}
// Piazzesi & Swanson (2008) & Gürkaynak–Sack–Wright (2007) FOMC Fed-Funds Futures
// Rate-Hike Probability Tree & Risk-Adjusted Policy Path Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSwansonFomcFuturesHikeSpec<T: Real = f64> {
    pub current_target_fed_funds_r0: T,
    pub futures_implied_month_avg_rate_f0: T,
    pub meeting_day_of_month_d: T,
    pub total_days_in_month_n: T,
    pub standard_hike_step_delta: T,
    pub piazzesi_swanson_term_premium_bps: T,
    pub next_meeting_futures_rate_f1: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSwansonFomcFuturesHikeReport<T: Real = f64> {
    pub implied_post_meeting_rate_q: T,
    pub risk_neutral_hike_probability_q: T,
    pub physical_post_meeting_rate_p: T,
    pub physical_hike_probability_p: T,
    pub risk_premium_probability_wedge: T,
    /// At p=0 or p=1 the value and jet are zero by boundary convention;
    /// the standard deviation has no finite derivative with respect to p there.
    pub policy_rate_bernoulli_std_bps: T,
    pub cumulative_two_meeting_expected_hikes: T,
}

pub fn evaluate_piazzesi_swanson_fomc_futures_hike_tree<T: Real>(
    spec: &PiazzesiSwansonFomcFuturesHikeSpec<T>,
) -> PiazzesiSwansonFomcFuturesHikeReport<T> {
    let r0 = spec.current_target_fed_funds_r0;
    let f0 = spec.futures_implied_month_avg_rate_f0;
    let n_days = spec.total_days_in_month_n.max_val(T::from_f64(28.0));
    let d_meet = spec
        .meeting_day_of_month_d
        .max_val(T::one())
        .min_val(n_days - T::one());
    let step = spec.standard_hike_step_delta.max_val(T::from_f64(0.0005));

    // Gürkaynak-Sack-Wright (2007) intra-month day-weight decomposition:
    // F_0 = (d / N) * r_0 + ((N - d) / N) * E^Q[r_1]
    let w_pre = d_meet / n_days;
    let w_post = (n_days - d_meet) / n_days;
    let r1_q = (f0 - w_pre * r0) / w_post;
    let prob_q = ((r1_q - r0) / step).max_val(T::zero()).min_val(T::one());

    // Piazzesi-Swanson (2008) risk-premium adjustment: E^P[r_1] = E^Q[r_1] - xi_t:
    let xi = spec.piazzesi_swanson_term_premium_bps * T::from_f64(1e-4);
    let r1_p = r1_q - xi;
    let prob_p = ((r1_p - r0) / step).max_val(T::zero()).min_val(T::one());
    let wedge = prob_q - prob_p;

    let var_bernoulli = prob_p * (T::one() - prob_p);
    let std_bps = if var_bernoulli.val() == 0.0 {
        T::zero()
    } else {
        step * var_bernoulli.sqrt() * T::from_f64(1e4)
    };
    let two_meeting_hikes = (spec.next_meeting_futures_rate_f1 - xi - r0) / step;

    PiazzesiSwansonFomcFuturesHikeReport {
        implied_post_meeting_rate_q: r1_q,
        risk_neutral_hike_probability_q: prob_q,
        physical_post_meeting_rate_p: r1_p,
        physical_hike_probability_p: prob_p,
        risk_premium_probability_wedge: wedge,
        policy_rate_bernoulli_std_bps: std_bps,
        cumulative_two_meeting_expected_hikes: two_meeting_hikes,
    }
}
// Adrian, Crump & Moench (2013, `ACM`) & Cochrane–Piazzesi (2005) Tent-Factor
// Return-Forecasting & 10Y Affine Term Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcmCochranePiazzesiTermPremiumSpec<T: Real = f64> {
    pub forward_rates_1y_to_5y: [T; 5],
    pub tent_weights_gamma: [T; 5],
    pub long_run_neutral_short_rate_r_star: T,
    pub physical_var_mean_reversion_phi: T,
    pub market_price_of_level_risk_lambda0: T,
    pub market_price_of_slope_risk_lambda1: T,
    pub horizon_years_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcmCochranePiazzesiTermPremiumReport<T: Real = f64> {
    pub cochrane_piazzesi_tent_factor_cp: T,
    pub expectations_hypothesis_10y_yield: T,
    pub acm_10y_term_premium: T,
    pub fitted_10y_nominal_yield: T,
    pub expected_1y_excess_bond_return: T,
}

pub fn evaluate_acm_cochrane_piazzesi_affine_term_premium<T: Real>(
    spec: &AcmCochranePiazzesiTermPremiumSpec<T>,
) -> AcmCochranePiazzesiTermPremiumReport<T> {
    let f = spec.forward_rates_1y_to_5y;
    let g = spec.tent_weights_gamma;
    let n = spec.horizon_years_n.max_val(T::one());
    let phi = spec
        .physical_var_mean_reversion_phi
        .max_val(T::from_f64(0.05));

    // Cochrane-Piazzesi (2005) tent-shaped linear combination of 1Y..5Y forward rates:
    let mut cp_factor = T::zero();
    for i in 0..5 {
        cp_factor += g[i] * f[i];
    }

    // Physical P-measure Expectations Hypothesis average short rate over [0, N]:
    let r0 = f[0];
    let r_star = spec.long_run_neutral_short_rate_r_star;
    let p_decay = (T::one() - (-phi * n).exp()) / (phi * n);
    let eh_yield = r_star + (r0 - r_star) * p_decay;

    // Slope factor (5Y forward minus 1Y spot) + CP tent factor drive the ACM term premium:
    let slope = f[4] - f[0];
    let term_premium = spec.market_price_of_level_risk_lambda0 * cp_factor
        + spec.market_price_of_slope_risk_lambda1 * slope * (T::one() - p_decay);

    let y10 = eh_yield + term_premium;
    let exp_excess_ret = cp_factor + T::from_f64(0.5) * term_premium * n;

    AcmCochranePiazzesiTermPremiumReport {
        cochrane_piazzesi_tent_factor_cp: cp_factor,
        expectations_hypothesis_10y_yield: eh_yield,
        acm_10y_term_premium: term_premium,
        fitted_10y_nominal_yield: y10,
        expected_1y_excess_bond_return: exp_excess_ret,
    }
}
