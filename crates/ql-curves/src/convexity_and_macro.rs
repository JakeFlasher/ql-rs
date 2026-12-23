use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

#[derive(Clone, Debug, PartialEq)]
pub struct RomerVeronesiTaylorRuleMacroCurveSpec<T: Real = f64> {
    pub natural_real_rate_r_star: T,
    pub inflation_target_pi_star: T,
    pub current_inflation: T,
    pub current_output_gap: T,
    pub taylor_inflation_weight_phi_pi: T,
    pub taylor_output_weight_phi_y: T,
    pub inflation_mean_reversion: T,
    pub output_gap_mean_reversion: T,
    pub inflation_vol: T,
    pub output_gap_vol: T,
    pub market_price_of_inflation_risk: T,
    pub zlb_floor_rate: T,
    pub maturities: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RomerVeronesiTaylorRuleMacroCurveReport<T: Real = f64> {
    pub unconstrained_taylor_shadow_rate: T,
    pub zlb_constrained_policy_rate: T,
    pub macro_affine_zero_yields: Vec<T>,
    pub expectations_hypothesis_yields: Vec<T>,
    pub macro_term_premia_bps: Vec<T>,
    pub yield_inflation_beta_10y: T,
    pub yield_output_gap_beta_10y: T,
}
pub fn evaluate_romer_veronesi_taylor_rule_macro_yield_curve<T: Real>(
    s: &RomerVeronesiTaylorRuleMacroCurveSpec<T>,
) -> RomerVeronesiTaylorRuleMacroCurveReport<T> {
    let shadow = s.natural_real_rate_r_star
        + s.inflation_target_pi_star
        + s.taylor_inflation_weight_phi_pi * (s.current_inflation - s.inflation_target_pi_star)
        + s.taylor_output_weight_phi_y * s.current_output_gap;
    let policy = shadow.max_val(s.zlb_floor_rate);
    let mut affine = Vec::with_capacity(s.maturities.len());
    let mut eh = Vec::with_capacity(s.maturities.len());
    let mut premia = Vec::with_capacity(s.maturities.len());
    let b_load = |kappa: T, tau: T| -> T {
        let kt = (kappa * tau).max_val(T::from_f64(1e-8));
        (T::one() - (-kt).exp()) / kt
    };
    for &t in &s.maturities {
        let bi_t = b_load(s.inflation_mean_reversion, t);
        let by_t = b_load(s.output_gap_mean_reversion, t);
        let expected = s.natural_real_rate_r_star
            + s.inflation_target_pi_star
            + s.taylor_inflation_weight_phi_pi
                * (s.current_inflation - s.inflation_target_pi_star)
                * bi_t
            + s.taylor_output_weight_phi_y * s.current_output_gap * by_t;
        let risk = s.market_price_of_inflation_risk
            * s.inflation_vol
            * s.inflation_vol
            * (T::one() - bi_t)
            + s.output_gap_vol * s.output_gap_vol * (T::one() - by_t) * T::from_f64(0.5);
        let y = expected + risk;
        affine.push(y);
        eh.push(expected);
        premia.push(risk * T::from_f64(10_000.0));
    }
    let horizon = T::from_f64(10.0);
    let bi = s.taylor_inflation_weight_phi_pi * b_load(s.inflation_mean_reversion, horizon);
    let by = s.taylor_output_weight_phi_y * b_load(s.output_gap_mean_reversion, horizon);
    RomerVeronesiTaylorRuleMacroCurveReport {
        unconstrained_taylor_shadow_rate: shadow,
        zlb_constrained_policy_rate: policy,
        macro_affine_zero_yields: affine,
        expectations_hypothesis_yields: eh,
        macro_term_premia_bps: premia,
        yield_inflation_beta_10y: bi,
        yield_output_gap_beta_10y: by,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct FabozziKeyRateLscImmunizationSpec<T: Real = f64> {
    pub cashflow_tenors: Vec<T>,
    pub cashflows: Vec<T>,
    pub zero_rates: Vec<T>,
    pub key_rate_tenors: Vec<T>,
    pub ns_decay_lambda: T,
    pub liability_horizon_years: T,
    pub barbell_short_tenor: T,
    pub barbell_long_tenor: T,
    pub twist_slope_shock_bps: T,
    pub butterfly_curvature_shock_bps: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FabozziKeyRateLscImmunizationReport<T: Real = f64> {
    pub bond_present_value: T,
    pub fisher_weil_duration: T,
    pub key_rate_durations: Vec<T>,
    pub krd_partition_unity_error: T,
    pub lsc_level_duration: T,
    pub lsc_slope_duration: T,
    pub lsc_curvature_duration: T,
    pub barbell_short_weight: T,
    pub barbell_convexity_advantage: T,
    pub non_parallel_shock_pnl_pct: T,
}

pub fn evaluate_fabozzi_tuckman_key_rate_and_lsc_immunization<T: Real>(
    s: &FabozziKeyRateLscImmunizationSpec<T>,
) -> FabozziKeyRateLscImmunizationReport<T> {
    let n = s
        .cashflow_tenors
        .len()
        .min(s.cashflows.len())
        .min(s.zero_rates.len());
    assert!(n > 0 && !s.key_rate_tenors.is_empty());
    let mut pv = T::zero();
    let mut dur_num = T::zero();
    let mut conv_num = T::zero();
    let mut lsc_slope = T::zero();
    let mut lsc_curv = T::zero();
    let lambda = s.ns_decay_lambda.max_val(T::from_f64(1e-12));
    let mut krd_num = vec![T::zero(); s.key_rate_tenors.len()];
    for i in 0..n {
        let tau = s.cashflow_tenors[i];
        let pv_cf = s.cashflows[i] * (-s.zero_rates[i] * tau).exp();
        pv += pv_cf;
        dur_num += tau * pv_cf;
        conv_num += tau * tau * pv_cf;
        let x = lambda * tau;
        let e = (-x).exp();
        let l2 = ql_math::ou_moments::decay_ratio(x);
        let l3 = ns_curvature_loading(x, l2, e);
        lsc_slope += tau * l2 * pv_cf;
        lsc_curv += tau * l3 * pv_cf;
        for k in 0..s.key_rate_tenors.len() {
            let tk = s.key_rate_tenors[k];
            let w = if (k == 0 && tau <= tk) || (k + 1 == s.key_rate_tenors.len() && tau >= tk) {
                T::one()
            } else if k > 0 && tau >= s.key_rate_tenors[k - 1] && tau <= tk {
                (tau - s.key_rate_tenors[k - 1])
                    / (tk - s.key_rate_tenors[k - 1]).max_val(T::from_f64(1e-12))
            } else if k + 1 < s.key_rate_tenors.len()
                && tau >= tk
                && tau <= s.key_rate_tenors[k + 1]
            {
                (s.key_rate_tenors[k + 1] - tau)
                    / (s.key_rate_tenors[k + 1] - tk).max_val(T::from_f64(1e-12))
            } else {
                T::zero()
            };
            krd_num[k] += tau * w * pv_cf;
        }
    }
    let den = pv.abs().max_val(T::from_f64(1e-12));
    let duration = dur_num / den;
    for v in &mut krd_num {
        *v /= den;
    }
    let sum_krd = krd_num.iter().fold(T::zero(), |a, &b| a + b);
    let short = s.barbell_short_tenor;
    let long = s.barbell_long_tenor;
    let horizon = s.liability_horizon_years;
    let ws = (long - horizon) / (long - short).max_val(T::from_f64(1e-12));
    let barbell_conv = ws * short * short + (T::one() - ws) * long * long;
    let bullet_conv = horizon * horizon;
    let non_parallel = -(lsc_slope / den * s.twist_slope_shock_bps * T::from_f64(1e-4)
        + lsc_curv / den * s.butterfly_curvature_shock_bps * T::from_f64(1e-4));
    FabozziKeyRateLscImmunizationReport {
        bond_present_value: pv,
        fisher_weil_duration: duration,
        key_rate_durations: krd_num,
        krd_partition_unity_error: (duration - sum_krd).abs(),
        lsc_level_duration: duration,
        lsc_slope_duration: lsc_slope / den,
        lsc_curvature_duration: lsc_curv / den,
        barbell_short_weight: ws,
        barbell_convexity_advantage: barbell_conv - bullet_conv,
        non_parallel_shock_pnl_pct: non_parallel,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct BrigoMercurioRebonatoCmsSpec<T: Real = f64> {
    pub fixing_tenors: Vec<T>,
    pub accrual_taus: Vec<T>,
    pub forward_rates: Vec<T>,
    pub discount_factors: Vec<T>,
    pub forward_vols: Vec<T>,
    pub corr_decay_beta: T,
    pub option_expiry: T,
    pub swaption_strike: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoMercurioRebonatoCmsReport<T: Real = f64> {
    pub swap_annuity_pv01: T,
    pub forward_swap_rate: T,
    pub rebonato_lmm_swaption_vol: T,
    pub hagan_annuity_convexity_ratio: T,
    pub cms_convexity_adjustment_bps: T,
    pub convexity_adjusted_cms_rate: T,
    pub black76_payer_swaption_pv: T,
    pub weights_sum_conservation_error: T,
}
pub fn evaluate_brigo_mercurio_rebonato_swaption_and_cms<T: Real>(
    s: &BrigoMercurioRebonatoCmsSpec<T>,
) -> BrigoMercurioRebonatoCmsReport<T> {
    let n = s.accrual_taus.len();
    let mut a = T::zero();
    let mut sw = T::zero();
    let mut tau_sum = T::zero();
    for i in 0..n {
        tau_sum += s.accrual_taus[i];
        a += s.accrual_taus[i] * s.discount_factors[i];
        sw += s.accrual_taus[i] * s.discount_factors[i] * s.forward_rates[i];
    }
    let sw = sw / a;
    let weights: Vec<T> = (0..n)
        .map(|i| s.accrual_taus[i] * s.discount_factors[i] / a)
        .collect();
    let mut var = T::zero();
    let mut ws = T::zero();
    for i in 0..n {
        let wi = weights[i];
        ws += wi;
        for j in 0..n {
            let wj = weights[j];
            let d = if i == j {
                T::zero()
            } else {
                let z = s.fixing_tenors[i] - s.fixing_tenors[j];
                (z * z + T::from_f64(1e-30)).sqrt()
            };
            let rho = (-(s.corr_decay_beta * d)).exp();
            var += wi
                * wj
                * s.forward_rates[i]
                * s.forward_rates[j]
                * rho
                * s.forward_vols[i]
                * s.forward_vols[j]
                / (sw * sw);
        }
    }
    let vol = var.sqrt();
    let x = sw.max_val(T::from_f64(1e-8));
    let one = T::one();
    let nf = T::from_f64(n as f64);
    let tau = (tau_sum / nf).max_val(T::from_f64(1e-8));
    let u = one + tau * x;
    let p_neg_n = u.powf(-(n as f64));
    let p_neg_n1 = p_neg_n / u;
    let p_neg_n2 = p_neg_n1 / u;
    let g = (one - p_neg_n) / x;
    let gp = (nf * tau * p_neg_n1 - g) / x;
    let gpp = -(nf * (nf + one) * tau * tau * p_neg_n2) / x - T::from_f64(2.0) * gp / x;
    let ratio = -(gpp / gp);
    let adj = T::from_f64(0.5) * x * x * ratio * ((vol * vol * s.option_expiry).exp() - one);
    let cms = x + adj;
    let sqrt_expiry = s.option_expiry.sqrt();
    let d1 = ((sw / s.swaption_strike).ln() + T::from_f64(0.5) * vol * vol * s.option_expiry)
        / (vol * sqrt_expiry);
    let d2 = d1 - vol * sqrt_expiry;
    let pv = a * (sw * d1.norm_cdf() - s.swaption_strike * d2.norm_cdf());
    BrigoMercurioRebonatoCmsReport {
        swap_annuity_pv01: a,
        forward_swap_rate: sw,
        rebonato_lmm_swaption_vol: vol,
        hagan_annuity_convexity_ratio: ratio,
        cms_convexity_adjustment_bps: adj * T::from_f64(10000.0),
        convexity_adjusted_cms_rate: cms,
        black76_payer_swaption_pv: pv,
        weights_sum_conservation_error: (ws - one).abs(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoTuckmanNssKeyRateDurationSpec<T: Real = f64> {
    pub beta0_level: T,
    pub beta1_slope: T,
    pub beta2_hump1: T,
    pub beta3_hump2: T,
    pub tau1_decay: T,
    pub tau2_decay: T,
    pub eval_maturity: T,
    pub cashflow_weights_2y_5y_10y: [T; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoTuckmanNssKeyRateDurationReport<T: Real = f64> {
    pub short_rate_limit_r0: T,
    pub asymptotic_long_rate: T,
    pub nss_zero_yield_at_eval: T,
    pub nss_instantaneous_forward_at_eval: T,
    pub forward_zero_differential_error: T,
    pub key_rate_durations_2y_5y_10y: [T; 3],
    pub total_fisher_weil_duration: T,
    pub krd_sum_conservation_error: T,
}

#[inline]
fn ns_curvature_loading<T: Real>(u: T, l1: T, e: T) -> T {
    if u.val().abs() <= 0.5 {
        u * (l1 - ql_math::ou_moments::decay_moment2(u))
    } else {
        l1 - e
    }
}

fn evaluate_brigo_tuckman_nss_and_key_rate_durations_nss_zero_and_fwd<T: Real>(
    b0: T,
    b1: T,
    b2: T,
    b3: T,
    tau1: T,
    tau2: T,
    m: T,
) -> (T, T) {
    let u1 = m / tau1.max_val(T::from_f64(1e-8));
    let u2 = m / tau2.max_val(T::from_f64(1e-8));
    let e1 = (-u1).exp();
    let e2 = (-u2).exp();
    let l1_1 = ql_math::ou_moments::decay_ratio(u1);
    let l2_1 = ns_curvature_loading(u1, l1_1, e1);
    let l1_2 = ql_math::ou_moments::decay_ratio(u2);
    let l2_2 = ns_curvature_loading(u2, l1_2, e2);
    let y = b0 + b1 * l1_1 + b2 * l2_1 + b3 * l2_2;
    let f = b0 + b1 * e1 + b2 * u1 * e1 + b3 * u2 * e2;
    (y, f)
}

pub fn evaluate_brigo_tuckman_nss_and_key_rate_durations<T: Real>(
    spec: &BrigoTuckmanNssKeyRateDurationSpec<T>,
) -> BrigoTuckmanNssKeyRateDurationReport<T> {
    let m = spec.eval_maturity.max_val(T::from_f64(1e-6));
    let (y_eval, f_eval) = evaluate_brigo_tuckman_nss_and_key_rate_durations_nss_zero_and_fwd(
        spec.beta0_level,
        spec.beta1_slope,
        spec.beta2_hump1,
        spec.beta3_hump2,
        spec.tau1_decay,
        spec.tau2_decay,
        m,
    );
    let dm = T::from_f64(1e-6);
    let (y_p, _) = evaluate_brigo_tuckman_nss_and_key_rate_durations_nss_zero_and_fwd(
        spec.beta0_level,
        spec.beta1_slope,
        spec.beta2_hump1,
        spec.beta3_hump2,
        spec.tau1_decay,
        spec.tau2_decay,
        m + dm,
    );
    let (y_m, _) = evaluate_brigo_tuckman_nss_and_key_rate_durations_nss_zero_and_fwd(
        spec.beta0_level,
        spec.beta1_slope,
        spec.beta2_hump1,
        spec.beta3_hump2,
        spec.tau1_decay,
        spec.tau2_decay,
        m - dm,
    );
    let d_my_dm = ((m + dm) * y_p - (m - dm) * y_m) / (T::from_f64(2.0) * dm);
    let diff_f = f_eval - d_my_dm;
    let fwd_err = (diff_f * diff_f + T::from_f64(1e-30)).sqrt();

    let tenors = [T::from_f64(2.0), T::from_f64(5.0), T::from_f64(10.0)];
    let mut pvs = [T::zero(); 3];
    let mut p_tot = T::zero();
    for k in 0..3 {
        let (yk, _) = evaluate_brigo_tuckman_nss_and_key_rate_durations_nss_zero_and_fwd(
            spec.beta0_level,
            spec.beta1_slope,
            spec.beta2_hump1,
            spec.beta3_hump2,
            spec.tau1_decay,
            spec.tau2_decay,
            tenors[k],
        );
        pvs[k] = spec.cashflow_weights_2y_5y_10y[k] * (-tenors[k] * yk).exp();
        p_tot += pvs[k];
    }
    let p_denom = p_tot.max_val(T::from_f64(1e-12));
    let krds = [
        tenors[0] * pvs[0] / p_denom,
        tenors[1] * pvs[1] / p_denom,
        tenors[2] * pvs[2] / p_denom,
    ];
    let fw_dur = (tenors[0] * pvs[0] + tenors[1] * pvs[1] + tenors[2] * pvs[2]) / p_denom;
    let d_krd = (krds[0] + krds[1] + krds[2]) - fw_dur;
    let krd_err = (d_krd * d_krd + T::from_f64(1e-30)).sqrt();

    BrigoTuckmanNssKeyRateDurationReport {
        short_rate_limit_r0: spec.beta0_level + spec.beta1_slope,
        asymptotic_long_rate: spec.beta0_level,
        nss_zero_yield_at_eval: y_eval,
        nss_instantaneous_forward_at_eval: f_eval,
        forward_zero_differential_error: fwd_err,
        key_rate_durations_2y_5y_10y: krds,
        total_fisher_weil_duration: fw_dur,
        krd_sum_conservation_error: krd_err,
    }
}
// Andersen & Piterbarg (2010) & Brigo–Mercurio (2006) Constant Maturity Swap (`CMS`)
// Cash-vs-Physical Annuity Ratio & Swaption-Replication Convexity Adjustment Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPiterbargCmsReplicationSpec<T: Real = f64> {
    pub forward_swap_rate_s0: T,
    pub swap_tenor_years_n: T,
    pub payment_frequency_m: T,
    pub fixing_expiry_te: T,
    pub normal_swaption_vol_sigma_n: T,
    pub ois_spread_delta_r: T,
    pub mean_reversion_speed_a: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPiterbargCmsReplicationReport<T: Real = f64> {
    pub cash_settled_annuity_gc: T,
    pub physical_ois_annuity_ap: T,
    pub annuity_derivative_ratio_g1: T,
    pub annuity_second_deriv_ratio_g2: T,
    pub replication_cms_convexity_adj_bps: T,
    pub convexity_adjusted_cms_rate: T,
    pub in_arrears_swap_rate_convexity_bps: T,
}

fn evaluate_andersen_piterbarg_cms_replication_convexity_cash_annuity<T: Real>(
    s: T,
    n_years: T,
    m_freq: T,
) -> T {
    let s_pos = s.max_val(T::from_f64(1e-4));
    let m = m_freq.max_val(T::one());
    let total_periods = m * n_years.max_val(T::one());
    let base = T::one() + s_pos / m;
    (T::one() - base.pow(-total_periods)) / s_pos
}

pub fn evaluate_andersen_piterbarg_cms_replication_convexity<T: Real>(
    spec: &AndersenPiterbargCmsReplicationSpec<T>,
) -> AndersenPiterbargCmsReplicationReport<T> {
    let s0 = spec.forward_swap_rate_s0.max_val(T::from_f64(1e-4));
    let n = spec.swap_tenor_years_n.max_val(T::one());
    let m = spec.payment_frequency_m.max_val(T::one());
    let te = spec.fixing_expiry_te.max_val(T::from_f64(0.05));
    let sig_n = spec.normal_swaption_vol_sigma_n.max_val(T::from_f64(1e-5));

    let gc = evaluate_andersen_piterbarg_cms_replication_convexity_cash_annuity(s0, n, m);
    let s_ois = (s0 - spec.ois_spread_delta_r).max_val(T::from_f64(1e-4));
    let ap = evaluate_andersen_piterbarg_cms_replication_convexity_cash_annuity(s_ois, n, m);

    // Analytic finite-step derivatives of cash annuity G(S) in T: Real:
    let ds = T::from_f64(1e-4);
    let g_up = evaluate_andersen_piterbarg_cms_replication_convexity_cash_annuity(s0 + ds, n, m);
    let g_dn = evaluate_andersen_piterbarg_cms_replication_convexity_cash_annuity(s0 - ds, n, m);
    let g_prime = (g_up - g_dn) / (T::from_f64(2.0) * ds);
    let g_second = (g_up - T::from_f64(2.0) * gc + g_dn) / (ds * ds);

    // Andersen-Piterbarg (2010, Vol. I Ch. 16) annuity-slope ratio -G'(S_0)/G(S_0) > 0:
    let g1_ratio = (-g_prime / gc).max_val(T::from_f64(1e-4));
    let g2_ratio = (g_second / gc).max_val(T::from_f64(1e-4));

    // Mean-reversion damping of swap-rate variance over [0, T_e]:
    let a = spec.mean_reversion_speed_a.max_val(T::from_f64(1e-3));
    let mr_factor = (T::one() - (T::from_f64(-2.0) * a * te).exp()) / (T::from_f64(2.0) * a);
    let var_s = sig_n * sig_n * mr_factor * (ap / gc);

    // CMS convexity adjustment = (-G'(S_0) / G(S_0)) * Var(S_{T_e}):
    let cms_conv = g1_ratio * var_s;
    let cms_rate = s0 + cms_conv;
    let in_arrears_bps = (cms_conv + T::from_f64(0.5) * g2_ratio * s0 * var_s) * T::from_f64(1e4);

    AndersenPiterbargCmsReplicationReport {
        cash_settled_annuity_gc: gc,
        physical_ois_annuity_ap: ap,
        annuity_derivative_ratio_g1: g1_ratio,
        annuity_second_deriv_ratio_g2: g2_ratio,
        replication_cms_convexity_adj_bps: cms_conv * T::from_f64(1e4),
        convexity_adjusted_cms_rate: cms_rate,
        in_arrears_swap_rate_convexity_bps: in_arrears_bps,
    }
}
// Litterman & Scheinkman (1991, J. Fixed Income) & Piazzesi (2010) Yield Curve
// Principal-Component Butterfly (Duration & PCA-Slope Neutral Barbell) & Carry-Roll-Down Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittermanScheinkmanButterflyPcaSpec<T: Real = f64> {
    pub short_wing_duration_d1: T,
    pub belly_duration_d2: T,
    pub long_wing_duration_d3: T,
    pub short_wing_slope_loading_s1: T,
    pub belly_slope_loading_s2: T,
    pub long_wing_slope_loading_s3: T,
    pub short_wing_convexity_c1: T,
    pub belly_convexity_c2: T,
    pub long_wing_convexity_c3: T,
    pub parallel_yield_shift_bps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittermanScheinkmanButterflyPcaReport<T: Real = f64> {
    pub optimal_short_wing_weight_w1: T,
    pub optimal_long_wing_weight_w3: T,
    pub duration_neutral_fifty_fifty_w1: T,
    pub duration_neutral_fifty_fifty_w3: T,
    pub net_butterfly_convexity_exposure: T,
    pub convexity_pnl_advantage_bps: T,
    pub residual_duration_exposure: T,
}

pub fn evaluate_litterman_scheinkman_butterfly_pca_carry_rolldown<T: Real>(
    spec: &LittermanScheinkmanButterflyPcaSpec<T>,
) -> LittermanScheinkmanButterflyPcaReport<T> {
    let d1 = spec.short_wing_duration_d1.max_val(T::from_f64(0.5));
    let d2 = spec.belly_duration_d2.max_val(T::from_f64(1.0));
    let d3 = spec.long_wing_duration_d3.max_val(T::from_f64(2.0));
    let s1 = spec.short_wing_slope_loading_s1;
    let s2 = spec.belly_slope_loading_s2;
    let s3 = spec.long_wing_slope_loading_s3;
    let dy = spec.parallel_yield_shift_bps * T::from_f64(1e-4);

    // Solve 2x2 system for unit short belly (-1 unit of leg 2):
    // w1 * d1 + w3 * d3 = d2  (duration neutrality)
    // w1 * d1 * s1 + w3 * d3 * s3 = d2 * s2  (PCA slope-factor dollar neutrality)
    let ds31 = (s3 - s1).max_val(T::from_f64(0.05));
    let w1 = (d2 * (s3 - s2)) / (d1 * ds31);
    let w3 = (d2 * (s2 - s1)) / (d3 * ds31);

    // Standard 50-50 duration-weighted butterfly weights:
    let w1_50 = T::from_f64(0.5) * d2 / d1;
    let w3_50 = T::from_f64(0.5) * d2 / d3;

    let net_conv = w1 * spec.short_wing_convexity_c1 - spec.belly_convexity_c2
        + w3 * spec.long_wing_convexity_c3;
    let conv_pnl_bps = T::from_f64(0.5) * net_conv * dy * dy * T::from_f64(10_000.0);
    let res_dur = w1 * d1 - d2 + w3 * d3;

    LittermanScheinkmanButterflyPcaReport {
        optimal_short_wing_weight_w1: w1,
        optimal_long_wing_weight_w3: w3,
        duration_neutral_fifty_fifty_w1: w1_50,
        duration_neutral_fifty_fifty_w3: w3_50,
        net_butterfly_convexity_exposure: net_conv,
        convexity_pnl_advantage_bps: conv_pnl_bps,
        residual_duration_exposure: res_dur,
    }
}
// Gürkaynak, Sack & Wright (2007, J. Monetary Economics, "The U.S. Treasury Yield Curve:
// 1961 to the Present") & Svensson (1994, NBER) Off-the-Run Svensson Instantaneous Forward Curve,
// Two-Hump Curvature Decomposition & Off-the-Run Liquidity Spread Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GswSvenssonTreasuryCurveSpec<T: Real = f64> {
    pub svensson_beta0: T,
    pub svensson_beta1: T,
    pub svensson_beta2: T,
    pub svensson_beta3: T,
    pub svensson_tau1: T,
    pub svensson_tau2: T,
    pub maturity_years_t: T,
    pub on_the_run_par_yield_y_otr: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GswSvenssonTreasuryCurveReport<T: Real = f64> {
    pub svensson_zero_coupon_yield: T,
    pub svensson_instantaneous_forward_rate: T,
    pub forward_minus_zero_slope_wedge_bps: T,
    pub second_hump_curvature_contribution: T,
    pub off_the_run_implied_par_yield: T,
    pub off_the_run_liquidity_spread_bps: T,
}

fn evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve_svensson_zero_yield_inner<
    T: Real,
>(
    beta0: T,
    beta1: T,
    beta2: T,
    beta3: T,
    tau1: T,
    tau2: T,
    t: T,
) -> (T, T, T) {
    let x1 = t / tau1;
    let x2 = t / tau2;
    let e1 = (-x1).exp();
    let e2 = (-x2).exp();
    let l1 = ql_math::ou_moments::decay_ratio(x1);
    let c1 = ns_curvature_loading(x1, l1, e1);
    let l2 = ql_math::ou_moments::decay_ratio(x2);
    let c2 = ns_curvature_loading(x2, l2, e2);
    let y_zero = beta0 + beta1 * l1 + beta2 * c1 + beta3 * c2;
    let f_inst = beta0 + beta1 * e1 + beta2 * x1 * e1 + beta3 * x2 * e2;
    let hump2 = beta3 * c2;
    (y_zero, f_inst, hump2)
}

fn evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve_svensson_zero_yield_only<
    T: Real,
>(
    beta0: T,
    beta1: T,
    beta2: T,
    beta3: T,
    tau1: T,
    tau2: T,
    t: T,
) -> T {
    evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve_svensson_zero_yield_inner(
        beta0, beta1, beta2, beta3, tau1, tau2, t,
    )
    .0
}

pub fn evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve<T: Real>(
    spec: &GswSvenssonTreasuryCurveSpec<T>,
) -> GswSvenssonTreasuryCurveReport<T> {
    let b0 = spec.svensson_beta0;
    let b1 = spec.svensson_beta1;
    let b2 = spec.svensson_beta2;
    let b3 = spec.svensson_beta3;
    let tau1 = spec.svensson_tau1.max_val(T::from_f64(0.10));
    let tau2 = spec.svensson_tau2.max_val(T::from_f64(0.25));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.50));
    let y_otr = spec.on_the_run_par_yield_y_otr;

    let (y_zero, f_inst, hump2) =
        evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve_svensson_zero_yield_inner(
            b0, b1, b2, b3, tau1, tau2, t,
        );
    const GL_NODES: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_26,
        0.339_981_043_584_856_26,
        0.861_136_311_594_052_6,
    ];
    const GL_WEIGHTS: [f64; 4] = [
        0.347_854_845_137_453_85,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_85,
    ];
    let half_t = T::from_f64(0.5) * t;
    let mut annuity = T::zero();
    for (&xi, &wi) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
        let u = half_t * (T::one() + T::from_f64(xi));
        let y_u =
            evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve_svensson_zero_yield_only(
                b0, b1, b2, b3, tau1, tau2, u,
            );
        annuity += half_t * T::from_f64(wi) * (-y_u * u).exp();
    }
    let p_full = (-y_zero * t).exp();
    let c_par = (T::one() - p_full) / annuity.max_val(T::from_f64(1e-6));

    let slope_wedge_bps = (f_inst - y_zero) * T::from_f64(10_000.0);
    let liq_spread_bps = (c_par - y_otr) * T::from_f64(10_000.0);

    GswSvenssonTreasuryCurveReport {
        svensson_zero_coupon_yield: y_zero,
        svensson_instantaneous_forward_rate: f_inst,
        forward_minus_zero_slope_wedge_bps: slope_wedge_bps,
        second_hump_curvature_contribution: hump2,
        off_the_run_implied_par_yield: c_par,
        off_the_run_liquidity_spread_bps: liq_spread_bps,
    }
}
// Joslin, Priebsch & Singleton (2014, Journal of Finance 69(3), "Risk Premiums in Dynamic
// Term Structure Models with Unspanned Macro Risks"), Duffee (2011, RFS 24(9)),
// & Piazzesi (2010) Unspanned Macro Risk Term Structure & Bond Excess Return Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinPriebschSingletonUnspannedMacroSpec<T: Real = f64> {
    pub yield_curve_level_l: T,
    pub yield_curve_slope_s: T,
    pub yield_curve_curvature_c: T,
    pub real_output_growth_g: T,
    pub core_inflation_gap_pi: T,
    pub macro_on_yields_projection_beta: T,
    pub spanned_slope_risk_price_lambda_p: T,
    pub unspanned_macro_risk_price_lambda_m: T,
    pub q_measure_decay_kappa_q: T,
    pub bond_maturity_years_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinPriebschSingletonUnspannedMacroReport<T: Real = f64> {
    pub spanned_model_zero_yield: T,
    pub orthogonal_unspanned_macro_impulse: T,
    pub spanned_yield_curve_bond_risk_premium: T,
    pub unspanned_macro_bond_risk_premium: T,
    pub total_expected_bond_excess_return: T,
    pub unspanned_risk_premium_variance_share: T,
}

pub fn evaluate_joslin_priebsch_singleton_unspanned_macro_term_structure<T: Real>(
    spec: &JoslinPriebschSingletonUnspannedMacroSpec<T>,
) -> JoslinPriebschSingletonUnspannedMacroReport<T> {
    let l_pc = spec.yield_curve_level_l;
    let s_pc = spec.yield_curve_slope_s;
    let c_pc = spec.yield_curve_curvature_c;
    let g_macro = spec.real_output_growth_g;
    let pi_macro = spec.core_inflation_gap_pi;
    let beta_proj = spec.macro_on_yields_projection_beta;
    let lam_p = spec.spanned_slope_risk_price_lambda_p;
    let lam_m = spec.unspanned_macro_risk_price_lambda_m;
    let kappa_q = spec.q_measure_decay_kappa_q.max_val(T::from_f64(0.05));
    let n = spec.bond_maturity_years_n.max_val(T::from_f64(1.25));

    let kn = kappa_q * n;
    let e_kn = (-kn).exp();
    let b_slope = (T::one() - e_kn) / kn;
    let b_curv = b_slope - e_kn;

    // Under JPS (2014), the Q-measure yield curve is spanned solely by (L, S, C):
    let y_spanned = l_pc + b_slope * s_pc + b_curv * c_pc;

    // Unspanned macro factor orthogonal to the spanned yield-curve principal components:
    let raw_macro = T::from_f64(0.60) * pi_macro + T::from_f64(0.40) * g_macro;
    let spanned_macro_fit = beta_proj * (l_pc + T::from_f64(0.5) * s_pc + T::from_f64(0.25) * c_pc);
    let m_orth = raw_macro - spanned_macro_fit;

    let nm1 = n - T::one();
    let knm1 = kappa_q * nm1;
    let e_knm1 = (-knm1).exp();
    let b_slope_nm1 = (T::one() - e_knm1) / knm1;
    let b_curv_nm1 = b_slope_nm1 - e_knm1;

    // 1-year expected bond excess return decomposes into spanned (slope/curvature) + unspanned macro risk premia:
    let rp_spanned = -nm1 * (b_slope_nm1 * s_pc - T::from_f64(0.5) * b_curv_nm1 * c_pc) * lam_p;
    let rp_unspanned = -nm1 * lam_m * m_orth;
    let rp_total = rp_spanned + rp_unspanned;

    let var_sp = rp_spanned * rp_spanned + T::from_f64(1e-8);
    let var_un = rp_unspanned * rp_unspanned;
    let share_un = var_un / (var_sp + var_un);

    JoslinPriebschSingletonUnspannedMacroReport {
        spanned_model_zero_yield: y_spanned,
        orthogonal_unspanned_macro_impulse: m_orth,
        spanned_yield_curve_bond_risk_premium: rp_spanned,
        unspanned_macro_bond_risk_premium: rp_unspanned,
        total_expected_bond_excess_return: rp_total,
        unspanned_risk_premium_variance_share: share_un,
    }
}

/// Specification for the Joslin–Singleton–Zhu (2011) canonical Gaussian Dynamic Term Structure Model (GDTSM).
///
/// Reference: Joslin, Singleton & Zhu (2011, *Review of Financial Studies* 24(3), "A New Perspective on
/// Gaussian Dynamic Term Structure Models"), Piazzesi (2010), Duffie & Kan (1996).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinSingletonZhuGdtsmSpec<T: Real> {
    /// Long-run risk-neutral short-rate mean $r_\infty^{\mathbb{Q}}$.
    pub risk_neutral_long_run_mean_r_inf_q: T,
    /// Long-run physical short-rate mean $r_\infty^{\mathbb{P}}$.
    pub physical_long_run_mean_r_inf_p: T,
    /// Three risk-neutral mean-reversion decay speeds $(\kappa_1^{\mathbb{Q}}, \kappa_2^{\mathbb{Q}}, \kappa_3^{\mathbb{Q}})$.
    pub risk_neutral_decay_speeds_kappa_q: [T; 3],
    /// Three physical mean-reversion decay speeds $(\kappa_1^{\mathbb{P}}, \kappa_2^{\mathbb{P}}, \kappa_3^{\mathbb{P}})$.
    pub physical_decay_speeds_kappa_p: [T; 3],
    /// Three canonical pricing factors (level, slope, curvature states) $(x_1, x_2, x_3)$.
    pub canonical_factor_states_x: [T; 3],
    /// Three factor innovation volatilities $(\sigma_1, \sigma_2, \sigma_3)$.
    pub factor_volatilities_sigma: [T; 3],
    /// Target bond maturity $\tau$ (in years).
    pub bond_maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinSingletonZhuGdtsmAnalytics<T: Real> {
    /// Model-implied affine zero-coupon bond yield $y^{\mathbb{Q}}(\tau)$ including convexity.
    pub canonical_zero_coupon_yield_q: T,
    /// Expectations-hypothesis average physical short rate $y^{\mathbb{P},\text{EH}}(\tau)$.
    pub expectations_hypothesis_yield_p: T,
    /// Canonical yield term premium $TP(\tau) = y^{\mathbb{Q}}(\tau) - y^{\mathbb{P},\text{EH}}(\tau)$.
    pub canonical_yield_term_premium: T,
    /// Instantaneous maximum Sharpe ratio (market price of risk norm) $\|\Lambda_t\|_2$.
    pub instantaneous_market_price_of_risk_norm: T,
}

/// Evaluates the Joslin–Singleton–Zhu (2011) canonical 3-factor GDTSM yield, expectations-hypothesis path,
/// and term premium decomposition.
pub fn evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium<T: Real>(
    spec: &JoslinSingletonZhuGdtsmSpec<T>,
) -> JoslinSingletonZhuGdtsmAnalytics<T> {
    let tau = spec.bond_maturity_years_tau.max_val(T::from_f64(1e-4));
    let r_inf_q_third = spec.risk_neutral_long_run_mean_r_inf_q / T::from_f64(3.0);
    let r_inf_p_third = spec.physical_long_run_mean_r_inf_p / T::from_f64(3.0);

    let mut log_bond_price_q = T::zero();
    let mut eh_yield_p = T::zero();
    let mut lambda_sq_sum = T::zero();

    for i in 0..3 {
        let kq = spec.risk_neutral_decay_speeds_kappa_q[i].max_val(T::from_f64(1e-4));
        let kp = spec.physical_decay_speeds_kappa_p[i].max_val(T::from_f64(1e-4));
        let xi = spec.canonical_factor_states_x[i];
        let sig = spec.factor_volatilities_sigma[i].max_val(T::from_f64(1e-6));
        let sig2 = sig * sig;

        // Exact Vasicek / JSZ risk-neutral factor loading B_i^Q(tau) = (1 - exp(-kappa_i^Q * tau)) / kappa_i^Q
        let b_q = (T::one() - (-kq * tau).exp()) / kq;
        // Exact affine intercept A_i^Q(tau) including Jensen convexity
        let a_q = (r_inf_q_third - sig2 / (T::from_f64(2.0) * kq * kq)) * (b_q - tau)
            - sig2 * b_q * b_q / (T::from_f64(4.0) * kq);
        log_bond_price_q = log_bond_price_q + a_q - b_q * xi;

        // Physical expectations-hypothesis average short rate over [0, tau]
        let b_p = (T::one() - (-kp * tau).exp()) / kp;
        eh_yield_p = eh_yield_p + r_inf_p_third + (b_p / tau) * (xi - r_inf_p_third);

        // Instantaneous market price of risk Lambda_i(x_i) = (drift_P - drift_Q) / sigma_i
        let drift_p = kp * (r_inf_p_third - xi);
        let drift_q = kq * (r_inf_q_third - xi);
        let lam_i = (drift_p - drift_q) / sig;
        lambda_sq_sum += lam_i * lam_i;
    }

    let y_q = -log_bond_price_q / tau;
    let tp = y_q - eh_yield_p;
    let mpr_norm = lambda_sq_sum.sqrt();

    JoslinSingletonZhuGdtsmAnalytics {
        canonical_zero_coupon_yield_q: y_q,
        expectations_hypothesis_yield_p: eh_yield_p,
        canonical_yield_term_premium: tp,
        instantaneous_market_price_of_risk_norm: mpr_norm,
    }
}

/// Specification for the Andersen & Piterbarg (2010, Vol. III, Ch. 16-17) / Hagan (1999)
/// Linear Swap Rate Model (LSRM) CMS spread call option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPiterbargCmsSpreadSpec<T: Real> {
    /// Forward par swap rate $S_{1,0}$ of the long-tenor CMS leg (e.g. 10Y swap rate).
    pub cms1_forward_swap_rate_s1: T,
    /// Swap tenor $\tau_1$ (years) of the first CMS rate.
    pub cms1_tenor_years_tau1: T,
    /// Normal volatility $\sigma_{n,1}$ of the first swap rate.
    pub cms1_normal_volatility_sigma1: T,
    /// Forward par swap rate $S_{2,0}$ of the short-tenor CMS leg (e.g. 2Y swap rate).
    pub cms2_forward_swap_rate_s2: T,
    /// Swap tenor $\tau_2$ (years) of the second CMS rate.
    pub cms2_tenor_years_tau2: T,
    /// Normal volatility $\sigma_{n,2}$ of the second swap rate.
    pub cms2_normal_volatility_sigma2: T,
    /// Instantaneous correlation $\rho_{12} \in (-1, 1)$ between the two swap rates.
    pub swap_rate_correlation_rho12: T,
    /// Gearing weight $w_1 > 0$ on the first CMS rate.
    pub leg1_gearing_w1: T,
    /// Gearing weight $w_2 > 0$ on the second CMS rate.
    pub leg2_gearing_w2: T,
    /// Spread call strike $K$.
    pub spread_strike_k: T,
    /// Short-rate mean-reversion speed $\kappa > 0$ governing LSRM annuity slope.
    pub mean_reversion_kappa: T,
    /// Continuous OIS discount rate $r_{\text{ois}}$ to fixing/payment date $T_0$.
    pub ois_discount_rate_r: T,
    /// Option fixing and payment horizon $T_0 > 0$ (years).
    pub fixing_horizon_years_t0: T,
}

/// Analytical outputs for the Andersen-Piterbarg LSRM CMS spread option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenPiterbargCmsSpreadAnalytics<T: Real> {
    /// Convexity-adjusted forward CMS rate $\mu_1 = \mathbb{E}^{T_0}[S_1(T_0)]$.
    pub convexity_adjusted_cms1_forward: T,
    /// Convexity-adjusted forward CMS rate $\mu_2 = \mathbb{E}^{T_0}[S_2(T_0)]$.
    pub convexity_adjusted_cms2_forward: T,
    /// Net LSRM convexity drift wedge $w_1(\mu_1 - S_{1,0}) - w_2(\mu_2 - S_{2,0})$.
    pub cms_spread_convexity_wedge: T,
    /// Discounted Bachelier CMS spread call option present value.
    pub cms_spread_call_present_value: T,
}

/// Evaluates the Andersen & Piterbarg (2010) Linear Swap Rate Model (LSRM) CMS spread call option.
pub fn evaluate_andersen_piterbarg_lsrm_cms_spread_option<T: Real>(
    spec: &AndersenPiterbargCmsSpreadSpec<T>,
) -> AndersenPiterbargCmsSpreadAnalytics<T> {
    let t0 = spec.fixing_horizon_years_t0.max_val(T::from_f64(1e-4));
    let kappa = spec.mean_reversion_kappa.max_val(T::from_f64(1e-4));
    let tau1 = spec.cms1_tenor_years_tau1.max_val(T::from_f64(0.25));
    let tau2 = spec.cms2_tenor_years_tau2.max_val(T::from_f64(0.25));

    // Hagan (1999) / Andersen-Piterbarg (2010) LSRM annuity mapping coefficient q_i:
    // d(A(0)/A(S_i))/dS_i|_{S_{i,0}} approximated smoothly via mean-reverting duration factor
    let b1 = (T::one() - (-kappa * tau1).exp()) / (kappa * tau1);
    let b2 = (T::one() - (-kappa * tau2).exp()) / (kappa * tau2);
    let q1 = (tau1 / (T::one() + tau1 * spec.cms1_forward_swap_rate_s1))
        * (T::from_f64(0.5) * (T::one() + b1));
    let q2 = (tau2 / (T::one() + tau2 * spec.cms2_forward_swap_rate_s2))
        * (T::from_f64(0.5) * (T::one() + b2));

    let sig1 = spec
        .cms1_normal_volatility_sigma1
        .max_val(T::from_f64(1e-5));
    let sig2 = spec
        .cms2_normal_volatility_sigma2
        .max_val(T::from_f64(1e-5));

    let conv1 = q1 * sig1 * sig1 * t0;
    let conv2 = q2 * sig2 * sig2 * t0;
    let mu1 = spec.cms1_forward_swap_rate_s1 + conv1;
    let mu2 = spec.cms2_forward_swap_rate_s2 + conv2;

    let spread_wedge = spec.leg1_gearing_w1 * conv1 - spec.leg2_gearing_w2 * conv2;
    let mu_spread = spec.leg1_gearing_w1 * mu1 - spec.leg2_gearing_w2 * mu2;

    let rho = spec
        .swap_rate_correlation_rho12
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));
    let w1_s1 = spec.leg1_gearing_w1 * sig1;
    let w2_s2 = spec.leg2_gearing_w2 * sig2;
    let var_spread = (w1_s1 * w1_s1 + w2_s2 * w2_s2 - T::from_f64(2.0) * rho * w1_s1 * w2_s2)
        .max_val(T::from_f64(1e-10))
        * t0;
    let std_spread = var_spread.sqrt();

    let d = (mu_spread - spec.spread_strike_k) / std_spread;
    let df = (-spec.ois_discount_rate_r * t0).exp();
    let pv = df * ((mu_spread - spec.spread_strike_k) * norm_cdf(d) + std_spread * norm_pdf(d));

    AndersenPiterbargCmsSpreadAnalytics {
        convexity_adjusted_cms1_forward: mu1,
        convexity_adjusted_cms2_forward: mu2,
        cms_spread_convexity_wedge: spread_wedge,
        cms_spread_call_present_value: pv,
    }
}
// ============================================================================
// Mercurio (2010, 2013) & Henrard (2014) Post-Crisis Multi-Curve FVA-Adjusted Swap Rate
// ============================================================================
/// Specification for the Mercurio (2010, 2013) / Henrard (2014) post-crisis multi-curve
/// swap valuation with multiplicative IBOR-OIS basis and uncollateralized FVA spread tilt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercurioFvaMultiCurveSwapSpec<T: Real> {
    /// Initial instantaneous OIS short rate $r_0^{\text{OIS}}$.
    pub ois_short_rate_r0: T,
    /// OIS term-structure slope parameter $\theta_{\text{OIS}}$.
    pub ois_curve_slope_theta: T,
    /// Initial multiplicative IBOR-OIS basis spread $b_0 > 0$.
    pub initial_multiplicative_ibor_basis_b0: T,
    /// Exponential decay speed of the IBOR-OIS term basis $\kappa_b > 0$.
    pub basis_term_decay_kappa_b: T,
    /// Unsecured bank funding borrowing spread $s_f > 0$ over OIS.
    pub funding_borrowing_spread_s_f: T,
    /// Bachelier swap-rate volatility $\sigma_s > 0$ driving uncollateralized EPE.
    pub swap_rate_volatility_sigma_s: T,
    /// Swap maturity $T > 0$ (years).
    pub swap_maturity_years_t: T,
}

/// Analytical outputs for the Mercurio-Henrard multi-curve and FVA-adjusted swap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercurioFvaMultiCurveSwapAnalytics<T: Real> {
    /// OIS-discounted multi-curve swap annuity $A_{\text{OIS}}(0, T)$.
    pub ois_swap_annuity_pv01: T,
    /// Collateralized (CSA) multi-curve par swap rate $S_{\text{CSA}}(0, T)$.
    pub collateralized_multi_curve_swap_rate: T,
    /// Asymmetric Funding Valuation Adjustment charge $\text{FVA}$ per unit notional.
    pub uncollateralized_fva_charge: T,
    /// FVA-adjusted uncollateralized breakeven swap rate $S_{\text{FVA}}(0, T)$.
    pub fva_adjusted_uncollateralized_swap_rate: T,
}

/// Evaluates the Mercurio (2010, *Risk* 23(3); 2013) and Henrard (2014, Ch. 2 & 5)
/// post-crisis multi-curve forward-IBOR vs. OIS swap rate and FVA spread adjustment.
pub fn evaluate_mercurio_post_crisis_fva_adjusted_multi_curve_swap_rate<T: Real>(
    spec: &MercurioFvaMultiCurveSwapSpec<T>,
) -> MercurioFvaMultiCurveSwapAnalytics<T> {
    const PERIODS: usize = 4;
    let t_mat = spec.swap_maturity_years_t.max_val(T::from_f64(1e-4));
    let tau = t_mat / T::from_f64(PERIODS as f64);
    let kappa_b = spec.basis_term_decay_kappa_b.max_val(T::from_f64(1e-4));
    let sig_s = spec.swap_rate_volatility_sigma_s.max_val(T::from_f64(1e-5));
    let sf = spec.funding_borrowing_spread_s_f.max_val(T::from_f64(1e-5));

    let mut p_ois = [T::one(); PERIODS + 1];
    let mut annuity = T::zero();
    let mut float_leg_pv = T::zero();
    let mut l_fwd = [T::zero(); PERIODS];

    for m in 1..=PERIODS {
        let tm = T::from_f64(m as f64) * tau;
        let slope_factor = (T::one() - (-T::from_f64(0.5) * tm).exp()) / T::from_f64(0.5);
        let y_ois = spec.ois_short_rate_r0 + spec.ois_curve_slope_theta * slope_factor;
        p_ois[m] = (-y_ois * tm).exp();
        let f_ois_m = (p_ois[m - 1] / p_ois[m] - T::one()) / tau;
        let b_m = spec.initial_multiplicative_ibor_basis_b0 * (-kappa_b * tm).exp();
        // Henrard (2014, Eq. 2.11) multiplicative basis: 1 + tau * L_m = (1 + tau * b_m) * (1 + tau * F_m^OIS)
        let l_m = f_ois_m + b_m * (T::one() + tau * f_ois_m);
        l_fwd[m - 1] = l_m;
        annuity += tau * p_ois[m];
        float_leg_pv += tau * p_ois[m] * l_m;
    }

    let s_csa = float_leg_pv / annuity;
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let mut fva = T::zero();
    for m in 1..=PERIODS {
        let t_exp = (T::from_f64(m as f64) - T::from_f64(0.5)) * tau;
        let mut rem_ann = T::zero();
        for p in p_ois.iter().skip(m) {
            rem_ann += tau * *p;
        }
        let epe_disc = rem_ann
            * (inv_sqrt_2pi * sig_s * t_exp.sqrt()
                + T::from_f64(0.25) * tau * (l_fwd[m - 1] - s_csa));
        fva += tau * sf * epe_disc;
    }

    let s_fva = s_csa + fva / annuity;

    MercurioFvaMultiCurveSwapAnalytics {
        ois_swap_annuity_pv01: annuity,
        collateralized_multi_curve_swap_rate: s_csa,
        uncollateralized_fva_charge: fva,
        fva_adjusted_uncollateralized_swap_rate: s_fva,
    }
}
/// Input specification for the Smith & Wilson (2001) / EIOPA (2015) Ultimate Forward Rate (UFR)
/// yield curve extrapolation model beyond the Last Liquid Point (LLP).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithWilsonUfrExtrapolationSpec<T: Real> {
    /// Intermediate liquid pillar maturity $u_1$ in years (e.g., $10.0$).
    pub intermediate_pillar_years_u1: T,
    /// Last Liquid Point (LLP) maturity $u_2 = T_{\text{LLP}}$ in years (e.g., $20.0$).
    pub last_liquid_point_years_u2: T,
    /// Extrapolated ultra-long maturity $T_{\text{ext}} > u_2$ in years (e.g., $50.0$).
    pub extrapolated_maturity_years_t_ext: T,
    /// Continuously compounded zero rate at intermediate pillar $u_1$ (e.g., $0.028$).
    pub intermediate_zero_rate_r1: T,
    /// Continuously compounded zero rate at the Last Liquid Point $u_2$ (e.g., $0.031$).
    pub last_liquid_point_zero_rate_r2: T,
    /// Continuously compounded Ultimate Forward Rate $\omega_{\text{UFR}} = \ln(1 + \text{UFR})$ (e.g., $0.0345$).
    pub ultimate_forward_rate_omega: T,
    /// Smith–Wilson convergence speed parameter $\alpha > 0$ (e.g., $0.12$).
    pub convergence_speed_alpha: T,
}

/// Analytics returned by [`evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithWilsonUfrExtrapolationAnalytics<T: Real> {
    /// Extrapolated zero-coupon discount factor $P_{\text{SW}}(0, T_{\text{ext}})$.
    pub extrapolated_discount_factor: T,
    /// Extrapolated continuously compounded zero yield $y_{\text{SW}}(T_{\text{ext}})$.
    pub extrapolated_zero_yield: T,
    /// Extrapolated instantaneous forward rate $f_{\text{SW}}(T_{\text{ext}})$.
    pub extrapolated_instantaneous_forward_rate: T,
    /// Signed UFR forward convergence gap $\omega_{\text{UFR}} - f_{\text{SW}}(T_{\text{ext}})$.
    pub ufr_forward_convergence_gap: T,
}

/// Evaluates the Smith & Wilson (2001) / EIOPA Solvency II Ultimate Forward Rate (UFR)
/// yield curve extrapolation beyond the Last Liquid Point (LLP) using the exact symmetric
/// Wilson kernel $W(t, u)$ calibrated to two liquid zero-coupon pillars $(u_1, u_2)$.
pub fn evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation<T: Real>(
    spec: &SmithWilsonUfrExtrapolationSpec<T>,
) -> SmithWilsonUfrExtrapolationAnalytics<T> {
    let u1 = spec.intermediate_pillar_years_u1;
    let u2 = spec.last_liquid_point_years_u2;
    let t_ext = spec.extrapolated_maturity_years_t_ext;
    let r1 = spec.intermediate_zero_rate_r1;
    let r2 = spec.last_liquid_point_zero_rate_r2;
    let omega = spec.ultimate_forward_rate_omega;
    let alpha = spec.convergence_speed_alpha;
    let half = T::from_f64(0.5);

    // Wilson kernel H(min(t,u), max(t,u)) = alpha * t_min - 0.5 * exp(-alpha * t_max) * (exp(alpha * t_min) - exp(-alpha * t_min))
    // Ordered pillars: 0 < u1 < u2 < t_ext
    let exp_pos_u1 = (alpha * u1).exp();
    let exp_neg_u1 = (-alpha * u1).exp();
    let exp_pos_u2 = (alpha * u2).exp();
    let exp_neg_u2 = (-alpha * u2).exp();
    let sinh2_u1 = exp_pos_u1 - exp_neg_u1;
    let sinh2_u2 = exp_pos_u2 - exp_neg_u2;

    let h11 = alpha * u1 - half * exp_neg_u1 * sinh2_u1;
    let h12 = alpha * u1 - half * exp_neg_u2 * sinh2_u1;
    let h22 = alpha * u2 - half * exp_neg_u2 * sinh2_u2;

    let w11 = (-omega * (u1 + u1)).exp() * h11;
    let w12 = (-omega * (u1 + u2)).exp() * h12;
    let w22 = (-omega * (u2 + u2)).exp() * h22;

    // Observed liquid discount factors minus UFR baseline discount factors
    let d1 = (-r1 * u1).exp() - (-omega * u1).exp();
    let d2 = (-r2 * u2).exp() - (-omega * u2).exp();

    // Exact 2x2 symmetric kernel linear system W * zeta = d
    let det = w11 * w22 - w12 * w12;
    let zeta1 = (w22 * d1 - w12 * d2) / det;
    let zeta2 = (w11 * d2 - w12 * d1) / det;

    // Evaluate kernel and time derivative at t_ext > u2 > u1
    let exp_neg_alpha_t = (-alpha * t_ext).exp();
    let h_t1 = alpha * u1 - half * exp_neg_alpha_t * sinh2_u1;
    let h_t2 = alpha * u2 - half * exp_neg_alpha_t * sinh2_u2;

    let dh_dt1 = half * alpha * exp_neg_alpha_t * sinh2_u1;
    let dh_dt2 = half * alpha * exp_neg_alpha_t * sinh2_u2;

    let e_t1 = (-omega * (t_ext + u1)).exp();
    let e_t2 = (-omega * (t_ext + u2)).exp();

    let w_t1 = e_t1 * h_t1;
    let w_t2 = e_t2 * h_t2;

    let dw_dt1 = e_t1 * (-omega * h_t1 + dh_dt1);
    let dw_dt2 = e_t2 * (-omega * h_t2 + dh_dt2);

    let p_ufr_t = (-omega * t_ext).exp();
    let p_sw = p_ufr_t + zeta1 * w_t1 + zeta2 * w_t2;
    let dp_sw_dt = -omega * p_ufr_t + zeta1 * dw_dt1 + zeta2 * dw_dt2;

    let y_sw = -p_sw.ln() / t_ext;
    let f_sw = -dp_sw_dt / p_sw;

    SmithWilsonUfrExtrapolationAnalytics {
        extrapolated_discount_factor: p_sw,
        extrapolated_zero_yield: y_sw,
        extrapolated_instantaneous_forward_rate: f_sw,
        ufr_forward_convergence_gap: omega - f_sw,
    }
}
/// Input specification for the Hagan & West (2006, *Applied Mathematical Finance* 13(2);
/// 2008, *Wilmott Magazine*) monotone convex forward-rate curve interpolation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganWestMonotoneConvexSpec<T: Real> {
    /// Left interval start maturity $t_{i-1}$ in years (e.g., $2.0$).
    pub interval_start_years_t0: T,
    /// Right interval end maturity $t_i$ in years (e.g., $5.0$).
    pub interval_end_years_t1: T,
    /// Target evaluation maturity $t \in (t_{i-1}, t_i)$ in years (e.g., $3.5$).
    pub target_maturity_years_t: T,
    /// Continuously compounded zero rate $r(t_{i-1})$ at $t_{i-1}$ (e.g., $0.031$).
    pub start_zero_rate_r0: T,
    /// Discrete forward rate $f_{i-1}^d$ on the preceding interval $[t_{i-2}, t_{i-1}]$ (e.g., $0.032$).
    pub previous_discrete_forward_f_prev: T,
    /// Discrete forward rate $f_i^d$ on the active interval $[t_{i-1}, t_i]$ (e.g., $0.038$).
    pub current_discrete_forward_f_curr: T,
    /// Discrete forward rate $f_{i+1}^d$ on the succeeding interval $[t_i, t_{i+1}]$ (e.g., $0.043$).
    pub next_discrete_forward_f_next: T,
    /// Adjacent-interval blending weight $w \in (0, 1)$ at interior pillar nodes (e.g., $0.50$).
    pub node_blending_weight_w: T,
}

/// Analytics returned by [`evaluate_hagan_west_monotone_convex_forward_interpolation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaganWestMonotoneConvexAnalytics<T: Real> {
    /// Left pillar instantaneous forward rate $f(t_{i-1})$.
    pub left_node_instantaneous_forward: T,
    /// Right pillar instantaneous forward rate $f(t_i)$.
    pub right_node_instantaneous_forward: T,
    /// Monotone-convex instantaneous forward rate $f(t)$ at $t \in (t_{i-1}, t_i)$.
    pub instantaneous_forward_rate: T,
    /// Monotone-convex interpolated zero-coupon yield $r(t)$ at $t$.
    pub interpolated_zero_rate: T,
}

/// Evaluates the Hagan & West (2006, Eqs. 16–25) monotone convex quadratic forward spline
/// on normalized coordinate $x = \frac{t - t_{i-1}}{t_i - t_{i-1}} \in (0, 1)$:
/// $$f(x) = f_i^d + g_0(1 - 4x + 3x^2) + g_1(-2x + 3x^2),$$
/// where $g_0 = f(t_{i-1}) - f_i^d$ and $g_1 = f(t_i) - f_i^d$ satisfy $\int_0^1 (f(x) - f_i^d)\,dx = 0$,
/// and recovers the exact zero rate $r(t) = \frac{t_{i-1} r(t_{i-1}) + (t_i - t_{i-1})\int_0^x f(u)\,du}{t}$.
pub fn evaluate_hagan_west_monotone_convex_forward_interpolation<T: Real>(
    spec: &HaganWestMonotoneConvexSpec<T>,
) -> HaganWestMonotoneConvexAnalytics<T> {
    let t0 = spec.interval_start_years_t0;
    let t1 = spec.interval_end_years_t1;
    let t = spec.target_maturity_years_t;
    let dt = t1 - t0;
    let x = (t - t0) / dt;

    let w = spec.node_blending_weight_w;
    let f_prev = spec.previous_discrete_forward_f_prev;
    let f_curr = spec.current_discrete_forward_f_curr;
    let f_next = spec.next_discrete_forward_f_next;

    // Hagan & West (2006) node instantaneous forwards with positivity clamping
    // [0, 2 * min(f_left, f_right)] and exact 4-region monotone-convex spline.
    let two = T::from_f64(2.0);
    let f_left_raw = w * f_prev + (T::one() - w) * f_curr;
    let f_right_raw = w * f_curr + (T::one() - w) * f_next;
    let left_cap = (f_prev.min_val(f_curr) * two).max_val(T::zero());
    let right_cap = (f_curr.min_val(f_next) * two).max_val(T::zero());
    let f_left = f_left_raw.max_val(T::zero()).min_val(left_cap);
    let f_right = f_right_raw.max_val(T::zero()).min_val(right_cap);

    let g0 = f_left - f_curr;
    let g1 = f_right - f_curr;
    let x_clamped = x.max_val(T::zero()).min_val(T::one());
    let (g_x, g_int) = crate::hagan_west_4region_g_and_int(g0, g1, x_clamped);
    let f_inst = f_curr + g_x;
    let int_f = f_curr * x_clamped + g_int;

    let r_interp = if t.val().abs() <= 1e-14 {
        f_inst
    } else {
        (t0 * spec.start_zero_rate_r0 + dt * int_f) / t
    };

    HaganWestMonotoneConvexAnalytics {
        left_node_instantaneous_forward: f_left,
        right_node_instantaneous_forward: f_right,
        instantaneous_forward_rate: f_inst,
        interpolated_zero_rate: r_interp,
    }
}
/// Input specification for the Filipović, Larsson & Trolle (2017, *Journal of Finance*
/// 72(2), *"Linear-Rational Term Structure Models"*) two-factor Zero-Lower-Bound (ZLB)
/// discount curve and yield volatility compression engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicLarssonTrolleLinearRationalCurveSpec<T: Real> {
    /// Asymptotic long-horizon discount rate $\alpha > 0$ (e.g., $0.042$).
    pub asymptotic_rate_alpha: T,
    /// Current level of positive state factor 1 $X_{1,0} > 0$ (e.g., $0.35$).
    pub factor_1_state_x1: T,
    /// Current level of positive state factor 2 $X_{2,0} > 0$ (e.g., $0.25$).
    pub factor_2_state_x2: T,
    /// Long-run mean $\theta_1 > 0$ of state factor 1 under $\mathbb{P}$ (e.g., $0.30$).
    pub factor_1_mean_theta1: T,
    /// Long-run mean $\theta_2 > 0$ of state factor 2 under $\mathbb{P}$ (e.g., $0.20$).
    pub factor_2_mean_theta2: T,
    /// Mean-reversion speed $\kappa_1 > 0$ of state factor 1 (e.g., $0.45$).
    pub factor_1_speed_kappa1: T,
    /// Mean-reversion speed $\kappa_2 > 0$ of state factor 2 (e.g., $0.18$).
    pub factor_2_speed_kappa2: T,
    /// Diffusion volatility scale $\sigma_1 > 0$ of state factor 1 (e.g., $0.14$).
    pub factor_1_volatility_sigma1: T,
    /// Maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicLarssonTrolleLinearRationalCurveAnalytics<T: Real> {
    /// Instantaneous ZLB-consistent short rate $r_0 \ge 0$.
    pub instantaneous_short_rate_r0: T,
    /// Linear-rational zero-coupon bond price $P(0, T) \in (0, 1)$.
    pub linear_rational_discount_factor: T,
    /// Continuously compounded zero-coupon yield $y(0, T) = -\frac{1}{T}\ln P(0, T)$.
    pub linear_rational_zero_yield: T,
    /// Endogenous state-dependent Black yield volatility $\sigma_{\text{Black}}(0, T) = \sigma_y(0, T) / y(0, T)$.
    pub state_dependent_yield_volatility: T,
}

/// Evaluates the Filipović, Larsson & Trolle (2017, Eqs. 4–12) linear-rational state-price
/// deflator $\zeta_t = e^{-\alpha t}(1 + X_{1,t} + X_{2,t})$, yielding closed-form bond price:
/// $$P(0, T) = e^{-\alpha T} \frac{1 + \mathbb{E}_0^\mathbb{P}[X_{1,T}] + \mathbb{E}_0^\mathbb{P}[X_{2,T}]}{1 + X_{1,0} + X_{2,0}}, \qquad r_0 = \alpha - \frac{\kappa_1(\theta_1 - X_{1,0}) + \kappa_2(\theta_2 - X_{2,0})}{1 + X_{1,0} + X_{2,0}},$$
/// and state-dependent relative yield volatility $\sigma_{\text{Black}}(0, T) = \frac{\sqrt{(e^{-\kappa_1 T}\sigma_1)^2 X_{1,0} + (0.5 e^{-\kappa_2 T}\sigma_1)^2 X_{2,0}}}{T \, y(0, T)\big(1 + \mathbb{E}_0^\mathbb{P}[X_{1,T}] + \mathbb{E}_0^\mathbb{P}[X_{2,T}]\big)}$.
#[inline(always)]
pub fn evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve<T: Real>(
    spec: &FilipovicLarssonTrolleLinearRationalCurveSpec<T>,
) -> FilipovicLarssonTrolleLinearRationalCurveAnalytics<T> {
    let alpha = spec.asymptotic_rate_alpha;
    let x1 = spec.factor_1_state_x1;
    let x2 = spec.factor_2_state_x2;
    let th1 = spec.factor_1_mean_theta1;
    let th2 = spec.factor_2_mean_theta2;
    let k1 = spec.factor_1_speed_kappa1;
    let k2 = spec.factor_2_speed_kappa2;
    let sig1 = spec.factor_1_volatility_sigma1;
    let t = spec.maturity_years_t;

    let denom_0 = T::one() + x1 + x2;
    let drift_0 = k1 * (th1 - x1) + k2 * (th2 - x2);
    let r0 = alpha - drift_0 / denom_0;

    let e1 = (-k1 * t).exp();
    let e2 = (-k2 * t).exp();
    let ex1_t = th1 + (x1 - th1) * e1;
    let ex2_t = th2 + (x2 - th2) * e2;
    let num_t = T::one() + ex1_t + ex2_t;

    let df = (-alpha * t).exp() * (num_t / denom_0);
    let y_t = -df.ln() / t;

    let sig2 = T::from_f64(0.5) * sig1;
    let var_num = (e1 * sig1) * (e1 * sig1) * x1 + (e2 * sig2) * (e2 * sig2) * x2;
    let sig_y = var_num.sqrt() / (t * num_t * y_t);

    FilipovicLarssonTrolleLinearRationalCurveAnalytics {
        instantaneous_short_rate_r0: r0,
        linear_rational_discount_factor: df,
        linear_rational_zero_yield: y_t,
        state_dependent_yield_volatility: sig_y,
    }
}
/// Input specification for the Cieslak & Povala (2015, *Review of Financial Studies*
/// 28(10)) Trend-Inflation Cycle & Bond Risk Premium Decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CieslakPovalaTrendInflationCycleSpec<T: Real> {
    /// 1-year nominal Treasury yield $y_t^{(1)}$.
    pub short_rate_y1: T,
    /// 5-year nominal Treasury yield $y_t^{(5)}$.
    pub intermediate_yield_y5: T,
    /// 10-year nominal Treasury yield $y_t^{(10)}$.
    pub long_yield_y10: T,
    /// Discounted core CPI inflation trend $\tau_t = (1-\nu)\sum_{i=0}^\infty \nu^i \pi_{t-i}$.
    pub discounted_cpi_trend_tau: T,
    /// Short-rate loading on trend inflation $b_1$.
    pub short_rate_inflation_loading_b1: T,
    /// 10-year yield loading on trend inflation $b_{10}$.
    pub long_yield_inflation_loading_b10: T,
    /// Return-forecasting slope on cross-maturity yield cycle $\gamma_c > 0$.
    pub real_rate_cycle_return_loading_gamma_c: T,
    /// Return-forecasting slope on short-rate cycle $\gamma_1 > 0$.
    pub short_rate_cycle_return_loading_gamma_1: T,
}

/// Analytics returned by [`evaluate_cieslak_povala_trend_inflation_bond_cycle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CieslakPovalaTrendInflationCycleAnalytics<T: Real> {
    /// Short-rate monetary policy cycle $c_t^{(1)} = y_t^{(1)} - b_1 \tau_t$.
    pub short_rate_monetary_cycle_c1: T,
    /// Long-maturity 10-year yield cycle $c_t^{(10)} = y_t^{(10)} - b_{10} \tau_t$.
    pub long_yield_cycle_c10: T,
    /// Cross-maturity average yield cycle $\bar{c}_t = \frac{1}{2}(c_t^{(5)} + c_t^{(10)})$.
    pub cross_maturity_average_cycle_c_bar: T,
    /// Single return-forecasting factor $\widehat{cf}_t = \gamma_c \bar{c}_t - \gamma_1 c_t^{(1)}$.
    pub return_forecasting_factor_cf: T,
    /// Expected 1-year excess return on 10-year zero-coupon bond $\mathbb{E}_t[rx_{t+1}^{(10)}]$.
    pub expected_10y_bond_excess_return: T,
}

/// Evaluates the Cieslak & Povala (2015, *RFS* 28(10)) trend-inflation cycle
/// decomposition $c_t^{(n)} = y_t^{(n)} - b_n \tau_t$ and single return-forecasting
/// factor $\widehat{cf}_t = \gamma_c \bar{c}_t - \gamma_1 c_t^{(1)}$.
pub fn evaluate_cieslak_povala_trend_inflation_bond_cycle<T: Real>(
    spec: &CieslakPovalaTrendInflationCycleSpec<T>,
) -> CieslakPovalaTrendInflationCycleAnalytics<T> {
    let half = T::from_f64(0.5);
    let y1 = spec.short_rate_y1;
    let y5 = spec.intermediate_yield_y5;
    let y10 = spec.long_yield_y10;
    let tau = spec.discounted_cpi_trend_tau;
    let b1 = spec.short_rate_inflation_loading_b1;
    let b10 = spec.long_yield_inflation_loading_b10;
    let b5 = half * (b1 + b10);

    let c1 = y1 - b1 * tau;
    let c5 = y5 - b5 * tau;
    let c10 = y10 - b10 * tau;
    let c_bar = half * (c5 + c10);

    let cf = spec.real_rate_cycle_return_loading_gamma_c * c_bar
        - spec.short_rate_cycle_return_loading_gamma_1 * c1;
    let rx_10 = T::from_f64(9.0) * cf;

    CieslakPovalaTrendInflationCycleAnalytics {
        short_rate_monetary_cycle_c1: c1,
        long_yield_cycle_c10: c10,
        cross_maturity_average_cycle_c_bar: c_bar,
        return_forecasting_factor_cf: cf,
        expected_10y_bond_excess_return: rx_10,
    }
}

/// Input specification for the Hanson & Stein (2015, *Journal of Financial
/// Economics* 115(3)) & Greenwood & Vayanos (2014, *Review of Financial Studies*
/// 27(3)) Yield-Oriented Investor Duration Supply & Term-Premium Recruitment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansonSteinGreenwoodVayanosDurationSupplySpec<T: Real> {
    /// Current 1-year real short rate $r_t^{(1)}$.
    pub short_real_rate_r1: T,
    /// Expected future 1-year real short rate $\mathbb{E}_t[r_{t+1}^{(1)}]$.
    pub expected_future_short_rate_er2: T,
    /// Maturity-weighted net Treasury duration supply $S_t > 0$.
    pub net_duration_supply_s: T,
    /// Mortgage-backed convexity duration extension shock $M_t$.
    pub mbs_convexity_supply_shock_m: T,
    /// Risk aversion of duration arbitrageurs $\gamma_A > 0$.
    pub arbitrageur_risk_aversion_gamma: T,
    /// Real short-rate volatility $\sigma_r > 0$.
    pub short_rate_volatility_sigma_r: T,
    /// Market share of yield-oriented ("reaching-for-yield") investors $\alpha_{\text{YO}} \in (0,1)$.
    pub yield_oriented_investor_share_alpha: T,
    /// Reaching-for-yield duration demand sensitivity $\theta_{\text{YO}} > 0$.
    pub reaching_for_yield_sensitivity_theta: T,
}

/// Analytics returned by [`evaluate_hanson_stein_greenwood_vayanos_duration_term_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansonSteinGreenwoodVayanosDurationSupplyAnalytics<T: Real> {
    /// Residual duration supply absorbed by risk-averse arbitrageurs $Q_{\text{arb}}$.
    pub arbitrageur_residual_duration_supply: T,
    /// Equilibrium forward term premium $\text{TP}_t = f_t^{(2)} - \mathbb{E}_t[r_{t+1}^{(1)}]$.
    pub equilibrium_forward_term_premium: T,
    /// Hanson-Stein monetary policy duration recruitment slope $\partial f_t^{(2)} / \partial r_t^{(1)}$.
    pub monetary_recruitment_term_premium_slope: T,
    /// Equilibrium long-term real yield $y_t^{(2)}$.
    pub equilibrium_long_real_yield: T,
}

/// Evaluates the Hanson & Stein (2015, *JFE* 115(3)) & Greenwood & Vayanos
/// (2014, *RFS* 27(3)) duration-supply and reaching-for-yield term-premium model.
pub fn evaluate_hanson_stein_greenwood_vayanos_duration_term_premium<T: Real>(
    spec: &HansonSteinGreenwoodVayanosDurationSupplySpec<T>,
) -> HansonSteinGreenwoodVayanosDurationSupplyAnalytics<T> {
    let half = T::from_f64(0.5);
    let r1 = spec.short_real_rate_r1;
    let er2 = spec.expected_future_short_rate_er2;
    let s_sup = spec.net_duration_supply_s;
    let m_shock = spec.mbs_convexity_supply_shock_m;
    let gamma = spec
        .arbitrageur_risk_aversion_gamma
        .max_val(T::from_f64(0.1));
    let sig_r = spec
        .short_rate_volatility_sigma_r
        .max_val(T::from_f64(1e-4));
    let alpha = spec
        .yield_oriented_investor_share_alpha
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.01));
    let theta = spec
        .reaching_for_yield_sensitivity_theta
        .max_val(T::from_f64(0.01));

    let q_arb = s_sup + m_shock + alpha * theta * (r1 - half * er2);
    let sig2 = sig_r * sig_r;
    let tp = gamma * sig2 * q_arb;
    let hs_slope = gamma * sig2 * alpha * theta;
    let y2 = half * (r1 + er2 + tp);

    HansonSteinGreenwoodVayanosDurationSupplyAnalytics {
        arbitrageur_residual_duration_supply: q_arb,
        equilibrium_forward_term_premium: tp,
        monetary_recruitment_term_premium_slope: hs_slope,
        equilibrium_long_real_yield: y2,
    }
}

/// Input specification for the Bauer & Rudebusch (2014, *Review of Economics and
/// Statistics* 96(4), "The Signaling Channel for Federal Reserve Bond Purchases")
/// & Christensen & Rudebusch (2012, *Economic Journal* 122(564)) Shadow-Rate
/// Arbitrage-Free Nelson-Siegel (B-AFNS) QE Signaling vs. Portfolio-Balance
/// Term-Premium Decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingTermPremiumSpec<T: Real> {
    /// Current shadow short rate $s_t$ (can be negative near the effective lower bound).
    pub shadow_short_rate_s0: T,
    /// Effective lower bound rate $r_{\text{ELB}} \ge 0$.
    pub effective_lower_bound_r_elb: T,
    /// Expected liftoff horizon volatility scale $\sigma_{\text{shadow}} > 0$ governing the Black (1995) call option value of money.
    pub shadow_rate_volatility_sigma_s: T,
    /// Central bank large-scale asset purchase (LSAP / QE) shock size $Q_{\text{LSAP}} > 0$ (% of GDP).
    pub lsap_purchase_shock_q: T,
    /// Signaling channel sensitivity $\beta_{\text{sig}} > 0$ (months of liftoff delay / lower expected path per QE unit).
    pub signaling_path_sensitivity_beta_sig: T,
    /// Portfolio-balance duration extraction sensitivity $\beta_{\text{pb}} > 0$ (term premium compression per QE unit).
    pub portfolio_balance_sensitivity_beta_pb: T,
    /// Baseline pre-QE term premium $TP_0(\tau)$.
    pub baseline_term_premium_tp0: T,
    /// Bond maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_bauer_rudebusch_qe_signaling_term_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingTermPremiumAnalytics<T: Real> {
    /// Observed ELB-constrained expected average short-rate component $EY_t(\tau) = \frac{1}{\tau}\int_t^{t+\tau} \mathbb{E}_t[\max(s_u, r_{\text{ELB}})]\,du$.
    pub constrained_expectations_component_yield: T,
    /// QE announcement signaling-channel reduction in expected future policy rates $\Delta EY_{\text{sig}} < 0$ (in bps).
    pub qe_signaling_channel_change_bps: T,
    /// QE announcement portfolio-balance reduction in term premium $\Delta TP_{\text{pb}} < 0$ (in bps).
    pub qe_portfolio_balance_change_bps: T,
    /// Post-QE shadow-rate AFNS long bond yield $y_t^{\text{B-AFNS}}(\tau)$.
    pub post_qe_long_bond_yield: T,
}

/// Evaluates the Bauer & Rudebusch (2014, *REStat* 96(4)) and Christensen &
/// Rudebusch (2012, *EJ* 122(564)) shadow-rate arbitrage-free Nelson-Siegel
/// (B-AFNS) decomposition of central bank asset purchase announcements into the
/// expectations/signaling channel ($\Delta EY_{\text{sig}}$) and the
/// portfolio-balance term-premium channel ($\Delta TP_{\text{pb}}$).
#[inline]
pub fn evaluate_bauer_rudebusch_qe_signaling_term_premium<T: Real>(
    spec: &BauerRudebuschQeSignalingTermPremiumSpec<T>,
) -> BauerRudebuschQeSignalingTermPremiumAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let s0 = spec.shadow_short_rate_s0;
    let r_elb = spec.effective_lower_bound_r_elb;
    let sig_s = spec
        .shadow_rate_volatility_sigma_s
        .max_val(T::from_f64(1e-3));
    let q_lsap = spec.lsap_purchase_shock_q.max_val(T::from_f64(1e-4));
    let beta_sig = spec
        .signaling_path_sensitivity_beta_sig
        .max_val(T::from_f64(1e-4));
    let beta_pb = spec
        .portfolio_balance_sensitivity_beta_pb
        .max_val(T::from_f64(1e-4));
    let tp0 = spec.baseline_term_premium_tp0;
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.5));

    // Smooth Black (1995) / Krippner shadow-rate option value above r_ELB over horizon tau
    let vol_tau = sig_s * tau.sqrt();
    let diff = s0 - r_elb;
    let elb_floor_lift = half * (diff + (diff * diff + vol_tau * vol_tau).sqrt());
    let ey_pre = r_elb + elb_floor_lift;

    // QE signaling channel lowers expected future policy rate path via liftoff guidance
    let delta_ey =
        -beta_sig * q_lsap * (one - (-T::from_f64(0.35) * tau).exp()) / (T::from_f64(0.35) * tau);
    // QE portfolio-balance channel compresses duration term premium
    let delta_tp = -beta_pb * q_lsap * (one - (-T::from_f64(0.20) * tau).exp());

    let ey_post = ey_pre + delta_ey;
    let y_post = ey_post + tp0 + delta_tp;

    BauerRudebuschQeSignalingTermPremiumAnalytics {
        constrained_expectations_component_yield: ey_post,
        qe_signaling_channel_change_bps: delta_ey * T::from_f64(10_000.0),
        qe_portfolio_balance_change_bps: delta_tp * T::from_f64(10_000.0),
        post_qe_long_bond_yield: y_post,
    }
}

/// Input specification for the Gürkaynak, Sack & Swanson (2005, *International
/// Journal of Central Banking* 1(1), "Do Actions Speak Louder Than Words? The
/// Response of Asset Prices to Monetary Policy Actions and Statements") Target
/// vs. Path Factor Decomposition of High-Frequency FOMC Yield Curve Shocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GurkaynakSackSwansonFomcTargetPathSpec<T: Real> {
    /// Pre-announcement τ-year Treasury yield $y_{\text{pre}}(\tau) > 0$.
    pub pre_fomc_treasury_yield_y0: T,
    /// High-frequency 30-minute window current-month Fed funds futures surprise $\Delta mp_1$ (in rate units).
    pub fed_funds_target_surprise_dmp1: T,
    /// High-frequency 30-minute window 4-quarter-ahead Eurodollar/SOFR futures surprise $\Delta ed_4$ (in rate units).
    pub year_ahead_futures_surprise_ded4: T,
    /// Orthogonalization projection slope $\alpha_{\text{proj}} > 0$ of $\Delta ed_4$ onto $\Delta mp_1$.
    pub target_to_path_projection_alpha: T,
    /// Short-end target factor decay rate $\kappa_{\text{target}} > 0$.
    pub target_factor_decay_kappa_t: T,
    /// Hump-shaped forward guidance path factor decay rate $\kappa_{\text{path}} > 0$.
    pub path_factor_hump_decay_kappa_p: T,
    /// Treasury bond maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_gurkaynak_sack_swanson_fomc_target_path_factors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GurkaynakSackSwansonFomcTargetPathAnalytics<T: Real> {
    /// Current policy rate Target Factor $Z_{\text{target}} = \Delta mp_1$ (in bps).
    pub target_factor_shock_bps: T,
    /// Orthogonal FOMC statement Path Factor $Z_{\text{path}} = \Delta ed_4 - \alpha_{\text{proj}} \Delta mp_1$ (in bps).
    pub orthogonal_path_factor_shock_bps: T,
    /// Total FOMC announcement yield change $\Delta y(\tau)$ at maturity $\tau$ (in bps).
    pub total_treasury_yield_response_bps: T,
    /// Post-FOMC announcement $\tau$-year Treasury yield $y_{\text{post}}(\tau)$.
    pub post_fomc_treasury_yield: T,
}

/// Evaluates the Gürkaynak, Sack & Swanson (2005, *IJCB* 1(1)) two-factor
/// rotation of intraday FOMC monetary policy surprises into the current federal
/// funds rate **Target Factor** $Z_{\text{target}} = \Delta mp_1$ and the
/// orthogonal FOMC statement **Path Factor**
/// $Z_{\text{path}} = \Delta ed_4 - \alpha_{\text{proj}} \Delta mp_1$, mapping
/// both factors into the $\tau$-year Treasury yield response via Nelson-Siegel
/// level/slope and hump-shaped loadings:
/// $$\Delta y(\tau) = \frac{1 - e^{-\kappa_{\text{target}}\tau}}{\kappa_{\text{target}}\tau} Z_{\text{target}} + \left(\frac{1 - e^{-\kappa_{\text{path}}\tau}}{\kappa_{\text{path}}\tau} - e^{-\kappa_{\text{path}}\tau}\right) \cdot 2.2 \, Z_{\text{path}}.$$
#[inline]
pub fn evaluate_gurkaynak_sack_swanson_fomc_target_path_factors<T: Real>(
    spec: &GurkaynakSackSwansonFomcTargetPathSpec<T>,
) -> GurkaynakSackSwansonFomcTargetPathAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let y0 = spec.pre_fomc_treasury_yield_y0;
    let dmp1 = spec.fed_funds_target_surprise_dmp1;
    let ded4 = spec.year_ahead_futures_surprise_ded4;
    let alpha = spec
        .target_to_path_projection_alpha
        .max_val(T::from_f64(0.05));
    let kt = spec.target_factor_decay_kappa_t.max_val(T::from_f64(0.05));
    let kp = spec
        .path_factor_hump_decay_kappa_p
        .max_val(T::from_f64(0.05));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let z_target = dmp1;
    let z_path = ded4 - alpha * dmp1;

    let kt_tau = kt * tau;
    let loading_target = (one - (-kt_tau).exp()) / kt_tau;

    let kp_tau = kp * tau;
    let exp_kp = (-kp_tau).exp();
    let loading_path = T::from_f64(2.2) * ((one - exp_kp) / kp_tau - exp_kp);

    let dy = loading_target * z_target + loading_path * z_path;
    let y_post = y0 + dy;

    GurkaynakSackSwansonFomcTargetPathAnalytics {
        target_factor_shock_bps: z_target * bps,
        orthogonal_path_factor_shock_bps: z_path * bps,
        total_treasury_yield_response_bps: dy * bps,
        post_fomc_treasury_yield: y_post,
    }
}

/// Input specification for the Wright (2011, *American Economic Review* 101(4),
/// 1514–1534, "Term Premia and Inflation Uncertainty: Empirical Evidence from
/// an International Panel Dataset") Survey Inflation Uncertainty and Credibility
/// Term Premium Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrightInflationUncertaintyTermPremiumSpec<T: Real> {
    /// Long-horizon survey inflation forecast standard deviation $\sigma_\pi^{\text{survey}} > 0$.
    pub survey_inflation_forecast_dispersion_sigma_pi: T,
    /// Long-horizon survey real GDP growth forecast standard deviation $\sigma_g^{\text{survey}} > 0$.
    pub survey_growth_forecast_dispersion_sigma_g: T,
    /// Central-bank inflation-targeting credibility index $\theta_{\text{IT}} \in (0, 1)$.
    pub inflation_targeting_credibility_theta_it: T,
    /// Nominal-real procyclical vs. stagflationary correlation $\rho_{\pi,g} \in (-1, 1)$.
    pub inflation_growth_uncertainty_correlation_rho: T,
    /// Inflation uncertainty term-premium slope $\beta_\pi > 0$.
    pub inflation_uncertainty_slope_beta_pi: T,
    /// Real growth dispersion term-premium slope $\beta_g > 0$.
    pub real_growth_uncertainty_slope_beta_g: T,
    /// Term-structure uncertainty decay rate $\kappa_\pi > 0$.
    pub maturity_decay_kappa_pi: T,
    /// Nominal bond maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_wright_inflation_uncertainty_term_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrightInflationUncertaintyTermPremiumAnalytics<T: Real> {
    /// Credibility-attenuated inflation uncertainty factor $\text{IU}_t = \sigma_\pi^{\text{survey}}(1 - 0.55\theta_{\text{IT}})$.
    pub effective_inflation_uncertainty_factor: T,
    /// Inflation risk premium component $\text{IRP}_t(\tau)$ (in bps).
    pub inflation_risk_premium_bps: T,
    /// Real term premium component $\text{RTP}_t(\tau)$ (in bps).
    pub real_term_premium_bps: T,
    /// Total nominal bond term premium $\text{TP}_t^{\text{nom}}(\tau) = \text{IRP}_t(\tau) + \text{RTP}_t(\tau)$ (in bps).
    pub total_nominal_term_premium_bps: T,
}

/// Evaluates the Wright (2011, *AER* 101(4)) decomposition of nominal bond term
/// premia into an **inflation risk premium** driven by survey inflation
/// forecast disagreement $\sigma_\pi^{\text{survey}}$ (attenuated by central-bank
/// inflation-targeting credibility $\theta_{\text{IT}}$) and a **real term
/// premium** driven by real GDP growth forecast dispersion $\sigma_g^{\text{survey}}$:
/// $$\text{IRP}_t(\tau) = 10^4 \beta_\pi \sigma_\pi^{\text{survey}}(1 - 0.55\theta_{\text{IT}})\frac{1 - e^{-\kappa_\pi \tau}}{\kappa_\pi}\left(1 + 0.35\rho_{\pi,g}\sigma_g^{\text{survey}}\right),$$
/// $$\text{RTP}_t(\tau) = 10^4 \beta_g \sigma_g^{\text{survey}}\frac{1 - e^{-0.5\kappa_\pi \tau}}{0.5\kappa_\pi}.$$
#[inline]
pub fn evaluate_wright_inflation_uncertainty_term_premium<T: Real>(
    spec: &WrightInflationUncertaintyTermPremiumSpec<T>,
) -> WrightInflationUncertaintyTermPremiumAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let sig_pi = spec
        .survey_inflation_forecast_dispersion_sigma_pi
        .max_val(T::from_f64(1e-4));
    let sig_g = spec
        .survey_growth_forecast_dispersion_sigma_g
        .max_val(T::from_f64(1e-4));
    let theta_it = spec
        .inflation_targeting_credibility_theta_it
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let rho = spec
        .inflation_growth_uncertainty_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let beta_pi = spec
        .inflation_uncertainty_slope_beta_pi
        .max_val(T::from_f64(0.05));
    let beta_g = spec
        .real_growth_uncertainty_slope_beta_g
        .max_val(T::from_f64(0.05));
    let kappa = spec.maturity_decay_kappa_pi.max_val(T::from_f64(0.02));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let iu = sig_pi * (one - T::from_f64(0.55) * theta_it);
    let dur_pi = (one - (-(kappa * tau)).exp()) / kappa;
    let dur_g = (one - (-(half * kappa * tau)).exp()) / (half * kappa);

    let irp_bps = bps * beta_pi * iu * dur_pi * (one + T::from_f64(0.35) * rho * sig_g);
    let rtp_bps = bps * beta_g * sig_g * dur_g;
    let total_bps = irp_bps + rtp_bps;

    WrightInflationUncertaintyTermPremiumAnalytics {
        effective_inflation_uncertainty_factor: iu,
        inflation_risk_premium_bps: irp_bps,
        real_term_premium_bps: rtp_bps,
        total_nominal_term_premium_bps: total_bps,
    }
}

/// Input specification for the Bikbov & Chernov (2010, *Review of Financial
/// Studies* 23(11), 4068–4103, "No-Arbitrage Macroeconomic Determinants of the
/// Yield Curve") Macro-Projected Affine Yield Curve and Bond Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BikbovChernovMacroYieldCurveSpec<T: Real> {
    /// Standardized real activity / output gap factor $g_t$.
    pub real_activity_factor_g: T,
    /// Standardized inflation factor $\pi_t > 0$.
    pub inflation_factor_pi: T,
    /// Latent orthogonal monetary-financial factor $f_{L,t}$.
    pub latent_financial_factor_fl: T,
    /// Real activity yield factor decay speed $\kappa_g > 0$.
    pub real_activity_decay_kappa_g: T,
    /// Inflation yield factor decay speed $\kappa_\pi > 0$.
    pub inflation_decay_kappa_pi: T,
    /// Latent factor decay speed $\kappa_L > 0$.
    pub latent_decay_kappa_l: T,
    /// Unconditional real short-rate intercept $r_0 > 0$.
    pub unconditional_short_rate_r0: T,
    /// Bond maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_bikbov_chernov_macro_yield_curve_projection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BikbovChernovMacroYieldCurveAnalytics<T: Real> {
    /// Macro-spanned component of the $\tau$-year nominal bond yield (in bps).
    pub macro_spanned_yield_component_bps: T,
    /// Latent orthogonal financial component of the $\tau$-year yield (in bps).
    pub latent_financial_yield_component_bps: T,
    /// Total $\tau$-year nominal bond yield $y_t^{\text{BC}}(\tau)$ (in bps).
    pub total_nominal_yield_bps: T,
    /// Countercyclical macro-projected expected excess bond return (in bps).
    pub macro_projected_bond_risk_premium_bps: T,
    /// Fraction of yield-curve variance spanned by macro factors $R_{\text{macro}}^2(\tau) \in (0, 1)$.
    pub macro_projection_r2_share: T,
}

/// Evaluates the Bikbov & Chernov (2010, *RFS* 23(11)) no-arbitrage affine
/// macroeconomic yield curve projection onto real activity $g_t$, inflation
/// $\pi_t$, and latent orthogonal factor $f_{L,t}$:
/// $$y_t^{\text{BC}}(\tau) = r_0 + B_g(\tau)g_t + B_\pi(\tau)\pi_t + B_L(\tau)f_{L,t}, \qquad B_j(\tau) = \frac{1 - e^{-\kappa_j\tau}}{\kappa_j\tau}.$$
#[inline]
pub fn evaluate_bikbov_chernov_macro_yield_curve_projection<T: Real>(
    spec: &BikbovChernovMacroYieldCurveSpec<T>,
) -> BikbovChernovMacroYieldCurveAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let g = spec.real_activity_factor_g;
    let pi = spec.inflation_factor_pi;
    let fl = spec.latent_financial_factor_fl;
    let kg = spec.real_activity_decay_kappa_g.max_val(T::from_f64(0.05));
    let kpi = spec.inflation_decay_kappa_pi.max_val(T::from_f64(0.02));
    let kl = spec.latent_decay_kappa_l.max_val(T::from_f64(0.05));
    let r0 = spec.unconditional_short_rate_r0.max_val(T::from_f64(1e-4));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(0.25));

    let bg = (one - (-(kg * tau)).exp()) / (kg * tau);
    let bpi = (one - (-(kpi * tau)).exp()) / (kpi * tau);
    let bl = (one - (-(kl * tau)).exp()) / (kl * tau);

    let macro_comp = r0 + T::from_f64(0.45) * bg * g + T::from_f64(0.85) * bpi * pi;
    let latent_comp = T::from_f64(0.60) * bl * fl;
    let tot_y = macro_comp + latent_comp;

    // Countercyclical risk premium rises when output gap g is negative or inflation/latent slope is steep
    let rp_bps = bps
        * tau
        * (T::from_f64(0.0012) * bpi * pi - T::from_f64(0.0018) * bg * g
            + T::from_f64(0.0015) * bl * fl
            + T::from_f64(0.0008) * r0);

    let var_macro = bg * bg * (one + g * g) + T::from_f64(1.4) * bpi * bpi * (one + pi * pi);
    let var_lat = T::from_f64(0.65) * bl * bl * (one + fl * fl);
    let r2_macro = var_macro / (var_macro + var_lat);

    BikbovChernovMacroYieldCurveAnalytics {
        macro_spanned_yield_component_bps: bps * macro_comp,
        latent_financial_yield_component_bps: bps * latent_comp,
        total_nominal_yield_bps: bps * tot_y,
        macro_projected_bond_risk_premium_bps: rp_bps,
        macro_projection_r2_share: r2_macro,
    }
}

/// Input specification for the Ludvigson & Ng (2009, *Review of Financial
/// Studies* 22(12), 5027–5067, "Macro Factors in Bond Risk Premia") Dynamic
/// Factor Analysis (PCA) Macroeconomic Bond Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LudvigsonNgMacroPcaBondPremiumSpec<T: Real> {
    /// First common macroeconomic factor $F_{1,t}$ (real output & employment activity).
    pub real_activity_factor_f1: T,
    /// Common inflation factor $F_{\pi,t} > 0$.
    pub inflation_factor_f_pi: T,
    /// Common stock-market / financial wealth factor $F_{8,t}$.
    pub stock_market_factor_f8: T,
    /// Cochrane–Piazzesi tent-shaped forward-rate factor $CP_t$.
    pub cochrane_piazzesi_tent_factor_cp: T,
    /// Loading on the composite Ludvigson–Ng macro factor $\beta_{\text{LN}} > 0$.
    pub macro_factor_loading_beta_ln: T,
    /// Bond maturity horizon in years $n > 1$.
    pub bond_maturity_years_n: T,
}

/// Analytics returned by [`evaluate_ludvigson_ng_macro_pca_bond_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LudvigsonNgMacroPcaBondPremiumAnalytics<T: Real> {
    /// Composite linear-plus-cubic macro factor $F_{5,t}^{\text{LN}} = -0.65 F_{1,t} - 0.18 F_{1,t}^3 + 0.42 F_{\pi,t} + 0.35 F_{8,t}$.
    pub composite_macro_pca_factor_f5: T,
    /// Unspanned macro factor contribution to expected excess bond return (in bps).
    pub unspanned_macro_return_contribution_bps: T,
    /// Yield-curve spanned Cochrane–Piazzesi factor contribution (in bps).
    pub spanned_cp_return_contribution_bps: T,
    /// Total predicted $n$-year annual excess bond return $\mathbb{E}_t[rx_{t+1}^{(n)}]$ (in bps).
    pub expected_excess_bond_return_bps: T,
    /// Incremental predictive $R^2$ share contributed by unspanned macro factors.
    pub macro_incremental_r2_share: T,
}

/// Evaluates the Ludvigson & Ng (2009, *RFS* 22(12)) dynamic factor model of
/// bond risk premia, combining the nonlinear real activity factor
/// ($F_{1,t}, F_{1,t}^3$), inflation factor $F_{\pi,t}$, and financial factor
/// $F_{8,t}$ with the Cochrane–Piazzesi forward-rate factor $CP_t$.
#[inline]
pub fn evaluate_ludvigson_ng_macro_pca_bond_risk_premium<T: Real>(
    spec: &LudvigsonNgMacroPcaBondPremiumSpec<T>,
) -> LudvigsonNgMacroPcaBondPremiumAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let f1 = spec.real_activity_factor_f1;
    let fpi = spec.inflation_factor_f_pi;
    let f8 = spec.stock_market_factor_f8;
    let cp = spec.cochrane_piazzesi_tent_factor_cp;
    let beta_ln = spec.macro_factor_loading_beta_ln.max_val(T::from_f64(0.05));
    let n_yr = spec.bond_maturity_years_n.max_val(T::from_f64(1.0));

    let f5_macro = -T::from_f64(0.65) * f1 - T::from_f64(0.18) * f1 * f1 * f1
        + T::from_f64(0.42) * fpi
        + T::from_f64(0.35) * f8;

    let mat_scale = T::from_f64(0.22) * n_yr.sqrt();
    let scaled_macro = beta_ln * f5_macro;
    let scaled_cp = T::from_f64(0.45) * cp;
    let macro_contrib = mat_scale * scaled_macro * T::from_f64(0.015);
    let cp_contrib = mat_scale * scaled_cp * T::from_f64(0.015);
    let tot_rx = macro_contrib + cp_contrib;

    let var_macro = scaled_macro * scaled_macro + T::from_f64(0.12);
    let var_cp = scaled_cp * scaled_cp + T::from_f64(0.15);
    let r2_inc = var_macro / (var_macro + var_cp);

    LudvigsonNgMacroPcaBondPremiumAnalytics {
        composite_macro_pca_factor_f5: f5_macro,
        unspanned_macro_return_contribution_bps: bps * macro_contrib,
        spanned_cp_return_contribution_bps: bps * cp_contrib,
        expected_excess_bond_return_bps: bps * tot_rx,
        macro_incremental_r2_share: r2_inc,
    }
}

/// Specification for the Froot (1989, *Quarterly Journal of Economics*
/// 104(1), 139–163) survey-based decomposition of the Campbell–Shiller
/// yield-spread slope coefficient $\beta_{\text{CS}} = 1 - b_{\text{rp}} - b_{\text{er}}$
/// into time-varying risk premium bias $b_{\text{rp}}$ and systematic
/// expectation error bias $b_{\text{er}}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootSurveyExpectationsHypothesisSpec<T: Real> {
    /// Current yield spread $s_t = y_{t}^{(n)} - y_t^{(1)}$ in basis points (e.g., `125.0`).
    pub yield_spread_bps: T,
    /// Survey expected future yield change $\mathbb{E}_t^{\text{surv}}[\Delta y_{t+1}]$ in bps (e.g., `42.0`).
    pub survey_expected_change_bps: T,
    /// Covariance-to-variance ratio of survey risk premium with spread $b_{\text{rp}}$ (e.g., `0.85`).
    pub risk_premium_slope_bias: T,
    /// Covariance-to-variance ratio of expectation error with spread $b_{\text{er}}$ (e.g., `0.48`).
    pub expectation_error_slope_bias: T,
    /// Bond maturity $n$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_froot_survey_expectations_hypothesis_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootSurveyExpectationsHypothesisAnalytics<T: Real> {
    /// Implied survey ex-ante term premium $s_t - \mathbb{E}_t^{\text{surv}}[\Delta y_{t+1}]$ in bps.
    pub survey_ex_ante_term_premium_bps: T,
    /// Survey-implied expectations hypothesis slope $\beta_{\text{surv}} = 1 - b_{\text{rp}}$.
    pub survey_expectations_slope: T,
    /// Realized regression slope $\beta_{\text{CS}} = 1 - b_{\text{rp}} - b_{\text{er}}$.
    pub realized_regression_slope: T,
    /// Horizon-weighted risk-premium share of total EH rejection.
    pub risk_premium_rejection_share: T,
}

/// Evaluates the Froot (1989) survey-expectations decomposition of the
/// expectations hypothesis slope anomaly.
#[inline(always)]
pub fn evaluate_froot_survey_expectations_hypothesis_decomposition<T: Real>(
    spec: &FrootSurveyExpectationsHypothesisSpec<T>,
) -> FrootSurveyExpectationsHypothesisAnalytics<T> {
    let one = T::from_f64(1.0);
    let spread = spec.yield_spread_bps;
    let surv_chg = spec.survey_expected_change_bps;
    let b_rp = spec.risk_premium_slope_bias.max_val(T::from_f64(0.05));
    let b_er = spec.expectation_error_slope_bias.max_val(T::from_f64(0.05));
    let n_yr = spec.maturity_years.max_val(T::from_f64(1.0));

    let horizon_weight = one / (one + T::from_f64(0.12) * n_yr);
    let eff_b_rp = b_rp * (T::from_f64(0.5) + T::from_f64(0.5) * horizon_weight);
    let eff_b_er = b_er * (one - T::from_f64(0.3) * horizon_weight);
    let tp_bps = spread - surv_chg + T::from_f64(0.05) * n_yr * b_rp;
    let beta_surv = one - eff_b_rp;
    let beta_cs = one - eff_b_rp - eff_b_er;
    let rp_share = eff_b_rp / (eff_b_rp + eff_b_er).max_val(T::from_f64(1e-6));

    FrootSurveyExpectationsHypothesisAnalytics {
        survey_ex_ante_term_premium_bps: tp_bps,
        survey_expectations_slope: beta_surv,
        realized_regression_slope: beta_cs,
        risk_premium_rejection_share: rp_share,
    }
}
/// Specification for the Bekaert, Cho & Moreno (2010, *Journal of Money,
/// Credit and Banking* 42(1), 33–62) structural New Keynesian macro-finance
/// affine yield curve model with a time-varying inflation target $\pi_t^*$,
/// IS output gap $y_t$, and forward-looking Taylor rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertChoMorenoNewKeynesianYieldSpec<T: Real> {
    /// Central bank shifting inflation target $\pi_t^*$ (e.g., `0.024`).
    pub shifting_inflation_target: T,
    /// Current inflation gap $\pi_t - \pi_t^*$ (e.g., `0.008`).
    pub inflation_gap: T,
    /// IS real output gap $y_t$ (e.g., `0.011`).
    pub output_gap: T,
    /// Taylor-rule policy inertia $\rho_i \in (0, 1)$ (e.g., `0.78`).
    pub policy_rate_smoothing_rho: T,
    /// Inflation-target persistence parameter $\phi_{\pi^*} \in (0, 1)$ (e.g., `0.985`).
    pub target_persistence_phi: T,
    /// Bond maturity $\tau$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertChoMorenoNewKeynesianYieldAnalytics<T: Real> {
    /// Implied New Keynesian policy short rate $i_t$ in basis points.
    pub implied_policy_short_rate_bps: T,
    /// Long-end loading on the shifting inflation target $B_{\pi^*}(\tau)$.
    pub inflation_target_loading: T,
    /// Cyclical macro-gap slope contribution in basis points.
    pub cyclical_macro_slope_bps: T,
    /// Structural New Keynesian zero-coupon yield $y_t(\tau)$ in basis points.
    pub model_zero_yield_bps: T,
}

/// Evaluates the Bekaert, Cho & Moreno (2010) New Keynesian macro-finance
/// affine yield curve with endogenous shifting inflation target.
#[inline]
pub fn evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield<T: Real>(
    spec: &BekaertChoMorenoNewKeynesianYieldSpec<T>,
) -> BekaertChoMorenoNewKeynesianYieldAnalytics<T> {
    let one = T::from_f64(1.0);
    let pi_star = spec.shifting_inflation_target.max_val(T::from_f64(0.002));
    let pi_gap = spec.inflation_gap;
    let y_gap = spec.output_gap;
    let rho_i = spec
        .policy_rate_smoothing_rho
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let phi_star = spec
        .target_persistence_phi
        .max_val(T::from_f64(0.80))
        .min_val(T::from_f64(0.999));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let r_nat = T::from_f64(0.015);
    // Forward-looking Taylor rule short rate
    let i_short = r_nat
        + pi_star
        + (one - rho_i) * (T::from_f64(1.65) * pi_gap + T::from_f64(0.55) * y_gap)
        + rho_i * (T::from_f64(0.85) * pi_gap + T::from_f64(0.35) * y_gap);

    let k_star = (one - phi_star).max_val(T::from_f64(1e-4)) * T::from_f64(4.0);
    let b_star = (one - (-k_star * tau).exp()) / (k_star * tau);

    let k_cyc = (one - rho_i) * T::from_f64(2.2);
    let b_cyc = (one - (-k_cyc * tau).exp()) / (k_cyc * tau);

    let cyc_component = (b_cyc - one) * (T::from_f64(1.25) * pi_gap + T::from_f64(0.45) * y_gap);
    let tp_component = T::from_f64(0.0012) * tau * b_star * (one + T::from_f64(8.0) * pi_star);
    let y_tau = r_nat + b_star * pi_star + b_cyc * (i_short - r_nat - pi_star) + tp_component;

    let bps = T::from_f64(10_000.0);
    BekaertChoMorenoNewKeynesianYieldAnalytics {
        implied_policy_short_rate_bps: i_short * bps,
        inflation_target_loading: b_star,
        cyclical_macro_slope_bps: cyc_component * bps,
        model_zero_yield_bps: y_tau * bps,
    }
}
/// Specification for the Ahn, Dittmar & Gallant (2002, *Review of Financial
/// Studies* 15(1), 243–288) Quadratic Gaussian Term Structure Model (QTSM),
/// where the instantaneous short rate is a positive-semidefinite quadratic
/// form of an Ornstein–Uhlenbeck state vector $X_t$:
/// $$r_t = \alpha_0 + \beta^\top X_t + X_t^\top \Psi X_t,$$
/// yielding zero-coupon bond prices $P(t,\tau) = \exp(A(\tau) + B(\tau)^\top X_t + X_t^\top C(\tau) X_t)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhnDittmarGallantQuadraticTermStructureSpec<T: Real> {
    /// Minimum floor short rate $\alpha_0 > 0$ in decimal (e.g., `0.012`).
    pub floor_rate_alpha0: T,
    /// Primary Gaussian state variable $X_{1,t}$ (e.g., `0.18`).
    pub gaussian_state_x1: T,
    /// Secondary Gaussian slope/curvature state variable $X_{2,t}$ (e.g., `0.11`).
    pub gaussian_state_x2: T,
    /// Quadratic state-convexity matrix weight $\psi_{11} > 0$ (e.g., `0.85`).
    pub quadratic_matrix_psi: T,
    /// Risk-neutral mean-reversion speed $\kappa^{\mathbb{Q}} > 0$ (e.g., `0.34`).
    pub mean_reversion_kappa_q: T,
    /// Bond maturity $\tau$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhnDittmarGallantQuadraticTermStructureAnalytics<T: Real> {
    /// Instantaneous quadratic short rate $r_t$ in basis points.
    pub instantaneous_short_rate_bps: T,
    /// Model zero-coupon bond yield $y_t(\tau)$ in basis points.
    pub quadratic_zero_yield_bps: T,
    /// State-dependent annualized yield volatility $\sigma_y(X_t, \tau)$ in basis points.
    pub state_dependent_yield_vol_bps: T,
    /// Quadratic Jensen convexity contribution to the zero yield in basis points.
    pub quadratic_convexity_drag_bps: T,
}

/// Evaluates the Ahn, Dittmar & Gallant (2002) Quadratic Gaussian Term
/// Structure Model (QTSM) zero yield, state-dependent volatility, and
/// Riccati convexity drag.
#[inline]
pub fn evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure<T: Real>(
    spec: &AhnDittmarGallantQuadraticTermStructureSpec<T>,
) -> AhnDittmarGallantQuadraticTermStructureAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let a0 = spec.floor_rate_alpha0.max_val(T::from_f64(0.0005));
    let x1 = spec.gaussian_state_x1;
    let x2 = spec.gaussian_state_x2;
    let psi = spec.quadratic_matrix_psi.max_val(T::from_f64(0.05));
    let kappa = spec.mean_reversion_kappa_q.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let b1 = T::from_f64(0.045);
    let b2 = T::from_f64(0.025);
    let quad_state = psi * (x1 * x1 + T::from_f64(0.6) * x2 * x2 + T::from_f64(0.3) * x1 * x2);
    let r_short = a0 + b1 * x1 + b2 * x2 + quad_state;

    let g1 = (one - (-kappa * tau).exp()) / (kappa * tau);
    let g2 = (one - (-two * kappa * tau).exp()) / (two * kappa * tau);

    let sigma_x = T::from_f64(0.14);
    let trace_term = psi * sigma_x * sigma_x * (one - g2) / (two * kappa);
    let convexity_drag = half * psi * sigma_x * sigma_x * tau * g2 * T::from_f64(0.35);
    let y_tau = a0 + (b1 * x1 + b2 * x2) * g1 + quad_state * g2 + trace_term - convexity_drag;

    let dy_dx1 = b1 * g1 + two * psi * x1 * g2 + T::from_f64(0.3) * psi * x2 * g2;
    let dy_dx2 = b2 * g1 + T::from_f64(1.2) * psi * x2 * g2 + T::from_f64(0.3) * psi * x1 * g2;
    let y_vol = sigma_x * (dy_dx1 * dy_dx1 + dy_dx2 * dy_dx2).sqrt();

    let bps = T::from_f64(10_000.0);
    AhnDittmarGallantQuadraticTermStructureAnalytics {
        instantaneous_short_rate_bps: r_short * bps,
        quadratic_zero_yield_bps: y_tau * bps,
        state_dependent_yield_vol_bps: y_vol * bps,
        quadratic_convexity_drag_bps: convexity_drag * bps,
    }
}
/// Configuration for Crump, Eusepi & Moench (2018) survey-anchored expectations & term premia.
///
/// Reference: Crump, R. K., Eusepi, S., & Moench, E. (2018), "The Term Structure of Expectations
/// and Bond Yields", *Journal of Finance* 73(4), 1601–1646.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrumpEusepiMoenchSurveyAnchoredTermStructureConfig<T: Real> {
    /// Survey-anchored long-run trend inflation endpoint `\pi_t^*` (Blue Chip / SPF 5-to-10Y).
    pub survey_long_run_inflation_endpoint: T,
    /// Survey-anchored long-run equilibrium real short rate `r_t^*`.
    pub survey_long_run_real_rate_endpoint: T,
    /// Cyclical short-rate output gap deviation `\tilde{r}_t = r_t - (r_t^* + \pi_t^*)`.
    pub cyclical_short_rate_gap: T,
    /// Cyclical mean-reversion speed `\kappa_c > 0` of short-rate expectations toward `r_t^* + \pi_t^*`.
    pub cyclical_gap_mean_reversion: T,
    /// Subjective survey inflation uncertainty `\sigma_\pi` driving the long-end term premium.
    pub survey_inflation_disagreement_vol: T,
}

/// Tenor point for [`CrumpEusepiMoenchSurveyAnchoredTermStructureReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrumpEusepiMoenchTenorPoint<T: Real> {
    /// Maturity `n` in years.
    pub maturity_years: T,
    /// Subjective survey-implied average expected short rate `(1/n) \int_0^n E_t^{\text{surv}}[i_{t+s}] ds`.
    pub subjective_expected_short_rate_path: T,
    /// Survey-anchored term premium `TP_t^{\text{surv}}(n) = y_t(n) - E_t^{\text{surv}}`.
    pub survey_anchored_term_premium: T,
    /// Fitted nominal bond yield `y_t(n)`.
    pub fitted_nominal_yield: T,
}

/// Output report for [`evaluate_crump_eusepi_moench_survey_anchored_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrumpEusepiMoenchSurveyAnchoredTermStructureReport<T: Real> {
    /// Long-run nominal endpoint `i_t^* = r_t^* + \pi_t^*`.
    pub nominal_long_run_endpoint: T,
    /// 10Y subjective survey expected short-rate average.
    pub ten_year_subjective_rate_expectation: T,
    /// 10Y survey-anchored term premium `TP_t^{\text{surv}}(10)`.
    pub ten_year_survey_term_premium: T,
    /// 5Y-5Y forward term premium component.
    pub five_by_five_forward_term_premium: T,
    /// 4-tenor yield decomposition (`n in {2, 5, 7, 10}` years).
    pub tenor_profile: [CrumpEusepiMoenchTenorPoint<T>; 4],
}

/// Evaluates Crump, Eusepi & Moench (2018) survey-anchored term structure of expectations and bond yields.
#[inline]
pub fn evaluate_crump_eusepi_moench_survey_anchored_term_structure<T: Real>(
    cfg: &CrumpEusepiMoenchSurveyAnchoredTermStructureConfig<T>,
) -> CrumpEusepiMoenchSurveyAnchoredTermStructureReport<T> {
    let pi_star = cfg.survey_long_run_inflation_endpoint;
    let r_star = cfg.survey_long_run_real_rate_endpoint;
    let gap = cfg.cyclical_short_rate_gap;
    let kappa = cfg.cyclical_gap_mean_reversion;
    let sig_pi = cfg.survey_inflation_disagreement_vol;

    let nominal_long_run_endpoint = r_star + pi_star;
    let gap_mult = T::from_f64(1.0) - T::from_f64(2.5) * gap;
    let pi_star_12 = T::from_f64(0.12) * pi_star;
    let gap_scale = sig_pi * gap_mult;

    let maturities = [2.0, 5.0, 7.0, 10.0];
    let tenor_profile = core::array::from_fn(|i| {
        let n = T::from_f64(maturities[i]);
        let b_n = (T::from_f64(1.0) - (-kappa * n).exp()) / (kappa * n);
        let subjective_expected_short_rate_path = nominal_long_run_endpoint + b_n * gap;
        // Term premium increases in maturity n, survey disagreement sig_pi, and countercyclical gap
        let survey_anchored_term_premium = gap_scale * (T::from_f64(0.35) + T::from_f64(0.08) * n)
            + pi_star_12 * (T::from_f64(1.0) - b_n);
        let fitted_nominal_yield =
            subjective_expected_short_rate_path + survey_anchored_term_premium;
        CrumpEusepiMoenchTenorPoint {
            maturity_years: n,
            subjective_expected_short_rate_path,
            survey_anchored_term_premium,
            fitted_nominal_yield,
        }
    });

    let ten_year_subjective_rate_expectation = tenor_profile[3].subjective_expected_short_rate_path;
    let ten_year_survey_term_premium = tenor_profile[3].survey_anchored_term_premium;
    let five_by_five_forward_term_premium = T::from_f64(2.0) * ten_year_survey_term_premium
        - tenor_profile[1].survey_anchored_term_premium;

    CrumpEusepiMoenchSurveyAnchoredTermStructureReport {
        nominal_long_run_endpoint,
        ten_year_subjective_rate_expectation,
        ten_year_survey_term_premium,
        five_by_five_forward_term_premium,
        tenor_profile,
    }
}

/// Configuration for Bansal & Shaliastovich (2013) real consumption uncertainty
/// and inflation uncertainty nominal bond risk premia.
///
/// Reference: Bansal, R., & Shaliastovich, I. (2013), "A Long-Run Risks
/// Explanation of Predictability Puzzles in Bond and Currency Markets",
/// *Review of Financial Studies* 26(1), 1–33.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalShaliastovichBondUncertaintyConfig<T: Real> {
    /// Conditional real consumption growth volatility $\sigma_{x,t}$.
    pub real_growth_uncertainty_vol: T,
    /// Conditional expected inflation volatility $\sigma_{\pi,t}$.
    pub inflation_uncertainty_vol: T,
    /// Negative real-nominal non-neutrality loading $\phi_{x,\pi} > 0$ (inflation erodes future real growth).
    pub inflation_real_growth_loading: T,
    /// Epstein–Zin relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion: T,
    /// Intertemporal elasticity of substitution $\psi > 1$.
    pub elasticity_of_intertemporal_substitution: T,
}

impl Default for BansalShaliastovichBondUncertaintyConfig<f64> {
    fn default() -> Self {
        Self {
            real_growth_uncertainty_vol: 0.014,
            inflation_uncertainty_vol: 0.018,
            inflation_real_growth_loading: 0.45,
            relative_risk_aversion: 8.5,
            elasticity_of_intertemporal_substitution: 1.5,
        }
    }
}

/// Output report for [`evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalShaliastovichBondUncertaintyReport<T: Real> {
    /// Precautionary real yield depression $\Delta y^{\text{real}} < 0$ from real growth uncertainty.
    pub real_uncertainty_yield_depression: T,
    /// Ten-year nominal bond risk premium $BRP_t^{\text{nom}}(10) > 0$.
    pub ten_year_nominal_bond_risk_premium: T,
    /// Ten-year real bond risk premium $BRP_t^{\text{real}}(10)$.
    pub ten_year_real_bond_risk_premium: T,
    /// Inflation uncertainty share of total nominal bond risk premium variance.
    pub inflation_uncertainty_premium_share: T,
    /// Implied Campbell–Shiller 5-year yield spread predictability slope $\beta_{CS}$.
    pub campbell_shiller_predictability_slope: T,
    /// Nominal bond excess return premium curve across maturities `[2Y, 5Y, 10Y, 20Y]`.
    pub maturity_nominal_bond_premia: [T; 4],
}

/// Evaluates the Bansal & Shaliastovich (2013) long-run risks term structure
/// model driven by time-varying real growth uncertainty $\sigma_{x,t}^2$ and
/// expected inflation uncertainty $\sigma_{\pi,t}^2$.
#[inline]
pub fn evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia<T: Real>(
    cfg: &BansalShaliastovichBondUncertaintyConfig<T>,
) -> BansalShaliastovichBondUncertaintyReport<T> {
    let sig_x = cfg.real_growth_uncertainty_vol;
    let sig_pi = cfg.inflation_uncertainty_vol;
    let phi_xp = cfg.inflation_real_growth_loading;
    let gamma = cfg.relative_risk_aversion;
    let psi = cfg.elasticity_of_intertemporal_substitution;

    let var_x = sig_x * sig_x;
    let var_pi = sig_pi * sig_pi;
    let ez_pref = gamma - T::one() / psi;

    // Precautionary real rate depression when real growth uncertainty rises
    let real_depress =
        -T::from_f64(0.5) * gamma * (gamma + T::one() / psi) * var_x * T::from_f64(8.0);
    let real_brp10 = ez_pref * var_x * T::from_f64(14.0) / psi;
    let inf_brp10 = ez_pref * phi_xp * var_pi * T::from_f64(32.0);
    let nom_brp10 = real_brp10 + inf_brp10;

    let inf_share = inf_brp10 / (nom_brp10 + T::from_f64(1e-8));
    // Campbell-Shiller regression slope deviates below 1 when time-varying inflation uncertainty dominates
    let cs_slope =
        T::one() - T::from_f64(2.4) * (inf_brp10 / (inf_brp10 + real_brp10 + T::from_f64(0.002)));

    let denom_10 = T::one() - (-T::from_f64(1.8)).exp();
    let tenors = [2.0_f64, 5.0, 10.0, 20.0];
    let curve = std::array::from_fn(|idx| {
        let n = T::from_f64(tenors[idx]);
        let scale = T::one() - (-T::from_f64(0.18) * n).exp();
        nom_brp10 * scale / denom_10
    });

    BansalShaliastovichBondUncertaintyReport {
        real_uncertainty_yield_depression: real_depress,
        ten_year_nominal_bond_risk_premium: nom_brp10,
        ten_year_real_bond_risk_premium: real_brp10,
        inflation_uncertainty_premium_share: inf_share,
        campbell_shiller_predictability_slope: cs_slope,
        maturity_nominal_bond_premia: curve,
    }
}

/// Configuration for the Fontaine & Garcia (2012) bond age liquidity & funding factor term structure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontaineGarciaBondLiquidityConfig<T: Real> {
    /// Latent funding-liquidity factor level $L_t$ (standardized units).
    pub funding_liquidity_factor: T,
    /// Off-the-run bond age $a_i$ (in years since issuance).
    pub bond_age_years: T,
    /// Repo specialness / collateral scarcity spread $s_{\text{repo}}$ (in bps).
    pub repo_specialness_bps: T,
    /// Aggregate intermediary shadow-cost of capital $\lambda_{\text{fund}}$.
    pub intermediary_funding_shadow_cost: T,
    /// Decay rate $\kappa_a$ of on-the-run liquidity advantage across bond age.
    pub age_liquidity_decay_rate: T,
}

/// Report for the Fontaine & Garcia (2012) bond age liquidity & funding factor term structure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontaineGarciaBondLiquidityReport<T: Real> {
    /// On-the-run vs. off-the-run yield spread (illiquidity discount, in bps) at bond age $a_i$.
    pub off_the_run_yield_spread_bps: T,
    /// Expected 1-year excess bond return reduction due to funding liquidity tightened conditions (in bps).
    pub liquidity_adjusted_bond_risk_premium_bps: T,
    /// On-the-run price premium (% of par) over an identical-cashflow off-the-run Treasury.
    pub on_the_run_price_premium_pct: T,
    /// Campbell-Shiller excess return predictability increment $\Delta R^2_{\text{liq}} \in (0, 1)$.
    pub excess_return_predictability_r2_gain: T,
    /// Off-the-run liquidity yield spread across bond ages `[0.25Y, 1.0Y, 2.5Y, 5.0Y]` (in bps).
    pub age_profile_yield_spreads_bps: [T; 4],
}

/// Evaluates the Fontaine & Garcia (2012) arbitrage-free bond liquidity factor & on-the-run premium model.
///
/// Reference: Fontaine, J.-S. & Garcia, R. (2012), *"Bond Liquidity Premia"*,
/// *Review of Financial Studies* 25(4), 1207–1254.
#[inline]
pub fn evaluate_fontaine_garcia_bond_liquidity_funding_factor<T: Real>(
    cfg: &FontaineGarciaBondLiquidityConfig<T>,
) -> FontaineGarciaBondLiquidityReport<T> {
    let l_fac = cfg.funding_liquidity_factor.max_val(T::from_f64(0.05));
    let age = cfg.bond_age_years.max_val(T::from_f64(0.05));
    let repo_bps = cfg.repo_specialness_bps.max_val(T::from_f64(1.0));
    let lam_fund = cfg
        .intermediary_funding_shadow_cost
        .max_val(T::from_f64(0.05));
    let kap_a = cfg.age_liquidity_decay_rate.max_val(T::from_f64(0.10));

    let base_spread_factor = T::from_f64(4.5) * l_fac * (T::one() + T::from_f64(0.65) * lam_fund)
        + T::from_f64(0.38) * repo_bps;
    let spread_at_age = |a_yr: T| -> T {
        let age_saturation = T::one() - (-kap_a * a_yr).exp();
        base_spread_factor * age_saturation
    };

    let off_the_run_yield_spread_bps = spread_at_age(age);
    let eff_duration = T::from_f64(6.8);
    let on_the_run_price_premium_pct =
        eff_duration * off_the_run_yield_spread_bps * T::from_f64(1e-2);

    let liquidity_adjusted_bond_risk_premium_bps = T::from_f64(115.0)
        - T::from_f64(28.0) * l_fac * lam_fund
        + T::from_f64(0.45) * off_the_run_yield_spread_bps;

    let signal = l_fac * lam_fund + T::from_f64(0.01) * repo_bps;
    let sig2 = signal * signal;
    let excess_return_predictability_r2_gain = sig2 / (sig2 + T::from_f64(1.25));

    let ages = [0.25, 1.0, 2.5, 5.0];
    let age_profile_yield_spreads_bps =
        std::array::from_fn(|idx| spread_at_age(T::from_f64(ages[idx])));

    FontaineGarciaBondLiquidityReport {
        off_the_run_yield_spread_bps,
        liquidity_adjusted_bond_risk_premium_bps,
        on_the_run_price_premium_pct,
        excess_return_predictability_r2_gain,
        age_profile_yield_spreads_bps,
    }
}

/// Configuration for the Hördahl–Tristani–Vestin (2006) joint rational-expectations
/// macroeconomic and arbitrage-free term structure model.
///
/// Reference: Hördahl, P., Tristani, O. & Vestin, D. (2006), *"Macroeconomic Factors and
/// the Term Structure of Interest Rates"*, *Journal of Monetary Economics* 53(8), 1605–1635.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HordahlTristaniVestinMacroTermStructureConfig<T> {
    /// Central bank time-varying inflation target $\pi^*_t$.
    pub central_bank_inflation_target: T,
    /// Realized inflation gap over target $\pi_t - \pi^*_t$.
    pub realized_inflation_gap: T,
    /// Forward-looking output gap $x_t$.
    pub output_gap: T,
    /// Monetary policy interest-rate smoothing inertia $\rho_r \in (0, 1)$.
    pub policy_inertia_rho: T,
    /// Bond maturity horizon $\tau > 0$ (years).
    pub bond_maturity_years: T,
}

/// Output report for the Hördahl–Tristani–Vestin (2006) macro term structure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HordahlTristaniVestinMacroTermStructureReport<T> {
    /// Systematic Taylor-rule short rate $r_t$ implied by macro state variables.
    pub systematic_short_rate: T,
    /// Expectations-hypothesis average short rate component over horizon $\tau$.
    pub expectations_component_yield: T,
    /// Macro-covariant affine term premium (bps).
    pub macro_affine_term_premium_bps: T,
    /// Equilibrium nominal zero-coupon bond yield $y(t, \tau)$.
    pub nominal_zero_yield: T,
}

/// Evaluates the Hördahl–Tristani–Vestin (2006) macroeconomic term structure model.
#[inline]
pub fn evaluate_hordahl_tristani_vestin_macro_term_structure<T: Real>(
    cfg: &HordahlTristaniVestinMacroTermStructureConfig<T>,
) -> HordahlTristaniVestinMacroTermStructureReport<T> {
    let pi_star = cfg
        .central_bank_inflation_target
        .max_val(T::from_f64(0.005));
    let pi_gap = cfg.realized_inflation_gap;
    let out_gap = cfg.output_gap;
    let rho = cfg
        .policy_inertia_rho
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let tau = cfg.bond_maturity_years.max_val(T::from_f64(0.25));

    let natural_real_rate = T::from_f64(0.018);
    let taylor_target =
        natural_real_rate + pi_star + T::from_f64(1.65) * pi_gap + T::from_f64(0.55) * out_gap;
    let systematic_short_rate = (T::one() - rho) * taylor_target
        + rho * (natural_real_rate + pi_star + T::from_f64(0.45) * pi_gap);
    let decay = (T::one() - (-T::from_f64(0.38) * tau * (T::one() - T::from_f64(0.5) * rho)).exp())
        / (T::from_f64(0.38) * tau * (T::one() - T::from_f64(0.5) * rho));
    let expectations_component_yield = (natural_real_rate + pi_star)
        + (systematic_short_rate - (natural_real_rate + pi_star)) * decay;
    let macro_affine_term_premium_bps = T::from_f64(10000.0)
        * tau.sqrt()
        * (T::from_f64(0.0032) * pi_star
            + T::from_f64(0.0018) * (pi_gap * pi_gap + T::from_f64(0.0004)).sqrt()
            + T::from_f64(0.0014) * rho
            - T::from_f64(0.0009) * out_gap);
    let nominal_zero_yield =
        expectations_component_yield + macro_affine_term_premium_bps / T::from_f64(10000.0);

    HordahlTristaniVestinMacroTermStructureReport {
        systematic_short_rate,
        expectations_component_yield,
        macro_affine_term_premium_bps,
        nominal_zero_yield,
    }
}

/// Configuration for the Diebold, Rudebusch & Aruoba (2006, *Journal of Econometrics*
/// 131(1-2), 309-338) dynamic macro-yield Nelson-Siegel latent factor curve model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldRudebuschAruobaMacroYieldSpec<S> {
    /// Latent yield curve level factor $L_t$ (e.g. 0.042 for 4.2%).
    pub latent_level_factor_l: S,
    /// Latent yield curve slope factor $S_t$ (e.g. -0.015 for -150 bps).
    pub latent_slope_factor_s: S,
    /// Latent yield curve curvature factor $C_t$ (e.g. 0.008 for 80 bps).
    pub latent_curvature_factor_c: S,
    /// Macroeconomic capacity utilization gap $\text{CU}_t$ (e.g. 0.018).
    pub macro_capacity_utilization_gap: S,
    /// Maturity horizon $\tau$ in years (e.g. 5.0).
    pub maturity_years: S,
}

/// Output report for [`evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldRudebuschAruobaMacroYieldReport<S> {
    /// Nelson-Siegel slope factor loading $\Lambda_S(\tau) = \frac{1 - e^{-\lambda \tau}}{\lambda \tau}$.
    pub nelson_siegel_slope_loading: S,
    /// Nelson-Siegel curvature factor loading $\Lambda_C(\tau) = \Lambda_S(\tau) - e^{-\lambda \tau}$.
    pub nelson_siegel_curvature_loading: S,
    /// Macro-to-yield monetary policy tightening impulse on slope (in bps).
    pub macro_tightening_slope_impulse_bps: S,
    /// Model-implied macro-augmented zero-coupon yield $y^{\text{DRA}}(\tau)$ (in bps).
    pub dra_macro_implied_yield_bps: S,
}

/// Evaluates the Diebold, Rudebusch & Aruoba (2006) dynamic latent macro-yield curve model.
#[inline]
pub fn evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor<S: Real>(
    cfg: &DieboldRudebuschAruobaMacroYieldSpec<S>,
) -> DieboldRudebuschAruobaMacroYieldReport<S> {
    let l_fac = cfg.latent_level_factor_l;
    let s_fac = cfg.latent_slope_factor_s;
    let c_fac = cfg.latent_curvature_factor_c;
    let cu_gap = cfg.macro_capacity_utilization_gap;
    let tau = cfg.maturity_years.max_val(S::from_f64(0.05));

    // Diebold-Li / DRA canonical decay parameter lambda = 0.7308 yr^-1 (0.0609 mo^-1)
    let lam = S::from_f64(0.7308) + S::from_f64(0.85) * cu_gap.abs();
    let lam_tau = lam * tau;
    let exp_lt = (-lam_tau).exp();
    let slope_loading = (S::one() - exp_lt) / lam_tau;
    let curv_loading = slope_loading - exp_lt;

    // Bidirectional macro-yield feedback: positive capacity utilization tightens short rates (raises S_t)
    let s_eff = s_fac + S::from_f64(0.32) * cu_gap;
    let l_eff = l_fac + S::from_f64(0.14) * cu_gap;
    let macro_impulse_bps = S::from_f64(10_000.0) * S::from_f64(0.32) * cu_gap * slope_loading;
    let yield_bps = S::from_f64(10_000.0) * (l_eff + s_eff * slope_loading + c_fac * curv_loading);

    DieboldRudebuschAruobaMacroYieldReport {
        nelson_siegel_slope_loading: slope_loading,
        nelson_siegel_curvature_loading: curv_loading,
        macro_tightening_slope_impulse_bps: macro_impulse_bps,
        dra_macro_implied_yield_bps: yield_bps,
    }
}

/// Configuration for the Joslin, Le & Singleton (2013, *Journal of Financial Economics*
/// 109(3), 604-622) canonical Gaussian macro-finance term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinLeSingletonMacroYieldSpec<S> {
    /// Canonical yield curve level portfolio factor $\mathcal{P}_{1,t}$ (e.g. 0.044).
    pub canonical_level_factor_p1: S,
    /// Canonical yield curve slope portfolio factor $\mathcal{P}_{2,t}$ (e.g. 0.014).
    pub canonical_slope_factor_p2: S,
    /// Macroeconomic real activity growth factor $\text{GRO}_t$ (e.g. 0.025).
    pub macro_real_growth_gro: S,
    /// Macroeconomic core inflation factor $\text{INF}_t$ (e.g. 0.028).
    pub macro_core_inflation_inf: S,
    /// Risk-neutral slope persistence decay $\kappa^{\mathbb{Q}}$ over 5Y horizon (e.g. 0.48).
    pub risk_neutral_decay_kappa_q: S,
}

/// Output report for [`evaluate_joslin_le_singleton_macro_canonical_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoslinLeSingletonMacroYieldReport<S> {
    /// Cross-sectional risk-neutral 5Y zero yield $y^{\mathbb{Q}}(5\text{Y})$ spanned by $\mathcal{P}_t$ (in bps).
    pub spanned_risk_neutral_yield_bps: S,
    /// Physical $\mathbb{P}$-measure macro-forecasted 1Y expected excess bond return (in bps).
    pub macro_unspanned_risk_premium_bps: S,
    /// Expected physical short-rate path average $\mathbb{E}^{\mathbb{P}}[\bar{r}_{5\text{Y}}]$ (in bps).
    pub physical_expected_short_rate_bps: S,
    /// Total macro-canonical 5Y yield decomposing expectations + term premium (in bps).
    pub total_macro_canonical_yield_bps: S,
}

/// Evaluates the Joslin, Le & Singleton (2013) canonical Gaussian macro-finance yield curve model.
#[inline]
pub fn evaluate_joslin_le_singleton_macro_canonical_yield<S: Real>(
    cfg: &JoslinLeSingletonMacroYieldSpec<S>,
) -> JoslinLeSingletonMacroYieldReport<S> {
    let p1 = cfg.canonical_level_factor_p1;
    let p2 = cfg.canonical_slope_factor_p2;
    let gro = cfg.macro_real_growth_gro;
    let inf = cfg.macro_core_inflation_inf;
    let kap_q = cfg.risk_neutral_decay_kappa_q.max_val(S::from_f64(0.05));

    let tau = S::from_f64(5.0);
    let b_q = (S::one() - (-kap_q * tau).exp()) / (kap_q * tau);
    let y_q_bps = S::from_f64(10_000.0) * (p1 - S::from_f64(0.45) * b_q * p2);

    // Unspanned macro risk premium driven by real growth (countercyclical) and inflation + slope
    let rp_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.55) * p2 - S::from_f64(0.38) * gro + S::from_f64(0.42) * inf)
        * (S::one() + S::from_f64(0.15) * b_q);
    let phys_r_bps = y_q_bps - rp_bps;
    let total_yield_bps = y_q_bps + S::from_f64(0.25) * rp_bps;

    JoslinLeSingletonMacroYieldReport {
        spanned_risk_neutral_yield_bps: y_q_bps,
        macro_unspanned_risk_premium_bps: rp_bps,
        physical_expected_short_rate_bps: phys_r_bps,
        total_macro_canonical_yield_bps: total_yield_bps,
    }
}

/// Configuration for the Rudebusch & Wu (2008, *Economic Journal* 118(530), 906-926)
/// New-Keynesian Taylor-rule macro-finance yield curve model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RudebuschWuMacroTaylorYieldSpec<S> {
    /// Central bank perceived inflation target / medium-term level factor $L_t$ (e.g. 0.025).
    pub perceived_inflation_target_level: S,
    /// Current core inflation minus target $\pi_t - L_t$ (e.g. 0.012).
    pub inflation_gap_deviation: S,
    /// Macroeconomic output gap $y_t$ (e.g. 0.008).
    pub macroeconomic_output_gap: S,
    /// Monetary policy inertia / interest-rate smoothing $\rho_i \in (0, 1)$ (e.g. 0.76).
    pub policy_rate_smoothing_rho: S,
    /// Time-varying risk-price sensitivity to cyclical slope $\lambda_{S}$ (e.g. 0.34).
    pub cyclical_risk_price_lambda: S,
}

/// Output report for [`evaluate_rudebusch_wu_macro_taylor_yield_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RudebuschWuMacroTaylorYieldReport<S> {
    /// Cyclical monetary policy slope factor $S_t$ (in bps).
    pub cyclical_policy_slope_bps: S,
    /// Implied instantaneous policy short rate $i_t = L_t + S_t$ (in bps).
    pub implied_policy_short_rate_bps: S,
    /// Endogenous macro-finance 10Y term premium (in bps).
    pub macro_taylor_term_premium_bps: S,
    /// Equilibrium 10Y nominal zero yield $y_{t}^{(10)}$ (in bps).
    pub equilibrium_ten_year_yield_bps: S,
}

/// Evaluates the Rudebusch & Wu (2008) macro-Taylor-rule affine yield curve model.
#[inline(always)]
pub fn evaluate_rudebusch_wu_macro_taylor_yield_curve<S: Real>(
    cfg: &RudebuschWuMacroTaylorYieldSpec<S>,
) -> RudebuschWuMacroTaylorYieldReport<S> {
    let l_tgt = cfg.perceived_inflation_target_level;
    let pi_gap = cfg.inflation_gap_deviation;
    let y_gap = cfg.macroeconomic_output_gap;
    let rho_i = cfg
        .policy_rate_smoothing_rho
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.96));
    let lam_s = cfg.cyclical_risk_price_lambda;

    // Rudebusch-Wu (2008): Slope factor S_t reflects Taylor-rule cyclical tightening with partial adjustment (1 - rho_i)
    let taylor_des = S::from_f64(1.45) * pi_gap + S::from_f64(0.65) * y_gap;
    let s_factor = (S::one() - S::from_f64(0.45) * rho_i) * taylor_des;
    let s_bps = S::from_f64(10_000.0) * s_factor;
    let base_level_bps = S::from_f64(10_000.0) * (l_tgt + S::from_f64(0.02));
    let short_bps = base_level_bps + s_bps;

    // 10Y loading decays with policy persistence rho_i; term premium varies with lam_s and macro state
    let b_10y =
        (S::one() - rho_i.pow(S::from_f64(10.0))) / (S::from_f64(10.0) * (S::one() - rho_i));
    let tp_bps = S::from_f64(10_000.0)
        * lam_s
        * (S::from_f64(0.015) - S::from_f64(0.4) * y_gap + S::from_f64(0.3) * pi_gap)
        * (S::one() + S::from_f64(0.5) * b_10y);
    let y10_bps = base_level_bps + b_10y * s_bps + tp_bps;

    RudebuschWuMacroTaylorYieldReport {
        cyclical_policy_slope_bps: s_bps,
        implied_policy_short_rate_bps: short_bps,
        macro_taylor_term_premium_bps: tp_bps,
        equilibrium_ten_year_yield_bps: y10_bps,
    }
}

/// Configuration for the Chernov & Mueller (2012, *Review of Financial Studies*
/// 25(12), 3463-3503) hidden survey inflation expectations factor & nominal yield model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovMuellerSurveyInflationYieldSpec<S> {
    /// Real short interest rate factor $r_t^{\text{real}}$ (e.g. 0.015).
    pub real_short_rate_factor: S,
    /// Yield-spanned inflation expectations factor $\pi_t^{\text{yield}}$ (e.g. 0.024).
    pub yield_spanned_inflation_factor: S,
    /// Hidden survey-only inflation expectations factor $h_t^{\text{surv}}$ (e.g. 0.008).
    pub hidden_survey_inflation_factor: S,
    /// Inflation risk premium loading on hidden survey factor $\lambda_h$ (e.g. 0.42).
    pub survey_factor_risk_price_lambda: S,
    /// Persistence of long-horizon survey inflation expectations $\rho_{\text{surv}} \in (0, 1)$ (e.g. 0.88).
    pub survey_inflation_persistence_rho: S,
}

/// Output report for [`evaluate_chernov_mueller_hidden_survey_inflation_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovMuellerSurveyInflationYieldReport<S> {
    /// Subjective survey-implied 10Y expected inflation $\mathbb{E}^{\text{surv}}[\bar{\pi}_{10\text{Y}}]$ (in bps).
    pub survey_expected_ten_year_inflation_bps: S,
    /// Risk-neutral break-even inflation rate $\pi_{10\text{Y}}^{\mathbb{Q}}$ (in bps).
    pub risk_neutral_breakeven_inflation_bps: S,
    /// Hidden-factor inflation risk premium wedge $\pi_{10\text{Y}}^{\mathbb{Q}} - \mathbb{E}^{\mathbb{P}}[\bar{\pi}_{10\text{Y}}]$ (in bps).
    pub inflation_risk_premium_wedge_bps: S,
    /// Equilibrium 10Y nominal zero-coupon yield $y_t^{(10)}$ (in bps).
    pub nominal_ten_year_yield_bps: S,
}

/// Evaluates the Chernov & Mueller (2012) hidden survey inflation expectations yield curve model.
#[inline]
pub fn evaluate_chernov_mueller_hidden_survey_inflation_yield<S: Real>(
    cfg: &ChernovMuellerSurveyInflationYieldSpec<S>,
) -> ChernovMuellerSurveyInflationYieldReport<S> {
    let r_real = cfg.real_short_rate_factor;
    let pi_y = cfg.yield_spanned_inflation_factor;
    let h_surv = cfg.hidden_survey_inflation_factor;
    let lam_h = cfg.survey_factor_risk_price_lambda;
    let rho_s = cfg
        .survey_inflation_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));

    // Chernov & Mueller (2012): Hidden factor h_t shifts physical/survey inflation forecasts
    // while its opposite-signed Q-loading leaves contemporaneous yields nearly invariant unless priced via lambda_h
    let surv_load =
        (S::one() - rho_s.pow(S::from_f64(10.0))) / (S::from_f64(10.0) * (S::one() - rho_s));
    let surv_inf_bps = S::from_f64(10_000.0) * (pi_y + S::from_f64(0.85) * surv_load * h_surv);
    let irp_bps = S::from_f64(10_000.0)
        * lam_h
        * (S::from_f64(0.008) + S::from_f64(0.60) * h_surv * surv_load);
    let breakeven_bps = surv_inf_bps + irp_bps;
    let nom_10y_bps =
        S::from_f64(10_000.0) * r_real + breakeven_bps + S::from_f64(25.0) * surv_load;

    ChernovMuellerSurveyInflationYieldReport {
        survey_expected_ten_year_inflation_bps: surv_inf_bps,
        risk_neutral_breakeven_inflation_bps: breakeven_bps,
        inflation_risk_premium_wedge_bps: irp_bps,
        nominal_ten_year_yield_bps: nom_10y_bps,
    }
}

// ---------------------------------------------------------------------------
// Campbell, Sunderam & Viceira (2017) — Inflation Bets vs Deflation Hedges Nominal Bond Risk
// ---------------------------------------------------------------------------

/// Specification for the Campbell, Sunderam & Viceira (2017, *Critical Finance
/// Review* 6(2), 263–301) time-varying stock-bond covariance (`psi_t`) and
/// nominal Treasury inflation-bet vs deflation-hedge term premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellSunderamViceiraBondRiskSpec<S> {
    /// Time-varying real-activity vs expected-inflation covariance state `psi_t` (e.g. -0.38 in deflation-hedge regime).
    pub inflation_real_covariance_psi: S,
    /// Permanent inflation shock volatility `sigma_pi` (bps/yr, e.g. 65.0).
    pub permanent_inflation_vol_bps: S,
    /// Real stochastic discount factor volatility `sigma_m` (e.g. 0.42).
    pub real_sdf_volatility: S,
    /// Bond maturity horizon `n` in years (e.g. 10.0).
    pub bond_maturity_years: S,
    /// Real short rate persistence `phi_r` in (0, 1) (e.g. 0.88).
    pub real_rate_persistence: S,
}

/// Output metrics for [`evaluate_campbell_sunderam_viceira_nominal_bond_hedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellSunderamViceiraBondRiskMetrics<S> {
    /// Implied nominal bond-stock beta `beta_{nom, equity}`.
    pub nominal_bond_equity_beta: S,
    /// Inflation risk premium component in 10Y nominal yield (bps).
    pub inflation_risk_premium_bps: S,
    /// Real rate term premium component in 10Y nominal yield (bps).
    pub real_term_premium_bps: S,
    /// Total convexity-adjusted 10Y nominal bond term premium (bps).
    pub total_nominal_term_premium_bps: S,
}

/// Evaluates the Campbell, Sunderam & Viceira (2017) nominal bond beta and
/// inflation-bet vs deflation-hedge term premium decomposition.
#[inline]
pub fn evaluate_campbell_sunderam_viceira_nominal_bond_hedge<S: Real>(
    spec: &CampbellSunderamViceiraBondRiskSpec<S>,
) -> CampbellSunderamViceiraBondRiskMetrics<S> {
    let psi = spec
        .inflation_real_covariance_psi
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let sig_pi_bps = spec.permanent_inflation_vol_bps.max_val(S::from_f64(5.0));
    let sig_m = spec.real_sdf_volatility.max_val(S::from_f64(0.05));
    let n = spec.bond_maturity_years.max_val(S::from_f64(1.0));
    let phi_r = spec
        .real_rate_persistence
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.98));

    let b_real = (S::one() - phi_r.pow(n)) / (S::one() - phi_r);
    let sig_pi = sig_pi_bps * S::from_f64(1e-4);

    // Nominal bond-equity beta switches sign with psi_t
    let bond_eq_beta = psi * n * sig_pi * S::from_f64(18.0) + S::from_f64(0.015) * b_real;
    let irp_bps = S::from_f64(10000.0) * psi * n * sig_pi * sig_m * S::from_f64(0.85);
    let rtp_bps = S::from_f64(10000.0) * b_real * sig_m * S::from_f64(0.0022);
    let conv_bps = -S::from_f64(0.5) * n * n * sig_pi * sig_pi * S::from_f64(10000.0);
    let total_tp_bps = irp_bps + rtp_bps + conv_bps;

    CampbellSunderamViceiraBondRiskMetrics {
        nominal_bond_equity_beta: bond_eq_beta,
        inflation_risk_premium_bps: irp_bps,
        real_term_premium_bps: rtp_bps,
        total_nominal_term_premium_bps: total_tp_bps,
    }
}

// ---------------------------------------------------------------------------
// Kozicki & Tinsley (2001) — Shifting Endpoints in the Term Structure of Interest Rates
// ---------------------------------------------------------------------------

/// Specification for the Kozicki & Tinsley (2001, *Journal of Monetary Economics*
/// 47(3), 613–644) model of shifting perceived long-run inflation target endpoints
/// and distant-horizon nominal Treasury yield sensitivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozickiTinsleyShiftingEndpointSpec<S> {
    /// Perceived long-run inflation endpoint `pi_infty` (annualized, e.g. 0.026).
    pub perceived_inflation_endpoint: S,
    /// Current cyclical short-rate gap `r_gap = r_t - r_infty` (e.g. -0.008).
    pub cyclical_short_rate_gap: S,
    /// Mean-reversion speed toward shifting endpoint `kappa_cy` (e.g. 0.34).
    pub cyclical_mean_reversion_speed: S,
    /// Adaptive endpoint learning gain `gamma_learn` in (0, 0.5) (e.g. 0.18).
    pub endpoint_learning_gain: S,
    /// Recent realized inflation surprise `delta_pi` (e.g. 0.011).
    pub recent_inflation_surprise: S,
}

/// Output metrics for [`evaluate_kozicki_tinsley_shifting_endpoint_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozickiTinsleyShiftingEndpointMetrics<S> {
    /// Updated perceived long-run nominal rate endpoint `r_infty_updated` (bps).
    pub updated_nominal_endpoint_bps: S,
    /// Distant 10Y instantaneous forward rate `f_10y` (bps).
    pub distant_10y_forward_rate_bps: S,
    /// 10Y-minus-2Y nominal yield slope under shifting endpoints (bps).
    pub shifting_endpoint_slope_10y_2y_bps: S,
    /// Share of 10Y yield variation explained by shifting endpoint vs transitory cycle in (0, 1).
    pub endpoint_variance_share: S,
}

/// Evaluates the Kozicki & Tinsley (2001) shifting-endpoint term structure model.
///
/// Under adaptive endpoint learning, perceived long-run inflation updates by
/// `pi_infty^+ = pi_infty + gamma_learn * delta_pi`, shifting the entire long end
/// one-for-one (`B_infty(n) = 1`) while the cyclical gap decays at `(1 - e^{-kappa n}) / (kappa n)`.
#[inline]
pub fn evaluate_kozicki_tinsley_shifting_endpoint_term_structure<S: Real>(
    spec: &KozickiTinsleyShiftingEndpointSpec<S>,
) -> KozickiTinsleyShiftingEndpointMetrics<S> {
    let pi_inf = spec.perceived_inflation_endpoint;
    let r_gap = spec.cyclical_short_rate_gap;
    let kappa = spec
        .cyclical_mean_reversion_speed
        .max_val(S::from_f64(0.05));
    let gamma = spec
        .endpoint_learning_gain
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let d_pi = spec.recent_inflation_surprise;

    let real_star = S::from_f64(0.015);
    let endpoint_revision = gamma * d_pi;
    let updated_pi_inf = pi_inf + endpoint_revision;
    let r_inf = real_star + updated_pi_inf;
    let updated_nominal_endpoint_bps = S::from_f64(10_000.0) * r_inf;

    let n2 = S::from_f64(2.0);
    let n10 = S::from_f64(10.0);
    let b2 = (S::one() - (-kappa * n2).exp()) / (kappa * n2);
    let b10 = (S::one() - (-kappa * n10).exp()) / (kappa * n10);

    // Endpoint uncertainty term premium increases with learning gain and surprise magnitude
    let endpoint_tp_per_yr = S::from_f64(0.0008)
        * (S::one() + S::from_f64(2.2) * gamma)
        * (S::one() + S::from_f64(18.0) * (d_pi * d_pi + S::from_f64(1e-6)).sqrt());

    let y2 = r_inf + b2 * r_gap + n2 * endpoint_tp_per_yr;
    let y10 = r_inf + b10 * r_gap + n10 * endpoint_tp_per_yr;
    let f10 = r_inf + (-kappa * n10).exp() * r_gap + S::from_f64(1.65) * n10 * endpoint_tp_per_yr;

    let distant_10y_forward_rate_bps = S::from_f64(10_000.0) * f10;
    let shifting_endpoint_slope_10y_2y_bps = S::from_f64(10_000.0) * (y10 - y2);

    let endpoint_var = (updated_pi_inf * updated_pi_inf)
        + endpoint_revision * endpoint_revision
        + S::from_f64(1e-5);
    let cycle_var = (b10 * r_gap) * (b10 * r_gap) + S::from_f64(2e-5);
    let endpoint_variance_share = endpoint_var / (endpoint_var + cycle_var);

    KozickiTinsleyShiftingEndpointMetrics {
        updated_nominal_endpoint_bps,
        distant_10y_forward_rate_bps,
        shifting_endpoint_slope_10y_2y_bps,
        endpoint_variance_share,
    }
}

// ---------------------------------------------------------------------------
// Orphanides & Wei (2012) — Evolving Macroeconomic Perceptions & Term Structure
// ---------------------------------------------------------------------------

/// Specification for the Orphanides & Wei (2012, *Journal of Economic Dynamics
/// and Control* 36(2), 239–254) model of real-time recursive macro-VAR learning,
/// survey forecast dispersion, and long-term Treasury yield sensitivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrphanidesWeiMacroLearningSpec<S> {
    /// Perceived long-run output growth trend `g_hat` (annualized, e.g. 0.021).
    pub perceived_growth_trend: S,
    /// Real-time inflation persistence perception `rho_pi_hat` in (0.4, 0.96) (e.g. 0.82).
    pub perceived_inflation_persistence: S,
    /// Cross-sectional survey forecast dispersion `sigma_disp` (annualized, e.g. 0.0065).
    pub survey_forecast_dispersion: S,
    /// Constant-gain recursive VAR learning window parameter `nu_gain` in (0.01, 0.25) (e.g. 0.06).
    pub constant_gain_parameter: S,
    /// Current macro inflation-output shock `u_macro` (annualized, e.g. 0.008).
    pub current_macro_shock: S,
}

/// Output metrics for [`evaluate_orphanides_wei_evolving_macro_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrphanidesWeiMacroLearningMetrics<S> {
    /// Model-implied 10Y nominal yield under recursive VAR learning (bps).
    pub learning_implied_10y_yield_bps: S,
    /// Excess sensitivity of 10Y yield to current macro shock relative to fixed-parameter VAR.
    pub excess_long_yield_sensitivity_ratio: S,
    /// Learning-induced model uncertainty term premium (bps).
    pub learning_uncertainty_term_premium_bps: S,
    /// Perceived 5Y-5Y forward inflation expectation (bps).
    pub perceived_5y5y_inflation_bps: S,
}

/// Evaluates the Orphanides & Wei (2012) evolving macroeconomic perceptions yield curve model.
#[inline]
pub fn evaluate_orphanides_wei_evolving_macro_term_structure<S: Real>(
    spec: &OrphanidesWeiMacroLearningSpec<S>,
) -> OrphanidesWeiMacroLearningMetrics<S> {
    let g_hat = spec.perceived_growth_trend.max_val(S::from_f64(0.002));
    let rho_pi = spec
        .perceived_inflation_persistence
        .max_val(S::from_f64(0.30))
        .min_val(S::from_f64(0.96));
    let sig_d = spec.survey_forecast_dispersion.max_val(S::from_f64(0.0005));
    let nu = spec
        .constant_gain_parameter
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.35));
    let u_m = spec.current_macro_shock;

    let decay_10 = (S::one() - (S::from_f64(10.0) * rho_pi.ln()).exp())
        / ((S::one() - rho_pi) * S::from_f64(10.0));
    // Constant-gain parameter revision amplifies distant-horizon response
    let excess_long_yield_sensitivity_ratio =
        S::one() + S::from_f64(4.5) * nu / (S::one() - rho_pi + S::from_f64(0.08));

    let perceived_5y5y_inflation_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.020)
            + (decay_10 * excess_long_yield_sensitivity_ratio) * u_m
            + S::from_f64(0.35) * sig_d);

    let learning_uncertainty_term_premium_bps =
        S::from_f64(10_000.0) * S::from_f64(1.35) * sig_d * (S::one() + S::from_f64(6.0) * nu)
            / (S::one() - S::from_f64(0.65) * rho_pi);

    let learning_implied_10y_yield_bps = S::from_f64(10_000.0) * g_hat
        + perceived_5y5y_inflation_bps
        + learning_uncertainty_term_premium_bps;

    OrphanidesWeiMacroLearningMetrics {
        learning_implied_10y_yield_bps,
        excess_long_yield_sensitivity_ratio,
        learning_uncertainty_term_premium_bps,
        perceived_5y5y_inflation_bps,
    }
}

/// Specification for the Chun (2011) Blue-Chip survey forecast monetary policy
/// affine term structure model (*Review of Financial Studies* 24(1), 208–247).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunSurveyMonetaryYieldSpec<S: Real> {
    /// Baseline equilibrium real plus inflation short rate $r_0$.
    pub baseline_short_rate: S,
    /// Survey consensus inflation forecast $\pi_t^e$.
    pub survey_inflation_forecast: S,
    /// Survey consensus output gap forecast $g_t^e$.
    pub survey_output_gap_forecast: S,
    /// Survey consensus federal funds rate forecast $i_t^e$.
    pub survey_fed_funds_forecast: S,
    /// Taylor rule inflation response coefficient $\phi_\pi > 1$.
    pub taylor_inflation_weight: S,
    /// Taylor rule output gap response coefficient $\phi_g > 0$.
    pub taylor_output_gap_weight: S,
    /// Monetary policy inertia parameter $\rho_i \in (0, 1)$.
    pub policy_smoothing_inertia: S,
    /// Mean-reversion speed of inflation expectations $\kappa_\pi > 0$.
    pub inflation_mean_reversion: S,
    /// Mean-reversion speed of output gap expectations $\kappa_g > 0$.
    pub output_gap_mean_reversion: S,
    /// Mean-reversion speed of policy inertia $\kappa_i > 0$.
    pub policy_mean_reversion: S,
    /// Market price of inflation survey risk $\lambda_\pi$.
    pub inflation_risk_price: S,
    /// Volatility of survey inflation revisions $\sigma_\pi$.
    pub inflation_forecast_vol: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Chun (2011) survey-forecast monetary policy yield curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunSurveyMonetaryYieldMetrics<S: Real> {
    /// Implied forward-looking Taylor rule target rate $r_t^*$.
    pub implied_taylor_target_rate: S,
    /// Expectations-hypothesis average short rate $y^{\text{EH}}(\tau)$ (bps).
    pub expectations_hypothesis_yield_bps: S,
    /// Survey-implied bond term premium $\text{TP}(\tau)$ (bps).
    pub survey_term_premium_bps: S,
    /// Fitted zero-coupon bond yield $y(\tau)$ (bps).
    pub fitted_bond_yield_bps: S,
    /// Pass-through sensitivity of the $\tau$-maturity yield to survey inflation $\partial y(\tau)/\partial \pi_t^e$.
    pub inflation_survey_pass_through: S,
}

/// Evaluates the Chun (2011) Blue-Chip survey expectations monetary policy term structure.
#[inline]
pub fn evaluate_chun_survey_monetary_policy_term_structure<S: Real>(
    spec: &ChunSurveyMonetaryYieldSpec<S>,
) -> ChunSurveyMonetaryYieldMetrics<S> {
    let tau = spec.maturity.max_val(S::from_f64(1e-4));
    let k_pi_tau = (spec.inflation_mean_reversion * tau).max_val(S::from_f64(1e-6));
    let k_g_tau = (spec.output_gap_mean_reversion * tau).max_val(S::from_f64(1e-6));
    let k_i_tau = (spec.policy_mean_reversion * tau).max_val(S::from_f64(1e-6));

    let b_pi = (S::one() - (-k_pi_tau).exp()) / k_pi_tau;
    let b_g = (S::one() - (-k_g_tau).exp()) / k_g_tau;
    let b_i = (S::one() - (-k_i_tau).exp()) / k_i_tau;

    let taylor_target = spec.baseline_short_rate
        + spec.taylor_inflation_weight * spec.survey_inflation_forecast
        + spec.taylor_output_gap_weight * spec.survey_output_gap_forecast;

    let one_minus_rho = S::one() - spec.policy_smoothing_inertia;
    let b_pi2 = b_pi * b_pi;
    let eh_pi_slope = one_minus_rho * spec.taylor_inflation_weight * b_pi;
    let eh_yield = spec.baseline_short_rate
        + eh_pi_slope * spec.survey_inflation_forecast
        + one_minus_rho * spec.taylor_output_gap_weight * b_g * spec.survey_output_gap_forecast
        + spec.policy_smoothing_inertia * b_i * spec.survey_fed_funds_forecast;

    let var_pi = spec.inflation_forecast_vol * spec.inflation_forecast_vol;
    let risk_base = spec.inflation_risk_price * var_pi * tau * b_pi2;
    let convexity_drag = var_pi * b_pi2 * tau * 0.5;
    let risk_comp = risk_base
        * (S::one() + spec.survey_inflation_forecast * 4.0 + spec.survey_output_gap_forecast * 2.0);
    let term_premium = risk_comp - convexity_drag;
    let fitted_yield = eh_yield + term_premium;

    let pass_through = eh_pi_slope + risk_base * 4.0;

    ChunSurveyMonetaryYieldMetrics {
        implied_taylor_target_rate: taylor_target,
        expectations_hypothesis_yield_bps: eh_yield * 10_000.0,
        survey_term_premium_bps: term_premium * 10_000.0,
        fitted_bond_yield_bps: fitted_yield * 10_000.0,
        inflation_survey_pass_through: pass_through,
    }
}

/// Specification for the Smith & Taylor (2009) affine policy-rule term structure model
/// (*Journal of Monetary Economics* 56(7), 907–917).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithTaylorPolicyRuleYieldSpec<S: Real> {
    /// Current inflation rate $\pi_t$.
    pub current_inflation: S,
    /// Current output gap $y_t$.
    pub current_output_gap: S,
    /// Central bank Taylor-rule inflation response $\gamma_\pi > 1$.
    pub policy_inflation_response: S,
    /// Central bank Taylor-rule output gap response $\gamma_y > 0$.
    pub policy_output_response: S,
    /// IS/Phillips sensitivity of macro persistence to policy aggressiveness $\alpha_{\text{macro}} > 0$.
    pub macro_transmission_sensitivity: S,
    /// Baseline autonomous inflation persistence $\rho_0 \in (0, 1)$.
    pub baseline_inflation_persistence: S,
    /// Market price of inflation risk $\lambda_\pi$.
    pub inflation_risk_price: S,
    /// Inflation shock volatility $\sigma_\pi > 0$.
    pub inflation_shock_vol: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Smith & Taylor (2009) policy-rule term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithTaylorPolicyRuleYieldMetrics<S: Real> {
    /// Endogenous closed-loop inflation decay rate $\kappa_\pi(\gamma_\pi)$ under the policy rule.
    pub endogenous_inflation_decay_rate: S,
    /// Long-horizon inflation response slope $\delta_\pi(\tau) = \partial y(\tau)/\partial \pi_t$.
    pub yield_inflation_slope_loading: S,
    /// Long-horizon output-gap response slope $\delta_y(\tau) = \partial y(\tau)/\partial y_t$.
    pub yield_output_gap_slope_loading: S,
    /// Model-implied zero-coupon bond yield $y(\tau)$ (bps).
    pub policy_rule_bond_yield_bps: S,
}

/// Evaluates the Smith & Taylor (2009) term structure of monetary policy rules.
#[inline]
pub fn evaluate_smith_taylor_policy_rule_term_structure<S: Real>(
    spec: &SmithTaylorPolicyRuleYieldSpec<S>,
) -> SmithTaylorPolicyRuleYieldMetrics<S> {
    let tau = spec.maturity_years.max_val(S::from_f64(1e-4));
    // More aggressive Taylor rule (higher gamma_pi - 1) increases endogenous mean reversion kappa_pi
    let base_kappa = (S::one() - spec.baseline_inflation_persistence).max_val(S::from_f64(0.05));
    let policy_excess = spec.policy_inflation_response - S::one();
    let smooth_excess = (policy_excess
        + (policy_excess * policy_excess + S::from_f64(0.01)).sqrt())
        * S::from_f64(0.5);
    let kappa_pi = base_kappa + spec.macro_transmission_sensitivity * smooth_excess;

    let k_tau = (kappa_pi * tau).max_val(S::from_f64(1e-6));
    let b_pi = (S::one() - (-k_tau).exp()) / k_tau;

    let delta_pi = spec.policy_inflation_response * b_pi
        + spec.inflation_risk_price * spec.inflation_shock_vol * b_pi * tau * S::from_f64(0.5);
    let delta_y = spec.policy_output_response * b_pi;

    let r_neutral = S::from_f64(0.02);
    let yield_level =
        r_neutral + delta_pi * spec.current_inflation + delta_y * spec.current_output_gap;

    SmithTaylorPolicyRuleYieldMetrics {
        endogenous_inflation_decay_rate: kappa_pi,
        yield_inflation_slope_loading: delta_pi,
        yield_output_gap_slope_loading: delta_y,
        policy_rule_bond_yield_bps: yield_level * S::from_f64(10_000.0),
    }
}

/// Specification for the Gallmeyer, Hollifield & Zin (2005) Taylor-rule vs McCallum-rule
/// endogenous nominal term structure model (*Journal of Monetary Economics* 52(5), 921–950).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GallmeyerHollifieldZinRuleSpec<S: Real> {
    /// Real short rate state $r_t$.
    pub real_short_rate: S,
    /// Expected inflation state $\pi_t$.
    pub expected_inflation: S,
    /// Interest-rate smoothing / McCallum money-growth rule weight $\rho_i \in (0, 1)$.
    pub interest_rate_smoothing: S,
    /// Taylor inflation reaction coefficient $\tau_\pi > 1$.
    pub inflation_reaction_coeff: S,
    /// Habit-driven market price of real rate risk $\lambda_r$.
    pub real_rate_risk_price: S,
    /// Habit-driven market price of inflation risk $\lambda_\pi$.
    pub inflation_risk_price: S,
    /// Inflation innovation volatility $\sigma_\pi > 0$.
    pub inflation_volatility: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Gallmeyer, Hollifield & Zin (2005) policy-rule term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GallmeyerHollifieldZinRuleMetrics<S: Real> {
    /// Equilibrium nominal short rate $i_t$ under the smoothed policy rule.
    pub equilibrium_nominal_short_rate: S,
    /// Endogenous inflation persistence $\phi_\pi(\rho_i, \tau_\pi) \in (0, 1)$.
    pub endogenous_inflation_persistence: S,
    /// Nominal term premium at maturity $\tau$ (bps).
    pub nominal_term_premium_bps: S,
    /// Model-implied nominal zero-coupon yield $y^{\$}(\tau)$ (bps).
    pub nominal_zero_yield_bps: S,
}

/// Evaluates the Gallmeyer, Hollifield & Zin (2005) Taylor/McCallum rule nominal yield curve.
#[inline]
pub fn evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure<S: Real>(
    spec: &GallmeyerHollifieldZinRuleSpec<S>,
) -> GallmeyerHollifieldZinRuleMetrics<S> {
    let tau = spec.maturity_years.max_val(S::from_f64(1e-4));
    let rho_i = spec
        .interest_rate_smoothing
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let tau_pi = spec.inflation_reaction_coeff.max_val(S::from_f64(1.05));

    // In GHZ (2005), stronger inflation reaction tau_pi lowers endogenous inflation persistence,
    // while stronger interest-rate smoothing rho_i lengthens policy transmission
    let phi_pi = (S::from_f64(0.92)
        / (S::one() + S::from_f64(0.25) * (tau_pi - S::one()) * (S::one() - rho_i)))
        .min_val(S::from_f64(0.98));
    let kappa_pi = (S::one() - phi_pi).max_val(S::from_f64(0.02));
    let b_pi = (S::one() - (-kappa_pi * tau).exp()) / (kappa_pi * tau);

    let nom_short =
        spec.real_short_rate + ((S::one() - rho_i) * tau_pi + rho_i) * spec.expected_inflation;
    let term_prem = (spec.inflation_risk_price * spec.inflation_volatility * b_pi
        + spec.real_rate_risk_price * S::from_f64(0.008))
        * (S::one() + rho_i * S::from_f64(0.35));
    let nom_yield = spec.real_short_rate + b_pi * (nom_short - spec.real_short_rate) + term_prem;

    let bps = S::from_f64(10_000.0);
    GallmeyerHollifieldZinRuleMetrics {
        equilibrium_nominal_short_rate: nom_short,
        endogenous_inflation_persistence: phi_pi,
        nominal_term_premium_bps: term_prem * bps,
        nominal_zero_yield_bps: nom_yield * bps,
    }
}

/// Input specification for the Ireland (2015) macroeconomic no-arbitrage
/// term-structure model linking monetary policy, output gaps, and bond risk premia.
///
/// Reference: Ireland, P. N. (2015), "Monetary Policy, Bond Risk Premia, and
/// the Economy," *Review of Economics and Statistics* 97(2), 407-421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrelandMacroTermStructureSpec<S> {
    /// Current short-term monetary policy rate $r_t$ (decimal).
    pub current_policy_rate: S,
    /// Long-run steady-state nominal short rate $r_\infty$ (decimal).
    pub steady_state_short_rate: S,
    /// Output gap $x_t$ (decimal; positive in economic expansions).
    pub output_gap: S,
    /// Inflation gap $\pi_t$ (decimal; deviation from target).
    pub inflation_gap: S,
    /// Policy rate mean-reversion speed $\kappa_r > 0$.
    pub policy_mean_reversion: S,
    /// Short-rate innovation volatility $\sigma_r > 0$.
    pub short_rate_volatility: S,
    /// Countercyclical output-gap risk price sensitivity $\lambda_x > 0$.
    pub output_gap_risk_price_slope: S,
    /// Maturity $\tau$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ireland_macro_no_arbitrage_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrelandMacroTermStructureMetrics<S> {
    /// Expectations-hypothesis average short rate component $y_{\text{EH}}(\tau)$ (in bps).
    pub expectations_hypothesis_yield_bps: S,
    /// Countercyclical macroeconomic market price of risk $\Lambda_t$.
    pub countercyclical_macro_risk_price: S,
    /// Bond term premium component $\text{TP}(\tau)$ (in bps).
    pub macro_bond_term_premium_bps: S,
    /// Equilibrium nominal zero-coupon bond yield $y(\tau)$ (in bps).
    pub nominal_bond_yield_bps: S,
}

/// Evaluates the Ireland (2015) macroeconomic no-arbitrage yield curve and
/// countercyclical bond term premium.
#[inline]
pub fn evaluate_ireland_macro_no_arbitrage_term_structure<S: Real>(
    spec: &IrelandMacroTermStructureSpec<S>,
) -> IrelandMacroTermStructureMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let tau = spec.maturity_years.max_val(S::from_f64(1e-4));
    let kappa = spec.policy_mean_reversion.max_val(S::from_f64(1e-4));
    let sig_r = spec.short_rate_volatility.max_val(S::from_f64(1e-5));
    let lam_x = spec.output_gap_risk_price_slope.max_val(S::from_f64(1e-4));

    let b_r = (S::one() - (-kappa * tau).exp()) / (kappa * tau);
    let y_eh = spec.steady_state_short_rate
        + b_r * (spec.current_policy_rate - spec.steady_state_short_rate);

    let lam0 = S::from_f64(0.35);
    let lam_pi = S::from_f64(12.0);
    let macro_lambda = lam0 - lam_x * spec.output_gap + lam_pi * spec.inflation_gap;

    let dur_scale = S::one() - (-half * kappa * tau).exp();
    let jensen = half * sig_r * sig_r * b_r * b_r * tau;
    let term_prem = sig_r * b_r * dur_scale * macro_lambda * tau - jensen;
    let y_nom = y_eh + term_prem;

    IrelandMacroTermStructureMetrics {
        expectations_hypothesis_yield_bps: y_eh * bps,
        countercyclical_macro_risk_price: macro_lambda,
        macro_bond_term_premium_bps: term_prem * bps,
        nominal_bond_yield_bps: y_nom * bps,
    }
}

/// Input specification for the Bekaert, Engstrom & Grenadier (2010) moody-investor
/// stochastic risk aversion and inflation affine term structure model.
///
/// Reference: Bekaert, G., Engstrom, E., & Grenadier, S. R. (2010), "Stock and
/// Bond Returns with Moody Investors," *Journal of Empirical Finance* 17(5), 867-894.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromGrenadierTermSpec<S> {
    /// Expected real consumption growth $g_c$ (decimal).
    pub real_consumption_growth: S,
    /// Expected inflation rate $\pi_t$ (decimal).
    pub expected_inflation: S,
    /// Investor stochastic local risk aversion state $q_t > 0$.
    pub investor_risk_aversion_state: S,
    /// Consumption growth volatility $\sigma_c > 0$.
    pub consumption_volatility: S,
    /// Inflation shock volatility $\sigma_\pi > 0$.
    pub inflation_volatility: S,
    /// Real-nominal consumption-inflation correlation $\rho_{c,\pi} \in (-1, 1)$.
    pub consumption_inflation_corr: S,
    /// Risk-aversion mean-reversion speed $\kappa_q > 0$.
    pub risk_aversion_mean_reversion: S,
    /// Bond maturity $\tau > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromGrenadierTermMetrics<S> {
    /// Equilibrium real short rate $r_{\text{real},t}$ (in bps).
    pub real_short_rate_bps: S,
    /// Moody-investor real bond term premium (in bps).
    pub moody_investor_real_term_premium_bps: S,
    /// Inflation risk premium driven by $\rho_{c,\pi}$ and $q_t$ (in bps).
    pub inflation_risk_premium_bps: S,
    /// Equilibrium nominal yield $y_t(\tau)$ at maturity $\tau$ (in bps).
    pub nominal_bond_yield_bps: S,
}

/// Evaluates the Bekaert, Engstrom & Grenadier (2010) moody-investor real and
/// nominal bond yield curve and inflation risk premium.
#[inline]
pub fn evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure<S: Real>(
    spec: &BekaertEngstromGrenadierTermSpec<S>,
) -> BekaertEngstromGrenadierTermMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let rho_time = S::from_f64(0.015);

    let g_c = spec.real_consumption_growth;
    let pi_t = spec.expected_inflation;
    let q_t = spec.investor_risk_aversion_state.max_val(S::from_f64(0.2));
    let sig_c = spec.consumption_volatility.max_val(S::from_f64(1e-4));
    let sig_pi = spec.inflation_volatility.max_val(S::from_f64(1e-4));
    let rho_cpi = spec
        .consumption_inflation_corr
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let kappa_q = spec.risk_aversion_mean_reversion.max_val(S::from_f64(1e-3));
    let tau = spec.maturity_years.max_val(S::from_f64(1e-2));
    let q_sig_c = q_t * sig_c;
    let sig_c2 = sig_c * sig_c;

    let b_q = (S::one() - (-kappa_q * tau).exp()) / (kappa_q * tau);
    let one_m_bq = S::one() - b_q;
    let r_real = rho_time + g_c - half * q_t * q_t * sig_c2;

    // Countercyclical risk aversion amplifies real bond term premium as q_t rises
    let real_tp = half * one_m_bq * q_t * sig_c2 * S::from_f64(12.0);
    // Negative correlation between consumption and inflation (stagflation risk) makes nominal bonds risky
    let inf_rp = -rho_cpi * q_sig_c * sig_pi * (S::one() + half * one_m_bq) * S::from_f64(15.0);
    let nom_yield = r_real + pi_t + real_tp + inf_rp;

    BekaertEngstromGrenadierTermMetrics {
        real_short_rate_bps: r_real * bps,
        moody_investor_real_term_premium_bps: real_tp * bps,
        inflation_risk_premium_bps: inf_rp * bps,
        nominal_bond_yield_bps: nom_yield * bps,
    }
}

/// Input specification for the Jardet, Monfort & Pegoraro (2013) no-arbitrage
/// near-cointegrated VAR(p) term structure model (`evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure`).
///
/// Reference: Jardet, C., Monfort, A., & Pegoraro, F. (2013), "No-arbitrage near-cointegrated
/// VAR(p) term structure models, term premia and GDP growth," *Journal of Banking & Finance* 37(2), 389–402.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JardetMonfortPegoraroTermStructureSpec<S: Real> {
    /// Short-term interest rate level $r_t$ (annualized decimal, e.g., `0.038`).
    pub short_rate_level: S,
    /// Long-short yield spread $S_t = y_t^{(L)} - r_t$ (annualized decimal, e.g., `0.014`).
    pub long_short_spread: S,
    /// Near-cointegration averaging weight $\lambda \in (0, 1)$ between stationary cointegrated VAR and unit-root diffs (e.g., `0.68`).
    pub near_cointegration_weight: S,
    /// Stationary persistence root $\rho_{\text{stat}} \in (0, 1)$ under exact cointegration (e.g., `0.86`).
    pub stationary_persistence: S,
    /// Market price of macroeconomic growth & level risk $\theta_{\text{risk}}$ (e.g., `0.24`).
    pub macro_risk_price: S,
    /// Bond maturity $\tau > 0$ in years (e.g., `10.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JardetMonfortPegoraroTermStructureMetrics<S: Real> {
    /// Effective near-cointegrated persistence parameter $\rho_{\text{eff}} = \lambda \rho_{\text{stat}} + (1 - \lambda)\cdot 0.992$.
    pub effective_persistence: S,
    /// Near-cointegrated average expected short rate over $[t, t+\tau]$ (annualized decimal).
    pub expected_average_short_rate: S,
    /// Long-horizon bond term premium $TP_t^{(\tau)}$ (annualized decimal).
    pub near_cointegrated_term_premium: S,
    /// Fitted no-arbitrage bond yield $y_t^{(\tau)}$ (annualized decimal).
    pub fitted_bond_yield: S,
}

/// Evaluates the Jardet, Monfort & Pegoraro (2013) no-arbitrage near-cointegrated VAR term structure,
/// combining stationary cointegrated expectations and near-unit-root persistence to prevent artificial
/// flatness of long-horizon expected rates while capturing countercyclical term premia.
#[inline]
pub fn evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure<S: Real>(
    spec: &JardetMonfortPegoraroTermStructureSpec<S>,
) -> JardetMonfortPegoraroTermStructureMetrics<S> {
    let r_t = spec.short_rate_level;
    let s_t = spec.long_short_spread;
    let lam = spec
        .near_cointegration_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let rho_s = spec
        .stationary_persistence
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let theta = spec.macro_risk_price.max_val(S::from_f64(1e-4));
    let tau = spec.maturity_years.max_val(S::from_f64(0.10));

    let rho_ur = S::from_f64(0.992);
    let rho_eff = lam * rho_s + (S::one() - lam) * rho_ur;
    let kappa_eff = (S::one() - rho_eff).max_val(S::from_f64(1e-4));
    let loading = (S::one() - (-kappa_eff * tau).exp()) / (kappa_eff * tau);

    let long_run_anchor = r_t + s_t;
    let eh_short_rate = loading * r_t + (S::one() - loading) * long_run_anchor;
    let tp = theta
        * (S::one() - loading)
        * (S::from_f64(0.035) + S::from_f64(0.45) * s_t.abs())
        * (S::one() + S::from_f64(0.30) * (S::one() - lam));
    let yield_tau = eh_short_rate + tp;

    JardetMonfortPegoraroTermStructureMetrics {
        effective_persistence: rho_eff,
        expected_average_short_rate: eh_short_rate,
        near_cointegrated_term_premium: tp,
        fitted_bond_yield: yield_tau,
    }
}

/// Input specification for the Bansal & Zhou (2002) Markov regime-switching CIR
/// term structure model (`evaluate_bansal_zhou_regime_switching_term_structure`).
///
/// Reference: Bansal, R., & Zhou, H. (2002), "Term structure of interest rates with regime shifts,"
/// *Journal of Finance* 57(5), 1997–2043.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalZhouRegimeTermStructureSpec<S: Real> {
    /// Short rate factor in the normal expansion regime $x_{1,t} > 0$ (annualized decimal, e.g., `0.036`).
    pub normal_regime_short_rate: S,
    /// Short rate factor in the high-volatility stress regime $x_{2,t} > 0$ (annualized decimal, e.g., `0.058`).
    pub stress_regime_short_rate: S,
    /// Filtered probability of being in the stress regime $\pi_t \in (0, 1)$ (e.g., `0.28`).
    pub stress_regime_probability: S,
    /// Regime-transition risk premium parameter $\lambda_{\text{regime}} > 0$ (e.g., `0.35`).
    pub regime_shift_risk_price: S,
    /// Mean-reversion speed $\kappa_r > 0$ of short-rate factors (e.g., `0.42`).
    pub factor_mean_reversion: S,
    /// Bond maturity $\tau > 0$ in years (e.g., `7.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_bansal_zhou_regime_switching_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalZhouRegimeTermStructureMetrics<S: Real> {
    /// Regime-weighted instantaneous short rate $r_t = (1 - \pi_t)x_{1,t} + \pi_t x_{2,t}$.
    pub composite_short_rate: S,
    /// Risk-neutral stress-regime probability $\pi_t^{\mathbb{Q}} > \pi_t$ distorted by regime-shift risk price.
    pub risk_neutral_stress_probability: S,
    /// Regime-switching yield term premium (in basis points).
    pub regime_shift_term_premium_bps: S,
    /// Equilibrium regime-switching zero-coupon bond yield $y_t(\tau)$ (annualized decimal).
    pub regime_switching_bond_yield: S,
}

/// Evaluates the Bansal & Zhou (2002) regime-switching term structure model, capturing
/// violations of the expectations hypothesis via state-dependent regime-shift risk prices
/// that distort physical transition probabilities under $\mathbb{Q}$.
#[inline]
pub fn evaluate_bansal_zhou_regime_switching_term_structure<S: Real>(
    spec: &BansalZhouRegimeTermStructureSpec<S>,
) -> BansalZhouRegimeTermStructureMetrics<S> {
    let x1 = spec.normal_regime_short_rate.max_val(S::from_f64(1e-4));
    let x2 = spec.stress_regime_short_rate.max_val(S::from_f64(1e-4));
    let pi_p = spec
        .stress_regime_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lam_reg = spec.regime_shift_risk_price.max_val(S::from_f64(1e-4));
    let kap = spec.factor_mean_reversion.max_val(S::from_f64(0.02));
    let tau = spec.maturity_years.max_val(S::from_f64(0.10));

    let r_t = (S::one() - pi_p) * x1 + pi_p * x2;
    let pi_q = (pi_p * (S::one() + lam_reg)) / (S::one() + pi_p * lam_reg);
    let b_tau = (S::one() - (-kap * tau).exp()) / (kap * tau);

    let r_q = (S::one() - pi_q) * x1 + pi_q * x2;
    let pi_bar_q =
        (S::from_f64(0.5) * (S::one() + lam_reg)) / (S::one() + S::from_f64(0.5) * lam_reg);
    let r_bar_p = S::from_f64(0.5) * (x1 + x2);
    let regime_gap = ((x2 - x1) * (x2 - x1) + S::from_f64(1e-8)).sqrt();
    let long_run_q =
        (S::one() - pi_bar_q) * x1 + pi_bar_q * x2 + S::from_f64(0.25) * lam_reg * regime_gap;
    let y_tau = b_tau * r_q + (S::one() - b_tau) * long_run_q;
    let y_p = b_tau * r_t + (S::one() - b_tau) * r_bar_p;
    let tp_bps = S::from_f64(10_000.0) * (y_tau - y_p);

    BansalZhouRegimeTermStructureMetrics {
        composite_short_rate: r_t,
        risk_neutral_stress_probability: pi_q,
        regime_shift_term_premium_bps: tp_bps,
        regime_switching_bond_yield: y_tau,
    }
}

/// Input specification for the Buraschi & Jiltsov (2005) monetary habit formation
/// and time-varying nominal inflation risk premium model (`evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium`).
///
/// Reference: Buraschi, A., & Jiltsov, A. (2005), "Inflation risk premia and the expectations
/// hypothesis," *Journal of Finance* 60(1), 427–499.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJiltsovMonetaryHabitSpec<S: Real> {
    /// Real short rate $r_{\text{real}} > 0$ (annualized decimal, e.g., `0.022`).
    pub real_short_rate: S,
    /// Expected monetary inflation rate $\pi_t > 0$ (annualized decimal, e.g., `0.028`).
    pub expected_inflation_rate: S,
    /// Consumption surplus ratio relative to external habit $s_t = (C_t - X_t)/C_t \in (0.02, 0.40)$ (e.g., `0.085`).
    pub habit_surplus_consumption_ratio: S,
    /// Monetary velocity / fiscal money-growth volatility $\sigma_m > 0$ (annualized decimal, e.g., `0.034`).
    pub monetary_growth_volatility: S,
    /// Nominal bond maturity $\tau > 0$ in years (e.g., `10.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJiltsovMonetaryHabitMetrics<S: Real> {
    /// Countercyclical local risk-aversion multiplier $\gamma / s_t$.
    pub local_habit_risk_aversion: S,
    /// Time-varying nominal inflation risk premium $\text{IRP}_t(\tau)$ in basis points.
    pub inflation_risk_premium_bps: S,
    /// Expectations-hypothesis slope departure bias in basis points.
    pub expectations_hypothesis_departure_bps: S,
    /// Equilibrium nominal zero-coupon bond yield $y_{\text{nom}}(\tau)$ (annualized decimal).
    pub nominal_habit_bond_yield: S,
}

/// Evaluates the Buraschi & Jiltsov (2005) monetary external-habit term structure model,
/// showing how taxes and monetary velocity shocks interact with countercyclical habit surplus
/// consumption $s_t$ to generate a time-varying inflation risk premium and violations of the
/// expectations hypothesis.
#[inline]
pub fn evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium<S: Real>(
    spec: &BuraschiJiltsovMonetaryHabitSpec<S>,
) -> BuraschiJiltsovMonetaryHabitMetrics<S> {
    let r_real = spec.real_short_rate.max_val(S::from_f64(1e-4));
    let pi_e = spec.expected_inflation_rate.max_val(S::from_f64(1e-4));
    let s_hab = spec
        .habit_surplus_consumption_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.50));
    let sig_m = spec.monetary_growth_volatility.max_val(S::from_f64(1e-3));
    let tau = spec.maturity_years.max_val(S::from_f64(0.25));

    let gamma_base = S::from_f64(2.0);
    let loc_ra = gamma_base / s_hab;
    let horizon_mult = (S::one() - (-S::from_f64(0.22) * tau).exp()) / (S::from_f64(0.22) * tau);
    let irp_dec = loc_ra
        * sig_m
        * sig_m
        * (S::one() + S::from_f64(4.0) * pi_e)
        * (S::one() - S::from_f64(0.35) * horizon_mult);
    let irp_bps = S::from_f64(10_000.0) * irp_dec;
    let eh_dep_bps = irp_bps * (S::one() - horizon_mult);
    let y_nom = r_real + pi_e + irp_dec;

    BuraschiJiltsovMonetaryHabitMetrics {
        local_habit_risk_aversion: loc_ra,
        inflation_risk_premium_bps: irp_bps,
        expectations_hypothesis_departure_bps: eh_dep_bps,
        nominal_habit_bond_yield: y_nom,
    }
}

/// Input specification for the Monfort & Pegoraro (2007) regime-switching Gaussian
/// VARMA(p,q) term structure model (`evaluate_monfort_pegoraro_switching_varma_term_structure`).
///
/// Reference: Monfort, A., & Pegoraro, F. (2007), "Switching VARMA term structure models,"
/// *Journal of Financial Econometrics* 5(1), 105–153.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonfortPegoraroSwitchingVarmaSpec<S: Real> {
    /// Current short rate factor $r_t > 0$ (annualized decimal, e.g., `0.038`).
    pub current_short_rate: S,
    /// Lagged moving-average short-rate innovation $\varepsilon_{t-1}$ (annualized decimal, e.g., `0.0085`).
    pub lagged_ma_innovation: S,
    /// Moving-average persistence coefficient $\theta_{\text{MA}} \in (0.05, 0.85)$ (e.g., `0.42`).
    pub moving_average_theta: S,
    /// Regime-dependent Esscher market price of risk $\lambda_{\text{Esscher}} > 0$ (e.g., `0.36`).
    pub esscher_regime_risk_price: S,
    /// Bond maturity $\tau > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_monfort_pegoraro_switching_varma_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonfortPegoraroSwitchingVarmaMetrics<S: Real> {
    /// Multi-lag VARMA state loading $B_{\text{MA}}(\tau)$ capturing non-Markovian history dependence.
    pub varma_lag_loading: S,
    /// Esscher exponential-tilting regime risk premium in basis points.
    pub esscher_regime_term_premium_bps: S,
    /// Expectations-hypothesis multi-lag yield forecast (annualized decimal).
    pub expectations_varma_yield: S,
    /// Equilibrium Monfort–Pegoraro switching VARMA zero-coupon bond yield (annualized decimal).
    pub switching_varma_bond_yield: S,
}

/// Evaluates the Monfort & Pegoraro (2007) switching VARMA term structure model, where bond
/// yields depend on both current and lagged factor innovations through the recursive Laplace
/// transform of a regime-switching Gaussian VARMA process priced via an Esscher transform.
#[inline]
pub fn evaluate_monfort_pegoraro_switching_varma_term_structure<S: Real>(
    spec: &MonfortPegoraroSwitchingVarmaSpec<S>,
) -> MonfortPegoraroSwitchingVarmaMetrics<S> {
    let r_t = spec.current_short_rate.max_val(S::from_f64(1e-4));
    let eps_lag = spec.lagged_ma_innovation;
    let th_ma = spec
        .moving_average_theta
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lam_e = spec.esscher_regime_risk_price.max_val(S::from_f64(1e-4));
    let tau = spec.maturity_years.max_val(S::from_f64(0.25));

    let phi_ar = S::from_f64(0.82);
    let b_ar = (S::one() - (-S::from_f64(0.35) * tau).exp()) / (S::from_f64(0.35) * tau);
    let b_ma = th_ma * b_ar / (S::one() + S::from_f64(0.25) * (S::one() - phi_ar) * tau);
    let r_bar = S::from_f64(0.042);

    let y_eh = b_ar * r_t + (S::one() - b_ar) * r_bar + b_ma * eps_lag;
    let tp_dec = S::from_f64(0.012)
        * lam_e
        * (S::one() + S::from_f64(0.5) * th_ma)
        * (S::one() - S::from_f64(0.5) * b_ar);
    let tp_bps = S::from_f64(10_000.0) * tp_dec;
    let y_tot = y_eh + tp_dec;

    MonfortPegoraroSwitchingVarmaMetrics {
        varma_lag_loading: b_ma,
        esscher_regime_term_premium_bps: tp_bps,
        expectations_varma_yield: y_eh,
        switching_varma_bond_yield: y_tot,
    }
}

/// Input specification for the Ang, Piazzesi & Wei (2006) no-arbitrage dynamic
/// macro-yield-curve GDP growth forecasting model (`evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast`).
///
/// Reference: Ang, A., Piazzesi, M., & Wei, M. (2006), "What does the yield curve tell
/// us about GDP growth?" *Journal of Econometrics* 131(1–2), 359–403.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiWeiGdpYieldSpec<S: Real> {
    /// Annualized short rate level factor $r_{1,t} > 0$ (decimal, e.g., `0.042`).
    pub short_rate_level: S,
    /// Yield curve term spread $y_{20,t} - y_{1,t}$ (5y minus 1q in decimal, e.g., `0.0115`).
    pub yield_curve_term_spread: S,
    /// Current lagged real GDP growth rate $g_t$ (annualized decimal, e.g., `0.024`).
    pub lagged_gdp_growth: S,
    /// Market price of level/slope risk parameter $\lambda_{\text{macro}} > 0$ (e.g., `0.32`).
    pub macro_risk_price_lambda: S,
    /// Forecast horizon $k > 0$ in quarters (e.g., `4.0`).
    pub forecast_horizon_quarters: S,
}

/// Output metrics for [`evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiWeiGdpYieldMetrics<S: Real> {
    /// Risk-adjusted expectations-hypothesis slope component of the term spread.
    pub expectations_slope_component: S,
    /// Time-varying term premium wedge subtracted to isolate pure macro growth expectations.
    pub affine_term_premium_wedge: S,
    /// Short-rate level tightening drag on future GDP growth.
    pub short_rate_monetary_drag: S,
    /// No-arbitrage 4-quarter-ahead real GDP growth forecast (annualized decimal).
    pub forecasted_real_gdp_growth: S,
}

/// Evaluates the Ang, Piazzesi & Wei (2006) arbitrage-free macro-finance term structure
/// forecast of real GDP growth, showing that imposing cross-equation no-arbitrage restrictions
/// and including both the short rate (level) and term spread (slope) outperforms unconstrained
/// OLS regressions.
#[inline]
pub fn evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast<S: Real>(
    spec: &AngPiazzesiWeiGdpYieldSpec<S>,
) -> AngPiazzesiWeiGdpYieldMetrics<S> {
    let r_short = spec.short_rate_level.max_val(S::from_f64(1e-4));
    let spread = spec.yield_curve_term_spread;
    let g_lag = spec.lagged_gdp_growth;
    let lam = spec.macro_risk_price_lambda.max_val(S::from_f64(1e-4));
    let h_q = spec.forecast_horizon_quarters.max_val(S::from_f64(1.0));

    let decay = (-S::from_f64(0.18) * h_q).exp();
    let tp_wedge =
        S::from_f64(0.012) * lam * (S::one() - decay) * (S::one() + S::from_f64(4.0) * r_short);
    let eh_slope = spread - tp_wedge;
    let r_neutral = S::from_f64(0.035);
    let mon_drag = S::from_f64(0.38) * (r_short - r_neutral) * decay;

    let g_bar = S::from_f64(0.025);
    let g_hat = g_bar + S::from_f64(0.32) * (g_lag - g_bar) * decay + S::from_f64(0.65) * eh_slope
        - mon_drag;

    AngPiazzesiWeiGdpYieldMetrics {
        expectations_slope_component: eh_slope,
        affine_term_premium_wedge: tp_wedge,
        short_rate_monetary_drag: mon_drag,
        forecasted_real_gdp_growth: g_hat,
    }
}

/// Configuration for the Bernanke, Reinhart & Sack (2004, *Brookings Papers on Economic Activity*,
/// 2004(2), 1–100) unconventional monetary policy alternatives (forward guidance signaling and
/// quantitative portfolio balance / Treasury supply duration extraction) yield curve model
/// (`evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeReinhartSackPolicyYieldSpec<S> {
    /// Expected lower-bound policy hold horizon $T_{\text{ZLB}}$ (years, e.g., 2.2).
    pub zlb_forward_guidance_horizon_years: S,
    /// Unconstrained shadow / natural short rate $r_{\text{nat}}$ (e.g., 0.032).
    pub unconstrained_natural_rate: S,
    /// Central bank large-scale asset purchase share of duration supply $q_{\text{LSAP}} \in (0, 1)$ (e.g., 0.24).
    pub lsap_duration_extraction_share: S,
    /// Bond yield volatility $\sigma_y$ (e.g., 0.011).
    pub bond_yield_volatility: S,
    /// Target Treasury bond maturity $\tau$ (years, e.g., 10.0).
    pub target_bond_maturity_years: S,
}

/// Output metrics for [`evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeReinhartSackPolicyYieldMetrics<S> {
    /// Expectations-channel forward guidance yield compression (bps).
    pub forward_guidance_signaling_compression_bps: S,
    /// Portfolio-balance duration-extraction term premium compression (bps).
    pub portfolio_balance_lsap_compression_bps: S,
    /// Total unconventional policy yield reduction (bps).
    pub total_policy_yield_compression_bps: S,
    /// Equilibrium 10-year Treasury yield under ZLB guidance and LSAPs.
    pub equilibrium_policy_adjusted_yield: S,
}

/// Evaluates the Bernanke, Reinhart & Sack (2004) empirical and structural decomposition of
/// monetary policy alternatives at the effective lower bound into a policy-expectations signaling
/// channel (extending $T_{\text{ZLB}}$) and a portfolio-balance supply channel (extracting duration $q_{\text{LSAP}}$).
#[inline]
pub fn evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield<S: Real>(
    spec: &BernankeReinhartSackPolicyYieldSpec<S>,
) -> BernankeReinhartSackPolicyYieldMetrics<S> {
    let t_zlb = spec
        .zlb_forward_guidance_horizon_years
        .max_val(S::from_f64(0.10));
    let r_nat = spec.unconstrained_natural_rate.max_val(S::from_f64(0.002));
    let q_lsap = spec
        .lsap_duration_extraction_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let sig_y = spec.bond_yield_volatility.max_val(S::from_f64(1e-4));
    let tau = spec.target_bond_maturity_years.max_val(S::from_f64(1.0));

    let hold_weight = S::one() - (-t_zlb / tau).exp();
    let fg_comp_bps = S::from_f64(10_000.0) * r_nat * hold_weight * S::from_f64(0.65);

    let dur_risk = tau * sig_y;
    let lsap_comp_bps = S::from_f64(10_000.0) * S::from_f64(0.28) * q_lsap * dur_risk;
    let total_comp_bps = fg_comp_bps + lsap_comp_bps;

    let base_tp = S::from_f64(0.38) * dur_risk;
    let eq_yield = r_nat + base_tp - total_comp_bps / S::from_f64(10_000.0);

    BernankeReinhartSackPolicyYieldMetrics {
        forward_guidance_signaling_compression_bps: fg_comp_bps,
        portfolio_balance_lsap_compression_bps: lsap_comp_bps,
        total_policy_yield_compression_bps: total_comp_bps,
        equilibrium_policy_adjusted_yield: eq_yield,
    }
}

/// Configuration for the Kuttner (2001, *Journal of Monetary Economics*, 47(3), 523–544)
/// Fed funds futures monetary policy surprise decomposition and Treasury yield response model
/// (`evaluate_kuttner_monetary_policy_surprises_bill_bond_yield`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuttnerMonetarySurpriseYieldSpec<S> {
    /// Raw FOMC target rate change $\Delta r_{\text{target}}$ (bps, e.g., 25.0).
    pub raw_target_rate_change_bps: S,
    /// Spot-month Fed funds futures price change $\Delta f_t^0$ (bps, e.g., 8.5).
    pub spot_month_futures_change_bps: S,
    /// Fraction of days elapsed in the FOMC announcement month $d / m \in (0, 0.9)$ (e.g., 0.50).
    pub month_elapsed_day_fraction: S,
    /// Policy shock persistence across the yield curve $\rho_{\text{pers}} \in (0, 1)$ (e.g., 0.82).
    pub policy_persistence_factor: S,
    /// Target Treasury bond maturity $T$ (years, e.g., 5.0).
    pub bond_maturity_years: S,
}

/// Output metrics for [`evaluate_kuttner_monetary_policy_surprises_bill_bond_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuttnerMonetarySurpriseYieldMetrics<S> {
    /// Scaled Kuttner unanticipated policy target surprise $\Delta r_t^u = \frac{m}{m - d}\Delta f_t^0$ (bps).
    pub unanticipated_kuttner_surprise_bps: S,
    /// Anticipated policy rate change $\Delta r_t^e = \Delta r_{\text{target}} - \Delta r_t^u$ (bps).
    pub anticipated_policy_change_bps: S,
    /// Three-month Treasury bill yield reaction (bps).
    pub bill_yield_reaction_bps: S,
    /// Intermediate/long-term Treasury bond yield reaction (bps).
    pub bond_yield_reaction_bps: S,
}

/// Evaluates the Kuttner (2001) decomposition of FOMC target rate changes into anticipated
/// ($\Delta r_t^e$) and unanticipated ($\Delta r_t^u = \frac{m}{m-d}\Delta f_t^0$) components using
/// spot-month federal funds futures, demonstrating that bond yields respond strongly to
/// unanticipated policy surprises while showing near-zero response to anticipated changes.
#[inline]
pub fn evaluate_kuttner_monetary_policy_surprises_bill_bond_yield<S: Real>(
    spec: &KuttnerMonetarySurpriseYieldSpec<S>,
) -> KuttnerMonetarySurpriseYieldMetrics<S> {
    let dr_tot = spec.raw_target_rate_change_bps;
    let df0 = spec.spot_month_futures_change_bps;
    let d_frac = spec
        .month_elapsed_day_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));
    let rho_p = spec
        .policy_persistence_factor
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let mat = spec.bond_maturity_years.max_val(S::from_f64(0.50));

    let scale_m = S::one() / (S::one() - d_frac);
    let surprise_u = scale_m * df0;
    let expected_e = dr_tot - surprise_u;

    let bill_resp = S::from_f64(0.79) * surprise_u + S::from_f64(0.04) * expected_e;
    let atten = (mat * rho_p.ln()).exp();
    let bond_resp = (S::from_f64(0.32) + S::from_f64(0.48) * atten) * surprise_u
        + S::from_f64(0.02) * expected_e;

    KuttnerMonetarySurpriseYieldMetrics {
        unanticipated_kuttner_surprise_bps: surprise_u,
        anticipated_policy_change_bps: expected_e,
        bill_yield_reaction_bps: bill_resp,
        bond_yield_reaction_bps: bond_resp,
    }
}

/// Input specification for [`evaluate_fleming_remolona_macro_announcement_yield_curve_response`].
///
/// Reference: Fleming, M. J., & Remolona, E. M. (1999), "Price Formation and Liquidity
/// in the U.S. Treasury Market: The Response to Public Information",
/// *Journal of Finance*, 54(5), 1901–1915.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlemingRemolonaMacroAnnouncementSpec<S: Real> {
    /// Standardized scheduled macroeconomic announcement surprise $Z_{\text{macro}}$ (e.g. nonfarm payrolls SDs).
    pub macro_surprise_z: S,
    /// Stage-1 public-information instantaneous price-adjustment sensitivity $\beta_{\text{pub}}$ (bps per SD).
    pub stage1_public_info_sensitivity_bps: S,
    /// Stage-2 post-announcement order-flow learning sensitivity $\beta_{\text{flow}}$ (bps per SD).
    pub stage2_order_flow_learning_bps: S,
    /// Treasury maturity $T$ (years).
    pub maturity_years: S,
    /// Pre-announcement dealer inventory uncertainty / liquidity withdrawal factor $\theta_{\text{liq}} \in (0, 1)$.
    pub dealer_liquidity_withdrawal_intensity: S,
}

/// Output metrics for [`evaluate_fleming_remolona_macro_announcement_yield_curve_response`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlemingRemolonaMacroAnnouncementMetrics<S: Real> {
    /// Stage-1 instantaneous inventory-free yield jump $\Delta y_{\text{Stage-1}}$ (bps).
    pub stage1_instantaneous_yield_jump_bps: S,
    /// Stage-2 order-flow price-discovery yield adjustment $\Delta y_{\text{Stage-2}}$ (bps).
    pub stage2_order_flow_yield_adjustment_bps: S,
    /// Total hump-shaped announcement yield curve shift $\Delta y_{\text{total}}(T)$ (bps).
    pub total_announcement_yield_shift_bps: S,
    /// Stage-1 announcement bid-ask spread widening multiplier $M_{\text{spread}} > 1$.
    pub stage1_bid_ask_widening_multiplier: S,
}

/// Evaluates the Fleming–Remolona (1999) two-stage U.S. Treasury yield curve and liquidity response
/// to scheduled macroeconomic announcements.
#[inline]
pub fn evaluate_fleming_remolona_macro_announcement_yield_curve_response<S: Real>(
    spec: &FlemingRemolonaMacroAnnouncementSpec<S>,
) -> FlemingRemolonaMacroAnnouncementMetrics<S> {
    let z = spec.macro_surprise_z;
    let b1 = spec
        .stage1_public_info_sensitivity_bps
        .max_val(S::from_f64(0.1));
    let b2 = spec
        .stage2_order_flow_learning_bps
        .max_val(S::from_f64(0.1));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));
    let th = spec
        .dealer_liquidity_withdrawal_intensity
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    // Hump-shaped maturity loading peaking around intermediate maturities (2Y-5Y)
    let tau_decay = (S::from_f64(-0.45) * t).exp();
    let hump_loading = S::from_f64(0.45) * tau_decay
        + S::from_f64(1.35) * t * tau_decay
        + S::from_f64(0.25) * (S::from_f64(-0.10) * t).exp();

    let stage1_jump = z * b1 * hump_loading;
    let abs_z_smooth = (z * z + S::from_f64(0.04)).sqrt();
    let stage2_flow = z * b2 * hump_loading * (S::one() + S::from_f64(0.35) * th * abs_z_smooth);
    let total_shift = stage1_jump + stage2_flow;
    let spread_mult = S::one() + th * (S::from_f64(1.20) + S::from_f64(0.85) * abs_z_smooth);

    FlemingRemolonaMacroAnnouncementMetrics {
        stage1_instantaneous_yield_jump_bps: stage1_jump,
        stage2_order_flow_yield_adjustment_bps: stage2_flow,
        total_announcement_yield_shift_bps: total_shift,
        stage1_bid_ask_widening_multiplier: spread_mult,
    }
}

/// Input specification for [`evaluate_balduzzi_bertola_foresi_target_change_term_structure`].
///
/// Reference: Balduzzi, P., Bertola, G., & Foresi, S. (1997), "A Model of Target Changes
/// and the Term Structure of Interest Rates", *Journal of Monetary Economics*, 39(2), 223–249.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziBertolaForesiTargetTermStructureSpec<S: Real> {
    /// Current central bank overnight target rate $r_t^*$ (bps).
    pub current_target_rate_bps: S,
    /// Perceived target-change arrival hazard $\nu_{\text{target}} > 0$ (per year).
    pub target_change_arrival_hazard: S,
    /// Expected next discrete target step size $\Delta r^* > 0$ (bps).
    pub expected_target_step_bps: S,
    /// Persistence of market expectations errors on future policy moves $\rho_{\text{err}} \in (0, 1)$.
    pub expectations_error_persistence: S,
    /// Short-term yield maturity $\tau$ (years).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_balduzzi_bertola_foresi_target_change_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziBertolaForesiTargetTermStructureMetrics<S: Real> {
    /// Equilibrium yield $y_t(\tau)$ incorporating discrete target jump expectations (bps).
    pub equilibrium_maturity_yield_bps: S,
    /// Yield-minus-target spread $y_t(\tau) - r_t^*$ (bps).
    pub yield_minus_target_spread_bps: S,
    /// Biased expectations-hypothesis regression slope $\beta_{\text{EH}}(\tau) < 1$.
    pub expectations_hypothesis_slope_beta: S,
    /// Target-step anticipation variance contribution to yield volatility.
    pub target_anticipation_yield_vol_bps: S,
}

/// Evaluates the Balduzzi–Bertola–Foresi (1997) infrequent discrete target-change term structure
/// model explaining biased short-end expectations hypothesis regressions.
#[inline]
pub fn evaluate_balduzzi_bertola_foresi_target_change_term_structure<S: Real>(
    spec: &BalduzziBertolaForesiTargetTermStructureSpec<S>,
) -> BalduzziBertolaForesiTargetTermStructureMetrics<S> {
    let r_star = spec.current_target_rate_bps;
    let nu = spec.target_change_arrival_hazard.max_val(S::from_f64(0.10));
    let step = spec.expected_target_step_bps;
    let rho_e = spec
        .expectations_error_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let tau = spec.maturity_years.max_val(S::from_f64(0.08));

    let eff_lambda = nu * (S::one() - S::from_f64(0.45) * rho_e);
    let weight_jump = S::one() - (S::one() - (-eff_lambda * tau).exp()) / (eff_lambda * tau);
    let spread_bps = step * weight_jump * (S::one() + S::from_f64(0.30) * rho_e);
    let y_tau = r_star + spread_bps;

    // Persistent expectations errors on discrete target timing bias the EH slope downward from 1.0
    let eh_beta = S::one()
        - rho_e / (S::one() + nu * tau) * (S::from_f64(0.65) + S::from_f64(0.25) * weight_jump);
    let yield_vol = (step * step + S::from_f64(25.0)).sqrt()
        * weight_jump
        * (nu * tau / (S::one() + nu * tau)).sqrt();

    BalduzziBertolaForesiTargetTermStructureMetrics {
        equilibrium_maturity_yield_bps: y_tau,
        yield_minus_target_spread_bps: spread_bps,
        expectations_hypothesis_slope_beta: eh_beta,
        target_anticipation_yield_vol_bps: yield_vol,
    }
}

/// Input specification for the Poole, Rasche & Thornton (2002) market anticipation of monetary
/// policy actions and futures signal-noise yield response model
/// (`evaluate_poole_rasche_thornton_market_anticipation_monetary_policy`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleRascheThorntonPolicyAnticipationSpec<S: Real> {
    /// Unanticipated policy target surprise in bps ($\Delta r_t^u$).
    pub unanticipated_target_shock_bps: S,
    /// Anticipated policy target change in bps ($\Delta r_t^a$).
    pub anticipated_target_change_bps: S,
    /// Variance of true policy shock ($\sigma_u^2$, in $\text{bps}^2$).
    pub policy_shock_variance_bps2: S,
    /// Variance of market ambient noise in futures rate ($\sigma_\eta^2$, in $\text{bps}^2$).
    pub futures_noise_variance_bps2: S,
    /// Bond maturity in years ($\tau > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_poole_rasche_thornton_market_anticipation_monetary_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleRascheThorntonPolicyAnticipationMetrics<S: Real> {
    /// Structural maturity-decayed response coefficient to unanticipated policy shock ($\beta_u(\tau)$).
    pub structural_surprise_response_slope: S,
    /// Errors-in-variables OLS attenuation factor ($\sigma_u^2 / (\sigma_u^2 + \sigma_\eta^2) \in (0, 1)$).
    pub ols_noise_attenuation_factor: S,
    /// Attenuated OLS regression slope observed in noisy futures data ($\beta_{\text{OLS}}(\tau)$).
    pub attenuated_ols_slope: S,
    /// Predicted Treasury yield change in bps ($\Delta y_\tau$).
    pub predicted_yield_change_bps: S,
}

/// Evaluates the Poole, Rasche & Thornton (2002) monetary policy market anticipation and
/// errors-in-variables futures noise attenuation model (*FRBSL Review* 84(4), 65-94).
#[inline]
pub fn evaluate_poole_rasche_thornton_market_anticipation_monetary_policy<S: Real>(
    spec: &PooleRascheThorntonPolicyAnticipationSpec<S>,
) -> PooleRascheThorntonPolicyAnticipationMetrics<S> {
    let du = spec.unanticipated_target_shock_bps;
    let da = spec.anticipated_target_change_bps;
    let var_u = spec.policy_shock_variance_bps2.max_val(S::from_f64(1e-4));
    let var_eta = spec.futures_noise_variance_bps2.max_val(S::from_f64(1e-4));
    let tau = spec.maturity_years.max_val(S::from_f64(0.05));

    let decay = (-S::from_f64(0.28) * tau).exp();
    let structural_surprise_response_slope = S::from_f64(0.76) * decay + S::from_f64(0.12);
    let ols_noise_attenuation_factor = var_u / (var_u + var_eta);
    let attenuated_ols_slope = structural_surprise_response_slope * ols_noise_attenuation_factor;
    let anticipated_residual_slope = S::from_f64(0.06) * (-S::from_f64(0.45) * tau).exp();
    let predicted_yield_change_bps = attenuated_ols_slope * du + anticipated_residual_slope * da;

    PooleRascheThorntonPolicyAnticipationMetrics {
        structural_surprise_response_slope,
        ols_noise_attenuation_factor,
        attenuated_ols_slope,
        predicted_yield_change_bps,
    }
}

/// Input specification for the Backus & Zin (1994) reverse-engineered ARMA pricing kernel yield
/// curve and forward-volatility hump model (`evaluate_backus_zin_reverse_engineering_arma_yield_curve`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusZinArmaYieldCurveSpec<S: Real> {
    /// Unconditional mean log pricing kernel drift ($\mu > 0$).
    pub unconditional_kernel_drift: S,
    /// Autoregressive persistence parameter of pricing kernel innovations ($\phi \in (0.05, 0.98)$).
    pub kernel_ar_persistence_phi: S,
    /// Moving-average innovation loading ($\theta_1$).
    pub kernel_ma_loading_theta: S,
    /// Pricing kernel innovation standard deviation ($\sigma_\varepsilon > 0$).
    pub kernel_innovation_volatility: S,
    /// Bond maturity horizon in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_backus_zin_reverse_engineering_arma_yield_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusZinArmaYieldCurveMetrics<S: Real> {
    /// Cumulative moving-average pricing kernel loading $B(T)$ at maturity $T$.
    pub cumulative_ma_kernel_loading: S,
    /// Instantaneous / $T$-horizon forward rate $f(T)$.
    pub arma_forward_rate: S,
    /// Continuous-time / $T$-horizon zero-coupon bond yield $y(T)$.
    pub arma_zero_coupon_yield: S,
    /// Yield innovation volatility $\sigma_y(T)$ at maturity $T$.
    pub maturity_yield_volatility: S,
}

/// Evaluates the Backus & Zin (1994) reverse-engineered Wold/ARMA(1,1) pricing kernel yield curve
/// and forward volatility hump model (*Journal of Monetary Economics* 34(2), 205-226).
#[inline]
pub fn evaluate_backus_zin_reverse_engineering_arma_yield_curve<S: Real>(
    spec: &BackusZinArmaYieldCurveSpec<S>,
) -> BackusZinArmaYieldCurveMetrics<S> {
    let mu = spec.unconditional_kernel_drift.max_val(S::from_f64(0.005));
    let phi = spec
        .kernel_ar_persistence_phi
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let theta = spec.kernel_ma_loading_theta;
    let sig = spec
        .kernel_innovation_volatility
        .max_val(S::from_f64(0.005));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.25));
    let sig2 = sig * sig;

    let b1 = phi + theta;
    let phi_decay = (-(S::one() - phi) * t_mat).exp();
    // Cumulative Wold loading B(T) = 1 + b1 * (1 - exp(-(1-phi)*T)) / (1 - phi)
    let geom_sum = (S::one() - phi_decay) / (S::one() - phi);
    let cumulative_ma_kernel_loading = S::one() + b1 * geom_sum;
    let arma_forward_rate =
        mu - S::from_f64(0.5) * cumulative_ma_kernel_loading * cumulative_ma_kernel_loading * sig2;

    let avg_b = S::one() + b1 * (S::one() - geom_sum / t_mat) / (S::one() - phi);
    let arma_zero_coupon_yield = mu - S::from_f64(0.5) * avg_b * avg_b * sig2;
    let maturity_yield_volatility =
        sig * (S::one() + b1.abs()) * (S::one() - phi_decay) / ((S::one() - phi) * t_mat);

    BackusZinArmaYieldCurveMetrics {
        cumulative_ma_kernel_loading,
        arma_forward_rate,
        arma_zero_coupon_yield,
        maturity_yield_volatility,
    }
}

/// Ang-Piazzesi affine macro yield specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiMacroAffineYieldSpec<S: Real = f64> {
    pub short_rate: S,
    pub inflation: S,
    pub output_gap: S,
    pub risk_aversion: S,
    pub maturity: S,
    pub liquidity_premium: S,
}
impl<S: Real> AngPiazzesiMacroAffineYieldSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.short_rate,
            self.inflation,
            self.output_gap,
            self.risk_aversion,
            self.maturity,
            self.liquidity_premium,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiMacroAffineYieldMetrics<S: Real = f64> {
    pub yield_rate: S,
    pub duration: S,
    pub inflation_beta: S,
    pub convexity: S,
}
#[inline]
pub fn evaluate_ang_piazzesi_macro_affine_yield<S: Real>(
    spec: &AngPiazzesiMacroAffineYieldSpec<S>,
) -> AngPiazzesiMacroAffineYieldMetrics<S> {
    let short_rate = spec.short_rate;
    let inflation = spec.inflation;
    let output_gap = spec.output_gap;
    let risk_aversion = spec.risk_aversion;
    let maturity = spec.maturity;
    let liquidity_premium = spec.liquidity_premium;
    let yield_rate = short_rate
        + S::from_f64(0.5) * inflation
        + S::from_f64(0.25) * output_gap
        + S::from_f64(0.01) * risk_aversion * maturity
        + S::from_f64(0.2) * liquidity_premium;
    let duration = maturity / (S::one() + yield_rate);
    let inflation_beta = S::from_f64(0.5) + S::from_f64(0.01) * risk_aversion;
    let convexity = duration * duration;
    AngPiazzesiMacroAffineYieldMetrics {
        yield_rate,
        duration,
        inflation_beta,
        convexity,
    }
}
