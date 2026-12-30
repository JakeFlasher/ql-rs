use ql_ad::Real;
use ql_math::ou_moments::{decay_ratio, log_ratio};

/// Taylor shadow-rate scenario. Inflation, the neutral real rate and the
/// output gap are decimals. The inflation coefficient is the full response
/// to an inflation gap (1.5 in the [original rule](https://www.federalreserve.gov/monetarypolicy/principles-for-the-conduct-of-monetary-policy.htm)).
/// Speeds are per year, volatilities are absolute per square root of a year
/// and maturities are years. All three are nonnegative.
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
    /// Signed inflation risk price per square root of a year.
    pub market_price_of_inflation_risk: T,
    /// Floor applied only to the current policy diagnostic.
    pub zlb_floor_rate: T,
    pub maturities: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct RomerVeronesiTaylorRuleMacroCurveReport<T: Real = f64> {
    pub unconstrained_taylor_shadow_rate: T,
    pub zlb_constrained_policy_rate: T,
    /// Continuously compounded zero yields of the Gaussian shadow curve.
    pub macro_affine_zero_yields: Vec<T>,
    /// Physical expected averages of the shadow rate.
    pub expectations_hypothesis_yields: Vec<T>,
    /// Zero yield minus expectations yield in basis points.
    pub macro_term_premia_bps: Vec<T>,
    pub yield_inflation_beta_10y: T,
    pub yield_output_gap_beta_10y: T,
}

// State loading, shock scale and two normalized moments of the
// integrated shock loading B(u) = (1−exp(−ku))/k, averaged over [0,t].
fn taylor_factor<T: Real>(weight: T, k: T, vol: T, t: T) -> (T, T, T, T) {
    use ql_math::ou_moments::{decay_moment2, integrated_decay_square};
    if k.val() < 0.
        || vol.val() < 0.
        || t.val() < 0.
        || ![weight, k, vol, t].iter().all(|x| x.all_lanes_finite())
    {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan, nan, nan);
    }
    let x = k * t;
    let average = decay_ratio(x);
    let beta = weight * average;
    if x.val() > 2. {
        // Scaling by 1/k keeps the second moment in range at long maturities.
        let shock = ql_math::scaled_math::mul_ratio(weight, vol, k);
        (
            beta,
            shock,
            T::one() - average,
            T::one() - average * 2. + decay_ratio(x * 2.),
        )
    } else {
        let shock = T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [weight, vol, t])]);
        (beta, shock, decay_moment2(x), integrated_decay_square(x))
    }
}

/// Independent OU inflation and output gaps revert to zero. Under the
/// [QuantLib Vasicek sign convention](https://github.com/lballabio/QuantLib/blob/9e995ba5dd561efac84c52935e3418df62ce23b4/ql/models/shortrate/onefactormodels/vasicek.cpp#L77-L90),
/// dWπ under Q equals dWπ under P minus λ dt. This adds λσπ to the inflation
/// drift. A Gaussian zero yield subtracts half the integrated short-rate
/// variance per year from the pricing-measure average.
pub fn evaluate_romer_veronesi_taylor_rule_macro_yield_curve<T: Real>(
    s: &RomerVeronesiTaylorRuleMacroCurveSpec<T>,
) -> RomerVeronesiTaylorRuleMacroCurveReport<T> {
    use ql_ad::ScaledJetCoeff as W;
    let one = W::from_f64(1.);
    let half = W::from_f64(0.5);
    let pi = s.taylor_inflation_weight_phi_pi;
    let gap = s.taylor_output_weight_phi_y;
    let expected = |b_pi, b_y| {
        T::sum_products(&[
            (one, [s.natural_real_rate_r_star, T::one()]),
            (one, [s.inflation_target_pi_star, T::one()]),
            (one, [b_pi, s.current_inflation]),
            (-one, [b_pi, s.inflation_target_pi_star]),
            (one, [b_y, s.current_output_gap]),
        ])
    };
    let shadow = expected(pi, gap);
    let inflation = |t| taylor_factor(pi, s.inflation_mean_reversion, s.inflation_vol, t);
    let output = |t| taylor_factor(gap, s.output_gap_mean_reversion, s.output_gap_vol, t);
    let mut affine = Vec::with_capacity(s.maturities.len());
    let mut eh = Vec::with_capacity(s.maturities.len());
    let mut premia = Vec::with_capacity(s.maturities.len());
    for &t in &s.maturities {
        let (b_pi, sigma_pi, drift, variance_pi) = inflation(t);
        let (b_y, sigma_y, _, variance_y) = output(t);
        let mean = expected(b_pi, b_y);
        let risk = T::sum_products(&[
            (one, [sigma_pi, drift, s.market_price_of_inflation_risk]),
            (-half, [sigma_pi, sigma_pi, variance_pi]),
            (-half, [sigma_y, sigma_y, variance_y]),
        ]);
        affine.push(mean + risk);
        eh.push(mean);
        premia.push(risk * 10_000.);
    }
    let ten_year_beta = |weight: T, speed: T| {
        if speed.val() >= 0. && speed.all_lanes_finite() {
            weight * decay_ratio(speed * 10.)
        } else {
            T::from_f64(f64::NAN)
        }
    };
    RomerVeronesiTaylorRuleMacroCurveReport {
        unconstrained_taylor_shadow_rate: shadow,
        zlb_constrained_policy_rate: if shadow.all_lanes_finite()
            && s.zlb_floor_rate.all_lanes_finite()
        {
            shadow.max_val(s.zlb_floor_rate)
        } else {
            T::from_f64(f64::NAN)
        },
        macro_affine_zero_yields: affine,
        expectations_hypothesis_yields: eh,
        macro_term_premia_bps: premia,
        yield_inflation_beta_10y: ten_year_beta(pi, s.inflation_mean_reversion),
        yield_output_gap_beta_10y: ten_year_beta(gap, s.output_gap_mean_reversion),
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

/// Requires strictly increasing key-rate tenors and distinct barbell maturities.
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
    let mut lsc_slope = T::zero();
    let mut lsc_curv = T::zero();
    let lambda = s.ns_decay_lambda;
    let mut krd_num = vec![T::zero(); s.key_rate_tenors.len()];
    for i in 0..n {
        let tau = s.cashflow_tenors[i];
        let pv_cf = s.cashflows[i] * (-s.zero_rates[i] * tau).exp();
        pv += pv_cf;
        dur_num += tau * pv_cf;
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
                (tau - s.key_rate_tenors[k - 1]) / (tk - s.key_rate_tenors[k - 1])
            } else if k + 1 < s.key_rate_tenors.len()
                && tau >= tk
                && tau <= s.key_rate_tenors[k + 1]
            {
                (s.key_rate_tenors[k + 1] - tau) / (s.key_rate_tenors[k + 1] - tk)
            } else {
                T::zero()
            };
            krd_num[k] += tau * w * pv_cf;
        }
    }
    let den = if pv.val() == 0. {
        T::from_f64(1e-12)
    } else {
        pv.abs()
    };
    let duration = dur_num / den;
    for v in &mut krd_num {
        *v /= den;
    }
    let sum_krd = krd_num.iter().fold(T::zero(), |a, &b| a + b);
    let short = s.barbell_short_tenor;
    let long = s.barbell_long_tenor;
    let horizon = s.liability_horizon_years;
    let ws = (long - horizon) / (long - short);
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
/// Uses positive accruals and nonnegative lognormal forwards. At an all-zero
/// curve the forward is deterministic and the reported volatility is zero.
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
    let mut ws = T::zero();
    let loadings: Vec<T> = (0..n)
        .map(|i| {
            let w = s.accrual_taus[i] * s.discount_factors[i] / a;
            ws += w;
            if sw.val() == 0. {
                T::zero()
            } else {
                w * (s.forward_rates[i] / sw) * s.forward_vols[i]
            }
        })
        .collect();
    let mut var = T::zero();
    for i in 0..n {
        for j in 0..n {
            let d = (s.fixing_tenors[i] - s.fixing_tenors[j]).abs();
            let rho = (-s.corr_decay_beta * d).exp();
            var += loadings[i] * loadings[j] * rho;
        }
    }
    let vol = if var.val() == 0. {
        T::zero()
    } else {
        var.sqrt()
    };
    let tau = tau_sum / (n as f64);
    let (_, gp, gpp) = cash_annuity_derivatives(sw, tau_sum, tau);
    let ratio = -gpp / gp;
    let adj = sw * sw * ratio * (var * s.option_expiry).exp_m1() * 0.5;
    let cms = sw + adj;
    let pv = ql_vol::black76_price(sw, s.swaption_strike, vol, s.option_expiry, a, true);
    BrigoMercurioRebonatoCmsReport {
        swap_annuity_pv01: a,
        forward_swap_rate: sw,
        rebonato_lmm_swaption_vol: vol,
        hagan_annuity_convexity_ratio: ratio,
        cms_convexity_adjustment_bps: adj * T::from_f64(10000.0),
        convexity_adjusted_cms_rate: cms,
        black76_payer_swaption_pv: pv,
        weights_sum_conservation_error: (ws - T::one()).abs(),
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

// Cash annuity G = [1 − (1 + tau S)^(-years/tau)] / S and its first
// two rate derivatives, including the removable singularity at S = 0.
fn cash_annuity_derivatives<T: Real>(s: T, years: T, tau: T) -> (T, T, T) {
    if s.val().abs() * (years.val() + tau.val()) <= 0.25 {
        // Consecutive Taylor coefficients have ratio −(years + j tau)/(j+1).
        // Differentiate the same Horner recurrence so the limits agree.
        let (mut value, mut slope, mut curvature) = (years, T::zero(), T::zero());
        for j in (1..=36).rev() {
            let a = -(years + tau * j as f64) / (j + 1) as f64;
            curvature = a * (s * curvature + slope * 2.);
            slope = a * (s * slope + value);
            value = years + a * s * value;
        }
        (value, slope, curvature)
    } else {
        let r = s * tau;
        let exponent = -r.ln_1p() * (years / tau);
        let value = -exponent.exp_m1() / s;
        let discounted = years * exponent.exp() / (T::one() + r);
        let slope = (discounted - value) / s;
        let curvature = (-(years + tau) * discounted / (T::one() + r) - slope * 2.) / s;
        (value, slope, curvature)
    }
}

/// Uses positive tenor and payment frequency, with 1 + S/m positive
/// for both the swap and OIS rates. Normal volatility admits signed rates.
pub fn evaluate_andersen_piterbarg_cms_replication_convexity<T: Real>(
    spec: &AndersenPiterbargCmsReplicationSpec<T>,
) -> AndersenPiterbargCmsReplicationReport<T> {
    let s0 = spec.forward_swap_rate_s0;
    let years = spec.swap_tenor_years_n;
    let tau = T::one() / spec.payment_frequency_m;
    let te = spec.fixing_expiry_te;
    let sig_n = spec.normal_swaption_vol_sigma_n;

    let (gc, g_prime, g_second) = cash_annuity_derivatives(s0, years, tau);
    let r_ois = (s0 - spec.ois_spread_delta_r) * tau;
    let ap = years * log_ratio(r_ois) * decay_ratio(r_ois.ln_1p() * (years / tau));
    let g1_ratio = -g_prime / gc;
    let g2_ratio = g_second / gc;
    let mr_factor = te * decay_ratio(spec.mean_reversion_speed_a * te * 2.);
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

/// Requires nonzero wing durations and distinct wing slope loadings.
pub fn evaluate_litterman_scheinkman_butterfly_pca_carry_rolldown<T: Real>(
    spec: &LittermanScheinkmanButterflyPcaSpec<T>,
) -> LittermanScheinkmanButterflyPcaReport<T> {
    let d1 = spec.short_wing_duration_d1;
    let d2 = spec.belly_duration_d2;
    let d3 = spec.long_wing_duration_d3;
    let s1 = spec.short_wing_slope_loading_s1;
    let s2 = spec.belly_slope_loading_s2;
    let s3 = spec.long_wing_slope_loading_s3;
    let dy = spec.parallel_yield_shift_bps * T::from_f64(1e-4);

    // Solve 2x2 system for unit short belly (-1 unit of leg 2):
    // w1 * d1 + w3 * d3 = d2  (duration neutrality)
    // w1 * d1 * s1 + w3 * d3 * s3 = d2 * s2  (PCA slope-factor dollar neutrality)
    let ds31 = s3 - s1;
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
/// Svensson zero curve with annual decimal rates and positive decay times in years.
/// The comparison quote and the implied par rate both use continuous coupons.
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

/// Continuous par and Svensson loadings from [Gürkaynak, Sack and Wright,
/// eqs. 8, 21 and 22](https://www.federalreserve.gov/PUBS/FEDS/2006/200628/200628pap.pdf).
pub fn evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve<T: Real>(
    spec: &GswSvenssonTreasuryCurveSpec<T>,
) -> GswSvenssonTreasuryCurveReport<T> {
    let (a, b, c, d) = (
        spec.svensson_beta0,
        spec.svensson_beta1,
        spec.svensson_beta2,
        spec.svensson_beta3,
    );
    let (tau1, tau2, t) = (
        spec.svensson_tau1,
        spec.svensson_tau2,
        spec.maturity_years_t,
    );
    let valid = tau1.val() > 0.
        && tau2.val() > 0.
        && t.val() >= 0.
        && [a, b, c, d, tau1, tau2, t]
            .iter()
            .all(|v| v.all_lanes_finite());
    let curve = |u: T| {
        let (x, z) = (u / tau1, u / tau2);
        let (e, f) = ((-x).exp(), (-z).exp());
        let level = decay_ratio(x);
        let hump = ns_curvature_loading(x, level, e);
        let second = d * ns_curvature_loading(z, decay_ratio(z), f);
        let zero = a + b * level + c * hump + second;
        let forward = a + b * e + c * x * e + d * z * f;
        let wedge = c * (x * e - hump) - b * hump + d * z * f - second;
        (zero, forward, wedge, second)
    };
    let nan = T::from_f64(f64::NAN);
    let (zero, forward, wedge, second) = if valid {
        curve(t)
    } else {
        (nan, nan, nan, nan)
    };
    let par = if valid {
        // Normalize both sides by maturity and the larger endpoint discount.
        // Split the annuity near short-lived humps and steep discount tails.
        let z = zero * t;
        let (shift, span) = if z.val() < 0. {
            (z, -z)
        } else {
            (T::zero(), z)
        };
        let p = tau1.val() / t.val();
        let q = tau2.val() / t.val();
        let r = 1. / span.val();
        let mut cuts = [
            8. * p,
            40. * p,
            8. * q,
            40. * q,
            8. * r,
            40. * r,
            1. - 8. * r,
            1. - 40. * r,
            1.,
        ];
        cuts.sort_unstable_by(f64::total_cmp);
        let mut annuity = T::zero();
        let mut lo = 0.;
        let rule = ql_math::quadrature::gauss_legendre(16);
        for hi in cuts {
            if hi > lo && hi <= 1. {
                for (u, w) in rule.unit_interval() {
                    let maturity = t * (lo + (hi - lo) * u);
                    annuity += (shift - curve(maturity).0 * maturity).exp() * (w * (hi - lo));
                }
                lo = hi;
            }
        }
        zero * (decay_ratio(span) / annuity)
    } else {
        nan
    };
    GswSvenssonTreasuryCurveReport {
        svensson_zero_coupon_yield: zero,
        svensson_instantaneous_forward_rate: forward,
        forward_minus_zero_slope_wedge_bps: wedge * 10000.,
        second_hump_curvature_contribution: second,
        off_the_run_implied_par_yield: par,
        off_the_run_liquidity_spread_bps: (par - spec.on_the_run_par_yield_y_otr) * 10000.,
    }
}

/// Unspanned macro scenario using a Nelson–Siegel pricing curve. Rates and
/// gaps are annual decimals. The holding period is one year.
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
    /// NaN without a sample covariance matrix.
    pub unspanned_risk_premium_variance_share: T,
}

fn nonnegative<T: Real>(x: T) -> T {
    if x.val() >= 0. && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn unit_fraction<T: Real>(x: T) -> T {
    if x.val() <= 1. {
        nonnegative(x)
    } else {
        T::from_f64(f64::NAN)
    }
}

/// [Joslin, Priebsch and Singleton](https://faculty.marshall.usc.edu/Scott-Joslin/papers/JPS_JF.pdf)
/// separate spanned pricing factors from macro forecasts of excess returns.
/// This scenario projects 60% inflation plus 40% growth on level plus half
/// slope plus quarter curvature. One-year return exposures use the remaining
/// maturity and are NaN when the bond expires before the holding period ends.
pub fn evaluate_joslin_priebsch_singleton_unspanned_macro_term_structure<T: Real>(
    spec: &JoslinPriebschSingletonUnspannedMacroSpec<T>,
) -> JoslinPriebschSingletonUnspannedMacroReport<T> {
    let l = spec.yield_curve_level_l;
    let slope = spec.yield_curve_slope_s;
    let curve = spec.yield_curve_curvature_c;
    let k = nonnegative(spec.q_measure_decay_kappa_q);
    let n = nonnegative(spec.bond_maturity_years_n);
    let cycle = |t: T| {
        let z = k * t;
        let load = decay_ratio(z);
        (
            slope * load,
            curve * ns_curvature_loading(z, load, (-z).exp()),
        )
    };
    let (b, c) = cycle(n);
    let raw = spec.core_inflation_gap_pi * 0.6 + spec.real_output_growth_g * 0.4;
    let residual = raw - spec.macro_on_yields_projection_beta * (l + slope * 0.5 + curve * 0.25);
    let left = nonnegative(n - T::one());
    let (bs, bc) = cycle(left);
    let spanned = -left * (bs - bc * 0.5) * spec.spanned_slope_risk_price_lambda_p;
    let macro_return = -left * spec.unspanned_macro_risk_price_lambda_m * residual;
    JoslinPriebschSingletonUnspannedMacroReport {
        spanned_model_zero_yield: l + b + c,
        orthogonal_unspanned_macro_impulse: residual,
        spanned_yield_curve_bond_risk_premium: spanned,
        unspanned_macro_bond_risk_premium: macro_return,
        total_expected_bond_excess_return: spanned + macro_return,
        unspanned_risk_premium_variance_share: T::from_f64(f64::NAN),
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

/// Continuous-time three-factor Gaussian specialization of [Joslin, Singleton
/// and Zhu](https://www.mit.edu/~zhuh/JSZ_2011_RFS.pdf). The short rate sums
/// independent OU states with equal shares of each long-run mean. Speeds,
/// volatilities and maturity may all be zero. A deterministic direction with
/// incompatible drifts has no finite risk price and gives a NaN norm.
pub fn evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium<T: Real>(
    spec: &JoslinSingletonZhuGdtsmSpec<T>,
) -> JoslinSingletonZhuGdtsmAnalytics<T> {
    use ql_ad::ScaledJetCoeff;
    use ql_math::ou_moments::mean_reverting_weights;
    let one = ScaledJetCoeff::from_f64(1.);
    let t = spec.bond_maturity_years_tau;
    let q = spec.risk_neutral_long_run_mean_r_inf_q / 3.;
    let p = spec.physical_long_run_mean_r_inf_p / 3.;
    let mut yield_q = T::zero();
    let mut yield_p = T::zero();
    let mut premium = T::zero();
    let mut prices = [T::zero(); 3];
    for (i, price) in prices.iter_mut().enumerate() {
        let kq = spec.risk_neutral_decay_speeds_kappa_q[i];
        let kp = spec.physical_decay_speeds_kappa_p[i];
        let state = spec.canonical_factor_states_x[i];
        let sigma = spec.factor_volatilities_sigma[i];
        if kp.val() < 0.
            || kq.val() < 0.
            || sigma.val() < 0.
            || t.val() < 0.
            || ![state, q, p, kq, kp, t, sigma]
                .iter()
                .all(|x| x.all_lanes_finite())
        {
            let nan = T::from_f64(f64::NAN);
            return JoslinSingletonZhuGdtsmAnalytics {
                canonical_zero_coupon_yield_q: nan,
                expectations_hypothesis_yield_p: nan,
                canonical_yield_term_premium: nan,
                instantaneous_market_price_of_risk_norm: nan,
            };
        }
        let (aq, bq) = mean_reverting_weights(kq * t);
        let (ap, bp) = mean_reverting_weights(kp * t);
        let (_, shock, _, variance) = taylor_factor(T::one(), kq, sigma, t);
        let jensen = T::sum_products(&[(one * 0.5, [shock, shock, variance])]);
        yield_q += state * aq + q * bq - jensen;
        yield_p += state * ap + p * bp;
        // Keep Q−P separate from rounded yields, especially at short maturities.
        premium += T::sum_products(&[
            (one, [q, bq]),
            (-one, [state, bq]),
            (-one, [p, bp]),
            (one, [state, bp]),
            (-one, [jensen, T::one()]),
        ]);
        let drift = kp * (p - state) - kq * (q - state);
        *price = if sigma.val() != 0. {
            drift / sigma
        } else if drift.val() == 0. {
            T::zero()
        } else {
            T::from_f64(f64::NAN)
        };
    }
    let scale = prices.iter().map(|x| x.val().abs()).fold(0., f64::max);
    let norm = if prices.iter().any(|x| !x.val().is_finite()) {
        T::from_f64(f64::NAN)
    } else if scale == 0. {
        T::zero()
    } else {
        let [a, b, c] = prices.map(|v| v / scale);
        (a * a + b * b + c * c).sqrt() * scale
    };
    JoslinSingletonZhuGdtsmAnalytics {
        canonical_zero_coupon_yield_q: yield_q,
        expectations_hypothesis_yield_p: yield_p,
        canonical_yield_term_premium: premium,
        instantaneous_market_price_of_risk_norm: norm,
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
    let t0 = spec.fixing_horizon_years_t0;
    let annuity_slope = |tau: T, forward: T| {
        let b = ql_math::ou_moments::decay_ratio(spec.mean_reversion_kappa * tau);
        tau / (T::one() + tau * forward) * ((T::one() + b) * 0.5)
    };
    let q1 = annuity_slope(spec.cms1_tenor_years_tau1, spec.cms1_forward_swap_rate_s1);
    let q2 = annuity_slope(spec.cms2_tenor_years_tau2, spec.cms2_forward_swap_rate_s2);
    let sig1 = spec.cms1_normal_volatility_sigma1;
    let sig2 = spec.cms2_normal_volatility_sigma2;
    let conv1 = q1 * sig1 * sig1 * t0;
    let conv2 = q2 * sig2 * sig2 * t0;
    let mu1 = spec.cms1_forward_swap_rate_s1 + conv1;
    let mu2 = spec.cms2_forward_swap_rate_s2 + conv2;

    let spread_wedge = spec.leg1_gearing_w1 * conv1 - spec.leg2_gearing_w2 * conv2;
    let mu_spread = spec.leg1_gearing_w1 * mu1 - spec.leg2_gearing_w2 * mu2;

    let width = if t0.val() == 0. {
        T::zero()
    } else {
        ql_math::correlated_difference_std_dev(
            spec.leg1_gearing_w1 * sig1,
            spec.leg2_gearing_w2 * sig2,
            spec.swap_rate_correlation_rho12,
        ) * t0.sqrt()
    };
    let df = (-spec.ois_discount_rate_r * t0).exp();
    let pv = ql_vol::bachelier_price(mu_spread, spec.spread_strike_k, width, T::one(), df, true);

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
    let tau = if spec.swap_maturity_years_t.val() > 0. {
        spec.swap_maturity_years_t / PERIODS as f64
    } else {
        T::from_f64(1e-4 / PERIODS as f64)
    };
    let kappa_b = spec.basis_term_decay_kappa_b.max_val(T::zero());
    let sig_s = spec.swap_rate_volatility_sigma_s.max_val(T::zero());
    let sf = spec.funding_borrowing_spread_s_f.max_val(T::zero());
    let mut p_ois = [T::one(); PERIODS + 1];
    let mut annuity = T::zero();
    let mut prior = T::zero();
    let mut basis = ql_math::sample_moments::OrderedSum::default();
    let mut l_fwd = [T::zero(); PERIODS];
    for m in 1..=PERIODS {
        let tm = tau * m as f64;
        let slope = -(-tm * 0.5).exp_m1() * 2.;
        let integral = (spec.ois_short_rate_r0 + spec.ois_curve_slope_theta * slope) * tm;
        p_ois[m] = (-integral).exp();
        let growth = integral - prior;
        let b_m = spec.initial_multiplicative_ibor_basis_b0 * (-kappa_b * tm).exp();
        // 1 + τ L_m = (1 + τ b_m) D_{m−1}/D_m.
        l_fwd[m - 1] = growth.exp_m1() / tau + b_m * growth.exp();
        basis.add(tau * b_m * p_ois[m - 1]);
        annuity += tau * p_ois[m];
        prior = integral;
    }
    let s_csa = (basis.value() - (-prior).exp_m1()) / annuity;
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
    use ql_math::ou_moments::{decay_moment2, exponential_moments, integrated_decay_square};

    // Write P(v)=exp(-ωv) S(v). Solve the Wilson heart matrix in the
    // basis S(u1)-1, S(u2)-S(u1), divided by their respective time spans.
    let span = u2 - u1;
    let (a, h) = (alpha * u1, alpha * span);
    let load = decay_ratio(h);
    let decay = (-h).exp();
    let m = decay_moment2(a * 2.);
    let l = decay_ratio(a * 2.) / (m * 2.);
    // The Schur complement 2 M(2h) - l E(h)² loses its leading term
    // for small speeds. Divide numerator and denominator by alpha there.
    let slope_weight = if h.val() < 0.5 {
        let loss = if a.val() < 0.25 {
            let moments = exponential_moments(a * 2.);
            u1 * ((moments[1] - moments[2]) / m)
        } else {
            (T::one() - l) / alpha
        };
        let conditional = span * integrated_decay_square(h) + loss * load * load;
        load * (span * load * 0.5 + decay * loss) / conditional
    } else {
        let conditional = decay_moment2(h * 2.) * 2. - l * load * load;
        (decay_ratio(h * 2.) - l * load * decay) / conditional
    };

    // Scale by the primal S(u2) only. A discount is affine in the two
    // observed discounts, even when their maturities are nearly equal.
    let q1 = (omega - r1) * u1;
    let q2 = (omega - r2) * u2;
    let shift = (r2.val() - r1.val()).mul_add(u1.val(), (r2.val() - omega.val()) * span.val());
    let a1 = (q1 - q1.val()) + shift;
    let a2 = (q2 - q2.val()).exp_m1();
    let first = if q1.val() >= 0. {
        crate::curves::weighted_exp((omega - r1) * decay_ratio(q1), a1)
    } else {
        crate::curves::weighted_exp((omega - r1) * decay_ratio(-q1), T::from_f64(-q2.val()))
    };
    let second = if span.val() < 1e-3 * u1.val() {
        // Split the maturity increment at rate r2 from the quote
        // increment at u1. Common shocks then cancel before division.
        let spread = omega - r2;
        let rolled = spread * u1;
        let dx = q1 - q1.val();
        let dy = rolled - rolled.val();
        let shock = ((r2.val() - r1.val()) * u1.val()).exp_m1();
        let repricing = (dy.exp_m1() - dx.exp_m1()) - dx.exp() * shock;
        spread * decay_ratio(spread * span) * (T::one() + a2)
            + repricing * (-spread.val() * span.val()).exp() / span
    } else {
        (a2 - a1.exp_m1()) / span
    };
    let tail_slope = |p1, p2| l * decay * p1 + slope_weight * (-l * load).mul_add(p1, p2);
    let slope = tail_slope(first, second);

    let dt = t_ext - u2;
    let x = alpha * dt;
    let integral = if x.val() > 0.5 {
        -(-x).exp_m1() / alpha
    } else {
        dt * decay_ratio(x)
    };
    let change = a2 + slope * integral;
    let total = T::one() + change;
    let gap = if change.val() > 1. {
        // When the slope dominates, differentiate its reciprocal relative
        // to the live second pillar, avoiding a nearly constant quotient.
        let relative = (r2 - r1).mul_add(u1, (r2 - omega) * span);
        let slope = tail_slope(first / (T::one() + a2), -relative.exp_m1() / span);
        (-x).exp() / (integral + T::one() / slope)
    } else {
        crate::curves::weighted_exp(slope, -x) / total
    };
    let base = -omega * t_ext;
    let scaled_base = (base - base.val()) - (r2.val() * u2.val() + omega.val() * dt.val());
    SmithWilsonUfrExtrapolationAnalytics {
        extrapolated_discount_factor: crate::curves::weighted_exp(total, scaled_base),
        extrapolated_zero_yield: -(scaled_base + change.ln_1p()) / t_ext,
        extrapolated_instantaneous_forward_rate: omega - gap,
        ufr_forward_convergence_gap: gap,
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

/// Evaluates the Hagan & West (2006, Eqs. 45–56) monotone convex forward spline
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

    let r_interp = if t.val() == 0. {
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
/// and relative yield volatility from both independent state shocks.
/// With $A_T=1+\sum_i\mathbb E_0[X_{i,T}]$, each loading is
/// $\partial_{x_i}y=(1/A_0-e^{-\kappa_i T}/A_T)/T$.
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

    // A_T / A_0 = 1 + t * carry. Annualize before rounding the
    // discount to one, and include the denominator in both loadings.
    let c1 = k1 * decay_ratio(k1 * t);
    let c2 = k2 * decay_ratio(k2 * t);
    let carry = (c1 * (th1 - x1) + c2 * (th2 - x2)) / denom_0;
    let change = carry * t;
    let y_t = alpha - carry * log_ratio(change);
    let df = (-y_t * t).exp();
    let num_t = denom_0 * (T::one() + change);
    let vol1 = (c1 + carry) * x1.sqrt() * sig1;
    let vol2 = (c2 + carry) * x2.sqrt() * (sig1 * 0.5);
    let sig_y = ql_math::scaled_math::hypot(vol1, vol2) / (num_t * y_t);

    FilipovicLarssonTrolleLinearRationalCurveAnalytics {
        instantaneous_short_rate_r0: r0,
        linear_rational_discount_factor: df,
        linear_rational_zero_yield: y_t,
        state_dependent_yield_volatility: sig_y,
    }
}
/// Annual Treasury rates and inflation in decimal units.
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

/// [Cieslak and Povala, p. 2868 and eq. 27](https://pavol.povala.com/publication/2015_journal_cieslak_povala_rfs/2015_journal_cieslak_povala_rfs.pdf#page=11).
/// Use the average endpoint loading at five years. The return scenario assumes
/// one unit of the cycle factor per year of initial duration. A fitted ten-year
/// regression would need separate coefficients.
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
    let rx_10 = cf * 10.;

    CieslakPovalaTrendInflationCycleAnalytics {
        short_rate_monetary_cycle_c1: c1,
        long_yield_cycle_c10: c10,
        cross_maturity_average_cycle_c_bar: c_bar,
        return_forecasting_factor_cf: cf,
        expected_10y_bond_excess_return: rx_10,
    }
}

/// Two-year real yield scenario with duration supply and two investor groups.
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

/// Clear Treasury and mortgage duration supply using the demand equations of
/// [Hanson and Stein, §4.2](https://stein.scholars.harvard.edu/sites/g/files/omnuum5951/files/stein/files/monetary_policy_and_real_rates_jfe_2015.pdf#page=15).
/// Arbitrageurs buy the forward premium divided by γσ². Yield-oriented buyers
/// demand θ times the forward less today's rate. Setting θ to 1/(γσ²)
/// recovers the common risk tolerance in their eq. 18.
pub fn evaluate_hanson_stein_greenwood_vayanos_duration_term_premium<T: Real>(
    spec: &HansonSteinGreenwoodVayanosDurationSupplySpec<T>,
) -> HansonSteinGreenwoodVayanosDurationSupplyAnalytics<T> {
    let r = spec.short_real_rate_r1;
    let expected = spec.expected_future_short_rate_er2;
    let supply = spec.net_duration_supply_s + spec.mbs_convexity_supply_shock_m;
    let sigma = nonnegative(spec.short_rate_volatility_sigma_r);
    let risk = nonnegative(spec.arbitrageur_risk_aversion_gamma) * sigma * sigma;
    let alpha = unit_fraction(spec.yield_oriented_investor_share_alpha);
    let reach = alpha * nonnegative(spec.reaching_for_yield_sensitivity_theta);
    let arb = T::one() - alpha;
    let net = supply - reach * (expected - r);
    let den = arb + reach * risk;
    let (residual, premium, slope) = if den.val() > 0. {
        (arb * net / den, risk * net / den, reach * risk / den)
    } else if arb.val() == 0. && reach.val() > 0. && risk.val() == 0. {
        (T::zero(), net / reach, T::one())
    } else {
        let nan = T::from_f64(f64::NAN);
        (nan, nan, nan)
    };
    HansonSteinGreenwoodVayanosDurationSupplyAnalytics {
        arbitrageur_residual_duration_supply: residual,
        equilibrium_forward_term_premium: premium,
        monetary_recruitment_term_premium_slope: slope,
        equilibrium_long_real_yield: (r + expected + premium) * 0.5,
    }
}

/// Gaussian shadow-rate scenario. Rates and premia are annual decimals,
/// volatility is a rate per square root of a year, and maturity is in years.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingTermPremiumSpec<T: Real> {
    pub shadow_short_rate_s0: T,
    pub effective_lower_bound_r_elb: T,
    pub shadow_rate_volatility_sigma_s: T,
    /// Purchases in percentage points of GDP.
    pub lsap_purchase_shock_q: T,
    /// Reduction of the shadow path per purchase unit.
    pub signaling_path_sensitivity_beta_sig: T,
    /// Reduction of the supplied maturity's term premium per purchase unit.
    pub portfolio_balance_sensitivity_beta_pb: T,
    pub baseline_term_premium_tp0: T,
    pub maturity_years_tau: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerRudebuschQeSignalingTermPremiumAnalytics<T: Real> {
    /// Average expected short rate after applying the policy shift and floor.
    pub constrained_expectations_component_yield: T,
    pub qe_signaling_channel_change_bps: T,
    pub qe_portfolio_balance_change_bps: T,
    /// Post-announcement expected rate component plus term premium.
    pub post_qe_long_bond_yield: T,
}

// For t uniform on [0,1] and Z standard normal, the time value of
// (d + w sqrt(t) Z)⁺ equals w E[(Z - |d|/w)₊³]/3. Differentiate at the
// fixed primal threshold, retaining the moving limit from order four.
fn shadow_time_value<T: Real>(distance: T, width: T) -> T {
    if width.val() == 0. {
        // At the floor, retain the right derivative in volatility.
        return if distance.val() == 0. {
            width * (2. / (3. * std::f64::consts::TAU.sqrt()))
        } else {
            T::zero()
        };
    }
    let a = distance.val() / width.val();
    if !a.is_finite() || a > 80. * (T::derivative_order() + 1) as f64 {
        return T::zero();
    }
    let displacement = (distance - distance.val()) - (width - width.val()) * a;
    let h = displacement / width;
    let mut time_value = ql_math::gaussian_shifted_cubic_integral(
        width / 3.,
        -displacement,
        displacement * h,
        -displacement * h * h / 3.,
        a,
        a,
        f64::INFINITY,
    );
    if T::derivative_order() >= 4 {
        let n = T::derivative_order().div_ceil(2);
        let mut correction = T::zero();
        for (u, w) in ql_math::quadrature::gauss_legendre(n).unit_interval() {
            correction += (h * u + a).norm_pdf() * (w * (1. - u).powi(3));
        }
        time_value += displacement * h * h * h * correction / 3.;
    }
    time_value
}

fn shadow_change<T: Real>(before: T, shift: T, width: T) -> (T, T) {
    let after = before + shift;
    let intrinsic = match (after.val() >= 0., before.val() >= 0.) {
        (true, true) => shift,
        (true, false) => after,
        (false, true) => -before,
        (false, false) => T::zero(),
    };
    let time = shadow_time_value(after.abs(), width);
    if shift.val() == 0. && !shift.has_nonzero_derivative_lanes() {
        return (time, T::zero());
    }
    let change = if width.val() > 0.
        && shift.val().abs() * (1. + before.val().abs() / width.val()) < width.val() * 1e-3
    {
        // Integrate small policy changes directly to preserve their sign.
        let integrate = |start: T, step: T| {
            let mut change = T::zero();
            let n = 2 + T::derivative_order().div_ceil(2);
            for (u, w) in ql_math::quadrature::gauss_legendre(n).unit_interval() {
                let d = ql_ad::Jet1::<T> {
                    v: start + step * u,
                    dv: step,
                };
                let value = d.max_val(ql_ad::Jet1::zero())
                    + shadow_time_value(d.abs(), ql_ad::Jet1::constant(width));
                change += value.dv * w;
            }
            change
        };
        if (before.val() >= 0.) != (after.val() >= 0.) {
            integrate(before, -before) + integrate(T::zero(), after)
        } else {
            integrate(before, shift)
        }
    } else {
        intrinsic + (time - shadow_time_value(before.abs(), width))
    };
    (time, change)
}

/// Apply a parallel shift to a driftless Brownian shadow rate, then
/// average its [floor-constrained expectation](https://www.frbsf.org/economic-research/wp-content/uploads/sites/4/Bauer_Rudebusch_Monetary_Policy_Expectations_at_the_Zero_Lower_Bound.pdf#page=8)
/// over the bond's life. The two policy betas are scenario assumptions.
/// Nonfinite inputs, negative volatility or nonpositive maturity give NaN.
pub fn evaluate_bauer_rudebusch_qe_signaling_term_premium<T: Real>(
    spec: &BauerRudebuschQeSignalingTermPremiumSpec<T>,
) -> BauerRudebuschQeSignalingTermPremiumAnalytics<T> {
    let shadow = spec.shadow_short_rate_s0;
    let floor = spec.effective_lower_bound_r_elb;
    let sigma = spec.shadow_rate_volatility_sigma_s;
    let t = spec.maturity_years_tau;
    let inputs = [
        shadow,
        floor,
        sigma,
        t,
        spec.lsap_purchase_shock_q,
        spec.signaling_path_sensitivity_beta_sig,
        spec.portfolio_balance_sensitivity_beta_pb,
        spec.baseline_term_premium_tp0,
    ];
    if sigma.val() < 0. || t.val() <= 0. || !inputs.iter().all(|x| x.all_lanes_finite()) {
        let nan = T::from_f64(f64::NAN);
        return BauerRudebuschQeSignalingTermPremiumAnalytics {
            constrained_expectations_component_yield: nan,
            qe_signaling_channel_change_bps: nan,
            qe_portfolio_balance_change_bps: nan,
            post_qe_long_bond_yield: nan,
        };
    }
    let width = sigma * t.sqrt();
    let shift = -spec.signaling_path_sensitivity_beta_sig * spec.lsap_purchase_shock_q;
    let premium_change = -spec.portfolio_balance_sensitivity_beta_pb * spec.lsap_purchase_shock_q;
    let (time_value, change) = shadow_change(shadow - floor, shift, width);
    let expected = (shadow + shift).max_val(floor) + time_value;
    BauerRudebuschQeSignalingTermPremiumAnalytics {
        constrained_expectations_component_yield: expected,
        qe_signaling_channel_change_bps: change * 10_000.,
        qe_portfolio_balance_change_bps: premium_change * 10_000.,
        post_qe_long_bond_yield: expected + (spec.baseline_term_premium_tp0 + premium_change),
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
    /// Signed projection slope $\alpha_{\text{proj}}$ of $\Delta ed_4$ onto $\Delta mp_1$.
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

/// Two-surprise projection scenario inspired by [Gürkaynak, Sack and
/// Swanson, §3.3](https://conference.nber.org/confer/2005/mes05/sack.pdf).
/// The current target loads on the Nelson–Siegel slope. The year-ahead
/// residual loads on 2.2 times the curvature. Estimating the paper's factor
/// rotation would require a panel of high-frequency futures changes.
pub fn evaluate_gurkaynak_sack_swanson_fomc_target_path_factors<T: Real>(
    spec: &GurkaynakSackSwansonFomcTargetPathSpec<T>,
) -> GurkaynakSackSwansonFomcTargetPathAnalytics<T> {
    let target = spec.fed_funds_target_surprise_dmp1;
    let path =
        spec.year_ahead_futures_surprise_ded4 - spec.target_to_path_projection_alpha * target;
    let t = nonnegative(spec.maturity_years_tau);
    let z = nonnegative(spec.path_factor_hump_decay_kappa_p) * t;
    let hump = ns_curvature_loading(z, decay_ratio(z), (-z).exp());
    let dy =
        decay_ratio(nonnegative(spec.target_factor_decay_kappa_t) * t) * target + hump * path * 2.2;
    GurkaynakSackSwansonFomcTargetPathAnalytics {
        target_factor_shock_bps: target * 10_000.,
        orthogonal_path_factor_shock_bps: path * 10_000.,
        total_treasury_yield_response_bps: dy * 10_000.,
        post_fomc_treasury_yield: spec.pre_fomc_treasury_yield_y0 + dy,
    }
}

/// Survey dispersion scenario in annual decimal units.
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

/// [Wright](https://www.federalreserve.gov/Pubs/feds/2008/200825/200825pap.pdf)
/// studies the link between uncertainty and term premia. Here the 0.55
/// credibility weight, 0.35 interaction and half-speed real decay are scenario
/// assumptions. Slopes convert dispersion to premium per year of exposure.
/// $$\text{IRP}_t(\tau) = 10^4 \beta_\pi \sigma_\pi^{\text{survey}}(1 - 0.55\theta_{\text{IT}})\frac{1 - e^{-\kappa_\pi \tau}}{\kappa_\pi}\left(1 + 0.35\rho_{\pi,g}\sigma_g^{\text{survey}}\right),$$
/// $$\text{RTP}_t(\tau) = 10^4 \beta_g \sigma_g^{\text{survey}}\frac{1 - e^{-0.5\kappa_\pi \tau}}{0.5\kappa_\pi}.$$
#[inline]
pub fn evaluate_wright_inflation_uncertainty_term_premium<T: Real>(
    spec: &WrightInflationUncertaintyTermPremiumSpec<T>,
) -> WrightInflationUncertaintyTermPremiumAnalytics<T> {
    let pi = nonnegative(spec.survey_inflation_forecast_dispersion_sigma_pi);
    let growth = nonnegative(spec.survey_growth_forecast_dispersion_sigma_g);
    let theta = unit_fraction(spec.inflation_targeting_credibility_theta_it);
    let rho = spec.inflation_growth_uncertainty_correlation_rho;
    let t = nonnegative(spec.maturity_years_tau);
    let z = nonnegative(spec.maturity_decay_kappa_pi) * t;
    let iu = pi * (T::one() - theta * 0.55);
    let irp = if rho.val().abs() <= 1. {
        spec.inflation_uncertainty_slope_beta_pi
            * iu
            * t
            * decay_ratio(z)
            * (T::one() + rho * growth * 0.35)
            * 10_000.
    } else {
        T::from_f64(f64::NAN)
    };
    let real =
        spec.real_growth_uncertainty_slope_beta_g * growth * t * decay_ratio(z * 0.5) * 10_000.;
    WrightInflationUncertaintyTermPremiumAnalytics {
        effective_inflation_uncertainty_factor: iu,
        inflation_risk_premium_bps: irp,
        real_term_premium_bps: real,
        total_nominal_term_premium_bps: irp + real,
    }
}

/// Affine macro projection using factors expressed in annual rate units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BikbovChernovMacroYieldCurveSpec<T: Real> {
    /// Real-activity contribution in decimal rate units.
    pub real_activity_factor_g: T,
    /// Inflation contribution in decimal rate units.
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

/// Unit-loading projection inspired by [Bikbov and Chernov](https://www.bankofcanada.ca/wp-content/uploads/2010/08/bikbov2.pdf).
/// The premium and R² are NaN without return dynamics and a covariance sample.
/// $$y_t^{\text{BC}}(\tau) = r_0 + B_g(\tau)g_t + B_\pi(\tau)\pi_t + B_L(\tau)f_{L,t}, \qquad B_j(\tau) = \frac{1 - e^{-\kappa_j\tau}}{\kappa_j\tau}.$$
#[inline]
pub fn evaluate_bikbov_chernov_macro_yield_curve_projection<T: Real>(
    spec: &BikbovChernovMacroYieldCurveSpec<T>,
) -> BikbovChernovMacroYieldCurveAnalytics<T> {
    let t = nonnegative(spec.maturity_years_tau);
    let weight = |k: T| decay_ratio(nonnegative(k) * t);
    let macro_rate = spec.unconditional_short_rate_r0
        + weight(spec.real_activity_decay_kappa_g) * spec.real_activity_factor_g
        + weight(spec.inflation_decay_kappa_pi) * spec.inflation_factor_pi;
    let latent = weight(spec.latent_decay_kappa_l) * spec.latent_financial_factor_fl;
    BikbovChernovMacroYieldCurveAnalytics {
        macro_spanned_yield_component_bps: macro_rate * 10_000.,
        latent_financial_yield_component_bps: latent * 10_000.,
        total_nominal_yield_bps: (macro_rate + latent) * 10_000.,
        macro_projected_bond_risk_premium_bps: T::from_f64(f64::NAN),
        macro_projection_r2_share: T::from_f64(f64::NAN),
    }
}

/// Macro and forward-rate predictors in percentage points.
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
    /// Scale on the composite used as a proxy for the F5 predictor.
    pub macro_factor_loading_beta_ln: T,
    /// Bond maturity in years from one through five.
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

/// Use joint CP and F5 slopes from [Ludvigson and Ng, Table 2](https://www.columbia.edu/~sn2294/pub/rfs09.pdf#page=14).
/// The API's cubic composite proxies for the fitted F5 factor. Contributions
/// exclude the intercept. Interpolate from zero at the end of the one-year
/// holding period through the five-year quote. Returns outside that range and
/// incremental R² without a sample are NaN.
#[inline]
pub fn evaluate_ludvigson_ng_macro_pca_bond_risk_premium<T: Real>(
    spec: &LudvigsonNgMacroPcaBondPremiumSpec<T>,
) -> LudvigsonNgMacroPcaBondPremiumAnalytics<T> {
    let f = spec.real_activity_factor_f1;
    let composite = f * (-0.65) - f * f * f * 0.18
        + spec.inflation_factor_f_pi * 0.42
        + spec.stock_market_factor_f8 * 0.35;
    let n = spec.bond_maturity_years_n;
    let (cp, macro_slope) = if (1.0..=5.0).contains(&n.val()) && n.all_lanes_finite() {
        let slopes = [
            (0., 0.),
            (0.39, 0.43),
            (0.75, 0.69),
            (1.11, 0.87),
            (1.32, 0.98),
        ];
        let i = (n.val() as usize).min(4);
        let (a, b) = slopes[i - 1];
        let (c, d) = slopes[i];
        let w = n - i as f64;
        (w * (c - a) + a, w * (d - b) + b)
    } else {
        let nan = T::from_f64(f64::NAN);
        (nan, nan)
    };
    let unspanned = macro_slope * spec.macro_factor_loading_beta_ln * composite * 100.;
    let spanned = cp * spec.cochrane_piazzesi_tent_factor_cp * 100.;
    LudvigsonNgMacroPcaBondPremiumAnalytics {
        composite_macro_pca_factor_f5: composite,
        unspanned_macro_return_contribution_bps: unspanned,
        spanned_cp_return_contribution_bps: spanned,
        expected_excess_bond_return_bps: unspanned + spanned,
        macro_incremental_r2_share: T::from_f64(f64::NAN),
    }
}

/// Survey decomposition of the expectations-hypothesis slope, following
/// Froot (1989, *Journal of Finance* 44(2), 283–305).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootSurveyExpectationsHypothesisSpec<T: Real> {
    /// Current yield spread $s_t = y_{t}^{(n)} - y_t^{(1)}$ in basis points (e.g., `125.0`).
    pub yield_spread_bps: T,
    /// Survey expected future yield change $\mathbb{E}_t^{\text{surv}}[\Delta y_{t+1}]$ in bps (e.g., `42.0`).
    pub survey_expected_change_bps: T,
    /// Covariance-to-variance ratio of survey risk premium with spread $b_{\text{rp}}$ (e.g., `0.85`).
    pub risk_premium_slope_bias: T,
    /// Covariance-to-variance ratio of forecast minus realization with spread $b_{\text{er}}$ (e.g., `0.48`).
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
    /// Signed risk-premium contribution divided by total rejection, NaN if the latter vanishes.
    pub risk_premium_rejection_share: T,
}

/// [Froot, eqs. 14–15](https://www.nber.org/system/files/working_papers/w2363/w2363.pdf).
/// The spread and survey change must have the same normalization. The supplied
/// slopes already refer to the selected maturity. The error bias here uses the
/// opposite sign to the paper's realization minus forecast.
pub fn evaluate_froot_survey_expectations_hypothesis_decomposition<T: Real>(
    spec: &FrootSurveyExpectationsHypothesisSpec<T>,
) -> FrootSurveyExpectationsHypothesisAnalytics<T> {
    let rp = spec.risk_premium_slope_bias;
    let er = spec.expectation_error_slope_bias;
    let survey = T::one() - rp;
    let total = rp + er;
    let share = if total.val() == 0. || !rp.all_lanes_finite() || !er.all_lanes_finite() {
        T::from_f64(f64::NAN)
    } else if total.val().is_finite() {
        rp / total
    } else {
        (rp * 0.5) / (rp * 0.5 + er * 0.5)
    };
    FrootSurveyExpectationsHypothesisAnalytics {
        survey_ex_ante_term_premium_bps: spec.yield_spread_bps - spec.survey_expected_change_bps,
        survey_expectations_slope: survey,
        realized_regression_slope: survey - er,
        risk_premium_rejection_share: share,
    }
}
/// Single-quarter policy impulse with geometric target and policy persistence.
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

// Average of a current one-period impulse and its subsequent AR(1) path.
fn policy_average<S: Real>(rho: S, periods: S) -> S {
    if !rho.all_lanes_finite() || !periods.all_lanes_finite() {
        return S::from_f64(f64::NAN);
    }
    let z = S::zero();
    policy_loadings(periods, [S::one(), z], [[rho, z], [z, z]], [z; 2], [z; 2]).1[0]
}

/// Deterministic scenario using [Bekaert, Cho and Moreno, eqs. 6–8 and Table 1](https://business.columbia.edu/sites/default/files-efs/imce-uploads/gbekaert/papers/New_Keynesian.pdf#page=13).
/// Start at the target plus a 1.5% real anchor and apply the reported inflation
/// and output responses to the current gaps. Use today's inflation gap as a
/// forecast proxy. The target and the policy deviation decay separately.
#[inline]
pub fn evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield<T: Real>(
    spec: &BekaertChoMorenoNewKeynesianYieldSpec<T>,
) -> BekaertChoMorenoNewKeynesianYieldAnalytics<T> {
    let rho = unit_fraction(spec.policy_rate_smoothing_rho);
    let phi = unit_fraction(spec.target_persistence_phi);
    let t = nonnegative(spec.maturity_years) * 4.;
    let target = spec.shifting_inflation_target;
    let gap = (T::one() - rho) * (spec.inflation_gap * 1.525 + spec.output_gap * 0.001);
    let (b, c) = (policy_average(phi, t), policy_average(rho, t));
    BekaertChoMorenoNewKeynesianYieldAnalytics {
        implied_policy_short_rate_bps: (target + 0.015 + gap) * 10_000.,
        inflation_target_loading: b,
        cyclical_macro_slope_bps: (c - T::one()) * gap * 10_000.,
        model_zero_yield_bps: (target * b + 0.015 + c * gap) * 10_000.,
    }
}
/// [Ahn, Dittmar and Gallant](https://doi.org/10.1093/rfs/15.1.243) quadratic
/// short rate `a + bᵀX + XᵀΨX` with `b = (.045,.025)` and
/// `Ψ = ψ [[1,.15],[.15,.6]]`. Independent, zero-mean OU factors have
/// common annual reversion and volatility 0.14 per square root of a year.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhnDittmarGallantQuadraticTermStructureSpec<T: Real> {
    /// Additive decimal intercept. For positive ψ the minimum short rate is a − bᵀΨ⁻¹b / 4.
    pub floor_rate_alpha0: T,
    /// Primary Gaussian state variable $X_{1,t}$ (e.g., `0.18`).
    pub gaussian_state_x1: T,
    /// Secondary Gaussian slope/curvature state variable $X_{2,t}$ (e.g., `0.11`).
    pub gaussian_state_x2: T,
    /// Quadratic state-convexity matrix weight $\psi_{11} \ge 0$ (e.g., `0.85`).
    pub quadratic_matrix_psi: T,
    /// Risk-neutral mean-reversion speed $\kappa^{\mathbb{Q}} \ge 0$ (e.g., `0.34`).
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

// Scalar mode of −log(P) = A + Bx + Cx², with short rate bx + px².
// Return the yield, state loading and excess of the expected rate over yield.
fn quadratic_mode<T: Real>(x: T, b: f64, p: T, k: T, t: T) -> (T, T, T) {
    use ql_math::ou_moments::decay_moment2;
    const V: f64 = 0.14 * 0.14;
    let kt = k * t;
    let mean = x * b * decay_ratio(kt)
        + p * (x * x * decay_ratio(kt * 2.) + t * V * decay_moment2(kt * 2.));
    let d2 = k * k + p * (2. * V);
    if d2.val() * t.val() * t.val() < 0.25 {
        // At short maturities the Jensen gap is O(t²). Integrate the positive
        // source v E[(B + 2 C X)²]/2 in its backward equation directly.
        let loadings = |u: T| {
            let z = d2 * u * u;
            // sinh(d u)/(d u) and 2 (cosh(d u)−1)/(d u)², including d=0.
            let (mut h, mut g) = (T::one(), T::one());
            for i in (1..=8).rev() {
                let n = 2. * i as f64;
                h = T::one() + h * z / (n * (n + 1.));
                g = T::one() + g * z / ((n + 1.) * (n + 2.));
            }
            let den = T::one() + z * g * 0.5 + k * u * h;
            ((h + k * u * g * 0.5) * b / den, p * h / den)
        };
        let mut drag = T::zero();
        for (z, w) in ql_math::quadrature::gauss_legendre(8).unit_interval() {
            let (bu, cu) = loadings(t * z);
            let elapsed = t * (1. - z);
            let slope = bu + cu * x * (-k * elapsed).exp() * 2.;
            let variance = elapsed * V * decay_ratio(k * elapsed * 2.);
            drag += (slope * slope + cu * cu * variance * 4.) * (w * z * z);
        }
        let drag = drag * t * t * (0.5 * V);
        let (bt, ct) = loadings(t);
        return (mean - drag, bt + ct * x * 2., drag);
    }

    // D=cosh(dt)+(k/d)sinh(dt). Scale by exp(−dt) before forming
    // B/t, C/t and the integral of B²/t to avoid large exponentials.
    let d = d2.sqrt();
    let z = d * t;
    let gap = p * (2. * V) / (d + k);
    let tail = -(-z * 2.).exp_m1();
    let one_minus = -(-z).exp_m1();
    let shift = -gap / d * tail * 0.5;
    let denom = (T::one() + shift) * z * 2.;
    let l = tail / denom;
    let tilt = (k / d) * one_minus * one_minus / denom;
    let bt = (l + tilt) * b;
    let ct = p * l;
    let integral = (T::one() - l - tilt * 2.) / d2;
    let at = (gap + shift.ln_1p() / t - integral * (V * b * b)) * 0.5;
    let y = at + x * (bt + ct * x);
    (y, bt + ct * x * 2., mean - y)
}

/// Diagonalize Ψ in the orthonormal directions (3,1) and (−1,3) divided by
/// √10. Solve the independent quadratic bond equations in each direction
/// ([Chen, Filipović and Poor, eqs. 3.3–3.9](https://www.epfl.ch/schools/cdm/wp-content/uploads/2018/08/quadratic_final.pdf#page=6)).
pub fn evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure<T: Real>(
    spec: &AhnDittmarGallantQuadraticTermStructureSpec<T>,
) -> AhnDittmarGallantQuadraticTermStructureAnalytics<T> {
    let a = spec.floor_rate_alpha0;
    let x = spec.gaussian_state_x1;
    let y = spec.gaussian_state_x2;
    let p = spec.quadratic_matrix_psi;
    let k = spec.mean_reversion_kappa_q;
    let t = spec.maturity_years;
    if p.val() < 0.
        || k.val() < 0.
        || t.val() < 0.
        || ![a, x, y, p, k, t].iter().all(|v| v.all_lanes_finite())
    {
        let nan = T::from_f64(f64::NAN);
        return AhnDittmarGallantQuadraticTermStructureAnalytics {
            instantaneous_short_rate_bps: nan,
            quadratic_zero_yield_bps: nan,
            state_dependent_yield_vol_bps: nan,
            quadratic_convexity_drag_bps: nan,
        };
    }
    let root = 10_f64.sqrt();
    let (u, du, drag_u) = quadratic_mode((x * 3. + y) / root, 0.16 / root, p * 1.05, k, t);
    let (v, dv, drag_v) = quadratic_mode((y * 3. - x) / root, 0.03 / root, p * 0.55, k, t);
    let short = a + x * 0.045 + y * 0.025 + p * (x * x + y * y * 0.6 + x * y * 0.3);
    AhnDittmarGallantQuadraticTermStructureAnalytics {
        instantaneous_short_rate_bps: short * 10_000.,
        quadratic_zero_yield_bps: (a + u + v) * 10_000.,
        state_dependent_yield_vol_bps: ql_math::scaled_math::hypot(du, dv) * 1400.,
        quadratic_convexity_drag_bps: (drag_u + drag_v) * 10_000.,
    }
}

/// Survey-anchored short-rate path with annual decimal rates and a
/// nonnegative exponential gap decay per year.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrumpEusepiMoenchSurveyAnchoredTermStructureConfig<T: Real> {
    /// Survey-anchored long-run trend inflation endpoint `\pi_t^*` (Blue Chip / SPF 5-to-10Y).
    pub survey_long_run_inflation_endpoint: T,
    /// Survey-anchored long-run equilibrium real short rate `r_t^*`.
    pub survey_long_run_real_rate_endpoint: T,
    /// Cyclical short-rate output gap deviation `\tilde{r}_t = r_t - (r_t^* + \pi_t^*)`.
    pub cyclical_short_rate_gap: T,
    /// Cyclical mean-reversion speed `\kappa_c ≥ 0` of short-rate expectations toward `r_t^* + \pi_t^*`.
    pub cyclical_gap_mean_reversion: T,
    /// Retained survey dispersion. This does not identify a bond risk price.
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

/// [Crump, Eusepi and Moench, eq. A.1](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr775.pdf)
/// identifies a term premium by subtracting expected average short rates from
/// an observed yield. This configuration supplies no yields, so fitted yields
/// and all term premiums are NaN.
#[inline]
pub fn evaluate_crump_eusepi_moench_survey_anchored_term_structure<T: Real>(
    cfg: &CrumpEusepiMoenchSurveyAnchoredTermStructureConfig<T>,
) -> CrumpEusepiMoenchSurveyAnchoredTermStructureReport<T> {
    let endpoint = cfg.survey_long_run_real_rate_endpoint + cfg.survey_long_run_inflation_endpoint;
    let k = nonnegative(cfg.cyclical_gap_mean_reversion);
    let nan = T::from_f64(f64::NAN);
    let profile = [2., 5., 7., 10.].map(|years| {
        let t = T::from_f64(years);
        CrumpEusepiMoenchTenorPoint {
            maturity_years: t,
            subjective_expected_short_rate_path: endpoint
                + cfg.cyclical_short_rate_gap * decay_ratio(k * t),
            survey_anchored_term_premium: nan,
            fitted_nominal_yield: nan,
        }
    });
    CrumpEusepiMoenchSurveyAnchoredTermStructureReport {
        nominal_long_run_endpoint: endpoint,
        ten_year_subjective_rate_expectation: profile[3].subjective_expected_short_rate_path,
        ten_year_survey_term_premium: nan,
        five_by_five_forward_term_premium: nan,
        tenor_profile: profile,
    }
}

/// Quarterly shock scales in decimals. Defaults follow the US estimates in Table 4.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalShaliastovichBondUncertaintyConfig<T: Real> {
    /// Innovation standard deviation of expected quarterly consumption growth.
    pub real_growth_uncertainty_vol: T,
    /// Innovation standard deviation of expected quarterly inflation.
    pub inflation_uncertainty_vol: T,
    /// Magnitude of the negative spillover from expected inflation to expected growth.
    pub inflation_real_growth_loading: T,
    /// Epstein–Zin relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion: T,
    /// Intertemporal elasticity of substitution $\psi > 1$.
    pub elasticity_of_intertemporal_substitution: T,
}

impl Default for BansalShaliastovichBondUncertaintyConfig<f64> {
    fn default() -> Self {
        Self {
            real_growth_uncertainty_vol: 0.00109,
            inflation_uncertainty_vol: 0.00111,
            inflation_real_growth_loading: 0.047,
            relative_risk_aversion: 20.90,
            elasticity_of_intertemporal_substitution: 1.81,
        }
    }
}

/// Output report for [`evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalShaliastovichBondUncertaintyReport<T: Real> {
    /// Annualized real short-rate contribution from growth uncertainty.
    pub real_uncertainty_yield_depression: T,
    /// Annualized nominal ten-year bond premium, in decimal units.
    pub ten_year_nominal_bond_risk_premium: T,
    /// Annualized real ten-year bond premium, in decimal units.
    pub ten_year_real_bond_risk_premium: T,
    /// Inflation uncertainty share of total nominal bond risk premium variance.
    pub inflation_uncertainty_premium_share: T,
    /// Implied Campbell–Shiller 5-year yield spread predictability slope $\beta_{CS}$.
    pub campbell_shiller_predictability_slope: T,
    /// Nominal bond excess return premium curve across maturities `[2Y, 5Y, 10Y, 20Y]`.
    pub maturity_nominal_bond_premia: [T; 4],
}

// Constant conditional variances in (A7–A8) remove volatility-of-volatility.
// The residual increases strictly on (0,1] for γ,ψ ≥ 1.
fn consumption_ratio_residual<T: Real>(k: T, base: T, penalty: T, sx: T, sp: T) -> (T, T) {
    let a = T::one() - k * 0.810;
    let b = T::one() - k * 0.988;
    let u = sx * k / a;
    let v = sp * k / a * k / b;
    let s = u * u + v * v;
    (
        k.ln() - base + penalty * s * 0.5,
        (T::one() + penalty * (s / a + v * v / b)) / k,
    )
}

/// [Bansal and Shaliastovich, Table 4, eqs. 24, 29 and A7–A13](https://people.duke.edu/~rb7/bio/eh_lrr.pdf.pdf#page=22).
/// Hold the supplied quarterly forecast shock variances fixed. Report the
/// annualized one-quarter covariance premium on bonds of each initial tenor.
/// No volatility history is supplied for a variance share or a predictive
/// regression, so both statistics are NaN.
pub fn evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia<T: Real>(
    cfg: &BansalShaliastovichBondUncertaintyConfig<T>,
) -> BansalShaliastovichBondUncertaintyReport<T> {
    let sx = cfg.real_growth_uncertainty_vol;
    let sp = cfg.inflation_uncertainty_vol;
    let spill = cfg.inflation_real_growth_loading;
    let gamma = cfg.relative_risk_aversion;
    let psi = cfg.elasticity_of_intertemporal_substitution;
    let nan = T::from_f64(f64::NAN);
    let invalid = BansalShaliastovichBondUncertaintyReport {
        real_uncertainty_yield_depression: nan,
        ten_year_nominal_bond_risk_premium: nan,
        ten_year_real_bond_risk_premium: nan,
        inflation_uncertainty_premium_share: nan,
        campbell_shiller_predictability_slope: nan,
        maturity_nominal_bond_premia: [nan; 4],
    };
    if sx.val() < 0.
        || sp.val() < 0.
        || gamma.val() < 1.
        || psi.val() < 1.
        || ![sx, sp, spill, gamma, psi]
            .iter()
            .all(|z| z.all_lanes_finite())
    {
        return invalid;
    }
    let one = T::one();
    let inv = one / psi;
    let penalty = (gamma - one) * (one - inv);
    let base = (one - inv) * 0.0049 + 0.994_f64.ln() - penalty * (0.5 * 0.0046 * 0.0046);
    let cross = sp * spill;
    let Ok(root) = ql_math::brent_solve(
        |k| consumption_ratio_residual(k, base.val(), penalty.val(), sx.val(), cross.val()).0,
        f64::MIN_POSITIVE,
        1.,
        2e-15,
        128,
    ) else {
        return invalid;
    };
    let mut k = T::from_f64(root);
    for _ in 0..T::newton_lift_steps() {
        let (residual, slope) = consumption_ratio_residual(k, base, penalty, sx, cross);
        k -= residual / slope;
    }
    let exposure = k / (one - k * 0.810);
    let price_g = (gamma - inv) * exposure;
    let price_pi = -price_g * spill * k / (one - k * 0.988);
    // Sum quarterly state loadings through n−1. The lower-left entry
    // of the geometric sum of the transposed transition is a divided difference.
    let premiums = [2, 5, 10, 20].map(|years| {
        let n = 4 * years - 1;
        let g = (1. - 0.810_f64.powi(n)) / (1. - 0.810);
        let p = (1. - 0.988_f64.powi(n)) / (1. - 0.988);
        let real_pi = -spill * inv * ((p - g) / (0.988 - 0.810));
        let real = (inv * g * price_g * sx * sx + real_pi * price_pi * sp * sp) * (-4.);
        (real, real - price_pi * sp * sp * (4. * p))
    });
    let growth = sx * exposure;
    BansalShaliastovichBondUncertaintyReport {
        real_uncertainty_yield_depression: (gamma - inv) * (one - inv) * growth * growth * (-2.),
        ten_year_nominal_bond_risk_premium: premiums[2].1,
        ten_year_real_bond_risk_premium: premiums[2].0,
        maturity_nominal_bond_premia: premiums.map(|z| z.1),
        ..invalid
    }
}

/// Bond age and funding spread scenario using an annual decay speed.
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

/// Use exponential age decay as in [Fontaine and Garcia, eq. 4](https://www.bankofcanada.ca/wp-content/uploads/2010/09/fontaine.pdf#page=10).
/// The scenario quotes a spread in bp relative to a new issue. The aged level
/// is 4.5 bp per factor unit scaled by 1 + 0.65 times shadow cost, plus 38%
/// of repo specialness. Price premiums need cashflows and discount factors.
/// Return predictions and R² need a history. All three are NaN here.
#[inline]
pub fn evaluate_fontaine_garcia_bond_liquidity_funding_factor<T: Real>(
    cfg: &FontaineGarciaBondLiquidityConfig<T>,
) -> FontaineGarciaBondLiquidityReport<T> {
    let k = nonnegative(cfg.age_liquidity_decay_rate);
    let level = cfg.funding_liquidity_factor
        * 4.5
        * (T::one() + cfg.intermediary_funding_shadow_cost * 0.65)
        + cfg.repo_specialness_bps * 0.38;
    let spread = |a: T| -level * (-k * a).exp_m1();
    let nan = T::from_f64(f64::NAN);
    FontaineGarciaBondLiquidityReport {
        off_the_run_yield_spread_bps: spread(nonnegative(cfg.bond_age_years)),
        liquidity_adjusted_bond_risk_premium_bps: nan,
        on_the_run_price_premium_pct: nan,
        excess_return_predictability_r2_gain: nan,
        age_profile_yield_spreads_bps: [0.25, 1., 2.5, 5.].map(|a| spread(T::from_f64(a))),
    }
}

/// Monthly policy impulse with annual decimal rates and gaps.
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

/// Use [Hördahl, Tristani and Vestin, eq. 3 and Table 1](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp405.pdf#page=51)
/// with a 1.8% real anchor, target inflation and a one-month gap impulse.
/// Proxy expected inflation with the supplied observation. Risk prices and
/// innovations are missing, so the nominal yield and premium are NaN.
#[inline]
pub fn evaluate_hordahl_tristani_vestin_macro_term_structure<T: Real>(
    cfg: &HordahlTristaniVestinMacroTermStructureConfig<T>,
) -> HordahlTristaniVestinMacroTermStructureReport<T> {
    let rho = unit_fraction(cfg.policy_inertia_rho);
    let anchor = cfg.central_bank_inflation_target + 0.018;
    let gap = (T::one() - rho) * (cfg.realized_inflation_gap * 2.087 + cfg.output_gap * 1.243);
    let b = policy_average(rho, nonnegative(cfg.bond_maturity_years) * 12.);
    HordahlTristaniVestinMacroTermStructureReport {
        systematic_short_rate: anchor + gap,
        expectations_component_yield: anchor + gap * b,
        macro_affine_term_premium_bps: T::from_f64(f64::NAN),
        nominal_zero_yield: T::from_f64(f64::NAN),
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
    /// One-month-ahead yield contribution from the lagged CU gap via the slope factor (bps).
    pub macro_tightening_slope_impulse_bps: S,
    /// Model-implied macro-augmented zero-coupon yield $y^{\text{DRA}}(\tau)$ (in bps).
    pub dra_macro_implied_yield_bps: S,
}

/// [Diebold, Rudebusch and Aruoba](https://www.econstor.eu/bitstream/10419/72638/1/03_31.pdf#page=28).
/// Use the yields-only decay estimate of 0.077 per month. Capacity utilization
/// affects the next slope through Table 3, holding the other VAR inputs fixed.
#[inline]
pub fn evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor<S: Real>(
    cfg: &DieboldRudebuschAruobaMacroYieldSpec<S>,
) -> DieboldRudebuschAruobaMacroYieldReport<S> {
    let t = cfg.maturity_years;
    let z = if t.val() >= 0. && t.all_lanes_finite() {
        t * (12. * 0.077)
    } else {
        S::from_f64(f64::NAN)
    };
    let slope = decay_ratio(z);
    let curve = ns_curvature_loading(z, slope, (-z).exp());
    let y = cfg.latent_level_factor_l
        + cfg.latent_slope_factor_s * slope
        + cfg.latent_curvature_factor_c * curve;
    DieboldRudebuschAruobaMacroYieldReport {
        nelson_siegel_slope_loading: slope,
        nelson_siegel_curvature_loading: curve,
        macro_tightening_slope_impulse_bps: cfg.macro_capacity_utilization_gap * slope * 300.,
        dra_macro_implied_yield_bps: y * 10000.,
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

/// [Joslin, Le and Singleton, §2.5](https://faculty.marshall.usc.edu/Scott-Joslin/papers/JLS.pdf#page=7).
/// Only pricing factors enter the current yield. Keep the scenario's −0.45
/// slope normalization. A one-year excess return and expected five-year
/// short-rate path need physical transitions and innovations and are NaN.
#[inline]
pub fn evaluate_joslin_le_singleton_macro_canonical_yield<S: Real>(
    cfg: &JoslinLeSingletonMacroYieldSpec<S>,
) -> JoslinLeSingletonMacroYieldReport<S> {
    let load = decay_ratio(nonnegative(cfg.risk_neutral_decay_kappa_q) * 5.);
    let y = (cfg.canonical_level_factor_p1 - load * cfg.canonical_slope_factor_p2 * 0.45) * 10_000.;
    JoslinLeSingletonMacroYieldReport {
        spanned_risk_neutral_yield_bps: y,
        macro_unspanned_risk_premium_bps: S::from_f64(f64::NAN),
        physical_expected_short_rate_bps: S::from_f64(f64::NAN),
        total_macro_canonical_yield_bps: y,
    }
}

// Conditional state X' = F X + drift + shock Z and rate loading r = g·X.
// One discount step on a negative log bond price a + b·X replaces
// b by g + Fᵀb and adds drift·b − bᵀ covariance b / 2 to a.
// The fractional final period holds its short rate. At integer tenors
// an active time follows the right derivative.
fn policy_loadings<S: Real>(
    periods: S,
    mut g: [S; 2],
    mut f: [[S; 2]; 2],
    mut drift: [S; 2],
    shock: [S; 2],
) -> (S, [S; 2]) {
    use std::array::from_fn;
    let mut count = periods.val().floor();
    if count < 1. {
        return (S::zero(), g);
    }
    let dot = |a: [S; 2], b: [S; 2]| a[0].mul_add(b[0], a[1] * b[1]);
    let mut cov = shock.map(|u| shock.map(|v| u * v));
    let mut constant = S::zero();
    let mut price = (S::zero(), g.map(|v| v * (periods - count)));
    while count >= 1. {
        let apply = |(a, b): (S, [S; 2])| {
            let cb = cov.map(|row| dot(row, b));
            let amount = a + constant + dot(drift, b) - dot(b, cb) * 0.5;
            let response = from_fn(|j| g[j] + dot([f[0][j], f[1][j]], b));
            (amount, response)
        };
        if count % 2. == 1. {
            price = apply(price);
        }
        count = (count * 0.5).floor();
        if count == 0. {
            break;
        }
        // Compose two identical blocks, keeping work logarithmic in tenor.
        let next = apply((constant, g));
        let centered = from_fn(|j| drift[j] - dot(cov[j], g));
        drift = from_fn(|i| drift[i] + dot(f[i], centered));
        let fc = f.map(|row| cov.map(|col| dot(row, col)));
        cov = from_fn(|i| from_fn(|j| cov[i][j] + dot(fc[i], f[j])));
        f = f.map(|row| from_fn(|j| dot(row, [f[0][j], f[1][j]])));
        (constant, g) = next;
    }
    (price.0 / periods, price.1.map(|v| v / periods))
}

/// Monthly level and slope scenario. The level is the neutral nominal rate,
/// including its intercept. Rates and gaps are annualized decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RudebuschWuMacroTaylorYieldSpec<S> {
    pub perceived_inflation_target_level: S,
    pub inflation_gap_deviation: S,
    pub macroeconomic_output_gap: S,
    /// Monthly partial adjustment weight on the lagged slope.
    pub policy_rate_smoothing_rho: S,
    /// Price of one monthly shock per unit of annual decimal slope.
    pub cyclical_risk_price_lambda: S,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RudebuschWuMacroTaylorYieldReport<S> {
    pub cyclical_policy_slope_bps: S,
    /// Level plus slope in basis points.
    pub implied_policy_short_rate_bps: S,
    /// Yield less the expected average short rate.
    pub macro_taylor_term_premium_bps: S,
    pub equilibrium_ten_year_yield_bps: S,
}

/// A one-time gap shock starting from zero slope and policy residual.
/// Hold the level fixed and let the residual follow an AR(1). The feedback
/// coefficients, residual persistence and shock size come from
/// [Rudebusch and Wu, Table 2](https://glennrudebusch.com/wp-content/uploads/2008_EJ_Rudebusch-Wu_A-Macro-Finance-Model-of-the-Term-Structure-Monetary-Policy-and-the-Economy.pdf#page=12).
/// The pricing kernel tilts the monthly innovation mean by −λ times slope.
pub fn evaluate_rudebusch_wu_macro_taylor_yield_curve<S: Real>(
    cfg: &RudebuschWuMacroTaylorYieldSpec<S>,
) -> RudebuschWuMacroTaylorYieldReport<S> {
    let level = cfg.perceived_inflation_target_level;
    let pi = cfg.inflation_gap_deviation;
    let gap = cfg.macroeconomic_output_gap;
    let rho = cfg.policy_rate_smoothing_rho;
    let lambda = cfg.cyclical_risk_price_lambda;
    if !(0. ..=1.).contains(&rho.val())
        || ![level, pi, gap, rho, lambda]
            .iter()
            .all(|v| v.all_lanes_finite())
    {
        let nan = S::from_f64(f64::NAN);
        return RudebuschWuMacroTaylorYieldReport {
            cyclical_policy_slope_bps: nan,
            implied_policy_short_rate_bps: nan,
            macro_taylor_term_premium_bps: nan,
            equilibrium_ten_year_yield_bps: nan,
        };
    }
    let slope = S::sum_products(&[
        (ql_ad::ScaledJetCoeff::from_f64(1.253), [pi, S::one() - rho]),
        (ql_ad::ScaledJetCoeff::from_f64(0.2), [gap, S::one() - rho]),
    ]);
    let innovation = S::from_f64(0.00559);
    let residual = S::from_f64(0.975);
    let tilt = innovation * lambda;
    let months = S::from_f64(120.);
    let (constant, loading) = policy_loadings(
        months,
        [S::from_f64(1. / 12.), S::zero()],
        [[rho - tilt, residual], [-tilt, residual]],
        [S::zero(); 2],
        [innovation; 2],
    );
    let physical = crate::basis_and_ois::macro_loading(rho, S::zero(), months).0;
    let premium = constant * 12. + (loading[0] * 12. - physical) * slope;
    RudebuschWuMacroTaylorYieldReport {
        cyclical_policy_slope_bps: slope * 10_000.,
        implied_policy_short_rate_bps: (level + slope) * 10_000.,
        macro_taylor_term_premium_bps: premium * 10_000.,
        equilibrium_ten_year_yield_bps: (level + (constant + loading[0] * slope) * 12.) * 10_000.,
    }
}

/// Annual inflation forecasts with a hidden survey factor and flat real curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovMuellerSurveyInflationYieldSpec<S> {
    /// Real short interest rate factor $r_t^{\text{real}}$ (e.g. 0.015).
    pub real_short_rate_factor: S,
    /// Yield-spanned inflation expectations factor $\pi_t^{\text{yield}}$ (e.g. 0.024).
    pub yield_spanned_inflation_factor: S,
    /// Hidden survey-only inflation expectations factor $h_t^{\text{surv}}$ (e.g. 0.008).
    pub hidden_survey_inflation_factor: S,
    /// Retained risk price. A separate pricing effect requires transition and covariance inputs.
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
    /// Breakeven minus subjective survey inflation (bps). Physical expectations are unavailable.
    pub inflation_risk_premium_wedge_bps: S,
    /// Equilibrium 10Y nominal zero-coupon yield $y_t^{(10)}$ (in bps).
    pub nominal_ten_year_yield_bps: S,
}

/// Exact hidden-factor limit of [Chernov and Mueller](https://wrap.warwick.ac.uk/id/eprint/93985/).
/// The spanned inflation level sets breakeven. The survey also incorporates
/// the mean of the hidden AR(1) shock over years zero through nine.
#[inline]
pub fn evaluate_chernov_mueller_hidden_survey_inflation_yield<S: Real>(
    cfg: &ChernovMuellerSurveyInflationYieldSpec<S>,
) -> ChernovMuellerSurveyInflationYieldReport<S> {
    let rho = unit_fraction(cfg.survey_inflation_persistence_rho);
    let load = crate::basis_and_ois::macro_loading(rho, S::zero(), S::from_f64(10.)).0;
    let shift = load * cfg.hidden_survey_inflation_factor * 10_000.;
    let breakeven = cfg.yield_spanned_inflation_factor * 10_000.;
    ChernovMuellerSurveyInflationYieldReport {
        survey_expected_ten_year_inflation_bps: breakeven + shift,
        risk_neutral_breakeven_inflation_bps: breakeven,
        inflation_risk_premium_wedge_bps: -shift,
        nominal_ten_year_yield_bps: cfg.real_short_rate_factor * 10_000. + breakeven,
    }
}

// ---------------------------------------------------------------------------
// Campbell, Sunderam & Viceira (2017) — Inflation Bets vs Deflation Hedges Nominal Bond Risk
// ---------------------------------------------------------------------------

/// Permanent expected inflation shocks with a flat real curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellSunderamViceiraBondRiskSpec<S> {
    /// Standardized covariance between log real SDF and expected inflation innovations.
    pub inflation_real_covariance_psi: S,
    /// Permanent inflation shock volatility `sigma_pi` (bps/yr, e.g. 65.0).
    pub permanent_inflation_vol_bps: S,
    /// Real stochastic discount factor volatility `sigma_m` (e.g. 0.42).
    pub real_sdf_volatility: S,
    /// Bond maturity horizon `n` in years (e.g. 10.0).
    pub bond_maturity_years: S,
    /// Retained persistence. There is no supplied real-rate shock volatility.
    pub real_rate_persistence: S,
}

/// Output metrics for [`evaluate_campbell_sunderam_viceira_nominal_bond_hedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellSunderamViceiraBondRiskMetrics<S> {
    /// NaN without equity exposures and variance.
    pub nominal_bond_equity_beta: S,
    /// Inflation risk premium component in 10Y nominal yield (bps).
    pub inflation_risk_premium_bps: S,
    /// Real rate term premium component in 10Y nominal yield (bps).
    pub real_term_premium_bps: S,
    /// Total convexity-adjusted 10Y nominal bond term premium (bps).
    pub total_nominal_term_premium_bps: S,
}

/// [Campbell, Sunderam and Viceira](https://www.nber.org/system/files/working_papers/w14701/w14701.pdf)
/// motivate a unit root in expected inflation. In this annual scenario each
/// innovation changes subsequent one-year forecasts. Average the inflation
/// covariance and subtract half the accumulated variance per year.
#[inline]
pub fn evaluate_campbell_sunderam_viceira_nominal_bond_hedge<S: Real>(
    spec: &CampbellSunderamViceiraBondRiskSpec<S>,
) -> CampbellSunderamViceiraBondRiskMetrics<S> {
    let psi = spec.inflation_real_covariance_psi;
    let vol = nonnegative(spec.permanent_inflation_vol_bps) * 1e-4;
    let m = nonnegative(spec.real_sdf_volatility);
    let t = nonnegative(spec.bond_maturity_years);
    let nan = S::from_f64(f64::NAN);
    let (risk, total) = if t.all_lanes_finite() && psi.val().abs() <= 1. {
        let n = t.val().floor();
        if n < 1. {
            (S::zero(), S::zero())
        } else {
            // Annual innovations enter for (stub + j) years, j=0,...,n−1.
            let stub = t - n;
            let mean = (stub + (n - 1.) * 0.5) * n / t;
            let variance = (stub * (stub + n - 1.) + (n - 1.) * (2. * n - 1.) / 6.) * n / t;
            let risk = psi * vol * m * mean;
            (risk, risk - vol * vol * variance * 0.5)
        }
    } else {
        (nan, nan)
    };
    CampbellSunderamViceiraBondRiskMetrics {
        nominal_bond_equity_beta: nan,
        inflation_risk_premium_bps: risk * 10_000.,
        real_term_premium_bps: S::zero(),
        total_nominal_term_premium_bps: total * 10_000.,
    }
}

// ---------------------------------------------------------------------------
// Kozicki & Tinsley (2001) — Shifting Endpoints in the Term Structure of Interest Rates
// ---------------------------------------------------------------------------

/// Specification for the Kozicki & Tinsley (2001, *Journal of Monetary Economics*
/// 47(3), 613–652) model of shifting perceived long-run inflation target endpoints
/// and distant-horizon nominal Treasury yield sensitivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozickiTinsleyShiftingEndpointSpec<S> {
    /// Perceived long-run inflation endpoint `pi_infty` (annualized, e.g. 0.026).
    pub perceived_inflation_endpoint: S,
    /// Current short-rate gap relative to the revised endpoint (e.g. −0.008).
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
    /// Share of 10Y yield variation, NaN without endpoint and cycle histories.
    pub endpoint_variance_share: S,
}

/// [Kozicki and Tinsley](https://www.sciencedirect.com/science/article/pii/S030439320100054X)
/// shifting-endpoint scenario. The revised inflation target and assumed 1.5%
/// neutral real rate stay fixed over the projection. Yields are averages of
/// expected short rates, so the instantaneous forward is the point forecast.
pub fn evaluate_kozicki_tinsley_shifting_endpoint_term_structure<S: Real>(
    spec: &KozickiTinsleyShiftingEndpointSpec<S>,
) -> KozickiTinsleyShiftingEndpointMetrics<S> {
    let endpoint = spec.perceived_inflation_endpoint
        + 0.015
        + unit_fraction(spec.endpoint_learning_gain) * spec.recent_inflation_surprise;
    let gap = spec.cyclical_short_rate_gap;
    let k = nonnegative(spec.cyclical_mean_reversion_speed);
    let (b2, w2) = ql_math::ou_moments::mean_reverting_weights(k * 2.);
    let (b10, w10) = ql_math::ou_moments::mean_reverting_weights(k * 10.);
    let slope = if w10.val() < 0.5 { w2 - w10 } else { b10 - b2 };
    KozickiTinsleyShiftingEndpointMetrics {
        updated_nominal_endpoint_bps: endpoint * 10_000.,
        distant_10y_forward_rate_bps: (endpoint + gap * (-k * 10.).exp()) * 10_000.,
        shifting_endpoint_slope_10y_2y_bps: gap * slope * 10_000.,
        endpoint_variance_share: S::from_f64(f64::NAN),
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
    /// NaN without risk prices and dynamics for learning uncertainty.
    pub learning_uncertainty_term_premium_bps: S,
    /// Perceived 5Y-5Y forward inflation expectation (bps).
    pub perceived_5y5y_inflation_bps: S,
}

/// Annual expectations-only scenario using the forecast windows in
/// [Orphanides and Wei §5.2](https://www.federalreserve.gov/pubs/feds/2010/201001/201001pap.pdf).
/// The gain transfers part of the current shock to a 2% anchor. The residual
/// decays geometrically. Use growth as the real anchor in the ten-year
/// average. Survey dispersion alone cannot identify the uncertainty premium.
#[inline]
pub fn evaluate_orphanides_wei_evolving_macro_term_structure<S: Real>(
    spec: &OrphanidesWeiMacroLearningSpec<S>,
) -> OrphanidesWeiMacroLearningMetrics<S> {
    let rho = unit_fraction(spec.perceived_inflation_persistence);
    let gain = unit_fraction(spec.constant_gain_parameter);
    let front = crate::basis_and_ois::macro_loading(rho, S::zero(), S::from_f64(5.)).0;
    let rho2 = rho * rho;
    let back = front * rho2 * rho2 * rho;
    let baseline = (front + back) * 0.5;
    let learned = |w| gain + (S::one() - gain) * w;
    let inflation = |w| spec.current_macro_shock * learned(w) + 0.02;
    OrphanidesWeiMacroLearningMetrics {
        learning_implied_10y_yield_bps: (spec.perceived_growth_trend + inflation(baseline))
            * 10_000.,
        excess_long_yield_sensitivity_ratio: learned(baseline) / baseline,
        learning_uncertainty_term_premium_bps: S::from_f64(f64::NAN),
        perceived_5y5y_inflation_bps: inflation(back) * 10_000.,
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

// Frozen risk price, with dW_Q = dW_P + λ dt. A Gaussian zero yield
// subtracts half the integrated short-rate variance per year.
fn ou_yield_premium<T: Real>(weight: T, k: T, vol: T, t: T, lambda: T) -> T {
    use ql_ad::ScaledJetCoeff;
    let (_, shock, drift, variance) = taylor_factor(weight, k, vol, t);
    T::sum_products(&[
        (ScaledJetCoeff::from_f64(-1.), [shock, drift, lambda]),
        (ScaledJetCoeff::from_f64(-0.5), [shock, shock, variance]),
    ])
}

/// Survey policy scenario based on [Chun, T2 and eqs. 6–7](https://www.bde.es/f/webpi/SES/seminars/2007/files/sie0704.pdf).
/// Center the supplied funds forecast level on the baseline. No historical
/// regression is estimated. Inflation and output revert to
/// zero, the funds rate to the baseline. Only inflation carries shocks.
pub fn evaluate_chun_survey_monetary_policy_term_structure<S: Real>(
    spec: &ChunSurveyMonetaryYieldSpec<S>,
) -> ChunSurveyMonetaryYieldMetrics<S> {
    let t = nonnegative(spec.maturity);
    let k = nonnegative(spec.inflation_mean_reversion);
    let baseline = spec.baseline_short_rate;
    let pi = spec.survey_inflation_forecast;
    let gap = spec.survey_output_gap_forecast;
    let target = baseline + spec.taylor_inflation_weight * pi + spec.taylor_output_gap_weight * gap;
    let rho = unit_fraction(spec.policy_smoothing_inertia);
    let weight = (S::one() - rho) * spec.taylor_inflation_weight;
    let pass = weight * decay_ratio(k * t);
    let g = decay_ratio(nonnegative(spec.output_gap_mean_reversion) * t);
    let b = decay_ratio(nonnegative(spec.policy_mean_reversion) * t);
    let eh = baseline
        + pass * pi
        + (S::one() - rho) * spec.taylor_output_gap_weight * gap * g
        + rho * b * (spec.survey_fed_funds_forecast - baseline);
    let premium = ou_yield_premium(
        weight,
        k,
        spec.inflation_forecast_vol,
        t,
        spec.inflation_risk_price,
    );
    ChunSurveyMonetaryYieldMetrics {
        implied_taylor_target_rate: target,
        expectations_hypothesis_yield_bps: eh * 10_000.,
        survey_term_premium_bps: premium * 10_000.,
        fitted_bond_yield_bps: (eh + premium) * 10_000.,
        inflation_survey_pass_through: pass,
    }
}

/// Annual policy-rule scenario. Rates and gaps are decimal deviations.
/// The current output gap is a one-period impulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithTaylorPolicyRuleYieldSpec<S: Real> {
    pub current_inflation: S,
    pub current_output_gap: S,
    pub policy_inflation_response: S,
    pub policy_output_response: S,
    /// Reduction of next year's inflation per unit of current real rate.
    pub macro_transmission_sensitivity: S,
    /// Inflation persistence absent any real rate response.
    pub baseline_inflation_persistence: S,
    /// State-dependent price coefficient γ₁ in equation 7.
    pub inflation_risk_price: S,
    pub inflation_shock_vol: S,
    pub maturity_years: S,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmithTaylorPolicyRuleYieldMetrics<S: Real> {
    /// One minus the physical annual inflation persistence.
    pub endogenous_inflation_decay_rate: S,
    /// Partial derivatives of decimal yield with respect to the states.
    pub yield_inflation_slope_loading: S,
    pub yield_output_gap_slope_loading: S,
    /// Continuously compounded zero yield in basis points.
    pub policy_rule_bond_yield_bps: S,
}

/// Extends [Smith and Taylor, equations 3–11](https://web.stanford.edu/~johntayl/Onlinepaperscombinedbyyear/2009/The_Term_Structure_of_Policy_Rule.pdf#page=3)
/// with the supplied baseline persistence and today's output gap in the
/// policy rule. Inflation next year is ρ₀π − α(r−π) plus an innovation.
/// The pricing kernel adds σγ₁ to persistence. There is no constant risk
/// price or neutral-rate intercept.
pub fn evaluate_smith_taylor_policy_rule_term_structure<S: Real>(
    spec: &SmithTaylorPolicyRuleYieldSpec<S>,
) -> SmithTaylorPolicyRuleYieldMetrics<S> {
    let pi = spec.current_inflation;
    let gap = spec.current_output_gap;
    let g = spec.policy_inflation_response;
    let y = spec.policy_output_response;
    let a = spec.macro_transmission_sensitivity;
    let rho = spec.baseline_inflation_persistence;
    let lambda = spec.inflation_risk_price;
    let sigma = spec.inflation_shock_vol;
    let t = spec.maturity_years;
    if !(0. ..=1.).contains(&rho.val())
        || t.val() < 0.
        || sigma.val() < 0.
        || a.val() < 0.
        || ![pi, gap, g, y, a, rho, lambda, sigma, t]
            .iter()
            .all(|v| v.all_lanes_finite())
    {
        let nan = S::from_f64(f64::NAN);
        return SmithTaylorPolicyRuleYieldMetrics {
            endogenous_inflation_decay_rate: nan,
            yield_inflation_slope_loading: nan,
            yield_output_gap_slope_loading: nan,
            policy_rule_bond_yield_bps: nan,
        };
    }
    let response = a * (g - 1.);
    let pricing = rho - response + sigma * lambda;
    let zero = S::zero();
    let (constant, [b_pi, b_y]) = policy_loadings(
        t,
        [g, y],
        [[pricing, -a * y], [zero, zero]],
        [zero; 2],
        [sigma, zero],
    );
    let bp = ql_ad::ScaledJetCoeff::from_f64(10_000.);
    SmithTaylorPolicyRuleYieldMetrics {
        endogenous_inflation_decay_rate: S::one() - rho + response,
        yield_inflation_slope_loading: b_pi,
        yield_output_gap_slope_loading: b_y,
        policy_rule_bond_yield_bps: S::sum_products(&[
            (bp, [constant, S::one()]),
            (bp, [b_pi, pi]),
            (bp, [b_y, gap]),
        ]),
    }
}

/// Smoothed annual nominal policy rate with a fixed real rate and one
/// Gaussian expected-inflation factor. Quote rates as annual decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GallmeyerHollifieldZinRuleSpec<S: Real> {
    pub real_short_rate: S,
    pub expected_inflation: S,
    /// Weight on last year's nominal policy rate.
    pub interest_rate_smoothing: S,
    pub inflation_reaction_coeff: S,
    /// Retained for compatibility. The fixed real rate has no innovations.
    pub real_rate_risk_price: S,
    /// Signed price λ per unit of the inflation innovation.
    pub inflation_risk_price: S,
    pub inflation_volatility: S,
    pub maturity_years: S,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GallmeyerHollifieldZinRuleMetrics<S: Real> {
    /// Nominal policy rate after smoothing.
    pub equilibrium_nominal_short_rate: S,
    /// Supplied annual persistence. Structural persistence is unidentified.
    pub endogenous_inflation_persistence: S,
    /// Zero yield minus expected average policy rate.
    pub nominal_term_premium_bps: S,
    pub nominal_zero_yield_bps: S,
}

impl<S: Real> GallmeyerHollifieldZinRuleSpec<S> {
    fn valid(&self) -> bool {
        (0. ..=1.).contains(&self.interest_rate_smoothing.val())
            && self.inflation_volatility.val() >= 0.
            && self.maturity_years.val() >= 0.
            && [
                self.real_short_rate,
                self.expected_inflation,
                self.interest_rate_smoothing,
                self.inflation_reaction_coeff,
                self.real_rate_risk_price,
                self.inflation_risk_price,
                self.inflation_volatility,
                self.maturity_years,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
    }
}

/// Apply the [Gallmeyer, Hollifield and Zin §3.3](https://red-files-public.s3.amazonaws.com/meetpapers/2005/paper_676.pdf#page=15)
/// affine pricing recursion. Annual inflation follows a zero-intercept AR(1).
/// The policy rate moves partway from last year's rate to r + τπ. Under
/// pricing, the inflation innovation mean shifts by −σ²λ. The structural
/// model's preference and production parameters are unavailable.
pub fn try_evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure<S: Real>(
    spec: &GallmeyerHollifieldZinRuleSpec<S>,
    previous_nominal_rate: S,
    inflation_persistence: S,
) -> Result<GallmeyerHollifieldZinRuleMetrics<S>, PolicyYieldError> {
    if !spec.valid()
        || !previous_nominal_rate.all_lanes_finite()
        || !inflation_persistence.all_lanes_finite()
        || !(0. ..=1.).contains(&inflation_persistence.val())
    {
        return Err(PolicyYieldError::InvalidInput);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let r = spec.real_short_rate;
        let pi = spec.expected_inflation;
        let rho = spec.interest_rate_smoothing;
        let g = (S::one() - rho) * spec.inflation_reaction_coeff;
        let phi = inflation_persistence;
        let sigma = spec.inflation_volatility;
        // Preserve the prior rate at full smoothing even if it is tiny
        // compared with the real rate.
        let rate = |b_pi, b_rate, premium, units| {
            let w = ql_ad::ScaledJetCoeff::from_f64(units);
            let one = S::one();
            S::sum_products(&[
                (w, [r, one, one]),
                (-w, [r, rho, b_rate]),
                (w, [previous_nominal_rate, rho, b_rate]),
                (w, [g, pi, b_rate]),
                (w, [b_pi, pi, one]),
                (w, [premium, one, one]),
            ])
        };
        let short = rate(S::zero(), S::one(), S::zero(), 1.);
        // States are expected inflation and the policy rate minus r.
        let shock = [sigma, sigma * g];
        let drift = shock.map(|v| {
            S::sum_products(&[(
                ql_ad::ScaledJetCoeff::from_f64(-1.),
                [v, sigma, spec.inflation_risk_price],
            )])
        });
        let (premium, [b_pi, b_rate]) = policy_loadings(
            spec.maturity_years,
            [S::zero(), S::one()],
            [[phi, S::zero()], [g * phi, rho]],
            drift,
            shock,
        );
        let premium_bps = premium * 10_000.;
        let yield_bps = rate(b_pi, b_rate, premium, 10_000.);
        if ![short, premium_bps, yield_bps]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(PolicyYieldError::NonFiniteResult);
        }
        Ok(GallmeyerHollifieldZinRuleMetrics {
            equilibrium_nominal_short_rate: short,
            endogenous_inflation_persistence: phi,
            nominal_term_premium_bps: premium_bps,
            nominal_zero_yield_bps: yield_bps,
        })
    })
}

/// Without the lagged rate or inflation persistence, unavailable fields
/// are NaN. Through two annual periods the premium is identified because
/// only one innovation enters the discount factor.
pub fn evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure<S: Real>(
    spec: &GallmeyerHollifieldZinRuleSpec<S>,
) -> GallmeyerHollifieldZinRuleMetrics<S> {
    let nan = S::from_f64(f64::NAN);
    let mut report = GallmeyerHollifieldZinRuleMetrics {
        equilibrium_nominal_short_rate: nan,
        endogenous_inflation_persistence: nan,
        nominal_term_premium_bps: nan,
        nominal_zero_yield_bps: nan,
    };
    if !spec.valid() {
        return report;
    }
    let t = spec.maturity_years;
    let rho = spec.interest_rate_smoothing;
    let g = (S::one() - rho) * spec.inflation_reaction_coeff;
    let sigma = spec.inflation_volatility;
    let premium = if t.val() < 1. {
        S::zero()
    } else if t.val() <= 2. {
        let v = (t - 1.) * g * sigma;
        -v * (sigma * spec.inflation_risk_price + v * 0.5) / t
    } else {
        unidentified_product(g * sigma * sigma)
    };
    let base = spec.real_short_rate + unidentified_product(rho);
    let state = g * spec.expected_inflation;
    let short = base + state;
    let mean = if t.val() <= 1. {
        short
    } else {
        base + unidentified_product(state)
    };
    report.equilibrium_nominal_short_rate = short;
    report.nominal_term_premium_bps = premium * 10_000.;
    report.nominal_zero_yield_bps = (mean + premium) * 10_000.;
    report
}

// Multiplying an unknown input by zero identifies the level, but leaves
// the slope with respect to the multiplier unknown.
fn unidentified_product<S: Real>(scale: S) -> S {
    if scale.val() == 0. {
        S::lift_jet2_fn(
            &[scale],
            0.,
            |_| ql_ad::ScaledJetCoeff::from_f64(f64::NAN),
            |_, _| ql_ad::ScaledJetCoeff::ZERO,
        )
    } else {
        S::from_f64(f64::NAN)
    }
}

/// Reduced one-factor policy-rate scenario with macroeconomic risk prices.
/// Rates and gaps are annual decimals. Reversion and volatility may be zero.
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

/// [Ireland, eqs. 8–11](https://www.nber.org/system/files/working_papers/w21576/w21576.pdf)
/// motivates an affine price of risk. Freeze the illustrative price
/// 0.35 − λx output_gap + 12 inflation_gap until maturity. Under the nominal
/// pricing kernel the short-rate drift shifts by −σλ.
pub fn evaluate_ireland_macro_no_arbitrage_term_structure<S: Real>(
    spec: &IrelandMacroTermStructureSpec<S>,
) -> IrelandMacroTermStructureMetrics<S> {
    let t = nonnegative(spec.maturity_years);
    let k = nonnegative(spec.policy_mean_reversion);
    let eh = ql_math::ou_moments::mean_reverting_average(
        spec.current_policy_rate,
        spec.steady_state_short_rate,
        k * t,
    );
    let lambda =
        spec.inflation_gap * 12. + 0.35 - spec.output_gap_risk_price_slope * spec.output_gap;
    let premium = ou_yield_premium(S::one(), k, spec.short_rate_volatility, t, lambda);
    IrelandMacroTermStructureMetrics {
        expectations_hypothesis_yield_bps: eh * 10_000.,
        countercyclical_macro_risk_price: lambda,
        macro_bond_term_premium_bps: premium * 10_000.,
        nominal_bond_yield_bps: (eh + premium) * 10_000.,
    }
}

/// Annual iid log consumption and log inflation innovations with fixed local risk aversion.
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
    /// Retained speed. A dynamic curvature model would also need a target and shock parameters.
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

/// Frozen-curvature benchmark from [Bekaert, Engstrom and Grenadier, eqs. 31–34](https://business.columbia.edu/sites/default/files-efs/pubfiles/4879/Bekaert_stock_and_bond_returns.pdf#page=16).
/// The log discount rate is 1.5%. Use the current risk aversion in the
/// consumption kernel and include inflation covariance and Gaussian convexity.
/// Without changes in preferences, the real curve is flat.
#[inline]
pub fn evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure<S: Real>(
    spec: &BekaertEngstromGrenadierTermSpec<S>,
) -> BekaertEngstromGrenadierTermMetrics<S> {
    let q = nonnegative(spec.investor_risk_aversion_state);
    let vol = q * nonnegative(spec.consumption_volatility);
    let inflation = nonnegative(spec.inflation_volatility);
    let rho = spec.consumption_inflation_corr;
    let real = q * spec.real_consumption_growth + 0.015 - vol * vol * 0.5;
    let irp = if rho.val().abs() <= 1. {
        -rho * vol * inflation
    } else {
        S::from_f64(f64::NAN)
    };
    let y = if nonnegative(spec.maturity_years).val().is_finite() {
        real + spec.expected_inflation + irp - inflation * inflation * 0.5
    } else {
        S::from_f64(f64::NAN)
    };
    BekaertEngstromGrenadierTermMetrics {
        real_short_rate_bps: real * 10_000.,
        moody_investor_real_term_premium_bps: S::zero(),
        inflation_risk_premium_bps: irp * 10_000.,
        nominal_bond_yield_bps: y * 10_000.,
    }
}

/// Quarterly short-rate projection with two persistence estimates.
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

/// [Jardet, Monfort and Pegoraro](https://www.bankofcanada.ca/wp-content/uploads/2010/09/pegoraro2.pdf)
/// motivate combining persistence estimates. Here the short rate reverts to
/// the current rate plus the observed spread. Without an innovation scale,
/// the price of risk alone gives neither a premium nor a fitted yield.
/// Both fields are NaN.
#[inline]
pub fn evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure<S: Real>(
    spec: &JardetMonfortPegoraroTermStructureSpec<S>,
) -> JardetMonfortPegoraroTermStructureMetrics<S> {
    let w = unit_fraction(spec.near_cointegration_weight);
    let root = unit_fraction(spec.stationary_persistence);
    let rho = w * root + (S::one() - w) * 0.992;
    let b = policy_average(rho, nonnegative(spec.maturity_years) * 4.);
    JardetMonfortPegoraroTermStructureMetrics {
        effective_persistence: rho,
        expected_average_short_rate: spec.short_rate_level
            + (S::one() - b) * spec.long_short_spread,
        near_cointegrated_term_premium: S::from_f64(f64::NAN),
        fitted_bond_yield: S::from_f64(f64::NAN),
    }
}

/// Two fixed short rates, a filtered stress probability and an annual
/// regime redraw intensity. The continuous state in [Bansal and Zhou,
/// eqs. 3–4](https://people.duke.edu/~rb7/RS_bansal_hao_JF.pdf) is absent.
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
    /// Risk-neutral stress probability at future redraws.
    pub risk_neutral_stress_probability: S,
    /// Regime-switching yield term premium (in basis points).
    pub regime_shift_term_premium_bps: S,
    /// Equilibrium regime-switching zero-coupon bond yield $y_t(\tau)$ (annualized decimal).
    pub regime_switching_bond_yield: S,
}

// Divide the two-state bond price by the discount at today's composite
// rate. The resulting P satisfies P'' + a P' + g P = 0, P(0)=1, P'(0)=0.
fn regime_premium<S: Real>(a: S, g: S, discriminant: S, t: S) -> S {
    let at = a * t;
    let gt = g * t;
    if at.val().abs() + (gt.val() * t.val()).abs() <= 0.5 {
        // Series for (1−P)/(g t²) keeps a live short-end slope and curvature.
        let mut u = S::from_f64(0.5);
        let mut v = -at / 6.;
        let mut sum = u + v;
        for i in 4..=20 {
            let n = i as f64;
            (u, v) = (v, -(at * v + gt * t * u / (n - 1.)) / n);
            sum += v;
        }
        let v = gt * sum;
        return v * log_ratio(-v * t);
    }
    let spread = discriminant.sqrt();
    let h = if a.val() > 0. {
        g * 2. / (a + spread)
    } else {
        (a - spread) * 0.5
    };
    let load = decay_ratio(spread * t);
    if h.val() * t.val() * load.val() < -0.5 {
        // Keep the rare lower-rate regime's small positive weight.
        let residual = (g / h - h * (-spread * t).exp()) / spread;
        h - residual.ln() / t
    } else {
        h * (S::one() - load * log_ratio(h * t * load))
    }
}

/// Redraw the regime at speed κ, using physical stress probability p or
/// pricing odds tilted by 1+λ. The initial weights remain (1−p,p).
/// Discount with the two-state generator less the diagonal of short rates
/// ([Vachon and MacKay, Prop. 4.1](https://arxiv.org/pdf/2403.06303#page=10)).
pub fn evaluate_bansal_zhou_regime_switching_term_structure<S: Real>(
    spec: &BansalZhouRegimeTermStructureSpec<S>,
) -> BansalZhouRegimeTermStructureMetrics<S> {
    let p = unit_fraction(spec.stress_regime_probability);
    let lambda = nonnegative(spec.regime_shift_risk_price);
    let k = nonnegative(spec.factor_mean_reversion);
    let t = nonnegative(spec.maturity_years);
    let delta = spec.stress_regime_short_rate - spec.normal_regime_short_rate;
    let current = spec.normal_regime_short_rate + p * delta;
    let one = S::one();
    let tilt = lambda / (one + p * lambda);
    let shift = p * (one - p) * tilt;
    let a = k + (one - p * 2.) * delta;
    let g = p * (one - p) * delta * (k * tilt - delta);
    let premium = if (p.val() == 0. || p.val() == 1.) && !p.has_nonzero_derivative_lanes() {
        S::zero()
    } else {
        let disc = if delta.val() >= 0. {
            (k - delta) * (k - delta) + k * delta * ((one - p) / (one + p * lambda)) * 4.
        } else {
            (k + delta) * (k + delta) - k * delta * (p + shift) * 4.
        };
        regime_premium(a, g, disc, t)
    };
    BansalZhouRegimeTermStructureMetrics {
        composite_short_rate: current,
        risk_neutral_stress_probability: p + shift,
        regime_shift_term_premium_bps: premium * 10_000.,
        regime_switching_bond_yield: current + premium,
    }
}

/// Local external-habit curvature with a monetary uncertainty diagnostic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuraschiJiltsovMonetaryHabitSpec<S: Real> {
    /// Real short rate $r_{\text{real}} > 0$ (annualized decimal, e.g., `0.022`).
    pub real_short_rate: S,
    /// Expected monetary inflation rate $\pi_t > 0$ (annualized decimal, e.g., `0.028`).
    pub expected_inflation_rate: S,
    /// Fraction of consumption above external habit, in (0,1].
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

/// Use [external-habit local risk aversion](https://static1.squarespace.com/static/5e6033a4ea02d801f37e15bb/t/5edea6e1aac2da777106446d/1591650018682/campbell_cochrane_habit_nber.pdf#page=7)
/// with fixed curvature 2. Pricing [Buraschi and Jiltsov](https://www.sciencedirect.com/science/article/pii/S0304405X04001333)
/// monetary risk requires consumption and policy dynamics. The premium, departure
/// and nominal yield are NaN except for the deterministic monetary limit.
#[inline]
pub fn evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium<S: Real>(
    spec: &BuraschiJiltsovMonetaryHabitSpec<S>,
) -> BuraschiJiltsovMonetaryHabitMetrics<S> {
    let s = unit_fraction(spec.habit_surplus_consumption_ratio);
    let risk = if s.val() > 0. {
        S::from_f64(2.) / s
    } else {
        S::from_f64(f64::NAN)
    };
    let premium = unidentified_product(nonnegative(spec.monetary_growth_volatility));
    BuraschiJiltsovMonetaryHabitMetrics {
        local_habit_risk_aversion: risk,
        inflation_risk_premium_bps: premium,
        expectations_hypothesis_departure_bps: premium,
        nominal_habit_bond_yield: spec.real_short_rate + spec.expected_inflation_rate + premium,
    }
}

/// Single-regime annual short-rate ARMA(1,1) with a Gaussian Esscher tilt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonfortPegoraroSwitchingVarmaSpec<S: Real> {
    /// Current short rate factor $r_t > 0$ (annualized decimal, e.g., `0.038`).
    pub current_short_rate: S,
    /// Most recent innovation, used as the lag in the next transition.
    pub lagged_ma_innovation: S,
    /// Signed moving-average coefficient.
    pub moving_average_theta: S,
    /// Signed tilt of the standard normal innovation.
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

/// [Monfort and Pegoraro, Prop. 7 and §3.7](https://publications.banque-france.fr/sites/default/files/medias/documents/document-de-travail_191_2007.pdf#page=20).
/// No regime transition matrix is supplied. Use fixed scenario parameters of
/// 4.2% long-run rate, 0.82 persistence and 1.2% innovation volatility. The
/// tilt adds σλ to each annual innovation. The last stub holds the short rate.
#[inline]
pub fn evaluate_monfort_pegoraro_switching_varma_term_structure<S: Real>(
    spec: &MonfortPegoraroSwitchingVarmaSpec<S>,
) -> MonfortPegoraroSwitchingVarmaMetrics<S> {
    let t = nonnegative(spec.maturity_years);
    let z = S::zero();
    let f = [[S::from_f64(0.82), spec.moving_average_theta], [z, z]];
    let vol = S::from_f64(0.012);
    let shift = vol * spec.esscher_regime_risk_price;
    let (premium, loading) = if t.all_lanes_finite() {
        policy_loadings(t, [S::one(), z], f, [shift; 2], [vol; 2])
    } else {
        let nan = S::from_f64(f64::NAN);
        (nan, [nan; 2])
    };
    let eh = spec.current_short_rate
        + (S::one() - loading[0]) * (S::from_f64(0.042) - spec.current_short_rate)
        + loading[1] * spec.lagged_ma_innovation;
    MonfortPegoraroSwitchingVarmaMetrics {
        varma_lag_loading: loading[1],
        esscher_regime_term_premium_bps: premium * 10_000.,
        expectations_varma_yield: eh,
        switching_varma_bond_yield: eh + premium,
    }
}

/// Inputs to the Ang, Piazzesi and Wei (2006) observable-state VAR.
/// Quote all three states as annualized log rates in decimal units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiWeiGdpYieldSpec<S: Real> {
    /// One-quarter nominal yield.
    pub short_rate_level: S,
    /// Five-year yield minus the one-quarter yield.
    pub yield_curve_term_spread: S,
    /// Most recent quarter's real GDP growth, annualized.
    pub lagged_gdp_growth: S,
    /// Retained for compatibility. Risk prices do not enter the physical
    /// forecast conditional on the three observed state variables.
    pub macro_risk_price_lambda: S,
    /// Positive forecast horizon in quarters.
    pub forecast_horizon_quarters: S,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiWeiGdpYieldMetrics<S: Real> {
    /// Expected average short rate over 20 quarters minus today's rate.
    pub expectations_slope_component: S,
    /// Part of the observed five-year spread unexplained by short-rate expectations.
    pub affine_term_premium_wedge: S,
    /// Negative of the short rate's contribution to forecast growth.
    pub short_rate_monetary_drag: S,
    /// Annualized expected real GDP growth over the forecast horizon.
    pub forecasted_real_gdp_growth: S,
}

/// Uses the rounded quarterly VAR in [Table 4](https://web.stanford.edu/~piazzesi/APW.pdf#page=16).
/// The GDP average starts next quarter (eq. 11), the expected short-rate
/// average starts today (eq. 13). A fractional last quarter receives its
/// proportional weight. At a whole quarter, use the right horizon derivative.
pub fn evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast<S: Real>(
    spec: &AngPiazzesiWeiGdpYieldSpec<S>,
) -> AngPiazzesiWeiGdpYieldMetrics<S> {
    // All three states are annualized, so multiply the reported quarterly
    // intercepts by 4/100. The last rows accumulate short rates and growth.
    #[rustfmt::skip]
    let step = nalgebra::SMatrix::<f64, 6, 6>::from_row_slice(&[
         0.923, 0.096,  0.012, 0.00344, 0., 0.,
         0.026, 0.768, -0.008, 0.00100, 0., 0.,
        -0.269, 0.320,  0.258, 0.03740, 0., 0.,
         0.000, 0.000,  0.000, 1.00000, 0., 0.,
         1.000, 0.000,  0.000, 0.00000, 1., 0.,
        -0.269, 0.320,  0.258, 0.03740, 0., 1.,
    ]);
    let r = spec.short_rate_level;
    let spread = spec.yield_curve_term_spread;
    let growth = spec.lagged_gdp_growth;
    let twenty = step.pow(20);
    let expectations = (r * (twenty[(4, 0)] - 20.)
        + spread * twenty[(4, 1)]
        + growth * twenty[(4, 2)]
        + twenty[(4, 3)])
        / 20.;

    let h = spec.forecast_horizon_quarters;
    let (drag, forecast) = if h.val() > 0. && h.all_lanes_finite() {
        // Beyond the u32 range the stable process has long since reached
        // its unconditional mean. Apply that last rate to any extra time.
        let n = h.val() as u32;
        let path = step.pow(n);
        let next = step * path;
        let weight = if n == 0 {
            S::one()
        } else {
            (h - f64::from(n)) / h
        };
        let loading = |i| {
            let last = next[(2, i)];
            if n == 0 {
                S::from_f64(last)
            } else {
                S::from_f64(path[(5, i)]) / h + weight * last
            }
        };
        let drag = -loading(0) * r;
        (
            drag,
            loading(3) + loading(2) * growth + loading(1) * spread - drag,
        )
    } else {
        (S::from_f64(f64::NAN), S::from_f64(f64::NAN))
    };
    AngPiazzesiWeiGdpYieldMetrics {
        expectations_slope_component: expectations,
        affine_term_premium_wedge: spread - expectations,
        short_rate_monetary_drag: drag,
        forecasted_real_gdp_growth: forecast,
    }
}

/// Deterministic guidance and duration supply scenario. All rates are annual decimals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeReinhartSackPolicyYieldSpec<S> {
    /// Commitment to hold the policy rate at zero, in years.
    pub zlb_forward_guidance_horizon_years: S,
    /// Flat shadow short rate absent the commitment.
    pub unconstrained_natural_rate: S,
    /// Fraction of duration supply purchased, in [0, 1].
    pub lsap_duration_extraction_share: S,
    /// Retained for compatibility. Volatility alone cannot determine a premium.
    pub bond_yield_volatility: S,
    pub target_bond_maturity_years: S,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeReinhartSackPolicyYieldMetrics<S> {
    pub forward_guidance_signaling_compression_bps: S,
    pub portfolio_balance_lsap_compression_bps: S,
    pub total_policy_yield_compression_bps: S,
    /// Remaining average short rate plus the remaining term premium.
    pub equilibrium_policy_adjusted_yield: S,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PolicyYieldError {
    #[error("invalid policy scenario or term premium")]
    InvalidInput,
    #[error("non-finite policy yield or compression")]
    NonFiniteResult,
}

impl<S: Real> BernankeReinhartSackPolicyYieldSpec<S> {
    fn valid(&self) -> bool {
        [
            self.zlb_forward_guidance_horizon_years,
            self.unconstrained_natural_rate,
            self.lsap_duration_extraction_share,
            self.bond_yield_volatility,
            self.target_bond_maturity_years,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            && self.zlb_forward_guidance_horizon_years.val() >= 0.
            && (0. ..=1.).contains(&self.lsap_duration_extraction_share.val())
            && self.bond_yield_volatility.val() >= 0.
            && self.target_bond_maturity_years.val() > 0.
    }

    fn policy_path(&self) -> (S, S, S) {
        let rate = self.unconstrained_natural_rate.max_val(S::zero());
        let t = self.target_bond_maturity_years;
        (rate, t.min_val(self.zlb_forward_guidance_horizon_years), t)
    }
}

/// Illustrates two channels discussed by
/// [Bernanke, Reinhart and Sack](https://www.federalreserve.gov/pubs/feds/2004/200448/200448pap.pdf#page=37).
/// Absent guidance, the short rate is the positive part of the natural rate.
/// A hold removes that rate for the shorter of the hold and the bond's life.
/// Assume the supplied pre-purchase premium at this maturity (annual decimal)
/// scales linearly with remaining duration supply. Neither a volatility-based
/// premium nor an empirical policy multiplier is inferred.
pub fn try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield<S: Real>(
    spec: &BernankeReinhartSackPolicyYieldSpec<S>,
    baseline_term_premium: S,
) -> Result<BernankeReinhartSackPolicyYieldMetrics<S>, PolicyYieldError> {
    if !spec.valid() || !baseline_term_premium.all_lanes_finite() {
        return Err(PolicyYieldError::InvalidInput);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        use ql_ad::ScaledJetCoeff as W;
        let (rate, hold, t) = spec.policy_path();
        let q = spec.lsap_duration_extraction_share;
        let tp = baseline_term_premium;
        let bp = W::from_f64(10_000.);
        let guidance = ql_math::scaled_math::scaled_mul_ratio(rate, hold, t, bp);
        let purchases = S::sum_products(&[(bp, [q, tp])]);

        // Sum the signed rate-years before dividing by maturity. A common
        // scale keeps both numerator and denominator in rate-sized units.
        let w = W::from_f64(1.) / t.val();
        let scaled_t = S::sum_products(&[(w, [t])]);
        let total =
            S::sum_products(&[(w * bp, [rate, hold, S::one()]), (w * bp, [tp, q, t])]) / scaled_t;
        let adjusted = S::sum_products(&[
            (w, [rate, t, S::one()]),
            (-w, [rate, hold, S::one()]),
            (w, [tp, t, S::one()]),
            (-w, [tp, t, q]),
        ]) / scaled_t;
        if ![guidance, purchases, total, adjusted]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(PolicyYieldError::NonFiniteResult);
        }
        Ok(BernankeReinhartSackPolicyYieldMetrics {
            forward_guidance_signaling_compression_bps: guidance,
            portfolio_balance_lsap_compression_bps: purchases,
            total_policy_yield_compression_bps: total,
            equilibrium_policy_adjusted_yield: adjusted,
        })
    })
}

/// Without a supplied premium, unavailable quantities are NaN. No purchases
/// implies zero portfolio compression. Full extraction leaves only the
/// remaining short-rate path. Use the checked variant for share sensitivities.
pub fn evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield<S: Real>(
    spec: &BernankeReinhartSackPolicyYieldSpec<S>,
) -> BernankeReinhartSackPolicyYieldMetrics<S> {
    let nan = S::from_f64(f64::NAN);
    let valid = spec.valid();
    let (guidance, remaining) = if valid {
        let (rate, hold, t) = spec.policy_path();
        (
            ql_math::scaled_math::scaled_mul_ratio(
                rate,
                hold,
                t,
                ql_ad::ScaledJetCoeff::from_f64(10_000.),
            ),
            ql_math::scaled_math::mul_ratio(rate, t - hold, t),
        )
    } else {
        (nan, nan)
    };
    let q = spec.lsap_duration_extraction_share;
    let purchases = if valid { unidentified_product(q) } else { nan };
    BernankeReinhartSackPolicyYieldMetrics {
        forward_guidance_signaling_compression_bps: guidance,
        portfolio_balance_lsap_compression_bps: purchases,
        total_policy_yield_compression_bps: guidance + purchases,
        equilibrium_policy_adjusted_yield: remaining + unidentified_product(S::one() - q),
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
    /// Fraction d/m through the announcement day. Must be less than one.
    pub month_elapsed_day_fraction: S,
    /// Retained for compatibility. The empirical maturity coefficients already include persistence.
    pub policy_persistence_factor: S,
    /// Target Treasury bond maturity $T$ (years, e.g., 5.0).
    pub bond_maturity_years: S,
}

/// Output metrics for [`evaluate_kuttner_monetary_policy_surprises_bill_bond_yield`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuttnerMonetarySurpriseYieldMetrics<S> {
    /// Unanticipated target change, minus m/(m−d) times the futures price change (bps).
    pub unanticipated_kuttner_surprise_bps: S,
    /// Anticipated policy rate change $\Delta r_t^e = \Delta r_{\text{target}} - \Delta r_t^u$ (bps).
    pub anticipated_policy_change_bps: S,
    /// Three-month Treasury bill yield reaction (bps).
    pub bill_yield_reaction_bps: S,
    /// Intermediate/long-term Treasury bond yield reaction (bps).
    pub bond_yield_reaction_bps: S,
}

// Policy regressions quote both anticipated and unanticipated slopes at
// seven Treasury maturities. Interpolate within the observed range.
fn policy_response_slopes<S: Real>(t: S, slopes: [(f64, f64); 7]) -> (S, S) {
    let tenors = [0.25, 0.5, 1., 2., 5., 10., 30.];
    if !(0.25..=30.).contains(&t.val()) || !t.all_lanes_finite() {
        let nan = S::from_f64(f64::NAN);
        return (nan, nan);
    }
    let i = tenors.partition_point(|&z| z < t.val()).max(1);
    let w = (t - tenors[i - 1]) / (tenors[i] - tenors[i - 1]);
    let (a, b) = slopes[i - 1];
    let (c, d) = slopes[i];
    (w * (c - a) + a, w * (d - b) + b)
}

/// [Kuttner, NY Fed Staff Report 99, §3.2 and Table 3](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr99.pdf#page=13).
/// Futures prices are 100 minus the rate. Compare the same delivery month
/// across the announcement. The last day requires a different contract and
/// gives NaN here. Policy contributions exclude the regression intercept.
/// Slopes interpolate linearly over 3 months to 30 years and are NaN outside.
pub fn evaluate_kuttner_monetary_policy_surprises_bill_bond_yield<S: Real>(
    spec: &KuttnerMonetarySurpriseYieldSpec<S>,
) -> KuttnerMonetarySurpriseYieldMetrics<S> {
    const DAILY: [(f64, f64); 7] = [
        (0.123, 0.504),
        (0.021, 0.563),
        (-0.003, 0.727),
        (-0.004, 0.614),
        (-0.058, 0.481),
        (-0.074, 0.315),
        (-0.082, 0.194),
    ];
    let day = spec.month_elapsed_day_fraction;
    let price = spec.spot_month_futures_change_bps;
    let shock =
        if (0.0..1.0).contains(&day.val()) && day.all_lanes_finite() && price.all_lanes_finite() {
            -price / (S::one() - day)
        } else {
            S::from_f64(f64::NAN)
        };
    let expected = spec.raw_target_rate_change_bps - shock;
    let (a, b) = policy_response_slopes(spec.bond_maturity_years, DAILY);
    KuttnerMonetarySurpriseYieldMetrics {
        unanticipated_kuttner_surprise_bps: shock,
        anticipated_policy_change_bps: expected,
        bill_yield_reaction_bps: expected * DAILY[0].0 + shock * DAILY[0].1,
        bond_yield_reaction_bps: expected * a + shock * b,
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
    /// Total announcement yield curve shift $\Delta y_{\text{total}}(T)$ (bps).
    pub total_announcement_yield_shift_bps: S,
    /// Stage-1 announcement bid-ask spread widening multiplier $M_{\text{spread}} > 1$.
    pub stage1_bid_ask_widening_multiplier: S,
}

/// Two-stage response following [Fleming and Remolona](https://www.imes.boj.or.jp/en/conference/cbrc/cbrc-10.pdf).
/// Both signed bp-per-SD slopes are for the selected maturity. The withdrawal
/// intensity alone cannot identify an empirical spread multiplier, returned as NaN.
pub fn evaluate_fleming_remolona_macro_announcement_yield_curve_response<S: Real>(
    spec: &FlemingRemolonaMacroAnnouncementSpec<S>,
) -> FlemingRemolonaMacroAnnouncementMetrics<S> {
    let z = if nonnegative(spec.maturity_years).val().is_finite() {
        spec.macro_surprise_z
    } else {
        S::from_f64(f64::NAN)
    };
    let first = z * spec.stage1_public_info_sensitivity_bps;
    let second = z * spec.stage2_order_flow_learning_bps;
    FlemingRemolonaMacroAnnouncementMetrics {
        stage1_instantaneous_yield_jump_bps: first,
        stage2_order_flow_yield_adjustment_bps: second,
        total_announcement_yield_shift_bps: first + second,
        stage1_bid_ask_widening_multiplier: S::from_f64(f64::NAN),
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
    /// Signed size of the next expected target step (bps).
    pub expected_target_step_bps: S,
    /// Fraction of the expected step carried into the next projection after an arrival.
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
    /// Expectations-hypothesis regression slope, NaN without a time series.
    pub expectations_hypothesis_slope_beta: S,
    /// Instantaneous annualized yield volatility from random step timing (bps).
    pub target_anticipation_yield_vol_bps: S,
}

/// Poisson limit of [Balduzzi, Bertola and Foresi, eq. 11](https://www.nber.org/system/files/working_papers/w4347/w4347.pdf).
/// Start at the current target. Each arrival realizes the projected step and
/// scales subsequent steps by ρ. The yield averages expected targets over
/// the term. The expected residual step decays at ν(1−ρ).
pub fn evaluate_balduzzi_bertola_foresi_target_change_term_structure<S: Real>(
    spec: &BalduzziBertolaForesiTargetTermStructureSpec<S>,
) -> BalduzziBertolaForesiTargetTermStructureMetrics<S> {
    let rate = nonnegative(spec.target_change_arrival_hazard);
    let step = spec.expected_target_step_bps;
    let rho = unit_fraction(spec.expectations_error_persistence);
    let count = rate * nonnegative(spec.maturity_years);
    let x = count * (S::one() - rho);
    let spread = step * count * ql_math::ou_moments::decay_moment2(x);
    let vol = if rate.val() == 0. {
        S::zero()
    } else {
        step.abs() * rate.sqrt() * decay_ratio(x)
    };
    BalduzziBertolaForesiTargetTermStructureMetrics {
        equilibrium_maturity_yield_bps: spec.current_target_rate_bps + spread,
        yield_minus_target_spread_bps: spread,
        expectations_hypothesis_slope_beta: S::from_f64(f64::NAN),
        target_anticipation_yield_vol_bps: vol,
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
    /// Variance of the policy surprise after controlling for total target change (bp²).
    pub policy_shock_variance_bps2: S,
    /// Variance of market ambient noise in futures rate ($\sigma_\eta^2$, in $\text{bps}^2$).
    pub futures_noise_variance_bps2: S,
    /// Bond maturity in years ($\tau > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_poole_rasche_thornton_market_anticipation_monetary_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PooleRascheThorntonPolicyAnticipationMetrics<S: Real> {
    /// Structural response coefficient to the unanticipated policy shock ($\beta_u(\tau)$).
    pub structural_surprise_response_slope: S,
    /// Errors-in-variables OLS attenuation factor ($\sigma_u^2 / (\sigma_u^2 + \sigma_\eta^2) \in [0, 1]$).
    pub ols_noise_attenuation_factor: S,
    /// Attenuated OLS regression slope observed in noisy futures data ($\beta_{\text{OLS}}(\tau)$).
    pub attenuated_ols_slope: S,
    /// Predicted Treasury yield change in bps ($\Delta y_\tau$).
    pub predicted_yield_change_bps: S,
}

/// [Poole, Rasche and Thornton, eqs. 8–10 and Table 3](https://fraser.stlouisfed.org/docs/publications/frbslreview/rev_stls_2002_v84_no4.pdf#page=75).
/// Use post-1993 errors-in-variables slopes for the Poole/Rasche measure.
/// At fixed total target change, noise attenuates the slope difference.
/// The fitted contribution excludes the intercept. Slopes interpolate linearly
/// from 3 months to 30 years. Invalid or zero total variance gives NaN attenuation.
pub fn evaluate_poole_rasche_thornton_market_anticipation_monetary_policy<S: Real>(
    spec: &PooleRascheThorntonPolicyAnticipationSpec<S>,
) -> PooleRascheThorntonPolicyAnticipationMetrics<S> {
    let (a, b) = policy_response_slopes(
        spec.maturity_years,
        [
            (0.071, 0.808),
            (0.045, 0.635),
            (0.024, 0.546),
            (0.015, 0.364),
            (-0.028, 0.182),
            (-0.052, 0.027),
            (-0.050, -0.075),
        ],
    );
    let s = spec.policy_shock_variance_bps2;
    let n = spec.futures_noise_variance_bps2;
    let scale = s.val().max(n.val());
    let attenuation = if scale > 0.
        && s.val() >= 0.
        && n.val() >= 0.
        && s.all_lanes_finite()
        && n.all_lanes_finite()
    {
        (s / scale) / (s / scale + n / scale)
    } else {
        S::from_f64(f64::NAN)
    };
    let ols = a + (b - a) * attenuation;
    PooleRascheThorntonPolicyAnticipationMetrics {
        structural_surprise_response_slope: b,
        ols_noise_attenuation_factor: attenuation,
        attenuated_ols_slope: ols,
        predicted_yield_change_bps: ols * spec.unanticipated_target_shock_bps
            + a * spec.anticipated_target_change_bps,
    }
}

/// Input specification for the Backus & Zin (1994) reverse-engineered ARMA pricing kernel yield
/// curve and forward-volatility hump model (`evaluate_backus_zin_reverse_engineering_arma_yield_curve`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusZinArmaYieldCurveSpec<S: Real> {
    /// Annual mean of the negative log pricing kernel.
    pub unconditional_kernel_drift: S,
    /// Stationary AR coefficient with absolute value below one.
    pub kernel_ar_persistence_phi: S,
    /// Moving-average innovation loading ($\theta_1$).
    pub kernel_ma_loading_theta: S,
    /// Nonnegative annual pricing kernel innovation standard deviation.
    pub kernel_innovation_volatility: S,
    /// Bond maturity horizon in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_backus_zin_reverse_engineering_arma_yield_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusZinArmaYieldCurveMetrics<S: Real> {
    /// Cumulative moving-average pricing kernel loading $B(T)$ at maturity $T$.
    pub cumulative_ma_kernel_loading: S,
    /// Annual forward rate at T, right-continuous at integer years.
    pub arma_forward_rate: S,
    /// Continuously compounded zero-coupon yield at T.
    pub arma_zero_coupon_yield: S,
    /// Yield innovation volatility $\sigma_y(T)$ at maturity $T$.
    pub maturity_yield_volatility: S,
}

/// [Backus and Zin, eqs. 11–13](https://www.nber.org/system/files/working_papers/w4676/w4676.pdf#page=8)
/// at the mean history of shocks. One period is one year. Fractional
/// maturities interpolate log discounts, so the forward is flat within a year.
pub fn evaluate_backus_zin_reverse_engineering_arma_yield_curve<S: Real>(
    spec: &BackusZinArmaYieldCurveSpec<S>,
) -> BackusZinArmaYieldCurveMetrics<S> {
    let mu = spec.unconditional_kernel_drift;
    let phi = spec.kernel_ar_persistence_phi;
    let theta = spec.kernel_ma_loading_theta;
    let sig = spec.kernel_innovation_volatility;
    let t = spec.maturity_years;
    if t.val() <= 0.
        || sig.val() < 0.
        || phi.val().abs() >= 1.
        || ![mu, phi, theta, sig, t]
            .iter()
            .all(|v| v.all_lanes_finite())
    {
        let nan = S::from_f64(f64::NAN);
        return BackusZinArmaYieldCurveMetrics {
            cumulative_ma_kernel_loading: nan,
            arma_forward_rate: nan,
            arma_zero_coupon_yield: nan,
            maturity_yield_volatility: nan,
        };
    }
    let one = S::one();
    let shock = phi + theta;
    let mut n = t.val().floor();
    let stub = t - n;
    // R_j = A_j−1 follows R' = φ R + φ + θ. A block advances R by
    // a R + b and adds c R² + d R + e to the sum of squared A_j.
    let (mut a, mut b) = (phi, shock);
    let (mut c, mut d, mut e) = (one, one * 2., one);
    let (mut r, mut sum) = (S::zero(), S::zero());
    while n >= 1. {
        if n % 2. == 1. {
            sum += e + r * (d + c * r);
            r = a * r + b;
        }
        n = (n * 0.5).floor();
        if n >= 1. {
            (a, b, c, d, e) = (
                a * a,
                b * (one + a),
                c * (one + a * a),
                d * (one + a) + c * a * b * 2.,
                e * 2. + b * (d + c * b),
            );
        }
    }
    let loading = one + r;
    let variance = sig * sig * 0.5;
    let average = (sum + stub * loading * loading) / t;
    let innovation = r + stub * (shock + (phi - one) * r);
    BackusZinArmaYieldCurveMetrics {
        cumulative_ma_kernel_loading: loading,
        arma_forward_rate: mu - variance * loading * loading,
        arma_zero_coupon_yield: mu - variance * average,
        maturity_yield_volatility: sig * (innovation / t).abs(),
    }
}

/// Illustrative annual macro yield. The fixed factor weights are scenario
/// assumptions. Estimating the [Ang–Piazzesi model](https://web.stanford.edu/~piazzesi/AP.pdf#page=16)
/// would also require transition dynamics, innovation covariance and risk prices.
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
    fn annual_yield<T: Real>(&self, get: impl Fn(S) -> T) -> T {
        use ql_ad::ScaledJetCoeff as W;
        T::sum_products(&[
            (W::from_f64(1.), [get(self.short_rate), T::one()]),
            (W::from_f64(0.5), [get(self.inflation), T::one()]),
            (W::from_f64(0.25), [get(self.output_gap), T::one()]),
            (
                W::from_f64(0.01),
                [get(self.risk_aversion), get(self.maturity)],
            ),
            (W::from_f64(0.2), [get(self.liquidity_premium), T::one()]),
        ])
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.short_rate,
            self.inflation,
            self.output_gap,
            self.risk_aversion,
            self.maturity,
            self.liquidity_premium,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        let y = self.annual_yield(|x| x.val());
        if self.maturity.val() < 0. || !y.is_finite() || y <= -1. {
            return Err("invalid maturity or annually compounded yield");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngPiazzesiMacroAffineYieldMetrics<S: Real = f64> {
    pub yield_rate: S,
    /// Modified duration of a zero coupon discounted annually at this yield.
    pub duration: S,
    /// Partial derivative of the quoted yield with respect to inflation.
    pub inflation_beta: S,
    /// Second yield derivative of the discount factor, divided by its level.
    pub convexity: S,
}
#[inline]
pub fn evaluate_ang_piazzesi_macro_affine_yield<S: Real>(
    spec: &AngPiazzesiMacroAffineYieldSpec<S>,
) -> AngPiazzesiMacroAffineYieldMetrics<S> {
    let yield_rate = spec.annual_yield(|x| x);
    let gross = S::one() + yield_rate;
    let duration = spec.maturity / gross;
    let convexity = duration * ((spec.maturity + 1.) / gross);
    AngPiazzesiMacroAffineYieldMetrics {
        yield_rate,
        duration,
        inflation_beta: S::from_f64(0.5),
        convexity,
    }
}
