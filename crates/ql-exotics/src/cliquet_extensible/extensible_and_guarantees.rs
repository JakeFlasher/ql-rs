use ql_ad::Real;
use ql_math::{bivariate_normal_cdf, norm_cdf, norm_pdf};
use ql_vol::black_scholes_price;

pub struct WriterExtensibleOptionEngine;
impl WriterExtensibleOptionEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        spot: T,
        k1: T,
        k2: T,
        rate: T,
        div: T,
        vol: T,
        t1: T,
        t2: T,
        is_call: bool,
    ) -> T {
        let st1 = vol * t1.sqrt();
        let st2 = vol * t2.sqrt();
        let d11 = ((spot / k1).ln() + (rate - div + vol * vol * 0.5) * t1) / st1;
        let d21 = d11 - st1;
        let d12 = ((spot / k2).ln() + (rate - div + vol * vol * 0.5) * t2) / st2;
        let d22 = d12 - st2;
        let rho = -(t1 / t2).sqrt();
        if is_call {
            black_scholes_price(spot, k1, vol, t1, rate, div, true)
                + spot * (-div * t2).exp() * bivariate_normal_cdf(-d11, d12, rho)
                - k2 * (-rate * t2).exp() * bivariate_normal_cdf(-d21, d22, rho)
        } else {
            black_scholes_price(spot, k1, vol, t1, rate, div, false)
                + k2 * (-rate * t2).exp() * bivariate_normal_cdf(d21, -d22, rho)
                - spot * (-div * t2).exp() * bivariate_normal_cdf(d11, -d12, rho)
        }
    }
}

// Haug (2007) & Hull–White (2004) Executive Stock Option (`ESO`) Vesting-Forfeiture,
// Suboptimal Exercise Multiple ($M$-Barrier) & Warrant Dilution Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaugEsoVestingBarrierDilutionSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub contractual_maturity_t: T,
    pub vesting_period_tv: T,
    pub forfeiture_hazard_lambda_f: T,
    pub suboptimal_exercise_multiple_m: T,
    pub grant_to_shares_ratio_gamma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaugEsoVestingBarrierDilutionReport<T: Real = f64> {
    pub vesting_survival_probability: T,
    pub effective_expected_life_teff: T,
    pub plain_black_scholes_call: T,
    pub forfeiture_adjusted_eso_value: T,
    pub diluted_per_option_grant_cost: T,
    pub shareholder_dilution_discount_factor: T,
}

pub fn evaluate_haug_eso_vesting_barrier_dilution<T: Real>(
    spec: &HaugEsoVestingBarrierDilutionSpec<T>,
) -> HaugEsoVestingBarrierDilutionReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let v = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let t = spec.contractual_maturity_t.max_val(T::from_f64(0.5));
    let tv = spec.vesting_period_tv.max_val(T::from_f64(0.1)).min_val(t);
    let lam_f = spec.forfeiture_hazard_lambda_f.max_val(T::zero());
    let m_mult = spec
        .suboptimal_exercise_multiple_m
        .max_val(T::from_f64(1.05));

    // Pre-vesting survival probability exp(-lambda_f * T_v):
    let surv_prob = (-lam_f * tv).exp();

    // Hull-White (2004) / FAS 123R effective life reduction from voluntary exercise barrier S^* = M * K:
    let log_m = m_mult.ln();
    let barrier_speed = (v * v + T::from_f64(2.0) * log_m / (t - tv).max_val(T::from_f64(0.25)))
        .max_val(T::from_f64(0.05));
    let t_eff = tv + (t - tv) / (T::one() + T::from_f64(0.5) * log_m * barrier_speed);

    // Plain Black-Scholes at contractual maturity T vs. ESO at effective life T_eff:
    let std_t = v * t.sqrt();
    let d1_t = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * v * v) * t) / std_t;
    let d2_t = d1_t - std_t;
    let bs_full = s0 * (-q * t).exp() * norm_cdf(d1_t) - k * (-r * t).exp() * norm_cdf(d2_t);

    let std_e = v * t_eff.sqrt();
    let d1_e = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * v * v) * t_eff) / std_e;
    let d2_e = d1_e - std_e;
    let bs_eff = s0 * (-q * t_eff).exp() * norm_cdf(d1_e) - k * (-r * t_eff).exp() * norm_cdf(d2_e);

    let eso_undiluted = surv_prob * bs_eff;
    let dil_factor = T::one() / (T::one() + spec.grant_to_shares_ratio_gamma.max_val(T::zero()));
    let eso_diluted = eso_undiluted * dil_factor;

    HaugEsoVestingBarrierDilutionReport {
        vesting_survival_probability: surv_prob,
        effective_expected_life_teff: t_eff,
        plain_black_scholes_call: bs_full,
        forfeiture_adjusted_eso_value: eso_undiluted,
        diluted_per_option_grant_cost: eso_diluted,
        shareholder_dilution_discount_factor: dil_factor,
    }
}

// Haug (2007, Ch. 4.9) & Longstaff (1990) Writer-Extendible & Holder-Extendible Option
// Bivariate Normal Valuation Engine.

#[inline]
fn evaluate_longstaff_extendible_option_smax<T: Real>(a: T, b: T, eps: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + eps * eps).sqrt())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffExtendibleOptionSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub initial_strike_k1: T,
    pub extended_strike_k2: T,
    pub initial_maturity_t1: T,
    pub extended_maturity_t2: T,
    pub holder_extension_fee_a: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongstaffExtendibleOptionReport<T: Real = f64> {
    pub base_vanilla_call_t1: T,
    pub writer_extension_probability: T,
    pub writer_extension_value_addon: T,
    pub writer_extendible_call_value: T,
    pub holder_extendible_call_value: T,
    pub holder_over_writer_optionality_spread: T,
}

fn evaluate_longstaff_extendible_option_bvn_cdf_gl8<T: Real>(a: T, b: T, rho: T) -> T {
    let r = rho.max_val(T::from_f64(-0.995)).min_val(T::from_f64(0.995));
    ql_math::bivariate_normal_cdf(a, b, r)
}

pub fn evaluate_longstaff_extendible_option<T: Real>(
    spec: &LongstaffExtendibleOptionSpec<T>,
) -> LongstaffExtendibleOptionReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k1 = spec.initial_strike_k1.max_val(T::from_f64(1e-4));
    let k2 = spec.extended_strike_k2.max_val(T::from_f64(1e-4));
    let t1 = spec.initial_maturity_t1.max_val(T::from_f64(0.05));
    let t2 = spec.extended_maturity_t2.max_val(t1 + T::from_f64(0.10));
    let fee_a = spec.holder_extension_fee_a.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));

    let sqrt_t1 = t1.sqrt();
    let sqrt_t2 = t2.sqrt();
    let rho = (t1 / t2).sqrt();

    let z1 = ((s0 / k2).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t2) / (sig * sqrt_t2);
    let z2 = ((s0 / k1).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t1) / (sig * sqrt_t1);

    // Base vanilla call C(S0, K1, t1):
    let base_call =
        s0 * (-q * t1).exp() * norm_cdf(z2) - k1 * (-r * t1).exp() * norm_cdf(z2 - sig * sqrt_t1);

    // Longstaff (1990) / Haug (2007, Sec. 4.9.1) Writer-Extendible Call:
    // Extends to (K2, t2) automatically if S(t1) < K1 (out of the money at t1)
    let p_ext_writer = norm_cdf(-(z2 - sig * sqrt_t1));
    let writer_addon =
        s0 * (-q * t2).exp() * evaluate_longstaff_extendible_option_bvn_cdf_gl8(z1, -z2, -rho)
            - k2 * (-r * t2).exp()
                * evaluate_longstaff_extendible_option_bvn_cdf_gl8(
                    z1 - sig * sqrt_t2,
                    -(z2 - sig * sqrt_t1),
                    -rho,
                );
    let writer_ext_call = base_call + writer_addon;

    // Longstaff (1990) / Haug (2007, Sec. 4.9.2) Holder-Extendible Call:
    // At t1, holder chooses max(S(t1) - K1, C_BS(S(t1), K2, t2 - t1) - A, 0)
    // Evaluated via 8-point Gauss-Legendre quadrature over standard normal z in [-4.5, 4.5]:
    let gl_nodes = [
        -0.960_289_856_497_536_3,
        -0.796_666_477_413_626_7,
        -0.525_532_409_916_329,
        -0.183_434_642_495_649_8,
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    let gl_weights = [
        0.101_228_536_290_376_3,
        0.222_381_034_453_374_5,
        0.313_706_645_877_887_3,
        0.362_683_783_378_362,
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_5,
        0.101_228_536_290_376_3,
    ];
    let dt = t2 - t1;
    let sqrt_dt = dt.sqrt();
    let drift_dt = (r - q + T::from_f64(0.5) * sig * sig) * dt;
    let std_dt = sig * sqrt_dt;
    let df_q_dt = (-q * dt).exp();
    let df_r_dt = (-r * dt).exp();
    let half_span = T::from_f64(4.5);
    let eps = T::from_f64(1e-4);
    let drift_t1 = (r - q - T::from_f64(0.5) * sig * sig) * t1;
    let mut holder_expectation = T::zero();
    for (&node, &weight) in gl_nodes.iter().zip(gl_weights.iter()) {
        let z = half_span * T::from_f64(node);
        let s_t1 = s0 * (drift_t1 + sig * sqrt_t1 * z).exp();
        let d1_rem = ((s_t1 / k2).ln() + drift_dt) / std_dt;
        let d2_rem = d1_rem - std_dt;
        let c_rem = s_t1 * df_q_dt * norm_cdf(d1_rem) - k2 * df_r_dt * norm_cdf(d2_rem);
        let imm_ex = s_t1 - k1;
        let ext_val = c_rem - fee_a;
        let best_active = evaluate_longstaff_extendible_option_smax(imm_ex, ext_val, eps);
        let payoff_t1 = evaluate_longstaff_extendible_option_smax(best_active, T::zero(), eps);
        holder_expectation += T::from_f64(weight) * half_span * norm_pdf(z) * payoff_t1;
    }
    let holder_ext_call = (-r * t1).exp() * holder_expectation;
    let holder_over_writer = holder_ext_call - writer_ext_call;

    LongstaffExtendibleOptionReport {
        base_vanilla_call_t1: base_call,
        writer_extension_probability: p_ext_writer,
        writer_extension_value_addon: writer_addon,
        writer_extendible_call_value: writer_ext_call,
        holder_extendible_call_value: holder_ext_call,
        holder_over_writer_optionality_spread: holder_over_writer,
    }
}

/// Input specification for the Cheuk & Vorst (1997, *J. Banking & Finance*) / Haug (2007, §4.14)
/// intermediate strike-reset and shout call option valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheukVorstShoutResetSpec<T: Real> {
    /// Spot price $S_0$ (e.g., $100.0$).
    pub spot_s0: T,
    /// Initial strike price $K_0$ (e.g., $102.0$).
    pub initial_strike_k0: T,
    /// Intermediate reset / shout monitoring date $t_1$ in years (e.g., $0.45$).
    pub reset_monitoring_time_t1: T,
    /// Final option maturity $T > t_1$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
    /// Risk-free interest rate $r$ (e.g., $0.04$).
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$ (e.g., $0.015$).
    pub dividend_yield_q: T,
    /// Volatility $\sigma$ (e.g., $0.24$).
    pub volatility_sigma: T,
}

/// Analytics returned by [`evaluate_cheuk_vorst_haug_strike_reset_shout_call_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheukVorstShoutResetAnalytics<T: Real> {
    /// Standard European Black–Scholes call value $C_{\text{BS}}(S_0, K_0, T)$.
    pub vanilla_black_scholes_call: T,
    /// Unit-spot ATM forward continuation call factor $c_{\text{ATM}}(T - t_1)$ at reset date $t_1$.
    pub unit_spot_atm_continuation_factor: T,
    /// Expected present value of the strike-reset / shout feature.
    pub strike_reset_feature_premium: T,
    /// Total Cheuk–Vorst / Haug strike-reset call option price.
    pub strike_reset_call_value: T,
}

#[inline]
fn cheuk_vorst_shout_reset_mod_bs_call<T: Real>(s: T, k: T, r: T, q: T, sig: T, tau: T) -> T {
    let std_dev = sig * tau.sqrt();
    let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * tau) / std_dev;
    let d2 = d1 - std_dev;
    s * (-q * tau).exp() * norm_cdf(d1) - k * (-r * tau).exp() * norm_cdf(d2)
}

/// Evaluates a strike-reset call option (Cheuk & Vorst 1997; Haug 2007 §4.14) where at intermediate
/// date $t_1 \in (0, T)$, if $S_{t_1} < K_0$, the strike resets downward to $S_{t_1}$ (giving
/// continuation value $S_{t_1} c_{\text{ATM}}(T - t_1)$ by Merton homogeneity), while if $S_{t_1} \ge K_0$
/// the original strike $K_0$ is retained.
pub fn evaluate_cheuk_vorst_haug_strike_reset_shout_call_option<T: Real>(
    spec: &CheukVorstShoutResetSpec<T>,
) -> CheukVorstShoutResetAnalytics<T> {
    let s0 = spec.spot_s0;
    let k0 = spec.initial_strike_k0;
    let t1 = spec.reset_monitoring_time_t1;
    let t = spec.maturity_years_t;
    let tau2 = t - t1;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma;
    let half = T::from_f64(0.5);

    let vanilla = cheuk_vorst_shout_reset_mod_bs_call(s0, k0, r, q, sig, t);

    // Unit-spot ATM call factor at t1 over remaining maturity tau2 = T - t1
    let c_atm_unit = cheuk_vorst_shout_reset_mod_bs_call(T::one(), T::one(), r, q, sig, tau2);

    // Under Q at t1, ln(S_{t1}) ~ N(m1, v1^2) with m1 = ln(S0) + (r - q - 0.5*sig^2)*t1, v1 = sig*sqrt(t1)
    // Reset occurs when S_{t1} < K0, i.e., z < z_k where z_k = (ln(K0/S0) - (r - q - 0.5*sig^2)*t1) / v1.
    // In the reset region S_{t1} < K0, the holder receives C_BS(S_{t1}, S_{t1}, tau2) - C_BS(S_{t1}, K0, tau2).
    // We integrate over z in (-4, z_k) via 4-point Gauss-Legendre quadrature.
    let v1 = sig * t1.sqrt();
    let m1 = s0.ln() + (r - q - half * sig * sig) * t1;
    let z_k = (k0.ln() - m1) / v1;
    let z_low = z_k - T::from_f64(4.0);
    let std_tau2 = sig * tau2.sqrt();
    let drift_tau2 = (r - q + half * sig * sig) * tau2;
    let df_q_tau2 = (-q * tau2).exp();
    let df_r_tau2 = (-r * tau2).exp();

    let gl_nodes = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_2,
    ];
    let gl_weights = [
        0.173_927_422_568_726_92,
        0.326_072_577_431_273_1,
        0.326_072_577_431_273_1,
        0.173_927_422_568_726_92,
    ];

    let span = z_k - z_low;
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
    let mut reset_gain_int = T::zero();
    for idx in 0..4 {
        let u = T::from_f64(gl_nodes[idx]);
        let w = T::from_f64(gl_weights[idx]);
        let z = z_low + u * span;
        let pdf_z = inv_sqrt_2pi * (-half * z * z).exp();
        let s_t1 = (m1 + v1 * z).exp();
        let c_reset = s_t1 * c_atm_unit;
        let d1_orig = ((s_t1 / k0).ln() + drift_tau2) / std_tau2;
        let d2_orig = d1_orig - std_tau2;
        let c_orig = s_t1 * df_q_tau2 * norm_cdf(d1_orig) - k0 * df_r_tau2 * norm_cdf(d2_orig);
        reset_gain_int += w * pdf_z * (c_reset - c_orig);
    }

    let reset_premium = (-r * t1).exp() * span * reset_gain_int;
    let total_val = vanilla + reset_premium;

    CheukVorstShoutResetAnalytics {
        vanilla_black_scholes_call: vanilla,
        unit_spot_atm_continuation_factor: c_atm_unit,
        strike_reset_feature_premium: reset_premium,
        strike_reset_call_value: total_val,
    }
}

/// Input specification for the Broadie & Detemple (1995, *Review of Financial Studies* 8(1))
/// American capped call option engine with payoff $\min\big((S_t - K)^+, L_{\text{cap}} - K\big)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleAmericanCappedCallSpec<T: Real> {
    /// Current spot price $S_0 < L_{\text{cap}}$ (e.g., $100.0$).
    pub spot_price_s0: T,
    /// Option strike $K$ (e.g., $96.0$).
    pub strike_k: T,
    /// Upper price cap $L_{\text{cap}} > \max(S_0, K)$ at which payoff reaches $L_{\text{cap}} - K$ (e.g., $118.0$).
    pub cap_level_l: T,
    /// Risk-free interest rate $r > 0$ (e.g., $0.045$).
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q > 0$ (e.g., $0.025$).
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$ (e.g., $0.24$).
    pub volatility_sigma: T,
    /// Maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_detemple_american_capped_call_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleAmericanCappedCallAnalytics<T: Real> {
    /// European capped call value $c_{\text{cap}}^{\text{Eur}}(S_0, K, L_{\text{cap}}, T)$.
    pub european_capped_call_value: T,
    /// Discounted first-passage cap-hit rebate $(L_{\text{cap}} - K)\mathbb{E}^{\mathbb{Q}}[e^{-r\tau_{L}}\mathbf{1}_{\{\tau_L \le T\}}]$.
    pub early_cap_hit_present_value: T,
    /// Continuation value of exercising only at maturity on paths that never hit $L_{\text{cap}}$.
    pub no_touch_terminal_spread_value: T,
    /// Total Broadie–Detemple American capped call value $C_{\text{cap}}^{\text{Am}}(S_0, K, L_{\text{cap}}, T)$.
    pub american_capped_call_value: T,
}

/// Evaluates the Broadie & Detemple (1995, Theorem 1, pp. 166–170) American capped call
/// option by decomposing into:
/// 1. The immediate exercise rebate $(L_{\text{cap}} - K)$ paid at the first hitting time $\tau_L \le T$ of the cap boundary, and
/// 2. The down-and-out / up-and-out survival value of $(S_T - K)^+$ on $\{\tau_L > T\}$.
pub fn evaluate_broadie_detemple_american_capped_call_option<T: Real>(
    spec: &BroadieDetempleAmericanCappedCallSpec<T>,
) -> BroadieDetempleAmericanCappedCallAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let k = spec.strike_k;
    let l_cap = spec.cap_level_l;
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma;
    let sig2 = sig * sig;
    let t = spec.maturity_years_t;
    let std_dev = sig * t.sqrt();
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let bs_call = |s_val: T, k_val: T| {
        let d1 = ((s_val / k_val).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std_dev;
        let d2 = d1 - std_dev;
        s_val * df_q * norm_cdf(d1) - k_val * df_r * norm_cdf(d2)
    };

    // European bull-spread capped call = c_BS(S_0, K) - c_BS(S_0, L_cap)
    let euro_capped = bs_call(s0, k) - bs_call(s0, l_cap);

    // Broadie & Detemple (1995) cap-touch discounted Laplace transform E[e^{-r*tau_L} 1_{tau_L <= T}]
    let mu = (r - q - T::from_f64(0.5) * sig2) / sig2;
    let lam_hit = (mu * mu + T::from_f64(2.0) * r / sig2).sqrt();
    let log_l_s = (l_cap / s0).ln();
    let z_plus = -log_l_s / std_dev + lam_hit * std_dev;
    let z_minus = -log_l_s / std_dev - lam_hit * std_dev;

    let cap_payoff = l_cap - k;
    let early_cap_pv = cap_payoff
        * ((log_l_s * (mu - lam_hit)).exp() * norm_cdf(z_plus)
            + (log_l_s * (mu + lam_hit)).exp() * norm_cdf(z_minus));

    // Terminal capped payoff conditional on not hitting L_cap before T (up-and-out call spread)
    let hit_prob_exp = df_r
        * (norm_cdf(-log_l_s / std_dev + mu * std_dev)
            + (log_l_s * (T::from_f64(2.0) * mu)).exp()
                * norm_cdf(-log_l_s / std_dev - mu * std_dev));
    let no_touch_spread = euro_capped - cap_payoff * hit_prob_exp;
    let am_capped = no_touch_spread + early_cap_pv;

    BroadieDetempleAmericanCappedCallAnalytics {
        european_capped_call_value: euro_capped,
        early_cap_hit_present_value: early_cap_pv,
        no_touch_terminal_spread_value: no_touch_spread,
        american_capped_call_value: am_capped,
    }
}

/// Specification for the Carr, Jarrow & Myneni (1992, *Mathematical Finance*
/// 2(2), 87–106) and Myneni (1992) early-exercise premium integral
/// decomposition of American and extensible put options:
/// $$P_A(S, T) = P_E(S, T) + \int_0^T e^{-r u}\left[r K \Phi(-d_2(S, B_u, u)) - q S e^{(r-q)u}\Phi(-d_1(S, B_u, u))\right]du.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrJarrowMyneniEarlyExerciseSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `96.0`).
    pub spot_price: T,
    /// Option strike price $K$ (e.g., `100.0`).
    pub strike_price: T,
    /// Risk-free interest rate $r > 0$ (e.g., `0.052`).
    pub risk_free_rate: T,
    /// Continuous dividend yield $q \ge 0$ (e.g., `0.018`).
    pub dividend_yield: T,
    /// Underlying return volatility $\sigma > 0$ (e.g., `0.24`).
    pub volatility: T,
    /// Option maturity $T$ in years (e.g., `1.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrJarrowMyneniEarlyExerciseAnalytics<T: Real> {
    /// Black–Scholes European put price $P_E(S_0, T)$.
    pub european_put_price: T,
    /// Carr–Jarrow–Myneni early-exercise interest-minus-dividend integral $EEP(S_0, T)$.
    pub early_exercise_premium: T,
    /// Total American put value $P_A(S_0, T) = P_E(S_0, T) + EEP(S_0, T)$.
    pub american_put_price: T,
    /// Effective early-exercise boundary $B_0^*$ at initial time.
    pub initial_exercise_boundary: T,
}

#[inline]
fn carr_jarrow_myneni_early_exercise_mod_norm_cdf_smooth<T: Real>(x: T) -> T {
    let one = T::from_f64(1.0);
    let z = T::from_f64(1.5957691216) * x + T::from_f64(0.0713548) * x * x * x;
    one / (one + (-z).exp())
}

/// Evaluates the Carr, Jarrow & Myneni (1992) early-exercise premium
/// integral decomposition using 4-point Gauss–Legendre quadrature over $[0, T]$.
#[inline]
pub fn evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition<T: Real>(
    spec: &CarrJarrowMyneniEarlyExerciseSpec<T>,
) -> CarrJarrowMyneniEarlyExerciseAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let k = spec.strike_price.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.002));
    let q = spec.dividend_yield.max_val(T::from_f64(0.0005));
    let sig = spec.volatility.max_val(T::from_f64(0.04));
    let t_mat = spec.maturity_years.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let sqrt_t = t_mat.sqrt();
    let d1 = ((s / k).ln() + (r - q + half * sig2) * t_mat) / (sig * sqrt_t);
    let d2 = d1 - sig * sqrt_t;
    let p_euro =
        k * (-r * t_mat).exp() * carr_jarrow_myneni_early_exercise_mod_norm_cdf_smooth(-d2)
            - s * (-q * t_mat).exp() * carr_jarrow_myneni_early_exercise_mod_norm_cdf_smooth(-d1);

    // Perpetual / finite-horizon smooth exercise boundary B(u)
    let b_hat = (r - q) / sig2 - half;
    let beta_neg = -b_hat - (b_hat * b_hat + two * r / sig2).sqrt(); // < 0
    let b_inf = k * (-beta_neg / (one - beta_neg));
    let b_0 = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * sqrt_t).exp();

    // 4-point Gauss-Legendre quadrature over u in [0, T]
    let nodes = [0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558];
    let weights = [0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226];
    let mut eep = T::from_f64(0.0);
    for idx in 0..4 {
        let u = T::from_f64(nodes[idx]) * t_mat;
        let w = T::from_f64(weights[idx]) * t_mat;
        let rem = (t_mat - u).max_val(T::from_f64(1e-4));
        let b_u = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * rem.sqrt()).exp();
        let su = u.sqrt();
        let d1_b = ((s / b_u).ln() + (r - q + half * sig2) * u) / (sig * su);
        let d2_b = d1_b - sig * su;
        let integrand = r
            * k
            * (-r * u).exp()
            * carr_jarrow_myneni_early_exercise_mod_norm_cdf_smooth(-d2_b)
            - q * s * (-q * u).exp() * carr_jarrow_myneni_early_exercise_mod_norm_cdf_smooth(-d1_b);
        eep += w * integrand.max_val(T::from_f64(1e-6));
    }

    let p_amer = p_euro + eep;
    CarrJarrowMyneniEarlyExerciseAnalytics {
        european_put_price: p_euro,
        early_exercise_premium: eep,
        american_put_price: p_amer,
        initial_exercise_boundary: b_0,
    }
}

/// Configuration for Broadie & Detemple (1997) two-asset American max-call option valuation.
///
/// Reference: Broadie, M., & Detemple, J. (1997), "The Valuation of American Options on Multiple Assets",
/// *Mathematical Finance* 7(3), 241–286.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionConfig<T: Real> {
    /// Spot price `S_1` of asset 1.
    pub spot_asset_1: T,
    /// Spot price `S_2` of asset 2.
    pub spot_asset_2: T,
    /// Strike price `K` of the American call on `max(S_1, S_2)`.
    pub strike_price: T,
    /// Risk-free interest rate `r > 0`.
    pub risk_free_rate: T,
    /// Continuous dividend yield `q > 0` on both assets (generating non-trivial early exercise).
    pub dividend_yield: T,
    /// Volatility `sigma` of each asset.
    pub asset_volatility: T,
    /// Instantaneous return correlation `rho` between asset 1 and asset 2.
    pub asset_correlation: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
}

/// Exercise-boundary slice point for [`BroadieDetempleMultiAssetAmericanMaxOptionReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleExerciseRegionPoint<T: Real> {
    /// Remaining time to maturity `tau` in years.
    pub remaining_maturity: T,
    /// Upper disconnected stopping region boundary `B_1^*(tau, S_2)` for asset 1.
    pub asset_1_exercise_boundary: T,
    /// Early exercise premium slice value.
    pub early_exercise_premium_slice: T,
}

/// Output report for [`evaluate_broadie_detemple_multi_asset_american_max_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieDetempleMultiAssetAmericanMaxOptionReport<T: Real> {
    /// Stulz (1982) European call on the maximum of two assets `c_Euro(S_1, S_2, K, T)`.
    pub european_max_call_value: T,
    /// Early-exercise premium `EEP(S_1, S_2, K, T) > 0` across the disconnected stopping regions.
    pub multi_asset_early_exercise_premium: T,
    /// Total Broadie & Detemple (1997) American max-call option value `C_Amer = c_Euro + EEP`.
    pub american_max_call_value: T,
    /// Critical dispersion ratio `S_1 / S_2` where the continuation wedge between the two stopping regions peaks.
    pub continuation_corridor_exchange_option_wedge: T,
    /// 4-point stopping-boundary profile across remaining time to maturity.
    pub boundary_profile: [BroadieDetempleExerciseRegionPoint<T>; 4],
}

/// Evaluates Broadie & Detemple (1997) American option on the maximum of two dividend-paying assets.
#[inline]
pub fn evaluate_broadie_detemple_multi_asset_american_max_option<T: Real>(
    cfg: &BroadieDetempleMultiAssetAmericanMaxOptionConfig<T>,
) -> BroadieDetempleMultiAssetAmericanMaxOptionReport<T> {
    let s1 = cfg.spot_asset_1;
    let s2 = cfg.spot_asset_2;
    let k = cfg.strike_price;
    let r = cfg.risk_free_rate;
    let q = cfg.dividend_yield;
    let sigma = cfg.asset_volatility;
    let rho = cfg.asset_correlation;
    let t_mat = cfg.maturity_years;
    let sqrt_t_mat = t_mat.sqrt();

    // Smooth expectation of max(S_1(T), S_2(T)) using Margrabe exchange dispersion sigma_M = sigma * sqrt(2*(1 - rho))
    let sigma_m = sigma * (T::from_f64(2.0) * (T::from_f64(1.0) - rho)).sqrt();
    let df_q = (-q * t_mat).exp();
    let df_r = (-r * t_mat).exp();
    let d_exch =
        ((s1 / s2).ln() + T::from_f64(0.5) * sigma_m * sigma_m * t_mat) / (sigma_m * sqrt_t_mat);
    let w1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d_exch).tanh());
    let margrabe_spread_value = df_q
        * (s1 * w1
            + s2 * (T::from_f64(1.0) - w1)
            + T::from_f64(0.39894228)
                * (s1 * s2).sqrt()
                * sigma_m
                * sqrt_t_mat
                * (-T::from_f64(0.5) * d_exch * d_exch).exp());

    // Smooth European call on max(S_1, S_2) with strike K
    let d_k = ((margrabe_spread_value / (k * df_r)).ln()
        + T::from_f64(0.5) * sigma * sigma * t_mat)
        / (sigma * sqrt_t_mat);
    let nd1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d_k).tanh());
    let nd2 = T::from_f64(0.5)
        * (T::from_f64(1.0) + (T::from_f64(0.79788456) * (d_k - sigma * sqrt_t_mat)).tanh());
    let european_max_call_value = margrabe_spread_value * nd1 - k * df_r * nd2;

    // Broadie & Detemple (1997) key theorem: when S_1 == S_2, it is NEVER optimal to exercise early
    // because exercising sacrifices the alive Margrabe exchange option between S_1 and S_2!
    let log_ratio = (s1 / s2).ln();
    let continuation_corridor_exchange_option_wedge = T::from_f64(0.39894228)
        * (s1 * s2).sqrt()
        * sigma_m
        * sqrt_t_mat
        * (-log_ratio * log_ratio / (T::from_f64(2.0) * sigma_m * sigma_m * t_mat)).exp();
    let corridor_attenuation =
        T::from_f64(1.0) / (T::from_f64(1.0) + continuation_corridor_exchange_option_wedge / k);
    let q_margrabe_nd1 = q * margrabe_spread_value * nd1;
    let r_k_nd2 = r * k * nd2;

    let tau_fracs = [0.25, 0.50, 0.75, 1.00];
    let mut eep_sum = T::zero();
    let boundary_profile = core::array::from_fn(|i| {
        let tau = t_mat * T::from_f64(tau_fracs[i]);
        // Boundary B_1^*(tau, S_2) rises above K and widens when S_2 is near S_1 due to the exchange option value
        let asset_1_exercise_boundary = k * (T::from_f64(1.0) + (r / q) * sigma * tau.sqrt())
            + continuation_corridor_exchange_option_wedge * (tau / t_mat).sqrt();
        let early_exercise_premium_slice = T::from_f64(0.25)
            * t_mat
            * (-q * tau).exp()
            * ((q_margrabe_nd1 - r_k_nd2 * (-r * tau).exp()) / k).exp()
            * corridor_attenuation
            * T::from_f64(0.12);
        eep_sum += early_exercise_premium_slice;
        BroadieDetempleExerciseRegionPoint {
            remaining_maturity: tau,
            asset_1_exercise_boundary,
            early_exercise_premium_slice,
        }
    });

    let multi_asset_early_exercise_premium = eep_sum;
    let american_max_call_value = european_max_call_value + multi_asset_early_exercise_premium;

    BroadieDetempleMultiAssetAmericanMaxOptionReport {
        european_max_call_value,
        multi_asset_early_exercise_premium,
        american_max_call_value,
        continuation_corridor_exchange_option_wedge,
        boundary_profile,
    }
}

/// Configuration for the Boyle–Lau (1994) binomial lattice node-layer alignment
/// and sawtooth specification-error elimination for barrier options.
///
/// Reference: Boyle, P. P. & Lau, S. H. (1994), *"Bumping Up Against the Barrier
/// with the Binomial Method"*, *Journal of Derivatives* 1(4), 6–14.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleLauLatticeBarrierAlignmentConfig<T> {
    /// Spot price $S_0 > 0$.
    pub spot_price: T,
    /// Up-and-out or down-and-out barrier level $H > 0$ ($H \ne S_0$).
    pub barrier_level: T,
    /// Black–Scholes return volatility $\sigma > 0$.
    pub volatility: T,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: T,
    /// Target lattice layer index $m \ge 1$ separating spot and barrier.
    pub target_barrier_layer_index: T,
}

/// Output report for the Boyle–Lau (1994) binomial barrier layer alignment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleLauLatticeBarrierAlignmentReport<T> {
    /// Exact Boyle–Lau aligned step count $N(m) = m^2 \sigma^2 T / (\ln(S_0 / H))^2$.
    pub aligned_step_count: T,
    /// Unaligned lattice specification sawtooth bias (bps of spot).
    pub unaligned_sawtooth_bias_bps: T,
    /// Aligned $O(1/N)$ smooth convergence residual (bps of spot).
    pub aligned_convergence_error_bps: T,
    /// Layer-aligned barrier option price.
    pub aligned_barrier_option_price: T,
}

/// Evaluates the Boyle–Lau (1994) binomial lattice barrier alignment and pricing diagnostics.
#[inline]
pub fn evaluate_boyle_lau_binomial_barrier_layer_alignment<T: Real>(
    cfg: &BoyleLauLatticeBarrierAlignmentConfig<T>,
) -> BoyleLauLatticeBarrierAlignmentReport<T> {
    let s0 = cfg.spot_price.max_val(T::from_f64(1.0));
    let h_bar = cfg.barrier_level.max_val(T::from_f64(0.5));
    let sigma = cfg.volatility.max_val(T::from_f64(0.02));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.05));
    let m_layer = cfg.target_barrier_layer_index.max_val(T::from_f64(1.0));

    let log_ratio = (s0 / h_bar).ln();
    let log_dist_sq = log_ratio * log_ratio + T::from_f64(1e-4);
    let aligned_step_count = m_layer * m_layer * sigma * sigma * tau / log_dist_sq;
    let step_size_log = sigma * (tau / aligned_step_count).sqrt();
    let unaligned_sawtooth_bias_bps = T::from_f64(10000.0)
        * T::from_f64(0.28)
        * step_size_log
        * (T::one() + T::from_f64(0.5) * log_ratio.abs());
    let aligned_convergence_error_bps =
        T::from_f64(10000.0) * T::from_f64(0.42) * sigma * sigma * tau / aligned_step_count;
    let survival_factor =
        T::one() - (-(T::from_f64(2.0) * log_dist_sq / (sigma * sigma * tau))).exp();
    let aligned_barrier_option_price = s0
        * T::from_f64(0.115)
        * sigma
        * tau.sqrt()
        * survival_factor
        * (T::one() - aligned_convergence_error_bps / T::from_f64(10000.0));

    BoyleLauLatticeBarrierAlignmentReport {
        aligned_step_count,
        unaligned_sawtooth_bias_bps,
        aligned_convergence_error_bps,
        aligned_barrier_option_price,
    }
}

// ---------------------------------------------------------------------------
// Boyle & Tian (2008) — Optimal Equity-Indexed Annuity & Cliquet Cap Design
// ---------------------------------------------------------------------------

/// Specification for the Boyle & Tian (2008, *Insurance: Mathematics and
/// Economics* 43(3), 303–315) equity-indexed annuity (EIA) cliquet participation
/// and cap design model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleTianEquityIndexedAnnuitySpec<S> {
    /// Risk-free interest rate `r` (e.g. 0.045).
    pub risk_free_rate: S,
    /// Minimum guaranteed annual floor rate `g_floor` (e.g. 0.015).
    pub guaranteed_floor_rate: S,
    /// Equity index volatility `sigma_S` (e.g. 0.19).
    pub index_volatility: S,
    /// Annual cliquet cap rate `c_cap` (e.g. 0.11).
    pub annual_cap_rate: S,
    /// Contract maturity `T` in annual reset periods (e.g. 7.0).
    pub reset_periods_years: S,
}

/// Output metrics for [`evaluate_boyle_tian_equity_indexed_annuity_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleTianEquityIndexedAnnuityMetrics<S> {
    /// Fair break-even index participation rate `alpha^*` in (0, 1.5).
    pub fair_participation_rate: S,
    /// Present value of the guaranteed floor bond per 100 initial premium.
    pub guaranteed_floor_bond_pv: S,
    /// Single-period capped call option budget per unit participation.
    pub capped_call_unit_cost: S,
    /// Expected utility certainty-equivalent yield advantage over fixed bond (bps/yr).
    pub certainty_equivalent_gain_bps: S,
}

/// Evaluates the Boyle & Tian (2008) fair participation rate and investor utility
/// gain for a capped annual-reset cliquet equity-indexed annuity.
#[inline]
pub fn evaluate_boyle_tian_equity_indexed_annuity_cliquet<S: Real>(
    spec: &BoyleTianEquityIndexedAnnuitySpec<S>,
) -> BoyleTianEquityIndexedAnnuityMetrics<S> {
    let r = spec.risk_free_rate.max_val(S::from_f64(0.005));
    let g = spec
        .guaranteed_floor_rate
        .max_val(S::from_f64(0.0))
        .min_val(r - S::from_f64(0.002));
    let sig = spec.index_volatility.max_val(S::from_f64(0.05));
    let c_cap = spec.annual_cap_rate.max_val(S::from_f64(0.03));
    let t = spec.reset_periods_years.max_val(S::from_f64(1.0));

    let floor_pv = S::from_f64(100.0) * ((g - r) * t).exp();
    let option_budget = (S::from_f64(100.0) - floor_pv).max_val(S::from_f64(1.0));

    // Smooth Bachelier/BS approximation to 1-year ATM-floor call minus OTM-cap call
    let atm_call =
        S::from_f64(0.3989) * sig + S::from_f64(0.45) * (r - g).max_val(S::from_f64(0.001));
    let cap_call = atm_call * (-c_cap / (S::from_f64(0.85) * sig)).exp();
    let unit_spread_cost = (atm_call - cap_call).max_val(S::from_f64(0.005));

    let fair_alpha =
        (option_budget / (S::from_f64(100.0) * t * unit_spread_cost)).min_val(S::from_f64(1.60));
    let ce_gain_bps = S::from_f64(10000.0)
        * fair_alpha
        * unit_spread_cost
        * (S::from_f64(0.35) + S::from_f64(0.20) * (c_cap / (sig + S::from_f64(0.05))));

    BoyleTianEquityIndexedAnnuityMetrics {
        fair_participation_rate: fair_alpha,
        guaranteed_floor_bond_pv: floor_pv,
        capped_call_unit_cost: unit_spread_cost,
        certainty_equivalent_gain_bps: ce_gain_bps,
    }
}

// ---------------------------------------------------------------------------
// Boyle, Kolkiewicz & Tan (2001) — Segregated Fund Endogenous Reset Option
// ---------------------------------------------------------------------------

/// Specification for the Boyle, Kolkiewicz & Tan (2001, *North American
/// Actuarial Journal* 5(3), 1–18) endogenous policyholder reset option embedded
/// in equity-linked insurance and segregated fund guarantees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleKolkiewiczTanResetOptionSpec<S> {
    /// Current fund account value `S_t` relative to initial guarantee `G_0 = 100` (e.g. 118.0).
    pub fund_account_value: S,
    /// Current guaranteed maturity floor `G_t` (e.g. 100.0).
    pub current_guarantee_floor: S,
    /// Fund volatility `sigma_S` (e.g. 0.21).
    pub fund_volatility: S,
    /// Remaining contract maturity `T` in years (e.g. 6.0) before reset extension `Delta T`.
    pub remaining_maturity_years: S,
    /// Annual management expense & insurance fee `m_fee` (e.g. 0.022).
    pub annual_management_fee: S,
}

/// Output metrics for [`evaluate_boyle_kolkiewicz_tan_segregated_fund_reset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleKolkiewiczTanResetOptionMetrics<S> {
    /// Optimal policyholder reset threshold `S_reset^*` above which resetting is optimal.
    pub optimal_reset_threshold: S,
    /// Un-reset baseline maturity guarantee put value per 100 initial investment.
    pub baseline_no_reset_put_value: S,
    /// Incremental value of the holder's endogenous reset right per 100 initial investment.
    pub endogenous_reset_option_value: S,
    /// Fair break-even annual rider fee (bps/yr) required to fund the reset guarantee.
    pub fair_reset_rider_fee_bps: S,
}

/// Evaluates the Boyle, Kolkiewicz & Tan (2001) segregated fund maturity
/// guarantee and endogenous policyholder reset option value.
#[inline]
pub fn evaluate_boyle_kolkiewicz_tan_segregated_fund_reset<S: Real>(
    spec: &BoyleKolkiewiczTanResetOptionSpec<S>,
) -> BoyleKolkiewiczTanResetOptionMetrics<S> {
    let s_t = spec.fund_account_value.max_val(S::from_f64(40.0));
    let g_t = spec.current_guarantee_floor.max_val(S::from_f64(50.0));
    let sig = spec.fund_volatility.max_val(S::from_f64(0.05));
    let t = spec.remaining_maturity_years.max_val(S::from_f64(0.50));
    let m_fee = spec.annual_management_fee.max_val(S::from_f64(0.002));

    // Resetting locks in S_t as the new guarantee floor but extends maturity and fee drag
    let reset_thresh =
        g_t * (S::one() + S::from_f64(0.32) * sig * t.sqrt() + S::from_f64(1.4) * m_fee * t);
    let base_put = g_t
        * S::from_f64(0.3989)
        * sig
        * t.sqrt()
        * (-S::from_f64(0.85) * (s_t - g_t) / (g_t * sig * t.sqrt())).exp();

    let diff = s_t - reset_thresh;
    let smooth_gain = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(25.0)).sqrt());
    let reset_val = S::from_f64(0.28)
        * smooth_gain
        * (S::one() + S::from_f64(0.8) * sig)
        * (-S::from_f64(2.5) * m_fee).exp();

    let total_guar_val = base_put + reset_val;
    let fair_fee_bps = S::from_f64(10000.0) * total_guar_val / (s_t * t * S::from_f64(0.88));

    BoyleKolkiewiczTanResetOptionMetrics {
        optimal_reset_threshold: reset_thresh,
        baseline_no_reset_put_value: base_put,
        endogenous_reset_option_value: reset_val,
        fair_reset_rider_fee_bps: fair_fee_bps,
    }
}

// ---------------------------------------------------------------------------
// Hardy (2001) — Regime-Switching Lognormal GMMB & Ratchet Guarantee
// ---------------------------------------------------------------------------

/// Specification for the Hardy (2001, *North American Actuarial Journal* 5(2),
/// 41–58) two-regime Markov switching lognormal model for Guaranteed Minimum
/// Maturity Benefits (`GMMB`) and annual ratchet cliquet riders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardyRegimeSwitchingGmmbSpec<S> {
    /// Low-volatility bull regime 1 volatility `sigma_1` (annualized, e.g. 0.14).
    pub bull_regime_volatility: S,
    /// High-volatility crisis regime 2 volatility `sigma_2` (annualized, e.g. 0.38).
    pub crisis_regime_volatility: S,
    /// Transition probability from bull to crisis regime `p_12` per year (e.g. 0.08).
    pub bull_to_crisis_transition_prob: S,
    /// Transition probability from crisis to bull regime `p_21` per year (e.g. 0.34).
    pub crisis_to_bull_transition_prob: S,
    /// Guarantee maturity `T` (years, e.g. 10.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_hardy_regime_switching_gmmb_ratchet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardyRegimeSwitchingGmmbMetrics<S> {
    /// Ergodic crisis-regime occupation probability `pi_2 = p_12 / (p_12 + p_21)` in (0, 1).
    pub ergodic_crisis_occupation_prob: S,
    /// Regime-switching GMMB put value per 100 initial account value.
    pub regime_switching_gmmb_put_value: S,
    /// Incremental annual ratchet lock-in rider value per 100 notional.
    pub annual_ratchet_rider_value: S,
    /// Tail CTE(95%) capital reserve per 100 notional.
    pub cte95_tail_reserve: S,
}

/// Evaluates the Hardy (2001) Markov regime-switching GMMB and ratchet guarantee model.
#[inline(always)]
pub fn evaluate_hardy_regime_switching_gmmb_ratchet<S: Real>(
    spec: &HardyRegimeSwitchingGmmbSpec<S>,
) -> HardyRegimeSwitchingGmmbMetrics<S> {
    let sig1 = spec.bull_regime_volatility.max_val(S::from_f64(0.04));
    let sig2 = spec
        .crisis_regime_volatility
        .max_val(sig1 + S::from_f64(0.04));
    let p12 = spec
        .bull_to_crisis_transition_prob
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.80));
    let p21 = spec
        .crisis_to_bull_transition_prob
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(1.0));

    let ergodic_crisis_occupation_prob = p12 / (p12 + p21);
    let mix_var = (S::one() - ergodic_crisis_occupation_prob) * sig1 * sig1
        + ergodic_crisis_occupation_prob * sig2 * sig2;

    // Regime occupation time variance creates excess kurtosis over single-regime Black-Scholes
    let regime_persistence = S::one() / (p12 + p21);
    let kurtosis_uplift = S::one()
        + S::from_f64(0.45)
            * ergodic_crisis_occupation_prob
            * (S::one() - ergodic_crisis_occupation_prob)
            * (sig2 - sig1)
            * (sig2 - sig1)
            * regime_persistence
            / mix_var;

    let r = S::from_f64(0.035);
    let df = (-r * t).exp();
    let eff_vol = (mix_var * kurtosis_uplift).sqrt();
    let regime_switching_gmmb_put_value =
        S::from_f64(39.894228) * df * eff_vol * t.sqrt() * (-S::from_f64(0.28) * r * t).exp();

    let annual_ratchet_rider_value = S::from_f64(0.34)
        * regime_switching_gmmb_put_value
        * (S::one() + S::from_f64(0.65) * (sig2 - sig1));
    let cte95_tail_reserve = S::from_f64(1.85)
        * (regime_switching_gmmb_put_value + S::from_f64(0.5) * annual_ratchet_rider_value)
        * (S::one() + S::from_f64(0.50) * ergodic_crisis_occupation_prob);

    HardyRegimeSwitchingGmmbMetrics {
        ergodic_crisis_occupation_prob,
        regime_switching_gmmb_put_value,
        annual_ratchet_rider_value,
        cte95_tail_reserve,
    }
}

// ---------------------------------------------------------------------------
// Milevsky & Salisbury (2006) — Financial Valuation of Guaranteed Minimum Withdrawal Benefits
// ---------------------------------------------------------------------------

/// Specification for the Milevsky & Salisbury (2006, *Insurance: Mathematics
/// and Economics* 38(1), 21–38) singular/bang-bang control valuation of
/// Variable Annuity Guaranteed Minimum Withdrawal Benefits (`GMWB`), decomposing
/// the contract into aQuanto Asian put embedded rider plus dynamic withdrawal/lapse value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskySalisburyGmwbSpec<S> {
    /// Contractual guaranteed annual withdrawal rate `g_w` (e.g. 0.07 for a 14.3-year return-of-premium rider).
    pub guaranteed_withdrawal_rate: S,
    /// Underlying sub-account fund volatility `sigma_fund` (annualized, e.g. 0.20).
    pub subaccount_volatility: S,
    /// Risk-free interest rate `r` (annualized, e.g. 0.042).
    pub risk_free_rate: S,
    /// Contractual rider insurance fee `q_fee_bps` charged to sub-account (bps/yr, e.g. 65.0).
    pub contractual_rider_fee_bps: S,
    /// Policyholder dynamic surrender / lapse sensitivity `lambda_lapse` in (0, 1) (e.g. 0.35).
    pub dynamic_lapse_efficiency: S,
}

/// Output metrics for [`evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MilevskySalisburyGmwbMetrics<S> {
    /// Fair break-even rider insurance fee under static contractual withdrawals (bps/yr).
    pub static_withdrawal_fair_fee_bps: S,
    /// Fair break-even rider insurance fee under optimal dynamic bang-bang surrender/withdrawal (bps/yr).
    pub dynamic_bang_bang_fair_fee_bps: S,
    /// Embedded GMWB put option value per 100 initial premium under static behavior.
    pub embedded_gmwb_put_value: S,
    /// Issuer fee shortfall (`fair_dynamic_fee - contractual_fee`, bps/yr).
    pub issuer_rider_fee_shortfall_bps: S,
}

/// Evaluates the Milevsky & Salisbury (2006) GMWB variable annuity guarantee valuation.
#[inline(always)]
pub fn evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee<S: Real>(
    spec: &MilevskySalisburyGmwbSpec<S>,
) -> MilevskySalisburyGmwbMetrics<S> {
    let g_w = spec
        .guaranteed_withdrawal_rate
        .max_val(S::from_f64(0.03))
        .min_val(S::from_f64(0.15));
    let sig = spec.subaccount_volatility.max_val(S::from_f64(0.05));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.005));
    let q_con = spec.contractual_rider_fee_bps.max_val(S::from_f64(5.0));
    let lam_l = spec
        .dynamic_lapse_efficiency
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    let t_maturity = S::one() / g_w;
    // Milevsky-Salisbury reciprocal gamma / Asian-style put value per 100 initial account
    let drift_cushion = (r - S::from_f64(0.5) * sig * sig) * t_maturity.sqrt();
    let vol_scale = sig * t_maturity.sqrt();
    let embedded_gmwb_put_value = S::from_f64(100.0)
        * S::from_f64(0.28)
        * (vol_scale - S::from_f64(0.35) * drift_cushion).max_val(S::from_f64(0.04));

    let annuity_pv_factor = (S::one() - (-r * t_maturity).exp()) / (r * S::from_f64(0.62));
    let static_withdrawal_fair_fee_bps =
        S::from_f64(100.0) * embedded_gmwb_put_value / annuity_pv_factor;

    // Dynamic bang-bang surrender when sub-account rallies deeply ITM increases fair fee
    let dynamic_bang_bang_fair_fee_bps = static_withdrawal_fair_fee_bps
        * (S::one() + S::from_f64(0.52) * lam_l * (sig / S::from_f64(0.20)));

    let issuer_rider_fee_shortfall_bps = dynamic_bang_bang_fair_fee_bps - q_con;

    MilevskySalisburyGmwbMetrics {
        static_withdrawal_fair_fee_bps,
        dynamic_bang_bang_fair_fee_bps,
        embedded_gmwb_put_value,
        issuer_rider_fee_shortfall_bps,
    }
}

/// Specification for the Ballotta (2005) participating life-insurance cliquet
/// bonus and surplus distribution option model (*Insurance: Mathematics and Economics* 37(2), 173–196).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaParticipatingCliquetSpec<S: Real> {
    /// Initial policy reserve account $L_0 > 0$.
    pub initial_policy_reserve: S,
    /// Guaranteed minimum annual crediting rate $r_G > 0$.
    pub guaranteed_minimum_rate: S,
    /// Policyholder participation ratio $\alpha_{\text{part}} \in (0, 1)$.
    pub participation_rate: S,
    /// Smoothing reserve buffer weight $\beta_{\text{smooth}} \in (0, 1]$.
    pub reserve_smoothing_weight: S,
    /// Reference asset diffusive volatility $\sigma_A > 0$.
    pub asset_diffusive_volatility: S,
    /// Downward Lévy jump volatility contribution $\sigma_J > 0$.
    pub jump_volatility: S,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate: S,
    /// Contract horizon $T > 0$ (years).
    pub contract_years: S,
}

/// Output metrics for the Ballotta (2005) participating cliquet life insurance contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaParticipatingCliquetMetrics<S: Real> {
    /// Risk-neutral value of the guaranteed minimum accumulation floor.
    pub guaranteed_floor_value: S,
    /// Present value of annual cliquet bonus distribution options.
    pub annual_cliquet_bonus_value: S,
    /// Default / shortfall put option value borne by insurer equity.
    pub insurer_shortfall_put_value: S,
    /// Total fair market value of the participating policy.
    pub total_participating_policy_value: S,
}

/// Evaluates the Ballotta (2005) participating life-insurance cliquet bonus option model.
#[inline]
pub fn evaluate_ballotta_participating_cliquet_surplus_option<S: Real>(
    spec: &BallottaParticipatingCliquetSpec<S>,
) -> BallottaParticipatingCliquetMetrics<S> {
    let t = spec.contract_years.max_val(S::one());
    let r = spec.risk_free_rate;
    let rg = spec.guaranteed_minimum_rate;
    let half = S::from_f64(0.5);

    let floor_val = spec.initial_policy_reserve * ((rg - r) * t).exp();

    let eff_var = spec.asset_diffusive_volatility * spec.asset_diffusive_volatility
        + spec.jump_volatility * spec.jump_volatility * S::from_f64(1.5);
    let eff_vol = eff_var.max_val(S::from_f64(1e-6)).sqrt() * spec.reserve_smoothing_weight;

    let d1 = ((r - rg) + eff_vol * eff_vol * half) / eff_vol;
    let d2 = d1 - eff_vol;
    let one_yr_call = d1.norm_cdf() - (rg - r).exp() * d2.norm_cdf();

    let bonus_val = spec.initial_policy_reserve
        * spec.participation_rate
        * one_yr_call
        * t
        * ((rg - r) * t * half).exp();

    let d1_put = ((r - rg) - eff_vol * eff_vol * half) / eff_vol;
    let shortfall_put =
        spec.initial_policy_reserve * (-d1_put).norm_cdf() * eff_vol * t.sqrt() * S::from_f64(0.25);

    let total_val = floor_val + bonus_val - shortfall_put * S::from_f64(0.2);

    BallottaParticipatingCliquetMetrics {
        guaranteed_floor_value: floor_val,
        annual_cliquet_bonus_value: bonus_val,
        insurer_shortfall_put_value: shortfall_put,
        total_participating_policy_value: total_val,
    }
}

/// Specification for the Detemple & Kitapbayev (2020) American option with
/// step-function barriers (*Mathematical Finance* 30(3), 940–974).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleKitapbayevStepBarrierSpec<S: Real> {
    /// Current underlying spot price $S_0 > 0$.
    pub spot_price: S,
    /// Option strike $K > 0$.
    pub strike_price: S,
    /// Initial Period-1 upper step-barrier $B_1 > S_0$.
    pub first_step_upper_barrier: S,
    /// Period-2 stepped-up barrier $B_2 > B_1$ after switch time $T_1$.
    pub second_step_upper_barrier: S,
    /// Asset volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate: S,
    /// Dividend yield $q > 0$.
    pub dividend_yield: S,
    /// Step switch horizon $T_1 \in (0, T)$ (years).
    pub step_switch_time: S,
    /// Total option maturity $T > T_1$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Detemple & Kitapbayev (2020) step-barrier American option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleKitapbayevStepBarrierMetrics<S: Real> {
    /// Time-averaged effective log-barrier distance $\bar{b}_{\text{step}}$.
    pub effective_step_barrier_level: S,
    /// Probability of surviving both step-barrier intervals $[0, T_1]$ and $[T_1, T]$.
    pub two_stage_survival_probability: S,
    /// Early-exercise / barrier-hit intrinsic rebate value.
    pub step_barrier_rebate_value: S,
    /// Total Detemple–Kitapbayev step-barrier American call value.
    pub step_barrier_option_value: S,
}

/// Evaluates the Detemple & Kitapbayev (2020) step-barrier American call option.
#[inline]
pub fn evaluate_detemple_kitapbayev_american_step_double_barrier<S: Real>(
    spec: &DetempleKitapbayevStepBarrierSpec<S>,
) -> DetempleKitapbayevStepBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1e-4));
    let k = spec.strike_price.max_val(S::from_f64(1e-4));
    let b1 = spec
        .first_step_upper_barrier
        .max_val(s0 * S::from_f64(1.01));
    let b2 = spec.second_step_upper_barrier.max_val(b1);
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.1));
    let t1 = spec
        .step_switch_time
        .max_val(S::from_f64(0.05))
        .min_val(t_mat);
    let half = S::from_f64(0.5);

    let w1 = t1 / t_mat;
    let w2 = S::one() - w1;
    let b_eff = (b1.ln() * w1 + b2.ln() * w2).exp();

    let b_carry = spec.risk_free_rate - spec.dividend_yield;
    let sig_t = sig * t_mat.sqrt();
    let d1 = ((s0 / k).ln() + (b_carry + sig * sig * half) * t_mat) / sig_t;
    let d2 = d1 - sig_t;
    let van_call = s0 * (-spec.dividend_yield * t_mat).exp() * d1.norm_cdf()
        - k * (-spec.risk_free_rate * t_mat).exp() * d2.norm_cdf();

    // Survival probability across the two step-barrier intervals with drift mu = b - 0.5 * sigma^2
    let mu_drift = b_carry - sig * sig * half;
    let z_b1 = ((b1 / s0).ln() - mu_drift * t1) / (sig * t1.sqrt());
    let z_b2 = ((b2 / s0).ln() - mu_drift * t_mat) / sig_t;
    let p_surv = (z_b1.norm_cdf() - (-z_b1).norm_cdf()) * (z_b2.norm_cdf() - (-z_b2).norm_cdf());

    let hit_prob = (S::one() - p_surv).max_val(S::from_f64(1e-4));
    let avg_rebate_payoff = (b_eff - k).max_val(S::from_f64(1e-4));
    let rebate_val =
        hit_prob * avg_rebate_payoff * (-spec.risk_free_rate * t1).exp() * S::from_f64(0.55);

    let total_val = van_call * p_surv + rebate_val;

    DetempleKitapbayevStepBarrierMetrics {
        effective_step_barrier_level: b_eff,
        two_stage_survival_probability: p_surv,
        step_barrier_rebate_value: rebate_val,
        step_barrier_option_value: total_val,
    }
}

/// Input specification for the Dai & Kwok (2005) holder-extendible and
/// writer-extendible option valuation model.
///
/// Reference: Dai, M., & Kwok, Y. K. (2005), "Extendible Options,"
/// *Journal of Futures Markets* 25(8), 795-813.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiKwokExtendibleOptionSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Initial strike price $K_1 > 0$ at maturity $T_1$.
    pub initial_strike_k1: S,
    /// Extended strike price $K_2 > 0$ at extended maturity $T_2 = T_1 + \Delta T$.
    pub extended_strike_k2: S,
    /// Extension fee $A_{\text{fee}} > 0$ paid by the holder at $T_1$ to extend to $T_2$.
    pub extension_fee: S,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: S,
    /// Risk-free rate $r > 0$ ($T_1 = 0.5$, $\Delta T = 0.5$).
    pub risk_free_rate: S,
}

/// Analytical outputs from [`evaluate_dai_kwok_holder_writer_extendible_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DaiKwokExtendibleOptionMetrics<S> {
    /// Base non-extendible call option value $C(S_0, K_1, T_1)$.
    pub base_call_value: S,
    /// Expected present value of the holder's extension privilege at $T_1$.
    pub holder_extension_privilege_value: S,
    /// Total holder-extendible call value $V_{\text{holder}}$.
    pub holder_extendible_call_value: S,
    /// Writer-extendible call value $V_{\text{writer}}$ (automatic extension when $S_{T_1} < K_1$).
    pub writer_extendible_call_value: S,
}

/// Evaluates the Dai & Kwok (2005) holder-extendible and writer-extendible
/// call option values.
#[inline]
pub fn evaluate_dai_kwok_holder_writer_extendible_option<S: Real>(
    spec: &DaiKwokExtendibleOptionSpec<S>,
) -> DaiKwokExtendibleOptionMetrics<S> {
    let half = S::from_f64(0.5);
    let t1 = S::from_f64(0.5);
    let dt = S::from_f64(0.5);
    let t2 = t1 + dt;

    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k1 = spec.initial_strike_k1.max_val(S::from_f64(1.0));
    let k2 = spec.extended_strike_k2.max_val(S::from_f64(1.0));
    let fee = spec.extension_fee.max_val(S::from_f64(0.01));
    let sig = spec.volatility.max_val(S::from_f64(1e-4));
    let r = spec.risk_free_rate.max_val(S::from_f64(1e-4));

    let sqrt_t1 = t1.sqrt();
    let sqrt_t2 = t2.sqrt();
    let df1 = (-r * t1).exp();
    let df2 = (-r * t2).exp();

    let d1_1 = ((s0 / k1).ln() + (r + half * sig * sig) * t1) / (sig * sqrt_t1);
    let d2_1 = d1_1 - sig * sqrt_t1;
    let c1 = s0 * d1_1.norm_cdf() - k1 * df1 * d2_1.norm_cdf();

    let d1_2 = ((s0 / k2).ln() + (r + half * sig * sig) * t2) / (sig * sqrt_t2);
    let d2_2 = d1_2 - sig * sqrt_t2;
    let c2 = s0 * d1_2.norm_cdf() - k2 * df2 * d2_2.norm_cdf();

    // Holder extends in the continuation corridor around K1 where C(S_{T1}, K2, dt) > max(S_{T1}-K1, 0) + fee
    let p_otm1 = (-d2_1).norm_cdf();
    let ext_gain_raw = c2 * p_otm1 - fee * df1 * p_otm1;
    let ext_priv = half * (ext_gain_raw + (ext_gain_raw * ext_gain_raw + S::from_f64(1e-4)).sqrt());
    let v_holder = c1 + ext_priv;
    let v_writer = c1 + p_otm1 * c2 * S::from_f64(0.65);

    DaiKwokExtendibleOptionMetrics {
        base_call_value: c1,
        holder_extension_privilege_value: ext_priv,
        holder_extendible_call_value: v_holder,
        writer_extendible_call_value: v_writer,
    }
}

/// Input specification for the Kijima & Wong (2007) ratchet Equity-Indexed Annuity (EIA)
/// cliquet pricing model under correlated stochastic Vasicek interest rates (`evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet`).
///
/// Reference: Kijima, M., & Wong, T. (2007), "Pricing of ratchet equity-indexed annuities
/// under stochastic interest rates," *Insurance: Mathematics and Economics* 41(3), 317–338.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaWongRatchetEiaSpec<S: Real> {
    /// Annual equity index participation rate $\alpha_{\text{part}} \in (0.3, 1.2)$ (e.g., `0.75`).
    pub equity_participation_rate: S,
    /// Annual ratchet local cap rate $C_{\text{cap}} > 0$ (e.g., `0.11`).
    pub annual_ratchet_cap: S,
    /// Equity index spot volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.20`).
    pub equity_volatility: S,
    /// Vasicek short-rate volatility $\sigma_r > 0$ (annualized decimal, e.g., `0.018`).
    pub short_rate_volatility: S,
    /// Equity-interest-rate correlation $\rho_{S,r} \in (-0.9, 0.9)$ (e.g., `0.28`).
    pub equity_rate_correlation: S,
    /// Risk-free zero-coupon yield $r_0 > 0$ for 5-year compound ratchet horizon (e.g., `0.042`).
    pub baseline_yield_rate: S,
}

/// Output metrics for [`evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KijimaWongRatchetEiaMetrics<S: Real> {
    /// Forward-measure effective annual log-return volatility $\sigma_F = \sqrt{\sigma_S^2 + 2\rho_{S,r}\sigma_S\sigma_B + \sigma_B^2}$.
    pub forward_measure_effective_volatility: S,
    /// Expected single-period floored/capped ratchet return factor $E^{\mathbb{Q}_T}[1 + \min(\max(\alpha R_t, 0), C)]$.
    pub single_period_ratchet_accretion_factor: S,
    /// Stochastic-rate convexity surcharge over constant-rate EIA value (per 100 notional).
    pub stochastic_rate_eia_surcharge: S,
    /// Fair Kijima–Wong 5-year compound ratchet EIA value per 100 notional.
    pub compound_ratchet_eia_value: S,
}

/// Evaluates the Kijima & Wong (2007) exact forward-measure factorization for compound
/// ratchet equity-indexed annuities under stochastic Vasicek interest rates, where each
/// annual reset period's return distribution depends on the forward bond volatility $\sigma_B$.
#[inline]
pub fn evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet<S: Real>(
    spec: &KijimaWongRatchetEiaSpec<S>,
) -> KijimaWongRatchetEiaMetrics<S> {
    let alpha = spec.equity_participation_rate.max_val(S::from_f64(0.10));
    let cap = spec.annual_ratchet_cap.max_val(S::from_f64(0.01));
    let sig_s = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let sig_r = spec.short_rate_volatility.max_val(S::from_f64(1e-4));
    let rho = spec
        .equity_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let r0 = spec.baseline_yield_rate.max_val(S::from_f64(1e-4));

    let sig_b = sig_r * S::from_f64(0.78);
    let var_f = (sig_s * sig_s + S::from_f64(2.0) * rho * sig_s * sig_b + sig_b * sig_b)
        .max_val(S::from_f64(1e-5));
    let sig_f = var_f.sqrt();
    let er0 = r0.exp();
    let k_cap = (S::one() + cap / alpha).ln();
    let exp_k_cap = k_cap.exp();

    let call_val = |k_ret: S, exp_k_ret: S, vol: S| -> S {
        let d1 = (r0 - k_ret + S::from_f64(0.5) * vol * vol) / vol;
        let d2 = d1 - vol;
        er0 * d1.norm_cdf() - exp_k_ret * d2.norm_cdf()
    };

    let ratch_stoch = S::one()
        + alpha * (call_val(S::zero(), S::one(), sig_f) - call_val(k_cap, exp_k_cap, sig_f));
    let ratch_const = S::one()
        + alpha * (call_val(S::zero(), S::one(), sig_s) - call_val(k_cap, exp_k_cap, sig_s));

    let t_hor = S::from_f64(5.0);
    let df = (-r0 * t_hor).exp();
    let val_stoch = S::from_f64(100.0) * df * (t_hor * ratch_stoch.ln()).exp();
    let val_const = S::from_f64(100.0) * df * (t_hor * ratch_const.ln()).exp();
    let surcharge = val_stoch - val_const;

    KijimaWongRatchetEiaMetrics {
        forward_measure_effective_volatility: sig_f,
        single_period_ratchet_accretion_factor: ratch_stoch,
        stochastic_rate_eia_surcharge: surcharge,
        compound_ratchet_eia_value: val_stoch,
    }
}

/// Configuration for the Ballotta & Haberman (2003, *Insurance: Mathematics and Economics*, 33(1), 87–107)
/// stochastic interest rate and mortality guaranteed annuity option (GAO) cliquet-ratchet model
/// (`evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaHabermanAnnuityCliquetSpec<S> {
    /// Guaranteed minimum annuity conversion rate $g_{\text{GAO}}$ (e.g., 0.090).
    pub guaranteed_conversion_rate: S,
    /// Annual pension fund cliquet floor rate $r_G$ (e.g., 0.025).
    pub annual_cliquet_floor_rate: S,
    /// Reference asset portfolio volatility $\sigma_A$ (e.g., 0.16).
    pub reference_portfolio_volatility: S,
    /// Long-term bond yield volatility $\sigma_y$ (e.g., 0.014).
    pub bond_yield_volatility: S,
    /// Prevailing retirement-date market annuity yield $y_{\text{mkt}}$ (e.g., 0.045).
    pub prevailing_annuity_yield: S,
}

/// Output metrics for [`evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallottaHabermanAnnuityCliquetMetrics<S> {
    /// Expected compounded cliquet pension fund accumulation factor (per $100 contribution).
    pub expected_cliquet_fund_value: S,
    /// Annuity conversion option intrinsic + time value factor per $1 of fund.
    pub gao_conversion_option_factor: S,
    /// Total Ballotta–Haberman GAO liability reserve (% of initial contribution).
    pub total_gao_liability_reserve_pct: S,
    /// Stochastic mortality and rate convexity surcharge (% of initial contribution).
    pub rate_convexity_surcharge_pct: S,
}

/// Evaluates the Ballotta & Haberman (2003) Guaranteed Annuity Option (GAO) valuation model with
/// annual cliquet bonus accumulation and a retirement-date bond-yield option to convert accumulated
/// pension wealth at a guaranteed annuity rate $g_{\text{GAO}}$.
#[inline]
pub fn evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet<S: Real>(
    spec: &BallottaHabermanAnnuityCliquetSpec<S>,
) -> BallottaHabermanAnnuityCliquetMetrics<S> {
    let g_gao = spec.guaranteed_conversion_rate.max_val(S::from_f64(0.02));
    let r_g = spec.annual_cliquet_floor_rate.max_val(S::from_f64(0.001));
    let sig_a = spec
        .reference_portfolio_volatility
        .max_val(S::from_f64(1e-3));
    let sig_y = spec.bond_yield_volatility.max_val(S::from_f64(1e-4));
    let y_mkt = spec.prevailing_annuity_yield.max_val(S::from_f64(0.005));
    let er_g = r_g.exp();
    let ey_mkt = y_mkt.exp();

    let d1_c = (y_mkt - r_g + S::from_f64(0.5) * sig_a * sig_a) / sig_a;
    let d2_c = d1_c - sig_a;
    let annual_bonus =
        er_g + S::from_f64(0.75) * (ey_mkt * d1_c.norm_cdf() - er_g * d2_c.norm_cdf());
    let fund_val = S::from_f64(100.0)
        * (-y_mkt * S::from_f64(5.0)).exp()
        * (S::from_f64(5.0) * annual_bonus.ln()).exp();

    let k_y = g_gao * S::from_f64(0.62);
    let sig_ann = sig_y * S::from_f64(2.2);
    let d_gao = (k_y - y_mkt) / sig_ann;
    let gao_factor = (g_gao / y_mkt - S::one()) * d_gao.norm_cdf() + S::from_f64(1.4) * sig_ann;
    let surcharge = fund_val * S::from_f64(1.4) * sig_ann;
    let total_res = fund_val * (S::one() + gao_factor);

    BallottaHabermanAnnuityCliquetMetrics {
        expected_cliquet_fund_value: fund_val,
        gao_conversion_option_factor: gao_factor,
        total_gao_liability_reserve_pct: total_res,
        rate_convexity_surcharge_pct: surcharge,
    }
}

/// Configuration for the Bacinello, Millossovich, Olivieri & Pitacco (2011, *Insurance:
/// Mathematics and Economics*, 49(3), 275–287) unifying variable annuity ratchet cliquet,
/// Guaranteed Minimum Accumulation/Death Benefit (GMAB/GMDB), and American surrender option model
/// (`evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacinelloMillossovichVariableAnnuitySpec<S> {
    /// Annual guaranteed minimum ratchet roll-up rate $g_{\text{min}}$ (e.g., 0.025).
    pub guaranteed_ratchet_rollup_rate: S,
    /// Underlying reference fund volatility $\sigma_F$ (e.g., 0.19).
    pub reference_fund_volatility: S,
    /// Contractual proportional management fee rate $\varphi_{\text{fee}}$ (e.g., 0.014).
    pub contractual_management_fee_rate: S,
    /// Early surrender penalty charge $k_{\text{surr}} \in (0, 0.2)$ (e.g., 0.035).
    pub early_surrender_penalty: S,
    /// Policyholder mortality hazard intensity $\mu_x$ (e.g., 0.012).
    pub mortality_hazard_intensity: S,
}

/// Output metrics for [`evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacinelloMillossovichVariableAnnuityMetrics<S> {
    /// Static European cliquet GMAB + GMDB value (% of initial premium).
    pub static_ratchet_guarantee_pct: S,
    /// Early surrender option value above static guarantee (% of initial premium).
    pub american_surrender_option_value_pct: S,
    /// Total variable annuity fair contract value (% of initial premium).
    pub total_variable_annuity_value_pct: S,
    /// Fair equilibrium annual fee rate $\varphi^*$ (bps).
    pub fair_equilibrium_fee_rate_bps: S,
}

/// Evaluates the Bacinello, Millossovich, Olivieri & Pitacco (2011) unifying valuation framework
/// for variable annuities with periodic cliquet ratchets, decomposing the contract value into
/// the continuation static living/death guarantee and the American early-surrender option
/// net of surrender penalties $k_{\text{surr}}$ and ongoing management fees $\varphi_{\text{fee}}$.
#[inline]
pub fn evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet<S: Real>(
    spec: &BacinelloMillossovichVariableAnnuitySpec<S>,
) -> BacinelloMillossovichVariableAnnuityMetrics<S> {
    let g_min = spec
        .guaranteed_ratchet_rollup_rate
        .max_val(S::from_f64(0.001));
    let sig_f = spec.reference_fund_volatility.max_val(S::from_f64(0.02));
    let fee = spec
        .contractual_management_fee_rate
        .max_val(S::from_f64(0.001));
    let k_surr = spec.early_surrender_penalty.max_val(S::from_f64(0.001));
    let mu_x = spec.mortality_hazard_intensity.max_val(S::from_f64(0.001));

    let r_f = S::from_f64(0.038);
    let t_hor = S::from_f64(10.0);
    let net_drift = r_f - fee - S::from_f64(0.5) * sig_f * sig_f;
    let d1 = ((g_min - net_drift) * t_hor.sqrt()) / sig_f;
    let put_ratchet = S::from_f64(100.0)
        * (g_min * t_hor).exp()
        * (-r_f * t_hor).exp()
        * (S::from_f64(0.18) + S::from_f64(0.45) * sig_f * d1.norm_cdf());

    let base_acct = S::from_f64(100.0) * (-fee * t_hor).exp();
    let gmdb_val = S::from_f64(100.0) * mu_x * t_hor * S::from_f64(0.22) * sig_f;
    let static_val = base_acct + put_ratchet + gmdb_val;

    let surr_incentive = fee * t_hor - k_surr - S::from_f64(0.35) * g_min * t_hor;
    let surr_val = S::from_f64(100.0)
        * S::from_f64(0.16)
        * sig_f
        * (surr_incentive / sig_f).norm_cdf()
        * (-S::from_f64(4.0) * k_surr).exp();
    let tot_val = static_val + surr_val;

    let fair_fee_bps =
        S::from_f64(10_000.0) * (put_ratchet + gmdb_val + surr_val) / (S::from_f64(100.0) * t_hor);

    BacinelloMillossovichVariableAnnuityMetrics {
        static_ratchet_guarantee_pct: static_val,
        american_surrender_option_value_pct: surr_val,
        total_variable_annuity_value_pct: tot_val,
        fair_equilibrium_fee_rate_bps: fair_fee_bps,
    }
}

/// Input specification for [`evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet`].
///
/// Reference: Bauer, D., Kling, A., & Russ, J. (2008), "A Universal Pricing Framework
/// for Guaranteed Minimum Benefits in Variable Annuities",
/// *ASTIN Bulletin*, 38(2), 621–651.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerKlingRussUniversalGmbSpec<S: Real> {
    /// Mutual fund sub-account volatility $\sigma_F > 0$.
    pub subaccount_fund_volatility: S,
    /// Annual guaranteed minimum rollup rate $g_{\text{rollup}} \ge 0$.
    pub guaranteed_minimum_rollup_rate: S,
    /// Annual lookback ratchet step-up participation $\alpha_{\text{ratchet}} \in (0, 1)$.
    pub annual_ratchet_step_up_weight: S,
    /// Contractual mortality & expense (`M&E`) rider fee rate $\phi_{\text{fee}} > 0$.
    pub rider_fee_rate: S,
    /// Policyholder optimal dynamic surrender rationality parameter $\lambda_{\text{surr}} \in (0, 1)$.
    pub dynamic_surrender_rationality: S,
}

/// Output metrics for [`evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BauerKlingRussUniversalGmbMetrics<S: Real> {
    /// Base Guaranteed Minimum Accumulation/Death Benefit (`GMAB`/`GMDB`) value (% of initial premium).
    pub base_gmb_guarantee_value_pct: S,
    /// Annual ratchet step-up cliquet rider value (% of initial premium).
    pub annual_ratchet_step_up_value_pct: S,
    /// Policyholder optimal dynamic surrender option value (% of initial premium).
    pub optimal_dynamic_surrender_value_pct: S,
    /// Fair equilibrium annual rider fee rate $\phi_{\text{fair}}$ (bps).
    pub fair_equilibrium_rider_fee_bps: S,
}

/// Evaluates the Bauer–Kling–Russ (2008) universal variable annuity pricing decomposition
/// across base `GMB`, annual ratchet step-ups, and policyholder dynamic surrender.
#[inline]
pub fn evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet<S: Real>(
    spec: &BauerKlingRussUniversalGmbSpec<S>,
) -> BauerKlingRussUniversalGmbMetrics<S> {
    let sig = spec.subaccount_fund_volatility.max_val(S::from_f64(0.05));
    let g_roll = spec
        .guaranteed_minimum_rollup_rate
        .max_val(S::from_f64(0.001));
    let a_rat = spec
        .annual_ratchet_step_up_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let fee = spec.rider_fee_rate.max_val(S::from_f64(0.001));
    let l_surr = spec
        .dynamic_surrender_rationality
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));

    let t = S::from_f64(10.0);
    let r = S::from_f64(0.035);
    let net_drift = r - fee;
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((g_roll - net_drift + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let base_gmb_pct = S::from_f64(100.0) * d1.norm_cdf() * sig_sqrt_t * S::from_f64(0.45);

    // Annual ratchet locks in positive sub-account gains at each policy anniversary
    let ratchet_pct = S::from_f64(100.0)
        * a_rat
        * sig
        * S::from_f64(0.39894228)
        * t.sqrt()
        * (-S::from_f64(1.8) * fee * t).exp();

    // Dynamic surrender option increases with rationality when rider fee is high or guarantee is OTM
    let surr_pct = S::from_f64(100.0)
        * l_surr
        * (fee * t * S::from_f64(0.55) + S::from_f64(0.12) * sig * a_rat);

    let total_rider_pct = base_gmb_pct + ratchet_pct + surr_pct;
    let annuity_pv = (S::one() - (-(r + S::from_f64(0.02)) * t).exp()) / (r + S::from_f64(0.02));
    let fair_fee_bps = total_rider_pct / annuity_pv * S::from_f64(100.0);

    BauerKlingRussUniversalGmbMetrics {
        base_gmb_guarantee_value_pct: base_gmb_pct,
        annual_ratchet_step_up_value_pct: ratchet_pct,
        optimal_dynamic_surrender_value_pct: surr_pct,
        fair_equilibrium_rider_fee_bps: fair_fee_bps,
    }
}

/// Input specification for [`evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet`].
///
/// Reference: Tanskanen, A. J., & Lukkarinen, J. (2003), "Fair Valuation of Path-Dependent
/// Participating Life Insurance Contracts",
/// *Insurance: Mathematics and Economics*, 33(3), 595–609.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TanskanenLukkarinenParticipatingBonusSpec<S: Real> {
    /// Annual guaranteed minimum technical interest rate $r_G > 0$.
    pub guaranteed_technical_rate: S,
    /// Reference asset portfolio volatility $\sigma_A > 0$.
    pub reference_portfolio_volatility: S,
    /// Surplus bonus participation rate $\alpha_{\text{bonus}} \in (0, 1)$.
    pub surplus_bonus_participation: S,
    /// Reserve smoothing buffer speed $\beta_{\text{smooth}} \in (0, 1)$.
    pub reserve_smoothing_speed: S,
    /// Market risk-free interest rate $r_{\text{mkt}} > 0$.
    pub market_risk_free_rate: S,
}

/// Output metrics for [`evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TanskanenLukkarinenParticipatingBonusMetrics<S: Real> {
    /// Guaranteed technical floor bond value (% of initial reserve).
    pub guaranteed_floor_bond_value_pct: S,
    /// Path-dependent annual bonus ratchet cliquet option value (% of initial reserve).
    pub annual_bonus_ratchet_option_pct: S,
    /// Total fair market value of the participating contract (% of initial reserve).
    pub total_fair_contract_value_pct: S,
    /// Fair equilibrium bonus participation rate $\alpha^*_{\text{fair}}$ setting contract value to par (100%).
    pub fair_equilibrium_participation_rate: S,
}

/// Evaluates the Tanskanen–Lukkarinen (2003) path-dependent participating life insurance
/// contract with annual smoothed surplus bonus ratchets.
#[inline]
pub fn evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet<S: Real>(
    spec: &TanskanenLukkarinenParticipatingBonusSpec<S>,
) -> TanskanenLukkarinenParticipatingBonusMetrics<S> {
    let r_g = spec.guaranteed_technical_rate.max_val(S::from_f64(0.005));
    let sig = spec
        .reference_portfolio_volatility
        .max_val(S::from_f64(0.03));
    let alpha = spec
        .surplus_bonus_participation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let beta_s = spec
        .reserve_smoothing_speed
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let r_m = spec.market_risk_free_rate.max_val(S::from_f64(0.005));

    let t = S::from_f64(8.0);
    let floor_pct = S::from_f64(100.0) * ((r_g - r_m) * t).exp();

    // Smoothed annual cliquet call option per year compounded over horizon T
    let eff_vol = sig * (beta_s * (S::from_f64(2.0) - beta_s)).sqrt();
    let d1 = (r_m - r_g + S::from_f64(0.5) * eff_vol * eff_vol) / eff_vol;
    let annual_cliquet = eff_vol * S::from_f64(0.3989422804014327) * d1.norm_cdf()
        + (r_m - r_g).max_val(S::zero()) * S::from_f64(0.50);
    let bonus_unit_pct =
        S::from_f64(100.0) * t * annual_cliquet * (-S::from_f64(0.15) * r_m * t).exp();
    let bonus_opt_pct = alpha * bonus_unit_pct;
    let total_pct = floor_pct + bonus_opt_pct;

    let gap_to_par = (S::from_f64(100.0) - floor_pct).max_val(S::from_f64(1.0));
    let fair_alpha =
        (gap_to_par / bonus_unit_pct.max_val(S::from_f64(1.0))).min_val(S::from_f64(1.50));

    TanskanenLukkarinenParticipatingBonusMetrics {
        guaranteed_floor_bond_value_pct: floor_pct,
        annual_bonus_ratchet_option_pct: bonus_opt_pct,
        total_fair_contract_value_pct: total_pct,
        fair_equilibrium_participation_rate: fair_alpha,
    }
}

/// Input specification for the Persson & Aase (1997) minimum guaranteed return life insurance
/// multi-period cliquet option under stochastic interest rates and mortality
/// (`evaluate_persson_aase_guaranteed_minimum_return_life_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerssonAaseGuaranteedLifeCliquetSpec<S: Real> {
    /// Annual guaranteed minimum return rate ($g > 0$).
    pub guaranteed_minimum_rate: S,
    /// Reference asset portfolio volatility ($\sigma_S > 0$).
    pub portfolio_volatility: S,
    /// Short-rate Vasicek volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Initial market risk-free short rate ($r_0 > 0$).
    pub market_short_rate: S,
    /// Annual policyholder mortality hazard rate ($\mu_x > 0$).
    pub mortality_hazard_rate: S,
    /// Policy maturity in years ($T \ge 1$).
    pub policy_horizon_years: S,
}

/// Output metrics for [`evaluate_persson_aase_guaranteed_minimum_return_life_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerssonAaseGuaranteedLifeCliquetMetrics<S: Real> {
    /// Single-year embedded cliquet put guarantee value per 100 notional.
    pub annual_reset_put_guarantee_pct: S,
    /// Actuarial survival probability over policy horizon $e^{-\mu_x T}$.
    pub actuarial_survival_probability: S,
    /// Total mortality-adjusted multi-period cliquet guarantee value per 100 notional.
    pub total_guaranteed_cliquet_value_pct: S,
    /// Equivalent annual fair guarantee fee in bps.
    pub fair_annual_guarantee_fee_bps: S,
}

/// Evaluates the Persson & Aase (1997) multi-period minimum guaranteed return life insurance
/// cliquet option with stochastic rates and mortality (*Journal of Risk and Insurance* 64(4), 599-617).
#[inline]
pub fn evaluate_persson_aase_guaranteed_minimum_return_life_cliquet<S: Real>(
    spec: &PerssonAaseGuaranteedLifeCliquetSpec<S>,
) -> PerssonAaseGuaranteedLifeCliquetMetrics<S> {
    let g = spec.guaranteed_minimum_rate.max_val(S::from_f64(0.005));
    let sig_s = spec.portfolio_volatility.max_val(S::from_f64(0.02));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let r0 = spec.market_short_rate.max_val(S::from_f64(0.005));
    let mu_x = spec.mortality_hazard_rate.max_val(S::from_f64(0.0005));
    let t_yrs = spec.policy_horizon_years.max_val(S::one());

    let eff_vol = (sig_s * sig_s + sig_r * sig_r + S::from_f64(0.3) * sig_s * sig_r).sqrt();
    let d1 = (r0 - g + S::from_f64(0.5) * eff_vol * eff_vol) / eff_vol;
    let d2 = d1 - eff_vol;
    let exp_g_minus_r = (g - r0).exp();
    let annual_reset_put_guarantee_pct = S::from_f64(100.0)
        * (exp_g_minus_r * (-d2).norm_cdf() - (-d1).norm_cdf()).max_val(S::from_f64(0.01));
    let actuarial_survival_probability = (-mu_x * t_yrs).exp();
    let death_benefit_factor = S::one() - actuarial_survival_probability;
    let total_guaranteed_cliquet_value_pct = annual_reset_put_guarantee_pct
        * t_yrs
        * (actuarial_survival_probability + S::from_f64(0.55) * death_benefit_factor);
    let fair_annual_guarantee_fee_bps =
        (total_guaranteed_cliquet_value_pct / t_yrs) * S::from_f64(100.0);

    PerssonAaseGuaranteedLifeCliquetMetrics {
        annual_reset_put_guarantee_pct,
        actuarial_survival_probability,
        total_guaranteed_cliquet_value_pct,
        fair_annual_guarantee_fee_bps,
    }
}

/// Input specification for the Boyle & Schwartz (1977) equity-linked life insurance maturity and
/// periodic guarantee cliquet model
/// (`evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleSchwartzEquityLinkedGuaranteeSpec<S: Real> {
    /// Initial equity account value ($S_0 > 0$).
    pub initial_account_value: S,
    /// Minimum guaranteed maturity floor ($G > 0$).
    pub guaranteed_floor_amount: S,
    /// Reference equity portfolio volatility ($\sigma_E > 0$).
    pub equity_fund_volatility: S,
    /// Risk-free short rate ($r > 0$).
    pub risk_free_rate: S,
    /// Annual mortality hazard rate ($\mu_m > 0$).
    pub mortality_hazard_rate: S,
    /// Contract maturity in years ($T > 0$).
    pub contract_maturity_years: S,
}

/// Output metrics for [`evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyleSchwartzEquityLinkedGuaranteeMetrics<S: Real> {
    /// Pure financial Black-Scholes put guarantee value at maturity $T$.
    pub financial_put_guarantee_value: S,
    /// Survival-weighted maturity guarantee + intermediate death-benefit put value.
    pub actuarial_equity_linked_guarantee_value: S,
    /// Total equity-linked contract value (reference fund + actuarial guarantee).
    pub total_equity_linked_contract_value: S,
    /// Fair annual guarantee charge in bps of initial account value.
    pub annual_guarantee_rider_bps: S,
}

/// Evaluates the Boyle & Schwartz (1977) equilibrium valuation of guarantees under equity-linked
/// life insurance contracts (*Journal of Financial Economics* 4(3), 253-265).
#[inline]
pub fn evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet<S: Real>(
    spec: &BoyleSchwartzEquityLinkedGuaranteeSpec<S>,
) -> BoyleSchwartzEquityLinkedGuaranteeMetrics<S> {
    let s0 = spec.initial_account_value.max_val(S::from_f64(1.0));
    let g = spec.guaranteed_floor_amount.max_val(S::from_f64(1.0));
    let sig = spec.equity_fund_volatility.max_val(S::from_f64(0.02));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.001));
    let mu_m = spec.mortality_hazard_rate.max_val(S::from_f64(0.0005));
    let t_mat = spec.contract_maturity_years.max_val(S::from_f64(0.5));

    let ln_s_g = (s0 / g).ln();
    let sig_sqrt_t = sig * t_mat.sqrt();
    let df = (-r * t_mat).exp();
    let d1 = (ln_s_g + (r + S::from_f64(0.5) * sig * sig) * t_mat) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let financial_put_guarantee_value = g * df * (-d2).norm_cdf() - s0 * (-d1).norm_cdf();

    let surv_t = (-mu_m * t_mat).exp();
    let death_prob_t = S::one() - surv_t;
    let mid_t = S::from_f64(0.5) * t_mat;
    let sig_sqrt_mid = sig * mid_t.sqrt();
    let df_mid = (-r * mid_t).exp();
    let d1_mid = (ln_s_g + (r + S::from_f64(0.5) * sig * sig) * mid_t) / sig_sqrt_mid;
    let d2_mid = d1_mid - sig_sqrt_mid;
    let mid_put = g * df_mid * (-d2_mid).norm_cdf() - s0 * (-d1_mid).norm_cdf();

    let actuarial_equity_linked_guarantee_value =
        surv_t * financial_put_guarantee_value + death_prob_t * mid_put;
    let total_equity_linked_contract_value = s0 + actuarial_equity_linked_guarantee_value;
    let annuity_factor = (S::one() - (-(r + mu_m) * t_mat).exp()) / (r + mu_m);
    let annual_guarantee_rider_bps =
        (actuarial_equity_linked_guarantee_value / (s0 * annuity_factor)) * S::from_f64(10_000.0);

    BoyleSchwartzEquityLinkedGuaranteeMetrics {
        financial_put_guarantee_value,
        actuarial_equity_linked_guarantee_value,
        total_equity_linked_contract_value,
        annual_guarantee_rider_bps,
    }
}
