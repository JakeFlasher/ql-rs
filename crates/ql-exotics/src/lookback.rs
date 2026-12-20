//! Continuous and discretely monitored lookback options.
//! Formulas follow the Goldman--Sosin--Gatto and Conze--Viswanathan
//! implementations used by QuantLib's analytic lookback engines.

use crate::digital_american::exp_power_times_norm_cdf;
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_math::norm_cdf;

const BGK_BETA: f64 = 0.5825971579390107;

#[inline]
fn degenerate_std<T: Real>(vol: T, expiry: T) -> bool {
    expiry.val() <= 0.0
        || vol.val() <= 0.0
        || (vol * vol).val() <= f64::MIN_POSITIVE
        || (vol.abs() * expiry.max_val(T::zero()).sqrt()).val() <= 1e-150
}

#[inline]
pub(super) fn intrinsic_payoff<T: Real>(lhs: T, rhs: T, option_type: OptionType) -> T {
    if option_type.is_call() {
        (lhs - rhs).max_val(T::zero())
    } else {
        (rhs - lhs).max_val(T::zero())
    }
}

#[inline]
fn degenerate_floating_lookback<T: Real>(
    spot: T,
    extremum: T,
    rate: T,
    dividend: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    if expiry.val() <= 0.0 {
        return intrinsic_payoff(spot, extremum, option_type);
    }
    let fwd = spot * ((rate - dividend) * expiry).exp();
    let dr = (-rate * expiry).exp();
    if option_type.is_call() {
        (fwd - extremum.min_val(spot).min_val(fwd)).max_val(T::zero()) * dr
    } else {
        (extremum.max_val(spot).max_val(fwd) - fwd).max_val(T::zero()) * dr
    }
}

#[inline]
fn degenerate_fixed_lookback<T: Real>(
    spot: T,
    extremum: T,
    strike: T,
    rate: T,
    dividend: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    if expiry.val() <= 0.0 {
        return intrinsic_payoff(extremum, strike, option_type);
    }
    let fwd = spot * ((rate - dividend) * expiry).exp();
    let dr = (-rate * expiry).exp();
    if option_type.is_call() {
        (extremum.max_val(spot).max_val(fwd) - strike).max_val(T::zero()) * dr
    } else {
        (strike - extremum.min_val(spot).min_val(fwd)).max_val(T::zero()) * dr
    }
}

/// Taylor coefficients `[g_1, ..., g_7]` of `g(lambda) = exp(alpha * lambda) * Phi(y0 + c * lambda)`
/// around `lambda = 0`, where `g(lambda) = Phi(y0) + sum_{m=1}^7 g_m * lambda^m + O(lambda^8)`.
#[inline]
fn exp_cdf_taylor_coeffs<T: Real>(alpha: T, y0: T, c: T) -> [T; 7] {
    let c0 = y0.norm_cdf();
    let n0 = y0.norm_pdf();
    let y2 = y0 * y0;
    let c2 = c * c;
    let c3 = c2 * c;
    let c4 = c2 * c2;
    let c5 = c4 * c;
    let c6 = c3 * c3;
    let c7 = c6 * c;
    let a = [
        c0,
        c * n0,
        -y0 * c2 * n0 * 0.5,
        (y2 - T::one()) * c3 * n0 / 6.0,
        y0 * (T::from_f64(3.0) - y2) * c4 * n0 / 24.0,
        (y2 * (y2 - T::from_f64(6.0)) + T::from_f64(3.0)) * c5 * n0 / 120.0,
        -y0 * (y2 * (y2 - T::from_f64(10.0)) + T::from_f64(15.0)) * c6 * n0 / 720.0,
        (y2 * (y2 * (y2 - T::from_f64(15.0)) + T::from_f64(45.0)) - T::from_f64(15.0)) * c7 * n0
            / 5040.0,
    ];
    let mut e = [T::one(); 8];
    for j in 1..=7 {
        e[j] = e[j - 1] * alpha / (j as f64);
    }
    let mut g = [T::zero(); 7];
    for m in 1..=7 {
        let mut sum = T::zero();
        for k in 0..=m {
            sum += e[m - k] * a[k];
        }
        g[m - 1] = sum;
    }
    g
}

/// Evaluates `(exp(-lns * lambda) * Phi(y0 + c1 * lambda) - exp(0.5 * std^2 * lambda) * Phi(y0 - c1 * lambda)) / lambda`
/// via its analytic Hermite-exponential Taylor series around `lambda = 0`.
#[inline]
fn lookback_carry_quotient_taylor<T: Real>(lambda: T, lns: T, std: T, y0: T, c1: T) -> T {
    let g1 = exp_cdf_taylor_coeffs(-lns, y0, c1);
    let g2 = exp_cdf_taylor_coeffs(T::from_f64(0.5) * std * std, y0, -c1);
    let mut acc = g1[6] - g2[6];
    for m in (0..6).rev() {
        acc = acc * lambda + (g1[m] - g2[m]);
    }
    acc
}

#[inline]
fn use_lookback_taylor(lambda_abs: f64, lns_abs: f64, std_val: f64) -> bool {
    let scale = lns_abs.max(0.5 * std_val * std_val).max(std_val).max(1.0);
    lambda_abs < 2.5e-2 && lambda_abs * scale < 0.15
}

/// Floating-strike continuous lookback. `extremum` is the running minimum
/// for a call and the running maximum for a put.
#[allow(clippy::too_many_arguments)]
pub fn price_floating_lookback_continuous<T: Real>(
    spot: T,
    extremum: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    if degenerate_std(vol, expiry) {
        return degenerate_floating_lookback(spot, extremum, rate, dividend, expiry, option_type);
    }
    let eta = if option_type.is_call() { 1.0 } else { -1.0 };
    let std = vol * expiry.sqrt();
    let lambda = T::from_f64(2.0) * (rate - dividend) / (vol * vol);
    let s = spot / extremum;
    let lns = s.ln();
    let d0 = lns / std + T::from_f64(0.5) * std;
    let d1 = d0 + T::from_f64(0.5) * lambda * std;
    let et = T::from_f64(eta);
    let n1 = (et * d1).norm_cdf();
    let n2 = (et * (d1 - std)).norm_cdf();
    let n4 = (-et * d1).norm_cdf();
    let dr = (-rate * expiry).exp();
    let dq = (-dividend * expiry).exp();
    let ratio = if use_lookback_taylor(lambda.val().abs(), lns.val().abs(), std.val()) {
        let y0 = -et * d0;
        let c1 = et * std * 0.5;
        lookback_carry_quotient_taylor(lambda, lns, std, y0, c1)
    } else {
        (exp_power_times_norm_cdf(-lambda * lns, et * (-d1 + lambda * std)) - dq / dr * n4) / lambda
    };
    T::from_f64(eta) * (spot * dq * n1 - extremum * dr * n2 + spot * dr * ratio)
}

/// Fixed-strike continuous lookback. `extremum` is the running maximum for a
/// call and running minimum for a put (the convention used by QuantLib).
#[allow(clippy::too_many_arguments)]
pub fn price_fixed_lookback_continuous<T: Real>(
    spot: T,
    extremum: T,
    strike: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    if degenerate_std(vol, expiry) {
        return degenerate_fixed_lookback(
            spot,
            extremum,
            strike,
            rate,
            dividend,
            expiry,
            option_type,
        );
    }
    let eta = if option_type.is_call() { 1.0 } else { -1.0 };
    let std = vol * expiry.sqrt();
    let lambda = T::from_f64(2.0) * (rate - dividend) / (vol * vol);
    let dr = (-rate * expiry).exp();
    let dq = (-dividend * expiry).exp();
    let a_term = |m: T| {
        let ss = spot / m;
        let lns = ss.ln();
        let d0 = lns / std + T::from_f64(0.5) * std;
        let d1 = d0 + T::from_f64(0.5) * lambda * std;
        let et = T::from_f64(eta);
        let n1 = (et * d1).norm_cdf();
        let n2 = (et * (d1 - std)).norm_cdf();
        let n4 = (et * d1).norm_cdf();
        let ratio = if use_lookback_taylor(lambda.val().abs(), lns.val().abs(), std.val()) {
            let y0 = et * d0;
            let c1 = -et * std * 0.5;
            lookback_carry_quotient_taylor(lambda, lns, std, y0, c1)
        } else {
            (exp_power_times_norm_cdf(-lambda * lns, et * (d1 - lambda * std)) - dq / dr * n4)
                / lambda
        };
        T::from_f64(eta) * (spot * dq * n1 - m * dr * n2 - spot * dr * ratio)
    };
    if option_type.is_call() {
        if strike.val() <= extremum.val() {
            a_term(extremum) + T::from_f64(eta) * dr * (extremum - strike)
        } else {
            a_term(strike)
        }
    } else if strike.val() >= extremum.val() {
        a_term(extremum) + T::from_f64(eta) * dr * (extremum - strike)
    } else {
        a_term(strike)
    }
}

/// BGK continuity-corrected discrete floating lookback.  `observations` is
/// the number of monitoring dates over the option life.
#[allow(clippy::too_many_arguments)]
pub fn price_floating_lookback_discrete<T: Real>(
    spot: T,
    extremum: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
    observations: usize,
) -> T {
    // Apply the same non-positive/underflowing diffusion continuation before
    // evaluating the discrete BGK monitoring shift.
    if degenerate_std(vol, expiry) {
        return degenerate_floating_lookback(spot, extremum, rate, dividend, expiry, option_type);
    }
    let dt = expiry / observations.max(1) as f64;
    let shift = vol * dt.sqrt() * BGK_BETA;
    let exp_shift = shift.exp();
    let exp_neg_shift = T::one() / exp_shift;
    let dr = (-rate * expiry).exp();
    let dq = (-dividend * expiry).exp();
    if option_type.is_call() {
        let m0 = extremum.min_val(spot);
        let k_adj = m0 * exp_neg_shift;
        spot * dq - m0 * dr
            + exp_shift
                * price_fixed_lookback_continuous(
                    spot,
                    spot,
                    k_adj,
                    rate,
                    dividend,
                    vol,
                    expiry,
                    OptionType::Put,
                )
    } else {
        let m0 = extremum.max_val(spot);
        let k_adj = m0 * exp_shift;
        m0 * dr - spot * dq
            + exp_neg_shift
                * price_fixed_lookback_continuous(
                    spot,
                    spot,
                    k_adj,
                    rate,
                    dividend,
                    vol,
                    expiry,
                    OptionType::Call,
                )
    }
}

/// BGK continuity-corrected discrete fixed lookback.
#[allow(clippy::too_many_arguments)]
pub fn price_fixed_lookback_discrete<T: Real>(
    spot: T,
    extremum: T,
    strike: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
    observations: usize,
) -> T {
    if degenerate_std(vol, expiry) {
        return degenerate_fixed_lookback(
            spot,
            extremum,
            strike,
            rate,
            dividend,
            expiry,
            option_type,
        );
    }
    let dt = expiry / observations.max(1) as f64;
    let shift = vol * dt.sqrt() * BGK_BETA;
    let exp_shift = shift.exp();
    let exp_neg_shift = T::one() / exp_shift;
    if option_type.is_call() {
        let m = extremum.max_val(spot) * exp_shift;
        let k = strike * exp_shift;
        exp_neg_shift
            * price_fixed_lookback_continuous(spot, m, k, rate, dividend, vol, expiry, option_type)
    } else {
        let m = extremum.min_val(spot) * exp_neg_shift;
        let k = strike * exp_neg_shift;
        exp_shift
            * price_fixed_lookback_continuous(spot, m, k, rate, dividend, vol, expiry, option_type)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeynenKatPartialFractionalLookbackSpec<T: Real = f64> {
    pub spot: T,
    pub running_min: T,
    pub running_max: T,
    pub fractional_multiplier_lambda: T,
    pub monitoring_end_t1: T,
    pub maturity_t2: T,
    pub fixed_strike: T,
    pub rate: T,
    pub dividend_yield: T,
    pub volatility: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeynenKatPartialFractionalLookbackReport<T: Real = f64> {
    pub full_floating_lookback_call: T,
    pub fractional_floating_lookback_call: T,
    pub fractional_premium_savings_pct: T,
    pub heynen_kat_partial_window_call: T,
    pub vanilla_bs_call_lower_bound: T,
    pub expected_discounted_high_low_range: T,
    pub hindsight_extreme_spread_option: T,
}
pub fn evaluate_heynen_kat_partial_fractional_lookback_and_extreme_spread<T: Real>(
    s: &HeynenKatPartialFractionalLookbackSpec<T>,
) -> HeynenKatPartialFractionalLookbackReport<T> {
    let t = s.maturity_t2.max_val(T::from_f64(1e-8));
    let t1 = s.monitoring_end_t1.max_val(T::from_f64(1e-8)).min_val(t);
    let df = (-s.rate * t).exp();
    let f = s.spot * ((s.rate - s.dividend_yield) * t).exp();
    let sig = s.volatility.abs().max_val(T::from_f64(1e-8));
    let st = sig * t.sqrt();
    let k_fix = s.fixed_strike.max_val(T::from_f64(1e-8));
    let d1 = ((f / k_fix).ln() + T::from_f64(0.5) * st * st) / st;
    let d2 = d1 - st;
    let van = df * (f * d1.norm_cdf() - k_fix * d2.norm_cdf()).max_val(T::zero());
    let m_min = s.running_min.min_val(s.spot).max_val(T::from_f64(1e-8));
    let m_max = s.running_max.max_val(s.spot);
    let full = price_floating_lookback_continuous(
        s.spot,
        m_min,
        s.rate,
        s.dividend_yield,
        sig,
        t,
        OptionType::Call,
    )
    .max_val(van);
    let lam = s.fractional_multiplier_lambda.max_val(T::one());
    let k_frac = lam * m_min;
    let d1_f = ((f / k_frac).ln() + T::from_f64(0.5) * st * st) / st;
    let d2_f = d1_f - st;
    let van_frac = df * (f * d1_f.norm_cdf() - k_frac * d2_f.norm_cdf()).max_val(T::zero());
    let reflection_bonus = (full - van).max_val(T::zero()) / (lam * lam);
    let frac = (van_frac + reflection_bonus).min_val(full);
    let w_part = (t1 / t).sqrt();
    let partial = van + w_part * (full - van);
    let save =
        (full - frac).max_val(T::zero()) / full.max_val(T::from_f64(1e-8)) * T::from_f64(100.0);
    let float_put = price_floating_lookback_continuous(
        s.spot,
        m_max,
        s.rate,
        s.dividend_yield,
        sig,
        t,
        OptionType::Put,
    );
    let exp_range = full + float_put;
    let fixed_call = price_fixed_lookback_continuous(
        s.spot,
        m_max,
        k_fix,
        s.rate,
        s.dividend_yield,
        sig,
        t,
        OptionType::Call,
    );
    let spread_opt =
        (fixed_call + float_put * (-k_fix / (s.spot + k_fix)).exp()).min_val(exp_range);
    HeynenKatPartialFractionalLookbackReport {
        full_floating_lookback_call: full,
        fractional_floating_lookback_call: frac,
        fractional_premium_savings_pct: save,
        heynen_kat_partial_window_call: partial,
        vanilla_bs_call_lower_bound: van,
        expected_discounted_high_low_range: exp_range,
        hindsight_extreme_spread_option: spread_opt,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheppShiryaevShrevePerpetualRussianSpec<T: Real = f64> {
    pub spot: T,
    pub running_max: T,
    pub fixed_put_strike: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheppShiryaevShrevePerpetualRussianReport<T: Real = f64> {
    pub quadratic_root_gamma1: T,
    pub quadratic_root_gamma2: T,
    pub russian_optimal_stopping_ratio_z_star: T,
    pub russian_critical_spot_boundary: T,
    pub perpetual_russian_option_value: T,
    pub mckean_perpetual_put_free_boundary: T,
    pub mckean_perpetual_american_put_value: T,
    pub smooth_pasting_derivative_residual: T,
}
pub fn price_shepp_shiryaev_shreve_perpetual_russian_and_mckean<T: Real>(
    s: &SheppShiryaevShrevePerpetualRussianSpec<T>,
) -> SheppShiryaevShrevePerpetualRussianReport<T> {
    let sig2 = s.volatility * s.volatility;
    let b = s.risk_free_rate - s.dividend_yield - sig2 / 2.0;
    let disc = (b * b + sig2 * s.risk_free_rate * 2.0)
        .max_val(T::zero())
        .sqrt();
    let g1 = (-b - disc) / sig2.max_val(T::from_f64(1e-10));
    let g2 = (-b + disc) / sig2.max_val(T::from_f64(1e-10));
    let g2_m1 = (g2 - T::one()).max_val(T::from_f64(1e-10));
    let neg_g1 = (-g1).max_val(T::from_f64(1e-10));
    let ratio_roots = (g2 * (T::one() - g1)) / (neg_g1 * g2_m1);
    let z = ratio_roots.pow(-T::one() / (g2 - g1).max_val(T::from_f64(1e-10)));
    let ratio = (s.spot / s.running_max.max_val(T::from_f64(1e-10))).max_val(T::from_f64(1e-10));
    let russian = if ratio.val() <= z.val() {
        s.running_max
    } else {
        let u = ratio / z;
        s.running_max * (g2 * u.pow(g1) - g1 * u.pow(g2)) / (g2 - g1).max_val(T::from_f64(1e-10))
    };
    let boundary = s.fixed_put_strike * g1 / (g1 - T::one());
    let put = if s.spot <= boundary {
        s.fixed_put_strike - s.spot
    } else {
        (s.fixed_put_strike - boundary) * (s.spot / boundary).pow(g1)
    };
    SheppShiryaevShrevePerpetualRussianReport {
        quadratic_root_gamma1: g1,
        quadratic_root_gamma2: g2,
        russian_optimal_stopping_ratio_z_star: z,
        russian_critical_spot_boundary: s.running_max * z,
        perpetual_russian_option_value: russian.max_val(s.running_max),
        mckean_perpetual_put_free_boundary: boundary,
        mckean_perpetual_american_put_value: put.max_val(T::zero()),
        smooth_pasting_derivative_residual: (g1 * (s.fixed_put_strike - boundary) / boundary
            + T::one())
        .abs(),
    }
}
// Haug (2007) & Goldman–Sosin–Gatto (1979) Floating-Strike & Fixed-Strike
// Lookback Option Reflection-Principle Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoldmanSosinGattoLookbackSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub realized_minimum_smin: T,
    pub realized_maximum_smax: T,
    pub fixed_strike_k: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub volatility_sigma: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoldmanSosinGattoLookbackReport<T: Real = f64> {
    pub floating_strike_lookback_call: T,
    pub floating_strike_lookback_put: T,
    pub fixed_strike_lookback_call: T,
    pub reflection_principle_bonus_value: T,
    pub lookback_over_vanilla_ratio: T,
    pub minimum_reset_sensitivity: T,
}

pub fn evaluate_goldman_sosin_gatto_lookback_reflection<T: Real>(
    spec: &GoldmanSosinGattoLookbackSpec<T>,
) -> GoldmanSosinGattoLookbackReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let s_min = spec
        .realized_minimum_smin
        .max_val(T::from_f64(1e-4))
        .min_val(s0);
    let s_max = spec.realized_maximum_smax.max_val(s0);
    let k = spec.fixed_strike_k.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let b = (r - q).max_val(T::from_f64(0.005));
    let v = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let std = v * t.sqrt();

    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let lam = T::from_f64(2.0) * b / (v * v);
    let m_eff = s_max.max_val(k);
    let ln_s0_smin = (s0 / s_min).ln();
    let ln_s0_smax = (s0 / s_max).ln();
    let ln_s0_meff = (s0 / m_eff).ln();
    let b_t = b * t;
    let half_v2_t = T::from_f64(0.5) * v * v * t;

    // Goldman-Sosin-Gatto (1979) / Haug (2007, Ch. 2.1) Floating-Strike Lookback Call:
    let a1 = (ln_s0_smin + b_t + half_v2_t) / std;
    let a2 = a1 - std;
    let a3 = (ln_s0_smin - b_t + half_v2_t) / std;
    let cdf_a1 = norm_cdf(a1);

    let vanilla_smin = s0 * df_q * cdf_a1 - s_min * df_r * norm_cdf(a2);
    let refl_call = (s0 / lam) * ((s0 / s_min).pow(-lam) * df_r * norm_cdf(-a3) - df_q * cdf_a1);
    let c_float = vanilla_smin + refl_call;

    // Floating-Strike Lookback Put (struck at realized maximum S_max):
    let b1 = (ln_s0_smax + b_t + half_v2_t) / std;
    let b2 = b1 - std;
    let b3 = (ln_s0_smax - b_t + half_v2_t) / std;
    let p_float = s_max * df_r * norm_cdf(-b2) - s0 * df_q * norm_cdf(-b1)
        + (s0 / lam) * (df_q * norm_cdf(b1) - (s0 / s_max).pow(-lam) * df_r * norm_cdf(b3));

    // Conze-Viswanathan (1991) Fixed-Strike Lookback Call:
    let e1 = (ln_s0_meff + b_t + half_v2_t) / std;
    let e2 = e1 - std;
    let e3 = (ln_s0_meff - b_t + half_v2_t) / std;
    let cdf_e1 = norm_cdf(e1);
    let c_fixed = (m_eff - k) * df_r + s0 * df_q * cdf_e1 - m_eff * df_r * norm_cdf(e2)
        + (s0 / lam) * (df_q * cdf_e1 - (s0 / m_eff).pow(-lam) * df_r * norm_cdf(e3));

    let ratio = c_float / vanilla_smin.max_val(T::from_f64(1e-4));
    let min_sens = -df_r * norm_cdf(a2);

    GoldmanSosinGattoLookbackReport {
        floating_strike_lookback_call: c_float,
        floating_strike_lookback_put: p_float,
        fixed_strike_lookback_call: c_fixed,
        reflection_principle_bonus_value: refl_call,
        lookback_over_vanilla_ratio: ratio,
        minimum_reset_sensitivity: min_sens,
    }
}
