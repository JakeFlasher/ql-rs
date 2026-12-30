//! Continuous and discretely monitored lookback options.
//! Formulas follow the Goldman--Sosin--Gatto and Conze--Viswanathan
//! implementations used by QuantLib's analytic lookback engines.

use crate::digital_american::touch_probability;
use crate::equity_decision_law::log_ratio;
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_vol::black_scholes_price;

use ql_vol::lookback::DiscreteShift;
pub(crate) use ql_vol::lookback::discrete_shift;

#[inline]
pub(super) fn intrinsic_payoff<T: Real>(lhs: T, rhs: T, option_type: OptionType) -> T {
    if option_type.is_call() {
        (lhs - rhs).max_val(T::zero())
    } else {
        (rhs - lhs).max_val(T::zero())
    }
}

// Keep the product residual when lambda times the historical fixing rounds
// to the same cash value as spot. The option compares these before rounding.
pub(crate) fn locked_floating_payoff<T: Real>(
    spot: T,
    extremum: T,
    lambda: T,
    growth: T,
    width: T,
    discount: T,
    side: OptionType,
) -> T {
    let strike = lambda * extremum;
    let forward = spot * growth.exp();
    let gap = if growth.val().abs() < 0.5 {
        spot.mul_add(growth.exp_m1(), (-lambda).mul_add(extremum, spot))
    } else {
        (-lambda).mul_add(extremum, forward)
    };
    if width.val() == 0. && !width.has_nonzero_derivative_lanes() {
        return discount * intrinsic_payoff(gap, T::zero(), side);
    }
    ql_vol::black76_price_with_difference(
        forward,
        strike,
        gap,
        width,
        T::one(),
        discount,
        side.is_call(),
    )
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
    ql_instruments::price_continuous_lookback(
        spot,
        extremum,
        None,
        rate,
        dividend,
        vol,
        expiry,
        option_type,
    )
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
    ql_instruments::price_continuous_lookback(
        spot,
        extremum,
        Some(strike),
        rate,
        dividend,
        vol,
        expiry,
        option_type,
    )
}

/// Discrete floating lookback. The observed extremum includes spot. A
/// positive count includes the terminal observation, which leaves this
/// payoff unchanged. Apply BGK only if there are intermediate checks.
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
    ql_vol::lookback::discrete(
        spot,
        extremum,
        None,
        rate,
        dividend,
        vol,
        expiry,
        option_type.is_call(),
        T::from_f64(observations as f64),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn floating_lookback_with_shift<T: Real>(
    spot: T,
    extremum: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
    shift: DiscreteShift<T>,
) -> T {
    ql_vol::lookback::floating_with_shift(
        spot,
        extremum,
        rate,
        dividend,
        vol,
        expiry,
        option_type.is_call(),
        shift,
    )
}

/// Discrete fixed lookback. Count future checks after today's observation.
/// A positive count includes expiry. BGK approximates intermediate checks.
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
    ql_vol::lookback::discrete(
        spot,
        extremum,
        Some(strike),
        rate,
        dividend,
        vol,
        expiry,
        option_type.is_call(),
        T::from_f64(observations as f64),
    )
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
    /// Full-life monitoring with the supplied minimum multiplier.
    pub fractional_floating_lookback_call: T,
    pub fractional_premium_savings_pct: T,
    /// Unit multiplier with minimum monitoring through the first date.
    pub heynen_kat_partial_window_call: T,
    /// Call at the fixed strike. A lower bound for the full floating
    /// call when the strike is at least the running minimum.
    pub vanilla_bs_call_lower_bound: T,
    pub expected_discounted_high_low_range: T,
    /// Bermin extreme spread call on the increase in the running maximum
    /// after the first date. The initial maximum belongs to the first period.
    pub hindsight_extreme_spread_option: T,
}
pub fn evaluate_heynen_kat_partial_fractional_lookback_and_extreme_spread<T: Real>(
    s: &HeynenKatPartialFractionalLookbackSpec<T>,
) -> HeynenKatPartialFractionalLookbackReport<T> {
    use crate::partial_lookback_margrabe::{
        ContinuousPartialFloatingLookbackSpec, price_continuous_partial_floating_lookback,
    };
    let t = s.maturity_t2.max_val(T::zero());
    let t1 = s.monitoring_end_t1.max_val(T::zero()).min_val(t);
    let (spot, r, q, v) = (s.spot, s.rate, s.dividend_yield, s.volatility.abs());
    let m_min = s.running_min.min_val(spot);
    let m_max = s.running_max.max_val(spot);
    let full = price_floating_lookback_continuous(spot, m_min, r, q, v, t, OptionType::Call);
    let floating = |lambda: T, end: T| {
        if t.val() == 0. || v.val() == 0. {
            let forward = |time: T| spot * ((r - q) * time).exp();
            let m = m_min.min_val(forward(end));
            return (-r * t).exp() * (forward(t) - lambda * m).max_val(T::zero());
        }
        price_continuous_partial_floating_lookback(&ContinuousPartialFloatingLookbackSpec {
            option_type: OptionType::Call,
            spot,
            minmax: m_min,
            lambda,
            lookback_end: end,
            expiry: t,
            rate: r,
            div_yield: q,
            vol: v,
        })
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let frac = floating(s.fractional_multiplier_lambda.max_val(T::one()), t);
    let partial = floating(T::one(), t1);
    let save = if full.val() == 0. {
        T::zero()
    } else {
        (full - frac) * 100. / full
    };
    let van = black_scholes_price(spot, s.fixed_strike, v, t, r, q, true);
    let float_put = price_floating_lookback_continuous(spot, m_max, r, q, v, t, OptionType::Put);
    let exp_range = full + float_put;
    // (M_second - M_first)^+ = M_total - M_first. Subtract the initial
    // maximum in both options to avoid cancelling two large cash levels.
    let increase = |expiry| {
        price_fixed_lookback_continuous(spot, m_max, m_max, r, q, v, expiry, OptionType::Call)
    };
    let spread_opt = increase(t) - (-r * (t - t1)).exp() * increase(t1);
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
pub(crate) struct RussianValue<T> {
    pub p: T,
    pub n: T,
    pub p_minus_one: T,
    pub ratio: T,
    pub boundary: T,
    pub value: T,
    pub delta_max: T,
}

// Roots p and −n of aγ²+(r−q−a)γ−r. Under the stock numeraire
// and inverse price coordinate the corresponding roots are 1−p, 1+n.
pub(crate) fn perpetual_maximum<T: Real>(spot: T, maximum: T, r: T, q: T, v: T) -> RussianValue<T> {
    let m = maximum.max_val(spot);
    let a = v * v * 0.5;
    let inf = T::from_f64(f64::INFINITY);
    if a.val() == 0. {
        let p = if r.val() > q.val() { r / (r - q) } else { inf };
        let n = if q.val() > r.val() { r / (q - r) } else { inf };
        return RussianValue {
            p,
            n,
            p_minus_one: p - 1.,
            ratio: T::one(),
            boundary: m,
            value: m,
            delta_max: T::one(),
        };
    }
    let drawdown = log_ratio(spot, m);
    if r.val() == 0. {
        let p_minus_one = q / a;
        let p = p_minus_one + 1.;
        let tail = (p * drawdown).exp();
        return RussianValue {
            p,
            n: T::zero(),
            p_minus_one,
            ratio: T::zero(),
            boundary: T::zero(),
            value: m * (T::one() + tail / p_minus_one),
            delta_max: T::one() - tail,
        };
    }
    let b = r - q - a;
    let d = ql_math::scaled_math::hypot(b, v * (r * 2.).sqrt());
    let (p, n) = if b.val() >= 0. {
        (r * 2. / (d + b), (d + b) / (a * 2.))
    } else {
        ((d - b) / (a * 2.), r * 2. / (d - b))
    };
    let p_minus_one = if (r - q + a).val() >= 0. {
        q * 2. / (d + (r - q + a))
    } else {
        p - 1.
    };
    // Exactly zero dividend is a historical finite scenario in this API.
    // Preserve its regularization only at the singular point. The true
    // perpetual value diverges as a positive dividend tends to zero.
    let gap = if q.val() == 0. {
        T::from_f64(1e-10)
    } else {
        p_minus_one
    };
    let span = p + n;
    let log_boundary = if gap.val() < 1. {
        (log_ratio(gap, p) - (T::one() / n).ln_1p()) / span
    } else {
        ((-T::one() / p).ln_1p() - (T::one() / n).ln_1p()) / span
    };
    let ratio = log_boundary.exp();
    let boundary = ratio * m;
    let (value, delta_max) = if spot.val() <= boundary.val() {
        (m, T::one())
    } else {
        let y = drawdown - log_boundary;
        let plus = n / span * (p * y).exp();
        let minus = p / span * (-n * y).exp();
        (
            m * (plus + minus),
            -minus * (n + 1.) * (span * drawdown).exp_m1(),
        )
    };
    RussianValue {
        p,
        n,
        p_minus_one,
        ratio,
        boundary,
        value,
        delta_max,
    }
}

/// Shepp–Shiryaev maximum and McKean put. For positive rates and volatility
/// the maximum claim diverges as q tends to zero. At q exactly zero the
/// historical example uses a 1e-10 gap in the boundary calculation.
pub fn price_shepp_shiryaev_shreve_perpetual_russian_and_mckean<T: Real>(
    s: &SheppShiryaevShrevePerpetualRussianSpec<T>,
) -> SheppShiryaevShrevePerpetualRussianReport<T> {
    let x = perpetual_maximum(
        s.spot,
        s.running_max,
        s.risk_free_rate,
        s.dividend_yield,
        s.volatility,
    );
    let (k, n) = (s.fixed_put_strike, x.n);
    let (boundary, put, residual) = if n.val() == 0. {
        (T::zero(), k, T::zero())
    } else if !n.val().is_finite() || k.val() == 0. {
        (k, (k - s.spot).max_val(T::zero()), T::zero())
    } else {
        let boundary = k * (n / (n + 1.));
        let premium = k / (n + 1.);
        let put = if s.spot.val() <= boundary.val() {
            k - s.spot
        } else {
            premium * (-n * log_ratio(s.spot, boundary)).exp()
        };
        (boundary, put, (T::one() - n * (premium / boundary)).abs())
    };
    SheppShiryaevShrevePerpetualRussianReport {
        quadratic_root_gamma1: -n,
        quadratic_root_gamma2: x.p,
        russian_optimal_stopping_ratio_z_star: x.ratio,
        russian_critical_spot_boundary: x.boundary,
        perpetual_russian_option_value: x.value,
        mckean_perpetual_put_free_boundary: boundary,
        mckean_perpetual_american_put_value: put,
        smooth_pasting_derivative_residual: residual,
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
    /// Undefined (NaN) when the vanilla call has zero value.
    pub lookback_over_vanilla_ratio: T,
    pub minimum_reset_sensitivity: T,
}

pub fn evaluate_goldman_sosin_gatto_lookback_reflection<T: Real>(
    spec: &GoldmanSosinGattoLookbackSpec<T>,
) -> GoldmanSosinGattoLookbackReport<T> {
    let s0 = spec.spot_price_s0;
    let s_min = spec.realized_minimum_smin.min_val(s0);
    let s_max = spec.realized_maximum_smax.max_val(s0);
    let (r, q, v, t) = (
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        spec.volatility_sigma,
        spec.maturity_years_t,
    );
    let vanilla = black_scholes_price(s0, s_min, v, t, r, q, true);
    let c_float = price_floating_lookback_continuous(s0, s_min, r, q, v, t, OptionType::Call);
    let p_float = price_floating_lookback_continuous(s0, s_max, r, q, v, t, OptionType::Put);
    let c_fixed = price_fixed_lookback_continuous(
        s0,
        s_max,
        spec.fixed_strike_k,
        r,
        q,
        v,
        t,
        OptionType::Call,
    );
    let refl_call = c_float - vanilla;
    let ratio = if vanilla.val() == 0. {
        T::from_f64(f64::NAN)
    } else {
        c_float / vanilla
    };
    // The historical minimum matters only on paths with no lower reset.
    let survival = touch_probability(s0, s_min, v, t, r - q, OptionType::Put, false);
    let min_sens = -(-r * t).exp() * survival;

    GoldmanSosinGattoLookbackReport {
        floating_strike_lookback_call: c_float,
        floating_strike_lookback_put: p_float,
        fixed_strike_lookback_call: c_fixed,
        reflection_principle_bonus_value: refl_call,
        lookback_over_vanilla_ratio: ratio,
        minimum_reset_sensitivity: min_sens,
    }
}
