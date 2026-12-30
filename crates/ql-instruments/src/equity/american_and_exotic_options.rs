//! Analytic American early-exercise approximations and path-dependent,
//! compound, barrier, and multi-asset equity options.

use super::bs_call_put;
use crate::bond::InstrumentError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleBarrierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub barrier_level: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_or_borrow_yield: f64,
    pub volatility: f64,
    pub cash_rebate_at_expiry: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleBarrierOptionReport {
    pub is_down_barrier: bool,
    pub risk_neutral_barrier_touch_probability: f64,
    pub no_touch_survival_probability: f64,
    pub discounted_expiry_rebate_on_touch: f64,
    pub vanilla_european_option_price: f64,
    pub knock_in_option_price: f64,
    pub knock_out_option_price: f64,
    pub knock_out_with_rebate_price: f64,
    pub in_out_parity_residual: f64,
}

/// Continuous GBM barrier probabilities under a single numeraire.
/// The signed log distance starts at `x > 0` on the surviving side and
/// ends normally distributed with mean `x + drift` and standard deviation
/// `width > 0`. The terminal event is above `cut` for `upper`, below otherwise.
/// Returns hit, survival, hit with the event and survival with the event.
pub fn single_barrier_probabilities<T: ql_ad::Real>(
    x: T,
    drift: T,
    width: T,
    cut: T,
    upper: bool,
) -> (T, T, T, T) {
    let d0 = (x + drift) / width;
    let d = (x - cut + drift) / width;
    let reflection = |u: T| {
        let z = (drift - x - u) / width;
        if drift.val() == 0. && !drift.has_nonzero_derivative_lanes() {
            z.norm_cdf()
        } else if drift.val() >= 0. {
            (-drift * 2. / width * (x / width)).exp() * z.norm_cdf()
        } else {
            // Complete the square at u before taking the exponential.
            let weight = if u.val() == 0. {
                T::one()
            } else {
                (-x * 2. / width * (u / width)).exp()
            };
            weight * ((x - u + drift) / width).norm_pdf() * ql_math::normal_mills_ratio_ad(-z)
        }
    };
    let reflected = reflection(T::zero());
    let bound = |v: T| {
        if v.val() < 0. {
            T::zero()
        } else if v.val() > 1. {
            T::one()
        } else {
            v
        }
    };
    let hit = bound((-d0).norm_cdf() + reflected);
    let survival = if d0.val() <= 0. {
        let h = x * 2. / width;
        let level = ql_math::scaled_normal_mills_drop(-d0.val(), h.val()).to_f64();
        // Keep the accurate divided difference and differentiate both
        // endpoints of the Mills ratio when a sensitivity is requested.
        let drop = if d0.has_nonzero_derivative_lanes() || h.has_nonzero_derivative_lanes() {
            let raw = ql_math::normal_mills_ratio_ad(-d0) - ql_math::normal_mills_ratio_ad(h - d0);
            T::from_f64(level) + (raw - raw.val())
        } else {
            T::from_f64(level)
        };
        d0.norm_pdf() * drop
    } else {
        d0.norm_cdf() - reflected
    };
    let survival = bound(survival);
    let interval = |a: T, b: T| {
        if a.val() > 0. {
            (-a).norm_cdf() - (-b).norm_cdf()
        } else {
            b.norm_cdf() - a.norm_cdf()
        }
    };
    let (knock_in, knock_out) = match (upper, cut.val() > 0.) {
        (true, true) => {
            let tail = reflection(cut);
            (tail, d.norm_cdf() - tail)
        }
        (true, false) => (interval(d0, d) + reflected, survival),
        (false, true) => {
            let image = reflected - reflection(cut);
            ((-d0).norm_cdf() + image, interval(d, d0) - image)
        }
        (false, false) => ((-d).norm_cdf(), T::zero()),
    };
    (hit, survival, bound(knock_in), bound(knock_out))
}

pub fn evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
    spec: &SingleBarrierOptionSpec,
) -> Result<SingleBarrierOptionReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot price must be finite and positive".into(),
        ));
    }
    if !spec.strike_price.is_finite() || spec.strike_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "strike price must be finite and positive".into(),
        ));
    }
    if !spec.barrier_level.is_finite()
        || spec.barrier_level <= 0.0
        || spec.barrier_level == spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "barrier level must be finite, positive, and distinct from spot".into(),
        ));
    }
    if !spec.expiry_time_years.is_finite()
        || spec.expiry_time_years <= 0.0
        || spec.expiry_time_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expiry must be finite, positive, and no greater than 30 years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(-0.05..=0.25).contains(&spec.risk_free_rate) {
        return Err(InstrumentError::InvalidRequest(
            "risk-free rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.dividend_or_borrow_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.dividend_or_borrow_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend or borrow yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.volatility.is_finite() || spec.volatility <= 0.0 || spec.volatility > 3.0 {
        return Err(InstrumentError::InvalidRequest(
            "volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.cash_rebate_at_expiry.is_finite()
        || !(0.0..=1000.0).contains(&spec.cash_rebate_at_expiry)
    {
        return Err(InstrumentError::InvalidRequest(
            "cash rebate must be finite and in [0, 1000]".into(),
        ));
    }

    single_barrier_value(spec)
}

// The analytic report and unresolved FD grids share the same monitoring
// law. Rebate timing belongs to the individual contracts.
pub(crate) fn single_barrier_split<T: ql_ad::Real>(
    [s, k, t, sigma, r, q]: [T; 6],
    h: T,
    call: bool,
    vanilla: T,
) -> (T, T, T, T) {
    let width = sigma * t.sqrt();
    let side = if s.val() > h.val() { 1. } else { -1. };
    let phi = if call { 1. } else { -1. };
    let x = ql_math::scaled_math::log_ratio(s, h) * side;
    let cut = ql_math::scaled_math::log_ratio(k, h) * side;
    if width.val() == 0. {
        return if (x + (r - q) * side * t).val() <= 0. {
            (T::one(), T::zero(), vanilla, T::zero())
        } else {
            (T::zero(), T::one(), T::zero(), vanilla)
        };
    }
    let masses = |sign: f64| {
        single_barrier_probabilities(
            x,
            (r - q + sigma * (sign * 0.5) * sigma) * side * t,
            width,
            cut,
            phi == side,
        )
    };
    let (hit, survival, in_k, out_k) = masses(-1.);
    let (_, _, in_s, out_s) = masses(1.);
    let cash = |a: T, b: T| (s * ((-q * t).exp() * a) - k * ((-r * t).exp() * b)) * phi;
    let inside = cash(in_s, in_k);
    let outside = cash(out_s, out_k);
    if !inside.all_lanes_finite()
        || !outside.all_lanes_finite()
        || !vanilla.all_lanes_finite()
        || vanilla.val() < 0.
    {
        let invalid = T::from_f64(f64::NAN);
        return (hit, survival, invalid, invalid);
    }
    // Retain the smaller component directly, including zero on empty support.
    let (ki, ko) = if (in_s.val() == 0. && in_k.val() == 0.) || inside.val() < outside.val() {
        let ki = inside.max_val(T::zero()).min_val(vanilla);
        (ki, vanilla - ki)
    } else {
        let ko = outside.max_val(T::zero()).min_val(vanilla);
        (vanilla - ko, ko)
    };
    (hit, survival, ki, ko)
}

fn single_barrier_value(
    spec: &SingleBarrierOptionSpec,
) -> Result<SingleBarrierOptionReport, InstrumentError> {
    let s = spec.spot_price;
    let k = spec.strike_price;
    let h = spec.barrier_level;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_or_borrow_yield;
    let sigma = spec.volatility;
    let is_down_barrier = s > h;
    let vanilla_european_option_price =
        ql_vol::black_scholes_price(s, k, sigma, t, r, q, spec.is_call);
    let df = (-r * t).exp();
    let (
        risk_neutral_barrier_touch_probability,
        no_touch_survival_probability,
        knock_in_option_price,
        knock_out_option_price,
    ) = single_barrier_split(
        [s, k, t, sigma, r, q],
        h,
        spec.is_call,
        vanilla_european_option_price,
    );
    let discounted_expiry_rebate_on_touch =
        df * spec.cash_rebate_at_expiry * risk_neutral_barrier_touch_probability;
    let knock_out_with_rebate_price = knock_out_option_price + discounted_expiry_rebate_on_touch;
    let in_out_parity_residual =
        (knock_in_option_price + knock_out_option_price - vanilla_european_option_price).abs();

    crate::checked_instrument_report!(
        SingleBarrierOptionReport {
            is_down_barrier => raw,
            risk_neutral_barrier_touch_probability,
            no_touch_survival_probability,
            discounted_expiry_rebate_on_touch,
            vanilla_european_option_price,
            knock_in_option_price,
            knock_out_option_price,
            knock_out_with_rebate_price,
            in_out_parity_residual,
        },
        err: InstrumentError::InvalidRequest(
            "barrier option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoAssetExchangeRainbowOptionSpec {
    pub asset_1_spot: f64,
    pub asset_2_spot: f64,
    pub exchange_quantity_1: f64,
    pub exchange_quantity_2: f64,
    pub asset_1_dividend_yield: f64,
    pub asset_2_dividend_yield: f64,
    pub asset_1_volatility: f64,
    pub asset_2_volatility: f64,
    pub correlation_rho: f64,
    pub expiry_time_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoAssetExchangeRainbowOptionReport {
    pub composite_margrabe_volatility: f64,
    pub discounted_asset_1_forward_pv: f64,
    pub discounted_asset_2_forward_pv: f64,
    pub margrabe_exchange_2_for_1_price: f64,
    pub margrabe_exchange_1_for_2_price: f64,
    pub stulz_max_of_two_assets_pv: f64,
    pub stulz_min_of_two_assets_pv: f64,
    pub min_max_additivity_residual: f64,
    pub margrabe_correlation_cega_d_price_d_rho: f64,
}

pub fn evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option(
    spec: &TwoAssetExchangeRainbowOptionSpec,
) -> Result<TwoAssetExchangeRainbowOptionReport, InstrumentError> {
    if !spec.asset_1_spot.is_finite() || spec.asset_1_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_spot must be finite and positive".into(),
        ));
    }
    if !spec.asset_2_spot.is_finite() || spec.asset_2_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_spot must be finite and positive".into(),
        ));
    }
    if !spec.exchange_quantity_1.is_finite() || spec.exchange_quantity_1 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "exchange_quantity_1 must be finite and positive".into(),
        ));
    }
    if !spec.exchange_quantity_2.is_finite() || spec.exchange_quantity_2 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "exchange_quantity_2 must be finite and positive".into(),
        ));
    }
    if !spec.asset_1_dividend_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.asset_1_dividend_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_dividend_yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.asset_2_dividend_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.asset_2_dividend_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_dividend_yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.asset_1_volatility.is_finite()
        || spec.asset_1_volatility <= 0.0
        || spec.asset_1_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.asset_2_volatility.is_finite()
        || spec.asset_2_volatility <= 0.0
        || spec.asset_2_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.correlation_rho.is_finite()
        || spec.correlation_rho <= -0.999
        || spec.correlation_rho >= 0.999
    {
        return Err(InstrumentError::InvalidRequest(
            "correlation_rho must be finite and strictly between -0.999 and 0.999".into(),
        ));
    }
    if !spec.expiry_time_years.is_finite()
        || spec.expiry_time_years <= 0.0
        || spec.expiry_time_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expiry_time_years must be finite and in (0, 30]".into(),
        ));
    }

    use ql_ad::ScaledJetCoeff as Wide;
    let v1 = Wide::from_f64(spec.exchange_quantity_1) * spec.asset_1_spot;
    let v2 = Wide::from_f64(spec.exchange_quantity_2) * spec.asset_2_spot;
    let q1 = spec.asset_1_dividend_yield;
    let q2 = spec.asset_2_dividend_yield;
    let s1 = spec.asset_1_volatility;
    let s2 = spec.asset_2_volatility;
    let rho = spec.correlation_rho;
    let t = spec.expiry_time_years;
    let var_m = (s1 * s1 + s2 * s2 - 2.0 * rho * s1 * s2).max(0.0);
    let composite_margrabe_volatility = var_m.sqrt();
    if !composite_margrabe_volatility.is_finite() || composite_margrabe_volatility <= 1e-9 {
        return Err(InstrumentError::InvalidRequest(
            "composite Margrabe volatility is degenerate".into(),
        ));
    }
    let vol = composite_margrabe_volatility;
    let discounted_asset_1_forward_pv = (v1 * (-q1 * t).exp()).to_f64();
    let discounted_asset_2_forward_pv = (v2 * (-q2 * t).exp()).to_f64();
    let (a, b) = (discounted_asset_1_forward_pv, discounted_asset_2_forward_pv);
    let margrabe_exchange_2_for_1_price = ql_vol::black76_undiscounted(a, b, vol, t, true);
    let margrabe_exchange_1_for_2_price = ql_vol::black76_undiscounted(a, b, vol, t, false);

    // Price both minimum legs directly. Subtracting the in-the-money
    // exchange call from the larger asset can erase the entire minimum.
    let width = vol * t.sqrt();
    let z = ql_math::scaled_math::log_ratio(a, b) / width;
    let d1 = z + 0.5 * width;
    let d2 = z - 0.5 * width;
    let stulz_min_of_two_assets_pv = a * ql_math::norm_cdf(-d1) + b * ql_math::norm_cdf(d2);
    let stulz_max_of_two_assets_pv =
        a.max(b) + margrabe_exchange_2_for_1_price.min(margrabe_exchange_1_for_2_price);
    let min_max_additivity_residual =
        ((stulz_max_of_two_assets_pv - a.max(b)) - (a.min(b) - stulz_min_of_two_assets_pv)).abs();
    let margrabe_correlation_cega_d_price_d_rho = -(Wide::from_f64(a)
        * t.sqrt()
        * Wide::from_log_product(ql_math::norm_pdf(0.), -0.5 * d1 * d1)
        * s1
        * s2
        / vol)
        .to_f64();

    crate::checked_instrument_report!(
        TwoAssetExchangeRainbowOptionReport {
            composite_margrabe_volatility,
            discounted_asset_1_forward_pv,
            discounted_asset_2_forward_pv,
            margrabe_exchange_2_for_1_price,
            margrabe_exchange_1_for_2_price,
            stulz_max_of_two_assets_pv,
            stulz_min_of_two_assets_pv,
            min_max_additivity_residual,
            margrabe_correlation_cega_d_price_d_rho,
        },
        err: InstrumentError::InvalidRequest(
            "Margrabe and Stulz valuation result is non-finite".into(),
        ),
    )
}

/// Inputs for a Geske (1979) compound option with an underlying European
/// call.  The compound option may be interpreted as either a call on that
/// call or its put-on-call parity counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompoundOptionValuationSpec {
    pub spot: f64,
    pub underlying_call_strike_k2: f64,
    pub compound_strike_k1: f64,
    pub compound_expiry_t1_years: f64,
    pub underlying_expiry_t2_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

/// Geske compound-option prices and the critical underlying spot diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompoundOptionValuationReport {
    pub critical_underlying_spot_at_t1: f64,
    pub underlying_call_at_critical_spot_residual: f64,
    pub geske_time_correlation_rho: f64,
    pub underlying_european_call_price_t2: f64,
    pub call_on_call_price: f64,
    pub put_on_call_price: f64,
    pub compound_put_call_parity_rhs: f64,
    pub compound_put_call_parity_residual: f64,
    pub risk_neutral_compound_call_exercise_probability: f64,
}

/// Value a Geske compound option and solve the two-stage exercise boundary at
/// the first expiry using a bracketed Brent search.
pub fn evaluate_geske_compound_option_and_critical_underlying_boundary(
    spec: &CompoundOptionValuationSpec,
) -> Result<CompoundOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.underlying_call_strike_k2.is_finite()
        || spec.underlying_call_strike_k2 <= 0.0
        || !spec.compound_strike_k1.is_finite()
        || spec.compound_strike_k1 <= 0.0
        || !spec.compound_expiry_t1_years.is_finite()
        || !(0.0..=30.0).contains(&spec.compound_expiry_t1_years)
        || spec.compound_expiry_t1_years <= 0.0
        || !spec.underlying_expiry_t2_years.is_finite()
        || spec.underlying_expiry_t2_years <= spec.compound_expiry_t1_years
        || spec.underlying_expiry_t2_years > 30.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "compound-option inputs are outside their finite domains".into(),
        ));
    }
    let t1 = spec.compound_expiry_t1_years;
    let t2 = spec.underlying_expiry_t2_years;
    let tau = t2 - t1;
    let k2 = spec.underlying_call_strike_k2;
    let k1 = spec.compound_strike_k1;
    let call = |s: f64, t: f64| {
        ql_vol::black_scholes_price(
            s,
            k2,
            spec.volatility,
            t,
            spec.risk_free_rate,
            spec.dividend_yield,
            true,
        )
    };
    let residual = |s: f64| call(s, tau) - k1;
    // The daughter call is at least its discounted intrinsic value.
    // Include a rounded endpoint if the critical spot is at that bound.
    let mut hi = ((k1 + k2 * (-spec.risk_free_rate * tau).exp())
        * (spec.dividend_yield * tau).exp())
    .min(f64::MAX);
    if residual(hi) < 0. {
        hi = (hi * 2.).min(f64::MAX);
    }
    let failure = || {
        InstrumentError::InvalidRequest(
            "compound-option critical spot solver did not converge".into(),
        )
    };
    let critical_underlying_spot_at_t1 =
        ql_math::brent_solve(residual, 0., hi, 0., 2200).map_err(|_| failure())?;
    let underlying_call_at_critical_spot_residual = residual(critical_underlying_spot_at_t1).abs();
    // Above large cash scales one ulp alone can exceed 1e-12.
    let cash_scale = critical_underlying_spot_at_t1 * (-spec.dividend_yield * tau).exp();
    if underlying_call_at_critical_spot_residual > (32. * f64::EPSILON * cash_scale).max(1e-12) {
        return Err(failure());
    }

    let rho = (t1 / t2).sqrt();
    let sigma = spec.volatility;
    let a1 = (ql_math::scaled_math::log_ratio(spec.spot, critical_underlying_spot_at_t1)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t1)
        / (sigma * t1.sqrt());
    let a2 = a1 - sigma * t1.sqrt();
    let b1 = (ql_math::scaled_math::log_ratio(spec.spot, k2)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t2)
        / (sigma * t2.sqrt());
    let b2 = b1 - sigma * t2.sqrt();
    let call_on_call_price = (spec.spot
        * (-spec.dividend_yield * t2).exp()
        * ql_math::bivariate_normal_cdf(a1, b1, rho)
        - k2 * (-spec.risk_free_rate * t2).exp() * ql_math::bivariate_normal_cdf(a2, b2, rho)
        - k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(a2))
    .max(0.0);
    let put_on_call_price =
        (k2 * (-spec.risk_free_rate * t2).exp() * ql_math::bivariate_normal_cdf(-a2, b2, -rho)
            - spec.spot
                * (-spec.dividend_yield * t2).exp()
                * ql_math::bivariate_normal_cdf(-a1, b1, -rho)
            + k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(-a2))
        .max(0.0);
    let underlying_european_call_price_t2 = call(spec.spot, t2);
    let compound_put_call_parity_rhs =
        underlying_european_call_price_t2 - k1 * (-spec.risk_free_rate * t1).exp();
    let compound_put_call_parity_residual =
        ((call_on_call_price - put_on_call_price) - compound_put_call_parity_rhs).abs();
    let risk_neutral_compound_call_exercise_probability = ql_math::distributions::norm_cdf(a2);
    crate::checked_instrument_report!(
        CompoundOptionValuationReport {
            critical_underlying_spot_at_t1 => pos,
            underlying_call_at_critical_spot_residual,
            geske_time_correlation_rho: rho => pos,
            underlying_european_call_price_t2,
            call_on_call_price,
            put_on_call_price,
            compound_put_call_parity_rhs,
            compound_put_call_parity_residual,
            risk_neutral_compound_call_exercise_probability,
        },
        err: InstrumentError::InvalidRequest(
            "compound-option valuation result is non-finite or underflowed".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookbackOptionValuationSpec {
    pub spot: f64,
    pub realized_running_min_spot: f64,
    pub realized_running_max_spot: f64,
    pub fixed_strike: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookbackOptionValuationReport {
    pub floating_strike_lookback_call_price: f64,
    pub floating_strike_lookback_put_price: f64,
    pub fixed_strike_lookback_call_price: f64,
    pub fixed_strike_lookback_put_price: f64,
    pub vanilla_european_call_at_running_min_price: f64,
    pub vanilla_european_put_at_running_max_price: f64,
    pub lookback_min_strike_bonus_over_vanilla_call: f64,
    pub lookback_max_strike_bonus_over_vanilla_put: f64,
    pub expected_discounted_running_max_pv: f64,
    pub expected_discounted_running_min_pv: f64,
    pub lookback_synthesis_identity_residual: f64,
}

/// Goldman–Sosin–Gatto floating and Conze–Viswanathan fixed lookbacks.
/// For a floating call or fixed put, `extremum` is the minimum so far.
/// For a floating put or fixed call, it is the historical maximum.
/// Include the current spot in the observed extremum. At zero volatility
/// use right-hand volatility derivatives.
#[allow(clippy::too_many_arguments)]
pub fn price_continuous_lookback<T: ql_ad::Real>(
    spot: T,
    extremum: T,
    fixed_strike: Option<T>,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    option_type: crate::OptionType,
) -> T {
    ql_vol::lookback::continuous(
        spot,
        extremum,
        fixed_strike,
        rate,
        dividend,
        vol,
        expiry,
        option_type.is_call(),
    )
}

pub fn evaluate_lookback_floating_and_fixed_strike_option(
    spec: &LookbackOptionValuationSpec,
) -> Result<LookbackOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.realized_running_min_spot.is_finite()
        || spec.realized_running_min_spot <= 0.0
        || spec.realized_running_min_spot > spec.spot
        || !spec.realized_running_max_spot.is_finite()
        || spec.realized_running_max_spot < spec.spot
        || !spec.fixed_strike.is_finite()
        || spec.fixed_strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=30.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(0.0001..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || (spec.risk_free_rate - spec.dividend_yield).abs() < 1e-6
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "lookback-option inputs are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let m = spec.realized_running_min_spot;
    let max_spot = spec.realized_running_max_spot;
    let x = spec.fixed_strike;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let discount_q = (-q * t).exp();
    let discount_r = (-r * t).exp();
    let sigma = spec.volatility;
    use crate::OptionType::{Call, Put};
    let price = |extremum, strike, side| {
        price_continuous_lookback(s, extremum, strike, r, q, sigma, t, side)
    };
    let floating_strike_lookback_call_price = price(m, None, Call);
    let floating_strike_lookback_put_price = price(max_spot, None, Put);
    let fixed_strike_lookback_call_price = price(max_spot, Some(x), Call);
    let fixed_strike_lookback_put_price = price(m, Some(x), Put);
    let vanilla_european_call_at_running_min_price =
        ql_vol::black_scholes_price(s, m, sigma, t, r, q, true);
    let vanilla_european_put_at_running_max_price =
        ql_vol::black_scholes_price(s, max_spot, sigma, t, r, q, false);
    let lookback_min_strike_bonus_over_vanilla_call =
        floating_strike_lookback_call_price - vanilla_european_call_at_running_min_price;
    let lookback_max_strike_bonus_over_vanilla_put =
        floating_strike_lookback_put_price - vanilla_european_put_at_running_max_price;
    let expected_discounted_running_max_pv = floating_strike_lookback_put_price + s * discount_q;
    let expected_discounted_running_min_pv = s * discount_q - floating_strike_lookback_call_price;
    let fixed_call_at_m = price(max_spot, Some(max_spot), Call);
    let lookback_synthesis_identity_residual =
        ((fixed_call_at_m + max_spot * discount_r) - expected_discounted_running_max_pv).abs();

    crate::checked_instrument_report!(
        LookbackOptionValuationReport {
            floating_strike_lookback_call_price,
            floating_strike_lookback_put_price,
            fixed_strike_lookback_call_price,
            fixed_strike_lookback_put_price,
            vanilla_european_call_at_running_min_price,
            vanilla_european_put_at_running_max_price,
            lookback_min_strike_bonus_over_vanilla_call,
            lookback_max_strike_bonus_over_vanilla_put,
            expected_discounted_running_max_pv,
            expected_discounted_running_min_pv,
            lookback_synthesis_identity_residual,
        },
        err: InstrumentError::InvalidRequest(
            "lookback-option valuation result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsianOptionValuationSpec {
    pub spot: f64,
    pub strike: f64,
    pub expiry_time_years: f64,
    pub averaging_observations_count: usize,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsianOptionValuationReport {
    pub effective_geometric_volatility: f64,
    pub effective_geometric_carry_rate: f64,
    pub kemna_vorst_geometric_call_price: f64,
    pub kemna_vorst_geometric_put_price: f64,
    pub arithmetic_average_first_moment_ratio: f64,
    pub arithmetic_average_second_moment_ratio: f64,
    pub turnbull_wakeman_effective_volatility: f64,
    pub turnbull_wakeman_arithmetic_call_price: f64,
    pub turnbull_wakeman_arithmetic_put_price: f64,
    pub arithmetic_over_geometric_call_spread: f64,
    pub vanilla_european_call_price: f64,
    pub arithmetic_asian_put_call_parity_residual: f64,
}

/// Moments of the equally weighted future arithmetic average in spot units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnbullWakemanMoments<T = f64> {
    pub first_moment_ratio: T,
    pub second_moment_ratio: T,
    pub log_forward_ratio: T,
    pub effective_volatility: T,
}

/// Match the first two GBM moments for chronological fixing times in years.
/// The effective volatility is annualized to the supplied expiry.
pub fn turnbull_wakeman_moments<T: ql_ad::Real>(
    carry: T,
    volatility: T,
    expiry: T,
    times: impl ExactSizeIterator<Item = T> + DoubleEndedIterator,
) -> Result<TurnbullWakemanMoments<T>, InstrumentError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = times.len() as f64;
        if n == 0.
            || ![carry, volatility, expiry]
                .iter()
                .all(|x| x.all_lanes_finite())
            || expiry.val() <= 0.
            || volatility.val() < 0.
        {
            return Err(InstrumentError::InvalidRequest(
                "invalid Asian averaging inputs".into(),
            ));
        }
        // Cov(S_i,S_j) = F_i F_j expm1(sigma² min(t_i,t_j)). Factor out
        // sigma² T before summing to retain even a subnormal volatility.
        let variance = volatility * volatility * expiry;
        let mut suffix = T::zero();
        let mut covariance = T::zero();
        let mut growth = T::zero();
        let mut end = expiry.val();
        for t in times.rev() {
            if !t.all_lanes_finite() || !(0.0..=end).contains(&t.val()) {
                return Err(InstrumentError::InvalidRequest(
                    "invalid Asian fixing schedule".into(),
                ));
            }
            end = t.val();
            let u = t / expiry;
            let f = (carry * t).exp();
            let coefficient = u * ql_math::ou_moments::decay_ratio(-variance * u);
            covariance += f * (f + suffix * 2.) * coefficient;
            suffix += f;
            growth += (carry * t).exp_m1();
        }
        let factor = covariance / (suffix * suffix);
        let rel_var = variance * factor;
        let first = suffix / n;
        let second = first * first * (T::one() + rel_var);
        let log_forward_ratio = if (carry.val() * expiry.val()).abs() < 0.5 {
            (growth / n).ln_1p()
        } else {
            first.ln()
        };
        let effective_volatility = if factor.val() == 0. {
            T::zero()
        } else {
            volatility * (factor * ql_math::ou_moments::log_ratio(rel_var)).sqrt()
        };
        if ![first, second, log_forward_ratio, effective_volatility]
            .iter()
            .all(|x| x.all_lanes_finite())
        {
            return Err(InstrumentError::Valuation(
                "non-finite Asian moments".into(),
            ));
        }
        Ok(TurnbullWakemanMoments {
            first_moment_ratio: first,
            second_moment_ratio: second,
            log_forward_ratio,
            effective_volatility,
        })
    })
}

pub fn evaluate_kemna_vorst_geometric_and_turnbull_wakeman_arithmetic_asian_option(
    spec: &AsianOptionValuationSpec,
) -> Result<AsianOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.strike.is_finite()
        || spec.strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=30.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !(2..=2520).contains(&spec.averaging_observations_count)
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Asian-option inputs are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let k = spec.strike;
    let t = spec.expiry_time_years;
    let n = spec.averaging_observations_count;
    let n_f = n as f64;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;

    let effective_geometric_volatility =
        sigma * (((n_f + 1.0) * (2.0 * n_f + 1.0)) / (6.0 * n_f * n_f)).sqrt();
    let effective_geometric_carry_rate =
        (n_f + 1.) / (2. * n_f) * b - sigma * sigma * (1. - 1. / (n_f * n_f)) / 12.;
    let (kemna_vorst_geometric_call_price, kemna_vorst_geometric_put_price) = bs_call_put(
        s,
        k,
        t,
        r,
        r - effective_geometric_carry_rate,
        effective_geometric_volatility,
    );

    let moments =
        turnbull_wakeman_moments(b, sigma, t, (0..n).map(|i| t * ((i + 1) as f64 / n_f)))?;
    let arithmetic_average_first_moment_ratio = moments.first_moment_ratio;
    let arithmetic_average_second_moment_ratio = moments.second_moment_ratio;
    let turnbull_wakeman_effective_volatility = moments.effective_volatility;
    let (turnbull_wakeman_arithmetic_call_price, turnbull_wakeman_arithmetic_put_price) =
        bs_call_put(
            s,
            k,
            t,
            r,
            r - moments.log_forward_ratio / t,
            turnbull_wakeman_effective_volatility,
        );
    let arithmetic_over_geometric_call_spread =
        turnbull_wakeman_arithmetic_call_price - kemna_vorst_geometric_call_price;
    let vanilla_european_call_price = ql_vol::black_scholes_price(s, k, sigma, t, r, q, true);
    let arithmetic_asian_put_call_parity_residual = ((turnbull_wakeman_arithmetic_call_price
        - turnbull_wakeman_arithmetic_put_price)
        - (-r * t).exp() * (s * arithmetic_average_first_moment_ratio - k))
        .abs();

    crate::checked_instrument_report!(
        AsianOptionValuationReport {
            effective_geometric_volatility,
            effective_geometric_carry_rate,
            kemna_vorst_geometric_call_price,
            kemna_vorst_geometric_put_price,
            arithmetic_average_first_moment_ratio,
            arithmetic_average_second_moment_ratio,
            turnbull_wakeman_effective_volatility,
            turnbull_wakeman_arithmetic_call_price,
            turnbull_wakeman_arithmetic_put_price,
            arithmetic_over_geometric_call_spread,
            vanilla_european_call_price,
            arithmetic_asian_put_call_parity_residual,
        },
        err: InstrumentError::InvalidRequest(
            "Asian-option valuation result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeskeJohnsonAmericanPutExtrapolationSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub quadrature_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeskeJohnsonAmericanPutExtrapolationReport {
    pub european_put_p1: f64,
    pub two_date_bermudan_put_p2: f64,
    pub three_date_bermudan_put_p3: f64,
    pub richardson_extrapolated_american_put: f64,
    pub early_exercise_premium: f64,
    pub half_life_critical_exercise_spot_s2: f64,
}

pub fn evaluate_geske_johnson_richardson_extrapolated_american_put(
    spec: &GeskeJohnsonAmericanPutExtrapolationSpec,
) -> Result<GeskeJohnsonAmericanPutExtrapolationReport, InstrumentError> {
    let valid = spec.spot_price > 0.0
        && spec.spot_price.is_finite()
        && spec.strike_price > 0.0
        && spec.strike_price.is_finite()
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && spec.expiry_years.is_finite()
        && (0.001..=0.30).contains(&spec.risk_free_rate)
        && spec.risk_free_rate.is_finite()
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && spec.dividend_yield.is_finite()
        && (0.05..=1.50).contains(&spec.volatility)
        && spec.volatility.is_finite()
        && (31..=201).contains(&spec.quadrature_nodes);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Geske-Johnson American put fields are outside their finite domains".into(),
        ));
    }

    let bsm_put = |s: f64, tau: f64| {
        ql_vol::black_scholes_price(
            s,
            spec.strike_price,
            spec.volatility,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            false,
        )
    };

    let european_put_p1 = bsm_put(spec.spot_price, spec.expiry_years);

    let dt2 = spec.expiry_years / 2.0;
    let dz2 = 12.0 / spec.quadrature_nodes as f64;
    let normalizer = (2.0 * std::f64::consts::PI).sqrt();
    let mut p2_expectation = 0.0;
    for i in 0..spec.quadrature_nodes {
        let z_i = -6.0 + (i as f64 + 0.5) * dz2;
        let w_i = (-0.5 * z_i.powi(2)).exp() / normalizer * dz2;
        let s_half = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2)) * dt2
                + spec.volatility * dt2.sqrt() * z_i)
                .exp();
        let v_half = (spec.strike_price - s_half)
            .max(0.0)
            .max(bsm_put(s_half, dt2));
        p2_expectation += w_i * v_half;
    }
    let cont_p2 = (-spec.risk_free_rate * dt2).exp() * p2_expectation;
    let two_date_bermudan_put_p2 = cont_p2
        .max((spec.strike_price - spec.spot_price).max(0.0))
        .max(european_put_p1);

    // By parity, (K-S-P)/K = 1-Dr - (S/K)(1-Dq) - C/K.
    // The cash carry can be much smaller than the put's intrinsic value.
    let cash = -(-spec.risk_free_rate * dt2).exp_m1();
    let stock = -(-spec.dividend_yield * dt2).exp_m1();
    let residual = |x: f64| {
        cash - x * stock
            - ql_vol::black_scholes_price(
                x,
                1.,
                spec.volatility,
                dt2,
                spec.risk_free_rate,
                spec.dividend_yield,
                true,
            )
    };
    let half_life_critical_exercise_spot_s2 = spec.strike_price
        * ql_math::brent_solve(residual, 0., 1., 0., 128).map_err(|_| {
            InstrumentError::Valuation("Geske-Johnson exercise boundary did not converge".into())
        })?;

    let dt3 = spec.expiry_years / 3.0;
    let dz3 = 12.0 / spec.quadrature_nodes as f64;
    let discount_dt3 = (-spec.risk_free_rate * dt3).exp();
    let mut outer_expectation = 0.0;
    for i in 0..spec.quadrature_nodes {
        let z_1 = -6.0 + (i as f64 + 0.5) * dz3;
        let w_1 = (-0.5 * z_1.powi(2)).exp() / normalizer * dz3;
        let s_1 = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2)) * dt3
                + spec.volatility * dt3.sqrt() * z_1)
                .exp();
        let mut inner_expectation = 0.0;
        for j in 0..spec.quadrature_nodes {
            let z_2 = -6.0 + (j as f64 + 0.5) * dz3;
            let w_2 = (-0.5 * z_2.powi(2)).exp() / normalizer * dz3;
            let s_2 = s_1
                * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2))
                    * dt3
                    + spec.volatility * dt3.sqrt() * z_2)
                    .exp();
            let value_at_two_thirds = (spec.strike_price - s_2).max(0.0).max(bsm_put(s_2, dt3));
            inner_expectation += w_2 * value_at_two_thirds;
        }
        let continuation_at_one_third = discount_dt3 * inner_expectation;
        let exercise_at_one_third = (spec.strike_price - s_1).max(0.0);
        let value_at_one_third = continuation_at_one_third.max(exercise_at_one_third);
        outer_expectation += w_1 * value_at_one_third;
    }
    let raw_p3 = discount_dt3 * outer_expectation;
    let three_date_bermudan_put_p3 = raw_p3.max(two_date_bermudan_put_p2);

    let raw_gj = <f64 as ql_ad::Real>::sum_products(&[
        (
            ql_ad::ScaledJetCoeff::from_f64(4.5),
            [three_date_bermudan_put_p3],
        ),
        (
            ql_ad::ScaledJetCoeff::from_f64(-4.),
            [two_date_bermudan_put_p2],
        ),
        (ql_ad::ScaledJetCoeff::from_f64(0.5), [european_put_p1]),
    ]);
    let richardson_extrapolated_american_put = raw_gj.max(three_date_bermudan_put_p3);
    let early_exercise_premium = (richardson_extrapolated_american_put - european_put_p1).max(0.0);
    crate::checked_instrument_report!(
        GeskeJohnsonAmericanPutExtrapolationReport {
            european_put_p1,
            two_date_bermudan_put_p2,
            three_date_bermudan_put_p3,
            richardson_extrapolated_american_put,
            early_exercise_premium,
            half_life_critical_exercise_spot_s2,
        },
        err: InstrumentError::InvalidRequest(
            "Geske-Johnson American put result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub barrier_level: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub discrete_monitoring_dates: usize,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BroadieGlassermanKouDiscreteBarrierReport {
    pub bgk_beta_constant: f64,
    pub continuous_barrier_level: f64,
    pub bgk_shifted_effective_barrier_level: f64,
    pub vanilla_european_option_price: f64,
    pub continuous_knock_out_price: f64,
    pub discrete_bgk_knock_out_price: f64,
    pub discrete_bgk_knock_in_price: f64,
    pub discrete_monitoring_knock_out_uplift: f64,
    pub in_out_parity_residual: f64,
}

pub fn evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec,
) -> Result<BroadieGlassermanKouDiscreteBarrierReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot price must be finite and positive".into(),
        ));
    }
    if !spec.strike_price.is_finite() || spec.strike_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "strike price must be finite and positive".into(),
        ));
    }
    if !spec.barrier_level.is_finite()
        || spec.barrier_level <= 0.0
        || (spec.barrier_level - spec.spot_price).abs() <= 1e-4 * spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "barrier level must be finite, positive, and separated from spot".into(),
        ));
    }
    if !spec.expiry_years.is_finite() || spec.expiry_years <= 0.0 || spec.expiry_years > 10.0 {
        return Err(InstrumentError::InvalidRequest(
            "expiry must be finite, positive, and no greater than 10 years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(-0.05..=0.30).contains(&spec.risk_free_rate) {
        return Err(InstrumentError::InvalidRequest(
            "risk-free rate must be finite and in [-0.05, 0.30]".into(),
        ));
    }
    if !spec.dividend_yield.is_finite() || !(0.0..=0.25).contains(&spec.dividend_yield) {
        return Err(InstrumentError::InvalidRequest(
            "dividend yield must be finite and in [0, 0.25]".into(),
        ));
    }
    if !spec.volatility.is_finite() || spec.volatility <= 0.02 || spec.volatility > 2.0 {
        return Err(InstrumentError::InvalidRequest(
            "volatility must be finite and in [0.02, 2]".into(),
        ));
    }
    if !(1..=2_520).contains(&spec.discrete_monitoring_dates) {
        return Err(InstrumentError::InvalidRequest(
            "discrete monitoring dates must be in [1, 2520]".into(),
        ));
    }

    const BGK_BETA: f64 = 0.582_597_157_939_010_7;
    let dt = spec.expiry_years / spec.discrete_monitoring_dates as f64;
    let is_up_barrier = spec.barrier_level > spec.spot_price;
    let shift_sign = if is_up_barrier { 1.0 } else { -1.0 };
    let bgk_shifted_effective_barrier_level =
        spec.barrier_level * (shift_sign * BGK_BETA * spec.volatility * dt.sqrt()).exp();
    if !bgk_shifted_effective_barrier_level.is_finite() || bgk_shifted_effective_barrier_level <= 0.
    {
        return Err(InstrumentError::InvalidRequest(
            "BGK shifted barrier level is non-finite".into(),
        ));
    }

    let continuous_spec = SingleBarrierOptionSpec {
        spot_price: spec.spot_price,
        strike_price: spec.strike_price,
        barrier_level: spec.barrier_level,
        expiry_time_years: spec.expiry_years,
        risk_free_rate: spec.risk_free_rate,
        dividend_or_borrow_yield: spec.dividend_yield,
        volatility: spec.volatility,
        cash_rebate_at_expiry: 0.0,
        is_call: spec.is_call,
    };
    let cont_rep = single_barrier_value(&continuous_spec)?;
    let shifted_spec = SingleBarrierOptionSpec {
        barrier_level: bgk_shifted_effective_barrier_level,
        ..continuous_spec
    };
    let disc_rep = single_barrier_value(&shifted_spec)?;

    let vanilla_european_option_price = cont_rep.vanilla_european_option_price;
    let continuous_knock_out_price = cont_rep.knock_out_option_price;
    let discrete_bgk_knock_out_price = disc_rep.knock_out_option_price;
    let discrete_bgk_knock_in_price = disc_rep.knock_in_option_price;
    let discrete_monitoring_knock_out_uplift =
        (discrete_bgk_knock_out_price - continuous_knock_out_price).max(0.0);
    let in_out_parity_residual = ((discrete_bgk_knock_in_price + discrete_bgk_knock_out_price)
        - vanilla_european_option_price)
        .abs();

    crate::checked_instrument_report!(
        BroadieGlassermanKouDiscreteBarrierReport {
            bgk_beta_constant: BGK_BETA,
            continuous_barrier_level: spec.barrier_level,
            bgk_shifted_effective_barrier_level,
            vanilla_european_option_price,
            continuous_knock_out_price,
            discrete_bgk_knock_out_price,
            discrete_bgk_knock_in_price,
            discrete_monitoring_knock_out_uplift,
            in_out_parity_residual,
        },
        err: InstrumentError::InvalidRequest(
            "BGK discrete barrier result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BaroneAdesiWhaleyAmericanOptionSpec {
    pub spot: f64,
    pub strike: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BaroneAdesiWhaleyAmericanOptionReport {
    pub european_bsm_price: f64,
    pub intrinsic_value: f64,
    pub critical_spot_boundary_s_star: f64,
    pub quadratic_exponent_q: f64,
    pub early_exercise_premium: f64,
    pub american_option_price: f64,
    pub is_immediate_exercise_optimal: bool,
}

/// Evaluate the Barone-Adesi and Whaley quadratic American option
/// approximation for an equity with a continuous dividend yield.
pub fn evaluate_barone_adesi_whaley_american_option(
    spec: &BaroneAdesiWhaleyAmericanOptionSpec,
) -> Result<BaroneAdesiWhaleyAmericanOptionReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.spot,
        spec.strike,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    ]) && spec.spot > 0.0
        && spec.strike > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 30.0
        && spec.risk_free_rate > 0.0
        && spec.risk_free_rate <= 0.50
        && spec.dividend_yield >= 0.0
        && spec.dividend_yield <= 0.50
        && spec.volatility > 0.0
        && spec.volatility <= 3.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Barone-Adesi-Whaley American option input is invalid".into(),
        ));
    }

    let (s, k, r, q, v, t, call) = (
        spec.spot,
        spec.strike,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.maturity_years,
        spec.is_call,
    );
    let european_bsm_price = ql_vol::black_scholes_price(s, k, v, t, r, q, call);
    let intrinsic_value = (if call { s - k } else { k - s }).max(0.);
    let (price, critical_spot_boundary_s_star, quadratic_exponent_q, is_immediate_exercise_optimal) =
        if call && q == 0. {
            // Legacy report sentinel for an unreachable exercise boundary.
            (european_bsm_price, 1e12, 0., false)
        } else {
            let (price, root, exponent) = crate::american::baw_active(s, k, r, q, v, t, call);
            if !price.is_finite()
                || root <= 0.
                || (if call { exponent <= 1. } else { exponent >= 0. })
            {
                return Err(InstrumentError::Valuation(
                    "invalid Barone-Adesi-Whaley boundary".into(),
                ));
            }
            (
                price,
                root,
                exponent,
                if call { s >= root } else { s <= root },
            )
        };
    let american_option_price = price.max(european_bsm_price).max(intrinsic_value);
    let early_exercise_premium = american_option_price - european_bsm_price;
    crate::checked_instrument_report!(
        BaroneAdesiWhaleyAmericanOptionReport {
            european_bsm_price,
            intrinsic_value,
            critical_spot_boundary_s_star,
            quadratic_exponent_q,
            early_exercise_premium,
            american_option_price,
            is_immediate_exercise_optimal => raw,
        },
        err: InstrumentError::Valuation(
            "Barone-Adesi-Whaley American option result is non-finite".into(),
        ),
    )
}

/// Compatibility entry point retaining the earlier descriptive function name.
pub fn evaluate_barone_adesi_whaley_quadratic_american_option(
    spec: &BaroneAdesiWhaleyAmericanOptionSpec,
) -> Result<BaroneAdesiWhaleyAmericanOptionReport, InstrumentError> {
    evaluate_barone_adesi_whaley_american_option(spec)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RollGeskeWhaleyAmericanCallSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub ex_dividend_time_years: f64,
    pub expiry_years: f64,
    pub discrete_cash_dividend: f64,
    pub risk_free_rate: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RollGeskeWhaleyAmericanCallReport {
    pub present_value_of_dividend: f64,
    pub escrowed_spot_price_sx: f64,
    pub minimum_dividend_for_early_exercise: f64,
    pub is_early_exercise_ever_optimal: bool,
    /// Ex-dividend boundary, zero for unconditional exercise. When exercise is
    /// never optimal the historical placeholder is ten times the strike.
    pub critical_ex_dividend_stock_price_s_star: f64,
    pub european_escrowed_bsm_call_price: f64,
    pub roll_geske_whaley_american_call_price: f64,
    pub early_exercise_dividend_capture_premium: f64,
}

pub fn evaluate_roll_geske_whaley_discrete_dividend_american_call(
    spec: &RollGeskeWhaleyAmericanCallSpec,
) -> Result<RollGeskeWhaleyAmericanCallReport, InstrumentError> {
    let finite_domain = spec.spot_price.is_finite()
        && spec.strike_price.is_finite()
        && spec.ex_dividend_time_years.is_finite()
        && spec.expiry_years.is_finite()
        && spec.discrete_cash_dividend.is_finite()
        && spec.risk_free_rate.is_finite()
        && spec.volatility.is_finite()
        && spec.spot_price > 1.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 1.0
        && spec.strike_price <= 100_000.0
        && (0.02..=5.0).contains(&spec.ex_dividend_time_years)
        && spec.expiry_years > spec.ex_dividend_time_years + 0.02
        && spec.expiry_years <= 10.0
        && spec.discrete_cash_dividend > 0.0
        && (0.001..=0.25).contains(&spec.risk_free_rate)
        && (0.05..=1.50).contains(&spec.volatility);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call input is invalid".into(),
        ));
    }

    let df_div = (-spec.risk_free_rate * spec.ex_dividend_time_years).exp();
    let present_value_of_dividend = spec.discrete_cash_dividend * df_div;
    let escrowed_spot_price_sx = spec.spot_price - present_value_of_dividend;
    if !present_value_of_dividend.is_finite()
        || !escrowed_spot_price_sx.is_finite()
        || escrowed_spot_price_sx <= 0.20 * spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call input is invalid".into(),
        ));
    }

    let tau_post = spec.expiry_years - spec.ex_dividend_time_years;
    let df_post = (-spec.risk_free_rate * tau_post).exp();
    let df_full = (-spec.risk_free_rate * spec.expiry_years).exp();
    let minimum_dividend_for_early_exercise =
        -spec.strike_price * (-spec.risk_free_rate * tau_post).exp_m1();
    let is_early_exercise_ever_optimal =
        spec.discrete_cash_dividend > minimum_dividend_for_early_exercise;

    let v_full = spec.volatility * spec.expiry_years.sqrt();
    let a1 = ((escrowed_spot_price_sx / spec.strike_price).ln()
        + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.expiry_years)
        / v_full;
    let a2 = a1 - v_full;
    let european_escrowed_bsm_call_price = ql_vol::black_scholes_price(
        escrowed_spot_price_sx,
        spec.strike_price,
        spec.volatility,
        spec.expiry_years,
        spec.risk_free_rate,
        0.,
        true,
    );

    let (
        critical_ex_dividend_stock_price_s_star,
        roll_geske_whaley_american_call_price,
        early_exercise_dividend_capture_premium,
    ) = if !is_early_exercise_ever_optimal {
        (
            spec.strike_price * 10.0,
            european_escrowed_bsm_call_price,
            0.0,
        )
    } else if spec.discrete_cash_dividend >= spec.strike_price {
        let american = spec.spot_price - spec.strike_price * df_div;
        (
            0.,
            american,
            (american - european_escrowed_bsm_call_price).max(0.),
        )
    } else {
        let k = spec.strike_price;
        let r = spec.risk_free_rate;
        let d = spec.discrete_cash_dividend;
        let v_post = spec.volatility * tau_post.sqrt();
        // Exercise when s + D - K >= C(s), equivalently when
        // P(s) <= D - K(1-Dr). Use the smaller of the two target cash legs.
        let margin = d - minimum_dividend_for_early_exercise;
        let residual = |s: f64| {
            if margin < k - d || s >= k * df_post {
                margin - ql_vol::black_scholes_price(s, k, spec.volatility, tau_post, r, 0., false)
            } else {
                s - (k - d)
                    - ql_vol::black_scholes_price(s, k, spec.volatility, tau_post, r, 0., true)
            }
        };
        // At d2=12, the remaining put is at most K Dr Phi(-12),
        // below one ulp of the minimum dividend on the admitted domain.
        let upper = k * df_post * (v_post * (12. + 0.5 * v_post)).exp();
        let s_star = ql_math::brent_solve(residual, 0., upper, 0., 256).map_err(|_| {
            InstrumentError::Valuation(
                "Roll-Geske-Whaley exercise boundary did not converge".into(),
            )
        })?;
        let v_div = spec.volatility * spec.ex_dividend_time_years.sqrt();
        let b1 = ((escrowed_spot_price_sx / s_star).ln()
            + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.ex_dividend_time_years)
            / v_div;
        let b2 = b1 - v_div;
        let rho_neg = -(spec.ex_dividend_time_years / spec.expiry_years).sqrt();
        let rgw_raw = escrowed_spot_price_sx
            * (ql_math::norm_cdf(b1) + ql_math::bivariate_normal_cdf(a1, -b1, rho_neg))
            - spec.strike_price
                * df_full
                * (ql_math::norm_cdf(b2) * (spec.risk_free_rate * tau_post).exp()
                    + ql_math::bivariate_normal_cdf(a2, -b2, rho_neg))
            + present_value_of_dividend * ql_math::norm_cdf(b2);
        let american_price = rgw_raw.max(european_escrowed_bsm_call_price);
        (
            s_star,
            american_price,
            (american_price - european_escrowed_bsm_call_price).max(0.0),
        )
    };

    crate::checked_instrument_report!(
        RollGeskeWhaleyAmericanCallReport {
            present_value_of_dividend,
            escrowed_spot_price_sx,
            minimum_dividend_for_early_exercise,
            is_early_exercise_ever_optimal => raw,
            critical_ex_dividend_stock_price_s_star,
            european_escrowed_bsm_call_price,
            roll_geske_whaley_american_call_price,
            early_exercise_dividend_capture_premium,
        },
        err: InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call result is non-finite".into(),
        ),
    )
}

pub fn evaluate_roll_geske_whaley_american_call_with_discrete_dividend(
    spec: &RollGeskeWhaleyAmericanCallSpec,
) -> Result<RollGeskeWhaleyAmericanCallReport, InstrumentError> {
    evaluate_roll_geske_whaley_discrete_dividend_american_call(spec)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BjerksundStenslandAmericanOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BjerksundStenslandAmericanOptionReport {
    pub european_bsm_price: f64,
    pub intrinsic_value: f64,
    pub power_exponent_beta: f64,
    pub closed_form_trigger_boundary_i: f64,
    pub bjerksund_stensland_american_price: f64,
    pub early_exercise_premium: f64,
    pub is_immediate_exercise_optimal: bool,
}

pub fn evaluate_bjerksund_stensland_closed_form_american_option(
    spec: &BjerksundStenslandAmericanOptionSpec,
) -> Result<BjerksundStenslandAmericanOptionReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    ]) && spec.spot_price > 0.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 0.0
        && spec.strike_price <= 100_000.0
        && (0.01..=10.0).contains(&spec.expiry_years)
        && (0.001..=0.30).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.dividend_yield)
        && (!spec.is_call || spec.dividend_yield >= 0.001)
        && (0.02..=1.50).contains(&spec.volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Bjerksund-Stensland American option input is invalid".into(),
        ));
    }

    let (s, k, r, q, v, t, call) = (
        spec.spot_price,
        spec.strike_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.expiry_years,
        spec.is_call,
    );
    let european_bsm_price = ql_vol::black_scholes_price(s, k, v, t, r, q, call);
    let intrinsic_value = (if call { s - k } else { k - s }).max(0.);
    let (raw_price, power_exponent_beta, trigger) = if call {
        crate::american::bs93_active(s, k, r, q, v, t)
    } else {
        crate::american::bs93_active(k, s, q, r, v, t)
    };
    let closed_form_trigger_boundary_i = if call { trigger } else { k * (s / trigger) };
    let is_immediate_exercise_optimal = if call { s >= trigger } else { k >= trigger };
    let bjerksund_stensland_american_price = raw_price.max(european_bsm_price).max(intrinsic_value);
    let early_exercise_premium = (bjerksund_stensland_american_price - european_bsm_price).max(0.0);
    crate::checked_instrument_report!(
        BjerksundStenslandAmericanOptionReport {
            european_bsm_price,
            intrinsic_value,
            power_exponent_beta,
            closed_form_trigger_boundary_i,
            bjerksund_stensland_american_price,
            early_exercise_premium,
            is_immediate_exercise_optimal => raw,
        },
        err: InstrumentError::InvalidRequest(
            "Bjerksund-Stensland American option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KirkTwoAssetSpreadOptionSpec {
    pub is_call: bool,
    pub spot_asset_1: f64,
    pub spot_asset_2: f64,
    pub strike_spread_k: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield_1: f64,
    pub dividend_yield_2: f64,
    pub volatility_1: f64,
    pub volatility_2: f64,
    pub correlation_rho: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KirkTwoAssetSpreadOptionReport {
    pub forward_asset_1: f64,
    pub forward_asset_2: f64,
    pub expected_forward_spread: f64,
    pub kirk_effective_volatility: f64,
    pub kirk_spread_option_price: f64,
    pub bachelier_normal_spread_option_benchmark: f64,
    pub correlation_sensitivity_cega: f64,
}

pub fn evaluate_kirk_two_asset_spread_option(
    spec: &KirkTwoAssetSpreadOptionSpec,
) -> Result<KirkTwoAssetSpreadOptionReport, InstrumentError> {
    let finite_domain = crate::all_finite(&[
        spec.spot_asset_1,
        spec.spot_asset_2,
        spec.strike_spread_k,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield_1,
        spec.dividend_yield_2,
        spec.volatility_1,
        spec.volatility_2,
        spec.correlation_rho,
    ]) && (1.0..=100_000.0).contains(&spec.spot_asset_1)
        && (1.0..=100_000.0).contains(&spec.spot_asset_2)
        && (0.0..=50_000.0).contains(&spec.strike_spread_k)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield_1)
        && (0.0..=0.25).contains(&spec.dividend_yield_2)
        && (0.02..=1.20).contains(&spec.volatility_1)
        && (0.02..=1.20).contains(&spec.volatility_2)
        && (-0.98..=0.98).contains(&spec.correlation_rho);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Kirk two-asset spread option input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let df = (-spec.risk_free_rate * t).exp();
    let forward_asset_1 =
        spec.spot_asset_1 * ((spec.risk_free_rate - spec.dividend_yield_1) * t).exp();
    let forward_asset_2 =
        spec.spot_asset_2 * ((spec.risk_free_rate - spec.dividend_yield_2) * t).exp();
    let expected_forward_spread = forward_asset_1 - forward_asset_2;
    let denom = forward_asset_2 + spec.strike_spread_k;
    let weighted_vol = spec.volatility_2 * (forward_asset_2 / denom);
    let spread_vol =
        |a: f64, b: f64| ((a - b).powi(2) + 2. * (1. - spec.correlation_rho) * a * b).sqrt();
    let kirk_effective_volatility = spread_vol(spec.volatility_1, weighted_vol);
    let (kirk_spread_option_price, _, _, vega, ..) = ql_vol::black76_greeks(
        forward_asset_1,
        denom,
        kirk_effective_volatility,
        t,
        df,
        spec.is_call,
    );
    // Hold the forwards and marginal volatilities fixed when varying rho.
    let correlation_sensitivity_cega =
        -vega * spec.volatility_1 * weighted_vol / kirk_effective_volatility;
    let sigma_norm = spread_vol(
        forward_asset_1 * spec.volatility_1,
        forward_asset_2 * spec.volatility_2,
    );
    let bachelier_normal_spread_option_benchmark = ql_vol::bachelier_price(
        expected_forward_spread,
        spec.strike_spread_k,
        sigma_norm,
        t,
        df,
        spec.is_call,
    );

    crate::checked_instrument_report!(
        KirkTwoAssetSpreadOptionReport {
            forward_asset_1,
            forward_asset_2,
            expected_forward_spread,
            kirk_effective_volatility,
            kirk_spread_option_price,
            bachelier_normal_spread_option_benchmark,
            correlation_sensitivity_cega,
        },
        err: InstrumentError::Valuation(
            "Kirk two-asset spread option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BasketOptionMomentMatchedValuationSpec {
    pub is_call: bool,
    pub weights: [f64; 3],
    pub spot_prices: [f64; 3],
    pub dividend_yields: [f64; 3],
    pub volatilities: [f64; 3],
    pub corr_12: f64,
    pub corr_13: f64,
    pub corr_23: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BasketOptionMomentMatchedValuationReport {
    pub basket_forward_first_moment_m1: f64,
    pub basket_forward_second_moment_m2: f64,
    pub levy_effective_basket_volatility: f64,
    pub levy_moment_matched_option_price: f64,
    /// Gentle's shifted geometric approximation. The historical field name
    /// does not guarantee a one-sided error for a shifted strike.
    pub gentle_geometric_lower_bound_price: f64,
    pub moment_matching_over_geometric_spread: f64,
}

pub fn evaluate_basket_option_levy_moment_matching_and_lower_bound(
    spec: &BasketOptionMomentMatchedValuationSpec,
) -> Result<BasketOptionMomentMatchedValuationReport, InstrumentError> {
    let determinant = 1.0 - spec.corr_12.powi(2) - spec.corr_13.powi(2) - spec.corr_23.powi(2)
        + 2.0 * spec.corr_12 * spec.corr_13 * spec.corr_23;
    let valid = crate::all_finite(&[
        spec.weights[0],
        spec.weights[1],
        spec.weights[2],
        spec.spot_prices[0],
        spec.spot_prices[1],
        spec.spot_prices[2],
        spec.dividend_yields[0],
        spec.dividend_yields[1],
        spec.dividend_yields[2],
        spec.volatilities[0],
        spec.volatilities[1],
        spec.volatilities[2],
        spec.corr_12,
        spec.corr_13,
        spec.corr_23,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
    ]) && spec
        .weights
        .iter()
        .all(|weight| (0.05..=0.90).contains(weight))
        && (spec.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-6
        && spec
            .spot_prices
            .iter()
            .all(|spot| (1.0..=100_000.0).contains(spot))
        && spec
            .dividend_yields
            .iter()
            .all(|yield_rate| (0.0..=0.25).contains(yield_rate))
        && spec
            .volatilities
            .iter()
            .all(|volatility| (0.02..=1.20).contains(volatility))
        && (-0.45..=0.98).contains(&spec.corr_12)
        && (-0.45..=0.98).contains(&spec.corr_13)
        && (-0.45..=0.98).contains(&spec.corr_23)
        && determinant > 1e-4
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Basket option moment-matched valuation input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let df = (-spec.risk_free_rate * t).exp();
    let forwards = [
        spec.spot_prices[0] * ((spec.risk_free_rate - spec.dividend_yields[0]) * t).exp(),
        spec.spot_prices[1] * ((spec.risk_free_rate - spec.dividend_yields[1]) * t).exp(),
        spec.spot_prices[2] * ((spec.risk_free_rate - spec.dividend_yields[2]) * t).exp(),
    ];
    let basket_forward_first_moment_m1 = (0..3)
        .map(|index| spec.weights[index] * forwards[index])
        .sum::<f64>();
    let corr_mat = [
        [1.0, spec.corr_12, spec.corr_13],
        [spec.corr_12, 1.0, spec.corr_23],
        [spec.corr_13, spec.corr_23, 1.0],
    ];
    let mut basket_forward_second_moment_m2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            basket_forward_second_moment_m2 += spec.weights[i]
                * spec.weights[j]
                * forwards[i]
                * forwards[j]
                * (corr_mat[i][j] * spec.volatilities[i] * spec.volatilities[j] * t).exp();
        }
    }
    let levy_effective_basket_volatility = (f64::max(
        basket_forward_second_moment_m2 / basket_forward_first_moment_m1.powi(2),
        1.0 + 1e-12,
    )
    .ln()
        / t)
        .sqrt();
    let levy_moment_matched_option_price = ql_vol::black76_price(
        basket_forward_first_moment_m1,
        spec.strike_price,
        levy_effective_basket_volatility,
        t,
        df,
        spec.is_call,
    );

    let normalized_forward_weights = [
        (spec.weights[0] * forwards[0]) / basket_forward_first_moment_m1,
        (spec.weights[1] * forwards[1]) / basket_forward_first_moment_m1,
        (spec.weights[2] * forwards[2]) / basket_forward_first_moment_m1,
    ];
    let mut geometric_variance = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            geometric_variance += normalized_forward_weights[i]
                * normalized_forward_weights[j]
                * corr_mat[i][j]
                * spec.volatilities[i]
                * spec.volatilities[j];
        }
    }
    let geometric_variance = geometric_variance.max(1e-12);
    let geometric_volatility = geometric_variance.sqrt();
    let weighted_individual_variance = (0..3)
        .map(|index| normalized_forward_weights[index] * spec.volatilities[index].powi(2))
        .sum::<f64>();
    let geometric_forward = basket_forward_first_moment_m1
        * (-0.5 * (weighted_individual_variance - geometric_variance) * t).exp();
    let effective_shifted_strike =
        spec.strike_price - (basket_forward_first_moment_m1 - geometric_forward);
    // Matching the basket mean can put the shifted strike below zero.
    // In that case the geometric call is certain to exercise.
    let gentle_geometric_lower_bound_price = ql_vol::black76_price_with_difference(
        geometric_forward,
        effective_shifted_strike,
        basket_forward_first_moment_m1 - spec.strike_price,
        geometric_volatility,
        t,
        df,
        spec.is_call,
    );
    let moment_matching_over_geometric_spread =
        levy_moment_matched_option_price - gentle_geometric_lower_bound_price;
    crate::checked_instrument_report!(
        BasketOptionMomentMatchedValuationReport {
            basket_forward_first_moment_m1,
            basket_forward_second_moment_m2,
            levy_effective_basket_volatility,
            levy_moment_matched_option_price,
            gentle_geometric_lower_bound_price,
            moment_matching_over_geometric_spread,
        },
        err: InstrumentError::Valuation(
            "Basket option moment-matched valuation result is non-finite".into(),
        ),
    )
}
