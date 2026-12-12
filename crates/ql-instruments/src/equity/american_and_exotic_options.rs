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
        || (spec.barrier_level - spec.spot_price).abs() <= 1e-9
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

    let s = spec.spot_price;
    let k = spec.strike_price;
    let h = spec.barrier_level;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_or_borrow_yield;
    let b = r - q;
    let sigma = spec.volatility;
    let vol_sqrt_t = sigma * t.sqrt();
    let is_down_barrier = s > h;
    let x = (h / s).ln().abs();
    let dir = if h > s { 1.0 } else { -1.0 };
    let nu = b - 0.5 * sigma * sigma;
    let nu_dir = dir * nu;
    let z1 = (-x + nu_dir * t) / vol_sqrt_t;
    let z2 = (-x - nu_dir * t) / vol_sqrt_t;
    let exponent = (2.0 * nu_dir * x / (sigma * sigma)).clamp(-500.0, 500.0);
    let risk_neutral_barrier_touch_probability = (ql_math::distributions::norm_cdf(z1)
        + exponent.exp() * ql_math::distributions::norm_cdf(z2))
    .clamp(0.0, 1.0);
    let no_touch_survival_probability = 1.0 - risk_neutral_barrier_touch_probability;
    let discounted_expiry_rebate_on_touch =
        (-r * t).exp() * spec.cash_rebate_at_expiry * risk_neutral_barrier_touch_probability;

    let (call_vanilla, put_vanilla) = bs_call_put(s, k, t, r, q, sigma);
    let vanilla_european_option_price = if spec.is_call {
        call_vanilla
    } else {
        put_vanilla
    };

    let phi = if spec.is_call { 1.0 } else { -1.0 };
    let eta = if is_down_barrier { 1.0 } else { -1.0 };
    let mu = (b - 0.5 * sigma * sigma) / (sigma * sigma);
    let lambda = 1.0 + mu;
    let x1 = (s / k).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let x2 = (s / h).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let y1 = ((h * h) / (s * k)).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let y2 = (h / s).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let df_q = (-q * t).exp();
    let df_r = (-r * t).exp();
    let hs_ratio = h / s;
    let pow_2lambda = hs_ratio.powf(2.0 * lambda);
    let pow_2lambda_minus_2 = hs_ratio.powf(2.0 * lambda - 2.0);
    let term_a = phi * s * df_q * ql_math::distributions::norm_cdf(phi * x1)
        - phi * k * df_r * ql_math::distributions::norm_cdf(phi * (x1 - vol_sqrt_t));
    let term_b = phi * s * df_q * ql_math::distributions::norm_cdf(phi * x2)
        - phi * k * df_r * ql_math::distributions::norm_cdf(phi * (x2 - vol_sqrt_t));
    let term_c = phi * s * df_q * pow_2lambda * ql_math::distributions::norm_cdf(eta * y1)
        - phi
            * k
            * df_r
            * pow_2lambda_minus_2
            * ql_math::distributions::norm_cdf(eta * (y1 - vol_sqrt_t));
    let term_d = phi * s * df_q * pow_2lambda * ql_math::distributions::norm_cdf(eta * y2)
        - phi
            * k
            * df_r
            * pow_2lambda_minus_2
            * ql_math::distributions::norm_cdf(eta * (y2 - vol_sqrt_t));
    let raw_ki = match (spec.is_call, is_down_barrier) {
        (true, true) => {
            if k >= h {
                term_c
            } else {
                term_a - term_b + term_d
            }
        }
        (true, false) => {
            if k >= h {
                term_a
            } else {
                term_b - term_c + term_d
            }
        }
        (false, true) => {
            if k >= h {
                term_b - term_c + term_d
            } else {
                term_a
            }
        }
        (false, false) => {
            if k >= h {
                term_a - term_b + term_d
            } else {
                term_c
            }
        }
    };
    let knock_in_option_price = raw_ki.clamp(0.0, vanilla_european_option_price);
    let knock_out_option_price = (vanilla_european_option_price - knock_in_option_price).max(0.0);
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

    let v1 = spec.exchange_quantity_1 * spec.asset_1_spot;
    let v2 = spec.exchange_quantity_2 * spec.asset_2_spot;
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
    let vol_sqrt_t = composite_margrabe_volatility * t.sqrt();
    let d1 = ((v1 / v2).ln() + (q2 - q1 + 0.5 * var_m) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let discounted_asset_1_forward_pv = v1 * (-q1 * t).exp();
    let discounted_asset_2_forward_pv = v2 * (-q2 * t).exp();
    let margrabe_exchange_2_for_1_price = (discounted_asset_1_forward_pv
        * ql_math::distributions::norm_cdf(d1)
        - discounted_asset_2_forward_pv * ql_math::distributions::norm_cdf(d2))
    .max(0.0);
    let margrabe_exchange_1_for_2_price = (discounted_asset_2_forward_pv
        * ql_math::distributions::norm_cdf(-d2)
        - discounted_asset_1_forward_pv * ql_math::distributions::norm_cdf(-d1))
    .max(0.0);
    let stulz_max_of_two_assets_pv =
        discounted_asset_2_forward_pv + margrabe_exchange_2_for_1_price;
    let stulz_min_of_two_assets_pv =
        (discounted_asset_1_forward_pv - margrabe_exchange_2_for_1_price).max(0.0);
    let min_max_additivity_residual = (stulz_max_of_two_assets_pv + stulz_min_of_two_assets_pv
        - (discounted_asset_1_forward_pv + discounted_asset_2_forward_pv))
        .abs();
    let margrabe_correlation_cega_d_price_d_rho = -discounted_asset_1_forward_pv
        * t.sqrt()
        * ql_math::distributions::norm_pdf(d1)
        * (s1 * s2 / composite_margrabe_volatility);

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

fn compound_option_log_price_ratio(numerator: f64, denominator: f64) -> f64 {
    crate::bond::brc_log_price_ratio(numerator, denominator)
}

fn compound_option_bs_call(
    spot: f64,
    strike: f64,
    maturity: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    volatility: f64,
) -> f64 {
    if spot <= 0.0 {
        return 0.0;
    }
    crate::bond::de_spiegeleer_bsm_call(
        spot,
        strike,
        dividend_yield,
        maturity,
        risk_free_rate,
        volatility,
    )
}

fn bivariate_standard_normal_cdf_gauss_legendre(x: f64, y: f64, correlation: f64) -> f64 {
    ql_math::bivariate_normal_cdf(x, y, correlation).clamp(0.0, 1.0)
}

/// Value a Geske compound option and solve the two-stage exercise boundary at
/// the first expiry using a deterministic bracketed Newton--bisection search.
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
    let mut lo = 1e-8 * k2;
    let mut hi = (k2 + k1 * (spec.dividend_yield * tau).exp()) * 4.0;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(InstrumentError::InvalidRequest(
            "compound-option critical-spot bracket is non-finite".into(),
        ));
    }
    let mut hi_value = compound_option_bs_call(
        hi,
        k2,
        tau,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    let mut expansions = 0;
    while hi_value < k1 && expansions < 32 {
        hi *= 2.0;
        if !hi.is_finite() {
            break;
        }
        hi_value = compound_option_bs_call(
            hi,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        expansions += 1;
    }
    if !hi_value.is_finite() || hi_value < k1 {
        return Err(InstrumentError::InvalidRequest(
            "unable to bracket the compound critical underlying spot".into(),
        ));
    }
    let mut lo_value = compound_option_bs_call(
        lo,
        k2,
        tau,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    if lo_value >= k1 {
        lo = 0.0;
        lo_value = 0.0;
    }
    if lo_value >= k1 {
        return Err(InstrumentError::InvalidRequest(
            "critical underlying spot lower bracket is invalid".into(),
        ));
    }
    let discount_dividend = (-spec.dividend_yield * tau).exp();
    let mut best_spot = 0.5 * (lo + hi);
    let mut best_residual = f64::INFINITY;
    for _ in 0..96 {
        let midpoint = 0.5 * (lo + hi);
        let midpoint_value = compound_option_bs_call(
            midpoint,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        let midpoint_error = midpoint_value - k1;
        if midpoint_error.abs() < best_residual {
            best_spot = midpoint;
            best_residual = midpoint_error.abs();
        }
        let vol_sqrt_tau = spec.volatility * tau.sqrt();
        let d1 = (compound_option_log_price_ratio(midpoint, k2)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.volatility * spec.volatility)
                * tau)
            / vol_sqrt_tau;
        let delta = discount_dividend * ql_math::distributions::norm_cdf(d1);
        let newton = if delta.is_finite() && delta > 1e-14 {
            midpoint - midpoint_error / delta
        } else {
            midpoint
        };
        let trial = if newton > lo && newton < hi && newton.is_finite() {
            newton
        } else {
            midpoint
        };
        let trial_value = compound_option_bs_call(
            trial,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        let trial_error = trial_value - k1;
        if trial_error.abs() < best_residual {
            best_spot = trial;
            best_residual = trial_error.abs();
        }
        if trial_error >= 0.0 {
            hi = trial;
        } else {
            lo = trial;
        }
    }
    let critical_underlying_spot_at_t1 = best_spot;
    let underlying_call_at_critical_spot_residual = best_residual;
    if !critical_underlying_spot_at_t1.is_finite()
        || !underlying_call_at_critical_spot_residual.is_finite()
        || underlying_call_at_critical_spot_residual > 1e-12
    {
        return Err(InstrumentError::InvalidRequest(
            "critical underlying spot solver did not reach the requested residual".into(),
        ));
    }

    let rho = (t1 / t2).sqrt();
    let sigma = spec.volatility;
    let a1 = (compound_option_log_price_ratio(spec.spot, critical_underlying_spot_at_t1)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t1)
        / (sigma * t1.sqrt());
    let a2 = a1 - sigma * t1.sqrt();
    let b1 = (compound_option_log_price_ratio(spec.spot, k2)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t2)
        / (sigma * t2.sqrt());
    let b2 = b1 - sigma * t2.sqrt();
    let call_on_call_price = (spec.spot
        * (-spec.dividend_yield * t2).exp()
        * bivariate_standard_normal_cdf_gauss_legendre(a1, b1, rho)
        - k2 * (-spec.risk_free_rate * t2).exp()
            * bivariate_standard_normal_cdf_gauss_legendre(a2, b2, rho)
        - k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(a2))
    .max(0.0);
    let put_on_call_price = (k2
        * (-spec.risk_free_rate * t2).exp()
        * bivariate_standard_normal_cdf_gauss_legendre(-a2, b2, -rho)
        - spec.spot
            * (-spec.dividend_yield * t2).exp()
            * bivariate_standard_normal_cdf_gauss_legendre(-a1, b1, -rho)
        + k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(-a2))
    .max(0.0);
    let underlying_european_call_price_t2 =
        spec.spot * (-spec.dividend_yield * t2).exp() * ql_math::distributions::norm_cdf(b1)
            - k2 * (-spec.risk_free_rate * t2).exp() * ql_math::distributions::norm_cdf(b2);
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
    let b = r - q;
    let sigma = spec.volatility;
    let v = sigma * t.sqrt();
    let gamma = sigma * sigma / (2.0 * b);
    let discount_q = (-q * t).exp();
    let discount_r = (-r * t).exp();
    let carry_growth = (b * t).exp();

    let a1 = ((s / m).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let a2 = a1 - v;
    let a3 = a1 - 2.0 * b * t.sqrt() / sigma;
    let floating_strike_lookback_call_price = s * discount_q * ql_math::distributions::norm_cdf(a1)
        - m * discount_r * ql_math::distributions::norm_cdf(a2)
        + s * discount_r
            * gamma
            * ((s / m).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(-a3)
                - carry_growth * ql_math::distributions::norm_cdf(-a1));

    let b1 = ((s / max_spot).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let b2 = b1 - v;
    let b3 = b1 - 2.0 * b * t.sqrt() / sigma;
    let floating_strike_lookback_put_price =
        max_spot * discount_r * ql_math::distributions::norm_cdf(-b2)
            - s * discount_q * ql_math::distributions::norm_cdf(-b1)
            + s * discount_r
                * gamma
                * (-(s / max_spot).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(b3)
                    + carry_growth * ql_math::distributions::norm_cdf(b1));

    let max_strike = max_spot.max(x);
    let e1 = ((s / max_strike).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let e2 = e1 - v;
    let e3 = e1 - 2.0 * b * t.sqrt() / sigma;
    let fixed_strike_lookback_call_price = (max_spot - x).max(0.0) * discount_r
        + s * discount_q * ql_math::distributions::norm_cdf(e1)
        - max_strike * discount_r * ql_math::distributions::norm_cdf(e2)
        + s * discount_r
            * gamma
            * (-(s / max_strike).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(e3)
                + carry_growth * ql_math::distributions::norm_cdf(e1));

    let min_strike = m.min(x);
    let f1 = ((s / min_strike).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let f2 = f1 - v;
    let f3 = f1 - 2.0 * b * t.sqrt() / sigma;
    let fixed_strike_lookback_put_price = (x - m).max(0.0) * discount_r
        + min_strike * discount_r * ql_math::distributions::norm_cdf(-f2)
        - s * discount_q * ql_math::distributions::norm_cdf(-f1)
        + s * discount_r
            * gamma
            * ((s / min_strike).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(-f3)
                - carry_growth * ql_math::distributions::norm_cdf(-f1));

    let vanilla_european_call_at_running_min_price =
        s * discount_q * ql_math::distributions::norm_cdf(a1)
            - m * discount_r * ql_math::distributions::norm_cdf(a2);
    let vanilla_european_put_at_running_max_price =
        max_spot * discount_r * ql_math::distributions::norm_cdf(-b2)
            - s * discount_q * ql_math::distributions::norm_cdf(-b1);
    let lookback_min_strike_bonus_over_vanilla_call =
        floating_strike_lookback_call_price - vanilla_european_call_at_running_min_price;
    let lookback_max_strike_bonus_over_vanilla_put =
        floating_strike_lookback_put_price - vanilla_european_put_at_running_max_price;
    let expected_discounted_running_max_pv = floating_strike_lookback_put_price + s * discount_q;
    let expected_discounted_running_min_pv = s * discount_q - floating_strike_lookback_call_price;
    let fixed_call_at_m = s * discount_q * ql_math::distributions::norm_cdf(b1)
        - max_spot * discount_r * ql_math::distributions::norm_cdf(b2)
        + s * discount_r
            * gamma
            * (-(s / max_spot).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(b3)
                + carry_growth * ql_math::distributions::norm_cdf(b1));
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
    let delta_t = t / n_f;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;

    let effective_geometric_volatility =
        sigma * (((n_f + 1.0) * (2.0 * n_f + 1.0)) / (6.0 * n_f * n_f)).sqrt();
    let effective_geometric_carry_rate = (n_f + 1.0) / (2.0 * n_f) * (b - 0.5 * sigma * sigma)
        + 0.5 * effective_geometric_volatility * effective_geometric_volatility;
    let v_g = effective_geometric_volatility * t.sqrt();
    let d1_g = ((s / k).ln()
        + (effective_geometric_carry_rate
            + 0.5 * effective_geometric_volatility * effective_geometric_volatility)
            * t)
        / v_g;
    let d2_g = d1_g - v_g;
    let kemna_vorst_geometric_call_price = (s
        * ((effective_geometric_carry_rate - r) * t).exp()
        * ql_math::distributions::norm_cdf(d1_g)
        - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2_g))
    .max(0.0);
    let kemna_vorst_geometric_put_price =
        (k * (-r * t).exp() * ql_math::distributions::norm_cdf(-d2_g)
            - s * ((effective_geometric_carry_rate - r) * t).exp()
                * ql_math::distributions::norm_cdf(-d1_g))
        .max(0.0);

    let mut diag_sum = 0.0;
    let mut off_diag_sum = 0.0;
    let mut suffix_exp_b = 0.0;
    for i in (1..=n).rev() {
        let i_f = i as f64;
        let exp_b_i = (b * i_f * delta_t).exp();
        diag_sum += ((2.0 * b + sigma * sigma) * i_f * delta_t).exp();
        off_diag_sum += 2.0 * ((b + sigma * sigma) * i_f * delta_t).exp() * suffix_exp_b;
        suffix_exp_b += exp_b_i;
    }
    let arithmetic_average_first_moment_ratio = suffix_exp_b / n_f;
    let arithmetic_average_second_moment_ratio = (diag_sum + off_diag_sum) / (n_f * n_f);
    let b_a = arithmetic_average_first_moment_ratio.ln() / t;
    let var_a = ((arithmetic_average_second_moment_ratio
        / (arithmetic_average_first_moment_ratio * arithmetic_average_first_moment_ratio))
        .max(1.0 + 1e-15))
    .ln()
        / t;
    let turnbull_wakeman_effective_volatility = var_a.sqrt();
    let v_a = turnbull_wakeman_effective_volatility * t.sqrt();
    let d1_a = ((s / k).ln() + (b_a + 0.5 * var_a) * t) / v_a;
    let d2_a = d1_a - v_a;
    let turnbull_wakeman_arithmetic_call_price =
        (s * ((b_a - r) * t).exp() * ql_math::distributions::norm_cdf(d1_a)
            - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2_a))
        .max(0.0);
    let turnbull_wakeman_arithmetic_put_price =
        (k * (-r * t).exp() * ql_math::distributions::norm_cdf(-d2_a)
            - s * ((b_a - r) * t).exp() * ql_math::distributions::norm_cdf(-d1_a))
        .max(0.0);
    let arithmetic_over_geometric_call_spread =
        turnbull_wakeman_arithmetic_call_price - kemna_vorst_geometric_call_price;
    let vanilla_european_call_price = compound_option_bs_call(s, k, t, r, q, sigma);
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

    let bsm_put = |s: f64, tau: f64| -> f64 {
        let v = spec.volatility * tau.sqrt();
        let d1 = ((s / spec.strike_price).ln()
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.volatility.powi(2)) * tau)
            / v;
        let d2 = d1 - v;
        (spec.strike_price * (-spec.risk_free_rate * tau).exp() * ql_math::norm_cdf(-d2)
            - s * (-spec.dividend_yield * tau).exp() * ql_math::norm_cdf(-d1))
        .max(0.0)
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

    let mut low = 1e-4 * spec.strike_price;
    let mut high = spec.strike_price;
    for _ in 0..50 {
        let mid = 0.5 * (low + high);
        let exercise_value = spec.strike_price - mid;
        let residual = exercise_value - bsm_put(mid, dt2);
        if residual > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let half_life_critical_exercise_spot_s2 = 0.5 * (low + high);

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

    let raw_gj =
        4.5 * three_date_bermudan_put_p3 - 4.0 * two_date_bermudan_put_p2 + 0.5 * european_put_p1;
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
    if !bgk_shifted_effective_barrier_level.is_finite() {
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
    let cont_rep =
        evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(&continuous_spec)?;
    let shifted_spec = SingleBarrierOptionSpec {
        barrier_level: bgk_shifted_effective_barrier_level,
        ..continuous_spec
    };
    let disc_rep =
        evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(&shifted_spec)?;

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

fn baw_european_price_and_d1(
    spot: f64,
    strike: f64,
    maturity_years: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    volatility: f64,
    is_call: bool,
) -> (f64, f64) {
    let b = risk_free_rate - dividend_yield;
    let sqrt_t = maturity_years.sqrt();
    let volatility_sqrt_t = volatility * sqrt_t;
    let d1 = ((spot / strike).ln() + (b + 0.5 * volatility * volatility) * maturity_years)
        / volatility_sqrt_t;
    let d2 = d1 - volatility_sqrt_t;
    let discount_r = (-risk_free_rate * maturity_years).exp();
    let discount_q = (-dividend_yield * maturity_years).exp();
    let price = if is_call {
        (spot * discount_q * ql_math::norm_cdf(d1) - strike * discount_r * ql_math::norm_cdf(d2))
            .max(0.0)
    } else {
        (strike * discount_r * ql_math::norm_cdf(-d2) - spot * discount_q * ql_math::norm_cdf(-d1))
            .max(0.0)
    };
    (price, d1)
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

    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let t = spec.maturity_years;
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = sigma * sqrt_t;
    let discount_q = (-q * t).exp();
    let b = r - q;
    let (european_bsm_price, _) =
        baw_european_price_and_d1(spec.spot, spec.strike, t, r, q, sigma, spec.is_call);
    let intrinsic_value = if spec.is_call {
        (spec.spot - spec.strike).max(0.0)
    } else {
        (spec.strike - spec.spot).max(0.0)
    };

    if spec.is_call && q <= 1e-12 {
        let american_option_price = european_bsm_price.max(intrinsic_value);
        return crate::checked_instrument_report!(
            BaroneAdesiWhaleyAmericanOptionReport {
                european_bsm_price,
                intrinsic_value,
                critical_spot_boundary_s_star: 1e12,
                quadratic_exponent_q: 0.0,
                early_exercise_premium: 0.0,
                american_option_price,
                is_immediate_exercise_optimal: false => raw,
            },
            err: InstrumentError::Valuation(
                "Barone-Adesi-Whaley American option result is non-finite".into(),
            ),
        );
    }

    let m = 2.0 * r / (sigma * sigma);
    let n = 2.0 * b / (sigma * sigma);
    let rt = r * t;
    let h = -(-rt).exp_m1();
    let k_h = if rt < 1e-6 {
        (2.0 / (sigma * sigma * t)) * (1.0 + 0.5 * rt + rt * rt / 12.0)
    } else {
        m / h
    };
    let discriminant = (n - 1.0).powi(2) + 4.0 * k_h;
    if !discriminant.is_finite() || discriminant < 0.0 {
        return Err(InstrumentError::Valuation(
            "Barone-Adesi-Whaley quadratic discriminant is invalid".into(),
        ));
    }
    let root = discriminant.sqrt();

    let (
        quadratic_exponent_q,
        critical_spot_boundary_s_star,
        early_exercise_premium,
        american_option_price,
        is_immediate_exercise_optimal,
    ) = if spec.is_call {
        let quadratic_exponent_q = (-(n - 1.0) + root) / 2.0;
        if !quadratic_exponent_q.is_finite() || quadratic_exponent_q <= 1.0 {
            return Err(InstrumentError::Valuation(
                "call quadratic exponent is outside its domain".into(),
            ));
        }
        let s_infinity = spec.strike / (1.0 - 1.0 / quadratic_exponent_q);
        let h_2 = -(b * t + 2.0 * sigma * sqrt_t) * spec.strike / (s_infinity - spec.strike);
        let initial = spec.strike + (s_infinity - spec.strike) * (1.0 - h_2.exp());
        let lower = spec.strike * 1.0001;
        let upper = s_infinity.max(spec.strike * 50.0);
        let mut s_star = if initial.is_finite() {
            initial.clamp(lower, upper)
        } else {
            (spec.strike * 1.35).clamp(lower, upper)
        };
        let residual = |s: f64| -> f64 {
            let (c_value, d1) = baw_european_price_and_d1(s, spec.strike, t, r, q, sigma, true);
            let cdf = ql_math::norm_cdf(d1);
            (s - spec.strike) - c_value - s / quadratic_exponent_q * (1.0 - discount_q * cdf)
        };
        for _ in 0..60 {
            let (c_value, d1) =
                baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, true);
            let cdf = ql_math::norm_cdf(d1);
            let pdf = ql_math::norm_pdf(d1);
            let growth_term = 1.0 - discount_q * cdf;
            let f_value =
                (s_star - spec.strike) - c_value - s_star / quadratic_exponent_q * growth_term;
            if !f_value.is_finite() || f_value.abs() <= 1e-12 * spec.strike.max(1.0) {
                break;
            }
            let derivative = (1.0 - 1.0 / quadratic_exponent_q) * growth_term
                + discount_q * pdf / (quadratic_exponent_q * sigma_sqrt_t);
            if !derivative.is_finite() || derivative.abs() <= 1e-14 {
                break;
            }
            let current_abs = f_value.abs();
            let mut damping = 1.0;
            let mut candidate = (s_star - f_value / derivative).clamp(lower, upper);
            while damping > 1.0 / 64.0 {
                let candidate_residual = residual(candidate);
                if candidate_residual.is_finite() && candidate_residual.abs() <= current_abs {
                    break;
                }
                damping *= 0.5;
                candidate = (s_star - damping * f_value / derivative).clamp(lower, upper);
            }
            if !candidate.is_finite() {
                break;
            }
            if (candidate - s_star).abs() <= 1e-12 * s_star.max(1.0) {
                s_star = candidate;
                break;
            }
            s_star = candidate;
        }
        let (_, d1_star) = baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, true);
        let a_2 = s_star / quadratic_exponent_q * (1.0 - discount_q * ql_math::norm_cdf(d1_star));
        if spec.spot >= s_star {
            let premium = (spec.spot - spec.strike - european_bsm_price).max(0.0);
            (
                quadratic_exponent_q,
                s_star,
                premium,
                (spec.spot - spec.strike).max(european_bsm_price),
                true,
            )
        } else {
            let premium = (a_2 * (spec.spot / s_star).powf(quadratic_exponent_q)).max(0.0);
            let price = (european_bsm_price + premium).max(intrinsic_value);
            (quadratic_exponent_q, s_star, premium, price, false)
        }
    } else {
        let quadratic_exponent_q = (-(n - 1.0) - root) / 2.0;
        if !quadratic_exponent_q.is_finite() || quadratic_exponent_q >= 0.0 {
            return Err(InstrumentError::Valuation(
                "put quadratic exponent is outside its domain".into(),
            ));
        }
        let lower = spec.strike * 1e-4;
        let upper = spec.strike * 0.9999;
        let mut s_star = (0.80 * spec.strike).clamp(lower, upper);
        let residual = |s: f64| -> f64 {
            let (p_value, d1) = baw_european_price_and_d1(s, spec.strike, t, r, q, sigma, false);
            let cdf = ql_math::norm_cdf(-d1);
            (spec.strike - s) - p_value + s / quadratic_exponent_q * (1.0 - discount_q * cdf)
        };
        for _ in 0..60 {
            let (p_value, d1) =
                baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, false);
            let cdf = ql_math::norm_cdf(-d1);
            let pdf = ql_math::norm_pdf(d1);
            let growth_term = 1.0 - discount_q * cdf;
            let f_value =
                (spec.strike - s_star) - p_value + s_star / quadratic_exponent_q * growth_term;
            if !f_value.is_finite() || f_value.abs() <= 1e-12 * spec.strike.max(1.0) {
                break;
            }
            let derivative = -(1.0 - 1.0 / quadratic_exponent_q) * growth_term
                + discount_q * pdf / (quadratic_exponent_q * sigma_sqrt_t);
            if !derivative.is_finite() || derivative.abs() <= 1e-14 {
                break;
            }
            let current_abs = f_value.abs();
            let mut damping = 1.0;
            let mut candidate = (s_star - f_value / derivative).clamp(lower, upper);
            while damping > 1.0 / 64.0 {
                let candidate_residual = residual(candidate);
                if candidate_residual.is_finite() && candidate_residual.abs() <= current_abs {
                    break;
                }
                damping *= 0.5;
                candidate = (s_star - damping * f_value / derivative).clamp(lower, upper);
            }
            if !candidate.is_finite() {
                break;
            }
            if (candidate - s_star).abs() <= 1e-12 * s_star.max(1.0) {
                s_star = candidate;
                break;
            }
            s_star = candidate;
        }
        let (_, d1_star) = baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, false);
        let a_1 = -s_star / quadratic_exponent_q * (1.0 - discount_q * ql_math::norm_cdf(-d1_star));
        if spec.spot <= s_star {
            let premium = (spec.strike - spec.spot - european_bsm_price).max(0.0);
            (
                quadratic_exponent_q,
                s_star,
                premium,
                (spec.strike - spec.spot).max(european_bsm_price),
                true,
            )
        } else {
            let premium = (a_1 * (spec.spot / s_star).powf(quadratic_exponent_q)).max(0.0);
            let price = (european_bsm_price + premium).max(intrinsic_value);
            (quadratic_exponent_q, s_star, premium, price, false)
        }
    };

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
    let minimum_dividend_for_early_exercise = spec.strike_price * (1.0 - df_post);
    let is_early_exercise_ever_optimal =
        spec.discrete_cash_dividend > minimum_dividend_for_early_exercise + 1e-12;

    let v_full = spec.volatility * spec.expiry_years.sqrt();
    let a1 = ((escrowed_spot_price_sx / spec.strike_price).ln()
        + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.expiry_years)
        / v_full;
    let a2 = a1 - v_full;
    let european_escrowed_bsm_call_price = (escrowed_spot_price_sx * ql_math::norm_cdf(a1)
        - spec.strike_price * df_full * ql_math::norm_cdf(a2))
    .max(0.0);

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
    } else {
        let k = spec.strike_price;
        let r = spec.risk_free_rate;
        let d = spec.discrete_cash_dividend;
        let v_post = spec.volatility * tau_post.sqrt();
        let f = |s: f64| {
            let d1 = ((s / k).ln() + (r + 0.5 * spec.volatility.powi(2)) * tau_post) / v_post;
            let d2 = d1 - v_post;
            let c_post = s * ql_math::norm_cdf(d1) - k * df_post * ql_math::norm_cdf(d2);
            (s + d - k) - c_post
        };
        let mut lo = k * 0.20;
        let mut hi = k * 20.0;
        while hi < 1e7 * k {
            let bsm_hi =
                ql_vol::black_scholes_price(hi, k, spec.volatility, tau_post, r, 0.0, true);
            if (hi + d - k) - bsm_hi >= 0.0 {
                break;
            }
            hi *= 2.0;
        }
        let f_lo = f(lo);
        let f_hi = f(hi);
        if f_lo.is_finite() && f_hi.is_finite() {
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let f_mid = f(mid);
                if f_mid > 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
        let s_star = 0.5 * (lo + hi);
        let v_div = spec.volatility * spec.ex_dividend_time_years.sqrt();
        let b1 = ((escrowed_spot_price_sx / s_star).ln()
            + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.ex_dividend_time_years)
            / v_div;
        let b2 = b1 - v_div;
        let rho_neg = -(spec.ex_dividend_time_years / spec.expiry_years).sqrt();
        let rgw_raw = escrowed_spot_price_sx
            * (ql_math::norm_cdf(b1)
                + bivariate_standard_normal_cdf_gauss_legendre(a1, -b1, rho_neg))
            - spec.strike_price
                * df_full
                * (ql_math::norm_cdf(b2) * (spec.risk_free_rate * tau_post).exp()
                    + bivariate_standard_normal_cdf_gauss_legendre(a2, -b2, rho_neg))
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

fn bs93_call_core(
    s: f64,
    x: f64,
    t: f64,
    r_eff: f64,
    b_eff: f64,
    sigma: f64,
) -> (f64, f64, f64, bool) {
    let sigma2 = sigma * sigma;
    let beta =
        (0.5 - b_eff / sigma2) + ((b_eff / sigma2 - 0.5).powi(2) + 2.0 * r_eff / sigma2).sqrt();
    let b_inf = (beta / (beta - 1.0)) * x;
    let b_zero = x.max((r_eff / (r_eff - b_eff)) * x);
    let h_t = -(b_eff * t + 2.0 * sigma * t.sqrt()) * (b_zero / (b_inf - b_zero));
    let i_trigger = b_zero + (b_inf - b_zero) * (1.0 - h_t.exp());
    if s >= i_trigger {
        return (beta, i_trigger, s - x, true);
    }

    let alpha = (i_trigger - x) * i_trigger.powf(-beta);
    let phi = |s_val: f64, gamma: f64, h_val: f64| -> f64 {
        let lambda = (-r_eff + gamma * b_eff + 0.5 * gamma * (gamma - 1.0) * sigma2) * t;
        let vt = sigma * t.sqrt();
        let d1 = -((s_val / h_val).ln() + (b_eff + (gamma - 0.5) * sigma2) * t) / vt;
        let d2 = d1 - 2.0 * (i_trigger / s_val).ln() / vt;
        let kappa = 2.0 * b_eff / sigma2 + (2.0 * gamma - 1.0);
        lambda.exp()
            * s_val.powf(gamma)
            * (ql_math::norm_cdf(d1) - (i_trigger / s_val).powf(kappa) * ql_math::norm_cdf(d2))
    };
    let val = alpha * s.powf(beta) - alpha * phi(s, beta, i_trigger) + phi(s, 1.0, i_trigger)
        - phi(s, 1.0, x)
        - x * phi(s, 0.0, i_trigger)
        + x * phi(s, 0.0, x);
    (beta, i_trigger, val, false)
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

    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;
    let t = spec.expiry_years;
    let vt = sigma * t.sqrt();
    let d1_eu = ((spec.spot_price / spec.strike_price).ln() + (b + 0.5 * sigma * sigma) * t) / vt;
    let d2_eu = d1_eu - vt;
    let european_bsm_price = if spec.is_call {
        (spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(d1_eu)
            - spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(d2_eu))
        .max(0.0)
    } else {
        (spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(-d2_eu)
            - spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(-d1_eu))
        .max(0.0)
    };
    let intrinsic_value = if spec.is_call {
        (spec.spot_price - spec.strike_price).max(0.0)
    } else {
        (spec.strike_price - spec.spot_price).max(0.0)
    };

    let (
        power_exponent_beta,
        closed_form_trigger_boundary_i,
        raw_price,
        is_immediate_exercise_optimal,
    ) = if spec.is_call {
        bs93_call_core(spec.spot_price, spec.strike_price, t, r, b, sigma)
    } else {
        let r_dual = q.max(1e-6);
        let b_dual = -b;
        let (beta, dual_i, raw_price, immediate) =
            bs93_call_core(spec.strike_price, spec.spot_price, t, r_dual, b_dual, sigma);
        (
            beta,
            spec.spot_price * spec.strike_price / dual_i,
            raw_price,
            immediate,
        )
    };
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
    let kirk_price_for_rho = |rho_val: f64| -> (f64, f64) {
        let denom = forward_asset_2 + spec.strike_spread_k;
        let w = forward_asset_2 / denom;
        let sigma_k = (spec.volatility_1.powi(2)
            - 2.0 * rho_val * w * spec.volatility_1 * spec.volatility_2
            + (w * spec.volatility_2).powi(2))
        .max(1e-12)
        .sqrt();
        let vt = sigma_k * t.sqrt();
        let d1 = ((forward_asset_1 / denom).ln() + 0.5 * sigma_k.powi(2) * t) / vt;
        let d2 = d1 - vt;
        let price = if spec.is_call {
            df * (forward_asset_1 * ql_math::norm_cdf(d1) - denom * ql_math::norm_cdf(d2)).max(0.0)
        } else {
            df * (denom * ql_math::norm_cdf(-d2) - forward_asset_1 * ql_math::norm_cdf(-d1))
                .max(0.0)
        };
        (sigma_k, price)
    };
    let (kirk_effective_volatility, kirk_spread_option_price) =
        kirk_price_for_rho(spec.correlation_rho);
    let rho_plus = (spec.correlation_rho + 1e-4).min(0.995);
    let rho_minus = (spec.correlation_rho - 1e-4).max(-0.995);
    let correlation_sensitivity_cega =
        (kirk_price_for_rho(rho_plus).1 - kirk_price_for_rho(rho_minus).1) / (rho_plus - rho_minus);
    let sigma_norm = (forward_asset_1 * spec.volatility_1).powi(2)
        - 2.0
            * spec.correlation_rho
            * forward_asset_1
            * forward_asset_2
            * spec.volatility_1
            * spec.volatility_2
        + (forward_asset_2 * spec.volatility_2).powi(2);
    let sigma_norm = sigma_norm.max(1e-12).sqrt();
    let std_norm = sigma_norm * t.sqrt();
    let d_n = (expected_forward_spread - spec.strike_spread_k) / std_norm;
    let pdf_dn = (-0.5 * d_n.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let bachelier_normal_spread_option_benchmark = if spec.is_call {
        df * ((expected_forward_spread - spec.strike_spread_k) * ql_math::norm_cdf(d_n)
            + std_norm * pdf_dn)
    } else {
        df * ((spec.strike_spread_k - expected_forward_spread) * ql_math::norm_cdf(-d_n)
            + std_norm * pdf_dn)
    };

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
    let gentle_geometric_lower_bound_price = ql_vol::black76_price(
        geometric_forward,
        effective_shifted_strike.max(1e-6),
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
