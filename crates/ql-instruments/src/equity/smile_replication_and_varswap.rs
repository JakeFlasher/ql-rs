//! Volatility smile/surface analytics (SVI, SSVI, SABR, Dupire local vol,
//! Corrado-Su), Greek P&L attribution, static payoff replication, and variance swaps.

use super::EquityBootstrapError;
use crate::bond::InstrumentError;
use ql_ad::Real;
use serde::{Deserialize, Serialize};

/// Single strike quote in an out-of-the-money option strip for variance swap replication.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceSwapStrikeQuote<T: Real> {
    /// Option strike `K_i` (`> 0`, strictly increasing across strip).
    pub strike: T,
    /// European put price at `K_i` (`>= 0`).
    pub put_price: T,
    /// European call price at `K_i` (`>= 0`).
    pub call_price: T,
}

/// Replicated fair variance swap and convexity-adjusted volatility swap report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReplicatedVarianceSwapReport<T: Real> {
    /// Reference cut-off strike `S_*` (highest strike in strip `<= forward_price`, or first strike if all `> forward_price`).
    pub cutoff_strike: T,
    /// Log-contract forward boundary adjustment `-(2 / T) * ((F_0 / S_*) - 1 - ln(F_0 / S_*))`.
    pub forward_boundary_adjustment: T,
    /// Replicated option-strip integral `(2 * exp(r * T) / T) * sum_i (dK_i / K_i^2) * Q(K_i)`.
    pub option_strip_variance_contribution: T,
    /// Fair variance strike `K_var^2` (annualized variance units).
    pub fair_variance_strike: T,
    /// Fair variance swap volatility strike `K_var = sqrt(K_var^2)`.
    pub fair_variance_swap_vol: T,
    /// Brockhaus-Long / Gatheral vol-of-vol convexity adjustment `Var(sigma^2) / (8 * K_var^3)`.
    pub volatility_swap_convexity_adjustment: T,
    /// Fair volatility swap strike `K_vol = K_var - convexity_adjustment`.
    pub fair_volatility_swap_strike: T,
}

/// Replicate model-free variance and convexity-adjusted volatility swap strikes from an option strip.
pub fn replicate_variance_and_volatility_swap_strikes<T: Real>(
    forward_price: T,
    risk_free_rate: T,
    expiry: f64,
    variance_of_variance: T,
    strip: &[VarianceSwapStrikeQuote<T>],
) -> Result<ReplicatedVarianceSwapReport<T>, EquityBootstrapError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !expiry.is_finite() || expiry <= 0.0 {
            return Err(EquityBootstrapError::InvalidInput(
                "expiry must be finite and positive".into(),
            ));
        }
        if !forward_price.all_lanes_finite() || forward_price.to_f64() <= 0.0 {
            return Err(EquityBootstrapError::InvalidInput(
                "forward_price must be finite and positive".into(),
            ));
        }
        if !risk_free_rate.all_lanes_finite() {
            return Err(EquityBootstrapError::InvalidInput(
                "risk_free_rate must be finite".into(),
            ));
        }
        if !variance_of_variance.all_lanes_finite() || variance_of_variance.to_f64() < 0.0 {
            return Err(EquityBootstrapError::InvalidInput(
                "variance_of_variance must be finite and non-negative".into(),
            ));
        }
        if strip.len() < 3 {
            return Err(EquityBootstrapError::InvalidInput(
                "variance strip requires at least three strikes".into(),
            ));
        }
        for (index, quote) in strip.iter().enumerate() {
            let strike = quote.strike.to_f64();
            let put = quote.put_price.to_f64();
            let call = quote.call_price.to_f64();
            if !quote.strike.all_lanes_finite()
                || !quote.put_price.all_lanes_finite()
                || !quote.call_price.all_lanes_finite()
                || strike <= 0.0
                || put < 0.0
                || call < 0.0
                || (index > 0 && strike <= strip[index - 1].strike.to_f64())
            {
                return Err(EquityBootstrapError::InvalidInput(
                    "variance strip strikes and option prices are outside their domain".into(),
                ));
            }
        }

        let forward = forward_price.to_f64();
        let mut star_idx = 0usize;
        for (index, quote) in strip.iter().enumerate() {
            if quote.strike.to_f64() <= forward {
                star_idx = index;
            }
        }
        let cutoff_strike = strip[star_idx].strike;
        let mut strip_sum = T::zero();
        for index in 0..strip.len() {
            let d_k = if index == 0 {
                strip[1].strike - strip[0].strike
            } else if index == strip.len() - 1 {
                strip[index].strike - strip[index - 1].strike
            } else {
                T::from_f64(0.5) * (strip[index + 1].strike - strip[index - 1].strike)
            };
            let q_i = if index < star_idx {
                strip[index].put_price
            } else if index > star_idx {
                strip[index].call_price
            } else {
                T::from_f64(0.5) * (strip[index].put_price + strip[index].call_price)
            };
            strip_sum += (d_k / (strip[index].strike * strip[index].strike)) * q_i;
        }
        let expiry_t = T::from_f64(expiry);
        let two_over_t = T::from_f64(2.0 / expiry);
        let one = T::from_f64(1.0);
        let ratio = forward_price / cutoff_strike;
        let forward_boundary_adjustment = -(two_over_t * (ratio - one - ratio.ln()));
        let option_strip_variance_contribution =
            two_over_t * (risk_free_rate * expiry_t).exp() * strip_sum;
        let fair_variance_strike = forward_boundary_adjustment + option_strip_variance_contribution;
        if !fair_variance_strike.all_lanes_finite() || fair_variance_strike.to_f64() <= 0.0 {
            return Err(EquityBootstrapError::NonFiniteResult);
        }
        let fair_variance_swap_vol = fair_variance_strike.sqrt();
        let volatility_swap_convexity_adjustment = variance_of_variance
            / (T::from_f64(8.0) * fair_variance_strike * fair_variance_swap_vol);
        let fair_volatility_swap_strike =
            fair_variance_swap_vol - volatility_swap_convexity_adjustment;
        let report = ReplicatedVarianceSwapReport {
            cutoff_strike,
            forward_boundary_adjustment,
            option_strip_variance_contribution,
            fair_variance_strike,
            fair_variance_swap_vol,
            volatility_swap_convexity_adjustment,
            fair_volatility_swap_strike,
        };
        if ![
            report.cutoff_strike,
            report.forward_boundary_adjustment,
            report.option_strip_variance_contribution,
            report.fair_variance_strike,
            report.fair_variance_swap_vol,
            report.volatility_swap_convexity_adjustment,
            report.fair_volatility_swap_strike,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(EquityBootstrapError::NonFiniteResult);
        }
        Ok(report)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreekPnlAttributionSpec {
    pub initial_spot_price: f64,
    pub terminal_spot_price: f64,
    pub initial_implied_volatility: f64,
    pub terminal_implied_volatility: f64,
    pub initial_short_rate: f64,
    pub terminal_short_rate: f64,
    pub elapsed_time_years: f64,
    pub actual_option_value_change: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega_per_unit_vol: f64,
    pub theta_per_year: f64,
    pub rho_per_unit_rate: f64,
    pub vanna_d_delta_d_vol: f64,
    pub volga_d_vega_d_vol: f64,
    pub rehedge_intervals_per_elapsed_period: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreekPnlAttributionReport {
    pub delta_pnl: f64,
    pub gamma_pnl: f64,
    pub theta_pnl: f64,
    pub vega_pnl: f64,
    pub rho_pnl: f64,
    pub vanna_cross_pnl: f64,
    pub volga_convexity_pnl: f64,
    pub realized_vs_implied_gamma_theta_carry_pnl: f64,
    pub total_explained_taylor_pnl: f64,
    pub unexplained_higher_order_residual_pnl: f64,
    pub delta_hedged_net_option_pnl: f64,
    pub boyle_emanuel_discrete_hedge_tracking_error_std: f64,
}

pub fn evaluate_option_greek_pnl_attribution_and_discrete_hedge_error(
    spec: &OptionGreekPnlAttributionSpec,
) -> Result<OptionGreekPnlAttributionReport, InstrumentError> {
    if !spec.initial_spot_price.is_finite() || spec.initial_spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "initial spot price must be finite and positive".into(),
        ));
    }
    if !spec.terminal_spot_price.is_finite() || spec.terminal_spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "terminal spot price must be finite and positive".into(),
        ));
    }
    if !spec.initial_implied_volatility.is_finite()
        || spec.initial_implied_volatility <= 0.0
        || spec.initial_implied_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "initial implied volatility must be finite, positive, and no greater than 3".into(),
        ));
    }
    if !spec.terminal_implied_volatility.is_finite()
        || spec.terminal_implied_volatility <= 0.0
        || spec.terminal_implied_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "terminal implied volatility must be finite, positive, and no greater than 3".into(),
        ));
    }
    if !spec.initial_short_rate.is_finite() || !(-0.05..=0.25).contains(&spec.initial_short_rate) {
        return Err(InstrumentError::InvalidRequest(
            "initial short rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.terminal_short_rate.is_finite() || !(-0.05..=0.25).contains(&spec.terminal_short_rate)
    {
        return Err(InstrumentError::InvalidRequest(
            "terminal short rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.elapsed_time_years.is_finite()
        || spec.elapsed_time_years <= 0.0
        || spec.elapsed_time_years > 1.0
    {
        return Err(InstrumentError::InvalidRequest(
            "elapsed time must be finite, positive, and no greater than one year".into(),
        ));
    }
    if !crate::all_finite(&[
        spec.actual_option_value_change,
        spec.delta,
        spec.gamma,
        spec.vega_per_unit_vol,
        spec.theta_per_year,
        spec.rho_per_unit_rate,
        spec.vanna_d_delta_d_vol,
        spec.volga_d_vega_d_vol,
    ]) {
        return Err(InstrumentError::InvalidRequest(
            "option value change and Greek inputs must be finite".into(),
        ));
    }
    if !(1..=10_000).contains(&spec.rehedge_intervals_per_elapsed_period) {
        return Err(InstrumentError::InvalidRequest(
            "rehedge intervals must be in [1, 10000]".into(),
        ));
    }

    let delta_s = spec.terminal_spot_price - spec.initial_spot_price;
    let delta_vol = spec.terminal_implied_volatility - spec.initial_implied_volatility;
    let delta_r = spec.terminal_short_rate - spec.initial_short_rate;
    let delta_t = spec.elapsed_time_years;
    let delta_pnl = spec.delta * delta_s;
    let gamma_pnl = 0.5 * spec.gamma * delta_s * delta_s;
    let theta_pnl = spec.theta_per_year * delta_t;
    let vega_pnl = spec.vega_per_unit_vol * delta_vol;
    let rho_pnl = spec.rho_per_unit_rate * delta_r;
    let vanna_cross_pnl = spec.vanna_d_delta_d_vol * delta_s * delta_vol;
    let volga_convexity_pnl = 0.5 * spec.volga_d_vega_d_vol * delta_vol * delta_vol;
    let realized_vs_implied_gamma_theta_carry_pnl = gamma_pnl + theta_pnl;
    let total_explained_taylor_pnl = delta_pnl
        + gamma_pnl
        + theta_pnl
        + vega_pnl
        + rho_pnl
        + vanna_cross_pnl
        + volga_convexity_pnl;
    let unexplained_higher_order_residual_pnl =
        spec.actual_option_value_change - total_explained_taylor_pnl;
    let delta_hedged_net_option_pnl = spec.actual_option_value_change - delta_pnl;
    let boyle_emanuel_discrete_hedge_tracking_error_std =
        (0.5 / (spec.rehedge_intervals_per_elapsed_period as f64)).sqrt()
            * spec.gamma.abs()
            * spec.initial_spot_price
            * spec.initial_spot_price
            * spec.initial_implied_volatility
            * spec.initial_implied_volatility
            * delta_t;

    crate::checked_instrument_report!(
        OptionGreekPnlAttributionReport {
            delta_pnl,
            gamma_pnl,
            theta_pnl,
            vega_pnl,
            rho_pnl,
            vanna_cross_pnl,
            volga_convexity_pnl,
            realized_vs_implied_gamma_theta_carry_pnl,
            total_explained_taylor_pnl,
            unexplained_higher_order_residual_pnl,
            delta_hedged_net_option_pnl,
            boyle_emanuel_discrete_hedge_tracking_error_std,
        },
        err: InstrumentError::InvalidRequest(
            "option Greek attribution result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticPayoffReplicationSpec {
    pub spot: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub power_exponent_p: f64,
    pub strike_grid_points_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticPayoffReplicationReport {
    pub forward_split_strike_kappa: f64,
    pub exact_power_claim_pv: f64,
    pub static_bond_and_forward_leg_pv: f64,
    pub otm_put_strip_pv: f64,
    pub otm_call_strip_pv: f64,
    pub carr_madan_replicated_power_claim_pv: f64,
    pub replication_relative_error: f64,
    pub breeden_litzenberger_integrated_density_mass: f64,
}

pub fn evaluate_carr_madan_static_option_replication_and_power_option(
    spec: &StaticPayoffReplicationSpec,
) -> Result<StaticPayoffReplicationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=10.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.30).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.30).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.01..=1.50).contains(&spec.volatility)
        || spec.volatility <= 0.01
        || !spec.power_exponent_p.is_finite()
        || !(0.5..=4.0).contains(&spec.power_exponent_p)
        || spec.power_exponent_p <= 0.5
        || !(32..=1024).contains(&spec.strike_grid_points_count)
    {
        return Err(InstrumentError::InvalidRequest(
            "static payoff replication fields are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let p = spec.power_exponent_p;
    let m = spec.strike_grid_points_count;
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = sigma * sqrt_t;
    let kappa = s * ((r - q) * t).exp();
    let discount_factor = (-r * t).exp();
    let exact_power_claim_pv = discount_factor * (0.5 * p * (p - 1.0) * sigma * sigma * t).exp();
    let static_bond_and_forward_leg_pv = discount_factor;
    let log_moneyness_half_width = 6.0 * sigma_sqrt_t;
    let strikes = (0..m)
        .map(|j| {
            let y = -log_moneyness_half_width
                + 2.0 * log_moneyness_half_width * (j as f64) / ((m - 1) as f64);
            kappa * y.exp()
        })
        .collect::<Vec<_>>();

    let mut otm_put_strip_pv = 0.0;
    let mut otm_call_strip_pv = 0.0;
    let mut breeden_litzenberger_integrated_density_mass = 0.0;
    for (j, &strike) in strikes.iter().enumerate() {
        let delta_k = if j == 0 {
            0.5 * (strikes[1] - strikes[0])
        } else if j + 1 == m {
            0.5 * (strikes[m - 1] - strikes[m - 2])
        } else {
            0.5 * (strikes[j + 1] - strikes[j - 1])
        };
        let y = (strike / kappa).ln();
        let d1 = (-y + 0.5 * sigma * sigma * t) / sigma_sqrt_t;
        let d2 = d1 - sigma_sqrt_t;
        let f_second_derivative = p * (p - 1.0) / (kappa * kappa) * (strike / kappa).powf(p - 2.0);
        if strike < kappa {
            let put_price = strike * discount_factor * ql_math::distributions::norm_cdf(-d2)
                - s * (-q * t).exp() * ql_math::distributions::norm_cdf(-d1);
            otm_put_strip_pv += delta_k * f_second_derivative * put_price;
        } else {
            let call_price = s * (-q * t).exp() * ql_math::distributions::norm_cdf(d1)
                - strike * discount_factor * ql_math::distributions::norm_cdf(d2);
            otm_call_strip_pv += delta_k * f_second_derivative * call_price;
        }
        let density = ql_math::distributions::norm_pdf(d2) / (strike * sigma_sqrt_t);
        breeden_litzenberger_integrated_density_mass += delta_k * density;
    }

    let carr_madan_replicated_power_claim_pv =
        static_bond_and_forward_leg_pv + otm_put_strip_pv + otm_call_strip_pv;
    let replication_relative_error =
        ((carr_madan_replicated_power_claim_pv - exact_power_claim_pv) / exact_power_claim_pv)
            .abs();
    crate::checked_instrument_report!(
        StaticPayoffReplicationReport {
            forward_split_strike_kappa: kappa,
            exact_power_claim_pv,
            static_bond_and_forward_leg_pv,
            otm_put_strip_pv,
            otm_call_strip_pv,
            carr_madan_replicated_power_claim_pv,
            replication_relative_error,
            breeden_litzenberger_integrated_density_mass,
        },
        err: InstrumentError::InvalidRequest(
            "static payoff replication result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DupireLocalVolatilityPointSpec {
    pub spot: f64,
    pub strike: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub svi_a: f64,
    pub svi_b: f64,
    pub svi_rho: f64,
    pub svi_m: f64,
    pub svi_sigma: f64,
    pub total_variance_time_derivative_dw_dt: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DupireLocalVolatilityPointReport {
    pub forward_price: f64,
    pub log_moneyness_k: f64,
    pub total_implied_variance_w: f64,
    pub implied_black_volatility: f64,
    pub dw_dk_first_derivative: f64,
    pub d2w_dk2_second_derivative: f64,
    pub gatheral_durrleman_butterfly_factor_g: f64,
    pub dupire_local_variance: f64,
    pub dupire_local_volatility: f64,
    pub strike_space_dupire_local_volatility: f64,
    pub log_moneyness_vs_strike_dupire_residual: f64,
    pub is_butterfly_and_calendar_arbitrage_free: bool,
}

pub fn evaluate_dupire_local_volatility_from_svi_and_no_arbitrage(
    spec: &DupireLocalVolatilityPointSpec,
) -> Result<DupireLocalVolatilityPointReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.strike.is_finite()
        || spec.strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=20.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.30).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.30).contains(&spec.dividend_yield)
        || !spec.svi_a.is_finite()
        || !(-1.0..=2.0).contains(&spec.svi_a)
        || spec.svi_a <= -1.0
        || !spec.svi_b.is_finite()
        || !(0.0..=2.0).contains(&spec.svi_b)
        || spec.svi_b <= 0.0
        || !spec.svi_rho.is_finite()
        || !(-0.999..0.999).contains(&spec.svi_rho)
        || !spec.svi_m.is_finite()
        || !(-2.0..=2.0).contains(&spec.svi_m)
        || !spec.svi_sigma.is_finite()
        || !(0.001..=2.0).contains(&spec.svi_sigma)
        || spec.svi_sigma <= 0.001
        || !spec.total_variance_time_derivative_dw_dt.is_finite()
        || !(0.0..=2.0).contains(&spec.total_variance_time_derivative_dw_dt)
        || spec.total_variance_time_derivative_dw_dt <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI fields are outside their finite domains".into(),
        ));
    }

    let forward_price =
        spec.spot * ((spec.risk_free_rate - spec.dividend_yield) * spec.expiry_time_years).exp();
    if !forward_price.is_finite() || forward_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI forward price is non-finite".into(),
        ));
    }
    let log_moneyness_k = (spec.strike / forward_price).ln();
    let shifted = log_moneyness_k - spec.svi_m;
    let rad = (shifted * shifted + spec.svi_sigma * spec.svi_sigma).sqrt();
    if !log_moneyness_k.is_finite() || !shifted.is_finite() || !rad.is_finite() || rad <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI moneyness transform is non-finite".into(),
        ));
    }
    let total_implied_variance_w = spec.svi_a + spec.svi_b * (spec.svi_rho * shifted + rad);
    if !total_implied_variance_w.is_finite() || total_implied_variance_w <= 1e-10 {
        return Err(InstrumentError::InvalidRequest(
            "SVI total implied variance must exceed 1e-10".into(),
        ));
    }
    let sqrt_w = total_implied_variance_w.sqrt();
    let implied_black_volatility = (total_implied_variance_w / spec.expiry_time_years).sqrt();
    let dw_dk_first_derivative = spec.svi_b * (spec.svi_rho + shifted / rad);
    let d2w_dk2_second_derivative =
        spec.svi_b * spec.svi_sigma * spec.svi_sigma / (rad * rad * rad);
    let term1 = 1.0 - (log_moneyness_k * dw_dk_first_derivative) / (2.0 * total_implied_variance_w);
    let term2 = 0.25
        * dw_dk_first_derivative
        * dw_dk_first_derivative
        * (1.0 / total_implied_variance_w + 0.25);
    let gatheral_durrleman_butterfly_factor_g =
        term1 * term1 - term2 + 0.5 * d2w_dk2_second_derivative;
    if !implied_black_volatility.is_finite()
        || !dw_dk_first_derivative.is_finite()
        || !d2w_dk2_second_derivative.is_finite()
        || !gatheral_durrleman_butterfly_factor_g.is_finite()
        || gatheral_durrleman_butterfly_factor_g <= 1e-10
    {
        return Err(InstrumentError::InvalidRequest(
            "SVI variance surface fails positivity or Durrleman conditions".into(),
        ));
    }
    let dupire_local_variance =
        spec.total_variance_time_derivative_dw_dt / gatheral_durrleman_butterfly_factor_g;
    let dupire_local_volatility = dupire_local_variance.sqrt();

    let d1 = -log_moneyness_k / sqrt_w + 0.5 * sqrt_w;
    let d2 = d1 - sqrt_w;
    if !d1.is_finite() || !d2.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "Dupire Black-Scholes d1/d2 are non-finite".into(),
        ));
    }
    let phi_d1 = ql_math::distributions::norm_pdf(d1);
    let discount_factor = (-spec.risk_free_rate * spec.expiry_time_years).exp();
    let num = discount_factor * forward_price * phi_d1 * spec.total_variance_time_derivative_dw_dt
        / (2.0 * sqrt_w);
    let strike_second_derivative = discount_factor * forward_price * phi_d1
        / (spec.strike * spec.strike * sqrt_w)
        * gatheral_durrleman_butterfly_factor_g;
    let den = 0.5 * spec.strike * spec.strike * strike_second_derivative;
    if !dupire_local_variance.is_finite()
        || dupire_local_variance <= 0.0
        || !dupire_local_volatility.is_finite()
        || !num.is_finite()
        || !den.is_finite()
        || num <= 0.0
        || den <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Dupire strike-space numerator or denominator is non-finite".into(),
        ));
    }
    let strike_space_dupire_local_volatility = (num / den).sqrt();
    let log_moneyness_vs_strike_dupire_residual =
        (dupire_local_volatility - strike_space_dupire_local_volatility).abs();
    let is_butterfly_and_calendar_arbitrage_free = gatheral_durrleman_butterfly_factor_g > 0.0
        && spec.total_variance_time_derivative_dw_dt > 0.0
        && spec.svi_b * (1.0 + spec.svi_rho.abs()) <= 4.0;
    crate::checked_instrument_report!(
        DupireLocalVolatilityPointReport {
            forward_price,
            log_moneyness_k,
            total_implied_variance_w,
            implied_black_volatility,
            dw_dk_first_derivative,
            d2w_dk2_second_derivative,
            gatheral_durrleman_butterfly_factor_g,
            dupire_local_variance,
            dupire_local_volatility,
            strike_space_dupire_local_volatility,
            log_moneyness_vs_strike_dupire_residual,
            is_butterfly_and_calendar_arbitrage_free => raw,
        },
        err: InstrumentError::InvalidRequest(
            "Dupire/SVI result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CorradoSuGramCharlierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub base_volatility: f64,
    pub return_skewness_gamma1: f64,
    pub return_excess_kurtosis_gamma2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CorradoSuGramCharlierOptionReport {
    pub bsm_call_price: f64,
    pub bsm_put_price: f64,
    pub bsm_vega: f64,
    pub skewness_basis_q3: f64,
    pub kurtosis_basis_q4: f64,
    pub gram_charlier_call_price: f64,
    pub gram_charlier_put_price: f64,
    pub skewness_and_kurtosis_price_adjustment: f64,
    pub approximate_implied_volatility: f64,
    pub put_call_parity_residual: f64,
}

pub fn evaluate_corrado_su_gram_charlier_skew_kurtosis_option(
    spec: &CorradoSuGramCharlierOptionSpec,
) -> Result<CorradoSuGramCharlierOptionReport, InstrumentError> {
    let valid = spec.spot_price.is_finite()
        && spec.spot_price > 0.0
        && spec.strike_price.is_finite()
        && spec.strike_price > 0.0
        && spec.expiry_years.is_finite()
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && spec.risk_free_rate.is_finite()
        && (-0.05..=0.30).contains(&spec.risk_free_rate)
        && spec.dividend_yield.is_finite()
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && spec.base_volatility.is_finite()
        && (0.02..=2.0).contains(&spec.base_volatility)
        && spec.return_skewness_gamma1.is_finite()
        && (-2.5..=2.5).contains(&spec.return_skewness_gamma1)
        && spec.return_excess_kurtosis_gamma2.is_finite()
        && (-1.0..=6.0).contains(&spec.return_excess_kurtosis_gamma2);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Corrado-Su Gram-Charlier fields are outside their finite domains".into(),
        ));
    }

    let sqrt_t = spec.expiry_years.sqrt();
    let v = spec.base_volatility * sqrt_t;
    let df_q = (-spec.dividend_yield * spec.expiry_years).exp();
    let df_r = (-spec.risk_free_rate * spec.expiry_years).exp();
    let d1 = ((spec.spot_price / spec.strike_price).ln()
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.base_volatility.powi(2))
            * spec.expiry_years)
        / v;
    let d2 = d1 - v;
    let phi_d1 = (-0.5 * d1.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let n_d1 = ql_math::norm_cdf(d1);
    let n_d2 = ql_math::norm_cdf(d2);
    let bsm_call_price = (spec.spot_price * df_q * n_d1 - spec.strike_price * df_r * n_d2).max(0.0);
    let forward_intrinsic = spec.spot_price * df_q - spec.strike_price * df_r;
    let bsm_put_price = (bsm_call_price - forward_intrinsic).max(0.0);
    let bsm_vega = spec.spot_price * df_q * sqrt_t * phi_d1;
    let skewness_basis_q3 =
        (spec.spot_price * df_q * v / 6.0) * ((2.0 * v - d1) * phi_d1 + v.powi(2) * n_d1);
    let kurtosis_basis_q4 = (spec.spot_price * df_q * v / 24.0)
        * ((d1.powi(2) - 1.0 - 3.0 * v * (d1 - v)) * phi_d1 + v.powi(3) * n_d1);
    let raw_adjustment = spec.return_skewness_gamma1 * skewness_basis_q3
        + spec.return_excess_kurtosis_gamma2 * kurtosis_basis_q4;
    let intrinsic_call = forward_intrinsic.max(0.0);
    let gram_charlier_call_price = (bsm_call_price + raw_adjustment).max(intrinsic_call);
    let gram_charlier_put_price = (gram_charlier_call_price - forward_intrinsic).max(0.0);
    let skewness_and_kurtosis_price_adjustment = gram_charlier_call_price - bsm_call_price;
    let approximate_implied_volatility = (spec.base_volatility
        + skewness_and_kurtosis_price_adjustment / bsm_vega.max(1e-8))
    .max(1e-4);
    let put_call_parity_residual =
        ((gram_charlier_call_price - gram_charlier_put_price) - forward_intrinsic).abs();
    crate::checked_instrument_report!(
        CorradoSuGramCharlierOptionReport {
            bsm_call_price,
            bsm_put_price,
            bsm_vega,
            skewness_basis_q3,
            kurtosis_basis_q4,
            gram_charlier_call_price,
            gram_charlier_put_price,
            skewness_and_kurtosis_price_adjustment,
            approximate_implied_volatility,
            put_call_parity_residual,
        },
        err: InstrumentError::InvalidRequest(
            "Corrado-Su Gram-Charlier result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SabrSmileAndBartlettDeltaSpec {
    pub forward_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub alpha: f64,
    pub beta: f64,
    pub rho: f64,
    pub nu: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SabrSmileAndBartlettDeltaReport {
    pub sabr_implied_volatility: f64,
    pub sabr_atm_implied_volatility: f64,
    pub analytical_atm_log_moneyness_skew: f64,
    pub black_option_price: f64,
    pub black_forward_delta: f64,
    pub black_vega: f64,
    pub d_sigma_d_forward: f64,
    pub d_sigma_d_alpha: f64,
    pub bartlett_backbone_and_vanna_delta_adjustment: f64,
    pub bartlett_minimum_variance_forward_delta: f64,
}

pub fn evaluate_hagan_sabr_implied_volatility_and_bartlett_minimum_variance_delta(
    spec: &SabrSmileAndBartlettDeltaSpec,
) -> Result<SabrSmileAndBartlettDeltaReport, InstrumentError> {
    let finite_domain = spec.forward_price.is_finite()
        && spec.strike_price.is_finite()
        && spec.expiry_years.is_finite()
        && spec.risk_free_rate.is_finite()
        && spec.alpha.is_finite()
        && spec.beta.is_finite()
        && spec.rho.is_finite()
        && spec.nu.is_finite()
        && spec.forward_price > 0.0
        && spec.strike_price > 0.0
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && (-0.05..=0.30).contains(&spec.risk_free_rate)
        && spec.alpha > 1e-4
        && spec.alpha <= 5.0
        && (0.0..=1.0).contains(&spec.beta)
        && (-0.95..=0.95).contains(&spec.rho)
        && spec.nu > 1e-4
        && spec.nu <= 3.0;
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "SABR smile and Bartlett delta input is invalid".into(),
        ));
    }

    let hagan_vol = |f: f64, k: f64, a: f64| -> f64 {
        let one_minus_b = 1.0 - spec.beta;
        let fk_mid = (f * k).powf(0.5 * one_minus_b);
        let log_fk = (f / k).ln();
        let denom_expansion = fk_mid
            * (1.0
                + (one_minus_b.powi(2) / 24.0) * log_fk.powi(2)
                + (one_minus_b.powi(4) / 1920.0) * log_fk.powi(4));
        let z_over_xz = if log_fk.abs() < 1e-7 {
            1.0
        } else {
            let z = (spec.nu / a) * fk_mid * log_fk;
            let xz = ((((1.0 - 2.0 * spec.rho * z + z.powi(2)).max(1e-12)).sqrt() + z - spec.rho)
                / (1.0 - spec.rho))
                .ln();
            z / xz
        };
        let term1 = (one_minus_b.powi(2) / 24.0) * (a.powi(2) / (f * k).powf(one_minus_b));
        let term2 = 0.25 * (spec.rho * spec.beta * spec.nu * a) / fk_mid;
        let term3 = ((2.0 - 3.0 * spec.rho.powi(2)) / 24.0) * spec.nu.powi(2);
        (a / denom_expansion) * z_over_xz * (1.0 + (term1 + term2 + term3) * spec.expiry_years)
    };

    let sabr_implied_volatility = hagan_vol(spec.forward_price, spec.strike_price, spec.alpha);
    let sabr_atm_implied_volatility = hagan_vol(spec.forward_price, spec.forward_price, spec.alpha);
    let one_minus_b = 1.0 - spec.beta;
    let analytical_atm_log_moneyness_skew = 0.5
        * (spec.rho * spec.nu / spec.forward_price.powf(one_minus_b)
            - one_minus_b * spec.alpha / spec.forward_price.powf(2.0 * one_minus_b));
    let eps_f = 1e-4 * spec.forward_price;
    let eps_a = 1e-4 * spec.alpha;
    let d_sigma_d_forward = (hagan_vol(spec.forward_price + eps_f, spec.strike_price, spec.alpha)
        - hagan_vol(spec.forward_price - eps_f, spec.strike_price, spec.alpha))
        / (2.0 * eps_f);
    let d_sigma_d_alpha = (hagan_vol(spec.forward_price, spec.strike_price, spec.alpha + eps_a)
        - hagan_vol(spec.forward_price, spec.strike_price, spec.alpha - eps_a))
        / (2.0 * eps_a);
    let df = (-spec.risk_free_rate * spec.expiry_years).exp();
    let sqrt_t = spec.expiry_years.sqrt();
    let v = sabr_implied_volatility * sqrt_t;
    let d1 = ((spec.forward_price / spec.strike_price).ln() + 0.5 * v.powi(2)) / v;
    let d2 = d1 - v;
    let phi_d1 = (-0.5 * d1.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let black_option_price = if spec.is_call {
        df * (spec.forward_price * ql_math::norm_cdf(d1)
            - spec.strike_price * ql_math::norm_cdf(d2))
        .max(0.0)
    } else {
        df * (spec.strike_price * ql_math::norm_cdf(-d2)
            - spec.forward_price * ql_math::norm_cdf(-d1))
        .max(0.0)
    };
    let black_forward_delta = if spec.is_call {
        df * ql_math::norm_cdf(d1)
    } else {
        -df * ql_math::norm_cdf(-d1)
    };
    let black_vega = df * spec.forward_price * sqrt_t * phi_d1;
    let bartlett_backbone_and_vanna_delta_adjustment = black_vega
        * (d_sigma_d_forward
            + (spec.rho * spec.nu / (spec.alpha * spec.forward_price.powf(one_minus_b)))
                * d_sigma_d_alpha);
    let bartlett_minimum_variance_forward_delta =
        black_forward_delta + bartlett_backbone_and_vanna_delta_adjustment;
    crate::checked_instrument_report!(
        SabrSmileAndBartlettDeltaReport {
            sabr_implied_volatility,
            sabr_atm_implied_volatility,
            analytical_atm_log_moneyness_skew,
            black_option_price,
            black_forward_delta,
            black_vega,
            d_sigma_d_forward,
            d_sigma_d_alpha,
            bartlett_backbone_and_vanna_delta_adjustment,
            bartlett_minimum_variance_forward_delta,
        },
        err: InstrumentError::InvalidRequest(
            "SABR smile and Bartlett delta result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSsviSurfaceSpec {
    pub log_moneyness_k: f64,
    pub near_expiry_years: f64,
    pub far_expiry_years: f64,
    pub near_atm_total_variance_theta: f64,
    pub far_atm_total_variance_theta: f64,
    pub correlation_rho: f64,
    pub curvature_eta: f64,
    pub power_law_gamma: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSsviSurfaceReport {
    pub near_phi_curvature: f64,
    pub far_phi_curvature: f64,
    pub near_total_implied_variance: f64,
    pub far_total_implied_variance: f64,
    pub near_implied_volatility: f64,
    pub far_implied_volatility: f64,
    pub near_atm_implied_vol_skew: f64,
    pub near_butterfly_condition_lhs_1: f64,
    pub near_butterfly_condition_lhs_2: f64,
    pub is_butterfly_and_calendar_arbitrage_free: bool,
}

pub fn evaluate_gatheral_jacquier_ssvi_surface_and_arbitrage_bounds(
    spec: &GatheralJacquierSsviSurfaceSpec,
) -> Result<GatheralJacquierSsviSurfaceReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.log_moneyness_k,
        spec.near_expiry_years,
        spec.far_expiry_years,
        spec.near_atm_total_variance_theta,
        spec.far_atm_total_variance_theta,
        spec.correlation_rho,
        spec.curvature_eta,
        spec.power_law_gamma,
    ]) && (-1.5..=1.5).contains(&spec.log_moneyness_k)
        && (0.02..=10.0).contains(&spec.near_expiry_years)
        && spec.near_expiry_years < spec.far_expiry_years
        && spec.far_expiry_years <= 10.0
        && (0.0005..=2.5).contains(&spec.near_atm_total_variance_theta)
        && spec.near_atm_total_variance_theta <= spec.far_atm_total_variance_theta
        && spec.far_atm_total_variance_theta <= 2.5
        && (-0.99..=0.99).contains(&spec.correlation_rho)
        && spec.correlation_rho > -0.99
        && spec.correlation_rho < 0.99
        && (0.05..=5.0).contains(&spec.curvature_eta)
        && spec.power_law_gamma > 0.0
        && spec.power_law_gamma <= 0.50;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Gatheral-Jacquier SSVI surface input is invalid".into(),
        ));
    }

    let phi_fn = |theta: f64| -> f64 {
        spec.curvature_eta
            / (theta.powf(spec.power_law_gamma) * (1.0 + theta).powf(1.0 - spec.power_law_gamma))
    };
    let w_fn = |k: f64, theta: f64, phi: f64| -> f64 {
        0.5 * theta
            * (1.0
                + spec.correlation_rho * phi * k
                + ((phi * k + spec.correlation_rho).powi(2) + (1.0 - spec.correlation_rho.powi(2)))
                    .sqrt())
    };
    let near_phi_curvature = phi_fn(spec.near_atm_total_variance_theta);
    let far_phi_curvature = phi_fn(spec.far_atm_total_variance_theta);
    let near_total_implied_variance = w_fn(
        spec.log_moneyness_k,
        spec.near_atm_total_variance_theta,
        near_phi_curvature,
    );
    let far_total_implied_variance = w_fn(
        spec.log_moneyness_k,
        spec.far_atm_total_variance_theta,
        far_phi_curvature,
    );
    let near_implied_volatility = (near_total_implied_variance / spec.near_expiry_years).sqrt();
    let far_implied_volatility = (far_total_implied_variance / spec.far_expiry_years).sqrt();
    let near_atm_implied_vol_skew = 0.5
        * spec.correlation_rho
        * near_phi_curvature
        * (spec.near_atm_total_variance_theta / spec.near_expiry_years).sqrt();
    let near_butterfly_condition_lhs_1 = spec.near_atm_total_variance_theta
        * near_phi_curvature
        * (1.0 + spec.correlation_rho.abs());
    let near_butterfly_condition_lhs_2 = spec.near_atm_total_variance_theta
        * near_phi_curvature.powi(2)
        * (1.0 + spec.correlation_rho.abs());
    let far_butterfly_condition_lhs_1 =
        spec.far_atm_total_variance_theta * far_phi_curvature * (1.0 + spec.correlation_rho.abs());
    let far_butterfly_condition_lhs_2 = spec.far_atm_total_variance_theta
        * far_phi_curvature.powi(2)
        * (1.0 + spec.correlation_rho.abs());
    let is_butterfly_and_calendar_arbitrage_free = near_butterfly_condition_lhs_1 < 4.0
        && near_butterfly_condition_lhs_2 <= 4.0
        && far_butterfly_condition_lhs_1 < 4.0
        && far_butterfly_condition_lhs_2 <= 4.0
        && far_total_implied_variance >= near_total_implied_variance;
    crate::checked_instrument_report!(
        GatheralJacquierSsviSurfaceReport {
            near_phi_curvature,
            far_phi_curvature,
            near_total_implied_variance,
            far_total_implied_variance,
            near_implied_volatility,
            far_implied_volatility,
            near_atm_implied_vol_skew,
            near_butterfly_condition_lhs_1,
            near_butterfly_condition_lhs_2,
            is_butterfly_and_calendar_arbitrage_free => raw,
        },
        err: InstrumentError::InvalidRequest(
            "Gatheral-Jacquier SSVI surface result is non-finite".into(),
        ),
    )
}

/// Raw SVI slice inputs and the log-moneyness point at which diagnostics are
/// evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSviSliceSpec {
    pub raw_a: f64,
    pub raw_b: f64,
    pub raw_rho: f64,
    pub raw_m: f64,
    pub raw_sigma: f64,
    pub maturity_years_t: f64,
    pub evaluation_log_moneyness_k: f64,
}

/// Raw-SVI derivatives, butterfly density, Lee wing checks, and SVI-JW
/// coordinates for one maturity slice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSviSliceReport {
    pub total_variance_w_k: f64,
    pub implied_volatility_k: f64,
    pub first_derivative_w_prime_k: f64,
    pub second_derivative_w_double_prime_k: f64,
    pub durrleman_butterfly_function_g_k: f64,
    pub minimum_total_variance_w_min: f64,
    pub roger_lee_right_wing_slope: f64,
    pub roger_lee_left_wing_slope: f64,
    pub is_slice_butterfly_and_lee_valid_at_k: bool,
    pub jw_atm_variance_v_t: f64,
    pub jw_atm_skew_psi_t: f64,
    pub jw_put_wing_slope_p_t: f64,
    pub jw_call_wing_slope_c_t: f64,
    pub jw_minimum_variance_v_tilde_t: f64,
}

/// Evaluate the raw SVI slice, Durrleman density condition, and exact SVI-JW
/// transformation.
pub fn evaluate_gatheral_jacquier_svi_slice_and_jw(
    spec: &GatheralJacquierSviSliceSpec,
) -> Result<GatheralJacquierSviSliceReport, InstrumentError> {
    let finite = crate::all_finite(&[
        spec.raw_a,
        spec.raw_b,
        spec.raw_rho,
        spec.raw_m,
        spec.raw_sigma,
        spec.maturity_years_t,
        spec.evaluation_log_moneyness_k,
    ]);
    let one_minus_rho2 = (1.0 - spec.raw_rho) * (1.0 + spec.raw_rho);
    let minimum_total_variance_w_min =
        spec.raw_a + spec.raw_b * spec.raw_sigma * one_minus_rho2.sqrt();
    if !finite
        || spec.raw_b <= 0.0
        || spec.raw_rho <= -1.0
        || spec.raw_rho >= 1.0
        || spec.raw_sigma <= 0.0
        || spec.maturity_years_t <= 0.0
        || !minimum_total_variance_w_min.is_finite()
        || minimum_total_variance_w_min <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "invalid raw SVI slice input".into(),
        ));
    }

    let d = spec.evaluation_log_moneyness_k - spec.raw_m;
    let r = d.hypot(spec.raw_sigma);
    let rho_d_plus_r = if spec.raw_rho * d < 0.0 {
        if d.abs().max(spec.raw_sigma) <= 1e154 {
            (one_minus_rho2 * d * d + spec.raw_sigma * spec.raw_sigma) / (r - spec.raw_rho * d)
        } else {
            let scale = d.abs().max(spec.raw_sigma);
            let d_scaled = d / scale;
            let sigma_scaled = spec.raw_sigma / scale;
            scale * (one_minus_rho2 * d_scaled * d_scaled + sigma_scaled * sigma_scaled)
                / (d_scaled.hypot(sigma_scaled) - spec.raw_rho * d_scaled)
        }
    } else {
        spec.raw_rho * d + r
    };
    let total_variance_w_k = spec.raw_a + spec.raw_b * rho_d_plus_r;
    let first_derivative_w_prime_k = spec.raw_b * (spec.raw_rho + d / r);
    let second_derivative_w_double_prime_k = if r <= 1e102 {
        spec.raw_b * spec.raw_sigma * spec.raw_sigma / r.powi(3)
    } else {
        let sigma_over_r = spec.raw_sigma / r;
        spec.raw_b * sigma_over_r * sigma_over_r / r
    };

    let r_0 = spec.raw_m.hypot(spec.raw_sigma);
    let neg_rho_m_plus_r0 = if -spec.raw_rho * spec.raw_m < 0.0 {
        if spec.raw_m.abs().max(spec.raw_sigma) <= 1e154 {
            (one_minus_rho2 * spec.raw_m * spec.raw_m + spec.raw_sigma * spec.raw_sigma)
                / (r_0 + spec.raw_rho * spec.raw_m)
        } else {
            let scale = spec.raw_m.abs().max(spec.raw_sigma);
            let m_scaled = spec.raw_m / scale;
            let sigma_scaled = spec.raw_sigma / scale;
            scale * (one_minus_rho2 * m_scaled * m_scaled + sigma_scaled * sigma_scaled)
                / (m_scaled.hypot(sigma_scaled) + spec.raw_rho * m_scaled)
        }
    } else {
        -spec.raw_rho * spec.raw_m + r_0
    };
    let w_0 = spec.raw_a + spec.raw_b * neg_rho_m_plus_r0;
    if !w_0.is_finite() || w_0 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "raw SVI ATM total variance must be positive".into(),
        ));
    }

    let implied_volatility_k = (total_variance_w_k / spec.maturity_years_t).sqrt();
    let durrleman_butterfly_function_g_k = (1.0
        - spec.evaluation_log_moneyness_k * first_derivative_w_prime_k
            / (2.0 * total_variance_w_k))
        .powi(2)
        - first_derivative_w_prime_k.powi(2) / 4.0 * (1.0 / total_variance_w_k + 0.25)
        + 0.5 * second_derivative_w_double_prime_k;
    let roger_lee_right_wing_slope = spec.raw_b * (1.0 + spec.raw_rho);
    let roger_lee_left_wing_slope = spec.raw_b * (1.0 - spec.raw_rho);
    let is_slice_butterfly_and_lee_valid_at_k = durrleman_butterfly_function_g_k >= -1e-12
        && roger_lee_right_wing_slope <= 2.0 + 1e-12
        && roger_lee_left_wing_slope <= 2.0 + 1e-12;
    let sqrt_w_0 = w_0.sqrt();
    let jw_atm_variance_v_t = w_0 / spec.maturity_years_t;
    let jw_atm_skew_psi_t = (spec.raw_b / (2.0 * sqrt_w_0)) * (-spec.raw_m / r_0 + spec.raw_rho);
    let jw_put_wing_slope_p_t = (spec.raw_b / sqrt_w_0) * (1.0 - spec.raw_rho);
    let jw_call_wing_slope_c_t = (spec.raw_b / sqrt_w_0) * (1.0 + spec.raw_rho);
    let jw_minimum_variance_v_tilde_t = minimum_total_variance_w_min / spec.maturity_years_t;
    crate::checked_instrument_report!(
        GatheralJacquierSviSliceReport {
            total_variance_w_k,
            implied_volatility_k,
            first_derivative_w_prime_k,
            second_derivative_w_double_prime_k,
            durrleman_butterfly_function_g_k,
            minimum_total_variance_w_min,
            roger_lee_right_wing_slope,
            roger_lee_left_wing_slope,
            is_slice_butterfly_and_lee_valid_at_k => raw,
            jw_atm_variance_v_t,
            jw_atm_skew_psi_t,
            jw_put_wing_slope_p_t,
            jw_call_wing_slope_c_t,
            jw_minimum_variance_v_tilde_t,
        },
        err: InstrumentError::Valuation(
            "raw SVI slice result is non-finite".into(),
        ),
    )
}

/// Inputs for a Demeterfi--Derman--Kamal--Zou model-free variance strip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DemeterfiDermanVarianceSwapSpec {
    pub forward_price_f0: f64,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub atm_implied_vol_sigma0: f64,
    pub linear_skew_slope_per_moneyness: f64,
    pub smile_curvature_convexity: f64,
    pub realized_variance_to_date: f64,
    pub elapsed_time_fraction: f64,
    pub contract_strike_vol: f64,
    pub vega_notional: f64,
}

/// Fair variance, seasoned mark-to-market, and volatility-swap convexity
/// outputs from the model-free variance replication decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DemeterfiDermanVarianceSwapReport {
    pub base_atm_variance: f64,
    pub skew_variance_contribution: f64,
    pub curvature_variance_contribution: f64,
    pub remaining_fair_variance_strike: f64,
    pub remaining_fair_volatility_strike: f64,
    pub blended_full_period_expected_variance: f64,
    pub variance_notional: f64,
    pub variance_swap_mark_to_market_pv: f64,
    pub volatility_swap_convexity_adjustment_vol_pts: f64,
}

/// Evaluate a static log-contract variance strip and seasoned variance-swap PV.
pub fn evaluate_demeterfi_derman_variance_swap_replication(
    spec: &DemeterfiDermanVarianceSwapSpec,
) -> Result<DemeterfiDermanVarianceSwapReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.forward_price_f0,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.atm_implied_vol_sigma0,
        spec.linear_skew_slope_per_moneyness,
        spec.smile_curvature_convexity,
        spec.realized_variance_to_date,
        spec.elapsed_time_fraction,
        spec.contract_strike_vol,
        spec.vega_notional,
    ]) && spec.forward_price_f0 > 0.0
        && spec.maturity_years_t > 0.02
        && spec.maturity_years_t <= 10.0
        && (0.0..=0.30).contains(&spec.risk_free_rate_r)
        && spec.atm_implied_vol_sigma0 > 0.02
        && spec.atm_implied_vol_sigma0 <= 2.0
        && (-1.50..=1.50).contains(&spec.linear_skew_slope_per_moneyness)
        && (0.0..=3.0).contains(&spec.smile_curvature_convexity)
        && (0.0..=4.0).contains(&spec.realized_variance_to_date)
        && (0.0..=1.0).contains(&spec.elapsed_time_fraction)
        && spec.contract_strike_vol > 0.02
        && spec.contract_strike_vol <= 2.0
        && spec.vega_notional > 0.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Demeterfi-Derman variance-swap input is invalid".into(),
        ));
    }

    let sigma0 = spec.atm_implied_vol_sigma0;
    let t = spec.maturity_years_t;
    let remaining_t = ((1.0 - spec.elapsed_time_fraction) * t).max(0.0);
    let s = spec.linear_skew_slope_per_moneyness;
    let c = spec.smile_curvature_convexity;
    let base_atm_variance = sigma0 * sigma0;
    let skew_variance_contribution = 3.0 * sigma0 * sigma0 * remaining_t * (-sigma0 * s + s * s);
    let curvature_variance_contribution = sigma0.powi(3) * remaining_t * c;
    let remaining_fair_variance_strike =
        (base_atm_variance + skew_variance_contribution + curvature_variance_contribution)
            .max(1e-6);
    let remaining_fair_volatility_strike = remaining_fair_variance_strike.sqrt();
    let alpha = spec.elapsed_time_fraction;
    let blended_full_period_expected_variance =
        alpha * spec.realized_variance_to_date + (1.0 - alpha) * remaining_fair_variance_strike;
    let variance_notional = spec.vega_notional / (2.0 * spec.contract_strike_vol);
    let df = (-spec.risk_free_rate_r * (1.0 - alpha) * t).exp();
    let variance_swap_mark_to_market_pv = df
        * variance_notional
        * 100.0
        * (blended_full_period_expected_variance - spec.contract_strike_vol.powi(2));
    let volatility_swap_convexity_adjustment_vol_pts =
        (remaining_fair_volatility_strike - sigma0).max(0.0);
    crate::checked_instrument_report!(
        DemeterfiDermanVarianceSwapReport {
            base_atm_variance,
            skew_variance_contribution,
            curvature_variance_contribution,
            remaining_fair_variance_strike,
            remaining_fair_volatility_strike,
            blended_full_period_expected_variance,
            variance_notional,
            variance_swap_mark_to_market_pv,
            volatility_swap_convexity_adjustment_vol_pts,
        },
        err: InstrumentError::Valuation(
            "Demeterfi-Derman variance-swap result is non-finite".into(),
        ),
    )
}
