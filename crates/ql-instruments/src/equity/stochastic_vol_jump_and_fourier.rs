//! Stochastic-volatility, jump-diffusion, Lévy, and Fourier/COS equity option
//! models (Heston, Bates, Merton, Kou, Fang-Oosterlee COS, Andersen QE, Variance Gamma).

use crate::bond::InstrumentError;
use ql_math::quadrature::{cos_put_vk_phasor_unscaled, cos_put_vk_zero_unscaled, gauss_legendre};
use ql_models::{BatesParams, Complex, HestonParams, HestonQeMoments};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarrMadanHestonFourierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub initial_variance_v0: f64,
    pub mean_reversion_kappa: f64,
    pub long_run_variance_theta: f64,
    pub vol_of_vol_sigma: f64,
    pub spot_vol_correlation_rho: f64,
    pub damping_alpha: f64,
    pub integration_upper_bound_u: f64,
    pub quadrature_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarrMadanHestonFourierOptionReport {
    pub feller_variance_ratio: f64,
    pub expected_integrated_variance_per_year: f64,
    pub constant_vol_bsm_call_benchmark: f64,
    pub carr_madan_heston_call_price: f64,
    pub carr_madan_heston_put_price: f64,
    pub heston_minus_bsm_call_price_spread: f64,
    pub heston_equivalent_bsm_implied_vol: f64,
}

// Piecewise Gauss-Legendre with exactly the requested number of nodes.
fn integrate(upper: f64, nodes: usize, f: impl Fn(f64) -> f64) -> f64 {
    let order = nodes.min(32);
    let panels = nodes / order;
    let h = upper / panels as f64;
    let mut sum = 0.;
    for i in 0..panels {
        let n = if i + 1 == panels {
            order + nodes % order
        } else {
            order
        };
        let rule = gauss_legendre(n);
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            sum += w * f((i as f64 + 0.5 * (1. + x)) * h);
        }
    }
    sum * (0.5 * h)
}

// Time to the first pole of the Riccati solution at the real moment p>1.
// Integrate 1/R(p,w) for w from zero to infinity (Keller-Ressel, §6.1).
fn moment_horizon(h: &HestonParams<f64>, p: f64) -> f64 {
    let chi = h.rho * h.sigma_v * p - h.kappa;
    let disc = chi * chi - h.sigma_v * h.sigma_v * p * (p - 1.);
    if disc < 0. {
        let d = (-disc).sqrt();
        2. * d.atan2(chi) / d
    } else if chi <= 0. {
        f64::INFINITY
    } else if disc == 0. {
        2. / chi
    } else {
        let d = disc.sqrt();
        2. * (d / chi).atanh() / d
    }
}

// The Black control cancels the shared residues, so the same integral
// works on the positive Carr–Madan or the Lewis half-moment contour.
fn fourier_call(
    model: &BatesParams<f64>,
    asset: f64,
    cash: f64,
    t: f64,
    alpha: f64,
    upper: f64,
    n: usize,
) -> Result<(f64, f64), InstrumentError> {
    let h = &model.heston;
    if alpha > 0. && t >= moment_horizon(h, alpha + 1.) {
        return Err(InstrumentError::Valuation(
            "Carr-Madan damping moment does not exist".into(),
        ));
    }
    let mean = ql_math::ou_moments::mean_reverting_average(h.v0, h.theta, h.kappa * t);
    let base = ql_vol::black76_undiscounted(asset, cash, mean.sqrt(), t, true);
    let x = ql_math::scaled_math::log_ratio(asset, cash);
    let integrand = |alpha: f64, u: f64| {
        let z = Complex::new(u, -alpha - 1.);
        let phi = if model.lambda == 0. {
            h.char_func_unit_spot(z, 0., 0., t)
        } else {
            model.char_func_unit_spot(z, 0., 0., t)
        };
        let denom = Complex::new(alpha * (alpha + 1.) - u * u, (2. * alpha + 1.) * u);
        let black = (denom * (0.5 * mean * t)).exp();
        Complex::new(alpha * x, u * x).exp() * (phi - black) / denom
    };
    // Shift to Re(p)=1/2 to avoid enormous opposing moments. By the
    // Cauchy–Riemann equations the correction at the finite cutoff U is
    // integral Im(f(p+iU)) dp. The connector at zero has zero imaginary part.
    let low = |end: f64, count: usize| {
        integrate((end * 0.5).asinh(), count, |s| {
            integrand(-0.5, 2. * s.sinh()).re * (2. * s.cosh())
        })
    };
    let integral = if alpha > 0. {
        // Resolve low frequencies on a sinh grid, then space the panels
        // uniformly to resolve oscillations all the way to U.
        let body = (n - 8) / 5;
        low(16., body)
            + integrate(upper - 16., n - 8 - body, |u| integrand(-0.5, 16. + u).re)
            + integrate(alpha + 0.5, 8, |a| integrand(a - 0.5, upper).im)
    } else {
        low(upper, n)
    };
    let price = base + asset * (integral / PI);
    if !price.is_finite() || price < (asset - cash).max(0.) || price > asset {
        return Err(InstrumentError::Valuation(
            "Fourier price violates the European bounds".into(),
        ));
    }
    Ok((price, base))
}

/// Price the Black-controlled integral for the requested damping and cutoff.
/// An exploded moment, out-of-bounds premium or unidentifiable implied
/// volatility is an error. A finite cutoff still incurs truncation error.
pub fn evaluate_carr_madan_heston_stochastic_vol_fourier_option(
    spec: &CarrMadanHestonFourierOptionSpec,
) -> Result<CarrMadanHestonFourierOptionReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.initial_variance_v0,
        spec.mean_reversion_kappa,
        spec.long_run_variance_theta,
        spec.vol_of_vol_sigma,
        spec.spot_vol_correlation_rho,
        spec.damping_alpha,
        spec.integration_upper_bound_u,
    ]) && spec.spot_price > 0.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 0.0
        && spec.strike_price <= 100_000.0
        && (0.05..=10.0).contains(&spec.expiry_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.0004..=1.0).contains(&spec.initial_variance_v0)
        && (0.05..=10.0).contains(&spec.mean_reversion_kappa)
        && (0.0004..=1.0).contains(&spec.long_run_variance_theta)
        && (0.01..=2.0).contains(&spec.vol_of_vol_sigma)
        && (-0.98..=0.98).contains(&spec.spot_vol_correlation_rho)
        && (0.5..=5.0).contains(&spec.damping_alpha)
        && (20.0..=300.0).contains(&spec.integration_upper_bound_u)
        && (128..=4096).contains(&spec.quadrature_steps);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Carr-Madan Heston Fourier option input is invalid".into(),
        ));
    }

    let heston = HestonParams {
        kappa: spec.mean_reversion_kappa,
        theta: spec.long_run_variance_theta,
        sigma_v: spec.vol_of_vol_sigma,
        rho: spec.spot_vol_correlation_rho,
        v0: spec.initial_variance_v0,
    };
    let t = spec.expiry_years;
    let feller_variance_ratio = heston.feller_ratio();
    let expected_integrated_variance_per_year =
        ql_math::ou_moments::mean_reverting_average(heston.v0, heston.theta, heston.kappa * t);
    let asset = spec.spot_price * (-spec.dividend_yield * t).exp();
    let cash = spec.strike_price * (-spec.risk_free_rate * t).exp();
    let pure = BatesParams {
        heston,
        lambda: 0.,
        mu_j: 0.,
        sigma_j: 0.,
    };
    let (carr_madan_heston_call_price, constant_vol_bsm_call_benchmark) = fourier_call(
        &pure,
        asset,
        cash,
        t,
        spec.damping_alpha,
        spec.integration_upper_bound_u,
        spec.quadrature_steps,
    )?;
    let carr_madan_heston_put_price = carr_madan_heston_call_price - (asset - cash);
    let heston_minus_bsm_call_price_spread =
        carr_madan_heston_call_price - constant_vol_bsm_call_benchmark;
    let heston_equivalent_bsm_implied_vol =
        ql_vol::implied_black_vol(asset, cash, t, carr_madan_heston_call_price, true).map_err(
            |_| InstrumentError::Valuation("Heston premium has no finite Black volatility".into()),
        )?;
    crate::checked_instrument_report!(
        CarrMadanHestonFourierOptionReport {
            feller_variance_ratio,
            expected_integrated_variance_per_year,
            constant_vol_bsm_call_benchmark,
            carr_madan_heston_call_price,
            carr_madan_heston_put_price,
            heston_minus_bsm_call_price_spread,
            heston_equivalent_bsm_implied_vol,
        },
        err: InstrumentError::InvalidRequest(
            "Carr-Madan Heston Fourier option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MertonPoissonJumpDiffusionOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub diffusion_volatility: f64,
    pub jump_intensity_lambda: f64,
    pub log_jump_mean_mu_j: f64,
    pub log_jump_volatility_delta_j: f64,
    pub max_poisson_terms: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MertonPoissonJumpDiffusionOptionReport {
    pub expected_relative_jump_size_k: f64,
    pub risk_neutral_modified_intensity_lambda_prime: f64,
    pub no_jump_bsm_baseline_price: f64,
    pub merton_jump_diffusion_option_price: f64,
    pub jump_tail_value_contribution: f64,
    pub total_return_annualized_variance: f64,
    pub truncation_poisson_probability_mass_captured: f64,
}

/// Includes counts 0 through `max_poisson_terms`. The two Poisson tails must
/// each be worth at most 1e-10 of the larger discounted spot or strike.
pub fn evaluate_merton_poisson_jump_diffusion_option(
    spec: &MertonPoissonJumpDiffusionOptionSpec,
) -> Result<MertonPoissonJumpDiffusionOptionReport, InstrumentError> {
    let finite_domain = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.diffusion_volatility,
        spec.jump_intensity_lambda,
        spec.log_jump_mean_mu_j,
        spec.log_jump_volatility_delta_j,
    ]) && (0.50..=100_000.0).contains(&spec.spot_price)
        && (0.50..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.30).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.diffusion_volatility)
        && (0.01..=10.0).contains(&spec.jump_intensity_lambda)
        && (-0.80..=0.80).contains(&spec.log_jump_mean_mu_j)
        && (0.01..=0.80).contains(&spec.log_jump_volatility_delta_j)
        && (10..=80).contains(&spec.max_poisson_terms);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Merton Poisson jump-diffusion option input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let bsm_price = |r_eff: f64, sigma_eff: f64| {
        ql_vol::black_scholes_price(
            spec.spot_price,
            spec.strike_price,
            sigma_eff,
            t,
            r_eff,
            spec.dividend_yield,
            spec.is_call,
        )
    };
    let jump_log = spec.log_jump_mean_mu_j + 0.5 * spec.log_jump_volatility_delta_j.powi(2);
    let expected_relative_jump_size_k = jump_log.exp_m1();
    let risk_neutral_modified_intensity_lambda_prime = spec.jump_intensity_lambda * jump_log.exp();
    // A truncated call is bounded by the omitted asset leg at the share
    // intensity. The corresponding put uses the cash intensity. Check both
    // so the same input can support put-call parity.
    let omitted = |lambda: f64| {
        ql_math::try_incomplete_gamma_pq_f64((spec.max_poisson_terms + 1) as f64, lambda * t)
            .map(|pair| pair.0)
            .map_err(|_| InstrumentError::Valuation("invalid Merton tail probability".into()))
    };
    let share = spec.spot_price * (-spec.dividend_yield * t).exp();
    let cash = spec.strike_price * (-spec.risk_free_rate * t).exp();
    if (share * omitted(risk_neutral_modified_intensity_lambda_prime)?)
        .max(cash * omitted(spec.jump_intensity_lambda)?)
        > 1e-10 * share.max(cash)
    {
        return Err(InstrumentError::Valuation(
            "Merton Poisson budget leaves a material price tail".into(),
        ));
    }
    let no_jump_bsm_baseline_price = bsm_price(spec.risk_free_rate, spec.diffusion_volatility);
    let mut merton_jump_diffusion_option_price = 0.0;
    let mut truncation_poisson_probability_mass_captured = 0.0;
    let poisson_mean = risk_neutral_modified_intensity_lambda_prime * t;
    let mut weight_n = (-poisson_mean).exp();
    for n in 0..=spec.max_poisson_terms {
        let r_n = spec.risk_free_rate - spec.jump_intensity_lambda * expected_relative_jump_size_k
            + n as f64 * jump_log / t;
        let sigma_n = (spec.diffusion_volatility.powi(2)
            + n as f64 * spec.log_jump_volatility_delta_j.powi(2) / t)
            .sqrt();
        merton_jump_diffusion_option_price += weight_n * bsm_price(r_n, sigma_n);
        truncation_poisson_probability_mass_captured += weight_n;
        weight_n *= poisson_mean / (n + 1) as f64;
    }
    let jump_tail_value_contribution =
        merton_jump_diffusion_option_price - no_jump_bsm_baseline_price;
    let total_return_annualized_variance = spec.diffusion_volatility.powi(2)
        + spec.jump_intensity_lambda
            * (spec.log_jump_mean_mu_j.powi(2) + spec.log_jump_volatility_delta_j.powi(2));
    crate::checked_instrument_report!(
        MertonPoissonJumpDiffusionOptionReport {
            expected_relative_jump_size_k,
            risk_neutral_modified_intensity_lambda_prime,
            no_jump_bsm_baseline_price,
            merton_jump_diffusion_option_price,
            jump_tail_value_contribution,
            total_return_annualized_variance,
            truncation_poisson_probability_mass_captured,
        },
        err: InstrumentError::InvalidRequest(
            "Merton Poisson jump-diffusion option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatesStochasticVolJumpOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub initial_variance_v0: f64,
    pub long_run_variance_theta: f64,
    pub mean_reversion_kappa: f64,
    pub vol_of_vol_xi: f64,
    pub correlation_rho: f64,
    pub jump_intensity_lambda: f64,
    pub log_jump_mean_mu_j: f64,
    pub log_jump_volatility_delta_j: f64,
    pub quadrature_steps: usize,
    pub integration_upper_bound: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatesStochasticVolJumpOptionReport {
    pub expected_relative_jump_size_k: f64,
    pub pure_heston_option_price: f64,
    pub bates_svj_option_price: f64,
    pub jump_component_price_increment: f64,
    pub bates_char_fn_real_at_unit_freq: f64,
    pub bates_char_fn_imag_at_unit_freq: f64,
}

/// Price both models on the Lewis half-moment contour. This contour remains
/// admissible even when the Heston variance process excludes higher moments.
pub fn evaluate_bates_stochastic_vol_jump_diffusion_option(
    spec: &BatesStochasticVolJumpOptionSpec,
) -> Result<BatesStochasticVolJumpOptionReport, InstrumentError> {
    let finite_domain = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.initial_variance_v0,
        spec.long_run_variance_theta,
        spec.mean_reversion_kappa,
        spec.vol_of_vol_xi,
        spec.correlation_rho,
        spec.jump_intensity_lambda,
        spec.log_jump_mean_mu_j,
        spec.log_jump_volatility_delta_j,
        spec.integration_upper_bound,
    ]) && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.0005..=1.0).contains(&spec.initial_variance_v0)
        && (0.0005..=1.0).contains(&spec.long_run_variance_theta)
        && (0.10..=15.0).contains(&spec.mean_reversion_kappa)
        && (0.02..=2.0).contains(&spec.vol_of_vol_xi)
        && (-0.95..=0.95).contains(&spec.correlation_rho)
        && (0.01..=5.0).contains(&spec.jump_intensity_lambda)
        && (-0.60..=0.60).contains(&spec.log_jump_mean_mu_j)
        && (0.01..=0.60).contains(&spec.log_jump_volatility_delta_j)
        && (32..=512).contains(&spec.quadrature_steps)
        && (20.0..=200.0).contains(&spec.integration_upper_bound);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Bates stochastic-vol jump-diffusion option input is invalid".into(),
        ));
    }

    let heston = HestonParams {
        kappa: spec.mean_reversion_kappa,
        theta: spec.long_run_variance_theta,
        sigma_v: spec.vol_of_vol_xi,
        rho: spec.correlation_rho,
        v0: spec.initial_variance_v0,
    };
    let model = BatesParams {
        heston,
        lambda: spec.jump_intensity_lambda,
        mu_j: spec.log_jump_mean_mu_j,
        sigma_j: spec.log_jump_volatility_delta_j,
    };
    let expected_relative_jump_size_k = (model.mu_j + 0.5 * model.sigma_j.powi(2)).exp_m1();
    let t = spec.expiry_years;
    let asset = spec.spot_price * (-spec.dividend_yield * t).exp();
    let cash = spec.strike_price * (-spec.risk_free_rate * t).exp();
    let price = |p: &BatesParams<f64>| -> Result<f64, InstrumentError> {
        let (call, _) = fourier_call(
            p,
            asset,
            cash,
            t,
            -0.5,
            spec.integration_upper_bound,
            spec.quadrature_steps,
        )?;
        Ok(if spec.is_call {
            call
        } else {
            call - (asset - cash)
        })
    };
    let pure_heston_option_price = price(&BatesParams {
        lambda: 0.,
        ..model
    })?;
    let bates_svj_option_price = price(&model)?;
    let jump_component_price_increment = bates_svj_option_price - pure_heston_option_price;
    let bates_char_at_unit =
        model.char_func_unit_spot(Complex::one(), spec.risk_free_rate, spec.dividend_yield, t)
            * Complex::new(0., spec.spot_price.ln()).exp();
    crate::checked_instrument_report!(
        BatesStochasticVolJumpOptionReport {
            expected_relative_jump_size_k,
            pure_heston_option_price,
            bates_svj_option_price,
            jump_component_price_increment,
            bates_char_fn_real_at_unit_freq: bates_char_at_unit.re,
            bates_char_fn_imag_at_unit_freq: bates_char_at_unit.im,
        },
        err: InstrumentError::Valuation(
            "Bates stochastic-vol jump-diffusion option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KouDoubleExponentialJumpOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub diffusion_volatility: f64,
    pub jump_intensity_lambda: f64,
    pub upward_jump_probability_p: f64,
    pub upward_jump_rate_eta1: f64,
    pub downward_jump_rate_eta2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KouDoubleExponentialJumpOptionReport {
    pub mean_relative_jump_size_zeta: f64,
    pub risk_neutral_drift_rate: f64,
    pub total_return_variance: f64,
    pub log_return_skewness: f64,
    pub log_return_excess_kurtosis: f64,
    pub kou_option_price: f64,
    pub pure_diffusion_bsm_price: f64,
    pub jump_tail_value_adjustment: f64,
}

pub fn evaluate_kou_double_exponential_jump_diffusion_option(
    spec: &KouDoubleExponentialJumpOptionSpec,
) -> Result<KouDoubleExponentialJumpOptionReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.diffusion_volatility,
        spec.jump_intensity_lambda,
        spec.upward_jump_probability_p,
        spec.upward_jump_rate_eta1,
        spec.downward_jump_rate_eta2,
    ]) && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.diffusion_volatility)
        && (0.0..=10.0).contains(&spec.jump_intensity_lambda)
        && (0.0..=1.0).contains(&spec.upward_jump_probability_p)
        && (2.0..=100.0).contains(&spec.upward_jump_rate_eta1)
        && (1.0..=100.0).contains(&spec.downward_jump_rate_eta2);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Kou double-exponential jump option input is invalid".into(),
        ));
    }

    let p = spec.upward_jump_probability_p;
    let q = 1.0 - p;
    let eta1 = spec.upward_jump_rate_eta1;
    let eta2 = spec.downward_jump_rate_eta2;
    let lambda = spec.jump_intensity_lambda;
    let sigma = spec.diffusion_volatility;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let d = spec.dividend_yield;
    let mean_relative_jump_size_zeta = p / (eta1 - 1.) - q / (eta2 + 1.);
    let risk_neutral_drift_rate =
        r - d - 0.5 * sigma * sigma - lambda * mean_relative_jump_size_zeta;

    let c2 = (sigma * sigma + 2.0 * lambda * (p / (eta1 * eta1) + q / (eta2 * eta2))) * t;
    let c3 = 6.0 * lambda * (p / eta1.powi(3) - q / eta2.powi(3)) * t;
    let c4 = 24.0 * lambda * (p / eta1.powi(4) + q / eta2.powi(4)) * t;
    let total_return_variance = c2;
    let log_return_skewness = c3 / c2.powf(1.5);
    let log_return_excess_kurtosis = c4 / (c2 * c2);

    let asset = spec.spot_price * (-d * t).exp();
    let cash = spec.strike_price * (-r * t).exp();
    let pure_diffusion_bsm_price =
        ql_vol::black76_undiscounted(asset, cash, sigma, t, spec.is_call);
    let kou_option_price = if lambda == 0. {
        pure_diffusion_bsm_price
    } else {
        // The half-moment contour is inside both jump moment bounds. A
        // diffusion tail beyond nine standard deviations is negligible.
        let x = ql_math::scaled_math::log_ratio(asset, cash);
        let upper = 9. / (sigma * t.sqrt());
        let phase = x.abs()
            + lambda
                * t
                * (mean_relative_jump_size_zeta.abs()
                    + p * eta1 / (eta1 - 0.5).powi(2)
                    + q * eta2 / (eta2 + 0.5).powi(2));
        let panels = (upper * (phase / 5.).max(4.)).ceil() as usize;
        let correction = integrate(upper, 8 * panels, |u| {
            let z = Complex::new(0.5, u);
            let jump = z * p / (Complex::from_real(eta1) - z)
                - z * q / (z + eta2)
                - z * mean_relative_jump_size_zeta;
            let density = (-0.5 * sigma * sigma * t * (u * u + 0.25)).exp();
            let phase = Complex::new(0., u * x).exp();
            -(phase * ql_models::complex_expm1(jump * (lambda * t))).re * density / (u * u + 0.25)
        });
        let value = pure_diffusion_bsm_price + (asset * cash).sqrt() * correction / PI;
        let bound = if spec.is_call { asset } else { cash };
        // An independent mean-one multiplicative jump can only add value.
        let tol = 1e-11 * asset.max(cash);
        if !value.is_finite() || value < pure_diffusion_bsm_price - tol || value > bound + tol {
            return Err(InstrumentError::Valuation(
                "unresolved Kou Fourier integral".into(),
            ));
        }
        value.max(pure_diffusion_bsm_price).min(bound)
    };
    let jump_tail_value_adjustment = kou_option_price - pure_diffusion_bsm_price;
    crate::checked_instrument_report!(
        KouDoubleExponentialJumpOptionReport {
            mean_relative_jump_size_zeta,
            risk_neutral_drift_rate,
            total_return_variance,
            log_return_skewness,
            log_return_excess_kurtosis,
            kou_option_price,
            pure_diffusion_bsm_price,
            jump_tail_value_adjustment,
        },
        err: InstrumentError::Valuation(
            "Kou double-exponential jump option result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FangOosterleeCosOptionPricingSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub truncation_cumulant_multiple_l: f64,
    pub cosine_series_terms_n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FangOosterleeCosOptionPricingReport {
    pub truncation_lower_bound_a: f64,
    pub truncation_upper_bound_b: f64,
    pub cos_series_option_price: f64,
    pub exact_black_scholes_price: f64,
    pub absolute_pricing_error: f64,
    pub put_call_parity_residual: f64,
}

// Fang–Oosterlee (2008), eq. 25. Expand the bounded put and use
// parity for calls to avoid cancellation between exponentially large terms.
fn cosine_vanilla(
    a: f64,
    b: f64,
    n: usize,
    cash: f64,
    asset: f64,
    coefficient: impl Fn(f64) -> f64,
) -> (f64, f64) {
    let gap = asset - cash;
    if a >= 0. || b <= 0. {
        return (gap.max(0.), (-gap).max(0.));
    }
    let width = b - a;
    let exp_m1 = a.exp_m1();
    let mut sum = 0.5 * cos_put_vk_zero_unscaled(a, exp_m1);
    for j in 1..n {
        let u = j as f64 * PI / width;
        let (sin, cos) = (-a * u).sin_cos();
        sum += coefficient(u) * cos_put_vk_phasor_unscaled(exp_m1, u, cos, sin);
    }
    let put = (2. * cash * sum / width).clamp((-gap).max(0.), cash);
    (put + gap, put)
}

pub fn evaluate_fang_oosterlee_cos_fourier_cosine_option(
    spec: &FangOosterleeCosOptionPricingSpec,
) -> Result<FangOosterleeCosOptionPricingReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.truncation_cumulant_multiple_l,
    ]) && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.volatility)
        && (6.0..=16.0).contains(&spec.truncation_cumulant_multiple_l)
        && (16..=512).contains(&spec.cosine_series_terms_n);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Fang-Oosterlee COS option pricing input is invalid".into(),
        ));
    }

    let x = (spec.spot_price / spec.strike_price).ln();
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let k = spec.strike_price;
    let df = (-r * t).exp();
    let c1 = x + (r - q - 0.5 * sigma * sigma) * t;
    let c2 = sigma * sigma * t;
    let a = c1 - spec.truncation_cumulant_multiple_l * c2.sqrt();
    let b = c1 + spec.truncation_cumulant_multiple_l * c2.sqrt();
    let (cos_call, cos_put) = cosine_vanilla(
        a,
        b,
        spec.cosine_series_terms_n,
        k * df,
        spec.spot_price * (-q * t).exp(),
        |u| (-0.5 * c2 * u * u).exp() * (u * (c1 - a)).cos(),
    );
    let cos_series_option_price = if spec.is_call { cos_call } else { cos_put };
    let forward_price = spec.spot_price * ((r - q) * t).exp();
    let exact_black_scholes_price =
        ql_vol::black76_price(forward_price, k, sigma, t, df, spec.is_call);
    let absolute_pricing_error = (cos_series_option_price - exact_black_scholes_price).abs();
    let put_call_parity_residual = ((cos_call - cos_put) - df * (forward_price - k)).abs();
    crate::checked_instrument_report!(
        FangOosterleeCosOptionPricingReport {
            truncation_lower_bound_a: a,
            truncation_upper_bound_b: b,
            cos_series_option_price,
            exact_black_scholes_price,
            absolute_pricing_error,
            put_call_parity_residual,
        },
        err: InstrumentError::Valuation(
            "Fang-Oosterlee COS option pricing result is non-finite".into(),
        ),
    )
}

/// Inputs for one Andersen (2008) quadratic-exponential variance step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenQuadraticExponentialStepSpec {
    pub current_variance_v: f64,
    pub mean_reversion_kappa: f64,
    pub long_run_variance_theta: f64,
    pub vol_of_vol_xi: f64,
    pub step_years_dt: f64,
    pub critical_psi_threshold: f64,
    pub standard_normal_draw_z_v: f64,
    pub spot_variance_correlation_rho: f64,
}

/// Moment-matched variance transition and martingale-corrected drift for one
/// quadratic-exponential Heston step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenQuadraticExponentialStepReport {
    pub conditional_mean_m: f64,
    pub conditional_variance_s2: f64,
    pub relative_dispersion_psi: f64,
    pub uses_quadratic_gaussian_branch: bool,
    pub next_variance_v_dt: f64,
    pub martingale_corrected_drift_k0_star: f64,
}

/// Evaluate the Andersen (2008) QE moment-matched stochastic-variance step.
pub fn evaluate_andersen_qe_stochastic_variance_step(
    spec: &AndersenQuadraticExponentialStepSpec,
) -> Result<AndersenQuadraticExponentialStepReport, InstrumentError> {
    let valid = crate::all_finite(&[
        spec.current_variance_v,
        spec.mean_reversion_kappa,
        spec.long_run_variance_theta,
        spec.vol_of_vol_xi,
        spec.step_years_dt,
        spec.critical_psi_threshold,
        spec.standard_normal_draw_z_v,
        spec.spot_variance_correlation_rho,
    ]) && (0.0001..=2.0).contains(&spec.current_variance_v)
        && (0.05..=10.0).contains(&spec.mean_reversion_kappa)
        && (0.0004..=2.0).contains(&spec.long_run_variance_theta)
        && (0.01..=3.0).contains(&spec.vol_of_vol_xi)
        && (0.001..=1.0).contains(&spec.step_years_dt)
        && (1.0..=2.0).contains(&spec.critical_psi_threshold)
        && (-5.0..=5.0).contains(&spec.standard_normal_draw_z_v)
        && (-0.98..=0.98).contains(&spec.spot_variance_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Andersen QE stochastic-variance input is invalid".into(),
        ));
    }

    let v = spec.current_variance_v;
    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let xi = spec.vol_of_vol_xi;
    let dt = spec.step_years_dt;
    let rho = spec.spot_variance_correlation_rho;
    let (conditional_mean_m, variance, _) = HestonQeMoments::new(kappa, dt).evaluate(v, theta);
    let conditional_variance_s2 = variance * xi * xi;
    let relative_dispersion_psi =
        conditional_variance_s2 / (conditional_mean_m * conditional_mean_m);
    let uses_quadratic_gaussian_branch = relative_dispersion_psi <= spec.critical_psi_threshold;

    // Equal endpoint weights. Integrating out the independent asset
    // normal adds K3/2 and K4/2 to the start and end loadings.
    let common = rho * dt * (0.5 * kappa / xi - 0.25 * rho);
    let start = common - rho / xi;
    let end = common + rho / xi;
    let bad_moment = || InstrumentError::Valuation("Andersen QE-M moment does not exist".into());
    let (next_variance_v_dt, log_mgf) = if uses_quadratic_gaussian_branch {
        let root = (1. - 0.5 * relative_dispersion_psi).sqrt();
        let a = conditional_mean_m * 0.5 * relative_dispersion_psi / (1. + root);
        let b2 = conditional_mean_m * root;
        let loading = 2. * end * a;
        if loading >= 1. {
            return Err(bad_moment());
        }
        let draw = b2.sqrt() + a.sqrt() * spec.standard_normal_draw_z_v;
        (
            draw * draw,
            end * b2 / (1. - loading) - 0.5 * (-loading).ln_1p(),
        )
    } else {
        let positive_mass = 2. / (1. + relative_dispersion_psi);
        let beta = positive_mass / conditional_mean_m;
        if end >= beta {
            return Err(bad_moment());
        }
        let tail = ql_math::norm_cdf(-spec.standard_normal_draw_z_v);
        let draw = if tail >= positive_mass {
            0.
        } else {
            (positive_mass / tail).ln() / beta
        };
        (draw, (positive_mass * end / (beta - end)).ln_1p())
    };
    let martingale_corrected_drift_k0_star = -log_mgf - start * v;
    crate::checked_instrument_report!(
        AndersenQuadraticExponentialStepReport {
            conditional_mean_m,
            conditional_variance_s2,
            relative_dispersion_psi,
            uses_quadratic_gaussian_branch => raw,
            next_variance_v_dt,
            martingale_corrected_drift_k0_star,
        },
        err: InstrumentError::Valuation(
            "Andersen QE stochastic-variance result is non-finite".into(),
        ),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceGammaLevyOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub vg_volatility_sigma: f64,
    pub vg_skew_drift_theta: f64,
    pub vg_kurtosis_rate_nu: f64,
    pub cosine_series_terms_n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceGammaLevyOptionReport {
    pub martingale_convexity_correction_omega: f64,
    pub log_return_variance: f64,
    pub log_return_skewness: f64,
    pub log_return_excess_kurtosis: f64,
    pub vg_cos_option_price: f64,
    pub opposite_parity_option_price: f64,
    pub put_call_parity_residual: f64,
}

/// Price a European option under the pure-jump Variance-Gamma process with
/// the requested number of Fang–Oosterlee cosine terms. Convergence can be
/// algebraic for a sharply peaked short-maturity law (small `T/nu`).
pub fn evaluate_variance_gamma_levy_cos_option(
    spec: &VarianceGammaLevyOptionSpec,
) -> Result<VarianceGammaLevyOptionReport, InstrumentError> {
    let sigma = spec.vg_volatility_sigma;
    let theta = spec.vg_skew_drift_theta;
    let nu = spec.vg_kurtosis_rate_nu;
    let martingale_argument = 1.0 - theta * nu - 0.5 * sigma * sigma * nu;
    let valid = crate::all_finite(&[
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.vg_volatility_sigma,
        spec.vg_skew_drift_theta,
        spec.vg_kurtosis_rate_nu,
    ]) && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.05..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.00).contains(&sigma)
        && (-0.60..=0.60).contains(&theta)
        && (0.01..=1.50).contains(&nu)
        && (32..=512).contains(&spec.cosine_series_terms_n)
        && martingale_argument.is_finite()
        && martingale_argument > 0.05;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Variance-Gamma COS option input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let x0 = (spec.spot_price / spec.strike_price).ln();
    let omega = (-(theta + 0.5 * sigma * sigma) * nu).ln_1p() / nu;
    let c1 = x0 + (r - q + omega + theta) * t;
    let c2 = (sigma * sigma + nu * theta * theta) * t;
    let c3 = (2.0 * theta.powi(3) * nu * nu + 3.0 * sigma * sigma * theta * nu) * t;
    let c4 = (3.0 * sigma.powi(4) * nu
        + 12.0 * sigma * sigma * theta * theta * nu * nu
        + 6.0 * theta.powi(4) * nu.powi(3))
        * t;
    let log_return_skewness = c3 / c2.powf(1.5);
    let log_return_excess_kurtosis = c4 / (c2 * c2);

    let spread = 12.0 * (c2 + c4.sqrt()).sqrt();
    let a = c1 - spread;
    let b = c1 + spread;
    let strike = spec.strike_price;
    let df = (-r * t).exp();
    let forward_price = spec.spot_price * ((r - q) * t).exp();
    let (vg_call, vg_put) = cosine_vanilla(
        a,
        b,
        spec.cosine_series_terms_n,
        df * strike,
        spec.spot_price * (-q * t).exp(),
        |u| {
            let re = 1. + 0.5 * sigma * sigma * nu * u * u;
            let im = -u * theta * nu;
            let phase = u * (x0 + (r - q + omega) * t - a) - (t / nu) * im.atan2(re);
            re.hypot(im).powf(-t / nu) * phase.cos()
        },
    );
    let parity_residual = ((vg_call - vg_put) - df * (forward_price - strike)).abs();
    let (vg_cos_option_price, opposite_parity_option_price) = if spec.is_call {
        (vg_call, vg_put)
    } else {
        (vg_put, vg_call)
    };
    crate::checked_instrument_report!(
        VarianceGammaLevyOptionReport {
            martingale_convexity_correction_omega: omega,
            log_return_variance: c2,
            log_return_skewness,
            log_return_excess_kurtosis,
            vg_cos_option_price,
            opposite_parity_option_price,
            put_call_parity_residual: parity_residual,
        },
        err: InstrumentError::Valuation(
            "Variance-Gamma COS option result is non-finite".into(),
        ),
    )
}
