//! Stochastic-volatility, jump-diffusion, Lévy, and Fourier/COS equity option
//! models (Heston, Bates, Merton, Kou, Fang-Oosterlee COS, Andersen QE, Variance Gamma).

use crate::bond::InstrumentError;
use serde::{Deserialize, Serialize};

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

fn carr_madan_c_mul((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
    (a * c - b * d, a * d + b * c)
}

fn carr_madan_c_div((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
    let den = c * c + d * d;
    ((a * c + b * d) / den, (b * c - a * d) / den)
}

fn carr_madan_c_exp((a, b): (f64, f64)) -> (f64, f64) {
    let ea = a.exp();
    (ea * b.cos(), ea * b.sin())
}

fn carr_madan_c_ln((a, b): (f64, f64)) -> (f64, f64) {
    (0.5 * (a * a + b * b).ln(), b.atan2(a))
}

fn carr_madan_c_sqrt((a, b): (f64, f64)) -> (f64, f64) {
    let r = (a * a + b * b).sqrt();
    let re = (0.5 * (r + a)).max(0.0).sqrt();
    let im = (0.5 * (r - a)).max(0.0).sqrt().copysign(b);
    (re, im)
}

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

    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let sigma = spec.vol_of_vol_sigma;
    let rho = spec.spot_vol_correlation_rho;
    let v0 = spec.initial_variance_v0;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let feller_variance_ratio = 2.0 * kappa * theta / (sigma * sigma);
    let expected_integrated_variance_per_year =
        theta + (v0 - theta) * (1.0 - (-kappa * t).exp()) / (kappa * t);
    let vol_bar = expected_integrated_variance_per_year.sqrt();
    let bsm_call = |vol: f64| -> f64 {
        let vt = vol * t.sqrt();
        let d1 = ((spec.spot_price / spec.strike_price).ln() + (r - q + 0.5 * vol * vol) * t) / vt;
        let d2 = d1 - vt;
        (spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(d1)
            - spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(d2))
        .max(0.0)
    };
    let constant_vol_bsm_call_benchmark = bsm_call(vol_bar);

    let heston_char_fn = |z_re: f64, z_im: f64| -> (f64, f64) {
        let iz = (-z_im, z_re);
        let xi = (kappa - rho * sigma * iz.0, -rho * sigma * iz.1);
        let z2_plus_iz = (z_re * z_re - z_im * z_im - z_im, 2.0 * z_re * z_im + z_re);
        let d_arg = (
            xi.0 * xi.0 - xi.1 * xi.1 + sigma * sigma * z2_plus_iz.0,
            2.0 * xi.0 * xi.1 + sigma * sigma * z2_plus_iz.1,
        );
        let d = carr_madan_c_sqrt(d_arg);
        let g = carr_madan_c_div((xi.0 - d.0, xi.1 - d.1), (xi.0 + d.0, xi.1 + d.1));
        let exp_neg_dt = carr_madan_c_exp((-d.0 * t, -d.1 * t));
        let g_exp = carr_madan_c_mul(g, exp_neg_dt);
        let ln_ratio = carr_madan_c_ln(carr_madan_c_div(
            (1.0 - g_exp.0, -g_exp.1),
            (1.0 - g.0, -g.1),
        ));
        let xi_minus_d = (xi.0 - d.0, xi.1 - d.1);
        let c_term_base = carr_madan_c_mul(((r - q) * t, 0.0), iz);
        let c_term_variation = (
            xi_minus_d.0 * t - 2.0 * ln_ratio.0,
            xi_minus_d.1 * t - 2.0 * ln_ratio.1,
        );
        let c_term = (
            c_term_base.0 + (kappa * theta / (sigma * sigma)) * c_term_variation.0,
            c_term_base.1 + (kappa * theta / (sigma * sigma)) * c_term_variation.1,
        );
        let d_term = carr_madan_c_mul(
            (v0 / (sigma * sigma), 0.0),
            carr_madan_c_mul(
                xi_minus_d,
                carr_madan_c_div(
                    (1.0 - exp_neg_dt.0, -exp_neg_dt.1),
                    (1.0 - g_exp.0, -g_exp.1),
                ),
            ),
        );
        let x0 = spec.spot_price.ln();
        let exponent = (
            c_term.0 + d_term.0 + x0 * iz.0,
            c_term.1 + d_term.1 + x0 * iz.1,
        );
        carr_madan_c_exp(exponent)
    };

    let du = spec.integration_upper_bound_u / spec.quadrature_steps as f64;
    let alpha = spec.damping_alpha;
    let k_log = spec.strike_price.ln();
    let df_r = (-r * t).exp();
    let mut sum = 0.0_f64;
    for idx in 0..spec.quadrature_steps {
        let v = (idx as f64 + 0.5) * du;
        let phi = heston_char_fn(v, -(alpha + 1.0));
        let denom = (alpha * alpha + alpha - v * v, (2.0 * alpha + 1.0) * v);
        let psi = carr_madan_c_div((df_r * phi.0, df_r * phi.1), denom);
        let phase = ((v * k_log).cos(), -(v * k_log).sin());
        let integrand_re = phase.0 * psi.0 - phase.1 * psi.1;
        sum += integrand_re * du;
    }
    let forward_intrinsic = spec.spot_price * (-q * t).exp() - spec.strike_price * df_r;
    let carr_madan_heston_call_price =
        (((-alpha * k_log).exp() / std::f64::consts::PI) * sum).max(forward_intrinsic.max(0.0));
    let carr_madan_heston_put_price = (carr_madan_heston_call_price - forward_intrinsic).max(0.0);
    let heston_minus_bsm_call_price_spread =
        carr_madan_heston_call_price - constant_vol_bsm_call_benchmark;

    let mut implied_vol_lo = 0.005;
    let mut implied_vol_hi = 3.0;
    for _ in 0..50 {
        let implied_vol_mid = 0.5 * (implied_vol_lo + implied_vol_hi);
        if bsm_call(implied_vol_mid) < carr_madan_heston_call_price {
            implied_vol_lo = implied_vol_mid;
        } else {
            implied_vol_hi = implied_vol_mid;
        }
    }
    let heston_equivalent_bsm_implied_vol = 0.5 * (implied_vol_lo + implied_vol_hi);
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

    let bsm_price = |r_eff: f64, sigma_eff: f64| -> f64 {
        let vt = sigma_eff * spec.expiry_years.sqrt();
        let d1 = ((spec.spot_price / spec.strike_price).ln()
            + (r_eff - spec.dividend_yield + 0.5 * sigma_eff.powi(2)) * spec.expiry_years)
            / vt;
        let d2 = d1 - vt;
        if spec.is_call {
            (spec.spot_price
                * (-spec.dividend_yield * spec.expiry_years).exp()
                * ql_math::norm_cdf(d1)
                - spec.strike_price * (-r_eff * spec.expiry_years).exp() * ql_math::norm_cdf(d2))
            .max(0.0)
        } else {
            (spec.strike_price * (-r_eff * spec.expiry_years).exp() * ql_math::norm_cdf(-d2)
                - spec.spot_price
                    * (-spec.dividend_yield * spec.expiry_years).exp()
                    * ql_math::norm_cdf(-d1))
            .max(0.0)
        }
    };

    let expected_relative_jump_size_k =
        (spec.log_jump_mean_mu_j + 0.5 * spec.log_jump_volatility_delta_j.powi(2)).exp() - 1.0;
    let risk_neutral_modified_intensity_lambda_prime =
        spec.jump_intensity_lambda * (1.0 + expected_relative_jump_size_k);
    let no_jump_bsm_baseline_price = bsm_price(spec.risk_free_rate, spec.diffusion_volatility);
    let mut merton_jump_diffusion_option_price = 0.0;
    let mut truncation_poisson_probability_mass_captured = 0.0;
    let mut weight_n = 0.0;
    for n in 0..=spec.max_poisson_terms {
        if n == 0 {
            weight_n = (-risk_neutral_modified_intensity_lambda_prime * spec.expiry_years).exp();
        } else {
            weight_n *=
                (risk_neutral_modified_intensity_lambda_prime * spec.expiry_years) / (n as f64);
        }
        let r_n = spec.risk_free_rate - spec.jump_intensity_lambda * expected_relative_jump_size_k
            + ((n as f64) * (1.0 + expected_relative_jump_size_k).ln()) / spec.expiry_years;
        let sigma_n = (spec.diffusion_volatility.powi(2)
            + ((n as f64) * spec.log_jump_volatility_delta_j.powi(2)) / spec.expiry_years)
            .sqrt();
        merton_jump_diffusion_option_price += weight_n * bsm_price(r_n, sigma_n);
        truncation_poisson_probability_mass_captured += weight_n;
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

    let expected_relative_jump_size_k =
        (spec.log_jump_mean_mu_j + 0.5 * spec.log_jump_volatility_delta_j.powi(2)).exp() - 1.0;
    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let xi = spec.vol_of_vol_xi;
    let rho = spec.correlation_rho;
    let v0 = spec.initial_variance_v0;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let alpha = 1.5;
    let k_log = spec.strike_price.ln();
    let df_r = (-r * t).exp();
    let forward_intrinsic = spec.spot_price * (-q * t).exp() - spec.strike_price * df_r;

    // The existing Heston evaluator supplies the pure-SV baseline whenever
    // its broader historical input domain accepts the Bates request.  The
    // local fallback below keeps the Bates domain intentionally narrower in
    // some dimensions (for example, shorter expiries and 32-point rules)
    // without changing that public evaluator's validation contract.
    let heston_spec = CarrMadanHestonFourierOptionSpec {
        spot_price: spec.spot_price,
        strike_price: spec.strike_price,
        expiry_years: spec.expiry_years,
        risk_free_rate: spec.risk_free_rate,
        dividend_yield: spec.dividend_yield,
        initial_variance_v0: spec.initial_variance_v0,
        mean_reversion_kappa: spec.mean_reversion_kappa,
        long_run_variance_theta: spec.long_run_variance_theta,
        vol_of_vol_sigma: spec.vol_of_vol_xi,
        spot_vol_correlation_rho: spec.correlation_rho,
        damping_alpha: alpha,
        integration_upper_bound_u: spec.integration_upper_bound,
        quadrature_steps: spec.quadrature_steps,
    };
    let public_heston_report =
        evaluate_carr_madan_heston_stochastic_vol_fourier_option(&heston_spec).ok();

    let heston_char_fn = |z_re: f64, z_im: f64| -> (f64, f64) {
        let iz = (-z_im, z_re);
        let xi_complex = (kappa - rho * xi * iz.0, -rho * xi * iz.1);
        let z2_plus_iz = (z_re * z_re - z_im * z_im - z_im, 2.0 * z_re * z_im + z_re);
        let d_arg = (
            xi_complex.0 * xi_complex.0 - xi_complex.1 * xi_complex.1 + xi * xi * z2_plus_iz.0,
            2.0 * xi_complex.0 * xi_complex.1 + xi * xi * z2_plus_iz.1,
        );
        let d = carr_madan_c_sqrt(d_arg);
        let g = carr_madan_c_div(
            (xi_complex.0 - d.0, xi_complex.1 - d.1),
            (xi_complex.0 + d.0, xi_complex.1 + d.1),
        );
        let exp_neg_dt = carr_madan_c_exp((-d.0 * t, -d.1 * t));
        let g_exp = carr_madan_c_mul(g, exp_neg_dt);
        let ln_ratio = carr_madan_c_ln(carr_madan_c_div(
            (1.0 - g_exp.0, -g_exp.1),
            (1.0 - g.0, -g.1),
        ));
        let xi_minus_d = (xi_complex.0 - d.0, xi_complex.1 - d.1);
        let c_term_base = carr_madan_c_mul(((r - q) * t, 0.0), iz);
        let c_term_variation = (
            xi_minus_d.0 * t - 2.0 * ln_ratio.0,
            xi_minus_d.1 * t - 2.0 * ln_ratio.1,
        );
        let c_term = (
            c_term_base.0 + (kappa * theta / (xi * xi)) * c_term_variation.0,
            c_term_base.1 + (kappa * theta / (xi * xi)) * c_term_variation.1,
        );
        let d_term = carr_madan_c_mul(
            (v0 / (xi * xi), 0.0),
            carr_madan_c_mul(
                xi_minus_d,
                carr_madan_c_div(
                    (1.0 - exp_neg_dt.0, -exp_neg_dt.1),
                    (1.0 - g_exp.0, -g_exp.1),
                ),
            ),
        );
        let x0 = spec.spot_price.ln();
        let exponent = (
            c_term.0 + d_term.0 + x0 * iz.0,
            c_term.1 + d_term.1 + x0 * iz.1,
        );
        carr_madan_c_exp(exponent)
    };

    let bates_char_fn = |z_re: f64, z_im: f64, jump_lambda: f64| -> (f64, f64) {
        let heston_phi = heston_char_fn(z_re, z_im);
        let iz = (-z_im, z_re);
        let z_squared = (z_re * z_re - z_im * z_im, 2.0 * z_re * z_im);
        let jump_normal_exponent = (
            spec.log_jump_mean_mu_j * iz.0
                - 0.5 * spec.log_jump_volatility_delta_j.powi(2) * z_squared.0,
            spec.log_jump_mean_mu_j * iz.1
                - 0.5 * spec.log_jump_volatility_delta_j.powi(2) * z_squared.1,
        );
        let jump_normal_cf = carr_madan_c_exp(jump_normal_exponent);
        let compensated_jump_exponent = (
            jump_lambda * t * (jump_normal_cf.0 - 1.0 - expected_relative_jump_size_k * iz.0),
            jump_lambda * t * (jump_normal_cf.1 - expected_relative_jump_size_k * iz.1),
        );
        carr_madan_c_mul(heston_phi, carr_madan_c_exp(compensated_jump_exponent))
    };

    let call_price_for_lambda = |jump_lambda: f64| -> f64 {
        let du = spec.integration_upper_bound / spec.quadrature_steps as f64;
        let mut sum = 0.0_f64;
        for idx in 0..spec.quadrature_steps {
            let v = (idx as f64 + 0.5) * du;
            let phi = bates_char_fn(v, -(alpha + 1.0), jump_lambda);
            let denom = (alpha * alpha + alpha - v * v, (2.0 * alpha + 1.0) * v);
            let psi = carr_madan_c_div((df_r * phi.0, df_r * phi.1), denom);
            let phase = ((v * k_log).cos(), -(v * k_log).sin());
            let integrand_re = phase.0 * psi.0 - phase.1 * psi.1;
            sum += integrand_re * du;
        }
        (((-alpha * k_log).exp() / std::f64::consts::PI) * sum).max(forward_intrinsic.max(0.0))
    };

    let pure_heston_call_price = public_heston_report
        .map(|report| report.carr_madan_heston_call_price)
        .unwrap_or_else(|| call_price_for_lambda(0.0));
    let bates_call_price = call_price_for_lambda(spec.jump_intensity_lambda);
    let option_from_call = |call_price: f64| -> f64 {
        if spec.is_call {
            call_price
        } else {
            (call_price - forward_intrinsic).max(0.0)
        }
    };
    let pure_heston_option_price = option_from_call(pure_heston_call_price);
    let bates_svj_option_price = option_from_call(bates_call_price);
    let jump_component_price_increment = bates_svj_option_price - pure_heston_option_price;
    let bates_char_at_unit = bates_char_fn(1.0, 0.0, spec.jump_intensity_lambda);
    crate::checked_instrument_report!(
        BatesStochasticVolJumpOptionReport {
            expected_relative_jump_size_k,
            pure_heston_option_price,
            bates_svj_option_price,
            jump_component_price_increment,
            bates_char_fn_real_at_unit_freq: bates_char_at_unit.0,
            bates_char_fn_imag_at_unit_freq: bates_char_at_unit.1,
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
    let mean_relative_jump_size_zeta = (p * eta1) / (eta1 - 1.0) + (q * eta2) / (eta2 + 1.0) - 1.0;
    let risk_neutral_drift_rate =
        r - d - 0.5 * sigma * sigma - lambda * mean_relative_jump_size_zeta;

    let c2 = (sigma * sigma + 2.0 * lambda * (p / (eta1 * eta1) + q / (eta2 * eta2))) * t;
    let c3 = 6.0 * lambda * (p / eta1.powi(3) - q / eta2.powi(3)) * t;
    let c4 = 24.0 * lambda * (p / eta1.powi(4) + q / eta2.powi(4)) * t;
    let total_return_variance = c2;
    let log_return_skewness = c3 / c2.powf(1.5);
    let log_return_excess_kurtosis = c4 / (c2 * c2);

    let phi_real_imag = |u: f64| {
        let u_squared = u * u;
        let real_exponent = -0.5 * sigma * sigma * u_squared * t
            + lambda
                * t
                * (p * eta1 * eta1 / (eta1 * eta1 + u_squared)
                    + q * eta2 * eta2 / (eta2 * eta2 + u_squared)
                    - 1.0);
        let imaginary_exponent = u * risk_neutral_drift_rate * t
            + lambda
                * t
                * u
                * (p * eta1 / (eta1 * eta1 + u_squared) - q * eta2 / (eta2 * eta2 + u_squared));
        (
            real_exponent.exp() * imaginary_exponent.cos(),
            real_exponent.exp() * imaginary_exponent.sin(),
        )
    };
    let psi_one_real_imag = |u: f64| {
        let u_squared = u * u;
        let eta1_shifted = eta1 - 1.0;
        let eta2_shifted = eta2 + 1.0;
        let real_exponent = (risk_neutral_drift_rate + 0.5 * sigma * sigma * (1.0 - u_squared)) * t
            + lambda
                * t
                * (p * eta1 * eta1_shifted / (eta1_shifted * eta1_shifted + u_squared)
                    + q * eta2 * eta2_shifted / (eta2_shifted * eta2_shifted + u_squared)
                    - 1.0)
            - (r - d) * t;
        let imaginary_exponent = u * (risk_neutral_drift_rate + sigma * sigma) * t
            + lambda
                * t
                * u
                * (p * eta1 / (eta1_shifted * eta1_shifted + u_squared)
                    - q * eta2 / (eta2_shifted * eta2_shifted + u_squared));
        (
            real_exponent.exp() * imaginary_exponent.cos(),
            real_exponent.exp() * imaginary_exponent.sin(),
        )
    };

    let log_moneyness = (spec.strike_price / spec.spot_price).ln();
    let forward_price = spec.spot_price * ((r - d) * t).exp();
    let discount_factor = (-r * t).exp();
    let integration_upper_bound = (8.0 / (sigma * t.sqrt())).clamp(160.0, 2400.0);
    let node_count_usize = ((integration_upper_bound * (3.0 + 1.5 * log_moneyness.abs())).ceil()
        as usize)
        .clamp(512, 2048);
    let step = integration_upper_bound / (node_count_usize as f64);
    let mut p_one_integral = 0.0;
    let mut p_two_integral = 0.0;
    for node in 0..node_count_usize {
        let u = (node as f64 + 0.5) * step;
        let phase_cos = (u * log_moneyness).cos();
        let phase_sin = (u * log_moneyness).sin();
        let (phi_one_real, phi_one_imag) = psi_one_real_imag(u);
        let (phi_two_real, phi_two_imag) = phi_real_imag(u);
        let rotated_one_imag = phi_one_imag * phase_cos - phi_one_real * phase_sin;
        let rotated_two_imag = phi_two_imag * phase_cos - phi_two_real * phase_sin;
        p_one_integral += rotated_one_imag / u;
        p_two_integral += rotated_two_imag / u;
    }
    let p_one = (0.5 + p_one_integral * step / std::f64::consts::PI).clamp(0.0, 1.0);
    let p_two = (0.5 + p_two_integral * step / std::f64::consts::PI).clamp(0.0, 1.0);
    let call_price =
        (discount_factor * (forward_price * p_one - spec.strike_price * p_two)).max(0.0);
    let put_price = (call_price - discount_factor * (forward_price - spec.strike_price)).max(0.0);
    let pure_diffusion_bsm_price = ql_vol::black76_price(
        forward_price,
        spec.strike_price,
        sigma,
        t,
        discount_factor,
        spec.is_call,
    );
    let kou_option_price = if spec.is_call { call_price } else { put_price };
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
    let truncation_lower_bound_a = c1 - spec.truncation_cumulant_multiple_l * c2.sqrt();
    let truncation_upper_bound_b = c1 + spec.truncation_cumulant_multiple_l * c2.sqrt();
    let a = truncation_lower_bound_a.min(-0.5);
    let b = truncation_upper_bound_b.max(0.5);
    let width = b - a;

    let chi = |index: usize, c: f64, d: f64| -> f64 {
        let omega = index as f64 * std::f64::consts::PI / width;
        let omega_squared = omega * omega;
        ((omega * (d - a)).cos() * d.exp() - (omega * (c - a)).cos() * c.exp()
            + omega * (omega * (d - a)).sin() * d.exp()
            - omega * (omega * (c - a)).sin() * c.exp())
            / (1.0 + omega_squared)
    };
    let psi = |index: usize, c: f64, d: f64| -> f64 {
        let omega = index as f64 * std::f64::consts::PI / width;
        if index == 0 {
            d - c
        } else {
            ((omega * (d - a)).sin() - (omega * (c - a)).sin()) / omega
        }
    };

    let mut call_sum = 0.0;
    let mut put_sum = 0.0;
    for index in 0..spec.cosine_series_terms_n {
        let omega = index as f64 * std::f64::consts::PI / width;
        let f_k = (-0.5 * sigma * sigma * omega * omega * t).exp() * (omega * (c1 - a)).cos();
        let weight = if index == 0 { 0.5 } else { 1.0 };
        let v_k_call = 2.0 / width * k * (chi(index, 0.0, b) - psi(index, 0.0, b));
        let v_k_put = 2.0 / width * k * (-chi(index, a, 0.0) + psi(index, a, 0.0));
        call_sum += weight * f_k * v_k_call;
        put_sum += weight * f_k * v_k_put;
    }
    let cos_call = (df * call_sum).max(0.0);
    let cos_put = (df * put_sum).max(0.0);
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
    let e_kappa = (-kappa * dt).exp();
    let one_minus_e_kappa = -(-kappa * dt).exp_m1();
    let conditional_mean_m = theta + (v - theta) * e_kappa;
    let conditional_variance_s2 = v * xi * xi * e_kappa / kappa * one_minus_e_kappa
        + theta * xi * xi / (2.0 * kappa) * one_minus_e_kappa.powi(2);
    let relative_dispersion_psi =
        conditional_variance_s2 / (conditional_mean_m * conditional_mean_m);
    let uses_quadratic_gaussian_branch = relative_dispersion_psi <= spec.critical_psi_threshold;

    // With gamma_1 = gamma_2 = 0.5, these are the exact coefficients used by
    // Andersen's martingale correction.  The safety caps keep the logarithm
    // and denominators away from their moment bounds for adversarial inputs.
    let k1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi;
    let k2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi;
    let drift_variance_term = k1 + 0.5 * dt * (1.0 - rho * rho);

    let (next_variance_v_dt, martingale_corrected_drift_k0_star) = if uses_quadratic_gaussian_branch
    {
        let inv_psi = 1.0 / relative_dispersion_psi;
        let b2 = 2.0 * inv_psi - 1.0 + (2.0 * inv_psi * (2.0 * inv_psi - 1.0)).sqrt();
        let a = conditional_mean_m / (1.0 + b2);
        let b = b2.sqrt();
        let next_variance = a * (b + spec.standard_normal_draw_z_v).powi(2);
        let a_safe = if k2 > 1e-12 { a.min(0.45 / k2) } else { a };
        let denominator = 1.0 - 2.0 * k2 * a_safe;
        let drift =
            -(k2 * b2 * a_safe) / denominator + 0.5 * denominator.ln() - drift_variance_term * v;
        (next_variance, drift)
    } else {
        let p_atom = (relative_dispersion_psi - 1.0) / (relative_dispersion_psi + 1.0);
        let beta = (1.0 - p_atom) / conditional_mean_m;
        let u = ql_math::norm_cdf(spec.standard_normal_draw_z_v).clamp(1e-12, 1.0 - 1e-12);
        let next_variance = if u <= p_atom {
            0.0
        } else {
            ((1.0 - p_atom) / (1.0 - u)).ln() / beta
        };
        let beta_safe = if k2 > 0.0 {
            beta.max(2.0 * k2 + 1e-6)
        } else {
            beta
        };
        let log_argument = p_atom + (beta_safe * (1.0 - p_atom)) / (beta_safe - k2);
        let drift = -log_argument.ln() - drift_variance_term * v;
        (next_variance, drift)
    };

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
/// the Fang--Oosterlee Fourier-cosine expansion.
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
    let omega = martingale_argument.ln() / nu;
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
    let a = (c1 - spread).min(-0.8);
    let b = (c1 + spread).max(0.8);
    let width = b - a;
    let strike = spec.strike_price;
    let chi = |index: usize, c: f64, d: f64| -> f64 {
        let u = index as f64 * std::f64::consts::PI / width;
        let u2 = u * u;
        ((u * (d - a)).cos() * d.exp() - (u * (c - a)).cos() * c.exp()
            + u * (u * (d - a)).sin() * d.exp()
            - u * (u * (c - a)).sin() * c.exp())
            / (1.0 + u2)
    };
    let psi = |index: usize, c: f64, d: f64| -> f64 {
        let u = index as f64 * std::f64::consts::PI / width;
        if index == 0 {
            d - c
        } else {
            ((u * (d - a)).sin() - (u * (c - a)).sin()) / u
        }
    };

    let mut call_sum = 0.0;
    let mut put_sum = 0.0;
    for index in 0..spec.cosine_series_terms_n {
        let u = index as f64 * std::f64::consts::PI / width;
        let alpha_u = 1.0 + 0.5 * sigma * sigma * nu * u * u;
        let beta_u = -u * theta * nu;
        let radius = (alpha_u * alpha_u + beta_u * beta_u).sqrt();
        let phase = u * (x0 + (r - q + omega) * t - a) - (t / nu) * beta_u.atan2(alpha_u);
        let f_k = radius.powf(-t / nu) * phase.cos();
        let weight = if index == 0 { 0.5 } else { 1.0 };
        let v_k_put = 2.0 / width * strike * (-chi(index, a, 0.0) + psi(index, a, 0.0));
        put_sum += weight * f_k * v_k_put;
        if b <= 8.0 {
            let v_k_call = 2.0 / width * strike * (chi(index, 0.0, b) - psi(index, 0.0, b));
            call_sum += weight * f_k * v_k_call;
        }
    }
    let df = (-r * t).exp();
    let vg_put = (df * put_sum).max(0.0);
    let forward_price = spec.spot_price * ((r - q) * t).exp();
    let vg_call = if b > 8.0 {
        (vg_put + df * (forward_price - strike)).max(0.0)
    } else {
        (df * call_sum).max(0.0)
    };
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
