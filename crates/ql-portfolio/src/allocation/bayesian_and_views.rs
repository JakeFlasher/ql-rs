//! Black-Litterman, entropy pooling, ambiguity aversion, and Bayesian asset-pricing priors.

use super::markowitz_and_risk_budgeting::{
    AllocationError, dot, input, nonnegative_input, positive_input, reduce_augmented,
    solve_exposures, solve_linear_generic, validate_covariance,
};
use ql_ad::{Real, TapeScope};
use ql_math::scaled_math::{hypot, mul_ratio};

#[derive(Clone, Debug, PartialEq)]
pub struct BlackLittermanSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion: T,
    pub tau: T,
    pub view_matrix: Vec<Vec<T>>,
    pub view_returns: Vec<T>,
    pub omega: Vec<Vec<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BlackLittermanPosterior<T: Real> {
    pub expected_returns: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub weights: Vec<T>,
}

impl<T: Real> BlackLittermanSpec<T> {
    pub fn new(
        covariance: Vec<Vec<T>>,
        market_weights: Vec<T>,
        risk_aversion: T,
        tau: T,
        view_matrix: Vec<Vec<T>>,
        view_returns: Vec<T>,
        omega: Vec<Vec<T>>,
    ) -> Self {
        Self {
            covariance,
            market_weights,
            risk_aversion,
            tau,
            view_matrix,
            view_returns,
            omega,
        }
    }
}

pub fn implied_equilibrium_returns<T: Real>(
    cov: &[Vec<T>],
    weights: &[T],
    risk_aversion: T,
) -> Vec<T> {
    cov.iter()
        .map(|row| risk_aversion * dot(row, weights))
        .collect()
}

#[derive(Clone, Copy)]
enum ViewNoise<'a, T> {
    Covariance(&'a [Vec<T>]),
    Confidence(&'a [T]),
    Meucci(&'a [T]),
}

struct ViewUpdate<T: Real> {
    posterior: BlackLittermanPosterior<T>,
    prior: Vec<T>,
    active: Vec<T>,
    omega_diagonal: Vec<T>,
    weight_sensitivity: Vec<T>,
}

fn update_views<T: Real>(
    cov: &[Vec<T>],
    market: &[T],
    delta: T,
    tau: T,
    views: &[Vec<T>],
    q: &[T],
    noise: ViewNoise<'_, T>,
) -> Result<ViewUpdate<T>, AllocationError> {
    let n = market.len();
    let k = q.len();
    if cov.len() != n
        || views.len() != k
        || views.iter().any(|r| r.len() != n)
        || market
            .iter()
            .chain(views.iter().flatten())
            .chain(q)
            .any(|x| !x.all_lanes_finite())
        || !delta.all_lanes_finite()
        || delta.val() <= 0.
        || !tau.all_lanes_finite()
        || tau.val() < 0.
        || (tau.val() == 0. && !matches!(noise, ViewNoise::Covariance(_)))
    {
        return Err(AllocationError::InvalidDimensions);
    }
    validate_covariance(cov, k == 0)?;
    match noise {
        ViewNoise::Covariance(omega) => {
            if omega.len() != k {
                return Err(AllocationError::InvalidDimensions);
            }
            if k > 0 {
                validate_covariance(omega, true)?;
            }
        }
        ViewNoise::Confidence(c) | ViewNoise::Meucci(c) => {
            if c.len() != k || c.iter().any(|x| !x.all_lanes_finite()) {
                return Err(AllocationError::InvalidDimensions);
            }
        }
    }
    let prior = implied_equilibrium_returns(cov, market, delta);
    // Apply the same frozen change of units to P, q and both axes of Ω.
    let units: Vec<_> = views
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let minimum = match noise {
                ViewNoise::Covariance(omega) => omega[i][i].val().sqrt(),
                _ => 0.,
            };
            let u = row.iter().map(|x| x.val().abs()).fold(minimum, f64::max);
            if u > 0. { u } else { 1. }
        })
        .collect();
    let p: Vec<Vec<_>> = views
        .iter()
        .zip(&units)
        .map(|(row, &u)| row.iter().map(|&x| x / u).collect())
        .collect();
    let ps: Vec<Vec<_>> = p
        .iter()
        .map(|view| cov.iter().map(|row| dot(view, row)).collect())
        .collect();
    let diagnostics = matches!(noise, ViewNoise::Meucci(_));
    let mut omega_diagonal = Vec::new();
    let mut rows = vec![vec![T::zero(); k + 1 + n + if diagnostics { n } else { 0 }]; k];
    let mut scale = vec![0.; k];
    for i in 0..k {
        // Multiply through by confidence before forming the Idzorek diagonal.
        // This keeps both endpoints exact and avoids division by a tiny c.
        let row = &mut rows[i];
        let factor = match noise {
            ViewNoise::Covariance(_) => tau,
            ViewNoise::Confidence(c) | ViewNoise::Meucci(c) => {
                c[i].max_val(T::zero()).min_val(T::one())
            }
        };
        for j in 0..k {
            let variance = dot(&ps[i], &p[j]);
            row[j] = match noise {
                ViewNoise::Covariance(omega) => tau * variance + omega[i][j] / units[i] / units[j],
                _ if i == j => {
                    if diagnostics {
                        omega_diagonal.push(
                            (T::one() - factor) / factor * tau * variance * units[i] * units[i],
                        );
                    }
                    if variance.val() == 0. && factor.val() == 0. {
                        T::one()
                    } else {
                        variance
                    }
                }
                _ => factor * variance,
            };
        }
        scale[i] = row[i].val().sqrt();
        if !scale[i].is_finite() || scale[i] == 0. {
            return Err(AllocationError::SingularCovariance);
        }
        row[k] = factor * (q[i] / units[i] - dot(&p[i], &prior));
        for j in 0..n {
            row[k + 1 + j] = factor * ps[i][j];
            if diagnostics {
                row[k + 1 + n + j] = factor * p[i][j];
            }
        }
    }
    // Equilibrate the view system and solve once for the surprise, PΣ,
    // and (only for the sensitivity report) P.
    for (row, &s) in rows.iter_mut().zip(&scale) {
        for x in row.iter_mut() {
            *x = *x / s;
        }
        for (x, &t) in row.iter_mut().zip(&scale) {
            *x = *x / t;
        }
    }
    reduce_augmented(&mut rows, 1e-14)?;
    let mut weight_sensitivity = Vec::new();
    for (i, row) in rows.iter_mut().enumerate() {
        for x in &mut row[k..] {
            *x = *x / scale[i];
        }
        if diagnostics {
            let d = &row[k + 1 + n..];
            weight_sensitivity.push(dot(d, d).sqrt() / delta / units[i]);
        }
    }
    // δ Σ w = π + Σ Pᵀ v gives w directly, without solving another n×n system.
    let mut mu = prior.clone();
    let mut weights = market.to_vec();
    let mut active = vec![T::zero(); n];
    let mut post_cov = vec![vec![T::zero(); n]; n];
    for a in 0..n {
        for i in 0..k {
            mu[a] += ps[i][a] * rows[i][k];
            active[a] += p[i][a] * rows[i][k];
        }
        active[a] /= delta;
        weights[a] += active[a];
        for b in a..n {
            let reduction = (0..k).fold(T::zero(), |x, i| x + ps[i][a] * rows[i][k + 1 + b]);
            post_cov[a][b] = cov[a][b] + tau * (cov[a][b] - reduction);
            post_cov[b][a] = post_cov[a][b];
        }
    }
    if k > 0 && matches!(noise, ViewNoise::Covariance(_)) {
        let z = weights.iter().copied().fold(T::zero(), |x, y| x + y);
        if !z.all_lanes_finite() || z.val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        for x in &mut weights {
            *x /= z;
        }
    }
    if mu
        .iter()
        .chain(post_cov.iter().flatten())
        .chain(&weights)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(ViewUpdate {
        posterior: BlackLittermanPosterior {
            expected_returns: mu,
            covariance: post_cov,
            weights,
        },
        prior,
        active,
        omega_diagonal,
        weight_sensitivity,
    })
}

/// Predictive covariance includes uncertainty in the prior mean. With views,
/// the risky holdings are normalized to a fully invested portfolio.
pub fn try_black_litterman_posterior<T: Real>(
    s: &BlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        Ok(update_views(
            &s.covariance,
            &s.market_weights,
            s.risk_aversion,
            s.tau,
            &s.view_matrix,
            &s.view_returns,
            ViewNoise::Covariance(&s.omega),
        )?
        .posterior)
    })
}

pub fn black_litterman_posterior<T: Real>(s: &BlackLittermanSpec<T>) -> BlackLittermanPosterior<T> {
    try_black_litterman_posterior(s).expect("valid Black-Litterman covariance/view system")
}

#[derive(Clone, Debug, PartialEq)]
pub struct IdzorekBlackLittermanSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion: T,
    pub tau: T,
    pub view_matrix: Vec<Vec<T>>,
    pub view_returns: Vec<T>,
    pub view_confidences: Vec<T>,
}

/// The Idzorek allocation leaves the balancing cash holding implicit.
pub fn try_idzorek_black_litterman_posterior<T: Real>(
    s: &IdzorekBlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        Ok(update_views(
            &s.covariance,
            &s.market_weights,
            s.risk_aversion,
            s.tau,
            &s.view_matrix,
            &s.view_returns,
            ViewNoise::Confidence(&s.view_confidences),
        )?
        .posterior)
    })
}

pub fn idzorek_black_litterman_posterior<T: Real>(
    s: &IdzorekBlackLittermanSpec<T>,
) -> BlackLittermanPosterior<T> {
    try_idzorek_black_litterman_posterior(s).expect("valid Idzorek Black-Litterman inputs")
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeucciIdzorekBlackLittermanSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub market_weights: Vec<T>,
    pub risk_aversion_lambda: T,
    pub tau: T,
    pub view_matrix_p: Vec<Vec<T>>,
    pub view_returns_q: Vec<T>,
    pub view_confidences: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeucciIdzorekBlackLittermanReport<T: Real = f64> {
    pub implied_equilibrium_returns: Vec<T>,
    pub calibrated_omega_diagonal: Vec<T>,
    pub posterior_expected_returns: Vec<T>,
    pub posterior_return_covariance: Vec<Vec<T>>,
    pub optimal_posterior_weights: Vec<T>,
    pub active_weight_tilts: Vec<T>,
    pub mahalanobis_plausibility_squared: T,
    pub view_weight_sensitivities_l2: Vec<T>,
    /// Ratio of information ratios after and before clipping shorts and
    /// restoring the market budget. Undefined at zero tracking risk (`NaN`).
    pub grinold_kahn_transfer_coefficient: T,
    /// Fraction of a posterior displacement extending beyond one unit
    /// of Mahalanobis distance in the prior mean ellipsoid.
    pub meucci_ellipsoidal_shrinkage_factor: T,
}

pub fn solve_meucci_idzorek_black_litterman_and_plausibility<T: Real>(
    s: &MeucciIdzorekBlackLittermanSpec<T>,
) -> MeucciIdzorekBlackLittermanReport<T> {
    let n = s.market_weights.len();
    let k = s.view_returns_q.len();
    // The legacy report defaults omitted confidences to 50% and caps the
    // endpoints so that its displayed Ω diagonal stays finite.
    let fit = TapeScope::rollback_on_err(|| {
        let c: Vec<_> = (0..k)
            .map(|a| {
                s.view_confidences
                    .get(a)
                    .copied()
                    .unwrap_or(T::from_f64(0.5))
                    .max_val(T::from_f64(1e-6))
                    .min_val(T::from_f64(1.0 - 1e-6))
            })
            .collect();
        update_views(
            &s.covariance,
            &s.market_weights,
            s.risk_aversion_lambda,
            s.tau,
            &s.view_matrix_p,
            &s.view_returns_q,
            ViewNoise::Meucci(&c),
        )
    });
    let ViewUpdate {
        posterior:
            BlackLittermanPosterior {
                expected_returns: mu,
                covariance: post,
                weights: w,
            },
        prior: pi,
        active,
        omega_diagonal: om,
        weight_sensitivity: sens,
    } = match fit {
        Ok(fit) => fit,
        Err(error) => {
            // Preserve the empty shape sentinel and use NaNs for singular solves.
            let (n, k, invalid) = if error == AllocationError::InvalidDimensions {
                (0, 0, T::zero())
            } else {
                (n, k, T::from_f64(f64::NAN))
            };
            return MeucciIdzorekBlackLittermanReport {
                implied_equilibrium_returns: vec![invalid; n],
                calibrated_omega_diagonal: vec![invalid; k],
                posterior_expected_returns: vec![invalid; n],
                posterior_return_covariance: vec![vec![invalid; n]; n],
                optimal_posterior_weights: vec![invalid; n],
                active_weight_tilts: vec![invalid; n],
                mahalanobis_plausibility_squared: invalid,
                view_weight_sensitivities_l2: vec![invalid; k],
                grinold_kahn_transfer_coefficient: invalid,
                meucci_ellipsoidal_shrinkage_factor: invalid,
            };
        }
    };
    // Work in active weights throughout. A weak view may be smaller
    // than one ulp of the market weight or equilibrium return.
    let mut projected = active.clone();
    for (i, x) in projected.iter_mut().enumerate() {
        if w[i].val() < 0. {
            *x = -s.market_weights[i];
        }
    }
    let budget = s.market_weights.iter().fold(T::zero(), |a, &b| a + b);
    let change = projected.iter().fold(T::zero(), |a, &b| a + b);
    for (x, &m) in projected.iter_mut().zip(&s.market_weights) {
        // The positive common denominator cancels from the transfer coefficient.
        *x = *x * budget - m * change;
    }
    // μ−π = δΣ active. Compute both tracking errors and their covariance.
    let mut variance = T::zero();
    let mut projected_variance = T::zero();
    let mut covariance = T::zero();
    for (i, row) in s.covariance.iter().enumerate() {
        let marginal = dot(row, &active);
        variance += active[i] * marginal;
        covariance += projected[i] * marginal;
        projected_variance += projected[i] * dot(row, &projected);
    }
    let tc =
        if variance.val() > 0. && projected_variance.val() > 0. && budget.val() + change.val() > 0.
        {
            covariance / variance.sqrt() / projected_variance.sqrt()
        } else {
            T::from_f64(f64::NAN)
        };
    let delta = s.risk_aversion_lambda;
    let maha = mul_ratio(delta, delta * variance, s.tau);
    let shrink = if maha.val() > 1. {
        T::one() - T::one() / maha.sqrt()
    } else {
        T::zero()
    };
    MeucciIdzorekBlackLittermanReport {
        implied_equilibrium_returns: pi,
        calibrated_omega_diagonal: om,
        posterior_expected_returns: mu,
        posterior_return_covariance: post,
        optimal_posterior_weights: w,
        active_weight_tilts: active,
        mahalanobis_plausibility_squared: maha,
        view_weight_sensitivities_l2: sens,
        grinold_kahn_transfer_coefficient: tc,
        meucci_ellipsoidal_shrinkage_factor: shrink,
    }
}

// ============================================================================
// He & Litterman (1999) & Meucci (2005, 2010) Posterior Black-Litterman Optimal Tilt
// ============================================================================
/// Specification for the He & Litterman (1999) / Meucci (2005, Ch. 9; 2010) institutional
/// Black-Litterman posterior equilibrium expected return and optimal portfolio tilt engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeLittermanBlackLittermanTiltSpec<T: Real> {
    /// Market risk-aversion coefficient $\delta > 0$.
    pub risk_aversion_delta: T,
    /// Market-capitalization benchmark weight of asset 1, between zero and one inclusive.
    pub market_cap_weight_asset1_w1: T,
    /// Annualized return volatility of asset 1 $\sigma_1 > 0$.
    pub asset1_volatility_sigma1: T,
    /// Annualized return volatility of asset 2 $\sigma_2 > 0$.
    pub asset2_volatility_sigma2: T,
    /// Return correlation between asset 1 and asset 2 $\rho \in (-1, 1)$.
    pub asset_correlation_rho: T,
    /// Nonnegative prior covariance uncertainty scalar. Zero fixes the prior.
    pub prior_uncertainty_scalar_tau: T,
    /// Investor relative-view expected outperformance $q = \mathbb{E}[R_1 - R_2]$.
    pub relative_view_outperformance_q: T,
    /// Nonnegative view error volatility. Zero selects an exact view when the prior is uncertain.
    pub view_error_volatility_sigma_omega: T,
}

/// Analytical outputs for the He-Litterman Black-Litterman posterior tilt engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeLittermanBlackLittermanTiltAnalytics<T: Real> {
    /// Implied equilibrium prior excess return of asset 1 $\pi_1 = (\delta \Sigma w_{\text{mkt}})_1$.
    pub equilibrium_prior_return_asset1: T,
    /// Black-Litterman posterior expected excess return of asset 1 $\mu_{\text{BL}, 1}$.
    pub posterior_expected_return_asset1: T,
    /// Active view tilt intensity $\Lambda_{\text{view}}$ applied to the relative view portfolio $p = (1, -1)^\top$.
    pub active_relative_view_tilt_intensity: T,
    /// He-Litterman optimal posterior weight of asset 1 $w_{\text{BL}, 1}^*$.
    pub posterior_optimal_weight_asset1: T,
}

/// Evaluates the He & Litterman (1999, Eqs. 8–12) / Meucci (2010) closed-form Bayesian
/// posterior expected return and optimal portfolio weight under a relative outperformance view.
#[inline]
pub fn evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt<T: Real>(
    spec: &HeLittermanBlackLittermanTiltSpec<T>,
) -> HeLittermanBlackLittermanTiltAnalytics<T> {
    let delta = positive_input(spec.risk_aversion_delta);
    let w1 = spec.market_cap_weight_asset1_w1;
    let w1 = input(w1, (0.0..=1.0).contains(&w1.val()));
    let w2 = T::one() - w1;

    let sig1 = positive_input(spec.asset1_volatility_sigma1);
    let sig2 = positive_input(spec.asset2_volatility_sigma2);
    let rho = spec.asset_correlation_rho;
    let rho = input(rho, rho.val().abs() < 1.);
    let tau = nonnegative_input(spec.prior_uncertainty_scalar_tau);
    let noise = nonnegative_input(spec.view_error_volatility_sigma_omega);
    let pi1 = delta * sig1 * (sig1 * w1 + rho * sig2 * w2);

    // Compute PΣ directly. Subtracting two nearly equal equilibrium
    // returns can lose the whole relative view.
    let coeff = ql_ad::ScaledJetCoeff::from_f64(1.);
    let exposure = |x, y| T::sum_products(&[(coeff, [x, x, T::one()]), (-coeff, [rho, x, y])]);
    let d1 = exposure(sig1, sig2);
    let d2 = exposure(sig2, sig1);
    let diff = sig1 - sig2;
    let p_sig_p = diff * diff + sig1 * sig2 * (T::one() - rho) * 2.;
    let total_view_var = tau * p_sig_p + noise * noise;
    let view_surprise = spec.relative_view_outperformance_q - delta * (d1 * w1 - d2 * w2);
    let update = mul_ratio(tau, view_surprise, total_view_var);
    let mu_bl_1 = pi1 + d1 * update;
    let view_tilt = update / delta;
    let w_bl_1 = w1 + view_tilt;

    HeLittermanBlackLittermanTiltAnalytics {
        equilibrium_prior_return_asset1: pi1,
        posterior_expected_return_asset1: mu_bl_1,
        active_relative_view_tilt_intensity: view_tilt,
        posterior_optimal_weight_asset1: w_bl_1,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EntropyPoolingSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub prior_probs: Vec<T>,
    pub view_matrix: Vec<Vec<T>>,
    pub view_targets: Vec<T>,
    pub risk_aversion: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EntropyPoolingResult<T: Real> {
    pub posterior_probs: Vec<T>,
    pub posterior_mean: Vec<T>,
    pub posterior_covariance: Vec<Vec<T>>,
    pub weights: Vec<T>,
    pub kl_divergence: T,
    pub effective_num_scenarios: T,
}

/// Minimum relative-entropy posterior under equality views. Allocation
/// solves γΣw = μ with the reported posterior moments. A singular system
/// returns [`AllocationError::SingularCovariance`].
pub fn try_entropy_pooling_posterior<T: Real>(
    s: &EntropyPoolingSpec<T>,
) -> Result<EntropyPoolingResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.prior_probs.len();
        let k = s.view_matrix.len();
        if n == 0
            || s.scenario_returns.len() != n
            || s.scenario_returns[0].is_empty()
            || s.scenario_returns.iter().any(|r| {
                r.len() != s.scenario_returns[0].len() || r.iter().any(|x| !x.all_lanes_finite())
            })
            || s.prior_probs
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
            || s.view_matrix
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.all_lanes_finite()))
            || s.view_targets.len() != k
            || s.view_targets.iter().any(|x| !x.all_lanes_finite())
            || !s.risk_aversion.all_lanes_finite()
            || s.risk_aversion.val() <= 0.0
        {
            return Err(AllocationError::InvalidDimensions);
        }

        let p0_sum_f64: f64 = s.prior_probs.iter().map(|x| x.val()).sum();
        if !p0_sum_f64.is_finite() || p0_sum_f64 <= 0.0 {
            return Err(AllocationError::InvalidDimensions);
        }
        let p0_f64: Vec<f64> = s.prior_probs.iter().map(|x| x.val() / p0_sum_f64).collect();
        // A view row can change units or origin without changing the
        // posterior. Center it on the target and use a dimensionless dual.
        let mut views = Vec::with_capacity(k);
        for (row, &target) in s.view_matrix.iter().zip(&s.view_targets) {
            let mut residual: Vec<_> = row.iter().map(|&x| x - target).collect();
            let scale = residual.iter().map(|x| x.val().abs()).fold(0., f64::max);
            if residual.iter().all(|x| x.val() > 0.) || residual.iter().all(|x| x.val() < 0.) {
                return Err(AllocationError::InfeasibleBounds);
            }
            if !scale.is_finite() || scale == 0. {
                return Err(AllocationError::SingularCovariance);
            }
            for x in &mut residual {
                *x = *x / scale;
            }
            views.push(residual);
        }
        let v_f64: Vec<Vec<_>> = views
            .iter()
            .map(|row| row.iter().map(|x| x.val()).collect())
            .collect();

        // Damped Newton on log Σ pᵢ exp(λ′vᵢ) with zero target.
        let mut lam_f64 = vec![0.0_f64; k];
        if k > 0 {
            let mut logits = vec![0.0_f64; n];
            let mut p_f64 = vec![0.0_f64; n];
            let mut mu = vec![0.0_f64; k];
            let mut h_raw = vec![vec![0.0_f64; k]; k];
            let mut h_reg = vec![vec![0.0_f64; k]; k];
            let mut rhs = vec![0.0_f64; k];
            let mut trial_lam = vec![0.0_f64; k];

            let eval_dual_state = |lam_vec: &[f64],
                                   logits_buf: &mut [f64],
                                   p_buf: &mut [f64],
                                   mu_buf: &mut [f64]|
             -> Option<(f64, f64)> {
                logits_buf.fill(0.0);
                for i in 0..n {
                    let mut s_val = 0.0_f64;
                    for j in 0..k {
                        s_val += lam_vec[j] * v_f64[j][i];
                    }
                    if !s_val.is_finite() {
                        return None;
                    }
                    logits_buf[i] = s_val;
                }
                let mx = logits_buf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0_f64;
                for i in 0..n {
                    let wi = p0_f64[i] * (logits_buf[i] - mx).exp();
                    p_buf[i] = wi;
                    z += wi;
                }
                if !z.is_finite() || z <= 0.0 {
                    return None;
                }
                for x in p_buf.iter_mut() {
                    *x /= z;
                }
                let mut residual = 0_f64;
                for j in 0..k {
                    let mut m_j = 0.0_f64;
                    let mut size = 0.;
                    for i in 0..n {
                        let term = p_buf[i] * v_f64[j][i];
                        m_j += term;
                        size += term.abs();
                    }
                    mu_buf[j] = m_j;
                    if size > 0. {
                        residual = residual.max(m_j.abs() / size);
                    }
                }
                let phi = mx + z.ln();
                phi.is_finite().then_some((phi, residual))
            };

            for _ in 0..128 {
                let Some((phi, residual)) =
                    eval_dual_state(&lam_f64, &mut logits, &mut p_f64, &mut mu)
                else {
                    return Err(AllocationError::InfeasibleBounds);
                };
                if residual <= 1e-12 {
                    break;
                }
                for row in &mut h_raw {
                    row.fill(0.0);
                }
                let mut trace_h = 0.0_f64;
                for a in 0..k {
                    for b in a..k {
                        let mut value = 0.0_f64;
                        for i in 0..n {
                            value += p_f64[i] * (v_f64[a][i] - mu[a]) * (v_f64[b][i] - mu[b]);
                        }
                        h_raw[a][b] = value;
                        h_raw[b][a] = value;
                    }
                    trace_h += h_raw[a][a];
                }
                for (slot, &value) in rhs.iter_mut().zip(&mu) {
                    *slot = -value;
                }
                let reg_scale = (trace_h / k as f64).max(1e-12);
                let mut chosen_step: Option<(Vec<f64>, f64)> = None;
                for mult in [0.0_f64, 1e-14, 1e-11, 1e-8, 1e-5, 1e-2] {
                    for a in 0..k {
                        h_reg[a].copy_from_slice(&h_raw[a]);
                        h_reg[a][a] += mult * reg_scale;
                    }
                    if let Ok(cand) = solve_linear_generic(&h_reg, &rhs) {
                        let g_dot_d: f64 = mu.iter().zip(&cand).map(|(gi, di)| gi * di).sum();
                        if g_dot_d.is_finite() && g_dot_d < 0.0 {
                            chosen_step = Some((cand, g_dot_d));
                            break;
                        }
                    }
                }
                let Some((step, g_dot_d)) = chosen_step else {
                    break;
                };
                let mut alpha = 1.0_f64;
                let mut accepted = false;
                for _ in 0..48 {
                    for j in 0..k {
                        trial_lam[j] = lam_f64[j] + alpha * step[j];
                    }
                    // Near the minimum the predicted descent can be smaller
                    // than one ulp. Still require the view error to fall.
                    let rounding = 16. * f64::EPSILON * (1. + phi.abs());
                    if let Some((trial_phi, trial_error)) =
                        eval_dual_state(&trial_lam, &mut logits, &mut p_f64, &mut mu)
                        && (trial_phi <= phi + 1e-4 * alpha * g_dot_d
                            || (trial_phi <= phi + rounding && trial_error < 0.5 * residual))
                    {
                        lam_f64.copy_from_slice(&trial_lam);
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }

            // Certify primal view feasibility / convergence before AD lift.
            let Some((_, residual)) = eval_dual_state(&lam_f64, &mut logits, &mut p_f64, &mut mu)
            else {
                return Err(AllocationError::InfeasibleBounds);
            };
            if residual > 1e-10 {
                return Err(AllocationError::InfeasibleBounds);
            }
        }

        // 2. Lift lambda* into T: Real via 2 full generic Newton-IFT steps so 1st- and 2nd-order
        //    derivatives are exact.
        let p0_sum_t = s.prior_probs.iter().copied().fold(T::zero(), |a, x| a + x);
        let p0_t: Vec<T> = s.prior_probs.iter().map(|&x| x / p0_sum_t).collect();
        let mut lam: Vec<T> = lam_f64.into_iter().map(T::from_f64).collect();
        let mut p = vec![T::zero(); n];
        let mut logits = vec![T::zero(); n];
        let mut mu = vec![T::zero(); k];
        let mut h = vec![vec![T::zero(); k]; k];
        let mut rhs = vec![T::zero(); k];

        let eval_posterior_t = |lam_vec: &[T],
                                logits_buf: &mut [T],
                                p_buf: &mut [T]|
         -> Result<(f64, T), AllocationError> {
            logits_buf.fill(T::zero());
            for i in 0..n {
                for j in 0..k {
                    logits_buf[i] += lam_vec[j] * views[j][i];
                }
            }
            let mx = logits_buf
                .iter()
                .map(|x| x.val())
                .fold(f64::NEG_INFINITY, f64::max);
            if !mx.is_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            let mut z = T::zero();
            for i in 0..n {
                p_buf[i] = p0_t[i] * (logits_buf[i] - mx).exp();
                z += p_buf[i];
            }
            if !z.all_lanes_finite() || z.val() <= 0.0 {
                return Err(AllocationError::SingularCovariance);
            }
            for x in p_buf.iter_mut() {
                *x /= z;
            }
            Ok((mx, z))
        };

        if k > 0 {
            for _ in 0..2 {
                let _ = eval_posterior_t(&lam, &mut logits, &mut p)?;
                mu.fill(T::zero());
                for j in 0..k {
                    for i in 0..n {
                        mu[j] += p[i] * views[j][i];
                    }
                }
                for row in &mut h {
                    row.fill(T::zero());
                }
                for a in 0..k {
                    for b in a..k {
                        let mut value = T::zero();
                        for i in 0..n {
                            value += p[i] * (views[a][i] - mu[a]) * (views[b][i] - mu[b]);
                        }
                        h[a][b] = value;
                        h[b][a] = value;
                    }
                }
                for (slot, &value) in rhs.iter_mut().zip(&mu) {
                    *slot = -value;
                }
                let step = solve_linear_generic(&h, &rhs)?;
                for j in 0..k {
                    lam[j] += step[j];
                }
            }
        }
        let (mx, z) = eval_posterior_t(&lam, &mut logits, &mut p)?;

        // A common origin keeps deterministic scenarios exactly singular.
        let origin = &s.scenario_returns[0];
        let m = origin.len();
        let mut mean = vec![T::zero(); m];
        let mut centered = Vec::with_capacity(n);
        for (row, &prob) in s.scenario_returns.iter().zip(&p) {
            let offset: Vec<_> = row.iter().zip(origin).map(|(&x, &base)| x - base).collect();
            for (avg, &x) in mean.iter_mut().zip(&offset) {
                *avg += prob * x;
            }
            centered.push(offset);
        }
        let mut cov = vec![vec![T::zero(); m]; m];
        for (row, &prob) in centered.iter_mut().zip(&p) {
            for (x, &avg) in row.iter_mut().zip(&mean) {
                *x -= avg;
            }
            for a in 0..m {
                for b in a..m {
                    cov[a][b] += prob * row[a] * row[b];
                    cov[b][a] = cov[a][b];
                }
            }
        }
        for (avg, &base) in mean.iter_mut().zip(origin) {
            *avg += base;
        }
        let (mut weights, vol) = solve_exposures(&cov, &mean, 1.)?;
        for (w, sd) in weights.iter_mut().zip(vol) {
            *w = (*w / sd) / s.risk_aversion;
        }

        let ln_z = z.ln();
        let mut kl = T::zero();
        let mut en_log = T::zero();
        for i in 0..n {
            let log_ratio = (logits[i] - mx) - ln_z;
            let log_p = p0_t[i].ln() + log_ratio;
            // The first-order changes in the probabilities sum to zero.
            kl += crate::market_risk_backtest::deviance_term(p[i], p0_t[i], p[i] - p0_t[i]);
            en_log -= p[i] * log_p;
        }
        let en = en_log.exp();

        if p.iter().any(|x| !x.all_lanes_finite())
            || mean.iter().any(|x| !x.all_lanes_finite())
            || cov.iter().flatten().any(|x| !x.all_lanes_finite())
            || weights.iter().any(|x| !x.all_lanes_finite())
            || !kl.all_lanes_finite()
            || !en.all_lanes_finite()
        {
            return Err(AllocationError::SingularCovariance);
        }

        Ok(EntropyPoolingResult {
            posterior_probs: p,
            posterior_mean: mean,
            posterior_covariance: cov,
            weights,
            kl_divergence: kl,
            effective_num_scenarios: en,
        })
    })
}

pub fn entropy_pooling_posterior<T: Real>(s: &EntropyPoolingSpec<T>) -> EntropyPoolingResult<T> {
    try_entropy_pooling_posterior(s).expect("invalid entropy pooling inputs")
}

/// Input specification for the Meucci (2008, *Risk* 21(9), *"Fully Flexible Views: Theory
/// and Practice"*) & Satchell & Scowcroft (2000) relative-entropy (Kullback–Leibler)
/// posterior view pooling and mean-variance allocation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeucciEntropyPoolingAllocationSpec<T: Real> {
    /// Prior expected excess return $\mu_1$ of asset 1 (e.g., $0.065$).
    pub prior_mean_asset1_mu1: T,
    /// Prior expected excess return $\mu_2$ of asset 2 (e.g., $0.050$).
    pub prior_mean_asset2_mu2: T,
    /// Prior variance $\sigma_1^2$ of asset 1 (e.g., $0.040$).
    pub prior_variance_asset1_v1: T,
    /// Prior variance $\sigma_2^2$ of asset 2 (e.g., $0.030$).
    pub prior_variance_asset2_v2: T,
    /// Prior correlation $\rho_{12} \in (-1, 1)$ between assets 1 and 2 (e.g., $0.35$).
    pub prior_correlation_rho12: T,
    /// Relative-return view target $v_{\text{view}}$ on spread $R_1 - R_2$ (e.g., $0.032$).
    pub spread_view_target_v: T,
    /// View variance $\tau_{\text{view}}^2 > 0$ on spread $R_1 - R_2$ (e.g., $0.022$).
    pub spread_view_variance_tau2: T,
    /// Investor confidence $c_{\text{view}} \in (0, 1)$ in the entropy-pooled posterior (e.g., $0.65$).
    pub view_confidence_c: T,
}

/// Analytics returned by [`evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeucciEntropyPoolingViewAnalytics<T: Real> {
    /// Confidence-pooled posterior expected excess return $\mu_{1,c}$ of asset 1.
    pub posterior_mean_asset1: T,
    /// Confidence-pooled posterior expected excess return $\mu_{2,c}$ of asset 2.
    pub posterior_mean_asset2: T,
    /// Kullback–Leibler relative entropy $\mathcal{D}_{\text{KL}}(f_{\text{KL}} \parallel f_0)$ of the full-confidence view.
    pub relative_entropy_kl_divergence: T,
    /// Posterior squared Sharpe ratio $\mu_c^\top \Sigma_c^{-1} \mu_c$ under the entropy-pooled distribution.
    pub posterior_squared_sharpe_ratio: T,
}

// The spread and fully invested minimum-variance portfolio are uncorrelated.
// This basis avoids inverting a nearly singular posterior covariance matrix.
struct SpreadBasis<T> {
    variance: T,
    gmv_weight: T,
    gmv_variance: T,
}

fn spread_basis<T: Real>(v1: T, v2: T, rho: T) -> SpreadBasis<T> {
    let v1 = positive_input(v1);
    let v2 = positive_input(v2);
    let rho = input(rho, rho.val().abs() < 1.);
    let s1 = v1.sqrt();
    let s2 = v2.sqrt();
    let gap = (v1 - v2) / (s1 + s2);
    let offset = s1 * s2 * (T::one() - rho);
    let variance = gap * gap + offset * 2.;
    SpreadBasis {
        variance,
        gmv_weight: (offset - s2 * gap) / variance,
        gmv_variance: mul_ratio(v1 * (T::one() - rho), v2, variance) * (rho + 1.),
    }
}

/// Meucci (2008), opinion pooling. Mix the full-confidence Gaussian
/// spread view with the prior. The posterior covariance includes dispersion
/// between the two conditional means. KL is for full confidence.
pub fn evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation<T: Real>(
    spec: &MeucciEntropyPoolingAllocationSpec<T>,
) -> MeucciEntropyPoolingViewAnalytics<T> {
    let prior = spread_basis(
        spec.prior_variance_asset1_v1,
        spec.prior_variance_asset2_v2,
        spec.prior_correlation_rho12,
    );
    let w = prior.gmv_weight;
    let v = prior.variance;
    let mu1 = spec.prior_mean_asset1_mu1;
    let mu2 = spec.prior_mean_asset2_mu2;
    let spread = mu1 - mu2;
    let target = spec.spread_view_target_v;
    let shift = target - spread;
    let tau2 = positive_input(spec.spread_view_variance_tau2);
    let c = input(
        spec.view_confidence_c,
        (0.0..=1.0).contains(&spec.view_confidence_c.val()),
    );
    let other = T::one() - c;
    let pooled_mean = other * spread + c * target;
    let pooled_var = other * v + c * tau2 + other * c * shift * shift;
    let gmv_mean = mu2 + w * spread;
    let sr2 = mul_ratio(gmv_mean, gmv_mean, prior.gmv_variance)
        + mul_ratio(pooled_mean, pooled_mean, pooled_var);

    let gap = (tau2 - v) / v;
    let variance_kl = if gap.val().abs() < 0.001 {
        // gap − log(1+gap) begins at second order.
        gap * gap
            * (2..=8).rev().fold(T::zero(), |sum, i| {
                T::from_f64(1. / f64::from(i)) - gap * sum
            })
    } else {
        gap - ql_math::scaled_math::log_ratio(tau2, v)
    };
    MeucciEntropyPoolingViewAnalytics {
        posterior_mean_asset1: mu1 + c * (T::one() - w) * shift,
        posterior_mean_asset2: mu2 - c * w * shift,
        relative_entropy_kl_divergence: (variance_kl + mul_ratio(shift, shift, v)) * 0.5,
        posterior_squared_sharpe_ratio: sr2,
    }
}

/// Input specification for the Garlappi, Uppal & Wang (2007, *Review of Financial Studies*
/// 20(1), *"Portfolio Selection with Parameter and Model Uncertainty: A Multi-Prior Approach"*)
/// ambiguity-averse $\varepsilon$-contaminated max-min expected return portfolio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiUppalWangMultiPriorPortfolioSpec<T: Real> {
    /// Sample expected excess return $\hat{\mu}_1$ of asset 1 (e.g., $0.085$).
    pub sample_mean_asset1_mu1: T,
    /// Sample expected excess return $\hat{\mu}_2$ of asset 2 (e.g., $0.050$).
    pub sample_mean_asset2_mu2: T,
    /// Return variance $\sigma_1^2$ of asset 1 (e.g., $0.048$).
    pub variance_asset1_v1: T,
    /// Return variance $\sigma_2^2$ of asset 2 (e.g., $0.026$).
    pub variance_asset2_v2: T,
    /// Return correlation $\rho_{12} \in (-1, 1)$ between assets 1 and 2 (e.g., $0.25$).
    pub correlation_rho12: T,
    /// Relative risk aversion $\gamma > 0$ (e.g., $3.0$).
    pub risk_aversion_gamma: T,
    /// Elliptical Knightian ambiguity radius $\varepsilon > 0$ around sample means (e.g., $0.42$).
    pub ambiguity_radius_epsilon: T,
    /// Sample estimation length $T_{\text{obs}} > 0$ (e.g., $60.0$).
    pub estimation_sample_size_t: T,
}

/// Analytics returned by [`evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiUppalWangMultiPriorPortfolioAnalytics<T: Real> {
    /// Garlappi–Uppal–Wang shrinkage weight $\phi_{\text{GUW}}(\varepsilon) \in (0, 1)$ toward the GMV portfolio.
    pub gmv_ambiguity_shrinkage_weight: T,
    /// Ambiguity-robust optimal weight $w_1^*(\varepsilon)$ on asset 1.
    pub ambiguity_robust_weight_asset1: T,
    /// Worst-case expected excess return $\min_{\mu \in \mathcal{U}(\varepsilon)} w^{*\top}\mu$ under the multi-prior set.
    pub worst_case_expected_return: T,
    /// Max-min ambiguity-adjusted certainty-equivalent utility.
    pub max_min_certainty_equivalent: T,
}

/// Maximize μ′w − √(ε/T) σ(w) − γ σ(w)²/2 at unit budget. The ambiguity
/// penalty depends on the volatility at the optimum. The scalar root is
/// the retained fraction of the ordinary Markowitz tilt away from GMV.
pub fn evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio<T: Real>(
    spec: &GarlappiUppalWangMultiPriorPortfolioSpec<T>,
) -> GarlappiUppalWangMultiPriorPortfolioAnalytics<T> {
    let basis = spread_basis(
        spec.variance_asset1_v1,
        spec.variance_asset2_v2,
        spec.correlation_rho12,
    );
    let delta = spec.sample_mean_asset1_mu1 - spec.sample_mean_asset2_mu2;
    let gamma = positive_input(spec.risk_aversion_gamma);
    let k = nonnegative_input(spec.ambiguity_radius_epsilon).sqrt()
        / positive_input(spec.estimation_sample_size_t).sqrt();
    let a = gamma * basis.gmv_variance.sqrt();
    let b = delta / basis.variance.sqrt();
    let norm = |x: T| hypot(a, b * x);
    // h = γ σ(w). Stationarity gives x + k x/h = 1.
    let x = if k.val() == 0. {
        T::one()
    } else {
        ql_math::brent_solve_ad_analytic(
            |x| (x - T::one()) + k * (x / norm(x)),
            |root| {
                let h = norm(T::from_f64(root));
                let adjustment = (k / h) * (a / h) * (a / h);
                let ratio = b.val() / h.val();
                (
                    adjustment + 1.,
                    -3. * adjustment.val() * (root * ratio) * ratio,
                )
            },
            0.,
            1.,
            0.,
            160,
        )
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let w = basis.gmv_weight + mul_ratio(x, delta / gamma, basis.variance);
    let h = norm(x);
    let sigma = h / gamma;
    let worst = spec.sample_mean_asset2_mu2 + w * delta - k * sigma;
    GarlappiUppalWangMultiPriorPortfolioAnalytics {
        gmv_ambiguity_shrinkage_weight: k / (k + h),
        ambiguity_robust_weight_asset1: w,
        worst_case_expected_return: worst,
        max_min_certainty_equivalent: worst - h * sigma * 0.5,
    }
}

/// Input specification for the Jorion (1986, *Journal of Financial and
/// Quantitative Analysis* 21(3), 279–292, "Bayes-Stein Estimation for Portfolio
/// Analysis") Empirical Bayes Grand-Mean Shrinkage Portfolio Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionBayesSteinPortfolioSpec<T: Real> {
    /// Number of risky assets in the portfolio $N > 2$.
    pub asset_count_n: T,
    /// Historical return sample length $T > N + 2$.
    pub sample_length_t: T,
    /// Sample mean excess return of focal asset $i$, $\bar{y}_i$.
    pub focal_asset_sample_mean_yi: T,
    /// Sample minimum-variance portfolio grand mean $\bar{y}_0$.
    pub min_variance_grand_mean_y0: T,
    /// Mahalanobis dispersion Q using the already scaled covariance in the shrinkage rule.
    pub mahalanobis_mean_dispersion_q: T,
}

/// Analytics returned by [`evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionBayesSteinPortfolioAnalytics<T: Real> {
    /// Prior precision hyperparameter $\hat{\lambda}_{\text{BS}} = (N + 2) / Q$.
    pub bayes_stein_prior_precision_lambda: T,
    /// Empirical Bayes shrinkage weight toward the minimum-variance grand mean $\hat{w}_{\text{BS}} \in (0, 1)$.
    pub grand_mean_shrinkage_weight_w: T,
    /// Bayes–Stein shrunk expected return for focal asset $i$, $\hat{\mu}_i^{\text{BS}}$ (in bps).
    pub bayes_stein_shrunk_expected_return_bps: T,
    /// Coefficient of Σ in the predictive covariance. The rank-one grand-mean term is separate.
    pub predictive_covariance_scale_factor: T,
}

/// Jorion (1986), as in Kan & Zhou (2007), equations (69)–(72).
/// The covariance normalization is already included in Q. The limit at
/// zero dispersion gives infinite prior precision and full shrinkage.
pub fn evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio<T: Real>(
    spec: &JorionBayesSteinPortfolioSpec<T>,
) -> JorionBayesSteinPortfolioAnalytics<T> {
    let n = positive_input(spec.asset_count_n);
    let t = input(
        spec.sample_length_t,
        spec.sample_length_t.val() > n.val() + 2.,
    );
    let q = nonnegative_input(spec.mahalanobis_mean_dispersion_q);
    let weight = T::one() / (T::one() + mul_ratio(t, q, n + 2.));
    let mean = (T::one() - weight) * spec.focal_asset_sample_mean_yi
        + weight * spec.min_variance_grand_mean_y0;
    JorionBayesSteinPortfolioAnalytics {
        bayes_stein_prior_precision_lambda: if q.val() == 0. {
            T::from_f64(f64::INFINITY)
        } else {
            (n + 2.) / q
        },
        grand_mean_shrinkage_weight_w: weight,
        bayes_stein_shrunk_expected_return_bps: mean * 10000.,
        predictive_covariance_scale_factor: T::one() + (T::one() - weight) / t,
    }
}

/// Specification for the Maccheroni, Marinacci & Ruffino (2013, *Econometrica*
/// 81(3), 1075–1113) variational ambiguity-averse mean-variance portfolio
/// model ("Alpha as Ambiguity").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T: Real> {
    /// Expected asset excess return $\mu_e$ (decimal, e.g., `0.072`).
    pub expected_excess_return: T,
    /// Physical return variance $\sigma^2$ (decimal, e.g., `0.036`).
    pub return_variance: T,
    /// Knightian model-ambiguity variance $\sigma_\theta^2$ of expected return prior (e.g., `0.014`).
    pub prior_mean_ambiguity_variance: T,
    /// Arrow–Pratt absolute risk aversion $\lambda_{\text{risk}}$ (e.g., `2.8`).
    pub risk_aversion_lambda: T,
    /// Smooth ambiguity aversion index $\lambda_{\text{amb}} > \lambda_{\text{risk}}$ (e.g., `6.4`).
    pub ambiguity_aversion_lambda: T,
}

/// Analytics returned by [`evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T: Real> {
    /// Classical Markowitz risky weight $w_{\text{Markowitz}} = \mu_e / (\lambda_{\text{risk}} \sigma^2)$.
    pub markowitz_risky_weight: T,
    /// Ambiguity-penalized effective variance $\sigma_{\text{eff}}^2 = \sigma^2 + (\lambda_{\text{amb}}/\lambda_{\text{risk}}) \sigma_\theta^2$.
    pub ambiguity_effective_variance: T,
    /// Optimal ambiguity-averse risky weight $w_{\text{MMR}} = \mu_e / (\lambda_{\text{risk}} \sigma^2 + \lambda_{\text{amb}} \sigma_\theta^2)$.
    pub optimal_ambiguity_weight: T,
    /// Ambiguity certainty-equivalent penalty in basis points.
    pub ambiguity_penalty_bps: T,
}

/// Smooth ambiguity penalty for uncertainty in the mean. At zero prior
/// dispersion this reduces to the ordinary Markowitz allocation.
pub fn evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio<T: Real>(
    spec: &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T>,
) -> MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T> {
    let mu = spec.expected_excess_return;
    let variance = positive_input(spec.return_variance);
    let ambiguity = nonnegative_input(spec.prior_mean_ambiguity_variance);
    let risk = positive_input(spec.risk_aversion_lambda);
    let aversion = nonnegative_input(spec.ambiguity_aversion_lambda);
    let penalty = aversion * ambiguity;
    let weight = mu / (risk * variance + penalty);
    MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics {
        markowitz_risky_weight: mu / (risk * variance),
        ambiguity_effective_variance: variance + penalty / risk,
        optimal_ambiguity_weight: weight,
        ambiguity_penalty_bps: penalty * weight * weight * 5000.,
    }
}

/// Specification for the Pástor & Stambaugh (2000, *Journal of Financial
/// Economics* 56(3), 335–381) Bayesian portfolio allocation engine under
/// prior uncertainty $\sigma_\alpha$ over asset-pricing model mispricing:
/// $$R_{i,t} = \alpha_i + \beta_i^\top F_t + \varepsilon_{i,t}, \quad \alpha \sim \mathcal{N}\!\left(0, \sigma_\alpha^2 \frac{1}{s^2} \Sigma_\varepsilon\right).$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughModelMispricingSpec<T: Real> {
    /// Sample OLS Jensen's alpha $\hat{\alpha}$ of non-benchmark test assets (e.g., `0.038`).
    pub sample_ols_alpha: T,
    /// Residual return volatility $\sigma_\varepsilon$ of test assets (e.g., `0.145`).
    pub residual_volatility: T,
    /// Prior mispricing uncertainty $\sigma_\alpha$ (0 = strict dogmatism in factor model, e.g., `0.022`).
    pub prior_mispricing_uncertainty: T,
    /// Historical sample length $T_{\text{years}}$ in years (e.g., `25.0`).
    pub sample_years: T,
    /// Benchmark factor squared Sharpe ratio $SR_F^2$ (e.g., `0.28`).
    pub benchmark_squared_sharpe: T,
    /// Investor relative risk aversion $\gamma$ (e.g., `3.2`).
    pub risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorStambaughModelMispricingAnalytics<T: Real> {
    /// Weight on the sample alpha, zero for a dogmatic prior.
    pub bayesian_alpha_shrinkage_weight: T,
    /// Posterior expected alpha $\tilde{\alpha} = \omega_\alpha \hat{\alpha}$.
    pub posterior_mispricing_alpha: T,
    /// Optimal active weight allocated to the non-benchmark test asset.
    pub optimal_active_test_asset_weight: T,
    /// Certainty-equivalent utility loss from dogmatic factor belief ($\sigma_\alpha = 0$) in bps.
    pub dogmatic_belief_ce_loss_bps: T,
}

// The two summaries supply standard errors. Choose a common return
// unit before squaring either of them.
fn mispricing_weight<T: Real>(prior: T, error: T) -> T {
    let unit = prior.val().max(error.val());
    let se = error / unit;
    crate::factor_and_shrinkage::alpha_shrinkage(prior / unit, se * se)
}

/// Normal alpha update for one hedged test asset. Treat the residual
/// variance as fixed. Future residual variance adds the posterior alpha
/// variance once. A dogmatic prior fixes the active exposure at zero.
pub fn evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation<T: Real>(
    spec: &PastorStambaughModelMispricingSpec<T>,
) -> PastorStambaughModelMispricingAnalytics<T> {
    let residual = positive_input(spec.residual_volatility);
    let prior = nonnegative_input(spec.prior_mispricing_uncertainty);
    let t = positive_input(spec.sample_years);
    let sr2 = nonnegative_input(spec.benchmark_squared_sharpe);
    let gamma = positive_input(spec.risk_aversion_gamma);
    let relative_variance = (sr2 + 1.) / t;
    let omega = mispricing_weight(prior, residual * relative_variance.sqrt());
    let alpha = omega * spec.sample_ols_alpha;
    let weight = (alpha / residual) / (gamma * (T::one() + omega * relative_variance)) / residual;
    PastorStambaughModelMispricingAnalytics {
        bayesian_alpha_shrinkage_weight: omega,
        posterior_mispricing_alpha: alpha,
        optimal_active_test_asset_weight: weight,
        dogmatic_belief_ce_loss_bps: alpha * weight * 5000.,
    }
}

/// Configuration for Stambaugh (1999) predictive regression small-sample bias
/// correction and Bayesian posterior asset allocation.
///
/// Reference: Stambaugh, R. F. (1999), "Predictive Regressions",
/// *Journal of Financial Economics* 54(3), 375–421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughPredictiveRegressionAllocationConfig<T: Real> {
    /// Naive OLS predictive slope estimate $\hat{\beta}_{\text{OLS}}$.
    pub ols_predictive_slope: T,
    /// Predictor autoregressive persistence $\rho_x \in (0, 1)$.
    pub predictor_persistence_rho: T,
    /// Negative covariance $\sigma_{uv} < 0$ between return innovations and predictor innovations.
    pub return_predictor_innovation_cov: T,
    /// Predictor innovation variance $\sigma_v^2 > 0$.
    pub predictor_innovation_variance: T,
    /// Historical estimation sample length $T_{\text{obs}}$ (e.g., months or quarters).
    pub sample_size_observations: T,
    /// Investor relative risk aversion $\gamma$.
    pub relative_risk_aversion: T,
}

impl Default for StambaughPredictiveRegressionAllocationConfig<f64> {
    fn default() -> Self {
        Self {
            ols_predictive_slope: 0.038,
            predictor_persistence_rho: 0.94,
            return_predictor_innovation_cov: -0.0018,
            predictor_innovation_variance: 0.0009,
            sample_size_observations: 240.0,
            relative_risk_aversion: 4.0,
        }
    }
}

/// Output report for [`evaluate_stambaugh_predictive_regression_bayesian_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StambaughPredictiveRegressionAllocationReport<T: Real> {
    /// First-order small-sample bias of the OLS slope.
    pub stambaugh_small_sample_bias: T,
    /// Bias-corrected predictive slope $\hat{\beta}_{\text{Stambaugh}} = \hat{\beta}_{\text{OLS}} - \text{Bias}$.
    pub bias_corrected_predictive_slope: T,
    /// Unavailable without a return forecast and return variance (`NaN`).
    pub naive_plugin_ols_equity_weight: T,
    /// Unavailable without the posterior predictive distribution (`NaN`).
    pub bayesian_posterior_equity_weight: T,
    /// Unavailable without predictive utilities (`NaN`).
    pub bayesian_shrinkage_utility_gain_bps: T,
    /// Unavailable without the multi-horizon predictive law (all `NaN`).
    pub horizon_bayesian_equity_weights: [T; 4],
}

/// Stambaugh (1999) slope bias using the first-order AR(1) bias
/// −(1+3ρ)/T. A corrected slope alone does not identify a predictive
/// allocation. The state, intercept and return variance are missing.
pub fn evaluate_stambaugh_predictive_regression_bayesian_allocation<T: Real>(
    cfg: &StambaughPredictiveRegressionAllocationConfig<T>,
) -> StambaughPredictiveRegressionAllocationReport<T> {
    let rho = input(
        cfg.predictor_persistence_rho,
        cfg.predictor_persistence_rho.val().abs() < 1.,
    );
    let variance = positive_input(cfg.predictor_innovation_variance);
    let n = positive_input(cfg.sample_size_observations);
    let bias = -mul_ratio(
        cfg.return_predictor_innovation_cov,
        (rho * 3. + 1.) / n,
        variance,
    );
    let unavailable = T::from_f64(f64::NAN);
    StambaughPredictiveRegressionAllocationReport {
        stambaugh_small_sample_bias: bias,
        bias_corrected_predictive_slope: cfg.ols_predictive_slope - bias,
        naive_plugin_ols_equity_weight: unavailable,
        bayesian_posterior_equity_weight: unavailable,
        bayesian_shrinkage_utility_gain_bps: unavailable,
        horizon_bayesian_equity_weights: [unavailable; 4],
    }
}

/// Configuration for the Pástor (2000) Bayesian portfolio selection with
/// asset pricing model priors and dogmatic prior mispricing uncertainty $\sigma_\alpha$.
///
/// Reference: Pástor, Ľ. (2000), *"Portfolio Selection and Asset Pricing Models"*,
/// *Journal of Finance* 55(1), 179–223.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorAssetPricingPriorAllocationConfig<T> {
    /// Sample OLS pricing error (alpha) $\hat{\alpha}$ of the non-benchmark asset.
    pub sample_alpha_estimate: T,
    /// Prior mispricing standard deviation $\sigma_\alpha \ge 0$ ($\sigma_\alpha = 0$ is dogmatic CAPM).
    pub prior_mispricing_std_sigma_alpha: T,
    /// Sample residual standard error of alpha $\sigma_{\hat{\alpha}} = \sigma_\varepsilon / \sqrt{T_{\text{obs}}}$.
    pub sample_alpha_std_error: T,
    /// Asset benchmark beta $\beta_i$.
    pub benchmark_beta: T,
    /// Benchmark expected excess return $\mu_B > 0$.
    pub benchmark_expected_excess_return: T,
}

/// Output report for the Pástor (2000) asset-pricing-prior Bayesian portfolio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorAssetPricingPriorAllocationReport<T> {
    /// Bayesian shrinkage weight on the sample alpha $s = \sigma_\alpha^2 / (\sigma_\alpha^2 + \sigma_{\hat{\alpha}}^2)$.
    pub alpha_shrinkage_intensity: T,
    /// Posterior expected alpha $\tilde{\alpha} = s \hat{\alpha}$.
    pub posterior_alpha: T,
    /// Zero at a dogmatic prior. Otherwise unavailable without residual risk and preferences (`NaN`).
    pub optimal_active_weight: T,
    /// Unavailable without benchmark variance and risk aversion (`NaN`).
    pub optimal_benchmark_weight: T,
}

/// Precision-weighted posterior alpha under a normal prior centered at
/// zero. A standard error for alpha does not supply the return variance.
pub fn evaluate_pastor_dogmatic_prior_model_mispricing_allocation<T: Real>(
    cfg: &PastorAssetPricingPriorAllocationConfig<T>,
) -> PastorAssetPricingPriorAllocationReport<T> {
    let prior = nonnegative_input(cfg.prior_mispricing_std_sigma_alpha);
    let error = positive_input(cfg.sample_alpha_std_error);
    let weight = mispricing_weight(prior, error);
    let unavailable = T::from_f64(f64::NAN);
    PastorAssetPricingPriorAllocationReport {
        alpha_shrinkage_intensity: weight,
        posterior_alpha: weight * cfg.sample_alpha_estimate,
        optimal_active_weight: if prior.val() == 0. {
            T::zero()
        } else {
            unavailable
        },
        optimal_benchmark_weight: unavailable,
    }
}

/// Configuration for the MacKinlay & Pástor (2000, *Review of Financial Studies*
/// 13(4), 883–916) missing risk factor covariance-mispricing portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacKinlayPastorMissingFactorSpec<S> {
    /// Benchmark factor excess return $\mu_f > 0$ (e.g. 0.068).
    pub benchmark_factor_excess_return: S,
    /// Asset residual mispricing alpha $\alpha_i$ (e.g. 0.022).
    pub asset_mispricing_alpha: S,
    /// Unobserved missing-factor Sharpe ratio squared $\theta_{\text{miss}}^2 > 0$ (e.g. 0.14).
    pub missing_factor_squared_sharpe: S,
    /// Residual idiosyncratic variance $\sigma_{\varepsilon}^2 > 0$ (e.g. 0.036).
    pub residual_idiosyncratic_variance: S,
    /// Historical sample length $T_{\text{obs}}$ (in years, e.g. 15.0).
    pub sample_history_years: S,
}

/// Output report for [`evaluate_mackinlay_pastor_missing_factor_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacKinlayPastorMissingFactorReport<S> {
    /// Unavailable without a cross-sectional model fit (`NaN`).
    pub missing_factor_shrinkage_weight: S,
    /// Unavailable without the fitted benchmark loading (`NaN`).
    pub filtered_expected_excess_return: S,
    /// Benchmark-hedged residual exposure per unit of risk tolerance.
    pub optimal_active_portfolio_weight: S,
    /// Unavailable without future portfolio moments (`NaN`).
    pub out_of_sample_sharpe_gain_bps: S,
}

/// Single-residual form of the MacKinlay & Pástor (2000) restriction.
/// The missing factor adds α²/θ² to residual variance. The compensated
/// active return after hedging the benchmark has expectation α.
pub fn evaluate_mackinlay_pastor_missing_factor_portfolio<S: Real>(
    cfg: &MacKinlayPastorMissingFactorSpec<S>,
) -> MacKinlayPastorMissingFactorReport<S> {
    let alpha = cfg.asset_mispricing_alpha;
    let theta = positive_input(cfg.missing_factor_squared_sharpe);
    let variance =
        positive_input(cfg.residual_idiosyncratic_variance) + mul_ratio(alpha, alpha, theta);
    let unavailable = S::from_f64(f64::NAN);
    MacKinlayPastorMissingFactorReport {
        missing_factor_shrinkage_weight: unavailable,
        filtered_expected_excess_return: unavailable,
        optimal_active_portfolio_weight: alpha / variance,
        out_of_sample_sharpe_gain_bps: unavailable,
    }
}

// ---------------------------------------------------------------------------
// Frost & Savarino (1986) — Empirical Bayes Joint Mean & Correlation Shrinkage
// ---------------------------------------------------------------------------

/// Specification for the Frost & Savarino (1986, *Journal of Financial and
/// Quantitative Analysis* 21(3), 293–305) empirical Bayes portfolio selection
/// model with joint mean, variance, and pairwise correlation shrinkage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrostSavarinoEmpiricalBayesSpec<S> {
    /// Asset sample mean excess return `mu_hat_i` (e.g. 0.095).
    pub sample_asset_mean: S,
    /// Cross-sectional grand mean excess return `mu_0` (e.g. 0.062).
    pub grand_mean_prior: S,
    /// Sample pairwise correlation `rho_hat_ij` (e.g. 0.58).
    pub sample_pairwise_correlation: S,
    /// Cross-sectional average correlation prior `rho_0` (e.g. 0.36).
    pub average_correlation_prior: S,
    /// Sample history length `T_obs` in months (e.g. 60.0).
    pub sample_months: S,
}

/// Output metrics for [`evaluate_frost_savarino_empirical_bayes_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrostSavarinoEmpiricalBayesMetrics<S> {
    /// Empirical Bayes shrunken expected excess return `mu_FS`.
    pub shrunken_expected_return: S,
    /// Empirical Bayes shrunken pairwise correlation `rho_FS`.
    pub shrunken_pairwise_correlation: S,
    /// Optimal Frost-Savarino active portfolio weight `w_FS`.
    pub empirical_bayes_portfolio_weight: S,
    /// Certainty-equivalent out-of-sample return improvement (bps/yr).
    pub certainty_equivalent_gain_bps: S,
}

/// A single sample mean and correlation cannot identify cross-sectional
/// dispersion or empirical Bayes intensities. When the sample and target
/// agree every intensity gives the same value. Other fields return `NaN`.
pub fn evaluate_frost_savarino_empirical_bayes_portfolio<S: Real>(
    spec: &FrostSavarinoEmpiricalBayesSpec<S>,
) -> FrostSavarinoEmpiricalBayesMetrics<S> {
    let unavailable = S::from_f64(f64::NAN);
    let common = |x: S, target: S| {
        if x.all_lanes_finite() && x.same_value_and_risk(&target) {
            x
        } else {
            unavailable
        }
    };
    FrostSavarinoEmpiricalBayesMetrics {
        shrunken_expected_return: common(spec.sample_asset_mean, spec.grand_mean_prior),
        shrunken_pairwise_correlation: common(
            spec.sample_pairwise_correlation,
            spec.average_correlation_prior,
        ),
        empirical_bayes_portfolio_weight: unavailable,
        certainty_equivalent_gain_bps: unavailable,
    }
}

// ---------------------------------------------------------------------------
// Kandel & Stambaugh (1996) — Bayesian Predictive-Regression Asset Allocation
// ---------------------------------------------------------------------------

/// Specification for the Kandel & Stambaugh (1996, *Journal of Finance* 51(2),
/// 385–424) Bayesian asset allocation model under weak statistical return
/// predictability (`R^2`) and parameter estimation uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KandelStambaughPredictiveAllocationSpec<S> {
    /// Sample predictive regression R-squared `R^2` (e.g. 0.024).
    pub predictive_regression_r_squared: S,
    /// Standardized predictor variable deviation `z_x = (x_T - bar_x) / sigma_x` (e.g. 1.35).
    pub standardized_predictor_deviation: S,
    /// Unconditional sample equity risk premium `mu_0` (e.g. 0.064).
    pub unconditional_equity_premium: S,
    /// Prior precision weight `w_prior` on no-predictability dogmatic prior in (0, 1) (e.g. 0.35).
    pub no_predictability_prior_weight: S,
    /// Investor relative risk aversion.
    pub relative_risk_aversion: S,
}

impl<S: Real> KandelStambaughPredictiveAllocationSpec<S> {
    /// Absolute fitted return deviation in sample return standard deviations.
    /// In a single-predictor regression R² is the squared sample correlation.
    pub fn fitted_signal_magnitude(&self) -> S {
        let r2 = self.predictive_regression_r_squared;
        let z = self.standardized_predictor_deviation;
        if (0.0..=1.0).contains(&r2.val()) && r2.all_lanes_finite() && z.all_lanes_finite() {
            r2.sqrt() * z.abs()
        } else {
            S::from_f64(f64::NAN)
        }
    }
}

/// Output metrics for [`evaluate_kandel_stambaugh_bayesian_predictive_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KandelStambaughPredictiveAllocationMetrics<S> {
    /// Posterior conditional expected equity excess return `E[r_{T+1} | x_T, D_T]`.
    pub posterior_conditional_expected_return: S,
    /// Optimal Bayesian equity allocation weight `w_KS`.
    pub optimal_bayesian_equity_weight: S,
    /// Allocation shift `w_KS(z_x) - w_uncond` induced by the predictor signal.
    pub predictor_induced_allocation_shift: S,
    /// Economic certainty-equivalent utility gain of conditioning on `x_T` (bps/yr).
    pub certainty_equivalent_predictability_bps: S,
}

/// A squared correlation omits the slope sign and return volatility.
/// Only the zero-signal mean or a dogmatic no-predictability restriction
/// is determined here. Other outputs return `NaN`. The absolute fitted
/// signal is [`KandelStambaughPredictiveAllocationSpec::fitted_signal_magnitude`].
pub fn evaluate_kandel_stambaugh_bayesian_predictive_allocation<S: Real>(
    spec: &KandelStambaughPredictiveAllocationSpec<S>,
) -> KandelStambaughPredictiveAllocationMetrics<S> {
    let unavailable = S::from_f64(f64::NAN);
    let dogmatic = spec.no_predictability_prior_weight.val() == 1.;
    let fixed = if dogmatic { S::zero() } else { unavailable };
    let r2 = spec.predictive_regression_r_squared;
    let z = spec.standardized_predictor_deviation;
    let no_signal = (0.0..=1.0).contains(&r2.val())
        && r2.all_lanes_finite()
        && z.all_lanes_finite()
        && (r2.val() == 0. || z.val() == 0.);
    KandelStambaughPredictiveAllocationMetrics {
        posterior_conditional_expected_return: if dogmatic || no_signal {
            spec.unconditional_equity_premium
        } else {
            unavailable
        },
        optimal_bayesian_equity_weight: unavailable,
        predictor_induced_allocation_shift: fixed,
        certainty_equivalent_predictability_bps: fixed,
    }
}

/// Input specification for [`evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation`].
///
/// Reference: Barberis, N. (2000), "Investing for the Long Run When Returns Are Predictable",
/// *Journal of Finance*, 55(1), 225–264.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarberisParameterUncertaintyAllocationSpec<S: Real> {
    /// Point-estimate expected excess equity return $\hat{\mu}_e > 0$.
    pub point_estimate_excess_return: S,
    /// Point-estimate single-period return variance $\hat{\sigma}_e^2 > 0$.
    pub point_estimate_return_variance: S,
    /// Predictor mean reversion. Zero selects the conditionally iid return model.
    pub predictability_mean_reversion_strength: S,
    /// Posterior parameter estimation variance $\sigma_{\theta}^2 > 0$ (inversely proportional to sample length).
    pub posterior_parameter_uncertainty_variance: S,
    /// Investor relative risk aversion.
    pub relative_risk_aversion: S,
    /// Investment horizon $T$ (years).
    pub investment_horizon_years: S,
}

/// Output metrics for [`evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarberisParameterUncertaintyAllocationMetrics<S: Real> {
    /// Fixed-parameter plug-in long-run equity weight (ignoring parameter uncertainty).
    pub plug_in_predictable_equity_weight: S,
    /// Bayesian predictive long-run equity weight (incorporating parameter uncertainty).
    pub bayesian_uncertainty_adjusted_weight: S,
    /// Plug-in weight minus the weight including parameter uncertainty.
    pub parameter_uncertainty_haircut: S,
    /// Effective per-period Bayesian predictive variance.
    pub effective_predictive_variance_per_year: S,
}

/// Mean-variance illustration of Barberis (2000), section II. For iid
/// annual returns conditional on a common unknown mean, T-year variance
/// equals Tσ² + T² Var(μ). With predictability, the mean reversion speed
/// alone omits the joint innovations, so that case returns `NaN`.
pub fn evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation<S: Real>(
    spec: &BarberisParameterUncertaintyAllocationSpec<S>,
) -> BarberisParameterUncertaintyAllocationMetrics<S> {
    let mu = spec.point_estimate_excess_return;
    let variance = input(
        spec.point_estimate_return_variance,
        spec.predictability_mean_reversion_strength.val() == 0.
            && spec.point_estimate_return_variance.val() > 0.,
    );
    let mean_var = nonnegative_input(spec.posterior_parameter_uncertainty_variance);
    let gamma = positive_input(spec.relative_risk_aversion);
    let years = positive_input(spec.investment_horizon_years);
    let added = years * mean_var;
    let predicted = variance + added;
    let plug_in = mu / (gamma * variance);
    BarberisParameterUncertaintyAllocationMetrics {
        plug_in_predictable_equity_weight: plug_in,
        bayesian_uncertainty_adjusted_weight: mu / (gamma * predicted),
        parameter_uncertainty_haircut: plug_in * (added / predicted),
        effective_predictive_variance_per_year: predicted,
    }
}
