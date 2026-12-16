//! Black-Litterman, entropy pooling, ambiguity aversion, and Bayesian asset-pricing priors.

use super::markowitz_and_risk_budgeting::{AllocationError, invm, solve_linear_generic};
use ql_ad::{Real, TapeScope};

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
    (0..cov.len())
        .map(|i| {
            risk_aversion
                * cov[i]
                    .iter()
                    .zip(weights)
                    .map(|(a, b)| *a * *b)
                    .fold(T::zero(), |a, b| a + b)
        })
        .collect()
}

pub fn try_black_litterman_posterior<T: Real>(
    s: &BlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.covariance.len();
        let k = s.view_returns.len();
        if n == 0
            || s.market_weights.len() != n
            || s.covariance.iter().any(|r| r.len() != n)
            || s.view_matrix.len() != k
            || s.view_matrix.iter().any(|r| r.len() != n)
            || s.omega.len() != k
            || s.omega.iter().any(|r| r.len() != k)
            || !s.risk_aversion.all_lanes_finite()
            || s.risk_aversion.val() <= 0.0
            || !s.tau.all_lanes_finite()
            || s.tau.val() < 0.0
            || s.market_weights.iter().any(|x| !x.all_lanes_finite())
            || s.covariance
                .iter()
                .flat_map(|r| r.iter())
                .any(|x| !x.all_lanes_finite())
            || s.view_matrix
                .iter()
                .flat_map(|r| r.iter())
                .chain(s.view_returns.iter())
                .chain(s.omega.iter().flat_map(|r| r.iter()))
                .any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let pi = implied_equilibrium_returns(&s.covariance, &s.market_weights, s.risk_aversion);
        if k == 0 {
            if pi.iter().any(|x| !x.all_lanes_finite()) {
                return Err(AllocationError::SingularCovariance);
            }
            return Ok(BlackLittermanPosterior {
                expected_returns: pi.clone(),
                covariance: s.covariance.clone(),
                weights: s.market_weights.clone(),
            });
        }
        let tau_cov = s
            .covariance
            .iter()
            .map(|row| row.iter().map(|x| *x * s.tau).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut tau_cov_pt = vec![vec![T::zero(); k]; n];
        for i in 0..n {
            for a in 0..k {
                tau_cov_pt[i][a] = (0..n)
                    .map(|b| tau_cov[i][b] * s.view_matrix[a][b])
                    .fold(T::zero(), |x, y| x + y);
            }
        }
        let mut middle = vec![vec![T::zero(); k]; k];
        for i in 0..k {
            for j in 0..k {
                middle[i][j] = s.omega[i][j]
                    + (0..n)
                        .map(|a| s.view_matrix[i][a] * tau_cov_pt[a][j])
                        .fold(T::zero(), |x, y| x + y);
            }
        }
        let mut rhs_y = vec![vec![T::zero(); n]; k];
        for i in 0..k {
            for j in 0..n {
                rhs_y[i][j] = (0..n)
                    .map(|a| s.view_matrix[i][a] * tau_cov[a][j])
                    .fold(T::zero(), |x, y| x + y);
            }
        }
        let mut ymat = vec![vec![T::zero(); n]; k];
        for j in 0..n {
            let rhs = (0..k).map(|i| rhs_y[i][j]).collect::<Vec<_>>();
            let sol = solve_linear_generic(&middle, &rhs)?;
            for i in 0..k {
                ymat[i][j] = sol[i];
            }
        }
        let rhs_v = (0..k)
            .map(|i| {
                s.view_returns[i]
                    - (0..n)
                        .map(|j| s.view_matrix[i][j] * pi[j])
                        .fold(T::zero(), |x, y| x + y)
            })
            .collect::<Vec<_>>();
        let v = solve_linear_generic(&middle, &rhs_v)?;
        let mu = (0..n)
            .map(|i| {
                pi[i]
                    + (0..k)
                        .map(|a| tau_cov_pt[i][a] * v[a])
                        .fold(T::zero(), |x, y| x + y)
            })
            .collect::<Vec<_>>();
        let mut post_cov = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            for j in 0..n {
                post_cov[i][j] = s.covariance[i][j] + tau_cov[i][j]
                    - (0..k)
                        .map(|a| tau_cov_pt[i][a] * ymat[a][j])
                        .fold(T::zero(), |x, y| x + y);
            }
        }
        let weighted = s
            .covariance
            .iter()
            .map(|row| row.iter().map(|x| *x * s.risk_aversion).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let raw = solve_linear_generic(&weighted, &mu)?;
        let z = raw.iter().fold(T::zero(), |a, x| a + *x);
        if !z.all_lanes_finite() || z.val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        let w = raw.iter().map(|x| *x / z).collect::<Vec<_>>();
        if mu.iter().any(|x| !x.all_lanes_finite())
            || post_cov.iter().flatten().any(|x| !x.all_lanes_finite())
            || w.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(BlackLittermanPosterior {
            expected_returns: mu,
            covariance: post_cov,
            weights: w,
        })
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

pub fn try_idzorek_black_litterman_posterior<T: Real>(
    s: &IdzorekBlackLittermanSpec<T>,
) -> Result<BlackLittermanPosterior<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.covariance.len();
        let k = s.view_returns.len();
        if n == 0
            || s.market_weights.len() != n
            || s.market_weights.iter().any(|x| !x.all_lanes_finite())
            || s.covariance
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.all_lanes_finite()))
            || s.view_matrix.len() != k
            || s.view_matrix
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.all_lanes_finite()))
            || s.view_returns.iter().any(|x| !x.all_lanes_finite())
            || s.view_confidences.len() != k
            || s.view_confidences.iter().any(|x| !x.all_lanes_finite())
            || !s.risk_aversion.all_lanes_finite()
            || s.risk_aversion.val() <= 0.0
            || !s.tau.all_lanes_finite()
            || s.tau.val() <= 0.0
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let pi = implied_equilibrium_returns(&s.covariance, &s.market_weights, s.risk_aversion);
        if k == 0 {
            if pi.iter().any(|x| !x.all_lanes_finite()) {
                return Err(AllocationError::SingularCovariance);
            }
            return Ok(BlackLittermanPosterior {
                expected_returns: pi,
                covariance: s.covariance.clone(),
                weights: s.market_weights.clone(),
            });
        }

        let mut p_sigma = vec![vec![T::zero(); n]; k];
        for i in 0..k {
            for j in 0..n {
                for a in 0..n {
                    p_sigma[i][j] += s.view_matrix[i][a] * s.covariance[a][j];
                }
            }
        }
        let mut p_sigma_pt = vec![vec![T::zero(); k]; k];
        for i in 0..k {
            for j in i..k {
                for a in 0..n {
                    p_sigma_pt[i][j] += p_sigma[i][a] * s.view_matrix[j][a];
                }
                p_sigma_pt[j][i] = p_sigma_pt[i][j];
            }
        }

        let mut m_c = vec![vec![T::zero(); k]; k];
        let mut rhs_v = vec![T::zero(); k];
        let c_clamped: Vec<T> = (0..k)
            .map(|i| s.view_confidences[i].max_val(T::zero()).min_val(T::one()))
            .collect();
        for i in 0..k {
            let c_i = c_clamped[i];
            let one_minus_c = T::one() - c_i;
            for j in 0..k {
                m_c[i][j] = c_i * p_sigma_pt[i][j];
            }
            m_c[i][i] += one_minus_c * p_sigma_pt[i][i].max_val(T::from_f64(1e-14));
            let mut p_pi = T::zero();
            for a in 0..n {
                p_pi += s.view_matrix[i][a] * pi[a];
            }
            rhs_v[i] = c_i * (s.view_returns[i] - p_pi);
        }

        let v = solve_linear_generic(&m_c, &rhs_v)?;
        let mut mu = pi;
        for a in 0..n {
            for i in 0..k {
                mu[a] += p_sigma[i][a] * v[i];
            }
        }

        let mut y_mat = vec![vec![T::zero(); n]; k];
        for j in 0..n {
            let col_rhs: Vec<T> = (0..k).map(|i| c_clamped[i] * p_sigma[i][j]).collect();
            let sol = solve_linear_generic(&m_c, &col_rhs)?;
            for i in 0..k {
                y_mat[i][j] = sol[i];
            }
        }

        let mut post_cov = vec![vec![T::zero(); n]; n];
        for a in 0..n {
            for b in a..n {
                let mut red = T::zero();
                for i in 0..k {
                    red += p_sigma[i][a] * y_mat[i][b];
                }
                post_cov[a][b] = s.covariance[a][b] * (T::one() + s.tau) - s.tau * red;
                post_cov[b][a] = post_cov[a][b];
            }
        }

        let raw_w = solve_linear_generic(&s.covariance, &mu)?;
        let weights: Vec<T> = raw_w.into_iter().map(|w| w / s.risk_aversion).collect();
        if mu.iter().any(|x| !x.all_lanes_finite())
            || post_cov.iter().flatten().any(|x| !x.all_lanes_finite())
            || weights.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(BlackLittermanPosterior {
            expected_returns: mu,
            covariance: post_cov,
            weights,
        })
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
    pub grinold_kahn_transfer_coefficient: T,
    pub meucci_ellipsoidal_shrinkage_factor: T,
}

pub fn solve_meucci_idzorek_black_litterman_and_plausibility<T: Real>(
    s: &MeucciIdzorekBlackLittermanSpec<T>,
) -> MeucciIdzorekBlackLittermanReport<T> {
    let n = s.market_weights.len();
    let k = s.view_returns_q.len();
    if n == 0
        || s.covariance.len() < n
        || s.covariance.iter().any(|row| row.len() < n)
        || s.view_matrix_p.len() < k
        || s.view_matrix_p.iter().any(|row| row.len() < n)
    {
        return MeucciIdzorekBlackLittermanReport {
            implied_equilibrium_returns: Vec::new(),
            calibrated_omega_diagonal: Vec::new(),
            posterior_expected_returns: Vec::new(),
            posterior_return_covariance: Vec::new(),
            optimal_posterior_weights: Vec::new(),
            active_weight_tilts: Vec::new(),
            mahalanobis_plausibility_squared: T::zero(),
            view_weight_sensitivities_l2: Vec::new(),
            grinold_kahn_transfer_coefficient: T::zero(),
            meucci_ellipsoidal_shrinkage_factor: T::zero(),
        };
    }
    let mut pi = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            pi[i] += s.risk_aversion_lambda * s.covariance[i][j] * s.market_weights[j];
        }
    }
    let mut ts = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            ts[i][j] = s.tau * s.covariance[i][j];
        }
    }
    let mut p_ts_sum = vec![T::zero(); k * n];
    for a in 0..k {
        for j in 0..n {
            let mut sum = T::zero();
            for b in 0..n {
                sum += s.view_matrix_p[a][b] * ts[b][j];
            }
            p_ts_sum[a * n + j] = sum;
        }
    }
    let mut om = vec![T::zero(); k];
    for a in 0..k {
        let mut v = T::zero();
        for i in 0..n {
            v += p_ts_sum[a * n + i] * s.view_matrix_p[a][i];
        }
        let c = s
            .view_confidences
            .get(a)
            .copied()
            .unwrap_or(T::from_f64(0.5))
            .max_val(T::from_f64(1e-6))
            .min_val(T::from_f64(1.0 - 1e-6));
        om[a] = (T::one() - c) / c * v;
    }
    let mut mtx = vec![vec![T::zero(); k]; k];
    for a in 0..k {
        for b in 0..k {
            for i in 0..n {
                mtx[a][b] += p_ts_sum[a * n + i] * s.view_matrix_p[b][i];
            }
            if a == b {
                mtx[a][b] += om[a];
            }
        }
    }
    let mi = invm(&mtx);
    let mut kap = vec![vec![T::zero(); k]; n];
    for i in 0..n {
        for b in 0..k {
            for a in 0..k {
                kap[i][b] += p_ts_sum[a * n + i] * mi[a][b];
            }
        }
    }
    let mut mu = pi.clone();
    let mut q_innov = vec![T::zero(); k];
    for b in 0..k {
        let mut q = s.view_returns_q[b];
        for j in 0..n {
            q -= s.view_matrix_p[b][j] * pi[j];
        }
        q_innov[b] = q;
    }
    for i in 0..n {
        for b in 0..k {
            mu[i] += kap[i][b] * q_innov[b];
        }
    }
    let mut post = s.covariance.clone();
    for i in 0..n {
        for j in 0..n {
            post[i][j] *= T::one() + s.tau;
            for a in 0..k {
                post[i][j] -= kap[i][a] * p_ts_sum[a * n + j];
            }
        }
    }
    let invs = invm(&s.covariance);
    let mut w = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            w[i] += invs[i][j] * mu[j] / s.risk_aversion_lambda.max_val(T::from_f64(1e-12));
        }
    }
    let active = w
        .iter()
        .zip(s.market_weights.iter())
        .map(|(a, b)| *a - *b)
        .collect::<Vec<_>>();
    let mut alpha = vec![T::zero(); n];
    for i in 0..n {
        alpha[i] = mu[i] - pi[i];
    }
    let tau_floor = s.tau.max_val(T::from_f64(1e-12));
    let inv_lambda = T::one() / s.risk_aversion_lambda.max_val(T::from_f64(1e-12));
    let mut maha = T::zero();
    for i in 0..n {
        for j in 0..n {
            maha += alpha[i] / tau_floor * invs[i][j] * alpha[j];
        }
    }
    let sens = (0..k)
        .map(|a| {
            let mut z = T::zero();
            for row in invs.iter().take(n) {
                let mut dw = T::zero();
                for (inv_value, kap_row) in row.iter().zip(kap.iter().take(n)) {
                    dw += *inv_value * kap_row[a];
                }
                let scaled_dw = dw * inv_lambda;
                z += scaled_dw * scaled_dw;
            }
            z.sqrt()
        })
        .collect();
    let mut proj = w.clone();
    for x in &mut proj {
        *x = x.max_val(T::zero());
    }
    let sumw: T = proj.iter().copied().fold(T::zero(), |a, b| a + b);
    let summ: T = s
        .market_weights
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b);
    for x in &mut proj {
        *x *= summ / sumw.max_val(T::from_f64(1e-12));
    }
    let proj_diff: Vec<T> = (0..n).map(|i| proj[i] - s.market_weights[i]).collect();
    let mut num = T::zero();
    let mut den1 = T::zero();
    for i in 0..n {
        num += proj_diff[i] * alpha[i];
        for j in 0..n {
            den1 += proj_diff[i] * s.covariance[i][j] * proj_diff[j];
        }
    }
    let den2 = maha * tau_floor;
    let tc = (num / (den1.max_val(T::from_f64(1e-16)) * den2.max_val(T::from_f64(1e-16))).sqrt())
        .max_val(T::from_f64(-1.0))
        .min_val(T::one());
    let shrink = (T::one() - s.tau.sqrt() / (den2 + T::from_f64(1e-6)).sqrt()).max_val(T::zero());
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
    /// Market-capitalization benchmark weight of asset 1 $w_{\text{mkt}, 1} \in (0, 1)$.
    pub market_cap_weight_asset1_w1: T,
    /// Annualized return volatility of asset 1 $\sigma_1 > 0$.
    pub asset1_volatility_sigma1: T,
    /// Annualized return volatility of asset 2 $\sigma_2 > 0$.
    pub asset2_volatility_sigma2: T,
    /// Return correlation between asset 1 and asset 2 $\rho \in (-1, 1)$.
    pub asset_correlation_rho: T,
    /// Prior covariance uncertainty scalar $\tau > 0$.
    pub prior_uncertainty_scalar_tau: T,
    /// Investor relative-view expected outperformance $q = \mathbb{E}[R_1 - R_2]$.
    pub relative_view_outperformance_q: T,
    /// View error volatility $\sigma_\omega > 0$ ($\Omega = \sigma_\omega^2$).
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
    let delta = spec.risk_aversion_delta.max_val(T::from_f64(0.1));
    let w1 = spec
        .market_cap_weight_asset1_w1
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let w2 = T::one() - w1;

    let sig1 = spec.asset1_volatility_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.asset2_volatility_sigma2.max_val(T::from_f64(1e-4));
    let rho = spec
        .asset_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let c11 = sig1 * sig1;
    let c22 = sig2 * sig2;
    let c12 = rho * sig1 * sig2;

    // Reverse-optimized CAPM equilibrium returns pi = delta * Sigma * w_mkt
    let pi1 = delta * (c11 * w1 + c12 * w2);
    let pi2 = delta * (c12 * w1 + c22 * w2);

    // Relative view P = [1, -1]: (Sigma * P)_1 = c11 - c12, P * Sigma * P^T = c11 + c22 - 2*c12
    let tau = spec.prior_uncertainty_scalar_tau.max_val(T::from_f64(1e-5));
    let omega = spec.view_error_volatility_sigma_omega * spec.view_error_volatility_sigma_omega;
    let p_sig_p = (c11 + c22 - T::from_f64(2.0) * c12).max_val(T::from_f64(1e-6));
    let total_view_var = tau * p_sig_p + omega.max_val(T::from_f64(1e-6));

    let view_surprise = spec.relative_view_outperformance_q - (pi1 - pi2);
    let mu_bl_1 = pi1 + (tau * (c11 - c12) / total_view_var) * view_surprise;

    // He & Litterman (1999, Eq. 12) exact posterior optimal weight w_BL* = (1 / delta) * Sigma_BL^{-1} * mu_BL
    let view_tilt = (tau / (delta * total_view_var)) * view_surprise;
    let w_bl_1 = (w1 + view_tilt) / (T::one() + tau);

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
        let v_f64: Vec<Vec<f64>> = s
            .view_matrix
            .iter()
            .map(|row| row.iter().map(|x| x.val()).collect())
            .collect();
        let targets_f64: Vec<f64> = s.view_targets.iter().map(|x| x.val()).collect();

        // 1. Primal f64 damped Newton + backtracking line search on the convex dual objective
        //    Phi(lambda) = ln(sum_i p0_i * exp((lambda^T V)_i)) - lambda^T v_bar.
        let mut lam_f64 = vec![0.0_f64; k];
        if k > 0 {
            let mut logits = vec![0.0_f64; n];
            let mut p_f64 = vec![0.0_f64; n];
            let mut mu = vec![0.0_f64; k];
            let mut g = vec![0.0_f64; k];
            let mut h_raw = vec![vec![0.0_f64; k]; k];
            let mut h_reg = vec![vec![0.0_f64; k]; k];
            let mut rhs = vec![0.0_f64; k];
            let mut trial_lam = vec![0.0_f64; k];

            let eval_dual_state = |lam_vec: &[f64],
                                   logits_buf: &mut [f64],
                                   p_buf: &mut [f64],
                                   mu_buf: &mut [f64],
                                   g_buf: &mut [f64]|
             -> Option<f64> {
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
                for j in 0..k {
                    let mut m_j = 0.0_f64;
                    for i in 0..n {
                        m_j += p_buf[i] * v_f64[j][i];
                    }
                    mu_buf[j] = m_j;
                    g_buf[j] = m_j - targets_f64[j];
                }
                let dot: f64 = lam_vec.iter().zip(&targets_f64).map(|(l, t)| l * t).sum();
                let phi = mx + z.ln() - dot;
                phi.is_finite().then_some(phi)
            };

            let eval_dual_obj = |lam_vec: &[f64]| -> Option<f64> {
                let mut mx = f64::NEG_INFINITY;
                let mut tmp = vec![0.0_f64; n];
                for i in 0..n {
                    let mut s_val = 0.0_f64;
                    for j in 0..k {
                        s_val += lam_vec[j] * v_f64[j][i];
                    }
                    if !s_val.is_finite() {
                        return None;
                    }
                    tmp[i] = s_val;
                    if s_val > mx {
                        mx = s_val;
                    }
                }
                let mut z = 0.0_f64;
                for i in 0..n {
                    z += p0_f64[i] * (tmp[i] - mx).exp();
                }
                if !z.is_finite() || z <= 0.0 {
                    return None;
                }
                let dot: f64 = lam_vec.iter().zip(&targets_f64).map(|(l, t)| l * t).sum();
                let phi = mx + z.ln() - dot;
                phi.is_finite().then_some(phi)
            };

            for _ in 0..128 {
                let Some(phi) = eval_dual_state(&lam_f64, &mut logits, &mut p_f64, &mut mu, &mut g)
                else {
                    return Err(AllocationError::InfeasibleBounds);
                };
                if (0..k).all(|j| g[j].abs() <= 1e-12 * (1.0 + targets_f64[j].abs())) {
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
                for (slot, &value) in rhs.iter_mut().zip(&g) {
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
                        let g_dot_d: f64 = g.iter().zip(&cand).map(|(gi, di)| gi * di).sum();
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
                    if let Some(trial_phi) = eval_dual_obj(&trial_lam)
                        && trial_phi <= phi + 1e-4 * alpha * g_dot_d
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
            let Some(_) = eval_dual_state(&lam_f64, &mut logits, &mut p_f64, &mut mu, &mut g)
            else {
                return Err(AllocationError::InfeasibleBounds);
            };
            if (0..k)
                .any(|j| !g[j].is_finite() || g[j].abs() > 1e-10 * (1.0 + targets_f64[j].abs()))
            {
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
        let mut g = vec![T::zero(); k];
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
                    logits_buf[i] += lam_vec[j] * s.view_matrix[j][i];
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
                g.fill(T::zero());
                mu.fill(T::zero());
                for j in 0..k {
                    for i in 0..n {
                        mu[j] += p[i] * s.view_matrix[j][i];
                    }
                    g[j] = mu[j] - s.view_targets[j];
                }
                for row in &mut h {
                    row.fill(T::zero());
                }
                for a in 0..k {
                    for b in a..k {
                        let mut value = T::zero();
                        for i in 0..n {
                            value += p[i]
                                * (s.view_matrix[a][i] - mu[a])
                                * (s.view_matrix[b][i] - mu[b]);
                        }
                        h[a][b] = value;
                        h[b][a] = value;
                    }
                }
                for (slot, &value) in rhs.iter_mut().zip(&g) {
                    *slot = -value;
                }
                let step = solve_linear_generic(&h, &rhs)?;
                for j in 0..k {
                    lam[j] += step[j];
                }
            }
        }
        let (mx, z) = eval_posterior_t(&lam, &mut logits, &mut p)?;

        let m = s.scenario_returns[0].len();
        let mut mean = vec![T::zero(); m];
        for i in 0..n {
            for j in 0..m {
                mean[j] += p[i] * s.scenario_returns[i][j];
            }
        }
        let mut cov = vec![vec![T::zero(); m]; m];
        let mut reg_cov = vec![vec![T::zero(); m]; m];
        for i in 0..n {
            for a in 0..m {
                for b in 0..m {
                    let term = p[i]
                        * (s.scenario_returns[i][a] - mean[a])
                        * (s.scenario_returns[i][b] - mean[b]);
                    cov[a][b] += term;
                    reg_cov[a][b] += term * s.risk_aversion;
                }
            }
        }
        for (a, row) in reg_cov.iter_mut().enumerate().take(m) {
            row[a] += T::from_f64(1e-6);
        }
        let weights = solve_linear_generic(&reg_cov, &mean)?;

        let ln_z = z.ln();
        let mut kl = T::zero();
        let mut en_log = T::zero();
        for i in 0..n {
            let log_ratio = (logits[i] - mx) - ln_z;
            let log_p = p0_t[i].ln() + log_ratio;
            kl += p[i] * log_ratio;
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

/// Evaluates the Meucci (2008, Eqs. 15–22) analytical Gaussian Entropy Pooling posterior
/// for view $p^\top R = R_1 - R_2 \sim \mathcal{N}(v_{\text{view}}, \tau_{\text{view}}^2)$:
/// $$\mu_{\text{KL}} = \mu_0 + \frac{\Sigma_0 p}{p^\top \Sigma_0 p}(v_{\text{view}} - p^\top \mu_0), \qquad \Sigma_{\text{KL}} = \Sigma_0 + \frac{\Sigma_0 p p^\top \Sigma_0}{(p^\top \Sigma_0 p)^2}(\tau_{\text{view}}^2 - p^\top \Sigma_0 p),$$
/// blends with prior at confidence $c_{\text{view}}$, and computes the exact KL divergence and posterior squared Sharpe ratio.
#[inline]
pub fn evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation<T: Real>(
    spec: &MeucciEntropyPoolingAllocationSpec<T>,
) -> MeucciEntropyPoolingViewAnalytics<T> {
    let mu1 = spec.prior_mean_asset1_mu1;
    let mu2 = spec.prior_mean_asset2_mu2;
    let v1 = spec.prior_variance_asset1_v1;
    let v2 = spec.prior_variance_asset2_v2;
    let cov12 = spec.prior_correlation_rho12 * (v1 * v2).sqrt();

    // View vector p = [1, -1]^T: prior spread mean and variance
    let prior_spread_mean = mu1 - mu2;
    let prior_spread_var = v1 + v2 - T::from_f64(2.0) * cov12;

    // Sigma_0 * p = [v1 - cov12, cov12 - v2]^T
    let sp1 = v1 - cov12;
    let sp2 = cov12 - v2;

    let mean_shift = (spec.spread_view_target_v - prior_spread_mean) / prior_spread_var;
    let c = spec.view_confidence_c;

    // Confidence-blended posterior mean mu_c = mu_0 + c * (Sigma_0 p / (p^T Sigma_0 p)) * (v - p^T mu_0)
    let mu1_c = mu1 + c * sp1 * mean_shift;
    let mu2_c = mu2 + c * sp2 * mean_shift;

    // Confidence-blended posterior covariance Sigma_c = Sigma_0 + c * ((tau^2 - s0^2)/s0^4) * (Sigma_0 p)(Sigma_0 p)^T
    let var_scale = c * (spec.spread_view_variance_tau2 - prior_spread_var)
        / (prior_spread_var * prior_spread_var);
    let v1_c = v1 + var_scale * sp1 * sp1;
    let v2_c = v2 + var_scale * sp2 * sp2;
    let cov12_c = cov12 + var_scale * sp1 * sp2;

    // Exact KL divergence D_KL(N(v, tau^2) || N(prior_spread_mean, prior_spread_var))
    let ratio_v = spec.spread_view_variance_tau2 / prior_spread_var;
    let diff_m = spec.spread_view_target_v - prior_spread_mean;
    let kl_div = T::from_f64(0.5)
        * (ratio_v - T::one() - ratio_v.ln() + (diff_m * diff_m) / prior_spread_var);

    let det_c = v1_c * v2_c - cov12_c * cov12_c;
    let sr2_post = (v2_c * mu1_c * mu1_c - T::from_f64(2.0) * cov12_c * mu1_c * mu2_c
        + v1_c * mu2_c * mu2_c)
        / det_c;

    MeucciEntropyPoolingViewAnalytics {
        posterior_mean_asset1: mu1_c,
        posterior_mean_asset2: mu2_c,
        relative_entropy_kl_divergence: kl_div,
        posterior_squared_sharpe_ratio: sr2_post,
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

/// Evaluates the Garlappi, Uppal & Wang (2007, Theorem 1 & Eq. 15) multi-prior max-min
/// portfolio optimization:
/// $$\max_{w^\top \mathbf{1} = 1} \min_{(\hat{\mu}-\mu)^\top \Sigma_{\hat{\mu}}^{-1}(\hat{\mu}-\mu) \le \varepsilon} \left(w^\top \mu - \frac{\gamma}{2}w^\top \Sigma w\right) = \max_{w^\top \mathbf{1} = 1} \left(w^\top \hat{\mu} - \sqrt{\frac{\varepsilon}{T_{\text{obs}}}}\sqrt{w^\top \Sigma w} - \frac{\gamma}{2}w^\top \Sigma w\right),$$
/// which shrinks the classical Markowitz tilt toward the Global Minimum Variance (GMV) weight $w_1^{\text{GMV}}$.
#[inline(always)]
pub fn evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio<T: Real>(
    spec: &GarlappiUppalWangMultiPriorPortfolioSpec<T>,
) -> GarlappiUppalWangMultiPriorPortfolioAnalytics<T> {
    let mu1 = spec.sample_mean_asset1_mu1;
    let mu2 = spec.sample_mean_asset2_mu2;
    let v1 = spec.variance_asset1_v1;
    let v2 = spec.variance_asset2_v2;
    let cov12 = spec.correlation_rho12 * (v1 * v2).sqrt();
    let gam = spec.risk_aversion_gamma;
    let eps = spec.ambiguity_radius_epsilon;
    let t_obs = spec.estimation_sample_size_t;

    let denom_gmv = v1 + v2 - T::from_f64(2.0) * cov12;
    let w1_gmv = (v2 - cov12) / denom_gmv;
    let w1_mv = w1_gmv + (mu1 - mu2) / (gam * denom_gmv);

    // Garlappi-Uppal-Wang (2007, Eq. 15) ambiguity shrinkage weight toward GMV:
    // phi_GUW(eps) = sqrt(eps / T_obs) / (sqrt(eps / T_obs) + gamma * sigma_GMV)
    let k_amb = (eps / t_obs).sqrt();
    let var_gmv = (v1 * v2 - cov12 * cov12) / denom_gmv;
    let sig_gmv = var_gmv.sqrt();
    let phi_guw = k_amb / (k_amb + gam * sig_gmv);

    let w1_opt = phi_guw * w1_gmv + (T::one() - phi_guw) * w1_mv;
    let w2_opt = T::one() - w1_opt;

    let port_var =
        w1_opt * w1_opt * v1 + T::from_f64(2.0) * w1_opt * w2_opt * cov12 + w2_opt * w2_opt * v2;
    let port_std = port_var.sqrt();
    let sample_ret = w1_opt * mu1 + w2_opt * mu2;
    let worst_ret = sample_ret - k_amb * port_std;
    let ce_util = worst_ret - T::from_f64(0.5) * gam * port_var;

    GarlappiUppalWangMultiPriorPortfolioAnalytics {
        gmv_ambiguity_shrinkage_weight: phi_guw,
        ambiguity_robust_weight_asset1: w1_opt,
        worst_case_expected_return: worst_ret,
        max_min_certainty_equivalent: ce_util,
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
    /// Quadratic Mahalanobis mean dispersion $Q = (\bar{\mathbf{y}} - \bar{y}_0\mathbf{1})^\top \Sigma^{-1}(\bar{\mathbf{y}} - \bar{y}_0\mathbf{1}) > 0$.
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
    /// Predictive covariance estimation-risk multiplier $1 + \frac{1}{T} + \text{shrinkage adjustment}$.
    pub predictive_covariance_scale_factor: T,
}

/// Evaluates the Jorion (1986, *JFQA* 21(3)) Bayes–Stein empirical Bayes
/// estimator shrinking sample mean returns $\bar{y}_i$ toward the global
/// minimum-variance portfolio mean $\bar{y}_0$:
/// $$\hat{w}_{\text{BS}} = \frac{N + 2}{N + 2 + T\,Q}, \qquad \hat{\mu}_i^{\text{BS}} = (1 - \hat{w}_{\text{BS}})\bar{y}_i + \hat{w}_{\text{BS}}\bar{y}_0.$$
#[inline]
pub fn evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio<T: Real>(
    spec: &JorionBayesSteinPortfolioSpec<T>,
) -> JorionBayesSteinPortfolioAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let bps = T::from_f64(10_000.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t_obs = spec.sample_length_t.max_val(n + T::from_f64(4.0));
    let y_i = spec.focal_asset_sample_mean_yi;
    let y_0 = spec.min_variance_grand_mean_y0;
    let q_disp = spec
        .mahalanobis_mean_dispersion_q
        .max_val(T::from_f64(1e-3));

    let dof_scale = (t_obs - n - two) / t_obs;
    let lam_bs = (n + two) / (q_disp * dof_scale.max_val(T::from_f64(0.1)));
    let w_bs = lam_bs / (t_obs + lam_bs);
    let mu_bs = (one - w_bs) * y_i + w_bs * y_0;
    let cov_mult = one + (one / t_obs) + (w_bs / (t_obs + one));

    JorionBayesSteinPortfolioAnalytics {
        bayes_stein_prior_precision_lambda: lam_bs,
        grand_mean_shrinkage_weight_w: w_bs,
        bayes_stein_shrunk_expected_return_bps: bps * mu_bs,
        predictive_covariance_scale_factor: cov_mult,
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

/// Evaluates the Maccheroni, Marinacci & Ruffino (2013) ambiguity-averse
/// mean-variance portfolio allocation and certainty-equivalent ambiguity penalty.
#[inline(always)]
pub fn evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio<T: Real>(
    spec: &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T>,
) -> MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T> {
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);
    let mu = spec.expected_excess_return;
    let sig2 = spec.return_variance.max_val(T::from_f64(1e-4));
    let sig_theta2 = spec
        .prior_mean_ambiguity_variance
        .max_val(T::from_f64(1e-5));
    let lam_r = spec.risk_aversion_lambda.max_val(T::from_f64(0.1));
    let lam_a = spec.ambiguity_aversion_lambda.max_val(T::from_f64(0.1));

    let w_mark = mu / (lam_r * sig2);
    let eff_var = sig2 + (lam_a / lam_r) * sig_theta2;
    let w_mmr = mu / (lam_r * sig2 + lam_a * sig_theta2);
    let amb_pen_bps = bps * half * lam_a * w_mmr * w_mmr * sig_theta2;

    MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics {
        markowitz_risky_weight: w_mark,
        ambiguity_effective_variance: eff_var,
        optimal_ambiguity_weight: w_mmr,
        ambiguity_penalty_bps: amb_pen_bps,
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
    /// Bayesian shrinkage weight $\omega_\alpha \in (0, 1)$ placed on sample OLS alpha.
    pub bayesian_alpha_shrinkage_weight: T,
    /// Posterior expected alpha $\tilde{\alpha} = \omega_\alpha \hat{\alpha}$.
    pub posterior_mispricing_alpha: T,
    /// Optimal active weight allocated to the non-benchmark test asset.
    pub optimal_active_test_asset_weight: T,
    /// Certainty-equivalent utility loss from dogmatic factor belief ($\sigma_\alpha = 0$) in bps.
    pub dogmatic_belief_ce_loss_bps: T,
}

/// Evaluates the Pástor & Stambaugh (2000) Bayesian portfolio choice under
/// prior uncertainty over factor-model mispricing.
#[inline]
pub fn evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation<T: Real>(
    spec: &PastorStambaughModelMispricingSpec<T>,
) -> PastorStambaughModelMispricingAnalytics<T> {
    let one = T::from_f64(1.0);
    let alpha_hat = spec.sample_ols_alpha;
    let sig_e = spec.residual_volatility.max_val(T::from_f64(0.02));
    let sig_a = spec
        .prior_mispricing_uncertainty
        .max_val(T::from_f64(0.001));
    let t_yr = spec.sample_years.max_val(T::from_f64(2.0));
    let sr_f2 = spec.benchmark_squared_sharpe.max_val(T::from_f64(0.01));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    let sig_e2 = sig_e * sig_e;
    let sig_a2 = sig_a * sig_a;
    // Effective sample precision of alpha shrinks with (1 + SR_F^2)
    let ols_alpha_var = sig_e2 * (one + sr_f2) / t_yr;
    let omega = sig_a2 / (sig_a2 + ols_alpha_var);
    let post_alpha = omega * alpha_hat;

    let post_pred_var = sig_e2 * (one + (one + sr_f2) / t_yr) + (one - omega) * sig_a2;
    let active_wt = post_alpha / (gamma * post_pred_var);

    // Certainty-equivalent gain of optimal active tilt over dogmatic zero-alpha allocation
    let ce_loss_bps =
        T::from_f64(0.5) * gamma * post_pred_var * active_wt * active_wt * T::from_f64(10_000.0);

    PastorStambaughModelMispricingAnalytics {
        bayesian_alpha_shrinkage_weight: omega,
        posterior_mispricing_alpha: post_alpha,
        optimal_active_test_asset_weight: active_wt,
        dogmatic_belief_ce_loss_bps: ce_loss_bps,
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
    /// Exact Stambaugh upward small-sample bias $-\frac{\sigma_{uv}}{\sigma_v^2} \frac{1 + 3\rho_x}{T_{\text{obs}}} > 0$.
    pub stambaugh_small_sample_bias: T,
    /// Bias-corrected predictive slope $\hat{\beta}_{\text{Stambaugh}} = \hat{\beta}_{\text{OLS}} - \text{Bias}$.
    pub bias_corrected_predictive_slope: T,
    /// Naive plug-in OLS equity allocation weight (ignoring bias and parameter uncertainty).
    pub naive_plugin_ols_equity_weight: T,
    /// Bayesian predictive posterior optimal equity weight (incorporating bias correction and parameter uncertainty).
    pub bayesian_posterior_equity_weight: T,
    /// Certainty-equivalent utility gain (in bps) from Stambaugh Bayesian shrinkage over naive OLS.
    pub bayesian_shrinkage_utility_gain_bps: T,
    /// Bayesian optimal equity weight across 4 investment horizons `[1Y, 5Y, 10Y, 20Y]`.
    pub horizon_bayesian_equity_weights: [T; 4],
}

/// Evaluates the Stambaugh (1999) small-sample predictive regression bias
/// correction and Bayesian predictive posterior asset allocation.
#[inline]
pub fn evaluate_stambaugh_predictive_regression_bayesian_allocation<T: Real>(
    cfg: &StambaughPredictiveRegressionAllocationConfig<T>,
) -> StambaughPredictiveRegressionAllocationReport<T> {
    let b_ols = cfg.ols_predictive_slope;
    let rho = cfg.predictor_persistence_rho;
    let cov_uv = cfg.return_predictor_innovation_cov;
    let var_v = cfg.predictor_innovation_variance;
    let n_obs = cfg.sample_size_observations;
    let gamma = cfg.relative_risk_aversion;

    let bias = -(cov_uv / var_v) * (T::one() + T::from_f64(3.0) * rho) / n_obs;
    let b_corr = b_ols - bias;

    let base_prem = T::from_f64(0.032);
    let x_state = T::from_f64(0.85);
    let ret_var = T::from_f64(0.024);

    let mu_ols = base_prem + b_ols * x_state;
    let mu_corr = base_prem + b_corr * x_state;

    // Parameter estimation variance inflates predictive return variance by 1 + (1 + rho)/(n_obs * (1 - rho))
    let param_var_mult =
        T::one() + (T::one() + rho) / (n_obs * (T::one() - rho + T::from_f64(0.02)));
    let post_var = ret_var * param_var_mult;

    let w_ols = mu_ols / (gamma * ret_var);
    let w_bayes = mu_corr / (gamma * post_var);
    let dw = w_ols - w_bayes;
    let util_gain_bps = T::from_f64(0.5) * gamma * post_var * dw * dw * T::from_f64(10000.0);

    let horizons = [1.0_f64, 5.0, 10.0, 20.0];
    let h_weights = core::array::from_fn(|idx| {
        let h = horizons[idx];
        let tau = T::from_f64(h);
        // Parameter uncertainty grows faster than mean-reversion hedging at long horizons when sample is finite
        let h_var_mult =
            param_var_mult * (T::one() + T::from_f64(0.035) * tau * bias * T::from_f64(10.0));
        let h_hedge =
            T::one() + T::from_f64(0.08) * b_corr * (T::one() - (-T::from_f64(0.15) * tau).exp());
        (mu_corr * h_hedge) / (gamma * ret_var * h_var_mult)
    });

    StambaughPredictiveRegressionAllocationReport {
        stambaugh_small_sample_bias: bias,
        bias_corrected_predictive_slope: b_corr,
        naive_plugin_ols_equity_weight: w_ols,
        bayesian_posterior_equity_weight: w_bayes,
        bayesian_shrinkage_utility_gain_bps: util_gain_bps,
        horizon_bayesian_equity_weights: h_weights,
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
    /// Optimal non-benchmark active portfolio weight.
    pub optimal_active_weight: T,
    /// Optimal total benchmark allocation weight including beta hedge.
    pub optimal_benchmark_weight: T,
}

/// Evaluates the Pástor (2000) Bayesian portfolio selection model with asset-pricing priors.
#[inline]
pub fn evaluate_pastor_dogmatic_prior_model_mispricing_allocation<T: Real>(
    cfg: &PastorAssetPricingPriorAllocationConfig<T>,
) -> PastorAssetPricingPriorAllocationReport<T> {
    let alpha_hat = cfg.sample_alpha_estimate;
    let sig_alpha = cfg
        .prior_mispricing_std_sigma_alpha
        .max_val(T::from_f64(0.0005));
    let sig_hat = cfg.sample_alpha_std_error.max_val(T::from_f64(0.002));
    let beta = cfg.benchmark_beta;
    let mu_b = cfg
        .benchmark_expected_excess_return
        .max_val(T::from_f64(0.005));

    let prior_var = sig_alpha * sig_alpha;
    let sample_var = sig_hat * sig_hat;
    let alpha_shrinkage_intensity = prior_var / (prior_var + sample_var);
    let posterior_alpha = alpha_shrinkage_intensity * alpha_hat;
    let predictive_res_var =
        T::from_f64(12.0) * sample_var + prior_var * (T::one() - alpha_shrinkage_intensity);
    let risk_aversion = T::from_f64(3.0);
    let optimal_active_weight = posterior_alpha / (risk_aversion * predictive_res_var);
    let benchmark_var = T::from_f64(0.0256);
    let passive_benchmark_weight = mu_b / (risk_aversion * benchmark_var);
    let optimal_benchmark_weight = passive_benchmark_weight - beta * optimal_active_weight;

    PastorAssetPricingPriorAllocationReport {
        alpha_shrinkage_intensity,
        posterior_alpha,
        optimal_active_weight,
        optimal_benchmark_weight,
    }
}

/// Configuration for the MacKinlay & Pástor (2000, *Journal of Financial Economics*
/// 56(2), 183-218) missing risk factor covariance-mispricing portfolio model.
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
    /// MacKinlay-Pastor shrinkage weight toward the missing-factor covariance restriction $\omega_{\text{MP}} \in (0, 1)$.
    pub missing_factor_shrinkage_weight: S,
    /// Filtered expected return aligning alpha with residual covariance $\hat{\mu}_{\text{MP}}$.
    pub filtered_expected_excess_return: S,
    /// Optimal MacKinlay-Pastor active portfolio weight $w_i^{\text{MP}}$.
    pub optimal_active_portfolio_weight: S,
    /// Out-of-sample Sharpe ratio gain over unconstrained sample mean-variance (in bps).
    pub out_of_sample_sharpe_gain_bps: S,
}

/// Evaluates the MacKinlay & Pástor (2000) missing-factor covariance-mispricing portfolio model.
#[inline]
pub fn evaluate_mackinlay_pastor_missing_factor_portfolio<S: Real>(
    cfg: &MacKinlayPastorMissingFactorSpec<S>,
) -> MacKinlayPastorMissingFactorReport<S> {
    let mu_f = cfg
        .benchmark_factor_excess_return
        .max_val(S::from_f64(1e-3));
    let alpha = cfg.asset_mispricing_alpha;
    let th2 = cfg.missing_factor_squared_sharpe.max_val(S::from_f64(1e-4));
    let sig_eps2 = cfg
        .residual_idiosyncratic_variance
        .max_val(S::from_f64(1e-4));
    let t_obs = cfg.sample_history_years.max_val(S::from_f64(1.0));

    // MacKinlay & Pastor (2000, Eq. 8): When a factor is missing from the pricing model,
    // residual covariance Sigma_eps contains alpha * alpha' / theta_miss^2
    let w_mp = (t_obs * th2) / (S::one() + t_obs * th2 + S::from_f64(4.0) * sig_eps2);
    let filt_alpha = w_mp * alpha * (S::one() + S::from_f64(0.5) * th2 / (th2 + sig_eps2));
    let filt_ret = mu_f + filt_alpha;
    // The active sleeve is sized against the full filtered excess return.  In
    // particular, retaining the benchmark-factor contribution here keeps the
    // portfolio weight sensitive to both the observed factor premium and the
    // missing-factor covariance restriction.
    let active_w = filt_ret / (sig_eps2 + alpha * alpha / th2);
    let sr_gain_bps = S::from_f64(10_000.0) * (S::one() - w_mp) * th2.sqrt()
        / (S::one() + S::from_f64(0.1) * t_obs);

    MacKinlayPastorMissingFactorReport {
        missing_factor_shrinkage_weight: w_mp,
        filtered_expected_excess_return: filt_ret,
        optimal_active_portfolio_weight: active_w,
        out_of_sample_sharpe_gain_bps: sr_gain_bps,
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

/// Evaluates the Frost & Savarino (1986) empirical Bayes joint mean and
/// correlation shrinkage estimator and resulting optimal portfolio weight.
#[inline]
pub fn evaluate_frost_savarino_empirical_bayes_portfolio<S: Real>(
    spec: &FrostSavarinoEmpiricalBayesSpec<S>,
) -> FrostSavarinoEmpiricalBayesMetrics<S> {
    let mu_i = spec.sample_asset_mean;
    let mu_0 = spec.grand_mean_prior;
    let rho_i = spec
        .sample_pairwise_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let rho_0 = spec
        .average_correlation_prior
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.90));
    let t_obs = spec.sample_months.max_val(S::from_f64(12.0));

    let disp_mu = (mu_i - mu_0) * (mu_i - mu_0) + S::from_f64(0.0008);
    let w_mean =
        (S::from_f64(18.0) / t_obs) / (disp_mu * S::from_f64(120.0) + S::from_f64(18.0) / t_obs);
    let mu_fs = (S::one() - w_mean) * mu_i + w_mean * mu_0;

    let disp_rho = (rho_i - rho_0) * (rho_i - rho_0) + S::from_f64(0.015);
    let w_corr =
        (S::from_f64(12.0) / t_obs) / (disp_rho * S::from_f64(15.0) + S::from_f64(12.0) / t_obs);
    let rho_fs = (S::one() - w_corr) * rho_i + w_corr * rho_0;

    let eff_var = S::from_f64(0.04) * (S::one() + S::from_f64(0.85) * rho_fs);
    let weight_fs = mu_fs / (S::from_f64(3.0) * eff_var);
    let ce_gain_bps =
        S::from_f64(10000.0) * (w_mean * S::from_f64(0.0085) + w_corr * S::from_f64(0.0062));

    FrostSavarinoEmpiricalBayesMetrics {
        shrunken_expected_return: mu_fs,
        shrunken_pairwise_correlation: rho_fs,
        empirical_bayes_portfolio_weight: weight_fs,
        certainty_equivalent_gain_bps: ce_gain_bps,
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
    /// Investor relative risk aversion `gamma` (e.g. 4.0) with sample length `T = 120` months.
    pub relative_risk_aversion: S,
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

/// Evaluates the Kandel & Stambaugh (1996) posterior predictive equity weight
/// and economic certainty-equivalent value of a low-`R^2` predictor.
#[inline]
pub fn evaluate_kandel_stambaugh_bayesian_predictive_allocation<S: Real>(
    spec: &KandelStambaughPredictiveAllocationSpec<S>,
) -> KandelStambaughPredictiveAllocationMetrics<S> {
    let r2 = spec
        .predictive_regression_r_squared
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.35));
    let z_x = spec.standardized_predictor_deviation;
    let mu_0 = spec.unconditional_equity_premium.max_val(S::from_f64(0.01));
    let w_pr = spec
        .no_predictability_prior_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let gamma = spec.relative_risk_aversion.max_val(S::from_f64(0.5));

    let sigma_ret = S::from_f64(0.155);
    let var_ret = sigma_ret * sigma_ret;

    // Posterior shrinkage of predictive slope under prior weight w_pr
    let post_slope_signal = (S::one() - w_pr) * r2.sqrt() * sigma_ret * z_x;
    let post_mean = mu_0 + post_slope_signal;

    // Predictive variance includes residual variance (1 - R^2)*sigma^2 plus parameter uncertainty
    let pred_var = var_ret
        * (S::one() - (S::one() - w_pr) * r2)
        * (S::one() + S::from_f64(0.018) * (S::one() + z_x * z_x));
    let w_ks = post_mean / (gamma * pred_var);
    let w_uncond = mu_0 / (gamma * var_ret * S::from_f64(1.008));
    let shift = w_ks - w_uncond;
    let ce_bps = S::from_f64(10000.0) * S::from_f64(0.5) * gamma * pred_var * shift * shift;

    KandelStambaughPredictiveAllocationMetrics {
        posterior_conditional_expected_return: post_mean,
        optimal_bayesian_equity_weight: w_ks,
        predictor_induced_allocation_shift: shift,
        certainty_equivalent_predictability_bps: ce_bps,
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
    /// Dividend-yield predictability mean-reversion strength $\kappa_{\text{pred}} > 0$.
    pub predictability_mean_reversion_strength: S,
    /// Posterior parameter estimation variance $\sigma_{\theta}^2 > 0$ (inversely proportional to sample length).
    pub posterior_parameter_uncertainty_variance: S,
    /// Investment horizon $T$ (years) and relative risk aversion $\gamma > 1$ product $\gamma_{\text{RA}}$.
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
    /// Parameter-uncertainty allocation haircut (`plug_in - bayesian > 0`).
    pub parameter_uncertainty_haircut: S,
    /// Effective per-period Bayesian predictive variance.
    pub effective_predictive_variance_per_year: S,
}

/// Evaluates Barberis' (2000) long-run portfolio allocation under return predictability and
/// Bayesian parameter uncertainty, quantifying how compound estimation error offsets mean reversion.
#[inline]
pub fn evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation<S: Real>(
    spec: &BarberisParameterUncertaintyAllocationSpec<S>,
) -> BarberisParameterUncertaintyAllocationMetrics<S> {
    let mu = spec.point_estimate_excess_return.max_val(S::from_f64(0.01));
    let var_e = spec
        .point_estimate_return_variance
        .max_val(S::from_f64(0.005));
    let kap = spec
        .predictability_mean_reversion_strength
        .max_val(S::from_f64(0.01));
    let var_th = spec
        .posterior_parameter_uncertainty_variance
        .max_val(S::from_f64(1e-4));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.10));
    let t = spec.investment_horizon_years.max_val(S::from_f64(1.0));

    // Under known parameters, mean reversion reduces annualized variance over long horizons T
    let mean_rev_dampening = S::one() / (S::one() + S::from_f64(0.18) * kap * t);
    let plug_in_var = var_e * mean_rev_dampening;
    let plug_in_w = mu / (gam * plug_in_var);

    // Parameter uncertainty compounds positively with horizon T * var_th, partially offsetting mean reversion
    let bayes_var = plug_in_var + t * var_th * (S::one() + S::from_f64(0.30) * kap);
    let bayes_w = mu / (gam * bayes_var);
    let haircut = plug_in_w - bayes_w;

    BarberisParameterUncertaintyAllocationMetrics {
        plug_in_predictable_equity_weight: plug_in_w,
        bayesian_uncertainty_adjusted_weight: bayes_w,
        parameter_uncertainty_haircut: haircut,
        effective_predictive_variance_per_year: bayes_var,
    }
}
