//! Dynamic conditional correlation GARCH analytics.
//!
//! This module implements the two-stage DCC-GARCH(1,1) recursion of Engle
//! (2002).  A constant mean is removed from each return series, univariate
//! GARCH variances are updated, and the standardized residuals drive a
//! positive-diagonal dynamic correlation matrix.

use ql_ad::Real;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct DccGarchSpec<T: Real = f64> {
    /// Observations in time-major order (`returns[t][asset]`).
    pub returns: Vec<Vec<T>>,
    /// GARCH intercept, ARCH and GARCH coefficients for each asset.
    pub omega: Vec<T>,
    pub alpha: Vec<T>,
    pub beta: Vec<T>,
    /// DCC innovation and persistence coefficients.
    pub dcc_alpha: T,
    pub dcc_beta: T,
    /// Portfolio weights applied to the one-step-ahead covariance forecast.
    pub portfolio_weights: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DccGarchReport<T: Real = f64> {
    pub observations: usize,
    pub assets: usize,
    pub means: Vec<T>,
    pub last_variances: Vec<T>,
    pub forecast_variances: Vec<T>,
    /// Row-major one-step-ahead conditional correlation forecast $R_{T \mid T-1}$.
    pub correlations: Vec<T>,
    /// Row-major one-step-ahead covariance matrix.
    pub forecast_covariance: Vec<T>,
    pub portfolio_variance: T,
    pub portfolio_volatility: T,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum DccGarchError {
    #[error("DCC-GARCH requires at least two observations and one asset")]
    TooFewObservations,
    #[error("return rows must have a consistent non-zero dimension")]
    RaggedReturns,
    #[error("GARCH parameter lengths must match the return dimension")]
    ParameterDimension,
    #[error("portfolio weights must match the return dimension")]
    WeightDimension,
    #[error("all returns, parameters, and weights must be finite")]
    NonFiniteInput,
    #[error("GARCH coefficients must satisfy omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1")]
    InvalidGarchParameters,
    #[error("DCC coefficients must satisfy alpha >= 0, beta >= 0, alpha + beta < 1")]
    InvalidDccParameters,
    #[error("DCC-GARCH recursion produced a non-finite result")]
    NonFiniteResult,
}

#[inline]
fn finite<T: Real>(x: &T) -> bool {
    x.all_lanes_finite()
}

#[inline]
fn idx(n: usize, i: usize, j: usize) -> usize {
    i * n + j
}

/// Evaluates a two-stage DCC-GARCH(1,1) model and returns a one-step covariance
/// forecast.  The residual mean is estimated by the sample mean of each asset.
pub fn try_evaluate_dcc_garch<T: Real>(
    spec: &DccGarchSpec<T>,
) -> Result<DccGarchReport<T>, DccGarchError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_dcc_garch_inner(spec))
}

fn try_evaluate_dcc_garch_inner<T: Real>(
    spec: &DccGarchSpec<T>,
) -> Result<DccGarchReport<T>, DccGarchError> {
    let observations = spec.returns.len();
    if observations < 2 {
        return Err(DccGarchError::TooFewObservations);
    }
    let assets = spec.returns[0].len();
    if assets == 0 || spec.returns.iter().any(|row| row.len() != assets) {
        return Err(DccGarchError::RaggedReturns);
    }
    if spec.omega.len() != assets || spec.alpha.len() != assets || spec.beta.len() != assets {
        return Err(DccGarchError::ParameterDimension);
    }
    if spec.portfolio_weights.len() != assets {
        return Err(DccGarchError::WeightDimension);
    }
    if spec
        .returns
        .iter()
        .flat_map(|row| row.iter())
        .any(|x| !finite(x))
        || spec.omega.iter().any(|x| !finite(x))
        || spec.alpha.iter().any(|x| !finite(x))
        || spec.beta.iter().any(|x| !finite(x))
        || !finite(&spec.dcc_alpha)
        || !finite(&spec.dcc_beta)
        || spec.portfolio_weights.iter().any(|x| !finite(x))
    {
        return Err(DccGarchError::NonFiniteInput);
    }
    for i in 0..assets {
        if spec.omega[i] <= T::zero()
            || spec.alpha[i] < T::zero()
            || spec.beta[i] < T::zero()
            || spec.alpha[i] + spec.beta[i] >= T::one()
        {
            return Err(DccGarchError::InvalidGarchParameters);
        }
    }
    if spec.dcc_alpha < T::zero()
        || spec.dcc_beta < T::zero()
        || spec.dcc_alpha + spec.dcc_beta >= T::one()
    {
        return Err(DccGarchError::InvalidDccParameters);
    }

    let mut means = vec![T::zero(); assets];
    for row in &spec.returns {
        for i in 0..assets {
            means[i] += row[i];
        }
    }
    for mean in &mut means {
        *mean = *mean / observations as f64;
    }

    let mut variance = vec![T::zero(); assets];
    let mut previous_residual = vec![T::zero(); assets];
    // Start at the stationary unconditional variance; the first observation
    // therefore contributes no lagged shock to the recursion.
    for i in 0..assets {
        variance[i] = spec.omega[i] / (T::one() - spec.alpha[i] - spec.beta[i]);
    }
    let mut standardized = vec![T::zero(); observations * assets];
    let floor = T::from_f64(1e-14);
    for t in 0..observations {
        for i in 0..assets {
            let e = spec.returns[t][i] - means[i];
            if t > 0 {
                variance[i] = spec.omega[i]
                    + spec.alpha[i] * previous_residual[i] * previous_residual[i]
                    + spec.beta[i] * variance[i];
            }
            let v = variance[i].max_val(floor);
            standardized[idx(assets, t, i)] = e / v.sqrt();
            previous_residual[i] = e;
        }
    }

    let mut qbar = vec![T::zero(); assets * assets];
    for t in 0..observations {
        for i in 0..assets {
            for j in 0..assets {
                qbar[idx(assets, i, j)] += standardized[idx(assets, t, i)]
                    * standardized[idx(assets, t, j)]
                    / observations as f64;
            }
        }
    }
    let mut q = qbar.clone();
    let persistence = T::one() - spec.dcc_alpha - spec.dcc_beta;
    // Include the latest standardized residual in the conditional correlation.
    for t in 0..observations {
        for i in 0..assets {
            for j in 0..assets {
                let innovation = standardized[idx(assets, t, i)] * standardized[idx(assets, t, j)];
                q[idx(assets, i, j)] = persistence * qbar[idx(assets, i, j)]
                    + spec.dcc_alpha * innovation
                    + spec.dcc_beta * q[idx(assets, i, j)];
            }
        }
    }
    let mut correlations = vec![T::zero(); assets * assets];
    for i in 0..assets {
        let qii = q[idx(assets, i, i)].max_val(floor);
        for j in 0..assets {
            let qjj = q[idx(assets, j, j)].max_val(floor);
            correlations[idx(assets, i, j)] = q[idx(assets, i, j)] / (qii * qjj).sqrt();
        }
        correlations[idx(assets, i, i)] = T::one();
    }

    let mut forecast_variances = vec![T::zero(); assets];
    for i in 0..assets {
        forecast_variances[i] = (spec.omega[i]
            + spec.alpha[i] * previous_residual[i] * previous_residual[i]
            + spec.beta[i] * variance[i])
            .max_val(floor);
    }
    let mut forecast_covariance = vec![T::zero(); assets * assets];
    for i in 0..assets {
        for j in 0..assets {
            forecast_covariance[idx(assets, i, j)] = correlations[idx(assets, i, j)]
                * (forecast_variances[i] * forecast_variances[j]).sqrt();
        }
    }
    let mut portfolio_variance = T::zero();
    for i in 0..assets {
        for j in 0..assets {
            portfolio_variance += spec.portfolio_weights[i]
                * forecast_covariance[idx(assets, i, j)]
                * spec.portfolio_weights[j];
        }
    }
    let portfolio_variance = portfolio_variance.max_val(T::zero());
    let report = DccGarchReport {
        observations,
        assets,
        means,
        last_variances: variance,
        forecast_variances,
        correlations,
        forecast_covariance,
        portfolio_variance,
        portfolio_volatility: portfolio_variance.sqrt(),
    };
    if !report.means.iter().all(finite)
        || !report.last_variances.iter().all(finite)
        || !report.forecast_variances.iter().all(finite)
        || !report.correlations.iter().all(finite)
        || !report.forecast_covariance.iter().all(finite)
        || !finite(&report.portfolio_variance)
        || !finite(&report.portfolio_volatility)
    {
        return Err(DccGarchError::NonFiniteResult);
    }
    Ok(report)
}

/// Infallible convenience wrapper for callers with already validated inputs.
pub fn evaluate_dcc_garch<T: Real>(spec: &DccGarchSpec<T>) -> DccGarchReport<T> {
    try_evaluate_dcc_garch(spec).expect("DCC-GARCH inputs must satisfy the typed contract")
}
