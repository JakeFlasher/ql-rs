//! Dynamic conditional correlation GARCH analytics.
//!
//! This module implements the two-stage DCC-GARCH(1,1) recursion of Engle
//! (2002).  A constant mean is removed from each return series, univariate
//! GARCH variances are updated, and the standardized residuals drive a
//! dynamic correlation matrix. Callers supply the GARCH and DCC parameters.
//! An asset with exactly constant returns has zero cross-correlation
//! and keeps its univariate forecast variance.

use ql_ad::{Real, ScaledJetCoeff, TapeScope};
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
    /// Conditional variances before the last observation.
    pub last_variances: Vec<T>,
    /// Conditional variances including the last innovation.
    pub forecast_variances: Vec<T>,
    /// Row-major one-step-ahead conditional correlation forecast $R_{T+1 \mid T}$.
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

// Switch to squared net exposures before cancellation costs four digits
// of the forecast or its sensitivities to the DCC parameters.
const RESIDUAL_SWITCH: f64 = 1e-4;

// A constant scale per series cancels when Q is normalized to R.
// Keep squares within range without rounding ordinary observations twice.
#[inline]
fn square_scale(peak: f64) -> f64 {
    if peak > 0. && !(1e-120..=1e120).contains(&peak) {
        peak
    } else {
        1.
    }
}

// Apply the same target estimate and chronological recursion to a
// covariance entry, a squared contrast or a net portfolio exposure.
#[inline]
fn forecast<T: Real>(u: &[T], intercept_weight: T, alpha: T, beta: T) -> T {
    let mut target = T::zero();
    for &v in u {
        target += v / u.len() as f64;
    }
    let intercept = intercept_weight * target;
    u.iter()
        .fold(target, |q, &v| intercept + alpha * v + beta * q)
}

// A nearly hedged book can have risk far below the rounding error of
// an individual covariance. Form Q's weighted Gram norm in observation
// space. A series with no innovations contributes only its own variance.
#[cold]
fn net_risk<T: Real>(
    spec: &DccGarchSpec<T>,
    standardized: &[T],
    roots: &[(T, T)],
    u: &mut [T],
    persistence: T,
) -> (T, T) {
    let n = u.len();
    let mut terms = Vec::with_capacity(roots.len());
    let one = ScaledJetCoeff::from_f64(1.);
    let mut peak = 0.0_f64;
    let mut independent = Vec::new();
    for (&(q, sigma), &w) in roots.iter().zip(&spec.portfolio_weights) {
        if q.val() == 0. {
            let v = w * sigma;
            peak = peak.max(v.val().abs());
            independent.push(v);
        }
    }
    for (t, v) in u.iter_mut().enumerate() {
        terms.clear();
        for (i, &(q, sigma)) in roots.iter().enumerate() {
            if q.val() > 0. {
                let z = standardized[i * n + t] / q;
                terms.push((one, [spec.portfolio_weights[i], sigma, z]));
            }
        }
        *v = T::sum_products(&terms);
        peak = peak.max(v.val().abs());
    }
    // Volatility can still be representable when its square underflows.
    let scale = square_scale(peak);
    let square = |x: T| {
        let v = x / scale;
        v * v
    };
    for v in u.iter_mut() {
        *v = square(*v);
    }
    let mut v = forecast(u, persistence, spec.dcc_alpha, spec.dcc_beta);
    for x in independent {
        v += square(x);
    }
    (v * scale * scale, v.sqrt() * scale)
}

/// Evaluates a two-stage DCC-GARCH(1,1) model and returns a one-step covariance
/// forecast.  The residual mean is estimated by the sample mean of each asset.
pub fn try_evaluate_dcc_garch<T: Real>(
    spec: &DccGarchSpec<T>,
) -> Result<DccGarchReport<T>, DccGarchError> {
    TapeScope::rollback_on_err(|| try_evaluate_dcc_garch_inner(spec))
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
    let stationary = |a: T, b: T| a.val() >= 0. && b.val() >= 0. && a.val() + b.val() < 1.;
    for i in 0..assets {
        if spec.omega[i].val() <= 0. || !stationary(spec.alpha[i], spec.beta[i]) {
            return Err(DccGarchError::InvalidGarchParameters);
        }
    }
    if !stationary(spec.dcc_alpha, spec.dcc_beta) {
        return Err(DccGarchError::InvalidDccParameters);
    }

    let mut means = Vec::with_capacity(assets);
    let mut variance = Vec::with_capacity(assets);
    let mut forecast_variances = Vec::with_capacity(assets);
    let len = |n: usize| {
        let count = n
            .checked_mul(assets)
            .ok_or(DccGarchError::NonFiniteResult)?;
        std::alloc::Layout::array::<T>(count).map_err(|_| DccGarchError::NonFiniteResult)?;
        Ok(count)
    };
    let square = len(assets)?;
    let mut standardized = vec![T::zero(); len(observations)?];
    for (i, series) in standardized.chunks_exact_mut(observations).enumerate() {
        // Center before summing, then work in local units. Otherwise e/sqrt(h)
        // itself can underflow or overflow before Q can be rescaled.
        let first = spec.returns[0][i].val();
        let (lo, hi) = spec.returns.iter().fold((first, first), |(lo, hi), row| {
            (lo.min(row[i].val()), hi.max(row[i].val()))
        });
        let origin = 0.0_f64.clamp(lo, hi);
        let unit = square_scale((hi - origin).max(origin - lo)).max(f64::MIN_POSITIVE);
        let mut mean = T::zero();
        for (z, row) in series.iter_mut().zip(&spec.returns) {
            let x = row[i] - origin;
            *z = if unit == 1. { x } else { x / unit };
            mean += *z;
        }
        mean = mean / observations as f64;
        means.push(mean * unit + origin);

        let (omega, alpha, beta) = (spec.omega[i], spec.alpha[i], spec.beta[i]);
        let mut h = omega / (T::one() - alpha - beta);
        // With no ARCH feedback h stays at its unconditional level.
        let fixed = alpha.val() == 0. && !alpha.has_nonzero_derivative_lanes();
        let mut peak = 0.0_f64;
        let mut last = h;
        for z in series.iter_mut() {
            let e = *z - mean;
            // With two dates the centered innovations are opposites.
            // Their common magnitude cancels from R including all its
            // derivatives. Keep it in the univariate ARCH shock below.
            let residual = if observations == 2 && lo != hi {
                T::from_f64(e.val().signum())
            } else {
                e
            };
            *z = if fixed { residual } else { residual / h.sqrt() };
            peak = peak.max(z.val().abs());
            last = h;
            if !fixed {
                let shock = if unit == 1. {
                    alpha * e * e
                } else {
                    T::sum_products(&[(ScaledJetCoeff::from_f64(unit) * unit, [alpha, e, e])])
                };
                h = omega + shock + beta * h;
            }
        }
        variance.push(last);
        forecast_variances.push(h);
        if square_scale(peak) != 1. {
            for z in series {
                *z = *z / peak;
            }
        }
    }

    // Each entry of Engle's Q follows a scalar recurrence. Reuse its
    // innovations for the target estimate and the chronological forecast.
    let persistence = T::one() - spec.dcc_alpha - spec.dcc_beta;
    let mut innovations = vec![T::zero(); observations];
    let series = |k: usize| &standardized[k * observations..(k + 1) * observations];
    let entry = |u: &mut [T], i: usize, j: usize| {
        for ((p, &a), &b) in u.iter_mut().zip(series(i)).zip(series(j)) {
            *p = a * b;
        }
        let q = forecast(u, persistence, spec.dcc_alpha, spec.dcc_beta);
        finite(&q)
            .then_some(q)
            .ok_or(DccGarchError::NonFiniteResult)
    };
    let mut roots: Vec<(T, T)> = Vec::with_capacity(assets);
    let mut correlations = vec![T::zero(); square];
    let mut forecast_covariance = vec![T::zero(); square];
    for i in 0..assets {
        let qii = if assets == 1 {
            T::zero()
        } else {
            entry(&mut innovations, i, i)?
        };
        let qi = if qii.val() > 0.0 {
            qii.sqrt()
        } else {
            T::zero()
        };
        let sigma_i = forecast_variances[i].sqrt();
        correlations[idx(assets, i, i)] = T::one();
        forecast_covariance[idx(assets, i, i)] = forecast_variances[i];
        for (j, &(qj, sigma_j)) in roots.iter().enumerate() {
            let qij = entry(&mut innovations, i, j)?;
            // An exactly constant series retains zero cross-correlation.
            if qi.val() > 0.0 && qj.val() > 0.0 {
                let (rho, cov) = if qij.val().abs()
                    >= (1. - RESIDUAL_SWITCH) * (qi.val() * qj.val())
                {
                    // 1−|rho| is half the Q-norm² of the two normalized
                    // innovations after aligning their signs.
                    let sign = qij.val().signum();
                    for ((u, &a), &b) in innovations.iter_mut().zip(series(i)).zip(series(j)) {
                        let diff = a / qi - (b / qj) * sign;
                        *u = diff * diff;
                    }
                    let gap =
                        forecast(&innovations, persistence, spec.dcc_alpha, spec.dcc_beta) * 0.5;
                    let diff = sigma_i - sigma_j;
                    let vi = forecast_variances[i];
                    let product = if sigma_i.val() == sigma_j.val() {
                        vi + (forecast_variances[j] - vi) * 0.5 - diff * diff * 0.5
                    } else {
                        sigma_i * sigma_j
                    };
                    ((T::one() - gap) * sign, (product - product * gap) * sign)
                } else {
                    let rho = qij / (qi * qj);
                    (rho, rho * (sigma_i * sigma_j))
                };
                correlations[idx(assets, i, j)] = rho;
                correlations[idx(assets, j, i)] = rho;
                forecast_covariance[idx(assets, i, j)] = cov;
                forecast_covariance[idx(assets, j, i)] = cov;
            }
        }
        roots.push((qi, sigma_i));
    }
    let gross = roots
        .iter()
        .zip(&spec.portfolio_weights)
        .map(|(&(_, s), w)| (w.val() * s.val()).abs())
        .sum::<f64>();
    let (portfolio_variance, portfolio_volatility) = TapeScope::rollback_on_err(|| {
        let mut v = T::zero();
        for (row, &wi) in forecast_covariance
            .chunks_exact(assets)
            .zip(&spec.portfolio_weights)
        {
            for (&cov, &wj) in row.iter().zip(&spec.portfolio_weights) {
                v += wi * cov * wj;
            }
        }
        if !finite(&v)
            || v.val() < gross * gross * RESIDUAL_SWITCH
            || (gross > 0. && gross < 1e-120)
        {
            Err(())
        } else {
            Ok((v, v.sqrt()))
        }
    })
    .unwrap_or_else(|_| net_risk(spec, &standardized, &roots, &mut innovations, persistence));
    let report = DccGarchReport {
        observations,
        assets,
        means,
        last_variances: variance,
        forecast_variances,
        correlations,
        forecast_covariance,
        portfolio_variance,
        portfolio_volatility,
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
