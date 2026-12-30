mod gaussian_polynomial;
mod gaussian_tail;
pub(crate) mod student_t;
pub use gaussian_polynomial::gaussian_shifted_cubic_integral;
pub use student_t::fixed::{student_t_cdf, student_t_pdf, student_t_quantile};
pub use student_t::{student_t_cdf_active, student_t_copula_tail, student_t_quantile_active};

use crate::solvers::MathError;
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
#[inline]
pub fn erf<T: Real>(x: T) -> T {
    x.erf()
}
#[inline]
pub fn erfc<T: Real>(x: T) -> T {
    x.erfc()
}
#[inline]
pub fn norm_cdf<T: Real>(x: T) -> T {
    x.norm_cdf()
}
#[inline]
pub fn norm_pdf<T: Real>(x: T) -> T {
    x.norm_pdf()
}

/// Signed increment `Phi(z + v) - Phi(z)`. Keep `v` separate for close endpoints.
pub fn normal_cdf_increment<T: Real>(z: T, v: T) -> T {
    let mid = z + v * 0.5;
    if mid.val().abs() < 37. && v.val().abs() * (1. + mid.val().abs()) < 0.01 {
        let h = v * v;
        let x = mid * mid;
        mid.norm_pdf() * v * (T::one() + h * ((x - 1.) / 24. + h * (x * x - x * 6. + 3.) / 1920.))
    } else if z.val() > 0. {
        (-z).norm_cdf() - (-(z + v)).norm_cdf()
    } else {
        (z + v).norm_cdf() - z.norm_cdf()
    }
}

/// Log Φ(x), retaining the small negative value in the upper tail.
pub fn normal_log_cdf(x: f64) -> f64 {
    gaussian_tail::lower(x).0
}

fn mills_depth(x: f64) -> i32 {
    if x >= 8. {
        18
    } else if x >= 4. {
        40
    } else {
        128
    }
}

// First three tails of Laplace's continued fraction a_k = k / (x + a_{k+1}).
fn mills_tails<T: Real>(x: T) -> (T, T, T) {
    let mut c = T::zero();
    for k in (3..=mills_depth(x.val())).rev() {
        c = T::from_f64(k.into()) / (x + c);
    }
    let b = T::from_f64(2.) / (x + c);
    (T::one() / (x + b), b, c)
}

/// Gaussian Mills ratio Φ(−x)/φ(x), finite even when both functions
/// underflow in the far upper tail.
pub fn normal_mills_ratio(x: f64) -> f64 {
    if x >= 4. {
        (x + mills_tails(x).0).recip()
    } else {
        (-x).norm_cdf() / x.norm_pdf()
    }
}

/// Gaussian Mills ratio [`normal_mills_ratio`] with active tail derivatives.
pub fn normal_mills_ratio_ad<T: Real>(x: T) -> T {
    let v = x.val();
    if !x.has_nonzero_derivative_lanes() {
        return T::from_f64(normal_mills_ratio(v));
    }
    if T::derivative_order() > 2 && v.is_finite() {
        if v >= 2. {
            let m = T::one() / (x + mills_tails(x).0);
            return T::from_f64(normal_mills_ratio(v)) + (m - m.val());
        }
        if v < -37. {
            // Factor out the constant exponential before it overflows.
            let scale = ScaledJetCoeff::from_log_product(std::f64::consts::TAU.sqrt(), 0.5 * v * v);
            let dx = x - v;
            return T::sum_products(&[(scale, [(-x).norm_cdf(), (dx * (dx * 0.5 + v)).exp()])]);
        }
        return (-x).norm_cdf() / x.norm_pdf();
    }
    let w = ScaledJetCoeff::from_f64;
    let (value, g, h) = if v >= 2. {
        // M' = x M − 1 = −a₁ M and M'' = M + x M' = a₁ a₂ M.
        let (a, b, _) = mills_tails(v);
        let m = if v >= 4. {
            (v + a).recip()
        } else {
            normal_mills_ratio(v)
        };
        let g = -w(m) * a;
        (m, g, -g * b)
    } else {
        let m = normal_mills_ratio(v);
        let level = if m.is_infinite() {
            // Φ(−v) has rounded to one. Small derivative seeds can still
            // yield representable sensitivities when the ratio overflows.
            ScaledJetCoeff::from_log_product(std::f64::consts::TAU.sqrt(), 0.5 * v * v)
        } else {
            w(m)
        };
        let g = level * v - w(1.);
        (m, g, level + g * v)
    };
    lift_mills(x, value, g, h)
}

/// Lower Gaussian inverse Mills ratio H(x) = φ(x)/Φ(x), the derivative of log Φ(x).
pub fn normal_inverse_mills_ratio_ad<T: Real>(x: T) -> T {
    let v = x.val();
    if v == f64::INFINITY {
        return T::zero();
    }
    if T::derivative_order() > 2 && v.is_finite() {
        return if v <= -2. {
            mills_tails(-x).0 - x
        } else {
            x.norm_pdf() / x.norm_cdf()
        };
    }
    if v <= -2. {
        let (a, b, c) = mills_tails(-v);
        let value = a - v;
        if !x.has_nonzero_derivative_lanes() {
            return T::from_f64(value);
        }
        // H' = −H a₁. In H'' = −H' (2 a₁ − a₂), rewrite the cancelling
        // difference as a₁ a₂ (a₃ − a₂) before applying the derivative seeds.
        let g = ScaledJetCoeff::from_f64(if v.is_infinite() { -1. } else { -value * a });
        return lift_mills(x, value, g, -g * a * b * (c - b));
    }
    if v < 37. {
        return x.norm_pdf() / x.norm_cdf();
    }
    // Φ(v) rounds to one here. Preserve φ(v) even after it rounds to zero.
    let p = ScaledJetCoeff::from_log_product(std::f64::consts::TAU.sqrt().recip(), -0.5 * v * v);
    let g = -p * v;
    lift_mills(x, p.to_f64(), g, -g * v - p)
}

fn lift_mills<T: Real>(x: T, value: f64, g: ScaledJetCoeff, h: ScaledJetCoeff) -> T {
    T::lift_jet2(
        &[x],
        value,
        &Jet2Term {
            grad: [g],
            hess: [[h]],
        },
    )
}

// Laplace's continued fraction M(x)=1/(x+1/(x+2/(x+...))).
// Propagate the divided difference of each tail with its two endpoints.
fn mills_difference_parts<T: Real>(x: T, y: T) -> (T, T, T) {
    let (mut a, mut b, mut d) = (T::zero(), T::zero(), T::zero());
    for k in (1..=mills_depth(x.val().min(y.val()))).rev() {
        let k = T::from_f64(f64::from(k));
        let den = y + b;
        a = k / (x + a);
        b = k / den;
        d = (a / den) * (T::one() - d);
    }
    (a, b, d)
}

/// (M(x) − M(y))/(y − x) for Gaussian Mills ratios in the tail.
/// At equal endpoints this is −M'(x). Returns NaN if either endpoint is below 4.
#[doc(hidden)]
pub fn normal_mills_tail_slope<T: Real>(x: T, y: T) -> T {
    if !(x.val() >= 4. && y.val() >= 4.) {
        return T::from_f64(f64::NAN);
    }
    let (a, b, d) = mills_difference_parts(x, y);
    (T::one() - d) / (x + a) / (y + b)
}

/// M(x) − M(x+h) for the upper Gaussian Mills ratio. Both arguments
/// must be nonnegative (otherwise NaN). Keep the scaled result until it is
/// multiplied by its cash/density factor; the drop itself can underflow.
pub fn scaled_normal_mills_drop(x: f64, h: f64) -> ScaledJetCoeff {
    let w = ScaledJetCoeff::from_f64;
    if !(x >= 0. && h >= 0.) {
        return w(f64::NAN);
    }
    if x == f64::INFINITY || h == 0. {
        return ScaledJetCoeff::ZERO;
    }
    if h == f64::INFINITY {
        return w(normal_mills_ratio(x));
    }
    if x >= 4. {
        let (a, b, d) = mills_difference_parts(x, x + h);
        return w(h) * (1. - d) / (w(x) + w(a)) / (w(x) + w(h) + w(b));
    }
    if h >= 0.05 * (1. + x) {
        return w(normal_mills_ratio(x) - normal_mills_ratio(x + h));
    }
    // A short central interval: integrate -M'(z)=1-z M(z) directly.
    let slope = |z: f64| (-z).mul_add(normal_mills_ratio(z), 1.);
    let mut mean = 0.;
    for (n, v) in [
        (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    ] {
        mean += v * (slope(x + 0.5 * h * (1. - n)) + slope(x + 0.5 * h * (1. + n)));
    }
    w(h) * (0.5 * mean)
}

fn norm_pdf_f64(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

// 1^NaN has primal one and NaN derivatives only in active lanes. This
// preserves constant-correlation endpoint values without inventing rho jets.
fn correlation_boundary_jet<T: Real>(rho: T) -> T {
    (T::one() + (rho - T::from_f64(rho.val()))).powf(f64::NAN) - T::one()
}

/// Determinant of a three-factor correlation matrix. Retain the signed
/// residual even when the determinant is far smaller than any one term.
pub fn correlation3_determinant<T: Real>(a: T, b: T, c: T) -> T {
    let one = T::one();
    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    ql_ad::sum_products(&[
        (unit, [one; 3]),
        (-unit, [a, a, one]),
        (-unit, [b, b, one]),
        (-unit, [c, c, one]),
        (unit * 2., [a, b, c]),
    ])
}

/// Invalid covariance data or insufficient numerical rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CovarianceError {
    #[error("expected a nonempty finite symmetric covariance matrix")]
    InvalidMatrix,
    #[error("matrix fails the requested covariance definiteness test")]
    NotPositive,
    #[error("non-finite covariance contraction")]
    NonFiniteResult,
}

/// Returns volatilities and a primal square root `L` with `L Lᵀ ≈ C`.
/// Rows retain asset order. Allowing singular matrices enables column
/// pivoting. Otherwise the normalized matrix must be positive definite.
/// All input lanes are checked, but only values enter the factorization.
pub fn covariance_factors<T: Real>(
    c: &[Vec<T>],
    allow_singular: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), CovarianceError> {
    let n = c.len();
    if n == 0 || c.iter().any(|r| r.len() != n) || c.iter().flatten().any(|x| !x.all_lanes_finite())
    {
        return Err(CovarianceError::InvalidMatrix);
    }
    let tol = 16.0 * f64::EPSILON * n as f64;
    let vol: Vec<_> = (0..n).map(|i| c[i][i].val().sqrt()).collect();
    if vol
        .iter()
        .any(|v| !v.is_finite() || (!allow_singular && *v == 0.))
    {
        return Err(CovarianceError::NotPositive);
    }
    let mut diag: Vec<_> = vol
        .iter()
        .map(|&v| if v > 0. { 1.0_f64 } else { 0. })
        .collect();
    let mut order = (0..n).collect::<Vec<_>>();
    let mut l = vec![vec![0.0_f64; n]; n];
    for k in 0..n {
        // Pivot on the largest remaining variance before treating small residuals as zero.
        if allow_singular {
            let best = (k + 1..n).fold(k, |p, j| {
                if diag[order[j]] > diag[order[p]] {
                    j
                } else {
                    p
                }
            });
            order.swap(k, best);
        }
        let i = order[k];
        let pivot = diag[i];
        if !pivot.is_finite() || pivot < -tol || (!allow_singular && pivot <= tol) {
            return Err(CovarianceError::NotPositive);
        }
        let root = pivot.max(0.).sqrt();
        // Preserve small positive residual variances even at the PSD tolerance.
        l[i][k] = root;
        for &j in &order[k + 1..] {
            let normalize = |x: f64| {
                if x == 0. {
                    0.
                } else {
                    x / vol[i].min(vol[j]) / vol[i].max(vol[j])
                }
            };
            let mut sum = normalize(c[j][i].val());
            if (sum - normalize(c[i][j].val())).abs() > tol {
                return Err(CovarianceError::InvalidMatrix);
            }
            for h in 0..k {
                sum -= l[i][h] * l[j][h];
            }
            if !sum.is_finite() || (pivot <= tol && sum.abs() > tol) {
                return Err(CovarianceError::NotPositive);
            }
            if pivot > tol {
                l[j][k] = sum / root;
                diag[j] -= l[j][k] * l[j][k];
            }
        }
    }
    // A unit row cannot have a loading above one. Correct roundoff
    // only after checking all pivots, so later residuals are unchanged.
    for (row, &s) in l.iter_mut().zip(&vol) {
        for x in row {
            *x = x.clamp(-1., 1.) * s;
        }
    }
    Ok((vol, l))
}

// Forward sensitivities can cancel even when the cash exposures add.
// Track TwoSum remainders only for overlapping active terms.
fn multiple_tangents<T: Real>(terms: &[T]) -> bool {
    terms
        .iter()
        .filter(|x| x.has_nonzero_derivative_lanes() && !x.shares_recorded_node(x))
        .nth(1)
        .is_some()
}

#[inline]
fn add_exposure<T: Real>(sum: &mut T, x: T, tail: Option<&mut T>) {
    let next = *sum + x;
    if let Some(tail) = tail {
        let b = next - *sum;
        *tail += (*sum - (next - b)) + (x - b);
    }
    *sum = next;
}

fn add_covariance_risk<T: Real>((sum, tail): &mut (T, T), risk: T) {
    add_exposure(
        sum,
        risk,
        (!risk.shares_recorded_node(&risk)).then_some(tail),
    );
}

// Keep the ordinary reduction unless offsetting positions lose the
// factor exposure. Contract all terms together before rounding in that case.
#[inline]
fn factor_sum<T: Real>(value: T, gross: f64, terms: &[T], coefficient: impl Fn(usize) -> f64) -> T {
    if value.all_lanes_finite() && (gross == 0. || value.val().abs() > 1e-8 * gross) {
        return value;
    }
    let parts: Vec<_> = terms
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| {
            let c = coefficient(i);
            (c != 0.).then(|| (ScaledJetCoeff::from_f64(c), [x]))
        })
        .collect();
    T::sum_products(&parts)
}

fn factor_bound<T: Real>(loadings: &[Vec<f64>], w: &[T]) -> Result<f64, CovarianceError> {
    if w.len() != loadings.len() || w.is_empty() {
        return Err(CovarianceError::InvalidMatrix);
    }
    // Bound every column's gross exposure during validation. Nonnegative
    // IEEE magnitudes sort by bits with nonfinite values at the end.
    let mut bound = 0.;
    for (row, weight) in loadings.iter().zip(w) {
        if row.len() != w.len() || !weight.all_lanes_finite() {
            return Err(CovarianceError::InvalidMatrix);
        }
        let peak = f64::from_bits(row.iter().map(|x| x.abs().to_bits()).max().unwrap_or(0));
        if !peak.is_finite() {
            return Err(CovarianceError::InvalidMatrix);
        }
        bound += weight.val().abs() * peak;
    }
    Ok(bound)
}

fn factor_exposures<T: Real>(loadings: &[Vec<f64>], w: &[T], bound: f64) -> (T, Vec<T>) {
    let mut y = vec![T::zero(); w.len()];
    let mut tails = if multiple_tangents(w) {
        vec![T::zero(); w.len()]
    } else {
        Vec::new()
    };
    for (row, &weight) in loadings.iter().zip(w) {
        for (i, (value, &loading)) in y.iter_mut().zip(row).enumerate() {
            if T::derivative_order() == 0 || loading != 0. {
                add_exposure(value, weight * loading, tails.get_mut(i));
            }
        }
    }
    for (j, value) in y.iter_mut().enumerate() {
        if let Some(&tail) = tails.get(j) {
            *value += tail - tail.val();
        }
        if !value.all_lanes_finite() || (bound > 0. && value.val().abs() <= 1e-8 * bound) {
            let gross = loadings
                .iter()
                .zip(w)
                .map(|(row, x)| (row[j] * x.val()).abs())
                .sum();
            *value = factor_sum(*value, gross, w, |i| loadings[i][j]);
        }
    }
    let mut variance = T::zero();
    let mut tail = multiple_tangents(&y).then(T::zero);
    for &x in &y {
        add_exposure(&mut variance, x * x, tail.as_mut());
    }
    if let Some(tail) = tail {
        variance += tail - tail.val();
    }
    (variance, y)
}

/// Portfolio variance with fixed primal loadings from [`covariance_factors`].
/// Use [`covariance_variance_and_marginals`] for live covariance inputs.
pub fn covariance_factor_variance<T: Real>(
    loadings: &[Vec<f64>],
    w: &[T],
) -> Result<T, CovarianceError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let bound = factor_bound(loadings, w)?;
        let (variance, _) = factor_exposures(loadings, w, bound);
        variance
            .all_lanes_finite()
            .then_some(variance)
            .ok_or(CovarianceError::NonFiniteResult)
    })
}

// A near hedge can lose the entire residual when the factorization rounds
// the correlation to one. Contract the original covariance in one wide sum.
// Keep the validated factors for noise just outside the PSD boundary.
fn direct_hedge<T: Real>(
    cov: &[Vec<T>],
    loadings: &[Vec<f64>],
    w: &[T],
    bound: f64,
) -> Result<(T, Vec<T>), ()> {
    let c = ScaledJetCoeff::from_f64;
    let one = c(1.);
    // Check the two-by-two minors before any normalization. With an
    // outward or asymmetric quote, keep the full loading product and
    // restore only the live covariance increments.
    let outward = cov.iter().enumerate().any(|(i, row)| {
        row[..i].iter().enumerate().any(|(j, &a)| {
            a.val() != cov[j][i].val()
                || (c(row[i].val()) * cov[j][j].val() - c(a.val()) * a.val()).hi < 0.
        })
    });
    let projected = outward.then(|| factor_exposures(loadings, w, bound));
    let mut terms = Vec::with_capacity(w.len() * w.len() + 1);
    let mut marginal = Vec::with_capacity(w.len());
    let mut row_terms = Vec::with_capacity(w.len());
    for (i, row) in cov.iter().enumerate() {
        row_terms.clear();
        if let Some((_, y)) = &projected {
            row_terms.extend(
                y.iter()
                    .zip(&loadings[i])
                    .map(|(&x, &q)| (c(q), [x, T::one()])),
            );
        }
        for (j, &a) in row.iter().enumerate() {
            let value = if outward { a - a.val() } else { a };
            terms.push((one, [w[i], value, w[j]]));
            row_terms.push((one, [value, w[j]]));
        }
        let q = T::sum_products(&row_terms);
        if !q.all_lanes_finite() {
            return Err(());
        }
        marginal.push(q);
    }
    if let Some((v, _)) = projected {
        terms.push((one, [v, T::one(), T::one()]));
    }
    let variance = T::sum_products(&terms);
    if variance.val() < 0. || !variance.all_lanes_finite() {
        return Err(());
    }
    Ok((variance, marginal))
}

/// Compute `wᵀ C w` and `C w` using [`covariance_factors`] of the **same**
/// covariance. Near a cancellation, contract quoted covariances before
/// rounding. A negative residual uses the validated factor exposures.
pub fn covariance_variance_and_marginals<T: Real>(
    cov: &[Vec<T>],
    loadings: &[Vec<f64>],
    w: &[T],
) -> Result<(T, Vec<T>), CovarianceError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let bound = factor_bound(loadings, w)?;
        if cov.len() != w.len() {
            return Err(CovarianceError::InvalidMatrix);
        }
        // Detect cancellation in the marginal of each holding as well
        // as in the total. These estimates never enter the returned risk.
        let mut estimate = 0.;
        let mut cancel = false;
        for (row, w_i) in cov.iter().zip(w) {
            if row.len() != w.len() {
                return Err(CovarianceError::InvalidMatrix);
            }
            let mut net = 0.;
            let mut gross = 0.;
            for (a, w_j) in row.iter().zip(w) {
                if !a.all_lanes_finite() {
                    return Err(CovarianceError::InvalidMatrix);
                }
                let term = a.val() * w_j.val();
                net += term;
                gross += term.abs();
            }
            estimate += w_i.val() * net;
            cancel |= gross > 0. && net.abs() <= f64::EPSILON.sqrt() * gross;
        }
        if (cancel
            || !estimate.is_finite()
            || bound > 0. && estimate <= f64::EPSILON.sqrt() * bound * bound)
            && let Ok(result) =
                ql_ad::TapeScope::rollback_on_err(|| direct_hedge(cov, loadings, w, bound))
        {
            return Ok(result);
        }
        let (mut variance, y) = factor_exposures(loadings, w, bound);
        let active = multiple_tangents(&y);
        let mut marginal = Vec::with_capacity(w.len());
        let mut variance_risk = (T::zero(), T::zero());
        for (i, row) in loadings.iter().enumerate() {
            let (mut value, mut gross) = (T::zero(), 0.);
            let mut tail = active.then(T::zero);
            for (&x, &loading) in y.iter().zip(row) {
                let v = x * loading;
                add_exposure(&mut value, v, tail.as_mut());
                gross += v.val().abs();
            }
            if let Some(tail) = tail {
                value += tail - tail.val();
            }
            let mut exposure = factor_sum(value, gross, &y, |j| row[j]);
            // Restore live covariance terms including the mixed weight risk.
            let mut correction = (T::zero(), T::zero());
            for (j, &c) in cov[i].iter().enumerate() {
                if c.has_nonzero_derivative_lanes() {
                    add_covariance_risk(&mut correction, (c - c.val()) * w[j]);
                }
            }
            let correction = correction.0 + correction.1;
            if correction.has_nonzero_derivative_lanes() {
                exposure += correction;
                add_covariance_risk(&mut variance_risk, w[i] * correction);
            }
            marginal.push(exposure);
        }
        variance += variance_risk.0 + variance_risk.1;
        if !variance.all_lanes_finite() || marginal.iter().any(|x| !x.all_lanes_finite()) {
            return Err(CovarianceError::NonFiniteResult);
        }
        Ok((variance, marginal))
    })
}

/// Check the range of off-diagonal entries and the exact identities imposed
/// by perfectly correlated factors. A pair with correlation ±1 represents
/// the same standardized shock up to sign, even when an eigenvalue test
/// cannot resolve the discrepancy. Callers still check shape, diagonal,
/// symmetry and positive semidefiniteness.
pub fn consistent_correlation_loadings(n: usize, entry: impl Fn(usize, usize) -> f64) -> bool {
    for i in 1..n {
        let mut matched = false;
        for j in 0..i {
            let (r, s) = (entry(i, j), entry(j, i));
            if !(r.abs() <= 1. && s.abs() <= 1.) {
                return false;
            }
            if !matched && (r.abs() == 1. || s.abs() == 1.) {
                if r != s
                    || (0..n).any(|k| {
                        k != i
                            && k != j
                            && (entry(i, k) != r * entry(j, k) || entry(k, i) != r * entry(k, j))
                    })
                {
                    return false;
                }
                // Earlier rows have already been checked against one another.
                matched = true;
            }
        }
    }
    true
}

/// Whether the three pairwise correlations define a positive semidefinite
/// unit-diagonal matrix. The argument order is immaterial.
pub fn is_psd_correlation3(a: f64, b: f64, c: f64) -> bool {
    let mut correlations = [a, b, c];
    if correlations.iter().any(|r| !(-1.0..=1.0).contains(r)) {
        return false;
    }
    // Take the Schur complement at the two strongest correlations. In
    // particular, a perfect pair requires matching signed third loadings.
    correlations.sort_unstable_by(|a, b| b.abs().total_cmp(&a.abs()));
    let [x, y, z] = correlations;
    let residual_sd = |r: f64| ((1. - r) * (1. + r)).sqrt();
    (-x).mul_add(y, z).abs() <= residual_sd(x) * residual_sd(y) * (1. + 8. * f64::EPSILON)
}

/// Standard deviation of `a X - b Y` for standard shocks with correlation
/// `rho`. Signed loadings are allowed. The selected derivative at zero
/// deviation is zero. Nonfinite inputs or correlations outside [-1, 1] give NaN.
pub fn correlated_difference_std_dev<T: Real>(a: T, b: T, rho: T) -> T {
    let (x, y, r) = (a.val(), b.val(), rho.val());
    if !x.is_finite() || !y.is_finite() || !(-1.0..=1.0).contains(&r) {
        return T::from_f64(f64::NAN);
    }
    let scale = x.abs().max(y.abs());
    if scale == 0. {
        return T::zero();
    }
    let corr = if x.is_sign_negative() == y.is_sign_negative() {
        r
    } else {
        -r
    };
    let gap = (x.abs() - y.abs()).abs();
    let sd = if corr == 1. {
        gap
    } else {
        let residual = 2. * (1. - corr) * (x.abs() / scale) * (y.abs() / scale);
        scale * ((gap / scale).powi(2) + residual).sqrt()
    };
    if sd == 0. || ![a, b, rho].iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(sd);
    }
    if T::derivative_order() > 2 && sd.is_finite() {
        let sign = x.signum() * y.signum();
        let diff = (a - b * sign) / scale;
        let residual = (T::one() - rho * sign) * 2. * (a / scale) * (b / scale * sign);
        let active = (diff * diff + residual).sqrt() * scale;
        return T::from_f64(sd) + (active - active.val());
    }
    // Cancel the diagonal squares before differentiation. Even if the
    // variance or its reciprocal overflows, the final risk can still fit.
    let c = ScaledJetCoeff::from_f64;
    let (u, v) = (c(x), c(y));
    let (p, q) = (u - v * r, v - u * r);
    let d = c(sd) * sd * sd;
    let det = c(1. - r) * (1. + r);
    T::lift_jet2_fn(
        &[a, b, rho],
        sd,
        |i| [p, q, -u * v][i] / sd,
        |i, j| {
            let part = match (i.min(j), i.max(j)) {
                (0, 0) => det * v * v,
                (0, 1) => -det * u * v,
                (1, 1) => det * u * u,
                (0, 2) => -q * v * v,
                (1, 2) => -p * u * u,
                _ => -u * u * v * v,
            };
            part / d
        },
    )
}

/// Standard bivariate normal density with correlation `rho`.
/// At |rho| = 1 the density is undefined on its support, zero elsewhere.
pub fn bivariate_normal_pdf<T: Real>(a: T, b: T, rho: T) -> T {
    if !a.val().is_finite()
        || !b.val().is_finite()
        || !rho.val().is_finite()
        || rho.val().abs() > 1.0
    {
        return T::from_f64(f64::NAN);
    }
    if rho.val().abs() == 1.0 {
        if a.val() == rho.val() * b.val() {
            return T::from_f64(f64::NAN);
        }
        return correlation_boundary_jet(rho);
    }
    let one_minus = (T::one() - rho) * (T::one() + rho);
    let difference = a - rho * b;
    let exponent = -(difference * difference / one_minus + b * b) * 0.5;
    exponent.exp() / (one_minus.sqrt() * std::f64::consts::TAU)
}

/// Bivariate standard-normal CDF. Uses the Genz/Drezner rule in the body
/// and a positive conditional-normal integral with analytic jets in the tails.
pub fn bivariate_normal_cdf<T: Real>(a: T, b: T, rho: T) -> T {
    if a.val().is_nan() || b.val().is_nan() || !rho.val().is_finite() || rho.val().abs() > 1.0 {
        return T::from_f64(f64::NAN);
    }
    if a.val() == f64::NEG_INFINITY || b.val() == f64::NEG_INFINITY {
        return T::zero();
    }
    if a.val() == f64::INFINITY {
        return b.norm_cdf();
    }
    if b.val() == f64::INFINITY {
        return a.norm_cdf();
    }
    if rho.val() == 1.0 {
        return a.min_val(b).norm_cdf() + correlation_boundary_jet(rho);
    }
    if rho.val() == -1.0 {
        let mass = a.norm_cdf() + b.norm_cdf() - T::one();
        let lower = if a.val() < -b.val() {
            T::zero()
        } else if a.val() == -b.val() {
            (mass - mass.val()).max_val(T::zero())
        } else if mass.val() < 0.01 {
            mass - mass.val() + gaussian_tail::interval(-b.val(), a.val())
        } else {
            mass
        };
        return lower + correlation_boundary_jet(rho);
    }
    let (x, y, r) = (a.val(), b.val(), rho.val());
    let s = ((1. - r) * (1. + r)).sqrt();
    gaussian_tail::jet(a, b, rho, s, T::zero(), gaussian_primal(x, y, r, s))
}

/// `exp(log_scale) * Phi_2(a,b;rho)` with a known positive value of
/// `sqrt(1-rho²)`. This auxiliary value retains information if `rho` rounds
/// to ±1. The correlation derivatives are with respect to `rho` alone.
/// Nonfinite inputs or inconsistent correlation components give NaN.
pub fn scaled_bivariate_normal_cdf<T: Real>(
    log_scale: T,
    a: T,
    b: T,
    rho: T,
    complement: f64,
) -> T {
    let (lp, x, y, r, s) = (log_scale.val(), a.val(), b.val(), rho.val(), complement);
    if !lp.is_finite()
        || !x.is_finite()
        || !y.is_finite()
        || !r.is_finite()
        || r.abs() > 1.
        || !s.is_finite()
        || s <= 0.
        || (r.mul_add(r, s * s) - 1.).abs() > 64. * f64::EPSILON
    {
        return T::from_f64(f64::NAN);
    }
    let value = if lp.abs() >= 200. || s < 0.4 || conditional_integral(x, y, r, s) {
        gaussian_tail::value(x, y, r, s, lp)
    } else {
        lp.exp() * gaussian_primal(x, y, r, s)
    };
    gaussian_tail::jet(a, b, rho, s, log_scale, value)
}

/// P(U≤a, (shared·U+independent·Z)/hypot(shared,independent)≤b) for
/// independent standard normals U,Z. Keep both factor scales when normalizing
/// just the first one would round a nonsingular correlation to ±1.
pub fn bivariate_normal_cdf_from_factors(a: f64, b: f64, shared: f64, independent: f64) -> f64 {
    let max = shared.abs().max(independent);
    if !shared.is_finite()
        || !independent.is_finite()
        || independent < 0.
        || max == 0.
        || a.is_nan()
        || b.is_nan()
    {
        return f64::NAN;
    }
    let (z, w) = (shared / max, independent / max);
    let norm = z.hypot(w);
    let (r, s) = (z / norm, w / norm);
    if !a.is_finite() || !b.is_finite() || s == 0. {
        return bivariate_normal_cdf(a, b, r);
    }
    gaussian_primal(a, b, r, s)
}

fn conditional_integral(a: f64, b: f64, rho: f64, complement: f64) -> bool {
    a.min(b) < -4.
        || a.max(b) > 39.
        || rho <= -0.925
        || complement < 1e-5
        || (rho < -0.25 && a + b < -2. * (1. + rho).sqrt())
}

pub(crate) fn gaussian_copula_primal(
    [u, v]: [f64; 2],
    [x, y]: [f64; 2],
    r: f64,
    s: f64,
    [z, w]: [f64; 2],
    gap: f64,
) -> f64 {
    let base = gap.max(0.);
    let (a, b, cond) = if u <= v {
        (x, y, [z, w])
    } else {
        (y, x, [w, z])
    };
    let pa = u.min(v);
    let value = if conditional_integral(a, b, r, s) && !(x == 0. && y == 0.) {
        gaussian_tail::value_from_margins([a, b], r, s, cond, pa, (gap > 0.).then_some(base), 0.)
    } else {
        gaussian_primal(a, b, r, s)
    };
    value.clamp(base, pa)
}

fn gaussian_primal(a: f64, b: f64, rho: f64, complement: f64) -> f64 {
    if a == 0. && b == 0. {
        return complement.atan2(-rho) / std::f64::consts::TAU;
    }
    if conditional_integral(a, b, rho, complement) {
        return gaussian_tail::value(a, b, rho, complement, 0.);
    }
    const X: [f64; 10] = [
        0.9931285991850949,
        0.9639719272779138,
        0.912_234_428_251_326,
        0.8391169718222188,
        0.7463319064601508,
        0.636_053_680_726_515,
        0.5108670019508271,
        0.37370608871541955,
        0.2277858511416451,
        0.07652652113349733,
    ];
    const W: [f64; 10] = [
        0.017614007139152118,
        0.04060142980038694,
        0.06267204833410906,
        0.08327674157670475,
        0.1019301198172404,
        0.1181945319615184,
        0.13168863844917663,
        0.14209610931838205,
        0.14917298647260375,
        0.15275338713072585,
    ];
    if rho >= 0.925 {
        let (h, k) = (-a, -b);
        let hk = h * k;
        let ass = (1.0 - rho) * (1.0 + rho);
        let aa = ass.sqrt();
        let (bsqrt, max_hk) = if h >= k { (h - k, h) } else { (k - h, k) };
        let bs = bsqrt * bsqrt;
        let c = (4.0 - hk) / 8.0;
        let d = (12.0 - hk) / 16.0;
        let asr = -(bs / ass + hk) * 0.5;
        let mut value = 0.0;
        if asr > -100.0 {
            value += aa
                * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
        }
        if (-hk) < 100.0 {
            value -= (-hk * 0.5).exp()
                * (2.0 * std::f64::consts::PI).sqrt()
                * (-bsqrt / aa).norm_cdf()
                * bsqrt
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let half_a = aa * 0.5;
        for i in 0..10 {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let xs = half_a * (1.0 - sign * X[i]);
                let xs2 = xs * xs;
                let rs = (1.0 - xs2).sqrt();
                let ar = -(bs / xs2 + hk) * 0.5;
                if ar > -100.0 {
                    value += W[i]
                        * half_a
                        * ar.exp()
                        * (((-hk * xs2 / (2.0 * (1.0 + rs) * (1.0 + rs))).exp() / rs)
                            - (1.0 + c * xs2 * (1.0 + d * xs2)));
                }
            }
        }
        value /= -(2.0 * std::f64::consts::PI);
        value += (-max_hk).norm_cdf();
        return value;
    }
    let angle = rho.atan2(complement);
    let half_ab2 = 0.5 * (a * a + b * b);
    let mut sum = 0.0;
    for i in 0..10 {
        for &sign in &[-1.0_f64, 1.0_f64] {
            let x = sign * X[i];
            let theta = angle * (1.0 - x) * 0.5;
            let s = theta.sin();
            let denom = 1.0 - s * s;
            let exponent = (s * a * b - half_ab2) / denom;
            sum += exponent.exp() * W[i];
        }
    }
    a.norm_cdf() * b.norm_cdf() + angle * sum / (4.0 * std::f64::consts::PI)
}
pub fn inv_norm_cdf_f64(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0);
    let a = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    let b = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    let c = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    let d = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let pl = 0.02425;
    let ph = 1.0 - pl;
    let mut x;
    if p < pl || p > ph {
        let (q, sign) = if p < pl {
            ((-2.0 * p.ln()).sqrt(), 1.0)
        } else {
            ((-2.0 * (1.0 - p).ln()).sqrt(), -1.0)
        };
        let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        x = sign * num / den;
    } else {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q;
        let den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0;
        x = num / den;
    }
    if p < 1e-280 {
        // Ordinary CDF residuals are quantized on the subnormal grid.
        let lp = p.ln();
        for _ in 0..2 {
            let (log_cdf, slope) = gaussian_tail::lower(x);
            x -= (log_cdf - lp) / slope;
        }
        return x;
    }
    for _ in 0..2 {
        let e = if x.abs() < 0.25 {
            // Near the median the common 1/2 is much larger than the
            // quantile displacement. Remove it before rounding the residual.
            0.5 * libm::erf(x * std::f64::consts::FRAC_1_SQRT_2) - (p - 0.5)
        } else if x > 0.0 {
            (1.0 - p) - norm_cdf_f64(-x)
        } else {
            norm_cdf_f64(x) - p
        };
        let pdf = norm_pdf_f64(x);
        if pdf > 0.0 {
            x -= e / pdf;
        }
    }
    x
}

/// Fallible inverse-normal adapter for service boundaries.  Endpoints are
/// rejected rather than being silently clamped (the mathematical values are
/// signed infinities and have no finite AD Jacobian).
pub fn try_inv_norm_cdf_f64(p: f64) -> Result<f64, MathError> {
    if p.is_nan() || !p.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if p <= 0.0 || p >= 1.0 {
        return Err(MathError::NotBracketed);
    }
    Ok(inv_norm_cdf_f64(p))
}

/// Checked generic inverse-normal adapter.  Forward scalars validate every
/// stored lane before the IFT lift; reverse scalars retain their primal-only
/// validity contract through [`Real::all_lanes_finite`].
pub fn try_inv_norm_cdf<T: Real>(p: T) -> Result<T, MathError> {
    if !p.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    let root = try_inv_norm_cdf_f64(p.val())?;
    if T::derivative_order() == 0 {
        return Ok(T::from_f64(root));
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let out = inverse_normal_jet(p, root);
        out.all_lanes_finite()
            .then_some(out)
            .ok_or(MathError::NonFiniteEvaluation)
    })
}

pub fn inv_norm_cdf<T: Real>(p: T) -> T {
    if p.val().is_nan() || !p.val().is_finite() {
        return T::from_f64(if p.val().is_nan() {
            f64::NAN
        } else if p.val().is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        });
    }
    if p.val() <= 0.0 {
        return T::from_f64(f64::NEG_INFINITY);
    }
    if p.val() >= 1.0 {
        return T::from_f64(f64::INFINITY);
    }
    let root = match try_inv_norm_cdf_f64(p.val()) {
        Ok(root) => root,
        Err(_) => return T::from_f64(f64::NAN),
    };
    inverse_normal_jet(p, root)
}

fn inverse_normal_jet<T: Real>(p: T, root: f64) -> T {
    let log_inverse_pdf = 0.5 * root * root + 0.5 * std::f64::consts::TAU.ln();
    let gradient = ScaledJetCoeff::from_log_product(1., log_inverse_pdf);
    if T::derivative_order() > 2 {
        // Q^(n) = P_n(Q) / φ(Q)^n. Apply 1/φ to the probability
        // increment first so proportional tail risks stay representable.
        let u = T::sum_products(&[(gradient, [p - p.val()])]);
        let cubic = (1. + 2. * root * root) / 6.;
        let mut y = T::from_f64(root) + u + u * u * (u * cubic + 0.5 * root);
        if T::derivative_order() > 3 {
            // P_1 = 1, P_{n+1} = P_n' + n z P_n.
            let mut poly = vec![1., 0., 2.];
            let mut term = u * u * u / 6.;
            for n in 3..T::derivative_order() {
                let mut next = vec![0.; n + 1];
                for (i, &v) in poly.iter().enumerate() {
                    if i > 0 {
                        next[i - 1] += i as f64 * v;
                    }
                    next[i + 1] += n as f64 * v;
                }
                term *= u / (n + 1) as f64;
                y += term * next.iter().rev().fold(0., |r, &v| r * root + v);
                poly = next;
            }
        }
        return y;
    }
    let hessian =
        ScaledJetCoeff::from_f64(root * gradient.hi * gradient.hi).scale_exp2(2 * gradient.exp2);
    T::lift_jet2(
        &[p],
        root,
        &Jet2Term {
            grad: [gradient],
            hess: [[hessian]],
        },
    )
}

fn norm_cdf_f64(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}
