use super::{
    MarketModelError,
    factors::{check_bucket, factor_reduced_root},
};
use ql_ad::Real;
use ql_vol::AbcdFunction;

type Result<T> = std::result::Result<T, MarketModelError>;

/// Instantaneous forward-rate volatilities and piecewise-constant correlations
/// on the evolution clock. Reset times are not financial accrual fractions.
#[derive(Clone, Debug)]
pub struct TenorCovariance<T: Real> {
    resets: Vec<f64>,
    scales: Vec<T>,
    shape: Option<AbcdFunction<T>>,
    ends: Vec<f64>,
    correlations: Vec<T>,
}

impl<T: Real> TenorCovariance<T> {
    /// Fixing times of the rates represented by the covariance rows.
    pub fn reset_times(&self) -> &[f64] {
        &self.resets
    }

    /// Flat volatility per rate. The concatenated N×N row-major matrices
    /// apply on successive intervals from zero up to the supplied bucket ends.
    /// A fixed rate can have either an ordinary correlation row or a zero row.
    pub fn flat(resets: &[f64], levels: &[T], ends: &[f64], correlations: &[T]) -> Result<Self> {
        Self::new(resets, levels, None, ends, correlations)
    }

    /// Rate `i` has volatility `scale[i] × abcd(reset[i] − t)` until fixing.
    pub fn abcd(
        resets: &[f64],
        shape: AbcdFunction<T>,
        scales: &[T],
        ends: &[f64],
        correlations: &[T],
    ) -> Result<Self> {
        AbcdFunction::validate(shape.a, shape.b, shape.c, shape.d)
            .map_err(|_| MarketModelError::Domain)?;
        Self::new(resets, scales, Some(shape), ends, correlations)
    }

    fn new(
        resets: &[f64],
        scales: &[T],
        shape: Option<AbcdFunction<T>>,
        ends: &[f64],
        correlations: &[T],
    ) -> Result<Self> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = resets.len();
            let size = n.checked_mul(n).ok_or(MarketModelError::Shape)?;
            if n == 0
                || ends.is_empty()
                || scales.len() != n
                || size.checked_mul(ends.len()) != Some(correlations.len())
            {
                return Err(MarketModelError::Shape);
            }
            if resets.iter().any(|&v| !v.is_finite() || v < 0.0)
                || resets.windows(2).any(|p| p[0] >= p[1])
                || ends.iter().any(|&v| !v.is_finite() || v <= 0.0)
                || ends.windows(2).any(|p| p[0] >= p[1])
                || scales
                    .iter()
                    .any(|s| !s.all_lanes_finite() || s.val() < 0.0)
                || correlations.iter().any(|r| !r.all_lanes_finite())
            {
                return Err(MarketModelError::Domain);
            }
            let mut correlations = correlations.to_vec();
            let mut begin = 0.0;
            for (m, &end) in correlations.chunks_exact_mut(size).zip(ends) {
                check_bucket(n, m)?;
                for i in 0..n {
                    let v = m[i * n + i];
                    let inactive = resets[i] <= begin && v.val() == 0.0;
                    if v.has_nonzero_derivative_lanes()
                        || (inactive
                            && (0..n).any(|j| m[i * n + j].val() != 0. || m[j * n + i].val() != 0.))
                        || (!inactive && (v.val() - 1.0).abs() > 32.0 * f64::EPSILON)
                    {
                        return Err(MarketModelError::Domain);
                    }
                    m[i * n + i] = if inactive { T::zero() } else { T::one() };
                    for j in i + 1..n {
                        // Price the symmetric part, including its quote tangents.
                        m[i * n + j] += (m[j * n + i] - m[i * n + j]) * 0.5;
                        if !m[i * n + j].all_lanes_finite() {
                            return Err(MarketModelError::Numerical);
                        }
                    }
                }
                begin = end;
            }
            Ok(Self {
                resets: resets.to_vec(),
                scales: scales.to_vec(),
                shape,
                ends: ends.to_vec(),
                correlations,
            })
        })
    }

    /// Integrated N×N covariance on `[start,end]`. Each rate stops at its own
    /// reset; no unquoted live correlation bucket is extrapolated.
    pub fn integrated_covariance(&self, start: f64, end: f64) -> Result<Vec<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !start.is_finite() || !end.is_finite() || start < 0.0 || end < start {
                return Err(MarketModelError::Domain);
            }
            let n = self.resets.len();
            let mut out = vec![T::zero(); n * n];
            let stop = end.min(self.resets[n - 1]);
            if start >= stop {
                return Ok(out);
            }
            if stop > self.ends[self.ends.len() - 1] {
                return Err(MarketModelError::Domain);
            }
            let mut lo = start;
            let first = self.ends.partition_point(|&t| t <= start);
            for b in first..self.ends.len() {
                let hi = self.ends[b].min(stop);
                let alive = self.resets.partition_point(|&t| t <= lo);
                for i in alive..n {
                    // For j >= i the earlier reset is i.
                    let cap = hi.min(self.resets[i]);
                    for j in i..n {
                        let amount = match self.shape {
                            None => T::from_f64(cap - lo),
                            Some(f) => f
                                .covariance(
                                    T::from_f64(lo),
                                    T::from_f64(cap),
                                    T::from_f64(self.resets[i]),
                                    T::from_f64(self.resets[j]),
                                )
                                .map_err(|_| MarketModelError::Numerical)?,
                        };
                        if !amount.all_lanes_finite() || amount.val() < 0.0 {
                            return Err(MarketModelError::Numerical);
                        }
                        // Split a positive time integral between the scales. Forming
                        // vol_i*vol_j first can overflow even for finite variances.
                        let r = amount.val().sqrt();
                        let cov = if r > 0.0 {
                            (self.scales[i] * r) * (self.scales[j] * (amount / r))
                        } else {
                            self.scales[i] * (self.scales[j] * amount)
                        };
                        let pos = i * n + j;
                        out[pos] += cov * self.correlations[b * n * n + pos];
                        if !out[pos].all_lanes_finite() {
                            return Err(MarketModelError::Numerical);
                        }
                        out[j * n + i] = out[pos];
                    }
                }
                if hi == stop {
                    break;
                }
                lo = hi;
            }
            Ok(out)
        })
    }
}

impl TenorCovariance<f64> {
    /// Integrated step loadings, row-major N×factors. Rank selection and PCA
    /// choose a basis and are deliberately not differentiated.
    pub fn factor_root(&self, start: f64, end: f64, factors: usize) -> Result<Vec<f64>> {
        let c = self.integrated_covariance(start, end)?;
        factor_reduced_root(self.resets.len(), factors, &c)
    }
}
