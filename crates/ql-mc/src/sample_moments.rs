//! Mean and sampling error of independent Monte Carlo replicates.
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SampleError {
    #[error("sample must be finite")]
    NonFinite,
    #[error("insufficient observations for the requested sample statistic")]
    TooFew,
    #[error("unrepresentable Monte Carlo statistic")]
    Numerical,
}

/// Welford mean and dispersion in power-of-two units. No square of a
/// cash-denominated observation is needed. Supply independent path values,
/// independent antithetic-pair means, or independent scramble means.
#[derive(Clone, Copy, Debug, Default)]
pub struct MonteCarloMoments {
    count: usize,
    mean: f64,
    unit: f64,
    ssq: f64,
}
impl MonteCarloMoments {
    pub fn push(&mut self, x: f64) -> Result<(), SampleError> {
        if !x.is_finite() {
            return Err(SampleError::NonFinite);
        }
        let next = self.count.checked_add(1).ok_or(SampleError::Numerical)?;
        let unit =
            f64::from_bits(x.abs().to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
        if unit > self.unit {
            let ratio = self.unit / unit;
            self.mean *= ratio;
            self.ssq = (self.ssq * ratio) * ratio;
            self.unit = unit;
        }
        let d = x / self.unit - self.mean;
        let dm = d / next as f64;
        self.ssq += (self.count as f64 * dm) * d;
        self.mean += dm;
        self.count = next;
        Ok(())
    }
    pub fn count(&self) -> usize {
        self.count
    }
    /// Mean of one or more observations; no statistical independence is
    /// implied by this arithmetic average.
    pub fn sample_mean(&self) -> Result<f64, SampleError> {
        if self.count == 0 {
            return Err(SampleError::TooFew);
        }
        let m = self.unit * self.mean;
        if m.is_finite() {
            Ok(m)
        } else {
            Err(SampleError::Numerical)
        }
    }
    /// Sample mean and standard error of that mean, in the input units.
    pub fn estimate(&self) -> Result<(f64, f64), SampleError> {
        if self.count < 2 {
            return Err(SampleError::TooFew);
        }
        let n = self.count as f64;
        let se = self.unit * ((n / (n - 1.)) * (self.ssq / n) / n).sqrt();
        let mean = self.unit * self.mean;
        if mean.is_finite() && se.is_finite() {
            Ok((mean, se))
        } else {
            Err(SampleError::Numerical)
        }
    }
}
