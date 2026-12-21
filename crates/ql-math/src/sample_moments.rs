//! Mean and sampling error of independent Monte Carlo replicates.
use thiserror::Error;

/// Power-of-two unit for a finite observation, including zero and subnormals.
pub(crate) fn magnitude_unit(x: f64) -> f64 {
    f64::from_bits(x.abs().to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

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
        let unit = magnitude_unit(x);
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

/// Price and sampling error with optional antithetic draws. Supply each pair
/// consecutively. A final unpaired draw contributes to the price and variance.
#[derive(Default)]
pub struct AntitheticStats {
    antithetic: bool,
    raw_sum: f64,
    raw_count: usize,
    observations: MonteCarloMoments,
    half_diffs: MonteCarloMoments,
    pending_first: Option<f64>,
}

impl AntitheticStats {
    pub fn new(antithetic: bool) -> Self {
        Self {
            antithetic,
            ..Self::default()
        }
    }

    pub fn push(&mut self, value: f64) -> Result<(), SampleError> {
        if !value.is_finite() {
            return Err(SampleError::NonFinite);
        }
        self.raw_count = self
            .raw_count
            .checked_add(1)
            .ok_or(SampleError::Numerical)?;
        self.raw_sum += value;
        if !self.antithetic {
            return self.observations.push(value);
        }
        if let Some(first) = self.pending_first.take() {
            self.half_diffs.push(first.midpoint(-value))?;
            self.observations.push(first.midpoint(value))?;
        } else {
            self.pending_first = Some(value);
        }
        Ok(())
    }

    /// Path-order mean and estimated standard error. One independent draw or
    /// a single antithetic pair uses the pricing convention of zero error.
    pub fn finish(self) -> Result<(f64, f64), SampleError> {
        if self.raw_count == 0 {
            return Err(SampleError::TooFew);
        }
        let n = self.raw_count as f64;
        let mean = if self.raw_sum.is_finite() {
            self.raw_sum / n
        } else {
            // The raw total can overflow even for identical finite payoffs.
            let m = self.observations.sample_mean()?;
            self.pending_first
                .map_or(m, |last| m + last.midpoint(-m) * (2.0 / n))
        };
        let k = self.observations.count();
        let se = match (self.pending_first, k) {
            (Some(last), 1) => {
                // With one pair, estimate its variance from the singleton
                // contrast. Subtract first to retain small differences.
                let pair = self.observations.sample_mean()?;
                let contrast = pair - last;
                let half_diff = self.half_diffs.sample_mean()?;
                let scale = contrast
                    .abs()
                    .max(half_diff.abs())
                    .clamp(f64::MIN_POSITIVE, f64::MAX);
                let a = if contrast.is_finite() {
                    contrast / scale
                } else {
                    pair / scale - last / scale
                }
                .powi(2);
                let b = (half_diff / scale).powi(2);
                scale * ((2.5 * a - 1.5 * b).max(0.5 * (a + b)) / 9.0).sqrt()
            }
            (_, 0 | 1) => 0.0,
            (None, _) => self.observations.estimate()?.1,
            (Some(_), _) => {
                // For n = 2k + 1, n² Var(mean) = (4k + 1) Var(pair) + E[half_diff²].
                let k = k as f64;
                let pair_se = self.observations.estimate()?.1;
                let diffs = self.half_diffs;
                let tail_se = (diffs.unit / n) * diffs.mean.hypot((diffs.ssq / k).sqrt());
                (pair_se * (((4.0 * k + 1.0) * k).sqrt() / n)).hypot(tail_se)
            }
        };
        if !mean.is_finite() || !se.is_finite() {
            return Err(SampleError::Numerical);
        }
        Ok((mean, se))
    }
}
