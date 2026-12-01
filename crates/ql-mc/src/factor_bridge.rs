//! Brownian-bridge transformation of independent Gaussian variates. Output
//! is time-major: entry `step * factors + factor` is the increment for that factor.
use crate::BrownianBridge;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum BridgeError {
    #[error("Brownian bridge times must be finite, strictly increasing and positive")]
    InvalidGrid,
    #[error("invalid Brownian bridge factor or path dimension")]
    InvalidDimension,
    #[error("invalid Brownian bridge buffer length")]
    BufferLength,
    #[error("nonfinite Brownian bridge input or increment")]
    NonFinite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeOrdering {
    Factors,
    Steps,
    Diagonal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeUnits {
    /// Increments of W, with variance equal to the interval length.
    Physical,
    /// Increments divided by sqrt(dt), each with variance one.
    Normalized,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorBrownianBridge {
    bridge: BrownianBridge,
    sqrt_dt: Vec<f64>,
    factors: usize,
    dimension: usize,
    ordering: BridgeOrdering,
}

fn triangular(n: usize) -> usize {
    if n.is_multiple_of(2) {
        (n / 2) * (n + 1)
    } else {
        n * n.div_ceil(2)
    }
}

impl FactorBrownianBridge {
    pub fn try_new(
        factors: usize,
        times: Vec<f64>,
        ordering: BridgeOrdering,
    ) -> Result<Self, BridgeError> {
        let dimension = factors
            .checked_mul(times.len())
            .filter(|&d| d > 0 && d <= isize::MAX as usize / size_of::<f64>())
            .ok_or(BridgeError::InvalidDimension)?;
        let bridge = BrownianBridge::try_new(times)?;
        let mut last = 0.;
        let sqrt_dt = bridge
            .times
            .iter()
            .map(|&t| {
                let dt = t - last;
                last = t;
                dt.sqrt()
            })
            .collect();
        Ok(Self {
            bridge,
            sqrt_dt,
            factors,
            dimension,
            ordering,
        })
    }
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn factors(&self) -> usize {
        self.factors
    }
    pub fn times(&self) -> &[f64] {
        &self.bridge.times
    }
    pub fn scratch_len(&self) -> usize {
        self.dimension
    }

    // Number the antidiagonals from (factor=0,variate=0), visiting each
    // diagonal in decreasing factor order. No factors*steps address table.
    fn index(&self, f: usize, k: usize) -> usize {
        let n = self.times().len();
        match self.ordering {
            BridgeOrdering::Factors => f * n + k,
            BridgeOrdering::Steps => k * self.factors + f,
            BridgeOrdering::Diagonal => {
                let d = f + k;
                let p = n.min(self.factors);
                let q = n.max(self.factors);
                let before = if d <= p {
                    triangular(d)
                } else if d <= q {
                    triangular(p) + (d - p) * p
                } else {
                    self.dimension - triangular((n - 1) + self.factors - d)
                };
                before + (d.min(self.factors - 1) - f)
            }
        }
    }

    /// Source coordinates for one factor, in bridge construction order (first
    /// variate sets terminal W). None for a factor outside this plan.
    pub fn ordered_indices(
        &self,
        factor: usize,
    ) -> Option<impl ExactSizeIterator<Item = usize> + '_> {
        (factor < self.factors).then(|| (0..self.times().len()).map(move |k| self.index(factor, k)))
    }

    /// No allocations. Input and output lengths must equal `dimension()`, and
    /// scratch must have at least `scratch_len()` entries. This does not apply
    /// cross-factor correlations. Output remains unchanged if any increment fails.
    pub fn transform_with_scratch(
        &self,
        normals: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
        units: BridgeUnits,
    ) -> Result<(), BridgeError> {
        if normals.len() != self.dimension
            || out.len() != self.dimension
            || scratch.len() < self.dimension
        {
            return Err(BridgeError::BufferLength);
        }
        let n = self.times().len();
        let work = &mut scratch[..self.dimension];
        for (factor, line) in work.chunks_exact_mut(n).enumerate() {
            self.bridge
                .increments(|k| normals[self.index(factor, k)], line)?;
            if units == BridgeUnits::Normalized {
                for (v, dt) in line.iter_mut().zip(&self.sqrt_dt) {
                    *v /= dt;
                    if !v.is_finite() {
                        return Err(BridgeError::NonFinite);
                    }
                }
            }
        }
        for (k, step) in out.chunks_exact_mut(self.factors).enumerate() {
            for (f, v) in step.iter_mut().enumerate() {
                *v = work[f * n + k];
            }
        }
        Ok(())
    }
}
