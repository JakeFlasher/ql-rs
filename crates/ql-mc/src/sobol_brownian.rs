//! Reusable Sobol paths of independent Brownian factors on a supplied time grid.
use crate::{
    BridgeError, BridgeOrdering, BridgeUnits, FactorBrownianBridge, MAX_SOBOL_DIMENSION, QmcError,
    QuantLibBurleySobol, SobolFamily, SobolGenerator, SobolNormalization,
};
use thiserror::Error;

/// Sobol uses the first nonzero Gray rank and left-endpoint normalization;
/// Burley uses the reference group scramble and midpoint normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrownianSequence {
    Sobol {
        family: SobolFamily,
        direction_seed: u32,
    },
    Burley {
        family: SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SobolPathError {
    #[error(transparent)]
    Sequence(#[from] QmcError),
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    #[error("no remaining step; draw a path first")]
    NoPendingStep,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Raw(SobolGenerator),
    Burley(QuantLibBurleySobol),
}

/// `next_path` draws and bridges all coordinates once. Its borrowed output
/// is time-major (factor contiguous), also available stepwise via `next_step`.
/// There is no correlation transform and no likelihood weighting.
#[derive(Debug, Clone, PartialEq)]
pub struct SobolBrownianGenerator {
    source: Source,
    plan: FactorBrownianBridge,
    units: BridgeUnits,
    normals: Vec<f64>,
    path: Vec<f64>,
    scratch: Vec<f64>,
    step: usize,
}

impl SobolBrownianGenerator {
    pub fn try_new(
        factors: usize,
        times: Vec<f64>,
        ordering: BridgeOrdering,
        units: BridgeUnits,
        sequence: BrownianSequence,
    ) -> Result<Self, SobolPathError> {
        let dim = factors
            .checked_mul(times.len())
            .filter(|&n| (1..=MAX_SOBOL_DIMENSION).contains(&n))
            .ok_or(QmcError::InvalidDimension)?;
        let step = times.len();
        let plan = FactorBrownianBridge::try_new(factors, times, ordering)?;
        let source = match sequence {
            BrownianSequence::Sobol {
                family,
                direction_seed,
            } => Source::Raw(SobolGenerator::try_with_family(
                dim,
                family,
                direction_seed,
            )?),
            BrownianSequence::Burley {
                family,
                direction_seed,
                scramble_seed,
            } => Source::Burley(QuantLibBurleySobol::try_with_family(
                dim,
                family,
                direction_seed,
                scramble_seed,
            )?),
        };
        Ok(Self {
            source,
            units,
            normals: vec![0.; dim],
            path: vec![0.; dim],
            scratch: vec![0.; plan.scratch_len()],
            plan,
            step,
        })
    }
    pub fn factors(&self) -> usize {
        self.plan.factors()
    }
    pub fn times(&self) -> &[f64] {
        self.plan.times()
    }
    /// Zero-based ordinal of the next draw. MAX is the exhausted cursor.
    pub fn next_ordinal(&self) -> u32 {
        match &self.source {
            Source::Raw(raw) => raw.index as u32,
            Source::Burley(src) => src.next_ordinal(),
        }
    }

    /// Discard any unread steps and set the next path ordinal. Zero restarts.
    pub fn seek(&mut self, next_ordinal: u32) -> Result<(), SobolPathError> {
        match &mut self.source {
            Source::Raw(raw) => raw.try_seek(next_ordinal)?,
            Source::Burley(src) => src.seek(next_ordinal),
        }
        self.step = self.plan.times().len();
        Ok(())
    }

    pub(crate) fn reseed_burley(&mut self, seed: u32, skip: u32) -> Result<(), SobolPathError> {
        let Source::Burley(src) = &mut self.source else {
            return Err(QmcError::InvalidState.into());
        };
        src.reseed(seed)?;
        self.seek(skip)
    }

    /// Discards previous unread steps. On failure no new path is drawable
    /// and the ordinal remains unchanged.
    pub fn next_path(&mut self) -> Result<&[f64], SobolPathError> {
        self.step = self.plan.times().len();
        let ordinal = self.next_ordinal();
        match &mut self.source {
            Source::Raw(src) => {
                src.try_next_uniform(SobolNormalization::LeftEndpoint, &mut self.normals)?;
                // Every coordinate of a nonzero rank on these digital nets is
                // strictly interior, including under left-endpoint mapping.
                for u in &mut self.normals {
                    *u = ql_math::inv_norm_cdf_f64(*u);
                }
            }
            Source::Burley(src) => src.next_normal_point(&mut self.normals)?,
        }
        if let Err(e) = self.plan.transform_with_scratch(
            &self.normals,
            &mut self.path,
            &mut self.scratch,
            self.units,
        ) {
            self.seek(ordinal)?;
            return Err(e.into());
        }
        self.step = 0;
        Ok(&self.path)
    }
    /// Reads the next row of a successful draw, without advancing the
    /// underlying sequence. A bad buffer does not consume a step.
    pub fn next_step(&mut self, out: &mut [f64]) -> Result<(), SobolPathError> {
        let f = self.factors();
        if out.len() != f {
            return Err(BridgeError::BufferLength.into());
        }
        if self.step == self.times().len() {
            return Err(SobolPathError::NoPendingStep);
        }
        let j = self.step * f;
        out.copy_from_slice(&self.path[j..j + f]);
        self.step += 1;
        Ok(())
    }
}
