use super::{
    ForwardEvolution, ForwardScheme, MarketModelError, MarketModelPath, SwapRateEvolution,
    TenorEvolutionGrid, TerminalForwardScheme,
};
use ql_ad::Real;

/// A Markov evolution on the live tenor curve. Copying a path at an observation
/// retains both its realized fixings and the holdings of its numeraire portfolio.
#[derive(Clone, Copy, Debug)]
pub enum MarketModelDriver<'a, T: Real> {
    Forward(&'a ForwardEvolution<T>, ForwardScheme),
    Terminal(&'a ForwardEvolution<T>, TerminalForwardScheme),
    Balland(&'a ForwardEvolution<T>),
    SwapRate(&'a SwapRateEvolution<T>, ForwardScheme),
}
impl<'a, T: Real> MarketModelDriver<'a, T> {
    pub fn grid(self) -> &'a TenorEvolutionGrid {
        match self {
            Self::Forward(m, _) | Self::Terminal(m, _) | Self::Balland(m) => m.grid(),
            Self::SwapRate(m, _) => m.grid(),
        }
    }
    pub fn accruals(self) -> &'a [f64] {
        match self {
            Self::Forward(m, _) | Self::Terminal(m, _) | Self::Balland(m) => {
                m.steps()[0].accruals()
            }
            Self::SwapRate(m, _) => m.steps()[0].accruals(),
        }
    }
    pub fn factors(self, interval: usize) -> Result<usize, MarketModelError> {
        match self {
            Self::Forward(m, _) | Self::Terminal(m, _) | Self::Balland(m) => {
                m.steps().get(interval).map(|s| s.factors())
            }
            Self::SwapRate(m, _) => m.steps().get(interval).map(|s| s.factors()),
        }
        .ok_or(MarketModelError::Index)
    }
    pub(super) fn philox_offsets(self, intervals: usize) -> Result<Vec<u32>, MarketModelError> {
        let mut offsets = Vec::with_capacity(intervals);
        let mut chunks = 0u64;
        for h in 0..intervals {
            offsets.push(u32::try_from(chunks).map_err(|_| MarketModelError::Shape)?);
            chunks = chunks
                .checked_add(self.factors(h)?.div_ceil(4) as u64)
                .ok_or(MarketModelError::Shape)?;
        }
        if chunks > u32::MAX as u64 + 1 {
            return Err(MarketModelError::Shape);
        }
        Ok(offsets)
    }

    pub(super) fn advance_philox(
        self,
        path: &mut MarketModelPath<'_, T>,
        interval: usize,
        rng: &ql_math::PhiloxRng,
        stream: u64,
        offset: u32,
        z: &mut Vec<f64>,
    ) -> Result<(), MarketModelError> {
        z.resize(self.factors(interval)?, 0.);
        for (j, chunk) in z.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&rng.normal4(stream, offset + j as u32)[..chunk.len()]);
        }
        self.advance(path, interval, z)
    }

    /// Advance precisely the interval beginning at the current path time.
    /// A snapshot at observation h must resume from the following slab, not h.
    pub fn advance(
        self,
        path: &mut MarketModelPath<'_, T>,
        interval: usize,
        normals: &[f64],
    ) -> Result<(), MarketModelError> {
        let obs = self.grid().observations();
        let &end = obs.get(interval).ok_or(MarketModelError::Index)?;
        let start = if interval == 0 { 0. } else { obs[interval - 1] };
        if path.time() != start || path.rate_times() != self.grid().tenor() {
            return Err(MarketModelError::Index);
        }
        match self {
            Self::Forward(m, s) => path.advance(end, &m.steps()[interval], normals, s),
            Self::Terminal(m, s) => path.advance_terminal(end, &m.steps()[interval], normals, s),
            Self::Balland(m) => path.advance_balland(end, &m.steps()[interval], normals),
            Self::SwapRate(m, s) => path.advance_swap_rates(end, &m.steps()[interval], normals, s),
        }
    }
}
