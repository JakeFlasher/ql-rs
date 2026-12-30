use super::{ForwardDynamics, ForwardStep, MarketModelError, SwapRateStep, TenorCovariance};
use ql_ad::Real;

/// Bond held over each evolution interval (indices in the tenor grid).
#[derive(Clone, Copy, Debug)]
pub enum BondMeasure<'a> {
    Terminal,
    /// The earliest non-expired bond at the observation, plus an offset,
    /// capped at the terminal bond. Offset zero is the money-market roll.
    Rolling(usize),
    Specified(&'a [usize]),
}

/// Observations may subdivide a rate period, but cannot skip a fixing.
/// Financial accrual factors are supplied separately, not inferred from time.
#[derive(Clone, Debug)]
pub struct TenorEvolutionGrid {
    tenor: Vec<f64>,
    observations: Vec<f64>,
    alive: Vec<usize>,
}

pub(super) fn check_rate_times(tenor: &[f64]) -> Result<(), MarketModelError> {
    if tenor.iter().any(|t| !t.is_finite() || *t < 0.) || tenor.windows(2).any(|p| p[0] >= p[1]) {
        return Err(MarketModelError::Domain);
    }
    Ok(())
}

impl TenorEvolutionGrid {
    pub fn new(tenor: &[f64], observations: &[f64]) -> Result<Self, MarketModelError> {
        if tenor.len() < 2 || observations.is_empty() {
            return Err(MarketModelError::Shape);
        }
        check_rate_times(tenor)?;
        let (mut begin, mut i) = (0., 0);
        let mut alive = Vec::with_capacity(observations.len());
        for &end in observations {
            if !end.is_finite() || end <= begin {
                return Err(MarketModelError::Domain);
            }
            while i < tenor.len() && tenor[i] <= begin {
                i += 1;
            }
            if i >= tenor.len() - 1 || end > tenor[i] {
                return Err(MarketModelError::Index);
            }
            alive.push(i);
            begin = end;
        }
        Ok(Self {
            tenor: tenor.to_vec(),
            observations: observations.to_vec(),
            alive,
        })
    }

    pub fn tenor(&self) -> &[f64] {
        &self.tenor
    }
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }
    pub fn first_alive(&self) -> &[usize] {
        &self.alive
    }

    pub fn numeraires(&self, measure: BondMeasure<'_>) -> Result<Vec<usize>, MarketModelError> {
        let n = self.tenor.len() - 1;
        match measure {
            BondMeasure::Terminal => Ok(vec![n; self.alive.len()]),
            BondMeasure::Rolling(offset) if offset <= n => Ok(self
                .alive
                .iter()
                .map(|&i| i.saturating_add(offset).min(n))
                .collect()),
            BondMeasure::Specified(b) if b.len() != self.alive.len() => {
                Err(MarketModelError::Shape)
            }
            BondMeasure::Specified(b)
                if b.iter()
                    .zip(&self.alive)
                    .all(|(&j, &i)| (i..=n).contains(&j)) =>
            {
                Ok(b.to_vec())
            }
            _ => Err(MarketModelError::Index),
        }
    }

    /// Associate pre-integrated roots with their exact intervals. The caller
    /// provides the integrals; dimensions and reset/numeraire indices are checked.
    pub fn bind<T: Real>(
        self,
        steps: Vec<ForwardStep<T>>,
    ) -> Result<ForwardEvolution<T>, MarketModelError> {
        self.check_steps(&steps, ForwardStep::accruals, ForwardStep::first_alive)?;
        Ok(TenorEvolution { grid: self, steps })
    }

    /// Bind swap-rate roots without freezing them into forward-rate coordinates.
    pub fn bind_swap_rates<T: Real>(
        self,
        steps: Vec<SwapRateStep<T>>,
    ) -> Result<SwapRateEvolution<T>, MarketModelError> {
        self.check_steps(&steps, SwapRateStep::accruals, SwapRateStep::first_alive)?;
        Ok(TenorEvolution { grid: self, steps })
    }

    fn check_steps<S>(
        &self,
        steps: &[S],
        accruals: fn(&S) -> &[f64],
        first: fn(&S) -> usize,
    ) -> Result<(), MarketModelError> {
        if self.alive.len() != steps.len()
            || accruals(&steps[0]).len() != self.tenor.len() - 1
            || steps.iter().any(|s| accruals(s) != accruals(&steps[0]))
        {
            return Err(MarketModelError::Shape);
        }
        if steps.iter().zip(&self.alive).any(|(s, &i)| first(s) != i) {
            return Err(MarketModelError::Index);
        }
        Ok(())
    }

    /// Build the integrated, optionally rank-reduced forward roots, with no
    /// extra sqrt(dt) multiplier. Correlation buckets need not be grid nodes.
    pub fn forward_model(
        self,
        accruals: &[f64],
        dynamics: ForwardDynamics<f64>,
        covariance: &TenorCovariance<f64>,
        factors: usize,
        measure: BondMeasure<'_>,
    ) -> Result<ForwardEvolution<f64>, MarketModelError> {
        let n = self.tenor.len() - 1;
        if accruals.len() != n || covariance.reset_times() != &self.tenor[..n] {
            return Err(MarketModelError::Shape);
        }
        let mut steps = Vec::with_capacity(self.alive.len());
        let mut begin = 0.;
        for ((&end, &i), b) in self
            .observations
            .iter()
            .zip(&self.alive)
            .zip(self.numeraires(measure)?)
        {
            let root = covariance.factor_root(begin, end, factors)?;
            steps.push(ForwardStep::new(
                accruals,
                dynamics.clone(),
                factors,
                &root,
                i,
                b,
            )?);
            begin = end;
        }
        self.bind(steps)
    }
}

/// A checked sequence of rate evolutions. An exercise between nodes must
/// be added to the grid before integrating the model, not rounded to a fixing.
#[derive(Clone, Debug)]
pub struct TenorEvolution<S> {
    grid: TenorEvolutionGrid,
    steps: Vec<S>,
}
pub type ForwardEvolution<T> = TenorEvolution<ForwardStep<T>>;
pub type SwapRateEvolution<T> = TenorEvolution<SwapRateStep<T>>;

impl<S> TenorEvolution<S> {
    pub fn grid(&self) -> &TenorEvolutionGrid {
        &self.grid
    }
    /// Integrated steps in observation order, including the numeraire of each interval.
    pub fn steps(&self) -> &[S] {
        &self.steps
    }
    pub fn intervals(&self) -> impl ExactSizeIterator<Item = (f64, &S)> {
        self.grid.observations.iter().copied().zip(&self.steps)
    }
    pub fn steps_through(&self, exercise: f64) -> Result<&[S], MarketModelError> {
        if exercise == 0. {
            return Ok(&[]);
        }
        if !exercise.is_finite() || exercise < 0. {
            return Err(MarketModelError::Domain);
        }
        self.grid
            .observations
            .binary_search_by(|t| t.total_cmp(&exercise))
            .map(|i| &self.steps[..=i])
            .map_err(|_| MarketModelError::Index)
    }
}
