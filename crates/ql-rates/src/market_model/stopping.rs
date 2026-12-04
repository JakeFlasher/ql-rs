//! Held-out least-squares exercise and a nested martingale dual, on a discrete
//! forward-market-model grid. Conditional bounds refer to the **cash marks**
//! of that model, not to realized delivery cash under a different dynamics.
mod regression;
mod risk;
use super::{
    ForwardEvolution, ForwardScheme, MarketExerciseKind, MarketExerciseSwap, MarketModelDriver,
    MarketModelError, MarketModelPath,
};
use ql_math::PhiloxRng;
use ql_mc::MonteCarloMoments;
use regression::Regression;
pub use risk::{MarketRiskEstimate, MarketStoppingRisk, MarketStoppingShock};
use std::ops::Range;

type Result<T> = std::result::Result<T, MarketModelError>;
fn finite(v: f64) -> Result<f64> {
    v.is_finite()
        .then_some(v)
        .ok_or(MarketModelError::Numerical)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketMcEstimate {
    pub mean: f64,
    /// Monte Carlo standard error across independent outer replicates,
    /// conditional on the trained policy. Excludes model and timestep error.
    pub standard_error: f64,
}
impl MarketMcEstimate {
    fn from_moments(stats: &MonteCarloMoments, base: f64) -> Result<Self> {
        let (mean, standard_error) = stats.estimate().map_err(|_| MarketModelError::Numerical)?;
        Ok(Self {
            mean: finite(base + mean)?,
            standard_error,
        })
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct MarketStoppingEstimate {
    /// Stopped exercise-date mark plus the initial swap PV for a cancellation.
    pub mark: MarketMcEstimate,
    /// Contractual cash including future delivery or retained coupons.
    pub physical: MarketMcEstimate,
    /// Fraction of outer paths electing each right; missing mass never exercises.
    pub exercise_probabilities: Vec<f64>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct MarketStoppingDual {
    pub policy: MarketStoppingEstimate,
    /// A martingale-dual upper in expectation for the discretized Snell mark;
    /// a finite sample need not exceed the sampled policy value.
    pub upper: MarketMcEstimate,
    /// Paired upper minus stopped cash mark, without clipping.
    pub gap: MarketMcEstimate,
    /// Maximum of the path's attainable marks, without a martingale correction.
    pub perfect_foresight: MarketMcEstimate,
}
#[derive(Clone, Copy)]
struct Observation {
    signed: f64,
    unit: f64,
    x: [f64; 4],
}
impl Observation {
    fn reward(self) -> f64 {
        self.signed.max(0.)
    }
}

/// Frozen continuation regressions and the market/contract to which they apply.
/// Four state variables (notice forward, effective par rate, end-bond price,
/// signed exercise mark in notice currency) generate linear and quadratic terms.
pub struct MarketStoppingPolicy<'a> {
    initial: MarketModelPath<'a, f64>,
    driver: MarketModelDriver<'a, f64>,
    contract: &'a MarketExerciseSwap<f64>,
    train_seed: u64,
    models: Vec<Regression>,
    // Number of completed evolution steps at each contractual tenor reset.
    nodes: Vec<usize>,
    counters: Vec<u32>,
    base: f64,
}
impl<'a> MarketStoppingPolicy<'a> {
    /// Train backward only on the supplied training stream. Regression uses
    /// column-pivoted QR with numerical rank selection and intercept-only
    /// fallback for constant data or too few independent observations.
    pub fn train(
        initial: &MarketModelPath<'a, f64>,
        evolution: &'a ForwardEvolution<f64>,
        contract: &'a MarketExerciseSwap<f64>,
        scheme: ForwardScheme,
        training_paths: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::train_driver(
            initial,
            MarketModelDriver::Forward(evolution, scheme),
            contract,
            training_paths,
            seed,
        )
    }
    /// Train and subsequently simulate under this same forward or swap-rate
    /// driver. A copied conditional path resumes the next absolute interval
    /// under the original state law, not a frozen forward approximation.
    pub fn train_driver(
        initial: &MarketModelPath<'a, f64>,
        driver: MarketModelDriver<'a, f64>,
        contract: &'a MarketExerciseSwap<f64>,
        training_paths: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::train_mode(initial, driver, contract, training_paths, seed, false)
    }

    /// Leave-one-out least-squares Monte Carlo ([Woo, Liu & Choi, §2](https://arxiv.org/abs/1810.02071)).
    /// At each backward date, a training path's election excludes that row
    /// from the notice-currency regression. Full fits are retained to decide
    /// on fresh paths, as in [`Self::train_driver`]. This is not a bound on
    /// training bias or a guarantee of better out-of-sample exercise. A
    /// multi-right schedule needs at least two training paths. Ill-conditioned
    /// deletions are refitted rather than divided by near-zero residual leverage.
    pub fn train_leave_one_out(
        initial: &MarketModelPath<'a, f64>,
        driver: MarketModelDriver<'a, f64>,
        contract: &'a MarketExerciseSwap<f64>,
        training_paths: usize,
        seed: u64,
    ) -> Result<Self> {
        if training_paths < 2 && contract.rights().len() > 1 {
            return Err(MarketModelError::Domain);
        }
        Self::train_mode(initial, driver, contract, training_paths, seed, true)
    }

    fn train_mode(
        initial: &MarketModelPath<'a, f64>,
        driver: MarketModelDriver<'a, f64>,
        contract: &'a MarketExerciseSwap<f64>,
        training_paths: usize,
        seed: u64,
        loo: bool,
    ) -> Result<Self> {
        if training_paths == 0 || initial.time() != 0. {
            return Err(MarketModelError::Domain);
        }
        if initial.rate_times() != driver.grid().tenor() || initial.accruals() != driver.accruals()
        {
            return Err(MarketModelError::Shape);
        }
        contract.validate_tenor(initial.forwards().len())?;
        let rights = contract.rights();
        let end = if contract.kind() == MarketExerciseKind::EnterCash
            || (rights.is_empty() && contract.kind() != MarketExerciseKind::Cancel)
        {
            rights.last().map_or(0, |r| r.notice + 1)
        } else {
            contract.end_reset()
        };
        let nodes = initial.rate_times()[..end]
            .iter()
            .map(|&t| {
                if t == 0. {
                    Ok(0)
                } else {
                    driver
                        .grid()
                        .observations()
                        .binary_search_by(|u| u.total_cmp(&t))
                        .map(|h| h + 1)
                        .map_err(|_| MarketModelError::Index)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = driver.philox_offsets(driver.grid().observations().len())?;
        let mut policy = Self {
            initial: initial.clone(),
            driver,
            contract,
            train_seed: seed,
            models: vec![Regression::default(); rights.len()],
            nodes,
            counters: offsets,
            base: contract.base_pv(initial)?,
        };
        if rights.len() <= 1 {
            return Ok(policy);
        }
        training_paths
            .checked_mul(rights.len())
            .ok_or(MarketModelError::Shape)?;
        let mut samples: Vec<Vec<Observation>> = (0..rights.len()).map(|_| Vec::new()).collect();
        for col in &mut samples {
            col.try_reserve_exact(training_paths)
                .map_err(|_| MarketModelError::Shape)?;
        }
        let rng = PhiloxRng::new(seed);
        for p in 0..training_paths {
            let mut path = initial.clone();
            let mut begin = 0;
            for (j, right) in rights.iter().enumerate() {
                let node = policy.nodes[right.notice];
                policy.advance(&mut path, begin..node, &rng, p as u64)?;
                samples[j].push(policy.observe(&path, j)?);
                begin = node;
            }
        }
        let mut future: Vec<_> = samples.last().unwrap().iter().map(|o| o.reward()).collect();
        for j in (0..rights.len() - 1).rev() {
            if loo && j > 0 {
                let (rule, exercise) = Regression::fit_leave_one_out(&samples[j], &future)?;
                for ((o, y), selected) in samples[j].iter().zip(&mut future).zip(exercise) {
                    if selected {
                        *y = o.reward();
                    }
                }
                policy.models[j] = rule;
            } else {
                let regression = Regression::fit(&samples[j], &future)?;
                for (o, y) in samples[j].iter().zip(&mut future) {
                    if Self::decision(&regression, *o)?.0 {
                        *y = o.reward();
                    }
                }
                policy.models[j] = regression;
            }
        }
        Ok(policy)
    }

    fn advance(
        &self,
        path: &mut MarketModelPath<'_, f64>,
        intervals: Range<usize>,
        rng: &PhiloxRng,
        stream: u64,
    ) -> Result<()> {
        let mut z = Vec::new();
        for h in intervals {
            self.driver
                .advance_philox(path, h, rng, stream, self.counters[h], &mut z)?;
        }
        Ok(())
    }
    fn observe(&self, path: &MarketModelPath<'_, f64>, j: usize) -> Result<Observation> {
        Ok(Self::observation_components(self.contract, path, j)?.0)
    }
    fn observation_components(
        contract: &MarketExerciseSwap<f64>,
        path: &MarketModelPath<'_, f64>,
        j: usize,
    ) -> Result<(Observation, (f64, f64))> {
        let right = contract.rights().get(j).ok_or(MarketModelError::Index)?;
        let parts = contract.exercise_components(path, j)?;
        let signed = finite(parts.0 - parts.1)?;
        let unit = path.cashflow_pv(right.notice, 1.)?;
        let end = contract.end_reset();
        Ok((
            Observation {
                signed,
                unit,
                x: [
                    path.forwards()[right.notice],
                    path.swap_rate(right.effective, end)?,
                    finite(path.cashflow_pv(end, 1.)? / unit)?,
                    finite(signed / unit)?,
                ],
            },
            parts,
        ))
    }
    // Both values are deflated once. A negative signed election is never
    // realized just because the optional (positive-part) reward is zero.
    fn decision(model: &Regression, o: Observation) -> Result<(bool, f64)> {
        let continuation = finite(model.predict(o.x)? * o.unit)?;
        Ok((
            o.signed > 0. && o.signed >= continuation,
            o.reward().max(continuation),
        ))
    }
    fn at(
        &self,
        path: &MarketModelPath<'_, f64>,
        right: usize,
    ) -> Result<(&Regression, Observation)> {
        if path.rate_times() != self.initial.rate_times()
            || path.accruals() != self.initial.accruals()
        {
            return Err(MarketModelError::Shape);
        }
        Ok((
            self.models.get(right).ok_or(MarketModelError::Index)?,
            self.observe(path, right)?,
        ))
    }
    /// Evaluate a frozen decision on observable information at the right's notice.
    pub fn elect(&self, path: &MarketModelPath<'_, f64>, right: usize) -> Result<bool> {
        let (model, observation) = self.at(path, right)?;
        Ok(Self::decision(model, observation)?.0)
    }
    /// Fitted continuation of the incremental option in time-zero units.
    /// The final right's continuation is exactly zero.
    pub fn continuation_pv(&self, path: &MarketModelPath<'_, f64>, right: usize) -> Result<f64> {
        let (model, o) = self.at(path, right)?;
        finite(model.predict(o.x)? * o.unit)
    }
    /// Effective number of nonconstant continuation columns for this right.
    pub fn regression_rank(&self, right: usize) -> Result<usize> {
        self.models
            .get(right)
            .map(|p| p.rank)
            .ok_or(MarketModelError::Index)
    }

    /// Value on at least two fresh outer paths. The pricing stream's key must
    /// differ from training; evaluating a policy on its training data is not a lower estimator.
    pub fn price(&self, paths: usize, pricing_seed: u64) -> Result<MarketStoppingEstimate> {
        Ok(self.sample(paths, pricing_seed, None)?.0)
    }
    /// Independent outer paths and conditional subpaths. At each pair of
    /// notices the martingale increment is V(next outer) minus an unbiased
    /// inner conditional mean of that same frozen approximate value. Restarts
    /// clone the original path and numeraire holdings, at its next unused step.
    /// Both keys must differ from training and from each other. The gap uncertainty
    /// uses paired outer observations; no statistical upper/lower ordering is imposed.
    pub fn dual(
        &self,
        outer_paths: usize,
        inner_paths: usize,
        outer_seed: u64,
        inner_seed: u64,
    ) -> Result<MarketStoppingDual> {
        if inner_paths == 0 || inner_seed == outer_seed || inner_seed == self.train_seed {
            return Err(MarketModelError::Domain);
        }
        outer_paths
            .checked_mul(self.models.len())
            .and_then(|n| n.checked_mul(inner_paths))
            .ok_or(MarketModelError::Shape)?;
        let (policy, bounds) = self.sample(
            outer_paths,
            outer_seed,
            Some((inner_paths, PhiloxRng::new(inner_seed))),
        )?;
        let [upper, gap, perfect_foresight] = bounds.expect("requested nested estimates");
        Ok(MarketStoppingDual {
            policy,
            upper,
            gap,
            perfect_foresight,
        })
    }
    fn sample(
        &self,
        paths: usize,
        seed: u64,
        inner: Option<(usize, PhiloxRng)>,
    ) -> Result<(MarketStoppingEstimate, Option<[MarketMcEstimate; 3]>)> {
        if paths < 2 || seed == self.train_seed {
            return Err(MarketModelError::Domain);
        }
        let rng = PhiloxRng::new(seed);
        let mut stats = [MonteCarloMoments::default(); 5];
        let mut probabilities = vec![0.; self.models.len()];
        for p in 0..paths {
            let mut path = self.initial.clone();
            let mut cash = self.contract.cash_state();
            let mut prev_node = 0;
            let mut parent = self.initial.clone();
            let mut parent_node = 0;
            let mut lower = 0.;
            let mut m = 0.;
            let mut upper = f64::NEG_INFINITY;
            let mut perfect = 0.0_f64;
            for (i, &node) in self.nodes.iter().enumerate() {
                self.advance(&mut path, prev_node..node, &rng, p as u64)?;
                prev_node = node;
                let mut exercise = false;
                if let Some(j) = self.contract.right_at(i) {
                    let o = self.observe(&path, j)?;
                    let (elect, v) = Self::decision(&self.models[j], o)?;
                    exercise = cash.election().is_none() && elect;
                    if exercise {
                        lower = o.reward();
                        probabilities[j] += 1.;
                    }
                    if let Some((rep, subrng)) = inner {
                        if parent_node < node {
                            let first = (p * self.models.len() + j) * rep;
                            let mut mean = 0.;
                            for l in 0..rep {
                                let mut next = parent.clone();
                                self.advance(
                                    &mut next,
                                    parent_node..node,
                                    &subrng,
                                    (first + l) as u64,
                                )?;
                                let w = Self::decision(&self.models[j], self.observe(&next, j)?)?.1;
                                mean = finite(mean + (w - mean) / ((l + 1) as f64))?;
                            }
                            m = finite(m + (v - mean))?;
                        }
                        upper = upper.max(finite(o.reward() - m)?);
                        perfect = perfect.max(o.reward());
                        parent = path.clone();
                        parent_node = node;
                    }
                }
                cash.step(&path, i, exercise)?;
            }
            let mut add =
                |i: usize, v: f64| stats[i].push(v).map_err(|_| MarketModelError::Numerical);
            add(0, lower)?;
            add(1, cash.pv())?;
            if inner.is_some() {
                // Keep common large cancellation base cash out of the variance
                // estimator and the paired gap. Never exercise is also admissible.
                let high = upper.max(-m);
                add(2, high)?;
                add(3, finite(high - lower)?)?;
                add(4, perfect)?;
            }
        }
        for f in &mut probabilities {
            *f /= paths as f64;
        }
        let estimate = |i: usize, base: f64| MarketMcEstimate::from_moments(&stats[i], base);
        let policy = MarketStoppingEstimate {
            mark: estimate(0, self.base)?,
            physical: estimate(1, 0.)?,
            exercise_probabilities: probabilities,
        };
        let bounds = if inner.is_some() {
            Some([
                estimate(2, self.base)?,
                estimate(3, 0.)?,
                estimate(4, self.base)?,
            ])
        } else {
            None
        };
        Ok((policy, bounds))
    }
}
