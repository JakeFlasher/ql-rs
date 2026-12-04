use super::{MarketMcEstimate, MarketStoppingEstimate, MarketStoppingPolicy, Result, finite};
use crate::{
    MarketExerciseCash, MarketExerciseSwap, MarketModelDriver, MarketModelError, MarketModelPath,
};
use ql_math::PhiloxRng;
use ql_mc::MonteCarloMoments;

/// One side of a common-shock market bump. Two Retrained legs also report the
/// supplied shocked policies' decisions. Their training keys may coincide with
/// one another (common training draws), but never with the pricing key.
#[derive(Clone, Copy)]
pub enum MarketStoppingShock<'a> {
    Market {
        initial: &'a MarketModelPath<'a, f64>,
        driver: MarketModelDriver<'a, f64>,
        contract: &'a MarketExerciseSwap<f64>,
    },
    Retrained(&'a MarketStoppingPolicy<'a>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarketRiskEstimate {
    pub mark: MarketMcEstimate,
    pub physical: MarketMcEstimate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketStoppingRisk {
    pub base: MarketStoppingEstimate,
    /// Force the base path's election (including no election) on both bumps.
    pub locked: MarketRiskEstimate,
    /// Re-evaluate the base coefficients on the two shocked markets and trades.
    pub reapplied: MarketRiskEstimate,
    /// Paired reapplied minus locked difference, with its own standard error.
    pub boundary: MarketRiskEstimate,
    pub retrained: Option<MarketRiskEstimate>,
    /// Paired retrained minus reapplied difference.
    pub training_effect: Option<MarketRiskEstimate>,
    /// Paths selecting different rights on the plus and minus legs, including never.
    pub reapplied_flips: usize,
    pub retrained_flips: Option<usize>,
    /// Supplied plus/minus training keys; equal keys identify common training draws.
    pub training_seeds: Option<[u64; 2]>,
}

#[derive(Clone, Copy)]
struct Leg<'a> {
    initial: &'a MarketModelPath<'a, f64>,
    driver: MarketModelDriver<'a, f64>,
    contract: &'a MarketExerciseSwap<f64>,
    policy: Option<&'a MarketStoppingPolicy<'a>>,
}
impl<'a> MarketStoppingShock<'a> {
    fn leg(self) -> Leg<'a> {
        match self {
            Self::Market {
                initial,
                driver,
                contract,
            } => Leg {
                initial,
                driver,
                contract,
                policy: None,
            },
            Self::Retrained(p) => Leg {
                initial: &p.initial,
                driver: p.driver,
                contract: p.contract,
                policy: Some(p),
            },
        }
    }
}

fn central(plus: f64, minus: f64, h: f64) -> Result<f64> {
    let d = plus - minus;
    let span = 2. * h;
    finite(if !d.is_finite() {
        (0.5 * plus - 0.5 * minus) / h
    } else if span.is_finite() {
        d / span
    } else {
        (0.5 * d) / h
    })
}

// Subtract common strategy cash on each bump first when that is the smaller
// intermediate. Otherwise difference the markets first. This retains a small
// exercise effect even beside a large, identical market delta.
fn change(plus: [f64; 2], minus: [f64; 2], h: f64) -> Result<f64> {
    let s = (plus[1] - plus[0], minus[1] - minus[0]);
    let m = (plus[1] - minus[1], plus[0] - minus[0]);
    let (a, b) = if s.0.abs().max(s.1.abs()) < m.0.abs().max(m.1.abs()) {
        s
    } else {
        m
    };
    if a.is_finite() && b.is_finite() {
        central(a, b, h)
    } else {
        finite(central(plus[1], minus[1], h)? - central(plus[0], minus[0], h)?)
    }
}

// Signed gross and fee remain distinct until after differencing. A fee
// smaller than one ULP of the gross mark can still have a measurable Greek.
type Parts = (f64, f64);
fn net_slope(plus: Parts, minus: Parts, h: f64) -> Result<f64> {
    change([plus.1, plus.0], [minus.1, minus.0], h)
}
fn effect(plus: [Parts; 2], minus: [Parts; 2], h: f64) -> Result<f64> {
    let gross = change(plus.map(|x| x.0), minus.map(|x| x.0), h);
    let fees = change(plus.map(|x| x.1), minus.map(|x| x.1), h);
    if let (Ok(g), Ok(f)) = (gross, fees)
        && (g - f).is_finite()
    {
        return Ok(g - f);
    }
    change(plus.map(|x| x.0 - x.1), minus.map(|x| x.0 - x.1), h)
}

#[derive(Clone, Copy, Default)]
struct Moments {
    mark: MonteCarloMoments,
    physical: MonteCarloMoments,
}
impl Moments {
    fn push(&mut self, mark: f64, cash: f64) -> Result<()> {
        self.mark
            .push(mark)
            .and_then(|_| self.physical.push(cash))
            .map_err(|_| MarketModelError::Numerical)
    }
    fn estimate(&self, base: f64) -> Result<MarketRiskEstimate> {
        Ok(MarketRiskEstimate {
            mark: MarketMcEstimate::from_moments(&self.mark, base)?,
            physical: MarketMcEstimate::from_moments(&self.physical, 0.)?,
        })
    }
}

// One realized contract state for each of the requested decision conventions.
struct Elections<'a> {
    cash: [MarketExerciseCash<'a, f64>; 3],
    mark: [Parts; 3],
}
impl<'a> Elections<'a> {
    fn new(contract: &'a MarketExerciseSwap<f64>) -> Self {
        Self {
            cash: std::array::from_fn(|_| contract.cash_state()),
            mark: [(0., 0.); 3],
        }
    }
    fn step(
        &mut self,
        path: &MarketModelPath<'_, f64>,
        reset: usize,
        choose: [bool; 3],
        parts: Parts,
        count: usize,
    ) -> Result<[Parts; 3]> {
        let mut event = [(0., 0.); 3];
        for i in 0..count {
            let take = self.cash[i].election().is_none() && choose[i];
            event[i] = self.cash[i].step_components(path, reset, take)?;
            if take {
                self.mark[i] = parts;
            }
        }
        Ok(event)
    }
}

impl MarketStoppingPolicy<'_> {
    fn validate_shock(&self, leg: Leg<'_>, seed: u64) -> Result<()> {
        if leg.initial.time() != 0. || leg.policy.is_some_and(|p| p.train_seed == seed) {
            return Err(MarketModelError::Domain);
        }
        let grid = self.driver.grid();
        if leg.initial.rate_times() != self.initial.rate_times()
            || leg.initial.accruals() != self.initial.accruals()
            || leg.driver.grid().tenor() != grid.tenor()
            || leg.driver.grid().observations() != grid.observations()
            || leg.driver.accruals() != leg.initial.accruals()
            || !self.contract.same_exercise_structure(leg.contract)
        {
            return Err(MarketModelError::Shape);
        }
        if !same_dynamics(self.driver, leg.driver) {
            return Err(MarketModelError::Shape);
        }
        leg.contract.validate_dates(leg.initial.rate_times())?;
        for h in 0..grid.observations().len() {
            if self.driver.factors(h)? != leg.driver.factors(h)? {
                return Err(MarketModelError::Shape);
            }
        }
        Ok(())
    }

    /// Central differences under common held-out shocks; h is the positive bump
    /// size in the caller's risk-factor units. No analytic optimal-Snell Greek
    /// is implied. Supply matching dates, payoff types, schemes, numeraire
    /// schedules and *aligned* Brownian columns (not independently rotated PCA
    /// roots). The standard errors use pathwise paired differences, conditional
    /// on the supplied policies; they exclude bump, training and scheme bias.
    pub fn paired_risk(
        &self,
        plus: MarketStoppingShock<'_>,
        minus: MarketStoppingShock<'_>,
        h: f64,
        paths: usize,
        pricing_seed: u64,
    ) -> Result<MarketStoppingRisk> {
        if paths < 2 || pricing_seed == self.train_seed || !h.is_finite() || h <= 0. {
            return Err(MarketModelError::Domain);
        }
        let legs = [plus.leg(), minus.leg()];
        let retrained = legs[0].policy.is_some();
        if retrained != legs[1].policy.is_some() {
            return Err(MarketModelError::Shape);
        }
        for &leg in &legs {
            self.validate_shock(leg, pricing_seed)?;
        }
        let count = if retrained { 3 } else { 2 };
        // An unchanged large base coupon must not mask a bump in another
        // coupon of the held swap. Keep this deterministic delta out of SEs.
        let mut base_change = 0.;
        if self.contract.kind() == crate::MarketExerciseKind::Cancel {
            for i in self.contract.first_reset()..self.contract.end_reset() {
                let a = legs[0].contract.period_pv(legs[0].initial, i)?;
                let b = legs[1].contract.period_pv(legs[1].initial, i)?;
                base_change = finite(base_change + central(a, b, h)?)?;
            }
        }
        let mut base = Moments::default();
        let mut estimates = [Moments::default(); 3];
        let mut effects = [Moments::default(); 2];
        let mut probabilities = vec![0.; self.models.len()];
        let mut flips = [0; 3];
        let rng = PhiloxRng::new(pricing_seed);
        let mut z = Vec::new();
        for id in 0..paths {
            let mut original = self.initial.clone();
            let mut cash = self.contract.cash_state();
            let mut mark = 0.;
            let mut shocked = legs.map(|l| l.initial.clone());
            let mut states = legs.map(|l| Elections::new(l.contract));
            let mut cash_delta = [0.; 3];
            let mut cash_effect = [0.; 2];
            let mut begin = 0;
            for (reset, &end) in self.nodes.iter().enumerate() {
                for slab in begin..end {
                    self.driver.advance_philox(
                        &mut original,
                        slab,
                        &rng,
                        id as u64,
                        self.counters[slab],
                        &mut z,
                    )?;
                    for (l, path) in legs.iter().zip(&mut shocked) {
                        l.driver.advance(path, slab, &z)?;
                    }
                }
                begin = end;
                let right = self.contract.right_at(reset);
                let mut take = false;
                if let Some(j) = right
                    && cash.election().is_none()
                {
                    let o = self.observe(&original, j)?;
                    take = Self::decision(&self.models[j], o)?.0;
                    if take {
                        mark = o.signed;
                        probabilities[j] += 1.;
                    }
                }
                cash.step(&original, reset, take)?;
                let mut events = [[(0., 0.); 3]; 2];
                for b in 0..2 {
                    let mut choose = [take, false, false];
                    let mut parts = (0., 0.);
                    let open = states[b].cash[1].election().is_none();
                    let own_open = retrained && states[b].cash[2].election().is_none();
                    if let Some(j) = right
                        && (take || open || own_open)
                    {
                        let (o, pair) =
                            Self::observation_components(legs[b].contract, &shocked[b], j)?;
                        parts = pair;
                        if open {
                            choose[1] = Self::decision(&self.models[j], o)?.0;
                        }
                        if own_open && let Some(p) = legs[b].policy {
                            choose[2] = Self::decision(&p.models[j], o)?.0;
                        }
                    }
                    events[b] = states[b].step(&shocked[b], reset, choose, parts, count)?;
                }
                for (i, d) in cash_delta.iter_mut().enumerate().take(count) {
                    *d = finite(*d + net_slope(events[0][i], events[1][i], h)?)?;
                    if i > 0 {
                        let shift = effect(
                            [events[0][i - 1], events[0][i]],
                            [events[1][i - 1], events[1][i]],
                            h,
                        )?;
                        cash_effect[i - 1] = finite(cash_effect[i - 1] + shift)?;
                    }
                }
            }
            base.push(mark, cash.pv())?;
            let mut mark_delta = [0.; 3];
            for i in 0..count {
                mark_delta[i] = net_slope(states[0].mark[i], states[1].mark[i], h)?;
                estimates[i].push(mark_delta[i], cash_delta[i])?;
                flips[i] +=
                    usize::from(states[0].cash[i].election() != states[1].cash[i].election());
                if i > 0 {
                    effects[i - 1].push(
                        effect(
                            [states[0].mark[i - 1], states[0].mark[i]],
                            [states[1].mark[i - 1], states[1].mark[i]],
                            h,
                        )?,
                        cash_effect[i - 1],
                    )?;
                }
            }
        }
        for r in &mut probabilities {
            *r /= paths as f64;
        }
        let b = base.estimate(self.base)?;
        Ok(MarketStoppingRisk {
            base: MarketStoppingEstimate {
                mark: b.mark,
                physical: b.physical,
                exercise_probabilities: probabilities,
            },
            locked: estimates[0].estimate(base_change)?,
            reapplied: estimates[1].estimate(base_change)?,
            boundary: effects[0].estimate(0.)?,
            retrained: retrained
                .then(|| estimates[2].estimate(base_change))
                .transpose()?,
            training_effect: retrained.then(|| effects[1].estimate(0.)).transpose()?,
            reapplied_flips: flips[1],
            retrained_flips: retrained.then_some(flips[2]),
            training_seeds: legs[0]
                .policy
                .zip(legs[1].policy)
                .map(|(p, m)| [p.train_seed, m.train_seed]),
        })
    }
}

fn same_dynamics(a: MarketModelDriver<'_, f64>, b: MarketModelDriver<'_, f64>) -> bool {
    use MarketModelDriver::*;
    let same = |a: &crate::ForwardEvolution<f64>, b: &crate::ForwardEvolution<f64>| {
        a.steps().iter().zip(b.steps()).all(|(i, j)| {
            i.numeraire() == j.numeraire()
                && std::mem::discriminant(i.dynamics()) == std::mem::discriminant(j.dynamics())
        })
    };
    match (a, b) {
        (Forward(a, s), Forward(b, t)) => s == t && same(a, b),
        (Terminal(a, s), Terminal(b, t)) => s == t && same(a, b),
        (Balland(a), Balland(b)) => same(a, b),
        (SwapRate(a, s), SwapRate(b, t)) => {
            s == t
                && a.steps()
                    .iter()
                    .zip(b.steps())
                    .all(|(i, j)| i.numeraire() == j.numeraire() && i.span() == j.span())
        }
        _ => false,
    }
}
