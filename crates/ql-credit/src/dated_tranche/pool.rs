use super::{
    LossSum as Sum, TrancheError as E, TrancheHistory, TrancheLossEvent, TrancheLossLaw,
    checked_strikes, finite, plus,
};
pub use crate::RankNameStatus as TrancheNameStatus;
use crate::{
    FactorCopulaFamily as Family, InhomogeneousIssuerSpec, LossAggregationMethod as Method,
    SurvivalProbabilityCurve, compute_portfolio_loss_distribution,
};
use ql_ad::{Real, TapeScope};
use ql_time::{Date, DayCounter};

type Result<T> = std::result::Result<T, E>;

/// Original face in a common currency. Recovery is fixed for an observed
/// default and the deterministic loss assumption for a surviving name.
#[derive(Clone, Copy, Debug)]
pub struct TranchePoolName<'a, T: Real = f64> {
    pub original_face: T,
    pub recovery: T,
    pub status: TrancheNameStatus<'a, T>,
}

#[derive(Clone, Debug)]
pub enum TranchePoolModel<T: Real = f64> {
    /// Exact finite-name Bernoulli aggregation. Nontrivial layers require
    /// at most max_states possible combinations of stochastic loss names.
    Independent { max_states: usize },
    /// The valuation-date copula of the survivors, in original input order.
    /// No posterior factor distribution is inferred from historical defaults.
    Factor {
        copula: Family<T>,
        aggregation: Method,
    },
}

#[derive(Clone, Debug)]
struct Survivor<'a, T: Real> {
    loss: Sum<T>,
    curve: &'a SurvivalProbabilityCurve<T>,
    clock: &'a DayCounter,
    origin: f64,
}

impl<T: Real> Survivor<'_, T> {
    fn time(&self, date: Date) -> Result<f64> {
        let end = self
            .clock
            .try_year_fraction(self.curve.reference_date, date, None, None)
            .map_err(|_| E::Date)?;
        if !end.is_finite() || end < self.origin {
            return Err(E::Date);
        }
        Ok(end)
    }

    fn probabilities(&self, date: Date) -> Result<(T, T)> {
        let mut hazard = Sum::zero();
        self.curve
            .visit_hazard_increments(self.origin, self.time(date)?, |x| hazard = hazard.add(x));
        // A small last interval can still affect the survival tail after a
        // large earlier hazard. Exponentiate the residual independently.
        if hazard.hi.val() > std::f64::consts::LN_2 {
            let mut alive = finite((-hazard.hi).exp())?;
            if alive.val() > 0. && hazard.lo.val() != 0. {
                alive = finite(alive * (-hazard.lo).exp())?;
            }
            Ok((T::one() - alive, alive))
        } else {
            let p = probability(hazard.value())?;
            Ok((p, T::one() - p))
        }
    }
}

struct LossName<T> {
    index: usize,
    loss: Sum<T>,
    pd: T,
    survival: T,
}

#[derive(Clone, Debug)]
pub struct DatedTranchePool<'a, T: Real = f64> {
    state: PoolState<'a, T>,
    model: TranchePoolModel<T>,
}

#[derive(Clone, Debug)]
pub(super) struct PoolState<'a, T: Real> {
    history: TrancheHistory<T>,
    observed_face: T,
    recovered_face: T,
    original_weights: Vec<T>,
    live: Vec<Survivor<'a, T>>,
    indices: Vec<usize>,
}
impl<'a, T: Real> PoolState<'a, T> {
    pub(super) fn new(as_of: Date, names: &[TranchePoolName<'a, T>]) -> Result<Self> {
        if names.is_empty() {
            return Err(E::Shape);
        }
        let mut total = Sum::zero();
        let mut largest = 0;
        for (i, name) in names.iter().enumerate() {
            if !name.original_face.all_lanes_finite()
                || name.original_face.val() <= 0.
                || !name.recovery.all_lanes_finite()
                || !(0. ..=1.).contains(&name.recovery.val())
            {
                return Err(E::Domain);
            }
            total = total.add(name.original_face);
            if name.original_face.val() > names[largest].original_face.val() {
                largest = i;
            }
        }
        let face = finite(total.value())?;
        let mut weights: Vec<_> = names.iter().map(|n| n.original_face / face).collect();
        let other = weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != largest)
            .fold(Sum::zero(), |s, (_, &v)| s.add(v));
        // Put rounding of the normalized simplex in its largest, not smallest, weight.
        weights[largest] = (T::one() - other.hi) - other.lo;
        let (mut observed_face, mut recovered_face) = (Sum::zero(), Sum::zero());
        let mut events = Vec::new();
        let mut adjustments = std::collections::BTreeMap::new();
        let mut live = Vec::new();
        let mut indices = Vec::new();
        for (i, (name, w)) in names.iter().zip(weights.iter().copied()).enumerate() {
            if !w.all_lanes_finite() || w.val() <= 0. {
                return Err(E::Numerical);
            }
            let severity = T::one() - name.recovery;
            let loss = finite(w * severity)?;
            // The high part carries the live risk. Preserve quoted severity
            // ties except where a positive recovery disappears entirely.
            let low = if severity.val() == 1. {
                -w.val() * name.recovery.val()
            } else {
                0.
            };
            match name.status {
                TrancheNameStatus::Defaulted {
                    event,
                    order,
                    settlement,
                } => {
                    observed_face = observed_face.add(w);
                    if low != 0. {
                        adjustments.insert((event, order), low);
                    }
                    events.push(TrancheLossEvent {
                        event,
                        order,
                        settlement,
                        loss,
                    });
                }
                TrancheNameStatus::Alive { curve, clock } => {
                    curve.validate_nodes().map_err(|_| E::Domain)?;
                    let reference = curve.reference_date;
                    if reference > as_of
                        || clock
                            .try_year_fraction(reference, reference, None, None)
                            .map_err(|_| E::Date)?
                            != 0.
                    {
                        return Err(E::Date);
                    }
                    let origin = clock
                        .try_year_fraction(reference, as_of, None, None)
                        .map_err(|_| E::Date)?;
                    if !origin.is_finite() || origin < 0. {
                        return Err(E::Date);
                    }
                    recovered_face = recovered_face.add(w * name.recovery);
                    live.push(Survivor {
                        loss: Sum {
                            hi: loss,
                            lo: T::from_f64(low),
                        },
                        curve,
                        clock,
                        origin,
                    });
                    indices.push(i);
                }
            }
        }
        Ok(Self {
            history: TrancheHistory::with_adjustments(as_of, face, events, adjustments)?,
            observed_face: observed_face.value(),
            recovered_face: recovered_face.value(),
            original_weights: weights,
            live,
            indices,
        })
    }

    pub(super) fn observed_face(&self) -> T {
        self.observed_face
    }

    pub(super) fn original_weights(&self) -> &[T] {
        &self.original_weights
    }
    pub(super) fn survivor_weights(&self) -> impl ExactSizeIterator<Item = T> + '_ {
        self.indices.iter().map(|&i| self.original_weights[i])
    }
    pub(super) fn history(&self) -> &TrancheHistory<T> {
        &self.history
    }
    pub(super) fn survivor_indices(&self) -> &[usize] {
        &self.indices
    }

    pub(super) fn clocks(
        &self,
    ) -> impl Iterator<Item = (&'a SurvivalProbabilityCurve<T>, &'a DayCounter, f64)> + '_ {
        self.live.iter().map(|s| (s.curve, s.clock, s.origin))
    }

    /// Incremental hazards since as_of, on each curve's own clock.
    pub(super) fn survivor_hazards(&self, date: Date) -> Result<Vec<T>> {
        if date < self.history.as_of() {
            return Err(E::Date);
        }
        self.live
            .iter()
            .map(|s| Ok(s.curve.integrated_hazard(s.origin, s.time(date)?)))
            .collect()
    }

    pub(super) fn survivor_probabilities(&self, date: Date) -> Result<Vec<T>> {
        let mut qs = self.survivor_hazards(date)?;
        for q in &mut qs {
            *q = probability(*q)?;
        }
        Ok(qs)
    }
}

impl<'a, T: Real> DatedTranchePool<'a, T> {
    pub fn new(
        as_of: Date,
        names: &[TranchePoolName<'a, T>],
        model: TranchePoolModel<T>,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let state = PoolState::new(as_of, names)?;
            match &model {
                TranchePoolModel::Independent { max_states: 0 } => return Err(E::Shape),
                TranchePoolModel::Factor {
                    copula,
                    aggregation,
                } => validate(copula, *aggregation, state.live.len())?,
                _ => (),
            }
            Ok(Self { state, model })
        })
    }
    pub fn history(&self) -> &TrancheHistory<T> {
        self.state.history()
    }
    pub fn survivor_indices(&self) -> &[usize] {
        self.state.survivor_indices()
    }
    /// Conditional survivor PDs in original input order.
    pub fn survivor_probabilities(&self, date: Date) -> Result<Vec<T>> {
        TapeScope::rollback_on_err(|| self.state.survivor_probabilities(date))
    }
}
impl<T: Real> TrancheLossLaw<T> for DatedTranchePool<'_, T> {
    fn reference_date(&self) -> Date {
        self.state.history.as_of()
    }
    fn expected_layer_loss(&self, date: Date, a: T, d: T) -> Result<T> {
        self.expected_layer_loss_and_balance(date, a, d)
            .map(|pair| pair.0)
    }
    fn expected_layer_loss_and_balance(&self, date: Date, a: T, d: T) -> Result<(T, T)> {
        TapeScope::rollback_on_err(|| self.layer(date, a, d))
    }
}
impl<T: Real> DatedTranchePool<'_, T> {
    fn layer(&self, date: Date, a: T, d: T) -> Result<(T, T)> {
        checked_strikes(a, d)?;
        let width = d - a;
        if date < self.reference_date() {
            return Err(E::Date);
        }
        if a.val() == d.val() {
            return Ok((plus(width)?, T::zero()));
        }
        if date == self.reference_date() || self.state.live.is_empty() {
            return Ok((T::zero(), width));
        }
        let direct = matches!(self.model, TranchePoolModel::Independent { .. })
            || self.state.live.len() == 1;
        let mut surviving = Sum::zero();
        let mut floor = Sum::zero()
            .add(self.state.observed_face)
            .add(self.state.recovered_face);
        let mut fixed = Sum::zero();
        let mut upper = Sum::zero();
        let mut mean = Sum::zero();
        let mut names = Vec::new();
        for (i, s) in self.state.live.iter().enumerate() {
            let (q, alive) = s.probabilities(date)?;
            let l = s.loss.hi;
            if (l.val() == 0. && !l.has_nonzero_derivative_lanes())
                || (q.val() == 0. && !q.has_nonzero_derivative_lanes())
            {
                floor = floor.add_mark(s.loss);
                continue;
            }
            upper = upper.add_mark(s.loss);
            mean = mean.add(l * q);
            surviving = surviving.add(l * alive);
            if s.loss.lo.val() != 0. {
                mean = mean.add(s.loss.lo * q);
                surviving = surviving.add(s.loss.lo * alive);
            }
            if q.val() == 1. && !q.has_nonzero_derivative_lanes() && (!direct || alive.val() == 0.)
            {
                fixed = fixed.add_mark(s.loss);
            } else {
                names.push(LossName {
                    index: i,
                    loss: s.loss,
                    pd: q,
                    survival: alive,
                });
            }
        }
        let max_gap = (upper.hi - a) + upper.lo;
        if max_gap.val() < 0. || (max_gap.val() == 0. && !max_gap.has_nonzero_derivative_lanes()) {
            return Ok((T::zero(), width));
        }
        // The whole original pool has a direct residual even if the
        // normalized weights sum to one only after rounding.
        let head = if d.val() == 1. {
            (d - 1.) + floor.value()
        } else {
            (d - upper.hi) - upper.lo
        };
        if a.val() == 0.
            && !a.has_nonzero_derivative_lanes()
            && (head.val() > 0. || (head.val() == 0. && !head.has_nonzero_derivative_lanes()))
        {
            // The loss of the whole survivor book is fixed by its marginals.
            return Ok((finite(mean.value())?, finite(head + surviving.value())?));
        }
        if names.is_empty() {
            return fixed.layer_and_balance(a, d);
        }
        let fixed_room = (d - fixed.hi) - fixed.lo;
        if fixed_room.val() < 0.
            || (fixed_room.val() == 0. && !fixed_room.has_nonzero_derivative_lanes())
        {
            return Ok((width, T::zero()));
        }
        let (value, balance) = match &self.model {
            TranchePoolModel::Independent { max_states } => {
                if names.len() >= usize::BITS as usize || (1usize << names.len()) > *max_states {
                    return Err(E::Shape);
                }
                exact(&names, fixed, a, d)?
            }
            // A one-name marginal is Bernoulli under every copula. No
            // quadrature or off-lattice split should alter it.
            TranchePoolModel::Factor { .. } if names.len() == 1 => exact(&names, fixed, a, d)?,
            TranchePoolModel::Factor {
                copula,
                aggregation,
            } => {
                if names
                    .iter()
                    .any(|n| n.loss.hi.val() == 0. || n.pd.val() == 0. || n.pd.val() == 1.)
                {
                    return Err(E::UndefinedRisk);
                }
                // Feed *loss amounts* at zero recovery to the normalized
                // kernel. Restore its loss notional before applying the strikes.
                let amount = finite(
                    names
                        .iter()
                        .fold(Sum::zero(), |s, n| s.add_mark(n.loss))
                        .value(),
                )?;
                let issuers: Vec<_> = names
                    .iter()
                    .map(|n| {
                        InhomogeneousIssuerSpec::from_single_horizon_prob(
                            n.loss.hi,
                            T::zero(),
                            n.pd,
                        )
                    })
                    .collect();
                let family = project(copula, self.state.live.len(), &names);
                let dist =
                    compute_portfolio_loss_distribution(&issuers, &family, *aggregation, 1.)?;
                let mut v = Sum::zero();
                for (&level, &p) in dist.loss_levels.iter().zip(&dist.probabilities) {
                    if p.val() == 0. && !p.has_nonzero_derivative_lanes() {
                        continue;
                    }
                    // Padded lattice nodes can exceed the economic maximum.
                    // The tranche is capped before weighting those payoffs.
                    v = v.add(p * fixed.add(amount * level).layer(a, d)?);
                }
                let loss = v.value();
                (loss, width - loss)
            }
        };
        let v = finite(value)?;
        if v.val() < 0. || v.val() > width.val() {
            return Err(E::InconsistentLoss);
        }
        Ok((v, finite(balance)?))
    }
}

fn probability<T: Real>(hazard: T) -> Result<T> {
    let p = finite(-(-hazard).exp_m1())?;
    if !(0. ..=1.).contains(&p.val()) {
        return Err(E::InconsistentLoss);
    }
    Ok(p)
}

fn exact<T: Real>(names: &[LossName<T>], s: Sum<T>, a: T, d: T) -> Result<(T, T)> {
    let Some((name, rest)) = names.split_first() else {
        return s.layer_and_balance(a, d);
    };
    if ((s.hi - d) + s.lo).val() > 0. {
        return Ok((d - a, T::zero()));
    }
    let no = exact(rest, s, a, d)?;
    let yes = exact(rest, s.add_mark(name.loss), a, d)?;
    let blend = |no: T, yes: T| {
        if name.pd.val() > 0.5 {
            name.survival.mul_add(no - yes, yes)
        } else {
            name.pd.mul_add(yes - no, no)
        }
    };
    Ok((blend(no.0, yes.0), blend(no.1, yes.1)))
}

fn validate<T: Real>(f: &Family<T>, m: Method, n: usize) -> Result<()> {
    match m {
        Method::MeanPreservingBucketing { buckets }
            if buckets == 0 || buckets >= isize::MAX as usize / std::mem::size_of::<T>() =>
        {
            return Err(E::Shape);
        }
        Method::ExactLatticeFft { grid_power } if !(4..=20).contains(&grid_power) => {
            return Err(E::Shape);
        }
        _ => (),
    }
    let betas = match f {
        Family::Gaussian { loadings } => Some(loadings),
        Family::StudentT {
            loadings,
            df_market,
        } => {
            if !df_market.is_finite() || *df_market <= 2. {
                return Err(E::Domain);
            }
            Some(loadings)
        }
        Family::DoubleT {
            loadings,
            df_market,
            df_idiosyncratic,
        } => {
            if [*df_market, *df_idiosyncratic]
                .iter()
                .any(|&x| !x.is_finite() || x <= 2.)
            {
                return Err(E::Domain);
            }
            Some(loadings)
        }
        Family::Clayton { theta } => {
            if !theta.all_lanes_finite() || theta.val() < 0. {
                return Err(E::Domain);
            }
            None
        }
        Family::MarshallOlkin {
            systemic_intensity,
            sector_intensities,
            sector_assignments,
        } => {
            if [*systemic_intensity]
                .iter()
                .chain(sector_intensities)
                .any(|x| !x.all_lanes_finite() || x.val() < 0.)
            {
                return Err(E::Domain);
            }
            if (!sector_assignments.is_empty() || !sector_intensities.is_empty())
                && (sector_assignments.len() != n
                    || sector_assignments
                        .iter()
                        .any(|&g| g >= sector_intensities.len().max(1)))
            {
                return Err(E::Shape);
            }
            None
        }
    };
    if let Some(b) = betas {
        if b.len() != 1 && b.len() != n {
            return Err(E::Shape);
        }
        if b.iter()
            .any(|x| !x.all_lanes_finite() || x.val().abs() >= 1.)
        {
            return Err(E::Domain);
        }
    }
    Ok(())
}

// These are marginal restrictions of a supplied survivor copula, not a
// conditioning update. In particular retain all MO sector intensities: each
// surviving name still uses its original sector and idiosyncratic unit clock.
fn project<'a, T: Real>(
    family: &'a Family<T>,
    n: usize,
    names: &[LossName<T>],
) -> std::borrow::Cow<'a, Family<T>> {
    use std::borrow::Cow;
    if names.len() == n {
        return Cow::Borrowed(family);
    }
    let mut result = family.clone();
    match &mut result {
        Family::Gaussian { loadings }
        | Family::StudentT { loadings, .. }
        | Family::DoubleT { loadings, .. }
            if loadings.len() != 1 =>
        {
            *loadings = names.iter().map(|n| loadings[n.index]).collect();
        }
        Family::MarshallOlkin {
            sector_assignments, ..
        } if !sector_assignments.is_empty() => {
            *sector_assignments = names.iter().map(|n| sector_assignments[n.index]).collect();
        }
        _ => return Cow::Borrowed(family),
    }
    Cow::Owned(result)
}
