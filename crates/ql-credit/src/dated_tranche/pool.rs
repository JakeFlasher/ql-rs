use super::{
    LossSum as Sum, TrancheError as E, TrancheHistory, TrancheLossEvent, TrancheLossLaw,
    checked_strikes, finite, plus,
};
pub use crate::RankNameStatus as TrancheNameStatus;
use crate::{
    FactorCopulaFamily as Family, InhomogeneousIssuerSpec, LossAggregationMethod as Method,
    SurvivalProbabilityCurve, compute_portfolio_loss_distribution,
};
use ql_ad::Real;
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
    loss: T,
    curve: &'a SurvivalProbabilityCurve<T>,
    clock: &'a DayCounter,
    origin: f64,
}

#[derive(Clone, Debug)]
pub struct DatedTranchePool<'a, T: Real = f64> {
    state: PoolState<'a, T>,
    model: TranchePoolModel<T>,
}

#[derive(Clone, Debug)]
pub(super) struct PoolState<'a, T: Real> {
    history: TrancheHistory<T>,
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
        let mut events = Vec::new();
        let mut live = Vec::new();
        let mut indices = Vec::new();
        for (i, (name, w)) in names.iter().zip(weights.iter().copied()).enumerate() {
            if !w.all_lanes_finite() || w.val() <= 0. {
                return Err(E::Numerical);
            }
            let loss = finite(w * (T::one() - name.recovery))?;
            match name.status {
                TrancheNameStatus::Defaulted {
                    event,
                    order,
                    settlement,
                } => events.push(TrancheLossEvent {
                    event,
                    order,
                    settlement,
                    loss,
                }),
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
                    live.push(Survivor {
                        loss,
                        curve,
                        clock,
                        origin,
                    });
                    indices.push(i);
                }
            }
        }
        Ok(Self {
            history: TrancheHistory::new(as_of, face, events)?,
            original_weights: weights,
            live,
            indices,
        })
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
            .map(|s| {
                let end = s
                    .clock
                    .try_year_fraction(s.curve.reference_date, date, None, None)
                    .map_err(|_| E::Date)?;
                if !end.is_finite() || end < s.origin {
                    return Err(E::Date);
                }
                Ok(s.curve.integrated_hazard(s.origin, end))
            })
            .collect()
    }

    pub(super) fn survivor_probabilities(&self, date: Date) -> Result<Vec<T>> {
        let mut qs = self.survivor_hazards(date)?;
        for q in &mut qs {
            *q = finite(-(-*q).exp_m1())?;
            if !(0. ..=1.).contains(&q.val()) {
                return Err(E::InconsistentLoss);
            }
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
    }
    pub fn history(&self) -> &TrancheHistory<T> {
        self.state.history()
    }
    pub fn survivor_indices(&self) -> &[usize] {
        self.state.survivor_indices()
    }
    /// Conditional survivor PDs in original input order.
    pub fn survivor_probabilities(&self, date: Date) -> Result<Vec<T>> {
        self.state.survivor_probabilities(date)
    }
}
impl<T: Real> TrancheLossLaw<T> for DatedTranchePool<'_, T> {
    fn reference_date(&self) -> Date {
        self.state.history.as_of()
    }
    fn expected_layer_loss(&self, date: Date, a: T, d: T) -> Result<T> {
        checked_strikes(a, d)?;
        if date < self.reference_date() {
            return Err(E::Date);
        }
        if a.val() == d.val() {
            return plus(d - a);
        }
        if date == self.reference_date() || self.state.live.is_empty() {
            return Ok(T::zero());
        }
        let qs = self.survivor_probabilities(date)?;
        let mut fixed = Sum::zero();
        let mut upper = Sum::zero();
        let mut mean = Sum::zero();
        let mut names = Vec::new();
        for (i, (s, q)) in self.state.live.iter().zip(qs).enumerate() {
            let l = s.loss;
            if (l.val() == 0. && !l.has_nonzero_derivative_lanes())
                || (q.val() == 0. && !q.has_nonzero_derivative_lanes())
            {
                continue;
            }
            upper = upper.add(l);
            mean = mean.add(l * q);
            if q.val() == 1. && !q.has_nonzero_derivative_lanes() {
                fixed = fixed.add(l);
            } else {
                names.push((i, l, q));
            }
        }
        let max_gap = (upper.hi - a) + upper.lo;
        if max_gap.val() < 0. || (max_gap.val() == 0. && !max_gap.has_nonzero_derivative_lanes()) {
            return Ok(T::zero());
        }
        let head = (d - upper.hi) - upper.lo;
        if a.val() == 0.
            && !a.has_nonzero_derivative_lanes()
            && (head.val() > 0. || (head.val() == 0. && !head.has_nonzero_derivative_lanes()))
        {
            // The loss of the whole survivor book is fixed by its marginals.
            return finite(mean.value());
        }
        if names.is_empty() {
            return fixed.layer(a, d);
        }
        let fixed_room = (d - fixed.hi) - fixed.lo;
        if fixed_room.val() < 0.
            || (fixed_room.val() == 0. && !fixed_room.has_nonzero_derivative_lanes())
        {
            return Ok(d - a);
        }
        let value = match &self.model {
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
                    .any(|&(_, l, q)| l.val() == 0. || q.val() == 0. || q.val() == 1.)
                {
                    return Err(E::UndefinedRisk);
                }
                // Feed *loss amounts* at zero recovery to the normalized
                // kernel. Restore its loss notional before applying the strikes.
                let amount = finite(
                    names
                        .iter()
                        .fold(Sum::zero(), |s, &(_, l, _)| s.add(l))
                        .value(),
                )?;
                let issuers: Vec<_> = names
                    .iter()
                    .map(|&(_, l, q)| {
                        InhomogeneousIssuerSpec::from_single_horizon_prob(l, T::zero(), q)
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
                v.value()
            }
        };
        let v = finite(value)?;
        if v.val() < 0. || v.val() > (d - a).val() {
            return Err(E::InconsistentLoss);
        }
        Ok(v)
    }
}

fn exact<T: Real>(names: &[(usize, T, T)], s: Sum<T>, a: T, d: T) -> Result<T> {
    let Some((&(_, loss, q), rest)) = names.split_first() else {
        return s.layer(a, d);
    };
    if ((s.hi - d) + s.lo).val() > 0. {
        return Ok(d - a);
    }
    let no = exact(rest, s, a, d)?;
    let yes = exact(rest, s.add(loss), a, d)?;
    Ok(if q.val() > 0.5 {
        (T::one() - q).mul_add(no - yes, yes)
    } else {
        q.mul_add(yes - no, no)
    })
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
    names: &[(usize, T, T)],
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
            *loadings = names.iter().map(|&(i, _, _)| loadings[i]).collect();
        }
        Family::MarshallOlkin {
            sector_assignments, ..
        } if !sector_assignments.is_empty() => {
            *sector_assignments = names
                .iter()
                .map(|&(i, _, _)| sector_assignments[i])
                .collect();
        }
        _ => return Cow::Borrowed(family),
    }
    Cow::Owned(result)
}
