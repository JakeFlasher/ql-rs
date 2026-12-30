//! Exact expiring histories with chronological reset masks. Cell-average
//! tangents differentiate the stated spatial projection, not a smoothed payoff.
use super::*;
use crate::contract::MissingObservationPolicy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRollingSubgrid {
    /// Apply the contractual strict or inclusive comparison at each node.
    HardNodes,
    /// Integrate distinct continuation traces inside a symmetric control
    /// cell. Barriers and their tangents move with the owner multiplier.
    CellAverage,
}
#[derive(Clone)]
pub struct CbRollingDeliveryPideConfig {
    pub pide: JumpAfvPideConfig,
    pub positive_spot_bounds: (f64, f64),
    pub volatility_cap: f64,
    pub subgrid: CbRollingSubgrid,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRollingDeliveryRiskParameter {
    Spot,
    Market(JumpRiskParameter),
    PendingRecovery,
    LiquidityOas,
    PendingBorrow,
    /// Absolute future multiplier in triggered call, put, reset order.
    /// The observed historical sequence is not rebuilt when this moves.
    OwnerThresholdMultiplier(usize),
}
pub struct CbRollingDeliveryTangentRequest<'a> {
    pub parameters: &'a [CbRollingDeliveryRiskParameter],
}
pub struct CbRollingDeliverySensitivity {
    pub parameter: CbRollingDeliveryRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}
pub struct CbRollingDeliveryPideReport {
    pub valuation: ConvertibleBondReport,
    pub sensitivities: Vec<CbRollingDeliverySensitivity>,
    pub owner_history_states: Vec<(String, usize)>,
    pub reachable_legal_states: usize,
    pub strike_layers: usize,
    pub notice_cohorts: usize,
    pub pending_cohorts: usize,
    pub peak_working_cells: usize,
    pub transport_work: usize,
    pub max_transition_mass_error: f64,
    pub max_martingale_residual: f64,
    pub local_series_tail_bound: f64,
}

#[derive(Clone)]
pub(super) struct HistoryDfa {
    pub(super) next: Vec<[usize; 2]>,
    pub(super) active: Vec<bool>,
    pub(super) initial: usize,
}
impl TriggerLayer {
    /// The first close after a waiver starts a new history even if the
    /// entire waiver fell between exchange sessions.
    pub(super) fn history_start(
        &self,
        contract: &ResolvedConvertibleBond,
        date: Date,
        old: usize,
    ) -> usize {
        if old == 0 || self.waivers.is_empty() {
            return old;
        }
        let previous = contract.previous_close_or_valuation(date);
        if self
            .waivers
            .iter()
            .any(|&(start, end)| start <= date && end >= previous)
        {
            0
        } else {
            old
        }
    }

    pub(super) fn observes(&self, date: Date) -> bool {
        date >= self.start
            && date <= self.end
            && self.protection.is_none_or(|p| date > p)
            && !self.waivers.iter().any(|(a, b)| date >= *a && date <= *b)
    }

    pub(super) fn transition(&self, state: usize, bit: bool) -> usize {
        self.quotient.as_ref().map_or_else(
            || self.space.transition(state, bit),
            |q| q.next[state][usize::from(bit)],
        )
    }
    pub(super) fn active(&self, state: usize) -> bool {
        self.quotient
            .as_ref()
            .map_or_else(|| self.space.active(state), |q| q.active[state])
    }
}
impl HistoryDfa {
    /// Youngest hits (or failures) are sufficient; Moore refinement removes
    /// equivalent ages without ever merging histories by their current count.
    pub(super) fn new(
        rule: TriggerRule,
        counter: Option<&crate::state::TriggerCounterState>,
        max: usize,
    ) -> Result<Self, CbPricingError> {
        let n = rule.window_days;
        let m = rule.required_days;
        if n == 0 || m == 0 || m > n || !positive(rule.threshold) || n > 1_000_000 {
            return Err(invalid("invalid rolling owner rule"));
        }
        let failures = n - m + 1 < m;
        let cap = if failures { n - m + 1 } else { m };
        if cap > max {
            return Err(limit("rolling age-state budget"));
        }
        let initial: Vec<usize> = if failures { (0..cap).collect() } else { vec![] };
        let mut states = vec![initial.clone()];
        let mut ids = std::collections::BTreeMap::from([(initial, 0)]);
        let mut next = vec![];
        let mut active = vec![];
        let mut cursor = 0;
        while cursor < states.len() {
            let state = states[cursor].clone();
            active.push(if failures {
                state.len() < cap
            } else {
                state.len() == cap
            });
            let mut dest = [0; 2];
            for (bit, d) in dest.iter_mut().enumerate() {
                let mut ages: Vec<_> = state
                    .iter()
                    .filter_map(|a| (*a + 1 < n).then_some(*a + 1))
                    .collect();
                if (bit == 1) != failures {
                    ages.insert(0, 0);
                }
                ages.truncate(cap);
                *d = if let Some(id) = ids.get(&ages) {
                    *id
                } else {
                    if states.len() >= max {
                        return Err(limit("exact rolling age-state budget"));
                    }
                    let id = states.len();
                    ids.insert(ages.clone(), id);
                    states.push(ages);
                    id
                };
            }
            next.push(dest);
            cursor += 1;
        }
        let mut partition: Vec<_> = active.iter().map(|b| usize::from(*b)).collect();
        loop {
            let mut labels = std::collections::BTreeMap::new();
            let mut refined = vec![];
            for i in 0..states.len() {
                let key = (active[i], partition[next[i][0]], partition[next[i][1]]);
                let id = labels.len();
                refined.push(*labels.entry(key).or_insert(id));
            }
            if refined == partition {
                break;
            }
            partition = refined;
        }
        // Keep the all-zero historical seed at quotient state zero (waiver clear).
        let zero = partition[0];
        let count = partition.iter().max().unwrap() + 1;
        let rename = |p| {
            if p == zero {
                0
            } else if p == 0 {
                zero
            } else {
                p
            }
        };
        let mut out = Self {
            next: vec![[0; 2]; count],
            active: vec![false; count],
            initial: 0,
        };
        for i in 0..states.len() {
            let j = rename(partition[i]);
            out.active[j] = active[i];
            out.next[j] = next[i].map(|k| rename(partition[k]));
        }
        if let Some(counter) = counter {
            if counter.rule != rule
                || counter.window_qualifying_mask.len() != counter.window_observations
                || counter.window_observations > n
                || counter.qualifying_days
                    != counter
                        .window_qualifying_mask
                        .iter()
                        .filter(|&&b| b == 3)
                        .count()
                || counter.active != (counter.qualifying_days >= m)
            {
                return Err(invalid("rolling exact history provenance missing"));
            }
            for &code in &counter.window_qualifying_mask {
                use crate::state::ObservationStatus::*;
                let (qualifies, status) = match code {
                    0 => (false, Missing),
                    1 => (false, Suspended),
                    2 => (false, Traded),
                    3 => (true, Traded),
                    _ => return Err(invalid("invalid rolling historical observation")),
                };
                out.initial =
                    out.observation(out.initial, qualifies, status, rule.missing_policy)?;
            }
        }
        Ok(out)
    }
    pub(super) fn observation(
        &self,
        state: usize,
        qualifies: bool,
        status: crate::state::ObservationStatus,
        policy: MissingObservationPolicy,
    ) -> Result<usize, CbPricingError> {
        use crate::state::ObservationStatus::*;
        match status {
            Traded | LimitHit => Ok(self.next[state][usize::from(qualifies)]),
            Suspended | NoTrade => Ok(self.next[state][0]),
            Missing => match policy {
                MissingObservationPolicy::Skip => Ok(state),
                MissingObservationPolicy::CountAsNonQualifying => Ok(self.next[state][0]),
                MissingObservationPolicy::Fail => Err(invalid("missing rolling observation")),
            },
        }
    }
}
pub(super) fn legal(
    c: &ResolvedConvertibleBond,
    max: usize,
) -> Result<LegalLayers, CbPricingError> {
    crate::resolve::validate_clause_owners(c)?;
    let mut out = LegalLayers {
        triggers: vec![],
        count: 1,
        initial: 0,
    };
    let calls = c
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter(|x| x.trigger.is_some())
        .count();
    let resets = c
        .spec
        .spec
        .resets
        .iter()
        .filter(|x| x.trigger.is_some())
        .count();
    let mut owners = vec![];
    for (i, x) in c.spec.spec.issuer_calls.iter().enumerate() {
        if let Some(r) = x.trigger {
            owners.push((
                crate::resolve::ClauseOwner::Call(i),
                r,
                x.start_date,
                x.end_date,
                x.hard_protection_until,
                x.call_waivers
                    .iter()
                    .map(|w| (w.start_date, w.end_date))
                    .collect::<Vec<_>>(),
                owners.len(),
            ));
        }
    }
    for (j, (i, x)) in c
        .spec
        .spec
        .holder_puts
        .iter()
        .enumerate()
        .filter(|(_, x)| x.trigger.is_some())
        .enumerate()
    {
        owners.push((
            crate::resolve::ClauseOwner::Put(i),
            x.trigger.unwrap(),
            x.start_date,
            x.end_date,
            None,
            vec![],
            calls + resets + j,
        ));
    }
    for (j, (i, x)) in c
        .spec
        .spec
        .resets
        .iter()
        .enumerate()
        .filter(|(_, x)| x.trigger.is_some())
        .enumerate()
    {
        owners.push((
            crate::resolve::ClauseOwner::Reset(i),
            x.trigger.unwrap(),
            c.valuation_date.add_days(1),
            c.calendar
                .adjust(x.effective_date, ql_time::BusinessDayConvention::Following)?,
            None,
            vec![],
            calls + j,
        ));
    }
    for (owner, rule, start, end, protection, waivers, index) in owners {
        let q = HistoryDfa::new(rule, crate::resolve::owning_counter(c, index)?, max)?;
        let stride = out.count;
        out.count = out
            .count
            .checked_mul(q.next.len())
            .filter(|n| *n <= max)
            .ok_or_else(|| limit("joint rolling quotient budget"))?;
        out.initial += stride * q.initial;
        out.triggers.push(TriggerLayer {
            space: TriggerStateSpace {
                rule,
                state_count: q.next.len(),
            },
            quotient: Some(q),
            start,
            end,
            protection,
            waivers,
            owner,
            stride,
        });
    }
    Ok(out)
}

// The last rollback is conditional on the observed quote. Sample each
// available claim before applying the nonlinear exercise decision. Keep the
// legal-state rows intact so same-close resets can still select their owner.
#[derive(Clone, Copy)]
pub(super) struct ValuationQuote<'a> {
    eb: &'a EbContext<'a>,
    pub(super) spot: JumpJet,
    offset: usize,
}

impl<'a> ValuationQuote<'a> {
    pub(super) fn new(eb: &'a EbContext<'a>, spot: f64, level: usize) -> Self {
        Self {
            eb,
            spot: eb.seed(spot, EbTwoNameRiskParameter::Spot),
            offset: level * eb.dimensions(),
        }
    }

    pub(super) fn project(self, row: &mut [JumpJet]) -> Result<(), CbPricingError> {
        let v = self.eb.interpolate(&row[self.offset..], 0, self.spot)?;
        row.fill(v);
        Ok(())
    }

    pub(super) fn project_grid(
        self,
        values: &mut [Vec<JumpJet>],
        cash: &mut [Vec<JumpJet>],
    ) -> Result<(), CbPricingError> {
        for row in values.iter_mut().chain(cash) {
            self.project(row)?;
        }
        Ok(())
    }

    pub(super) fn immediate(
        self,
        shares: JumpJet,
        cash: JumpJet,
        n: usize,
    ) -> (Vec<JumpJet>, Vec<JumpJet>) {
        (vec![self.spot * shares + cash; n], vec![cash; n])
    }
}

pub(super) struct RollingContext<'a> {
    pub(super) input_spot: f64,
    pub(super) eb: EbContext<'a>,
    pub(super) config: &'a CbRollingDeliveryPideConfig,
    pub(super) risk: &'a [CbRollingDeliveryRiskParameter],
    pub(super) thresholds: &'a [f64],
    pub(super) sessions: &'a [crate::calibration::CbRollingObservationSession],
    pub(super) conversion: bool,
    pub(super) clauses: bool,
    pub(super) mass_error: std::cell::Cell<f64>,
}
impl RollingContext<'_> {
    pub(super) fn rule(&self, index: usize, mut rule: TriggerRule) -> TriggerRule {
        if let Some(&alpha) = self.thresholds.get(index) {
            rule.threshold = alpha;
        }
        rule
    }
    pub(super) fn status(&self, date: Date) -> crate::state::ObservationStatus {
        self.sessions
            .binary_search_by_key(&date, |s| s.date)
            .map_or(crate::state::ObservationStatus::Traded, |i| {
                self.sessions[i].status
            })
    }
    pub(super) fn barrier(&self, index: usize, rule: TriggerRule, strike: f64) -> JumpJet {
        JumpJet {
            val: self.rule(index, rule).threshold * strike,
            d: std::array::from_fn(|j| {
                if self.risk.get(j)
                    == Some(&CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(
                        index,
                    ))
                {
                    strike
                } else {
                    0.0
                }
            }),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn destination(
        &self,
        e: &DeliveryEngine<'_>,
        mask: usize,
        history: usize,
        date: Date,
        spot: [JumpJet; 2],
        strike: f64,
        notice: Option<&NoticeClaim>,
        side: Option<(usize, bool)>,
    ) -> Result<usize, CbPricingError> {
        let observed = self.eb.observed_history(
            e.contract,
            &e.legal,
            history,
            date,
            spot,
            self.status(date),
            side,
            |owner, rule| self.barrier(owner, rule, strike),
        )?;
        let mut next = mask;
        if self.clauses && (notice.is_none() || e.clauses.resets_during_notice) {
            for event in e.contract.events_on(date) {
                if let EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } = &event.kind
                    && e.active(
                        observed,
                        event,
                        Some(rule),
                        spot[0].val.midpoint(spot[1].val),
                        strike,
                    )?
                {
                    let k = e
                        .resets
                        .iter()
                        .position(|(_, id)| id == &event.source_id)
                        .ok_or_else(|| invalid("rolling reset owner"))?;
                    next |= 1 << k;
                }
            }
        }
        Ok(next * e.legal.count + observed)
    }

    fn project(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        date: Date,
        notice: Option<&NoticeClaim>,
        side: Option<(usize, bool)>,
    ) -> Result<DeliveryGrid, CbPricingError> {
        let n = self.eb.spots.len();
        let traded =
            date != e.contract.valuation_date && e.contract.calendar.is_business_day(date)?;
        let reset_event = e
            .contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::Reset { .. }));
        if !traded && !reset_event {
            return Ok(old.clone());
        }
        let (mut values, mut cash) = old.clone();
        let mut projection = HistoryProjection {
            side,
            ..Default::default()
        };
        for mask in 0..e.variants.len() {
            let strike = e.terms(mask, date, TermsStage::CloseObservation, notice)?.0;
            let barriers: Vec<_> = e
                .legal
                .triggers
                .iter()
                .enumerate()
                .filter(|(_, t)| {
                    traded
                        && self.clauses
                        && matches!(
                            self.status(date),
                            crate::state::ObservationStatus::Traded
                                | crate::state::ObservationStatus::LimitHit
                        )
                        && t.observes(date)
                })
                .map(|(i, t)| {
                    (
                        self.rule(i, t.space.rule).threshold,
                        self.barrier(i, t.space.rule, strike),
                    )
                })
                .collect();
            for history in 0..e.legal.count {
                let row = mask * e.legal.count + history;
                for i in 0..4 * n {
                    (values[row][i], cash[row][i]) = projection.cell(
                        &self.eb,
                        old,
                        i,
                        &barriers,
                        strike,
                        self.config.subgrid == CbRollingSubgrid::CellAverage,
                        |piece| {
                            self.destination(e, mask, history, date, piece, strike, notice, side)
                        },
                    )?;
                }
            }
        }
        self.mass_error
            .set(self.mass_error.get().max(projection.mass_error));
        Ok((values, cash))
    }
}

impl EbContext<'_> {
    /// None selects the contractual value. Some((lane, left)) compares
    /// exact ties after an infinitesimal negative or positive lane bump.
    pub(super) fn compare(
        &self,
        a: JumpJet,
        b: JumpJet,
        side: Option<(usize, bool)>,
    ) -> std::cmp::Ordering {
        let primal = a.val.partial_cmp(&b.val).unwrap();
        let Some((j, left)) = side.filter(|_| primal.is_eq()) else {
            return primal;
        };
        let direction = a.d[j].partial_cmp(&b.d[j]).unwrap();
        if !direction.is_eq() {
            self.mark(a - b);
        }
        if left { direction.reverse() } else { direction }
    }

    /// The endpoints are ordered and every relevant barrier is a cut.
    /// No representable midpoint is needed, even one ULP from the next cut.
    pub(super) fn compare_piece(
        &self,
        piece: [JumpJet; 2],
        barrier: JumpJet,
        side: Option<(usize, bool)>,
    ) -> std::cmp::Ordering {
        self.compare(piece[0], barrier, side)
            .then_with(|| self.compare(piece[1], barrier, side))
    }

    pub(super) fn qualifies(
        &self,
        piece: [JumpJet; 2],
        barrier: JumpJet,
        direction: crate::contract::TriggerDirection,
        side: Option<(usize, bool)>,
    ) -> bool {
        use crate::contract::TriggerDirection::*;
        let order = self.compare_piece(piece, barrier, side);
        match direction {
            AtLeast => order.is_ge(),
            Greater => order.is_gt(),
            AtMost => order.is_le(),
            Less => order.is_lt(),
        }
    }

    /// Integrate the linear interpolant with a normalized cell weight.
    /// Work in local coordinates so that neither price*width nor width²
    /// is needed. A moving, zero-width interval can carry a tangent.
    pub(super) fn cell_integral(
        &self,
        values: &[JumpJet],
        state: usize,
        mut left: JumpJet,
        b: JumpJet,
        width: f64,
    ) -> JumpJet {
        let spots = &self.spots;
        let n = spots.len();
        let row = &values[state * n..(state + 1) * n];
        let first = spots.partition_point(|s| *s <= left.val).clamp(1, n - 1);
        let mut result = jc(0.0);
        for hi in first..n {
            let lo = hi - 1;
            let right = if spots[hi] < b.val { jc(spots[hi]) } else { b };
            let step = spots[hi] - spots[lo];
            let u = (left - spots[lo]) / step;
            let v = (right - spots[lo]) / step;
            let mid = row[lo] + (row[hi] - row[lo]) * ((u + v) * 0.5);
            result += mid * ((right - left) / width);
            if right.val == b.val {
                break;
            }
            left = right;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observed_history(
        &self,
        contract: &ResolvedConvertibleBond,
        legal: &LegalLayers,
        history: usize,
        date: Date,
        piece: [JumpJet; 2],
        status: crate::state::ObservationStatus,
        side: Option<(usize, bool)>,
        mut barrier: impl FnMut(usize, TriggerRule) -> JumpJet,
    ) -> Result<usize, CbPricingError> {
        if date == contract.valuation_date || !contract.calendar.is_business_day(date)? {
            return Ok(history);
        }
        let mut observed = history;
        for (owner, t) in legal.triggers.iter().enumerate() {
            let old = history / t.stride % t.space.state_count;
            let seed = t.history_start(contract, date, old);
            let new = if t.observes(date) {
                let rule = t.space.rule;
                let b = barrier(owner, rule);
                if !b.val.is_finite() || b.d.iter().any(|d| !d.is_finite()) {
                    return Err(invalid("unrepresentable rolling barrier"));
                }
                let bit = self.qualifies(piece, b, rule.direction, side);
                if let Some(q) = &t.quotient {
                    q.observation(seed, bit, status, rule.missing_policy)?
                } else {
                    t.transition(seed, bit)
                }
            } else {
                seed
            };
            observed = observed - old * t.stride + new * t.stride;
        }
        Ok(observed)
    }
}

/// Reprice only the directions which can change a cell partition.
#[derive(Clone, Copy, Default)]
pub(super) struct HistoryProjection {
    pub(super) side: Option<(usize, bool)>,
    pub(super) knots: [bool; 32],
    pub(super) mass_error: f64,
}

impl HistoryProjection {
    pub(super) fn mark(&mut self, eb: &EbContext<'_>, cut: JumpJet) {
        eb.mark(cut);
        for (flag, d) in self.knots.iter_mut().zip(cut.d) {
            *flag |= d != 0.0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cell(
        &mut self,
        eb: &EbContext<'_>,
        old: &DeliveryGrid,
        i: usize,
        barriers: &[(f64, JumpJet)],
        strike: f64,
        average: bool,
        route: impl Fn([JumpJet; 2]) -> Result<usize, CbPricingError>,
    ) -> Result<(JumpJet, JumpJet), CbPricingError> {
        let n = eb.spots.len();
        let state = i / n;
        let j = i % n;
        let spot = if state < 2 { eb.spots[j] } else { 0.0 };
        let side = self.side;
        if !average || j == 0 || state >= 2 || j + 1 == n || barriers.is_empty() {
            for &(_, barrier) in barriers {
                if spot == barrier.val {
                    self.mark(eb, barrier);
                }
            }
            let dest = route([jc(spot); 2])?;
            return Ok((old.0[dest][i], old.1[dest][i]));
        }
        let half = 0.5 * (spot - eb.spots[j - 1]).min(eb.spots[j + 1] - spot);
        // Recognize a boundary quoted directly in multiplier
        // units, even if multiplying back rounds off the edge.
        let edge = |x: f64| {
            let ratio = x / strike;
            jc(barriers
                .iter()
                .find(|(alpha, _)| *alpha == ratio)
                .map_or(x, |(_, b)| b.val))
        };
        let a = edge(spot - half);
        let b = edge(spot + half);
        let width = b.val - a.val;
        if a.val >= spot || b.val <= spot {
            return Err(invalid("unrepresentable rolling control cell"));
        }
        let mut cuts = vec![a, b];
        for &(_, barrier) in barriers {
            if barrier.val == a.val || barrier.val == b.val {
                self.mark(eb, barrier);
            }
            if eb.compare(barrier, a, side).is_gt() && eb.compare(barrier, b, side).is_lt() {
                cuts.push(barrier);
            }
        }
        cuts.sort_by(|a, b| eb.compare(*a, *b, side));
        cuts.dedup_by(|a, b| {
            if a.val == b.val {
                self.mark(eb, *a - *b);
            }
            eb.compare(*a, *b, side).is_eq()
        });
        let dest = route([cuts[0], cuts[1]])?;
        let mut uniform = true;
        let mut value = jc(0.0);
        let mut floor = jc(0.0);
        let mut mass = 0.0;
        for (k, pair) in cuts.windows(2).enumerate() {
            let next = if k == 0 {
                dest
            } else {
                route([pair[0], pair[1]])?
            };
            // No smoothing when both sides carry the same linear
            // traces, even if an inactive clause changed history.
            uniform &= next == dest
                || (i - 1..=i + 1).all(|p| {
                    old.0[next][p].val == old.0[dest][p].val
                        && old.1[next][p].val == old.1[dest][p].val
                });
            if uniform && k + 2 == cuts.len() {
                return Ok((old.0[dest][i], old.1[dest][i]));
            }
            mass += (pair[1].val - pair[0].val) / width;
            // Moving endpoints supply the Leibniz terms, including
            // intervals with zero width on the nominal path.
            value += eb.cell_integral(&old.0[next], state, pair[0], pair[1], width);
            floor += eb.cell_integral(&old.1[next], state, pair[0], pair[1], width);
        }
        let error = (mass - 1.0).abs();
        if error > 1e-14 {
            return Err(invalid("rolling projection mass invariant"));
        }

        self.mass_error = self.mass_error.max(error);
        Ok((value, floor))
    }
}

// A legal observation can change discontinuously in just one lane.
// Reprice only the flagged owner without switching unrelated histories.
struct RollingPath<'r, 'a> {
    context: &'r RollingContext<'a>,
    side: Option<(usize, bool)>,
}
impl DeliveryTransport for RollingPath<'_, '_> {
    fn valuation_quote(&self) -> Option<ValuationQuote<'_>> {
        Some(ValuationQuote::new(
            &self.context.eb,
            self.context.input_spot,
            0,
        ))
    }
    fn conversion_enabled(&self) -> bool {
        self.context.conversion
    }
    fn clauses_enabled(&self) -> bool {
        self.context.clauses
    }
    fn chronological_reset_layers(&self) -> bool {
        true
    }
    fn legal_layers(
        &self,
        c: &ResolvedConvertibleBond,
        max: usize,
    ) -> Result<Option<LegalLayers>, CbPricingError> {
        Ok(Some(legal(c, max)?))
    }
    fn project_history(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        date: Date,
        notice: Option<&NoticeClaim>,
    ) -> Result<Option<DeliveryGrid>, CbPricingError> {
        Ok(Some(self.context.project(e, old, date, notice, self.side)?))
    }
    fn reverse_exercise_tie(&self, a: JumpJet, ab: JumpJet, b: JumpJet, bb: JumpJet) -> bool {
        self.context.eb.reverse_exercise_tie(a, ab, b, bb)
    }
    fn dimensions(&self) -> usize {
        self.context.eb.dimensions()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        self.context.eb.primary_spot(i)
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        self.context.eb.reserve(s, n)
    }
    fn append_times(&self, d: Date, t: f64, times: &mut Vec<f64>) {
        self.context.eb.append_times(d, t, times)
    }
    fn has_election(&self, d: Date) -> bool {
        self.context.eb.has_election(d)
    }
    fn secondary_actions(&self, _: Date) -> Vec<&CorporateAction> {
        vec![]
    }
    fn action_value(
        &self,
        v: &[JumpJet],
        i: usize,
        a: &CorporateAction,
        axis: usize,
    ) -> Result<JumpJet, CbPricingError> {
        self.context.eb.action_value(v, i, a, axis)
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        d: Date,
        t: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.context.eb.election(e, d, t)
    }
    fn transport(
        &self,
        m: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        pending: Option<usize>,
        oas: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.context.eb.transport(m, v, b, l, r, p, pending, oas)
    }
    fn transport_live(
        &self,
        e: &DeliveryEngine<'_>,
        row: usize,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        ratio: f64,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.context.eb.transport_live(e, row, v, b, l, r, p, ratio)
    }
    fn begin_rollback(&self) {
        self.context.eb.begin_rollback()
    }
    fn transport_steps(&self) -> usize {
        self.context.eb.steps.get()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn price_cb_rolling_window_jump_delivery_with_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &CbRollingDeliveryPideConfig,
    risk: &CbRollingDeliveryTangentRequest<'_>,
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    price_cb_rolling_window_jump_delivery_with_sessions_and_tangents(
        contract,
        market,
        jumps,
        delivery,
        clauses,
        spreads,
        config,
        &[],
        risk,
    )
}

/// Session-aware rolling delivery entry point.  The historical wrapper above
/// intentionally retains its zero-session behaviour; callers that provide
/// future observation statuses must use this entry point so Suspended,
/// LimitHit and Traded dates are consumed by the exact history DFA.
#[allow(clippy::too_many_arguments)]
pub fn price_cb_rolling_window_jump_delivery_with_sessions_and_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &CbRollingDeliveryPideConfig,
    future_sessions: &[crate::calibration::CbRollingObservationSession],
    risk: &CbRollingDeliveryTangentRequest<'_>,
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    rolling_price(
        contract,
        market,
        jumps,
        delivery,
        clauses,
        spreads,
        config,
        risk,
        &[],
        future_sessions,
        None,
        (true, true),
        None,
    )
}

pub(crate) fn validate_rolling_sessions(
    c: &ResolvedConvertibleBond,
    sessions: &[crate::calibration::CbRollingObservationSession],
) -> Result<(), CbPricingError> {
    for (i, s) in sessions.iter().enumerate() {
        if s.date <= c.valuation_date
            || s.date > c.spec.spec.maturity_date
            || i > 0 && s.date <= sessions[i - 1].date
            || !c.calendar.is_business_day(s.date)?
        {
            return Err(invalid(
                "future rolling session must be unique and inside the released business-day horizon",
            ));
        }
    }
    Ok(())
}

/// The public solve and its frozen calibration grid must agree at
/// every barrier. Leave the zero state outside the positive grid.
pub(crate) fn rolling_spot_grid(
    config: &CbRollingDeliveryPideConfig,
) -> Result<Vec<f64>, CbPricingError> {
    let (lo, hi) = config.positive_spot_bounds;
    let n = config.pide.afv.spot_nodes;
    if n < 3 || !positive(lo) || !positive(hi) || lo >= hi {
        return Err(invalid("invalid rolling physical geometry"));
    }
    let mut spots = Vec::new();
    spots
        .try_reserve_exact(n.checked_add(1).ok_or_else(|| limit("rolling grid size"))?)
        .map_err(|_| limit("rolling grid allocation"))?;
    spots.push(0.0);
    spots.extend((0..n - 1).map(|i| lo + (hi - lo) * (i as f64 / (n - 1) as f64)));
    spots.push(hi);
    if spots.windows(2).any(|s| s[0] >= s[1]) {
        return Err(invalid("rolling spot grid has coincident nodes"));
    }
    Ok(spots)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rolling_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &CbRollingDeliveryPideConfig,
    risk: &CbRollingDeliveryTangentRequest<'_>,
    thresholds: &[f64],
    sessions: &[crate::calibration::CbRollingObservationSession],
    geometry: Option<&EbPanelGeometry>,
    features: (bool, bool),
    anchor: Option<EbTwoNameAnchor>,
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    validate_rolling_sessions(contract, sessions)?;
    let (lo, hi) = config.positive_spot_bounds;
    let cfg = &config.pide;
    if !nonnegative(config.volatility_cap)
        || !nonnegative(cfg.diagnostics.convergence_tolerance)
        || cfg.afv.time_steps == 0
        || cfg.afv.smoothing_width != 0.0
        || cfg.afv.future_trigger_mode != crate::state::FutureTriggerMode::ExactDiscreteState
        || risk.parameters.len() > 32
        || risk
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| risk.parameters[..i].contains(p))
        || !nonnegative(market.spot)
        || market.spot > hi
        || market.spot > 0.0 && market.spot < lo
    {
        return Err(invalid(
            "rolling solver requires exact histories, hard exercise, finite physical bounds and unique lanes",
        ));
    }
    if anchor.is_some()
        && (cfg.afv.jdcev.is_some()
            || cfg.afv.use_volatility_smile
            || market.cross_currency.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "rolling anchors require flat single-currency dynamics".into(),
        ));
    }
    let input_spot = market.spot;
    let mut admitted_market = market.clone();
    if input_spot == 0.0 {
        admitted_market.spot = lo;
        if let Some(surface) = &mut admitted_market.equity_surface {
            surface.spot = lo;
        }
    }
    let market = &admitted_market;
    let vol = market
        .equity_surface
        .ok_or_else(|| invalid("delivery volatility missing"))?
        .flat_volatility;
    if !nonnegative(vol) || vol > config.volatility_cap {
        return Err(invalid("rolling volatility exceeds fixed geometry cap"));
    }
    let cells_per_state = cfg
        .afv
        .spot_nodes
        .checked_add(1)
        .and_then(|n| n.checked_mul(4 * 33 * 16))
        .ok_or_else(|| limit("rolling grid size"))?;
    let state_budget = cfg
        .max_legal_states
        .min(cfg.afv.max_working_cells / cells_per_state);
    if state_budget == 0 {
        return Err(limit("rolling state storage"));
    }
    let legal = legal(contract, state_budget)?;
    let owner_history_states: Vec<_> = legal
        .triggers
        .iter()
        .map(|t| {
            (
                match t.owner {
                    crate::resolve::ClauseOwner::Call(i) => format!("call-{i}"),
                    crate::resolve::ClauseOwner::Put(i) => format!("put-{i}"),
                    crate::resolve::ClauseOwner::Reset(i) => format!("reset-{i}"),
                },
                t.space.state_count,
            )
        })
        .collect();
    if !thresholds.is_empty()
        && (thresholds.len() != owner_history_states.len()
            || thresholds.iter().any(|a| !positive(*a)))
    {
        return Err(invalid("invalid future-only rolling threshold overrides"));
    }
    for p in risk.parameters {
        if matches!(p,CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i) if *i>=owner_history_states.len())
        {
            return Err(invalid("rolling threshold owner index out of bounds"));
        }
    }
    let resets = contract
        .spec
        .spec
        .resets
        .iter()
        .filter(|r| r.trigger.is_some())
        .count();
    if resets > 10 {
        return Err(limit("rolling reset subset bound"));
    }
    let strike_layers = 1usize << resets;
    let states = legal
        .count
        .checked_mul(strike_layers)
        .filter(|n| *n <= cfg.max_legal_states)
        .ok_or_else(|| limit("rolling history/reset product"))?;
    states
        .checked_mul(cells_per_state / (4 * 33 * 16))
        .and_then(|n| n.checked_mul(4 * 33 * 16))
        .filter(|n| *n <= cfg.afv.max_working_cells)
        .ok_or_else(|| limit("rolling working-cell budget"))?;
    let mut directions = vec![];
    let mut erisk = vec![];
    let mut transport_lanes = vec![];
    for (lane, p) in risk.parameters.iter().enumerate() {
        use CbRollingDeliveryRiskParameter as R;
        use EbTwoNameRiskParameter as E;
        let direction = match p {
            R::Market(p) => Some(DeliveryDirection::Market(*p)),
            R::PendingRecovery => Some(DeliveryDirection::PendingRecovery),
            R::LiquidityOas => Some(DeliveryDirection::LiquidityOas),
            R::PendingBorrow => Some(DeliveryDirection::PendingBorrowShift),
            R::Spot | R::OwnerThresholdMultiplier(_) => None,
        };
        if let Some(direction) = direction {
            directions.push(direction);
            transport_lanes.push(lane);
        }
        erisk.push(match p {
            R::Spot => E::Spot,
            R::PendingRecovery => E::PendingCashRecovery,
            R::LiquidityOas => E::LiquidityOas,
            R::PendingBorrow => E::PendingBorrow,
            R::Market(p) => match p {
                JumpRiskParameter::FlatVolatility => E::FlatVolatility,
                JumpRiskParameter::ParallelRate => E::ParallelRate,
                JumpRiskParameter::ParallelBorrow => E::Carry,
                JumpRiskParameter::Recovery => E::LiveCashRecovery,
                JumpRiskParameter::JumpIntensity => E::JumpIntensity,
                JumpRiskParameter::MertonMean => E::MertonMean,
                JumpRiskParameter::MertonStdDev => E::MertonStdDev,
                JumpRiskParameter::KouUpProbability => E::KouUpProbability,
                JumpRiskParameter::KouUpDecay => E::KouUpDecay,
                JumpRiskParameter::KouDownDecay => E::KouDownDecay,
                _ => E::CommonIntensityPillar(usize::MAX),
            },
            _ => E::CommonIntensityPillar(usize::MAX),
        });
    }
    let mut law = delivery_law(
        jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        }),
        market,
        cfg,
        delivery,
        &directions,
        spreads,
        geometry.map(|g| &g.jumps),
    )?;
    law.scatter_lanes(&transport_lanes, risk.parameters.len());
    let (end_times, issuer_only) = market
        .credit_curve
        .as_ref()
        .map_or((vec![1.0], vec![0.0]), |c| {
            (c.pillar_times.clone(), c.hazard_rates.clone())
        });
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            underlying_only: vec![0.0; end_times.len()],
            common: vec![0.0; end_times.len()],
            end_times,
            issuer_only,
        },
        issuer_only_stock_loss: 1.0,
        nondefault_jumps: jumps,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal {
            recovery: market
                .credit_recovery
                .unwrap_or(contract.spec.spec.default_terms.recovery_rate),
        },
    };
    let pending = EbTwoNameDeliveryPolicy {
        issuer_default: match delivery.default_settlement {
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(recovery) => {
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery }
            }
            _ => EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        },
        dividend_entitlement: delivery.dividend_entitlement,
        adjust_elected_shares_for_corporate_actions: delivery
            .adjust_elected_shares_for_corporate_actions,
    };
    let horizon = (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0;
    let numerics = EbTwoNamePideConfig {
        spot_nodes: cfg.afv.spot_nodes,
        log_half_width: 1.0,
        time_steps_per_year: (cfg.afv.time_steps as f64 / horizon.max(1.0 / 365.0)).ceil() as usize,
        jump_nodes: cfg.jump_nodes,
        jump_tail_tolerance: cfg.jump_tail_tolerance,
        max_legal_states: cfg.max_legal_states,
        max_working_cells: cfg.afv.max_working_cells,
        max_transport_work: cfg.max_jump_work,
        ..Default::default()
    };
    let spots = match geometry {
        Some(g) => g.spots.clone(),
        None => rolling_spot_grid(config)?,
    };
    let context = RollingContext {
        input_spot,
        config,
        risk: risk.parameters,
        thresholds,
        sessions,
        conversion: features.0,
        clauses: features.1,
        mass_error: Default::default(),
        eb: EbContext {
            contract: Some(contract),
            market,
            model: &model,
            policy: &pending,
            spreads,
            numerics: &numerics,
            risk: &erisk,
            pledge: None,
            pledge_risk: &[],
            collateral_shares: Default::default(),
            segregated_fraction: Default::default(),
            geometry,
            rolling_law: Some(&law),
            coordinates: spots.iter().map(|s| jc(*s)).collect(),
            spots,
            jumps: law.tangent_bins.clone(),
            jump_rate: JumpJet {
                val: law.lambda,
                d: std::array::from_fn(|j| {
                    f64::from(
                        risk.parameters.get(j)
                            == Some(&CbRollingDeliveryRiskParameter::Market(
                                JumpRiskParameter::JumpIntensity,
                            )),
                    )
                }),
            },
            left: Default::default(),
            exercise_ties: std::cell::Cell::new([false; 32]),
            affine: Default::default(),
            work: Default::default(),
            steps: Default::default(),
            peak: Default::default(),
            tail: Default::default(),
            martingale: Default::default(),
            kinks: std::cell::Cell::new([false; 32]),
            cohorts: Default::default(),
        },
    };
    let eb = &context.eb;
    let root = eb.seed(input_spot, EbTwoNameRiskParameter::Spot);
    let run = |side| {
        let result = if let Some(anchor) = anchor {
            charge_pide_work(1, 0)?;
            rolling_anchor(&context, anchor, &law)?
        } else {
            delivery_engine_full(
                contract,
                market,
                jumps,
                cfg,
                delivery,
                clauses,
                &[],
                spreads,
                geometry.map(|g| &g.jumps),
                Some(&RollingPath {
                    context: &context,
                    side,
                }),
            )?
        };
        let (price, cash) = if result.value.len() == 1 {
            (result.value[0], result.cash[0])
        } else {
            (
                eb.interpolate(&result.value, 0, root)?,
                eb.interpolate(&result.cash, 0, root)?,
            )
        };
        Ok::<_, CbPricingError>((result, price, cash))
    };
    let (result, mut price, mut cash) = run(None)?;
    let mut unavailable = [false; 32];
    let ties = eb.exercise_ties.get();
    let kinks = eb.kinks.get();
    // Allow roundoff between equivalent stencil evaluations, while
    // retaining small economic jumps in either price or cash.
    let changed = |a: f64, b: f64| (a - b).abs() > 32.0 * f64::EPSILON * a.abs().max(b.abs());
    let jump = |v: &JumpJet, b: &JumpJet| changed(price.val, v.val) || changed(cash.val, b.val);
    let replay = |side, left| {
        eb.left.set(left);
        eb.affine.borrow_mut().clear();
        run(side).map(|(_, v, b)| (v, b))
    };
    let owner_kink = |j: usize| {
        kinks[j]
            && matches!(
                risk.parameters[j],
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(_)
            )
    };
    if (0..risk.parameters.len()).any(|j| (ties[j] || kinks[j]) && !owner_kink(j)) {
        let (v, b) = replay(None, true)?;
        for (j, flag) in unavailable[..risk.parameters.len()].iter_mut().enumerate() {
            if !owner_kink(j) && (ties[j] || kinks[j]) {
                *flag = jump(&v, &b)
                    || eb.slope_changed(&price, &v, j, input_spot)
                    || eb.slope_changed(&cash, &b, j, input_spot);
            }
        }
    }
    for (j, flag) in unavailable[..risk.parameters.len()].iter_mut().enumerate() {
        if owner_kink(j) {
            // When cuts coincide, the nominal partition keeps just one
            // owner's tangent. Only the two split directions identify it.
            let (v, b) = replay(Some((j, false)), false)?;
            if jump(&v, &b) {
                *flag = true;
                continue;
            }
            let (left, floor) = replay(Some((j, true)), eb.exercise_ties.get()[j])?;
            *flag = jump(&left, &floor)
                || eb.slope_changed(&v, &left, j, input_spot)
                || eb.slope_changed(&b, &floor, j, input_spot);
            price.d[j] = v.d[j];
            cash.d[j] = b.d[j];
        }
    }
    let mut request = CbPricingRequest::default();
    request.risk.include_greeks = false;
    let mut valuation = price_with_callback(contract, market, &request, &|c, _, d| {
        // The template bond's redemption does not settle a separate anchor.
        if anchor.is_some() {
            return Ok((
                price.val,
                cash.val,
                price.val - cash.val,
                crate::diagnostics::ModelDiagnostics::for_contract(c),
            ));
        }
        Ok(result.components_at(
            c,
            d,
            price,
            cash,
            "exact rolling-history DFA; physical-grid jump delivery",
        ))
    })?;
    if input_spot == 0.0 {
        valuation.parity = 0.0;
        valuation.premium = crate::risk::cash_to_per_100(contract, price.val);
    }
    let sensitivities = risk
        .parameters
        .iter()
        .enumerate()
        .map(|(j, &parameter)| {
            if !unavailable[j] {
                match parameter {
                    CbRollingDeliveryRiskParameter::Spot => valuation.greeks.delta = price.d[j],
                    CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility) => {
                        valuation.greeks.vega = price.d[j]
                    }
                    CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate) => {
                        valuation.greeks.rho = price.d[j]
                    }
                    CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelHazard) => {
                        valuation.greeks.cs01 = price.d[j]
                    }
                    _ => {}
                }
            }
            CbRollingDeliverySensitivity {
                parameter,
                price: (!unavailable[j]).then_some(price.d[j]),
                cash_component: (!unavailable[j]).then_some(cash.d[j]),
                status: if unavailable[j] {
                    if ties[j] {
                        DeliveryDerivativeStatus::ExerciseTie
                    } else {
                        DeliveryDerivativeStatus::InterpolationKnot
                    }
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                },
            }
        })
        .collect();
    Ok(CbRollingDeliveryPideReport {
        valuation,
        sensitivities,
        owner_history_states,
        reachable_legal_states: result.states,
        strike_layers,
        notice_cohorts: result.rollbacks.saturating_sub(1),
        pending_cohorts: context.eb.cohorts.get(),
        peak_working_cells: context.eb.peak.get(),
        transport_work: context.eb.work.get(),
        max_transition_mass_error: context.mass_error.get(),
        max_martingale_residual: context.eb.martingale.get(),
        local_series_tail_bound: context.eb.tail.get(),
    })
}

fn rolling_anchor(
    context: &RollingContext<'_>,
    anchor: EbTwoNameAnchor,
    law: &JumpLaw,
) -> Result<DeliveryEngineResult, CbPricingError> {
    let eb = &context.eb;
    let (time, strike, recovery, equity, discount) = match anchor {
        EbTwoNameAnchor::Survival {
            name: EbCreditName::Issuer,
            time,
        } => (time, 0.0, 0.0, false, false),
        EbTwoNameAnchor::CreditZeroCoupon {
            name: EbCreditName::Issuer,
            time,
            recovery,
        } => (time, 0.0, recovery, false, true),
        EbTwoNameAnchor::EquityForward { time } => (time, 0.0, 0.0, true, true),
        EbTwoNameAnchor::EquityCall { time, strike } => (time, strike, 0.0, true, true),
        _ => return Err(invalid("rolling panel supports only single-name anchors")),
    };
    if !nonnegative(time)
        || !nonnegative(strike)
        || !(0.0..=1.0).contains(&recovery)
        || time > i32::MAX as f64 / 730.0
    {
        return Err(invalid("invalid rolling anchor"));
    }
    if !equity
        && (time * eb.numerics.time_steps_per_year as f64)
            .ceil()
            .max(1.0) as usize
            > eb.numerics.max_transport_work
    {
        return Err(limit("rolling anchor clock"));
    }
    if equity && time == 0.0 {
        let spot = eb.seed(eb.market.spot, EbTwoNameRiskParameter::Spot);
        if spot.val == strike {
            eb.mark(spot);
        }
        let intrinsic = if spot.val > strike || (spot.val == strike && eb.left.get()) {
            spot - strike
        } else {
            jc(0.0)
        };
        return Ok(DeliveryEngineResult {
            spots: vec![spot.val],
            value: vec![intrinsic],
            cash: vec![jc(0.0)],
            kink: false,
            status: DeliveryDerivativeStatus::SmoothBranch,
            rollbacks: 1,
            steps: 0,
            transport_work: 0,
            states: 1,
        });
    }
    let mut times = if equity {
        eb.numerics.clock(0.0, time)?
    } else {
        vec![0.0, time]
    };
    times.extend(eb.market.curve_knot_times(time));
    eb.append_times(eb.market.valuation_date, time, &mut times);
    let dividends: Vec<_> = eb
        .market
        .dividends
        .iter()
        .map(|d| ((d.date - eb.market.valuation_date) as f64 / 365.0, d.amount))
        .filter(|(t, _)| *t > 0.0 && *t <= time)
        .collect();
    if equity {
        times.extend(dividends.iter().map(|(t, _)| *t));
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let n = eb.spots.len();
    let mut value = vec![jc(1.0); 4 * n];
    if equity {
        for (i, v) in value.iter_mut().enumerate() {
            let s = eb.primary_spot(i);
            *v = jc((s - strike).max(0.0));
        }
        for w in times.windows(2).rev() {
            for (_, amount) in dividends.iter().filter(|(t, _)| *t == w[1]) {
                let old = value.clone();
                for (i, v) in value.iter_mut().enumerate() {
                    let action = CorporateAction::Dividend {
                        ex_date: eb.market.valuation_date,
                        amount_per_share: *amount,
                        source_id: String::new(),
                    };
                    *v = eb.action_value(&old, i, &action, 0)?;
                }
            }
            value = eb.evolve(&value, (0, 0), w[0], w[1], EbComponent::Equity, false)?;
        }
    } else {
        let mut v = jc(1.0);
        for w in times.windows(2).rev() {
            let seeds = law.event_seeds(eb.market, w[0], w[1]);
            let h = JumpJet {
                val: eb.market.average_hazard_rate(w[0], w[1]),
                d: seeds[3],
            };
            let r = if discount {
                JumpJet {
                    val: eb.market.instantaneous_rate(w[0], w[1]),
                    d: seeds[2],
                }
            } else {
                jc(0.0)
            };
            let dt = w[1] - w[0];
            v = eb_panel::credit_step(v, [h, jc(0.0), jc(0.0)], r, recovery, dt);
        }
        value.fill(v);
    }
    let cash = if equity {
        vec![jc(0.0); value.len()]
    } else {
        value.clone()
    };
    Ok(DeliveryEngineResult {
        spots: (0..4 * n).map(|i| eb.primary_spot(i)).collect(),
        value,
        cash,
        kink: false,
        status: DeliveryDerivativeStatus::SmoothBranch,
        rollbacks: 1,
        steps: eb.steps.get(),
        transport_work: eb.work.get(),
        states: 1,
    })
}
