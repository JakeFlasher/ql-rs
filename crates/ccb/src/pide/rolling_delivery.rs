//! Exact expiring histories with chronological reset masks. Cell-average
//! tangents differentiate the stated spatial projection, not a smoothed payoff.
use super::*;
use crate::contract::MissingObservationPolicy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRollingSubgrid {
    HardNodes,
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

pub(super) struct RollingContext<'a> {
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
            .iter()
            .find(|s| s.date == date)
            .map_or(crate::state::ObservationStatus::Traded, |s| s.status)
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
        spot: f64,
        strike: f64,
        notice: Option<&NoticeClaim>,
        observation: Option<(usize, bool)>,
    ) -> Result<usize, CbPricingError> {
        let mut observed = history;
        if date != e.contract.valuation_date && e.contract.calendar.is_business_day(date)? {
            for (owner, t) in e.legal.triggers.iter().enumerate() {
                let old = history / t.stride % t.space.state_count;
                let new = if t.waivers.iter().any(|(a, b)| date >= *a && date <= *b) {
                    0
                } else if date >= t.start && date <= t.end && t.protection.is_none_or(|p| date > p)
                {
                    t.quotient.as_ref().unwrap().observation(
                        old,
                        observation
                            .filter(|(index, _)| *index == owner)
                            .map_or_else(
                                || self.rule(owner, t.space.rule).qualifies(spot, strike),
                                |(_, bit)| bit,
                            ),
                        self.status(date),
                        t.space.rule.missing_policy,
                    )?
                } else {
                    old
                };
                observed = observed - old * t.stride + new * t.stride;
            }
        }
        let mut next = mask;
        if self.clauses && (notice.is_none() || e.clauses.resets_during_notice) {
            for event in e.contract.events_on(date) {
                if let EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } = &event.kind
                    && e.active(observed, event, Some(rule), spot, strike)?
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
    pub(super) fn integral(
        &self,
        values: &[JumpJet],
        state: usize,
        a: JumpJet,
        b: JumpJet,
    ) -> JumpJet {
        let n = self.eb.spots.len();
        let mut cuts = vec![a];
        cuts.extend(
            self.eb
                .spots
                .iter()
                .filter(|s| **s > a.val && **s < b.val)
                .map(|s| jc(*s)),
        );
        cuts.push(b);
        let mut result = jc(0.0);
        for w in cuts.windows(2) {
            let mid = 0.5 * (w[0].val + w[1].val);
            let hi = self.eb.spots.partition_point(|s| *s < mid).clamp(1, n - 1);
            let lo = hi - 1;
            let slope = (values[state * n + hi] - values[state * n + lo])
                / (self.eb.spots[hi] - self.eb.spots[lo]);
            let left = w[0] - self.eb.spots[lo];
            let right = w[1] - self.eb.spots[lo];
            result += values[state * n + lo] * (w[1] - w[0])
                + slope * (right * right - left * left) * 0.5;
        }
        result
    }
    fn project(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        date: Date,
        notice: Option<&NoticeClaim>,
    ) -> Result<DeliveryGrid, CbPricingError> {
        let n = self.eb.spots.len();
        let mut values = old.0.clone();
        let mut cash = old.1.clone();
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
        for mask in 0..e.variants.len() {
            let strike = e.terms(mask, date, TermsStage::CloseObservation, notice).0;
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
                        && date >= t.start
                        && date <= t.end
                        && t.protection.is_none_or(|p| date > p)
                        && !t.waivers.iter().any(|(a, b)| date >= *a && date <= *b)
                })
                .map(|(i, t)| (i, self.barrier(i, t.space.rule, strike)))
                .collect();
            for history in 0..e.legal.count {
                let row = mask * e.legal.count + history;
                for i in 0..4 * n {
                    let state = i / n;
                    let j = i % n;
                    let spot = if state < 2 { self.eb.spots[j] } else { 0.0 };
                    if self.config.subgrid == CbRollingSubgrid::HardNodes
                        || j == 0
                        || state >= 2
                        || j + 1 == n
                        || !traded
                    {
                        let mut query = spot;
                        for (_, b) in &barriers {
                            if (spot - b.val).abs() < 1e-12 * (1.0 + spot) {
                                self.eb.mark(*b);
                                if self.eb.left.get() {
                                    query = spot - 1e-10 * (1.0 + spot);
                                }
                            }
                        }
                        let dest =
                            self.destination(e, mask, history, date, query, strike, notice, None)?;
                        values[row][i] = old.0[dest][i];
                        cash[row][i] = old.1[dest][i];
                        continue;
                    }
                    // Symmetric control cells have exact nodal first moments.
                    let half = 0.5
                        * (self.eb.spots[j] - self.eb.spots[j - 1])
                            .min(self.eb.spots[j + 1] - self.eb.spots[j]);
                    let a = spot - half;
                    let b = spot + half;
                    let mut cuts = vec![jc(a), jc(b)];
                    for (_, barrier) in &barriers {
                        if barrier.val > a && barrier.val < b {
                            cuts.push(jc(barrier.val));
                        }
                    }
                    cuts.sort_by(|a, b| a.val.total_cmp(&b.val));
                    cuts.dedup_by(|a, b| a.val == b.val);
                    let boundary_tie = barriers.iter().any(|(_, barrier)| {
                        let tolerance = 1e-12 * (1.0 + barrier.val.abs());
                        (barrier.val - a).abs() <= tolerance
                            || (barrier.val - b).abs() <= tolerance
                            || (barrier.val - spot).abs() <= tolerance
                    });
                    if cuts.len() == 2 && !boundary_tie {
                        let mid = (cuts[0] + cuts[1]) * 0.5;
                        let destination = self
                            .destination(e, mask, history, date, mid.val, strike, notice, None)?;
                        values[row][i] = old.0[destination][i];
                        cash[row][i] = old.1[destination][i];
                        continue;
                    }
                    let mut v = jc(0.0);
                    let mut c = jc(0.0);
                    let mut mass = 0.0;
                    for w in cuts.windows(2) {
                        mass += (w[1].val - w[0].val) / (b - a);
                        let mid = (w[0].val + w[1].val) * 0.5;
                        let dest =
                            self.destination(e, mask, history, date, mid, strike, notice, None)?;
                        v += self.integral(&old.0[dest], state, w[0], w[1]) / (b - a);
                        c += self.integral(&old.1[dest], state, w[0], w[1]) / (b - a);
                    }
                    // Leibniz boundary terms use the left-minus-right value,
                    // not a digital probability derivative. At coincident owners
                    // and cell edges, compare the two directional partitions.
                    for &(owner, barrier) in &barriers {
                        let tol = 1e-12 * (1.0 + barrier.val.abs());
                        if barrier.val < a - tol || barrier.val > b + tol {
                            continue;
                        }
                        let at_left = (barrier.val - a).abs() <= tol;
                        let at_right = (barrier.val - b).abs() <= tol;
                        let coincident = barriers.iter().any(|(other, x)| {
                            *other != owner && (x.val - barrier.val).abs() <= tol
                        });
                        if at_left || at_right || coincident {
                            self.eb.mark(barrier);
                        }
                        if at_left && self.eb.left.get() || at_right && !self.eb.left.get() {
                            continue;
                        }
                        let gap = barriers
                            .iter()
                            .map(|(_, x)| (x.val - barrier.val).abs())
                            .filter(|gap| *gap > tol)
                            .fold(1e-8 * (1.0 + barrier.val.abs()), f64::min)
                            * 0.25;
                        let query = barrier.val + if self.eb.left.get() { -gap } else { gap };
                        let left_bit = matches!(
                            e.legal.triggers[owner].space.rule.direction,
                            crate::contract::TriggerDirection::AtMost
                                | crate::contract::TriggerDirection::Less
                        );
                        let left = self.destination(
                            e,
                            mask,
                            history,
                            date,
                            query,
                            strike,
                            notice,
                            Some((owner, left_bit)),
                        )?;
                        let right = self.destination(
                            e,
                            mask,
                            history,
                            date,
                            query,
                            strike,
                            notice,
                            Some((owner, !left_bit)),
                        )?;
                        let x = jc(barrier.val.clamp(a, b));
                        let dv = (self.eb.interpolate(&old.0[left], state, x)?.val
                            - self.eb.interpolate(&old.0[right], state, x)?.val)
                            / (b - a);
                        let dc = (self.eb.interpolate(&old.1[left], state, x)?.val
                            - self.eb.interpolate(&old.1[right], state, x)?.val)
                            / (b - a);
                        for lane in 0..self.risk.len() {
                            v.d[lane] += barrier.d[lane] * dv;
                            c.d[lane] += barrier.d[lane] * dc;
                        }
                    }
                    let error = (mass - 1.0).abs();
                    if error > 1e-14 {
                        return Err(invalid("rolling projection mass invariant"));
                    }
                    self.mass_error.set(self.mass_error.get().max(error));
                    values[row][i] = v;
                    cash[row][i] = c;
                }
            }
        }
        Ok((values, cash))
    }
}
impl DeliveryTransport for RollingContext<'_> {
    fn conversion_enabled(&self) -> bool {
        self.conversion
    }
    fn clauses_enabled(&self) -> bool {
        self.clauses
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
        Ok(Some(self.project(e, old, date, notice)?))
    }
    fn reverse_exercise_tie(&self, a: JumpJet, ab: JumpJet, b: JumpJet, bb: JumpJet) -> bool {
        self.eb.reverse_exercise_tie(a, ab, b, bb)
    }
    fn dimensions(&self) -> usize {
        self.eb.dimensions()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        self.eb.primary_spot(i)
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        self.eb.reserve(s, n)
    }
    fn append_times(&self, d: Date, t: f64, times: &mut Vec<f64>) {
        self.eb.append_times(d, t, times)
    }
    fn has_election(&self, d: Date) -> bool {
        self.eb.has_election(d)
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
        self.eb.action_value(v, i, a, axis)
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        d: Date,
        t: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.eb.election(e, d, t)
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
        self.eb.transport(m, v, b, l, r, p, pending, oas)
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
        self.eb.transport_live(e, row, v, b, l, r, p, ratio)
    }
    fn begin_rollback(&self) {
        self.eb.begin_rollback()
    }
    fn transport_steps(&self) -> usize {
        self.eb.steps.get()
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
            || sessions[..i].iter().any(|old| old.date == s.date)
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
    work: Option<&mut [usize; 2]>,
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    validate_rolling_sessions(contract, sessions)?;
    let (lo, hi) = config.positive_spot_bounds;
    let cfg = &config.pide;
    if !positive(lo)
        || !positive(hi)
        || lo >= hi
        || !nonnegative(config.volatility_cap)
        || cfg.afv.spot_nodes < 3
        || cfg.afv.time_steps == 0
        || cfg.afv.smoothing_width != 0.0
        || cfg.afv.future_trigger_mode != crate::state::FutureTriggerMode::ExactDiscreteState
        || risk.parameters.len() > 32
        || risk
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| risk.parameters[..i].contains(p))
        || market.spot < 0.0
        || market.spot > hi
        || market.spot > 0.0 && market.spot < lo
    {
        return Err(invalid(
            "rolling solver requires exact histories, hard exercise, finite physical bounds and unique lanes",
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
    let spots: Vec<_> = std::iter::once(0.0)
        .chain(
            (0..cfg.afv.spot_nodes)
                .map(|i| lo + (hi - lo) * (i as f64 / (cfg.afv.spot_nodes - 1) as f64)),
        )
        .collect();
    let spots = geometry.map_or(spots, |g| g.spots.clone());
    let context = RollingContext {
        config,
        risk: risk.parameters,
        thresholds,
        sessions,
        conversion: features.0,
        clauses: features.1,
        mass_error: Default::default(),
        eb: EbContext {
            contract,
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
    let solve = || {
        if let Some(anchor) = anchor {
            return rolling_anchor(&context, anchor, &law);
        }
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
            Some(&context),
        )
    };
    let rollbacks = std::cell::Cell::new(0usize);
    let run = || -> Result<DeliveryEngineResult, CbPricingError> {
        rollbacks.set(
            rollbacks
                .get()
                .checked_add(1)
                .ok_or_else(|| limit("rolling rollback count overflow"))?,
        );
        let r = solve()?;
        rollbacks.set(
            rollbacks
                .get()
                .checked_add(r.rollbacks.saturating_sub(1))
                .ok_or_else(|| limit("rolling rollback count overflow"))?,
        );
        Ok(r)
    };
    let output = (|| {
        let result = run()?;
        let root = context.eb.seed(input_spot, EbTwoNameRiskParameter::Spot);
        let price = context.eb.interpolate(&result.value, 0, root)?;
        let cash = context.eb.interpolate(&result.cash, 0, root)?;
        let mut unavailable = [false; 32];
        let ties = context.eb.exercise_ties.get();
        if context.eb.kinks.get().iter().chain(&ties).any(|b| *b) {
            context.eb.left.set(true);
            context.eb.affine.borrow_mut().clear();
            let other = run()?;
            let v = context.eb.interpolate(&other.value, 0, root)?;
            let b = context.eb.interpolate(&other.cash, 0, root)?;
            for j in 0..risk.parameters.len() {
                unavailable[j] = (context.eb.kinks.get()[j]
                    && (price.val - v.val).abs() > 1e-10 * (1.0 + price.val.abs()))
                    || (price.d[j] - v.d[j]).abs()
                        > 1e-10 * (1.0 + price.val.abs() + price.d[j].abs().max(v.d[j].abs()))
                    || (cash.d[j] - b.d[j]).abs()
                        > 1e-10 * (1.0 + cash.val.abs() + cash.d[j].abs().max(b.d[j].abs()));
            }
        }
        let mut request = CbPricingRequest::default();
        request.risk.include_greeks = false;
        let mut valuation = price_with_callback(contract, market, &request, &|c, _, d| {
            let mut p = delivery_components(c, d, &result);
            p.0 = price.val;
            p.1 = cash.val;
            p.2 = price.val - cash.val;
            p.3.capability.mode = "exact rolling-history DFA; physical-grid jump delivery".into();
            Ok(p)
        })?;
        if input_spot == 0.0 {
            valuation.parity = 0.0;
            valuation.premium = price.val * 100.0 / contract.spec.spec.face_per_unit;
        }
        let sensitivities = risk
            .parameters
            .iter()
            .enumerate()
            .map(|(j, &parameter)| {
                if !unavailable[j] {
                    match parameter {
                        CbRollingDeliveryRiskParameter::Spot => valuation.greeks.delta = price.d[j],
                        CbRollingDeliveryRiskParameter::Market(
                            JumpRiskParameter::FlatVolatility,
                        ) => valuation.greeks.vega = price.d[j],
                        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate) => {
                            valuation.greeks.rho = price.d[j]
                        }
                        CbRollingDeliveryRiskParameter::Market(
                            JumpRiskParameter::ParallelHazard,
                        ) => valuation.greeks.cs01 = price.d[j],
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
    })();
    if let Some(work) = work {
        work[0] = work[0]
            .checked_add(rollbacks.get())
            .and_then(|n| n.checked_add(context.eb.cohorts.get()))
            .ok_or_else(|| limit("rolling rollback meter overflow"))?;
        work[1] = work[1]
            .checked_add(context.eb.steps.get())
            .ok_or_else(|| limit("rolling transport meter overflow"))?;
    }
    output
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
    let mut times = vec![0.0, time];
    times.extend(eb.market.curve_knot_times(time));
    eb.append_times(eb.market.valuation_date, time, &mut times);
    let steps = (time * eb.numerics.time_steps_per_year as f64)
        .ceil()
        .max(1.0) as usize;
    if steps > eb.numerics.max_transport_work {
        return Err(limit("rolling anchor clock"));
    }
    if equity {
        times.extend((1..steps).map(|i| time * i as f64 / steps as f64));
    }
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
            v = v * (-(h + r) * dt).exp() + h * recovery * eb_panel::annuity(h + r, dt);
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
        states: 1,
    })
}
