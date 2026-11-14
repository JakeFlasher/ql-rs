//! Exact finite legal/collateral states; physical stock and time remain discretized.
#![forbid(unsafe_code)]
use super::rolling_delivery::{HistoryDfa, RollingContext};
use super::*;
use crate::calibration::CbRollingObservationSession;

#[derive(Clone, Copy)]
pub enum EbRollingPledgeClaim<'a> {
    LiveConvertible,
    FrozenDelivery {
        delivery: &'a ResolvedConversionDelivery,
        state: EbNameState,
        segregated_shares_at_election: f64,
    },
}
pub struct EbRollingCollateralTerms<'a> {
    /// Strictly increasing contractual share lots at valuation; future splits scale all levels.
    pub share_levels: &'a [f64],
    pub initial_level: usize,
    pub observation_dates: &'a [Date],
    // Trigger compares haircut-adjusted Q*S/P with its threshold (AtMost/Less).
    pub maintenance_rule: TriggerRule,
    /// Oldest to newest qualification bits; `None` explicitly means clear history.
    pub initial_maintenance_history: Option<&'a [bool]>,
    pub restore_coverage: f64,
    pub liquidation_haircut: f64,
    pub pending_segregated_fraction: f64,
    pub pending_unsecured_recovery: f64,
    pub pending_fixed_cash_recovery: f64,
}
pub struct EbRollingPledgePideConfig {
    pub rolling: CbRollingDeliveryPideConfig,
    pub poisson_tail_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_collateral_states: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRollingPledgeRiskParameter {
    Market(EbTwoNameRiskParameter),
    // LiveCoverage is inapplicable to an actual-share ledger and is rejected.
    Pledge(EbPledgeRiskParameter),
    OwnerThresholdMultiplier(usize),
    MaintenanceThreshold,
    RestoreCoverage,
}
pub struct EbRollingPledgeTangentRequest<'a> {
    pub parameters: &'a [EbRollingPledgeRiskParameter],
}
pub struct EbRollingPledgeSensitivity {
    pub parameter: EbRollingPledgeRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}
pub struct EbRollingPledgeDeliveryReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub sensitivities: Vec<EbRollingPledgeSensitivity>,
    pub owner_history_states: Vec<(String, usize)>,
    pub collateral_states: usize,
    pub reachable_legal_states: usize,
    pub strike_layers: usize,
    pub pending_cohorts: usize,
    pub notice_cohorts: usize,
    pub peak_working_cells: usize,
    pub transport_work: usize,
    pub max_transition_mass_error: f64,
    pub max_martingale_residual: f64,
    pub local_series_tail_bound: f64,
}

/// Notice contexts are streamed, with this same layout inside each cohort.
struct Layout {
    histories: usize,
    levels: usize,
    contexts: usize,
    nodes: usize,
}
impl Layout {
    fn cells(&self, strikes: usize) -> Option<usize> {
        strikes
            .checked_mul(self.histories)?
            .checked_mul(self.levels)?
            .checked_mul(self.contexts)?
            .checked_mul(4)?
            .checked_mul(self.nodes)
    }
    fn index(&self, r: usize, h: usize, g: usize, c: usize, z: usize, j: usize) -> usize {
        ((((r * self.histories + h) * self.levels + g) * self.contexts + c) * 4 + z) * self.nodes
            + j
    }
}
struct PledgeContext<'a> {
    rolling: RollingContext<'a>,
    terms: &'a EbRollingCollateralTerms<'a>,
    maintenance: HistoryDfa,
    owner_count: usize,
    risk: &'a [EbRollingPledgeRiskParameter],
    discontinuous: std::cell::Cell<[bool; 32]>,
}
impl PledgeContext<'_> {
    fn eb(&self) -> &EbContext<'_> {
        &self.rolling.eb
    }
    fn seed(&self, val: f64, parameter: EbRollingPledgeRiskParameter) -> JumpJet {
        JumpJet {
            val,
            d: std::array::from_fn(|j| f64::from(self.risk.get(j) == Some(&parameter))),
        }
    }
    fn factor(&self, date: Date) -> Result<f64, CbPricingError> {
        let mut factor = 1.0;
        for (_, actions) in delivery_passive_maps(
            self.eb().contract,
            self.eb().market,
            self.eb().contract.valuation_date,
            date,
        )? {
            for action in actions {
                factor *= pending_action_factor(
                    &action,
                    &ConversionDeliveryPolicy {
                        adjust_elected_shares_for_corporate_actions: true,
                        ..self.eb().pending_policy()
                    },
                )?;
            }
        }
        if !positive(factor) {
            return Err(invalid("nonfinite collateral share adjustment"));
        }
        Ok(factor)
    }
    fn hair(&self) -> JumpJet {
        self.seed(
            self.terms.liquidation_haircut,
            EbRollingPledgeRiskParameter::Pledge(EbPledgeRiskParameter::LiquidationHaircut),
        )
    }
    fn maintenance_barrier(&self, shares: f64, principal: f64, restore: bool) -> Option<JumpJet> {
        if principal <= 0.0 || shares == 0.0 {
            return None;
        }
        let threshold = if restore {
            self.seed(
                self.terms.restore_coverage,
                EbRollingPledgeRiskParameter::RestoreCoverage,
            )
        } else {
            self.seed(
                self.terms.maintenance_rule.threshold,
                EbRollingPledgeRiskParameter::MaintenanceThreshold,
            )
        };
        Some(threshold * principal / ((jc(1.0) - self.hair()) * shares))
    }
    fn compare(&self, a: JumpJet, b: JumpJet, lane: Option<usize>) -> std::cmp::Ordering {
        let primal = a.val.partial_cmp(&b.val).unwrap();
        if primal != std::cmp::Ordering::Equal {
            return primal;
        }
        let Some(j) = lane else {
            return primal;
        };
        let d = a.d[j] - b.d[j];
        if d != 0.0 {
            self.eb().mark(a - b);
        }
        (if self.eb().left.get() { -d } else { d })
            .partial_cmp(&0.0)
            .unwrap()
    }
    fn qualifies(
        &self,
        s: JumpJet,
        b: JumpJet,
        direction: crate::contract::TriggerDirection,
        lane: Option<usize>,
    ) -> bool {
        use crate::contract::TriggerDirection::*;
        let c = self.compare(s, b, lane);
        match direction {
            AtLeast => c.is_ge(),
            Greater => c.is_gt(),
            AtMost => c.is_le(),
            Less => c.is_lt(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        e: &DeliveryEngine<'_>,
        mask: usize,
        history: usize,
        level: usize,
        state: usize,
        date: Date,
        spot: JumpJet,
        strike: f64,
        principal: f64,
        factor: f64,
        notice: Option<&NoticeClaim>,
        lane: Option<usize>,
    ) -> Result<(usize, usize, bool), CbPricingError> {
        let mut observed = history;
        let session =
            date != e.contract.valuation_date && e.contract.calendar.is_business_day(date)?;
        if session {
            for (owner, t) in e.legal.triggers.iter().enumerate() {
                let old = history / t.stride % t.space.state_count;
                let new = if t.waivers.iter().any(|(a, b)| date >= *a && date <= *b) {
                    0
                } else if date >= t.start && date <= t.end && t.protection.is_none_or(|p| date > p)
                {
                    t.quotient.as_ref().unwrap().observation(
                        old,
                        self.qualifies(
                            spot,
                            self.rolling.barrier(owner, t.space.rule, strike),
                            t.space.rule.direction,
                            lane,
                        ),
                        self.rolling.status(date),
                        t.space.rule.missing_policy,
                    )?
                } else {
                    old
                };
                observed = observed - old * t.stride + new * t.stride;
            }
        }
        let mut next = mask;
        if notice.is_none() || e.clauses.resets_during_notice {
            for event in e.contract.events_on(date) {
                if let EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } = &event.kind
                    && e.active(observed, event, Some(rule), spot.val, strike)?
                {
                    let k = e
                        .resets
                        .iter()
                        .position(|(_, id)| id == &event.source_id)
                        .ok_or_else(|| invalid("rolling reset identity"))?;
                    next |= 1 << k;
                }
            }
        }
        let mut dest = level;
        if (state == 0 || state == 2)
            && principal > 0.0
            && self.terms.observation_dates.contains(&date)
        {
            let old = history / self.owner_count;
            let bit = match self.maintenance_barrier(
                self.terms.share_levels[level] * factor,
                principal,
                false,
            ) {
                Some(b) => self.qualifies(spot, b, self.terms.maintenance_rule.direction, lane),
                None => true,
            };
            let mut new = self.maintenance.observation(
                old,
                bit,
                self.rolling.status(date),
                self.terms.maintenance_rule.missing_policy,
            )?;
            if self.maintenance.active[new] {
                let found = (level..self.terms.share_levels.len()).find(|g| {
                    self.maintenance_barrier(self.terms.share_levels[*g] * factor, principal, true)
                        .is_some_and(|b| self.compare(spot, b, lane).is_ge())
                });
                let Some(g) = found else {
                    return Ok((next * e.legal.count + observed, level, true));
                };
                dest = g;
                new = 0;
            }
            observed = observed - old * self.owner_count + new * self.owner_count;
        }
        Ok((next * e.legal.count + observed, dest, false))
    }
    fn liquidation(
        &self,
        spot: JumpJet,
        shares: f64,
        principal: f64,
        lane: Option<usize>,
    ) -> JumpJet {
        let EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } =
            self.eb().model.live_default
        else {
            unreachable!()
        };
        let r = self
            .eb()
            .seed(recovery, EbTwoNameRiskParameter::LiveCashRecovery);
        let collateral = (jc(1.0) - self.hair()) * shares * spot;
        let capped = if self.compare(collateral, jc(principal), lane).is_lt() {
            collateral
        } else {
            jc(principal)
        };
        r * principal + (jc(1.0) - r) * capped
    }
    #[allow(clippy::too_many_arguments)]
    fn cell_value(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        date: Date,
        notice: Option<&NoticeClaim>,
        indices: (usize, usize, usize, usize, usize),
        economics: (f64, f64, f64, f64),
        spot: f64,
        half: f64,
        cuts: &[JumpJet],
        lane: Option<usize>,
    ) -> Result<(JumpJet, JumpJet), CbPricingError> {
        let (mask, history, g, state, j) = indices;
        let (strike, principal, factor, due) = economics;
        let n = self.eb().spots.len();
        let shares = self.terms.share_levels[g] * factor;

        if half == 0.0 {
            let (dest, g2, liquidate) = self.route(
                e,
                mask,
                history,
                g,
                state,
                date,
                jc(spot),
                strike,
                principal,
                factor,
                notice,
                lane,
            )?;
            if liquidate {
                let v = self.liquidation(jc(spot), shares, principal, lane) + due;
                return Ok((v, v));
            }
            let i = (g2 * 4 + state) * n + j;
            return Ok((old.0[dest][i], old.1[dest][i]));
        }
        let a = jc(spot - half);
        let b = jc(spot + half);
        let mut partition = vec![a, b];
        partition.extend(
            cuts.iter()
                .copied()
                .filter(|x| self.compare(*x, a, lane).is_gt() && self.compare(*x, b, lane).is_lt()),
        );
        partition.sort_by(|a, b| self.compare(*a, *b, lane));
        // Do not deduplicate coincident cuts: a zero-primal-width
        // interval can carry the entire splitting directional jet.
        let boundary_tie = cuts.iter().any(|cut| {
            let tolerance = 1e-12 * (1.0 + cut.val.abs());
            (cut.val - a.val).abs() <= tolerance
                || (cut.val - b.val).abs() <= tolerance
                || (cut.val - spot).abs() <= tolerance
        });
        if partition.len() == 2 && !boundary_tie {
            let mid = (partition[0] + partition[1]) * 0.5;
            let (dest, g2, liquidate) = self.route(
                e, mask, history, g, state, date, mid, strike, principal, factor, notice, lane,
            )?;
            if !liquidate {
                let i = (g2 * 4 + state) * n + j;
                // Uniform deterministic history/level transitions are exact
                // pullbacks; do not apply the three-point cell average across
                // a kink in the destination grid.
                return Ok((old.0[dest][i], old.1[dest][i]));
            }
        }
        let mut value = jc(0.0);
        let mut cash = jc(0.0);
        let mut mass = jc(0.0);
        let mut moment = jc(0.0);
        for w in partition.windows(2) {
            let mid = (w[0] + w[1]) * 0.5;
            let (dest, g2, liquidate) = self.route(
                e, mask, history, g, state, date, mid, strike, principal, factor, notice, lane,
            )?;
            let width = w[1] - w[0];
            mass += width / (2.0 * half);
            moment += mid * width / (2.0 * half);
            if width.val < 0.0 {
                return Err(invalid("negative joint partition weight"));
            }
            if liquidate {
                let v = self.liquidation(mid, shares, principal, lane) + due;
                value += v * width / (2.0 * half);
                cash += v * width / (2.0 * half);
            } else {
                let offset = g2 * 4 * n;
                value +=
                    self.rolling
                        .integral(&old.0[dest][offset..offset + 4 * n], state, w[0], w[1])
                        / (2.0 * half);
                cash +=
                    self.rolling
                        .integral(&old.1[dest][offset..offset + 4 * n], state, w[0], w[1])
                        / (2.0 * half);
            }
        }
        let moment_error = (moment.val - spot)
            .abs()
            .max(lane.map_or(0.0, |k| moment.d[k].abs()));
        if moment_error > 1e-11 * (1.0 + spot) {
            return Err(invalid("joint collateral first-moment/tangent invariant"));
        }
        let error = (mass.val - 1.0)
            .abs()
            .max(lane.map_or(0.0, |k| mass.d[k].abs()));
        if error > 1e-11 {
            return Err(invalid(
                "joint collateral projection mass/tangent invariant",
            ));
        }
        self.rolling
            .mass_error
            .set(self.rolling.mass_error.get().max(error));
        Ok((value, cash))
    }
    fn project(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        date: Date,
        notice: Option<&NoticeClaim>,
    ) -> Result<DeliveryGrid, CbPricingError> {
        let n = self.eb().spots.len();
        let levels = self.terms.share_levels.len();
        let factor = self.factor(date)?;
        let principal = e.contract.outstanding_principal_after_events_at(
            (date - e.contract.valuation_date) as f64 / 365.0,
        );
        let due: f64 = e
            .contract
            .events_on(date)
            .iter()
            .filter(|e| {
                matches!(e.kind, EventKind::Coupon)
                    || matches!(e.kind, EventKind::Redemption) && e.source_id != "redemption"
            })
            .map(|e| e.cash_amount)
            .sum();
        let session =
            date != e.contract.valuation_date && e.contract.calendar.is_business_day(date)?;
        let traded = matches!(
            self.rolling.status(date),
            crate::state::ObservationStatus::Traded | crate::state::ObservationStatus::LimitHit
        );
        // A history/collateral projection is an event map.  Dates without a
        // traded observation, reset, or maintenance observation must be the
        // identity; smoothing such a date changes values at payoff kinks.
        let reset_event = e
            .contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::Reset { .. }));
        let maintenance_event = self.terms.observation_dates.contains(&date);
        if !(session && traded) && !reset_event && !maintenance_event {
            return Ok(old.clone());
        }
        let mut result = old.clone();
        let layout = Layout {
            histories: e.legal.count,
            levels,
            contexts: 1,
            nodes: n,
        };
        for mask in 0..e.variants.len() {
            let strike = e.terms(mask, date, TermsStage::CloseObservation, notice).0;
            for history in 0..e.legal.count {
                for g in 0..levels {
                    let shares = self.terms.share_levels[g] * factor;
                    let mut cuts = vec![];
                    if session && traded {
                        for (owner, t) in e.legal.triggers.iter().enumerate() {
                            if date >= t.start
                                && date <= t.end
                                && t.protection.is_none_or(|p| date > p)
                                && !t.waivers.iter().any(|(a, b)| date >= *a && date <= *b)
                            {
                                cuts.push(self.rolling.barrier(owner, t.space.rule, strike));
                            }
                        }
                    }
                    if self.terms.observation_dates.contains(&date) && principal > 0.0 {
                        if traded {
                            cuts.extend(self.maintenance_barrier(shares, principal, false));
                        }
                        for &q in &self.terms.share_levels[g..] {
                            cuts.extend(self.maintenance_barrier(q * factor, principal, true));
                        }
                        if shares > 0.0 {
                            cuts.push(jc(principal) / ((jc(1.0) - self.hair()) * shares));
                        }
                    }
                    for event in e.contract.events_on(date) {
                        if let EventKind::CorporateAction(CorporateAction::Dividend {
                            amount_per_share,
                            ..
                        }) = &event.kind
                        {
                            cuts.push(jc(*amount_per_share));
                        }
                    }
                    if cuts
                        .iter()
                        .any(|b| !b.val.is_finite() || b.d.iter().any(|d| !d.is_finite()))
                    {
                        return Err(invalid("unrepresentable collateral barrier"));
                    }
                    for state in 0..4 {
                        for j in 0..n {
                            let spot = if state < 2 { self.eb().spots[j] } else { 0.0 };
                            let cell = self.rolling.config.subgrid == CbRollingSubgrid::CellAverage
                                && session
                                && state < 2
                                && j > 0
                                && j + 1 < n;
                            let half = if cell {
                                0.5 * (spot - self.eb().spots[j - 1])
                                    .min(self.eb().spots[j + 1] - spot)
                            } else {
                                0.0
                            };
                            let evaluate = |lane| {
                                self.cell_value(
                                    e,
                                    old,
                                    date,
                                    notice,
                                    (mask, history, g, state, j),
                                    (strike, principal, factor, due),
                                    spot,
                                    half,
                                    &cuts,
                                    lane,
                                )
                            };
                            let (mut v, mut b) = evaluate(None)?;
                            for lane in 0..self.risk.len() {
                                let (dv, db) = evaluate(Some(lane))?;
                                if !cell
                                    && ((dv.val - v.val).abs() > 1e-10
                                        || (db.val - b.val).abs() > 1e-10)
                                {
                                    let mut flags = self.discontinuous.get();
                                    flags[lane] = true;
                                    self.discontinuous.set(flags);
                                }
                                v.d[lane] = dv.d[lane];
                                b.d[lane] = db.d[lane];
                            }
                            let flat = layout.index(mask, history, g, 0, state, j);
                            let row = flat / (levels * 4 * n);
                            let i = flat % (levels * 4 * n);
                            result.0[row][i] = v;
                            result.1[row][i] = b;
                        }
                    }
                }
            }
        }
        Ok(result)
    }
}
impl DeliveryTransport for PledgeContext<'_> {
    fn chronological_reset_layers(&self) -> bool {
        true
    }
    fn legal_layers(
        &self,
        c: &ResolvedConvertibleBond,
        max: usize,
    ) -> Result<Option<LegalLayers>, CbPricingError> {
        let mut l = rolling_delivery::legal(c, max)?;
        l.initial += l.count * self.maintenance.initial;
        l.count = l
            .count
            .checked_mul(self.maintenance.next.len())
            .filter(|n| *n <= max)
            .ok_or_else(|| limit("collateral history product"))?;
        Ok(Some(l))
    }
    fn project_history(
        &self,
        e: &DeliveryEngine<'_>,
        old: &DeliveryGrid,
        d: Date,
        n: Option<&NoticeClaim>,
    ) -> Result<Option<DeliveryGrid>, CbPricingError> {
        Ok(Some(self.project(e, old, d, n)?))
    }
    fn reverse_exercise_tie(&self, a: JumpJet, ab: JumpJet, b: JumpJet, bb: JumpJet) -> bool {
        self.eb().reverse_exercise_tie(a, ab, b, bb)
    }
    fn dimensions(&self) -> usize {
        self.eb().dimensions() * self.terms.share_levels.len()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        self.eb().primary_spot(i % self.eb().dimensions())
    }
    fn reserve(&self, states: usize, notices: usize) -> Result<(), CbPricingError> {
        let layout = Layout {
            histories: states,
            levels: self.terms.share_levels.len(),
            contexts: notices
                .checked_add(8)
                .ok_or_else(|| limit("notice count"))?,
            nodes: self.eb().spots.len(),
        };
        let cells = layout
            .cells(1)
            .and_then(|n| n.checked_mul(33 * 2))
            .ok_or_else(|| limit("collateral state layout overflow"))?;
        self.eb().reserve(states, notices)?;
        let total = cells
            .checked_add(self.eb().peak.get())
            .filter(|n| *n <= self.eb().numerics.max_working_cells)
            .ok_or_else(|| limit("collateral working-cell budget"))?;
        self.eb().peak.set(total);
        Ok(())
    }
    fn append_times(&self, d: Date, t: f64, times: &mut Vec<f64>) {
        self.eb().append_times(d, t, times);
        times.extend(
            self.terms
                .observation_dates
                .iter()
                .map(|date| (*date - d) as f64 / 365.0)
                .filter(|s| *s >= 0.0 && *s <= t),
        );
    }
    fn has_election(&self, _: Date) -> bool {
        true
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
        let n = self.eb().dimensions();
        let g = i / n;
        self.eb()
            .action_value(&v[g * n..(g + 1) * n], i % n, a, axis)
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let d = resolve_delivery_election(
            e.contract,
            date,
            1.0,
            e.market.spot,
            &self.eb().pending_policy(),
            true,
            Some(terms),
        )?;
        let factor = self.factor(date)?;
        let desired = self.seed(
            self.terms.pending_segregated_fraction,
            EbRollingPledgeRiskParameter::Pledge(EbPledgeRiskParameter::PendingSegregatedFraction),
        ) * d.shares;
        let mut value = vec![];
        let mut cash = vec![];
        for &q in self.terms.share_levels {
            let cap = q * factor;
            let reserved = if desired.val == cap {
                self.eb().mark(desired);
                if self.eb().left.get() {
                    desired
                } else {
                    jc(cap)
                }
            } else if desired.val < cap {
                desired
            } else {
                jc(cap)
            };
            self.eb().segregated_fraction.set(Some(if d.shares > 0.0 {
                reserved / d.shares
            } else {
                jc(0.0)
            }));
            let (v, b) = self.eb().election(e, date, terms)?;
            value.extend(v);
            cash.extend(b);
        }
        self.eb().segregated_fraction.set(None);
        Ok((value, cash))
    }
    fn transport(
        &self,
        _: &ConvertibleMarketSnapshot,
        _: &[JumpJet],
        _: &[JumpJet],
        _: f64,
        _: f64,
        _: f64,
        _: Option<usize>,
        _: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        Err(invalid("collateral transport requires legal row identity"))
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
        let date = e
            .contract
            .valuation_date
            .add_days((l * 365.0 + 1e-9).floor() as i32);
        let factor = self.factor(date)?;
        let n = self.eb().dimensions();
        let mut values = vec![];
        let mut cash = vec![];
        for (g, &q) in self.terms.share_levels.iter().enumerate() {
            self.eb().collateral_shares.set(Some(q * factor));
            let (vv, bb) = self.eb().transport_live(
                e,
                row * self.terms.share_levels.len() + g,
                &v[g * n..(g + 1) * n],
                &b[g * n..(g + 1) * n],
                l,
                r,
                p,
                ratio,
            )?;
            values.extend(vv);
            cash.extend(bb);
        }
        self.eb().collateral_shares.set(None);
        Ok((values, cash))
    }
    fn begin_rollback(&self) {
        self.eb().begin_rollback()
    }
    fn transport_steps(&self) -> usize {
        self.eb().steps.get()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn price_eb_rolling_window_pledge_delivery_with_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbRollingPledgeClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    collateral: &EbRollingCollateralTerms<'_>,
    future_sessions: &[CbRollingObservationSession],
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbRollingPledgePideConfig,
    risk: &EbRollingPledgeTangentRequest<'_>,
) -> Result<EbRollingPledgeDeliveryReport, CbPricingError> {
    use EbRollingPledgeRiskParameter as R;
    validate_rolling_sessions(contract, future_sessions)?;
    let cfg = &numerics.rolling;
    let (lo, hi) = cfg.positive_spot_bounds;
    let terms = collateral;
    if terms.share_levels.is_empty()
        || terms.share_levels.len() > numerics.max_collateral_states
        || terms.initial_level >= terms.share_levels.len()
        || terms.share_levels.iter().any(|q| !nonnegative(*q))
        || terms.share_levels.windows(2).any(|w| w[0] >= w[1])
        || !positive(terms.restore_coverage)
        || !positive(terms.maintenance_rule.threshold)
        || terms.restore_coverage < terms.maintenance_rule.threshold
        || terms.maintenance_rule.window_days == 0
        || terms.maintenance_rule.required_days == 0
        || terms.maintenance_rule.required_days > terms.maintenance_rule.window_days
        || terms
            .initial_maintenance_history
            .is_some_and(|bits| bits.len() > terms.maintenance_rule.window_days)
        || [
            terms.pending_segregated_fraction,
            terms.pending_unsecured_recovery,
            terms.pending_fixed_cash_recovery,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        || !matches!(
            terms.maintenance_rule.direction,
            crate::contract::TriggerDirection::AtMost | crate::contract::TriggerDirection::Less
        )
        || !nonnegative(terms.liquidation_haircut)
        || terms.liquidation_haircut >= 1.0
        || !positive(lo)
        || !positive(hi)
        || lo >= hi
        || !nonnegative(market.spot)
        || market.spot > hi
        || market.spot > 0.0 && market.spot < lo
        || cfg.pide.afv.spot_nodes < 3
        || cfg.pide.afv.time_steps == 0
        || cfg.pide.afv.smoothing_width != 0.0
        || cfg.pide.afv.future_trigger_mode != crate::state::FutureTriggerMode::ExactDiscreteState
        || !nonnegative(cfg.volatility_cap)
        || market
            .equity_surface
            .is_none_or(|s| s.flat_volatility > cfg.volatility_cap)
        || risk.parameters.len() > 32
        || risk
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| risk.parameters[..i].contains(p))
    {
        return Err(invalid(
            "invalid finite collateral ladder, coverage, geometry or tangent lanes",
        ));
    }
    for (i, &date) in terms.observation_dates.iter().enumerate() {
        if date <= contract.valuation_date
            || date > contract.spec.spec.maturity_date
            || terms.observation_dates[..i].contains(&date)
            || !contract.calendar.is_business_day(date)?
        {
            return Err(invalid("invalid collateral observation session"));
        }
    }
    let live = matches!(claim, EbRollingPledgeClaim::LiveConvertible);
    for p in risk.parameters {
        match p {
            R::Pledge(EbPledgeRiskParameter::LiveCoverage)
            | R::Market(EbTwoNameRiskParameter::PendingCashRecovery) => {
                return Err(invalid("absent or ambiguous collateral risk parameter"));
            }
            R::Pledge(
                EbPledgeRiskParameter::LiquidationHaircut
                | EbPledgeRiskParameter::PendingSegregatedFraction,
            )
            | R::OwnerThresholdMultiplier(_)
            | R::MaintenanceThreshold
            | R::RestoreCoverage
                if !live =>
            {
                return Err(invalid(
                    "frozen election cannot change live collateral or clause policy",
                ));
            }
            R::Market(EbTwoNameRiskParameter::LiveCashRecovery) if !live => {
                return Err(invalid("live recovery is absent from a frozen claim"));
            }
            _ => {}
        }
    }
    let mut ordered: Vec<_> = risk
        .parameters
        .iter()
        .copied()
        .filter(|p| matches!(p, R::Market(_)))
        .collect();
    ordered.extend(
        risk.parameters
            .iter()
            .copied()
            .filter(|p| matches!(p, R::Pledge(_))),
    );
    ordered.extend(
        risk.parameters
            .iter()
            .copied()
            .filter(|p| !matches!(p, R::Market(_) | R::Pledge(_))),
    );
    let mr: Vec<_> = ordered
        .iter()
        .filter_map(|p| if let R::Market(p) = p { Some(*p) } else { None })
        .collect();
    let pr: Vec<_> = ordered
        .iter()
        .filter_map(|p| if let R::Pledge(p) = p { Some(*p) } else { None })
        .collect();
    let rr: Vec<_> = ordered
        .iter()
        .map(|p| {
            if let R::OwnerThresholdMultiplier(i) = p {
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(*i)
            } else {
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(usize::MAX)
            }
        })
        .collect();
    let mut pledge = EbPledgeCloseoutTerms {
        live_coverage: 0.0,
        liquidation_haircut: terms.liquidation_haircut,
        pending_segregated_fraction: terms.pending_segregated_fraction,
        pending_unsecured_recovery: terms.pending_unsecured_recovery,
        pending_fixed_cash_recovery: terms.pending_fixed_cash_recovery,
    };
    let horizon = ((contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0)
        .max(1.0 / 365.0);
    let n = EbTwoNamePideConfig {
        spot_nodes: cfg.pide.afv.spot_nodes,
        time_steps_per_year: (cfg.pide.afv.time_steps as f64 / horizon).ceil() as usize,
        jump_nodes: cfg.pide.jump_nodes,
        jump_tail_tolerance: cfg.pide.jump_tail_tolerance,
        poisson_tail_tolerance: numerics.poisson_tail_tolerance,
        max_uniformization_terms: numerics.max_uniformization_terms,
        max_legal_states: cfg.pide.max_legal_states,
        max_working_cells: cfg.pide.afv.max_working_cells,
        max_transport_work: cfg.pide.max_jump_work,
        ..Default::default()
    };
    let old_claim = match claim {
        EbRollingPledgeClaim::LiveConvertible => EbTwoNameClaim::LiveConvertible,
        EbRollingPledgeClaim::FrozenDelivery {
            delivery: d,
            state,
            segregated_shares_at_election: q,
        } => {
            if !nonnegative(q) || !nonnegative(d.shares) || q > d.shares {
                return Err(invalid("frozen segregated shares exceed elected shares"));
            }
            // Both quantities receive exactly the same passive split factors;
            // the invariant fraction survives valuation and future action maps.
            pledge.pending_segregated_fraction = if d.shares > 0.0 { q / d.shares } else { 0.0 };
            EbTwoNameClaim::FrozenDelivery { delivery: d, state }
        }
    };
    let (mut admitted, dead) = validate_eb_inputs(
        contract,
        market,
        model,
        old_claim,
        delivery,
        Some(&pledge),
        spreads,
        &n,
        &EbTwoNameTangentRequest { parameters: &mr },
        &pr,
    )?;
    if market.spot == 0.0 {
        admitted.spot = lo;
        admitted.equity_surface.as_mut().unwrap().spot = lo;
    }
    validate_delivery_policy(
        contract,
        &ConversionDeliveryPolicy {
            default_settlement: PendingDefaultSettlement::Zero,
            dividend_entitlement: delivery.dividend_entitlement,
            adjust_elected_shares_for_corporate_actions: delivery
                .adjust_elected_shares_for_corporate_actions,
        },
    )?;
    let spots: Vec<_> = std::iter::once(0.0)
        .chain(
            (0..cfg.pide.afv.spot_nodes)
                .map(|i| lo + (hi - lo) * i as f64 / (cfg.pide.afv.spot_nodes - 1) as f64),
        )
        .collect();
    if !live {
        let jump = model.nondefault_jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        });
        // Use the legacy frozen transport directly, retaining election recovery
        // basis and split/default/dividend chronology rather than re-electing.
        let geometry = EbPanelGeometry {
            coefficient_times: vec![],
            spots,
            uniformization_rate: 0.0,
            jumps: PreparedJumpGeometry::new(jump, jump, cfg.volatility_cap, &cfg.pide)?,
        };
        let mut geometry = geometry;
        geometry.uniformization_rate =
            frozen_rate_bound(&admitted, model, spreads, cfg, &geometry.spots)?;
        let (r, transport_work) = eb_price_measured(
            contract,
            market,
            model,
            old_claim,
            delivery,
            Some(&pledge),
            clauses,
            spreads,
            &n,
            &EbTwoNameTangentRequest { parameters: &mr },
            &pr,
            Some(&geometry),
        )?;
        let sensitivities = risk
            .parameters
            .iter()
            .map(|&parameter| {
                let (price, cash_component, status) = match parameter {
                    R::Market(p) => {
                        let s = r
                            .pricing
                            .sensitivities
                            .iter()
                            .find(|s| s.parameter == p)
                            .unwrap();
                        (s.price, s.cash_component, s.status)
                    }
                    R::Pledge(p) => {
                        let s = r
                            .pledge_sensitivities
                            .iter()
                            .find(|s| s.parameter == p)
                            .unwrap();
                        (s.price, s.cash_component, s.status)
                    }
                    _ => unreachable!(),
                };
                EbRollingPledgeSensitivity {
                    parameter,
                    price,
                    cash_component,
                    status,
                }
            })
            .collect();
        return Ok(EbRollingPledgeDeliveryReport {
            dirty_value: r.pricing.dirty_value,
            cash_component: r.pricing.cash_component,
            sensitivities,
            owner_history_states: vec![],
            collateral_states: 1,
            reachable_legal_states: 4,
            strike_layers: 1,
            pending_cohorts: r.pricing.pending_cohorts,
            notice_cohorts: 0,
            peak_working_cells: r.pricing.peak_working_cells,
            transport_work,
            max_transition_mass_error: 0.0,
            max_martingale_residual: r.pricing.max_martingale_residual,
            local_series_tail_bound: r.pricing.uniformization_tail_bound,
        });
    }
    let base_cells = spots
        .len()
        .checked_mul(terms.share_levels.len())
        .and_then(|x| x.checked_mul(4 * 33 * 16))
        .ok_or_else(|| limit("collateral layout overflow"))?;
    let state_budget = cfg
        .pide
        .max_legal_states
        .min(cfg.pide.afv.max_working_cells / base_cells);
    if state_budget == 0 {
        return Err(limit("collateral state storage"));
    }
    let mut maintenance = HistoryDfa::new(terms.maintenance_rule, None, state_budget)?;
    if let Some(bits) = terms.initial_maintenance_history {
        if bits.len() > terms.maintenance_rule.window_days {
            return Err(invalid("maintenance history exceeds legal window"));
        }
        for &bit in bits {
            maintenance.initial = maintenance.next[maintenance.initial][usize::from(bit)];
        }
    }
    let legal = rolling_delivery::legal(contract, state_budget / maintenance.next.len())?;
    for p in &ordered {
        if matches!(p,R::OwnerThresholdMultiplier(i) if *i>=legal.triggers.len()) {
            return Err(invalid("rolling pledge owner out of range"));
        }
    }
    let owner_history_states = legal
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
    let reset_count = contract
        .spec
        .spec
        .resets
        .iter()
        .filter(|r| r.trigger.is_some())
        .count();
    let strikes = 1usize
        .checked_shl(u32::try_from(reset_count).map_err(|_| limit("reset count"))?)
        .ok_or_else(|| limit("reset product"))?;
    let h = legal
        .count
        .checked_mul(maintenance.next.len())
        .ok_or_else(|| limit("maintenance history product"))?;
    let layout = Layout {
        histories: h,
        levels: terms.share_levels.len(),
        contexts: 1,
        nodes: spots.len(),
    };
    let cells = layout
        .cells(strikes)
        .and_then(|x| x.checked_mul(33 * 16))
        .filter(|x| *x <= cfg.pide.afv.max_working_cells)
        .ok_or_else(|| limit("collateral preallocation budget"))?;
    if strikes
        .checked_mul(h)
        .is_none_or(|x| x > cfg.pide.max_legal_states)
    {
        return Err(limit("collateral exact legal state budget"));
    }
    let jump = model.nondefault_jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(jump, &cfg.pide)?;
    let jp: Vec<_> = mr
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            Some((
                i,
                match p {
                    EbTwoNameRiskParameter::JumpIntensity => JumpRiskParameter::JumpIntensity,
                    EbTwoNameRiskParameter::MertonMean => JumpRiskParameter::MertonMean,
                    EbTwoNameRiskParameter::MertonStdDev => JumpRiskParameter::MertonStdDev,
                    EbTwoNameRiskParameter::KouUpProbability => JumpRiskParameter::KouUpProbability,
                    EbTwoNameRiskParameter::KouUpDecay => JumpRiskParameter::KouUpDecay,
                    EbTwoNameRiskParameter::KouDownDecay => JumpRiskParameter::KouDownDecay,
                    _ => return None,
                },
            ))
        })
        .collect();
    law.prepare_tangents(
        jump,
        &cfg.pide,
        &admitted,
        &jp.iter().map(|(_, p)| *p).collect::<Vec<_>>(),
    )?;
    law.scatter_lanes(&jp.iter().map(|(i, _)| *i).collect::<Vec<_>>(), mr.len());
    let context = PledgeContext {
        terms,
        maintenance,
        owner_count: legal.count,
        risk: &ordered,
        discontinuous: std::cell::Cell::new([false; 32]),
        rolling: RollingContext {
            config: cfg,
            risk: &rr,
            thresholds: &[],
            sessions: future_sessions,
            conversion: true,
            clauses: true,
            mass_error: Default::default(),
            eb: EbContext {
                contract,
                market: &admitted,
                model,
                policy: delivery,
                spreads,
                numerics: &n,
                risk: &mr,
                pledge: Some(&pledge),
                pledge_risk: &pr,
                collateral_shares: Default::default(),
                segregated_fraction: Default::default(),
                geometry: None,
                rolling_law: None,
                coordinates: spots.iter().copied().map(jc).collect(),
                spots,
                jumps: law.tangent_bins,
                jump_rate: JumpJet {
                    val: law.lambda,
                    d: std::array::from_fn(|i| {
                        f64::from(mr.get(i) == Some(&EbTwoNameRiskParameter::JumpIntensity))
                    }),
                },
                left: Default::default(),
                exercise_ties: std::cell::Cell::new([false; 32]),
                affine: Default::default(),
                work: Default::default(),
                steps: Default::default(),
                peak: std::cell::Cell::new(cells),
                tail: Default::default(),
                martingale: Default::default(),
                kinks: std::cell::Cell::new([false; 32]),
                cohorts: Default::default(),
            },
        },
    };
    let policy = context.eb().pending_policy();
    let run = || {
        delivery_engine_full(
            contract,
            &admitted,
            model.nondefault_jumps,
            &cfg.pide,
            &policy,
            clauses,
            &[],
            spreads,
            None,
            Some(&context),
        )
    };
    let result = run()?;
    let stock = if dead {
        jc(0.0)
    } else {
        context.eb().seed(market.spot, EbTwoNameRiskParameter::Spot)
    };
    let offset = terms.initial_level * 4 * context.eb().spots.len();
    let value = context
        .eb()
        .interpolate(&result.value[offset..], 0, stock)?;
    let cash = context.eb().interpolate(&result.cash[offset..], 0, stock)?;
    if !value.val.is_finite()
        || !cash.val.is_finite()
        || value.val < -1e-9
        || cash.val < -1e-9
        || cash.val > value.val + 1e-8
    {
        return Err(invalid(
            "rolling pledge positive total/cash decomposition failed",
        ));
    }
    let mut unavailable = [false; 32];
    let ties = context.eb().exercise_ties.get();
    if context.eb().kinks.get().iter().chain(&ties).any(|b| *b) {
        context.eb().left.set(true);
        context.eb().affine.borrow_mut().clear();
        let other = run()?;
        let v = context.eb().interpolate(&other.value[offset..], 0, stock)?;
        let c = context.eb().interpolate(&other.cash[offset..], 0, stock)?;
        for j in 0..ordered.len() {
            unavailable[j] = (value.d[j] - v.d[j]).abs()
                > 1e-10 * (1.0 + value.val.abs() + value.d[j].abs().max(v.d[j].abs()))
                || (cash.d[j] - c.d[j]).abs()
                    > 1e-10 * (1.0 + cash.val.abs() + cash.d[j].abs().max(c.d[j].abs()))
                || context.eb().kinks.get()[j]
                    && (value.val - v.val).abs() > 1e-10 * (1.0 + value.val.abs());
        }
    }
    for (j, flag) in context.discontinuous.get().into_iter().enumerate() {
        unavailable[j] |= flag;
    }
    let sensitivities = risk
        .parameters
        .iter()
        .map(|&parameter| {
            let j = ordered.iter().position(|p| *p == parameter).unwrap();
            let boundary = match parameter {
                R::Pledge(EbPledgeRiskParameter::LiquidationHaircut) => {
                    terms.liquidation_haircut == 0.0
                }
                R::Pledge(EbPledgeRiskParameter::PendingSegregatedFraction) => {
                    [0.0, 1.0].contains(&terms.pending_segregated_fraction)
                }
                R::Pledge(EbPledgeRiskParameter::PendingUnsecuredRecovery) => {
                    [0.0, 1.0].contains(&terms.pending_unsecured_recovery)
                }
                R::Pledge(EbPledgeRiskParameter::PendingFixedCashRecovery) => {
                    [0.0, 1.0].contains(&terms.pending_fixed_cash_recovery)
                }
                R::MaintenanceThreshold | R::RestoreCoverage => {
                    terms.maintenance_rule.threshold == terms.restore_coverage
                }
                R::Market(p) => eb_parameter_boundary(p, &admitted, model, delivery),
                _ => false,
            };
            EbRollingPledgeSensitivity {
                parameter,
                price: (!unavailable[j]).then_some(value.d[j]),
                cash_component: (!unavailable[j]).then_some(cash.d[j]),
                status: if unavailable[j] {
                    if ties[j] {
                        DeliveryDerivativeStatus::ExerciseTie
                    } else {
                        DeliveryDerivativeStatus::InterpolationKnot
                    }
                } else if boundary {
                    DeliveryDerivativeStatus::ParameterBoundary
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                },
            }
        })
        .collect();
    Ok(EbRollingPledgeDeliveryReport {
        dirty_value: value.val,
        cash_component: cash.val,
        sensitivities,
        owner_history_states,
        collateral_states: terms.share_levels.len(),
        reachable_legal_states: result.states * terms.share_levels.len() * 4,
        strike_layers: strikes,
        pending_cohorts: context.eb().cohorts.get(),
        notice_cohorts: result.rollbacks.saturating_sub(1),
        peak_working_cells: context.eb().peak.get(),
        transport_work: context.eb().work.get(),
        max_transition_mass_error: context.rolling.mass_error.get(),
        max_martingale_residual: context.eb().martingale.get(),
        local_series_tail_bound: context.eb().tail.get(),
    })
}

fn frozen_rate_bound(
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    s: DeliverySpreads,
    cfg: &CbRollingDeliveryPideConfig,
    spots: &[f64],
) -> Result<f64, CbPricingError> {
    let hazard = model
        .intensities
        .issuer_only
        .iter()
        .chain(&model.intensities.underlying_only)
        .chain(&model.intensities.common)
        .sum::<f64>();
    let d = &m.discount_curve;
    let mut rate = d.discounts[0].ln().abs() / d.times[0];
    for i in 1..d.times.len() {
        rate +=
            (d.discounts[i].ln() - d.discounts[i - 1].ln()).abs() / (d.times[i] - d.times[i - 1]);
    }
    let carry = m.borrow_curve.as_ref().map_or(0.0, |c| {
        c.values.iter().map(|q| q.abs()).fold(0.0, f64::max)
    }) + s.pending_borrow_shift.abs();
    let jump = match model.nondefault_jumps {
        Some(CcbJumpModel::Merton {
            lambda,
            mu_j,
            sigma_j,
        }) => lambda * (2.0 + (mu_j + 0.5 * sigma_j * sigma_j).exp()),
        Some(CcbJumpModel::Kou { lambda, eta_up, .. }) => lambda * (2.0 + eta_up / (eta_up - 1.0)),
        None => 0.0,
    };
    let mut nu = 1.0_f64;
    for i in 1..spots.len() {
        let down = spots[i] - spots[i - 1];
        let up = if i + 1 < spots.len() {
            spots[i + 1] - spots[i]
        } else {
            down
        };
        nu = nu.max(
            cfg.volatility_cap.powi(2) * spots[i].powi(2) / (down * up)
                + (rate + carry + hazard + jump) * spots[i] / down.min(up)
                + hazard
                + jump,
        );
    }
    let nu = 1.25 * (nu + rate + s.liquidity_oas.abs() + 1.0);
    if !nu.is_finite() {
        return Err(invalid("unrepresentable frozen collateral generator"));
    }
    Ok(nu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_collateral_layout_preserves_name_and_cohort_order() {
        let layout = Layout {
            histories: 2,
            levels: 3,
            contexts: 2,
            nodes: 5,
        };
        let mut next = 0;
        for r in 0..2 {
            for h in 0..2 {
                for g in 0..3 {
                    for c in 0..2 {
                        for state in [
                            EbNameState::BothAlive,
                            EbNameState::IssuerDefaulted,
                            EbNameState::UnderlyingDefaulted,
                            EbNameState::BothDefaulted,
                        ] {
                            for j in 0..5 {
                                assert_eq!(layout.index(r, h, g, c, state.index(), j), next);
                                next += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(layout.cells(2), Some(next));
        assert_eq!(layout.cells(usize::MAX), None);
    }
}
