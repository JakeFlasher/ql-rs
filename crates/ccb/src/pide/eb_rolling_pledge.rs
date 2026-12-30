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

#[allow(clippy::too_many_arguments)]
pub(crate) fn layout_index(
    histories: usize,
    levels: usize,
    contexts: usize,
    nodes: usize,
    r: usize,
    h: usize,
    g: usize,
    c: usize,
    z: usize,
    j: usize,
) -> usize {
    Layout {
        histories,
        levels,
        contexts,
        nodes,
    }
    .index(r, h, g, c, z, j)
}

pub(crate) fn layout_cells(
    histories: usize,
    levels: usize,
    contexts: usize,
    nodes: usize,
    strikes: usize,
) -> Option<usize> {
    Layout {
        histories,
        levels,
        contexts,
        nodes,
    }
    .cells(strikes)
}
struct PledgeContext<'a> {
    rolling: RollingContext<'a>,
    terms: &'a EbRollingCollateralTerms<'a>,
    maintenance: HistoryDfa,
    owner_count: usize,
    risk: &'a [EbRollingPledgeRiskParameter],
    // Directional routing can be discontinuous at a node that is never visited.
    discontinuous: std::cell::Cell<[[bool; 2]; 32]>,
    replay: std::cell::Cell<Option<(usize, bool)>>,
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
        let contract = self.eb().bond()?;
        let mut factor = 1.0;
        for (_, actions) in
            delivery_passive_maps(contract, self.eb().market, contract.valuation_date, date)?
        {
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
    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        e: &DeliveryEngine<'_>,
        mask: usize,
        history: usize,
        level: usize,
        state: usize,
        date: Date,
        spot: [JumpJet; 2],
        strike: f64,
        principal: f64,
        factor: f64,
        notice: Option<&NoticeClaim>,
        side: Option<(usize, bool)>,
    ) -> Result<(usize, usize, bool), CbPricingError> {
        let mut observed = self
            .rolling
            .destination(e, mask, history, date, spot, strike, notice, side)?;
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
                Some(b) => {
                    self.eb()
                        .qualifies(spot, b, self.terms.maintenance_rule.direction, side)
                }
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
                        .is_some_and(|b| self.eb().compare_piece(spot, b, side).is_ge())
                });
                let Some(g) = found else {
                    return Ok((observed, level, true));
                };
                dest = g;
                new = 0;
            }
            observed = observed - old * self.owner_count + new * self.owner_count;
        }
        Ok((observed, dest, false))
    }
    fn liquidation(
        &self,
        spot: JumpJet,
        shares: f64,
        principal: f64,
        side: Option<(usize, bool)>,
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
        let capped = if self.eb().compare(collateral, jc(principal), side).is_lt() {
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

        let side = self
            .replay
            .get()
            .or_else(|| lane.map(|j| (j, self.eb().left.get())));
        if half == 0.0 {
            let (dest, g2, liquidate) = self.route(
                e,
                mask,
                history,
                g,
                state,
                date,
                [jc(spot); 2],
                strike,
                principal,
                factor,
                notice,
                side,
            )?;
            if liquidate {
                let v = self.liquidation(jc(spot), shares, principal, side) + due;
                return Ok((v, v));
            }
            let i = (g2 * 4 + state) * n + j;
            return Ok((old.0[dest][i], old.1[dest][i]));
        }
        let a = jc(spot - half);
        let b = jc(spot + half);
        let mut partition = vec![a, b];
        partition.extend(cuts.iter().copied().filter(|x| {
            self.eb().compare(*x, a, side).is_gt() && self.eb().compare(*x, b, side).is_lt()
        }));
        partition.sort_by(|a, b| self.eb().compare(*a, *b, side));
        // Do not deduplicate coincident cuts: a zero-primal-width
        // interval can carry the entire splitting directional jet.
        let mut first = None;
        let mut uniform = true;
        let mut value = jc(0.0);
        let mut cash = jc(0.0);
        let mut mass = jc(0.0);
        let mut moment = jc(0.0);
        for (k, w) in partition.windows(2).enumerate() {
            let (dest, g2, liquidate) = self.route(
                e,
                mask,
                history,
                g,
                state,
                date,
                [w[0], w[1]],
                strike,
                principal,
                factor,
                notice,
                side,
            )?;
            uniform &= !liquidate && *first.get_or_insert((dest, g2)) == (dest, g2);
            if uniform && k + 2 == partition.len() {
                // Inactive restoration or liquidation cuts must not smooth
                // the destination payoff across a conversion kink.
                let i = (g2 * 4 + state) * n + j;
                return Ok((old.0[dest][i], old.1[dest][i]));
            }
            let mid = w[0] + (w[1] - w[0]) * 0.5;
            let weight = (w[1] - w[0]) / (2.0 * half);
            mass += weight;
            moment += mid * weight;
            if weight.val < 0.0 {
                return Err(invalid("negative joint partition weight"));
            }
            if liquidate {
                let v = self.liquidation(mid, shares, principal, side) + due;
                value += v * weight;
                cash += v * weight;
            } else {
                let offset = g2 * 4 * n;
                value += self.eb().cell_integral(
                    &old.0[dest][offset..offset + 4 * n],
                    state,
                    w[0],
                    w[1],
                    2.0 * half,
                );
                cash += self.eb().cell_integral(
                    &old.1[dest][offset..offset + 4 * n],
                    state,
                    w[0],
                    w[1],
                    2.0 * half,
                );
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
        let due = crate::resolve::common_due_cash(e.contract, e.contract.events_on(date));
        let session =
            date != e.contract.valuation_date && e.contract.calendar.is_business_day(date)?;
        let traded = matches!(
            self.rolling.status(date),
            crate::state::ObservationStatus::Traded | crate::state::ObservationStatus::LimitHit
        );
        // Every scheduled session advances history, even without a trade.
        // Only traded observations may require subgrid smoothing.
        let reset_event = e
            .contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::Reset { .. }));
        let maintenance_event = self.terms.observation_dates.contains(&date);
        if !session && !reset_event && !maintenance_event {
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
            let strike = e.terms(mask, date, TermsStage::CloseObservation, notice)?.0;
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
                                && traded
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
                            let replay = self.replay.get();
                            let (mut v, mut b) = evaluate(replay.map(|(lane, _)| lane))?;
                            if replay.is_none() {
                                for lane in 0..self.risk.len() {
                                    let (dv, db) = evaluate(Some(lane))?;
                                    if (dv.val - v.val).abs() > 1e-10
                                        || (db.val - b.val).abs() > 1e-10
                                    {
                                        let mut flags = self.discontinuous.get();
                                        flags[lane][usize::from(self.eb().left.get())] = true;
                                        self.discontinuous.set(flags);
                                    }
                                    v.d[lane] = dv.d[lane];
                                    b.d[lane] = db.d[lane];
                                }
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
    fn valuation_quote(&self) -> Option<rolling_delivery::ValuationQuote<'_>> {
        Some(rolling_delivery::ValuationQuote::new(
            self.eb(),
            self.rolling.input_spot,
            self.terms.initial_level,
        ))
    }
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
        let date = crate::afv::conversion_eligibility_date(e.contract, l);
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
    let (mut admitted, _) = validate_eb_inputs(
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
        // A short-lived hazard spike only dominates its own interval.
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
    let law = model.jump_law(&cfg.pide, &admitted, &mr, None)?;
    let context = PledgeContext {
        terms,
        maintenance,
        owner_count: legal.count,
        risk: &ordered,
        discontinuous: Default::default(),
        replay: Default::default(),
        rolling: RollingContext {
            input_spot: market.spot,
            config: cfg,
            risk: &rr,
            thresholds: &[],
            sessions: future_sessions,
            conversion: true,
            clauses: true,
            mass_error: Default::default(),
            eb: EbContext {
                contract: Some(contract),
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
    let stock = context.eb().seed(market.spot, EbTwoNameRiskParameter::Spot);
    let offset = terms.initial_level * 4 * context.eb().spots.len();
    let (value, cash) = if contract.closed_lifecycle() {
        (jc(0.0), jc(0.0))
    } else {
        (
            context
                .eb()
                .interpolate(&result.value[offset..], 0, stock)?,
            context.eb().interpolate(&result.cash[offset..], 0, stock)?,
        )
    };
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
        for (j, flag) in unavailable[..ordered.len()].iter_mut().enumerate() {
            *flag = context.eb().slope_changed(&value, &v, j, market.spot)
                || context.eb().slope_changed(&cash, &c, j, market.spot)
                || context.eb().kinks.get()[j]
                    && (value.val - v.val).abs() > 1e-10 * (1.0 + value.val.abs());
        }
    }
    // A changed legal route is a pricing discontinuity only if it can
    // reach today's position. Replay only the flagged lanes and sides.
    context.eb().left.set(false);
    for (j, flags) in context.discontinuous.get().into_iter().enumerate() {
        for (side, flag) in flags.into_iter().enumerate() {
            if flag && !unavailable[j] {
                context.replay.set(Some((j, side == 1)));
                let other = run()?;
                let v = context.eb().interpolate(&other.value[offset..], 0, stock)?;
                let b = context.eb().interpolate(&other.cash[offset..], 0, stock)?;
                unavailable[j] =
                    (v.val - value.val).abs() > 1e-10 || (b.val - cash.val).abs() > 1e-10;
            }
        }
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
                } else if !contract.closed_lifecycle() && boundary {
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
