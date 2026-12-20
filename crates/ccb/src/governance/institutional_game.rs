use super::*;

/// Eligible completed-session turnover, normalized to the meeting's share basis.
#[derive(Clone, Debug, PartialEq)]
pub struct TradingAverageObservation {
    pub date: Date,
    pub close: f64,
    pub turnover_minor_units: u128,
    pub volume_shares: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterRestart {
    PreserveContemporaneousComparisons,
    AtEffectiveClose,
    NextEligibleClose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CbResetHistoryPolicy {
    pub call: CounterRestart,
    pub reset: CounterRestart,
    pub put: CounterRestart,
}

/// Apply after observing the effective close; the close is retained only for
/// AtEffectiveClose. Anti-dilution and discretionary revision use separate profiles.
pub fn restart_cb_clause_history(
    history: &mut Vec<bool>,
    policy: CounterRestart,
    effective_hit: bool,
) {
    match policy {
        CounterRestart::PreserveContemporaneousComparisons => {}
        CounterRestart::AtEffectiveClose => {
            history.clear();
            history.push(effective_hit);
        }
        CounterRestart::NextEligibleClose => history.clear(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnnualPutState {
    NotTriggered,
    DeclarationOpen { first: Date, last: Date },
    Used,
    Forfeited,
}

/// Article 4 share transfer restrictions, Article 8 conversion eligibility and
/// Article 9 reset eligibility are independent, resolved issue inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbIssuanceRegime {
    Public,
    OrdinaryListedTargeted,
    RestructuringException { reset_eligible_from: Date },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbResolvedNoticeDates {
    pub announcement: Date,
    pub last_trade: Date,
    pub last_conversion: Date,
    pub registration: Date,
    pub payment: Date,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CbPendingInstitutionalClaim {
    Call {
        dates: CbResolvedNoticeDates,
        cash_per_unit: f64,
    },
    Put {
        payment: Date,
        cash_per_unit: f64,
    },
    Conversion {
        delivery: Date,
        shares: u64,
        residual_minor_units: u128,
        residual_payment: Date,
    },
    EarnedCoupon {
        payment: Date,
        cash_per_unit: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalState {
    pub market_node: usize,
    pub strike_ticks: u64,
    pub principal_per_unit: f64,
    pub issue_cb_units: f64,
    pub existing_shares: f64,
    pub economic_book_equity: f64,
    pub audited_bps: Option<f64>,
    pub firm_assets: f64,
    /// Call/reset/ordinary-put, oldest first; one clause of each class is admitted.
    pub histories: [Vec<bool>; 3],
    pub averages: Vec<TradingAverageObservation>,
    pub call_decision_due: bool,
    pub reset_decision_due: bool,
    pub noncall_through: Option<Date>,
    pub nonreset_through: Option<Date>,
    pub pending_vote: Option<(Date, u64)>,
    pub interest_year: usize,
    pub annual_put: AnnualPutState,
    pub pending: Vec<CbPendingInstitutionalClaim>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalMarketNode {
    pub observation: TradingAverageObservation,
    pub audited_bps_update: Option<f64>,
    pub asset_gross_return: f64,
    pub stock_trading_open: bool,
    pub conversion_service_open: bool,
    /// Conditional on survival, with strictly later dates. Meetings are after close.
    pub successors: Vec<(usize, f64)>,
    pub interval_default_probability: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbTradingAverageNormalization {
    pub effective_date: Date,
    /// Exact price-basis multiplier; indivisible amount normalization is rejected.
    pub numerator: u128,
    pub denominator: u128,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalGameConfig {
    pub initial_state: CbInstitutionalState,
    pub market_nodes: Vec<CbInstitutionalMarketNode>,
    pub issuance_regime: CbIssuanceRegime,
    pub conversion_eligible_from: Date,
    pub delivered_shares_transferable_from: Date,
    pub history_policy: CbResetHistoryPolicy,
    pub adjustment_history_policy: CbResetHistoryPolicy,
    pub average_normalizations: Vec<CbTradingAverageNormalization>,
    /// No-trade sessions do not enter the turnover ring; missing traded data is rejected.
    pub shareholders: ShareholderVoteStructure,
    pub objective: IssuerGovernanceObjective,
    pub candidate_reset_ticks: Vec<u64>,
    pub board_to_meeting_dates: Vec<(Date, Date)>,
    pub lawful_decline_call_end_dates: Vec<(Date, Date)>,
    pub lawful_decline_reset_end_dates: Vec<(Date, Date)>,
    pub call_notice_dates: Vec<CbResolvedNoticeDates>,
    /// First trigger, declaration start, declaration end; payment uses the put notice lag.
    pub put_declaration_windows: Vec<(Date, Date, Date)>,
    pub par_floor: Option<f64>,
    pub max_joint_states: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CbInstitutionalBoardAction {
    Continue,
    AnnounceCall {
        schedule_index: usize,
    },
    DeclineCall {
        through: Date,
    },
    ProposeFixedReset {
        meeting: Date,
        strike_ticks: u64,
    },
    DeclineReset {
        next_observation: Date,
        through: Option<Date>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalGameReport {
    pub holder_price_per_unit: f64,
    pub shareholder_utility_per_share: f64,
    pub initial_board_action: CbInstitutionalBoardAction,
    pub initial_holder_action: HolderGovernanceAction,
    pub initial_legal_floor_ticks: Option<u64>,
    pub reset_approval_probability: f64,
    pub call_announcement_probability: f64,
    pub put_forfeiture_probability: f64,
    pub joint_state_count: usize,
}

/// Exact CNY-fen VWAP20/VWAP1 ceiling, with no closing-price substitution.
pub fn cb_institutional_floor_ticks(
    observations: &[TradingAverageObservation],
    cutoff: Date,
    audited_bps: Option<f64>,
    par_floor: Option<f64>,
    prospectus_floor: f64,
    decimals: u8,
) -> Result<u64, CbPricingError> {
    if observations.windows(2).any(|w| w[0].date >= w[1].date) {
        return Err(invalid(
            "turnover observations must be strictly chronological",
        ));
    }
    let eligible = observations
        .iter()
        .filter(|o| o.date < cutoff)
        .collect::<Vec<_>>();
    if eligible.len() < 20 {
        return Err(invalid(
            "twenty complete turnover observations are required",
        ));
    }
    let tail = &eligible[eligible.len() - 20..];
    let mut amount = 0u128;
    let mut volume = 0u128;
    for o in tail {
        if !o.close.is_finite()
            || o.close <= 0.0
            || o.volume_shares == 0
            || o.turnover_minor_units == 0
        {
            return Err(invalid("invalid traded amount/volume observation"));
        }
        amount = amount
            .checked_add(o.turnover_minor_units)
            .ok_or_else(|| invalid("turnover sum overflow"))?;
        volume = volume
            .checked_add(u128::from(o.volume_shares))
            .ok_or_else(|| invalid("volume sum overflow"))?;
    }
    let scale = 10u128
        .checked_pow(u32::from(decimals))
        .ok_or_else(|| invalid("tick precision overflow"))?;
    let ceil = |a: u128, v: u128| -> Result<u128, CbPricingError> {
        let n = a
            .checked_mul(scale)
            .ok_or_else(|| invalid("turnover product overflow"))?;
        let d = v
            .checked_mul(100)
            .ok_or_else(|| invalid("volume product overflow"))?;
        Ok(n / d + u128::from(n % d != 0))
    };
    let last = tail[19];
    let mut ticks = ceil(amount, volume)?.max(ceil(
        last.turnover_minor_units,
        u128::from(last.volume_shares),
    )?);
    for floor in [Some(prospectus_floor), audited_bps, par_floor]
        .into_iter()
        .flatten()
    {
        let (q, r, _) = crate::state::tick_quotient(floor, decimals)
            .ok_or_else(|| invalid("invalid legal floor"))?;
        ticks = ticks.max(
            q.checked_add(u128::from(r != 0))
                .ok_or_else(|| invalid("floor overflow"))?,
        );
    }
    u64::try_from(ticks).map_err(|_| invalid("floor tick overflow"))
}

#[derive(Clone)]
struct InstitutionalOutcome {
    holder: f64,
    equity: f64,
    probabilities: [f64; 3],
    board: CbInstitutionalBoardAction,
    action: HolderGovernanceAction,
}

struct InstitutionalGame<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    config: &'a CbInstitutionalGameConfig,
    visited: usize,
}

impl InstitutionalGame<'_> {
    fn maturity_date(&self) -> Date {
        self.contract
            .event_book
            .events
            .iter()
            .find(|e| {
                matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(self.contract, e)
            })
            .map_or(self.contract.spec.spec.maturity_date, |e| e.date)
    }
    fn maturity_cash(&self, principal: f64) -> f64 {
        let date = self.maturity_date();
        let basis = self.contract.outstanding_principal_after_events_at(
            (date - self.contract.valuation_date) as f64 / 365.0,
        );
        self.contract
            .events_on(date)
            .iter()
            .find(|e| {
                matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(self.contract, e)
            })
            .map_or(
                principal * self.contract.spec.spec.maturity_redemption_pct / 100.0,
                |e| {
                    if basis > 0.0 {
                        e.cash_amount * principal / basis
                    } else {
                        0.0
                    }
                },
            )
    }
    fn maturity_receivables(&self, units: f64) -> Vec<CbPendingInstitutionalClaim> {
        let date = self.maturity_date();
        self.contract
            .coupons
            .iter()
            .filter(|c| {
                c.accrual_end <= self.contract.spec.spec.maturity_date && c.payment_date > date
            })
            .filter_map(|c| {
                c.amount
                    .map(|amount| CbPendingInstitutionalClaim::EarnedCoupon {
                        payment: c.payment_date,
                        cash_per_unit: units * amount,
                    })
            })
            .collect()
    }
    fn is_proposal_event(&self, event: &crate::ResolvedEvent) -> bool {
        self.contract
            .spec
            .spec
            .resets
            .iter()
            .enumerate()
            .any(|(i, r)| {
                event.source_id
                    == if r.source_id.is_empty() {
                        format!("reset-{i}")
                    } else {
                        r.source_id.clone()
                    }
            })
    }
    fn check_executed_reset(
        &self,
        state: &CbInstitutionalState,
        date: Date,
    ) -> Result<(), CbPricingError> {
        if state.nonreset_through.is_some_and(|d| date <= d)
            || matches!(
                self.config.issuance_regime,
                CbIssuanceRegime::OrdinaryListedTargeted
            )
            || matches!(self.config.issuance_regime, CbIssuanceRegime::RestructuringException { reset_eligible_from } if date < reset_eligible_from)
        {
            return Err(invalid(
                "executed downward amendment contradicts reset eligibility/commitment",
            ));
        }
        Ok(())
    }
    fn default_outcome(&self, state: &CbInstitutionalState, date: Date) -> InstitutionalOutcome {
        let recovery = self
            .market
            .credit_recovery
            .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate);
        let pending = state
            .pending
            .iter()
            .map(|p| match p {
                // A notice caps the live debt; only a replacement claim is additional cash.
                CbPendingInstitutionalClaim::Call { cash_per_unit, .. } => {
                    if state.principal_per_unit == 0.0 {
                        *cash_per_unit
                    } else {
                        0.0
                    }
                }
                CbPendingInstitutionalClaim::Put { cash_per_unit, .. }
                | CbPendingInstitutionalClaim::EarnedCoupon { cash_per_unit, .. } => *cash_per_unit,
                CbPendingInstitutionalClaim::Conversion {
                    residual_minor_units,
                    ..
                } => *residual_minor_units as f64 / 100.0,
            })
            .sum::<f64>();
        let live = if state.principal_per_unit > 0.0 {
            crate::resolve::default_recovery_with_coupon(
                self.contract,
                date,
                state.principal_per_unit * recovery,
            )
        } else {
            0.0
        };
        let mut outcome = self.exit(state, live + recovery * pending, 0.0, 0.0);
        if self.contract.spec.spec.default_terms.equity_loss == 1.0 {
            outcome.equity = 0.0;
        }
        outcome
    }
    /// Check each reachable live edge, after its decisions and before rollback.
    fn check_edge(&self, state: &CbInstitutionalState, next: Date) -> Result<(), CbPricingError> {
        let date = self.config.market_nodes[state.market_node].observation.date;
        let skipped = |d: Date| date < d && d < next;
        let live = state.principal_per_unit > 0.0;
        for event in &self.contract.event_book.events {
            if skipped(event.date)
                && match &event.kind {
                    EventKind::Default => live || !state.pending.is_empty(),
                    EventKind::Coupon | EventKind::Redemption | EventKind::MandatoryConversion => {
                        live
                    }
                    EventKind::CorporateAction(_) | EventKind::Dividend => {
                        live || state
                            .pending
                            .iter()
                            .any(|p| matches!(p, CbPendingInstitutionalClaim::Conversion { .. }))
                    }
                    EventKind::Reset { .. } => live && !self.is_proposal_event(event),
                    _ => false,
                }
            {
                return Err(invalid("institutional live edge skips a material event"));
            }
        }
        if live && skipped(self.maturity_date())
            || state.pending_vote.is_some_and(|(d, _)| skipped(d))
            || matches!(state.annual_put, AnnualPutState::DeclarationOpen { first, last } if live && (skipped(first) || skipped(last)))
        {
            return Err(invalid(
                "institutional edge skips maturity/meeting/declaration",
            ));
        }
        for claim in &state.pending {
            let dates = match claim {
                CbPendingInstitutionalClaim::Call { dates, .. } => vec![
                    dates.last_trade,
                    dates.last_conversion,
                    dates.registration,
                    dates.payment,
                ],
                CbPendingInstitutionalClaim::Put { payment, .. }
                | CbPendingInstitutionalClaim::EarnedCoupon { payment, .. } => vec![*payment],
                CbPendingInstitutionalClaim::Conversion {
                    delivery,
                    residual_payment,
                    shares,
                    residual_minor_units,
                } => {
                    let mut ds = Vec::new();
                    if *shares > 0 {
                        ds.push(*delivery);
                    }
                    if *residual_minor_units > 0 {
                        ds.push(*residual_payment);
                    }
                    ds
                }
            };
            if dates.into_iter().any(skipped) {
                return Err(invalid(
                    "institutional edge skips pending settlement/deadline",
                ));
            }
        }
        if live
            && state.annual_put == AnnualPutState::NotTriggered
            && self.active(state, 2)
            && self
                .contract
                .spec
                .spec
                .holder_puts
                .first()
                .is_some_and(|p| {
                    self.config
                        .put_declaration_windows
                        .iter()
                        .any(|(signal, _, _)| {
                            skipped(*signal) && *signal >= p.start_date && *signal <= p.end_date
                        })
                })
        {
            return Err(invalid(
                "institutional edge skips a reachable declaration signal",
            ));
        }
        if live
            && state.pending_vote.is_none()
            && !self.contract.spec.spec.resets.is_empty()
            && self.active(state, 1)
            && self.config.board_to_meeting_dates.iter().any(|(board, _)| {
                skipped(*board)
                    && state.nonreset_through.is_none_or(|end| *board > end)
                    && match self.config.issuance_regime {
                        CbIssuanceRegime::Public => true,
                        CbIssuanceRegime::OrdinaryListedTargeted => false,
                        CbIssuanceRegime::RestructuringException {
                            reset_eligible_from,
                        } => *board >= reset_eligible_from,
                    }
            })
        {
            return Err(invalid(
                "institutional edge skips a reachable board decision",
            ));
        }
        if live {
            let s = &self.contract.spec.spec;
            let mut d = date.add_days(1);
            while d < next {
                let call = s.issuer_calls.first().is_some_and(|c| {
                    d >= c.start_date
                        && d <= c.end_date
                        && c.hard_protection_until.is_none_or(|end| d > end)
                        && !c
                            .call_waivers
                            .iter()
                            .any(|w| d >= w.start_date && d <= w.end_date)
                        && state.noncall_through.is_none_or(|end| d > end)
                        && !state
                            .pending
                            .iter()
                            .any(|p| matches!(p, CbPendingInstitutionalClaim::Call { .. }))
                });
                let reset = s.resets.first().is_some_and(|r| r.trigger.is_some())
                    && state.pending_vote.is_none()
                    && state.nonreset_through.is_none_or(|end| d > end)
                    && match self.config.issuance_regime {
                        CbIssuanceRegime::Public => true,
                        CbIssuanceRegime::OrdinaryListedTargeted => false,
                        CbIssuanceRegime::RestructuringException {
                            reset_eligible_from,
                        } => d >= reset_eligible_from,
                    };
                let put =
                    s.holder_puts.first().is_some_and(|p| {
                        p.trigger.is_some() && d >= p.start_date && d <= p.end_date
                    }) && state.annual_put == AnnualPutState::NotTriggered;
                if (call || reset || put) && self.contract.calendar.is_business_day(d)? {
                    return Err(invalid("institutional edge skips an active rolling close"));
                }
                d = d.add_days(1);
            }
        }
        Ok(())
    }
    fn strike(&self, state: &CbInstitutionalState) -> f64 {
        state.strike_ticks as f64
            / 10f64.powi(i32::from(
                self.contract.spec.spec.conversion_settlement.price_decimals,
            ))
    }
    fn rules(&self) -> [Option<TriggerRule>; 3] {
        let s = &self.contract.spec.spec;
        [
            s.issuer_calls.first().and_then(|x| x.trigger),
            s.resets.first().and_then(|x| x.trigger),
            s.holder_puts.first().and_then(|x| x.trigger),
        ]
    }
    fn active(&self, state: &CbInstitutionalState, kind: usize) -> bool {
        self.rules()[kind]
            .is_none_or(|r| state.histories[kind].iter().filter(|x| **x).count() >= r.required_days)
    }
    fn floor(&self, state: &CbInstitutionalState, date: Date) -> Result<u64, CbPricingError> {
        let floor = self.contract.spec.spec.resets.first().map_or(0.0, |r| {
            r.lower_bound
                .max(
                    r.floor_ratio.unwrap_or(0.0) * self.contract.spec.spec.conversion.initial_price,
                )
                .max(r.statutory_floor.and_then(|f| f.par_floor).unwrap_or(0.0))
        });
        cb_institutional_floor_ticks(
            &state.averages,
            date,
            state.audited_bps,
            self.config.par_floor,
            floor,
            self.contract.spec.spec.conversion_settlement.price_decimals,
        )
    }
    fn exit(
        &self,
        state: &CbInstitutionalState,
        cash: f64,
        shares: f64,
        spot: f64,
    ) -> InstitutionalOutcome {
        InstitutionalOutcome {
            holder: cash + shares * spot,
            equity: (state.firm_assets - cash * state.issue_cb_units).max(0.0)
                / (state.existing_shares + shares * state.issue_cb_units),
            probabilities: [0.0; 3],
            board: CbInstitutionalBoardAction::Continue,
            action: HolderGovernanceAction::Continue,
        }
    }
    fn restart(&self, state: &mut CbInstitutionalState, policy: CbResetHistoryPolicy, spot: f64) {
        let strike = self.strike(state);
        for (kind, policy) in [policy.call, policy.reset, policy.put]
            .into_iter()
            .enumerate()
        {
            let hit = self.rules()[kind].is_some_and(|r| r.qualifies(spot, strike));
            let policy = if policy == CounterRestart::AtEffectiveClose
                && !self.config.market_nodes[state.market_node].stock_trading_open
            {
                CounterRestart::NextEligibleClose
            } else {
                policy
            };
            restart_cb_clause_history(&mut state.histories[kind], policy, hit);
        }
    }
    fn continuation(
        &mut self,
        state: &CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        let node = &self.config.market_nodes[state.market_node];
        let date = node.observation.date;
        if node.successors.is_empty() {
            if !state.pending.is_empty() {
                return Err(invalid(
                    "scenario ends before pending institutional settlement",
                ));
            }
            if date < self.maturity_date() && state.principal_per_unit > 0.0 {
                return Err(invalid("live claim at scenario leaf before maturity"));
            }
            return Ok(self.exit(
                state,
                self.maturity_cash(state.principal_per_unit),
                0.0,
                node.observation.close,
            ));
        }
        let mut result = self.exit(state, 0.0, 0.0, node.observation.close);
        result.equity = 0.0;
        for &(next, p) in &node.successors {
            if p == 0.0 {
                continue;
            }
            let next_date = self.config.market_nodes[next].observation.date;
            self.check_edge(state, next_date)?;
            let df = self
                .market
                .discount_factor((next_date - self.contract.valuation_date) as f64 / 365.0)
                / self
                    .market
                    .discount_factor((date - self.contract.valuation_date) as f64 / 365.0);
            let mut child = state.clone();
            child.market_node = next;
            let live = if node.interval_default_probability < 1.0 {
                self.visit(child, depth + 1)?
            } else {
                self.exit(state, 0.0, 0.0, 0.0)
            };
            let default = self.default_outcome(state, next_date);
            let survival = 1.0 - node.interval_default_probability;
            result.holder += p * df * (survival * live.holder + (1.0 - survival) * default.holder);
            result.equity += p * df * (survival * live.equity + (1.0 - survival) * default.equity);
            for k in 0..3 {
                result.probabilities[k] += p * survival * live.probabilities[k];
            }
        }
        Ok(result)
    }
    fn holder(
        &mut self,
        mut state: CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        let node = &self.config.market_nodes[state.market_node];
        let date = node.observation.date;
        let call = state.pending.iter().find_map(|p| match p {
            CbPendingInstitutionalClaim::Call {
                dates,
                cash_per_unit,
            } => Some((dates.clone(), *cash_per_unit)),
            _ => None,
        });
        let terminated = state.principal_per_unit == 0.0 && call.is_none();
        if terminated {
            return self.continuation(&state, depth);
        }
        let mut continued = state.clone();
        if matches!(continued.annual_put, AnnualPutState::DeclarationOpen { last, .. } if date >= last)
        {
            continued.annual_put = AnnualPutState::Forfeited;
        }
        let mut best = if let Some((dates, cash)) = &call
            && date >= dates.last_conversion
        {
            let mut settled = state.clone();
            settled.principal_per_unit = 0.0;
            settled
                .pending
                .retain(|p| !matches!(p, CbPendingInstitutionalClaim::Call { .. }));
            settled.pending.push(CbPendingInstitutionalClaim::Put {
                payment: dates.payment,
                cash_per_unit: *cash,
            });
            // Keep the irrevocable notice's registration clock, but no second
            // cash/principal entitlement, until its payment date.
            settled.pending.push(CbPendingInstitutionalClaim::Call {
                dates: dates.clone(),
                cash_per_unit: 0.0,
            });
            self.settle_or_continue(settled, depth)?
        } else if date >= self.maturity_date() && call.is_none() {
            let mut matured = state.clone();
            matured.pending.push(CbPendingInstitutionalClaim::Put {
                payment: date,
                cash_per_unit: self.maturity_cash(state.principal_per_unit),
            });
            matured.pending.extend(self.maturity_receivables(1.0));
            matured.principal_per_unit = 0.0;
            self.settle_or_continue(matured, depth)?
        } else {
            self.continuation(&continued, depth)?
        };
        if continued.annual_put == AnnualPutState::Forfeited
            && state.annual_put != AnnualPutState::Forfeited
        {
            best.probabilities[2] = 1.0;
        }
        let mandatory = self
            .contract
            .events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        let can_convert = node.conversion_service_open
            && date >= self.config.conversion_eligible_from
            && self.contract.conversion_is_available(date)
            && call.as_ref().is_none_or(|(d, _)| date <= d.last_conversion);
        if can_convert || mandatory {
            let (shares, residual) = crate::state::whole_share_entitlement(
                1.0,
                state.principal_per_unit,
                self.strike(&state),
            )
            .ok_or_else(|| invalid("institutional conversion monetary overflow"))?;
            let (fen, rem, _) = crate::state::tick_quotient(residual, 2)
                .ok_or_else(|| invalid("residual cash precision"))?;
            if rem != 0 {
                return Err(CbPricingError::UnsupportedClause(
                    "fractional fen residual".into(),
                ));
            }
            let mut converted = state.clone();
            converted.principal_per_unit = 0.0;
            converted.pending_vote = None;
            converted
                .pending
                .retain(|p| !matches!(p, CbPendingInstitutionalClaim::Call { .. }));
            let delivery = self
                .contract
                .calendar
                .advance_business_days(date, self.contract.effective_conversion_settlement_lag()?)?
                .max(self.config.delivered_shares_transferable_from);
            converted
                .pending
                .push(CbPendingInstitutionalClaim::Conversion {
                    delivery,
                    shares,
                    residual_minor_units: if self
                        .contract
                        .spec
                        .spec
                        .conversion
                        .fractional_cash_in_lieu
                    {
                        fen
                    } else {
                        0
                    },
                    residual_payment: delivery,
                });
            let mut value = self.settle_or_continue(converted, depth)?;
            value.action = HolderGovernanceAction::Convert;
            if mandatory || value.holder > best.holder {
                best = value;
            }
        }
        if !mandatory
            && (call.is_none() || put_precedes_call(self.contract))
            && matches!(state.annual_put, AnnualPutState::DeclarationOpen { first, last } if date >= first && date <= last)
            && let Some(put) = self.contract.spec.spec.holder_puts.first()
        {
            let cash = put.price * state.principal_per_unit / self.contract.spec.spec.face_per_unit;
            state.principal_per_unit = 0.0;
            state.annual_put = AnnualPutState::Used;
            state.pending_vote = None;
            state
                .pending
                .retain(|p| !matches!(p, CbPendingInstitutionalClaim::Call { .. }));
            state.pending.push(CbPendingInstitutionalClaim::Put {
                payment: self
                    .contract
                    .calendar
                    .advance_business_days(date, put.notice_days)?,
                cash_per_unit: cash,
            });
            let mut value = self.settle_or_continue(state, depth)?;
            value.action = HolderGovernanceAction::DeclarePut;
            if value.holder > best.holder {
                best = value;
            }
        }
        Ok(best)
    }
    fn settle_or_continue(
        &mut self,
        mut state: CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        let node = &self.config.market_nodes[state.market_node];
        let date = node.observation.date;
        let mut cash = 0.0;
        let mut shares = 0.0;
        let mut pending = Vec::new();
        for claim in state.pending.drain(..) {
            match claim {
                CbPendingInstitutionalClaim::Call {
                    dates,
                    cash_per_unit,
                } if state.principal_per_unit == 0.0 && dates.payment <= date => {
                    cash += cash_per_unit
                }
                CbPendingInstitutionalClaim::Put {
                    payment,
                    cash_per_unit,
                }
                | CbPendingInstitutionalClaim::EarnedCoupon {
                    payment,
                    cash_per_unit,
                } if payment <= date => cash += cash_per_unit,
                CbPendingInstitutionalClaim::Conversion {
                    delivery,
                    shares: q,
                    residual_minor_units,
                    residual_payment,
                } => {
                    let q_left = if delivery <= date {
                        shares += q as f64;
                        0
                    } else {
                        q
                    };
                    let r_left = if residual_payment <= date {
                        cash += residual_minor_units as f64 / 100.0;
                        0
                    } else {
                        residual_minor_units
                    };
                    if q_left > 0 || r_left > 0 {
                        pending.push(CbPendingInstitutionalClaim::Conversion {
                            delivery,
                            shares: q_left,
                            residual_minor_units: r_left,
                            residual_payment,
                        });
                    }
                }
                claim => pending.push(claim),
            }
        }
        state.pending = pending;
        let paid = cash + shares * node.observation.close;
        state.firm_assets = (state.firm_assets - cash * state.issue_cb_units).max(0.0);
        state.existing_shares += shares * state.issue_cb_units;
        let mut value = if state.pending.is_empty() && state.principal_per_unit == 0.0 {
            self.exit(&state, 0.0, 0.0, node.observation.close)
        } else {
            self.continuation(&state, depth)?
        };
        value.holder += paid;
        Ok(value)
    }
    fn board(
        &mut self,
        state: CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        let date = self.config.market_nodes[state.market_node].observation.date;
        let mut refused = state.clone();
        let mut default_action = CbInstitutionalBoardAction::Continue;
        if state.call_decision_due {
            let end = self
                .config
                .lawful_decline_call_end_dates
                .iter()
                .find(|(d, _)| *d == date)
                .ok_or_else(|| invalid("missing resolved non-call commitment"))?
                .1;
            refused.noncall_through = Some(end);
            refused.call_decision_due = false;
            refused.histories[0].clear();
            default_action = CbInstitutionalBoardAction::DeclineCall { through: end };
        }
        if state.reset_decision_due {
            refused.reset_decision_due = false;
            refused.histories[1].clear();
            refused.nonreset_through = self
                .config
                .lawful_decline_reset_end_dates
                .iter()
                .find(|(d, _)| *d == date)
                .map(|(_, e)| *e);
            if !state.call_decision_due {
                default_action = CbInstitutionalBoardAction::DeclineReset {
                    next_observation: self.contract.calendar.advance_business_days(date, 1)?,
                    through: refused.nonreset_through,
                };
            }
        }
        let mut choices = vec![(refused.clone(), default_action)];
        if state.call_decision_due {
            for (index, dates) in self
                .config
                .call_notice_dates
                .iter()
                .enumerate()
                .filter(|(_, d)| d.announcement == date)
            {
                let mut announced = refused.clone();
                let call = self
                    .contract
                    .spec
                    .spec
                    .issuer_calls
                    .first()
                    .ok_or_else(|| invalid("call schedule without clause"))?;
                announced.pending.push(CbPendingInstitutionalClaim::Call {
                    dates: dates.clone(),
                    cash_per_unit: call.price * state.principal_per_unit
                        / self.contract.spec.spec.face_per_unit,
                });
                announced.pending_vote = None;
                choices.push((
                    announced,
                    CbInstitutionalBoardAction::AnnounceCall {
                        schedule_index: index,
                    },
                ));
            }
        }
        if state.reset_decision_due
            && state.pending_vote.is_none()
            && let Some((_, meeting)) = self
                .config
                .board_to_meeting_dates
                .iter()
                .find(|(d, _)| *d == date)
        {
            for &strike in &self.config.candidate_reset_ticks {
                if strike >= state.strike_ticks {
                    continue;
                }
                let mut proposed = refused.clone();
                proposed.pending_vote = Some((*meeting, strike));
                // A proposal is not a refusal of the reset itself.
                proposed.nonreset_through = state.nonreset_through;
                choices.push((
                    proposed,
                    CbInstitutionalBoardAction::ProposeFixedReset {
                        meeting: *meeting,
                        strike_ticks: strike,
                    },
                ));
            }
        }
        let mut best: Option<InstitutionalOutcome> = None;
        for (candidate, action) in choices {
            let mut value = if candidate.pending_vote.is_some_and(|(d, _)| d == date) {
                self.vote(candidate, depth)?
            } else {
                self.holder(candidate, depth)?
            };
            if matches!(action, CbInstitutionalBoardAction::AnnounceCall { .. }) {
                value.probabilities[1] = 1.0;
            }
            value.board = action;
            let score = |v: &InstitutionalOutcome| match self.config.objective {
                IssuerGovernanceObjective::MinimizeFinancingCost => -v.holder,
                IssuerGovernanceObjective::MaximizeExistingShareholderValue => v.equity,
            };
            if best.as_ref().is_none_or(|b| score(&value) > score(b)) {
                best = Some(value);
            }
        }
        Ok(best.expect("refusal is always enumerated"))
    }
    fn vote(
        &mut self,
        mut state: CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        let (meeting, strike) = state
            .pending_vote
            .take()
            .ok_or_else(|| invalid("missing vote"))?;
        let mut rejected = state.clone();
        rejected.histories[1].clear();
        rejected.reset_decision_due = false;
        let no = self.board(rejected, depth)?;
        let cap = self
            .contract
            .spec
            .spec
            .resets
            .first()
            .and_then(|r| r.upper_bound);
        if matches!(self.config.issuance_regime, CbIssuanceRegime::RestructuringException { reset_eligible_from } if meeting < reset_eligible_from)
            || state.nonreset_through.is_some_and(|d| meeting <= d)
            || strike < self.floor(&state, meeting)?
            || strike >= state.strike_ticks
            || cap.is_some_and(|c| {
                strike as f64
                    / 10f64.powi(i32::from(
                        self.contract.spec.spec.conversion_settlement.price_decimals,
                    ))
                    > c
            })
        {
            return Ok(no);
        }
        state.strike_ticks = strike;
        state.reset_decision_due = false;
        let spot = self.config.market_nodes[state.market_node]
            .observation
            .close;
        self.restart(&mut state, self.config.history_policy, spot);
        let mut yes = self.board(state, depth)?;
        if self
            .config
            .shareholders
            .approves_reset(yes.equity - no.equity, yes.equity - no.equity)?
        {
            yes.probabilities[0] = 1.0;
            Ok(yes)
        } else {
            Ok(no)
        }
    }
    fn prepare_close(&self, state: &mut CbInstitutionalState) -> Result<f64, CbPricingError> {
        let node = &self.config.market_nodes[state.market_node];
        let date = node.observation.date;
        for normalization in self
            .config
            .average_normalizations
            .iter()
            .filter(|n| n.effective_date == date)
        {
            for o in &mut state.averages {
                let amount = o
                    .turnover_minor_units
                    .checked_mul(normalization.numerator)
                    .ok_or_else(|| invalid("turnover normalization overflow"))?;
                if amount % normalization.denominator != 0 {
                    return Err(invalid("inexact turnover normalization"));
                }
                o.turnover_minor_units = amount / normalization.denominator;
                o.close *= normalization.numerator as f64 / normalization.denominator as f64;
            }
        }
        let earned = state
            .pending
            .iter()
            .filter_map(|claim| match claim {
                CbPendingInstitutionalClaim::EarnedCoupon {
                    payment,
                    cash_per_unit,
                } if *payment <= date => Some(*cash_per_unit),
                _ => None,
            })
            .sum::<f64>();
        state.pending.retain(|claim| !matches!(claim, CbPendingInstitutionalClaim::EarnedCoupon {payment,..} if *payment <= date));
        let events = self.contract.events_on(date);
        let mut cash = earned;
        let mut adjusted = false;
        for e in events {
            match &e.kind {
                EventKind::Coupon => cash += e.cash_amount,
                EventKind::Redemption if is_partial_redemption(self.contract, e) => {
                    cash += e.cash_amount;
                    let old_principal = state.principal_per_unit;
                    state.principal_per_unit = (old_principal - e.cash_amount).max(0.0);
                    if old_principal > 0.0 {
                        for claim in &mut state.pending {
                            if let CbPendingInstitutionalClaim::Call { cash_per_unit, .. } = claim {
                                *cash_per_unit *= state.principal_per_unit / old_principal;
                            }
                        }
                    }
                }
                EventKind::CorporateAction(a)
                    if !matches!(a, CorporateAction::PartialRedemption { .. }) =>
                {
                    if matches!(a, CorporateAction::DownwardReset { .. }) {
                        self.check_executed_reset(state, date)?;
                    }
                    if let CorporateAction::BonusOrSplit { factor, .. } = a {
                        if !self
                            .config
                            .average_normalizations
                            .iter()
                            .any(|n| n.effective_date == date)
                        {
                            let (num, den) = crate::state::decimal_ratio(*factor)
                                .ok_or_else(|| invalid("split basis overflow"))?;
                            for o in &mut state.averages {
                                let amount = o
                                    .turnover_minor_units
                                    .checked_mul(den)
                                    .ok_or_else(|| invalid("split turnover overflow"))?;
                                if num == 0 || amount % num != 0 {
                                    return Err(invalid("inexact split turnover normalization"));
                                }
                                o.turnover_minor_units = amount / num;
                                o.close /= factor;
                            }
                        }
                        state.existing_shares *= factor;
                        state.audited_bps = state.audited_bps.map(|v| v / factor);
                    }
                    let mut k = self.strike(state);
                    let mut q = state.principal_per_unit / k;
                    crate::state::apply_corporate_action_terms(
                        &self.contract.spec,
                        &mut k,
                        &mut q,
                        a,
                    );
                    let (ticks, rem, _) = crate::state::tick_quotient(
                        k,
                        self.contract.spec.spec.conversion_settlement.price_decimals,
                    )
                    .ok_or_else(|| invalid("adjusted strike precision"))?;
                    if rem != 0 {
                        return Err(invalid("off-tick adjusted strike"));
                    }
                    state.strike_ticks =
                        u64::try_from(ticks).map_err(|_| invalid("strike overflow"))?;
                    adjusted = true;
                }
                EventKind::Reset {
                    price,
                    trigger: None,
                    ..
                } if !self.is_proposal_event(e) => {
                    self.check_executed_reset(state, date)?;
                    let (ticks, rem, _) = crate::state::tick_quotient(
                        *price,
                        self.contract.spec.spec.conversion_settlement.price_decimals,
                    )
                    .ok_or_else(|| invalid("executed reset precision"))?;
                    if rem != 0 || *price >= self.strike(state) {
                        return Err(invalid(
                            "executed reset is not an on-tick downward amendment",
                        ));
                    }
                    state.strike_ticks =
                        u64::try_from(ticks).map_err(|_| invalid("reset tick overflow"))?;
                    adjusted = true;
                }
                EventKind::Reset { .. } if !self.is_proposal_event(e) => {
                    return Err(CbPricingError::UnsupportedClause(
                        "unresolved executed reset provenance".into(),
                    ));
                }
                _ => {}
            }
        }
        // A publication is on the current share basis and may supersede downward.
        if let Some(bps) = node.audited_bps_update {
            state.audited_bps = Some(bps);
        }
        state.firm_assets = (state.firm_assets - cash * state.issue_cb_units).max(0.0);
        state.economic_book_equity -= cash * state.issue_cb_units;
        let year = institutional_interest_year(self.contract, date);
        if year != state.interest_year {
            state.interest_year = year;
            state.annual_put = AnnualPutState::NotTriggered;
        }
        if matches!(state.annual_put, AnnualPutState::DeclarationOpen { last, .. } if date > last) {
            state.annual_put = AnnualPutState::Forfeited;
        }
        if node.stock_trading_open {
            let strike = self.strike(state);
            for (kind, rule) in self.rules().into_iter().enumerate() {
                if let Some(rule) = rule {
                    let history = &mut state.histories[kind];
                    let eligible = match kind {
                        0 => self
                            .contract
                            .spec
                            .spec
                            .issuer_calls
                            .first()
                            .is_some_and(|c| {
                                date >= c.start_date
                                    && date <= c.end_date
                                    && c.hard_protection_until.is_none_or(|d| date > d)
                                    && !c
                                        .call_waivers
                                        .iter()
                                        .any(|w| date >= w.start_date && date <= w.end_date)
                            }),
                        2 => self
                            .contract
                            .spec
                            .spec
                            .holder_puts
                            .first()
                            .is_some_and(|p| date >= p.start_date && date <= p.end_date),
                        _ => true,
                    };
                    if !eligible
                        || kind == 0 && state.noncall_through.is_some_and(|end| date <= end)
                        || kind == 1 && state.nonreset_through.is_some_and(|end| date <= end)
                    {
                        history.clear();
                        continue;
                    }
                    history.push(rule.qualifies(node.observation.close, strike));
                    if history.len() > rule.window_days {
                        history.remove(0);
                    }
                }
            }
            if state.averages.last().is_none_or(|o| o.date < date) {
                state.averages.push(node.observation.clone());
                // Retain the pre-close twenty as well as today for after-close meetings.
                if state.averages.len() > 21 {
                    state.averages.remove(0);
                }
            }
        }
        if adjusted {
            self.restart(
                state,
                self.config.adjustment_history_policy,
                node.observation.close,
            );
        }
        let s = &self.contract.spec.spec;
        let call_open = s.issuer_calls.first().is_some_and(|c| {
            date >= c.start_date
                && date <= c.end_date
                && c.hard_protection_until.is_none_or(|d| date > d)
                && !c
                    .call_waivers
                    .iter()
                    .any(|w| date >= w.start_date && date <= w.end_date)
        });
        state.call_decision_due &= call_open
            && state.noncall_through.is_none_or(|d| date > d)
            && !state
                .pending
                .iter()
                .any(|p| matches!(p, CbPendingInstitutionalClaim::Call { .. }));
        state.call_decision_due |= call_open
            && self.active(state, 0)
            && state.noncall_through.is_none_or(|d| date > d)
            && !state
                .pending
                .iter()
                .any(|p| matches!(p, CbPendingInstitutionalClaim::Call { .. }));
        let reset_allowed = match self.config.issuance_regime {
            CbIssuanceRegime::Public => true,
            CbIssuanceRegime::OrdinaryListedTargeted => false,
            CbIssuanceRegime::RestructuringException {
                reset_eligible_from,
            } => date >= reset_eligible_from,
        };
        state.reset_decision_due &=
            reset_allowed && state.nonreset_through.is_none_or(|d| date > d);
        state.reset_decision_due |= reset_allowed
            && !s.resets.is_empty()
            && self.active(state, 1)
            && state.pending_vote.is_none()
            && state.nonreset_through.is_none_or(|d| date > d);
        if state.annual_put == AnnualPutState::NotTriggered
            && self.active(state, 2)
            && s.holder_puts
                .first()
                .is_some_and(|p| date >= p.start_date && date <= p.end_date)
            && let Some((_, first, last)) = self
                .config
                .put_declaration_windows
                .iter()
                .find(|(d, _, _)| *d == date)
        {
            state.annual_put = AnnualPutState::DeclarationOpen {
                first: *first,
                last: *last,
            };
        }
        Ok(cash)
    }
    fn visit(
        &mut self,
        mut state: CbInstitutionalState,
        depth: usize,
    ) -> Result<InstitutionalOutcome, CbPricingError> {
        self.visited += 1;
        if self.visited > self.config.max_joint_states || depth > 128 {
            return Err(CbPricingError::ResourceLimit(
                "institutional scenario/state budget".into(),
            ));
        }
        let node = &self.config.market_nodes[state.market_node];
        let date = node.observation.date;
        state.firm_assets *= node.asset_gross_return;
        // Default precedes every same-date payment, even after debt cancellation.
        if self
            .contract
            .events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default))
        {
            return Ok(self.default_outcome(&state, date));
        }
        if state.principal_per_unit == 0.0 {
            return self.settle_or_continue(state, depth);
        }
        let cash = self.prepare_close(&mut state)?;
        let mut value = if state.pending_vote.is_some_and(|(d, _)| d <= date) {
            self.vote(state, depth)?
        } else {
            self.board(state, depth)?
        };
        value.holder += cash;
        finite(&[value.holder, value.equity])?;
        Ok(value)
    }
}

fn institutional_interest_year(contract: &ResolvedConvertibleBond, date: Date) -> usize {
    let start = contract
        .spec
        .spec
        .accrual_start_date
        .or_else(|| contract.coupons.first().map(|c| c.accrual_start))
        .unwrap_or(contract.spec.spec.issue_date);
    let day = if start.month() == 2 && start.day() == 29 && !Date::is_leap_year(date.year()) {
        28
    } else {
        start.day()
    };
    ((date.year() - start.year()).max(0) as usize).saturating_sub(usize::from(
        (date.month(), date.day()) < (start.month(), day),
    ))
}

/// Bounded exact enumeration on the supplied, conditional-survival scenario law.
/// No market-clearing or long-horizon tractability claim is implied. Dates supplied
/// here are resolved legal inputs, not inferred universal regulatory defaults.
pub fn solve_cb_institutional_governance_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbInstitutionalGameConfig,
) -> Result<CbInstitutionalGameReport, CbPricingError> {
    validate_institutional_game(contract, market, config, false)?;
    let s = &contract.spec.spec;
    let initial = &config.initial_state;
    let mut game = InstitutionalGame {
        contract,
        market,
        config,
        visited: 0,
    };
    let mut initial = initial.clone();
    if initial.audited_bps.is_none() {
        initial.audited_bps = s
            .resets
            .first()
            .and_then(|r| r.statutory_floor.and_then(|f| f.audited_bps));
    }
    let floor = if !config.candidate_reset_ticks.is_empty() {
        let mut floor_state = initial.clone();
        game.prepare_close(&mut floor_state)?;
        Some(game.floor(&floor_state, contract.valuation_date)?)
    } else {
        None
    };
    let result = game.visit(initial, 0)?;
    Ok(CbInstitutionalGameReport {
        holder_price_per_unit: result.holder,
        shareholder_utility_per_share: result.equity,
        initial_board_action: result.board,
        initial_holder_action: result.action,
        initial_legal_floor_ticks: floor,
        reset_approval_probability: result.probabilities[0],
        call_announcement_probability: result.probabilities[1],
        put_forfeiture_probability: result.probabilities[2],
        joint_state_count: game.visited,
    })
}

fn validate_institutional_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbInstitutionalGameConfig,
    allow_terminated_issue: bool,
) -> Result<(), CbPricingError> {
    market.validate_for_pricing()?;
    if market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
        || market.venue != contract.calendar.version.venue
    {
        return Err(invalid(
            "institutional market/contract/calendar identity mismatch",
        ));
    }
    if !contract
        .spec
        .spec
        .default_terms
        .policy
        .deterministic_supported()
        || contract.spec.spec.default_terms.equity_loss != 1.0
    {
        return Err(CbPricingError::UnsupportedClause(
            "institutional default requires cash recovery and total equity loss".into(),
        ));
    }
    if contract.spec.spec.conversion.fractional_cash_in_lieu
        != contract
            .spec
            .spec
            .conversion_settlement
            .fractional_cash_in_lieu
    {
        return Err(CbPricingError::UnsupportedClause(
            "conflicting institutional cash-in-lieu conventions".into(),
        ));
    }
    let s = &contract.spec.spec;
    let pending_delivery = contract.effective_conversion_settlement_lag()? > 0
        || config.delivered_shares_transferable_from > contract.valuation_date
        || config
            .initial_state
            .pending
            .iter()
            .any(|p| matches!(p, CbPendingInstitutionalClaim::Conversion { .. }));
    if s.corporate_actions.iter().any(|a| {
        matches!(
            a,
            CorporateAction::Dividend { .. }
                | CorporateAction::EquityDistribution { .. }
                | CorporateAction::RightsIssue { .. }
                | CorporateAction::AdditionalIssue { .. }
                | CorporateAction::CapitalReduction { .. }
        ) || pending_delivery && !matches!(a, CorporateAction::PartialRedemption { .. })
    }) || pending_delivery && !market.dividends.is_empty()
    {
        return Err(CbPricingError::UnsupportedClause("cash-dividend and pending-delivery corporate entitlements need a separately resolved policy".into()));
    }
    if s.conversion.minimum_units > 1.0
        || s.conversion_settlement.minimum_units > 1.0
        || s.conversion.accrued_interest
        || s.conversion_settlement.accrued_interest_on_conversion
        || s.issuer_calls.iter().any(|c| c.clean_price)
        || s.holder_puts.iter().any(|p| p.clean_price)
    {
        return Err(CbPricingError::UnsupportedClause("institutional whole-position kernel requires unit lots and resolved dirty exercise cash".into()));
    }
    if !matches!(
        (s.instrument_class.clone(), config.issuance_regime),
        (InstrumentClass::PublicOffering, CbIssuanceRegime::Public)
            | (
                InstrumentClass::PrivatePlacement,
                CbIssuanceRegime::OrdinaryListedTargeted
                    | CbIssuanceRegime::RestructuringException { .. }
            )
    ) {
        return Err(CbPricingError::UnsupportedInstrumentClass(
            "issuance regime must match the resolved instrument class".into(),
        ));
    }
    if s.issuer_calls.len() > 1
        || s.resets.len() > 1
        || s.holder_puts.len() > 1
        || s.make_whole.is_some()
        || market.cross_currency.is_some()
        || s.currency != crate::contract::Currency::Cny
    {
        return Err(CbPricingError::UnsupportedClause(
            "institutional kernel: one clause per class, CNY, no make-whole/FX".into(),
        ));
    }
    if config.issuance_regime == CbIssuanceRegime::OrdinaryListedTargeted
        && (!config.candidate_reset_ticks.is_empty()
            || config.initial_state.pending_vote.is_some()
            || !s.resets.is_empty()
            || contract.event_book.events.iter().any(|e| {
                matches!(
                    e.kind,
                    EventKind::Reset { .. }
                        | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                )
            }))
    {
        return Err(CbPricingError::UnsupportedClause(
            "Article 9 ordinary targeted issuance has no discretionary downward revision".into(),
        ));
    }
    if config.market_nodes.is_empty()
        || config.market_nodes.len() > 4096
        || config.max_joint_states == 0
        || config.initial_state.market_node >= config.market_nodes.len()
        || config.initial_state.strike_ticks == 0
    {
        return Err(invalid("invalid institutional scenario dimensions"));
    }
    config.shareholders.eligible_stakes()?;
    if config.candidate_reset_ticks.contains(&0)
        || contract.state.conversion_ratio * contract.state.conversion_price
            != contract.state.outstanding_principal
    {
        return Err(CbPricingError::UnsupportedClause(
            "institutional whole-unit conversion requires principal/strike entitlements".into(),
        ));
    }
    let initial = &config.initial_state;
    if initial.averages.len() > 20
        || initial.averages.windows(2).any(|w| w[0].date >= w[1].date)
        || initial
            .averages
            .last()
            .is_some_and(|o| o.date >= contract.valuation_date)
        || initial
            .audited_bps
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        || config.par_floor.is_some_and(|v| !v.is_finite() || v < 0.0)
        || initial.pending.len() > 128
    {
        return Err(invalid(
            "invalid initial history, audit floor or pending claim state",
        ));
    }
    for claim in &initial.pending {
        let cash = match claim {
            CbPendingInstitutionalClaim::Call { cash_per_unit, .. }
            | CbPendingInstitutionalClaim::Put { cash_per_unit, .. }
            | CbPendingInstitutionalClaim::EarnedCoupon { cash_per_unit, .. } => *cash_per_unit,
            CbPendingInstitutionalClaim::Conversion { .. } => 0.0,
        };
        if !cash.is_finite()
            || cash < 0.0
            || (initial.principal_per_unit > 0.0
                && matches!(
                    claim,
                    CbPendingInstitutionalClaim::Put { .. }
                        | CbPendingInstitutionalClaim::Conversion { .. }
                ))
        {
            return Err(invalid(
                "invalid or duplicated active/pending institutional claim",
            ));
        }
    }
    finite(&[
        initial.principal_per_unit,
        initial.issue_cb_units,
        initial.existing_shares,
        initial.economic_book_equity,
        initial.firm_assets,
    ])?;
    if initial.principal_per_unit < 0.0
        || initial.issue_cb_units < 0.0
        || initial.issue_cb_units == 0.0 && !allow_terminated_issue
        || initial.existing_shares <= 0.0
        || initial.firm_assets < 0.0
        || market.valuation_date != contract.valuation_date
        || config.market_nodes[initial.market_node].observation.date != contract.valuation_date
    {
        return Err(invalid("invalid institutional initial accounts/date"));
    }
    for (date, end) in config
        .lawful_decline_call_end_dates
        .iter()
        .chain(&config.lawful_decline_reset_end_dates)
    {
        if end < date {
            return Err(invalid("commitment ends before refusal"));
        }
    }
    for (signal, first, last) in &config.put_declaration_windows {
        if first < signal || last < first {
            return Err(invalid("invalid put declaration chronology"));
        }
    }
    for dates in &config.call_notice_dates {
        if dates.last_trade < dates.announcement
            || dates.last_conversion < dates.last_trade
            || dates.registration < dates.last_conversion
            || dates.payment < dates.registration
        {
            return Err(invalid("invalid resolved call chronology"));
        }
    }
    for normalization in &config.average_normalizations {
        if normalization.numerator == 0 || normalization.denominator == 0 {
            return Err(invalid("invalid normalization ratio"));
        }
    }
    for node in &config.market_nodes {
        let o = &node.observation;
        if node.stock_trading_open && !contract.calendar.is_business_day(o.date)? {
            return Err(invalid(
                "a closed exchange session cannot supply a traded observation",
            ));
        }
        if !o.close.is_finite()
            || o.close <= 0.0
            || !node.asset_gross_return.is_finite()
            || node.asset_gross_return < 0.0
            || !node.interval_default_probability.is_finite()
            || !(0.0..=1.0).contains(&node.interval_default_probability)
            || node
                .audited_bps_update
                .is_some_and(|x| !x.is_finite() || x < 0.0)
            || (node.stock_trading_open && (o.volume_shares == 0 || o.turnover_minor_units == 0))
            || (node.successors.is_empty() && node.interval_default_probability != 0.0)
        {
            return Err(invalid("invalid institutional market observation"));
        }
        if !node.successors.is_empty()
            && (node.successors.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(invalid(
                "successor probabilities must sum to one conditional on survival",
            ));
        }
        for &(index, p) in &node.successors {
            if !p.is_finite()
                || p < 0.0
                || config
                    .market_nodes
                    .get(index)
                    .is_none_or(|n| n.observation.date <= o.date)
            {
                return Err(invalid(
                    "scenario must be a date-ordered acyclic probability graph",
                ));
            }
        }
    }
    let game = InstitutionalGame {
        contract,
        market,
        config,
        visited: 0,
    };
    for (kind, rule) in game.rules().into_iter().enumerate() {
        if let Some(rule) = rule {
            crate::state::FutureTriggerPathState::new(rule)?;
            if initial.histories[kind].len() > rule.window_days {
                return Err(invalid("oversized clause history"));
            }
        } else if !initial.histories[kind].is_empty() {
            return Err(invalid("history without trigger rule"));
        }
    }
    Ok(())
}

/// One identified account. Choices aggregate principal within this account;
/// move rank, not storage order or ID, determines sequential exercise order.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledInstitutionalHolderBlock {
    pub id: String,
    pub cb_units: u64,
    pub registered_shares: u64,
    pub move_rank: u16,
    pub conversion_lot_units: u64,
    pub conversion_choices: Vec<u64>,
    /// Empty permits every otherwise lawful close; nonempty is an explicit action schedule.
    pub conversion_dates: Vec<Date>,
    pub conversion_fee: f64,
    pub attends_vote: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledInstitutionalGameConfig {
    pub institutional: CbInstitutionalGameConfig,
    pub holder_blocks: Vec<CoupledInstitutionalHolderBlock>,
    /// An expressly contracted optional call, not a statutory disclosure trigger.
    pub small_balance_call: bool,
    pub board_action_cost: f64,
    pub max_joint_states: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledInstitutionalJointDecision {
    pub call: CbInstitutionalBoardAction,
    pub reset: CbInstitutionalBoardAction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoupledInstitutionalHolderAction {
    Continue,
    Convert { units: u64 },
    DeclarePut { units: u64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledInstitutionalGameReport {
    /// Total CB cash plus equity wealth, including each block's initial shares.
    pub holder_wealth_by_block: Vec<(String, f64)>,
    pub aggregate_holder_wealth: f64,
    /// Cash plus newly issued equity only, excluding the blocks' initial stock.
    pub aggregate_cb_value: f64,
    /// Excludes the initial shares owned by the identified holder blocks.
    pub old_shareholder_wealth: f64,
    /// All initial equity, including the holder blocks' pre-existing shares.
    pub original_shareholder_wealth: f64,
    pub initial_board_decision: CoupledInstitutionalJointDecision,
    pub initial_holder_actions: Vec<(String, CoupledInstitutionalHolderAction)>,
    pub small_balance_probability: f64,
    pub call_announcement_probability: f64,
    pub reset_approval_probability: f64,
    pub expected_registered_shares_by_block: Vec<(String, f64)>,
    pub expected_live_units: f64,
    /// PV of deferred cash-account payments/recoveries (not same-close cash).
    pub pending_cash_value: f64,
    pub aggregate_cash_paid: f64,
    pub joint_state_count: usize,
    pub maximum_unilateral_deviation_residual: f64,
}

#[derive(Clone)]
struct CoupledState {
    legal: CbInstitutionalState,
    units: Vec<u64>,
    shares: Vec<f64>,
    old_shares: f64,
    initial_shares: Vec<f64>,
    claims: Vec<Vec<CbPendingInstitutionalClaim>>,
    put_used: Vec<bool>,
}
#[derive(Clone)]
struct CoupledValue {
    wealth: Vec<f64>,
    old: f64,
    original_equity: f64,
    registered: Vec<f64>,
    live: f64,
    cash: f64,
    financing: f64,
    pending_cash: f64,
    probabilities: [f64; 3],
    board: CoupledInstitutionalJointDecision,
    actions: Vec<CoupledInstitutionalHolderAction>,
}
struct CoupledGame<'a> {
    core: InstitutionalGame<'a>,
    config: &'a CoupledInstitutionalGameConfig,
    order: Vec<usize>,
    visited: usize,
    residual: f64,
}
impl CoupledGame<'_> {
    fn tick(&mut self) -> Result<(), CbPricingError> {
        self.visited += 1;
        if self.visited > self.config.max_joint_states {
            return Err(CbPricingError::ResourceLimit(
                "coupled institutional game budget".into(),
            ));
        }
        Ok(())
    }
    fn blank(&self, state: &CoupledState) -> CoupledValue {
        CoupledValue {
            wealth: vec![0.0; state.units.len()],
            old: 0.0,
            original_equity: 0.0,
            registered: vec![0.0; state.units.len()],
            live: 0.0,
            cash: 0.0,
            financing: 0.0,
            pending_cash: 0.0,
            probabilities: [0.0; 3],
            board: CoupledInstitutionalJointDecision {
                call: CbInstitutionalBoardAction::Continue,
                reset: CbInstitutionalBoardAction::Continue,
            },
            actions: vec![CoupledInstitutionalHolderAction::Continue; state.units.len()],
        }
    }
    fn sync(state: &mut CoupledState) {
        state.legal.issue_cb_units = state.units.iter().map(|u| *u as f64).sum();
        state.legal.existing_shares = state.old_shares + state.shares.iter().sum::<f64>();
        if state.units.iter().all(|u| *u == 0)
            && !state
                .claims
                .iter()
                .flatten()
                .any(|p| matches!(p, CbPendingInstitutionalClaim::Put { .. }))
        {
            state
                .legal
                .pending
                .retain(|p| !matches!(p, CbPendingInstitutionalClaim::Call { .. }));
        }
    }
    fn small(&self, state: &CoupledState) -> Result<bool, CbPricingError> {
        let (principal, rem, _) = crate::state::tick_quotient(state.legal.principal_per_unit, 2)
            .ok_or_else(|| invalid("coupled principal precision"))?;
        if rem != 0 {
            return Err(invalid("coupled principal must be exact fen"));
        }
        let units = state
            .units
            .iter()
            .try_fold(0u128, |a, u| a.checked_add(u128::from(*u)))
            .ok_or_else(|| invalid("coupled issue unit overflow"))?;
        let balance = units
            .checked_mul(principal)
            .ok_or_else(|| invalid("coupled balance overflow"))?;
        Ok(balance > 0 && balance < 3_000_000_000)
    }
    fn terminal(&self, state: &CoupledState) -> CoupledValue {
        let mut value = self.blank(state);
        let equity = state.legal.firm_assets.max(0.0) / state.legal.existing_shares;
        for (v, q) in value.wealth.iter_mut().zip(&state.shares) {
            *v = q * equity;
        }
        value.old = state.old_shares * equity;
        value.original_equity =
            (state.old_shares + state.initial_shares.iter().sum::<f64>()) * equity;
        value.financing = state
            .shares
            .iter()
            .zip(&state.initial_shares)
            .map(|(q, initial)| (q - initial) * equity)
            .sum();
        value.registered.clone_from(&state.shares);
        value.live = state.units.iter().map(|u| *u as f64).sum();
        value
    }
    fn default_value(&self, state: &CoupledState, date: Date) -> CoupledValue {
        let mut value = self.blank(state);
        for i in 0..state.units.len() {
            let mut account = state.legal.clone();
            account.issue_cb_units = 1.0;
            account.pending.clear();
            let live = self.core.default_outcome(&account, date).holder * state.units[i] as f64;
            account.principal_per_unit = 0.0;
            account.pending = state.claims[i].clone();
            let pending = self.core.default_outcome(&account, date).holder;
            value.wealth[i] = live + pending;
            value.pending_cash += pending;
        }
        let total = value.wealth.iter().sum::<f64>();
        if total > state.legal.firm_assets && total > 0.0 {
            value.pending_cash *= state.legal.firm_assets / total;
            for v in &mut value.wealth {
                *v *= state.legal.firm_assets / total;
            }
        }
        value.cash = value.wealth.iter().sum();
        value.financing = value.cash;
        value
    }
    fn settle(&self, state: &mut CoupledState) -> Result<Vec<f64>, CbPricingError> {
        let date = self.core.config.market_nodes[state.legal.market_node]
            .observation
            .date;
        let mut cash = vec![0.0; state.units.len()];
        for (i, account) in state.claims.iter_mut().enumerate() {
            let mut remaining = Vec::new();
            for claim in account.drain(..) {
                match claim {
                    CbPendingInstitutionalClaim::Put {
                        payment,
                        cash_per_unit,
                    }
                    | CbPendingInstitutionalClaim::EarnedCoupon {
                        payment,
                        cash_per_unit,
                    } if payment <= date => cash[i] += cash_per_unit,
                    CbPendingInstitutionalClaim::Conversion {
                        delivery,
                        shares,
                        residual_minor_units,
                        residual_payment,
                    } => {
                        let q = if delivery <= date {
                            state.shares[i] += shares as f64;
                            0
                        } else {
                            shares
                        };
                        let r = if residual_payment <= date {
                            cash[i] += residual_minor_units as f64 / 100.0;
                            0
                        } else {
                            residual_minor_units
                        };
                        if q > 0 || r > 0 {
                            remaining.push(CbPendingInstitutionalClaim::Conversion {
                                delivery,
                                shares: q,
                                residual_minor_units: r,
                                residual_payment,
                            });
                        }
                    }
                    claim => remaining.push(claim),
                }
            }
            *account = remaining;
        }
        let due = cash.iter().sum::<f64>();
        if due > state.legal.firm_assets {
            return Err(invalid(
                "coupled cash shortfall requires an explicit issuer-default node",
            ));
        }
        state.legal.firm_assets -= due;
        Self::sync(state);
        Ok(cash)
    }
    fn future(
        &mut self,
        mut state: CoupledState,
        depth: usize,
    ) -> Result<CoupledValue, CbPricingError> {
        self.tick()?;
        let node = &self.core.config.market_nodes[state.legal.market_node];
        let date = node.observation.date;
        // Redemption is a cash transfer, never an addition to issuer assets.
        if date >= self.core.maturity_date() {
            for (i, u) in state.units.iter_mut().enumerate() {
                if *u > 0 {
                    state.claims[i].push(CbPendingInstitutionalClaim::Put {
                        payment: date,
                        cash_per_unit: *u as f64
                            * self.core.maturity_cash(state.legal.principal_per_unit),
                    });
                    state.claims[i].extend(self.core.maturity_receivables(*u as f64));
                    *u = 0;
                }
            }
        }
        let cash = self.settle(&mut state)?;
        let mut value = self.blank(&state);
        if node.successors.is_empty() {
            if state.units.iter().any(|u| *u > 0)
                || state.claims.iter().any(|c| !c.is_empty())
                || date < self.core.config.delivered_shares_transferable_from
                    && state
                        .shares
                        .iter()
                        .zip(&state.initial_shares)
                        .any(|(q, initial)| q > initial)
            {
                return Err(invalid("coupled game needs a complete cash/delivery tail"));
            }
            value = self.terminal(&state);
        } else {
            for &(next, p) in &node.successors {
                if p == 0.0 {
                    continue;
                }
                let next_date = self.core.config.market_nodes[next].observation.date;
                let mut edge = state.legal.clone();
                edge.principal_per_unit = if state.units.iter().any(|u| *u > 0) {
                    edge.principal_per_unit
                } else {
                    0.0
                };
                for claims in &state.claims {
                    edge.pending.extend(claims.clone());
                }
                self.core.check_edge(&edge, next_date)?;
                let df =
                    self.core.market.discount_factor(
                        (next_date - self.core.market.valuation_date) as f64 / 365.0,
                    ) / self
                        .core
                        .market
                        .discount_factor((date - self.core.market.valuation_date) as f64 / 365.0);
                let mut next_state = state.clone();
                next_state.legal.market_node = next;
                let survival = 1.0 - node.interval_default_probability;
                let child = if survival > 0.0 {
                    self.visit(next_state, depth + 1)?
                } else {
                    self.blank(&state)
                };
                let default = self.default_value(&state, next_date);
                for i in 0..value.wealth.len() {
                    value.wealth[i] += p
                        * df
                        * (survival * child.wealth[i] + (1.0 - survival) * default.wealth[i]);
                    value.registered[i] += p * survival * child.registered[i];
                }
                value.old += p * df * survival * child.old;
                value.original_equity += p * df * survival * child.original_equity;
                value.live += p * survival * child.live;
                value.cash += p * df * (survival * child.cash + (1.0 - survival) * default.cash);
                value.financing +=
                    p * df * (survival * child.financing + (1.0 - survival) * default.financing);
                value.pending_cash += p
                    * df
                    * (survival * child.pending_cash + (1.0 - survival) * default.pending_cash);
                for j in 0..3 {
                    value.probabilities[j] += p * survival * child.probabilities[j];
                }
            }
        }
        for (v, c) in value.wealth.iter_mut().zip(&cash) {
            *v += c;
        }
        value.cash += cash.iter().sum::<f64>();
        value.financing += cash.iter().sum::<f64>();
        Ok(value)
    }
    fn holders(
        &mut self,
        state: CoupledState,
        rank: usize,
        depth: usize,
    ) -> Result<CoupledValue, CbPricingError> {
        self.tick()?;
        if rank == self.order.len() {
            return self.future(state, depth);
        }
        let i = self.order[rank];
        let block = &self.config.holder_blocks[i];
        let node = &self.core.config.market_nodes[state.legal.market_node];
        let date = node.observation.date;
        let mandatory = self
            .core
            .contract
            .events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        let call = state.legal.pending.iter().find_map(|p| match p {
            CbPendingInstitutionalClaim::Call {
                dates,
                cash_per_unit,
            } => Some((dates.clone(), *cash_per_unit)),
            _ => None,
        });
        let mut continued = state.clone();
        if let Some((dates, cash)) = &call
            && date >= dates.last_conversion
            && continued.units[i] > 0
        {
            continued.claims[i].push(CbPendingInstitutionalClaim::Put {
                payment: dates.payment,
                cash_per_unit: cash * continued.units[i] as f64,
            });
            continued.units[i] = 0;
            Self::sync(&mut continued);
        }
        let mut alternatives = Vec::new();
        if !mandatory || state.units[i] == 0 {
            alternatives.push((
                CoupledInstitutionalHolderAction::Continue,
                self.holders(continued, rank + 1, depth)?,
            ));
        }
        let voluntary = node.conversion_service_open
            && date >= self.core.config.conversion_eligible_from
            && self.core.contract.conversion_is_available(date)
            && call.as_ref().is_none_or(|(d, _)| date <= d.last_conversion);
        if mandatory
            || voluntary
                && (block.conversion_dates.is_empty() || block.conversion_dates.contains(&date))
        {
            let choices = if mandatory {
                vec![state.units[i]]
            } else {
                block.conversion_choices.clone()
            };
            for units in choices {
                if units == 0 || units > state.units[i] {
                    continue;
                }
                let (shares, residual) = crate::state::whole_share_entitlement(
                    units as f64,
                    state.legal.principal_per_unit,
                    self.core.strike(&state.legal),
                )
                .ok_or_else(|| invalid("coupled conversion entitlement overflow"))?;
                let (fen, rem, _) = crate::state::tick_quotient(residual, 2)
                    .ok_or_else(|| invalid("coupled residual overflow"))?;
                if rem != 0 {
                    return Err(invalid("coupled residual must be exact fen"));
                }
                let delivery = self.core.contract.calendar.advance_business_days(
                    date,
                    self.core.contract.effective_conversion_settlement_lag()?,
                )?;
                let mut converted = state.clone();
                converted.units[i] -= units;
                converted.claims[i].push(CbPendingInstitutionalClaim::Conversion {
                    delivery,
                    shares,
                    residual_minor_units: if self
                        .core
                        .contract
                        .spec
                        .spec
                        .conversion
                        .fractional_cash_in_lieu
                    {
                        fen
                    } else {
                        0
                    },
                    residual_payment: delivery,
                });
                Self::sync(&mut converted);
                let crossed = self.small(&converted)?;
                let mut v = self.holders(converted, rank + 1, depth)?;
                if crossed {
                    v.probabilities[0] = 1.0;
                }
                v.wealth[i] -= block.conversion_fee;
                alternatives.push((CoupledInstitutionalHolderAction::Convert { units }, v));
            }
        }
        if !mandatory
            && (call.is_none() || put_precedes_call(self.core.contract))
            && !state.put_used[i]
            && state.units[i] > 0
            && matches!(state.legal.annual_put, AnnualPutState::DeclarationOpen { first,last } if date >= first && date <= last)
            && let Some(put) = self.core.contract.spec.spec.holder_puts.first()
        {
            let mut put_state = state.clone();
            let units = put_state.units[i];
            put_state.units[i] = 0;
            put_state.put_used[i] = true;
            put_state.claims[i].push(CbPendingInstitutionalClaim::Put {
                payment: self
                    .core
                    .contract
                    .calendar
                    .advance_business_days(date, put.notice_days)?,
                cash_per_unit: units as f64 * put.price * state.legal.principal_per_unit
                    / self.core.contract.spec.spec.face_per_unit,
            });
            Self::sync(&mut put_state);
            alternatives.push((
                CoupledInstitutionalHolderAction::DeclarePut { units },
                self.holders(put_state, rank + 1, depth)?,
            ));
        }
        let best = alternatives
            .iter()
            .enumerate()
            .max_by(|(ia, (_, a)), (ib, (_, b))| {
                a.wealth[i].total_cmp(&b.wealth[i]).then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("no lawful coupled holder action"))?;
        let chosen = alternatives[best].1.wealth[i];
        for (_, v) in &alternatives {
            self.residual = self.residual.max((v.wealth[i] - chosen).max(0.0));
        }
        let (action, mut value) = alternatives.swap_remove(best);
        value.actions[i] = action;
        Ok(value)
    }
    fn vote(
        &mut self,
        mut state: CoupledState,
        depth: usize,
    ) -> Result<CoupledValue, CbPricingError> {
        let Some((meeting, strike)) = state.legal.pending_vote.take() else {
            return self.holders(state, 0, depth);
        };
        let mut no_state = state.clone();
        no_state.legal.histories[1].clear();
        no_state.legal.reset_decision_due = false;
        let no = self.board(no_state, depth)?;
        if self
            .core
            .check_executed_reset(&state.legal, meeting)
            .is_err()
            || strike < self.core.floor(&state.legal, meeting)?
            || strike >= state.legal.strike_ticks
            || self
                .core
                .contract
                .spec
                .spec
                .resets
                .first()
                .and_then(|r| r.upper_bound)
                .is_some_and(|cap| {
                    strike as f64
                        / 10f64.powi(i32::from(
                            self.core
                                .contract
                                .spec
                                .spec
                                .conversion_settlement
                                .price_decimals,
                        ))
                        > cap
                })
        {
            return Ok(no);
        }
        state.legal.strike_ticks = strike;
        state.legal.reset_decision_due = false;
        let spot = self.core.config.market_nodes[state.legal.market_node]
            .observation
            .close;
        self.core
            .restart(&mut state.legal, self.core.config.history_policy, spot);
        let yes = self.board(state.clone(), depth)?;
        let stakes = self.core.config.shareholders.eligible_dyadic_stakes()?;
        let mut attendance = ExactVoteCount::weighted(stakes[0].add(stakes[1]), state.old_shares)?;
        let mut support = if yes.old > no.old {
            attendance.clone()
        } else {
            ExactVoteCount::zero()
        };
        for (i, b) in self.config.holder_blocks.iter().enumerate() {
            if b.attends_vote
                && state.units[i] == 0
                && !state.claims[i]
                    .iter()
                    .any(|p| matches!(p, CbPendingInstitutionalClaim::Put { .. }))
            {
                let shares =
                    ExactVoteCount::weighted(Dyadic1074::one().to_wide(), state.shares[i])?;
                attendance.add(&shares)?;
                if yes.wealth[i] > no.wealth[i] {
                    support.add(&shares)?;
                }
            }
        }
        if attendance.positive() && support.times(3)? >= attendance.times(2)? {
            let mut yes = yes;
            yes.probabilities[2] = 1.0;
            Ok(yes)
        } else {
            Ok(no)
        }
    }
    fn board(&mut self, state: CoupledState, depth: usize) -> Result<CoupledValue, CbPricingError> {
        self.tick()?;
        let date = self.core.config.market_nodes[state.legal.market_node]
            .observation
            .date;
        let mut base = state.clone();
        let mut call_action = CbInstitutionalBoardAction::Continue;
        let mut reset_action = CbInstitutionalBoardAction::Continue;
        if state.legal.call_decision_due {
            let end = self
                .core
                .config
                .lawful_decline_call_end_dates
                .iter()
                .find(|(d, _)| *d == date)
                .ok_or_else(|| invalid("coupled call refusal needs resolved commitment"))?
                .1;
            base.legal.noncall_through = Some(end);
            base.legal.histories[0].clear();
            call_action = CbInstitutionalBoardAction::DeclineCall { through: end };
        }
        if state.legal.reset_decision_due {
            base.legal.histories[1].clear();
            base.legal.nonreset_through = self
                .core
                .config
                .lawful_decline_reset_end_dates
                .iter()
                .find(|(d, _)| *d == date)
                .map(|(_, end)| *end);
            reset_action = CbInstitutionalBoardAction::DeclineReset {
                next_observation: self.core.contract.calendar.advance_business_days(date, 1)?,
                through: base.legal.nonreset_through,
            };
        }
        base.legal.call_decision_due = false;
        base.legal.reset_decision_due = false;
        let mut calls = vec![(base, call_action)];
        if state.legal.call_decision_due {
            for (index, dates) in self
                .core
                .config
                .call_notice_dates
                .iter()
                .enumerate()
                .filter(|(_, d)| d.announcement == date)
            {
                let call = self
                    .core
                    .contract
                    .spec
                    .spec
                    .issuer_calls
                    .first()
                    .ok_or_else(|| {
                        invalid("small-balance call requires contractual price/window")
                    })?;
                let mut announced = calls[0].0.clone();
                announced.legal.noncall_through = state.legal.noncall_through;
                announced
                    .legal
                    .pending
                    .push(CbPendingInstitutionalClaim::Call {
                        dates: dates.clone(),
                        cash_per_unit: call.price * state.legal.principal_per_unit
                            / self.core.contract.spec.spec.face_per_unit,
                    });
                calls.push((
                    announced,
                    CbInstitutionalBoardAction::AnnounceCall {
                        schedule_index: index,
                    },
                ));
            }
        }
        let mut candidates = Vec::new();
        for (called, call) in calls {
            candidates.push((
                called.clone(),
                CoupledInstitutionalJointDecision {
                    call: call.clone(),
                    reset: reset_action.clone(),
                },
            ));
            if state.legal.reset_decision_due
                && state.legal.pending_vote.is_none()
                && let Some((_, meeting)) = self
                    .core
                    .config
                    .board_to_meeting_dates
                    .iter()
                    .find(|(d, _)| *d == date)
            {
                for &strike in &self.core.config.candidate_reset_ticks {
                    if strike >= state.legal.strike_ticks {
                        continue;
                    }
                    let mut proposed = called.clone();
                    proposed.legal.nonreset_through = state.legal.nonreset_through;
                    proposed.legal.pending_vote = Some((*meeting, strike));
                    candidates.push((
                        proposed,
                        CoupledInstitutionalJointDecision {
                            call: call.clone(),
                            reset: CbInstitutionalBoardAction::ProposeFixedReset {
                                meeting: *meeting,
                                strike_ticks: strike,
                            },
                        },
                    ));
                }
            }
        }
        let mut alternatives = Vec::new();
        for (mut candidate, actions) in candidates {
            let acted = matches!(
                actions.call,
                CbInstitutionalBoardAction::AnnounceCall { .. }
            ) || matches!(
                actions.reset,
                CbInstitutionalBoardAction::ProposeFixedReset { .. }
            );
            if acted {
                if candidate.legal.firm_assets < self.config.board_action_cost {
                    continue;
                }
                candidate.legal.firm_assets -= self.config.board_action_cost;
            }
            let mut value = if candidate.legal.pending_vote.is_some_and(|(d, _)| d == date) {
                self.vote(candidate, depth)?
            } else {
                self.holders(candidate, 0, depth)?
            };
            if matches!(
                actions.call,
                CbInstitutionalBoardAction::AnnounceCall { .. }
            ) {
                value.probabilities[1] = 1.0;
            }
            value.board = actions;
            alternatives.push(value);
        }
        let score = |v: &CoupledValue| match self.core.config.objective {
            IssuerGovernanceObjective::MaximizeExistingShareholderValue => v.original_equity,
            IssuerGovernanceObjective::MinimizeFinancingCost => -v.financing,
        };
        let best = alternatives
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| score(a).total_cmp(&score(b)).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("no feasible coupled board action"))?;
        for v in &alternatives {
            self.residual = self
                .residual
                .max((score(v) - score(&alternatives[best])).max(0.0));
        }
        Ok(alternatives.swap_remove(best))
    }
    fn visit(
        &mut self,
        mut state: CoupledState,
        depth: usize,
    ) -> Result<CoupledValue, CbPricingError> {
        self.tick()?;
        if depth > 128 {
            return Err(CbPricingError::ResourceLimit(
                "coupled scenario depth".into(),
            ));
        }
        let node = &self.core.config.market_nodes[state.legal.market_node];
        let date = node.observation.date;
        state.legal.firm_assets *= node.asset_gross_return;
        if self
            .core
            .contract
            .events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default))
        {
            return Ok(self.default_value(&state, date));
        }
        for event in self.core.contract.events_on(date) {
            if let EventKind::CorporateAction(CorporateAction::BonusOrSplit { factor, .. }) =
                event.kind
            {
                state.old_shares *= factor;
                for q in &mut state.shares {
                    *q *= factor;
                }
                for q in &mut state.initial_shares {
                    *q *= factor;
                }
            }
        }
        let units_at_close = state.units.clone();
        let previous_year = state.legal.interest_year;
        let assets = state.legal.firm_assets;
        let common = self.core.prepare_close(&mut state.legal)?;
        if common * state.legal.issue_cb_units > assets {
            return Err(invalid(
                "coupled coupon/amortization shortfall requires default node",
            ));
        }
        if previous_year != state.legal.interest_year {
            state.put_used.fill(false);
        }
        if state.legal.principal_per_unit == 0.0 {
            state.units.fill(0);
        }
        Self::sync(&mut state);
        let cash = self.settle(&mut state)?;
        let small = self.small(&state)?;
        if self.config.small_balance_call
            && small
            && state.legal.noncall_through.is_none_or(|d| date > d)
            && !state
                .legal
                .pending
                .iter()
                .any(|p| matches!(p, CbPendingInstitutionalClaim::Call { .. }))
            && self
                .core
                .contract
                .spec
                .spec
                .issuer_calls
                .first()
                .is_some_and(|c| {
                    date >= c.start_date
                        && date <= c.end_date
                        && c.hard_protection_until.is_none_or(|d| date > d)
                        && !c
                            .call_waivers
                            .iter()
                            .any(|w| date >= w.start_date && date <= w.end_date)
                })
        {
            state.legal.call_decision_due = true;
        }
        if state.units.iter().all(|u| *u == 0) {
            state.legal.call_decision_due = false;
            state.legal.reset_decision_due = false;
            state.legal.pending_vote = None;
        }
        let units = units_at_close;
        let mut value = if state.legal.pending_vote.is_some_and(|(d, _)| d == date) {
            self.vote(state, depth)?
        } else {
            self.board(state, depth)?
        };
        if small {
            value.probabilities[0] = 1.0;
        }
        for i in 0..value.wealth.len() {
            value.wealth[i] += cash[i] + common * units[i] as f64;
        }
        let paid = cash.iter().sum::<f64>() + common * units.iter().map(|u| *u as f64).sum::<f64>();
        value.cash += paid;
        value.financing += paid;
        value.pending_cash += cash.iter().sum::<f64>();
        Ok(value)
    }
}

/// Exact finite sequential game conditional on the supplied legal tape. Equity
/// is residual ownership of the same issuer account, not an exogenous spot payoff.
pub fn solve_cb_coupled_institutional_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledInstitutionalGameConfig,
) -> Result<CoupledInstitutionalGameReport, CbPricingError> {
    validate_institutional_game(contract, market, &config.institutional, true)?;
    let blocks = &config.holder_blocks;
    if blocks.is_empty()
        || blocks.len() > 8
        || config.max_joint_states == 0
        || !config.board_action_cost.is_finite()
        || config.board_action_cost < 0.0
    {
        return Err(invalid("invalid coupled dimensions/cost"));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut ranks = std::collections::BTreeSet::new();
    let mut units = 0u64;
    let mut shares = 0u64;
    for b in blocks {
        if b.id.is_empty()
            || !ids.insert(&b.id)
            || !ranks.insert(b.move_rank)
            || b.conversion_lot_units == 0
            || b.conversion_choices.len() > 64
            || b.conversion_choices
                .iter()
                .any(|q| *q == 0 || *q % b.conversion_lot_units != 0)
            || !b.conversion_fee.is_finite()
            || b.conversion_fee < 0.0
        {
            return Err(invalid("invalid coupled block ID/rank/lot/action cost"));
        }
        units = units
            .checked_add(b.cb_units)
            .ok_or_else(|| invalid("coupled units overflow"))?;
        shares = shares
            .checked_add(b.registered_shares)
            .ok_or_else(|| invalid("coupled shares overflow"))?;
    }
    let initial = &config.institutional.initial_state;
    if units > (1u64 << 53)
        || units as f64 != initial.issue_cb_units
        || shares as f64 > initial.existing_shares
        || !initial.pending.is_empty()
        || config.small_balance_call && contract.spec.spec.issuer_calls.is_empty()
    {
        return Err(invalid(
            "coupled initial ownership/issue balance or unsupported unallocated claims",
        ));
    }
    // Pending split entitlements require a separate record-date model, as in the scalar adapter.
    if contract.spec.spec.corporate_actions.iter().any(|a| {
        !matches!(
            a,
            CorporateAction::BonusOrSplit { .. }
                | CorporateAction::PartialRedemption { .. }
                | CorporateAction::DownwardReset { .. }
        )
    }) {
        return Err(CbPricingError::UnsupportedClause(
            "coupled cash/right distributions need resolved source/use terms".into(),
        ));
    }
    let mut state = CoupledState {
        legal: initial.clone(),
        units: blocks.iter().map(|b| b.cb_units).collect(),
        shares: blocks.iter().map(|b| b.registered_shares as f64).collect(),
        old_shares: initial.existing_shares - shares as f64,
        initial_shares: blocks.iter().map(|b| b.registered_shares as f64).collect(),
        claims: vec![vec![]; blocks.len()],
        put_used: vec![false; blocks.len()],
    };
    if state.legal.audited_bps.is_none() {
        state.legal.audited_bps = contract
            .spec
            .spec
            .resets
            .first()
            .and_then(|r| r.statutory_floor.and_then(|f| f.audited_bps));
    }
    let mut order = (0..blocks.len()).collect::<Vec<_>>();
    order.sort_by_key(|i| blocks[*i].move_rank);
    let mut game = CoupledGame {
        core: InstitutionalGame {
            contract,
            market,
            config: &config.institutional,
            visited: 0,
        },
        config,
        order,
        visited: 0,
        residual: 0.0,
    };
    let value = game.visit(state, 0)?;
    finite(&value.wealth)?;
    finite(&[value.old, value.cash])?;
    Ok(CoupledInstitutionalGameReport {
        holder_wealth_by_block: blocks
            .iter()
            .zip(&value.wealth)
            .map(|(b, v)| (b.id.clone(), *v))
            .collect(),
        aggregate_holder_wealth: value.wealth.iter().sum(),
        aggregate_cb_value: value.financing,
        old_shareholder_wealth: value.old,
        original_shareholder_wealth: value.original_equity,
        initial_board_decision: value.board,
        initial_holder_actions: blocks
            .iter()
            .zip(value.actions)
            .map(|(b, a)| (b.id.clone(), a))
            .collect(),
        small_balance_probability: value.probabilities[0],
        call_announcement_probability: value.probabilities[1],
        reset_approval_probability: value.probabilities[2],
        expected_registered_shares_by_block: blocks
            .iter()
            .zip(value.registered)
            .map(|(b, q)| (b.id.clone(), q))
            .collect(),
        expected_live_units: value.live,
        pending_cash_value: value.pending_cash,
        aggregate_cash_paid: value.cash,
        joint_state_count: game.visited,
        maximum_unilateral_deviation_residual: game.residual,
    })
}

pub(super) fn put_precedes_call(contract: &ResolvedConvertibleBond) -> bool {
    let priority = &contract.event_book.conflict_policy.priority;
    priority
        .iter()
        .position(|p| *p == ExerciseConflictPriority::HolderPut)
        < priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::IssuerCall)
}
