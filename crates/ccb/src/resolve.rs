use crate::calendar::ChinaExchangeCalendar;
use crate::cashflows::{
    ForwardRateCurve, HistoricalFixingTable, ResolvedCoupon, exercise_accrued_amount,
    resolve_coupons_with_curve_at, resolve_coupons_with_fixings_at,
};
use crate::contract::{
    ConversionEligibility, ConvertibleBondSpec, CorporateAction, DilutionTerms, InstrumentClass,
    IssuerCallWindow, MandatoryConversionTerms, ValidatedContractSpec,
};
use crate::errors::{CbContractError, CbPricingError};
use crate::events::{
    EventKind, EventLedgerVersion, EventPhase, EventPriority, ExerciseConflictPolicy,
    ExerciseSchedule, ExerciseScheduleKind, ResolvedEvent, ResolvedEventBook, StoppingAction,
};
use crate::state::{
    CbHistoricalState, ConvertibleState, FutureTriggerMode, TriggerAuditEntry, TriggerStateSpace,
    apply_corporate_action_terms, apply_corporate_action_terms_with_spot,
    replay_historical_with_options,
};
use ql_ad::Real;
use ql_time::{BusinessDayConvention, Date, DayCounter};
use serde::{Deserialize, Serialize};

const MATURITY_REDEMPTION_PRIORITY: EventPriority = EventPriority(110);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedEventIndex {
    pub date: Date,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedEventGrid {
    pub times: Vec<f64>,
    pub dates: Vec<Date>,
    pub indices: Vec<ResolvedEventIndex>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConvertibleBond {
    pub spec: ValidatedContractSpec,
    pub calendar: ChinaExchangeCalendar,
    pub valuation_date: Date,
    /// Exchange closes in (valuation_date, maturity payment date].
    pub future_exchange_dates: Vec<Date>,
    pub payment_dates: Vec<Date>,
    pub payment_times: Vec<f64>,
    pub coupon_amounts: Vec<f64>,
    pub outstanding_principal: Vec<f64>,
    pub conversion_available: Vec<bool>,
    pub coupons: Vec<ResolvedCoupon>,
    pub event_book: ResolvedEventBook,
    pub event_indices: Vec<ResolvedEventIndex>,
    pub event_grid: ResolvedEventGrid,
    pub exercise_schedules: Vec<ExerciseSchedule>,
    pub state: ConvertibleState,
    pub trigger_audit: Vec<TriggerAuditEntry>,
    pub capability_status: Vec<String>,
}

impl ResolvedConvertibleBond {
    pub(crate) fn validate_market_identity(
        &self,
        market: &crate::market::ConvertibleMarketSnapshot,
    ) -> Result<(), CbPricingError> {
        if market.valuation_date != self.valuation_date
            || market.venue != self.spec.spec.venue
            || market.currency != self.spec.spec.currency
        {
            return Err(CbPricingError::InvalidRequest(
                "market identity must match the resolved contract".into(),
            ));
        }
        self.validate_settled_state()
    }

    pub fn mandatory_dates(&self) -> &[Date] {
        &self.event_grid.dates
    }

    pub fn events_on(&self, date: Date) -> &[ResolvedEvent] {
        self.event_book.events_on(date)
    }

    pub(crate) fn accrued_cash(&self) -> f64 {
        exercise_accrued_amount(
            &self.coupons,
            self.valuation_date,
            self.spec.spec.face_per_unit,
        )
    }

    pub(crate) fn pays_conversion_accrual(&self, date: Date) -> bool {
        let terms = &self.spec.spec;
        (terms.conversion.accrued_interest
            || terms.conversion_settlement.accrued_interest_on_conversion)
            && !self.mandatory_conversion_on(date)
    }

    fn mandatory_conversion_on(&self, date: Date) -> bool {
        self.events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    }

    /// The PERCS and DECS schedules supply a forced payoff only. A
    /// make-whole increment requires an otherwise eligible election.
    pub(crate) fn elective_conversion_on(
        &self,
        date: Date,
        terms: Option<MandatoryConversionTerms>,
    ) -> bool {
        terms.is_none() && self.conversion_is_available(date) && !self.mandatory_conversion_on(date)
    }

    /// Cash received with a voluntary conversion, per bond after same-day payments.
    pub(crate) fn conversion_accrual(&self, date: Date) -> f64 {
        if !self.pays_conversion_accrual(date) {
            return 0.;
        }
        self.accrued_on_principal(date, principal_after(&self.state, date))
    }

    pub(crate) fn accrued_on_principal(&self, date: Date, principal: f64) -> f64 {
        use crate::cashflows::{accrued_interest, accruing_coupons, coupon_cash};
        let face = self.spec.spec.face_per_unit;
        accruing_coupons(&self.coupons, date)
            .map(|coupon| {
                let accrued = accrued_interest(coupon, date, face);
                // Scheduled payments already use the principal just before payment.
                // Reprice only when a later amortization changes that principal.
                if principal != principal_after(&self.state, coupon.payment_date.add_days(-1))
                    && let Some(rate) = coupon.rate
                {
                    coupon_cash(principal, rate, coupon.accrual_fraction) * accrued.fraction
                } else {
                    accrued.amount
                }
            })
            .sum()
    }

    pub(crate) fn make_whole_ratio(&self, date: Date) -> Result<f64, CbPricingError> {
        let Some(rule) = &self.spec.spec.make_whole else {
            return Ok(0.);
        };
        let years = (self.spec.spec.maturity_date - date).max(0) as f64 / 365.;
        Ok(rule.additional_ratio(years)?)
    }

    fn make_whole_award(&self, date: Date) -> Result<(f64, f64), CbPricingError> {
        if self.spec.spec.make_whole.is_some()
            && let Some(event) = self
                .events_on(date)
                .iter()
                .find(|e| matches!(e.kind, EventKind::MakeWhole))
        {
            return Ok((self.make_whole_ratio(date)?, event.cash_amount.max(0.)));
        }
        Ok((0., 0.))
    }

    // A positive roll removes the opening close from the live grid but
    // retains the historical ledger for replay of an actual election.
    pub(crate) fn live_event_date(&self, date: Date) -> bool {
        date > self.valuation_date
            || (date == self.valuation_date && self.event_grid.dates.first() == Some(&date))
    }

    // At an eligible close the award belongs to the same election as the
    // ordinary shares. Only the combined share count is subject to dilution.
    pub(crate) fn conversion_adjustments(
        &self,
        date: Date,
        start_time: f64,
    ) -> Result<(f64, f64), CbPricingError> {
        let accrued = self.conversion_accrual(date);
        if self.live_event_date(date) && (start_time == 0. || date > self.valuation_date) {
            let (extra, cash) = self.make_whole_award(date)?;
            return Ok((extra, accrued + cash));
        }
        Ok((0., accrued))
    }

    pub(crate) fn elective_make_whole_ratio(&self, date: Date) -> Result<f64, CbPricingError> {
        if self.spec.spec.make_whole.is_some() && self.elective_conversion_on(date, None) {
            return Ok(self.make_whole_award(date)?.0);
        }
        Ok(0.)
    }

    pub(crate) fn previous_close_or_valuation(&self, date: Date) -> Date {
        let i = self.future_exchange_dates.partition_point(|d| *d < date);
        self.future_exchange_dates[..i]
            .last()
            .copied()
            .unwrap_or(self.valuation_date)
    }

    /// True once both principal and all scheduled claims have been settled.
    /// Historical events remain available for replay.
    pub fn closed_lifecycle(&self) -> bool {
        self.state.has_no_principal()
            && self.event_grid.dates.is_empty()
            && self.payment_dates.is_empty()
    }

    /// Do not silently drop residual claims on a partially cleared public record.
    pub(crate) fn validate_settled_state(&self) -> Result<(), CbPricingError> {
        if !self.closed_lifecycle() {
            return Ok(());
        }
        if !self.event_grid.times.is_empty()
            || !self.event_grid.indices.is_empty()
            || !self.event_indices.is_empty()
            || !self.future_exchange_dates.is_empty()
            || !self.payment_times.is_empty()
            || !self.coupon_amounts.is_empty()
            || !self.outstanding_principal.is_empty()
            || !self.conversion_available.is_empty()
            || !self.state.principal_schedule.is_empty()
            || self
                .event_book
                .events
                .iter()
                .any(|e| e.date > self.valuation_date)
            || self
                .coupons
                .iter()
                .any(|c| c.payment_date > self.valuation_date)
            || self
                .exercise_schedules
                .iter()
                .any(|s| s.settlement_date > self.valuation_date)
        {
            return Err(CbPricingError::InvalidRequest(
                "settled bond retains a live claim or grid".into(),
            ));
        }
        if !self.spec.spec.face_per_unit.is_finite()
            || self.spec.spec.face_per_unit <= 0.
            || !self.state.conversion_price.is_finite()
            || self.state.conversion_price <= 0.
        {
            return Err(CbPricingError::InvalidRequest(
                "face amount and conversion price must be finite and positive".into(),
            ));
        }
        Ok(())
    }

    /// Include adjusted redemption and other non-coupon events in the horizon.
    pub(crate) fn pricing_horizon(&self) -> f64 {
        if self.closed_lifecycle() {
            return 0.;
        }
        self.event_grid
            .times
            .last()
            .copied()
            .or_else(|| self.payment_times.last().copied())
            .unwrap_or_else(|| (self.spec.spec.maturity_date - self.valuation_date) as f64 / 365.)
    }

    /// Keep consumed closes in the ledger for historical replay only.
    pub(crate) fn live_events(&self) -> &[ResolvedEvent] {
        if self.closed_lifecycle() {
            return &[];
        }
        let all = &self.event_book.events;
        &all[all.partition_point(|e| !self.live_event_date(e.date))..]
    }

    pub(crate) fn live_events_on(&self, date: Date) -> &[ResolvedEvent] {
        if self.closed_lifecycle() || !self.live_event_date(date) {
            &[]
        } else {
            self.events_on(date)
        }
    }

    /// Preserve the ledger's other event slots. Each pricing backend checks
    /// path-specific eligibility when applying the two optional obstacles.
    pub(crate) fn rollback_events<'a>(
        &self,
        events: &'a [ResolvedEvent],
    ) -> impl Iterator<Item = &'a ResolvedEvent> + Clone + use<'a> {
        self.rollback_with_mandatory_payoff(events, false)
    }

    pub(crate) fn rollback_with_mandatory_payoff<'a>(
        &self,
        events: &'a [ResolvedEvent],
        mut forced: bool,
    ) -> impl Iterator<Item = &'a ResolvedEvent> + Clone + use<'a> {
        let mut call = None;
        let mut put = None;
        for (i, event) in events.iter().enumerate() {
            match event.kind {
                EventKind::IssuerCall { .. } => call = Some(i),
                EventKind::HolderPut { .. } => put = Some(i),
                EventKind::MandatoryConversion | EventKind::Default => forced = true,
                _ => {}
            }
        }
        let swap = call
            .zip(put)
            .filter(|(c, p)| (c < p) != self.event_book.conflict_policy.put_precedes_call());
        events.iter().enumerate().filter_map(move |(i, event)| {
            if forced
                && matches!(
                    event.kind,
                    EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
                )
            {
                return None;
            }
            Some(match swap {
                Some((c, p)) if i == c => &events[p],
                Some((c, p)) if i == p => &events[c],
                _ => event,
            })
        })
    }

    pub(crate) fn exercise_settlement_date(&self, event: &ResolvedEvent) -> Date {
        self.exercise_schedules
            .iter()
            .find(|schedule| {
                schedule.decision_date == event.date && schedule.source_id == event.source_id
            })
            .map_or(event.date, |schedule| schedule.settlement_date)
    }

    // The cash claim retains its full notice. Its exchange option can
    // expire earlier, including at the decision close.
    pub(crate) fn call_notice(&self, date: Date, days: u32) -> ExerciseNotice {
        let conversion = if days == 0 || date >= self.spec.spec.conversion.window_end {
            0
        } else {
            let first = self.future_exchange_dates.partition_point(|&d| d <= date);
            let future = &self.future_exchange_dates[first..];
            let end = future.len().min(days as usize);
            future[..end]
                .iter()
                .rposition(|&d| self.conversion_is_available(d))
                .map_or(0, |i| i as u32 + 1)
        };
        ExerciseNotice {
            days,
            conversion,
            extra: 0.,
            exchange_cash: 0.,
            live_recovery: None,
        }
    }

    /// A deferred put fixes cash at election. A call replaces the bond
    /// with a cash claim only after the last permitted exchange close.
    pub(crate) fn fixed_notice(
        &self,
        event: &ResolvedEvent,
        price: f64,
        convertible: bool,
    ) -> Result<(f64, ExerciseNotice), CbPricingError> {
        let (price, mut notice) = self.cash_notice(event, price)?;
        // The last eligible exchange can precede both payment and default.
        // Its coupon accrues on the principal fixed at announcement.
        if convertible && notice.conversion > 0 {
            let first = self
                .future_exchange_dates
                .partition_point(|&d| d <= event.date);
            let last = self.future_exchange_dates[first + notice.conversion as usize - 1];
            if self.pays_conversion_accrual(last) {
                notice.exchange_cash =
                    self.accrued_on_principal(last, principal_after(&self.state, event.date));
            }
            if self.spec.spec.make_whole.is_some()
                && let Some(award) = self.event_book.events.iter().find(|e| {
                    event.date < e.date && e.date <= last && matches!(e.kind, EventKind::MakeWhole)
                })
            {
                notice.extra = self.elective_make_whole_ratio(award.date)?;
                if award.date < last && notice.extra > 0. {
                    return Err(CbPricingError::UnsupportedClause(
                        "an intermediate make-whole election requires another exercise during call notice".into(),
                    ));
                }
            }
        }
        Ok((price, notice))
    }

    fn cash_notice(
        &self,
        event: &ResolvedEvent,
        price: f64,
    ) -> Result<(f64, ExerciseNotice), CbPricingError> {
        let price = self.frozen_notice_price(event, price);
        let mut notice = match event.kind {
            EventKind::IssuerCall { notice_days, .. } => self.call_notice(event.date, notice_days),
            _ => ExerciseNotice {
                days: self.put_notice_days(event)?,
                conversion: 0,
                extra: 0.,
                exchange_cash: 0.,
                live_recovery: None,
            },
        };
        let terms = &self.spec.spec.default_terms;
        if notice.days == 0 || terms.default_date.is_none() {
            return Ok((price, notice));
        }
        let Some(default) = self
            .event_book
            .events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default) && e.date >= self.valuation_date)
        else {
            return Ok((price, notice));
        };
        if default.date <= event.date {
            // Later grid layers and precomputed simulation schedules may
            // visit the announcement before rolling back through default.
            notice.conversion = 0;
            return Ok((price, notice));
        }
        let first = self
            .future_exchange_dates
            .partition_point(|&d| d <= event.date);
        let future = &self.future_exchange_dates[first..];
        let end = future.len().min(notice.days as usize);
        let Ok(index) = future[..end].binary_search(&default.date) else {
            return Ok((price, notice));
        };
        notice.days = index as u32 + 1;
        if notice.days <= notice.conversion {
            // Default preempts election at its close, including on the deadline.
            let principal = principal_after(&self.state, event.date);
            notice.live_recovery = Some(default_recovery_with_coupon(
                self,
                default.date,
                principal * terms.recovery_rate,
            ));
            notice.conversion = self.call_notice(event.date, notice.days - 1).conversion;
        }
        Ok((price * terms.recovery_rate, notice))
    }

    pub(crate) fn exercise_quotes(
        &self,
        date: Date,
        convertible: bool,
    ) -> Result<[Option<ScheduledExercise>; 2], CbPricingError> {
        let mut call = None;
        let mut put = None;
        for event in self.live_events_on(date) {
            let (quote, price, rule) = match event.kind {
                EventKind::IssuerCall { price, trigger, .. } => (&mut call, price, trigger),
                EventKind::HolderPut { price, trigger, .. } => (&mut put, price, trigger),
                _ => continue,
            };
            let eligible = convertible
                && (self.spec.spec.make_whole.is_none() || self.notice_call_possible(event)?);
            let (price, notice) = self.fixed_notice(event, price, eligible)?;
            let trigger = if rule.is_some() {
                let owner = clause_owner(self, event)?;
                Some(trigger_index(self, owner)?)
            } else {
                None
            };
            quote.get_or_insert(ScheduledExercise {
                price,
                notice,
                trigger,
            });
        }
        Ok([call, put])
    }

    // Admission must not depend on simulated paths. Assume every remaining
    // close qualifies, after aging out the oldest historical observations.
    fn notice_call_possible(&self, event: &ResolvedEvent) -> Result<bool, CbPricingError> {
        let EventKind::IssuerCall {
            trigger: Some(rule),
            ..
        } = event.kind
        else {
            return Ok(true);
        };
        if event.date == self.valuation_date {
            return frozen_clause_active(self, event);
        }
        let owner = clause_owner(self, event)?;
        let (future, reset) = trigger_observation_progress(self, owner, &rule, event.date)?;
        if future >= rule.required_days {
            return Ok(true);
        }
        let Some(counter) = owning_counter(self, clause_counter_slot(self, owner)?)? else {
            return Ok(false);
        };
        if reset {
            return Ok(false);
        }
        let retained = counter
            .observations(rule)
            .rev()
            .take(rule.window_days.saturating_sub(future))
            .filter(|&hit| hit)
            .count();
        Ok(retained + future >= rule.required_days)
    }

    // A window can cover the date but have no legal decision if its
    // notice would end after full repayment. Use the actual event owner.
    pub(crate) fn put_notice_days(&self, event: &ResolvedEvent) -> Result<u32, CbPricingError> {
        let invalid = || CbPricingError::InvalidRequest("invalid put owner".into());
        let ClauseOwner::Put(i) = clause_owner(self, event)? else {
            return Err(invalid());
        };
        self.spec
            .spec
            .holder_puts
            .get(i)
            .map(|p| p.notice_days)
            .ok_or_else(invalid)
    }

    /// A fixed claim receives decision-day cash first and no later installments.
    pub(crate) fn frozen_notice_price(&self, event: &ResolvedEvent, price: f64) -> f64 {
        self.notice_price_at(event, price, event.date)
    }

    /// Preserve contractual clean accrual and apply the quote to the balance
    /// remaining when the claim is fixed, including any deadline override.
    pub(crate) fn notice_price_at(&self, event: &ResolvedEvent, price: f64, date: Date) -> f64 {
        if self.state.principal_schedule.is_empty() {
            return price;
        }
        let settlement = self.exercise_settlement_date(event);
        let balance = principal_after(&self.state, date);
        let at_exercise = principal_after(&self.state, settlement);
        if balance == at_exercise || at_exercise == 0.0 {
            price
        } else {
            (ql_ad::ScaledJetCoeff::from_f64(price) * balance / at_exercise).to_f64()
        }
    }

    /// Principal exposed to recovery, excluding any final redemption premium.
    pub(crate) fn redemption_principal(&self, event: &ResolvedEvent, time: f64) -> f64 {
        debug_assert!(matches!(event.kind, EventKind::Redemption));
        if self.partial_redemption_fraction(event).is_some() {
            event.cash_amount
        } else {
            self.outstanding_principal_after_events_at(time)
        }
    }

    /// Mandatory conversion follows any same-day principal payment. The
    /// amortization itself is paid separately as common cash.
    pub(crate) fn mandatory_value_and_delta(
        &self,
        date: Option<Date>,
        base_ratio: f64,
        spot: f64,
        terms: Option<&MandatoryConversionTerms>,
        dilution: Option<&DilutionTerms>,
    ) -> (f64, ql_ad::ScaledJetCoeff) {
        let balance = date.map_or(self.state.outstanding_principal, |d| {
            principal_after(&self.state, d)
        });
        crate::contract::mandatory_settlement(balance, base_ratio, spot, terms, dilution)
    }

    pub(crate) fn mandatory_conversion_value(
        &self,
        date: Option<Date>,
        base_ratio: f64,
        spot: f64,
        terms: Option<&MandatoryConversionTerms>,
        dilution: Option<&DilutionTerms>,
    ) -> f64 {
        self.mandatory_value_and_delta(date, base_ratio, spot, terms, dilution)
            .0
    }

    /// Sources may recur across dates and may share the final redemption's label.
    pub(crate) fn partial_redemption<'a>(
        &'a self,
        event: &'a ResolvedEvent,
    ) -> Option<(&'a CorporateAction, f64)> {
        match &event.kind {
            EventKind::CorporateAction(
                action @ CorporateAction::PartialRedemption { fraction, .. },
            ) => {
                return Some((action, *fraction));
            }
            EventKind::Redemption if event.priority != MATURITY_REDEMPTION_PRIORITY => {}
            _ => return None,
        }
        self.spec.spec.corporate_actions.iter().find_map(|action| {
            let CorporateAction::PartialRedemption {
                effective_date,
                source_id,
                fraction,
            } = action
            else {
                return None;
            };
            (*source_id == event.source_id
                && (*effective_date == event.date
                    || self
                        .calendar
                        .adjust(*effective_date, BusinessDayConvention::Following)
                        .ok()
                        == Some(event.date)))
            .then_some((action, *fraction))
        })
    }

    pub(crate) fn partial_redemption_fraction(&self, event: &ResolvedEvent) -> Option<f64> {
        self.partial_redemption(event).map(|(_, fraction)| fraction)
    }

    /// Historical contractual fractions are authoritative only when they reconcile
    /// exactly to the current principal, including any independently supplied history.
    pub(crate) fn principal_history(&self) -> Vec<(&CorporateAction, f64)> {
        let mut history: Vec<_> = self
            .event_book
            .events
            .iter()
            .take_while(|e| e.date <= self.valuation_date)
            .filter_map(|e| self.partial_redemption(e))
            .collect();
        let replayed = history
            .iter()
            .fold(self.spec.spec.face_per_unit, |p, (_, f)| p * (1.0 - f));
        if replayed.to_bits() != self.state.outstanding_principal.to_bits() {
            history.clear();
        }
        history
    }

    pub(crate) fn event_date_at_time(&self, time: f64) -> Option<Date> {
        let times = &self.event_grid.times;
        let index = times.partition_point(|candidate| *candidate < time - 1e-10);
        [index, index.saturating_sub(1)]
            .into_iter()
            .find(|&i| {
                times
                    .get(i)
                    .is_some_and(|candidate| (*candidate - time).abs() < 1e-10)
            })
            .and_then(|i| self.event_grid.dates.get(i).copied())
    }

    pub fn conversion_is_available(&self, date: Date) -> bool {
        matches!(
            self.conversion_eligibility(date),
            ConversionEligibility::Available
        )
    }

    /// Return the precise eligibility reason used by every pricing backend.
    pub fn conversion_eligibility(&self, date: Date) -> ConversionEligibility {
        // A closed roll retains settled actions in its ledger, but its future
        // principal schedule is empty. Preserve elections before actual payment.
        if date < self.valuation_date
            && self.state.has_no_principal()
            && self
                .event_book
                .events
                .iter()
                .take_while(|e| e.date <= date)
                .any(|event| {
                    self.partial_redemption_fraction(event) == Some(1.)
                        && self
                            .calendar
                            .adjust(event.date, BusinessDayConvention::Following)
                            .is_ok_and(|payment| payment <= date)
                })
        {
            return ConversionEligibility::OutsideWindow;
        }
        conversion_eligibility_on(
            &self.spec.spec,
            &self.state,
            &self.event_book,
            self.valuation_date,
            date,
        )
    }

    /// Return the conversion price in force on a requested contract date.
    ///
    /// The resolved state is anchored at the valuation date, so this helper
    /// replays only the dated conversion-term events that occur after that
    /// anchor and up to the requested date.
    /// Legacy scalar query; proportional EB dividends without a spot reference
    /// retain the historical K-as-spot fallback. Prefer the checked query below.
    pub fn current_conversion_price_on(&self, date: Date) -> f64 {
        conversion_terms_at(self, Some(date), true).0
    }

    /// Post-amortization principal on the open interval to the right of `time`.
    pub fn outstanding_principal_after_events_at(&self, time: f64) -> f64 {
        let schedule = &self.state.principal_schedule;
        let end = schedule
            .partition_point(|(date, _)| (*date - self.valuation_date) as f64 / 365.0 <= time);
        end.checked_sub(1)
            .filter(|&i| schedule[i].0 > self.valuation_date)
            .map_or(self.state.outstanding_principal, |i| schedule[i].1)
    }

    pub fn try_current_conversion_price_on(&self, date: Date) -> Result<f64, CbResolveError> {
        Ok(try_conversion_terms_at(self, Some(date), true)?.0)
    }

    pub fn effective_conversion_settlement_lag(&self) -> Result<u32, CbContractError> {
        let a = self.spec.spec.conversion.settlement_lag_days;
        let b = self.spec.spec.conversion_settlement.settlement_lag_days;
        if a != 0 && b != 0 && a != b {
            return Err(CbContractError::UnsupportedClause(
                "contradictory conversion settlement lags".into(),
            ));
        }
        Ok(a.max(b))
    }

    pub fn conversion_settlement_date(
        &self,
        conversion_date: Date,
    ) -> Result<Date, CbContractError> {
        if !self.conversion_is_available(conversion_date) {
            return Err(CbContractError::InvalidChronology {
                field: "conversion settlement date outside available window".into(),
            });
        }
        let adjusted = self
            .calendar
            .adjust(conversion_date, BusinessDayConvention::Following)?;
        self.calendar
            .advance_business_days(adjusted, self.effective_conversion_settlement_lag()?)
    }

    pub fn event_state_key(&self, calendar: &ChinaExchangeCalendar) -> crate::state::EventStateKey {
        let mut key = self.state.key(
            self.valuation_date,
            calendar.version.id.clone(),
            self.spec.spec.venue.code(),
        );
        key.event_version = self.current_event_version();
        key.with_conversion_context(&self.spec.spec)
    }

    pub(crate) fn current_event_version(&self) -> EventLedgerVersion {
        use std::fmt::Write as _;

        let mut version = self.event_book.current_version();
        // A put event records the decision date. Its later cash date and
        // timing terms live only in the resolved schedule.
        for schedule in &self.exercise_schedules {
            if schedule.notice_days != 0
                || schedule.decision_date != schedule.announcement_date
                || schedule.decision_date != schedule.exercise_date
                || schedule.decision_date != schedule.settlement_date
            {
                let kind = match schedule.kind {
                    ExerciseScheduleKind::IssuerCall => 'I',
                    ExerciseScheduleKind::HolderPut => 'P',
                };
                let _ = write!(
                    version.0,
                    "|n{kind}:{}:{}:{}:{}:{}:{:?}",
                    schedule.decision_date.days(),
                    schedule.announcement_date.days(),
                    schedule.exercise_date.days(),
                    schedule.settlement_date.days(),
                    schedule.notice_days,
                    schedule.source_id
                );
            }
        }
        version
    }

    /// Effective continuous-default recovery rate in `[0, 1]`, unifying
    /// `market.credit_recovery`, `default_terms.recovery_rate`, and
    /// `credit_support` across all pricing engines.
    pub fn effective_recovery_rate(
        &self,
        market: &crate::market::ConvertibleMarketSnapshot,
    ) -> f64 {
        effective_recovery_rate(&self.spec.spec, market)
    }
}

/// Resolve the effective continuous-default recovery rate in `[0, 1]` from
/// `default_terms`, optional `market.credit_recovery`, and `credit_support`.
///
/// Resolution rules:
/// 1. `base = market.credit_recovery.unwrap_or(spec.default_terms.recovery_rate).clamp(0.0, 1.0)`.
/// 2. If `spec.credit_support.secured || spec.credit_support.guarantor.is_some()`:
///    - Compute the secured/guaranteed uplift `uplifted = (base + 0.25 * (1.0 - base)).clamp(0.0, 1.0)`.
///    - If `spec.credit_support.recovery_rate > 0.0`, enforce it as a collateral/guarantee
///      recovery floor: `uplifted.max(spec.credit_support.recovery_rate.clamp(0.0, 1.0))`.
///    - Otherwise return `uplifted`.
/// 3. Otherwise (unsecured and unguaranteed), return `base`.
pub fn effective_recovery_rate(
    spec: &ConvertibleBondSpec,
    market: &crate::market::ConvertibleMarketSnapshot,
) -> f64 {
    let base = market
        .credit_recovery
        .unwrap_or(spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    effective_recovery_rate_from_base(
        base,
        spec.credit_support.secured || spec.credit_support.guarantor.is_some(),
        spec.credit_support.recovery_rate,
    )
}

pub(crate) fn effective_recovery_rate_from_base(
    base_recovery: f64,
    has_credit_support: bool,
    credit_support_recovery: f64,
) -> f64 {
    let base = base_recovery.clamp(0.0, 1.0);
    if has_credit_support {
        let uplifted = (base + 0.25 * (1.0 - base)).clamp(0.0, 1.0);
        if credit_support_recovery > 0.0 {
            uplifted.max(credit_support_recovery.clamp(0.0, 1.0))
        } else {
            uplifted
        }
    } else {
        base
    }
}

/// Forward-tangent counterpart to [`effective_recovery_rate`].
///
/// Returns `(effective_recovery, hit_kink)` where `hit_kink` is true when the
/// base recovery lies on a domain clamp boundary (`<= 0` or `>= 1`) or at the
/// tie between the secured uplift and an explicit `credit_support.recovery_rate` floor.
pub(crate) fn effective_recovery_rate_jet<const N: usize>(
    base_recovery: ql_ad::Dual<N>,
    has_credit_support: bool,
    credit_support_recovery: f64,
) -> (ql_ad::Dual<N>, bool) {
    let clamped_base = if base_recovery.val < 0.0 {
        ql_ad::Dual::from_value(0.0)
    } else if base_recovery.val > 1.0 {
        ql_ad::Dual::from_value(1.0)
    } else {
        base_recovery
    };
    let mut hit_kink = base_recovery.val <= 0.0 || base_recovery.val >= 1.0;
    if !has_credit_support {
        return (clamped_base, hit_kink);
    }
    let uplifted = clamped_base * 0.75 + 0.25;
    let uplifted = if uplifted.val < 0.0 {
        hit_kink = true;
        ql_ad::Dual::from_value(0.0)
    } else if uplifted.val > 1.0 {
        hit_kink = true;
        ql_ad::Dual::from_value(1.0)
    } else {
        if uplifted.val == 0.0 || uplifted.val == 1.0 {
            hit_kink = true;
        }
        uplifted
    };
    let floor = credit_support_recovery.clamp(0.0, 1.0);
    if floor > 0.0 {
        if (floor - uplifted.val).abs() <= 64.0 * f64::EPSILON {
            hit_kink = true;
        }
        if floor > uplifted.val {
            return (ql_ad::Dual::from_value(floor), hit_kink);
        }
    }
    (uplifted, hit_kink)
}

fn principal_after(state: &ConvertibleState, date: Date) -> f64 {
    let schedule = &state.principal_schedule;
    let end = schedule.partition_point(|&(d, _)| d <= date);
    schedule[..end]
        .last()
        .map_or(state.outstanding_principal, |&(_, amount)| amount)
}

fn conversion_eligibility_on(
    spec: &ConvertibleBondSpec,
    state: &ConvertibleState,
    book: &ResolvedEventBook,
    valuation_date: Date,
    date: Date,
) -> ConversionEligibility {
    // Exercise follows payment. A prior election keeps its own delivery date.
    if date < spec.conversion.window_start
        || date > spec.conversion.window_end
        || (date >= valuation_date && principal_after(state, date) == 0.0)
        || (spec
            .conversion
            .mandatory_conversion_date
            .is_some_and(|d| d < date)
            && book.events.iter().take_while(|e| e.date < date).any(|e| {
                e.date >= valuation_date && matches!(e.kind, EventKind::MandatoryConversion)
            }))
    {
        return ConversionEligibility::OutsideWindow;
    }
    if spec.transfer_restrictions.restricted {
        return ConversionEligibility::RestrictedTransfer;
    }
    if spec.conversion.is_suspended(date) {
        return ConversionEligibility::Suspended;
    }
    if spec
        .transfer_restrictions
        .conversion_lockup_until
        .is_some_and(|lockup| date <= lockup)
    {
        return ConversionEligibility::Lockup;
    }
    ConversionEligibility::Available
}

pub fn resolve_contract(
    spec: ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    historical: Option<&CbHistoricalState<'_>>,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    resolve_contract_inner(
        spec,
        calendar,
        valuation_date,
        historical,
        None,
        None,
        true,
        false,
    )
}

pub fn resolve_contract_with_forward_curve(
    spec: ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    historical: Option<&CbHistoricalState<'_>>,
    forward_curve: &ForwardRateCurve,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    resolve_contract_inner(
        spec,
        calendar,
        valuation_date,
        historical,
        Some(forward_curve),
        None,
        true,
        false,
    )
}

/// Resolve a contract with strict checked historical floating-index fixings.
/// Past floating resets (`fixing_date < valuation_date`) are looked up in
/// `historical_fixings` and never silently overwritten by `forward_curve`.
pub fn resolve_contract_with_floating_fixings(
    spec: ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    historical: Option<&CbHistoricalState<'_>>,
    forward_curve: Option<&ForwardRateCurve>,
    historical_fixings: Option<&HistoricalFixingTable>,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    resolve_contract_inner(
        spec,
        calendar,
        valuation_date,
        historical,
        forward_curve,
        historical_fixings,
        false,
        false,
    )
}

/// Resolve a contract while retaining full historical trigger audit entries.
/// Ordinary resolution deliberately omits those heap-owned explanations to
/// keep the numerical state compact; callers that need inspection opt in here.
pub fn resolve_contract_with_audit(
    spec: ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    historical: Option<&CbHistoricalState<'_>>,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    resolve_contract_inner(
        spec,
        calendar,
        valuation_date,
        historical,
        None,
        None,
        true,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_contract_inner(
    spec: ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    historical: Option<&CbHistoricalState<'_>>,
    forward_curve: Option<&ForwardRateCurve>,
    historical_fixings: Option<&HistoricalFixingTable>,
    allow_legacy_past_spot_clamp: bool,
    record_audit: bool,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    let maturity_date =
        calendar.adjust(spec.spec.maturity_date, BusinessDayConvention::Following)?;
    if valuation_date < spec.spec.issue_date || valuation_date > maturity_date {
        return Err(CbContractError::InvalidChronology {
            field: "valuation date".into(),
        }
        .into());
    }
    if !calendar.is_business_day(valuation_date)? {
        return Err(CbContractError::Calendar(
            "valuation date must be a covered trading day".into(),
        )
        .into());
    }
    let mut coupons = if allow_legacy_past_spot_clamp && historical_fixings.is_none() {
        resolve_coupons_with_curve_at(&spec, calendar, valuation_date, forward_curve)?
    } else {
        resolve_coupons_with_fixings_at(
            &spec,
            calendar,
            valuation_date,
            forward_curve,
            historical_fixings,
        )?
    };
    let (mut state, trigger_audit) = match historical {
        Some(input) => replay_historical_with_options(&spec, input, valuation_date, record_audit)?,
        None => (ConvertibleState::initial(&spec), Vec::new()),
    };
    state.in_call_waiver = spec.spec.issuer_calls.iter().any(|call| {
        call.call_waivers
            .iter()
            .any(|window| valuation_date >= window.start_date && valuation_date <= window.end_date)
    });
    state.principal_schedule =
        future_principal_schedule(&spec, calendar, valuation_date, state.outstanding_principal)?;
    let principal_before = |date: Date| principal_after(&state, date.add_days(-1));
    // Exercise follows cashflows. A fully paid balance has no remaining call or put.
    let exercise_price_on = |date, quote, clean| {
        let principal = principal_after(&state, date);
        if principal == 0.0 {
            return None;
        }
        let dirty = if clean {
            quote + exercise_accrued_amount(&coupons, date, spec.spec.face_per_unit)
        } else {
            quote
        };
        Some(dirty * (principal / spec.spec.face_per_unit))
    };
    let mut events = Vec::new();
    let mut exercise_schedules = Vec::new();
    for (index, call) in spec.spec.issuer_calls.iter().enumerate() {
        let start_date = call.hard_protection_until.map_or(call.start_date, |date| {
            date.add_days(1).max(call.start_date)
        });
        let dates = window_business_dates(calendar, start_date, call.end_date)?;
        // A triggered window quoted through maturity can only announce
        // while enough later sessions remain to complete notice.
        let decisions = if call.trigger.is_some() && call.end_date == spec.spec.maturity_date {
            dates.len().saturating_sub(call.notice_days as usize)
        } else {
            dates.len()
        };
        for &date in &dates[..decisions] {
            if call_date_is_waived_or_in_cooldown(calendar, call, date)? {
                continue;
            }
            let exercise_date = calendar.advance_business_days(date, call.notice_days)?;
            if exercise_date > spec.spec.maturity_date {
                return Err(CbContractError::InvalidChronology {
                    field: "issuer call notice settlement".into(),
                }
                .into());
            }
            let Some(exercise_price) =
                exercise_price_on(exercise_date, call.price, call.clean_price)
            else {
                continue;
            };
            let source_id = format!("issuer-call-{index}-{}", date.days());
            exercise_schedules.push(ExerciseSchedule {
                kind: ExerciseScheduleKind::IssuerCall,
                source_id: source_id.clone(),
                decision_date: date,
                announcement_date: date,
                exercise_date,
                settlement_date: exercise_date,
                notice_days: call.notice_days,
            });
            events.push(ResolvedEvent {
                date,
                phase: EventPhase::Exercise,
                priority: EventPriority(300),
                kind: EventKind::IssuerCall {
                    price: exercise_price,
                    clean_price: call.clean_price,
                    notice_days: call.notice_days,
                    trigger: call.trigger,
                },
                cash_amount: exercise_price,
                source_id,
            });
        }
    }
    for (index, put) in spec.spec.holder_puts.iter().enumerate() {
        for date in window_business_dates(calendar, put.start_date, put.end_date)? {
            let exercise_date = calendar.advance_business_days(date, put.notice_days)?;
            if exercise_date > spec.spec.maturity_date {
                return Err(CbContractError::InvalidChronology {
                    field: "holder put notice settlement".into(),
                }
                .into());
            }
            let Some(exercise_price) = exercise_price_on(exercise_date, put.price, put.clean_price)
            else {
                continue;
            };
            let source_id = format!("holder-put-{index}-{}", date.days());
            exercise_schedules.push(ExerciseSchedule {
                kind: ExerciseScheduleKind::HolderPut,
                source_id: source_id.clone(),
                decision_date: date,
                announcement_date: date,
                exercise_date,
                settlement_date: exercise_date,
                notice_days: put.notice_days,
            });
            events.push(ResolvedEvent {
                date,
                phase: EventPhase::Exercise,
                priority: EventPriority(320),
                kind: EventKind::HolderPut {
                    price: exercise_price,
                    clean_price: put.clean_price,
                    trigger: put.trigger,
                },
                cash_amount: exercise_price,
                source_id,
            });
        }
    }
    // Exercise accrual above uses full-face coupons; scale each dated cashflow only once.
    for coupon in &mut coupons {
        if let Some(amount) = coupon.amount {
            let principal = principal_before(coupon.payment_date);
            coupon.amount = Some(amount * (principal / spec.spec.face_per_unit));
        }
    }
    for (index, coupon) in coupons.iter().enumerate() {
        if let Some(amount) = coupon.amount {
            events.push(ResolvedEvent {
                date: coupon.payment_date,
                phase: EventPhase::Cashflow,
                priority: EventPriority(100),
                kind: EventKind::Coupon,
                cash_amount: amount,
                source_id: format!("coupon-{index}"),
            });
        }
    }
    // Same-day amortization pays separately. Only the residual receives the redemption quote.
    let redemption_cash = maturity_redemption_cash(
        &spec.spec,
        &coupons,
        principal_after(&state, maturity_date),
        |_| 1.0,
    );
    events.push(ResolvedEvent {
        date: maturity_date,
        phase: EventPhase::Cashflow,
        priority: MATURITY_REDEMPTION_PRIORITY,
        kind: EventKind::Redemption,
        cash_amount: redemption_cash,
        source_id: "redemption".into(),
    });
    if let Some(date) = spec.spec.conversion.mandatory_conversion_date {
        events.push(ResolvedEvent {
            date: calendar.adjust(date, BusinessDayConvention::Following)?,
            phase: EventPhase::Exercise,
            priority: EventPriority(250),
            kind: EventKind::MandatoryConversion,
            cash_amount: 0.0,
            source_id: "mandatory-conversion".into(),
        });
    }
    for (index, reset) in spec.spec.resets.iter().enumerate() {
        let date = calendar.adjust(reset.effective_date, BusinessDayConvention::Following)?;
        let reset_price = reset.adjusted_conversion_price_with_reference(
            state.conversion_price,
            spec.spec.conversion.initial_price,
        );
        events.push(ResolvedEvent {
            date,
            phase: EventPhase::PreCashflow,
            priority: EventPriority(50),
            kind: EventKind::Reset {
                price: reset_price,
                lower_bound: reset.lower_bound,
                upper_bound: reset.upper_bound,
                trigger: reset.trigger,
            },
            cash_amount: 0.0,
            source_id: if reset.source_id.is_empty() {
                format!("reset-{index}")
            } else {
                reset.source_id.clone()
            },
        });
    }
    if let Some(make_whole) = &spec.spec.make_whole {
        events.push(ResolvedEvent {
            date: calendar.adjust(make_whole.effective_date, BusinessDayConvention::Following)?,
            phase: EventPhase::PostExercise,
            priority: EventPriority(500),
            kind: EventKind::MakeWhole,
            cash_amount: 0.0,
            source_id: make_whole.source_id.clone(),
        });
    }
    if let Some(default_date) = spec.spec.default_terms.default_date {
        let date = calendar.adjust(default_date, BusinessDayConvention::Following)?;
        let principal_at_default = principal_after(&state, date);
        events.push(ResolvedEvent {
            date,
            phase: EventPhase::Exercise,
            priority: EventPriority(250),
            kind: EventKind::Default,
            cash_amount: principal_at_default * spec.spec.default_terms.recovery_rate,
            source_id: "default".into(),
        });
    }
    let mut corporate_actions = spec.spec.corporate_actions.iter().collect::<Vec<_>>();
    if let Some(hist) = historical {
        for action in hist.corporate_actions {
            if matches!(action, CorporateAction::PartialRedemption { .. })
                && action.date() <= valuation_date
                && !corporate_actions.contains(&action)
            {
                corporate_actions.push(action);
            }
        }
    }
    corporate_actions.sort_by(|left, right| {
        left.date()
            .cmp(&right.date())
            .then(left.canonical_rank().cmp(&right.canonical_rank()))
            .then(left.source_id().cmp(right.source_id()))
    });
    for action in corporate_actions {
        let date = if matches!(action, CorporateAction::PartialRedemption { .. })
            && action.date() <= valuation_date
        {
            action.date()
        } else {
            calendar.adjust(action.date(), BusinessDayConvention::Following)?
        };
        let (phase, priority, cash_amount, kind) = match action {
            CorporateAction::PartialRedemption { .. } if action.date() <= valuation_date => (
                EventPhase::Cashflow,
                EventPriority(120),
                0.0,
                EventKind::CorporateAction(action.clone()),
            ),
            CorporateAction::PartialRedemption { fraction, .. } => (
                EventPhase::Cashflow,
                EventPriority(120),
                principal_before(date) * *fraction,
                EventKind::Redemption,
            ),
            CorporateAction::Dividend {
                amount_per_share, ..
            } => (
                EventPhase::PreCashflow,
                EventPriority(20),
                *amount_per_share,
                EventKind::Dividend,
            ),
            CorporateAction::EquityDistribution { .. } => (
                EventPhase::PreCashflow,
                EventPriority(20),
                0.0,
                EventKind::CorporateAction(action.clone()),
            ),
            _ => (
                EventPhase::PreCashflow,
                EventPriority(30),
                0.0,
                EventKind::CorporateAction(action.clone()),
            ),
        };
        events.push(ResolvedEvent {
            date,
            phase,
            priority,
            kind,
            cash_amount,
            source_id: action.source_id().to_owned(),
        });
    }
    ResolvedEvent::sort(&mut events);
    let mut prevailing_price = state.conversion_price;
    let mut prevailing_ratio = state.conversion_ratio;
    for event in events
        .iter_mut()
        .filter(|event| event.date > valuation_date)
    {
        let reset_index = matches!(event.kind, EventKind::Reset { .. })
            .then(|| reset_rule_index(&spec, calendar, event))
            .flatten();
        match &mut event.kind {
            EventKind::CorporateAction(action) => apply_corporate_action_terms(
                &spec,
                &mut prevailing_price,
                &mut prevailing_ratio,
                action,
            ),
            EventKind::Dividend => crate::state::apply_dividend_terms(
                &spec,
                &mut prevailing_price,
                &mut prevailing_ratio,
                event.cash_amount,
                None,
            ),
            EventKind::Reset { price, trigger, .. } => {
                if let Some(index) = reset_index {
                    *price = crate::state::reset_conversion_price(
                        &spec,
                        &spec.spec.resets[index],
                        prevailing_price,
                    );
                }
                if trigger.is_none() {
                    prevailing_ratio *= prevailing_price / *price;
                    prevailing_price = *price;
                }
            }
            _ => {}
        }
    }
    let event_book = ResolvedEventBook::from_ordered(events, ExerciseConflictPolicy::default())?;
    state.event_version = event_book.version.clone();
    let event_dates = event_book.mandatory_times(valuation_date);
    let day_counter = DayCounter::Act365Fixed;
    let times = event_dates
        .iter()
        .map(|date| {
            day_counter
                .year_fraction(valuation_date, *date, None, None)
                .max(0.0)
        })
        .collect::<Vec<_>>();
    let mut event_indices = Vec::with_capacity(event_dates.len());
    for date in &event_dates {
        let start = event_book
            .events
            .partition_point(|event| event.date < *date);
        let end = event_book
            .events
            .partition_point(|event| event.date <= *date);
        event_indices.push(ResolvedEventIndex {
            date: *date,
            start,
            end,
        });
    }
    let event_grid = ResolvedEventGrid {
        times,
        dates: event_dates,
        indices: event_indices.clone(),
    };
    let payment_dates = coupons
        .iter()
        .map(|coupon| coupon.payment_date)
        .collect::<Vec<_>>();
    let payment_times = payment_dates
        .iter()
        .map(|date| {
            day_counter
                .year_fraction(valuation_date, *date, None, None)
                .max(0.0)
        })
        .collect::<Vec<_>>();
    let coupon_amounts = coupons
        .iter()
        .map(|coupon| coupon.amount.unwrap_or(0.0))
        .collect::<Vec<_>>();
    let outstanding_principal = payment_dates
        .iter()
        .map(|&date| principal_after(&state, date))
        .collect();
    let conversion_available = event_grid
        .dates
        .iter()
        .map(|date| {
            matches!(
                conversion_eligibility_on(&spec.spec, &state, &event_book, valuation_date, *date),
                ConversionEligibility::Available
            )
        })
        .collect::<Vec<_>>();
    let mut capability_status = Vec::new();
    if !matches!(spec.spec.instrument_class, InstrumentClass::PublicOffering) {
        capability_status.push("unsupported-instrument-class".into());
    }
    if spec.spec.make_whole.is_some() {
        capability_status.push("make-whole-event-transform-required".into());
    }
    if spec.spec.transfer_restrictions.restricted {
        capability_status.push("conversion-restricted-transfer".into());
    }
    if spec
        .spec
        .resets
        .iter()
        .any(|reset| reset.floor_ratio.is_some())
    {
        capability_status.push("reset-floor-ratio-applied".into());
    }
    if spec.spec.resets.iter().any(|reset| reset.trigger.is_some()) {
        capability_status.push("historical-reset-trigger-mode".into());
    }
    if spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.trigger.is_some())
        && historical.is_none()
    {
        capability_status.push("future-soft-call-state-mode-required".into());
    }
    if spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.notice_days > 0)
    {
        capability_status.push("issuer-call-notice-period-approximation".into());
    }
    if spec.spec.issuer_calls.iter().any(|call| call.clean_price)
        || spec.spec.holder_puts.iter().any(|put| put.clean_price)
    {
        capability_status.push("clean-exercise-price-accrual-approximation".into());
    }
    Ok(ResolvedConvertibleBond {
        spec,
        calendar: calendar.clone(),
        valuation_date,
        future_exchange_dates: window_business_dates(
            calendar,
            valuation_date.add_days(1),
            maturity_date,
        )?,
        payment_dates,
        payment_times,
        coupon_amounts,
        outstanding_principal,
        conversion_available,
        coupons,
        event_book,
        event_indices,
        event_grid,
        exercise_schedules,
        state,
        trigger_audit,
        capability_status,
    })
}

pub(crate) fn reset_rule_index(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    event: &ResolvedEvent,
) -> Option<usize> {
    spec.spec
        .resets
        .iter()
        .enumerate()
        .find_map(|(index, reset)| {
            let source_matches = if reset.source_id.is_empty() {
                event.source_id == format!("reset-{index}")
            } else {
                event.source_id == reset.source_id
            };
            (source_matches
                && calendar
                    .adjust(reset.effective_date, BusinessDayConvention::Following)
                    .ok()
                    == Some(event.date))
            .then_some(index)
        })
}

fn window_business_dates(
    calendar: &ChinaExchangeCalendar,
    start: Date,
    end: Date,
) -> Result<Vec<Date>, CbContractError> {
    if start > end {
        return Ok(Vec::new());
    }
    let mut dates = Vec::new();
    let mut date = start;
    while date <= end {
        if calendar.is_business_day(date)? {
            dates.push(date);
        }
        date = date.add_days(1);
    }
    if dates.is_empty() {
        // Preserve Following semantics for a window wholly on a holiday or
        // weekend, while still rejecting a date that falls outside the
        // calendar's covered range.
        let adjusted = calendar.adjust(start, BusinessDayConvention::Following)?;
        if adjusted <= end {
            dates.push(adjusted);
        }
    }
    Ok(dates)
}

fn call_date_is_waived_or_in_cooldown(
    calendar: &ChinaExchangeCalendar,
    call: &IssuerCallWindow,
    date: Date,
) -> Result<bool, CbContractError> {
    for waiver in &call.call_waivers {
        if date >= waiver.start_date && date <= waiver.end_date {
            return Ok(true);
        }
        let Some(trigger) = call.trigger.as_ref() else {
            continue;
        };
        if trigger.required_days <= 1 || date <= waiver.end_date {
            continue;
        }
        // Today's session is eligible. Count prior sessions since the waiver
        // without looking ahead past the calendar or narrowing required_days.
        let first_after = waiver.end_date.add_days(1);
        if first_after < calendar.version.valid_from {
            continue;
        }
        if calendar.business_days_between(first_after, date)? < trigger.required_days - 1 {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn maturity_redemption_cash(
    spec: &ConvertibleBondSpec,
    coupons: &[ResolvedCoupon],
    principal: f64,
    coupon_scale: impl Fn(Date) -> f64,
) -> f64 {
    // Keep an included coupon on its own payment date and deduct it from the quote.
    let included_coupon = if spec.final_coupon_included_in_redemption {
        coupons
            .iter()
            .filter(|coupon| coupon.accrual_end == spec.maturity_date)
            .max_by_key(|coupon| coupon.payment_date)
            .and_then(|coupon| {
                coupon
                    .amount
                    .map(|amount| amount * coupon_scale(coupon.payment_date))
            })
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let gross = principal * spec.maturity_redemption_pct;
    let redemption = if gross.is_finite() {
        gross / 100.0
    } else {
        principal * (spec.maturity_redemption_pct / 100.0)
    };
    (redemption - included_coupon).max(0.0)
}

fn future_principal_schedule(
    spec: &ValidatedContractSpec,
    calendar: &ChinaExchangeCalendar,
    valuation_date: Date,
    mut principal: f64,
) -> Result<Vec<(Date, f64)>, CbContractError> {
    let mut actions = spec
        .spec
        .corporate_actions
        .iter()
        .filter_map(|action| match action {
            CorporateAction::PartialRedemption { fraction, .. } => Some((action, *fraction)),
            _ => None,
        })
        .map(|(action, fraction)| {
            calendar
                .adjust(action.date(), BusinessDayConvention::Following)
                .map(|date| (date, fraction))
        })
        .collect::<Result<Vec<_>, _>>()?;
    actions.retain(|(date, _)| *date > valuation_date);
    actions.sort_by_key(|(date, _)| *date);
    if actions.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(CbContractError::UnsupportedClause(
            "multiple partial redemptions on one adjusted date have ambiguous cash/principal semantics".into(),
        ));
    }
    for (_, fraction) in &mut actions {
        principal *= 1.0 - *fraction;
        *fraction = principal;
    }
    Ok(actions)
}

pub(crate) fn adjusted_equity_terms(
    spec: &crate::contract::ValidatedContractSpec,
    mut conversion_price: f64,
    ratio: f64,
    spot: f64,
    action: &CorporateAction,
) -> (f64, f64) {
    let mut adjusted_ratio = ratio;
    apply_corporate_action_terms_with_spot(
        spec,
        &mut conversion_price,
        &mut adjusted_ratio,
        action,
        Some(spot),
    );
    (corporate_action_spot(spot, action), adjusted_ratio)
}

// (S + k A - D)/(1 + n + k), shared by the ex-rights spot and strike.
pub(crate) fn ex_rights_level<T: Real>(
    spot: T,
    bonus: f64,
    issued: f64,
    price: f64,
    dividend: f64,
) -> T {
    let denominator = 1.0 + bonus + issued;
    let numerator = spot + issued * price - dividend;
    if numerator.val().is_finite() && denominator.is_finite() {
        return numerator / denominator;
    }
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    let units = wide(1.0) + wide(bonus) + wide(issued);
    T::sum_products(&[
        (wide(1.0) / units, [spot]),
        ((wide(issued) * price - wide(dividend)) / units, [T::one()]),
    ])
}

pub(crate) fn corporate_action_spot<T: Real>(spot: T, action: &CorporateAction) -> T {
    match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } => T::zero().max_val(spot - *amount_per_share),
        CorporateAction::EquityDistribution {
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            ..
        } if *bonus_share_rate >= 0.0 && *new_share_rate >= 0.0 => {
            T::zero().max_val(ex_rights_level(
                spot,
                *bonus_share_rate,
                *new_share_rate,
                *new_share_price,
                *cash_dividend_per_share,
            ))
        }
        CorporateAction::RightsIssue {
            subscription_price: price,
            rights_ratio: issued,
            ..
        }
        | CorporateAction::AdditionalIssue {
            issue_price: price,
            additional_ratio: issued,
            ..
        } if *issued >= 0.0 => ex_rights_level(spot, 0.0, *issued, *price, 0.0),
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. }
            if *factor > 0.0 =>
        {
            spot / *factor
        }
        _ => spot,
    }
}

#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum CbResolveError {
    #[error(transparent)]
    State(#[from] crate::state::CbStateError),
}

pub(crate) fn resolved_action(event: &ResolvedEvent) -> Option<CorporateAction> {
    match &event.kind {
        EventKind::Dividend => Some(CorporateAction::Dividend {
            ex_date: event.date,
            amount_per_share: event.cash_amount,
            source_id: event.source_id.clone(),
        }),
        EventKind::CorporateAction(action) => Some(action.clone()),
        _ => None,
    }
}

/// Scalar future terms cannot infer an unknown future cum-dividend reference.
/// Historical adjustments are already included in the resolved state.
pub fn try_conversion_terms_at(
    contract: &ResolvedConvertibleBond,
    date: Option<Date>,
    inclusive: bool,
) -> Result<(f64, f64), CbResolveError> {
    project_conversion_terms(contract, date, inclusive, true)
}

pub(crate) fn conversion_terms_at(
    contract: &ResolvedConvertibleBond,
    date: Option<ql_time::Date>,
    inclusive: bool,
) -> (f64, f64) {
    project_conversion_terms(contract, date, inclusive, false)
        .expect("legacy conversion projection is infallible")
}

fn project_conversion_terms(
    contract: &ResolvedConvertibleBond,
    date: Option<Date>,
    inclusive: bool,
    checked: bool,
) -> Result<(f64, f64), CbResolveError> {
    let Some(date) = date.filter(|_| !contract.state.has_no_principal()) else {
        return Ok((
            contract.state.conversion_price,
            contract.state.conversion_ratio,
        ));
    };
    let mut conversion_price = contract.state.conversion_price;
    let face = contract.spec.spec.face_per_unit;
    let mut principal_fraction = contract.state.outstanding_principal / face;
    let mut ratio = contract.state.conversion_ratio / principal_fraction;
    let ratio_multiplier = contract.state.conversion_ratio_multiplier();
    let end_idx = contract
        .event_book
        .events
        .partition_point(|event| event.date <= date);
    for event in &contract.event_book.events[..end_idx] {
        let included = event.date > contract.valuation_date
            && (event.date < date || (inclusive && event.date == date));
        if !included {
            continue;
        }
        if checked && let Some(action) = resolved_action(event) {
            crate::state::try_apply_corporate_action_to_terms(
                &contract.spec,
                &mut conversion_price,
                &mut ratio,
                &action,
                None,
            )?;
            continue;
        }
        match &event.kind {
            EventKind::Redemption => {
                if let Some(fraction) = contract.partial_redemption_fraction(event) {
                    principal_fraction *= 1.0 - fraction;
                }
            }

            EventKind::CorporateAction(action) => {
                apply_corporate_action_terms(
                    &contract.spec,
                    &mut conversion_price,
                    &mut ratio,
                    action,
                );
            }
            EventKind::Dividend => crate::state::apply_dividend_terms(
                &contract.spec,
                &mut conversion_price,
                &mut ratio,
                event.cash_amount,
                None,
            ),
            EventKind::Reset { price, trigger, .. }
                if *price > 0.0
                    && (trigger.is_none()
                        || frozen_clause_active(contract, event).unwrap_or(false)) =>
            {
                conversion_price = conversion_price.min(*price);
                ratio = ratio_multiplier * (face / conversion_price);
            }
            _ => {}
        }
    }
    let terms = (conversion_price, ratio * principal_fraction);
    if checked && (!terms.0.is_finite() || !terms.1.is_finite() || terms.0 <= 0. || terms.1 < 0.) {
        return Err(crate::state::CbStateError::InvalidTerms { date }.into());
    }
    Ok(terms)
}

/// Preserve nominal quotient provenance; a separately quoted ratio remains a
/// multiplier. All entitlement factors are reduced before the single flooring.
pub(crate) fn conversion_entitlement(
    c: &ResolvedConvertibleBond,
    date: ql_time::Date,
    units: f64,
    strike: f64,
) -> Result<(f64, f64), CbPricingError> {
    use crate::state::{decimal_ratio, fractional_entitlement, whole_share_entitlement};
    let error = || CbPricingError::ResourceLimit("exact conversion entitlement arithmetic".into());
    let spec = &c.spec.spec;
    let nominal =
        spec.conversion.initial_ratio == spec.face_per_unit / spec.conversion.initial_price;
    let history = c.principal_history();
    let principal = if history.is_empty() {
        c.state.outstanding_principal
    } else {
        spec.face_per_unit
    };
    // Replay contractual decimals before the single downward rounding.
    let future = c
        .event_book
        .events
        .iter()
        .take_while(|e| e.date <= date)
        .filter(|e| e.date > c.valuation_date && matches!(e.kind, EventKind::Redemption))
        .filter_map(|e| c.partial_redemption_fraction(e));
    let mut redemptions = history.into_iter().map(|(_, f)| f).chain(future).peekable();
    let extra = c.elective_make_whole_ratio(date)?;
    let (shares, cash) = if nominal && redemptions.peek().is_none() && extra == 0. {
        whole_share_entitlement(units, principal, strike)
    } else {
        let mut ns = Vec::new();
        let mut ds = Vec::new();
        let mut factor = |x: f64, inverse: bool| -> Result<(), CbPricingError> {
            let (n, d) = decimal_ratio(x).ok_or_else(error)?;
            ns.push(if inverse { d } else { n });
            ds.push(if inverse { n } else { d });
            Ok(())
        };
        factor(units, false)?;
        if nominal {
            factor(principal, false)?;
        } else {
            factor(spec.conversion.initial_ratio, false)?;
            factor(spec.conversion.initial_price, false)?;
            if principal != spec.face_per_unit {
                factor(principal, false)?;
                factor(spec.face_per_unit, true)?;
            }
        }
        for f in redemptions {
            let (n, d) = decimal_ratio(f).ok_or_else(error)?;
            ns.push(d.checked_sub(n).ok_or_else(error)?);
            ds.push(d);
        }
        fractional_entitlement(&ns, &ds, strike, (extra > 0.).then_some((units, extra)))
    }
    .ok_or_else(error)?;
    if shares >= 1u64 << 53 {
        return Err(error());
    }
    Ok((shares as f64, cash))
}

pub(crate) fn is_common_due_cash(
    contract: &ResolvedConvertibleBond,
    event: &ResolvedEvent,
) -> bool {
    matches!(event.kind, EventKind::Coupon)
        || (matches!(event.kind, EventKind::Redemption)
            && contract.partial_redemption_fraction(event).is_some())
}
pub(crate) fn common_due_cash(contract: &ResolvedConvertibleBond, events: &[ResolvedEvent]) -> f64 {
    events
        .iter()
        .filter(|e| is_common_due_cash(contract, e))
        .map(|e| e.cash_amount)
        .sum()
}

pub(crate) fn final_redemption_cash(
    contract: &ResolvedConvertibleBond,
    events: &[ResolvedEvent],
) -> f64 {
    events
        .iter()
        .filter(|e| {
            matches!(e.kind, EventKind::Redemption)
                && contract.partial_redemption_fraction(e).is_none()
        })
        .map(|e| e.cash_amount)
        .sum()
}

// Compare conversion against the residual redemption itself. Subtracting
// a common coupon or amortization from total cash can break an exact tie.
pub(crate) fn terminal_redemption(contract: &ResolvedConvertibleBond, date: Option<Date>) -> f64 {
    let Some(date) = date else {
        return contract.state.outstanding_principal;
    };
    let events = contract.live_events_on(date);
    if events
        .iter()
        .any(|e| matches!(e.kind, EventKind::Coupon | EventKind::Redemption))
    {
        final_redemption_cash(contract, events)
    } else {
        contract
            .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0)
    }
}

pub(crate) fn default_cash_recovery_fraction(contract: &ResolvedConvertibleBond) -> f64 {
    f64::from(matches!(
        contract.spec.spec.default_terms.policy,
        crate::contract::DefaultResolutionPolicy::BondRecovery
            | crate::contract::DefaultResolutionPolicy::CashSettlement
    ))
}

pub(crate) fn default_settlement(
    contract: &ResolvedConvertibleBond,
    date: Date,
    recovery_cash: f64,
) -> f64 {
    // The resolved recovery is already on the post-amortization balance.
    let amortization = contract
        .events_on(date)
        .iter()
        .filter(|e| contract.partial_redemption_fraction(e).is_some())
        .map(|e| e.cash_amount)
        .sum::<f64>();
    amortization + default_recovery_with_coupon(contract, date, recovery_cash)
}

pub(crate) fn default_recovery_with_coupon(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
    recovery_cash: f64,
) -> f64 {
    let recovery_cash = recovery_cash * default_cash_recovery_fraction(contract);
    let accrued_coupon = if contract.spec.spec.default_terms.accrued_coupon {
        contract
            .events_on(date)
            .iter()
            .filter_map(|event| match event.kind {
                EventKind::Coupon => Some(event.cash_amount),
                _ => None,
            })
            .sum()
    } else {
        0.0
    };
    (recovery_cash + accrued_coupon).max(0.0)
}

pub(crate) fn trigger_is_active(
    trigger: Option<&crate::contract::TriggerRule>,
    event: &ResolvedEvent,
    contract: &ResolvedConvertibleBond,
    spot: f64,
    current_conversion_price: f64,
    mode: FutureTriggerMode,
) -> Result<bool, CbPricingError> {
    let Some(rule) = trigger else { return Ok(true) };
    match mode {
        FutureTriggerMode::FrozenTriggerStatus => frozen_clause_active(contract, event),
        FutureTriggerMode::ImpliedBarrierApproximation | FutureTriggerMode::ExactDiscreteState => {
            Ok(rule.qualifies(spot, current_conversion_price))
        }
        FutureTriggerMode::UnsupportedClause => Ok(false),
    }
}

pub(crate) fn to_rolling_window_trigger(
    rule: &crate::contract::TriggerRule,
) -> ql_instruments::RollingWindowTrigger {
    let direction = match rule.direction {
        crate::contract::TriggerDirection::AtLeast | crate::contract::TriggerDirection::Greater => {
            ql_instruments::TriggerDirection::AtOrAbove
        }
        crate::contract::TriggerDirection::AtMost | crate::contract::TriggerDirection::Less => {
            ql_instruments::TriggerDirection::AtOrBelow
        }
    };
    ql_instruments::RollingWindowTrigger::new(
        rule.window_days,
        rule.required_days,
        rule.threshold,
        direction,
    )
}

/// Stable clause ownership, distinct from filtered historical-counter slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClauseOwner {
    Call(usize),
    Reset(usize),
    Put(usize),
}

pub(crate) fn clause_owner(
    contract: &ResolvedConvertibleBond,
    event: &ResolvedEvent,
) -> Result<ClauseOwner, CbPricingError> {
    let index = |prefix: &str| {
        event
            .source_id
            .strip_prefix(prefix)
            .and_then(|s| s.split('-').next())
            .and_then(|s| s.parse::<usize>().ok())
    };
    let owner = match event.kind {
        EventKind::IssuerCall { .. } => index("issuer-call-").map(ClauseOwner::Call),
        EventKind::HolderPut { .. } => index("holder-put-").map(ClauseOwner::Put),
        EventKind::Reset { .. } => {
            reset_rule_index(&contract.spec, &contract.calendar, event).map(ClauseOwner::Reset)
        }
        _ => None,
    };
    owner.ok_or_else(|| CbPricingError::InvalidRequest("missing stable clause owner".into()))
}

fn trigger_index(
    contract: &ResolvedConvertibleBond,
    owner: ClauseOwner,
) -> Result<usize, CbPricingError> {
    let s = &contract.spec.spec;
    let slot = match owner {
        ClauseOwner::Call(i) if s.issuer_calls.get(i).is_some_and(|x| x.trigger.is_some()) => Some(
            s.issuer_calls[..i]
                .iter()
                .filter(|x| x.trigger.is_some())
                .count(),
        ),
        ClauseOwner::Reset(i) if s.resets.get(i).is_some_and(|x| x.trigger.is_some()) => {
            Some(s.resets[..i].iter().filter(|x| x.trigger.is_some()).count())
        }
        ClauseOwner::Put(i) if s.holder_puts.get(i).is_some_and(|x| x.trigger.is_some()) => Some(
            s.holder_puts[..i]
                .iter()
                .filter(|x| x.trigger.is_some())
                .count(),
        ),
        _ => None,
    };
    slot.ok_or_else(|| CbPricingError::InvalidRequest("invalid triggered clause owner".into()))
}

pub(crate) fn clause_counter_slot(
    contract: &ResolvedConvertibleBond,
    owner: ClauseOwner,
) -> Result<usize, CbPricingError> {
    let index = trigger_index(contract, owner)?;
    if matches!(owner, ClauseOwner::Call(_)) {
        return Ok(index);
    }
    let spec = &contract.spec.spec;
    let calls = spec
        .issuer_calls
        .iter()
        .filter(|x| x.trigger.is_some())
        .count();
    let resets = if matches!(owner, ClauseOwner::Put(_)) {
        spec.resets.iter().filter(|x| x.trigger.is_some()).count()
    } else {
        0
    };
    Ok(calls + resets + index)
}

/// Stable coordinate order used by rolling calibration: triggered calls first,
/// then puts, then resets.  Inactive clauses do not consume a coordinate.
pub(crate) fn clause_owner_for_trigger_slot(
    contract: &ResolvedConvertibleBond,
    slot: usize,
) -> Result<ClauseOwner, CbPricingError> {
    let mut seen = 0usize;
    for (index, call) in contract.spec.spec.issuer_calls.iter().enumerate() {
        if call.trigger.is_some() {
            if seen == slot {
                return Ok(ClauseOwner::Call(index));
            }
            seen += 1;
        }
    }
    for (index, put) in contract.spec.spec.holder_puts.iter().enumerate() {
        if put.trigger.is_some() {
            if seen == slot {
                return Ok(ClauseOwner::Put(index));
            }
            seen += 1;
        }
    }
    for (index, reset) in contract.spec.spec.resets.iter().enumerate() {
        if reset.trigger.is_some() {
            if seen == slot {
                return Ok(ClauseOwner::Reset(index));
            }
            seen += 1;
        }
    }
    Err(CbPricingError::InvalidRequest(
        "owner threshold slot out of range".into(),
    ))
}

// An entirely absent historical tape is the explicit empty seed. A partial
// owner tape is malformed, not a license to borrow another clause's history.
pub(crate) fn owning_counter(
    contract: &ResolvedConvertibleBond,
    slot: usize,
) -> Result<Option<&crate::state::TriggerCounterState>, CbPricingError> {
    if contract.state.trigger_counters.is_empty() {
        return Ok(None);
    }
    contract
        .state
        .trigger_counters
        .get(slot)
        .map(Some)
        .ok_or_else(|| CbPricingError::InvalidRequest("missing owning trigger history".into()))
}

pub(crate) fn validate_clause_owners(
    contract: &ResolvedConvertibleBond,
) -> Result<(), CbPricingError> {
    for event in &contract.event_book.events {
        let trigger = match &event.kind {
            EventKind::IssuerCall { trigger, .. }
            | EventKind::HolderPut { trigger, .. }
            | EventKind::Reset { trigger, .. } => trigger,
            _ => continue,
        };
        if trigger.is_some() {
            let owner = clause_owner(contract, event)?;
            owning_counter(contract, clause_counter_slot(contract, owner)?)?;
        }
    }
    Ok(())
}
pub(crate) fn frozen_clause_active(
    contract: &ResolvedConvertibleBond,
    event: &ResolvedEvent,
) -> Result<bool, CbPricingError> {
    let owner = clause_owner(contract, event)?;
    let counter = owning_counter(contract, clause_counter_slot(contract, owner)?)?;
    Ok(counter.map_or_else(
        || match owner {
            ClauseOwner::Call(_) => contract.state.soft_call_active,
            ClauseOwner::Reset(_) => contract.state.reset_active,
            ClauseOwner::Put(_) => contract.state.conditional_put_active,
        },
        |c| c.active,
    ))
}

/// Scalar independent-hit approximation, using only the owning clause's history.
pub(crate) fn trigger_observation_progress(
    contract: &ResolvedConvertibleBond,
    owner: ClauseOwner,
    rule: &crate::contract::TriggerRule,
    date: Date,
) -> Result<(usize, bool), CbPricingError> {
    clause_counter_slot(contract, owner)?;
    let spec = &contract.spec.spec;
    let mut start = contract.valuation_date.add_days(1);
    let mut reset_seed = false;
    match owner {
        ClauseOwner::Call(i) => {
            let call = &spec.issuer_calls[i];
            start = start.max(
                call.hard_protection_until
                    .map_or(call.start_date, |end| call.start_date.max(end.add_days(1))),
            );
            if let Some(end) = call
                .call_waivers
                .iter()
                .filter(|w| w.start_date <= date)
                .map(|w| w.end_date)
                .max()
            {
                start = start.max(end.add_days(1));
                reset_seed = end >= contract.valuation_date;
            }
        }
        ClauseOwner::Put(i) => start = start.max(spec.holder_puts[i].start_date),
        ClauseOwner::Reset(_) => {}
    }
    let first = contract
        .future_exchange_dates
        .partition_point(|day| *day < start);
    let end = contract
        .future_exchange_dates
        .partition_point(|day| *day <= date);
    Ok((end.saturating_sub(first).min(rule.window_days), reset_seed))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trigger_event_probability_for_event<T: Real>(
    trigger: Option<&crate::contract::TriggerRule>,
    event: &ResolvedEvent,
    contract: &ResolvedConvertibleBond,
    date: Date,
    spot: T,
    current_conversion_price: f64,
    carry_rate: T,
    sigma: T,
    mode: FutureTriggerMode,
    max_trigger_states: usize,
) -> Result<T, CbPricingError> {
    let Some(rule) = trigger else {
        return Ok(T::one());
    };
    let flag = |active| if active { T::one() } else { T::zero() };
    if mode != FutureTriggerMode::ExactDiscreteState {
        return trigger_is_active(
            trigger,
            event,
            contract,
            spot.val(),
            current_conversion_price,
            mode,
        )
        .map(flag);
    }
    let owner = clause_owner(contract, event)?;
    let counter = owning_counter(contract, clause_counter_slot(contract, owner)?)?;
    let space = TriggerStateSpace::new(*rule, max_trigger_states)
        .map_err(|e| CbPricingError::ResourceLimit(format!("trigger state space: {e}")))?;
    let (elapsed, reset_seed) = trigger_observation_progress(contract, owner, rule, date)?;
    let state = if reset_seed {
        0
    } else {
        space.seed_state(counter)
    };
    if elapsed == 0 {
        return Ok(flag(space.active(state)));
    }
    let kept = ((state << elapsed) & (space.state_count - 1)).count_ones() as usize;
    let needed = rule.required_days.saturating_sub(kept);
    if needed > elapsed {
        return Ok(T::zero());
    }
    if needed == 0 {
        return Ok(T::one());
    }
    // A deterministic observed close follows the legal strict/inclusive tie.
    // Every positive diffusion uses the continuous daily hit law.
    if sigma.val() <= 0.0 {
        return Ok(flag(rule.qualifies(spot.val(), current_conversion_price)));
    }
    let probability = to_rolling_window_trigger(rule).step_qualifying_probability(
        spot,
        T::from_f64(current_conversion_price),
        sigma,
        carry_rate,
        T::zero(),
        1.0 / 252.0,
    );
    // The checked bit-mask space bounds elapsed, including in the AD kernel.
    let mut dp = [T::zero(); TriggerStateSpace::MAX_WINDOW_DAYS + 1];
    dp[0] = T::one();
    for step in 0..elapsed {
        for k in (0..=step).rev() {
            let mass = dp[k];
            dp[k + 1] += mass * probability;
            dp[k] = mass * (T::one() - probability);
        }
    }
    let active = dp[needed..=elapsed]
        .iter()
        .fold(T::zero(), |sum, &p| sum + p);
    Ok(if active.val() > 1.0 { T::one() } else { active })
}

/// Apply dilution only at payoff boundaries; contractual prices and trigger
/// thresholds must continue to use the undiluted conversion terms.
#[inline]
pub(crate) fn diluted_conversion_ratio(ratio: f64, dilution: Option<&DilutionTerms>) -> f64 {
    match dilution {
        Some(terms) => terms.retained(ratio, ratio),
        None => ratio,
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExerciseNotice {
    pub days: u32,
    conversion: u32,
    extra: f64,
    exchange_cash: f64,
    live_recovery: Option<f64>,
}

/// A resolved right with the index of its same-kind trigger history.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScheduledExercise {
    pub price: f64,
    pub notice: ExerciseNotice,
    pub trigger: Option<usize>,
}

/// Market state and the voluntary conversion package at an exercise close.
/// The ratio already includes dilution. An absent ratio means no conversion.
#[derive(Clone, Copy)]
pub(crate) struct ExerciseNode<T> {
    pub spot: T,
    pub rate: T,
    pub borrow: T,
    pub hazard: T,
    pub sigma: T,
    pub ratio: Option<f64>,
    /// Shares before any award or dilution at the later exchange.
    pub base_ratio: f64,
    pub dilution: Option<DilutionTerms>,
    pub accrued: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct CallSettlement<T> {
    pub ceiling: T,
    pub action: StoppingAction,
    cash: Option<T>,
}

impl<T: Real> CallSettlement<T> {
    /// Cash-bearing exchanges split the two possible payments at the
    /// election. Plain notices retain the existing capped-debt convention.
    pub fn cash_component(self, value: T, bond: T) -> T {
        if value.val() < self.ceiling.val() {
            bond
        } else {
            self.cash.unwrap_or_else(|| bond.min_val(self.ceiling))
        }
    }
}

pub(crate) struct ExerciseResult<T> {
    pub value: T,
    pub debt: T,
    pub stop: Option<(StoppingAction, f64)>,
    pub residual: f64,
}

impl<T: Real> ExerciseNode<T> {
    // At the last election the holder can exchange the residual cash claim.
    // The two clocks can differ when conversion closes before payment.
    fn notice_value(self, price: f64, notice: ExerciseNotice, pv: T) -> (T, Option<T>) {
        let shares =
            diluted_conversion_ratio(self.base_ratio + notice.extra, self.dilution.as_ref());
        if notice.conversion == 0 || shares <= 0. {
            return (pv, None);
        }
        let t = T::from_f64(f64::from(notice.conversion) / 252.);
        let sigma = self.sigma.max_val(T::zero());
        if notice.exchange_cash == 0. {
            let strike = effective_put_floor_with_notice(
                price,
                notice.days - notice.conversion,
                self.rate,
                self.hazard,
            );
            let option = ql_vol::black_scholes_price(
                self.spot,
                strike / shares,
                sigma,
                t,
                self.rate,
                self.borrow,
                true,
            );
            return (pv + option * shares, None);
        }
        // Value the two defaultable cash alternatives in the same units.
        // On election only the excess of redemption over interest is lost.
        let accrued = effective_put_floor_with_notice(
            notice.exchange_cash,
            notice.conversion,
            self.rate,
            self.hazard,
        );
        let stock = self.spot * shares * (-self.borrow * t).exp();
        let strike = pv - accrued;
        if strike.val() <= 0. {
            return (accrued + stock, Some(accrued));
        }
        let option = ql_vol::black76_undiscounted(stock, strike, sigma, t, true);
        let residual = ql_vol::black76_digital_with_difference(
            stock,
            strike,
            stock - strike,
            sigma * t.sqrt(),
            strike,
            false,
        );
        (pv + option, Some(accrued + residual))
    }

    pub fn call(self, call_price: f64, notice: ExerciseNotice) -> CallSettlement<T> {
        let call_price = if self.ratio.is_some() {
            notice.live_recovery.unwrap_or(call_price)
        } else {
            call_price
        };
        let price = T::from_f64(call_price);
        let ratio = self.ratio.filter(|&r| r > 0. && self.spot.val() > 0.);
        let parity = ratio.map(|r| self.spot * r + self.accrued);
        let immediate = notice.days == 0;
        let (ceiling, deferred_cash) = if immediate {
            (parity.map_or(price, |value| price.max_val(value)), None)
        } else if call_price <= 0. && notice.extra == 0. && notice.exchange_cash == 0. {
            (price, None)
        } else {
            let pv =
                effective_put_floor_with_notice(call_price, notice.days, self.rate, self.hazard);
            if let Some(value) = parity {
                let (later, cash) = self.notice_value(call_price, notice, pv);
                if cash.is_some() && value.val() > later.val() {
                    (value, Some(T::from_f64(self.accrued)))
                } else {
                    (later.max_val(value), cash)
                }
            } else {
                (pv, None)
            }
        };
        let converts =
            parity.is_some_and(|p| p.val() > call_price && p.val() >= ceiling.val() - 1e-12);
        CallSettlement {
            ceiling,
            action: if immediate && converts {
                StoppingAction::Conversion
            } else {
                StoppingAction::IssuerCall
            },
            cash: if deferred_cash.is_some() {
                deferred_cash
            } else if converts {
                Some(T::from_f64(self.accrued))
            } else {
                immediate.then_some(ceiling)
            },
        }
    }

    // The trigger probability weights the exercise branch and its bound.
    // A later senior right may override this branch.
    pub fn exercise(
        self,
        contract: &ResolvedConvertibleBond,
        event: &ResolvedEvent,
        conversion_price: f64,
        (mode, max_states): (FutureTriggerMode, usize),
        (value, bond): (T, T),
        maximum: impl FnOnce(T, T) -> T,
    ) -> Result<ExerciseResult<T>, CbPricingError> {
        let unchanged = ExerciseResult {
            value,
            debt: bond,
            stop: None,
            residual: 0.,
        };
        let (price, trigger, is_call) = match &event.kind {
            EventKind::IssuerCall { price, trigger, .. } => (*price, trigger, true),
            EventKind::HolderPut { price, trigger, .. } => (*price, trigger, false),
            _ => return Ok(unchanged),
        };
        let p = trigger_event_probability_for_event(
            trigger.as_ref(),
            event,
            contract,
            event.date,
            self.spot,
            conversion_price,
            self.rate - self.borrow,
            self.sigma,
            mode,
            max_states,
        )?;
        if p.val() == 0. && !p.has_nonzero_derivative_lanes() {
            return Ok(unchanged);
        }
        let (price, notice) = contract.fixed_notice(event, price, self.ratio.is_some())?;
        let (limit, exercised, cash, stop) = if is_call {
            let call = self.call(price, notice);
            (
                call.ceiling,
                -maximum(-value, -call.ceiling),
                call.cash_component(value, bond),
                (value.val() > call.ceiling.val()).then_some(call.action),
            )
        } else {
            let floor = effective_put_floor_with_notice(price, notice.days, self.rate, self.hazard);
            (
                floor,
                maximum(value, floor),
                put_cash_component(value, bond, floor),
                (value.val() < floor.val()).then_some(StoppingAction::HolderPut),
            )
        };
        let (projected, debt, bound) =
            if mode == FutureTriggerMode::ExactDiscreteState && trigger.is_some() {
                let remainder = T::one() - p;
                (
                    p * exercised + remainder * value,
                    p * cash + remainder * bond,
                    p.val() * limit.val() + remainder.val() * value.val(),
                )
            } else {
                (exercised, cash, limit.val())
            };
        let violation = if is_call {
            projected.val() - bound
        } else {
            bound - projected.val()
        };
        Ok(ExerciseResult {
            value: projected,
            debt,
            stop: stop.map(|action| (action, p.val())),
            residual: violation.max(0.),
        })
    }
}

pub(crate) fn put_cash_component<T: ql_ad::Real>(value: T, bond: T, floor: T) -> T {
    if floor.val() > value.val() {
        floor
    } else {
        bond
    }
}

pub(crate) fn effective_put_floor_with_notice<T: Real>(
    put_price: f64,
    notice_days: u32,
    rf: T,
    hazard: T,
) -> T {
    if notice_days == 0 {
        T::from_f64(put_price)
    } else {
        let tau = f64::from(notice_days) / 252.0;
        (-(rf + hazard.max_val(T::zero())) * tau).exp() * put_price
    }
}

pub(crate) fn recovery_conservation_error(contract: &ResolvedConvertibleBond) -> f64 {
    contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date >= contract.valuation_date)
        .filter_map(|event| match event.kind {
            EventKind::Default => {
                let principal = principal_after(&contract.state, event.date);
                Some(
                    (event.cash_amount
                        - principal * contract.spec.spec.default_terms.recovery_rate)
                        .abs(),
                )
            }
            _ => None,
        })
        .fold(0.0, f64::max)
}

/// Apply one owner-threshold coordinate to both the legal specification and
/// the cached resolved event book.  Matching by [`ClauseOwner`] keeps inactive
/// clauses and source-id ordering from desynchronising the two layers.
pub(crate) fn override_clause_owner_threshold(
    contract: &mut ResolvedConvertibleBond,
    owner: ClauseOwner,
    threshold: f64,
) -> Result<(), CbPricingError> {
    if !threshold.is_finite() {
        return Err(CbPricingError::InvalidInput(
            "nonfinite owner threshold".into(),
        ));
    }
    match owner {
        ClauseOwner::Call(index) => contract
            .spec
            .spec
            .issuer_calls
            .get_mut(index)
            .and_then(|call| call.trigger.as_mut())
            .map(|trigger| trigger.threshold = threshold),
        ClauseOwner::Put(index) => contract
            .spec
            .spec
            .holder_puts
            .get_mut(index)
            .and_then(|put| put.trigger.as_mut())
            .map(|trigger| trigger.threshold = threshold),
        ClauseOwner::Reset(index) => contract
            .spec
            .spec
            .resets
            .get_mut(index)
            .and_then(|reset| reset.trigger.as_mut())
            .map(|trigger| trigger.threshold = threshold),
    }
    .ok_or_else(|| CbPricingError::InvalidRequest("owner threshold is not triggered".into()))?;
    let matching_events: Vec<usize> = contract
        .event_book
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| {
            (clause_owner(contract, event).ok() == Some(owner)).then_some(index)
        })
        .collect();
    let mut matched_event = false;
    for index in matching_events {
        if let Some(event) = contract.event_book.events.get_mut(index) {
            match &mut event.kind {
                EventKind::IssuerCall { trigger, .. }
                | EventKind::HolderPut { trigger, .. }
                | EventKind::Reset { trigger, .. } => {
                    if let Some(rule) = trigger.as_mut() {
                        rule.threshold = threshold;
                        matched_event = true;
                    }
                }
                _ => {}
            }
        }
    }
    if !matched_event {
        return Err(CbPricingError::InvalidRequest(
            "owner threshold has no resolved event".into(),
        ));
    }
    Ok(())
}

/// Passive actions use the event book's priority/source order, not formula rank.
pub(crate) fn passive_priority(action: &CorporateAction) -> u16 {
    match action {
        CorporateAction::Dividend { .. } | CorporateAction::EquityDistribution { .. } => 20,
        _ => 30,
    }
}

pub(crate) fn matches_action_source(event: &ResolvedEvent, action: &CorporateAction) -> bool {
    event.source_id == action.source_id()
        && match &event.kind {
            EventKind::Dividend => matches!(action, CorporateAction::Dividend { .. }),
            EventKind::CorporateAction(other) => {
                std::mem::discriminant(other) == std::mem::discriminant(action)
            }
            _ => false,
        }
}

pub(crate) fn passive_action(event: &ResolvedEvent) -> Option<CorporateAction> {
    resolved_action(event).filter(|action| {
        !matches!(
            action,
            CorporateAction::DownwardReset { .. } | CorporateAction::PartialRedemption { .. }
        )
    })
}

pub(crate) fn passive_event_key(
    contract: &ResolvedConvertibleBond,
    date: Date,
    action: &CorporateAction,
) -> (EventPhase, EventPriority) {
    contract
        .events_on(date)
        .iter()
        .find(|e| matches_action_source(e, action))
        .map_or(
            (
                EventPhase::PreCashflow,
                EventPriority(passive_priority(action)),
            ),
            |e| (e.phase, e.priority),
        )
}

/// Stock jumps only. A market total replaces plain dividend cash but can
/// never remove cash embedded in an equity distribution. Conversion terms
/// continue to use the contractual events and their original cash amounts.
pub(crate) fn passive_actions_on(
    contract: &ResolvedConvertibleBond,
    market: &crate::market::ConvertibleMarketSnapshot,
    date: Date,
) -> Vec<CorporateAction> {
    let mut actions: Vec<_> = contract
        .events_on(date)
        .iter()
        .filter_map(passive_action)
        .collect();
    reconcile_passive_actions(contract, market, date, &mut actions);
    actions
}

/// Return whether the quoted total covers the embedded distribution.
/// Pending delivery rejects a shortfall even though ordinary ex-date
/// pricing retains the full contractual distribution in that case.
pub(crate) fn reconcile_passive_actions(
    contract: &ResolvedConvertibleBond,
    market: &crate::market::ConvertibleMarketSnapshot,
    date: Date,
    actions: &mut Vec<CorporateAction>,
) -> bool {
    let mut covers_embedded = true;
    let mut quotes = market
        .dividends
        .iter()
        .filter(|d| d.date == date)
        .peekable();
    if quotes.peek().is_some() {
        let total: f64 = quotes.map(|d| d.amount).sum();
        let embedded: f64 = actions
            .iter()
            .filter_map(|a| match a {
                CorporateAction::EquityDistribution {
                    cash_dividend_per_share,
                    ..
                } => Some(*cash_dividend_per_share),
                _ => None,
            })
            .sum();
        actions.retain(|a| !matches!(a, CorporateAction::Dividend { .. }));
        if total > embedded {
            actions.push(CorporateAction::Dividend {
                source_id: "market-dividend".into(),
                ex_date: date,
                amount_per_share: total - embedded,
            });
        }
        covers_embedded = total >= embedded;
    }
    actions.sort_by(|a, b| {
        (passive_event_key(contract, date, a), a.source_id())
            .cmp(&(passive_event_key(contract, date, b), b.source_id()))
    });
    covers_embedded
}
