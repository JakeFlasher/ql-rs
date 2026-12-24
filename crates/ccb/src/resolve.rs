use crate::calendar::ChinaExchangeCalendar;
use crate::cashflows::{
    ForwardRateCurve, HistoricalFixingTable, ResolvedCoupon, exercise_accrued_amount,
    resolve_coupons_with_curve_at, resolve_coupons_with_fixings_at,
};
use crate::contract::{
    ConversionEligibility, ConvertibleBondSpec, CorporateAction, DilutionTerms, InstrumentClass,
    IssuerCallWindow, ValidatedContractSpec,
};
use crate::errors::{CbContractError, CbPricingError};
use crate::events::{
    EventKind, EventPhase, EventPriority, ExerciseConflictPolicy, ExerciseConflictPriority,
    ExerciseSchedule, ExerciseScheduleKind, ResolvedEvent, ResolvedEventBook,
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
    pub fn mandatory_dates(&self) -> &[Date] {
        &self.event_grid.dates
    }

    pub fn events_on(&self, date: Date) -> &[ResolvedEvent] {
        self.event_book.events_on(date)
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
        conversion_eligibility_on(&self.spec.spec, &self.state, self.valuation_date, date)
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
        self.state
            .key(
                self.valuation_date,
                calendar.version.id.clone(),
                self.spec.spec.venue.code(),
            )
            .with_conversion_context(&self.spec.spec)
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
    valuation_date: Date,
    date: Date,
) -> ConversionEligibility {
    // Exercise follows payment. A prior election keeps its own delivery date.
    if date < spec.conversion.window_start
        || date > spec.conversion.window_end
        || (date >= valuation_date && principal_after(state, date) == 0.0)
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
    if valuation_date < spec.spec.issue_date || valuation_date > spec.spec.maturity_date {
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
        for date in window_business_dates(calendar, start_date, call.end_date)? {
            if call_date_is_waived_or_in_cooldown(calendar, call, date)? {
                continue;
            }
            let exercise_date = calendar.advance_business_days(date, call.notice_days)?;
            if exercise_date > spec.spec.maturity_date {
                // Triggered public-offering call windows are commonly quoted
                // through maturity even though the final notice dates cannot
                // settle after the bond expires.  Keep those terminal
                // announcements out of the event book; an untriggered call
                // retains the strict chronology error used by legacy specs.
                if call.trigger.is_some() && call.end_date == spec.spec.maturity_date {
                    continue;
                }
                return Err(CbContractError::InvalidChronology {
                    field: "issuer call notice settlement".into(),
                }
                .into());
            }
            let Some(exercise_price) = exercise_price_on(date, call.price, call.clean_price) else {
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
            let Some(exercise_price) = exercise_price_on(date, put.price, put.clean_price) else {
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
            coupon.amount = Some(amount * principal / spec.spec.face_per_unit);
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
    let maturity_date =
        calendar.adjust(spec.spec.maturity_date, BusinessDayConvention::Following)?;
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
    events.sort_by(|left, right| {
        left.date
            .cmp(&right.date)
            .then(left.phase.cmp(&right.phase))
            .then(left.priority.cmp(&right.priority))
            .then(left.source_id.cmp(&right.source_id))
    });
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
    let event_book = ResolvedEventBook::new(events, ExerciseConflictPolicy::default())?;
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
                conversion_eligibility_on(&spec.spec, &state, valuation_date, *date),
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
        if trigger.required_days <= 1 || date < waiver.start_date || date <= waiver.end_date {
            continue;
        }
        // The counter is reset on the waiver's final date.  It therefore
        // needs `required_days` subsequent trading observations before a new
        // call can be lowered into an exercise event.
        let first_after = waiver.end_date.add_days(1);
        let Ok(adjusted) = calendar.adjust(first_after, BusinessDayConvention::Following) else {
            continue;
        };
        let resume = calendar
            .advance_business_days(adjusted, (trigger.required_days.saturating_sub(1)) as u32)?;
        if date < resume {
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
    (principal * spec.maturity_redemption_pct / 100.0 - included_coupon).max(0.0)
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
            T::zero().max_val(spot + new_share_price * new_share_rate - *cash_dividend_per_share)
                / (1.0 + bonus_share_rate + new_share_rate)
        }
        CorporateAction::RightsIssue {
            subscription_price,
            rights_ratio,
            ..
        } if *rights_ratio >= 0.0 => {
            (spot + rights_ratio * subscription_price) / (1.0 + rights_ratio)
        }
        CorporateAction::AdditionalIssue {
            issue_price,
            additional_ratio,
            ..
        } if *additional_ratio >= 0.0 => {
            (spot + additional_ratio * issue_price) / (1.0 + additional_ratio)
        }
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
    if let Some(date) = date {
        for event in &contract.event_book.events {
            if event.date <= contract.valuation_date
                || event.date > date
                || (!inclusive && event.date == date)
            {
                continue;
            }
            if let Some(action) = resolved_action(event) {
                let mut price = contract.state.conversion_price;
                let mut ratio = contract.state.conversion_ratio;
                crate::state::try_apply_corporate_action_to_terms(
                    &contract.spec,
                    &mut price,
                    &mut ratio,
                    &action,
                    None,
                )?;
            }
        }
    }
    Ok(conversion_terms_at(contract, date, inclusive))
}

pub(crate) fn conversion_terms_at(
    contract: &ResolvedConvertibleBond,
    date: Option<ql_time::Date>,
    inclusive: bool,
) -> (f64, f64) {
    let Some(date) = date.filter(|_| !contract.state.has_no_principal()) else {
        return (
            contract.state.conversion_price,
            contract.state.conversion_ratio,
        );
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
    (conversion_price, ratio * principal_fraction)
}

/// Preserve nominal quotient provenance; a separately quoted ratio remains a
/// multiplier. All entitlement factors are reduced before the single flooring.
pub(crate) fn conversion_entitlement(
    c: &ResolvedConvertibleBond,
    date: ql_time::Date,
    units: f64,
    strike: f64,
) -> Result<(f64, f64), CbPricingError> {
    use crate::state::{decimal_ratio, rational_product_floor, whole_share_entitlement};
    let error = || CbPricingError::ResourceLimit("exact conversion entitlement arithmetic".into());
    let spec = &c.spec.spec;
    let nominal = spec.conversion.initial_ratio
        == spec.face_per_unit / spec.conversion.initial_price
        || (|| {
            let (rn, rd) = decimal_ratio(spec.conversion.initial_ratio)?;
            let (kn, kd) = decimal_ratio(spec.conversion.initial_price)?;
            let (fn_, fd) = decimal_ratio(spec.face_per_unit)?;
            Some(rn.checked_mul(kn)?.checked_mul(fd)? == fn_.checked_mul(rd)?.checked_mul(kd)?)
        })()
        .unwrap_or(false);
    let mut ns = Vec::new();
    let mut ds = Vec::new();
    let mut factor = |x: f64, inverse: bool| -> Result<(), CbPricingError> {
        let (n, d) = decimal_ratio(x).ok_or_else(error)?;
        ns.push(if inverse { d } else { n });
        ds.push(if inverse { n } else { d });
        Ok(())
    };
    let history = c.principal_history();
    factor(units, false)?;
    factor(
        if history.is_empty() {
            c.state.outstanding_principal
        } else {
            spec.face_per_unit
        },
        false,
    )?;
    factor(strike, true)?;
    if !nominal {
        factor(spec.conversion.initial_ratio, false)?;
        factor(spec.conversion.initial_price, false)?;
        factor(spec.face_per_unit, true)?;
    }
    for (_, fraction) in history {
        let (n, d) = decimal_ratio(fraction).ok_or_else(error)?;
        ns.push(d.checked_sub(n).ok_or_else(error)?);
        ds.push(d);
    }
    // Partial redemption fractions are contractual decimals, not rounded
    // products of the outstanding principal. Strike already includes all
    // split/distribution/reset price projections in the selected term layer.
    for e in &c.event_book.events {
        if e.date <= c.valuation_date || e.date > date || !matches!(e.kind, EventKind::Redemption) {
            continue;
        }
        if let Some(fraction) = c.partial_redemption_fraction(e) {
            let (n, d) = decimal_ratio(fraction).ok_or_else(error)?;
            ns.push(d.checked_sub(n).ok_or_else(error)?);
            ds.push(d);
        }
    }
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    for n in &mut ns {
        for d in &mut ds {
            let g = gcd(*n, *d);
            if let (Some(qn), Some(qd)) = (n.checked_div(g), d.checked_div(g)) {
                *n = qn;
                *d = qd;
            }
        }
    }
    let n = ns
        .iter()
        .try_fold(1u128, |a, b| a.checked_mul(*b))
        .ok_or_else(error)?;
    let d = ds
        .iter()
        .try_fold(1u128, |a, b| a.checked_mul(*b))
        .filter(|d| *d > 0)
        .ok_or_else(error)?;
    let whole = rational_product_floor(&ns, &ds).ok_or_else(error)?;
    if whole >= 1u128 << 53 {
        return Err(error());
    }
    // Fast ordinary nominal path also shares the institutional entitlement helper.
    if nominal
        && ns.len() == 3
        && let Some((shares, cash)) =
            whole_share_entitlement(units, c.state.outstanding_principal, strike)
    {
        return Ok((shares as f64, cash));
    }
    Ok((whole as f64, (n % d) as f64 / d as f64 * strike))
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

pub(crate) fn terminal_cash(contract: &ResolvedConvertibleBond, date: Option<Date>) -> f64 {
    let Some(date) = date else {
        return contract.state.outstanding_principal;
    };
    // A scheduled zero redemption means all principal was already paid.
    contract
        .events_on(date)
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon | EventKind::Redemption))
        .map(|e| e.cash_amount)
        .reduce(|a, b| a + b)
        .unwrap_or_else(|| {
            contract.outstanding_principal_after_events_at(
                (date - contract.valuation_date) as f64 / 365.0,
            )
        })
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

pub(crate) fn exercise_priority(kind: &EventKind) -> Option<ExerciseConflictPriority> {
    match kind {
        EventKind::IssuerCall { .. } => Some(ExerciseConflictPriority::IssuerCall),
        EventKind::HolderPut { .. } => Some(ExerciseConflictPriority::HolderPut),
        EventKind::MandatoryConversion => Some(ExerciseConflictPriority::MandatoryConversion),
        EventKind::Default => Some(ExerciseConflictPriority::Redemption),
        _ => None,
    }
}

pub(crate) fn exercise_winner(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
    spot: f64,
    current_conversion_price: f64,
    mode: FutureTriggerMode,
) -> Option<ExerciseConflictPriority> {
    let events = contract.events_on(date);
    contract
        .event_book
        .conflict_policy
        .priority
        .iter()
        .find(|priority| {
            events.iter().any(|event| {
                if exercise_priority(&event.kind).as_ref() != Some(priority) {
                    return false;
                }
                match &event.kind {
                    EventKind::IssuerCall { trigger, .. }
                    | EventKind::HolderPut { trigger, .. } => {
                        mode == FutureTriggerMode::ExactDiscreteState
                            || trigger_is_active(
                                trigger.as_ref(),
                                event,
                                contract,
                                spot,
                                current_conversion_price,
                                mode,
                            )
                            .unwrap_or(false)
                    }
                    _ => true,
                }
            })
        })
        .copied()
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

pub(crate) fn clause_counter_slot(
    contract: &ResolvedConvertibleBond,
    owner: ClauseOwner,
) -> Result<usize, CbPricingError> {
    let s = &contract.spec.spec;
    let calls = s
        .issuer_calls
        .iter()
        .filter(|x| x.trigger.is_some())
        .count();
    let resets = s.resets.iter().filter(|x| x.trigger.is_some()).count();
    let slot = match owner {
        ClauseOwner::Call(i) if s.issuer_calls.get(i).is_some_and(|x| x.trigger.is_some()) => Some(
            s.issuer_calls[..i]
                .iter()
                .filter(|x| x.trigger.is_some())
                .count(),
        ),
        ClauseOwner::Reset(i) if s.resets.get(i).is_some_and(|x| x.trigger.is_some()) => {
            Some(calls + s.resets[..i].iter().filter(|x| x.trigger.is_some()).count())
        }
        ClauseOwner::Put(i) if s.holder_puts.get(i).is_some_and(|x| x.trigger.is_some()) => Some(
            calls
                + resets
                + s.holder_puts[..i]
                    .iter()
                    .filter(|x| x.trigger.is_some())
                    .count(),
        ),
        _ => None,
    };
    slot.ok_or_else(|| CbPricingError::InvalidRequest("invalid triggered clause owner".into()))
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
pub(crate) fn trigger_event_probability_for_event(
    trigger: Option<&crate::contract::TriggerRule>,
    event: &ResolvedEvent,
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
    spot: f64,
    current_conversion_price: f64,
    carry_rate: f64,
    sigma: f64,
    mode: FutureTriggerMode,
    max_trigger_states: usize,
) -> Result<f64, CbPricingError> {
    let Some(rule) = trigger else { return Ok(1.0) };
    if mode != FutureTriggerMode::ExactDiscreteState {
        return trigger_is_active(
            trigger,
            event,
            contract,
            spot,
            current_conversion_price,
            mode,
        )
        .map(f64::from);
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
        return Ok(f64::from(space.active(state)));
    }
    let daily_prob = if sigma <= 1e-12 {
        f64::from(rule.qualifies(spot, current_conversion_price))
    } else {
        to_rolling_window_trigger(rule)
            .step_qualifying_probability(
                spot,
                current_conversion_price,
                sigma,
                carry_rate,
                0.0,
                1.0 / 252.0,
            )
            .clamp(0.0, 1.0)
    };
    let kept_mask = if elapsed >= rule.window_days {
        0usize
    } else {
        (state << elapsed) & (space.state_count - 1)
    };
    let kept_ones = kept_mask.count_ones() as usize;
    let mut dp = vec![0.0_f64; elapsed + 1];
    dp[0] = 1.0;
    for step in 0..elapsed {
        for k in (0..=step).rev() {
            let mass = dp[k];
            dp[k + 1] += mass * daily_prob;
            dp[k] = mass * (1.0 - daily_prob);
        }
    }
    let min_new_ones = rule.required_days.saturating_sub(kept_ones);
    Ok(if min_new_ones > elapsed {
        0.0
    } else {
        dp[min_new_ones..=elapsed]
            .iter()
            .sum::<f64>()
            .clamp(0.0, 1.0)
    })
}

/// Apply dilution only at payoff boundaries; contractual prices and trigger
/// thresholds must continue to use the undiluted conversion terms.
#[inline]
pub(crate) fn diluted_conversion_ratio(ratio: f64, dilution: Option<&DilutionTerms>) -> f64 {
    match dilution {
        Some(terms) => ratio * terms.effective_ratio_multiplier(ratio),
        None => ratio,
    }
}

// A notice option premium is not immediate equity settlement. Preserve the
// continuation cash component unless the issuer actually exercises the cap.
pub(crate) fn call_cash_component<T: ql_ad::Real>(
    value: T,
    bond: T,
    available: bool,
    conversion: T,
    call_price: f64,
    notice_days: u32,
    ceiling: T,
) -> T {
    if value.val() < ceiling.val() {
        bond
    } else if available
        && conversion.val() > call_price
        && conversion.val() >= ceiling.val() - 1e-12
    {
        T::zero()
    } else if notice_days == 0 {
        ceiling
    } else {
        bond.min_val(ceiling)
    }
}

pub(crate) fn put_cash_component<T: ql_ad::Real>(value: T, bond: T, floor: T) -> T {
    if floor.val() > value.val() {
        floor
    } else {
        bond
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn effective_call_ceiling_with_notice<T: Real>(
    call_price: f64,
    notice_days: u32,
    conversion_available: bool,
    conversion_ratio: f64,
    spot: T,
    rf: T,
    borrow: T,
    hazard: T,
    sigma: T,
) -> T {
    let price = T::from_f64(call_price);
    let available = conversion_available && conversion_ratio > 0.0 && spot.val() > 0.0;
    if notice_days == 0 {
        return if available {
            price.max_val(spot * conversion_ratio)
        } else {
            price
        };
    }
    if call_price <= 0.0 {
        return price;
    }
    let tau = f64::from(notice_days) / 252.0;
    let pv_call = effective_put_floor_with_notice(call_price, notice_days, rf, hazard);
    if !available {
        return pv_call;
    }
    let notice_call_option = ql_vol::black_scholes_price(
        spot,
        T::from_f64(call_price / conversion_ratio),
        sigma.max_val(T::zero()),
        T::from_f64(tau),
        rf,
        borrow,
        true,
    ) * conversion_ratio;
    (pv_call + notice_call_option).max_val(spot * conversion_ratio)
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

pub(crate) fn put_notice_days_on(contract: &ResolvedConvertibleBond, date: ql_time::Date) -> u32 {
    contract
        .spec
        .spec
        .holder_puts
        .iter()
        .find(|put| date >= put.start_date && date <= put.end_date)
        .map_or(0, |put| put.notice_days)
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
    if market.dividends.iter().any(|d| d.date == date) {
        let total: f64 = market
            .dividends
            .iter()
            .filter(|d| d.date == date)
            .map(|d| d.amount)
            .sum();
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
        actions.sort_by(|a, b| {
            (passive_event_key(contract, date, a), a.source_id())
                .cmp(&(passive_event_key(contract, date, b), b.source_id()))
        });
    }
    actions
}
