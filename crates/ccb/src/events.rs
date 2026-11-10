use crate::contract::{CorporateAction, MissingObservationPolicy, TriggerRule};
use crate::errors::CbContractError;
use ql_time::Date;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EventPhase {
    PreCashflow,
    Cashflow,
    PostCashflow,
    Exercise,
    PostExercise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventPriority(pub u16);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EventKind {
    Coupon,
    Redemption,
    Dividend,
    CorporateAction(CorporateAction),
    IssuerCall {
        price: f64,
        clean_price: bool,
        notice_days: u32,
        trigger: Option<TriggerRule>,
    },
    HolderPut {
        price: f64,
        clean_price: bool,
        #[serde(default)]
        trigger: Option<TriggerRule>,
    },
    Reset {
        price: f64,
        lower_bound: f64,
        upper_bound: Option<f64>,
        #[serde(default)]
        trigger: Option<TriggerRule>,
    },
    MakeWhole,
    MandatoryConversion,
    Default,
}

impl EventKind {
    fn validate(&self) -> Result<(), CbContractError> {
        let invalid = || CbContractError::InvalidNumber {
            field: "event terms".into(),
            rule: "finite positive prices and ordered bounds/trigger dimensions".into(),
        };
        let trigger = match self {
            Self::CorporateAction(action) => {
                action.validate()?;
                None
            }
            Self::IssuerCall { price, trigger, .. } | Self::HolderPut { price, trigger, .. } => {
                if !price.is_finite() || *price <= 0.0 {
                    return Err(invalid());
                }
                *trigger
            }
            Self::Reset {
                price,
                lower_bound,
                upper_bound,
                trigger,
            } => {
                if !price.is_finite()
                    || *price <= 0.0
                    || !lower_bound.is_finite()
                    || *lower_bound <= 0.0
                    || upper_bound.is_some_and(|u| !u.is_finite() || u < *lower_bound)
                {
                    return Err(invalid());
                }
                *trigger
            }
            _ => None,
        };
        if let Some(rule) = trigger {
            crate::state::FutureTriggerPathState::new(rule).map_err(|_| invalid())?;
        }
        Ok(())
    }

    pub fn is_exercise(&self) -> bool {
        matches!(
            self,
            Self::IssuerCall { .. }
                | Self::HolderPut { .. }
                | Self::MandatoryConversion
                | Self::Default
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Coupon => "coupon",
            Self::Redemption => "redemption",
            Self::Dividend => "dividend",
            Self::CorporateAction(_) => "corporate-action",
            Self::IssuerCall { .. } => "issuer-call",
            Self::HolderPut { .. } => "holder-put",
            Self::Reset { .. } => "reset",
            Self::MakeWhole => "make-whole",
            Self::MandatoryConversion => "mandatory-conversion",
            Self::Default => "default",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedEvent {
    pub date: Date,
    pub phase: EventPhase,
    pub priority: EventPriority,
    pub kind: EventKind,
    pub cash_amount: f64,
    pub source_id: String,
}

/// Legal timeline for an announced issuer call or holder put.
///
/// Pricing backends may support only immediate exercise.  The resolved
/// schedule remains explicit so an unsupported notice period is rejected
/// rather than silently treated as an immediate exercise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExerciseScheduleKind {
    IssuerCall,
    HolderPut,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExerciseSchedule {
    pub kind: ExerciseScheduleKind,
    pub source_id: String,
    pub decision_date: Date,
    pub announcement_date: Date,
    pub exercise_date: Date,
    pub settlement_date: Date,
    pub notice_days: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExerciseConflictPriority {
    IssuerCall,
    HolderPut,
    MandatoryConversion,
    VoluntaryConversion,
    Redemption,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccruedAmountPolicy {
    Clean,
    Dirty,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExerciseConflictPolicy {
    pub priority: Vec<ExerciseConflictPriority>,
    pub accrued_amount: AccruedAmountPolicy,
    pub residual_principal: bool,
}

impl Default for ExerciseConflictPolicy {
    fn default() -> Self {
        Self {
            priority: vec![
                ExerciseConflictPriority::MandatoryConversion,
                ExerciseConflictPriority::IssuerCall,
                ExerciseConflictPriority::HolderPut,
                ExerciseConflictPriority::VoluntaryConversion,
                ExerciseConflictPriority::Redemption,
            ],
            accrued_amount: AccruedAmountPolicy::Dirty,
            residual_principal: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventLedgerVersion(pub String);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ResolvedEventBook {
    pub events: Vec<ResolvedEvent>,
    pub conflict_policy: ExerciseConflictPolicy,
    pub version: EventLedgerVersion,
}

impl<'de> Deserialize<'de> for ResolvedEventBook {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            events: Vec<ResolvedEvent>,
            conflict_policy: ExerciseConflictPolicy,
        }
        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.events, raw.conflict_policy).map_err(serde::de::Error::custom)
    }
}

impl ResolvedEventBook {
    pub fn new(
        mut events: Vec<ResolvedEvent>,
        conflict_policy: ExerciseConflictPolicy,
    ) -> Result<Self, CbContractError> {
        if events.iter().any(|event| {
            !event.cash_amount.is_finite()
                || event.source_id.is_empty()
                || event.kind.label().is_empty()
        }) {
            return Err(CbContractError::InvalidNumber {
                field: "event cash amount/source".into(),
                rule: "finite and identified".into(),
            });
        }
        for event in &events {
            event.kind.validate()?;
        }
        let expected = ExerciseConflictPolicy::default().priority;
        if conflict_policy.priority.len() != expected.len()
            || expected
                .iter()
                .any(|p| conflict_policy.priority.iter().filter(|q| *q == p).count() != 1)
        {
            return Err(CbContractError::ConflictingEvents);
        }
        events.sort_by(|left, right| {
            left.date
                .cmp(&right.date)
                .then(left.phase.cmp(&right.phase))
                .then(left.priority.cmp(&right.priority))
                .then(left.source_id.cmp(&right.source_id))
        });
        let mut group = None;
        let mut classes = [false; 4];
        for event in &events {
            let key = (event.date, event.phase, event.priority);
            if group != Some(key) {
                group = Some(key);
                classes.fill(false);
            }
            if let Some(class) = exercise_class(&event.kind) {
                if classes[class as usize] {
                    return Err(CbContractError::ConflictingEvents);
                }
                classes[class as usize] = true;
            }
        }
        let version = EventLedgerVersion(build_version(&events, &conflict_policy));
        Ok(Self {
            events,
            conflict_policy,
            version,
        })
    }

    pub fn mandatory_times(&self, valuation_date: Date) -> Vec<Date> {
        let mut dates = vec![valuation_date];
        dates.extend(
            self.events
                .iter()
                .map(|event| event.date)
                .filter(|date| *date >= valuation_date),
        );
        dates.sort_unstable();
        dates.dedup();
        dates
    }

    pub fn events_on(&self, date: Date) -> &[ResolvedEvent] {
        let start = self.events.partition_point(|event| event.date < date);
        if self
            .events
            .get(start)
            .is_none_or(|event| event.date != date)
        {
            return &[];
        }
        let end = start + self.events[start..].partition_point(|event| event.date <= date);
        &self.events[start..end]
    }

    pub fn has_floating_or_unresolved_trigger(&self) -> bool {
        self.events.iter().any(|event| {
            matches!(
                event.kind,
                EventKind::IssuerCall { notice_days, .. } if notice_days > 0
            )
        })
    }
}

fn exercise_class(kind: &EventKind) -> Option<u8> {
    match kind {
        EventKind::IssuerCall { .. } => Some(0),
        EventKind::HolderPut { .. } => Some(1),
        EventKind::MandatoryConversion => Some(2),
        EventKind::Default => Some(3),
        _ => None,
    }
}

fn build_version(events: &[ResolvedEvent], policy: &ExerciseConflictPolicy) -> String {
    let mut value = String::from("event-ledger-v2|");
    let mut emitted = vec![false; events.len()];
    let prefixes = events
        .iter()
        .map(canonical_source_prefix)
        .collect::<Vec<_>>();
    let compact_kinds = events
        .iter()
        .map(|event| compact_kind(&event.kind))
        .collect::<Vec<_>>();
    let clean_signatures = events
        .iter()
        .map(|event| clean_signature(&event.kind))
        .collect::<Vec<_>>();
    while let Some(first_index) = emitted.iter().position(|used| !*used) {
        let first = &events[first_index];
        let first_prefix = prefixes[first_index];
        let first_compact = &compact_kinds[first_index];
        let first_clean = clean_signatures[first_index].as_ref();
        let mut indices = Vec::new();
        for (index, candidate) in events.iter().enumerate().skip(first_index) {
            if emitted[index]
                || candidate.phase != first.phase
                || candidate.priority != first.priority
            {
                continue;
            }
            let same_source = match (first_prefix, prefixes[index]) {
                (Some(prefix), Some(candidate_prefix)) => prefix == candidate_prefix,
                (None, None) => candidate.source_id == first.source_id,
                _ => false,
            };
            if !same_source {
                continue;
            }
            if let Some(signature) = first_clean {
                if clean_signatures[index].as_deref() != Some(signature.as_str()) {
                    continue;
                }
            } else if candidate.cash_amount.to_bits() != first.cash_amount.to_bits()
                || compact_kinds[index] != *first_compact
            {
                continue;
            }
            indices.push(index);
        }
        for index in &indices {
            emitted[*index] = true;
        }
        if let Some(signature) = first_clean {
            value.push('c');
            append_group_bounds(&mut value, events, &indices);
            value.push(':');
            for (offset, index) in indices.iter().enumerate() {
                if offset > 0 {
                    value.push(',');
                }
                let event = &events[*index];
                let delta = if offset == 0 {
                    0
                } else {
                    event.date.days() - events[indices[offset - 1]].date.days()
                };
                let price_bits = match &event.kind {
                    EventKind::IssuerCall { price, .. } | EventKind::HolderPut { price, .. } => {
                        price.to_bits()
                    }
                    _ => 0,
                };
                let _ = write!(
                    value,
                    "{delta}:{price_bits:016x}:{:016x}",
                    event.cash_amount.to_bits()
                );
            }
            value.push_str("]:");
            let _ = write!(
                value,
                "{}:{}:{}:{};",
                event_phase_code(first.phase),
                first.priority.0,
                signature,
                hex_text(first_prefix.unwrap_or(first.source_id.as_str()))
            );
        } else if indices.len() > 1 {
            value.push('r');
            append_group_bounds(&mut value, events, &indices);
            value.push_str("]:");
            let _ = write!(
                value,
                "{}:{}:{:016x}:{}:{};",
                event_phase_code(first.phase),
                first.priority.0,
                first.cash_amount.to_bits(),
                first_compact,
                hex_text(first_prefix.unwrap_or(first.source_id.as_str()))
            );
        } else {
            value.push('e');
            let _ = write!(
                value,
                "{}:{}:{}:{:016x}:{}:{};",
                first.date.days(),
                event_phase_code(first.phase),
                first.priority.0,
                first.cash_amount.to_bits(),
                first_compact,
                hex_text(&first.source_id)
            );
        }
    }
    value.push('|');
    value.push('p');
    value.push(':');
    for priority in &policy.priority {
        value.push_str(match priority {
            ExerciseConflictPriority::IssuerCall => "I",
            ExerciseConflictPriority::HolderPut => "P",
            ExerciseConflictPriority::MandatoryConversion => "M",
            ExerciseConflictPriority::VoluntaryConversion => "V",
            ExerciseConflictPriority::Redemption => "R",
        });
    }
    value.push(':');
    value.push_str(match policy.accrued_amount {
        AccruedAmountPolicy::Clean => "C",
        AccruedAmountPolicy::Dirty => "D",
    });
    value.push(':');
    value.push(if policy.residual_principal { '1' } else { '0' });
    value
}

fn append_group_bounds(value: &mut String, events: &[ResolvedEvent], indices: &[usize]) {
    let first = &events[indices[0]];
    let last = &events[*indices.last().unwrap_or(&indices[0])];
    let _ = write!(
        value,
        "{}..{}#[{}",
        first.date.days(),
        last.date.days(),
        indices.len()
    );
    value.push_str(&day_deltas_rle_indices(events, indices));
}

fn event_phase_code(phase: EventPhase) -> u8 {
    match phase {
        EventPhase::PreCashflow => 0,
        EventPhase::Cashflow => 1,
        EventPhase::PostCashflow => 2,
        EventPhase::Exercise => 3,
        EventPhase::PostExercise => 4,
    }
}

fn canonical_source_prefix(event: &ResolvedEvent) -> Option<&str> {
    let (prefix, suffix) = event.source_id.rsplit_once('-')?;
    if prefix.is_empty() || suffix.parse::<i32>().ok()? != event.date.days() {
        return None;
    }
    Some(prefix)
}

fn day_deltas_rle_indices(events: &[ResolvedEvent], indices: &[usize]) -> String {
    if indices.len() < 2 {
        return String::from("-");
    }
    let mut result = String::new();
    let mut current_delta = events[indices[1]].date.days() - events[indices[0]].date.days();
    let mut count = 1_usize;
    for pair in indices.windows(2).skip(1) {
        let delta = events[pair[1]].date.days() - events[pair[0]].date.days();
        if delta == current_delta {
            count += 1;
        } else {
            if !result.is_empty() {
                result.push(',');
            }
            let _ = write!(result, "{current_delta}x{count}");
            current_delta = delta;
            count = 1;
        }
    }
    if !result.is_empty() {
        result.push(',');
    }
    let _ = write!(result, "{current_delta}x{count}");
    result
}
fn clean_signature(kind: &EventKind) -> Option<String> {
    match kind {
        EventKind::IssuerCall {
            clean_price: true,
            notice_days,
            trigger,
            ..
        } => Some(format!(
            "I:{notice_days}:{}",
            compact_trigger(trigger.as_ref())
        )),
        EventKind::HolderPut {
            clean_price: true,
            trigger,
            ..
        } => Some(format!("P:{}", compact_trigger(trigger.as_ref()))),
        _ => None,
    }
}

fn compact_trigger(trigger: Option<&TriggerRule>) -> String {
    let Some(trigger) = trigger else {
        return String::from("-");
    };
    format!(
        "{:016x},{},{},{},{}",
        trigger.threshold.to_bits(),
        trigger.required_days,
        trigger.window_days,
        trigger.missing_policy.code(),
        trigger.direction.code()
    )
}

fn compact_kind(kind: &EventKind) -> String {
    match kind {
        EventKind::Coupon => String::from("C"),
        EventKind::Redemption => String::from("R"),
        EventKind::Dividend => String::from("D"),
        EventKind::MakeWhole => String::from("W"),
        EventKind::MandatoryConversion => String::from("V"),
        EventKind::Default => String::from("X"),
        EventKind::IssuerCall {
            price,
            clean_price,
            notice_days,
            trigger,
        } => format!(
            "I{:016x}{}{}:{}",
            price.to_bits(),
            if *clean_price { '1' } else { '0' },
            notice_days,
            compact_trigger(trigger.as_ref())
        ),
        EventKind::HolderPut {
            price,
            clean_price,
            trigger,
        } => format!(
            "P{:016x}{}:{}",
            price.to_bits(),
            if *clean_price { '1' } else { '0' },
            compact_trigger(trigger.as_ref())
        ),
        EventKind::Reset {
            price,
            lower_bound,
            upper_bound,
            trigger,
        } => format!(
            "S{:016x},{:016x},{}:{}",
            price.to_bits(),
            lower_bound.to_bits(),
            upper_bound.map_or_else(
                || String::from("-"),
                |value| format!("{:016x}", value.to_bits())
            ),
            compact_trigger(trigger.as_ref())
        ),
        EventKind::CorporateAction(action) => compact_corporate_action(action),
    }
}

fn compact_corporate_action(action: &CorporateAction) -> String {
    match action {
        CorporateAction::PartialRedemption {
            effective_date,
            fraction,
            source_id,
        } => format!(
            "Aa{}:{:016x}:{}",
            effective_date.days(),
            fraction.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::Dividend {
            ex_date,
            amount_per_share,
            source_id,
        } => format!(
            "Ad{}:{:016x}:{}",
            ex_date.days(),
            amount_per_share.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::EquityDistribution {
            ex_date,
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            source_id,
        } => format!(
            "Ae{}:{:016x},{:016x},{:016x},{:016x}:{}",
            ex_date.days(),
            cash_dividend_per_share.to_bits(),
            bonus_share_rate.to_bits(),
            new_share_rate.to_bits(),
            new_share_price.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::RightsIssue {
            effective_date,
            subscription_price,
            rights_ratio,
            source_id,
        } => format!(
            "Ar{}:{:016x},{:016x}:{}",
            effective_date.days(),
            subscription_price.to_bits(),
            rights_ratio.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::AdditionalIssue {
            effective_date,
            issue_price,
            additional_ratio,
            source_id,
        } => format!(
            "Ai{}:{:016x},{:016x}:{}",
            effective_date.days(),
            issue_price.to_bits(),
            additional_ratio.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::BonusOrSplit {
            effective_date,
            factor,
            source_id,
        } => format!(
            "Ab{}:{:016x}:{}",
            effective_date.days(),
            factor.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::CapitalReduction {
            effective_date,
            factor,
            source_id,
        } => format!(
            "Ac{}:{:016x}:{}",
            effective_date.days(),
            factor.to_bits(),
            hex_text(source_id)
        ),
        CorporateAction::DownwardReset {
            effective_date,
            new_price,
            source_id,
        } => format!(
            "Ax{}:{:016x}:{}",
            effective_date.days(),
            new_price.to_bits(),
            hex_text(source_id)
        ),
    }
}

fn hex_text(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(value.len() * 2);
    for &byte in value.as_bytes() {
        result.push(char::from(HEX[(byte >> 4) as usize]));
        result.push(char::from(HEX[(byte & 0x0f) as usize]));
    }
    result
}

pub fn trigger_policy(policy: &MissingObservationPolicy) -> &'static str {
    match policy {
        MissingObservationPolicy::Skip => "skip",
        MissingObservationPolicy::CountAsNonQualifying => "non-qualifying",
        MissingObservationPolicy::Fail => "fail",
    }
}
