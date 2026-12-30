use crate::contract::{
    CorporateAction, ExchangeableDividendRule, MissingObservationPolicy, Timestamp, TriggerRule,
    ValidatedContractSpec,
};
use crate::errors::CbDataError;
use crate::events::EventLedgerVersion;
use ql_time::Date;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObservationStatus {
    Traded,
    Suspended,
    NoTrade,
    Missing,
    LimitHit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FutureTriggerMode {
    /// Exact automaton transitions, but scalar TF/AFV pricing uses an independent-hit
    /// probability mixture, not joint stock/history rollback or a certified bound.
    ExactDiscreteState,
    ImpliedBarrierApproximation,
    FrozenTriggerStatus,
    UnsupportedClause,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TriggerObservation {
    Missing = 0,
    NonTraded = 1,
    NonQualifying = 2,
    Qualifying = 3,
}

impl TriggerObservation {
    fn classify(
        close: Option<f64>,
        conversion_price: f64,
        status: ObservationStatus,
        rule: TriggerRule,
    ) -> Option<Self> {
        if close.is_some_and(|value| !value.is_finite() || value <= 0.0)
            || !conversion_price.is_finite()
            || conversion_price <= 0.0
            || !rule.threshold.is_finite()
            || rule.threshold <= 0.0
            || !(conversion_price * rule.threshold).is_finite()
        {
            return None;
        }
        Some(match status {
            ObservationStatus::Missing => Self::Missing,
            // Explicit non-traded observations consume a slot, even without a close.
            ObservationStatus::Suspended | ObservationStatus::NoTrade => Self::NonTraded,
            ObservationStatus::Traded | ObservationStatus::LimitHit => match close {
                None => Self::Missing,
                Some(value) if rule.qualifies(value, conversion_price) => Self::Qualifying,
                Some(_) => Self::NonQualifying,
            },
        })
    }

    fn reason(self, policy: MissingObservationPolicy) -> &'static str {
        match self {
            Self::Missing => match policy {
                MissingObservationPolicy::Skip => "missing skipped",
                MissingObservationPolicy::CountAsNonQualifying => "missing non-qualifying",
                MissingObservationPolicy::Fail => "missing retained",
            },
            Self::NonTraded => "non-traded observation",
            Self::NonQualifying => "trigger comparison not satisfied",
            Self::Qualifying => "trigger comparison satisfied",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DailyClose {
    pub date: Date,
    pub close: Option<f64>,
    pub observed_at: Timestamp,
    pub status: ObservationStatus,
    pub published_at: Option<Timestamp>,
    pub effective_at: Option<Date>,
    pub revision_of: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHistoricalState<'a> {
    pub closes: &'a [DailyClose],
    pub corporate_actions: &'a [CorporateAction],
    pub observed_at: Timestamp,
    pub missing_observation_policy: MissingObservationPolicy,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerAuditEntry {
    pub date: Date,
    pub close: Option<f64>,
    pub conversion_price: f64,
    pub qualifying: bool,
    pub status: ObservationStatus,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerCounterState {
    pub rule: TriggerRule,
    pub qualifying_days: usize,
    pub window_observations: usize,
    pub active: bool,
    /// Compact exact trajectory for the active rolling window.  Keeping one
    /// byte per observation avoids retaining heap-owned audit explanations in
    /// the numerical state key while still distinguishing every trajectory.
    #[serde(default)]
    pub window_qualifying_mask: Vec<u8>,
    pub audit: Vec<TriggerAuditEntry>,
}

/// Bounded forward N-of-M trigger state for one lattice/PDE path.
///
/// The ring buffer is allocated once at construction and then updated in
/// place, so trigger evolution does not allocate in a numerical time loop.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FutureTriggerPathState {
    pub rule: TriggerRule,
    observations: Vec<bool>,
    cursor: usize,
    qualifying_days: usize,
    observations_seen: usize,
}

/// Compact bit-mask state space for exact bounded N-of-M trigger dynamics.
/// A state stores the most recent `window_days` qualifying observations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TriggerStateSpace {
    pub rule: TriggerRule,
    pub state_count: usize,
}

const MAX_TRIGGER_WINDOW: usize = 1_000_000;
const MAX_TRIGGER_STATES: usize = 1_048_576;

fn deserialize_trigger_buffer<
    'de,
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
    const LIMIT: usize,
>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    struct Buffer<T, const LIMIT: usize>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const LIMIT: usize> serde::de::Visitor<'de> for Buffer<T, LIMIT> {
        type Value = Vec<T>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a bounded trigger buffer")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut sequence: A,
        ) -> Result<Self::Value, A::Error> {
            let size = sequence.size_hint().unwrap_or(0);
            if size > LIMIT {
                return Err(serde::de::Error::custom("trigger buffer exceeds limit"));
            }
            let mut values = Vec::with_capacity(size);
            while let Some(value) = sequence.next_element()? {
                if values.len() == LIMIT {
                    return Err(serde::de::Error::custom("trigger buffer exceeds limit"));
                }
                values.push(value);
            }
            Ok(values)
        }
    }
    deserializer.deserialize_seq(Buffer::<T, LIMIT>(std::marker::PhantomData))
}

impl<'de> Deserialize<'de> for FutureTriggerPathState {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            rule: TriggerRule,
            #[serde(deserialize_with = "deserialize_trigger_buffer::<_, _, MAX_TRIGGER_WINDOW>")]
            observations: Vec<bool>,
            cursor: usize,
            qualifying_days: usize,
            observations_seen: usize,
        }
        let raw = Raw::deserialize(deserializer)?;
        let state = Self {
            rule: raw.rule,
            observations: raw.observations,
            cursor: raw.cursor,
            qualifying_days: raw.qualifying_days,
            observations_seen: raw.observations_seen,
        };
        state.validate().map_err(serde::de::Error::custom)?;
        Ok(state)
    }
}

impl<'de> Deserialize<'de> for TriggerStateSpace {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            rule: TriggerRule,
            state_count: usize,
        }
        let raw = Raw::deserialize(deserializer)?;
        let state = Self::new(raw.rule, MAX_TRIGGER_STATES).map_err(serde::de::Error::custom)?;
        if state.state_count != raw.state_count {
            return Err(serde::de::Error::custom("inconsistent trigger state count"));
        }
        Ok(state)
    }
}

/// Probability mass over a bounded trigger state space. The vector is
/// allocated once and reused for every observation/date transition.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TriggerStateDistribution {
    pub space: TriggerStateSpace,
    masses: Vec<f64>,
    scratch: Vec<f64>,
}

impl<'de> Deserialize<'de> for TriggerStateDistribution {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            space: TriggerStateSpace,
            #[serde(deserialize_with = "deserialize_trigger_buffer::<_, _, MAX_TRIGGER_STATES>")]
            masses: Vec<f64>,
            #[serde(default, rename = "scratch")]
            _scratch: Option<serde::de::IgnoredAny>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let sum: f64 = raw.masses.iter().sum();
        if raw.masses.len() != raw.space.state_count
            || raw.masses.iter().any(|x| !x.is_finite() || *x < 0.0)
            || !sum.is_finite()
            || (sum - 1.0).abs() > 1e-9
        {
            return Err(serde::de::Error::custom(
                "invalid trigger probability distribution",
            ));
        }
        Ok(Self {
            space: raw.space,
            scratch: vec![0.0; raw.masses.len()],
            masses: raw.masses,
        })
    }
}

impl TriggerStateDistribution {
    pub fn new(space: TriggerStateSpace) -> Self {
        Self::from_state(space, 0)
    }

    pub(crate) fn from_state(space: TriggerStateSpace, state: usize) -> Self {
        let mut masses = vec![0.0; if space.valid() { space.state_count } else { 0 }];
        if let Some(initial) = masses.get_mut(state) {
            *initial = 1.0;
        }
        let scratch = vec![0.0; masses.len()];
        Self {
            space,
            masses,
            scratch,
        }
    }

    /// Seed a bounded distribution from a historical counter when the
    /// counter carries a compatible sliding-window mask.  The mask stores
    /// one compact code per observation; legacy missing codes are omitted under
    /// Skip before shifting in qualifying bits. An empty/incompatible mask deliberately
    /// falls back to state zero so callers never invent prior observations.
    pub fn from_counter(space: TriggerStateSpace, counter: Option<&TriggerCounterState>) -> Self {
        Self::from_state(space, space.seed_state(counter))
    }

    fn valid(&self) -> bool {
        self.space.valid()
            && self.masses.len() == self.space.state_count
            && self.scratch.len() == self.space.state_count
    }

    pub fn advance(&mut self, qualifying_probability: f64) {
        if !self.valid() {
            return;
        }
        let probability = if qualifying_probability.is_finite() {
            qualifying_probability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.scratch.fill(0.0);
        for (state, mass) in self.masses.iter().copied().enumerate() {
            if mass == 0.0 {
                continue;
            }
            let qualifying = self.space.transition(state, true);
            let non_qualifying = self.space.transition(state, false);
            self.scratch[qualifying] += mass * probability;
            self.scratch[non_qualifying] += mass * (1.0 - probability);
        }
        std::mem::swap(&mut self.masses, &mut self.scratch);
    }

    pub fn active_probability(&self) -> f64 {
        if !self.valid() {
            return 0.0;
        }
        self.masses
            .iter()
            .enumerate()
            .filter(|(state, _)| self.space.active(*state))
            .map(|(_, mass)| *mass)
            .sum()
    }

    pub fn total_probability(&self) -> f64 {
        if !self.valid() {
            return 0.0;
        }
        self.masses.iter().sum()
    }
}

impl TriggerStateSpace {
    pub(crate) const MAX_WINDOW_DAYS: usize = MAX_TRIGGER_STATES.ilog2() as usize;

    fn valid(&self) -> bool {
        Self::new(self.rule, MAX_TRIGGER_STATES).is_ok_and(|checked| checked == *self)
    }

    pub(crate) fn seed_state(&self, counter: Option<&TriggerCounterState>) -> usize {
        counter.map_or(0, |counter| {
            counter
                .observations(self.rule)
                .fold(0, |state, qualifying| self.transition(state, qualifying))
        })
    }

    pub fn new(rule: TriggerRule, max_states: usize) -> Result<Self, CbDataError> {
        if !rule.valid() || rule.window_days >= usize::BITS as usize {
            return Err(CbDataError::InvalidTriggerRule);
        }
        // A state is represented by one bit per observation.  Silently
        // truncating a window wider than the machine word would produce a
        // plausible-looking but incorrect trigger process, so reject it.
        let state_count = 1usize
            .checked_shl(rule.window_days as u32)
            .ok_or(CbDataError::InvalidTriggerRule)?;
        // Keep callers from accidentally requesting an allocation that is
        // technically representable by usize but unsafe for a numerical
        // kernel.  The lattice/PDE defaults are far below this bound.
        if state_count > max_states.min(MAX_TRIGGER_STATES) {
            return Err(CbDataError::InvalidTriggerRule);
        }
        Ok(Self { rule, state_count })
    }

    pub fn transition(&self, state: usize, qualifying: bool) -> usize {
        if self.state_count == 0 {
            return 0;
        }
        let mask = state & (self.state_count - 1);
        let shifted = (mask << 1) | usize::from(qualifying);
        shifted & (self.state_count - 1)
    }

    /// Alias used by conformance/audit callers when describing the DFA as a
    /// state transition function.
    #[inline]
    pub fn next_state(&self, state: usize, qualifying: bool) -> usize {
        self.transition(state, qualifying)
    }

    pub fn qualifying_days(&self, state: usize) -> usize {
        if self.state_count == 0 {
            return 0;
        }
        (state & (self.state_count - 1)).count_ones() as usize
    }

    pub fn active(&self, state: usize) -> bool {
        self.qualifying_days(state) >= self.rule.required_days
    }

    /// Alias used by conformance/audit callers for the absorbing trigger test.
    #[inline]
    pub fn is_triggered(&self, state: usize) -> bool {
        self.active(state)
    }
}

impl FutureTriggerPathState {
    pub(crate) fn validate_rule(rule: TriggerRule) -> Result<(), CbDataError> {
        if !rule.valid() || rule.window_days > MAX_TRIGGER_WINDOW {
            return Err(CbDataError::InvalidTriggerRule);
        }
        Ok(())
    }

    // Only the rule is public. Recount the private ring on deserialization,
    // then check its shape against the rule in constant time on each close.
    fn validate_shape(&self) -> Result<(), CbDataError> {
        Self::validate_rule(self.rule)?;
        if self.observations.len() != self.rule.window_days {
            return Err(CbDataError::InvalidTriggerRule);
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), CbDataError> {
        self.validate_shape()?;
        let n = self.rule.window_days;
        if self.cursor != self.observations_seen % n
            || self.qualifying_days != self.observations.iter().filter(|x| **x).count()
            || self.qualifying_days > self.observations_seen.min(n)
            || (self.observations_seen < n
                && self.observations[self.observations_seen..]
                    .iter()
                    .any(|x| *x))
        {
            return Err(CbDataError::InvalidTriggerRule);
        }
        Ok(())
    }

    pub fn new(rule: TriggerRule) -> Result<Self, CbDataError> {
        Self::validate_rule(rule)?;
        Ok(Self {
            observations: vec![false; rule.window_days],
            cursor: 0,
            qualifying_days: 0,
            observations_seen: 0,
            rule,
        })
    }

    /// Seed a path counter from the compact historical rolling-window mask.
    ///
    /// The resolver stores the most recent observations as codes (`3` means
    /// qualifying, `0` means missing, and the other codes are
    /// non-qualifying).  Replaying those observations here keeps a forward
    /// simulation continuous at the valuation boundary instead of silently
    /// restarting every trigger at zero.
    pub fn seed_from_counter(&mut self, counter: &TriggerCounterState) {
        if self.rule != counter.rule || self.validate_shape().is_err() {
            return;
        }
        self.reset();
        for qualifying in counter.observations(self.rule) {
            self.append(qualifying);
        }
    }

    /// Observe transactionally, reporting invalid numbers or missing data under Fail.
    /// Skip leaves the rolling window unchanged; explicit Suspended/NoTrade rows
    /// remain nonqualifying observations, independently of missing-feed policy.
    /// Closes must be finite; conversion price and its threshold product must be
    /// finite and the conversion price positive. Finite close comparisons are unchanged.
    pub fn try_observe(
        &mut self,
        date: Date,
        close: Option<f64>,
        conversion_price: f64,
        status: ObservationStatus,
    ) -> Result<bool, CbDataError> {
        self.validate_shape()?;
        let observation = TriggerObservation::classify(close, conversion_price, status, self.rule)
            .ok_or(CbDataError::InvalidObservation { date })?;
        if observation == TriggerObservation::Missing
            && self.rule.missing_policy == MissingObservationPolicy::Fail
        {
            return Err(CbDataError::MissingObservation { date });
        }
        self.observe_classified(observation);
        Ok(self.active())
    }

    /// Compatibility route: on invalid numbers or missing data under Fail, returns
    /// the unchanged active status without mutation. Use `try_observe` for errors.
    pub fn observe(
        &mut self,
        close: Option<f64>,
        conversion_price: f64,
        status: ObservationStatus,
    ) -> bool {
        if self.validate_shape().is_err() {
            return self.active();
        }
        if let Some(observation) =
            TriggerObservation::classify(close, conversion_price, status, self.rule)
        {
            self.observe_classified(observation);
        }
        self.active()
    }

    fn observe_classified(&mut self, observation: TriggerObservation) {
        if observation != TriggerObservation::Missing
            || self.rule.missing_policy == MissingObservationPolicy::CountAsNonQualifying
        {
            self.append(observation == TriggerObservation::Qualifying);
        }
    }

    fn append(&mut self, qualifying: bool) {
        if self.observations_seen >= self.observations.len() && self.observations[self.cursor] {
            self.qualifying_days = self.qualifying_days.saturating_sub(1);
        }
        self.observations[self.cursor] = qualifying;
        if qualifying {
            self.qualifying_days += 1;
        }
        self.cursor = (self.cursor + 1) % self.observations.len();
        self.observations_seen = self
            .observations_seen
            .checked_add(1)
            .unwrap_or(self.observations.len() + self.cursor);
    }

    pub fn active(&self) -> bool {
        self.observations_seen >= self.rule.required_days
            && self.qualifying_days >= self.rule.required_days
    }

    pub fn reset(&mut self) {
        self.observations.fill(false);
        self.cursor = 0;
        self.qualifying_days = 0;
        self.observations_seen = 0;
    }

    pub fn qualifying_days(&self) -> usize {
        self.qualifying_days
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertibleState {
    pub conversion_ratio: f64,
    pub conversion_price: f64,
    pub outstanding_principal: f64,
    /// Resolved adjusted amortization dates and post-event principal. Dated
    /// storage survives valuation-origin shifts without replaying old fractions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub principal_schedule: Vec<(Date, f64)>,
    pub trigger_counters: Vec<TriggerCounterState>,
    pub soft_call_active: bool,
    #[serde(default)]
    pub reset_active: bool,
    #[serde(default)]
    pub conditional_put_active: bool,
    #[serde(default)]
    pub in_call_waiver: bool,
    pub event_version: EventLedgerVersion,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TriggerCounterKey {
    pub qualifying_days: usize,
    pub window_observations: usize,
    pub active: bool,
    pub required_days: usize,
    pub window_days: usize,
    pub threshold_bits: u64,
    pub direction_code: u8,
    pub missing_policy_code: u8,
    pub window_qualifying_mask: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventStateKey {
    pub valuation_date: Date,
    pub event_version: EventLedgerVersion,
    pub calendar_version: String,
    pub venue_code: String,
    pub conversion_ratio_bits: u64,
    pub conversion_price_bits: u64,
    pub principal_bits: u64,
    pub soft_call_active: bool,
    #[serde(default)]
    pub reset_active: bool,
    #[serde(default)]
    pub conditional_put_active: bool,
    #[serde(default)]
    pub in_call_waiver: bool,
    pub trigger_counters: Vec<TriggerCounterKey>,
}

impl EventStateKey {
    /// Include conversion rights absent from the dated event ledger. Keep the
    /// existing key layout; this is an exact context encoding, not a hash.
    pub(crate) fn with_conversion_context(
        mut self,
        spec: &crate::contract::ConvertibleBondSpec,
    ) -> Self {
        self.event_version.0 = format!(
            "{}|conversion={:?}|transfer_restrictions={:?}",
            self.event_version.0, spec.conversion, spec.transfer_restrictions
        );
        self
    }
}

impl ConvertibleState {
    pub(crate) fn has_no_principal(&self) -> bool {
        self.outstanding_principal == 0.0 && self.conversion_ratio == 0.0
    }

    /// Preserve independently quoted ratio and price through principal/reset changes.
    pub(crate) fn conversion_ratio_multiplier(&self) -> f64 {
        if self.has_no_principal() {
            0.0
        } else {
            self.conversion_ratio / (self.outstanding_principal / self.conversion_price)
        }
    }

    pub fn initial(spec: &ValidatedContractSpec) -> Self {
        Self {
            conversion_ratio: spec.spec.conversion.initial_ratio,
            conversion_price: spec.spec.conversion.initial_price,
            outstanding_principal: spec.spec.face_per_unit,
            principal_schedule: Vec::new(),
            trigger_counters: Vec::new(),
            soft_call_active: false,
            reset_active: false,
            conditional_put_active: false,
            in_call_waiver: false,
            event_version: EventLedgerVersion("event-ledger-unresolved".into()),
        }
    }

    pub fn key(
        &self,
        valuation_date: Date,
        calendar_version: impl Into<String>,
        venue_code: impl Into<String>,
    ) -> EventStateKey {
        EventStateKey {
            valuation_date,
            event_version: self.event_version.clone(),
            calendar_version: calendar_version.into(),
            venue_code: venue_code.into(),
            conversion_ratio_bits: self.conversion_ratio.to_bits(),
            conversion_price_bits: self.conversion_price.to_bits(),
            principal_bits: self.outstanding_principal.to_bits(),
            soft_call_active: self.soft_call_active,
            reset_active: self.reset_active,
            conditional_put_active: self.conditional_put_active,
            in_call_waiver: self.in_call_waiver,
            trigger_counters: self
                .trigger_counters
                .iter()
                .map(TriggerCounterState::key)
                .collect(),
        }
    }
}

impl TriggerCounterState {
    /// Decode oldest to newest; legacy Skip masks may still contain code zero.
    pub(crate) fn observations(
        &self,
        rule: TriggerRule,
    ) -> impl DoubleEndedIterator<Item = bool> + '_ {
        let mask = if self.rule == rule && self.window_qualifying_mask.len() <= rule.window_days {
            &self.window_qualifying_mask[..]
        } else {
            &[]
        };
        mask.iter().filter_map(move |code| {
            (!(*code == TriggerObservation::Missing as u8
                && rule.missing_policy == MissingObservationPolicy::Skip))
                .then_some(*code == TriggerObservation::Qualifying as u8)
        })
    }

    fn key(&self) -> TriggerCounterKey {
        TriggerCounterKey {
            qualifying_days: self.qualifying_days,
            window_observations: self.window_observations,
            active: self.active,
            required_days: self.rule.required_days,
            window_days: self.rule.window_days,
            threshold_bits: self.rule.threshold.to_bits(),
            direction_code: self.rule.direction.code(),
            missing_policy_code: self.rule.missing_policy.code(),
            window_qualifying_mask: self.window_qualifying_mask.clone(),
        }
    }
}

#[derive(Clone, Copy)]
struct HistoricalObservation {
    date: Date,
    close: Option<f64>,
    conversion_price: f64,
    status: ObservationStatus,
}

pub(crate) fn reset_conversion_price(
    spec: &ValidatedContractSpec,
    reset: &crate::contract::ResetRule,
    prevailing: f64,
) -> f64 {
    project_reset_price(
        reset.reset_price,
        reset
            .lower_bound
            .max(reset.effective_floor())
            .max(reset.floor_ratio.unwrap_or(0.0) * spec.spec.conversion.initial_price),
        reset.upper_bound,
        prevailing,
        spec.spec.conversion_settlement.price_decimals,
    )
    .unwrap_or(prevailing)
}

pub fn replay_historical(
    spec: &ValidatedContractSpec,
    input: &CbHistoricalState<'_>,
    valuation_date: Date,
) -> Result<(ConvertibleState, Vec<TriggerAuditEntry>), CbDataError> {
    replay_historical_with_options(spec, input, valuation_date, true)
}

pub(crate) fn replay_historical_with_options(
    spec: &ValidatedContractSpec,
    input: &CbHistoricalState<'_>,
    valuation_date: Date,
    record_audit: bool,
) -> Result<(ConvertibleState, Vec<TriggerAuditEntry>), CbDataError> {
    let observed_cutoff = input
        .observed_at
        .to_utc_nanos()
        .map_err(|_| CbDataError::InvalidTimestamp)?;
    let mut state = ConvertibleState::initial(spec);
    let mut corporate_actions = input.corporate_actions.iter().collect::<Vec<_>>();
    corporate_actions.sort_by(|left, right| {
        left.date()
            .cmp(&right.date())
            .then(left.canonical_rank().cmp(&right.canonical_rank()))
            .then(left.source_id().cmp(right.source_id()))
    });

    for (index, action) in corporate_actions.iter().enumerate() {
        if action.validate().is_err()
            || action.date() < spec.spec.issue_date
            || action.date() > spec.spec.maturity_date
        {
            return Err(CbDataError::InvalidObservation {
                date: action.date(),
            });
        }
        if corporate_actions[index + 1..]
            .iter()
            .take_while(|other| other.date() == action.date())
            .any(|other| action.conflicts_on_same_date(other))
        {
            return Err(CbDataError::ConflictingObservation {
                date: action.date(),
            });
        }
    }

    let mut previous_date = None;
    let mut prevailing_close = None;
    let mut action_idx = 0usize;
    let mut observations = Vec::with_capacity(input.closes.len());
    let mut audit = if record_audit {
        Vec::with_capacity(input.closes.len())
    } else {
        Vec::new()
    };
    for close in input.closes {
        if close.date < spec.spec.issue_date {
            return Err(CbDataError::InvalidObservation { date: close.date });
        }
        let close_observed_at = close
            .observed_at
            .to_utc_nanos()
            .map_err(|_| CbDataError::InvalidTimestamp)?;
        if close
            .close
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(CbDataError::InvalidObservation { date: close.date });
        }
        if let Some(published_at) = &close.published_at {
            let published_nanos = published_at
                .to_utc_nanos()
                .map_err(|_| CbDataError::InvalidTimestamp)?;
            if published_nanos > observed_cutoff {
                return Err(CbDataError::LookAhead);
            }
        }
        if close.date > valuation_date
            || close.effective_at.is_some_and(|date| date > valuation_date)
        {
            return Err(CbDataError::LookAhead);
        }
        if previous_date.is_some_and(|previous| close.date == previous) {
            return Err(CbDataError::ConflictingObservation { date: close.date });
        }
        if previous_date.is_some_and(|previous| close.date < previous) {
            return Err(CbDataError::NonChronological);
        }
        if close_observed_at > observed_cutoff {
            return Err(CbDataError::LookAhead);
        }

        // On the first close, actions at or before that close are all applied
        // before evaluating its trigger observation.  Thereafter only actions
        // strictly after the prior close and at or before this close are new.
        while action_idx < corporate_actions.len()
            && corporate_actions[action_idx].date() <= close.date
        {
            apply_action(
                &mut state,
                spec,
                corporate_actions[action_idx],
                &mut prevailing_close,
            )?;
            action_idx += 1;
        }
        let observation = HistoricalObservation {
            date: close.date,
            close: close.close,
            conversion_price: state.conversion_price,
            status: close.status,
        };
        // Tape-level completeness remains stricter than per-rule observation eligibility.
        if (close.status == ObservationStatus::Missing || close.close.is_none())
            && matches!(
                input.missing_observation_policy,
                MissingObservationPolicy::Fail
            )
        {
            return Err(CbDataError::MissingObservation { date: close.date });
        }
        let classified = TriggerObservation::classify(
            close.close,
            state.conversion_price,
            close.status,
            TriggerRule::default(),
        )
        .ok_or(CbDataError::InvalidObservation { date: close.date })?;
        if record_audit {
            audit.push(TriggerAuditEntry {
                date: close.date,
                close: close.close,
                conversion_price: state.conversion_price,
                qualifying: classified == TriggerObservation::Qualifying,
                status: close.status,
                reason: classified
                    .reason(input.missing_observation_policy)
                    .to_owned(),
            });
        }
        observations.push(observation);
        previous_date = Some(close.date);
        if matches!(
            close.status,
            ObservationStatus::Traded | ObservationStatus::LimitHit
        ) && let Some(spot) = close.close.filter(|spot| *spot > 0.0)
        {
            prevailing_close = Some(spot);
        }
    }

    // A historical tape can legitimately stop before the valuation date. Any
    // dated corporate actions between the last close and valuation still
    // change the state used for pricing.
    while action_idx < corporate_actions.len()
        && corporate_actions[action_idx].date() <= valuation_date
    {
        apply_action(
            &mut state,
            spec,
            corporate_actions[action_idx],
            &mut prevailing_close,
        )?;
        action_idx += 1;
    }

    let latest_reset = corporate_actions
        .iter()
        .filter_map(|action| match action {
            CorporateAction::DownwardReset { effective_date, .. }
                if *effective_date <= valuation_date =>
            {
                Some(*effective_date)
            }
            _ => None,
        })
        .max();
    state.in_call_waiver = spec.spec.issuer_calls.iter().any(|call| {
        call.call_waivers
            .iter()
            .any(|w| valuation_date >= w.start_date && valuation_date <= w.end_date)
    });
    let call_counters = spec
        .spec
        .issuer_calls
        .iter()
        .filter(|call| call.trigger.is_some())
        .map(|call| {
            build_counter(
                call.trigger.unwrap(),
                &observations,
                None,
                Some((call.observation_start(valuation_date), call.end_date)),
                valuation_date,
                record_audit,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let reset_counters = spec
        .spec
        .resets
        .iter()
        .filter_map(|reset| reset.trigger)
        .map(|rule| {
            build_counter(
                rule,
                &observations,
                latest_reset,
                None,
                valuation_date,
                record_audit,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let put_counters = spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| put.trigger.map(|rule| (rule, put.start_date, put.end_date)))
        .map(|(rule, start, end)| {
            build_counter(
                rule,
                &observations,
                None,
                Some((start, end)),
                valuation_date,
                record_audit,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    state.soft_call_active = call_counters.iter().any(|counter| counter.active);
    state.reset_active = reset_counters.iter().any(|counter| counter.active);
    state.conditional_put_active = put_counters.iter().any(|counter| counter.active);
    state.trigger_counters = call_counters;
    state.trigger_counters.extend(reset_counters);
    state.trigger_counters.extend(put_counters);
    Ok((state, audit))
}

fn apply_action(
    state: &mut ConvertibleState,
    spec: &ValidatedContractSpec,
    action: &CorporateAction,
    prevailing_spot: &mut Option<f64>,
) -> Result<(), CbDataError> {
    if let CorporateAction::PartialRedemption { fraction, .. } = action {
        state.outstanding_principal *= 1.0 - fraction;
        state.conversion_ratio *= 1.0 - fraction;
    } else {
        let principal_fraction = state.outstanding_principal / spec.spec.face_per_unit;
        let mut ratio = state.conversion_ratio / principal_fraction;
        try_apply_corporate_action_to_terms(
            spec,
            &mut state.conversion_price,
            &mut ratio,
            action,
            *prevailing_spot,
        )
        .map_err(|error| match error {
            CbStateError::MissingDividendReference { date } => {
                CbDataError::MissingObservation { date }
            }
            _ => CbDataError::InvalidObservation {
                date: action.date(),
            },
        })?;
        state.conversion_ratio = ratio * principal_fraction;
    }
    if [
        state.outstanding_principal,
        state.conversion_price,
        state.conversion_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(CbDataError::InvalidObservation {
            date: action.date(),
        });
    }
    *prevailing_spot =
        prevailing_spot.map(|spot| crate::resolve::corporate_action_spot(spot, action));
    Ok(())
}

/// Checked corporate-action failures, separate from the legacy infallible API.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum CbStateError {
    #[error("missing positive finite cum-dividend spot for {date:?}")]
    MissingDividendReference { date: Date },
    #[error("non-positive or non-finite conversion terms for {date:?}")]
    InvalidTerms { date: Date },
    #[error("invalid corporate action for {date:?}")]
    InvalidCorporateAction { date: Date },
}

/// Atomically adjust terms; proportional EB dividends require a known reference.
pub fn try_apply_corporate_action_to_terms(
    spec: &ValidatedContractSpec,
    conversion_price: &mut f64,
    conversion_ratio: &mut f64,
    action: &CorporateAction,
    cum_dividend_spot: Option<f64>,
) -> Result<(), CbStateError> {
    action
        .validate()
        .map_err(|_| CbStateError::InvalidCorporateAction {
            date: action.date(),
        })?;
    let valid = |price: f64, ratio: f64| {
        price.is_finite() && price > 0.0 && ratio.is_finite() && ratio > 0.0
    };
    if !valid(*conversion_price, *conversion_ratio) {
        return Err(CbStateError::InvalidTerms {
            date: action.date(),
        });
    }
    if matches!(
        spec.spec.instrument_class,
        crate::contract::InstrumentClass::Exchangeable
    ) && spec.spec.conversion.exchangeable_dividend_rule
        == ExchangeableDividendRule::ProportionalSpot
        && matches!(action, CorporateAction::Dividend { .. })
        && !cum_dividend_spot.is_some_and(|spot| spot.is_finite() && spot > 0.0)
    {
        return Err(CbStateError::MissingDividendReference {
            date: action.date(),
        });
    }
    let (mut price, mut ratio) = (*conversion_price, *conversion_ratio);
    apply_corporate_action_terms_with_spot(spec, &mut price, &mut ratio, action, cum_dividend_spot);
    if !valid(price, ratio) {
        return Err(CbStateError::InvalidTerms {
            date: action.date(),
        });
    }
    *conversion_price = price;
    *conversion_ratio = ratio;
    Ok(())
}

/// Apply the CSRC conversion-price/ratio transform for one corporate action.
///
/// This is shared by historical replay and both deterministic pricing
/// backends so future conversion terms cannot drift between state and model
/// implementations.
pub(crate) fn apply_corporate_action_terms(
    spec: &ValidatedContractSpec,
    conversion_price: &mut f64,
    conversion_ratio: &mut f64,
    action: &CorporateAction,
) {
    apply_corporate_action_terms_with_spot(spec, conversion_price, conversion_ratio, action, None);
}

fn reprice_ratio(face: f64, old_price: f64, old_ratio: f64, new_price: f64) -> f64 {
    let multiplier = old_ratio / (face / old_price);
    let ratio = multiplier * (face / new_price);
    if ratio.is_normal() || old_ratio == 0.0 {
        ratio
    } else {
        // The face cancels even if a nominal conversion ratio overflows.
        (ql_ad::ScaledJetCoeff::from_f64(old_ratio) * old_price / new_price).to_f64()
    }
}

pub(crate) fn apply_dividend_terms(
    spec: &ValidatedContractSpec,
    conversion_price: &mut f64,
    conversion_ratio: &mut f64,
    amount: f64,
    cum_dividend_spot: Option<f64>,
) {
    if !amount.is_finite() {
        return;
    }
    let old_price = *conversion_price;
    let adjusted = if matches!(
        spec.spec.instrument_class,
        crate::contract::InstrumentClass::Exchangeable
    ) && spec.spec.conversion.exchangeable_dividend_rule
        == ExchangeableDividendRule::ProportionalSpot
    {
        let spot = cum_dividend_spot
            .filter(|spot| spot.is_finite() && *spot > 0.0)
            .unwrap_or(*conversion_price);
        let ex_spot = (spot - amount).max(0.0);
        let product = old_price * ex_spot;
        if product.is_normal() || ex_spot == 0.0 {
            product / spot
        } else {
            (ql_ad::ScaledJetCoeff::from_f64(old_price) * ex_spot / spot).to_f64()
        }
    } else {
        *conversion_price - amount
    };
    let floor = anti_dilution_floor(spec);
    *conversion_price = round_half_up_decimals(
        adjusted.max(floor),
        spec.spec.conversion_settlement.price_decimals,
    )
    .max(floor);
    *conversion_ratio = reprice_ratio(
        spec.spec.face_per_unit,
        old_price,
        *conversion_ratio,
        *conversion_price,
    );
}

pub(crate) fn apply_corporate_action_terms_with_spot(
    spec: &ValidatedContractSpec,
    conversion_price: &mut f64,
    conversion_ratio: &mut f64,
    action: &CorporateAction,
    cum_dividend_spot: Option<f64>,
) {
    let decimals = spec.spec.conversion_settlement.price_decimals;
    let old_price = *conversion_price;
    *conversion_price = match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } => {
            return apply_dividend_terms(
                spec,
                conversion_price,
                conversion_ratio,
                *amount_per_share,
                cum_dividend_spot,
            );
        }
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. }
            if factor.is_finite() && *factor > 0.0 =>
        {
            round_half_up_decimals(old_price / *factor, decimals).max(f64::MIN_POSITIVE)
        }
        CorporateAction::DownwardReset { new_price, .. }
            if new_price.is_finite() && *new_price > 0.0 =>
        {
            project_reset_price(
                *new_price,
                statutory_floor_for(spec),
                None,
                old_price,
                decimals,
            )
            .unwrap_or(old_price)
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
        } if price.is_finite() && issued.is_finite() && *issued >= 0.0 => round_half_up_decimals(
            crate::resolve::corporate_action_spot(old_price, action),
            decimals,
        )
        .max(f64::MIN_POSITIVE),
        CorporateAction::EquityDistribution {
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            ..
        } if cash_dividend_per_share.is_finite()
            && bonus_share_rate.is_finite()
            && new_share_rate.is_finite()
            && new_share_price.is_finite()
            && *bonus_share_rate >= 0.0
            && *new_share_rate >= 0.0 =>
        {
            round_half_up_decimals(
                crate::resolve::corporate_action_spot(old_price, action),
                decimals,
            )
            .max(anti_dilution_floor(spec))
            .max(f64::MIN_POSITIVE)
        }
        _ => return,
    };
    *conversion_ratio = reprice_ratio(
        spec.spec.face_per_unit,
        old_price,
        *conversion_ratio,
        *conversion_price,
    );
}

fn build_counter(
    rule: TriggerRule,
    observations: &[HistoricalObservation],
    reset_after: Option<Date>,
    eligible_window: Option<(Date, Date)>,
    valuation_date: Date,
    record_audit: bool,
) -> Result<TriggerCounterState, CbDataError> {
    // Seed consumers use masks even when inactive: only live partial history
    // belongs in numerical state, not observations from a different dated window.
    if eligible_window.is_some_and(|(start, end)| valuation_date < start || valuation_date > end) {
        return Ok(TriggerCounterState {
            rule,
            qualifying_days: 0,
            window_observations: 0,
            active: false,
            window_qualifying_mask: Vec::new(),
            audit: Vec::new(),
        });
    }
    let start_cutoff = reset_after
        .into_iter()
        .chain(eligible_window.map(|(start, _)| start))
        .max();
    let end_cutoff = eligible_window.map(|(_, end)| end);
    let mut window = Vec::with_capacity(observations.len().min(rule.window_days));
    // Select the eligible stream before taking its tail. Fail is checked only in
    // this retained window; the independent tape-level validation has already run.
    for entry in observations.iter().rev().filter(|entry| {
        start_cutoff.is_none_or(|date| entry.date >= date)
            && end_cutoff.is_none_or(|date| entry.date <= date)
    }) {
        let classified =
            TriggerObservation::classify(entry.close, entry.conversion_price, entry.status, rule)
                .ok_or(CbDataError::InvalidObservation { date: entry.date })?;
        if classified == TriggerObservation::Missing
            && rule.missing_policy == MissingObservationPolicy::Skip
        {
            continue;
        }
        window.push((entry, classified));
        if window.len() >= rule.window_days {
            break;
        }
    }
    window.reverse();
    let mut window_qualifying_mask = Vec::with_capacity(window.len());
    let mut audit = if record_audit {
        Vec::with_capacity(window.len())
    } else {
        Vec::new()
    };
    let mut qualifying_days = 0;
    for (entry, classified) in window {
        if classified == TriggerObservation::Missing
            && rule.missing_policy == MissingObservationPolicy::Fail
        {
            return Err(CbDataError::MissingObservation { date: entry.date });
        }
        let qualifying = classified == TriggerObservation::Qualifying;
        qualifying_days += usize::from(qualifying);
        window_qualifying_mask.push(classified as u8);
        if record_audit {
            audit.push(TriggerAuditEntry {
                date: entry.date,
                close: entry.close,
                conversion_price: entry.conversion_price,
                qualifying,
                status: entry.status,
                reason: classified.reason(rule.missing_policy).to_owned(),
            });
        }
    }
    Ok(TriggerCounterState {
        rule,
        qualifying_days,
        window_observations: window_qualifying_mask.len(),
        active: qualifying_days >= rule.required_days,
        window_qualifying_mask,
        audit,
    })
}

pub fn round_half_up_decimals(value: f64, decimals: u8) -> f64 {
    ql_instruments::round_half_up_decimals(value, u32::from(decimals))
}

pub fn round_adjusted_conversion_price(value: f64, decimals: u8) -> f64 {
    round_half_up_decimals(value, decimals)
}

fn statutory_floor_for(spec: &ValidatedContractSpec) -> f64 {
    spec.spec
        .resets
        .iter()
        .map(|reset| reset.effective_floor())
        .fold(0.0, f64::max)
}

fn anti_dilution_floor(spec: &ValidatedContractSpec) -> f64 {
    if spec.spec.conversion_settlement.price_decimals == 2 {
        0.01
    } else {
        f64::MIN_POSITIVE
    }
}

/// Exact quotient/remainder of the shortest round-trip decimal representation.
/// Unlike an epsilon, this preserves inputs immediately below a monetary tick.
pub(crate) fn decimal_ratio(value: f64) -> Option<(u128, u128)> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let text = value.to_string();
    let (mantissa, exponent) = text
        .split_once('e')
        .map_or(Some((text.as_str(), 0i32)), |(m, e)| {
            e.parse::<i32>().ok().map(|e| (m, e))
        })?;
    let places = mantissa.split_once('.').map_or(0, |(_, f)| f.len() as i32);
    let digits = mantissa.replace('.', "").parse::<u128>().ok()?;
    let power = places - exponent;
    if power >= 0 {
        Some((digits, 10u128.checked_pow(power as u32)?))
    } else {
        Some((digits.checked_mul(10u128.checked_pow((-power) as u32)?)?, 1))
    }
}

pub(crate) fn tick_quotient(value: f64, decimals: u8) -> Option<(u128, u128, u128)> {
    let (n, d) = decimal_ratio(value)?;
    let n = n.checked_mul(10u128.checked_pow(u32::from(decimals))?)?;
    Some((n / d, n % d, d))
}

/// Nearest candidate, upward legal floor, downward cap. None means no lawful reduction.
pub fn project_reset_price(
    candidate: f64,
    floor: f64,
    cap: Option<f64>,
    prevailing: f64,
    decimals: u8,
) -> Option<f64> {
    if cap.is_some_and(|cap| !cap.is_finite() || cap <= 0.0) {
        return None;
    }
    let scale = 10u128.checked_pow(u32::from(decimals))?;
    let (q, r, _) = tick_quotient(floor, decimals)?;
    let floor_ticks = q.checked_add(u128::from(r != 0))?;
    let (q, r, d) = tick_quotient(candidate, decimals)?;
    let rounded = q.checked_add(u128::from(r >= d.div_ceil(2)))?;
    let (cap_ticks, _, _) = tick_quotient(cap.unwrap_or(prevailing).min(prevailing), decimals)?;
    if floor_ticks > cap_ticks {
        return None;
    }
    let ticks = rounded.max(floor_ticks).min(cap_ticks);
    let price = ticks as f64 / scale as f64;
    (price > 0.0 && price < prevailing).then_some(price)
}

pub(crate) fn whole_share_entitlement(
    units: f64,
    principal: f64,
    strike: f64,
) -> Option<(u64, f64)> {
    let (un, ud) = decimal_ratio(units)?;
    let (pn, pd) = decimal_ratio(principal)?;
    fractional_entitlement(&[un, pn], &[ud, pd], strike, None)
}

fn product(factors: &[u128]) -> Option<u128> {
    factors.iter().copied().try_fold(1u128, u128::checked_mul)
}

// Several decimal factors can exceed 128 bits even on a small position.
// Keep the products unreduced until the single division or remainder.
fn wide_product(ns: &[u128], ds: &[u128]) -> Option<num_rational::BigRational> {
    if ds.contains(&0) {
        return None;
    }
    Some(num_rational::BigRational::new_raw(
        ns.iter().fold(1.into(), |p, &n| p * n),
        ds.iter().fold(1.into(), |p, &d| p * d),
    ))
}

/// Convert a monetary product to whole shares and residual principal.
/// For an amount N/D and strike K/L, cash is (NL mod DK) / DL.
pub(crate) fn fractional_entitlement(
    ns: &[u128],
    ds: &[u128],
    strike: f64,
    extra_shares: Option<(f64, f64)>,
) -> Option<(u64, f64)> {
    use num_rational::{BigRational, Ratio};
    use num_traits::{ToPrimitive, Zero};
    let (kn, kd) = decimal_ratio(strike)?;
    if kn == 0 || ds.contains(&0) {
        return None;
    }
    if extra_shares.is_none()
        && let Some(n) = product(ns).and_then(|n| n.checked_mul(kd))
        && let Some(d) = product(ds)
        && let (Some(den), Some(scale)) = (d.checked_mul(kn), d.checked_mul(kd))
    {
        let cash = Ratio::new_raw(n % den, scale).to_f64()?;
        return Some((u64::try_from(n / den).ok()?, cash));
    }
    let mut amount = wide_product(ns, ds)?;
    if let Some((units, ratio)) = extra_shares {
        // Add the strike value of all extra shares before rounding the position.
        let (un, ud) = decimal_ratio(units)?;
        let (rn, rd) = decimal_ratio(ratio)?;
        amount += wide_product(&[un, rn, kn], &[ud, rd, kd])?;
    }
    let (n, d) = amount.into_raw();
    let (n, den) = (n * kd, &d * kn);
    let shares = (&n / &den).to_u64()?;
    let cash = BigRational::new_raw(n % den, d * kd);
    let residual = cash.to_f64()?;
    // Zero cash certifies a whole-share entitlement to the slice pricer.
    (residual != 0. || cash.is_zero()).then_some((shares, residual))
}

/// Multiply canonical decimal factors before one downward cash-settlement rounding.
pub(crate) fn rational_product_floor(numerators: &[u128], denominators: &[u128]) -> Option<u128> {
    use num_traits::ToPrimitive;
    if let (Some(n), Some(d)) = (product(numerators), product(denominators)) {
        return n.checked_div(d);
    }
    wide_product(numerators, denominators)?.to_u128()
}

pub(crate) fn cash_proceeds_fen(quantity: u64, price: f64, haircut: f64) -> Option<u128> {
    let (pn, pd) = decimal_ratio(price)?;
    let (hn, hd) = decimal_ratio(haircut)?;
    rational_product_floor(
        &[u128::from(quantity), pn, hd.checked_sub(hn)?, 100],
        &[pd, hd],
    )
}

/// Compare gross sources and uses without overflowing their cancelling totals.
pub(crate) fn exact_balance_residual(positive: &[u128], negative: &[u128]) -> Option<i128> {
    let mut sources = positive.iter().copied();
    let mut available = 0;
    for (i, &payment) in negative.iter().enumerate() {
        let mut amount = payment;
        while amount > available {
            amount -= available;
            let Some(source) = sources.next() else {
                return negative[i + 1..].iter().copied().try_fold(
                    0i128.checked_sub_unsigned(amount)?,
                    i128::checked_sub_unsigned,
                );
            };
            available = source;
        }
        available -= amount;
    }
    sources.try_fold(i128::try_from(available).ok()?, i128::checked_add_unsigned)
}
