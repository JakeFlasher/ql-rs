//! Bounded, discrete-close reference games and self-financing hedge books.
//!
//! Histories are exact; the equity model is a lazy CRR chain (ordinary CRR for
//! equal time intervals). No independent trigger probabilities are multiplied.
//! Governance uses supplied legal floors/commitment lengths, not a legal calendar
//! approximation hidden in the solver. Prices and cashflows are per CB unit.
use crate::{
    CbPricingError, ConvertibleMarketSnapshot, CorporateAction, Date, EventKind,
    ExerciseConflictPriority, InstrumentClass, MissingObservationPolicy, ResolvedConvertibleBond,
    TriggerRule,
};
use std::collections::{BTreeMap, BTreeSet};

// Time-grid allocation bound; rollback itself uses an explicit work stack.
const MAX_GAME_STEPS: usize = 4096;

fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

fn finite(values: &[f64]) -> Result<(), CbPricingError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

fn valid_curve_nodes(times: &[f64], values: &[f64], positive: bool) -> bool {
    !times.is_empty()
        && times.len() == values.len()
        && times.iter().all(|x| x.is_finite() && *x > 0.0)
        && times.windows(2).all(|w| w[0] < w[1])
        && values
            .iter()
            .all(|x| x.is_finite() && if positive { *x > 0.0 } else { *x >= 0.0 })
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointClauseReferenceConfig {
    /// Maximum nodes on the symmetric log-spot axis; never silently clips tails.
    pub spot_nodes: usize,
    pub max_window_days: u8,
    /// Total visited time/spot/strike/history/governance states, not a dense product.
    pub max_joint_states: usize,
    /// Minimum diffusion frequency; every exchange close is retained.
    /// At most 4096 intervals are admitted; reachable states have a separate budget.
    pub steps_per_year: usize,
}

impl Default for JointClauseReferenceConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 513,
            max_window_days: 8,
            max_joint_states: 250_000,
            steps_per_year: 252,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointClauseReferenceResult {
    pub total_price: f64,
    pub cash_bond_component: f64,
    pub equity_component: f64,
    pub joint_state_count: usize,
    pub call_active_at_spot: bool,
    pub put_active_at_spot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IssuerGovernanceAction {
    Continue,
    AnnounceCall,
    WaiveCall { waiver_trading_days: usize },
    ProposeReset { new_conversion_price: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolderGovernanceAction {
    Continue,
    Convert,
    DeclarePut,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShareholderVoteStructure {
    /// Stakes are fractions of all existing shares. The controller attends.
    pub controlling_stake: f64,
    pub controlling_holds_cb: bool,
    pub minority_attending_stake: f64,
    /// Fraction of attending minority shares whose owners hold any of this CB.
    pub minority_holds_cb_fraction: f64,
}

impl Default for ShareholderVoteStructure {
    fn default() -> Self {
        Self {
            controlling_stake: 0.4,
            controlling_holds_cb: false,
            minority_attending_stake: 0.4,
            minority_holds_cb_fraction: 0.0,
        }
    }
}

impl ShareholderVoteStructure {
    fn eligible_dyadic_stakes(&self) -> Result<[DyadicWide; 2], CbPricingError> {
        let Some(controlling) = dyadic_stake(self.controlling_stake) else {
            return Err(invalid(
                "invalid shareholder attendance/CB ownership fractions",
            ));
        };
        let Some(minority) = dyadic_stake(self.minority_attending_stake) else {
            return Err(invalid(
                "invalid shareholder attendance/CB ownership fractions",
            ));
        };
        let Some(cb_fraction) = dyadic_stake(self.minority_holds_cb_fraction) else {
            return Err(invalid(
                "invalid shareholder attendance/CB ownership fractions",
            ));
        };
        let minority_not_cb = Dyadic1074::one().sub(cb_fraction);
        Ok([
            if self.controlling_holds_cb {
                DyadicWide::zero()
            } else {
                controlling.to_wide()
            },
            minority.mul(minority_not_cb),
        ])
    }

    fn eligible_stakes(&self) -> Result<[f64; 2], CbPricingError> {
        if [
            self.controlling_stake,
            self.minority_attending_stake,
            self.minority_holds_cb_fraction,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
            || !dyadic_attendance_within_issued(
                self.controlling_stake,
                self.minority_attending_stake,
            )?
        {
            return Err(invalid(
                "invalid shareholder attendance/CB ownership fractions",
            ));
        }
        Ok([
            if self.controlling_holds_cb {
                0.0
            } else {
                self.controlling_stake
            },
            self.minority_attending_stake * (1.0 - self.minority_holds_cb_fraction),
        ])
    }

    /// Art. 10 recusal removes CB owners from BOTH votes and the denominator.
    /// Indifference is a no vote; no eligible attendance cannot approve a reset.
    pub fn approves_reset(
        &self,
        controlling_wealth_gain: f64,
        minority_wealth_gain: f64,
    ) -> Result<bool, CbPricingError> {
        if !controlling_wealth_gain.is_finite() || !minority_wealth_gain.is_finite() {
            return Err(invalid("non-finite shareholder continuation wealth"));
        }
        self.eligible_stakes()?;
        Ok(vote_outcome_exact(
            self.eligible_dyadic_stakes()?,
            [controlling_wealth_gain > 0.0, minority_wealth_gain > 0.0],
        ))
    }
}

const DYADIC_BASE_LIMBS: usize = 18;
const DYADIC_WIDE_LIMBS: usize = 36;
const DYADIC_SCALE_BITS: usize = 1074;

/// A non-negative finite IEEE-754 value represented as `mantissa / 2^shift`.
/// The signed shift is needed by the coupled-game attendance check, whose
/// share counts are not restricted to `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DyadicParts {
    mantissa: u64,
    shift: i32,
}

/// An exact `[0, 1]` dyadic on a fixed `2^-1074` grid.  Eighteen limbs give
/// 1152 bits, enough for the `2^1074` representation of one and additions of
/// two admissible stakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dyadic1074([u64; DYADIC_BASE_LIMBS]);

/// Exact vote products on a `2^-2148` grid, also used for aligned dyadic
/// comparisons. The 2304-bit allocation covers both without overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DyadicWide([u64; DYADIC_WIDE_LIMBS]);

impl Dyadic1074 {
    fn zero() -> Self {
        Self([0; DYADIC_BASE_LIMBS])
    }

    fn one() -> Self {
        let mut out = [0; DYADIC_BASE_LIMBS];
        let limb = DYADIC_SCALE_BITS / 64;
        let bit = DYADIC_SCALE_BITS % 64;
        out[limb] = 1u64 << bit;
        Self(out)
    }

    fn from_parts(parts: DyadicParts) -> Option<Self> {
        if parts.mantissa == 0 {
            return Some(Self::zero());
        }
        if !(0..=DYADIC_SCALE_BITS as i32).contains(&parts.shift) {
            return None;
        }
        let mut out = [0; DYADIC_BASE_LIMBS];
        let shift = DYADIC_SCALE_BITS - parts.shift as usize;
        add_shifted_u64(&mut out, parts.mantissa, shift);
        Some(Self(out))
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0; DYADIC_BASE_LIMBS];
        let mut carry = 0u128;
        for (i, slot) in out.iter_mut().enumerate() {
            let value = u128::from(self.0[i]) + u128::from(rhs.0[i]) + carry;
            *slot = value as u64;
            carry = value >> 64;
        }
        debug_assert_eq!(carry, 0);
        Self(out)
    }

    fn sub(self, rhs: Self) -> Self {
        debug_assert!(self >= rhs);
        let mut out = [0; DYADIC_BASE_LIMBS];
        let mut borrow = 0u64;
        for (i, slot) in out.iter_mut().enumerate() {
            let (value, first_borrow) = self.0[i].overflowing_sub(rhs.0[i]);
            let (value, second_borrow) = value.overflowing_sub(borrow);
            *slot = value;
            borrow = u64::from(first_borrow || second_borrow);
        }
        debug_assert_eq!(borrow, 0);
        Self(out)
    }

    fn to_wide(self) -> DyadicWide {
        let mut out = [0; DYADIC_WIDE_LIMBS];
        for (i, limb) in self.0.into_iter().enumerate() {
            add_shifted_u64(&mut out, limb, i * 64 + DYADIC_SCALE_BITS);
        }
        DyadicWide(out)
    }

    fn mul(self, rhs: Self) -> DyadicWide {
        let mut out = [0; DYADIC_WIDE_LIMBS];
        for (i, &left) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &right) in rhs.0.iter().enumerate() {
                let index = i + j;
                let product = u128::from(left) * u128::from(right) + u128::from(out[index]) + carry;
                out[index] = product as u64;
                carry = product >> 64;
            }
            let mut index = i + DYADIC_BASE_LIMBS;
            while carry != 0 {
                debug_assert!(index < DYADIC_WIDE_LIMBS);
                let (value, overflow) = out[index].overflowing_add(carry as u64);
                out[index] = value;
                carry = (carry >> 64) + u128::from(overflow);
                index += 1;
            }
        }
        Self::mul_wide(out)
    }

    fn mul_wide(limbs: [u64; DYADIC_WIDE_LIMBS]) -> DyadicWide {
        DyadicWide(limbs)
    }
}

impl DyadicWide {
    fn zero() -> Self {
        Self([0; DYADIC_WIDE_LIMBS])
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0; DYADIC_WIDE_LIMBS];
        let mut carry = 0u128;
        for (i, slot) in out.iter_mut().enumerate() {
            let value = u128::from(self.0[i]) + u128::from(rhs.0[i]) + carry;
            *slot = value as u64;
            carry = value >> 64;
        }
        debug_assert_eq!(carry, 0);
        Self(out)
    }

    fn mul_small(self, factor: u64) -> Self {
        let mut out = [0; DYADIC_WIDE_LIMBS];
        let mut carry = 0u128;
        for (i, slot) in out.iter_mut().enumerate() {
            let value = u128::from(self.0[i]) * u128::from(factor) + carry;
            *slot = value as u64;
            carry = value >> 64;
        }
        debug_assert_eq!(carry, 0);
        Self(out)
    }

    fn is_zero(self) -> bool {
        self.0.iter().all(|limb| *limb == 0)
    }
}

impl PartialOrd for Dyadic1074 {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(rhs))
    }
}

impl Ord for Dyadic1074 {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(rhs.0.iter().rev())
    }
}

impl PartialOrd for DyadicWide {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(rhs))
    }
}

impl Ord for DyadicWide {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(rhs.0.iter().rev())
    }
}

fn add_shifted_u64<const N: usize>(out: &mut [u64; N], value: u64, shift: usize) {
    if value == 0 {
        return;
    }
    let limb = shift / 64;
    let bit = shift % 64;
    debug_assert!(limb < N);
    let shifted = u128::from(value) << bit;
    let mut carry = shifted;
    let mut index = limb;
    while carry != 0 {
        debug_assert!(index < N);
        let value = u128::from(out[index]) + (carry as u64 as u128);
        out[index] = value as u64;
        carry = (carry >> 64) + (value >> 64);
        index += 1;
    }
}

// Three finite dyadic factors need a 2^-3222 grid. The largest finite
// share count adds at most 1024 integer bits; 68 limbs include tally headroom.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExactVoteCount([u64; 68]);
impl PartialOrd for ExactVoteCount {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ExactVoteCount {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }
}
impl ExactVoteCount {
    fn zero() -> Self {
        Self([0; 68])
    }
    fn positive(&self) -> bool {
        self.0.iter().any(|x| *x != 0)
    }
    fn add(&mut self, other: &Self) -> Result<(), CbPricingError> {
        let mut carry = 0u128;
        for (a, b) in self.0.iter_mut().zip(other.0) {
            let n = u128::from(*a) + u128::from(b) + carry;
            *a = n as u64;
            carry = n >> 64;
        }
        if carry != 0 {
            return Err(v11_numeric());
        }
        Ok(())
    }
    fn times(&self, factor: u64) -> Result<Self, CbPricingError> {
        let mut out = Self::zero();
        let mut carry = 0u128;
        for (a, b) in out.0.iter_mut().zip(self.0) {
            let n = u128::from(b) * u128::from(factor) + carry;
            *a = n as u64;
            carry = n >> 64;
        }
        if carry != 0 {
            return Err(v11_numeric());
        }
        Ok(out)
    }
    fn weighted(stake: DyadicWide, count: f64) -> Result<Self, CbPricingError> {
        let p = dyadic_finite(count).ok_or_else(|| invalid("invalid exact vote count"))?;
        let shift = usize::try_from(1074 - p.shift).map_err(|_| v11_numeric())?;
        let mut out = Self::zero();
        for (i, limb) in stake.0.into_iter().enumerate() {
            let product = u128::from(limb) * u128::from(p.mantissa);
            let mut row = Self::zero();
            // Proven 4256-bit bound; add_shifted_u64 never truncates a nonzero bit.
            add_shifted_u64(&mut row.0, product as u64, i * 64 + shift);
            add_shifted_u64(&mut row.0, (product >> 64) as u64, (i + 1) * 64 + shift);
            out.add(&row)?;
        }
        Ok(out)
    }
}

fn vote_outcome_exact(stakes: [DyadicWide; 2], yes: [bool; 2]) -> bool {
    let (a, b) = (stakes[0], stakes[1]);
    let attendance = a.add(b);
    let mut support = DyadicWide::zero();
    if yes[0] {
        support = support.add(a);
    }
    if yes[1] {
        support = support.add(b);
    }
    !attendance.is_zero() && support.mul_small(3) >= attendance.mul_small(2)
}

/// Decompose a finite IEEE-754 value in `[0, 1]` into an exact dyadic
/// numerator/denominator.  The denominator is always a power of two, so all
/// governance comparisons remain integer comparisons at the binary boundary.
fn dyadic_stake(x: f64) -> Option<Dyadic1074> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return None;
    }
    Dyadic1074::from_parts(dyadic_finite(x)?)
}

fn dyadic_finite(x: f64) -> Option<DyadicParts> {
    if !x.is_finite() || x < 0.0 {
        return None;
    }
    if x == 0.0 {
        return Some(DyadicParts {
            mantissa: 0,
            shift: 0,
        });
    }
    let bits = x.to_bits();
    let fraction = bits & ((1u64 << 52) - 1);
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let (mantissa, shift) = if exponent == 0 {
        (fraction, 1074i32)
    } else {
        (fraction | (1u64 << 52), 1075 - exponent)
    };
    Some(DyadicParts { mantissa, shift })
}

fn dyadic_attendance_within_issued(a: f64, b: f64) -> Result<bool, CbPricingError> {
    let Some(da) = dyadic_stake(a) else {
        return Err(invalid(
            "invalid shareholder attendance/CB ownership fractions",
        ));
    };
    let Some(db) = dyadic_stake(b) else {
        return Err(invalid(
            "invalid shareholder attendance/CB ownership fractions",
        ));
    };
    let sum = Dyadic1074::add(da, db);
    // Keep the Knuth/Møller check as an inexpensive guard against an IEEE
    // rounded sum crossing the issued-share boundary.  The dyadic comparison
    // below remains authoritative at exact equality.
    let (s, err) = two_sum(a, b);
    Ok(!(s > 1.0 || (s == 1.0 && err > 0.0)) && sum <= Dyadic1074::one())
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssuerGovernanceObjective {
    /// Standard zero-sum callable/putable CB benchmark.
    MinimizeFinancingCost,
    /// Maximize discounted existing-shareholder wealth after dilution/distress.
    MaximizeExistingShareholderValue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbGovernanceGameConfig {
    pub reference: JointClauseReferenceConfig,
    /// Exact governance histories may be longer than the eight-close reference.
    pub max_trigger_window_days: u8,
    pub issuer_objective: IssuerGovernanceObjective,
    pub allow_discretionary_reset: bool,
    pub allow_call_waiver: bool,
    /// Candidate commitments, in exchange sessions, in deterministic tie order.
    pub waiver_trading_days: Vec<usize>,
    /// Caller supplies the applicable commitment; 63 is only a session convention.
    pub minimum_waiver_trading_days: usize,
    /// Board-to-EGM lag. Zero permits a same-close two-stage benchmark.
    pub egm_notice_trading_days: usize,
    /// Empty uses the resolved reset price. Candidates are NEVER rounded below a floor.
    pub reset_conversion_prices: Vec<f64>,
    /// Supplied max(BPS, par, MA20, previous close) at the modeled EGM.
    /// Resolved prospectus/statutory floors also apply. Not an inferred future MA20.
    pub reset_floor_price: f64,
    pub shareholders: ShareholderVoteStructure,
    pub existing_shares: f64,
    pub outstanding_cb_units: f64,
    /// Firm assets follow S/S0; other debt is assumed already deducted.
    pub firm_asset_value: f64,
    pub available_redemption_cash: f64,
    /// Total firm penalty when a cash exit exceeds available_redemption_cash.
    pub distress_penalty: f64,
    pub annual_single_put_limit: bool,
    /// Zero-based interest year from the accrual anniversary, used before valuation.
    /// Declaring a put exits this entire unit, so it cannot exercise twice later.
    pub initial_put_used_interest_year: Option<usize>,
}

impl Default for CbGovernanceGameConfig {
    fn default() -> Self {
        Self {
            reference: JointClauseReferenceConfig::default(),
            max_trigger_window_days: 64,
            issuer_objective: IssuerGovernanceObjective::MinimizeFinancingCost,
            allow_discretionary_reset: true,
            allow_call_waiver: true,
            waiver_trading_days: vec![63, 126],
            minimum_waiver_trading_days: 63,
            egm_notice_trading_days: 1,
            reset_conversion_prices: vec![],
            reset_floor_price: 1.0,
            shareholders: ShareholderVoteStructure::default(),
            existing_shares: 100_000_000.0,
            outstanding_cb_units: 1_000_000.0,
            firm_asset_value: 1_100_000_000.0,
            available_redemption_cash: 100_000_000.0,
            distress_penalty: 0.0,
            annual_single_put_limit: true,
            initial_put_used_interest_year: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbGovernanceGameReport {
    pub holder_cb_value: f64,
    pub existing_shareholder_value_per_share: f64,
    pub initial_issuer_action: IssuerGovernanceAction,
    pub initial_holder_action: HolderGovernanceAction,
    /// True only for an approved EGM actually held at the initial close.
    pub egm_reset_approved_at_spot: bool,
    pub optimal_waiver_days_at_spot: Option<usize>,
    /// Maximum positive one-action gain across all evaluated subgames (incl. off-policy).
    pub max_unilateral_deviation_gain: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EndogenousBpsResetConfig {
    pub governance: CbGovernanceGameConfig,
    pub audited_bps_per_share: f64,
    /// Net retained earnings before modeled coupon expenses, per existing share/year.
    pub annual_retained_earnings_per_share: f64,
    pub par_floor: f64,
    /// Exactly 20 completed closes, oldest first, including the valuation close.
    /// EGMs take place immediately after a modeled close; that close is the
    /// previous close for the meeting, and is included in its MA20.
    pub initial_close_history: Vec<f64>,
}

impl Default for EndogenousBpsResetConfig {
    fn default() -> Self {
        Self {
            governance: CbGovernanceGameConfig {
                issuer_objective: IssuerGovernanceObjective::MaximizeExistingShareholderValue,
                ..Default::default()
            },
            audited_bps_per_share: 10.0,
            annual_retained_earnings_per_share: 0.0,
            par_floor: 1.0,
            initial_close_history: vec![10.0; 20],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndogenousBpsResetReport {
    pub equilibrium_cb_price: f64,
    pub no_reset_cb_price: f64,
    /// Signed difference from the matched game with reset proposals disabled.
    pub reset_option_value: f64,
    pub existing_shareholder_value_per_share: f64,
    pub initial_statutory_floor: f64,
    pub initial_issuer_action: IssuerGovernanceAction,
    pub initial_holder_action: HolderGovernanceAction,
    pub egm_reset_approved_at_spot: bool,
    /// Q-chain probability of at least one approved EGM on the chosen policy.
    /// Votes themselves are deterministic, not independent approval coins.
    pub reset_approval_probability: f64,
    pub joint_state_count: usize,
    pub max_unilateral_deviation_gain: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    deadline: usize,
    cash: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Histories {
    Short([u8; 3]),
    Long([u64; 3]),
}

impl Histories {
    fn get(self, kind: usize) -> u64 {
        match self {
            Self::Short(bits) => u64::from(bits[kind]),
            Self::Long(bits) => bits[kind],
        }
    }
    fn set(&mut self, kind: usize, value: u64) {
        match self {
            Self::Short(bits) => bits[kind] = value as u8,
            Self::Long(bits) => bits[kind] = value,
        }
    }
    fn clear(mut self, kinds: &[usize]) -> Self {
        for &kind in kinds {
            self.set(kind, 0);
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GameState {
    step: usize,
    spot: i32,
    strike: usize,
    masks: Histories,
    call: Option<Pending>,
    put: Option<Pending>,
    waiver_until: usize,
    reset: Option<(usize, usize)>,
    // Zero in the legacy game; exact ordered closes in the dynamic-floor game.
    closes: [u64; 20],
}

#[allow(clippy::large_enum_variant)]
enum EvaluationError {
    MissingState(GameState),
    Pricing(CbPricingError),
}

impl From<CbPricingError> for EvaluationError {
    fn from(error: CbPricingError) -> Self {
        Self::Pricing(error)
    }
}

#[derive(Clone, Copy)]
struct Outcome {
    cash: f64,
    equity: f64,
    shareholder: f64,
    issuer: IssuerGovernanceAction,
    holder: HolderGovernanceAction,
    approved: bool,
    reset_probability: f64,
}

impl Outcome {
    fn total(self) -> f64 {
        self.cash + self.equity
    }
    fn zero() -> Self {
        Self {
            cash: 0.0,
            equity: 0.0,
            shareholder: 0.0,
            issuer: IssuerGovernanceAction::Continue,
            holder: HolderGovernanceAction::Continue,
            approved: false,
            reset_probability: 0.0,
        }
    }
}

#[derive(Clone)]
struct Point {
    date: Option<Date>,
    time: f64,
    close: usize,
    scale: f64,
    probabilities: [f64; 3],
    discount: f64,
    cash_discount: f64,
    principal: f64,
    partial_cash: f64,
}

struct Game<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    config: &'a CbGovernanceGameConfig,
    reference: bool,
    points: Vec<Point>,
    strikes: Vec<f64>,
    rules: [Option<TriggerRule>; 3],
    jump: f64,
    memo: BTreeMap<GameState, Outcome>,
    visited: usize,
    deviation: f64,
    bps: Option<&'a EndogenousBpsResetConfig>,
}

fn validate_grid(config: &JointClauseReferenceConfig) -> Result<(), CbPricingError> {
    if config.max_window_days > 8 {
        return Err(CbPricingError::ResourceLimit(
            "exact masks support at most eight closes".into(),
        ));
    }
    if config.max_window_days == 0
        || config.spot_nodes == 0
        || config.max_joint_states == 0
        || config.steps_per_year == 0
    {
        return Err(invalid(
            "positive history, spot, state and time-grid bounds required",
        ));
    }
    if config.spot_nodes > 100_001
        || config.max_joint_states > 2_000_000
        || config.steps_per_year > 100_000
    {
        return Err(CbPricingError::ResourceLimit(
            "reference grid exceeds allocation bounds".into(),
        ));
    }
    Ok(())
}

fn validate_game(config: &CbGovernanceGameConfig) -> Result<(), CbPricingError> {
    validate_grid(&config.reference)?;
    config.shareholders.eligible_stakes()?;
    if config.max_trigger_window_days == 0 {
        return Err(invalid("positive governance window required"));
    }
    if config.max_trigger_window_days > 64 {
        return Err(CbPricingError::ResourceLimit(
            "governance histories support at most 64 closes".into(),
        ));
    }
    if [
        config.existing_shares,
        config.firm_asset_value,
        config.reset_floor_price,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.0)
        || [
            config.outstanding_cb_units,
            config.available_redemption_cash,
            config.distress_penalty,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || config
            .reset_conversion_prices
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        || (config.allow_call_waiver
            && (config.minimum_waiver_trading_days == 0
                || config
                    .waiver_trading_days
                    .iter()
                    .any(|&x| x < config.minimum_waiver_trading_days)))
    {
        return Err(invalid(
            "invalid governance costs, reset prices or waiver commitments",
        ));
    }
    if config.waiver_trading_days.len() > 32
        || config.reset_conversion_prices.len() > 32
        || config.waiver_trading_days.iter().any(|&x| x > 100_000)
        || config.egm_notice_trading_days > 100_000
    {
        return Err(CbPricingError::ResourceLimit(
            "governance action grid is too large".into(),
        ));
    }
    Ok(())
}

fn is_partial_redemption(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
) -> bool {
    contract.spec.spec.corporate_actions.iter().any(|action| {
        action.source_id() == event.source_id
            && matches!(action, CorporateAction::PartialRedemption { .. })
    })
}

impl<'a> Game<'a> {
    fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        config: &'a CbGovernanceGameConfig,
        reference: bool,
    ) -> Result<(Self, GameState), CbPricingError> {
        validate_game(config)?;
        market.validate()?;
        let spec = &contract.spec.spec;
        if !valid_curve_nodes(
            &market.discount_curve.times,
            &market.discount_curve.discounts,
            true,
        ) || market
            .credit_curve
            .as_ref()
            .is_some_and(|c| !valid_curve_nodes(&c.pillar_times, &c.hazard_rates, false))
        {
            return Err(invalid("invalid discount or credit curve nodes"));
        }
        if let Some(redemption) = contract.event_book.events.iter().find(|e| {
            matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(contract, e)
        }) && contract
            .event_book
            .events
            .iter()
            .any(|e| e.date > redemption.date && matches!(e.kind, EventKind::Coupon))
        {
            return Err(CbPricingError::UnsupportedClause(
                "post-redemption coupon receivables need a separate cashflow state".into(),
            ));
        }
        if market.valuation_date != contract.valuation_date
            || market.venue != spec.venue
            || market.currency != spec.currency
            || market.discount_curve.reference_date != market.valuation_date
            || market
                .credit_curve
                .as_ref()
                .is_some_and(|x| x.reference_date != market.valuation_date)
            || !market.spot.is_finite()
            || market.spot <= 0.0
        {
            return Err(invalid(
                "market identity/spot does not match the resolved contract",
            ));
        }
        if spec.instrument_class == InstrumentClass::PrivatePlacement
            && config.allow_discretionary_reset
            && !spec.resets.is_empty()
        {
            return Err(CbPricingError::UnsupportedClause(
                "private reset eligibility requires an explicit institutional issuance regime"
                    .into(),
            ));
        }
        if !matches!(
            spec.instrument_class,
            InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
        ) || market.cross_currency.is_some()
            || market.equity_smile.is_some()
            || !market.dividends.is_empty()
            || spec.make_whole.is_some()
            || spec.credit_support.secured
            || spec.credit_support.guarantor.is_some()
            || !spec.default_terms.policy.deterministic_supported()
            || spec.conversion.settlement_lag_days != 0
            || spec.conversion_settlement.settlement_lag_days != 0
            || contract.event_book.events.iter().any(|e| {
                e.date >= contract.valuation_date
                    && matches!(e.kind, EventKind::CorporateAction(_) | EventKind::Dividend)
            })
        {
            return Err(CbPricingError::UnsupportedClause(
                "reference games require flat-vol single-currency ordinary CBs, immediate conversion, no future corporate actions/discrete dividends or make-whole".into(),
            ));
        }
        let vol = market
            .equity_surface
            .as_ref()
            .ok_or_else(|| invalid("equity volatility is required"))?;
        vol.validate()?;
        if vol.valuation_date != market.valuation_date {
            return Err(invalid("volatility reference date mismatch"));
        }
        let end = contract
            .event_book
            .events
            .iter()
            .map(|e| e.date)
            .max()
            .unwrap_or(spec.maturity_date)
            .max(spec.maturity_date);
        let horizon = (end - contract.valuation_date) as f64 / 365.0;
        if horizon < 0.0 || horizon > vol.max_time || horizon < vol.min_time {
            return Err(invalid("reference horizon outside volatility domain"));
        }
        let mut dates = vec![contract.valuation_date];
        let mut date = contract.valuation_date.add_days(1);
        while date <= end {
            if contract.calendar.is_business_day(date)? {
                dates.push(date);
            }
            if dates.len() > MAX_GAME_STEPS + 1 {
                return Err(CbPricingError::ResourceLimit(
                    "reference supports at most 4096 diffusion intervals".into(),
                ));
            }
            date = date.add_days(1);
        }
        if dates.last() != Some(&end) {
            dates.push(end);
        }
        if contract
            .event_book
            .events
            .iter()
            .any(|e| e.date >= contract.valuation_date && dates.binary_search(&e.date).is_err())
        {
            return Err(CbPricingError::UnsupportedClause(
                "events must be resolved to exchange sessions".into(),
            ));
        }
        let mut points = vec![Point {
            date: Some(dates[0]),
            time: 0.0,
            close: 0,
            scale: 1.0,
            probabilities: [0.0; 3],
            discount: 1.0,
            cash_discount: 1.0,
            principal: contract.state.outstanding_principal,
            partial_cash: 0.0,
        }];
        for (close, pair) in dates.windows(2).enumerate() {
            let left = (pair[0] - contract.valuation_date) as f64 / 365.0;
            let right = (pair[1] - contract.valuation_date) as f64 / 365.0;
            let parts = ((right - left) * config.reference.steps_per_year as f64)
                .ceil()
                .max(1.0) as usize;
            if points.len() + parts > MAX_GAME_STEPS + 1 {
                return Err(CbPricingError::ResourceLimit(
                    "reference supports at most 4096 diffusion intervals".into(),
                ));
            }
            for part in 1..=parts {
                points.push(Point {
                    date: if part == parts { Some(pair[1]) } else { None },
                    time: left + (right - left) * part as f64 / parts as f64,
                    close: close + usize::from(part == parts),
                    scale: 1.0,
                    probabilities: [0.0; 3],
                    discount: 1.0,
                    cash_discount: 1.0,
                    principal: contract.state.outstanding_principal,
                    partial_cash: 0.0,
                });
            }
        }
        let mut principal = contract.state.outstanding_principal;
        for point in &mut points {
            if let Some(date) = point.date
                && date > contract.valuation_date
            {
                for event in contract.events_on(date) {
                    if let Some(CorporateAction::PartialRedemption { fraction, .. }) = contract
                        .spec
                        .spec
                        .corporate_actions
                        .iter()
                        .find(|action| action.source_id() == event.source_id)
                    {
                        principal *= 1.0 - fraction;
                        point.partial_cash += event.cash_amount;
                    }
                }
            }
            point.principal = principal;
        }
        let max_dt = points
            .windows(2)
            .map(|w| w[1].time - w[0].time)
            .fold(0.0, f64::max);
        let jump = vol.flat_volatility * max_dt.sqrt();
        let recovery = market
            .credit_recovery
            .unwrap_or(spec.default_terms.recovery_rate);
        if !recovery.is_finite() || !(0.0..=1.0).contains(&recovery) {
            return Err(invalid("invalid recovery"));
        }
        for i in 0..points.len().saturating_sub(1) {
            let dt = points[i + 1].time - points[i].time;
            let discount =
                market.discount_factor(points[i + 1].time) / market.discount_factor(points[i].time);
            let survival = market.survival_probability(points[i + 1].time)
                / market.survival_probability(points[i].time);
            let borrow = crate::structural::interval_borrow_rate(
                market,
                points[i].time,
                points[i + 1].time,
            )?;
            let forward = (-borrow * dt).exp() / discount;
            finite(&[discount, survival, forward])?;
            if discount <= 0.0 || survival <= 0.0 || survival > 1.0 + 1e-12 || forward <= 0.0 {
                return Err(invalid("invalid discount/survival transition"));
            }
            points[i].discount = discount;
            points[i].cash_discount = discount * survival.powf(1.0 - recovery);
            if jump == 0.0 {
                points[i].probabilities = [0.0, 1.0, 0.0];
                points[i + 1].scale = points[i].scale * forward;
            } else {
                let activity = if (dt / max_dt - 1.0).abs() < 1e-12 {
                    1.0
                } else {
                    dt / max_dt
                };
                let down = (-jump).exp();
                let up = jump.exp();
                let p_up = (forward - 1.0 - activity * (down - 1.0)) / (up - down);
                if !p_up.is_finite() || p_up < -1e-12 || p_up > activity + 1e-12 {
                    return Err(invalid(
                        "CRR carry outside branch bounds; refine steps_per_year",
                    ));
                }
                let p_up = p_up.clamp(0.0, activity);
                points[i].probabilities = [activity - p_up, 1.0 - activity, p_up];
            }
        }
        let mut rules = [None; 3];
        for (kind, rule) in spec
            .issuer_calls
            .iter()
            .filter_map(|x| x.trigger.map(|r| (0, r)))
            .chain(
                spec.holder_puts
                    .iter()
                    .filter_map(|x| x.trigger.map(|r| (1, r))),
            )
            .chain(spec.resets.iter().filter_map(|x| x.trigger.map(|r| (2, r))))
        {
            if rule.window_days
                > usize::from(if reference {
                    config.reference.max_window_days
                } else {
                    config.max_trigger_window_days
                })
            {
                return Err(CbPricingError::ResourceLimit(
                    "clause window exceeds configured exact mask bound".into(),
                ));
            }
            if rule.window_days == 0
                || rule.required_days == 0
                || rule.required_days > rule.window_days
                || !rule.threshold.is_finite()
                || rule.threshold <= 0.0
            {
                return Err(invalid("invalid exact trigger rule"));
            }
            if rules[kind].is_some_and(|r| r != rule) {
                return Err(CbPricingError::UnsupportedClause(
                    "one distinct rolling rule per clause kind is supported".into(),
                ));
            }
            rules[kind] = Some(rule);
        }
        for windows in [
            spec.issuer_calls
                .iter()
                .filter(|x| x.trigger.is_some())
                .map(|x| (x.start_date, x.end_date))
                .collect::<Vec<_>>(),
            spec.holder_puts
                .iter()
                .filter(|x| x.trigger.is_some())
                .map(|x| (x.start_date, x.end_date))
                .collect(),
        ] {
            if windows.windows(2).any(|w| w[0] != w[1]) {
                return Err(CbPricingError::UnsupportedClause(
                    "distinct observation windows require separate histories".into(),
                ));
            }
        }
        let mut masks = if reference {
            Histories::Short([0; 3])
        } else {
            Histories::Long([0; 3])
        };
        // Resolved counters are ordered call, reset, put, including duplicate rules.
        let expected: Vec<_> = spec
            .issuer_calls
            .iter()
            .filter_map(|x| x.trigger.map(|r| (0, r)))
            .chain(spec.resets.iter().filter_map(|x| x.trigger.map(|r| (2, r))))
            .chain(
                spec.holder_puts
                    .iter()
                    .filter_map(|x| x.trigger.map(|r| (1, r))),
            )
            .collect();
        let histories = &contract.state.trigger_counters;
        if histories.len() == expected.len()
            && histories
                .iter()
                .zip(&expected)
                .any(|(h, (_, rule))| h.rule != *rule)
        {
            return Err(invalid(
                "resolved histories are not in call/reset/put order",
            ));
        }
        for (kind, rule) in rules
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.map(|r| (i, r)))
        {
            if histories.len() != expected.len()
                && histories.iter().any(|h| h.rule == rule)
                && expected
                    .iter()
                    .any(|(other, r)| *other != kind && *r == rule)
            {
                return Err(invalid(
                    "shared trigger rules need separate resolved clause histories",
                ));
            }
            let matching: Vec<_> = if histories.len() == expected.len() {
                expected
                    .iter()
                    .zip(histories)
                    .filter(|((k, r), h)| *k == kind && *r == rule && h.rule == rule)
                    .map(|(_, h)| h)
                    .collect()
            } else {
                histories.iter().filter(|h| h.rule == rule).collect()
            };
            if matching
                .windows(2)
                .any(|w| w[0].window_qualifying_mask != w[1].window_qualifying_mask)
            {
                return Err(invalid("ambiguous duplicate trigger histories"));
            }
            let active_flag = [
                contract.state.soft_call_active,
                contract.state.conditional_put_active,
                contract.state.reset_active,
            ][kind];
            if matching.is_empty() && active_flag {
                return Err(invalid(
                    "an active flag alone does not specify ordered trigger history",
                ));
            }
            if let Some(history) = matching.first() {
                if history.window_observations != history.window_qualifying_mask.len()
                    || history.window_qualifying_mask.len() > rule.window_days
                    || history.window_qualifying_mask.iter().any(|&b| b > 3)
                    || history.qualifying_days
                        != history
                            .window_qualifying_mask
                            .iter()
                            .filter(|&&b| b == 3)
                            .count()
                    || history.active != (history.qualifying_days >= rule.required_days)
                {
                    return Err(invalid(
                        "exact history is missing, malformed or inconsistent",
                    ));
                }
                for &code in &history.window_qualifying_mask {
                    if code == 0 && rule.missing_policy == MissingObservationPolicy::Fail {
                        return Err(invalid("missing observation in exact history"));
                    }
                    if code != 0 || rule.missing_policy != MissingObservationPolicy::Skip {
                        masks.set(kind, advance_mask(masks.get(kind), code == 3, rule));
                    }
                }
            }
        }
        let mut strikes = vec![contract.state.conversion_price];
        strikes.extend(
            contract
                .event_book
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    EventKind::Reset { price, .. } => Some(price),
                    _ => None,
                }),
        );
        strikes.extend(&config.reset_conversion_prices);
        if strikes.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || !contract.state.conversion_ratio.is_finite()
            || contract.state.conversion_ratio <= 0.0
            || !contract.state.outstanding_principal.is_finite()
            || contract.state.outstanding_principal <= 0.0
        {
            return Err(invalid("invalid resolved conversion/principal state"));
        }
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();
        let strike = strikes
            .binary_search_by(|x| x.total_cmp(&contract.state.conversion_price))
            .map_err(|_| invalid("resolved conversion price is absent from strike grid"))?;
        let mut game = Self {
            contract,
            market,
            config,
            reference,
            points,
            strikes,
            rules,
            jump,
            memo: BTreeMap::new(),
            visited: 0,
            deviation: 0.0,
            bps: None,
        };
        let mut root = GameState {
            step: 0,
            spot: 0,
            strike,
            masks,
            call: None,
            put: None,
            waiver_until: 0,
            reset: None,
            closes: [0; 20],
        };
        for kind in 0..3 {
            if !game.observes(kind, contract.valuation_date) {
                root.masks.set(kind, 0);
            }
        }
        // Valuation is after the resolved historical close: never observe spot twice.
        game.check_spot(root)?;
        Ok((game, root))
    }

    fn check_spot(&mut self, state: GameState) -> Result<f64, CbPricingError> {
        if state.spot.unsigned_abs() as usize > (self.config.reference.spot_nodes - 1) / 2 {
            return Err(CbPricingError::ResourceLimit(
                "reachable spot exceeds spot_nodes; tails are not clipped".into(),
            ));
        }
        let spot = self.market.spot
            * self.points[state.step].scale
            * (self.jump * f64::from(state.spot)).exp();
        if !spot.is_finite() || spot <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(spot)
    }

    fn dynamic_floor(&self, state: GameState) -> Result<f64, CbPricingError> {
        let Some(config) = self.bps else {
            return Ok(0.0);
        };
        let time = self.points[state.step].time;
        let paid_coupons: f64 = self
            .contract
            .event_book
            .events
            .iter()
            .filter(|event| {
                event.date > self.contract.valuation_date
                    && (event.date - self.contract.valuation_date) as f64 / 365.0 <= time
                    && matches!(event.kind, EventKind::Coupon)
            })
            .map(|event| event.cash_amount)
            .sum();
        // Debt principal repayment reduces assets and liabilities equally;
        // coupons reduce book equity. Full conversion terminates this game,
        // increases book equity by the retired principal and dilutes ownership.
        let bps = config.audited_bps_per_share + config.annual_retained_earnings_per_share * time
            - paid_coupons * self.config.outstanding_cb_units / self.config.existing_shares;
        let ma20 = state.closes.iter().map(|&x| f64::from_bits(x)).sum::<f64>() / 20.0;
        let raw = bps
            .max(config.par_floor)
            .max(ma20)
            .max(f64::from_bits(state.closes[19]));
        finite(&[bps, ma20])?;
        crate::structural::legal_reset_tick(
            raw,
            self.contract.spec.spec.conversion_settlement.price_decimals,
        )
    }

    fn observes(&self, kind: usize, date: Date) -> bool {
        let spec = &self.contract.spec.spec;
        match kind {
            0 => {
                spec.issuer_calls
                    .iter()
                    .any(|c| date >= c.start_date && date <= c.end_date)
                    && !spec
                        .issuer_calls
                        .iter()
                        .flat_map(|c| &c.call_waivers)
                        .any(|w| date >= w.start_date && date <= w.end_date)
            }
            1 => spec
                .holder_puts
                .iter()
                .any(|p| date >= p.start_date && date <= p.end_date),
            _ => true,
        }
    }

    fn active(&self, state: GameState, kind: usize, rule: Option<TriggerRule>) -> bool {
        rule.is_none_or(|r| state.masks.get(kind).count_ones() as usize >= r.required_days)
    }

    fn interest_year(&self, date: Date) -> usize {
        let issue = self
            .contract
            .spec
            .spec
            .accrual_start_date
            .or_else(|| self.contract.coupons.first().map(|c| c.accrual_start))
            .unwrap_or(self.contract.spec.spec.issue_date);
        let years = (date.year() - issue.year()).max(0) as usize;
        let anniversary_day =
            if issue.month() == 2 && issue.day() == 29 && !Date::is_leap_year(date.year()) {
                28
            } else {
                issue.day()
            };
        years.saturating_sub(usize::from(
            (date.month(), date.day()) < (issue.month(), anniversary_day),
        ))
    }

    fn put_allowed(&self, date: Date) -> bool {
        !self.config.annual_single_put_limit
            || self.config.initial_put_used_interest_year != Some(self.interest_year(date))
    }

    fn deadline(&self, source: &str) -> Result<usize, CbPricingError> {
        let date = self
            .contract
            .exercise_schedules
            .iter()
            .find(|x| x.source_id == source)
            .ok_or_else(|| invalid("exercise event missing resolved schedule"))?
            .settlement_date;
        self.points
            .iter()
            .position(|p| p.date == Some(date))
            .ok_or_else(|| invalid("exercise deadline outside grid"))
    }

    fn egm_step(&self, state: GameState) -> Option<usize> {
        let close = self.points[state.step].close + self.config.egm_notice_trading_days;
        self.points
            .iter()
            .enumerate()
            .skip(state.step)
            .find(|(_, p)| p.date.is_some() && p.close == close)
            .map(|(i, _)| i)
    }

    fn shareholder_exit(&self, spot: f64, cash: f64, new_shares: f64) -> f64 {
        let c = self.config;
        let cash_out = cash * c.outstanding_cb_units;
        let distress = if cash_out > c.available_redemption_cash {
            c.distress_penalty
        } else {
            0.0
        };
        (c.firm_asset_value * spot / self.market.spot - cash_out)
            / (c.existing_shares + new_shares * c.outstanding_cb_units)
            - distress / c.existing_shares
    }

    fn cash_exit(&self, spot: f64, cash: f64) -> Outcome {
        Outcome {
            cash,
            shareholder: self.shareholder_exit(spot, cash, 0.0),
            ..Outcome::zero()
        }
    }

    fn conversion(&self, state: GameState, spot: f64, date: Date) -> Outcome {
        let ratio = self.contract.state.conversion_ratio * self.contract.state.conversion_price
            / self.strikes[state.strike]
            * self.points[state.step].principal
            / self.contract.state.outstanding_principal;
        let cash = if self.contract.spec.spec.conversion.accrued_interest
            || self
                .contract
                .spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
        {
            crate::cashflows::exercise_accrued_amount(
                &self.contract.coupons,
                date,
                self.contract.spec.spec.face_per_unit,
            )
        } else {
            0.0
        };
        Outcome {
            cash,
            equity: ratio * spot,
            shareholder: self.shareholder_exit(spot, cash, ratio),
            holder: HolderGovernanceAction::Convert,
            ..Outcome::zero()
        }
    }

    fn partial_scale(&self, step: usize) -> f64 {
        if step == 0 {
            1.0
        } else {
            self.points[step].principal / self.points[step - 1].principal.max(1e-12)
        }
    }

    #[allow(clippy::result_large_err)]
    fn continuation(&mut self, state: GameState) -> Result<Outcome, EvaluationError> {
        let point = self.points[state.step].clone();
        let mut result = Outcome::zero();
        if state.step + 1 == self.points.len() {
            return Ok(result);
        }
        for (branch, probability) in point.probabilities.into_iter().enumerate() {
            if probability <= 0.0 {
                continue;
            }
            let mut next = GameState {
                step: state.step + 1,
                spot: state.spot + branch as i32 - 1,
                ..state
            };
            let scale = self.partial_scale(next.step);
            if scale != 1.0 {
                for pending in [&mut next.call, &mut next.put].into_iter().flatten() {
                    pending.cash = (f64::from_bits(pending.cash) * scale).to_bits();
                }
            }
            let spot = self.check_spot(next)?;
            if let Some(date) = self.points[next.step].date {
                if self.bps.is_some() {
                    next.closes.rotate_left(1);
                    next.closes[19] = spot.to_bits();
                }
                for kind in 0..3 {
                    if let Some(rule) = self.rules[kind] {
                        if !self.observes(kind, date)
                            || (kind == 0 && self.points[next.step].close <= next.waiver_until)
                        {
                            next.masks.set(kind, 0);
                        } else {
                            next.masks.set(
                                kind,
                                advance_mask(
                                    next.masks.get(kind),
                                    rule.qualifies(spot, self.strikes[next.strike]),
                                    rule,
                                ),
                            );
                        }
                    }
                }
            }
            let value = *self
                .memo
                .get(&next)
                .ok_or(EvaluationError::MissingState(next))?;
            result.cash += probability * point.cash_discount * value.cash;
            result.equity += probability * point.discount * value.equity;
            result.shareholder += probability * point.discount * value.shareholder;
            result.reset_probability += probability * value.reset_probability;
        }
        Ok(result)
    }

    #[allow(clippy::result_large_err)]
    fn holder(&mut self, state: GameState) -> Result<Outcome, EvaluationError> {
        let mut result = self.holder_ex_cash(state)?;
        if let Some(date) = self.points[state.step].date {
            let events = self.contract.events_on(date);
            if !events.iter().any(|e| matches!(e.kind, EventKind::Default)) {
                let cash = events
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Coupon))
                    .map(|e| e.cash_amount)
                    .sum::<f64>();
                result.cash += cash;
                result.shareholder -=
                    cash * self.config.outstanding_cb_units / self.config.existing_shares;
            }
        }
        Ok(result)
    }

    #[allow(clippy::result_large_err)]
    fn holder_ex_cash(&mut self, state: GameState) -> Result<Outcome, EvaluationError> {
        let Some(date) = self.points[state.step].date else {
            return self.continuation(state);
        };
        let spot = self.check_spot(state)?;
        let events = self.contract.events_on(date).to_vec();
        if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
            return Ok(self.cash_exit(
                spot,
                crate::resolve::default_settlement(self.contract, date, e.cash_amount),
            ));
        }
        if events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
        {
            return Ok(self.conversion(state, spot, date));
        }
        if let Some(put) = state.put {
            let mut result = if put.deadline <= state.step {
                self.cash_exit(spot, f64::from_bits(put.cash))
            } else {
                self.continuation(state)?
            };
            result.holder = HolderGovernanceAction::Continue;
            return Ok(result);
        }
        let redemption = events
            .iter()
            .find(|e| {
                matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(self.contract, e)
            })
            .map(|e| e.cash_amount);
        let call_due = state.call.filter(|p| p.deadline <= state.step);
        let hold = if let Some(call) = call_due {
            self.cash_exit(spot, f64::from_bits(call.cash))
        } else if let Some(cash) = redemption {
            self.cash_exit(spot, cash)
        } else {
            self.continuation(state)?
        };
        let mut choices = vec![hold];
        if self.contract.conversion_is_available(date) {
            choices.push(self.conversion(state, spot, date));
        }
        let priority = &self.contract.event_book.conflict_policy.priority;
        let put_over_call = priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::HolderPut)
            < priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::IssuerCall);
        if state.call.is_none() || put_over_call {
            for event in &events {
                if let EventKind::HolderPut { price, trigger, .. } = event.kind
                    && self.active(state, 1, trigger)
                    && (trigger.is_none() || self.put_allowed(date))
                {
                    let price = price * self.partial_scale(state.step);
                    let deadline = self.deadline(&event.source_id)?;
                    let mut value = if deadline == state.step {
                        self.cash_exit(spot, price)
                    } else {
                        self.continuation(GameState {
                            put: Some(Pending {
                                deadline,
                                cash: price.to_bits(),
                            }),
                            call: None,
                            reset: None,
                            ..state
                        })?
                    };
                    value.holder = HolderGovernanceAction::DeclarePut;
                    choices.push(value);
                }
            }
        }
        let Some(best) = choices
            .iter()
            .copied()
            .reduce(|a, b| if b.total() > a.total() { b } else { a })
        else {
            return Err(EvaluationError::Pricing(invalid(
                "holder board produced no admissible action",
            )));
        };
        for value in choices {
            self.deviation = self.deviation.max(value.total() - best.total());
        }
        Ok(best)
    }

    fn reset_state(&self, state: GameState, strike: usize) -> GameState {
        GameState {
            strike,
            masks: state.masks.clear(&[0, 2]),
            reset: None,
            ..state
        }
    }

    #[allow(clippy::result_large_err)]
    fn vote(&mut self, rejected: Outcome, approved: Outcome) -> Result<Outcome, EvaluationError> {
        let stakes = self.config.shareholders.eligible_stakes()?;
        let exact_stakes = self.config.shareholders.eligible_dyadic_stakes()?;
        // Non-recused voters hold only existing equity; equal per-share preferences.
        let gain = approved.shareholder - rejected.shareholder;
        let yes = [gain > 0.0; 2];
        let passes = vote_outcome_exact(exact_stakes, yes);
        let selected = if passes { approved } else { rejected };
        for voter in 0..2 {
            if exact_stakes[voter].is_zero() {
                continue;
            }
            let mut alternative = yes;
            alternative[voter] = !alternative[voter];
            let deviation = if vote_outcome_exact(exact_stakes, alternative) {
                approved
            } else {
                rejected
            };
            self.deviation = self
                .deviation
                .max(stakes[voter] * (deviation.shareholder - selected.shareholder));
        }
        Ok(Outcome {
            approved: passes,
            reset_probability: if passes {
                1.0
            } else {
                selected.reset_probability
            },
            ..selected
        })
    }

    fn issuer_score(&self, value: Outcome) -> f64 {
        match self.config.issuer_objective {
            IssuerGovernanceObjective::MinimizeFinancingCost => -value.total(),
            IssuerGovernanceObjective::MaximizeExistingShareholderValue => value.shareholder,
        }
    }

    #[allow(clippy::result_large_err)]
    fn board(&mut self, state: GameState, can_propose: bool) -> Result<Outcome, EvaluationError> {
        let mut choices = vec![self.holder(state)?];
        let Some(date) = self.points[state.step].date else {
            return Ok(choices[0]);
        };
        if state.call.is_some() || state.put.is_some() {
            return Ok(choices[0]);
        }
        let events = self.contract.events_on(date).to_vec();
        if events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default | EventKind::MandatoryConversion))
        {
            return Ok(choices[0]);
        }
        for event in &events {
            if let EventKind::IssuerCall { price, trigger, .. } = event.kind
                && self.active(state, 0, trigger)
                && (state.waiver_until == 0 || self.points[state.step].close > state.waiver_until)
            {
                let price = price * self.partial_scale(state.step);
                let deadline = self.deadline(&event.source_id)?;
                let value = self.holder(GameState {
                    call: Some(Pending {
                        deadline,
                        cash: price.to_bits(),
                    }),
                    reset: None,
                    ..state
                })?;
                choices.push(Outcome {
                    issuer: IssuerGovernanceAction::AnnounceCall,
                    ..value
                });
                if !self.reference && self.config.allow_call_waiver {
                    for &days in &self.config.waiver_trading_days {
                        let value = self.holder(GameState {
                            waiver_until: self.points[state.step].close + days,
                            masks: state.masks.clear(&[0]),
                            ..state
                        })?;
                        choices.push(Outcome {
                            issuer: IssuerGovernanceAction::WaiveCall {
                                waiver_trading_days: days,
                            },
                            ..value
                        });
                    }
                }
            }
            if let EventKind::Reset {
                price,
                lower_bound,
                upper_bound,
                trigger,
            } = event.kind
                && !self.reference
                && can_propose
                && state.reset.is_none()
                && self.config.allow_discretionary_reset
                && self.active(state, 2, trigger)
                && let Some(vote_step) = self.egm_step(state)
            {
                let floor = self
                    .dynamic_floor(state)?
                    .max(self.config.reset_floor_price)
                    .max(lower_bound)
                    .max(
                        self.contract
                            .spec
                            .spec
                            .resets
                            .iter()
                            .filter(|r| {
                                self.contract
                                    .calendar
                                    .adjust(
                                        r.effective_date,
                                        ql_time::BusinessDayConvention::Following,
                                    )
                                    .ok()
                                    == Some(date)
                            })
                            .map(|r| {
                                r.effective_floor().max(
                                    r.floor_ratio.unwrap_or(0.0)
                                        * self.contract.spec.spec.conversion.initial_price,
                                )
                            })
                            .fold(0.0, f64::max),
                    );
                let candidates = if self.config.reset_conversion_prices.is_empty() {
                    vec![price]
                } else {
                    self.config.reset_conversion_prices.clone()
                };
                for candidate in candidates {
                    if candidate < floor
                        || candidate >= self.strikes[state.strike]
                        || upper_bound.is_some_and(|u| candidate > u)
                    {
                        continue;
                    }
                    let strike = self
                        .strikes
                        .binary_search_by(|x| x.total_cmp(&candidate))
                        .map_err(|_| {
                            EvaluationError::Pricing(invalid(
                                "reset candidate is absent from strike grid",
                            ))
                        })?;
                    let value = if vote_step == state.step {
                        let rejected = self.holder(state)?;
                        let approved = self.holder(self.reset_state(state, strike))?;
                        self.vote(rejected, approved)?
                    } else {
                        self.holder(GameState {
                            reset: Some((vote_step, strike)),
                            ..state
                        })?
                    };
                    choices.push(Outcome {
                        issuer: IssuerGovernanceAction::ProposeReset {
                            new_conversion_price: candidate,
                        },
                        ..value
                    });
                }
            }
        }
        let Some(best) = choices.iter().copied().reduce(|a, b| {
            if self.issuer_score(b) > self.issuer_score(a) {
                b
            } else {
                a
            }
        }) else {
            return Err(EvaluationError::Pricing(invalid(
                "issuer board produced no admissible action",
            )));
        };
        for value in choices {
            self.deviation = self
                .deviation
                .max(self.issuer_score(value) - self.issuer_score(best));
        }
        Ok(best)
    }

    #[allow(clippy::result_large_err)]
    fn evaluate(&mut self, mut state: GameState) -> Result<Outcome, EvaluationError> {
        self.check_spot(state)?;
        let mut result = if self.reference {
            if let Some(date) = self.points[state.step].date {
                for event in self.contract.events_on(date) {
                    if let EventKind::Reset { price, trigger, .. } = event.kind
                        && self.active(state, 2, trigger)
                        && price < self.strikes[state.strike]
                    {
                        let strike = self
                            .strikes
                            .binary_search_by(|x| x.total_cmp(&price))
                            .map_err(|_| {
                                EvaluationError::Pricing(invalid(
                                    "event reset price is absent from strike grid",
                                ))
                            })?;
                        state = self.reset_state(state, strike);
                    }
                }
            }
            self.board(state, false)?
        } else if let Some((deadline, strike)) = state.reset
            && deadline == state.step
        {
            let rejected = self.board(
                GameState {
                    reset: None,
                    ..state
                },
                false,
            )?;
            if self.strikes[strike] < self.dynamic_floor(state)? {
                // An announced proposal cannot override a floor that rose
                // during the board-to-EGM delay. Rejection leaves histories intact.
                rejected
            } else {
                let approved = self.board(self.reset_state(state, strike), false)?;
                self.vote(rejected, approved)?
            }
        } else {
            self.board(state, true)?
        };
        if self.points[state.step].date.is_none_or(|date| {
            !self
                .contract
                .events_on(date)
                .iter()
                .any(|e| matches!(e.kind, EventKind::Default))
        }) {
            let cash = self.points[state.step].partial_cash;
            result.cash += cash;
            result.shareholder -=
                cash * self.config.outstanding_cb_units / self.config.existing_shares;
        }
        finite(&[
            result.cash,
            result.equity,
            result.total(),
            result.shareholder,
            self.deviation,
            result.reset_probability,
        ])?;
        Ok(result)
    }

    fn value(&mut self, root: GameState) -> Result<Outcome, CbPricingError> {
        if let Some(value) = self.memo.get(&root) {
            return Ok(*value);
        }
        let mut work = vec![root];
        self.visited += 1;
        while let Some(&state) = work.last() {
            if self.visited > self.config.reference.max_joint_states {
                return Err(CbPricingError::ResourceLimit(
                    "visited joint states exceed max_joint_states".into(),
                ));
            }
            match self.evaluate(state) {
                Ok(value) => {
                    self.memo.insert(state, value);
                    work.pop();
                }
                Err(EvaluationError::MissingState(child)) => {
                    // Dependencies always advance time, so a pending state cannot
                    // be encountered again before its completed value is memoized.
                    work.push(child);
                    self.visited += 1;
                }
                Err(EvaluationError::Pricing(error)) => return Err(error),
            }
        }
        Ok(self.memo[&root])
    }
}

fn advance_mask(mask: u64, hit: bool, rule: TriggerRule) -> u64 {
    ((mask << 1) | u64::from(hit)) & (u64::MAX >> (64 - rule.window_days))
}

/// Exact history rollback on the stated bounded stock chain. Contractual resets
/// execute after the qualifying close; call/reset observations restart on reset.
/// Credit uses TF cash discount D * survival^(1-recovery); equity uses D.
pub fn price_joint_clause_reference(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JointClauseReferenceConfig,
) -> Result<JointClauseReferenceResult, CbPricingError> {
    let game_config = CbGovernanceGameConfig {
        reference: config.clone(),
        allow_discretionary_reset: false,
        allow_call_waiver: false,
        annual_single_put_limit: false,
        ..Default::default()
    };
    let (mut game, state) = Game::new(contract, market, &game_config, true)?;
    let call_active_at_spot = contract.events_on(contract.valuation_date).iter().any(|e| {
        matches!(e.kind, EventKind::IssuerCall { trigger, .. } if game.active(state, 0, trigger))
    });
    let put_active_at_spot = contract.events_on(contract.valuation_date).iter().any(|e| {
        matches!(e.kind, EventKind::HolderPut { trigger, .. } if game.active(state, 1, trigger))
    });
    let result = game.value(state)?;
    Ok(JointClauseReferenceResult {
        total_price: result.total(),
        cash_bond_component: result.cash,
        equity_component: result.equity,
        joint_state_count: game.visited,
        call_active_at_spot,
        put_active_at_spot,
    })
}

/// Finite-action Markov/Stackelberg backward induction: board, EGM when due,
/// then holder, then the next exchange close. Dated reset events are proposal
/// opportunities here, not pre-approved amendments. Ties retain Continue.
pub fn solve_cb_governance_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbGovernanceGameConfig,
) -> Result<CbGovernanceGameReport, CbPricingError> {
    let (mut game, state) = Game::new(contract, market, config, false)?;
    let value = game.value(state)?;
    Ok(CbGovernanceGameReport {
        holder_cb_value: value.total(),
        existing_shareholder_value_per_share: value.shareholder,
        initial_issuer_action: value.issuer,
        initial_holder_action: value.holder,
        egm_reset_approved_at_spot: value.approved,
        optimal_waiver_days_at_spot: match value.issuer {
            IssuerGovernanceAction::WaiveCall {
                waiver_trading_days,
            } => Some(waiver_trading_days),
            _ => None,
        },
        max_unilateral_deviation_gain: game.deviation,
    })
}

/// One bounded backward pass per matched policy, using the existing board → EGM
/// → holder game. Non-recused equity holders compare dilution with future cash
/// exits/distress; approval needs two thirds of eligible attending shares.
/// Candidate strikes are supplied, tick-aligned, and tested against the dynamic
/// BPS/par/MA20/previous-close floor both at proposal and at the delayed EGM.
/// Book equity accrues supplied retained earnings less paid coupon expenses;
/// principal amortization is book-neutral. There are no partial conversions of
/// the modeled issue. EBs remain unsupported: their reset needs a pledge state.
/// Credit retains the reference game's TF convention, not physical vote odds.
pub fn evaluate_endogenous_bps_reset_equilibrium(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &EndogenousBpsResetConfig,
) -> Result<EndogenousBpsResetReport, crate::structural::CbError> {
    if !config.audited_bps_per_share.is_finite()
        || config.audited_bps_per_share < 0.0
        || !config.annual_retained_earnings_per_share.is_finite()
        || !config.par_floor.is_finite()
        || config.par_floor <= 0.0
        || config.initial_close_history.len() != 20
        || config
            .initial_close_history
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        || config.initial_close_history.last().copied() != Some(market.spot)
    {
        return Err(invalid(
            "dynamic reset requires finite book inputs and 20 ordered closes ending at market spot",
        ));
    }
    let scale = 10.0_f64.powi(i32::from(
        contract.spec.spec.conversion_settlement.price_decimals,
    ));
    let candidates = config
        .governance
        .reset_conversion_prices
        .iter()
        .copied()
        .chain(
            contract
                .event_book
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    EventKind::Reset { price, .. } => Some(price),
                    _ => None,
                }),
        );
    if candidates
        .into_iter()
        .any(|price| !price.is_finite() || ((price * scale).round() - price * scale).abs() > 1e-8)
    {
        return Err(invalid(
            "reset candidate strikes must be tick-aligned; floors are rounded upward",
        ));
    }
    let (mut game, mut root) = Game::new(contract, market, &config.governance, false)?;
    game.bps = Some(config);
    for (target, &close) in root.closes.iter_mut().zip(&config.initial_close_history) {
        *target = close.to_bits();
    }
    for point in &game.points {
        finite(&[
            config.audited_bps_per_share + config.annual_retained_earnings_per_share * point.time
        ])?;
    }
    let initial_statutory_floor = game
        .dynamic_floor(root)?
        .max(config.governance.reset_floor_price);
    finite(&[initial_statutory_floor])?;
    let value = game.value(root)?;
    let no_reset_config = CbGovernanceGameConfig {
        allow_discretionary_reset: false,
        ..config.governance.clone()
    };
    let (mut baseline, baseline_root) = Game::new(contract, market, &no_reset_config, false)?;
    let no_reset = baseline.value(baseline_root)?;
    Ok(EndogenousBpsResetReport {
        equilibrium_cb_price: value.total(),
        no_reset_cb_price: no_reset.total(),
        reset_option_value: value.total() - no_reset.total(),
        existing_shareholder_value_per_share: value.shareholder,
        initial_statutory_floor,
        initial_issuer_action: value.issuer,
        initial_holder_action: value.holder,
        egm_reset_approved_at_spot: value.approved,
        reset_approval_probability: value.reset_probability,
        joint_state_count: game.visited,
        max_unilateral_deviation_gain: game.deviation,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CbHedgeInventoryState {
    pub cb_units: f64,
    pub sellable_shares: f64,
    pub locked_today_shares: f64,
    pub pending_conversion_shares: f64,
    pub short_borrowed_shares: f64,
    /// Gross loans opened this session; not returnable until the next session.
    pub same_day_borrowed_shares: f64,
    /// Total outstanding borrow ceiling, not unused capacity. Recall may leave
    /// outstanding borrow above this ceiling until a cover can actually fill.
    pub locate_capacity_shares: f64,
    pub cash: f64,
}

impl CbHedgeInventoryState {
    fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.cb_units,
            self.sellable_shares,
            self.locked_today_shares,
            self.pending_conversion_shares,
            self.short_borrowed_shares,
            self.same_day_borrowed_shares,
            self.locate_capacity_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
            || self.same_day_borrowed_shares > self.short_borrowed_shares
            || !self.cash.is_finite()
        {
            return Err(invalid(
                "inventory must be finite and non-negative except cash",
            ));
        }
        Ok(())
    }
    fn net_shares(&self) -> f64 {
        self.sellable_shares + self.locked_today_shares + self.pending_conversion_shares
            - self.short_borrowed_shares
    }
    fn wealth(&self, spot: f64, cb: f64) -> f64 {
        self.cash + self.net_shares() * spot + self.cb_units * cb
    }
    fn next_session(&mut self) {
        self.sellable_shares += self.locked_today_shares + self.pending_conversion_shares;
        self.locked_today_shares = 0.0;
        self.pending_conversion_shares = 0.0;
        self.same_day_borrowed_shares = 0.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbMarketSessionBar {
    pub date: Date,
    pub stock_open: f64,
    pub stock_close: f64,
    pub cb_dirty_close: f64,
    /// Close delta, in shares per CB unit; never used to trade that day's open.
    pub cb_model_delta: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Adverse-side zero depth: buys fail at limit-up, sells fail at limit-down.
    /// With no separate opening depth feed, the flag applies to both executions.
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
    pub borrow_recall_shares: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeExecutionConfig {
    pub stock_commission_bps: f64,
    pub stock_stamp_duty_sell_bps: f64,
    pub cb_commission_bps: f64,
    pub annual_borrow_rate: f64,
    pub annual_cash_rate: f64,
}

impl Default for CbHedgeExecutionConfig {
    fn default() -> Self {
        Self {
            stock_commission_bps: 0.0,
            stock_stamp_duty_sell_bps: 5.0,
            cb_commission_bps: 0.0,
            annual_borrow_rate: 0.0,
            annual_cash_rate: 0.0,
        }
    }
}

impl CbHedgeExecutionConfig {
    fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.stock_commission_bps,
            self.stock_stamp_duty_sell_bps,
            self.cb_commission_bps,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=10_000.0).contains(x))
            || self.stock_commission_bps + self.stock_stamp_duty_sell_bps > 10_000.0
            || !self.annual_borrow_rate.is_finite()
            || self.annual_borrow_rate < 0.0
            || !self.annual_cash_rate.is_finite()
        {
            return Err(invalid(
                "invalid hedge commissions, stamp duty or funding rates",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeReplayReport {
    pub final_state: CbHedgeInventoryState,
    pub final_total_wealth: f64,
    pub total_net_pnl: f64,
    /// Stock-only close-to-open PnL: the feed has no CB opening quote.
    pub overnight_gap_pnl: f64,
    /// Signed cost of unfilled sales specifically attributable to T+1 locks,
    /// over the following observed price move (positive loss, negative benefit).
    pub unhedged_t1_lock_slippage: f64,
    /// Counts partially or wholly unfilled orders, including outstanding recalls.
    pub blocked_trade_count: usize,
    pub session_pnls: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbHedgeOrder {
    /// Signed units, executed at the session's dirty CB close (0.001 tick).
    TradeCb { units: f64 },
    /// CB principal is removed now; the delivered shares become sellable next session.
    ConvertCb {
        units: f64,
        face_per_unit: f64,
        conversion_price: f64,
    },
    /// Signed shares; buys cover prior-session loans first, remaining buys lock T+1.
    TradeStock { shares: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeSessionOrders {
    pub date: Date,
    /// Executed in order, permitting CB T+0 round trips but not stock round trips.
    pub close_orders: Vec<CbHedgeOrder>,
}

#[derive(Clone, Copy, Default)]
struct StockFill {
    filled: f64,
    blocked: bool,
    locked_residual: f64,
}

fn stock_trade(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relaxed: bool,
) -> StockFill {
    stock_trade_with_constraints(state, shares, price, limits, config, relaxed, relaxed)
}

fn stock_trade_with_constraints(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relax_t1: bool,
    relax_locate: bool,
) -> StockFill {
    if shares == 0.0 {
        return StockFill::default();
    }
    if (shares > 0.0 && limits.0) || (shares < 0.0 && limits.1) {
        return StockFill {
            blocked: true,
            ..StockFill::default()
        };
    }
    if shares > 0.0 {
        let prior = state.short_borrowed_shares - state.same_day_borrowed_shares;
        let cover = shares.min(if relax_t1 {
            state.short_borrowed_shares
        } else {
            prior
        });
        // Only the explicitly counterfactual relaxation can return today's loans.
        state.same_day_borrowed_shares -= (cover - prior).max(0.0);
        state.short_borrowed_shares -= cover;
        state.locked_today_shares += shares - cover;
        state.cash -= shares * price * (1.0 + config.stock_commission_bps / 10_000.0);
        StockFill {
            filled: shares,
            ..StockFill::default()
        }
    } else {
        let requested = -shares;
        let sell = requested.min(state.sellable_shares);
        state.sellable_shares -= sell;
        let mut remaining = requested - sell;
        if relax_t1 {
            let locked = remaining.min(state.locked_today_shares);
            state.locked_today_shares -= locked;
            remaining -= locked;
            let pending = remaining.min(state.pending_conversion_shares);
            state.pending_conversion_shares -= pending;
            remaining -= pending;
        }
        let borrow = if relax_locate {
            remaining
        } else {
            remaining.min((state.locate_capacity_shares - state.short_borrowed_shares).max(0.0))
        };
        state.short_borrowed_shares += borrow;
        state.same_day_borrowed_shares += borrow;
        remaining -= borrow;
        let filled = requested - remaining;
        state.cash += filled
            * price
            * (1.0 - (config.stock_commission_bps + config.stock_stamp_duty_sell_bps) / 10_000.0);
        StockFill {
            filled: -filled,
            blocked: remaining > 1e-12,
            locked_residual: remaining
                .min(state.locked_today_shares + state.pending_conversion_shares),
        }
    }
}

fn cover_recall(
    state: &mut CbHedgeInventoryState,
    recall: &mut f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
) -> StockFill {
    *recall = recall.min(state.short_borrowed_shares);
    let eligible = state.short_borrowed_shares - state.same_day_borrowed_shares;
    let in_kind = recall.min(state.sellable_shares).min(eligible);
    state.sellable_shares -= in_kind;
    state.short_borrowed_shares -= in_kind;
    *recall -= in_kind;
    let eligible = state.short_borrowed_shares - state.same_day_borrowed_shares;
    let mut fill = stock_trade(state, recall.min(eligible), price, limits, config, false);
    *recall = (*recall - fill.filled).max(0.0);
    fill.blocked |= *recall > 1e-12;
    fill
}

/// Causal delta replay of a fixed CB book. At each open retry the previous
/// close's target; at each close target -cb_units * cb_model_delta. The initial
/// state is measured at the first open; its existing locks do NOT release until
/// the second supplied exchange session. Initial CB marking uses first dirty close.
/// Sessions must be a complete ordered exchange-session tape (no calendar is supplied).
pub fn replay_cb_t0_t1_hedge_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, None, config)
}

/// Explicit execution variant: replaces automatic delta orders, not financing,
/// distributions or mandatory recall handling. No order is silently reordered.
pub fn replay_cb_t0_t1_hedge_book_with_orders(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: &[CbHedgeSessionOrders],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, Some(orders), config)
}

fn replay_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: Option<&[CbHedgeSessionOrders]>,
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    initial.validate()?;
    config.validate()?;
    if sessions.is_empty() {
        return Err(invalid("replay requires at least one marked session"));
    }
    for (index, bar) in sessions.iter().enumerate() {
        if (index > 0 && bar.date <= sessions[index - 1].date)
            || [bar.stock_open, bar.stock_close, bar.cb_dirty_close]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || [
                bar.stock_dividend_per_share,
                bar.cb_coupon_per_unit,
                bar.borrow_recall_shares,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
            || !(bar.cb_dirty_close * 1000.0).is_finite()
            || !bar.cb_model_delta.is_finite()
            || (bar.limit_up_locked && bar.limit_down_locked)
            || (bar.cb_dirty_close * 1000.0 - (bar.cb_dirty_close * 1000.0).round()).abs() > 1e-7
        {
            return Err(invalid(
                "invalid/unsorted session bar or off-tick dirty CB price",
            ));
        }
    }
    if let Some(orders) = orders {
        if orders.windows(2).any(|w| w[0].date >= w[1].date)
            || orders
                .iter()
                .any(|o| sessions.binary_search_by_key(&o.date, |s| s.date).is_err())
        {
            return Err(invalid(
                "orders must be chronological and match supplied sessions",
            ));
        }
        for order in orders.iter().flat_map(|x| &x.close_orders) {
            let valid = match *order {
                CbHedgeOrder::TradeCb { units } => units.is_finite(),
                CbHedgeOrder::TradeStock { shares } => shares.is_finite(),
                CbHedgeOrder::ConvertCb {
                    units,
                    face_per_unit,
                    conversion_price,
                } => {
                    units.is_finite()
                        && units >= 0.0
                        && face_per_unit.is_finite()
                        && face_per_unit > 0.0
                        && conversion_price.is_finite()
                        && conversion_price > 0.0
                }
            };
            if !valid {
                return Err(invalid("invalid hedge execution instruction"));
            }
        }
    }
    let initial_wealth = initial.wealth(sessions[0].stock_open, sessions[0].cb_dirty_close);
    let mut state = *initial;
    let mut previous_wealth = initial_wealth;
    let mut gap = 0.0;
    let mut slippage = 0.0;
    let mut prior_locked_residual = 0.0;
    let mut blocked = 0;
    let mut pnls = Vec::with_capacity(sessions.len());
    let mut recall = (state.short_borrowed_shares - state.locate_capacity_shares).max(0.0);
    for (index, bar) in sessions.iter().enumerate() {
        if index > 0 {
            let prior = &sessions[index - 1];
            let dt = (bar.date - prior.date) as f64 / 365.0;
            gap += state.net_shares() * (bar.stock_open - prior.stock_close);
            slippage -= prior_locked_residual * (bar.stock_open - prior.stock_close);
            state.cash = state.cash * (config.annual_cash_rate * dt).exp()
                - state.short_borrowed_shares * prior.stock_close * config.annual_borrow_rate * dt;
            state.next_session();
        }
        // Cash distributions precede today's executions; short stock owes its dividend.
        state.cash += (state.sellable_shares + state.locked_today_shares
            - state.short_borrowed_shares)
            * bar.stock_dividend_per_share
            + state.cb_units * bar.cb_coupon_per_unit;
        state.locate_capacity_shares =
            (state.locate_capacity_shares - bar.borrow_recall_shares).max(0.0);
        recall = (recall + bar.borrow_recall_shares)
            .min(state.short_borrowed_shares)
            .max((state.short_borrowed_shares - state.locate_capacity_shares).max(0.0));
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_open,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        let mut opening_lock = 0.0;
        if orders.is_none() && index > 0 {
            let requested =
                -state.cb_units * sessions[index - 1].cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_open,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            opening_lock = fill.locked_residual;
        }
        slippage -= opening_lock * (bar.stock_close - bar.stock_open);
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_close,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        prior_locked_residual = 0.0;
        if let Some(tape) = orders {
            if let Ok(i) = tape.binary_search_by_key(&bar.date, |o| o.date) {
                for order in &tape[i].close_orders {
                    match *order {
                        CbHedgeOrder::TradeStock { shares } => {
                            let fill = stock_trade(
                                &mut state,
                                shares,
                                bar.stock_close,
                                (bar.limit_up_locked, bar.limit_down_locked),
                                config,
                                false,
                            );
                            blocked += usize::from(fill.blocked);
                            prior_locked_residual += fill.locked_residual;
                        }
                        CbHedgeOrder::TradeCb { units } => {
                            let filled = cb_trade(&mut state, units, bar.cb_dirty_close, config);
                            blocked += usize::from(filled != units);
                        }
                        CbHedgeOrder::ConvertCb {
                            units,
                            face_per_unit,
                            conversion_price,
                        } => {
                            let filled = units.min(state.cb_units);
                            blocked += usize::from(filled != units);
                            state.cb_units -= filled;
                            state.pending_conversion_shares +=
                                filled * face_per_unit / conversion_price;
                        }
                    }
                }
            }
        } else {
            let requested = -state.cb_units * bar.cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_close,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            prior_locked_residual = fill.locked_residual;
        }
        prior_locked_residual =
            prior_locked_residual.min(state.locked_today_shares + state.pending_conversion_shares);
        state.validate()?;
        let wealth = state.wealth(bar.stock_close, bar.cb_dirty_close);
        finite(&[wealth, gap, slippage])?;
        pnls.push(wealth - previous_wealth);
        previous_wealth = wealth;
    }
    finite(&[initial_wealth, previous_wealth - initial_wealth])?;
    Ok(CbHedgeReplayReport {
        final_state: state,
        final_total_wealth: previous_wealth,
        total_net_pnl: previous_wealth - initial_wealth,
        overnight_gap_pnl: gap,
        unhedged_t1_lock_slippage: slippage,
        blocked_trade_count: blocked,
        session_pnls: pnls,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbConstrainedHedgeGridConfig {
    pub initial_stock_price: f64,
    pub annual_stock_volatility: f64,
    /// Physical drift for the expectation, not necessarily risk neutral.
    pub annual_stock_drift: f64,
    pub horizon_sessions: usize,
    /// At least two permits an intraday T+1 constraint; one is a close-only model.
    pub periods_per_session: usize,
    pub trading_sessions_per_year: usize,
    /// Strictly ordered signed SHARE orders, containing zero. Partial fills are
    /// inadmissible DP actions; the relaxation contains every constrained action.
    pub stock_trade_sizes: Vec<f64>,
    pub max_states: usize,
    pub execution: CbHedgeExecutionConfig,
    /// Terminal CB payoff max(redemption, conversion_ratio * S); no early exercise.
    pub terminal_cb_redemption: f64,
    pub terminal_conversion_ratio: f64,
    /// V_T = target_cash + target_cb_units * terminal CB payoff.
    /// Zero target_cb_units hedges an owned CB to a cash target; a positive value
    /// can instead represent a CB liability to replicate from cash/stock.
    pub target_cash: f64,
    pub target_cb_units: f64,
}

impl Default for CbConstrainedHedgeGridConfig {
    fn default() -> Self {
        Self {
            initial_stock_price: 10.0,
            annual_stock_volatility: 0.3,
            annual_stock_drift: 0.0,
            horizon_sessions: 2,
            periods_per_session: 2,
            trading_sessions_per_year: 252,
            stock_trade_sizes: vec![-10.0, 0.0, 10.0],
            max_states: 250_000,
            execution: CbHedgeExecutionConfig::default(),
            terminal_cb_redemption: 100.0,
            terminal_conversion_ratio: 10.0,
            target_cash: 100.0,
            target_cb_units: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbConstrainedHedgePolicyReport {
    pub min_expected_squared_hedging_error: f64,
    pub unconstrained_hedging_error: f64,
    /// Difference in MSE (includes bias), removing BOTH T+1 and locate constraints.
    pub t1_constraint_variance_penalty: f64,
    /// Shares bought positive / sold negative, selected at the initial node.
    pub optimal_initial_stock_trade: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HedgeKey {
    step: usize,
    spot: i32,
    inventory: [u64; 6],
}

struct HedgeDp<'a> {
    config: &'a CbConstrainedHedgeGridConfig,
    relaxed: bool,
    steps: usize,
    dt: f64,
    jump: f64,
    p_up: f64,
    memo: BTreeMap<HedgeKey, (f64, f64)>,
    visited: usize,
}

impl HedgeDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_index: i32,
        state: CbHedgeInventoryState,
    ) -> Result<(f64, f64), CbPricingError> {
        let key = HedgeKey {
            step,
            spot: spot_index,
            inventory: [
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.same_day_borrowed_shares,
                state.cash,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        };
        if let Some(value) = self.memo.get(&key) {
            return Ok(*value);
        }
        self.visited += 1;
        if self.visited > self.config.max_states {
            return Err(CbPricingError::ResourceLimit(
                "hedge DP exceeds max_states".into(),
            ));
        }
        let spot = self.config.initial_stock_price
            * if self.jump == 0.0 {
                (self.config.annual_stock_drift * self.dt * step as f64).exp()
            } else {
                (self.jump * f64::from(spot_index)).exp()
            };
        finite(&[spot])?;
        if spot <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
        if step == self.steps {
            let cb = self
                .config
                .terminal_cb_redemption
                .max(self.config.terminal_conversion_ratio * spot);
            let target = self.config.target_cash + self.config.target_cb_units * cb;
            let error = (state.wealth(spot, cb) - target).powi(2);
            finite(&[error])?;
            self.memo.insert(key, (error, 0.0));
            return Ok((error, 0.0));
        }
        let mut best = (f64::INFINITY, 0.0);
        // Zero first gives a stable no-turnover tie break.
        for trade in std::iter::once(0.0).chain(
            self.config
                .stock_trade_sizes
                .iter()
                .copied()
                .filter(|x| *x != 0.0),
        ) {
            // Including the original execution transition in the relaxation is
            // essential: a clipped action grid or forced netting is NOT a superset.
            for relax_execution in [false, true]
                .into_iter()
                .take(if self.relaxed { 2 } else { 1 })
            {
                let mut after = state;
                let fill = stock_trade(
                    &mut after,
                    trade,
                    spot,
                    (false, false),
                    &self.config.execution,
                    relax_execution,
                );
                if fill.blocked || fill.filled != trade {
                    continue;
                }
                after.cash = after.cash * (self.config.execution.annual_cash_rate * self.dt).exp()
                    - after.short_borrowed_shares
                        * spot
                        * self.config.execution.annual_borrow_rate
                        * self.dt;
                if (step + 1).is_multiple_of(self.config.periods_per_session) {
                    after.next_session();
                }
                after.validate()?;
                let error = if self.jump == 0.0 {
                    self.value(step + 1, spot_index, after)?.0
                } else {
                    let mut error = 0.0;
                    for (movement, probability) in [(-1, 1.0 - self.p_up), (1, self.p_up)] {
                        if probability > 0.0 {
                            error +=
                                probability * self.value(step + 1, spot_index + movement, after)?.0;
                        }
                    }
                    error
                };
                if error < best.0 {
                    best = (error, trade);
                }
            }
        }
        finite(&[best.0])?;
        self.memo.insert(key, best);
        Ok(best)
    }
}

/// Exact backward induction on a finite binomial/action grid, with inventory,
/// unsettled shares AND cash in the state. No continuous-hedge approximation or
/// fitted variance penalty. Both solves have the same cash/CB liability, fees and
/// action grid; only stock sellability/locate feasibility is relaxed.
pub fn solve_cb_t0_t1_constrained_hedge(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
) -> Result<CbConstrainedHedgePolicyReport, CbPricingError> {
    let HedgeLaw {
        steps,
        dt,
        jump,
        p_up,
    } = hedge_law(initial, config, false)?;
    let solve = |relaxed| {
        HedgeDp {
            config,
            relaxed,
            steps,
            dt,
            jump,
            p_up,
            memo: BTreeMap::new(),
            visited: 0,
        }
        .value(0, 0, *initial)
    };
    let (error, trade) = solve(false)?;
    let unconstrained = solve(true)?.0;
    let penalty = error - unconstrained;
    if penalty < -1e-10 * (1.0 + error) {
        return Err(CbPricingError::Solver(
            "hedge relaxation did not contain constrained policies".into(),
        ));
    }
    Ok(CbConstrainedHedgePolicyReport {
        min_expected_squared_hedging_error: error,
        unconstrained_hedging_error: unconstrained,
        t1_constraint_variance_penalty: penalty.max(0.0),
        optimal_initial_stock_trade: trade,
    })
}

fn cb_trade(
    state: &mut CbHedgeInventoryState,
    units: f64,
    price: f64,
    config: &CbHedgeExecutionConfig,
) -> f64 {
    let filled = units.max(-state.cb_units);
    state.cb_units += filled;
    state.cash -= filled * price + filled.abs() * price * config.cb_commission_bps / 10_000.0;
    filled
}

#[derive(Clone, Copy)]
struct HedgeLaw {
    steps: usize,
    dt: f64,
    jump: f64,
    p_up: f64,
}

fn hedge_law(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
    allow_recall: bool,
) -> Result<HedgeLaw, CbPricingError> {
    initial.validate()?;
    config.execution.validate()?;
    if !config.initial_stock_price.is_finite()
        || config.initial_stock_price <= 0.0
        || !config.annual_stock_volatility.is_finite()
        || config.annual_stock_volatility < 0.0
        || !config.annual_stock_drift.is_finite()
        || !config.target_cash.is_finite()
        || [
            config.terminal_cb_redemption,
            config.terminal_conversion_ratio,
            config.target_cb_units,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || config.horizon_sessions == 0
        || config.periods_per_session == 0
        || config.trading_sessions_per_year == 0
        || config.max_states == 0
        || config.stock_trade_sizes.iter().any(|x| !x.is_finite())
        || config.stock_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || !config.stock_trade_sizes.contains(&0.0)
        || (!allow_recall && initial.short_borrowed_shares > initial.locate_capacity_shares)
    {
        return Err(invalid(
            "invalid hedge DP law, action grid, liability or inventory",
        ));
    }
    let steps = config
        .horizon_sessions
        .checked_mul(config.periods_per_session)
        .ok_or_else(|| CbPricingError::ResourceLimit("hedge horizon overflow".into()))?;
    if steps > 64 || config.stock_trade_sizes.len() > 101 || config.max_states > 2_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "hedge DP grid exceeds resource bounds".into(),
        ));
    }
    let dt = 1.0 / config.trading_sessions_per_year as f64 / config.periods_per_session as f64;
    let jump = config.annual_stock_volatility * dt.sqrt();
    let p_up = if jump == 0.0 {
        0.5
    } else {
        ((config.annual_stock_drift * dt).exp() - (-jump).exp()) / (jump.exp() - (-jump).exp())
    };
    if !p_up.is_finite() || !(0.0..=1.0).contains(&p_up) {
        return Err(invalid("hedge CRR drift outside branch bounds"));
    }
    Ok(HedgeLaw {
        steps,
        dt,
        jump,
        p_up,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct T0T1PolicyStateKey {
    pub step: usize,
    pub spot_node: i32,
    /// Pre-observation [CB, sellable, locked, pending, short, locate, cash, new loans].
    pub inventory_bits: [u64; 8],
}

impl T0T1PolicyStateKey {
    pub fn new(
        step: usize,
        spot_node: i32,
        state: &CbHedgeInventoryState,
    ) -> Result<Self, CbPricingError> {
        state.validate()?;
        Ok(Self {
            step,
            spot_node,
            inventory_bits: [
                state.cb_units,
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.locate_capacity_shares,
                state.cash,
                state.same_day_borrowed_shares,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1HedgeAction {
    pub stock_shares: f64,
    pub cb_units: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyDecision {
    /// Index also selects execution: in world A the first action-grid half
    /// preserves T+1 financing, the second permits immediate unlocking.
    pub action_index: usize,
    pub expected_squared_error: f64,
    /// Same order as the exported actions; None is an infeasible complete fill.
    pub action_values: Vec<Option<f64>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1NodeInput {
    pub cb_dirty_price: f64,
    pub cb_delta: f64,
    pub cb_gamma: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Total available ceiling before this observation's recall.
    pub locate_capacity_shares: f64,
    pub borrow_recall_shares: f64,
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyConfig {
    /// Per world: grid.max_states and at most 20 million action-value cells.
    pub grid: CbConstrainedHedgeGridConfig,
    /// Strictly increasing signed CB orders containing zero; no CB shorting.
    pub cb_trade_sizes: Vec<f64>,
    /// Row k has k+1 nodes ordered down to up, including the terminal row.
    /// In the deterministic limit every entry describes the same spot.
    pub node_inputs: Vec<Vec<T0T1NodeInput>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1SolvedPolicy {
    pub initial: CbHedgeInventoryState,
    pub config: T0T1PolicyConfig,
    /// Two equal copies of the no-trade-first stock-major/CB-minor grid.
    /// In A these select constrained/unlocked execution respectively; in B/C
    /// the second copy is equivalent and deterministic ties select the first.
    pub actions: Vec<T0T1HedgeAction>,
    pub policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub t1_relaxed_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub no_proxy_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub constrained_expected_squared_error: f64,
    pub t1_relaxed_expected_squared_error: f64,
    pub no_proxy_expected_squared_error: f64,
    /// A, B, C respectively, including terminal states.
    pub state_counts: [usize; 3],
    pub infeasible_action_counts: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1ReplayMode {
    OnGridExact,
    /// Spot-linear per-action values at identical inventory/cash and compatible
    /// node constraints/quotes. No cash/inventory extrapolation is supported.
    InterpolatedContinuation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeSessionBar {
    pub step: usize,
    pub session_index: usize,
    pub stock_price: f64,
    pub node: T0T1NodeInput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1PolicyWorld {
    T1Relaxed,
    NoProxy,
    WithProxy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T0T1ReplayExecution {
    pub step: usize,
    pub session_index: usize,
    pub world: T0T1PolicyWorld,
    pub action: T0T1HedgeAction,
    pub recall_covered_shares: f64,
    pub blocked_recall_shares: f64,
    /// Mandatory recalls may be blocked; selected discretionary orders fill fully.
    pub blocked_fill_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1OptimalReplayReport {
    /// Worlds A (T+1 relaxed), B (no proxy), C (with proxy).
    pub final_inventories: [CbHedgeInventoryState; 3],
    pub final_wealth: [f64; 3],
    pub realized_squared_errors: [f64; 3],
    pub executions: Vec<T0T1ReplayExecution>,
    pub delta_hedge_pnl: f64,
    pub gamma_scalping_pnl: f64,
    pub carry_and_fees_pnl: f64,
    pub model_revaluation_residual_pnl: f64,
    pub t1_lockup_cost: f64,
    pub t0_proxy_alpha: f64,
    pub net_pnl: f64,
    pub interpolation_count: usize,
}

const POLICY_WORLDS: [T0T1PolicyWorld; 3] = [
    T0T1PolicyWorld::T1Relaxed,
    T0T1PolicyWorld::NoProxy,
    T0T1PolicyWorld::WithProxy,
];

fn policy_spot(grid: &CbConstrainedHedgeGridConfig, law: HedgeLaw, step: usize, node: i32) -> f64 {
    grid.initial_stock_price
        * if law.jump == 0.0 {
            (grid.annual_stock_drift * law.dt * step as f64).exp()
        } else {
            (law.jump * f64::from(node)).exp()
        }
}

fn policy_payoff(grid: &CbConstrainedHedgeGridConfig, spot: f64) -> f64 {
    grid.terminal_cb_redemption
        .max(grid.terminal_conversion_ratio * spot)
}

fn policy_close(a: f64, b: f64) -> bool {
    a.is_finite()
        && b.is_finite()
        && (a - b).abs() <= 32.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0)
}

fn cb_quote_on_tick(price: f64) -> bool {
    let ticks = price * 1000.0;
    price > 0.0 && ticks.is_finite() && (ticks - ticks.round()).abs() <= 1e-7
}

fn validate_policy_node(node: &T0T1NodeInput, terminal: bool) -> Result<(), CbPricingError> {
    finite(&[node.cb_delta, node.cb_gamma])?;
    if [
        node.cb_dirty_price,
        node.stock_dividend_per_share,
        node.cb_coupon_per_unit,
        node.locate_capacity_shares,
        node.borrow_recall_shares,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || (!terminal && !cb_quote_on_tick(node.cb_dirty_price))
        || (node.limit_up_locked && node.limit_down_locked)
    {
        return Err(invalid(
            "invalid policy quote, tick, distribution, locate or execution limits",
        ));
    }
    Ok(())
}

fn validate_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<HedgeLaw, CbPricingError> {
    let law = hedge_law(initial, &config.grid, true)?;
    if config.cb_trade_sizes.len() > 101 {
        return Err(CbPricingError::ResourceLimit(
            "CB action grid exceeds 101 orders".into(),
        ));
    }
    if !config.cb_trade_sizes.contains(&0.0)
        || config.cb_trade_sizes.iter().any(|x| !x.is_finite())
        || config.cb_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || config.node_inputs.len() != law.steps + 1
    {
        return Err(invalid(
            "invalid CB action grid or triangular observation horizon",
        ));
    }
    for (step, row) in config.node_inputs.iter().enumerate() {
        if row.len() != step + 1 {
            return Err(invalid("policy node inputs must have triangular shape"));
        }
        for (i, node) in row.iter().enumerate() {
            validate_policy_node(node, step == law.steps)?;
            let spot = policy_spot(&config.grid, law, step, 2 * i as i32 - step as i32);
            if !spot.is_finite() || spot <= 0.0 {
                return Err(CbPricingError::NonFiniteResult);
            }
            if step == law.steps
                && !policy_close(node.cb_dirty_price, policy_payoff(&config.grid, spot))
            {
                return Err(invalid(
                    "terminal CB quote must equal the specified terminal payoff",
                ));
            }
            if law.jump == 0.0 && *node != row[0] {
                return Err(invalid(
                    "deterministic node inputs must agree across each row",
                ));
            }
        }
    }
    Ok(law)
}

fn policy_node(
    config: &T0T1PolicyConfig,
    law: HedgeLaw,
    step: usize,
    spot_node: i32,
) -> T0T1NodeInput {
    config.node_inputs[step][if law.jump == 0.0 {
        0
    } else {
        ((spot_node + step as i32) / 2) as usize
    }]
}

// Distributions precede orders. Recall obligations are carried independently of
// the total locate ceiling; a fresh quote cannot discharge a failed recall.
fn prepare_policy_node(
    mut state: CbHedgeInventoryState,
    node: T0T1NodeInput,
    spot: f64,
    execution: &CbHedgeExecutionConfig,
    pending_recall: f64,
) -> Result<(CbHedgeInventoryState, f64, f64), CbPricingError> {
    state.cash += (state.sellable_shares + state.locked_today_shares - state.short_borrowed_shares)
        * node.stock_dividend_per_share
        + state.cb_units * node.cb_coupon_per_unit;
    let old_short = state.short_borrowed_shares;
    state.locate_capacity_shares =
        (node.locate_capacity_shares - node.borrow_recall_shares).max(0.0);
    let mut recall = (pending_recall + node.borrow_recall_shares)
        .min(old_short)
        .max((old_short - state.locate_capacity_shares).max(0.0));
    cover_recall(
        &mut state,
        &mut recall,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
    );
    state.validate()?;
    Ok((state, old_short - state.short_borrowed_shares, recall))
}

// First half retains constrained financing; second half additionally unlocks stock.
fn policy_execution_world(world: T0T1PolicyWorld, index: usize, count: usize) -> T0T1PolicyWorld {
    if world == T0T1PolicyWorld::T1Relaxed && index < count / 2 {
        T0T1PolicyWorld::NoProxy
    } else {
        world
    }
}

fn execute_policy_action(
    state: CbHedgeInventoryState,
    action: T0T1HedgeAction,
    spot: f64,
    node: T0T1NodeInput,
    execution: &CbHedgeExecutionConfig,
    world: T0T1PolicyWorld,
    pending_recall: f64,
) -> Result<Option<(CbHedgeInventoryState, f64)>, CbPricingError> {
    if (world != T0T1PolicyWorld::WithProxy && action.cb_units != 0.0)
        || action.cb_units < -state.cb_units
    {
        return Ok(None);
    }
    let mut after = state;
    let mut remaining_recall = pending_recall;
    if world == T0T1PolicyWorld::T1Relaxed {
        after.next_session();
        cover_recall(
            &mut after,
            &mut remaining_recall,
            spot,
            (node.limit_up_locked, node.limit_down_locked),
            execution,
        );
    }
    let before_trade_short = after.short_borrowed_shares;
    let fill = stock_trade_with_constraints(
        &mut after,
        action.stock_shares,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
        world == T0T1PolicyWorld::T1Relaxed,
        false,
    );
    if fill.blocked || fill.filled != action.stock_shares {
        return Ok(None);
    }
    if cb_trade(&mut after, action.cb_units, node.cb_dirty_price, execution) != action.cb_units {
        return Ok(None);
    }
    if remaining_recall > 0.0 && after.short_borrowed_shares > before_trade_short {
        return Ok(None);
    }
    remaining_recall =
        (remaining_recall - (before_trade_short - after.short_borrowed_shares).max(0.0)).max(0.0);
    after.validate()?;
    Ok(Some((after, remaining_recall)))
}

fn advance_policy_state(
    mut state: CbHedgeInventoryState,
    spot: f64,
    step: usize,
    config: &CbConstrainedHedgeGridConfig,
    law: HedgeLaw,
) -> Result<CbHedgeInventoryState, CbPricingError> {
    state.cash = state.cash * (config.execution.annual_cash_rate * law.dt).exp()
        - state.short_borrowed_shares * spot * config.execution.annual_borrow_rate * law.dt;
    if (step + 1).is_multiple_of(config.periods_per_session) {
        state.next_session();
    }
    state.validate()?;
    Ok(state)
}

struct PolicyDp<'a> {
    config: &'a T0T1PolicyConfig,
    actions: &'a [T0T1HedgeAction],
    world: T0T1PolicyWorld,
    law: HedgeLaw,
    policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    recall_obligations: BTreeMap<T0T1PolicyStateKey, f64>,
    visited: usize,
    infeasible: usize,
}

impl PolicyDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_node: i32,
        state: CbHedgeInventoryState,
        pending_recall: f64,
    ) -> Result<f64, CbPricingError> {
        let key = T0T1PolicyStateKey::new(step, spot_node, &state)?;
        if self
            .recall_obligations
            .insert(key, pending_recall)
            .is_some_and(|old| old != pending_recall)
        {
            return Err(CbPricingError::UnsupportedClause(
                "legacy exported policy key aliases distinct pending-recall states".into(),
            ));
        }
        if let Some(decision) = self.policy.get(&key) {
            return Ok(decision.expected_squared_error);
        }
        self.visited += 1;
        if self.visited > self.config.grid.max_states
            || self.visited.saturating_mul(self.actions.len()) > 20_000_000
        {
            return Err(CbPricingError::ResourceLimit(
                "policy exceeds state/action-value budget".into(),
            ));
        }
        let spot = policy_spot(&self.config.grid, self.law, step, spot_node);
        let node = policy_node(self.config, self.law, step, spot_node);
        let (state, _, pending_recall) = prepare_policy_node(
            state,
            node,
            spot,
            &self.config.grid.execution,
            pending_recall,
        )?;
        let mut decision = T0T1PolicyDecision {
            action_index: 0,
            expected_squared_error: f64::INFINITY,
            action_values: vec![None; self.actions.len()],
        };
        if step == self.law.steps {
            let target = self.config.grid.target_cash
                + self.config.grid.target_cb_units * policy_payoff(&self.config.grid, spot);
            decision.expected_squared_error =
                (state.wealth(spot, node.cb_dirty_price) - target).powi(2);
            decision.action_values[0] = Some(decision.expected_squared_error);
        } else {
            for (i, &action) in self.actions.iter().enumerate() {
                let Some((after, remaining_recall)) = execute_policy_action(
                    state,
                    action,
                    spot,
                    node,
                    &self.config.grid.execution,
                    policy_execution_world(self.world, i, self.actions.len()),
                    pending_recall,
                )?
                else {
                    self.infeasible += 1;
                    continue;
                };
                let after = advance_policy_state(after, spot, step, &self.config.grid, self.law)?;
                let value = if self.law.jump == 0.0 {
                    self.value(step + 1, spot_node, after, remaining_recall)?
                } else {
                    let mut total = 0.0;
                    for (movement, p) in [(-1, 1.0 - self.law.p_up), (1, self.law.p_up)] {
                        if p > 0.0 {
                            total += p * self.value(
                                step + 1,
                                spot_node + movement,
                                after,
                                remaining_recall,
                            )?;
                        }
                    }
                    total
                };
                finite(&[value])?;
                decision.action_values[i] = Some(value);
                if value < decision.expected_squared_error {
                    decision.action_index = i;
                    decision.expected_squared_error = value;
                }
            }
        }
        finite(&[decision.expected_squared_error])?;
        let value = decision.expected_squared_error;
        self.policy.insert(key, decision);
        Ok(value)
    }
}

/// Three matched finite-state Bellman solves. A removes only T+1 locks, B keeps
/// T+1 without CB trades, C also admits T+0 CB trades. The legacy solver's
/// both-constraints-relaxed comparison is intentionally a different API.
pub fn solve_cb_t0_t1_constrained_hedge_with_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<T0T1SolvedPolicy, CbPricingError> {
    let law = validate_policy(initial, config)?;
    let actions = policy_actions(config);
    let mut maps = Vec::with_capacity(3);
    let mut values = [0.0; 3];
    let mut state_counts = [0; 3];
    let mut infeasible_action_counts = [0; 3];
    for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
        let mut dp = PolicyDp {
            config,
            actions: &actions,
            world,
            law,
            policy: BTreeMap::new(),
            recall_obligations: BTreeMap::new(),
            visited: 0,
            infeasible: 0,
        };
        values[i] = dp.value(
            0,
            0,
            *initial,
            (initial.short_borrowed_shares - initial.locate_capacity_shares).max(0.0),
        )?;
        state_counts[i] = dp.visited;
        infeasible_action_counts[i] = dp.infeasible;
        maps.push(dp.policy);
    }
    let policy = maps.pop().unwrap();
    let no_proxy_policy = maps.pop().unwrap();
    let t1_relaxed_policy = maps.pop().unwrap();
    Ok(T0T1SolvedPolicy {
        initial: *initial,
        config: config.clone(),
        actions,
        policy,
        t1_relaxed_policy,
        no_proxy_policy,
        constrained_expected_squared_error: values[2],
        t1_relaxed_expected_squared_error: values[0],
        no_proxy_expected_squared_error: values[1],
        state_counts,
        infeasible_action_counts,
    })
}

fn policy_actions(config: &T0T1PolicyConfig) -> Vec<T0T1HedgeAction> {
    let mut actions = vec![T0T1HedgeAction::default()];
    for &stock_shares in &config.grid.stock_trade_sizes {
        for &cb_units in &config.cb_trade_sizes {
            if stock_shares != 0.0 || cb_units != 0.0 {
                actions.push(T0T1HedgeAction {
                    stock_shares,
                    cb_units,
                });
            }
        }
    }
    actions.extend(actions.clone());
    actions
}

fn check_policy_decision(
    decision: &T0T1PolicyDecision,
    actions: usize,
) -> Result<(), CbPricingError> {
    if decision.action_values.len() != actions
        || decision.action_index >= actions
        || !decision.expected_squared_error.is_finite()
        || decision.expected_squared_error < 0.0
        || decision
            .action_values
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || *v < 0.0)
        || decision.action_values[decision.action_index] != Some(decision.expected_squared_error)
    {
        return Err(invalid("invalid stored policy decision/action values"));
    }
    Ok(())
}

fn unsupported_policy_domain() -> CbPricingError {
    CbPricingError::UnsupportedClause(
        "policy continuation has no compatible spot/inventory/cash/constraint stencil".into(),
    )
}

fn same_policy_constraints(a: T0T1NodeInput, b: T0T1NodeInput) -> bool {
    a.stock_dividend_per_share == b.stock_dividend_per_share
        && a.cb_coupon_per_unit == b.cb_coupon_per_unit
        && a.locate_capacity_shares == b.locate_capacity_shares
        && a.borrow_recall_shares == b.borrow_recall_shares
        && a.limit_up_locked == b.limit_up_locked
        && a.limit_down_locked == b.limit_down_locked
}

#[allow(clippy::too_many_arguments)]
fn replay_decision(
    solved: &T0T1SolvedPolicy,
    map: &BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    before: CbHedgeInventoryState,
    prepared: CbHedgeInventoryState,
    bar: &CbHedgeSessionBar,
    law: HedgeLaw,
    world: T0T1PolicyWorld,
    mode: T0T1ReplayMode,
) -> Result<(usize, bool), CbPricingError> {
    let bits = T0T1PolicyStateKey::new(bar.step, 0, &before)?.inventory_bits;
    let mut lower = None;
    let mut upper = None;
    // Scan only the current time row; the map is also the complete exported cache.
    let start = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MIN,
        inventory_bits: [0; 8],
    };
    let end = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MAX,
        inventory_bits: [u64::MAX; 8],
    };
    for (key, value) in map.range(start..=end) {
        if key.inventory_bits != bits {
            continue;
        }
        if (law.jump == 0.0 && key.spot_node != 0)
            || (law.jump != 0.0
                && (key.spot_node < -(bar.step as i32)
                    || key.spot_node > bar.step as i32
                    || (key.spot_node + bar.step as i32) % 2 != 0))
        {
            return Err(invalid("invalid stored policy spot node"));
        }
        check_policy_decision(value, solved.actions.len())?;
        let node = policy_node(&solved.config, law, bar.step, key.spot_node);
        let spot = policy_spot(&solved.config.grid, law, bar.step, key.spot_node);
        if policy_close(spot, bar.stock_price) && node == bar.node {
            return Ok((value.action_index, false));
        }
        if !same_policy_constraints(node, bar.node) {
            continue;
        }
        if spot < bar.stock_price && lower.is_none_or(|(s, _, _)| spot > s) {
            lower = Some((spot, node, value));
        }
        if spot > bar.stock_price && upper.is_none_or(|(s, _, _)| spot < s) {
            upper = Some((spot, node, value));
        }
    }
    if mode == T0T1ReplayMode::OnGridExact {
        return Err(invalid(
            "observation or full inventory state is absent from the exact policy",
        ));
    }
    let (lo, hi) = lower.zip(upper).ok_or_else(unsupported_policy_domain)?;
    let w = (bar.stock_price - lo.0) / (hi.0 - lo.0);
    if !policy_close(
        bar.node.cb_dirty_price,
        lo.1.cb_dirty_price * (1.0 - w) + hi.1.cb_dirty_price * w,
    ) {
        return Err(unsupported_policy_domain());
    }
    let mut best = (0, f64::INFINITY);
    for (i, &action) in solved.actions.iter().enumerate() {
        if execute_policy_action(
            prepared,
            action,
            bar.stock_price,
            bar.node,
            &solved.config.grid.execution,
            policy_execution_world(world, i, solved.actions.len()),
            0.0,
        )?
        .is_none()
        {
            continue;
        }
        let (a, b) =
            lo.2.action_values
                .get(i)
                .copied()
                .flatten()
                .zip(hi.2.action_values.get(i).copied().flatten())
                .ok_or_else(unsupported_policy_domain)?;
        let value = a * (1.0 - w) + b * w;
        finite(&[value])?;
        if value < best.1 {
            best = (i, value);
        }
    }
    if !best.1.is_finite() {
        return Err(unsupported_policy_domain());
    }
    Ok((best.0, true))
}

/// Observations, distributions and recalls are contemporaneous. Terminal marks
/// are post-distribution, with no terminal discretionary trade. Component P&L
/// uses A's prior-observation Greeks; B/C enter only through matched wealth gaps.
pub fn replay_cb_t0_t1_optimal_policy(
    solved: &T0T1SolvedPolicy,
    tape: &[CbHedgeSessionBar],
    mode: T0T1ReplayMode,
) -> Result<T0T1OptimalReplayReport, CbPricingError> {
    let law = validate_policy(&solved.initial, &solved.config)?;
    if mode == T0T1ReplayMode::InterpolatedContinuation
        && (solved.initial.short_borrowed_shares > solved.initial.locate_capacity_shares
            || solved
                .config
                .node_inputs
                .iter()
                .flatten()
                .any(|n| n.borrow_recall_shares > 0.0))
    {
        return Err(CbPricingError::UnsupportedClause(
            "pending recalls require exact policy replay".into(),
        ));
    }
    if tape.len() != law.steps + 1 || solved.actions != policy_actions(&solved.config) {
        return Err(invalid(
            "policy replay requires a complete horizon and the solved action grid",
        ));
    }
    let mut previous_node = 0;
    for (step, bar) in tape.iter().enumerate() {
        validate_policy_node(&bar.node, step == law.steps)?;
        if bar.step != step
            || bar.session_index != step / solved.config.grid.periods_per_session
            || !bar.stock_price.is_finite()
            || bar.stock_price <= 0.0
        {
            return Err(invalid(
                "unsorted policy observations or mismatched exchange sessions",
            ));
        }
        if step == law.steps
            && !policy_close(
                bar.node.cb_dirty_price,
                policy_payoff(&solved.config.grid, bar.stock_price),
            )
        {
            return Err(invalid("replay terminal mark differs from payoff"));
        }
        if mode == T0T1ReplayMode::OnGridExact {
            let node = if law.jump == 0.0 {
                0
            } else {
                (0..=step)
                    .map(|i| 2 * i as i32 - step as i32)
                    .find(|&z| {
                        policy_close(
                            bar.stock_price,
                            policy_spot(&solved.config.grid, law, step, z),
                        )
                    })
                    .ok_or_else(|| invalid("stock observation is off the solved grid"))?
            };
            if !policy_close(
                bar.stock_price,
                policy_spot(&solved.config.grid, law, step, node),
            ) || bar.node != policy_node(&solved.config, law, step, node)
                || (step > 0 && law.jump != 0.0 && (node - previous_node).abs() != 1)
                || (step > 0
                    && law.jump != 0.0
                    && ((node > previous_node && law.p_up == 0.0)
                        || (node < previous_node && law.p_up == 1.0)))
            {
                return Err(invalid(
                    "tape is not a reachable path of the solved observation law",
                ));
            }
            previous_node = node;
        } else {
            let low = policy_spot(&solved.config.grid, law, step, -(step as i32));
            let high = policy_spot(&solved.config.grid, law, step, step as i32);
            if (bar.stock_price < low && !policy_close(bar.stock_price, low))
                || (bar.stock_price > high && !policy_close(bar.stock_price, high))
            {
                return Err(unsupported_policy_domain());
            }
        }
    }
    let initial_wealth = solved
        .initial
        .wealth(tape[0].stock_price, tape[0].node.cb_dirty_price);
    let maps = [
        &solved.t1_relaxed_policy,
        &solved.no_proxy_policy,
        &solved.policy,
    ];
    let mut states = [solved.initial; 3];
    let mut recalls = [(solved.initial.short_borrowed_shares
        - solved.initial.locate_capacity_shares)
        .max(0.0); 3];
    let mut executions = Vec::with_capacity(tape.len() * 3);
    let mut delta = 0.0;
    let mut gamma = 0.0;
    let mut carry = 0.0;
    let mut residual = 0.0;
    let mut interpolation_count = 0;
    for (step, bar) in tape.iter().enumerate() {
        if step > 0 {
            let prior = &tape[step - 1];
            let ds = bar.stock_price - prior.stock_price;
            delta += (states[0].net_shares() + states[0].cb_units * prior.node.cb_delta) * ds;
            let g = 0.5 * states[0].cb_units * prior.node.cb_gamma * ds * ds;
            gamma += g;
            residual += states[0].cb_units
                * (bar.node.cb_dirty_price - prior.node.cb_dirty_price - prior.node.cb_delta * ds)
                - g;
            let cash = states[0].cash;
            for state in &mut states {
                *state = advance_policy_state(
                    *state,
                    prior.stock_price,
                    step - 1,
                    &solved.config.grid,
                    law,
                )?;
            }
            carry += states[0].cash - cash;
        }
        for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
            let before = states[i];
            let (prepared, covered, blocked) = prepare_policy_node(
                before,
                bar.node,
                bar.stock_price,
                &solved.config.grid.execution,
                recalls[i],
            )?;
            let (index, interpolated) =
                if step == law.steps && mode == T0T1ReplayMode::InterpolatedContinuation {
                    (0, false) // Terminal payoff is known analytically, not fitted.
                } else {
                    replay_decision(solved, maps[i], before, prepared, bar, law, world, mode)?
                };
            interpolation_count += usize::from(interpolated);
            let action = *solved
                .actions
                .get(index)
                .ok_or_else(|| invalid("policy action index is out of range"))?;
            if step == law.steps && index != 0 {
                return Err(invalid("terminal policy must not trade"));
            }
            let (after, remaining_recall) = execute_policy_action(
                prepared,
                action,
                bar.stock_price,
                bar.node,
                &solved.config.grid.execution,
                policy_execution_world(world, index, solved.actions.len()),
                blocked,
            )?
            .ok_or_else(|| invalid("stored policy action is infeasible"))?;
            states[i] = after;
            recalls[i] = remaining_recall;
            if i == 0 {
                carry += states[i].wealth(bar.stock_price, bar.node.cb_dirty_price)
                    - before.wealth(bar.stock_price, bar.node.cb_dirty_price);
            }
            executions.push(T0T1ReplayExecution {
                step,
                session_index: bar.session_index,
                world,
                action,
                recall_covered_shares: covered + blocked - remaining_recall,
                blocked_recall_shares: remaining_recall,
                blocked_fill_count: usize::from(remaining_recall > 0.0),
            });
        }
    }
    let last = &tape[law.steps];
    let wealth = states.map(|s| s.wealth(last.stock_price, last.node.cb_dirty_price));
    let target = solved.config.grid.target_cash
        + solved.config.grid.target_cb_units * policy_payoff(&solved.config.grid, last.stock_price);
    let errors = wealth.map(|w| (w - target).powi(2));
    finite(&wealth)?;
    finite(&errors)?;
    finite(&[initial_wealth, delta, gamma, carry, residual])?;
    finite(&[
        wealth[0] - wealth[1],
        wealth[2] - wealth[1],
        wealth[2] - initial_wealth,
    ])?;
    Ok(T0T1OptimalReplayReport {
        final_inventories: states,
        final_wealth: wealth,
        realized_squared_errors: errors,
        executions,
        delta_hedge_pnl: delta,
        gamma_scalping_pnl: gamma,
        carry_and_fees_pnl: carry,
        model_revaluation_residual_pnl: residual,
        t1_lockup_cost: wealth[0] - wealth[1],
        t0_proxy_alpha: wealth[2] - wealth[1],
        net_pnl: wealth[2] - initial_wealth,
        interpolation_count,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailConfig {
    pub as_of: Date,
    pub last_trading_session: Date,
    pub last_conversion_session: Date,
    /// Listing of shares elected on as_of, not those elected at the cutoff.
    pub share_listing_session: Date,
    pub redemption_payment_session: Date,
    pub cb_units: f64,
    pub cb_dirty_bid: f64,
    pub stock_bid: f64,
    pub sellable_shares: f64,
    pub borrowed_shares: f64,
    pub locate_capacity_shares: f64,
    /// Conditional on delivery, before the notice supply-impact haircut.
    pub expected_unwind_stock_price: f64,
    pub stressed_unwind_stock_price: f64,
    /// Stress recall of newly located hedge shares before delivery. Existing
    /// borrow is an unchanged baseline liability, but consumes locate capacity.
    pub borrow_recall_shares: f64,
    /// No current sell depth; stress also leaves delivered shares unsold/marked.
    pub stock_limit_down_locked: bool,
    pub execution: CbHedgeExecutionConfig,
    pub notice: crate::RedemptionNoticeWindowConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ForcedRedemptionTailAction {
    SellCbBeforeTradingStop,
    ConvertAndHedgeWithExistingOrLocate,
    ConvertUnhedgedNextDayUnwind,
    HoldInNoticeWindow,
    AcceptForcedRedemptionCash,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailActionValue {
    pub action: ForcedRedemptionTailAction,
    pub feasible: bool,
    pub reason: Option<String>,
    pub expected_net_pv: Option<f64>,
    pub stressed_pnl: Option<f64>,
    pub actually_hedged_shares: f64,
    pub residual_unhedged_shares: f64,
    pub stressed_unhedged_shares: f64,
    pub stressed_unwind_blocked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailReport {
    pub integer_share_entitlement: u64,
    pub residual_cash_entitlement: f64,
    pub residual_cash_payment_date: Date,
    pub actions: Vec<ForcedRedemptionTailActionValue>,
    pub best_feasible_action: Option<ForcedRedemptionTailAction>,
    pub notice: crate::RedemptionNoticeWindowReport,
}

fn tail_sessions(
    contract: &ResolvedConvertibleBond,
    left: Date,
    right: Date,
) -> Result<usize, CbPricingError> {
    let mut date = left;
    let mut count = 0;
    while date < right {
        if count == 512 {
            return Err(CbPricingError::ResourceLimit(
                "tail session horizon exceeds 512".into(),
            ));
        }
        date = contract.calendar.advance_business_days(date, 1)?;
        count += 1;
    }
    if date != right {
        return Err(invalid("tail endpoint is not an exchange session"));
    }
    Ok(count)
}

fn tail_no_conversion_contract(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut cash = contract.clone();
    cash.spec
        .spec
        .conversion
        .suspension_windows
        .push(crate::ConversionSuspension {
            start_date: cash.spec.spec.conversion.window_start,
            end_date: cash.spec.spec.conversion.window_end,
        });
    cash
}

fn tail_cash_contract(
    contract: &ResolvedConvertibleBond,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    let mut cash = tail_no_conversion_contract(contract);
    cash.spec.spec.holder_puts.clear();
    cash.event_book = crate::ResolvedEventBook::new(
        cash.event_book
            .events
            .into_iter()
            .filter(|e| !matches!(e.kind, EventKind::HolderPut { .. }))
            .collect(),
        cash.event_book.conflict_policy,
    )?;
    Ok(cash)
}

/// Cash-financed-lot PV, relative to leaving the existing stock/borrow book
/// unchanged. Realized cash accrues at the execution cash rate to the later of
/// listing/payment, then discounts on the market curve. Holding uses the same
/// stock/default law with cash discounted at that account rate, and continuous
/// entitlements (not a promise of executable liquidity). The attached notice
/// report retains ordinary market discounting.
/// Conversion alternatives use integer whole-lot shares; stock substitution
/// consumes delivered shares to restore existing inventory, never free stock.
/// Stress is a scenario P&L, not an arbitrage guarantee. A limit-down remainder
/// is marked, not falsely reported as a completed sale.
pub fn evaluate_cb_forced_redemption_tail_unwind(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &ForcedRedemptionTailConfig,
) -> Result<ForcedRedemptionTailReport, CbPricingError> {
    config.execution.validate()?;
    market.validate()?;
    if config.as_of != contract.valuation_date
        || config.as_of != market.valuation_date
        || config.last_trading_session < contract.spec.spec.listing_date
        || config.last_trading_session > config.last_conversion_session
        || config.last_conversion_session > config.redemption_payment_session
        || config.as_of > config.redemption_payment_session
        || config.share_listing_session <= config.as_of
        || config.borrowed_shares > config.locate_capacity_shares
        || !config.cb_units.is_finite()
        || config.cb_units <= 0.0
        || !cb_quote_on_tick(config.cb_dirty_bid)
        || !config.stock_bid.is_finite()
        || config.stock_bid <= 0.0
        || [
            config.sellable_shares,
            config.borrowed_shares,
            config.locate_capacity_shares,
            config.expected_unwind_stock_price,
            config.stressed_unwind_stock_price,
            config.borrow_recall_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(invalid("invalid tail dates, lot, quotes or inventories"));
    }
    for date in [
        config.as_of,
        config.last_trading_session,
        config.last_conversion_session,
        config.share_listing_session,
        config.redemption_payment_session,
    ] {
        if !contract.calendar.is_business_day(date)? {
            return Err(invalid("tail dates must be resolved exchange sessions"));
        }
    }
    let election_end = config.last_conversion_session.max(config.as_of);
    let listing_lag = tail_sessions(contract, config.as_of, config.share_listing_session)?;
    if config.notice.notice_trade_sessions
        != tail_sessions(
            contract,
            config.as_of,
            config.last_trading_session.max(config.as_of),
        )?
        || config.notice.notice_conversion_sessions
            != tail_sessions(contract, config.as_of, election_end)?
        || config.notice.payment_settlement_sessions
            != tail_sessions(contract, election_end, config.redemption_payment_session)?
        || config.notice.t1_delivery_lag_sessions != listing_lag
        || listing_lag
            < contract
                .spec
                .spec
                .conversion
                .settlement_lag_days
                .max(contract.spec.spec.conversion_settlement.settlement_lag_days)
                as usize
    {
        return Err(invalid(
            "notice/listing dates disagree with supplied sessions or legal settlement lag",
        ));
    }
    let minimum = contract
        .spec
        .spec
        .conversion
        .minimum_units
        .max(contract.spec.spec.conversion_settlement.minimum_units);
    let may_convert = config.cb_units >= minimum
        && config.as_of <= config.last_conversion_session
        && contract.conversion_is_available(config.as_of);
    // Check the original support boundary before constructing any counterfactual.
    let original_notice =
        crate::evaluate_cb_redemption_notice_window(contract, market, &config.notice)?;
    let cash_contract = tail_cash_contract(contract)?;
    let no_conversion = tail_no_conversion_contract(contract);
    let held_contract = if config.cb_units < minimum {
        &no_conversion
    } else {
        contract
    };
    let cash_notice =
        crate::evaluate_cb_redemption_notice_window(&cash_contract, market, &config.notice)?;
    let funded_notice = |contract: &ResolvedConvertibleBond, market: &ConvertibleMarketSnapshot| {
        crate::structural::notice_window_with_cash_rate(
            contract,
            market,
            &config.notice,
            Some(config.execution.annual_cash_rate),
        )
    };
    let funded_hold = funded_notice(held_contract, market)?;
    let funded_cash = funded_notice(&cash_contract, market)?;
    let notice = if config.as_of > config.last_conversion_session {
        cash_notice
    } else if config.cb_units < minimum {
        crate::evaluate_cb_redemption_notice_window(held_contract, market, &config.notice)?
    } else {
        original_notice
    };
    let strike = contract.events_on(config.as_of).iter().fold(
        contract.state.conversion_price,
        |k, e| match e.kind {
            EventKind::Reset {
                price,
                trigger: None,
                ..
            } => k.min(price),
            _ => k,
        },
    );
    let principal = contract.state.outstanding_principal;
    let ratio = contract.state.conversion_ratio * (contract.state.conversion_price / strike);
    if !policy_close(ratio, principal / strike) {
        return Err(CbPricingError::UnsupportedClause("tail residual-principal cash formula requires the current principal/strike conversion ratio".into()));
    }
    let total_principal = config.cb_units * principal;
    let (whole, residual) =
        crate::state::whole_share_entitlement(config.cb_units, principal, strike)
            .ok_or_else(|| invalid("conversion amounts exceed exact decimal settlement domain"))?;
    if whole >= 1_u64 << 53 {
        return Err(CbPricingError::ResourceLimit(
            "integer share entitlement exceeds exact f64 range".into(),
        ));
    }
    let shares = whole as f64;
    finite(&[total_principal, residual])?;
    if residual > 0.0
        && !(contract.spec.spec.conversion.fractional_cash_in_lieu
            && contract
                .spec
                .spec
                .conversion_settlement
                .fractional_cash_in_lieu)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fractional conversion without residual-principal cash settlement is not supported"
                .into(),
        ));
    }
    let t_listing = (config.share_listing_session - config.as_of) as f64 / 365.0;
    let t_payment = (config.redemption_payment_session - config.as_of) as f64 / 365.0;
    let horizon = t_listing.max(t_payment);
    let discount = market.discount_factor(horizon);
    let cash_pv = |cash: f64, t: f64| {
        cash * (config.execution.annual_cash_rate * (horizon - t)).exp() * discount
    };
    let initial_cost = cash_pv(config.cb_units * config.cb_dirty_bid, 0.0);
    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let survival = |t: f64| market.survival_probability(t) / market.survival_probability(0.0);
    let delivery_survival = survival(t_listing);
    let residual_factor = survival(t_payment) + recovery * (1.0 - survival(t_payment));
    finite(&[discount, initial_cost, delivery_survival, residual_factor])?;
    if discount <= 0.0
        || !(0.0..=1.0).contains(&delivery_survival)
        || !(0.0..=1.0).contains(&residual_factor)
    {
        return Err(invalid("invalid tail discount/survival law"));
    }
    let accrued = if contract.spec.spec.conversion.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        crate::cashflows::exercise_accrued_amount(
            &contract.coupons,
            config.as_of,
            contract.spec.spec.face_per_unit,
        ) * config.cb_units
    } else {
        0.0
    };
    let today_coupon: f64 = contract
        .events_on(config.as_of)
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount * config.cb_units)
        .sum();
    let sell_fee = (config.execution.stock_commission_bps
        + config.execution.stock_stamp_duty_sell_bps)
        / 10_000.0;
    let buy_fee = config.execution.stock_commission_bps / 10_000.0;
    let capacity =
        config.sellable_shares + (config.locate_capacity_shares - config.borrowed_shares).max(0.0);
    finite(&[capacity, accrued, today_coupon])?;
    let hedge = shares.min(capacity);
    let convert_value = |hedged: f64, stress: bool| -> Result<(f64, f64), CbPricingError> {
        let borrowed = (hedged - config.sellable_shares).max(0.0);
        let recalled = if stress {
            config.borrow_recall_shares.min(borrowed)
        } else {
            0.0
        };
        let remaining_hedge = hedged - recalled;
        let unwind = if stress {
            config.stressed_unwind_stock_price
        } else {
            config.expected_unwind_stock_price
        };
        let locked = stress && config.stock_limit_down_locked;
        let mut book = CbHedgeInventoryState {
            sellable_shares: config.sellable_shares,
            short_borrowed_shares: config.borrowed_shares,
            locate_capacity_shares: config.locate_capacity_shares,
            ..Default::default()
        };
        let fill = stock_trade(
            &mut book,
            -hedged,
            config.stock_bid,
            (false, config.stock_limit_down_locked),
            &config.execution,
            false,
        );
        if fill.blocked || fill.filled != -hedged {
            return Err(invalid("tail hedge exceeds executable inventory/locate"));
        }
        // A stress purchase offsets new shorts but cannot return that vintage
        // today. Gross borrowing continues to accrue fees until lawful return.
        stock_trade(
            &mut book,
            recalled,
            config.stock_bid,
            (false, false),
            &config.execution,
            false,
        );
        let survivor = (shares - remaining_hedge)
            * unwind
            * (1.0 - config.notice.conversion_supply_impact_bps / 10_000.0)
            * if locked { 1.0 } else { 1.0 - sell_fee };
        // Pending share default follows the notice receivable convention. Any
        // hedged stock still has to be replaced, including substitution stock.
        let default_cash = recovery * shares * unwind - remaining_hedge * unwind * (1.0 + buy_fee);
        let delivery = delivery_survival * survivor + (1.0 - delivery_survival) * default_cash;
        let borrow_fee =
            borrowed * config.stock_bid * config.execution.annual_borrow_rate * t_listing;
        let pv = cash_pv(book.cash + accrued + today_coupon, 0.0)
            + cash_pv(delivery - borrow_fee, t_listing)
            + cash_pv(residual * residual_factor, t_payment)
            - initial_cost;
        finite(&[pv])?;
        Ok((pv, shares - remaining_hedge))
    };
    let mut stress_market = market.clone();
    // Zero spot is a supported liquidation scenario, but not a market snapshot.
    // At zero stock, suppress conversion but preserve any senior put rights.
    let stressed_notice = if config.stressed_unwind_stock_price == 0.0 {
        funded_notice(&no_conversion, market)?
    } else {
        stress_market.spot = config.stressed_unwind_stock_price;
        if let Some(surface) = &mut stress_market.equity_surface {
            surface.spot = stress_market.spot;
        }
        funded_notice(held_contract, &stress_market)?
    };
    let mut actions = Vec::with_capacity(5);
    for action in [
        ForcedRedemptionTailAction::SellCbBeforeTradingStop,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind,
        ForcedRedemptionTailAction::HoldInNoticeWindow,
        ForcedRedemptionTailAction::AcceptForcedRedemptionCash,
    ] {
        let reason = match action {
            ForcedRedemptionTailAction::SellCbBeforeTradingStop
                if config.as_of > config.last_trading_session
                    || contract.spec.spec.transfer_restrictions.restricted =>
            {
                Some("CB trading has stopped or transfers are restricted")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
            | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind
                if !may_convert =>
            {
                Some("conversion cutoff, eligibility or minimum units prohibit this election")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                if config.stock_limit_down_locked || hedge == 0.0 =>
            {
                Some("no executable stock sell depth or inventory/locate capacity")
            }
            ForcedRedemptionTailAction::HoldInNoticeWindow
                if config.as_of >= config.last_conversion_session =>
            {
                Some("no notice election sessions remain")
            }
            _ => None,
        };
        let mut row = ForcedRedemptionTailActionValue {
            action,
            feasible: reason.is_none(),
            reason: reason.map(str::to_owned),
            expected_net_pv: None,
            stressed_pnl: None,
            actually_hedged_shares: 0.0,
            residual_unhedged_shares: 0.0,
            stressed_unhedged_shares: 0.0,
            stressed_unwind_blocked: false,
        };
        if row.feasible {
            let (expected, stress) = match action {
                ForcedRedemptionTailAction::SellCbBeforeTradingStop => {
                    let mut book = CbHedgeInventoryState {
                        cb_units: config.cb_units,
                        ..Default::default()
                    };
                    cb_trade(
                        &mut book,
                        -config.cb_units,
                        config.cb_dirty_bid,
                        &config.execution,
                    );
                    let pv = cash_pv(book.cash, 0.0) - initial_cost;
                    (pv, pv)
                }
                ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind => {
                    let hedged = if action
                        == ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                    {
                        hedge
                    } else {
                        0.0
                    };
                    let (expected, _) = convert_value(hedged, false)?;
                    let (stress, exposed) = convert_value(hedged, true)?;
                    row.actually_hedged_shares = hedged;
                    row.residual_unhedged_shares = shares - hedged;
                    row.stressed_unhedged_shares = exposed;
                    row.stressed_unwind_blocked = config.stock_limit_down_locked && exposed > 0.0;
                    (expected, stress)
                }
                ForcedRedemptionTailAction::HoldInNoticeWindow => (
                    cash_pv(config.cb_units * funded_hold.irrevocable_notice_price, 0.0)
                        - initial_cost,
                    cash_pv(
                        config.cb_units * stressed_notice.irrevocable_notice_price,
                        0.0,
                    ) - initial_cost,
                ),
                ForcedRedemptionTailAction::AcceptForcedRedemptionCash => {
                    let pv = cash_pv(config.cb_units * funded_cash.irrevocable_notice_price, 0.0)
                        - initial_cost;
                    (pv, pv)
                }
            };
            finite(&[expected, stress])?;
            row.expected_net_pv = Some(expected);
            row.stressed_pnl = Some(stress);
        }
        actions.push(row);
    }
    actions.sort_by(|a, b| match (a.expected_net_pv, b.expected_net_pv) {
        (Some(x), Some(y)) if x == y => a.action.cmp(&b.action),
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.action.cmp(&b.action),
    });
    Ok(ForcedRedemptionTailReport {
        integer_share_entitlement: shares as u64,
        residual_cash_entitlement: residual,
        residual_cash_payment_date: config.redemption_payment_session,
        best_feasible_action: actions.iter().find(|a| a.feasible).map(|a| a.action),
        actions,
        notice,
    })
}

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
            crate::resolve::default_settlement(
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

fn put_precedes_call(contract: &ResolvedConvertibleBond) -> bool {
    let priority = &contract.event_book.conflict_policy.priority;
    priority
        .iter()
        .position(|p| *p == ExerciseConflictPriority::HolderPut)
        < priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::IssuerCall)
}

// Exact funded lending ledger. Restricted proceeds are assets, not purchase funding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CbLendingCashAccounts {
    pub free_cash_fen: u128,
    pub restricted_short_proceeds_fen: u128,
    pub margin_collateral_fen: u128,
    pub credit_facility_drawn_fen: u128,
    pub credit_facility_limit_fen: u128,
}
impl CbLendingCashAccounts {
    fn total(&self) -> Result<u128, CbPricingError> {
        lending_add(
            lending_add(self.free_cash_fen, self.restricted_short_proceeds_fen)?,
            self.margin_collateral_fen,
        )
    }
    fn spend(&mut self, amount: u128, restricted: bool) -> Result<(), CbPricingError> {
        let r = if restricted {
            amount.min(self.restricted_short_proceeds_fen)
        } else {
            0
        };
        let free = amount - r;
        let draw = free.saturating_sub(self.free_cash_fen);
        if draw
            > self
                .credit_facility_limit_fen
                .saturating_sub(self.credit_facility_drawn_fen)
        {
            return Err(invalid(
                "insufficient free cash/committed credit; short proceeds are segregated",
            ));
        }
        self.credit_facility_drawn_fen = lending_add(self.credit_facility_drawn_fen, draw)?;
        self.free_cash_fen = lending_add(self.free_cash_fen, draw)? - free;
        self.restricted_short_proceeds_fen -= r;
        Ok(())
    }
}
fn lending_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("lending money overflow"))
}
fn lending_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("lending money overflow"))
}
fn lending_shares(a: u64, b: u64) -> Result<u64, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("lending share overflow"))
}
fn lending_cash(q: u64, p: u128) -> Result<u128, CbPricingError> {
    lending_mul(u128::from(q), p)
}
fn lending_ratio(n: u128, ratio: f64) -> Result<u128, CbPricingError> {
    let (a, b) =
        crate::state::decimal_ratio(ratio).ok_or_else(|| invalid("invalid margin ratio"))?;
    // Collateral requirements round upward, unlike disposal cash receipts.
    let product = lending_mul(n, a)?;
    lending_add(product / b, u128::from(product % b != 0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbLenderSource {
    CsfTransfer,
    BrokerInventory,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbBorrowLot {
    pub lot_id: String,
    pub lender_source: CbLenderSource,
    pub shares: u64,
    pub open_date: Date,
    pub earliest_return_date: Date,
    pub maturity_date: Date,
    pub recall_deadline: Option<Date>,
    pub annual_fee_bps: u32,
    pub restricted_proceeds_fen: u128,
    pub margin_collateral_fen: u128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbPendingConversionCohort {
    pub cohort_id: String,
    pub bonds_converted: u64,
    pub shares_deliverable: u64,
    pub cash_in_lieu_fen: u128,
    pub election_date: Date,
    pub available_date: Date,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CbOwnedShareBucket {
    pub sellable_shares: u64,
    pub locked_today_shares: u64,
    pub pending_cohorts: Vec<CbPendingConversionCohort>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbLendingResetProposal {
    pub conversion_price_fen: u128,
    pub meeting_date: Date,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbInstitutionalLendingState {
    pub conversion_price_fen: u128,
    pub active_bonds: u64,
    /// Passive outside holders retain issuer claims when this account sells CBs.
    pub external_bonds: u64,
    pub owned_shares: CbOwnedShareBucket,
    pub borrow_lots: Vec<CbBorrowLot>,
    pub cash: CbLendingCashAccounts,
    pub call_notice_deadline: Option<Date>,
    pub call_cash_per_bond_fen: u128,
    pub legal_history_mask: u32,
    pub halted_reason: Option<String>,
    pub last_session: Option<Date>,
    pub last_stock_price_fen: u128,
    pub pending_reset: Option<CbLendingResetProposal>,
    pub issuer_cash_fen: u128,
    /// Includes liquid cash; conversions do not raise assets.
    pub issuer_assets_fen: u128,
    pub original_shares: u64,
    pub issued_conversion_shares: u64,
    pub issuer_defaulted: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingTerms {
    pub conversion_settlement_lag_days: u32,
    pub csf_paused: bool,
    pub initial_short_margin_ratio: f64,
    pub maintenance_margin_ratio: f64,
    pub forced_buyin_penalty_bps: u32,
    pub call_triggers_lender_recall: bool,
    pub dividend_triggers_lender_recall: bool,
    pub recall_notice_sessions: u32,
    pub lot_size_shares: u64,
    pub quorum_shares: u64,
    pub recuse_bondholders: bool,
    pub reset_floor_fen: u128,
    pub max_explored_states: usize,
    pub annual_credit_fee_bps: u32,
}
impl Default for CbInstitutionalLendingTerms {
    fn default() -> Self {
        Self {
            conversion_settlement_lag_days: 1,
            csf_paused: false,
            initial_short_margin_ratio: 1.0,
            maintenance_margin_ratio: 1.0,
            forced_buyin_penalty_bps: 0,
            call_triggers_lender_recall: true,
            dividend_triggers_lender_recall: false,
            recall_notice_sessions: 1,
            lot_size_shares: 1,
            quorum_shares: 1,
            recuse_bondholders: true,
            reset_floor_fen: 1,
            max_explored_states: 100_000,
            annual_credit_fee_bps: 0,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbLendingBorrowOffer {
    pub offer_id: String,
    pub lender_source: CbLenderSource,
    pub available_shares: u64,
    pub maturity_date: Date,
    pub annual_fee_bps: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum CbLendingBoardAction {
    #[default]
    Hold,
    Call {
        deadline: Date,
    },
    Reset {
        conversion_price_fen: u128,
    },
    ProposeResetToShareholders {
        conversion_price_fen: u128,
        meeting_date: Date,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CbInstitutionalLendingAction {
    pub action_id: String,
    pub buy_cb_bonds: u64,
    pub sell_cb_bonds: u64,
    pub buy_stock_shares: u64,
    pub sell_owned_shares: u64,
    pub short_sell_new_shares: u64,
    pub borrow_offer_id: Option<String>,
    pub return_shares_by_buy: u64,
    pub return_shares_from_inventory: u64,
    pub holder_convert_bonds: u64,
    pub holder_put_bonds: u64,
    pub vote_for_reset: bool,
    pub board: CbLendingBoardAction,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingNode {
    pub date: Date,
    pub stock_bid_fen: u128,
    pub stock_ask_fen: u128,
    pub cb_bid_fen: u128,
    pub cb_ask_fen: u128,
    pub session_locate_supply_shares: u64,
    pub session_ask_depth_shares: u64,
    pub session_bid_depth_shares: u64,
    pub cb_depth_bonds: u64,
    pub stock_trading_halted: bool,
    pub cb_trading_halted: bool,
    pub conversion_suspended: bool,
    pub limit_up: bool,
    pub limit_down: bool,
    pub dividend_fen_per_share: u128,
    pub borrow_offers: Vec<CbLendingBorrowOffer>,
    /// Exogenous notices observable before this session's trading.
    pub recalls: Vec<(String, Date)>,
    /// Resolved close rights, not prices from a future execution session.
    pub call_eligible: bool,
    pub reset_eligible: bool,
    pub put_eligible: bool,
    pub other_attending_shares: u64,
    pub other_yes_shares: u64,
    pub legal_history_mask: u32,
    pub issuer_default: bool,
    pub successors: Vec<(usize, f64)>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingTransition {
    pub state: CbInstitutionalLendingState,
    pub external_cash_received_fen: u128,
    pub external_cash_paid_fen: u128,
    pub borrow_fees_fen: u128,
    pub manufactured_dividends_fen: u128,
    pub newly_borrowed_shares: u64,
    pub returned_shares: u64,
    pub forced_buyin_shares: u64,
    pub missed_return_shares: u64,
    pub cash_conservation_residual_fen: i128,
    pub share_conservation_residual: i128,
    pub loan_conservation_residual: i128,
    pub cb_bond_conservation_residual: i128,
}
fn lending_position(s: &CbInstitutionalLendingState) -> Result<(u64, u64), CbPricingError> {
    let owned = s.owned_shares.pending_cohorts.iter().try_fold(
        lending_shares(
            s.owned_shares.sellable_shares,
            s.owned_shares.locked_today_shares,
        )?,
        |a, c| lending_shares(a, c.shares_deliverable),
    )?;
    let loans = s
        .borrow_lots
        .iter()
        .try_fold(0, |a, l| lending_shares(a, l.shares))?;
    Ok((owned, loans))
}
fn lending_validate(s: &CbInstitutionalLendingState) -> Result<(), CbPricingError> {
    if s.conversion_price_fen == 0
        || s.original_shares == 0
        || s.issuer_cash_fen > s.issuer_assets_fen
        || s.cash.credit_facility_drawn_fen > s.cash.credit_facility_limit_fen
    {
        return Err(invalid("invalid lending capital/cash state"));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut restricted = 0;
    let mut margin = 0;
    for l in &s.borrow_lots {
        if l.lot_id.is_empty()
            || !ids.insert(&l.lot_id)
            || l.shares == 0
            || l.earliest_return_date <= l.open_date
            || l.maturity_date < l.earliest_return_date
            || l.recall_deadline
                .is_some_and(|d| d < l.earliest_return_date)
        {
            return Err(invalid("invalid/duplicate lending vintage"));
        }
        restricted = lending_add(restricted, l.restricted_proceeds_fen)?;
        margin = lending_add(margin, l.margin_collateral_fen)?;
    }
    if restricted != s.cash.restricted_short_proceeds_fen || margin != s.cash.margin_collateral_fen
    {
        return Err(invalid(
            "loan tags must equal, not duplicate, restricted cash accounts",
        ));
    }
    ids.clear();
    for c in &s.owned_shares.pending_cohorts {
        if c.cohort_id.is_empty()
            || !ids.insert(&c.cohort_id)
            || c.bonds_converted == 0
            || c.available_date < c.election_date
        {
            return Err(invalid("invalid/duplicate pending conversion cohort"));
        }
    }
    lending_position(s)?;
    lending_shares(s.active_bonds, s.external_bonds)?;
    Ok(())
}
fn lending_spend(
    s: &mut CbInstitutionalLendingState,
    amount: u128,
    restricted: bool,
) -> Result<(), CbPricingError> {
    let before = s.cash.restricted_short_proceeds_fen;
    s.cash.spend(amount, restricted)?;
    let mut used = before - s.cash.restricted_short_proceeds_fen;
    for lot in &mut s.borrow_lots {
        let take = used.min(lot.restricted_proceeds_fen);
        lot.restricted_proceeds_fen -= take;
        used -= take;
    }
    if used != 0 {
        return Err(invalid("restricted proceeds tag mismatch"));
    }
    Ok(())
}
fn lending_due(lot: &CbBorrowLot) -> Date {
    lot.recall_deadline
        .map_or(lot.maturity_date, |d| d.min(lot.maturity_date))
}

fn lending_resolved_cash(quantity: u64, amount: f64) -> Result<u128, CbPricingError> {
    // Contractual cash is rounded once per account, not once per bond. Quotes
    // and executable proceeds continue to use the strict downward cash helper.
    let value = inst_decimal(amount)?.times(&ExactRatio::integer(lending_cash(quantity, 100)?))?;
    let half = value.denominator / 2 + value.denominator % 2;
    inst_add(
        value.numerator / value.denominator,
        u128::from(value.numerator % value.denominator >= half),
    )
}

fn lending_maturity(contract: &ResolvedConvertibleBond) -> Result<(Date, f64), CbPricingError> {
    contract
        .event_book
        .events
        .iter()
        .find_map(|e| {
            (matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(contract, e))
                .then_some((e.date, e.cash_amount))
        })
        .ok_or_else(|| invalid("missing resolved maturity redemption"))
}

fn lending_return(
    s: &mut CbInstitutionalLendingState,
    mut q: u64,
    date: Date,
    due_only: bool,
) -> Result<(), CbPricingError> {
    for l in &mut s.borrow_lots {
        if date < l.earliest_return_date || (due_only && lending_due(l) > date) {
            continue;
        }
        let take = q.min(l.shares);
        let release_r =
            lending_mul(l.restricted_proceeds_fen, u128::from(take))? / u128::from(l.shares);
        let release_m =
            lending_mul(l.margin_collateral_fen, u128::from(take))? / u128::from(l.shares);
        l.restricted_proceeds_fen -= release_r;
        l.margin_collateral_fen -= release_m;
        s.cash.restricted_short_proceeds_fen -= release_r;
        s.cash.margin_collateral_fen -= release_m;
        s.cash.free_cash_fen =
            lending_add(s.cash.free_cash_fen, lending_add(release_r, release_m)?)?;
        l.shares -= take;
        q -= take;
        if q == 0 {
            break;
        }
    }
    s.borrow_lots.retain(|l| l.shares > 0);
    if q != 0 {
        return Err(invalid("T+1 return exceeds eligible loans"));
    }
    Ok(())
}
fn lending_recall_all(s: &mut CbInstitutionalLendingState, deadline: Date) {
    for l in &mut s.borrow_lots {
        let deadline = deadline.max(l.earliest_return_date);
        l.recall_deadline = Some(l.recall_deadline.map_or(deadline, |d| d.min(deadline)));
    }
}
fn lending_issuer_debit(
    s: &mut CbInstitutionalLendingState,
    amount: u128,
) -> Result<(), CbPricingError> {
    if amount > s.issuer_cash_fen {
        return Err(invalid("issuer cash payment is unfunded"));
    }
    s.issuer_cash_fen -= amount;
    s.issuer_assets_fen -= amount;
    Ok(())
}
fn lending_issuer_pay(
    s: &mut CbInstitutionalLendingState,
    amount: u128,
) -> Result<(), CbPricingError> {
    lending_issuer_debit(s, amount)?;
    s.cash.free_cash_fen = lending_add(s.cash.free_cash_fen, amount)?;
    Ok(())
}

fn lending_nominal_ratio(contract: &ResolvedConvertibleBond) -> Result<(), CbPricingError> {
    let spec = &contract.spec.spec;
    if inst_decimal(spec.conversion.initial_ratio)?
        .times(&inst_decimal(spec.conversion.initial_price)?)?
        != inst_decimal(spec.face_per_unit)?
    {
        return Err(CbPricingError::UnsupportedClause(
            "lending requires original nominal conversion ratio".into(),
        ));
    }
    Ok(())
}

/// One immutable session transaction. Trading precedes after-close governance;
/// announcements can change tomorrow's recall, never today's elapsed execution.
/// The node supplies resolved rights and a finite executable quote book.
pub fn advance_cb_institutional_lending_state(
    contract: &ResolvedConvertibleBond,
    terms: &CbInstitutionalLendingTerms,
    input: &CbInstitutionalLendingState,
    node: &CbInstitutionalLendingNode,
    action: &CbInstitutionalLendingAction,
) -> Result<CbInstitutionalLendingTransition, CbPricingError> {
    lending_nominal_ratio(contract)?;
    lending_validate(input)?;
    let downward_reset_active = !contract.spec.spec.resets.is_empty()
        || input.pending_reset.is_some()
        || matches!(
            &action.board,
            CbLendingBoardAction::Reset { .. }
                | CbLendingBoardAction::ProposeResetToShareholders { .. }
        );
    if downward_reset_active
        && !terms.recuse_bondholders
        && (input.active_bonds > 0 || input.external_bonds > 0)
    {
        return Err(invalid(
            "downward reset requires mandatory record-date CB-holder recusal",
        ));
    }
    let date = node.date;
    if !contract.calendar.is_business_day(date)?
        || input.last_session.is_some_and(|d| d >= date)
        || node.stock_ask_fen < node.stock_bid_fen
        || node.cb_ask_fen < node.cb_bid_fen
        || terms.lot_size_shares == 0
        || terms.recall_notice_sessions == 0
        || !terms.initial_short_margin_ratio.is_finite()
        || terms.initial_short_margin_ratio < 0.0
        || !terms.maintenance_margin_ratio.is_finite()
        || terms.maintenance_margin_ratio < 0.0
        || node.other_yes_shares > node.other_attending_shares
    {
        return Err(invalid(
            "invalid lending session, quote, margin or governance terms",
        ));
    }
    if !matches!(
        contract.spec.spec.instrument_class,
        InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
    ) {
        return Err(invalid("lending kernel requires issuer-converting CB"));
    }
    if contract.event_book.events.iter().any(|e| {
        e.date >= contract.valuation_date
            && matches!(
                e.kind,
                EventKind::CorporateAction(_) | EventKind::MandatoryConversion
            )
    }) {
        return Err(CbPricingError::UnsupportedClause("normalize corporate/mandatory events into lending titles before using this session kernel".into()));
    }
    let spec = &contract.spec.spec;
    if spec.credit_support.secured
        || spec.credit_support.guarantor.is_some()
        || !spec.default_terms.policy.deterministic_supported()
        || spec.conversion.accrued_interest
        || spec.conversion_settlement.accrued_interest_on_conversion
        || spec.issuer_calls.iter().any(|c| c.clean_price)
        || spec.holder_puts.iter().any(|p| p.clean_price)
    {
        return Err(CbPricingError::UnsupportedClause("lending session kernel requires unsecured cash recovery and separately resolved dirty exercise cash".into()));
    }
    let mut offer_ids = std::collections::BTreeSet::new();
    if node
        .borrow_offers
        .iter()
        .any(|o| o.offer_id.is_empty() || !offer_ids.insert(&o.offer_id))
    {
        return Err(invalid("borrow offer identities must be unique"));
    }
    let principal = crate::state::cash_proceeds_fen(1, contract.state.outstanding_principal, 0.0)
        .ok_or_else(|| invalid("CB principal overflow"))?;
    if principal == 0 {
        return Err(invalid("lending kernel requires live principal"));
    }
    let (maturity_date, maturity_cash) = lending_maturity(contract)?;
    if date > maturity_date
        && !input.issuer_defaulted
        && (input.active_bonds > 0 || input.external_bonds > 0)
    {
        return Err(invalid(
            "live lending debt has passed its resolved maturity",
        ));
    }
    if input
        .call_notice_deadline
        .is_some_and(|d| d > maturity_date)
    {
        return Err(invalid("call deadline exceeds resolved maturity"));
    }
    if let Some(last) = input.last_session {
        let skipped = |d| last < d && d < date;
        if input
            .borrow_lots
            .iter()
            .any(|l| skipped(l.maturity_date) || l.recall_deadline.is_some_and(skipped))
            || input
                .owned_shares
                .pending_cohorts
                .iter()
                .any(|c| skipped(c.available_date))
            || input.call_notice_deadline.is_some_and(skipped)
            || input
                .pending_reset
                .as_ref()
                .is_some_and(|p| skipped(p.meeting_date))
            || ((input.active_bonds > 0 || input.external_bonds > 0)
                && !input.issuer_defaulted
                && (skipped(maturity_date)
                    || spec.default_terms.default_date.is_some_and(skipped)
                    || contract
                        .event_book
                        .events
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::Coupon) && skipped(e.date))))
        {
            return Err(invalid(
                "lending tape skips a live settlement/recall/governance deadline",
            ));
        }
    }
    let mut state = input.clone();
    let before_cash = lending_add(state.cash.total()?, state.issuer_cash_fen)?;
    let before_position = lending_position(&state)?;
    let before_bonds = lending_shares(state.active_bonds, state.external_bonds)?;
    let mut retired_bonds = 0u64;
    let before_credit = state.cash.credit_facility_drawn_fen;
    let mut received = 0;
    let mut paid = 0;
    let mut fees = 0;
    let mut returned = 0;
    let mut bought = 0;
    let mut sold = 0;
    let mut converted_shares = 0;
    if let Some(last) = input.last_session {
        state.owned_shares.sellable_shares = lending_shares(
            state.owned_shares.sellable_shares,
            state.owned_shares.locked_today_shares,
        )?;
        state.owned_shares.locked_today_shares = 0;
        for l in &state.borrow_lots {
            let fee = crate::state::rational_product_floor(
                &[
                    u128::from(l.shares),
                    input.last_stock_price_fen,
                    u128::from(l.annual_fee_bps),
                    (date - last) as u128,
                ],
                &[3_650_000],
            )
            .ok_or_else(|| invalid("borrow fee overflow"))?;
            fees = lending_add(fees, fee)?;
        }
        lending_spend(&mut state, fees, true)?;
        paid = lending_add(paid, fees)?;
        let credit_fee = crate::state::rational_product_floor(
            &[
                input.cash.credit_facility_drawn_fen,
                u128::from(terms.annual_credit_fee_bps),
                (date - last) as u128,
            ],
            &[3_650_000],
        )
        .ok_or_else(|| invalid("credit fee overflow"))?;
        lending_spend(&mut state, credit_fee, false)?;
        paid = lending_add(paid, credit_fee)?;
    }
    let issuer_default = state.issuer_defaulted
        || node.issuer_default
        || contract
            .spec
            .spec
            .default_terms
            .default_date
            .is_some_and(|d| date >= d);
    if issuer_default {
        if contract.spec.spec.default_terms.equity_loss != 1.0
            || node.stock_bid_fen != 0
            || node.stock_ask_fen != 0
            || node.dividend_fen_per_share != 0
            || action.buy_cb_bonds != 0
            || action.sell_cb_bonds != 0
            || action.holder_convert_bonds != 0
            || action.holder_put_bonds != 0
            || action.board != CbLendingBoardAction::Hold
        {
            return Err(invalid(
                "total-loss default precedes issuer elections and requires absorbing zero stock marks",
            ));
        }
        if !state.issuer_defaulted {
            let residual = state
                .owned_shares
                .pending_cohorts
                .iter()
                .try_fold(0, |a, c| lending_add(a, c.cash_in_lieu_fen))?;
            let owned_debt = lending_add(lending_cash(state.active_bonds, principal)?, residual)?;
            let debt = lending_add(owned_debt, lending_cash(state.external_bonds, principal)?)?;
            let (rn, rd) =
                crate::state::decimal_ratio(contract.spec.spec.default_terms.recovery_rate)
                    .ok_or_else(|| invalid("invalid recovery"))?;
            let principal_recovery = crate::state::rational_product_floor(&[debt, rn], &[rd])
                .ok_or_else(|| invalid("default recovery overflow"))?;
            let owned_principal_recovery =
                crate::state::rational_product_floor(&[owned_debt, rn], &[rd])
                    .ok_or_else(|| invalid("default recovery overflow"))?;
            let mut due_coupon = 0;
            let mut owned_coupon = 0;
            if spec.default_terms.accrued_coupon {
                for e in contract
                    .events_on(date)
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Coupon))
                {
                    owned_coupon = lending_add(
                        owned_coupon,
                        lending_resolved_cash(state.active_bonds, e.cash_amount)?,
                    )?;
                    due_coupon = lending_add(
                        due_coupon,
                        lending_resolved_cash(before_bonds, e.cash_amount)?,
                    )?;
                }
            }
            let claim = lending_add(principal_recovery, due_coupon)?;
            let owned_claim = lending_add(owned_principal_recovery, owned_coupon)?;
            let recovery = claim.min(state.issuer_cash_fen);
            let owned_recovery = if claim == 0 {
                0
            } else {
                crate::state::rational_product_floor(&[recovery, owned_claim], &[claim])
                    .ok_or_else(|| invalid("default allocation overflow"))?
            };
            lending_issuer_pay(&mut state, owned_recovery)?;
            lending_issuer_debit(&mut state, recovery - owned_recovery)?;
            paid = lending_add(paid, recovery - owned_recovery)?;
            retired_bonds = lending_shares(state.active_bonds, state.external_bonds)?;
            state.active_bonds = 0;
            state.external_bonds = 0;
            for c in &mut state.owned_shares.pending_cohorts {
                c.cash_in_lieu_fen = 0;
            }
            state.pending_reset = None;
            state.call_notice_deadline = None;
            state.issuer_defaulted = true;
        }
    }
    let cohorts = std::mem::take(&mut state.owned_shares.pending_cohorts);
    for c in cohorts {
        if c.available_date <= date {
            state.owned_shares.sellable_shares =
                lending_shares(state.owned_shares.sellable_shares, c.shares_deliverable)?;
            state.issued_conversion_shares =
                lending_shares(state.issued_conversion_shares, c.shares_deliverable)?;
            lending_issuer_pay(&mut state, c.cash_in_lieu_fen)?;
        } else {
            state.owned_shares.pending_cohorts.push(c);
        }
    }
    if !state.issuer_defaulted {
        for e in contract.events_on(date) {
            if matches!(e.kind, EventKind::Coupon) {
                let coupon =
                    crate::state::cash_proceeds_fen(state.active_bonds, e.cash_amount, 0.0)
                        .ok_or_else(|| invalid("coupon overflow"))?;
                lending_issuer_pay(&mut state, coupon)?;
                let external_coupon =
                    crate::state::cash_proceeds_fen(state.external_bonds, e.cash_amount, 0.0)
                        .ok_or_else(|| invalid("outside coupon overflow"))?;
                lending_issuer_debit(&mut state, external_coupon)?;
                paid = lending_add(paid, external_coupon)?;
            }
        }
    }
    let actual_dividend = lending_cash(
        lending_shares(
            state.owned_shares.sellable_shares,
            state.owned_shares.locked_today_shares,
        )?,
        node.dividend_fen_per_share,
    )?;
    state.cash.free_cash_fen = lending_add(state.cash.free_cash_fen, actual_dividend)?;
    received = lending_add(received, actual_dividend)?;
    let manufactured = lending_cash(before_position.1, node.dividend_fen_per_share)?;
    lending_spend(&mut state, manufactured, true)?;
    paid = lending_add(paid, manufactured)?;
    for (id, deadline) in &node.recalls {
        let l = state
            .borrow_lots
            .iter_mut()
            .find(|l| l.lot_id == *id)
            .ok_or_else(|| invalid("recall names unknown loan"))?;
        if *deadline < date || *deadline < l.earliest_return_date {
            return Err(invalid("invalid recall clock"));
        }
        l.recall_deadline = Some(l.recall_deadline.map_or(*deadline, |d| d.min(*deadline)));
    }
    if node.dividend_fen_per_share > 0 && terms.dividend_triggers_lender_recall {
        lending_recall_all(
            &mut state,
            contract
                .calendar
                .advance_business_days(date, terms.recall_notice_sessions)?,
        );
    }
    state.borrow_lots.sort_by(|a, b| {
        (lending_due(a), a.open_date, &a.lot_id).cmp(&(lending_due(b), b.open_date, &b.lot_id))
    });
    let buy_depth = if node.stock_trading_halted || node.limit_up {
        0
    } else {
        node.session_ask_depth_shares
    };
    let sell_depth = if node.stock_trading_halted || node.limit_down {
        0
    } else {
        node.session_bid_depth_shares
    };
    let voluntary_buy = lending_shares(action.buy_stock_shares, action.return_shares_by_buy)?;
    let voluntary_sell = lending_shares(action.sell_owned_shares, action.short_sell_new_shares)?;
    if voluntary_buy > buy_depth
        || voluntary_sell > sell_depth
        || [
            action.buy_stock_shares,
            action.sell_owned_shares,
            action.short_sell_new_shares,
        ]
        .iter()
        .any(|q| q % terms.lot_size_shares != 0)
        || action.sell_owned_shares > state.owned_shares.sellable_shares
        || lending_shares(action.buy_cb_bonds, action.sell_cb_bonds)? > node.cb_depth_bonds
        || ((node.cb_trading_halted || spec.transfer_restrictions.restricted)
            && (action.buy_cb_bonds != 0 || action.sell_cb_bonds != 0))
    {
        return Err(invalid(
            "lending action exceeds executable depth, lot or T+1 inventory",
        ));
    }
    if action.buy_cb_bonds > state.external_bonds {
        return Err(invalid("CB purchase exceeds outstanding outside inventory"));
    }
    state.external_bonds -= action.buy_cb_bonds;
    let cb_purchase = lending_cash(action.buy_cb_bonds, node.cb_ask_fen)?;
    lending_spend(&mut state, cb_purchase, false)?;
    paid = lending_add(paid, cb_purchase)?;
    state.active_bonds = lending_shares(state.active_bonds, action.buy_cb_bonds)?;
    if action.sell_cb_bonds > state.active_bonds {
        return Err(invalid("CB sale exceeds inventory"));
    }
    state.active_bonds -= action.sell_cb_bonds;
    state.external_bonds = lending_shares(state.external_bonds, action.sell_cb_bonds)?;
    let cb_sale = lending_cash(action.sell_cb_bonds, node.cb_bid_fen)?;
    state.cash.free_cash_fen = lending_add(state.cash.free_cash_fen, cb_sale)?;
    received = lending_add(received, cb_sale)?;
    let stock_purchase = lending_cash(action.buy_stock_shares, node.stock_ask_fen)?;
    lending_spend(&mut state, stock_purchase, false)?;
    paid = lending_add(paid, stock_purchase)?;
    state.owned_shares.locked_today_shares = lending_shares(
        state.owned_shares.locked_today_shares,
        action.buy_stock_shares,
    )?;
    bought = lending_shares(bought, action.buy_stock_shares)?;
    state.owned_shares.sellable_shares -= action.sell_owned_shares;
    sold = lending_shares(sold, action.sell_owned_shares)?;
    let stock_sale = lending_cash(action.sell_owned_shares, node.stock_bid_fen)?;
    state.cash.free_cash_fen = lending_add(state.cash.free_cash_fen, stock_sale)?;
    received = lending_add(received, stock_sale)?;
    let short = action.short_sell_new_shares;
    if short > 0 {
        let offer = node
            .borrow_offers
            .iter()
            .find(|o| Some(&o.offer_id) == action.borrow_offer_id.as_ref())
            .ok_or_else(|| invalid("short sale requires an identified borrow offer"))?;
        if short > offer.available_shares
            || short > node.session_locate_supply_shares
            || (terms.csf_paused && offer.lender_source == CbLenderSource::CsfTransfer)
        {
            return Err(invalid("borrow source paused or exhausted"));
        }
        let earliest = contract.calendar.advance_business_days(date, 1)?;
        if offer.maturity_date < earliest {
            return Err(invalid("borrow matures before lawful return"));
        }
        let proceeds = lending_cash(short, node.stock_bid_fen)?;
        let margin = lending_ratio(
            lending_cash(short, node.stock_ask_fen)?,
            terms.initial_short_margin_ratio,
        )?;
        lending_spend(&mut state, margin, false)?;
        state.cash.margin_collateral_fen = lending_add(state.cash.margin_collateral_fen, margin)?;
        state.cash.restricted_short_proceeds_fen =
            lending_add(state.cash.restricted_short_proceeds_fen, proceeds)?;
        received = lending_add(received, proceeds)?;
        state.borrow_lots.push(CbBorrowLot {
            lot_id: format!("{}:{}", offer.offer_id, date.days()),
            lender_source: offer.lender_source,
            shares: short,
            open_date: date,
            earliest_return_date: earliest,
            maturity_date: offer.maturity_date,
            recall_deadline: None,
            annual_fee_bps: offer.annual_fee_bps,
            restricted_proceeds_fen: proceeds,
            margin_collateral_fen: margin,
        });
    }
    let eligible = state
        .borrow_lots
        .iter()
        .filter(|l| date >= l.earliest_return_date)
        .try_fold(0, |a, l| lending_shares(a, l.shares))?;
    let requested_return = lending_shares(
        action.return_shares_by_buy,
        action.return_shares_from_inventory,
    )?;
    if requested_return > eligible
        || action.return_shares_from_inventory > state.owned_shares.sellable_shares
    {
        return Err(invalid(
            "same-session loan return or unavailable registered inventory",
        ));
    }
    let cost = lending_cash(action.return_shares_by_buy, node.stock_ask_fen)?;
    lending_spend(&mut state, cost, true)?;
    paid = lending_add(paid, cost)?;
    bought = lending_shares(bought, action.return_shares_by_buy)?;
    state.owned_shares.sellable_shares -= action.return_shares_from_inventory;
    lending_return(&mut state, requested_return, date, false)?;
    returned = lending_shares(returned, requested_return)?;
    let convert = action.holder_convert_bonds;
    if convert > state.active_bonds
        || (convert > 0
            && (node.conversion_suspended
                || !contract.conversion_is_available(date)
                || (convert as f64)
                    < spec
                        .conversion
                        .minimum_units
                        .max(spec.conversion_settlement.minimum_units)))
    {
        return Err(invalid("conversion unavailable or exceeds live bonds"));
    }
    if convert > 0 {
        let principal = lending_cash(convert, principal)?;
        let q = u64::try_from(principal / state.conversion_price_fen)
            .map_err(|_| invalid("conversion shares overflow"))?;
        let r = if contract.spec.spec.conversion.fractional_cash_in_lieu {
            principal % state.conversion_price_fen
        } else {
            0
        };
        state.active_bonds -= convert;
        retired_bonds = lending_shares(retired_bonds, convert)?;
        converted_shares = q;
        let available = contract.calendar.advance_business_days(
            date,
            terms
                .conversion_settlement_lag_days
                .max(contract.effective_conversion_settlement_lag()?),
        )?;
        if available == date {
            // Same-close registration is not permission to sell at the elapsed quote.
            state.owned_shares.locked_today_shares =
                lending_shares(state.owned_shares.locked_today_shares, q)?;
            state.issued_conversion_shares = lending_shares(state.issued_conversion_shares, q)?;
            lending_issuer_pay(&mut state, r)?;
        } else {
            state
                .owned_shares
                .pending_cohorts
                .push(CbPendingConversionCohort {
                    cohort_id: format!("conversion:{}", date.days()),
                    bonds_converted: convert,
                    shares_deliverable: q,
                    cash_in_lieu_fen: r,
                    election_date: date,
                    available_date: available,
                });
        }
    }
    if action.holder_put_bonds > 0 {
        let put = contract
            .spec
            .spec
            .holder_puts
            .iter()
            .find(|p| date >= p.start_date && date <= p.end_date)
            .ok_or_else(|| invalid("no live put clause"))?;
        if !node.put_eligible
            || action.holder_put_bonds > state.active_bonds
            || put.notice_days != 0
            || (state.call_notice_deadline.is_some() && !put_precedes_call(contract))
        {
            return Err(invalid(
                "put unavailable; delayed cash puts require a separate pending cash claim",
            ));
        }
        let amount = crate::state::cash_proceeds_fen(action.holder_put_bonds, put.price, 0.0)
            .ok_or_else(|| invalid("put cash overflow"))?;
        lending_issuer_pay(&mut state, amount)?;
        state.active_bonds -= action.holder_put_bonds;
        retired_bonds = lending_shares(retired_bonds, action.holder_put_bonds)?;
    }
    let mut forced = 0;
    let mut missed = 0;
    let overdue = state
        .borrow_lots
        .iter()
        .filter(|l| date >= l.maturity_date || l.recall_deadline.is_some_and(|d| date >= d))
        .try_fold(0, |a, l| lending_shares(a, l.shares))?;
    if overdue > 0 {
        let total_cost = |q| -> Result<u128, CbPricingError> {
            let base = lending_cash(q, node.stock_ask_fen)?;
            let penalty = crate::state::rational_product_floor(
                &[base, u128::from(terms.forced_buyin_penalty_bps)],
                &[10_000],
            )
            .ok_or_else(|| invalid("buy-in penalty overflow"))?;
            lending_add(base, penalty)
        };
        let mut spent = 0;
        let mut work = 0;
        while forced < overdue.min(buy_depth - voluntary_buy) {
            work += 1;
            if work > terms.max_explored_states {
                return Err(CbPricingError::ResourceLimit(
                    "funded buy-in fill budget".into(),
                ));
            }
            let available = lending_add(
                lending_add(
                    state.cash.free_cash_fen,
                    state.cash.restricted_short_proceeds_fen,
                )?,
                state.cash.credit_facility_limit_fen - state.cash.credit_facility_drawn_fen,
            )?;
            let mut low = 0;
            let mut high = overdue.min(buy_depth - voluntary_buy) - forced;
            while low < high {
                let mid = low + (high - low).div_ceil(2);
                if total_cost(forced + mid).is_ok_and(|c| c - spent <= available) {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            if low == 0 {
                break;
            }
            let cost = total_cost(forced + low)? - spent;
            lending_spend(&mut state, cost, true)?;
            lending_return(&mut state, low, date, true)?;
            paid = lending_add(paid, cost)?;
            spent = lending_add(spent, cost)?;
            forced += low;
            returned = lending_shares(returned, low)?;
            bought = lending_shares(bought, low)?;
        }
        missed = state
            .borrow_lots
            .iter()
            .filter(|l| lending_due(l) <= date)
            .try_fold(0, |a, l| lending_shares(a, l.shares))?;
    }
    state.halted_reason =
        (missed > 0).then(|| "recall/maturity buy-in blocked by depth or funding".into());
    let margin_required = lending_ratio(
        lending_cash(lending_position(&state)?.1, node.stock_ask_fen)?,
        terms.maintenance_margin_ratio,
    )?;
    let extra = margin_required.saturating_sub(state.cash.margin_collateral_fen);
    if extra > 0 {
        let mut funded = state.clone();
        if lending_spend(&mut funded, extra, false).is_ok() {
            funded.cash.margin_collateral_fen =
                lending_add(funded.cash.margin_collateral_fen, extra)?;
            funded.borrow_lots[0].margin_collateral_fen =
                lending_add(funded.borrow_lots[0].margin_collateral_fen, extra)?;
            state = funded;
        } else {
            state.halted_reason = Some("unfunded maintenance margin".into());
        }
    }
    // Close rights cannot authorize a fill in the preceding trading phase.
    let reset = match action.board {
        CbLendingBoardAction::Hold => None,
        CbLendingBoardAction::Call { deadline } => {
            let call = contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .find(|c| date >= c.start_date && date <= c.end_date)
                .ok_or_else(|| invalid("no live call clause"))?;
            if !node.call_eligible
                || state.call_notice_deadline.is_some()
                || deadline <= date
                || deadline > maturity_date
                || deadline
                    < contract
                        .calendar
                        .advance_business_days(date, call.notice_days)?
                || call.hard_protection_until.is_some_and(|d| date < d)
                || call
                    .call_waivers
                    .iter()
                    .any(|w| date >= w.start_date && date <= w.end_date)
                || !contract.calendar.is_business_day(deadline)?
            {
                return Err(invalid("call needs a resolved future session deadline"));
            }
            state.call_notice_deadline = Some(deadline);
            state.call_cash_per_bond_fen = crate::state::cash_proceeds_fen(1, call.price, 0.0)
                .ok_or_else(|| invalid("call cash overflow"))?;
            if terms.call_triggers_lender_recall {
                lending_recall_all(
                    &mut state,
                    contract
                        .calendar
                        .advance_business_days(date, terms.recall_notice_sessions)?,
                );
            }
            None
        }
        CbLendingBoardAction::Reset {
            conversion_price_fen,
        } => {
            if !node.reset_eligible {
                return Err(invalid("reset right unavailable"));
            }
            Some(conversion_price_fen)
        }
        CbLendingBoardAction::ProposeResetToShareholders {
            conversion_price_fen,
            meeting_date,
        } => {
            if !node.reset_eligible
                || meeting_date <= date
                || state.pending_reset.is_some()
                || !contract.calendar.is_business_day(meeting_date)?
            {
                return Err(invalid("invalid reset proposal clock"));
            }
            state.pending_reset = Some(CbLendingResetProposal {
                conversion_price_fen,
                meeting_date,
            });
            None
        }
    };
    let reset = reset.or_else(|| {
        state
            .pending_reset
            .as_ref()
            .filter(|p| p.meeting_date == date)
            .map(|p| p.conversion_price_fen)
    });
    if let Some(price) = reset {
        if price < terms.reset_floor_fen || price >= state.conversion_price_fen {
            return Err(invalid("reset violates supplied legal floor/downward cap"));
        }
        let own_votes = if terms.recuse_bondholders && state.active_bonds > 0 {
            0
        } else {
            lending_shares(
                state.owned_shares.sellable_shares,
                state.owned_shares.locked_today_shares,
            )?
        };
        let attending = lending_shares(node.other_attending_shares, own_votes)?;
        let yes = lending_shares(
            node.other_yes_shares,
            if action.vote_for_reset { own_votes } else { 0 },
        )?;
        if attending > 0
            && attending >= terms.quorum_shares
            && 3 * u128::from(yes) >= 2 * u128::from(attending)
        {
            state.conversion_price_fen = price;
        }
        state.pending_reset = None;
    }
    if !state.issuer_defaulted
        && (state.call_notice_deadline == Some(date) || date == maturity_date)
    {
        let amount_for = |quantity| {
            if state.call_notice_deadline == Some(date) {
                lending_cash(quantity, state.call_cash_per_bond_fen)
            } else {
                crate::state::cash_proceeds_fen(quantity, maturity_cash, 0.0)
                    .ok_or_else(|| invalid("resolved redemption overflow"))
            }
        };
        let amount = amount_for(state.active_bonds)?;
        let external = amount_for(state.external_bonds)?;
        lending_issuer_pay(&mut state, amount)?;
        lending_issuer_debit(&mut state, external)?;
        paid = lending_add(paid, external)?;
        retired_bonds = lending_shares(
            retired_bonds,
            lending_shares(state.active_bonds, state.external_bonds)?,
        )?;
        state.active_bonds = 0;
        state.external_bonds = 0;
    }
    state.legal_history_mask = node.legal_history_mask;
    state.last_session = Some(date);
    state.last_stock_price_fen = node.stock_ask_fen;
    lending_validate(&state)?;
    let after_position = lending_position(&state)?;
    let after_cash = lending_add(state.cash.total()?, state.issuer_cash_fen)?;
    let cash_residual = crate::state::exact_balance_residual(
        &[after_cash, paid],
        &[
            before_cash,
            received,
            state.cash.credit_facility_drawn_fen - before_credit,
        ],
    )
    .ok_or_else(|| invalid("lending balance overflow"))?;
    let share_residual = i128::from(after_position.0) + i128::from(sold) + i128::from(returned)
        - i128::from(before_position.0)
        - i128::from(bought)
        - i128::from(converted_shares);
    let loan_residual = i128::from(after_position.1) + i128::from(returned)
        - i128::from(before_position.1)
        - i128::from(short);
    let bond_residual = i128::from(state.active_bonds)
        + i128::from(state.external_bonds)
        + i128::from(retired_bonds)
        - i128::from(before_bonds);
    if cash_residual != 0 || share_residual != 0 || loan_residual != 0 || bond_residual != 0 {
        return Err(invalid("lending cash/title/loan/bond conservation failure"));
    }
    Ok(CbInstitutionalLendingTransition {
        state,
        external_cash_received_fen: received,
        external_cash_paid_fen: paid,
        borrow_fees_fen: fees,
        manufactured_dividends_fen: manufactured,
        newly_borrowed_shares: short,
        returned_shares: returned,
        forced_buyin_shares: forced,
        missed_return_shares: missed,
        cash_conservation_residual_fen: cash_residual,
        share_conservation_residual: share_residual,
        loan_conservation_residual: loan_residual,
        cb_bond_conservation_residual: bond_residual,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbSegregatedHedgeConfig {
    pub execution: CbHedgeExecutionConfig,
    pub initial_short_margin_ratio: f64,
    pub maintenance_margin_ratio: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbSegregatedHedgeState {
    /// cash mirrors free_cash_fen only; restricted assets are held below.
    pub inventory: CbHedgeInventoryState,
    pub cash: CbLendingCashAccounts,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbSegregatedHedgeReport {
    pub final_state: CbSegregatedHedgeState,
    pub final_total_wealth: f64,
    pub blocked_trade_count: usize,
}
fn segregated_amount(amount: f64) -> Result<u128, CbPricingError> {
    crate::state::tick_quotient(amount, 2)
        .map(|x| x.0)
        .ok_or_else(|| invalid("segregated cash overflow"))
}
fn segregated_execute(
    state: &mut CbSegregatedHedgeState,
    order: CbHedgeOrder,
    bar: &CbMarketSessionBar,
    config: &CbSegregatedHedgeConfig,
) -> Result<bool, CbPricingError> {
    let mut next = state.clone();
    let before = next.inventory;
    let filled;
    match order {
        CbHedgeOrder::TradeStock { shares } => {
            let fill = stock_trade(
                &mut next.inventory,
                shares,
                bar.stock_close,
                (bar.limit_up_locked, bar.limit_down_locked),
                &config.execution,
                false,
            );
            filled = !fill.blocked;
            let new_short =
                (next.inventory.short_borrowed_shares - before.short_borrowed_shares).max(0.0);
            let covered =
                (before.short_borrowed_shares - next.inventory.short_borrowed_shares).max(0.0);
            if fill.filled < 0.0 {
                let total = segregated_amount(next.inventory.cash - before.cash)?;
                let restricted = segregated_amount(
                    new_short
                        * bar.stock_close
                        * (1.0
                            - (config.execution.stock_commission_bps
                                + config.execution.stock_stamp_duty_sell_bps)
                                / 10_000.0),
                )?;
                let margin = lending_ratio(
                    segregated_amount(new_short * bar.stock_close)?,
                    config.initial_short_margin_ratio,
                )?;
                next.cash.spend(margin, false)?;
                next.cash.margin_collateral_fen =
                    lending_add(next.cash.margin_collateral_fen, margin)?;
                next.cash.restricted_short_proceeds_fen =
                    lending_add(next.cash.restricted_short_proceeds_fen, restricted)?;
                next.cash.free_cash_fen = lending_add(next.cash.free_cash_fen, total - restricted)?;
            } else {
                let total = segregated_amount(before.cash - next.inventory.cash)?;
                let eligible = segregated_amount(
                    covered
                        * bar.stock_close
                        * (1.0 + config.execution.stock_commission_bps / 10_000.0),
                )?;
                next.cash.spend(eligible.min(total), true)?;
                next.cash.spend(total - eligible.min(total), false)?;
                if covered > 0.0 {
                    let fraction = covered / before.short_borrowed_shares;
                    let released =
                        lending_ratio(next.cash.restricted_short_proceeds_fen, fraction)?;
                    let margin = lending_ratio(next.cash.margin_collateral_fen, fraction)?;
                    next.cash.restricted_short_proceeds_fen -= released;
                    next.cash.margin_collateral_fen -= margin;
                    next.cash.free_cash_fen =
                        lending_add(next.cash.free_cash_fen, lending_add(released, margin)?)?;
                }
            }
        }
        CbHedgeOrder::TradeCb { units } => {
            filled = cb_trade(
                &mut next.inventory,
                units,
                bar.cb_dirty_close,
                &config.execution,
            ) == units;
            let difference = next.inventory.cash - before.cash;
            if difference < 0.0 {
                next.cash.spend(segregated_amount(-difference)?, false)?;
            } else {
                next.cash.free_cash_fen =
                    lending_add(next.cash.free_cash_fen, segregated_amount(difference)?)?;
            }
        }
        CbHedgeOrder::ConvertCb {
            units,
            face_per_unit,
            conversion_price,
        } => {
            if !units.is_finite()
                || units < 0.0
                || !face_per_unit.is_finite()
                || face_per_unit <= 0.0
                || !conversion_price.is_finite()
                || conversion_price <= 0.0
            {
                return Err(invalid("invalid segregated conversion"));
            }
            let quantity = units.min(next.inventory.cb_units);
            filled = units == quantity;
            next.inventory.cb_units -= quantity;
            next.inventory.pending_conversion_shares += quantity * face_per_unit / conversion_price;
        }
    }
    next.inventory.cash = next.cash.free_cash_fen as f64 / 100.0;
    next.inventory.validate()?;
    *state = next;
    Ok(filled)
}
/// Complete-session-tape compatibility replay with an explicit funded ledger.
/// The permitted restricted-use set is deliberately narrower than general law.
pub fn replay_cb_t0_t1_hedge_book_segregated(
    initial: &CbSegregatedHedgeState,
    sessions: &[CbMarketSessionBar],
    orders: &[CbHedgeSessionOrders],
    config: &CbSegregatedHedgeConfig,
) -> Result<CbSegregatedHedgeReport, CbPricingError> {
    // Reuse all legacy tape/instruction validation, without relying on its funding.
    replay_book(
        &initial.inventory,
        sessions,
        Some(orders),
        &config.execution,
    )?;
    if initial.inventory.cash != initial.cash.free_cash_fen as f64 / 100.0
        || initial.cash.credit_facility_drawn_fen > initial.cash.credit_facility_limit_fen
        || !config.initial_short_margin_ratio.is_finite()
        || config.initial_short_margin_ratio < 0.0
        || !config.maintenance_margin_ratio.is_finite()
        || config.maintenance_margin_ratio < 0.0
    {
        return Err(invalid("invalid segregated initial accounts/margin"));
    }
    let mut state = initial.clone();
    let mut blocked = 0;
    let mut recall = 0.0;
    for (i, bar) in sessions.iter().enumerate() {
        if i > 0 {
            let dt = (bar.date - sessions[i - 1].date) as f64 / 365.0;
            let fee = segregated_amount(
                state.inventory.short_borrowed_shares
                    * sessions[i - 1].stock_close
                    * config.execution.annual_borrow_rate
                    * dt,
            )?;
            state.cash.spend(fee, true)?;
            let interest = state.cash.free_cash_fen as f64 / 100.0
                * ((config.execution.annual_cash_rate * dt).exp() - 1.0);
            if interest >= 0.0 {
                state.cash.free_cash_fen =
                    lending_add(state.cash.free_cash_fen, segregated_amount(interest)?)?;
            } else {
                state.cash.spend(segregated_amount(-interest)?, false)?;
            }
            state.inventory.next_session();
        }
        let dividend = segregated_amount(
            (state.inventory.sellable_shares + state.inventory.locked_today_shares)
                * bar.stock_dividend_per_share
                + state.inventory.cb_units * bar.cb_coupon_per_unit,
        )?;
        state.cash.free_cash_fen = lending_add(state.cash.free_cash_fen, dividend)?;
        state.cash.spend(
            segregated_amount(
                state.inventory.short_borrowed_shares * bar.stock_dividend_per_share,
            )?,
            true,
        )?;
        state.inventory.locate_capacity_shares =
            (state.inventory.locate_capacity_shares - bar.borrow_recall_shares).max(0.0);
        recall = (recall + bar.borrow_recall_shares)
            .min(state.inventory.short_borrowed_shares)
            .max(
                (state.inventory.short_borrowed_shares - state.inventory.locate_capacity_shares)
                    .max(0.0),
            );
        state.inventory.cash = state.cash.free_cash_fen as f64 / 100.0;
        let eligible =
            state.inventory.short_borrowed_shares - state.inventory.same_day_borrowed_shares;
        let cover = recall.min(eligible);
        if cover > 0.0 {
            let before = state.inventory.short_borrowed_shares;
            if segregated_execute(
                &mut state,
                CbHedgeOrder::TradeStock { shares: cover },
                bar,
                config,
            )
            .is_err()
            {
                blocked += 1;
            }
            recall -= before - state.inventory.short_borrowed_shares;
        }
        blocked += usize::from(recall > 0.0);
        if let Some(tape) = orders.iter().find(|o| o.date == bar.date) {
            for order in &tape.close_orders {
                match segregated_execute(&mut state, *order, bar, config) {
                    Ok(true) => {}
                    Ok(false)
                    | Err(CbPricingError::InvalidInput(_) | CbPricingError::InvalidRequest(_)) => {
                        blocked += 1
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let margin = lending_ratio(
            segregated_amount(state.inventory.short_borrowed_shares * bar.stock_close)?,
            config.maintenance_margin_ratio,
        )?;
        let transfer = margin.saturating_sub(state.cash.margin_collateral_fen);
        state.cash.spend(transfer, false)?;
        state.cash.margin_collateral_fen = lending_add(state.cash.margin_collateral_fen, transfer)?;
        state.inventory.cash = state.cash.free_cash_fen as f64 / 100.0;
    }
    let bar = sessions
        .last()
        .ok_or_else(|| invalid("empty segregated tape"))?;
    let wealth = state.inventory.wealth(bar.stock_close, bar.cb_dirty_close)
        + (state.cash.restricted_short_proceeds_fen as f64
            + state.cash.margin_collateral_fen as f64
            - state.cash.credit_facility_drawn_fen as f64)
            / 100.0;
    finite(&[wealth])?;
    Ok(CbSegregatedHedgeReport {
        final_state: state,
        final_total_wealth: wealth,
        blocked_trade_count: blocked,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingGameConfig {
    pub terms: CbInstitutionalLendingTerms,
    pub initial: CbInstitutionalLendingState,
    /// One finite holder menu and after-close board menu per scenario node.
    pub holder_actions: Vec<Vec<CbInstitutionalLendingAction>>,
    pub board_actions: Vec<Vec<CbLendingBoardAction>>,
    pub max_actions_per_state: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CbLendingDecisionStage {
    Holder,
    Board { holder_action_id: String },
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingPolicyEntry {
    pub node: usize,
    pub stage: CbLendingDecisionStage,
    pub state: CbInstitutionalLendingState,
    pub action: CbInstitutionalLendingAction,
    pub holder_wealth: f64,
    pub issuer_wealth: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CbInstitutionalLendingGameReport {
    pub holder_wealth: f64,
    pub issuer_wealth: f64,
    pub initial_action: CbInstitutionalLendingAction,
    /// Includes off-path states reached while evaluating the finite menus.
    pub policy: Vec<CbInstitutionalLendingPolicyEntry>,
    pub explored_states: usize,
    /// No independent best-response certificate is asserted by this solver.
    pub independent_deviation_residual: Option<f64>,
}
/// Finite, perfect-information holder-then-board game, conditional on the supplied
/// joint quote law and resolved rights. No terminal loan or pending tail is erased.
pub fn solve_cb_institutional_game_with_securities_lending_and_t1_hedge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbInstitutionalLendingGameConfig,
    nodes: &[CbInstitutionalLendingNode],
) -> Result<CbInstitutionalLendingGameReport, CbPricingError> {
    market.validate_for_pricing()?;
    lending_nominal_ratio(contract)?;
    if nodes.is_empty()
        || nodes[0].date != market.valuation_date
        || market.valuation_date != contract.valuation_date
        || market.currency != contract.spec.spec.currency
        || market.venue != contract.spec.spec.venue
        || config.holder_actions.len() != nodes.len()
        || config.board_actions.len() != nodes.len()
        || config.max_depth == 0
        || config.max_depth > 128
        || config.terms.max_explored_states == 0
    {
        return Err(invalid("invalid lending game geometry/market identity"));
    }
    for (i, n) in nodes.iter().enumerate() {
        if config.holder_actions[i].is_empty()
            || config.board_actions[i].is_empty()
            || config.holder_actions[i]
                .len()
                .checked_mul(config.board_actions[i].len())
                .is_none_or(|q| q > config.max_actions_per_state)
            || config.holder_actions[i]
                .iter()
                .any(|a| a.board != CbLendingBoardAction::Hold)
            || (!n.successors.is_empty()
                && (n.successors.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() > 1e-12)
            || n.successors.iter().any(|(j, p)| {
                !p.is_finite() || *p < 0.0 || nodes.get(*j).is_none_or(|m| m.date <= n.date)
            })
        {
            return Err(invalid(
                "invalid finite lending menus or joint scenario probabilities",
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        if config.holder_actions[i]
            .iter()
            .any(|a| a.action_id.is_empty() || !ids.insert(&a.action_id))
        {
            return Err(invalid("holder action IDs must be unique"));
        }
    }
    struct Game<'a> {
        c: &'a ResolvedConvertibleBond,
        m: &'a ConvertibleMarketSnapshot,
        cfg: &'a CbInstitutionalLendingGameConfig,
        nodes: &'a [CbInstitutionalLendingNode],
        count: usize,
        policy: Vec<CbInstitutionalLendingPolicyEntry>,
    }
    impl Game<'_> {
        fn value(
            &mut self,
            i: usize,
            s: &CbInstitutionalLendingState,
            depth: usize,
        ) -> Result<(f64, f64, CbInstitutionalLendingAction), CbPricingError> {
            self.count += 1;
            if self.count > self.cfg.terms.max_explored_states || depth > self.cfg.max_depth {
                return Err(CbPricingError::ResourceLimit(
                    "lending extensive-form state/depth budget".into(),
                ));
            }
            let node = &self.nodes[i];
            let mut holder_best: Option<(f64, f64, CbInstitutionalLendingAction)> = None;
            let mut menu = self.cfg.holder_actions[i].clone();
            menu.sort_by(|a, b| a.action_id.cmp(&b.action_id));
            for holder in menu {
                let mut board_best: Option<(f64, f64, CbInstitutionalLendingAction)> = None;
                for board in &self.cfg.board_actions[i] {
                    self.count += 1;
                    if self.count > self.cfg.terms.max_explored_states {
                        return Err(CbPricingError::ResourceLimit(
                            "lending action exploration budget".into(),
                        ));
                    }
                    let mut action = holder.clone();
                    action.board = board.clone();
                    let next = match advance_cb_institutional_lending_state(
                        self.c,
                        &self.cfg.terms,
                        s,
                        node,
                        &action,
                    ) {
                        Ok(t) => t.state,
                        Err(
                            CbPricingError::InvalidInput(_) | CbPricingError::InvalidRequest(_),
                        ) => continue,
                        Err(e) => return Err(e),
                    };
                    let (h, b) = if node.successors.is_empty() {
                        if !next.borrow_lots.is_empty()
                            || !next.owned_shares.pending_cohorts.is_empty()
                            || next.active_bonds > 0
                            || next.external_bonds > 0
                            || next.pending_reset.is_some()
                            || next.halted_reason.is_some()
                        {
                            return Err(CbPricingError::UnsupportedClause("lending terminal has live debt/delivery/recall; extend the valued tail".into()));
                        }
                        let stock = lending_position(&next)?.0 as f64 * node.stock_bid_fen as f64;
                        let holder = (next.cash.total()? as f64
                            - next.cash.credit_facility_drawn_fen as f64
                            + stock)
                            / 100.0;
                        let issuer = if next.issuer_defaulted {
                            0.0
                        } else {
                            next.issuer_assets_fen as f64 / 100.0 * next.original_shares as f64
                                / lending_shares(
                                    next.original_shares,
                                    next.issued_conversion_shares,
                                )? as f64
                        };
                        (holder, issuer)
                    } else {
                        let mut values = (0.0, 0.0);
                        for &(j, p) in &node.successors {
                            if p == 0.0 {
                                continue;
                            }
                            let (h, b, _) = self.value(j, &next, depth + 1)?;
                            let df = self.m.discount_factor(
                                (self.nodes[j].date - self.m.valuation_date) as f64 / 365.0,
                            ) / self.m.discount_factor(
                                (node.date - self.m.valuation_date) as f64 / 365.0,
                            );
                            values.0 += p * df * h;
                            values.1 += p * df * b;
                        }
                        values
                    };
                    finite(&[h, b])?;
                    if board_best.as_ref().is_none_or(|v| b > v.1) {
                        board_best = Some((h, b, action));
                    }
                }
                if let Some(value) = board_best {
                    self.policy.push(CbInstitutionalLendingPolicyEntry {
                        node: i,
                        stage: CbLendingDecisionStage::Board {
                            holder_action_id: holder.action_id.clone(),
                        },
                        state: s.clone(),
                        action: value.2.clone(),
                        holder_wealth: value.0,
                        issuer_wealth: value.1,
                    });
                    if holder_best.as_ref().is_none_or(|v| value.0 > v.0) {
                        holder_best = Some(value);
                    }
                }
            }
            let best = holder_best.ok_or_else(|| invalid("no funded lawful lending action"))?;
            self.policy.push(CbInstitutionalLendingPolicyEntry {
                node: i,
                stage: CbLendingDecisionStage::Holder,
                state: s.clone(),
                action: best.2.clone(),
                holder_wealth: best.0,
                issuer_wealth: best.1,
            });
            Ok(best)
        }
    }
    let mut game = Game {
        c: contract,
        m: market,
        cfg: config,
        nodes,
        count: 0,
        policy: Vec::new(),
    };
    let (holder, issuer, initial_action) = game.value(0, &config.initial, 0)?;
    Ok(CbInstitutionalLendingGameReport {
        holder_wealth: holder,
        issuer_wealth: issuer,
        initial_action,
        policy: game.policy,
        explored_states: game.count,
        independent_deviation_residual: None,
    })
}

// Exact institutional ledgers and history-complete finite games.
pub type Fen = u128;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactRatio {
    pub numerator: u128,
    pub denominator: u128,
}
#[derive(Clone, Debug)]
pub struct SignedExactRatio {
    pub numerator: i128,
    pub denominator: u128,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct InstitutionalInstant {
    pub date: Date,
    pub phase: u16,
    pub sequence: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstitutionalActor {
    CbHolder(String),
    CbIssuer,
    EbHolder(usize),
    EbSponsor,
    EbLender(String),
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstitutionalHistoryStep {
    Arrive {
        node: usize,
    },
    Choose {
        node: usize,
        stage: usize,
        actor: InstitutionalActor,
        action_id: String,
    },
}
pub type InstitutionalHistory = Vec<InstitutionalHistoryStep>;
#[derive(Clone, Debug)]
pub struct FrozenInstitutionalDecision {
    pub history: InstitutionalHistory,
    pub node: usize,
    pub stage: usize,
    pub actor: InstitutionalActor,
    pub action_id: String,
}
#[derive(Clone, Debug)]
pub struct FrozenInstitutionalPolicy {
    pub decisions: Vec<FrozenInstitutionalDecision>,
}
#[derive(Clone, Copy, Debug)]
pub enum DeviationScope {
    RootOnly,
    RootAndAllFeasibleSubgames,
}
#[derive(Clone, Debug)]
pub struct InstitutionalDeviationConfig {
    pub scope: DeviationScope,
    pub epsilon_cny: f64,
    pub max_histories: usize,
    pub max_action_evaluations: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct ValueInterval {
    pub lower_cny: f64,
    pub upper_cny: f64,
}
#[derive(Clone, Debug)]
pub enum DeviationCoverage {
    Complete,
    Incomplete {
        reason: String,
        first_uncovered: InstitutionalHistory,
    },
}
#[derive(Clone, Debug)]
pub struct InstitutionalDeviationWitness {
    pub start: InstitutionalHistory,
    pub changed_decisions: Vec<FrozenInstitutionalDecision>,
    pub gain: ValueInterval,
}
#[derive(Clone, Debug)]
pub struct ActorDeviationResult {
    pub actor: InstitutionalActor,
    pub incumbent_root_value: Option<ValueInterval>,
    pub best_response_root_value: Option<ValueInterval>,
    pub root_gain: Option<ValueInterval>,
    pub maximum_subgame_gain: Option<ValueInterval>,
    pub witnessed_gain_lower_bound_cny: f64,
    pub witness: Option<InstitutionalDeviationWitness>,
}
#[derive(Clone, Debug)]
pub struct InstitutionalDeviationReport {
    pub scope: DeviationScope,
    pub coverage: DeviationCoverage,
    pub actors: Vec<ActorDeviationResult>,
    pub maximum_root_gain: Option<ValueInterval>,
    pub maximum_subgame_gain: Option<ValueInterval>,
    pub epsilon_equilibrium: Option<bool>,
    pub histories_checked: usize,
    pub actions_checked: usize,
}
#[derive(Clone, Debug)]
pub enum InstitutionalCashParty {
    Actor(InstitutionalActor),
    External(String),
}
#[derive(Clone, Debug)]
pub struct InstitutionalCashTransfer {
    pub source_id: String,
    pub at: InstitutionalInstant,
    pub payer: InstitutionalCashParty,
    pub payee: InstitutionalCashParty,
    pub amount_fen: Fen,
}

// Single issuer ledger with separate registered owners (never cloned per holder).
#[derive(Clone, Debug)]
pub struct CbIssuerLedgerV10 {
    pub cash_fen: Fen,
    pub assets_including_cash_fen: Fen,
    pub original_equity_shares: u64,
    pub issued_conversion_shares: u64,
    pub external_registered_shares: u64,
    pub external_bonds: u64,
    pub issued_bonds: u64,
    pub retired_bonds: u64,
    pub principal_per_live_bond_fen: Fen,
    pub conversion_price_fen: Fen,
    pub defaulted: bool,
}
#[derive(Clone, Debug)]
pub struct CbRegisteredShareLotV10 {
    pub lot_id: String,
    pub shares: u64,
    pub registered_at: InstitutionalInstant,
    pub sale_eligible_date: Date,
    pub return_eligible_date: Date,
}
#[derive(Clone, Debug)]
pub struct CbStockLoanV10 {
    pub lot_id: String,
    pub lender_source: CbLenderSource,
    pub shares_due: ExactRatio,
    pub open_date: Date,
    pub earliest_return_date: Date,
    pub maturity_date: Date,
    pub recall_deadline: Option<Date>,
    pub annual_fee_bps: u32,
    pub restricted_proceeds_fen: Fen,
    pub margin_collateral_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct CbLendingHolderBlockV10 {
    pub block_id: String,
    pub registry_account_id: String,
    pub beneficial_owner_id: String,
    pub active_bonds: u64,
    pub cash: CbLendingCashAccounts,
    pub registered_lots: Vec<CbRegisteredShareLotV10>,
    pub loans: Vec<CbStockLoanV10>,
    pub annual_put: AnnualPutState,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CbClaimOwnerV10 {
    Holder(String),
    PassiveOutside,
}
#[derive(Clone, Debug)]
pub enum CbCashClaimKindV10 {
    Coupon { coupon_index: usize },
    ConversionRemainder,
    ConversionAccrued,
    Put,
    Call,
    Maturity,
    Dividend,
    FractionalShare,
    CapitalRepayment,
}
#[derive(Clone, Debug)]
pub struct CbDatedCashClaimV10 {
    pub claim_id: String,
    pub owner: CbClaimOwnerV10,
    pub payer: InstitutionalCashParty,
    pub kind: CbCashClaimKindV10,
    pub earned_at: InstitutionalInstant,
    pub payment_at: InstitutionalInstant,
    pub amount_fen: Fen,
    pub default_recovery_applies: bool,
}
#[derive(Clone, Debug)]
pub struct CbConversionCohortV10 {
    pub cohort_id: String,
    pub owner: String,
    pub elected_at: InstitutionalInstant,
    pub retired_bonds: u64,
    pub election_principal_fen: Fen,
    pub election_strike_fen: Fen,
    pub shares_entitled: ExactRatio,
    pub registered_at: InstitutionalInstant,
    pub sale_eligible_date: Date,
    pub return_eligible_date: Date,
    pub cash_claim_ids: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct CbRightsEntitlementV10 {
    pub event_id: String,
    pub owner: CbClaimOwnerV10,
    pub available_rights: ExactRatio,
    pub subscribed_shares: u64,
    pub subscription_price_fen: Fen,
    pub election_deadline: InstitutionalInstant,
    pub registration_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct CbMeetingSnapshotV10 {
    pub meeting_id: String,
    pub recusal_at: InstitutionalInstant,
    pub record_at: InstitutionalInstant,
    pub meeting_at: InstitutionalInstant,
    pub proposal_price_fen: Fen,
    pub eligible_votes: BTreeMap<String, u64>,
    pub outside_attending: u64,
    pub outside_yes: u64,
    pub ballots: BTreeMap<String, bool>,
}
#[derive(Clone, Debug)]
pub struct CbLendingLegalStateV10 {
    pub histories: [Vec<bool>; 3],
    pub averages: Vec<TradingAverageObservation>,
    pub audited_bps_fen: Option<ExactRatio>,
    pub noncall_through: Option<Date>,
    pub nonreset_through: Option<Date>,
    pub call_decision_due: bool,
    pub reset_decision_due: bool,
    pub call_notice: Option<CbCallScheduleV10>,
    pub call_cash_per_bond_fen: Option<Fen>,
    pub pending_meeting: Option<CbMeetingSnapshotV10>,
    pub processed_event_ids: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct CbBonusEntitlementV10 {
    pub event_id: String,
    pub owner: CbClaimOwnerV10,
    pub shares: ExactRatio,
    pub registered_at: InstitutionalInstant,
    pub effective: bool,
}
#[derive(Clone, Debug)]
pub struct CbMultiBlockLendingState {
    pub bonus_entitlements: Vec<CbBonusEntitlementV10>,
    pub issuer: CbIssuerLedgerV10,
    pub holders: Vec<CbLendingHolderBlockV10>,
    pub conversions: Vec<CbConversionCohortV10>,
    pub cash_claims: Vec<CbDatedCashClaimV10>,
    pub rights: Vec<CbRightsEntitlementV10>,
    pub legal: CbLendingLegalStateV10,
    pub last_exchange_session: Option<Date>,
    pub last_processed: Option<InstitutionalInstant>,
}
#[derive(Clone, Debug)]
pub enum CbPendingCorporateEntitlementV10 {
    RegisteredOwnersOnly,
    ContractualPendingOwnersIncluded,
}
#[derive(Clone, Debug)]
pub struct CbCorporateActionScheduleV10 {
    pub source_id: String,
    pub action: CorporateAction,
    pub record_at: InstitutionalInstant,
    pub effective_at: InstitutionalInstant,
    pub cash_payment_at: InstitutionalInstant,
    pub stock_registration_at: InstitutionalInstant,
    pub rights_election_deadline: Option<InstitutionalInstant>,
    pub pending_entitlement: CbPendingCorporateEntitlementV10,
    pub fractional_share_cash_price_fen: Option<Fen>,
}
#[derive(Clone, Debug)]
pub enum CbLoanCorporateSettlementV10 {
    AdjustStockObligation,
    CashCompensation {
        per_old_share_fen: ExactRatio,
        payment_at: InstitutionalInstant,
    },
    DeliverRights {
        rights_per_old_share: ExactRatio,
        delivery_at: InstitutionalInstant,
    },
    Recall {
        deadline: Date,
    },
}
#[derive(Clone, Debug)]
pub struct CbLoanCorporateRuleV10 {
    pub event_id: String,
    pub lender_source: CbLenderSource,
    pub settlement: CbLoanCorporateSettlementV10,
}
#[derive(Clone, Debug)]
pub struct CbCouponRecordV10 {
    pub coupon_index: usize,
    pub record_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct CbResetMeetingScheduleV10 {
    pub proposal_date: Date,
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub meeting_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub enum CbSameDayApplicationOrderV10 {
    TradeConvertPut,
    TradePutConvert,
}
#[derive(Clone, Debug)]
pub struct CbCallScheduleV10 {
    pub dates: CbResolvedNoticeDates,
    pub redemption_date: Date,
}
#[derive(Clone, Debug)]
pub struct CbLendingLegalTermsV10 {
    pub issuance_regime: CbIssuanceRegime,
    pub conversion_eligible_from: Date,
    pub converted_stock_transferable_from: Date,
    pub history_policy: CbResetHistoryPolicy,
    pub adjustment_history_policy: CbResetHistoryPolicy,
    pub call_notice_schedules: Vec<CbCallScheduleV10>,
    pub application_order: CbSameDayApplicationOrderV10,
    pub reset_meeting_schedules: Vec<CbResetMeetingScheduleV10>,
    pub put_declaration_windows: Vec<(Date, Date, Date)>,
    pub par_floor_fen: Option<Fen>,
}
#[derive(Clone, Debug)]
pub enum CbMultiBlockLendingAction {
    Trade {
        block_id: String,
        order: CbInstitutionalLendingAction,
        repay_credit_fen: Fen,
    },
    Exercise {
        block_id: String,
        convert_bonds: u64,
        put_bonds: u64,
    },
    SubscribeRights {
        block_id: String,
        event_id: String,
        shares: u64,
    },
    Vote {
        block_id: String,
        meeting_id: String,
        approve: bool,
    },
    Board(CbInstitutionalBoardAction),
}
#[derive(Clone, Debug)]
pub struct CbLendingStageV10 {
    pub actor: InstitutionalActor,
    pub actions: Vec<(String, CbMultiBlockLendingAction)>,
}
#[derive(Clone, Debug)]
pub struct CbMultiBlockLendingNode {
    pub execution: CbInstitutionalLendingNode,
    pub observation: Option<TradingAverageObservation>,
    pub audited_bps_update_fen: Option<ExactRatio>,
    pub cash_account_gross_growth: ExactRatio,
    pub issuer_noncash_asset_gross_growth: ExactRatio,
    pub stages: Vec<CbLendingStageV10>,
}
#[derive(Clone, Debug)]
pub struct CbMultiBlockLendingGameConfig {
    pub lending: CbInstitutionalLendingTerms,
    pub legal: CbLendingLegalTermsV10,
    pub initial: CbMultiBlockLendingState,
    pub corporate_actions: Vec<CbCorporateActionScheduleV10>,
    pub coupon_records: Vec<CbCouponRecordV10>,
    pub loan_corporate_rules: Vec<CbLoanCorporateRuleV10>,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct CbMultiBlockLendingTransition {
    pub state: CbMultiBlockLendingState,
    pub cash_transfers: Vec<InstitutionalCashTransfer>,
    pub cash_residual_fen: i128,
    pub title_residual: SignedExactRatio,
    pub loan_residual: SignedExactRatio,
    pub bond_residual: i128,
}
#[derive(Clone, Debug)]
pub struct CbMultiBlockLendingGameReport {
    pub actor_values_cny: BTreeMap<InstitutionalActor, f64>,
    pub policy: FrozenInstitutionalPolicy,
    pub explored_histories: usize,
    pub independent_deviation_residual: Option<f64>,
}
pub enum CbLendingDeviationProblem<'a> {
    Wave9 {
        config: &'a CbInstitutionalLendingGameConfig,
        nodes: &'a [CbInstitutionalLendingNode],
        policy: &'a [CbInstitutionalLendingPolicyEntry],
    },
    MultiBlock {
        config: &'a CbMultiBlockLendingGameConfig,
        nodes: &'a [CbMultiBlockLendingNode],
        policy: &'a FrozenInstitutionalPolicy,
    },
}

pub(crate) fn inst_action(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(format!("infeasible institutional action: {message}"))
}
fn is_infeasible_institutional(error: &CbPricingError) -> bool {
    matches!(error, CbPricingError::InvalidInput(message)
        if message.starts_with("infeasible institutional action:"))
}
pub(crate) fn inst_add(a: Fen, b: Fen) -> Result<Fen, CbPricingError> {
    lending_add(a, b)
}
pub(crate) fn inst_mul(a: Fen, b: Fen) -> Result<Fen, CbPricingError> {
    lending_mul(a, b)
}
pub(crate) fn inst_sub(a: Fen, b: Fen) -> Result<Fen, CbPricingError> {
    a.checked_sub(b)
        .ok_or_else(|| inst_action("unfunded cash or inventory"))
}
fn inst_gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
impl ExactRatio {
    /// Overflow-free comparison of nonnegative rational values.
    pub fn checked_cmp(&self, other: &Self) -> Result<std::cmp::Ordering, CbPricingError> {
        v11_ratio_cmp(self, other)
    }
    pub fn new(numerator: u128, denominator: u128) -> Result<Self, CbPricingError> {
        if denominator == 0 {
            return Err(invalid("zero rational denominator"));
        }
        let g = inst_gcd(numerator, denominator);
        Ok(Self {
            numerator: numerator / g,
            denominator: denominator / g,
        })
    }
    pub fn integer(n: u128) -> Self {
        Self {
            numerator: n,
            denominator: 1,
        }
    }
    pub fn checked(&self) -> Result<Self, CbPricingError> {
        Self::new(self.numerator, self.denominator)
    }
    pub fn times(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = self.checked()?;
        let b = other.checked()?;
        let g = inst_gcd(a.numerator, b.denominator);
        let h = inst_gcd(b.numerator, a.denominator);
        Self::new(
            inst_mul(a.numerator / g, b.numerator / h)?,
            inst_mul(a.denominator / h, b.denominator / g)?,
        )
    }
    pub fn plus(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = self.checked()?;
        let b = other.checked()?;
        let g = inst_gcd(a.denominator, b.denominator);
        Self::new(
            inst_add(
                inst_mul(a.numerator, b.denominator / g)?,
                inst_mul(b.numerator, a.denominator / g)?,
            )?,
            inst_mul(a.denominator, b.denominator / g)?,
        )
    }
    pub fn minus(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = self.checked()?;
        let b = other.checked()?;
        let g = inst_gcd(a.denominator, b.denominator);
        Self::new(
            inst_sub(
                inst_mul(a.numerator, b.denominator / g)?,
                inst_mul(b.numerator, a.denominator / g)?,
            )?,
            inst_mul(a.denominator, b.denominator / g)?,
        )
    }
    pub fn floor(&self) -> Result<u128, CbPricingError> {
        Ok(self.checked()?.numerator / self.checked()?.denominator)
    }
    pub fn whole(&self) -> Result<u64, CbPricingError> {
        let r = self.checked()?;
        if r.denominator != 1 {
            return Err(invalid(
                "fractional title requires explicit cash-in-lieu settlement",
            ));
        }
        u64::try_from(r.numerator).map_err(|_| invalid("share quantity overflow"))
    }
}
fn inst_decimal(x: f64) -> Result<ExactRatio, CbPricingError> {
    let (n, d) = crate::state::decimal_ratio(x).ok_or_else(|| invalid("invalid exact decimal"))?;
    ExactRatio::new(n, d)
}
pub(crate) fn inst_balance(left: &[u128], right: &[u128]) -> Result<i128, CbPricingError> {
    crate::state::exact_balance_residual(left, right)
        .ok_or_else(|| invalid("signed financial residual overflow"))
}
pub(crate) fn inst_unique<'a>(
    ids: impl IntoIterator<Item = &'a str>,
) -> Result<(), CbPricingError> {
    let mut seen = std::collections::BTreeSet::new();
    if ids.into_iter().any(|s| s.is_empty() || !seen.insert(s)) {
        return Err(invalid("empty/duplicate financial identity"));
    }
    Ok(())
}
impl ValueInterval {
    pub(crate) fn exact(x: f64) -> Self {
        Self {
            lower_cny: x,
            upper_cny: x,
        }
    }
    pub(crate) fn rounded(x: f64) -> Self {
        if x == 0.0 {
            Self::exact(0.0)
        } else {
            Self {
                lower_cny: x.next_down(),
                upper_cny: x.next_up(),
            }
        }
    }
    pub(crate) fn fen(x: u128) -> Self {
        Self::rounded(x as f64).scale(&Self::rounded(0.01))
    }
    pub(crate) fn plus(&self, b: &Self) -> Self {
        Self {
            lower_cny: (self.lower_cny + b.lower_cny).next_down(),
            upper_cny: (self.upper_cny + b.upper_cny).next_up(),
        }
    }
    pub(crate) fn minus(&self, b: &Self) -> Self {
        Self {
            lower_cny: (self.lower_cny - b.upper_cny).next_down(),
            upper_cny: (self.upper_cny - b.lower_cny).next_up(),
        }
    }
    pub(crate) fn scale(&self, b: &Self) -> Self {
        let products = [
            self.lower_cny * b.lower_cny,
            self.lower_cny * b.upper_cny,
            self.upper_cny * b.lower_cny,
            self.upper_cny * b.upper_cny,
        ];
        Self {
            lower_cny: products
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .next_down(),
            upper_cny: products
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .next_up(),
        }
    }
    fn max(&self, b: &Self) -> Self {
        Self {
            lower_cny: self.lower_cny.max(b.lower_cny),
            upper_cny: self.upper_cny.max(b.upper_cny),
        }
    }
    pub(crate) fn midpoint(&self) -> f64 {
        self.lower_cny / 2.0 + self.upper_cny / 2.0
    }
    fn nonnegative(&self) -> Self {
        Self {
            lower_cny: self.lower_cny.max(0.0),
            upper_cny: self.upper_cny.max(0.0),
        }
    }
}
pub(crate) type InstValues = BTreeMap<InstitutionalActor, ValueInterval>;
pub(crate) trait InstitutionalFiniteGame {
    type State: Clone;
    fn initial(&self) -> Self::State;
    fn len(&self) -> usize;
    fn at(&self, node: usize) -> InstitutionalInstant;
    fn successors(&self, node: usize) -> &[(usize, f64)];
    fn stages(&self, node: usize) -> usize;
    fn menu(&self, node: usize, stage: usize) -> (InstitutionalActor, Vec<String>);
    fn advance(
        &self,
        state: &Self::State,
        node: usize,
        choices: &[usize],
    ) -> Result<Self::State, CbPricingError>;
    fn terminal(&self, state: &Self::State, node: usize) -> Result<InstValues, CbPricingError>;
    fn actors(&self) -> Vec<InstitutionalActor>;
}
pub(crate) struct InstTree {
    pub(crate) history: InstitutionalHistory,
    node: usize,
    stage: usize,
    actor: Option<InstitutionalActor>,
    edges: Vec<(String, ValueInterval, usize)>,
    payoff: InstValues,
}
pub(crate) fn inst_tree<G: InstitutionalFiniteGame>(
    game: &G,
    market: &ConvertibleMarketSnapshot,
    budget: &InstitutionalDeviationConfig,
    max_menu: usize,
) -> Result<Vec<InstTree>, CbPricingError> {
    if game.len() == 0 || budget.max_depth == 0 || budget.max_histories == 0 || max_menu == 0 {
        return Err(invalid("empty institutional game/budget"));
    }
    for i in 0..game.len() {
        let mut sum = 0.0;
        let mut ids = std::collections::BTreeSet::new();
        for &(j, p) in game.successors(i) {
            if j >= game.len()
                || game.at(j) <= game.at(i)
                || !p.is_finite()
                || p < 0.0
                || !ids.insert(j)
            {
                return Err(invalid("invalid institutional chance edge"));
            }
            sum += p;
        }
        if !game.successors(i).is_empty() && (sum - 1.0).abs() > 1e-12 {
            return Err(invalid("institutional probabilities must sum to one"));
        }
        for st in 0..game.stages(i) {
            let (_, menu) = game.menu(i, st);
            inst_unique(menu.iter().map(String::as_str))?;
            if menu.is_empty() || menu.len() > max_menu {
                return Err(invalid("empty/oversized stage menu"));
            }
        }
    }
    struct Build<'a, G: InstitutionalFiniteGame> {
        g: &'a G,
        m: &'a ConvertibleMarketSnapshot,
        b: &'a InstitutionalDeviationConfig,
        t: Vec<InstTree>,
        work: usize,
    }
    impl<G: InstitutionalFiniteGame> Build<'_, G> {
        fn run(
            &mut self,
            n: usize,
            s: &G::State,
            stage: usize,
            choices: Vec<usize>,
            h: InstitutionalHistory,
            depth: usize,
        ) -> Result<usize, CbPricingError> {
            if depth > self.b.max_depth.min(256) || self.t.len() >= self.b.max_histories {
                return Err(CbPricingError::ResourceLimit(
                    "institutional history/depth budget".into(),
                ));
            }
            let index = self.t.len();
            self.t.push(InstTree {
                history: h.clone(),
                node: n,
                stage,
                actor: None,
                edges: vec![],
                payoff: BTreeMap::new(),
            });
            if stage < self.g.stages(n) {
                let (actor, menu) = self.g.menu(n, stage);
                self.t[index].actor = Some(actor.clone());
                let mut sorted = menu.iter().enumerate().collect::<Vec<_>>();
                sorted.sort_by(|a, b| a.1.cmp(b.1));
                for (k, id) in sorted {
                    self.work += 1;
                    if self.work > self.b.max_action_evaluations {
                        return Err(CbPricingError::ResourceLimit(
                            "institutional action budget".into(),
                        ));
                    }
                    let mut c = choices.clone();
                    c.push(k);
                    let mut next = h.clone();
                    next.push(InstitutionalHistoryStep::Choose {
                        node: n,
                        stage,
                        actor: actor.clone(),
                        action_id: id.clone(),
                    });
                    let checkpoint = self.t.len();
                    match self.run(n, s, stage + 1, c, next, depth + 1) {
                        Ok(j) => {
                            self.t[index]
                                .edges
                                .push((id.clone(), ValueInterval::exact(1.0), j))
                        }
                        Err(CbPricingError::InvalidInput(e))
                            if e.starts_with("infeasible institutional action:") =>
                        {
                            self.t.truncate(checkpoint);
                        }
                        Err(e) => return Err(e),
                    }
                }
                if self.t[index].edges.is_empty() {
                    return Err(inst_action("no feasible continuation"));
                }
            } else {
                let next = self.g.advance(s, n, &choices)?;
                if self.g.successors(n).is_empty() {
                    self.t[index].payoff = self.g.terminal(&next, n)?;
                } else {
                    for &(j, p) in self.g.successors(n) {
                        if p == 0.0 {
                            continue;
                        }
                        let d0 = self.m.discount_factor(
                            (self.g.at(n).date - self.m.valuation_date) as f64 / 365.0,
                        );
                        let d1 = self.m.discount_factor(
                            (self.g.at(j).date - self.m.valuation_date) as f64 / 365.0,
                        );
                        if !d0.is_finite() || d0 <= 0.0 || !d1.is_finite() || d1 <= 0.0 {
                            return Err(invalid("invalid institutional discount factor"));
                        }
                        let weight = ValueInterval::exact(p)
                            .scale(&ValueInterval::exact(d1))
                            .scale(&ValueInterval::rounded(1.0 / d0));
                        let mut nh = h.clone();
                        nh.push(InstitutionalHistoryStep::Arrive { node: j });
                        // A missing economic tail is a model error, not an unavailable ancestor action.
                        let k =
                            self.run(j, &next, 0, vec![], nh, depth + 1)
                                .map_err(|e| match e {
                                    CbPricingError::InvalidInput(ref x)
                                        if x.starts_with("infeasible institutional action:") =>
                                    {
                                        invalid("reachable node has no feasible action")
                                    }
                                    _ => e,
                                })?;
                        self.t[index].edges.push((String::new(), weight, k));
                    }
                }
            }
            Ok(index)
        }
    }
    let mut b = Build {
        g: game,
        m: market,
        b: budget,
        t: vec![],
        work: 0,
    };
    b.run(
        0,
        &game.initial(),
        0,
        vec![],
        vec![InstitutionalHistoryStep::Arrive { node: 0 }],
        0,
    )?;
    if b.t.iter().any(|n| {
        n.edges
            .iter()
            .any(|(_, v, _)| !v.lower_cny.is_finite() || !v.upper_cny.is_finite())
            || n.payoff
                .values()
                .any(|v| !v.lower_cny.is_finite() || !v.upper_cny.is_finite())
    }) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(b.t)
}
pub(crate) fn inst_solve(tree: &[InstTree]) -> (InstValues, FrozenInstitutionalPolicy) {
    fn rollback(
        i: usize,
        t: &[InstTree],
        policy: &mut Vec<FrozenInstitutionalDecision>,
    ) -> InstValues {
        let n = &t[i];
        if n.edges.is_empty() {
            return n.payoff.clone();
        }
        let values = n
            .edges
            .iter()
            .map(|(_, _, j)| rollback(*j, t, policy))
            .collect::<Vec<_>>();
        if let Some(actor) = &n.actor {
            let mut best = 0;
            for k in 1..values.len() {
                if values[k].get(actor).map_or(0.0, ValueInterval::midpoint)
                    > values[best].get(actor).map_or(0.0, ValueInterval::midpoint)
                {
                    best = k;
                }
            }
            policy.push(FrozenInstitutionalDecision {
                history: n.history.clone(),
                node: n.node,
                stage: n.stage,
                actor: actor.clone(),
                action_id: n.edges[best].0.clone(),
            });
            values[best].clone()
        } else {
            let mut total: InstValues = BTreeMap::new();
            for ((_, w, _), v) in n.edges.iter().zip(values) {
                for (a, x) in v {
                    let old = total.entry(a).or_insert(ValueInterval::exact(0.0));
                    *old = old.plus(&x.scale(w));
                }
            }
            total
        }
    }
    let mut policy = vec![];
    let v = rollback(0, tree, &mut policy);
    (v, FrozenInstitutionalPolicy { decisions: policy })
}
pub(crate) fn inst_incomplete(
    config: &InstitutionalDeviationConfig,
    reason: String,
    history: InstitutionalHistory,
) -> InstitutionalDeviationReport {
    InstitutionalDeviationReport {
        scope: config.scope,
        coverage: DeviationCoverage::Incomplete {
            reason,
            first_uncovered: history,
        },
        actors: vec![],
        maximum_root_gain: None,
        maximum_subgame_gain: None,
        epsilon_equilibrium: None,
        histories_checked: 0,
        actions_checked: 0,
    }
}
pub(crate) fn inst_verify(
    tree: &[InstTree],
    actors: &[InstitutionalActor],
    policy: &FrozenInstitutionalPolicy,
    config: &InstitutionalDeviationConfig,
) -> Result<InstitutionalDeviationReport, CbPricingError> {
    if !config.epsilon_cny.is_finite() || config.epsilon_cny < 0.0 {
        return Err(invalid("invalid deviation tolerance"));
    }
    let mut lookup = BTreeMap::new();
    for d in &policy.decisions {
        let key = (d.history.clone(), d.node, d.stage, d.actor.clone());
        if let Some(old) = lookup.insert(key, d.action_id.clone())
            && old != d.action_id
        {
            return Err(invalid("conflicting frozen policy decisions"));
        }
    }
    let mut chosen = BTreeMap::new();
    for (i, n) in tree.iter().enumerate() {
        if let Some(a) = &n.actor {
            let key = (n.history.clone(), n.node, n.stage, a.clone());
            let k = lookup
                .get(&key)
                .and_then(|id| n.edges.iter().position(|e| e.0 == *id));
            let Some(k) = k else {
                return Ok(inst_incomplete(
                    config,
                    "missing or infeasible frozen contingent decision".into(),
                    n.history.clone(),
                ));
            };
            chosen.insert(i, k);
        }
    }
    let actions = tree.iter().map(|n| n.edges.len()).sum::<usize>();
    if actions
        .checked_mul(actors.len())
        .and_then(|x| x.checked_mul(2))
        .is_none_or(|x| x > config.max_action_evaluations)
    {
        return Ok(inst_incomplete(
            config,
            "independent replay action budget".into(),
            tree[0].history.clone(),
        ));
    }
    // Independent replay: each opponent follows exactly one frozen edge. The
    // deviator's continuation is optimized at every later decision, not once.
    let mut results = vec![];
    let mut maximum = ValueInterval::exact(0.0);
    let mut max_sub = ValueInterval::exact(0.0);
    for actor in actors {
        let mut incumbent = vec![ValueInterval::exact(0.0); tree.len()];
        let mut response = incumbent.clone();
        let mut best_edges = BTreeMap::new();
        for i in (0..tree.len()).rev() {
            let n = &tree[i];
            if n.edges.is_empty() {
                incumbent[i] = n
                    .payoff
                    .get(actor)
                    .cloned()
                    .unwrap_or(ValueInterval::exact(0.0));
                response[i] = incumbent[i].clone();
                continue;
            }
            if let Some(a) = &n.actor {
                incumbent[i] = incumbent[n.edges[chosen[&i]].2].clone();
                if a == actor {
                    let mut best = 0;
                    let mut bound = response[n.edges[0].2].clone();
                    for k in 1..n.edges.len() {
                        let v = &response[n.edges[k].2];
                        bound = bound.max(v);
                        if v.lower_cny > response[n.edges[best].2].lower_cny {
                            best = k;
                        }
                    }
                    best_edges.insert(i, best);
                    response[i] = bound;
                } else {
                    response[i] = response[n.edges[chosen[&i]].2].clone();
                }
            } else {
                for (_, weight, j) in &n.edges {
                    incumbent[i] = incumbent[i].plus(&incumbent[*j].scale(weight));
                    response[i] = response[i].plus(&response[*j].scale(weight));
                }
            }
        }
        if incumbent
            .iter()
            .chain(&response)
            .any(|v| !v.lower_cny.is_finite() || !v.upper_cny.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let gain = response[0].minus(&incumbent[0]).nonnegative();
        maximum = maximum.max(&gain);
        let mut sub = gain.clone();
        let mut start = 0;
        let mut witnessed = gain.clone();
        if matches!(config.scope, DeviationScope::RootAndAllFeasibleSubgames) {
            for i in 0..tree.len() {
                let g = response[i].minus(&incumbent[i]).nonnegative();
                sub = sub.max(&g);
                if g.lower_cny > witnessed.lower_cny {
                    start = i;
                    witnessed = g;
                }
            }
        }
        let mut changed = vec![];
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let n = &tree[i];
            if n.edges.is_empty() {
                continue;
            }
            if let Some(a) = &n.actor {
                let selected = if a == actor {
                    best_edges[&i]
                } else {
                    chosen[&i]
                };
                if a == actor && selected != chosen[&i] {
                    changed.push(FrozenInstitutionalDecision {
                        history: n.history.clone(),
                        node: n.node,
                        stage: n.stage,
                        actor: actor.clone(),
                        action_id: n.edges[selected].0.clone(),
                    });
                }
                stack.push(n.edges[selected].2);
            } else {
                stack.extend(n.edges.iter().rev().map(|e| e.2));
            }
        }
        max_sub = max_sub.max(&sub);
        let witness = InstitutionalDeviationWitness {
            start: tree[start].history.clone(),
            changed_decisions: changed,
            gain: witnessed.clone(),
        };
        results.push(ActorDeviationResult {
            actor: actor.clone(),
            incumbent_root_value: Some(incumbent[0].clone()),
            best_response_root_value: Some(response[0].clone()),
            root_gain: Some(gain),
            maximum_subgame_gain: Some(sub),
            witnessed_gain_lower_bound_cny: witnessed.lower_cny,
            witness: Some(witness),
        });
    }
    let relevant = if matches!(config.scope, DeviationScope::RootOnly) {
        &maximum
    } else {
        &max_sub
    };
    let certificate = if relevant.upper_cny <= config.epsilon_cny {
        Some(true)
    } else if relevant.lower_cny > config.epsilon_cny {
        Some(false)
    } else {
        None
    };
    Ok(InstitutionalDeviationReport {
        scope: config.scope,
        coverage: DeviationCoverage::Complete,
        actors: results,
        maximum_root_gain: Some(maximum),
        maximum_subgame_gain: Some(max_sub),
        epsilon_equilibrium: certificate,
        histories_checked: tree.len(),
        actions_checked: tree
            .iter()
            .filter(|n| n.actor.is_some())
            .map(|n| n.edges.len())
            .sum(),
    })
}

fn cb10_at(date: Date, phase: u16) -> InstitutionalInstant {
    InstitutionalInstant {
        date,
        phase,
        sequence: 0,
    }
}
fn cb10_party(id: &str) -> InstitutionalCashParty {
    InstitutionalCashParty::Actor(InstitutionalActor::CbHolder(id.into()))
}
fn cb10_owner_party(owner: &CbClaimOwnerV10) -> InstitutionalCashParty {
    match owner {
        CbClaimOwnerV10::Holder(id) => cb10_party(id),
        CbClaimOwnerV10::PassiveOutside => {
            InstitutionalCashParty::External("outside register".into())
        }
    }
}
fn cb10_transfer(
    log: &mut Vec<InstitutionalCashTransfer>,
    id: impl Into<String>,
    at: &InstitutionalInstant,
    payer: InstitutionalCashParty,
    payee: InstitutionalCashParty,
    amount: Fen,
) {
    if amount > 0 {
        log.push(InstitutionalCashTransfer {
            source_id: id.into(),
            at: at.clone(),
            payer,
            payee,
            amount_fen: amount,
        });
    }
}
fn cb10_cash(s: &CbMultiBlockLendingState) -> Result<Fen, CbPricingError> {
    s.holders
        .iter()
        .try_fold(s.issuer.cash_fen, |a, h| inst_add(a, h.cash.total()?))
}
fn cb10_title(s: &CbMultiBlockLendingState) -> Result<ExactRatio, CbPricingError> {
    let mut total = ExactRatio::integer(u128::from(s.issuer.external_registered_shares));
    for h in &s.holders {
        for l in &h.registered_lots {
            total = total.plus(&ExactRatio::integer(u128::from(l.shares)))?;
        }
    }
    for c in &s.conversions {
        total = total.plus(&c.shares_entitled)?;
    }
    for b in s.bonus_entitlements.iter().filter(|b| b.effective) {
        total = total.plus(&b.shares)?;
    }
    for r in &s.rights {
        total = total.plus(&ExactRatio::integer(u128::from(r.subscribed_shares)))?;
    }
    Ok(total)
}
fn cb10_loans(s: &CbMultiBlockLendingState) -> Result<ExactRatio, CbPricingError> {
    s.holders
        .iter()
        .flat_map(|h| &h.loans)
        .try_fold(ExactRatio::integer(0), |a, l| a.plus(&l.shares_due))
}
fn cb10_ratio_residual(a: &ExactRatio, b: &ExactRatio) -> Result<SignedExactRatio, CbPricingError> {
    let a = a.checked()?;
    let b = b.checked()?;
    let g = inst_gcd(a.denominator, b.denominator);
    let denominator = inst_mul(a.denominator, b.denominator / g)?;
    let numerator = inst_balance(
        &[inst_mul(a.numerator, b.denominator / g)?],
        &[inst_mul(b.numerator, a.denominator / g)?],
    )?;
    if numerator == 0 {
        return Ok(SignedExactRatio {
            numerator: 0,
            denominator: 1,
        });
    }
    let g = inst_gcd(numerator.unsigned_abs(), denominator);
    Ok(SignedExactRatio {
        numerator: numerator
            / i128::try_from(g).map_err(|_| invalid("rational residual overflow"))?,
        denominator: denominator / g,
    })
}
fn cb10_validate(s: &CbMultiBlockLendingState) -> Result<(), CbPricingError> {
    inst_unique(s.holders.iter().map(|h| h.block_id.as_str()))?;
    inst_unique(s.holders.iter().map(|h| h.registry_account_id.as_str()))?;
    inst_unique(s.holders.iter().map(|h| h.beneficial_owner_id.as_str()))?;
    inst_unique(s.conversions.iter().map(|c| c.cohort_id.as_str()))?;
    inst_unique(s.cash_claims.iter().map(|c| c.claim_id.as_str()))?;
    inst_unique(s.legal.processed_event_ids.iter().map(String::as_str))?;
    if s.issuer.cash_fen > s.issuer.assets_including_cash_fen
        || s.issuer.conversion_price_fen == 0
        || s.issuer.principal_per_live_bond_fen == 0
    {
        return Err(invalid("invalid shared issuer ledger"));
    }
    let live = s.holders.iter().try_fold(s.issuer.external_bonds, |a, h| {
        lending_shares(a, h.active_bonds)
    })?;
    if lending_shares(live, s.issuer.retired_bonds)? != s.issuer.issued_bonds {
        return Err(invalid("shared issuer bond register does not close"));
    }
    let issued = lending_shares(
        s.issuer.original_equity_shares,
        s.issuer.issued_conversion_shares,
    )?;
    if cb10_ratio_residual(&cb10_title(s)?, &ExactRatio::integer(u128::from(issued)))?.numerator
        != 0
    {
        return Err(invalid(
            "registered/pending/outside share register does not close",
        ));
    }
    for h in &s.holders {
        inst_unique(h.registered_lots.iter().map(|l| l.lot_id.as_str()))?;
        inst_unique(h.loans.iter().map(|l| l.lot_id.as_str()))?;
        let mut r = 0;
        let mut m = 0;
        for l in &h.loans {
            l.shares_due.checked()?;
            if l.earliest_return_date <= l.open_date
                || l.maturity_date < l.earliest_return_date
                || l.recall_deadline
                    .is_some_and(|d| d < l.earliest_return_date)
            {
                return Err(invalid("invalid loan clocks"));
            }
            r = inst_add(r, l.restricted_proceeds_fen)?;
            m = inst_add(m, l.margin_collateral_fen)?;
        }
        if r != h.cash.restricted_short_proceeds_fen
            || m != h.cash.margin_collateral_fen
            || h.cash.credit_facility_drawn_fen > h.cash.credit_facility_limit_fen
        {
            return Err(invalid("loan tags/credit do not match cash accounts"));
        }
    }
    for c in &s.conversions {
        c.shares_entitled.checked()?;
        if !s.holders.iter().any(|h| h.block_id == c.owner)
            || c.registered_at < c.elected_at
            || c.sale_eligible_date < c.registered_at.date
            || c.return_eligible_date < c.registered_at.date
        {
            return Err(invalid("invalid conversion ownership/clocks"));
        }
    }
    let mut bonus_ids = BTreeSet::new();
    for b in &s.bonus_entitlements {
        b.shares.checked()?;
        let owner = match &b.owner {
            CbClaimOwnerV10::Holder(id) => Some(id.as_str()),
            CbClaimOwnerV10::PassiveOutside => None,
        };
        if !bonus_ids.insert((b.event_id.as_str(), owner))
            || (b.effective && b.shares.denominator != 1)
            || matches!(&b.owner, CbClaimOwnerV10::Holder(id) if !s.holders.iter().any(|h| &h.block_id == id))
        {
            return Err(invalid("invalid pending bonus entitlement"));
        }
    }
    for c in &s.cash_claims {
        if c.payment_at < c.earned_at {
            return Err(invalid("cash claim paid before earning"));
        }
    }
    Ok(())
}
fn cb10_spend(
    h: &mut CbLendingHolderBlockV10,
    amount: Fen,
    restricted: bool,
    at: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
    payee: InstitutionalCashParty,
    id: &str,
) -> Result<(), CbPricingError> {
    let before = h.cash.clone();
    h.cash
        .spend(amount, restricted)
        .map_err(|_| inst_action("holder cash/credit exhausted"))?;
    let mut used = before.restricted_short_proceeds_fen - h.cash.restricted_short_proceeds_fen;
    for l in &mut h.loans {
        let q = used.min(l.restricted_proceeds_fen);
        l.restricted_proceeds_fen -= q;
        used -= q;
    }
    if used != 0 {
        return Err(invalid("restricted loan tags mismatch"));
    }
    cb10_transfer(
        log,
        format!("credit:{id}"),
        at,
        InstitutionalCashParty::External("credit facility".into()),
        cb10_party(&h.block_id),
        h.cash.credit_facility_drawn_fen - before.credit_facility_drawn_fen,
    );
    cb10_transfer(log, id, at, cb10_party(&h.block_id), payee, amount);
    Ok(())
}
fn cb10_return(
    h: &mut CbLendingHolderBlockV10,
    quantity: u64,
    date: Date,
    due_only: bool,
) -> Result<(), CbPricingError> {
    h.loans.sort_by(|a, b| {
        (
            a.recall_deadline
                .map_or(a.maturity_date, |d| d.min(a.maturity_date)),
            a.open_date,
            &a.lot_id,
        )
            .cmp(&(
                b.recall_deadline
                    .map_or(b.maturity_date, |d| d.min(b.maturity_date)),
                b.open_date,
                &b.lot_id,
            ))
    });
    let mut left = quantity;
    for l in &mut h.loans {
        if date < l.earliest_return_date
            || (due_only
                && l.recall_deadline
                    .map_or(l.maturity_date, |d| d.min(l.maturity_date))
                    > date)
        {
            continue;
        }
        let q = l.shares_due.whole()?;
        let take = left.min(q);
        if take == 0 {
            continue;
        }
        let r = crate::state::rational_product_floor(
            &[l.restricted_proceeds_fen, u128::from(take)],
            &[u128::from(q)],
        )
        .ok_or_else(|| invalid("return cash overflow"))?;
        let m = crate::state::rational_product_floor(
            &[l.margin_collateral_fen, u128::from(take)],
            &[u128::from(q)],
        )
        .ok_or_else(|| invalid("return margin overflow"))?;
        l.restricted_proceeds_fen -= r;
        l.margin_collateral_fen -= m;
        h.cash.restricted_short_proceeds_fen -= r;
        h.cash.margin_collateral_fen -= m;
        h.cash.free_cash_fen = inst_add(h.cash.free_cash_fen, inst_add(r, m)?)?;
        l.shares_due = ExactRatio::integer(u128::from(q - take));
        left -= take;
    }
    h.loans.retain(|l| l.shares_due.numerator > 0);
    if left != 0 {
        return Err(inst_action("return exceeds eligible due loans"));
    }
    Ok(())
}
fn cb10_remove_stock(
    h: &mut CbLendingHolderBlockV10,
    quantity: u64,
    date: Date,
    returns: bool,
) -> Result<(), CbPricingError> {
    h.registered_lots.sort_by(|a, b| {
        (a.registered_at.clone(), &a.lot_id).cmp(&(b.registered_at.clone(), &b.lot_id))
    });
    let mut left = quantity;
    for l in &mut h.registered_lots {
        if date
            >= if returns {
                l.return_eligible_date
            } else {
                l.sale_eligible_date
            }
        {
            let take = left.min(l.shares);
            l.shares -= take;
            left -= take;
        }
    }
    h.registered_lots.retain(|l| l.shares > 0);
    if left != 0 {
        return Err(inst_action("unavailable T+1 registered inventory"));
    }
    Ok(())
}
fn cb10_claim(
    s: &mut CbMultiBlockLendingState,
    id: String,
    owner: CbClaimOwnerV10,
    kind: CbCashClaimKindV10,
    earned: &InstitutionalInstant,
    payment: &InstitutionalInstant,
    amount: Fen,
) -> Result<(), CbPricingError> {
    if payment < earned
        || s.cash_claims.iter().any(|c| c.claim_id == id)
        || s.legal.processed_event_ids.contains(&format!("paid:{id}"))
    {
        return Err(invalid("duplicate/misdated claim"));
    }
    if amount > 0 {
        s.cash_claims.push(CbDatedCashClaimV10 {
            claim_id: id,
            owner,
            payer: InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
            kind,
            earned_at: earned.clone(),
            payment_at: payment.clone(),
            amount_fen: amount,
            default_recovery_applies: true,
        });
    }
    Ok(())
}
fn cb10_pay(
    s: &mut CbMultiBlockLendingState,
    at: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(), CbPricingError> {
    s.cash_claims
        .sort_by(|a, b| (&a.payment_at, &a.claim_id).cmp(&(&b.payment_at, &b.claim_id)));
    let claims = std::mem::take(&mut s.cash_claims);
    for c in claims {
        if c.payment_at > *at {
            s.cash_claims.push(c);
            continue;
        }
        match &c.payer {
            InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer) => {
                s.issuer.cash_fen = inst_sub(s.issuer.cash_fen, c.amount_fen)?;
                s.issuer.assets_including_cash_fen =
                    inst_sub(s.issuer.assets_including_cash_fen, c.amount_fen)?;
            }
            InstitutionalCashParty::Actor(InstitutionalActor::CbHolder(id)) => {
                let h = s
                    .holders
                    .iter_mut()
                    .find(|h| h.block_id == *id)
                    .ok_or_else(|| invalid("claim payer missing"))?;
                cb10_spend(
                    h,
                    c.amount_fen,
                    true,
                    at,
                    log,
                    cb10_owner_party(&c.owner),
                    &c.claim_id,
                )?;
            }
            InstitutionalCashParty::External(_) => {}
            _ => return Err(invalid("invalid CB claim payer")),
        }
        if let CbClaimOwnerV10::Holder(id) = &c.owner {
            let h = s
                .holders
                .iter_mut()
                .find(|h| h.block_id == *id)
                .ok_or_else(|| invalid("claim owner missing"))?;
            h.cash.free_cash_fen = inst_add(h.cash.free_cash_fen, c.amount_fen)?;
        }
        if !matches!(
            c.payer,
            InstitutionalCashParty::Actor(InstitutionalActor::CbHolder(_))
        ) {
            cb10_transfer(
                log,
                c.claim_id.clone(),
                at,
                c.payer,
                cb10_owner_party(&c.owner),
                c.amount_fen,
            );
        }
        s.legal
            .processed_event_ids
            .push(format!("paid:{}", c.claim_id));
    }
    Ok(())
}
fn cb10_register(
    s: &mut CbMultiBlockLendingState,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    for b in std::mem::take(&mut s.bonus_entitlements) {
        if !b.effective || b.registered_at > *at {
            s.bonus_entitlements.push(b);
            continue;
        }
        let shares = b.shares.whole()?;
        match b.owner {
            CbClaimOwnerV10::PassiveOutside => {
                s.issuer.external_registered_shares =
                    lending_shares(s.issuer.external_registered_shares, shares)?;
            }
            CbClaimOwnerV10::Holder(id) => {
                let h = s
                    .holders
                    .iter_mut()
                    .find(|h| h.block_id == id)
                    .ok_or_else(|| invalid("unknown bonus owner"))?;
                h.registered_lots.push(CbRegisteredShareLotV10 {
                    lot_id: format!("bonus:{}", b.event_id),
                    shares,
                    registered_at: b.registered_at.clone(),
                    sale_eligible_date: b.registered_at.date,
                    return_eligible_date: b.registered_at.date,
                });
            }
        }
    }
    let cohorts = std::mem::take(&mut s.conversions);
    for c in cohorts {
        if c.registered_at > *at {
            s.conversions.push(c);
            continue;
        }
        let shares = c.shares_entitled.whole()?;
        let h = s
            .holders
            .iter_mut()
            .find(|h| h.block_id == c.owner)
            .ok_or_else(|| invalid("unknown cohort owner"))?;
        h.registered_lots.push(CbRegisteredShareLotV10 {
            lot_id: c.cohort_id,
            shares,
            registered_at: c.registered_at,
            sale_eligible_date: c.sale_eligible_date,
            return_eligible_date: c.return_eligible_date,
        });
    }
    for r in &mut s.rights {
        if r.registration_at <= *at && r.subscribed_shares > 0 {
            if let CbClaimOwnerV10::Holder(id) = &r.owner {
                let h = s
                    .holders
                    .iter_mut()
                    .find(|h| h.block_id == *id)
                    .ok_or_else(|| invalid("unknown rights owner"))?;
                h.registered_lots.push(CbRegisteredShareLotV10 {
                    lot_id: format!("rights:{}", r.event_id),
                    shares: r.subscribed_shares,
                    registered_at: r.registration_at.clone(),
                    sale_eligible_date: r.registration_at.date.add_days(1),
                    return_eligible_date: r.registration_at.date.add_days(1),
                });
            } else {
                s.issuer.external_registered_shares =
                    lending_shares(s.issuer.external_registered_shares, r.subscribed_shares)?;
            }
            r.subscribed_shares = 0;
        }
    }
    Ok(())
}
fn cb10_accrued(
    contract: &ResolvedConvertibleBond,
    s: &CbMultiBlockLendingState,
    owner: &CbClaimOwnerV10,
    units: u64,
    date: Date,
) -> Result<Fen, CbPricingError> {
    let mut amount = ExactRatio::integer(0);
    for (i, c) in contract.coupons.iter().enumerate() {
        if date <= c.accrual_start
            || date >= c.payment_date
            || c.ex_coupon_date.is_some_and(|d| date >= d)
            || s.cash_claims.iter().any(|p| {
                p.owner == *owner
                    && matches!(p.kind,CbCashClaimKindV10::Coupon{coupon_index} if coupon_index==i)
            })
        {
            continue;
        }
        let elapsed = (date.min(c.accrual_end) - c.accrual_start) as u128;
        let total = (c.accrual_end - c.accrual_start) as u128;
        amount = amount.plus(&inst_decimal(c.amount.unwrap_or(0.0))?.times(
            &ExactRatio::new(inst_mul(u128::from(units), inst_mul(100, elapsed)?)?, total)?,
        )?)?;
    }
    amount.floor()
}
fn cb10_cash_per_units(units: u64, cny: f64) -> Result<Fen, CbPricingError> {
    inst_decimal(cny)?
        .times(&ExactRatio::integer(inst_mul(u128::from(units), 100)?))?
        .floor()
}
fn cb10_snapshot_owners(
    s: &CbMultiBlockLendingState,
    pending: bool,
) -> Result<Vec<(CbClaimOwnerV10, ExactRatio)>, CbPricingError> {
    let mut owners = vec![(
        CbClaimOwnerV10::PassiveOutside,
        ExactRatio::integer(u128::from(s.issuer.external_registered_shares)),
    )];
    for h in &s.holders {
        let q = h
            .registered_lots
            .iter()
            .try_fold(0, |a, l| lending_shares(a, l.shares))?;
        let mut r = ExactRatio::integer(u128::from(q));
        if pending {
            for c in s.conversions.iter().filter(|c| c.owner == h.block_id) {
                r = r.plus(&c.shares_entitled)?;
            }
        }
        owners.push((CbClaimOwnerV10::Holder(h.block_id.clone()), r));
    }
    Ok(owners)
}
fn cb10_loan_record(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    e: &CbCorporateActionScheduleV10,
) -> Result<(), CbPricingError> {
    let at = &e.record_at;
    for h in &mut s.holders {
        for l in &h.loans {
            let rule = config
                .loan_corporate_rules
                .iter()
                .find(|r| r.event_id == e.source_id && r.lender_source == l.lender_source)
                .ok_or_else(|| {
                    invalid("recorded loan corporate entitlement requires a source rule")
                })?;
            match &rule.settlement {
                CbLoanCorporateSettlementV10::CashCompensation {
                    per_old_share_fen,
                    payment_at,
                } => {
                    if payment_at < at {
                        return Err(invalid("manufactured cash date before corporate event"));
                    }
                    let amount = l.shares_due.times(per_old_share_fen)?.floor()?;
                    s.cash_claims.push(CbDatedCashClaimV10 {
                        claim_id: format!(
                            "manufactured:{}:{}:{}",
                            e.source_id, h.block_id, l.lot_id
                        ),
                        owner: CbClaimOwnerV10::PassiveOutside,
                        payer: cb10_party(&h.block_id),
                        kind: CbCashClaimKindV10::Dividend,
                        earned_at: at.clone(),
                        payment_at: payment_at.clone(),
                        amount_fen: amount,
                        default_recovery_applies: false,
                    });
                }
                CbLoanCorporateSettlementV10::DeliverRights {
                    rights_per_old_share,
                    delivery_at,
                } => {
                    if delivery_at < at {
                        return Err(invalid("rights delivery precedes entitlement"));
                    }
                    let amount = l.shares_due.times(rights_per_old_share)?;
                    let held = s
                        .rights
                        .iter_mut()
                        .find(|r| {
                            r.event_id == e.source_id
                                && r.owner == CbClaimOwnerV10::Holder(h.block_id.clone())
                        })
                        .ok_or_else(|| {
                            inst_action("manufactured rights require owned rights inventory")
                        })?;
                    held.available_rights = held.available_rights.minus(&amount)?;
                    let mut delivery = held.clone();
                    delivery.event_id =
                        format!("loan-rights:{}:{}:{}", e.source_id, h.block_id, l.lot_id);
                    delivery.owner = CbClaimOwnerV10::PassiveOutside;
                    delivery.available_rights = amount;
                    delivery.registration_at = delivery_at.clone();
                    delivery.subscribed_shares = 0;
                    s.rights.push(delivery);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn cb10_corporate(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    contract: &ResolvedConvertibleBond,
    at: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
    loan_transform: &mut ExactRatio,
) -> Result<(), CbPricingError> {
    let mut legs = config
        .corporate_actions
        .iter()
        .flat_map(|e| {
            [
                (e.record_at.clone(), 0u8, e),
                (e.effective_at.clone(), 1u8, e),
            ]
        })
        .filter(|(when, _, _)| when <= at)
        .collect::<Vec<_>>();
    legs.sort_by(|a, b| {
        (&a.0, a.1, a.2.action.canonical_rank(), &a.2.source_id).cmp(&(
            &b.0,
            b.1,
            b.2.action.canonical_rank(),
            &b.2.source_id,
        ))
    });
    for (_, phase, e) in legs {
        let record = format!("record:{}", e.source_id);
        let effective = format!("effective:{}", e.source_id);
        if phase == 0 && !s.legal.processed_event_ids.contains(&record) {
            let owners = cb10_snapshot_owners(
                s,
                matches!(
                    e.pending_entitlement,
                    CbPendingCorporateEntitlementV10::ContractualPendingOwnersIncluded
                ),
            )?;
            let (dividend, rights, price) = match e.action {
                CorporateAction::Dividend {
                    amount_per_share, ..
                } => (amount_per_share, 0.0, 0.0),
                CorporateAction::EquityDistribution {
                    cash_dividend_per_share,
                    new_share_rate,
                    new_share_price,
                    ..
                } => (cash_dividend_per_share, new_share_rate, new_share_price),
                CorporateAction::RightsIssue {
                    rights_ratio,
                    subscription_price,
                    ..
                } => (0.0, rights_ratio, subscription_price),
                CorporateAction::AdditionalIssue {
                    additional_ratio,
                    issue_price,
                    ..
                } => (0.0, additional_ratio, issue_price),
                _ => (0.0, 0.0, 0.0),
            };
            for (owner, q) in owners {
                let factor = match e.action {
                    CorporateAction::BonusOrSplit { factor, .. } => factor,
                    CorporateAction::EquityDistribution {
                        bonus_share_rate, ..
                    } => 1.0 + bonus_share_rate,
                    _ => 1.0,
                };
                if factor > 1.0 && q.numerator > 0 && e.stock_registration_at > e.effective_at {
                    s.bonus_entitlements.push(CbBonusEntitlementV10 {
                        event_id: e.source_id.clone(),
                        owner: owner.clone(),
                        shares: q.times(&inst_decimal(factor)?.minus(&ExactRatio::integer(1))?)?,
                        registered_at: e.stock_registration_at.clone(),
                        effective: false,
                    });
                }
                if dividend > 0.0 {
                    let amount = q
                        .times(&inst_decimal(dividend)?)?
                        .times(&ExactRatio::integer(100))?
                        .floor()?;
                    cb10_claim(
                        s,
                        format!("dividend:{}:{owner:?}", e.source_id),
                        owner.clone(),
                        CbCashClaimKindV10::Dividend,
                        &e.record_at,
                        &e.cash_payment_at,
                        amount,
                    )?;
                }
                if rights > 0.0 {
                    s.rights.push(CbRightsEntitlementV10 {
                        event_id: e.source_id.clone(),
                        owner,
                        available_rights: q.times(&inst_decimal(rights)?)?,
                        subscribed_shares: 0,
                        subscription_price_fen: cb10_cash_per_units(1, price)?,
                        election_deadline: e
                            .rights_election_deadline
                            .clone()
                            .ok_or_else(|| invalid("rights require election deadline"))?,
                        registration_at: e.stock_registration_at.clone(),
                    });
                }
            }
            cb10_loan_record(s, config, e)?;
            s.legal.processed_event_ids.push(record);
        }
        if phase == 1 && !s.legal.processed_event_ids.contains(&effective) {
            let factor = match e.action {
                CorporateAction::BonusOrSplit { factor, .. }
                | CorporateAction::CapitalReduction { factor, .. } => factor,
                CorporateAction::EquityDistribution {
                    bonus_share_rate, ..
                } => 1.0 + bonus_share_rate,
                _ => 1.0,
            };
            let ratio = inst_decimal(factor)?;
            if ratio.numerator == 0 {
                return Err(invalid("zero corporate share factor"));
            }
            // Already effective bonus title participates in subsequent splits even
            // before its delayed registry entry is available.
            if matches!(e.action, CorporateAction::BonusOrSplit { .. }) {
                for b in s
                    .bonus_entitlements
                    .iter_mut()
                    .filter(|b| b.effective && b.event_id != e.source_id)
                {
                    b.shares = b.shares.times(&ratio)?;
                }
            }
            let delayed = e.stock_registration_at > e.effective_at && factor > 1.0;
            if delayed {
                let mut fractional = vec![];
                for b in s
                    .bonus_entitlements
                    .iter_mut()
                    .filter(|b| b.event_id == e.source_id)
                {
                    let remainder = ExactRatio::new(
                        b.shares.numerator % b.shares.denominator,
                        b.shares.denominator,
                    )?;
                    if remainder.numerator > 0 {
                        let price = e
                            .fractional_share_cash_price_fen
                            .ok_or_else(|| invalid("fractional bonus requires cash-in-lieu"))?;
                        fractional.push((
                            b.owner.clone(),
                            remainder.times(&ExactRatio::integer(price))?.floor()?,
                        ));
                    }
                    b.shares = ExactRatio::integer(b.shares.floor()?);
                    b.effective = true;
                }
                for (owner, cash) in fractional {
                    cb10_claim(
                        s,
                        format!("bonus-fraction:{}:{owner:?}", e.source_id),
                        owner,
                        CbCashClaimKindV10::FractionalShare,
                        &e.effective_at,
                        &e.cash_payment_at,
                        cash,
                    )?;
                }
                s.issuer.issued_conversion_shares = u64::try_from(
                    ratio
                        .times(&ExactRatio::integer(u128::from(
                            s.issuer.issued_conversion_shares,
                        )))?
                        .floor()?,
                )
                .map_err(|_| invalid("issued bonus quantity overflow"))?;
                s.issuer.original_equity_shares = cb10_title(s)?
                    .whole()?
                    .checked_sub(s.issuer.issued_conversion_shares)
                    .ok_or_else(|| invalid("bonus issuer basis inconsistent"))?;
            }
            if factor != 1.0 && !delayed {
                let mut fraction_claims = vec![];
                for h in &mut s.holders {
                    for l in &mut h.registered_lots {
                        let q = ratio.times(&ExactRatio::integer(u128::from(l.shares)))?;
                        let whole = q.floor()?;
                        let fraction = ExactRatio::new(q.numerator % q.denominator, q.denominator)?;
                        if fraction.numerator > 0 {
                            let p = e.fractional_share_cash_price_fen.ok_or_else(|| {
                                invalid("fractional registered title requires cash-in-lieu price")
                            })?;
                            fraction_claims.push((
                                CbClaimOwnerV10::Holder(h.block_id.clone()),
                                fraction.times(&ExactRatio::integer(p))?.floor()?,
                                l.lot_id.clone(),
                            ));
                        }
                        l.shares =
                            u64::try_from(whole).map_err(|_| invalid("split quantity overflow"))?;
                    }
                }
                for c in &mut s.conversions {
                    if matches!(
                        e.pending_entitlement,
                        CbPendingCorporateEntitlementV10::ContractualPendingOwnersIncluded
                    ) {
                        c.shares_entitled = c.shares_entitled.times(&ratio)?;
                        c.election_strike_fen = ExactRatio::new(
                            inst_mul(c.election_strike_fen, ratio.denominator)?,
                            ratio.numerator,
                        )?
                        .floor()?;
                        if c.shares_entitled.denominator != 1 {
                            let p = e.fractional_share_cash_price_fen.ok_or_else(|| {
                                invalid("pending fractional title requires explicit cash-in-lieu")
                            })?;
                            let q = c.shares_entitled.clone();
                            fraction_claims.push((
                                CbClaimOwnerV10::Holder(c.owner.clone()),
                                ExactRatio::new(q.numerator % q.denominator, q.denominator)?
                                    .times(&ExactRatio::integer(p))?
                                    .floor()?,
                                c.cohort_id.clone(),
                            ));
                            c.shares_entitled = ExactRatio::integer(q.floor()?);
                        }
                    }
                }
                let outside = ratio.times(&ExactRatio::integer(u128::from(
                    s.issuer.external_registered_shares,
                )))?;
                if outside.denominator != 1 {
                    let p = e
                        .fractional_share_cash_price_fen
                        .ok_or_else(|| invalid("outside fractional title requires cash-in-lieu"))?;
                    fraction_claims.push((
                        CbClaimOwnerV10::PassiveOutside,
                        ExactRatio::new(
                            outside.numerator % outside.denominator,
                            outside.denominator,
                        )?
                        .times(&ExactRatio::integer(p))?
                        .floor()?,
                        "outside".into(),
                    ));
                }
                s.issuer.external_registered_shares = u64::try_from(outside.floor()?)
                    .map_err(|_| invalid("outside split overflow"))?;
                let issued = ratio
                    .times(&ExactRatio::integer(u128::from(
                        s.issuer.issued_conversion_shares,
                    )))?
                    .floor()?;
                s.issuer.issued_conversion_shares =
                    u64::try_from(issued).map_err(|_| invalid("issued split overflow"))?;
                let total = cb10_title(s)?.whole()?;
                s.issuer.original_equity_shares = total
                    .checked_sub(s.issuer.issued_conversion_shares)
                    .ok_or_else(|| invalid("split issuer basis inconsistent"))?;
                for (owner, cash, id) in fraction_claims {
                    cb10_claim(
                        s,
                        format!("fraction:{}:{id}", e.source_id),
                        owner,
                        CbCashClaimKindV10::FractionalShare,
                        &e.effective_at,
                        &e.cash_payment_at,
                        cash,
                    )?;
                }
            }
            for h in &mut s.holders {
                for l in &mut h.loans {
                    let rule = config
                        .loan_corporate_rules
                        .iter()
                        .find(|r| r.event_id == e.source_id && r.lender_source == l.lender_source)
                        .ok_or_else(|| {
                            invalid("live loan corporate action requires source-specific rule")
                        })?;
                    match &rule.settlement {
                        CbLoanCorporateSettlementV10::AdjustStockObligation => {
                            let old = l.shares_due.clone();
                            l.shares_due = l.shares_due.times(&ratio)?;
                            *loan_transform = loan_transform.minus(&old)?.plus(&l.shares_due)?;
                        }
                        CbLoanCorporateSettlementV10::Recall { deadline } => {
                            if *deadline < l.earliest_return_date || *deadline < at.date {
                                return Err(invalid("invalid corporate recall"));
                            }
                            l.recall_deadline = Some(*deadline);
                        }
                        CbLoanCorporateSettlementV10::CashCompensation { .. }
                        | CbLoanCorporateSettlementV10::DeliverRights { .. } => {}
                    }
                }
            }
            if let CorporateAction::PartialRedemption { fraction, .. } = e.action {
                let paid = ExactRatio::integer(s.issuer.principal_per_live_bond_fen)
                    .times(&inst_decimal(fraction)?)?
                    .floor()?;
                s.issuer.principal_per_live_bond_fen =
                    inst_sub(s.issuer.principal_per_live_bond_fen, paid)?;
                let owners = s
                    .holders
                    .iter()
                    .map(|h| (CbClaimOwnerV10::Holder(h.block_id.clone()), h.active_bonds))
                    .chain(std::iter::once((
                        CbClaimOwnerV10::PassiveOutside,
                        s.issuer.external_bonds,
                    )))
                    .collect::<Vec<_>>();
                for (owner, q) in owners {
                    cb10_claim(
                        s,
                        format!("capital:{}:{owner:?}", e.source_id),
                        owner,
                        CbCashClaimKindV10::CapitalRepayment,
                        &e.effective_at,
                        &e.cash_payment_at,
                        lending_cash(q, paid)?,
                    )?;
                }
            }
            let price = ExactRatio::integer(s.issuer.conversion_price_fen);
            let (cash, bonus, rights, subscription) = match e.action {
                CorporateAction::Dividend {
                    amount_per_share, ..
                } => (amount_per_share, 0.0, 0.0, 0.0),
                CorporateAction::EquityDistribution {
                    cash_dividend_per_share,
                    bonus_share_rate,
                    new_share_rate,
                    new_share_price,
                    ..
                } => (
                    cash_dividend_per_share,
                    bonus_share_rate,
                    new_share_rate,
                    new_share_price,
                ),
                CorporateAction::RightsIssue {
                    rights_ratio,
                    subscription_price,
                    ..
                } => (0.0, 0.0, rights_ratio, subscription_price),
                CorporateAction::AdditionalIssue {
                    additional_ratio,
                    issue_price,
                    ..
                } => (0.0, 0.0, additional_ratio, issue_price),
                _ => (0.0, 0.0, 0.0, 0.0),
            };
            let adjusted = match e.action {
                CorporateAction::BonusOrSplit { .. } | CorporateAction::CapitalReduction { .. } => {
                    price.times(&ExactRatio::new(ratio.denominator, ratio.numerator)?)?
                }
                CorporateAction::DownwardReset { new_price, .. } => {
                    inst_decimal(new_price)?.times(&ExactRatio::integer(100))?
                }
                _ => {
                    let numerator = price
                        .plus(
                            &inst_decimal(rights)?
                                .times(&inst_decimal(subscription)?)?
                                .times(&ExactRatio::integer(100))?,
                        )?
                        .minus(&inst_decimal(cash)?.times(&ExactRatio::integer(100))?)?;
                    let denominator = ExactRatio::integer(1)
                        .plus(&inst_decimal(bonus)?)?
                        .plus(&inst_decimal(rights)?)?;
                    numerator.times(&ExactRatio::new(
                        denominator.denominator,
                        denominator.numerator,
                    )?)?
                }
            };
            let scale = 10u128
                .checked_pow(u32::from(
                    contract.spec.spec.conversion_settlement.price_decimals,
                ))
                .ok_or_else(|| invalid("corporate tick scale overflow"))?;
            let ticks = adjusted.times(&ExactRatio::new(scale, 100)?)?;
            let rounded = inst_add(
                ticks.floor()?,
                u128::from(
                    ticks.numerator % ticks.denominator
                        >= ticks.denominator / 2 + ticks.denominator % 2,
                ),
            )?;
            let projected = ExactRatio::new(inst_mul(rounded, 100)?, scale)?;
            if projected.denominator != 1 || projected.numerator == 0 {
                return Err(invalid("nonpositive/sub-fen corporate strike"));
            }
            s.issuer.conversion_price_fen = projected.numerator;
            for (h, p) in s.legal.histories.iter_mut().zip([
                config.legal.adjustment_history_policy.call,
                config.legal.adjustment_history_policy.reset,
                config.legal.adjustment_history_policy.put,
            ]) {
                restart_cb_clause_history(h, p, false);
            }
            s.legal.processed_event_ids.push(effective);
        }
    }
    cb10_register(s, at)?;
    cb10_pay(s, at, log)
}

#[allow(clippy::too_many_arguments)]
fn cb10_trade(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    contract: &ResolvedConvertibleBond,
    node: &mut CbInstitutionalLendingNode,
    block: &str,
    a: &CbInstitutionalLendingAction,
    repay: Fen,
    log: &mut Vec<InstitutionalCashTransfer>,
    borrowed: &mut u64,
    returned: &mut u64,
) -> Result<(), CbPricingError> {
    let at = cb10_at(node.date, 1);
    let t = &config.lending;
    if s.legal
        .call_notice
        .as_ref()
        .is_some_and(|c| node.date > c.dates.last_trade)
        && (a.buy_cb_bonds > 0 || a.sell_cb_bonds > 0)
    {
        return Err(inst_action("CB trading has ended under the call notice"));
    }
    if a.holder_convert_bonds != 0
        || a.holder_put_bonds != 0
        || a.vote_for_reset
        || a.board != CbLendingBoardAction::Hold
    {
        return Err(invalid("trade embeds an exercise/vote/board action"));
    }
    let h = s
        .holders
        .iter_mut()
        .find(|h| h.block_id == block)
        .ok_or_else(|| invalid("unknown holder block"))?;
    if lending_shares(a.buy_stock_shares, a.return_shares_by_buy)? > node.session_ask_depth_shares
        || lending_shares(a.sell_owned_shares, a.short_sell_new_shares)?
            > node.session_bid_depth_shares
        || lending_shares(a.buy_cb_bonds, a.sell_cb_bonds)? > node.cb_depth_bonds
        || [
            a.buy_stock_shares,
            a.sell_owned_shares,
            a.short_sell_new_shares,
        ]
        .iter()
        .any(|q| *q % t.lot_size_shares != 0)
    {
        return Err(inst_action("shared depth/lot exhausted"));
    }
    if (node.stock_trading_halted
        && (a.buy_stock_shares > 0
            || a.return_shares_by_buy > 0
            || a.sell_owned_shares > 0
            || a.short_sell_new_shares > 0))
        || (node.limit_up && (a.buy_stock_shares > 0 || a.return_shares_by_buy > 0))
        || (node.limit_down && (a.sell_owned_shares > 0 || a.short_sell_new_shares > 0))
        || ((node.cb_trading_halted || contract.spec.spec.transfer_restrictions.restricted)
            && (a.buy_cb_bonds > 0 || a.sell_cb_bonds > 0))
    {
        return Err(inst_action("halted/restricted trading"));
    }
    if a.buy_cb_bonds > s.issuer.external_bonds
        || a.sell_cb_bonds > lending_shares(h.active_bonds, a.buy_cb_bonds)?
    {
        return Err(inst_action("shared outside CB inventory exhausted"));
    }
    let outside = || InstitutionalCashParty::External("exchange counterparties".into());
    cb10_spend(
        h,
        lending_cash(a.buy_cb_bonds, node.cb_ask_fen)?,
        false,
        &at,
        log,
        outside(),
        "CB purchase",
    )?;
    h.active_bonds = lending_shares(h.active_bonds, a.buy_cb_bonds)? - a.sell_cb_bonds;
    s.issuer.external_bonds =
        lending_shares(s.issuer.external_bonds - a.buy_cb_bonds, a.sell_cb_bonds)?;
    let sale = lending_cash(a.sell_cb_bonds, node.cb_bid_fen)?;
    h.cash.free_cash_fen = inst_add(h.cash.free_cash_fen, sale)?;
    cb10_transfer(log, "CB sale", &at, outside(), cb10_party(block), sale);
    if a.buy_stock_shares > s.issuer.external_registered_shares {
        return Err(inst_action("outside physical register exhausted"));
    }
    cb10_spend(
        h,
        lending_cash(a.buy_stock_shares, node.stock_ask_fen)?,
        false,
        &at,
        log,
        outside(),
        "stock purchase",
    )?;
    if a.buy_stock_shares > 0 {
        let next = contract.calendar.advance_business_days(node.date, 1)?;
        h.registered_lots.push(CbRegisteredShareLotV10 {
            lot_id: format!(
                "buy:{}:{}:{}",
                node.date.days(),
                a.action_id,
                h.registered_lots.len()
            ),
            shares: a.buy_stock_shares,
            registered_at: at.clone(),
            sale_eligible_date: next,
            return_eligible_date: next,
        });
        s.issuer.external_registered_shares -= a.buy_stock_shares;
    }
    cb10_remove_stock(h, a.sell_owned_shares, node.date, false)?;
    s.issuer.external_registered_shares =
        lending_shares(s.issuer.external_registered_shares, a.sell_owned_shares)?;
    let sale = lending_cash(a.sell_owned_shares, node.stock_bid_fen)?;
    h.cash.free_cash_fen = inst_add(h.cash.free_cash_fen, sale)?;
    cb10_transfer(log, "stock sale", &at, outside(), cb10_party(block), sale);
    if a.short_sell_new_shares > 0 {
        let o = node
            .borrow_offers
            .iter_mut()
            .find(|o| Some(&o.offer_id) == a.borrow_offer_id.as_ref())
            .ok_or_else(|| inst_action("missing borrow offer"))?;
        let q = a.short_sell_new_shares;
        if q > o.available_shares
            || q > node.session_locate_supply_shares
            || (t.csf_paused && o.lender_source == CbLenderSource::CsfTransfer)
        {
            return Err(inst_action("shared locate/offer exhausted or paused"));
        }
        let next = contract.calendar.advance_business_days(node.date, 1)?;
        if o.maturity_date < next {
            return Err(invalid("borrow offer expires before T+1"));
        }
        let margin = lending_ratio(
            lending_cash(q, node.stock_ask_fen)?,
            t.initial_short_margin_ratio,
        )?;
        cb10_spend(
            h,
            margin,
            false,
            &at,
            log,
            cb10_party(block),
            "segregate margin",
        )?;
        h.cash.margin_collateral_fen = inst_add(h.cash.margin_collateral_fen, margin)?;
        let proceeds = lending_cash(q, node.stock_bid_fen)?;
        h.cash.restricted_short_proceeds_fen =
            inst_add(h.cash.restricted_short_proceeds_fen, proceeds)?;
        cb10_transfer(
            log,
            "short sale",
            &at,
            outside(),
            cb10_party(block),
            proceeds,
        );
        h.loans.push(CbStockLoanV10 {
            lot_id: format!(
                "{}:{}:{}:{}",
                o.offer_id,
                block,
                node.date.days(),
                h.loans.len()
            ),
            lender_source: o.lender_source,
            shares_due: ExactRatio::integer(u128::from(q)),
            open_date: node.date,
            earliest_return_date: next,
            maturity_date: o.maturity_date,
            recall_deadline: None,
            annual_fee_bps: o.annual_fee_bps,
            restricted_proceeds_fen: proceeds,
            margin_collateral_fen: margin,
        });
        o.available_shares -= q;
        node.session_locate_supply_shares -= q;
        *borrowed = lending_shares(*borrowed, q)?;
    }
    cb10_remove_stock(h, a.return_shares_from_inventory, node.date, true)?;
    s.issuer.external_registered_shares = lending_shares(
        s.issuer.external_registered_shares,
        a.return_shares_from_inventory,
    )?;
    cb10_spend(
        h,
        lending_cash(a.return_shares_by_buy, node.stock_ask_fen)?,
        true,
        &at,
        log,
        outside(),
        "loan cover",
    )?;
    let q = lending_shares(a.return_shares_by_buy, a.return_shares_from_inventory)?;
    cb10_return(h, q, node.date, false)?;
    *returned = lending_shares(*returned, q)?;
    if repay > h.cash.credit_facility_drawn_fen || repay > h.cash.free_cash_fen {
        return Err(inst_action("credit repayment exceeds cash/debt"));
    }
    h.cash.free_cash_fen -= repay;
    h.cash.credit_facility_drawn_fen -= repay;
    cb10_transfer(
        log,
        "credit repayment",
        &at,
        cb10_party(block),
        InstitutionalCashParty::External("credit facility".into()),
        repay,
    );
    node.session_ask_depth_shares -= lending_shares(a.buy_stock_shares, a.return_shares_by_buy)?;
    node.session_bid_depth_shares -= lending_shares(a.sell_owned_shares, a.short_sell_new_shares)?;
    node.cb_depth_bonds -= lending_shares(a.buy_cb_bonds, a.sell_cb_bonds)?;
    Ok(())
}
fn cb10_exercise(
    s: &mut CbMultiBlockLendingState,
    cfg: &CbMultiBlockLendingGameConfig,
    c: &ResolvedConvertibleBond,
    n: &CbInstitutionalLendingNode,
    id: &str,
    convert: u64,
    put: u64,
) -> Result<(), CbPricingError> {
    if convert > 0 && put > 0 {
        if matches!(
            cfg.legal.application_order,
            CbSameDayApplicationOrderV10::TradePutConvert
        ) {
            cb10_exercise(s, cfg, c, n, id, 0, put)?;
            cb10_exercise(s, cfg, c, n, id, convert, 0)?;
        } else {
            cb10_exercise(s, cfg, c, n, id, convert, 0)?;
            cb10_exercise(s, cfg, c, n, id, 0, put)?;
        }
        return Ok(());
    }
    let at = cb10_at(n.date, 2);
    let index = s
        .holders
        .iter()
        .position(|h| h.block_id == id)
        .ok_or_else(|| invalid("unknown exercise owner"))?;
    if lending_shares(convert, put)? > s.holders[index].active_bonds || s.issuer.defaulted {
        return Err(inst_action("exercise exceeds live principal"));
    }
    let owner = CbClaimOwnerV10::Holder(id.into());
    if convert > 0 {
        if n.conversion_suspended
            || n.date < cfg.legal.conversion_eligible_from
            || s.legal
                .call_notice
                .as_ref()
                .is_some_and(|x| n.date > x.dates.last_conversion)
            || (!c.conversion_is_available(n.date)
                && !(s
                    .legal
                    .call_notice
                    .as_ref()
                    .is_some_and(|x| x.dates.last_conversion == n.date)))
            || u128::from(convert) < {
                let min = inst_decimal(
                    c.spec
                        .spec
                        .conversion
                        .minimum_units
                        .max(c.spec.spec.conversion_settlement.minimum_units),
                )?;
                min.numerator.div_ceil(min.denominator)
            }
        {
            return Err(inst_action("conversion not available"));
        }
        let principal = lending_cash(convert, s.issuer.principal_per_live_bond_fen)?;
        let price = s.issuer.conversion_price_fen;
        let q = u64::try_from(principal / price).map_err(|_| invalid("conversion overflow"))?;
        let r = if c.spec.spec.conversion.fractional_cash_in_lieu {
            principal % price
        } else {
            0
        };
        let delivery = c.calendar.advance_business_days(
            n.date,
            cfg.lending
                .conversion_settlement_lag_days
                .max(c.effective_conversion_settlement_lag()?),
        )?;
        let registered = cb10_at(delivery, 3);
        let eligible = if delivery == n.date {
            c.calendar.advance_business_days(delivery, 1)?
        } else {
            delivery
        }
        .max(cfg.legal.converted_stock_transferable_from);
        let cohort = format!(
            "conversion:{id}:{}:{}",
            n.date.days(),
            s.issuer.retired_bonds
        );
        let claim = format!("{cohort}:remainder");
        let accrued = if c.spec.spec.conversion.accrued_interest
            || c.spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
        {
            cb10_accrued(c, s, &owner, convert, n.date)?
        } else {
            0
        };
        cb10_claim(
            s,
            claim.clone(),
            owner.clone(),
            CbCashClaimKindV10::ConversionRemainder,
            &at,
            &registered,
            r,
        )?;
        cb10_claim(
            s,
            format!("{cohort}:accrued"),
            owner.clone(),
            CbCashClaimKindV10::ConversionAccrued,
            &at,
            &registered,
            accrued,
        )?;
        s.holders[index].active_bonds -= convert;
        s.issuer.retired_bonds = lending_shares(s.issuer.retired_bonds, convert)?;
        s.issuer.issued_conversion_shares = lending_shares(s.issuer.issued_conversion_shares, q)?;
        s.conversions.push(CbConversionCohortV10 {
            cohort_id: cohort,
            owner: id.into(),
            elected_at: at.clone(),
            retired_bonds: convert,
            election_principal_fen: principal,
            election_strike_fen: price,
            shares_entitled: ExactRatio::integer(u128::from(q)),
            registered_at: registered,
            sale_eligible_date: eligible,
            return_eligible_date: eligible,
            cash_claim_ids: vec![claim],
        });
    }
    if put > 0 {
        let p = c
            .spec
            .spec
            .holder_puts
            .iter()
            .find(|p| n.date >= p.start_date && n.date <= p.end_date)
            .ok_or_else(|| inst_action("no put clause"))?;
        if !n.put_eligible
            || matches!(
                s.holders[index].annual_put,
                AnnualPutState::Used | AnnualPutState::Forfeited
            )
            || (s.legal.call_notice.is_some() && !put_precedes_call(c))
        {
            return Err(inst_action("put unavailable or lower priority"));
        }
        if !cfg.legal.put_declaration_windows.is_empty()
            && !cfg
                .legal
                .put_declaration_windows
                .iter()
                .any(|(_, a, b)| *a <= n.date && n.date <= *b)
        {
            return Err(inst_action("outside declaration window"));
        }
        let amount = inst_add(
            cb10_cash_per_units(put, p.price)?,
            if p.clean_price {
                cb10_accrued(c, s, &owner, put, n.date)?
            } else {
                0
            },
        )?;
        let payment = cb10_at(c.calendar.advance_business_days(n.date, p.notice_days)?, 3);
        cb10_claim(
            s,
            format!("put:{id}:{}", n.date.days()),
            owner,
            CbCashClaimKindV10::Put,
            &at,
            &payment,
            amount,
        )?;
        s.holders[index].active_bonds -= put;
        s.issuer.retired_bonds = lending_shares(s.issuer.retired_bonds, put)?;
        s.holders[index].annual_put = AnnualPutState::Used;
    }
    Ok(())
}
fn cb10_board(
    s: &mut CbMultiBlockLendingState,
    cfg: &CbMultiBlockLendingGameConfig,
    c: &ResolvedConvertibleBond,
    n: &CbInstitutionalLendingNode,
    a: &CbInstitutionalBoardAction,
) -> Result<(), CbPricingError> {
    if s.issuer.defaulted && *a != CbInstitutionalBoardAction::Continue {
        return Err(inst_action("default precedes board elections"));
    }
    let at = cb10_at(n.date, 3);
    match a {
        CbInstitutionalBoardAction::Continue => {}
        CbInstitutionalBoardAction::AnnounceCall { schedule_index } => {
            let dates = cfg
                .legal
                .call_notice_schedules
                .get(*schedule_index)
                .ok_or_else(|| invalid("call schedule index"))?;
            let call = c
                .spec
                .spec
                .issuer_calls
                .iter()
                .find(|x| x.start_date <= n.date && n.date <= x.end_date)
                .ok_or_else(|| inst_action("no active call"))?;
            let maturity = lending_maturity(c)?.0;
            if !n.call_eligible
                || s.legal.noncall_through.is_some_and(|d| n.date <= d)
                || s.legal.call_notice.is_some()
                || dates.dates.announcement != n.date
                || dates.dates.last_trade < n.date
                || dates.dates.last_conversion < dates.dates.last_trade
                || dates.dates.registration < dates.dates.last_conversion
                || dates.redemption_date < dates.dates.registration
                || dates.dates.payment < dates.redemption_date
                || dates.dates.payment > maturity
                || dates.dates.payment
                    < c.calendar.advance_business_days(n.date, call.notice_days)?
                || call.hard_protection_until.is_some_and(|d| n.date < d)
            {
                return Err(inst_action("unlawful call notice schedule"));
            }
            s.legal.call_notice = Some(dates.clone());
            s.legal.call_cash_per_bond_fen = Some(cb10_cash_per_units(1, call.price)?);
            s.legal.call_decision_due = false;
            if cfg.lending.call_triggers_lender_recall {
                let d = c
                    .calendar
                    .advance_business_days(n.date, cfg.lending.recall_notice_sessions)?;
                for h in &mut s.holders {
                    for l in &mut h.loans {
                        l.recall_deadline = Some(
                            l.recall_deadline
                                .map_or(d.max(l.earliest_return_date), |old| {
                                    old.min(d.max(l.earliest_return_date))
                                }),
                        );
                    }
                }
            }
        }
        CbInstitutionalBoardAction::DeclineCall { through } => {
            if *through < n.date || !n.call_eligible {
                return Err(inst_action("unlawful call refusal"));
            }
            s.legal.noncall_through = Some(*through);
            s.legal.call_decision_due = false;
        }
        CbInstitutionalBoardAction::DeclineReset {
            next_observation,
            through,
        } => {
            if *next_observation <= n.date || through.is_some_and(|d| d < n.date) {
                return Err(inst_action("unlawful reset refusal"));
            }
            s.legal.nonreset_through = *through;
            s.legal.reset_decision_due = false;
        }
        CbInstitutionalBoardAction::ProposeFixedReset {
            meeting,
            strike_ticks,
        } => {
            if !n.reset_eligible
                || s.legal.pending_meeting.is_some()
                || s.legal.nonreset_through.is_some_and(|d| n.date <= d)
                || matches!(
                    cfg.legal.issuance_regime,
                    CbIssuanceRegime::OrdinaryListedTargeted
                )
                || matches!(cfg.legal.issuance_regime,CbIssuanceRegime::RestructuringException{reset_eligible_from} if n.date<reset_eligible_from)
            {
                return Err(inst_action("reset ineligible"));
            }
            let sched = cfg
                .legal
                .reset_meeting_schedules
                .iter()
                .find(|x| x.proposal_date == n.date && x.meeting_at.date == *meeting)
                .ok_or_else(|| invalid("missing reset meeting schedule"))?;
            if sched.record_at < at
                || sched.recusal_at < at
                || sched.meeting_at < sched.record_at
                || sched.meeting_at < sched.recusal_at
            {
                return Err(invalid(
                    "meeting requires explicit future record/recusal snapshots",
                ));
            }
            let ticks = 10u128
                .checked_pow(u32::from(c.spec.spec.conversion_settlement.price_decimals))
                .ok_or_else(|| invalid("strike tick overflow"))?;
            let price = ExactRatio::new(inst_mul(u128::from(*strike_ticks), 100)?, ticks)?;
            if price.denominator != 1 {
                return Err(invalid("sub-fen strikes not representable"));
            }
            if price.numerator < cfg.lending.reset_floor_fen
                || price.numerator >= s.issuer.conversion_price_fen
            {
                return Err(inst_action("reset violates floor/downward restriction"));
            }
            s.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
                meeting_id: format!("meeting:{}", meeting.days()),
                recusal_at: sched.recusal_at.clone(),
                record_at: sched.record_at.clone(),
                meeting_at: sched.meeting_at.clone(),
                proposal_price_fen: price.numerator,
                eligible_votes: BTreeMap::new(),
                outside_attending: n.other_attending_shares,
                outside_yes: n.other_yes_shares,
                ballots: BTreeMap::new(),
            });
            s.legal.reset_decision_due = false;
        }
    }
    Ok(())
}
fn cb10_meeting_snapshot(
    s: &mut CbMultiBlockLendingState,
    at: &InstitutionalInstant,
    recuse: bool,
) -> Result<(), CbPricingError> {
    if let Some(m) = &mut s.legal.pending_meeting {
        let record = format!("meeting-record:{}", m.meeting_id);
        let recusal = format!("meeting-recusal:{}", m.meeting_id);
        if m.record_at <= *at && !s.legal.processed_event_ids.contains(&record) {
            for h in &s.holders {
                if !m.eligible_votes.contains_key(&h.block_id) {
                    let units = h
                        .registered_lots
                        .iter()
                        .filter(|l| l.registered_at <= m.record_at)
                        .try_fold(0, |a, l| lending_shares(a, l.shares))?;
                    m.eligible_votes.insert(h.block_id.clone(), units);
                    if h.active_bonds > 0 {
                        s.legal.processed_event_ids.push(format!(
                            "record-cb:{}:{}:{}:{}:{}",
                            m.meeting_id.len(),
                            m.meeting_id,
                            h.block_id.len(),
                            h.block_id,
                            h.active_bonds
                        ));
                    }
                }
            }
            s.legal.processed_event_ids.push(record);
        }
        if m.recusal_at <= *at && !s.legal.processed_event_ids.contains(&recusal) {
            if recuse {
                let prefix = format!("record-cb:{}:{}:", m.meeting_id.len(), m.meeting_id);
                let tags = s
                    .legal
                    .processed_event_ids
                    .iter()
                    .filter(|tag| tag.starts_with(&prefix))
                    .cloned()
                    .collect::<Vec<_>>();
                for tag in tags {
                    // record-cb:<mlen>:<meeting>:<blen>:<block>:<units>
                    if let Some(rest) = tag.strip_prefix(&prefix)
                        && let Some((blen_s, rest)) = rest.split_once(':')
                        && let Ok(blen) = blen_s.parse::<usize>()
                        && let Some(block) = rest.get(..blen)
                        && rest.get(blen..).is_some_and(|r| r.starts_with(':'))
                    {
                        m.eligible_votes.insert(block.to_string(), 0);
                    }
                }
            }
            s.legal.processed_event_ids.push(recusal);
        }
    }
    Ok(())
}
fn cb10_coupons(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    contract: &ResolvedConvertibleBond,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    if !s.issuer.defaulted {
        for (i, coupon) in contract.coupons.iter().enumerate() {
            let record = config
                .coupon_records
                .iter()
                .find(|r| r.coupon_index == i)
                .map_or(cb10_at(coupon.payment_date, 0), |r| r.record_at.clone());
            let key = format!("coupon-record:{i}");
            if record.date < at.date
                && coupon.payment_date >= at.date
                && !s.legal.processed_event_ids.contains(&key)
            {
                return Err(invalid("past coupon record requires seeded claim"));
            }
            if record <= *at && !s.legal.processed_event_ids.contains(&key) {
                let owners = s
                    .holders
                    .iter()
                    .map(|h| (CbClaimOwnerV10::Holder(h.block_id.clone()), h.active_bonds))
                    .chain(std::iter::once((
                        CbClaimOwnerV10::PassiveOutside,
                        s.issuer.external_bonds,
                    )))
                    .collect::<Vec<_>>();
                for (owner, q) in owners {
                    cb10_claim(
                        s,
                        format!("coupon:{i}:{owner:?}"),
                        owner,
                        CbCashClaimKindV10::Coupon { coupon_index: i },
                        &record,
                        &cb10_at(coupon.payment_date, 0),
                        lending_resolved_cash(q, coupon.amount.unwrap_or(0.0))?,
                    )?;
                }
                s.legal.processed_event_ids.push(key);
            }
        }
    }
    Ok(())
}
fn cb10_phases(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    contract: &ResolvedConvertibleBond,
    through: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
    loans: &mut ExactRatio,
) -> Result<(), CbPricingError> {
    let mut times = vec![through.clone()];
    for e in &config.corporate_actions {
        times.extend([
            e.record_at.clone(),
            e.effective_at.clone(),
            e.cash_payment_at.clone(),
            e.stock_registration_at.clone(),
        ]);
    }
    times.extend(config.coupon_records.iter().map(|r| r.record_at.clone()));
    times.extend(s.conversions.iter().map(|c| c.registered_at.clone()));
    times.extend(s.cash_claims.iter().map(|c| c.payment_at.clone()));
    if let Some(m) = &s.legal.pending_meeting {
        times.extend([m.record_at.clone(), m.recusal_at.clone()]);
    }
    times.retain(|x| x.date == through.date && x <= through);
    times.sort();
    times.dedup();
    for at in times {
        cb10_register(s, &at)?;
        if !s.issuer.defaulted {
            cb10_corporate(s, config, contract, &at, log, loans)?;
            cb10_coupons(s, config, contract, &at)?;
        }
        cb10_meeting_snapshot(s, &at, config.lending.recuse_bondholders)?;
        cb10_pay(s, &at, log)?;
    }
    Ok(())
}
fn cb10_cover_and_margin(
    s: &mut CbMultiBlockLendingState,
    config: &CbMultiBlockLendingGameConfig,
    execution: &mut CbInstitutionalLendingNode,
    log: &mut Vec<InstitutionalCashTransfer>,
    returned: &mut u64,
) -> Result<(), CbPricingError> {
    let date = execution.date;
    let end = cb10_at(date, 2);
    // Mandatory covers share the remaining executable ask book, never future depth.
    for h in &mut s.holders {
        let overdue = h
            .loans
            .iter()
            .filter(|l| {
                l.recall_deadline
                    .map_or(l.maturity_date, |d| d.min(l.maturity_date))
                    <= date
            })
            .try_fold(0, |a, l| lending_shares(a, l.shares_due.whole()?))?;
        if overdue > 0 {
            let available = inst_add(
                inst_add(h.cash.free_cash_fen, h.cash.restricted_short_proceeds_fen)?,
                h.cash.credit_facility_limit_fen - h.cash.credit_facility_drawn_fen,
            )?;
            let price = inst_add(
                execution.stock_ask_fen,
                ExactRatio::new(
                    inst_mul(
                        execution.stock_ask_fen,
                        u128::from(config.lending.forced_buyin_penalty_bps),
                    )?,
                    10_000,
                )?
                .floor()?,
            )?;
            let q = if execution.stock_trading_halted || execution.limit_up {
                0
            } else {
                overdue
                    .min(execution.session_ask_depth_shares)
                    .min(if price == 0 {
                        u64::MAX
                    } else {
                        u64::try_from(
                            available
                                .checked_div(price)
                                .unwrap_or(0)
                                .min(u128::from(u64::MAX)),
                        )
                        .map_err(|_| invalid("cover overflow"))?
                    })
            };
            cb10_spend(
                h,
                lending_cash(q, price)?,
                true,
                &cb10_at(date, 3),
                log,
                InstitutionalCashParty::External("mandatory buy-in".into()),
                "mandatory cover",
            )?;
            cb10_return(h, q, date, true)?;
            *returned = lending_shares(*returned, q)?;
            execution.session_ask_depth_shares -= q;
        }
        let debt = h
            .loans
            .iter()
            .try_fold(ExactRatio::integer(0), |a, l| a.plus(&l.shares_due))?
            .times(&ExactRatio::integer(execution.stock_ask_fen))?
            .floor()?;
        let margin = lending_ratio(debt, config.lending.maintenance_margin_ratio)?;
        let extra = margin.saturating_sub(h.cash.margin_collateral_fen);
        if extra > 0 {
            cb10_spend(
                h,
                extra,
                false,
                &end,
                log,
                cb10_party(&h.block_id),
                "maintenance margin",
            )?;
            h.cash.margin_collateral_fen = inst_add(h.cash.margin_collateral_fen, extra)?;
            h.loans[0].margin_collateral_fen = inst_add(h.loans[0].margin_collateral_fen, extra)?;
        }
    }
    Ok(())
}

/// A whole exchange session: phase 0 records/payments, 1 trades, 2 exercises,
/// 3 close/governance, then dated registry settlement. Stage order is explicit.
pub fn advance_cb_multi_block_lending_state(
    contract: &ResolvedConvertibleBond,
    config: &CbMultiBlockLendingGameConfig,
    input: &CbMultiBlockLendingState,
    node: &CbMultiBlockLendingNode,
    ordered_actions: &[CbMultiBlockLendingAction],
) -> Result<CbMultiBlockLendingTransition, CbPricingError> {
    lending_nominal_ratio(contract)?;
    cb10_validate(input)?;
    let downward_reset_active = !contract.spec.spec.resets.is_empty()
        || input.legal.pending_meeting.is_some()
        || !config.legal.reset_meeting_schedules.is_empty()
        || ordered_actions.iter().any(|a| {
            matches!(
                a,
                CbMultiBlockLendingAction::Board(
                    CbInstitutionalBoardAction::ProposeFixedReset { .. }
                )
            )
        });
    if downward_reset_active
        && !config.lending.recuse_bondholders
        && (input.issuer.external_bonds > 0 || input.holders.iter().any(|h| h.active_bonds > 0))
    {
        return Err(invalid(
            "downward reset requires mandatory record-date CB-holder recusal",
        ));
    }
    let date = node.execution.date;
    if !input.issuer.defaulted
        && date > lending_maturity(contract)?.0
        && (input.issuer.external_bonds > 0
            || input.holders.iter().any(|h| h.active_bonds > 0)
            || input.cash_claims.iter().any(|c| {
                c.amount_fen > 0
                    && c.payment_at.date < date
                    && matches!(
                        c.kind,
                        CbCashClaimKindV10::Maturity
                            | CbCashClaimKindV10::Call
                            | CbCashClaimKindV10::Put
                    )
            }))
    {
        return Err(invalid("live unpaid principal past resolved maturity"));
    }
    let end = cb10_at(date, u16::MAX);
    let open = cb10_at(date, 0);
    if !contract.calendar.is_business_day(date)?
        || input.last_processed.as_ref().is_some_and(|d| *d >= open)
        || input.last_exchange_session.is_some_and(|d| d >= date)
        || config.lending.recall_notice_sessions == 0
        || config.lending.lot_size_shares == 0
        || node.execution.stock_bid_fen > node.execution.stock_ask_fen
        || node.execution.cb_bid_fen > node.execution.cb_ask_fen
        || node.execution.other_yes_shares > node.execution.other_attending_shares
    {
        return Err(invalid("invalid multi-block session/quotes"));
    }
    if contract.spec.spec.issuer_calls.len() > 1
        || contract.spec.spec.holder_puts.len() > 1
        || contract.spec.spec.resets.len() > 1
    {
        return Err(CbPricingError::UnsupportedClause(
            "multi-block histories admit one rule per clause class".into(),
        ));
    }
    if !matches!(
        contract.spec.spec.instrument_class,
        InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
    ) {
        return Err(invalid("multi-block kernel requires issuer-converting CB"));
    }
    if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
        || !contract
            .spec
            .spec
            .default_terms
            .policy
            .deterministic_supported()
        || contract.spec.spec.make_whole.is_some()
    {
        return Err(CbPricingError::UnsupportedClause(
            "multi-block ledger requires unsecured deterministic cash recovery without make-whole"
                .into(),
        ));
    }
    for event in &contract.event_book.events {
        if event.date >= date
            && matches!(event.kind, EventKind::CorporateAction(_))
            && !config
                .corporate_actions
                .iter()
                .any(|e| e.source_id == event.source_id)
        {
            return Err(invalid(
                "contractual corporate action lacks an ownership/payment schedule",
            ));
        }
    }
    inst_unique(
        config
            .corporate_actions
            .iter()
            .map(|e| e.source_id.as_str()),
    )?;
    inst_unique(
        node.execution
            .borrow_offers
            .iter()
            .map(|o| o.offer_id.as_str()),
    )?;
    for (i, e) in config.corporate_actions.iter().enumerate() {
        e.action.validate()?;
        if e.action.date() != e.effective_at.date
            || contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .any(|a| a.source_id() == e.source_id && *a != e.action)
            || config.corporate_actions[..i]
                .iter()
                .any(|a| a.action.conflicts_on_same_date(&e.action))
        {
            return Err(invalid("conflicting corporate schedule payload/date"));
        }
    }
    for e in &config.corporate_actions {
        if e.source_id != e.action.source_id()
            || e.record_at > e.effective_at
            || e.cash_payment_at < e.record_at
            || e.stock_registration_at < e.record_at
        {
            return Err(invalid("invalid corporate schedule"));
        }
        if e.record_at.date < date
            && !input
                .legal
                .processed_event_ids
                .contains(&format!("record:{}", e.source_id))
        {
            return Err(invalid(
                "past corporate record requires a seeded entitlement",
            ));
        }
    }
    if let Some(call) = &input.legal.call_notice
        && (call.dates.payment > lending_maturity(contract)?.0
            || call.dates.payment < call.redemption_date
            || call.redemption_date < call.dates.registration
            || call.dates.registration < call.dates.last_conversion
            || call.dates.last_conversion < call.dates.last_trade)
    {
        return Err(invalid("invalid resumed call schedule"));
    }
    if node.execution.dividend_fen_per_share > 0
        && config
            .corporate_actions
            .iter()
            .any(|e| e.record_at.date == date || e.cash_payment_at.date == date)
    {
        return Err(invalid(
            "legacy external dividend duplicates corporate payment perimeter",
        ));
    }
    if let Some(last) = &input.last_processed {
        let skipped = |d: Date| last.date < d && d < date;
        if input.cash_claims.iter().any(|x| skipped(x.payment_at.date))
            || input
                .rights
                .iter()
                .any(|r| r.available_rights.numerator > 0 && skipped(r.election_deadline.date))
            || input.legal.call_notice.as_ref().is_some_and(|c| {
                [
                    c.dates.last_trade,
                    c.dates.last_conversion,
                    c.dates.registration,
                    c.redemption_date,
                    c.dates.payment,
                ]
                .into_iter()
                .any(skipped)
            })
            || input.legal.pending_meeting.as_ref().is_some_and(|m| {
                [m.record_at.date, m.recusal_at.date, m.meeting_at.date]
                    .into_iter()
                    .any(skipped)
            })
            || input
                .conversions
                .iter()
                .any(|x| skipped(x.registered_at.date))
            || config.corporate_actions.iter().any(|x| {
                [
                    x.record_at.date,
                    x.effective_at.date,
                    x.cash_payment_at.date,
                    x.stock_registration_at.date,
                ]
                .iter()
                .any(|d| skipped(*d))
            })
            || input
                .holders
                .iter()
                .flat_map(|h| &h.loans)
                .any(|l| skipped(l.maturity_date) || l.recall_deadline.is_some_and(skipped))
            || (!input.issuer.defaulted
                && (input.issuer.external_bonds > 0
                    || input.holders.iter().any(|h| h.active_bonds > 0))
                && contract.event_book.events.iter().any(|e| {
                    skipped(e.date)
                        && matches!(
                            e.kind,
                            EventKind::Coupon
                                | EventKind::Redemption
                                | EventKind::Default
                                | EventKind::MandatoryConversion
                        )
                }))
        {
            return Err(invalid("multi-block tape skips live economic event"));
        }
    }
    let mut s = input.clone();
    s.holders.sort_by(|a, b| a.block_id.cmp(&b.block_id));
    let before_cash = cb10_cash(input)?;
    let mut log = vec![];
    let mut expected_loans = cb10_loans(input)?;
    let mut borrowed = 0;
    let mut accounted_borrows = 0;
    let mut returned = 0;
    let cash_growth = node.cash_account_gross_growth.checked()?;
    let asset_growth = node.issuer_noncash_asset_gross_growth.checked()?;
    let noncash = s.issuer.assets_including_cash_fen - s.issuer.cash_fen;
    let grown = ExactRatio::integer(s.issuer.cash_fen)
        .times(&cash_growth)?
        .floor()?;
    if grown >= s.issuer.cash_fen {
        cb10_transfer(
            &mut log,
            "issuer interest",
            &open,
            InstitutionalCashParty::External("cash account growth".into()),
            InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
            grown - s.issuer.cash_fen,
        );
    } else {
        cb10_transfer(
            &mut log,
            "issuer interest",
            &open,
            InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
            InstitutionalCashParty::External("cash account growth".into()),
            s.issuer.cash_fen - grown,
        );
    }
    s.issuer.cash_fen = grown;
    s.issuer.assets_including_cash_fen = inst_add(
        grown,
        ExactRatio::integer(noncash).times(&asset_growth)?.floor()?,
    )?;
    for h in &mut s.holders {
        let grown = ExactRatio::integer(h.cash.free_cash_fen)
            .times(&cash_growth)?
            .floor()?;
        let old = h.cash.free_cash_fen;
        h.cash.free_cash_fen = grown;
        if grown >= old {
            cb10_transfer(
                &mut log,
                "holder interest",
                &open,
                InstitutionalCashParty::External("cash account growth".into()),
                cb10_party(&h.block_id),
                grown - old,
            );
        } else {
            cb10_transfer(
                &mut log,
                "holder interest",
                &open,
                cb10_party(&h.block_id),
                InstitutionalCashParty::External("cash account growth".into()),
                old - grown,
            );
        }
        let tagged_before = inst_add(
            h.cash.restricted_short_proceeds_fen,
            h.cash.margin_collateral_fen,
        )?;
        for l in &mut h.loans {
            l.restricted_proceeds_fen = ExactRatio::integer(l.restricted_proceeds_fen)
                .times(&cash_growth)?
                .floor()?;
            l.margin_collateral_fen = ExactRatio::integer(l.margin_collateral_fen)
                .times(&cash_growth)?
                .floor()?;
        }
        h.cash.restricted_short_proceeds_fen = h
            .loans
            .iter()
            .try_fold(0, |a, l| inst_add(a, l.restricted_proceeds_fen))?;
        h.cash.margin_collateral_fen = h
            .loans
            .iter()
            .try_fold(0, |a, l| inst_add(a, l.margin_collateral_fen))?;
        let tagged_after = inst_add(
            h.cash.restricted_short_proceeds_fen,
            h.cash.margin_collateral_fen,
        )?;
        if tagged_after >= tagged_before {
            cb10_transfer(
                &mut log,
                "segregated interest",
                &open,
                InstitutionalCashParty::External("cash account growth".into()),
                cb10_party(&h.block_id),
                tagged_after - tagged_before,
            );
        } else {
            cb10_transfer(
                &mut log,
                "segregated interest",
                &open,
                cb10_party(&h.block_id),
                InstitutionalCashParty::External("cash account growth".into()),
                tagged_before - tagged_after,
            );
        }
        if let Some(last) = input.last_exchange_session {
            let days = (date - last) as u128;
            let mut fee = 0;
            for l in &h.loans {
                if l.annual_fee_bps == 0 {
                    continue;
                }
                let previous = input
                    .legal
                    .averages
                    .iter()
                    .find(|o| o.date == last)
                    .ok_or_else(|| {
                        invalid("borrow-fee accrual requires the previous observed close")
                    })?;
                let mark = inst_decimal(previous.close)?.times(&ExactRatio::integer(100))?;
                fee = inst_add(
                    fee,
                    l.shares_due
                        .times(&mark)?
                        .times(&ExactRatio::new(
                            inst_mul(u128::from(l.annual_fee_bps), days)?,
                            3_650_000,
                        )?)?
                        .floor()?,
                )?;
            }
            let credit_fee = ExactRatio::new(
                inst_mul(
                    h.cash.credit_facility_drawn_fen,
                    inst_mul(u128::from(config.lending.annual_credit_fee_bps), days)?,
                )?,
                3_650_000,
            )?
            .floor()?;
            cb10_spend(
                h,
                fee,
                true,
                &open,
                &mut log,
                InstitutionalCashParty::External("funding desks".into()),
                "funding fee",
            )?;
            cb10_spend(
                h,
                credit_fee,
                false,
                &open,
                &mut log,
                InstitutionalCashParty::External("credit facility".into()),
                "credit fee",
            )?;
        }
    }
    // Default precedes all ordinary issuer cash; due coupons are admitted once.
    if !s.issuer.defaulted
        && (node.execution.issuer_default
            || contract
                .spec
                .spec
                .default_terms
                .default_date
                .is_some_and(|d| d <= date))
    {
        if contract.spec.spec.default_terms.equity_loss != 1.0
            || !matches!(
                contract.spec.spec.default_terms.policy,
                crate::DefaultResolutionPolicy::BondRecovery
                    | crate::DefaultResolutionPolicy::CashSettlement
            )
        {
            return Err(CbPricingError::UnsupportedClause(
                "multi-block default requires resolved total-equity-loss cash recovery".into(),
            ));
        }
        let recovery = inst_decimal(contract.spec.spec.default_terms.recovery_rate)?;
        let mut claims = vec![];
        for h in &s.holders {
            claims.push((CbClaimOwnerV10::Holder(h.block_id.clone()), h.active_bonds));
        }
        claims.push((CbClaimOwnerV10::PassiveOutside, s.issuer.external_bonds));
        for (owner, q) in claims {
            let mut amount =
                ExactRatio::integer(lending_cash(q, s.issuer.principal_per_live_bond_fen)?)
                    .times(&recovery)?
                    .floor()?;
            if contract.spec.spec.default_terms.accrued_coupon
                && !s.cash_claims.iter().any(|c| {
                    c.owner == owner
                        && matches!(c.kind, CbCashClaimKindV10::Coupon { .. })
                        && c.payment_at.date == date
                })
            {
                for e in contract
                    .events_on(date)
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Coupon))
                {
                    amount = inst_add(amount, lending_resolved_cash(q, e.cash_amount)?)?;
                }
            }
            cb10_claim(
                &mut s,
                format!("default:{owner:?}"),
                owner,
                CbCashClaimKindV10::Maturity,
                &open,
                &open,
                amount,
            )?;
        }
        for claim in &mut s.cash_claims {
            if !claim.claim_id.starts_with("default:")
                && claim.default_recovery_applies
                && matches!(
                    claim.payer,
                    InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer)
                )
            {
                if !(matches!(claim.kind, CbCashClaimKindV10::Coupon { .. })
                    && claim.payment_at.date == date
                    && contract.spec.spec.default_terms.accrued_coupon)
                {
                    claim.amount_fen = ExactRatio::integer(claim.amount_fen)
                        .times(&recovery)?
                        .floor()?;
                }
                claim.payment_at = open.clone();
            }
        }
        let total = s
            .cash_claims
            .iter()
            .filter(|c| {
                c.payment_at <= open
                    && matches!(
                        c.payer,
                        InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer)
                    )
            })
            .try_fold(0, |a, c| inst_add(a, c.amount_fen))?;
        if total > s.issuer.cash_fen {
            s.cash_claims.sort_by(|a, b| a.claim_id.cmp(&b.claim_id));
            let available = s.issuer.cash_fen;
            let mut left = available;
            let mut indices = vec![];
            for (i, c) in s.cash_claims.iter_mut().enumerate() {
                if c.payment_at <= open
                    && matches!(
                        c.payer,
                        InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer)
                    )
                {
                    let cap = c.amount_fen;
                    let paid = crate::state::rational_product_floor(&[cap, available], &[total])
                        .ok_or_else(|| invalid("default allocation overflow"))?;
                    c.amount_fen = paid;
                    left -= paid;
                    indices.push((i, cap));
                }
            }
            for (i, cap) in indices {
                if left > 0 && s.cash_claims[i].amount_fen < cap {
                    s.cash_claims[i].amount_fen += 1;
                    left -= 1;
                }
            }
            if left != 0 {
                return Err(invalid("default allocation remainder"));
            }
        }
        s.issuer.retired_bonds = s.issuer.issued_bonds;
        s.issuer.external_bonds = 0;
        for h in &mut s.holders {
            h.active_bonds = 0;
        }
        s.issuer.defaulted = true;
        s.legal.pending_meeting = None;
        s.legal.call_notice = None;
    }
    cb10_register(&mut s, &open)?;
    cb10_phases(
        &mut s,
        config,
        contract,
        &open,
        &mut log,
        &mut expected_loans,
    )?;
    cb10_meeting_snapshot(&mut s, &open, config.lending.recuse_bondholders)?;
    cb10_coupons(&mut s, config, contract, &open)?;
    cb10_pay(&mut s, &open, &mut log)?;
    if node.execution.dividend_fen_per_share > 0 {
        for h in &mut s.holders {
            let quantity = h
                .registered_lots
                .iter()
                .try_fold(0, |a, l| lending_shares(a, l.shares))?;
            let amount = lending_cash(quantity, node.execution.dividend_fen_per_share)?;
            h.cash.free_cash_fen = inst_add(h.cash.free_cash_fen, amount)?;
            cb10_transfer(
                &mut log,
                "external dividend",
                &open,
                InstitutionalCashParty::External("prefunded dividend".into()),
                cb10_party(&h.block_id),
                amount,
            );
            let owed = h
                .loans
                .iter()
                .try_fold(ExactRatio::integer(0), |a, l| a.plus(&l.shares_due))?
                .times(&ExactRatio::integer(node.execution.dividend_fen_per_share))?
                .floor()?;
            cb10_spend(
                h,
                owed,
                true,
                &open,
                &mut log,
                InstitutionalCashParty::External("stock lenders".into()),
                "manufactured external dividend",
            )?;
            if config.lending.dividend_triggers_lender_recall {
                let due = contract
                    .calendar
                    .advance_business_days(date, config.lending.recall_notice_sessions)?;
                for l in &mut h.loans {
                    l.recall_deadline = Some(
                        l.recall_deadline
                            .map_or(due.max(l.earliest_return_date), |d| {
                                d.min(due.max(l.earliest_return_date))
                            }),
                    );
                }
            }
        }
    }
    for (id, deadline) in &node.execution.recalls {
        let l = s
            .holders
            .iter_mut()
            .flat_map(|h| &mut h.loans)
            .find(|l| l.lot_id == *id)
            .ok_or_else(|| invalid("unknown recalled loan"))?;
        if *deadline < date || *deadline < l.earliest_return_date {
            return Err(invalid("invalid recall date"));
        }
        l.recall_deadline = Some(l.recall_deadline.map_or(*deadline, |d| d.min(*deadline)));
    }
    let mut execution = node.execution.clone();
    if s.issuer.defaulted {
        execution.stock_bid_fen = 0;
        execution.stock_ask_fen = 0;
    }
    let mut phase = 1;
    let mut observed = false;
    let mut covered = false;
    for action in ordered_actions {
        let action_phase = match action {
            CbMultiBlockLendingAction::Trade { .. } => 1,
            CbMultiBlockLendingAction::Exercise { .. }
            | CbMultiBlockLendingAction::SubscribeRights { .. } => 2,
            _ => 3,
        };
        if action_phase < phase {
            return Err(invalid(
                "post-close action cannot consume pre-close execution",
            ));
        }
        phase = action_phase;
        if phase == 3 && !covered {
            cb10_cover_and_margin(&mut s, config, &mut execution, &mut log, &mut returned)?;
            covered = true;
        }
        cb10_phases(
            &mut s,
            config,
            contract,
            &cb10_at(date, phase),
            &mut log,
            &mut expected_loans,
        )?;
        if phase == 3 && !observed {
            cb10_observe_close(&mut s, contract, node, &mut execution)?;
            observed = true;
        }
        match action {
            CbMultiBlockLendingAction::Trade {
                block_id,
                order,
                repay_credit_fen,
            } => cb10_trade(
                &mut s,
                config,
                contract,
                &mut execution,
                block_id,
                order,
                *repay_credit_fen,
                &mut log,
                &mut borrowed,
                &mut returned,
            )?,
            CbMultiBlockLendingAction::Exercise {
                block_id,
                convert_bonds,
                put_bonds,
            } => cb10_exercise(
                &mut s,
                config,
                contract,
                &execution,
                block_id,
                *convert_bonds,
                *put_bonds,
            )?,
            CbMultiBlockLendingAction::SubscribeRights {
                block_id,
                event_id,
                shares,
            } => {
                let owner = CbClaimOwnerV10::Holder(block_id.clone());
                let r = s
                    .rights
                    .iter_mut()
                    .find(|r| r.event_id == *event_id && r.owner == owner)
                    .ok_or_else(|| inst_action("missing rights entitlement"))?;
                if cb10_at(date, 2) > r.election_deadline
                    || u128::from(*shares) > r.available_rights.floor()?
                {
                    return Err(inst_action("rights expired/exhausted"));
                }
                let cost = lending_cash(*shares, r.subscription_price_fen)?;
                r.available_rights = ExactRatio::new(
                    r.available_rights.numerator
                        - inst_mul(u128::from(*shares), r.available_rights.denominator)?,
                    r.available_rights.denominator,
                )?;
                r.subscribed_shares = lending_shares(r.subscribed_shares, *shares)?;
                let h = s
                    .holders
                    .iter_mut()
                    .find(|h| h.block_id == *block_id)
                    .ok_or_else(|| invalid("missing subscriber"))?;
                cb10_spend(
                    h,
                    cost,
                    false,
                    &cb10_at(date, 2),
                    &mut log,
                    InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
                    "rights subscription",
                )?;
                s.issuer.cash_fen = inst_add(s.issuer.cash_fen, cost)?;
                s.issuer.assets_including_cash_fen =
                    inst_add(s.issuer.assets_including_cash_fen, cost)?;
                s.issuer.original_equity_shares =
                    lending_shares(s.issuer.original_equity_shares, *shares)?;
            }
            CbMultiBlockLendingAction::Board(a) => {
                cb10_board(&mut s, config, contract, &execution, a)?
            }
            CbMultiBlockLendingAction::Vote {
                block_id,
                meeting_id,
                approve,
            } => {
                cb10_meeting_snapshot(
                    &mut s,
                    &cb10_at(date, 3),
                    config.lending.recuse_bondholders,
                )?;
                let m = s
                    .legal
                    .pending_meeting
                    .as_mut()
                    .ok_or_else(|| inst_action("no pending meeting"))?;
                if m.meeting_id != *meeting_id
                    || m.meeting_at.date != date
                    || !m.eligible_votes.contains_key(block_id)
                    || m.ballots.insert(block_id.clone(), *approve).is_some()
                {
                    return Err(inst_action("invalid/repeated ballot"));
                }
            }
        }
        expected_loans = expected_loans.plus(&ExactRatio::integer(u128::from(
            borrowed - accounted_borrows,
        )))?;
        accounted_borrows = borrowed;
    }
    if !covered {
        cb10_cover_and_margin(&mut s, config, &mut execution, &mut log, &mut returned)?;
    }
    if !observed {
        cb10_phases(
            &mut s,
            config,
            contract,
            &cb10_at(date, 3),
            &mut log,
            &mut expected_loans,
        )?;
        cb10_observe_close(&mut s, contract, node, &mut execution)?;
    }
    if let Some(m) = s.legal.pending_meeting.clone()
        && m.meeting_at.date == date
    {
        let mut attending = u128::from(m.outside_attending);
        let mut yes = u128::from(m.outside_yes);
        for (id, vote) in &m.ballots {
            let q = u128::from(*m.eligible_votes.get(id).unwrap_or(&0));
            attending = inst_add(attending, q)?;
            if *vote {
                yes = inst_add(yes, q)?;
            }
        }
        let mut floor = config
            .lending
            .reset_floor_fen
            .max(config.legal.par_floor_fen.unwrap_or(0));
        if let Some(bps) = &s.legal.audited_bps_fen {
            let bps = bps.checked()?;
            floor = floor.max(
                bps.numerator / bps.denominator + u128::from(bps.numerator % bps.denominator != 0),
            );
        }
        let observations = s
            .legal
            .averages
            .iter()
            .filter(|o| o.date < date)
            .rev()
            .take(20)
            .collect::<Vec<_>>();
        if !observations.is_empty() {
            let amount = observations
                .iter()
                .try_fold(0, |a, o| inst_add(a, o.turnover_minor_units))?;
            let volume = observations
                .iter()
                .try_fold(0, |a, o| inst_add(a, u128::from(o.volume_shares)))?;
            if volume > 0 {
                floor = floor.max(amount.div_ceil(volume));
            }
            if let Some(last) = observations.first()
                && last.volume_shares > 0
            {
                floor = floor.max(
                    last.turnover_minor_units
                        .div_ceil(u128::from(last.volume_shares)),
                );
            }
        }
        // The integer-fen ledger uses the intersection of the contract grid and whole fen.
        let tick = 10u128.pow(u32::from(
            2 - contract
                .spec
                .spec
                .conversion_settlement
                .price_decimals
                .min(2),
        ));
        floor = inst_mul(floor / tick + u128::from(!floor.is_multiple_of(tick)), tick)?;
        if attending > 0
            && attending >= u128::from(config.lending.quorum_shares)
            && m.proposal_price_fen < s.issuer.conversion_price_fen
            && inst_mul(3, yes)? >= inst_mul(2, attending)?
        {
            if m.proposal_price_fen < floor || m.proposal_price_fen % tick != 0 {
                return Err(inst_action(
                    "approved reset below meeting-prior legal floor",
                ));
            }
            s.issuer.conversion_price_fen = m.proposal_price_fen;
            for (h, p) in s.legal.histories.iter_mut().zip([
                config.legal.history_policy.call,
                config.legal.history_policy.reset,
                config.legal.history_policy.put,
            ]) {
                restart_cb_clause_history(h, p, false);
            }
        }
        s.legal.pending_meeting = None;
    }
    if !s.issuer.defaulted
        && contract
            .events_on(date)
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    {
        if s.issuer.external_bonds > 0 {
            return Err(CbPricingError::UnsupportedClause(
                "mandatory outside conversion requires an explicit registered holder block".into(),
            ));
        }
        let elections = s
            .holders
            .iter()
            .map(|h| (h.block_id.clone(), h.active_bonds))
            .collect::<Vec<_>>();
        for (id, q) in elections {
            if q > 0 {
                cb10_exercise(&mut s, config, contract, &execution, &id, q, 0)?;
            }
        }
    }
    let (maturity, redemption) = lending_maturity(contract)?;
    if !s.issuer.defaulted
        && (date == maturity
            || s.legal
                .call_notice
                .as_ref()
                .is_some_and(|x| x.redemption_date == date))
    {
        let owners = s
            .holders
            .iter()
            .map(|h| (CbClaimOwnerV10::Holder(h.block_id.clone()), h.active_bonds))
            .chain(std::iter::once((
                CbClaimOwnerV10::PassiveOutside,
                s.issuer.external_bonds,
            )))
            .collect::<Vec<_>>();
        for (owner, q) in owners {
            let (kind, payment, amount) = if let Some(call) = &s.legal.call_notice
                && call.redemption_date == date
            {
                (
                    CbCashClaimKindV10::Call,
                    cb10_at(call.dates.payment, u16::MAX),
                    inst_add(
                        lending_cash(
                            q,
                            s.legal
                                .call_cash_per_bond_fen
                                .ok_or_else(|| invalid("missing call cash"))?,
                        )?,
                        if contract
                            .spec
                            .spec
                            .issuer_calls
                            .first()
                            .is_some_and(|c| c.clean_price)
                        {
                            cb10_accrued(contract, &s, &owner, q, date)?
                        } else {
                            0
                        },
                    )?,
                )
            } else {
                (CbCashClaimKindV10::Maturity, end.clone(), {
                    let basis = inst_decimal(contract.outstanding_principal_after_events_at(
                        (date - contract.valuation_date) as f64 / 365.0,
                    ))?
                    .times(&ExactRatio::integer(100))?;
                    if basis.numerator == 0 {
                        return Err(invalid("missing live maturity principal basis"));
                    }
                    inst_decimal(redemption)?
                        .times(&ExactRatio::integer(lending_cash(q, 100)?))?
                        .times(&ExactRatio::integer(s.issuer.principal_per_live_bond_fen))?
                        .times(&ExactRatio::new(basis.denominator, basis.numerator)?)?
                        .floor()?
                })
            };
            cb10_claim(
                &mut s,
                format!("redemption:{date:?}:{owner:?}"),
                owner,
                kind,
                &end,
                &payment,
                amount,
            )?;
        }
        s.issuer.retired_bonds = s.issuer.issued_bonds;
        s.issuer.external_bonds = 0;
        for h in &mut s.holders {
            h.active_bonds = 0;
        }
    }
    cb10_phases(
        &mut s,
        config,
        contract,
        &end,
        &mut log,
        &mut expected_loans,
    )?;
    cb10_register(&mut s, &end)?;
    cb10_pay(&mut s, &end, &mut log)?;
    s.last_exchange_session = Some(date);
    s.last_processed = Some(end);
    cb10_validate(&s)?;
    let mut sources = 0;
    let mut uses = 0;
    for x in &log {
        let internal = |p: &InstitutionalCashParty| {
            matches!(
                p,
                InstitutionalCashParty::Actor(
                    InstitutionalActor::CbIssuer | InstitutionalActor::CbHolder(_)
                )
            )
        };
        if !internal(&x.payer) && internal(&x.payee) {
            sources = inst_add(sources, x.amount_fen)?;
        }
        if internal(&x.payer) && !internal(&x.payee) {
            uses = inst_add(uses, x.amount_fen)?;
        }
    }
    let cash_residual = inst_balance(&[cb10_cash(&s)?, uses], &[before_cash, sources])?;
    let title_residual = cb10_ratio_residual(
        &cb10_title(&s)?,
        &ExactRatio::integer(u128::from(lending_shares(
            s.issuer.original_equity_shares,
            s.issuer.issued_conversion_shares,
        )?)),
    )?;
    let loan_residual = cb10_ratio_residual(
        &cb10_loans(&s)?.plus(&ExactRatio::integer(u128::from(returned)))?,
        &expected_loans,
    )?;
    let live = s.holders.iter().try_fold(s.issuer.external_bonds, |a, h| {
        lending_shares(a, h.active_bonds)
    })?;
    let bond_residual = inst_balance(
        &[u128::from(live), u128::from(s.issuer.retired_bonds)],
        &[u128::from(s.issuer.issued_bonds)],
    )?;
    if cash_residual != 0
        || title_residual.numerator != 0
        || loan_residual.numerator != 0
        || bond_residual != 0
    {
        return Err(invalid(
            "multi-block cash/title/loan/bond conservation failure",
        ));
    }
    Ok(CbMultiBlockLendingTransition {
        state: s,
        cash_transfers: log,
        cash_residual_fen: cash_residual,
        title_residual,
        loan_residual,
        bond_residual,
    })
}

struct Cb10Game<'a> {
    c: &'a ResolvedConvertibleBond,
    cfg: &'a CbMultiBlockLendingGameConfig,
    nodes: &'a [CbMultiBlockLendingNode],
}
impl InstitutionalFiniteGame for Cb10Game<'_> {
    type State = CbMultiBlockLendingState;
    fn initial(&self) -> Self::State {
        self.cfg.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> InstitutionalInstant {
        cb10_at(self.nodes[n].execution.date, 0)
    }
    fn successors(&self, n: usize) -> &[(usize, f64)] {
        &self.nodes[n].execution.successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, stage: usize) -> (InstitutionalActor, Vec<String>) {
        let s = &self.nodes[n].stages[stage];
        (
            s.actor.clone(),
            s.actions.iter().map(|(id, _)| id.clone()).collect(),
        )
    }
    fn advance(
        &self,
        s: &Self::State,
        n: usize,
        choices: &[usize],
    ) -> Result<Self::State, CbPricingError> {
        let mut actions = vec![];
        for (stage, k) in self.nodes[n].stages.iter().zip(choices) {
            let a = &stage.actions[*k].1;
            let actor = match a {
                CbMultiBlockLendingAction::Trade { block_id, .. }
                | CbMultiBlockLendingAction::Exercise { block_id, .. }
                | CbMultiBlockLendingAction::SubscribeRights { block_id, .. }
                | CbMultiBlockLendingAction::Vote { block_id, .. } => {
                    InstitutionalActor::CbHolder(block_id.clone())
                }
                CbMultiBlockLendingAction::Board(_) => InstitutionalActor::CbIssuer,
            };
            if actor != stage.actor {
                return Err(invalid("stage actor does not own action"));
            }
            actions.push(a.clone());
        }
        Ok(
            advance_cb_multi_block_lending_state(self.c, self.cfg, s, &self.nodes[n], &actions)?
                .state,
        )
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<InstValues, CbPricingError> {
        if s.issuer.external_bonds > 0
            || s.holders
                .iter()
                .any(|h| h.active_bonds > 0 || !h.loans.is_empty())
            || !s.conversions.is_empty()
            || !s.bonus_entitlements.is_empty()
            || !s.cash_claims.is_empty()
            || s.legal.pending_meeting.is_some()
            || s.rights.iter().any(|r| {
                r.subscribed_shares > 0
                    || (r.available_rights.numerator > 0 && r.election_deadline >= self.at(n))
            })
        {
            return Err(CbPricingError::UnsupportedClause(
                "multi-block terminal has live debt, loan, cash, registration or governance tail"
                    .into(),
            ));
        }
        let mut values = BTreeMap::new();
        let mark = if s.issuer.defaulted {
            0
        } else {
            self.nodes[n].execution.stock_bid_fen
        };
        for h in &s.holders {
            let q = h
                .registered_lots
                .iter()
                .try_fold(0, |a, l| lending_shares(a, l.shares))?;
            let value = ValueInterval::fen(h.cash.total()?)
                .plus(&ValueInterval::fen(lending_cash(q, mark)?))
                .minus(&ValueInterval::fen(h.cash.credit_facility_drawn_fen));
            values.insert(InstitutionalActor::CbHolder(h.block_id.clone()), value);
        }
        let total = lending_shares(
            s.issuer.original_equity_shares,
            s.issuer.issued_conversion_shares,
        )?;
        let equity = if s.issuer.defaulted || total == 0 {
            ValueInterval::exact(0.0)
        } else {
            ValueInterval::fen(s.issuer.assets_including_cash_fen)
                .scale(&ValueInterval::rounded(
                    s.issuer.original_equity_shares as f64,
                ))
                .scale(&ValueInterval::rounded(1.0 / total as f64))
        };
        values.insert(InstitutionalActor::CbIssuer, equity);
        Ok(values)
    }
    fn actors(&self) -> Vec<InstitutionalActor> {
        self.cfg
            .initial
            .holders
            .iter()
            .map(|h| InstitutionalActor::CbHolder(h.block_id.clone()))
            .chain(std::iter::once(InstitutionalActor::CbIssuer))
            .collect()
    }
}
pub fn solve_cb_multi_block_lending_and_corporate_action_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbMultiBlockLendingGameConfig,
    nodes: &[CbMultiBlockLendingNode],
) -> Result<CbMultiBlockLendingGameReport, CbPricingError> {
    market.validate_for_pricing()?;
    lending_nominal_ratio(contract)?;
    if nodes
        .first()
        .is_none_or(|n| n.execution.date != market.valuation_date)
        || market.valuation_date != contract.valuation_date
        || market.currency != contract.spec.spec.currency
        || market.venue != contract.spec.spec.venue
    {
        return Err(invalid("multi-block market/contract identity mismatch"));
    }
    let game = Cb10Game {
        c: contract,
        cfg: config,
        nodes,
    };
    let budget = InstitutionalDeviationConfig {
        scope: DeviationScope::RootOnly,
        epsilon_cny: 0.0,
        max_histories: config.lending.max_explored_states,
        max_action_evaluations: config.lending.max_explored_states,
        max_depth: config.max_depth,
    };
    let tree = inst_tree(&game, market, &budget, config.max_actions_per_stage)?;
    let (values, policy) = inst_solve(&tree);
    Ok(CbMultiBlockLendingGameReport {
        actor_values_cny: values.into_iter().map(|(a, v)| (a, v.midpoint())).collect(),
        policy,
        explored_histories: tree.len(),
        independent_deviation_residual: None,
    })
}
pub fn verify_cb_institutional_lending_equilibrium_deviation(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    problem: CbLendingDeviationProblem<'_>,
    config: &InstitutionalDeviationConfig,
) -> Result<InstitutionalDeviationReport, CbPricingError> {
    match problem {
        CbLendingDeviationProblem::Wave9 {
            config: cfg,
            nodes,
            policy,
        } => cb9_verify(contract, market, cfg, nodes, policy, config),
        CbLendingDeviationProblem::MultiBlock {
            config: cfg,
            nodes,
            policy,
        } => {
            market.validate_for_pricing()?;
            if nodes
                .first()
                .is_none_or(|n| n.execution.date != market.valuation_date)
                || market.valuation_date != contract.valuation_date
                || market.currency != contract.spec.spec.currency
                || market.venue != contract.spec.spec.venue
            {
                return Err(invalid("multi-block market/contract identity mismatch"));
            }
            let game = Cb10Game {
                c: contract,
                cfg,
                nodes,
            };
            match inst_tree(&game, market, config, cfg.max_actions_per_stage) {
                Ok(tree) => inst_verify(&tree, &game.actors(), policy, config),
                Err(CbPricingError::ResourceLimit(e) | CbPricingError::UnsupportedClause(e)) => {
                    Ok(inst_incomplete(
                        config,
                        e,
                        vec![InstitutionalHistoryStep::Arrive { node: 0 }],
                    ))
                }
                Err(e) => Err(e),
            }
        }
    }
}

struct Cb9DeviationGame<'a> {
    contract: &'a ResolvedConvertibleBond,
    config: &'a CbInstitutionalLendingGameConfig,
    nodes: &'a [CbInstitutionalLendingNode],
}
impl InstitutionalFiniteGame for Cb9DeviationGame<'_> {
    type State = CbInstitutionalLendingState;
    fn initial(&self) -> Self::State {
        self.config.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> InstitutionalInstant {
        cb10_at(self.nodes[n].date, 0)
    }
    fn successors(&self, n: usize) -> &[(usize, f64)] {
        &self.nodes[n].successors
    }
    fn stages(&self, _: usize) -> usize {
        2
    }
    fn menu(&self, n: usize, k: usize) -> (InstitutionalActor, Vec<String>) {
        if k == 0 {
            (
                InstitutionalActor::CbHolder("holder".into()),
                self.config.holder_actions[n]
                    .iter()
                    .map(|a| a.action_id.clone())
                    .collect(),
            )
        } else {
            (
                InstitutionalActor::CbIssuer,
                self.config.board_actions[n]
                    .iter()
                    .enumerate()
                    .map(|(i, _)| format!("board:{i:020}"))
                    .collect(),
            )
        }
    }
    fn advance(
        &self,
        s: &Self::State,
        n: usize,
        choices: &[usize],
    ) -> Result<Self::State, CbPricingError> {
        let mut a = self.config.holder_actions[n][choices[0]].clone();
        a.board = self.config.board_actions[n][choices[1]].clone();
        Ok(advance_cb_institutional_lending_state(
            self.contract,
            &self.config.terms,
            s,
            &self.nodes[n],
            &a,
        )?
        .state)
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<InstValues, CbPricingError> {
        if s.active_bonds > 0
            || s.external_bonds > 0
            || !s.borrow_lots.is_empty()
            || !s.owned_shares.pending_cohorts.is_empty()
            || s.pending_reset.is_some()
            || s.halted_reason.is_some()
        {
            return Err(CbPricingError::UnsupportedClause(
                "Wave9 lending has an unvalued terminal tail".into(),
            ));
        }
        let mark = if s.issuer_defaulted {
            0
        } else {
            self.nodes[n].stock_bid_fen
        };
        let holder = ValueInterval::fen(s.cash.total()?)
            .minus(&ValueInterval::fen(s.cash.credit_facility_drawn_fen))
            .plus(&ValueInterval::fen(lending_cash(
                lending_position(s)?.0,
                mark,
            )?));
        let issuer = if s.issuer_defaulted {
            ValueInterval::exact(0.0)
        } else {
            ValueInterval::fen(s.issuer_assets_fen)
                .scale(&ValueInterval::rounded(s.original_shares as f64))
                .scale(&ValueInterval::rounded(
                    1.0 / lending_shares(s.original_shares, s.issued_conversion_shares)? as f64,
                ))
        };
        Ok(BTreeMap::from([
            (InstitutionalActor::CbHolder("holder".into()), holder),
            (InstitutionalActor::CbIssuer, issuer),
        ]))
    }
    fn actors(&self) -> Vec<InstitutionalActor> {
        vec![
            InstitutionalActor::CbHolder("holder".into()),
            InstitutionalActor::CbIssuer,
        ]
    }
}
fn cb9_verify(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    cfg: &CbInstitutionalLendingGameConfig,
    nodes: &[CbInstitutionalLendingNode],
    policy: &[CbInstitutionalLendingPolicyEntry],
    budget: &InstitutionalDeviationConfig,
) -> Result<InstitutionalDeviationReport, CbPricingError> {
    market.validate_for_pricing()?;
    lending_nominal_ratio(contract)?;
    if nodes
        .first()
        .is_none_or(|n| n.date != market.valuation_date)
        || market.valuation_date != contract.valuation_date
        || market.currency != contract.spec.spec.currency
        || market.venue != contract.spec.spec.venue
    {
        return Err(invalid("Wave9 market/contract identity mismatch"));
    }
    if cfg.holder_actions.len() != nodes.len() || cfg.board_actions.len() != nodes.len() {
        return Err(invalid("Wave9 policy/menu dimensions"));
    }
    lending_validate(&cfg.initial)?;
    let game = Cb9DeviationGame {
        contract,
        config: cfg,
        nodes,
    };
    let tree = match inst_tree(&game, market, budget, cfg.max_actions_per_state) {
        Ok(t) => t,
        Err(CbPricingError::ResourceLimit(e) | CbPricingError::UnsupportedClause(e)) => {
            return Ok(inst_incomplete(
                budget,
                e,
                vec![InstitutionalHistoryStep::Arrive { node: 0 }],
            ));
        }
        Err(e) => return Err(e),
    };
    let mut decisions = vec![];
    for n in &tree {
        let Some(actor) = &n.actor else {
            continue;
        };
        let mut state = cfg.initial.clone();
        let mut holder = None;
        let mut current = 0;
        for step in &n.history {
            match step {
                InstitutionalHistoryStep::Arrive { node } => {
                    current = *node;
                    holder = None;
                }
                InstitutionalHistoryStep::Choose {
                    stage, action_id, ..
                } => {
                    if *stage == 0 {
                        holder = Some(
                            cfg.holder_actions[current]
                                .iter()
                                .position(|a| a.action_id == *action_id)
                                .ok_or_else(|| invalid("unknown historical holder action"))?,
                        );
                    } else {
                        let board = action_id
                            .strip_prefix("board:")
                            .and_then(|x| x.parse::<usize>().ok())
                            .ok_or_else(|| invalid("unknown historical board action"))?;
                        state = game.advance(
                            &state,
                            current,
                            &[
                                holder.ok_or_else(|| invalid("board precedes holder"))?,
                                board,
                            ],
                        )?;
                    }
                }
            }
        }
        let stage = if n.stage == 0 {
            CbLendingDecisionStage::Holder
        } else {
            CbLendingDecisionStage::Board {
                holder_action_id: cfg.holder_actions[n.node]
                    [holder.ok_or_else(|| invalid("missing holder stage"))?]
                .action_id
                .clone(),
            }
        };
        let entries = policy
            .iter()
            .filter(|p| p.node == n.node && p.state == state && p.stage == stage)
            .collect::<Vec<_>>();
        let Some(first) = entries.first() else {
            return Ok(inst_incomplete(
                budget,
                "missing Wave9 contingent state/stage decision".into(),
                n.history.clone(),
            ));
        };
        if entries.iter().any(|p| p.action != first.action) {
            return Err(invalid("conflicting repeated Wave9 policy entry"));
        }
        let action_id = if n.stage == 0 {
            first.action.action_id.clone()
        } else {
            let index = cfg.board_actions[n.node]
                .iter()
                .position(|b| *b == first.action.board)
                .ok_or_else(|| invalid("Wave9 frozen board outside menu"))?;
            format!("board:{index:020}")
        };
        decisions.push(FrozenInstitutionalDecision {
            history: n.history.clone(),
            node: n.node,
            stage: n.stage,
            actor: actor.clone(),
            action_id,
        });
    }
    inst_verify(
        &tree,
        &game.actors(),
        &FrozenInstitutionalPolicy { decisions },
        budget,
    )
}

fn cb10_observe_close(
    s: &mut CbMultiBlockLendingState,
    c: &ResolvedConvertibleBond,
    n: &CbMultiBlockLendingNode,
    execution: &mut CbInstitutionalLendingNode,
) -> Result<(), CbPricingError> {
    let rules = [
        c.spec.spec.issuer_calls.first().and_then(|x| x.trigger),
        c.spec.spec.resets.first().and_then(|x| x.trigger),
        c.spec.spec.holder_puts.first().and_then(|x| x.trigger),
    ];
    let mut eligible = [
        execution.call_eligible,
        execution.reset_eligible,
        execution.put_eligible,
    ];
    for (i, rule) in rules.iter().enumerate() {
        if let Some(rule) = rule {
            let observation = n.observation.as_ref().ok_or_else(|| {
                invalid("conditional clause needs an authorized exchange-close observation")
            })?;
            let close = inst_decimal(observation.close)?.times(&ExactRatio::integer(100))?;
            let level = ExactRatio::integer(s.issuer.conversion_price_fen)
                .times(&inst_decimal(rule.threshold)?)?;
            let comparison = inst_mul(close.numerator, level.denominator)?
                .cmp(&inst_mul(level.numerator, close.denominator)?);
            let hit = match rule.direction {
                crate::TriggerDirection::AtLeast => comparison.is_ge(),
                crate::TriggerDirection::Greater => comparison.is_gt(),
                crate::TriggerDirection::AtMost => comparison.is_le(),
                crate::TriggerDirection::Less => comparison.is_lt(),
            };
            let h = &mut s.legal.histories[i];
            h.push(hit);
            while h.len() > rule.window_days {
                h.remove(0);
            }
            eligible[i] = h.iter().filter(|v| **v).count() >= rule.required_days;
        }
    }
    execution.call_eligible = eligible[0];
    execution.reset_eligible = eligible[1];
    execution.put_eligible = eligible[2];
    s.legal.call_decision_due |= eligible[0];
    s.legal.reset_decision_due |= eligible[1];
    if let Some(o) = &n.observation {
        if o.date != execution.date
            || !o.close.is_finite()
            || o.close < 0.0
            || s.legal.averages.last().is_some_and(|x| x.date >= o.date)
        {
            return Err(invalid("invalid/repeated close observation"));
        }
        s.legal.averages.push(o.clone());
    }
    if let Some(bps) = &n.audited_bps_update_fen {
        s.legal.audited_bps_fen = Some(bps.checked()?);
    }
    Ok(())
}

// Exact finite, public-history games on resolved legal inputs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActorIdV11(pub String);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactValueV11 {
    pub numerator: i128,
    pub denominator: u128,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HistoryStepV11 {
    Arrive {
        node: usize,
    },
    Choose {
        node: usize,
        stage: usize,
        actor: ActorIdV11,
        action_id: String,
    },
}
pub type HistoryV11 = Vec<HistoryStepV11>;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecisionKeyV11 {
    pub history: HistoryV11,
    pub node: usize,
    pub stage: usize,
    pub actor: ActorIdV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactProfileV11 {
    pub choices: BTreeMap<DecisionKeyV11, String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertificateScopeV11 {
    Root,
    RootAndEveryFeasibleSubgame,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactVerifyConfigV11 {
    pub scope: CertificateScopeV11,
    pub epsilon_fen: ExactRatio,
    pub max_histories: usize,
    pub max_action_evaluations: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactCoverageV11 {
    Complete,
    Incomplete {
        reason: String,
        first_uncovered: HistoryV11,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactDeviationV11 {
    pub actor: ActorIdV11,
    pub incumbent_root_fen: ExactValueV11,
    pub best_response_root_fen: ExactValueV11,
    pub root_gain_fen: ExactRatio,
    pub max_subgame_gain_fen: ExactRatio,
    pub witness_start: HistoryV11,
    pub changed_strategy: ExactProfileV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactCertificateV11 {
    pub coverage: ExactCoverageV11,
    pub scope: CertificateScopeV11,
    pub actors: Vec<ExactDeviationV11>,
    pub epsilon_equilibrium: Option<bool>,
    pub histories_checked: usize,
    pub action_evaluations: usize,
}
#[derive(Clone, Debug)]
pub struct ExactGameResultV11 {
    pub values_fen: BTreeMap<ActorIdV11, ExactValueV11>,
    pub policy: ExactProfileV11,
    pub explored_histories: usize,
    pub certificate: Option<ExactCertificateV11>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactEdgeV11 {
    pub child: usize,
    pub probability: ExactRatio,
    pub discount: ExactRatio,
}

// Joint encumbrance state across one listed issuer, EB sponsor, and share register.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointEncumbranceV11 {
    Free,
    EbTrust { trust_id: String },
    SponsorPledge { facility_id: String },
}
#[derive(Clone, Debug)]
pub struct JointShareLotV11 {
    pub lot_id: String,
    pub registered_holder: ActorIdV11,
    pub residual_owner: ActorIdV11,
    pub shares: u64,
    pub registered_at: InstitutionalInstant,
    pub transferable_from: Date,
    pub encumbrance: JointEncumbranceV11,
    pub judicially_blocked: bool,
}
#[derive(Clone, Debug)]
pub struct ResolvedVoteMandateV11 {
    pub source_id: String,
    pub lot_id: String,
    pub voting_actor: ActorIdV11,
    pub recusal_owner: ActorIdV11,
}
#[derive(Clone, Debug)]
pub struct JointVoteSnapshotV11 {
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub record_votes_by_owner_actor: BTreeMap<(ActorIdV11, ActorIdV11), u64>,
    pub votes_by_actor: BTreeMap<ActorIdV11, u64>,
    pub recused_owners: BTreeSet<ActorIdV11>,
    pub ballots: BTreeMap<ActorIdV11, bool>,
}
#[derive(Clone, Debug)]
pub enum JointDeliveryKindV11 {
    CbNewIssue,
    EbExistingTrust,
}
#[derive(Clone, Debug)]
pub struct JointDeliveryV11 {
    pub delivery_id: String,
    pub owner: ActorIdV11,
    pub kind: JointDeliveryKindV11,
    pub shares: u64,
    pub source_lots: Vec<(String, u64)>,
    pub elected_at: InstitutionalInstant,
    pub register_at: InstitutionalInstant,
    pub sale_from: Date,
    pub remainder_fen: Fen,
    pub bond_units: u64,
    pub principal_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct JointFacilityOfferV11 {
    pub facility_id: String,
    pub lender: ActorIdV11,
    pub borrower: ActorIdV11,
    pub advance_fen: Fen,
    pub repayment_fen: Fen,
    pub funding_at: InstitutionalInstant,
    pub repayment_at: InstitutionalInstant,
    pub collateral_lots: Vec<String>,
    pub max_ltv: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct JointFacilityDebtV11 {
    pub offer: JointFacilityOfferV11,
    pub outstanding_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct DualCbEbStateV11 {
    pub last_processed: Option<InstitutionalInstant>,
    pub actor_cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub issuer_cash_fen: Fen,
    pub issuer_noncash_value_fen: Fen,
    pub trust_cash_fen: Fen,
    pub cb_units: BTreeMap<ActorIdV11, u64>,
    pub eb_units: BTreeMap<ActorIdV11, u64>,
    pub retired_cb_units: u64,
    pub retired_eb_units: u64,
    pub issued_cb_conversion_shares: u64,
    pub cb_strike_fen: Fen,
    pub share_lots: Vec<JointShareLotV11>,
    pub pending_deliveries: Vec<JointDeliveryV11>,
    pub requested_facilities: BTreeSet<String>,
    pub facilities: Vec<JointFacilityDebtV11>,
    pub reset_proposal_fen: Option<Fen>,
    pub vote_snapshot: Option<JointVoteSnapshotV11>,
}
#[derive(Clone, Debug)]
pub enum DualCbEbActionV11 {
    Wait,
    ProposeReset { strike_fen: Fen },
    VoteReset { approve: bool },
    ConvertCb { units: u64 },
    ExchangeEb { units: u64 },
    TopUpTrust { lot_id: String },
    RequestFacility { facility_id: String },
    ConsentFacility { facility_id: String, accept: bool },
    RepayFacility { facility_id: String },
}
#[derive(Clone, Debug)]
pub struct DualCbEbStageV11 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, DualCbEbActionV11)>,
}
#[derive(Clone, Debug)]
pub struct DualCbEbNodeV11 {
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub issuer_noncash_value_fen: Fen,
    pub stages: Vec<DualCbEbStageV11>,
    pub successors: Vec<ExactEdgeV11>,
}
#[derive(Clone, Debug)]
pub struct DualCbEbConfigV11 {
    pub initial: DualCbEbStateV11,
    pub controller: ActorIdV11,
    pub eb_sponsor: ActorIdV11,
    pub trustee: ActorIdV11,
    pub trust_id: String,
    pub initial_listed_shares: u64,
    pub issued_cb_units: u64,
    pub issued_eb_units: u64,
    pub cb_principal_per_unit_fen: Fen,
    pub eb_principal_per_unit_fen: Fen,
    pub eb_exchange_price_fen: Fen,
    pub vote_mandates: Vec<ResolvedVoteMandateV11>,
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub meeting_at: InstitutionalInstant,
    pub lawful_reset_floor_fen: ExactRatio,
    pub quorum_shares: u64,
    pub facilities: Vec<JointFacilityOfferV11>,
    pub control_vote_fraction: ExactRatio,
    pub controller_control_value_fen: Fen,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct DualCbEbTransitionV11 {
    pub state: DualCbEbStateV11,
    pub cash_residual_fen: i128,
    pub listed_title_residual: i128,
    pub cb_unit_residual: i128,
    pub eb_unit_residual: i128,
}

pub(crate) fn v11_numeric() -> CbPricingError {
    CbPricingError::Solver("V11 exact arithmetic exceeds 128-bit representation".into())
}
pub(crate) fn v11_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b).ok_or_else(v11_numeric)
}
pub(crate) fn v11_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b).ok_or_else(v11_numeric)
}
pub(crate) fn v11_sub(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_sub(b)
        .ok_or_else(|| invalid("V11 negative unsigned balance"))
}
pub(crate) fn v11_sum(xs: impl IntoIterator<Item = u128>) -> Result<u128, CbPricingError> {
    xs.into_iter().try_fold(0, v11_add)
}
pub(crate) fn v11_tail(message: &str) -> CbPricingError {
    CbPricingError::UnsupportedClause(format!("incomplete V11 continuation: {message}"))
}
// Continued fractions: every reciprocal reverses the comparison order.
pub(crate) fn v11_unsigned_cmp(
    mut a: u128,
    mut b: u128,
    mut c: u128,
    mut d: u128,
) -> Result<std::cmp::Ordering, CbPricingError> {
    if b == 0 || d == 0 {
        return Err(invalid("zero exact denominator"));
    }
    let mut reverse = false;
    loop {
        let (q, r, t, u) = (a / b, a % b, c / d, c % d);
        let order = if q != t {
            Some(q.cmp(&t))
        } else if r == 0 || u == 0 {
            Some(r.cmp(&u))
        } else {
            None
        };
        if let Some(order) = order {
            return Ok(if reverse { order.reverse() } else { order });
        }
        (a, b, c, d) = (b, r, d, u);
        reverse = !reverse;
    }
}
pub(crate) fn v11_ratio_cmp(
    a: &ExactRatio,
    b: &ExactRatio,
) -> Result<std::cmp::Ordering, CbPricingError> {
    v11_unsigned_cmp(a.numerator, a.denominator, b.numerator, b.denominator)
}
pub(crate) fn v11_ceil(a: &ExactRatio) -> Result<u128, CbPricingError> {
    let a = a.checked()?;
    v11_add(
        a.numerator / a.denominator,
        u128::from(a.numerator % a.denominator != 0),
    )
}
impl ExactValueV11 {
    pub fn new(numerator: i128, denominator: u128) -> Result<Self, CbPricingError> {
        Self::magnitude(numerator < 0, numerator.unsigned_abs(), denominator)
    }
    fn magnitude(negative: bool, n: u128, d: u128) -> Result<Self, CbPricingError> {
        if d == 0 {
            return Err(invalid("zero exact denominator"));
        }
        let g = inst_gcd(n, d);
        let n = n / g;
        let numerator = if negative && n == (1u128 << 127) {
            i128::MIN
        } else {
            let n = i128::try_from(n).map_err(|_| v11_numeric())?;
            if negative { -n } else { n }
        };
        Ok(Self {
            numerator,
            denominator: d / g,
        })
    }
    pub fn from_fen(fen: Fen) -> Result<Self, CbPricingError> {
        Self::magnitude(false, fen, 1)
    }
    pub fn checked_cmp(&self, b: &Self) -> Result<std::cmp::Ordering, CbPricingError> {
        if self.denominator == 0 || b.denominator == 0 {
            return Err(invalid("zero exact denominator"));
        }
        let a_negative = self.numerator < 0;
        let b_negative = b.numerator < 0;
        if a_negative != b_negative {
            return Ok(if a_negative {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            });
        }
        let order = v11_unsigned_cmp(
            self.numerator.unsigned_abs(),
            self.denominator,
            b.numerator.unsigned_abs(),
            b.denominator,
        )?;
        Ok(if a_negative { order.reverse() } else { order })
    }
    fn add_signed(&self, other: &Self, subtract: bool) -> Result<Self, CbPricingError> {
        let a = Self::new(self.numerator, self.denominator)?;
        let b = Self::new(other.numerator, other.denominator)?;
        let g = inst_gcd(a.denominator, b.denominator);
        let x = v11_mul(a.numerator.unsigned_abs(), b.denominator / g)?;
        let y = v11_mul(b.numerator.unsigned_abs(), a.denominator / g)?;
        let sa = a.numerator < 0;
        let sb = (b.numerator < 0) ^ subtract;
        let (negative, n) = if sa == sb {
            (sa, v11_add(x, y)?)
        } else if x >= y {
            (sa, x - y)
        } else {
            (sb, y - x)
        };
        Self::magnitude(negative, n, v11_mul(a.denominator, b.denominator / g)?)
    }
    pub fn checked_add(&self, other: &Self) -> Result<Self, CbPricingError> {
        self.add_signed(other, false)
    }
    pub fn checked_sub(&self, other: &Self) -> Result<Self, CbPricingError> {
        self.add_signed(other, true)
    }
    pub fn checked_mul(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = ExactRatio::new(other.numerator.unsigned_abs(), other.denominator)?;
        let g = inst_gcd(a.numerator, b.denominator);
        let h = inst_gcd(b.numerator, a.denominator);
        Self::magnitude(
            (self.numerator < 0) ^ (other.numerator < 0),
            v11_mul(a.numerator / g, b.numerator / h)?,
            v11_mul(a.denominator / h, b.denominator / g)?,
        )
    }
    pub fn checked_div(&self, other: &Self) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = ExactRatio::new(other.numerator.unsigned_abs(), other.denominator)?;
        if b.numerator == 0 {
            return Err(invalid("exact division by zero"));
        }
        let g = inst_gcd(a.numerator, b.numerator);
        let h = inst_gcd(b.denominator, a.denominator);
        Self::magnitude(
            (self.numerator < 0) ^ (other.numerator < 0),
            v11_mul(a.numerator / g, b.denominator / h)?,
            v11_mul(a.denominator / h, b.numerator / g)?,
        )
    }
    pub(crate) fn scale(&self, b: &ExactRatio) -> Result<Self, CbPricingError> {
        let a = ExactRatio::new(self.numerator.unsigned_abs(), self.denominator)?;
        let b = b.checked()?;
        let g = inst_gcd(a.numerator, b.denominator);
        let h = inst_gcd(b.numerator, a.denominator);
        Self::magnitude(
            self.numerator < 0,
            v11_mul(a.numerator / g, b.numerator / h)?,
            v11_mul(a.denominator / h, b.denominator / g)?,
        )
    }
}
fn v11_gain(b: &ExactValueV11, v: &ExactValueV11) -> Result<ExactRatio, CbPricingError> {
    if b.checked_cmp(v)? != std::cmp::Ordering::Greater {
        return Ok(ExactRatio::integer(0));
    }
    let g = inst_gcd(b.denominator, v.denominator);
    let x = v11_mul(b.numerator.unsigned_abs(), v.denominator / g)?;
    let y = v11_mul(v.numerator.unsigned_abs(), b.denominator / g)?;
    let n = if b.numerator >= 0 && v.numerator < 0 {
        v11_add(x, y)?
    } else if b.numerator < 0 {
        y - x
    } else {
        x - y
    };
    ExactRatio::new(n, v11_mul(b.denominator, v.denominator / g)?)
}

pub(crate) type V11Values = BTreeMap<ActorIdV11, ExactValueV11>;
pub(crate) trait V11Game {
    type State: Clone;
    fn initial(&self) -> Self::State;
    fn initial_history(&self) -> HistoryV11 {
        Vec::new()
    }
    fn len(&self) -> usize;
    fn at(&self, n: usize) -> &InstitutionalInstant;
    fn edges(&self, n: usize) -> &[ExactEdgeV11];
    fn stages(&self, n: usize) -> usize;
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>);
    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError>;
    fn action(
        &self,
        state: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError>;
    fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError>;
    fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError>;
    fn actors(&self) -> Vec<ActorIdV11>;
    fn validate_node(&self, _: usize) -> Result<(), CbPricingError> {
        Ok(())
    }
}
struct V11Tree {
    history: HistoryV11,
    decision: Option<DecisionKeyV11>,
    children: Vec<(String, ExactRatio, usize)>,
    value: Option<V11Values>,
}
struct V11Build<'a, G> {
    game: &'a G,
    limits: &'a ExactVerifyConfigV11,
    tree: Vec<V11Tree>,
    actions: usize,
    uncovered: HistoryV11,
}
impl<G: V11Game> V11Build<'_, G> {
    fn walk(
        &mut self,
        state: G::State,
        n: usize,
        stage: usize,
        history: HistoryV11,
        depth: usize,
    ) -> Result<Option<usize>, CbPricingError> {
        self.uncovered = history.clone();
        if self.tree.len() >= self.limits.max_histories || depth > self.limits.max_depth {
            return Err(CbPricingError::ResourceLimit(
                "V11 history/depth budget".into(),
            ));
        }
        let index = self.tree.len();
        self.tree.push(V11Tree {
            history: history.clone(),
            decision: None,
            children: vec![],
            value: None,
        });
        if stage < self.game.stages(n) {
            let (actor, menu) = self.game.menu(n, stage);
            let actor = actor.clone();
            let mut menu = menu
                .into_iter()
                .enumerate()
                .map(|(i, id)| (id.to_string(), i))
                .collect::<Vec<_>>();
            menu.sort();
            self.tree[index].decision = Some(DecisionKeyV11 {
                history: history.clone(),
                node: n,
                stage,
                actor: actor.clone(),
            });
            for (id, a) in menu {
                self.actions = self.actions.checked_add(1).ok_or_else(v11_numeric)?;
                if self.actions > self.limits.max_action_evaluations {
                    return Err(CbPricingError::ResourceLimit("V11 action budget".into()));
                }
                let next = match self.game.action(&state, n, stage, a) {
                    Ok(s) => s,
                    Err(e) if is_infeasible_institutional(&e) => continue,
                    Err(e) => return Err(e),
                };
                let mut path = history.clone();
                path.push(HistoryStepV11::Choose {
                    node: n,
                    stage,
                    actor: actor.clone(),
                    action_id: id.clone(),
                });
                if let Some(child) = self.walk(next, n, stage + 1, path, depth + 1)? {
                    self.tree[index]
                        .children
                        .push((id, ExactRatio::integer(1), child));
                }
            }
            if self.tree[index].children.is_empty() {
                if stage == 0 {
                    return Err(v11_tail("empty feasible menu"));
                }
                self.tree.truncate(index);
                return Ok(None);
            }
        } else {
            let state = match self.game.finish(&state, n) {
                Ok(state) => state,
                Err(e) if is_infeasible_institutional(&e) => {
                    self.tree.truncate(index);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            };
            if self.game.edges(n).is_empty() {
                let values = self.game.terminal(&state, n)?;
                let actors: BTreeSet<_> = self.game.actors().into_iter().collect();
                if values.keys().cloned().collect::<BTreeSet<_>>() != actors {
                    return Err(invalid("exact terminal actor/payoff set is incomplete"));
                }
                for value in values.values() {
                    ExactValueV11::new(value.numerator, value.denominator)?;
                }
                self.tree[index].value = Some(values);
            } else {
                let mut edges = self.game.edges(n).to_vec();
                edges.sort_by_key(|e| e.child);
                for e in edges {
                    if e.probability.numerator == 0 {
                        continue;
                    }
                    let mut path = history.clone();
                    path.push(HistoryStepV11::Arrive { node: e.child });
                    self.uncovered = path.clone();
                    let child_state = self.game.enter(&state, e.child)?;
                    let child = self
                        .walk(child_state, e.child, 0, path, depth + 1)?
                        .ok_or_else(|| v11_tail("empty feasible menu"))?;
                    self.tree[index].children.push((
                        String::new(),
                        e.probability.times(&e.discount)?,
                        child,
                    ));
                }
            }
        }
        Ok(Some(index))
    }
}
fn v11_geometry<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
) -> Result<(), CbPricingError> {
    limits.epsilon_fen.checked()?;
    if game.len() == 0 || limits.max_depth == 0 || limits.max_depth > 256 || max_menu == 0 {
        return Err(invalid("invalid exact game geometry"));
    }
    let declared = game.actors();
    let actors: BTreeSet<_> = declared.iter().cloned().collect();
    if actors.len() != declared.len() || actors.iter().any(|a| a.0.is_empty()) {
        return Err(invalid("duplicate or empty exact game actor"));
    }
    for n in 0..game.len() {
        if game.stages(n) > 128 {
            return Err(CbPricingError::ResourceLimit("V11 stage budget".into()));
        }
        let mut probability = ExactRatio::integer(0);
        let mut children = BTreeSet::new();
        for e in game.edges(n) {
            e.probability.checked()?;
            e.discount.checked()?;
            if e.child >= game.len()
                || e.child == n
                || game.at(e.child) <= game.at(n)
                || e.discount.numerator == 0
                || !children.insert(e.child)
            {
                return Err(invalid("invalid exact chance edge/time/discount"));
            }
            probability = probability.plus(&e.probability)?;
        }
        if !game.edges(n).is_empty() && probability != ExactRatio::integer(1) {
            return Err(invalid("exact probabilities must sum to one"));
        }
        game.validate_node(n)?;
        for k in 0..game.stages(n) {
            let (actor, menu) = game.menu(n, k);
            if actor.0.is_empty() || !actors.contains(actor) {
                return Err(invalid("undeclared or invalid exact actor"));
            }
            if menu.len() > max_menu {
                return Err(CbPricingError::ResourceLimit("V11 menu budget".into()));
            }
            inst_unique(menu)?;
        }
    }
    Ok(())
}
fn v11_value(values: &V11Values, actor: &ActorIdV11) -> ExactValueV11 {
    values.get(actor).cloned().unwrap_or(ExactValueV11 {
        numerator: 0,
        denominator: 1,
    })
}
fn v11_weighted(tree: &V11Tree, values: &[V11Values]) -> Result<V11Values, CbPricingError> {
    let mut result = BTreeMap::new();
    for (_, weight, child) in &tree.children {
        for (actor, value) in &values[*child] {
            let old = v11_value(&result, actor);
            result.insert(actor.clone(), old.checked_add(&value.scale(weight)?)?);
        }
    }
    Ok(result)
}
pub(crate) fn v11_solve<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
) -> Result<ExactGameResultV11, CbPricingError> {
    v11_geometry(game, limits, max_menu)?;
    let mut b = V11Build {
        game,
        limits,
        tree: vec![],
        actions: 0,
        uncovered: vec![],
    };
    let mut root = game.initial_history();
    root.push(HistoryStepV11::Arrive { node: 0 });
    b.walk(game.enter(&game.initial(), 0)?, 0, 0, root, 0)?
        .ok_or_else(|| v11_tail("empty feasible menu"))?;
    let mut values = vec![V11Values::new(); b.tree.len()];
    let mut policy = ExactProfileV11 {
        choices: BTreeMap::new(),
    };
    for (i, t) in b.tree.iter().enumerate().rev() {
        values[i] = if let Some(v) = &t.value {
            v.clone()
        } else if let Some(key) = &t.decision {
            let mut best = &t.children[0];
            for c in &t.children[1..] {
                if v11_value(&values[c.2], &key.actor)
                    .checked_cmp(&v11_value(&values[best.2], &key.actor))?
                    .is_gt()
                {
                    best = c;
                }
            }
            policy.choices.insert(key.clone(), best.0.clone());
            values[best.2].clone()
        } else {
            v11_weighted(t, &values)?
        };
    }
    Ok(ExactGameResultV11 {
        values_fen: values.remove(0),
        policy,
        explored_histories: b.tree.len(),
        certificate: None,
    })
}
pub(crate) fn v11_verify<G: V11Game>(
    game: &G,
    limits: &ExactVerifyConfigV11,
    max_menu: usize,
    profile: &ExactProfileV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    match v11_geometry(game, limits, max_menu) {
        Ok(()) => {}
        Err(CbPricingError::ResourceLimit(reason)) => {
            return Ok(ExactCertificateV11 {
                coverage: ExactCoverageV11::Incomplete {
                    reason,
                    first_uncovered: vec![HistoryStepV11::Arrive { node: 0 }],
                },
                scope: limits.scope,
                actors: vec![],
                epsilon_equilibrium: None,
                histories_checked: 0,
                action_evaluations: 0,
            });
        }
        Err(error) => return Err(error),
    }
    let mut root = game.initial_history();
    root.push(HistoryStepV11::Arrive { node: 0 });
    let mut b = V11Build {
        game,
        limits,
        tree: vec![],
        actions: 0,
        uncovered: root.clone(),
    };
    let built = game
        .enter(&game.initial(), 0)
        .and_then(|s| b.walk(s, 0, 0, root.clone(), 0))
        .and_then(|root| root.ok_or_else(|| v11_tail("empty feasible menu")));
    let incomplete = |reason: String, history, histories, actions| ExactCertificateV11 {
        coverage: ExactCoverageV11::Incomplete {
            reason,
            first_uncovered: history,
        },
        scope: limits.scope,
        actors: vec![],
        epsilon_equilibrium: None,
        histories_checked: histories,
        action_evaluations: actions,
    };
    match built {
        Ok(_) => {}
        Err(CbPricingError::UnsupportedClause(reason) | CbPricingError::ResourceLimit(reason)) => {
            return Ok(incomplete(reason, b.uncovered, b.tree.len(), b.actions));
        }
        Err(e) => return Err(e),
    }
    let tree = b.tree;
    let keys: BTreeSet<_> = tree.iter().filter_map(|t| t.decision.as_ref()).collect();
    if profile.choices.keys().any(|key| !keys.contains(key)) {
        return Err(invalid("extraneous exact policy key"));
    }
    let mut chosen = vec![0; tree.len()];
    for (i, t) in tree.iter().enumerate() {
        if let Some(key) = &t.decision {
            let Some(child) = profile
                .choices
                .get(key)
                .and_then(|id| t.children.iter().position(|c| &c.0 == id))
            else {
                return Ok(incomplete(
                    "missing or infeasible history policy".into(),
                    t.history.clone(),
                    tree.len(),
                    b.actions,
                ));
            };
            chosen[i] = child;
        }
    }
    let mut incumbent = vec![V11Values::new(); tree.len()];
    for (i, t) in tree.iter().enumerate().rev() {
        incumbent[i] = if let Some(v) = &t.value {
            v.clone()
        } else if t.decision.is_some() {
            incumbent[t.children[chosen[i]].2].clone()
        } else {
            v11_weighted(t, &incumbent)?
        };
    }
    let mut actors = game.actors();
    actors.sort();
    actors.dedup();
    let mut deviations = vec![];
    let mut equilibrium = true;
    for actor in actors {
        let mut response = vec![V11Values::new(); tree.len()];
        let mut best_choices = chosen.clone();
        for (i, t) in tree.iter().enumerate().rev() {
            response[i] = if let Some(v) = &t.value {
                v.clone()
            } else if let Some(key) = &t.decision {
                if key.actor == actor {
                    best_choices[i] = 0;
                    for (j, c) in t.children.iter().enumerate().skip(1) {
                        if v11_value(&response[c.2], &actor)
                            .checked_cmp(&v11_value(
                                &response[t.children[best_choices[i]].2],
                                &actor,
                            ))?
                            .is_gt()
                        {
                            best_choices[i] = j;
                        }
                    }
                }
                response[t.children[best_choices[i]].2].clone()
            } else {
                v11_weighted(t, &response)?
            };
        }
        let v = v11_value(&incumbent[0], &actor);
        let best = v11_value(&response[0], &actor);
        let root_gain = v11_gain(&best, &v)?;
        let mut max_gain = root_gain.clone();
        let mut start = 0;
        if matches!(
            limits.scope,
            CertificateScopeV11::RootAndEveryFeasibleSubgame
        ) {
            for i in 0..tree.len() {
                let gain = v11_gain(
                    &v11_value(&response[i], &actor),
                    &v11_value(&incumbent[i], &actor),
                )?;
                if v11_ratio_cmp(&gain, &max_gain)?.is_gt() {
                    max_gain = gain;
                    start = i;
                }
            }
        }
        equilibrium &= !v11_ratio_cmp(&max_gain, &limits.epsilon_fen)?.is_gt();
        let mut changes = BTreeMap::new();
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let t = &tree[i];
            if let Some(key) = &t.decision {
                let c = &t.children[best_choices[i]];
                if key.actor == actor && best_choices[i] != chosen[i] {
                    changes.insert(key.clone(), c.0.clone());
                }
                stack.push(c.2);
            } else {
                stack.extend(t.children.iter().rev().map(|c| c.2));
            }
        }
        deviations.push(ExactDeviationV11 {
            actor,
            incumbent_root_fen: v,
            best_response_root_fen: best,
            root_gain_fen: root_gain,
            max_subgame_gain_fen: max_gain,
            witness_start: tree[start].history.clone(),
            changed_strategy: ExactProfileV11 { choices: changes },
        });
    }
    Ok(ExactCertificateV11 {
        coverage: ExactCoverageV11::Complete,
        scope: limits.scope,
        actors: deviations,
        epsilon_equilibrium: Some(equilibrium),
        histories_checked: tree.len(),
        action_evaluations: b.actions,
    })
}

fn joint_cash(s: &DualCbEbStateV11) -> Result<Fen, CbPricingError> {
    v11_sum(
        s.actor_cash_fen
            .values()
            .copied()
            .chain([s.issuer_cash_fen, s.trust_cash_fen]),
    )
}
fn joint_validate(cfg: &DualCbEbConfigV11, s: &DualCbEbStateV11) -> Result<(), CbPricingError> {
    cfg.lawful_reset_floor_fen.checked()?;
    let fraction = cfg.control_vote_fraction.checked()?;
    if fraction.numerator > fraction.denominator
        || cfg.record_at > cfg.recusal_at
        || cfg.recusal_at > cfg.meeting_at
        || cfg.initial_listed_shares == 0
        || cfg.cb_principal_per_unit_fen == 0
        || cfg.eb_principal_per_unit_fen == 0
        || cfg.eb_exchange_price_fen == 0
        || s.cb_strike_fen == 0
        || cfg.trust_id.is_empty()
    {
        return Err(invalid("invalid joint ledger/legal terms"));
    }
    for actor in [&cfg.controller, &cfg.eb_sponsor, &cfg.trustee]
        .into_iter()
        .chain(s.cb_units.keys())
        .chain(s.eb_units.keys())
        .chain(
            s.share_lots
                .iter()
                .flat_map(|l| [&l.registered_holder, &l.residual_owner]),
        )
    {
        if actor.0.is_empty() || !s.actor_cash_fen.contains_key(actor) {
            return Err(invalid("joint actor lacks a unique cash account"));
        }
    }
    inst_unique(s.share_lots.iter().map(|l| l.lot_id.as_str()))?;
    inst_unique(s.pending_deliveries.iter().map(|d| d.delivery_id.as_str()))?;
    inst_unique(cfg.facilities.iter().map(|f| f.facility_id.as_str()))?;
    inst_unique(s.facilities.iter().map(|f| f.offer.facility_id.as_str()))?;
    inst_unique(cfg.vote_mandates.iter().map(|m| m.lot_id.as_str()))?;
    inst_unique(cfg.vote_mandates.iter().map(|m| m.source_id.as_str()))?;
    if s.share_lots
        .iter()
        .any(|l| l.transferable_from < l.registered_at.date)
    {
        return Err(invalid("joint transferability precedes registration"));
    }
    if let Some(v) = &s.vote_snapshot {
        if v.record_at != cfg.record_at
            || v.recusal_at != cfg.recusal_at
            || v.record_votes_by_owner_actor.keys().any(|(owner, actor)| {
                !s.actor_cash_fen.contains_key(owner) || !s.actor_cash_fen.contains_key(actor)
            })
            || v.recused_owners
                .iter()
                .any(|a| !s.actor_cash_fen.contains_key(a))
        {
            return Err(invalid("unbound frozen vote snapshot"));
        }
        if v.record_at == v.recusal_at
            || s.last_processed
                .as_ref()
                .is_some_and(|at| at >= &v.recusal_at)
        {
            let mut eligible = BTreeMap::<ActorIdV11, u64>::new();
            for ((owner, actor), q) in &v.record_votes_by_owner_actor {
                if !v.recused_owners.contains(owner) {
                    let amount = eligible.entry(actor.clone()).or_default();
                    *amount = amount.checked_add(*q).ok_or_else(v11_numeric)?;
                }
            }
            if eligible != v.votes_by_actor
                || v.ballots
                    .keys()
                    .any(|a| eligible.get(a).copied().unwrap_or(0) == 0)
            {
                return Err(invalid("frozen votes disagree with recusal mandate"));
            }
        }
    }
    let pending_cb = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| u128::from(d.shares)),
    )?;
    let pending_eb = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::EbExistingTrust))
            .map(|d| u128::from(d.bond_units)),
    )?;
    if v11_add(
        v11_sum(s.share_lots.iter().map(|l| u128::from(l.shares)))?,
        pending_cb,
    )? != v11_add(
        u128::from(cfg.initial_listed_shares),
        u128::from(s.issued_cb_conversion_shares),
    )? || v11_add(
        v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
        u128::from(s.retired_cb_units),
    )? != u128::from(cfg.issued_cb_units)
        || v11_add(
            v11_add(
                v11_sum(s.eb_units.values().map(|q| u128::from(*q)))?,
                pending_eb,
            )?,
            u128::from(s.retired_eb_units),
        )? != u128::from(cfg.issued_eb_units)
    {
        return Err(invalid("joint title/debt register does not close"));
    }
    let delivered_cb = v11_sum(
        s.share_lots
            .iter()
            .filter(|l| {
                l.lot_id.starts_with("cb:")
                    && !cfg
                        .initial
                        .share_lots
                        .iter()
                        .any(|old| old.lot_id == l.lot_id)
            })
            .map(|l| u128::from(l.shares)),
    )?;
    let initial_pending = v11_sum(
        cfg.initial
            .pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| u128::from(d.shares)),
    )?;
    let initial_delivered = v11_sub(
        u128::from(cfg.initial.issued_cb_conversion_shares),
        initial_pending,
    )?;
    if v11_add(v11_add(delivered_cb, pending_cb)?, initial_delivered)?
        != u128::from(s.issued_cb_conversion_shares)
    {
        return Err(invalid("CB conversion title does not close"));
    }
    let mut reserved = BTreeMap::<String, u128>::new();
    for d in &s.pending_deliveries {
        if !s.actor_cash_fen.contains_key(&d.owner)
            || d.register_at < d.elected_at
            || d.sale_from < d.register_at.date
            || d.bond_units == 0
        {
            return Err(invalid("invalid joint delivery clock/owner"));
        }
        let cb = matches!(d.kind, JointDeliveryKindV11::CbNewIssue);
        if d.principal_fen
            != v11_mul(
                u128::from(d.bond_units),
                if cb {
                    cfg.cb_principal_per_unit_fen
                } else {
                    cfg.eb_principal_per_unit_fen
                },
            )?
            || d.remainder_fen > d.principal_fen
            || (!cb
                && v11_add(
                    v11_mul(u128::from(d.shares), cfg.eb_exchange_price_fen)?,
                    d.remainder_fen,
                )? != d.principal_fen)
        {
            return Err(invalid("delivery frozen principal basis mismatch"));
        }
        inst_unique(d.source_lots.iter().map(|(id, _)| id.as_str()))?;
        if matches!(d.kind, JointDeliveryKindV11::CbNewIssue) {
            // The only V11 reset becomes effective after the configured meeting.
            let admissible = [cfg.initial.cb_strike_fen, s.cb_strike_fen];
            let valid = admissible.into_iter().any(|k| {
                k > 0
                    && (k == cfg.initial.cb_strike_fen || d.elected_at > cfg.meeting_at)
                    && d.principal_fen / k == u128::from(d.shares)
                    && d.principal_fen % k == d.remainder_fen
                    && (k == cfg.initial.cb_strike_fen
                        || v11_ratio_cmp(&ExactRatio::integer(k), &cfg.lawful_reset_floor_fen)
                            .is_ok_and(|o| !o.is_lt()))
            });
            if !valid {
                return Err(invalid("CB delivery lacks an admissible frozen strike"));
            }
            if !d.source_lots.is_empty() {
                return Err(invalid("CB issuance cannot consume trust title"));
            }
        } else {
            if v11_sum(d.source_lots.iter().map(|(_, q)| u128::from(*q)))? != u128::from(d.shares) {
                return Err(invalid("EB reservation does not close"));
            }
            for (id, q) in &d.source_lots {
                let l = s
                    .share_lots
                    .iter()
                    .find(|l| l.lot_id == *id)
                    .ok_or_else(|| invalid("missing reserved trust lot"))?;
                if l.encumbrance
                    != (JointEncumbranceV11::EbTrust {
                        trust_id: cfg.trust_id.clone(),
                    })
                {
                    return Err(invalid("EB reservation outside its trust"));
                }
                let total = reserved.entry(id.clone()).or_default();
                *total = v11_add(*total, u128::from(*q))?;
                if *total > u128::from(l.shares) {
                    return Err(invalid("duplicate/oversized EB reservation"));
                }
            }
        }
    }
    for l in &s.share_lots {
        match &l.encumbrance {
            JointEncumbranceV11::SponsorPledge { facility_id } => {
                if !s.facilities.iter().any(|d| {
                    d.offer.facility_id == *facility_id
                        && d.outstanding_fen > 0
                        && d.offer.collateral_lots.contains(&l.lot_id)
                        && d.offer.borrower == l.residual_owner
                }) {
                    return Err(invalid("pledge lacks a live facility identity"));
                }
            }
            JointEncumbranceV11::EbTrust { trust_id }
                if trust_id != &cfg.trust_id || l.registered_holder != cfg.trustee =>
            {
                return Err(invalid("wrong trust or nominal trustee"));
            }
            _ => {}
        }
    }
    for d in &s.facilities {
        if d.outstanding_fen > 0 {
            if d.outstanding_fen != d.offer.repayment_fen {
                return Err(invalid("unsupported partial facility liability"));
            }
            for id in &d.offer.collateral_lots {
                if !s.share_lots.iter().any(|l| {
                    l.lot_id == *id
                        && l.encumbrance
                            == (JointEncumbranceV11::SponsorPledge {
                                facility_id: d.offer.facility_id.clone(),
                            })
                }) {
                    return Err(invalid("facility lacks exclusive pledged collateral"));
                }
            }
        }
    }
    for f in cfg
        .facilities
        .iter()
        .chain(s.facilities.iter().map(|d| &d.offer))
    {
        let ltv = f.max_ltv.checked()?;
        if ltv.numerator > ltv.denominator
            || f.advance_fen == 0
            || f.repayment_at <= f.funding_at
            || f.repayment_fen < f.advance_fen
            || f.borrower != cfg.eb_sponsor
            || f.lender == f.borrower
            || !s.actor_cash_fen.contains_key(&f.lender)
            || f.collateral_lots.is_empty()
        {
            return Err(invalid("invalid joint facility"));
        }
        inst_unique(f.collateral_lots.iter().map(String::as_str))?;
    }
    joint_cash(s)?;
    Ok(())
}
fn joint_contracts(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
) -> Result<(), CbPricingError> {
    for (c, face) in [
        (cb, cfg.cb_principal_per_unit_fen),
        (eb, cfg.eb_principal_per_unit_fen),
    ] {
        lending_nominal_ratio(c)?;
        let spec = &c.spec.spec;
        if inst_decimal(spec.face_per_unit)?.times(&ExactRatio::integer(100))?
            != ExactRatio::integer(face)
            || !spec.coupons.is_empty()
            || !spec.corporate_actions.is_empty()
            || !spec.holder_puts.is_empty()
            || !spec.issuer_calls.is_empty()
            || spec.make_whole.is_some()
            || spec.maturity_redemption_pct != 100.0
            || spec.conversion.mandatory_conversion_date.is_some()
            || spec.default_terms.default_date.is_some()
            || spec.credit_support.guarantor.is_some()
            || (spec.instrument_class != InstrumentClass::Exchangeable
                && spec.credit_support.secured)
            || !spec.conversion.fractional_cash_in_lieu
            || !spec.conversion_settlement.fractional_cash_in_lieu
            || spec.currency != crate::Currency::Cny
        {
            return Err(CbPricingError::UnsupportedClause("V11 joint game requires nominal par, coupon-free fen contracts without other cash clauses".into()));
        }
    }
    if !matches!(
        cb.spec.spec.instrument_class,
        InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
    ) || eb.spec.spec.instrument_class != InstrumentClass::Exchangeable
        || cb.valuation_date != eb.valuation_date
        || cb.spec.spec.venue != eb.spec.spec.venue
    {
        return Err(invalid("joint CB/EB identity mismatch"));
    }
    joint_validate(cfg, &cfg.initial)
}
fn joint_mark(cfg: &DualCbEbConfigV11, s: &DualCbEbStateV11) -> Result<ExactRatio, CbPricingError> {
    let live = v11_mul(
        v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
        cfg.cb_principal_per_unit_fen,
    )?;
    let remainder = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| d.remainder_fen),
    )?;
    let liabilities = v11_add(live, remainder)?;
    let assets = v11_add(s.issuer_cash_fen, s.issuer_noncash_value_fen)?;
    ExactRatio::new(
        assets.saturating_sub(liabilities),
        v11_add(
            u128::from(cfg.initial_listed_shares),
            u128::from(s.issued_cb_conversion_shares),
        )?,
    )
}
fn joint_credit(
    s: &mut DualCbEbStateV11,
    actor: &ActorIdV11,
    cash: Fen,
) -> Result<(), CbPricingError> {
    let balance = s
        .actor_cash_fen
        .get_mut(actor)
        .ok_or_else(|| invalid("unknown joint cash actor"))?;
    *balance = v11_add(*balance, cash)?;
    Ok(())
}
fn joint_settle(
    s: &mut DualCbEbStateV11,
    cfg: &DualCbEbConfigV11,
    node: &DualCbEbNodeV11,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<(), CbPricingError> {
    let mut pending = std::mem::take(&mut s.pending_deliveries);
    pending.sort_by(|a, b| a.delivery_id.cmp(&b.delivery_id));
    for d in pending {
        let cb = matches!(d.kind, JointDeliveryKindV11::CbNewIssue);
        let account = if cb {
            &mut s.issuer_cash_fen
        } else {
            &mut s.trust_cash_fen
        };
        if d.register_at > node.at
            || !node.securities_open
            || (d.remainder_fen > 0 && (!node.cash_open || *account < d.remainder_fen))
        {
            s.pending_deliveries.push(d);
            continue;
        }
        if !cb
            && d.source_lots.iter().any(|(id, _)| {
                s.share_lots.iter().any(|l| {
                    l.lot_id == *id && (l.judicially_blocked || l.transferable_from > node.at.date)
                })
            })
        {
            s.pending_deliveries.push(d);
            continue;
        }
        *account -= d.remainder_fen;
        joint_credit(s, &d.owner, d.remainder_fen)?;
        for (id, q) in &d.source_lots {
            let l = s
                .share_lots
                .iter_mut()
                .find(|l| l.lot_id == *id)
                .ok_or_else(|| invalid("missing delivery lot"))?;
            l.shares = l.shares.checked_sub(*q).ok_or_else(v11_numeric)?;
        }
        if !cb {
            s.retired_eb_units = s
                .retired_eb_units
                .checked_add(d.bond_units)
                .ok_or_else(v11_numeric)?;
        }
        s.share_lots.push(JointShareLotV11 {
            lot_id: d.delivery_id,
            registered_holder: d.owner.clone(),
            residual_owner: d.owner,
            shares: d.shares,
            registered_at: node.at.clone(),
            transferable_from: d
                .sale_from
                .max(calendar.advance_business_days(node.at.date, 1)?),
            encumbrance: JointEncumbranceV11::Free,
            judicially_blocked: false,
        });
    }
    if s.retired_eb_units == cfg.issued_eb_units {
        for l in &mut s.share_lots {
            if matches!(&l.encumbrance, JointEncumbranceV11::EbTrust { trust_id } if trust_id == &cfg.trust_id)
            {
                l.encumbrance = JointEncumbranceV11::Free;
                l.registered_holder = l.residual_owner.clone();
            }
        }
        if node.cash_open {
            let cash = s.trust_cash_fen;
            s.trust_cash_fen = 0;
            joint_credit(s, &cfg.eb_sponsor, cash)?;
        }
    }
    Ok(())
}
fn joint_mandatory(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    maturity_cutoff: [bool; 2],
) -> Result<(), CbPricingError> {
    let cb_due = node.at.date >= lending_maturity(cb)?.0 && maturity_cutoff[0];
    let eb_due = node.at.date >= lending_maturity(eb)?.0 && maturity_cutoff[1];
    let cb_cash = if cb_due {
        v11_mul(
            v11_sum(s.cb_units.values().map(|q| u128::from(*q)))?,
            cfg.cb_principal_per_unit_fen,
        )?
    } else {
        0
    };
    let eb_cash = if eb_due {
        v11_mul(
            v11_sum(s.eb_units.values().map(|q| u128::from(*q)))?,
            cfg.eb_principal_per_unit_fen,
        )?
    } else {
        0
    };
    // Cash reserved for owned remainders is not available to another due obligation.
    let cb_reserved = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::CbNewIssue))
            .map(|d| d.remainder_fen),
    )?;
    let eb_reserved = v11_sum(
        s.pending_deliveries
            .iter()
            .filter(|d| matches!(d.kind, JointDeliveryKindV11::EbExistingTrust))
            .map(|d| d.remainder_fen),
    )?;
    if (cb_cash > 0 || eb_cash > 0) && !node.cash_open
        || (cb_cash > 0 && v11_add(cb_cash, cb_reserved)? > s.issuer_cash_fen)
        || (eb_cash > 0 && v11_add(eb_cash, eb_reserved)? > s.trust_cash_fen)
    {
        return Err(v11_tail(
            "mandatory CB/EB cash requires funded insolvency continuation",
        ));
    }
    for d in &s.facilities {
        if d.outstanding_fen > 0
            && d.offer.repayment_at <= node.at
            && (!node.cash_open || s.actor_cash_fen[&d.offer.borrower] < d.outstanding_fen)
        {
            return Err(v11_tail(
                "mandatory facility cannot be funded by a noncash mark",
            ));
        }
    }
    for (is_cb, due, cash) in [(true, cb_due, cb_cash), (false, eb_due, eb_cash)] {
        if !due || cash == 0 {
            continue;
        }
        let units = if is_cb {
            std::mem::take(&mut s.cb_units)
        } else {
            std::mem::take(&mut s.eb_units)
        };
        for (a, q) in units {
            joint_credit(
                s,
                &a,
                v11_mul(
                    u128::from(q),
                    if is_cb {
                        cfg.cb_principal_per_unit_fen
                    } else {
                        cfg.eb_principal_per_unit_fen
                    },
                )?,
            )?;
            let retired = if is_cb {
                &mut s.retired_cb_units
            } else {
                &mut s.retired_eb_units
            };
            *retired = retired.checked_add(q).ok_or_else(v11_numeric)?;
        }
        if is_cb {
            s.issuer_cash_fen -= cash;
        } else {
            s.trust_cash_fen -= cash;
        }
    }
    let due = s
        .facilities
        .iter()
        .filter(|d| d.outstanding_fen > 0 && d.offer.repayment_at <= node.at)
        .map(|d| d.offer.facility_id.clone())
        .collect::<Vec<_>>();
    for id in due {
        joint_repay(s, node, &id, true)?;
    }
    Ok(())
}
fn joint_repay(
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    id: &str,
    mandatory: bool,
) -> Result<(), CbPricingError> {
    let i = s
        .facilities
        .iter()
        .position(|d| d.offer.facility_id == id && d.outstanding_fen > 0)
        .ok_or_else(|| inst_action("unknown live facility"))?;
    let d = s.facilities[i].clone();
    if !node.cash_open || s.actor_cash_fen[&d.offer.borrower] < d.outstanding_fen {
        return Err(if mandatory {
            v11_tail("mandatory facility shortfall")
        } else {
            inst_action("unfunded facility repayment")
        });
    }
    *s.actor_cash_fen
        .get_mut(&d.offer.borrower)
        .expect("validated actor") -= d.outstanding_fen;
    joint_credit(s, &d.offer.lender, d.outstanding_fen)?;
    s.facilities[i].outstanding_fen = 0;
    for l in &mut s.share_lots {
        if l.encumbrance
            == (JointEncumbranceV11::SponsorPledge {
                facility_id: id.into(),
            })
        {
            l.encumbrance = JointEncumbranceV11::Free;
        }
    }
    Ok(())
}
fn joint_enter(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
) -> Result<DualCbEbStateV11, CbPricingError> {
    joint_validate(cfg, input)?;
    if input.last_processed.as_ref().is_some_and(|t| t >= &node.at)
        || node.at.date < cb.valuation_date
        || ((node.cash_open || node.securities_open)
            && !cb.calendar.is_business_day(node.at.date)?)
    {
        return Err(invalid("invalid joint time/settlement calendar"));
    }
    for t in [&cfg.record_at, &cfg.recusal_at, &cfg.meeting_at] {
        let recorded = input
            .vote_snapshot
            .as_ref()
            .is_some_and(|v| v.record_at == cfg.record_at && v.recusal_at == cfg.recusal_at)
            && (t == &cfg.record_at || t == &cfg.recusal_at);
        if !recorded && input.last_processed.as_ref().is_none_or(|last| last < t) && t < &node.at {
            return Err(v11_tail("missing vote record/recusal/meeting instant"));
        }
    }
    if (node.at.date > lending_maturity(cb)?.0 && s_live(&input.cb_units))
        || (node.at.date > lending_maturity(eb)?.0 && s_live(&input.eb_units))
    {
        return Err(v11_tail("overdue live root or skipped maturity"));
    }
    if input.share_lots.iter().any(|l| l.registered_at > node.at) {
        return Err(invalid("unregistered title must remain a pending delivery"));
    }
    if input.pending_deliveries.iter().any(|d| {
        input
            .last_processed
            .as_ref()
            .is_none_or(|last| last < &d.register_at)
            && d.register_at < node.at
    }) {
        return Err(v11_tail("skipped mandatory registration instant"));
    }
    for f in &input.facilities {
        if f.outstanding_fen > 0 && f.offer.repayment_at < node.at {
            return Err(v11_tail("skipped mandatory facility repayment"));
        }
    }
    let mut s = input.clone();
    s.issuer_noncash_value_fen = node.issuer_noncash_value_fen;
    joint_mandatory(cb, eb, cfg, &mut s, node, [false; 2])?;
    joint_settle(&mut s, cfg, node, &cb.calendar)?;
    if node.at == cfg.record_at {
        if s.vote_snapshot.is_some() {
            return Err(invalid("duplicate vote record"));
        }
        let mut record = BTreeMap::new();
        for m in &cfg.vote_mandates {
            let l = s
                .share_lots
                .iter()
                .find(|l| l.lot_id == m.lot_id)
                .ok_or_else(|| invalid("unresolved voting mandate lot"))?;
            if m.source_id.is_empty()
                || !s.actor_cash_fen.contains_key(&m.voting_actor)
                || !s.actor_cash_fen.contains_key(&m.recusal_owner)
            {
                return Err(invalid("unresolved vote authority"));
            }
            if l.registered_at <= node.at {
                let q = record
                    .entry((m.recusal_owner.clone(), m.voting_actor.clone()))
                    .or_insert(0u64);
                *q = q.checked_add(l.shares).ok_or_else(v11_numeric)?;
            }
        }
        s.vote_snapshot = Some(JointVoteSnapshotV11 {
            record_at: cfg.record_at.clone(),
            recusal_at: cfg.recusal_at.clone(),
            record_votes_by_owner_actor: record,
            votes_by_actor: BTreeMap::new(),
            recused_owners: BTreeSet::new(),
            ballots: BTreeMap::new(),
        });
    }
    if node.at == cfg.recusal_at {
        let v = s
            .vote_snapshot
            .as_mut()
            .ok_or_else(|| v11_tail("missing voting record"))?;
        v.recused_owners = s
            .cb_units
            .iter()
            .filter(|(_, q)| **q > 0)
            .map(|(a, _)| a.clone())
            .collect();
        for ((owner, actor), q) in &v.record_votes_by_owner_actor {
            if !v.recused_owners.contains(owner) {
                let n = v.votes_by_actor.entry(actor.clone()).or_default();
                *n = n.checked_add(*q).ok_or_else(v11_numeric)?;
            }
        }
    }
    if joint_cash(input)? != joint_cash(&s)? {
        return Err(invalid("joint mandatory cash residual"));
    }
    Ok(s)
}
fn s_live(units: &BTreeMap<ActorIdV11, u64>) -> bool {
    units.values().any(|q| *q > 0)
}
fn joint_action(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    s: &mut DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    actor: &ActorIdV11,
    action: &DualCbEbActionV11,
) -> Result<(), CbPricingError> {
    if !s.actor_cash_fen.contains_key(actor) {
        return Err(invalid("unknown acting entity"));
    }
    match action {
        DualCbEbActionV11::Wait => {}
        DualCbEbActionV11::ProposeReset { strike_fen } => {
            if actor != &cfg.controller
                || node.at > cfg.meeting_at
                || *strike_fen < v11_ceil(&cfg.lawful_reset_floor_fen)?
                || *strike_fen >= s.cb_strike_fen
                || *strike_fen == 0
                || *strike_fen
                    % match cb.spec.spec.conversion_settlement.price_decimals {
                        0 => 100,
                        1 => 10,
                        _ => 1,
                    }
                    != 0
                || s.reset_proposal_fen.is_some()
            {
                return Err(inst_action("reset lacks proposal authority or live bounds"));
            }
            s.reset_proposal_fen = Some(*strike_fen);
        }
        DualCbEbActionV11::VoteReset { approve } => {
            let v = s
                .vote_snapshot
                .as_mut()
                .ok_or_else(|| inst_action("no frozen vote"))?;
            if node.at < cfg.recusal_at
                || node.at > cfg.meeting_at
                || v.votes_by_actor.get(actor).copied().unwrap_or(0) == 0
                || v.ballots.contains_key(actor)
            {
                return Err(inst_action("ineligible/duplicate reset ballot"));
            }
            v.ballots.insert(actor.clone(), *approve);
        }
        DualCbEbActionV11::ConvertCb { units } | DualCbEbActionV11::ExchangeEb { units } => {
            let is_cb = matches!(action, DualCbEbActionV11::ConvertCb { .. });
            let c = if is_cb { cb } else { eb };
            let held = if is_cb {
                &mut s.cb_units
            } else {
                &mut s.eb_units
            };
            let q = held.get(actor).copied().unwrap_or(0);
            if *units == 0
                || *units > q
                || !c.conversion_is_available(node.at.date)
                || !c.calendar.is_business_day(node.at.date)?
                || u128::from(*units)
                    < v11_ceil(&inst_decimal(
                        c.spec
                            .spec
                            .conversion
                            .minimum_units
                            .max(c.spec.spec.conversion_settlement.minimum_units),
                    )?)?
            {
                return Err(inst_action(
                    "unavailable conversion/exchange units or window",
                ));
            }
            let principal = v11_mul(
                u128::from(*units),
                if is_cb {
                    cfg.cb_principal_per_unit_fen
                } else {
                    cfg.eb_principal_per_unit_fen
                },
            )?;
            let strike = if is_cb {
                s.cb_strike_fen
            } else {
                cfg.eb_exchange_price_fen
            };
            let shares = u64::try_from(principal / strike).map_err(|_| v11_numeric())?;
            let mut sources = vec![];
            if !is_cb {
                let mut left = shares;
                let mut lots = s.share_lots.iter().collect::<Vec<_>>();
                lots.sort_by(|a, b| a.lot_id.cmp(&b.lot_id));
                for l in lots {
                    if l.encumbrance
                        != (JointEncumbranceV11::EbTrust {
                            trust_id: cfg.trust_id.clone(),
                        })
                        || l.judicially_blocked
                        || l.registered_at > node.at
                        || l.transferable_from > node.at.date
                    {
                        continue;
                    }
                    let reserved = v11_sum(
                        s.pending_deliveries
                            .iter()
                            .flat_map(|d| &d.source_lots)
                            .filter(|(id, _)| *id == l.lot_id)
                            .map(|(_, q)| u128::from(*q)),
                    )?;
                    let free = u64::try_from(v11_sub(u128::from(l.shares), reserved)?)
                        .map_err(|_| v11_numeric())?;
                    let take = left.min(free);
                    if take > 0 {
                        sources.push((l.lot_id.clone(), take));
                        left -= take;
                    }
                }
                if left > 0 {
                    return Err(inst_action(
                        "insufficient distinct registered trust property",
                    ));
                }
            }
            held.insert(actor.clone(), q - units);
            if is_cb {
                s.retired_cb_units = s
                    .retired_cb_units
                    .checked_add(*units)
                    .ok_or_else(v11_numeric)?;
                s.issued_cb_conversion_shares = s
                    .issued_cb_conversion_shares
                    .checked_add(shares)
                    .ok_or_else(v11_numeric)?;
            }
            let date = c
                .calendar
                .advance_business_days(node.at.date, c.effective_conversion_settlement_lag()?)?;
            let id = format!(
                "{}:{}:{}:{}:{}:{}",
                if is_cb { "cb" } else { "eb" },
                actor.0,
                node.at.date.days(),
                node.at.phase,
                node.at.sequence,
                s.pending_deliveries.len()
            );
            s.pending_deliveries.push(JointDeliveryV11 {
                delivery_id: id,
                owner: actor.clone(),
                kind: if is_cb {
                    JointDeliveryKindV11::CbNewIssue
                } else {
                    JointDeliveryKindV11::EbExistingTrust
                },
                shares,
                source_lots: sources,
                elected_at: node.at.clone(),
                register_at: InstitutionalInstant {
                    date,
                    ..node.at.clone()
                },
                sale_from: c.calendar.advance_business_days(date, 1)?,
                remainder_fen: principal % strike,
                bond_units: *units,
                principal_fen: principal,
            });
        }
        DualCbEbActionV11::TopUpTrust { lot_id } => {
            let l = s
                .share_lots
                .iter_mut()
                .find(|l| l.lot_id == *lot_id)
                .ok_or_else(|| invalid("unknown top-up lot"))?;
            if actor != &cfg.eb_sponsor
                || l.residual_owner != *actor
                || l.encumbrance != JointEncumbranceV11::Free
                || l.judicially_blocked
                || l.registered_at > node.at
                || l.transferable_from > node.at.date
                || !node.securities_open
            {
                return Err(inst_action("unavailable trust top-up title"));
            }
            l.encumbrance = JointEncumbranceV11::EbTrust {
                trust_id: cfg.trust_id.clone(),
            };
            l.registered_holder = cfg.trustee.clone();
        }
        DualCbEbActionV11::RequestFacility { facility_id } => {
            let f = cfg
                .facilities
                .iter()
                .find(|f| f.facility_id == *facility_id)
                .ok_or_else(|| invalid("unknown facility offer"))?;
            if &f.borrower != actor
                || node.at > f.funding_at
                || s.facilities
                    .iter()
                    .any(|d| d.offer.facility_id == *facility_id)
                || !s.requested_facilities.insert(facility_id.clone())
            {
                return Err(inst_action("unavailable/duplicate facility request"));
            }
        }
        DualCbEbActionV11::ConsentFacility {
            facility_id,
            accept,
        } => {
            let f = cfg
                .facilities
                .iter()
                .find(|f| f.facility_id == *facility_id)
                .ok_or_else(|| invalid("unknown facility offer"))?;
            if &f.lender != actor
                || !s.requested_facilities.contains(facility_id)
                || node.at != f.funding_at
            {
                return Err(inst_action(
                    "facility consent without timed request/authority",
                ));
            }
            if *accept {
                if !node.cash_open
                    || !node.securities_open
                    || s.actor_cash_fen[actor] < f.advance_fen
                {
                    return Err(inst_action("closed/unfunded facility advance"));
                }
                let mut shares = 0u128;
                for id in &f.collateral_lots {
                    let l = s
                        .share_lots
                        .iter()
                        .find(|l| l.lot_id == *id)
                        .ok_or_else(|| invalid("unknown facility collateral"))?;
                    if l.residual_owner != f.borrower
                        || l.encumbrance != JointEncumbranceV11::Free
                        || l.judicially_blocked
                        || l.registered_at > node.at
                        || l.transferable_from > node.at.date
                    {
                        return Err(inst_action(
                            "double pledged, trust, or unavailable collateral",
                        ));
                    }
                    shares = v11_add(shares, u128::from(l.shares))?;
                }
                let capacity = joint_mark(cfg, s)?
                    .times(&ExactRatio::integer(shares))?
                    .times(&f.max_ltv)?;
                if v11_ratio_cmp(&ExactRatio::integer(f.advance_fen), &capacity)?.is_gt() {
                    return Err(inst_action("facility exceeds post-dilution capacity"));
                }
                *s.actor_cash_fen.get_mut(actor).expect("validated cash") -= f.advance_fen;
                joint_credit(s, &f.borrower, f.advance_fen)?;
                for l in &mut s.share_lots {
                    if f.collateral_lots.contains(&l.lot_id) {
                        l.encumbrance = JointEncumbranceV11::SponsorPledge {
                            facility_id: facility_id.clone(),
                        };
                    }
                }
                let mut offer = f.clone();
                offer.max_ltv = offer.max_ltv.checked()?;
                s.facilities.push(JointFacilityDebtV11 {
                    offer,
                    outstanding_fen: f.repayment_fen,
                });
            }
            s.requested_facilities.remove(facility_id);
        }
        DualCbEbActionV11::RepayFacility { facility_id } => {
            if s.facilities
                .iter()
                .find(|d| d.offer.facility_id == *facility_id)
                .is_none_or(|d| &d.offer.borrower != actor)
            {
                return Err(inst_action("no facility repayment authority"));
            }
            joint_repay(s, node, facility_id, false)?;
        }
    }
    joint_validate(cfg, s)
}
fn joint_finish(
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<DualCbEbStateV11, CbPricingError> {
    let mut s = input.clone();
    if node.at == cfg.meeting_at {
        if let (Some(proposal), Some(v)) = (s.reset_proposal_fen, &s.vote_snapshot) {
            let attending = v11_sum(
                v.ballots
                    .keys()
                    .map(|a| u128::from(v.votes_by_actor.get(a).copied().unwrap_or(0))),
            )?;
            let yes = v11_sum(
                v.ballots
                    .iter()
                    .filter(|(_, y)| **y)
                    .map(|(a, _)| u128::from(v.votes_by_actor.get(a).copied().unwrap_or(0))),
            )?;
            if attending > 0
                && attending >= u128::from(cfg.quorum_shares)
                && !v11_unsigned_cmp(yes, attending, 2, 3)?.is_lt()
                && proposal >= v11_ceil(&cfg.lawful_reset_floor_fen)?
                && proposal < s.cb_strike_fen
            {
                s.cb_strike_fen = proposal;
            }
        }
        s.reset_proposal_fen = None;
    }
    joint_settle(&mut s, cfg, node, calendar)?;
    s.last_processed = Some(node.at.clone());
    joint_validate(cfg, &s)?;
    if joint_cash(input)? != joint_cash(&s)? {
        return Err(invalid("joint settlement cash residual"));
    }
    Ok(s)
}
fn joint_terminal(
    cfg: &DualCbEbConfigV11,
    s: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
) -> Result<V11Values, CbPricingError> {
    if s_live(&s.cb_units)
        || s_live(&s.eb_units)
        || !s.pending_deliveries.is_empty()
        || s.facilities.iter().any(|f| f.outstanding_fen > 0)
        || !s.requested_facilities.is_empty()
        || s.reset_proposal_fen.is_some()
        || node.at < cfg.meeting_at
        || s.trust_cash_fen > 0
        || s.share_lots.iter().any(|l| {
            l.shares > 0
                && (l.encumbrance != JointEncumbranceV11::Free
                    || l.judicially_blocked
                    || l.registered_at > node.at
                    || l.transferable_from > node.at.date)
        })
    {
        return Err(v11_tail(
            "unsettled joint debt, title, trust, facility or legal tail",
        ));
    }
    let mark = joint_mark(cfg, s)?;
    let mut values = s
        .actor_cash_fen
        .iter()
        .map(|(a, q)| Ok((a.clone(), ExactValueV11::from_fen(*q)?)))
        .collect::<Result<V11Values, CbPricingError>>()?;
    for l in &s.share_lots {
        let worth = ExactValueV11::from_fen(u128::from(l.shares))?.scale(&mark)?;
        values.insert(
            l.residual_owner.clone(),
            v11_value(&values, &l.residual_owner).checked_add(&worth)?,
        );
    }
    let control = v11_sum(
        s.share_lots
            .iter()
            .filter(|l| {
                cfg.vote_mandates
                    .iter()
                    .find(|m| m.lot_id == l.lot_id)
                    .map_or(l.registered_holder == cfg.controller, |m| {
                        m.voting_actor == cfg.controller
                    })
            })
            .map(|l| u128::from(l.shares)),
    )?;
    let total = v11_add(
        u128::from(cfg.initial_listed_shares),
        u128::from(s.issued_cb_conversion_shares),
    )?;
    if !v11_unsigned_cmp(
        control,
        total,
        cfg.control_vote_fraction.numerator,
        cfg.control_vote_fraction.denominator,
    )?
    .is_lt()
    {
        values.insert(
            cfg.controller.clone(),
            v11_value(&values, &cfg.controller)
                .checked_add(&ExactValueV11::from_fen(cfg.controller_control_value_fen)?)?,
        );
    }
    Ok(values)
}
struct JointGame<'a> {
    cb: &'a ResolvedConvertibleBond,
    eb: &'a ResolvedConvertibleBond,
    cfg: &'a DualCbEbConfigV11,
    nodes: &'a [DualCbEbNodeV11],
}
impl V11Game for JointGame<'_> {
    type State = DualCbEbStateV11;
    fn initial(&self) -> Self::State {
        self.cfg.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.nodes[n].at
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let s = &self.nodes[n].stages[k];
        (
            &s.actor,
            s.actions.iter().map(|(id, _)| id.as_str()).collect(),
        )
    }
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        joint_enter(self.cb, self.eb, self.cfg, s, &self.nodes[n])
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let mut s = s.clone();
        let stage = &self.nodes[n].stages[k];
        let cash = joint_cash(&s)?;
        joint_action(
            self.cb,
            self.eb,
            self.cfg,
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        if cash != joint_cash(&s)? {
            return Err(invalid("joint action cash residual"));
        }
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let mut s = s.clone();
        let cutoff = [lending_maturity(self.cb)?.0, lending_maturity(self.eb)?.0].map(|date| {
            self.nodes[n]
                .successors
                .iter()
                .all(|e| self.nodes[e.child].at.date > date)
        });
        joint_mandatory(self.cb, self.eb, self.cfg, &mut s, &self.nodes[n], cutoff)?;
        joint_finish(self.cfg, &s, &self.nodes[n], &self.cb.calendar)
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        joint_terminal(self.cfg, s, &self.nodes[n])
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.cfg.initial.actor_cash_fen.keys().cloned().collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = &self.nodes[n];
        let open = self.cb.calendar.is_business_day(node.at.date)?;
        if (node.cash_open || node.securities_open) && !open {
            return Err(invalid("closed joint settlement calendar"));
        }
        for stage in &node.stages {
            if !self.cfg.initial.actor_cash_fen.contains_key(&stage.actor) {
                return Err(invalid("unknown joint stage actor"));
            }
            for (_, a) in &stage.actions {
                if let DualCbEbActionV11::RequestFacility { facility_id }
                | DualCbEbActionV11::ConsentFacility { facility_id, .. }
                | DualCbEbActionV11::RepayFacility { facility_id } = a
                    && !self
                        .cfg
                        .facilities
                        .iter()
                        .any(|f| &f.facility_id == facility_id)
                {
                    return Err(invalid("unknown joint facility in menu"));
                }
            }
        }
        Ok(())
    }
}
pub fn advance_dual_cb_eb_control_state_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    input: &DualCbEbStateV11,
    node: &DualCbEbNodeV11,
    choices: &[(ActorIdV11, DualCbEbActionV11)],
) -> Result<DualCbEbTransitionV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    let before = joint_cash(input)?;
    let mut s = joint_enter(cb, eb, cfg, input, node)?;
    for (actor, action) in choices {
        joint_action(cb, eb, cfg, &mut s, node, actor, action)?;
    }
    // A standalone node cannot resolve successor dates; a nonempty successor
    // list conservatively leaves the final-day election window open.
    joint_mandatory(cb, eb, cfg, &mut s, node, [node.successors.is_empty(); 2])?;
    let state = joint_finish(cfg, &s, node, &cb.calendar)?;
    if before != joint_cash(&state)? {
        return Err(invalid("joint cash conservation failure"));
    }
    Ok(DualCbEbTransitionV11 {
        state,
        cash_residual_fen: 0,
        listed_title_residual: 0,
        cb_unit_residual: 0,
        eb_unit_residual: 0,
    })
}
pub fn solve_dual_cb_eb_control_refinancing_game_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    nodes: &[DualCbEbNodeV11],
) -> Result<ExactGameResultV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    v11_solve(
        &JointGame { cb, eb, cfg, nodes },
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: cfg.max_histories,
            max_action_evaluations: cfg.max_histories,
            max_depth: cfg.max_depth,
        },
        cfg.max_actions_per_stage,
    )
}
pub fn verify_dual_cb_eb_control_deviation_v11(
    cb: &ResolvedConvertibleBond,
    eb: &ResolvedConvertibleBond,
    cfg: &DualCbEbConfigV11,
    nodes: &[DualCbEbNodeV11],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    joint_contracts(cb, eb, cfg)?;
    v11_verify(
        &JointGame { cb, eb, cfg, nodes },
        limits,
        cfg.max_actions_per_stage,
        profile,
    )
}

#[cfg(test)]
mod exact_strategy_tests {
    use super::*;
    struct CollectionGame {
        at: InstitutionalInstant,
    }
    impl V11Game for CollectionGame {
        type State = (bool, bool, i128);
        fn initial(&self) -> Self::State {
            (false, false, 0)
        }
        fn len(&self) -> usize {
            1
        }
        fn at(&self, _: usize) -> &InstitutionalInstant {
            &self.at
        }
        fn edges(&self, _: usize) -> &[ExactEdgeV11] {
            &[]
        }
        fn stages(&self, _: usize) -> usize {
            3
        }
        fn menu(&self, _: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
            static ACTOR: std::sync::LazyLock<ActorIdV11> =
                std::sync::LazyLock::new(|| ActorIdV11("combined-holder-controller-lender".into()));
            static OTHER: std::sync::LazyLock<ActorIdV11> =
                std::sync::LazyLock::new(|| ActorIdV11("opponent".into()));
            if k == 0 {
                (&ACTOR, vec!["initiate", "wait"])
            } else if k == 1 {
                (&ACTOR, vec!["collect", "pass"])
            } else {
                (&OTHER, vec!["allow", "refuse"])
            }
        }
        fn enter(&self, s: &Self::State, _: usize) -> Result<Self::State, CbPricingError> {
            Ok(*s)
        }
        fn action(
            &self,
            s: &Self::State,
            _: usize,
            k: usize,
            a: usize,
        ) -> Result<Self::State, CbPricingError> {
            let mut s = *s;
            match (k, a) {
                (0, 0) => {
                    s.0 = true;
                    s.2 -= 1;
                }
                (1, 0) => {
                    if !s.0 {
                        return Err(inst_action("no collection right"));
                    }
                    s.1 = true;
                }
                (2, 0) if s.1 => s.2 += 5,
                _ => {}
            }
            Ok(s)
        }
        fn finish(&self, s: &Self::State, _: usize) -> Result<Self::State, CbPricingError> {
            Ok(*s)
        }
        fn terminal(&self, s: &Self::State, _: usize) -> Result<V11Values, CbPricingError> {
            Ok(BTreeMap::from([
                (self.menu(0, 0).0.clone(), ExactValueV11::new(s.2, 1)?),
                (self.menu(0, 2).0.clone(), ExactValueV11::new(0, 1)?),
            ]))
        }
        fn actors(&self) -> Vec<ActorIdV11> {
            vec![self.menu(0, 0).0.clone(), self.menu(0, 2).0.clone()]
        }
    }
    #[test]
    fn whole_strategy_collects_five_after_one_fen_initiation_and_freezes_opponents() {
        let game = CollectionGame {
            at: cb10_at(Date::from_ymd(2024, 1, 8).unwrap(), 0),
        };
        let mut limits = ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 1000,
            max_action_evaluations: 1000,
            max_depth: 16,
        };
        let solved = v11_solve(&game, &limits, 2).unwrap();
        assert_eq!(
            solved.values_fen[game.menu(0, 0).0],
            ExactValueV11::new(4, 1).unwrap()
        );
        let mut profile = solved.policy;
        for (key, action) in &mut profile.choices {
            if key.stage == 0 {
                *action = "wait".into();
            } else if key.stage == 1 {
                *action = "pass".into();
            }
        }
        let root = v11_verify(&game, &limits, 2, &profile).unwrap();
        let actor = &root.actors[0];
        assert_eq!(actor.incumbent_root_fen, ExactValueV11::new(0, 1).unwrap());
        assert_eq!(actor.root_gain_fen, ExactRatio::integer(4));
        assert_eq!(actor.changed_strategy.choices.len(), 2);
        assert_eq!(root.epsilon_equilibrium, Some(false));
        limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile).unwrap().actors[0].max_subgame_gain_fen,
            ExactRatio::integer(5)
        );
        for (key, action) in &mut profile.choices {
            if key.stage == 2 {
                *action = "refuse".into();
            }
        }
        limits.scope = CertificateScopeV11::Root;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile).unwrap().actors[0].root_gain_fen,
            ExactRatio::integer(0)
        );
        limits.max_action_evaluations = 1;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile)
                .unwrap()
                .epsilon_equilibrium,
            None
        );
    }
    #[test]
    fn unsigned_gain_need_not_fit_a_signed_numerator() {
        assert_eq!(
            v11_gain(
                &ExactValueV11::new(i128::MAX, 1).unwrap(),
                &ExactValueV11::new(i128::MIN, 1).unwrap()
            )
            .unwrap(),
            ExactRatio::integer(u128::MAX)
        );
    }
}

pub mod cliff;
pub use cliff::*;

pub mod mna_compensation;
pub use mna_compensation::*;

pub use self::ActorIdV11 as ExactActorId;
pub type ExactGameValue = ExactValueV11;
pub type ExactHistoryStep = HistoryStepV11;
pub type ExactHistory = HistoryV11;
pub type ExactDecisionKey = DecisionKeyV11;
pub type ExactStrategyProfile = ExactProfileV11;
pub type ExactCertificateScope = CertificateScopeV11;
pub type ExactVerifyConfig = ExactVerifyConfigV11;
pub type ExactCoverage = ExactCoverageV11;
pub type ExactDeviation = ExactDeviationV11;
pub type ExactCertificate = ExactCertificateV11;
pub type ExactGameResult = ExactGameResultV11;
pub type ExactGameEdge = ExactEdgeV11;

pub mod ah_connect;
#[doc(hidden)]
pub use ah_connect as ah_connect_v14;
pub use ah_connect::*;

pub mod buyback_capital_reduction;
#[doc(hidden)]
pub use buyback_capital_reduction as buyback_capital_reduction_v15;
pub use buyback_capital_reduction::*;

pub mod short_swing_csrc219;
#[doc(hidden)]
pub use short_swing_csrc219 as short_swing_csrc219_v16;
pub use short_swing_csrc219::*;

pub mod bondholder_meeting_csrc180;
#[doc(hidden)]
pub use bondholder_meeting_csrc180 as bondholder_meeting_csrc180_v17;
pub use bondholder_meeting_csrc180::*;
