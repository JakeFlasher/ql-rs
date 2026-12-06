use super::*;

// Time-grid allocation bound; rollback itself uses an explicit work stack.
const MAX_GAME_STEPS: usize = 4096;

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
    pub(super) fn eligible_dyadic_stakes(&self) -> Result<[DyadicWide; 2], CbPricingError> {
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

    pub(super) fn eligible_stakes(&self) -> Result<[f64; 2], CbPricingError> {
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
pub(super) struct Dyadic1074([u64; DYADIC_BASE_LIMBS]);

/// Exact vote products on a `2^-2148` grid, also used for aligned dyadic
/// comparisons. The 2304-bit allocation covers both without overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DyadicWide([u64; DYADIC_WIDE_LIMBS]);

impl Dyadic1074 {
    fn zero() -> Self {
        Self([0; DYADIC_BASE_LIMBS])
    }

    pub(super) fn one() -> Self {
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

    pub(super) fn to_wide(self) -> DyadicWide {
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

    pub(super) fn add(self, rhs: Self) -> Self {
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
pub(super) struct ExactVoteCount([u64; 68]);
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
    pub(super) fn zero() -> Self {
        Self([0; 68])
    }
    pub(super) fn positive(&self) -> bool {
        self.0.iter().any(|x| *x != 0)
    }
    pub(super) fn add(&mut self, other: &Self) -> Result<(), CbPricingError> {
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
    pub(super) fn times(&self, factor: u64) -> Result<Self, CbPricingError> {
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
    pub(super) fn weighted(stake: DyadicWide, count: f64) -> Result<Self, CbPricingError> {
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

pub(super) fn is_partial_redemption(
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
