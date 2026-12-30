use super::*;
use crate::governance::inst_decimal;

#[derive(Clone, Debug, PartialEq)]
pub struct EbTrancheTerms {
    pub id: String,
    pub units: u64,
    pub principal_minor_units: u128,
    pub exchange_price_minor_units: u64,
    pub conversion_start: Date,
    pub conversion_end: Date,
    pub maturity_date: Date,
    pub delivery_lag_sessions: u32,
    pub waterfall_rank: u16,
}

/// Restriction, judicial freeze and covenant weighting are independent predicates.
#[derive(Clone, Debug, PartialEq)]
pub struct EbShareLot {
    pub id: String,
    pub pledged_shares: u64,
    pub reserved_shares: u64,
    pub unlock_date: Option<Date>,
    pub judicially_frozen: bool,
    pub freeze_release_date: Option<Date>,
    pub covenant_weight: f64,
}

impl EbShareLot {
    pub fn deliverable_on(&self, date: Date) -> bool {
        !self.judicially_frozen && self.unlock_date.is_none_or(|d| date >= d)
    }
    pub fn saleable_on(&self, date: Date) -> bool {
        self.deliverable_on(date)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EbAllocationRule {
    TranchePriority(Vec<usize>),
    ProRata {
        remainder_priority: Vec<usize>,
    },
    /// Sequence-ordered accepted counts; same-account/tranche aggregation, then
    /// stable tranche-ID/lot-ID reservations (the legacy allocation contract).
    SubmissionFifo,
    /// Same-account aggregation is retained, but incremental share entitlements
    /// reserve lots in submission sequence, including interleaved accounts.
    SubmissionSequenceReservations,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbExchangeSubmission {
    pub date: Date,
    pub sequence: u64,
    pub tranche: usize,
    pub units: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPendingDelivery {
    pub tranche: usize,
    pub units: u64,
    pub lot_shares: Vec<(usize, u64)>,
    pub delivery_date: Date,
    pub residual_minor_units: u128,
    pub residual_payment_date: Date,
    pub shares_delivered: bool,
    pub residual_paid: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EbLegalEvent {
    Freeze { date: Date, lot: usize },
    ReleaseFreeze { date: Date, lot: usize },
    Unlock { date: Date, lot: usize },
    SuspendExchange { first: Date, last: Date },
    StartLiquidation { date: Date },
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolState {
    pub lots: Vec<EbShareLot>,
    pub active_units: Vec<u64>,
    pub collateral_cash_minor_units: u128,
    pub sponsor_free_shares: u64,
    pub sponsor_free_cash_minor_units: u128,
    pub cure_deadline: Option<Date>,
    pub pending_deliveries: Vec<EbPendingDelivery>,
    pub liquidation_started: bool,
    pub underlying_defaulted: bool,
    /// Remaining active-debt claims after liquidation starts. The compatibility
    /// API protects pending property; the atomic game restores provisional debt.
    pub liquidation_claims_minor_units: Vec<u128>,
    /// Each session is transactional and may be advanced only once.
    pub last_session: Option<Date>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolSession {
    pub date: Date,
    /// Ex-distribution stock mark, supplied by the common scenario law.
    pub stock_price: f64,
    pub max_sale_shares: u64,
    pub liquidation_haircut: f64,
    pub impact_per_float: f64,
    pub free_float_shares: u64,
    pub dividend_minor_units_per_share: u128,
    /// External issuer cash, not another estimate of collateral recovery.
    pub unsecured_cash_minor_units: u128,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolTransition {
    pub state: EbPledgePoolState,
    pub cash_paid_by_tranche: Vec<f64>,
    /// Exact settlement ledger; float values above are reporting only.
    pub cash_paid_minor_units_by_tranche: Vec<u128>,
    pub shares_delivered_by_tranche: Vec<u64>,
    pub newly_reserved_shares_by_tranche: Vec<u64>,
    pub rejected_units_by_tranche: Vec<u64>,
    pub sponsor_cash_topup: f64,
    pub sponsor_share_topup: u64,
    pub sold_shares: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolConfig {
    pub tranches: Vec<EbTrancheTerms>,
    pub initial: EbPledgePoolState,
    pub legal_events: Vec<EbLegalEvent>,
    pub allocation: EbAllocationRule,
    pub maintenance_ratio: f64,
    pub liquidation_ratio: f64,
    pub topup_target_ratio: f64,
    pub cure_sessions: u32,
    pub topup_lot: usize,
    /// Reserved shares remain protected delivery property in liquidation.
    /// Their residual cash claim has this explicit waterfall rank.
    pub pending_exchange_rank: u16,
    pub include_reserved_in_coverage: bool,
    pub pass_reserved_dividends_to_holders: bool,
    pub max_joint_states: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPoolScenarioNode {
    pub session: EbPoolSession,
    pub submissions: Vec<EbExchangeSubmission>,
    pub issuer_default: bool,
    pub underlying_default: bool,
    pub successors: Vec<(usize, f64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbPledgePoolReport {
    pub price_per_unit_by_tranche: Vec<f64>,
    pub total_active_and_pending_value: f64,
    pub expected_sponsor_topup_value: f64,
    pub exchange_shortfall_probability: f64,
    /// PV of share deliveries delayed beyond their scheduled delivery date.
    pub delayed_frozen_recovery_value: f64,
    pub joint_state_count: usize,
}

pub(super) fn eb_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("EB monetary overflow"))
}
pub(super) fn eb_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("EB monetary product overflow"))
}
pub(super) fn eb_entitlement(
    terms: &EbTrancheTerms,
    units: u64,
) -> Result<(u64, u128), CbPricingError> {
    let amount = eb_mul(u128::from(units), terms.principal_minor_units)?;
    let strike = u128::from(terms.exchange_price_minor_units);
    if strike == 0 {
        return Err(invalid("zero EB exchange price"));
    }
    Ok((
        u64::try_from(amount / strike).map_err(|_| invalid("EB share entitlement overflow"))?,
        amount % strike,
    ))
}
// floor(units × principal / strike) <= shares iff units × principal < (shares + 1) × strike.
// The product of a u64 successor and a u64 strike always fits in u128.
fn units_fitting(terms: &EbTrancheTerms, requested: u64, shares: u64) -> u64 {
    let limit = (u128::from(shares) + 1) * u128::from(terms.exchange_price_minor_units) - 1;
    (limit / terms.principal_minor_units).min(u128::from(requested)) as u64
}
fn eb_validate(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
) -> Result<(), CbPricingError> {
    eb_validate_frozen(config, state, &[])
}
fn eb_validate_frozen(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
    frozen: &[EbFrozenExchangeEntitlement],
) -> Result<(), CbPricingError> {
    let n = config.tranches.len();
    if n == 0
        || n > 256
        || state.lots.is_empty()
        || state.lots.len() > 4096
        || state.active_units.len() != n
        || state.liquidation_claims_minor_units.len() != n
        || config.topup_lot >= state.lots.len()
        || config.max_joint_states == 0
        || state.pending_deliveries.len() > config.max_joint_states.min(100_000)
    {
        return Err(invalid("invalid EB pool dimensions"));
    }
    finite(&[
        config.maintenance_ratio,
        config.liquidation_ratio,
        config.topup_target_ratio,
    ])?;
    if config.liquidation_ratio < 0.0
        || config.maintenance_ratio <= 0.0
        || config.liquidation_ratio > config.maintenance_ratio
        || config.topup_target_ratio < config.maintenance_ratio
    {
        return Err(invalid("issue-supplied EB covenant ratios are not ordered"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for (i, t) in config.tranches.iter().enumerate() {
        if t.id.is_empty()
            || !ids.insert(&t.id)
            || t.units == 0
            || state.active_units[i] > t.units
            || t.principal_minor_units == 0
            || t.exchange_price_minor_units == 0
            || t.conversion_start > t.conversion_end
            || t.conversion_end > t.maturity_date
        {
            return Err(invalid("invalid EB tranche terms"));
        }
        let original = eb_mul(u128::from(t.units), t.principal_minor_units)?;
        if state.liquidation_claims_minor_units[i] > original
            || (!state.liquidation_started && state.liquidation_claims_minor_units[i] > 0)
            || (state.active_units[i] > 0 && state.liquidation_claims_minor_units[i] > 0)
        {
            return Err(invalid("duplicate active/liquidation EB claims"));
        }
    }
    ids.clear();
    for lot in &state.lots {
        if lot.id.is_empty()
            || !ids.insert(&lot.id)
            || lot.reserved_shares > lot.pledged_shares
            || !lot.covenant_weight.is_finite()
            || !(0.0..=1.0).contains(&lot.covenant_weight)
        {
            return Err(invalid("invalid EB lot/reservation"));
        }
    }
    let mut reserved = vec![0u64; state.lots.len()];
    let mut claim_units = state.active_units.clone();
    for claim in &state.pending_deliveries {
        if claim.tranche >= n || claim.units == 0 {
            return Err(invalid("invalid pending exchange claim"));
        }
        claim_units[claim.tranche] = claim_units[claim.tranche]
            .checked_add(claim.units)
            .ok_or_else(|| invalid("pending unit overflow"))?;
        if claim_units[claim.tranche] > config.tranches[claim.tranche].units {
            return Err(invalid("duplicated active/pending tranche units"));
        }
        let mut lots = std::collections::BTreeSet::new();
        for &(lot, shares) in &claim.lot_shares {
            if lot >= reserved.len() || !lots.insert(lot) {
                return Err(invalid("invalid pending lot index"));
            }
            if !claim.shares_delivered {
                reserved[lot] = reserved[lot]
                    .checked_add(shares)
                    .ok_or_else(|| invalid("reserved shares overflow"))?;
            }
        }
        let (entitled, original_residual) =
            if let Some(f) = frozen.iter().find(|f| f.matches(claim)) {
                let mut t = config.tranches[claim.tranche].clone();
                t.exchange_price_minor_units = f.exchange_price_minor_units;
                let pair = eb_entitlement(&t, claim.units)?;
                if pair != (f.original_shares, f.original_residual_minor_units) {
                    return Err(invalid("fabricated frozen EB entitlement"));
                }
                pair
            } else {
                eb_entitlement(&config.tranches[claim.tranche], claim.units)?
            };
        if claim.residual_minor_units > original_residual
            || claim.residual_paid != (claim.residual_minor_units == 0)
        {
            return Err(invalid("invalid remaining EB residual/paid flag"));
        }
        if claim
            .lot_shares
            .iter()
            .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
            != Some(entitled)
        {
            return Err(invalid(
                "pending exchange reservation differs from entitlement",
            ));
        }
    }
    for (i, t) in config.tranches.iter().enumerate() {
        let accounted = eb_add(
            eb_mul(u128::from(claim_units[i]), t.principal_minor_units)?,
            state.liquidation_claims_minor_units[i],
        )?;
        if accounted > eb_mul(u128::from(t.units), t.principal_minor_units)? {
            return Err(invalid(
                "active/pending/liquidation EB balances exceed original issue",
            ));
        }
    }
    if reserved
        .iter()
        .zip(&state.lots)
        .any(|(r, l)| *r != l.reserved_shares)
    {
        return Err(invalid("pending/live reservation mismatch"));
    }
    if let EbAllocationRule::TranchePriority(order)
    | EbAllocationRule::ProRata {
        remainder_priority: order,
    } = &config.allocation
    {
        let unique = order
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if order.len() != n || unique.len() != n || order.iter().any(|i| *i >= n) {
            return Err(invalid("allocation priority must name each tranche once"));
        }
    }
    for event in &config.legal_events {
        match event {
            EbLegalEvent::Freeze { lot, .. }
            | EbLegalEvent::ReleaseFreeze { lot, .. }
            | EbLegalEvent::Unlock { lot, .. }
                if *lot >= state.lots.len() =>
            {
                return Err(invalid("legal event lot index"));
            }
            EbLegalEvent::SuspendExchange { first, last } if last < first => {
                return Err(invalid("suspension chronology"));
            }
            _ => {}
        }
    }
    Ok(())
}

// Keep covenant, cash and integer title tests on the same quoted decimal basis.
struct EbCoverage {
    debt_fen: u128,
    cash_fen: u128,
    price_fen: ExactRatio,
    weighted_shares: ExactRatio,
}

impl EbCoverage {
    fn target(&self, ratio: f64) -> Result<ExactRatio, CbPricingError> {
        ExactRatio::integer(self.debt_fen).times(&inst_decimal(ratio)?)
    }

    fn covers(
        &self,
        target: &ExactRatio,
        cash: u128,
        shares: &ExactRatio,
    ) -> Result<bool, CbPricingError> {
        let cash = ExactRatio::integer(cash);
        if cash.checked_cmp(target)?.is_ge() {
            return Ok(true);
        }
        if shares.numerator == 0 || self.price_fen.numerator == 0 {
            return Ok(false);
        }
        let gap = target.minus(&cash)?;
        // Compare price × weighted shares to the cash shortfall without
        // multiplying two long decimal numerators by an issue-sized lot.
        Ok(v11_unsigned_cmp(
            gap.numerator,
            shares.numerator,
            eb_mul(self.price_fen.numerator, gap.denominator)?,
            eb_mul(self.price_fen.denominator, shares.denominator)?,
        )?
        .is_le())
    }

    fn below(&self, ratio: f64) -> Result<bool, CbPricingError> {
        Ok(self.debt_fen > 0
            && ratio > 0.
            && !self.covers(&self.target(ratio)?, self.cash_fen, &self.weighted_shares)?)
    }

    fn replenish(
        &mut self,
        ratio: f64,
        free_cash: u128,
        free_shares: u64,
        weight: f64,
    ) -> Result<(u128, u64), CbPricingError> {
        let target = self.target(ratio)?;
        let max_cash = free_cash.min(
            target
                .numerator
                .div_ceil(target.denominator)
                .saturating_sub(self.cash_fen),
        );
        let cash = least_topup(max_cash, |q| {
            self.covers(&target, self.cash_fen + q, &self.weighted_shares)
        })?;
        self.cash_fen += cash;
        if free_shares == 0
            || self.price_fen.numerator == 0
            || weight == 0.
            || self.covers(&target, self.cash_fen, &self.weighted_shares)?
        {
            return Ok((cash, 0));
        }
        let weight = inst_decimal(weight)?;
        let after = |q| {
            self.weighted_shares
                .plus(&weight.times(&ExactRatio::integer(q))?)
        };
        let shares = least_topup(u128::from(free_shares), |q| {
            self.covers(&target, self.cash_fen, &after(q)?)
        })?;
        self.weighted_shares = after(shares)?;
        Ok((cash, shares as u64))
    }
}

// Minimum whole fen or shares meeting the target, capped at actual availability.
fn least_topup(
    limit: u128,
    mut covers: impl FnMut(u128) -> Result<bool, CbPricingError>,
) -> Result<u128, CbPricingError> {
    if limit == 0 || covers(0)? {
        return Ok(0);
    }
    if !covers(limit)? {
        return Ok(limit);
    }
    let (mut lo, mut hi) = (1, limit);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if covers(mid)? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

fn eb_coverage(
    config: &EbPledgePoolConfig,
    state: &EbPledgePoolState,
    spot: f64,
    frozen: &[EbFrozenExchangeEntitlement],
    provisional: &[EbFrozenExchangeEntitlement],
) -> Result<EbCoverage, CbPricingError> {
    let mut debt_fen = 0u128;
    for (i, t) in config.tranches.iter().enumerate() {
        debt_fen = eb_add(
            debt_fen,
            eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?,
        )?;
        debt_fen = eb_add(debt_fen, state.liquidation_claims_minor_units[i])?;
    }
    let mut covered = state
        .lots
        .iter()
        .map(|l| l.pledged_shares)
        .collect::<Vec<_>>();
    let mut reserved_cash = 0;
    for p in &state.pending_deliveries {
        if !config.include_reserved_in_coverage && !provisional.iter().any(|f| f.matches(p)) {
            if !p.shares_delivered {
                reserved_cash = eb_add(reserved_cash, p.residual_minor_units)?;
                for &(i, q) in &p.lot_shares {
                    covered[i] = covered[i]
                        .checked_sub(q)
                        .ok_or_else(|| invalid("coverage reservation exceeds lot"))?;
                }
            }
            continue;
        }
        if !p.shares_delivered {
            let shares = p
                .lot_shares
                .iter()
                .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
                .ok_or_else(|| invalid("EB pending share overflow"))?;
            let strike = frozen
                .iter()
                .find(|f| f.matches(p))
                .map_or(config.tranches[p.tranche].exchange_price_minor_units, |f| {
                    f.exchange_price_minor_units
                });
            debt_fen = eb_add(debt_fen, eb_mul(u128::from(shares), u128::from(strike))?)?;
        }
        if !p.residual_paid {
            debt_fen = eb_add(debt_fen, p.residual_minor_units)?;
        }
    }
    let mut weighted_shares = ExactRatio::integer(0);
    if spot > 0. && debt_fen > 0 {
        for (lot, quantity) in state.lots.iter().zip(covered) {
            if quantity > 0 && lot.covenant_weight > 0. {
                let credited = inst_decimal(lot.covenant_weight)?
                    .times(&ExactRatio::integer(u128::from(quantity)))?;
                weighted_shares = weighted_shares.plus(&credited)?;
            }
        }
    }
    Ok(EbCoverage {
        debt_fen,
        cash_fen: state
            .collateral_cash_minor_units
            .saturating_sub(reserved_cash),
        price_fen: if debt_fen == 0 || spot == 0. {
            ExactRatio::integer(0)
        } else {
            inst_decimal(spot)?.times(&ExactRatio::integer(100))?
        },
        weighted_shares,
    })
}

pub(super) fn eb_reserved_cash(state: &EbPledgePoolState) -> Result<u128, CbPricingError> {
    state
        .pending_deliveries
        .iter()
        .filter(|p| !p.shares_delivered)
        .try_fold(0, |a, p| eb_add(a, p.residual_minor_units))
}

/// Claim-capped exact-fen waterfall. Equal ranks share pro rata, with rounding
/// remainders in explicit stable ID order, never physical vector order.
pub(super) fn eb_waterfall(
    config: &EbPledgePoolConfig,
    state: &mut EbPledgePoolState,
    paid: &mut [u128],
    date: Date,
) -> Result<(), CbPricingError> {
    let protected = eb_reserved_cash(state)?.min(state.collateral_cash_minor_units);
    state.collateral_cash_minor_units -= protected;
    let mut groups =
        std::collections::BTreeMap::<u16, Vec<(String, usize, Option<usize>, u128)>>::new();
    for (i, t) in config.tranches.iter().enumerate() {
        if state.liquidation_claims_minor_units[i] > 0 {
            groups.entry(t.waterfall_rank).or_default().push((
                t.id.clone(),
                i,
                None,
                state.liquidation_claims_minor_units[i],
            ));
        }
    }
    for (i, p) in state.pending_deliveries.iter().enumerate() {
        if !p.residual_paid && p.shares_delivered && p.residual_payment_date <= date {
            groups
                .entry(config.pending_exchange_rank)
                .or_default()
                .push((
                    format!(
                        "{}:{:020}:{}",
                        config.tranches[p.tranche].id,
                        p.delivery_date.days(),
                        i
                    ),
                    p.tranche,
                    Some(i),
                    p.residual_minor_units,
                ));
        }
    }
    for group in groups.values_mut() {
        group.sort_by(|a, b| a.0.cmp(&b.0));
        let total = group.iter().try_fold(0u128, |a, c| eb_add(a, c.3))?;
        if total == 0 {
            continue;
        }
        let available = state.collateral_cash_minor_units.min(total);
        let mut allocations = group
            .iter()
            .map(|c| {
                crate::state::rational_product_floor(&[available, c.3], &[total])
                    .ok_or_else(|| invalid("waterfall allocation overflow"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut remainder = available - allocations.iter().sum::<u128>();
        let mut order = group
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let q = ExactRatio::new(available, total)?.times(&ExactRatio::integer(c.3))?;
                Ok((i, q.numerator % q.denominator, q.denominator))
            })
            .collect::<Result<Vec<_>, CbError>>()?;
        order.retain(|row| row.1 > 0);
        order.sort_by(|a, b| {
            v11_unsigned_cmp(b.1, b.2, a.1, a.2)
                .expect("positive denominators")
                .then_with(|| group[a.0].0.cmp(&group[b.0].0))
        });
        for (i, _, _) in order {
            if remainder == 0 {
                break;
            }
            if allocations[i] < group[i].3 {
                allocations[i] += 1;
                remainder -= 1;
            }
        }
        if remainder != 0 {
            return Err(invalid("unallocated waterfall cash"));
        }
        for ((_, tranche, pending, _), amount) in group.iter().zip(allocations) {
            paid[*tranche] = eb_add(paid[*tranche], amount)?;
            if let Some(index) = pending {
                let p = &mut state.pending_deliveries[*index];
                p.residual_minor_units -= amount;
                p.residual_paid = p.residual_minor_units == 0;
            } else {
                state.liquidation_claims_minor_units[*tranche] -= amount;
            }
        }
        state.collateral_cash_minor_units -= available;
    }
    state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, protected)?;
    Ok(())
}

/// Shared transactional resource transition. Frozen reservations survive until
/// actual release/delivery. Unaccepted elections are rejected, never reinstated twice.
pub fn advance_eb_pledge_pool(
    terms: &EbPledgePoolConfig,
    input: &EbPledgePoolState,
    session: &EbPoolSession,
    submissions: &[EbExchangeSubmission],
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbPoolTransition, CbPricingError> {
    advance_eb_pool_core(
        terms,
        input,
        session,
        submissions,
        calendar,
        true,
        &[],
        &[],
        false,
        (true, true),
        &mut vec![],
    )
    .map(|(transition, _)| transition)
}

// The compatibility profile confirms protected exchange property at election.
// The game wrapper below also supports provisional, atomic processing at delivery.
#[allow(clippy::too_many_arguments)]
fn advance_eb_pool_core(
    terms: &EbPledgePoolConfig,
    input: &EbPledgePoolState,
    session: &EbPoolSession,
    submissions: &[EbExchangeSubmission],
    calendar: &crate::ChinaExchangeCalendar,
    automatic_cure: bool,
    frozen: &[EbFrozenExchangeEntitlement],
    incoming_provisional: &[EbFrozenExchangeEntitlement],
    atomic_new: bool,
    settlement_open: (bool, bool),
    deliveries: &mut Vec<(usize, usize, u64, u64)>,
) -> Result<(EbPoolTransition, Vec<u64>), CbPricingError> {
    eb_validate_frozen(terms, input, frozen)?;
    finite(&[
        session.stock_price,
        session.liquidation_haircut,
        session.impact_per_float,
    ])?;
    if session.stock_price < 0.0
        || !(0.0..=1.0).contains(&session.liquidation_haircut)
        || session.impact_per_float < 0.0
        || (session.impact_per_float > 0.0 && session.free_float_shares == 0)
        || input.last_session.is_some_and(|d| session.date <= d)
        || !calendar.is_business_day(session.date)?
    {
        return Err(invalid("invalid or repeated EB session"));
    }
    if input.underlying_defaulted && session.stock_price != 0.0 {
        return Err(invalid("defaulted underlying is absorbing"));
    }
    eb_check_cure_edge(input, session.date)?;
    if let Some(previous) = input.last_session {
        if terms.tranches.iter().enumerate().any(|(i, t)| {
            input.active_units[i] > 0
                && previous < t.maturity_date
                && t.maturity_date < session.date
        }) || input.pending_deliveries.iter().any(|p| {
            [p.delivery_date, p.residual_payment_date]
                .into_iter()
                .any(|d| previous < d && d < session.date)
        }) {
            return Err(invalid("EB scenario skips a live maturity/settlement date"));
        }
        if terms.legal_events.iter().any(|e| {
            let date = match e {
                EbLegalEvent::Freeze { date, .. }
                | EbLegalEvent::ReleaseFreeze { date, .. }
                | EbLegalEvent::Unlock { date, .. }
                | EbLegalEvent::StartLiquidation { date } => *date,
                EbLegalEvent::SuspendExchange { first, .. } => *first,
            };
            date > previous && date < session.date
        }) {
            return Err(invalid("EB scenario skips a mandatory legal event date"));
        }
    }
    let n = terms.tranches.len();
    let mut state = input.clone();
    let mut provisional = incoming_provisional.to_vec();
    state.last_session = Some(session.date);
    let mut paid = vec![0u128; n];
    let mut delivered = vec![0u64; n];
    let mut overdue = vec![0u64; n];
    let mut reserved = vec![0u64; n];
    let mut rejected = vec![0u64; n];
    let mut topup_cash = 0u128;
    let mut topup_shares = 0u64;
    for lot in &mut state.lots {
        if lot.freeze_release_date.is_some_and(|d| session.date >= d) {
            lot.judicially_frozen = false;
            lot.freeze_release_date = None;
        }
    }
    // Explicit release precedes a same-day new freeze; vector order has no effect.
    for event in &terms.legal_events {
        match event {
            EbLegalEvent::ReleaseFreeze { date, lot } if *date == session.date => {
                state.lots[*lot].judicially_frozen = false
            }
            EbLegalEvent::Unlock { date, lot } if *date == session.date => {
                state.lots[*lot].unlock_date = None
            }
            EbLegalEvent::StartLiquidation { date } if *date == session.date => {
                state.liquidation_started = true
            }
            _ => {}
        }
    }
    for event in &terms.legal_events {
        if let EbLegalEvent::Freeze { date, lot } = event
            && *date == session.date
        {
            if state.lots[*lot].judicially_frozen {
                return Err(invalid(
                    "overlapping unnamed freezes require identified W9-K3B judicial orders",
                ));
            }
            state.lots[*lot].judicially_frozen = true;
            state.lots[*lot].freeze_release_date = None;
        }
    }
    let total_shares = state
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    let mut pool_dividend = eb_mul(total_shares, session.dividend_minor_units_per_share)?;
    if terms.pass_reserved_dividends_to_holders {
        for p in &state.pending_deliveries {
            if !p.shares_delivered {
                let q = p
                    .lot_shares
                    .iter()
                    .try_fold(0u64, |a, (_, q)| a.checked_add(*q))
                    .ok_or_else(|| invalid("EB dividend share overflow"))?;
                let amount = eb_mul(u128::from(q), session.dividend_minor_units_per_share)?;
                paid[p.tranche] = eb_add(paid[p.tranche], amount)?;
                pool_dividend -= amount;
            }
        }
    }
    state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, pool_dividend)?;
    state.collateral_cash_minor_units = eb_add(
        state.collateral_cash_minor_units,
        session.unsecured_cash_minor_units,
    )?;
    let mut settle_shares = |state: &mut EbPledgePoolState,
                             delivered: &mut [u64],
                             paid: &mut [u128],
                             overdue: &mut [u64],
                             excluded: &[EbFrozenExchangeEntitlement]|
     -> Result<(), CbPricingError> {
        for p in &mut state.pending_deliveries {
            if !p.shares_delivered
                && !excluded.iter().any(|f| f.matches(p))
                && p.delivery_date <= session.date
                && settlement_open.1
                && (p.residual_paid || settlement_open.0)
                && (p.residual_paid || p.residual_payment_date <= session.date)
                && p.residual_minor_units <= state.collateral_cash_minor_units
                && p.lot_shares
                    .iter()
                    .all(|(lot, _)| state.lots[*lot].deliverable_on(session.date))
            {
                for &(lot, q) in &p.lot_shares {
                    let strike = frozen
                        .iter()
                        .find(|f| f.matches(p))
                        .map_or(terms.tranches[p.tranche].exchange_price_minor_units, |f| {
                            f.exchange_price_minor_units
                        });
                    deliveries.push((p.tranche, lot, q, strike));
                    state.lots[lot].reserved_shares -= q;
                    state.lots[lot].pledged_shares -= q;
                    if p.delivery_date < session.date {
                        overdue[p.tranche] = overdue[p.tranche]
                            .checked_add(q)
                            .ok_or_else(|| invalid("overdue delivery overflow"))?;
                    }
                    delivered[p.tranche] = delivered[p.tranche]
                        .checked_add(q)
                        .ok_or_else(|| invalid("delivery overflow"))?;
                }
                state.collateral_cash_minor_units -= p.residual_minor_units;
                paid[p.tranche] = eb_add(paid[p.tranche], p.residual_minor_units)?;
                p.residual_minor_units = 0;
                p.residual_paid = true;
                p.shares_delivered = true;
            }
        }
        Ok(())
    };
    settle_shares(
        &mut state,
        &mut delivered,
        &mut paid,
        &mut overdue,
        &provisional,
    )?;
    let suspended = state.liquidation_started || terms.legal_events.iter().any(|e| matches!(e,
        EbLegalEvent::SuspendExchange { first, last } if session.date >= *first && session.date <= *last));
    let mut order = submissions.iter().collect::<Vec<_>>();
    let mut sequences = std::collections::BTreeSet::new();
    let mut request = vec![0u64; n];
    for submission in &order {
        if submission.date != session.date
            || submission.tranche >= n
            || !sequences.insert(submission.sequence)
        {
            return Err(invalid("invalid/duplicate EB submission sequence"));
        }
        request[submission.tranche] = request[submission.tranche]
            .checked_add(submission.units)
            .ok_or_else(|| invalid("submission overflow"))?;
    }
    let mut available = state
        .lots
        .iter()
        .filter(|l| l.deliverable_on(session.date))
        .try_fold(0u64, |a, l| {
            a.checked_add(l.pledged_shares - l.reserved_shares)
        })
        .ok_or_else(|| invalid("pool share overflow"))?;
    let mut accepted = vec![0u64; n];
    let eligible = |i: usize| {
        !suspended
            && session.date >= terms.tranches[i].conversion_start
            && session.date <= terms.tranches[i].conversion_end
    };
    match &terms.allocation {
        EbAllocationRule::ProRata { remainder_priority } => {
            let demands = (0..n)
                .map(|i| {
                    if eligible(i) {
                        request[i].min(state.active_units[i])
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let shares = demands
                .iter()
                .enumerate()
                .map(|(i, q)| eb_entitlement(&terms.tranches[i], *q).map(|x| u128::from(x.0)))
                .collect::<Result<Vec<_>, _>>()?;
            let total = shares.iter().try_fold(0u128, |a, q| eb_add(a, *q))?;
            if total <= u128::from(available) {
                accepted.clone_from(&demands);
            } else {
                for i in 0..n {
                    accepted[i] = u64::try_from(
                        eb_mul(u128::from(demands[i]), u128::from(available))? / total,
                    )
                    .map_err(|_| invalid("pro-rata overflow"))?;
                }
                let shares_used = |units: &[u64]| {
                    units.iter().enumerate().try_fold(0u128, |a, (i, q)| {
                        eb_add(a, u128::from(eb_entitlement(&terms.tranches[i], *q)?.0))
                    })
                };
                let mut used = shares_used(&accepted)?;
                if used > u128::from(available) {
                    // Scaling units by already-rounded share demands can overbook
                    // the pool. Cap by whole share quotas before assigning extras.
                    for i in 0..n {
                        let quota = (shares[i] * u128::from(available) / total) as u64;
                        accepted[i] = units_fitting(&terms.tranches[i], accepted[i], quota);
                    }
                    used = shares_used(&accepted)?;
                }
                let mut left = available - used as u64;
                let mut work = 0usize;
                loop {
                    let mut changed = false;
                    for &i in remainder_priority {
                        if accepted[i] >= demands[i] {
                            continue;
                        }
                        let extra = eb_entitlement(&terms.tranches[i], accepted[i] + 1)?.0
                            - eb_entitlement(&terms.tranches[i], accepted[i])?.0;
                        if extra <= left {
                            accepted[i] += 1;
                            left -= extra;
                            changed = true;
                        }
                        work += 1;
                        if work > terms.max_joint_states {
                            return Err(CbPricingError::ResourceLimit(
                                "pro-rata whole-unit remainder budget".into(),
                            ));
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
        rule => {
            order.sort_by_key(|s| match rule {
                EbAllocationRule::TranchePriority(priority) => (
                    priority.iter().position(|i| *i == s.tranche).unwrap_or(n),
                    s.sequence,
                ),
                _ => (0, s.sequence),
            });
            for submission in order {
                let i = submission.tranche;
                if !eligible(i) {
                    continue;
                }
                let tranche = &terms.tranches[i];
                let requested =
                    accepted[i] + submission.units.min(state.active_units[i] - accepted[i]);
                let before = eb_entitlement(tranche, accepted[i])?.0;
                accepted[i] = units_fitting(tranche, requested, before + available);
                available -= eb_entitlement(tranche, accepted[i])?.0 - before;
            }
        }
    }
    let mut lot_order = (0..state.lots.len()).collect::<Vec<_>>();
    lot_order.sort_by(|a, b| state.lots[*a].id.cmp(&state.lots[*b].id));
    let mut tranche_order = (0..n).collect::<Vec<_>>();
    tranche_order.sort_by(|a, b| terms.tranches[*a].id.cmp(&terms.tranches[*b].id));
    if terms.allocation == EbAllocationRule::SubmissionSequenceReservations {
        tranche_order.sort_by_key(|i| {
            submissions
                .iter()
                .filter(|s| s.tranche == *i)
                .map(|s| s.sequence)
                .min()
        });
    }
    // Fund the aggregate account remainder before any reservation or cancellation.
    let mut cash_available = state
        .collateral_cash_minor_units
        .saturating_sub(eb_reserved_cash(&state)?);
    for &i in &tranche_order {
        let residual = eb_entitlement(&terms.tranches[i], accepted[i])?.1;
        let needed = residual.saturating_sub(cash_available);
        if needed > state.sponsor_free_cash_minor_units {
            accepted[i] = 0;
        } else {
            state.sponsor_free_cash_minor_units -= needed;
            state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, needed)?;
            topup_cash = eb_add(topup_cash, needed)?;
            cash_available = eb_add(cash_available, needed)? - residual;
        }
    }
    let mut reservations = vec![Vec::<(usize, u64)>::new(); n];
    let mut plan = Vec::new();
    if terms.allocation == EbAllocationRule::SubmissionSequenceReservations {
        let mut sequence = submissions.iter().collect::<Vec<_>>();
        sequence.sort_by_key(|s| s.sequence);
        let mut used = vec![0; n];
        for sub in sequence {
            let i = sub.tranche;
            let units = sub.units.min(accepted[i] - used[i]);
            let before = eb_entitlement(&terms.tranches[i], used[i])?.0;
            used[i] += units;
            plan.push((i, eb_entitlement(&terms.tranches[i], used[i])?.0 - before));
        }
    } else {
        for &i in &tranche_order {
            plan.push((i, eb_entitlement(&terms.tranches[i], accepted[i])?.0));
        }
    }
    for (i, mut remaining) in plan {
        for &lot in &lot_order {
            let l = &mut state.lots[lot];
            if !l.deliverable_on(session.date) {
                continue;
            }
            let take = remaining.min(l.pledged_shares - l.reserved_shares);
            if take > 0 {
                l.reserved_shares += take;
                remaining -= take;
                if let Some((_, q)) = reservations[i].iter_mut().find(|(index, _)| *index == lot) {
                    *q += take;
                } else {
                    reservations[i].push((lot, take));
                }
            }
        }
        if remaining != 0 {
            return Err(invalid("exchange allocation exceeds shared pool"));
        }
    }
    for i in tranche_order {
        rejected[i] = request[i] - accepted[i];
        if accepted[i] == 0 {
            continue;
        }
        let (shares, residual) = eb_entitlement(&terms.tranches[i], accepted[i])?;
        let lots = std::mem::take(&mut reservations[i]);
        state.active_units[i] -= accepted[i];
        reserved[i] = shares;
        let delivery = calendar
            .advance_business_days(session.date, terms.tranches[i].delivery_lag_sessions)?;
        if atomic_new {
            provisional.push(EbFrozenExchangeEntitlement {
                tranche: i,
                units: accepted[i],
                lot_shares: lots.clone(),
                delivery_date: delivery,
                exchange_price_minor_units: terms.tranches[i].exchange_price_minor_units,
                original_shares: shares,
                original_residual_minor_units: residual,
            });
        }
        state.pending_deliveries.push(EbPendingDelivery {
            tranche: i,
            units: accepted[i],
            lot_shares: lots,
            delivery_date: delivery,
            residual_minor_units: residual,
            residual_payment_date: delivery,
            shares_delivered: false,
            residual_paid: residual == 0,
        });
    }
    // Preflight every same-close obligation before paying any rank. In default,
    // the ordinary claim-ranked waterfall, not tranche IDs, decides payments.
    let mut maturity_due = vec![0; n];
    let mut due_by_rank = std::collections::BTreeMap::<u16, u128>::new();
    if !state.liquidation_started {
        for (i, t) in terms.tranches.iter().enumerate() {
            if session.date >= t.maturity_date {
                maturity_due[i] =
                    eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?;
                let rank = due_by_rank.entry(t.waterfall_rank).or_default();
                *rank = eb_add(*rank, maturity_due[i])?;
            }
        }
        if maturity_due.iter().any(|due| *due > 0) {
            for p in &state.pending_deliveries {
                if p.shares_delivered && !p.residual_paid && p.residual_payment_date <= session.date
                {
                    let rank = due_by_rank.entry(terms.pending_exchange_rank).or_default();
                    *rank = eb_add(*rank, p.residual_minor_units)?;
                }
            }
        }
        if !settlement_open.0 && maturity_due.iter().any(|q| *q > 0) {
            return Err(invalid(
                "maturity cash system closed; supply a resolved payment instant",
            ));
        }
        let due = due_by_rank.values().try_fold(0, |a, x| eb_add(a, *x))?;
        let free = state
            .collateral_cash_minor_units
            .saturating_sub(eb_reserved_cash(&state)?);
        let transfer = due.saturating_sub(free).min(if automatic_cure {
            state.sponsor_free_cash_minor_units
        } else {
            0
        });
        state.sponsor_free_cash_minor_units -= transfer;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, transfer)?;
        topup_cash = eb_add(topup_cash, transfer)?;
        let mut available = eb_add(free, transfer)?;
        for rank_due in due_by_rank.values() {
            if available < *rank_due {
                state.liquidation_started = true;
                break;
            }
            available -= *rank_due;
        }
    }
    let mut coverage = eb_coverage(terms, &state, session.stock_price, frozen, &provisional)?;
    if automatic_cure
        && !state.liquidation_started
        && coverage.debt_fen > 0
        && (state.cure_deadline.is_some() || coverage.below(terms.maintenance_ratio)?)
    {
        if state.cure_deadline.is_none() {
            state.cure_deadline =
                Some(calendar.advance_business_days(session.date, terms.cure_sessions)?);
        }
        let lot = &mut state.lots[terms.topup_lot];
        let (cash, shares) = coverage.replenish(
            terms.topup_target_ratio,
            state.sponsor_free_cash_minor_units,
            state.sponsor_free_shares,
            lot.covenant_weight,
        )?;
        topup_cash = eb_add(topup_cash, cash)?;
        state.sponsor_free_cash_minor_units -= cash;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, cash)?;
        topup_shares = shares;
        state.sponsor_free_shares -= shares;
        lot.pledged_shares = lot
            .pledged_shares
            .checked_add(shares)
            .ok_or_else(|| invalid("top-up share overflow"))?;
    }
    if state.cure_deadline.is_some() && !coverage.below(terms.topup_target_ratio)? {
        state.cure_deadline = None;
    }
    if coverage.below(terms.liquidation_ratio)?
        || state.cure_deadline.is_some_and(|d| session.date >= d)
    {
        state.liquidation_started = true;
    }
    // Atomic settlement barrier: all ingress, including late-discovered default,
    // restores old AND this-close applications before any atomic title transfer.
    if state.liquidation_started {
        for f in &provisional {
            let index = state
                .pending_deliveries
                .iter()
                .position(|p| f.matches(p))
                .ok_or_else(|| invalid("lost provisional reservation"))?;
            let claim = state.pending_deliveries.remove(index);
            if claim.shares_delivered {
                return Err(invalid("cannot restore completed delivery"));
            }
            for (lot, q) in claim.lot_shares {
                state.lots[lot].reserved_shares -= q;
            }
            state.active_units[f.tranche] = state.active_units[f.tranche]
                .checked_add(f.units)
                .ok_or_else(|| invalid("provisional unit overflow"))?;
        }
    } else {
        for (i, due) in maturity_due.into_iter().enumerate() {
            state.collateral_cash_minor_units -= due;
            paid[i] = eb_add(paid[i], due)?;
            if due > 0 {
                state.active_units[i] = 0;
            }
        }
    }
    settle_shares(&mut state, &mut delivered, &mut paid, &mut overdue, &[])?;
    let mut sold = 0u64;
    if state.liquidation_started {
        for (i, t) in terms.tranches.iter().enumerate() {
            state.liquidation_claims_minor_units[i] = eb_add(
                state.liquidation_claims_minor_units[i],
                eb_mul(u128::from(state.active_units[i]), t.principal_minor_units)?,
            )?;
            state.active_units[i] = 0;
        }
        let mut depth = session.max_sale_shares;
        for &i in &lot_order {
            let lot = &mut state.lots[i];
            if !lot.saleable_on(session.date) {
                continue;
            }
            let quantity = depth.min(lot.pledged_shares - lot.reserved_shares);
            lot.pledged_shares -= quantity;
            depth -= quantity;
            sold += quantity;
        }
        let impact = if session.impact_per_float == 0.0 {
            1.0
        } else {
            (-session.impact_per_float * sold as f64 / session.free_float_shares as f64).exp()
        };
        // Impact is the sole transcendental rounding boundary: canonicalize its
        // resulting unit quote, then multiply quantity/haircut exactly in fen.
        let price = if session.impact_per_float == 0.0 {
            session.stock_price
        } else {
            session.stock_price * impact
        };
        let fen = crate::state::cash_proceeds_fen(sold, price, session.liquidation_haircut)
            .ok_or_else(|| invalid("liquidation cash overflow"))?;
        state.collateral_cash_minor_units = eb_add(state.collateral_cash_minor_units, fen)?;
    }
    if settlement_open.0 {
        eb_waterfall(terms, &mut state, &mut paid, session.date)?;
    }
    state
        .pending_deliveries
        .retain(|p| !p.shares_delivered || !p.residual_paid);
    if state.cure_deadline.is_some()
        && eb_coverage(terms, &state, 0., frozen, &provisional)?.debt_fen == 0
    {
        state.cure_deadline = None;
    }
    eb_validate_frozen(terms, &state, frozen)?;
    Ok((
        EbPoolTransition {
            state,
            cash_paid_by_tranche: paid.iter().map(|x| *x as f64 / 100.0).collect(),
            cash_paid_minor_units_by_tranche: paid,
            shares_delivered_by_tranche: delivered,
            newly_reserved_shares_by_tranche: reserved,
            rejected_units_by_tranche: rejected,
            sponsor_cash_topup: topup_cash as f64 / 100.0,
            sponsor_share_topup: topup_shares,
            sold_shares: sold,
        },
        overdue,
    ))
}

struct EbPoolPricer<'a> {
    config: &'a EbPledgePoolConfig,
    nodes: &'a [EbPoolScenarioNode],
    market: &'a ConvertibleMarketSnapshot,
    calendar: &'a crate::ChinaExchangeCalendar,
    count: usize,
}

impl EbPoolPricer<'_> {
    fn value(
        &mut self,
        index: usize,
        mut state: EbPledgePoolState,
        depth: usize,
    ) -> Result<(Vec<f64>, f64, f64, f64), CbPricingError> {
        self.count += 1;
        if self.count > self.config.max_joint_states || depth > 128 {
            return Err(CbPricingError::ResourceLimit(
                "EB scenario state/depth budget".into(),
            ));
        }
        let node = &self.nodes[index];
        let mut session = node.session.clone();
        state.underlying_defaulted |= node.underlying_default;
        if state.underlying_defaulted {
            session.stock_price = 0.0;
        }
        state.liquidation_started |= node.issuer_default;
        let (transition, overdue) = advance_eb_pool_core(
            self.config,
            &state,
            &session,
            &node.submissions,
            self.calendar,
            true,
            &[],
            &[],
            false,
            (true, true),
            &mut vec![],
        )?;
        let mut values = transition
            .cash_paid_by_tranche
            .iter()
            .zip(&transition.shares_delivered_by_tranche)
            .map(|(c, q)| c + *q as f64 * session.stock_price)
            .collect::<Vec<_>>();
        let mut topup = transition.sponsor_cash_topup
            + transition.sponsor_share_topup as f64 * session.stock_price;
        let short = transition.rejected_units_by_tranche.iter().any(|q| *q > 0);
        let mut shortfall = f64::from(short);
        let mut frozen = overdue
            .iter()
            .map(|q| *q as f64 * session.stock_price)
            .sum::<f64>();
        if node.successors.is_empty() {
            let remaining = &transition.state;
            if remaining.active_units.iter().any(|n| *n != 0)
                || !remaining.pending_deliveries.is_empty()
                || (remaining
                    .liquidation_claims_minor_units
                    .iter()
                    .any(|c| *c > 0)
                    && ((!remaining.underlying_defaulted
                        && remaining.lots.iter().any(|l| l.pledged_shares > 0))
                        || remaining.collateral_cash_minor_units > 0))
            {
                return Err(CbPricingError::UnsupportedClause("EB scenario ends with unrealized collateral or pending claims; extend the legal realization tail".into()));
            }
        }
        for &(next, probability) in &node.successors {
            if probability == 0.0 {
                continue;
            }
            let df = self.market.discount_factor(
                (self.nodes[next].session.date - self.market.valuation_date) as f64 / 365.0,
            ) / self
                .market
                .discount_factor((session.date - self.market.valuation_date) as f64 / 365.0);
            let (child, cure, missed, delay) =
                self.value(next, transition.state.clone(), depth + 1)?;
            for (v, c) in values.iter_mut().zip(child) {
                *v += probability * df * c;
            }
            topup += probability * df * cure;
            if !short {
                shortfall += probability * missed;
            }
            frozen += probability * df * delay;
        }
        Ok((values, topup, shortfall, frozen))
    }
}

/// Conditional prices under supplied submissions, mandatory cure and one common
/// issuer/stock scenario law. This is not independent optimal tranche exercise.
pub fn price_eb_multi_tranche_pledge_pool(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgePoolConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<EbPledgePoolReport, CbPricingError> {
    eb_validate_pricing(contracts, market, config, scenario_nodes)?;
    let mut pricer = EbPoolPricer {
        config,
        nodes: scenario_nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
    };
    let (values, topup, shortfall, frozen) = pricer.value(0, config.initial.clone(), 0)?;
    let total = values.iter().sum();
    let prices = values
        .iter()
        .zip(&config.tranches)
        .map(|(v, t)| v / t.units as f64)
        .collect::<Vec<_>>();
    finite(&[total, topup, shortfall, frozen])?;
    finite(&prices)?;
    Ok(EbPledgePoolReport {
        price_per_unit_by_tranche: prices,
        total_active_and_pending_value: total,
        expected_sponsor_topup_value: topup,
        exchange_shortfall_probability: shortfall,
        delayed_frozen_recovery_value: frozen,
        joint_state_count: pricer.count,
    })
}

pub(super) fn eb_validate_pricing(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbPledgePoolConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<(), CbPricingError> {
    market.validate_for_pricing()?;
    eb_validate(config, &config.initial)?;
    if contracts.len() != config.tranches.len()
        || scenario_nodes.is_empty()
        || scenario_nodes.len() > 4096
        || scenario_nodes[0].session.date != market.valuation_date
    {
        return Err(invalid("EB contracts/scenario dimensions or root date"));
    }
    for (contract, terms) in contracts.iter().zip(&config.tranches) {
        if contract.spec.spec.instrument_class != InstrumentClass::Exchangeable
            || contract.valuation_date != market.valuation_date
            || contract.spec.spec.currency != contracts[0].spec.spec.currency
            || contract.spec.spec.currency != market.currency
            || contract.spec.spec.venue != market.venue
            || contract.calendar.version.venue != market.venue
            || contract.spec.spec.id.as_str() != terms.id
            || contract.spec.spec.conversion.window_start != terms.conversion_start
            || contract.spec.spec.conversion.window_end != terms.conversion_end
            || contract.effective_conversion_settlement_lag()? != terms.delivery_lag_sessions
            || contract.calendar != contracts[0].calendar
            || contract.spec.spec.maturity_date != terms.maturity_date
            || contract.spec.spec.maturity_redemption_pct != 100.0
            || contract.state.outstanding_principal != terms.principal_minor_units as f64 / 100.0
            || contract.state.conversion_price != terms.exchange_price_minor_units as f64 / 100.0
            || (contract.state.conversion_ratio * contract.state.conversion_price
                - contract.state.outstanding_principal)
                .abs()
                > 1e-10
        {
            return Err(invalid(
                "inconsistent EB common stock/calendar/tranche identity",
            ));
        }
        if !contract.spec.spec.coupons.is_empty()
            || !contract.spec.spec.corporate_actions.is_empty()
            || !contract.spec.spec.resets.is_empty()
            || !market.dividends.is_empty()
            || !contract.spec.spec.issuer_calls.is_empty()
            || !contract.spec.spec.holder_puts.is_empty()
            || contract.spec.spec.make_whole.is_some()
            || contract
                .spec
                .spec
                .conversion
                .mandatory_conversion_date
                .is_some()
            || !contract.spec.spec.conversion.suspension_windows.is_empty()
            || contract.spec.spec.transfer_restrictions.restricted
            || contract
                .spec
                .spec
                .transfer_restrictions
                .conversion_lockup_until
                .is_some()
            || contract.spec.spec.conversion.minimum_units != 1.0
            || contract.spec.spec.conversion_settlement.minimum_units != 1.0
            || !contract.spec.spec.conversion.fractional_cash_in_lieu
            || !contract
                .spec
                .spec
                .conversion_settlement
                .fractional_cash_in_lieu
            || contract.spec.spec.conversion.accrued_interest
            || contract
                .spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
            || !contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
            || contract.spec.spec.default_terms.default_date.is_some()
            || contract.spec.spec.default_terms.accrued_coupon
            || market.cross_currency.is_some()
            || contract
                .event_book
                .events
                .iter()
                .any(|e| !matches!(e.kind, EventKind::Redemption))
        {
            return Err(CbPricingError::UnsupportedClause("resolve EB distributions into session fen inputs; corporate price/share adjustments require a normalized pool".into()));
        }
    }
    for node in scenario_nodes {
        if !node.successors.is_empty()
            && (node.successors.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(invalid("EB scenario probabilities must sum to one"));
        }
        for &(i, p) in &node.successors {
            if !p.is_finite()
                || p < 0.0
                || scenario_nodes
                    .get(i)
                    .is_none_or(|n| n.session.date <= node.session.date)
            {
                return Err(invalid("EB scenarios must be date-ordered and acyclic"));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbGameDividendRule {
    FullPassThrough,
    /// Only the newly accrued excess over this cumulative per-share threshold.
    CumulativeExcess {
        threshold_minor_units_per_share: u128,
    },
    /// Additive K := K - dividend; requires the corresponding contract convention.
    ConversionPriceAdjust,
    EscrowRetention,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbSponsorCureAction {
    Defer,
    StrategicDefault,
    TopUp {
        cash_minor_units: u128,
        /// Stable source IDs; transfer preserves restrictions and judicial status.
        share_lots: Vec<(String, u64)>,
        fee_minor_units: u128,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbGameSettlementConvention {
    /// Expressly admitted protected-property convention of the compatibility API.
    ConfirmedProtectedAtElection,
    /// Until atomic delivery/cancellation, provisional units remain debt on default.
    AtomicAtDelivery,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbGameSecurityConvention {
    /// Nonpayment and authorized covenant default accelerate the common pool.
    SharedCrossDefault,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbGameDividendEvent {
    pub record_date: Date,
    pub ex_date: Date,
    pub payment_date: Date,
    pub minor_units_per_share: u128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbGameDividendReceivable {
    pub event_index: usize,
    pub pool_source_minor_units: u128,
    pub sponsor_source_minor_units: u128,
    pub funded_shortfall_minor_units: u128,
    pub holder_cash_minor_units: Vec<u128>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbFrozenExchangeEntitlement {
    pub tranche: usize,
    pub units: u64,
    pub lot_shares: Vec<(usize, u64)>,
    pub delivery_date: Date,
    pub exchange_price_minor_units: u64,
    pub original_shares: u64,
    pub original_residual_minor_units: u128,
}
type EbReservation<'a> = (usize, u64, Date, &'a [(usize, u64)]);
impl EbPendingDelivery {
    fn reservation(&self) -> EbReservation<'_> {
        (
            self.tranche,
            self.units,
            self.delivery_date,
            &self.lot_shares,
        )
    }
}
impl EbFrozenExchangeEntitlement {
    fn reservation(&self) -> EbReservation<'_> {
        (
            self.tranche,
            self.units,
            self.delivery_date,
            &self.lot_shares,
        )
    }
    pub(super) fn matches(&self, p: &EbPendingDelivery) -> bool {
        self.reservation() == p.reservation()
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbGamePoolState {
    pub pool: EbPledgePoolState,
    pub unpledged_lots: Vec<EbShareLot>,
    pub exchange_prices_minor_units: Vec<u64>,
    pub frozen_entitlements: Vec<EbFrozenExchangeEntitlement>,
    /// These pending reservations are debt, not protected beneficial ownership.
    /// They are disjoint from pool.active_units and restored once on default.
    pub provisional_exchanges: Vec<EbFrozenExchangeEntitlement>,
    pub reserved_cash_minor_units: u128,
    pub dividend_receivables: Vec<EbGameDividendReceivable>,
    pub cumulative_dividends_minor_units_per_share: Vec<u128>,
    pub covenant_history: Vec<bool>,
    pub cure_notice_date: Option<Date>,
}
impl EbGamePoolState {
    pub fn from_pool(
        pool: &EbPledgePoolConfig,
        unpledged_lots: Vec<EbShareLot>,
    ) -> Result<Self, CbPricingError> {
        eb_validate(pool, &pool.initial)?;
        let mut frozen = Vec::new();
        for p in &pool.initial.pending_deliveries {
            let (shares, residual) = eb_entitlement(&pool.tranches[p.tranche], p.units)?;
            frozen.push(EbFrozenExchangeEntitlement {
                tranche: p.tranche,
                units: p.units,
                lot_shares: p.lot_shares.clone(),
                delivery_date: p.delivery_date,
                exchange_price_minor_units: pool.tranches[p.tranche].exchange_price_minor_units,
                original_shares: shares,
                original_residual_minor_units: residual,
            });
        }
        Ok(Self {
            pool: pool.initial.clone(),
            unpledged_lots,
            exchange_prices_minor_units: pool
                .tranches
                .iter()
                .map(|t| t.exchange_price_minor_units)
                .collect(),
            frozen_entitlements: frozen,
            provisional_exchanges: vec![],
            reserved_cash_minor_units: eb_reserved_cash(&pool.initial)?,
            dividend_receivables: vec![],
            cumulative_dividends_minor_units_per_share: vec![0; pool.tranches.len()],
            covenant_history: vec![],
            cure_notice_date: None,
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbTopupDividendGameConfig {
    pub pool: EbPledgePoolConfig,
    pub initial: EbGamePoolState,
    pub settlement: EbGameSettlementConvention,
    pub security: EbGameSecurityConvention,
    pub allow_strategic_default: bool,
    pub sponsor_actions: Vec<EbSponsorCureAction>,
    /// Empty uses supplied submissions. Otherwise one finite grid per tranche,
    /// with the following explicit sequential move order (0 means wait).
    pub holder_submission_choices: Vec<Vec<u64>>,
    pub holder_move_order: Vec<usize>,
    pub dividend_rules: Vec<EbGameDividendRule>,
    pub dividends: Vec<EbGameDividendEvent>,
    pub fund_dividend_shortfall_from_sponsor: bool,
    pub breach_window_sessions: usize,
    pub breach_required_sessions: usize,
    pub max_joint_states: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbGamePoolTransition {
    pub state: EbGamePoolState,
    pub pool_transition: EbPoolTransition,
    pub dividend_cash_by_tranche_minor_units: Vec<u128>,
    pub dividend_source_minor_units: u128,
    pub overdue_shares_delivered_by_tranche: Vec<u64>,
    pub sponsor_fee_minor_units: u128,
    pub sponsor_cash_transferred_minor_units: u128,
    pub sponsor_shares_transferred: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbTopupDividendGameReport {
    pub price_per_unit_by_tranche: Vec<f64>,
    pub sponsor_wealth: f64,
    pub initial_sponsor_action: EbSponsorCureAction,
    pub initial_holder_submissions: Vec<EbExchangeSubmission>,
    pub expected_topup_value: f64,
    pub delayed_frozen_recovery_value: f64,
    pub exchange_shortfall_probability: f64,
    pub joint_state_count: usize,
    pub maximum_unilateral_deviation_residual: f64,
}

pub(super) fn eb_game_terms(
    config: &EbTopupDividendGameConfig,
    state: &EbGamePoolState,
) -> Result<EbPledgePoolConfig, CbPricingError> {
    let n = config.pool.tranches.len();
    if state.exchange_prices_minor_units.len() != n
        || state.exchange_prices_minor_units.contains(&0)
        || config.dividend_rules.len() != n
        || state.cumulative_dividends_minor_units_per_share.len() != n
        || state.reserved_cash_minor_units != eb_reserved_cash(&state.pool)?
        || state.pool.collateral_cash_minor_units < state.reserved_cash_minor_units
        || state.pool.sponsor_free_shares != 0
        || config.breach_window_sessions == 0
        || config.breach_window_sessions > 128
        || config.breach_required_sessions == 0
        || config.breach_required_sessions > config.breach_window_sessions
        || state.covenant_history.len() > config.breach_window_sessions
        || config.sponsor_actions.is_empty()
        || config.sponsor_actions.len() > 128
        || config.max_joint_states == 0
    {
        return Err(invalid(
            "invalid EB game accounts/dimensions; sponsor shares must be identified lots",
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for l in &state.unpledged_lots {
        if l.id.is_empty()
            || !ids.insert(&l.id)
            || l.reserved_shares != 0
            || !l.covenant_weight.is_finite()
            || !(0.0..=1.0).contains(&l.covenant_weight)
        {
            return Err(invalid("invalid identified unpledged lot"));
        }
    }
    for e in &config.dividends {
        if e.ex_date < e.record_date || e.payment_date < e.ex_date {
            return Err(invalid("EB dividend chronology"));
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for r in &state.dividend_receivables {
        if r.event_index >= config.dividends.len()
            || !seen.insert(r.event_index)
            || r.holder_cash_minor_units.len() != n
            || r.holder_cash_minor_units
                .iter()
                .try_fold(0, |a, x| eb_add(a, *x))?
                > eb_add(r.pool_source_minor_units, r.funded_shortfall_minor_units)?
        {
            return Err(invalid("unfunded or duplicated EB dividend receivable"));
        }
    }
    let pending = state
        .pool
        .pending_deliveries
        .iter()
        .map(|p| (p.reservation(), p))
        .collect::<BTreeMap<_, _>>();
    let frozen = state
        .frozen_entitlements
        .iter()
        .map(|f| (f.reservation(), f))
        .collect::<BTreeMap<_, _>>();
    if pending.len() != state.pool.pending_deliveries.len()
        || frozen.len() != state.frozen_entitlements.len()
        || pending.keys().ne(frozen.keys())
    {
        return Err(invalid(
            "frozen EB entitlements must identify each pending claim once",
        ));
    }
    let mut seen = BTreeSet::new();
    for f in &state.provisional_exchanges {
        let key = f.reservation();
        if config.settlement != EbGameSettlementConvention::AtomicAtDelivery
            || !seen.insert(key)
            || pending.get(&key).is_none_or(|p| p.shares_delivered)
            || frozen.get(&key) != Some(&f)
        {
            return Err(invalid("invalid provisional EB liability"));
        }
    }
    let mut terms = config.pool.clone();
    for (t, k) in terms
        .tranches
        .iter_mut()
        .zip(&state.exchange_prices_minor_units)
    {
        t.exchange_price_minor_units = *k;
    }
    // Dividends are funded once by the wrapper, not again by the legacy flag.
    terms.pass_reserved_dividends_to_holders = false;
    eb_validate_frozen(&terms, &state.pool, &state.frozen_entitlements)?;
    Ok(terms)
}

/// Transactional sponsor action followed by holder processing. No-cure is never
/// followed by the compatibility adapter's automatic cash-first top-up.
pub fn advance_eb_pool_with_action(
    terms: &EbTopupDividendGameConfig,
    input: &EbGamePoolState,
    node: &EbPoolScenarioNode,
    action: &EbSponsorCureAction,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbGamePoolTransition, CbPricingError> {
    advance_eb_pool_with_action_recorded(
        terms,
        input,
        node,
        action,
        calendar,
        (true, true),
        &mut vec![],
    )
}

pub(super) fn advance_eb_pool_with_action_recorded(
    terms: &EbTopupDividendGameConfig,
    input: &EbGamePoolState,
    node: &EbPoolScenarioNode,
    action: &EbSponsorCureAction,
    calendar: &crate::ChinaExchangeCalendar,
    settlement_open: (bool, bool),
    deliveries: &mut Vec<(usize, usize, u64, u64)>,
) -> Result<EbGamePoolTransition, CbPricingError> {
    eb_check_cure_edge(&input.pool, node.session.date)?;
    let mut pool_terms = eb_game_terms(terms, input)?;
    let mut state = input.clone();
    let date = node.session.date;
    if node.session.dividend_minor_units_per_share != 0 {
        return Err(invalid(
            "EB game dividends require record/ex/pay events, not duplicate session cash",
        ));
    }
    if let Some(last) = state.pool.last_session
        && terms.dividends.iter().any(|e| {
            [e.record_date, e.ex_date, e.payment_date]
                .iter()
                .any(|d| last < *d && *d < date)
        })
    {
        return Err(invalid("EB game skips a dividend phase date"));
    }
    if state.pool.last_session.is_none()
        && terms.dividends.iter().enumerate().any(|(i, e)| {
            e.record_date < date
                && e.payment_date >= date
                && !state
                    .dividend_receivables
                    .iter()
                    .any(|r| r.event_index == i)
        })
    {
        return Err(invalid(
            "past dividend record date requires a seeded receivable",
        ));
    }
    for lot in &mut state.unpledged_lots {
        if lot.freeze_release_date.is_some_and(|d| date >= d) {
            lot.judicially_frozen = false;
            lot.freeze_release_date = None;
        }
    }
    let n = pool_terms.tranches.len();
    let mut dividend_paid = vec![0u128; n];
    let mut sources = 0u128;
    for (index, e) in terms.dividends.iter().enumerate() {
        if e.record_date == date {
            let pool_shares = state
                .pool
                .lots
                .iter()
                .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
            let sponsor_shares = state
                .unpledged_lots
                .iter()
                .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
            let pool_source = eb_mul(pool_shares, e.minor_units_per_share)?;
            let sponsor_source = eb_mul(sponsor_shares, e.minor_units_per_share)?;
            let mut payouts = vec![0; n];
            for i in 0..n {
                let active = eb_entitlement(&pool_terms.tranches[i], state.pool.active_units[i])?.0;
                let pending = state
                    .pool
                    .pending_deliveries
                    .iter()
                    .filter(|p| p.tranche == i && !p.shares_delivered)
                    .try_fold(0u128, |a, p| {
                        p.lot_shares
                            .iter()
                            .try_fold(a, |a, (_, q)| eb_add(a, u128::from(*q)))
                    })?;
                let previous = state.cumulative_dividends_minor_units_per_share[i];
                let cumulative = eb_add(previous, e.minor_units_per_share)?;
                let pass = match terms.dividend_rules[i] {
                    EbGameDividendRule::FullPassThrough => e.minor_units_per_share,
                    EbGameDividendRule::CumulativeExcess {
                        threshold_minor_units_per_share: h,
                    } => cumulative.saturating_sub(h) - previous.saturating_sub(h),
                    _ => 0,
                };
                payouts[i] = eb_mul(eb_add(u128::from(active), pending)?, pass)?;
                state.cumulative_dividends_minor_units_per_share[i] = cumulative;
            }
            let payout = payouts.iter().try_fold(0, |a, x| eb_add(a, *x))?;
            let short = payout.saturating_sub(pool_source);
            if short > 0
                && (!terms.fund_dividend_shortfall_from_sponsor
                    || short > state.pool.sponsor_free_cash_minor_units)
            {
                return Err(invalid("EB dividend entitlement lacks authorized funding"));
            }
            state.pool.sponsor_free_cash_minor_units -= short;
            state.dividend_receivables.push(EbGameDividendReceivable {
                event_index: index,
                pool_source_minor_units: pool_source,
                sponsor_source_minor_units: sponsor_source,
                funded_shortfall_minor_units: short,
                holder_cash_minor_units: payouts,
            });
        }
        if e.ex_date == date {
            for (i, rule) in terms.dividend_rules.iter().enumerate() {
                if *rule == EbGameDividendRule::ConversionPriceAdjust {
                    let amount = u64::try_from(e.minor_units_per_share)
                        .map_err(|_| invalid("EB strike adjustment overflow"))?;
                    state.exchange_prices_minor_units[i] = state.exchange_prices_minor_units[i]
                        .checked_sub(amount)
                        .filter(|k| *k > 0)
                        .ok_or_else(|| invalid("EB dividend exhausts conversion price"))?;
                    pool_terms.tranches[i].exchange_price_minor_units =
                        state.exchange_prices_minor_units[i];
                }
            }
        }
    }
    let mut remaining = Vec::new();
    for r in state.dividend_receivables.drain(..) {
        if terms.dividends[r.event_index].payment_date == date {
            let source = eb_add(r.pool_source_minor_units, r.funded_shortfall_minor_units)?;
            sources = eb_add(
                sources,
                eb_add(r.pool_source_minor_units, r.sponsor_source_minor_units)?,
            )?;
            let payout = r
                .holder_cash_minor_units
                .iter()
                .try_fold(0, |a, x| eb_add(a, *x))?;
            state.pool.collateral_cash_minor_units =
                eb_add(state.pool.collateral_cash_minor_units, source - payout)?;
            state.pool.sponsor_free_cash_minor_units = eb_add(
                state.pool.sponsor_free_cash_minor_units,
                r.sponsor_source_minor_units,
            )?;
            for (paid, p) in dividend_paid.iter_mut().zip(r.holder_cash_minor_units) {
                *paid = eb_add(*paid, p)?;
            }
        } else {
            remaining.push(r);
        }
    }
    state.dividend_receivables = remaining;
    let mut session = node.session.clone();
    state.pool.underlying_defaulted |= node.underlying_default;
    if state.pool.underlying_defaulted {
        session.stock_price = 0.0;
    }
    // Covenant history observes once, before discretionary replenishment.
    let coverage = eb_coverage(
        &pool_terms,
        &state.pool,
        session.stock_price,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
    )?;
    state
        .covenant_history
        .push(coverage.below(pool_terms.maintenance_ratio)?);
    if state.covenant_history.len() > terms.breach_window_sessions {
        state.covenant_history.remove(0);
    }
    let breach =
        state.covenant_history.iter().filter(|b| **b).count() >= terms.breach_required_sessions;
    if !state.pool.liquidation_started && breach && state.pool.cure_deadline.is_none() {
        state.pool.cure_deadline =
            Some(calendar.advance_business_days(date, pool_terms.cure_sessions)?);
        state.cure_notice_date = Some(date);
    }
    let mut cash_transfer = 0u128;
    let mut shares_transfer = 0u64;
    let mut fee = 0u128;
    match action {
        EbSponsorCureAction::Defer => {}
        EbSponsorCureAction::StrategicDefault => {
            if !terms.allow_strategic_default
                || coverage.debt_fen == 0
                || !(breach || state.pool.cure_deadline.is_some() || node.issuer_default)
            {
                return Err(invalid("strategic default is not legally available"));
            }
            state.pool.liquidation_started = true;
        }
        EbSponsorCureAction::TopUp {
            cash_minor_units,
            share_lots,
            fee_minor_units,
        } => {
            let total = eb_add(*cash_minor_units, *fee_minor_units)?;
            if state.pool.liquidation_started
                || node.issuer_default
                || total > state.pool.sponsor_free_cash_minor_units
            {
                return Err(invalid("infeasible sponsor cash plan"));
            }
            let mut seen = std::collections::BTreeSet::new();
            for (id, q) in share_lots {
                if !seen.insert(id) {
                    return Err(invalid("duplicate sponsor source lot"));
                }
                let source = state
                    .unpledged_lots
                    .iter_mut()
                    .find(|l| l.id == *id)
                    .ok_or_else(|| invalid("unknown sponsor source lot"))?;
                if source.judicially_frozen
                    || !source.deliverable_on(date)
                    || *q > source.pledged_shares
                {
                    return Err(invalid("ineligible or insufficient sponsor source lot"));
                }
                let mut transfer = source.clone();
                transfer.pledged_shares = *q;
                source.pledged_shares -= *q;
                if let Some(target) = state.pool.lots.iter_mut().find(|l| l.id == *id) {
                    if target.unlock_date != transfer.unlock_date
                        || target.judicially_frozen != transfer.judicially_frozen
                        || target.covenant_weight != transfer.covenant_weight
                        || target.freeze_release_date != transfer.freeze_release_date
                    {
                        return Err(invalid("source/pledged lot attributes differ"));
                    }
                    target.pledged_shares = target
                        .pledged_shares
                        .checked_add(*q)
                        .ok_or_else(|| invalid("pledged share overflow"))?;
                } else {
                    state.pool.lots.push(transfer);
                }
                shares_transfer = shares_transfer
                    .checked_add(*q)
                    .ok_or_else(|| invalid("share topup overflow"))?;
            }
            state.pool.sponsor_free_cash_minor_units -= total;
            state.pool.collateral_cash_minor_units =
                eb_add(state.pool.collateral_cash_minor_units, *cash_minor_units)?;
            cash_transfer = *cash_minor_units;
            fee = *fee_minor_units;
        }
    }
    state.pool.liquidation_started |= node.issuer_default;
    let coverage = eb_coverage(
        &pool_terms,
        &state.pool,
        session.stock_price,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
    )?;
    if !coverage.below(pool_terms.topup_target_ratio)? {
        state.pool.cure_deadline = None;
        state.cure_notice_date = None;
    }
    if coverage.below(pool_terms.liquidation_ratio)?
        || state.pool.cure_deadline.is_some_and(|d| date >= d)
    {
        state.pool.liquidation_started = true;
    }
    let sponsor_cash_before = state.pool.sponsor_free_cash_minor_units;
    let (transition, overdue) = advance_eb_pool_core(
        &pool_terms,
        &state.pool,
        &session,
        &node.submissions,
        calendar,
        false,
        &state.frozen_entitlements,
        &state.provisional_exchanges,
        terms.settlement == EbGameSettlementConvention::AtomicAtDelivery,
        settlement_open,
        deliveries,
    )?;
    for p in &transition.state.pending_deliveries {
        if !state.frozen_entitlements.iter().any(|f| f.matches(p)) {
            let (q, r) = eb_entitlement(&pool_terms.tranches[p.tranche], p.units)?;
            let f = EbFrozenExchangeEntitlement {
                tranche: p.tranche,
                units: p.units,
                lot_shares: p.lot_shares.clone(),
                delivery_date: p.delivery_date,
                exchange_price_minor_units: pool_terms.tranches[p.tranche]
                    .exchange_price_minor_units,
                original_shares: q,
                original_residual_minor_units: r,
            };
            if terms.settlement == EbGameSettlementConvention::AtomicAtDelivery
                && !p.shares_delivered
            {
                state.provisional_exchanges.push(f.clone());
            }
            state.frozen_entitlements.push(f);
        }
    }
    state.pool = transition.state.clone();
    state
        .frozen_entitlements
        .retain(|f| state.pool.pending_deliveries.iter().any(|p| f.matches(p)));
    state.provisional_exchanges.retain(|f| {
        state
            .pool
            .pending_deliveries
            .iter()
            .any(|p| f.matches(p) && !p.shares_delivered)
    });
    state.reserved_cash_minor_units = eb_reserved_cash(&state.pool)?;
    if state.pool.cure_deadline.is_none() {
        state.cure_notice_date = None;
    }
    // The common core may fund new residuals from explicitly debited free cash.
    let core_transfer = sponsor_cash_before - state.pool.sponsor_free_cash_minor_units;
    cash_transfer = eb_add(cash_transfer, core_transfer)?;
    eb_game_terms(terms, &state)?;
    Ok(EbGamePoolTransition {
        state,
        pool_transition: transition,
        dividend_cash_by_tranche_minor_units: dividend_paid,
        dividend_source_minor_units: sources,
        overdue_shares_delivered_by_tranche: overdue,
        sponsor_fee_minor_units: fee,
        sponsor_cash_transferred_minor_units: cash_transfer,
        sponsor_shares_transferred: shares_transfer,
    })
}

#[derive(Clone)]
struct EbGameValue {
    holders: Vec<f64>,
    sponsor: f64,
    topup: f64,
    delayed: f64,
    shortfall: f64,
    action: EbSponsorCureAction,
    submissions: Vec<EbExchangeSubmission>,
}
struct EbGameSolver<'a> {
    config: &'a EbTopupDividendGameConfig,
    nodes: &'a [EbPoolScenarioNode],
    market: &'a ConvertibleMarketSnapshot,
    calendar: &'a crate::ChinaExchangeCalendar,
    count: usize,
    residual: f64,
}
impl EbGameSolver<'_> {
    fn tick(&mut self) -> Result<(), CbPricingError> {
        self.count += 1;
        if self.count > self.config.max_joint_states {
            return Err(CbPricingError::ResourceLimit(
                "EB finite game budget".into(),
            ));
        }
        Ok(())
    }
    fn finish(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        action: &EbSponsorCureAction,
        submissions: Vec<EbExchangeSubmission>,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        let mut node = self.nodes[index].clone();
        node.submissions = submissions.clone();
        let transition =
            advance_eb_pool_with_action(self.config, state, &node, action, self.calendar)?;
        let stock = if transition.state.pool.underlying_defaulted {
            0.0
        } else {
            node.session.stock_price
        };
        let mut value = EbGameValue {
            holders: transition
                .pool_transition
                .cash_paid_by_tranche
                .iter()
                .zip(&transition.pool_transition.shares_delivered_by_tranche)
                .zip(&transition.dividend_cash_by_tranche_minor_units)
                .map(|((c, q), d)| c + *q as f64 * stock + *d as f64 / 100.0)
                .collect(),
            sponsor: 0.0,
            topup: transition.sponsor_cash_transferred_minor_units as f64 / 100.0
                + transition.sponsor_shares_transferred as f64 * stock,
            delayed: transition
                .overdue_shares_delivered_by_tranche
                .iter()
                .map(|q| *q as f64 * stock)
                .sum(),
            shortfall: f64::from(
                transition
                    .pool_transition
                    .rejected_units_by_tranche
                    .iter()
                    .any(|q| *q > 0),
            ),
            action: action.clone(),
            submissions,
        };
        if node.successors.is_empty() {
            let st = &transition.state;
            let pool = &st.pool;
            if pool.active_units.iter().any(|u| *u > 0)
                || !pool.pending_deliveries.is_empty()
                || !st.dividend_receivables.is_empty()
                || pool.lots.iter().any(|l| {
                    l.pledged_shares > 0 && !l.saleable_on(node.session.date) && stock > 0.0
                })
                || pool.liquidation_claims_minor_units.iter().any(|c| *c > 0)
                    && (pool.collateral_cash_minor_units > 0
                        || pool
                            .lots
                            .iter()
                            .any(|l| l.pledged_shares > 0 && stock > 0.0))
            {
                return Err(CbPricingError::UnsupportedClause(
                    "EB game needs the full realization/dividend tail".into(),
                ));
            }
            value.sponsor = pool.sponsor_free_cash_minor_units as f64 / 100.0
                + st.unpledged_lots
                    .iter()
                    .map(|l| l.pledged_shares as f64 * stock)
                    .sum::<f64>()
                + pool.collateral_cash_minor_units as f64 / 100.0
                + pool
                    .lots
                    .iter()
                    .map(|l| l.pledged_shares as f64 * stock)
                    .sum::<f64>();
        }
        for (next, p) in node.successors {
            if p == 0.0 {
                continue;
            }
            let df = self.market.discount_factor(
                (self.nodes[next].session.date - self.market.valuation_date) as f64 / 365.0,
            ) / self
                .market
                .discount_factor((node.session.date - self.market.valuation_date) as f64 / 365.0);
            let child = self.visit(next, &transition.state, depth + 1)?;
            for (v, c) in value.holders.iter_mut().zip(child.holders) {
                *v += p * df * c;
            }
            value.sponsor += p * df * child.sponsor;
            value.topup += p * df * child.topup;
            value.delayed += p * df * child.delayed;
            if value.shortfall != 1.0 {
                value.shortfall += p * child.shortfall;
            }
        }
        Ok(value)
    }
    fn holders(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        action: &EbSponsorCureAction,
        rank: usize,
        submissions: Vec<EbExchangeSubmission>,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        if self.config.holder_submission_choices.is_empty() {
            return self.finish(
                index,
                state,
                action,
                self.nodes[index].submissions.clone(),
                depth,
            );
        }
        if rank == self.config.holder_move_order.len() {
            return self.finish(index, state, action, submissions, depth);
        }
        let i = self.config.holder_move_order[rank];
        let mut values = Vec::new();
        for units in self.config.holder_submission_choices[i].clone() {
            if units > state.pool.active_units[i] {
                continue;
            }
            let mut subs = submissions.clone();
            if units > 0 {
                subs.push(EbExchangeSubmission {
                    date: self.nodes[index].session.date,
                    sequence: rank as u64,
                    tranche: i,
                    units,
                });
            }
            values.push(self.holders(index, state, action, rank + 1, subs, depth)?);
        }
        let best = values
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.holders[i]
                    .total_cmp(&b.holders[i])
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("empty EB holder feasible grid"))?;
        for v in &values {
            self.residual = self
                .residual
                .max((v.holders[i] - values[best].holders[i]).max(0.0));
        }
        Ok(values.swap_remove(best))
    }
    fn visit(
        &mut self,
        index: usize,
        state: &EbGamePoolState,
        depth: usize,
    ) -> Result<EbGameValue, CbPricingError> {
        self.tick()?;
        if depth > 128 {
            return Err(CbPricingError::ResourceLimit("EB finite game depth".into()));
        }
        let mut common = self.nodes[index].clone();
        common.submissions.clear();
        advance_eb_pool_with_action(
            self.config,
            state,
            &common,
            &EbSponsorCureAction::Defer,
            self.calendar,
        )?;
        let mut values = Vec::new();
        for action in self.config.sponsor_actions.clone() {
            // Probe feasibility only, not continuation errors. A missing tail is
            // an invalid game, not a strategy that may be silently discarded.
            let mut probe = self.nodes[index].clone();
            probe.submissions.clear();
            match advance_eb_pool_with_action(self.config, state, &probe, &action, self.calendar) {
                Ok(_) => values.push(self.holders(index, state, &action, 0, vec![], depth)?),
                Err(CbPricingError::InvalidInput(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        let best = values
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.sponsor.total_cmp(&b.sponsor).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i)
            .ok_or_else(|| invalid("no feasible EB sponsor action"))?;
        for v in &values {
            self.residual = self
                .residual
                .max((v.sponsor - values[best].sponsor).max(0.0));
        }
        Ok(values.swap_remove(best))
    }
}

/// Finite sequential sponsor/holder game on a common branching conditional law.
/// Fees are debited once; top-ups are wealth transfers, not an additional expense.
pub fn solve_eb_topup_dividend_game(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbTopupDividendGameConfig,
    scenario_nodes: &[EbPoolScenarioNode],
) -> Result<EbTopupDividendGameReport, CbPricingError> {
    eb_validate_pricing(contracts, market, &config.pool, scenario_nodes)?;
    eb_game_terms(config, &config.initial)?;
    for (c, rule) in contracts.iter().zip(&config.dividend_rules) {
        if *rule == EbGameDividendRule::ConversionPriceAdjust
            && !config.dividends.is_empty()
            && c.spec.spec.conversion.exchangeable_dividend_rule
                != crate::ExchangeableDividendRule::AdditiveConversionPrice
        {
            return Err(invalid(
                "EB game additive dividend adjustment must match the contract",
            ));
        }
    }
    let n = config.pool.tranches.len();
    if !config.holder_submission_choices.is_empty() {
        let unique = config
            .holder_move_order
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if config.holder_submission_choices.len() != n
            || config
                .holder_submission_choices
                .iter()
                .any(|v| v.is_empty() || v.len() > 64 || !v.contains(&0))
            || config.holder_move_order.len() != n
            || unique.len() != n
            || config.holder_move_order.iter().any(|i| *i >= n)
        {
            return Err(invalid("invalid EB sequential holder grids/ranks"));
        }
    }
    let mut solver = EbGameSolver {
        config,
        nodes: scenario_nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
        residual: 0.0,
    };
    let value = solver.visit(0, &config.initial, 0)?;
    finite(&value.holders)?;
    finite(&[value.sponsor, value.topup, value.delayed, value.shortfall])?;
    Ok(EbTopupDividendGameReport {
        price_per_unit_by_tranche: value
            .holders
            .iter()
            .zip(&config.pool.tranches)
            .map(|(v, t)| v / t.units as f64)
            .collect(),
        sponsor_wealth: value.sponsor,
        initial_sponsor_action: value.action,
        initial_holder_submissions: value.submissions,
        expected_topup_value: value.topup,
        delayed_frozen_recovery_value: value.delayed,
        exchange_shortfall_probability: value.shortfall,
        joint_state_count: solver.count,
        maximum_unilateral_deviation_residual: solver.residual,
    })
}

pub(super) fn eb_check_cure_edge(
    state: &EbPledgePoolState,
    next: Date,
) -> Result<(), CbPricingError> {
    if let (Some(previous), Some(deadline)) = (state.last_session, state.cure_deadline)
        && previous < deadline
        && deadline < next
        && (!state.pending_deliveries.is_empty() || state.active_units.iter().any(|q| *q > 0))
    {
        return Err(invalid("EB scenario skips a live cure deadline"));
    }
    Ok(())
}
