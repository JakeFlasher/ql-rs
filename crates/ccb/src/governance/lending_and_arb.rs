use super::*;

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
    pub(super) fn total(&self) -> Result<u128, CbPricingError> {
        lending_add(
            lending_add(self.free_cash_fen, self.restricted_short_proceeds_fen)?,
            self.margin_collateral_fen,
        )
    }
    pub(super) fn spend(&mut self, amount: u128, restricted: bool) -> Result<(), CbPricingError> {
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
pub(super) fn lending_add(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("lending money overflow"))
}
pub(super) fn lending_mul(a: u128, b: u128) -> Result<u128, CbPricingError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("lending money overflow"))
}
pub(super) fn lending_shares(a: u64, b: u64) -> Result<u64, CbPricingError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("lending share overflow"))
}
pub(super) fn lending_cash(q: u64, p: u128) -> Result<u128, CbPricingError> {
    lending_mul(u128::from(q), p)
}
pub(super) fn lending_ratio(n: u128, ratio: f64) -> Result<u128, CbPricingError> {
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
pub(super) fn lending_position(
    s: &CbInstitutionalLendingState,
) -> Result<(u64, u64), CbPricingError> {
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
pub(super) fn lending_validate(s: &CbInstitutionalLendingState) -> Result<(), CbPricingError> {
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
pub(super) fn lending_spend(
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
pub(super) fn lending_due(lot: &CbBorrowLot) -> Date {
    lot.recall_deadline
        .map_or(lot.maturity_date, |d| d.min(lot.maturity_date))
}

pub(super) fn lending_resolved_cash(quantity: u64, amount: f64) -> Result<u128, CbPricingError> {
    // Contractual cash is rounded once per account, not once per bond. Quotes
    // and executable proceeds continue to use the strict downward cash helper.
    let value = inst_decimal(amount)?.times(&ExactRatio::integer(lending_cash(quantity, 100)?))?;
    let half = value.denominator / 2 + value.denominator % 2;
    inst_add(
        value.numerator / value.denominator,
        u128::from(value.numerator % value.denominator >= half),
    )
}

pub(super) fn lending_repayment(principal: Fen, fraction: f64) -> Result<Fen, CbPricingError> {
    inst_decimal(fraction)?.scaled_floor(principal)
}

fn lending_principal(contract: &ResolvedConvertibleBond) -> Result<Fen, CbPricingError> {
    let history = contract.principal_history();
    let basis = if history.is_empty() {
        contract.state.outstanding_principal
    } else {
        contract.spec.spec.face_per_unit
    };
    let mut principal = crate::state::cash_proceeds_fen(1, basis, 0.)
        .ok_or_else(|| invalid("CB principal overflow"))?;
    for (_, fraction) in history {
        principal = inst_sub(principal, lending_repayment(principal, fraction)?)?;
    }
    Ok(principal)
}

/// Scale a quote by the live principal before rounding once to fen.
pub(super) fn lending_bond_cash(
    units: u64,
    principal: Fen,
    quote: f64,
    basis: f64,
) -> Result<Fen, CbPricingError> {
    let price = inst_decimal(quote)?;
    let basis = inst_decimal(basis)?;
    crate::state::rational_product_floor(
        &[
            u128::from(units),
            principal,
            price.numerator,
            basis.denominator,
        ],
        &[price.denominator, basis.numerator],
    )
    .ok_or_else(|| invalid("bond cash overflow"))
}

fn lending_exercise_cash(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
    principal: Fen,
    units: u64,
) -> Result<Fen, CbPricingError> {
    use crate::resolve::ClauseOwner;
    let spec = &contract.spec.spec;
    let quote = match crate::resolve::clause_owner(contract, event)? {
        ClauseOwner::Call(i) => spec.issuer_calls.get(i).map(|call| call.price),
        ClauseOwner::Put(i) => spec.holder_puts.get(i).map(|put| put.price),
        ClauseOwner::Reset(_) => None,
    }
    .ok_or_else(|| invalid("no live exercise quote"))?;
    lending_bond_cash(units, principal, quote, spec.face_per_unit)
}

fn lending_coupon_cash(
    contract: &ResolvedConvertibleBond,
    state: &CbInstitutionalLendingState,
    date: Date,
) -> Result<(u128, u128), CbPricingError> {
    let (mut owned, mut outside) = (0, 0);
    for event in contract.events_on(date) {
        if matches!(event.kind, EventKind::Coupon) {
            owned = lending_add(
                owned,
                lending_resolved_cash(state.active_bonds, event.cash_amount)?,
            )?;
            outside = lending_add(
                outside,
                lending_resolved_cash(state.external_bonds, event.cash_amount)?,
            )?;
        }
    }
    Ok((owned, outside))
}

pub(super) fn lending_maturity(
    contract: &ResolvedConvertibleBond,
) -> Result<(Date, f64), CbPricingError> {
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

pub(super) fn lending_return(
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
pub(super) fn lending_recall_all(s: &mut CbInstitutionalLendingState, deadline: Date) {
    for l in &mut s.borrow_lots {
        let deadline = deadline.max(l.earliest_return_date);
        l.recall_deadline = Some(l.recall_deadline.map_or(deadline, |d| d.min(deadline)));
    }
}
pub(super) fn lending_issuer_debit(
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
pub(super) fn lending_issuer_pay(
    s: &mut CbInstitutionalLendingState,
    amount: u128,
) -> Result<(), CbPricingError> {
    lending_issuer_debit(s, amount)?;
    s.cash.free_cash_fen = lending_add(s.cash.free_cash_fen, amount)?;
    Ok(())
}

pub(super) fn lending_nominal_ratio(
    contract: &ResolvedConvertibleBond,
) -> Result<(), CbPricingError> {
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
/// Future principal repayments require the multi-block ownership and payment schedules.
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
            && (matches!(
                e.kind,
                EventKind::CorporateAction(_) | EventKind::MandatoryConversion
            ) || is_partial_redemption(contract, e))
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
    let principal = lending_principal(contract)?;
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
            let (owned_coupon, outside_coupon) = if spec.default_terms.accrued_coupon {
                lending_coupon_cash(contract, &state, date)?
            } else {
                (0, 0)
            };
            let claim = lending_add(
                principal_recovery,
                lending_add(owned_coupon, outside_coupon)?,
            )?;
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
        let (owned, outside) = lending_coupon_cash(contract, &state, date)?;
        lending_issuer_pay(&mut state, owned)?;
        lending_issuer_debit(&mut state, outside)?;
        paid = lending_add(paid, outside)?;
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
            .live_events_on(date)
            .iter()
            .find(|e| matches!(e.kind, EventKind::HolderPut { .. }))
            .ok_or_else(|| invalid("no live put clause"))?;
        if !node.put_eligible
            || action.holder_put_bonds > state.active_bonds
            || contract.exercise_settlement_date(put) != date
            || (state.call_notice_deadline.is_some()
                && !contract.event_book.conflict_policy.put_precedes_call())
        {
            return Err(invalid(
                "put unavailable; delayed cash puts require a separate pending cash claim",
            ));
        }
        let amount = lending_exercise_cash(contract, put, principal, action.holder_put_bonds)?;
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
                .live_events_on(date)
                .iter()
                .find(|e| matches!(e.kind, EventKind::IssuerCall { .. }))
                .ok_or_else(|| invalid("no live call clause"))?;
            if !node.call_eligible
                || state.call_notice_deadline.is_some()
                || deadline <= date
                || deadline > maturity_date
                || deadline < contract.exercise_settlement_date(call)
                || !contract.calendar.is_business_day(deadline)?
            {
                return Err(invalid("call needs a resolved future session deadline"));
            }
            state.call_notice_deadline = Some(deadline);
            state.call_cash_per_bond_fen = lending_exercise_cash(contract, call, principal, 1)?;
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
                lending_bond_cash(
                    quantity,
                    principal,
                    maturity_cash,
                    contract.state.outstanding_principal,
                )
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
    /// Index in the resolved coupon schedule, including historical payments.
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
    /// Optional entitlement times, at most one per coupon and no later than
    /// the payment open. The payment open is the default record time.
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
pub(super) fn is_infeasible_institutional(error: &CbPricingError) -> bool {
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
pub(super) fn inst_gcd(mut a: u128, mut b: u128) -> u128 {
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
    // Only the settled cash has to fit in Fen, even when the unreduced
    // product or the numerator of the exact rational exceeds that range.
    pub(super) fn scaled_floor(&self, amount: Fen) -> Result<Fen, CbPricingError> {
        crate::state::rational_product_floor(&[amount, self.numerator], &[self.denominator])
            .ok_or_else(|| invalid("invalid ratio or cash overflow"))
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
    // Combine reduced nonnegative magnitudes, returning the result's sign.
    // The common denominator and cross products can overflow even when
    // the reduced amount fits the public ledger.
    pub(super) fn net(&self, b: &Self, subtract: bool) -> Option<(bool, Self)> {
        use num_traits::{Signed, ToPrimitive};
        let g = inst_gcd(self.denominator, b.denominator);
        let x = self.numerator.checked_mul(b.denominator / g);
        let y = b.numerator.checked_mul(self.denominator / g);
        let d = self.denominator.checked_mul(b.denominator / g);
        if let (Some(x), Some(y), Some(d)) = (x, y, d)
            && let Some(n) = if subtract {
                Some(x.abs_diff(y))
            } else {
                x.checked_add(y)
            }
        {
            return Some((subtract && x < y, Self::new(n, d).ok()?));
        }
        let a = self.wide();
        let b = b.wide();
        let net = if subtract { a - b } else { a + b };
        Some((
            net.is_negative(),
            Self {
                numerator: net.numer().abs().to_u128()?,
                denominator: net.denom().to_u128()?,
            },
        ))
    }
    pub(crate) fn wide(&self) -> num_rational::BigRational {
        num_rational::BigRational::new(self.numerator.into(), self.denominator.into())
    }
    pub fn plus(&self, other: &Self) -> Result<Self, CbPricingError> {
        self.checked()?
            .net(&other.checked()?, false)
            .map(|(_, x)| x)
            .ok_or_else(|| invalid("lending money overflow"))
    }
    pub fn minus(&self, other: &Self) -> Result<Self, CbPricingError> {
        let (negative, value) = self
            .checked()?
            .net(&other.checked()?, true)
            .ok_or_else(|| invalid("lending money overflow"))?;
        if negative {
            return Err(inst_action("unfunded cash or inventory"));
        }
        Ok(value)
    }
    pub fn floor(&self) -> Result<u128, CbPricingError> {
        let r = self.checked()?;
        Ok(r.numerator / r.denominator)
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
pub(crate) fn inst_decimal(x: f64) -> Result<ExactRatio, CbPricingError> {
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
    pub(super) fn max(&self, b: &Self) -> Self {
        Self {
            lower_cny: self.lower_cny.max(b.lower_cny),
            upper_cny: self.upper_cny.max(b.upper_cny),
        }
    }
    pub(crate) fn midpoint(&self) -> f64 {
        self.lower_cny / 2.0 + self.upper_cny / 2.0
    }
    pub(super) fn nonnegative(&self) -> Self {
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
    pub(super) node: usize,
    pub(super) stage: usize,
    pub(super) actor: Option<InstitutionalActor>,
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
