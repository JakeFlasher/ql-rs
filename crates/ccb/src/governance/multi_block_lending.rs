use super::*;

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
    let error = || invalid("rational residual overflow");
    let (negative, delta) = a.checked()?.net(&b.checked()?, true).ok_or_else(error)?;
    let value = ExactValueV11::magnitude(negative, delta.numerator, delta.denominator)
        .map_err(|_| error())?;
    Ok(SignedExactRatio {
        numerator: value.numerator,
        denominator: value.denominator,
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
        || (s.issuer.principal_per_live_bond_fen == 0
            && (s.issuer.issued_bonds == 0 || s.issuer.retired_bonds != s.issuer.issued_bonds))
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
        if s.legal
            .processed_event_ids
            .contains(&format!("paid:{}", c.claim_id))
        {
            return Err(invalid("cash claim was already paid"));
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
fn cb10_bond_owners(s: &CbMultiBlockLendingState) -> Vec<(CbClaimOwnerV10, u64)> {
    s.holders
        .iter()
        .map(|h| (CbClaimOwnerV10::Holder(h.block_id.clone()), h.active_bonds))
        .chain(std::iter::once((
            CbClaimOwnerV10::PassiveOutside,
            s.issuer.external_bonds,
        )))
        .collect()
}

// The record fixes the entitlement for the entire register, even if a
// subsequent buyer has no coupon claim in their own name.
fn cb10_coupon_recorded(s: &CbMultiBlockLendingState, index: usize) -> bool {
    s.legal
        .processed_event_ids
        .contains(&format!("coupon-record:{index}"))
}

fn cb10_accrued(
    contract: &ResolvedConvertibleBond,
    s: &CbMultiBlockLendingState,
    units: u64,
    date: Date,
) -> Result<Fen, CbPricingError> {
    use num_traits::ToPrimitive;
    let mut amount = ExactRatio::integer(0).wide();
    let principal = ExactRatio::new(s.issuer.principal_per_live_bond_fen, 100)?;
    for (i, c) in contract.coupons.iter().enumerate() {
        if date <= c.accrual_start
            || date >= c.payment_date
            || c.ex_coupon_date.is_some_and(|d| date >= d)
            || cb10_coupon_recorded(s, i)
        {
            continue;
        }
        let elapsed = (date.min(c.accrual_end) - c.accrual_start) as u128;
        let total = (c.accrual_end - c.accrual_start) as u128;
        // A later repayment can even zero the coupon. Rebase the full-face
        // amount on the live ledger balance, retaining sub-fen fractions.
        let before_payment = (c.payment_date.add_days(-1) - contract.valuation_date) as f64 / 365.;
        let coupon = if let Some(rate) = c.rate
            && principal
                != inst_decimal(contract.outstanding_principal_after_events_at(before_payment))?
        {
            let face = contract.spec.spec.face_per_unit;
            let cash = crate::cashflows::coupon_cash(face, rate, c.accrual_fraction);
            let basis = inst_decimal(face)?;
            inst_decimal(cash)?.wide()
                * ExactRatio::new(basis.denominator, basis.numerator)?.wide()
                * principal.wide()
        } else {
            inst_decimal(c.amount.unwrap_or(0.))?.wide()
        };
        amount += coupon
            * ExactRatio::new(inst_mul(u128::from(units), inst_mul(100, elapsed)?)?, total)?.wide();
    }
    amount
        .to_u128()
        .ok_or_else(|| invalid("accrued interest overflow"))
}
fn cb10_cash_per_units(units: u64, cny: f64) -> Result<Fen, CbPricingError> {
    crate::state::cash_proceeds_fen(units, cny, 0.0).ok_or_else(|| invalid("invalid cash amount"))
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
                        fractional.push((b.owner.clone(), remainder.scaled_floor(price)?));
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
                    ratio.scaled_floor(u128::from(s.issuer.issued_conversion_shares))?,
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
                                fraction.scaled_floor(p)?,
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
                        c.election_strike_fen =
                            ExactRatio::new(ratio.denominator, ratio.numerator)?
                                .scaled_floor(c.election_strike_fen)?;
                        if c.shares_entitled.denominator != 1 {
                            let p = e.fractional_share_cash_price_fen.ok_or_else(|| {
                                invalid("pending fractional title requires explicit cash-in-lieu")
                            })?;
                            let q = c.shares_entitled.clone();
                            fraction_claims.push((
                                CbClaimOwnerV10::Holder(c.owner.clone()),
                                ExactRatio::new(q.numerator % q.denominator, q.denominator)?
                                    .scaled_floor(p)?,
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
                        .scaled_floor(p)?,
                        "outside".into(),
                    ));
                }
                s.issuer.external_registered_shares = u64::try_from(outside.floor()?)
                    .map_err(|_| invalid("outside split overflow"))?;
                let issued = ratio.scaled_floor(u128::from(s.issuer.issued_conversion_shares))?;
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
                let paid = lending_repayment(s.issuer.principal_per_live_bond_fen, fraction)?;
                s.issuer.principal_per_live_bond_fen =
                    inst_sub(s.issuer.principal_per_live_bond_fen, paid)?;
                for (owner, q) in cb10_bond_owners(s) {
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
                if s.issuer.principal_per_live_bond_fen == 0 {
                    for holder in &mut s.holders {
                        holder.active_bonds = 0;
                    }
                    s.issuer.external_bonds = 0;
                    s.issuer.retired_bonds = s.issuer.issued_bonds;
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
        let accrued = if c.pays_conversion_accrual(n.date) {
            cb10_accrued(c, s, convert, n.date)?
        } else {
            0
        };
        let start = s.cash_claims.len();
        cb10_claim(
            s,
            format!("{cohort}:remainder"),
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
            cash_claim_ids: s.cash_claims[start..]
                .iter()
                .map(|claim| claim.claim_id.clone())
                .collect(),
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
            || (s.legal.call_notice.is_some() && !c.event_book.conflict_policy.put_precedes_call())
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
            lending_bond_cash(
                put,
                s.issuer.principal_per_live_bond_fen,
                p.price,
                c.spec.spec.face_per_unit,
            )?,
            if p.clean_price {
                cb10_accrued(c, s, put, n.date)?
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
            {
                return Err(inst_action("unlawful call notice schedule"));
            }
            s.legal.call_notice = Some(dates.clone());
            s.legal.call_cash_per_bond_fen = Some(lending_bond_cash(
                1,
                s.issuer.principal_per_live_bond_fen,
                call.price,
                c.spec.spec.face_per_unit,
            )?);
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
    for (i, coupon) in contract.coupons.iter().enumerate() {
        if coupon.payment_date < contract.valuation_date {
            continue;
        }
        let payment = cb10_at(coupon.payment_date, 0);
        let record = config
            .coupon_records
            .iter()
            .find(|r| r.coupon_index == i)
            .map_or(&payment, |r| &r.record_at);
        if record > at || cb10_coupon_recorded(s, i) {
            continue;
        }
        for (owner, q) in cb10_bond_owners(s) {
            cb10_claim(
                s,
                format!("coupon:{i}:{owner:?}"),
                owner,
                CbCashClaimKindV10::Coupon { coupon_index: i },
                record,
                &payment,
                lending_resolved_cash(q, coupon.amount.unwrap_or(0.0))?,
            )?;
        }
        s.legal
            .processed_event_ids
            .push(format!("coupon-record:{i}"));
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
                crate::state::rational_product_floor(
                    &[
                        execution.stock_ask_fen,
                        u128::from(config.lending.forced_buyin_penalty_bps),
                    ],
                    &[10_000],
                )
                .ok_or_else(|| invalid("buy-in penalty overflow"))?,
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
            .scaled_floor(execution.stock_ask_fen)?;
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

fn cb10_default(
    s: &mut CbMultiBlockLendingState,
    contract: &ResolvedConvertibleBond,
    open: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let terms = &contract.spec.spec.default_terms;
    if terms.equity_loss != 1.0
        || !matches!(
            terms.policy,
            crate::DefaultResolutionPolicy::BondRecovery
                | crate::DefaultResolutionPolicy::CashSettlement
        )
    {
        return Err(CbPricingError::UnsupportedClause(
            "multi-block default requires resolved total-equity-loss cash recovery".into(),
        ));
    }
    let issuer_claim = |c: &CbDatedCashClaimV10| {
        matches!(
            c.payer,
            InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer)
        )
    };
    let recovery = inst_decimal(terms.recovery_rate)?;
    // Reprice previously earned claims before creating principal recoveries.
    // Caller-supplied claim IDs have no bearing on the recovery rule.
    for claim in &mut s.cash_claims {
        if claim.default_recovery_applies && issuer_claim(claim) {
            if claim.earned_at > *open {
                return Err(invalid("default claim has not been earned"));
            }
            if !(terms.accrued_coupon
                && claim.payment_at.date == open.date
                && matches!(claim.kind, CbCashClaimKindV10::Coupon { .. }))
            {
                claim.amount_fen = recovery.scaled_floor(claim.amount_fen)?;
            }
            claim.payment_at = open.clone();
        }
    }
    let coupons = contract
        .coupons
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            terms.accrued_coupon && c.payment_date == open.date && !cb10_coupon_recorded(s, *i)
        })
        .filter_map(|(_, c)| c.amount)
        .collect::<Vec<_>>();
    for (owner, q) in cb10_bond_owners(s) {
        let mut amount = crate::state::rational_product_floor(
            &[
                u128::from(q),
                s.issuer.principal_per_live_bond_fen,
                recovery.numerator,
            ],
            &[recovery.denominator],
        )
        .ok_or_else(|| invalid("default claim overflow"))?;
        for &coupon in &coupons {
            amount = inst_add(amount, lending_resolved_cash(q, coupon)?)?;
        }
        cb10_claim(
            s,
            format!("default:{owner:?}"),
            owner,
            CbCashClaimKindV10::Maturity,
            open,
            open,
            amount,
        )?;
    }

    // Claims can exceed the ledger's range while their cash-limited payments fit.
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    let mut due = s
        .cash_claims
        .iter_mut()
        .filter(|c| c.payment_at <= *open && issuer_claim(c) && c.amount_fen > 0)
        .collect::<Vec<_>>();
    let total: BigRational = due
        .iter()
        .map(|c| BigRational::from_integer(c.amount_fen.into()))
        .sum();
    let mut left = s.issuer.cash_fen;
    let available = BigRational::from_integer(left.into());
    if total > available {
        let fraction = available / total;
        for claim in &mut due {
            let allocation = &fraction * BigRational::from_integer(claim.amount_fen.into());
            claim.amount_fen = allocation
                .to_u128()
                .ok_or_else(|| invalid("default allocation overflow"))?;
            left -= claim.amount_fen;
        }
        // Every positive claim was rounded below its cap. Assign the remaining
        // fen in claim ID order, preserving the ledger's deterministic tie rule.
        due.sort_by(|a, b| a.claim_id.cmp(&b.claim_id));
        for claim in due {
            if left == 0 {
                break;
            }
            claim.amount_fen += 1;
            left -= 1;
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
        let unpaid_principal = matches!(event.kind, EventKind::Redemption)
            && event.date >= contract.valuation_date
            && input
                .last_processed
                .as_ref()
                .is_none_or(|last| last.date < event.date)
            && is_partial_redemption(contract, event);
        if (unpaid_principal
            || event.date >= date && matches!(event.kind, EventKind::CorporateAction(_)))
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
    // Imported claims can predate the event log. Persist their record even
    // after payment so later phases cannot recreate the same entitlement.
    let mut s = input.clone();
    for claim in &input.cash_claims {
        let CbCashClaimKindV10::Coupon { coupon_index } = claim.kind else {
            continue;
        };
        if !matches!(
            claim.payer,
            InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer)
        ) {
            continue;
        }
        let Some(coupon) = contract.coupons.get(coupon_index) else {
            return Err(invalid("unknown coupon claim index"));
        };
        if claim.earned_at > open
            || claim.earned_at.date < contract.spec.spec.issue_date
            || claim.payment_at.date != coupon.payment_date
            || config
                .coupon_records
                .iter()
                .any(|r| r.coupon_index == coupon_index && r.record_at != claim.earned_at)
        {
            return Err(invalid("misdated coupon claim"));
        }
        if !cb10_coupon_recorded(&s, coupon_index) {
            s.legal
                .processed_event_ids
                .push(format!("coupon-record:{coupon_index}"));
        }
    }
    let mut recorded = BTreeSet::new();
    for r in &config.coupon_records {
        let Some(coupon) = contract.coupons.get(r.coupon_index) else {
            return Err(invalid("unknown coupon record index"));
        };
        if !recorded.insert(r.coupon_index)
            || r.record_at.date < contract.spec.spec.issue_date
            || r.record_at > cb10_at(coupon.payment_date, 0)
        {
            return Err(invalid("duplicate or misdated coupon record"));
        }
        if !input.issuer.defaulted
            && r.record_at.date < date
            && coupon.payment_date >= date
            && !cb10_coupon_recorded(&s, r.coupon_index)
        {
            return Err(invalid("past coupon record requires seeded claim"));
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
    let grown = cash_growth.scaled_floor(s.issuer.cash_fen)?;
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
    s.issuer.assets_including_cash_fen = inst_add(grown, asset_growth.scaled_floor(noncash)?)?;
    for h in &mut s.holders {
        let grown = cash_growth.scaled_floor(h.cash.free_cash_fen)?;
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
            l.restricted_proceeds_fen = cash_growth.scaled_floor(l.restricted_proceeds_fen)?;
            l.margin_collateral_fen = cash_growth.scaled_floor(l.margin_collateral_fen)?;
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
                let mark = inst_decimal(previous.close)?;
                let borrow = crate::state::rational_product_floor(
                    &[
                        l.shares_due.numerator,
                        mark.numerator,
                        100,
                        u128::from(l.annual_fee_bps),
                        days,
                    ],
                    &[l.shares_due.denominator, mark.denominator, 3_650_000],
                )
                .ok_or_else(|| invalid("borrow fee overflow"))?;
                fee = inst_add(fee, borrow)?;
            }
            let credit_fee = crate::state::rational_product_floor(
                &[
                    h.cash.credit_facility_drawn_fen,
                    u128::from(config.lending.annual_credit_fee_bps),
                    days,
                ],
                &[3_650_000],
            )
            .ok_or_else(|| invalid("credit fee overflow"))?;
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
        cb10_default(&mut s, contract, &open)?;
    }
    cb10_phases(
        &mut s,
        config,
        contract,
        &open,
        &mut log,
        &mut expected_loans,
    )?;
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
                .scaled_floor(node.execution.dividend_fen_per_share)?;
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
        && s.issuer.principal_per_live_bond_fen > 0
        && (date == maturity
            || s.legal
                .call_notice
                .as_ref()
                .is_some_and(|x| x.redemption_date == date))
    {
        for (owner, q) in cb10_bond_owners(&s) {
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
                            cb10_accrued(contract, &s, q, date)?
                        } else {
                            0
                        },
                    )?,
                )
            } else {
                (CbCashClaimKindV10::Maturity, end.clone(), {
                    let basis = contract.outstanding_principal_after_events_at(
                        (date - contract.valuation_date) as f64 / 365.0,
                    );
                    if basis == 0. {
                        return Err(invalid("missing live maturity principal basis"));
                    }
                    lending_bond_cash(q, s.issuer.principal_per_live_bond_fen, redemption, basis)?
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
            let comparison = close.checked_cmp(&level)?;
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
    eligible[0] &= c
        .live_events_on(execution.date)
        .iter()
        .any(|e| matches!(e.kind, EventKind::IssuerCall { .. }));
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
