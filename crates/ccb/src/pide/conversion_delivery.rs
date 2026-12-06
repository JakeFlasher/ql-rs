use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingDividendEntitlement {
    NoneBeforeDelivery,
    FromElection,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PendingDefaultSettlement {
    Zero,
    DeliverPostDefaultShares,
    CashRecoveryFractionOfElectionValue(f64),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConversionDeliveryPolicy {
    pub dividend_entitlement: PendingDividendEntitlement,
    pub default_settlement: PendingDefaultSettlement,
    pub adjust_elected_shares_for_corporate_actions: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConversionDelivery {
    pub election_date: Date,
    pub settlement_date: Date,
    pub shares: f64,
    /// Residual principal/cash-in-lieu fixed at election, not a fractional share.
    pub fixed_cash: f64,
    pub election_value_for_recovery: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConversionDeliverySlices {
    pub election_dates: Vec<Date>,
    pub settlement_dates: Vec<Date>,
    /// Cash per contract unit, in the AFV physical spot-grid order.
    pub values: Vec<Vec<f64>>,
    pub cash_components: Vec<Vec<f64>>,
    /// Election, requested parameter, then spot-grid order.
    pub tangents: Vec<Vec<Vec<f64>>>,
}

pub(crate) fn pending_default_date(
    contract: &ResolvedConvertibleBond,
) -> Result<Option<Date>, CbPricingError> {
    if let Some(event) = contract
        .event_book
        .events
        .iter()
        .find(|e| matches!(e.kind, EventKind::Default))
    {
        return Ok(Some(event.date));
    }
    contract
        .spec
        .spec
        .default_terms
        .default_date
        .map(|date| {
            contract
                .calendar
                .adjust(date, ql_time::BusinessDayConvention::Following)
                .map_err(CbPricingError::from)
        })
        .transpose()
}

pub(crate) fn validate_delivery_policy(
    contract: &ResolvedConvertibleBond,
    policy: &ConversionDeliveryPolicy,
) -> Result<(), CbPricingError> {
    effective_conversion_lag(contract)?;
    if let PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) =
        policy.default_settlement
        && (!r.is_finite() || !(0.0..=1.0).contains(&r))
    {
        return Err(invalid("pending recovery must lie in [0,1]"));
    }
    if contract.spec.spec.default_terms.equity_loss != 1.0 {
        return Err(CbPricingError::UnsupportedClause(
            "pending delivery currently requires total-loss equity default".into(),
        ));
    }
    Ok(())
}

/// Elect on the post-action side. Fractional shares settle as residual
/// principal cash at the election strike; position rounding is done only here.
pub fn resolve_conversion_delivery(
    contract: &ResolvedConvertibleBond,
    election_date: Date,
    units: f64,
    election_spot: f64,
    policy: &ConversionDeliveryPolicy,
) -> Result<ResolvedConversionDelivery, CbPricingError> {
    resolve_delivery_election(
        contract,
        election_date,
        units,
        election_spot,
        policy,
        false,
        None,
    )
}

pub(crate) fn resolve_delivery_election(
    contract: &ResolvedConvertibleBond,
    election_date: Date,
    units: f64,
    election_spot: f64,
    policy: &ConversionDeliveryPolicy,
    authorized_forced: bool,
    terms: Option<(f64, f64)>,
) -> Result<ResolvedConversionDelivery, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    let spec = &contract.spec.spec;
    if !units.is_finite()
        || units
            < spec
                .conversion
                .minimum_units
                .max(spec.conversion_settlement.minimum_units)
        || !nonnegative(election_spot)
        || (!authorized_forced && !contract.conversion_is_available(election_date))
    {
        return Err(invalid("invalid conversion election date, units or spot"));
    }
    if pending_default_date(contract)?.is_some_and(|d| d <= election_date) {
        return Err(invalid(
            "conversion cannot be elected after contractual default",
        ));
    }
    let lag = effective_conversion_lag(contract)?;
    let settlement_date = if lag == 0 {
        election_date
    } else {
        let adjusted = contract
            .calendar
            .adjust(election_date, ql_time::BusinessDayConvention::Following)?;
        contract.calendar.advance_business_days(adjusted, lag)?
    };
    let (strike, _) =
        terms.unwrap_or_else(|| conversion_terms_at(contract, Some(election_date), true));
    let (shares, residual) =
        crate::resolve::conversion_entitlement(contract, election_date, units, strike)?;
    if residual > 0.0
        && !(spec.conversion.fractional_cash_in_lieu
            && spec.conversion_settlement.fractional_cash_in_lieu)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fractional conversion requires explicit cash-in-lieu terms".into(),
        ));
    }
    let accrued = if spec.conversion.accrued_interest
        || spec.conversion_settlement.accrued_interest_on_conversion
    {
        if election_date != contract.valuation_date {
            return Err(CbPricingError::UnsupportedClause(
                "future accrued conversion cash requires a resolved election-date state".into(),
            ));
        }
        crate::analytics::accrued_interest_per_100(contract) * spec.face_per_unit / 100.0 * units
    } else {
        0.0
    };
    let fixed_cash = residual + accrued;
    let election_value_for_recovery = shares * election_spot + fixed_cash;
    if !fixed_cash.is_finite() || !election_value_for_recovery.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(ResolvedConversionDelivery {
        election_date,
        settlement_date,
        shares,
        fixed_cash,
        election_value_for_recovery,
    })
}

pub(super) fn delivery_spots(
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
) -> Result<Vec<f64>, CbPricingError> {
    if config.afv.spot_nodes < 3
        || config.afv.time_steps == 0
        || !config.afv.smoothing_width.is_finite()
        || config.afv.smoothing_width < 0.0
    {
        return Err(invalid("invalid delivery grid or smoothing parameters"));
    }
    let n = config.afv.spot_nodes.max(15) | 1;
    if n > config.afv.max_working_cells
        || !positive(config.afv.log_half_width)
        || !positive(market.spot)
    {
        return Err(limit("invalid or oversized delivery spot grid"));
    }
    let spots: Vec<_> = (0..n)
        .map(|i| {
            market.spot
                * (-config.afv.log_half_width
                    + 2.0 * config.afv.log_half_width * i as f64 / (n - 1) as f64)
                    .exp()
        })
        .collect();
    if spots.iter().any(|s| !positive(*s)) {
        return Err(invalid("delivery spot grid overflows its finite domain"));
    }
    Ok(spots)
}

#[derive(Clone)]
pub(super) struct DeliveryBasis {
    pub(super) share: Vec<JumpJet>,
    pub(super) share_cash: Vec<JumpJet>,
    pub(super) cash: Vec<JumpJet>,
    pub(super) recovery: Vec<JumpJet>,
}

pub(crate) fn pending_action_factor(
    action: &CorporateAction,
    policy: &ConversionDeliveryPolicy,
) -> Result<f64, CbPricingError> {
    if !policy.adjust_elected_shares_for_corporate_actions {
        return Ok(1.0);
    }
    match action {
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. } => Ok(*factor),
        CorporateAction::DownwardReset { .. }
        | CorporateAction::Dividend { .. }
        | CorporateAction::PartialRedemption { .. } => Ok(1.0),
        CorporateAction::EquityDistribution {
            bonus_share_rate,
            new_share_rate,
            ..
        } if *new_share_rate == 0.0 => Ok(1.0 + bonus_share_rate),
        _ => Err(CbPricingError::UnsupportedClause(
            "pending rights/additional issues require explicit subscription entitlements".into(),
        )),
    }
}

/// One streamed basis rollback per settlement cohort; cash and recovery are
/// distinct bases because election-value recovery freezes a third amount.
#[allow(clippy::too_many_arguments)]
pub(super) fn delivery_basis_cohort(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
    law: &JumpLaw,
    policy: &ConversionDeliveryPolicy,
    spots: &[f64],
    settlement: Date,
    elections: &[Date],
) -> Result<std::collections::BTreeMap<Date, DeliveryBasis>, CbPricingError> {
    let start = *elections
        .iter()
        .min()
        .ok_or_else(|| invalid("empty delivery cohort"))?;
    let horizon = (settlement - market.valuation_date) as f64 / 365.0;
    let start_time = (start - market.valuation_date) as f64 / 365.0;
    if start_time < 0.0 || horizon < start_time {
        return Err(invalid("delivery basis dates precede valuation"));
    }
    let n = spots.len();
    let mut basis = DeliveryBasis {
        share: spots.iter().map(|s| jc(*s)).collect(),
        share_cash: vec![jc(0.0); n],
        cash: vec![jc(1.0); n],
        recovery: vec![jc(0.0); n],
    };
    let mut times = vec![start_time, horizon];
    let count = ((horizon - start_time) * config.afv.time_steps.max(8) as f64)
        .ceil()
        .max(1.0);
    if count > config.afv.max_working_cells as f64 {
        return Err(limit("delivery time grid exceeds resource bound"));
    }
    for i in 1..count as usize {
        times.push(start_time + (horizon - start_time) * i as f64 / count);
    }
    times.extend(
        elections
            .iter()
            .map(|d| (*d - market.valuation_date) as f64 / 365.0),
    );
    times.extend(
        market
            .curve_knot_times(horizon)
            .into_iter()
            .filter(|t| *t > start_time),
    );
    let actions = delivery_passive_maps(contract, market, start, settlement)?;
    times.extend(
        actions
            .keys()
            .map(|date| (*date - market.valuation_date) as f64 / 365.0),
    );
    if let Some(date) = pending_default_date(contract)?.filter(|d| *d > start && *d <= settlement) {
        times.push((date - market.valuation_date) as f64 / 365.0);
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let times = law.refine_times(&times, n * 33 * 4, config.afv.max_working_cells)?;
    law.check_work(n * 3, times.len())?;
    let pending_recovery = match policy.default_settlement {
        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => {
            if let Some(lane) = law.pending_recovery_lane {
                let mut value = jc(r);
                value.d[lane] = 1.0;
                value
            } else if law.separate_pending_recovery {
                jc(r)
            } else {
                law.seed(r, JumpRiskParameter::Recovery)
            }
        }
        _ => jc(0.0),
    };
    let default_date = pending_default_date(contract)?;
    let mut output = std::collections::BTreeMap::new();
    for index in (0..times.len()).rev() {
        let t = times[index];
        let date = market.valuation_date.add_days((t * 365.0).round() as i32);
        let exact = (date - market.valuation_date) as f64 / 365.0 == t;
        // Elections are post-action; capture before pulling this event back.
        if exact && elections.contains(&date) {
            output.insert(date, basis.clone());
        }
        if exact && date > start {
            if default_date == Some(date) {
                basis.share.fill(jc(0.0));
                basis.share_cash.fill(jc(0.0));
                basis.cash.fill(jc(0.0));
                basis.recovery.fill(pending_recovery);
            } else {
                for action in actions.get(&date).into_iter().flatten().rev() {
                    let factor = pending_action_factor(action, policy)?;
                    let entitled = if policy.dividend_entitlement
                        == PendingDividendEntitlement::FromElection
                    {
                        match action {
                            CorporateAction::Dividend {
                                amount_per_share, ..
                            } => *amount_per_share,
                            CorporateAction::EquityDistribution {
                                cash_dividend_per_share,
                                ..
                            } => *cash_dividend_per_share,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let old = basis.clone();
                    for (i, &spot) in spots.iter().enumerate() {
                        let target = jc(corporate_action_spot(spot, action));
                        basis.share[i] = jet_linear(spots, &old.share, old.share_cash[0], target)
                            * factor
                            + entitled;
                        basis.share_cash[i] =
                            jet_linear(spots, &old.share_cash, old.share_cash[0], target) * factor
                                + entitled;
                    }
                }
            }
        }
        if index == 0 {
            break;
        }
        let left = times[index - 1];
        let dt = t - left;
        let seeds = law.event_seeds(market, left, t);
        let jet = |val, row: usize| JumpJet { val, d: seeds[row] };
        let r = jet(market.instantaneous_rate(left, t), 2);
        let h = jet(market.average_hazard_rate(left, t), 3);
        let q = jet(market.average_borrow_rate(left, t), 5) + law.pending_borrow;
        let sigma = jet(
            market
                .equity_surface
                .ok_or_else(|| invalid("delivery volatility missing"))?
                .flat_volatility,
            1,
        );
        let share_oas = if law.include_pending_share_oas {
            law.liquidity_oas
        } else {
            jc(0.0)
        };
        let stock: Vec<_> = basis
            .share
            .iter()
            .zip(&basis.share_cash)
            .map(|(v, b)| *v - *b)
            .collect();
        let zero = vec![jc(0.0); n];
        let (stock, _) = law.transport_jets_discount(
            spots,
            &stock,
            &zero,
            dt,
            r,
            q,
            h,
            sigma,
            jc(0.0),
            share_oas,
        )?;
        let (_, share_cash) = law.transport_jets_discount(
            spots,
            &basis.share_cash,
            &basis.share_cash,
            dt,
            r,
            q,
            h,
            sigma,
            jc(0.0),
            law.liquidity_oas,
        )?;
        basis.share = stock
            .iter()
            .zip(&share_cash)
            .map(|(s, b)| *s + *b)
            .collect();
        basis.share_cash = share_cash;
        let discount = (-(r + h + law.liquidity_oas) * dt).exp();
        let source = h * pending_recovery * jet_annuity(r + h + law.liquidity_oas, dt);
        for i in 0..n {
            basis.cash[i] *= discount;
            basis.recovery[i] = discount * basis.recovery[i] + source;
        }
    }
    Ok(output)
}

pub(crate) fn validate_delivery_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<(), CbPricingError> {
    market.validate()?;
    if market.currency != contract.spec.spec.currency || market.venue != contract.spec.spec.venue {
        return Err(invalid("delivery market currency/venue mismatch"));
    }
    Ok(())
}

pub fn price_conversion_delivery_slices(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    election_dates: &[Date],
    risk_parameters: &[JumpRiskParameter],
) -> Result<ConversionDeliverySlices, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    validate_delivery_market(contract, market)?;
    if market.valuation_date != contract.valuation_date {
        return Err(invalid(
            "delivery slices require the live contract valuation anchor",
        ));
    }

    if market.cross_currency.is_some()
        || config.afv.jdcev.is_some()
        || config.afv.use_volatility_smile
    {
        return Err(CbPricingError::UnsupportedClause(
            "delivery bases require flat single-currency total-loss dynamics".into(),
        ));
    }
    let spots = delivery_spots(market, config)?;
    if election_dates
        .len()
        .checked_mul(spots.len())
        .and_then(|n| n.checked_mul(4 * 33 + risk_parameters.len() + 2))
        .is_none_or(|n| n > config.afv.max_working_cells)
    {
        return Err(limit("delivery slice tensor exceeds max_working_cells"));
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(model, config)?;
    law.prepare_tangents(model, config, market, risk_parameters)?;
    let mut cohorts: std::collections::BTreeMap<Date, Vec<Date>> =
        std::collections::BTreeMap::new();
    let mut resolved = Vec::new();
    for &date in election_dates {
        let delivery = resolve_conversion_delivery(contract, date, 1.0, market.spot, policy)?;
        // Whole-share rounding is position dependent: unit slices are not a
        // license to multiply arbitrary fractional positions.
        if conversion_terms_at(contract, Some(date), true).1.fract() != 0.0 {
            return Err(CbPricingError::UnsupportedClause(
                "nonlinear fractional election requires an explicit ResolvedConversionDelivery"
                    .into(),
            ));
        }
        cohorts
            .entry(delivery.settlement_date)
            .or_default()
            .push(date);
        resolved.push(delivery);
    }
    let mut bases = std::collections::BTreeMap::new();
    for (settlement, dates) in cohorts {
        for (date, basis) in delivery_basis_cohort(
            contract, market, config, &law, policy, &spots, settlement, &dates,
        )? {
            bases.insert((date, settlement), basis);
        }
    }
    let mut report = ConversionDeliverySlices {
        election_dates: election_dates.to_vec(),
        settlement_dates: Vec::new(),
        values: Vec::new(),
        cash_components: Vec::new(),
        tangents: Vec::new(),
    };
    for delivery in resolved {
        let basis = &bases[&(delivery.election_date, delivery.settlement_date)];
        let values: Vec<_> = spots
            .iter()
            .enumerate()
            .map(|(i, &spot)| {
                basis.share[i] * delivery.shares
                    + basis.cash[i] * delivery.fixed_cash
                    + basis.recovery[i] * (delivery.shares * spot + delivery.fixed_cash)
            })
            .collect();
        report.settlement_dates.push(delivery.settlement_date);
        report.values.push(values.iter().map(|v| v.val).collect());
        report.cash_components.push(
            spots
                .iter()
                .enumerate()
                .map(|(i, &spot)| {
                    (basis.share_cash[i] * delivery.shares
                        + basis.cash[i] * delivery.fixed_cash
                        + basis.recovery[i] * (delivery.shares * spot + delivery.fixed_cash))
                        .val
                })
                .collect(),
        );
        report.tangents.push(
            (0..risk_parameters.len())
                .map(|lane| values.iter().map(|v| v.d[lane]).collect())
                .collect(),
        );
    }
    Ok(report)
}

/// Price an already elected position, including dates beyond bond maturity.
/// Settled deliveries/default payments have zero remaining ex-claim value.
pub fn price_resolved_conversion_delivery(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    delivery: &ResolvedConversionDelivery,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    risk_parameters: &[JumpRiskParameter],
) -> Result<(f64, Vec<f64>), CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    validate_delivery_market(contract, market)?;
    if market.cross_currency.is_some()
        || config.afv.jdcev.is_some()
        || config.afv.use_volatility_smile
    {
        return Err(CbPricingError::UnsupportedClause(
            "pending delivery requires flat single-currency dynamics".into(),
        ));
    }

    if market.valuation_date < delivery.election_date
        || delivery.settlement_date < delivery.election_date
        || ![
            delivery.shares,
            delivery.fixed_cash,
            delivery.election_value_for_recovery,
        ]
        .iter()
        .all(|x| nonnegative(*x))
    {
        return Err(invalid("invalid frozen delivery state"));
    }
    if market.valuation_date >= delivery.settlement_date
        || pending_default_date(contract)?.is_some_and(|d| d <= market.valuation_date)
    {
        return Ok((0.0, vec![0.0; risk_parameters.len()]));
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(model, config)?;
    law.prepare_tangents(model, config, market, risk_parameters)?;
    let spots = delivery_spots(market, config)?;
    let mut shares = delivery.shares;
    for action in &contract.spec.spec.corporate_actions {
        let date = contract
            .calendar
            .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
        if date > delivery.election_date && date <= market.valuation_date {
            shares *= pending_action_factor(action, policy)?;
        }
    }
    let bases = delivery_basis_cohort(
        contract,
        market,
        config,
        &law,
        policy,
        &spots,
        delivery.settlement_date,
        &[market.valuation_date],
    )?;
    let basis = &bases[&market.valuation_date];
    let i = spots.len() / 2;
    let value = basis.share[i] * shares
        + basis.cash[i] * delivery.fixed_cash
        + basis.recovery[i] * delivery.election_value_for_recovery;
    Ok((value.val, value.d[..risk_parameters.len()].to_vec()))
}

/// Explicit-policy entry point. Legacy routes continue to reject unspecified
/// delivery economics. Elections are on exchange-session post-action nodes.
pub fn price_cb_with_conversion_delivery_policy(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
) -> Result<ConvertibleBondReport, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(
            contract,
            config.risk.theta_days as i32,
            &DeliveryClauseConfig::default(),
        )?;
    }
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, d| {
        delivery_cb_core(c, m, jumps, config, policy, d)
    })
}

/// A live-bond roll cannot manufacture the frozen state of a pending election.
pub(crate) fn guard_pending_delivery_theta(
    c: &ResolvedConvertibleBond,
    days: i32,
    clauses: &DeliveryClauseConfig,
) -> Result<(), CbPricingError> {
    let lag = effective_conversion_lag(c)?;
    if lag == 0 || days <= 0 {
        return Ok(());
    }
    let rolled = c.valuation_date.add_days(days);
    let mut elections = Vec::new();
    let last = days.min((c.spec.spec.conversion.window_end - c.valuation_date).max(0));
    for day in 1..=last {
        let date = c.valuation_date.add_days(day);
        if c.conversion_is_available(date) && c.calendar.is_business_day(date)? {
            elections.push(date);
        }
    }
    for e in &c.event_book.events {
        match e.kind {
            EventKind::MandatoryConversion => elections.push(e.date),
            EventKind::IssuerCall { notice_days, .. }
                if clauses.conversion_at_call_deadline && e.date <= rolled =>
            {
                elections.push(notice_deadline(c, e, notice_days, clauses)?);
            }
            _ => {}
        }
    }
    let default = pending_default_date(c)?;
    for election in elections {
        if election > c.valuation_date && election <= rolled && default.is_none_or(|d| d > election)
        {
            let settlement = c.calendar.advance_business_days(
                c.calendar
                    .adjust(election, ql_time::BusinessDayConvention::Following)?,
                lag,
            )?;
            if settlement > rolled {
                return Err(CbPricingError::UnsupportedClause(
                    "theta crossing conversion election requires the explicit frozen pending-delivery state".into()));
            }
        }
    }
    Ok(())
}

fn delivery_cb_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    diagnostics: &DiagnosticsRequest,
) -> Result<PriceComponents, CbPricingError> {
    let result = delivery_engine(
        contract,
        market,
        jumps,
        config,
        policy,
        &DeliveryClauseConfig::default(),
        &[],
    )?;
    Ok(delivery_components(contract, diagnostics, &result))
}

/// Immutable numerical geometry for one admitted calibration box. Translated
/// diffusion support avoids the adaptive centred/fallback switch entirely.
#[derive(Clone)]
pub(crate) struct PreparedJumpGeometry {
    pub(super) merton_edges: Option<Vec<f64>>,
    pub(super) kou_ends: [f64; 2],
    pub(super) sigma_max: f64,
    pub(super) lambda_max: f64,
    pub(crate) drift_bound: f64,
}
impl PreparedJumpGeometry {
    pub(crate) fn include(&mut self, other: Self) -> Result<(), CbPricingError> {
        match (&mut self.merton_edges, other.merton_edges) {
            (Some(edges), Some(more)) => {
                edges.extend(more);
                edges.sort_by(f64::total_cmp);
                edges.dedup();
            }
            (None, None) => {
                for i in 0..2 {
                    self.kou_ends[i] = self.kou_ends[i].max(other.kou_ends[i]);
                }
            }
            _ => return Err(invalid("reference and trial require one jump family")),
        }
        self.sigma_max = self.sigma_max.max(other.sigma_max);
        self.lambda_max = self.lambda_max.max(other.lambda_max);
        self.drift_bound = self.drift_bound.max(other.drift_bound);
        Ok(())
    }
    pub(crate) fn new(
        low: CcbJumpModel,
        high: CcbJumpModel,
        sigma_max: f64,
        config: &JumpAfvPideConfig,
    ) -> Result<Self, CbPricingError> {
        JumpLaw::new(low, config)?;
        JumpLaw::new(high, config)?;
        if !nonnegative(sigma_max) {
            return Err(invalid("invalid prepared volatility bound"));
        }
        let mut g = Self {
            merton_edges: None,
            kou_ends: [0.0; 2],
            sigma_max,
            lambda_max: 0.0,
            drift_bound: 0.0,
        };
        match (low, high) {
            (
                CcbJumpModel::Merton { mu_j: lo, .. },
                CcbJumpModel::Merton {
                    lambda,
                    mu_j: hi,
                    sigma_j,
                },
            ) => {
                g.lambda_max = lambda;
                g.drift_bound = lambda * (2.0 + (hi + 0.5 * sigma_j * sigma_j).exp());
                let w = ql_math::inv_norm_cdf(1.0 - config.jump_tail_tolerance * 0.5).max(4.0)
                    * sigma_j;
                let n = config.jump_nodes;
                let mut edges = vec![f64::NEG_INFINITY];
                for i in 0..n - 1 {
                    edges.push(lo - w + (hi - lo + 2.0 * w).max(1e-8) * i as f64 / (n - 2) as f64);
                }
                edges.push(f64::INFINITY);
                g.merton_edges = Some(edges);
            }
            (
                CcbJumpModel::Kou {
                    eta_up, eta_down, ..
                },
                CcbJumpModel::Kou { lambda, .. },
            ) => {
                g.lambda_max = lambda;
                g.drift_bound = lambda * (2.0 + eta_up / (eta_up - 1.0));
                g.kou_ends = [
                    -config.jump_tail_tolerance.ln() / (eta_up - 1.0),
                    -config.jump_tail_tolerance.ln() / eta_down,
                ];
            }
            _ => return Err(invalid("calibration must use one jump family")),
        }
        Ok(g)
    }
}
impl JumpLaw {
    pub(super) fn diffusion_row<T: Real>(
        &self,
        forward: T,
        sigma: T,
        dt: f64,
        dx: f64,
    ) -> Result<Vec<(T, T)>, CbPricingError> {
        validate_diffusion_inputs(forward, sigma, dt, dx)?;
        if let Some(g) = &self.geometry {
            if sigma.val() > g.sigma_max + 1e-12 || sigma.val() < 0.0 {
                return Err(invalid("trial leaves prepared diffusion domain"));
            }
            let variance = g.sigma_max.powi(2) * dt;
            let width = ((2.02 * (0.5 * variance.exp_m1().sqrt()).asinh())
                .max((3.0 * variance).sqrt())
                / dx)
                .ceil()
                .max(1.0)
                * dx;
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let second = (sigma * sigma * dt).exp() - T::one();
            let pu = second / (up * (up - down));
            let pd = second / (down * (down - up));
            if ![pu.val(), pd.val(), forward.val()]
                .iter()
                .all(|v| v.is_finite())
                || pu.val() < 0.0
                || pd.val() < 0.0
                || pu.val() + pd.val() > 1.0
                || forward.val() <= 0.0
            {
                return Err(invalid("trial leaves positive prepared transition domain"));
            }
            return Ok(vec![
                (forward * (1.0 + down), pd),
                (forward, T::one() - pu - pd),
                (forward * (1.0 + up), pu),
            ]);
        }
        let raw = (sigma.val() * (3.0 * dt).sqrt()).max(forward.val().ln().abs() * 1.1) / dx;
        if sigma.val() == 0.0
            || (raw - raw.round()).abs() <= 32.0 * f64::EPSILON.sqrt() * raw.abs().max(1.0)
        {
            self.topology_kink.set(true);
        }
        if sigma.val() > 0.0 {
            let width = raw.ceil().max(1.0) * dx;
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let mean = forward.val() - 1.0;
            let second =
                forward.val().powi(2) * (sigma.val().powi(2) * dt).exp() - 1.0 - 2.0 * mean;
            let pu = (second - mean * down) / (up * (up - down));
            let pd = (second - mean * up) / (down * (down - up));
            if [pu, pd, 1.0 - pu - pd]
                .iter()
                .any(|p| p.abs() < 32.0 * f64::EPSILON.sqrt())
            {
                self.topology_kink.set(true);
            }
        }
        let row = jump_diffusion_row(forward, sigma, dt, dx)?;
        if row
            .iter()
            .any(|(_, p)| p.val().abs() < 1e-12 || (p.val() - 1.0).abs() < 1e-12)
        {
            self.topology_kink.set(true);
        }
        Ok(row)
    }
}

#[derive(Clone)]
pub(crate) struct PreparedJumpResult {
    pub price: f64,
    pub cash: f64,
    pub jacobian: Vec<f64>,
    pub cash_jacobian: Vec<f64>,
    pub kink: bool,
    pub solves: usize,
}
pub(crate) fn price_prepared_jump_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: CcbJumpModel,
    config: &JumpAfvPideConfig,
    parameters: &[JumpRiskParameter],
    geometry: &PreparedJumpGeometry,
) -> Result<PreparedJumpResult, CbPricingError> {
    validate_jump_contract(contract, market, config)?;
    let anchored = root_reset_anchor(contract);
    let mut law = JumpLaw::new(model, config)?;
    law.geometry = Some(geometry.clone());
    law.grid_intensity = geometry.lambda_max;
    if law.lambda > geometry.lambda_max + 1e-12 {
        return Err(invalid("trial leaves prepared intensity domain"));
    }
    law.prepare_tangents(model, config, market, parameters)?;
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..config.diagnostics
    };
    let price = price_afv_with_jumps(&anchored, market, &config.afv, &diagnostics, &law)?;
    let grid = law.tangent_output.borrow();
    let grid = grid
        .as_ref()
        .ok_or_else(|| invalid("missing prepared tangent grid"))?;
    let mid = grid.spots.len() / 2;
    Ok(PreparedJumpResult {
        price: price.total_price,
        cash: price.bond_floor,
        jacobian: grid.derivatives[mid][..parameters.len()].to_vec(),
        cash_jacobian: grid.cash_derivatives[mid][..parameters.len()].to_vec(),
        kink: grid.kink,
        solves: law.rollbacks.get(),
    })
}

/// One canonical forward sequence, including actions beyond bond maturity.
/// Backward callers reverse this sequence as a whole, never by action class.
pub(crate) fn delivery_passive_maps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    start: Date,
    end: Date,
) -> Result<std::collections::BTreeMap<Date, Vec<CorporateAction>>, CbPricingError> {
    let mut maps: std::collections::BTreeMap<Date, Vec<CorporateAction>> =
        std::collections::BTreeMap::new();
    for action in &contract.spec.spec.corporate_actions {
        action.validate()?;
        let date = contract
            .calendar
            .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
        if date > start
            && date <= end
            && !matches!(
                action,
                CorporateAction::DownwardReset { .. } | CorporateAction::PartialRedemption { .. }
            )
        {
            maps.entry(date).or_default().push(action.clone());
        }
    }
    for event in &contract.event_book.events {
        if event.date <= start || event.date > end {
            continue;
        }
        let actions = maps.entry(event.date).or_default();
        if matches!(
            event.kind,
            EventKind::Dividend | EventKind::CorporateAction(_)
        ) {
            actions.retain(|a| a.source_id() != event.source_id);
        }
        match &event.kind {
            EventKind::Dividend => actions.push(CorporateAction::Dividend {
                source_id: event.source_id.clone(),
                ex_date: event.date,
                amount_per_share: event.cash_amount,
            }),
            EventKind::CorporateAction(action)
                if !matches!(
                    action,
                    CorporateAction::DownwardReset { .. }
                        | CorporateAction::PartialRedemption { .. }
                ) =>
            {
                actions.push(action.clone())
            }
            _ => {}
        }
    }
    for dividend in &market.dividends {
        if dividend.date > start && dividend.date <= end {
            maps.entry(dividend.date).or_default();
        }
    }
    for (&date, actions) in &mut maps {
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
            if total < embedded {
                return Err(invalid(
                    "market dividend conflicts with embedded distribution cash",
                ));
            }
            actions.retain(|a| !matches!(a, CorporateAction::Dividend { .. }));
            if total > embedded {
                actions.push(CorporateAction::Dividend {
                    source_id: "market-dividend".into(),
                    ex_date: date,
                    amount_per_share: total - embedded,
                });
            }
        }
        actions.sort_by(|a, b| {
            (
                crate::resolve::passive_event_key(contract, date, a),
                a.source_id(),
            )
                .cmp(&(
                    crate::resolve::passive_event_key(contract, date, b),
                    b.source_id(),
                ))
        });
    }
    Ok(maps)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoticeClock {
    ExchangeSessions,
    CalendarDays {
        adjustment: ql_time::BusinessDayConvention,
    },
    ResolvedSchedules,
}
#[derive(Clone, Debug)]
pub struct DeliveryClauseConfig {
    pub notice_clock: NoticeClock,
    /// Optional source-ID-specific deadlines, superseding the selected clock.
    pub resolved_deadlines: Vec<(String, Date)>,
    pub conversion_during_notice: bool,
    pub puts_during_notice: bool,
    pub resets_during_notice: bool,
    pub conversion_at_call_deadline: bool,
    pub allow_post_maturity_deadlines: bool,
}
impl Default for DeliveryClauseConfig {
    fn default() -> Self {
        Self {
            notice_clock: NoticeClock::ResolvedSchedules,
            resolved_deadlines: vec![],
            conversion_during_notice: true,
            puts_during_notice: true,
            resets_during_notice: true,
            conversion_at_call_deadline: true,
            allow_post_maturity_deadlines: false,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryRiskParameter {
    Market(JumpRiskParameter),
    PendingRecovery,
}
impl From<DeliveryRiskParameter> for DeliveryDirection {
    fn from(p: DeliveryRiskParameter) -> Self {
        match p {
            DeliveryRiskParameter::Market(p) => Self::Market(p),
            DeliveryRiskParameter::PendingRecovery => Self::PendingRecovery,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeliveryDirection {
    Market(JumpRiskParameter),
    PendingRecovery,
    LiquidityOas,
    PendingBorrowShift,
}
pub struct DeliveryTangentRequest<'a> {
    pub parameters: &'a [DeliveryRiskParameter],
    pub include_spatial_greeks: bool,
}
pub struct ConversionDeliveryTangentReport {
    pub valuation: ConvertibleBondReport,
    pub price_tangents: Vec<f64>,
    pub cash_component_tangents: Vec<f64>,
    pub spatial_delta: f64,
    pub spatial_gamma: f64,
    pub spatial_vanna: Option<f64>,
    pub active_set_kink: bool,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub legal_states: usize,
}

pub fn price_cb_with_conversion_delivery_policy_and_clauses(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
) -> Result<ConvertibleBondReport, CbPricingError> {
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(contract, config.risk.theta_days as i32, clauses)?;
    }
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, d| {
        let r = delivery_engine(c, m, jumps, config, delivery, clauses, &[])?;
        Ok(delivery_components(c, d, &r))
    })
}

pub fn price_cb_with_conversion_delivery_policy_and_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &DeliveryTangentRequest<'_>,
) -> Result<ConversionDeliveryTangentReport, CbPricingError> {
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(contract, config.risk.theta_days as i32, clauses)?;
    }
    let requested: Vec<DeliveryDirection> =
        risk.parameters.iter().copied().map(Into::into).collect();
    let mut parameters = requested.clone();
    if !parameters.is_empty() {
        for p in [
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::ParallelRate,
            JumpRiskParameter::ParallelHazard,
        ] {
            let p = DeliveryDirection::Market(p);
            if !parameters.contains(&p) {
                parameters.push(p);
            }
        }
    }
    let output = std::cell::RefCell::new(None);
    let request = CbPricingRequest {
        risk: RiskRequest {
            include_greeks: false,
            ..config.risk
        },
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    let mut valuation = price_with_callback(contract, market, &request, &|c, m, d| {
        let r = delivery_engine(c, m, jumps, config, delivery, clauses, &parameters)?;
        let result = delivery_components(c, d, &r);
        *output.borrow_mut() = Some(r);
        Ok(result)
    })?;
    let mut r = output
        .into_inner()
        .ok_or_else(|| invalid("missing delivery tangent result"))?;
    let mid = r.spots.len() / 2;
    let (delta, gamma) = if risk.include_spatial_greeks {
        stock_reconstruction(
            &r.spots,
            &r.value.iter().map(|v| v.val).collect::<Vec<_>>(),
            mid,
        )
    } else {
        (0.0, 0.0)
    };
    let vanna = requested
        .iter()
        .position(|p| *p == DeliveryDirection::Market(JumpRiskParameter::FlatVolatility))
        .filter(|_| risk.include_spatial_greeks)
        .map(|j| {
            stock_reconstruction(
                &r.spots,
                &r.value.iter().map(|v| v.d[j]).collect::<Vec<_>>(),
                mid,
            )
            .0
        });
    for (p, field) in [
        (
            JumpRiskParameter::FlatVolatility,
            &mut valuation.greeks.vega,
        ),
        (JumpRiskParameter::ParallelRate, &mut valuation.greeks.rho),
        (
            JumpRiskParameter::ParallelHazard,
            &mut valuation.greeks.cs01,
        ),
    ] {
        if let Some(j) = parameters
            .iter()
            .position(|x| *x == DeliveryDirection::Market(p))
        {
            *field = r.value[mid].d[j];
        }
    }
    if config.risk.include_greeks {
        let days = config.risk.theta_days as i32;
        let theta_work = std::cell::Cell::new((0, 0));
        let rolled = crate::risk::rolled_price_with(contract, market, days, &|c, m| {
            let result = delivery_engine(c, m, jumps, config, delivery, clauses, &[])?;
            theta_work.set((result.rollbacks, result.steps));
            Ok(result.value[result.spots.len() / 2].val)
        })?;
        r.rollbacks += theta_work.get().0;
        r.steps += theta_work.get().1;
        valuation.greeks.theta = (rolled - valuation.model_price) / f64::from(days);
    }
    valuation.greeks.delta = delta;
    valuation.greeks.gamma = gamma;
    Ok(ConversionDeliveryTangentReport {
        valuation,
        price_tangents: r.value[mid].d[..risk.parameters.len()].to_vec(),
        cash_component_tangents: r.cash[mid].d[..risk.parameters.len()].to_vec(),
        spatial_delta: delta,
        spatial_gamma: gamma,
        spatial_vanna: vanna,
        active_set_kink: r.kink,
        primal_rollbacks: r.rollbacks,
        transport_steps: r.steps,
        legal_states: r.states,
    })
}

pub(super) type DeliveryGrid = (Vec<Vec<JumpJet>>, Vec<Vec<JumpJet>>);
#[derive(Clone)]
pub(super) struct NoticeClaim {
    pub(super) start: Date,
    pub(super) end: Date,
    pub(super) price: f64,
    pub(super) put: bool,
}
pub(super) struct DeliveryEngineResult {
    pub(super) spots: Vec<f64>,
    pub(super) value: Vec<JumpJet>,
    pub(super) cash: Vec<JumpJet>,
    pub(super) kink: bool,
    pub(super) status: DeliveryDerivativeStatus,
    pub(super) rollbacks: usize,
    pub(super) steps: usize,
    pub(super) states: usize,
}
pub(super) struct DeliveryEngine<'a> {
    pub(super) contract: &'a ResolvedConvertibleBond,
    pub(super) market: &'a ConvertibleMarketSnapshot,
    pub(super) config: &'a JumpAfvPideConfig,
    pub(super) policy: &'a ConversionDeliveryPolicy,
    pub(super) clauses: &'a DeliveryClauseConfig,
    pub(super) hybrid: Option<&'a dyn DeliveryTransport>,
    pub(super) law: JumpLaw,
    pub(super) spots: Vec<f64>,
    pub(super) times: Vec<f64>,
    pub(super) legal: LegalLayers,
    pub(super) resets: Vec<(usize, String)>,
    pub(super) variants: Vec<ResolvedConvertibleBond>,
    pub(super) maps: std::collections::BTreeMap<Date, Vec<CorporateAction>>,
    pub(super) projection_times: Vec<f64>,
    pub(super) bases: std::cell::RefCell<std::collections::BTreeMap<(Date, Date), DeliveryBasis>>,
    pub(super) notices: std::collections::BTreeMap<String, DeliveryGrid>,
    pub(super) kink: std::cell::Cell<bool>,
    pub(super) rollbacks: std::cell::Cell<usize>,
}
impl LegalLayers {
    pub(crate) fn for_delivery(
        c: &ResolvedConvertibleBond,
        max: usize,
    ) -> Result<Self, CbPricingError> {
        let mut legal = Self::new(c, max)?;
        let calls = c
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter(|x| x.trigger.is_some())
            .count();
        for (j, (i, reset)) in c
            .spec
            .spec
            .resets
            .iter()
            .enumerate()
            .filter(|(_, x)| x.trigger.is_some())
            .enumerate()
        {
            let space = TriggerStateSpace::new(reset.trigger.unwrap(), max)
                .map_err(|_| limit("delivery reset mask exceeds state bound"))?;
            let stride = legal.count;
            legal.count = legal
                .count
                .checked_mul(space.state_count)
                .filter(|n| *n <= max)
                .ok_or_else(|| limit("delivery joint masks exceed state bound"))?;
            let counter = crate::resolve::owning_counter(c, calls + j)?;
            legal.initial += stride * space.seed_state(counter);
            legal.triggers.push(TriggerLayer {
                space,
                quotient: None,
                start: c.valuation_date.add_days(1),
                end: c.calendar.adjust(
                    reset.effective_date,
                    ql_time::BusinessDayConvention::Following,
                )?,
                protection: None,
                waivers: vec![],
                owner: crate::resolve::ClauseOwner::Reset(i),
                stride,
            });
        }
        Ok(legal)
    }
}
pub(super) fn delivery_components(
    c: &ResolvedConvertibleBond,
    d: &DiagnosticsRequest,
    r: &DeliveryEngineResult,
) -> PriceComponents {
    let mid = r.spots.len() / 2;
    let mut diagnostics =
        crate::diagnostics::ModelDiagnostics::baseline(c.state.event_version.clone());
    diagnostics.capability.status = CapabilityStatus::Approximation;
    diagnostics.capability.mode = "clause-coupled conversion delivery transport".into();
    diagnostics.capability.details.push("post-action exercise; frozen elected claims; backward conditional notice values; exact masks only in ExactDiscreteState mode".into());
    diagnostics.convergence.grid_sizes = vec![r.spots.len()];
    diagnostics.convergence.time_steps = vec![r.steps];
    diagnostics.convergence.values = vec![r.value[mid].val];
    diagnostics.convergence.tolerance = d.convergence_tolerance;
    (
        r.value[mid].val,
        r.cash[mid].val,
        r.value[mid].val - r.cash[mid].val,
        diagnostics,
    )
}
pub(crate) fn notice_deadline(
    c: &ResolvedConvertibleBond,
    event: &ResolvedEvent,
    days: u32,
    clauses: &DeliveryClauseConfig,
) -> Result<Date, CbPricingError> {
    let date = if let Some((_, date)) = clauses
        .resolved_deadlines
        .iter()
        .find(|(id, _)| id == &event.source_id)
    {
        *date
    } else if days == 0 {
        event.date
    } else {
        match clauses.notice_clock {
            NoticeClock::ExchangeSessions => c.calendar.advance_business_days(event.date, days)?,
            NoticeClock::CalendarDays { adjustment } => {
                let days = i32::try_from(days).map_err(|_| invalid("notice days overflow"))?;
                c.calendar.adjust(event.date.add_days(days), adjustment)?
            }
            NoticeClock::ResolvedSchedules => c
                .exercise_schedules
                .iter()
                .find(|s| s.source_id == event.source_id)
                .map(|s| s.exercise_date)
                .ok_or_else(|| invalid("missing resolved notice deadline"))?,
        }
    };
    if date < event.date
        || (!clauses.allow_post_maturity_deadlines
            && date
                > c.calendar.adjust(
                    c.spec.spec.maturity_date,
                    ql_time::BusinessDayConvention::Following,
                )?)
    {
        return Err(invalid("unauthorized notice deadline"));
    }
    Ok(date)
}
pub(super) fn delivery_engine(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &[DeliveryDirection],
) -> Result<DeliveryEngineResult, CbPricingError> {
    delivery_engine_prepared(
        c,
        m,
        jumps,
        cfg,
        policy,
        clauses,
        risk,
        DeliverySpreads::default(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn delivery_engine_prepared(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
) -> Result<DeliveryEngineResult, CbPricingError> {
    delivery_engine_full(
        c, m, jumps, cfg, policy, clauses, risk, spreads, geometry, None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(super) fn delivery_engine_full<'a>(
    c: &'a ResolvedConvertibleBond,
    m: &'a ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &'a JumpAfvPideConfig,
    policy: &'a ConversionDeliveryPolicy,
    clauses: &'a DeliveryClauseConfig,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
    hybrid: Option<&'a dyn DeliveryTransport>,
) -> Result<DeliveryEngineResult, CbPricingError> {
    crate::resolve::validate_clause_owners(c)?;
    validate_delivery_policy(c, policy)?;
    m.validate_for_pricing()?;
    if c.valuation_date != m.valuation_date
        || c.spec.spec.venue != m.venue
        || c.spec.spec.currency != m.currency
    {
        return Err(invalid("delivery market identity mismatch"));
    }
    let s = &c.spec.spec;
    if cfg.afv.jdcev.is_some()
        || cfg.afv.use_volatility_smile
        || m.cross_currency.is_some()
        || cfg.afv.mandatory_terms.is_some()
        || cfg.afv.dilution.is_some()
        || s.make_whole.is_some()
        || !s.default_terms.policy.deterministic_supported()
        || s.resets.iter().any(|r| r.statutory_floor.is_some())
    {
        return Err(CbPricingError::UnsupportedClause("delivery requires flat total-loss dynamics and finite prescribed resets without governance or dilution".into()));
    }
    if risk.len() > 32 {
        return Err(limit("delivery market and pending lanes exceed 32"));
    }
    if risk
        .iter()
        .filter(|p| **p == DeliveryDirection::PendingRecovery)
        .count()
        > 1
    {
        return Err(invalid("duplicate pending recovery direction"));
    }
    if risk.contains(&DeliveryDirection::PendingRecovery)
        && !matches!(
            policy.default_settlement,
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
        )
    {
        return Err(invalid(
            "pending recovery direction requires cash-recovery policy",
        ));
    }
    for (i, (id, _)) in clauses.resolved_deadlines.iter().enumerate() {
        if clauses.resolved_deadlines[..i]
            .iter()
            .any(|(old, _)| old == id)
            || !c.event_book.events.iter().any(|e| {
                &e.source_id == id
                    && matches!(
                        e.kind,
                        EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
                    )
            })
        {
            return Err(invalid("invalid or duplicate notice deadline owner"));
        }
    }
    let exact = cfg.afv.future_trigger_mode == crate::state::FutureTriggerMode::ExactDiscreteState;
    if cfg.afv.future_trigger_mode == crate::state::FutureTriggerMode::UnsupportedClause
        && s.issuer_calls.iter().any(|x| x.trigger.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "trigger mode rejects clauses".into(),
        ));
    }
    let legal = if exact {
        if let Some(legal) = hybrid
            .map(|h| h.legal_layers(c, cfg.max_legal_states))
            .transpose()?
            .flatten()
        {
            legal
        } else {
            LegalLayers::for_delivery(c, cfg.max_legal_states)?
        }
    } else {
        LegalLayers {
            triggers: vec![],
            count: 1,
            initial: 0,
        }
    };
    let mut resets: Vec<_> = s
        .resets
        .iter()
        .enumerate()
        .filter(|(_, r)| r.trigger.is_some())
        .map(|(i, r)| {
            (
                i,
                if r.source_id.is_empty() {
                    format!("reset-{i}")
                } else {
                    r.source_id.clone()
                },
            )
        })
        .collect();
    if hybrid.is_some_and(|h| h.chronological_reset_layers()) {
        resets.sort_by_key(|(i, id)| (s.resets[*i].effective_date, id.clone()));
    }
    let variants_count = 1usize
        .checked_shl(resets.len() as u32)
        .ok_or_else(|| limit("reset-state product overflow"))?;
    let states = variants_count
        .checked_mul(legal.count)
        .filter(|n| *n <= cfg.max_legal_states)
        .ok_or_else(|| limit("persistent reset/mask product exceeds legal-state bound"))?;
    let spots = if let Some(h) = hybrid {
        (0..h.dimensions()).map(|i| h.primary_spot(i)).collect()
    } else {
        delivery_spots(m, cfg)?
    };
    if states
        .checked_mul(spots.len())
        .and_then(|n| n.checked_mul(33 * 8))
        .is_none_or(|n| n > cfg.afv.max_working_cells)
    {
        return Err(limit(
            "delivery 32-lane state storage exceeds working-cell bound",
        ));
    }
    let mut variants = Vec::with_capacity(variants_count);
    for mask in 0..variants_count {
        let mut variant = root_reset_anchor(c);
        variant.state.reset_active = false;
        for event in &mut variant.event_book.events {
            if let Some(j) = resets.iter().position(|(_, id)| id == &event.source_id)
                && let EventKind::Reset { price, trigger, .. } = &mut event.kind
            {
                if mask & (1 << j) == 0 {
                    *price = 0.0;
                }
                *trigger = None;
            }
        }
        variants.push(root_reset_anchor(&variant));
    }
    let maturity = c
        .calendar
        .adjust(s.maturity_date, ql_time::BusinessDayConvention::Following)?;
    let mut claims = Vec::new();
    let mut end = maturity;
    for event in &c.event_book.events {
        if pending_default_date(c)?.is_some_and(|d| event.date >= d) {
            continue;
        }
        let (days, price, put) = match event.kind {
            EventKind::IssuerCall {
                notice_days, price, ..
            } => (notice_days, price, false),
            EventKind::HolderPut { price, .. } => {
                let owner = crate::resolve::clause_owner(c, event)?;
                let crate::resolve::ClauseOwner::Put(i) = owner else {
                    return Err(invalid("invalid put owner"));
                };
                (s.holder_puts[i].notice_days, price, true)
            }
            _ => continue,
        };
        if days == 0
            && (put || !clauses.conversion_at_call_deadline)
            && !clauses
                .resolved_deadlines
                .iter()
                .any(|(id, _)| id == &event.source_id)
        {
            continue;
        }
        let deadline = notice_deadline(c, event, days, clauses)?;
        end = end.max(deadline);
        claims.push((
            event.source_id.clone(),
            NoticeClaim {
                start: event.date,
                end: deadline,
                price,
                put,
            },
        ));
    }
    if let Some(h) = hybrid {
        h.reserve(states, claims.len())?;
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let law = delivery_law(model, m, cfg, policy, risk, spreads, geometry)?;
    let horizon = (end - c.valuation_date) as f64 / 365.0;
    if horizon < 0.0 {
        return Err(invalid("delivery bond has matured"));
    }
    let mut times = vec![0.0, horizon];
    let nt = cfg.afv.time_steps.max(8);
    for j in 1..nt {
        times.push(horizon * j as f64 / nt as f64);
    }
    times.extend(
        c.event_grid
            .times
            .iter()
            .copied()
            .filter(|t| *t >= 0.0 && *t <= horizon),
    );
    times.extend(m.curve_knot_times(horizon));
    times.extend(crate::afv::conversion_grid_times(c, horizon));
    let maps = delivery_passive_maps(c, m, c.valuation_date, end)?;
    times.extend(maps.keys().map(|d| (*d - c.valuation_date) as f64 / 365.0));
    for day in 1..=(end - c.valuation_date) {
        let date = c.valuation_date.add_days(day);
        if (effective_conversion_lag(c)? > 0 || !legal.triggers.is_empty())
            && c.calendar.is_business_day(date)?
        {
            times.push(day as f64 / 365.0);
        }
    }
    times.extend(
        claims
            .iter()
            .map(|(_, cl)| (cl.end - c.valuation_date) as f64 / 365.0),
    );
    if let Some(h) = hybrid {
        h.append_times(c.valuation_date, horizon, &mut times);
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let times = law.refine_times(&times, spots.len(), cfg.afv.max_working_cells)?;
    let substeps = crate::afv::pde_substeps(c, m, &times, cfg.afv.scheme);
    let projection_times = times.clone();
    let mut times = times;
    times.extend(substeps.iter().flat_map(|s| [s.left, s.right]));
    times.sort_by(f64::total_cmp);
    times.dedup();
    if claims
        .len()
        .checked_add(4)
        .and_then(|n| n.checked_mul(states))
        .and_then(|n| n.checked_mul(66))
        .and_then(|n| n.checked_add(6 * 33))
        .and_then(|n| n.checked_mul(spots.len()))
        .is_none_or(|n| n > cfg.afv.max_working_cells)
    {
        return Err(limit("notice cohort storage exceeds working-cell bound"));
    }
    let mut engine = DeliveryEngine {
        contract: c,
        market: m,
        config: cfg,
        policy,
        clauses,
        hybrid,
        law,
        spots,
        times,
        legal,
        resets,
        variants,
        maps,
        projection_times,
        bases: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        notices: std::collections::BTreeMap::new(),
        kink: std::cell::Cell::new(false),
        rollbacks: std::cell::Cell::new(0),
    };
    // Deferred puts are fixed cash claims; solve them before optional call notices.
    claims.sort_by_key(|(_, cl)| !cl.put);
    for (id, claim) in claims {
        let grid = engine.rollback(claim.start, claim.end, Some(&claim))?;
        engine.notices.insert(id, grid);
    }
    let (values, cash) = engine.rollback(c.valuation_date, maturity, None)?;
    Ok(DeliveryEngineResult {
        value: values[engine.legal.initial].clone(),
        cash: cash[engine.legal.initial].clone(),
        spots: engine.spots,
        kink: engine.kink.get() || engine.law.topology_kink.get(),
        status: if engine.kink.get() {
            DeliveryDerivativeStatus::ExerciseTie
        } else if engine.law.topology_kink.get() {
            DeliveryDerivativeStatus::InterpolationKnot
        } else {
            DeliveryDerivativeStatus::SmoothBranch
        },
        rollbacks: engine.rollbacks.get(),
        steps: hybrid.map_or(engine.law.transport_steps.get(), |h| h.transport_steps()),
        states,
    })
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TermsStage {
    PreAction,
    CloseObservation,
    PostAction,
}
impl DeliveryEngine<'_> {
    pub(super) fn terms(
        &self,
        mask: usize,
        date: Date,
        stage: TermsStage,
        notice: Option<&NoticeClaim>,
    ) -> (f64, f64) {
        let mut c = self.variants[mask].clone();
        for e in &mut c.event_book.events {
            let conditional_close = stage == TermsStage::CloseObservation
                && e.date == date
                && self.contract.events_on(date).iter().any(|original| {
                    original.source_id == e.source_id
                        && matches!(
                            original.kind,
                            EventKind::Reset {
                                trigger: Some(_),
                                ..
                            }
                        )
                });
            let disabled_notice_reset = notice.is_some_and(|claim| {
                !self.clauses.resets_during_notice
                    && e.date > claim.start
                    && matches!(
                        e.kind,
                        EventKind::Reset { .. }
                            | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                    )
            });
            let disabled_reset = self.hybrid.is_some_and(|h| !h.clauses_enabled())
                && matches!(
                    e.kind,
                    EventKind::Reset { .. }
                        | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                );
            if conditional_close || disabled_notice_reset || disabled_reset {
                e.kind = EventKind::MakeWhole;
            }
        }
        conversion_terms_at(&c, Some(date), stage != TermsStage::PreAction)
    }
    pub(super) fn active(
        &self,
        state: usize,
        event: &ResolvedEvent,
        rule: Option<&TriggerRule>,
        spot: f64,
        strike: f64,
    ) -> Result<bool, CbPricingError> {
        if self.hybrid.is_some_and(|h| !h.clauses_enabled()) {
            return Ok(false);
        }
        let Some(rule) = rule else {
            return Ok(true);
        };
        match self.config.afv.future_trigger_mode {
            crate::state::FutureTriggerMode::ExactDiscreteState => {
                let layer = self
                    .legal
                    .triggers
                    .iter()
                    .find(|t| {
                        crate::resolve::clause_owner(self.contract, event).ok() == Some(t.owner)
                    })
                    .ok_or_else(|| invalid("missing delivery clause owner"))?;
                Ok(layer.active((state / layer.stride) % layer.space.state_count))
            }
            crate::state::FutureTriggerMode::FrozenTriggerStatus => {
                crate::resolve::frozen_clause_active(self.contract, event)
            }
            crate::state::FutureTriggerMode::ImpliedBarrierApproximation => {
                Ok(rule.qualifies(spot, strike))
            }
            _ => Err(CbPricingError::UnsupportedClause(
                "delivery trigger mode rejects clause".into(),
            )),
        }
    }
    pub(super) fn election(
        &self,
        date: Date,
        terms: (f64, f64),
        forced: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        if let Some(h) = self.hybrid {
            return h.election(self, date, terms);
        }
        let delivery = resolve_delivery_election(
            self.contract,
            date,
            1.0,
            self.market.spot,
            self.policy,
            forced,
            Some(terms),
        )?;
        self.bases.borrow_mut().retain(|(e, _), _| *e == date);
        let key = (date, delivery.settlement_date);
        if !self.bases.borrow().contains_key(&key) {
            self.rollbacks.set(self.rollbacks.get() + 1);
            let basis = delivery_basis_cohort(
                self.contract,
                self.market,
                self.config,
                &self.law,
                self.policy,
                &self.spots,
                delivery.settlement_date,
                &[date],
            )?
            .remove(&date)
            .ok_or_else(|| invalid("missing election basis"))?;
            self.bases.borrow_mut().insert(key, basis);
        }
        let bases = self.bases.borrow();
        let b = &bases[&key];
        let mut v = Vec::new();
        let mut cash = Vec::new();
        for (i, &spot) in self.spots.iter().enumerate() {
            let common = b.cash[i] * delivery.fixed_cash
                + b.recovery[i] * (delivery.shares * spot + delivery.fixed_cash);
            v.push(b.share[i] * delivery.shares + common);
            cash.push(b.share_cash[i] * delivery.shares + common);
        }
        Ok((v, cash))
    }
    pub(super) fn choose(
        &self,
        a: JumpJet,
        ab: JumpJet,
        b: JumpJet,
        bb: JumpJet,
        maximum: bool,
    ) -> (JumpJet, JumpJet) {
        let hard = self.choose_hard(a, ab, b, bb, maximum);
        let width = self.config.afv.smoothing_width;
        if width == 0.0 {
            return hard;
        }
        let difference = a - b;
        let sign = if maximum { 1.0 } else { -1.0 };
        let value = (a + b + (difference * difference + width * width).sqrt() * sign) * 0.5;
        (
            value,
            hard.1.max_val(jc(0.0)).min_val(value.max_val(jc(0.0))),
        )
    }
    pub(super) fn choose_hard(
        &self,
        a: JumpJet,
        ab: JumpJet,
        b: JumpJet,
        bb: JumpJet,
        maximum: bool,
    ) -> (JumpJet, JumpJet) {
        if (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs())
            && (a.d != b.d || ab.d != bb.d)
        {
            self.kink.set(true);
            if self
                .hybrid
                .is_some_and(|h| h.reverse_exercise_tie(a, ab, b, bb))
            {
                return (b, bb);
            }
        }
        if (b.val > a.val) == maximum && a.val != b.val {
            (b, bb)
        } else {
            (a, ab)
        }
    }
    pub(super) fn rollback(
        &self,
        start: Date,
        end: Date,
        notice: Option<&NoticeClaim>,
    ) -> Result<DeliveryGrid, CbPricingError> {
        if let Some(h) = self.hybrid {
            h.begin_rollback();
            // The infallible hook latches any budget failure in the work sink.
            charge_pide_work(0, 0)?;
        } else {
            charge_pide_work(1, 0)?;
        }
        self.rollbacks.set(self.rollbacks.get() + 1);
        let default = pending_default_date(self.contract)?;
        let end = default.filter(|d| *d >= start).map_or(end, |d| end.min(d));
        let start_time = (start - self.contract.valuation_date) as f64 / 365.0;
        let end_time = (end - self.contract.valuation_date) as f64 / 365.0;
        let mut times: Vec<_> = self
            .times
            .iter()
            .copied()
            .filter(|t| *t >= start_time && *t <= end_time)
            .collect();
        times.extend([start_time, end_time]);
        times.sort_by(f64::total_cmp);
        times.dedup();
        let n = self.spots.len();
        let states = self.variants.len() * self.legal.count;

        let mut values = vec![vec![jc(0.0); n]; states];
        let mut cash = values.clone();
        for k in (0..times.len()).rev() {
            let t = times[k];
            let date = self
                .contract
                .valuation_date
                .add_days((t * 365.0).round() as i32);
            let exact = (date - self.contract.valuation_date) as f64 / 365.0 == t;
            let legal_date = crate::afv::conversion_eligibility_date(self.contract, t);
            let terminal = k + 1 == times.len();
            // A notice is elected AFTER announcement-date coupons/actions/close.
            if notice.is_some() && k == 0 && !terminal {
                break;
            }
            let events = if exact {
                self.contract.events_on(date)
            } else {
                &[]
            };
            let dated_default = exact && default == Some(date);
            if dated_default {
                let amount = if let Some(claim) = notice.filter(|c| c.put) {
                    claim.price * self.contract.spec.spec.default_terms.recovery_rate
                } else if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default))
                {
                    default_settlement(self.contract, date, e.cash_amount)
                } else {
                    self.contract.outstanding_principal_after_events_at(t)
                        * self.contract.spec.spec.default_terms.recovery_rate
                };
                for row in &mut values {
                    row.fill(jc(amount));
                }
                for row in &mut cash {
                    row.fill(jc(amount));
                }
            } else if terminal
                || self
                    .projection_times
                    .binary_search_by(|x| x.total_cmp(&t))
                    .is_ok()
            {
                let put_claim = notice.is_some_and(|cl| cl.put);
                let conversion_enabled = self.hybrid.is_none_or(|h| h.conversion_enabled());
                let mandatory = conversion_enabled
                    && events
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
                let deadline = terminal && notice.is_some_and(|cl| !cl.put);
                let forced = mandatory || (deadline && self.clauses.conversion_at_call_deadline);
                let voluntary = conversion_enabled
                    && !put_claim
                    && self.contract.conversion_is_available(legal_date)
                    && if let Some(h) = self.hybrid {
                        exact && h.has_election(date)
                    } else {
                        effective_conversion_lag(self.contract)? == 0
                            || (exact && self.contract.calendar.is_business_day(date)?)
                    }
                    && notice.is_none_or(|_| self.clauses.conversion_during_notice);
                let available = conversion_enabled && (!put_claim && forced || voluntary);
                let common: f64 = if put_claim || (notice.is_some() && k == 0) {
                    0.0
                } else {
                    events
                        .iter()
                        .filter(|e| {
                            matches!(e.kind, EventKind::Coupon)
                                || (matches!(e.kind, EventKind::Redemption)
                                    && e.source_id != "redemption")
                        })
                        .map(|e| e.cash_amount)
                        .sum()
                };
                let redemption: f64 = events
                    .iter()
                    .filter(|e| {
                        matches!(e.kind, EventKind::Redemption) && e.source_id == "redemption"
                    })
                    .map(|e| e.cash_amount)
                    .sum();
                for mask in 0..self.variants.len() {
                    let terms = self.terms(mask, legal_date, TermsStage::PostAction, notice);
                    let election = if available {
                        Some(self.election(legal_date, terms, forced)?)
                    } else {
                        None
                    };
                    for history in 0..self.legal.count {
                        let row = mask * self.legal.count + history;
                        for i in 0..n {
                            let (mut v, mut b) = if terminal {
                                let amount = notice.map_or(redemption, |cl| cl.price);
                                (jc(amount), jc(amount))
                            } else {
                                (values[row][i], cash[row][i])
                            };
                            let mut winner = None;
                            for priority in &self.contract.event_book.conflict_policy.priority {
                                for e in events {
                                    if exercise_priority(&e.kind) != Some(*priority) {
                                        continue;
                                    }
                                    let active = match &e.kind {
                                        EventKind::IssuerCall { trigger, .. } => {
                                            notice.is_none()
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )?
                                        }
                                        EventKind::HolderPut { trigger, .. } => {
                                            !put_claim
                                                && notice
                                                    .is_none_or(|_| self.clauses.puts_during_notice)
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )?
                                        }
                                        EventKind::MandatoryConversion => {
                                            conversion_enabled && !put_claim
                                        }
                                        _ => false,
                                    };
                                    if active {
                                        winner = Some(*priority);
                                        break;
                                    }
                                }
                                if winner.is_some() {
                                    break;
                                }
                            }
                            let active_election = election.as_ref().filter(|_| voluntary
                                || deadline && self.clauses.conversion_at_call_deadline
                                || winner == Some(crate::events::ExerciseConflictPriority::MandatoryConversion));
                            if winner
                                == Some(
                                    crate::events::ExerciseConflictPriority::MandatoryConversion,
                                )
                            {
                                let (dv, db) = active_election.ok_or_else(|| {
                                    invalid("mandatory election has no lawful delivery")
                                })?;
                                v = dv[i];
                                b = db[i];
                            } else {
                                for e in events {
                                    if exercise_priority(&e.kind) != winner {
                                        continue;
                                    }
                                    match &e.kind {
                                        EventKind::IssuerCall { price, trigger, .. }
                                            if notice.is_none()
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )? =>
                                        {
                                            let (ceiling, cb) = if let Some((nv, nb)) =
                                                self.notices.get(&e.source_id)
                                            {
                                                (nv[row][i], nb[row][i])
                                            } else if let Some((dv, db)) = active_election {
                                                self.choose(
                                                    jc(*price),
                                                    jc(*price),
                                                    dv[i],
                                                    db[i],
                                                    true,
                                                )
                                            } else {
                                                (jc(*price), jc(*price))
                                            };
                                            (v, b) = self.choose(v, b, ceiling, cb, false);
                                        }
                                        EventKind::HolderPut { price, trigger, .. }
                                            if !put_claim
                                                && notice.is_none_or(|_| {
                                                    self.clauses.puts_during_notice
                                                })
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )? =>
                                        {
                                            let (pv, pb) =
                                                self.notices.get(&e.source_id).map_or(
                                                    (jc(*price), jc(*price)),
                                                    |(nv, nb)| (nv[row][i], nb[row][i]),
                                                );
                                            (v, b) = self.choose(v, b, pv, pb, true);
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some((dv, db)) = active_election {
                                    (v, b) = if terminal {
                                        self.choose_hard(v, b, dv[i], db[i], true)
                                    } else {
                                        self.choose(v, b, dv[i], db[i], true)
                                    };
                                }
                            }
                            values[row][i] = (v + common).max_val(jc(0.0));
                            cash[row][i] = (b + common).max_val(jc(0.0)).min_val(values[row][i]);
                        }
                    }
                }
                // Pull persistent legal states back on the same post-action spot grid.
                if exact && !(notice.is_some() && k == 0) && !put_claim {
                    let previous = (values.clone(), cash.clone());
                    if let Some(projected) = self
                        .hybrid
                        .map(|h| h.project_history(self, &previous, date, notice))
                        .transpose()?
                        .flatten()
                    {
                        (values, cash) = projected;
                    } else {
                        let (old, old_cash) = previous;
                        for mask in 0..self.variants.len() {
                            let strike = self
                                .terms(mask, date, TermsStage::CloseObservation, notice)
                                .0;
                            for history in 0..self.legal.count {
                                let row = mask * self.legal.count + history;
                                for (i, &spot) in self.spots.iter().enumerate() {
                                    let observed =
                                        if self.contract.calendar.is_business_day(date)? {
                                            self.legal.observe(
                                                history,
                                                date,
                                                spot,
                                                strike,
                                                date == self.contract.valuation_date,
                                            )
                                        } else {
                                            history
                                        };
                                    let mut next_mask = mask;
                                    if notice.is_none() || self.clauses.resets_during_notice {
                                        for e in events {
                                            if let EventKind::Reset {
                                                trigger: Some(rule),
                                                ..
                                            } = &e.kind
                                                && self.active(
                                                    observed,
                                                    e,
                                                    Some(rule),
                                                    spot,
                                                    strike,
                                                )?
                                            {
                                                let j = self
                                                    .resets
                                                    .iter()
                                                    .position(|(_, id)| id == &e.source_id)
                                                    .ok_or_else(|| {
                                                        invalid("missing persistent reset owner")
                                                    })?;
                                                next_mask |= 1 << j;
                                            }
                                        }
                                    }
                                    let dest = next_mask * self.legal.count + observed;
                                    values[row][i] = old[dest][i];
                                    cash[row][i] = old_cash[dest][i];
                                }
                            }
                        }
                    }
                    if date > self.contract.valuation_date
                        && let Some(hybrid) = self.hybrid
                    {
                        for action in hybrid.secondary_actions(date).into_iter().rev() {
                            for row in 0..states {
                                let old = values[row].clone();
                                let old_cash = cash[row].clone();
                                for i in 0..n {
                                    values[row][i] = hybrid.action_value(&old, i, action, 1)?;
                                    cash[row][i] = hybrid.action_value(&old_cash, i, action, 1)?;
                                }
                            }
                        }
                    }
                    if date > self.contract.valuation_date {
                        for action in self.maps.get(&date).into_iter().flatten().rev() {
                            for row in 0..states {
                                let old = values[row].clone();
                                let old_cash = cash[row].clone();
                                for (i, &spot) in self.spots.iter().enumerate() {
                                    let target = jc(corporate_action_spot(spot, action));
                                    if let Some(h) = self.hybrid {
                                        values[row][i] = h.action_value(&old, i, action, 0)?;
                                        cash[row][i] = h.action_value(&old_cash, i, action, 0)?;
                                    } else {
                                        values[row][i] =
                                            jet_linear(&self.spots, &old, old_cash[0], target);
                                        cash[row][i] =
                                            jet_linear(&self.spots, &old_cash, old_cash[0], target);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if k > 0 {
                let left = times[k - 1];
                let dt = t - left;
                let seeds = self.law.event_seeds(self.market, left, t);
                let jet = |v, j: usize| JumpJet {
                    val: v,
                    d: seeds[j],
                };
                let r = jet(self.market.instantaneous_rate(left, t), 2);
                let h = jet(self.market.average_hazard_rate(left, t), 3);
                let q = jet(self.market.average_borrow_rate(left, t), 5);
                let sigma = jet(
                    self.market
                        .equity_surface
                        .ok_or_else(|| invalid("delivery volatility missing"))?
                        .flat_volatility,
                    1,
                );
                let mut recovery = jet(
                    self.market
                        .credit_recovery
                        .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate),
                    4,
                );
                if self.contract.spec.spec.credit_support.secured
                    || self.contract.spec.spec.credit_support.guarantor.is_some()
                {
                    recovery = jc(0.25) + recovery * 0.75;
                }
                let principal = notice.filter(|cl| cl.put).map_or_else(
                    || self.contract.outstanding_principal_after_events_at(left),
                    |cl| cl.price,
                );
                for row in 0..states {
                    if let Some(hybrid) = self.hybrid {
                        (values[row], cash[row]) = hybrid.transport_live(
                            self,
                            row,
                            &values[row],
                            &cash[row],
                            left,
                            t,
                            principal,
                            self.terms(
                                row / self.legal.count,
                                crate::afv::conversion_eligibility_date(self.contract, left),
                                TermsStage::PostAction,
                                notice,
                            )
                            .1,
                        )?;
                    } else {
                        (values[row], cash[row]) = self.law.transport_jets(
                            &self.spots,
                            &values[row],
                            &cash[row],
                            dt,
                            r,
                            q,
                            h,
                            sigma,
                            recovery * principal,
                        )?;
                    }
                }
            }
        }
        Ok((values, cash))
    }
}

impl JumpLaw {
    pub(super) fn record_transport(&self, nodes: usize, jets: bool) -> Result<(), CbPricingError> {
        self.transport_steps.set(self.transport_steps.get() + 1);
        if self.aggregate_work {
            let work = nodes
                .checked_mul(if jets { 33 } else { 1 })
                .and_then(|n| n.checked_mul(3 * (self.bins.len() + 1)))
                .and_then(|n| n.checked_add(self.work_used.get()))
                .filter(|n| *n <= self.max_work)
                .ok_or_else(|| {
                    limit("aggregate delivery/notice transport exceeds max_jump_work")
                })?;
            self.work_used.set(work);
        }
        Ok(())
    }
    pub(super) fn interpolate(
        &self,
        spots: &[f64],
        values: &[JumpJet],
        zero: JumpJet,
        target: JumpJet,
    ) -> JumpJet {
        if target.d.iter().any(|d| *d != 0.0) {
            let index = spots.partition_point(|s| *s < target.val);
            for k in [index.saturating_sub(1), index] {
                if k > 0
                    && k + 1 < spots.len()
                    && (target.val - spots[k]).abs()
                        <= 32.0 * f64::EPSILON * (1.0 + target.val.abs())
                {
                    let left = (values[k].val - values[k - 1].val) / (spots[k] - spots[k - 1]);
                    let right = (values[k + 1].val - values[k].val) / (spots[k + 1] - spots[k]);
                    if (left - right).abs() > 1e-10 * (1.0 + left.abs() + right.abs()) {
                        self.topology_kink.set(true);
                    }
                }
            }
        }
        jet_linear(spots, values, zero, target)
    }
}

/// OAS is discount-only; pending borrow changes only election-to-delivery carry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeliverySpreads {
    pub liquidity_oas: f64,
    pub pending_borrow_shift: f64,
    pub include_pending_share_oas: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn delivery_law(
    model: CcbJumpModel,
    market: &ConvertibleMarketSnapshot,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
) -> Result<JumpLaw, CbPricingError> {
    if !spreads.liquidity_oas.is_finite()
        || !spreads.pending_borrow_shift.is_finite()
        || risk.len() > 32
        || risk.iter().enumerate().any(|(i, p)| risk[..i].contains(p))
    {
        return Err(invalid(
            "invalid delivery spreads or duplicate/excess tangent lanes",
        ));
    }
    if risk.contains(&DeliveryDirection::PendingRecovery)
        && !matches!(
            policy.default_settlement,
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
        )
    {
        return Err(invalid("pending recovery direction requires cash recovery"));
    }
    let mut law = JumpLaw::new(model, cfg)?;
    if let Some(g) = geometry {
        law.geometry = Some(g.clone());
        law.grid_intensity = g.lambda_max;
        if law.lambda > g.lambda_max + 1e-12 {
            return Err(invalid("delivery trial leaves prepared jump domain"));
        }
    }
    for (i, p) in risk.iter().enumerate() {
        law.nonmarket_lanes[i] = !matches!(p, DeliveryDirection::Market(_));
    }
    let parameters: Vec<_> = risk
        .iter()
        .map(|p| match p {
            DeliveryDirection::Market(p) => *p,
            _ => JumpRiskParameter::Recovery,
        })
        .collect();
    law.prepare_tangents(model, cfg, market, &parameters)?;
    let seed = |value, p| JumpJet {
        val: value,
        d: std::array::from_fn(|j| f64::from(risk.get(j) == Some(&p))),
    };
    law.liquidity_oas = seed(spreads.liquidity_oas, DeliveryDirection::LiquidityOas);
    law.pending_borrow = seed(
        spreads.pending_borrow_shift,
        DeliveryDirection::PendingBorrowShift,
    );
    law.include_pending_share_oas = spreads.include_pending_share_oas;
    law.separate_pending_recovery = true;
    law.aggregate_work = true;
    law.pending_recovery_lane = risk
        .iter()
        .position(|p| *p == DeliveryDirection::PendingRecovery);
    Ok(law)
}

pub(crate) struct PreparedDeliveryResult {
    pub price: f64,
    pub cash: f64,
    pub jacobian: Vec<f64>,
    pub cash_jacobian: Vec<f64>,
    pub status: DeliveryDerivativeStatus,
    pub rollbacks: usize,
    pub steps: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepared_delivery_value(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    claim: Option<&ResolvedConversionDelivery>,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: &PreparedJumpGeometry,
) -> Result<PreparedDeliveryResult, CbPricingError> {
    if let Some(claim) = claim {
        validate_delivery_market(c, m)?;
        validate_delivery_policy(c, policy)?;
        if m.valuation_date < claim.election_date
            || claim.settlement_date < claim.election_date
            || ![
                claim.shares,
                claim.fixed_cash,
                claim.election_value_for_recovery,
            ]
            .iter()
            .all(|x| nonnegative(*x))
        {
            return Err(invalid("invalid frozen delivery panel claim"));
        }
        if m.cross_currency.is_some() || cfg.afv.jdcev.is_some() || cfg.afv.use_volatility_smile {
            return Err(CbPricingError::UnsupportedClause(
                "frozen delivery requires flat single-currency dynamics".into(),
            ));
        }
        let model = jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        });
        let law = delivery_law(model, m, cfg, policy, risk, spreads, Some(geometry))?;
        let (mut value, mut cash) = (jc(0.0), jc(0.0));
        let mut rollbacks = 0;
        if m.valuation_date < claim.settlement_date
            && pending_default_date(c)?.is_none_or(|d| d > m.valuation_date)
        {
            rollbacks = 1;
            let spots = delivery_spots(m, cfg)?;
            let mut shares = claim.shares;
            for action in &c.spec.spec.corporate_actions {
                let date = c
                    .calendar
                    .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
                if date > claim.election_date && date <= m.valuation_date {
                    shares *= pending_action_factor(action, policy)?;
                }
            }
            let bases = delivery_basis_cohort(
                c,
                m,
                cfg,
                &law,
                policy,
                &spots,
                claim.settlement_date,
                &[m.valuation_date],
            )?;
            let b = &bases[&m.valuation_date];
            let i = spots.len() / 2;
            let fixed =
                b.cash[i] * claim.fixed_cash + b.recovery[i] * claim.election_value_for_recovery;
            value = b.share[i] * shares + fixed;
            cash = b.share_cash[i] * shares + fixed;
        }
        Ok(PreparedDeliveryResult {
            price: value.val,
            cash: cash.val,
            jacobian: value.d[..risk.len()].to_vec(),
            cash_jacobian: cash.d[..risk.len()].to_vec(),
            status: if law.topology_kink.get() {
                DeliveryDerivativeStatus::InterpolationKnot
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            },
            rollbacks,
            steps: law.transport_steps.get(),
        })
    } else {
        let result = delivery_engine_prepared(
            c,
            m,
            jumps,
            cfg,
            policy,
            clauses,
            risk,
            spreads,
            Some(geometry),
        )?;
        let i = result.spots.len() / 2;
        Ok(PreparedDeliveryResult {
            price: result.value[i].val,
            cash: result.cash[i].val,
            jacobian: result.value[i].d[..risk.len()].to_vec(),
            cash_jacobian: result.cash[i].d[..risk.len()].to_vec(),
            status: result.status,
            rollbacks: result.rollbacks,
            steps: result.steps,
        })
    }
}
