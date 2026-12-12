use super::engine_dispatch::{
    bump_borrow, bump_conversion_price, bump_credit, bump_credit_node, bump_recovery,
    claims_settled, dispatch_cb_model, no_risk_request, parallel_credit_down_bump,
    price_without_risk, recovery_bump_span, shift_contract_with_reference, shift_market,
    try_price_cb,
};
use super::types_and_surrogate::{
    BucketedCreditRiskReport, CbArbitrageBacktestReport, CbArbitrageConfig, CbArbitrageMarketStep,
    CbArbitrageStepPnl, CbClauseAttributionReport, CbClauseDominantDriver, CbEngineKind, CbModel,
    CbPricingRequest, CbScenarioCell, CbScenarioMatrixReport, CbWorkstationTileSummary,
    CbXvaCounterpartySpec, CbXvaExposureReport, CbXvaExposureStep, ConvertibleBondReport,
    ConvertibleBreakEvenMetrics, ExtendedCbGreeks, ModelCapability, ThetaDecompositionReport,
    cash_to_per_100, per_100_to_cash,
};
use crate::analytics::{
    accrued_interest_per_100, bond_yield_analytics_with_tax, three_line_safety_report,
};
use crate::calendar::ChinaExchangeCalendar;
use crate::contract::{ConvertibleBondSpec, ValidatedConvertibleBondSpec};
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::EventKind;
use crate::lattice::TfLatticeConfig;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ResolvedConvertibleBond, resolve_contract};
use ql_credit::SurvivalProbabilityCurve;
use serde::{Deserialize, Serialize};

fn price_and_extended_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<(ConvertibleBondReport, ExtendedCbGreeks), CbPricingError> {
    request.risk.validate()?;
    let mut base_request = *request;
    base_request.risk.include_greeks = true;
    let base_report = try_price_cb(contract, market, &base_request)?;
    let mut no_risk_request = *request;
    no_risk_request.risk.include_greeks = false;
    no_risk_request.diagnostics.include_convergence = false;
    no_risk_request.diagnostics.include_probabilities = false;
    no_risk_request.diagnostics.include_lattice_summary = false;
    let credit_bump = request.risk.credit_bump.abs().max(1e-8);
    let credit_down = parallel_credit_down_bump(market, credit_bump);
    let up_credit = price_without_risk(
        contract,
        &bump_credit(market, credit_bump),
        &no_risk_request,
    )?;
    let down_credit = price_without_risk(
        contract,
        &bump_credit(market, -credit_down),
        &no_risk_request,
    )?;
    // Credit sensitivity is conventionally reported as the loss in value for
    // a one-unit increase in hazard/spread, hence the non-positive sign even
    // when a backend's raw bump orientation is reversed.
    let omicron_credit = (up_credit - down_credit) / (credit_bump + credit_down);
    let recovery_center = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let recovery_bump = credit_bump.min(0.25);
    let up_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, recovery_bump),
        &no_risk_request,
    )?;
    let down_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, -recovery_bump),
        &no_risk_request,
    )?;
    let upsilon_recovery =
        (up_recovery - down_recovery) / recovery_bump_span(recovery_center, recovery_bump);
    let borrow_bump = request.risk.rate_bump.abs().max(1e-8);
    let phi_dividend_borrow = {
        let up = price_without_risk(
            contract,
            &bump_borrow(market, borrow_bump),
            &no_risk_request,
        )?;
        let down = price_without_risk(
            contract,
            &bump_borrow(market, -borrow_bump),
            &no_risk_request,
        )?;
        (up - down) / (2.0 * borrow_bump)
    };
    let conversion_bump =
        (contract.state.conversion_price.abs() * request.risk.spot_bump.abs()).max(1e-6);
    let up_conversion = price_without_risk(
        &bump_conversion_price(contract, conversion_bump),
        market,
        &no_risk_request,
    )?;
    let down_conversion = price_without_risk(
        &bump_conversion_price(contract, -conversion_bump),
        market,
        &no_risk_request,
    )?;
    let chi_conversion_price = (up_conversion - down_conversion) / (2.0 * conversion_bump);
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let parity_delta = contract.state.conversion_ratio / contract.spec.spec.face_per_unit * 100.0;
    let credit_adjusted_delta =
        base_report.greeks.delta * market.survival_probability(maturity.max(0.0));
    let extended = ExtendedCbGreeks {
        base: base_report.greeks.clone(),
        parity_delta,
        credit_adjusted_delta,
        omicron_credit,
        upsilon_recovery,
        phi_dividend_borrow,
        chi_conversion_price,
    };
    Ok((base_report, extended))
}

pub fn compute_extended_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ExtendedCbGreeks, CbPricingError> {
    price_and_extended_cb_greeks(contract, market, request).map(|(_, greeks)| greeks)
}

pub fn evaluate_cb_scenario_matrix(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    spot_shocks_relative: &[f64],
    credit_spread_shocks_bps: &[f64],
    vol_shock_abs: f64,
) -> Result<CbScenarioMatrixReport, CbPricingError> {
    if spot_shocks_relative.is_empty() || credit_spread_shocks_bps.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "scenario shock grids must be non-empty".into(),
        ));
    }
    if !vol_shock_abs.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "volatility shock must be finite".into(),
        ));
    }
    if spot_shocks_relative
        .iter()
        .any(|shock| !shock.is_finite() || *shock <= -1.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "spot shocks must be finite and greater than -100%".into(),
        ));
    }
    if credit_spread_shocks_bps
        .iter()
        .any(|shock| !shock.is_finite())
    {
        return Err(CbPricingError::InvalidRequest(
            "credit spread shocks must be finite".into(),
        ));
    }
    let mut base_request = *request;
    base_request.risk.include_greeks = true;
    let base_report = try_price_cb(contract, market, &base_request)?;
    let base_model_price = base_report.model_price;
    let base_delta = base_report.greeks.delta;
    let mut scenario_request = *request;
    scenario_request.risk.include_greeks = false;
    scenario_request.diagnostics.include_convergence = false;
    scenario_request.diagnostics.include_probabilities = true;
    let mut cells = Vec::with_capacity(spot_shocks_relative.len() * credit_spread_shocks_bps.len());
    for &spot_shock_relative in spot_shocks_relative {
        for &credit_spread_shock_bps in credit_spread_shocks_bps {
            let shocked_spot = market.spot * (1.0 + spot_shock_relative);
            let mut shocked_market = market.with_parallel_vol_shift(vol_shock_abs)?;
            shocked_market.spot = shocked_spot;
            if let Some(surface) = &mut shocked_market.equity_surface {
                surface.spot = shocked_spot;
            }
            let credit_bump = credit_spread_shock_bps * 1e-4;
            shocked_market = bump_credit(&shocked_market, credit_bump);
            if shocked_market.credit_curve.is_none() && credit_bump > 0.0 {
                shocked_market.credit_curve = Some(SurvivalProbabilityCurve::new(
                    shocked_market.valuation_date,
                    vec![1.0],
                    vec![credit_bump],
                ));
            }
            let report = try_price_cb(contract, &shocked_market, &scenario_request)?;
            let unhedged_pnl = report.model_price - base_model_price;
            let delta_hedged_pnl = unhedged_pnl - base_delta * (shocked_spot - market.spot);
            cells.push(CbScenarioCell {
                spot_shock_relative,
                credit_spread_shock_bps,
                shocked_spot,
                model_price: report.model_price,
                bond_floor: report.bond_floor,
                parity: report.parity,
                unhedged_pnl,
                delta_hedged_pnl,
                conversion_probability: report.diagnostics.probabilities.conversion,
            });
        }
    }
    let worst_unhedged_pnl = cells
        .iter()
        .map(|cell| cell.unhedged_pnl)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let worst_delta_hedged_pnl = cells
        .iter()
        .map(|cell| cell.delta_hedged_pnl)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let best_delta_hedged_pnl = cells
        .iter()
        .map(|cell| cell.delta_hedged_pnl)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    Ok(CbScenarioMatrixReport {
        base_model_price,
        base_delta,
        spot_shocks_relative: spot_shocks_relative.to_vec(),
        credit_spread_shocks_bps: credit_spread_shocks_bps.to_vec(),
        vol_shock_abs,
        cells,
        worst_unhedged_pnl,
        worst_delta_hedged_pnl,
        best_delta_hedged_pnl,
    })
}

/// Compute finite-difference credit sensitivities by bumping one survival
/// curve hazard pillar at a time, together with the parallel and recovery
/// sensitivities used by the scalar risk report.
pub fn evaluate_bucketed_credit_cs01(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<BucketedCreditRiskReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    request.risk.validate()?;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;
    let bump = request.risk.credit_bump.abs().max(1e-8);
    let (pillar_times, key_rate_cs01, parallel_cs01) =
        if let Some(credit_curve) = market.credit_curve.as_ref() {
            let pillar_times = credit_curve.pillar_times.clone();
            let mut key_rate_cs01 = Vec::with_capacity(credit_curve.hazard_rates.len());
            for (idx, hazard_rate) in credit_curve.hazard_rates.iter().enumerate() {
                let hazard = (*hazard_rate).max(0.0);
                let actual_up = bump;
                let actual_down = bump.min(hazard);
                let up = price_without_risk(
                    contract,
                    &bump_credit_node(market, idx, actual_up),
                    &no_risk_request,
                )?;
                let down = price_without_risk(
                    contract,
                    &bump_credit_node(market, idx, -actual_down),
                    &no_risk_request,
                )?;
                let denominator = (actual_up + actual_down).max(1e-12);
                key_rate_cs01.push((up - down) / denominator * 1e-4);
            }
            let up = price_without_risk(contract, &bump_credit(market, bump), &no_risk_request)?;
            let actual_down = credit_curve
                .hazard_rates
                .iter()
                .copied()
                .map(|rate| bump.min(rate.max(0.0)))
                .fold(bump, f64::min);
            let down = price_without_risk(
                contract,
                &bump_credit(market, -actual_down),
                &no_risk_request,
            )?;
            let parallel_cs01 = (up - down) / (bump + actual_down).max(1e-12) * 1e-4;
            (pillar_times, key_rate_cs01, parallel_cs01)
        } else {
            (
                Vec::new(),
                Vec::new(),
                (price_without_risk(contract, &bump_credit(market, bump), &no_risk_request)?
                    - base_model_price)
                    / bump
                    * 1e-4,
            )
        };
    let recovery_center = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let recovery_bump = bump.min(0.25);
    let up_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, recovery_bump),
        &no_risk_request,
    )?;
    let down_recovery = price_without_risk(
        contract,
        &bump_recovery(market, recovery_center, -recovery_bump),
        &no_risk_request,
    )?;
    Ok(BucketedCreditRiskReport {
        base_model_price,
        pillar_times,
        sum_key_rate_cs01: key_rate_cs01.iter().sum(),
        key_rate_cs01,
        parallel_cs01,
        recovery_upsilon: (up_recovery - down_recovery)
            / recovery_bump_span(recovery_center, recovery_bump),
    })
}

/// Decompose a convertible price through a six-leg telescopic clause
/// waterfall: risk-free straight bond, credit drag, voluntary conversion,
/// holder put, issuer call, and downward reset.
pub fn decompose_cb_clause_attribution(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<CbClauseAttributionReport, CbPricingError> {
    request.risk.validate()?;
    let no_risk = no_risk_request(request);
    clause_attribution_with(contract, market, &|c, m, straight| {
        let model = if straight {
            without_mandatory(no_risk.model)
        } else {
            no_risk.model
        };
        Ok(dispatch_cb_model(c, m, &model, &no_risk.diagnostics)?.0)
    })
}

fn without_mandatory(mut model: CbModel) -> CbModel {
    match &mut model {
        CbModel::TfLattice(c) => c.mandatory_terms = None,
        CbModel::AfvPde(c) => c.mandatory_terms = None,
        CbModel::Lsmc(c) => c.mandatory_terms = None,
        CbModel::WillowTree(c) => c.mandatory_terms = None,
        CbModel::Ctmc(c) => c.mandatory_terms = None,
        CbModel::TwoFactor(c) => c.mandatory_terms = None,
        CbModel::Heston(c) => c.mandatory_terms = None,
        CbModel::HwHazardAmc { lsmc, .. } => lsmc.mandatory_terms = None,
        CbModel::SlvLsmc(c) => c.lsmc.mandatory_terms = None,
        CbModel::CoupledClauseAfv(_) => {}
    }
    model
}

pub(crate) fn clause_attribution_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    price: &impl Fn(
        &ResolvedConvertibleBond,
        &ConvertibleMarketSnapshot,
        bool,
    ) -> Result<f64, CbPricingError>,
) -> Result<CbClauseAttributionReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    let resolve_variant =
        |spec: ConvertibleBondSpec| {
            let mut r = resolve_contract(
                spec.validate()?,
                &contract.calendar,
                contract.valuation_date,
                None,
            )?;
            r.state = contract.state.clone();
            let retained = contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .filter_map(|c| c.trigger)
                .map(|rule| (rule, !r.spec.spec.issuer_calls.is_empty()))
                .chain(
                    contract
                        .spec
                        .spec
                        .resets
                        .iter()
                        .filter_map(|c| c.trigger)
                        .map(|rule| (rule, !r.spec.spec.resets.is_empty())),
                )
                .chain(
                    contract
                        .spec
                        .spec
                        .holder_puts
                        .iter()
                        .filter_map(|c| c.trigger)
                        .map(|rule| (rule, !r.spec.spec.holder_puts.is_empty())),
                )
                .collect::<Vec<_>>();
            if !r.state.trigger_counters.is_empty() {
                if retained.len() != r.state.trigger_counters.len() {
                    return Err(CbPricingError::InvalidRequest(
                        "incomplete owning trigger histories in attribution".into(),
                    ));
                }
                r.state.trigger_counters = r
                    .state
                    .trigger_counters
                    .into_iter()
                    .zip(retained)
                    .filter_map(|(counter, (_, keep))| keep.then_some(counter))
                    .collect();
            }
            r.state.soft_call_active &= !r.spec.spec.issuer_calls.is_empty();
            r.state.conditional_put_active &= !r.spec.spec.holder_puts.is_empty();
            r.state.reset_active &= !r.spec.spec.resets.is_empty();
            // Historical principal and coupon amounts are authoritative. Event offsets
            // are not: removed clauses change the newly resolved book's indices.
            for event in &mut r.event_book.events {
                if let Some(original) = contract.events_on(event.date).iter().find(|e| {
                    e.source_id == event.source_id && e.kind.label() == event.kind.label()
                }) {
                    *event = original.clone();
                }
            }
            r.coupons = contract.coupons.clone();
            r.payment_dates = contract.payment_dates.clone();
            r.payment_times = contract.payment_times.clone();
            r.coupon_amounts = contract.coupon_amounts.clone();
            r.outstanding_principal = contract.outstanding_principal.clone();
            r.event_grid.times = contract.event_grid.times.clone();
            r.event_grid.dates = contract.event_grid.dates.clone();
            r.event_indices = r
                .event_grid
                .dates
                .iter()
                .map(|&date| crate::resolve::ResolvedEventIndex {
                    date,
                    start: r.event_book.events.partition_point(|e| e.date < date),
                    end: r.event_book.events.partition_point(|e| e.date <= date),
                })
                .collect();
            r.event_grid.indices = r.event_indices.clone();
            r.conversion_available = r
                .event_grid
                .dates
                .iter()
                .map(|&d| r.conversion_is_available(d))
                .collect();
            Ok::<_, CbPricingError>(r)
        };
    let mut straight = contract.spec.spec.clone();
    straight.issuer_calls.clear();
    straight.holder_puts.clear();
    straight.resets.clear();
    straight.make_whole = None;
    straight.conversion.mandatory_conversion_date = None;
    straight.conversion.suspension_windows = vec![crate::contract::ConversionSuspension {
        start_date: straight.conversion.window_start,
        end_date: straight.conversion.window_end,
    }];
    let straight = resolve_variant(straight)?;
    let mut risk_free = market.clone();
    risk_free.credit_curve = None;
    risk_free.credit_recovery = Some(1.0);
    let risk_free_straight_bond = price(&straight, &risk_free, true)?;
    let credit_risky_bond_floor = price(&straight, market, true)?;
    let total_model_price = price(contract, market, false)?;
    let mut terms = contract.spec.spec.clone();
    terms.resets.clear();
    terms.corporate_actions.retain(|action| {
        !matches!(action,
        crate::contract::CorporateAction::DownwardReset { effective_date, .. }
        if *effective_date > contract.valuation_date)
    });
    let call_price = if contract.spec.spec.resets.is_empty()
        && terms.corporate_actions.len() == contract.spec.spec.corporate_actions.len()
    {
        total_model_price
    } else {
        price(&resolve_variant(terms.clone())?, market, false)?
    };
    terms.issuer_calls.clear();
    let put_price = if contract.spec.spec.issuer_calls.is_empty() {
        call_price
    } else {
        price(&resolve_variant(terms.clone())?, market, false)?
    };
    terms.holder_puts.clear();
    let conversion_price = if contract.spec.spec.holder_puts.is_empty() {
        put_price
    } else {
        price(&resolve_variant(terms)?, market, false)?
    };
    Ok(CbClauseAttributionReport {
        risk_free_straight_bond,
        credit_default_drag: credit_risky_bond_floor - risk_free_straight_bond,
        credit_risky_bond_floor,
        voluntary_conversion_value: conversion_price - credit_risky_bond_floor,
        holder_put_value: put_price - conversion_price,
        issuer_call_drag: call_price - put_price,
        downward_reset_value: total_model_price - call_price,
        total_model_price,
    })
}

/// Decompose horizon theta into calendar decay, curve roll-down, and the
/// discrete event transforms crossed by the valuation window.
pub fn decompose_cb_theta(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ThetaDecompositionReport, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    request.risk.validate()?;
    let horizon_days = request.risk.theta_days;
    let shift_days = horizon_days.round() as i32;
    let shift_years = horizon_days / 365.0;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;

    let mut frozen_shifted_contract =
        shift_contract_with_reference(contract, shift_days, Some(market.effective_spot()), false)?;
    frozen_shifted_contract.state = contract.state.clone();
    let reference_date = market.valuation_date.add_days(shift_days);
    let mut frozen_date_market = market.clone();
    frozen_date_market.valuation_date = reference_date;
    frozen_date_market.discount_curve.reference_date = reference_date;
    if let Some(curve) = frozen_date_market.credit_curve.as_mut() {
        curve.reference_date = reference_date;
    }
    if let Some(surface) = frozen_date_market.equity_surface.as_mut() {
        surface.valuation_date = reference_date;
    }
    frozen_date_market
        .dividends
        .retain(|dividend| dividend.date > reference_date);
    let cal_price = price_without_risk(
        &frozen_shifted_contract,
        &frozen_date_market,
        &no_risk_request,
    )?;
    let pure_calendar_decay_pnl = cal_price - base_model_price;

    let shifted_market = if claims_settled(&frozen_shifted_contract) {
        frozen_date_market.clone()
    } else {
        shift_market(market, shift_days, shift_years)?
    };
    let roll_price =
        price_without_risk(&frozen_shifted_contract, &shifted_market, &no_risk_request)?;
    let curve_rolldown_pnl = roll_price - cal_price;

    let shifted_contract =
        shift_contract_with_reference(contract, shift_days, Some(market.effective_spot()), false)?;
    let shifted_model_price =
        price_without_risk(&shifted_contract, &shifted_market, &no_risk_request)?;
    let discrete_event_crossing_pnl = shifted_model_price - roll_price;
    let mut crossed_event_count = 0usize;
    let mut crossed_coupon_cash = 0.0;
    for event in contract.event_book.events.iter().filter(|event| {
        event.date > contract.valuation_date && event.date <= shifted_contract.valuation_date
    }) {
        crossed_event_count += 1;
        if matches!(event.kind, EventKind::Coupon | EventKind::Redemption) {
            crossed_coupon_cash += event.cash_amount;
        }
    }
    let total_horizon_pnl = shifted_model_price - base_model_price;
    Ok(ThetaDecompositionReport {
        base_model_price,
        shifted_model_price,
        horizon_days,
        total_theta_per_day: total_horizon_pnl / horizon_days,
        total_horizon_pnl,
        pure_calendar_decay_pnl,
        curve_rolldown_pnl,
        discrete_event_crossing_pnl,
        crossed_coupon_cash,
        crossed_event_count,
    })
}

fn validate_xva_spec(spec: &CbXvaCounterpartySpec) -> Result<(), CbPricingError> {
    if !spec.counterparty_hazard_rate.is_finite() || spec.counterparty_hazard_rate < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "counterparty_hazard_rate must be finite and non-negative".into(),
        ));
    }
    if !spec.own_hazard_rate.is_finite() || spec.own_hazard_rate < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "own_hazard_rate must be finite and non-negative".into(),
        ));
    }
    if !spec.counterparty_lgd.is_finite() || !(0.0..=1.0).contains(&spec.counterparty_lgd) {
        return Err(CbPricingError::InvalidRequest(
            "counterparty_lgd must be finite and in [0, 1]".into(),
        ));
    }
    if !spec.own_lgd.is_finite() || !(0.0..=1.0).contains(&spec.own_lgd) {
        return Err(CbPricingError::InvalidRequest(
            "own_lgd must be finite and in [0, 1]".into(),
        ));
    }
    if !spec.funding_spread.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "funding_spread must be finite".into(),
        ));
    }
    if !spec.collateral_threshold.is_finite() || spec.collateral_threshold < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "collateral_threshold must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

fn adapter_pricing_request(engine: &CbEngineKind) -> CbPricingRequest {
    let mut request = CbPricingRequest {
        model: *engine,
        ..CbPricingRequest::default()
    };
    request.risk.include_greeks = false;
    request.diagnostics.include_event_ledger = false;
    request.diagnostics.include_convergence = false;
    request.diagnostics.include_probabilities = true;
    request.diagnostics.include_lattice_summary = false;
    request
}

fn scenario_normal_weights(count: usize) -> (Vec<f64>, Vec<f64>) {
    let mut z = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    let denominator = (count.saturating_sub(1)).max(1) as f64;
    for index in 0..count {
        let value = -3.0 + 6.0 * index as f64 / denominator;
        z.push(value);
        weights.push((-0.5 * value * value).exp());
    }
    let normalizer = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    for weight in &mut weights {
        *weight /= normalizer;
    }
    (z, weights)
}

fn weighted_percentile(values: &[(f64, f64)], percentile: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut cumulative = 0.0;
    for (value, weight) in ordered {
        cumulative += weight;
        if cumulative >= percentile {
            return value;
        }
    }
    values.last().map_or(0.0, |(value, _)| *value)
}

/// Build a deterministic exposure fan and integrate bilateral XVA charges.
pub fn evaluate_cb_xva_exposure_profile(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    xva_spec: &CbXvaCounterpartySpec,
    time_grid_steps: usize,
    spot_scenarios: usize,
) -> Result<CbXvaExposureReport, crate::errors::CcbError> {
    if time_grid_steps < 2 {
        return Err(CbPricingError::InvalidRequest(
            "time_grid_steps must be at least 2".into(),
        ));
    }
    if spot_scenarios < 3 {
        return Err(CbPricingError::InvalidRequest(
            "spot_scenarios must be at least 3".into(),
        ));
    }
    if time_grid_steps > 10_000 || spot_scenarios > 10_000 {
        return Err(CbPricingError::ResourceLimit(
            "XVA exposure fan exceeds the deterministic adapter limit".into(),
        ));
    }
    let scenario_count = spot_scenarios
        .checked_add(1)
        .ok_or_else(|| CbPricingError::ResourceLimit("spot scenario fan is too large".into()))?;
    validate_xva_spec(xva_spec)?;
    let request = adapter_pricing_request(&CbModel::TfLattice(TfLatticeConfig {
        enable_extended_clauses: true,
        future_trigger_mode: crate::state::FutureTriggerMode::ImpliedBarrierApproximation,
        include_convergence: false,
        ..TfLatticeConfig::default()
    }));
    let base_dirty_price = price_without_risk(contract, market, &request)?;
    let base_clean_price =
        base_dirty_price - per_100_to_cash(contract, accrued_interest_per_100(contract));
    let par = contract.spec.spec.face_per_unit.max(1e-12);
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(1.0)
        .max(1.0 / time_grid_steps as f64);
    let sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility.max(0.0));
    let rate = market.instantaneous_rate(0.0, maturity.min(1.0));
    let borrow = market.borrow_rate(0.5 * maturity).unwrap_or(0.0);
    let (z_values, weights) = scenario_normal_weights(scenario_count);
    let mut profile = Vec::with_capacity(time_grid_steps);
    let mut cva = 0.0;
    let mut dva = 0.0;
    let mut fva = 0.0;
    let mut peak_epe: f64 = 0.0;
    let mut peak_pfe: f64 = 0.0;
    let mut time_weighted_epe = 0.0;
    let mut previous_time = 0.0;
    for step_index in 1..=time_grid_steps {
        let time = maturity * step_index as f64 / time_grid_steps as f64;
        let dt = (time - previous_time).max(0.0);
        previous_time = time;
        let shift_days = (time * 365.0).round() as i32;
        let horizon_contract = shift_contract_with_reference(
            contract,
            shift_days,
            Some(market.effective_spot()),
            false,
        )?;
        let settled = claims_settled(&horizon_contract);
        let horizon_market = shift_market(market, shift_days, shift_days as f64 / 365.0)?;
        let exchange_cash = if settled { 0.0 } else { par };
        let mut scenario_values = Vec::with_capacity(z_values.len());
        for (z, weight) in z_values.iter().copied().zip(weights.iter().copied()) {
            let drift = (rate - borrow - 0.5 * sigma * sigma) * time;
            let scenario_spot = (market.spot * (drift + sigma * time.sqrt() * z).exp()).max(1e-8);
            let mut scenario_market = horizon_market.clone();
            scenario_market.spot = scenario_spot;
            if let Some(surface) = scenario_market.equity_surface.as_mut() {
                surface.spot = scenario_spot;
            }
            let value = if settled {
                0.0
            } else {
                price_without_risk(&horizon_contract, &scenario_market, &request)?
            };
            let positive = (value - exchange_cash - xva_spec.collateral_threshold).max(0.0);
            let negative = (exchange_cash - value - xva_spec.collateral_threshold).max(0.0);
            scenario_values.push((value, positive, negative, weight));
        }
        let expected_mark_to_market = scenario_values
            .iter()
            .map(|(value, _, _, weight)| weight * (value - exchange_cash))
            .sum::<f64>();
        let expected_positive_exposure = scenario_values
            .iter()
            .map(|(_, positive, _, weight)| weight * positive)
            .sum::<f64>();
        let expected_negative_exposure = scenario_values
            .iter()
            .map(|(_, _, negative, weight)| weight * negative)
            .sum::<f64>();
        let percentile_values = scenario_values
            .iter()
            .map(|(_, positive, _, weight)| (*positive, *weight))
            .collect::<Vec<_>>();
        let potential_future_exposure_95 = weighted_percentile(&percentile_values, 0.95);
        let discount_factor = market.discount_factor(time);
        let joint_hazard = xva_spec.counterparty_hazard_rate + xva_spec.own_hazard_rate;
        let joint_default_annuity = if joint_hazard == 0.0 {
            dt
        } else {
            (-joint_hazard * (time - dt)).exp() * -(-joint_hazard * dt).exp_m1() / joint_hazard
        };
        cva += xva_spec.counterparty_lgd
            * expected_positive_exposure
            * xva_spec.counterparty_hazard_rate
            * joint_default_annuity
            * discount_factor;
        dva += xva_spec.own_lgd
            * expected_negative_exposure
            * xva_spec.own_hazard_rate
            * joint_default_annuity
            * discount_factor;
        fva += xva_spec.funding_spread
            * (expected_positive_exposure + expected_negative_exposure)
            * dt
            * discount_factor;
        peak_epe = peak_epe.max(expected_positive_exposure);
        peak_pfe = peak_pfe.max(potential_future_exposure_95);
        time_weighted_epe += expected_positive_exposure * dt;
        profile.push(CbXvaExposureStep {
            step_index,
            time_years: time,
            expected_mark_to_market,
            expected_positive_exposure,
            expected_negative_exposure,
            potential_future_exposure_95,
            discount_factor,
        });
    }
    Ok(CbXvaExposureReport {
        base_clean_price,
        base_dirty_price,
        asset_swap_strike_par: par,
        cva,
        dva,
        fva,
        bilateral_xva_total: cva - dva + fva,
        peak_epe,
        peak_pfe_95: peak_pfe,
        time_weighted_epe,
        profile,
    })
}

fn dominant_clause_from_attribution(
    attribution: &CbClauseAttributionReport,
) -> CbClauseDominantDriver {
    let candidates = [
        (
            attribution.risk_free_straight_bond.abs(),
            CbClauseDominantDriver::StraightBond,
        ),
        (
            attribution.credit_default_drag.abs(),
            CbClauseDominantDriver::Credit,
        ),
        (
            attribution.voluntary_conversion_value.abs(),
            CbClauseDominantDriver::Conversion,
        ),
        (
            attribution.holder_put_value.abs(),
            CbClauseDominantDriver::HolderPut,
        ),
        (
            attribution.issuer_call_drag.abs(),
            CbClauseDominantDriver::IssuerCall,
        ),
        (
            attribution.downward_reset_value.abs(),
            CbClauseDominantDriver::DownwardReset,
        ),
    ];
    candidates
        .into_iter()
        .max_by(|left, right| left.0.total_cmp(&right.0))
        .map_or(CbClauseDominantDriver::StraightBond, |(_, driver)| driver)
}

/// Combine numerical risk, clause attribution, safety-zone and optional XVA
/// data into a provider-neutral workstation tile.
pub fn build_cb_workstation_tile_summary(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    engine: &CbEngineKind,
    xva_spec: Option<&CbXvaCounterpartySpec>,
) -> Result<CbWorkstationTileSummary, crate::errors::CcbError> {
    let mut request = adapter_pricing_request(engine);
    request.risk.include_greeks = true;
    let (base_report, extended) = price_and_extended_cb_greeks(contract, market, &request)?;
    let dirty_price = cash_to_per_100(contract, base_report.model_price);
    let clean_price = dirty_price - accrued_interest_per_100(contract);
    let analytics = bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_price,
        None,
        crate::analytics::CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )?;
    let safety = three_line_safety_report(
        contract,
        market,
        dirty_price,
        None,
        crate::analytics::CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )?;
    let attribution = decompose_cb_clause_attribution(contract, market, &request)?;
    let theta = decompose_cb_theta(contract, market, &request)?;
    let cva_charge = if let Some(spec) = xva_spec {
        evaluate_cb_xva_exposure_profile(contract, market, spec, 4, 5)?.cva
    } else {
        0.0
    };
    Ok(CbWorkstationTileSummary {
        bond_id: contract.spec.spec.id.as_str().to_string(),
        clean_price,
        dirty_price,
        parity: base_report.parity,
        bond_floor: cash_to_per_100(contract, base_report.bond_floor),
        conversion_premium_pct: if base_report.parity.abs() > 1e-12 {
            clean_price / base_report.parity - 1.0
        } else {
            0.0
        },
        pure_bond_premium_pct: analytics.pure_bond_premium_rate,
        double_low_score: analytics.double_low,
        three_line_zone: safety.zone,
        dominant_clause: dominant_clause_from_attribution(&attribution),
        delta: extended.base.delta,
        gamma: extended.base.gamma,
        vega: extended.base.vega,
        theta_1d: theta.total_theta_per_day,
        cs01: extended.base.cs01,
        cva_charge,
        capability_exact: base_report.capability == ModelCapability::Exact,
    })
}

pub fn simulate_cb_arbitrage_pnl_attribution(
    spec: &ValidatedConvertibleBondSpec,
    calendar: &ChinaExchangeCalendar,
    initial_market: &ConvertibleMarketSnapshot,
    steps: &[CbArbitrageMarketStep],
    request: &CbPricingRequest,
    config: &CbArbitrageConfig,
) -> Result<CbArbitrageBacktestReport, CbPricingError> {
    if !config.notional_units.is_finite() || config.notional_units <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "arbitrage notional_units must be finite and positive".into(),
        ));
    }
    if !config.funding_rate_annual.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "arbitrage funding_rate_annual must be finite".into(),
        ));
    }
    if steps.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "at least one arbitrage market step is required".into(),
        ));
    }
    let mut pricing_request = *request;
    pricing_request.risk.include_greeks = true;
    let mut prev_date = initial_market.valuation_date;
    let mut prev_market = initial_market.clone();
    if spec
        .spec
        .corporate_actions
        .iter()
        .any(|a| a.date() <= prev_date)
        || spec.spec.issuer_calls.iter().any(|c| c.trigger.is_some())
        || spec.spec.holder_puts.iter().any(|p| p.trigger.is_some())
        || spec.spec.resets.iter().any(|r| r.trigger.is_some())
    {
        return Err(CbPricingError::UnsupportedClause("backtest requires supplied lifecycle history for historical actions or rolling clauses".into()));
    }
    let initial_contract = resolve_contract(spec.clone(), calendar, prev_date, None)?;
    let mut previous_contract = initial_contract.clone();
    let (mut prev_report, mut prev_greeks) =
        price_and_extended_cb_greeks(&initial_contract, &prev_market, &pricing_request)?;
    let mut pnl_steps = Vec::with_capacity(steps.len());
    let mut cumulative_hedged_pnl = 0.0;
    let mut cumulative_cb_price_pnl = 0.0;
    let mut cumulative_short_equity_pnl = 0.0;
    let mut cumulative_carry_net_pnl = 0.0;
    let mut cumulative_gamma_pnl = 0.0;
    let mut cumulative_vega_pnl = 0.0;
    let mut cumulative_credit_omicron_pnl = 0.0;
    let mut cumulative_theta_pnl = 0.0;
    let mut cumulative_unexplained_pnl = 0.0;
    let mut total_days = 0.0;

    for step in steps {
        if step.valuation_date <= prev_date {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage market steps must be strictly increasing".into(),
            ));
        }
        if step.market.valuation_date != step.valuation_date {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage step market date must equal step valuation date".into(),
            ));
        }
        if !step.coupon_cash_per_unit.is_finite() || !step.stock_dividend_per_share.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "arbitrage carry inputs must be finite".into(),
            ));
        }
        let current_contract = shift_contract_with_reference(
            &previous_contract,
            step.valuation_date - prev_date,
            Some(prev_market.effective_spot()),
            true,
        )?;
        previous_contract = current_contract.clone();
        let (current_report, current_greeks) =
            price_and_extended_cb_greeks(&current_contract, &step.market, &pricing_request)?;
        let dt_days = f64::from(step.valuation_date - prev_date);
        let dt_years = dt_days / 365.0;
        let units = config.notional_units;
        let hedge_shares_per_unit = -prev_greeks.base.delta;
        let d_spot = step.market.spot - prev_market.spot;
        let d_vol = step
            .market
            .equity_surface
            .map_or(0.0, |surface| surface.flat_volatility)
            - prev_market
                .equity_surface
                .map_or(0.0, |surface| surface.flat_volatility);
        let d_rate =
            step.market.instantaneous_rate(0.0, 1.0) - prev_market.instantaneous_rate(0.0, 1.0);
        let d_hazard = step.market.hazard_rate(1.0) - prev_market.hazard_rate(1.0);
        let cb_price_pnl = units * (current_report.model_price - prev_report.model_price);
        let short_equity_pnl = units * hedge_shares_per_unit * d_spot;
        let coupon_carry_pnl = units * step.coupon_cash_per_unit;
        let short_dividend_drag_pnl = units * hedge_shares_per_unit * step.stock_dividend_per_share;
        let borrow_rate = prev_market.borrow_rate(0.5).unwrap_or(0.0);
        let short_borrow_cost_pnl =
            -units * hedge_shares_per_unit.abs() * prev_market.spot * borrow_rate * dt_years;
        let net_cash_outlay_per_unit =
            (prev_report.model_price + hedge_shares_per_unit * prev_market.spot).max(0.0);
        let funding_cost_pnl =
            -units * net_cash_outlay_per_unit * config.funding_rate_annual * dt_years;
        let delta_pnl = units * prev_greeks.base.delta * d_spot;
        let gamma_pnl = units * 0.5 * prev_greeks.base.gamma * d_spot * d_spot;
        let vega_pnl = units * prev_greeks.base.vega * d_vol;
        let rate_dv01_pnl = units * prev_greeks.base.rho * d_rate;
        let credit_omicron_pnl = units * prev_greeks.omicron_credit * d_hazard;
        let theta_pnl = units * prev_greeks.base.theta * dt_days;
        let unexplained_residual_pnl = cb_price_pnl
            - (delta_pnl + gamma_pnl + vega_pnl + rate_dv01_pnl + credit_omicron_pnl + theta_pnl);
        let total_hedged_pnl = cb_price_pnl
            + short_equity_pnl
            + coupon_carry_pnl
            + short_dividend_drag_pnl
            + short_borrow_cost_pnl
            + funding_cost_pnl;
        let pnl = CbArbitrageStepPnl {
            date: step.valuation_date,
            hedge_shares_per_unit,
            cb_price_pnl,
            short_equity_pnl,
            coupon_carry_pnl,
            short_dividend_drag_pnl,
            short_borrow_cost_pnl,
            funding_cost_pnl,
            delta_pnl,
            gamma_pnl,
            vega_pnl,
            rate_dv01_pnl,
            credit_omicron_pnl,
            theta_pnl,
            unexplained_residual_pnl,
            total_hedged_pnl,
        };
        cumulative_hedged_pnl += pnl.total_hedged_pnl;
        cumulative_cb_price_pnl += pnl.cb_price_pnl;
        cumulative_short_equity_pnl += pnl.short_equity_pnl;
        cumulative_carry_net_pnl += pnl.coupon_carry_pnl
            + pnl.short_dividend_drag_pnl
            + pnl.short_borrow_cost_pnl
            + pnl.funding_cost_pnl;
        cumulative_gamma_pnl += pnl.gamma_pnl;
        cumulative_vega_pnl += pnl.vega_pnl;
        cumulative_credit_omicron_pnl += pnl.credit_omicron_pnl;
        cumulative_theta_pnl += pnl.theta_pnl;
        cumulative_unexplained_pnl += pnl.unexplained_residual_pnl;
        total_days += dt_days;
        pnl_steps.push(pnl);
        prev_date = step.valuation_date;
        prev_market = step.market.clone();
        prev_report = current_report;
        prev_greeks = current_greeks;
    }
    let annualized_pnl_volatility = if pnl_steps.len() < 2 || total_days <= 0.0 {
        0.0
    } else {
        let mean = pnl_steps
            .iter()
            .map(|step| step.total_hedged_pnl)
            .sum::<f64>()
            / pnl_steps.len() as f64;
        let variance = pnl_steps
            .iter()
            .map(|step| (step.total_hedged_pnl - mean).powi(2))
            .sum::<f64>()
            / (pnl_steps.len() - 1) as f64;
        (variance.max(0.0) * 365.0 / (total_days / pnl_steps.len() as f64)).sqrt()
    };
    Ok(CbArbitrageBacktestReport {
        steps: pnl_steps,
        cumulative_hedged_pnl,
        cumulative_cb_price_pnl,
        cumulative_short_equity_pnl,
        cumulative_carry_net_pnl,
        cumulative_gamma_pnl,
        cumulative_vega_pnl,
        cumulative_credit_omicron_pnl,
        cumulative_theta_pnl,
        cumulative_unexplained_pnl,
        annualized_pnl_volatility,
    })
}

pub fn convertible_break_even_metrics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_cb_price: f64,
    annual_stock_dividend_per_share: f64,
    delta: f64,
) -> Result<ConvertibleBreakEvenMetrics, CbPricingError> {
    if !dirty_cb_price.is_finite()
        || dirty_cb_price <= 0.0
        || !annual_stock_dividend_per_share.is_finite()
        || annual_stock_dividend_per_share < 0.0
        || !delta.is_finite()
        || !contract.spec.spec.face_per_unit.is_finite()
        || contract.spec.spec.face_per_unit <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "break-even inputs must be finite and in domain".into(),
        ));
    }
    let face = contract.spec.spec.face_per_unit.max(1e-12);
    let parity = contract.state.conversion_ratio * market.effective_spot() / face * 100.0;
    let dirty_price_per_100 = cash_to_per_100(contract, dirty_cb_price);
    let conversion_premium_per_100 = dirty_price_per_100 - parity;
    let conversion_premium_rate = if parity > 0.0 {
        conversion_premium_per_100 / parity
    } else {
        0.0
    };
    let annual_coupon_100 = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon)
                && event.date <= contract.valuation_date.add_days(365)
        })
        .map(|event| event.cash_amount * 100.0 / face)
        .sum::<f64>();
    let current_yield_cb = annual_coupon_100 / dirty_price_per_100;
    let dividend_yield_stock = if market.spot > 0.0 {
        annual_stock_dividend_per_share / market.spot
    } else {
        0.0
    };
    let yield_advantage = current_yield_cb - dividend_yield_stock;
    let stock_income_per_100 =
        contract.state.conversion_ratio * annual_stock_dividend_per_share * 100.0 / face;
    let dollar_income_advantage_per_100 = annual_coupon_100 - stock_income_per_100;
    let simple_break_even_years = if conversion_premium_per_100 <= 0.0 {
        Some(0.0)
    } else if dollar_income_advantage_per_100 > 0.0 {
        Some(conversion_premium_per_100 / dollar_income_advantage_per_100)
    } else {
        None
    };
    let rate = market
        .discount_factor(1.0)
        .max(1e-12)
        .ln()
        .mul_add(-1.0, 0.0);
    let discounted_break_even_years = if conversion_premium_per_100 <= 0.0 {
        Some(0.0)
    } else if dollar_income_advantage_per_100 <= 0.0 {
        None
    } else if rate.abs() < 1e-12 {
        simple_break_even_years
    } else if conversion_premium_per_100 * rate >= dollar_income_advantage_per_100 {
        None
    } else {
        Some(
            -(1.0 - conversion_premium_per_100 * rate / dollar_income_advantage_per_100).ln()
                / rate,
        )
    };
    Ok(ConvertibleBreakEvenMetrics {
        parity,
        conversion_premium_per_100,
        conversion_premium_rate,
        current_yield_cb,
        dividend_yield_stock,
        yield_advantage,
        dollar_income_advantage_per_100,
        simple_break_even_years,
        discounted_break_even_years,
        delta_hedge_shares_per_100: delta * 100.0 / face,
    })
}

/// Position-level inputs used by the constrained stock and index hedge
/// optimizer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioPositionSpec {
    pub id: String,
    pub units: f64,
    pub unit_dirty_price: f64,
    pub underlying_spot: f64,
    pub unit_share_delta: f64,
    pub unit_share_gamma: f64,
    pub unit_vega: f64,
    pub unit_dv01: f64,
    pub unit_cs01: f64,
    pub unit_theta_1d: f64,
    pub equity_beta: f64,
    pub idiosyncratic_vol: f64,
    pub max_shortable_shares: f64,
}

/// Executed stock-hedge quantities and the residual position left for an index
/// futures hedge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioPositionHedge {
    pub id: String,
    pub target_hedge_shares: f64,
    pub executed_short_shares: f64,
    pub unhedged_cash_delta: f64,
    pub unhedged_beta_adjusted_cash_delta: f64,
}

/// Aggregated portfolio risk and constrained hedge report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioRiskAndHedgeReport {
    pub portfolio_market_value: f64,
    pub gross_cash_delta: f64,
    pub gross_beta_adjusted_cash_delta: f64,
    pub net_cash_delta_after_stock_hedge: f64,
    pub residual_index_hedge_notional: f64,
    pub residual_index_contracts: f64,
    pub portfolio_cash_gamma_1pct: f64,
    pub portfolio_vega_1vol_pt: f64,
    pub portfolio_dv01_1bp: f64,
    pub portfolio_cs01_1bp: f64,
    pub portfolio_theta_1d: f64,
    pub unhedged_1d_var_99: f64,
    pub hedged_1d_var_99: f64,
    pub position_hedges: Vec<CbPortfolioPositionHedge>,
}

/// Aggregate convertible-bond sensitivities and solve the borrow-constrained
/// stock plus index-futures hedge in one deterministic pass.
pub fn evaluate_cb_portfolio_risk_and_hedge(
    positions: &[CbPortfolioPositionSpec],
    index_level: f64,
    index_contract_multiplier: f64,
    index_annual_vol: f64,
) -> Result<CbPortfolioRiskAndHedgeReport, CbPricingError> {
    if positions.is_empty()
        || !index_level.is_finite()
        || index_level <= 0.0
        || !index_contract_multiplier.is_finite()
        || index_contract_multiplier <= 0.0
        || !index_annual_vol.is_finite()
        || index_annual_vol < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "portfolio hedge inputs are outside their finite domain".into(),
        ));
    }
    for position in positions {
        let values = [
            position.units,
            position.unit_dirty_price,
            position.underlying_spot,
            position.unit_share_delta,
            position.unit_share_gamma,
            position.unit_vega,
            position.unit_dv01,
            position.unit_cs01,
            position.unit_theta_1d,
            position.equity_beta,
            position.idiosyncratic_vol,
            position.max_shortable_shares,
        ];
        if values.iter().any(|value| !value.is_finite())
            || position.units < 0.0
            || position.unit_dirty_price <= 0.0
            || position.underlying_spot <= 0.0
            || position.idiosyncratic_vol < 0.0
            || position.max_shortable_shares < 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "portfolio position fields are outside their finite domain".into(),
            ));
        }
    }

    let dt = 1.0 / 252.0;
    let z_99 = 2.326_347_874_040_840_8_f64;
    let mut portfolio_market_value = 0.0;
    let mut gross_cash_delta = 0.0;
    let mut gross_beta_adjusted_cash_delta = 0.0;
    let mut net_cash_delta_after_stock_hedge = 0.0;
    let mut residual_index_hedge_notional = 0.0;
    let mut portfolio_cash_gamma_1pct = 0.0;
    let mut portfolio_vega_1vol_pt = 0.0;
    let mut portfolio_dv01_1bp = 0.0;
    let mut portfolio_cs01_1bp = 0.0;
    let mut portfolio_theta_1d = 0.0;
    let mut unhedged_var_variance = 0.0;
    let mut hedged_var_variance = 0.0;
    let mut position_hedges = Vec::with_capacity(positions.len());

    for position in positions {
        let gross_pos_cash_delta =
            position.units * position.unit_share_delta * position.underlying_spot;
        let target_hedge_shares = (position.units * position.unit_share_delta).max(0.0);
        let executed_short_shares = target_hedge_shares.min(position.max_shortable_shares);
        let unhedged_cash_delta =
            gross_pos_cash_delta - executed_short_shares * position.underlying_spot;
        let unhedged_beta_adjusted_cash_delta = unhedged_cash_delta * position.equity_beta;

        portfolio_market_value += position.units * position.unit_dirty_price;
        gross_cash_delta += gross_pos_cash_delta;
        gross_beta_adjusted_cash_delta += gross_pos_cash_delta * position.equity_beta;
        net_cash_delta_after_stock_hedge += unhedged_cash_delta;
        residual_index_hedge_notional -= unhedged_beta_adjusted_cash_delta;
        portfolio_cash_gamma_1pct += 0.5
            * position.units
            * position.unit_share_gamma
            * (0.01 * position.underlying_spot).powi(2);
        portfolio_vega_1vol_pt += position.units * position.unit_vega * 0.01;
        portfolio_dv01_1bp += position.units * position.unit_dv01;
        portfolio_cs01_1bp += position.units * position.unit_cs01;
        portfolio_theta_1d += position.units * position.unit_theta_1d;
        unhedged_var_variance += (gross_pos_cash_delta * position.idiosyncratic_vol).powi(2) * dt;
        hedged_var_variance += (unhedged_cash_delta * position.idiosyncratic_vol).powi(2) * dt;
        position_hedges.push(CbPortfolioPositionHedge {
            id: position.id.clone(),
            target_hedge_shares,
            executed_short_shares,
            unhedged_cash_delta,
            unhedged_beta_adjusted_cash_delta,
        });
    }

    let residual_index_contracts =
        -residual_index_hedge_notional / (index_level * index_contract_multiplier);
    let index_variance = (gross_beta_adjusted_cash_delta * index_annual_vol).powi(2) * dt;
    unhedged_var_variance += index_variance;
    let unhedged_1d_var_99 = z_99 * unhedged_var_variance.max(0.0).sqrt();
    let hedged_1d_var_99 = z_99 * hedged_var_variance.max(0.0).sqrt();
    let report = CbPortfolioRiskAndHedgeReport {
        portfolio_market_value,
        gross_cash_delta,
        gross_beta_adjusted_cash_delta,
        net_cash_delta_after_stock_hedge,
        residual_index_hedge_notional,
        residual_index_contracts,
        portfolio_cash_gamma_1pct,
        portfolio_vega_1vol_pt,
        portfolio_dv01_1bp,
        portfolio_cs01_1bp,
        portfolio_theta_1d,
        unhedged_1d_var_99,
        hedged_1d_var_99,
        position_hedges,
    };
    if [
        report.portfolio_market_value,
        report.gross_cash_delta,
        report.gross_beta_adjusted_cash_delta,
        report.net_cash_delta_after_stock_hedge,
        report.residual_index_hedge_notional,
        report.residual_index_contracts,
        report.portfolio_cash_gamma_1pct,
        report.portfolio_vega_1vol_pt,
        report.portfolio_dv01_1bp,
        report.portfolio_cs01_1bp,
        report.portfolio_theta_1d,
        report.unhedged_1d_var_99,
        report.hedged_1d_var_99,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Capital-structure hedge equations solved for stock and CDS protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapitalStructureHedgeMode {
    DeltaAndCs01Neutral,
    DeltaAndJumpToDefaultNeutral,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureArbSpec {
    pub cb_notional_units: f64,
    pub cds_running_spread_bps: f64,
    /// CDS risky annuity per unit spread (not per basis point).
    pub cds_risky_pv01: f64,
    pub cds_recovery_rate: f64,
    pub equity_credit_elasticity: f64,
    pub funding_rate_annual: f64,
    pub mode: CapitalStructureHedgeMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureArbReport {
    pub cb_dirty_price: f64,
    pub cb_spot_delta_per_unit: f64,
    /// CB dV/dh, where h is the hazard rate.
    pub cb_credit_cs01_per_unit: f64,
    pub cb_total_equity_delta_per_unit: f64,
    pub cb_jump_to_default_loss_per_unit: f64,
    pub short_equity_shares: f64,
    pub cds_protection_notional: f64,
    pub residual_spot_delta: f64,
    /// Residual credit Jacobian dPnL/dh after CDS protection.
    pub residual_credit_cs01: f64,
    pub residual_jump_to_default: f64,
    pub annualized_net_carry_pnl: f64,
    pub annualized_gamma_breakeven_move: f64,
}

/// Solve the two capital-structure hedge equations for a convertible position.
pub fn evaluate_capital_structure_arbitrage_hedge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    arb_spec: &CapitalStructureArbSpec,
) -> Result<CapitalStructureArbReport, CbPricingError> {
    let finite = [
        arb_spec.cb_notional_units,
        arb_spec.cds_running_spread_bps,
        arb_spec.cds_risky_pv01,
        arb_spec.cds_recovery_rate,
        arb_spec.equity_credit_elasticity,
        arb_spec.funding_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || arb_spec.cb_notional_units <= 0.0
        || arb_spec.cds_running_spread_bps <= 0.0
        || arb_spec.cds_risky_pv01 <= 0.0
        || !(0.0..1.0).contains(&arb_spec.cds_recovery_rate)
        || arb_spec.equity_credit_elasticity < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "capital-structure hedge inputs are outside their finite domain".into(),
        ));
    }

    let mut request_with_greeks = *request;
    request_with_greeks.risk.include_greeks = true;
    let (base_report, extended) =
        price_and_extended_cb_greeks(contract, market, &request_with_greeks)?;
    let cb_dirty_price = base_report.model_price;
    let cb_spot_delta_per_unit = extended.base.delta;
    let cb_credit_cs01_per_unit = extended.base.cs01;
    let spot = market.effective_spot();
    if !spot.is_finite() || spot <= 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective spot must be finite and positive".into(),
        )));
    }
    let spread_bps = arb_spec.cds_running_spread_bps;
    let cds_loss_given_default = 1.0 - arb_spec.cds_recovery_rate;
    // `cs01` is dV/dh, while equity-credit elasticity is quoted in bps per
    // share.  Convert the quoted spread slope to a hazard slope with
    // ds/dh = (1-R) and 1 bp = 1e-4 before applying the CB sensitivity.
    let spread_sensitivity_bps = -arb_spec.equity_credit_elasticity * spread_bps / spot;
    let hazard_sensitivity = spread_sensitivity_bps * 1e-4 / cds_loss_given_default;
    let cb_total_equity_delta_per_unit =
        cb_spot_delta_per_unit + cb_credit_cs01_per_unit * hazard_sensitivity;
    let recovery_cb = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 0.95);
    let equity_loss = contract
        .spec
        .spec
        .default_terms
        .equity_loss
        .clamp(0.01, 1.0);
    let cb_jump_to_default_loss_per_unit =
        recovery_cb * contract.state.outstanding_principal - cb_dirty_price;
    let units = arb_spec.cb_notional_units;
    let (short_equity_shares, cds_protection_notional) = match arb_spec.mode {
        CapitalStructureHedgeMode::DeltaAndCs01Neutral => {
            // A one-unit hazard move implies a quoted spread move of
            // (1-R), so the CDS value Jacobian is A * (1-R).
            let cds = (-units * cb_credit_cs01_per_unit)
                / (cds_loss_given_default * arb_spec.cds_risky_pv01);
            (units * cb_spot_delta_per_unit, cds)
        }
        CapitalStructureHedgeMode::DeltaAndJumpToDefaultNeutral => {
            let e = equity_loss * spot;
            let alpha = 1e-4 * arb_spec.cds_risky_pv01 * spread_sensitivity_bps;
            let denominator = cds_loss_given_default + e * alpha;
            if denominator.abs() <= 1e-10 * (cds_loss_given_default.abs() + (e * alpha).abs()) {
                return Err(CbPricingError::Solver(
                    "singular delta/default hedge system".into(),
                ));
            }
            let cds = -units
                * (cb_jump_to_default_loss_per_unit + e * cb_total_equity_delta_per_unit)
                / denominator;
            let shares = units * cb_total_equity_delta_per_unit + alpha * cds;
            (shares, cds)
        }
    };

    let residual_credit_cs01 = units * cb_credit_cs01_per_unit
        + cds_loss_given_default * arb_spec.cds_risky_pv01 * cds_protection_notional;
    let cds_spot_delta =
        1e-4 * arb_spec.cds_risky_pv01 * cds_protection_notional * spread_sensitivity_bps;
    let residual_spot_delta =
        units * cb_total_equity_delta_per_unit - short_equity_shares + cds_spot_delta;
    let residual_jump_to_default = units * cb_jump_to_default_loss_per_unit
        + short_equity_shares * equity_loss * spot
        + cds_loss_given_default * cds_protection_notional;

    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(1.0)
        .max(1e-12);
    let coupon_carry = contract
        .event_book
        .events
        .iter()
        .filter(|event| matches!(event.kind, EventKind::Coupon) && event.cash_amount.is_finite())
        .map(|event| event.cash_amount.max(0.0))
        .sum::<f64>()
        / maturity;
    let borrow_rate = market.borrow_rate(1.0).unwrap_or(0.0).max(0.0);
    let dividend_per_year = market
        .dividends
        .iter()
        .filter(|dividend| dividend.date > contract.valuation_date)
        .map(|dividend| dividend.amount.max(0.0))
        .sum::<f64>()
        / maturity;
    let equity_carry_rate = borrow_rate + dividend_per_year / spot;
    let annualized_net_carry_pnl = units * coupon_carry
        - units * cb_dirty_price * arb_spec.funding_rate_annual
        - short_equity_shares * spot * equity_carry_rate
        - cds_protection_notional * spread_bps * 1e-4;
    let gamma = extended.base.gamma.max(1e-12);
    let annualized_gamma_breakeven_move =
        (2.0 * (-annualized_net_carry_pnl).max(0.0) / (units * gamma)).sqrt();
    let outputs = [
        cb_dirty_price,
        cb_spot_delta_per_unit,
        cb_credit_cs01_per_unit,
        cb_total_equity_delta_per_unit,
        cb_jump_to_default_loss_per_unit,
        short_equity_shares,
        cds_protection_notional,
        residual_spot_delta,
        residual_credit_cs01,
        residual_jump_to_default,
        annualized_net_carry_pnl,
        annualized_gamma_breakeven_move,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(CapitalStructureArbReport {
        cb_dirty_price,
        cb_spot_delta_per_unit,
        cb_credit_cs01_per_unit,
        cb_total_equity_delta_per_unit,
        cb_jump_to_default_loss_per_unit,
        short_equity_shares,
        cds_protection_notional,
        residual_spot_delta,
        residual_credit_cs01,
        residual_jump_to_default,
        annualized_net_carry_pnl,
        annualized_gamma_breakeven_move,
    })
}
