use super::engine_dispatch::{
    RollMode, bump_borrow, bump_credit, credit_sensitivity, dispatch_cb_model, lifecycle_cutoff,
    no_risk_request, price_without_risk, roll_lifecycle, set_spot, share_factor, shift_market,
    try_price_cb,
};
use super::types_and_surrogate::{
    BucketedCreditRiskReport, CbArbitrageBacktestReport, CbArbitrageConfig, CbArbitrageMarketStep,
    CbArbitrageStepPnl, CbClauseAttributionReport, CbClauseDominantDriver, CbEngineKind, CbModel,
    CbPricingRequest, CbScenarioCell, CbScenarioMatrixReport, CbWorkstationTileSummary,
    CbXvaCounterpartySpec, CbXvaExposureReport, CbXvaExposureStep, ConvertibleBondReport,
    ConvertibleBreakEvenMetrics, ExtendedCbGreeks, Greeks, ModelCapability,
    ThetaDecompositionReport, cash_to_per_100,
};
use crate::analytics::{parity_per_100, yield_and_safety};
use crate::calendar::ChinaExchangeCalendar;
use crate::contract::{ConvertibleBondSpec, CorporateAction, ValidatedConvertibleBondSpec};
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::{EventKind, ExerciseScheduleKind, ResolvedEventBook};
use crate::lattice::TfLatticeConfig;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ResolvedConvertibleBond, resolve_contract};
use ql_ad::ScaledJetCoeff;
use serde::{Deserialize, Serialize};

fn recovery_sensitivity(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    credit_bump: f64,
) -> Result<f64, CbPricingError> {
    let center = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let bump = credit_bump.min(0.25);
    let up = (center + bump).min(1.);
    let down = (center - bump).max(0.);
    let mut bumped = market.clone();
    let mut at = |recovery| {
        bumped.credit_recovery = Some(recovery);
        price_without_risk(contract, &bumped, request)
    };
    let upsilon_recovery = (at(up)? - at(down)?) / (up - down);
    upsilon_recovery
        .is_finite()
        .then_some(upsilon_recovery)
        .ok_or(CbPricingError::NonFiniteResult)
}

fn price_with_omicron(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<(ConvertibleBondReport, f64), CbPricingError> {
    request.risk.validate()?;
    let mut base_request = *request;
    base_request.risk.include_greeks = true;
    let base_report = try_price_cb(contract, market, &base_request)?;
    // Both sensitivities use the same signed unit-hazard bump except at the
    // extended report's minimum bump size.
    let credit_bump = request.risk.credit_bump.max(1e-8);
    let omicron_credit = if contract.closed_lifecycle() || credit_bump == request.risk.credit_bump {
        base_report.greeks.cs01
    } else {
        let no_risk = no_risk_request(request);
        credit_sensitivity(market, credit_bump, None, |m| {
            price_without_risk(contract, m, &no_risk)
        })?
    };
    Ok((base_report, omicron_credit))
}

fn price_and_extended_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<(ConvertibleBondReport, ExtendedCbGreeks), CbPricingError> {
    let (base_report, omicron_credit) = price_with_omicron(contract, market, request)?;
    if contract.closed_lifecycle() {
        let base = base_report.greeks.clone();
        return Ok((
            base_report,
            ExtendedCbGreeks {
                base,
                ..Default::default()
            },
        ));
    }
    let no_risk_request = no_risk_request(request);
    let upsilon_recovery = recovery_sensitivity(
        contract,
        market,
        &no_risk_request,
        request.risk.credit_bump.max(1e-8),
    )?;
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
    let strike = contract.state.conversion_price;
    let bump = strike * request.risk.spot_bump;
    let (lo, hi) = (strike - bump, strike + bump);
    if !(lo > 0. && lo < strike && strike < hi && hi.is_finite()) {
        return Err(CbPricingError::InvalidRequest(
            "conversion price bump has no finite positive span".into(),
        ));
    }
    let price_at = |shifted| {
        let mut bumped = contract.clone();
        bumped.state.conversion_price = shifted;
        bumped.state.conversion_ratio *= strike / shifted;
        price_without_risk(&bumped, market, &no_risk_request)
    };
    let chi_conversion_price = (price_at(hi)? - price_at(lo)?) / (hi - lo);
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let parity_delta = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        market
            .cross_currency
            .map_or(1.0, |fx| fx.parity_fx_multiplier()),
    );
    let credit_adjusted_delta =
        base_report.greeks.delta * market.survival_probability(maturity.max(0.0));
    if ![
        parity_delta,
        credit_adjusted_delta,
        omicron_credit,
        upsilon_recovery,
        phi_dividend_borrow,
        chi_conversion_price,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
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
    let count = spot_shocks_relative
        .len()
        .checked_mul(credit_spread_shocks_bps.len())
        .ok_or_else(|| {
            CbPricingError::ResourceLimit("scenario matrix dimensions overflow".into())
        })?;
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(count)
        .map_err(|_| CbPricingError::ResourceLimit("scenario matrix allocation".into()))?;
    for &spot_shock_relative in spot_shocks_relative {
        for &credit_spread_shock_bps in credit_spread_shocks_bps {
            let shocked_spot = market.spot * (1.0 + spot_shock_relative);
            let mut shocked_market = market.with_parallel_vol_shift(vol_shock_abs)?;
            set_spot(&mut shocked_market, shocked_spot);
            let credit_bump = credit_spread_shock_bps * 1e-4;
            shocked_market = bump_credit(&shocked_market, credit_bump);
            let report = try_price_cb(contract, &shocked_market, &scenario_request)?;
            let unhedged_pnl = report.model_price - base_model_price;
            let delta_hedged_pnl = unhedged_pnl - base_delta * (shocked_spot - market.spot);
            if !unhedged_pnl.is_finite() || !delta_hedged_pnl.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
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
    super::engine_dispatch::validate_price_inputs(contract, market, request)?;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;
    let bump = request.risk.credit_bump.abs().max(1e-8);
    let pillar_times = market
        .credit_curve
        .as_ref()
        .map_or_else(Vec::new, |curve| curve.pillar_times.clone());
    if contract.closed_lifecycle() {
        return Ok(BucketedCreditRiskReport {
            base_model_price,
            key_rate_cs01: vec![0.; pillar_times.len()],
            pillar_times,
            sum_key_rate_cs01: 0.,
            parallel_cs01: 0.,
            recovery_upsilon: 0.,
        });
    }
    let per_bp = |pillar| {
        credit_sensitivity(market, bump, pillar, |m| {
            price_without_risk(contract, m, &no_risk_request)
        })
        .map(|slope| slope * 1e-4)
    };
    let key_rate_cs01 = (0..pillar_times.len())
        .map(|i| per_bp(Some(i)))
        .collect::<Result<Vec<_>, _>>()?;
    let sum_key_rate_cs01 = key_rate_cs01.iter().sum::<f64>();
    if !sum_key_rate_cs01.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(BucketedCreditRiskReport {
        base_model_price,
        pillar_times,
        sum_key_rate_cs01,
        key_rate_cs01,
        parallel_cs01: per_bp(None)?,
        recovery_upsilon: recovery_sensitivity(contract, market, &no_risk_request, bump)?,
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
    contract.validate_market_identity(market)?;
    if contract.closed_lifecycle() {
        let total_model_price = price(contract, market, false)?;
        return Ok(CbClauseAttributionReport {
            total_model_price,
            ..Default::default()
        });
    }
    let resolve_variant = |spec: ConvertibleBondSpec| {
        // Strip only the excluded rights. Preserve historical cash, fixings,
        // settlement dates, the chosen priority and the original time grid.
        let mut r = contract.clone();
        r.spec = spec.validate()?;
        let terms = &r.spec.spec;
        let calls = !terms.issuer_calls.is_empty();
        let puts = !terms.holder_puts.is_empty();
        let resets = !terms.resets.is_empty();
        if !r.state.trigger_counters.is_empty() {
            let base = &contract.spec.spec;
            let mut retained = base
                .issuer_calls
                .iter()
                .filter_map(|c| c.trigger.map(|_| calls))
                .chain(base.resets.iter().filter_map(|c| c.trigger.map(|_| resets)))
                .chain(
                    base.holder_puts
                        .iter()
                        .filter_map(|c| c.trigger.map(|_| puts)),
                );
            let mut missing = false;
            r.state.trigger_counters.retain(|_| {
                retained.next().unwrap_or_else(|| {
                    missing = true;
                    false
                })
            });
            if missing || retained.next().is_some() {
                return Err(CbPricingError::InvalidRequest(
                    "incomplete owning trigger histories in attribution".into(),
                ));
            }
        }
        r.state.soft_call_active &= calls;
        r.state.conditional_put_active &= puts;
        r.state.reset_active &= resets;
        r.exercise_schedules.retain(|schedule| match schedule.kind {
            ExerciseScheduleKind::IssuerCall => calls,
            ExerciseScheduleKind::HolderPut => puts,
        });
        r.event_book.events.retain(|e| match &e.kind {
            EventKind::IssuerCall { .. } => calls,
            EventKind::HolderPut { .. } => puts,
            EventKind::Reset { .. } => resets,
            EventKind::MakeWhole => terms.make_whole.is_some(),
            EventKind::MandatoryConversion => terms.conversion.mandatory_conversion_date.is_some(),
            EventKind::CorporateAction(a @ CorporateAction::DownwardReset { .. }) => {
                terms.corporate_actions.contains(a)
            }
            _ => true,
        });
        r.event_book =
            ResolvedEventBook::from_ordered(r.event_book.events, r.event_book.conflict_policy)?;
        r.state.event_version = r.event_book.version.clone();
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
    super::engine_dispatch::validate_price_inputs(contract, market, request)?;
    let horizon_days = request.risk.theta_days;
    let shift_days = horizon_days.round() as i32;
    let no_risk_request = no_risk_request(request);
    let base_model_price = price_without_risk(contract, market, &no_risk_request)?;

    let roll = roll_lifecycle(
        contract,
        shift_days,
        Some(market.effective_spot()),
        RollMode::Projected,
    )?;
    let mut horizon = roll.contract;
    let (cal_price, roll_price, shifted_model_price) = if horizon.closed_lifecycle() {
        (0.0, 0.0, 0.0)
    } else {
        let mut shifted_market = shift_market(contract, market, shift_days)?;
        let shifted = price_without_risk(&horizon, &shifted_market, &no_risk_request)?;
        // Freeze the opening state only for the two attribution prices.
        horizon.state = contract.state.clone();
        set_spot(&mut shifted_market, market.spot);
        let rolled = price_without_risk(&horizon, &shifted_market, &no_risk_request)?;
        let reference_date = horizon.valuation_date;
        let mut frozen = market.clone();
        frozen.valuation_date = reference_date;
        frozen.discount_curve.reference_date = reference_date;
        if let Some(curve) = frozen.credit_curve.as_mut() {
            curve.reference_date = reference_date;
        }
        if let Some(surface) = frozen.equity_surface.as_mut() {
            surface.valuation_date = reference_date;
        }
        frozen.dividends.retain(|d| d.date > reference_date);
        let calendar = price_without_risk(&horizon, &frozen, &no_risk_request)?;
        (calendar, rolled, shifted)
    };
    let pure_calendar_decay_pnl = cal_price - base_model_price;
    let curve_rolldown_pnl = roll_price - cal_price;
    let discrete_event_crossing_pnl = shifted_model_price - roll_price;
    let crossed_event_count = horizon
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date && event.date <= horizon.valuation_date
        })
        .count();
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
        crossed_coupon_cash: roll.paid_cash,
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

fn weighted_percentile(values: &mut [(f64, f64)], percentile: f64) -> f64 {
    values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut cumulative = 0.0;
    for &(value, weight) in values.iter() {
        cumulative += weight;
        if cumulative >= percentile {
            return value;
        }
    }
    values.last().map_or(0.0, |(value, _)| *value)
}

/// Build a deterministic exposure fan and integrate bilateral XVA charges.
/// The par exchange follows the remaining principal. Exposure uses the
/// ex-claim balance at each right endpoint through the last resolved date.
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
    validate_xva_spec(xva_spec)?;
    let joint_hazard = xva_spec.counterparty_hazard_rate + xva_spec.own_hazard_rate;
    if !joint_hazard.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    market.validate_for_pricing()?;
    contract.validate_market_identity(market)?;
    let config = TfLatticeConfig {
        enable_extended_clauses: true,
        future_trigger_mode: crate::state::FutureTriggerMode::ImpliedBarrierApproximation,
        include_convergence: false,
        ..TfLatticeConfig::default()
    };
    let request = adapter_pricing_request(&CbModel::TfLattice(config));
    let base_dirty_price = price_without_risk(contract, market, &request)?;
    let base_clean_price = base_dirty_price - contract.accrued_cash();
    let settled_at_open = lifecycle_cutoff(contract, contract.valuation_date)
        .is_some_and(|event| event.date == contract.valuation_date);
    let par = contract.state.outstanding_principal;
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let days = contract
        .event_grid
        .dates
        .last()
        .map_or(0, |date| i64::from(*date - contract.valuation_date));
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let sigma = market.effective_volatility(base_sigma);
    let (z_values, weights) = scenario_normal_weights(spot_scenarios + 1);
    let mut percentile_values = Vec::with_capacity(z_values.len());
    let mut profile = Vec::with_capacity(time_grid_steps);
    let mut cva = 0.0;
    let mut dva = 0.0;
    let mut fva = 0.0;
    let mut peak_epe: f64 = 0.0;
    let mut peak_pfe: f64 = 0.0;
    let mut time_weighted_epe = 0.0;
    let mut previous_time = 0.0;
    for step_index in 1..=time_grid_steps {
        let time = maturity * (step_index as f64 / time_grid_steps as f64);
        let dt = (time - previous_time).max(0.0);
        previous_time = time;
        // Settle only elapsed calendar days. Carry the remaining fraction
        // into the same lattice that prices whole-day horizons.
        let ticks = days * step_index as i64;
        let shift_days = (ticks / time_grid_steps as i64) as i32;
        let start_time = (ticks % time_grid_steps as i64) as f64 / (365. * time_grid_steps as f64);
        let horizon_contract = roll_lifecycle(
            contract,
            shift_days,
            Some(market.effective_spot()),
            RollMode::Projected,
        )?
        .contract;
        let mut expected_mark_to_market = 0.0;
        let mut expected_positive_exposure = 0.0;
        let mut expected_negative_exposure = 0.0;
        percentile_values.clear();
        if !settled_at_open && !horizon_contract.closed_lifecycle() {
            let exchange_cash = horizon_contract.state.outstanding_principal;
            let mut scenario_market = shift_market(contract, market, shift_days)?;
            let spot = scenario_market.spot;
            let rate = market.instantaneous_rate(0.0, time);
            let borrow = market.average_carry_drain(time, rate, base_sigma)?;
            let drift = (rate - borrow - 0.5 * sigma * sigma) * time;
            let diffusion = sigma * time.sqrt();
            for (&z, &weight) in z_values.iter().zip(&weights) {
                let scenario_spot = spot * (drift + diffusion * z).exp();
                if !scenario_spot.is_finite() || scenario_spot <= 0. {
                    return Err(CbPricingError::NonFiniteResult);
                }
                set_spot(&mut scenario_market, scenario_spot);
                let price = crate::lattice::price_tf_lattice_from(
                    &horizon_contract,
                    &scenario_market,
                    &config,
                    &request.diagnostics,
                    start_time,
                )?;
                let mtm = price.total_price - exchange_cash;
                let positive = (mtm - xva_spec.collateral_threshold).max(0.0);
                let negative = (-mtm - xva_spec.collateral_threshold).max(0.0);
                expected_mark_to_market += weight * mtm;
                expected_positive_exposure += weight * positive;
                expected_negative_exposure += weight * negative;
                percentile_values.push((positive, weight));
            }
        }
        let potential_future_exposure_95 = weighted_percentile(&mut percentile_values, 0.95);
        let discount_factor = market.discount_factor(time);
        let joint_default_annuity = if joint_hazard == 0.0 {
            dt
        } else {
            (-joint_hazard * (time - dt)).exp() * -(-joint_hazard * dt).exp_m1() / joint_hazard
        };
        cva += xva_spec.counterparty_lgd
            * expected_positive_exposure
            * (xva_spec.counterparty_hazard_rate * joint_default_annuity)
            * discount_factor;
        dva += xva_spec.own_lgd
            * expected_negative_exposure
            * (xva_spec.own_hazard_rate * joint_default_annuity)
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
    let bilateral_xva_total = cva - dva + fva;
    if ![
        base_clean_price,
        par,
        bilateral_xva_total,
        peak_epe,
        peak_pfe,
        time_weighted_epe,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(CbXvaExposureReport {
        base_clean_price,
        base_dirty_price,
        asset_swap_strike_par: par,
        cva,
        dva,
        fva,
        bilateral_xva_total,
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
    let (analytics, safety) = yield_and_safety(
        contract,
        market,
        dirty_price,
        None,
        crate::analytics::CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )?;
    let clean_price = analytics.clean_price;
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

fn annual_stock_borrow(
    market: &ConvertibleMarketSnapshot,
    short_shares: f64,
    years: f64,
) -> Result<f64, CbPricingError> {
    if short_shares <= 0. {
        return Ok(0.);
    }
    let rate = market.average_borrow_rate(0., years);
    if !rate.is_finite() {
        return Err(CbMarketError::InvalidMarketInput(
            "stock borrow outside the hedge interval".into(),
        )
        .into());
    }
    Ok(short_shares * market.spot * rate)
}

/// Mark a long CB position and reset the stock hedge at each supplied close.
/// Contractual amortization, redemption and default recovery settle in the
/// interval ending at that close. The caller supplies realized coupon and
/// dividend cash. A settled bond has zero remaining price and hedge.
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
    let mut prev_date = initial_market.valuation_date;
    let mut prev_market = initial_market;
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
    let mut contract = resolve_contract(spec.clone(), calendar, prev_date, None)?;
    let mark = |c: &ResolvedConvertibleBond, market: &ConvertibleMarketSnapshot| {
        let (report, omicron) = price_with_omicron(c, market, request)?;
        Ok::<_, CbPricingError>((
            report.model_price,
            Greeks {
                cs01: omicron,
                ..report.greeks
            },
        ))
    };
    let (mut prev_price, mut prev_greeks) = mark(&contract, prev_market)?;
    let mut pnl_moments = ql_math::sample_moments::MonteCarloMoments::default();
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
        let days = step
            .valuation_date
            .days()
            .checked_sub(prev_date.days())
            .ok_or_else(|| {
                CbPricingError::InvalidRequest("hedge interval exceeds date range".into())
            })?;
        let shares = share_factor(&contract, prev_date, step.valuation_date)?;
        let roll = roll_lifecycle(
            &contract,
            days,
            Some(prev_market.effective_spot()),
            RollMode::Hedge,
        )?;
        contract = roll.contract;
        let (current_price, current_greeks) = mark(&contract, &step.market)?;
        let dt_days = f64::from(days);
        let dt_years = dt_days / 365.0;
        let units = config.notional_units;
        let hedge_shares_per_unit = -prev_greeks.delta;
        let d_spot = step.market.spot * shares - prev_market.spot;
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
        let cb_price_pnl = units * (current_price - prev_price);
        let short_equity_pnl = units * hedge_shares_per_unit * d_spot;
        let coupon_carry_pnl = units * (step.coupon_cash_per_unit + roll.paid_cash);
        let short_dividend_drag_pnl = units * hedge_shares_per_unit * step.stock_dividend_per_share;
        let short_borrow_cost_pnl =
            -units * annual_stock_borrow(prev_market, -hedge_shares_per_unit, dt_years)? * dt_years;
        let net_cash_outlay_per_unit =
            (prev_price + hedge_shares_per_unit * prev_market.spot).max(0.0);
        let funding_cost_pnl =
            -units * net_cash_outlay_per_unit * config.funding_rate_annual * dt_years;
        let delta_pnl = units * prev_greeks.delta * d_spot;
        let gamma_pnl = units * 0.5 * prev_greeks.gamma * d_spot * d_spot;
        let vega_pnl = units * prev_greeks.vega * d_vol;
        let rate_dv01_pnl = units * prev_greeks.rho * d_rate;
        let credit_omicron_pnl = units * prev_greeks.cs01 * d_hazard;
        let theta_pnl = units * prev_greeks.theta * dt_days;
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
        pnl_moments
            .push(total_hedged_pnl)
            .map_err(|_| CbPricingError::NonFiniteResult)?;
        pnl_steps.push(pnl);
        prev_date = step.valuation_date;
        prev_market = &step.market;
        prev_price = current_price;
        prev_greeks = current_greeks;
    }
    let annualized_pnl_volatility = if pnl_steps.len() < 2 {
        0.0
    } else {
        let (_, standard_error) = pnl_moments
            .estimate()
            .map_err(|_| CbPricingError::NonFiniteResult)?;
        standard_error * (pnl_steps.len() as f64 * (365. / total_days).sqrt())
    };
    if ![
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
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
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
    contract.validate_market_identity(market)?;
    market.validate_for_pricing()?;
    let parity = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        market.effective_spot(),
    );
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
        .map(|event| cash_to_per_100(contract, event.cash_amount))
        .sum::<f64>();
    let current_yield_cb = annual_coupon_100 / dirty_price_per_100;
    let dividend_yield_stock = annual_stock_dividend_per_share / market.spot;
    let yield_advantage = current_yield_cb - dividend_yield_stock;
    let stock_income_per_100 = parity * dividend_yield_stock;
    let dollar_income_advantage_per_100 = annual_coupon_100 - stock_income_per_100;
    let simple_break_even_years = if conversion_premium_per_100 <= 0.0 {
        Some(0.0)
    } else if dollar_income_advantage_per_100 > 0.0 {
        Some(conversion_premium_per_100 / dollar_income_advantage_per_100)
    } else {
        None
    };
    let rate = -market.discount_factor(1.0).max(1e-12).ln();
    let discounted_break_even_years = simple_break_even_years.and_then(|years| {
        if years == 0.0 || rate.abs() < 1e-12 {
            Some(years)
        } else if rate * years >= 1.0 {
            None
        } else {
            Some(-(-rate * years).ln_1p() / rate)
        }
    });
    let delta_hedge_shares_per_100 = cash_to_per_100(contract, delta);
    if ![
        parity,
        conversion_premium_per_100,
        conversion_premium_rate,
        current_yield_cb,
        dividend_yield_stock,
        yield_advantage,
        dollar_income_advantage_per_100,
        delta_hedge_shares_per_100,
    ]
    .into_iter()
    .chain(simple_break_even_years)
    .chain(discounted_break_even_years)
    .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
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
        delta_hedge_shares_per_100,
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
    /// Number of index contracts to sell. A negative value represents a purchase.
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

    let annual_to_daily = 252_f64.sqrt().recip();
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
    let mut unhedged_vol = 0.0_f64;
    let mut hedged_vol = 0.0_f64;
    let mut position_hedges = Vec::with_capacity(positions.len());

    for position in positions {
        let shares = position.units * position.unit_share_delta;
        let gross_pos_cash_delta = shares * position.underlying_spot;
        let target_hedge_shares = shares.max(0.);
        let executed_short_shares = target_hedge_shares.min(position.max_shortable_shares);
        let unhedged_cash_delta = (shares - executed_short_shares) * position.underlying_spot;
        let unhedged_beta_adjusted_cash_delta = unhedged_cash_delta * position.equity_beta;

        portfolio_market_value += position.units * position.unit_dirty_price;
        gross_cash_delta += gross_pos_cash_delta;
        gross_beta_adjusted_cash_delta += gross_pos_cash_delta * position.equity_beta;
        net_cash_delta_after_stock_hedge += unhedged_cash_delta;
        residual_index_hedge_notional -= unhedged_beta_adjusted_cash_delta;
        let move_1pct = 0.01 * position.underlying_spot;
        portfolio_cash_gamma_1pct += (ScaledJetCoeff::from_f64(0.5)
            * position.units
            * position.unit_share_gamma
            * move_1pct
            * move_1pct)
            .to_f64();
        portfolio_vega_1vol_pt += position.units * position.unit_vega * 0.01;
        portfolio_dv01_1bp += position.units * position.unit_dv01;
        portfolio_cs01_1bp += position.units * position.unit_cs01;
        portfolio_theta_1d += position.units * position.unit_theta_1d;
        let daily_vol = position.idiosyncratic_vol * annual_to_daily;
        unhedged_vol = unhedged_vol.hypot(gross_pos_cash_delta * daily_vol);
        hedged_vol = hedged_vol.hypot(unhedged_cash_delta * daily_vol);
        position_hedges.push(CbPortfolioPositionHedge {
            id: position.id.clone(),
            target_hedge_shares,
            executed_short_shares,
            unhedged_cash_delta,
            unhedged_beta_adjusted_cash_delta,
        });
    }

    let residual_index_contracts = (ScaledJetCoeff::from_f64(-residual_index_hedge_notional)
        / index_level
        / index_contract_multiplier)
        .to_f64();
    let index_vol = gross_beta_adjusted_cash_delta * (index_annual_vol * annual_to_daily);
    let unhedged_1d_var_99 = z_99 * unhedged_vol.hypot(index_vol);
    let hedged_1d_var_99 = z_99 * hedged_vol;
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
    /// Signed jump P&L, equal to recovered principal less the dirty price.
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
    let base_report = try_price_cb(contract, market, &request_with_greeks)?;
    let cb_dirty_price = base_report.model_price;
    let cb_spot_delta_per_unit = base_report.greeks.delta;
    let cb_credit_cs01_per_unit = base_report.greeks.cs01;
    // The bump derivative already includes the parity FX multiplier.
    let spot = market.spot;
    let spread_bps = arb_spec.cds_running_spread_bps;
    let cds_loss_given_default = 1.0 - arb_spec.cds_recovery_rate;
    // `cs01` is dV/dh, while equity-credit elasticity is quoted in bps per
    // share.  Convert the quoted spread slope to a hazard slope with
    // ds/dh = (1-R) and 1 bp = 1e-4 before applying the CB sensitivity.
    let spread_sensitivity_bps = -arb_spec.equity_credit_elasticity * spread_bps / spot;
    let hazard_sensitivity = spread_sensitivity_bps * 1e-4 / cds_loss_given_default;
    let cb_total_equity_delta_per_unit =
        cb_spot_delta_per_unit + cb_credit_cs01_per_unit * hazard_sensitivity;
    let recovery_cb = contract.effective_recovery_rate(market);
    let equity_loss = contract.spec.spec.default_terms.equity_loss;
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

    let end = contract
        .event_grid
        .dates
        .last()
        .copied()
        .unwrap_or(contract.valuation_date);
    let maturity = f64::from(end - contract.valuation_date) / 365.;
    let (coupon_carry, dividend_per_year) = if maturity > 0. {
        let coupons = contract
            .event_book
            .events
            .iter()
            .filter(|e| {
                matches!(e.kind, EventKind::Coupon)
                    && e.date > contract.valuation_date
                    && e.date <= end
            })
            .map(|e| e.cash_amount)
            .sum::<f64>();
        let dividends = market
            .dividends
            .iter()
            .filter(|d| d.date > contract.valuation_date && d.date <= end)
            .map(|d| d.amount)
            .sum::<f64>();
        (coupons / maturity, dividends / maturity)
    } else {
        (0., 0.)
    };
    let borrow_cost = annual_stock_borrow(market, short_equity_shares, maturity)?;
    let annualized_net_carry_pnl = units * coupon_carry
        - units * cb_dirty_price * arb_spec.funding_rate_annual
        - borrow_cost
        - short_equity_shares * dividend_per_year
        - cds_protection_notional * spread_bps * 1e-4;
    let gamma = base_report.greeks.gamma.max(1e-12);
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
