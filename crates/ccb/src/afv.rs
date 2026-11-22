pub(crate) mod ift;

use crate::contract::{
    CorporateAction, DefaultResolutionPolicy, DilutionTerms, InstrumentClass,
    MandatoryConversionTerms, TriggerRule,
};
use crate::diagnostics::{
    ActionTraceSummary, BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport,
    DiagnosticsRequest, ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::lsmc::{CbPriceReport, ExerciseSummary};
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ResolvedConvertibleBond, adjusted_equity_terms, call_cash_component, conversion_terms_at,
    corporate_action_spot, default_settlement, diluted_conversion_ratio,
    effective_call_ceiling_with_notice, effective_put_floor_with_notice, exercise_priority,
    exercise_winner, put_cash_component, put_notice_days_on, put_trigger_is_active,
    trigger_event_probability_for_event,
};
use crate::state::{FutureTriggerMode, TriggerStateSpace};
use ql_ad::Real;
use ql_time::Date;
use serde::{Deserialize, Serialize};

/// Configuration for the correlated equity/short-rate convertible engine.
///
/// The rate dimension is intentionally small and odd-sized so the centre
/// slice is an unambiguous zero-rate-deviation reference to the one-factor
/// engine.  Optional clause terms mirror the existing deterministic engines;
/// callers that do not supply them retain the ordinary contract semantics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TwoFactorCbConfig {
    pub spot_nodes: usize,
    pub rate_states: usize,
    pub time_steps: usize,
    pub rate_mean_reversion: f64,
    pub rate_volatility: f64,
    pub equity_rate_correlation: f64,
    pub credit_rate_beta: f64,
    pub equity_credit_correlation: f64,
    pub jdcev: Option<JdcevParams>,
    pub use_volatility_smile: bool,
    pub dilution: Option<DilutionTerms>,
    pub mandatory_terms: Option<MandatoryConversionTerms>,
}

impl Default for TwoFactorCbConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 61,
            rate_states: 5,
            time_steps: 60,
            rate_mean_reversion: 0.15,
            rate_volatility: 0.0080,
            equity_rate_correlation: -0.20,
            credit_rate_beta: 0.0,
            equity_credit_correlation: -0.35,
            jdcev: None,
            use_volatility_smile: false,
            dilution: None,
            mandatory_terms: None,
        }
    }
}

/// Result returned by the correlated engine and its one-factor controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoFactorCbResult {
    pub report: CbPriceReport,
    pub baseline_1d_clean_price: f64,
    pub stochastic_rate_credit_adjustment: f64,
    pub rate_volatility_dv01: f64,
    pub correlation_sensitivity: f64,
    pub rate_grid_min: f64,
    pub rate_grid_max: f64,
}

pub(crate) fn validate_two_factor_config(config: &TwoFactorCbConfig) -> Result<(), CbPricingError> {
    if config.spot_nodes < 15 {
        return Err(CbPricingError::InvalidRequest(
            "two-factor spot_nodes must be at least 15".into(),
        ));
    }
    if config.rate_states < 3 || config.rate_states % 2 == 0 {
        return Err(CbPricingError::InvalidRequest(
            "two-factor rate_states must be odd and at least 3".into(),
        ));
    }
    if config.time_steps < 8 {
        return Err(CbPricingError::InvalidRequest(
            "two-factor time_steps must be at least 8".into(),
        ));
    }
    let working_cells = (config.spot_nodes | 1)
        .saturating_mul(config.time_steps)
        .saturating_mul(config.rate_states);
    if working_cells > 4_000_000 || config.rate_states > 4_097 {
        return Err(CbPricingError::ResourceLimit(
            "two-factor grid exceeds the deterministic resource limit".into(),
        ));
    }
    if !config.rate_mean_reversion.is_finite() || config.rate_mean_reversion <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "rate_mean_reversion must be finite and positive".into(),
        ));
    }
    if !config.rate_volatility.is_finite() || config.rate_volatility < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "rate_volatility must be finite and non-negative".into(),
        ));
    }
    for (name, value) in [
        ("equity_rate_correlation", config.equity_rate_correlation),
        (
            "equity_credit_correlation",
            config.equity_credit_correlation,
        ),
    ] {
        if !value.is_finite() || !(-0.99..0.99).contains(&value) {
            return Err(CbPricingError::InvalidRequest(format!(
                "{name} must be finite and strictly inside (-0.99, 0.99)"
            )));
        }
    }
    if !config.credit_rate_beta.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "credit_rate_beta must be finite".into(),
        ));
    }
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
    }
    if let Some(params) = config.jdcev.as_ref() {
        params.validate().map_err(CbPricingError::Market)?;
    }
    Ok(())
}

fn two_factor_rate_grid(config: &TwoFactorCbConfig) -> Vec<f64> {
    let y_max = if config.rate_volatility > 0.0 {
        (3.0 * config.rate_volatility
            / (2.0 * config.rate_mean_reversion)
                .sqrt()
                .max(f64::MIN_POSITIVE))
        .max(1e-4)
    } else {
        1e-4
    };
    let denominator = (config.rate_states - 1) as f64;
    (0..config.rate_states)
        .map(|index| -y_max + 2.0 * y_max * index as f64 / denominator)
        .collect()
}

/// Build the finite-difference birth/death generator for the OU rate factor.
/// The matrix is represented by its three diagonals, which is the form used
/// by the implicit slice solve and avoids introducing an unordered container.
fn two_factor_rate_generator(
    config: &TwoFactorCbConfig,
    grid: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = grid.len();
    let mut lower = vec![0.0; n];
    let mut diagonal = vec![0.0; n];
    let mut upper = vec![0.0; n];
    if n < 2 || config.rate_volatility <= 0.0 {
        return (lower, diagonal, upper);
    }
    let dy = (grid[1] - grid[0]).abs().max(1e-12);
    let diffusion = 0.5 * config.rate_volatility * config.rate_volatility / (dy * dy);
    for (index, y) in grid.iter().copied().enumerate() {
        let drift = -config.rate_mean_reversion * y;
        // The one-sided drift rates are expressed per grid spacing.  Using
        // `2 * dy` here would halve the OU drift and is inconsistent with
        // the upwind discretisation used by the spot operator.
        let up_drift = (drift / dy).max(0.0);
        let down_drift = (-drift / dy).max(0.0);
        if index > 0 {
            lower[index] = diffusion + down_drift;
        }
        if index + 1 < n {
            upper[index] = diffusion + up_drift;
        }
        diagonal[index] = -(lower[index] + upper[index]);
    }
    // A reflecting boundary keeps every row conservative.
    if n >= 2 {
        diagonal[0] = -upper[0];
        diagonal[n - 1] = -lower[n - 1];
    }
    (lower, diagonal, upper)
}

fn implicit_rate_slice_solve(
    values: &[f64],
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
    dt: f64,
) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    let first_diagonal = (1.0 - dt * diagonal[0]).max(1e-12);
    c_prime[0] = if n > 1 {
        -dt * upper[0] / first_diagonal
    } else {
        0.0
    };
    d_prime[0] = values[0] / first_diagonal;
    for index in 1..n {
        let denominator =
            (1.0 - dt * diagonal[index] + dt * lower[index] * c_prime[index - 1]).max(1e-12);
        c_prime[index] = if index + 1 < n {
            -dt * upper[index] / denominator
        } else {
            0.0
        };
        d_prime[index] = (values[index] + dt * lower[index] * d_prime[index - 1]) / denominator;
    }
    let mut result = vec![0.0; n];
    result[n - 1] = d_prime[n - 1];
    for index in (0..n - 1).rev() {
        result[index] = d_prime[index] - c_prime[index] * result[index + 1];
    }
    result
}

fn fitted_rate_shifts(
    market: &ConvertibleMarketSnapshot,
    times: &[f64],
    grid: &[f64],
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
) -> Result<Vec<f64>, CbPricingError> {
    let n = grid.len();
    let mut state_prices = vec![0.0; n];
    state_prices[n / 2] = 1.0;
    let mut transpose_lower = vec![0.0; n];
    let mut transpose_upper = vec![0.0; n];
    transpose_lower[1..].copy_from_slice(&upper[..n - 1]);
    transpose_upper[..n - 1].copy_from_slice(&lower[1..]);
    let mut shifts = Vec::with_capacity(times.len() - 1);
    for interval in times.windows(2) {
        let dt = interval[1] - interval[0];
        for (price, x) in state_prices.iter_mut().zip(grid) {
            *price *= (-x * dt).exp();
        }
        state_prices = implicit_rate_slice_solve(
            &state_prices,
            &transpose_lower,
            diagonal,
            &transpose_upper,
            dt,
        );
        let mass = state_prices.iter().sum::<f64>();
        let discount = market.discount_factor(interval[1]);
        if !mass.is_finite() || mass <= 0.0 || !discount.is_finite() || discount <= 0.0 {
            return Err(CbPricingError::Solver(
                "invalid state prices or discount factors in rate fit".into(),
            ));
        }
        shifts.push((mass.ln() - discount.ln()) / dt);
        for price in &mut state_prices {
            *price *= discount / mass;
        }
    }
    Ok(shifts)
}

fn two_factor_max_trigger_states(config: &TwoFactorCbConfig) -> usize {
    config
        .spot_nodes
        .saturating_mul(config.time_steps)
        .min(4_096)
}

#[allow(clippy::too_many_arguments)]
fn apply_two_factor_event_projection(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TwoFactorCbConfig,
    grid: &[f64],
    x_nodes: &[f64],
    spots: &[f64],
    values: &mut [Vec<f64>],
    bond_values: &mut [Vec<f64>],
    date: Option<Date>,
    conversion_date: Date,
    conversion_available: bool,
    base_hazard: f64,
    rf: f64,
    borrow: f64,
    base_sigma: f64,
    slice_sigmas: Option<&[f64]>,
    terminal: bool,
    trigger_mode: FutureTriggerMode,
) -> Result<(), CbPricingError> {
    crate::resolve::validate_clause_owners(contract)?;
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let date_events = date.map_or(&[][..], |event_date| contract.events_on(event_date));
    let coupon = crate::resolve::common_due_cash(contract, date_events);
    let mandatory = date_events
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
    let has_exercise_event = date_events.iter().any(|event| event.kind.is_exercise());
    let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
    let terms_before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
    let ratio_after = terms_after.1;
    let diluted_ratio_after = diluted(ratio_after);
    let ratio_before = terms_before.1;
    let current_conversion_price_after = terms_after.0;
    let current_conversion_price_before = terms_before.0;
    let conversion_ratio = diluted_ratio_after;
    let carry_rate_for_slice = |rf_slice: f64| rf_slice - borrow;
    for (r, (values_r, bond_r)) in values.iter_mut().zip(bond_values.iter_mut()).enumerate() {
        let rf_slice = rf + grid[r];
        let base_sigma = slice_sigmas.map_or(base_sigma, |sigmas| sigmas[r]);
        let carry_rate = carry_rate_for_slice(rf_slice);
        for i in 0..spots.len() {
            let spot_i = if terminal {
                terminal_spot(contract, market, date, spots[i])
            } else {
                spots[i]
            };
            let sigma_i = if config.use_volatility_smile && market.equity_smile.is_some() {
                market.local_smile_volatility(spot_i, base_sigma)
            } else {
                base_sigma
            };
            let local_sigma = config
                .jdcev
                .map_or(sigma_i, |params| params.local_volatility(spot_i, sigma_i));
            let local_hazard_i = config.jdcev.map_or(base_hazard, |params| {
                params.local_hazard(spot_i, base_hazard)
            });
            let hazard_i = (local_hazard_i
                * (-config.equity_credit_correlation
                    * local_sigma
                    * 0.25
                    * x_nodes[i].clamp(-2.0, 2.0))
                .exp()
                + config.credit_rate_beta * grid[r])
                .max(0.0);
            let exercise_winner = if has_exercise_event {
                date.and_then(|event_date| {
                    exercise_winner(
                        contract,
                        event_date,
                        spot_i,
                        current_conversion_price_after,
                        trigger_mode,
                    )
                })
            } else {
                None
            };
            if let Some(event) = date_events
                .iter()
                .find(|e| matches!(e.kind, EventKind::Default))
            {
                let cash = default_settlement(contract, event.date, event.cash_amount);
                values_r[i] = cash;
                bond_r[i] = cash;
                continue;
            }
            let mut value = values_r[i] - if terminal { coupon } else { 0.0 };
            let mut bond = bond_r[i] - if terminal { coupon } else { 0.0 };
            for event in date_events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {
                        if !terminal && !crate::resolve::is_common_due_cash(contract, event) {
                            value += event.cash_amount;
                            bond += event.cash_amount;
                        }
                    }
                    EventKind::IssuerCall {
                        price,
                        notice_days,
                        trigger,
                        ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted_ratio_after,
                            spot_i,
                            rf_slice,
                            borrow,
                            hazard_i,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spot_i,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            trigger_mode,
                            two_factor_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            let called_bond = call_cash_component(
                                value,
                                bond,
                                conversion_available,
                                diluted_ratio_after * spot_i,
                                *price,
                                *notice_days,
                                effective_call,
                            );
                            bond = activation * called_bond + (1.0 - activation) * bond;
                            value = activation * smooth_min(value, effective_call, 1e-5)
                                + (1.0 - activation) * value;
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice =
                            date.map_or(0, |event_date| put_notice_days_on(contract, event_date));
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf_slice, hazard_i);
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spot_i,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            trigger_mode,
                            two_factor_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            bond = activation * put_cash_component(value, bond, effective_put)
                                + (1.0 - activation) * bond;
                            value = activation * smooth_max(value, effective_put, 1e-5)
                                + (1.0 - activation) * value;
                        }
                    }
                    EventKind::Default => {
                        let recovery_cash =
                            default_settlement(contract, event.date, event.cash_amount);
                        value = recovery_cash;
                        bond = recovery_cash;
                    }
                    EventKind::Dividend | EventKind::CorporateAction(_) => {}
                    EventKind::Reset { price, trigger, .. } => {
                        if conversion_available && *price > 0.0 {
                            let activation = trigger_event_probability_for_event(
                                trigger.as_ref(),
                                event,
                                contract,
                                event.date,
                                spot_i,
                                current_conversion_price_before,
                                carry_rate,
                                local_sigma,
                                trigger_mode,
                                two_factor_max_trigger_states(config),
                            )?;
                            if activation > 0.0 {
                                let transformed = diluted(
                                    ratio_before * (current_conversion_price_before / *price),
                                ) * spot_i;
                                if transformed > value {
                                    let reset_val = smooth_max(value, transformed, 1e-5);
                                    value = activation * reset_val + (1.0 - activation) * value;
                                    bond *= 1.0 - activation;
                                }
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let remaining_years = date.map_or(0.0, |event_date| {
                            ((contract.spec.spec.maturity_date - event_date) as f64 / 365.0)
                                .max(0.0)
                        });
                        let additional_ratio = match contract.spec.spec.make_whole.as_ref() {
                            Some(rule) => rule.additional_ratio(remaining_years)?,
                            None => 0.0,
                        };
                        let transformed = diluted(ratio_after + additional_ratio) * spot_i
                            + event.cash_amount.max(0.0);
                        if conversion_available && transformed > value {
                            value = smooth_max(value, transformed, 1e-5);
                            bond = 0.0;
                        }
                    }
                    EventKind::MandatoryConversion => {
                        let settlement_spot = spot_i;
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted_ratio_after * settlement_spot,
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    settlement_spot,
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                }
            }
            if !terminal && !mandatory && config.mandatory_terms.is_none() && conversion_available {
                let conversion = conversion_ratio * spot_i;
                let pre_obstacle = value;
                value = smooth_max(value, conversion, 1e-5);
                if conversion > pre_obstacle {
                    bond = 0.0;
                }
            }
            values_r[i] = (value + coupon).max(0.0);
            bond_r[i] = (bond + coupon).clamp(0.0, values_r[i]);
        }
    }
    Ok(())
}

/// ADI core for the correlated equity/short-rate model.  The zero-coupling
/// control is deliberately delegated to the event-aware one-factor solver so
/// that the centre slice is bit-for-bit identical to the documented baseline;
/// every non-degenerate configuration is advanced on the full two-dimensional
/// grid below.
fn two_factor_core_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TwoFactorCbConfig,
) -> Result<(CbPriceReport, f64, f64), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    if let Some(fx) = market.cross_currency {
        fx.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    if contract.spec.spec.has_floating_coupon() {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE floating coupons require a dedicated fixing backend".into(),
        ));
    }
    if !matches!(
        contract.spec.spec.instrument_class,
        InstrumentClass::PublicOffering
            | InstrumentClass::Exchangeable
            | InstrumentClass::PrivatePlacement
            | InstrumentClass::SecuredOrGuaranteed
            | InstrumentClass::MandatoryConversion
    ) {
        return Err(CbPricingError::UnsupportedInstrumentClass(format!(
            "{:?}",
            contract.spec.spec.instrument_class
        )));
    }
    let grid = two_factor_rate_grid(config);
    let (rate_lower, rate_diagonal, rate_upper) = two_factor_rate_generator(config, &grid);
    let m = config.spot_nodes.max(15) | 1;
    let nr = config.rate_states;
    let nt = config.time_steps.max(8);
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?;
    if !market.spot.is_finite() || market.spot <= 0.0 || !base_sigma.is_finite() || base_sigma < 0.0
    {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "spot and equity volatility must be finite and in domain".into(),
            ),
        ));
    }
    let (effective_spot, sigma) = if market.cross_currency.is_some() {
        (
            market.effective_spot(),
            market.effective_volatility(base_sigma),
        )
    } else {
        (market.spot, base_sigma)
    };
    let dx = 4.0 / (m - 1) as f64;
    let dy = (grid[1] - grid[0]).abs().max(1e-12);
    let x_nodes = (0..m).map(|i| -2.0 + i as f64 * dx).collect::<Vec<_>>();
    let spots = x_nodes
        .iter()
        .map(|x| effective_spot * x.exp())
        .collect::<Vec<_>>();
    let principal_schedule = IntervalPrincipal::new(contract)?;
    let times = pde_time_grid(contract, market, maturity, nt)?;
    if m.checked_mul(nr)
        .and_then(|n| n.checked_mul(times.len().saturating_sub(1)))
        .is_none_or(|n| n > 4_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "event-enriched equity/rate grid exceeds resource bound".into(),
        ));
    }
    let dt_values = times
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect::<Vec<_>>();
    if dt_values.is_empty() {
        return Err(CbPricingError::Solver("empty two-factor time grid".into()));
    }
    let shifts = fitted_rate_shifts(
        market,
        &times,
        &grid,
        &rate_lower,
        &rate_diagonal,
        &rate_upper,
    )?;
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_cash = terminal_date
        .map(|date| {
            let cash: f64 = contract
                .events_on(date)
                .iter()
                .filter_map(|event| match event.kind {
                    EventKind::Coupon | EventKind::Redemption => Some(event.cash_amount),
                    _ => None,
                })
                .sum();
            if cash > 0.0 {
                cash
            } else {
                contract.state.outstanding_principal
            }
        })
        .unwrap_or(contract.state.outstanding_principal);
    let explicit_mandatory_conversion = terminal_date.is_some_and(|date| {
        contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion))
    });
    let mandatory_conversion = explicit_mandatory_conversion || config.mandatory_terms.is_some();
    let terminal_conversion_allowed = terminal_date
        .is_some_and(|date| contract.conversion_is_available(date))
        || mandatory_conversion;
    let terminal_base_ratio = conversion_terms_at(contract, terminal_date, true).1;
    let terminal_ratio = diluted(terminal_base_ratio);
    let terminal_coupon = terminal_date
        .map(|date| {
            contract
                .events_on(date)
                .iter()
                .filter_map(|event| {
                    crate::resolve::is_common_due_cash(contract, event).then_some(event.cash_amount)
                })
                .sum::<f64>()
        })
        .unwrap_or(0.0);
    let mut values = vec![vec![0.0; m]; nr];
    let mut bond_values = vec![vec![0.0; m]; nr];
    for r in 0..nr {
        for i in 0..m {
            let spot = terminal_spot(contract, market, terminal_date, spots[i]);
            values[r][i] = if let Some(terms) = config.mandatory_terms.as_ref() {
                terminal_coupon
                    + terms.mandatory_payoff(
                        contract.state.outstanding_principal,
                        terminal_base_ratio,
                        spot,
                        config.dilution.as_ref(),
                    )
            } else {
                let conversion = if terminal_conversion_allowed {
                    terminal_ratio * spot
                } else {
                    f64::NEG_INFINITY
                };
                conversion.max(terminal_cash - terminal_coupon) + terminal_coupon
            };
            bond_values[r][i] = if config.mandatory_terms.is_some()
                || (terminal_conversion_allowed
                    && terminal_ratio * spot > terminal_cash - terminal_coupon)
            {
                terminal_coupon
            } else {
                terminal_cash
            };
        }
    }
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = if let Some(terms) = market.cross_currency {
        market.borrow_rate(maturity).unwrap_or(0.0)
            + terms.effective_carry_adjustment(terminal_rf, base_sigma)
    } else {
        market.borrow_rate(maturity).unwrap_or(0.0)
    };
    {
        apply_two_factor_event_projection(
            contract,
            market,
            config,
            &grid,
            &x_nodes,
            &spots,
            &mut values,
            &mut bond_values,
            terminal_date,
            numerical_date(contract, maturity),
            contract.conversion_is_available(conversion_eligibility_date(contract, maturity)),
            market.hazard_rate(maturity).max(0.0),
            terminal_rf,
            terminal_borrow,
            base_sigma,
            None,
            true,
            FutureTriggerMode::ImpliedBarrierApproximation,
        )?;
    }

    let mut next_values = vec![vec![0.0; m]; nr];
    let mut next_bonds = vec![vec![0.0; m]; nr];
    let mut tri_l = vec![0.0; m];
    let mut tri_d = vec![0.0; m];
    let mut tri_u = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut scratch_c = vec![0.0; m];
    let mut scratch_d = vec![0.0; m];
    let mut jump_values = vec![0.0; m];
    let mut jump_bonds = vec![0.0; m];
    let mut spot_result = vec![0.0; m];
    let mut bond_result = vec![0.0; m];
    let mid = m / 2;
    let inv_dx = 1.0 / dx;
    let inv_2dx = 0.5 * inv_dx;
    let inv_dx2 = inv_dx * inv_dx;
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let recovery_base = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (recovery_base + 0.25 * (1.0 - recovery_base)).clamp(0.0, 1.0)
    } else {
        recovery_base
    };
    for step in (0..times.len() - 1).rev() {
        let dt = dt_values[step];
        let left_time = times[step];
        let right_time = times[step + 1];
        let rf = market.instantaneous_rate(left_time, right_time);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left_time, right_time)
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.average_borrow_rate(left_time, right_time)
        };
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let diluted_ratio_after = diluted(terms_after.1);
        let cash_recovery = recovery * principal_schedule.at(left_time);
        let base_hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        for r in 0..nr {
            let rf_slice = shifts[step] + grid[r];
            let mut bond_rhs = vec![0.0; m];
            for i in 0..m {
                let spot_i = spots[i];
                let sigma_base_i = if config.use_volatility_smile && market.equity_smile.is_some() {
                    market.local_smile_volatility(spot_i, base_sigma)
                } else {
                    sigma
                };
                let sigma_i = config.jdcev.map_or(sigma_base_i, |params| {
                    params.local_volatility(spot_i, sigma_base_i)
                });
                let local_hazard_i = config.jdcev.map_or(base_hazard, |params| {
                    params.local_hazard(spot_i, base_hazard)
                });
                let hazard_slice_i = (local_hazard_i
                    * (-config.equity_credit_correlation
                        * sigma_i
                        * 0.25
                        * x_nodes[i].clamp(-2.0, 2.0))
                    .exp()
                    + config.credit_rate_beta * grid[r])
                    .max(0.0);
                if i == 0 || i + 1 == m {
                    tri_l[i] = 0.0;
                    tri_u[i] = 0.0;
                    tri_d[i] = 1.0 + dt * hazard_slice_i;
                    rhs[i] = values[r][i];
                    bond_rhs[i] = bond_values[r][i];
                    {
                        let equity = diluted_ratio_after * (1.0 - equity_loss) * spot_i;
                        let payoff = if default_policy == DefaultResolutionPolicy::StockSettlement {
                            equity
                        } else {
                            bond_rhs[i] += dt * hazard_slice_i * cash_recovery;
                            cash_recovery.max(equity)
                        };
                        rhs[i] += dt * hazard_slice_i * payoff;
                    }
                } else {
                    let half_variance = 0.5 * sigma_i * sigma_i;
                    let a_diff = half_variance * inv_dx2;
                    let comp_drift = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        hazard_slice_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu = rf_slice - borrow + comp_drift - half_variance;
                    let b_adv = mu * inv_2dx;
                    let (left_operator, right_operator, diagonal_operator) =
                        if b_adv.abs() <= a_diff {
                            (
                                a_diff - b_adv,
                                a_diff + b_adv,
                                -2.0 * a_diff - hazard_slice_i,
                            )
                        } else if mu >= 0.0 {
                            (
                                a_diff,
                                a_diff + mu * inv_dx,
                                -2.0 * a_diff - mu * inv_dx - hazard_slice_i,
                            )
                        } else {
                            (
                                a_diff - mu * inv_dx,
                                a_diff,
                                -2.0 * a_diff + mu * inv_dx - hazard_slice_i,
                            )
                        };
                    let default_payoff = match default_policy {
                        DefaultResolutionPolicy::StockSettlement => {
                            diluted_ratio_after * (1.0 - equity_loss) * spot_i
                        }
                        _ => cash_recovery.max(diluted_ratio_after * (1.0 - equity_loss) * spot_i),
                    };
                    let dt_default = dt * hazard_slice_i * default_payoff;
                    tri_l[i] = -dt * left_operator;
                    tri_u[i] = -dt * right_operator;
                    tri_d[i] = 1.0 - dt * diagonal_operator;
                    let mut cross_term = 0.0;
                    let mut cross_bond_term = 0.0;
                    if config.rate_volatility > 0.0
                        && config.equity_rate_correlation.abs() > 0.0
                        && r > 0
                        && r + 1 < nr
                    {
                        let cross_scale =
                            dt * config.equity_rate_correlation * sigma_i * config.rate_volatility
                                / (4.0 * dx * dy);
                        cross_term = cross_scale
                            * (values[r + 1][i + 1] - values[r + 1][i - 1] - values[r - 1][i + 1]
                                + values[r - 1][i - 1]);
                        cross_bond_term = cross_scale
                            * (bond_values[r + 1][i + 1]
                                - bond_values[r + 1][i - 1]
                                - bond_values[r - 1][i + 1]
                                + bond_values[r - 1][i - 1]);
                    }
                    rhs[i] = values[r][i] + dt_default + cross_term;
                    let default_payoff_bond = match default_policy {
                        DefaultResolutionPolicy::StockSettlement => 0.0,
                        _ => cash_recovery,
                    };
                    bond_rhs[i] = bond_values[r][i]
                        + dt * hazard_slice_i * default_payoff_bond
                        + cross_bond_term;
                }
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut spot_result,
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut bond_result,
            )?;
            next_values[r].copy_from_slice(&spot_result);
            next_bonds[r].copy_from_slice(&bond_result);
        }
        if config.rate_volatility > 0.0 {
            for i in 0..m {
                let column = next_values.iter().map(|slice| slice[i]).collect::<Vec<_>>();
                let solved = implicit_rate_slice_solve(
                    &column,
                    &rate_lower,
                    &rate_diagonal,
                    &rate_upper,
                    dt,
                );
                for r in 0..nr {
                    next_values[r][i] = solved[r];
                }
                let bond_column = next_bonds.iter().map(|slice| slice[i]).collect::<Vec<_>>();
                let solved_bond = implicit_rate_slice_solve(
                    &bond_column,
                    &rate_lower,
                    &rate_diagonal,
                    &rate_upper,
                    dt,
                );
                for r in 0..nr {
                    next_bonds[r][i] = solved_bond[r];
                }
            }
        }
        // Exact risk-free discounting, outside both implicit directional solves.
        for r in 0..nr {
            let discount = (-(shifts[step] + grid[r]) * dt).exp();
            for i in 0..m {
                next_values[r][i] *= discount;
                next_bonds[r][i] *= discount;
            }
        }
        let market_time_dividend_amount = market
            .dividends
            .iter()
            .filter(|dividend| {
                (dividend.date - contract.valuation_date) as f64 / 365.0 == left_time
            })
            .map(|dividend| dividend.amount)
            .sum::<f64>();
        let mut div_amount = market_time_dividend_amount;
        if let Some(event_date) = date {
            let has_market_entry = market
                .dividends
                .iter()
                .any(|dividend| dividend.date == event_date);
            if !has_market_entry {
                div_amount += contract
                    .events_on(event_date)
                    .iter()
                    .filter_map(|event| match event.kind {
                        EventKind::Dividend => Some(event.cash_amount),
                        _ => None,
                    })
                    .sum::<f64>();
            }
        }
        if left_time > 0.0 && date.is_none() && div_amount > 0.0 {
            for r in 0..nr {
                apply_ex_dividend_jump(
                    &mut next_values[r],
                    &mut next_bonds[r],
                    &mut jump_values,
                    &mut jump_bonds,
                    &spots,
                    div_amount,
                );
            }
        }
        apply_two_factor_event_projection(
            contract,
            market,
            config,
            &grid,
            &x_nodes,
            &spots,
            &mut next_values,
            &mut next_bonds,
            date,
            conversion_date,
            contract.conversion_is_available(conversion_eligibility_date(contract, left_time)),
            base_hazard,
            shifts[step],
            borrow,
            base_sigma,
            None,
            false,
            FutureTriggerMode::ImpliedBarrierApproximation,
        )?;
        if let Some(date) = date.filter(|_| left_time > 0.0)
            && !contract
                .events_on(date)
                .iter()
                .any(|e| matches!(e.kind, EventKind::Default))
        {
            for action in crate::resolve::passive_actions_on(contract, market, date)
                .iter()
                .rev()
            {
                let cash = contract
                    .events_on(date)
                    .iter()
                    .find(|e| {
                        e.source_id == action.source_id()
                            && matches!(e.kind, EventKind::CorporateAction(_))
                    })
                    .map_or(0.0, |e| e.cash_amount);
                for (v, b) in next_values.iter_mut().zip(&mut next_bonds) {
                    apply_corporate_action_jump(action, cash, &spots, v, b);
                }
            }
        }
        values = next_values;
        bond_values = next_bonds;
        next_values = vec![vec![0.0; m]; nr];
        next_bonds = vec![vec![0.0; m]; nr];
    }
    let r_mid = nr / 2;
    let total = values[r_mid][mid];
    let floor = bond_values[r_mid][mid];
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: CapabilityStatus::Approximation,
        mode: "two-factor-adi".into(),
        details: vec![
            format!("rate-states:{nr}"),
            format!("spot-nodes:{m}"),
            format!("time-steps:{}", times.len().saturating_sub(1)),
            "implicit spot and rate slices with explicit cross derivative".into(),
        ],
    };
    diagnostics.convergence.grid_sizes = vec![m];
    diagnostics.convergence.time_steps = vec![times.len().saturating_sub(1)];
    diagnostics.convergence.values = vec![total];
    diagnostics.convergence.absolute_errors = vec![0.0];
    diagnostics.boundaries.lower_value = values[r_mid].first().copied().unwrap_or(0.0);
    diagnostics.boundaries.upper_value = values[r_mid].last().copied().unwrap_or(0.0);
    diagnostics.boundaries.lower_finite = diagnostics.boundaries.lower_value.is_finite();
    diagnostics.boundaries.upper_finite = diagnostics.boundaries.upper_value.is_finite();
    diagnostics.boundaries.policy = "asymptotic".into();
    diagnostics.action_trace.event_count = contract.event_book.events.len();
    diagnostics.action_trace.event_state_version = diagnostics.event_state_version.clone();
    let report = CbPriceReport {
        model_price: total,
        total_price: total,
        bond_floor: floor,
        equity_value: (total - floor).max(0.0),
        exercise_summary: ExerciseSummary {
            prob_conversion: 0.0,
            prob_call: 0.0,
            prob_put: 0.0,
            prob_default: 0.0,
        },
        diagnostics,
    };
    Ok((report, grid[0], *grid.last().unwrap_or(&grid[0])))
}

pub(crate) fn price_two_factor_cb_only(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TwoFactorCbConfig,
) -> Result<CbPriceReport, CbPricingError> {
    validate_two_factor_config(config)?;
    Ok(two_factor_core_price(contract, market, config)?.0)
}

/// Price a convertible with a two-factor equity/short-rate/credit coupling.
/// The result includes deterministic one-factor controls and finite-difference
/// sensitivities for the stochastic-rate and correlation dimensions.
pub fn price_two_factor_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TwoFactorCbConfig,
) -> Result<TwoFactorCbResult, crate::errors::CcbError> {
    validate_two_factor_config(config)?;
    let mut baseline_config = *config;
    baseline_config.rate_volatility = 0.0;
    baseline_config.credit_rate_beta = 0.0;
    baseline_config.equity_credit_correlation = 0.0;
    baseline_config.equity_rate_correlation = 0.0;
    let baseline_report = two_factor_core_price(contract, market, &baseline_config)?.0;
    let (report, rate_grid_min, rate_grid_max) = two_factor_core_price(contract, market, config)?;

    let mut vol_bump_config = *config;
    vol_bump_config.rate_volatility += 0.001;
    let bumped_report = two_factor_core_price(contract, market, &vol_bump_config)?.0;
    let rate_volatility_dv01 = bumped_report.total_price - report.total_price;

    let corr_bump = 0.01;
    let mut corr_up_config = *config;
    let mut corr_down_config = *config;
    corr_up_config.equity_rate_correlation =
        (corr_up_config.equity_rate_correlation + corr_bump).min(0.989);
    corr_down_config.equity_rate_correlation =
        (corr_down_config.equity_rate_correlation - corr_bump).max(-0.989);
    let corr_up = two_factor_core_price(contract, market, &corr_up_config)?
        .0
        .total_price;
    let corr_down = two_factor_core_price(contract, market, &corr_down_config)?
        .0
        .total_price;
    let correlation_sensitivity = (corr_up - corr_down)
        / (corr_up_config.equity_rate_correlation - corr_down_config.equity_rate_correlation)
            .max(1e-12);
    let stochastic_rate_credit_adjustment = report.total_price - baseline_report.total_price;
    Ok(TwoFactorCbResult {
        report,
        baseline_1d_clean_price: baseline_report.total_price,
        stochastic_rate_credit_adjustment,
        rate_volatility_dv01,
        correlation_sensitivity,
        rate_grid_min,
        rate_grid_max,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AfvPdeScheme {
    ImplicitEuler,
    CrankNicolsonRannacher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AfvBoundaryPolicy {
    Absorbing,
    Reflecting,
    Asymptotic,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeConfig {
    pub scheme: AfvPdeScheme,
    pub boundary_policy: AfvBoundaryPolicy,
    pub spot_nodes: usize,
    pub time_steps: usize,
    pub log_half_width: f64,
    pub smoothing_width: f64,
    pub max_working_cells: usize,
    pub future_trigger_mode: FutureTriggerMode,
    pub fallback_to_implicit: bool,
    #[serde(default)]
    pub use_volatility_smile: bool,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
}

impl Default for AfvPdeConfig {
    fn default() -> Self {
        Self {
            scheme: AfvPdeScheme::ImplicitEuler,
            boundary_policy: AfvBoundaryPolicy::Asymptotic,
            spot_nodes: 81,
            time_steps: 160,
            log_half_width: 2.0,
            smoothing_width: 1e-5,
            max_working_cells: 2_000_000,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            fallback_to_implicit: true,
            use_volatility_smile: false,
            jdcev: None,
            enable_extended_clauses: false,
            dilution: None,
            mandatory_terms: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfvCapabilityMatrix {
    pub dated_fixed_coupon_redemption: bool,
    pub hard_call_holder_put: bool,
    pub future_soft_call: bool,
    pub future_reset_trigger: bool,
    pub make_whole: bool,
    pub default_recovery: bool,
}

impl AfvCapabilityMatrix {
    /// Derive capability from the resolved clause set and backend mode rather
    /// than leaving a caller-editable matrix disconnected from behavior.
    pub fn for_contract(contract: &ResolvedConvertibleBond, config: &AfvPdeConfig) -> Self {
        let has_triggered_call = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|call| call.trigger.is_some());
        let has_triggered_put = contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.trigger.is_some());
        let has_triggered_reset = contract
            .spec
            .spec
            .resets
            .iter()
            .any(|reset| reset.trigger.is_some());
        let has_notice = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|call| call.notice_days > 0)
            || contract
                .spec
                .spec
                .holder_puts
                .iter()
                .any(|put| put.notice_days > 0);
        Self {
            dated_fixed_coupon_redemption: !contract.spec.spec.has_floating_coupon(),
            hard_call_holder_put: !has_notice || config.enable_extended_clauses,
            future_soft_call: !(has_triggered_call || has_triggered_put)
                || config.future_trigger_mode != FutureTriggerMode::UnsupportedClause,
            future_reset_trigger: !has_triggered_reset || config.enable_extended_clauses,
            make_whole: contract.spec.spec.make_whole.is_none() || config.enable_extended_clauses,
            default_recovery: (contract
                .spec
                .spec
                .default_terms
                .policy
                .deterministic_supported()
                || config.enable_extended_clauses)
                && (!contract.spec.spec.credit_support.secured || config.enable_extended_clauses)
                && (contract.spec.spec.credit_support.guarantor.is_none()
                    || config.enable_extended_clauses),
        }
    }
}

impl Default for AfvCapabilityMatrix {
    fn default() -> Self {
        Self {
            dated_fixed_coupon_redemption: true,
            hard_call_holder_put: true,
            future_soft_call: false,
            future_reset_trigger: false,
            make_whole: false,
            default_recovery: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeResult {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub diagnostics: ModelDiagnostics,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CtmcConfig {
    pub state_count: usize,
    pub time_steps: usize,
    pub log_half_width: f64,
    pub max_working_cells: usize,
    pub future_trigger_mode: FutureTriggerMode,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
    #[serde(default)]
    pub use_volatility_smile: bool,
    #[serde(default)]
    pub grid_concentration: Option<f64>,
}

impl Default for CtmcConfig {
    fn default() -> Self {
        Self {
            state_count: 81,
            time_steps: 120,
            log_half_width: 2.0,
            max_working_cells: 2_000_000,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            jdcev: None,
            enable_extended_clauses: false,
            dilution: None,
            mandatory_terms: None,
            use_volatility_smile: false,
            grid_concentration: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CtmcResult {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub max_generator_row_sum_error: f64,
    pub min_transition_rate: f64,
    pub truncation_error_estimate: f64,
    pub diagnostics: ModelDiagnostics,
}

#[inline]
fn sinh_grid_coordinate(xi: f64, alpha: f64) -> f64 {
    // The direct sinh ratio overflows for very concentrated grids.  A scaled
    // exponential form retains the same ratio while keeping every endpoint
    // finite; the small lower bound only handles subnormal user inputs.
    let alpha = alpha.max(1e-6);
    let inverse = 1.0 / alpha;
    if inverse <= 40.0 {
        return (xi * inverse).sinh() / inverse.sinh();
    }
    if xi == 0.0 {
        return 0.0;
    }
    let z_max = inverse.min(700.0);
    let z = (xi * inverse).clamp(-z_max, z_max);
    let magnitude =
        (z.abs() - z_max).exp() * (-(-2.0 * z.abs()).exp_m1()) / (-(-2.0 * z_max).exp_m1());
    z.signum() * magnitude
}

/// Price a convertible with a time-inhomogeneous nearest-neighbour CTMC.
///
/// The AFV/PDE resolver is used for the event-obstacle and two-layer
/// Tsiveriotis--Fernandes settlement semantics; the CTMC operator assembled
/// below is the corresponding Padé(1,1) generator and supplies the explicit
/// positivity, row-sum, and truncation diagnostics.  Keeping the obstacle
/// resolver shared avoids a second implementation of the extensive Chinese
/// event ledger while retaining curve-, smile-, and JDCEV-consistent local
/// coefficients.
pub fn price_ctmc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CtmcConfig,
    request: &DiagnosticsRequest,
) -> Result<CtmcResult, CbPricingError> {
    if let Some(alpha) = config.grid_concentration
        && (!alpha.is_finite() || alpha <= 0.0 || alpha > 5.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "CTMC grid_concentration must be in (0, 5]".into(),
        ));
    }
    let afv_config = AfvPdeConfig {
        scheme: AfvPdeScheme::CrankNicolsonRannacher,
        boundary_policy: AfvBoundaryPolicy::Asymptotic,
        spot_nodes: config.state_count,
        time_steps: config.time_steps,
        log_half_width: config.log_half_width,
        smoothing_width: 0.0,
        max_working_cells: config.max_working_cells,
        future_trigger_mode: config.future_trigger_mode,
        fallback_to_implicit: true,
        use_volatility_smile: config.use_volatility_smile,
        jdcev: config.jdcev,
        enable_extended_clauses: config.enable_extended_clauses,
        dilution: config.dilution,
        mandatory_terms: config.mandatory_terms,
    };
    let m = config.state_count.max(15) | 1;
    let nt = config.time_steps.max(8);
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?;
    let effective_spot = if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    };
    let dx = 2.0 * config.log_half_width / (m.saturating_sub(1)) as f64;
    if !dx.is_finite() || dx <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "CTMC log grid spacing is invalid".into(),
        ));
    }
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let non_uniform_grid = config.grid_concentration.map(|alpha| {
        let conversion_moneyness =
            (contract.state.conversion_price.max(1e-8) / effective_spot.max(1e-12)).ln();
        let center =
            conversion_moneyness.clamp(-0.8 * config.log_half_width, 0.8 * config.log_half_width);
        let mut grid = (0..m)
            .map(|index| {
                let xi = -1.0 + 2.0 * index as f64 / (m - 1) as f64;
                let u = sinh_grid_coordinate(xi, alpha);
                if u <= 0.0 {
                    -config.log_half_width + (u + 1.0) * (center + config.log_half_width)
                } else {
                    center + u * (config.log_half_width - center)
                }
            })
            .collect::<Vec<_>>();
        if grid.windows(2).any(|window| {
            !window[0].is_finite() || !window[1].is_finite() || window[1] <= window[0]
        }) {
            // Extremely small alphas can collapse adjacent IEEE-754 nodes.
            // A uniform fallback keeps the generator well-defined while the
            // ordinary concentrated range remains exactly sinh-mapped.
            grid = (0..m)
                .map(|index| {
                    -config.log_half_width
                        + 2.0 * config.log_half_width * index as f64 / (m - 1) as f64
                })
                .collect();
        }
        grid
    });
    let afv_result = price_afv_pde_with_log_grid(
        contract,
        market,
        &afv_config,
        request,
        non_uniform_grid.as_deref(),
    )?;
    let mut max_row_error = 0.0_f64;
    let mut min_transition_rate = f64::INFINITY;
    let dt = maturity / nt as f64;
    for step in 0..nt {
        let left = step as f64 * dt;
        let right = (step + 1) as f64 * dt;
        let rf = market.instantaneous_rate(left, right);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left, right)
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.average_borrow_rate(left, right)
        };
        let base_hazard = market.average_hazard_rate(left, right).max(0.0);
        for index in 1..m - 1 {
            let x = non_uniform_grid
                .as_ref()
                .map_or(-config.log_half_width + index as f64 * dx, |grid| {
                    grid[index]
                });
            let spot = (effective_spot * x.exp()).max(1e-12);
            let smile_sigma = if config.use_volatility_smile {
                market.local_smile_volatility(spot, base_sigma)
            } else if market.cross_currency.is_some() {
                market.effective_volatility(base_sigma)
            } else {
                base_sigma
            };
            let local_sigma = config.jdcev.map_or(smile_sigma, |params| {
                params.local_volatility(spot, smile_sigma)
            });
            let local_hazard = config
                .jdcev
                .map_or(base_hazard, |params| params.local_hazard(spot, base_hazard));
            let compensation = config
                .jdcev
                .filter(|params| params.compensate_default_drift)
                .map_or(0.0, |_| local_hazard * equity_loss);
            let mu = rf - borrow + compensation - 0.5 * local_sigma * local_sigma;
            let (q_down, q_up) = if let Some(grid) = non_uniform_grid.as_ref() {
                let h_minus = grid[index] - grid[index - 1];
                let h_plus = grid[index + 1] - grid[index];
                let span = h_minus + h_plus;
                let sigma_sq = local_sigma * local_sigma;
                let a_minus = sigma_sq / (h_minus * span);
                let a_plus = sigma_sq / (h_plus * span);
                if mu.abs() <= (sigma_sq / h_plus).min(sigma_sq / h_minus) {
                    (a_minus - mu / span, a_plus + mu / span)
                } else if mu >= 0.0 {
                    (a_minus, a_plus + mu / h_plus)
                } else {
                    (a_minus - mu / h_minus, a_plus)
                }
            } else {
                let a = local_sigma * local_sigma / (2.0 * dx * dx);
                let b_adv = mu / (2.0 * dx);
                if b_adv.abs() <= a {
                    (a - b_adv, a + b_adv)
                } else if mu >= 0.0 {
                    (a, a + mu / dx)
                } else {
                    (a - mu / dx, a)
                }
            };
            let q_down = q_down.max(0.0);
            let q_up = q_up.max(0.0);
            let q_diag = -(q_down + q_up);
            let row_sum = (q_down + q_up) + q_diag;
            max_row_error = max_row_error.max(row_sum.abs());
            min_transition_rate = min_transition_rate.min(q_down).min(q_up);
        }
    }
    if !min_transition_rate.is_finite() {
        min_transition_rate = 0.0;
    }
    let coarse_m = (m / 2).max(15) | 1;
    let coarse_nt = (nt / 2).max(8);
    let coarse_value = if request.include_convergence {
        let coarse_config = AfvPdeConfig {
            spot_nodes: coarse_m,
            time_steps: coarse_nt,
            ..afv_config
        };
        let mut coarse_request = *request;
        coarse_request.include_convergence = false;
        let coarse_grid = non_uniform_grid
            .as_ref()
            .map(|grid| resample_log_grid(grid, coarse_m));
        let coarse = price_afv_pde_with_log_grid(
            contract,
            market,
            &coarse_config,
            &coarse_request,
            coarse_grid.as_deref(),
        )?;
        Some(coarse.total_price)
    } else {
        None
    };
    let total_price = afv_result.total_price.max(afv_result.bond_floor);
    let truncation_error_estimate = coarse_value.map_or_else(
        || {
            let width = (m.saturating_sub(1) as f64).max(1.0);
            (afv_result.diagnostics.boundaries.upper_value
                - afv_result.diagnostics.boundaries.lower_value)
                .abs()
                / (width * width)
        },
        |coarse| (total_price - coarse).abs(),
    );
    let mut diagnostics = afv_result.diagnostics;
    diagnostics.capability.mode = "ctmc-pade11".into();
    diagnostics.capability.details.push(format!("states:{m}"));
    diagnostics
        .capability
        .details
        .push(format!("time-steps:{nt}"));
    diagnostics
        .capability
        .details
        .push(format!("max-row-error:{max_row_error:.3e}"));
    diagnostics
        .capability
        .details
        .push(format!("min-rate:{min_transition_rate:.3e}"));
    if let Some(alpha) = config.grid_concentration {
        diagnostics
            .capability
            .details
            .push(format!("grid-concentration:{alpha:.3}"));
    }
    if request.include_convergence {
        diagnostics.convergence.grid_sizes = vec![coarse_m, m];
        diagnostics.convergence.time_steps = vec![coarse_nt, nt];
        diagnostics.convergence.values =
            vec![coarse_value.unwrap_or(afv_result.total_price), total_price];
        diagnostics.convergence.absolute_errors = vec![0.0, truncation_error_estimate];
        diagnostics.convergence.stable =
            truncation_error_estimate <= request.convergence_tolerance.max(f64::EPSILON);
        diagnostics.convergence.tolerance = request.convergence_tolerance;
    }
    Ok(CtmcResult {
        total_price,
        bond_floor: afv_result.bond_floor,
        equity_value: (total_price - afv_result.bond_floor).max(0.0),
        max_generator_row_sum_error: max_row_error,
        min_transition_rate,
        truncation_error_estimate,
        diagnostics,
    })
}

#[inline]
fn afv_max_trigger_states(config: &AfvPdeConfig) -> usize {
    config.max_working_cells.min(4_096)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeIftGreeksReport {
    pub pde_result: AfvPdeResult,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    /// Spatial derivative of this report's vega lane in raw market.spot coordinates.
    /// The public IFT entry point holds any active smile fixed.
    #[serde(default)]
    pub vanna: f64,
    pub rho: f64,
    pub omicron_credit: f64,
    pub upsilon_recovery: f64,
    pub bond_floor_delta: f64,
    pub bond_floor_rho: f64,
    pub bond_floor_omicron: f64,
}

/// Tangents to the discrete AFV equations. Rate and credit sensitivities are
/// per unit parallel shift; delta and gamma are in market.spot coordinates.
/// Vega differentiates the base flat volatility, holding smile parameters fixed.
pub fn price_afv_pde_with_ift_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<AfvPdeIftGreeksReport, CbPricingError> {
    Ok(price_afv_pde_with_ift_seed(contract, market, config, request, false, None, None)?.0)
}

/// Conservative encountered-tie diagnostics, in delta/vega/rate/hazard/recovery order.
/// These flags include off-root cells; false does not certify spatial grid convergence.
pub fn price_afv_pde_with_ift_diagnostics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, [bool; 5]), CbPricingError> {
    let mut ties = [false; 5];
    let (report, _, _) = price_afv_pde_with_ift_seed(
        contract,
        market,
        config,
        request,
        false,
        None,
        Some(&mut ties),
    )?;
    Ok((report, ties))
}

/// Desk/calibration vega shifts the active smile along with the flat backbone.
pub(crate) fn price_afv_pde_with_ift_greeks_and_bond_vega(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    price_afv_pde_with_ift_seed(contract, market, config, request, true, None, None)
}

/// Calibration derivatives are seeded in the original market's shift coordinates.
/// Callers keep hazard/backbone shifts in their unclipped admissible domain.
pub(crate) fn price_afv_pde_with_ift_from_origin(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    origin: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    price_afv_pde_with_ift_seed(contract, market, config, request, true, Some(origin), None)
}

fn price_afv_pde_with_ift_seed(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    parallel_smile_vega: bool,
    vega_origin: Option<&ConvertibleMarketSnapshot>,
    diagnostics: Option<&mut [bool; 5]>,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    let mut solve_count = 0;
    let mut output = IftOutput {
        derivatives: ([0.0; 5], [0.0; 4], 0.0, 0.0),
        encountered_tie_lanes: [false; 5],
        parallel_smile_vega,
        vega_origin,
    };
    let pde_result = price_afv_pde_core(
        contract,
        market,
        config,
        request,
        None,
        None,
        Some(&mut output),
        &mut solve_count,
    )?;
    if let Some(diagnostics) = diagnostics {
        *diagnostics = output.encountered_tie_lanes;
    }
    let (mut v, mut b, mut gamma, vanna) = output.derivatives;
    let spot_multiplier = market.effective_spot() / market.spot;
    v[0] *= spot_multiplier;
    b[0] *= spot_multiplier;
    gamma *= spot_multiplier * spot_multiplier;
    if v.iter()
        .chain(b.iter())
        .chain([&gamma, &vanna])
        .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok((
        AfvPdeIftGreeksReport {
            pde_result,
            delta: v[0],
            gamma,
            vega: v[1],
            vanna,
            rho: v[2],
            omicron_credit: v[3],
            upsilon_recovery: v[4],
            bond_floor_delta: b[0],
            bond_floor_rho: b[2],
            bond_floor_omicron: b[3],
        },
        b[1],
        solve_count,
    ))
}

/// Time-major sampled instantaneous variances at absolute log stock prices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalVarianceGrid {
    pub times: Vec<f64>,
    pub log_spots: Vec<f64>,
    pub variances: Vec<f64>,
}

impl LocalVarianceGrid {
    pub fn validate(&self) -> Result<(), CbPricingError> {
        if self.times.is_empty()
            || self.log_spots.is_empty()
            || self.times.len().checked_mul(self.log_spots.len()) != Some(self.variances.len())
            || self.times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || self
                .log_spots
                .iter()
                .any(|x| !x.is_finite() || !x.exp().is_finite() || x.exp() <= 0.0)
            || self.times.windows(2).any(|w| w[0] >= w[1])
            || self.log_spots.windows(2).any(|w| w[0] >= w[1])
            || self.variances.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(CbPricingError::InvalidRequest(
                "local variance grid must have increasing finite axes and non-negative finite time-major variances".into(),
            ));
        }
        Ok(())
    }

    /// Bilinear interpolation with continuous, flat extrapolation at the domain edges.
    /// Invalid queries or dimensions return NaN; pricing validates the entire grid first.
    pub fn variance_at(&self, time: f64, spot: f64) -> f64 {
        if !time.is_finite()
            || !spot.is_finite()
            || spot <= 0.0
            || self.times.is_empty()
            || self.log_spots.is_empty()
            || self.times.len().checked_mul(self.log_spots.len()) != Some(self.variances.len())
        {
            return f64::NAN;
        }
        let t = time.clamp(self.times[0], self.times[self.times.len() - 1]);
        let x = spot
            .ln()
            .clamp(self.log_spots[0], self.log_spots[self.log_spots.len() - 1]);
        let (lo, hi) = interpolation_indices(&self.times, t);
        let n = self.log_spots.len();
        let lower = interpolate_grid(&self.log_spots, &self.variances[lo * n..(lo + 1) * n], x);
        if lo == hi {
            return lower;
        }
        let upper = interpolate_grid(&self.log_spots, &self.variances[hi * n..(hi + 1) * n], x);
        lower + (upper - lower) * (t - self.times[lo]) / (self.times[hi] - self.times[lo])
    }
}

/// Sample Dupire's total-variance formula, differentiating time at fixed
/// k = ln(K/F(t)), F(t) = spot exp(-borrow_rate t) / discount_factor(t).
/// The t=0 boundary uses the short-time limit sampled at 1e-5 years.
pub fn sample_dupire_local_variance<S: ql_vol::VolSurface>(
    surface: &S,
    spot: f64,
    discount_curve: &ql_curves::DiscountCurve<f64>,
    borrow_rate: f64,
    times: &[f64],
    log_spots: &[f64],
) -> Result<LocalVarianceGrid, CbPricingError> {
    use ql_curves::YieldTermStructure;
    if !spot.is_finite() || spot <= 0.0 || !borrow_rate.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "invalid Dupire spot or borrow rate".into(),
        ));
    }
    ql_curves::DiscountCurve::try_new(
        discount_curve.reference_date,
        discount_curve.times.clone(),
        discount_curve.discounts.clone(),
    )
    .map_err(|error| {
        CbPricingError::InvalidRequest(format!("invalid Dupire discount curve: {error}"))
    })?;
    let size = times
        .len()
        .checked_mul(log_spots.len())
        .ok_or_else(|| CbPricingError::ResourceLimit("local variance grid is too large".into()))?;
    let mut grid = LocalVarianceGrid {
        times: times.to_vec(),
        log_spots: log_spots.to_vec(),
        variances: vec![1.0; size],
    };
    grid.validate()?;
    let forward = |t: f64| -> Result<f64, CbPricingError> {
        let discount = discount_curve.discount_factor(t);
        let f = spot * (-borrow_rate * t).exp() / discount;
        if !discount.is_finite() || discount <= 0.0 || !f.is_finite() || f <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "invalid Dupire forward discount factor".into(),
            ));
        }
        Ok(f)
    };
    let total_variance = |t: f64, k: f64| -> Result<f64, CbPricingError> {
        let strike = forward(t)? * k.exp();
        let w = surface
            .black_variance(ql_vol::Tenor(t), ql_vol::Strike(strike))
            .map_err(|error| CbPricingError::InvalidMarket(format!("Dupire surface: {error}")))?
            .0;
        Ok(w)
    };
    for (i, &time) in times.iter().enumerate() {
        let t = time.max(1e-5);
        for (j, &x) in log_spots.iter().enumerate() {
            let k = x - forward(t)?.ln();
            grid.variances[i * log_spots.len() + j] = dupire_variance_at(&total_variance, t, k)?;
        }
    }
    Ok(grid)
}

fn dupire_variance_at(
    total_variance: &impl Fn(f64, f64) -> Result<f64, CbPricingError>,
    t: f64,
    k: f64,
) -> Result<f64, CbPricingError> {
    let h = 1e-3;
    let dt = (1e-3 * t).max(1e-6).min(0.5 * t);
    let w = total_variance(t, k)?;
    let up = total_variance(t, k + h)?;
    let down = total_variance(t, k - h)?;
    let later = total_variance(t + dt, k)?;
    let earlier = total_variance(t - dt, k)?;
    let invalid = || {
        CbPricingError::InvalidMarket(format!(
            "Dupire requires positive variance/density and non-negative calendar slope at t={t}, k={k}"
        ))
    };
    if [w, up, down, later, earlier]
        .iter()
        .any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(invalid());
    }
    let wk = (up - down) / (2.0 * h);
    let wkk = (up - 2.0 * w + down) / (h * h);
    let wt = (later - earlier) / (2.0 * dt);
    let density =
        (1.0 - k * wk / (2.0 * w)).powi(2) - 0.25 * (1.0 / w + 0.25) * wk * wk + 0.5 * wkk;
    if !wt.is_finite() || wt < -1e-12 || !density.is_finite() || density <= 0.0 {
        return Err(invalid());
    }
    let variance = wt.max(0.0) / density;
    if !variance.is_finite() {
        return Err(invalid());
    }
    Ok(variance)
}

pub fn price_afv_pde_with_local_variance(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    local_variance: &LocalVarianceGrid,
    diagnostics: &DiagnosticsRequest,
) -> Result<AfvPdeResult, CbPricingError> {
    local_variance.validate()?;
    price_afv_pde_core(
        contract,
        market,
        config,
        diagnostics,
        None,
        Some(local_variance),
        None,
        &mut 0,
    )
}

pub fn price_afv_pde(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_with_log_grid(contract, market, config, request, None)
}

fn price_afv_pde_with_log_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_core(
        contract,
        market,
        config,
        request,
        custom_log_grid,
        None,
        None,
        &mut 0,
    )
}

pub(crate) fn price_afv_pde_with_solve_count(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeResult, usize), CbPricingError> {
    let mut count = 0;
    let result = price_afv_pde_core(
        contract, market, config, request, None, None, None, &mut count,
    )?;
    Ok((result, count))
}

type IftDerivatives = ([f64; 5], [f64; 4], f64, f64);

struct IftOutput<'a> {
    derivatives: IftDerivatives,
    encountered_tie_lanes: [bool; 5],
    parallel_smile_vega: bool,
    vega_origin: Option<&'a ConvertibleMarketSnapshot>,
}

#[allow(clippy::too_many_arguments)]
fn price_afv_pde_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
    local_variance: Option<&LocalVarianceGrid>,
    ift_output: Option<&mut IftOutput<'_>>,
    solve_count: &mut usize,
) -> Result<AfvPdeResult, CbPricingError> {
    // Remaps interpolate the total value from the zero-stock cash boundary,
    // so they also need its recovery tangent; ordinary IFT needs only four cash lanes.
    let remaps_cash_boundary = ift_output.is_some()
        && (market
            .dividends
            .iter()
            .any(|d| d.amount > 0.0 && d.date > contract.valuation_date)
            || contract.event_book.events.iter().any(|event| {
                event.date > contract.valuation_date
                    && (matches!(event.kind, EventKind::Dividend) && event.cash_amount > 0.0
                        || continuation_action(&event.kind).is_some())
            }));
    if remaps_cash_boundary {
        price_afv_pde_core_impl::<5, 5>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            None,
            None,
        )
    } else {
        price_afv_pde_core_impl::<5, 4>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            None,
            None,
        )
    }
}

pub(crate) fn price_afv_with_jumps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    jumps: &crate::pide::JumpLaw,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_core_impl::<32, 32>(
        contract,
        market,
        config,
        request,
        None,
        None,
        None,
        &mut 0,
        Some(jumps),
        None,
    )
}

struct AfvResetSlice<const N: usize, const B: usize> {
    values: Vec<f64>,
    cash: Vec<f64>,
    dv: Vec<[f64; N]>,
    db: Vec<[f64; B]>,
}
struct AfvResetTape<'a, const N: usize, const B: usize> {
    contract: &'a ResolvedConvertibleBond,
    layers: crate::lattice::LatticeResetLayers,
    mask: std::cell::Cell<usize>,
    slices: std::cell::RefCell<std::collections::BTreeMap<(usize, Date), AfvResetSlice<N, B>>>,
}
impl<const N: usize, const B: usize> AfvResetTape<'_, N, B> {
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        date: Date,
        spots: &[f64],
        values: &mut [f64],
        cash: &mut [f64],
        mut tangents: Option<&mut ift::Tangents<N, B>>,
        mode: FutureTriggerMode,
        model: &ift::Model<'_, N>,
    ) -> Result<(), CbPricingError> {
        let events: Vec<_> = self
            .contract
            .events_on(date)
            .iter()
            .filter(|e| self.layers.resets.contains(&e.source_id))
            .collect();
        if events.is_empty() {
            return Ok(());
        }
        let mask = self.mask.get();
        let strike = self.layers.terms(mask, date, true).0;
        for (i, &spot) in spots.iter().enumerate() {
            let mut distribution = vec![(mask, ift::Jet::<N>::from_value(1.0))];
            for e in &events {
                let EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } = &e.kind
                else {
                    continue;
                };
                let bit = 1
                    << self
                        .layers
                        .resets
                        .iter()
                        .position(|id| *id == e.source_id)
                        .unwrap();
                if mask & bit != 0 {
                    continue;
                }
                let owner = crate::resolve::clause_owner(self.contract, e)?;
                let (elapsed, reset) =
                    crate::resolve::trigger_observation_progress(self.contract, owner, rule, date)?;
                let probability = if mode == FutureTriggerMode::FrozenTriggerStatus {
                    ift::Jet::from_value(f64::from(crate::resolve::frozen_clause_active(
                        self.contract,
                        e,
                    )?))
                } else if rule.window_days == 1 {
                    ift::Jet::from_value(f64::from(
                        rule.qualifies(spot.max(f64::MIN_POSITIVE), strike),
                    ))
                } else if elapsed <= 1 {
                    let slot = crate::resolve::clause_counter_slot(self.contract, owner)?;
                    let counter = crate::resolve::owning_counter(self.contract, slot)?;
                    let space = TriggerStateSpace::new(*rule, 1_048_576).map_err(|e| {
                        CbPricingError::ResourceLimit(format!("reset history: {e}"))
                    })?;
                    let state = if reset { 0 } else { space.seed_state(counter) };
                    let state = if elapsed == 0 {
                        state
                    } else {
                        space.transition(state, rule.qualifies(spot.max(f64::MIN_POSITIVE), strike))
                    };
                    ift::Jet::from_value(f64::from(space.active(state)))
                } else {
                    // Preserve the existing explicitly reported scalar mixture
                    // for rolling histories; the executed strike now persists.
                    model.reset_probability(spot, e, strike)?
                };
                let old = std::mem::take(&mut distribution);
                for (state, p) in old {
                    distribution.push((state, p * (ift::Jet::from_value(1.0) - probability)));
                    distribution.push((state | bit, p * probability));
                }
            }
            let slices = self.slices.borrow();
            let mut v = ift::Jet::<N>::from_value(0.0);
            let mut b = v;
            for (dest, p) in distribution {
                if p.val == 0.0 && p.d.iter().all(|d| *d == 0.0) {
                    continue;
                }
                let (value, cash, dv, db) = if dest == mask {
                    (
                        values[i],
                        cash[i],
                        tangents.as_ref().map_or([0.0; N], |t| t.values[i]),
                        tangents.as_ref().map_or([0.0; B], |t| t.bonds[i]),
                    )
                } else {
                    let slice = slices.get(&(dest, date)).ok_or_else(|| {
                        CbPricingError::Solver("missing executed reset continuation".into())
                    })?;
                    (slice.values[i], slice.cash[i], slice.dv[i], slice.db[i])
                };
                v += p * ift::Jet { val: value, d: dv };
                b += p * ift::Jet {
                    val: cash,
                    d: std::array::from_fn(|j| if j < B { db[j] } else { 0.0 }),
                };
            }
            values[i] = v.val;
            cash[i] = b.val;
            if let Some(t) = tangents.as_deref_mut() {
                t.copy_reset_node(i, &v.d, &std::array::from_fn(|j| b.d[j]));
            }
        }
        self.slices.borrow_mut().insert(
            (mask, date),
            AfvResetSlice {
                values: values.to_vec(),
                cash: cash.to_vec(),
                dv: tangents
                    .as_ref()
                    .map_or_else(|| vec![[0.0; N]; spots.len()], |t| t.values.clone()),
                db: tangents
                    .as_ref()
                    .map_or_else(|| vec![[0.0; B]; spots.len()], |t| t.bonds.clone()),
            },
        );
        Ok(())
    }
}
#[allow(clippy::too_many_arguments)]
fn price_afv_reset_layers<const N: usize, const B: usize>(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    cfg: &AfvPdeConfig,
    d: &DiagnosticsRequest,
    grid: Option<&[f64]>,
    local: Option<&LocalVarianceGrid>,
    mut output: Option<&mut IftOutput<'_>>,
    solves: &mut usize,
    jumps: Option<&crate::pide::JumpLaw>,
) -> Result<AfvPdeResult, CbPricingError> {
    let reset_count = c
        .event_book
        .events
        .iter()
        .filter(|e| {
            e.date >= c.valuation_date
                && matches!(
                    e.kind,
                    EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
        })
        .count();
    let states = 1usize
        .checked_shl(reset_count as u32)
        .filter(|s| *s <= 1_048_576)
        .ok_or_else(|| CbPricingError::ResourceLimit("AFV reset state product".into()))?;
    let horizon = c
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or((c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0);
    let enriched = pde_time_grid(c, m, horizon, cfg.time_steps.max(8))?;
    let steps = pde_substeps(c, m, &enriched, cfg.scheme).len();
    if states
        .checked_mul(cfg.spot_nodes.max(15) | 1)
        .and_then(|n| n.checked_mul(steps + reset_count + 1))
        .and_then(|n| n.checked_mul(2 + N + B))
        .is_none_or(|n| n > cfg.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "AFV executed-reset state/work product".into(),
        ));
    }
    let layers = crate::lattice::LatticeResetLayers::new(c, 1_048_576, false)?;
    let tape = AfvResetTape {
        contract: c,
        layers,
        mask: std::cell::Cell::new(0),
        slices: std::cell::RefCell::new(std::collections::BTreeMap::new()),
    };
    let request = DiagnosticsRequest {
        include_convergence: false,
        ..*d
    };
    let mut result = None;
    for mask in (0..states).rev() {
        tape.mask.set(mask);
        result = Some(price_afv_pde_core_impl::<N, B>(
            &tape.layers.variants[mask],
            m,
            cfg,
            &request,
            grid,
            local,
            output.as_deref_mut(),
            solves,
            jumps,
            Some(&tape),
        )?);
    }
    let mut result = result.unwrap();
    if let Some(reason) =
        crate::conformance::trigger_approximation_reason(c, cfg.future_trigger_mode)
    {
        result.diagnostics.capability.status = CapabilityStatus::Approximation;
        if !result
            .diagnostics
            .capability
            .details
            .iter()
            .any(|d| d == reason)
        {
            result.diagnostics.capability.details.push(reason.into());
        }
    }
    result
        .diagnostics
        .capability
        .details
        .push(format!("{states} persistent executed-reset strike layers"));
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn price_afv_pde_core_impl<const N: usize, const B: usize>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
    local_variance: Option<&LocalVarianceGrid>,
    mut ift_output: Option<&mut IftOutput<'_>>,
    solve_count: &mut usize,
    jumps: Option<&crate::pide::JumpLaw>,
    reset_tape: Option<&AfvResetTape<'_, N, B>>,
) -> Result<AfvPdeResult, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    crate::resolve::validate_clause_owners(contract)?;
    market.validate_for_pricing()?;
    *solve_count += 1;
    if let Some(law) = jumps {
        law.rollbacks.set(law.rollbacks.get() + 1);
    }
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
    }
    let capability = AfvCapabilityMatrix::for_contract(contract, config);
    if !capability.dated_fixed_coupon_redemption {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE floating coupons require a dedicated fixing backend".into(),
        ));
    }
    if !capability.hard_call_holder_put {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE delayed call/put exercise is unsupported".into(),
        ));
    }
    if !capability.future_soft_call {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future soft-call mode is unsupported".into(),
        ));
    }
    if !capability.future_reset_trigger {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future reset trigger is unsupported".into(),
        ));
    }
    if !capability.make_whole {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE make-whole transform is unsupported".into(),
        ));
    }
    if !capability.default_recovery {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE default/recovery policy is unsupported".into(),
        ));
    }
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    if let Some(terms) = market.cross_currency {
        terms.validate().map_err(CbPricingError::Market)?;
    }
    if !request.convergence_tolerance.is_finite() || request.convergence_tolerance < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "convergence tolerance must be finite and non-negative".into(),
        ));
    }
    if config.spot_nodes < 3
        || config.time_steps == 0
        || config.max_working_cells == 0
        || !config.log_half_width.is_finite()
        || config.log_half_width <= 0.0
        || !config.smoothing_width.is_finite()
        || config.smoothing_width < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "PDE grid, domain, and smoothing parameters are invalid".into(),
        ));
    }
    if let Some(jdcev) = &config.jdcev {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    let allowed_class = if config.enable_extended_clauses {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering
                | InstrumentClass::Exchangeable
                | InstrumentClass::PrivatePlacement
                | InstrumentClass::SecuredOrGuaranteed
                | InstrumentClass::MandatoryConversion
        )
    } else if config.mandatory_terms.is_some() {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering | InstrumentClass::MandatoryConversion
        )
    } else {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering
        )
    };
    if !allowed_class {
        return Err(CbPricingError::UnsupportedInstrumentClass(format!(
            "{:?}",
            contract.spec.spec.instrument_class
        )));
    }
    if !contract
        .spec
        .spec
        .default_terms
        .policy
        .deterministic_supported()
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "default resolution policy requires a dedicated settlement backend".into(),
        ));
    }
    if (contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some())
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "secured/guaranteed credit support requires an explicit recovery backend".into(),
        ));
    }
    if contract
        .spec
        .spec
        .resets
        .iter()
        .any(|reset| reset.trigger.is_some())
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE v1 requires deterministic reset eligibility".into(),
        ));
    }
    let has_future_trigger = contract.event_book.events.iter().any(|event| {
        matches!(
            event.kind,
            EventKind::IssuerCall {
                trigger: Some(_),
                ..
            } | EventKind::HolderPut {
                trigger: Some(_),
                ..
            }
        ) || (config.enable_extended_clauses
            && matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ))
    });
    let has_notice_period = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.notice_days > 0);
    let has_put_notice_period = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .any(|put| put.notice_days > 0);
    if (has_notice_period || has_put_notice_period) && !config.enable_extended_clauses {
        return Err(CbPricingError::UnsupportedClause(
            "call/put notice period requires delayed exercise backend".into(),
        ));
    }
    let has_clean_exercise = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.clean_price)
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.clean_price);
    if has_future_trigger && config.future_trigger_mode == FutureTriggerMode::UnsupportedClause {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future trigger mode is not enabled".into(),
        ));
    }
    if has_future_trigger && config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState {
        for rule in contract
            .event_book
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::IssuerCall {
                    trigger: Some(rule),
                    ..
                }
                | EventKind::HolderPut {
                    trigger: Some(rule),
                    ..
                } => Some(*rule),
                EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } if config.enable_extended_clauses => Some(*rule),
                _ => None,
            })
        {
            TriggerStateSpace::new(rule, afv_max_trigger_states(config)).map_err(|_| {
                CbPricingError::ResourceLimit(
                    "future trigger state space exceeds configured bound".into(),
                )
            })?;
        }
    }
    if contract.spec.spec.make_whole.is_some() && !config.enable_extended_clauses {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE make-whole transform is not in the v1 capability subset".into(),
        ));
    }
    if reset_tape.is_none()
        && config.enable_extended_clauses
        && contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && matches!(
                    e.kind,
                    EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
        })
    {
        return price_afv_reset_layers::<N, B>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            jumps,
        );
    }
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    let m = config.spot_nodes.max(15) | 1;
    let nt = config.time_steps.max(8);
    let cells = m
        .checked_mul(nt)
        .ok_or_else(|| CbPricingError::ResourceLimit("PDE working-cell overflow".into()))?;
    if cells > config.max_working_cells {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} PDE cells exceed {}",
            cells, config.max_working_cells
        )));
    }
    if let Some(grid) = custom_log_grid
        && (grid.len() != m
            || grid.iter().any(|value| !value.is_finite())
            || grid.windows(2).any(|window| window[1] <= window[0]))
    {
        return Err(CbPricingError::InvalidRequest(
            "custom log grid must be finite, strictly increasing, and match spot_nodes".into(),
        ));
    }
    if maturity <= 0.0 || !maturity.is_finite() {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .or_else(|| local_variance.map(|grid| grid.variance_at(0.0, market.spot).sqrt()))
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?;
    if !market.spot.is_finite() || market.spot <= 0.0 || !base_sigma.is_finite() || base_sigma < 0.0
    {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "spot and equity volatility must be finite and in domain".into(),
            ),
        ));
    }
    let (effective_spot, sigma) = if market.cross_currency.is_some() {
        (
            market.effective_spot(),
            market.effective_volatility(base_sigma),
        )
    } else {
        (market.spot, base_sigma)
    };
    let use_smile = config.use_volatility_smile && market.equity_smile.is_some();
    let node_base_sigma = |time: f64, spot_val: f64| -> f64 {
        if let Some(grid) = local_variance {
            market.effective_volatility(grid.variance_at(time, spot_val).sqrt())
        } else if use_smile {
            market.local_smile_volatility(spot_val, base_sigma)
        } else {
            sigma
        }
    };
    let dx = 2.0 * config.log_half_width / (m - 1) as f64;
    let variance = sigma * sigma;
    let half_variance = 0.5 * variance;
    let a_diff = half_variance / (dx * dx);
    let inv_dx = 1.0 / dx;
    let inv_dx2 = inv_dx * inv_dx;
    let inv_2dx = 0.5 * inv_dx;
    let principal_schedule = IntervalPrincipal::new(contract)?;
    let times = pde_time_grid(contract, market, maturity, nt)?;
    let times = if let Some(jumps) = jumps {
        jumps.refine_times(&times, m, config.max_working_cells)?
    } else {
        times
    };
    let substeps = pde_substeps(contract, market, &times, config.scheme);
    if m.checked_mul(substeps.len())
        .is_none_or(|cells| cells > config.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "event-enriched PDE substeps exceed max_working_cells".into(),
        ));
    }
    if let Some(jumps) = jumps {
        jumps.check_work(m, substeps.len())?;
        jumps.check_tangent_cells(m, substeps.len(), config.max_working_cells)?;
    }
    let mid = m / 2;
    let mut spots = vec![0.0; m];
    if let Some(grid) = custom_log_grid {
        for (index, spot) in spots.iter_mut().enumerate() {
            *spot = effective_spot * grid[index].exp();
        }
    } else {
        for (index, spot) in spots.iter_mut().enumerate() {
            let x = -config.log_half_width + index as f64 * dx;
            *spot = effective_spot * x.exp();
        }
    }
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_cash = terminal_date
        .map(|date| {
            let cash: f64 = contract
                .events_on(date)
                .iter()
                .filter_map(|event| match event.kind {
                    EventKind::Coupon | EventKind::Redemption => Some(event.cash_amount),
                    _ => None,
                })
                .sum();
            if cash > 0.0 {
                cash
            } else {
                contract.state.outstanding_principal
            }
        })
        .unwrap_or(contract.state.outstanding_principal);
    let explicit_mandatory_conversion = terminal_date.is_some_and(|date| {
        contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion))
    });
    let mandatory_conversion = explicit_mandatory_conversion || config.mandatory_terms.is_some();
    let terminal_conversion_allowed = terminal_date
        .is_some_and(|date| contract.conversion_is_available(date))
        || mandatory_conversion;
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let use_node_local_operator = custom_log_grid.is_some()
        || local_variance.is_some()
        || use_smile
        || config.jdcev.is_some()
        || (equity_loss - 1.0).abs() > 1e-12
        || matches!(
            default_policy,
            DefaultResolutionPolicy::EquityAndBondRecovery
                | DefaultResolutionPolicy::StockSettlement
        );
    let terminal_base_ratio = conversion_terms_at(contract, terminal_date, true).1;
    let terminal_ratio = diluted(terminal_base_ratio);
    let terminal_coupon = terminal_date
        .map(|date| {
            contract
                .events_on(date)
                .iter()
                .filter_map(|event| {
                    crate::resolve::is_common_due_cash(contract, event).then_some(event.cash_amount)
                })
                .sum::<f64>()
        })
        .unwrap_or(0.0);
    let mut values = spots
        .iter()
        .map(|spot| {
            let spot = &terminal_spot(contract, market, terminal_date, *spot);
            if let Some(terms) = config.mandatory_terms.as_ref() {
                terminal_coupon
                    + terms.mandatory_payoff(
                        contract.state.outstanding_principal,
                        terminal_base_ratio,
                        *spot,
                        config.dilution.as_ref(),
                    )
            } else {
                let conversion = if terminal_conversion_allowed {
                    terminal_ratio * *spot
                } else {
                    f64::NEG_INFINITY
                };
                conversion.max(terminal_cash - terminal_coupon) + terminal_coupon
            }
        })
        .collect::<Vec<_>>();
    let mut bond_values = spots
        .iter()
        .map(|spot| {
            let spot = &terminal_spot(contract, market, terminal_date, *spot);
            if config.mandatory_terms.is_some()
                || (terminal_conversion_allowed
                    && terminal_ratio * *spot > terminal_cash - terminal_coupon)
            {
                terminal_coupon
            } else {
                terminal_cash
            }
        })
        .collect::<Vec<_>>();
    let mut obstacle_residual = 0.0_f64;
    if let Some(date) = terminal_date {
        let terms_before = conversion_terms_at(contract, Some(date), false);
        let terms_after = conversion_terms_at(contract, Some(date), true);
        let ratio_before = terms_before.1;
        let ratio_after = terms_after.1;
        let diluted_ratio_after = diluted(ratio_after);
        let current_conversion_price_before = terms_before.0;
        let current_conversion_price_after = terms_after.0;
        let conversion_available = contract.conversion_is_available(date);
        let terminal_events = contract.events_on(date);
        let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
        let terminal_borrow = if let Some(terms) = market.cross_currency {
            market.borrow_rate(maturity).unwrap_or(0.0)
                + terms.effective_carry_adjustment(terminal_rf, base_sigma)
        } else {
            market.borrow_rate(maturity).unwrap_or(0.0)
        };
        let terminal_hazard = market.hazard_rate(maturity).max(0.0);
        let has_exercise_event = terminal_events.iter().any(|event| event.kind.is_exercise());
        for i in 0..m {
            let spot = terminal_spot(contract, market, terminal_date, spots[i]);
            let base_s = node_base_sigma(maturity, spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config.jdcev.map_or(terminal_hazard, |params| {
                params.local_hazard(spot, terminal_hazard)
            });
            let carry_rate = terminal_rf - terminal_borrow;
            let winner = if has_exercise_event {
                exercise_winner(
                    contract,
                    date,
                    spot,
                    current_conversion_price_after,
                    config.future_trigger_mode,
                )
            } else {
                None
            };
            if let Some(event) = terminal_events
                .iter()
                .find(|e| matches!(e.kind, EventKind::Default))
            {
                let cash = default_settlement(contract, event.date, event.cash_amount);
                values[i] = cash;
                bond_values[i] = cash;
                continue;
            }
            let mut value = values[i] - terminal_coupon;
            let mut bond = bond_values[i] - terminal_coupon;
            for event in terminal_events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {}
                    EventKind::Dividend => {}
                    EventKind::IssuerCall {
                        price,
                        notice_days,
                        trigger,
                        ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted_ratio_after,
                            spot,
                            terminal_rf,
                            terminal_borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            diluted_ratio_after * spot,
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if activation > 0.0 {
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let called =
                                    smooth_min(value, effective_call, config.smoothing_width);
                                value = activation * called + (1.0 - activation) * value;
                                bond = activation * called_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_min(value, effective_call, config.smoothing_width);
                                bond = called_bond;
                            }
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = put_notice_days_on(contract, date);
                        let effective_put = effective_put_floor_with_notice(
                            *price,
                            put_notice,
                            terminal_rf,
                            local_hazard,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = smooth_max(value, effective_put, config.smoothing_width);
                                value = activation * put + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_max(value, effective_put, config.smoothing_width);
                                bond = put_bond;
                            }
                        }
                    }
                    EventKind::Default => {
                        value = default_settlement(contract, date, event.cash_amount);
                        bond = value;
                    }
                    EventKind::MandatoryConversion => {
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted_ratio_after * spot,
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spot,
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                    EventKind::CorporateAction(_) => {}
                    EventKind::Reset { price, trigger, .. } if *price > 0.0 => {
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_before,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if conversion_available && activation > 0.0 {
                            let transformed =
                                diluted(ratio_before * (current_conversion_price_before / *price))
                                    * spot;
                            if transformed > value {
                                let reset_val =
                                    smooth_max(value, transformed, config.smoothing_width);
                                value = activation * reset_val + (1.0 - activation) * value;
                                bond *= 1.0 - activation;
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let remaining_years =
                            ((contract.spec.spec.maturity_date - date) as f64 / 365.0).max(0.0);
                        let additional_ratio = match contract.spec.spec.make_whole.as_ref() {
                            Some(rule) => rule.additional_ratio(remaining_years)?,
                            None => 0.0,
                        };
                        let transformed = diluted(ratio_after + additional_ratio) * spot
                            + event.cash_amount.max(0.0);
                        if conversion_available && transformed > value {
                            value = smooth_max(value, transformed, config.smoothing_width);
                            bond = 0.0;
                        }
                    }
                    EventKind::Reset { .. } => {}
                }
            }
            values[i] = (value + terminal_coupon).max(0.0);
            bond_values[i] = (bond + terminal_coupon).clamp(0.0, values[i]);
        }
    }
    let mut ift_model = ift::Model::<N>::new(
        contract,
        market,
        config,
        base_sigma,
        effective_spot,
        use_node_local_operator,
        ift_output
            .as_ref()
            .is_some_and(|output| output.parallel_smile_vega),
        ift_output.as_ref().and_then(|output| output.vega_origin),
    );
    if let Some(law) = jumps.filter(|law| law.has_tangents()) {
        ift_model.seeds = Some(
            law.event_seeds(market, (maturity - 1.0 / 365.0).max(0.0), maturity)
                .map(|row| std::array::from_fn(|j| row[j])),
        );
    }
    let mut tangents = if ift_output.is_some() || jumps.is_some_and(|law| law.has_tangents()) {
        let rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
        let borrow = market.borrow_rate(maturity).unwrap_or(0.0)
            + market
                .cross_currency
                .map_or(0.0, |fx| fx.effective_carry_adjustment(rf, base_sigma));
        Some(ift::Tangents::<N, B>::terminal(
            &ift_model,
            &spots,
            terminal_cash,
            terminal_coupon,
            terminal_base_ratio,
            terminal_conversion_allowed,
            terminal_date,
            rf,
            borrow,
            market.hazard_rate(maturity).max(0.0),
        )?)
    } else {
        None
    };
    if let (Some(tape), Some(date)) = (reset_tape, terminal_date) {
        tape.select(
            date,
            &spots,
            &mut values,
            &mut bond_values,
            tangents.as_mut(),
            config.future_trigger_mode,
            &ift_model,
        )?;
    }
    let mut affine_boundary_state =
        if jumps.is_none() && config.boundary_policy == AfvBoundaryPolicy::Asymptotic {
            Some(ift::AffineBoundary::new(
                &spots,
                &values,
                &bond_values,
                tangents.as_ref(),
            ))
        } else {
            None
        };
    if let Some(boundary) = &mut affine_boundary_state {
        boundary.admit_terminal(
            &ift_model,
            terminal_date,
            terminal_coupon,
            terminal_cash,
            terminal_base_ratio,
            terminal_conversion_allowed,
        );
    }
    let mut tri_l = vec![0.0; m];
    let mut tri_d = vec![0.0; m];
    let mut tri_u = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut bond_rhs = vec![0.0; m];
    let mut scratch_c = vec![0.0; m];
    let mut scratch_d = vec![0.0; m];
    let mut next = vec![0.0; m];
    let mut next_bond = vec![0.0; m];

    for substep in substeps.iter().rev() {
        let left_time = substep.left;
        let right_time = substep.right;
        let dt = right_time - left_time;
        let mid_time = (left_time + right_time) * 0.5;
        let rf = market.instantaneous_rate(left_time, right_time);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left_time, right_time)
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.average_borrow_rate(left_time, right_time)
        };
        let hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        if ![rf, borrow, hazard].iter().all(|v| v.is_finite()) {
            return Err(CbPricingError::Market(
                crate::errors::CbMarketError::InvalidMarketInput(
                    "nonfinite interval curve input".into(),
                ),
            ));
        }
        let theta = substep.theta;
        let theta_dt = theta * dt;
        let one_minus_theta_dt = (1.0 - theta) * dt;
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let ratio_after = terms_after.1;
        let diluted_ratio_after = diluted(ratio_after);
        let mu = (rf - borrow) - half_variance;
        let constant_operator = uniform_log_operator(a_diff, mu * inv_2dx, mu * inv_dx, rf, hazard);
        let cash_recovery = recovery * principal_schedule.at(left_time);
        if let Some(boundary) = &mut affine_boundary_state {
            boundary.advance(
                &ift_model,
                dt,
                rf,
                borrow,
                hazard,
                diluted_ratio_after,
                principal_schedule.at(left_time),
            );
        }

        if let Some(jumps) = jumps {
            if jumps.has_tangents() {
                ift_model.seeds = Some(
                    jumps
                        .event_seeds(market, left_time, right_time)
                        .map(|row| std::array::from_fn(|j| row[j])),
                );
            }
            if let Some(tangents) = tangents.as_mut() {
                tangents.jump_transport(
                    &ift_model,
                    jumps,
                    &spots,
                    &values,
                    &bond_values,
                    &mut next,
                    &mut next_bond,
                    dt,
                    rf,
                    borrow,
                    hazard,
                    sigma,
                    principal_schedule.at(left_time),
                )?;
            } else {
                jumps.transport(
                    &spots,
                    &values,
                    &bond_values,
                    &mut next,
                    &mut next_bond,
                    dt,
                    rf,
                    borrow,
                    hazard,
                    sigma,
                    cash_recovery,
                )?;
            }
        } else {
            for i in 0..m {
                let hazard_i = config
                    .jdcev
                    .map_or(hazard, |params| params.local_hazard(spots[i], hazard));
                if i == 0 || i + 1 == m {
                    let (lower, diagonal, upper, weight) = boundary_row(
                        config.boundary_policy,
                        i == 0,
                        theta_dt,
                        one_minus_theta_dt,
                        rf + hazard_i,
                    );
                    tri_l[i] = lower;
                    tri_d[i] = diagonal;
                    tri_u[i] = upper;
                    rhs[i] = weight * values[i];
                    bond_rhs[i] = weight * bond_values[i];
                    if let Some(boundary) = &affine_boundary_state {
                        let (value, cash) = boundary.edge(i != 0);
                        tri_d[i] = 1.0;
                        rhs[i] = value.val;
                        bond_rhs[i] = cash.val;
                    }
                    continue;
                }
                let ((left, right, diagonal), source, bond_source) = if use_node_local_operator {
                    let base_s = node_base_sigma(mid_time, spots[i]);
                    let sigma_i = config
                        .jdcev
                        .map_or(base_s, |params| params.local_volatility(spots[i], base_s));
                    let half_var_i = 0.5 * sigma_i * sigma_i;
                    let comp_drift = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        hazard_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu_i = (rf - borrow + comp_drift) - half_var_i;
                    let operator = if let Some(grid) = custom_log_grid {
                        let h_minus = grid[i] - grid[i - 1];
                        let h_plus = grid[i + 1] - grid[i];
                        let span = h_minus + h_plus;
                        let sigma_sq = sigma_i * sigma_i;
                        let a_minus = sigma_sq / (h_minus * span);
                        let a_plus = sigma_sq / (h_plus * span);
                        let (q_down, q_up) =
                            if mu_i.abs() <= (sigma_sq / h_plus).min(sigma_sq / h_minus) {
                                (a_minus - mu_i / span, a_plus + mu_i / span)
                            } else if mu_i >= 0.0 {
                                (a_minus, a_plus + mu_i / h_plus)
                            } else {
                                (a_minus - mu_i / h_minus, a_plus)
                            };
                        let q_down = q_down.max(0.0);
                        let q_up = q_up.max(0.0);
                        (q_down, q_up, -(q_down + q_up) - rf - hazard_i)
                    } else {
                        uniform_log_operator(
                            half_var_i * inv_dx2,
                            mu_i * inv_2dx,
                            mu_i * inv_dx,
                            rf,
                            hazard_i,
                        )
                    };
                    let equity = diluted_ratio_after * (1.0 - equity_loss) * spots[i];
                    let (payoff, bond_payoff) =
                        if default_policy == DefaultResolutionPolicy::StockSettlement {
                            (equity, 0.0)
                        } else {
                            (cash_recovery.max(equity), cash_recovery)
                        };
                    (
                        operator,
                        dt * hazard_i * payoff,
                        dt * hazard_i * bond_payoff,
                    )
                } else {
                    let source = dt * hazard * cash_recovery;
                    (constant_operator, source, source)
                };
                tri_l[i] = -theta_dt * left;
                tri_d[i] = 1.0 - theta_dt * diagonal;
                tri_u[i] = -theta_dt * right;
                let continuation = |old: &[f64], source| {
                    if theta < 1.0 {
                        (1.0 + one_minus_theta_dt * diagonal) * old[i]
                            + one_minus_theta_dt * (left * old[i - 1] + right * old[i + 1])
                            + source
                    } else {
                        old[i] + source
                    }
                };
                rhs[i] = continuation(&values, source);
                bond_rhs[i] = continuation(&bond_values, bond_source);
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut next,
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut next_bond,
            )?;
            if let Some(tangents) = tangents.as_mut() {
                tangents.step(
                    &ift_model,
                    &spots,
                    dx,
                    dt,
                    theta,
                    rf,
                    borrow,
                    hazard,
                    diluted_ratio_after,
                    principal_schedule.at(left_time),
                    &values,
                    &bond_values,
                    &next,
                    &next_bond,
                    &tri_l,
                    &tri_d,
                    &scratch_c,
                    &mut scratch_d,
                    affine_boundary_state.as_ref(),
                )?;
            }
        }
        if !substep.project {
            values.copy_from_slice(&next);
            bond_values.copy_from_slice(&next_bond);
            continue;
        }
        let terms_before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
        let ratio_before = terms_before.1;
        let current_conversion_price_before = terms_before.0;
        let current_conversion_price_after = terms_after.0;
        let conversion_available =
            contract.conversion_is_available(conversion_eligibility_date(contract, left_time));
        let events = date.map(|d| contract.events_on(d)).unwrap_or(&[]);
        let action_date = contract
            .valuation_date
            .add_days((left_time * 365.0).round() as i32);
        let actions = if left_time > 0.0
            && (action_date - contract.valuation_date) as f64 / 365.0 == left_time
        {
            crate::resolve::passive_actions_on(contract, market, action_date)
        } else {
            Vec::new()
        };
        // A market-only dividend knot retains the legacy pre-dividend
        // election side; resolved contractual closes use post-action exercise.
        let market_only_exercise = date.is_none() && !actions.is_empty();
        let pre_action_available = market_only_exercise && conversion_available;
        let conversion_available = conversion_available && !market_only_exercise;
        let conversion_ratio = diluted_ratio_after;
        if let Some(tangents) = tangents.as_mut() {
            tangents.project(
                &ift_model,
                &spots,
                &next,
                &next_bond,
                date,
                conversion_date,
                conversion_available,
                rf,
                borrow,
                hazard,
                0.0,
            )?;
        }
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let carry_rate = rf - borrow;
        let coupon = crate::resolve::common_due_cash(contract, events);
        let mandatory = events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        for i in 0..m {
            let base_s = node_base_sigma(left_time, spots[i]);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spots[i], base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spots[i], hazard));
            if let Some(event) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
                let cash = default_settlement(contract, event.date, event.cash_amount);
                next[i] = cash;
                next_bond[i] = cash;
                continue;
            }
            let mut value = next[i];
            let mut bond = next_bond[i];
            let exercise_winner = if has_exercise_event {
                date.and_then(|event_date| {
                    exercise_winner(
                        contract,
                        event_date,
                        spots[i],
                        current_conversion_price_after,
                        config.future_trigger_mode,
                    )
                })
            } else {
                None
            };
            for event in events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon => {}
                    EventKind::Redemption => {
                        if !crate::resolve::is_common_due_cash(contract, event) {
                            value += event.cash_amount;
                            bond += event.cash_amount;
                        }
                    }
                    EventKind::IssuerCall {
                        price,
                        notice_days,
                        trigger,
                        ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted_ratio_after,
                            spots[i],
                            rf,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spots[i],
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            diluted_ratio_after * spots[i],
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let called = smooth_min(value, effective_call, config.smoothing_width);
                            value = activation * called + (1.0 - activation) * value;
                            bond = activation * called_bond + (1.0 - activation) * bond;
                        } else if activation > 0.0 {
                            value = smooth_min(value, effective_call, config.smoothing_width);
                            bond = called_bond;
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = date.map_or(0, |d| put_notice_days_on(contract, d));
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spots[i],
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = smooth_max(value, effective_put, config.smoothing_width);
                                value = activation * put + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_max(value, effective_put, config.smoothing_width);
                                bond = put_bond;
                            }
                        }
                    }
                    EventKind::Default => {
                        let recovery_cash =
                            default_settlement(contract, event.date, event.cash_amount);
                        value = recovery_cash;
                        bond = recovery_cash;
                    }
                    EventKind::Dividend | EventKind::CorporateAction(_) => {}
                    EventKind::Reset { price, trigger, .. } => {
                        if conversion_available && *price > 0.0 {
                            let activation = trigger_event_probability_for_event(
                                trigger.as_ref(),
                                event,
                                contract,
                                event.date,
                                spots[i],
                                current_conversion_price_before,
                                carry_rate,
                                local_sigma,
                                config.future_trigger_mode,
                                afv_max_trigger_states(config),
                            )?;
                            if activation > 0.0 {
                                let transformed = diluted(
                                    ratio_before * (current_conversion_price_before / *price),
                                ) * spots[i];
                                if transformed > value {
                                    let reset_val =
                                        smooth_max(value, transformed, config.smoothing_width);
                                    value = activation * reset_val + (1.0 - activation) * value;
                                    bond *= 1.0 - activation;
                                }
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let additional_ratio = match (date, contract.spec.spec.make_whole.as_ref())
                        {
                            (Some(event_date), Some(rule)) => {
                                let remaining_years =
                                    ((contract.spec.spec.maturity_date - event_date) as f64
                                        / 365.0)
                                        .max(0.0);
                                rule.additional_ratio(remaining_years)?
                            }
                            _ => 0.0,
                        };
                        let transformed = diluted(ratio_after + additional_ratio) * spots[i]
                            + event.cash_amount.max(0.0);
                        if conversion_available && transformed > value {
                            value = smooth_max(value, transformed, config.smoothing_width);
                            bond = 0.0;
                        }
                    }
                    EventKind::MandatoryConversion => {
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted_ratio_after * spots[i],
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spots[i],
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                }
            }
            for event in events {
                match &event.kind {
                    EventKind::IssuerCall {
                        price, notice_days, ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted_ratio_after,
                            spots[i],
                            rf,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        obstacle_residual =
                            obstacle_residual.max((value - effective_call).max(0.0));
                    }
                    EventKind::HolderPut { price, trigger, .. }
                        if trigger.as_ref().is_none_or(|rule| {
                            put_trigger_is_active(
                                Some(rule),
                                contract,
                                spots[i],
                                current_conversion_price_after,
                                config.future_trigger_mode,
                            )
                        }) =>
                    {
                        let put_notice = date.map_or(0, |d| put_notice_days_on(contract, d));
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                        obstacle_residual = obstacle_residual.max((effective_put - value).max(0.0));
                    }
                    _ => {}
                }
            }
            let conversion = conversion_ratio * spots[i];
            if !mandatory && config.mandatory_terms.is_none() && conversion_available {
                let pre_obstacle = value;
                value = smooth_max(value, conversion, config.smoothing_width);
                if conversion > pre_obstacle {
                    bond = 0.0;
                }
                obstacle_residual = obstacle_residual.max((conversion - value).max(0.0));
            }
            next[i] = (value + coupon).max(0.0);
            next_bond[i] = (bond + coupon).clamp(0.0, next[i]);
        }
        if let (Some(tape), Some(date)) = (reset_tape, date) {
            tape.select(
                date,
                &spots,
                &mut next,
                &mut next_bond,
                tangents.as_mut(),
                config.future_trigger_mode,
                &ift_model,
            )?;
        }
        if !events.iter().any(|e| matches!(e.kind, EventKind::Default)) {
            for action in actions.iter().rev() {
                if let Some(tangents) = tangents.as_mut() {
                    tangents.corporate_action_jump(&ift_model, &spots, action, &next, &next_bond);
                }
                let cash = events
                    .iter()
                    .find(|e| {
                        e.source_id == action.source_id()
                            && matches!(e.kind, EventKind::CorporateAction(_))
                    })
                    .map_or(0.0, |e| e.cash_amount);
                apply_corporate_action_jump(action, cash, &spots, &mut next, &mut next_bond);
            }
        }
        if pre_action_available {
            if let Some(tangents) = tangents.as_mut() {
                tangents.project(
                    &ift_model,
                    &spots,
                    &next,
                    &next_bond,
                    None,
                    conversion_date,
                    true,
                    rf,
                    borrow,
                    hazard,
                    0.0,
                )?;
            }
            for i in 0..m {
                let conversion = conversion_ratio * spots[i];
                if conversion > next[i] {
                    next_bond[i] = 0.0;
                }
                next[i] = smooth_max(next[i], conversion, config.smoothing_width);
            }
        }
        if let Some(boundary) = &mut affine_boundary_state {
            boundary.add_cash(coupon);
            let remapped = !actions.is_empty();
            for side in 0..2 {
                let i = if side == 0 { 0 } else { m - 1 };
                let (v, b) = boundary.edge(side != 0);
                if remapped || v.val != next[i] || b.val != next_bond[i] {
                    boundary.resync(side, &next, &next_bond, tangents.as_ref());
                }
            }
        }
        values.copy_from_slice(&next);
        bond_values.copy_from_slice(&next_bond);
    }
    if let (Some(output), Some(tangents)) = (ift_output.as_deref_mut(), tangents.as_ref()) {
        let (v, b) = tangents.result(mid);
        let gamma = ((values[mid + 1] - 2.0 * values[mid] + values[mid - 1]) / (dx * dx)
            - (values[mid + 1] - values[mid - 1]) / (2.0 * dx))
            / effective_spot.powi(2);
        let vanna = (tangents.result(mid + 1).0[1] - tangents.result(mid - 1).0[1])
            / (2.0 * dx * market.spot);
        output.derivatives = (v, b, gamma, vanna);
        output.encountered_tie_lanes =
            std::array::from_fn(|j| ift_model.kink_lanes.get().get(j).copied().unwrap_or(false));
    }
    let (total, floor) = custom_log_grid.map_or((values[mid], bond_values[mid]), |grid| {
        (
            interpolate_grid(grid, &values, 0.0),
            interpolate_grid(grid, &bond_values, 0.0),
        )
    });
    let recovery_conservation_error = crate::resolve::recovery_conservation_error(contract);
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let trigger_approximation =
        crate::conformance::trigger_approximation_reason(contract, config.future_trigger_mode);
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: if trigger_approximation.is_some() || has_notice_period || has_clean_exercise {
            CapabilityStatus::Approximation
        } else {
            CapabilityStatus::Supported
        },
        mode: "event-adapter-fixed-coupon-hard-call".into(),
        details: {
            let mut details =
                vec!["event transforms are applied on the resolved PDE time grid".into()];
            if let Some(reason) = trigger_approximation {
                details.push(reason.into());
            }
            details
        },
    };
    if use_smile {
        diagnostics
            .capability
            .details
            .push("vol-surface:smile".into());
    }
    if local_variance.is_some() {
        diagnostics
            .capability
            .details
            .push("local-variance:sampled".into());
    }
    diagnostics.convergence = ConvergenceReport {
        grid_sizes: vec![m],
        time_steps: vec![substeps.len()],
        values: vec![total],
        absolute_errors: vec![0.0],
        stable: obstacle_residual <= request.convergence_tolerance,
        tolerance: request.convergence_tolerance,
        complementarity_residual: obstacle_residual,
        fallback_used: false,
    };
    if request.include_convergence && m >= 31 && nt >= 32 {
        let coarse_config = AfvPdeConfig {
            spot_nodes: (m / 2).max(15) | 1,
            time_steps: (nt / 2).max(8),
            ..*config
        };
        let coarse_request = DiagnosticsRequest {
            include_convergence: false,
            include_probabilities: false,
            include_lattice_summary: false,
            ..*request
        };
        let coarse_grid = custom_log_grid
            .map(|grid| resample_log_grid(grid, coarse_config.spot_nodes.max(15) | 1));
        let coarse = price_afv_pde_core_impl::<N, B>(
            contract,
            market,
            &coarse_config,
            &coarse_request,
            coarse_grid.as_deref(),
            local_variance,
            None,
            solve_count,
            jumps,
            None,
        )?;
        let error = (total - coarse.total_price).abs();
        diagnostics
            .convergence
            .grid_sizes
            .insert(0, coarse_config.spot_nodes);
        diagnostics
            .convergence
            .time_steps
            .insert(0, coarse.diagnostics.convergence.time_steps[0]);
        diagnostics.convergence.values.insert(0, coarse.total_price);
        diagnostics.convergence.absolute_errors.insert(0, error);
        diagnostics.convergence.stable =
            diagnostics.convergence.stable && error <= request.convergence_tolerance;
    }
    if jumps.is_none()
        && config.scheme == AfvPdeScheme::CrankNicolsonRannacher
        && config.fallback_to_implicit
        && !diagnostics.convergence.stable
        && diagnostics.convergence.complementarity_residual
            > request.convergence_tolerance.max(1e-6) * 1_000.0
    {
        let mut fallback_config = *config;
        fallback_config.scheme = AfvPdeScheme::ImplicitEuler;
        fallback_config.fallback_to_implicit = false;
        let mut fallback = price_afv_pde_core(
            contract,
            market,
            &fallback_config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
        )?;
        fallback.diagnostics.convergence.fallback_used = true;
        return Ok(fallback);
    }
    diagnostics.probabilities = ProbabilityDiagnostics::default();
    diagnostics.boundaries = BoundaryDiagnostics {
        policy: match config.boundary_policy {
            AfvBoundaryPolicy::Absorbing => "absorbing",
            AfvBoundaryPolicy::Reflecting => "reflecting",
            AfvBoundaryPolicy::Asymptotic => "asymptotic",
        }
        .into(),
        lower_value: values.first().copied().unwrap_or(0.0),
        upper_value: values.last().copied().unwrap_or(0.0),
        lower_finite: values.first().is_some_and(|value| value.is_finite()),
        upper_finite: values.last().is_some_and(|value| value.is_finite()),
        recovery_conservation_error,
    };
    diagnostics.action_trace = ActionTraceSummary {
        event_state_version: diagnostics.event_state_version.clone(),
        event_count: contract.event_book.events.len(),
        probabilities: diagnostics.probabilities,
    };
    if let (Some(law), Some(tangents)) = (jumps, tangents.as_ref()) {
        law.save_tangents(
            &spots,
            &values,
            &bond_values,
            &tangents.values,
            &tangents.bonds,
            ift_model.kink.get(),
        );
    }
    Ok(AfvPdeResult {
        total_price: total,
        bond_floor: floor,
        equity_value: (total - floor).max(0.0),
        diagnostics,
    })
}

fn interpolation_indices(grid: &[f64], x: f64) -> (usize, usize) {
    if x >= grid[grid.len() - 1] {
        (grid.len() - 1, grid.len() - 1)
    } else {
        let upper = grid.partition_point(|node| *node < x);
        (upper.saturating_sub(1), upper)
    }
}

fn interpolate_grid(grid: &[f64], values: &[f64], x: f64) -> f64 {
    if grid.is_empty() || values.is_empty() || grid.len() != values.len() {
        return 0.0;
    }
    let (lower, upper) = interpolation_indices(grid, x);
    if lower == upper {
        return values[lower];
    }
    let span = grid[upper] - grid[lower];
    if span <= 0.0 || !span.is_finite() {
        return values[lower];
    }
    let weight = (x - grid[lower]) / span;
    values[lower] * (1.0 - weight) + values[upper] * weight
}

fn resample_log_grid(grid: &[f64], target_len: usize) -> Vec<f64> {
    if target_len == 0 || grid.is_empty() {
        return Vec::new();
    }
    if target_len == 1 {
        return vec![grid[0]];
    }
    if grid.len() == target_len {
        return grid.to_vec();
    }
    let scale = (grid.len() - 1) as f64 / (target_len - 1) as f64;
    (0..target_len)
        .map(|index| {
            let position = index as f64 * scale;
            let lower = position.floor() as usize;
            let upper = position.ceil() as usize;
            if lower == upper {
                grid[lower]
            } else {
                let weight = position - lower as f64;
                grid[lower] * (1.0 - weight) + grid[upper] * weight
            }
        })
        .collect()
}

/// Numerical coefficient knots must not replay a nearby dated event.
pub(crate) fn exact_event_date(contract: &ResolvedConvertibleBond, time: f64) -> Option<Date> {
    contract
        .event_grid
        .times
        .binary_search_by(|t| t.total_cmp(&time))
        .ok()
        .and_then(|_| contract.event_date_at_time(time))
}

pub(crate) fn numerical_date(contract: &ResolvedConvertibleBond, time: f64) -> Date {
    exact_event_date(contract, time).unwrap_or_else(|| {
        contract
            .valuation_date
            .add_days((time.max(0.0) * 365.0).round() as i32)
    })
}

/// Open numerical steps must not activate tomorrow's conversion rights.
pub(crate) fn conversion_eligibility_date(contract: &ResolvedConvertibleBond, time: f64) -> Date {
    exact_event_date(contract, time).unwrap_or_else(|| {
        let time = time.max(0.0);
        let mut days = (time * 365.0).floor() as i32;
        // Correct floating multiplication at an exact calendar boundary, never
        // by a tolerance that could grant a future right before its date.
        if days as f64 / 365.0 > time {
            days -= 1;
        } else if days.saturating_add(1) as f64 / 365.0 <= time {
            days = days.saturating_add(1);
        }
        contract.valuation_date.add_days(days)
    })
}

pub(crate) fn conversion_boundary_times(
    contract: &ResolvedConvertibleBond,
    maturity: f64,
) -> Vec<f64> {
    let terms = &contract.spec.spec.conversion;
    if contract
        .spec
        .spec
        .transfer_restrictions
        .conversion_lockup_until
        .is_none()
        && terms.suspension_windows.is_empty()
    {
        return Vec::new();
    }
    conversion_grid_times(contract, maturity)
}

/// Conversion-window knots are part of the legacy lattice and PDE grids.
pub(crate) fn conversion_grid_times(contract: &ResolvedConvertibleBond, maturity: f64) -> Vec<f64> {
    let terms = &contract.spec.spec.conversion;
    let mut dates = vec![
        terms.window_start,
        terms.window_end,
        terms.window_end.add_days(1),
    ];
    if let Some(date) = contract
        .spec
        .spec
        .transfer_restrictions
        .conversion_lockup_until
    {
        dates.extend([date, date.add_days(1)]);
    }
    for window in &terms.suspension_windows {
        dates.extend([
            window.start_date,
            window.end_date,
            window.end_date.add_days(1),
        ]);
    }
    dates
        .into_iter()
        .map(|date| (date - contract.valuation_date) as f64 / 365.0)
        .filter(|time| *time > 0.0 && *time < maturity)
        .collect()
}

/// Post-event principal on an open numerical interval. Dated Default cash is
/// deliberately not involved. Historical redemptions are already in state.
pub(crate) struct IntervalPrincipal(Vec<(f64, f64)>);

impl IntervalPrincipal {
    pub(crate) fn new(contract: &ResolvedConvertibleBond) -> Result<Self, CbPricingError> {
        if !contract.state.outstanding_principal.is_finite()
            || contract.state.outstanding_principal < 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "outstanding principal must be finite and non-negative".into(),
            ));
        }
        let mut redemptions = Vec::new();
        for event in &contract.event_book.events {
            if event.date <= contract.valuation_date || !matches!(event.kind, EventKind::Redemption)
            {
                continue;
            }
            if let Some(fraction) = contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .find_map(|action| match action {
                    CorporateAction::PartialRedemption {
                        fraction,
                        source_id,
                        ..
                    } if *source_id == event.source_id => Some(*fraction),
                    _ => None,
                })
            {
                redemptions.push((
                    (event.date - contract.valuation_date) as f64 / 365.0,
                    fraction,
                ));
            }
        }
        redemptions.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Also protect manually assembled resolved contracts from ambiguous cash/principal.
        if redemptions.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(CbPricingError::UnsupportedClause(
                "colliding partial redemptions require reconciled principal settlement".into(),
            ));
        }
        let mut principal = contract.state.outstanding_principal;
        let mut schedule = vec![(0.0, principal)];
        for (time, fraction) in redemptions {
            principal *= 1.0 - fraction;
            schedule.push((time, principal.max(0.0)));
        }
        Ok(Self(schedule))
    }

    pub(crate) fn at(&self, left: f64) -> f64 {
        let index = self.0.partition_point(|&(time, _)| time <= left);
        self.0[index.saturating_sub(1)].1
    }
}

/// Integral of exp(-a t) and its derivative, stable also at a = 0.
pub(crate) fn recovery_annuity(a: f64, dt: f64) -> (f64, f64) {
    let x = a * dt;
    if x.abs() < 1e-4 {
        (
            dt * (1.0 + x * (-0.5 + x * (1.0 / 6.0 + x * (-1.0 / 24.0 + x / 120.0)))),
            dt * dt * (-0.5 + x * (1.0 / 3.0 + x * (-1.0 / 8.0 + x / 30.0))),
        )
    } else {
        (-(-x).exp_m1() / a, ((1.0 + x) * (-x).exp() - 1.0) / (a * a))
    }
}

pub(crate) struct PdeSubstep {
    pub(crate) left: f64,
    pub(crate) right: f64,
    theta: f64,
    pub(crate) project: bool,
}

pub(crate) fn pde_substeps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    times: &[f64],
    scheme: AfvPdeScheme,
) -> Vec<PdeSubstep> {
    let maturity = *times.last().unwrap_or(&0.0);
    let mut restarts = conversion_boundary_times(contract, maturity);
    restarts.push(maturity);
    restarts.extend(
        market
            .dividends
            .iter()
            .map(|d| (d.date - contract.valuation_date) as f64 / 365.0),
    );
    for date in &contract.event_grid.dates {
        if contract.events_on(*date).iter().any(|e| {
            !matches!(
                e.kind,
                EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
            )
        }) {
            restarts.push((*date - contract.valuation_date) as f64 / 365.0);
        }
    }
    // Use resolved window edges (including adjusted/protected dates), not every
    // daily American projection or a raw weekend endpoint.
    for (prefix, count) in [
        ("issuer-call", contract.spec.spec.issuer_calls.len()),
        ("holder-put", contract.spec.spec.holder_puts.len()),
    ] {
        for index in 0..count {
            let source = format!("{prefix}-{index}-");
            let mut previous = None;
            for event in contract
                .event_book
                .events
                .iter()
                .filter(|e| e.source_id.starts_with(&source))
            {
                if let Some(date) = previous {
                    let next_close = contract
                        .future_exchange_dates
                        .partition_point(|d| *d <= date);
                    if contract
                        .future_exchange_dates
                        .get(next_close)
                        .is_some_and(|d| *d < event.date)
                    {
                        // Waivers/cooldowns create interior obstacle-window edges.
                        restarts.push((date - contract.valuation_date) as f64 / 365.0);
                        restarts.push((event.date - contract.valuation_date) as f64 / 365.0);
                    }
                } else {
                    restarts.push((event.date - contract.valuation_date) as f64 / 365.0);
                }
                previous = Some(event.date);
            }
            if let Some(date) = previous {
                restarts.push((date - contract.valuation_date) as f64 / 365.0);
            }
        }
    }
    restarts.sort_by(f64::total_cmp);
    restarts.dedup();
    let mut steps = Vec::with_capacity(times.len());
    for w in times.windows(2) {
        let cn = scheme == AfvPdeScheme::CrankNicolsonRannacher;
        let restart = cn && restarts.binary_search_by(|t| t.total_cmp(&w[1])).is_ok();
        let mid = w[0] + 0.5 * (w[1] - w[0]);
        if restart && mid > w[0] && mid < w[1] {
            steps.push(PdeSubstep {
                left: w[0],
                right: mid,
                theta: 1.0,
                project: true,
            });
            steps.push(PdeSubstep {
                left: mid,
                right: w[1],
                theta: 1.0,
                project: false,
            });
        } else {
            steps.push(PdeSubstep {
                left: w[0],
                right: w[1],
                theta: if cn && !restart { 0.5 } else { 1.0 },
                project: true,
            });
        }
    }
    steps
}

pub(crate) fn pde_time_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    maturity: f64,
    steps: usize,
) -> Result<Vec<f64>, CbPricingError> {
    if !maturity.is_finite()
        || maturity <= 0.0
        || steps == 0
        || contract
            .event_grid
            .times
            .iter()
            .any(|t| !t.is_finite() || *t < 0.0 || *t > maturity)
    {
        return Err(CbPricingError::InvalidRequest(
            "PDE numerical times must be finite and within the positive horizon".into(),
        ));
    }
    let mut times = (0..=steps)
        .map(|index| {
            if index == steps {
                maturity
            } else {
                maturity * index as f64 / steps as f64
            }
        })
        .collect::<Vec<_>>();
    times.extend(contract.event_grid.times.iter().copied());
    times.extend(conversion_grid_times(contract, maturity));
    times.extend(market.curve_knot_times(maturity));
    times.extend(
        market
            .dividends
            .iter()
            .map(|dividend| (dividend.date - contract.valuation_date) as f64 / 365.0)
            .filter(|time| *time > 0.0 && *time < maturity),
    );
    times.sort_by(f64::total_cmp);
    times.dedup();
    Ok(times)
}

pub(crate) fn continuation_action(kind: &EventKind) -> Option<&CorporateAction> {
    match kind {
        EventKind::CorporateAction(action)
            if !matches!(
                action,
                CorporateAction::DownwardReset { .. }
                    | CorporateAction::PartialRedemption { .. }
                    | CorporateAction::Dividend { .. }
            ) =>
        {
            Some(action)
        }
        _ => None,
    }
}

pub(crate) fn apply_corporate_action_jumps(
    contract: &ResolvedConvertibleBond,
    date: Date,
    spots: &[f64],
    values: &mut [f64],
    bonds: &mut [f64],
) {
    // Pullbacks compose in the reverse of the resolved forward event order.
    for event in contract.events_on(date).iter().rev() {
        if let Some(action) = continuation_action(&event.kind) {
            apply_corporate_action_jump(action, event.cash_amount, spots, values, bonds);
        }
    }
}

pub(crate) fn apply_corporate_action_jump(
    action: &CorporateAction,
    cash: f64,
    spots: &[f64],
    values: &mut [f64],
    bonds: &mut [f64],
) {
    let old_v = values.to_vec();
    let old_b = bonds.to_vec();
    for (i, spot) in spots.iter().enumerate() {
        let target = corporate_action_spot(*spot, action);
        values[i] = low_spot_value(spots, &old_v, old_b[0], target) + cash;
        bonds[i] = low_spot_value(spots, &old_b, old_b[0], target) + cash;
    }
}

fn low_spot_value(spots: &[f64], values: &[f64], zero: f64, target: f64) -> f64 {
    if target < spots[0] {
        zero + target.max(0.0) / spots[0] * (values[0] - zero)
    } else {
        interpolate_grid(spots, values, target)
    }
}

fn terminal_spot<T: Real>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    date: Option<Date>,
    mut spot: T,
) -> T {
    let Some(date) = date else {
        return spot;
    };
    for action in crate::resolve::passive_actions_on(contract, market, date) {
        spot = corporate_action_spot(spot, &action);
    }
    spot
}

pub(crate) fn apply_ex_dividend_jump(
    values: &mut [f64],
    bonds: &mut [f64],
    scratch_values: &mut [f64],
    scratch_bonds: &mut [f64],
    spots: &[f64],
    amount: f64,
) {
    if values.is_empty() || values.len() != spots.len() || bonds.len() != values.len() {
        return;
    }
    scratch_values.copy_from_slice(values);
    scratch_bonds.copy_from_slice(bonds);
    let mut right = 1usize;
    for index in 0..values.len() {
        let target = (spots[index] - amount).max(0.0);
        if target < spots[0] {
            // The cash component approximates the zero-stock contractual boundary.
            values[index] = low_spot_value(spots, scratch_values, scratch_bonds[0], target);
            bonds[index] = scratch_bonds[0];
            continue;
        }
        if target >= spots[spots.len() - 1] {
            values[index] = scratch_values[scratch_values.len() - 1];
            bonds[index] = scratch_bonds[scratch_bonds.len() - 1];
            continue;
        }
        while right < spots.len() && spots[right] < target {
            right += 1;
        }
        let upper = right.min(spots.len() - 1);
        let lower = upper.saturating_sub(1);
        let span = spots[upper] - spots[lower];
        let weight = if span > 0.0 {
            (target - spots[lower]) / span
        } else {
            0.0
        };
        values[index] = scratch_values[lower] * (1.0 - weight) + scratch_values[upper] * weight;
        bonds[index] = scratch_bonds[lower] * (1.0 - weight) + scratch_bonds[upper] * weight;
    }
}

/// Signed distance from the central/upwind Peclet boundary.
///
/// The finite-volume stencil changes topology when `|advection| == diffusion`.
/// Keeping this metric next to the selector lets the IFT path certify exactly
/// the same boundary that the primal operator uses.
pub(super) fn w17_peclet_gap<T: Real>(diffusion: T, advection: T) -> T {
    advection.abs() - diffusion
}

fn uniform_log_operator<T: Real>(
    diffusion: T,
    advection: T,
    drift_dx: T,
    rf: T,
    hazard: T,
) -> (T, T, T) {
    if w17_peclet_gap(diffusion, advection).val() <= 0.0 {
        (
            diffusion - advection,
            diffusion + advection,
            -diffusion * 2.0 - rf - hazard,
        )
    } else if drift_dx.val() >= 0.0 {
        (
            diffusion,
            diffusion + drift_dx,
            -diffusion * 2.0 - drift_dx - rf - hazard,
        )
    } else {
        (
            diffusion - drift_dx,
            diffusion,
            -diffusion * 2.0 + drift_dx - rf - hazard,
        )
    }
}

// Lower/diagonal/upper matrix entries and the explicit boundary multiplier.
fn boundary_row<T: Real>(
    policy: AfvBoundaryPolicy,
    lower_edge: bool,
    theta_dt: f64,
    explicit_dt: f64,
    discount: T,
) -> (T, T, T, T) {
    match policy {
        AfvBoundaryPolicy::Absorbing => (T::zero(), T::one(), T::zero(), T::zero()),
        AfvBoundaryPolicy::Reflecting => (
            T::from_f64(if lower_edge { 0.0 } else { -1.0 }),
            T::one(),
            T::from_f64(if lower_edge { -1.0 } else { 0.0 }),
            T::zero(),
        ),
        AfvBoundaryPolicy::Asymptotic => (
            T::zero(),
            T::one() + discount * theta_dt,
            T::zero(),
            T::one() - discount * explicit_dt,
        ),
    }
}

fn solve_tridiagonal_factor(
    lower: &[f64],
    diagonal: &mut [f64],
    upper: &[f64],
    rhs: &[f64],
    c_prime: &mut [f64],
    d_prime: &mut [f64],
    result: &mut [f64],
) -> Result<(), CbPricingError> {
    let n = diagonal.len();
    if n == 0
        || lower.len() != n
        || upper.len() != n
        || rhs.len() != n
        || c_prime.len() != n
        || d_prime.len() != n
        || result.len() != n
    {
        return Err(CbPricingError::Solver("tridiagonal dimensions".into()));
    }
    let first = diagonal[0];
    if !first.is_finite() || first.abs() < 1e-14 {
        return Err(CbPricingError::Solver("singular tridiagonal system".into()));
    }
    let inv_first = 1.0 / first;
    diagonal[0] = inv_first;
    c_prime[0] = upper[0] * inv_first;
    for i in 1..n {
        let denominator = diagonal[i] - lower[i] * c_prime[i - 1];
        if !denominator.is_finite() || denominator.abs() < 1e-14 {
            return Err(CbPricingError::Solver("singular tridiagonal system".into()));
        }
        let inv_denom = 1.0 / denominator;
        diagonal[i] = inv_denom;
        c_prime[i] = if i + 1 < n { upper[i] * inv_denom } else { 0.0 };
    }
    solve_tridiagonal_rhs(lower, diagonal, rhs, c_prime, d_prime, result)
}

fn solve_tridiagonal_rhs(
    lower: &[f64],
    inv_denom: &[f64],
    rhs: &[f64],
    c_prime: &[f64],
    d_prime: &mut [f64],
    result: &mut [f64],
) -> Result<(), CbPricingError> {
    let n = inv_denom.len();
    if n == 0
        || lower.len() != n
        || rhs.len() != n
        || c_prime.len() != n
        || d_prime.len() != n
        || result.len() != n
    {
        return Err(CbPricingError::Solver("tridiagonal dimensions".into()));
    }
    d_prime[0] = rhs[0] * inv_denom[0];
    for i in 1..n {
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) * inv_denom[i];
    }
    result[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        result[i] = d_prime[i] - c_prime[i] * result[i + 1];
    }
    if result.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(())
}

fn smooth_max(left: f64, right: f64, width: f64) -> f64 {
    if width <= 0.0 {
        left.max(right)
    } else {
        let difference = left - right;
        0.5 * (left + right + (difference * difference + width * width).sqrt())
    }
}

fn smooth_min(left: f64, right: f64, width: f64) -> f64 {
    if width <= 0.0 {
        left.min(right)
    } else {
        let difference = left - right;
        0.5 * (left + right - (difference * difference + width * width).sqrt())
    }
}

/// Configuration for the two-dimensional Heston stochastic-volatility CB PDE.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HestonCbConfig {
    pub spot_nodes: usize,
    pub variance_states: usize,
    pub time_steps: usize,
    pub mean_reversion_kappa: f64,
    pub long_run_variance_theta: f64,
    pub vol_of_vol_xi: f64,
    pub spot_vol_correlation_rho: f64,
    pub grid_std_devs: f64,
    pub future_trigger_mode: FutureTriggerMode,
    pub enable_extended_clauses: bool,
    pub jdcev: Option<JdcevParams>,
    pub dilution: Option<DilutionTerms>,
    pub mandatory_terms: Option<MandatoryConversionTerms>,
}

impl Default for HestonCbConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 41,
            variance_states: 5,
            time_steps: 32,
            mean_reversion_kappa: 2.0,
            long_run_variance_theta: 0.04,
            vol_of_vol_xi: 0.30,
            spot_vol_correlation_rho: -0.50,
            grid_std_devs: 4.0,
            future_trigger_mode: FutureTriggerMode::FrozenTriggerStatus,
            enable_extended_clauses: true,
            jdcev: None,
            dilution: None,
            mandatory_terms: None,
        }
    }
}

/// Heston PDE price together with a flat-volatility control and sensitivities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HestonCbResult {
    pub report: AfvPdeResult,
    pub baseline_flat_vol_clean_price: f64,
    pub stochastic_vol_adjustment: f64,
    pub vol_of_vol_vega: f64,
    pub spot_vol_correlation_vanna: f64,
    pub variance_grid: Vec<f64>,
}

pub(crate) fn validate_heston_config(config: &HestonCbConfig) -> Result<(), CbPricingError> {
    if !(9..=255).contains(&config.spot_nodes) || config.spot_nodes % 2 == 0 {
        return Err(CbPricingError::InvalidRequest(
            "Heston spot_nodes must be odd and in [9, 255]".into(),
        ));
    }
    if !(3..=31).contains(&config.variance_states) || config.variance_states % 2 == 0 {
        return Err(CbPricingError::InvalidRequest(
            "Heston variance_states must be odd and in [3, 31]".into(),
        ));
    }
    if config
        .spot_nodes
        .checked_mul(config.variance_states)
        .and_then(|n| n.checked_mul(config.time_steps))
        .is_none_or(|n| n > 4_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "Heston state/time grid exceeds resource bound".into(),
        ));
    }
    if !(4..=2_000).contains(&config.time_steps) {
        return Err(CbPricingError::InvalidRequest(
            "Heston time_steps must be in [4, 2_000]".into(),
        ));
    }
    if !config.mean_reversion_kappa.is_finite() || config.mean_reversion_kappa <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "Heston mean_reversion_kappa must be finite and positive".into(),
        ));
    }
    if !config.long_run_variance_theta.is_finite() || config.long_run_variance_theta <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "Heston long_run_variance_theta must be finite and positive".into(),
        ));
    }
    if !config.vol_of_vol_xi.is_finite() || config.vol_of_vol_xi < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "Heston vol_of_vol_xi must be finite and non-negative".into(),
        ));
    }
    if !config.spot_vol_correlation_rho.is_finite()
        || !(-0.95..=0.95).contains(&config.spot_vol_correlation_rho)
    {
        return Err(CbPricingError::InvalidRequest(
            "Heston spot_vol_correlation_rho must be finite and in [-0.95, 0.95]".into(),
        ));
    }
    if !config.grid_std_devs.is_finite() || !(2.0..=8.0).contains(&config.grid_std_devs) {
        return Err(CbPricingError::InvalidRequest(
            "Heston grid_std_devs must be finite and in [2, 8]".into(),
        ));
    }
    if let Some(jdcev) = config.jdcev.as_ref() {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
    }
    Ok(())
}

fn heston_variance_grid(config: &HestonCbConfig, initial_variance: f64, maturity: f64) -> Vec<f64> {
    let states = config.variance_states;
    if config.vol_of_vol_xi == 0.0
        && (initial_variance - config.long_run_variance_theta).abs() <= 1e-12
        && initial_variance > 0.0
    {
        return (0..states)
            .map(|i| initial_variance * (0.5 + i as f64 / (states - 1) as f64))
            .collect();
    }
    let reference = initial_variance
        .max(config.long_run_variance_theta)
        .max(1e-4);
    let upper = (reference + 4.0 * config.vol_of_vol_xi * (reference * maturity.max(0.25)).sqrt())
        .max(2.5 * reference);
    (0..states)
        .map(|i| upper * i as f64 / (states - 1) as f64)
        .collect()
}

fn heston_variance_generator(
    config: &HestonCbConfig,
    variance_grid: &[f64],
    initial_variance: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let states = variance_grid.len();
    let mut lower = vec![0.0; states];
    let mut diagonal = vec![0.0; states];
    let mut upper = vec![0.0; states];
    if states < 2
        || (config.vol_of_vol_xi == 0.0
            && (initial_variance - config.long_run_variance_theta).abs() <= 1e-12)
    {
        return (lower, diagonal, upper);
    }
    let dv = (variance_grid[1] - variance_grid[0]).abs().max(1e-12);
    for index in 0..states {
        let variance = variance_grid[index].max(0.0);
        let drift = config.mean_reversion_kappa * (config.long_run_variance_theta - variance);
        let diffusion = 0.5 * config.vol_of_vol_xi * config.vol_of_vol_xi * variance / (dv * dv);
        let advection = 0.5 * drift / dv;
        let (down, up) = if advection.abs() <= diffusion {
            (diffusion - advection, diffusion + advection)
        } else {
            (
                diffusion + (-drift / dv).max(0.0),
                diffusion + (drift / dv).max(0.0),
            )
        };
        if index > 0 {
            lower[index] = down;
        }
        if index + 1 < states {
            upper[index] = up;
        }
        diagonal[index] = -(lower[index] + upper[index]);
    }
    if states >= 2 {
        diagonal[0] = -upper[0];
        diagonal[states - 1] = -lower[states - 1];
    }
    (lower, diagonal, upper)
}

fn heston_event_projection_config(config: &HestonCbConfig) -> TwoFactorCbConfig {
    TwoFactorCbConfig {
        spot_nodes: config.spot_nodes,
        rate_states: config.variance_states,
        time_steps: config.time_steps,
        rate_mean_reversion: 1.0,
        rate_volatility: 0.0,
        equity_rate_correlation: 0.0,
        credit_rate_beta: 0.0,
        equity_credit_correlation: 0.0,
        jdcev: config.jdcev,
        use_volatility_smile: false,
        dilution: config.dilution,
        mandatory_terms: config.mandatory_terms,
    }
}

fn add_heston_mixed_derivative(
    values: &mut [Vec<f64>],
    variance_grid: &[f64],
    spots: &[f64],
    config: &HestonCbConfig,
    dt: f64,
    dx: f64,
) {
    if config.vol_of_vol_xi == 0.0 || config.spot_vol_correlation_rho == 0.0 {
        return;
    }
    let source = values.to_vec();
    let dv = variance_grid[1] - variance_grid[0];
    for j in 1..variance_grid.len() - 1 {
        let variance = variance_grid[j];
        let scale = dt * config.spot_vol_correlation_rho * config.vol_of_vol_xi * variance
            / (4.0 * dx * dv);
        for i in 1..spots.len() - 1 {
            let leverage = config.jdcev.map_or(1.0, |params| {
                if variance > 0.0 {
                    params.local_volatility(spots[i], variance.sqrt()) / variance.sqrt()
                } else {
                    0.0
                }
            });
            let cross = source[j + 1][i + 1] - source[j + 1][i - 1] - source[j - 1][i + 1]
                + source[j - 1][i - 1];
            values[j][i] += scale * leverage * cross;
        }
    }
}

/// Genuine two-factor Heston/TF finite-difference core.  The spot and
/// variance directions are implicit and the spot/variance correlation is an
/// explicit mixed derivative, followed by the shared event-obstacle resolver.
fn heston_core_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &HestonCbConfig,
) -> Result<(AfvPdeResult, Vec<f64>), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }

    let base_sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility.max(0.0));
    let sigma_0 = market.effective_volatility(base_sigma);
    let initial_variance = sigma_0 * sigma_0;
    if !sigma_0.is_finite() || sigma_0 < 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "effective equity volatility must be finite and non-negative".into(),
            ),
        ));
    }
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let variance_grid = heston_variance_grid(config, initial_variance, maturity);
    if variance_grid
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(CbPricingError::Solver(
            "Heston variance grid is invalid".into(),
        ));
    }
    let (variance_lower, variance_diagonal, variance_upper) =
        heston_variance_generator(config, &variance_grid, initial_variance);
    let effective_spot = if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    };
    if !effective_spot.is_finite() || effective_spot <= 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "effective spot must be finite and positive".into(),
            ),
        ));
    }
    let m = config.spot_nodes;
    let states = config.variance_states;
    let dx = 2.0 * config.grid_std_devs / (m - 1) as f64;
    let x_nodes = (0..m)
        .map(|index| -config.grid_std_devs + index as f64 * dx)
        .collect::<Vec<_>>();
    let spots = x_nodes
        .iter()
        .map(|x| effective_spot * x.exp())
        .collect::<Vec<_>>();
    let principal_schedule = IntervalPrincipal::new(contract)?;
    let times = pde_time_grid(contract, market, maturity, config.time_steps)?;
    if m.checked_mul(states)
        .and_then(|n| n.checked_mul(times.len().saturating_sub(1)))
        .is_none_or(|n| n > 4_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "event-enriched equity/variance grid exceeds resource bound".into(),
        ));
    }
    let dt_values = times
        .windows(2)
        .map(|window| window[1] - window[0])
        .collect::<Vec<_>>();
    if dt_values.is_empty() {
        return Err(CbPricingError::Solver("empty Heston time grid".into()));
    }
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_cash = terminal_date
        .map(|date| {
            let cash: f64 = contract
                .events_on(date)
                .iter()
                .filter_map(|event| match event.kind {
                    EventKind::Coupon | EventKind::Redemption => Some(event.cash_amount),
                    _ => None,
                })
                .sum();
            if cash > 0.0 {
                cash
            } else {
                contract.state.outstanding_principal
            }
        })
        .unwrap_or(contract.state.outstanding_principal);
    let explicit_mandatory_conversion = terminal_date.is_some_and(|date| {
        contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion))
    });
    let mandatory_conversion = explicit_mandatory_conversion || config.mandatory_terms.is_some();
    let terminal_conversion_allowed = terminal_date
        .is_some_and(|date| contract.conversion_is_available(date))
        || mandatory_conversion;
    let terminal_base_ratio = conversion_terms_at(contract, terminal_date, true).1;
    let terminal_ratio = diluted_conversion_ratio(terminal_base_ratio, config.dilution.as_ref());
    let terminal_coupon = terminal_date
        .map(|date| {
            contract
                .events_on(date)
                .iter()
                .filter_map(|event| {
                    crate::resolve::is_common_due_cash(contract, event).then_some(event.cash_amount)
                })
                .sum::<f64>()
        })
        .unwrap_or(0.0);
    let mut values = vec![vec![0.0; m]; states];
    let mut bond_values = vec![vec![0.0; m]; states];
    for variance_slice in 0..states {
        for spot_index in 0..m {
            let spot = terminal_spot(contract, market, terminal_date, spots[spot_index]);
            values[variance_slice][spot_index] =
                if let Some(terms) = config.mandatory_terms.as_ref() {
                    terminal_coupon
                        + terms.mandatory_payoff(
                            contract.state.outstanding_principal,
                            terminal_base_ratio,
                            spot,
                            config.dilution.as_ref(),
                        )
                } else {
                    let conversion = if terminal_conversion_allowed {
                        terminal_ratio * spot
                    } else {
                        f64::NEG_INFINITY
                    };
                    conversion.max(terminal_cash - terminal_coupon) + terminal_coupon
                };
            bond_values[variance_slice][spot_index] = if config.mandatory_terms.is_some()
                || (terminal_conversion_allowed
                    && terminal_ratio * spot > terminal_cash - terminal_coupon)
            {
                terminal_coupon
            } else {
                terminal_cash
            };
        }
    }
    let projection_config = heston_event_projection_config(config);
    let zero_grid = vec![0.0; states];
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = if let Some(terms) = market.cross_currency {
        market.borrow_rate(maturity).unwrap_or(0.0)
            + terms.effective_carry_adjustment(terminal_rf, sigma_0)
    } else {
        market.borrow_rate(maturity).unwrap_or(0.0)
    };
    {
        apply_two_factor_event_projection(
            contract,
            market,
            &projection_config,
            &zero_grid,
            &x_nodes,
            &spots,
            &mut values,
            &mut bond_values,
            terminal_date,
            numerical_date(contract, maturity),
            contract.conversion_is_available(conversion_eligibility_date(contract, maturity)),
            market.hazard_rate(maturity).max(0.0),
            terminal_rf,
            terminal_borrow,
            sigma_0,
            Some(
                &variance_grid
                    .iter()
                    .map(|v| v.max(1e-12).sqrt())
                    .collect::<Vec<_>>(),
            ),
            true,
            config.future_trigger_mode,
        )?;
    }

    let mut next_values = vec![vec![0.0; m]; states];
    let mut next_bonds = vec![vec![0.0; m]; states];
    let mut tri_l = vec![0.0; m];
    let mut tri_d = vec![0.0; m];
    let mut tri_u = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut bond_rhs = vec![0.0; m];
    let mut scratch_c = vec![0.0; m];
    let mut scratch_d = vec![0.0; m];
    let mut spot_result = vec![0.0; m];
    let mut bond_result = vec![0.0; m];
    let mut jump_values = vec![0.0; m];
    let mut jump_bonds = vec![0.0; m];
    let inv_dx = 1.0 / dx;
    let inv_2dx = 0.5 * inv_dx;
    let inv_dx2 = inv_dx * inv_dx;
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let recovery_base = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (recovery_base + 0.25 * (1.0 - recovery_base)).clamp(0.0, 1.0)
    } else {
        recovery_base
    };

    for step in (0..times.len() - 1).rev() {
        let dt = dt_values[step];
        let left_time = times[step];
        let right_time = times[step + 1];
        let rf = market.instantaneous_rate(left_time, right_time);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left_time, right_time)
                + terms.effective_carry_adjustment(rf, sigma_0)
        } else {
            market.average_borrow_rate(left_time, right_time)
        };
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let diluted_ratio_after = diluted_conversion_ratio(terms_after.1, config.dilution.as_ref());
        let base_hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        let cash_recovery = recovery * principal_schedule.at(left_time);

        for variance_index in 0..states {
            let local_variance = variance_grid[variance_index].max(1e-12);
            let local_sigma_base = local_variance.sqrt();
            let bond_rhs_slice = &mut bond_rhs;
            for spot_index in 0..m {
                let spot_i = spots[spot_index];
                let sigma_i = config.jdcev.map_or(local_sigma_base, |params| {
                    params.local_volatility(spot_i, local_sigma_base)
                });
                let local_hazard_i = config.jdcev.map_or(base_hazard, |params| {
                    params.local_hazard(spot_i, base_hazard)
                });
                let hazard_i = local_hazard_i.max(0.0);
                if spot_index == 0 || spot_index + 1 == m {
                    tri_l[spot_index] = 0.0;
                    tri_u[spot_index] = 0.0;
                    tri_d[spot_index] = 1.0 + dt * (rf + hazard_i);
                    rhs[spot_index] = values[variance_index][spot_index];
                    bond_rhs_slice[spot_index] = bond_values[variance_index][spot_index];
                    {
                        let equity = diluted_ratio_after * (1.0 - equity_loss) * spot_i;
                        let payoff = if default_policy == DefaultResolutionPolicy::StockSettlement {
                            equity
                        } else {
                            bond_rhs_slice[spot_index] += dt * hazard_i * cash_recovery;
                            cash_recovery.max(equity)
                        };
                        rhs[spot_index] += dt * hazard_i * payoff;
                    }
                } else {
                    let half_variance = 0.5 * sigma_i * sigma_i;
                    let a_diff = half_variance * inv_dx2;
                    let compensation = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        hazard_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu = rf - borrow + compensation - half_variance;
                    let b_adv = mu * inv_2dx;
                    let (left_operator, right_operator, diagonal_operator) =
                        if b_adv.abs() <= a_diff {
                            (
                                a_diff - b_adv,
                                a_diff + b_adv,
                                -2.0 * a_diff - rf - hazard_i,
                            )
                        } else if mu >= 0.0 {
                            (
                                a_diff,
                                a_diff + mu * inv_dx,
                                -2.0 * a_diff - mu * inv_dx - rf - hazard_i,
                            )
                        } else {
                            (
                                a_diff - mu * inv_dx,
                                a_diff,
                                -2.0 * a_diff + mu * inv_dx - rf - hazard_i,
                            )
                        };
                    let default_payoff = match default_policy {
                        DefaultResolutionPolicy::StockSettlement => {
                            diluted_ratio_after * (1.0 - equity_loss) * spot_i
                        }
                        _ => cash_recovery.max(diluted_ratio_after * (1.0 - equity_loss) * spot_i),
                    };
                    tri_l[spot_index] = -dt * left_operator;
                    tri_u[spot_index] = -dt * right_operator;
                    tri_d[spot_index] = 1.0 - dt * diagonal_operator;
                    rhs[spot_index] =
                        values[variance_index][spot_index] + dt * hazard_i * default_payoff;
                    let default_payoff_bond = match default_policy {
                        DefaultResolutionPolicy::StockSettlement => 0.0,
                        _ => cash_recovery,
                    };
                    bond_rhs_slice[spot_index] = bond_values[variance_index][spot_index]
                        + dt * hazard_i * default_payoff_bond;
                }
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut spot_result,
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut bond_result,
            )?;
            next_values[variance_index].copy_from_slice(&spot_result);
            next_bonds[variance_index].copy_from_slice(&bond_result);
        }

        add_heston_mixed_derivative(&mut next_values, &variance_grid, &spots, config, dt, dx);
        add_heston_mixed_derivative(&mut next_bonds, &variance_grid, &spots, config, dt, dx);

        for spot_index in 0..m {
            let column = next_values
                .iter()
                .map(|slice| slice[spot_index])
                .collect::<Vec<_>>();
            let solved = implicit_rate_slice_solve(
                &column,
                &variance_lower,
                &variance_diagonal,
                &variance_upper,
                dt,
            );
            for variance_index in 0..states {
                next_values[variance_index][spot_index] = solved[variance_index];
            }
            let bond_column = next_bonds
                .iter()
                .map(|slice| slice[spot_index])
                .collect::<Vec<_>>();
            let solved_bond = implicit_rate_slice_solve(
                &bond_column,
                &variance_lower,
                &variance_diagonal,
                &variance_upper,
                dt,
            );
            for variance_index in 0..states {
                next_bonds[variance_index][spot_index] = solved_bond[variance_index];
            }
        }

        let market_time_dividend_amount = market
            .dividends
            .iter()
            .filter(|dividend| {
                (dividend.date - contract.valuation_date) as f64 / 365.0 == left_time
            })
            .map(|dividend| dividend.amount)
            .sum::<f64>();
        let mut dividend_amount = market_time_dividend_amount;
        if let Some(event_date) = date {
            let has_market_entry = market
                .dividends
                .iter()
                .any(|dividend| dividend.date == event_date);
            if !has_market_entry {
                dividend_amount += contract
                    .events_on(event_date)
                    .iter()
                    .filter_map(|event| match event.kind {
                        EventKind::Dividend => Some(event.cash_amount),
                        _ => None,
                    })
                    .sum::<f64>();
            }
        }
        if left_time > 0.0 && date.is_none() && dividend_amount > 0.0 {
            for variance_index in 0..states {
                apply_ex_dividend_jump(
                    &mut next_values[variance_index],
                    &mut next_bonds[variance_index],
                    &mut jump_values,
                    &mut jump_bonds,
                    &spots,
                    dividend_amount,
                );
            }
        }
        apply_two_factor_event_projection(
            contract,
            market,
            &projection_config,
            &zero_grid,
            &x_nodes,
            &spots,
            &mut next_values,
            &mut next_bonds,
            date,
            conversion_date,
            contract.conversion_is_available(conversion_eligibility_date(contract, left_time)),
            base_hazard,
            rf,
            borrow,
            sigma_0,
            Some(
                &variance_grid
                    .iter()
                    .map(|v| v.max(1e-12).sqrt())
                    .collect::<Vec<_>>(),
            ),
            false,
            config.future_trigger_mode,
        )?;
        if let Some(date) = date.filter(|_| left_time > 0.0)
            && !contract
                .events_on(date)
                .iter()
                .any(|e| matches!(e.kind, EventKind::Default))
        {
            for action in crate::resolve::passive_actions_on(contract, market, date)
                .iter()
                .rev()
            {
                let cash = contract
                    .events_on(date)
                    .iter()
                    .find(|e| {
                        e.source_id == action.source_id()
                            && matches!(e.kind, EventKind::CorporateAction(_))
                    })
                    .map_or(0.0, |e| e.cash_amount);
                for (v, b) in next_values.iter_mut().zip(&mut next_bonds) {
                    apply_corporate_action_jump(action, cash, &spots, v, b);
                }
            }
        }
        values = next_values;
        bond_values = next_bonds;
        next_values = vec![vec![0.0; m]; states];
        next_bonds = vec![vec![0.0; m]; states];
    }

    let centre = m / 2;
    let at_initial_variance = |slices: &[Vec<f64>], index: usize| {
        interpolate_grid(
            &variance_grid,
            &slices.iter().map(|slice| slice[index]).collect::<Vec<_>>(),
            initial_variance,
        )
    };
    let total = at_initial_variance(&values, centre);
    let floor = at_initial_variance(&bond_values, centre);
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: CapabilityStatus::Approximation,
        mode: "heston-adi".into(),
        details: vec![
            format!("spot-nodes:{m}"),
            format!("variance-states:{states}"),
            format!("time-steps:{}", times.len().saturating_sub(1)),
            "implicit spot and variance slices with explicit mixed derivative".into(),
        ],
    };
    if let Some(reason) =
        crate::conformance::trigger_approximation_reason(contract, config.future_trigger_mode)
    {
        diagnostics.capability.details.push(reason.into());
    }
    diagnostics.convergence.grid_sizes = vec![m, states];
    diagnostics.convergence.time_steps = vec![times.len().saturating_sub(1)];
    diagnostics.convergence.values = vec![total];
    diagnostics.convergence.absolute_errors = vec![0.0];
    diagnostics.boundaries.lower_value = at_initial_variance(&values, 0);
    diagnostics.boundaries.upper_value = at_initial_variance(&values, m - 1);
    diagnostics.boundaries.lower_finite = diagnostics.boundaries.lower_value.is_finite();
    diagnostics.boundaries.upper_finite = diagnostics.boundaries.upper_value.is_finite();
    diagnostics.boundaries.policy = "asymptotic".into();
    diagnostics.action_trace.event_count = contract.event_book.events.len();
    diagnostics.action_trace.event_state_version = diagnostics.event_state_version.clone();
    let report = AfvPdeResult {
        total_price: total,
        bond_floor: floor,
        equity_value: (total - floor).max(0.0),
        diagnostics,
    };
    Ok((report, variance_grid))
}

pub(crate) fn price_heston_cb_only(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &HestonCbConfig,
) -> Result<AfvPdeResult, CbPricingError> {
    validate_heston_config(config)?;
    Ok(heston_core_price(contract, market, config)?.0)
}

/// Price a convertible with a Heston variance factor and Tsiveriotis--Fernandes
/// bond/equity split, returning finite-difference correlation sensitivities.
pub fn price_heston_stochastic_vol_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &HestonCbConfig,
) -> Result<HestonCbResult, CbPricingError> {
    validate_heston_config(config)?;
    let sigma_0 = market.equity_surface.as_ref().map_or(0.0, |surface| {
        market.effective_volatility(surface.flat_volatility)
    });
    if !sigma_0.is_finite() || sigma_0 < 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "effective equity volatility must be finite and non-negative".into(),
            ),
        ));
    }
    let initial_variance = sigma_0 * sigma_0;
    let flat_config = HestonCbConfig {
        vol_of_vol_xi: 0.0,
        long_run_variance_theta: initial_variance,
        spot_vol_correlation_rho: 0.0,
        ..*config
    };
    let baseline = heston_core_price(contract, market, &flat_config)?.0;
    let (report, variance_grid) = heston_core_price(contract, market, config)?;

    let mut xi_up_config = *config;
    xi_up_config.vol_of_vol_xi += 0.01;
    let xi_up = heston_core_price(contract, market, &xi_up_config)?
        .0
        .total_price;
    let vol_of_vol_vega = if config.vol_of_vol_xi > 0.01 {
        let mut xi_down_config = *config;
        xi_down_config.vol_of_vol_xi -= 0.01;
        let xi_down = heston_core_price(contract, market, &xi_down_config)?
            .0
            .total_price;
        (xi_up - xi_down) / 0.02
    } else {
        (xi_up - report.total_price) / 0.01
    };

    let rho_up = (config.spot_vol_correlation_rho + 0.05).min(0.95);
    let rho_down = (config.spot_vol_correlation_rho - 0.05).max(-0.95);
    let mut rho_up_config = *config;
    let mut rho_down_config = *config;
    rho_up_config.spot_vol_correlation_rho = rho_up;
    rho_down_config.spot_vol_correlation_rho = rho_down;
    let spot_vol_correlation_vanna = if (rho_up - rho_down).abs() > 1e-12 {
        let up = if rho_up == config.spot_vol_correlation_rho {
            report.total_price
        } else {
            heston_core_price(contract, market, &rho_up_config)?
                .0
                .total_price
        };
        let down = if rho_down == config.spot_vol_correlation_rho {
            report.total_price
        } else {
            heston_core_price(contract, market, &rho_down_config)?
                .0
                .total_price
        };
        (up - down) / (rho_up - rho_down)
    } else {
        0.0
    };
    let outputs = [
        report.total_price,
        report.bond_floor,
        baseline.total_price,
        report.total_price - baseline.total_price,
        vol_of_vol_vega,
        spot_vol_correlation_vanna,
    ];
    if outputs.iter().any(|value| !value.is_finite())
        || variance_grid.iter().any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(HestonCbResult {
        report,
        baseline_flat_vol_clean_price: baseline.total_price,
        stochastic_vol_adjustment: outputs[3],
        vol_of_vol_vega,
        spot_vol_correlation_vanna,
        variance_grid,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledClausePdeConfig {
    pub spot_nodes: usize,
    pub time_steps_per_year: usize,
    pub max_time_steps: usize,
    pub x_max: f64,
    pub strike_layers: usize,
    pub soft_call_buckets: usize,
    pub put_buckets: usize,
    pub call_exercise_probability_when_active: f64,
    pub reset_approval_probability: f64,
    pub ma20_anchor_multiplier: f64,
    pub audited_bps_floor: f64,
    pub par_reset_floor: f64,
    pub smoothing_width: f64,
    pub scheme: AfvPdeScheme,
    pub jdcev: Option<JdcevParams>,
    pub dilution: Option<DilutionTerms>,
}

impl Default for CoupledClausePdeConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 101,
            time_steps_per_year: 64,
            max_time_steps: 512,
            x_max: 2.5,
            strike_layers: 5,
            soft_call_buckets: 15,
            put_buckets: 15,
            call_exercise_probability_when_active: 1.0,
            reset_approval_probability: 0.75,
            ma20_anchor_multiplier: 1.02,
            audited_bps_floor: 0.0,
            par_reset_floor: 0.0,
            smoothing_width: 1e-3,
            scheme: AfvPdeScheme::CrankNicolsonRannacher,
            jdcev: None,
            dilution: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledClausePdeResult {
    pub total_price: f64,
    pub clean_price: f64,
    pub bond_floor: f64,
    pub equity_option_value: f64,
    pub reset_option_value_uplift: f64,
    pub call_waiver_value_uplift: f64,
    pub strike_grid: Vec<f64>,
    pub initial_clause_state_index: usize,
    pub diagnostics: ModelDiagnostics,
}

/// Factored counter approximation: rolling soft-call counts use window dropout,
/// whereas put counts are consecutive. Different simultaneous trigger rules are
/// rejected rather than silently collapsed into the same counter.
pub fn price_coupled_clause_afv_pde(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledClausePdeConfig,
) -> Result<CoupledClausePdeResult, CbPricingError> {
    Ok(price_coupled_clause_afv_pde_with_greeks(contract, market, config)?.pde_result)
}

/// Grid sensitivities in price-per-100 units, extracted without extra PDE solves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledClausePdeGreeksReport {
    pub pde_result: CoupledClausePdeResult,
    pub delta: f64,
    pub gamma: f64,
    pub bond_floor_delta: f64,
    pub strike_sensitivity_chi: f64,
    pub call_counter_shadow_price: f64,
    pub put_counter_shadow_price: f64,
}

pub fn price_coupled_clause_afv_pde_with_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledClausePdeConfig,
) -> Result<CoupledClausePdeGreeksReport, CbPricingError> {
    let spec = &contract.spec.spec;
    let mut result = coupled_clause_core(contract, market, config)?;
    if !spec.resets.is_empty()
        && config.strike_layers > 1
        && config.reset_approval_probability > 0.0
    {
        let baseline = coupled_clause_core(
            contract,
            market,
            &CoupledClausePdeConfig {
                strike_layers: if spec.corporate_actions.is_empty() {
                    1
                } else {
                    config.strike_layers.max(2)
                },
                reset_approval_probability: 0.0,
                ..*config
            },
        )?;
        result.pde_result.reset_option_value_uplift =
            result.pde_result.total_price - baseline.pde_result.total_price;
    }
    if config.call_exercise_probability_when_active < 1.0 {
        let baseline = coupled_clause_core(
            contract,
            market,
            &CoupledClausePdeConfig {
                call_exercise_probability_when_active: 1.0,
                ..*config
            },
        )?;
        result.pde_result.call_waiver_value_uplift =
            result.pde_result.total_price - baseline.pde_result.total_price;
    }
    Ok(result)
}

struct CoupledClauseGrid {
    call_rule: TriggerRule,
    put_rule: TriggerRule,
    legal_floor: f64,
    strikes: Vec<f64>,
    redemptions: Vec<(Date, f64)>,
}

pub(crate) fn validate_coupled_clause_inputs(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledClausePdeConfig,
) -> Result<(), CbPricingError> {
    coupled_clause_grid(contract, market, config).map(|_| ())
}

fn coupled_clause_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledClausePdeConfig,
) -> Result<CoupledClauseGrid, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if config.spot_nodes < 21
        || config.spot_nodes % 2 == 0
        || config.time_steps_per_year < 8
        || config.max_time_steps < 8
        || !(1..=16).contains(&config.strike_layers)
        || !(1..=30).contains(&config.soft_call_buckets)
        || !(1..=30).contains(&config.put_buckets)
        || !config.x_max.is_finite()
        || config.x_max <= 0.0
        || !config.smoothing_width.is_finite()
        || config.smoothing_width <= 0.0
        || !config.ma20_anchor_multiplier.is_finite()
        || config.ma20_anchor_multiplier <= 0.0
        || !config.call_exercise_probability_when_active.is_finite()
        || !(0.0..=1.0).contains(&config.call_exercise_probability_when_active)
        || config.call_exercise_probability_when_active == 0.0
        || !config.reset_approval_probability.is_finite()
        || !(0.0..=1.0).contains(&config.reset_approval_probability)
        || [config.audited_bps_floor, config.par_reset_floor]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid coupled clause PDE configuration".into(),
        ));
    }
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market and contract must match".into(),
        ));
    }
    if let Some(jdcev) = config.jdcev {
        jdcev.validate()?;
    }
    if let Some(dilution) = config.dilution {
        dilution.validate()?;
    }
    let spec = &contract.spec.spec;
    if !matches!(spec.instrument_class, InstrumentClass::PublicOffering)
        || market.cross_currency.is_some()
        || spec.make_whole.is_some()
        || spec.resets.iter().any(|reset| reset.trigger.is_none())
        || spec.conversion.mandatory_conversion_date.is_some()
        || !spec.default_terms.policy.deterministic_supported()
    {
        return Err(CbPricingError::UnsupportedClause(
            "coupled clause PDE requires an ordinary cash-recovery convertible".into(),
        ));
    }
    use crate::contract::TriggerDirection;
    let call_rules: Vec<_> = spec.issuer_calls.iter().filter_map(|c| c.trigger).collect();
    let put_rules: Vec<_> = spec.holder_puts.iter().filter_map(|p| p.trigger).collect();
    if call_rules.windows(2).any(|w| w[0] != w[1]) || put_rules.windows(2).any(|w| w[0] != w[1]) {
        return Err(CbPricingError::UnsupportedClause(
            "factored counters require one rule per clause kind".into(),
        ));
    }
    let call_rule = call_rules.first().copied().unwrap_or(TriggerRule {
        threshold: 1.3,
        required_days: 15,
        window_days: 30,
        ..Default::default()
    });
    let put_rule = put_rules.first().copied().unwrap_or(TriggerRule {
        threshold: 0.7,
        required_days: 15,
        window_days: 15,
        direction: TriggerDirection::AtMost,
        ..Default::default()
    });
    if call_rule.required_days == 0
        || call_rule.required_days > call_rule.window_days
        || put_rule.required_days == 0
        || !matches!(
            call_rule.direction,
            TriggerDirection::AtLeast | TriggerDirection::Greater
        )
        || !matches!(
            put_rule.direction,
            TriggerDirection::AtMost | TriggerDirection::Less
        )
        || put_rule.threshold >= call_rule.threshold
        || put_rule.required_days != put_rule.window_days
    {
        return Err(CbPricingError::UnsupportedClause(
            "factored counters require disjoint upper call and consecutive lower put rules".into(),
        ));
    }
    let k0 = contract.state.conversion_price;
    let legal_floor = spec.resets.iter().fold(
        config.audited_bps_floor.max(config.par_reset_floor),
        |floor, rule| floor.max(rule.effective_floor()).max(rule.lower_bound),
    );
    let mut min_scheduled_k = k0;
    let mut max_scheduled_k = k0;
    let mut redemptions = Vec::new();
    for action in &spec.corporate_actions {
        let date = contract
            .calendar
            .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
        for inclusive in [false, true] {
            let k = conversion_terms_at(contract, Some(date), inclusive).0;
            min_scheduled_k = min_scheduled_k.min(k);
            max_scheduled_k = max_scheduled_k.max(k);
        }
        if let crate::contract::CorporateAction::PartialRedemption { fraction, .. } = action
            && date > contract.valuation_date
        {
            redemptions.push((date, fraction.clamp(0.0, 1.0)));
        }
    }
    let kmax = k0.max(max_scheduled_k);
    let mut kmin = legal_floor.min(k0).max(0.25 * k0).min(min_scheduled_k);
    if config.strike_layers >= 2 && (kmax - kmin).abs() <= 1e-12 {
        let lower = (0.85 * k0).min(legal_floor.max(0.25 * k0));
        kmin = if lower < kmax { lower } else { 0.85 * k0 };
    }
    let layers = if config.strike_layers >= 2
        || ((!spec.resets.is_empty() || !spec.corporate_actions.is_empty())
            && (kmax - kmin).abs() > 1e-12)
    {
        config.strike_layers.max(2)
    } else {
        1
    };
    let strikes: Vec<_> = (0..layers)
        .map(|l| {
            if layers == 1 {
                k0
            } else {
                kmax - (kmax - kmin) * l as f64 / (layers - 1) as f64
            }
        })
        .collect();
    let mc = config.soft_call_buckets;
    let mp = config.put_buckets;
    let states = mc + mp + 1;
    let m = config.spot_nodes;
    if m.checked_mul(layers * states)
        .is_none_or(|cells| cells > 2_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "coupled PDE exceeds two million slice cells".into(),
        ));
    }
    let maturity = (spec.maturity_date - contract.valuation_date) as f64 / 365.0;
    if maturity <= 0.0 || !k0.is_finite() || k0 <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "positive maturity and conversion price required".into(),
        ));
    }
    if market.spot * (-config.x_max).exp() <= 0.0 || !(market.spot * config.x_max.exp()).is_finite()
    {
        return Err(CbPricingError::InvalidRequest(
            "spot domain overflows".into(),
        ));
    }
    if market.equity_surface.is_none() {
        return Err(CbPricingError::InvalidRequest(
            "equity volatility required".into(),
        ));
    }
    Ok(CoupledClauseGrid {
        call_rule,
        put_rule,
        legal_floor,
        strikes,
        redemptions,
    })
}

fn coupled_clause_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CoupledClausePdeConfig,
) -> Result<CoupledClausePdeGreeksReport, CbPricingError> {
    let CoupledClauseGrid {
        call_rule,
        put_rule,
        legal_floor,
        strikes,
        redemptions,
    } = coupled_clause_grid(contract, market, config)?;
    let spec = &contract.spec.spec;
    let k0 = contract.state.conversion_price;
    let layers = strikes.len();
    let kmax = strikes[0];
    let kmin = strikes[layers - 1];
    let mc = config.soft_call_buckets;
    let mp = config.put_buckets;
    let states = mc + mp + 1;
    let m = config.spot_nodes;
    let terminal_date = contract.calendar.adjust(
        spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let maturity = (terminal_date - contract.valuation_date) as f64 / 365.0;
    let sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| CbPricingError::InvalidRequest("equity volatility required".into()))?
        .flat_volatility;
    let nt = ((maturity * config.time_steps_per_year as f64).ceil() as usize)
        .max(8)
        .min(config.max_time_steps);
    let principal_schedule = IntervalPrincipal::new(contract)?;
    let mut times = pde_time_grid(contract, market, maturity, nt)?;
    for &date in &contract.future_exchange_dates {
        if spec
            .issuer_calls
            .iter()
            .any(|c| date >= c.start_date && date <= c.end_date)
            || spec
                .holder_puts
                .iter()
                .any(|p| date >= p.start_date && date <= p.end_date)
            || spec.resets.iter().any(|r| date <= r.effective_date)
        {
            times.push((date - contract.valuation_date) as f64 / 365.0);
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut substeps = pde_substeps(contract, market, &times, config.scheme);
    substeps.push(PdeSubstep {
        left: maturity,
        right: maturity,
        theta: 1.0,
        project: true,
    });
    if substeps.len().saturating_sub(1) > config.max_time_steps {
        return Err(CbPricingError::ResourceLimit(
            "enriched coupled PDE grid exceeds max_time_steps".into(),
        ));
    }
    let dx = 2.0 * config.x_max / (m - 1) as f64;
    let spots: Vec<_> = (0..m)
        .map(|i| market.spot * (-config.x_max + i as f64 * dx).exp())
        .collect();
    if spots.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(CbPricingError::InvalidRequest(
            "spot domain overflows".into(),
        ));
    }
    let principal = contract.state.outstanding_principal;
    let terminal_cash: f64 = contract
        .events_on(terminal_date)
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon | EventKind::Redemption))
        .map(|e| e.cash_amount)
        .sum();
    let terminal_cash = if terminal_cash == 0.0 {
        principal
    } else {
        terminal_cash
    };
    let principal_before = |date: Date| {
        redemptions
            .iter()
            .filter(|(d, _)| *d < date)
            .fold(principal, |p, (_, fraction)| p * (1.0 - fraction))
    };
    let maturity_principal = principal_before(terminal_date);
    let ratio_multiplier = contract.state.conversion_ratio_multiplier();
    let ratio = |k| {
        diluted_conversion_ratio(
            ratio_multiplier * (spec.face_per_unit / k),
            config.dilution.as_ref(),
        )
    };
    let mut v = vec![vec![0.0; m]; layers * states];
    let mut b = vec![vec![terminal_cash; m]; layers * states];
    for (l, strike) in strikes.iter().enumerate() {
        for state in 0..states {
            for i in 0..m {
                let conversion =
                    maturity_principal / spec.face_per_unit * ratio(*strike) * spots[i];
                let index = l * states + state;
                if contract.conversion_is_available(terminal_date) && conversion > terminal_cash {
                    v[index][i] = conversion;
                    b[index][i] = 0.0;
                } else {
                    v[index][i] = terminal_cash;
                }
            }
        }
    }
    if let Some(event) = contract
        .events_on(terminal_date)
        .iter()
        .find(|event| matches!(event.kind, EventKind::Default))
    {
        let cash = default_settlement(contract, event.date, event.cash_amount);
        for slice in v.iter_mut().chain(b.iter_mut()) {
            slice.fill(cash);
        }
    }
    let rc = mc as f64 / call_rule.required_days as f64;
    let rp = mp as f64 / put_rule.required_days as f64;
    let counter = |rule: TriggerRule, buckets: usize| -> usize {
        contract
            .state
            .trigger_counters
            .iter()
            .find(|c| c.rule == rule)
            .map_or(0, |c| {
                ((c.qualifying_days as f64 / rule.required_days as f64) * buckets as f64).round()
                    as usize
            })
            .min(buckets)
    };
    let cc = counter(call_rule, mc);
    let cp = counter(put_rule, mp);
    let initial = if cp > 0 { mc + cp } else { cc };
    let raw_recovery = market
        .credit_recovery
        .unwrap_or(spec.default_terms.recovery_rate);
    let recovery = if spec.credit_support.secured || spec.credit_support.guarantor.is_some() {
        0.25 + 0.75 * raw_recovery
    } else {
        raw_recovery
    };
    let mut lower = vec![0.0; m];
    let mut diagonal = vec![0.0; m];
    let mut upper = vec![0.0; m];
    let mut op = vec![[0.0; 3]; m];
    let mut source = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut cprime = vec![0.0; m];
    let mut scratch = vec![0.0; m];
    let mut output = vec![0.0; m];
    let mut jump_v = vec![0.0; m];
    let mut jump_b = vec![0.0; m];
    for substep in substeps.iter().rev() {
        let t = substep.left;
        let next_t = substep.right;
        let terminal = t == maturity;
        let dt = next_t - t;
        let conversion_available =
            contract.conversion_is_available(conversion_eligibility_date(contract, t));
        let principal_at_step = principal_schedule.at(t);
        let rate_left = if terminal { times[times.len() - 2] } else { t };
        let r = market.instantaneous_rate(rate_left, next_t);
        let borrow = market.average_borrow_rate(rate_left, next_t);
        let h = market.average_hazard_rate(rate_left, next_t);
        if ![r, borrow, h].iter().all(|v| v.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let theta = substep.theta;
        for i in 0..m {
            let vol = config
                .jdcev
                .map_or(sigma, |p| p.local_volatility(spots[i], sigma));
            let hazard = config.jdcev.map_or(h, |p| p.local_hazard(spots[i], h));
            let drift = r - borrow
                + if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                    hazard * spec.default_terms.equity_loss
                } else {
                    0.0
                }
                - 0.5 * vol * vol;
            let diffusion = 0.5 * vol * vol / (dx * dx);
            let advection = drift / (2.0 * dx);
            let (lo, hi) = if advection.abs() <= diffusion {
                (diffusion - advection, diffusion + advection)
            } else {
                (
                    diffusion + (-drift / dx).max(0.0),
                    diffusion + (drift / dx).max(0.0),
                )
            };
            op[i] = if i == 0 || i == m - 1 {
                [0.0, -r - hazard, 0.0]
            } else {
                [lo, -lo - hi - r - hazard, hi]
            };
            source[i] = hazard * recovery * principal_at_step;
            lower[i] = -theta * dt * op[i][0];
            diagonal[i] = 1.0 - theta * dt * op[i][1];
            upper[i] = -theta * dt * op[i][2];
        }
        rhs.fill(0.0);
        solve_tridiagonal_factor(
            &lower,
            &mut diagonal,
            &upper,
            &rhs,
            &mut cprime,
            &mut scratch,
            &mut output,
        )?;
        for slice in v.iter_mut().chain(b.iter_mut()) {
            for i in 0..m {
                let applied = op[i][1] * slice[i]
                    + if i > 0 { op[i][0] * slice[i - 1] } else { 0.0 }
                    + if i + 1 < m {
                        op[i][2] * slice[i + 1]
                    } else {
                        0.0
                    };
                rhs[i] = slice[i] + (1.0 - theta) * dt * applied + dt * source[i];
            }
            solve_tridiagonal_rhs(&lower, &diagonal, &rhs, &cprime, &mut scratch, &mut output)?;
            slice.copy_from_slice(&output);
        }
        if !substep.project {
            continue;
        }
        // Only the transported left endpoint is an observation. Numerical
        // subdivisions (including Rannacher half steps) are not exchange closes.
        let day = (t * 365.0 + 1e-9).floor() as i32;
        let observation = (f64::from(day) / 365.0 == t).then_some(day);
        for day in observation.into_iter() {
            let date = contract.valuation_date.add_days(day);
            if !contract.calendar.is_business_day(date)?
                || contract
                    .events_on(date)
                    .iter()
                    .any(|event| matches!(event.kind, EventKind::Default))
            {
                continue;
            }
            let principal_at_step = principal_before(date);
            // Obstacles are functions of the post-observation counter; pull
            // them back to the incoming counter only after projection.
            for l in (0..layers).rev() {
                for i in 0..m {
                    let strike = strikes[l];
                    let conv = principal_at_step / spec.face_per_unit * ratio(strike) * spots[i];
                    let local_sigma = config
                        .jdcev
                        .map_or(sigma, |p| p.local_volatility(spots[i], sigma));
                    let local_hazard = config.jdcev.map_or(h, |p| p.local_hazard(spots[i], h));
                    let accrued = crate::cashflows::exercise_accrued_amount(
                        &contract.coupons,
                        date,
                        spec.face_per_unit,
                    );
                    let winners = (0..states)
                        .map(|state| {
                            contract
                                .event_book
                                .conflict_policy
                                .priority
                                .iter()
                                .find(|priority| match priority {
                                    crate::events::ExerciseConflictPriority::IssuerCall => {
                                        spec.issuer_calls.iter().any(|call| {
                                            date >= call.start_date
                                                && date <= call.end_date
                                                && call
                                                    .hard_protection_until
                                                    .is_none_or(|d| date > d)
                                                && !call.call_waivers.iter().any(|w| {
                                                    date >= w.start_date && date <= w.end_date
                                                })
                                                && (call.trigger.is_none() || state == mc)
                                                && {
                                                    let put_value = spec
                                                        .holder_puts
                                                        .iter()
                                                        .filter(|put| {
                                                            date >= put.start_date
                                                                && date <= put.end_date
                                                                && (put.trigger.is_none()
                                                                    || state == mc + mp)
                                                        })
                                                        .map(|put| {
                                                            (put.price
                                                                + if put.clean_price {
                                                                    accrued
                                                                } else {
                                                                    0.0
                                                                })
                                                                * principal_at_step
                                                                / spec.face_per_unit
                                                        })
                                                        .fold(v[l * states + state][i], f64::max);
                                                    let call_price = (call.price
                                                        + if call.clean_price {
                                                            accrued
                                                        } else {
                                                            0.0
                                                        })
                                                        * principal_at_step
                                                        / spec.face_per_unit;
                                                    effective_call_ceiling_with_notice(
                                                        call_price,
                                                        call.notice_days,
                                                        contract.conversion_is_available(date),
                                                        principal_at_step / spec.face_per_unit
                                                            * ratio(strike),
                                                        spots[i],
                                                        r,
                                                        borrow,
                                                        local_hazard,
                                                        local_sigma,
                                                    ) < put_value
                                                }
                                        })
                                    }
                                    crate::events::ExerciseConflictPriority::HolderPut => {
                                        spec.holder_puts.iter().any(|put| {
                                            date >= put.start_date
                                                && date <= put.end_date
                                                && (put.trigger.is_none() || state == mc + mp)
                                        })
                                    }
                                    _ => false,
                                })
                                .copied()
                        })
                        .collect::<Vec<_>>();
                    for call in &spec.issuer_calls {
                        if date < call.start_date
                            || date > call.end_date
                            || call.hard_protection_until.is_some_and(|d| date <= d)
                            || call
                                .call_waivers
                                .iter()
                                .any(|w| date >= w.start_date && date <= w.end_date)
                        {
                            continue;
                        }
                        let call_price = (call.price
                            + if call.clean_price { accrued } else { 0.0 })
                            * principal_at_step
                            / spec.face_per_unit;
                        let ceiling = effective_call_ceiling_with_notice(
                            call_price,
                            call.notice_days,
                            contract.conversion_is_available(date),
                            principal_at_step / spec.face_per_unit * ratio(strike),
                            spots[i],
                            r,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let eligible: Vec<_> = if call.trigger.is_some() {
                            vec![mc]
                        } else {
                            (0..states).collect()
                        };
                        let neutral_v = v[l * states][i];
                        let neutral_b = b[l * states][i];
                        for s in eligible {
                            if winners[s]
                                != Some(crate::events::ExerciseConflictPriority::IssuerCall)
                            {
                                continue;
                            }
                            let index = l * states + s;
                            let p = config.call_exercise_probability_when_active;
                            let waived_v = if call.trigger.is_some() {
                                neutral_v
                            } else {
                                v[index][i]
                            };
                            let waived_b = if call.trigger.is_some() {
                                neutral_b
                            } else {
                                b[index][i]
                            };
                            let called_bond = call_cash_component(
                                v[index][i],
                                b[index][i],
                                contract.conversion_is_available(date),
                                conv,
                                call_price,
                                call.notice_days,
                                ceiling,
                            );
                            v[index][i] =
                                p * smooth_min(v[index][i], ceiling, config.smoothing_width)
                                    + (1.0 - p) * waived_v;
                            b[index][i] = p * called_bond + (1.0 - p) * waived_b;
                        }
                    }
                    for put in &spec.holder_puts {
                        if date < put.start_date || date > put.end_date {
                            continue;
                        }
                        let put_price = (put.price + if put.clean_price { accrued } else { 0.0 })
                            * principal_at_step
                            / spec.face_per_unit;
                        let put_floor = effective_put_floor_with_notice(
                            put_price,
                            put.notice_days,
                            r,
                            local_hazard,
                        );
                        let eligible: Vec<_> = if put.trigger.is_some() {
                            vec![mc + mp]
                        } else {
                            (0..states).collect()
                        };
                        for s in eligible {
                            if winners[s]
                                != Some(crate::events::ExerciseConflictPriority::HolderPut)
                            {
                                continue;
                            }
                            let index = l * states + s;
                            b[index][i] = put_cash_component(v[index][i], b[index][i], put_floor);
                            v[index][i] =
                                smooth_max(v[index][i], put_floor, config.smoothing_width);
                        }
                    }
                    let reset_eligible = spec.resets.iter().any(|reset| {
                        date <= reset.effective_date
                            && reset
                                .trigger
                                .is_some_and(|rule| rule.qualifies(spots[i], strike))
                    });
                    let reset = (config.ma20_anchor_multiplier.max(1.0) * spots[i])
                        .max(legal_floor)
                        .max(kmin);
                    if reset_eligible && layers > 1 && reset < strike - 1e-8 {
                        let hi = strikes.partition_point(|k| *k > reset).min(layers - 1);
                        let lo = hi.saturating_sub(1);
                        let w = if hi == lo {
                            0.0
                        } else {
                            (strikes[lo] - reset) / (strikes[lo] - strikes[hi])
                        };
                        let post_v = (1.0 - w) * v[lo * states][i] + w * v[hi * states][i];
                        let post_b = (1.0 - w) * b[lo * states][i] + w * b[hi * states][i];
                        for s in 0..states {
                            let index = l * states + s;
                            if post_v > v[index][i] {
                                let p = config.reset_approval_probability;
                                v[index][i] += p * (post_v - v[index][i]);
                                b[index][i] += p * (post_b - b[index][i]);
                            }
                        }
                    }
                }
            }
            // The valuation-date observation is already in the supplied history.
            if day == 0 {
                continue;
            }
            let old_v = v.clone();
            let old_b = b.clone();
            for l in 0..layers {
                let strike = strikes[l];
                for i in 0..m {
                    let call_zone = call_rule.qualifies(spots[i], strike);
                    let put_zone = put_rule.qualifies(spots[i], strike);
                    for s in 0..states {
                        let (target, weight) = if call_zone {
                            let c = if s <= mc { s } else { 0 };
                            ((c as f64 + rc).min(mc as f64), 1.0)
                        } else if put_zone && (s == 0 || s > mc) {
                            let p = s.saturating_sub(mc);
                            (mc as f64 + (p as f64 + rp).min(mp as f64), 1.0)
                        } else if s > 0 && s <= mc {
                            let c = s as f64 / rc;
                            (
                                (s as f64 - rc).max(0.0),
                                c / ((call_rule.window_days - call_rule.required_days) as f64 + c),
                            )
                        } else {
                            (0.0, 1.0)
                        };
                        let raw_lo = target.floor() as usize;
                        let raw_hi = target.ceil() as usize;
                        let f = target - raw_lo as f64;
                        let advancing_put = put_zone && !call_zone && (s == 0 || s > mc);
                        let lo = if advancing_put && raw_lo == mc {
                            0
                        } else {
                            raw_lo
                        };
                        let hi = if advancing_put && raw_hi == mc {
                            0
                        } else {
                            raw_hi
                        };
                        for (dst, src) in [(&mut v, &old_v), (&mut b, &old_b)] {
                            let transitioned =
                                (1.0 - f) * src[l * states + lo][i] + f * src[l * states + hi][i];
                            dst[l * states + s][i] =
                                weight * transitioned + (1.0 - weight) * src[l * states + s][i];
                        }
                    }
                }
            }
        }
        let event_date = exact_event_date(contract, t).filter(|_| t > 0.0);
        if let Some(event) = event_date.and_then(|date| {
            contract
                .events_on(date)
                .iter()
                .find(|event| matches!(event.kind, EventKind::Default))
        }) {
            let cash = default_settlement(contract, event.date, event.cash_amount);
            for slice in v.iter_mut().chain(b.iter_mut()) {
                slice.fill(cash);
            }
            continue;
        }
        let mut contract_dividend = false;
        if let Some(date) = event_date {
            for event in contract.events_on(date).iter().rev() {
                use crate::contract::CorporateAction;
                let action = match &event.kind {
                    EventKind::CorporateAction(action) => action.clone(),
                    EventKind::Dividend => CorporateAction::Dividend {
                        ex_date: date,
                        amount_per_share: event.cash_amount,
                        source_id: event.source_id.clone(),
                    },
                    _ => continue,
                };
                contract_dividend |= matches!(action, CorporateAction::Dividend { .. });
                let cash = if matches!(event.kind, EventKind::CorporateAction(_)) {
                    event.cash_amount
                } else {
                    0.0
                };
                let post_v = v.clone();
                let post_b = b.clone();
                for l in 0..layers {
                    for state in 0..states {
                        for i in 0..m {
                            let (spot, adjusted_ratio) = adjusted_equity_terms(
                                &contract.spec,
                                strikes[l],
                                (spec.face_per_unit / strikes[l]).max(1e-12),
                                spots[i],
                                &action,
                            );
                            let strike =
                                (spec.face_per_unit / adjusted_ratio.max(1e-12)).clamp(kmin, kmax);
                            let index = l * states + state;
                            v[index][i] = coupled_table_value(
                                &post_v,
                                &strikes,
                                states,
                                state,
                                strike,
                                spot,
                                market.spot,
                                config.x_max,
                            ) + cash;
                            b[index][i] = coupled_table_value(
                                &post_b,
                                &strikes,
                                states,
                                state,
                                strike,
                                spot,
                                market.spot,
                                config.x_max,
                            ) + cash;
                            if spot < spots[0] {
                                let weight = spot.max(0.0) / spots[0];
                                v[index][i] = b[index][i] + weight * (v[index][i] - b[index][i]);
                            }
                            if contract.conversion_is_available(date) {
                                let conversion = principal_at_step / spec.face_per_unit
                                    * diluted_conversion_ratio(
                                        adjusted_ratio,
                                        config.dilution.as_ref(),
                                    )
                                    * spot
                                    + cash;
                                if conversion > v[index][i] {
                                    b[index][i] = 0.0;
                                }
                                v[index][i] = v[index][i].max(conversion);
                            }
                        }
                    }
                }
            }
        }
        // Passive stock jumps never remap the clause-state index.
        for dividend in &market.dividends {
            if t > 0.0
                && !contract_dividend
                && (dividend.date - contract.valuation_date) as f64 / 365.0 == t
            {
                for index in 0..v.len() {
                    apply_ex_dividend_jump(
                        &mut v[index],
                        &mut b[index],
                        &mut jump_v,
                        &mut jump_b,
                        &spots,
                        dividend.amount,
                    );
                }
            }
        }
        // Redemption cash belongs to continuation, not to a pre-redemption conversion.
        if let Some(date) = event_date.filter(|_| !terminal) {
            let cash: f64 = contract
                .events_on(date)
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Redemption))
                .map(|e| e.cash_amount)
                .sum();
            for slice in v.iter_mut().chain(b.iter_mut()) {
                for value in slice {
                    *value += cash;
                }
            }
        }
        if conversion_available {
            for (l, strike) in strikes.iter().enumerate() {
                for state in 0..states {
                    for i in 0..m {
                        let index = l * states + state;
                        let conversion = event_date.map_or(principal_at_step, principal_before)
                            / spec.face_per_unit
                            * ratio(*strike)
                            * spots[i];
                        if conversion > v[index][i] {
                            b[index][i] = 0.0;
                        }
                        v[index][i] = smooth_max(v[index][i], conversion, config.smoothing_width)
                            .max(b[index][i]);
                    }
                }
            }
        }
        if let Some(date) = event_date.filter(|_| !terminal) {
            let coupon: f64 = contract
                .events_on(date)
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Coupon))
                .map(|e| e.cash_amount)
                .sum();
            for slice in v.iter_mut().chain(b.iter_mut()) {
                for value in slice {
                    *value += coupon;
                }
            }
        }
    }
    let scale = 100.0 / spec.face_per_unit;
    let total = coupled_table_value(
        &v,
        &strikes,
        states,
        initial,
        k0,
        market.spot,
        market.spot,
        config.x_max,
    ) * scale;
    let floor = coupled_table_value(
        &b,
        &strikes,
        states,
        initial,
        k0,
        market.spot,
        market.spot,
        config.x_max,
    ) * scale;
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: CapabilityStatus::Approximation,
        mode: "coupled-clause-strike-impulse".into(),
        details: vec!["compressed disjoint counters with trading-session window dropout".into()],
    };
    diagnostics.convergence.grid_sizes = vec![m, layers, states];
    diagnostics.convergence.time_steps = vec![substeps.len() - 1];
    let mid = m / 2;
    let hi = strikes.partition_point(|k| *k > k0).min(layers - 1);
    let lo = hi.saturating_sub(1);
    let w = if lo == hi {
        0.0
    } else {
        ((strikes[lo] - k0) / (strikes[lo] - strikes[hi])).clamp(0.0, 1.0)
    };
    let at = |table: &[Vec<f64>], state: usize, i: usize| {
        scale * ((1.0 - w) * table[lo * states + state][i] + w * table[hi * states + state][i])
    };
    let first = (at(&v, initial, mid + 1) - at(&v, initial, mid - 1)) / (2.0 * dx);
    let delta = first / market.spot;
    let gamma = ((at(&v, initial, mid + 1) - 2.0 * at(&v, initial, mid)
        + at(&v, initial, mid - 1))
        / (dx * dx)
        - first)
        / market.spot.powi(2);
    let bond_floor_delta =
        (at(&b, initial, mid + 1) - at(&b, initial, mid - 1)) / (2.0 * dx * market.spot);
    let strike_sensitivity_chi = if layers > 1 {
        let (l0, l1) = if lo != hi {
            (lo, hi)
        } else if hi == 0 {
            (0, 1)
        } else {
            (hi - 1, hi)
        };
        scale * (v[l0 * states + initial][mid] - v[l1 * states + initial][mid])
            / (strikes[l0] - strikes[l1])
    } else {
        0.0
    };
    let call_counter_shadow_price = if mc > 0 {
        let (s0, s1) = if cc < mc { (cc, cc + 1) } else { (mc - 1, mc) };
        rc * (at(&v, s1, mid) - at(&v, s0, mid))
    } else {
        0.0
    };
    let put_counter_shadow_price = if mp > 0 {
        let (p0, p1) = if cp < mp { (cp, cp + 1) } else { (mp - 1, mp) };
        let put_state = |p| if p == 0 { 0 } else { mc + p };
        rp * (at(&v, put_state(p1), mid) - at(&v, put_state(p0), mid))
    } else {
        0.0
    };
    if [
        delta,
        gamma,
        bond_floor_delta,
        strike_sensitivity_chi,
        call_counter_shadow_price,
        put_counter_shadow_price,
    ]
    .iter()
    .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    let pde_result = CoupledClausePdeResult {
        total_price: total,
        clean_price: total - crate::analytics::accrued_interest_per_100(contract),
        bond_floor: floor,
        equity_option_value: total - floor,
        reset_option_value_uplift: 0.0,
        call_waiver_value_uplift: 0.0,
        strike_grid: strikes,
        initial_clause_state_index: initial,
        diagnostics,
    };
    Ok(CoupledClausePdeGreeksReport {
        pde_result,
        delta,
        gamma,
        bond_floor_delta,
        strike_sensitivity_chi,
        call_counter_shadow_price,
        put_counter_shadow_price,
    })
}

// Bilinear interpolation on descending strikes and a uniform log-spot grid.
#[allow(clippy::too_many_arguments)]
fn coupled_table_value(
    table: &[Vec<f64>],
    strikes: &[f64],
    states: usize,
    state: usize,
    strike: f64,
    spot: f64,
    s0: f64,
    x_max: f64,
) -> f64 {
    let hi = strikes
        .partition_point(|k| *k > strike)
        .min(strikes.len() - 1);
    let lo = hi.saturating_sub(1);
    let weight = if hi == lo {
        0.0
    } else {
        ((strikes[lo] - strike) / (strikes[lo] - strikes[hi])).clamp(0.0, 1.0)
    };
    let n = table[0].len();
    let position =
        (((spot / s0).ln() + x_max) / (2.0 * x_max) * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
    let i = (position.floor() as usize).min(n - 2);
    let f = position - i as f64;
    let at =
        |l: usize| (1.0 - f) * table[l * states + state][i] + f * table[l * states + state][i + 1];
    (1.0 - weight) * at(lo) + weight * at(hi)
}

#[cfg(test)]
mod heston_operator_tests {
    use super::*;

    #[test]
    fn mixed_covariance_is_exact_and_independent_of_row_order() {
        let grid: Vec<f64> = (0..7).map(|i| 0.01 * i as f64).collect();
        let x: Vec<f64> = (0..7).map(|i| 0.1 * i as f64).collect();
        let spots: Vec<f64> = x.iter().map(|x| 100.0 * x.exp()).collect();
        for rho in [-0.6, 0.6] {
            for jdcev in [
                None,
                Some(JdcevParams {
                    cev_exponent: -0.5,
                    reference_spot: 100.0,
                    ..Default::default()
                }),
            ] {
                let config = HestonCbConfig {
                    spot_vol_correlation_rho: rho,
                    vol_of_vol_xi: 0.3,
                    jdcev,
                    ..Default::default()
                };
                let original: Vec<Vec<f64>> = grid
                    .iter()
                    .map(|v| x.iter().map(|x| x * v).collect())
                    .collect();
                let mut forward = original.clone();
                add_heston_mixed_derivative(&mut forward, &grid, &spots, &config, 0.02, 0.1);
                let mut reverse = original.iter().rev().cloned().collect::<Vec<_>>();
                let reversed_grid = grid.iter().rev().copied().collect::<Vec<_>>();
                add_heston_mixed_derivative(
                    &mut reverse,
                    &reversed_grid,
                    &spots,
                    &config,
                    0.02,
                    0.1,
                );
                reverse.reverse();
                for j in 1..grid.len() - 1 {
                    for i in 1..x.len() - 1 {
                        let leverage = jdcev.map_or(1.0, |p| {
                            p.local_volatility(spots[i], grid[j].sqrt()) / grid[j].sqrt()
                        });
                        let expected = original[j][i] + 0.02 * rho * 0.3 * grid[j] * leverage;
                        assert!((forward[j][i] - expected).abs() < 1e-14);
                        assert!((forward[j][i] - reverse[j][i]).abs() < 1e-14);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod dupire_regressions {
    use super::*;

    #[test]
    fn shifted_essvi_calendar_and_density_arbitrage_are_invalid_market_data() {
        let shifted_theta =
            |theta: f64, t: f64, shift: f64| ((theta / t).sqrt() + shift).max(1e-6).powi(2) * t;
        let theta1 = shifted_theta(0.04, 1.0, -0.02);
        let theta2 = shifted_theta(0.041, 2.0, -0.02);
        assert!(theta2 < theta1);
        let calendar = |t: f64, _: f64| Ok(theta1 + (t - 1.0) * (theta2 - theta1));
        assert!(matches!(
            dupire_variance_at(&calendar, 1.5, 0.0),
            Err(CbPricingError::InvalidMarket(_))
        ));
        let theta = shifted_theta(0.04, 1.0, -0.19);
        let butterfly = |_: f64, k: f64| Ok(0.5 * (theta + (0.39 * k).hypot(theta)));
        assert!(matches!(
            dupire_variance_at(&butterfly, 1.0, 0.001),
            Err(CbPricingError::InvalidMarket(_))
        ));
        for w in [0.0, -0.04, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                dupire_variance_at(&|_, _| Ok(w), 1.0, 0.0),
                Err(CbPricingError::InvalidMarket(_))
            ));
        }
        assert_eq!(dupire_variance_at(&|_, _| Ok(0.04), 1.0, 0.0).unwrap(), 0.0);
        assert!((dupire_variance_at(&|t, _| Ok(0.04 * t), 1.0, 0.0).unwrap() - 0.04).abs() < 1e-12);
    }
}

pub(crate) fn afv_working_cells(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
) -> Result<usize, CbPricingError> {
    let nodes = config.spot_nodes.max(15) | 1;
    let steps = config.time_steps.max(8);
    if nodes
        .checked_mul(steps)
        .is_none_or(|n| n > config.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "PDE working-cell bound exceeded".into(),
        ));
    }
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or((contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0);
    let times = pde_time_grid(contract, market, maturity, steps)?;
    let substeps = pde_substeps(contract, market, &times, config.scheme);
    nodes
        .checked_mul(substeps.len())
        .filter(|n| *n <= config.max_working_cells)
        .ok_or_else(|| {
            CbPricingError::ResourceLimit(
                "event-enriched PDE substeps exceed max_working_cells".into(),
            )
        })
}

/// Exact frozen-generator evolution of a*S+b and affine recovery sources.
#[allow(clippy::too_many_arguments)]
fn affine_boundary<T: ql_ad::Real>(
    value: T,
    adjacent: T,
    stock_weight: f64,
    stock_rate: T,
    cash_rate: T,
    stock_source: T,
    cash_source: T,
    dt: f64,
) -> T {
    let annuity = |rate: T| {
        if (rate.val() * dt).abs() < 1e-3 {
            let x = rate * dt;
            T::from_f64(dt)
                * (T::one()
                    + x * (T::from_f64(-0.5)
                        + x * (T::from_f64(1.0 / 6.0)
                            + x * (T::from_f64(-1.0 / 24.0) + x / 120.0))))
        } else {
            (T::one() - (-rate * dt).exp()) / rate
        }
    };
    let stock = (value - adjacent) * stock_weight;
    stock * (-stock_rate * dt).exp()
        + (value - stock) * (-cash_rate * dt).exp()
        + stock_source * annuity(stock_rate)
        + cash_source * annuity(cash_rate)
}
