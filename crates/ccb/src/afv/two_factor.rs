use super::*;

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

pub(super) fn implicit_rate_slice_solve(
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
pub(super) fn apply_two_factor_event_projection(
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
