use super::*;

/// Configuration for the correlated equity/short-rate convertible engine.
///
/// The rate dimension is intentionally small and odd-sized so the centre
/// slice is an unambiguous zero-rate-deviation reference to the one-factor
/// engine.  Optional clause terms mirror the existing deterministic engines;
/// callers that do not supply them retain the ordinary contract semantics.
/// With fixed FX, domestic rates discount cashflows but the stock earns
/// foreign carry less the local equity–FX covariance. With floating FX,
/// the equity factor represents conversion parity in domestic units.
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

impl TwoFactorCbConfig {
    pub(crate) fn one_factor_control(&self) -> Self {
        Self {
            rate_volatility: 0.,
            credit_rate_beta: 0.,
            equity_credit_correlation: 0.,
            equity_rate_correlation: 0.,
            ..*self
        }
    }

    pub(crate) fn afv_config(&self) -> AfvPdeConfig {
        AfvPdeConfig {
            spot_nodes: self.spot_nodes,
            time_steps: self.time_steps,
            max_working_cells: 4_000_000 / self.rate_states,
            future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
            enable_extended_clauses: true,
            jdcev: self.jdcev,
            dilution: self.dilution,
            mandatory_terms: self.mandatory_terms,
            ..AfvPdeConfig::default()
        }
    }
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
    /// Deterministic control in cash per unit, excluding accrued interest.
    pub baseline_1d_clean_price: f64,
    /// Difference between the two dirty prices.
    pub stochastic_rate_credit_adjustment: f64,
    /// Cash price change for a +0.0001 move in short-rate volatility.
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
        if !value.is_finite() || value.abs() >= 0.99 {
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
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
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

// Solve the transverse direction in place. All spot columns use the same
// elimination and pivots, including the single column of forward state prices.
pub(super) fn implicit_slice_solve<R: AsMut<[f64]>>(
    rows: &mut [R],
    lower: &[f64],
    diagonal: &[f64],
    upper: &[f64],
    dt: f64,
    c_prime: &mut [f64],
) -> Result<(), CbPricingError> {
    let n = rows.len();
    for i in 0..n {
        let (before, current) = rows.split_at_mut(i);
        let row = current[0].as_mut();
        let down = dt * lower[i];
        let mut pivot = 1.0 - dt * diagonal[i];
        if i > 0 {
            pivot += down * c_prime[i - 1];
            for (v, p) in row.iter_mut().zip(before[i - 1].as_mut()) {
                *v += down * *p;
            }
        }
        if !pivot.is_finite() || pivot <= 0.0 {
            return Err(CbPricingError::Solver(
                "invalid implicit slice pivot".into(),
            ));
        }
        c_prime[i] = -dt * upper[i] / pivot;
        for v in row {
            *v /= pivot;
        }
    }
    for i in (0..n - 1).rev() {
        let (before, next) = rows.split_at_mut(i + 1);
        for (v, p) in before[i].as_mut().iter_mut().zip(next[0].as_mut()) {
            *v -= c_prime[i] * *p;
        }
    }
    Ok(())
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
    let mut state_prices = vec![[0.0]; n];
    state_prices[n / 2][0] = 1.0;
    let mut c_prime = vec![0.0; n];
    let mut transpose_lower = vec![0.0; n];
    let mut transpose_upper = vec![0.0; n];
    transpose_lower[1..].copy_from_slice(&upper[..n - 1]);
    transpose_upper[..n - 1].copy_from_slice(&lower[1..]);
    let mut shifts = Vec::with_capacity(times.len() - 1);
    for interval in times.windows(2) {
        let dt = interval[1] - interval[0];
        for (price, x) in state_prices.iter_mut().zip(grid) {
            price[0] *= (-x * dt).exp();
        }
        implicit_slice_solve(
            &mut state_prices,
            &transpose_lower,
            diagonal,
            &transpose_upper,
            dt,
            &mut c_prime,
        )?;
        let mass = state_prices.iter().map(|p| p[0]).sum::<f64>();
        let discount = market.discount_factor(interval[1]);
        if !mass.is_finite() || mass <= 0.0 || !discount.is_finite() || discount <= 0.0 {
            return Err(CbPricingError::Solver(
                "invalid state prices or discount factors in rate fit".into(),
            ));
        }
        shifts.push((mass.ln() - discount.ln()) / dt);
        for price in &mut state_prices {
            price[0] *= discount / mass;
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
    time: f64,
    scratch: (&mut [f64], &mut [f64]),
    base_hazard: f64,
    rf: f64,
    borrow: f64,
    base_sigma: f64,
    slice_sigmas: Option<&[f64]>,
    terminal_payoff: Option<&TerminalPayoff>,
    trigger_mode: FutureTriggerMode,
) -> Result<(), CbPricingError> {
    let terminal = terminal_payoff.is_some();
    let eligibility = conversion_eligibility_date(contract, time);
    let conversion_date = if terminal {
        numerical_date(contract, time)
    } else {
        eligibility
    };
    let conversion_available = contract.elective_conversion_on(eligibility, config.mandatory_terms);
    let (extra, accrued) = contract.conversion_adjustments(eligibility, 0.)?;
    if !terminal && time > 0.0 && date.is_none() {
        let dividend = market
            .dividends
            .iter()
            .filter(|d| (d.date - contract.valuation_date) as f64 / 365.0 == time)
            .map(|d| d.amount)
            .sum::<f64>();
        if dividend > 0.0 {
            for (v, b) in values.iter_mut().zip(&mut *bond_values) {
                apply_ex_dividend_jump(v, b, scratch.0, scratch.1, spots, dividend);
            }
        }
    }
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let date_events = date.map_or(&[][..], |event_date| contract.events_on(event_date));
    if let Some(event) = date_events
        .iter()
        .find(|e| matches!(e.kind, EventKind::Default))
    {
        let cash = default_settlement(contract, event.date, event.cash_amount);
        for row in values.iter_mut().chain(&mut *bond_values) {
            row.fill(cash);
        }
        return Ok(());
    }
    let coupon = crate::resolve::common_due_cash(contract, date_events);
    let rollback = contract
        .rollback_with_mandatory_payoff(date_events, terminal && config.mandatory_terms.is_some());
    let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
    let terms_before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
    let ratio_after = terms_after.1;
    let diluted_ratio_after = diluted(ratio_after + extra);
    let current_conversion_price_after = terms_after.0;
    let current_conversion_price_before = terms_before.0;
    for (r, (values_r, bond_r)) in values.iter_mut().zip(bond_values.iter_mut()).enumerate() {
        let rf_slice = rf + grid[r];
        let parity_sigma = slice_sigmas.map_or_else(
            || market.effective_volatility(base_sigma),
            |sigmas| sigmas[r],
        );
        for i in 0..spots.len() {
            let spot_i = terminal_payoff.map_or(spots[i], |p| p.ex_spot(spots[i]));
            let sigma_i = if config.use_volatility_smile && market.equity_smile.is_some() {
                market.local_smile_volatility(spot_i, base_sigma)
            } else {
                parity_sigma
            };
            let local_sigma = config
                .jdcev
                .map_or(sigma_i, |params| params.local_volatility(spot_i, sigma_i));
            let borrow = node_borrow(market, borrow, rf_slice, local_sigma);
            let carry_rate = rf_slice - borrow;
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
            let mut value = values_r[i];
            let mut bond = bond_r[i];
            for event in rollback.clone() {
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {
                        if !terminal && !crate::resolve::is_common_due_cash(contract, event) {
                            value += event.cash_amount;
                            bond += event.cash_amount;
                        }
                    }
                    EventKind::IssuerCall { .. } | EventKind::HolderPut { .. } => {
                        let state = ExerciseNode {
                            spot: spot_i,
                            rate: rf_slice,
                            borrow,
                            hazard: hazard_i,
                            sigma: local_sigma,
                            ratio: conversion_available.then_some(diluted_ratio_after),
                            base_ratio: ratio_after,
                            dilution: config.dilution,
                            accrued,
                        };
                        let exercise = state.exercise(
                            contract,
                            event,
                            current_conversion_price_after,
                            (trigger_mode, two_factor_max_trigger_states(config)),
                            (value, bond),
                            |a, b| smooth_max(a, b, 1e-5),
                        )?;
                        value = exercise.value;
                        bond = exercise.debt;
                    }
                    EventKind::Default | EventKind::Dividend | EventKind::CorporateAction(_) => {}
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
                                    ratio_after * (current_conversion_price_after / *price) + extra,
                                ) * spot_i
                                    + accrued;
                                if transformed > value {
                                    let reset_val = smooth_max(value, transformed, 1e-5);
                                    value = activation * reset_val + (1.0 - activation) * value;
                                    bond = activation * accrued + (1.0 - activation) * bond;
                                }
                            }
                        }
                    }
                    EventKind::MakeWhole => {}
                    EventKind::MandatoryConversion => {
                        value = contract.mandatory_conversion_value(
                            Some(event.date),
                            ratio_after,
                            spot_i,
                            config.mandatory_terms.as_ref(),
                            config.dilution.as_ref(),
                        );
                        bond = 0.0;
                    }
                }
            }
            if !terminal && conversion_available {
                let conversion = diluted_ratio_after * spot_i + accrued;
                let pre_obstacle = value;
                value = smooth_max(value, conversion, 1e-5);
                if conversion > pre_obstacle {
                    bond = accrued;
                }
            }
            values_r[i] = (value + coupon).max(0.0);
            bond_r[i] = (bond + coupon).clamp(0.0, values_r[i]);
        }
    }
    if let Some(date) = date.filter(|_| !terminal && time > 0.0) {
        for action in crate::resolve::passive_actions_on(contract, market, date)
            .iter()
            .rev()
        {
            let cash = date_events
                .iter()
                .find(|e| {
                    e.source_id == action.source_id()
                        && matches!(e.kind, EventKind::CorporateAction(_))
                })
                .map_or(0.0, |e| e.cash_amount);
            for (v, b) in values.iter_mut().zip(bond_values.iter_mut()) {
                apply_corporate_action_jump(action, cash, spots, v, b, (scratch.0, scratch.1));
            }
        }
    }
    Ok(())
}

fn two_factor_report(total: f64, floor: f64, diagnostics: ModelDiagnostics) -> CbPriceReport {
    CbPriceReport {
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
    }
}

/// Correlated equity and short rate grid with a curve-fitted discount step.
fn two_factor_core_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TwoFactorCbConfig,
) -> Result<(CbPriceReport, f64, f64), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    contract.validate_market_identity(market)?;
    crate::resolve::validate_clause_owners(contract)?;
    let afv = config.afv_config();
    afv.validate_clauses(contract)?;
    afv.validate_class(contract)?;
    let (effective_spot, base_sigma, sigma) = afv_market_inputs(market, None)?;
    if contract.closed_lifecycle() {
        validate_spot_domain(effective_spot, 2.0, config.spot_nodes.max(15) | 1)?;
        return Ok((
            two_factor_report(0.0, 0.0, ModelDiagnostics::settled(contract)),
            0.0,
            0.0,
        ));
    }
    let maturity = contract.pricing_horizon();
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let grid = two_factor_rate_grid(config);
    let (rate_lower, rate_diagonal, rate_upper) = two_factor_rate_generator(config, &grid);
    let m = config.spot_nodes.max(15) | 1;
    let nr = config.rate_states;
    let nt = config.time_steps.max(8);
    let dx = 4.0 / (m - 1) as f64;
    let dy = (grid[1] - grid[0]).abs().max(1e-12);
    let x_nodes = (0..m).map(|i| -2.0 + i as f64 * dx).collect::<Vec<_>>();
    let spots = spot_axis(effective_spot, x_nodes.iter().copied(), false)?;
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
    if times.len() < 2 {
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
    let terminal = TerminalPayoff::new(contract, market, config.mandatory_terms.is_some())?;
    let terminal_date = terminal.date;
    let mut scratch_c = vec![0.0; m];
    let mut scratch_d = vec![0.0; m];
    let (values, bonds) = terminal.residuals(
        contract,
        &spots,
        config.dilution.as_ref(),
        config.mandatory_terms.as_ref(),
    );
    let mut values = vec![values; nr];
    let mut bond_values = vec![bonds; nr];
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = market.borrow_rate(maturity)?;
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
            maturity,
            (&mut scratch_c, &mut scratch_d),
            market.hazard_rate(maturity).max(0.0),
            terminal_rf,
            terminal_borrow,
            base_sigma,
            None,
            Some(&terminal),
            FutureTriggerMode::ImpliedBarrierApproximation,
        )?;
    }

    let mut next_values = vec![vec![0.0; m]; nr];
    let mut next_bonds = vec![vec![0.0; m]; nr];
    let mut tri_l = vec![0.0; m];
    let mut tri_d = vec![0.0; m];
    let mut tri_u = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut bond_rhs = vec![0.0; m];
    let mut transverse = vec![0.0; nr];
    let mid = m / 2;
    let inv_dx = 1.0 / dx;
    let inv_2dx = 0.5 * inv_dx;
    let inv_dx2 = inv_dx * inv_dx;
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let recovery = contract.effective_recovery_rate(market);
    for step in (0..times.len() - 1).rev() {
        let left_time = times[step];
        let right_time = times[step + 1];
        let dt = right_time - left_time;
        let borrow = market.average_borrow_rate(left_time, right_time);
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let diluted_ratio_after = diluted(terms_after.1);
        let cash_recovery = recovery * principal_schedule.at(left_time);
        let base_hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        for r in 0..nr {
            let rf_slice = shifts[step] + grid[r];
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
                let equity = diluted_ratio_after * (1.0 - equity_loss) * spot_i;
                let (default_total, default_cash) =
                    default_policy.continuous_payoffs(cash_recovery, equity);
                rhs[i] = values[r][i] + dt * hazard_slice_i * default_total;
                bond_rhs[i] = bond_values[r][i] + dt * hazard_slice_i * default_cash;
                if i == 0 || i + 1 == m {
                    tri_l[i] = 0.0;
                    tri_u[i] = 0.0;
                    tri_d[i] = 1.0 + dt * hazard_slice_i;
                } else {
                    let half_variance = 0.5 * sigma_i * sigma_i;
                    let compensation = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                        hazard_slice_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu = rf_slice - node_borrow(market, borrow, rf_slice, sigma_i)
                        + compensation
                        - half_variance;
                    let (left, right, diagonal) = uniform_log_operator(
                        half_variance * inv_dx2,
                        mu * inv_2dx,
                        mu * inv_dx,
                        0.,
                        hazard_slice_i,
                    );
                    tri_l[i] = -dt * left;
                    tri_u[i] = -dt * right;
                    tri_d[i] = 1.0 - dt * diagonal;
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
                    rhs[i] += cross_term;
                    bond_rhs[i] += cross_bond_term;
                }
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut next_values[r],
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut next_bonds[r],
            )?;
        }
        if config.rate_volatility > 0.0 {
            for rows in [&mut next_values, &mut next_bonds] {
                implicit_slice_solve(
                    rows,
                    &rate_lower,
                    &rate_diagonal,
                    &rate_upper,
                    dt,
                    &mut transverse,
                )?;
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
            left_time,
            (&mut scratch_c, &mut scratch_d),
            base_hazard,
            shifts[step],
            borrow,
            base_sigma,
            None,
            None,
            FutureTriggerMode::ImpliedBarrierApproximation,
        )?;
        std::mem::swap(&mut values, &mut next_values);
        std::mem::swap(&mut bond_values, &mut next_bonds);
    }
    let r_mid = nr / 2;
    let total = values[r_mid][mid];
    let floor = bond_values[r_mid][mid];
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut diagnostics = ModelDiagnostics::for_contract(contract);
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
    let report = two_factor_report(total, floor, diagnostics);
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
    let baseline_report = two_factor_core_price(contract, market, &config.one_factor_control())?.0;
    if contract.closed_lifecycle() {
        return Ok(TwoFactorCbResult {
            report: baseline_report,
            baseline_1d_clean_price: 0.0,
            stochastic_rate_credit_adjustment: 0.0,
            rate_volatility_dv01: 0.0,
            correlation_sensitivity: 0.0,
            rate_grid_min: 0.0,
            rate_grid_max: 0.0,
        });
    }
    let (report, rate_grid_min, rate_grid_max) = two_factor_core_price(contract, market, config)?;

    let mut vol_bump_config = *config;
    vol_bump_config.rate_volatility += 0.0001;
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
    let baseline_1d_clean_price = baseline_report.total_price - contract.accrued_cash();
    if ![
        baseline_1d_clean_price,
        stochastic_rate_credit_adjustment,
        rate_volatility_dv01,
        correlation_sensitivity,
        rate_grid_min,
        rate_grid_max,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(TwoFactorCbResult {
        report,
        baseline_1d_clean_price,
        stochastic_rate_credit_adjustment,
        rate_volatility_dv01,
        correlation_sensitivity,
        rate_grid_min,
        rate_grid_max,
    })
}
