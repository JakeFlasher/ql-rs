use super::*;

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

pub(crate) fn add_heston_mixed_derivative(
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
