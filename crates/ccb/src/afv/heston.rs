use super::*;

/// Configuration for the two-dimensional Heston stochastic-volatility CB PDE.
///
/// With fixed FX, variance describes the equity and its local volatility
/// sets the quanto drift. With floating FX, variance describes conversion
/// parity, initialized at the combined equity–FX variance. The model has
/// no separate stochastic FX factor.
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

impl HestonCbConfig {
    pub(crate) fn afv_config(&self) -> AfvPdeConfig {
        AfvPdeConfig {
            spot_nodes: self.spot_nodes,
            time_steps: self.time_steps,
            max_working_cells: 4_000_000 / self.variance_states,
            future_trigger_mode: self.future_trigger_mode,
            enable_extended_clauses: self.enable_extended_clauses,
            jdcev: self.jdcev,
            dilution: self.dilution,
            mandatory_terms: self.mandatory_terms,
            ..AfvPdeConfig::default()
        }
    }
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
    /// Flat-volatility control in cash per unit, excluding accrued interest.
    pub baseline_flat_vol_clean_price: f64,
    /// Difference between the two dirty prices.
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

pub(crate) fn add_heston_mixed_derivative<'a>(
    values: &mut [Vec<f64>],
    variance_grid: &[f64],
    spots: &[f64],
    config: &HestonCbConfig,
    dt: f64,
    dx: f64,
    scratch: (&'a mut [f64], &'a mut [f64]),
) {
    if config.vol_of_vol_xi == 0.0 || config.spot_vol_correlation_rho == 0.0 {
        return;
    }
    // Keep only the two source rows that would otherwise be overwritten.
    let (mut lower, mut saved) = scratch;
    lower.copy_from_slice(&values[0]);
    let dv = variance_grid[1] - variance_grid[0];
    for j in 1..variance_grid.len() - 1 {
        saved.copy_from_slice(&values[j]);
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
            let cross = values[j + 1][i + 1] - values[j + 1][i - 1] - lower[i + 1] + lower[i - 1];
            values[j][i] += scale * leverage * cross;
        }
        std::mem::swap(&mut lower, &mut saved);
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
    contract.validate_market_identity(market)?;

    crate::resolve::validate_clause_owners(contract)?;
    let afv = config.afv_config();
    afv.validate_clauses(contract)?;
    afv.validate_class(contract)?;
    let (effective_spot, _, sigma_0) = afv_market_inputs(market, None)?;
    let initial_variance = sigma_0 * sigma_0;
    if contract.closed_lifecycle() {
        validate_spot_domain(effective_spot, config.grid_std_devs, config.spot_nodes)?;
        return Ok((AfvPdeResult::settled(contract), Vec::new()));
    }
    let maturity = contract.pricing_horizon();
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
    let m = config.spot_nodes;
    let states = config.variance_states;
    let dx = 2.0 * config.grid_std_devs / (m - 1) as f64;
    let x_nodes = (0..m)
        .map(|index| -config.grid_std_devs + index as f64 * dx)
        .collect::<Vec<_>>();
    let spots = spot_axis(effective_spot, x_nodes.iter().copied(), false)?;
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
    if times.len() < 2 {
        return Err(CbPricingError::Solver("empty Heston time grid".into()));
    }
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
    let mut values = vec![values; states];
    let mut bond_values = vec![bonds; states];
    let projection_config = heston_event_projection_config(config);
    let zero_grid = vec![0.0; states];
    let sigmas = variance_grid.iter().map(|v| v.sqrt()).collect::<Vec<_>>();
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = market.borrow_rate(maturity)?;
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
            maturity,
            (&mut scratch_c, &mut scratch_d),
            market.hazard_rate(maturity).max(0.0),
            terminal_rf,
            terminal_borrow,
            sigma_0,
            Some(&sigmas),
            Some(&terminal),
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
    let mut transverse = vec![0.0; states];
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
        let rf = market.instantaneous_rate(left_time, right_time);
        let borrow = market.average_borrow_rate(left_time, right_time);
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let diluted_ratio_after = diluted_conversion_ratio(terms_after.1, config.dilution.as_ref());
        let base_hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        let cash_recovery = recovery * principal_schedule.at(left_time);

        for variance_index in 0..states {
            let local_sigma_base = sigmas[variance_index];
            for spot_index in 0..m {
                let spot_i = spots[spot_index];
                let sigma_i = config.jdcev.map_or(local_sigma_base, |params| {
                    params.local_volatility(spot_i, local_sigma_base)
                });
                let local_hazard_i = config.jdcev.map_or(base_hazard, |params| {
                    params.local_hazard(spot_i, base_hazard)
                });
                let hazard_i = local_hazard_i.max(0.0);
                let equity = diluted_ratio_after * (1.0 - equity_loss) * spot_i;
                let (default_total, default_cash) =
                    default_policy.continuous_payoffs(cash_recovery, equity);
                rhs[spot_index] =
                    values[variance_index][spot_index] + dt * hazard_i * default_total;
                bond_rhs[spot_index] =
                    bond_values[variance_index][spot_index] + dt * hazard_i * default_cash;
                if spot_index == 0 || spot_index + 1 == m {
                    tri_l[spot_index] = 0.0;
                    tri_u[spot_index] = 0.0;
                    tri_d[spot_index] = 1.0 + dt * (rf + hazard_i);
                } else {
                    let half_variance = 0.5 * sigma_i * sigma_i;
                    let compensation = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                        hazard_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu = rf - node_borrow(market, borrow, rf, sigma_i) + compensation
                        - half_variance;
                    let (left, right, diagonal) = uniform_log_operator(
                        half_variance * inv_dx2,
                        mu * inv_2dx,
                        mu * inv_dx,
                        rf,
                        hazard_i,
                    );
                    tri_l[spot_index] = -dt * left;
                    tri_u[spot_index] = -dt * right;
                    tri_d[spot_index] = 1.0 - dt * diagonal;
                }
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut next_values[variance_index],
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut next_bonds[variance_index],
            )?;
        }

        for rows in [&mut next_values, &mut next_bonds] {
            add_heston_mixed_derivative(
                rows,
                &variance_grid,
                &spots,
                config,
                dt,
                dx,
                (&mut scratch_c, &mut scratch_d),
            );
            implicit_slice_solve(
                rows,
                &variance_lower,
                &variance_diagonal,
                &variance_upper,
                dt,
                &mut transverse,
            )?;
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
            left_time,
            (&mut scratch_c, &mut scratch_d),
            base_hazard,
            rf,
            borrow,
            sigma_0,
            Some(&sigmas),
            None,
            config.future_trigger_mode,
        )?;
        std::mem::swap(&mut values, &mut next_values);
        std::mem::swap(&mut bond_values, &mut next_bonds);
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
    let mut diagnostics = ModelDiagnostics::for_contract(contract);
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
    let (_, _, sigma_0) = afv_market_inputs(market, None)?;
    let initial_variance = sigma_0 * sigma_0;
    let flat_config = HestonCbConfig {
        vol_of_vol_xi: 0.0,
        long_run_variance_theta: initial_variance,
        spot_vol_correlation_rho: 0.0,
        ..*config
    };
    let baseline = heston_core_price(contract, market, &flat_config)?.0;
    if contract.closed_lifecycle() {
        return Ok(HestonCbResult {
            report: baseline,
            baseline_flat_vol_clean_price: 0.0,
            stochastic_vol_adjustment: 0.0,
            vol_of_vol_vega: 0.0,
            spot_vol_correlation_vanna: 0.0,
            variance_grid: Vec::new(),
        });
    }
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
    let baseline_flat_vol_clean_price = baseline.total_price - contract.accrued_cash();
    let stochastic_vol_adjustment = report.total_price - baseline.total_price;
    let outputs = [
        report.total_price,
        report.bond_floor,
        baseline_flat_vol_clean_price,
        stochastic_vol_adjustment,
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
        baseline_flat_vol_clean_price,
        stochastic_vol_adjustment,
        vol_of_vol_vega,
        spot_vol_correlation_vanna,
        variance_grid,
    })
}
