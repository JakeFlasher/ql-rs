use super::*;

/// Parameters for the backward issuer/holder reset policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcBackwardResetGameConfig {
    pub base_config: LsmcConfig,
    /// Issuer dilution cost per unit of additional option value, in [0, 2].
    pub issuer_dilution_cost_weight: f64,
    /// Forward training dispersion probability, in [0, 1].
    pub exploratory_reset_probability: f64,
    /// Minimum put-counter progress outside the defense window, in [0, 1].
    pub min_put_counter_progress_for_reset: f64,
}

impl Default for LsmcBackwardResetGameConfig {
    fn default() -> Self {
        Self {
            base_config: LsmcConfig::default(),
            issuer_dilution_cost_weight: 0.65,
            exploratory_reset_probability: 0.35,
            min_put_counter_progress_for_reset: 0.4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcBackwardResetGameReport {
    pub base_report: CbPriceReport,
    pub unreset_price: f64,
    pub backward_reset_uplift: f64,
    pub expected_reset_count: f64,
    pub put_exercise_probability_without_reset: f64,
    pub put_exercise_probability_with_reset: f64,
    pub conversion_probability_with_reset: f64,
}

pub fn evaluate_lsmc_backward_reset_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcBackwardResetGameConfig,
) -> Result<LsmcBackwardResetGameReport, CbPricingError> {
    for (value, upper, name) in [
        (
            config.issuer_dilution_cost_weight,
            2.0,
            "issuer dilution cost",
        ),
        (
            config.exploratory_reset_probability,
            1.0,
            "exploratory reset probability",
        ),
        (
            config.min_put_counter_progress_for_reset,
            1.0,
            "put counter progress",
        ),
    ] {
        if !value.is_finite() || !(0.0..=upper).contains(&value) {
            return Err(CbPricingError::InvalidRequest(format!(
                "{name} is outside its domain"
            )));
        }
    }
    // Validate the original reset inputs too, before disabling them for the baseline.
    if let Some(policy) = config.base_config.endogenous_reset {
        policy.validate()?;
    }
    if !config.base_config.downward_reset_probability.is_finite()
        || !(0.0..=1.0).contains(&config.base_config.downward_reset_probability)
    {
        return Err(CbPricingError::InvalidRequest(
            "downward reset probability is outside its domain".into(),
        ));
    }
    let baseline_config = LsmcConfig {
        enable_auto_downward_reset: false,
        downward_reset_probability: 0.0,
        endogenous_reset: None,
        ..config.base_config
    };
    let baseline = price_lsmc_cb(contract, market, &baseline_config)?;
    let unreset_price = baseline.total_price;
    let without_put = baseline.diagnostics.probabilities.holder_put;
    let mut reset_count = 0.0;
    let (candidate, _, _, _) = price_lsmc_cb_internal(
        contract,
        market,
        &config.base_config,
        false,
        false,
        Some((config, &mut reset_count)),
        None,
        None,
    )?;
    // The holder can retain the unreset strategy at inception. Select the whole
    // policy/report, not a clipped price with inconsistent exercise diagnostics.
    let base_report = if candidate.total_price >= unreset_price && reset_count > 0.0 {
        candidate
    } else {
        reset_count = 0.0;
        baseline
    };
    Ok(LsmcBackwardResetGameReport {
        backward_reset_uplift: base_report.total_price - unreset_price,
        unreset_price,
        expected_reset_count: reset_count,
        put_exercise_probability_without_reset: without_put,
        put_exercise_probability_with_reset: base_report.diagnostics.probabilities.holder_put,
        conversion_probability_with_reset: base_report.diagnostics.probabilities.conversion,
        base_report,
    })
}

/// Evaluate LSMC Greeks with common-random-number pathwise/LR references.
///
/// Central bumps freeze the base pathwise exercise actions and reuse the exact
/// path uniforms. Terminal contractual payoffs and default cashflows still
/// respond to the bumped market; stopping regressions are never refitted.
/// This is the deterministic finite-sample counterpart of the envelope and
/// score estimators: smooth path contributions are represented by the central
/// pathwise/LR estimates, while the bump columns expose the validation
/// references and their discrepancy gate.
pub fn evaluate_lsmc_pathwise_lr_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    request: &DiagnosticsRequest,
) -> Result<LsmcGreeksReport, CbPricingError> {
    evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(contract, market, config, request, 1e-4)
}

/// Validation bump size is an annual hazard shift; both CS01 columns retain
/// one-basis-point units. The pathwise/weak estimate is independent of this bump.
pub fn evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    request: &DiagnosticsRequest,
    credit_bump: f64,
) -> Result<LsmcGreeksReport, CbPricingError> {
    if !credit_bump.is_finite() || credit_bump <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "credit validation bump must be finite and positive".into(),
        ));
    }
    if config.jdcev.is_some()
        || config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || config.daily_stock_price_limit_pct.is_some()
        || config.daily_suspension_probability.is_some()
        || config.mandatory_terms.is_some()
        || config.dilution.is_some()
        || config.face_value_delisting.is_some()
        || (contract.spec.spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
            && contract.spec.spec.conversion.exchangeable_dividend_rule
                == crate::contract::ExchangeableDividendRule::ProportionalSpot
            && contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .any(|a| matches!(a, CorporateAction::Dividend { .. })))
    {
        return Err(CbPricingError::UnsupportedClause(
            "pathwise/LR Greeks require the supported fixed-strike GBM payoff law".into(),
        ));
    }
    let _ = request;
    let (base, pathwise_stats, _, policy) =
        price_lsmc_cb_internal(contract, market, config, false, true, None, None, None)?;
    let pathwise_stats = pathwise_stats.ok_or(CbPricingError::NonFiniteResult)?;
    let base_price = base.total_price;
    if !base_price.is_finite() || !market.spot.is_finite() || market.spot <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }

    // The validation bumps intentionally mirror the documented fixed sizes:
    // one percent of spot, one volatility point, one rate bp, and one credit
    // hazard bp. All eight calls retain the base exercise actions and seed.
    let spot_bump = 0.01 * market.spot;
    let vol_bump = 0.01;
    let rate_bump = 1e-4;
    let frozen_report = |bumped: ConvertibleMarketSnapshot| {
        price_lsmc_cb_internal(
            contract,
            &bumped,
            config,
            false,
            false,
            None,
            Some(&policy),
            None,
        )
        .map(|(report, _, _, _)| report)
    };
    let frozen_price = |bumped| frozen_report(bumped).map(|r| r.total_price);
    let up_spot = frozen_price(lsmc_bump_spot(market, spot_bump))?;
    let down_spot = frozen_price(lsmc_bump_spot(market, -spot_bump))?;
    let up_vol = frozen_price(lsmc_bump_vol(market, vol_bump))?;
    let down_vol = frozen_price(lsmc_bump_vol(market, -vol_bump))?;
    let up_rate = frozen_price(lsmc_bump_discount(market, rate_bump))?;
    let down_rate = frozen_price(lsmc_bump_discount(market, -rate_bump))?;
    let up_credit_report = frozen_report(lsmc_bump_credit(market, credit_bump))?;
    let down_credit_report = frozen_report(lsmc_bump_credit(market, -credit_bump))?;
    let up_credit = up_credit_report.total_price;
    let down_credit = down_credit_report.total_price;
    let all_values = [
        up_spot,
        down_spot,
        up_vol,
        down_vol,
        up_rate,
        down_rate,
        up_credit,
        down_credit,
    ];
    if all_values.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }

    let bump_delta = (up_spot - down_spot) / (2.0 * spot_bump);
    let bump_gamma = (up_spot - 2.0 * base_price + down_spot) / (spot_bump * spot_bump);
    let sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |s| s.flat_volatility);
    let bump_vega = (up_vol - down_vol) / (vol_bump + sigma.min(vol_bump));
    let bump_rho = (up_rate - down_rate) / (2.0 * rate_bump);
    // CS01 is reported as the price change for one hazard basis point.
    let credit_boundary = market
        .credit_curve
        .as_ref()
        .is_none_or(|c| c.hazard_rates.iter().any(|h| *h < credit_bump));
    let bump_cs01 = if credit_boundary {
        (up_credit - base_price) * (1e-4 / credit_bump)
    } else {
        (up_credit - down_credit) * (0.5e-4 / credit_bump)
    };

    // A rare default crossing makes a small CRN credit bump noisy even when
    // the zero-hazard weak estimator is deterministic. Include reference error.
    let credit_reference_se = (up_credit_report
        .monte_carlo_confidence_interval()
        .standard_error
        + if credit_boundary {
            base.monte_carlo_confidence_interval().standard_error
        } else {
            down_credit_report
                .monte_carlo_confidence_interval()
                .standard_error
        })
        * (if credit_boundary { 1e-4 } else { 0.5e-4 })
        / credit_bump;
    // These columns come from the same simulated paths used for the base
    // price.  The bump columns above are retained solely as CRN validation
    // references; they are never used to construct a pathwise/LR estimate.
    let LsmcPathwiseLrStats {
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
    } = pathwise_stats;

    // A symmetric scale is important for finite samples: a CRN bump can be
    // exactly zero when no simulated path changes exercise/default state,
    // while the unbiased LR sample remains non-zero.  The unit floor keeps
    // that comparison well-conditioned without feeding the bump back into
    // any estimator.
    let relative = |estimate: f64, reference: f64| {
        (estimate - reference).abs() / estimate.abs().max(reference.abs()).max(1.0)
    };
    let max_relative_discrepancy = [
        relative(pathwise_delta, bump_delta),
        relative(lr_gamma, bump_gamma),
        relative(pathwise_lr_vega, bump_vega),
        relative(pathwise_rho, bump_rho),
        relative(lr_cs01, bump_cs01),
    ]
    .into_iter()
    .fold(0.0, f64::max);
    Ok(LsmcGreeksReport {
        base_price,
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
        bump_delta,
        bump_gamma,
        bump_vega,
        bump_rho,
        bump_cs01,
        max_relative_discrepancy,
        validated_within_tolerance: [
            (pathwise_delta, bump_delta, pathwise_delta_se),
            (lr_gamma, bump_gamma, lr_gamma_se),
            (pathwise_lr_vega, bump_vega, pathwise_lr_vega_se),
            (pathwise_rho, bump_rho, pathwise_rho_se),
            (lr_cs01, bump_cs01, lr_cs01_se + credit_reference_se),
        ]
        .iter()
        .all(|(x, y, se)| (x - y).abs() <= 6.0 * se + 0.05 * y.abs().max(1.0)),
    })
}

pub(super) fn lsmc_bump_spot(
    market: &ConvertibleMarketSnapshot,
    absolute_bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    bumped.spot += absolute_bump;
    if let Some(surface) = &mut bumped.equity_surface {
        surface.spot = bumped.spot;
    }
    bumped
}

fn lsmc_bump_vol(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some(surface) = &mut bumped.equity_surface {
        surface.flat_volatility = (surface.flat_volatility + bump).max(0.0);
    }
    bumped
}

pub(super) fn lsmc_bump_discount(
    market: &ConvertibleMarketSnapshot,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    for (time, discount) in bumped
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(bumped.discount_curve.discounts.iter_mut())
    {
        *discount *= (-bump * time).exp();
    }
    bumped
}

fn lsmc_bump_credit(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    crate::calibration::apply_oas_shift(market, bump, crate::calibration::OasShiftMode::CreditOnly)
}

/// Independent fitted-policy and nested stopping-dual estimates. Legacy field names
/// are retained; with issuer exercise these are policy diagnostics, not certified
/// two-player game bounds. The signed gap is never clipped.
pub fn evaluate_lsmc_primal_dual_bounds(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<LsmcPrimalDualReport, CbPricingError> {
    if config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || config.daily_stock_price_limit_pct.is_some()
        || config.daily_suspension_probability.is_some()
        || config.face_value_delisting.is_some()
        || config.sampling_method != LsmcSamplingMethod::PhiloxAntithetic
    {
        return Err(CbPricingError::UnsupportedClause(
            "nested dual currently requires the plain Philox diffusion and contractual resets"
                .into(),
        ));
    }
    let mut evaluation_config = *config;
    evaluation_config.out_of_sample_evaluation = true;
    let (price, _, dual_stats, _) = price_lsmc_cb_internal(
        contract,
        market,
        &evaluation_config,
        true,
        false,
        None,
        None,
        None,
    )?;
    let primal_lower_bound = price.total_price;
    let primal_standard_error = price
        .diagnostics
        .convergence
        .absolute_errors
        .first()
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    let dual_stats = dual_stats.ok_or_else(|| {
        CbPricingError::Solver("out-of-sample paths are required for the martingale dual".into())
    })?;
    let dual_upper_bound = dual_stats.raw_dual_mean;
    let dual_standard_error = dual_stats.dual_standard_error.max(0.0);
    let duality_gap = dual_upper_bound - primal_lower_bound;
    Ok(LsmcPrimalDualReport {
        primal_lower_bound,
        primal_standard_error,
        dual_upper_bound,
        dual_standard_error,
        duality_gap,
        midpoint_estimate: 0.5 * (primal_lower_bound + dual_upper_bound),
        bond_floor: price.bond_floor,
        exercise_summary: price.exercise_summary,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_lsmc_dual_stats(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path_states: &[PathState],
    steps: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    deterministic_default: Option<usize>,
    terminal_context: &TerminalPayoffContext<'_>,
    step_schedules: &[LsmcStepSchedule<'_>],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
) -> Result<LsmcDualStats, CbPricingError> {
    let path_count = path_states.len();
    if path_count == 0 {
        return Ok(LsmcDualStats {
            raw_dual_mean: 0.0,
            dual_standard_error: 0.0,
        });
    }

    if steps == 0 || deterministic_default == Some(0) {
        let path = &path_states[0];
        let value = if deterministic_default == Some(0) {
            recovery_value_at(
                path,
                0,
                recovery_rate,
                equity_loss,
                default_policy,
                config.dilution.as_ref(),
            )
        } else {
            terminal_payoff(
                contract,
                path,
                0,
                terminal_context,
                config.dilution.as_ref(),
                config.mandatory_terms.as_ref(),
                &step_schedules[0],
                sigma,
            )
            .0
        };
        return Ok(LsmcDualStats {
            raw_dual_mean: value,
            dual_standard_error: 0.0,
        });
    }
    let mut dual_values = vec![0.0; path_count];
    for (index, path) in path_states.iter().enumerate() {
        let mut martingale = 0.0;
        let root = step_obstacles(
            contract,
            config,
            path,
            0,
            path.spots[0],
            &step_schedules[0],
            sigma,
        );
        let mut cumulative_coupon = step_bond_cash[0];
        let mut pathwise_max = root.conversion.max(root.put.unwrap_or(f64::NEG_INFINITY));
        for step in 1..=steps {
            let conditional = conditional_discounted_next_value(
                contract,
                config,
                path,
                step - 1,
                index,
                steps,
                recovery_rate,
                equity_loss,
                default_policy,
                deterministic_default,
                terminal_context,
                step_schedules,
                step_bond_cash,
                step_dfs,
                fitted_coefficients,
                degree,
                sigma,
            )?;
            let (value, action) = approximate_step_value(
                contract,
                config,
                path,
                step,
                path.spots[step],
                steps,
                terminal_context,
                &step_schedules[step],
                step_bond_cash,
                fitted_coefficients,
                degree,
                sigma,
                recovery_rate,
                equity_loss,
                default_policy,
                path.default_step == Some(step),
            );
            martingale += step_dfs[step] * value - step_dfs[step - 1] * conditional;

            let immediate = if action == Some(StoppingAction::Default) {
                recovery_value_at_spot(
                    path,
                    step,
                    path.spots[step],
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                )
            } else if step == steps {
                // terminal_payoff already includes the terminal coupon and any
                // redemption cash, so it is the complete terminal reward.
                value
            } else {
                let obstacles = step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &step_schedules[step],
                    sigma,
                );
                let holder_reward = obstacles
                    .conversion
                    .max(obstacles.put.unwrap_or(f64::NEG_INFINITY))
                    .max(0.0);
                if action == Some(StoppingAction::IssuerCall) {
                    obstacles.call.unwrap_or(holder_reward).max(0.0)
                } else {
                    // H_s is the reward available if stopped at s, not only
                    // the reward selected by the fitted stopping rule.  The
                    // fitted action is used only to identify an issuer-call
                    // endpoint of the game path.
                    holder_reward
                }
            };
            let h_value = cumulative_coupon + step_dfs[step] * immediate;
            pathwise_max = pathwise_max.max(h_value - martingale);
            if action != Some(StoppingAction::Default) {
                cumulative_coupon += step_dfs[step] * step_bond_cash[step];
            }

            // The dual maximum stops at default or at the first issuer call
            // imposed by the fitted game policy.  Conversion/put actions are
            // holder stopping choices and therefore remain candidates only at
            // this step; the path is otherwise allowed to continue.
            if path.default_step == Some(step) || action == Some(StoppingAction::IssuerCall) {
                break;
            }
        }
        dual_values[index] = if pathwise_max.is_finite() {
            pathwise_max
        } else {
            0.0
        };
    }
    let (raw_dual_mean, dual_standard_error) = pair_mean_and_se(&dual_values);
    Ok(LsmcDualStats {
        raw_dual_mean,
        dual_standard_error,
    })
}

/// Evaluate supplied continuation coefficients or frozen pathwise actions.
/// This contains no regression solve; terminal/default cashflows remain live.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_paths_with_coefficients(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path_states: &[PathState],
    steps: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
    mandatory_terms: Option<&crate::contract::MandatoryConversionTerms>,
    terminal_context: &TerminalPayoffContext<'_>,
    step_schedules: &[LsmcStepSchedule<'_>],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
    frozen_policy: Option<&LsmcStoppingPolicy>,
) -> Result<EvaluatedPathSet, CbPricingError> {
    let mut values = vec![0.0; path_states.len()];
    let mut stopping = vec![StoppingAction::Redemption; path_states.len()];
    let mut stopped_step = path_states
        .iter()
        .map(|path| path.default_step.unwrap_or(steps))
        .collect::<Vec<_>>();
    for (index, path) in path_states.iter().enumerate() {
        match path.default_step {
            Some(step) if step == steps => {
                values[index] = recovery_value_at(
                    path,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    dilution,
                );
                stopping[index] = StoppingAction::Default;
            }
            Some(_) => {
                values[index] = 0.0;
                stopping[index] = StoppingAction::Default;
            }
            None => {
                let (value, action) = terminal_payoff(
                    contract,
                    path,
                    steps,
                    terminal_context,
                    dilution,
                    mandatory_terms,
                    &step_schedules[steps],
                    sigma,
                );
                values[index] = value;
                stopping[index] = action;
            }
        }
    }

    for step in (1..steps).rev() {
        for (value, path) in values.iter_mut().zip(path_states) {
            *value *= path_discount(path, step_dfs, step + 1) / path_discount(path, step_dfs, step);
        }
        let schedule = &step_schedules[step];
        for (index, path) in path_states.iter().enumerate() {
            if path.default_step == Some(step) {
                values[index] = recovery_value_at(
                    path,
                    step,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    dilution,
                );
                stopping[index] = StoppingAction::Default;
            } else if path.default_step.is_some_and(|default| default < step) {
                values[index] = 0.0;
                stopping[index] = StoppingAction::Default;
            }
        }
        let coefficients = fitted_coefficients.get(step).copied().unwrap_or([0.0; 20]);
        let cash = step_bond_cash[step];
        for (index, path) in path_states.iter().enumerate() {
            if !path.default_step.is_none_or(|default| default > step) {
                continue;
            }
            values[index] += cash;
            if frozen_policy.is_some_and(|policy| {
                policy.steps[index] != step || policy.actions[index] == StoppingAction::Default
            }) {
                continue;
            }
            let basis = continuation_basis(path, step, degree, config.basis_degree);
            let continuation = (dot(&coefficients[..degree], &basis[..degree]) + cash).max(0.0);
            let obstacles = step_obstacles(
                contract,
                config,
                path,
                step,
                path.spots[step],
                schedule,
                sigma,
            );
            if let Some(policy) = frozen_policy {
                let action = policy.actions[index];
                let payoff = match action {
                    StoppingAction::Conversion => obstacles.conversion,
                    StoppingAction::HolderPut => obstacles.put.ok_or_else(|| {
                        CbPricingError::InvalidRequest("frozen put is unavailable".into())
                    })?,
                    StoppingAction::IssuerCall => obstacles.call.ok_or_else(|| {
                        CbPricingError::InvalidRequest("frozen call is unavailable".into())
                    })?,
                    _ => continue,
                };
                values[index] = payoff;
                stopping[index] = action;
                stopped_step[index] = step;
                continue;
            }
            let decision = exercise_action(contract, schedule, continuation, obstacles);
            let (best, action) = decision.map_or((continuation, None), |(v, a)| (v, Some(a)));
            if let Some(action) = action {
                values[index] = best;
                stopping[index] = action;
                stopped_step[index] = step;
            }
        }
    }
    for (value, path) in values.iter_mut().zip(path_states) {
        *value *= path_discount(path, step_dfs, usize::from(steps > 0));
    }
    Ok((values, stopping, stopped_step))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_lsmc_pathwise_lr_stats(
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    path_states: &[PathState],
    values: &[f64],
    stopped_step: &[usize],
    stopped_equity_payoff: &[f64],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    step_schedules: &[LsmcStepSchedule<'_>],
    steps: usize,
    sigma: f64,
    effective_spot: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
) -> LsmcPathwiseLrStats {
    let count = path_states.len().min(values.len());
    if count == 0 {
        return LsmcPathwiseLrStats {
            pathwise_delta: 0.0,
            pathwise_delta_se: 1e-12,
            lr_gamma: 0.0,
            lr_gamma_se: 1e-12,
            pathwise_lr_vega: 0.0,
            pathwise_lr_vega_se: 1e-12,
            pathwise_rho: 0.0,
            pathwise_rho_se: 1e-12,
            lr_cs01: 0.0,
            lr_cs01_se: 1e-12,
        };
    }

    let parity_multiplier = market
        .cross_currency
        .map_or(1.0, |terms| terms.parity_fx_multiplier());
    let spot_scale = effective_spot.max(1e-12);
    let base_discount = step_dfs.first().copied().unwrap_or(1.0).max(1e-12);

    let mut discounted_equity = vec![0.0; count];
    let mut delta_samples = vec![0.0; count];
    let mut k_values = vec![1usize; count];
    for index in 0..count {
        let k = stopped_step.get(index).copied().unwrap_or(steps).min(steps);
        k_values[index] = k;
        let payoff = stopped_equity_payoff.get(index).copied().unwrap_or(0.0);
        let df = step_dfs.get(k).copied().unwrap_or(0.0) / base_discount;
        discounted_equity[index] = df * payoff;
        let path = &path_states[index];
        delta_samples[index] = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.spot_tangents[k] * parity_multiplier
        } else {
            0.0
        };
    }
    let (pathwise_delta, pathwise_delta_se) = pair_mean_and_se(&delta_samples);
    let mut gamma_samples = vec![0.0; count];
    let mut vega_samples = vec![0.0; count];
    let mut rho_samples = vec![0.0; count];
    let mut cs01_samples = vec![0.0; count];
    for index in 0..count {
        let k = k_values[index];
        if k == 0 {
            continue;
        }
        let t = step_schedules[k].time.max(f64::MIN_POSITIVE);
        let delta_i = delta_samples[index];

        let first_dt = step_schedules[1].dt;
        let first_z = path_states[index]
            .step_normals
            .first()
            .copied()
            .unwrap_or(0.0);
        gamma_samples[index] = if sigma == 0.0 {
            0.0
        } else {
            delta_i * (first_z / (spot_scale * sigma * first_dt.sqrt()) - 1.0 / spot_scale)
        };
        let path = &path_states[index];
        vega_samples[index] = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.volatility_tangents[k]
        } else {
            0.0
        };

        let mut coupon_rate_term = 0.0;
        let mut coupon_value = 0.0;
        for (step, schedule) in step_schedules.iter().enumerate().take(k).skip(1) {
            let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
            let time = schedule.time;
            let cash = step_bond_cash.get(step).copied().unwrap_or(0.0);
            coupon_rate_term += time * discount * cash;
            coupon_value += discount * cash;
        }
        let equity_rate = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.rate_tangents[k]
        } else {
            0.0
        };
        rho_samples[index] = -coupon_rate_term - t * (values[index] - coupon_value) + equity_rate;

        {
            let path = &path_states[index];
            let mut cs01 = 0.0;
            let mut earned_cash = 0.0;
            for (step, schedule) in step_schedules.iter().enumerate().take(k + 1).skip(1) {
                // Once a path has defaulted there is no later survival score;
                // stopping at k likewise limits the LR sum to the observed
                // trajectory, as required by the single-pass estimator.
                if path.default_step.is_some_and(|default| default < step) {
                    break;
                }
                let hazard = config.jdcev.map_or(schedule.hazard, |params| {
                    params.local_hazard(path.spots[step.saturating_sub(1)], schedule.hazard)
                });
                let hazard = hazard.max(0.0);
                let dt = schedule.dt;
                if schedule.default_prob >= 1.0 - 1e-12 {
                    break;
                }
                let default_probability = -(-hazard * dt).exp_m1();
                let is_default = path.default_step == Some(step);
                let recovery = recovery_value_at(
                    path,
                    step,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                );
                let continuation_or_stopped_value = (values[index] - earned_cash)
                    / (step_dfs.get(step).copied().unwrap_or(1.0).max(1e-12) / base_discount);
                let jump = recovery - continuation_or_stopped_value;
                let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
                if default_probability == 0.0 {
                    // Weak derivative of this zero-intensity interval, conditional
                    // on its surviving path. Past cash and later stopped exposure
                    // are excluded; recovery is paid at the engine's step date.
                    cs01 += 1e-4 * dt * discount * jump;
                    if step < k {
                        earned_cash += discount * step_bond_cash[step];
                    }
                    continue;
                }
                let poisson_score = if is_default {
                    (1.0 - default_probability) / default_probability
                } else {
                    -1.0
                };
                // The realised branch is C_s + 1_{default}(R_s-C_s), so its
                // Poisson score has expectation dt*(1-p_s)(R_s-C_s).
                let realised = continuation_or_stopped_value + if is_default { jump } else { 0.0 };
                let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
                cs01 += 1e-4 * dt * discount * realised * poisson_score;
                if step < k {
                    earned_cash += discount * step_bond_cash[step];
                }
                if is_default {
                    break;
                }
            }
            cs01_samples[index] = cs01;
        }
    }

    let (lr_gamma, lr_gamma_se) = pair_mean_and_se(&gamma_samples);
    let (pathwise_lr_vega, pathwise_lr_vega_se) = pair_mean_and_se(&vega_samples);
    let (pathwise_rho, pathwise_rho_se) = pair_mean_and_se(&rho_samples);
    let (lr_cs01, lr_cs01_se) = pair_mean_and_se(&cs01_samples);
    LsmcPathwiseLrStats {
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
    }
}

pub(super) fn reset_game_basis(
    spot: f64,
    strike: f64,
    initial_strike: f64,
    put: f64,
    call: f64,
    degree: usize,
) -> [f64; 20] {
    let n = degree.min(6) + 1;
    let (mut basis, _) = chebyshev_basis_stack(spot / strike.max(1e-12), n);
    let x = ((spot / strike - 1.0) / (spot / strike + 1.0)).clamp(-1.0, 1.0);
    let k = strike / initial_strike - 1.0;
    basis[n] = k;
    basis[n + 1] = k * k;
    basis[n + 2] = x * k;
    basis[n + 3] = put.clamp(0.0, 1.0);
    basis[n + 4] = call.clamp(0.0, 1.0);
    basis
}

/// Conditional cash floor used only for policy decisions (never future default information).
pub(super) fn expected_game_floor(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    time: f64,
    principal: f64,
    recovery: f64,
    policy: DefaultResolutionPolicy,
) -> f64 {
    let mut floor = 0.0;
    let mut previous = time;
    let mut survival = 1.0;
    let df = market.discount_factor(time).max(1e-12);
    for event in &contract.event_book.events {
        let t = (event.date - contract.valuation_date) as f64 / 365.0;
        if t <= time || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption) {
            continue;
        }
        let next_survival =
            survival * (-market.hazard_rate((previous + t) * 0.5).max(0.0) * (t - previous)).exp();
        if policy != DefaultResolutionPolicy::StockSettlement {
            floor += (survival - next_survival)
                * recovery
                * principal
                * market.discount_factor((previous + t) * 0.5)
                / df;
        }
        floor += next_survival * event.cash_amount * market.discount_factor(t) / df;
        survival = next_survival;
        previous = t;
    }
    floor
}

fn reset_game_action(continuation: f64, obstacles: StepObstacles) -> Option<(f64, StoppingAction)> {
    let mut best = continuation;
    let mut action = None;
    if obstacles.conversion > best {
        best = obstacles.conversion;
        action = Some(StoppingAction::Conversion);
    }
    if let Some(put) = obstacles.put
        && put > best
    {
        best = put;
        action = Some(StoppingAction::HolderPut);
    }
    if let Some(call) = obstacles.call
        && best > call
    {
        if obstacles.conversion >= call {
            best = obstacles.conversion;
            action = Some(StoppingAction::Conversion);
        } else {
            best = call;
            action = Some(StoppingAction::IssuerCall);
        }
    }
    action.map(|action| (best, action))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_reset_game(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    paths: &[PathState],
    schedules: &[LsmcStepSchedule<'_>],
    cash: &[f64],
    dfs: &[f64],
    conditional_floors: &[f64],
    terminal: &TerminalPayoffContext<'_>,
    recovery: f64,
    equity_loss: f64,
    policy: DefaultResolutionPolicy,
    sigma: f64,
) -> Result<Vec<[f64; 20]>, CbPricingError> {
    let steps = schedules.len() - 1;
    let n = config.basis_degree.min(6) + 6;
    let mut fits = vec![[0.0; 20]; steps + 1];
    let mut values = vec![0.0; paths.len()];
    let mut floors = vec![0.0; paths.len()];
    for (i, path) in paths.iter().enumerate() {
        if path.default_step.is_none() {
            values[i] = terminal_payoff(
                contract,
                path,
                steps,
                terminal,
                config.dilution.as_ref(),
                config.mandatory_terms.as_ref(),
                &schedules[steps],
                sigma,
            )
            .0;
            floors[i] = terminal.terminal_cash;
        } else if path.default_step == Some(steps) {
            values[i] = recovery_value_at(
                path,
                steps,
                recovery,
                equity_loss,
                policy,
                config.dilution.as_ref(),
            );
            floors[i] = recovery_bond_cash_at(path, steps, recovery, policy);
        }
    }
    for step in (1..steps).rev() {
        let discount = dfs[step + 1] / dfs[step].max(1e-12);
        let mut matrix = [[0.0; 20]; 20];
        let mut rhs = [0.0; 20];
        let mut count = 0.0;
        for (i, path) in paths.iter().enumerate() {
            debug_assert!(
                !path.reset_executed[step]
                    || (path.reset_active[step]
                        && path.conversion_prices[step] >= path.ma20_spots[step])
            );
            values[i] *= discount;
            floors[i] *= discount;
            if path.default_step == Some(step) {
                values[i] = recovery_value_at(
                    path,
                    step,
                    recovery,
                    equity_loss,
                    policy,
                    config.dilution.as_ref(),
                );
                floors[i] = recovery_bond_cash_at(path, step, recovery, policy);
            }
            if path.default_step.is_some_and(|d| d <= step) {
                continue;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let excess = (values[i] - floors[i]).max(0.0);
            count += 1.0;
            for j in 0..n {
                rhs[j] += basis[j] * excess;
                for k in 0..n {
                    matrix[j][k] += basis[j] * basis[k];
                }
            }
        }
        if count > 0.0 {
            let mean = rhs[0] / count;
            if solve_scaled_stack(&matrix, &mut rhs, n) {
                fits[step] = rhs;
            } else {
                fits[step][0] = mean;
            }
        }
        for (i, path) in paths.iter().enumerate() {
            if path.default_step.is_some_and(|d| d <= step) {
                continue;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let continuation =
                conditional_floors[step] + dot(&fits[step], &basis).max(0.0) + cash[step];
            values[i] += cash[step];
            floors[i] += cash[step];
            if let Some((value, _)) = reset_game_action(
                continuation,
                step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &schedules[step],
                    sigma,
                ),
            ) {
                values[i] = value;
            }
        }
    }
    Ok(fits)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_reset_game_paths(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    paths: &[PathState],
    schedules: &[LsmcStepSchedule<'_>],
    cash: &[f64],
    dfs: &[f64],
    conditional_floors: &[f64],
    terminal: &TerminalPayoffContext<'_>,
    fits: &[[f64; 20]],
    recovery: f64,
    equity_loss: f64,
    policy: DefaultResolutionPolicy,
    sigma: f64,
) -> EvaluatedPathSet {
    let steps = schedules.len() - 1;
    let mut values = vec![0.0; paths.len()];
    let mut actions = vec![StoppingAction::Redemption; paths.len()];
    let mut stops = vec![steps; paths.len()];
    for (i, path) in paths.iter().enumerate() {
        for step in 1..=steps {
            let discount = dfs[step] / dfs[0].max(1e-12);
            if path.default_step == Some(step) {
                values[i] += discount
                    * recovery_value_at(
                        path,
                        step,
                        recovery,
                        equity_loss,
                        policy,
                        config.dilution.as_ref(),
                    );
                actions[i] = StoppingAction::Default;
                stops[i] = step;
                break;
            }
            if step == steps {
                let (payoff, action) = terminal_payoff(
                    contract,
                    path,
                    step,
                    terminal,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &schedules[step],
                    sigma,
                );
                values[i] += discount * payoff;
                actions[i] = action;
                break;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let floor = conditional_floors[step];
            let continuation = floor + dot(&fits[step], &basis).max(0.0) + cash[step];
            if let Some((payoff, action)) = reset_game_action(
                continuation,
                step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &schedules[step],
                    sigma,
                ),
            ) {
                values[i] += discount * payoff;
                actions[i] = action;
                stops[i] = step;
                break;
            }
            values[i] += discount * cash[step];
        }
    }
    (values, actions, stops)
}
