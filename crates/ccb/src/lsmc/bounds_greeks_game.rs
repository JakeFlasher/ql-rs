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

/// The reset policy conditions its cash floor on the scheduled payments
/// and any contractual default. For state-dependent credit the floor uses
/// the opening spot as a proxy. Applied decisions use independent paths.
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
/// The pathwise and likelihood-ratio estimators use the stopped path cashflows.
/// The optional bond-floor control applies to the base price and validation
/// bumps only.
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
    if contract.closed_lifecycle() {
        // The claim is identically zero. A validation bump could itself
        // underflow or push a valid market quote outside its domain.
        return Ok(LsmcGreeksReport {
            base_price: 0.,
            pathwise_delta: 0.,
            pathwise_delta_se: 0.,
            lr_gamma: 0.,
            lr_gamma_se: 0.,
            pathwise_lr_vega: 0.,
            pathwise_lr_vega_se: 0.,
            pathwise_rho: 0.,
            pathwise_rho_se: 0.,
            lr_cs01: 0.,
            lr_cs01_se: 0.,
            bump_delta: 0.,
            bump_gamma: 0.,
            bump_vega: 0.,
            bump_rho: 0.,
            bump_cs01: 0.,
            max_relative_discrepancy: 0.,
            validated_within_tolerance: true,
        });
    }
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
    let bump_gamma = (up_spot - 2.0 * base_price + down_spot) / spot_bump / spot_bump;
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

    if [
        pathwise_delta,
        lr_gamma,
        pathwise_lr_vega,
        pathwise_rho,
        lr_cs01,
        bump_delta,
        bump_gamma,
        bump_vega,
        bump_rho,
        bump_cs01,
    ]
    .iter()
    .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }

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
    fitted_coefficients: &[ContinuationFit],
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
        // Reuse the child storage. Each draw overwrites the next node
        // using the outer path's history at the current node.
        let mut child = path.clone();
        child.default_step = deterministic_default;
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
                &mut child,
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
            let (value, holder_reward) = approximate_step_value(
                contract,
                config,
                path,
                step,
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

            let immediate = holder_reward.unwrap_or(value);
            let h_value = cumulative_coupon + step_dfs[step] * immediate;
            pathwise_max = pathwise_max.max(h_value - martingale);
            // Only voluntary holder choices leave later stopping dates available.
            if holder_reward.is_none() {
                break;
            }
            cumulative_coupon += step_dfs[step] * step_bond_cash[step];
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

/// The same cashflows and discounting apply in training, out-of-sample
/// evaluation and frozen-policy validation.
pub(super) struct LsmcRollback<'a> {
    pub(super) contract: &'a ResolvedConvertibleBond,
    pub(super) config: &'a LsmcConfig,
    pub(super) schedules: &'a [LsmcStepSchedule<'a>],
    pub(super) cash: &'a [f64],
    pub(super) dfs: &'a [f64],
    pub(super) terminal: &'a TerminalPayoffContext<'a>,
    pub(super) recovery_rate: f64,
    pub(super) equity_loss: f64,
    pub(super) sigma: f64,
}

impl LsmcRollback<'_> {
    fn recovery(&self, path: &PathState, step: usize) -> f64 {
        recovery_value_at(
            path,
            step,
            self.recovery_rate,
            self.equity_loss,
            self.contract.spec.spec.default_terms.policy,
            self.config.dilution.as_ref(),
        )
    }

    pub(super) fn terminal_values(&self, paths: &[PathState]) -> EvaluatedPathSet {
        let last = self.schedules.len() - 1;
        let mut values = Vec::with_capacity(paths.len());
        let mut actions = Vec::with_capacity(paths.len());
        let mut stops = Vec::with_capacity(paths.len());
        for path in paths {
            let (payoff, action) = match path.default_step {
                Some(step) if step == last => (self.recovery(path, last), StoppingAction::Default),
                Some(_) => (0.0, StoppingAction::Default),
                None => terminal_payoff(
                    self.contract,
                    path,
                    last,
                    self.terminal,
                    self.config.dilution.as_ref(),
                    self.config.mandatory_terms.as_ref(),
                    &self.schedules[last],
                    self.sigma,
                ),
            };
            values.push(payoff);
            actions.push(action);
            stops.push(path.default_step.unwrap_or(last));
        }
        (values, actions, stops)
    }

    pub(super) fn step_back(&self, paths: &[PathState], values: &mut [f64], step: usize) {
        for (value, path) in values.iter_mut().zip(paths) {
            if path.default_step == Some(step) {
                *value = self.recovery(path, step);
            } else if path.default_step.is_none_or(|d| d > step) {
                *value *=
                    path_discount(path, self.dfs, step + 1) / path_discount(path, self.dfs, step);
            }
        }
    }

    pub(super) fn discount_to_root(&self, paths: &[PathState], values: &mut [f64]) {
        let first = usize::from(self.schedules.len() > 1);
        for (value, path) in values.iter_mut().zip(paths) {
            *value *= path_discount(path, self.dfs, first);
        }
    }

    pub(super) fn evaluate(
        &self,
        paths: &[PathState],
        coefficients: &[ContinuationFit],
        degree: usize,
        frozen_policy: Option<&LsmcStoppingPolicy>,
    ) -> Result<EvaluatedPathSet, CbPricingError> {
        let (mut values, mut actions, mut stops) = self.terminal_values(paths);
        for step in (1..self.schedules.len() - 1).rev() {
            self.step_back(paths, &mut values, step);
            let schedule = &self.schedules[step];
            let cash = self.cash[step];
            for (i, path) in paths.iter().enumerate() {
                if path.default_step.is_some_and(|d| d <= step) {
                    continue;
                }
                values[i] += cash;
                if frozen_policy
                    .is_some_and(|p| p.steps[i] != step || p.actions[i] == StoppingAction::Default)
                {
                    continue;
                }
                let obstacles = step_obstacles(
                    self.contract,
                    self.config,
                    path,
                    step,
                    path.spots[step],
                    schedule,
                    self.sigma,
                );
                let decision = if let Some(policy) = frozen_policy {
                    let action = policy.actions[i];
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
                    Some((payoff, action))
                } else {
                    let basis = continuation_basis(path, step, degree, self.config.basis_degree);
                    let continuation = (coefficients[step].value(&basis[..degree]) + cash).max(0.0);
                    exercise_action(self.contract, schedule, continuation, obstacles)
                };
                if let Some((payoff, action)) = decision {
                    values[i] = payoff;
                    actions[i] = action;
                    stops[i] = step;
                }
            }
        }
        self.discount_to_root(paths, &mut values);
        Ok((values, actions, stops))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_lsmc_pathwise_lr_stats(
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    path_states: &[PathState],
    values: &[f64],
    stopped_step: &[usize],
    stopping: &[StoppingAction],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    step_schedules: &[LsmcStepSchedule<'_>],
    steps: usize,
    sigma: f64,
    base_sigma: f64,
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

    // Path tangents are with respect to effective volatility and drift.
    // Transform each sample before estimating standard errors. At zero
    // volatility the quoted vega uses the right-hand volatility slope.
    let (parity_multiplier, vol_slope, drift) =
        market.cross_currency.map_or((1., 1., [0., 1.]), |fx| {
            let quote = ql_ad::Dual::<2>::variable(base_sigma, 0);
            let rate = ql_ad::Dual::<2>::variable(0., 1);
            let vol = if sigma > 0. {
                fx.parity_volatility(quote).d[0]
            } else {
                1.
            };
            (
                fx.parity_fx_multiplier(),
                vol,
                (rate - fx.quanto_carry(rate, quote)).d,
            )
        });
    let spot_scale = market.spot;
    let base_discount = step_dfs[0];

    let mut delta_samples = vec![0.0; count];
    let mut gamma_samples = vec![0.0; count];
    let mut vega_samples = vec![0.0; count];
    let mut rho_samples = vec![0.0; count];
    let mut cs01_samples = vec![0.0; count];
    for index in 0..count {
        let k = stopped_step[index].min(steps);
        let path = &path_states[index];
        let df = step_dfs[k] / base_discount;
        let node = stopped_payoff_greeks(
            config,
            path,
            k,
            stopping[index],
            &step_schedules[k],
            sigma,
            recovery_rate,
            equity_loss,
            default_policy,
        );
        let [delta, vol, rate, borrow, hazard] = node.d1;
        let [spot_tangent, vol_tangent, rate_tangent] = path.tangents[k];
        let d_spot = spot_tangent * parity_multiplier;
        let local_delta = df * delta;
        delta_samples[index] = local_delta * d_spot;
        vega_samples[index] = df * (vol * vol_slope - borrow * drift[0]);
        rho_samples[index] = df * (rate + borrow * (1. - drift[1]));
        cs01_samples[index] = df * hazard * 1e-4;
        if k == 0 || sigma == 0. {
            gamma_samples[index] = df * node.d2[0][0] * d_spot * d_spot;
        } else if delta_samples[index] != 0. {
            let first_dt = step_schedules[1].dt;
            gamma_samples[index] = delta_samples[index]
                * (path.first_normal / (spot_scale * sigma * first_dt.sqrt()) - 1.0 / spot_scale);
        }
        if k == 0 {
            continue;
        }
        let t = step_schedules[k].time.max(f64::MIN_POSITIVE);

        let mut coupon_rate_term = 0.0;
        // Opening cash has no remaining discount duration or default exposure.
        let mut coupon_value = step_bond_cash[0];
        for (step, schedule) in step_schedules.iter().enumerate().take(k).skip(1) {
            let discount = step_dfs[step] / base_discount;
            let time = schedule.time;
            let cash = step_bond_cash[step];
            coupon_rate_term += time * discount * cash;
            coupon_value += discount * cash;
        }
        let equity_rate = local_delta * rate_tangent;
        vega_samples[index] += local_delta * vol_tangent * vol_slope + equity_rate * drift[0];
        rho_samples[index] +=
            -coupon_rate_term - t * (values[index] - coupon_value) + equity_rate * drift[1];

        {
            let mut cs01 = 0.0;
            let mut earned_cash = step_bond_cash[0];
            for (step, schedule) in step_schedules.iter().enumerate().take(k + 1).skip(1) {
                // Once a path has defaulted there is no later survival score;
                // stopping at k likewise limits the LR sum to the observed
                // trajectory, as required by the single-pass estimator.
                if path.default_step.is_some_and(|default| {
                    default < step || (default == step && path.default_cash.is_some())
                }) {
                    break;
                }
                let (default_probability, survival) = schedule.default_and_survival;
                let is_default = path.default_step == Some(step);
                let discount = step_dfs[step] / base_discount;
                let remaining_pv = values[index] - earned_cash;
                let recovery_pv = || {
                    discount
                        * recovery_value_at(
                            path,
                            step,
                            recovery_rate,
                            equity_loss,
                            default_policy,
                            config.dilution.as_ref(),
                        )
                };
                // Score the discounted amounts directly, excluding earlier cash.
                // At zero intensity use the conditional jump in value instead.
                let contribution = if default_probability == 0.0 {
                    recovery_pv() - remaining_pv
                } else if is_default {
                    recovery_pv() * (survival / default_probability)
                } else {
                    -remaining_pv
                };
                cs01 += 1e-4 * schedule.dt * contribution;
                if step < k {
                    earned_cash += discount * step_bond_cash[step];
                }
                if is_default {
                    break;
                }
            }
            cs01_samples[index] += cs01;
        }
    }

    let (pathwise_delta, pathwise_delta_se) = pair_mean_and_se(&delta_samples);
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
) -> Result<Vec<ContinuationFit>, CbPricingError> {
    let steps = schedules.len() - 1;
    let n = config.basis_degree.min(6) + 6;
    let mut fits = vec![ContinuationFit::default(); steps + 1];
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
        let discount = dfs[step + 1] / dfs[step];
        let mut matrix = [[0.0; 20]; 20];
        let mut rhs = [0.0; 20];
        let unit = cash_unit(values.iter().chain(&floors));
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
            let excess = (values[i] - floors[i]).max(0.0) / unit;
            for j in 0..n {
                rhs[j] += basis[j] * excess;
                for k in 0..n {
                    matrix[j][k] += basis[j] * basis[k];
                }
            }
        }
        fits[step] = ContinuationFit::solve(&matrix, rhs, n, unit);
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
                conditional_floors[step] + fits[step].value(&basis).max(0.0) + cash[step];
            values[i] += cash[step];
            floors[i] += cash[step];
            if let Some((value, _)) = exercise_action(
                contract,
                &schedules[step],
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
    fits: &[ContinuationFit],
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
            let discount = dfs[step] / dfs[0];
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
            let continuation = floor + fits[step].value(&basis).max(0.0) + cash[step];
            if let Some((payoff, action)) = exercise_action(
                contract,
                &schedules[step],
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
