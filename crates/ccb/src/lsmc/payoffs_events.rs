use super::*;

pub(super) fn exercise_action(
    contract: &ResolvedConvertibleBond,
    schedule: &LsmcStepSchedule<'_>,
    continuation: f64,
    obstacles: StepObstacles,
) -> Option<(f64, StoppingAction)> {
    if schedule
        .crossed_events
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    {
        return Some((obstacles.conversion, StoppingAction::Conversion));
    }
    let mut best = continuation;
    let mut action = None;
    let mut holder = |value: f64, choice| {
        if value > best {
            best = value;
            action = Some(choice);
        }
    };
    holder(obstacles.conversion, StoppingAction::Conversion);
    if let Some(put) = obstacles.put {
        holder(put, StoppingAction::HolderPut);
    }
    if let Some(call) = obstacles.call {
        let priority = &contract.event_book.conflict_policy.priority;
        let put_first = priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::HolderPut)
            < priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::IssuerCall);
        let ceiling = if put_first {
            call.max(obstacles.put.unwrap_or(f64::NEG_INFINITY))
        } else {
            call
        };
        if best > ceiling {
            if obstacles.conversion >= ceiling {
                best = obstacles.conversion;
                action = Some(StoppingAction::Conversion);
            } else {
                best = ceiling;
                action = Some(if put_first && obstacles.put == Some(ceiling) {
                    StoppingAction::HolderPut
                } else {
                    StoppingAction::IssuerCall
                });
            }
        }
    }
    action.map(|action| (best, action))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StepObstacles {
    pub(super) conversion: f64,
    pub(super) put: Option<f64>,
    pub(super) call: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_obstacles(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    spot: f64,
    schedule: &LsmcStepSchedule<'_>,
    sigma: f64,
) -> StepObstacles {
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier = config
        .dilution
        .as_ref()
        .map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, config.dilution.as_ref());
    let make_whole_ratio = if schedule.has_make_whole_event {
        let remaining_years =
            ((contract.spec.spec.maturity_date - schedule.date) as f64 / 365.0).max(0.0);
        contract
            .spec
            .spec
            .make_whole
            .as_ref()
            .and_then(|rule| rule.additional_ratio(remaining_years).ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let mandatory = schedule
        .crossed_events
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
    let coupon = schedule
        .crossed_events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let partial = schedule
        .crossed_events
        .iter()
        .filter(|e| {
            matches!(e.kind, EventKind::Redemption)
                && contract.spec.spec.corporate_actions.iter().any(|action| {
                    action.source_id() == e.source_id
                        && matches!(action, CorporateAction::PartialRedemption { .. })
                })
        })
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let principal_scale = if partial > 0.0 && step > 0 {
        path.outstanding_principal[step] / path.outstanding_principal[step - 1].max(1e-12)
    } else {
        1.0
    };
    let accrued = if contract.spec.spec.conversion.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        crate::cashflows::exercise_accrued_amount(
            &contract.coupons,
            schedule.date,
            contract.spec.spec.face_per_unit,
        )
    } else {
        0.0
    };
    let conversion = if mandatory {
        config
            .mandatory_terms
            .as_ref()
            .map_or(diluted_base_ratio * spot, |terms| {
                terms.mandatory_payoff(
                    path.outstanding_principal[step],
                    base_ratio,
                    spot,
                    config.dilution.as_ref(),
                )
            })
            + coupon
            + partial
    } else if config.mandatory_terms.is_none() && schedule.conv_avail {
        (diluted_base_ratio + make_whole_ratio * dilution_multiplier) * spot
            + schedule.make_whole_cash
            + accrued
            + coupon
            + partial
    } else {
        f64::NEG_INFINITY
    };
    let local_sigma = config
        .jdcev
        .map_or(sigma, |params| params.local_volatility(spot, sigma));
    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
        params.local_hazard(spot, schedule.hazard)
    });
    let rate = path.model_steps.get(step).map_or(schedule.rf, |m| m.rate);
    let local_hazard = path
        .model_steps
        .get(step)
        .map_or(local_hazard, |m| m.hazard);
    let local_sigma = path.model_steps.get(step).map_or(local_sigma, |m| m.sigma);
    let put = schedule.put_event.as_ref().and_then(|(price, trigger)| {
        if trigger.is_none() || path.conditional_put[step] {
            Some(
                effective_put_floor_with_notice(
                    *price * principal_scale,
                    schedule.put_notice_days,
                    rate,
                    local_hazard,
                ) + coupon
                    + partial,
            )
        } else {
            None
        }
    });
    let call = schedule.call_event.as_ref().and_then(|(price, trigger)| {
        (trigger.is_none() || path.soft_call[step]).then(|| {
            effective_call_ceiling_with_notice(
                *price * principal_scale,
                schedule.call_notice_days,
                schedule.conv_avail,
                diluted_base_ratio + make_whole_ratio * dilution_multiplier,
                spot,
                rate,
                schedule.borrow,
                local_hazard,
                local_sigma,
            ) + coupon
                + partial
        })
    });
    StepObstacles {
        conversion,
        put,
        call,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn recovery_value_at_spot(
    path: &PathState,
    step: usize,
    spot: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    let cash_rec = path.outstanding_principal[step] * recovery_rate;
    let ratio = diluted_conversion_ratio(path.conversion_ratio(step), dilution);
    let post_default_equity = ratio * (1.0 - equity_loss) * spot;
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => post_default_equity,
        _ => cash_rec.max(post_default_equity),
    }
}

/// Evaluate the fitted Snell-envelope approximation at one state.  The
/// `defaulted_at_step` flag is explicit so the quadrature survival branch can
/// evaluate the same state with default switched off while the actual path
/// branch returns recovery when default occurs at this step.
#[allow(clippy::too_many_arguments)]
pub(super) fn approximate_step_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    spot: f64,
    steps: usize,
    terminal_context: &TerminalPayoffContext<'_>,
    schedule: &LsmcStepSchedule<'_>,
    step_bond_cash: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    defaulted_at_step: bool,
) -> (f64, Option<StoppingAction>) {
    if path.default_step.is_some_and(|default| default < step) {
        return (0.0, Some(StoppingAction::Default));
    }
    if defaulted_at_step {
        return (
            recovery_value_at_spot(
                path,
                step,
                spot,
                recovery_rate,
                equity_loss,
                default_policy,
                config.dilution.as_ref(),
            ),
            Some(StoppingAction::Default),
        );
    }
    if step == steps {
        let mut terminal_path = path.clone();
        terminal_path.spots[step] = spot;
        let (value, action) = terminal_payoff(
            contract,
            &terminal_path,
            step,
            terminal_context,
            config.dilution.as_ref(),
            config.mandatory_terms.as_ref(),
            schedule,
            sigma,
        );
        return (value, Some(action));
    }

    let coefficients = fitted_coefficients.get(step).copied().unwrap_or([0.0; 20]);
    let mut basis = chebyshev_basis_stack(
        spot / path.conversion_prices[step].max(1e-8),
        config.basis_degree.saturating_add(1),
    )
    .0;
    if degree == 20 {
        basis[17..20]
            .copy_from_slice(&continuation_basis(path, step, degree, config.basis_degree)[17..20]);
    }
    let continuation =
        (dot(&coefficients[..degree], &basis[..degree]) + step_bond_cash[step]).max(0.0);
    let obstacles = step_obstacles(contract, config, path, step, spot, schedule, sigma);
    let decision = exercise_action(contract, schedule, continuation, obstacles);
    decision.map_or((continuation, None), |(v, a)| (v, Some(a)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conditional_discounted_next_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    outer_index: usize,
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
) -> Result<f64, CbPricingError> {
    let next_step = step + 1;
    let schedule = &step_schedules[next_step];
    let dt = schedule.dt;
    let previous_spot = path.spots[step];
    let local_sigma = config.jdcev.map_or(sigma, |params| {
        params.local_volatility(previous_spot, sigma)
    });
    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
        params.local_hazard(previous_spot, schedule.hazard)
    });
    let comp_drift = if config
        .jdcev
        .is_some_and(|params| params.compensate_default_drift)
    {
        local_hazard * equity_loss
    } else {
        0.0
    };
    let step_drift = if config.jdcev.is_some() {
        (schedule.rf - schedule.borrow + comp_drift - 0.5 * local_sigma * local_sigma) * dt
    } else {
        schedule.drift
    };
    let sqrt_dt = dt.sqrt();
    let rng = PhiloxRng::new(config.seed ^ 0xE18B_55D2_91A0_74C3);
    let draws = if local_sigma == 0.0 { 1 } else { 32 };
    let mut expectation = 0.0;
    let mut child = path.clone();
    child.default_step = deterministic_default;
    child.default_cash = None;
    for draw in 0..draws {
        let z = rng.normal4((outer_index / 2 * 16 + draw / 2) as u64, step as u32)[0]
            * if (draw + outer_index) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
        let mut next_spot = previous_spot * (step_drift + local_sigma * sqrt_dt * z).exp();
        for amount in &schedule.dividend_amounts {
            next_spot = (next_spot - amount).max(0.0);
        }
        let mut conversion_price = path.conversion_prices[step];
        let mut principal = path.outstanding_principal[step];
        let mut default_cash = None;
        let mut states = path.trigger_states[step].clone();
        for event in &schedule.crossed_events {
            if matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ) {
                continue;
            }
            apply_path_event(
                contract,
                event,
                &mut next_spot,
                &mut conversion_price,
                &mut principal,
                &mut default_cash,
                reset_event_active(contract, event, &states[1]),
            );
        }
        if schedule.observe_close {
            for (state, call) in states[0].iter_mut().zip(
                contract
                    .spec
                    .spec
                    .issuer_calls
                    .iter()
                    .filter(|c| c.trigger.is_some()),
            ) {
                if schedule.date >= call.start_date
                    && schedule.date <= call.end_date
                    && call.hard_protection_until.is_none_or(|d| schedule.date > d)
                    && !call
                        .call_waivers
                        .iter()
                        .any(|w| schedule.date >= w.start_date && schedule.date <= w.end_date)
                {
                    state.try_observe(
                        schedule.date,
                        Some(next_spot),
                        conversion_price,
                        ObservationStatus::Traded,
                    )?;
                } else {
                    state.reset();
                }
            }
            for state in &mut states[1] {
                state.try_observe(
                    schedule.date,
                    Some(next_spot),
                    conversion_price,
                    ObservationStatus::Traded,
                )?;
            }
            for (state, put) in states[2].iter_mut().zip(
                contract
                    .spec
                    .spec
                    .holder_puts
                    .iter()
                    .filter(|p| p.trigger.is_some()),
            ) {
                if schedule.date >= put.start_date && schedule.date <= put.end_date {
                    state.try_observe(
                        schedule.date,
                        Some(next_spot),
                        conversion_price,
                        ObservationStatus::Traded,
                    )?;
                } else {
                    state.reset();
                }
            }
        }
        for event in &schedule.crossed_events {
            if matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ) {
                apply_path_event(
                    contract,
                    event,
                    &mut next_spot,
                    &mut conversion_price,
                    &mut principal,
                    &mut default_cash,
                    reset_event_active(contract, event, &states[1]),
                );
            }
        }
        child.spots[next_step] = next_spot;
        child.conversion_prices[next_step] = conversion_price;
        child.outstanding_principal[next_step] = principal;
        child.default_cash = default_cash;
        child.soft_call[next_step] = states[0].iter().any(FutureTriggerPathState::active);
        child.conditional_put[next_step] = states[2].iter().any(FutureTriggerPathState::active);
        if !child.put_progress.is_empty() {
            child.put_progress[next_step] = trigger_progress(&states[2]);
        }
        if !child.soft_call_progress.is_empty() {
            child.soft_call_progress[next_step] = trigger_progress(&states[0]);
        }
        let (alive, _) = approximate_step_value(
            contract,
            config,
            &child,
            next_step,
            next_spot,
            steps,
            terminal_context,
            schedule,
            step_bond_cash,
            fitted_coefficients,
            degree,
            sigma,
            recovery_rate,
            equity_loss,
            default_policy,
            false,
        );
        let probability = if deterministic_default == Some(next_step) {
            1.0
        } else {
            -(-local_hazard * dt).exp_m1()
        };
        let recovery = recovery_value_at_spot(
            &child,
            next_step,
            next_spot,
            recovery_rate,
            equity_loss,
            default_policy,
            config.dilution.as_ref(),
        );
        expectation += ((1.0 - probability) * alive + probability * recovery) / draws as f64;
    }
    let beta = step_dfs[next_step] / step_dfs[step].max(1e-12);
    Ok(beta * expectation)
}

#[allow(clippy::too_many_arguments)]
fn effective_ratio_at_step(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    schedule: &LsmcStepSchedule<'_>,
    terminal_context: &TerminalPayoffContext<'_>,
) -> f64 {
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier = config
        .dilution
        .as_ref()
        .map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, config.dilution.as_ref());
    let make_whole_ratio = if schedule.has_make_whole_event {
        let remaining_years =
            ((contract.spec.spec.maturity_date - schedule.date) as f64 / 365.0).max(0.0);
        contract
            .spec
            .spec
            .make_whole
            .as_ref()
            .and_then(|rule| rule.additional_ratio(remaining_years).ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let spot = path.spots[step].max(1e-12);
    if step == path.spots.len().saturating_sub(1)
        && terminal_context.mandatory
        && config.mandatory_terms.is_some()
    {
        let mandatory = config
            .mandatory_terms
            .as_ref()
            .map(|terms| {
                terms.mandatory_payoff(
                    path.outstanding_principal[step],
                    base_ratio,
                    spot,
                    config.dilution.as_ref(),
                ) / spot
            })
            .unwrap_or(diluted_base_ratio);
        mandatory + make_whole_ratio * dilution_multiplier
    } else {
        diluted_base_ratio + make_whole_ratio * dilution_multiplier
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stopped_equity_payoff_at(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    action: StoppingAction,
    step_schedules: &[LsmcStepSchedule<'_>],
    terminal_context: &TerminalPayoffContext<'_>,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    let step = step.min(path.spots.len().saturating_sub(1));
    match action {
        StoppingAction::Conversion => {
            effective_ratio_at_step(
                contract,
                config,
                path,
                step,
                &step_schedules[step],
                terminal_context,
            ) * path.spots[step]
        }
        StoppingAction::Default => {
            let cash_rec = path.outstanding_principal[step] * recovery_rate;
            let ratio =
                diluted_conversion_ratio(path.conversion_ratio(step), config.dilution.as_ref());
            let post_default_equity =
                ratio * (1.0 - equity_loss).max(0.0) * path.spots[step].max(0.0);
            if matches!(default_policy, DefaultResolutionPolicy::StockSettlement)
                || post_default_equity > cash_rec
            {
                post_default_equity
            } else {
                0.0
            }
        }
        StoppingAction::Redemption | StoppingAction::IssuerCall | StoppingAction::HolderPut => 0.0,
    }
}

pub(super) fn trigger_states_for_kind(
    contract: &ResolvedConvertibleBond,
    kind: usize,
) -> Result<Vec<FutureTriggerPathState>, crate::errors::CbDataError> {
    let calls = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger)
        .collect::<Vec<_>>();
    let resets = contract
        .spec
        .spec
        .resets
        .iter()
        .filter_map(|reset| reset.trigger)
        .collect::<Vec<_>>();
    let puts = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| put.trigger)
        .collect::<Vec<_>>();
    let (rules, offset) = match kind {
        0 => (&calls, 0),
        1 => (&resets, calls.len()),
        _ => (&puts, calls.len() + resets.len()),
    };
    rules
        .iter()
        .enumerate()
        .map(|(index, rule)| {
            let mut state = FutureTriggerPathState::new(*rule)?;
            if let Some(counter) = contract.state.trigger_counters.get(offset + index) {
                state.seed_from_counter(counter);
            }
            Ok(state)
        })
        .collect()
}

pub(super) fn reset_event_active(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
    states: &[FutureTriggerPathState],
) -> bool {
    if !matches!(
        event.kind,
        EventKind::Reset {
            trigger: Some(_),
            ..
        }
    ) {
        return false;
    }
    crate::resolve::reset_rule_index(&contract.spec, &contract.calendar, event)
        .and_then(|index| {
            let state_index = contract.spec.spec.resets[..index]
                .iter()
                .filter(|reset| reset.trigger.is_some())
                .count();
            states.get(state_index)
        })
        .is_some_and(FutureTriggerPathState::active)
}

pub(super) fn schedule_ex_spot(schedule: &LsmcStepSchedule<'_>, mut spot: f64) -> f64 {
    for amount in &schedule.dividend_amounts {
        spot = (spot - amount).max(0.0);
    }
    for event in &schedule.crossed_events {
        match &event.kind {
            EventKind::Dividend => spot = (spot - event.cash_amount).max(0.0),
            EventKind::CorporateAction(action) => spot = corporate_action_spot(spot, action),
            _ => {}
        }
    }
    spot
}

pub(super) fn event_spot_derivative(event: &crate::events::ResolvedEvent, spot: f64) -> f64 {
    match &event.kind {
        EventKind::Dividend => f64::from(spot > event.cash_amount),
        EventKind::CorporateAction(action) => match action {
            CorporateAction::BonusOrSplit { factor, .. }
            | CorporateAction::CapitalReduction { factor, .. } => 1.0 / factor,
            CorporateAction::RightsIssue { rights_ratio, .. } => 1.0 / (1.0 + rights_ratio),
            CorporateAction::AdditionalIssue {
                additional_ratio, ..
            } => 1.0 / (1.0 + additional_ratio),
            CorporateAction::EquityDistribution {
                cash_dividend_per_share,
                bonus_share_rate,
                new_share_rate,
                new_share_price,
                ..
            } => {
                if spot + new_share_rate * new_share_price > *cash_dividend_per_share {
                    1.0 / (1.0 + bonus_share_rate + new_share_rate)
                } else {
                    0.0
                }
            }
            _ => 1.0,
        },
        _ => 1.0,
    }
}

pub(super) fn apply_path_event(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
    spot: &mut f64,
    conversion_price: &mut f64,
    principal: &mut f64,
    default_cash: &mut Option<f64>,
    reset_active: bool,
) {
    match &event.kind {
        EventKind::CorporateAction(action) => match action {
            CorporateAction::PartialRedemption { fraction, .. } => {
                *principal *= (1.0 - fraction).max(0.0);
            }
            _ => {
                let mut ratio = contract.spec.spec.face_per_unit / conversion_price.max(1e-12);
                if !matches!(
                    action,
                    CorporateAction::DownwardReset { .. } | CorporateAction::Dividend { .. }
                ) {
                    *spot = corporate_action_spot(*spot, action);
                }
                apply_corporate_action_terms(&contract.spec, conversion_price, &mut ratio, action);
            }
        },
        EventKind::Dividend => {
            // Contract dividends are ordered with the other corporate actions;
            // matching market entries were excluded from the separate cash jumps.
            let cum_dividend_spot = *spot;
            *spot = (*spot - event.cash_amount).max(0.0);
            if let Some(action) = contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .find(|action| action.source_id() == event.source_id)
            {
                let mut ratio = contract.spec.spec.face_per_unit / conversion_price.max(1e-12);
                crate::state::apply_corporate_action_terms_with_spot(
                    &contract.spec,
                    conversion_price,
                    &mut ratio,
                    action,
                    Some(cum_dividend_spot),
                );
            }
        }
        EventKind::Redemption => {
            if let Some(CorporateAction::PartialRedemption { fraction, .. }) =
                contract.spec.spec.corporate_actions.iter().find(|action| {
                    action.source_id() == event.source_id
                        || (action.date() == event.date
                            && matches!(action, CorporateAction::PartialRedemption { .. }))
                })
            {
                *principal *= (1.0 - fraction).max(0.0);
            }
        }
        EventKind::Reset { price, trigger, .. } if trigger.is_none() || reset_active => {
            *conversion_price =
                crate::resolve::reset_rule_index(&contract.spec, &contract.calendar, event)
                    .map_or_else(
                        || (*conversion_price).min(*price).max(1e-12),
                        |index| {
                            crate::state::reset_conversion_price(
                                &contract.spec,
                                &contract.spec.spec.resets[index],
                                *conversion_price,
                            )
                        },
                    );
        }
        EventKind::Default => {
            *default_cash = Some(crate::resolve::default_settlement(
                contract,
                event.date,
                event.cash_amount,
            ));
        }
        _ => {}
    }
}

pub(super) fn auto_reset_floor(contract: &ResolvedConvertibleBond) -> f64 {
    contract
        .spec
        .spec
        .resets
        .iter()
        .map(|reset| {
            reset
                .lower_bound
                .max(reset.floor_ratio.unwrap_or(0.0) * contract.state.conversion_price)
                .max(reset.effective_floor())
        })
        .fold(0.0, f64::max)
}

pub(super) fn clamp_auto_reset(floor: f64, candidate: f64) -> f64 {
    candidate.max(floor).max(1e-12)
}

pub(super) fn rolling_close_stats(
    previous: &[f64],
    last_weekday_close: f64,
    current: f64,
) -> (f64, f64) {
    let sum = current + previous.iter().sum::<f64>();
    let count = (1 + previous.len()) as f64;
    let prev = if previous.is_empty() {
        current
    } else {
        last_weekday_close
    };
    (sum / count, prev)
}

pub(super) fn within_put_defense_horizon(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
    horizon_days: u32,
) -> bool {
    let horizon = i32::try_from(horizon_days).unwrap_or(i32::MAX);
    contract.spec.spec.holder_puts.iter().any(|put| {
        let distance = if date < put.start_date {
            put.start_date - date
        } else if date > put.end_date {
            date - put.end_date
        } else {
            0
        };
        distance <= horizon
    })
}

pub(super) fn active_put_event(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
) -> Option<(f64, Option<TriggerRule>)> {
    contract
        .events_on(date)
        .iter()
        .find_map(|event| match event.kind {
            EventKind::HolderPut { price, trigger, .. } => Some((price, trigger)),
            _ => None,
        })
}

pub(super) fn active_call_event(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
) -> Option<(f64, Option<TriggerRule>)> {
    contract
        .events_on(date)
        .iter()
        .find_map(|event| match event.kind {
            EventKind::IssuerCall { price, trigger, .. } => Some((price, trigger)),
            _ => None,
        })
}

pub(super) fn terminal_payoff_context(
    contract: &ResolvedConvertibleBond,
    terminal_date: ql_time::Date,
) -> TerminalPayoffContext<'_> {
    let events = contract.events_on(terminal_date);
    let terminal_cash = events
        .iter()
        .filter_map(|event| {
            matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
                .then_some(event.cash_amount)
        })
        .sum::<f64>();
    let terminal_coupon = events
        .iter()
        .filter_map(|event| matches!(event.kind, EventKind::Coupon).then_some(event.cash_amount))
        .sum::<f64>();
    let mandatory = events
        .iter()
        .any(|event| matches!(event.kind, EventKind::MandatoryConversion));
    let conversion_allowed = mandatory || contract.conversion_is_available(terminal_date);
    TerminalPayoffContext {
        events,
        terminal_cash,
        terminal_coupon,
        mandatory,
        conversion_allowed,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn terminal_payoff(
    contract: &ResolvedConvertibleBond,
    path: &PathState,
    step: usize,
    context: &TerminalPayoffContext<'_>,
    dilution: Option<&crate::contract::DilutionTerms>,
    mandatory_terms: Option<&crate::contract::MandatoryConversionTerms>,
    terminal_schedule: &LsmcStepSchedule<'_>,
    sigma: f64,
) -> (f64, StoppingAction) {
    let partial = context
        .events
        .iter()
        .filter(|e| {
            matches!(e.kind, EventKind::Redemption)
                && contract.spec.spec.corporate_actions.iter().any(|a| {
                    a.source_id() == e.source_id
                        && matches!(a, CorporateAction::PartialRedemption { .. })
                })
        })
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let principal_scale = if partial > 0.0 && step > 0 {
        path.outstanding_principal[step] / path.outstanding_principal[step - 1]
    } else {
        1.0
    };
    let redemption_cash = context.terminal_cash - context.terminal_coupon - partial;
    let terminal_coupon = context.terminal_coupon;
    let mandatory = context.mandatory;
    let conversion_allowed = context.conversion_allowed;
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier =
        dilution.map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, dilution);
    let make_whole_bonus = context
        .events
        .iter()
        .find_map(|event| match &event.kind {
            EventKind::MakeWhole => {
                let remaining_years =
                    ((contract.spec.spec.maturity_date - event.date) as f64 / 365.0).max(0.0);
                let additional_ratio = contract
                    .spec
                    .spec
                    .make_whole
                    .as_ref()
                    .and_then(|rule| rule.additional_ratio(remaining_years).ok())
                    .unwrap_or(0.0);
                Some(
                    additional_ratio * dilution_multiplier * path.spots[step]
                        + event.cash_amount.max(0.0),
                )
            }
            _ => None,
        })
        .unwrap_or(0.0);
    let mandatory_conv = mandatory_terms.map_or(
        diluted_base_ratio * path.spots[step] + make_whole_bonus,
        |terms| {
            terms.mandatory_payoff(
                path.outstanding_principal[step],
                base_ratio,
                path.spots[step],
                dilution,
            ) + make_whole_bonus
        },
    );
    if mandatory || mandatory_terms.is_some() {
        return (
            mandatory_conv + terminal_coupon + partial,
            StoppingAction::Conversion,
        );
    }
    let conversion = if conversion_allowed {
        diluted_base_ratio * path.spots[step] + make_whole_bonus
    } else {
        f64::NEG_INFINITY
    };
    let call = context.events.iter().find_map(|event| match &event.kind {
        EventKind::IssuerCall {
            price,
            trigger,
            notice_days,
            ..
        } if trigger.is_none() || path.soft_call[step] => {
            let effective = effective_call_ceiling_with_notice(
                *price * principal_scale,
                *notice_days,
                conversion_allowed,
                diluted_base_ratio,
                path.spots[step],
                path.model_steps
                    .get(step)
                    .map_or(terminal_schedule.rf, |m| m.rate),
                terminal_schedule.borrow,
                path.model_steps
                    .get(step)
                    .map_or(terminal_schedule.hazard, |m| m.hazard),
                sigma,
            );
            Some(effective)
        }
        _ => None,
    });
    let put = context.events.iter().find_map(|event| match &event.kind {
        EventKind::HolderPut { price, trigger, .. }
            if trigger.is_none() || path.conditional_put[step] =>
        {
            Some(*price * principal_scale)
        }
        _ => None,
    });
    let mut value = redemption_cash;
    let mut action = StoppingAction::Redemption;
    if conversion > value {
        value = conversion;
        action = StoppingAction::Conversion;
    }
    for priority in contract.event_book.conflict_policy.priority.iter().rev() {
        match priority {
            ExerciseConflictPriority::HolderPut => {
                if let Some(put) = put
                    && put > value
                {
                    value = put;
                    action = StoppingAction::HolderPut;
                }
            }
            ExerciseConflictPriority::IssuerCall => {
                if let Some(call) = call {
                    let cap = call.max(conversion);
                    if cap < value {
                        value = cap;
                        action = if conversion >= call {
                            StoppingAction::Conversion
                        } else {
                            StoppingAction::IssuerCall
                        };
                    }
                }
            }
            _ => {}
        }
    }
    (value + terminal_coupon + partial, action)
}

pub(super) fn recovery_value_at(
    path: &PathState,
    step: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    let cash_rec = path.outstanding_principal[step] * recovery_rate;
    let ratio = diluted_conversion_ratio(path.conversion_ratio(step), dilution);
    let post_default_equity = ratio * (1.0 - equity_loss) * path.spots[step];
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => post_default_equity,
        _ => cash_rec.max(post_default_equity),
    }
}

pub(super) fn recovery_bond_cash_at(
    path: &PathState,
    step: usize,
    recovery_rate: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => 0.0,
        _ => path.outstanding_principal[step] * recovery_rate,
    }
}

pub(super) fn discounted_bond_floor(
    path: &PathState,
    step_cash: &[f64],
    step_dfs: &[f64],
    steps: usize,
    terminal_cash: f64,
    recovery_rate: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    let default_step = path.default_step;
    let mut value = if default_step == Some(0) {
        0.0
    } else {
        step_cash[0]
    };
    for (step, cash) in step_cash.iter().enumerate().take(steps).skip(1) {
        if default_step.is_none_or(|default| step < default) {
            value += *cash * path_discount(path, step_dfs, step);
        }
    }
    match default_step {
        Some(step) => {
            value
                + recovery_bond_cash_at(path, step, recovery_rate, default_policy)
                    * path_discount(path, step_dfs, step)
        }
        None => value + terminal_cash.max(0.0) * path_discount(path, step_dfs, steps),
    }
}

pub(super) fn active_put_window(contract: &ResolvedConvertibleBond, date: ql_time::Date) -> bool {
    contract
        .spec
        .spec
        .holder_puts
        .iter()
        .any(|window| date >= window.start_date && date <= window.end_date)
}
