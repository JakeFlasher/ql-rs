use super::*;

pub(super) fn exercise_action(
    contract: &ResolvedConvertibleBond,
    schedule: &LsmcStepSchedule<'_>,
    continuation: f64,
    obstacles: StepObstacles,
) -> Option<(f64, StoppingAction)> {
    let (value, action, _) = apply_exercise(contract, schedule, continuation, obstacles);
    action.map(|a| (value, a))
}

/// Return the fitted value, settlement choice, and whether the issuer or
/// contract ends the game. A binding call can settle entirely in shares.
fn apply_exercise(
    contract: &ResolvedConvertibleBond,
    schedule: &LsmcStepSchedule<'_>,
    continuation: f64,
    obstacles: StepObstacles,
) -> (f64, Option<StoppingAction>, bool) {
    if schedule.mandatory_conversion() {
        return (obstacles.conversion, Some(StoppingAction::Conversion), true);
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
        let put_first = contract.event_book.conflict_policy.put_precedes_call();
        let ceiling = if put_first {
            call.max(obstacles.put.unwrap_or(f64::NEG_INFINITY))
        } else {
            call
        };
        if best > ceiling {
            let binding = best > obstacles.conversion;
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
            return (best, action, binding);
        }
    }
    (best, action, false)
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
    let voluntary_ratio = conversion_ratio_with_make_whole(config, schedule, base_ratio);
    let mandatory = schedule.mandatory_conversion();
    let coupon = schedule
        .crossed_events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let partial = schedule
        .crossed_events
        .iter()
        .filter(|e| contract.partial_redemption_fraction(e).is_some())
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let conversion = if mandatory {
        crate::contract::mandatory_settlement(
            path.outstanding_principal[step],
            base_ratio,
            spot,
            config.mandatory_terms.as_ref(),
            config.dilution.as_ref(),
        )
        .0 + coupon
            + partial
    } else if schedule.conv_avail {
        voluntary_ratio * spot
            + schedule.make_whole_cash
            + schedule.conversion_accrual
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
    let put = schedule
        .put_event
        .filter(|q| q.trigger.is_none() || path.conditional_put[step])
        .map(|q| {
            effective_put_floor_with_notice(q.price, q.notice.days, rate, local_hazard)
                + coupon
                + partial
        });
    let call = schedule
        .call_event
        .filter(|q| q.trigger.is_none() || path.soft_call[step])
        .map(|q| {
            let state = ExerciseNode {
                spot,
                rate,
                borrow: schedule.borrow,
                hazard: local_hazard,
                sigma: local_sigma,
                ratio: schedule.conv_avail.then_some(voluntary_ratio),
                base_ratio,
                dilution: config.dilution,
                accrued: schedule.conversion_accrual + schedule.make_whole_cash,
            };
            state.call(q.price, q.notice).ceiling + coupon + partial
        });
    StepObstacles {
        conversion,
        put,
        call,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn recovery_value_at(
    path: &PathState,
    step: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
) -> f64 {
    // A scheduled settlement does not override an earlier hypothetical jump.
    if path.default_step == Some(step)
        && let Some(cash) = path.default_cash
    {
        return cash;
    }
    let cash_rec = path.outstanding_principal[step] * recovery_rate;
    let ratio = diluted_conversion_ratio(path.conversion_ratio(step), dilution);
    let post_default_equity = ratio * (1.0 - equity_loss) * path.spots[step];
    default_policy
        .continuous_payoffs(cash_rec, post_default_equity)
        .0
}

/// Evaluate the fitted Snell-envelope approximation at one state.  The
/// `defaulted_at_step` flag is explicit so the quadrature survival branch can
/// evaluate the same state with default switched off while the actual path
/// branch returns recovery when default occurs at this step. The second
/// result is the voluntary holder reward, absent at a game endpoint.
#[allow(clippy::too_many_arguments)]
pub(super) fn approximate_step_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    steps: usize,
    terminal_context: &TerminalPayoffContext<'_>,
    schedule: &LsmcStepSchedule<'_>,
    step_bond_cash: &[f64],
    fitted_coefficients: &[ContinuationFit],
    degree: usize,
    sigma: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    defaulted_at_step: bool,
) -> (f64, Option<f64>) {
    if path.default_step.is_some_and(|default| default < step) {
        return (0.0, None);
    }
    if defaulted_at_step {
        return (
            recovery_value_at(
                path,
                step,
                recovery_rate,
                equity_loss,
                default_policy,
                config.dilution.as_ref(),
            ),
            None,
        );
    }
    if step == steps {
        let (value, _) = terminal_payoff(
            contract,
            path,
            step,
            terminal_context,
            config.dilution.as_ref(),
            config.mandatory_terms.as_ref(),
            schedule,
            sigma,
        );
        return (value, None);
    }

    let coefficients = fitted_coefficients.get(step).copied().unwrap_or_default();
    let basis = continuation_basis(path, step, degree, config.basis_degree);
    let continuation = (coefficients.value(&basis[..degree]) + step_bond_cash[step]).max(0.0);
    let obstacles = step_obstacles(
        contract,
        config,
        path,
        step,
        path.spots[step],
        schedule,
        sigma,
    );
    let (value, _, terminal) = apply_exercise(contract, schedule, continuation, obstacles);
    let reward = (!terminal).then(|| {
        obstacles
            .conversion
            .max(obstacles.put.unwrap_or(0.))
            .max(0.)
    });
    (value, reward)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conditional_discounted_next_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    child: &mut PathState,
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
    fitted_coefficients: &[ContinuationFit],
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
    let (probability, survival) = if deterministic_default == Some(next_step) {
        (1.0, 0.0)
    } else {
        default_and_survival(local_hazard * dt)
    };
    for draw in 0..draws {
        let z = rng.normal4((outer_index / 2 * 16 + draw / 2) as u64, step as u32)[0]
            * if (draw + outer_index) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
        let cum_spot = previous_spot * (step_drift + local_sigma * sqrt_dt * z).exp();
        let mut next_spot = schedule.ex_spot(cum_spot);
        let mut conversion_price = path.conversion_prices[step];
        let mut principal = path.outstanding_principal[step];
        let mut default_cash = None;
        let mut states = path.trigger_states[step].clone();
        schedule.apply_pre_close_terms(
            contract,
            cum_spot,
            &mut conversion_price,
            &mut principal,
            &mut default_cash,
        );
        if schedule.observe_close {
            schedule.observe_calls(
                contract,
                &mut states[0],
                next_spot,
                conversion_price,
                ObservationStatus::Traded,
            )?;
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
        child.soft_call[next_step] = triggered(schedule.call_event, &states[0]);
        child.conditional_put[next_step] = triggered(schedule.put_event, &states[2]);
        if !child.put_progress.is_empty() {
            child.put_progress[next_step] = trigger_progress(&states[2]);
        }
        if !child.soft_call_progress.is_empty() {
            child.soft_call_progress[next_step] = trigger_progress(&states[0]);
        }
        let (alive, _) = approximate_step_value(
            contract,
            config,
            child,
            next_step,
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
        let recovery = recovery_value_at(
            child,
            next_step,
            recovery_rate,
            equity_loss,
            default_policy,
            config.dilution.as_ref(),
        );
        expectation += (survival * alive + probability * recovery) / draws as f64;
    }
    let beta = step_dfs[next_step] / step_dfs[step];
    Ok(beta * expectation)
}

fn conversion_ratio_with_make_whole(
    config: &LsmcConfig,
    schedule: &LsmcStepSchedule<'_>,
    base_ratio: f64,
) -> f64 {
    diluted_conversion_ratio(
        base_ratio + schedule.make_whole_ratio,
        config.dilution.as_ref(),
    )
}

// The pathwise engine admits fixed-strike GBM only. Differentiate the
// notice-period payout at the stopping node, before propagating path
// tangents and the discount/default terms leading up to that node.
#[allow(clippy::too_many_arguments)]
pub(super) fn stopped_payoff_greeks(
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    action: StoppingAction,
    schedule: &LsmcStepSchedule<'_>,
    sigma: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
) -> ql_ad::Dual2<5> {
    // Spot, effective volatility, rate, effective borrow, hazard.
    type Jet = ql_ad::Dual2<5>;
    let spot = Jet::variable(path.spots[step], 0);
    let rate = Jet::variable(schedule.rf, 2);
    let hazard = Jet::variable(schedule.hazard, 4);
    match action {
        StoppingAction::Conversion => {
            let base = path.conversion_ratio(step);
            let ratio = if schedule.mandatory_conversion() {
                diluted_conversion_ratio(base, config.dilution.as_ref())
            } else {
                conversion_ratio_with_make_whole(config, schedule, base)
            };
            spot * ratio
        }
        StoppingAction::Default if path.default_cash.is_none() => {
            let cash = Jet::from_value(path.outstanding_principal[step] * recovery_rate);
            let shares =
                diluted_conversion_ratio(path.conversion_ratio(step), config.dilution.as_ref());
            default_policy
                .continuous_payoffs(cash, spot * (shares * (1. - equity_loss)))
                .0
        }
        StoppingAction::IssuerCall => schedule
            .call_event
            .filter(|q| q.notice.days > 0)
            .map_or_else(Jet::default, |q| {
                ExerciseNode {
                    spot,
                    rate,
                    borrow: Jet::variable(schedule.borrow, 3),
                    hazard,
                    sigma: Jet::variable(sigma, 1),
                    ratio: schedule.conv_avail.then(|| {
                        conversion_ratio_with_make_whole(
                            config,
                            schedule,
                            path.conversion_ratio(step),
                        )
                    }),
                    base_ratio: path.conversion_ratio(step),
                    dilution: config.dilution,
                    accrued: schedule.conversion_accrual + schedule.make_whole_cash,
                }
                .call(q.price, q.notice)
                .ceiling
            }),
        StoppingAction::HolderPut => schedule
            .put_event
            .filter(|q| q.notice.days > 0)
            .map_or_else(Jet::default, |q| {
                effective_put_floor_with_notice(q.price, q.notice.days, rate, hazard)
            }),
        _ => Jet::default(),
    }
}

pub(super) fn trigger_states(
    contract: &ResolvedConvertibleBond,
) -> Result<[Vec<FutureTriggerPathState>; 3], crate::errors::CbDataError> {
    let spec = &contract.spec.spec;
    let mut counters = contract.state.trigger_counters.iter();
    let mut seed = |rule: TriggerRule| {
        let mut state = FutureTriggerPathState::new(rule)?;
        if let Some(counter) = counters.next() {
            state.seed_from_counter(counter);
        }
        Ok::<_, crate::errors::CbDataError>(state)
    };
    Ok([
        spec.issuer_calls
            .iter()
            .filter_map(|x| x.trigger)
            .map(&mut seed)
            .collect::<Result<_, _>>()?,
        spec.resets
            .iter()
            .filter_map(|x| x.trigger)
            .map(&mut seed)
            .collect::<Result<_, _>>()?,
        spec.holder_puts
            .iter()
            .filter_map(|x| x.trigger)
            .map(seed)
            .collect::<Result<_, _>>()?,
    ])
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

impl LsmcStepSchedule<'_> {
    pub(super) fn observe_calls(
        &self,
        contract: &ResolvedConvertibleBond,
        states: &mut [FutureTriggerPathState],
        spot: f64,
        conversion_price: f64,
        status: ObservationStatus,
    ) -> Result<(), CbPricingError> {
        let calls = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter(|c| c.trigger.is_some());
        for (state, call) in states.iter_mut().zip(calls) {
            let start = call.observation_start(self.date);
            if self.date < start || self.date > call.end_date {
                state.reset();
                continue;
            }
            if start > contract.previous_close_or_valuation(self.date) {
                state.reset();
            }
            state.try_observe(self.date, Some(spot), conversion_price, status)?;
        }
        Ok(())
    }

    pub(super) fn ex_spot<T: ql_ad::Real>(&self, spot: T) -> T {
        self.spot_actions.iter().fold(spot, corporate_action_spot)
    }

    pub(super) fn apply_pre_close_terms(
        &self,
        contract: &ResolvedConvertibleBond,
        mut cum_spot: f64,
        conversion_price: &mut f64,
        principal: &mut f64,
        default_cash: &mut Option<f64>,
    ) {
        // Keep contractual cum-dividend references separate from the
        // quoted stock path. Triggered resets wait for the observed close.
        for event in &self.crossed_events {
            apply_path_event(
                contract,
                event,
                &mut cum_spot,
                conversion_price,
                principal,
                default_cash,
                false,
            );
        }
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
            let cum_dividend_spot = *spot;
            *spot = (*spot - event.cash_amount).max(0.0);
            let mut ratio = contract.spec.spec.face_per_unit / conversion_price.max(1e-12);
            crate::state::apply_dividend_terms(
                &contract.spec,
                conversion_price,
                &mut ratio,
                event.cash_amount,
                Some(cum_dividend_spot),
            );
        }
        EventKind::Redemption => {
            if let Some(fraction) = contract.partial_redemption_fraction(event) {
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

pub(super) fn triggered(
    quote: Option<ScheduledExercise>,
    states: &[FutureTriggerPathState],
) -> bool {
    quote
        .and_then(|q| q.trigger)
        .and_then(|i| states.get(i))
        .is_some_and(FutureTriggerPathState::active)
}

pub(super) fn terminal_payoff_context(
    contract: &ResolvedConvertibleBond,
    terminal_date: ql_time::Date,
) -> TerminalPayoffContext<'_> {
    let events = contract.live_events_on(terminal_date);
    let common = crate::resolve::common_due_cash(contract, events);
    let redemption = crate::resolve::final_redemption_cash(contract, events);
    let mandatory = events
        .iter()
        .any(|event| matches!(event.kind, EventKind::MandatoryConversion));
    let conversion_allowed = mandatory || contract.conversion_is_available(terminal_date);
    TerminalPayoffContext {
        events,
        terminal_cash: common + redemption,
        redemption,
        common,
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
    let mandatory = context.mandatory;
    let conversion_allowed = context.conversion_allowed;
    let base_ratio = path.conversion_ratio(step);
    if mandatory || mandatory_terms.is_some() {
        let (value, _) = crate::contract::mandatory_settlement(
            path.outstanding_principal[step],
            base_ratio,
            path.spots[step],
            mandatory_terms,
            dilution,
        );
        return (value + context.common, StoppingAction::Conversion);
    }
    let issued_ratio =
        diluted_conversion_ratio(base_ratio + terminal_schedule.make_whole_ratio, dilution);
    let proceeds = issued_ratio * path.spots[step] + terminal_schedule.make_whole_cash;
    let conversion = if conversion_allowed {
        proceeds + terminal_schedule.conversion_accrual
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
            let effective = ExerciseNode {
                spot: path.spots[step],
                rate: path
                    .model_steps
                    .get(step)
                    .map_or(terminal_schedule.rf, |m| m.rate),
                borrow: terminal_schedule.borrow,
                hazard: path
                    .model_steps
                    .get(step)
                    .map_or(terminal_schedule.hazard, |m| m.hazard),
                sigma,
                ratio: conversion_allowed.then_some(issued_ratio),
                base_ratio,
                dilution: dilution.copied(),
                accrued: terminal_schedule.conversion_accrual + terminal_schedule.make_whole_cash,
            }
            .call(*price, contract.call_notice(event.date, *notice_days))
            .ceiling;
            Some(effective)
        }
        _ => None,
    });
    let put = context.events.iter().find_map(|event| match &event.kind {
        EventKind::HolderPut { price, trigger, .. }
            if trigger.is_none() || path.conditional_put[step] =>
        {
            Some(*price)
        }
        _ => None,
    });
    let mut value = context.redemption;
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
    (value + context.common, action)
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
