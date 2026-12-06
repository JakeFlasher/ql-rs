use super::*;

pub fn price_lsmc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<CbPriceReport, CbPricingError> {
    price_lsmc_cb_internal(contract, market, config, false, false, None, None, None)
        .map(|(report, _, _, _)| report)
}

pub(crate) fn price_lsmc_cb_with_dynamics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    dynamics: &dyn LsmcDynamics,
) -> Result<CbPriceReport, CbPricingError> {
    price_lsmc_cb_internal(
        contract,
        market,
        config,
        false,
        false,
        None,
        None,
        Some(dynamics),
    )
    .map(|(report, _, _, _)| report)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn price_lsmc_cb_internal(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    collect_dual_stats: bool,
    collect_pathwise_stats: bool,
    mut reset_game: Option<(&LsmcBackwardResetGameConfig, &mut f64)>,
    frozen_policy: Option<&LsmcStoppingPolicy>,
    dynamics: Option<&dyn LsmcDynamics>,
) -> Result<
    (
        CbPriceReport,
        Option<LsmcPathwiseLrStats>,
        Option<LsmcDualStats>,
        LsmcStoppingPolicy,
    ),
    CbPricingError,
> {
    crate::pide::require_immediate_conversion(contract)?;
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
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
    if config.num_paths == 0 || config.steps_per_year == 0 || config.basis_degree > 12 {
        return Err(CbPricingError::InvalidRequest(
            "LSMC path and basis parameters are outside their domain".into(),
        ));
    }
    if !config.downward_reset_probability.is_finite()
        || !(0.0..=1.0).contains(&config.downward_reset_probability)
        || config
            .downward_reset_floor
            .is_some_and(|floor| !floor.is_finite() || floor <= 0.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "downward reset probability/floor is outside its domain".into(),
        ));
    }
    if config
        .daily_stock_price_limit_pct
        .is_some_and(|limit| !limit.is_finite() || limit <= 0.0 || limit > 1.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "daily_stock_price_limit_pct must be in (0, 1]".into(),
        ));
    }
    if config
        .daily_suspension_probability
        .is_some_and(|probability| !probability.is_finite() || !(0.0..1.0).contains(&probability))
    {
        return Err(CbPricingError::InvalidRequest(
            "daily_suspension_probability must be in [0, 1)".into(),
        ));
    }
    if let Some(policy) = config.endogenous_reset {
        policy.validate()?;
    }
    if let Some(rule) = config.face_value_delisting {
        rule.validate()?;
    }
    if let Some(jdcev) = &config.jdcev {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    crate::contract::admit_backend_contract(
        &contract.spec.spec,
        config.enable_extended_clauses,
        config.mandatory_terms.is_some(),
    )?;
    if !config.enable_extended_clauses && contract.spec.spec.make_whole.is_some() {
        return Err(CbPricingError::UnsupportedClause(
            "make-whole event transform is unsupported by LSMC".into(),
        ));
    }
    if !config.enable_extended_clauses
        && (contract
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
                .any(|put| put.notice_days > 0))
    {
        return Err(CbPricingError::UnsupportedClause(
            "call/put notice period requires delayed exercise backend".into(),
        ));
    }

    let base_sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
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
    let step_times = if let Some(model) = dynamics {
        model.time_grid().to_vec()
    } else {
        lsmc_time_grid(contract, market, config)?
    };
    let steps = step_times.len() - 1;
    if steps > 20_000
        || config
            .num_paths
            .checked_mul(steps + 1)
            .is_none_or(|n| n > 50_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "LSMC working grid exceeds configured safety bound".into(),
        ));
    }
    let maturity = step_times[steps];
    let calendar_offset = dynamics.map_or(0.0, LsmcDynamics::calendar_time_offset);
    let terminal_date = contract
        .valuation_date
        .add_days(((maturity + calendar_offset) * 365.0).round() as i32);
    if collect_dual_stats {
        let history_cells = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter_map(|c| c.trigger)
            .chain(contract.spec.spec.resets.iter().filter_map(|r| r.trigger))
            .chain(
                contract
                    .spec
                    .spec
                    .holder_puts
                    .iter()
                    .filter_map(|p| p.trigger),
            )
            .try_fold(0usize, |sum, rule| sum.checked_add(rule.window_days))
            .and_then(|width| width.checked_mul(steps + 1))
            .and_then(|width| width.checked_mul(config.num_paths));
        if history_cells.is_none_or(|cells| cells > 50_000_000) {
            return Err(CbPricingError::ResourceLimit(
                "nested dual legal-history storage exceeds its cell budget".into(),
            ));
        }
    }
    let initial_call_triggers = trigger_states_for_kind(contract, 0)?;
    let mut initial_reset_triggers = trigger_states_for_kind(contract, 1)?;
    if initial_reset_triggers.is_empty() && config.endogenous_reset.is_some() {
        initial_reset_triggers.push(FutureTriggerPathState::new(TriggerRule {
            threshold: 0.85,
            required_days: 15,
            window_days: 30,
            missing_policy: MissingObservationPolicy::Skip,
            direction: TriggerDirection::Less,
        })?);
    }
    let initial_put_triggers = trigger_states_for_kind(contract, 2)?;
    let mut step_bond_cash = vec![0.0; steps + 1];
    let mut deterministic_default = None;
    let mut deterministic_default_cash = None;
    let mut step_crossed_events = vec![Vec::new(); steps + 1];
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date >= contract.valuation_date)
    {
        let event_time = (event.date - contract.valuation_date) as f64 / 365.0 - calendar_offset;
        if event_time < -1e-12 {
            continue;
        }
        let mapped = step_times
            .partition_point(|time| *time < event_time - 1e-12)
            .min(steps);
        step_crossed_events[mapped].push(event);
        match event.kind {
            EventKind::Coupon | EventKind::Redemption if event.date != terminal_date => {
                step_bond_cash[mapped] += event.cash_amount;
            }
            EventKind::Default if deterministic_default.is_none() => {
                deterministic_default = Some(mapped);
                deterministic_default_cash = Some(crate::resolve::default_settlement(
                    contract,
                    event.date,
                    event.cash_amount,
                ));
            }
            _ => {}
        }
    }
    let half_sigma2 = 0.5 * sigma * sigma;
    let mut step_schedules = Vec::with_capacity(steps + 1);
    let root_make_whole_cash = step_crossed_events[0]
        .iter()
        .filter(|e| matches!(e.kind, EventKind::MakeWhole))
        .map(|e| e.cash_amount)
        .sum();
    let root_has_make_whole = step_crossed_events[0]
        .iter()
        .any(|e| matches!(e.kind, EventKind::MakeWhole));
    step_schedules.push(LsmcStepSchedule {
        date: contract.valuation_date,
        time: 0.0,
        dt: 0.0,
        rf: market.instantaneous_rate(0.0, 1.0 / 365.0),
        borrow: market.borrow_rate(0.0).map_err(CbPricingError::Market)?,
        hazard: market.hazard_rate(0.0),
        drift: 0.0,
        dividend_amounts: Vec::new(),
        observe_close: false,
        crossed_events: std::mem::take(&mut step_crossed_events[0]),
        default_prob: 0.0,
        put_win: false,
        within_put_defense: false,
        conv_avail: contract.conversion_is_available(contract.valuation_date),
        put_event: active_put_event(contract, contract.valuation_date),
        call_event: active_call_event(contract, contract.valuation_date),
        call_notice_days: contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .find(|call| {
                contract.valuation_date >= call.start_date
                    && contract.valuation_date <= call.end_date
            })
            .map_or(0, |call| call.notice_days),
        put_notice_days: put_notice_days_on(contract, contract.valuation_date),
        has_make_whole_event: root_has_make_whole,
        make_whole_cash: root_make_whole_cash,
    });
    for (step, crossed_events_slot) in step_crossed_events.iter_mut().enumerate().skip(1) {
        let time = step_times[step];
        let left_time = step_times[step - 1];
        let dt = time - left_time;
        let date = contract
            .valuation_date
            .add_days(((time + calendar_offset) * 365.0 + 1e-10).floor() as i32);
        let observe_close =
            ((date - contract.valuation_date) as f64 / 365.0 - calendar_offset - time).abs()
                < 1e-12
                && contract.future_exchange_dates.binary_search(&date).is_ok();
        let crossed_events = std::mem::take(crossed_events_slot);
        let has_make_whole_event = crossed_events
            .iter()
            .any(|event| matches!(event.kind, EventKind::MakeWhole));
        let make_whole_cash = crossed_events
            .iter()
            .filter_map(|event| match event.kind {
                EventKind::MakeWhole => Some(event.cash_amount.max(0.0)),
                _ => None,
            })
            .sum::<f64>();
        let dividend_amounts = market
            .dividends
            .iter()
            .filter(|dividend| {
                let dividend_time =
                    (dividend.date - contract.valuation_date) as f64 / 365.0 - calendar_offset;
                dividend_time > left_time + 1e-12
                    && dividend_time <= time + 1e-12
                    && !contract
                        .events_on(dividend.date)
                        .iter()
                        .any(|event| matches!(event.kind, EventKind::Dividend))
            })
            .map(|dividend| dividend.amount)
            .collect::<Vec<_>>();
        let rf = market.instantaneous_rate(left_time, time);
        let borrow = crate::hybrid_amc::integrate_borrow(market, left_time, time)? / dt
            + market.cross_currency.map_or(0.0, |terms| {
                terms.effective_carry_adjustment(rf, base_sigma)
            });
        let hazard = crate::hybrid_amc::integrate_hazard(market, left_time, time) / dt;
        let call_notice_days = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .find(|call| {
                date >= call.start_date
                    && date <= call.end_date
                    && call.hard_protection_until.is_none_or(|until| date > until)
            })
            .map_or(0, |call| call.notice_days);
        let put_notice_days = put_notice_days_on(contract, date);
        let within_put_defense = config.endogenous_reset.is_some_and(|policy| {
            within_put_defense_horizon(contract, date, policy.put_defense_horizon_days)
        });
        step_schedules.push(LsmcStepSchedule {
            date,
            time,
            dt,
            rf,
            borrow,
            hazard,
            drift: (rf - borrow - half_sigma2) * dt,
            dividend_amounts,
            observe_close,
            crossed_events,
            default_prob: 1.0 - (-hazard * dt).exp(),
            put_win: active_put_window(contract, date),
            within_put_defense,
            conv_avail: observe_close && contract.conversion_is_available(date),
            put_event: observe_close
                .then(|| active_put_event(contract, date))
                .flatten(),
            call_event: if !observe_close {
                None
            } else {
                active_call_event(contract, date)
            },
            call_notice_days,
            put_notice_days,
            has_make_whole_event,
            make_whole_cash,
        });
    }
    let step_dfs: Vec<f64> = step_times
        .iter()
        .map(|time| market.discount_factor(*time))
        .collect();
    let mut principal = contract.state.outstanding_principal;
    let deterministic_principal = step_schedules
        .iter()
        .enumerate()
        .map(|(step, schedule)| {
            if step > 0 {
                for event in &schedule.crossed_events {
                    if matches!(
                        event.kind,
                        EventKind::Redemption | EventKind::CorporateAction(_)
                    ) && let Some(CorporateAction::PartialRedemption { fraction, .. }) = contract
                        .spec
                        .spec
                        .corporate_actions
                        .iter()
                        .find(|action| action.source_id() == event.source_id)
                    {
                        principal *= 1.0 - fraction;
                    }
                }
            }
            principal
        })
        .collect::<Vec<_>>();
    let auto_reset_floor = auto_reset_floor(contract);
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery_rate = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = dynamics.map_or(
        contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0),
        LsmcDynamics::equity_loss,
    );
    let default_policy = contract.spec.spec.default_terms.policy;
    let use_jdcev_path = config.jdcev.is_some() || (equity_loss - 1.0).abs() > 1e-12;
    let game_config = reset_game.as_ref().map(|(game, _)| *game);
    let game_floors = if game_config.is_some() {
        (0..=steps)
            .map(|step| {
                expected_game_floor(
                    contract,
                    market,
                    step_times[step],
                    contract.state.outstanding_principal,
                    recovery_rate,
                    default_policy,
                )
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let legal_features = config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || !contract.spec.spec.resets.is_empty()
        || contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|c| c.trigger.is_some())
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|p| p.trigger.is_some());
    let simulate_paths = |rng: &PhiloxRng, game_fit: Option<&[[f64; 20]]>| {
        let mut generated = Vec::with_capacity(config.num_paths);

        for path in 0..config.num_paths {
            let base_path = (path / 2) as u64;
            let antithetic = path % 2 == 1;
            let bridge_normals =
                if config.sampling_method == LsmcSamplingMethod::HaltonBrownianBridge {
                    Some(halton_brownian_bridge_normals(base_path, &step_times, rng))
                } else {
                    None
                };
            let mut spots = vec![effective_spot; steps + 1];
            let mut spot_tangents = vec![1.0; steps + 1];
            let mut volatility_tangents = vec![0.0; steps + 1];
            let mut rate_tangents = vec![0.0; steps + 1];
            let mut trigger_states = Vec::new();
            let mut model_steps =
                dynamics.map_or_else(Vec::new, |model| vec![model.initial_step(); steps + 1]);
            let mut discounts = if dynamics.is_some() {
                vec![1.0; steps + 1]
            } else {
                Vec::new()
            };
            let mut step_normals = if collect_pathwise_stats {
                Vec::with_capacity(steps)
            } else {
                Vec::new()
            };
            let mut conversion_prices = vec![contract.state.conversion_price; steps + 1];
            let mut outstanding_principal = vec![contract.state.outstanding_principal; steps + 1];
            let mut soft_call = vec![false; steps + 1];
            let mut conditional_put = vec![false; steps + 1];
            soft_call[0] = initial_call_triggers
                .iter()
                .any(FutureTriggerPathState::active);
            conditional_put[0] = initial_put_triggers
                .iter()
                .any(FutureTriggerPathState::active);
            let game_steps = if game_config.is_some() { steps + 1 } else { 0 };
            let mut reset_active = vec![false; game_steps];
            let legal_steps = if legal_features || game_config.is_some() {
                steps + 1
            } else {
                0
            };
            let mut put_progress = vec![trigger_progress(&initial_put_triggers); legal_steps];
            let mut soft_call_progress =
                vec![trigger_progress(&initial_call_triggers); legal_steps];
            let mut ma20_spots = vec![effective_spot; game_steps];
            let mut reset_executed = vec![false; game_steps];
            let mut conversion_price = contract.state.conversion_price;
            let mut principal = contract.state.outstanding_principal;
            let mut soft_state = initial_call_triggers.clone();
            let mut reset_state = initial_reset_triggers.clone();
            let mut put_state = initial_put_triggers.clone();
            let mut default_step = deterministic_default;
            let mut default_cash = deterministic_default_cash;
            for event in &step_schedules[0].crossed_events {
                if matches!(event.kind, EventKind::Reset { .. }) {
                    apply_path_event(
                        contract,
                        event,
                        &mut spots[0],
                        &mut conversion_price,
                        &mut principal,
                        &mut default_cash,
                        reset_event_active(contract, event, &reset_state),
                    );
                }
            }
            conversion_prices[0] = conversion_price;
            let mut low_face_weekdays = 0usize;
            let mut close_ring = [0.0_f64; 19];
            let mut close_ring_len = 0usize;
            let mut close_ring_pos = 0usize;
            let mut last_weekday_close = effective_spot;
            let mut session_log_mean = 0.0;
            let mut session_variance = 0.0;
            let mut session_suspended = false;
            let mut new_session = true;

            if collect_dual_stats {
                trigger_states.push([soft_state.clone(), reset_state.clone(), put_state.clone()]);
            }
            for step in 1..=steps {
                if default_step.is_some_and(|default| default < step) {
                    if let Some(model) = dynamics.filter(|m| m.needs_factor_tail()) {
                        // Continue only exogenous factors, never terminated legal cashflows.
                        let mut normals = rng.normal4(base_path, step as u32);
                        if antithetic {
                            normals.iter_mut().for_each(|n| *n = -*n);
                        }
                        let transition = model.step(
                            step - 1,
                            spots[step - 1],
                            model_steps[step - 1].factors,
                            normals,
                        )?;
                        model_steps[step] = transition;
                        discounts[step] = discounts[step - 1] * transition.discount;
                        continue;
                    }
                    break;
                }
                let schedule = &step_schedules[step];
                if new_session {
                    let close_schedule = step_schedules[step..].iter().find(|s| s.observe_close);
                    session_suspended = config
                        .daily_suspension_probability
                        .zip(close_schedule)
                        .is_some_and(|(probability, close)| {
                            let day = (close.date - contract.valuation_date) as u32;
                            rng.uniform4(base_path, day.wrapping_add(0xC000))[3] < probability
                        });
                    new_session = false;
                }
                let suspended_today = session_suspended;
                let dt = schedule.dt;
                let sqrt_dt = dt.sqrt();
                let sigma_sqrt_dt = sigma * sqrt_dt;
                let prev_spot = spots[step - 1];
                let z_base = match config.sampling_method {
                    LsmcSamplingMethod::PhiloxAntithetic => rng.normal4(base_path, step as u32)[0],
                    LsmcSamplingMethod::HaltonQmc => halton_normal(base_path, step, rng),
                    LsmcSamplingMethod::HaltonBrownianBridge => bridge_normals
                        .as_ref()
                        .and_then(|normals| normals.get(step - 1).copied())
                        .unwrap_or(0.0),
                };
                let z = z_base * if antithetic { -1.0 } else { 1.0 };
                if collect_pathwise_stats {
                    step_normals.push(z);
                }
                if let Some(model) = dynamics {
                    let mut normals = rng.normal4(base_path, step as u32);
                    if antithetic {
                        normals.iter_mut().for_each(|n| *n = -*n);
                    }
                    let transition =
                        model.step(step - 1, prev_spot, model_steps[step - 1].factors, normals)?;
                    // Rates, credit and other factors keep evolving while the stock is halted.
                    discounts[step] = discounts[step - 1] * transition.discount;
                    model_steps[step] = transition;
                }
                if suspended_today {
                    spots[step] = last_weekday_close;
                } else if dynamics.is_some() {
                    spots[step] = prev_spot * model_steps[step].log_return.exp();
                } else if !use_jdcev_path {
                    spots[step] = prev_spot * (schedule.drift + sigma_sqrt_dt * z).exp();
                } else {
                    let local_sigma = config
                        .jdcev
                        .map_or(sigma, |params| params.local_volatility(prev_spot, sigma));
                    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
                        params.local_hazard(prev_spot, schedule.hazard)
                    });
                    let comp_drift = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        local_hazard * equity_loss
                    } else {
                        0.0
                    };
                    let step_drift = (schedule.rf - schedule.borrow + comp_drift
                        - 0.5 * local_sigma * local_sigma)
                        * dt;
                    spots[step] = prev_spot * (step_drift + local_sigma * sqrt_dt * z).exp();
                }
                if suspended_today {
                    spot_tangents[step] = spot_tangents[step - 1];
                    volatility_tangents[step] = volatility_tangents[step - 1];
                    rate_tangents[step] = rate_tangents[step - 1];
                } else {
                    let growth = (schedule.drift + sigma_sqrt_dt * z).exp();
                    rate_tangents[step] = growth * (rate_tangents[step - 1] + prev_spot * dt);
                    spot_tangents[step] = if prev_spot > 0.0 {
                        spot_tangents[step - 1] * spots[step] / prev_spot
                    } else {
                        0.0
                    };
                    volatility_tangents[step] = if prev_spot > 0.0 {
                        volatility_tangents[step - 1] * spots[step] / prev_spot
                            + spots[step] * (-sigma * dt + sqrt_dt * z)
                    } else {
                        0.0
                    };
                }
                let mut limited_spot = None;
                let mut limited_saturated = false;
                if let Some(limit) = config.daily_stock_price_limit_pct
                    && !suspended_today
                {
                    let local_sigma = config
                        .jdcev
                        .map_or(sigma, |p| p.local_volatility(prev_spot, sigma));
                    let comp = config
                        .jdcev
                        .filter(|p| p.compensate_default_drift)
                        .map_or(0.0, |p| {
                            p.local_hazard(prev_spot, schedule.hazard) * equity_loss
                        });
                    session_log_mean += (schedule.rf - schedule.borrow + comp
                        - 0.5 * local_sigma * local_sigma)
                        * dt;
                    session_variance += local_sigma * local_sigma * dt;
                    if schedule.observe_close {
                        let reference = schedule_ex_spot(schedule, last_weekday_close);
                        let target = schedule_ex_spot(
                            schedule,
                            last_weekday_close * (session_log_mean + 0.5 * session_variance).exp(),
                        );
                        let mean = if reference > 0.0 && target > 0.0 {
                            (target / reference).ln() - 0.5 * session_variance
                        } else {
                            session_log_mean
                        };
                        let adjusted_mean = limited_log_mean(mean, session_variance, limit)?;
                        let gross = (spots[step] / last_weekday_close).ln() + adjusted_mean
                            - session_log_mean;
                        let raw_multiplier = gross.exp();
                        let lower_multiplier = (1.0 - limit).max(0.0);
                        let upper_multiplier = 1.0 + limit;
                        let projected_multiplier =
                            raw_multiplier.clamp(lower_multiplier, upper_multiplier);
                        let saturated =
                            raw_multiplier < lower_multiplier || raw_multiplier > upper_multiplier;
                        limited_spot = Some(reference * projected_multiplier);
                        limited_saturated = saturated;
                    }
                }
                for amount in &schedule.dividend_amounts {
                    if spots[step] <= *amount {
                        spot_tangents[step] = 0.0;
                        volatility_tangents[step] = 0.0;
                        rate_tangents[step] = 0.0;
                    }
                    spots[step] = (spots[step] - amount).max(0.0);
                    if config.daily_stock_price_limit_pct.is_some()
                        || config.daily_suspension_probability.is_some()
                    {
                        last_weekday_close = (last_weekday_close - amount).max(1e-12);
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
                        continue;
                    }
                    rate_tangents[step] *= event_spot_derivative(event, spots[step]);
                    spot_tangents[step] *= event_spot_derivative(event, spots[step]);
                    volatility_tangents[step] *= event_spot_derivative(event, spots[step]);
                    if config.daily_suspension_probability.is_some() {
                        match &event.kind {
                            EventKind::Dividend => {
                                last_weekday_close =
                                    (last_weekday_close - event.cash_amount).max(0.0);
                            }
                            EventKind::CorporateAction(action) => {
                                last_weekday_close =
                                    corporate_action_spot(last_weekday_close, action);
                            }
                            _ => {}
                        }
                    }
                    apply_path_event(
                        contract,
                        event,
                        &mut spots[step],
                        &mut conversion_price,
                        &mut principal,
                        &mut default_cash,
                        reset_event_active(contract, event, &reset_state),
                    );
                }
                if let Some(projected) = limited_spot {
                    // The venue projection is applied after the ordinary
                    // ex-date actions.  This keeps schedule_ex_spot's
                    // reference from being deducted a second time.  Tangents
                    // follow the same order: saturated branches are hard
                    // limits, while interior branches receive the exact
                    // affine post-action multiplier.
                    if limited_saturated {
                        spot_tangents[step] = 0.0;
                        volatility_tangents[step] = 0.0;
                        rate_tangents[step] = 0.0;
                    } else if spots[step] > f64::MIN_POSITIVE {
                        let multiplier = projected / spots[step];
                        spot_tangents[step] *= multiplier;
                        volatility_tangents[step] *= multiplier;
                        rate_tangents[step] *= multiplier;
                    }
                    spots[step] = projected;
                }

                if default_step.is_none_or(|default| default > step) {
                    let default_u = rng.uniform4(base_path, (step as u32).wrapping_add(0x4000))[1];
                    let step_default_prob = if dynamics.is_some() {
                        -(-model_steps[step].hazard_integral).exp_m1()
                    } else if !use_jdcev_path {
                        schedule.default_prob
                    } else {
                        let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
                            params.local_hazard(prev_spot, schedule.hazard)
                        });
                        1.0 - (-local_hazard * dt).exp()
                    };
                    if default_u < step_default_prob {
                        default_step = Some(step);
                        default_cash = None;
                    }
                }
                if let Some(rule) = config.face_value_delisting
                    && schedule.observe_close
                    && !suspended_today
                {
                    if spots[step] < rule.face_threshold {
                        low_face_weekdays = low_face_weekdays.saturating_add(1);
                    } else {
                        low_face_weekdays = 0;
                    }
                    if low_face_weekdays >= rule.consecutive_trading_days && default_step.is_none()
                    {
                        default_step = Some(step);
                        default_cash =
                            Some(principal * rule.delisting_recovery_rate.clamp(0.0, 1.0));
                    }
                }
                let status = if suspended_today || default_step.is_some_and(|value| value <= step) {
                    ObservationStatus::NoTrade
                } else {
                    ObservationStatus::Traded
                };
                let close = Some(spots[step]);
                if schedule.observe_close {
                    for (state, call) in soft_state.iter_mut().zip(
                        contract
                            .spec
                            .spec
                            .issuer_calls
                            .iter()
                            .filter(|call| call.trigger.is_some()),
                    ) {
                        if schedule.date >= call.start_date
                            && schedule.date <= call.end_date
                            && call
                                .hard_protection_until
                                .is_none_or(|until| schedule.date > until)
                            && !call.call_waivers.iter().any(|waiver| {
                                schedule.date >= waiver.start_date
                                    && schedule.date <= waiver.end_date
                            })
                        {
                            state.try_observe(schedule.date, close, conversion_price, status)?;
                            soft_call[step] |= state.active();
                        } else {
                            state.reset();
                        }
                    }
                    let observe_puts = |states: &mut [FutureTriggerPathState],
                                        price: f64|
                     -> Result<(), CbPricingError> {
                        for (state, put) in states.iter_mut().zip(
                            contract
                                .spec
                                .spec
                                .holder_puts
                                .iter()
                                .filter(|put| put.trigger.is_some()),
                        ) {
                            if schedule.date >= put.start_date && schedule.date <= put.end_date {
                                state.try_observe(schedule.date, close, price, status)?;
                            } else {
                                state.reset();
                            }
                        }
                        Ok(())
                    };
                    let observe_put_before_reset = game_config.is_some() && !reset_state.is_empty();
                    if observe_put_before_reset {
                        observe_puts(&mut put_state, conversion_price)?;
                    }
                    for state in &mut reset_state {
                        state.try_observe(schedule.date, close, conversion_price, status)?;
                    }
                    if !reset_state.is_empty() {
                        let active = reset_state.iter().any(FutureTriggerPathState::active);
                        if let Some(game) = game_config {
                            reset_active[step] = active;
                            let (ma20, previous_close) = rolling_close_stats(
                                &close_ring[..close_ring_len],
                                last_weekday_close,
                                spots[step],
                            );
                            ma20_spots[step] = ma20;
                            let policy = config.endogenous_reset.unwrap_or_default();
                            let target = policy
                                .csrc_statutory_floor(ma20, previous_close)
                                .max(config.downward_reset_floor.unwrap_or(auto_reset_floor))
                                .max(auto_reset_floor);
                            let progress = trigger_progress(&put_state);
                            let call_progress = trigger_progress(&soft_state);
                            let u = rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))[2];
                            let eligible = active
                                && status == ObservationStatus::Traded
                                && target < conversion_price
                                && !(policy.forbid_reset_below_bps
                                    && spots[step] < policy.audited_bps);
                            let execute = if let Some(fit) = game_fit {
                                let basis = reset_game_basis(
                                    spots[step],
                                    conversion_price,
                                    contract.state.conversion_price,
                                    progress,
                                    call_progress,
                                    config.basis_degree,
                                );
                                let new_basis = reset_game_basis(
                                    spots[step],
                                    target,
                                    contract.state.conversion_price,
                                    0.0,
                                    call_progress,
                                    config.basis_degree,
                                );
                                let old_excess = dot(&fit[step], &basis).max(0.0);
                                let new_excess = dot(&fit[step], &new_basis).max(0.0);
                                let floor = game_floors[step];
                                let put_price =
                                    schedule.put_event.as_ref().map_or(principal, |p| p.0);
                                let in_defense = within_put_defense_horizon(
                                    contract,
                                    schedule.date,
                                    policy.put_defense_horizon_days,
                                );
                                let benefit = (put_price - floor).max(new_excess - old_excess);
                                let cost = game.issuer_dilution_cost_weight
                                    * (new_excess - old_excess).max(0.0);
                                let approval = config.endogenous_reset.map_or(1.0, |p| {
                                    if spots[step] < p.audited_bps {
                                        p.below_bps_approval_probability
                                    } else {
                                        p.normal_approval_probability
                                    }
                                });
                                eligible
                                    && (progress >= game.min_put_counter_progress_for_reset
                                        || in_defense)
                                    && (put_price > floor + old_excess
                                        || contract.state.conversion_ratio_multiplier()
                                            * (principal / conversion_price)
                                            * spots[step]
                                            < policy.put_defense_parity_threshold)
                                    && new_excess > 0.0
                                    && new_excess >= old_excess
                                    && cost < benefit
                                    && u < approval
                            } else {
                                eligible && u < game.exploratory_reset_probability
                            };
                            if execute {
                                conversion_price = target;
                                reset_executed[step] = true;
                                reset_state
                                    .iter_mut()
                                    .for_each(FutureTriggerPathState::reset);
                                put_state.iter_mut().for_each(FutureTriggerPathState::reset);
                            }
                        } else if let Some(policy) = config.endogenous_reset {
                            if active {
                                let put_defense_eligible = !policy.put_defense_only
                                    || schedule.put_win
                                    || schedule.within_put_defense
                                    || contract.state.conversion_ratio_multiplier()
                                        * (principal / conversion_price.max(1e-12))
                                        * spots[step]
                                        < policy.put_defense_parity_threshold;
                                if put_defense_eligible {
                                    let approval_probability = if policy.forbid_reset_below_bps
                                        && spots[step] < policy.audited_bps
                                    {
                                        0.0
                                    } else if spots[step] < policy.audited_bps {
                                        policy.below_bps_approval_probability
                                    } else {
                                        policy.normal_approval_probability
                                    };
                                    if rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))
                                        [2]
                                        < approval_probability
                                    {
                                        let (ma20_spot, prev_close) = rolling_close_stats(
                                            &close_ring[..close_ring_len],
                                            last_weekday_close,
                                            spots[step],
                                        );
                                        let csrc_floor = policy
                                            .csrc_statutory_floor(ma20_spot, prev_close)
                                            .max(auto_reset_floor);
                                        let target = (ma20_spot * policy.target_ma20_multiplier)
                                            .max(csrc_floor);
                                        if target < conversion_price {
                                            conversion_price = target.max(1e-12);
                                            reset_state
                                                .iter_mut()
                                                .for_each(FutureTriggerPathState::reset);
                                            put_state
                                                .iter_mut()
                                                .for_each(FutureTriggerPathState::reset);
                                        }
                                    }
                                }
                            }
                        } else if config.enable_auto_downward_reset
                            && active
                            && config.downward_reset_probability > 0.0
                            && rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))[2]
                                < config.downward_reset_probability
                        {
                            let target = config
                                .downward_reset_floor
                                .unwrap_or(conversion_price * 0.85);
                            conversion_price =
                                clamp_auto_reset(auto_reset_floor, conversion_price.min(target));
                            reset_state
                                .iter_mut()
                                .for_each(FutureTriggerPathState::reset);
                            put_state.iter_mut().for_each(FutureTriggerPathState::reset);
                        }
                    }
                    if !observe_put_before_reset {
                        observe_puts(&mut put_state, conversion_price)?;
                    }
                    conditional_put[step] = put_state.iter().any(FutureTriggerPathState::active);
                }
                // Prescribed conditional resets consume this close, not yesterday's history.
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
                            &mut spots[step],
                            &mut conversion_price,
                            &mut principal,
                            &mut default_cash,
                            reset_event_active(contract, event, &reset_state),
                        );
                    }
                }
                if legal_features || game_config.is_some() {
                    put_progress[step] = trigger_progress(&put_state);
                    soft_call_progress[step] = trigger_progress(&soft_state);
                }
                if (config.endogenous_reset.is_some() || game_config.is_some())
                    && schedule.observe_close
                    && !suspended_today
                {
                    close_ring[close_ring_pos] = spots[step];
                    close_ring_pos = (close_ring_pos + 1) % 19;
                    close_ring_len = (close_ring_len + 1).min(19);
                }
                if schedule.observe_close {
                    new_session = true;
                    session_log_mean = 0.0;
                    session_variance = 0.0;
                }
                if (config.endogenous_reset.is_some()
                    || game_config.is_some()
                    || config.daily_stock_price_limit_pct.is_some()
                    || config.daily_suspension_probability.is_some())
                    && schedule.observe_close
                    && !suspended_today
                {
                    last_weekday_close = spots[step];
                }
                if collect_dual_stats {
                    trigger_states.push([
                        soft_state.clone(),
                        reset_state.clone(),
                        put_state.clone(),
                    ]);
                }
                conversion_prices[step] = conversion_price;
                outstanding_principal[step] = principal;
            }
            if spots.iter().chain(discounts.iter()).any(|x| !x.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            generated.push(PathState {
                model_steps,
                discounts,
                spots,
                spot_tangents,
                volatility_tangents,
                rate_tangents,
                trigger_states,
                step_normals,
                conversion_prices,
                initial_conversion_price: contract.spec.spec.conversion.initial_price,
                conversion_ratio_multiplier: contract.state.conversion_ratio_multiplier(),
                outstanding_principal,
                soft_call,
                conditional_put,
                default_step,
                default_cash,
                reset_active,
                put_progress,
                soft_call_progress,
                ma20_spots,
                reset_executed,
            });
        }
        Ok::<_, CbPricingError>(generated)
    };
    let mut path_states = simulate_paths(&PhiloxRng::new(config.seed), None)?;

    let degree = if legal_features {
        20
    } else if dynamics.is_some() {
        match config.basis_degree {
            0 => 1,
            1 => 4,
            2 => 10,
            _ => 17,
        }
    } else {
        config.basis_degree.saturating_add(1).min(16)
    };
    let mut fitted_coefficients = vec![[0.0_f64; 20]; steps + 1];
    let mut values = vec![0.0; config.num_paths];
    let mut stopping = vec![StoppingAction::Redemption; config.num_paths];
    // A path that never exercises is stopped at maturity; a path that
    // defaults is stopped at its simulated default step.  Rollback below
    // overwrites this only when an actual conversion/put/call decision is
    // selected.
    let mut stopped_step = path_states
        .iter()
        .map(|path| path.default_step.unwrap_or(steps))
        .collect::<Vec<_>>();
    let terminal_context = terminal_payoff_context(contract, terminal_date);
    for (index, path) in path_states.iter().enumerate() {
        match path.default_step {
            Some(step) if step == steps => {
                values[index] = recovery_value_at(
                    path,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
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
                    &terminal_context,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &step_schedules[steps],
                    sigma,
                );
                values[index] = value;
                stopping[index] = action;
            }
        }
    }

    // Conditional cash-bond tails use the full exogenous factor paths, not
    // sampled default indicators; current-date coupons are added after capture.
    let capture_floors =
        dynamics.is_some_and(|m| step_times.iter().any(|t| m.capture_requested(*t)));
    let mut floor_values = if capture_floors {
        vec![terminal_context.terminal_cash.max(0.0); path_states.len()]
    } else {
        Vec::new()
    };
    let mut sampled_floor_values = if capture_floors {
        path_states
            .iter()
            .map(|path| match path.default_step {
                Some(step) if step == steps => {
                    recovery_bond_cash_at(path, step, recovery_rate, default_policy)
                }
                Some(_) => 0.0,
                None => terminal_context.terminal_cash.max(0.0),
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut root_training_continuation = None;
    if let Some(policy) = frozen_policy {
        let coefficients = &policy.coefficients;
        if coefficients.len() != steps + 1
            || policy.actions.len() != config.num_paths
            || policy.steps.len() != config.num_paths
        {
            return Err(CbPricingError::InvalidRequest(
                "frozen LSMC policy grid mismatch".into(),
            ));
        }
        fitted_coefficients.copy_from_slice(coefficients);
        if config.out_of_sample_evaluation {
            path_states = simulate_paths(
                &PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15)),
                None,
            )?;
        }
        (values, stopping, stopped_step) = evaluate_paths_with_coefficients(
            contract,
            config,
            &path_states,
            steps,
            recovery_rate,
            equity_loss,
            default_policy,
            config.dilution.as_ref(),
            config.mandatory_terms.as_ref(),
            &terminal_context,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            coefficients,
            degree,
            sigma,
            Some(policy),
        )?;
    } else if game_config.is_some() {
        fitted_coefficients = fit_reset_game(
            contract,
            config,
            &path_states,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            &game_floors,
            &terminal_context,
            recovery_rate,
            equity_loss,
            default_policy,
            sigma,
        )?;
        path_states = simulate_paths(
            &PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15)),
            Some(&fitted_coefficients),
        )?;
        (values, stopping, stopped_step) = evaluate_reset_game_paths(
            contract,
            config,
            &path_states,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            &game_floors,
            &terminal_context,
            &fitted_coefficients,
            recovery_rate,
            equity_loss,
            default_policy,
            sigma,
        );
        if let Some((_, count)) = reset_game.as_mut() {
            **count = path_states
                .iter()
                .zip(&stopped_step)
                .map(|(path, stop)| {
                    path.reset_executed[..=*stop]
                        .iter()
                        .filter(|reset| **reset)
                        .count() as f64
                })
                .sum::<f64>()
                / config.num_paths as f64;
        }
    } else {
        let mut basis_cache = vec![[0.0_f64; 20]; config.num_paths];
        for step in (1..steps).rev() {
            for (value, path) in values.iter_mut().zip(&path_states) {
                *value *=
                    path_discount(path, &step_dfs, step + 1) / path_discount(path, &step_dfs, step);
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
                        config.dilution.as_ref(),
                    );
                    stopping[index] = StoppingAction::Default;
                } else if path.default_step.is_some_and(|default| default < step) {
                    values[index] = 0.0;
                    stopping[index] = StoppingAction::Default;
                }
            }
            for (floor_value, path) in floor_values.iter_mut().zip(&path_states) {
                let next = path.model_steps[step + 1];
                let q = (-next.hazard_integral).exp();
                *floor_value = next.discount
                    * (q * *floor_value
                        + (1.0 - q) * deterministic_principal[step + 1] * recovery_rate);
            }
            for (floor_value, path) in sampled_floor_values.iter_mut().zip(&path_states) {
                *floor_value *=
                    path_discount(path, &step_dfs, step + 1) / path_discount(path, &step_dfs, step);
                if path.default_step == Some(step) {
                    *floor_value = recovery_bond_cash_at(path, step, recovery_rate, default_policy);
                } else if path.default_step.is_some_and(|d| d < step) {
                    *floor_value = 0.0;
                }
            }
            if let Some(model) = dynamics.filter(|m| m.capture_requested(step_times[step])) {
                let mut coordinates = Vec::new();
                let mut targets = Vec::new();
                let mut floors = Vec::new();
                let mut path_indices = Vec::new();
                for (i, path) in path_states.iter().enumerate() {
                    if path.default_step.is_none_or(|d| d > step) {
                        coordinates.push([
                            path.spots[step].ln(),
                            path.model_steps[step].factors[0],
                            path.model_steps[step].factors[1],
                        ]);
                        // Fixed unit-weight matched default control; conditional
                        // mean is unchanged, even for an exercised CB target.
                        targets.push(values[i] - sampled_floor_values[i] + floor_values[i]);
                        floors.push(floor_values[i]);
                        path_indices.push(i);
                    }
                }
                let conversion_ratio = (schedule.conv_avail
                    && !contract.spec.spec.transfer_restrictions.restricted)
                    .then(|| path_states[0].conversion_ratio(step));
                model.capture_continuation(
                    step_times[step],
                    &coordinates,
                    &targets,
                    &floors,
                    &path_indices,
                    conversion_ratio,
                )?;
            }
            for floor_value in &mut floor_values {
                *floor_value += step_bond_cash[step];
            }
            for (floor_value, path) in sampled_floor_values.iter_mut().zip(&path_states) {
                if path.default_step.is_none_or(|d| d > step) {
                    *floor_value += step_bond_cash[step];
                }
            }
            // No stopping decision consumes this fit. Greek/frozen-policy and
            // dual diagnostics still retain their full continuation coefficients.
            if !collect_dual_stats
                && !collect_pathwise_stats
                && !schedule.has_exercise()
                && !dynamics.is_some_and(|m| m.capture_requested(step_times[step]))
            {
                for (value, path) in values.iter_mut().zip(&path_states) {
                    if path.default_step.is_none_or(|default| default > step) {
                        *value += step_bond_cash[step];
                    }
                }
                continue;
            }
            let mut matrix = [[0.0_f64; 20]; 20];
            let mut rhs = [0.0_f64; 20];
            let mut target_sum = 0.0;
            let mut alive_count = 0usize;
            for (index, path) in path_states.iter().enumerate() {
                if !path.default_step.is_none_or(|default| default > step) {
                    continue;
                }
                let basis = continuation_basis(path, step, degree, config.basis_degree);
                basis_cache[index] = basis;
                let target = values[index];
                target_sum += target;
                alive_count += 1;
                for i in 0..degree {
                    rhs[i] += basis[i] * target;
                    for j in i..degree {
                        matrix[i][j] += basis[i] * basis[j];
                    }
                }
            }
            for i in 0..degree {
                for j in (i + 1)..degree {
                    matrix[j][i] = matrix[i][j];
                }
            }
            let mut coefficients = [0.0_f64; 20];
            if !solve_scaled_stack(&matrix, &mut rhs, degree) {
                if degree > 0 {
                    coefficients[0] = target_sum / alive_count.max(1) as f64;
                }
            } else {
                coefficients[..degree].copy_from_slice(&rhs[..degree]);
            }
            fitted_coefficients[step] = coefficients;
            let cash = step_bond_cash[step];
            for (index, path) in path_states.iter().enumerate() {
                if !path.default_step.is_none_or(|default| default > step) {
                    continue;
                }
                values[index] += cash;
                let basis = &basis_cache[index];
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
                let decision = exercise_action(contract, schedule, continuation, obstacles);
                let (best, action) = decision.map_or((continuation, None), |(v, a)| (v, Some(a)));
                if let Some(action) = action {
                    values[index] = best;
                    stopping[index] = action;
                    stopped_step[index] = step;
                }
            }
        }
        for (value, path) in values.iter_mut().zip(&path_states) {
            *value *= path_discount(path, &step_dfs, usize::from(steps > 0));
        }
        root_training_continuation =
            Some(values.iter().sum::<f64>() / values.len() as f64 + step_bond_cash[0]);
        if config.out_of_sample_evaluation {
            let evaluation_seed = config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let evaluation_paths = simulate_paths(&PhiloxRng::new(evaluation_seed), None)?;
            let (evaluation_values, evaluation_stopping, evaluation_stopped_step) =
                evaluate_paths_with_coefficients(
                    contract,
                    config,
                    &evaluation_paths,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &terminal_context,
                    &step_schedules,
                    &step_bond_cash,
                    &step_dfs,
                    &fitted_coefficients,
                    degree,
                    sigma,
                    None,
                )?;
            path_states = evaluation_paths;
            values = evaluation_values;
            stopping = evaluation_stopping;
            stopped_step = evaluation_stopped_step;
        }
    }
    if steps > 0 {
        let continuation = root_training_continuation.unwrap_or_else(|| {
            values.iter().sum::<f64>() / values.len() as f64 + step_bond_cash[0]
        });
        let schedule = &step_schedules[0];
        for (index, path) in path_states.iter().enumerate() {
            let obstacles =
                step_obstacles(contract, config, path, 0, path.spots[0], schedule, sigma);
            let decision = if path.default_step == Some(0) {
                Some((
                    recovery_value_at(
                        path,
                        0,
                        recovery_rate,
                        equity_loss,
                        default_policy,
                        config.dilution.as_ref(),
                    ),
                    StoppingAction::Default,
                ))
            } else if let Some(policy) = frozen_policy {
                if policy.steps[index] == 0 {
                    let action = policy.actions[index];
                    let value = match action {
                        StoppingAction::Conversion => obstacles.conversion,
                        StoppingAction::HolderPut => obstacles.put.unwrap_or(f64::NAN),
                        StoppingAction::IssuerCall => obstacles.call.unwrap_or(f64::NAN),
                        _ => values[index],
                    };
                    Some((value, action))
                } else {
                    None
                }
            } else {
                exercise_action(contract, schedule, continuation, obstacles)
            };
            values[index] += step_bond_cash[0];
            if let Some((value, action)) = decision {
                values[index] = value;
                stopping[index] = action;
                stopped_step[index] = 0;
            }
        }
    }
    let stopped_equity_payoff = if collect_pathwise_stats {
        path_states
            .iter()
            .enumerate()
            .map(|(index, path)| {
                stopped_equity_payoff_at(
                    contract,
                    config,
                    path,
                    stopped_step[index],
                    stopping[index],
                    &step_schedules,
                    &terminal_context,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                )
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let path_floors = path_states
        .iter()
        .map(|path| {
            discounted_bond_floor(
                path,
                &step_bond_cash,
                &step_dfs,
                steps,
                terminal_context.terminal_cash,
                recovery_rate,
                default_policy,
            )
        })
        .collect::<Vec<_>>();
    let raw_floor = path_floors.iter().sum::<f64>() / config.num_paths as f64;
    let mut floor = raw_floor;
    let use_floor_cv = config.use_bond_floor_control_variate
        && dynamics.is_none()
        && config
            .jdcev
            .is_none_or(|p| p.hazard_equity_elasticity == 0.0)
        && config.face_value_delisting.is_none()
        && stopped_step.iter().any(|step| *step > 0);
    if use_floor_cv {
        let mut analytical_floor = step_bond_cash[0];
        let mut survival_prev = 1.0;
        let base_discount = step_dfs[0].max(1e-12);
        for step in 1..=steps {
            let expected_step_recovery =
                if matches!(default_policy, DefaultResolutionPolicy::StockSettlement) {
                    0.0
                } else {
                    deterministic_principal[step] * recovery_rate
                };
            let discount = step_dfs[step] / base_discount;
            if deterministic_default == Some(step) {
                analytical_floor += survival_prev
                    * deterministic_default_cash.unwrap_or(expected_step_recovery)
                    * discount;
                survival_prev = 0.0;
                continue;
            }
            let schedule = &step_schedules[step];
            let p_def = config
                .jdcev
                .map_or(schedule.default_prob, |p| {
                    -(-p.local_hazard(effective_spot, schedule.hazard) * schedule.dt).exp_m1()
                })
                .clamp(0.0, 1.0);
            analytical_floor += survival_prev * p_def * expected_step_recovery * discount;
            let survival_after = survival_prev * (1.0 - p_def);
            if step < steps {
                analytical_floor += survival_after * step_bond_cash[step] * discount;
            } else {
                analytical_floor += survival_after * terminal_context.terminal_cash * discount;
            }
            survival_prev = survival_after;
        }
        if config.num_paths > 1 {
            let mean_y = values.iter().sum::<f64>() / config.num_paths as f64;
            let mean_x = raw_floor;
            let denom = (config.num_paths - 1) as f64;
            let cov_yx = values
                .iter()
                .zip(path_floors.iter())
                .map(|(y, x)| (*y - mean_y) * (*x - mean_x))
                .sum::<f64>()
                / denom;
            let var_x = path_floors
                .iter()
                .map(|x| (*x - mean_x) * (*x - mean_x))
                .sum::<f64>()
                / denom;
            let beta = if var_x > 1e-16 {
                (cov_yx / var_x).clamp(-10.0, 10.0)
            } else {
                0.0
            };
            for (value, path_floor) in values.iter_mut().zip(path_floors.iter()) {
                *value -= beta * (*path_floor - analytical_floor);
            }
        }
        floor = analytical_floor;
    }
    let raw_mean = values.iter().sum::<f64>() / values.len() as f64;
    let raw_se = pair_mean_and_se(&values).1;
    let use_hybrid_cv = config.antithetic_control_variate
        && dynamics.is_some_and(|m| m.risk_free_discount(step_times[steps]).is_some())
        && deterministic_default.is_none()
        && config.face_value_delisting.is_none()
        && config.endogenous_reset.is_none()
        && equity_loss == 1.0
        && matches!(
            default_policy,
            DefaultResolutionPolicy::BondRecovery | DefaultResolutionPolicy::CashSettlement
        )
        && !contract.spec.spec.credit_support.secured
        && contract.spec.spec.credit_support.guarantor.is_none()
        && stopped_step.iter().any(|s| *s > 0);
    if use_hybrid_cv {
        let model = dynamics.unwrap();
        let mut expected_rf = step_bond_cash[0];
        for step in 1..=steps {
            let cash = if step == steps {
                terminal_context.terminal_cash.max(0.0)
            } else {
                step_bond_cash[step]
            };
            expected_rf += cash
                * model
                    .risk_free_discount(step_times[step])
                    .ok_or(CbPricingError::NonFiniteResult)?;
        }
        let controls = path_states
            .iter()
            .zip(&path_floors)
            .map(|(path, sample)| {
                let mut q = 1.0;
                let mut rb = step_bond_cash[0];
                let mut rf = step_bond_cash[0];
                for step in 1..=steps {
                    let survive = (-path.model_steps[step].hazard_integral).exp();
                    let cash = if step == steps {
                        terminal_context.terminal_cash.max(0.0)
                    } else {
                        step_bond_cash[step]
                    };
                    let df = path.discounts[step];
                    // Match the simulator's right-end event/default settlement convention.
                    rb += q
                        * ((1.0 - survive) * deterministic_principal[step] * recovery_rate
                            + survive * cash)
                        * df;
                    rf += cash * df;
                    q *= survive;
                }
                [sample - rb, rf - expected_rf]
            })
            .collect::<Vec<_>>();
        let corrected_floor = cross_fit_controls(&path_floors, &controls, &path_floors);
        floor = corrected_floor.iter().sum::<f64>() / corrected_floor.len() as f64;
        // In-sample exercise fits depend on all paths. Fit the control weights
        // to the independent cash-bond proxy in that case, rather than leaking
        // a held-out pair through the shared stopping-policy regression.
        let fit_values = if config.out_of_sample_evaluation
            || !step_schedules[..steps]
                .iter()
                .any(LsmcStepSchedule::has_exercise)
        {
            &values
        } else {
            &path_floors
        };
        values = cross_fit_controls(&values, &controls, fit_values);
    }
    if values.iter().any(|v| !v.is_finite()) || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    // A final singleton retains its single-path weight in the clustered SE.
    let (mean, standard_error) = pair_mean_and_se(&values);
    let ci_95_half_width = if config.sampling_method == LsmcSamplingMethod::PhiloxAntithetic {
        1.959_963_984_540_054 * standard_error
    } else {
        f64::NAN
    };
    let mut stopping_counts = [0usize; 4];
    for action in &stopping {
        match action {
            StoppingAction::Conversion => stopping_counts[0] += 1,
            StoppingAction::IssuerCall => stopping_counts[1] += 1,
            StoppingAction::HolderPut => stopping_counts[2] += 1,
            StoppingAction::Default => stopping_counts[3] += 1,
            StoppingAction::Redemption => {}
        }
    }
    let conversion_probability = stopping_counts[0] as f64 / config.num_paths as f64;
    let call_probability = stopping_counts[1] as f64 / config.num_paths as f64;
    let put_probability = stopping_counts[2] as f64 / config.num_paths as f64;
    let default_probability = stopping_counts[3] as f64 / config.num_paths as f64;
    let probabilities = ProbabilityDiagnostics {
        conversion: conversion_probability,
        issuer_call: call_probability,
        holder_put: put_probability,
        default: default_probability,
    };
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: CapabilityStatus::Approximation,
        mode: dynamics
            .map_or("lsmc-chebyshev", LsmcDynamics::label)
            .into(),
        details: vec![
            format!("paths:{}", config.num_paths),
            format!("steps:{}", steps),
            format!("regression:unit-variance;legal-features:{legal_features}"),
            format!(
                "exchange-closes:{}",
                step_schedules
                    .iter()
                    .filter(|step| step.observe_close)
                    .count()
            ),
            format!("se:{standard_error:.6}"),
            format!("ci95:{ci_95_half_width:.6}"),
        ],
    };
    diagnostics.capability.details.push(
        if config.sampling_method == LsmcSamplingMethod::PhiloxAntithetic {
            "error:antithetic-clusters-conditional-on-fitted-policy".into()
        } else {
            "error:within-scramble-dispersion".into()
        },
    );
    if config.antithetic_control_variate {
        diagnostics.capability.details.push(format!(
            "cv:hybrid-matched:{};raw-mean:{raw_mean:.12};raw-se:{raw_se:.12};controlled-mean:{mean:.12};controlled-se:{standard_error:.12}",
            use_hybrid_cv));
    }
    if dynamics.is_some() {
        diagnostics
            .capability
            .details
            .push("error:conditional-on-prepared-calibration".into());
    }
    if config.use_bond_floor_control_variate && !use_floor_cv {
        diagnostics
            .capability
            .details
            .push("cv:bond-floor-disabled-unmatched-law-or-root-exercise".into());
    }
    if config.out_of_sample_evaluation {
        diagnostics
            .capability
            .details
            .push("eval:out-of-sample".into());
    }
    if use_floor_cv {
        diagnostics.capability.details.push("cv:bond-floor".into());
    }
    match config.sampling_method {
        LsmcSamplingMethod::PhiloxAntithetic => {}
        LsmcSamplingMethod::HaltonQmc => diagnostics
            .capability
            .details
            .push("sampling:halton-qmc".into()),
        LsmcSamplingMethod::HaltonBrownianBridge => diagnostics
            .capability
            .details
            .push("sampling:halton-brownian-bridge".into()),
    }
    if let Some(probability) = config.daily_suspension_probability {
        diagnostics
            .capability
            .details
            .push(format!("suspension_prob:{probability:.4}"));
    }
    diagnostics.probabilities = probabilities;
    diagnostics.action_trace = ActionTraceSummary {
        event_state_version: contract.state.event_version.clone(),
        event_count: contract.event_book.events.len(),
        probabilities,
    };
    diagnostics.boundaries = BoundaryDiagnostics {
        policy: "lsmc-game-boundary".into(),
        lower_value: floor,
        upper_value: mean.max(floor),
        lower_finite: floor.is_finite(),
        upper_finite: mean.is_finite(),
        recovery_conservation_error: 0.0,
    };
    diagnostics.convergence = ConvergenceReport {
        grid_sizes: vec![steps],
        time_steps: vec![steps],
        values: vec![mean],
        absolute_errors: vec![standard_error],
        ..ConvergenceReport::default()
    };
    let report = CbPriceReport {
        model_price: mean,
        total_price: mean,
        bond_floor: floor,
        equity_value: (mean - floor).max(0.0),
        exercise_summary: ExerciseSummary {
            prob_conversion: conversion_probability,
            prob_call: call_probability,
            prob_put: put_probability,
            prob_default: default_probability,
        },
        diagnostics,
    };
    let dual_stats = if collect_dual_stats && config.out_of_sample_evaluation {
        Some(if stopped_step.iter().all(|step| *step == 0) {
            LsmcDualStats {
                raw_dual_mean: mean,
                dual_standard_error: standard_error,
            }
        } else {
            compute_lsmc_dual_stats(
                contract,
                config,
                &path_states,
                steps,
                recovery_rate,
                equity_loss,
                default_policy,
                deterministic_default,
                &terminal_context,
                &step_schedules,
                &step_bond_cash,
                &step_dfs,
                &fitted_coefficients,
                degree,
                sigma,
            )?
        })
    } else {
        None
    };
    let pathwise_stats = if collect_pathwise_stats {
        Some(compute_lsmc_pathwise_lr_stats(
            market,
            config,
            &path_states,
            &values,
            &stopped_step,
            &stopped_equity_payoff,
            &step_bond_cash,
            &step_dfs,
            &step_schedules,
            steps,
            sigma,
            effective_spot,
            recovery_rate,
            equity_loss,
            default_policy,
        ))
    } else {
        None
    };
    Ok((
        report,
        pathwise_stats,
        dual_stats,
        LsmcStoppingPolicy {
            coefficients: fitted_coefficients,
            actions: stopping,
            steps: stopped_step,
        },
    ))
}
