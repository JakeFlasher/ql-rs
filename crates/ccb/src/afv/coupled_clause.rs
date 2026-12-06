use super::*;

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
