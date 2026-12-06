use super::*;

#[inline]
pub(super) fn afv_max_trigger_states(config: &AfvPdeConfig) -> usize {
    config.max_working_cells.min(4_096)
}

pub fn price_afv_pde_with_local_variance(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    local_variance: &LocalVarianceGrid,
    diagnostics: &DiagnosticsRequest,
) -> Result<AfvPdeResult, CbPricingError> {
    local_variance.validate()?;
    price_afv_pde_core(
        contract,
        market,
        config,
        diagnostics,
        None,
        Some(local_variance),
        None,
        &mut 0,
    )
}

pub fn price_afv_pde(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_with_log_grid(contract, market, config, request, None)
}

pub(super) fn price_afv_pde_with_log_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_core(
        contract,
        market,
        config,
        request,
        custom_log_grid,
        None,
        None,
        &mut 0,
    )
}

pub(crate) fn price_afv_pde_with_solve_count(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeResult, usize), CbPricingError> {
    let mut count = 0;
    let result = price_afv_pde_core(
        contract, market, config, request, None, None, None, &mut count,
    )?;
    Ok((result, count))
}

pub(super) type IftDerivatives = ([f64; 5], [f64; 4], f64, f64);

pub(super) struct IftOutput<'a> {
    pub(super) derivatives: IftDerivatives,
    pub(super) encountered_tie_lanes: [bool; 5],
    pub(super) parallel_smile_vega: bool,
    pub(super) vega_origin: Option<&'a ConvertibleMarketSnapshot>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn price_afv_pde_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
    local_variance: Option<&LocalVarianceGrid>,
    ift_output: Option<&mut IftOutput<'_>>,
    solve_count: &mut usize,
) -> Result<AfvPdeResult, CbPricingError> {
    // Remaps interpolate the total value from the zero-stock cash boundary,
    // so they also need its recovery tangent; ordinary IFT needs only four cash lanes.
    let remaps_cash_boundary = ift_output.is_some()
        && (market
            .dividends
            .iter()
            .any(|d| d.amount > 0.0 && d.date > contract.valuation_date)
            || contract.event_book.events.iter().any(|event| {
                event.date > contract.valuation_date
                    && (matches!(event.kind, EventKind::Dividend) && event.cash_amount > 0.0
                        || continuation_action(&event.kind).is_some())
            }));
    if remaps_cash_boundary {
        price_afv_pde_core_impl::<5, 5>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            None,
            None,
        )
    } else {
        price_afv_pde_core_impl::<5, 4>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            None,
            None,
        )
    }
}

pub(crate) fn price_afv_with_jumps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    jumps: &crate::pide::JumpLaw,
) -> Result<AfvPdeResult, CbPricingError> {
    price_afv_pde_core_impl::<32, 32>(
        contract,
        market,
        config,
        request,
        None,
        None,
        None,
        &mut 0,
        Some(jumps),
        None,
    )
}

struct AfvResetSlice<const N: usize, const B: usize> {
    values: Vec<f64>,
    cash: Vec<f64>,
    dv: Vec<[f64; N]>,
    db: Vec<[f64; B]>,
}
struct AfvResetTape<'a, const N: usize, const B: usize> {
    contract: &'a ResolvedConvertibleBond,
    layers: crate::lattice::LatticeResetLayers,
    mask: std::cell::Cell<usize>,
    slices: std::cell::RefCell<std::collections::BTreeMap<(usize, Date), AfvResetSlice<N, B>>>,
}
impl<const N: usize, const B: usize> AfvResetTape<'_, N, B> {
    #[allow(clippy::too_many_arguments)]
    fn select(
        &self,
        date: Date,
        spots: &[f64],
        values: &mut [f64],
        cash: &mut [f64],
        mut tangents: Option<&mut ift::Tangents<N, B>>,
        mode: FutureTriggerMode,
        model: &ift::Model<'_, N>,
    ) -> Result<(), CbPricingError> {
        let events: Vec<_> = self
            .contract
            .events_on(date)
            .iter()
            .filter(|e| self.layers.resets.contains(&e.source_id))
            .collect();
        if events.is_empty() {
            return Ok(());
        }
        let mask = self.mask.get();
        let strike = self.layers.terms(mask, date, true).0;
        for (i, &spot) in spots.iter().enumerate() {
            let mut distribution = vec![(mask, ift::Jet::<N>::from_value(1.0))];
            for e in &events {
                let EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } = &e.kind
                else {
                    continue;
                };
                let bit = 1
                    << self
                        .layers
                        .resets
                        .iter()
                        .position(|id| *id == e.source_id)
                        .unwrap();
                if mask & bit != 0 {
                    continue;
                }
                let owner = crate::resolve::clause_owner(self.contract, e)?;
                let (elapsed, reset) =
                    crate::resolve::trigger_observation_progress(self.contract, owner, rule, date)?;
                let probability = if mode == FutureTriggerMode::FrozenTriggerStatus {
                    ift::Jet::from_value(f64::from(crate::resolve::frozen_clause_active(
                        self.contract,
                        e,
                    )?))
                } else if rule.window_days == 1 {
                    ift::Jet::from_value(f64::from(
                        rule.qualifies(spot.max(f64::MIN_POSITIVE), strike),
                    ))
                } else if elapsed <= 1 {
                    let slot = crate::resolve::clause_counter_slot(self.contract, owner)?;
                    let counter = crate::resolve::owning_counter(self.contract, slot)?;
                    let space = TriggerStateSpace::new(*rule, 1_048_576).map_err(|e| {
                        CbPricingError::ResourceLimit(format!("reset history: {e}"))
                    })?;
                    let state = if reset { 0 } else { space.seed_state(counter) };
                    let state = if elapsed == 0 {
                        state
                    } else {
                        space.transition(state, rule.qualifies(spot.max(f64::MIN_POSITIVE), strike))
                    };
                    ift::Jet::from_value(f64::from(space.active(state)))
                } else {
                    // Preserve the existing explicitly reported scalar mixture
                    // for rolling histories; the executed strike now persists.
                    model.reset_probability(spot, e, strike)?
                };
                let old = std::mem::take(&mut distribution);
                for (state, p) in old {
                    distribution.push((state, p * (ift::Jet::from_value(1.0) - probability)));
                    distribution.push((state | bit, p * probability));
                }
            }
            let slices = self.slices.borrow();
            let mut v = ift::Jet::<N>::from_value(0.0);
            let mut b = v;
            for (dest, p) in distribution {
                if p.val == 0.0 && p.d.iter().all(|d| *d == 0.0) {
                    continue;
                }
                let (value, cash, dv, db) = if dest == mask {
                    (
                        values[i],
                        cash[i],
                        tangents.as_ref().map_or([0.0; N], |t| t.values[i]),
                        tangents.as_ref().map_or([0.0; B], |t| t.bonds[i]),
                    )
                } else {
                    let slice = slices.get(&(dest, date)).ok_or_else(|| {
                        CbPricingError::Solver("missing executed reset continuation".into())
                    })?;
                    (slice.values[i], slice.cash[i], slice.dv[i], slice.db[i])
                };
                v += p * ift::Jet { val: value, d: dv };
                b += p * ift::Jet {
                    val: cash,
                    d: std::array::from_fn(|j| if j < B { db[j] } else { 0.0 }),
                };
            }
            values[i] = v.val;
            cash[i] = b.val;
            if let Some(t) = tangents.as_deref_mut() {
                t.copy_reset_node(i, &v.d, &std::array::from_fn(|j| b.d[j]));
            }
        }
        self.slices.borrow_mut().insert(
            (mask, date),
            AfvResetSlice {
                values: values.to_vec(),
                cash: cash.to_vec(),
                dv: tangents
                    .as_ref()
                    .map_or_else(|| vec![[0.0; N]; spots.len()], |t| t.values.clone()),
                db: tangents
                    .as_ref()
                    .map_or_else(|| vec![[0.0; B]; spots.len()], |t| t.bonds.clone()),
            },
        );
        Ok(())
    }
}
#[allow(clippy::too_many_arguments)]
fn price_afv_reset_layers<const N: usize, const B: usize>(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    cfg: &AfvPdeConfig,
    d: &DiagnosticsRequest,
    grid: Option<&[f64]>,
    local: Option<&LocalVarianceGrid>,
    mut output: Option<&mut IftOutput<'_>>,
    solves: &mut usize,
    jumps: Option<&crate::pide::JumpLaw>,
) -> Result<AfvPdeResult, CbPricingError> {
    let reset_count = c
        .event_book
        .events
        .iter()
        .filter(|e| {
            e.date >= c.valuation_date
                && matches!(
                    e.kind,
                    EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
        })
        .count();
    let states = 1usize
        .checked_shl(reset_count as u32)
        .filter(|s| *s <= 1_048_576)
        .ok_or_else(|| CbPricingError::ResourceLimit("AFV reset state product".into()))?;
    let horizon = c
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or((c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0);
    let enriched = pde_time_grid(c, m, horizon, cfg.time_steps.max(8))?;
    let steps = pde_substeps(c, m, &enriched, cfg.scheme).len();
    if states
        .checked_mul(cfg.spot_nodes.max(15) | 1)
        .and_then(|n| n.checked_mul(steps + reset_count + 1))
        .and_then(|n| n.checked_mul(2 + N + B))
        .is_none_or(|n| n > cfg.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "AFV executed-reset state/work product".into(),
        ));
    }
    let layers = crate::lattice::LatticeResetLayers::new(c, 1_048_576, false)?;
    let tape = AfvResetTape {
        contract: c,
        layers,
        mask: std::cell::Cell::new(0),
        slices: std::cell::RefCell::new(std::collections::BTreeMap::new()),
    };
    let request = DiagnosticsRequest {
        include_convergence: false,
        ..*d
    };
    let mut result = None;
    for mask in (0..states).rev() {
        tape.mask.set(mask);
        result = Some(price_afv_pde_core_impl::<N, B>(
            &tape.layers.variants[mask],
            m,
            cfg,
            &request,
            grid,
            local,
            output.as_deref_mut(),
            solves,
            jumps,
            Some(&tape),
        )?);
    }
    let mut result = result.unwrap();
    if let Some(reason) =
        crate::conformance::trigger_approximation_reason(c, cfg.future_trigger_mode)
    {
        result.diagnostics.capability.status = CapabilityStatus::Approximation;
        if !result
            .diagnostics
            .capability
            .details
            .iter()
            .any(|d| d == reason)
        {
            result.diagnostics.capability.details.push(reason.into());
        }
    }
    result
        .diagnostics
        .capability
        .details
        .push(format!("{states} persistent executed-reset strike layers"));
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn price_afv_pde_core_impl<const N: usize, const B: usize>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    custom_log_grid: Option<&[f64]>,
    local_variance: Option<&LocalVarianceGrid>,
    mut ift_output: Option<&mut IftOutput<'_>>,
    solve_count: &mut usize,
    jumps: Option<&crate::pide::JumpLaw>,
    reset_tape: Option<&AfvResetTape<'_, N, B>>,
) -> Result<AfvPdeResult, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    crate::resolve::validate_clause_owners(contract)?;
    market.validate_for_pricing()?;
    *solve_count += 1;
    if let Some(law) = jumps {
        law.rollbacks.set(law.rollbacks.get() + 1);
    }
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
    }
    let capability = AfvCapabilityMatrix::for_contract(contract, config);
    if !capability.dated_fixed_coupon_redemption {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE floating coupons require a dedicated fixing backend".into(),
        ));
    }
    if !capability.hard_call_holder_put {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE delayed call/put exercise is unsupported".into(),
        ));
    }
    if !capability.future_soft_call {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future soft-call mode is unsupported".into(),
        ));
    }
    if !capability.future_reset_trigger {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future reset trigger is unsupported".into(),
        ));
    }
    if !capability.make_whole {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE make-whole transform is unsupported".into(),
        ));
    }
    if !capability.default_recovery {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE default/recovery policy is unsupported".into(),
        ));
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
    if !request.convergence_tolerance.is_finite() || request.convergence_tolerance < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "convergence tolerance must be finite and non-negative".into(),
        ));
    }
    if config.spot_nodes < 3
        || config.time_steps == 0
        || config.max_working_cells == 0
        || !config.log_half_width.is_finite()
        || config.log_half_width <= 0.0
        || !config.smoothing_width.is_finite()
        || config.smoothing_width < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "PDE grid, domain, and smoothing parameters are invalid".into(),
        ));
    }
    if let Some(jdcev) = &config.jdcev {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    let allowed_class = if config.enable_extended_clauses {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering
                | InstrumentClass::Exchangeable
                | InstrumentClass::PrivatePlacement
                | InstrumentClass::SecuredOrGuaranteed
                | InstrumentClass::MandatoryConversion
        )
    } else if config.mandatory_terms.is_some() {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering | InstrumentClass::MandatoryConversion
        )
    } else {
        matches!(
            contract.spec.spec.instrument_class,
            InstrumentClass::PublicOffering
        )
    };
    if !allowed_class {
        return Err(CbPricingError::UnsupportedInstrumentClass(format!(
            "{:?}",
            contract.spec.spec.instrument_class
        )));
    }
    if !contract
        .spec
        .spec
        .default_terms
        .policy
        .deterministic_supported()
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "default resolution policy requires a dedicated settlement backend".into(),
        ));
    }
    if (contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some())
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "secured/guaranteed credit support requires an explicit recovery backend".into(),
        ));
    }
    if contract
        .spec
        .spec
        .resets
        .iter()
        .any(|reset| reset.trigger.is_some())
        && !config.enable_extended_clauses
    {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE v1 requires deterministic reset eligibility".into(),
        ));
    }
    let has_future_trigger = contract.event_book.events.iter().any(|event| {
        matches!(
            event.kind,
            EventKind::IssuerCall {
                trigger: Some(_),
                ..
            } | EventKind::HolderPut {
                trigger: Some(_),
                ..
            }
        ) || (config.enable_extended_clauses
            && matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ))
    });
    let has_notice_period = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.notice_days > 0);
    let has_put_notice_period = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .any(|put| put.notice_days > 0);
    if (has_notice_period || has_put_notice_period) && !config.enable_extended_clauses {
        return Err(CbPricingError::UnsupportedClause(
            "call/put notice period requires delayed exercise backend".into(),
        ));
    }
    let has_clean_exercise = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.clean_price)
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.clean_price);
    if has_future_trigger && config.future_trigger_mode == FutureTriggerMode::UnsupportedClause {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE future trigger mode is not enabled".into(),
        ));
    }
    if has_future_trigger && config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState {
        for rule in contract
            .event_book
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::IssuerCall {
                    trigger: Some(rule),
                    ..
                }
                | EventKind::HolderPut {
                    trigger: Some(rule),
                    ..
                } => Some(*rule),
                EventKind::Reset {
                    trigger: Some(rule),
                    ..
                } if config.enable_extended_clauses => Some(*rule),
                _ => None,
            })
        {
            TriggerStateSpace::new(rule, afv_max_trigger_states(config)).map_err(|_| {
                CbPricingError::ResourceLimit(
                    "future trigger state space exceeds configured bound".into(),
                )
            })?;
        }
    }
    if contract.spec.spec.make_whole.is_some() && !config.enable_extended_clauses {
        return Err(CbPricingError::UnsupportedClause(
            "AFV/PDE make-whole transform is not in the v1 capability subset".into(),
        ));
    }
    if reset_tape.is_none()
        && config.enable_extended_clauses
        && contract.event_book.events.iter().any(|e| {
            e.date > contract.valuation_date
                && matches!(
                    e.kind,
                    EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
        })
    {
        return price_afv_reset_layers::<N, B>(
            contract,
            market,
            config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
            jumps,
        );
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
    let m = config.spot_nodes.max(15) | 1;
    let nt = config.time_steps.max(8);
    let cells = m
        .checked_mul(nt)
        .ok_or_else(|| CbPricingError::ResourceLimit("PDE working-cell overflow".into()))?;
    if cells > config.max_working_cells {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} PDE cells exceed {}",
            cells, config.max_working_cells
        )));
    }
    if let Some(grid) = custom_log_grid
        && (grid.len() != m
            || grid.iter().any(|value| !value.is_finite())
            || grid.windows(2).any(|window| window[1] <= window[0]))
    {
        return Err(CbPricingError::InvalidRequest(
            "custom log grid must be finite, strictly increasing, and match spot_nodes".into(),
        ));
    }
    if maturity <= 0.0 || !maturity.is_finite() {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .or_else(|| local_variance.map(|grid| grid.variance_at(0.0, market.spot).sqrt()))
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
    let use_smile = config.use_volatility_smile && market.equity_smile.is_some();
    let node_base_sigma = |time: f64, spot_val: f64| -> f64 {
        if let Some(grid) = local_variance {
            market.effective_volatility(grid.variance_at(time, spot_val).sqrt())
        } else if use_smile {
            market.local_smile_volatility(spot_val, base_sigma)
        } else {
            sigma
        }
    };
    let dx = 2.0 * config.log_half_width / (m - 1) as f64;
    let variance = sigma * sigma;
    let half_variance = 0.5 * variance;
    let a_diff = half_variance / (dx * dx);
    let inv_dx = 1.0 / dx;
    let inv_dx2 = inv_dx * inv_dx;
    let inv_2dx = 0.5 * inv_dx;
    let principal_schedule = IntervalPrincipal::new(contract)?;
    let times = pde_time_grid(contract, market, maturity, nt)?;
    let times = if let Some(jumps) = jumps {
        jumps.refine_times(&times, m, config.max_working_cells)?
    } else {
        times
    };
    let substeps = pde_substeps(contract, market, &times, config.scheme);
    if m.checked_mul(substeps.len())
        .is_none_or(|cells| cells > config.max_working_cells)
    {
        return Err(CbPricingError::ResourceLimit(
            "event-enriched PDE substeps exceed max_working_cells".into(),
        ));
    }
    if let Some(jumps) = jumps {
        jumps.check_work(m, substeps.len())?;
        jumps.check_tangent_cells(m, substeps.len(), config.max_working_cells)?;
    }
    let mid = m / 2;
    let mut spots = vec![0.0; m];
    if let Some(grid) = custom_log_grid {
        for (index, spot) in spots.iter_mut().enumerate() {
            *spot = effective_spot * grid[index].exp();
        }
    } else {
        for (index, spot) in spots.iter_mut().enumerate() {
            let x = -config.log_half_width + index as f64 * dx;
            *spot = effective_spot * x.exp();
        }
    }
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
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let use_node_local_operator = custom_log_grid.is_some()
        || local_variance.is_some()
        || use_smile
        || config.jdcev.is_some()
        || (equity_loss - 1.0).abs() > 1e-12
        || matches!(
            default_policy,
            DefaultResolutionPolicy::EquityAndBondRecovery
                | DefaultResolutionPolicy::StockSettlement
        );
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
    let mut values = spots
        .iter()
        .map(|spot| {
            let spot = &terminal_spot(contract, market, terminal_date, *spot);
            if let Some(terms) = config.mandatory_terms.as_ref() {
                terminal_coupon
                    + terms.mandatory_payoff(
                        contract.state.outstanding_principal,
                        terminal_base_ratio,
                        *spot,
                        config.dilution.as_ref(),
                    )
            } else {
                let conversion = if terminal_conversion_allowed {
                    terminal_ratio * *spot
                } else {
                    f64::NEG_INFINITY
                };
                conversion.max(terminal_cash - terminal_coupon) + terminal_coupon
            }
        })
        .collect::<Vec<_>>();
    let mut bond_values = spots
        .iter()
        .map(|spot| {
            let spot = &terminal_spot(contract, market, terminal_date, *spot);
            if config.mandatory_terms.is_some()
                || (terminal_conversion_allowed
                    && terminal_ratio * *spot > terminal_cash - terminal_coupon)
            {
                terminal_coupon
            } else {
                terminal_cash
            }
        })
        .collect::<Vec<_>>();
    let mut obstacle_residual = 0.0_f64;
    if let Some(date) = terminal_date {
        let terms_before = conversion_terms_at(contract, Some(date), false);
        let terms_after = conversion_terms_at(contract, Some(date), true);
        let ratio_before = terms_before.1;
        let ratio_after = terms_after.1;
        let diluted_ratio_after = diluted(ratio_after);
        let current_conversion_price_before = terms_before.0;
        let current_conversion_price_after = terms_after.0;
        let conversion_available = contract.conversion_is_available(date);
        let terminal_events = contract.events_on(date);
        let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
        let terminal_borrow = if let Some(terms) = market.cross_currency {
            market.borrow_rate(maturity).unwrap_or(0.0)
                + terms.effective_carry_adjustment(terminal_rf, base_sigma)
        } else {
            market.borrow_rate(maturity).unwrap_or(0.0)
        };
        let terminal_hazard = market.hazard_rate(maturity).max(0.0);
        let has_exercise_event = terminal_events.iter().any(|event| event.kind.is_exercise());
        for i in 0..m {
            let spot = terminal_spot(contract, market, terminal_date, spots[i]);
            let base_s = node_base_sigma(maturity, spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config.jdcev.map_or(terminal_hazard, |params| {
                params.local_hazard(spot, terminal_hazard)
            });
            let carry_rate = terminal_rf - terminal_borrow;
            let winner = if has_exercise_event {
                exercise_winner(
                    contract,
                    date,
                    spot,
                    current_conversion_price_after,
                    config.future_trigger_mode,
                )
            } else {
                None
            };
            if let Some(event) = terminal_events
                .iter()
                .find(|e| matches!(e.kind, EventKind::Default))
            {
                let cash = default_settlement(contract, event.date, event.cash_amount);
                values[i] = cash;
                bond_values[i] = cash;
                continue;
            }
            let mut value = values[i] - terminal_coupon;
            let mut bond = bond_values[i] - terminal_coupon;
            for event in terminal_events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {}
                    EventKind::Dividend => {}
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
                            spot,
                            terminal_rf,
                            terminal_borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            diluted_ratio_after * spot,
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if activation > 0.0 {
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let called =
                                    smooth_min(value, effective_call, config.smoothing_width);
                                value = activation * called + (1.0 - activation) * value;
                                bond = activation * called_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_min(value, effective_call, config.smoothing_width);
                                bond = called_bond;
                            }
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = put_notice_days_on(contract, date);
                        let effective_put = effective_put_floor_with_notice(
                            *price,
                            put_notice,
                            terminal_rf,
                            local_hazard,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = smooth_max(value, effective_put, config.smoothing_width);
                                value = activation * put + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_max(value, effective_put, config.smoothing_width);
                                bond = put_bond;
                            }
                        }
                    }
                    EventKind::Default => {
                        value = default_settlement(contract, date, event.cash_amount);
                        bond = value;
                    }
                    EventKind::MandatoryConversion => {
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted_ratio_after * spot,
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spot,
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                    EventKind::CorporateAction(_) => {}
                    EventKind::Reset { price, trigger, .. } if *price > 0.0 => {
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            date,
                            spot,
                            current_conversion_price_before,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if conversion_available && activation > 0.0 {
                            let transformed =
                                diluted(ratio_before * (current_conversion_price_before / *price))
                                    * spot;
                            if transformed > value {
                                let reset_val =
                                    smooth_max(value, transformed, config.smoothing_width);
                                value = activation * reset_val + (1.0 - activation) * value;
                                bond *= 1.0 - activation;
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let remaining_years =
                            ((contract.spec.spec.maturity_date - date) as f64 / 365.0).max(0.0);
                        let additional_ratio = match contract.spec.spec.make_whole.as_ref() {
                            Some(rule) => rule.additional_ratio(remaining_years)?,
                            None => 0.0,
                        };
                        let transformed = diluted(ratio_after + additional_ratio) * spot
                            + event.cash_amount.max(0.0);
                        if conversion_available && transformed > value {
                            value = smooth_max(value, transformed, config.smoothing_width);
                            bond = 0.0;
                        }
                    }
                    EventKind::Reset { .. } => {}
                }
            }
            values[i] = (value + terminal_coupon).max(0.0);
            bond_values[i] = (bond + terminal_coupon).clamp(0.0, values[i]);
        }
    }
    let mut ift_model = ift::Model::<N>::new(
        contract,
        market,
        config,
        base_sigma,
        effective_spot,
        use_node_local_operator,
        ift_output
            .as_ref()
            .is_some_and(|output| output.parallel_smile_vega),
        ift_output.as_ref().and_then(|output| output.vega_origin),
    );
    if let Some(law) = jumps.filter(|law| law.has_tangents()) {
        ift_model.seeds = Some(
            law.event_seeds(market, (maturity - 1.0 / 365.0).max(0.0), maturity)
                .map(|row| std::array::from_fn(|j| row[j])),
        );
    }
    let mut tangents = if ift_output.is_some() || jumps.is_some_and(|law| law.has_tangents()) {
        let rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
        let borrow = market.borrow_rate(maturity).unwrap_or(0.0)
            + market
                .cross_currency
                .map_or(0.0, |fx| fx.effective_carry_adjustment(rf, base_sigma));
        Some(ift::Tangents::<N, B>::terminal(
            &ift_model,
            &spots,
            terminal_cash,
            terminal_coupon,
            terminal_base_ratio,
            terminal_conversion_allowed,
            terminal_date,
            rf,
            borrow,
            market.hazard_rate(maturity).max(0.0),
        )?)
    } else {
        None
    };
    if let (Some(tape), Some(date)) = (reset_tape, terminal_date) {
        tape.select(
            date,
            &spots,
            &mut values,
            &mut bond_values,
            tangents.as_mut(),
            config.future_trigger_mode,
            &ift_model,
        )?;
    }
    let mut affine_boundary_state =
        if jumps.is_none() && config.boundary_policy == AfvBoundaryPolicy::Asymptotic {
            Some(ift::AffineBoundary::new(
                &spots,
                &values,
                &bond_values,
                tangents.as_ref(),
            ))
        } else {
            None
        };
    if let Some(boundary) = &mut affine_boundary_state {
        boundary.admit_terminal(
            &ift_model,
            terminal_date,
            terminal_coupon,
            terminal_cash,
            terminal_base_ratio,
            terminal_conversion_allowed,
        );
    }
    let mut tri_l = vec![0.0; m];
    let mut tri_d = vec![0.0; m];
    let mut tri_u = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut bond_rhs = vec![0.0; m];
    let mut scratch_c = vec![0.0; m];
    let mut scratch_d = vec![0.0; m];
    let mut next = vec![0.0; m];
    let mut next_bond = vec![0.0; m];

    for substep in substeps.iter().rev() {
        let left_time = substep.left;
        let right_time = substep.right;
        let dt = right_time - left_time;
        let mid_time = (left_time + right_time) * 0.5;
        let rf = market.instantaneous_rate(left_time, right_time);
        let borrow = if let Some(terms) = market.cross_currency {
            market.average_borrow_rate(left_time, right_time)
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.average_borrow_rate(left_time, right_time)
        };
        let hazard = market.average_hazard_rate(left_time, right_time).max(0.0);
        if ![rf, borrow, hazard].iter().all(|v| v.is_finite()) {
            return Err(CbPricingError::Market(
                crate::errors::CbMarketError::InvalidMarketInput(
                    "nonfinite interval curve input".into(),
                ),
            ));
        }
        let theta = substep.theta;
        let theta_dt = theta * dt;
        let one_minus_theta_dt = (1.0 - theta) * dt;
        let date = exact_event_date(contract, left_time);
        let conversion_date = conversion_eligibility_date(contract, left_time);
        let terms_after = conversion_terms_at(contract, Some(conversion_date), true);
        let ratio_after = terms_after.1;
        let diluted_ratio_after = diluted(ratio_after);
        let mu = (rf - borrow) - half_variance;
        let constant_operator = uniform_log_operator(a_diff, mu * inv_2dx, mu * inv_dx, rf, hazard);
        let cash_recovery = recovery * principal_schedule.at(left_time);
        if let Some(boundary) = &mut affine_boundary_state {
            boundary.advance(
                &ift_model,
                dt,
                rf,
                borrow,
                hazard,
                diluted_ratio_after,
                principal_schedule.at(left_time),
            );
        }

        if let Some(jumps) = jumps {
            if jumps.has_tangents() {
                ift_model.seeds = Some(
                    jumps
                        .event_seeds(market, left_time, right_time)
                        .map(|row| std::array::from_fn(|j| row[j])),
                );
            }
            if let Some(tangents) = tangents.as_mut() {
                tangents.jump_transport(
                    &ift_model,
                    jumps,
                    &spots,
                    &values,
                    &bond_values,
                    &mut next,
                    &mut next_bond,
                    dt,
                    rf,
                    borrow,
                    hazard,
                    sigma,
                    principal_schedule.at(left_time),
                )?;
            } else {
                jumps.transport(
                    &spots,
                    &values,
                    &bond_values,
                    &mut next,
                    &mut next_bond,
                    dt,
                    rf,
                    borrow,
                    hazard,
                    sigma,
                    cash_recovery,
                )?;
            }
        } else {
            for i in 0..m {
                let hazard_i = config
                    .jdcev
                    .map_or(hazard, |params| params.local_hazard(spots[i], hazard));
                if i == 0 || i + 1 == m {
                    let (lower, diagonal, upper, weight) = boundary_row(
                        config.boundary_policy,
                        i == 0,
                        theta_dt,
                        one_minus_theta_dt,
                        rf + hazard_i,
                    );
                    tri_l[i] = lower;
                    tri_d[i] = diagonal;
                    tri_u[i] = upper;
                    rhs[i] = weight * values[i];
                    bond_rhs[i] = weight * bond_values[i];
                    if let Some(boundary) = &affine_boundary_state {
                        let (value, cash) = boundary.edge(i != 0);
                        tri_d[i] = 1.0;
                        rhs[i] = value.val;
                        bond_rhs[i] = cash.val;
                    }
                    continue;
                }
                let ((left, right, diagonal), source, bond_source) = if use_node_local_operator {
                    let base_s = node_base_sigma(mid_time, spots[i]);
                    let sigma_i = config
                        .jdcev
                        .map_or(base_s, |params| params.local_volatility(spots[i], base_s));
                    let half_var_i = 0.5 * sigma_i * sigma_i;
                    let comp_drift = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        hazard_i * equity_loss
                    } else {
                        0.0
                    };
                    let mu_i = (rf - borrow + comp_drift) - half_var_i;
                    let operator = if let Some(grid) = custom_log_grid {
                        let h_minus = grid[i] - grid[i - 1];
                        let h_plus = grid[i + 1] - grid[i];
                        let span = h_minus + h_plus;
                        let sigma_sq = sigma_i * sigma_i;
                        let a_minus = sigma_sq / (h_minus * span);
                        let a_plus = sigma_sq / (h_plus * span);
                        let (q_down, q_up) =
                            if mu_i.abs() <= (sigma_sq / h_plus).min(sigma_sq / h_minus) {
                                (a_minus - mu_i / span, a_plus + mu_i / span)
                            } else if mu_i >= 0.0 {
                                (a_minus, a_plus + mu_i / h_plus)
                            } else {
                                (a_minus - mu_i / h_minus, a_plus)
                            };
                        let q_down = q_down.max(0.0);
                        let q_up = q_up.max(0.0);
                        (q_down, q_up, -(q_down + q_up) - rf - hazard_i)
                    } else {
                        uniform_log_operator(
                            half_var_i * inv_dx2,
                            mu_i * inv_2dx,
                            mu_i * inv_dx,
                            rf,
                            hazard_i,
                        )
                    };
                    let equity = diluted_ratio_after * (1.0 - equity_loss) * spots[i];
                    let (payoff, bond_payoff) =
                        if default_policy == DefaultResolutionPolicy::StockSettlement {
                            (equity, 0.0)
                        } else {
                            (cash_recovery.max(equity), cash_recovery)
                        };
                    (
                        operator,
                        dt * hazard_i * payoff,
                        dt * hazard_i * bond_payoff,
                    )
                } else {
                    let source = dt * hazard * cash_recovery;
                    (constant_operator, source, source)
                };
                tri_l[i] = -theta_dt * left;
                tri_d[i] = 1.0 - theta_dt * diagonal;
                tri_u[i] = -theta_dt * right;
                let continuation = |old: &[f64], source| {
                    if theta < 1.0 {
                        (1.0 + one_minus_theta_dt * diagonal) * old[i]
                            + one_minus_theta_dt * (left * old[i - 1] + right * old[i + 1])
                            + source
                    } else {
                        old[i] + source
                    }
                };
                rhs[i] = continuation(&values, source);
                bond_rhs[i] = continuation(&bond_values, bond_source);
            }
            solve_tridiagonal_factor(
                &tri_l,
                &mut tri_d,
                &tri_u,
                &rhs,
                &mut scratch_c,
                &mut scratch_d,
                &mut next,
            )?;
            solve_tridiagonal_rhs(
                &tri_l,
                &tri_d,
                &bond_rhs,
                &scratch_c,
                &mut scratch_d,
                &mut next_bond,
            )?;
            if let Some(tangents) = tangents.as_mut() {
                tangents.step(
                    &ift_model,
                    &spots,
                    dx,
                    dt,
                    theta,
                    rf,
                    borrow,
                    hazard,
                    diluted_ratio_after,
                    principal_schedule.at(left_time),
                    &values,
                    &bond_values,
                    &next,
                    &next_bond,
                    &tri_l,
                    &tri_d,
                    &scratch_c,
                    &mut scratch_d,
                    affine_boundary_state.as_ref(),
                )?;
            }
        }
        if !substep.project {
            values.copy_from_slice(&next);
            bond_values.copy_from_slice(&next_bond);
            continue;
        }
        let terms_before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
        let ratio_before = terms_before.1;
        let current_conversion_price_before = terms_before.0;
        let current_conversion_price_after = terms_after.0;
        let conversion_available =
            contract.conversion_is_available(conversion_eligibility_date(contract, left_time));
        let events = date.map(|d| contract.events_on(d)).unwrap_or(&[]);
        let action_date = contract
            .valuation_date
            .add_days((left_time * 365.0).round() as i32);
        let actions = if left_time > 0.0
            && (action_date - contract.valuation_date) as f64 / 365.0 == left_time
        {
            crate::resolve::passive_actions_on(contract, market, action_date)
        } else {
            Vec::new()
        };
        // A market-only dividend knot retains the legacy pre-dividend
        // election side; resolved contractual closes use post-action exercise.
        let market_only_exercise = date.is_none() && !actions.is_empty();
        let pre_action_available = market_only_exercise && conversion_available;
        let conversion_available = conversion_available && !market_only_exercise;
        let conversion_ratio = diluted_ratio_after;
        if let Some(tangents) = tangents.as_mut() {
            tangents.project(
                &ift_model,
                &spots,
                &next,
                &next_bond,
                date,
                conversion_date,
                conversion_available,
                rf,
                borrow,
                hazard,
                0.0,
            )?;
        }
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let carry_rate = rf - borrow;
        let coupon = crate::resolve::common_due_cash(contract, events);
        let mandatory = events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        for i in 0..m {
            let base_s = node_base_sigma(left_time, spots[i]);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spots[i], base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spots[i], hazard));
            if let Some(event) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
                let cash = default_settlement(contract, event.date, event.cash_amount);
                next[i] = cash;
                next_bond[i] = cash;
                continue;
            }
            let mut value = next[i];
            let mut bond = next_bond[i];
            let exercise_winner = if has_exercise_event {
                date.and_then(|event_date| {
                    exercise_winner(
                        contract,
                        event_date,
                        spots[i],
                        current_conversion_price_after,
                        config.future_trigger_mode,
                    )
                })
            } else {
                None
            };
            for event in events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon => {}
                    EventKind::Redemption => {
                        if !crate::resolve::is_common_due_cash(contract, event) {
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
                            spots[i],
                            rf,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spots[i],
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            diluted_ratio_after * spots[i],
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let called = smooth_min(value, effective_call, config.smoothing_width);
                            value = activation * called + (1.0 - activation) * value;
                            bond = activation * called_bond + (1.0 - activation) * bond;
                        } else if activation > 0.0 {
                            value = smooth_min(value, effective_call, config.smoothing_width);
                            bond = called_bond;
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = date.map_or(0, |d| put_notice_days_on(contract, d));
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                        let activation = trigger_event_probability_for_event(
                            trigger.as_ref(),
                            event,
                            contract,
                            event.date,
                            spots[i],
                            current_conversion_price_after,
                            carry_rate,
                            local_sigma,
                            config.future_trigger_mode,
                            afv_max_trigger_states(config),
                        )?;
                        if activation > 0.0 {
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = smooth_max(value, effective_put, config.smoothing_width);
                                value = activation * put + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
                            } else {
                                value = smooth_max(value, effective_put, config.smoothing_width);
                                bond = put_bond;
                            }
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
                                spots[i],
                                current_conversion_price_before,
                                carry_rate,
                                local_sigma,
                                config.future_trigger_mode,
                                afv_max_trigger_states(config),
                            )?;
                            if activation > 0.0 {
                                let transformed = diluted(
                                    ratio_before * (current_conversion_price_before / *price),
                                ) * spots[i];
                                if transformed > value {
                                    let reset_val =
                                        smooth_max(value, transformed, config.smoothing_width);
                                    value = activation * reset_val + (1.0 - activation) * value;
                                    bond *= 1.0 - activation;
                                }
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let additional_ratio = match (date, contract.spec.spec.make_whole.as_ref())
                        {
                            (Some(event_date), Some(rule)) => {
                                let remaining_years =
                                    ((contract.spec.spec.maturity_date - event_date) as f64
                                        / 365.0)
                                        .max(0.0);
                                rule.additional_ratio(remaining_years)?
                            }
                            _ => 0.0,
                        };
                        let transformed = diluted(ratio_after + additional_ratio) * spots[i]
                            + event.cash_amount.max(0.0);
                        if conversion_available && transformed > value {
                            value = smooth_max(value, transformed, config.smoothing_width);
                            bond = 0.0;
                        }
                    }
                    EventKind::MandatoryConversion => {
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted_ratio_after * spots[i],
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spots[i],
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                }
            }
            for event in events {
                match &event.kind {
                    EventKind::IssuerCall {
                        price, notice_days, ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted_ratio_after,
                            spots[i],
                            rf,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        obstacle_residual =
                            obstacle_residual.max((value - effective_call).max(0.0));
                    }
                    EventKind::HolderPut { price, trigger, .. }
                        if trigger.as_ref().is_none_or(|rule| {
                            put_trigger_is_active(
                                Some(rule),
                                contract,
                                spots[i],
                                current_conversion_price_after,
                                config.future_trigger_mode,
                            )
                        }) =>
                    {
                        let put_notice = date.map_or(0, |d| put_notice_days_on(contract, d));
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                        obstacle_residual = obstacle_residual.max((effective_put - value).max(0.0));
                    }
                    _ => {}
                }
            }
            let conversion = conversion_ratio * spots[i];
            if !mandatory && config.mandatory_terms.is_none() && conversion_available {
                let pre_obstacle = value;
                value = smooth_max(value, conversion, config.smoothing_width);
                if conversion > pre_obstacle {
                    bond = 0.0;
                }
                obstacle_residual = obstacle_residual.max((conversion - value).max(0.0));
            }
            next[i] = (value + coupon).max(0.0);
            next_bond[i] = (bond + coupon).clamp(0.0, next[i]);
        }
        if let (Some(tape), Some(date)) = (reset_tape, date) {
            tape.select(
                date,
                &spots,
                &mut next,
                &mut next_bond,
                tangents.as_mut(),
                config.future_trigger_mode,
                &ift_model,
            )?;
        }
        if !events.iter().any(|e| matches!(e.kind, EventKind::Default)) {
            for action in actions.iter().rev() {
                if let Some(tangents) = tangents.as_mut() {
                    tangents.corporate_action_jump(&ift_model, &spots, action, &next, &next_bond);
                }
                let cash = events
                    .iter()
                    .find(|e| {
                        e.source_id == action.source_id()
                            && matches!(e.kind, EventKind::CorporateAction(_))
                    })
                    .map_or(0.0, |e| e.cash_amount);
                apply_corporate_action_jump(action, cash, &spots, &mut next, &mut next_bond);
            }
        }
        if pre_action_available {
            if let Some(tangents) = tangents.as_mut() {
                tangents.project(
                    &ift_model,
                    &spots,
                    &next,
                    &next_bond,
                    None,
                    conversion_date,
                    true,
                    rf,
                    borrow,
                    hazard,
                    0.0,
                )?;
            }
            for i in 0..m {
                let conversion = conversion_ratio * spots[i];
                if conversion > next[i] {
                    next_bond[i] = 0.0;
                }
                next[i] = smooth_max(next[i], conversion, config.smoothing_width);
            }
        }
        if let Some(boundary) = &mut affine_boundary_state {
            boundary.add_cash(coupon);
            let remapped = !actions.is_empty();
            for side in 0..2 {
                let i = if side == 0 { 0 } else { m - 1 };
                let (v, b) = boundary.edge(side != 0);
                if remapped || v.val != next[i] || b.val != next_bond[i] {
                    boundary.resync(side, &next, &next_bond, tangents.as_ref());
                }
            }
        }
        values.copy_from_slice(&next);
        bond_values.copy_from_slice(&next_bond);
    }
    if let (Some(output), Some(tangents)) = (ift_output.as_deref_mut(), tangents.as_ref()) {
        let (v, b) = tangents.result(mid);
        let gamma = ((values[mid + 1] - 2.0 * values[mid] + values[mid - 1]) / (dx * dx)
            - (values[mid + 1] - values[mid - 1]) / (2.0 * dx))
            / effective_spot.powi(2);
        let vanna = (tangents.result(mid + 1).0[1] - tangents.result(mid - 1).0[1])
            / (2.0 * dx * market.spot);
        output.derivatives = (v, b, gamma, vanna);
        output.encountered_tie_lanes =
            std::array::from_fn(|j| ift_model.kink_lanes.get().get(j).copied().unwrap_or(false));
    }
    let (total, floor) = custom_log_grid.map_or((values[mid], bond_values[mid]), |grid| {
        (
            interpolate_grid(grid, &values, 0.0),
            interpolate_grid(grid, &bond_values, 0.0),
        )
    });
    let recovery_conservation_error = crate::resolve::recovery_conservation_error(contract);
    if !total.is_finite() || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let trigger_approximation =
        crate::conformance::trigger_approximation_reason(contract, config.future_trigger_mode);
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: if trigger_approximation.is_some() || has_notice_period || has_clean_exercise {
            CapabilityStatus::Approximation
        } else {
            CapabilityStatus::Supported
        },
        mode: "event-adapter-fixed-coupon-hard-call".into(),
        details: {
            let mut details =
                vec!["event transforms are applied on the resolved PDE time grid".into()];
            if let Some(reason) = trigger_approximation {
                details.push(reason.into());
            }
            details
        },
    };
    if use_smile {
        diagnostics
            .capability
            .details
            .push("vol-surface:smile".into());
    }
    if local_variance.is_some() {
        diagnostics
            .capability
            .details
            .push("local-variance:sampled".into());
    }
    diagnostics.convergence = ConvergenceReport {
        grid_sizes: vec![m],
        time_steps: vec![substeps.len()],
        values: vec![total],
        absolute_errors: vec![0.0],
        stable: obstacle_residual <= request.convergence_tolerance,
        tolerance: request.convergence_tolerance,
        complementarity_residual: obstacle_residual,
        fallback_used: false,
    };
    if request.include_convergence && m >= 31 && nt >= 32 {
        let coarse_config = AfvPdeConfig {
            spot_nodes: (m / 2).max(15) | 1,
            time_steps: (nt / 2).max(8),
            ..*config
        };
        let coarse_request = DiagnosticsRequest {
            include_convergence: false,
            include_probabilities: false,
            include_lattice_summary: false,
            ..*request
        };
        let coarse_grid = custom_log_grid
            .map(|grid| resample_log_grid(grid, coarse_config.spot_nodes.max(15) | 1));
        let coarse = price_afv_pde_core_impl::<N, B>(
            contract,
            market,
            &coarse_config,
            &coarse_request,
            coarse_grid.as_deref(),
            local_variance,
            None,
            solve_count,
            jumps,
            None,
        )?;
        let error = (total - coarse.total_price).abs();
        diagnostics
            .convergence
            .grid_sizes
            .insert(0, coarse_config.spot_nodes);
        diagnostics
            .convergence
            .time_steps
            .insert(0, coarse.diagnostics.convergence.time_steps[0]);
        diagnostics.convergence.values.insert(0, coarse.total_price);
        diagnostics.convergence.absolute_errors.insert(0, error);
        diagnostics.convergence.stable =
            diagnostics.convergence.stable && error <= request.convergence_tolerance;
    }
    if jumps.is_none()
        && config.scheme == AfvPdeScheme::CrankNicolsonRannacher
        && config.fallback_to_implicit
        && !diagnostics.convergence.stable
        && diagnostics.convergence.complementarity_residual
            > request.convergence_tolerance.max(1e-6) * 1_000.0
    {
        let mut fallback_config = *config;
        fallback_config.scheme = AfvPdeScheme::ImplicitEuler;
        fallback_config.fallback_to_implicit = false;
        let mut fallback = price_afv_pde_core(
            contract,
            market,
            &fallback_config,
            request,
            custom_log_grid,
            local_variance,
            ift_output,
            solve_count,
        )?;
        fallback.diagnostics.convergence.fallback_used = true;
        return Ok(fallback);
    }
    diagnostics.probabilities = ProbabilityDiagnostics::default();
    diagnostics.boundaries = BoundaryDiagnostics {
        policy: match config.boundary_policy {
            AfvBoundaryPolicy::Absorbing => "absorbing",
            AfvBoundaryPolicy::Reflecting => "reflecting",
            AfvBoundaryPolicy::Asymptotic => "asymptotic",
        }
        .into(),
        lower_value: values.first().copied().unwrap_or(0.0),
        upper_value: values.last().copied().unwrap_or(0.0),
        lower_finite: values.first().is_some_and(|value| value.is_finite()),
        upper_finite: values.last().is_some_and(|value| value.is_finite()),
        recovery_conservation_error,
    };
    diagnostics.action_trace = ActionTraceSummary {
        event_state_version: diagnostics.event_state_version.clone(),
        event_count: contract.event_book.events.len(),
        probabilities: diagnostics.probabilities,
    };
    if let (Some(law), Some(tangents)) = (jumps, tangents.as_ref()) {
        law.save_tangents(
            &spots,
            &values,
            &bond_values,
            &tangents.values,
            &tangents.bonds,
            ift_model.kink.get(),
        );
    }
    Ok(AfvPdeResult {
        total_price: total,
        bond_floor: floor,
        equity_value: (total - floor).max(0.0),
        diagnostics,
    })
}
