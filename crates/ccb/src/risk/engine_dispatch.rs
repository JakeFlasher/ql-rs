use super::types_and_surrogate::{
    CbModel, CbPricingRequest, ConvertibleBondReport, Greeks, LatticeAdCbGreeks, ModelCapability,
    RiskRequest, SmoothAdCbGreeks, cash_to_per_100,
};
use crate::afv::{
    CoupledClausePdeResult, price_afv_pde, price_coupled_clause_afv_pde, price_ctmc_cb,
    price_heston_cb_only, price_two_factor_cb_only,
};
use crate::analytics::{parity_per_100, parity_report};
use crate::contract::CorporateAction;
use crate::diagnostics::{DiagnosticsRequest, ModelDiagnostics};
use crate::errors::{CbDataError, CbMarketError, CbPricingError};
use crate::events::{EventKind, ResolvedEvent, ResolvedEventBook};
use crate::hybrid_amc::{price_hybrid_amc_cb, price_lsmc_cb_with_slv};
use crate::lattice::{
    TfLatticeConfig, check_binomial_nodes, price_tf_lattice, price_willow_tree_cb,
};
use crate::lsmc::{LsmcConfig, price_lsmc_cb};
use crate::market::{ConvertibleMarketSnapshot, CurveSnapshot, EquityVolSnapshot};
use crate::resolve::{ResolvedConvertibleBond, ResolvedEventGrid, resolve_contract};
use ql_ad::{Dual, Dual2, Jet2Term, Real, ScaledJetCoeff};
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::DiscountCurve;
use ql_models::CalibratedSlvModel;
use ql_time::{BusinessDayConvention, Date, DayCounter};
use ql_vol::black_scholes_price;

fn smooth_max<T: Real>(a: T, b: T, width: f64) -> T {
    // Shifted log-sum-exp. Its gradient is softmax and its curvature is
    // p(1-p)/width. Apply the seeds before rounding extreme coefficients.
    let (hi, lo) = if a.val() >= b.val() { (a, b) } else { (b, a) };
    let diff = lo.val() - hi.val();
    let z = if diff.is_infinite() && width > 1. {
        lo.val() / width - hi.val() / width
    } else {
        diff / width
    };
    let tail = ScaledJetCoeff::from_log_product(1., z);
    if tail.is_zero() {
        return hi;
    }
    let e = tail.to_f64();
    let denom = 1. + e;
    let p = tail / denom;
    let k = p / denom / width;
    T::lift_jet2(
        &[hi, lo],
        hi.val() + width * e.ln_1p(),
        &Jet2Term {
            grad: [ScaledJetCoeff::from_f64(1. / denom), p],
            hess: [[k, -k], [-k, k]],
        },
    )
}

fn smooth_min<T: Real>(a: T, b: T, width: f64) -> T {
    -smooth_max(-a, -b, width)
}

struct AdInputs<T> {
    variables: [T; 6],
    maturity: f64,
    carry: T,
}

fn validate_ad_request(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    smoothing_width: f64,
) -> Result<(), CbPricingError> {
    contract.validate_market_identity(market)?;
    if !smoothing_width.is_finite() || smoothing_width <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "smoothing width must be finite and positive".into(),
        ));
    }
    Ok(())
}

fn ad_inputs<T: Real>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    option_expiry: Option<Date>,
    seed: impl Fn(f64, usize) -> T,
) -> Result<AdInputs<T>, CbPricingError> {
    let maturity = option_expiry.map_or_else(
        || contract.event_grid.times.last().copied().unwrap_or(0.0),
        |date| (date - contract.valuation_date) as f64 / 365.0,
    );
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    // Both orders differentiate the quoted market inputs through FX and carry.
    let base_vol = seed(
        market
            .equity_surface
            .as_ref()
            .map_or(0.0, |s| s.flat_volatility),
        1,
    );
    let rate = seed(market.instantaneous_rate(0.0, maturity), 2);
    let carry = market.average_carry_drain(maturity, rate, base_vol)?;
    let variables = [
        seed(market.spot, 0)
            * market
                .cross_currency
                .map_or(1., |fx| fx.parity_fx_multiplier()),
        market
            .cross_currency
            .map_or(base_vol, |fx| fx.parity_volatility(base_vol)),
        rate,
        seed(market.average_hazard_rate(0.0, maturity), 3),
        seed(
            market
                .credit_recovery
                .unwrap_or(contract.spec.spec.default_terms.recovery_rate),
            4,
        ),
        seed(contract.state.conversion_price, 5),
    ];
    if !variables.iter().all(Real::all_lanes_finite)
        || variables[0].val() <= 0.0
        || variables[5].val() <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "AD market inputs are outside their finite domain".into(),
        ));
    }
    Ok(AdInputs {
        variables,
        maturity,
        carry,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum AdRight {
    Put(f64),
    Call(f64),
}

#[derive(Clone, Copy, PartialEq)]
enum AdLatticeEvent {
    Cash(f64),
    Exercise {
        rights: [Option<AdRight>; 2],
        conversion: bool,
    },
}

fn ad_lattice_grid(
    contract: &ResolvedConvertibleBond,
    steps: usize,
    maturity: f64,
) -> Vec<Vec<AdLatticeEvent>> {
    use AdLatticeEvent::{Cash, Exercise};
    let mut grid = vec![Vec::new(); steps + 1];
    let dt = maturity / steps as f64;
    let add_cash = |node: &mut Vec<AdLatticeEvent>, amount: f64| {
        if amount != 0. {
            let quoted = cash_to_per_100(contract, amount);
            match node.last_mut() {
                Some(Cash(total)) => *total += quoted,
                _ => node.push(Cash(quoted)),
            }
        }
    };
    let book = &contract.event_book;
    let mut dates = contract.event_grid.dates.clone();
    let mut last_decision = book
        .events
        .iter()
        .rfind(|event| event.kind.is_exercise())
        .map_or(contract.valuation_date, |event| event.date);
    for time in crate::afv::conversion_grid_times(contract, maturity) {
        let date = crate::afv::conversion_eligibility_date(contract, time);
        if contract.conversion_is_available(date) {
            last_decision = last_decision.max(date);
            dates.push(date);
        }
    }
    dates.sort_unstable();
    dates.dedup();
    for date in dates {
        if date < contract.valuation_date {
            continue;
        }
        // Keep pre-maturity rights and all preceding cash on interior nodes.
        let time = (date - contract.valuation_date) as f64 / 365.;
        let last = steps - usize::from(time < maturity && date <= last_decision);
        let index = if time == 0. {
            0
        } else {
            (time / dt).round().clamp(1.0, last as f64) as usize
        };
        let node = &mut grid[index];
        let events = contract.events_on(date);
        add_cash(node, crate::resolve::common_due_cash(contract, events));
        // Validation admits one untriggered window per class.
        let mut ordered = contract
            .rollback_events(events)
            .filter_map(|event| match event.kind {
                EventKind::HolderPut { price, .. } => {
                    Some(AdRight::Put(cash_to_per_100(contract, price)))
                }
                EventKind::IssuerCall { price, .. } => {
                    Some(AdRight::Call(cash_to_per_100(contract, price)))
                }
                _ => None,
            });
        let rights = [ordered.next(), ordered.next()];
        let conversion = contract.conversion_is_available(date);
        let exercise = Exercise { rights, conversion };
        // Repeated sessions without intervening cash define one smooth obstacle.
        if (rights[0].is_some() || conversion) && node.last() != Some(&exercise) {
            node.push(exercise);
        }
        add_cash(
            node,
            crate::resolve::final_redemption_cash(contract, events),
        );
    }
    // The projected expiry is the final conversion decision, even if later
    // fractional steps still map to that calendar day.
    let expiry = (contract.spec.spec.conversion.window_end - contract.valuation_date) as f64 / 365.;
    for (step, node) in grid[..steps].iter_mut().enumerate() {
        let time = maturity * step as f64 / steps as f64;
        if node.is_empty() && time <= expiry {
            let date = crate::afv::conversion_eligibility_date(contract, time);
            if contract.conversion_is_available(date) {
                node.push(Exercise {
                    rights: [None; 2],
                    conversion: true,
                });
            }
        }
    }
    grid
}

fn eval_smooth_tf_lattice<T: Real>(
    contract: &ResolvedConvertibleBond,
    inputs: AdInputs<T>,
    grid: &[Vec<AdLatticeEvent>],
    smoothing_width: f64,
) -> (T, f64) {
    let [spot, sigma, rf, hazard, recovery, conv_price] = inputs.variables;
    let maturity = inputs.maturity;
    let steps = grid.len() - 1;
    let dt = maturity / steps as f64;
    let growth = ((rf - inputs.carry) * dt).exp();
    let up = (sigma * dt.sqrt()).exp();
    let down = T::one() / up;
    let (u, d, p) = if up.val() > down.val() && (down.val()..=up.val()).contains(&growth.val()) {
        (up, down, (growth - down) / (up - down))
    } else {
        // Preserve the forward at zero volatility or outside the CRR support.
        let center = growth / ((up + down) * 0.5);
        (up * center, down * center, T::from_f64(0.5))
    };
    let df_rf = (-rf * dt).exp();
    let df_surv = (-(rf + hazard) * dt).exp();
    let default_prob = -(-hazard * dt).exp_m1();
    let principal_100 = cash_to_per_100(contract, contract.state.outstanding_principal.max(0.0));
    let recovery_cash = df_rf * default_prob * T::from_f64(principal_100) * recovery;
    let conversion_face = T::from_f64(parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        contract.state.conversion_price,
    ));
    let base_ratio = conversion_face / conv_price;

    let mut values = vec![T::zero(); steps + 1];
    let mut debt = vec![0.; steps + 1];
    for (step, events) in grid.iter().enumerate().rev() {
        for index in 0..=step {
            let (mut value, mut bond) = if step == steps {
                (T::zero(), 0.)
            } else {
                let v = p * values[index] + (T::one() - p) * values[index + 1];
                // Both components receive the same survival discount. Keeping
                // total value separate avoids cancelling the debt sensitivity.
                let b = p.val() * debt[index] + (1. - p.val()) * debt[index + 1];
                (
                    df_surv * v + recovery_cash,
                    df_surv.val() * b + recovery_cash.val(),
                )
            };
            for event in events.iter().rev() {
                let (rights, conversion) = match *event {
                    AdLatticeEvent::Cash(amount) => {
                        value += T::from_f64(amount);
                        bond += amount;
                        continue;
                    }
                    AdLatticeEvent::Exercise { rights, conversion } => (rights, conversion),
                };
                for right in rights.into_iter().flatten() {
                    let (price, put) = match right {
                        AdRight::Put(price) => (price, true),
                        AdRight::Call(price) => (price, false),
                    };
                    let level = T::from_f64(price);
                    let gain = if put {
                        price - value.val()
                    } else {
                        value.val() - price
                    };
                    let itm = gain.smooth_heaviside(0., smoothing_width);
                    bond += itm * (price - bond);
                    value = if put {
                        smooth_max(value, level, smoothing_width)
                    } else {
                        smooth_min(value, level, smoothing_width)
                    };
                }
                if conversion {
                    let node = spot * u.powf((step - index) as f64) * d.powf(index as f64);
                    let parity = base_ratio * node;
                    bond *= value.val().smooth_heaviside(parity.val(), smoothing_width);
                    value = smooth_max(value, parity, smoothing_width);
                }
            }
            values[index] = value;
            debt[index] = bond;
        }
    }
    (values[0], debt[0])
}

/// Price per 100 par using a smoothed fixed grid. Dates projected to one node
/// retain their contractual order. The sensitivities use quoted market inputs.
/// The triangular grid uses the default TF lattice node limit.
pub fn lattice_ad_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    steps: usize,
    smoothing_width: f64,
) -> Result<LatticeAdCbGreeks, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    let spec = &contract.spec.spec;
    if spec.default_terms.default_date.is_some()
        || spec.conversion.mandatory_conversion_date.is_some()
        || !spec.resets.is_empty()
        || !spec.corporate_actions.is_empty()
        || !market.dividends.is_empty()
        || spec.make_whole.is_some()
        || spec.credit_support.secured
        || spec.credit_support.guarantor.is_some()
        || spec.issuer_calls.len() > 1
        || spec.holder_puts.len() > 1
        || spec.issuer_calls.iter().any(|x| {
            x.trigger.is_some() || x.notice_days > 0 || x.clean_price || !x.call_waivers.is_empty()
        })
        || spec
            .holder_puts
            .iter()
            .any(|x| x.trigger.is_some() || x.notice_days > 0 || x.clean_price)
        || spec.conversion.accrued_interest
        || spec.conversion_settlement.accrued_interest_on_conversion
        || spec.default_terms.accrued_coupon
        || spec.default_terms.equity_loss != 1.0
        || !spec.default_terms.policy.deterministic_supported()
        || contract.event_book.events.iter().any(|e| {
            !matches!(
                e.kind,
                EventKind::Coupon
                    | EventKind::Redemption
                    | EventKind::IssuerCall { .. }
                    | EventKind::HolderPut { .. }
            )
        })
    {
        return Err(CbPricingError::UnsupportedClause(
            "legacy lattice AD requires plain fixed-strike, immediate untriggered rights without actions, notices or dated default".into()));
    }

    if steps < 2 {
        return Err(CbPricingError::InvalidRequest(
            "lattice steps must be at least two".into(),
        ));
    }
    check_binomial_nodes(steps, TfLatticeConfig::default().max_nodes)?;
    validate_ad_request(contract, market, smoothing_width)?;
    if contract.closed_lifecycle() {
        return Ok(LatticeAdCbGreeks::default());
    }
    let inputs = ad_inputs(contract, market, None, Dual::<6>::variable)?;
    let grid = ad_lattice_grid(contract, steps, inputs.maturity);
    let (price, floor) = eval_smooth_tf_lattice(contract, inputs, &grid, smoothing_width);
    let second_order = ad_inputs(contract, market, None, |value, i| {
        if i < 2 {
            Dual2::<2>::variable(value, i)
        } else {
            Dual2::<2>::from_value(value)
        }
    })?;
    let (second, _) = eval_smooth_tf_lattice(contract, second_order, &grid, smoothing_width);
    let result = LatticeAdCbGreeks {
        total_price: price.val,
        bond_floor: floor,
        equity_option_value: (price.val - floor).max(0.0),
        delta: price.d[0],
        gamma: second.d2[0][0],
        vega: price.d[1],
        volga: second.d2[1][1],
        rho: price.d[2],
        omicron_credit: price.d[3],
        upsilon_recovery: price.d[4],
        chi_conversion_price: price.d[5],
    };
    if [
        result.total_price,
        result.bond_floor,
        result.equity_option_value,
        result.delta,
        result.gamma,
        result.vega,
        result.volga,
        result.rho,
        result.omicron_credit,
        result.upsilon_recovery,
        result.chi_conversion_price,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        Ok(result)
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

/// Static approximation using dated debt, a European conversion option at the
/// last eligible exchange close and the current conversion opportunity.
/// Resolved put and call quotes are unconditional. Same-day quotes respect
/// contractual priority. The ceiling adds the present value of common cash
/// through the exercise decision to the undiscounted dirty call quote.
/// Use a schedule-aware engine for trigger histories, future conversion on
/// call, mandatory conversion, dated default or interactions across dates.
pub fn smooth_ad_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    smoothing_width: f64,
) -> Result<SmoothAdCbGreeks, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    validate_ad_request(contract, market, smoothing_width)?;
    if contract.closed_lifecycle() {
        return Ok(SmoothAdCbGreeks::default());
    }
    let last_conversion = contract
        .future_exchange_dates
        .iter()
        .rev()
        .copied()
        .find(|&date| contract.conversion_is_available(date));
    let inputs = ad_inputs(contract, market, last_conversion, Dual::<6>::variable)?;
    let [spot, sigma, rf, hazard, base_recovery, conversion_price] = inputs.variables;
    let maturity = inputs.maturity;
    let support = &contract.spec.spec.credit_support;
    let (recovery, _) = crate::resolve::effective_recovery_rate_jet(
        base_recovery,
        support.secured || support.guarantor.is_some(),
        support.recovery_rate,
    );
    type D = Dual<6>;
    let principal = contract.state.outstanding_principal.max(0.0);
    let mut straight_bond_floor = D::zero();
    let mut common_pv = D::zero();
    let mut forfeited_cash = 0.0_f64;
    let mut put_floor_pv: Option<D> = None;
    let mut max_put_cash = 0.0_f64;
    let mut call_ceiling: Option<(D, bool)> = None;
    // Keep each dated cashflow's discount and default probability while seeding
    // the same parallel rate and hazard shifts as the terminal option.
    let discounted = |cash: D, exponent: D| {
        let factor = exponent.exp();
        if factor.val.is_normal() {
            return cash * factor;
        }
        let scale = ScaledJetCoeff::from_log_product(1., exponent.val);
        let pv = scale * cash.val;
        D::lift_jet2(
            &[cash, exponent],
            pv.to_f64(),
            &Jet2Term {
                grad: [scale, pv],
                ..Jet2Term::zero()
            },
        )
    };
    let debt_pv = |time: f64, cash: f64, nominal: f64| {
        let rate = D::variable(market.instantaneous_rate(0.0, time), 2);
        let hazard = D::variable(market.average_hazard_rate(0.0, time), 3);
        let default = -(-hazard * time).exp_m1();
        let survival_cash = discounted(D::from_value(cash), -hazard * time);
        discounted(survival_cash + default * recovery * nominal, -rate * time)
    };
    for event in contract.live_events() {
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        match event.kind {
            EventKind::Coupon | EventKind::Redemption => {
                let tranche = if matches!(event.kind, EventKind::Redemption) {
                    contract.redemption_principal(event, time)
                } else {
                    0.0
                };
                let pv = debt_pv(time, event.cash_amount, tranche);
                straight_bond_floor += pv;
                let common = crate::resolve::is_common_due_cash(contract, event);
                if common {
                    common_pv += pv;
                }
                // Coupons and principal through election are common to both choices.
                if time > maturity || !common {
                    forfeited_cash += event.cash_amount;
                }
            }
            EventKind::HolderPut { price, .. } if price.is_finite() && price > 0.0 => {
                let price = contract.frozen_notice_price(event, price);
                max_put_cash = max_put_cash.max(price);
                let settlement = contract.exercise_settlement_date(event);
                let put_time = (settlement - contract.valuation_date) as f64 / 365.0;
                let outstanding = contract.outstanding_principal_after_events_at(time);
                let pv = common_pv + debt_pv(put_time, price, outstanding);
                put_floor_pv = Some(match put_floor_pv {
                    Some(prev) => smooth_max(prev, pv, smoothing_width),
                    None => pv,
                });
            }
            EventKind::IssuerCall { price, .. } if price.is_finite() && price > 0.0 => {
                let mut ceiling = common_pv + contract.frozen_notice_price(event, price);
                let mut fixed_by_put = false;
                if contract.event_book.conflict_policy.put_precedes_call()
                    && let Some(put) = contract
                        .live_events_on(event.date)
                        .iter()
                        .find(|e| matches!(e.kind, EventKind::HolderPut { .. }))
                {
                    let settlement = contract.exercise_settlement_date(put);
                    let put_time = (settlement - contract.valuation_date) as f64 / 365.;
                    let remaining = contract.outstanding_principal_after_events_at(time);
                    let floor = common_pv
                        + debt_pv(
                            put_time,
                            contract.frozen_notice_price(put, put.cash_amount),
                            remaining,
                        );
                    if floor.val >= ceiling.val {
                        ceiling = floor;
                        fixed_by_put = true;
                    }
                }
                if call_ceiling.is_none_or(|(prev, _)| ceiling.val < prev.val) {
                    call_ceiling = Some((ceiling, fixed_by_put));
                }
            }
            _ => {}
        }
    }
    let bond_floor = match put_floor_pv {
        Some(put_pv) => smooth_max(straight_bond_floor, put_pv, smoothing_width),
        None => straight_bond_floor,
    };

    let conversion_ratio =
        |ratio| D::from_f64(ratio * contract.state.conversion_price) / conversion_price;
    let mut result = bond_floor;
    if let Some(date) = last_conversion {
        let remaining = contract.outstanding_principal_after_events_at(maturity);
        let terminal_ratio = contract.state.conversion_ratio * (remaining / principal);
        let ratio = conversion_ratio(terminal_ratio) + contract.elective_make_whole_ratio(date)?;
        let strike =
            D::from_f64(forfeited_cash.max(max_put_cash) - contract.conversion_accrual(date))
                / ratio;
        let equity_loss = contract.spec.spec.default_terms.equity_loss;
        let equity_survival = (-hazard * D::from_f64(equity_loss * maturity)).exp();
        let call = black_scholes_price(
            spot,
            strike,
            sigma,
            D::from_f64(maturity),
            rf,
            inputs.carry,
            true,
        );
        result += equity_survival * (ratio * call);
    }
    let today = contract.valuation_date;
    let immediate = if contract.elective_conversion_on(today, None) {
        let (extra, accrued) = contract.conversion_adjustments(today, 0.)?;
        let ratio = conversion_ratio(contract.state.conversion_ratio) + extra;
        let common = crate::resolve::common_due_cash(contract, contract.live_events_on(today));
        Some(ratio * spot + accrued + common)
    } else {
        None
    };
    if let Some(conversion) = immediate {
        result = smooth_max(result, conversion, smoothing_width);
    }
    if let Some((ceiling, fixed_by_put)) = call_ceiling {
        // A senior floor above the quoted cap fixes cash regardless of continuation.
        result = if fixed_by_put {
            ceiling
        } else {
            smooth_min(result, ceiling, smoothing_width)
        };
        if let Some(conversion) = immediate {
            result = smooth_max(result, conversion, smoothing_width);
        }
    }
    if !result.val.is_finite() || result.d.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(SmoothAdCbGreeks {
        approx_price: result.val,
        delta: result.d[0],
        vega: result.d[1],
        rho: result.d[2],
        omicron_credit: result.d[3],
        upsilon_recovery: result.d[4],
        chi_conversion_price: result.d[5],
    })
}

pub fn try_price_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<ConvertibleBondReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    price_with_callback(contract, market, request, &|c, m, d| {
        dispatch_cb_model(c, m, &request.model, d)
    })
}

pub(crate) type PriceComponents = (f64, f64, f64, ModelDiagnostics);

pub(super) fn report_quotes(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model_price: f64,
    diagnostics: &ModelDiagnostics,
) -> Result<(f64, f64, ModelCapability), CbPricingError> {
    let parity = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        market.effective_spot(),
    );
    let premium = cash_to_per_100(contract, model_price) - parity;
    if !parity.is_finite() || !premium.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let capability = match diagnostics.capability.status {
        crate::diagnostics::CapabilityStatus::Supported => ModelCapability::Exact,
        crate::diagnostics::CapabilityStatus::Approximation => ModelCapability::Approximate,
        _ => ModelCapability::Unsupported,
    };
    Ok((parity, premium, capability))
}

pub(super) fn validate_price_inputs(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<(), CbPricingError> {
    market.validate_for_pricing()?;
    contract.validate_market_identity(market)?;
    if !contract.spec.spec.face_per_unit.is_finite() || contract.spec.spec.face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "face_per_unit must be finite and positive".into(),
        ));
    }
    if request.clean_price.is_some_and(|price| !price.is_finite()) {
        return Err(CbPricingError::InvalidRequest(
            "clean_price must be finite when supplied".into(),
        ));
    }
    request.risk.validate()
}

pub(crate) fn price_with_callback(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    price: &impl Fn(
        &ResolvedConvertibleBond,
        &ConvertibleMarketSnapshot,
        &DiagnosticsRequest,
    ) -> Result<PriceComponents, CbPricingError>,
) -> Result<ConvertibleBondReport, CbPricingError> {
    validate_price_inputs(contract, market, request)?;
    let (model_price, bond_floor, equity_value, diagnostics) =
        price(contract, market, &request.diagnostics)?;
    if !model_price.is_finite() || !bond_floor.is_finite() || !equity_value.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let (parity, premium, capability) = report_quotes(contract, market, model_price, &diagnostics)?;
    let parity_report = request
        .clean_price
        .map(|price| parity_report(contract, market, price));
    if parity_report.is_some_and(|r| {
        ![
            r.parity,
            r.premium,
            r.floor_estimate,
            r.accrued_interest,
            r.maturity_carry,
            r.vanilla_equity_option_estimate,
        ]
        .into_iter()
        .all(f64::is_finite)
    }) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut report = ConvertibleBondReport {
        fair_value: Some(model_price),
        model_price,
        parity,
        premium,
        bond_floor,
        equity_value,
        greeks: Greeks::default(),
        diagnostics,
        parity_report,
        capability,
    };
    if request.risk.include_greeks {
        let mut diagnostics = request.diagnostics;
        diagnostics.include_convergence = false;
        diagnostics.include_probabilities = false;
        diagnostics.include_lattice_summary = false;
        report.greeks = bump_greeks_with(
            contract,
            market,
            &request.risk,
            report.model_price,
            &|c, m| price(c, m, &diagnostics).map(|p| p.0),
        )?;
    }
    Ok(report)
}

fn scaled_slv(
    slv: &CalibratedSlvModel<f64>,
    market: &ConvertibleMarketSnapshot,
    reference: f64,
) -> Result<CalibratedSlvModel<f64>, CbPricingError> {
    if !reference.is_finite() || reference <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "SLV reference volatility must be finite and positive".into(),
        ));
    }
    let h = slv.heston;
    if [h.v0, h.kappa, h.theta, h.sigma_v]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        || !h.rho.is_finite()
        || !(-1.0..=1.0).contains(&h.rho)
        || !slv.mixing_fraction.is_finite()
        || !(0.0..=1.0).contains(&slv.mixing_fraction)
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid unscaled SLV variance parameters".into(),
        ));
    }
    let sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| CbPricingError::InvalidRequest("SLV requires equity volatility".into()))?
        .flat_volatility;
    let c = sigma / reference;
    let mut scaled = slv.clone();
    scaled.heston.v0 *= c * c;
    scaled.heston.theta *= c * c;
    scaled.heston.sigma_v *= c;
    Ok(scaled)
}

/// Price a calibrated leverage surface with a frozen volatility-risk anchor.
pub fn price_resolved_with_calibrated_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    slv: &CalibratedSlvModel<f64>,
    reference_volatility: f64,
    lsmc: &LsmcConfig,
    risk: &RiskRequest,
    diagnostics: &DiagnosticsRequest,
) -> Result<ConvertibleBondReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let request = CbPricingRequest {
        risk: *risk,
        diagnostics: *diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, _| {
        let scaled = scaled_slv(slv, m, reference_volatility)?;
        let r = price_lsmc_cb_with_slv(c, m, lsmc, &scaled)?;
        Ok((r.total_price, r.bond_floor, r.equity_value, r.diagnostics))
    })
}

pub fn compute_greeks_with_calibrated_slv(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    slv: &CalibratedSlvModel<f64>,
    reference_volatility: f64,
    lsmc: &LsmcConfig,
    risk: &RiskRequest,
) -> Result<Greeks, CbPricingError> {
    let risk = RiskRequest {
        include_greeks: true,
        ..*risk
    };
    Ok(price_resolved_with_calibrated_slv(
        contract,
        market,
        slv,
        reference_volatility,
        lsmc,
        &risk,
        &DiagnosticsRequest::default(),
    )?
    .greeks)
}

/// Price an ordered batch without portfolio or cache metadata.
/// Inputs are lowered immutable slices; allocation is limited to the result
/// vector owned by the caller boundary.
pub fn price_cb_batch(
    contracts: &[ResolvedConvertibleBond],
    markets: &[ConvertibleMarketSnapshot],
    request: &CbPricingRequest,
) -> Result<Vec<ConvertibleBondReport>, CbPricingError> {
    if contracts.len() != markets.len() {
        return Err(CbPricingError::InvalidRequest(
            "contracts and markets must have equal lengths".into(),
        ));
    }
    contracts
        .iter()
        .zip(markets)
        .map(|(contract, market)| try_price_cb(contract, market, request))
        .collect()
}

fn require_span(span: f64, name: &str) -> Result<(), CbPricingError> {
    if span.is_finite() && span > 0.0 {
        Ok(())
    } else {
        Err(CbPricingError::InvalidRequest(format!(
            "{name} bump has no finite positive realized span"
        )))
    }
}

pub(crate) fn bump_greeks_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    risk: &RiskRequest,
    base: f64,
    price: &impl Fn(&ResolvedConvertibleBond, &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<Greeks, CbPricingError> {
    risk.validate()?;
    // The base callback already validated the engine. A settled bond has
    // no risk, even if a bump would round to the unshifted market.
    if contract.closed_lifecycle() {
        return Ok(Greeks {
            key_rate_dv01: vec![0.; market.discount_curve.times.len()],
            ..Default::default()
        });
    }
    let spot_up_market = bump_spot(market, risk.spot_bump);
    let spot_down_market = bump_spot(market, -risk.spot_bump);
    let h_up = spot_up_market.spot - market.spot;
    let h_down = market.spot - spot_down_market.spot;
    require_span(h_up, "up spot")?;
    require_span(h_down, "down spot")?;
    let up_spot = price(contract, &spot_up_market)?;
    let down_spot = price(contract, &spot_down_market)?;
    // Interpolate on the realized grid. The two sides can round to
    // different lengths and squaring a small step can round to zero.
    let up_slope = (up_spot - base) / h_up;
    let down_slope = (base - down_spot) / h_down;
    let slope_change = up_slope - down_slope;
    let delta = down_slope + slope_change * (h_down / (h_up + h_down));
    let gamma = slope_change / h_up.midpoint(h_down);
    let vol_up_market = market.with_parallel_vol_shift(risk.vol_bump)?;
    let vol_down_market = market.with_parallel_vol_shift(-risk.vol_bump)?;
    let vol_span = vol_up_market
        .equity_surface
        .zip(vol_down_market.equity_surface)
        .map(|(up, down)| up.flat_volatility - down.flat_volatility)
        .ok_or_else(|| CbMarketError::MissingMarketInput("equity volatility".into()))?;
    require_span(vol_span, "volatility")?;
    let up_vol = price(contract, &vol_up_market)?;
    let down_vol = price(contract, &vol_down_market)?;
    let vega = (up_vol - down_vol) / vol_span;
    let rate_denom = 2.0 * risk.rate_bump;
    let rate_up_market = bump_discount(market, risk.rate_bump);
    let rate_down_market = bump_discount(market, -risk.rate_bump);
    for (&down, &up) in rate_down_market
        .discount_curve
        .discounts
        .iter()
        .zip(&rate_up_market.discount_curve.discounts)
    {
        require_span(down - up, "rate")?;
    }
    let up_rate = price(contract, &rate_up_market)?;
    let down_rate = price(contract, &rate_down_market)?;
    let rho = (up_rate - down_rate) / rate_denom;
    let cs01 = credit_sensitivity(market, risk.credit_bump, None, |m| price(contract, m))?;
    let theta = (rolled_price_with(contract, market, risk.theta_days as i32, price)? - base)
        / risk.theta_days;
    let key_rate_dv01 = market
        .discount_curve
        .times
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let up = price(contract, &bump_discount_node(market, index, risk.rate_bump))?;
            let down = price(
                contract,
                &bump_discount_node(market, index, -risk.rate_bump),
            )?;
            Ok((up - down) / rate_denom * 1e-4)
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    if [delta, gamma, vega, theta, rho, cs01]
        .iter()
        .chain(key_rate_dv01.iter())
        .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(Greeks {
        delta,
        gamma,
        vega,
        theta,
        rho,
        cs01,
        key_rate_dv01,
    })
}

pub(super) fn dispatch_cb_model(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: &CbModel,
    diagnostics: &DiagnosticsRequest,
) -> Result<(f64, f64, f64, ModelDiagnostics), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let result = match model {
        CbModel::TfLattice(config) => {
            let result = price_tf_lattice(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::AfvPde(config) => {
            let result = price_afv_pde(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::Lsmc(config) => {
            let result = price_lsmc_cb(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::HwHazardAmc { model, lsmc } => {
            let r = price_hybrid_amc_cb(contract, market, model, None, lsmc)?;
            (r.total_price, r.bond_floor, r.equity_value, r.diagnostics)
        }
        CbModel::SlvLsmc(config) => {
            let slv = scaled_slv(&config.calibrated()?, market, config.reference_volatility)?;
            let r = price_lsmc_cb_with_slv(contract, market, &config.lsmc, &slv)?;
            (r.total_price, r.bond_floor, r.equity_value, r.diagnostics)
        }
        CbModel::WillowTree(config) => {
            let result = price_willow_tree_cb(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.option_value,
                result.diagnostics,
            )
        }
        CbModel::Ctmc(config) => {
            let result = price_ctmc_cb(contract, market, config, diagnostics)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::TwoFactor(config) => {
            let result = price_two_factor_cb_only(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::Heston(config) => {
            let result = price_heston_cb_only(contract, market, config)?;
            (
                result.total_price,
                result.bond_floor,
                result.equity_value,
                result.diagnostics,
            )
        }
        CbModel::CoupledClauseAfv(config) => {
            let result: CoupledClausePdeResult =
                price_coupled_clause_afv_pde(contract, market, config)?;
            let unscale = contract.spec.spec.face_per_unit / 100.0;
            (
                result.total_price * unscale,
                result.bond_floor * unscale,
                result.equity_option_value * unscale,
                result.diagnostics,
            )
        }
    };
    if ![result.0, result.1, result.2].iter().all(|v| v.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(result)
}

pub(super) fn price_without_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
) -> Result<f64, CbPricingError> {
    Ok(dispatch_cb_model(contract, market, &request.model, &request.diagnostics)?.0)
}

pub(super) fn no_risk_request(request: &CbPricingRequest) -> CbPricingRequest {
    let mut no_risk_request = *request;
    no_risk_request.risk.include_greeks = false;
    no_risk_request.diagnostics.include_convergence = false;
    no_risk_request.diagnostics.include_probabilities = false;
    no_risk_request.diagnostics.include_lattice_summary = false;
    no_risk_request
}

fn bump_spot(market: &ConvertibleMarketSnapshot, relative: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    set_spot(&mut bumped, market.spot * (1.0 + relative));
    bumped
}

pub(super) fn set_spot(market: &mut ConvertibleMarketSnapshot, spot: f64) {
    market.spot = spot;
    if let Some(surface) = &mut market.equity_surface {
        surface.spot = spot;
    }
}

fn bump_discount(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    crate::calibration::apply_oas_shift(
        market,
        bump,
        crate::calibration::OasShiftMode::ParallelRatesAndCredit,
    )
}

fn bump_discount_node(
    market: &ConvertibleMarketSnapshot,
    node: usize,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some((time, discount)) = bumped
        .discount_curve
        .times
        .get(node)
        .copied()
        .zip(bumped.discount_curve.discounts.get_mut(node))
    {
        *discount *= (-bump * time).exp();
    }
    bumped
}

pub(super) fn bump_credit(
    market: &ConvertibleMarketSnapshot,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    crate::calibration::apply_oas_shift(market, bump, crate::calibration::OasShiftMode::CreditOnly)
}

/// Signed derivative per unit hazard. Clip the parallel down shift at the
/// smallest pillar to retain a parallel direction even near zero.
pub(super) fn credit_sensitivity(
    market: &ConvertibleMarketSnapshot,
    bump: f64,
    pillar: Option<usize>,
    price: impl Fn(&ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<f64, CbPricingError> {
    let rates = market
        .credit_curve
        .as_ref()
        .map_or(&[0.][..], |curve| &curve.hazard_rates);
    let bases = match pillar {
        Some(i) => std::slice::from_ref(
            rates
                .get(i)
                .ok_or_else(|| CbPricingError::InvalidRequest("unknown credit pillar".into()))?,
        ),
        None => rates,
    };
    let down = bases.iter().copied().fold(bump, f64::min);
    let mut span = None;
    for &base in bases {
        let realized = (base + bump) - (base - down);
        require_span(realized, "credit")?;
        span = Some(if span.is_none_or(|s| s == realized) {
            realized
        } else {
            bump + down
        });
    }
    let denominator =
        span.ok_or_else(|| CbPricingError::InvalidRequest("empty hazard curve".into()))?;
    let shifted = |amount| {
        if let Some(i) = pillar {
            let mut bumped = market.clone();
            let rate = bumped
                .credit_curve
                .as_mut()
                .and_then(|c| c.hazard_rates.get_mut(i))
                .ok_or_else(|| CbPricingError::InvalidRequest("unknown credit pillar".into()))?;
            *rate += amount;
            price(&bumped)
        } else {
            price(&bump_credit(market, amount))
        }
    };
    let result = (shifted(bump)? - shifted(-down)?) / denominator;
    result
        .is_finite()
        .then_some(result)
        .ok_or(CbPricingError::NonFiniteResult)
}

pub(super) fn bump_borrow(
    market: &ConvertibleMarketSnapshot,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    let curve = bumped.borrow_curve.get_or_insert_with(|| CurveSnapshot {
        times: vec![0.0],
        values: vec![0.0],
        extrapolation: crate::market::CurveExtrapolation::FlatForward,
    });
    for value in &mut curve.values {
        *value += bump;
    }
    bumped
}

pub(crate) fn rolled_price_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    days: i32,
    price: &impl Fn(&ResolvedConvertibleBond, &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<f64, CbPricingError> {
    crate::pide::guard_pending_delivery_theta(
        contract,
        days,
        &crate::pide::DeliveryClauseConfig::default(),
    )?;
    let shifted = roll_lifecycle(
        contract,
        days,
        Some(market.effective_spot()),
        RollMode::Projected,
    )?
    .contract;
    if shifted.closed_lifecycle() {
        return Ok(0.0);
    }
    let rolled = shift_market(contract, market, days)?;
    price(&shifted, &rolled)
}

// Only a positive roll is ex-claim at the last payment. A freshly
// resolved contract can still own the redemption due on its valuation date.
fn reached_final_payment(contract: &ResolvedConvertibleBond) -> bool {
    contract.closed_lifecycle()
        || (contract.valuation_date >= contract.spec.spec.maturity_date
            && !contract
                .event_book
                .events
                .iter()
                .any(|e| e.date > contract.valuation_date)
            && !contract
                .payment_dates
                .iter()
                .any(|d| *d > contract.valuation_date))
}

/// Ex-claim lifecycle state and separately paid contractual cash.
pub struct CbLifecycleRoll {
    pub contract: ResolvedConvertibleBond,
    /// Bond cash through the roll date. Conversion delivery is a separate claim.
    pub paid_cash: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum RollMode {
    Observed,
    Projected,
    /// The backtest supplies realized coupons per unit separately.
    Hedge,
}

pub fn try_roll_cb_lifecycle(
    contract: &ResolvedConvertibleBond,
    shift_days: i32,
    cum_action_spot: Option<f64>,
) -> Result<CbLifecycleRoll, CbPricingError> {
    roll_lifecycle(contract, shift_days, cum_action_spot, RollMode::Observed)
}

/// Replay a complete supplied observation/action history rather than stale aggregate flags.
pub fn try_roll_cb_lifecycle_with_history(
    contract: &ResolvedConvertibleBond,
    valuation_date: Date,
    history: &crate::state::CbHistoricalState<'_>,
) -> Result<CbLifecycleRoll, CbPricingError> {
    if valuation_date < contract.valuation_date {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle roll".into(),
        ));
    }
    contract.validate_settled_state()?;
    let actions = lifecycle_history_actions(contract, valuation_date, history.corporate_actions)?;
    let rolled = resolve_contract(
        contract.spec.clone(),
        &contract.calendar,
        valuation_date,
        Some(&crate::state::CbHistoricalState {
            corporate_actions: &actions,
            ..history.clone()
        }),
    )?;
    finish_lifecycle_roll(
        contract,
        rolled,
        lifecycle_cutoff(contract, valuation_date),
        RollMode::Observed,
    )
}

fn lifecycle_history_actions(
    contract: &ResolvedConvertibleBond,
    date: Date,
    supplied: &[CorporateAction],
) -> Result<Vec<CorporateAction>, CbPricingError> {
    let mut scheduled = contract.principal_history();
    scheduled.extend(
        contract
            .event_book
            .events
            .iter()
            .filter(|e| contract.valuation_date < e.date && e.date <= date)
            .filter_map(|e| contract.partial_redemption(e)),
    );
    let payment = |d| {
        contract
            .calendar
            .adjust(d, BusinessDayConvention::Following)
    };
    let same_payment =
        |a, b| a == b || matches!((payment(a), payment(b)), (Ok(left), Ok(right)) if left == right);
    let elapsed = contract.spec.spec.issue_date..=date.min(contract.spec.spec.maturity_date);
    let mut actions = Vec::with_capacity(supplied.len() + scheduled.len());
    for action in supplied {
        if let CorporateAction::PartialRedemption { fraction, .. } = action
            && elapsed.contains(&action.date())
            && action.validate().is_ok()
            && let Some((_, expected)) = scheduled.iter().find(|(known, _)| {
                known.source_id() == action.source_id() && same_payment(known.date(), action.date())
            })
        {
            if fraction != expected {
                return Err(CbDataError::ConflictingObservation {
                    date: action.date(),
                }
                .into());
            }
            continue;
        }
        actions.push(action.clone());
    }
    // Historical replay builds a live state. The cash ledger handles a scheduled
    // full repayment as a terminal event, after validating any matching record.
    actions.extend(
        scheduled
            .into_iter()
            .filter(|(_, fraction)| *fraction < 1.0)
            .map(|(action, _)| action.clone()),
    );
    Ok(actions)
}

fn finish_lifecycle_roll(
    original: &ResolvedConvertibleBond,
    mut rolled: ResolvedConvertibleBond,
    cutoff: Option<&ResolvedEvent>,
    mode: RollMode,
) -> Result<CbLifecycleRoll, CbPricingError> {
    if original.closed_lifecycle() {
        let mut contract = original.clone();
        contract.valuation_date = rolled.valuation_date;
        return Ok(CbLifecycleRoll {
            contract,
            paid_cash: 0.0,
        });
    }
    let paid_cash = lifecycle_paid_cash(original, &rolled, cutoff, mode)?;
    let closed = rolled.valuation_date > original.valuation_date
        && (cutoff.is_some() || reached_final_payment(&rolled));
    if closed {
        let last = cutoff.map_or(rolled.valuation_date, |e| e.date);
        rolled.state.outstanding_principal = 0.0;
        rolled.state.conversion_ratio = 0.0;
        rolled.state.principal_schedule.clear();
        rolled.event_book.events.retain(|e| e.date <= last);
        rolled
            .exercise_schedules
            .retain(|s| s.settlement_date <= last);
        rolled.coupons.retain(|c| c.payment_date <= last);
        rolled.future_exchange_dates.clear();
        rolled.payment_dates.clear();
        rolled.payment_times.clear();
        rolled.coupon_amounts.clear();
        rolled.outstanding_principal.clear();
        rolled.conversion_available.clear();
        rolled.event_indices.clear();
        rolled.event_grid.dates.clear();
        rolled.event_grid.times.clear();
        rolled.event_grid.indices.clear();
    }
    // Keep settled amortization as exact history. Cash already paid by the roll
    // must not enter the next valuation's opening cashflows a second time.
    // A replay reconstructs the specification with default exercise priority.
    // Keep the original elections, including on a same-session replay.
    let mut changed =
        closed || rolled.event_book.conflict_policy != original.event_book.conflict_policy;
    for event in &mut rolled.event_book.events {
        if event.date < original.valuation_date || event.date > rolled.valuation_date {
            continue;
        }
        if event.date == original.valuation_date {
            // Same-session history replay rebuilds coupon amounts from the spec.
            if event.date != rolled.valuation_date
                || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
                || !original.events_on(event.date).iter().any(|e| {
                    e.kind == event.kind && e.source_id == event.source_id && e.cash_amount == 0.0
                })
            {
                continue;
            }
        } else if matches!(event.kind, EventKind::Redemption)
            && let Some((action, _)) = original.partial_redemption(event)
        {
            event.kind = EventKind::CorporateAction(action.clone());
        } else if event.date != rolled.valuation_date
            || !matches!(
                event.kind,
                EventKind::Coupon | EventKind::Redemption | EventKind::Default
            )
        {
            continue;
        }
        event.cash_amount = 0.0;
        changed = true;
    }
    if changed {
        rolled.event_book = ResolvedEventBook::new(
            std::mem::take(&mut rolled.event_book.events),
            original.event_book.conflict_policy.clone(),
        )?;
        rolled.state.event_version = rolled.event_book.version.clone();
    }
    Ok(CbLifecycleRoll {
        contract: rolled,
        paid_cash,
    })
}

pub(super) fn lifecycle_cutoff(
    contract: &ResolvedConvertibleBond,
    date: Date,
) -> Option<&ResolvedEvent> {
    // On the same session default controls coupon recovery. A full repayment
    // leaves no principal to deliver in a later mandatory conversion.
    contract
        .event_book
        .events
        .iter()
        .take_while(|e| e.date <= date)
        .filter_map(|e| match e.kind {
            EventKind::Default => Some((e, 0)),
            EventKind::Redemption if contract.partial_redemption_fraction(e) == Some(1.0) => {
                Some((e, 1))
            }
            EventKind::MandatoryConversion => Some((e, 2)),
            _ => None,
        })
        .min_by_key(|(e, priority)| (e.date, *priority))
        .map(|(e, _)| e)
}

fn lifecycle_paid_cash(
    contract: &ResolvedConvertibleBond,
    rolled: &ResolvedConvertibleBond,
    cutoff: Option<&ResolvedEvent>,
    mode: RollMode,
) -> Result<f64, CbPricingError> {
    let events = &contract.event_book.events;
    let date = rolled.valuation_date;
    let replayed = &rolled.event_book.events;
    let through = cutoff.map_or(date, |e| e.date);
    let mandatory = cutoff.is_some_and(|e| matches!(e.kind, EventKind::MandatoryConversion));
    if mandatory && date > contract.valuation_date {
        if mode == RollMode::Hedge {
            return Err(CbPricingError::UnsupportedClause(
                "backtest requires explicit mandatory share delivery".into(),
            ));
        }
        let lag = contract.effective_conversion_settlement_lag()?;
        if lag > 0 && contract.calendar.advance_business_days(through, lag)? > date {
            return Err(CbPricingError::UnsupportedClause(
                "pending mandatory conversion requires an explicit frozen delivery".into(),
            ));
        }
    }
    if through <= contract.valuation_date {
        return Ok(0.0);
    }
    let in_window = |d| contract.valuation_date < d && d <= through;
    let principal = |d: Date| {
        contract.outstanding_principal_after_events_at((d - contract.valuation_date) as f64 / 365.0)
    };

    // Replay records past partials in date/source order with zero cash. Only
    // those missing from the original schedule reduce its payments further.
    let mut paid = 0.0;
    let mut remaining = 1.0;
    let mut additional = Vec::new();
    // A non-trading roll can sit between an effective date and its payment.
    // The preceding session only narrows the search. Check each payment below.
    let last_session = contract
        .calendar
        .adjust(contract.valuation_date, BusinessDayConvention::Preceding)
        .ok();
    for event in replayed
        .iter()
        .filter(|e| e.date <= through && last_session.is_none_or(|d| d < e.date))
    {
        if let EventKind::CorporateAction(CorporateAction::PartialRedemption { fraction, .. }) =
            &event.kind
        {
            let payment = contract
                .calendar
                .adjust(event.date, BusinessDayConvention::Following)?;
            if in_window(payment)
                && !contract.events_on(payment).iter().any(|e| {
                    e.source_id == event.source_id
                        && contract.partial_redemption_fraction(e).is_some()
                })
            {
                paid += principal(payment) * remaining * *fraction;
                remaining *= 1.0 - *fraction;
                additional.push((payment, remaining));
            }
        }
    }
    let before = |d| {
        let n = additional.partition_point(|(date, _)| *date < d);
        additional[..n].last().map_or(1.0, |&(_, factor)| factor)
    };
    for e in events.iter().filter(|e| in_window(e.date)) {
        let scale = before(e.date);
        paid += match e.kind {
            EventKind::Redemption if contract.partial_redemption_fraction(e).is_some() => {
                e.cash_amount * scale
            }
            EventKind::Redemption if cutoff.is_some() && e.date == through => 0.0,
            EventKind::Coupon
                if mode == RollMode::Hedge
                    || (cutoff.is_some_and(|end| matches!(end.kind, EventKind::Default))
                        && e.date == through) =>
            {
                0.0
            }
            EventKind::Redemption if !additional.is_empty() => {
                crate::resolve::maturity_redemption_cash(
                    &contract.spec.spec,
                    &contract.coupons,
                    principal(e.date) * remaining,
                    before,
                )
            }
            EventKind::Coupon | EventKind::Redemption => e.cash_amount * scale,
            EventKind::Default if scale > 0.0 => {
                // Recovery is post-amortization, but a contractual coupon is earned before it.
                let recovery = e.cash_amount * (remaining / scale);
                if mode == RollMode::Hedge {
                    recovery * crate::resolve::default_cash_recovery_fraction(contract) * scale
                } else {
                    crate::resolve::default_recovery_with_coupon(contract, through, recovery)
                        * scale
                }
            }
            _ => 0.0,
        };
    }
    if !paid.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "nonfinite lifecycle cash ledger".into(),
        ));
    }
    Ok(paid)
}

// Projected risk can freeze triggers. Settlement and cash still follow the same ledger.
pub(super) fn roll_lifecycle(
    contract: &ResolvedConvertibleBond,
    shift_days: i32,
    mut cum_action_spot: Option<f64>,
    mode: RollMode,
) -> Result<CbLifecycleRoll, CbPricingError> {
    if shift_days < 0 {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle roll requires history".into(),
        ));
    }
    contract.validate_settled_state()?;
    if shift_days == 0 {
        return Ok(CbLifecycleRoll {
            contract: contract.clone(),
            paid_cash: 0.0,
        });
    }
    if contract
        .valuation_date
        .days()
        .checked_add(shift_days)
        .is_none()
    {
        return Err(CbPricingError::InvalidRequest(
            "lifecycle roll exceeds the date range".into(),
        ));
    }
    let valuation_date = contract.valuation_date.add_days(shift_days);
    let cutoff = lifecycle_cutoff(contract, valuation_date);
    let through = cutoff.map_or(valuation_date, |e| e.date.max(contract.valuation_date));
    let clauses = &contract.spec.spec;
    if mode != RollMode::Projected
        && (clauses.issuer_calls.iter().any(|c| c.trigger.is_some())
            || clauses.holder_puts.iter().any(|p| p.trigger.is_some())
            || clauses.resets.iter().any(|r| r.trigger.is_some()))
        && contract.future_exchange_dates.iter().any(|d| *d <= through)
    {
        return Err(CbPricingError::UnsupportedClause("rolling lifecycle horizon requires observations/elections; use supplied historical replay".into()));
    }
    let event_indices = contract
        .event_indices
        .iter()
        .filter(|index| index.date > valuation_date)
        .copied()
        .collect::<Vec<_>>();
    let event_dates = event_indices
        .iter()
        .map(|index| index.date)
        .collect::<Vec<_>>();
    let day_counter = DayCounter::Act365Fixed;
    let times = event_dates
        .iter()
        .map(|date| {
            day_counter
                .year_fraction(valuation_date, *date, None, None)
                .max(0.0)
        })
        .collect::<Vec<_>>();
    let count = contract.payment_dates.len();
    if contract.payment_times.len() != count
        || contract.coupon_amounts.len() != count
        || contract.outstanding_principal.len() != count
    {
        return Err(CbPricingError::InvalidRequest(
            "inconsistent resolved payment schedule lengths".into(),
        ));
    }
    let mut payment_dates = Vec::with_capacity(count);
    let mut payment_times = Vec::with_capacity(count);
    let mut coupon_amounts = Vec::with_capacity(count);
    let mut outstanding_principal = Vec::with_capacity(count);
    for (index, date) in contract.payment_dates.iter().copied().enumerate() {
        if date <= valuation_date {
            continue;
        }
        payment_dates.push(date);
        payment_times.push(
            day_counter
                .year_fraction(valuation_date, date, None, None)
                .max(0.0),
        );
        coupon_amounts.push(contract.coupon_amounts[index]);
        outstanding_principal.push(contract.outstanding_principal[index]);
    }
    let conversion_available = event_dates
        .iter()
        .map(|date| contract.conversion_is_available(*date))
        .collect::<Vec<_>>();
    let mut shifted_state = contract.state.clone();
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date && event.date <= through)
    {
        if let Some(fraction) = contract.partial_redemption_fraction(event) {
            shifted_state.outstanding_principal *= (1.0 - fraction).max(0.0);
            shifted_state.conversion_ratio *= (1.0 - fraction).max(0.0);
        } else if let Some(action) = crate::resolve::resolved_action(event) {
            crate::state::try_apply_corporate_action_to_terms(
                &contract.spec,
                &mut shifted_state.conversion_price,
                &mut shifted_state.conversion_ratio,
                &action,
                cum_action_spot,
            )
            .map_err(|e| CbPricingError::InvalidRequest(e.to_string()))?;
            cum_action_spot =
                cum_action_spot.map(|spot| crate::resolve::corporate_action_spot(spot, &action));
        } else if let EventKind::Reset { price, trigger, .. } = event.kind
            && (trigger.is_none()
                || (mode == RollMode::Projected
                    && crate::resolve::frozen_clause_active(contract, event)?))
        {
            let new_price = shifted_state.conversion_price.min(price).max(1e-12);
            shifted_state.conversion_ratio *= shifted_state.conversion_price / new_price;
            shifted_state.conversion_price = new_price;
        }
    }
    shifted_state.in_call_waiver = contract.spec.spec.issuer_calls.iter().any(|call| {
        call.call_waivers
            .iter()
            .any(|window| through >= window.start_date && through <= window.end_date)
    });
    let rolled = ResolvedConvertibleBond {
        spec: contract.spec.clone(),
        calendar: contract.calendar.clone(),
        valuation_date,
        future_exchange_dates: contract
            .future_exchange_dates
            .iter()
            .copied()
            .filter(|date| *date > valuation_date)
            .collect(),
        payment_dates,
        payment_times,
        coupon_amounts,
        outstanding_principal,
        conversion_available,
        coupons: contract.coupons.clone(),
        event_book: contract.event_book.clone(),
        event_grid: ResolvedEventGrid {
            times,
            dates: event_dates,
            indices: event_indices.clone(),
        },
        event_indices,
        exercise_schedules: contract.exercise_schedules.clone(),
        state: shifted_state,
        trigger_audit: contract.trigger_audit.clone(),
        capability_status: contract.capability_status.clone(),
    };
    finish_lifecycle_roll(contract, rolled, cutoff, mode)
}

/// Closing shares per opening share for automatic stock distributions.
/// A subscription for paid rights would require a separate election.
pub(super) fn share_factor(
    contract: &ResolvedConvertibleBond,
    start: Date,
    end: Date,
) -> Result<f64, CbPricingError> {
    let factor = contract
        .event_book
        .events
        .iter()
        .filter(|e| start < e.date && e.date <= end)
        .map(|e| match &e.kind {
            EventKind::CorporateAction(
                CorporateAction::BonusOrSplit { factor, .. }
                | CorporateAction::CapitalReduction { factor, .. },
            ) => *factor,
            EventKind::CorporateAction(CorporateAction::EquityDistribution {
                bonus_share_rate,
                ..
            }) => 1. + bonus_share_rate,
            _ => 1.,
        })
        .product::<f64>();
    if !factor.is_finite() || factor <= 0. {
        return Err(CbPricingError::InvalidRequest(
            "invalid automatic share adjustment".into(),
        ));
    }
    Ok(factor)
}

pub(super) fn shift_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    shift_days: i32,
) -> Result<ConvertibleMarketSnapshot, CbPricingError> {
    let shift_years = f64::from(shift_days) / 365.;
    let reference_date = market.valuation_date.add_days(shift_days);
    let factor = share_factor(contract, market.valuation_date, reference_date)?;
    let anchor_discount = market.discount_factor(shift_years);
    if !anchor_discount.is_finite() || anchor_discount <= 0.0 {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "theta discount anchor is outside its domain".into(),
            ),
        ));
    }
    let mut discount_times = Vec::new();
    let mut discount_values = Vec::new();
    for (time, discount) in market
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(market.discount_curve.discounts.iter().copied())
    {
        if time > shift_years {
            discount_times.push(time - shift_years);
            discount_values.push(discount / anchor_discount);
        }
    }
    if discount_times.is_empty() {
        discount_times.push(1.0 / 365.0);
        discount_values.push(market.discount_factor(shift_years + 1.0 / 365.0) / anchor_discount);
    }
    let discount_curve = DiscountCurve::try_new(reference_date, discount_times, discount_values)
        .map_err(|error| {
            CbPricingError::Market(crate::errors::CbMarketError::InvalidMarketInput(format!(
                "theta discount curve: {error}"
            )))
        })?;
    let credit_curve = if let Some(curve) = market.credit_curve.as_ref() {
        let mut times = Vec::new();
        let mut rates = Vec::new();
        for (time, rate) in curve
            .pillar_times
            .iter()
            .copied()
            .zip(curve.hazard_rates.iter().copied())
        {
            if time > shift_years {
                times.push(time - shift_years);
                rates.push(rate);
            }
        }
        if times.is_empty() {
            times.push(1.0 / 365.0);
            rates.push(curve.hazard_rates.last().copied().unwrap_or(0.0));
        }
        Some(SurvivalProbabilityCurve::new(reference_date, times, rates))
    } else {
        None
    };
    let borrow_curve = market
        .borrow_curve
        .as_ref()
        .map(|curve| {
            let origin_rate = market.borrow_rate(shift_years)?;
            let mut times = vec![0.0];
            let mut values = vec![origin_rate];
            for (time, value) in curve
                .times
                .iter()
                .copied()
                .zip(curve.values.iter().copied())
            {
                if time > shift_years {
                    times.push(time - shift_years);
                    values.push(value);
                }
            }
            Ok::<_, CbMarketError>(CurveSnapshot {
                times,
                values,
                extrapolation: curve.extrapolation,
            })
        })
        .transpose()?;
    let equity_surface = market
        .equity_surface
        .as_ref()
        .map(|surface| EquityVolSnapshot {
            valuation_date: reference_date,
            spot: surface.spot / factor,
            flat_volatility: surface.flat_volatility,
            min_time: (surface.min_time - shift_years).max(0.0),
            max_time: (surface.max_time - shift_years).max(0.0),
        });
    Ok(ConvertibleMarketSnapshot {
        valuation_date: reference_date,
        venue: market.venue,
        currency: market.currency.clone(),
        discount_curve,
        credit_curve,
        credit_recovery: market.credit_recovery,
        equity_surface,
        equity_smile: market.equity_smile.clone(),
        spot: market.spot / factor,
        dividends: market
            .dividends
            .iter()
            .filter(|dividend| dividend.date > reference_date)
            .cloned()
            .collect(),
        borrow_curve,
        liquidity: market.liquidity.clone(),
        cross_currency: market.cross_currency,
    })
}
