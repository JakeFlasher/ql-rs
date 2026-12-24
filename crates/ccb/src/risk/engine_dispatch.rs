use super::types_and_surrogate::{
    CbModel, CbPricingRequest, ConvertibleBondReport, Greeks, LatticeAdCbGreeks, ModelCapability,
    RiskRequest, SmoothAdCbGreeks, cash_to_per_100,
};
use crate::afv::{
    CoupledClausePdeResult, price_afv_pde, price_coupled_clause_afv_pde, price_ctmc_cb,
    price_heston_cb_only, price_two_factor_cb_only,
};
use crate::analytics::parity_report;
use crate::contract::CorporateAction;
use crate::diagnostics::{DiagnosticsRequest, ModelDiagnostics};
use crate::errors::{CbDataError, CbMarketError, CbPricingError};
use crate::events::{EventKind, ResolvedEvent, ResolvedEventBook};
use crate::hybrid_amc::{price_hybrid_amc_cb, price_lsmc_cb_with_slv};
use crate::lattice::{price_tf_lattice, price_willow_tree_cb};
use crate::lsmc::{LsmcConfig, price_lsmc_cb};
use crate::market::{ConvertibleMarketSnapshot, CurveSnapshot, EquityVolSnapshot};
use crate::resolve::{ResolvedConvertibleBond, ResolvedEventGrid, resolve_contract};
use ql_ad::{Dual, Dual2, Real};
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::DiscountCurve;
use ql_models::CalibratedSlvModel;
use ql_time::{BusinessDayConvention, Date, DayCounter};
use ql_vol::black_scholes_price;

fn smooth_max_lattice<T: Real>(a: T, b: T, width: f64) -> T {
    let w = width.max(1e-12);
    let diff = (a - b) / w;
    if diff.val() >= 0.0 {
        a + T::from_f64(w) * (T::one() + (-diff).exp()).ln()
    } else {
        b + T::from_f64(w) * (T::one() + diff.exp()).ln()
    }
}

fn smooth_min_lattice<T: Real>(a: T, b: T, width: f64) -> T {
    -smooth_max_lattice(-a, -b, width)
}

#[allow(clippy::too_many_arguments)]
fn eval_smooth_tf_lattice<T: Real>(
    contract: &ResolvedConvertibleBond,
    spot: T,
    sigma: T,
    rf: T,
    hazard: T,
    recovery: T,
    conv_price: T,
    steps: usize,
    smoothing_width: f64,
    carry_drain: f64,
) -> (T, T) {
    let steps = steps.max(2);
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    let dt = maturity / steps as f64;
    let put_active_at_step = (0..steps)
        .map(|step| {
            if step == 0 {
                return false;
            }
            let t_step = step as f64 * dt;
            contract.spec.spec.holder_puts.iter().any(|put| {
                let start =
                    ((put.start_date - contract.valuation_date).max(0) as f64 / 365.0) - 0.5 * dt;
                let end =
                    ((put.end_date - contract.valuation_date).max(0) as f64 / 365.0) + 0.5 * dt;
                t_step >= start && t_step <= end
            })
        })
        .collect::<Vec<_>>();
    let call_active_at_step = (0..steps)
        .map(|step| {
            if step == 0 {
                return false;
            }
            let t_step = step as f64 * dt;
            contract.spec.spec.issuer_calls.iter().any(|call| {
                let start_date = call.hard_protection_until.map_or(call.start_date, |date| {
                    date.add_days(1).max(call.start_date)
                });
                let start =
                    ((start_date - contract.valuation_date).max(0) as f64 / 365.0) - 0.5 * dt;
                let end =
                    ((call.end_date - contract.valuation_date).max(0) as f64 / 365.0) + 0.5 * dt;
                t_step >= start && t_step <= end
            })
        })
        .collect::<Vec<_>>();
    let face_scale = 100.0 / contract.spec.spec.face_per_unit.max(1e-12);
    let mut step_cash = vec![0.0; steps + 1];
    let mut step_common = vec![0.0; steps + 1];
    for event in &contract.event_book.events {
        if event.date <= contract.valuation_date
            || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        {
            continue;
        }
        let t_event = contract
            .event_grid
            .dates
            .iter()
            .zip(contract.event_grid.times.iter())
            .find(|(date, _)| **date == event.date)
            .map(|(_, time)| *time)
            .unwrap_or_else(|| (event.date - contract.valuation_date) as f64 / 365.0);
        let step = (t_event / dt).round().clamp(1.0, steps as f64) as usize;
        step_cash[step] += event.cash_amount * face_scale;
        if crate::resolve::is_common_due_cash(contract, event) {
            step_common[step] += event.cash_amount * face_scale;
        }
    }

    let call_price_100 = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| call.price * face_scale)
        .filter(|price| price.is_finite())
        .min_by(f64::total_cmp);
    let call_trigger_ratio = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let put_price_100 = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .map(|put| put.price * face_scale)
        .filter(|price| price.is_finite())
        .max_by(f64::total_cmp);
    let put_trigger_ratio = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| put.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let reset_trigger_ratio = contract
        .spec
        .spec
        .resets
        .iter()
        .filter_map(|reset| reset.trigger.map(|trigger| trigger.threshold))
        .find(|ratio| ratio.is_finite() && *ratio > 0.0);
    let reset_floor_price = contract
        .spec
        .spec
        .resets
        .iter()
        .map(|reset| reset.lower_bound)
        .find(|price| price.is_finite() && *price > 0.0);

    let sigma_floor = sigma.max_val(T::from_f64(1e-8));
    let u = (sigma_floor * dt.sqrt()).exp();
    let d = T::one() / u;
    let growth = ((rf - T::from_f64(carry_drain)) * dt).exp();
    let p = ((growth - d) / (u - d))
        .max_val(T::zero())
        .min_val(T::one());
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let df_rf = (-rf * dt).exp();
    let df_surv = (-(rf + hazard) * dt).exp();
    let df_equity = (-(rf + hazard * T::from_f64(equity_loss)) * dt).exp();
    let default_prob = T::one() - (-hazard * dt).exp();
    let principal_100 = contract.state.outstanding_principal.max(0.0) * face_scale;
    let recovery_cash = df_rf * default_prob * T::from_f64(principal_100) * recovery;
    let conversion_face =
        T::from_f64(contract.state.conversion_ratio * contract.state.conversion_price * face_scale);
    let base_ratio = conversion_face / conv_price.max_val(T::from_f64(1e-12));

    let conversion_value = |node_spot: T| {
        let effective_ratio = if let (Some(trigger_ratio), Some(floor_price)) =
            (reset_trigger_ratio, reset_floor_price)
        {
            let reset_weight = (T::from_f64(trigger_ratio) * conv_price - node_spot)
                .smooth_heaviside(T::zero(), smoothing_width);
            let reset_ratio = smooth_max_lattice(
                conversion_face / node_spot.max_val(T::from_f64(floor_price.max(1e-12))),
                base_ratio,
                smoothing_width,
            );
            base_ratio + reset_weight * reset_ratio - reset_weight * base_ratio
        } else {
            base_ratio
        };
        effective_ratio * node_spot
    };
    let node_spot =
        |step: usize, index: usize| spot * u.powf((step - index) as f64) * d.powf(index as f64);

    let terminal_cash = T::from_f64(step_cash[steps] - step_common[steps]);
    let terminal_common = T::from_f64(step_common[steps]);
    let mut values = vec![T::zero(); steps + 1];
    let mut debt = vec![T::zero(); steps + 1];
    for index in 0..=steps {
        let conversion = if contract.conversion_is_available(contract.spec.spec.maturity_date) {
            conversion_value(node_spot(steps, index))
        } else {
            T::from_f64(-1e100)
        };
        values[index] =
            smooth_max_lattice(terminal_cash, conversion, smoothing_width) + terminal_common;
        let conversion_weight =
            (conversion - terminal_cash).smooth_heaviside(T::zero(), smoothing_width);
        debt[index] = (T::one() - conversion_weight) * terminal_cash + terminal_common;
    }

    for step in (0..steps).rev() {
        for index in 0..=step {
            let expected_value = p * values[index] + (T::one() - p) * values[index + 1];
            let expected_debt = p * debt[index] + (T::one() - p) * debt[index + 1];
            let debt_cont = df_surv * expected_debt + recovery_cash;
            let value_cont = df_equity * (expected_value - expected_debt) + debt_cont;
            let node = node_spot(step, index);
            let mut adjusted_value = value_cont;
            let mut adjusted_debt = debt_cont;

            if put_active_at_step[step]
                && let Some(put_price) = put_price_100
            {
                let put_level = T::from_f64(put_price);
                let put_value = smooth_max_lattice(adjusted_value, put_level, smoothing_width);
                let put_trig = put_trigger_ratio.map_or(T::one(), |ratio| {
                    (T::from_f64(ratio) * conv_price - node)
                        .smooth_heaviside(T::zero(), smoothing_width)
                });
                let put_itm =
                    (put_level - adjusted_value).smooth_heaviside(T::zero(), smoothing_width);
                let put_ex = put_trig * put_itm;
                adjusted_value += put_trig * (put_value - adjusted_value);
                adjusted_debt += put_ex * (put_level - adjusted_debt);
            }
            if call_active_at_step[step]
                && let Some(call_price) = call_price_100
            {
                let call_level = T::from_f64(call_price);
                let call_value = smooth_min_lattice(adjusted_value, call_level, smoothing_width);
                let call_trig = call_trigger_ratio.map_or(T::one(), |ratio| {
                    (node - T::from_f64(ratio) * conv_price)
                        .smooth_heaviside(T::zero(), smoothing_width)
                });
                let call_itm =
                    (adjusted_value - call_level).smooth_heaviside(T::zero(), smoothing_width);
                let call_ex = call_trig * call_itm;
                let debt_called = smooth_min_lattice(adjusted_debt, call_level, smoothing_width);
                adjusted_value += call_trig * (call_value - adjusted_value);
                adjusted_debt += call_ex * (debt_called - adjusted_debt);
            }

            if step > 0 {
                let cash = T::from_f64(step_cash[step] - step_common[step]);
                adjusted_value += cash;
                adjusted_debt += cash;
            }
            let eligible = crate::afv::conversion_eligibility_date(
                contract,
                maturity * step as f64 / steps as f64,
            );
            let conversion = if contract.conversion_is_available(eligible) {
                conversion_value(node)
            } else {
                T::from_f64(-1e100)
            };
            let conversion_weight =
                (conversion - adjusted_value).smooth_heaviside(T::zero(), smoothing_width);
            let common = T::from_f64(step_common[step]);
            values[index] =
                smooth_max_lattice(adjusted_value, conversion, smoothing_width) + common;
            debt[index] = (T::one() - conversion_weight) * adjusted_debt + common;
        }
    }
    (values[0], debt[0])
}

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
        || spec.issuer_calls.iter().any(|x| {
            x.start_date <= contract.valuation_date && x.end_date >= contract.valuation_date
                || x.end_date >= spec.maturity_date
        })
        || spec.holder_puts.iter().any(|x| {
            x.start_date <= contract.valuation_date && x.end_date >= contract.valuation_date
                || x.end_date >= spec.maturity_date
        })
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
    if !smoothing_width.is_finite() || smoothing_width <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "smoothing width must be finite and positive".into(),
        ));
    }
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let spot_0 = market.effective_spot();
    let base_vol = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let sigma_0 = market.effective_volatility(base_vol);
    let rf_0 = -market.discount_factor(maturity).max(1e-12).ln() / maturity;
    let carry_drain = market.effective_carry_drain(rf_0, base_vol);
    let hazard_0 = market.hazard_rate(maturity * 0.5).max(0.0);
    let recovery_0 = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let conv_price_0 = contract.state.conversion_price.max(1e-12);
    if ![
        spot_0,
        base_vol,
        sigma_0,
        rf_0,
        carry_drain,
        hazard_0,
        recovery_0,
        conv_price_0,
    ]
    .iter()
    .all(|value| value.is_finite())
        || spot_0 <= 0.0
        || base_vol < 0.0
        || sigma_0 < 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "lattice market inputs are outside their finite domain".into(),
        ));
    }

    type D = Dual<6>;
    let (price, floor) = eval_smooth_tf_lattice(
        contract,
        D::variable(spot_0, 0),
        D::variable(sigma_0, 1),
        D::variable(rf_0, 2),
        D::variable(hazard_0, 3),
        D::variable(recovery_0, 4),
        D::variable(conv_price_0, 5),
        steps,
        smoothing_width,
        carry_drain,
    );
    let spot_second = eval_smooth_tf_lattice(
        contract,
        Dual2::<1>::variable(spot_0, 0),
        Dual2::<1>::from_f64(sigma_0),
        Dual2::<1>::from_f64(rf_0),
        Dual2::<1>::from_f64(hazard_0),
        Dual2::<1>::from_f64(recovery_0),
        Dual2::<1>::from_f64(conv_price_0),
        steps,
        smoothing_width,
        carry_drain,
    );
    let sigma_second = eval_smooth_tf_lattice(
        contract,
        Dual2::<1>::from_f64(spot_0),
        Dual2::<1>::variable(sigma_0, 0),
        Dual2::<1>::from_f64(rf_0),
        Dual2::<1>::from_f64(hazard_0),
        Dual2::<1>::from_f64(recovery_0),
        Dual2::<1>::from_f64(conv_price_0),
        steps,
        smoothing_width,
        carry_drain,
    );
    let result = LatticeAdCbGreeks {
        total_price: price.val,
        bond_floor: floor.val,
        equity_option_value: (price.val - floor.val).max(0.0),
        delta: price.d[0],
        gamma: spot_second.0.d2[0][0],
        vega: price.d[1],
        volga: sigma_second.0.d2[0][0],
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

pub fn smooth_ad_cb_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    smoothing_width: f64,
) -> Result<SmoothAdCbGreeks, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if !smoothing_width.is_finite() || smoothing_width <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "smoothing width must be finite and positive".into(),
        ));
    }
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let sigma_value = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let rf_value = if maturity > 0.0 {
        -market.discount_factor(maturity).max(1e-12).ln() / maturity
    } else {
        0.0
    };
    let hazard_value = market.hazard_rate(maturity * 0.5).max(0.0);
    let recovery_value = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let borrow_value = market
        .borrow_rate(maturity * 0.5)
        .map_err(CbPricingError::Market)?;
    let spot_value = market.effective_spot();
    let conv_price_value = contract.state.conversion_price;
    if ![
        spot_value,
        sigma_value,
        rf_value,
        hazard_value,
        recovery_value,
        borrow_value,
        conv_price_value,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spot_value <= 0.0
        || sigma_value < 0.0
        || conv_price_value <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "smooth AD market inputs are outside their finite domain".into(),
        ));
    }
    type D = Dual<6>;
    let spot = D::variable(spot_value, 0);
    let sigma = D::variable(sigma_value, 1);
    let rf = D::variable(rf_value, 2);
    let hazard = D::variable(hazard_value, 3);
    let recovery = D::variable(recovery_value, 4);
    let conversion_price = D::variable(conv_price_value, 5);
    let discount = (-rf * maturity).exp();
    let survival = (-hazard * maturity).exp();
    let mut bond_leg = D::zero();
    let mut redemption_cash = 0.0_f64;
    for event in &contract.event_book.events {
        if event.date > contract.valuation_date
            && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        {
            let t_event = (event.date - contract.valuation_date) as f64 / 365.0;
            bond_leg +=
                D::from_f64(event.cash_amount) * (-rf * t_event).exp() * (-hazard * t_event).exp();
            if matches!(event.kind, EventKind::Redemption) {
                redemption_cash += event.cash_amount;
            }
        }
    }
    let principal = contract.state.outstanding_principal.max(0.0);
    let recovery_leg = D::from_f64(principal) * recovery * (D::one() - survival) * discount;
    let straight_bond_floor = bond_leg + recovery_leg;

    let mut put_floor_pv: Option<D> = None;
    let mut max_put_cash = 0.0_f64;
    let mut call_ceiling = f64::INFINITY;
    for event in &contract.event_book.events {
        if event.date <= contract.valuation_date {
            continue;
        }
        match event.kind {
            EventKind::HolderPut { price, .. } if price.is_finite() && price > 0.0 => {
                max_put_cash = max_put_cash.max(price);
                let t_put = ((event.date - contract.valuation_date) as f64 / 365.0).min(maturity);
                let surv_put = (-hazard * t_put).exp();
                let df_put = (-rf * t_put).exp();
                let pv = D::from_f64(price) * df_put * surv_put
                    + D::from_f64(principal) * recovery * (D::one() - surv_put) * df_put;
                put_floor_pv = Some(match put_floor_pv {
                    Some(prev) => smooth_max(prev, pv, smoothing_width),
                    None => pv,
                });
            }
            EventKind::IssuerCall { price, .. } if price.is_finite() && price > 0.0 => {
                call_ceiling = call_ceiling.min(price);
            }
            _ => {}
        }
    }
    let bond_floor = match put_floor_pv {
        Some(put_pv) => smooth_max(straight_bond_floor, put_pv, smoothing_width),
        None => straight_bond_floor,
    };

    let expiry = D::from_f64(maturity);
    let borrow = D::from_f64(borrow_value);
    let ratio = D::from_f64(contract.state.conversion_ratio * contract.state.conversion_price)
        / conversion_price.max_val(D::from_f64(1e-12));
    let conversion = ratio * spot;
    let terminal_bond_cash = if redemption_cash > 0.0 {
        redemption_cash
    } else {
        principal.max(contract.spec.spec.face_per_unit)
    }
    .max(max_put_cash)
    .max(1e-12);
    let effective_strike = D::from_f64(terminal_bond_cash) / ratio;
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let equity_survival = (-hazard * D::from_f64(equity_loss * maturity)).exp();
    let call_per_share =
        black_scholes_price(spot, effective_strike, sigma, expiry, rf, borrow, true);
    let european_cb = bond_floor + equity_survival * (ratio * call_per_share);
    let uncalled = smooth_max(european_cb, conversion, smoothing_width);
    let result = if call_ceiling.is_finite() {
        let capped = smooth_min(uncalled, D::from_f64(call_ceiling), smoothing_width);
        smooth_max(capped, conversion, smoothing_width)
    } else {
        uncalled
    };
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
    market.validate_for_pricing()?;
    if market.valuation_date != contract.valuation_date {
        return Err(CbPricingError::InvalidRequest(
            "market and resolved contract valuation dates must match".into(),
        ));
    }
    if market.venue != contract.spec.spec.venue || market.currency != contract.spec.spec.currency {
        return Err(CbPricingError::InvalidRequest(
            "market venue/currency must match the resolved contract".into(),
        ));
    }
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
    request.risk.validate()?;
    let (model_price, bond_floor, equity_value, diagnostics) =
        price(contract, market, &request.diagnostics)?;
    if !model_price.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let parity = contract.state.conversion_ratio * market.effective_spot()
        / contract.spec.spec.face_per_unit
        * 100.0;
    let premium = cash_to_per_100(contract, model_price) - parity;
    if !parity.is_finite() || !premium.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let capability = match diagnostics.capability.status {
        crate::diagnostics::CapabilityStatus::Supported => ModelCapability::Exact,
        crate::diagnostics::CapabilityStatus::Approximation => ModelCapability::Approximate,
        crate::diagnostics::CapabilityStatus::UnsupportedClause
        | crate::diagnostics::CapabilityStatus::UnsupportedInstrumentClass
        | crate::diagnostics::CapabilityStatus::MissingMarketInput
        | crate::diagnostics::CapabilityStatus::ResourceLimit => ModelCapability::Unsupported,
    };
    let mut report = ConvertibleBondReport {
        fair_value: Some(model_price),
        model_price,
        parity,
        premium,
        bond_floor,
        equity_value,
        greeks: Greeks::default(),
        diagnostics,
        parity_report: request
            .clean_price
            .map(|price| parity_report(contract, market, price)),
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

pub(crate) fn bump_greeks_with(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    risk: &RiskRequest,
    base: f64,
    price: &impl Fn(&ResolvedConvertibleBond, &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError>,
) -> Result<Greeks, CbPricingError> {
    risk.validate()?;
    let require_span = |span: f64, name: &str| {
        if span.is_finite() && span > 0.0 {
            Ok(())
        } else {
            Err(CbPricingError::InvalidRequest(format!(
                "{name} bump has no finite positive realized span"
            )))
        }
    };
    let spot_up_market = bump_spot(market, risk.spot_bump);
    let spot_down_market = bump_spot(market, -risk.spot_bump);
    let spot_span = spot_up_market.spot - spot_down_market.spot;
    require_span(spot_span, "spot")?;
    let up_spot = price(contract, &spot_up_market)?;
    let down_spot = price(contract, &spot_down_market)?;
    let spot_step = 0.5 * spot_span;
    let delta = (up_spot - down_spot) / (2.0 * spot_step);
    let gamma = (up_spot - 2.0 * base + down_spot) / (spot_step * spot_step);
    let vol_up_market = market.with_parallel_vol_shift(risk.vol_bump)?;
    let vol_down_market = market.with_parallel_vol_shift(-risk.vol_bump)?;
    let vol_up = vol_up_market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let vol_down = vol_down_market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let vol_span = vol_up - vol_down;
    require_span(vol_span, "volatility")?;
    let up_vol = price(contract, &vol_up_market)?;
    let down_vol = price(contract, &vol_down_market)?;
    let vega = (up_vol - down_vol) / vol_span;
    let rate_denom = 2.0 * risk.rate_bump;
    let rate_up_market = bump_discount(market, risk.rate_bump);
    let rate_down_market = bump_discount(market, -risk.rate_bump);
    let discount_span = rate_down_market
        .discount_curve
        .discounts
        .iter()
        .zip(&rate_up_market.discount_curve.discounts)
        .map(|(down, up)| down - up)
        .fold(0.0, f64::max);
    require_span(discount_span, "rate")?;
    let up_rate = price(contract, &rate_up_market)?;
    let down_rate = price(contract, &rate_down_market)?;
    let rho = (up_rate - down_rate) / rate_denom;
    let credit_down_bump = parallel_credit_down_bump(market, risk.credit_bump);
    let credit_up_market = bump_credit(market, risk.credit_bump);
    let credit_down_market = bump_credit(market, -credit_down_bump);
    let credit_up = credit_up_market.credit_curve.as_ref().ok_or_else(|| {
        CbPricingError::Market(CbMarketError::MissingMarketInput("credit curve".into()))
    })?;
    let credit_down = credit_down_market.credit_curve.as_ref().ok_or_else(|| {
        CbPricingError::Market(CbMarketError::MissingMarketInput("credit curve".into()))
    })?;
    let credit_span = credit_up
        .hazard_rates
        .iter()
        .zip(&credit_down.hazard_rates)
        .map(|(up, down)| up - down)
        .fold(0.0, f64::max);
    require_span(credit_span, "credit")?;
    let up_credit = price(contract, &credit_up_market)?;
    let down_credit = price(contract, &credit_down_market)?;
    let cs01 = (up_credit - down_credit) / (risk.credit_bump + credit_down_bump);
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
    if claims_settled(contract) {
        return Ok(0.0);
    }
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
    bumped.spot *= 1.0 + relative;
    if let Some(surface) = &mut bumped.equity_surface {
        surface.spot = bumped.spot;
    }
    bumped
}

fn bump_discount(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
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

pub(super) fn bump_credit_node(
    market: &ConvertibleMarketSnapshot,
    node: usize,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some(rate) = bumped
        .credit_curve
        .as_mut()
        .and_then(|curve| curve.hazard_rates.get_mut(node))
    {
        *rate = (*rate + bump).max(0.0);
    }
    bumped
}

pub(super) fn parallel_credit_down_bump(market: &ConvertibleMarketSnapshot, bump: f64) -> f64 {
    market.credit_curve.as_ref().map_or(0.0, |curve| {
        curve.hazard_rates.iter().copied().fold(bump, f64::min)
    })
}

pub(super) fn recovery_bump_span(base: f64, bump: f64) -> f64 {
    (base + bump).min(1.0) - (base - bump).max(0.0)
}

pub(super) fn bump_recovery(
    market: &ConvertibleMarketSnapshot,
    base: f64,
    bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    bumped.credit_recovery = Some((base + bump).clamp(0.0, 1.0));
    bumped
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

pub(super) fn bump_conversion_price(
    contract: &ResolvedConvertibleBond,
    bump: f64,
) -> ResolvedConvertibleBond {
    let mut bumped = contract.clone();
    bumped.state.conversion_price = (bumped.state.conversion_price + bump).max(1e-8);
    bumped.state.conversion_ratio = contract.state.conversion_ratio
        * (contract.state.conversion_price / bumped.state.conversion_price);
    bumped
}

fn smooth_max<T: Real>(a: T, b: T, width: f64) -> T {
    smooth_max_lattice(a, b, width)
}

fn smooth_min<T: Real>(a: T, b: T, width: f64) -> T {
    -smooth_max(-a, -b, width)
}

pub(super) fn risk_free_bond_value(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> f64 {
    contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        })
        .map(|event| {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            event.cash_amount * market.discount_factor(time)
        })
        .sum::<f64>()
}

pub(super) fn credit_discounted_bond_floor(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> f64 {
    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let mut floor = contract
        .event_book
        .events
        .iter()
        .filter(|event| {
            event.date > contract.valuation_date
                && matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        })
        .map(|event| {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            event.cash_amount * market.discount_factor(time) * market.survival_probability(time)
        })
        .sum::<f64>();
    let maturity = contract.event_grid.times.last().copied().unwrap_or(0.0);
    // Recovery is paid on the notional outstanding after every principal
    // event effective at maturity, not on the valuation-date snapshot.
    let maturity_principal = contract.outstanding_principal_after_events_at(maturity);
    floor += maturity_principal
        * recovery
        * market.discount_factor(maturity)
        * (1.0 - market.survival_probability(maturity));
    floor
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
    let shifted = roll_lifecycle(contract, days, Some(market.effective_spot()), false)?.contract;
    if claims_settled(&shifted) {
        return Ok(0.0);
    }
    let rolled = shift_market(market, days, f64::from(days) / 365.0)?;
    price(&shifted, &rolled)
}

fn closed_lifecycle(contract: &ResolvedConvertibleBond) -> bool {
    contract.state.has_no_principal()
        && contract.event_grid.dates.is_empty()
        && contract.payment_dates.is_empty()
}

pub(super) fn claims_settled(contract: &ResolvedConvertibleBond) -> bool {
    closed_lifecycle(contract)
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
pub fn try_roll_cb_lifecycle(
    contract: &ResolvedConvertibleBond,
    shift_days: i32,
    cum_action_spot: Option<f64>,
) -> Result<CbLifecycleRoll, CbPricingError> {
    roll_lifecycle(contract, shift_days, cum_action_spot, true)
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
    finish_lifecycle_roll(contract, rolled, lifecycle_cutoff(contract, valuation_date))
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
) -> Result<CbLifecycleRoll, CbPricingError> {
    if closed_lifecycle(original) {
        let mut contract = original.clone();
        contract.valuation_date = rolled.valuation_date;
        return Ok(CbLifecycleRoll {
            contract,
            paid_cash: 0.0,
        });
    }
    let paid_cash = lifecycle_paid_cash(original, &rolled, cutoff)?;
    let closed = rolled.valuation_date > original.valuation_date
        && (cutoff.is_some() || claims_settled(&rolled));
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
    let mut changed = closed;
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
            rolled.event_book.conflict_policy.clone(),
        )?;
        rolled.state.event_version = rolled.event_book.version.clone();
    }
    Ok(CbLifecycleRoll {
        contract: rolled,
        paid_cash,
    })
}

fn lifecycle_cutoff(contract: &ResolvedConvertibleBond, date: Date) -> Option<&ResolvedEvent> {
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
) -> Result<f64, CbPricingError> {
    let events = &contract.event_book.events;
    let date = rolled.valuation_date;
    let replayed = &rolled.event_book.events;
    let through = cutoff.map_or(date, |e| e.date);
    let mandatory = cutoff.is_some_and(|e| matches!(e.kind, EventKind::MandatoryConversion));
    if mandatory && date > contract.valuation_date {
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
                if cutoff.is_some_and(|end| matches!(end.kind, EventKind::Default))
                    && e.date == through =>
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
                crate::resolve::default_recovery_with_coupon(contract, through, recovery) * scale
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
    require_observation_history: bool,
) -> Result<CbLifecycleRoll, CbPricingError> {
    if shift_days < 0 {
        return Err(CbPricingError::InvalidRequest(
            "backward lifecycle roll requires history".into(),
        ));
    }
    if shift_days == 0 {
        return Ok(CbLifecycleRoll {
            contract: contract.clone(),
            paid_cash: 0.0,
        });
    }
    let valuation_date = contract.valuation_date.add_days(shift_days);
    let cutoff = lifecycle_cutoff(contract, valuation_date);
    let through = cutoff.map_or(valuation_date, |e| e.date.max(contract.valuation_date));
    let clauses = &contract.spec.spec;
    if require_observation_history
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
    let mut payment_dates = Vec::with_capacity(contract.payment_dates.len());
    let mut payment_times = Vec::with_capacity(contract.payment_dates.len());
    let mut coupon_amounts = Vec::with_capacity(contract.payment_dates.len());
    let mut outstanding_principal = Vec::with_capacity(contract.payment_dates.len());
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
                || (!require_observation_history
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
    finish_lifecycle_roll(contract, rolled, cutoff)
}

pub(super) fn shift_market(
    market: &ConvertibleMarketSnapshot,
    shift_days: i32,
    shift_years: f64,
) -> Result<ConvertibleMarketSnapshot, CbPricingError> {
    let reference_date = market.valuation_date.add_days(shift_days);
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
            spot: surface.spot,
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
        spot: market.spot,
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
