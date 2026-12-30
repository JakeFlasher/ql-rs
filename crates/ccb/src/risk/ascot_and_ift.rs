use super::engine_dispatch::{report_quotes, rolled_price_with, shift_market, try_price_cb};
use super::types_and_surrogate::{
    AscotValuationReport, CbPricingRequest, ConvertibleBondReport, Greeks, cash_to_per_100,
    per_100_to_cash, validate_theta_days,
};
use crate::afv::AfvPdeConfig;
use crate::contract::{CorporateAction, TriggerDirection, TriggerRule};
use crate::diagnostics::DiagnosticsRequest;
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::EventKind;
use crate::lattice::{TfLatticeConfig, price_tf_lattice};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ClauseOwner, ResolvedConvertibleBond, clause_owner};
use ql_credit::SurvivalProbabilityCurve;
use ql_math::brent_solve;
use ql_time::BusinessDayConvention;
use serde::{Deserialize, Serialize};

/// Decompose the marked CB, including any unpaid opening coupon or principal.
pub fn price_convertible_asset_swap(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    funding_spread_bps: f64,
) -> Result<AscotValuationReport, CbPricingError> {
    if !funding_spread_bps.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "funding spread must be finite".into(),
        ));
    }
    let report = try_price_cb(contract, market, request)?;
    let mut risk_free_bond_value = 0.0;
    let mut credit_bond_floor = 0.0;
    let mut credit_drag = 0.;
    let recovery = contract.effective_recovery_rate(market);
    let mut recall_floor_price = f64::INFINITY;
    for event in contract.live_events() {
        if let EventKind::IssuerCall { price, .. } = event.kind {
            recall_floor_price = recall_floor_price.min(contract.frozen_notice_price(event, price));
        }
        if !matches!(event.kind, EventKind::Coupon | EventKind::Redemption) {
            continue;
        }
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        let discount = market.discount_factor(time);
        let hazard = market
            .credit_curve
            .as_ref()
            .map_or(0., |c| c.integrated_hazard(0., time));
        let default = -(-hazard).exp_m1();
        let pv = event.cash_amount * discount;
        risk_free_bond_value += pv;
        let recovered = if matches!(event.kind, EventKind::Redemption) {
            // Recover each principal tranche at its own due date, excluding premium.
            contract.redemption_principal(event, time) * recovery
        } else {
            0.
        };
        credit_bond_floor += pv * (-hazard).exp() + recovered * discount * default;
        credit_drag += (event.cash_amount - recovered) * discount * default;
    }
    let recall_floor_price = if recall_floor_price.is_finite() {
        recall_floor_price.max(report.bond_floor)
    } else {
        report.bond_floor
    };
    let ascot_option_value = (report.model_price - report.bond_floor).max(0.0);
    let asset_swap_spread_bps = if credit_bond_floor > 0. {
        credit_drag / credit_bond_floor * 10_000.0 + funding_spread_bps
    } else {
        funding_spread_bps
    };
    let implied_leverage =
        report.model_price / ascot_option_value.max(per_100_to_cash(contract, 1e-6));
    if ![
        risk_free_bond_value,
        credit_bond_floor,
        recall_floor_price,
        ascot_option_value,
        asset_swap_spread_bps,
        implied_leverage,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(AscotValuationReport {
        model_price: report.model_price,
        risk_free_bond_value,
        bond_floor: report.bond_floor,
        credit_bond_floor,
        credit_discounted_bond_floor: credit_bond_floor,
        credit_bond_leg_value: credit_bond_floor,
        ascot_option_value,
        recall_floor_price,
        asset_swap_spread_bps,
        implied_leverage,
    })
}

struct LoweredConvertibleMarket {
    conversion_ratio: f64,
    spot: f64,
    vol: f64,
    maturity: f64,
    rate: f64,
    div_yield: f64,
    recovery_rate: f64,
    redemption_cash: f64,
}

fn coupon_cashflows(contract: &ResolvedConvertibleBond) -> impl Iterator<Item = (f64, f64)> + '_ {
    contract
        .event_book
        .events
        .chunk_by(|a, b| a.date == b.date)
        .filter_map(|day| {
            let days = day[0].date - contract.valuation_date;
            if days <= 0 {
                return None;
            }
            let cash = day
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Coupon))
                .map(|e| e.cash_amount)
                .reduce(|a, b| a + b)?;
            Some((days as f64 / 365., cash))
        })
}

fn annual_coupon(cash: f64, face: f64, years: f64) -> Result<f64, CbPricingError> {
    use ql_ad::ScaledJetCoeff as Wide;
    let rate = (Wide::from_f64(cash) / (Wide::from_f64(face) * years)).to_f64();
    if rate.is_finite() {
        Ok(rate)
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

struct ExerciseTerms {
    call: Option<f64>,
    put: Option<f64>,
    call_above: Option<f64>,
    put_below: Option<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum ScalarEngine {
    StepUp,
    StepUpWithPolicy,
    Afv,
}

fn threshold(rule: TriggerRule, strike: f64, upper: bool) -> Result<f64, CbPricingError> {
    let spot = rule.threshold * strike;
    let threshold = match (rule.direction, upper) {
        (TriggerDirection::AtLeast, true) | (TriggerDirection::Less, false) => spot,
        (TriggerDirection::Greater, true) | (TriggerDirection::AtMost, false) => spot.next_up(),
        _ => {
            return Err(CbPricingError::UnsupportedClause(
                "fixed-income bridge requires an upper call or lower put/reset trigger".into(),
            ));
        }
    };
    if threshold.is_finite() {
        Ok(threshold)
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

fn exercise_terms(
    contract: &ResolvedConvertibleBond,
    engine: ScalarEngine,
) -> Result<ExerciseTerms, CbPricingError> {
    // First legal decision of the first remaining window in contract order.
    let mut call = None;
    let mut put = None;
    for event in contract.live_events() {
        let (price, trigger) = match event.kind {
            EventKind::IssuerCall { price, trigger, .. }
            | EventKind::HolderPut { price, trigger, .. } => (price, trigger),
            _ => continue,
        };
        let (index, window) = match clause_owner(contract, event)? {
            ClauseOwner::Call(i) => (i, &mut call),
            ClauseOwner::Put(i) => (i, &mut put),
            ClauseOwner::Reset(_) => continue,
        };
        if window.is_none_or(|(previous, _, _)| index < previous) {
            *window = Some((index, price, trigger));
        }
    }
    let strike = contract.state.conversion_price;
    let mut terms = ExerciseTerms {
        call: call.map(|(_, price, _)| price),
        put: put.map(|(_, price, _)| price),
        call_above: call
            .and_then(|(_, _, rule)| rule)
            .map(|r| threshold(r, strike, true))
            .transpose()?,
        put_below: put
            .and_then(|(_, _, rule)| rule)
            .map(|r| threshold(r, strike, false))
            .transpose()?,
    };
    if engine == ScalarEngine::Afv && terms.put_below.is_some() {
        return Err(CbPricingError::UnsupportedClause(
            "generic AFV cannot represent a conditional put".into(),
        ));
    }
    // AFV applies its put last. Step-up applies its call last. A permanent
    // senior right can be encoded by clipping the subordinate cash strike.
    let put_first = contract.event_book.conflict_policy.put_precedes_call();
    let fixed_put_first = match engine {
        ScalarEngine::Afv => true,
        ScalarEngine::StepUp => false,
        ScalarEngine::StepUpWithPolicy => return Ok(terms),
    };
    if let (Some(call), Some(put)) = (terms.call, terms.put)
        && put > call
        && put_first != fixed_put_first
        && terms.call_above.unwrap_or(0.) < terms.put_below.unwrap_or(f64::INFINITY)
    {
        if put_first && terms.put_below.is_none() {
            terms.call = Some(put);
        } else if !put_first && terms.call_above.is_none() {
            terms.put = Some(call);
        } else {
            return Err(CbPricingError::UnsupportedClause(
                "generic exercise ordering cannot preserve a conditional senior right".into(),
            ));
        }
    }
    Ok(terms)
}

fn scalar_conversion_ratio(contract: &ResolvedConvertibleBond) -> Result<f64, CbPricingError> {
    let terms = &contract.spec.spec.conversion;
    for event in contract.live_events() {
        match event.kind {
            EventKind::Default => {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot enforce a dated default".into(),
                ));
            }
            EventKind::Coupon
                if event.date == contract.valuation_date && event.cash_amount != 0. =>
            {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot pay an opening coupon".into(),
                ));
            }
            EventKind::IssuerCall { .. }
                if terms.window_end >= contract.valuation_date
                    && !contract.conversion_is_available(event.date) =>
            {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot suppress exchange at an ineligible call".into(),
                ));
            }
            EventKind::MandatoryConversion => {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot enforce a mandatory exchange".into(),
                ));
            }
            EventKind::MakeWhole
                if contract.elective_conversion_on(event.date, None)
                    && (contract.make_whole_ratio(event.date)? != 0. || event.cash_amount > 0.) =>
            {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot change conversion terms on the award date".into(),
                ));
            }
            _ => {}
        }
    }
    if terms.window_end < contract.valuation_date {
        return Ok(0.);
    }
    // Test the last potentially accruing election of each period. A flag
    // alone does not imply a cash payment, e.g. after the ex-coupon date.
    if terms.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        let start = contract.valuation_date.max(terms.window_start);
        for coupon in &contract.coupons {
            let cutoff = coupon.ex_coupon_date.unwrap_or(coupon.payment_date);
            let date = terms.window_end.min(cutoff.add_days(-1));
            if date >= start
                && date > coupon.accrual_start
                && contract.elective_conversion_on(date, None)
                && contract.conversion_accrual(date) != 0.
            {
                return Err(CbPricingError::UnsupportedClause(
                    "fixed-income bridge cannot pay accrued interest on conversion".into(),
                ));
            }
        }
    }
    Ok(contract.state.conversion_ratio)
}

fn lower_convertible_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<LoweredConvertibleMarket, CbPricingError> {
    contract.validate_market_identity(market)?;
    crate::pide::require_immediate_conversion(contract)?;
    let spec = &contract.spec.spec;
    if spec.transfer_restrictions.restricted
        || spec
            .transfer_restrictions
            .conversion_lockup_until
            .is_some_and(|date| date >= contract.valuation_date)
        || spec
            .conversion
            .suspension_windows
            .iter()
            .any(|window| window.end_date >= contract.valuation_date)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent transfer restrictions, lockups or suspensions"
                .into(),
        ));
    }
    if spec.issuer_calls.iter().any(|call| {
        call.hard_protection_until
            .is_some_and(|date| date >= contract.valuation_date)
            || call
                .call_waivers
                .iter()
                .any(|window| window.end_date >= contract.valuation_date)
    }) {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent future call protection or waivers".into(),
        ));
    }
    if spec
        .corporate_actions
        .iter()
        .any(|action| matches!(action, CorporateAction::PartialRedemption { .. }))
        || contract.state.outstanding_principal != spec.face_per_unit
    {
        return Err(CbPricingError::UnsupportedClause(
            "fixed-income bridge cannot represent partial redemptions".into(),
        ));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    let spot = market.effective_spot();
    let vol = market.effective_volatility(base_sigma);
    let maturity = contract.pricing_horizon();
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "resolved convertible maturity must be finite and positive".into(),
        ));
    }
    let rate = market.instantaneous_rate(0.0, maturity);
    let div_yield = market.average_carry_drain(maturity, rate, base_sigma)?;
    let recovery_rate = contract.effective_recovery_rate(market);
    // The resolver already deducted any final coupon included in the quote.
    let redemption_cash = contract
        .event_book
        .events
        .iter()
        .find(|e| e.date > contract.valuation_date && matches!(e.kind, EventKind::Redemption))
        .ok_or_else(|| {
            CbPricingError::UnsupportedClause(
                "fixed-income bridge requires a live redemption".into(),
            )
        })?
        .cash_amount;
    if !redemption_cash.is_finite() || !spot.is_finite() || !vol.is_finite() || !rate.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(LoweredConvertibleMarket {
        conversion_ratio: scalar_conversion_ratio(contract)?,
        redemption_cash,
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    })
}

/// Lower a resolved convertible-bond contract and its market observables into
/// the generic fixed-income step-up convertible engine.  This adapter keeps
/// the contract resolver as the single source of truth for dated cashflows
/// while exposing the scalar parameters consumed by the generic AD kernel.
/// Uses the first resolved prices of the first remaining call and put as
/// undated rights. Triggers become one-close tests in the scalar model.
/// A conditional priority conflict that cannot be encoded is unsupported.
/// A dated default, positive delivery lag, unpaid opening coupon, live
/// mandatory exchange, payable make-whole award or conversion accrual
/// returns [`CbPricingError::UnsupportedClause`]. Calls outside a still-live
/// exchange window are unsupported. An expired window leaves debt with
/// no conversion or reset.
/// Use [`price_with_ql_step_up_ad_bridge`] for coupons earned before exercise.
/// The Goldman Sachs discount uses the loss-adjusted hazard as credit spread.
///
/// The separate debt rollback cannot encode positive hazard at exactly 100%
/// recovery. It returns `UnsupportedClause` in that case. Goldman Sachs
/// discounting remains available at zero loss given default.
pub fn to_ql_step_up_convertible_spec(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
) -> Result<ql_fixed_income::StepUpConvertibleBondSpec<f64>, CbPricingError> {
    lower_step_up(
        contract,
        market,
        dilution,
        reset_floor_conversion_price,
        use_goldman_sachs_discounting,
        ScalarEngine::StepUp,
    )
}

fn lower_step_up(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
    engine: ScalarEngine,
) -> Result<ql_fixed_income::StepUpConvertibleBondSpec<f64>, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(terms) = dilution {
        terms.validate()?;
    }
    let LoweredConvertibleMarket {
        conversion_ratio,
        redemption_cash,
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let hazard = market.average_hazard_rate(0.0, maturity);
    // The separate debt rollback needs survival at the full hazard. The
    // Goldman Sachs rate needs the loss-adjusted spread instead.
    let credit_spread = if use_goldman_sachs_discounting || hazard == 0. {
        hazard
    } else if recovery_rate < 1. {
        hazard / (1. - recovery_rate)
    } else {
        return Err(CbPricingError::UnsupportedClause(
            "step-up debt rollback cannot encode positive hazard with full recovery".into(),
        ));
    };
    if !credit_spread.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let face_value = contract.state.outstanding_principal;

    let mut coupon_times = Vec::new();
    let mut coupon_rates = Vec::new();
    let mut previous_time = 0.0;
    let maturity_redemption_pct = cash_to_per_100(contract, redemption_cash);
    if !maturity_redemption_pct.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    for (time, cash) in coupon_cashflows(contract) {
        let rate = annual_coupon(cash, face_value, time - previous_time)?;
        coupon_times.push(time);
        coupon_rates.push(rate);
        previous_time = time;
    }

    let exercise = exercise_terms(contract, engine)?;
    let mut reset_trigger_spot = None;
    if conversion_ratio > 0. {
        for reset in &contract.spec.spec.resets {
            let date = contract
                .calendar
                .adjust(reset.effective_date, BusinessDayConvention::Following)?;
            if contract.live_event_date(date) {
                reset_trigger_spot = reset
                    .trigger
                    .map(|r| threshold(r, contract.state.conversion_price, false))
                    .transpose()?;
                break;
            }
        }
    }
    let dilution_ratio = dilution.map_or(0., |terms| terms.new_to_existing(conversion_ratio));
    if !dilution_ratio.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }

    Ok(ql_fixed_income::StepUpConvertibleBondSpec {
        spot,
        conversion_ratio,
        face_value,
        coupon_rates,
        coupon_times,
        maturity_redemption_pct,
        maturity,
        rate,
        div_yield,
        credit_spread,
        recovery_rate,
        vol,
        call_price: exercise.call,
        soft_call_trigger_spot: exercise.call_above,
        put_price: exercise.put,
        put_trigger_spot: exercise.put_below,
        reset_trigger_spot,
        reset_floor_conversion_price,
        dilution_ratio,
        use_goldman_sachs_discounting,
    })
}

/// Lower a resolved contract to the generic Ayache--Forsyth--Vetzal PDE
/// specification.  JDCEV's credit elasticity is represented with the sign
/// convention used by the generic engine (`lambda = lambda_0 exp(-eta x)`).
/// Uses the first resolved prices of the first remaining call and put as
/// undated rights. The generic PDE supports an upper spot trigger for a
/// call. Conditional puts and unrepresentable exercise priorities return
/// [`CbPricingError::UnsupportedClause`].
/// Conversion eligibility and unsupported payments follow
/// [`to_ql_step_up_convertible_spec`].
/// Its face is the resolved redemption after any inclusive coupon deduction.
/// It spreads future coupon cash over the remaining life and freezes local
/// volatility at spot. The power hazard is anchored there, without node caps.
pub fn to_ql_afv_convertible_spec(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jdcev: Option<&crate::market::JdcevParams>,
) -> Result<ql_fixed_income::AfvConvertibleBondSpec<f64>, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(params) = jdcev {
        params.validate().map_err(CbPricingError::Market)?;
    }
    let LoweredConvertibleMarket {
        conversion_ratio,
        redemption_cash,
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let face_value = redemption_cash;
    if face_value <= 0. {
        return Err(CbPricingError::UnsupportedClause(
            "generic AFV requires positive redemption cash".into(),
        ));
    }
    let coupon_rate = annual_coupon(
        coupon_cashflows(contract).map(|(_, cash)| cash).sum(),
        face_value,
        maturity,
    )?;
    let bond_recovery_rate = ql_math::scaled_math::mul_ratio(
        recovery_rate,
        contract.state.outstanding_principal,
        face_value,
    );
    if !bond_recovery_rate.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let hazard = market.average_hazard_rate(0., maturity);
    let (vol, base_hazard_rate, hazard_equity_elasticity) = match jdcev {
        Some(params) => (
            params.local_volatility(spot, vol),
            params.local_hazard(spot, hazard),
            -params.hazard_equity_elasticity,
        ),
        None => (vol, hazard, 0.),
    };
    if !base_hazard_rate.is_finite() || !vol.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let exercise = exercise_terms(contract, ScalarEngine::Afv)?;
    Ok(ql_fixed_income::AfvConvertibleBondSpec {
        spot,
        conversion_ratio,
        face_value,
        coupon_rate,
        maturity,
        rate,
        div_yield,
        vol,
        base_hazard_rate,
        hazard_equity_elasticity,
        equity_loss_on_default_eta: contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0),
        bond_recovery_rate,
        call_price: exercise.call,
        soft_call_trigger_spot: exercise.call_above,
        put_price: exercise.put,
    })
}

/// Price a lowered contract with the generic step-up lattice and return its
/// value together with six forward-mode AD sensitivities to the lowered
/// inputs, including effective spot and volatility. Uses the same scalar
/// schedule as [`to_ql_step_up_convertible_spec`] with the dated contract's
/// coupon entitlement and priority even for conditional rights. The engine
/// requires a dilution ratio in `[0, 0.95]`.
pub fn price_with_ql_step_up_ad_bridge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
    steps: usize,
) -> Result<(ql_fixed_income::StepUpConvertibleValuation<f64>, [f64; 6]), CbPricingError> {
    let spec = lower_step_up(
        contract,
        market,
        dilution,
        reset_floor_conversion_price,
        use_goldman_sachs_discounting,
        ScalarEngine::StepUpWithPolicy,
    )?;
    ql_fixed_income::try_step_up_convertible_greeks_dual6_with_policy(
        &spec,
        steps.max(1),
        ql_fixed_income::StepUpExercisePolicy {
            coupon_before_conversion: true,
            put_precedes_call: contract.event_book.conflict_policy.put_precedes_call(),
        },
    )
    .map_err(|error| match error {
        ql_fixed_income::ConvertibleBondError::InvalidInput(reason) => {
            CbPricingError::InvalidRequest(reason.into())
        }
        ql_fixed_income::ConvertibleBondError::NonFiniteValue => CbPricingError::NonFiniteResult,
    })
}

/// Chinese domestic credit-rating buckets used by the JLT migration model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CreditRatingBucket {
    Aaa = 0,
    AaPlus = 1,
    Aa = 2,
    AaMinus = 3,
    APlus = 4,
    Default = 5,
}

impl CreditRatingBucket {
    pub const ALL: [Self; 6] = [
        Self::Aaa,
        Self::AaPlus,
        Self::Aa,
        Self::AaMinus,
        Self::APlus,
        Self::Default,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Annual rating transition probabilities and state credit spreads for JLT
/// continuous-time conversion and multi-state valuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatingMigrationMatrixSpec {
    pub annual_transition_probabilities: [[f64; 6]; 6],
    pub state_credit_spreads_bps: [f64; 5],
    pub initial_rating: CreditRatingBucket,
    pub risk_neutral_drift_multiplier: f64,
}

impl RatingMigrationMatrixSpec {
    pub fn china_ccxi_standard(initial_rating: CreditRatingBucket) -> Self {
        Self {
            annual_transition_probabilities: [
                [0.9450, 0.0420, 0.0090, 0.0025, 0.0010, 0.0005],
                [0.0250, 0.9100, 0.0480, 0.0110, 0.0040, 0.0020],
                [0.0040, 0.0360, 0.8950, 0.0460, 0.0130, 0.0060],
                [0.0010, 0.0080, 0.0410, 0.8650, 0.0650, 0.0200],
                [0.0000, 0.0020, 0.0120, 0.0460, 0.8800, 0.0600],
                [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
            ],
            state_credit_spreads_bps: [60.0, 110.0, 175.0, 265.0, 420.0],
            initial_rating,
            risk_neutral_drift_multiplier: 1.0,
        }
    }
}

/// Rating-state convertible prices and migration-adjusted valuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiStateCreditCbReport {
    pub initial_rating: CreditRatingBucket,
    pub state_clean_prices: [f64; 5],
    pub state_dirty_prices: [f64; 5],
    pub horizon_state_probabilities: [f64; 6],
    pub migration_adjusted_dirty_price: f64,
    pub migration_adjusted_clean_price: f64,
    pub static_rating_dirty_price: f64,
    pub rating_migration_pnl_drag: f64,
    pub one_notch_downgrade_pnl: f64,
    pub implied_cumulative_default_probability: f64,
}

fn validate_rating_migration_spec(
    migration_spec: &RatingMigrationMatrixSpec,
) -> Result<(), CbPricingError> {
    if migration_spec.initial_rating == CreditRatingBucket::Default {
        return Err(CbPricingError::InvalidRequest(
            "initial rating cannot be Default".into(),
        ));
    }
    if !migration_spec.risk_neutral_drift_multiplier.is_finite()
        || migration_spec.risk_neutral_drift_multiplier <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "risk-neutral drift multiplier must be finite and positive".into(),
        ));
    }
    if migration_spec
        .state_credit_spreads_bps
        .iter()
        .any(|spread| !spread.is_finite() || *spread < 0.0)
        || migration_spec
            .state_credit_spreads_bps
            .windows(2)
            .any(|window| window[1] < window[0])
    {
        return Err(CbPricingError::InvalidRequest(
            "state credit spreads must be finite, non-negative, and ordered".into(),
        ));
    }
    for (row_index, row) in migration_spec
        .annual_transition_probabilities
        .iter()
        .enumerate()
    {
        if row
            .iter()
            .any(|probability| !probability.is_finite() || *probability < 0.0 || *probability > 1.0)
        {
            return Err(CbPricingError::InvalidRequest(
                "annual transition probabilities must lie in [0, 1]".into(),
            ));
        }
        let row_sum = row.iter().sum::<f64>();
        if !row_sum.is_finite() || (row_sum - 1.0).abs() > 1e-6 {
            return Err(CbPricingError::InvalidRequest(
                "annual transition rows must sum to one".into(),
            ));
        }
        if row_index == CreditRatingBucket::Default.index()
            && row[CreditRatingBucket::Default.index()] < 1.0 - 1e-9
        {
            return Err(CbPricingError::InvalidRequest(
                "Default transition row must be absorbing".into(),
            ));
        }
    }
    Ok(())
}

/// Price a convertible across JLT credit-rating states and apply the
/// continuous-time rating migration distribution over its resolved horizon.
/// The state probabilities use the exponential of an approximate generator.
/// Valuation applies a linear adjustment for the change in default probability
/// to state prices that already include credit risk. If all survivor weights
/// underflow and distinct surviving values are required, pricing returns a
/// solver error.
pub fn price_jlt_rating_migration_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    request: &CbPricingRequest,
    migration_spec: &RatingMigrationMatrixSpec,
) -> Result<MultiStateCreditCbReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    validate_rating_migration_spec(migration_spec)?;
    let maturity = contract.event_grid.times.last().copied().ok_or_else(|| {
        CbPricingError::InvalidRequest("resolved convertible has no maturity horizon".into())
    })?;
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "resolved convertible maturity must be finite and positive".into(),
        ));
    }

    // Keep the exit-rate approximation, then propagate it with exp(Q t).
    // Default is absorbing, so the last generator row remains zero.
    // CCB accepts rounded rows within 1e-6. The exponential requires stochastic rows.
    let mut annual = migration_spec.annual_transition_probabilities.map(|row| {
        let sum = row.iter().sum::<f64>();
        row.map(|p| p / sum).to_vec()
    });
    annual[5] = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut generator = vec![vec![0.0; 6]; 6];
    for i in 0..5 {
        let diagonal = annual[i][i];
        let exit_mass = annual[i]
            .iter()
            .enumerate()
            .filter_map(|(j, &p)| (i != j).then_some(p))
            .sum::<f64>();
        if exit_mass > 0. {
            // Rare exits survive even when the rounded diagonal equals one.
            let intensity = if exit_mass < 0.5 {
                -(-exit_mass).ln_1p()
            } else {
                -diagonal.max(1e-6).ln()
            };
            for j in 0..6 {
                if j != i {
                    generator[i][j] = (intensity / exit_mass)
                        * annual[i][j]
                        * migration_spec.risk_neutral_drift_multiplier;
                }
            }
            generator[i][i] = -generator[i].iter().sum::<f64>();
        }
    }
    let initial_index = migration_spec.initial_rating.index();
    let (transition, _) = ql_xva::CreditMigrationCalculator::scale_transition_matrix(
        &annual,
        &ql_xva::TransitionHorizonScaling::ExplicitGenerator {
            generator,
            horizon_years: maturity,
        },
    )
    .map_err(|error| CbPricingError::Solver(format!("rating migration: {error}")))?;
    let probabilities: [f64; 6] = std::array::from_fn(|j| transition[initial_index][j]);

    let recovery = contract.effective_recovery_rate(market);
    if !recovery.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "credit recovery must be finite".into(),
        ));
    }
    let mut hazards = [0.; 5];
    for (hazard, spread) in hazards
        .iter_mut()
        .zip(migration_spec.state_credit_spreads_bps)
    {
        *hazard = crate::market::hazard_from_spread(spread * 1e-4, recovery)?;
    }
    let mut state_dirty_prices = [0.0_f64; 5];
    let mut state_clean_prices = [0.0_f64; 5];
    let accrued_interest_cash = contract.accrued_cash();
    let mut fast_request = *request;
    fast_request.risk.include_greeks = false;
    for (state, hazard) in hazards.into_iter().enumerate() {
        let credit_curve =
            SurvivalProbabilityCurve::try_new(market.valuation_date, vec![maturity], vec![hazard])
                .map_err(|_| {
                    CbPricingError::Market(CbMarketError::InvalidMarketInput(
                        "rating-state hazard curve is invalid".into(),
                    ))
                })?;
        let mut state_market = market.clone();
        state_market.credit_curve = Some(credit_curve);
        let report = try_price_cb(contract, &state_market, &fast_request)?;
        state_dirty_prices[state] = report.model_price;
        state_clean_prices[state] = report.model_price - accrued_interest_cash;
    }

    let static_rating_dirty_price = state_dirty_prices[initial_index];
    let initial_hazard = hazards[initial_index];
    let static_default_probability = -(-initial_hazard * maturity).exp_m1();
    let recovery_value =
        contract.state.outstanding_principal * recovery * market.discount_factor(maturity);
    let default_change =
        probabilities[CreditRatingBucket::Default.index()] - static_default_probability;
    let survival = probabilities[..5].iter().sum::<f64>();
    let conditional_value = if survival > 0. {
        probabilities[..5]
            .iter()
            .zip(state_dirty_prices)
            .map(|(p, price)| p / survival * price)
            .sum::<f64>()
    } else if default_change == 1.
        || state_dirty_prices
            .iter()
            .all(|&price| price == static_rating_dirty_price)
        || annual[initial_index][..5]
            .iter()
            .enumerate()
            .all(|(i, &p)| i == initial_index || p == 0.)
    {
        // Even when survival underflows, the only possible surviving price may be known.
        static_rating_dirty_price
    } else {
        return Err(CbPricingError::Solver(
            "rating migration survival underflow".into(),
        ));
    };
    let migration_adjusted_dirty_price =
        conditional_value + default_change * (recovery_value - conditional_value);
    let migration_adjusted_clean_price = migration_adjusted_dirty_price - accrued_interest_cash;
    let rating_migration_pnl_drag = migration_adjusted_dirty_price - static_rating_dirty_price;
    let one_notch_downgrade_pnl = state_dirty_prices
        [(initial_index + 1).min(CreditRatingBucket::APlus.index())]
        - state_dirty_prices[initial_index];
    let outputs = [
        migration_adjusted_dirty_price,
        migration_adjusted_clean_price,
        static_rating_dirty_price,
        rating_migration_pnl_drag,
        one_notch_downgrade_pnl,
        probabilities[CreditRatingBucket::Default.index()],
    ];
    if state_dirty_prices
        .iter()
        .chain(state_clean_prices.iter())
        .chain(outputs.iter())
        .any(|value| !value.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(MultiStateCreditCbReport {
        initial_rating: migration_spec.initial_rating,
        state_clean_prices,
        state_dirty_prices,
        horizon_state_probabilities: probabilities,
        migration_adjusted_dirty_price,
        migration_adjusted_clean_price,
        static_rating_dirty_price,
        rating_migration_pnl_drag,
        one_notch_downgrade_pnl,
        implied_cumulative_default_probability: probabilities[CreditRatingBucket::Default.index()],
    })
}

/// Convertible asset-swap/ASCOT term-sheet inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AscotTermSheetSpec {
    pub cb_market_dirty_price: f64,
    pub asset_swap_spread_bps: f64,
    pub equity_buyer_funding_spread_bps: f64,
    pub recall_penalty_amortization_power: f64,
    pub american_exercise_steps: usize,
}

/// Credit-strip, recall-option, and spread-duration analytics for an ASCOT.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AscotCashflowScheduleReport {
    pub credit_strip_dirty_value: f64,
    pub par_asset_swap_upfront_payment: f64,
    pub initial_recall_strike_price: f64,
    pub intrinsic_ascot_option_value: f64,
    pub model_ascot_american_option_value: f64,
    pub ascot_time_value_over_intrinsic: f64,
    pub implied_breakeven_asset_swap_spread_bps: f64,
    pub credit_buyer_spread_dv01: f64,
    /// Cash derivative per unit change in the quoted stock price.
    pub ascot_option_delta_per_unit: f64,
    pub ascot_effective_leverage_multiple: f64,
}

/// Price the future credit strip and its American recall option. Opening
/// payments are excluded from a newly written term sheet.
pub fn price_convertible_asset_swap_schedule(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    spec: &AscotTermSheetSpec,
) -> Result<AscotCashflowScheduleReport, CbPricingError> {
    contract.validate_market_identity(market)?;
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    let spec_values = [
        spec.cb_market_dirty_price,
        spec.asset_swap_spread_bps,
        spec.equity_buyer_funding_spread_bps,
        spec.recall_penalty_amortization_power,
    ];
    if spec_values.iter().any(|value| !value.is_finite())
        || spec.cb_market_dirty_price <= 0.0
        || spec.asset_swap_spread_bps <= -500.0
        || spec.asset_swap_spread_bps > 5_000.0
        || spec.equity_buyer_funding_spread_bps < -500.0
        || spec.equity_buyer_funding_spread_bps > 5_000.0
        || !(0.25..=5.0).contains(&spec.recall_penalty_amortization_power)
        || !(8..=512).contains(&spec.american_exercise_steps)
    {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT term-sheet inputs are outside their finite domain".into(),
        ));
    }

    let face_per_unit = contract.spec.spec.face_per_unit;
    // Resolved event amounts and the outstanding principal are already in
    // contract-currency units.  In particular, after a historical partial
    // redemption the ASCOT is written on the remaining notional, not on the
    // original face (and certainly not on the larger of the two).
    let face = contract.state.outstanding_principal;
    if !face.is_finite() || face <= 0.0 || !face_per_unit.is_finite() || face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "contract face must be finite and positive".into(),
        ));
    }
    let mut cashflows = Vec::new();
    for event in &contract.event_book.events {
        if event.date <= contract.valuation_date
            || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
        {
            continue;
        }
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        let cash = event.cash_amount;
        if !time.is_finite() || time <= 0.0 || !cash.is_finite() {
            return Err(CbPricingError::InvalidRequest(
                "future bond cashflows must be finite and positive-dated".into(),
            ));
        }
        let discount = market.discount_factor(time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
                "cashflow discount factor must be finite and positive".into(),
            )));
        }
        cashflows.push((time, cash, discount));
    }
    if cashflows.is_empty() {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT requires at least one future coupon or redemption cashflow".into(),
        ));
    }
    let maturity = cashflows
        .iter()
        .map(|(time, _, _)| *time)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "ASCOT cashflow maturity must be finite and positive".into(),
        ));
    }

    let credit_strip_pv = |spread_bps: f64| -> f64 {
        cashflows
            .iter()
            .map(|(time, cash, discount)| cash * discount * (-1e-4 * spread_bps * *time).exp())
            .sum::<f64>()
    };
    let credit_strip_dirty_value = credit_strip_pv(spec.asset_swap_spread_bps);
    if !credit_strip_dirty_value.is_finite() || credit_strip_dirty_value <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }
    let par_asset_swap_upfront_payment = spec.cb_market_dirty_price - face;
    let credit_buyer_spread_dv01 = 0.5
        * (credit_strip_pv(spec.asset_swap_spread_bps - 1.0)
            - credit_strip_pv(spec.asset_swap_spread_bps + 1.0));
    let initial_swap_penalty = (face - credit_strip_dirty_value).max(0.0);
    let initial_recall_strike_price = face + initial_swap_penalty;
    let intrinsic_ascot_option_value =
        (spec.cb_market_dirty_price - credit_strip_dirty_value).max(0.0);

    let spot = market.effective_spot();
    if !spot.is_finite() || spot <= 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective spot must be finite and positive".into(),
        )));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let sigma = market.effective_volatility(base_sigma);
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
            "effective volatility must be finite".into(),
        )));
    }
    let r = market.instantaneous_rate(0.0, maturity);
    let q = market.average_carry_drain(maturity, r, base_sigma)?;
    let r_opt = r + 1e-4 * spec.equity_buyer_funding_spread_bps;
    let steps = spec.american_exercise_steps;
    let dt = maturity / steps as f64;
    // Symmetric shocks with exactly the forward first moment, including sigma = 0.
    let shock = sigma * dt.sqrt();
    let forward_log = (r - q) * dt - shock.cosh().ln();
    let up = (forward_log + shock).exp();
    let down = (forward_log - shock).exp();
    let p = 0.5;
    let cb_discount = (-(r + market.average_hazard_rate(0.0, maturity)) * dt).exp();
    let option_discount = (-r_opt * dt).exp();

    let baseline_config = TfLatticeConfig {
        steps_per_year: 32,
        max_steps: 256,
        include_convergence: false,
        ..TfLatticeConfig::default()
    };
    // The frozen quote offset cancels in the CB delta. Only the two bumped
    // prices require the separate TF model.
    let cb_price = |relative: f64| {
        let mut bumped = market.clone();
        bumped.spot *= relative;
        if let Some(surface) = bumped.equity_surface.as_mut() {
            surface.spot = bumped.spot;
        }
        price_tf_lattice(
            contract,
            &bumped,
            &baseline_config,
            &DiagnosticsRequest::default(),
        )
        .map(|report| report.total_price)
    };
    let spot_up = spot * 1.005;
    let spot_down = spot * 0.995;
    let span = market.spot * 1.005 - market.spot * 0.995;
    if !span.is_finite() || span <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "invalid ASCOT spot bump".into(),
        ));
    }
    let cb_delta_per_unit = (cb_price(1.005)? - cb_price(0.995)?) / span;

    // Use the resolved, adjusted exercise dates and their outstanding-balance prices.
    let mut call_caps = vec![f64::INFINITY; steps + 1];
    for event in contract.live_events() {
        if let EventKind::IssuerCall { price, .. } = event.kind {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            let step = (time / dt).round() as usize;
            if step <= steps {
                call_caps[step] = call_caps[step].min(contract.frozen_notice_price(event, price));
            }
        }
    }

    let mut terms = Vec::with_capacity(steps + 1);
    let horizon_days = (365.0 * maturity).round() as i64;
    for step in 0..=steps {
        let time = step as f64 * dt;
        // Calendar events through this node, without rounding into tomorrow's payment.
        let days = (horizon_days * step as i64 / steps as i64) as i32;
        let date = contract.valuation_date.add_days(days);
        let through = f64::from(days) / 365.0;
        let principal = contract.outstanding_principal_after_events_at(through);
        let ratio = if contract.conversion_is_available(date) {
            crate::resolve::conversion_terms_at(contract, Some(date), true).1
        } else {
            0.0
        };
        let strike = principal
            + initial_swap_penalty
                * (1.0 - time / maturity)
                    .max(0.0)
                    .powf(spec.recall_penalty_amortization_power);
        let floor = if step == steps {
            principal
        } else {
            let discount_time = market.discount_factor(time);
            if !discount_time.is_finite() || discount_time <= 0.0 {
                return Err(CbMarketError::InvalidMarketInput(
                    "ASCOT tree discount factor must be finite and positive".into(),
                )
                .into());
            }
            cashflows
                .iter()
                .filter(|(cash_time, _, _)| *cash_time > through)
                .map(|(cash_time, cash, discount)| {
                    cash * discount / discount_time
                        * (-1e-4 * spec.asset_swap_spread_bps * (cash_time - time)).exp()
                })
                .sum::<f64>()
        };
        if ![floor, strike, ratio].into_iter().all(f64::is_finite) {
            return Err(CbPricingError::NonFiniteResult);
        }
        terms.push((ratio, floor, strike));
    }

    let mut cb_values = vec![0.0; steps + 1];
    let mut ascot_values = vec![0.0; steps + 1];
    let mut option_price = |spot_override: f64| {
        for step in (0..=steps).rev() {
            let (ratio, floor, strike) = terms[step];
            for j in 0..=step {
                let node_spot = spot_override * up.powi(j as i32) * down.powi((step - j) as i32);
                let parity = ratio * node_spot;
                let (cb_cont, option_cont) = if step == steps {
                    (0.0, 0.0)
                } else {
                    (
                        cb_discount * (p * cb_values[j + 1] + (1.0 - p) * cb_values[j]),
                        option_discount * (p * ascot_values[j + 1] + (1.0 - p) * ascot_values[j]),
                    )
                };
                if ![parity, cb_cont, option_cont]
                    .into_iter()
                    .all(f64::is_finite)
                {
                    return Err(CbPricingError::NonFiniteResult);
                }
                let cb_value = cb_cont.max(floor).min(call_caps[step]).max(parity);
                cb_values[j] = cb_value;
                ascot_values[j] = option_cont.max(cb_value - strike);
            }
        }
        Ok(ascot_values[0].max(intrinsic_ascot_option_value))
    };

    let model_ascot_american_option_value = option_price(spot)?;
    let ascot_time_value_over_intrinsic =
        (model_ascot_american_option_value - intrinsic_ascot_option_value).max(0.0);
    let ascot_option_delta_per_unit = (option_price(spot_up)? - option_price(spot_down)?) / span;
    let cash_floor = per_100_to_cash(contract, 1e-6);
    let ascot_effective_leverage_multiple = (spec.cb_market_dirty_price
        / model_ascot_american_option_value.max(cash_floor))
        * (ascot_option_delta_per_unit.abs()
            / cb_delta_per_unit.abs().max(cash_floor / market.spot));

    let target_credit_strip_pv = if spec.cb_market_dirty_price <= model_ascot_american_option_value
    {
        0.01 * face
    } else {
        spec.cb_market_dirty_price - model_ascot_american_option_value
    };
    let implied_breakeven_asset_swap_spread_bps = brent_solve(
        |spread| credit_strip_pv(spread) - target_credit_strip_pv,
        -400.0,
        5_000.0,
        1e-12,
        300,
    )
    .map_err(|error| CbPricingError::Solver(format!("ASCOT spread solve failed: {error}")))?;

    let outputs = [
        credit_strip_dirty_value,
        par_asset_swap_upfront_payment,
        initial_recall_strike_price,
        intrinsic_ascot_option_value,
        model_ascot_american_option_value,
        ascot_time_value_over_intrinsic,
        implied_breakeven_asset_swap_spread_bps,
        credit_buyer_spread_dv01,
        ascot_option_delta_per_unit,
        ascot_effective_leverage_multiple,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(AscotCashflowScheduleReport {
        credit_strip_dirty_value,
        par_asset_swap_upfront_payment,
        initial_recall_strike_price,
        intrinsic_ascot_option_value,
        model_ascot_american_option_value,
        ascot_time_value_over_intrinsic,
        implied_breakeven_asset_swap_spread_bps,
        credit_buyer_spread_dv01,
        ascot_option_delta_per_unit,
        ascot_effective_leverage_multiple,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvIftCbRiskReport {
    pub valuation: ConvertibleBondReport,
    pub ift_greeks: crate::afv::AfvPdeIftGreeksReport,
    pub bond_floor_rho: f64,
    pub bond_floor_cs01: f64,
    pub pde_solves: usize,
}

/// Single-pass AFV risk, with an optional extra valuation for calendar theta.
pub fn evaluate_afv_ift_cb_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    afv_config: &AfvPdeConfig,
    theta_days: Option<f64>,
    diagnostics: &DiagnosticsRequest,
) -> Result<AfvIftCbRiskReport, CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
    if !contract.spec.spec.face_per_unit.is_finite() || contract.spec.spec.face_per_unit <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "face_per_unit must be finite and positive".into(),
        ));
    }
    if let Some(days) = theta_days {
        validate_theta_days(days)?;
        if contract
            .valuation_date
            .days()
            .checked_add(days as i32)
            .is_none()
        {
            return Err(CbPricingError::InvalidRequest(
                "theta_days must be a positive whole number within the date range".into(),
            ));
        }
    }
    let (ift_greeks, _, mut pde_solves) = crate::afv::price_afv_pde_with_ift_greeks_and_bond_vega(
        contract,
        market,
        afv_config,
        diagnostics,
    )?;
    let result = &ift_greeks.pde_result;
    let mut theta = 0.0;
    if let Some(days) = theta_days {
        let count = std::cell::Cell::new(0);
        let rolled = rolled_price_with(contract, market, days as i32, &|c, m| {
            let (result, solves) = crate::afv::price_afv_pde_with_solve_count(
                c,
                m,
                afv_config,
                &DiagnosticsRequest {
                    include_convergence: false,
                    ..Default::default()
                },
            )?;
            count.set(count.get() + solves);
            Ok(result.total_price)
        })?;
        pde_solves += count.get();
        theta = (rolled - result.total_price) / days;
    }
    let (parity, premium, capability) =
        report_quotes(contract, market, result.total_price, &result.diagnostics)?;
    if !theta.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let valuation = ConvertibleBondReport {
        fair_value: None,
        model_price: result.total_price,
        parity,
        premium,
        bond_floor: result.bond_floor,
        equity_value: result.equity_value,
        greeks: Greeks {
            delta: ift_greeks.delta,
            gamma: ift_greeks.gamma,
            vega: ift_greeks.vega,
            rho: ift_greeks.rho,
            // Match the existing Greeks convention: derivative per unit hazard.
            cs01: ift_greeks.omicron_credit,
            theta,
            key_rate_dv01: Vec::new(),
        },
        diagnostics: result.diagnostics.clone(),
        parity_report: None,
        capability,
    };
    Ok(AfvIftCbRiskReport {
        valuation,
        bond_floor_rho: ift_greeks.bond_floor_rho,
        bond_floor_cs01: 1e-4 * ift_greeks.bond_floor_omicron,
        ift_greeks,
        pde_solves,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConversionDeliveryRiskReport {
    pub value: f64,
    pub parameter_tangents: Vec<f64>,
    /// Ex-claim price change per calendar day; paid delivery/default cash is excluded.
    pub theta_per_day: Option<f64>,
}

/// Roll an explicitly elected receivable, not an expired unconverted bond.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_conversion_delivery_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    pending: &crate::pide::ResolvedConversionDelivery,
    jumps: Option<crate::pide::CcbJumpModel>,
    config: &crate::pide::JumpAfvPideConfig,
    policy: &crate::pide::ConversionDeliveryPolicy,
    parameters: &[crate::pide::JumpRiskParameter],
    theta_days: Option<u32>,
) -> Result<ConversionDeliveryRiskReport, CbPricingError> {
    if theta_days.is_some_and(|d| {
        d == 0
            || d > i32::MAX as u32
            || market.valuation_date.days().checked_add(d as i32).is_none()
    }) {
        return Err(CbPricingError::InvalidRequest(
            "invalid pending-delivery theta days".into(),
        ));
    }
    let (value, parameter_tangents) = crate::pide::price_resolved_conversion_delivery(
        contract, market, pending, jumps, config, policy, parameters,
    )?;
    let theta_per_day = theta_days
        .map(|days| {
            let rolled = shift_market(contract, market, days as i32)?;
            let next = crate::pide::price_resolved_conversion_delivery(
                contract,
                &rolled,
                pending,
                jumps,
                config,
                policy,
                &[],
            )?
            .0;
            Ok::<_, CbPricingError>((next - value) / days as f64)
        })
        .transpose()?;
    Ok(ConversionDeliveryRiskReport {
        value,
        parameter_tangents,
        theta_per_day,
    })
}
