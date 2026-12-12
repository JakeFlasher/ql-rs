use super::engine_dispatch::{
    credit_discounted_bond_floor, risk_free_bond_value, rolled_price_with, shift_market,
    try_price_cb,
};
use super::types_and_surrogate::{
    AscotValuationReport, CbPricingRequest, ConvertibleBondReport, Greeks, ModelCapability,
    cash_to_per_100, per_100_to_cash,
};
use crate::afv::AfvPdeConfig;
use crate::analytics::accrued_interest_per_100;
use crate::contract::CorporateAction;
use crate::diagnostics::DiagnosticsRequest;
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::EventKind;
use crate::lattice::{TfLatticeConfig, price_tf_lattice};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use ql_credit::SurvivalProbabilityCurve;
use ql_math::brent_solve;
use serde::{Deserialize, Serialize};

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
    let risk_free_bond_value = risk_free_bond_value(contract, market);
    let credit_bond_floor = credit_discounted_bond_floor(contract, market);
    let credit_bond_leg_value = credit_bond_floor;
    let ascot_option_value = (report.model_price - report.bond_floor).max(0.0);
    let recall_floor_price = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| call.price)
        .min_by(f64::total_cmp)
        .unwrap_or(report.bond_floor)
        .max(report.bond_floor);
    let asset_swap_spread_bps = if credit_bond_leg_value > 1e-12 {
        (risk_free_bond_value - credit_bond_leg_value) / credit_bond_leg_value * 10_000.0
            + funding_spread_bps
    } else {
        funding_spread_bps
    };
    Ok(AscotValuationReport {
        model_price: report.model_price,
        risk_free_bond_value,
        bond_floor: report.bond_floor,
        credit_bond_floor,
        credit_discounted_bond_floor: credit_bond_floor,
        credit_bond_leg_value,
        ascot_option_value,
        recall_floor_price,
        asset_swap_spread_bps,
        implied_leverage: report.model_price / ascot_option_value.max(1e-6),
    })
}

struct LoweredConvertibleMarket {
    spot: f64,
    vol: f64,
    maturity: f64,
    rate: f64,
    div_yield: f64,
    recovery_rate: f64,
}

fn lower_convertible_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<LoweredConvertibleMarket, CbPricingError> {
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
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
    let spot = if market.cross_currency.is_some() {
        market.effective_spot()
    } else {
        market.spot
    };
    let vol = if market.cross_currency.is_some() {
        market.effective_volatility(base_sigma)
    } else {
        base_sigma
    };
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "resolved convertible maturity must be finite and positive".into(),
        ));
    }
    let rate = market.instantaneous_rate(0.0, maturity);
    let div_yield = if market.cross_currency.is_some() {
        market.effective_carry_drain(rate, base_sigma)
    } else {
        market.borrow_rate(0.5 * maturity).unwrap_or(0.0)
    };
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
    Ok(LoweredConvertibleMarket {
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
#[allow(clippy::too_many_arguments)]
pub fn to_ql_step_up_convertible_spec(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
) -> Result<ql_fixed_income::StepUpConvertibleBondSpec<f64>, CbPricingError> {
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(terms) = dilution {
        terms.validate()?;
    }
    let LoweredConvertibleMarket {
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let hazard = market.hazard_rate(0.5 * maturity).max(0.0);
    let credit_spread = if recovery_rate < 1.0 - 1e-6 {
        hazard / (1.0 - recovery_rate)
    } else {
        hazard
    };
    let face_value = contract.state.outstanding_principal;
    let conversion_ratio = contract.state.conversion_ratio;

    let mut coupon_times = Vec::new();
    let mut coupon_rates = Vec::new();
    let mut previous_time = 0.0;
    for coupon in &contract.coupons {
        if coupon.payment_date <= contract.valuation_date {
            continue;
        }
        let time = (coupon.payment_date - contract.valuation_date) as f64 / 365.0;
        if !time.is_finite() || time <= previous_time {
            continue;
        }
        let dt_period = (time - previous_time).max(1e-8);
        let cash = coupon.amount.unwrap_or(0.0);
        let annualized_rate = cash / (face_value.max(1e-12) * dt_period);
        coupon_times.push(time);
        coupon_rates.push(annualized_rate);
        previous_time = time;
    }

    let call_price = contract
        .spec
        .spec
        .issuer_calls
        .first()
        .map(|call| call.price);
    let soft_call_trigger_spot = contract.spec.spec.issuer_calls.first().and_then(|call| {
        call.trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let put_price = contract.spec.spec.holder_puts.first().map(|put| put.price);
    let put_trigger_spot = contract.spec.spec.holder_puts.first().and_then(|put| {
        put.trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let reset_trigger_spot = contract.spec.spec.resets.first().and_then(|reset| {
        reset
            .trigger
            .map(|trigger| trigger.threshold * contract.state.conversion_price)
    });
    let dilution_ratio = dilution.map_or(0.0, |terms| {
        let multiplier = terms
            .effective_ratio_multiplier(conversion_ratio)
            .clamp(1e-6, 1.0);
        (1.0 / multiplier - 1.0).max(0.0)
    });

    Ok(ql_fixed_income::StepUpConvertibleBondSpec {
        spot,
        conversion_ratio,
        face_value,
        coupon_rates,
        coupon_times,
        maturity_redemption_pct: contract.spec.spec.maturity_redemption_pct,
        maturity,
        rate,
        div_yield,
        credit_spread,
        recovery_rate,
        vol,
        call_price,
        soft_call_trigger_spot,
        put_price,
        put_trigger_spot,
        reset_trigger_spot,
        reset_floor_conversion_price,
        dilution_ratio,
        use_goldman_sachs_discounting,
    })
}

/// Lower a resolved contract to the generic Ayache--Forsyth--Vetzal PDE
/// specification.  JDCEV's credit elasticity is represented with the sign
/// convention used by the generic engine (`lambda = lambda_0 exp(-eta x)`).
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
        spot,
        vol,
        maturity,
        rate,
        div_yield,
        recovery_rate,
    } = lower_convertible_market(contract, market)?;
    let face_value = contract.state.outstanding_principal;
    let total_future_coupon: f64 = contract
        .coupons
        .iter()
        .filter(|coupon| coupon.payment_date > contract.valuation_date)
        .map(|coupon| coupon.amount.unwrap_or(0.0))
        .sum();
    let coupon_rate = total_future_coupon / (face_value * maturity).max(1e-12);
    let base_hazard_rate = market.hazard_rate(0.5 * maturity).max(0.0);
    let hazard_equity_elasticity = jdcev.map_or(0.0, |params| -params.hazard_equity_elasticity);
    Ok(ql_fixed_income::AfvConvertibleBondSpec {
        spot,
        conversion_ratio: contract.state.conversion_ratio,
        face_value,
        coupon_rate,
        maturity,
        rate,
        div_yield,
        vol,
        base_hazard_rate,
        hazard_equity_elasticity,
        equity_loss_on_default_eta: contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0),
        bond_recovery_rate: recovery_rate,
        call_price: contract
            .spec
            .spec
            .issuer_calls
            .first()
            .map(|call| call.price),
        soft_call_trigger_spot: contract.spec.spec.issuer_calls.first().and_then(|call| {
            call.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        }),
        put_price: contract.spec.spec.holder_puts.first().map(|put| put.price),
    })
}

/// Price a lowered contract with the generic step-up lattice and return its
/// value together with six forward-mode AD sensitivities.
#[allow(clippy::too_many_arguments)]
pub fn price_with_ql_step_up_ad_bridge(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dilution: Option<&crate::contract::DilutionTerms>,
    reset_floor_conversion_price: Option<f64>,
    use_goldman_sachs_discounting: bool,
    steps: usize,
) -> Result<(ql_fixed_income::StepUpConvertibleValuation<f64>, [f64; 6]), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    let spec = to_ql_step_up_convertible_spec(
        contract,
        market,
        dilution,
        reset_floor_conversion_price,
        use_goldman_sachs_discounting,
    )?;
    Ok(ql_fixed_income::step_up_convertible_greeks_dual6(
        &spec,
        steps.max(1),
    ))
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

    let mut generator = [[0.0_f64; 6]; 6];
    for i in 0..5 {
        let diagonal = migration_spec.annual_transition_probabilities[i][i];
        if diagonal < 1.0 {
            let scale = migration_spec.risk_neutral_drift_multiplier * (-diagonal.max(1e-6).ln());
            let denominator = (1.0 - diagonal).max(1e-12);
            let mut off_diagonal_sum = 0.0;
            for j in 0..6 {
                if j == i {
                    continue;
                }
                let value =
                    scale * migration_spec.annual_transition_probabilities[i][j] / denominator;
                generator[i][j] = value;
                off_diagonal_sum += value;
            }
            generator[i][i] = -off_diagonal_sum;
        }
    }
    let minimum_diagonal = (0..6)
        .map(|index| generator[index][index])
        .fold(0.0_f64, f64::min);
    let base_steps = (52.0 * maturity).ceil().max(32.0);
    if !base_steps.is_finite() || base_steps > usize::MAX as f64 {
        return Err(CbPricingError::ResourceLimit(
            "rating migration horizon has too many integration steps".into(),
        ));
    }
    let mut steps = base_steps as usize;
    const MAX_MIGRATION_STEPS: usize = 5_000_000;
    if steps > MAX_MIGRATION_STEPS {
        return Err(CbPricingError::ResourceLimit(
            "rating migration horizon exceeds the explicit step budget".into(),
        ));
    }
    while 1.0 + maturity / steps as f64 * minimum_diagonal < 0.5 {
        let next = steps.saturating_mul(2);
        if next == steps || next > MAX_MIGRATION_STEPS {
            return Err(CbPricingError::ResourceLimit(
                "rating migration step refinement overflowed".into(),
            ));
        }
        steps = next;
    }
    let dt = maturity / steps as f64;
    let mut probabilities = [0.0_f64; 6];
    probabilities[migration_spec.initial_rating.index()] = 1.0;
    for _ in 0..steps {
        let mut next = [0.0_f64; 6];
        for j in 0..6 {
            for i in 0..6 {
                let transition = if i == j {
                    1.0 + dt * generator[i][i]
                } else {
                    dt * generator[i][j]
                };
                next[j] += probabilities[i] * transition;
            }
        }
        probabilities = next;
    }
    for probability in &mut probabilities {
        if *probability < 0.0 && *probability > -1e-14 {
            *probability = 0.0;
        }
    }
    let probability_sum = probabilities.iter().sum::<f64>();
    if !probability_sum.is_finite() || probability_sum <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }
    for probability in &mut probabilities {
        *probability /= probability_sum;
    }

    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 0.95);
    if !recovery.is_finite() {
        return Err(CbPricingError::InvalidRequest(
            "credit recovery must be finite".into(),
        ));
    }
    let loss_given_default = (1.0 - recovery).max(0.05);
    let mut state_dirty_prices = [0.0_f64; 5];
    let mut state_clean_prices = [0.0_f64; 5];
    let accrued_interest_cash = per_100_to_cash(contract, accrued_interest_per_100(contract));
    let mut fast_request = *request;
    fast_request.risk.include_greeks = false;
    for state in 0..5 {
        let hazard = (migration_spec.state_credit_spreads_bps[state] * 1e-4) / loss_given_default;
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

    let initial_index = migration_spec.initial_rating.index();
    let static_rating_dirty_price = state_dirty_prices[initial_index];
    let non_default_probability = probabilities[..5].iter().sum::<f64>();
    let non_default_value = probabilities[..5]
        .iter()
        .enumerate()
        .map(|(state, probability)| {
            probability / non_default_probability.max(1e-12) * state_dirty_prices[state]
        })
        .sum::<f64>();
    let initial_hazard =
        (migration_spec.state_credit_spreads_bps[initial_index] * 1e-4) / loss_given_default;
    let static_default_probability = 1.0 - (-initial_hazard * maturity).exp();
    let recovery_value = contract.state.outstanding_principal
        * (1.0 - loss_given_default)
        * market.discount_factor(maturity);
    let migration_adjusted_dirty_price = non_default_value
        + (probabilities[CreditRatingBucket::Default.index()] - static_default_probability)
            * (recovery_value - non_default_value);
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
    pub ascot_option_delta_per_unit: f64,
    pub ascot_effective_leverage_multiple: f64,
}

/// Price a convertible asset-swap credit strip and its American recall option
/// on a recombining equity tree.
pub fn price_convertible_asset_swap_schedule(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    spec: &AscotTermSheetSpec,
) -> Result<AscotCashflowScheduleReport, CbPricingError> {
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
        let time = contract
            .event_grid
            .dates
            .iter()
            .zip(contract.event_grid.times.iter())
            .find(|(date, _)| **date == event.date)
            .map(|(_, time)| *time)
            .unwrap_or_else(|| (event.date - contract.valuation_date) as f64 / 365.0);
        // `resolve_contract` has already applied the post-redemption
        // principal schedule to every event.  Scaling once more here used to
        // replay amortisation and distorted both the strip and the option.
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
    let q = market.borrow_rate(0.5 * maturity).unwrap_or(0.0);
    let r_opt = r + 1e-4 * spec.equity_buyer_funding_spread_bps;
    let steps = spec.american_exercise_steps;
    let dt = maturity / steps as f64;
    let root_dt = dt.sqrt();
    // Symmetric two-point step with an exact discounted first moment.  Unlike
    // a clipped CRR probability this remains a martingale for very small
    // volatility and for either sign of the carry.
    let shock = sigma * root_dt;
    // Use distinct up/down factors.  A reciprocal pair is only a martingale
    // when carry is zero; with non-zero carry it would replace
    // E[S_{t+dt}/S_t] by cosh((r-q)dt), producing a material zero-vol bias.
    // The common log shift keeps the two-point first moment exactly at the
    // discounted forward for every sigma, including sigma -> 0.
    let forward_log = (r - q) * dt - shock.cosh().ln();
    let up = (forward_log + shock).exp();
    let down = (forward_log - shock).exp();
    let p = 0.5;
    let cb_discount = (-(r + market.hazard_rate(0.5 * maturity).max(0.0)) * dt).exp();
    let option_discount = (-r_opt * dt).exp();

    let baseline_config = TfLatticeConfig {
        steps_per_year: 32,
        max_steps: 256,
        include_convergence: false,
        ..TfLatticeConfig::default()
    };
    let baseline_current_market = {
        let mut bumped = market.clone();
        if let Some(terms) = bumped.cross_currency {
            bumped.spot = spot / terms.parity_fx_multiplier();
        } else {
            bumped.spot = spot;
        }
        if let Some(surface) = bumped.equity_surface.as_mut() {
            surface.spot = bumped.spot;
        }
        bumped
    };
    let baseline_current = price_tf_lattice(
        contract,
        &baseline_current_market,
        &baseline_config,
        &DiagnosticsRequest::default(),
    )?
    .total_price;
    let credit_floor_offset = spec.cb_market_dirty_price - baseline_current;

    let price_ascot_option_for_spot = |spot_override: f64| {
        if !spot_override.is_finite() || spot_override <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "ASCOT spot override must be finite and positive".into(),
            ));
        }
        let mut bumped_market = market.clone();
        if let Some(terms) = bumped_market.cross_currency {
            bumped_market.spot = spot_override / terms.parity_fx_multiplier();
        } else {
            bumped_market.spot = spot_override;
        }
        if let Some(surface) = bumped_market.equity_surface.as_mut() {
            surface.spot = bumped_market.spot;
        }
        let baseline_price = price_tf_lattice(
            contract,
            &bumped_market,
            &baseline_config,
            &DiagnosticsRequest::default(),
        )?
        .total_price;
        let underlying_cb_model_price = baseline_price + credit_floor_offset;

        let mut remaining_bond_floor = vec![0.0; steps + 1];
        for (step, floor_slot) in remaining_bond_floor.iter_mut().enumerate() {
            let time = step as f64 * dt;
            let remaining_notional = contract.outstanding_principal_after_events_at(time);
            if step == steps {
                *floor_slot = remaining_notional;
                continue;
            }
            let discount_time = market.discount_factor(time);
            if !discount_time.is_finite() || discount_time <= 0.0 {
                return Err(CbPricingError::Market(CbMarketError::InvalidMarketInput(
                    "ASCOT tree discount factor must be finite and positive".into(),
                )));
            }
            *floor_slot = cashflows
                .iter()
                .filter(|(cash_time, _, _)| *cash_time > time)
                .map(|(cash_time, cash, discount)| {
                    cash * discount / discount_time
                        * (-1e-4 * spec.asset_swap_spread_bps * (cash_time - time)).exp()
                })
                .sum::<f64>();
            if !floor_slot.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
        }

        let mut cb_values = vec![0.0; steps + 1];
        let mut ascot_values = vec![0.0; steps + 1];
        let final_strike = contract.outstanding_principal_after_events_at(maturity);
        let node_spot = |level: usize, index: usize| {
            spot_override * up.powi(index as i32) * down.powi((level - index) as i32)
        };
        for j in 0..=steps {
            let node_spot = node_spot(steps, j);
            let parity = contract.state.conversion_ratio * node_spot;
            let cb_value = parity.max(final_strike);
            cb_values[j] = cb_value;
            ascot_values[j] = (cb_value - final_strike).max(0.0);
        }

        let call_cap = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter_map(|call| {
                // Call prices in the resolved specification are scaled by the
                // principal schedule in the same way as cashflow events.
                let price = call.price * face / face_per_unit;
                price.is_finite().then_some(price)
            })
            .min_by(f64::total_cmp);
        for step in (0..steps).rev() {
            let time = step as f64 * dt;
            let remaining_floor = remaining_bond_floor[step];
            let remaining_notional = contract.outstanding_principal_after_events_at(time);
            let recall_strike = remaining_notional
                + initial_swap_penalty
                    * (1.0 - time / maturity)
                        .max(0.0)
                        .powf(spec.recall_penalty_amortization_power);
            let call_window_active = contract.state.soft_call_active
                || contract.spec.spec.issuer_calls.iter().any(|call| {
                    let start = (call.start_date - contract.valuation_date).max(0) as f64 / 365.0;
                    let end = (call.end_date - contract.valuation_date).max(0) as f64 / 365.0;
                    time + 0.5 * dt >= start && time - 0.5 * dt <= end
                });
            for j in 0..=step {
                let node_spot = node_spot(step, j);
                let parity = contract.state.conversion_ratio * node_spot;
                let cb_cont = cb_discount * (p * cb_values[j + 1] + (1.0 - p) * cb_values[j]);
                let mut cb_value = cb_cont.max(parity).max(remaining_floor);
                if call_window_active && let Some(cap) = call_cap {
                    cb_value = cb_value.min(cap.max(parity));
                }
                let ascot_cont =
                    option_discount * (p * ascot_values[j + 1] + (1.0 - p) * ascot_values[j]);
                let ascot_exercise = (parity.max(cb_value) - recall_strike).max(0.0);
                cb_values[j] = cb_value;
                ascot_values[j] = ascot_cont.max(ascot_exercise);
            }
        }

        // The observed CB quote is frozen for this spot Greek. Its immediate
        // exercise floor therefore has zero spot derivative at every bump.
        let option_value = ascot_values[0].max(intrinsic_ascot_option_value);
        if !option_value.is_finite() || !underlying_cb_model_price.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok((option_value, underlying_cb_model_price))
    };

    let (model_ascot_american_option_value, _) = price_ascot_option_for_spot(spot)?;
    let ascot_time_value_over_intrinsic =
        (model_ascot_american_option_value - intrinsic_ascot_option_value).max(0.0);
    let bump = 0.005 * spot;
    let (option_up, cb_up) = price_ascot_option_for_spot(spot + bump)?;
    let (option_down, cb_down) = price_ascot_option_for_spot((spot - bump).max(1e-8))?;
    let denominator_delta = 2.0 * bump;
    let ascot_option_delta_per_unit = (option_up - option_down) / denominator_delta;
    let cb_delta_per_unit = (cb_up - cb_down) / denominator_delta;
    let ascot_effective_leverage_multiple = (spec.cb_market_dirty_price
        / model_ascot_american_option_value.max(1e-6))
        * (ascot_option_delta_per_unit.abs() / cb_delta_per_unit.abs().max(1e-6));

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
    if theta_days.is_some_and(|days| {
        !days.is_finite()
            || days <= 0.0
            || days > f64::from(i32::MAX)
            || (days - days.round()).abs() > 1e-12
            || contract
                .valuation_date
                .days()
                .checked_add(days as i32)
                .is_none()
    }) {
        return Err(CbPricingError::InvalidRequest(
            "theta_days must be a positive whole number within the date range".into(),
        ));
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
    let parity = contract.state.conversion_ratio * market.effective_spot()
        / contract.spec.spec.face_per_unit
        * 100.0;
    let capability = match result.diagnostics.capability.status {
        crate::diagnostics::CapabilityStatus::Supported => ModelCapability::Exact,
        crate::diagnostics::CapabilityStatus::Approximation => ModelCapability::Approximate,
        _ => ModelCapability::Unsupported,
    };
    let valuation = ConvertibleBondReport {
        fair_value: None,
        model_price: result.total_price,
        parity,
        premium: cash_to_per_100(contract, result.total_price) - parity,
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
            let rolled = shift_market(market, days as i32, days as f64 / 365.0)?;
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
