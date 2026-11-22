//! Relative-value parity, clean/dirty accrual, yield/three-line safety, double-low ranking, GARCH volatility, and unified contract bridge analytics.

use super::common::{
    active_coupon_accrual, all_finite, analytics_spot, analytics_volatility, log_price_ratio,
};
use crate::cashflows::AccruedInterest;
use crate::contract::InstrumentId;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use ql_ad::{Dual, Dual2, Real};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Investor tax treatment for coupon income and taxable principal gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbInvestorTaxRegime {
    #[default]
    IndividualOrPublicFund20Pct,
    Qfii10Pct,
    InstitutionalExempt,
}

impl CbInvestorTaxRegime {
    #[must_use]
    pub const fn coupon_tax_rate(self) -> f64 {
        match self {
            Self::IndividualOrPublicFund20Pct => 0.20,
            Self::Qfii10Pct => 0.10,
            Self::InstitutionalExempt => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub parity: f64,
    pub premium: f64,
    pub floor_estimate: f64,
    pub accrued_interest: f64,
    pub maturity_carry: f64,
    pub vanilla_equity_option_estimate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPanelObservation {
    pub bond_id: String,
    pub date_index: usize,
    pub market_clean_price: f64,
    pub lagged_market_clean_price: f64,
    pub model_clean_price: f64,
    pub lagged_model_clean_price: f64,
    pub underlying_equity_return: f64,
    pub conversion_value_parity: f64,
    pub bond_floor: f64,
    pub credit_spread_bps: f64,
    pub equity_volatility: f64,
    pub has_clause_event: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPanelBondSignal {
    pub bond_id: String,
    pub latest_market_clean_price: f64,
    pub persistence_baseline_prediction: f64,
    pub panel_model_prediction: f64,
    pub rich_cheap_residual_bps: f64,
    pub residual_z_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbCrossSectionalPanelReport {
    pub observation_count: usize,
    pub train_count: usize,
    pub test_count: usize,
    pub persistence_event_baseline_rmse: f64,
    pub panel_factor_model_rmse: f64,
    pub out_of_sample_r_squared_vs_persistence: f64,
    pub information_ratio: f64,
    pub beats_persistence_baseline: bool,
    pub factor_weights: [f64; 6],
    pub ranked_signals: Vec<CbPanelBondSignal>,
}

fn panel_baseline_features(observation: &CbPanelObservation) -> [f64; 4] {
    [
        1.0,
        observation.lagged_market_clean_price,
        observation.underlying_equity_return * observation.conversion_value_parity,
        if observation.has_clause_event {
            1.0
        } else {
            0.0
        },
    ]
}

fn panel_factor_features(observation: &CbPanelObservation) -> [f64; 6] {
    [
        1.0,
        observation.lagged_market_clean_price,
        observation.model_clean_price - observation.lagged_model_clean_price
            + (observation.lagged_model_clean_price - observation.lagged_market_clean_price),
        observation.underlying_equity_return * observation.conversion_value_parity,
        (observation.conversion_value_parity / observation.bond_floor.max(1.0)).ln()
            - 1e-4 * observation.credit_spread_bps * observation.equity_volatility,
        if observation.has_clause_event {
            1.0
        } else {
            0.0
        },
    ]
}

fn solve_panel_normal_equations<const N: usize>(
    features: &[[f64; N]],
    targets: &[f64],
    ridge_lambda: f64,
) -> [f64; N] {
    let mut matrix = vec![vec![0.0_f64; N + 1]; N];
    for (row, values) in matrix.iter_mut().enumerate() {
        values[row] = ridge_lambda;
    }
    for (feature, target) in features.iter().zip(targets.iter().copied()) {
        for row in 0..N {
            matrix[row][N] += feature[row] * target;
            for col in 0..N {
                matrix[row][col] += feature[row] * feature[col];
            }
        }
    }
    for pivot in 0..N {
        let mut best = pivot;
        for row in (pivot + 1)..N {
            if matrix[row][pivot].abs() > matrix[best][pivot].abs() {
                best = row;
            }
        }
        if best != pivot {
            matrix.swap(best, pivot);
        }
        let diagonal = if matrix[pivot][pivot].abs() < 1e-12 {
            1e-12
        } else {
            matrix[pivot][pivot]
        };
        for value in matrix[pivot].iter_mut().skip(pivot) {
            *value /= diagonal;
        }
        for row in 0..N {
            if row == pivot {
                continue;
            }
            let multiplier = matrix[row][pivot];
            if multiplier.abs() < 1e-18 {
                continue;
            }
            for col in pivot..=N {
                matrix[row][col] -= multiplier * matrix[pivot][col];
            }
        }
    }
    let mut result = [0.0; N];
    for row in 0..N {
        result[row] = matrix[row][N];
    }
    result
}

fn panel_prediction<const N: usize>(weights: &[f64; N], features: &[f64; N]) -> f64 {
    weights
        .iter()
        .zip(features.iter())
        .map(|(weight, feature)| weight * feature)
        .sum::<f64>()
}

fn panel_rmse<const N: usize>(
    observations: &[&CbPanelObservation],
    weights: &[f64; N],
    feature_fn: fn(&CbPanelObservation) -> [f64; N],
) -> (f64, Vec<f64>) {
    let residuals = observations
        .iter()
        .map(|observation| {
            let prediction = panel_prediction(weights, &feature_fn(observation));
            observation.market_clean_price - prediction
        })
        .collect::<Vec<_>>();
    let mse = if residuals.is_empty() {
        0.0
    } else {
        residuals.iter().map(|value| value * value).sum::<f64>() / residuals.len() as f64
    };
    (mse.sqrt(), residuals)
}

pub fn evaluate_cb_panel_relative_value_baseline(
    observations: &[CbPanelObservation],
    train_fraction: f64,
    ridge_lambda: f64,
) -> Result<CbCrossSectionalPanelReport, crate::errors::CcbError> {
    if observations.len() < 8 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "panel requires at least eight observations".into(),
        ));
    }
    if !train_fraction.is_finite() || !(0.2..0.9).contains(&train_fraction) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "train_fraction must be finite and in (0.2, 0.9)".into(),
        ));
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "ridge_lambda must be finite and non-negative".into(),
        ));
    }
    if observations.iter().any(|observation| {
        observation.bond_id.is_empty()
            || !observation.market_clean_price.is_finite()
            || observation.market_clean_price <= 0.0
            || !observation.lagged_market_clean_price.is_finite()
            || observation.lagged_market_clean_price <= 0.0
            || !observation.model_clean_price.is_finite()
            || observation.model_clean_price <= 0.0
            || !observation.lagged_model_clean_price.is_finite()
            || observation.lagged_model_clean_price <= 0.0
            || !observation.underlying_equity_return.is_finite()
            || !observation.conversion_value_parity.is_finite()
            || observation.conversion_value_parity <= 0.0
            || !observation.bond_floor.is_finite()
            || observation.bond_floor <= 0.0
            || !observation.credit_spread_bps.is_finite()
            || !observation.equity_volatility.is_finite()
            || observation.equity_volatility < 0.0
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "panel prices, parities and floors must be finite and positive".into(),
        ));
    }
    if observations.iter().any(|observation| {
        panel_baseline_features(observation)
            .into_iter()
            .chain(panel_factor_features(observation))
            .any(|value| !value.is_finite())
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "panel feature transforms must remain finite".into(),
        ));
    }
    let mut ordered = observations.iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| {
        left.date_index
            .cmp(&right.date_index)
            .then_with(|| left.bond_id.cmp(&right.bond_id))
    });
    let train_count = ((observations.len() as f64 * train_fraction).round() as usize)
        .clamp(4, observations.len() - 2);
    let train = &ordered[..train_count];
    let test = &ordered[train_count..];
    let baseline_features = train
        .iter()
        .map(|observation| panel_baseline_features(observation))
        .collect::<Vec<_>>();
    let factor_features = train
        .iter()
        .map(|observation| panel_factor_features(observation))
        .collect::<Vec<_>>();
    let targets = train
        .iter()
        .map(|observation| observation.market_clean_price)
        .collect::<Vec<_>>();
    let baseline_weights = solve_panel_normal_equations(&baseline_features, &targets, ridge_lambda);
    let factor_weights = solve_panel_normal_equations(&factor_features, &targets, ridge_lambda);
    if baseline_weights
        .iter()
        .chain(factor_weights.iter())
        .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::Solver(
            "panel normal equations produced a non-finite coefficient".into(),
        ));
    }
    let (persistence_event_baseline_rmse, _) =
        panel_rmse(test, &baseline_weights, panel_baseline_features);
    let (panel_factor_model_rmse, panel_residuals) =
        panel_rmse(test, &factor_weights, panel_factor_features);
    let persistence_mse = persistence_event_baseline_rmse * persistence_event_baseline_rmse;
    let panel_mse = panel_factor_model_rmse * panel_factor_model_rmse;
    let out_of_sample_r_squared_vs_persistence = 1.0 - panel_mse / persistence_mse.max(1e-12);
    let residual_mean = if panel_residuals.is_empty() {
        0.0
    } else {
        panel_residuals.iter().sum::<f64>() / panel_residuals.len() as f64
    };
    let residual_std = if panel_residuals.len() > 1 {
        (panel_residuals
            .iter()
            .map(|value| (value - residual_mean).powi(2))
            .sum::<f64>()
            / (panel_residuals.len() - 1) as f64)
            .sqrt()
    } else {
        0.0
    };
    let information_ratio = residual_mean / residual_std.max(1e-12);

    let mut latest_by_bond: BTreeMap<String, &CbPanelObservation> = BTreeMap::new();
    for observation in ordered.iter().copied() {
        match latest_by_bond.get(observation.bond_id.as_str()) {
            Some(previous) if previous.date_index > observation.date_index => {}
            _ => {
                latest_by_bond.insert(observation.bond_id.clone(), observation);
            }
        }
    }
    let mut signals = latest_by_bond
        .values()
        .map(|observation| {
            let persistence_prediction =
                panel_prediction(&baseline_weights, &panel_baseline_features(observation));
            let panel_prediction_value =
                panel_prediction(&factor_weights, &panel_factor_features(observation));
            let residual_bps = (observation.market_clean_price - panel_prediction_value)
                / panel_prediction_value.max(1.0)
                * 1e4;
            (
                observation.bond_id.clone(),
                observation.market_clean_price,
                persistence_prediction,
                panel_prediction_value,
                residual_bps,
            )
        })
        .collect::<Vec<_>>();
    let residual_mean_bps = if signals.is_empty() {
        0.0
    } else {
        signals.iter().map(|signal| signal.4).sum::<f64>() / signals.len() as f64
    };
    let residual_std_bps = if signals.len() > 1 {
        (signals
            .iter()
            .map(|signal| (signal.4 - residual_mean_bps).powi(2))
            .sum::<f64>()
            / (signals.len() - 1) as f64)
            .sqrt()
    } else {
        0.0
    };
    signals.sort_by(|left, right| {
        let left_z = (left.4 - residual_mean_bps) / residual_std_bps.max(1e-12);
        let right_z = (right.4 - residual_mean_bps) / residual_std_bps.max(1e-12);
        left_z
            .total_cmp(&right_z)
            .then_with(|| left.0.cmp(&right.0))
    });
    let ranked_signals = signals
        .into_iter()
        .map(
            |(
                bond_id,
                latest_market_clean_price,
                persistence_prediction,
                panel_prediction_value,
                residual_bps,
            )| {
                CbPanelBondSignal {
                    bond_id,
                    latest_market_clean_price,
                    persistence_baseline_prediction: persistence_prediction,
                    panel_model_prediction: panel_prediction_value,
                    rich_cheap_residual_bps: residual_bps,
                    residual_z_score: (residual_bps - residual_mean_bps)
                        / residual_std_bps.max(1e-12),
                }
            },
        )
        .collect::<Vec<_>>();
    Ok(CbCrossSectionalPanelReport {
        observation_count: observations.len(),
        train_count,
        test_count: test.len(),
        persistence_event_baseline_rmse,
        panel_factor_model_rmse,
        out_of_sample_r_squared_vs_persistence,
        information_ratio,
        beats_persistence_baseline: panel_factor_model_rmse < persistence_event_baseline_rmse,
        factor_weights,
        ranked_signals,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbPutWindowGameSpec {
    pub spot_price: f64,
    pub current_conversion_price: f64,
    pub audited_bps_floor: f64,
    pub sma20_stock_price: f64,
    pub prev_day_avg_stock_price: f64,
    pub remaining_maturity_years: f64,
    pub put_window_start_remaining_years: f64,
    pub put_trigger_ratio: f64,
    pub put_price_dirty: f64,
    pub straight_bond_floor_value: f64,
    pub stock_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub outstanding_par_cny: f64,
    pub issuer_unrestricted_cash_cny: f64,
    pub already_accumulated_below_put_days: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbPutWindowGameReport {
    pub in_active_put_protection_window: bool,
    pub years_until_put_window_opens: f64,
    pub put_trigger_stock_price: f64,
    pub current_conversion_parity: f64,
    pub first_passage_put_touch_probability: f64,
    pub effective_put_trigger_probability: f64,
    pub statutory_reset_floor_conversion_price: f64,
    pub post_max_reset_conversion_parity: f64,
    pub is_bps_trapped_in_put_zone: bool,
    pub issuer_cash_shortfall_ratio: f64,
    pub issuer_proactive_reset_probability: f64,
    pub expected_put_or_reset_floor_value: f64,
}

/// Evaluate the conditional put window and the issuer's reset-versus-payout
/// game under a first-passage stock-price barrier model.
pub fn evaluate_cb_put_protection_window_and_reset_game(
    spec: &CbPutWindowGameSpec,
) -> Result<CbPutWindowGameReport, crate::errors::CcbError> {
    let floating_values = [
        spec.spot_price,
        spec.current_conversion_price,
        spec.audited_bps_floor,
        spec.sma20_stock_price,
        spec.prev_day_avg_stock_price,
        spec.remaining_maturity_years,
        spec.put_window_start_remaining_years,
        spec.put_trigger_ratio,
        spec.put_price_dirty,
        spec.straight_bond_floor_value,
        spec.stock_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.outstanding_par_cny,
        spec.issuer_unrestricted_cash_cny,
    ];
    if !all_finite(&floating_values) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game values must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.current_conversion_price <= 0.0
        || spec.audited_bps_floor <= 0.0
        || spec.sma20_stock_price <= 0.0
        || spec.prev_day_avg_stock_price <= 0.0
        || spec.remaining_maturity_years <= 0.0
        || spec.remaining_maturity_years > 10.0
        || spec.put_window_start_remaining_years <= 0.0
        || spec.put_window_start_remaining_years > 6.0
        || spec.put_trigger_ratio <= 0.40
        || spec.put_trigger_ratio >= 1.0
        || spec.put_price_dirty <= 80.0
        || spec.straight_bond_floor_value <= 0.0
        || spec.stock_volatility <= 0.0
        || spec.stock_volatility >= 3.0
        || spec.outstanding_par_cny <= 0.0
        || spec.issuer_unrestricted_cash_cny < 0.0
        || spec.already_accumulated_below_put_days > 30
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game values violate domain constraints".into(),
        ));
    }

    let in_active_put_protection_window =
        spec.remaining_maturity_years <= spec.put_window_start_remaining_years;
    let years_until_put_window_opens =
        (spec.remaining_maturity_years - spec.put_window_start_remaining_years).max(0.0);
    let put_trigger_stock_price = spec.put_trigger_ratio * spec.current_conversion_price;
    let current_conversion_parity = 100.0 * spec.spot_price / spec.current_conversion_price;
    let first_passage_put_touch_probability = if spec.spot_price <= put_trigger_stock_price {
        1.0
    } else {
        let mu = spec.risk_free_rate
            - spec.dividend_yield
            - 0.5 * spec.stock_volatility * spec.stock_volatility;
        let sigma = spec.stock_volatility;
        let sqrt_t = spec.remaining_maturity_years.sqrt();
        let log_b_s = (put_trigger_stock_price / spec.spot_price).ln();
        let denominator = sigma * sqrt_t;
        if !mu.is_finite() || !log_b_s.is_finite() || !denominator.is_finite() || denominator <= 0.0
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "first-passage barrier inputs are non-finite".into(),
            ));
        }
        let z1 = (log_b_s - mu * spec.remaining_maturity_years) / denominator;
        let z2 = (log_b_s + mu * spec.remaining_maturity_years) / denominator;
        let exponent = (2.0 * mu * log_b_s / (sigma * sigma)).clamp(-80.0, 80.0);
        let probability =
            (ql_math::norm_cdf(z1) + exponent.exp() * ql_math::norm_cdf(z2)).clamp(0.0, 1.0);
        if !probability.is_finite() {
            return Err(crate::errors::CcbError::InvalidRequest(
                "first-passage probability is non-finite".into(),
            ));
        }
        probability
    };
    let window_discount = (-0.5 * years_until_put_window_opens).exp();
    let accumulation_progress =
        (spec.already_accumulated_below_put_days as f64 / 30.0).clamp(0.0, 1.0);
    let thirty_day_dwell_factor = 0.65 + 0.35 * accumulation_progress;
    let effective_put_trigger_probability =
        (first_passage_put_touch_probability * window_discount * thirty_day_dwell_factor)
            .clamp(0.0, 1.0);
    let statutory_reset_floor_conversion_price = spec
        .audited_bps_floor
        .max(spec.sma20_stock_price.max(spec.prev_day_avg_stock_price));
    let post_max_reset_conversion_parity =
        100.0 * spec.spot_price / statutory_reset_floor_conversion_price;
    let is_bps_trapped_in_put_zone =
        post_max_reset_conversion_parity <= 100.0 * spec.put_trigger_ratio * 1.05;
    let issuer_cash_shortfall_ratio =
        ((spec.outstanding_par_cny - spec.issuer_unrestricted_cash_cny) / spec.outstanding_par_cny)
            .clamp(0.0, 1.0);
    let reset_effectiveness = if is_bps_trapped_in_put_zone {
        0.25
    } else {
        1.0
    };
    let issuer_proactive_reset_probability = (effective_put_trigger_probability
        * (0.40 + 0.60 * issuer_cash_shortfall_ratio)
        * reset_effectiveness)
        .clamp(0.0, 1.0);
    let put_present_value =
        spec.put_price_dirty * (-spec.risk_free_rate * years_until_put_window_opens).exp();
    let reset_package_value =
        post_max_reset_conversion_parity.max(spec.straight_bond_floor_value) + 8.0;
    let expected_put_or_reset_floor_value = (1.0 - effective_put_trigger_probability)
        * spec
            .straight_bond_floor_value
            .max(current_conversion_parity)
        + effective_put_trigger_probability
            * (issuer_proactive_reset_probability * reset_package_value
                + (1.0 - issuer_proactive_reset_probability) * put_present_value);
    let report = CbPutWindowGameReport {
        in_active_put_protection_window,
        years_until_put_window_opens,
        put_trigger_stock_price,
        current_conversion_parity,
        first_passage_put_touch_probability,
        effective_put_trigger_probability,
        statutory_reset_floor_conversion_price,
        post_max_reset_conversion_parity,
        is_bps_trapped_in_put_zone,
        issuer_cash_shortfall_ratio,
        issuer_proactive_reset_probability,
        expected_put_or_reset_floor_value,
    };
    if [
        report.years_until_put_window_opens,
        report.put_trigger_stock_price,
        report.current_conversion_parity,
        report.first_passage_put_touch_probability,
        report.effective_put_trigger_probability,
        report.statutory_reset_floor_conversion_price,
        report.post_max_reset_conversion_parity,
        report.issuer_cash_shortfall_ratio,
        report.issuer_proactive_reset_probability,
        report.expected_put_or_reset_floor_value,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game report is non-finite".into(),
        ));
    }
    Ok(report)
}

pub fn parity_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    clean_price: f64,
) -> ParityReport {
    let effective_spot = analytics_spot(market);
    let base_volatility = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let effective_volatility = analytics_volatility(market, base_volatility);
    let parity =
        contract.state.conversion_ratio * effective_spot / contract.spec.spec.face_per_unit * 100.0;
    let premium = clean_price - parity;
    let terminal_time = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or(0.0);
    let maturity_carry = market.discount_factor(terminal_time);
    let floor_estimate = contract.state.outstanding_principal * maturity_carry;
    let accrued_interest = active_coupon_accrual(contract)
        .map(|accrued| accrued.amount)
        .unwrap_or(0.0);
    let option_time = terminal_time;
    let rate = if option_time > 0.0 {
        (-maturity_carry.ln() / option_time).max(0.0)
    } else {
        0.0
    };
    let vanilla_equity_option_estimate = ql_vol::black_scholes_price(
        effective_spot,
        contract.state.conversion_price,
        effective_volatility,
        option_time,
        rate,
        0.0,
        true,
    );
    ParityReport {
        parity,
        premium,
        floor_estimate,
        accrued_interest,
        maturity_carry,
        vanilla_equity_option_estimate,
    }
}

/// A small AD smoke boundary used by risk consumers before the full lattice
/// bump report is replaced by a differentiable exercise variant.
pub fn parity_delta_with_ad(conversion_ratio: f64, face_per_unit: f64, spot: f64) -> (f64, f64) {
    let variable = ql_ad::Dual::<1>::variable(spot, 0);
    let value = variable * conversion_ratio / face_per_unit * 100.0;
    (value.val, value.d[0])
}

pub fn clean_dirty_report(contract: &ResolvedConvertibleBond, clean_price: f64) -> AccruedInterest {
    active_coupon_accrual(contract)
        .map(|mut result| {
            result.clean_price = clean_price;
            result.dirty_price =
                clean_price + result.amount / contract.spec.spec.face_per_unit * 100.0;
            result
        })
        .unwrap_or(AccruedInterest {
            amount: 0.0,
            fraction: 0.0,
            clean_price,
            dirty_price: clean_price,
        })
}

/// Accrued coupon amount quoted per 100 par at the contract valuation date.
pub fn accrued_interest_per_100(contract: &ResolvedConvertibleBond) -> f64 {
    active_coupon_accrual(contract)
        .map(|accrued| accrued.amount / contract.spec.spec.face_per_unit * 100.0)
        .unwrap_or(0.0)
}

/// Issuer action suggested by the current Chinese convertible-bond clause
/// state.  The action is deliberately descriptive: it does not mutate the
/// resolved contract or approve a corporate action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbIssuerClauseAction {
    ForceCallRedemption,
    ResetToDefendPut,
    PreparePutCashOutflow,
    ProactiveResetForEquityConversion,
    HoldAndObserve,
}

/// Point-in-time lifecycle boundaries and put-defence feasibility report.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbClauseLifecycleReport {
    pub days_to_conversion_open: i32,
    pub conversion_open: bool,
    pub days_to_call_window: Option<i32>,
    pub call_trigger_spot: Option<f64>,
    pub spot_distance_to_call_pct: Option<f64>,
    pub days_to_reset_window: Option<i32>,
    pub reset_trigger_spot: Option<f64>,
    pub spot_distance_to_reset_pct: Option<f64>,
    pub days_to_put_window: Option<i32>,
    pub put_trigger_spot: Option<f64>,
    pub effective_put_price_100: Option<f64>,
    pub put_defense_target_conversion_price: Option<f64>,
    pub csrc_statutory_floor: f64,
    pub put_defense_feasible_above_csrc_floor: Option<bool>,
    pub issuer_optimal_action: CbIssuerClauseAction,
}

/// Evaluate conversion, call, reset, and put boundaries together with the
/// issuer's deterministic put-defence decision rule.
pub fn evaluate_cb_clause_lifecycle_boundaries(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    ma20_spot: f64,
    prev_close: f64,
    audited_bps: f64,
    par_floor: f64,
    put_defense_horizon_days: u32,
) -> Result<CbClauseLifecycleReport, crate::errors::CbPricingError> {
    let spot = analytics_spot(market);
    if !spot.is_finite()
        || spot <= 0.0
        || !ma20_spot.is_finite()
        || ma20_spot <= 0.0
        || !prev_close.is_finite()
        || prev_close <= 0.0
        || !audited_bps.is_finite()
        || audited_bps < 0.0
        || !par_floor.is_finite()
        || par_floor < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "clause-lifecycle market and statutory inputs are outside their finite domain".into(),
        ));
    }
    let valuation_date = contract.valuation_date;
    let days_to_conversion_open =
        (contract.spec.spec.conversion.window_start - valuation_date).max(0);
    let conversion_open = contract.conversion_is_available(valuation_date);
    let conv_price = contract.state.conversion_price.max(1e-12);

    let days_to_call_window = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .map(|call| (call.start_date - valuation_date).max(0))
        .min();
    let call_trigger_spot = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .find_map(|call| call.trigger.map(|trigger| trigger.threshold * conv_price));
    let spot_distance_to_call_pct = call_trigger_spot.map(|call_spot| (call_spot - spot) / spot);

    let days_to_reset_window = contract
        .spec
        .spec
        .resets
        .iter()
        .map(|reset| (reset.effective_date - valuation_date).max(0))
        .min();
    let reset_trigger_spot = contract
        .spec
        .spec
        .resets
        .iter()
        .find_map(|reset| reset.trigger.map(|trigger| trigger.threshold * conv_price));
    let spot_distance_to_reset_pct =
        reset_trigger_spot.map(|reset_spot| (spot - reset_spot) / spot);

    let days_to_put_window = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .map(|put| (put.start_date - valuation_date).max(0))
        .min();
    let put_trigger_spot = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .find_map(|put| put.trigger.map(|trigger| trigger.threshold * conv_price));
    let accrued_100 = accrued_interest_per_100(contract);
    let effective_put_price_100 = contract.spec.spec.holder_puts.first().map(|put| {
        let put_100 = put.price * 100.0 / contract.spec.spec.face_per_unit;
        if put.clean_price {
            put_100 + accrued_100
        } else {
            put_100
        }
    });
    let put_defense_target_conversion_price = effective_put_price_100.map(|put_100| {
        let parity_defense_x = 100.0 * spot / put_100.max(1e-12);
        let trigger_defense_x = contract.spec.spec.holder_puts.iter().find_map(|put| {
            put.trigger
                .map(|trigger| spot / trigger.threshold.max(1e-12))
        });
        trigger_defense_x.map_or(parity_defense_x, |trigger_x| {
            parity_defense_x.min(trigger_x)
        })
    });
    let csrc_statutory_floor = ma20_spot
        .max(prev_close)
        .max(audited_bps)
        .max(par_floor)
        .max(1e-12);
    let put_defense_feasible_above_csrc_floor =
        put_defense_target_conversion_price.map(|target| target >= csrc_statutory_floor);

    let call_ready = days_to_call_window == Some(0)
        && !contract.state.in_call_waiver
        && call_trigger_spot.is_none_or(|call_spot| spot >= call_spot);
    let parity_100 =
        contract.state.conversion_ratio * spot / contract.spec.spec.face_per_unit * 100.0;
    let horizon = i32::try_from(put_defense_horizon_days).unwrap_or(i32::MAX);
    let put_threatened = days_to_put_window.is_some_and(|days| days <= horizon)
        && (put_trigger_spot.is_some_and(|put_spot| spot <= put_spot)
            || effective_put_price_100.is_some_and(|put_100| parity_100 < put_100));
    let issuer_optimal_action = if call_ready {
        CbIssuerClauseAction::ForceCallRedemption
    } else if put_threatened {
        if put_defense_feasible_above_csrc_floor == Some(true) {
            CbIssuerClauseAction::ResetToDefendPut
        } else {
            CbIssuerClauseAction::PreparePutCashOutflow
        }
    } else if reset_trigger_spot.is_some_and(|reset_spot| spot <= reset_spot)
        && csrc_statutory_floor < conv_price
    {
        CbIssuerClauseAction::ProactiveResetForEquityConversion
    } else {
        CbIssuerClauseAction::HoldAndObserve
    };

    Ok(CbClauseLifecycleReport {
        days_to_conversion_open,
        conversion_open,
        days_to_call_window,
        call_trigger_spot,
        spot_distance_to_call_pct,
        days_to_reset_window,
        reset_trigger_spot,
        spot_distance_to_reset_pct,
        days_to_put_window,
        put_trigger_spot,
        effective_put_price_100,
        put_defense_target_conversion_price,
        csrc_statutory_floor,
        put_defense_feasible_above_csrc_floor,
        issuer_optimal_action,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SzseExCouponPriceReport {
    pub cum_coupon_closing_price: f64,
    pub pre_tax_coupon_per_unit: f64,
    pub post_tax_coupon_per_unit: f64,
    pub exchange_ex_coupon_reference_price: f64,
    pub economic_post_tax_fair_ex_price: f64,
    pub tax_drag_per_unit: f64,
}

pub fn evaluate_szse_ex_coupon_reference_price(
    cum_coupon_closing_price: f64,
    pre_tax_coupon_per_unit: f64,
    tax_regime: CbInvestorTaxRegime,
) -> Result<SzseExCouponPriceReport, crate::errors::CbPricingError> {
    if !cum_coupon_closing_price.is_finite()
        || cum_coupon_closing_price <= 0.0
        || !pre_tax_coupon_per_unit.is_finite()
        || pre_tax_coupon_per_unit < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "SZSE ex-coupon inputs must be finite with positive price and non-negative coupon"
                .into(),
        ));
    }
    let post_tax_coupon_per_unit = pre_tax_coupon_per_unit * (1.0 - tax_regime.coupon_tax_rate());
    let exchange_ex_coupon_reference_price = cum_coupon_closing_price - pre_tax_coupon_per_unit;
    let economic_post_tax_fair_ex_price = cum_coupon_closing_price - post_tax_coupon_per_unit;
    let tax_drag_per_unit = pre_tax_coupon_per_unit - post_tax_coupon_per_unit;
    if [
        cum_coupon_closing_price,
        pre_tax_coupon_per_unit,
        post_tax_coupon_per_unit,
        exchange_ex_coupon_reference_price,
        economic_post_tax_fair_ex_price,
        tax_drag_per_unit,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(SzseExCouponPriceReport {
        cum_coupon_closing_price,
        pre_tax_coupon_per_unit,
        post_tax_coupon_per_unit,
        exchange_ex_coupon_reference_price,
        economic_post_tax_fair_ex_price,
        tax_drag_per_unit,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BondYieldAnalytics {
    pub dirty_price: f64,
    pub clean_price: f64,
    pub accrued_interest_100: f64,
    pub parity: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub pure_bond_value_continuous: f64,
    pub pure_bond_value_annual: f64,
    pub pure_bond_premium_rate: f64,
    pub ytm_pre_tax: Option<f64>,
    pub ytm_post_tax: Option<f64>,
    pub put_ytm_pre_tax: Option<f64>,
    pub macaulay_duration: Option<f64>,
    pub modified_duration: Option<f64>,
    pub convexity: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreeLineZone {
    SafeArbitrageZone,
    BalancedOffenseDefenseZone,
    AggressiveEquityZone,
    HighPremiumDefensiveZone,
}

impl ThreeLineZone {
    #[allow(non_upper_case_globals)]
    pub const SubstantialSafetyZone: Self = Self::BalancedOffenseDefenseZone;
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLineSafetyReport {
    pub debt_bottom_line: f64,
    pub debt_bottom_protection_pct: f64,
    pub discounted_put_floor: f64,
    pub pure_bond_value_annual: f64,
    pub put_trigger_spot: Option<f64>,
    pub call_trigger_spot: Option<f64>,
    pub call_trigger_parity: f64,
    pub put_ytm_pre_tax: Option<f64>,
    pub put_ytm_post_tax: Option<f64>,
    pub ytm_pre_tax: Option<f64>,
    pub ytm_post_tax: Option<f64>,
    pub zone: ThreeLineZone,
}

pub fn bond_yield_analytics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
) -> Result<BondYieldAnalytics, crate::errors::CbPricingError> {
    bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )
}

pub fn bond_yield_analytics_with_tax(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<BondYieldAnalytics, crate::errors::CbPricingError> {
    if !dirty_market_price.is_finite() || dirty_market_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "dirty market price must be finite and positive".into(),
        ));
    }
    let accrued = accrued_interest_per_100(contract);
    let clean = dirty_market_price - accrued;
    let parity = contract.state.conversion_ratio * analytics_spot(market)
        / contract.spec.spec.face_per_unit
        * 100.0;
    let conversion_premium_rate = if parity > 0.0 {
        dirty_market_price / parity - 1.0
    } else {
        0.0
    };
    let cashflows = future_bond_cashflows(contract);
    let pure_bond_value_continuous = cashflows
        .iter()
        .map(|(time, cash, _)| {
            *cash * market.discount_factor(*time) * market.survival_probability(*time)
        })
        .sum::<f64>();
    let annual_yield = credit_yield_annual.unwrap_or_else(|| {
        let time = contract.event_grid.times.last().copied().unwrap_or(0.0);
        if time > 0.0 {
            market.discount_factor(time).powf(-1.0 / time) - 1.0
        } else {
            0.0
        }
    });
    if !annual_yield.is_finite() || annual_yield <= -1.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "credit yield must be finite and greater than -100%".into(),
        ));
    }
    let pure_bond_value_annual = cashflows
        .iter()
        .map(|(time, cash, _)| *cash * (1.0 + annual_yield).powf(-*time))
        .sum::<f64>();
    let pure_bond_premium_rate = if pure_bond_value_annual > 0.0 {
        dirty_market_price / pure_bond_value_annual - 1.0
    } else {
        0.0
    };
    let pre_tax_cashflows = cashflows
        .iter()
        .map(|(time, cash, _)| (*time, *cash))
        .collect::<Vec<_>>();
    let ytm_pre_tax = solve_yield(dirty_market_price, &pre_tax_cashflows);
    let initial_outstanding_100 =
        contract.state.outstanding_principal / contract.spec.spec.face_per_unit * 100.0;
    let post_tax_cashflows = taxed_cashflows(
        &cashflows,
        initial_outstanding_100,
        tax_regime.coupon_tax_rate(),
    );
    let ytm_post_tax = solve_yield(dirty_market_price, &post_tax_cashflows);
    let put_ytm_pre_tax = future_put_yield(contract, dirty_market_price, &cashflows);
    let (macaulay_duration, modified_duration, convexity) = ytm_pre_tax
        .map(|yield_rate| duration_measures(yield_rate, &pre_tax_cashflows, dirty_market_price))
        .unwrap_or((None, None, None));
    Ok(BondYieldAnalytics {
        dirty_price: dirty_market_price,
        clean_price: clean,
        accrued_interest_100: accrued,
        parity,
        conversion_premium_rate,
        double_low: dirty_market_price + 100.0 * conversion_premium_rate,
        pure_bond_value_continuous,
        pure_bond_value_annual,
        pure_bond_premium_rate,
        ytm_pre_tax,
        ytm_post_tax,
        put_ytm_pre_tax,
        macaulay_duration,
        modified_duration,
        convexity,
    })
}

pub fn three_line_safety_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<ThreeLineSafetyReport, crate::errors::CbPricingError> {
    let analytics = bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        tax_regime,
    )?;
    let cashflows = future_bond_cashflows(contract);
    let annual_yield = credit_yield_annual.unwrap_or_else(|| {
        let time = contract.event_grid.times.last().copied().unwrap_or(0.0);
        if time > 0.0 {
            market.discount_factor(time).powf(-1.0 / time) - 1.0
        } else {
            0.0
        }
    });
    let discounted_put_floor = discounted_put_floor(contract, &cashflows, annual_yield);
    let debt_bottom_line = analytics.pure_bond_value_annual.max(discounted_put_floor);
    let debt_bottom_protection_pct = (debt_bottom_line - dirty_market_price) / dirty_market_price;
    let put_trigger_spot = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| {
            put.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        })
        .next();
    let call_trigger_spot = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| {
            call.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        })
        .next();
    let call_trigger_parity = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger.map(|trigger| trigger.threshold * 100.0))
        .next()
        .unwrap_or(130.0);
    let post_tax_cashflows = taxed_cashflows(
        &cashflows,
        contract.state.outstanding_principal / contract.spec.spec.face_per_unit * 100.0,
        tax_regime.coupon_tax_rate(),
    );
    let put_ytm_post_tax =
        future_put_yield_from_cashflows(contract, dirty_market_price, &post_tax_cashflows);
    let zone = classify_three_line_zone(
        analytics.conversion_premium_rate,
        debt_bottom_protection_pct,
        analytics.parity,
        dirty_market_price,
    );
    Ok(ThreeLineSafetyReport {
        debt_bottom_line,
        debt_bottom_protection_pct,
        discounted_put_floor,
        pure_bond_value_annual: analytics.pure_bond_value_annual,
        put_trigger_spot,
        call_trigger_spot,
        call_trigger_parity,
        put_ytm_pre_tax: analytics.put_ytm_pre_tax,
        put_ytm_post_tax,
        ytm_pre_tax: analytics.ytm_pre_tax,
        ytm_post_tax: analytics.ytm_post_tax,
        zone,
    })
}

fn discounted_put_floor(
    contract: &ResolvedConvertibleBond,
    cashflows: &[(f64, f64, f64)],
    annual_yield: f64,
) -> f64 {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })
        .unwrap_or((contract.valuation_date, 0.0));
    if put_date == contract.valuation_date {
        return 0.0;
    }
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    if !annual_yield.is_finite() || annual_yield <= -1.0 {
        return 0.0;
    }
    let value = cashflows
        .iter()
        .filter(|(time, _, _)| *time < put_time - 1e-12)
        .map(|(time, cash, _)| *cash * (1.0 + annual_yield).powf(-*time))
        .sum::<f64>();
    value
        + put_price * 100.0 / contract.spec.spec.face_per_unit
            * (1.0 + annual_yield).powf(-put_time)
}

fn future_put_yield_from_cashflows(
    contract: &ResolvedConvertibleBond,
    price: f64,
    cashflows: &[(f64, f64)],
) -> Option<f64> {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })?;
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    let mut put_cashflows = cashflows
        .iter()
        .filter(|(time, _)| *time < put_time - 1e-12)
        .copied()
        .collect::<Vec<_>>();
    put_cashflows.push((
        put_time,
        put_price * 100.0 / contract.spec.spec.face_per_unit,
    ));
    solve_yield(price, &put_cashflows)
}

fn classify_three_line_zone(
    conversion_premium_rate: f64,
    debt_bottom_protection_pct: f64,
    parity: f64,
    dirty_price: f64,
) -> ThreeLineZone {
    if debt_bottom_protection_pct >= 0.05 && conversion_premium_rate <= 0.10 {
        ThreeLineZone::SafeArbitrageZone
    } else if parity >= dirty_price * 0.95 && conversion_premium_rate <= 0.25 {
        ThreeLineZone::AggressiveEquityZone
    } else if debt_bottom_protection_pct >= -0.05 && conversion_premium_rate <= 0.35 {
        ThreeLineZone::BalancedOffenseDefenseZone
    } else {
        ThreeLineZone::HighPremiumDefensiveZone
    }
}

fn future_bond_cashflows(contract: &ResolvedConvertibleBond) -> Vec<(f64, f64, f64)> {
    let face_scale = 100.0 / contract.spec.spec.face_per_unit;
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_time = terminal_date
        .map(|date| (date - contract.valuation_date) as f64 / 365.0)
        .unwrap_or(0.0);
    let mut buckets: Vec<(f64, f64, f64)> = Vec::new();
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
    {
        let (is_bond, untaxed_principal) = match event.kind {
            crate::events::EventKind::Coupon => (true, 0.0),
            crate::events::EventKind::Redemption => {
                let time = (event.date - contract.valuation_date) as f64 / 365.0;
                (
                    true,
                    if time < terminal_time - 1e-12 {
                        event.cash_amount
                    } else {
                        0.0
                    },
                )
            }
            _ => (false, 0.0),
        };
        if !is_bond {
            continue;
        }
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        let cash = event.cash_amount * face_scale;
        // Coupon and redemption are deliberately separate in the event book,
        // but a final-coupon-included redemption produces two cashflows at the
        // exact same maturity timestamp.  Aggregate that timestamp here so
        // yield/tax consumers cannot tax one leg as if it were the whole
        // maturity amount.
        if let Some((_, amount, principal)) = buckets
            .iter_mut()
            .find(|(known_time, _, _)| (*known_time - time).abs() <= 1e-12)
        {
            *amount += cash;
            *principal += untaxed_principal * face_scale;
        } else {
            buckets.push((time.max(0.0), cash, untaxed_principal * face_scale));
        }
    }
    buckets
}

fn solve_yield(price: f64, cashflows: &[(f64, f64)]) -> Option<f64> {
    if cashflows.is_empty() || !price.is_finite() || price <= 0.0 {
        return None;
    }
    let horizon = cashflows
        .iter()
        .map(|(time, _)| *time)
        .filter(|time| time.is_finite() && *time > 0.0)
        .max_by(f64::total_cmp)?;
    let mut objective = |u: f64| {
        cashflows
            .iter()
            .map(|(time, cash)| *cash * (-u * *time).exp())
            .sum::<f64>()
            - price
    };
    let mut low_u = 0.05_f64.ln();
    let mut high_u = 6.0_f64.ln();
    let mut low = objective(low_u);
    let mut high = objective(high_u);
    let mut width = high_u - low_u;
    let mut iterations = 0;
    while low.is_finite() && high.is_finite() && low * high > 0.0 && iterations < 64 {
        if low > 0.0 && high > 0.0 {
            let next = (high_u + width).min(40.0);
            if next == high_u {
                break;
            }
            high_u = next;
            high = objective(high_u);
        } else if low < 0.0 && high < 0.0 {
            let next = (low_u - width).max(-20.0);
            if next == low_u {
                break;
            }
            low_u = next;
            low = objective(low_u);
        } else {
            break;
        }
        width *= 2.0;
        iterations += 1;
    }
    if !low.is_finite() || !high.is_finite() || low * high > 0.0 {
        return None;
    }
    let root = brent_solve(&mut objective, low_u, high_u, 1e-13, 300).ok()?;
    if !root.is_finite() {
        return None;
    }
    let yield_rate = root.exp() - 1.0;
    // Financial plausibility bound and a post-solve residual check.  The
    // latter catches roots returned near a pole when cashflows are almost
    // coincident with the valuation date.
    // Keep the legacy short-horizon analytical quote available for callers
    // that explicitly request it; the ETL engine marks these observations as
    // NearMaturityOrUnboundedYtm and excludes them from calibration/metrics.
    // Explosive short-horizon values therefore never reach Gold.
    if horizon < 5.0 / 365.0 {
        return yield_rate.is_finite().then_some(yield_rate);
    }
    if !yield_rate.is_finite() || yield_rate.abs() > 5.0 {
        return None;
    }
    let residual = objective(root).abs();
    let scale = price.max(1.0);
    (residual.is_finite() && residual <= 1e-8 * scale).then_some(yield_rate)
}

fn taxed_cashflows(
    cashflows: &[(f64, f64, f64)],
    initial_outstanding_100: f64,
    tax_rate: f64,
) -> Vec<(f64, f64)> {
    let after_tax_coupon = (1.0 - tax_rate).clamp(0.0, 1.0);
    let final_time = cashflows
        .iter()
        .map(|(time, _, _)| *time)
        .max_by(f64::total_cmp);
    let prior_partial_principal_100: f64 = cashflows
        .iter()
        .filter(|(time, _, _)| final_time.is_some_and(|maturity| *time < maturity - 1e-12))
        .map(|(_, _, principal)| *principal)
        .sum();
    cashflows
        .iter()
        .map(|(time, cash, principal)| {
            let net = if final_time.is_some_and(|maturity| (maturity - *time).abs() <= 1e-12) {
                let rem_par_100 = (initial_outstanding_100 - prior_partial_principal_100).max(0.0);
                if *cash > rem_par_100 {
                    rem_par_100 + after_tax_coupon * (*cash - rem_par_100)
                } else {
                    *cash
                }
            } else {
                (*cash - *principal).max(0.0) * after_tax_coupon + *principal
            };
            (*time, net)
        })
        .collect()
}

fn future_put_yield(
    contract: &ResolvedConvertibleBond,
    price: f64,
    cashflows: &[(f64, f64, f64)],
) -> Option<f64> {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })?;
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    let mut put_cashflows = cashflows
        .iter()
        .filter(|(time, _, _)| *time < put_time - 1e-12)
        .map(|(time, cash, _)| (*time, *cash))
        .collect::<Vec<_>>();
    put_cashflows.push((
        put_time,
        put_price * 100.0 / contract.spec.spec.face_per_unit,
    ));
    solve_yield(price, &put_cashflows)
}

fn duration_measures(
    yield_rate: f64,
    cashflows: &[(f64, f64)],
    price: f64,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    if !price.is_finite() || price <= 0.0 || yield_rate <= -1.0 {
        return (None, None, None);
    }
    let mut macaulay = 0.0;
    let mut convexity = 0.0;
    let one_plus_y_sq = (1.0 + yield_rate).powi(2);
    for (time, cash) in cashflows {
        let discount = (1.0 + yield_rate).powf(-*time);
        let weighted_pv = *time * *cash * discount;
        macaulay += weighted_pv;
        convexity += (*time + 1.0) * weighted_pv / one_plus_y_sq;
    }
    let macaulay = macaulay / price;
    let modified = macaulay / (1.0 + yield_rate);
    let convexity = convexity / price;
    (Some(macaulay), Some(modified), Some(convexity))
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallRedemptionRiskReport {
    pub call_trigger_spot: Option<f64>,
    pub current_qualifying_days: usize,
    pub required_days: usize,
    pub remaining_qualifying_days: usize,
    pub in_call_waiver: bool,
    pub call_active: bool,
    pub effective_call_price_100: f64,
    pub parity_100: f64,
    pub call_redemption_loss_pct: f64,
    pub forced_conversion_loss_pct: f64,
    pub notice_days: u32,
}

/// Evaluate how close the current state is to an issuer call and the losses
/// implied by accepting redemption or being forced into conversion.
pub fn evaluate_call_redemption_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    current_qualifying_days: usize,
) -> Result<CallRedemptionRiskReport, crate::errors::CbPricingError> {
    if !dirty_market_price.is_finite()
        || dirty_market_price <= 0.0
        || !analytics_spot(market).is_finite()
        || analytics_spot(market) <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "dirty market price and spot must be finite and positive".into(),
        ));
    }
    let active_call = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .find(|call| {
            contract.valuation_date >= call.start_date && contract.valuation_date <= call.end_date
        })
        .or_else(|| contract.spec.spec.issuer_calls.first());
    let call_window_active = active_call.is_some_and(|call| {
        contract.valuation_date >= call.start_date && contract.valuation_date <= call.end_date
    });
    let trigger = active_call.and_then(|call| call.trigger);
    let call_trigger_spot = trigger.map(|rule| rule.threshold * contract.state.conversion_price);
    let required_days = trigger.map_or(0, |rule| rule.required_days);
    let remaining_qualifying_days = required_days.saturating_sub(current_qualifying_days);
    let in_call_waiver = contract.state.in_call_waiver;
    let call_active = call_window_active
        && !in_call_waiver
        && active_call.is_some_and(|call| {
            call.trigger.is_none()
                || contract.state.soft_call_active
                || current_qualifying_days >= call.trigger.map_or(0, |rule| rule.required_days)
        });
    let accrued_100 = accrued_interest_per_100(contract);
    let effective_call_price_100 = active_call.map_or(dirty_market_price, |call| {
        let clean_100 = call.price * 100.0 / contract.spec.spec.face_per_unit;
        if call.clean_price {
            clean_100 + accrued_100
        } else {
            clean_100
        }
    });
    let parity_100 = contract.state.conversion_ratio * analytics_spot(market)
        / contract.spec.spec.face_per_unit
        * 100.0;
    let report = CallRedemptionRiskReport {
        call_trigger_spot,
        current_qualifying_days,
        required_days,
        remaining_qualifying_days,
        in_call_waiver,
        call_active,
        effective_call_price_100,
        parity_100,
        call_redemption_loss_pct: (effective_call_price_100 - dirty_market_price)
            / dirty_market_price,
        forced_conversion_loss_pct: (parity_100 - dirty_market_price) / dirty_market_price,
        notice_days: active_call.map_or(0, |call| call.notice_days),
    };
    if !report.call_trigger_spot.is_none_or(f64::is_finite)
        || ![
            report.effective_call_price_100,
            report.parity_100,
            report.call_redemption_loss_pct,
            report.forced_conversion_loss_pct,
        ]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DownwardResetGameReport {
    pub reset_trigger_spot: Option<f64>,
    pub current_qualifying_days: usize,
    pub required_days: usize,
    pub remaining_qualifying_days: usize,
    pub days_to_put_window: Option<i32>,
    pub csrc_statutory_floor: f64,
    pub is_below_bps: bool,
    pub current_parity_100: f64,
    pub max_post_reset_parity_100: f64,
    pub parity_uplift_100: f64,
}

/// Report the reset trigger progress, statutory floor, and maximum parity
/// uplift available if the issuer accepts a downward reset.
pub fn evaluate_downward_reset_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    current_qualifying_days: usize,
    ma20_spot: f64,
    prev_close: f64,
    audited_bps: f64,
    par_floor: f64,
) -> Result<DownwardResetGameReport, crate::errors::CbPricingError> {
    if !analytics_spot(market).is_finite()
        || analytics_spot(market) <= 0.0
        || !ma20_spot.is_finite()
        || !prev_close.is_finite()
        || !audited_bps.is_finite()
        || !par_floor.is_finite()
        || par_floor < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "reset-game inputs must be finite and in domain".into(),
        ));
    }
    let trigger = contract
        .spec
        .spec
        .resets
        .iter()
        .find_map(|rule| rule.trigger);
    let reset_trigger_spot = trigger.map(|rule| rule.threshold * contract.state.conversion_price);
    let required_days = trigger.map_or(0, |rule| rule.required_days);
    let remaining_qualifying_days = required_days.saturating_sub(current_qualifying_days);
    let days_to_put_window = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .map(|put| (put.start_date - contract.valuation_date).max(0))
        .min();
    let csrc_statutory_floor = ma20_spot
        .max(prev_close)
        .max(audited_bps)
        .max(par_floor)
        .max(1e-12);
    let current_parity_100 = contract.state.conversion_ratio * analytics_spot(market)
        / contract.spec.spec.face_per_unit
        * 100.0;
    let effective_new_price = csrc_statutory_floor
        .min(contract.state.conversion_price)
        .max(1e-12);
    let max_post_reset_parity_100 = 100.0 * analytics_spot(market) / effective_new_price;
    let report = DownwardResetGameReport {
        reset_trigger_spot,
        current_qualifying_days,
        required_days,
        remaining_qualifying_days,
        days_to_put_window,
        csrc_statutory_floor,
        is_below_bps: analytics_spot(market) < audited_bps,
        current_parity_100,
        max_post_reset_parity_100,
        parity_uplift_100: (max_post_reset_parity_100 - current_parity_100).max(0.0),
    };
    if !report.reset_trigger_spot.is_none_or(f64::is_finite)
        || ![
            report.csrc_statutory_floor,
            report.current_parity_100,
            report.max_post_reset_parity_100,
            report.parity_uplift_100,
        ]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Garch11VolForecastSpec {
    pub omega: f64,
    pub alpha: f64,
    pub beta: f64,
    pub trading_days_per_year: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Garch11VolForecastReport {
    pub current_daily_variance: f64,
    pub unconditional_daily_variance: f64,
    pub current_annualized_vol: f64,
    pub long_run_annualized_vol: f64,
    pub horizon_annualized_vol: f64,
    pub persistence: f64,
}

/// Filter a GARCH(1,1) variance and return current, long-run, and horizon
/// annualized volatility forecasts.
pub fn forecast_garch11_annualized_vol(
    spec: &Garch11VolForecastSpec,
    log_returns: &[f64],
    horizon_trading_days: usize,
) -> Result<Garch11VolForecastReport, crate::errors::CbPricingError> {
    let persistence = spec.alpha + spec.beta;
    if !spec.omega.is_finite()
        || spec.omega <= 0.0
        || !spec.alpha.is_finite()
        || spec.alpha < 0.0
        || !spec.beta.is_finite()
        || spec.beta < 0.0
        || !persistence.is_finite()
        || persistence >= 1.0
        || !spec.trading_days_per_year.is_finite()
        || spec.trading_days_per_year <= 0.0
        || horizon_trading_days == 0
        || log_returns.is_empty()
        || !all_finite(log_returns)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "GARCH(1,1) inputs are outside their finite domain".into(),
        ));
    }
    let unconditional_daily_variance = spec.omega / (1.0 - persistence);
    let mut h = unconditional_daily_variance;
    for &log_return in log_returns {
        h = spec.omega + spec.alpha * log_return * log_return + spec.beta * h;
    }
    let horizon = horizon_trading_days as f64;
    let horizon_daily_variance = if persistence <= 1e-12 || horizon == 1.0 {
        h
    } else {
        let decay_average = (1.0 - persistence.powf(horizon)) / (horizon * (1.0 - persistence));
        unconditional_daily_variance + (h - unconditional_daily_variance) * decay_average
    };
    let report = Garch11VolForecastReport {
        current_daily_variance: h,
        unconditional_daily_variance,
        current_annualized_vol: (spec.trading_days_per_year * h).max(0.0).sqrt(),
        long_run_annualized_vol: (spec.trading_days_per_year * unconditional_daily_variance)
            .max(0.0)
            .sqrt(),
        horizon_annualized_vol: (spec.trading_days_per_year * horizon_daily_variance)
            .max(0.0)
            .sqrt(),
        persistence,
    };
    if ![
        report.current_daily_variance,
        report.unconditional_daily_variance,
        report.current_annualized_vol,
        report.long_run_annualized_vol,
        report.horizon_annualized_vol,
        report.persistence,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbMispricingSignal {
    UndervaluedBuy,
    FairValueHold,
    OvervaluedSell,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbMispricingDeviationReport {
    pub latest_deviation: f64,
    pub mean_deviation: f64,
    pub std_deviation: f64,
    pub z_score: f64,
    pub half_life_days: Option<f64>,
    pub signal: CbMispricingSignal,
}

/// Analyze relative model/market CB deviations, including a demeaned AR(1)
/// mean-reversion half-life and threshold-based trading signal.
pub fn evaluate_cb_mispricing_deviation_series(
    model_prices: &[f64],
    market_prices: &[f64],
    z_threshold: f64,
) -> Result<CbMispricingDeviationReport, crate::errors::CbPricingError> {
    if model_prices.len() != market_prices.len()
        || model_prices.len() < 2
        || !z_threshold.is_finite()
        || z_threshold <= 0.0
        || model_prices
            .iter()
            .chain(market_prices.iter())
            .any(|price| !price.is_finite() || *price <= 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mispricing series inputs are outside their finite domain".into(),
        ));
    }
    let deviations = model_prices
        .iter()
        .zip(market_prices)
        .map(|(model, market)| (model - market) / market)
        .collect::<Vec<_>>();
    let n = deviations.len() as f64;
    let mean_deviation = deviations.iter().sum::<f64>() / n;
    let sum_squared = deviations
        .iter()
        .map(|deviation| {
            let centered = *deviation - mean_deviation;
            centered * centered
        })
        .sum::<f64>();
    let std_deviation = (sum_squared / (n - 1.0)).sqrt();
    let latest_deviation = *deviations.last().unwrap_or(&0.0);
    let z_score = if std_deviation > 1e-14 {
        (latest_deviation - mean_deviation) / std_deviation
    } else {
        0.0
    };
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for pair in deviations.windows(2) {
        let previous = pair[0] - mean_deviation;
        let current = pair[1] - mean_deviation;
        numerator += previous * current;
        denominator += previous * previous;
    }
    let phi = if denominator > 0.0 {
        numerator / denominator
    } else {
        f64::NAN
    };
    let half_life_days = if phi.is_finite() && phi > 0.0 && phi < 1.0 {
        Some(-2.0_f64.ln() / phi.ln())
    } else {
        None
    };
    let signal = if latest_deviation > 0.0 && z_score >= z_threshold {
        CbMispricingSignal::UndervaluedBuy
    } else if latest_deviation < 0.0 && z_score <= -z_threshold {
        CbMispricingSignal::OvervaluedSell
    } else {
        CbMispricingSignal::FairValueHold
    };
    let report = CbMispricingDeviationReport {
        latest_deviation,
        mean_deviation,
        std_deviation,
        z_score,
        half_life_days,
        signal,
    };
    if !all_finite(&deviations)
        || [
            report.latest_deviation,
            report.mean_deviation,
            report.std_deviation,
            report.z_score,
        ]
        .iter()
        .any(|value| !value.is_finite())
        || report
            .half_life_days
            .is_some_and(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbValuationQuadrant {
    DoubleLowGoldenPit,
    AggressiveEquity,
    DefensiveBondFloor,
    HighPriceHighPremiumRisk,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbUniverseEntry<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub dirty_market_price: f64,
    pub credit_yield_annual: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbRankedCandidate {
    pub id: InstrumentId,
    pub dirty_price: f64,
    pub parity: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub debt_bottom_line: f64,
    pub debt_bottom_protection_pct: f64,
    pub ytm_post_tax: Option<f64>,
    pub quadrant: CbValuationQuadrant,
    pub zone: ThreeLineZone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreeLineWeightingScheme {
    EqualWeight,
    InverseDoubleLow,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePortfolioConfig {
    pub tax_regime: CbInvestorTaxRegime,
    pub weighting: ThreeLineWeightingScheme,
    pub max_clean_price: f64,
    pub max_conversion_premium_rate: f64,
    pub min_post_tax_ytm: f64,
    pub call_risk_exit_clean_price: f64,
    pub max_single_weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePositionAllocation {
    pub id: String,
    pub weight: f64,
    pub zone: ThreeLineZone,
    pub quadrant: CbValuationQuadrant,
    pub clean_price: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub ytm_post_tax: Option<f64>,
    pub debt_bottom_protection_pct: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePortfolioReport {
    pub positions: Vec<ThreeLinePositionAllocation>,
    pub exit_rotation_ids: Vec<String>,
    pub invested_weight: f64,
    pub cash_reserve_weight: f64,
    pub weighted_clean_price: f64,
    pub weighted_conversion_premium_rate: f64,
    pub weighted_double_low: f64,
    pub weighted_post_tax_ytm: f64,
    pub weighted_debt_bottom_protection_pct: f64,
}

/// Rank a universe by the common double-low score while retaining the debt
/// bottom line and three-line safety classification used by book screens.
pub fn rank_double_low_universe(
    entries: &[CbUniverseEntry<'_>],
    tax_regime: CbInvestorTaxRegime,
    price_median_threshold: f64,
    premium_rate_threshold: f64,
) -> Result<Vec<CbRankedCandidate>, crate::errors::CbPricingError> {
    if !price_median_threshold.is_finite() || !premium_rate_threshold.is_finite() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "screen thresholds must be finite".into(),
        ));
    }
    let mut ranked = Vec::with_capacity(entries.len());
    for entry in entries {
        let analytics = bond_yield_analytics_with_tax(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            tax_regime,
        )?;
        let safety = three_line_safety_report(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            tax_regime,
        )?;
        if [
            analytics.dirty_price,
            analytics.parity,
            analytics.conversion_premium_rate,
            analytics.double_low,
            safety.debt_bottom_line,
            safety.debt_bottom_protection_pct,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || analytics
                .ytm_post_tax
                .is_some_and(|value| !value.is_finite())
        {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        let quadrant = if analytics.dirty_price <= price_median_threshold
            && analytics.conversion_premium_rate <= premium_rate_threshold
        {
            CbValuationQuadrant::DoubleLowGoldenPit
        } else if analytics.dirty_price > price_median_threshold
            && analytics.conversion_premium_rate <= premium_rate_threshold
        {
            CbValuationQuadrant::AggressiveEquity
        } else if analytics.dirty_price <= price_median_threshold
            && analytics.conversion_premium_rate > premium_rate_threshold
        {
            CbValuationQuadrant::DefensiveBondFloor
        } else {
            CbValuationQuadrant::HighPriceHighPremiumRisk
        };
        ranked.push(CbRankedCandidate {
            id: entry.contract.spec.spec.id.clone(),
            dirty_price: analytics.dirty_price,
            parity: analytics.parity,
            conversion_premium_rate: analytics.conversion_premium_rate,
            double_low: analytics.double_low,
            debt_bottom_line: safety.debt_bottom_line,
            debt_bottom_protection_pct: safety.debt_bottom_protection_pct,
            ytm_post_tax: analytics.ytm_post_tax,
            quadrant,
            zone: safety.zone,
        });
    }
    ranked.sort_by(|left, right| {
        left.double_low
            .total_cmp(&right.double_low)
            .then_with(|| left.id.cmp(&right.id))
    });
    Ok(ranked)
}

pub fn allocate_three_line_portfolio(
    entries: &[CbUniverseEntry<'_>],
    config: &ThreeLinePortfolioConfig,
) -> Result<ThreeLinePortfolioReport, crate::errors::CbPricingError> {
    if entries.is_empty() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "three-line portfolio entries must be non-empty".into(),
        ));
    }
    if !config.max_clean_price.is_finite() || config.max_clean_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_clean_price must be finite and positive".into(),
        ));
    }
    if !config.max_conversion_premium_rate.is_finite() || config.max_conversion_premium_rate < 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_conversion_premium_rate must be finite and non-negative".into(),
        ));
    }
    if !config.min_post_tax_ytm.is_finite() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "min_post_tax_ytm must be finite".into(),
        ));
    }
    if !config.call_risk_exit_clean_price.is_finite() || config.call_risk_exit_clean_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "call_risk_exit_clean_price must be finite and positive".into(),
        ));
    }
    if !config.max_single_weight.is_finite()
        || config.max_single_weight <= 0.0
        || config.max_single_weight > 1.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_single_weight must be finite and in (0, 1]".into(),
        ));
    }

    struct Candidate {
        id: String,
        clean_price: f64,
        conversion_premium_rate: f64,
        double_low: f64,
        ytm_post_tax: Option<f64>,
        safety: ThreeLineSafetyReport,
        quadrant: CbValuationQuadrant,
    }
    let mut candidates = Vec::with_capacity(entries.len());
    for entry in entries {
        let analytics = bond_yield_analytics_with_tax(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            config.tax_regime,
        )?;
        let safety = three_line_safety_report(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            config.tax_regime,
        )?;
        let quadrant = if analytics.dirty_price <= config.max_clean_price
            && analytics.conversion_premium_rate <= config.max_conversion_premium_rate
        {
            CbValuationQuadrant::DoubleLowGoldenPit
        } else if analytics.dirty_price > config.max_clean_price
            && analytics.conversion_premium_rate <= config.max_conversion_premium_rate
        {
            CbValuationQuadrant::AggressiveEquity
        } else if analytics.dirty_price <= config.max_clean_price
            && analytics.conversion_premium_rate > config.max_conversion_premium_rate
        {
            CbValuationQuadrant::DefensiveBondFloor
        } else {
            CbValuationQuadrant::HighPriceHighPremiumRisk
        };
        candidates.push(Candidate {
            id: entry.contract.spec.spec.id.as_str().to_owned(),
            clean_price: analytics.clean_price,
            conversion_premium_rate: analytics.conversion_premium_rate,
            double_low: analytics.double_low,
            ytm_post_tax: analytics.ytm_post_tax,
            safety,
            quadrant,
        });
    }
    candidates.sort_by(|left, right| {
        left.double_low
            .total_cmp(&right.double_low)
            .then_with(|| left.id.cmp(&right.id))
    });
    let mut exit_rotation_ids = candidates
        .iter()
        .filter(|candidate| candidate.clean_price >= config.call_risk_exit_clean_price)
        .map(|candidate| candidate.id.clone())
        .collect::<Vec<_>>();
    exit_rotation_ids.sort();

    let eligible = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| {
            candidate.clean_price <= config.max_clean_price
                && candidate.clean_price < config.call_risk_exit_clean_price
                && candidate.conversion_premium_rate <= config.max_conversion_premium_rate
                && candidate
                    .ytm_post_tax
                    .is_some_and(|ytm| ytm >= config.min_post_tax_ytm)
                && matches!(
                    candidate.safety.zone,
                    ThreeLineZone::SubstantialSafetyZone | ThreeLineZone::SafeArbitrageZone
                )
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let target_invested = (eligible.len() as f64 * config.max_single_weight).min(1.0);
    let raw_weights = eligible
        .iter()
        .map(|index| match config.weighting {
            ThreeLineWeightingScheme::EqualWeight => 1.0,
            ThreeLineWeightingScheme::InverseDoubleLow => {
                1.0 / candidates[*index].double_low.max(1.0)
            }
        })
        .collect::<Vec<_>>();
    let mut weights = vec![0.0; eligible.len()];
    if target_invested > 0.0 {
        let mut active = vec![true; eligible.len()];
        let mut remaining_target = target_invested;
        let mut remaining_raw = raw_weights.iter().sum::<f64>();
        loop {
            if remaining_target <= 1e-14 || remaining_raw <= 0.0 {
                break;
            }
            let mut capped = false;
            for index in 0..eligible.len() {
                if active[index]
                    && remaining_target * raw_weights[index] / remaining_raw
                        > config.max_single_weight
                {
                    weights[index] = config.max_single_weight;
                    active[index] = false;
                    remaining_target -= config.max_single_weight;
                    remaining_raw -= raw_weights[index];
                    capped = true;
                }
            }
            if !capped {
                for index in 0..eligible.len() {
                    if active[index] {
                        weights[index] = remaining_target * raw_weights[index] / remaining_raw;
                    }
                }
                break;
            }
        }
    }

    let positions = eligible
        .iter()
        .enumerate()
        .map(|(weight_index, candidate_index)| {
            let candidate = &candidates[*candidate_index];
            ThreeLinePositionAllocation {
                id: candidate.id.clone(),
                weight: weights[weight_index],
                zone: candidate.safety.zone,
                quadrant: candidate.quadrant,
                clean_price: candidate.clean_price,
                conversion_premium_rate: candidate.conversion_premium_rate,
                double_low: candidate.double_low,
                ytm_post_tax: candidate.ytm_post_tax,
                debt_bottom_protection_pct: candidate.safety.debt_bottom_protection_pct,
            }
        })
        .collect::<Vec<_>>();
    let invested_weight = positions
        .iter()
        .map(|position| position.weight)
        .sum::<f64>();
    let cash_reserve_weight = (1.0 - invested_weight).max(0.0);
    let normalization = invested_weight.max(1e-12);
    let weighted_clean_price = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.clean_price)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_conversion_premium_rate = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.conversion_premium_rate)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_double_low = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.double_low)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_post_tax_ytm = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.ytm_post_tax.unwrap_or(0.0))
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_debt_bottom_protection_pct = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.debt_bottom_protection_pct)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let report = ThreeLinePortfolioReport {
        positions,
        exit_rotation_ids,
        invested_weight,
        cash_reserve_weight,
        weighted_clean_price,
        weighted_conversion_premium_rate,
        weighted_double_low,
        weighted_post_tax_ytm,
        weighted_debt_bottom_protection_pct,
    };
    if [
        report.invested_weight,
        report.cash_reserve_weight,
        report.weighted_clean_price,
        report.weighted_conversion_premium_rate,
        report.weighted_double_low,
        report.weighted_post_tax_ytm,
        report.weighted_debt_bottom_protection_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.positions.iter().any(|position| {
            [
                position.weight,
                position.clean_price,
                position.conversion_premium_rate,
                position.double_low,
                position.debt_bottom_protection_pct,
            ]
            .iter()
            .any(|value| !value.is_finite())
                || position
                    .ytm_post_tax
                    .is_some_and(|value| !value.is_finite())
        })
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Payoff convention for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MandatoryConvertiblePayoffKind {
    /// Variable-ratio PERCS payoff with a capped conversion value.
    Percs {
        conversion_ratio: f64,
        cap_price: f64,
    },
    /// Variable-ratio DECS/PRIDES payoff bounded by lower and upper
    /// conversion prices.
    Decs {
        par_amount: f64,
        lower_conversion_price: f64,
        upper_conversion_price: f64,
    },
}

/// Market and contractual inputs for a mandatory convertible valuation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleSpec {
    pub maturity_years: f64,
    pub spot: f64,
    pub volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub coupon_schedule: Vec<(f64, f64)>,
    pub payoff: MandatoryConvertiblePayoffKind,
}

/// Present-value decomposition and sensitivities for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleValuationReport {
    pub fixed_income_coupon_pv: f64,
    pub forward_equity_leg_pv: f64,
    pub embedded_option_leg_pv: f64,
    pub total_price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub upper_conversion_ratio: f64,
    pub lower_conversion_ratio: f64,
}

fn mandatory_conversion_ratios(payoff: &MandatoryConvertiblePayoffKind) -> (f64, f64) {
    match *payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio, ..
        } => (conversion_ratio, conversion_ratio),
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } => (
            par_amount / lower_conversion_price,
            par_amount / upper_conversion_price,
        ),
    }
}

fn mandatory_option_leg<T: Real>(
    spot: T,
    volatility: T,
    maturity_years: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    payoff: &MandatoryConvertiblePayoffKind,
) -> T {
    let strike_time = T::from_f64(maturity_years);
    let rate = T::from_f64(risk_free_rate);
    let dividend = T::from_f64(dividend_yield);
    match *payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio,
            cap_price,
        } => {
            -T::from_f64(conversion_ratio)
                * ql_vol::black_scholes_price(
                    spot,
                    T::from_f64(cap_price),
                    volatility,
                    strike_time,
                    rate,
                    dividend,
                    true,
                )
        }
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } => {
            let r_high = par_amount / lower_conversion_price;
            let r_low = par_amount / upper_conversion_price;
            -T::from_f64(r_high)
                * ql_vol::black_scholes_price(
                    spot,
                    T::from_f64(lower_conversion_price),
                    volatility,
                    strike_time,
                    rate,
                    dividend,
                    true,
                )
                + T::from_f64(r_low)
                    * ql_vol::black_scholes_price(
                        spot,
                        T::from_f64(upper_conversion_price),
                        volatility,
                        strike_time,
                        rate,
                        dividend,
                        true,
                    )
        }
    }
}

fn mandatory_total_value<T: Real>(spec: &MandatoryConvertibleSpec, spot: T, volatility: T) -> T {
    let discount_rate = spec.risk_free_rate + spec.credit_spread;
    let coupon_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .fold(T::zero(), |sum, (time, amount)| {
            sum + T::from_f64(amount) * (-(T::from_f64(discount_rate) * time)).exp()
        });
    let (upper_ratio, _) = mandatory_conversion_ratios(&spec.payoff);
    let equity_leg = T::from_f64(upper_ratio)
        * spot
        * (-(T::from_f64(spec.dividend_yield) * spec.maturity_years)).exp();
    coupon_pv
        + equity_leg
        + mandatory_option_leg(
            spot,
            volatility,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.dividend_yield,
            &spec.payoff,
        )
}

/// Price a variable-ratio mandatory convertible (PERCS or DECS/PRIDES).
pub fn price_mandatory_convertible_decs_percs(
    spec: &MandatoryConvertibleSpec,
) -> Result<MandatoryConvertibleValuationReport, crate::errors::CbPricingError> {
    if !spec.maturity_years.is_finite()
        || spec.maturity_years <= 0.0
        || !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.volatility.is_finite()
        || spec.volatility < 0.0
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
        || !spec.credit_spread.is_finite()
        || spec.credit_spread < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible market inputs are outside their finite domain".into(),
        ));
    }
    if spec.coupon_schedule.iter().any(|(time, amount)| {
        !time.is_finite()
            || *time <= 0.0
            || *time > spec.maturity_years + 1e-12
            || !amount.is_finite()
            || *amount < 0.0
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible coupon schedule is invalid".into(),
        ));
    }
    match spec.payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio,
            cap_price,
        } if !conversion_ratio.is_finite()
            || conversion_ratio <= 0.0
            || !cap_price.is_finite()
            || cap_price <= 0.0 =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "PERCS conversion ratio and cap price must be finite and positive".into(),
            ));
        }
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } if !par_amount.is_finite()
            || par_amount <= 0.0
            || !lower_conversion_price.is_finite()
            || lower_conversion_price <= 0.0
            || !upper_conversion_price.is_finite()
            || upper_conversion_price <= lower_conversion_price =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "DECS par and conversion prices are invalid".into(),
            ));
        }
        _ => {}
    }

    let (upper_conversion_ratio, lower_conversion_ratio) =
        mandatory_conversion_ratios(&spec.payoff);
    let discount_rate = spec.risk_free_rate + spec.credit_spread;
    let fixed_income_coupon_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .map(|(time, amount)| amount * (-discount_rate * time).exp())
        .sum::<f64>();
    let forward_equity_leg_pv =
        upper_conversion_ratio * spec.spot * (-spec.dividend_yield * spec.maturity_years).exp();
    let embedded_option_leg_pv = mandatory_option_leg::<f64>(
        spec.spot,
        spec.volatility,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        &spec.payoff,
    );
    let total_price = fixed_income_coupon_pv + forward_equity_leg_pv + embedded_option_leg_pv;

    let spot_ad = Dual2::<1>::variable(spec.spot, 0);
    let value_spot = mandatory_total_value(spec, spot_ad, Dual2::<1>::from_f64(spec.volatility));
    let vol_ad = Dual::<1>::variable(spec.volatility, 0);
    let value_vol = mandatory_total_value(spec, Dual::<1>::from_f64(spec.spot), vol_ad);
    if !total_price.is_finite()
        || !fixed_income_coupon_pv.is_finite()
        || !forward_equity_leg_pv.is_finite()
        || !embedded_option_leg_pv.is_finite()
        || !upper_conversion_ratio.is_finite()
        || !lower_conversion_ratio.is_finite()
        || !value_spot.d1[0].is_finite()
        || !value_spot.d2[0][0].is_finite()
        || !value_vol.d[0].is_finite()
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(MandatoryConvertibleValuationReport {
        fixed_income_coupon_pv,
        forward_equity_leg_pv,
        embedded_option_leg_pv,
        total_price,
        delta: value_spot.d1[0],
        gamma: value_spot.d2[0][0],
        vega: value_vol.d[0],
        upper_conversion_ratio,
        lower_conversion_ratio,
    })
}

/// Inputs for an accreting, putable and callable zero-coupon convertible (LYON).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonSpec {
    pub spot: f64,
    pub conversion_ratio: f64,
    pub issue_price: f64,
    pub accreting_yield: f64,
    pub maturity_years: f64,
    pub call_protection_years: f64,
    pub call_premium_over_accreted_pct: f64,
    pub put_dates_years: [f64; 3],
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub steps: usize,
}

/// Valuation decomposition and sensitivities for an accreting LYON.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonReport {
    pub maturity_accreted_par: f64,
    pub straight_accreting_bond_floor: f64,
    pub putable_bond_floor: f64,
    pub total_lyon_price: f64,
    pub embedded_put_value: f64,
    pub conversion_and_call_option_value: f64,
    pub initial_parity: f64,
    pub yield_to_maturity_if_unconverted: f64,
    pub delta: f64,
    pub accreting_yield_dv01: f64,
}

fn lyon_max<T: Real>(left: T, right: T) -> T {
    if left.val() >= right.val() {
        left
    } else {
        right
    }
}

/// Evaluate the generic CRR/TF tree used by the accreting LYON report.
/// `include_equity` toggles conversion and issuer-call features while
/// `include_puts` toggles holder puts on their nearest tree dates.
pub fn eval_lyon_tree<T: Real>(
    spot: T,
    accreting_yield: T,
    spec: &AccretingLyonSpec,
    include_equity: bool,
    include_puts: bool,
) -> T {
    let steps = spec.steps.max(8);
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.volatility * dt.sqrt()).exp();
    let down = 1.0 / up.max(1e-15);
    let growth = ((spec.risk_free_rate - spec.dividend_yield) * dt).exp();
    let probability = if (up - down).abs() <= 1e-15 {
        0.5
    } else {
        ((growth - down) / (up - down)).clamp(0.0, 1.0)
    };
    let df_rf = (-spec.risk_free_rate * dt).exp();
    let df_credit = (-(spec.risk_free_rate + spec.credit_spread) * dt).exp();
    let mut put_steps = vec![false; steps + 1];
    if include_puts {
        for put_date in spec.put_dates_years.iter().copied() {
            if put_date > 0.0 && put_date < spec.maturity_years {
                let index = ((put_date / dt).round() as usize).min(steps);
                if index > 0 && index < steps {
                    put_steps[index] = true;
                }
            }
        }
    }

    let mut values = vec![T::zero(); steps + 1];
    let mut bonds = vec![T::zero(); steps + 1];
    let terminal_accreted =
        T::from_f64(spec.issue_price) * (accreting_yield * spec.maturity_years).exp();
    for j in 0..=steps {
        let stock_multiplier = up.powi(j as i32) * down.powi((steps - j) as i32);
        let stock = spot * T::from_f64(stock_multiplier);
        let conversion = T::from_f64(spec.conversion_ratio) * stock;
        if include_equity && conversion.val() >= terminal_accreted.val() {
            values[j] = conversion;
            bonds[j] = T::zero();
        } else {
            values[j] = terminal_accreted;
            bonds[j] = terminal_accreted;
        }
    }

    for index in (0..steps).rev() {
        let time = index as f64 * dt;
        let accreted = T::from_f64(spec.issue_price) * (accreting_yield * time).exp();
        let mut next_values = vec![T::zero(); index + 1];
        let mut next_bonds = vec![T::zero(); index + 1];
        for node in 0..=index {
            let expected_value = T::from_f64(probability) * values[node + 1]
                + T::from_f64(1.0 - probability) * values[node];
            let expected_bond = T::from_f64(probability) * bonds[node + 1]
                + T::from_f64(1.0 - probability) * bonds[node];
            let discounted_bond = T::from_f64(df_credit) * expected_bond;
            let mut value = T::from_f64(df_rf) * (expected_value - expected_bond) + discounted_bond;
            let mut bond = discounted_bond;

            if include_puts && put_steps[index] && value.val() < accreted.val() {
                value = accreted;
                bond = accreted;
            }

            if include_equity {
                let stock_multiplier = up.powi(node as i32) * down.powi((index - node) as i32);
                let stock = spot * T::from_f64(stock_multiplier);
                let conversion = T::from_f64(spec.conversion_ratio) * stock;
                if index as f64 * dt + 1e-12 >= spec.call_protection_years {
                    let call_price =
                        accreted * T::from_f64(1.0 + spec.call_premium_over_accreted_pct);
                    let cap = lyon_max(call_price, conversion);
                    if value.val() > cap.val() {
                        if conversion.val() >= call_price.val() {
                            value = conversion;
                            bond = T::zero();
                        } else {
                            value = call_price;
                            bond = bond.min_val(call_price).max_val(T::zero());
                        }
                    }
                }
                if conversion.val() >= value.val() {
                    value = conversion;
                    bond = T::zero();
                }
            }
            next_values[node] = value;
            next_bonds[node] = bond;
        }
        values = next_values;
        bonds = next_bonds;
    }
    values[0]
}

/// Price an accreting putable/callable LYON and report its decomposition.
pub fn price_accreting_lyon_convertible(
    spec: &AccretingLyonSpec,
) -> Result<AccretingLyonReport, crate::errors::CcbError> {
    let finite = [
        spec.spot,
        spec.conversion_ratio,
        spec.issue_price,
        spec.accreting_yield,
        spec.maturity_years,
        spec.call_protection_years,
        spec.call_premium_over_accreted_pct,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && all_finite(&spec.put_dates_years);
    if !finite
        || spec.spot <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.issue_price <= 0.0
        || spec.accreting_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.call_protection_years < 0.0
        || spec.call_protection_years > spec.maturity_years
        || spec.call_premium_over_accreted_pct < 0.0
        || spec.credit_spread < 0.0
        || spec.volatility <= 0.0
        || !(8..=2_000).contains(&spec.steps)
        || spec.put_dates_years.iter().any(|value| *value < 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "accreting LYON inputs are outside their finite domain".into(),
        ));
    }

    let maturity_accreted_par =
        spec.issue_price * (spec.accreting_yield * spec.maturity_years).exp();
    let straight_accreting_bond_floor = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        false,
        false,
    )
    .val();
    let putable_bond_floor = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        false,
        true,
    )
    .val();
    let spot_ad = Dual::<1>::variable(spec.spot, 0);
    let value_ad = eval_lyon_tree(
        spot_ad,
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        true,
        true,
    );
    let yield_ad = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::variable(spec.accreting_yield, 0),
        spec,
        true,
        true,
    );
    let total_lyon_price = value_ad.val();
    let delta = value_ad.d[0];
    let accreting_yield_dv01 = 1e-4 * yield_ad.d[0];
    let embedded_put_value = putable_bond_floor - straight_accreting_bond_floor;
    let conversion_and_call_option_value = total_lyon_price - putable_bond_floor;
    let initial_parity = spec.conversion_ratio * spec.spot;
    let yield_to_maturity_if_unconverted =
        (maturity_accreted_par / total_lyon_price).ln() / spec.maturity_years;
    let outputs = [
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(AccretingLyonReport {
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    })
}

/// Structural firm-value convertible-bond inputs following the
/// Brennan--Schwartz capital-structure formulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbSpec {
    pub firm_value: f64,
    pub asset_volatility: f64,
    pub asset_payout_yield: f64,
    pub risk_free_rate: f64,
    pub maturity_years: f64,
    pub initial_shares_outstanding: f64,
    pub cb_bonds_outstanding: f64,
    pub cb_par_per_bond: f64,
    pub cb_annual_coupon_per_bond: f64,
    pub conversion_ratio_per_bond: f64,
    pub call_price_per_bond: Option<f64>,
    pub senior_debt_total_face: f64,
    pub bankruptcy_cost_fraction: f64,
    pub steps: usize,
}

/// Structural firm-value convertible-bond valuation and sensitivities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbReport {
    pub per_bond_cb_price: f64,
    pub total_cb_issue_value: f64,
    pub senior_debt_value: f64,
    pub total_equity_value: f64,
    pub implied_stock_price_per_share: f64,
    pub endogenous_dilution_factor: f64,
    pub straight_risky_cb_floor_per_bond: f64,
    pub conversion_option_value_per_bond: f64,
    pub risk_neutral_bankruptcy_probability: f64,
    pub firm_asset_delta_per_bond: f64,
    pub implied_stock_delta_per_bond: f64,
}

/// Evaluate the AD-generic CRR firm-value tree.  The returned values are the
/// total convertible issue value, senior-debt value, and terminal
/// risk-neutral bankruptcy probability.
pub fn eval_bs_firm_tree<T: Real>(
    firm_value: T,
    spec: &BrennanSchwartzFirmCbSpec,
    allow_conversion_and_call: bool,
) -> (T, T, f64) {
    let steps = spec.steps;
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.asset_volatility * dt.sqrt()).exp();
    let down = 1.0 / up.max(1e-15);
    let growth = ((spec.risk_free_rate - spec.asset_payout_yield) * dt).exp();
    let probability = ((growth - down) / (up - down).max(1e-15)).clamp(0.0, 1.0);
    let one_minus_probability = 1.0 - probability;
    let discount = (-spec.risk_free_rate * dt).exp();
    let cb_issue_face = spec.cb_bonds_outstanding * spec.cb_par_per_bond;
    let senior_face = spec.senior_debt_total_face;
    let coupon_step = spec.cb_bonds_outstanding * spec.cb_annual_coupon_per_bond * dt;
    let dilution = spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond
        / (spec.initial_shares_outstanding
            + spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond);

    let mut values = vec![T::zero(); steps + 1];
    let mut senior = vec![T::zero(); steps + 1];
    let mut bankruptcy_probability = 0.0;
    let mut terminal_probabilities = vec![0.0_f64; steps + 1];
    if one_minus_probability <= 1e-14 {
        terminal_probabilities[steps] = 1.0;
    } else {
        terminal_probabilities[0] = one_minus_probability.powi(steps as i32);
        for j in 1..=steps {
            terminal_probabilities[j] =
                terminal_probabilities[j - 1] * (steps - j + 1) as f64 / j as f64 * probability
                    / one_minus_probability;
        }
    }
    for j in 0..=steps {
        let asset = firm_value * T::from_f64(up.powi(j as i32) * down.powi((steps - j) as i32));
        let liquidation = asset * (1.0 - spec.bankruptcy_cost_fraction);
        let is_default = asset.val() < senior_face + cb_issue_face;
        if is_default {
            bankruptcy_probability += terminal_probabilities[j];
            let debt = liquidation.min_val(T::from_f64(senior_face));
            let cb = (liquidation - T::from_f64(senior_face)).max_val(T::zero());
            senior[j] = debt;
            values[j] = cb;
        } else {
            senior[j] = T::from_f64(senior_face);
            let residual = asset - T::from_f64(senior_face);
            let contractual = T::from_f64(cb_issue_face + coupon_step);
            values[j] = if allow_conversion_and_call {
                contractual.max_val(T::from_f64(dilution) * residual)
            } else {
                residual.min_val(contractual).max_val(T::zero())
            };
        }
    }
    bankruptcy_probability = bankruptcy_probability.clamp(0.0, 1.0);

    for n in (0..steps).rev() {
        let mut next_values = vec![T::zero(); n + 1];
        let mut next_senior = vec![T::zero(); n + 1];
        for j in 0..=n {
            let expected_value = T::from_f64(probability) * values[j + 1]
                + T::from_f64(one_minus_probability) * values[j];
            let expected_senior = T::from_f64(probability) * senior[j + 1]
                + T::from_f64(one_minus_probability) * senior[j];
            let mut cb_value = T::from_f64(discount) * expected_value;
            let debt_value = T::from_f64(discount) * expected_senior;
            if n > 0 {
                cb_value += T::from_f64(coupon_step);
            }
            let asset = firm_value * T::from_f64(up.powi(j as i32) * down.powi((n - j) as i32));
            let residual = (asset - debt_value).max_val(T::zero());
            if allow_conversion_and_call {
                let conversion = T::from_f64(dilution) * residual;
                if let Some(call_per_bond) = spec.call_price_per_bond {
                    let call_total = spec.cb_bonds_outstanding * call_per_bond;
                    cb_value = cb_value.min_val(T::from_f64(call_total).max_val(conversion));
                }
                cb_value = cb_value.max_val(conversion);
            } else {
                cb_value = cb_value.min_val(residual);
            }
            next_values[j] = cb_value.max_val(T::zero());
            next_senior[j] = debt_value.max_val(T::zero());
        }
        values = next_values;
        senior = next_senior;
    }
    (values[0], senior[0], bankruptcy_probability)
}

/// Price a Brennan--Schwartz structural firm-value convertible bond and
/// expose endogenous dilution, decomposition, and AD deltas.
pub fn price_brennan_schwartz_firm_value_cb(
    spec: &BrennanSchwartzFirmCbSpec,
) -> Result<BrennanSchwartzFirmCbReport, crate::errors::CcbError> {
    let finite = [
        spec.firm_value,
        spec.asset_volatility,
        spec.asset_payout_yield,
        spec.risk_free_rate,
        spec.maturity_years,
        spec.initial_shares_outstanding,
        spec.cb_bonds_outstanding,
        spec.cb_par_per_bond,
        spec.cb_annual_coupon_per_bond,
        spec.conversion_ratio_per_bond,
        spec.senior_debt_total_face,
        spec.bankruptcy_cost_fraction,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.firm_value <= 0.0
        || spec.asset_volatility <= 0.0
        || spec.asset_payout_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.initial_shares_outstanding <= 0.0
        || spec.cb_bonds_outstanding <= 0.0
        || spec.cb_par_per_bond <= 0.0
        || spec.cb_annual_coupon_per_bond < 0.0
        || spec.conversion_ratio_per_bond <= 0.0
        || spec.senior_debt_total_face < 0.0
        || !(0.0..=0.95).contains(&spec.bankruptcy_cost_fraction)
        || !(8..=2_000).contains(&spec.steps)
        || spec
            .call_price_per_bond
            .is_some_and(|call| !call.is_finite() || call <= 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "Brennan-Schwartz firm-value inputs are outside their finite domain".into(),
        ));
    }

    let dilution = spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond
        / (spec.initial_shares_outstanding
            + spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond);
    let value_ad = eval_bs_firm_tree(Dual::<1>::variable(spec.firm_value, 0), spec, true);
    let straight = eval_bs_firm_tree(Dual::<1>::from_f64(spec.firm_value), spec, false);
    let total_cb_issue_value = value_ad.0.val();
    let senior_debt_value = value_ad.1.val();
    let total_equity_value =
        (spec.firm_value - senior_debt_value - total_cb_issue_value).max(1e-12);
    let implied_stock_price_per_share = total_equity_value / spec.initial_shares_outstanding;
    let firm_asset_delta_per_bond = value_ad.0.d[0] / spec.cb_bonds_outstanding;
    let equity_delta = (1.0 - value_ad.1.d[0] - value_ad.0.d[0]) / spec.initial_shares_outstanding;
    let implied_stock_delta_per_bond = firm_asset_delta_per_bond / equity_delta.max(1e-12);
    let straight_risky_cb_floor_per_bond = straight.0.val() / spec.cb_bonds_outstanding;
    let per_bond_cb_price = total_cb_issue_value / spec.cb_bonds_outstanding;
    let conversion_option_value_per_bond =
        (per_bond_cb_price - straight_risky_cb_floor_per_bond).max(0.0);
    let outputs = [
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        value_ad.2,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(BrennanSchwartzFirmCbReport {
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        endogenous_dilution_factor: dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        risk_neutral_bankruptcy_probability: value_ad.2,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    })
}

/// Inputs for the final-trading-days and settlement-timeline analysis of a
/// Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalTradingDaysSpec {
    pub trading_days_until_redemption_date: usize,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub bond_clean_price: f64,
    pub accrued_interest: f64,
    pub forced_redemption_payout_dirty: f64,
    pub daily_stock_volatility: f64,
    pub stock_borrow_able_for_t0_lock: bool,
    pub annualized_borrow_or_lock_cost_rate: f64,
    pub round_trip_commission_and_stamp_tax_rate: f64,
    pub unconverted_retail_holder_ratio: f64,
    pub remaining_outstanding_par_cny: f64,
}

impl CbFinalTradingDaysSpec {
    /// Bridge spot, conversion terms, clean quote and accrual. Remaining time
    /// uses a 252-day-year maturity proxy, not an announced early-call date.
    /// Redemption uses the stated maturity percentage; aggregate par, retail
    /// participation, fees and borrow availability are illustrative defaults.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            trading_days_until_redemption_date: (bridge.remaining_maturity_years * 252.0).ceil()
                as usize,
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            bond_clean_price: bridge.effective_clean_price_per_100,
            accrued_interest: bridge.accrued_interest_per_100,
            forced_redemption_payout_dirty: ctx.contract.spec.spec.maturity_redemption_pct,
            daily_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                / 252.0_f64.sqrt(),
            stock_borrow_able_for_t0_lock: false,
            annualized_borrow_or_lock_cost_rate: 0.03,
            round_trip_commission_and_stamp_tax_rate: 0.001,
            unconverted_retail_holder_ratio: 0.10,
            remaining_outstanding_par_cny: 1_000_000_000.0,
        };
        evaluate_cb_final_trading_days_and_settlement_timeline(&spec)?;
        Ok(spec)
    }
}

/// Timeline, forced-redemption, and conversion-arbitrage analytics for a
/// Chinese convertible bond approaching stated maturity or a forced call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalTradingDaysReport {
    pub bond_dirty_price: f64,
    pub conversion_ratio: f64,
    pub conversion_parity: f64,
    pub conversion_premium_rate: f64,
    pub is_trading_suspended_conversion_only_window: bool,
    pub remaining_secondary_trading_days: usize,
    pub remaining_conversion_days: usize,
    pub forced_redemption_loss_per_bond: f64,
    pub forced_redemption_loss_rate: f64,
    pub aggregate_unconverted_retail_loss_cny: f64,
    pub gross_discount_conversion_spread: f64,
    pub net_arbitrage_profit_per_bond: f64,
    pub overnight_unhedged_va_r_99_per_bond: f64,
    pub risk_adjusted_arbitrage_edge_per_bond: f64,
}

/// Evaluate the T-3 final-trading-day rule, forced-redemption loss, and
/// discount-conversion arbitrage economics.
pub fn evaluate_cb_final_trading_days_and_settlement_timeline(
    spec: &CbFinalTradingDaysSpec,
) -> Result<CbFinalTradingDaysReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.bond_clean_price,
        spec.accrued_interest,
        spec.forced_redemption_payout_dirty,
        spec.daily_stock_volatility,
        spec.annualized_borrow_or_lock_cost_rate,
        spec.round_trip_commission_and_stamp_tax_rate,
        spec.unconverted_retail_holder_ratio,
        spec.remaining_outstanding_par_cny,
    ];
    if !all_finite(&finite_inputs)
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.bond_clean_price <= 0.0
        || spec.accrued_interest < 0.0
        || spec.forced_redemption_payout_dirty <= 0.0
        || spec.daily_stock_volatility < 0.0
        || spec.annualized_borrow_or_lock_cost_rate < 0.0
        || spec.round_trip_commission_and_stamp_tax_rate < 0.0
        || spec.round_trip_commission_and_stamp_tax_rate >= 0.05
        || !(0.0..=1.0).contains(&spec.unconverted_retail_holder_ratio)
        || spec.remaining_outstanding_par_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "final-trading-days inputs must be finite and satisfy their domain constraints".into(),
        ));
    }

    let bond_dirty_price = spec.bond_clean_price + spec.accrued_interest;
    let conversion_ratio = 100.0 / spec.conversion_price;
    let conversion_parity = conversion_ratio * spec.spot_price;
    let conversion_premium_rate = (bond_dirty_price - conversion_parity) / conversion_parity;
    let is_trading_suspended_conversion_only_window = spec.trading_days_until_redemption_date < 3;
    let remaining_secondary_trading_days =
        spec.trading_days_until_redemption_date.saturating_sub(3);
    let remaining_conversion_days = spec.trading_days_until_redemption_date;

    let reference_market_value = bond_dirty_price.max(conversion_parity);
    let forced_redemption_loss_per_bond =
        (reference_market_value - spec.forced_redemption_payout_dirty).max(0.0);
    let forced_redemption_loss_rate = forced_redemption_loss_per_bond / reference_market_value;
    let aggregate_unconverted_retail_loss_cny = (spec.remaining_outstanding_par_cny / 100.0)
        * spec.unconverted_retail_holder_ratio
        * (conversion_parity - spec.forced_redemption_payout_dirty).max(0.0);

    let gross_discount_conversion_spread = conversion_parity - bond_dirty_price;
    let lock_cost_per_bond = if spec.stock_borrow_able_for_t0_lock {
        conversion_parity * spec.annualized_borrow_or_lock_cost_rate / 252.0
    } else {
        0.0
    };
    let net_arbitrage_profit_per_bond = conversion_parity
        * (1.0 - spec.round_trip_commission_and_stamp_tax_rate)
        - bond_dirty_price
        - lock_cost_per_bond;
    let overnight_unhedged_va_r_99_per_bond = if spec.stock_borrow_able_for_t0_lock {
        0.0
    } else {
        2.326_347_874_040_840_8 * spec.daily_stock_volatility * conversion_parity
    };
    let risk_adjusted_arbitrage_edge_per_bond =
        net_arbitrage_profit_per_bond - 0.5 * overnight_unhedged_va_r_99_per_bond;

    let report = CbFinalTradingDaysReport {
        bond_dirty_price,
        conversion_ratio,
        conversion_parity,
        conversion_premium_rate,
        is_trading_suspended_conversion_only_window,
        remaining_secondary_trading_days,
        remaining_conversion_days,
        forced_redemption_loss_per_bond,
        forced_redemption_loss_rate,
        aggregate_unconverted_retail_loss_cny,
        gross_discount_conversion_spread,
        net_arbitrage_profit_per_bond,
        overnight_unhedged_va_r_99_per_bond,
        risk_adjusted_arbitrage_edge_per_bond,
    };
    if [
        report.bond_dirty_price,
        report.conversion_ratio,
        report.conversion_parity,
        report.conversion_premium_rate,
        report.forced_redemption_loss_per_bond,
        report.forced_redemption_loss_rate,
        report.aggregate_unconverted_retail_loss_cny,
        report.gross_discount_conversion_spread,
        report.net_arbitrage_profit_per_bond,
        report.overnight_unhedged_va_r_99_per_bond,
        report.risk_adjusted_arbitrage_edge_per_bond,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "final-trading-days result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketVolScissorsSpec {
    pub spot_price: f64,
    pub conversion_price: f64,
    pub cb_credit_adjusted_implied_vol: f64,
    pub listed_option_atm_implied_vol: f64,
    pub listed_option_skew_slope_per_log_moneyness: f64,
    pub listed_option_smile_curvature: f64,
    pub realized_equity_volatility: f64,
    pub cb_vega_per_vol_point_100: f64,
    pub cb_equity_gamma_100: f64,
    pub daily_delta_hedge_turnover_cost_100: f64,
}

impl CbCrossMarketVolScissorsSpec {
    /// Seed a neutral-basis scenario with observed equity volatility (30% only
    /// when absent) for all three volatility inputs. Flat smile, 0.50 vega per
    /// vol point, 0.02 gamma and 0.01 daily cost are illustrative assumptions;
    /// this does not calibrate CB implied or historical realized volatility.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility);
        let spec = Self {
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_credit_adjusted_implied_vol: volatility,
            listed_option_atm_implied_vol: volatility,
            listed_option_skew_slope_per_log_moneyness: 0.0,
            listed_option_smile_curvature: 0.0,
            realized_equity_volatility: volatility,
            cb_vega_per_vol_point_100: 0.50,
            cb_equity_gamma_100: 0.02,
            daily_delta_hedge_turnover_cost_100: 0.01,
        };
        evaluate_cb_equity_option_vol_scissors_and_arb(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketVolScissorsReport {
    pub log_strike_moneyness: f64,
    pub listed_skew_adjusted_implied_vol: f64,
    pub cross_market_vol_scissors_vol_pts: f64,
    pub realized_vs_cb_vol_spread_vol_pts: f64,
    pub vega_relative_value_edge_100: f64,
    pub expected_daily_gamma_scalping_pnl_100: f64,
    pub net_daily_carry_after_hedge_cost_100: f64,
    pub annualized_net_gamma_carry_100: f64,
}

pub fn evaluate_cb_equity_option_vol_scissors_and_arb(
    spec: &CbCrossMarketVolScissorsSpec,
) -> Result<CbCrossMarketVolScissorsReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.cb_credit_adjusted_implied_vol,
        spec.listed_option_atm_implied_vol,
        spec.listed_option_skew_slope_per_log_moneyness,
        spec.listed_option_smile_curvature,
        spec.realized_equity_volatility,
        spec.cb_vega_per_vol_point_100,
        spec.cb_equity_gamma_100,
        spec.daily_delta_hedge_turnover_cost_100,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "cross-market volatility inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || !(0.0 < spec.cb_credit_adjusted_implied_vol
            && spec.cb_credit_adjusted_implied_vol <= 3.0)
        || !(0.0 < spec.listed_option_atm_implied_vol && spec.listed_option_atm_implied_vol <= 3.0)
        || !(-2.0..=2.0).contains(&spec.listed_option_skew_slope_per_log_moneyness)
        || !(0.0..=5.0).contains(&spec.listed_option_smile_curvature)
        || !(0.0 < spec.realized_equity_volatility && spec.realized_equity_volatility <= 3.0)
        || spec.cb_vega_per_vol_point_100 <= 0.0
        || spec.cb_equity_gamma_100 < 0.0
        || spec.daily_delta_hedge_turnover_cost_100 < 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "cross-market volatility inputs are outside their domains".into(),
        ));
    }

    let log_strike_moneyness = (spec.conversion_price / spec.spot_price).ln();
    let listed_skew_adjusted_implied_vol = (spec.listed_option_atm_implied_vol
        + spec.listed_option_skew_slope_per_log_moneyness * log_strike_moneyness
        + 0.5 * spec.listed_option_smile_curvature * log_strike_moneyness * log_strike_moneyness)
        .max(0.01);
    let cross_market_vol_scissors_vol_pts =
        100.0 * (listed_skew_adjusted_implied_vol - spec.cb_credit_adjusted_implied_vol);
    let realized_vs_cb_vol_spread_vol_pts =
        100.0 * (spec.realized_equity_volatility - spec.cb_credit_adjusted_implied_vol);
    let vega_relative_value_edge_100 =
        cross_market_vol_scissors_vol_pts * spec.cb_vega_per_vol_point_100;
    let expected_daily_gamma_scalping_pnl_100 = 0.5
        * spec.cb_equity_gamma_100
        * spec.spot_price
        * spec.spot_price
        * (spec.realized_equity_volatility * spec.realized_equity_volatility
            - spec.cb_credit_adjusted_implied_vol * spec.cb_credit_adjusted_implied_vol)
        / 252.0;
    let net_daily_carry_after_hedge_cost_100 =
        expected_daily_gamma_scalping_pnl_100 - spec.daily_delta_hedge_turnover_cost_100;
    let annualized_net_gamma_carry_100 = 252.0 * net_daily_carry_after_hedge_cost_100;
    let report = CbCrossMarketVolScissorsReport {
        log_strike_moneyness,
        listed_skew_adjusted_implied_vol,
        cross_market_vol_scissors_vol_pts,
        realized_vs_cb_vol_spread_vol_pts,
        vega_relative_value_edge_100,
        expected_daily_gamma_scalping_pnl_100,
        net_daily_carry_after_hedge_cost_100,
        annualized_net_gamma_carry_100,
    };
    if [
        report.log_strike_moneyness,
        report.listed_skew_adjusted_implied_vol,
        report.cross_market_vol_scissors_vol_pts,
        report.realized_vs_cb_vol_spread_vol_pts,
        report.vega_relative_value_edge_100,
        report.expected_daily_gamma_scalping_pnl_100,
        report.net_daily_carry_after_hedge_cost_100,
        report.annualized_net_gamma_carry_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "cross-market volatility result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbSpec {
    pub spot_price: f64,
    pub warrant_exercise_price: f64,
    pub warrants_per_100_par_bond: f64,
    pub shares_per_warrant: f64,
    pub existing_shares_outstanding_million: f64,
    pub total_bond_issue_par_million_cny: f64,
    pub bond_maturity_years: f64,
    pub warrant_expiry_years: f64,
    pub bond_annual_coupon_rate: f64,
    pub straight_bond_ytm: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub secondary_bond_market_price_100: f64,
    pub secondary_single_warrant_market_price: f64,
}

impl DetachableWarrantCbSpec {
    /// Seed a hypothetical detachable package, not an inferred warrant contract.
    /// Use the conversion price as exercise price, one share per warrant and
    /// 100/exercise-price warrants per bond. Assume 1,000 million existing shares
    /// and issue par, a 1% coupon, 4% straight yield, 2.5% risk-free rate and no
    /// dividends. The engine floor and option component proxy stripped quotes;
    /// the single-warrant quote has a 0.01 floor. Expiry is at most three years,
    /// and missing equity volatility defaults to 30%.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let warrant_exercise_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let warrants_per_100_par_bond = 100.0 / warrant_exercise_price;
        let spec = Self {
            spot_price: ctx.market.spot,
            warrant_exercise_price,
            warrants_per_100_par_bond,
            shares_per_warrant: 1.0,
            existing_shares_outstanding_million: 1_000.0,
            total_bond_issue_par_million_cny: 1_000.0,
            bond_maturity_years: bridge.remaining_maturity_years,
            warrant_expiry_years: bridge.remaining_maturity_years.min(3.0),
            bond_annual_coupon_rate: 0.01,
            straight_bond_ytm: 0.04,
            risk_free_rate: 0.025,
            dividend_yield: 0.0,
            equity_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            secondary_bond_market_price_100: bridge.engine_bond_floor_per_100,
            secondary_single_warrant_market_price: (bridge.engine_equity_option_value_per_100
                / warrants_per_100_par_bond)
                .max(0.01),
        };
        evaluate_detachable_warrant_cb_and_stripping_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbReport {
    pub stripped_straight_bond_theoretical_value_100: f64,
    pub total_new_shares_if_exercised_million: f64,
    pub galai_schneller_dilution_factor: f64,
    pub undiluted_single_warrant_bs_value: f64,
    pub dilution_adjusted_single_warrant_value: f64,
    pub detached_warrant_package_theoretical_value_100: f64,
    pub combined_theoretical_package_value_100: f64,
    pub combined_secondary_market_package_price_100: f64,
    pub primary_subscription_stripping_profit_100: f64,
    pub implied_bond_credit_spread_bps: f64,
    pub gross_secondary_financing_cash_inflow_million_cny: f64,
}

pub fn evaluate_detachable_warrant_cb_and_stripping_arbitrage(
    spec: &DetachableWarrantCbSpec,
) -> Result<DetachableWarrantCbReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.warrants_per_100_par_bond,
        spec.shares_per_warrant,
        spec.existing_shares_outstanding_million,
        spec.total_bond_issue_par_million_cny,
        spec.bond_maturity_years,
        spec.warrant_expiry_years,
        spec.bond_annual_coupon_rate,
        spec.straight_bond_ytm,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.secondary_bond_market_price_100,
        spec.secondary_single_warrant_market_price,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.warrant_exercise_price <= 0.0
        || spec.warrants_per_100_par_bond <= 0.0
        || spec.shares_per_warrant <= 0.0
        || spec.existing_shares_outstanding_million <= 0.0
        || spec.total_bond_issue_par_million_cny <= 0.0
        || !(0.0 < spec.bond_maturity_years && spec.bond_maturity_years <= 15.0)
        || !(0.0 < spec.warrant_expiry_years
            && spec.warrant_expiry_years <= spec.bond_maturity_years)
        || !(0.0..=0.20).contains(&spec.bond_annual_coupon_rate)
        || !(0.0 < spec.straight_bond_ytm && spec.straight_bond_ytm <= 0.25)
        || !(-0.02..=0.15).contains(&spec.risk_free_rate)
        || !(0.0..=0.15).contains(&spec.dividend_yield)
        || !(0.0 < spec.equity_volatility && spec.equity_volatility <= 2.5)
        || spec.secondary_bond_market_price_100 <= 0.0
        || spec.secondary_single_warrant_market_price <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs are outside their domains".into(),
        ));
    }

    let n_years = spec.bond_maturity_years.ceil() as usize;
    let mut stripped_straight_bond_theoretical_value_100 = 0.0;
    for k in 1..=n_years {
        let t_k = spec.bond_maturity_years - (n_years - k) as f64;
        if t_k > 0.0 {
            stripped_straight_bond_theoretical_value_100 +=
                100.0 * spec.bond_annual_coupon_rate * (-spec.straight_bond_ytm * t_k).exp();
        }
    }
    stripped_straight_bond_theoretical_value_100 +=
        100.0 * (-spec.straight_bond_ytm * spec.bond_maturity_years).exp();

    let total_certificates_million = spec.total_bond_issue_par_million_cny / 100.0;
    let total_new_shares_if_exercised_million =
        total_certificates_million * spec.warrants_per_100_par_bond * spec.shares_per_warrant;
    let galai_schneller_dilution_factor = spec.existing_shares_outstanding_million
        / (spec.existing_shares_outstanding_million + total_new_shares_if_exercised_million);
    let call_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.equity_volatility,
        spec.warrant_expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let undiluted_single_warrant_bs_value = spec.shares_per_warrant * call_per_share;
    let dilution_adjusted_single_warrant_value =
        galai_schneller_dilution_factor * undiluted_single_warrant_bs_value;
    let detached_warrant_package_theoretical_value_100 =
        spec.warrants_per_100_par_bond * dilution_adjusted_single_warrant_value;
    let combined_theoretical_package_value_100 = stripped_straight_bond_theoretical_value_100
        + detached_warrant_package_theoretical_value_100;
    let combined_secondary_market_package_price_100 = spec.secondary_bond_market_price_100
        + spec.warrants_per_100_par_bond * spec.secondary_single_warrant_market_price;
    let primary_subscription_stripping_profit_100 =
        combined_secondary_market_package_price_100 - 100.0;
    let implied_bond_credit_spread_bps = 10_000.0 * (spec.straight_bond_ytm - spec.risk_free_rate);
    let gross_secondary_financing_cash_inflow_million_cny =
        total_new_shares_if_exercised_million * spec.warrant_exercise_price;
    let report = DetachableWarrantCbReport {
        stripped_straight_bond_theoretical_value_100,
        total_new_shares_if_exercised_million,
        galai_schneller_dilution_factor,
        undiluted_single_warrant_bs_value,
        dilution_adjusted_single_warrant_value,
        detached_warrant_package_theoretical_value_100,
        combined_theoretical_package_value_100,
        combined_secondary_market_package_price_100,
        primary_subscription_stripping_profit_100,
        implied_bond_credit_spread_bps,
        gross_secondary_financing_cash_inflow_million_cny,
    };
    if [
        report.stripped_straight_bond_theoretical_value_100,
        report.total_new_shares_if_exercised_million,
        report.galai_schneller_dilution_factor,
        report.undiluted_single_warrant_bs_value,
        report.dilution_adjusted_single_warrant_value,
        report.detached_warrant_package_theoretical_value_100,
        report.combined_theoretical_package_value_100,
        report.combined_secondary_market_package_price_100,
        report.primary_subscription_stripping_profit_100,
        report.implied_bond_credit_spread_bps,
        report.gross_secondary_financing_cash_inflow_million_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorScheduleRow {
    pub payment_time_years: f64,
    pub cashflow_per_100: f64,
    pub benchmark_risk_free_zero_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorCreditSpreadDecompositionSpec {
    pub cb_market_dirty_price_100: f64,
    pub rating_credit_spread_bps: f64,
    pub liquidity_illiquidity_discount_spread_bps: f64,
    pub schedule: Vec<CbBondFloorScheduleRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorCreditSpreadDecompositionReport {
    pub risk_free_treasury_floor_100: f64,
    pub rating_adjusted_pure_bond_floor_100: f64,
    pub liquidity_adjusted_conservative_bond_floor_100: f64,
    pub credit_spread_valuation_haircut_100: f64,
    pub pure_bond_premium_100: f64,
    pub pure_bond_premium_ratio: f64,
    pub max_downside_to_pure_bond_floor_ratio: f64,
    pub bond_floor_modified_duration: f64,
    pub bond_floor_50bps_spread_widening_loss_100: f64,
}

pub fn evaluate_cb_bond_floor_and_credit_spread_cushion(
    spec: &CbBondFloorCreditSpreadDecompositionSpec,
) -> Result<CbBondFloorCreditSpreadDecompositionReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite() || spec.cb_market_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond market dirty price must be finite and positive".into(),
        ));
    }
    if !spec.rating_credit_spread_bps.is_finite()
        || !(0.0..=3000.0).contains(&spec.rating_credit_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "rating credit spread must be finite and in [0, 3000] bps".into(),
        ));
    }
    if !spec.liquidity_illiquidity_discount_spread_bps.is_finite()
        || !(0.0..=1000.0).contains(&spec.liquidity_illiquidity_discount_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "liquidity discount spread must be finite and in [0, 1000] bps".into(),
        ));
    }
    if spec.schedule.is_empty() {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor cashflow schedule must not be empty".into(),
        ));
    }
    if spec.schedule.iter().any(|row| {
        !row.payment_time_years.is_finite()
            || row.payment_time_years <= 0.0
            || row.payment_time_years > 10.0
            || !row.cashflow_per_100.is_finite()
            || row.cashflow_per_100 <= 0.0
            || row.cashflow_per_100 > 150.0
            || !row.benchmark_risk_free_zero_rate.is_finite()
            || !(-0.02..=0.15).contains(&row.benchmark_risk_free_zero_rate)
    }) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor schedule rows are outside their domains".into(),
        ));
    }
    if !spec
        .schedule
        .windows(2)
        .all(|window| window[1].payment_time_years > window[0].payment_time_years)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor schedule payment times must be strictly increasing".into(),
        ));
    }

    let s_credit = spec.rating_credit_spread_bps * 1e-4;
    let s_liq = spec.liquidity_illiquidity_discount_spread_bps * 1e-4;
    let risk_free_treasury_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-row.benchmark_risk_free_zero_rate * row.payment_time_years).exp()
        })
        .sum::<f64>();
    let rating_adjusted_pure_bond_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit) * row.payment_time_years).exp()
        })
        .sum::<f64>();
    let liquidity_adjusted_conservative_bond_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit + s_liq) * row.payment_time_years)
                    .exp()
        })
        .sum::<f64>();
    let credit_spread_valuation_haircut_100 =
        risk_free_treasury_floor_100 - rating_adjusted_pure_bond_floor_100;
    let pure_bond_premium_100 =
        spec.cb_market_dirty_price_100 - rating_adjusted_pure_bond_floor_100;
    let pure_bond_premium_ratio =
        spec.cb_market_dirty_price_100 / rating_adjusted_pure_bond_floor_100 - 1.0;
    let max_downside_to_pure_bond_floor_ratio = ((spec.cb_market_dirty_price_100
        - rating_adjusted_pure_bond_floor_100)
        / spec.cb_market_dirty_price_100)
        .max(0.0);
    let bond_floor_modified_duration = spec
        .schedule
        .iter()
        .map(|row| {
            row.payment_time_years
                * row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit) * row.payment_time_years).exp()
        })
        .sum::<f64>()
        / rating_adjusted_pure_bond_floor_100;
    let floor_plus_50bps = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit + 0.0050)
                    * row.payment_time_years)
                    .exp()
        })
        .sum::<f64>();
    let bond_floor_50bps_spread_widening_loss_100 =
        rating_adjusted_pure_bond_floor_100 - floor_plus_50bps;

    let report = CbBondFloorCreditSpreadDecompositionReport {
        risk_free_treasury_floor_100,
        rating_adjusted_pure_bond_floor_100,
        liquidity_adjusted_conservative_bond_floor_100,
        credit_spread_valuation_haircut_100,
        pure_bond_premium_100,
        pure_bond_premium_ratio,
        max_downside_to_pure_bond_floor_ratio,
        bond_floor_modified_duration,
        bond_floor_50bps_spread_widening_loss_100,
    };
    if [
        report.risk_free_treasury_floor_100,
        report.rating_adjusted_pure_bond_floor_100,
        report.liquidity_adjusted_conservative_bond_floor_100,
        report.credit_spread_valuation_haircut_100,
        report.pure_bond_premium_100,
        report.pure_bond_premium_ratio,
        report.max_downside_to_pure_bond_floor_ratio,
        report.bond_floor_modified_duration,
        report.bond_floor_50bps_spread_widening_loss_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor credit-spread result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBoardRegimeVolatilityComparisonSpec {
    pub conversion_parity_100: f64,
    pub pure_bond_floor_100: f64,
    pub remaining_maturity_years: f64,
    pub risk_free_rate: f64,
    pub main_board_10pct_stock_volatility: f64,
    pub star_chinext_20pct_stock_volatility: f64,
    pub main_board_stock_limit_up_touch_probability: f64,
    pub main_board_limit_up_spillover_cb_extra_return_100: f64,
    pub investor_suitability_liquidity_haircut_100: f64,
}

impl CbBoardRegimeVolatilityComparisonSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        star_chinext_20pct_stock_volatility: f64,
        main_board_stock_limit_up_touch_probability: f64,
        main_board_limit_up_spillover_cb_extra_return_100: f64,
        investor_suitability_liquidity_haircut_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let main_board_10pct_stock_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.35, |s| s.flat_volatility)
            .clamp(0.01, 2.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.01, 6.0);
        let risk_free_rate = ctx
            .market
            .discount_curve
            .zero_rate(remaining_maturity_years)
            .clamp(0.0, 0.15);
        let spec = Self {
            conversion_parity_100: bridge.parity_per_100.max(0.01),
            pure_bond_floor_100: bridge.engine_bond_floor_per_100.clamp(0.01, 130.0),
            remaining_maturity_years,
            risk_free_rate,
            main_board_10pct_stock_volatility,
            star_chinext_20pct_stock_volatility,
            main_board_stock_limit_up_touch_probability,
            main_board_limit_up_spillover_cb_extra_return_100,
            investor_suitability_liquidity_haircut_100,
        };
        let _ = evaluate_cb_star_chinext_20pct_vs_main_board_10pct_regime_premium(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBoardRegimeVolatilityComparisonReport {
    pub main_board_embedded_option_value_100: f64,
    pub star_chinext_embedded_option_value_100: f64,
    pub volatility_regime_option_uplift_100: f64,
    pub main_board_expected_limit_up_spillover_bonus_100: f64,
    pub main_board_total_theoretical_cb_value_100: f64,
    pub star_chinext_total_theoretical_cb_value_100: f64,
    pub net_star_chinext_vs_main_board_valuation_spread_100: f64,
    pub main_board_theoretical_conversion_premium_ratio: f64,
    pub star_chinext_theoretical_conversion_premium_ratio: f64,
}

pub fn evaluate_cb_star_chinext_20pct_vs_main_board_10pct_regime_premium(
    spec: &CbBoardRegimeVolatilityComparisonSpec,
) -> Result<CbBoardRegimeVolatilityComparisonReport, crate::errors::CcbError> {
    if !spec.conversion_parity_100.is_finite() || spec.conversion_parity_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion parity must be finite and positive".into(),
        ));
    }
    if !spec.pure_bond_floor_100.is_finite()
        || spec.pure_bond_floor_100 <= 0.0
        || spec.pure_bond_floor_100 > 130.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure bond floor must be finite, positive, and no more than 130".into(),
        ));
    }
    if !spec.remaining_maturity_years.is_finite()
        || spec.remaining_maturity_years <= 0.0
        || spec.remaining_maturity_years > 6.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "remaining maturity must be finite and in (0, 6] years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(0.0..=0.15).contains(&spec.risk_free_rate) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "risk-free rate must be finite and in [0, 0.15]".into(),
        ));
    }
    if !spec.main_board_10pct_stock_volatility.is_finite()
        || spec.main_board_10pct_stock_volatility <= 0.0
        || spec.main_board_10pct_stock_volatility > 2.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "main-board volatility must be finite and in (0, 2]".into(),
        ));
    }
    if !spec.star_chinext_20pct_stock_volatility.is_finite()
        || spec.star_chinext_20pct_stock_volatility < spec.main_board_10pct_stock_volatility
        || spec.star_chinext_20pct_stock_volatility > 3.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "STAR/ChiNext volatility must be finite, no lower than main-board volatility, and no more than 3".into(),
        ));
    }
    if !spec.main_board_stock_limit_up_touch_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.main_board_stock_limit_up_touch_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "main-board limit-up touch probability must be finite and in [0, 1]".into(),
        ));
    }
    if !spec
        .main_board_limit_up_spillover_cb_extra_return_100
        .is_finite()
        || !(0.0..=15.0).contains(&spec.main_board_limit_up_spillover_cb_extra_return_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "main-board limit-up spillover return must be finite and in [0, 15]".into(),
        ));
    }
    if !spec.investor_suitability_liquidity_haircut_100.is_finite()
        || !(0.0..=10.0).contains(&spec.investor_suitability_liquidity_haircut_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "investor suitability liquidity haircut must be finite and in [0, 10]".into(),
        ));
    }

    fn bs_call(s: f64, k: f64, t: f64, r: f64, sigma: f64) -> f64 {
        let vol_sqrt_t = sigma * t.sqrt();
        let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        s * ql_math::distributions::norm_cdf(d1)
            - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2)
    }

    let main_board_embedded_option_value_100 = bs_call(
        spec.conversion_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.main_board_10pct_stock_volatility,
    );
    let star_chinext_embedded_option_value_100 = bs_call(
        spec.conversion_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.star_chinext_20pct_stock_volatility,
    );
    let volatility_regime_option_uplift_100 =
        star_chinext_embedded_option_value_100 - main_board_embedded_option_value_100;
    let main_board_expected_limit_up_spillover_bonus_100 = spec
        .main_board_stock_limit_up_touch_probability
        * spec.main_board_limit_up_spillover_cb_extra_return_100;
    let main_board_total_theoretical_cb_value_100 = spec.pure_bond_floor_100
        + main_board_embedded_option_value_100
        + main_board_expected_limit_up_spillover_bonus_100;
    let star_chinext_total_theoretical_cb_value_100 = spec.pure_bond_floor_100
        + star_chinext_embedded_option_value_100
        - spec.investor_suitability_liquidity_haircut_100;
    let net_star_chinext_vs_main_board_valuation_spread_100 =
        star_chinext_total_theoretical_cb_value_100 - main_board_total_theoretical_cb_value_100;
    let main_board_theoretical_conversion_premium_ratio =
        main_board_total_theoretical_cb_value_100 / spec.conversion_parity_100 - 1.0;
    let star_chinext_theoretical_conversion_premium_ratio =
        star_chinext_total_theoretical_cb_value_100 / spec.conversion_parity_100 - 1.0;

    let report = CbBoardRegimeVolatilityComparisonReport {
        main_board_embedded_option_value_100,
        star_chinext_embedded_option_value_100,
        volatility_regime_option_uplift_100,
        main_board_expected_limit_up_spillover_bonus_100,
        main_board_total_theoretical_cb_value_100,
        star_chinext_total_theoretical_cb_value_100,
        net_star_chinext_vs_main_board_valuation_spread_100,
        main_board_theoretical_conversion_premium_ratio,
        star_chinext_theoretical_conversion_premium_ratio,
    };
    if [
        report.main_board_embedded_option_value_100,
        report.star_chinext_embedded_option_value_100,
        report.volatility_regime_option_uplift_100,
        report.main_board_expected_limit_up_spillover_bonus_100,
        report.main_board_total_theoretical_cb_value_100,
        report.star_chinext_total_theoretical_cb_value_100,
        report.net_star_chinext_vs_main_board_valuation_spread_100,
        report.main_board_theoretical_conversion_premium_ratio,
        report.star_chinext_theoretical_conversion_premium_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "board-regime valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPureDebtSubstituteAllocationSpec {
    pub cb_dirty_price_100: f64,
    pub remaining_coupon_cashflows_100: Vec<(f64, f64)>,
    pub maturity_principal_redemption_ex_last_coupon_100: f64,
    pub coupon_income_tax_rate: f64,
    pub redemption_premium_tax_rate: f64,
    pub annualized_hazard_rate: f64,
    pub recovery_rate_on_par: f64,
    pub comparable_corporate_bond_after_tax_ytm: f64,
    pub embedded_out_of_the_money_call_value_100: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPureDebtSubstituteAllocationReport {
    pub pre_tax_ytm: f64,
    pub after_tax_ytm: f64,
    pub tax_drag_bps: f64,
    pub annualized_expected_credit_loss: f64,
    pub credit_adjusted_after_tax_ytm: f64,
    pub pure_debt_pick_up_over_corporate_bond_bps: f64,
    pub after_tax_pure_bond_floor_100: f64,
    pub effective_cost_paid_for_embedded_call_100: f64,
    pub free_option_surplus_value_100: f64,
    pub qualifies_as_positive_carry_pure_debt_substitute: bool,
}

pub fn evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value(
    spec: &CbPureDebtSubstituteAllocationSpec,
) -> Result<CbPureDebtSubstituteAllocationReport, crate::errors::CcbError> {
    if !spec.cb_dirty_price_100.is_finite()
        || !(60.0..=130.0).contains(&spec.cb_dirty_price_100)
        || !(1..=10).contains(&spec.remaining_coupon_cashflows_100.len())
        || !spec
            .remaining_coupon_cashflows_100
            .iter()
            .enumerate()
            .all(|(index, (time, coupon))| {
                time.is_finite()
                    && coupon.is_finite()
                    && (0.0..=10.0).contains(time)
                    && *time > 0.0
                    && (0.0..=10.0).contains(coupon)
                    && *coupon > 0.0
                    && (index == 0 || *time > spec.remaining_coupon_cashflows_100[index - 1].0)
            })
        || !spec
            .maturity_principal_redemption_ex_last_coupon_100
            .is_finite()
        || !(100.0..=130.0).contains(&spec.maturity_principal_redemption_ex_last_coupon_100)
        || !spec.coupon_income_tax_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.coupon_income_tax_rate)
        || !spec.redemption_premium_tax_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.redemption_premium_tax_rate)
        || !spec.annualized_hazard_rate.is_finite()
        || !(0.0..=0.20).contains(&spec.annualized_hazard_rate)
        || !spec.recovery_rate_on_par.is_finite()
        || !(0.0..=0.90).contains(&spec.recovery_rate_on_par)
        || !spec.comparable_corporate_bond_after_tax_ytm.is_finite()
        || !(-0.02..=0.20).contains(&spec.comparable_corporate_bond_after_tax_ytm)
        || !spec.embedded_out_of_the_money_call_value_100.is_finite()
        || !(0.0..=30.0).contains(&spec.embedded_out_of_the_money_call_value_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure-debt substitute inputs violate their domains".into(),
        ));
    }

    let n = spec.remaining_coupon_cashflows_100.len();
    let pre_tax_cashflows = spec
        .remaining_coupon_cashflows_100
        .iter()
        .enumerate()
        .map(|(index, (time, coupon))| {
            if index + 1 == n {
                (
                    *time,
                    *coupon + spec.maturity_principal_redemption_ex_last_coupon_100,
                )
            } else {
                (*time, *coupon)
            }
        })
        .collect::<Vec<_>>();
    let after_tax_cashflows = spec
        .remaining_coupon_cashflows_100
        .iter()
        .enumerate()
        .map(|(index, (time, coupon))| {
            if index + 1 == n {
                (
                    *time,
                    *coupon * (1.0 - spec.coupon_income_tax_rate)
                        + 100.0
                        + (spec.maturity_principal_redemption_ex_last_coupon_100 - 100.0)
                            * (1.0 - spec.redemption_premium_tax_rate),
                )
            } else {
                (*time, *coupon * (1.0 - spec.coupon_income_tax_rate))
            }
        })
        .collect::<Vec<_>>();
    let solve_ytm = |cashflows: &[(f64, f64)]| {
        let present_value = |yield_rate: f64| {
            cashflows
                .iter()
                .map(|(time, cashflow)| *cashflow * (1.0 + yield_rate).powf(-*time))
                .sum::<f64>()
        };
        let lower = -0.50;
        let upper = 1.00;
        let lower_pv = present_value(lower);
        let upper_pv = present_value(upper);
        if !lower_pv.is_finite()
            || !upper_pv.is_finite()
            || spec.cb_dirty_price_100 < upper_pv
            || spec.cb_dirty_price_100 > lower_pv
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "dirty price is outside the deterministic YTM bisection bracket".into(),
            ));
        }
        let mut low = lower;
        let mut high = upper;
        for _ in 0..96 {
            let mid = 0.5 * (low + high);
            let mid_pv = present_value(mid);
            if !mid_pv.is_finite() {
                return Err(crate::errors::CcbError::InvalidMarketData(
                    "YTM bisection valuation is non-finite".into(),
                ));
            }
            if mid_pv > spec.cb_dirty_price_100 {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    };
    let pre_tax_ytm = solve_ytm(&pre_tax_cashflows)?;
    let after_tax_ytm = solve_ytm(&after_tax_cashflows)?;
    let tax_drag_bps = 10_000.0 * (pre_tax_ytm - after_tax_ytm);
    let annualized_expected_credit_loss =
        spec.annualized_hazard_rate * (1.0 - spec.recovery_rate_on_par);
    let credit_adjusted_after_tax_ytm = after_tax_ytm - annualized_expected_credit_loss;
    let pure_debt_pick_up_over_corporate_bond_bps =
        10_000.0 * (credit_adjusted_after_tax_ytm - spec.comparable_corporate_bond_after_tax_ytm);
    let discount_yield =
        spec.comparable_corporate_bond_after_tax_ytm + annualized_expected_credit_loss;
    if !discount_yield.is_finite() || 1.0 + discount_yield <= 0.05 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "corporate-bond discount yield is outside the floor domain".into(),
        ));
    }
    let after_tax_pure_bond_floor_100 = after_tax_cashflows
        .iter()
        .map(|(time, cashflow)| *cashflow * (1.0 + discount_yield).powf(-*time))
        .sum::<f64>();
    let effective_cost_paid_for_embedded_call_100 =
        (spec.cb_dirty_price_100 - after_tax_pure_bond_floor_100).max(0.0);
    let free_option_surplus_value_100 = spec.embedded_out_of_the_money_call_value_100
        - (spec.cb_dirty_price_100 - after_tax_pure_bond_floor_100);
    let report = CbPureDebtSubstituteAllocationReport {
        pre_tax_ytm,
        after_tax_ytm,
        tax_drag_bps,
        annualized_expected_credit_loss,
        credit_adjusted_after_tax_ytm,
        pure_debt_pick_up_over_corporate_bond_bps,
        after_tax_pure_bond_floor_100,
        effective_cost_paid_for_embedded_call_100,
        free_option_surplus_value_100,
        qualifies_as_positive_carry_pure_debt_substitute: credit_adjusted_after_tax_ytm
            >= spec.comparable_corporate_bond_after_tax_ytm
            && spec.cb_dirty_price_100
                <= after_tax_pure_bond_floor_100 + spec.embedded_out_of_the_money_call_value_100,
    };
    if [
        report.pre_tax_ytm,
        report.after_tax_ytm,
        report.tax_drag_bps,
        report.annualized_expected_credit_loss,
        report.credit_adjusted_after_tax_ytm,
        report.pure_debt_pick_up_over_corporate_bond_bps,
        report.after_tax_pure_bond_floor_100,
        report.effective_cost_paid_for_embedded_call_100,
        report.free_option_surplus_value_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure-debt substitute result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponRecordDateTaxAvoidanceArbitrageSpec {
    pub pre_record_dirty_market_price_100: f64,
    pub current_year_annual_coupon_per_100_par: f64,
    pub retail_withholding_tax_rate: f64,
    pub institutional_effective_coupon_tax_rate: f64,
    pub retail_holder_selling_pressure_price_concession_100: f64,
    pub round_trip_transaction_cost_100: f64,
    pub holding_days_before_record_date: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponRecordDateTaxAvoidanceArbitrageReport {
    pub retail_after_tax_coupon_cash_100: f64,
    pub retail_full_year_withholding_tax_100: f64,
    pub institutional_after_tax_coupon_cash_100: f64,
    pub theoretical_ex_interest_open_price_100: f64,
    pub retail_hold_through_record_total_proceeds_100: f64,
    pub retail_sell_before_record_net_proceeds_100: f64,
    pub retail_tax_avoidance_sell_then_rebuy_net_gain_100: f64,
    pub retail_annualized_tax_penalty_rate_if_short_held: f64,
    pub institutional_capture_entry_price_100: f64,
    pub institutional_hold_through_record_net_pnl_100: f64,
    pub is_retail_tax_avoidance_exit_optimal: bool,
    pub is_institutional_record_date_capture_profitable: bool,
}

pub fn evaluate_cb_coupon_record_date_tax_avoidance_and_ex_interest_gap(
    spec: &CbCouponRecordDateTaxAvoidanceArbitrageSpec,
) -> Result<CbCouponRecordDateTaxAvoidanceArbitrageReport, crate::errors::CcbError> {
    if !spec.pre_record_dirty_market_price_100.is_finite()
        || !(70.0..=300.0).contains(&spec.pre_record_dirty_market_price_100)
        || !spec.current_year_annual_coupon_per_100_par.is_finite()
        || !(0.0..=10.0).contains(&spec.current_year_annual_coupon_per_100_par)
        || spec.current_year_annual_coupon_per_100_par <= 0.0
        || !spec.retail_withholding_tax_rate.is_finite()
        || !(0.0..=0.30).contains(&spec.retail_withholding_tax_rate)
        || !spec.institutional_effective_coupon_tax_rate.is_finite()
        || !(0.0..=spec.retail_withholding_tax_rate)
            .contains(&spec.institutional_effective_coupon_tax_rate)
        || !spec
            .retail_holder_selling_pressure_price_concession_100
            .is_finite()
        || !(0.0..=5.0).contains(&spec.retail_holder_selling_pressure_price_concession_100)
        || !spec.round_trip_transaction_cost_100.is_finite()
        || !(0.0..=2.0).contains(&spec.round_trip_transaction_cost_100)
        || !(1..=365).contains(&spec.holding_days_before_record_date)
        || spec.pre_record_dirty_market_price_100
            <= spec.current_year_annual_coupon_per_100_par + 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "coupon record-date tax-arbitrage inputs violate their finite domains".into(),
        ));
    }

    let retail_after_tax_coupon_cash_100 =
        spec.current_year_annual_coupon_per_100_par * (1.0 - spec.retail_withholding_tax_rate);
    let retail_full_year_withholding_tax_100 =
        spec.current_year_annual_coupon_per_100_par * spec.retail_withholding_tax_rate;
    let institutional_after_tax_coupon_cash_100 = spec.current_year_annual_coupon_per_100_par
        * (1.0 - spec.institutional_effective_coupon_tax_rate);
    let theoretical_ex_interest_open_price_100 =
        spec.pre_record_dirty_market_price_100 - spec.current_year_annual_coupon_per_100_par;
    let retail_hold_through_record_total_proceeds_100 =
        theoretical_ex_interest_open_price_100 + retail_after_tax_coupon_cash_100;
    let retail_sell_before_record_net_proceeds_100 =
        spec.pre_record_dirty_market_price_100 - 0.5 * spec.round_trip_transaction_cost_100;
    let retail_tax_avoidance_sell_then_rebuy_net_gain_100 =
        retail_full_year_withholding_tax_100 - spec.round_trip_transaction_cost_100;
    let retail_annualized_tax_penalty_rate_if_short_held = (retail_full_year_withholding_tax_100
        / spec.pre_record_dirty_market_price_100)
        * (365.0 / spec.holding_days_before_record_date as f64);
    let institutional_capture_entry_price_100 = spec.pre_record_dirty_market_price_100
        - spec.retail_holder_selling_pressure_price_concession_100;
    let institutional_hold_through_record_net_pnl_100 = (theoretical_ex_interest_open_price_100
        + institutional_after_tax_coupon_cash_100)
        - institutional_capture_entry_price_100
        - spec.round_trip_transaction_cost_100;
    let is_retail_tax_avoidance_exit_optimal =
        retail_tax_avoidance_sell_then_rebuy_net_gain_100 > 0.0;
    let is_institutional_record_date_capture_profitable =
        institutional_hold_through_record_net_pnl_100 > 0.0;

    let report = CbCouponRecordDateTaxAvoidanceArbitrageReport {
        retail_after_tax_coupon_cash_100,
        retail_full_year_withholding_tax_100,
        institutional_after_tax_coupon_cash_100,
        theoretical_ex_interest_open_price_100,
        retail_hold_through_record_total_proceeds_100,
        retail_sell_before_record_net_proceeds_100,
        retail_tax_avoidance_sell_then_rebuy_net_gain_100,
        retail_annualized_tax_penalty_rate_if_short_held,
        institutional_capture_entry_price_100,
        institutional_hold_through_record_net_pnl_100,
        is_retail_tax_avoidance_exit_optimal,
        is_institutional_record_date_capture_profitable,
    };
    if [
        report.retail_after_tax_coupon_cash_100,
        report.retail_full_year_withholding_tax_100,
        report.institutional_after_tax_coupon_cash_100,
        report.theoretical_ex_interest_open_price_100,
        report.retail_hold_through_record_total_proceeds_100,
        report.retail_sell_before_record_net_proceeds_100,
        report.retail_tax_avoidance_sell_then_rebuy_net_gain_100,
        report.retail_annualized_tax_penalty_rate_if_short_held,
        report.institutional_capture_entry_price_100,
        report.institutional_hold_through_record_net_pnl_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "coupon record-date tax-arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionSpec {
    pub cb_market_price_100: f64,
    pub pure_bond_floor_100: f64,
    pub current_conversion_parity_100: f64,
    pub post_reset_target_parity_100: f64,
    pub remaining_maturity_years: f64,
    pub time_to_put_window_years: f64,
    pub put_execution_price_100: f64,
    pub risk_free_rate: f64,
    pub stock_volatility: f64,
    pub board_downward_reset_execution_probability: f64,
    pub put_trigger_touch_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionReport {
    pub unadjusted_deep_otm_call_value_100: f64,
    pub post_reset_atm_call_value_100: f64,
    pub full_reset_option_uplift_100: f64,
    pub expected_downward_reset_option_value_100: f64,
    pub discounted_put_floor_100: f64,
    pub conditional_put_protection_value_100: f64,
    pub four_component_theoretical_cb_value_100: f64,
    pub market_implied_total_embedded_optionality_100: f64,
    pub reset_and_put_share_of_total_optionality_ratio: f64,
    pub theoretical_minus_market_mispricing_100: f64,
}

pub fn evaluate_cb_deep_otm_four_component_option_decomposition(
    spec: &CbDeepOtmFourComponentDecompositionSpec,
) -> Result<CbDeepOtmFourComponentDecompositionReport, crate::errors::CcbError> {
    if !spec.cb_market_price_100.is_finite()
        || !(70.0..=160.0).contains(&spec.cb_market_price_100)
        || !spec.pure_bond_floor_100.is_finite()
        || !(60.0..=spec.cb_market_price_100).contains(&spec.pure_bond_floor_100)
        || !spec.current_conversion_parity_100.is_finite()
        || !(20.0..=95.0).contains(&spec.current_conversion_parity_100)
        || !spec.post_reset_target_parity_100.is_finite()
        || spec.post_reset_target_parity_100 <= spec.current_conversion_parity_100
        || spec.post_reset_target_parity_100 > 110.0
        || !spec.remaining_maturity_years.is_finite()
        || !(0.25..=6.0).contains(&spec.remaining_maturity_years)
        || spec.remaining_maturity_years <= 0.25
        || !spec.time_to_put_window_years.is_finite()
        || !(0.0..=spec.remaining_maturity_years).contains(&spec.time_to_put_window_years)
        || spec.time_to_put_window_years <= 0.0
        || !spec.put_execution_price_100.is_finite()
        || !(95.0..=110.0).contains(&spec.put_execution_price_100)
        || !spec.risk_free_rate.is_finite()
        || !(0.0..=0.15).contains(&spec.risk_free_rate)
        || !spec.stock_volatility.is_finite()
        || !(0.05..=1.50).contains(&spec.stock_volatility)
        || spec.stock_volatility <= 0.05
        || !spec.board_downward_reset_execution_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.board_downward_reset_execution_probability)
        || !spec.put_trigger_touch_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.put_trigger_touch_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition inputs violate their finite domains".into(),
        ));
    }

    let bs_call = |s: f64, k: f64, t: f64, r: f64, sigma: f64| {
        let vol_sqrt_t = sigma * t.sqrt();
        let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        s * ql_math::distributions::norm_cdf(d1)
            - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2)
    };
    let unadjusted_deep_otm_call_value_100 = bs_call(
        spec.current_conversion_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.stock_volatility,
    );
    let post_reset_atm_call_value_100 = bs_call(
        spec.post_reset_target_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.stock_volatility,
    );
    let full_reset_option_uplift_100 =
        (post_reset_atm_call_value_100 - unadjusted_deep_otm_call_value_100).max(0.0);
    let expected_downward_reset_option_value_100 =
        spec.board_downward_reset_execution_probability * full_reset_option_uplift_100;
    let discounted_put_floor_100 =
        spec.put_execution_price_100 * (-spec.risk_free_rate * spec.time_to_put_window_years).exp();
    let conditional_put_protection_value_100 = (1.0
        - spec.board_downward_reset_execution_probability)
        * spec.put_trigger_touch_probability
        * (discounted_put_floor_100 - spec.pure_bond_floor_100).max(0.0);
    let four_component_theoretical_cb_value_100 = spec.pure_bond_floor_100
        + unadjusted_deep_otm_call_value_100
        + expected_downward_reset_option_value_100
        + conditional_put_protection_value_100;
    let market_implied_total_embedded_optionality_100 =
        spec.cb_market_price_100 - spec.pure_bond_floor_100;
    let total_modeled_optionality = unadjusted_deep_otm_call_value_100
        + expected_downward_reset_option_value_100
        + conditional_put_protection_value_100;
    let reset_and_put_share_of_total_optionality_ratio = (expected_downward_reset_option_value_100
        + conditional_put_protection_value_100)
        / total_modeled_optionality.max(1e-12);
    let theoretical_minus_market_mispricing_100 =
        four_component_theoretical_cb_value_100 - spec.cb_market_price_100;

    let report = CbDeepOtmFourComponentDecompositionReport {
        unadjusted_deep_otm_call_value_100,
        post_reset_atm_call_value_100,
        full_reset_option_uplift_100,
        expected_downward_reset_option_value_100,
        discounted_put_floor_100,
        conditional_put_protection_value_100,
        four_component_theoretical_cb_value_100,
        market_implied_total_embedded_optionality_100,
        reset_and_put_share_of_total_optionality_ratio,
        theoretical_minus_market_mispricing_100,
    };
    if [
        report.unadjusted_deep_otm_call_value_100,
        report.post_reset_atm_call_value_100,
        report.full_reset_option_uplift_100,
        report.expected_downward_reset_option_value_100,
        report.discounted_put_floor_100,
        report.conditional_put_protection_value_100,
        report.four_component_theoretical_cb_value_100,
        report.market_implied_total_embedded_optionality_100,
        report.reset_and_put_share_of_total_optionality_ratio,
        report.theoretical_minus_market_mispricing_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the post-conversion unrestricted-float supply shock and
/// stock/convertible-bond negative-feedback spiral analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSupplyShockSpiralSpec {
    pub converted_cb_par_batch_million_yuan: f64,
    pub remaining_unconverted_cb_par_million_yuan: f64,
    pub conversion_price: f64,
    pub pre_shock_stock_price: f64,
    pub pre_shock_free_float_shares_million: f64,
    pub stock_average_daily_volume_shares_million: f64,
    pub immediate_t1_sell_fraction_of_new_shares: f64,
    pub permanent_impact_gamma_per_float_fraction: f64,
    pub temporary_impact_eta_per_adv_sqrt: f64,
    pub remaining_cb_effective_delta: f64,
}

/// Supply, price-impact, parity-erosion, and residual convertible-bond
/// mark-to-market spillover from a conversion batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSupplyShockSpiralReport {
    pub newly_created_unrestricted_shares_million: f64,
    pub post_conversion_free_float_shares_million: f64,
    pub free_float_expansion_ratio: f64,
    pub immediate_t1_selling_volume_shares_million: f64,
    pub t1_sell_volume_to_adv_multiple: f64,
    pub permanent_stock_price_drop_ratio: f64,
    pub temporary_t1_stock_price_drop_ratio: f64,
    pub total_t1_stock_price_drop_ratio: f64,
    pub post_shock_t1_stock_price: f64,
    pub pre_shock_conversion_parity_100: f64,
    pub post_shock_t1_conversion_parity_100: f64,
    pub parity_erosion_per_100_par: f64,
    pub remaining_cb_mark_to_market_spillover_loss_million_yuan: f64,
}

/// Quantify T+1 unrestricted-share supply, deterministic stock-price impact,
/// and the resulting stock-CB feedback spiral.
pub fn evaluate_cb_conversion_share_supply_shock_and_feedback_spiral(
    spec: &CbConversionSupplyShockSpiralSpec,
) -> Result<CbConversionSupplyShockSpiralReport, crate::errors::CcbError> {
    let valid = spec.converted_cb_par_batch_million_yuan.is_finite()
        && spec.converted_cb_par_batch_million_yuan > 1.0
        && spec.converted_cb_par_batch_million_yuan <= 20_000.0
        && spec.remaining_unconverted_cb_par_million_yuan.is_finite()
        && (0.0..=50_000.0).contains(&spec.remaining_unconverted_cb_par_million_yuan)
        && spec.conversion_price.is_finite()
        && spec.conversion_price > 0.0
        && spec.pre_shock_stock_price.is_finite()
        && spec.pre_shock_stock_price > 0.0
        && spec.pre_shock_free_float_shares_million.is_finite()
        && spec.pre_shock_free_float_shares_million > 0.0
        && spec.stock_average_daily_volume_shares_million.is_finite()
        && spec.stock_average_daily_volume_shares_million > 0.0
        && spec.immediate_t1_sell_fraction_of_new_shares.is_finite()
        && (0.0..=1.0).contains(&spec.immediate_t1_sell_fraction_of_new_shares)
        && spec.permanent_impact_gamma_per_float_fraction.is_finite()
        && (0.0..=2.0).contains(&spec.permanent_impact_gamma_per_float_fraction)
        && spec.temporary_impact_eta_per_adv_sqrt.is_finite()
        && (0.0..=0.50).contains(&spec.temporary_impact_eta_per_adv_sqrt)
        && spec.remaining_cb_effective_delta.is_finite()
        && (0.0..=1.0).contains(&spec.remaining_cb_effective_delta);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond conversion supply-shock fields are outside their finite domains"
                .into(),
        ));
    }

    let newly_created_unrestricted_shares_million =
        spec.converted_cb_par_batch_million_yuan / spec.conversion_price;
    let post_conversion_free_float_shares_million =
        spec.pre_shock_free_float_shares_million + newly_created_unrestricted_shares_million;
    let free_float_expansion_ratio =
        newly_created_unrestricted_shares_million / spec.pre_shock_free_float_shares_million;
    let immediate_t1_selling_volume_shares_million =
        newly_created_unrestricted_shares_million * spec.immediate_t1_sell_fraction_of_new_shares;
    let t1_sell_volume_to_adv_multiple =
        immediate_t1_selling_volume_shares_million / spec.stock_average_daily_volume_shares_million;
    let permanent_stock_price_drop_ratio =
        (spec.permanent_impact_gamma_per_float_fraction * free_float_expansion_ratio).min(0.40);
    let temporary_t1_stock_price_drop_ratio =
        (spec.temporary_impact_eta_per_adv_sqrt * t1_sell_volume_to_adv_multiple.sqrt()).min(0.30);
    let total_t1_stock_price_drop_ratio =
        (permanent_stock_price_drop_ratio + temporary_t1_stock_price_drop_ratio).min(0.60);
    let post_shock_t1_stock_price =
        spec.pre_shock_stock_price * (1.0 - total_t1_stock_price_drop_ratio);
    let pre_shock_conversion_parity_100 =
        100.0 * spec.pre_shock_stock_price / spec.conversion_price;
    let post_shock_t1_conversion_parity_100 =
        100.0 * post_shock_t1_stock_price / spec.conversion_price;
    let parity_erosion_per_100_par =
        pre_shock_conversion_parity_100 - post_shock_t1_conversion_parity_100;
    let remaining_cb_mark_to_market_spillover_loss_million_yuan = spec
        .remaining_unconverted_cb_par_million_yuan
        * (parity_erosion_per_100_par / 100.0)
        * spec.remaining_cb_effective_delta;
    let report = CbConversionSupplyShockSpiralReport {
        newly_created_unrestricted_shares_million,
        post_conversion_free_float_shares_million,
        free_float_expansion_ratio,
        immediate_t1_selling_volume_shares_million,
        t1_sell_volume_to_adv_multiple,
        permanent_stock_price_drop_ratio,
        temporary_t1_stock_price_drop_ratio,
        total_t1_stock_price_drop_ratio,
        post_shock_t1_stock_price,
        pre_shock_conversion_parity_100,
        post_shock_t1_conversion_parity_100,
        parity_erosion_per_100_par,
        remaining_cb_mark_to_market_spillover_loss_million_yuan,
    };
    if [
        report.newly_created_unrestricted_shares_million,
        report.post_conversion_free_float_shares_million,
        report.free_float_expansion_ratio,
        report.immediate_t1_selling_volume_shares_million,
        report.t1_sell_volume_to_adv_multiple,
        report.permanent_stock_price_drop_ratio,
        report.temporary_t1_stock_price_drop_ratio,
        report.total_t1_stock_price_drop_ratio,
        report.post_shock_t1_stock_price,
        report.pre_shock_conversion_parity_100,
        report.post_shock_t1_conversion_parity_100,
        report.parity_erosion_per_100_par,
        report.remaining_cb_mark_to_market_spillover_loss_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond conversion supply-shock result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditSpreadFactorDecompositionSpec {
    pub risk_free_treasury_yield_rate: f64,
    pub effective_duration_years: f64,
    pub straight_bond_cash_flows_pv_at_rf_per_100: f64,
    pub base_rating_corporate_spread_bps: f64,
    pub credit_enhancement_spread_reduction_bps: f64,
    pub leverage_and_liquidity_coverage_penalty_bps: f64,
    pub convertible_subordination_addon_bps: f64,
    pub equity_cure_reset_willingness_credit_discount_bps: f64,
    pub assumed_recovery_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditSpreadFactorDecompositionReport {
    pub unadjusted_corporate_credit_spread_bps: f64,
    pub equity_cure_adjusted_cb_credit_spread_bps: f64,
    pub effective_cb_pure_bond_discount_yield_rate: f64,
    pub implied_annual_hazard_rate: f64,
    pub cumulative_survival_probability_to_maturity: f64,
    pub unadjusted_pure_bond_floor_per_100: f64,
    pub equity_cure_adjusted_pure_bond_floor_per_100: f64,
    pub equity_cure_bond_floor_uplift_per_100: f64,
}

pub fn evaluate_cb_credit_spread_factor_decomposition_and_bond_floor_uplift(
    spec: &CbCreditSpreadFactorDecompositionSpec,
) -> Result<CbCreditSpreadFactorDecompositionReport, crate::errors::CcbError> {
    let valid = spec.risk_free_treasury_yield_rate.is_finite()
        && (0.005..=0.10).contains(&spec.risk_free_treasury_yield_rate)
        && spec.effective_duration_years.is_finite()
        && spec.effective_duration_years > 0.1
        && spec.effective_duration_years <= 6.0
        && spec.straight_bond_cash_flows_pv_at_rf_per_100.is_finite()
        && spec.straight_bond_cash_flows_pv_at_rf_per_100 > 80.0
        && spec.straight_bond_cash_flows_pv_at_rf_per_100 <= 140.0
        && spec.base_rating_corporate_spread_bps.is_finite()
        && (10.0..=1_500.0).contains(&spec.base_rating_corporate_spread_bps)
        && spec.credit_enhancement_spread_reduction_bps.is_finite()
        && (0.0..=500.0).contains(&spec.credit_enhancement_spread_reduction_bps)
        && spec.leverage_and_liquidity_coverage_penalty_bps.is_finite()
        && (0.0..=1_000.0).contains(&spec.leverage_and_liquidity_coverage_penalty_bps)
        && spec.convertible_subordination_addon_bps.is_finite()
        && (0.0..=300.0).contains(&spec.convertible_subordination_addon_bps)
        && spec
            .equity_cure_reset_willingness_credit_discount_bps
            .is_finite()
        && (0.0..=600.0).contains(&spec.equity_cure_reset_willingness_credit_discount_bps)
        && spec.assumed_recovery_rate.is_finite()
        && (0.0..0.90).contains(&spec.assumed_recovery_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond credit-spread factor fields are outside their finite domains".into(),
        ));
    }

    let unadjusted_corporate_credit_spread_bps = (spec.base_rating_corporate_spread_bps
        - spec.credit_enhancement_spread_reduction_bps
        + spec.leverage_and_liquidity_coverage_penalty_bps
        + spec.convertible_subordination_addon_bps)
        .max(5.0);
    let equity_cure_adjusted_cb_credit_spread_bps = (unadjusted_corporate_credit_spread_bps
        - spec.equity_cure_reset_willingness_credit_discount_bps)
        .max(5.0);
    let effective_cb_pure_bond_discount_yield_rate =
        spec.risk_free_treasury_yield_rate + equity_cure_adjusted_cb_credit_spread_bps * 1e-4;
    let implied_annual_hazard_rate =
        (equity_cure_adjusted_cb_credit_spread_bps * 1e-4) / (1.0 - spec.assumed_recovery_rate);
    let cumulative_survival_probability_to_maturity =
        (-implied_annual_hazard_rate * spec.effective_duration_years).exp();
    let unadjusted_pure_bond_floor_per_100 = spec.straight_bond_cash_flows_pv_at_rf_per_100
        * (-(unadjusted_corporate_credit_spread_bps * 1e-4) * spec.effective_duration_years).exp();
    let equity_cure_adjusted_pure_bond_floor_per_100 = spec
        .straight_bond_cash_flows_pv_at_rf_per_100
        * (-(equity_cure_adjusted_cb_credit_spread_bps * 1e-4) * spec.effective_duration_years)
            .exp();
    let equity_cure_bond_floor_uplift_per_100 =
        equity_cure_adjusted_pure_bond_floor_per_100 - unadjusted_pure_bond_floor_per_100;
    let report = CbCreditSpreadFactorDecompositionReport {
        unadjusted_corporate_credit_spread_bps,
        equity_cure_adjusted_cb_credit_spread_bps,
        effective_cb_pure_bond_discount_yield_rate,
        implied_annual_hazard_rate,
        cumulative_survival_probability_to_maturity,
        unadjusted_pure_bond_floor_per_100,
        equity_cure_adjusted_pure_bond_floor_per_100,
        equity_cure_bond_floor_uplift_per_100,
    };
    if [
        report.unadjusted_corporate_credit_spread_bps,
        report.equity_cure_adjusted_cb_credit_spread_bps,
        report.effective_cb_pure_bond_discount_yield_rate,
        report.implied_annual_hazard_rate,
        report.cumulative_survival_probability_to_maturity,
        report.unadjusted_pure_bond_floor_per_100,
        report.equity_cure_adjusted_pure_bond_floor_per_100,
        report.equity_cure_bond_floor_uplift_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond credit-spread factor result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbElasticityConvexityAsymmetrySpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub stock_shock_magnitude_fraction: f64,
    pub upside_premium_retention_factor: f64,
    pub downside_premium_expansion_cushion_factor: f64,
    pub soft_call_cap_price_yuan: f64,
}

impl CbElasticityConvexityAsymmetrySpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        stock_shock_magnitude_fraction: f64,
        upside_premium_retention_factor: f64,
        downside_premium_expansion_cushion_factor: f64,
        soft_call_cap_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let market_cb_price_yuan = bridge.effective_clean_price_per_100.clamp(90.0, 220.0);
        let stock_price_yuan = ctx.market.spot.clamp(2.0, 300.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 300.0);
        let pure_bond_floor_yuan = bridge
            .engine_bond_floor_per_100
            .clamp(75.0, market_cb_price_yuan);
        Ok(Self {
            market_cb_price_yuan,
            stock_price_yuan,
            conversion_price_yuan,
            pure_bond_floor_yuan,
            stock_shock_magnitude_fraction,
            upside_premium_retention_factor,
            downside_premium_expansion_cushion_factor,
            soft_call_cap_price_yuan,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbElasticityConvexityAsymmetryReport {
    pub initial_parity_yuan: f64,
    pub initial_conversion_premium_yuan: f64,
    pub upside_shocked_cb_price_yuan: f64,
    pub downside_shocked_cb_price_yuan: f64,
    pub upside_cb_return_fraction: f64,
    pub downside_cb_loss_fraction: f64,
    pub upside_equity_capture_ratio: f64,
    pub downside_equity_capture_ratio: f64,
    pub net_convexity_capture_spread: f64,
}

pub fn evaluate_cb_elasticity_convexity_capture_and_call_truncation(
    spec: &CbElasticityConvexityAsymmetrySpec,
) -> Result<CbElasticityConvexityAsymmetryReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.stock_shock_magnitude_fraction,
        spec.upside_premium_retention_factor,
        spec.downside_premium_expansion_cushion_factor,
        spec.soft_call_cap_price_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (90.0..=220.0).contains(&spec.market_cb_price_yuan)
        && (2.0..=300.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (75.0..=spec.market_cb_price_yuan).contains(&spec.pure_bond_floor_yuan)
        && (0.05..=0.50).contains(&spec.stock_shock_magnitude_fraction)
        && (0.0..=1.0).contains(&spec.upside_premium_retention_factor)
        && (1.0..=2.5).contains(&spec.downside_premium_expansion_cushion_factor)
        && (125.0..=300.0).contains(&spec.soft_call_cap_price_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB elasticity convexity asymmetry input is invalid".into(),
        ));
    }

    let initial_parity_yuan = (100.0 / spec.conversion_price_yuan) * spec.stock_price_yuan;
    let initial_conversion_premium_yuan =
        (spec.market_cb_price_yuan - initial_parity_yuan).max(0.0);
    let upside_parity_yuan = initial_parity_yuan * (1.0 + spec.stock_shock_magnitude_fraction);
    let upside_uncapped_cb =
        upside_parity_yuan + initial_conversion_premium_yuan * spec.upside_premium_retention_factor;
    let upside_shocked_cb_price_yuan =
        upside_uncapped_cb.min(spec.soft_call_cap_price_yuan.max(upside_parity_yuan));
    let downside_parity_yuan = initial_parity_yuan * (1.0 - spec.stock_shock_magnitude_fraction);
    let downside_shocked_cb_price_yuan = (downside_parity_yuan
        + initial_conversion_premium_yuan * spec.downside_premium_expansion_cushion_factor)
        .max(spec.pure_bond_floor_yuan)
        .min(spec.market_cb_price_yuan);
    let upside_cb_return_fraction =
        (upside_shocked_cb_price_yuan - spec.market_cb_price_yuan) / spec.market_cb_price_yuan;
    let downside_cb_loss_fraction =
        (spec.market_cb_price_yuan - downside_shocked_cb_price_yuan) / spec.market_cb_price_yuan;
    let upside_equity_capture_ratio =
        upside_cb_return_fraction / spec.stock_shock_magnitude_fraction;
    let downside_equity_capture_ratio =
        downside_cb_loss_fraction / spec.stock_shock_magnitude_fraction;
    let net_convexity_capture_spread = upside_equity_capture_ratio - downside_equity_capture_ratio;
    let report = CbElasticityConvexityAsymmetryReport {
        initial_parity_yuan,
        initial_conversion_premium_yuan,
        upside_shocked_cb_price_yuan,
        downside_shocked_cb_price_yuan,
        upside_cb_return_fraction,
        downside_cb_loss_fraction,
        upside_equity_capture_ratio,
        downside_equity_capture_ratio,
        net_convexity_capture_spread,
    };
    let numeric_fields = [
        report.initial_parity_yuan,
        report.initial_conversion_premium_yuan,
        report.upside_shocked_cb_price_yuan,
        report.downside_shocked_cb_price_yuan,
        report.upside_cb_return_fraction,
        report.downside_cb_loss_fraction,
        report.upside_equity_capture_ratio,
        report.downside_equity_capture_ratio,
        report.net_convexity_capture_spread,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB elasticity convexity asymmetry result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbImpliedVsRealizedVolDispersionSpec {
    pub market_cb_price_yuan: f64,
    pub cb_implied_volatility: f64,
    pub stock_realized_volatility: f64,
    pub target_fair_implied_volatility: f64,
    pub cb_dollar_gamma_for_1pct_move: f64,
    pub cb_vega_yuan_per_vol_point: f64,
}

impl CbImpliedVsRealizedVolDispersionSpec {
    /// Construct a validated volatility-dispersion scenario from core analytics.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .ok_or_else(|| {
                crate::errors::CcbError::InvalidMarketData(
                    "equity volatility is required for the dispersion scenario".into(),
                )
            })?
            .flat_volatility;
        if !volatility.is_finite() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "equity volatility must be finite for the dispersion scenario".into(),
            ));
        }
        let stock_realized_volatility = volatility.clamp(0.05, 1.20);
        let spec = Self {
            market_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(80.0, 250.0),
            cb_implied_volatility: (stock_realized_volatility * 0.92).clamp(0.05, 1.20),
            stock_realized_volatility,
            target_fair_implied_volatility: (stock_realized_volatility * 0.98).clamp(0.05, 1.20),
            cb_dollar_gamma_for_1pct_move: 0.45,
            cb_vega_yuan_per_vol_point: 0.55,
        };
        let _ = evaluate_cb_implied_vs_realized_vol_dispersion_and_vega_timing(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbImpliedVsRealizedVolDispersionReport {
    pub implied_minus_realized_vol_spread: f64,
    pub implied_to_realized_vol_ratio: f64,
    pub expected_daily_gamma_scalping_pnl_yuan: f64,
    pub annualized_gamma_carry_return_bps: f64,
    pub vega_mean_reversion_revaluation_yuan: f64,
    pub total_expected_vol_convergence_return_bps: f64,
    pub vol_valuation_regime_code: u8,
}

pub fn evaluate_cb_implied_vs_realized_vol_dispersion_and_vega_timing(
    spec: &CbImpliedVsRealizedVolDispersionSpec,
) -> Result<CbImpliedVsRealizedVolDispersionReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.cb_implied_volatility,
        spec.stock_realized_volatility,
        spec.target_fair_implied_volatility,
        spec.cb_dollar_gamma_for_1pct_move,
        spec.cb_vega_yuan_per_vol_point,
    ];
    let valid = all_finite(&finite_fields)
        && (80.0..=250.0).contains(&spec.market_cb_price_yuan)
        && (0.05..=1.20).contains(&spec.cb_implied_volatility)
        && (0.05..=1.20).contains(&spec.stock_realized_volatility)
        && (0.05..=1.20).contains(&spec.target_fair_implied_volatility)
        && (0.001..=5.0).contains(&spec.cb_dollar_gamma_for_1pct_move)
        && (0.01..=3.0).contains(&spec.cb_vega_yuan_per_vol_point);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB implied vs realized vol dispersion input is invalid".into(),
        ));
    }

    let implied_minus_realized_vol_spread =
        spec.cb_implied_volatility - spec.stock_realized_volatility;
    let implied_to_realized_vol_ratio = spec.cb_implied_volatility / spec.stock_realized_volatility;
    let expected_daily_gamma_scalping_pnl_yuan = 0.5
        * spec.cb_dollar_gamma_for_1pct_move
        * ((spec.stock_realized_volatility.powi(2) - spec.cb_implied_volatility.powi(2)) / 242.0)
        * 10_000.0;
    let annualized_gamma_carry_return_bps =
        10_000.0 * (expected_daily_gamma_scalping_pnl_yuan * 242.0) / spec.market_cb_price_yuan;
    let vega_mean_reversion_revaluation_yuan = spec.cb_vega_yuan_per_vol_point
        * 100.0
        * (spec.target_fair_implied_volatility - spec.cb_implied_volatility);
    let total_expected_vol_convergence_return_bps = annualized_gamma_carry_return_bps
        + 10_000.0 * (vega_mean_reversion_revaluation_yuan / spec.market_cb_price_yuan);
    let vol_valuation_regime_code = if implied_to_realized_vol_ratio <= 0.85 {
        1
    } else if implied_to_realized_vol_ratio >= 1.15 {
        3
    } else {
        2
    };
    let report = CbImpliedVsRealizedVolDispersionReport {
        implied_minus_realized_vol_spread,
        implied_to_realized_vol_ratio,
        expected_daily_gamma_scalping_pnl_yuan,
        annualized_gamma_carry_return_bps,
        vega_mean_reversion_revaluation_yuan,
        total_expected_vol_convergence_return_bps,
        vol_valuation_regime_code,
    };
    let numeric_fields = [
        report.implied_minus_realized_vol_spread,
        report.implied_to_realized_vol_ratio,
        report.expected_daily_gamma_scalping_pnl_yuan,
        report.annualized_gamma_carry_return_bps,
        report.vega_mean_reversion_revaluation_yuan,
        report.total_expected_vol_convergence_return_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB implied vs realized vol dispersion result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Borrowed inputs that connect the resolved core contract and market to the
/// higher-level convertible-bond analytics layer.
#[derive(Debug, Clone, Copy)]
pub struct CbAnalyticsContext<'a> {
    pub contract: &'a crate::resolve::ResolvedConvertibleBond,
    pub market: &'a crate::market::ConvertibleMarketSnapshot,
    pub valuation_report: Option<&'a crate::risk::ConvertibleBondReport>,
    pub market_dirty_price_per_100: Option<f64>,
}

impl CbAnalyticsContext<'_> {
    /// Validate the immutable core-to-analytics bridge inputs before a
    /// higher-level analyzer derives prices or maturities from them.
    pub fn validate(&self) -> Result<(), crate::errors::CcbError> {
        if !self.market.spot.is_finite() || self.market.spot <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market spot must be finite and positive".into(),
            ));
        }
        if self
            .market_dirty_price_per_100
            .is_some_and(|price| !price.is_finite() || price <= 0.0)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market dirty price must be finite and positive".into(),
            ));
        }
        if self.market_dirty_price_per_100.is_none()
            && self
                .valuation_report
                .is_some_and(|report| !report.model_price.is_finite() || report.model_price <= 0.0)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "valuation report model price must be finite and positive".into(),
            ));
        }
        let maturity = self.contract.spec.spec.maturity_date;
        let valuation = self.contract.valuation_date;
        if maturity < valuation {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "contract maturity precedes valuation date".into(),
            ));
        }
        Ok(())
    }
}

/// Unified parity, floor, premium, and lifecycle metrics for one resolved
/// convertible-bond valuation context.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbUnifiedContractBridgeReport {
    pub face_scale_to_100: f64,
    pub accrued_interest_per_100: f64,
    pub parity_per_100: f64,
    pub effective_dirty_price_per_100: f64,
    pub effective_clean_price_per_100: f64,
    pub engine_bond_floor_per_100: f64,
    pub engine_equity_option_value_per_100: f64,
    pub conversion_premium_rate: f64,
    pub pure_bond_premium_rate: f64,
    pub double_low_score: f64,
    pub remaining_maturity_years: f64,
    pub active_trigger_counter_count: usize,
}

/// Evaluate the unified core-to-analytics contract bridge without mutating
/// the resolved contract, market snapshot, or valuation report.
pub fn evaluate_cb_unified_contract_analytics_bridge(
    ctx: &CbAnalyticsContext<'_>,
) -> Result<CbUnifiedContractBridgeReport, crate::errors::CcbError> {
    let face_per_unit = ctx.contract.spec.spec.face_per_unit;
    if !face_per_unit.is_finite() || face_per_unit <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid face_per_unit".into(),
        ));
    }
    let face_scale_to_100 = 100.0 / face_per_unit;
    let accrued_interest_per_100 = accrued_interest_per_100(ctx.contract);
    // `parity_report` also computes diagnostics that depend on the quoted
    // clean price, but parity itself is independent of that argument.  Keep
    // the existing public three-argument API intact while using a neutral
    // clean-price input for this bridge.
    let parity = parity_report(ctx.contract, ctx.market, 0.0);
    let parity_per_100 = parity.parity;
    let model_dirty_per_100 = ctx
        .valuation_report
        .map(|report| report.model_price * face_scale_to_100);
    let effective_dirty_price_per_100 = ctx
        .market_dirty_price_per_100
        .or(model_dirty_per_100)
        .unwrap_or(parity_per_100.max(100.0));
    let effective_clean_price_per_100 = effective_dirty_price_per_100 - accrued_interest_per_100;
    let engine_bond_floor_per_100 = ctx
        .valuation_report
        .map(|report| report.bond_floor * face_scale_to_100)
        .unwrap_or(parity.floor_estimate.max(1.0));
    let engine_equity_option_value_per_100 =
        (effective_dirty_price_per_100 - engine_bond_floor_per_100).max(0.0);
    if !parity_per_100.is_finite()
        || parity_per_100 <= 0.0
        || !engine_bond_floor_per_100.is_finite()
        || engine_bond_floor_per_100 <= 0.0
        || !effective_dirty_price_per_100.is_finite()
        || effective_dirty_price_per_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-positive bridge inputs".into(),
        ));
    }
    let conversion_premium_rate = (effective_dirty_price_per_100 - parity_per_100) / parity_per_100;
    let pure_bond_premium_rate =
        (effective_dirty_price_per_100 - engine_bond_floor_per_100) / engine_bond_floor_per_100;
    let double_low_score = effective_dirty_price_per_100 + 100.0 * conversion_premium_rate;
    let remaining_maturity_years = ctx
        .contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    let active_trigger_counter_count = ctx
        .contract
        .state
        .trigger_counters
        .iter()
        .filter(|counter| counter.qualifying_days > 0)
        .count();
    let report = CbUnifiedContractBridgeReport {
        face_scale_to_100,
        accrued_interest_per_100,
        parity_per_100,
        effective_dirty_price_per_100,
        effective_clean_price_per_100,
        engine_bond_floor_per_100,
        engine_equity_option_value_per_100,
        conversion_premium_rate,
        pure_bond_premium_rate,
        double_low_score,
        remaining_maturity_years,
        active_trigger_counter_count,
    };
    let numeric_fields = [
        report.face_scale_to_100,
        report.accrued_interest_per_100,
        report.parity_per_100,
        report.effective_dirty_price_per_100,
        report.effective_clean_price_per_100,
        report.engine_bond_floor_per_100,
        report.engine_equity_option_value_per_100,
        report.conversion_premium_rate,
        report.pure_bond_premium_rate,
        report.double_low_score,
        report.remaining_maturity_years,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "unified bridge result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Sum-of-parts valuation and cash funding assumptions for detachable warrants
/// versus an integrated convertible whose debt is extinguished on conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonSpec {
    pub issue_par_million_yuan: f64,
    pub integrated_cb_bond_floor_per_100: f64,
    pub integrated_cb_embedded_option_per_100: f64,
    pub detachable_pure_bond_fair_value_per_100: f64,
    pub detached_warrant_fair_value_per_100_bond: f64,
    pub warrant_exercise_cash_cap_ratio_of_par: f64,
    pub warrant_in_the_money_exercise_probability: f64,
    pub integrated_cb_conversion_probability: f64,
    pub separate_listing_liquidity_unlock_bps: f64,
}

impl CbWarrantBondVsIntegratedCbComparisonSpec {
    /// Bridge the integrated bond floor and embedded option from engine analytics.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_par_million_yuan: f64,
        detachable_pure_bond_fair_value_per_100: f64,
        detached_warrant_fair_value_per_100_bond: f64,
        warrant_exercise_cash_cap_ratio_of_par: f64,
        warrant_in_the_money_exercise_probability: f64,
        integrated_cb_conversion_probability: f64,
        separate_listing_liquidity_unlock_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            issue_par_million_yuan,
            integrated_cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 130.0),
            integrated_cb_embedded_option_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 200.0),
            detachable_pure_bond_fair_value_per_100,
            detached_warrant_fair_value_per_100_bond,
            warrant_exercise_cash_cap_ratio_of_par,
            warrant_in_the_money_exercise_probability,
            integrated_cb_conversion_probability,
            separate_listing_liquidity_unlock_bps,
        };
        let _ = evaluate_cb_warrant_bond_vs_integrated_cb_comparison(&candidate)?;
        Ok(candidate)
    }
}

/// Separate-listing valuation uplift, cumulative funding, and surviving debt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonReport {
    pub integrated_cb_theoretical_dirty_price_per_100: f64,
    pub detachable_package_sum_of_parts_per_100: f64,
    pub decoupling_valuation_uplift_per_100: f64,
    pub expected_integrated_cb_retained_capital_million_yuan: f64,
    pub expected_warrant_secondary_cash_inflow_million_yuan: f64,
    pub expected_detachable_total_cumulative_funding_million_yuan: f64,
    pub expected_unconverted_debt_repayment_gap_million_yuan: f64,
    pub favors_detachable_structure_for_valuation: bool,
}

/// Compare valuation and gross cumulative funding without treating warrant
/// exercise proceeds as repayment or cancellation of the separate pure bond.
pub fn evaluate_cb_warrant_bond_vs_integrated_cb_comparison(
    spec: &CbWarrantBondVsIntegratedCbComparisonSpec,
) -> Result<CbWarrantBondVsIntegratedCbComparisonReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.issue_par_million_yuan,
        spec.integrated_cb_bond_floor_per_100,
        spec.integrated_cb_embedded_option_per_100,
        spec.detachable_pure_bond_fair_value_per_100,
        spec.detached_warrant_fair_value_per_100_bond,
        spec.warrant_exercise_cash_cap_ratio_of_par,
        spec.warrant_in_the_money_exercise_probability,
        spec.integrated_cb_conversion_probability,
        spec.separate_listing_liquidity_unlock_bps,
    ];
    let valid = all_finite(&finite_fields)
        && spec.issue_par_million_yuan > 0.0
        && (50.0..=130.0).contains(&spec.integrated_cb_bond_floor_per_100)
        && (0.0..=200.0).contains(&spec.integrated_cb_embedded_option_per_100)
        && (50.0..=130.0).contains(&spec.detachable_pure_bond_fair_value_per_100)
        && (0.0..=200.0).contains(&spec.detached_warrant_fair_value_per_100_bond)
        && spec.warrant_exercise_cash_cap_ratio_of_par > 0.0
        && spec.warrant_exercise_cash_cap_ratio_of_par <= 1.0
        && (0.0..=1.0).contains(&spec.warrant_in_the_money_exercise_probability)
        && (0.0..=1.0).contains(&spec.integrated_cb_conversion_probability)
        && (0.0..=1_000.0).contains(&spec.separate_listing_liquidity_unlock_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB detachable warrant versus integrated comparison input".into(),
        ));
    }
    let integrated_cb_theoretical_dirty_price_per_100 =
        spec.integrated_cb_bond_floor_per_100 + spec.integrated_cb_embedded_option_per_100;
    let detachable_package_sum_of_parts_per_100 = (spec.detachable_pure_bond_fair_value_per_100
        + spec.detached_warrant_fair_value_per_100_bond)
        * (1.0 + spec.separate_listing_liquidity_unlock_bps * 1.0e-4);
    let decoupling_valuation_uplift_per_100 =
        detachable_package_sum_of_parts_per_100 - integrated_cb_theoretical_dirty_price_per_100;
    let expected_integrated_cb_retained_capital_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let expected_warrant_secondary_cash_inflow_million_yuan = spec.issue_par_million_yuan
        * spec.warrant_exercise_cash_cap_ratio_of_par
        * spec.warrant_in_the_money_exercise_probability;
    let expected_detachable_total_cumulative_funding_million_yuan =
        spec.issue_par_million_yuan + expected_warrant_secondary_cash_inflow_million_yuan;
    let expected_unconverted_debt_repayment_gap_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let report = CbWarrantBondVsIntegratedCbComparisonReport {
        integrated_cb_theoretical_dirty_price_per_100,
        detachable_package_sum_of_parts_per_100,
        decoupling_valuation_uplift_per_100,
        expected_integrated_cb_retained_capital_million_yuan,
        expected_warrant_secondary_cash_inflow_million_yuan,
        expected_detachable_total_cumulative_funding_million_yuan,
        expected_unconverted_debt_repayment_gap_million_yuan,
        favors_detachable_structure_for_valuation: decoupling_valuation_uplift_per_100 > 0.0,
    };
    if [
        report.integrated_cb_theoretical_dirty_price_per_100,
        report.detachable_package_sum_of_parts_per_100,
        report.decoupling_valuation_uplift_per_100,
        report.expected_integrated_cb_retained_capital_million_yuan,
        report.expected_warrant_secondary_cash_inflow_million_yuan,
        report.expected_detachable_total_cumulative_funding_million_yuan,
        report.expected_unconverted_debt_repayment_gap_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB detachable warrant versus integrated comparison result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Conversion timing under full current-coupon forfeiture and an optional call halt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponForfeitureConversionTimingSpec {
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub upcoming_annual_coupon_per_100_yuan: f64,
    pub coupon_withholding_tax_rate: f64,
    pub trading_days_until_coupon_record_date: usize,
    pub trading_days_until_call_redemption_halt: Option<usize>,
    pub underlying_stock_annual_volatility: f64,
    pub funding_and_hedge_carry_rate_annual: f64,
}

impl CbCouponForfeitureConversionTimingSpec {
    /// Source spot and the valuation-date conversion price after checking the bridge.
    /// Explicit scenario arguments are validated by the evaluator, not this constructor.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        upcoming_annual_coupon_per_100_yuan: f64,
        coupon_withholding_tax_rate: f64,
        trading_days_until_coupon_record_date: usize,
        trading_days_until_call_redemption_halt: Option<usize>,
        funding_and_hedge_carry_rate_annual: f64,
        underlying_stock_annual_volatility: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            upcoming_annual_coupon_per_100_yuan,
            coupon_withholding_tax_rate,
            trading_days_until_coupon_record_date,
            trading_days_until_call_redemption_halt,
            underlying_stock_annual_volatility,
            funding_and_hedge_carry_rate_annual,
        };
        Ok(spec)
    }
}

/// Coupon capture versus carry, with unhedged stock risk reported separately.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponForfeitureConversionTimingReport {
    pub immediate_conversion_parity_per_100: f64,
    pub forfeited_gross_coupon_if_converted_today_per_100: f64,
    pub net_after_tax_coupon_captured_if_delayed_per_100: f64,
    pub is_call_halt_preempting_coupon_record_date: bool,
    pub waiting_period_carry_and_hedge_cost_per_100: f64,
    pub unhedged_waiting_period_one_sigma_stock_risk_per_100: f64,
    pub net_economic_advantage_of_post_record_conversion_per_100: f64,
    pub recommends_delaying_conversion_past_record_date: bool,
}

/// Compare immediate conversion with post-record conversion using a 242-day
/// year. Coupon capture is hypothetical if the call halt preempts the record
/// date; the recommendation is a carry screen, not a risk-adjusted trade signal.
pub fn evaluate_cb_coupon_forfeiture_and_ex_interest_conversion_timing(
    spec: &CbCouponForfeitureConversionTimingSpec,
) -> Result<CbCouponForfeitureConversionTimingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.upcoming_annual_coupon_per_100_yuan,
        spec.coupon_withholding_tax_rate,
        spec.underlying_stock_annual_volatility,
        spec.funding_and_hedge_carry_rate_annual,
    ];
    let valid = all_finite(&finite_fields)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (0.1..=10.0).contains(&spec.upcoming_annual_coupon_per_100_yuan)
        && (0.0..=0.30).contains(&spec.coupon_withholding_tax_rate)
        && (1..=242).contains(&spec.trading_days_until_coupon_record_date)
        && spec
            .trading_days_until_call_redemption_halt
            .is_none_or(|d| (1..=242).contains(&d))
        && (0.05..=1.50).contains(&spec.underlying_stock_annual_volatility)
        && (0.0..=0.25).contains(&spec.funding_and_hedge_carry_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb coupon forfeiture conversion timing spec".to_string(),
        ));
    }

    let immediate_conversion_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let forfeited_gross_coupon_if_converted_today_per_100 =
        spec.upcoming_annual_coupon_per_100_yuan;
    let net_after_tax_coupon_captured_if_delayed_per_100 =
        spec.upcoming_annual_coupon_per_100_yuan * (1.0 - spec.coupon_withholding_tax_rate);
    let is_call_halt_preempting_coupon_record_date = matches!(
        spec.trading_days_until_call_redemption_halt,
        Some(d) if d <= spec.trading_days_until_coupon_record_date
    );
    let tau_wait = spec.trading_days_until_coupon_record_date as f64 / 242.0;
    let waiting_period_carry_and_hedge_cost_per_100 =
        immediate_conversion_parity_per_100 * spec.funding_and_hedge_carry_rate_annual * tau_wait;
    let unhedged_waiting_period_one_sigma_stock_risk_per_100 = immediate_conversion_parity_per_100
        * spec.underlying_stock_annual_volatility
        * tau_wait.sqrt();
    let net_economic_advantage_of_post_record_conversion_per_100 =
        if is_call_halt_preempting_coupon_record_date {
            -net_after_tax_coupon_captured_if_delayed_per_100
        } else {
            net_after_tax_coupon_captured_if_delayed_per_100
                - waiting_period_carry_and_hedge_cost_per_100
        };
    let recommends_delaying_conversion_past_record_date =
        !is_call_halt_preempting_coupon_record_date
            && net_economic_advantage_of_post_record_conversion_per_100 > 0.0;
    if [
        immediate_conversion_parity_per_100,
        forfeited_gross_coupon_if_converted_today_per_100,
        net_after_tax_coupon_captured_if_delayed_per_100,
        waiting_period_carry_and_hedge_cost_per_100,
        unhedged_waiting_period_one_sigma_stock_risk_per_100,
        net_economic_advantage_of_post_record_conversion_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb coupon forfeiture conversion timing spec".to_string(),
        ));
    }
    Ok(CbCouponForfeitureConversionTimingReport {
        immediate_conversion_parity_per_100,
        forfeited_gross_coupon_if_converted_today_per_100,
        net_after_tax_coupon_captured_if_delayed_per_100,
        is_call_halt_preempting_coupon_record_date,
        waiting_period_carry_and_hedge_cost_per_100,
        unhedged_waiting_period_one_sigma_stock_risk_per_100,
        net_economic_advantage_of_post_record_conversion_per_100,
        recommends_delaying_conversion_past_record_date,
    })
}

/// Coupon-record-date selling and overnight capture scenario inputs.
/// Tax rates and mean reversion are assumptions, not guaranteed trading gains.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExCouponTaxShieldAndCleanPriceGapSpec {
    pub holder_cb_par_yuan: f64,
    pub pre_record_dirty_price_per_100: f64,
    pub annual_gross_coupon_per_100: f64,
    pub individual_coupon_withholding_tax_rate: f64,
    pub institutional_effective_coupon_tax_rate: f64,
    pub expected_record_date_tax_dump_discount_fraction: f64,
    pub expected_ex_date_mean_reversion_capture_ratio: f64,
    pub round_trip_trading_cost_rate: f64,
}

impl CbExCouponTaxShieldAndCleanPriceGapSpec {
    /// Use the bridge's dirty quote and capped accrued-interest coupon proxy,
    /// falling back to the supplied annual coupon when accrual is at most 0.05.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holder_cb_par_yuan: f64,
        fallback_annual_gross_coupon_per_100: f64,
        individual_coupon_withholding_tax_rate: f64,
        institutional_effective_coupon_tax_rate: f64,
        expected_record_date_tax_dump_discount_fraction: f64,
        expected_ex_date_mean_reversion_capture_ratio: f64,
        round_trip_trading_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            holder_cb_par_yuan,
            pre_record_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            annual_gross_coupon_per_100: if bridge.accrued_interest_per_100 > 0.05 {
                bridge.accrued_interest_per_100.clamp(0.05, 10.0)
            } else {
                fallback_annual_gross_coupon_per_100
            },
            individual_coupon_withholding_tax_rate,
            institutional_effective_coupon_tax_rate,
            expected_record_date_tax_dump_discount_fraction,
            expected_ex_date_mean_reversion_capture_ratio,
            round_trip_trading_cost_rate,
        };
        let _ = evaluate_cb_ex_coupon_tax_shield_and_clean_price_gap(&candidate)?;
        Ok(candidate)
    }
}

/// Retail coupon tax drag and cost-net institutional overnight capture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExCouponTaxShieldAndCleanPriceGapReport {
    pub individual_coupon_tax_drag_per_100_yuan: f64,
    pub individual_net_after_tax_coupon_per_100_yuan: f64,
    pub record_date_depressed_dirty_price_per_100: f64,
    pub theoretical_ex_coupon_reference_price_per_100: f64,
    pub individual_sell_before_record_net_advantage_yuan: f64,
    pub institutional_overnight_tax_arbitrage_pnl_yuan: f64,
    pub breakeven_tax_dump_discount_fraction: f64,
    pub should_individual_sell_before_record_date: bool,
    pub is_institutional_overnight_capture_profitable: bool,
}

fn validate_cb_ex_coupon_tax_shield_and_clean_price_gap_spec(
    spec: &CbExCouponTaxShieldAndCleanPriceGapSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.holder_cb_par_yuan,
        spec.pre_record_dirty_price_per_100,
        spec.annual_gross_coupon_per_100,
        spec.individual_coupon_withholding_tax_rate,
        spec.institutional_effective_coupon_tax_rate,
        spec.expected_record_date_tax_dump_discount_fraction,
        spec.expected_ex_date_mean_reversion_capture_ratio,
        spec.round_trip_trading_cost_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.holder_cb_par_yuan > 0.0
        && (10.0..=500.0).contains(&spec.pre_record_dirty_price_per_100)
        && spec.annual_gross_coupon_per_100 > 0.0
        && spec.annual_gross_coupon_per_100 <= 10.0
        && (0.0..=0.50).contains(&spec.individual_coupon_withholding_tax_rate)
        && (0.0..=0.50).contains(&spec.institutional_effective_coupon_tax_rate)
        && (0.0..=0.50).contains(&spec.expected_record_date_tax_dump_discount_fraction)
        && (0.0..=1.0).contains(&spec.expected_ex_date_mean_reversion_capture_ratio)
        && (0.0..=0.01).contains(&spec.round_trip_trading_cost_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB ex-coupon tax-shield inputs".into(),
        ));
    }
    Ok(())
}

/// Evaluate the specified ex-coupon price gap and tax/cost trade-off.
pub fn evaluate_cb_ex_coupon_tax_shield_and_clean_price_gap(
    spec: &CbExCouponTaxShieldAndCleanPriceGapSpec,
) -> Result<CbExCouponTaxShieldAndCleanPriceGapReport, crate::errors::CcbError> {
    validate_cb_ex_coupon_tax_shield_and_clean_price_gap_spec(spec)?;
    let individual_coupon_tax_drag_per_100_yuan =
        spec.annual_gross_coupon_per_100 * spec.individual_coupon_withholding_tax_rate;
    let individual_net_after_tax_coupon_per_100_yuan =
        spec.annual_gross_coupon_per_100 * (1.0 - spec.individual_coupon_withholding_tax_rate);
    let record_date_depressed_dirty_price_per_100 = (spec.pre_record_dirty_price_per_100
        - spec.expected_record_date_tax_dump_discount_fraction * spec.annual_gross_coupon_per_100)
        .max(1.0);
    let theoretical_ex_coupon_reference_price_per_100 =
        (record_date_depressed_dirty_price_per_100 - spec.annual_gross_coupon_per_100).max(0.01);
    let lots_100 = spec.holder_cb_par_yuan / 100.0;
    let individual_avoid_per_100 = spec.annual_gross_coupon_per_100
        * (spec.individual_coupon_withholding_tax_rate
            - spec.expected_record_date_tax_dump_discount_fraction
                * spec.expected_ex_date_mean_reversion_capture_ratio)
        - record_date_depressed_dirty_price_per_100 * spec.round_trip_trading_cost_rate;
    let individual_sell_before_record_net_advantage_yuan = lots_100 * individual_avoid_per_100;
    let inst_capture_per_100 = spec.annual_gross_coupon_per_100
        * (spec.expected_record_date_tax_dump_discount_fraction
            * spec.expected_ex_date_mean_reversion_capture_ratio
            - spec.institutional_effective_coupon_tax_rate)
        - record_date_depressed_dirty_price_per_100 * spec.round_trip_trading_cost_rate;
    let institutional_overnight_tax_arbitrage_pnl_yuan = lots_100 * inst_capture_per_100;
    let breakeven_tax_dump_discount_fraction = ((spec.individual_coupon_withholding_tax_rate
        - (spec.pre_record_dirty_price_per_100 * spec.round_trip_trading_cost_rate)
            / spec.annual_gross_coupon_per_100)
        .max(0.0)
        / (spec.expected_ex_date_mean_reversion_capture_ratio - spec.round_trip_trading_cost_rate)
            .max(1.0e-6))
    .clamp(0.0, 1.0);
    let report = CbExCouponTaxShieldAndCleanPriceGapReport {
        individual_coupon_tax_drag_per_100_yuan,
        individual_net_after_tax_coupon_per_100_yuan,
        record_date_depressed_dirty_price_per_100,
        theoretical_ex_coupon_reference_price_per_100,
        individual_sell_before_record_net_advantage_yuan,
        institutional_overnight_tax_arbitrage_pnl_yuan,
        breakeven_tax_dump_discount_fraction,
        should_individual_sell_before_record_date: individual_sell_before_record_net_advantage_yuan
            > 0.0,
        is_institutional_overnight_capture_profitable:
            institutional_overnight_tax_arbitrage_pnl_yuan > 0.0,
    };
    if [
        report.individual_coupon_tax_drag_per_100_yuan,
        report.individual_net_after_tax_coupon_per_100_yuan,
        report.record_date_depressed_dirty_price_per_100,
        report.theoretical_ex_coupon_reference_price_per_100,
        report.individual_sell_before_record_net_advantage_yuan,
        report.institutional_overnight_tax_arbitrage_pnl_yuan,
        report.breakeven_tax_dump_discount_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ex-coupon tax-shield result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Simultaneous equity, bond-yield, and implied-volatility stress inputs.
/// Vega is per volatility point; stock shocks are decimal fractions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTripleKillNonlinearStressSpec {
    pub initial_cb_dirty_price_per_100: f64,
    pub initial_parity_per_100: f64,
    pub initial_pure_bond_floor_per_100: f64,
    pub cb_parity_delta: f64,
    pub cb_parity_gamma_per_100: f64,
    pub cb_vega_per_vol_point: f64,
    pub pure_bond_modified_duration_years: f64,
    pub stock_spot_shock_pct: f64,
    pub bond_yield_spike_bps: f64,
    pub cb_implied_vol_shock_points: f64,
}

impl CbTripleKillNonlinearStressSpec {
    /// Bridge normalized prices, then validate the supplied stress assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_parity_delta: f64,
        cb_parity_gamma_per_100: f64,
        cb_vega_per_vol_point: f64,
        pure_bond_modified_duration_years: f64,
        stock_spot_shock_pct: f64,
        bond_yield_spike_bps: f64,
        cb_implied_vol_shock_points: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let initial_cb_dirty_price_per_100 =
            bridge.effective_dirty_price_per_100.clamp(60.0, 350.0);
        let candidate = Self {
            initial_cb_dirty_price_per_100,
            initial_parity_per_100: bridge.parity_per_100.clamp(20.0, 350.0),
            initial_pure_bond_floor_per_100: bridge
                .engine_bond_floor_per_100
                .clamp(50.0, 130.0)
                .min(initial_cb_dirty_price_per_100),
            cb_parity_delta,
            cb_parity_gamma_per_100,
            cb_vega_per_vol_point,
            pure_bond_modified_duration_years,
            stock_spot_shock_pct,
            bond_yield_spike_bps,
            cb_implied_vol_shock_points,
        };
        let _ = evaluate_cb_triple_kill_nonlinear_stress(&candidate)?;
        Ok(candidate)
    }
}

/// Local Greek attribution with an exponential-duration stressed bond floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTripleKillNonlinearStressReport {
    pub parity_change_per_100: f64,
    pub equity_delta_gamma_pnl_per_100: f64,
    pub stressed_bond_floor_per_100: f64,
    pub bond_floor_erosion_loss_per_100: f64,
    pub valuation_vega_compression_pnl_per_100: f64,
    pub unfloored_stressed_cb_price_per_100: f64,
    pub floored_stressed_cb_price_per_100: f64,
    pub total_triple_kill_drawdown_pct: f64,
    pub is_bond_floor_binding_after_shock: bool,
}

/// Apply the specified delta-gamma, duration, and vega approximation. This is
/// joint-shock attribution, not a calibrated correlation process or full repricer.
pub fn evaluate_cb_triple_kill_nonlinear_stress(
    spec: &CbTripleKillNonlinearStressSpec,
) -> Result<CbTripleKillNonlinearStressReport, crate::errors::CcbError> {
    let valid = [
        spec.initial_cb_dirty_price_per_100,
        spec.initial_parity_per_100,
        spec.initial_pure_bond_floor_per_100,
        spec.cb_parity_delta,
        spec.cb_parity_gamma_per_100,
        spec.cb_vega_per_vol_point,
        spec.pure_bond_modified_duration_years,
        spec.stock_spot_shock_pct,
        spec.bond_yield_spike_bps,
        spec.cb_implied_vol_shock_points,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=350.0).contains(&spec.initial_cb_dirty_price_per_100)
        && (20.0..=350.0).contains(&spec.initial_parity_per_100)
        && (50.0..=130.0).contains(&spec.initial_pure_bond_floor_per_100)
        && spec.initial_pure_bond_floor_per_100 <= spec.initial_cb_dirty_price_per_100
        && (0.0..=1.0).contains(&spec.cb_parity_delta)
        && (0.0..=0.10).contains(&spec.cb_parity_gamma_per_100)
        && (0.0..=5.0).contains(&spec.cb_vega_per_vol_point)
        && (0.1..=6.0).contains(&spec.pure_bond_modified_duration_years)
        && (-0.50..=0.50).contains(&spec.stock_spot_shock_pct)
        && (-200.0..=500.0).contains(&spec.bond_yield_spike_bps)
        && (-30.0..=30.0).contains(&spec.cb_implied_vol_shock_points);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb triple kill nonlinear stress spec".to_string(),
        ));
    }

    let parity_change_per_100 = spec.initial_parity_per_100 * spec.stock_spot_shock_pct;
    let equity_delta_gamma_pnl_per_100 = spec.cb_parity_delta * parity_change_per_100
        + 0.5 * spec.cb_parity_gamma_per_100 * parity_change_per_100 * parity_change_per_100;
    let yield_shock_decimal = spec.bond_yield_spike_bps / 10_000.0;
    let stressed_bond_floor_per_100 = spec.initial_pure_bond_floor_per_100
        * (-spec.pure_bond_modified_duration_years * yield_shock_decimal).exp();
    let bond_floor_erosion_loss_per_100 =
        spec.initial_pure_bond_floor_per_100 - stressed_bond_floor_per_100;
    let bond_weight_sensitivity = 1.0 - spec.cb_parity_delta;
    let valuation_vega_compression_pnl_per_100 =
        spec.cb_vega_per_vol_point * spec.cb_implied_vol_shock_points;
    let unfloored_stressed_cb_price_per_100 = spec.initial_cb_dirty_price_per_100
        + equity_delta_gamma_pnl_per_100
        - bond_weight_sensitivity * bond_floor_erosion_loss_per_100
        + valuation_vega_compression_pnl_per_100;
    let floored_stressed_cb_price_per_100 =
        unfloored_stressed_cb_price_per_100.max(stressed_bond_floor_per_100);
    let total_triple_kill_drawdown_pct = (floored_stressed_cb_price_per_100
        - spec.initial_cb_dirty_price_per_100)
        / spec.initial_cb_dirty_price_per_100;
    let is_bond_floor_binding_after_shock =
        unfloored_stressed_cb_price_per_100 <= stressed_bond_floor_per_100;
    if [
        parity_change_per_100,
        equity_delta_gamma_pnl_per_100,
        stressed_bond_floor_per_100,
        bond_floor_erosion_loss_per_100,
        valuation_vega_compression_pnl_per_100,
        unfloored_stressed_cb_price_per_100,
        floored_stressed_cb_price_per_100,
        total_triple_kill_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb triple kill nonlinear stress spec".to_string(),
        ));
    }
    Ok(CbTripleKillNonlinearStressReport {
        parity_change_per_100,
        equity_delta_gamma_pnl_per_100,
        stressed_bond_floor_per_100,
        bond_floor_erosion_loss_per_100,
        valuation_vega_compression_pnl_per_100,
        unfloored_stressed_cb_price_per_100,
        floored_stressed_cb_price_per_100,
        total_triple_kill_drawdown_pct,
        is_bond_floor_binding_after_shock,
    })
}

/// Local carry/theta scenario for step-up coupons and back-loaded redemption.
/// Inputs are per 100; the option-decay weight is a supplied proxy, not a calibrated Greek.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec {
    pub current_pure_bond_floor_per_100: f64,
    pub current_embedded_option_value_per_100: f64,
    pub current_year_cash_coupon_per_100: f64,
    pub terminal_maturity_redemption_payout_per_100: f64,
    pub remaining_maturity_years: f64,
    pub straight_bond_credit_discount_yield: f64,
    pub cas22_liability_effective_interest_rate: f64,
    pub equity_option_implied_volatility: f64,
    pub option_time_decay_sensitivity_weight: f64,
}

impl CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec {
    /// Bridge the existing carry/theta model without changing its per-100 units.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_annual_coupon_per_100: f64,
        straight_bond_discount_yield_annual: f64,
        cas22_effective_interest_rate_annual: f64,
        option_theta_moneyness_weight: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 130.0),
            current_embedded_option_value_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 250.0),
            current_year_cash_coupon_per_100: current_annual_coupon_per_100,
            terminal_maturity_redemption_payout_per_100: ctx
                .contract
                .spec
                .spec
                .maturity_redemption_pct
                .clamp(100.0, 130.0),
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            straight_bond_credit_discount_yield: straight_bond_discount_yield_annual,
            cas22_liability_effective_interest_rate: cas22_effective_interest_rate_annual,
            equity_option_implied_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |s| s.flat_volatility.clamp(0.05, 1.50)),
            option_time_decay_sensitivity_weight: option_theta_moneyness_weight,
        };
        evaluate_cb_step_up_coupon_back_end_loading_and_option_theta_decay(&candidate)?;
        Ok(candidate)
    }
}

/// Annual carry and option-decay scissors, using a 242-trading-day convention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport {
    pub terminal_payout_present_value_per_100: f64,
    pub terminal_back_end_pv_concentration_ratio: f64,
    pub annual_bond_floor_pull_to_par_price_ramp_per_100: f64,
    pub total_annual_bond_floor_carry_theta_per_100: f64,
    pub annual_embedded_option_theta_decay_per_100: f64,
    pub net_cb_holding_theta_per_100_per_year: f64,
    pub net_cb_daily_holding_theta_bps_of_cb_price: f64,
    pub cas22_annual_non_cash_interest_accrual_per_100: f64,
    pub is_positive_net_theta_pull_to_par_regime: bool,
}

/// Evaluate the prescribed local bond carry and embedded-option decay approximation.
/// The non-cash accrual diagnostic is not an issuer-specific accounting schedule.
pub fn evaluate_cb_step_up_coupon_back_end_loading_and_option_theta_decay(
    spec: &CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec,
) -> Result<CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_pure_bond_floor_per_100,
        spec.current_embedded_option_value_per_100,
        spec.current_year_cash_coupon_per_100,
        spec.terminal_maturity_redemption_payout_per_100,
        spec.remaining_maturity_years,
        spec.straight_bond_credit_discount_yield,
        spec.cas22_liability_effective_interest_rate,
        spec.equity_option_implied_volatility,
        spec.option_time_decay_sensitivity_weight,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=130.0).contains(&spec.current_pure_bond_floor_per_100)
        && (0.0..=250.0).contains(&spec.current_embedded_option_value_per_100)
        && (0.05..=6.0).contains(&spec.current_year_cash_coupon_per_100)
        && (100.0..=130.0).contains(&spec.terminal_maturity_redemption_payout_per_100)
        && (0.10..=6.0).contains(&spec.remaining_maturity_years)
        && (0.01..=0.25).contains(&spec.straight_bond_credit_discount_yield)
        && (0.01..=0.25).contains(&spec.cas22_liability_effective_interest_rate)
        && (0.05..=1.50).contains(&spec.equity_option_implied_volatility)
        && (0.10..=2.0).contains(&spec.option_time_decay_sensitivity_weight);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB step-up coupon back-end loading and theta input is invalid".into(),
        ));
    }
    let terminal_payout_present_value_per_100 = spec.terminal_maturity_redemption_payout_per_100
        * (-spec.straight_bond_credit_discount_yield * spec.remaining_maturity_years).exp();
    let terminal_back_end_pv_concentration_ratio = (terminal_payout_present_value_per_100
        / spec.current_pure_bond_floor_per_100)
        .clamp(0.0, 1.0);
    let total_annual_bond_floor_carry_theta_per_100 =
        spec.straight_bond_credit_discount_yield * spec.current_pure_bond_floor_per_100;
    let annual_bond_floor_pull_to_par_price_ramp_per_100 =
        total_annual_bond_floor_carry_theta_per_100 - spec.current_year_cash_coupon_per_100;
    let annual_embedded_option_theta_decay_per_100 = (0.5
        * spec.option_time_decay_sensitivity_weight
        * spec.equity_option_implied_volatility
        * spec.current_embedded_option_value_per_100)
        / spec.remaining_maturity_years.sqrt();
    let net_cb_holding_theta_per_100_per_year =
        total_annual_bond_floor_carry_theta_per_100 - annual_embedded_option_theta_decay_per_100;
    let total_cb_price =
        spec.current_pure_bond_floor_per_100 + spec.current_embedded_option_value_per_100;
    let net_cb_daily_holding_theta_bps_of_cb_price =
        10_000.0 * net_cb_holding_theta_per_100_per_year / (242.0 * total_cb_price);
    let cas22_annual_non_cash_interest_accrual_per_100 =
        (spec.cas22_liability_effective_interest_rate * spec.current_pure_bond_floor_per_100
            - spec.current_year_cash_coupon_per_100)
            .max(0.0);
    let is_positive_net_theta_pull_to_par_regime = net_cb_holding_theta_per_100_per_year > 0.0
        && annual_bond_floor_pull_to_par_price_ramp_per_100 > 0.0;
    let report = CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport {
        terminal_payout_present_value_per_100,
        terminal_back_end_pv_concentration_ratio,
        annual_bond_floor_pull_to_par_price_ramp_per_100,
        total_annual_bond_floor_carry_theta_per_100,
        annual_embedded_option_theta_decay_per_100,
        net_cb_holding_theta_per_100_per_year,
        net_cb_daily_holding_theta_bps_of_cb_price,
        cas22_annual_non_cash_interest_accrual_per_100,
        is_positive_net_theta_pull_to_par_regime,
    };
    if [
        report.terminal_payout_present_value_per_100,
        report.terminal_back_end_pv_concentration_ratio,
        report.annual_bond_floor_pull_to_par_price_ramp_per_100,
        report.total_annual_bond_floor_carry_theta_per_100,
        report.annual_embedded_option_theta_decay_per_100,
        report.net_cb_holding_theta_per_100_per_year,
        report.net_cb_daily_holding_theta_bps_of_cb_price,
        report.cas22_annual_non_cash_interest_accrual_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB step-up coupon back-end loading and theta result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Cross-asset skew and variance-dispersion scenario. Vega is per unit decimal
/// volatility (not per percentage point); margin carry uses a one-year horizon.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionSpec {
    pub stock_spot_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub cb_implied_volatility: f64,
    pub cb_vega_per_100: f64,
    pub listed_etf_option_atm_implied_vol: f64,
    pub listed_etf_option_skew_slope: f64,
    pub stock_to_etf_beta: f64,
    pub forecast_idiosyncratic_volatility: f64,
    pub listed_option_vega_per_contract_yuan: f64,
    pub option_margin_per_contract_yuan: f64,
    pub annualized_margin_funding_rate: f64,
    pub round_trip_volatility_slippage: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionReport {
    pub cb_conversion_log_moneyness: f64,
    pub skew_adjusted_etf_option_implied_vol: f64,
    pub dispersion_implied_fair_stock_vol: f64,
    pub gross_volatility_dispersion_spread: f64,
    pub vega_hedge_etf_option_contracts_per_100: f64,
    pub annual_option_margin_carry_cost_per_100: f64,
    pub net_dispersion_expected_pnl_per_100: f64,
    pub net_dispersion_edge_bps_of_par: f64,
    pub is_long_cb_dispersion_arb_profitable: bool,
}

/// Compare the long-CB volatility edge with ETF-option hedge margin and
/// slippage. A positive scenario P&L does not imply executable arbitrage.
pub fn evaluate_cb_listed_sse_szse_etf_option_skew_and_convertible_vega_dispersion(
    spec: &CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionSpec,
) -> Result<CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB listed SSE/SZSE ETF option skew and vega dispersion input is invalid".into(),
        )
    };
    let valid = [
        spec.stock_spot_price_yuan,
        spec.conversion_price_yuan,
        spec.cb_implied_volatility,
        spec.cb_vega_per_100,
        spec.listed_etf_option_atm_implied_vol,
        spec.listed_etf_option_skew_slope,
        spec.stock_to_etf_beta,
        spec.forecast_idiosyncratic_volatility,
        spec.listed_option_vega_per_contract_yuan,
        spec.option_margin_per_contract_yuan,
        spec.annualized_margin_funding_rate,
        spec.round_trip_volatility_slippage,
    ]
    .iter()
    .all(|v| v.is_finite())
        && spec.stock_spot_price_yuan > 0.0
        && spec.stock_spot_price_yuan <= 2_000.0
        && spec.conversion_price_yuan > 0.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.cb_implied_volatility > 0.05
        && spec.cb_implied_volatility <= 2.00
        && spec.cb_vega_per_100 > 0.0
        && spec.cb_vega_per_100 <= 200.0
        && spec.listed_etf_option_atm_implied_vol > 0.05
        && spec.listed_etf_option_atm_implied_vol <= 1.50
        && (-1.0..=1.0).contains(&spec.listed_etf_option_skew_slope)
        && spec.stock_to_etf_beta > 0.10
        && spec.stock_to_etf_beta <= 3.00
        && (0.02..=1.50).contains(&spec.forecast_idiosyncratic_volatility)
        && spec.listed_option_vega_per_contract_yuan > 0.0
        && spec.listed_option_vega_per_contract_yuan <= 10_000.0
        && (0.0..=200_000.0).contains(&spec.option_margin_per_contract_yuan)
        && (0.0..=0.20).contains(&spec.annualized_margin_funding_rate)
        && (0.0..=0.15).contains(&spec.round_trip_volatility_slippage);
    if !valid {
        return Err(invalid());
    }

    let cb_conversion_log_moneyness =
        log_price_ratio(spec.conversion_price_yuan, spec.stock_spot_price_yuan).clamp(-0.80, 0.80);
    let skew_adjusted_etf_option_implied_vol = (spec.listed_etf_option_atm_implied_vol
        + spec.listed_etf_option_skew_slope * cb_conversion_log_moneyness)
        .max(0.03);
    let dispersion_implied_fair_stock_vol =
        ((spec.stock_to_etf_beta * skew_adjusted_etf_option_implied_vol).powi(2)
            + spec.forecast_idiosyncratic_volatility.powi(2))
        .sqrt();
    let gross_volatility_dispersion_spread =
        dispersion_implied_fair_stock_vol - spec.cb_implied_volatility;
    let vega_hedge_etf_option_contracts_per_100 =
        (spec.stock_to_etf_beta * spec.cb_vega_per_100) / spec.listed_option_vega_per_contract_yuan;
    let annual_option_margin_carry_cost_per_100 = vega_hedge_etf_option_contracts_per_100
        * spec.option_margin_per_contract_yuan
        * spec.annualized_margin_funding_rate;
    let net_vol_spread = gross_volatility_dispersion_spread - spec.round_trip_volatility_slippage;
    let net_dispersion_expected_pnl_per_100 =
        spec.cb_vega_per_100 * net_vol_spread - annual_option_margin_carry_cost_per_100;
    let net_dispersion_edge_bps_of_par = 100.0 * net_dispersion_expected_pnl_per_100;
    let is_long_cb_dispersion_arb_profitable = net_dispersion_expected_pnl_per_100 > 0.0;

    let report = CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionReport {
        cb_conversion_log_moneyness,
        skew_adjusted_etf_option_implied_vol,
        dispersion_implied_fair_stock_vol,
        gross_volatility_dispersion_spread,
        vega_hedge_etf_option_contracts_per_100,
        annual_option_margin_carry_cost_per_100,
        net_dispersion_expected_pnl_per_100,
        net_dispersion_edge_bps_of_par,
        is_long_cb_dispersion_arb_profitable,
    };
    if ![
        report.cb_conversion_log_moneyness,
        report.skew_adjusted_etf_option_implied_vol,
        report.dispersion_implied_fair_stock_vol,
        report.gross_volatility_dispersion_spread,
        report.vega_hedge_etf_option_contracts_per_100,
        report.annual_option_margin_carry_cost_per_100,
        report.net_dispersion_expected_pnl_per_100,
        report.net_dispersion_edge_bps_of_par,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Floating coupon fixing and per-100 ex-coupon settlement under supplied tax assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec {
    pub pre_ex_cb_dirty_price_100: f64,
    pub benchmark_lpr_rate: f64,
    pub contractual_credit_spread_rate: f64,
    pub step_up_seniority_addon_rate: f64,
    pub coupon_floor_rate: f64,
    pub coupon_cap_rate: f64,
    pub accrued_days_since_last_coupon: f64,
    pub withholding_tax_rate_on_coupon: f64,
    pub pre_ex_conversion_parity_100: f64,
    pub round_trip_tax_arbitrage_cost_100: f64,
}

impl CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        benchmark_lpr_rate: f64,
        contractual_credit_spread_rate: f64,
        step_up_seniority_addon_rate: f64,
        coupon_floor_rate: f64,
        coupon_cap_rate: f64,
        accrued_days_since_last_coupon: f64,
        withholding_tax_rate_on_coupon: f64,
        round_trip_tax_arbitrage_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_ex_cb_dirty_price_100: bridge.effective_dirty_price_per_100,
            benchmark_lpr_rate,
            contractual_credit_spread_rate,
            step_up_seniority_addon_rate,
            coupon_floor_rate,
            coupon_cap_rate,
            accrued_days_since_last_coupon,
            withholding_tax_rate_on_coupon,
            pre_ex_conversion_parity_100: bridge.parity_per_100,
            round_trip_tax_arbitrage_cost_100,
        };
        evaluate_cb_floating_lpr_linked_coupon_reset_and_ex_coupon_dirty_settlement(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport {
    pub uncapped_reset_coupon_rate: f64,
    pub effective_reset_coupon_100: f64,
    pub accrued_interest_100: f64,
    pub pre_ex_clean_price_100: f64,
    pub theoretical_ex_coupon_dirty_price_100: f64,
    pub after_tax_net_coupon_cash_100: f64,
    pub coupon_withholding_tax_drag_100: f64,
    pub taxable_holder_ex_coupon_breakeven_price_100: f64,
    pub tax_induced_sell_before_buy_after_edge_100: f64,
    pub should_convert_or_sell_before_record_date: bool,
}

pub fn evaluate_cb_floating_lpr_linked_coupon_reset_and_ex_coupon_dirty_settlement(
    spec: &CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec,
) -> Result<CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "floating LPR coupon reset and ex-coupon settlement inputs or results are invalid"
                .into(),
        )
    };
    if [
        spec.pre_ex_cb_dirty_price_100,
        spec.benchmark_lpr_rate,
        spec.contractual_credit_spread_rate,
        spec.step_up_seniority_addon_rate,
        spec.coupon_floor_rate,
        spec.coupon_cap_rate,
        spec.accrued_days_since_last_coupon,
        spec.withholding_tax_rate_on_coupon,
        spec.pre_ex_conversion_parity_100,
        spec.round_trip_tax_arbitrage_cost_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_ex_cb_dirty_price_100 <= 30.0
        || !(0.0..0.25).contains(&spec.benchmark_lpr_rate)
        || !(-0.05..0.25).contains(&spec.contractual_credit_spread_rate)
        || !(0.0..0.15).contains(&spec.step_up_seniority_addon_rate)
        || !(0.0..0.25).contains(&spec.coupon_floor_rate)
        || spec.coupon_cap_rate < spec.coupon_floor_rate
        || spec.coupon_cap_rate > 0.30
        || !(0.0..=365.0).contains(&spec.accrued_days_since_last_coupon)
        || !(0.0..=0.50).contains(&spec.withholding_tax_rate_on_coupon)
        || spec.pre_ex_conversion_parity_100 <= 0.0
        || spec.round_trip_tax_arbitrage_cost_100 < 0.0
    {
        return Err(invalid());
    }

    let uncapped_reset_coupon_rate = spec.benchmark_lpr_rate
        + spec.contractual_credit_spread_rate
        + spec.step_up_seniority_addon_rate;
    let effective_coupon_rate =
        uncapped_reset_coupon_rate.clamp(spec.coupon_floor_rate, spec.coupon_cap_rate);
    let effective_reset_coupon_100 = 100.0 * effective_coupon_rate;
    let accrued_interest_100 =
        effective_reset_coupon_100 * (spec.accrued_days_since_last_coupon / 365.0);
    let pre_ex_clean_price_100 = spec.pre_ex_cb_dirty_price_100 - accrued_interest_100;
    let theoretical_ex_coupon_dirty_price_100 =
        spec.pre_ex_cb_dirty_price_100 - effective_reset_coupon_100;
    let after_tax_net_coupon_cash_100 =
        effective_reset_coupon_100 * (1.0 - spec.withholding_tax_rate_on_coupon);
    let coupon_withholding_tax_drag_100 =
        effective_reset_coupon_100 * spec.withholding_tax_rate_on_coupon;
    let taxable_holder_ex_coupon_breakeven_price_100 =
        spec.pre_ex_cb_dirty_price_100 - after_tax_net_coupon_cash_100;
    let tax_induced_sell_before_buy_after_edge_100 =
        coupon_withholding_tax_drag_100 - spec.round_trip_tax_arbitrage_cost_100;
    let should_convert_or_sell_before_record_date = tax_induced_sell_before_buy_after_edge_100
        > 0.0
        || spec.pre_ex_conversion_parity_100
            > theoretical_ex_coupon_dirty_price_100 + after_tax_net_coupon_cash_100;
    let report = CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport {
        uncapped_reset_coupon_rate,
        effective_reset_coupon_100,
        accrued_interest_100,
        pre_ex_clean_price_100,
        theoretical_ex_coupon_dirty_price_100,
        after_tax_net_coupon_cash_100,
        coupon_withholding_tax_drag_100,
        taxable_holder_ex_coupon_breakeven_price_100,
        tax_induced_sell_before_buy_after_edge_100,
        should_convert_or_sell_before_record_date,
    };
    if [
        report.uncapped_reset_coupon_rate,
        report.effective_reset_coupon_100,
        report.accrued_interest_100,
        report.pre_ex_clean_price_100,
        report.theoretical_ex_coupon_dirty_price_100,
        report.after_tax_net_coupon_cash_100,
        report.coupon_withholding_tax_drag_100,
        report.taxable_holder_ex_coupon_breakeven_price_100,
        report.tax_induced_sell_before_buy_after_edge_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
