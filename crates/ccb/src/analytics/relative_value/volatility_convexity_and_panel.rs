//! Cross-sectional panel relative-value regressions, GARCH(1,1) volatility forecasting, mispricing deviation series, option vol scissors, board-regime volatility premia, elasticity/convexity asymmetry, implied-vs-realized dispersion, triple-kill stress, and listed ETF option skew.

use super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use crate::analytics::common::{all_finite, log_price_ratio};
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
