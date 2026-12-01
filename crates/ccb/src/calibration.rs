pub mod bond_halt_queue_panel;
pub use bond_halt_queue_panel::*;
pub mod price_cage_mm_panel;
#[doc(hidden)]
pub use price_cage_mm_panel as price_cage_mm_panel_v17;
pub use price_cage_mm_panel::*;
mod eb_panel;
pub(crate) mod eb_rolling_panel;
mod rolling_panel;
mod vwap_reset_panel;
use crate::afv::{
    AfvPdeConfig, AfvPdeIftGreeksReport, price_afv_pde_with_ift_from_origin,
    price_afv_pde_with_solve_count,
};
use crate::analytics::accrued_interest_per_100;
use crate::diagnostics::DiagnosticsRequest;
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use crate::risk::{CbModel, CbPricingRequest, RiskRequest, try_price_cb};
pub use eb_panel::*;
pub use eb_rolling_panel::*;
use ql_credit::SurvivalProbabilityCurve;
use ql_math::brent_solve;
pub use rolling_panel::*;
use serde::{Deserialize, Serialize};
pub use vwap_reset_panel::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuoteConvention {
    CleanPrice,
    DirtyPrice,
    Yield,
    Oas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RobustLoss {
    Quadratic,
    Huber,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OasShiftMode {
    #[default]
    ParallelRatesAndCredit,
    CreditOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationQuote {
    pub target: f64,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub weight: f64,
    pub convention: QuoteConvention,
    pub stale: bool,
    pub limit_hit: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CbCalibrationObjective {
    pub convention: QuoteConvention,
    pub robust_loss: RobustLoss,
    pub bid_ask_weighting: bool,
    pub exclude_stale: bool,
    pub exclude_limit_hit: bool,
    #[serde(default)]
    pub oas_shift_mode: OasShiftMode,
}

impl Default for CbCalibrationObjective {
    fn default() -> Self {
        Self {
            convention: QuoteConvention::CleanPrice,
            robust_loss: RobustLoss::Quadratic,
            bid_ask_weighting: true,
            exclude_stale: true,
            exclude_limit_hit: true,
            oas_shift_mode: OasShiftMode::ParallelRatesAndCredit,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationDiagnostics {
    pub parameter_count: usize,
    pub quote_count: usize,
    pub jacobian_rank: usize,
    pub condition_number: f64,
    pub residuals: Vec<f64>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationResult {
    pub parameter: f64,
    pub model_price: f64,
    pub residual: f64,
    pub diagnostics: CalibrationDiagnostics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointCalibrationResult {
    pub oas: f64,
    pub volatility: f64,
    pub residuals: Vec<f64>,
    pub iterations: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointLmCalibrationReport {
    pub oas: f64,
    pub volatility: f64,
    pub model_prices: Vec<f64>,
    pub residuals: Vec<f64>,
    pub weighted_objective: f64,
    pub iterations: usize,
    pub converged: bool,
    pub diagnostics: CalibrationDiagnostics,
    /// Row 0 is d(oas)/d(quote), and row 1 is d(volatility)/d(quote).
    pub quote_sensitivity_matrix: [Vec<f64>; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CbCalibrator;

#[derive(Clone, Debug)]
struct JointEvaluation {
    jacobian: Option<Vec<[f64; 2]>>,
    model_prices: Vec<f64>,
    residuals: Vec<f64>,
    weights: Vec<f64>,
    curvature_weights: Vec<f64>,
    weighted_objective: f64,
}

fn calibration_pricing_request(model: CbModel) -> CbPricingRequest {
    CbPricingRequest {
        model,
        risk: RiskRequest {
            include_greeks: false,
            ..RiskRequest::default()
        },
        diagnostics: DiagnosticsRequest {
            include_convergence: false,
            include_probabilities: false,
            include_lattice_summary: false,
            ..DiagnosticsRequest::default()
        },
        ..CbPricingRequest::default()
    }
}

impl CbCalibrator {
    pub fn implied_oas(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quote: &CalibrationQuote,
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        Self::implied_oas_quotes(
            contract,
            market,
            model,
            std::slice::from_ref(quote),
            objective,
        )
    }

    pub fn implied_oas_quotes(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        if quotes.is_empty() {
            return Err(CbPricingError::InvalidRequest(
                "at least one calibration quote is required".into(),
            ));
        }
        for quote in quotes {
            validate_quote(quote, objective)?;
        }
        let base_request = calibration_pricing_request(model);
        let base_model = try_price_cb(contract, market, &base_request)?.model_price;
        let mut objective_fn = |oas: f64| {
            let bumped = apply_oas_shift(market, oas, objective.oas_shift_mode);
            let report = try_price_cb(contract, &bumped, &base_request)
                .map(|report| report.model_price)
                .unwrap_or(f64::NAN);
            let residual = quotes
                .iter()
                .map(|quote| {
                    let model = match quote.convention {
                        QuoteConvention::Oas => oas,
                        _ => model_quote_value_with_market(
                            contract,
                            &bumped,
                            report,
                            quote.convention,
                        )
                        .unwrap_or(f64::NAN),
                    };
                    robust_weighted_residual(model - quote.target, quote, objective)
                })
                .sum::<f64>();
            residual / quotes.len() as f64
        };
        let zero = objective_fn(0.0);
        if zero.is_finite() && zero.abs() <= 1e-10 {
            return checked_scalar_result(
                CalibrationResult {
                    parameter: 0.0,
                    model_price: base_model,
                    residual: zero,
                    diagnostics: CalibrationDiagnostics {
                        parameter_count: 1,
                        quote_count: quotes.len(),
                        jacobian_rank: 1,
                        condition_number: 1.0,
                        residuals: quotes
                            .iter()
                            .map(|quote| {
                                let model = match quote.convention {
                                    QuoteConvention::Oas => 0.0,
                                    _ => model_quote_value_with_market(
                                        contract,
                                        market,
                                        base_model,
                                        quote.convention,
                                    )
                                    .unwrap_or(f64::NAN),
                                };
                                model - quote.target
                            })
                            .collect(),
                        message: "stationary signed-score compromise; inspect individual residuals"
                            .into(),
                    },
                },
                objective.robust_loss,
            );
        }
        let (parameter, _low, _high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            -0.5,
            0.5,
            "calibration objective returned a non-finite value",
        )?;
        let calibrated_market = apply_oas_shift(market, parameter, objective.oas_shift_mode);
        let model_price = try_price_cb(contract, &calibrated_market, &base_request)?.model_price;
        let residual = quotes
            .iter()
            .map(|quote| {
                let model = match quote.convention {
                    QuoteConvention::Oas => parameter,
                    _ => model_quote_value_with_market(
                        contract,
                        &calibrated_market,
                        model_price,
                        quote.convention,
                    )
                    .unwrap_or(f64::NAN),
                };
                robust_weighted_residual(model - quote.target, quote, objective)
            })
            .sum::<f64>()
            / quotes.len() as f64;
        checked_scalar_result(
            CalibrationResult {
                parameter,
                model_price,
                residual,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: quotes.len(),
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: quotes
                        .iter()
                        .map(|quote| {
                            let model = match quote.convention {
                                QuoteConvention::Oas => parameter,
                                _ => model_quote_value_with_market(
                                    contract,
                                    &calibrated_market,
                                    model_price,
                                    quote.convention,
                                )
                                .unwrap_or(f64::NAN),
                            };
                            model - quote.target
                        })
                        .collect(),
                    message: "one-dimensional implied OAS solved with bracketed root".into(),
                },
            },
            objective.robust_loss,
        )
    }

    pub fn implied_volatility(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quote: &CalibrationQuote,
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        validate_quote(quote, objective)?;
        if market.equity_surface.is_none() {
            return Err(CbPricingError::Market(
                crate::errors::CbMarketError::MissingMarketInput("equity volatility".into()),
            ));
        }
        let base_request = calibration_pricing_request(model);
        let base_dirty = try_price_cb(contract, market, &base_request)?.model_price;
        let target_dirty = if quote.convention == QuoteConvention::Oas {
            try_price_cb(
                contract,
                &apply_oas_shift(market, quote.target, objective.oas_shift_mode),
                &base_request,
            )?
            .model_price
        } else {
            0.0
        };
        let mut objective_fn = |volatility: f64| {
            let Ok(bumped) = bump_volatility(market, volatility) else {
                return f64::NAN;
            };
            try_price_cb(contract, &bumped, &base_request)
                .map(|report| {
                    if quote.convention == QuoteConvention::Oas {
                        report.model_price - target_dirty
                    } else {
                        model_quote_value_with_market(
                            contract,
                            &bumped,
                            report.model_price,
                            quote.convention,
                        )
                        .map(|model| model - quote.target)
                        .unwrap_or(f64::NAN)
                    }
                })
                .unwrap_or(f64::NAN)
        };
        let base_volatility = market
            .equity_surface
            .as_ref()
            .map(|surface| surface.flat_volatility)
            .unwrap_or(0.0);
        let base_value = objective_fn(base_volatility);
        if base_value.is_finite() && base_value.abs() <= 1e-10 {
            return checked_scalar_result(
                CalibrationResult {
                    parameter: base_volatility,
                    model_price: base_dirty,
                    residual: base_value,
                    diagnostics: CalibrationDiagnostics {
                        parameter_count: 1,
                        quote_count: 1,
                        jacobian_rank: 1,
                        condition_number: 1.0,
                        residuals: vec![if quote.convention == QuoteConvention::Oas {
                            base_dirty - target_dirty
                        } else {
                            model_quote_value_with_market(
                                contract,
                                market,
                                base_dirty,
                                quote.convention,
                            )? - quote.target
                        }],
                        message: "stationary signed-score compromise; inspect individual residuals"
                            .into(),
                    },
                },
                objective.robust_loss,
            );
        }
        let (parameter, _low, _high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            1e-5,
            3.0,
            "volatility objective returned a non-finite value",
        )?;
        let bumped_market = bump_volatility(market, parameter)?;
        let model_price = try_price_cb(contract, &bumped_market, &base_request)?.model_price;
        let raw_residual = if quote.convention == QuoteConvention::Oas {
            model_price - target_dirty
        } else {
            model_quote_value_with_market(contract, &bumped_market, model_price, quote.convention)?
                - quote.target
        };
        let residual = robust_weighted_residual(raw_residual, quote, objective);
        checked_scalar_result(
            CalibrationResult {
                parameter,
                model_price,
                residual,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: 1,
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: vec![raw_residual],
                    message: "one-dimensional implied volatility solved with bracketed root".into(),
                },
            },
            objective.robust_loss,
        )
    }

    pub fn implied_volatility_quotes(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        if quotes.is_empty() {
            return Err(CbPricingError::InvalidRequest(
                "at least one calibration quote is required".into(),
            ));
        }
        for quote in quotes {
            validate_quote(quote, objective)?;
        }
        if market.equity_surface.is_none() {
            return Err(CbPricingError::Market(
                crate::errors::CbMarketError::MissingMarketInput("equity volatility".into()),
            ));
        }
        let base_request = calibration_pricing_request(model);
        let base_dirty = try_price_cb(contract, market, &base_request)?.model_price;
        let targets = quotes
            .iter()
            .map(|quote| {
                if quote.convention == QuoteConvention::Oas {
                    let shifted = apply_oas_shift(market, quote.target, objective.oas_shift_mode);
                    try_price_cb(contract, &shifted, &base_request)
                        .map(|report| report.model_price)
                        .unwrap_or(f64::NAN)
                } else {
                    quote.target
                }
            })
            .collect::<Vec<_>>();
        let residuals = |bumped: &ConvertibleMarketSnapshot, dirty| {
            quotes
                .iter()
                .zip(&targets)
                .map(|(quote, target)| {
                    let value = if quote.convention == QuoteConvention::Oas {
                        dirty
                    } else {
                        model_quote_value_with_market(contract, bumped, dirty, quote.convention)
                            .unwrap_or(f64::NAN)
                    };
                    value - target
                })
                .collect::<Vec<_>>()
        };
        let weighted_residual = |residuals: &[f64]| {
            residuals
                .iter()
                .zip(quotes)
                .map(|(residual, quote)| robust_weighted_residual(*residual, quote, objective))
                .sum::<f64>()
                / quotes.len() as f64
        };
        let mut objective_fn = |volatility: f64| {
            let Ok(bumped) = bump_volatility(market, volatility) else {
                return f64::NAN;
            };
            let price = try_price_cb(contract, &bumped, &base_request)
                .map(|report| report.model_price)
                .unwrap_or(f64::NAN);
            weighted_residual(&residuals(&bumped, price))
        };
        let base_volatility = market
            .equity_surface
            .as_ref()
            .map_or(0.0, |surface| surface.flat_volatility);
        let base_residuals = residuals(market, base_dirty);
        let zero = weighted_residual(&base_residuals);
        if zero.is_finite() && zero.abs() <= 1e-10 {
            return checked_scalar_result(
                CalibrationResult {
                    parameter: base_volatility,
                    model_price: base_dirty,
                    residual: zero,
                    diagnostics: CalibrationDiagnostics {
                        parameter_count: 1,
                        quote_count: quotes.len(),
                        jacobian_rank: 1,
                        condition_number: 1.0,
                        residuals: base_residuals,
                        message: "stationary signed-score compromise; inspect individual residuals"
                            .into(),
                    },
                },
                objective.robust_loss,
            );
        }
        let (parameter, _low, _high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            1e-5,
            3.0,
            "volatility objective returned a non-finite value",
        )?;
        let bumped = bump_volatility(market, parameter)?;
        let model_price = try_price_cb(contract, &bumped, &base_request)?.model_price;
        let residuals = residuals(&bumped, model_price);
        let residual = weighted_residual(&residuals);
        checked_scalar_result(
            CalibrationResult {
                parameter,
                model_price,
                residual,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: quotes.len(),
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals,
                    message: "multi-quote implied volatility solved with bracketed root".into(),
                },
            },
            objective.robust_loss,
        )
    }

    pub fn implied_jdcev_elasticity(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        base_config: &crate::lattice::TfLatticeConfig,
        base_jdcev: crate::market::JdcevParams,
        quote: &CalibrationQuote,
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        validate_quote(quote, objective)?;
        base_jdcev.validate().map_err(CbPricingError::Market)?;
        if quote.convention == QuoteConvention::Oas {
            return Err(CbPricingError::UnsupportedClause(
                "direct OAS quote conversion requires implied_oas or implied_volatility".into(),
            ));
        }
        let base_request = calibration_pricing_request(CbModel::TfLattice(*base_config));
        let mut objective_fn = |elasticity: f64| {
            let config = crate::lattice::TfLatticeConfig {
                jdcev: Some(crate::market::JdcevParams {
                    hazard_equity_elasticity: elasticity,
                    ..base_jdcev
                }),
                include_convergence: false,
                ..*base_config
            };
            try_price_cb(
                contract,
                market,
                &CbPricingRequest {
                    model: CbModel::TfLattice(config),
                    ..base_request
                },
            )
            .ok()
            .and_then(|report| {
                model_quote_value_with_market(
                    contract,
                    market,
                    report.model_price,
                    quote.convention,
                )
                .ok()
                .map(|model| model - quote.target)
            })
            .unwrap_or(f64::NAN)
        };
        let base_value = objective_fn(base_jdcev.hazard_equity_elasticity);
        if base_value.is_finite() && base_value.abs() <= 1e-10 {
            let config = crate::lattice::TfLatticeConfig {
                jdcev: Some(base_jdcev),
                include_convergence: false,
                ..*base_config
            };
            let model_price = try_price_cb(
                contract,
                market,
                &CbPricingRequest {
                    model: CbModel::TfLattice(config),
                    ..base_request
                },
            )?
            .model_price;
            return checked_scalar_result(
                CalibrationResult {
                    parameter: base_jdcev.hazard_equity_elasticity,
                    model_price,
                    residual: base_value,
                    diagnostics: CalibrationDiagnostics {
                        parameter_count: 1,
                        quote_count: 1,
                        jacobian_rank: 1,
                        condition_number: 1.0,
                        residuals: vec![base_value],
                        message: "stationary signed-score compromise; inspect individual residuals"
                            .into(),
                    },
                },
                objective.robust_loss,
            );
        }
        // Extreme elasticities can put the compensated stock mean outside a
        // bounded lattice. Bracket only within contiguous, finite price domains;
        // never replace an infeasible transition by clipped probabilities.
        let mut previous: Option<(f64, f64)> = None;
        let mut bracket = None;
        for index in 0..=64 {
            let x = -4.0 + index as f64 / 16.0;
            let y = objective_fn(x);
            if !y.is_finite() {
                previous = None;
                continue;
            }
            if y.abs() <= 1e-10 {
                bracket = Some((x, x));
                break;
            }
            if let Some((left, value)) = previous
                && value.signum() != y.signum()
            {
                bracket = Some((left, x));
                break;
            }
            previous = Some((x, y));
        }
        let (left, right) = bracket.ok_or_else(|| {
            CbPricingError::Solver(
                "JDCEV quote has no bracket inside the lattice's feasible domain".into(),
            )
        })?;
        let (parameter, _low, _high) = if left == right {
            (left, 0.0, 0.0)
        } else {
            solve_bracketed_1d_calibration(
                &mut objective_fn,
                left,
                right,
                "JDCEV elasticity left its feasible lattice domain",
            )?
        };
        let config = crate::lattice::TfLatticeConfig {
            jdcev: Some(crate::market::JdcevParams {
                hazard_equity_elasticity: parameter,
                ..base_jdcev
            }),
            include_convergence: false,
            ..*base_config
        };
        let report = try_price_cb(
            contract,
            market,
            &CbPricingRequest {
                model: CbModel::TfLattice(config),
                ..base_request
            },
        )?;
        let model_value =
            model_quote_value_with_market(contract, market, report.model_price, quote.convention)?;
        let residual = model_value - quote.target;
        checked_scalar_result(
            CalibrationResult {
                parameter,
                model_price: report.model_price,
                residual,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: 1,
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: vec![residual],
                    message: "one-dimensional implied JDCEV elasticity solved with bracketed root"
                        .into(),
                },
            },
            objective.robust_loss,
        )
    }

    pub fn joint(
        _contract: &ResolvedConvertibleBond,
        _market: &ConvertibleMarketSnapshot,
        quotes: &[CalibrationQuote],
        _objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        if quotes.len() < 2 {
            return Err(CbPricingError::UnsupportedClause(
                "joint calibration requires multiple independent quotes".into(),
            ));
        }
        Err(CbPricingError::InvalidRequest(
            "use joint_two_parameter with explicit model and ordered quotes".into(),
        ))
    }

    /// Simultaneous rank-checked OAS/volatility fit. All residuals must converge.
    pub fn joint_two_parameter(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointCalibrationResult, CbPricingError> {
        let fit = Self::calibrate_joint_oas_and_volatility_lm(
            contract, market, model, quotes, objective,
        )?;
        if !fit.converged || fit.residuals.iter().any(|r| r.abs() > 1e-7) {
            return Err(CbPricingError::Solver(
                "joint calibration residuals did not simultaneously converge".into(),
            ));
        }
        Ok(JointCalibrationResult {
            oas: fit.oas,
            volatility: fit.volatility,
            residuals: fit.residuals,
            iterations: fit.iterations,
        })
    }

    /// Simultaneously calibrate OAS and volatility with a bounded damped
    /// Gauss--Newton solver.  Unlike the legacy ordered calibration, every
    /// supplied quote participates in the same weighted normal equations.
    pub fn calibrate_joint_oas_and_volatility_lm(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointLmCalibrationReport, CbPricingError> {
        Self::calibrate_joint_lm(contract, market, model, quotes, objective, false)
    }

    /// Alias for the simultaneous, rank-checked OAS/volatility fit.
    pub fn calibrate_cb_joint(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointLmCalibrationReport, CbPricingError> {
        Self::calibrate_joint_oas_and_volatility_lm(contract, market, model, quotes, objective)
    }

    pub fn calibrate_joint_oas_and_volatility_afv_ift(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        afv_config: AfvPdeConfig,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointLmCalibrationReport, CbPricingError> {
        Self::calibrate_joint_lm(
            contract,
            market,
            CbModel::AfvPde(afv_config),
            quotes,
            objective,
            true,
        )
    }

    fn calibrate_joint_lm(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
        use_ift: bool,
    ) -> Result<JointLmCalibrationReport, CbPricingError> {
        if quotes.len() < 2 {
            return Err(CbPricingError::InvalidRequest(
                "joint LM calibration requires at least two quotes".into(),
            ));
        }
        for quote in quotes {
            validate_joint_quote(quote, objective)?;
        }
        market.validate()?;
        // Every non-OAS convention is a transform of this one CB price.
        if !quotes.iter().any(|q| q.convention == QuoteConvention::Oas) {
            return Err(underidentified(1));
        }
        let base_request = calibration_pricing_request(model);
        let base_volatility = calibration_base_volatility(market)?;
        let analytic = use_ift
            && matches!(model, CbModel::AfvPde(config)
            if analytic_afv_compatible(contract, &config));
        let evaluate = |p: [f64; 2]| -> Result<JointEvaluation, CbPricingError> {
            let bumped = bump_volatility(
                &apply_oas_shift(market, p[0], objective.oas_shift_mode),
                p[1],
            )?;
            let (price, derivatives) = if analytic {
                let CbModel::AfvPde(config) = model else {
                    unreachable!()
                };
                let (ift, _, _) = price_afv_pde_with_ift_from_origin(
                    contract,
                    &bumped,
                    market,
                    &config,
                    &base_request.diagnostics,
                )?;
                let doas = match objective.oas_shift_mode {
                    OasShiftMode::ParallelRatesAndCredit => ift.rho,
                    OasShiftMode::CreditOnly => ift.omicron_credit,
                };
                (ift.pde_result.total_price, Some([doas, ift.vega]))
            } else {
                (
                    try_price_cb(contract, &bumped, &base_request)?.model_price,
                    None,
                )
            };
            let mut jacobian = analytic.then(|| Vec::with_capacity(quotes.len()));
            let mut values = Vec::with_capacity(quotes.len());
            let mut residuals = Vec::with_capacity(quotes.len());
            let mut weights = Vec::with_capacity(quotes.len());
            for quote in quotes {
                let value = if quote.convention == QuoteConvention::Oas {
                    p[0]
                } else {
                    model_quote_value_with_market(contract, &bumped, price, quote.convention)?
                };
                if let Some(jacobian) = &mut jacobian {
                    let Some([doas, dvol]) = derivatives else {
                        return Err(CbPricingError::Solver(
                            "analytic calibration derivatives are unavailable".into(),
                        ));
                    };
                    let row = if quote.convention == QuoteConvention::Oas {
                        [1.0, 0.0]
                    } else {
                        let slope = quote_price_slope(contract, &bumped, price, quote.convention)?;
                        [slope * doas, slope * dvol]
                    };
                    jacobian.push(row);
                }
                let spread_weight = if objective.bid_ask_weighting {
                    match (quote.bid, quote.ask) {
                        (Some(bid), Some(ask)) if ask > bid => 1.0 / (ask - bid).powi(2),
                        _ => 1.0,
                    }
                } else {
                    1.0
                };
                values.push(value);
                residuals.push(value - quote.target);
                weights.push(quote.weight * spread_weight);
            }
            joint_evaluation(
                values,
                residuals,
                &weights,
                (objective.robust_loss == RobustLoss::Huber).then_some(1.0),
                jacobian,
            )
        };
        let min_oas = match objective.oas_shift_mode {
            OasShiftMode::ParallelRatesAndCredit => -0.05,
            OasShiftMode::CreditOnly => -market
                .credit_curve
                .as_ref()
                .map_or(0.0, |c| {
                    c.hazard_rates.iter().copied().fold(f64::INFINITY, f64::min)
                })
                .min(0.05),
        };
        let settings = JointFitSettings {
            bounds: [(min_oas, 0.5), (1e-4, 3.0)],
            prior: [0.0, base_volatility],
            prior_weight: 0.0,
            max_iterations: 60,
            tolerance: 1e-9,
        };
        let fit = solve_joint_lm(&evaluate, [0.0, base_volatility], &settings)?;
        let quote_sensitivity_matrix = joint_quote_sensitivities(
            &evaluate,
            &fit,
            &settings,
            CbCalibrationHessian::FiniteDifference,
            &vec![1.0; quotes.len()],
        )?;
        Ok(JointLmCalibrationReport {
            oas: fit.parameters[0],
            volatility: fit.parameters[1],
            model_prices: fit.evaluation.model_prices,
            residuals: fit.evaluation.residuals.clone(),
            weighted_objective: fit.evaluation.weighted_objective,
            iterations: fit.iterations,
            converged: fit.converged,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 2,
                quote_count: quotes.len(),
                jacobian_rank: fit.rank,
                condition_number: fit.condition_number,
                residuals: fit.evaluation.residuals,
                message: if use_ift {
                    "simultaneous OAS/volatility IFT Levenberg-Marquardt calibration"
                } else {
                    "simultaneous OAS/volatility Levenberg-Marquardt calibration"
                }
                .into(),
            },
            quote_sensitivity_matrix,
        })
    }

    pub fn calibrate_joint(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointCalibrationResult, CbPricingError> {
        Self::joint_two_parameter(contract, market, model, quotes, objective)
    }
}

/// One instrument/market observation; quote_scale is in the quote's native units.
#[derive(Clone, Copy, Debug)]
pub struct CbPanelObservationRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub quote: CalibrationQuote,
    pub quote_scale: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPanelCalibrationConfig {
    pub model: CbModel,
    pub prior_weight: f64,
    pub prior_oas_shift: f64,
    pub prior_vol_shift: f64,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub tolerance: f64,
}

impl Default for CbPanelCalibrationConfig {
    fn default() -> Self {
        Self {
            model: CbModel::default(),
            prior_weight: 0.0,
            prior_oas_shift: 0.0,
            prior_vol_shift: 0.0,
            huber_delta: None,
            max_iterations: 60,
            tolerance: 1e-9,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPanelCalibrationReport {
    pub oas_shift: f64,
    pub volatility_shift: f64,
    pub converged: bool,
    pub iterations: usize,
    pub data_jacobian_rank: usize,
    pub condition_number: f64,
    pub repriced_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    /// Derivatives with respect to native (not standardized) quote targets.
    pub quote_sensitivities_doas_dy: Vec<f64>,
    pub quote_sensitivities_dvol_dy: Vec<f64>,
    /// AFV-model primal solves, including fallback and residual-Hessian work.
    #[serde(default)]
    pub pde_solves: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CbCalibrationHessian {
    GaussNewton,
    /// Difference smooth residual Jacobians and assemble exact loss curvature.
    /// At a Huber kink use the saturated-side (zero) quote curvature.
    #[default]
    FiniteDifference,
}

/// Panel residual Jacobian. Automatic uses analytic AFV tangents where supported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CbPanelJacobian {
    #[default]
    Automatic,
    FiniteDifference,
}

/// Fit shared credit-only OAS/hazard and additive volatility-level shifts.
/// Minimize sum(weight * Huber((model - target) / quote_scale)) plus
/// prior_weight / 2 * ||shift - prior||². Data rank excludes the prior.
pub fn calibrate_cb_panel_joint(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    calibrate_cb_panel_joint_with_hessian(rows, config, CbCalibrationHessian::FiniteDifference)
}

// Implied-barrier activation currently has no differentiated IFT branch.
fn analytic_afv_compatible(contract: &ResolvedConvertibleBond, config: &AfvPdeConfig) -> bool {
    contract.state.outstanding_principal > 0.0
        && contract.event_grid.times.last().is_some_and(|t| *t > 0.0)
        && (config.future_trigger_mode
            != crate::state::FutureTriggerMode::ImpliedBarrierApproximation
            || !contract.event_book.events.iter().any(|event| {
                matches!(
                    event.kind,
                    crate::events::EventKind::IssuerCall {
                        trigger: Some(_),
                        ..
                    } | crate::events::EventKind::HolderPut {
                        trigger: Some(_),
                        ..
                    } | crate::events::EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
            }))
}

pub fn calibrate_cb_panel_joint_with_hessian(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
    hessian: CbCalibrationHessian,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    calibrate_cb_panel_joint_with_derivatives(rows, config, CbPanelJacobian::Automatic, hessian)
}

/// Select derivatives without changing the panel objective, quote units or solver.
pub fn calibrate_cb_panel_joint_with_derivatives(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
    jacobian: CbPanelJacobian,
    hessian: CbCalibrationHessian,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    if rows.is_empty()
        || !config.prior_weight.is_finite()
        || config.prior_weight < 0.0
        || !config.prior_oas_shift.is_finite()
        || !config.prior_vol_shift.is_finite()
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
        || config.max_iterations == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid panel calibration inputs".into(),
        ));
    }
    let mut lower = [f64::NEG_INFINITY; 2];
    for row in rows {
        validate_joint_quote(&row.quote, &CbCalibrationObjective::default())?;
        row.market.validate()?;
        let face = row.contract.spec.spec.face_per_unit;
        let parity = row.contract.state.conversion_ratio * row.market.spot / face * 100.0;
        if !face.is_finite() || face <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "face_per_unit must be finite and positive".into(),
            ));
        }
        if !parity.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        if !row.quote_scale.is_finite() || row.quote_scale <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "quote_scale must be finite and positive".into(),
            ));
        }
        let min_hazard = row.market.credit_curve.as_ref().map_or(0.0, |c| {
            c.hazard_rates.iter().copied().fold(f64::INFINITY, f64::min)
        });
        lower[0] = lower[0].max(-min_hazard);
        lower[1] = lower[1].max(-calibration_base_volatility(row.market)?);
    }
    let request = calibration_pricing_request(config.model);
    let weights = rows.iter().map(|r| r.quote.weight).collect::<Vec<_>>();
    let analytic_config = match config.model {
        CbModel::AfvPde(afv)
            if jacobian == CbPanelJacobian::Automatic
                && rows
                    .iter()
                    .all(|row| analytic_afv_compatible(row.contract, &afv)) =>
        {
            Some(afv)
        }
        _ => None,
    };
    let pde_solves = std::cell::Cell::new(0usize);
    let evaluate = |p: [f64; 2]| -> Result<JointEvaluation, CbPricingError> {
        let mut values = Vec::with_capacity(rows.len());
        let mut residuals = Vec::with_capacity(rows.len());
        let mut jacobian = analytic_config.map(|_| Vec::with_capacity(rows.len()));
        let mut solved: Vec<(usize, f64, Option<[f64; 2]>)> = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let market = apply_oas_shift(row.market, p[0], OasShiftMode::CreditOnly)
                .with_parallel_vol_shift(p[1])?;
            let previous = solved.iter().find(|(i, _, _)| {
                rows[*i].contract == row.contract && rows[*i].market == row.market
            });
            let (price, derivatives) = if let Some((_, price, derivatives)) = previous {
                (*price, *derivatives)
            } else {
                // Even OAS-only rows validate the contract/market pairing.
                let result = if let Some(afv) = analytic_config {
                    let (ift, _, count) = price_afv_pde_with_ift_from_origin(
                        row.contract,
                        &market,
                        row.market,
                        &afv,
                        &request.diagnostics,
                    )?;
                    pde_solves.set(pde_solves.get() + count);
                    (
                        ift.pde_result.total_price,
                        Some([ift.omicron_credit, ift.vega]),
                    )
                } else if let CbModel::AfvPde(afv) = config.model {
                    let (result, count) = price_afv_pde_with_solve_count(
                        row.contract,
                        &market,
                        &afv,
                        &request.diagnostics,
                    )?;
                    pde_solves.set(pde_solves.get() + count);
                    (result.total_price, None)
                } else {
                    (
                        try_price_cb(row.contract, &market, &request)?.model_price,
                        None,
                    )
                };
                solved.push((index, result.0, result.1));
                result
            };
            // Preserve report-level overflow checks even for native OAS rows.
            let face = row.contract.spec.spec.face_per_unit;
            let parity = row.contract.state.conversion_ratio * market.spot / face * 100.0;
            if !(price * 100.0 / face - parity).is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            let value = if row.quote.convention == QuoteConvention::Oas {
                p[0]
            } else {
                model_quote_value_with_market(row.contract, &market, price, row.quote.convention)?
            };
            if let Some(jacobian) = &mut jacobian {
                let derivative = if row.quote.convention == QuoteConvention::Oas {
                    [1.0, 0.0]
                } else {
                    let slope =
                        quote_price_slope(row.contract, &market, price, row.quote.convention)?;
                    derivatives
                        .expect("analytic panel derivatives")
                        .map(|d| d * slope)
                };
                jacobian.push(derivative.map(|d| d / row.quote_scale));
            }
            values.push(value);
            residuals.push((value - row.quote.target) / row.quote_scale);
        }
        if jacobian.is_none()
            && rows
                .iter()
                .all(|row| row.quote.convention == QuoteConvention::Oas)
        {
            jacobian = Some(
                rows.iter()
                    .map(|row| [row.quote_scale.recip(), 0.0])
                    .collect(),
            );
        }
        joint_evaluation(values, residuals, &weights, config.huber_delta, jacobian)
    };
    let settings = JointFitSettings {
        bounds: [(lower[0], f64::INFINITY), (lower[1], f64::INFINITY)],
        prior: [config.prior_oas_shift, config.prior_vol_shift],
        prior_weight: config.prior_weight,
        max_iterations: config.max_iterations,
        tolerance: config.tolerance,
    };
    let fit = solve_joint_lm(&evaluate, settings.prior, &settings)?;
    let [quote_sensitivities_doas_dy, quote_sensitivities_dvol_dy] = joint_quote_sensitivities(
        &evaluate,
        &fit,
        &settings,
        hessian,
        &rows
            .iter()
            .map(|r| r.quote_scale.recip())
            .collect::<Vec<_>>(),
    )?;
    Ok(CbPanelCalibrationReport {
        oas_shift: fit.parameters[0],
        volatility_shift: fit.parameters[1],
        converged: fit.converged,
        iterations: fit.iterations,
        data_jacobian_rank: fit.rank,
        condition_number: fit.condition_number,
        repriced_quotes: fit.evaluation.model_prices,
        standardized_residuals: fit.evaluation.residuals,
        quote_sensitivities_doas_dy,
        quote_sensitivities_dvol_dy,
        pde_solves: pde_solves.get(),
    })
}

struct JointFitSettings {
    bounds: [(f64, f64); 2],
    prior: [f64; 2],
    prior_weight: f64,
    max_iterations: usize,
    tolerance: f64,
}

struct JointFit {
    parameters: [f64; 2],
    evaluation: JointEvaluation,
    jacobian: Vec<[f64; 2]>,
    iterations: usize,
    converged: bool,
    rank: usize,
    condition_number: f64,
}

// Sort scalar contributions, not observations: reports retain caller order,
// while every reduction and therefore every solver decision is order invariant.
fn ordered_sum(values: impl Iterator<Item = f64>) -> f64 {
    bond_halt_queue_panel::stable_sum(values).unwrap_or(f64::NAN)
}

/// Ordered robust loss used by every joint calibration evaluator.  Keeping the
/// tail expression in one place is important: IRLS may use a saturated score,
/// but acceptance must compare the actual Huber objective rather than its
/// quadratic surrogate.
pub(crate) fn huber_loss(residual: f64, delta: f64) -> f64 {
    if residual.abs() <= delta {
        0.5 * residual * residual
    } else {
        delta * (residual.abs() - 0.5 * delta)
    }
}

pub(crate) fn prior_loss(value: f64, center: f64, precision: f64, scale: f64) -> f64 {
    0.5 * precision * ((value - center) / scale).powi(2)
}

/// Commutative branch ordering.  A row may have several requested lanes and
/// the order in which the engine returns them must not decide the diagnostic.
pub(crate) fn merge_delivery_status(
    left: DeliveryDerivativeStatus,
    right: DeliveryDerivativeStatus,
) -> DeliveryDerivativeStatus {
    fn rank(status: DeliveryDerivativeStatus) -> u8 {
        match status {
            DeliveryDerivativeStatus::SmoothBranch => 0,
            DeliveryDerivativeStatus::InterpolationKnot => 1,
            DeliveryDerivativeStatus::ExerciseTie => 2,
            DeliveryDerivativeStatus::ParameterBoundary => 3,
            DeliveryDerivativeStatus::NumericalDomainBoundary => 4,
        }
    }
    if rank(right) > rank(left) {
        right
    } else {
        left
    }
}

fn joint_evaluation(
    model_prices: Vec<f64>,
    residuals: Vec<f64>,
    base_weights: &[f64],
    huber: Option<f64>,
    jacobian: Option<Vec<[f64; 2]>>,
) -> Result<JointEvaluation, CbPricingError> {
    let mut weights = Vec::with_capacity(residuals.len());
    let mut curvature_weights = Vec::with_capacity(residuals.len());
    let weighted_objective = ordered_sum(residuals.iter().zip(base_weights).map(|(&r, &w)| {
        let outside = huber.is_some_and(|d| r.abs() > d);
        weights.push(if outside {
            w * huber.unwrap_or(0.0) / r.abs()
        } else {
            w
        });
        // At the Huber kink use the saturated-side curvature (zero): the
        // ordinary two-sided IFT derivative is not defined there.
        let kink = huber.is_some_and(|d| (r.abs() - d).abs() <= 1e-11);
        curvature_weights.push(if outside || kink { 0.0 } else { w });
        w * huber_loss(r, huber.unwrap_or(f64::INFINITY))
    }));
    if !weighted_objective.is_finite()
        || model_prices
            .iter()
            .chain(&residuals)
            .chain(&weights)
            .any(|v| !v.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(JointEvaluation {
        jacobian,
        model_prices,
        residuals,
        weights,
        curvature_weights,
        weighted_objective,
    })
}

fn joint_jacobian(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    p: [f64; 2],
    evaluation: &JointEvaluation,
    settings: &JointFitSettings,
) -> Result<Vec<[f64; 2]>, CbPricingError> {
    if let Some(jacobian) = &evaluation.jacobian {
        return Ok(jacobian.clone());
    }
    let mut jacobian = vec![[0.0; 2]; evaluation.residuals.len()];
    for k in 0..2 {
        let step = 1e-5 * (1.0 + p[k].abs());
        let mut up = p;
        let mut down = p;
        up[k] = (p[k] + step).min(settings.bounds[k].1);
        down[k] = (p[k] - step).max(settings.bounds[k].0);
        let high = evaluate(up)?;
        let low = evaluate(down)?;
        for (i, row) in jacobian.iter_mut().enumerate() {
            row[k] = (high.residuals[i] - low.residuals[i]) / (up[k] - down[k]);
        }
    }
    if jacobian.iter().flatten().any(|v| !v.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(jacobian)
}

/// Weighted Q-by-2 QR followed by a scaled 2-by-2 SVD. The small singular
/// value comes from det(R)/sigma_max, avoiding subtraction of Gram eigenvalues.
fn jacobian_spectrum(jacobian: &[[f64; 2]], weights: &[f64]) -> (usize, f64) {
    let mut rows = jacobian
        .iter()
        .zip(weights)
        .map(|(r, w)| [r[0] * w.sqrt(), r[1] * w.sqrt()])
        .collect::<Vec<_>>();
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let scale = rows.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return (0, f64::INFINITY);
    }
    let (mut a, mut b, mut c) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in rows {
        let x = row[0] / scale;
        let y = row[1] / scale;
        let norm = a.hypot(x);
        let (cos, sin) = if norm > 0.0 {
            (a / norm, x / norm)
        } else {
            (1.0, 0.0)
        };
        let tail = -sin * b + cos * y;
        b = cos * b + sin * y;
        a = norm;
        c = c.hypot(tail);
    }
    let trace = a * a + b * b + c * c;
    let largest = (0.5 * (trace + (a * a + b * b - c * c).hypot(2.0 * b * c))).sqrt();
    let smallest = if largest > 0.0 {
        (a * c).abs() / largest
    } else {
        0.0
    };
    let rank = usize::from(largest > 0.0) + usize::from(smallest > 1e-7 * largest);
    let condition = if rank == 2 && smallest > 1e-14 * largest {
        largest / smallest
    } else {
        f64::INFINITY
    };
    (rank, condition)
}

fn underidentified(rank: usize) -> CbPricingError {
    CbPricingError::InvalidRequest(format!(
        "underidentified joint calibration: data_jacobian_rank={rank}; require independent observations (e.g. CB + OAS) or a positive panel prior_weight"
    ))
}

fn joint_normal(
    e: &JointEvaluation,
    j: &[[f64; 2]],
    p: [f64; 2],
    s: &JointFitSettings,
) -> ([f64; 3], [f64; 2]) {
    let (a, b, c, g0, g1) = assemble_normal_equations(j, &e.weights, &e.residuals);
    (
        [a + s.prior_weight, b, c + s.prior_weight],
        [
            g0 + s.prior_weight * (p[0] - s.prior[0]),
            g1 + s.prior_weight * (p[1] - s.prior[1]),
        ],
    )
}

fn bound_active(p: [f64; 2], g: [f64; 2], s: &JointFitSettings) -> [bool; 2] {
    std::array::from_fn(|k| {
        (p[k] <= s.bounds[k].0 + 1e-10 && g[k] >= 0.0)
            || (p[k] >= s.bounds[k].1 - 1e-10 && g[k] <= 0.0)
    })
}

fn solve_two(h: [f64; 3], rhs: [f64; 2], active: [bool; 2]) -> Option<[f64; 2]> {
    let [a, b, c] = h;
    let result = match active {
        [true, true] => [0.0, 0.0],
        [true, false] if c > 0.0 => [0.0, rhs[1] / c],
        [false, true] if a > 0.0 => [rhs[0] / a, 0.0],
        [false, false] => {
            let det = a * c - b * b;
            if a <= 0.0 || c <= 0.0 || det <= 0.0 {
                return None;
            }
            [
                (c * rhs[0] - b * rhs[1]) / det,
                (a * rhs[1] - b * rhs[0]) / det,
            ]
        }
        _ => return None,
    };
    result.iter().all(|v| v.is_finite()).then_some(result)
}

fn solve_joint_lm(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    initial: [f64; 2],
    settings: &JointFitSettings,
) -> Result<JointFit, CbPricingError> {
    let clamp = |p: [f64; 2]| {
        // Materialize both coordinates: the pinned LLVM 23 release optimizer
        // otherwise loses a lane across the residual/Jacobian call sequence.
        std::hint::black_box(std::array::from_fn(|k| {
            p[k].clamp(settings.bounds[k].0, settings.bounds[k].1)
        }))
    };
    let objective = |e: &JointEvaluation, p: [f64; 2]| {
        e.weighted_objective
            + 0.5
                * settings.prior_weight
                * ((p[0] - settings.prior[0]).powi(2) + (p[1] - settings.prior[1]).powi(2))
    };
    let mut p = clamp(initial);
    let mut evaluation = evaluate(p)?;
    let mut damping = 1e-3;
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..settings.max_iterations {
        let jacobian = joint_jacobian(evaluate, p, &evaluation, settings)?;
        let (rank, _) = jacobian_spectrum(&jacobian, &evaluation.weights);
        if rank < 2 && settings.prior_weight == 0.0 {
            return Err(underidentified(rank));
        }
        let (h, g) = joint_normal(&evaluation, &jacobian, p, settings);
        let active = bound_active(p, g, settings);
        let gradient = (0..2)
            .map(|k| {
                if active[k] {
                    0.0
                } else {
                    g[k].abs() / h[2 * k].sqrt().max(1e-12)
                }
            })
            .fold(0.0, f64::max);
        if gradient <= settings.tolerance {
            converged = true;
            break;
        }
        // Huber's saturated score has zero local curvature. IRLS weights
        // overstate that curvature and can stall when opposite outliers cancel.
        let (a, b, c, _, _) = assemble_normal_equations(
            &jacobian,
            &evaluation.curvature_weights,
            &evaluation.residuals,
        );
        let curvature = [a + settings.prior_weight, b, c + settings.prior_weight];
        let damped = [
            curvature[0] + damping * h[0].max(1e-6),
            curvature[1],
            curvature[2] + damping * h[2].max(1e-6),
        ];
        iterations = iteration + 1;
        if let Some(step) = solve_two(damped, [-g[0], -g[1]], active) {
            let trial_p = clamp([p[0] + step[0], p[1] + step[1]]);
            if let Ok(trial) = evaluate(trial_p) {
                let trial_objective = objective(&trial, trial_p);
                let current_objective = objective(&evaluation, p);
                let improves = if trial_objective == current_objective {
                    // A final Newton correction can improve stationarity even
                    // when the objective decrease is below one floating ULP.
                    let trial_j = joint_jacobian(evaluate, trial_p, &trial, settings)?;
                    let (trial_h, trial_g) = joint_normal(&trial, &trial_j, trial_p, settings);
                    let trial_active = bound_active(trial_p, trial_g, settings);
                    (0..2)
                        .map(|k| {
                            if trial_active[k] {
                                0.0
                            } else {
                                trial_g[k].abs() / trial_h[2 * k].sqrt().max(1e-12)
                            }
                        })
                        .fold(0.0, f64::max)
                        < gradient
                } else {
                    trial_objective < current_objective
                };
                if improves {
                    p = trial_p;
                    evaluation = trial;
                    damping = (damping * 0.2).max(1e-12);
                    continue;
                }
            }
        }
        damping *= 5.0;
        if damping > 1e12 {
            break;
        }
    }
    // Never return residuals from a different parameter pair or frozen anchor.
    let evaluation = evaluate(p)?;
    let jacobian = joint_jacobian(evaluate, p, &evaluation, settings)?;
    let (rank, condition_number) = jacobian_spectrum(&jacobian, &evaluation.weights);
    if rank < 2 && settings.prior_weight == 0.0 {
        return Err(underidentified(rank));
    }
    let (h, g) = joint_normal(&evaluation, &jacobian, p, settings);
    let active = bound_active(p, g, settings);
    converged |=
        (0..2).all(|k| active[k] || g[k].abs() <= settings.tolerance * h[2 * k].sqrt().max(1e-12));
    Ok(JointFit {
        parameters: p,
        evaluation,
        jacobian,
        iterations,
        converged,
        rank,
        condition_number,
    })
}

fn joint_quote_sensitivities(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    fit: &JointFit,
    settings: &JointFitSettings,
    mode: CbCalibrationHessian,
    quote_scales_inverse: &[f64],
) -> Result<[Vec<f64>; 2], CbPricingError> {
    let p = fit.parameters;
    let e = &fit.evaluation;
    let j = &fit.jacobian;
    // Use the constrained branch at a bound, including zero-gradient fits.
    let active = std::array::from_fn(|k| {
        p[k] <= settings.bounds[k].0 + 1e-10 || p[k] >= settings.bounds[k].1 - 1e-10
    });
    let (a, b, c, _, _) = assemble_normal_equations(j, &e.curvature_weights, &e.residuals);
    let mut h = [a + settings.prior_weight, b, c + settings.prior_weight];
    if mode == CbCalibrationHessian::FiniteDifference
        && e.residuals
            .iter()
            .any(|r| r.abs() > settings.tolerance.max(1e-7))
    {
        let mut columns = [[0.0; 2]; 2];
        for k in 0..2 {
            if active[k] {
                continue;
            }
            let step = 1e-4 * (1.0 + p[k].abs());
            let mut up = p;
            let mut down = p;
            up[k] = (p[k] + step).min(settings.bounds[k].1);
            down[k] = (p[k] - step).max(settings.bounds[k].0);
            let high = evaluate(up)?;
            let low = evaluate(down)?;
            let high_j = joint_jacobian(evaluate, up, &high, settings)?;
            let low_j = joint_jacobian(evaluate, down, &low, settings)?;
            for i in 0..2 {
                // Differentiate the smooth residual Jacobian, not the Huber
                // gradient: its stencil may cross a different loss regime.
                columns[k][i] = ordered_sum((0..j.len()).map(|row| {
                    e.weights[row] * e.residuals[row] * (high_j[row][i] - low_j[row][i])
                        / (up[k] - down[k])
                }));
            }
        }
        if !active[0] {
            h[0] += columns[0][0];
        }
        if !active[1] {
            h[2] += columns[1][1];
        }
        if !active[0] && !active[1] {
            h[1] += 0.5 * (columns[0][1] + columns[1][0]);
        }
    }
    let mut result = [Vec::with_capacity(j.len()), Vec::with_capacity(j.len())];
    for (i, row) in j.iter().enumerate() {
        let w = e.curvature_weights[i] * quote_scales_inverse[i];
        let sensitivity = solve_two(h, [w * row[0], w * row[1]], active).ok_or_else(|| {
            CbPricingError::Solver("singular calibration sensitivity Hessian".into())
        })?;
        result[0].push(sensitivity[0]);
        result[1].push(sensitivity[1]);
    }
    Ok(result)
}

pub fn model_quote_value(
    contract: &ResolvedConvertibleBond,
    dirty_model_price: f64,
    convention: QuoteConvention,
) -> f64 {
    let dirty_100 = dirty_model_price * 100.0 / contract.spec.spec.face_per_unit;
    match convention {
        QuoteConvention::DirtyPrice => dirty_100,
        QuoteConvention::CleanPrice => dirty_100 - accrued_interest_per_100(contract),
        // The price-only interface cannot infer OAS. Yield needs only scheduled cashflows.
        QuoteConvention::Oas => f64::NAN,
        QuoteConvention::Yield => {
            let flows: Vec<_> = contract
                .event_book
                .events
                .iter()
                .filter(|e| {
                    e.date > contract.valuation_date
                        && matches!(
                            e.kind,
                            crate::events::EventKind::Coupon | crate::events::EventKind::Redemption
                        )
                })
                .map(|e| {
                    (
                        (e.date - contract.valuation_date) as f64 / 365.0,
                        e.cash_amount,
                    )
                })
                .collect();
            if dirty_model_price <= 0.0 || !dirty_model_price.is_finite() || flows.is_empty() {
                return f64::NAN;
            }
            let pv = |log_gross: f64| {
                flows
                    .iter()
                    .map(|(t, c)| c * (-log_gross * t).exp())
                    .sum::<f64>()
            };
            let (mut low, mut high) = (-700.0, 700.0);
            if pv(low) < dirty_model_price || pv(high) > dirty_model_price {
                return f64::NAN;
            }
            for _ in 0..160 {
                let mid = 0.5 * (low + high);
                if pv(mid) > dirty_model_price {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            (0.5_f64 * (low + high)).exp_m1()
        }
    }
}

fn quote_price_slope(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    price: f64,
    convention: QuoteConvention,
) -> Result<f64, CbPricingError> {
    let slope = if convention == QuoteConvention::Yield {
        let bump = (price.abs() * 1e-6).max(1e-6).min(price * 0.25);
        (model_quote_value_with_market(contract, market, price + bump, convention)?
            - model_quote_value_with_market(contract, market, price - bump, convention)?)
            / (2.0 * bump)
    } else {
        100.0 / contract.spec.spec.face_per_unit
    };
    if !slope.is_finite() || slope == 0.0 {
        return Err(CbPricingError::Solver("singular quote-price slope".into()));
    }
    Ok(slope)
}

/// Convert a model dirty value to a market quote convention.  Yield quotes
/// use the analytics' annual effective pre-tax contractual cashflow YTM.
pub fn model_quote_value_with_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_model_price: f64,
    convention: QuoteConvention,
) -> Result<f64, CbPricingError> {
    let dirty_100 = dirty_model_price * 100.0 / contract.spec.spec.face_per_unit;
    match convention {
        QuoteConvention::DirtyPrice => Ok(dirty_100),
        QuoteConvention::CleanPrice => Ok(dirty_100 - accrued_interest_per_100(contract)),
        QuoteConvention::Yield => {
            crate::analytics::bond_yield_analytics(contract, market, dirty_100, None)?
                .ytm_pre_tax
                .ok_or_else(|| {
                    CbPricingError::Solver("pre-tax YTM is undefined for dirty model price".into())
                })
        }
        QuoteConvention::Oas => Err(CbPricingError::UnsupportedClause(
            "direct OAS quote conversion requires implied_oas or implied_volatility".into(),
        )),
    }
}

fn validate_quote(
    quote: &CalibrationQuote,
    objective: &CbCalibrationObjective,
) -> Result<(), CbPricingError> {
    validate_quote_internal(quote, objective, true)
}

fn validate_joint_quote(
    quote: &CalibrationQuote,
    objective: &CbCalibrationObjective,
) -> Result<(), CbPricingError> {
    validate_quote_internal(quote, objective, false)
}

fn validate_quote_internal(
    quote: &CalibrationQuote,
    objective: &CbCalibrationObjective,
    require_convention_match: bool,
) -> Result<(), CbPricingError> {
    if !quote.target.is_finite()
        || !quote.weight.is_finite()
        || quote.weight <= 0.0
        || (objective.exclude_stale && quote.stale)
        || (objective.exclude_limit_hit && quote.limit_hit)
    {
        return Err(CbPricingError::InvalidRequest(
            "quote is invalid or excluded by calibration quality policy".into(),
        ));
    }
    if require_convention_match && quote.convention != objective.convention {
        return Err(CbPricingError::InvalidRequest(
            "quote convention does not match calibration objective".into(),
        ));
    }
    if quote.bid.is_some_and(|bid| !bid.is_finite())
        || quote.ask.is_some_and(|ask| !ask.is_finite())
    {
        return Err(CbPricingError::InvalidRequest(
            "bid/ask bounds must be finite when supplied".into(),
        ));
    }
    if let (Some(bid), Some(ask)) = (quote.bid, quote.ask)
        && (!bid.is_finite()
            || !ask.is_finite()
            || bid > ask
            || quote.target < bid
            || quote.target > ask)
    {
        return Err(CbPricingError::InvalidRequest(
            "bid/ask bounds are invalid for calibration quote".into(),
        ));
    }
    if (quote.bid.is_some() ^ quote.ask.is_some())
        && (quote.bid.is_some_and(|bid| quote.target < bid)
            || quote.ask.is_some_and(|ask| quote.target > ask))
    {
        return Err(CbPricingError::InvalidRequest(
            "target lies outside the supplied one-sided quote bound".into(),
        ));
    }
    Ok(())
}

fn assemble_normal_equations(
    jacobian: &[[f64; 2]],
    weights: &[f64],
    residuals: &[f64],
) -> (f64, f64, f64, f64, f64) {
    let sum =
        |column: usize| {
            ordered_sum(jacobian.iter().zip(weights).zip(residuals).map(
                |((row, w), r)| match column {
                    0 => w * row[0] * row[0],
                    1 => w * row[0] * row[1],
                    2 => w * row[1] * row[1],
                    3 => w * row[0] * r,
                    _ => w * row[1] * r,
                },
            ))
        };
    (sum(0), sum(1), sum(2), sum(3), sum(4))
}

fn robust_weighted_residual(
    residual: f64,
    quote: &CalibrationQuote,
    objective: &CbCalibrationObjective,
) -> f64 {
    let spread_weight = if objective.bid_ask_weighting {
        match (quote.bid, quote.ask) {
            (Some(bid), Some(ask)) if ask > bid => 1.0 / (ask - bid).powi(2),
            _ => 1.0,
        }
    } else {
        1.0
    };
    let loss = match objective.robust_loss {
        RobustLoss::Quadratic => residual,
        RobustLoss::Huber => residual.clamp(-1.0, 1.0),
    };
    quote.weight * spread_weight * loss
}

pub fn apply_oas_shift(
    market: &ConvertibleMarketSnapshot,
    oas: f64,
    mode: OasShiftMode,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    match mode {
        OasShiftMode::ParallelRatesAndCredit => {
            for (time, discount) in bumped
                .discount_curve
                .times
                .iter()
                .copied()
                .zip(bumped.discount_curve.discounts.iter_mut())
            {
                *discount *= (-oas * time).exp();
            }
        }
        OasShiftMode::CreditOnly => {
            if let Some(curve) = &mut bumped.credit_curve {
                for rate in &mut curve.hazard_rates {
                    *rate = (*rate + oas).max(0.0);
                }
            } else {
                bumped.credit_curve = Some(SurvivalProbabilityCurve::new(
                    bumped.valuation_date,
                    vec![1.0],
                    vec![oas.max(0.0)],
                ));
            }
        }
    }
    bumped
}

fn calibration_base_volatility(market: &ConvertibleMarketSnapshot) -> Result<f64, CbPricingError> {
    market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })
}

fn bump_volatility(
    market: &ConvertibleMarketSnapshot,
    volatility: f64,
) -> Result<ConvertibleMarketSnapshot, CbPricingError> {
    Ok(market.with_parallel_vol_shift(volatility - calibration_base_volatility(market)?)?)
}

fn solve_bracketed_1d_calibration<F>(
    objective: &mut F,
    lower_bound: f64,
    upper_bound: f64,
    non_finite_message: &str,
) -> Result<(f64, f64, f64), CbPricingError>
where
    F: FnMut(f64) -> f64,
{
    let mut lower_bound = lower_bound;
    let mut upper_bound = upper_bound;
    let mut low = objective(lower_bound);
    let mut high = objective(upper_bound);
    if !low.is_finite() || !high.is_finite() {
        return Err(CbPricingError::Solver(non_finite_message.into()));
    }
    if low * high > 0.0 {
        // Credit/volatility directions need not be globally monotone. Search
        // ordered interior knots and retain the tightest sign-changing pair.
        let mut knots = vec![
            -0.25, -0.10, -0.05, -0.02, 0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35,
        ];
        knots.extend(
            [0.05, 0.15, 0.3, 0.5, 0.7, 0.85]
                .map(|fraction| lower_bound + fraction * (upper_bound - lower_bound)),
        );
        knots.retain(|x| *x > lower_bound && *x < upper_bound);
        knots.push(upper_bound);
        knots.sort_by(f64::total_cmp);
        knots.dedup();
        let mut previous = (lower_bound, low);
        let mut bracket = None;
        for x in knots {
            let y = if x == upper_bound { high } else { objective(x) };
            if !y.is_finite() {
                return Err(CbPricingError::Solver(non_finite_message.into()));
            }
            if y == 0.0 {
                return Ok((x, y, y));
            }
            if previous.1.signum() != y.signum()
                && bracket.is_none_or(|(a, b, _, _)| x - previous.0 < b - a)
            {
                bracket = Some((previous.0, x, previous.1, y));
            }
            previous = (x, y);
        }
        (lower_bound, upper_bound, low, high) = bracket.ok_or_else(|| {
            CbPricingError::Solver("target quote lies outside calibration bracket".into())
        })?;
    }
    let parameter = brent_solve(objective, lower_bound, upper_bound, 1e-10, 200)
        .map_err(|error| CbPricingError::Solver(error.to_string()))?;
    Ok((parameter, low, high))
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvIftJointCalibrationConfig {
    pub afv_config: AfvPdeConfig,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub initial_damping: f64,
    pub min_volatility: f64,
    pub max_volatility: f64,
    pub min_hazard_shift: f64,
    pub max_hazard_shift: f64,
}

impl Default for AfvIftJointCalibrationConfig {
    fn default() -> Self {
        Self {
            afv_config: AfvPdeConfig::default(),
            max_iterations: 25,
            tolerance: 1e-6,
            initial_damping: 1e-6,
            min_volatility: 0.02,
            max_volatility: 2.50,
            min_hazard_shift: -0.05,
            max_hazard_shift: 0.50,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvIftJointCalibrationReport {
    pub implied_volatility: f64,
    pub hazard_spread_shift: f64,
    pub calibrated_market: ConvertibleMarketSnapshot,
    pub ift_report: AfvPdeIftGreeksReport,
    pub price_residual: f64,
    pub bond_floor_residual: f64,
    pub iterations: usize,
    pub pde_solves: usize,
    pub converged: bool,
}

/// Joint LM fit of implied volatility and credit hazard shift using single-pass IFT PDE sensitivities.
pub fn calibrate_afv_joint_vol_hazard_with_ift(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    target_dirty_price: f64,
    target_bond_floor: f64,
    config: &AfvIftJointCalibrationConfig,
) -> Result<AfvIftJointCalibrationReport, CbPricingError> {
    if [
        target_dirty_price,
        target_bond_floor,
        config.tolerance,
        config.initial_damping,
        config.min_volatility,
        config.max_volatility,
        config.min_hazard_shift,
        config.max_hazard_shift,
    ]
    .iter()
    .any(|x| !x.is_finite())
        || target_dirty_price <= 0.0
        || target_bond_floor <= 0.0
        || target_dirty_price < target_bond_floor - 1e-8
        || config.max_iterations == 0
        || config.tolerance <= 0.0
        || config.initial_damping <= 0.0
        || config.min_volatility <= 0.0
        || config.min_volatility >= config.max_volatility
        || config.min_hazard_shift >= config.max_hazard_shift
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid AFV IFT joint calibration inputs".into(),
        ));
    }
    market.validate().map_err(CbPricingError::Market)?;
    let base_vol = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::InvalidRequest(
                "AFV IFT calibration requires an equity volatility surface".into(),
            )
        })?
        .flat_volatility;
    let min_hazard = market.credit_curve.as_ref().map_or(0.0, |c| {
        c.hazard_rates.iter().copied().fold(f64::INFINITY, f64::min)
    });
    // Unit hazard tangents are valid on this unclipped, upward-admissible domain.
    let min_hazard_shift = config.min_hazard_shift.max(-min_hazard);
    if min_hazard_shift >= config.max_hazard_shift {
        return Err(CbPricingError::InvalidRequest(
            "empty unclipped hazard shift interval".into(),
        ));
    }
    let candidate_market = |vol, hazard| {
        bump_volatility(
            &apply_oas_shift(market, hazard, OasShiftMode::CreditOnly),
            vol,
        )
    };
    let evaluate = |candidate: &ConvertibleMarketSnapshot| -> Result<_, CbPricingError> {
        let diagnostics = DiagnosticsRequest {
            include_convergence: false,
            ..Default::default()
        };
        price_afv_pde_with_ift_from_origin(
            contract,
            candidate,
            market,
            &config.afv_config,
            &diagnostics,
        )
    };
    let residuals = |ift: &AfvPdeIftGreeksReport| {
        [
            ift.pde_result.total_price - target_dirty_price,
            ift.pde_result.bond_floor - target_bond_floor,
        ]
    };
    let converged = |r: [f64; 2]| r[0].abs().max(r[1].abs()) <= config.tolerance;
    let mut vol = base_vol.clamp(config.min_volatility, config.max_volatility);
    let mut hazard = 0.0_f64.clamp(min_hazard_shift, config.max_hazard_shift);
    let mut calibrated_market = candidate_market(vol, hazard)?;
    let (mut current_ift, mut current_bond_vega, mut pde_solves) = evaluate(&calibrated_market)?;
    let mut r = residuals(&current_ift);
    let mut iterations = 0;
    let mut damping = config.initial_damping;
    let mut last_step = if converged(r) { 0.0 } else { f64::INFINITY };
    for iteration in 0..config.max_iterations {
        let jacobian = [
            [current_ift.vega, current_ift.omicron_credit],
            [current_bond_vega, current_ift.bond_floor_omicron],
        ];
        let (rank, condition) = jacobian_spectrum(&jacobian, &[1.0; 2]);
        if rank < 2 || !condition.is_finite() || condition > 1e7 {
            return Err(underidentified(rank));
        }
        if converged(r) && last_step <= config.tolerance {
            break;
        }
        iterations = iteration + 1;
        let jacobian = [
            [current_ift.vega, current_ift.omicron_credit],
            [current_bond_vega, current_ift.bond_floor_omicron],
        ];
        let (a00, a01, a11, g0, g1) = assemble_normal_equations(&jacobian, &[1.0; 2], &r);
        let d00 = a00 + damping * a00.max(1e-6);
        let d11 = a11 + damping * a11.max(1e-6);
        let determinant = d00 * d11 - a01 * a01;
        if !determinant.is_finite() || determinant.abs() <= 1e-24 {
            damping *= 5.0;
            continue;
        }
        let dv = (-g0 * d11 + a01 * g1) / determinant;
        let dh = (a01 * g0 - d00 * g1) / determinant;
        if !dv.is_finite() || !dh.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        let trial_vol = (vol + dv).clamp(config.min_volatility, config.max_volatility);
        let trial_hazard = (hazard + dh).clamp(min_hazard_shift, config.max_hazard_shift);
        let trial_market = candidate_market(trial_vol, trial_hazard)?;
        let (trial, trial_bond_vega, trial_solves) = evaluate(&trial_market)?;
        pde_solves += trial_solves;
        let trial_r = residuals(&trial);
        if trial_r[0].hypot(trial_r[1]) < r[0].hypot(r[1]) {
            last_step = (trial_vol - vol).abs().max((trial_hazard - hazard).abs());
            vol = trial_vol;
            hazard = trial_hazard;
            calibrated_market = trial_market;
            current_ift = trial;
            current_bond_vega = trial_bond_vega;
            r = trial_r;
            damping = (damping * 0.1).max(1e-12);
        } else {
            damping *= 5.0;
        }
    }
    let (rank, condition) = jacobian_spectrum(
        &[
            [current_ift.vega, current_ift.omicron_credit],
            [current_bond_vega, current_ift.bond_floor_omicron],
        ],
        &[1.0; 2],
    );
    if rank < 2 || !condition.is_finite() || condition > 1e7 {
        return Err(underidentified(rank));
    }
    Ok(AfvIftJointCalibrationReport {
        implied_volatility: vol,
        hazard_spread_shift: hazard,
        calibrated_market,
        ift_report: current_ift,
        price_residual: r[0],
        bond_floor_residual: r[1],
        iterations,
        pde_solves,
        converged: converged(r),
    })
}

impl CbCalibrator {
    /// A scalar quote inversion using the same explicit delivery policy at
    /// every candidate. Legacy lag-bearing calibration routes remain rejected.
    #[allow(clippy::too_many_arguments)]
    pub fn implied_volatility_with_conversion_delivery(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        jumps: Option<crate::pide::CcbJumpModel>,
        config: &crate::pide::JumpAfvPideConfig,
        policy: &crate::pide::ConversionDeliveryPolicy,
        quote: &CalibrationQuote,
        objective: &CbCalibrationObjective,
    ) -> Result<CalibrationResult, CbPricingError> {
        validate_joint_quote(quote, objective)?;
        let mut config = *config;
        config.risk.include_greeks = false;
        config.diagnostics.include_convergence = false;
        let evaluate = |vol| {
            let candidate = bump_volatility(market, vol)?;
            let price = crate::pide::price_cb_with_conversion_delivery_policy(
                contract, &candidate, jumps, &config, policy,
            )?
            .model_price;
            let value =
                model_quote_value_with_market(contract, &candidate, price, quote.convention)?;
            Ok::<_, CbPricingError>((price, value - quote.target))
        };
        let (mut lo, mut hi) = (1e-4, 3.0);
        let (_, mut flo) = evaluate(lo)?;
        let (_, fhi) = evaluate(hi)?;
        if flo * fhi > 0.0 || (flo - fhi).abs() < 1e-10 {
            return Err(CbPricingError::Solver(
                "delivery volatility quote is unbracketed or unidentifiable".into(),
            ));
        }
        let mut vol = (lo + hi) * 0.5;
        let mut result = evaluate(vol)?;
        for _ in 0..100 {
            vol = (lo + hi) * 0.5;
            result = evaluate(vol)?;
            if result.1.abs() <= 1e-9 {
                break;
            }
            if flo.signum() == result.1.signum() {
                lo = vol;
                flo = result.1;
            } else {
                hi = vol;
            }
        }
        let bump = (vol * 1e-4).max(1e-6);
        let derivative = (evaluate(vol + bump)?.1 - evaluate((vol - bump).max(1e-8))?.1)
            / (vol + bump - (vol - bump).max(1e-8));
        if result.1.abs() > 1e-8 || !derivative.is_finite() || derivative.abs() < 1e-10 {
            return Err(CbPricingError::Solver(
                "delivery volatility calibration is unconverged or singular".into(),
            ));
        }
        checked_scalar_result(
            CalibrationResult {
                parameter: vol,
                model_price: result.0,
                residual: result.1,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: 1,
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: vec![result.1],
                    message: "explicit conversion-delivery policy; scalar quote inversion".into(),
                },
            },
            objective.robust_loss,
        )
    }
}

use crate::pide::{
    CcbJumpModel, JumpAfvPideConfig, JumpRiskParameter, PreparedJumpGeometry,
    price_prepared_jump_core,
};

/// Physical coordinates: flat volatility/recovery and jump-law levels; rate,
/// borrow and hazard coordinates are additive annual shifts of the row market.
#[derive(Clone, Copy, Debug)]
pub struct JumpOasReference {
    pub model: CcbJumpModel,
    pub shift_mode: OasShiftMode,
    pub bracket: (f64, f64),
}

#[derive(Clone, Debug)]
pub struct JumpAfvCalibrationConfig {
    pub initial_model: CcbJumpModel,
    pub parameters: Vec<JumpRiskParameter>,
    pub initial_values: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub scales: Vec<f64>,
    pub prior_center: Vec<f64>,
    /// Diagonal precision in scaled physical coordinates; never adds data rank.
    pub prior_precision: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub objective_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
    pub pide: JumpAfvPideConfig,
    pub validate_refinement: bool,
    pub oas_reference: Option<JumpOasReference>,
}
impl Default for JumpAfvCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_model: CcbJumpModel::Merton {
                lambda: 0.1,
                mu_j: -0.1,
                sigma_j: 0.2,
            },
            parameters: vec![JumpRiskParameter::JumpIntensity],
            initial_values: vec![0.1],
            bounds: vec![(0.0, 2.0)],
            scales: vec![1.0],
            prior_center: vec![0.1],
            prior_precision: vec![0.0],
            huber_delta: None,
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            objective_tolerance: 1e-12,
            rank_tolerance: 1e-8,
            initial_damping: 1e-3,
            pide: JumpAfvPideConfig::default(),
            validate_refinement: false,
            oas_reference: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpCalibrationTermination {
    ProjectedGradient,
    IterationLimit,
    NoDescent,
}
#[derive(Clone, Debug)]
pub struct JumpAfvCalibrationReport {
    pub fitted_model: CcbJumpModel,
    pub parameters: Vec<JumpRiskParameter>,
    pub physical_values: Vec<f64>,
    pub repriced_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    pub cash_components: Vec<f64>,
    /// Native quote and cash derivatives, in caller row/parameter order.
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    /// Adaptive public-map validation is separate from the prepared fit objective.
    pub adaptive_validation_prices: Vec<f64>,
    pub data_jacobian_rank: usize,
    pub condition_number: f64,
    pub active_bounds: Vec<bool>,
    pub prior_used: bool,
    pub active_set_kink: bool,
    pub termination: JumpCalibrationTermination,
    pub converged: bool,
    pub iterations: usize,
    pub weighted_objective: f64,
    pub primal_solves: usize,
    pub validation_solves: usize,
    pub refinement_price_changes: Vec<f64>,
}
fn jump_fit_invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

fn jump_fit_market(
    model: CcbJumpModel,
    market: &ConvertibleMarketSnapshot,
    parameters: &[JumpRiskParameter],
    values: &[f64],
) -> Result<(CcbJumpModel, ConvertibleMarketSnapshot), CbPricingError> {
    let mut model = model;
    let mut market = market.clone();
    for (&p, &x) in parameters.iter().zip(values) {
        match p {
            JumpRiskParameter::FlatVolatility => {
                market
                    .equity_surface
                    .as_mut()
                    .ok_or_else(|| jump_fit_invalid("missing calibration volatility"))?
                    .flat_volatility = x
            }
            JumpRiskParameter::ParallelRate => {
                for (&t, d) in market
                    .discount_curve
                    .times
                    .iter()
                    .zip(&mut market.discount_curve.discounts)
                {
                    *d *= (-x * t).exp();
                }
            }
            JumpRiskParameter::DiscountPillar(i) => {
                let t = *market
                    .discount_curve
                    .times
                    .get(i)
                    .ok_or_else(|| jump_fit_invalid("discount pillar out of range"))?;
                market.discount_curve.discounts[i] *= (-x * t).exp();
            }
            JumpRiskParameter::ParallelHazard => {
                if market
                    .credit_curve
                    .as_ref()
                    .is_some_and(|c| c.hazard_rates.iter().any(|h| h + x < 0.0))
                    || (market.credit_curve.is_none() && x < 0.0)
                {
                    return Err(jump_fit_invalid("negative calibration hazard"));
                }
                market = apply_oas_shift(&market, x, OasShiftMode::CreditOnly);
            }
            JumpRiskParameter::HazardPillar(i) => {
                let h = market
                    .credit_curve
                    .as_mut()
                    .and_then(|c| c.hazard_rates.get_mut(i))
                    .ok_or_else(|| jump_fit_invalid("hazard pillar out of range"))?;
                *h += x;
                if *h < 0.0 {
                    return Err(jump_fit_invalid("negative calibration hazard pillar"));
                }
            }
            JumpRiskParameter::ParallelBorrow => {
                if let Some(c) = &mut market.borrow_curve {
                    for y in &mut c.values {
                        *y += x;
                    }
                } else {
                    market.borrow_curve = Some(crate::market::CurveSnapshot {
                        times: vec![1.0],
                        values: vec![x],
                        extrapolation: crate::market::CurveExtrapolation::FlatForward,
                    });
                }
            }
            JumpRiskParameter::Recovery => market.credit_recovery = Some(x),
            JumpRiskParameter::JumpIntensity => match &mut model {
                CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => {
                    *lambda = x
                }
            },
            JumpRiskParameter::MertonMean => match &mut model {
                CcbJumpModel::Merton { mu_j, .. } => *mu_j = x,
                _ => return Err(jump_fit_invalid("Merton coordinate on Kou law")),
            },
            JumpRiskParameter::MertonStdDev => match &mut model {
                CcbJumpModel::Merton { sigma_j, .. } => *sigma_j = x,
                _ => return Err(jump_fit_invalid("Merton coordinate on Kou law")),
            },
            JumpRiskParameter::KouUpProbability => match &mut model {
                CcbJumpModel::Kou { p_up, .. } => *p_up = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
            JumpRiskParameter::KouUpDecay => match &mut model {
                CcbJumpModel::Kou { eta_up, .. } => *eta_up = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
            JumpRiskParameter::KouDownDecay => match &mut model {
                CcbJumpModel::Kou { eta_down, .. } => *eta_down = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
        }
    }
    market.validate_for_pricing()?;
    Ok((model, market))
}

/// Deterministic one-sided Jacobi SVD; never forms the normal matrix.
pub(crate) struct DataSvd {
    singular: Vec<f64>,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
}
impl DataSvd {
    pub(crate) fn new(rows: &[Vec<f64>]) -> Self {
        let n = rows.first().map_or(0, Vec::len);
        let scale = rows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        let mut columns: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                rows.iter()
                    .map(|r| if scale > 0.0 { r[j] / scale } else { 0.0 })
                    .collect()
            })
            .collect();
        let mut right: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| f64::from(i == j)).collect())
            .collect();
        for _ in 0..128 {
            let mut changed = false;
            for p in 0..n {
                for q in p + 1..n {
                    let dot =
                        |a: &[f64], b: &[f64]| ordered_sum(a.iter().zip(b).map(|(x, y)| x * y));
                    let a = dot(&columns[p], &columns[p]);
                    let b = dot(&columns[q], &columns[q]);
                    let c = dot(&columns[p], &columns[q]);
                    if c.abs() <= 8.0 * f64::EPSILON * a.sqrt() * b.sqrt() || c == 0.0 {
                        continue;
                    }
                    let zeta = (b - a) / (2.0 * c);
                    let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                    let t = if zeta == 0.0 { 1.0 } else { t };
                    let cos = 1.0 / t.hypot(1.0);
                    let sin = cos * t;
                    for i in 0..rows.len() {
                        let (x, y) = (columns[p][i], columns[q][i]);
                        columns[p][i] = cos * x - sin * y;
                        columns[q][i] = sin * x + cos * y;
                    }
                    for i in 0..n {
                        let (x, y) = (right[p][i], right[q][i]);
                        right[p][i] = cos * x - sin * y;
                        right[q][i] = sin * x + cos * y;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let norms: Vec<f64> = columns
            .iter()
            .map(|c| {
                let mut c = c.clone();
                c.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
                c.iter().fold(0.0_f64, |a, x| a.hypot(*x))
            })
            .collect();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));
        Self {
            singular: order.iter().map(|&j| norms[j] * scale).collect(),
            left: order
                .iter()
                .map(|&j| {
                    columns[j]
                        .iter()
                        .map(|x| if norms[j] > 0.0 { x / norms[j] } else { 0.0 })
                        .collect()
                })
                .collect(),
            right: order.iter().map(|&j| right[j].clone()).collect(),
        }
    }
    /// Check the computed factors, not merely the Jacobi sweep count.
    pub(crate) fn checked(rows: &[Vec<f64>]) -> Result<Self, CbPricingError> {
        let n = rows.first().map_or(0, Vec::len);
        if rows
            .iter()
            .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
        {
            return Err(delivery_fit_error("nonfinite or ragged SVD input"));
        }
        let mut svd = Self::new(rows);
        // Roundoff-level null columns do not define normalized left vectors.
        // Retain absolute tiny matrices: the threshold is relative to sigma_max.
        let noise = 8.0 * f64::EPSILON * svd.singular.first().copied().unwrap_or(0.0);
        for sigma in &mut svd.singular {
            if *sigma <= noise {
                *sigma = 0.0;
            }
        }
        if svd
            .singular
            .iter()
            .chain(svd.left.iter().flatten())
            .chain(svd.right.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let scale = rows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        let tol = 512.0 * f64::EPSILON * (rows.len() + n).max(1) as f64;
        for j in 0..n {
            for k in 0..n {
                let v = ordered_sum(svd.right[j].iter().zip(&svd.right[k]).map(|(a, b)| a * b));
                if (v - f64::from(j == k)).abs() > tol {
                    return Err(delivery_fit_error("SVD orthogonality failure"));
                }
                if svd.singular[j] > 0.0 && svd.singular[k] > 0.0 {
                    let u = ordered_sum(svd.left[j].iter().zip(&svd.left[k]).map(|(a, b)| a * b));
                    if (u - f64::from(j == k)).abs() > tol {
                        return Err(delivery_fit_error("SVD did not converge"));
                    }
                }
            }
        }
        if scale > 0.0 {
            for (i, row) in rows.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let reconstructed = ordered_sum(
                        (0..n)
                            .map(|k| svd.left[k][i] * (svd.singular[k] / scale) * svd.right[k][j]),
                    );
                    if !reconstructed.is_finite() || (reconstructed - value / scale).abs() > tol {
                        return Err(delivery_fit_error("SVD reconstruction failure"));
                    }
                }
            }
        }
        Ok(svd)
    }
    pub(crate) fn rank(&self, tolerance: f64) -> usize {
        let largest = self.singular.first().copied().unwrap_or(0.0);
        self.singular
            .iter()
            .filter(|s| **s > tolerance * largest && **s > 0.0)
            .count()
    }
    pub(crate) fn singular_values(&self) -> &[f64] {
        &self.singular
    }
    fn condition(&self, tolerance: f64) -> f64 {
        if self.singular.is_empty() || self.rank(tolerance) < self.singular.len() {
            f64::INFINITY
        } else {
            self.singular[0] / self.singular[self.singular.len() - 1]
        }
    }
    pub(crate) fn solve(&self, rhs: &[f64], tolerance: f64) -> Vec<f64> {
        let mut x = vec![0.0; self.singular.len()];
        for j in 0..self.rank(tolerance) {
            let coefficient =
                ordered_sum(self.left[j].iter().zip(rhs).map(|(u, b)| u * b)) / self.singular[j];
            for (i, value) in x.iter_mut().enumerate() {
                *value += self.right[j][i] * coefficient;
            }
        }
        x
    }
}
fn jump_data_rank(rows: &[Vec<f64>], tolerance: f64) -> (usize, f64) {
    let svd = DataSvd::new(rows);
    (svd.rank(tolerance), svd.condition(tolerance))
}
fn jump_linear_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-20 {
            return None;
        }
        a.swap(p, k);
        b.swap(p, k);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (b[i] - (i + 1..n).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

struct JumpFitEvaluation {
    quotes: Vec<f64>,
    residuals: Vec<f64>,
    cash: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    cash_jacobian: Vec<Vec<f64>>,
    data: Vec<Vec<f64>>,
    weights: Vec<f64>,
    objective: f64,
    kink: bool,
}
fn jump_fit_evaluate(
    rows: &[CbPanelObservationRow<'_>],
    config: &JumpAfvCalibrationConfig,
    geometry: &[PreparedJumpGeometry],
    x: &[f64],
    solves: &mut usize,
) -> Result<JumpFitEvaluation, CbPricingError> {
    let mut e = JumpFitEvaluation {
        quotes: vec![],
        residuals: vec![],
        cash: vec![],
        jacobian: vec![],
        cash_jacobian: vec![],
        data: vec![],
        weights: vec![],
        objective: 0.0,
        kink: false,
    };
    let mut losses = Vec::new();
    let mut prices: Vec<crate::pide::PreparedJumpResult> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let (law, market) =
            jump_fit_market(config.initial_model, row.market, &config.parameters, x)?;
        let r = if let Some(j) = rows[..i]
            .iter()
            .position(|old| old.contract == row.contract && old.market == row.market)
        {
            prices[j].clone()
        } else {
            let r = price_prepared_jump_core(
                row.contract,
                &market,
                law,
                &config.pide,
                &config.parameters,
                &geometry[i],
            )?;
            *solves += r.solves;
            r
        };
        prices.push(r.clone());
        let mut q = model_quote_value(row.contract, r.price, row.quote.convention);
        let slope = match row.quote.convention {
            QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                100.0 / row.contract.spec.spec.face_per_unit
            }
            QuoteConvention::Yield => {
                let gross = 1.0 + q;
                let duration = ordered_sum(
                    row.contract
                        .event_book
                        .events
                        .iter()
                        .filter(|e| {
                            e.date > row.contract.valuation_date
                                && matches!(
                                    e.kind,
                                    crate::events::EventKind::Coupon
                                        | crate::events::EventKind::Redemption
                                )
                        })
                        .map(|e| {
                            let t = (e.date - row.contract.valuation_date) as f64 / 365.0;
                            t * e.cash_amount * (-t * gross.ln()).exp()
                        }),
                );
                -gross / duration
            }
            QuoteConvention::Oas => {
                let (value, derivative) = jump_oas_quote(row, config, r.price, solves)?;
                q = value;
                derivative
            }
        };
        if !q.is_finite() || !slope.is_finite() {
            return Err(CbPricingError::Solver("undefined native jump quote".into()));
        }
        let residual = (q - row.quote.target) / row.quote_scale;
        let d = config.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > d {
            d / residual.abs()
        } else {
            1.0
        };
        losses.push(
            row.quote.weight
                * if residual.abs() > d {
                    d * (residual.abs() - 0.5 * d)
                } else {
                    0.5 * residual * residual
                },
        );
        e.quotes.push(q);
        e.residuals.push(residual);
        e.cash.push(r.cash);
        e.kink |= r.kink;
        e.data.push(
            r.jacobian
                .iter()
                .zip(&config.scales)
                .map(|(v, s)| v * slope * s / row.quote_scale * row.quote.weight.sqrt())
                .collect(),
        );
        e.jacobian
            .push(r.jacobian.iter().map(|v| v * slope).collect());
        e.cash_jacobian.push(r.cash_jacobian);
        e.weights.push(robust);
    }
    for j in 0..x.len() {
        losses.push(prior_loss(
            x[j],
            config.prior_center[j],
            config.prior_precision[j],
            config.scales[j],
        ));
    }
    e.objective = ordered_sum(losses.into_iter());
    Ok(e)
}

// OAS is an inverse quote against an explicit, fixed reference law, never
// an alias for the fitted hazard coordinate. Reference inversions are counted.
fn jump_oas_quote(
    row: &CbPanelObservationRow<'_>,
    config: &JumpAfvCalibrationConfig,
    target: f64,
    solves: &mut usize,
) -> Result<(f64, f64), CbPricingError> {
    let reference = config.oas_reference.ok_or_else(|| {
        CbPricingError::UnsupportedClause(
            "native jump OAS quotes require a fixed reference model and shift convention".into(),
        )
    })?;
    let (mut lo, mut hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(jump_fit_invalid("invalid OAS reference bracket"));
    }
    let parameter = match reference.shift_mode {
        OasShiftMode::CreditOnly => JumpRiskParameter::ParallelHazard,
        OasShiftMode::ParallelRatesAndCredit => JumpRiskParameter::ParallelRate,
    };
    let geometry = PreparedJumpGeometry::new(
        reference.model,
        reference.model,
        calibration_base_volatility(row.market)?,
        &config.pide,
    )?;
    let mut eval = |shift| {
        let (_, m) = jump_fit_market(reference.model, row.market, &[parameter], &[shift])?;
        let p = price_prepared_jump_core(
            row.contract,
            &m,
            reference.model,
            &config.pide,
            &[parameter],
            &geometry,
        )?;
        *solves += p.solves;
        Ok::<_, CbPricingError>((p.price - target, p.jacobian[0]))
    };
    let (mut fl, _) = eval(lo)?;
    let (fh, _) = eval(hi)?;
    if fl * fh > 0.0 {
        return Err(CbPricingError::Solver(
            "native OAS price is not bracketed by reference law".into(),
        ));
    }
    let mut point = 0.5 * (lo + hi);
    for _ in 0..80 {
        let (f, d) = eval(point)?;
        if !d.is_finite() || d.abs() < 1e-14 {
            return Err(CbPricingError::Solver(
                "singular native OAS reference slope".into(),
            ));
        }
        if f.abs() <= 1e-11 * (1.0 + target.abs()) || hi - lo < 1e-12 {
            return Ok((point, 1.0 / d));
        }
        if f * fl > 0.0 {
            lo = point;
            fl = f;
        } else {
            hi = point;
        }
        let candidate = point - f / d;
        point = if candidate > lo && candidate < hi {
            candidate
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(CbPricingError::Solver(
        "native OAS reference inversion did not converge".into(),
    ))
}

pub fn calibrate_jump_afv_pide(
    row: &CbPanelObservationRow<'_>,
    config: &JumpAfvCalibrationConfig,
) -> Result<JumpAfvCalibrationReport, CbPricingError> {
    calibrate_cb_jump_panel_joint(std::slice::from_ref(row), config)
}

pub fn calibrate_cb_jump_panel_joint(
    rows: &[CbPanelObservationRow<'_>],
    config: &JumpAfvCalibrationConfig,
) -> Result<JumpAfvCalibrationReport, CbPricingError> {
    if config.pide.risk.include_greeks
        && (!config.pide.risk.theta_days.is_finite()
            || config.pide.risk.theta_days <= 0.0
            || config.pide.risk.theta_days.fract() != 0.0
            || config.pide.risk.theta_days > i32::MAX as f64)
    {
        return Err(jump_fit_invalid(
            "final jump theta requires positive integral calendar days",
        ));
    }
    let n = config.parameters.len();
    if rows.is_empty()
        || n == 0
        || n > 32
        || [
            config.initial_values.len(),
            config.bounds.len(),
            config.scales.len(),
            config.prior_center.len(),
            config.prior_precision.len(),
        ]
        .iter()
        .any(|m| *m != n)
        || config.max_iterations == 0
        || ![
            config.gradient_tolerance,
            config.objective_tolerance,
            config.rank_tolerance,
            config.initial_damping,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
    {
        return Err(jump_fit_invalid(
            "invalid jump calibration dimensions or controls",
        ));
    }
    for j in 0..n {
        let (lo, hi) = config.bounds[j];
        let x = config.initial_values[j];
        if config.parameters[..j].contains(&config.parameters[j])
            || ![
                lo,
                hi,
                x,
                config.scales[j],
                config.prior_center[j],
                config.prior_precision[j],
            ]
            .iter()
            .all(|x| x.is_finite())
            || lo >= hi
            || x < lo
            || x > hi
            || config.scales[j] <= 0.0
            || config.prior_precision[j] < 0.0
        {
            return Err(jump_fit_invalid(
                "invalid or duplicate jump calibration coordinate",
            ));
        }
    }
    if config
        .parameters
        .contains(&JumpRiskParameter::ParallelHazard)
        && rows[0].market.credit_curve.as_ref().is_some_and(|c| {
            (0..c.hazard_rates.len()).all(|j| {
                config
                    .parameters
                    .contains(&JumpRiskParameter::HazardPillar(j))
            })
        })
    {
        return Err(jump_fit_invalid(
            "parallel hazard aliases the complete free hazard-pillar basis",
        ));
    }
    let low: Vec<_> = config.bounds.iter().map(|b| b.0).collect();
    let high: Vec<_> = config.bounds.iter().map(|b| b.1).collect();
    let mut geometry = Vec::new();
    for row in rows {
        validate_joint_quote(&row.quote, &CbCalibrationObjective::default())?;
        if !row.quote_scale.is_finite() || row.quote_scale <= 0.0 {
            return Err(jump_fit_invalid("quote scale must be finite and positive"));
        }
        if config
            .parameters
            .iter()
            .any(|p| matches!(p, JumpRiskParameter::HazardPillar(_)))
            && row.market.credit_curve.as_ref().map(|c| &c.pillar_times)
                != rows[0]
                    .market
                    .credit_curve
                    .as_ref()
                    .map(|c| &c.pillar_times)
        {
            return Err(jump_fit_invalid(
                "hazard pillars require a common knot schema",
            ));
        }
        if config
            .parameters
            .iter()
            .any(|p| matches!(p, JumpRiskParameter::DiscountPillar(_)))
            && row.market.discount_curve.times != rows[0].market.discount_curve.times
        {
            return Err(jump_fit_invalid(
                "discount pillars require a common knot schema",
            ));
        }
        let (lo, _) = jump_fit_market(config.initial_model, row.market, &config.parameters, &low)?;
        let (hi, m) = jump_fit_market(config.initial_model, row.market, &config.parameters, &high)?;
        geometry.push(PreparedJumpGeometry::new(
            lo,
            hi,
            calibration_base_volatility(&m)?,
            &config.pide,
        )?);
    }
    let prior = config.prior_precision.iter().any(|p| *p > 0.0);
    let mut solves = 0;
    let mut x = config.initial_values.clone();
    let mut e = jump_fit_evaluate(rows, config, &geometry, &x, &mut solves)?;
    let mut damping = config.initial_damping;
    let mut termination = JumpCalibrationTermination::IterationLimit;
    let mut iterations = 0;
    for iteration in 0..config.max_iterations {
        iterations = iteration + 1;
        let (rank, _) = jump_data_rank(&e.data, config.rank_tolerance);
        if rank < n {
            let mut augmented = e.data.clone();
            for j in 0..n {
                let mut row = vec![0.0; n];
                row[j] = config.prior_precision[j].sqrt();
                augmented.push(row);
            }
            if !prior || jump_data_rank(&augmented, config.rank_tolerance).0 < n {
                return Err(CbPricingError::Solver(format!(
                    "jump data Jacobian rank {rank} < {n}; the prior must identify every remaining direction"
                )));
            }
        }
        let mut g = vec![0.0; n];
        let mut h = vec![vec![0.0; n]; n];
        for j in 0..n {
            g[j] = ordered_sum((0..rows.len()).map(|i| {
                e.weights[i] * e.data[i][j] * e.residuals[i] * rows[i].quote.weight.sqrt()
            })) + config.prior_precision[j] * (x[j] - config.prior_center[j])
                / config.scales[j];
            for k in 0..n {
                h[j][k] = ordered_sum(
                    (0..rows.len()).map(|i| e.weights[i] * e.data[i][j] * e.data[i][k]),
                );
            }
            h[j][j] += config.prior_precision[j];
        }
        let active: Vec<_> = (0..n)
            .map(|j| {
                (x[j] <= config.bounds[j].0 && g[j] > 0.0)
                    || (x[j] >= config.bounds[j].1 && g[j] < 0.0)
            })
            .collect();
        let pg = (0..n)
            .filter(|&j| !active[j])
            .map(|j| g[j].abs())
            .fold(0.0, f64::max);
        if pg <= config.gradient_tolerance {
            termination = JumpCalibrationTermination::ProjectedGradient;
            break;
        }
        let mut accepted = false;
        for _ in 0..30 {
            let mut matrix = h.clone();
            let mut rhs: Vec<_> = g.iter().map(|g| -g).collect();
            for j in 0..n {
                matrix[j][j] += damping;
                if active[j] {
                    for k in 0..n {
                        matrix[j][k] = 0.0;
                        matrix[k][j] = 0.0;
                    }
                    matrix[j][j] = 1.0;
                    rhs[j] = 0.0;
                }
            }
            let Some(step) = jump_linear_solve(matrix, rhs) else {
                damping *= 10.0;
                continue;
            };
            let trial: Vec<_> = (0..n)
                .map(|j| {
                    (x[j] + step[j] * config.scales[j])
                        .clamp(config.bounds[j].0, config.bounds[j].1)
                })
                .collect();
            let candidate = jump_fit_evaluate(rows, config, &geometry, &trial, &mut solves)?;
            if candidate.objective < e.objective
                && e.objective - candidate.objective > config.objective_tolerance * f64::EPSILON
            {
                x = trial;
                e = candidate;
                damping = (damping * 0.3).max(1e-14);
                accepted = true;
                break;
            }
            damping *= 10.0;
        }
        if !accepted {
            termination = JumpCalibrationTermination::NoDescent;
            break;
        }
    }
    let (rank, condition) = jump_data_rank(&e.data, config.rank_tolerance);
    if rank < n && !prior {
        return Err(CbPricingError::Solver(
            "rank-deficient final jump fit".into(),
        ));
    }
    let mut validation_solves = 0;
    let mut changes = Vec::new();
    if config.validate_refinement {
        let mut fine = config.pide;
        fine.afv.spot_nodes = 2 * fine.afv.spot_nodes - 1;
        fine.afv.time_steps *= 2;
        fine.jump_nodes = 2 * fine.jump_nodes - 1;
        for (i, row) in rows.iter().enumerate() {
            let (law, m) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &x)?;
            let (lo, _) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &low)?;
            let (hi, upper) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &high)?;
            let g = PreparedJumpGeometry::new(lo, hi, calibration_base_volatility(&upper)?, &fine)?;
            let r = price_prepared_jump_core(row.contract, &m, law, &fine, &config.parameters, &g)?;
            let base = price_prepared_jump_core(
                row.contract,
                &m,
                law,
                &config.pide,
                &config.parameters,
                &geometry[i],
            )?;
            validation_solves += r.solves + base.solves;
            changes.push(r.price - base.price);
        }
    }
    let mut adaptive_validation_prices = Vec::new();
    if config.pide.diagnostics.include_convergence || config.pide.risk.include_greeks {
        for row in rows {
            let (model, market) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &x)?;
            let result = crate::pide::price_jump_diffusion_afv_pide_with_tangents(
                row.contract,
                &market,
                model,
                &config.pide,
                &crate::pide::JumpTangentRequest {
                    parameters: &config.parameters,
                    include_spatial_greeks: config.pide.risk.include_greeks,
                    theta_days: config
                        .pide
                        .risk
                        .include_greeks
                        .then_some(config.pide.risk.theta_days as u32),
                },
            )?;
            validation_solves += result.primal_rollbacks;
            adaptive_validation_prices.push(result.valuation.valuation.model_price);
        }
    }
    let fitted_model =
        jump_fit_market(config.initial_model, rows[0].market, &config.parameters, &x)?.0;
    Ok(JumpAfvCalibrationReport {
        fitted_model,
        parameters: config.parameters.clone(),
        active_bounds: (0..n)
            .map(|j| x[j] == config.bounds[j].0 || x[j] == config.bounds[j].1)
            .collect(),
        physical_values: x,
        repriced_quotes: e.quotes,
        standardized_residuals: e.residuals,
        cash_components: e.cash,
        quote_jacobian: e.jacobian,
        cash_jacobian: e.cash_jacobian,
        adaptive_validation_prices,
        data_jacobian_rank: rank,
        condition_number: condition,
        prior_used: prior,
        active_set_kink: e.kink,
        termination,
        converged: termination == JumpCalibrationTermination::ProjectedGradient,
        iterations,
        weighted_objective: e.objective,
        primal_solves: solves + validation_solves,
        validation_solves,
        refinement_price_changes: changes,
    })
}

pub use crate::pide::DeliverySpreads;
use crate::pide::{
    ConversionDeliveryPolicy, DeliveryClauseConfig, DeliveryDirection, PendingDefaultSettlement,
    ResolvedConversionDelivery, prepared_delivery_value,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryFitParameter {
    Market(JumpRiskParameter),
    PendingRecovery,
    DeliveryBorrow,
    LiquidityOas,
}
impl DeliveryFitParameter {
    fn direction(self) -> DeliveryDirection {
        match self {
            Self::Market(p) => DeliveryDirection::Market(p),
            Self::PendingRecovery => DeliveryDirection::PendingRecovery,
            Self::DeliveryBorrow => DeliveryDirection::PendingBorrowShift,
            Self::LiquidityOas => DeliveryDirection::LiquidityOas,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct DeliveryParameterLoading {
    pub column: usize,
    pub parameter: DeliveryFitParameter,
    pub coefficient: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum DeliveryPanelClaim<'a> {
    LiveConvertible,
    FrozenDelivery(&'a ResolvedConversionDelivery),
}
#[derive(Clone, Copy, Debug)]
pub enum DeliveryFitQuote {
    Bond {
        quote: CalibrationQuote,
        scale: f64,
    },
    CashPerPosition {
        target: f64,
        weight: f64,
        scale: f64,
    },
}
impl DeliveryFitQuote {
    fn data(self) -> (f64, f64, f64) {
        match self {
            Self::Bond { quote, scale } => (quote.target, quote.weight, scale),
            Self::CashPerPosition {
                target,
                weight,
                scale,
            } => (target, weight, scale),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct DeliveryOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub spreads: DeliverySpreads,
    pub bracket: (f64, f64),
}
#[derive(Clone, Copy, Debug)]
pub struct CbDeliveryPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub delivery: &'a ConversionDeliveryPolicy,
    pub clauses: &'a DeliveryClauseConfig,
    pub claim: DeliveryPanelClaim<'a>,
    pub quote: DeliveryFitQuote,
    pub spreads: DeliverySpreads,
    pub loadings: &'a [DeliveryParameterLoading],
    pub oas_reference: Option<DeliveryOasReference<'a>>,
}
#[derive(Clone, Debug)]
pub struct CbDeliveryCalibrationConfig {
    pub initial_shifts: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub scales: Vec<f64>,
    pub prior_center: Vec<f64>,
    pub prior_precision: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
    pub pide: JumpAfvPideConfig,
    pub validate_refinement: bool,
}
impl Default for CbDeliveryCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_shifts: vec![0.0],
            bounds: vec![(-0.2, 0.5)],
            scales: vec![1.0],
            prior_center: vec![0.0],
            prior_precision: vec![0.0],
            huber_delta: None,
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-12,
            rank_tolerance: 1e-8,
            initial_damping: 1e-3,
            pide: JumpAfvPideConfig::default(),
            validate_refinement: false,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryDerivativeStatus {
    SmoothBranch,
    ExerciseTie,
    InterpolationKnot,
    ParameterBoundary,
    NumericalDomainBoundary,
}
#[derive(Clone, Debug)]
pub struct CbDeliveryCalibrationReport {
    pub fitted_shifts: Vec<f64>,
    pub model_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    pub cash_components: Vec<f64>,
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    pub data_singular_values: Vec<f64>,
    pub effective_rank: usize,
    pub identifiable: bool,
    pub condition_number: f64,
    pub active_bounds: Vec<bool>,
    pub prior_used: bool,
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub projected_gradient_inf_norm: f64,
    pub weighted_objective: f64,
    pub termination: JumpCalibrationTermination,
    pub converged: bool,
    pub iterations: usize,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub validation_rollbacks: usize,
    pub refinement_quote_changes: Vec<f64>,
}
/// Classical square-fit IFT in the same weighted/scaled coordinates as rank.
fn delivery_quote_inverse(
    fit: &CbDeliveryCalibrationReport,
    quotes: &[DeliveryFitQuote],
    cfg: &CbHybridDeliveryCalibrationConfig,
    exact_tolerance: f64,
) -> Option<Vec<Vec<f64>>> {
    let n = cfg.scales.len();
    let free_count = cfg
        .bounds
        .iter()
        .filter(|(lower, upper)| lower < upper)
        .count();
    if n == 0
        || quotes.len() != n
        || free_count != n
        || !fit.converged
        || !fit.identifiable
        || fit.prior_used
        || cfg.huber_delta.is_some()
        || fit.active_bounds.iter().any(|b| *b)
        || fit
            .branch_status
            .iter()
            .any(|s| *s != DeliveryDerivativeStatus::SmoothBranch)
        || fit
            .model_quotes
            .iter()
            .zip(quotes)
            .any(|(v, q)| (v - q.data().0).abs() > exact_tolerance)
        || fit
            .standardized_residuals
            .iter()
            .any(|r| !r.is_finite() || r.abs() > 1e-8)
    {
        return None;
    }
    let weights: Vec<_> = quotes
        .iter()
        .map(|q| q.data().1.sqrt() / q.data().2)
        .collect();
    let a: Vec<Vec<_>> = fit
        .quote_jacobian
        .iter()
        .zip(&weights)
        .map(|(row, w)| {
            row.iter()
                .zip(&cfg.scales)
                .map(|(j, d)| w * j * d)
                .collect()
        })
        .collect();
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let svd = DataSvd::new(&a);
    if svd.rank(cfg.rank_tolerance) != n {
        return None;
    }
    let mut inverse = vec![];
    for k in 0..n {
        let mut rhs = vec![0.0; n];
        rhs[k] = weights[k];
        let mut y = svd.solve(&rhs, cfg.rank_tolerance);
        // Residual correction retains the scaled factorization and improves
        // quote-risk accuracy for moderately conditioned exact fits.
        for _ in 0..2 {
            let residual: Vec<_> = a
                .iter()
                .zip(&rhs)
                .map(|(row, b)| b - ordered_sum(row.iter().zip(&y).map(|(a, y)| a * y)))
                .collect();
            let correction = svd.solve(&residual, cfg.rank_tolerance);
            for (v, d) in y.iter_mut().zip(correction) {
                *v += d;
            }
        }
        let residual = a
            .iter()
            .zip(&rhs)
            .map(|(row, b)| (ordered_sum(row.iter().zip(&y).map(|(a, y)| a * y)) - b).abs())
            .fold(0.0, f64::max)
            / weights[k].abs().max(1.0);
        let g: Vec<_> = y.iter().zip(&cfg.scales).map(|(y, d)| y * d).collect();
        if residual > 1e-11 || !residual.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return None;
        }
        inverse.push(g);
    }
    Some(inverse)
}

fn delivery_fit_error(s: &str) -> CbPricingError {
    CbPricingError::InvalidInput(s.into())
}
fn zero_jump() -> CcbJumpModel {
    CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    }
}

// Aggregate every primitive before validating: cancelling pillar/parallel shifts
// must not depend on loading order.
fn delivery_trial(
    row: &CbDeliveryPanelRow<'_>,
    x: &[f64],
) -> Result<
    (
        ConvertibleMarketSnapshot,
        CcbJumpModel,
        ConversionDeliveryPolicy,
        DeliverySpreads,
    ),
    CbPricingError,
> {
    delivery_trial_checked(row, x, true)
}
fn delivery_trial_checked(
    row: &CbDeliveryPanelRow<'_>,
    x: &[f64],
    validate: bool,
) -> Result<
    (
        ConvertibleMarketSnapshot,
        CcbJumpModel,
        ConversionDeliveryPolicy,
        DeliverySpreads,
    ),
    CbPricingError,
> {
    let mut m = row.market.clone();
    let mut law = row.jumps.unwrap_or_else(zero_jump);
    let mut policy = *row.delivery;
    let mut spreads = row.spreads;
    let mut shifts: Vec<(DeliveryFitParameter, f64)> = Vec::new();
    for l in row.loadings {
        let value = l.coefficient * x[l.column];
        if let Some((_, sum)) = shifts.iter_mut().find(|(p, _)| *p == l.parameter) {
            *sum += value;
        } else {
            shifts.push((l.parameter, value));
        }
    }
    if shifts.iter().any(|(p, _)| {
        matches!(
            p,
            DeliveryFitParameter::Market(JumpRiskParameter::ParallelHazard)
        )
    }) && m.credit_curve.is_none()
    {
        m.credit_curve = Some(
            SurvivalProbabilityCurve::try_new(m.valuation_date, vec![1.0], vec![0.0])
                .map_err(|e| delivery_fit_error(&format!("invalid hazard curve: {e}")))?,
        );
    }
    for (p, v) in shifts {
        match p {
            DeliveryFitParameter::LiquidityOas => spreads.liquidity_oas += v,
            DeliveryFitParameter::DeliveryBorrow => spreads.pending_borrow_shift += v,
            DeliveryFitParameter::PendingRecovery => match &mut policy.default_settlement {
                PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => *r += v,
                _ => {
                    return Err(delivery_fit_error(
                        "pending recovery loading requires cash recovery",
                    ));
                }
            },
            DeliveryFitParameter::Market(p) => match p {
                JumpRiskParameter::FlatVolatility => {
                    m.equity_surface
                        .as_mut()
                        .ok_or_else(|| delivery_fit_error("missing volatility"))?
                        .flat_volatility += v
                }
                JumpRiskParameter::ParallelRate => {
                    for (t, d) in m
                        .discount_curve
                        .times
                        .iter()
                        .zip(&mut m.discount_curve.discounts)
                    {
                        *d *= (-v * t).exp();
                    }
                }
                JumpRiskParameter::DiscountPillar(i) => {
                    let t = *m
                        .discount_curve
                        .times
                        .get(i)
                        .ok_or_else(|| delivery_fit_error("discount pillar out of range"))?;
                    m.discount_curve.discounts[i] *= (-v * t).exp();
                }
                JumpRiskParameter::ParallelHazard => {
                    for h in &mut m.credit_curve.as_mut().unwrap().hazard_rates {
                        *h += v;
                    }
                }
                JumpRiskParameter::HazardPillar(i) => {
                    *m.credit_curve
                        .as_mut()
                        .and_then(|c| c.hazard_rates.get_mut(i))
                        .ok_or_else(|| delivery_fit_error("hazard pillar out of range"))? += v
                }
                JumpRiskParameter::ParallelBorrow => {
                    let c = m.borrow_curve.get_or_insert(crate::market::CurveSnapshot {
                        times: vec![1.0],
                        values: vec![0.0],
                        extrapolation: crate::market::CurveExtrapolation::FlatForward,
                    });
                    for b in &mut c.values {
                        *b += v;
                    }
                }
                JumpRiskParameter::Recovery => {
                    m.credit_recovery = Some(
                        m.credit_recovery
                            .unwrap_or(row.contract.spec.spec.default_terms.recovery_rate)
                            + v,
                    )
                }
                JumpRiskParameter::JumpIntensity => match &mut law {
                    CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => {
                        *lambda += v
                    }
                },
                JumpRiskParameter::MertonMean => match &mut law {
                    CcbJumpModel::Merton { mu_j, .. } => *mu_j += v,
                    _ => return Err(delivery_fit_error("Merton loading on Kou law")),
                },
                JumpRiskParameter::MertonStdDev => match &mut law {
                    CcbJumpModel::Merton { sigma_j, .. } => *sigma_j += v,
                    _ => return Err(delivery_fit_error("Merton loading on Kou law")),
                },
                JumpRiskParameter::KouUpProbability => match &mut law {
                    CcbJumpModel::Kou { p_up, .. } => *p_up += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
                JumpRiskParameter::KouUpDecay => match &mut law {
                    CcbJumpModel::Kou { eta_up, .. } => *eta_up += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
                JumpRiskParameter::KouDownDecay => match &mut law {
                    CcbJumpModel::Kou { eta_down, .. } => *eta_down += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
            },
        }
    }
    if validate {
        m.validate()?;
        if !spreads.liquidity_oas.is_finite()
            || !spreads.pending_borrow_shift.is_finite()
            || matches!(policy.default_settlement, PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) if !r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(delivery_fit_error("delivery trial leaves financial domain"));
        }
    }
    Ok((m, law, policy, spreads))
}

fn delivery_geometry(
    row: &CbDeliveryPanelRow<'_>,
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<PreparedJumpGeometry, CbPricingError> {
    // Coordinate extrema include coupled loadings, with a common frozen support
    // for every live, notice and post-maturity pending rollback.
    let mut low = row.jumps.unwrap_or_else(zero_jump);
    let mut high = low;
    let mut sigma = row
        .market
        .equity_surface
        .ok_or_else(|| delivery_fit_error("missing volatility"))?
        .flat_volatility;
    let mut primitives = Vec::new();
    for l in row.loadings {
        if !primitives.contains(&l.parameter) {
            primitives.push(l.parameter);
        }
    }
    let mut physical = primitives.clone();
    if primitives.contains(&DeliveryFitParameter::Market(
        JumpRiskParameter::ParallelHazard,
    )) {
        let count = row
            .market
            .credit_curve
            .as_ref()
            .map_or(1, |c| c.hazard_rates.len());
        physical.extend(
            (0..count).map(|i| DeliveryFitParameter::Market(JumpRiskParameter::HazardPillar(i))),
        );
    }
    if primitives.contains(&DeliveryFitParameter::Market(
        JumpRiskParameter::ParallelRate,
    )) {
        physical.extend(
            (0..row.market.discount_curve.times.len())
                .map(|i| DeliveryFitParameter::Market(JumpRiskParameter::DiscountPillar(i))),
        );
    }
    for p in physical {
        // Check extrema of each physical input under the complete loading map,
        // including cancellation of parallel and pillar shifts.
        for upper in [false, true] {
            let point: Vec<_> = (0..cfg.bounds.len())
                .map(|j| {
                    let coefficient: f64 = row
                        .loadings
                        .iter()
                        .filter(|l| {
                            l.column == j
                                && (l.parameter == p
                                    || matches!(
                                        (p, l.parameter),
                                        (
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::HazardPillar(_)
                                            ),
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::ParallelHazard
                                            )
                                        ) | (
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::DiscountPillar(_)
                                            ),
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::ParallelRate
                                            )
                                        )
                                    ))
                        })
                        .map(|l| l.coefficient)
                        .sum();
                    if (coefficient >= 0.0) == upper {
                        cfg.bounds[j].1
                    } else {
                        cfg.bounds[j].0
                    }
                })
                .collect();
            delivery_trial(row, &point)?;
        }
    }
    for p in primitives {
        let mut min = vec![0.0; cfg.bounds.len()];
        let mut max = min.clone();
        for j in 0..min.len() {
            let coefficient: f64 = row
                .loadings
                .iter()
                .filter(|l| l.column == j && l.parameter == p)
                .map(|l| l.coefficient)
                .sum();
            min[j] = if coefficient >= 0.0 {
                cfg.bounds[j].0
            } else {
                cfg.bounds[j].1
            };
            max[j] = if coefficient >= 0.0 {
                cfg.bounds[j].1
            } else {
                cfg.bounds[j].0
            };
        }
        let only: Vec<_> = row
            .loadings
            .iter()
            .copied()
            .filter(|l| l.parameter == p)
            .collect();
        let restricted = CbDeliveryPanelRow {
            loadings: &only,
            ..*row
        };
        // Primitive extrema also validate physical domains and moment existence.
        let (lo_m, lo, _, _) = delivery_trial_checked(&restricted, &min, false)?;
        let (hi_m, hi, _, _) = delivery_trial_checked(&restricted, &max, false)?;
        if p == DeliveryFitParameter::Market(JumpRiskParameter::FlatVolatility) {
            sigma = hi_m
                .equity_surface
                .unwrap()
                .flat_volatility
                .max(lo_m.equity_surface.unwrap().flat_volatility);
        }
        match (&mut low, &mut high, lo, hi, p) {
            (
                CcbJumpModel::Merton {
                    lambda: l,
                    mu_j: m,
                    sigma_j: s,
                },
                CcbJumpModel::Merton {
                    lambda: h,
                    mu_j: n,
                    sigma_j: t,
                },
                CcbJumpModel::Merton {
                    lambda: a,
                    mu_j: b,
                    sigma_j: c,
                },
                CcbJumpModel::Merton {
                    lambda: d,
                    mu_j: e,
                    sigma_j: f,
                },
                DeliveryFitParameter::Market(p),
            ) => match p {
                JumpRiskParameter::JumpIntensity => {
                    *l = a;
                    *h = d;
                }
                JumpRiskParameter::MertonMean => {
                    *m = b;
                    *n = e;
                }
                JumpRiskParameter::MertonStdDev => {
                    *s = c;
                    *t = f;
                }
                _ => {}
            },
            (
                CcbJumpModel::Kou {
                    lambda: l,
                    p_up: p,
                    eta_up: u,
                    eta_down: d,
                },
                CcbJumpModel::Kou {
                    lambda: h,
                    p_up: q,
                    eta_up: v,
                    eta_down: e,
                },
                CcbJumpModel::Kou {
                    lambda: a,
                    p_up: b,
                    eta_up: c,
                    eta_down: f,
                },
                CcbJumpModel::Kou {
                    lambda: g,
                    p_up: i,
                    eta_up: j,
                    eta_down: k,
                },
                DeliveryFitParameter::Market(r),
            ) => match r {
                JumpRiskParameter::JumpIntensity => {
                    *l = a;
                    *h = g;
                }
                JumpRiskParameter::KouUpProbability => {
                    *p = b;
                    *q = i;
                }
                JumpRiskParameter::KouUpDecay => {
                    *u = c;
                    *v = j;
                }
                JumpRiskParameter::KouDownDecay => {
                    *d = f;
                    *e = k;
                }
                _ => {}
            },
            _ => {}
        }
    }
    PreparedJumpGeometry::new(low, high, sigma, &cfg.pide)
}

fn delivery_native_quote(
    row: &CbDeliveryPanelRow<'_>,
    cfg: &CbDeliveryCalibrationConfig,
    price: f64,
    work: &mut [usize; 2],
) -> Result<(f64, f64), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((price, 1.0));
    };
    if quote.convention != QuoteConvention::Oas {
        let q = model_quote_value(row.contract, price, quote.convention);
        let slope = if quote.convention == QuoteConvention::Yield {
            let gross = 1.0 + q;
            let duration = ordered_sum(
                row.contract
                    .event_book
                    .events
                    .iter()
                    .filter(|e| {
                        e.date > row.contract.valuation_date
                            && matches!(
                                e.kind,
                                crate::events::EventKind::Coupon
                                    | crate::events::EventKind::Redemption
                            )
                    })
                    .map(|e| {
                        let t = (e.date - row.contract.valuation_date) as f64 / 365.0;
                        t * e.cash_amount * (-t * gross.ln()).exp()
                    }),
            );
            -gross / duration
        } else {
            100.0 / row.contract.spec.spec.face_per_unit
        };
        if !q.is_finite() || !slope.is_finite() {
            return Err(delivery_fit_error("undefined delivery native quote"));
        }
        return Ok((q, slope));
    }
    let reference = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("OAS quote needs immutable delivery reference"))?;
    let (mut lo, mut hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(delivery_fit_error("invalid delivery OAS bracket"));
    }
    let model = reference.jumps.unwrap_or_else(zero_jump);
    let sigma = reference
        .market
        .equity_surface
        .ok_or_else(|| delivery_fit_error("missing reference volatility"))?
        .flat_volatility;
    let geometry = PreparedJumpGeometry::new(model, model, sigma, &cfg.pide)?;
    let mut value_at = |z| {
        let r = prepared_delivery_value(
            row.contract,
            reference.market,
            reference.jumps,
            &cfg.pide,
            row.delivery,
            row.clauses,
            None,
            &[],
            DeliverySpreads {
                liquidity_oas: reference.spreads.liquidity_oas + z,
                ..reference.spreads
            },
            &geometry,
        )?;
        work[0] += r.rollbacks;
        work[1] += r.steps;
        Ok::<_, CbPricingError>(r.price - price)
    };
    let mut left = value_at(lo)?;
    let right = value_at(hi)?;
    if left * right > 0.0 {
        return Err(delivery_fit_error("delivery OAS root is not bracketed"));
    }
    for _ in 0..80 {
        let mid = (lo + hi) * 0.5;
        let f = value_at(mid)?;
        if f.abs() <= 1e-11 * (1.0 + price.abs()) || hi - lo <= 1e-13 {
            let r = prepared_delivery_value(
                row.contract,
                reference.market,
                reference.jumps,
                &cfg.pide,
                row.delivery,
                row.clauses,
                None,
                &[DeliveryDirection::LiquidityOas],
                DeliverySpreads {
                    liquidity_oas: reference.spreads.liquidity_oas + mid,
                    ..reference.spreads
                },
                &geometry,
            )?;
            work[0] += r.rollbacks;
            work[1] += r.steps;
            let slope = r.jacobian.first().copied().unwrap_or(f64::NAN);
            if !slope.is_finite() || slope.abs() < 1e-12 {
                return Err(delivery_fit_error("singular delivery OAS reference slope"));
            }
            return Ok((mid, 1.0 / slope));
        }
        if f.signum() == left.signum() {
            lo = mid;
            left = f;
        } else {
            hi = mid;
        }
    }
    Err(CbPricingError::Solver(
        "delivery OAS reference exhausted bracket iterations".into(),
    ))
}

struct DeliveryEvaluation {
    quotes: Vec<f64>,
    residuals: Vec<f64>,
    cash: Vec<f64>,
    jac: Vec<Vec<f64>>,
    cash_jac: Vec<Vec<f64>>,
    data: Vec<Vec<f64>>,
    robust: Vec<f64>,
    status: Vec<DeliveryDerivativeStatus>,
    objective: f64,
}
fn delivery_evaluate(
    rows: &[CbDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
    geometry: &[PreparedJumpGeometry],
    x: &[f64],
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let n = x.len();
    let mut e = DeliveryEvaluation {
        quotes: vec![],
        residuals: vec![],
        cash: vec![],
        jac: vec![],
        cash_jac: vec![],
        data: vec![],
        robust: vec![],
        status: vec![],
        objective: 0.0,
    };
    let mut losses = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let (m, law, policy, spreads) = delivery_trial(row, x)?;
        let mut parameters = Vec::new();
        for l in row.loadings {
            let p = l.parameter.direction();
            if !parameters.contains(&p) {
                parameters.push(p);
            }
        }
        let claim = match row.claim {
            DeliveryPanelClaim::LiveConvertible => None,
            DeliveryPanelClaim::FrozenDelivery(c) => Some(c),
        };
        let r = prepared_delivery_value(
            row.contract,
            &m,
            Some(law),
            &cfg.pide,
            &policy,
            row.clauses,
            claim,
            &parameters,
            spreads,
            &geometry[i],
        )?;
        work[0] += r.rollbacks;
        work[1] += r.steps;
        let (quote, slope) = delivery_native_quote(row, cfg, r.price, work)?;
        let (target, weight, scale) = row.quote.data();
        let residual = (quote - target) / scale;
        let mut jac = vec![0.0; n];
        let mut cash_jac = jac.clone();
        for l in row.loadings {
            let k = parameters
                .iter()
                .position(|p| *p == l.parameter.direction())
                .unwrap();
            jac[l.column] += slope * r.jacobian[k] * l.coefficient;
            cash_jac[l.column] += r.cash_jacobian[k] * l.coefficient;
        }
        let delta = cfg.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > delta {
            delta / residual.abs()
        } else {
            1.0
        };
        losses.push(weight * huber_loss(residual, delta));
        e.data.push(
            jac.iter()
                .zip(&cfg.scales)
                .map(|(j, a)| weight.sqrt() * j * a / scale)
                .collect(),
        );
        e.quotes.push(quote);
        e.residuals.push(residual);
        e.cash.push(r.cash);
        e.jac.push(jac);
        e.cash_jac.push(cash_jac);
        e.robust.push(robust);
        e.status.push(r.status);
    }
    losses.extend((0..n).map(|j| {
        prior_loss(
            x[j],
            cfg.prior_center[j],
            cfg.prior_precision[j],
            cfg.scales[j],
        )
    }));
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite() || e.data.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
}

pub fn calibrate_cb_delivery_clause_panel_joint(
    rows: &[CbDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let n = cfg.initial_shifts.len();
    validate_delivery_fit_config(&rows.iter().map(|r| r.quote).collect::<Vec<_>>(), cfg)?;
    for row in rows {
        let (target, weight, scale) = row.quote.data();
        if !target.is_finite()
            || !weight.is_finite()
            || weight < 0.0
            || !scale.is_finite()
            || scale <= 0.0
            || row
                .loadings
                .iter()
                .any(|l| l.column >= n || !l.coefficient.is_finite())
            || matches!(
                (row.claim, row.quote),
                (
                    DeliveryPanelClaim::FrozenDelivery(_),
                    DeliveryFitQuote::Bond { .. }
                )
            )
        {
            return Err(delivery_fit_error(
                "invalid delivery row, loading or quote units",
            ));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = row.quote {
            validate_joint_quote(&quote, &CbCalibrationObjective::default())?;
        }
    }
    if !rows.iter().any(|r| r.quote.data().1 > 0.0) {
        return Err(delivery_fit_error("empty delivery data information"));
    }
    let geometry = rows
        .iter()
        .map(|r| delivery_geometry(r, cfg))
        .collect::<Result<Vec<_>, _>>()?;
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    bounded_delivery_fit(&quotes, cfg, |x, refine, work| {
        if !refine {
            return delivery_evaluate(rows, cfg, &geometry, x, work);
        }
        let mut fine = cfg.clone();
        fine.validate_refinement = false;
        fine.pide.afv.spot_nodes = cfg
            .pide
            .afv
            .spot_nodes
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
        fine.pide.afv.time_steps = cfg
            .pide
            .afv
            .time_steps
            .checked_mul(2)
            .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
        let fine_geometry = rows
            .iter()
            .map(|r| delivery_geometry(r, &fine))
            .collect::<Result<Vec<_>, _>>()?;
        delivery_evaluate(rows, &fine, &fine_geometry, x, work)
    })
}

fn validate_delivery_evaluation(
    e: &DeliveryEvaluation,
    m: usize,
    n: usize,
) -> Result<(), CbPricingError> {
    if [
        e.quotes.len(),
        e.residuals.len(),
        e.cash.len(),
        e.jac.len(),
        e.cash_jac.len(),
        e.data.len(),
        e.robust.len(),
        e.status.len(),
    ]
    .iter()
    .any(|k| *k != m)
        || e.jac
            .iter()
            .chain(&e.cash_jac)
            .chain(&e.data)
            .any(|r| r.len() != n)
    {
        return Err(delivery_fit_error("delivery evaluation shape"));
    }
    if !e.objective.is_finite()
        || e.quotes
            .iter()
            .chain(&e.residuals)
            .chain(&e.cash)
            .chain(&e.robust)
            .chain(e.jac.iter().flatten())
            .chain(e.cash_jac.iter().flatten())
            .chain(e.data.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(())
}

fn validate_delivery_fit_config(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<(), CbPricingError> {
    let n = cfg.initial_shifts.len();
    for quote in quotes {
        let (target, weight, scale) = quote.data();
        if !target.is_finite()
            || !weight.is_finite()
            || weight < 0.0
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(delivery_fit_error("invalid delivery quote"));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = quote {
            validate_joint_quote(quote, &CbCalibrationObjective::default())?;
        }
    }
    if !quotes.iter().any(|q| q.data().1 > 0.0) {
        return Err(delivery_fit_error("no positive-weight quote"));
    }
    if quotes.is_empty()
        || n > 32
        || [
            cfg.bounds.len(),
            cfg.scales.len(),
            cfg.prior_center.len(),
            cfg.prior_precision.len(),
        ]
        .iter()
        .any(|k| *k != n)
        || cfg.max_iterations == 0
        || cfg.max_iterations > 10_000
        || [
            cfg.gradient_tolerance,
            cfg.step_tolerance,
            cfg.rank_tolerance,
            cfg.initial_damping,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
        || cfg.rank_tolerance >= 1.0
        || cfg.huber_delta.is_some_and(|x| !x.is_finite() || x <= 0.0)
        || (0..n).any(|j| {
            let (lo, hi) = cfg.bounds[j];
            !lo.is_finite()
                || !hi.is_finite()
                || lo > hi
                || !cfg.initial_shifts[j].is_finite()
                || cfg.initial_shifts[j] < lo
                || cfg.initial_shifts[j] > hi
                || !cfg.scales[j].is_finite()
                || cfg.scales[j] <= 0.0
                || !cfg.prior_center[j].is_finite()
                || !cfg.prior_precision[j].is_finite()
                || cfg.prior_precision[j] < 0.0
        })
    {
        return Err(delivery_fit_error(
            "invalid delivery calibration dimensions/bounds/tolerances",
        ));
    }
    Ok(())
}

fn bounded_delivery_fit(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
    evaluate: impl FnMut(&[f64], bool, &mut [usize; 2]) -> Result<DeliveryEvaluation, CbPricingError>,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    bounded_delivery_fit_charted(quotes, cfg, evaluate, |x| {
        Ok((x.to_vec(), vec![1.0; x.len()]))
    })
}

fn bounded_delivery_fit_charted(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
    mut evaluate: impl FnMut(
        &[f64],
        bool,
        &mut [usize; 2],
    ) -> Result<DeliveryEvaluation, CbPricingError>,
    chart: impl Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), CbPricingError>,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    validate_delivery_fit_config(quotes, cfg)?;
    let n = cfg.initial_shifts.len();
    let free: Vec<_> = (0..n)
        .filter(|&j| cfg.bounds[j].0 < cfg.bounds[j].1)
        .collect();
    let mut work = [0, 0];
    let mut x = cfg.initial_shifts.clone();
    let mut e = evaluate(&x, false, &mut work)?;
    validate_delivery_evaluation(&e, quotes.len(), n)?;
    let mut damping = cfg.initial_damping;
    let mut iterations = 0;
    let mut termination = JumpCalibrationTermination::IterationLimit;
    let mut pg = f64::INFINITY;
    for iteration in 0..=cfg.max_iterations {
        let (physical, derivative) = chart(&x)?;
        let data: Vec<Vec<_>> = e
            .data
            .iter()
            .map(|r| free.iter().map(|&j| r[j]).collect())
            .collect();
        let mut information = data.clone();
        for (k, &j) in free.iter().enumerate() {
            let mut row = vec![0.0; free.len()];
            row[k] = cfg.prior_precision[j].sqrt() * derivative[j];
            information.push(row);
        }
        if DataSvd::checked(&information)?.rank(cfg.rank_tolerance) < free.len() {
            return Err(delivery_fit_error(
                "unidentified delivery panel: independent quotes or nullspace prior precision required",
            ));
        }
        let mut gradient = vec![0.0; n];
        for j in 0..n {
            gradient[j] =
                ordered_sum((0..quotes.len()).map(|i| {
                    e.data[i][j] * quotes[i].data().1.sqrt() * e.robust[i] * e.residuals[i]
                })) + cfg.prior_precision[j] * (physical[j] - cfg.prior_center[j]) * derivative[j]
                    / cfg.scales[j];
        }
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let active: Vec<_> = (0..n)
            .map(|j| {
                (x[j] <= cfg.bounds[j].0 && gradient[j] >= 0.0)
                    || (x[j] >= cfg.bounds[j].1 && gradient[j] <= 0.0)
                    || cfg.bounds[j].0 == cfg.bounds[j].1
            })
            .collect();
        pg = (0..n)
            .filter(|&j| !active[j])
            .map(|j| gradient[j].abs())
            .fold(0.0, f64::max);
        if pg <= cfg.gradient_tolerance {
            termination = JumpCalibrationTermination::ProjectedGradient;
            break;
        }
        if iteration == cfg.max_iterations {
            break;
        }
        iterations = iteration + 1;
        let moving: Vec<_> = (0..n).filter(|&j| !active[j]).collect();
        let mut accepted = false;
        for _ in 0..16 {
            let mut a: Vec<Vec<_>> = e
                .data
                .iter()
                .zip(&e.robust)
                .map(|(r, w)| moving.iter().map(|&j| r[j] * w.sqrt()).collect())
                .collect();
            let mut rhs: Vec<_> = (0..quotes.len())
                .map(|i| -quotes[i].data().1.sqrt() * e.robust[i].sqrt() * e.residuals[i])
                .collect();
            for (k, &j) in moving.iter().enumerate() {
                let mut row = vec![0.0; moving.len()];
                row[k] = cfg.prior_precision[j].sqrt() * derivative[j];
                a.push(row);
                rhs.push(
                    -cfg.prior_precision[j].sqrt() * (physical[j] - cfg.prior_center[j])
                        / cfg.scales[j],
                );
                let mut row = vec![0.0; moving.len()];
                row[k] = damping.sqrt();
                a.push(row);
                rhs.push(0.0);
            }
            let step = DataSvd::checked(&a)?.solve(&rhs, 1e-14);
            let mut trial = x.clone();
            for (k, &j) in moving.iter().enumerate() {
                trial[j] = (x[j] + cfg.scales[j] * step[k]).clamp(cfg.bounds[j].0, cfg.bounds[j].1);
            }
            let step_size = (0..n)
                .map(|j| ((trial[j] - x[j]) / cfg.scales[j]).abs())
                .fold(0.0, f64::max);
            if trial == x || step_size <= cfg.step_tolerance {
                break;
            }
            let candidate = evaluate(&trial, false, &mut work)?;
            validate_delivery_evaluation(&candidate, quotes.len(), n)?;
            if candidate.objective < e.objective {
                x = trial;
                e = candidate;
                damping = (damping * 0.25).max(1e-14);
                accepted = true;
                break;
            }
            damping *= 10.0;
        }
        if !accepted {
            termination = JumpCalibrationTermination::NoDescent;
            break;
        }
    }
    let data: Vec<Vec<_>> = e
        .data
        .iter()
        .map(|r| free.iter().map(|&j| r[j]).collect())
        .collect();
    let svd = DataSvd::checked(&data)?;
    let rank = svd.rank(cfg.rank_tolerance);
    let active_bounds: Vec<_> = (0..n)
        .map(|j| {
            cfg.bounds[j].0 < cfg.bounds[j].1
                && (x[j] <= cfg.bounds[j].0 || x[j] >= cfg.bounds[j].1)
        })
        .collect();
    let mut validation_work = [0, 0];
    let mut refinement_quote_changes = vec![];
    if cfg.validate_refinement {
        let before = work;
        let result = evaluate(&x, true, &mut work)?;
        validate_delivery_evaluation(&result, quotes.len(), n)?;
        validation_work = [work[0] - before[0], work[1] - before[1]];
        refinement_quote_changes = result
            .quotes
            .iter()
            .zip(&e.quotes)
            .map(|(a, b)| a - b)
            .collect();
    }
    Ok(CbDeliveryCalibrationReport {
        fitted_shifts: x,
        model_quotes: e.quotes,
        standardized_residuals: e.residuals,
        cash_components: e.cash,
        quote_jacobian: e.jac,
        cash_jacobian: e.cash_jac,
        data_singular_values: svd.singular.clone(),
        effective_rank: rank,
        identifiable: rank == free.len(),
        condition_number: svd.condition(cfg.rank_tolerance),
        active_bounds,
        prior_used: cfg.prior_precision.iter().any(|p| *p > 0.0),
        branch_status: e.status,
        projected_gradient_inf_norm: pg,
        weighted_objective: e.objective,
        termination,
        converged: termination == JumpCalibrationTermination::ProjectedGradient,
        iterations,
        primal_rollbacks: work[0],
        transport_steps: work[1],
        validation_rollbacks: validation_work[0],
        refinement_quote_changes,
    })
}

#[derive(Clone, Debug)]
pub struct CbDeliveryOasBorrowConfig {
    pub initial: [f64; 2],
    pub bounds: [(f64, f64); 2],
    pub fixed: [Option<f64>; 2],
    pub scales: [f64; 2],
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub quote_tolerance: f64,
    pub rank_tolerance: f64,
    pub pide: JumpAfvPideConfig,
}
impl Default for CbDeliveryOasBorrowConfig {
    fn default() -> Self {
        Self {
            initial: [0.0; 2],
            bounds: [(-0.2, 0.5); 2],
            fixed: [None; 2],
            scales: [1.0; 2],
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            quote_tolerance: 1e-7,
            rank_tolerance: 1e-8,
            pide: JumpAfvPideConfig::default(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct CbDeliveryOasBorrowReport {
    pub liquidity_oas: f64,
    pub implied_delivery_borrow: f64,
    pub residuals: Vec<f64>,
    pub effective_rank: usize,
    pub data_singular_values: Vec<f64>,
    pub identifiable: bool,
    pub condition_number: f64,
    /// Exact local inverse only for a square, interior, exact fit. No robust/GN IFT claim.
    pub quote_sensitivities: Option<Vec<[f64; 2]>>,
    pub active_bounds: [bool; 2],
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub converged: bool,
    pub iterations: usize,
    pub primal_rollbacks: usize,
}

/// Additive checked controls for the OAS/borrow inverse.  The legacy config
/// remains unchanged so downstream struct literals continue to compile.
#[derive(Clone, Debug)]
pub struct CheckedCbDeliveryOasBorrowConfig {
    pub base: CbDeliveryOasBorrowConfig,
    pub max_condition: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub inverse_backward_tolerance: f64,
}

pub type CbDeliveryOasBorrowCheckedConfig = CheckedCbDeliveryOasBorrowConfig;

impl Default for CheckedCbDeliveryOasBorrowConfig {
    fn default() -> Self {
        Self {
            base: CbDeliveryOasBorrowConfig::default(),
            max_condition: 1.0e10,
            singular_absolute_tolerance: 1.0e-12,
            singular_relative_tolerance: 1.0e-10,
            inverse_backward_tolerance: 1.0e-9,
        }
    }
}

/// Checked sibling of [`solve_cb_delivery_oas_and_implied_borrow`].  Fit
/// diagnostics are always returned; only the published inverse is withheld
/// when the scaled SVD/backward-residual gates fail.
pub fn checked_solve_cb_delivery_oas_and_implied_borrow(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CheckedCbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    if !config.max_condition.is_finite()
        || config.max_condition <= 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance < 0.0
        || !config.singular_relative_tolerance.is_finite()
        || config.singular_relative_tolerance < 0.0
        || !config.inverse_backward_tolerance.is_finite()
        || config.inverse_backward_tolerance <= 0.0
    {
        return Err(delivery_fit_error("invalid checked OAS/borrow tolerances"));
    }
    let (mut report, quote_jacobian) =
        solve_cb_delivery_oas_and_implied_borrow_with_jacobian(rows, &config.base)?;
    let free: Vec<_> = (0..2).filter(|&j| config.base.fixed[j].is_none()).collect();
    if free.is_empty() || rows.len() != free.len() || !report.converged || !report.identifiable {
        report.quote_sensitivities = None;
        return Ok(report);
    }
    let sigma_max = report.data_singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = report.data_singular_values.last().copied().unwrap_or(0.0);
    let rank = report.effective_rank;
    let condition = if sigma_min > 0.0 {
        sigma_max / sigma_min
    } else {
        f64::INFINITY
    };
    let gate = rank == free.len()
        && sigma_min
            >= config.singular_absolute_tolerance + config.singular_relative_tolerance * sigma_max
        && condition.is_finite()
        && condition <= config.max_condition;
    let backward_residual = report
        .quote_sensitivities
        .as_ref()
        .and_then(|inverse| {
            if inverse.len() != free.len()
                || inverse
                    .iter()
                    .any(|row| row.iter().any(|value| !value.is_finite()))
                || quote_jacobian.len() != free.len()
                || quote_jacobian.iter().any(|row| row.len() != 2)
            {
                return None;
            }
            let jacobian: Vec<Vec<f64>> = quote_jacobian
                .iter()
                .map(|row| free.iter().map(|&j| row[j]).collect())
                .collect();
            if jacobian
                .iter()
                .any(|row| row.iter().any(|value| !value.is_finite()))
            {
                return None;
            }
            // The public sensitivities are stored one row per quote, with
            // parameter coordinates in each row.  Transpose that view to
            // obtain the conventional parameter-by-quote inverse R.
            let inverse_matrix: Vec<Vec<f64>> = (0..free.len())
                .map(|parameter| {
                    (0..free.len())
                        .map(|quote| inverse[quote][free[parameter]])
                        .collect()
                })
                .collect();
            let norm_inf = |matrix: &[Vec<f64>]| {
                matrix
                    .iter()
                    .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max)
            };
            let norm_j = norm_inf(&jacobian);
            let norm_r = norm_inf(&inverse_matrix);
            let denom = 1.0_f64.max(norm_j * norm_r);
            if !norm_j.is_finite() || !norm_r.is_finite() || !denom.is_finite() {
                return None;
            }
            let mut left = 0.0_f64;
            let mut right = 0.0_f64;
            for i in 0..free.len() {
                let left_row = (0..free.len())
                    .map(|j| {
                        let product = (0..free.len())
                            .map(|k| jacobian[i][k] * inverse_matrix[k][j])
                            .sum::<f64>();
                        (product - f64::from(i == j)).abs()
                    })
                    .sum::<f64>();
                let right_row = (0..free.len())
                    .map(|j| {
                        let product = (0..free.len())
                            .map(|k| inverse_matrix[i][k] * jacobian[k][j])
                            .sum::<f64>();
                        (product - f64::from(i == j)).abs()
                    })
                    .sum::<f64>();
                if !left_row.is_finite() || !right_row.is_finite() {
                    return None;
                }
                left = left.max(left_row);
                right = right.max(right_row);
            }
            Some(left.max(right) / denom)
        })
        .unwrap_or(f64::INFINITY);
    if !gate
        || !backward_residual.is_finite()
        || backward_residual > config.inverse_backward_tolerance
    {
        report.quote_sensitivities = None;
        return Ok(report);
    }
    report.condition_number = condition;
    report.effective_rank = rank;
    Ok(report)
}

pub fn solve_cb_delivery_oas_and_implied_borrow_checked(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CheckedCbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    checked_solve_cb_delivery_oas_and_implied_borrow(rows, config)
}

pub fn solve_cb_delivery_oas_and_implied_borrow(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    solve_cb_delivery_oas_and_implied_borrow_with_jacobian(rows, config).map(|(report, _)| report)
}

fn solve_cb_delivery_oas_and_implied_borrow_with_jacobian(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CbDeliveryOasBorrowConfig,
) -> Result<(CbDeliveryOasBorrowReport, Vec<Vec<f64>>), CbPricingError> {
    if !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || rows.iter().flat_map(|r| r.loadings).any(|l| {
            !matches!(
                (l.column, l.parameter),
                (0, DeliveryFitParameter::LiquidityOas) | (1, DeliveryFitParameter::DeliveryBorrow)
            )
        })
    {
        return Err(delivery_fit_error(
            "OAS/borrow solver accepts only declared spread columns",
        ));
    }
    let mut cfg = CbDeliveryCalibrationConfig {
        initial_shifts: config.initial.to_vec(),
        bounds: config.bounds.to_vec(),
        scales: config.scales.to_vec(),
        prior_center: vec![0.0; 2],
        prior_precision: vec![0.0; 2],
        max_iterations: config.max_iterations,
        gradient_tolerance: config.gradient_tolerance,
        rank_tolerance: config.rank_tolerance,
        pide: config.pide,
        ..Default::default()
    };
    for j in 0..2 {
        if let Some(x) = config.fixed[j] {
            if !x.is_finite() || x < config.bounds[j].0 || x > config.bounds[j].1 {
                return Err(delivery_fit_error("fixed spread outside bounds"));
            }
            cfg.bounds[j] = (x, x);
            cfg.initial_shifts[j] = x;
        }
    }
    let fit = calibrate_cb_delivery_clause_panel_joint(rows, &cfg)?;
    let free: Vec<_> = (0..2).filter(|&j| config.fixed[j].is_none()).collect();
    let interior = free.iter().all(|&j| !fit.active_bounds[j]);
    let exact = fit
        .standardized_residuals
        .iter()
        .all(|r| r.abs() <= config.quote_tolerance);
    let smooth = fit
        .branch_status
        .iter()
        .all(|s| *s == DeliveryDerivativeStatus::SmoothBranch);
    let quote_sensitivities = if exact
        && interior
        && smooth
        && fit.identifiable
        && rows.len() == free.len()
        && !free.is_empty()
    {
        let matrix: Vec<Vec<_>> = fit
            .quote_jacobian
            .iter()
            .map(|r| free.iter().map(|&j| r[j]).collect())
            .collect();
        let svd = DataSvd::new(&matrix);
        let singular = svd.singular_values();
        let sigma_max = singular.first().copied().unwrap_or(0.0);
        let sigma_min = singular.last().copied().unwrap_or(0.0);
        let condition = if sigma_min > 0.0 {
            sigma_max / sigma_min
        } else {
            f64::INFINITY
        };
        (svd.rank(config.rank_tolerance) == free.len()
            && sigma_min.is_finite()
            && sigma_max.is_finite()
            && condition.is_finite()
            && condition <= 1.0e12)
            .then(|| {
                (0..rows.len())
                    .map(|i| {
                        let mut rhs = vec![0.0; rows.len()];
                        rhs[i] = 1.0;
                        let x = svd.solve(&rhs, config.rank_tolerance);
                        let mut result = [0.0; 2];
                        for (k, &j) in free.iter().enumerate() {
                            result[j] = x[k];
                        }
                        result
                    })
                    .collect::<Vec<_>>()
            })
    } else {
        None
    };
    let report = CbDeliveryOasBorrowReport {
        liquidity_oas: fit.fitted_shifts[0],
        implied_delivery_borrow: fit.fitted_shifts[1],
        residuals: fit.standardized_residuals,
        effective_rank: fit.effective_rank,
        data_singular_values: fit.data_singular_values,
        identifiable: fit.identifiable,
        condition_number: fit.condition_number,
        quote_sensitivities,
        active_bounds: [fit.active_bounds[0], fit.active_bounds[1]],
        branch_status: fit.branch_status,
        converged: fit.converged && exact,
        iterations: fit.iterations,
        primal_rollbacks: fit.primal_rollbacks,
    };
    Ok((report, fit.quote_jacobian))
}

use crate::pide::{
    AhDeliveryConfig, CrossCurrencyDeliveryConfig, HybridDeliveryPideConfig,
    HybridDeliveryRiskParameter, HybridDeliveryTangentReport, HybridDeliveryTangentRequest,
    price_ah_dual_listed_cb_with_delivery_and_tangents,
    price_cross_currency_ccb_with_delivery_and_tangents,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridDeliveryFitParameter {
    FxFundingBasis,
    PrimaryVolatility,
    HVolatility,
    FxVolatility,
    PrimaryCarry,
    HCarry,
    ParallelHazard,
    MarketRecovery,
    PrimaryPendingRecovery,
    HPendingRecovery,
    LiquidityOas,
    PrimaryDeliveryBorrow,
    HDeliveryBorrow,
}

#[derive(Clone, Copy, Debug)]
pub struct HybridDeliveryParameterLoading {
    pub column: usize,
    pub parameter: HybridDeliveryFitParameter,
    pub coefficient: f64,
}

#[derive(Clone, Copy)]
pub enum HybridDeliveryPanelModel<'a> {
    RawAh {
        config: &'a crate::pide::AhRawAfxDeliveryConfig<'a>,
    },
    CrossCurrency {
        config: &'a CrossCurrencyDeliveryConfig<'a>,
        delivery: &'a ConversionDeliveryPolicy,
    },
    Ah {
        config: &'a AhDeliveryConfig<'a>,
    },
}

#[derive(Clone, Copy)]
pub struct HybridDeliveryOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: HybridDeliveryPanelModel<'a>,
    pub bracket: (f64, f64),
}

#[derive(Clone, Copy)]
pub struct CbHybridDeliveryPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: HybridDeliveryPanelModel<'a>,
    pub clauses: &'a DeliveryClauseConfig,
    pub quote: DeliveryFitQuote,
    pub loadings: &'a [HybridDeliveryParameterLoading],
    pub oas_reference: Option<HybridDeliveryOasReference<'a>>,
}

#[derive(Clone, Debug)]
pub struct CbHybridDeliveryCalibrationConfig {
    pub initial_shifts: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub scales: Vec<f64>,
    pub prior_center: Vec<f64>,
    pub prior_precision: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
    pub validate_refinement: bool,
}

#[derive(Clone, Debug)]
pub struct CbHybridDeliveryDecompositionConfig {
    // Coordinate order: FX funding basis, H pending borrow, liquidity OAS.
    pub initial: [f64; 3],
    pub bounds: [(f64, f64); 3],
    pub fixed: [Option<f64>; 3],
    pub scales: [f64; 3],
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub quote_tolerance: f64,
    pub rank_tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct CbHybridDeliveryDecompositionReport {
    pub fx_funding_basis_shift: f64,
    pub h_delivery_borrow_shift: f64,
    pub liquidity_oas_shift: f64,
    // Each quote contributes one vector in the coordinate order above.
    pub quote_sensitivities: Option<Vec<[f64; 3]>>,
    pub fit: CbDeliveryCalibrationReport,
}

impl Default for CbHybridDeliveryCalibrationConfig {
    fn default() -> Self {
        let c = CbDeliveryCalibrationConfig::default();
        Self {
            initial_shifts: c.initial_shifts,
            bounds: c.bounds,
            scales: c.scales,
            prior_center: c.prior_center,
            prior_precision: c.prior_precision,
            huber_delta: c.huber_delta,
            max_iterations: c.max_iterations,
            gradient_tolerance: c.gradient_tolerance,
            step_tolerance: c.step_tolerance,
            rank_tolerance: c.rank_tolerance,
            initial_damping: c.initial_damping,
            validate_refinement: false,
        }
    }
}
impl Default for CbHybridDeliveryDecompositionConfig {
    fn default() -> Self {
        Self {
            initial: [0.0; 3],
            bounds: [(-0.2, 0.5); 3],
            fixed: [None; 3],
            scales: [1.0; 3],
            max_iterations: 80,
            gradient_tolerance: 1e-10,
            step_tolerance: 1e-13,
            quote_tolerance: 1e-9,
            rank_tolerance: 1e-8,
        }
    }
}
impl CbHybridDeliveryCalibrationConfig {
    fn shared(&self) -> CbDeliveryCalibrationConfig {
        CbDeliveryCalibrationConfig {
            initial_shifts: self.initial_shifts.clone(),
            bounds: self.bounds.clone(),
            scales: self.scales.clone(),
            prior_center: self.prior_center.clone(),
            prior_precision: self.prior_precision.clone(),
            huber_delta: self.huber_delta,
            max_iterations: self.max_iterations,
            gradient_tolerance: self.gradient_tolerance,
            step_tolerance: self.step_tolerance,
            rank_tolerance: self.rank_tolerance,
            initial_damping: self.initial_damping,
            validate_refinement: self.validate_refinement,
            ..Default::default()
        }
    }
}
impl HybridDeliveryFitParameter {
    fn direction(self) -> (HybridDeliveryRiskParameter, f64) {
        use HybridDeliveryFitParameter as F;
        use HybridDeliveryRiskParameter as R;
        (
            match self {
                F::FxFundingBasis => R::ForeignParallelRate,
                F::PrimaryVolatility => R::PrimaryVolatility,
                F::HVolatility => R::HVolatility,
                F::FxVolatility => R::FxVolatility,
                F::PrimaryCarry => R::PrimaryCarry,
                F::HCarry => R::HCarry,
                F::ParallelHazard => R::ParallelHazard,
                F::MarketRecovery => R::MarketRecovery,
                F::PrimaryPendingRecovery => R::PrimaryPendingRecovery,
                F::HPendingRecovery => R::HPendingRecovery,
                F::LiquidityOas => R::LiquidityOas,
                F::PrimaryDeliveryBorrow => R::PrimaryDeliveryBorrow,
                F::HDeliveryBorrow => R::HDeliveryBorrow,
            },
            if self == F::FxFundingBasis { -1.0 } else { 1.0 },
        )
    }
}
fn hybrid_shifts(
    row: &CbHybridDeliveryPanelRow<'_>,
    x: &[f64],
) -> Vec<(HybridDeliveryFitParameter, f64)> {
    let mut sums: Vec<(HybridDeliveryFitParameter, f64)> = vec![];
    for l in row.loadings {
        let v = l.coefficient * x[l.column];
        if let Some((_, s)) = sums.iter_mut().find(|(p, _)| *p == l.parameter) {
            *s += v;
        } else {
            sums.push((l.parameter, v));
        }
    }
    sums
}
fn hybrid_trial_price(
    row: &CbHybridDeliveryPanelRow<'_>,
    shifts: &[(HybridDeliveryFitParameter, f64)],
    parameters: &[HybridDeliveryRiskParameter],
    refine: bool,
) -> Result<HybridDeliveryTangentReport, CbPricingError> {
    use HybridDeliveryFitParameter::*;
    let get = |p| {
        shifts
            .iter()
            .find(|(q, _)| *q == p)
            .map_or(0.0, |(_, v)| *v)
    };
    let mut m = row.market.clone();
    let vol = m
        .equity_surface
        .as_mut()
        .ok_or_else(|| delivery_fit_error("missing primary volatility"))?;
    vol.flat_volatility += get(PrimaryVolatility);
    let (_, shifted) = jump_fit_market(
        zero_jump(),
        &m,
        &[
            JumpRiskParameter::ParallelHazard,
            JumpRiskParameter::ParallelBorrow,
            JumpRiskParameter::Recovery,
        ],
        &[
            get(ParallelHazard),
            get(PrimaryCarry),
            m.credit_recovery
                .unwrap_or(row.contract.spec.spec.default_terms.recovery_rate)
                + get(MarketRecovery),
        ],
    )?;
    m = shifted;
    let policy =
        |p: &ConversionDeliveryPolicy, v: f64, requested: bool| -> Result<_, CbPricingError> {
            let mut p = *p;
            if requested {
                match &mut p.default_settlement {
                    PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => *r += v,
                    _ => {
                        return Err(delivery_fit_error(
                            "pending recovery loading requires an election-recovery policy",
                        ));
                    }
                }
            }
            Ok(p)
        };
    let curve = |c: &ql_curves::DiscountCurve<f64>| {
        let mut c = c.clone();
        for (t, d) in c.times.iter().zip(&mut c.discounts) {
            *d *= (get(FxFundingBasis) * t).exp();
        }
        c
    };
    let numerical = |n: &HybridDeliveryPideConfig| -> Result<_, CbPricingError> {
        let mut n = n.clone();
        if refine {
            n.primary_nodes = n
                .primary_nodes
                .checked_mul(2)
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
            n.secondary_nodes = n
                .secondary_nodes
                .checked_mul(2)
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
            n.time_steps = n
                .time_steps
                .checked_mul(2)
                .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
        }
        Ok(n)
    };
    let spreads = |mut s: DeliverySpreads| {
        s.liquidity_oas += get(LiquidityOas);
        s.pending_borrow_shift += get(PrimaryDeliveryBorrow);
        s
    };
    let request = HybridDeliveryTangentRequest { parameters };
    let primary_requested = shifts.iter().any(|(p, _)| *p == PrimaryPendingRecovery);
    match row.model {
        HybridDeliveryPanelModel::CrossCurrency {
            config: c,
            delivery,
        } => {
            if shifts.iter().any(|(p, _)| {
                matches!(p, HVolatility | HCarry | HPendingRecovery | HDeliveryBorrow)
            }) {
                return Err(delivery_fit_error("H loading on cross-currency row"));
            }
            let foreign = curve(c.foreign_discount_curve);
            let n = numerical(c.numerics)?;
            let p = policy(delivery, get(PrimaryPendingRecovery), primary_requested)?;
            let c = CrossCurrencyDeliveryConfig {
                foreign_discount_curve: &foreign,
                fx_volatility: c.fx_volatility + get(FxVolatility),
                spreads: spreads(c.spreads),
                numerics: &n,
                fx_spot_dom_per_for: c.fx_spot_dom_per_for,
                equity_fx_correlation: c.equity_fx_correlation,
                conversion_fx_dom_per_for: c.conversion_fx_dom_per_for,
                fx_settlement: c.fx_settlement,
                schedule: c.schedule,
            };
            price_cross_currency_ccb_with_delivery_and_tangents(
                row.contract,
                &m,
                &c,
                &p,
                row.clauses,
                &request,
            )
        }
        HybridDeliveryPanelModel::Ah { config: c } => {
            let foreign = curve(c.hkd_discount_curve);
            let mut carry = c.h_carry_curve.clone();
            for v in &mut carry.values {
                *v += get(HCarry);
            }
            let n = numerical(c.numerics)?;
            let a = policy(c.a_delivery, get(PrimaryPendingRecovery), primary_requested)?;
            let h = policy(
                c.h_delivery,
                get(HPendingRecovery),
                shifts.iter().any(|(p, _)| *p == HPendingRecovery),
            )?;
            let c = AhDeliveryConfig {
                h_spot_hkd: c.h_spot_hkd,
                h_volatility: c.h_volatility + get(HVolatility),
                h_carry_curve: &carry,
                hkd_discount_curve: &foreign,
                fx_spot_cny_per_hkd: c.fx_spot_cny_per_hkd,
                fx_volatility: c.fx_volatility + get(FxVolatility),
                correlations: c.correlations,
                h_conversion_terms: c.h_conversion_terms,
                h_corporate_actions: c.h_corporate_actions,
                choice: c.choice,
                h_fx_settlement: c.h_fx_settlement,
                a_schedule: c.a_schedule,
                h_schedule: c.h_schedule,
                a_delivery: &a,
                h_delivery: &h,
                spreads: spreads(c.spreads),
                h_delivery_borrow: c.h_delivery_borrow + get(HDeliveryBorrow),
                numerics: &n,
            };
            price_ah_dual_listed_cb_with_delivery_and_tangents(
                row.contract,
                &m,
                &c,
                row.clauses,
                &request,
            )
        }
        HybridDeliveryPanelModel::RawAh { config: c } => {
            let foreign = curve(c.hkd_discount_curve);
            let mut carry = c.h_carry_curve.clone();
            for v in &mut carry.values {
                *v += get(HCarry);
            }
            let mut n = c.numerics.clone();
            n.validate_refinement = false;
            if refine {
                for axis in &mut n.nodes {
                    *axis = axis
                        .checked_mul(2)
                        .and_then(|n| n.checked_sub(1))
                        .ok_or_else(|| delivery_fit_error("raw refinement overflow"))?;
                }
                n.time_steps_per_year = n
                    .time_steps_per_year
                    .checked_mul(2)
                    .ok_or_else(|| delivery_fit_error("raw refinement time overflow"))?;
            }
            let a = policy(c.a_delivery, get(PrimaryPendingRecovery), primary_requested)?;
            let h = policy(
                c.h_delivery,
                get(HPendingRecovery),
                shifts.iter().any(|(p, _)| *p == HPendingRecovery),
            )?;
            let c = crate::pide::AhRawAfxDeliveryConfig {
                h_spot_hkd: c.h_spot_hkd,
                h_volatility: c.h_volatility + get(HVolatility),
                h_carry_curve: &carry,
                hkd_discount_curve: &foreign,
                fx_spot_cny_per_hkd: c.fx_spot_cny_per_hkd,
                fx_volatility: c.fx_volatility + get(FxVolatility),
                correlations: c.correlations,
                h_conversion_terms: c.h_conversion_terms,
                h_corporate_actions: c.h_corporate_actions,
                choice: c.choice,
                h_fx_settlement: c.h_fx_settlement,
                a_schedule: c.a_schedule,
                h_schedule: c.h_schedule,
                a_delivery: &a,
                h_delivery: &h,
                spreads: spreads(c.spreads),
                h_delivery_borrow: c.h_delivery_borrow + get(HDeliveryBorrow),
                numerics: &n,
            };
            let r = crate::pide::price_ah_raw_afx_delivery_with_tangents(
                row.contract,
                &m,
                &c,
                row.clauses,
                &request,
            )?;
            let price_tangents = r
                .sensitivities
                .iter()
                .map(|s| {
                    s.price.ok_or_else(|| {
                        delivery_fit_error("raw panel direction unavailable on this support chart")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let cash_component_tangents = r
                .sensitivities
                .iter()
                .map(|s| {
                    s.cash_component
                        .ok_or_else(|| delivery_fit_error("raw panel cash direction unavailable"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(HybridDeliveryTangentReport {
                valuation: r.valuation,
                parameters: parameters.to_vec(),
                price_tangents,
                cash_component_tangents,
                derivative_status: r.sensitivities.iter().map(|s| s.status).collect(),
                legal_states: r.legal_states,
                primal_rollbacks: r.primal_rollbacks,
                transport_steps: r.transport_steps,
                peak_working_cells: r.peak_working_cells,
            })
        }
    }
}
fn hybrid_native_quote(
    row: &CbHybridDeliveryPanelRow<'_>,
    price: f64,
    work: &mut [usize; 2],
) -> Result<(f64, f64), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((price, 1.0));
    };
    if quote.convention != QuoteConvention::Oas {
        let policy = ConversionDeliveryPolicy {
            ..match row.model {
                HybridDeliveryPanelModel::CrossCurrency { delivery, .. } => *delivery,
                HybridDeliveryPanelModel::Ah { config } => *config.a_delivery,
                HybridDeliveryPanelModel::RawAh { config } => *config.a_delivery,
            }
        };
        let r = CbDeliveryPanelRow {
            contract: row.contract,
            market: row.market,
            jumps: None,
            delivery: &policy,
            clauses: row.clauses,
            claim: DeliveryPanelClaim::LiveConvertible,
            quote: row.quote,
            spreads: DeliverySpreads::default(),
            loadings: &[],
            oas_reference: None,
        };
        return delivery_native_quote(&r, &CbDeliveryCalibrationConfig::default(), price, work);
    }
    let reference = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("OAS quote requires immutable hybrid reference"))?;
    let (mut lo, mut hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(delivery_fit_error("invalid hybrid OAS bracket"));
    }
    let reference_row = CbHybridDeliveryPanelRow {
        market: reference.market,
        model: reference.model,
        ..*row
    };
    let mut value_at = |z| -> Result<f64, CbPricingError> {
        let r = hybrid_trial_price(
            &reference_row,
            &[(HybridDeliveryFitParameter::LiquidityOas, z)],
            &[],
            false,
        )?;
        work[0] += r.primal_rollbacks;
        work[1] += r.transport_steps;
        Ok(r.valuation.model_price - price)
    };
    let mut left = value_at(lo)?;
    if left * value_at(hi)? > 0.0 {
        return Err(delivery_fit_error("hybrid OAS target outside bracket"));
    }
    for _ in 0..90 {
        let mid = (lo + hi) * 0.5;
        let f = value_at(mid)?;
        if f.abs() < 1e-12 || hi - lo < 1e-14 {
            let r = hybrid_trial_price(
                &reference_row,
                &[(HybridDeliveryFitParameter::LiquidityOas, mid)],
                &[HybridDeliveryRiskParameter::LiquidityOas],
                false,
            )?;
            work[0] += r.primal_rollbacks;
            work[1] += r.transport_steps;
            let slope = r.price_tangents[0];
            if !slope.is_finite() || slope >= -1e-12 {
                return Err(delivery_fit_error(
                    "singular/nonmonotone hybrid OAS reference",
                ));
            }
            return Ok((mid, 1.0 / slope));
        }
        if f.signum() == left.signum() {
            lo = mid;
            left = f;
        } else {
            hi = mid;
        }
    }
    Err(CbPricingError::Solver(
        "hybrid OAS iterations exhausted".into(),
    ))
}
fn hybrid_evaluate(
    rows: &[CbHybridDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
    x: &[f64],
    refine: bool,
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let n = x.len();
    let mut e = DeliveryEvaluation {
        quotes: vec![],
        residuals: vec![],
        cash: vec![],
        jac: vec![],
        cash_jac: vec![],
        data: vec![],
        robust: vec![],
        status: vec![],
        objective: 0.0,
    };
    let mut losses = vec![];
    for row in rows {
        let shifts = hybrid_shifts(row, x);
        let parameters: Vec<_> = shifts.iter().map(|(p, _)| p.direction().0).collect();
        let r = hybrid_trial_price(row, &shifts, &parameters, refine)?;
        work[0] += r.primal_rollbacks;
        work[1] += r.transport_steps;
        let (quote, slope) = hybrid_native_quote(row, r.valuation.model_price, work)?;
        let (target, weight, scale) = row.quote.data();
        let residual = (quote - target) / scale;
        let mut jac = vec![0.0; n];
        let mut cash = jac.clone();
        for l in row.loadings {
            let (p, sign) = l.parameter.direction();
            let k = parameters.iter().position(|q| *q == p).unwrap();
            jac[l.column] += slope * r.price_tangents[k] * sign * l.coefficient;
            cash[l.column] += r.cash_component_tangents[k] * sign * l.coefficient;
        }
        let delta = cfg.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > delta {
            delta / residual.abs()
        } else {
            1.0
        };
        losses.push(weight * huber_loss(residual, delta));
        e.data.push(
            jac.iter()
                .zip(&cfg.scales)
                .map(|(j, a)| weight.sqrt() * j * a / scale)
                .collect(),
        );
        e.quotes.push(quote);
        e.residuals.push(residual);
        e.cash.push(r.valuation.bond_floor);
        e.jac.push(jac);
        e.cash_jac.push(cash);
        e.robust.push(robust);
        e.status.push(r.derivative_status.iter().copied().fold(
            DeliveryDerivativeStatus::SmoothBranch,
            merge_delivery_status,
        ));
    }
    losses.extend((0..n).map(|j| {
        prior_loss(
            x[j],
            cfg.prior_center[j],
            cfg.prior_precision[j],
            cfg.scales[j],
        )
    }));
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite() || e.data.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
}

#[allow(clippy::needless_range_loop)]
pub fn calibrate_cb_cross_currency_ah_delivery_panel_joint(
    rows: &[CbHybridDeliveryPanelRow<'_>],
    config: &CbHybridDeliveryCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let cfg = config.shared();
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &cfg)?;
    if rows
        .len()
        .checked_mul(cfg.initial_shifts.len().max(1))
        .is_none_or(|n| n > 1_000_000)
    {
        return Err(CbPricingError::ResourceLimit("hybrid panel storage".into()));
    }
    if !quotes.iter().any(|q| q.data().1 > 0.0) {
        return Err(delivery_fit_error("empty hybrid data information"));
    }
    let mut admission_work = [0usize; 2];
    for row in rows {
        let (target, weight, scale) = row.quote.data();
        if !target.is_finite()
            || !weight.is_finite()
            || weight < 0.0
            || !scale.is_finite()
            || scale <= 0.0
            || row
                .loadings
                .iter()
                .any(|l| l.column >= cfg.initial_shifts.len() || !l.coefficient.is_finite())
        {
            return Err(delivery_fit_error("invalid hybrid row/quote/loading"));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = row.quote {
            validate_joint_quote(&quote, &CbCalibrationObjective::default())?;
        }
        // Aggregate duplicate loadings before taking each physical parameter's box extrema.
        let base = hybrid_shifts(row, &vec![0.0; cfg.initial_shifts.len()]);
        let mut low = base.clone();
        let mut high = base;
        for (low_entry, high_entry) in low.iter_mut().zip(high.iter_mut()) {
            for j in 0..cfg.initial_shifts.len() {
                let a: f64 = row
                    .loadings
                    .iter()
                    .filter(|l| l.parameter == low_entry.0 && l.column == j)
                    .map(|l| l.coefficient)
                    .sum();
                low_entry.1 += (a * cfg.bounds[j].0).min(a * cfg.bounds[j].1);
                high_entry.1 += (a * cfg.bounds[j].0).max(a * cfg.bounds[j].1);
            }
        }
        for shifts in [&low, &high] {
            let priced = hybrid_trial_price(row, shifts, &[], false)?;
            admission_work[0] += priced.primal_rollbacks;
            admission_work[1] += priced.transport_steps;
        }
        // Negative H/FX covariance can put the largest product volatility at mixed corners.
        for p in [
            HybridDeliveryFitParameter::HVolatility,
            HybridDeliveryFitParameter::FxVolatility,
        ] {
            let mut mixed = low.clone();
            if let Some(k) = mixed.iter().position(|(q, _)| *q == p) {
                mixed[k].1 = high[k].1;
                let priced = hybrid_trial_price(row, &mixed, &[], false)?;
                admission_work[0] += priced.primal_rollbacks;
                admission_work[1] += priced.transport_steps;
            }
        }
    }
    let mut fit = bounded_delivery_fit(&quotes, &cfg, |x, refine, work| {
        hybrid_evaluate(rows, &cfg, x, refine, work)
    })?;
    fit.primal_rollbacks += admission_work[0];
    fit.transport_steps += admission_work[1];
    Ok(fit)
}

pub fn solve_cb_delivery_fx_basis_h_borrow_and_oas(
    rows: &[CbHybridDeliveryPanelRow<'_>],
    config: &CbHybridDeliveryDecompositionConfig,
) -> Result<CbHybridDeliveryDecompositionReport, CbPricingError> {
    use HybridDeliveryFitParameter::*;
    if !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || rows.iter().flat_map(|r| r.loadings).any(|l| {
            !matches!(
                (l.column, l.parameter),
                (0, FxFundingBasis) | (1, HDeliveryBorrow) | (2, LiquidityOas)
            )
        })
    {
        return Err(delivery_fit_error(
            "three-spread solver requires basis/H-borrow/OAS columns",
        ));
    }
    let mut cfg = CbHybridDeliveryCalibrationConfig {
        initial_shifts: config.initial.to_vec(),
        bounds: config.bounds.to_vec(),
        scales: config.scales.to_vec(),
        prior_center: vec![0.0; 3],
        prior_precision: vec![0.0; 3],
        max_iterations: config.max_iterations,
        gradient_tolerance: config.gradient_tolerance,
        step_tolerance: config.step_tolerance,
        rank_tolerance: config.rank_tolerance,
        ..Default::default()
    };
    for j in 0..3 {
        if let Some(x) = config.fixed[j] {
            if !x.is_finite() || x < config.bounds[j].0 || x > config.bounds[j].1 {
                return Err(delivery_fit_error("fixed hybrid spread outside bounds"));
            }
            cfg.bounds[j] = (x, x);
            cfg.initial_shifts[j] = x;
        }
    }
    let fit = calibrate_cb_cross_currency_ah_delivery_panel_joint(rows, &cfg)?;
    let free: Vec<_> = (0..3)
        .filter(|&j| cfg.bounds[j].0 < cfg.bounds[j].1)
        .collect();
    let exact = fit.converged
        && fit
            .standardized_residuals
            .iter()
            .all(|r| r.abs() <= config.quote_tolerance);
    let inverse = if exact
        && rows.len() == free.len()
        && !free.is_empty()
        && free.iter().all(|&j| !fit.active_bounds[j])
        && fit
            .branch_status
            .iter()
            .all(|s| *s == DeliveryDerivativeStatus::SmoothBranch)
    {
        let matrix: Vec<Vec<_>> = fit
            .quote_jacobian
            .iter()
            .map(|r| free.iter().map(|&j| r[j]).collect())
            .collect();
        let svd = DataSvd::new(&matrix);
        (svd.rank(config.rank_tolerance) == free.len()).then(|| {
            (0..rows.len())
                .map(|i| {
                    let mut rhs = vec![0.0; rows.len()];
                    rhs[i] = 1.0;
                    let x = svd.solve(&rhs, config.rank_tolerance);
                    let mut v = [0.0; 3];
                    for (k, &j) in free.iter().enumerate() {
                        v[j] = x[k];
                    }
                    v
                })
                .collect()
        })
    } else {
        None
    };
    Ok(CbHybridDeliveryDecompositionReport {
        fx_funding_basis_shift: fit.fitted_shifts[0],
        h_delivery_borrow_shift: fit.fitted_shifts[1],
        liquidity_oas_shift: fit.fitted_shifts[2],
        quote_sensitivities: inverse,
        fit,
    })
}

impl DataSvd {
    /// Derivative of the fixed-rank minimum-norm least-squares solution. The
    /// residual and nullspace terms matter for moving regression designs.
    pub(crate) fn differentiate(
        &self,
        rows: &[Vec<f64>],
        rhs: &[f64],
        drows: &[Vec<f64>],
        drhs: &[f64],
        tolerance: f64,
    ) -> Vec<f64> {
        let c = self.solve(rhs, tolerance);
        let rank = self.rank(tolerance);
        let n = c.len();
        let residual: Vec<_> = rows
            .iter()
            .zip(rhs)
            .map(|(b, y)| y - b.iter().zip(&c).map(|(x, c)| x * c).sum::<f64>())
            .collect();
        let dy: Vec<_> = drows
            .iter()
            .zip(drhs)
            .map(|(b, y)| y - b.iter().zip(&c).map(|(x, c)| x * c).sum::<f64>())
            .collect();
        let mut dc = self.solve(&dy, tolerance);
        let g: Vec<f64> = (0..n)
            .map(|j| drows.iter().zip(&residual).map(|(b, r)| b[j] * r).sum())
            .collect();
        let mut dual = vec![0.0; rows.len()];
        for k in 0..rank {
            let vg = self.right[k]
                .iter()
                .zip(&g)
                .map(|(v, g)| v * g)
                .sum::<f64>()
                / self.singular[k].powi(2);
            let vc = self.right[k]
                .iter()
                .zip(&c)
                .map(|(v, c)| v * c)
                .sum::<f64>()
                / self.singular[k];
            for j in 0..n {
                dc[j] += self.right[k][j] * vg;
            }
            for (u, l) in dual.iter_mut().zip(&self.left[k]) {
                *u += l * vc;
            }
        }
        let null: Vec<f64> = (0..n)
            .map(|j| drows.iter().zip(&dual).map(|(b, u)| b[j] * u).sum())
            .collect();
        for right in self.right.iter().skip(rank) {
            let v = right.iter().zip(&null).map(|(v, n)| v * n).sum::<f64>();
            for j in 0..n {
                dc[j] += right[j] * v;
            }
        }
        dc
    }
}

impl DataSvd {
    pub(crate) fn rank_changes(&self, drows: &[Vec<f64>], tolerance: f64) -> bool {
        let rank = self.rank(tolerance);
        let scale = drows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return false;
        }
        for v in &self.right[rank..] {
            let mut image: Vec<f64> = drows
                .iter()
                .map(|r| r.iter().zip(v).map(|(x, v)| x * v).sum())
                .collect();
            for u in &self.left[..rank] {
                let projection = image.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
                for (a, b) in image.iter_mut().zip(u) {
                    *a -= projection * b;
                }
            }
            if image.iter().fold(0.0_f64, |a, b| a.hypot(*b))
                > 1e-8 * scale * (drows.len() as f64).sqrt()
            {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
pub struct AhRawAfxOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub config: &'a crate::pide::AhRawAfxDeliveryConfig<'a>,
    pub bracket: (f64, f64),
}
#[derive(Clone, Copy)]
pub struct CbAhRawAfxPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub config: &'a crate::pide::AhRawAfxDeliveryConfig<'a>,
    pub clauses: &'a DeliveryClauseConfig,
    pub quote: DeliveryFitQuote,
    pub loadings: &'a [HybridDeliveryParameterLoading],
    pub oas_reference: Option<AhRawAfxOasReference<'a>>,
}
pub fn calibrate_cb_ah_raw_afx_delivery_panel_joint(
    rows: &[CbAhRawAfxPanelRow<'_>],
    config: &CbHybridDeliveryCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let rows: Vec<_> = rows
        .iter()
        .map(|r| CbHybridDeliveryPanelRow {
            contract: r.contract,
            market: r.market,
            model: HybridDeliveryPanelModel::RawAh { config: r.config },
            clauses: r.clauses,
            quote: r.quote,
            loadings: r.loadings,
            oas_reference: r.oas_reference.map(|o| HybridDeliveryOasReference {
                market: o.market,
                model: HybridDeliveryPanelModel::RawAh { config: o.config },
                bracket: o.bracket,
            }),
        })
        .collect();
    calibrate_cb_cross_currency_ah_delivery_panel_joint(&rows, config)
}

/// Local scalar diagnostics require an analytic/AD score slope, never a bracket range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarCalibrationCondition {
    Available {
        spectral_condition: f64,
        absolute_inverse_response: f64,
    },
    Unavailable,
    Singular,
}
pub fn scalar_calibration_condition(
    analytic_score_slope: Option<f64>,
) -> Result<ScalarCalibrationCondition, CbPricingError> {
    let Some(slope) = analytic_score_slope else {
        return Ok(ScalarCalibrationCondition::Unavailable);
    };
    if !slope.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    if slope == 0.0 {
        return Ok(ScalarCalibrationCondition::Singular);
    }
    let response = 1.0 / slope.abs();
    if !response.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(ScalarCalibrationCondition::Available {
        spectral_condition: 1.0,
        absolute_inverse_response: response,
    })
}

fn checked_scalar_result(
    mut result: CalibrationResult,
    loss: RobustLoss,
) -> Result<CalibrationResult, CbPricingError> {
    if result.diagnostics.residuals.iter().any(|r| !r.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    if loss == RobustLoss::Huber && result.diagnostics.residuals.iter().all(|r| r.abs() >= 1.0) {
        result.diagnostics.jacobian_rank = 0;
        result.diagnostics.condition_number = f64::INFINITY;
        result.diagnostics.message =
            "flat saturated Huber score; scalar parameter is not locally identified".into();
    } else if result.diagnostics.residuals.iter().any(|r| r.abs() > 1e-10) {
        result.diagnostics.message="signed-score compromise, not quote-by-quote agreement; absolute local response requires an analytic slope".into();
    }
    Ok(result)
}
