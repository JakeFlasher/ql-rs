use super::joint_and_svd::{
    CbCalibrationHessian, JointFitSettings, analytic_afv_compatible, jacobian_spectrum,
    joint_evaluation, joint_quote_sensitivities, ordered_sum, solve_joint_lm, underidentified,
};
use crate::afv::{AfvPdeConfig, AfvPdeIftGreeksReport, price_afv_pde_with_ift_from_origin};
use crate::analytics::accrued_interest_per_100;
use crate::diagnostics::DiagnosticsRequest;
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use crate::risk::{CbModel, CbPricingRequest, RiskRequest, try_price_cb};
use ql_credit::SurvivalProbabilityCurve;
use ql_math::brent_solve;
use serde::{Deserialize, Serialize};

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
pub(super) struct JointEvaluation {
    pub(super) jacobian: Option<Vec<[f64; 2]>>,
    pub(super) model_prices: Vec<f64>,
    pub(super) residuals: Vec<f64>,
    pub(super) weights: Vec<f64>,
    pub(super) curvature_weights: Vec<f64>,
    pub(super) weighted_objective: f64,
}

pub(super) fn calibration_pricing_request(model: CbModel) -> CbPricingRequest {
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

pub(super) fn quote_price_slope(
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

pub(super) fn validate_joint_quote(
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

pub(super) fn assemble_normal_equations(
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

pub(super) fn calibration_base_volatility(
    market: &ConvertibleMarketSnapshot,
) -> Result<f64, CbPricingError> {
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
