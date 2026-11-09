use crate::afv::{
    AfvPdeConfig, AfvPdeIftGreeksReport, price_afv_pde_with_ift_greeks,
    price_afv_pde_with_ift_greeks_and_bond_vega,
};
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
struct JointEvaluation {
    jacobian: Option<Vec<[f64; 2]>>,
    model_prices: Vec<f64>,
    residuals: Vec<f64>,
    weights: Vec<f64>,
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
            return Ok(CalibrationResult {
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
                    message: "quote already matches base model".into(),
                },
            });
        }
        let (parameter, low, high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            -0.5,
            0.5,
            "calibration objective returned a non-finite value",
        )?;
        let model_price = try_price_cb(
            contract,
            &apply_oas_shift(market, parameter, objective.oas_shift_mode),
            &base_request,
        )?
        .model_price;
        let residual = quotes
            .iter()
            .map(|quote| {
                let model = match quote.convention {
                    QuoteConvention::Oas => parameter,
                    _ => model_quote_value_with_market(
                        contract,
                        &apply_oas_shift(market, parameter, objective.oas_shift_mode),
                        model_price,
                        quote.convention,
                    )
                    .unwrap_or(f64::NAN),
                };
                robust_weighted_residual(model - quote.target, quote, objective)
            })
            .sum::<f64>()
            / quotes.len() as f64;
        Ok(CalibrationResult {
            parameter,
            model_price,
            residual,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 1,
                quote_count: quotes.len(),
                jacobian_rank: 1,
                condition_number: (high - low).abs().recip().min(1e12),
                residuals: quotes
                    .iter()
                    .map(|quote| {
                        let model = match quote.convention {
                            QuoteConvention::Oas => parameter,
                            _ => model_quote_value_with_market(
                                contract,
                                &apply_oas_shift(market, parameter, objective.oas_shift_mode),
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
        })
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
            let bumped = bump_volatility(market, volatility);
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
            return Ok(CalibrationResult {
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
                    message: "quote already matches base model".into(),
                },
            });
        }
        let (parameter, low, high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            1e-5,
            3.0,
            "volatility objective returned a non-finite value",
        )?;
        let bumped_market = bump_volatility(market, parameter);
        let model_price = try_price_cb(contract, &bumped_market, &base_request)?.model_price;
        let raw_residual = if quote.convention == QuoteConvention::Oas {
            model_price - target_dirty
        } else {
            model_quote_value_with_market(contract, &bumped_market, model_price, quote.convention)?
                - quote.target
        };
        let residual = robust_weighted_residual(raw_residual, quote, objective);
        Ok(CalibrationResult {
            parameter,
            model_price,
            residual,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 1,
                quote_count: 1,
                jacobian_rank: 1,
                condition_number: (high - low).abs().recip().min(1e12),
                residuals: vec![raw_residual],
                message: "one-dimensional implied volatility solved with bracketed root".into(),
            },
        })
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
        let mut objective_fn = |volatility: f64| {
            quotes
                .iter()
                .map(|quote| {
                    let bumped = bump_volatility(market, volatility);
                    let residual = try_price_cb(contract, &bumped, &base_request)
                        .ok()
                        .and_then(|report| {
                            if quote.convention == QuoteConvention::Oas {
                                let quote_market =
                                    apply_oas_shift(market, quote.target, objective.oas_shift_mode);
                                try_price_cb(contract, &quote_market, &base_request)
                                    .ok()
                                    .map(|target_report| {
                                        report.model_price - target_report.model_price
                                    })
                            } else {
                                model_quote_value_with_market(
                                    contract,
                                    &bumped,
                                    report.model_price,
                                    quote.convention,
                                )
                                .ok()
                                .map(|model| model - quote.target)
                            }
                        })
                        .unwrap_or(f64::NAN);
                    robust_weighted_residual(residual, quote, objective)
                })
                .sum::<f64>()
                / quotes.len() as f64
        };
        let base_volatility = market
            .equity_surface
            .as_ref()
            .map_or(0.0, |surface| surface.flat_volatility);
        let zero = objective_fn(base_volatility);
        if zero.is_finite() && zero.abs() <= 1e-10 {
            return Ok(CalibrationResult {
                parameter: base_volatility,
                model_price: base_dirty,
                residual: zero,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: quotes.len(),
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: quotes
                        .iter()
                        .map(|quote| {
                            if quote.convention == QuoteConvention::Oas {
                                let quote_market =
                                    apply_oas_shift(market, quote.target, objective.oas_shift_mode);
                                let target_dirty =
                                    try_price_cb(contract, &quote_market, &base_request)
                                        .map(|report| report.model_price)
                                        .unwrap_or(f64::NAN);
                                base_dirty - target_dirty
                            } else {
                                model_quote_value_with_market(
                                    contract,
                                    market,
                                    base_dirty,
                                    quote.convention,
                                )
                                .unwrap_or(f64::NAN)
                                    - quote.target
                            }
                        })
                        .collect(),
                    message: "quotes already match base model".into(),
                },
            });
        }
        let (parameter, low, high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            1e-5,
            3.0,
            "volatility objective returned a non-finite value",
        )?;
        let model_price =
            try_price_cb(contract, &bump_volatility(market, parameter), &base_request)?.model_price;
        let residual = quotes
            .iter()
            .map(|quote| {
                let (model_value, target) = if quote.convention == QuoteConvention::Oas {
                    let quote_market =
                        apply_oas_shift(market, quote.target, objective.oas_shift_mode);
                    let bumped_price =
                        try_price_cb(contract, &bump_volatility(market, parameter), &base_request)
                            .map(|report| report.model_price)
                            .unwrap_or(f64::NAN);
                    let target_price = try_price_cb(contract, &quote_market, &base_request)
                        .map(|report| report.model_price)
                        .unwrap_or(f64::NAN);
                    (bumped_price, target_price)
                } else {
                    (
                        model_quote_value_with_market(
                            contract,
                            &bump_volatility(market, parameter),
                            model_price,
                            quote.convention,
                        )
                        .unwrap_or(f64::NAN),
                        quote.target,
                    )
                };
                robust_weighted_residual(model_value - target, quote, objective)
            })
            .sum::<f64>()
            / quotes.len() as f64;
        Ok(CalibrationResult {
            parameter,
            model_price,
            residual,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 1,
                quote_count: quotes.len(),
                jacobian_rank: 1,
                condition_number: (high - low).abs().recip().min(1e12),
                residuals: quotes
                    .iter()
                    .map(|quote| {
                        if quote.convention == QuoteConvention::Oas {
                            let quote_market =
                                apply_oas_shift(market, quote.target, objective.oas_shift_mode);
                            let bumped_price = try_price_cb(
                                contract,
                                &bump_volatility(market, parameter),
                                &base_request,
                            )
                            .map(|report| report.model_price)
                            .unwrap_or(f64::NAN);
                            let target_price = try_price_cb(contract, &quote_market, &base_request)
                                .map(|report| report.model_price)
                                .unwrap_or(f64::NAN);
                            bumped_price - target_price
                        } else {
                            model_quote_value_with_market(
                                contract,
                                &bump_volatility(market, parameter),
                                model_price,
                                quote.convention,
                            )
                            .unwrap_or(f64::NAN)
                                - quote.target
                        }
                    })
                    .collect(),
                message: "multi-quote implied volatility solved with bracketed root".into(),
            },
        })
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
            return Ok(CalibrationResult {
                parameter: base_jdcev.hazard_equity_elasticity,
                model_price,
                residual: base_value,
                diagnostics: CalibrationDiagnostics {
                    parameter_count: 1,
                    quote_count: 1,
                    jacobian_rank: 1,
                    condition_number: 1.0,
                    residuals: vec![base_value],
                    message: "quote already matches base JDCEV elasticity".into(),
                },
            });
        }
        let (parameter, low, high) = solve_bracketed_1d_calibration(
            &mut objective_fn,
            -4.0,
            0.0,
            "JDCEV elasticity objective returned a non-finite value",
        )?;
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
        Ok(CalibrationResult {
            parameter,
            model_price: report.model_price,
            residual,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 1,
                quote_count: 1,
                jacobian_rank: 1,
                condition_number: (high - low).abs().recip().min(1e12),
                residuals: vec![residual],
                message: "one-dimensional implied JDCEV elasticity solved with bracketed root"
                    .into(),
            },
        })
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

    /// Bounded sequential two-parameter calibration. The first quote anchors
    /// discount/OAS and the second anchors volatility; explicit ordering keeps
    /// the solver deterministic and rejects underdetermined inputs.
    pub fn joint_two_parameter(
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        model: CbModel,
        quotes: &[CalibrationQuote],
        objective: &CbCalibrationObjective,
    ) -> Result<JointCalibrationResult, CbPricingError> {
        if quotes.len() < 2 {
            return Err(CbPricingError::InvalidRequest(
                "joint calibration requires at least two independent quotes".into(),
            ));
        }
        let oas = Self::implied_oas(contract, market, model, &quotes[0], objective)?;
        let bumped_market = apply_oas_shift(market, oas.parameter, objective.oas_shift_mode);
        let volatility =
            Self::implied_volatility(contract, &bumped_market, model, &quotes[1], objective)?;
        Ok(JointCalibrationResult {
            oas: oas.parameter,
            volatility: volatility.parameter,
            residuals: vec![oas.residual, volatility.residual],
            iterations: 2,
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

        let base_request = calibration_pricing_request(model);
        let base_volatility = market
            .equity_surface
            .as_ref()
            .map_or(0.0, |surface| surface.flat_volatility);
        let has_oas_quote = quotes
            .iter()
            .any(|quote| quote.convention == QuoteConvention::Oas);
        let price = |quote_market: &ConvertibleMarketSnapshot| -> Result<(f64, Option<[f64; 2]>), CbPricingError> {
            if use_ift {
                let CbModel::AfvPde(config) = model else { unreachable!() };
                let ift = price_afv_pde_with_ift_greeks(contract, quote_market, &config, &DiagnosticsRequest { include_convergence: false, ..Default::default() })?;
                let doas = match objective.oas_shift_mode {
                    OasShiftMode::ParallelRatesAndCredit => ift.rho,
                    OasShiftMode::CreditOnly => ift.omicron_credit,
                };
                Ok((ift.pde_result.total_price, Some([doas, ift.vega])))
            } else {
                Ok((try_price_cb(contract, quote_market, &base_request)?.model_price, None))
            }
        };
        let evaluate = |oas: f64, volatility: f64| -> Result<JointEvaluation, CbPricingError> {
            let oas = oas.clamp(-0.05, 0.50);
            let volatility = volatility.clamp(1e-4, 3.0);
            let shifted = apply_oas_shift(market, oas, objective.oas_shift_mode);
            let bumped = bump_volatility(&shifted, volatility);
            let anchor_pair = if !has_oas_quote {
                let anchor_market = bump_volatility(&shifted, base_volatility);
                let anchor_report = price(&anchor_market)?;
                Some((anchor_report, anchor_market))
            } else {
                None
            };
            let candidate_report = price(&bumped)?;
            let mut jacobian = use_ift.then(|| Vec::with_capacity(quotes.len()));
            let mut model_prices = Vec::with_capacity(quotes.len());
            let mut residuals = Vec::with_capacity(quotes.len());
            let mut weights = Vec::with_capacity(quotes.len());
            for (index, quote) in quotes.iter().enumerate() {
                let (report, quote_market) = if !has_oas_quote && index == 0 {
                    let (anchor_report, anchor_market) = anchor_pair
                        .as_ref()
                        .expect("anchor pair is present when no OAS quote exists");
                    (anchor_report, anchor_market)
                } else {
                    (&candidate_report, &bumped)
                };
                let (model_value, target) = if quote.convention == QuoteConvention::Oas {
                    (oas, quote.target)
                } else {
                    (
                        model_quote_value_with_market(
                            contract,
                            quote_market,
                            report.0,
                            quote.convention,
                        )?,
                        quote.target,
                    )
                };
                if let Some(rows) = &mut jacobian {
                    let [doas, dvol] = report.1.expect("IFT derivatives");
                    let dvol = if !has_oas_quote && index == 0 {
                        0.0
                    } else {
                        dvol
                    };
                    let row = match quote.convention {
                        QuoteConvention::Oas => [1.0, 0.0],
                        QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                            let scale = 100.0 / contract.spec.spec.face_per_unit;
                            [scale * doas, scale * dvol]
                        }
                        QuoteConvention::Yield => {
                            let slope = (model_quote_value_with_market(
                                contract,
                                quote_market,
                                report.0 + 1e-4,
                                QuoteConvention::Yield,
                            )? - model_value)
                                / 1e-4;
                            [slope * doas, slope * dvol]
                        }
                    };
                    rows.push(row);
                }
                let residual = model_value - target;
                let spread_weight = if objective.bid_ask_weighting {
                    match (quote.bid, quote.ask) {
                        (Some(bid), Some(ask)) if ask > bid => 1.0 / (ask - bid).powi(2),
                        _ => 1.0,
                    }
                } else {
                    1.0
                };
                let huber_factor = match objective.robust_loss {
                    RobustLoss::Quadratic => 1.0,
                    RobustLoss::Huber => {
                        if residual.abs() > 1.0 {
                            1.0 / residual.abs()
                        } else {
                            1.0
                        }
                    }
                };
                let weight = (quote.weight * spread_weight * huber_factor).max(1e-12);
                model_prices.push(model_value);
                residuals.push(residual);
                weights.push(weight);
            }
            let weighted_objective = 0.5
                * residuals
                    .iter()
                    .zip(weights.iter())
                    .map(|(residual, weight)| weight * residual * residual)
                    .sum::<f64>();
            if !weighted_objective.is_finite()
                || model_prices.iter().any(|value| !value.is_finite())
                || residuals.iter().any(|value| !value.is_finite())
            {
                return Err(CbPricingError::NonFiniteResult);
            }
            Ok(JointEvaluation {
                jacobian,
                model_prices,
                residuals,
                weights,
                weighted_objective,
            })
        };

        let mut oas = 0.0;
        let mut volatility = base_volatility.clamp(0.05, 1.5);
        let mut current = evaluate(oas, volatility)?;

        if !use_ift
            && let Ok(sequential) =
                Self::joint_two_parameter(contract, market, model, quotes, objective)
        {
            let warm_oas = sequential.oas.clamp(-0.05, 0.50);
            let warm_volatility = sequential.volatility.clamp(1e-4, 3.0);
            if let Ok(warm) = evaluate(warm_oas, warm_volatility)
                && warm.weighted_objective < current.weighted_objective
            {
                oas = warm_oas;
                volatility = warm_volatility;
                current = warm;
            }
        }

        let mut damping = 1e-3;
        let mut iterations = 0usize;
        let mut converged = false;
        let max_iter = 35usize;
        let step_size = 1e-4;

        for iteration in 0..max_iter {
            if current.weighted_objective <= 1e-16 {
                converged = true;
                break;
            }
            let jacobian = if let Some(rows) = &current.jacobian {
                rows.clone()
            } else {
                let oas_plus = (oas + step_size).clamp(-0.05, 0.50);
                let oas_minus = (oas - step_size).clamp(-0.05, 0.50);
                let vol_plus = (volatility + step_size).clamp(1e-4, 3.0);
                let vol_minus = (volatility - step_size).clamp(1e-4, 3.0);
                let eval_oas_plus = evaluate(oas_plus, volatility)?;
                let eval_oas_minus = evaluate(oas_minus, volatility)?;
                let eval_vol_plus = evaluate(oas, vol_plus)?;
                let eval_vol_minus = evaluate(oas, vol_minus)?;
                let oas_denominator = (oas_plus - oas_minus).max(1e-12);
                let vol_denominator = (vol_plus - vol_minus).max(1e-12);
                let mut jacobian = vec![[0.0_f64; 2]; quotes.len()];
                for index in 0..quotes.len() {
                    jacobian[index][0] = (eval_oas_plus.residuals[index]
                        - eval_oas_minus.residuals[index])
                        / oas_denominator;
                    jacobian[index][1] = (eval_vol_plus.residuals[index]
                        - eval_vol_minus.residuals[index])
                        / vol_denominator;
                }
                jacobian
            };
            let (a00, a01, a11, g0, g1) =
                assemble_normal_equations(&jacobian, &current.weights, &current.residuals);
            let damped_a00 = a00 + damping * a00.max(1e-6);
            let damped_a11 = a11 + damping * a11.max(1e-6);
            let determinant = damped_a00 * damped_a11 - a01 * a01;
            if !determinant.is_finite() || determinant.abs() <= 1e-24 {
                damping *= 5.0;
                iterations = iteration + 1;
                if damping > 1e8 {
                    break;
                }
                continue;
            }
            let delta_oas = (-g0 * damped_a11 + a01 * g1) / determinant;
            let delta_vol = (a01 * g0 - damped_a00 * g1) / determinant;
            if !delta_oas.is_finite() || !delta_vol.is_finite() {
                damping *= 5.0;
                iterations = iteration + 1;
                if damping > 1e8 {
                    break;
                }
                continue;
            }
            let trial_oas = (oas + delta_oas).clamp(-0.05, 0.50);
            let trial_volatility = (volatility + delta_vol).clamp(1e-4, 3.0);
            let trial = evaluate(trial_oas, trial_volatility)?;
            iterations = iteration + 1;
            if trial.weighted_objective < current.weighted_objective {
                let accepted_oas_step = trial_oas - oas;
                let accepted_vol_step = trial_volatility - volatility;
                oas = trial_oas;
                volatility = trial_volatility;
                current = trial;
                damping = (damping * 0.3).max(1e-9);
                if accepted_oas_step.abs().max(accepted_vol_step.abs()) <= 1e-7
                    || current.weighted_objective <= 1e-14
                {
                    converged = true;
                    break;
                }
            } else {
                damping *= 5.0;
                if damping > 1e8 {
                    break;
                }
            }
        }

        let final_evaluation = if use_ift {
            current
        } else {
            evaluate(oas, volatility)?
        };
        let jacobian = if let Some(rows) = &final_evaluation.jacobian {
            rows.clone()
        } else {
            let oas_plus = (oas + step_size).clamp(-0.05, 0.50);
            let oas_minus = (oas - step_size).clamp(-0.05, 0.50);
            let vol_plus = (volatility + step_size).clamp(1e-4, 3.0);
            let vol_minus = (volatility - step_size).clamp(1e-4, 3.0);
            let eval_oas_plus = evaluate(oas_plus, volatility)?;
            let eval_oas_minus = evaluate(oas_minus, volatility)?;
            let eval_vol_plus = evaluate(oas, vol_plus)?;
            let eval_vol_minus = evaluate(oas, vol_minus)?;
            let oas_denominator = (oas_plus - oas_minus).max(1e-12);
            let vol_denominator = (vol_plus - vol_minus).max(1e-12);
            let mut jacobian = vec![[0.0_f64; 2]; quotes.len()];
            for index in 0..quotes.len() {
                jacobian[index][0] = (eval_oas_plus.residuals[index]
                    - eval_oas_minus.residuals[index])
                    / oas_denominator;
                jacobian[index][1] = (eval_vol_plus.residuals[index]
                    - eval_vol_minus.residuals[index])
                    / vol_denominator;
            }
            jacobian
        };
        let (a00, a01, a11, _, _) = assemble_normal_equations(
            &jacobian,
            &final_evaluation.weights,
            &final_evaluation.residuals,
        );
        let trace = a00 + a11;
        let determinant = a00 * a11 - a01 * a01;
        let discriminant = (trace * trace - 4.0 * determinant).max(0.0);
        let mu_max = ((trace + discriminant.sqrt()) * 0.5).max(0.0);
        let mu_min = ((trace - discriminant.sqrt()) * 0.5).max(0.0);
        let s_max = mu_max.sqrt();
        let s_min = mu_min.sqrt();
        let jacobian_rank = usize::from(s_max > 1e-9) + usize::from(s_min > 1e-7 * s_max.max(1e-9));
        let condition_number = if s_min > 1e-12 * s_max.max(1e-12) {
            (s_max / s_min).min(1e12)
        } else {
            1e12
        };

        let regularized_a00 = a00 + 1e-10;
        let regularized_a11 = a11 + 1e-10;
        let regularized_determinant = regularized_a00 * regularized_a11 - a01 * a01;
        let inverse =
            if regularized_determinant.is_finite() && regularized_determinant.abs() > 1e-24 {
                [
                    [
                        regularized_a11 / regularized_determinant,
                        -a01 / regularized_determinant,
                    ],
                    [
                        -a01 / regularized_determinant,
                        regularized_a00 / regularized_determinant,
                    ],
                ]
            } else {
                [[0.0, 0.0], [0.0, 0.0]]
            };
        let mut quote_sensitivity_matrix = [
            Vec::with_capacity(quotes.len()),
            Vec::with_capacity(quotes.len()),
        ];
        for (index, row) in jacobian.iter().enumerate() {
            let scaled_oas = row[0] * final_evaluation.weights[index];
            let scaled_vol = row[1] * final_evaluation.weights[index];
            quote_sensitivity_matrix[0]
                .push(inverse[0][0] * scaled_oas + inverse[0][1] * scaled_vol);
            quote_sensitivity_matrix[1]
                .push(inverse[1][0] * scaled_oas + inverse[1][1] * scaled_vol);
        }

        Ok(JointLmCalibrationReport {
            oas,
            volatility,
            model_prices: final_evaluation.model_prices,
            residuals: final_evaluation.residuals.clone(),
            weighted_objective: final_evaluation.weighted_objective,
            iterations,
            converged,
            diagnostics: CalibrationDiagnostics {
                parameter_count: 2,
                quote_count: quotes.len(),
                jacobian_rank,
                condition_number,
                residuals: final_evaluation.residuals,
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
        QuoteConvention::Yield | QuoteConvention::Oas => dirty_100,
    }
}

/// Convert a model dirty value to a market quote convention.  Yield quotes
/// need the valuation-date market because the analytics use the discount and
/// survival curves to build the implied cash-flow yield.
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
    let mut a00 = 0.0;
    let mut a01 = 0.0;
    let mut a11 = 0.0;
    let mut g0 = 0.0;
    let mut g1 = 0.0;
    for ((row, weight), residual) in jacobian.iter().zip(weights.iter()).zip(residuals.iter()) {
        a00 += weight * row[0] * row[0];
        a01 += weight * row[0] * row[1];
        a11 += weight * row[1] * row[1];
        g0 += weight * row[0] * residual;
        g1 += weight * row[1] * residual;
    }
    (a00, a01, a11, g0, g1)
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

fn bump_volatility(
    market: &ConvertibleMarketSnapshot,
    volatility: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some(surface) = &mut bumped.equity_surface {
        surface.flat_volatility = volatility.max(0.0);
    }
    bumped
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
    let low = objective(lower_bound);
    let high = objective(upper_bound);
    if !low.is_finite() || !high.is_finite() {
        return Err(CbPricingError::Solver(non_finite_message.into()));
    }
    if low * high > 0.0 {
        return Err(CbPricingError::Solver(
            "target quote lies outside calibration bracket".into(),
        ));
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
    let candidate_market = |vol, hazard| {
        bump_volatility(
            &apply_oas_shift(market, hazard, OasShiftMode::CreditOnly),
            vol,
        )
    };
    let evaluate = |market: &ConvertibleMarketSnapshot| {
        price_afv_pde_with_ift_greeks_and_bond_vega(
            contract,
            market,
            &config.afv_config,
            &DiagnosticsRequest {
                include_convergence: false,
                ..Default::default()
            },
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
    let mut hazard = 0.0_f64.clamp(config.min_hazard_shift, config.max_hazard_shift);
    let mut calibrated_market = candidate_market(vol, hazard);
    let (mut current_ift, mut current_bond_vega, mut pde_solves) = evaluate(&calibrated_market)?;
    let mut r = residuals(&current_ift);
    let mut iterations = 0;
    let mut damping = config.initial_damping;
    let mut last_step = if converged(r) { 0.0 } else { f64::INFINITY };
    for iteration in 0..config.max_iterations {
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
        let trial_hazard = (hazard + dh).clamp(config.min_hazard_shift, config.max_hazard_shift);
        let trial_market = candidate_market(trial_vol, trial_hazard);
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
