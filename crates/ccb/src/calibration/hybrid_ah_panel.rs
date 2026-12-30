use super::core_lm::{QuoteConvention, contractual_quote};
use super::delivery_panel::{
    CbDeliveryCalibrationConfig, CbDeliveryCalibrationReport, DeliveryDerivativeStatus,
    DeliveryEvaluation, DeliveryFitQuote, bounded_delivery_fit, delivery_fit_error,
    delivery_oas_root, loading_range, scaled_quote_inverse, validate_delivery_fit_config,
    zero_jump,
};
use super::joint_and_svd::{jump_fit_market, merge_delivery_status, ordered_sum};
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::{
    AhDeliveryConfig, ConversionDeliveryPolicy, CrossCurrencyDeliveryConfig, DeliveryClauseConfig,
    DeliverySpreads, HybridDeliveryPideConfig, HybridDeliveryRiskParameter,
    HybridDeliveryTangentReport, HybridDeliveryTangentRequest, JumpRiskParameter,
    PendingDefaultSettlement, price_ah_dual_listed_cb_with_delivery_and_tangents,
    price_cross_currency_ccb_with_delivery_and_tangents,
};
use crate::resolve::ResolvedConvertibleBond;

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
    pub(super) fn shared(&self) -> CbDeliveryCalibrationConfig {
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
    row.loadings
        .chunk_by(|a, b| a.parameter == b.parameter)
        .map(|g| {
            let v = ordered_sum(g.iter().map(|l| l.coefficient * x[l.column]));
            (g[0].parameter, v)
        })
        .collect()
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
        return contractual_quote(row.contract, price, quote.convention);
    }
    let reference = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("OAS quote requires immutable hybrid reference"))?;
    let reference_row = CbHybridDeliveryPanelRow {
        market: reference.market,
        model: reference.model,
        ..*row
    };
    let mut price_at = |z, parameters: &[HybridDeliveryRiskParameter]| {
        let r = hybrid_trial_price(
            &reference_row,
            &[(HybridDeliveryFitParameter::LiquidityOas, z)],
            parameters,
            false,
        )?;
        work[0] += r.primal_rollbacks;
        work[1] += r.transport_steps;
        Ok::<_, CbPricingError>(r)
    };
    let root = delivery_oas_root(reference.bracket, |z| {
        Ok(price_at(z, &[])?.valuation.model_price - price)
    })?;
    let jet = price_at(root, &[HybridDeliveryRiskParameter::LiquidityOas])?;
    let slope = jet.price_tangents[0];
    if !slope.is_finite() || slope >= -1e-12 {
        return Err(delivery_fit_error(
            "singular/nonmonotone hybrid OAS reference",
        ));
    }
    Ok((root, 1.0 / slope))
}

fn hybrid_evaluate(
    rows: &[CbHybridDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
    x: &[f64],
    refine: bool,
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let n = x.len();
    let mut e = DeliveryEvaluation::default();
    for row in rows {
        let shifts = hybrid_shifts(row, x);
        let parameters: Vec<_> = shifts.iter().map(|(p, _)| p.direction().0).collect();
        let r = hybrid_trial_price(row, &shifts, &parameters, refine)?;
        work[0] += r.primal_rollbacks;
        work[1] += r.transport_steps;
        let (quote, slope) = hybrid_native_quote(row, r.valuation.model_price, work)?;
        let mut jac = Vec::with_capacity(n);
        let mut cash = Vec::with_capacity(n);
        for j in 0..n {
            let terms = |tangents: &[f64]| {
                ordered_sum(
                    row.loadings
                        .chunk_by(|a, b| a.parameter == b.parameter)
                        .zip(tangents)
                        .filter_map(|(g, &v)| {
                            g.iter()
                                .find(|l| l.column == j)
                                .map(|l| l.coefficient * l.parameter.direction().1 * v)
                        }),
                )
            };
            jac.push(slope * terms(&r.price_tangents));
            cash.push(terms(&r.cash_component_tangents));
        }
        e.quotes.push(quote);
        e.cash.push(r.valuation.bond_floor);
        e.jac.push(jac);
        e.cash_jac.push(cash);
        e.status.push(r.derivative_status.iter().copied().fold(
            DeliveryDerivativeStatus::SmoothBranch,
            merge_delivery_status,
        ));
    }
    Ok(e.finish(rows.iter().map(|r| r.quote), cfg, x))
}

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
    let grouped = rows
        .iter()
        .map(|r| {
            super::bond_halt_queue_panel::grouped_loadings(
                r.loadings
                    .iter()
                    .map(|l| (l.column, l.parameter, l.coefficient)),
                cfg.bounds.len(),
            )
            .map(|v| {
                v.into_iter()
                    .map(
                        |(column, parameter, coefficient)| HybridDeliveryParameterLoading {
                            column,
                            parameter,
                            coefficient,
                        },
                    )
                    .collect::<Vec<_>>()
            })
            .map_err(|e| delivery_fit_error(&e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let rows = rows
        .iter()
        .zip(&grouped)
        .map(|(r, l)| CbHybridDeliveryPanelRow { loadings: l, ..*r })
        .collect::<Vec<_>>();
    let mut admission_work = [0usize; 2];
    for row in &rows {
        let mut low = Vec::new();
        let mut high = Vec::new();
        for group in row.loadings.chunk_by(|a, b| a.parameter == b.parameter) {
            let [lo, hi] =
                loading_range(&cfg.bounds, group.iter().map(|l| (l.column, l.coefficient)))?;
            low.push((group[0].parameter, lo));
            high.push((group[0].parameter, hi));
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
        hybrid_evaluate(&rows, &cfg, x, refine, work)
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
            let (lo, hi) = config.bounds[j];
            if !x.is_finite() || !lo.is_finite() || !hi.is_finite() || x < lo || x > hi {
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
        && fit.identifiable
        && rows.len() == free.len()
        && !free.is_empty()
        && free.iter().all(|&j| !fit.active_bounds[j])
        && fit
            .branch_status
            .iter()
            .all(|s| *s == DeliveryDerivativeStatus::SmoothBranch)
    {
        let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
        scaled_quote_inverse(&fit, &quotes, &cfg.scales, &free, config.rank_tolerance)
            .map(|cols| cols.into_iter().map(|v| [v[0], v[1], v[2]]).collect())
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
