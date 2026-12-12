use super::core_lm::{CbCalibrationObjective, QuoteConvention, validate_joint_quote};
use super::delivery_panel::{
    CbDeliveryCalibrationConfig, CbDeliveryCalibrationReport, CbDeliveryPanelRow,
    DeliveryDerivativeStatus, DeliveryEvaluation, DeliveryFitQuote, DeliveryPanelClaim,
    bounded_delivery_fit, delivery_fit_error, delivery_native_quote, validate_delivery_fit_config,
    zero_jump,
};
use super::joint_and_svd::{
    DataSvd, huber_loss, jump_fit_market, merge_delivery_status, ordered_sum, prior_loss,
};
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
