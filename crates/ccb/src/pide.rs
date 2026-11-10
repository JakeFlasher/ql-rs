//! Resolved jump and multi-currency kernels. Prices and risks are cash per
//! contract unit; primary deltas are with respect to the raw primary share.
use crate::afv::{AfvPdeConfig, price_afv_pde, price_afv_with_jumps};
use crate::diagnostics::{CapabilityStatus, DiagnosticsRequest};
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use crate::risk::{
    CbClauseAttributionReport, CbPricingRequest, ConvertibleBondReport, PriceComponents,
    RiskRequest, clause_attribution_with, price_with_callback,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CcbJumpModel {
    Merton {
        lambda: f64,
        mu_j: f64,
        sigma_j: f64,
    },
    Kou {
        lambda: f64,
        p_up: f64,
        eta_up: f64,
        eta_down: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpAfvPideConfig {
    pub afv: AfvPdeConfig,
    pub risk: RiskRequest,
    pub diagnostics: DiagnosticsRequest,
    pub jump_nodes: usize,
    pub jump_tail_tolerance: f64,
    pub max_legal_states: usize,
    pub max_jump_work: usize,
}
impl Default for JumpAfvPideConfig {
    fn default() -> Self {
        Self {
            afv: AfvPdeConfig::default(),
            risk: RiskRequest::default(),
            diagnostics: DiagnosticsRequest::default(),
            jump_nodes: 41,
            jump_tail_tolerance: 1e-9,
            max_legal_states: 4096,
            max_jump_work: 200_000_000,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpAfvPideReport {
    pub valuation: ConvertibleBondReport,
    pub clause_attribution: CbClauseAttributionReport,
    pub jump_convexity_uplift: f64,
}
fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}
fn limit(message: &str) -> CbPricingError {
    CbPricingError::ResourceLimit(message.into())
}

/// Bin masses and conditional first stock moments, including both infinite
/// tails. Tail representatives do not discard or renormalize financial mass.
pub(crate) struct JumpLaw {
    lambda: f64,
    grid_intensity: f64,
    bins: Vec<(f64, f64)>,
    max_work: usize,
}
fn normal_bins(mu: f64, sigma: f64, n: usize, tail: f64) -> Vec<(f64, f64)> {
    if sigma == 0.0 {
        return vec![(mu.exp(), 1.0)];
    }
    let width = ql_math::inv_norm_cdf(1.0 - tail * 0.5).max(4.0);
    let cdf = |x: f64| ql_math::norm_cdf(x);
    (0..n)
        .map(|i| {
            let lo = if i == 0 {
                f64::NEG_INFINITY
            } else {
                -width + 2.0 * width * (i - 1) as f64 / (n - 2) as f64
            };
            let hi = if i + 1 == n {
                f64::INFINITY
            } else {
                -width + 2.0 * width * i as f64 / (n - 2) as f64
            };
            let p = cdf(hi) - cdf(lo);
            let moment = (mu + 0.5 * sigma * sigma).exp() * (cdf(hi - sigma) - cdf(lo - sigma));
            (if p > 0.0 { moment / p } else { 1.0 }, p)
        })
        .filter(|(_, p)| *p > 0.0)
        .collect()
}
impl JumpLaw {
    fn new(model: CcbJumpModel, cfg: &JumpAfvPideConfig) -> Result<Self, CbPricingError> {
        if cfg.jump_nodes < 3
            || cfg.jump_nodes > 100_001
            || cfg.max_legal_states == 0
            || cfg.max_jump_work == 0
            || !cfg.jump_tail_tolerance.is_finite()
            || !(1e-14..0.1).contains(&cfg.jump_tail_tolerance)
        {
            return Err(invalid("invalid jump quadrature or work/state bounds"));
        }
        let intensity = match model {
            CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => lambda,
        };
        if !nonnegative(intensity) {
            return Err(invalid("jump intensity must be finite and nonnegative"));
        }
        if intensity > 0.0 && cfg.jump_nodes > cfg.max_jump_work {
            return Err(limit("jump quadrature exceeds max_jump_work"));
        }
        let (lambda, bins, mean) = match model {
            CcbJumpModel::Merton {
                lambda,
                mu_j,
                sigma_j,
            } => {
                if !mu_j.is_finite() || !sigma_j.is_finite() || sigma_j < 0.0 {
                    return Err(invalid("invalid Merton jump parameters"));
                }
                let moment = (mu_j + 0.5 * sigma_j * sigma_j).exp();
                if !positive(moment) {
                    return Err(invalid("Merton stock moment overflows"));
                }
                (
                    lambda,
                    normal_bins(mu_j, sigma_j, cfg.jump_nodes, cfg.jump_tail_tolerance),
                    moment,
                )
            }
            CcbJumpModel::Kou {
                lambda,
                p_up,
                eta_up,
                eta_down,
            } => {
                if !p_up.is_finite()
                    || !(0.0..=1.0).contains(&p_up)
                    || !eta_up.is_finite()
                    || eta_up <= 1.0
                    || !eta_down.is_finite()
                    || eta_down <= 0.0
                {
                    return Err(invalid(
                        "Kou requires p_up in [0,1], eta_up > 1 and eta_down > 0",
                    ));
                }
                let n = cfg.jump_nodes / 2;
                let mut bins = Vec::with_capacity(n * 2);
                for (eta, sign, weight) in [(eta_up, 1.0, p_up), (eta_down, -1.0, 1.0 - p_up)] {
                    let end = -cfg.jump_tail_tolerance.ln() / (eta - sign).min(eta);
                    for i in 0..n {
                        let lo = end * i as f64 / n as f64;
                        let hi = if i + 1 == n {
                            f64::INFINITY
                        } else {
                            end * (i + 1) as f64 / n as f64
                        };
                        let p = (-eta * lo).exp() - (-eta * hi).exp();
                        let moment = eta / (eta - sign)
                            * ((-(eta - sign) * lo).exp() - (-(eta - sign) * hi).exp());
                        if p * weight > 0.0 {
                            bins.push((moment / p, p * weight));
                        }
                    }
                }
                (
                    lambda,
                    bins,
                    p_up * eta_up / (eta_up - 1.0) + (1.0 - p_up) * eta_down / (eta_down + 1.0),
                )
            }
        };
        if !lambda.is_finite()
            || lambda < 0.0
            || !mean.is_finite()
            || mean <= 0.0
            || bins
                .iter()
                .any(|(x, p)| !x.is_finite() || *x <= 0.0 || !p.is_finite())
        {
            return Err(invalid("jump law has no finite representable stock moment"));
        }
        let mass: f64 = bins.iter().map(|x| x.1).sum();
        let moment: f64 = bins.iter().map(|x| x.0 * x.1 / mass).sum();
        let bins = bins
            .into_iter()
            .map(|(x, p)| (x * mean / moment, p / mass))
            .collect();
        Ok(Self {
            lambda,
            grid_intensity: lambda,
            bins,
            max_work: cfg.max_jump_work,
        })
    }
    fn identity(&self) -> bool {
        self.lambda == 0.0 || self.bins.iter().all(|(x, _)| *x == 1.0)
    }
    pub(crate) fn refine_times(
        &self,
        times: &[f64],
        nodes: usize,
        max_cells: usize,
    ) -> Result<Vec<f64>, CbPricingError> {
        let mut refined = vec![times[0]];
        for w in times.windows(2) {
            let n = (self.grid_intensity * (w[1] - w[0]) / 0.1).ceil().max(1.0);
            if !n.is_finite()
                || n > max_cells as f64
                || (refined.len().saturating_add(n as usize)).saturating_mul(nodes) > max_cells
            {
                return Err(limit("jump time refinement exceeds max_working_cells"));
            }
            for j in 1..n as usize {
                refined.push(w[0] + (w[1] - w[0]) * j as f64 / n);
            }
            refined.push(w[1]);
        }
        Ok(refined)
    }
    pub(crate) fn check_work(&self, nodes: usize, steps: usize) -> Result<(), CbPricingError> {
        if nodes
            .checked_mul(steps)
            .and_then(|x| x.checked_mul((self.bins.len() + 1) * 9))
            .is_none_or(|n| n > self.max_work)
        {
            return Err(limit("jump transport exceeds max_jump_work"));
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transport(
        &self,
        spots: &[f64],
        values: &[f64],
        bonds: &[f64],
        next: &mut [f64],
        next_bond: &mut [f64],
        dt: f64,
        r: f64,
        q: f64,
        h: f64,
        sigma: f64,
        recovery: f64,
    ) -> Result<(), CbPricingError> {
        let prob = self.lambda * dt;
        let jump_mean: f64 = self.bins.iter().map(|(x, p)| x * p).sum();
        // Normalize the stock moment, never the row mass. The Bernoulli jump
        // step converges to the compound-Poisson generator as dt -> 0.
        let forward = ((r - q + h) * dt).exp() / (1.0 + prob * (jump_mean - 1.0));
        let dx = (spots[1] / spots[0]).ln();
        let width = ((sigma * (3.0 * dt).sqrt()).max(forward.ln().abs() * 1.1) / dx)
            .ceil()
            .max(1.0)
            * dx;
        let up = width.exp_m1();
        let down = (-width).exp_m1();
        let mean = forward - 1.0;
        let second = forward * forward * (sigma * sigma * dt).exp() - 1.0 - 2.0 * mean;
        let pu = (second - down * mean) / (up * (up - down));
        let pd = (second - up * mean) / (down * (down - up));
        let diffusion = if sigma > 0.0 && pu >= 0.0 && pd >= 0.0 && pu + pd <= 1.0 {
            vec![(1.0 + down, pd), (1.0, 1.0 - pu - pd), (1.0 + up, pu)]
        } else {
            // Degenerate/advection-dominated interval: a stock-linear pullback.
            vec![(forward, 1.0)]
        };
        let df = (-(r + h) * dt).exp();
        let annuity = annuity(r + h, dt);
        if ![prob, forward, df, annuity].iter().all(|x| x.is_finite())
            || prob > 1.0
            || forward <= 0.0
        {
            return Err(invalid("invalid jump transition or interval curve"));
        }
        for (i, s) in spots.iter().enumerate() {
            let mut v = 0.0;
            let mut b = 0.0;
            for &(d, pd) in &diffusion {
                let mut add = |multiplier: f64, p: f64| {
                    let target = s * d * multiplier;
                    v += pd * p * linear_value(spots, values, bonds[0], target);
                    b += pd * p * linear_value(spots, bonds, bonds[0], target);
                };
                add(1.0, 1.0 - prob);
                if prob > 0.0 {
                    for &(j, pj) in &self.bins {
                        add(j, prob * pj);
                    }
                }
            }
            next[i] = df * v + h * recovery * annuity;
            next_bond[i] = df * b + h * recovery * annuity;
        }
        if next.iter().chain(next_bond.iter()).any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(())
    }
}
fn annuity(rate: f64, dt: f64) -> f64 {
    if (rate * dt).abs() < 1e-8 {
        dt * (1.0 - 0.5 * rate * dt + (rate * dt).powi(2) / 6.0)
    } else {
        -(-rate * dt).exp_m1() / rate
    }
}
fn linear_value(spots: &[f64], values: &[f64], zero: f64, target: f64) -> f64 {
    if target < spots[0] {
        return zero + target.max(0.0) / spots[0] * (values[0] - zero);
    }
    let hi = spots
        .partition_point(|s| *s < target)
        .clamp(1, spots.len() - 1);
    let lo = hi - 1;
    values[lo] + (target - spots[lo]) / (spots[hi] - spots[lo]) * (values[hi] - values[lo])
}

pub fn price_jump_diffusion_afv_pide(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: CcbJumpModel,
    config: &JumpAfvPideConfig,
) -> Result<JumpAfvPideReport, CbPricingError> {
    let anchored = root_reset_anchor(contract);
    let contract = &anchored;
    let law = JumpLaw::new(jumps, config)?;
    // The 1D bridge retains AFV's explicitly selected trigger approximation;
    // persistent path-dependent strike/notice states are not a spot dimension.
    if config.afv.jdcev.is_some()
        || config.afv.use_volatility_smile
        || market.cross_currency.is_some()
        || contract.spec.spec.default_terms.equity_loss != 1.0
        || contract.spec.spec.default_terms.accrued_coupon
        || !contract
            .spec
            .spec
            .default_terms
            .policy
            .deterministic_supported()
    {
        return Err(CbPricingError::UnsupportedClause("jump PIDE currently requires flat diffusion, total-loss equity default and principal recovery".into()));
    }
    for rule in contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|x| x.trigger)
        .chain(
            contract
                .spec
                .spec
                .holder_puts
                .iter()
                .filter_map(|x| x.trigger),
        )
        .chain(contract.spec.spec.resets.iter().filter_map(|x| x.trigger))
    {
        if config.afv.future_trigger_mode == crate::state::FutureTriggerMode::ExactDiscreteState {
            crate::state::TriggerStateSpace::new(rule, config.max_legal_states)
                .map_err(|_| limit("jump trigger state limit"))?;
        }
    }
    if contract
        .spec
        .spec
        .resets
        .iter()
        .any(|r| r.trigger.is_some())
        || contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|r| r.notice_days > 0)
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|r| r.notice_days > 0)
    {
        return Err(CbPricingError::UnsupportedClause("jump PIDE requires deterministic resets and immediate exercise; persistent notice/reset state is not approximated".into()));
    }
    let price = |c: &ResolvedConvertibleBond,
                 m: &ConvertibleMarketSnapshot,
                 d: &DiagnosticsRequest,
                 straight: bool|
     -> Result<PriceComponents, CbPricingError> {
        let mut afv = config.afv;
        if straight {
            afv.mandatory_terms = None;
        }
        let mut r = if law.identity() {
            price_afv_pde(c, m, &afv, d)?
        } else {
            price_afv_with_jumps(c, m, &afv, d, &law)?
        };
        if !law.identity() {
            r.diagnostics.capability.status = CapabilityStatus::Approximation;
            r.diagnostics.capability.mode = "resolved AFV jump PIDE".into();
            r.diagnostics.capability.details.push("spot-linear bin quadrature, moment-normalized first-order jump transport; cash-component zero-stock boundary".into());
        }
        Ok((r.total_price, r.bond_floor, r.equity_value, r.diagnostics))
    };
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    let valuation =
        price_with_callback(contract, market, &request, &|c, m, d| price(c, m, d, false))?;
    let clause_attribution = clause_attribution_with(contract, market, &|c, m, straight| {
        price(c, m, &config.diagnostics, straight).map(|p| p.0)
    })?;
    let control = if law.identity() {
        valuation.model_price
    } else {
        let no_jumps = JumpLaw {
            lambda: 0.0,
            grid_intensity: law.grid_intensity,
            bins: vec![(1.0, 1.0)],
            max_work: config.max_jump_work,
        };
        price_afv_with_jumps(
            contract,
            market,
            &config.afv,
            &config.diagnostics,
            &no_jumps,
        )?
        .total_price
    };
    Ok(JumpAfvPideReport {
        jump_convexity_uplift: valuation.model_price - control,
        valuation,
        clause_attribution,
    })
}

use crate::contract::{CorporateAction, TriggerRule};
use crate::events::{EventKind, ResolvedEvent};
use crate::market::CurveSnapshot;
use crate::resolve::{
    conversion_terms_at, corporate_action_spot, default_settlement, exercise_priority,
};
use crate::state::TriggerStateSpace;
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_time::Date;

/// R is the resolved fixed-FX-normalized ratio. All cash is domestic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CrossCurrencyConversionMode {
    /// Foreign shares = R / conversion_fx; payoff = R X S / conversion_fx.
    FixedConversionFxPhysicalDelivery { conversion_fx: f64 },
    /// Payoff = R settlement_fx S / conversion_fx (two contractual fixings).
    CashQuantoFixedFx {
        conversion_fx: f64,
        settlement_fx: f64,
    },
    /// Post-event fixing, held in a separate legal layer until the next fixing.
    FloatingFxResetStrike {
        initial_fx_fixing: f64,
        fixing_dates: Vec<Date>,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct CrossCurrencyCcbConfig {
    pub foreign_discount_curve: DiscountCurve<f64>,
    pub fx_spot_dom_per_for: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation: f64,
    pub conversion_mode: CrossCurrencyConversionMode,
    pub steps_per_year: usize,
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_legal_states: usize,
    pub risk: RiskRequest,
    pub diagnostics: DiagnosticsRequest,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AhConversionRights {
    DualConversionRights,
    SingleALegWithHProxyHedge,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AhDualListedCcbConfig {
    pub h_spot: f64,
    pub h_volatility: f64,
    pub h_carry_curve: CurveSnapshot,
    pub hkd_discount_curve: DiscountCurve<f64>,
    pub fx_spot_cny_per_hkd: f64,
    pub fx_volatility: f64,
    /// Brownian correlation matrix in (A, H, FX) order.
    pub correlations: [[f64; 3]; 3],
    pub h_conversion_ratio_multiplier: f64,
    pub rights: AhConversionRights,
    pub steps_per_year: usize,
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_legal_states: usize,
    pub risk: RiskRequest,
    pub diagnostics: DiagnosticsRequest,
    /// Desired hedge in shares sold against the CB (positive = sell). Only
    /// existing sellable A inventory is executable; locked shares are not.
    pub a_hedge_shares: f64,
    pub a_sellable_shares: f64,
    pub a_locked_shares: f64,
    /// Signed H hedge bounds (positive = sell), additionally capped by short locate.
    pub h_min_shares: f64,
    pub h_max_shares: f64,
    pub h_locate_capacity_shares: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AhProxyHedgeDiagnostics {
    pub unconstrained_h_shares: f64,
    pub constrained_h_shares: f64,
    pub executable_a_shares: f64,
    pub blocked_a_shares: f64,
    /// Local annualized diffusion variance in domestic cash squared.
    pub residual_variance: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridCcbReport {
    pub valuation: ConvertibleBondReport,
    pub clause_attribution: CbClauseAttributionReport,
    pub fx_delta: f64,
    pub secondary_equity_delta: Option<f64>,
    pub proxy_hedge: Option<AhProxyHedgeDiagnostics>,
}
#[derive(Clone, Copy)]
struct GridLimits {
    per_year: usize,
    steps: usize,
    nodes: usize,
    states: usize,
}
impl GridLimits {
    fn validate(self) -> Result<(), CbPricingError> {
        if self.per_year == 0 || self.steps == 0 || self.nodes == 0 || self.states == 0 {
            return Err(invalid("grid and legal-state limits must be positive"));
        }
        Ok(())
    }
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}
fn validate_curve(curve: &DiscountCurve<f64>, date: Date) -> Result<(), CbPricingError> {
    if curve.reference_date != date {
        return Err(invalid("foreign curve reference date must match valuation"));
    }
    DiscountCurve::try_new(date, curve.times.clone(), curve.discounts.clone())
        .map_err(|_| invalid("invalid foreign discount curve"))?;
    Ok(())
}
fn validate_cross(c: &CrossCurrencyCcbConfig, date: Date) -> Result<(), CbPricingError> {
    validate_curve(&c.foreign_discount_curve, date)?;
    if !positive(c.fx_spot_dom_per_for)
        || !nonnegative(c.fx_volatility)
        || !c.equity_fx_correlation.is_finite()
        || !(-1.0..=1.0).contains(&c.equity_fx_correlation)
    {
        return Err(invalid("invalid FX spot, volatility or correlation"));
    }
    match &c.conversion_mode {
        CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery { conversion_fx }
            if !positive(*conversion_fx) =>
        {
            return Err(invalid("conversion FX must be positive"));
        }
        CrossCurrencyConversionMode::CashQuantoFixedFx {
            conversion_fx,
            settlement_fx,
        } if !positive(*conversion_fx) || !positive(*settlement_fx) => {
            return Err(invalid("quanto fixings must be positive"));
        }
        CrossCurrencyConversionMode::FloatingFxResetStrike {
            initial_fx_fixing,
            fixing_dates,
        } => {
            if !positive(*initial_fx_fixing)
                || fixing_dates.windows(2).any(|w| w[0] >= w[1])
                || fixing_dates.iter().any(|d| *d < date)
            {
                return Err(invalid(
                    "FX fixings must be positive, ordered and not historical",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}
fn validate_ah(c: &AhDualListedCcbConfig, date: Date) -> Result<(), CbPricingError> {
    validate_curve(&c.hkd_discount_curve, date)?;
    if c.h_carry_curve.times.is_empty()
        || c.h_carry_curve.times.len() != c.h_carry_curve.values.len()
        || c.h_carry_curve.times.iter().any(|t| !nonnegative(*t))
        || c.h_carry_curve.values.iter().any(|r| !r.is_finite())
        || c.h_carry_curve.times.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid("invalid H carry curve"));
    }
    if !positive(c.h_spot)
        || !positive(c.fx_spot_cny_per_hkd)
        || !positive(c.h_conversion_ratio_multiplier)
        || !nonnegative(c.h_volatility)
        || !nonnegative(c.fx_volatility)
        || ![c.a_hedge_shares, c.h_min_shares, c.h_max_shares]
            .iter()
            .all(|x| x.is_finite())
        || ![
            c.a_sellable_shares,
            c.a_locked_shares,
            c.h_locate_capacity_shares,
        ]
        .iter()
        .all(|x| nonnegative(*x))
        || c.h_min_shares > 0.0
        || c.h_max_shares < 0.0
    {
        return Err(invalid("invalid A/H market or executable hedge bounds"));
    }
    for i in 0..3 {
        for j in 0..3 {
            if !c.correlations[i][j].is_finite()
                || !(-1.0..=1.0).contains(&c.correlations[i][j])
                || (c.correlations[i][j] - c.correlations[j][i]).abs() > 1e-12
                || (i == j && c.correlations[i][j] != 1.0)
            {
                return Err(invalid(
                    "A/H/FX correlations must be symmetric with unit diagonal",
                ));
            }
        }
    }
    let (a, b, d) = (
        c.correlations[0][1],
        c.correlations[0][2],
        c.correlations[1][2],
    );
    if 1.0 + 2.0 * a * b * d - a * a - b * b - d * d < -1e-12 {
        return Err(invalid("A/H/FX correlation matrix is not PSD"));
    }
    Ok(())
}

// Symmetric three-point increments with exact normalized stock variance.
fn marginal(sigma: f64, dt: f64, h: f64) -> Result<[f64; 3], CbPricingError> {
    if sigma == 0.0 {
        return Ok([0.0, 1.0, 0.0]);
    }
    let a = 4.0 * (0.5 * h).sinh().powi(2);
    let b = 4.0 * h.sinh().powi(2);
    let m1 = (sigma * sigma * dt).exp_m1();
    let m = 1.0 + m1;
    let linear = b - 2.0 * m * a;
    let disc = linear * linear - 4.0 * m * a * a * m1;
    let p = if h.abs() < 1e-6 {
        0.5 * sigma * sigma * dt / (h * h)
    } else {
        2.0 * m1 / (linear + disc.sqrt())
    };
    if !p.is_finite() || !(0.0..=0.5).contains(&p) {
        return Err(CbPricingError::Solver(
            "trinomial variance outside grid support; refine the grid".into(),
        ));
    }
    Ok([p, 1.0 - 2.0 * p, p])
}
fn joint_row(
    p: [f64; 3],
    q: [f64; 3],
    h: f64,
    g: f64,
    covariance_dt: f64,
) -> Result<[[f64; 3]; 3], CbPricingError> {
    let x = [(-h).exp(), 1.0, h.exp()];
    let y = [(-g).exp(), 1.0, g.exp()];
    let base = std::array::from_fn::<_, 3, _>(|i| std::array::from_fn::<_, 3, _>(|j| p[i] * q[j]));
    if h == 0.0 || g == 0.0 || covariance_dt == 0.0 {
        return Ok(base);
    }
    let mean = |row: &[[f64; 3]; 3]| {
        (0..3)
            .flat_map(|i| (0..3).map(move |j| row[i][j] * x[i] * y[j]))
            .sum::<f64>()
    };
    let target = mean(&base) * covariance_dt.exp();
    let mut extreme = [[0.0; 3]; 3];
    let mut left = p;
    let mut right = q;
    let mut i = 0;
    let mut jj = 0;
    while i < 3 && jj < 3 {
        let j = if covariance_dt >= 0.0 { jj } else { 2 - jj };
        let mass = left[i].min(right[j]);
        extreme[i][j] += mass;
        left[i] -= mass;
        right[j] -= mass;
        if left[i] <= 1e-15 {
            i += 1;
        }
        if right[j] <= 1e-15 {
            jj += 1;
        }
    }
    let span = mean(&extreme) - mean(&base);
    let weight = (target - mean(&base)) / span;
    if !weight.is_finite() || !(-1e-10..=1.0 + 1e-10).contains(&weight) {
        return Err(CbPricingError::Solver(
            "requested covariance is infeasible on the joint destinations; refine the grid".into(),
        ));
    }
    let weight = weight.clamp(0.0, 1.0); // roundoff only, after feasibility check
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| (1.0 - weight) * base[i][j] + weight * extreme[i][j])
    }))
}

struct TriggerLayer {
    space: TriggerStateSpace,
    start: Date,
    end: Date,
    protection: Option<Date>,
    waivers: Vec<(Date, Date)>,
    prefix: String,
    stride: usize,
}
struct LegalLayers {
    triggers: Vec<TriggerLayer>,
    count: usize,
    initial: usize,
}
impl LegalLayers {
    fn new(c: &ResolvedConvertibleBond, max: usize) -> Result<Self, CbPricingError> {
        let mut out = Self {
            triggers: Vec::new(),
            count: 1,
            initial: 0,
        };
        let calls = c
            .spec
            .spec
            .issuer_calls
            .iter()
            .enumerate()
            .filter_map(|(i, x)| {
                x.trigger.map(|r| {
                    (
                        r,
                        x.start_date,
                        x.end_date,
                        x.hard_protection_until,
                        x.call_waivers
                            .iter()
                            .map(|w| (w.start_date, w.end_date))
                            .collect(),
                        format!("issuer-call-{i}-"),
                    )
                })
            });
        let puts = c
            .spec
            .spec
            .holder_puts
            .iter()
            .enumerate()
            .filter_map(|(i, x)| {
                x.trigger.map(|r| {
                    (
                        r,
                        x.start_date,
                        x.end_date,
                        None,
                        vec![],
                        format!("holder-put-{i}-"),
                    )
                })
            });
        for (rule, start, end, protection, waivers, prefix) in calls.chain(puts) {
            let space = TriggerStateSpace::new(rule, max)
                .map_err(|_| limit("rolling trigger state space exceeds max_legal_states"))?;
            let stride = out.count;
            out.count = out
                .count
                .checked_mul(space.state_count)
                .filter(|n| *n <= max)
                .ok_or_else(|| limit("joint trigger state space exceeds max_legal_states"))?;
            let counter = c.state.trigger_counters.iter().find(|x| x.rule == rule);
            out.initial += stride * space.seed_state(counter);
            out.triggers.push(TriggerLayer {
                space,
                start,
                end,
                protection,
                waivers,
                prefix,
                stride,
            });
        }
        Ok(out)
    }
    fn observe(&self, state: usize, date: Date, spot: f64, strike: f64, root: bool) -> usize {
        if root {
            return state;
        }
        let mut next = state;
        for t in &self.triggers {
            let old = (state / t.stride) % t.space.state_count;
            let new = if t.waivers.iter().any(|(a, b)| date >= *a && date <= *b) {
                0
            } else if date >= t.start && date <= t.end && t.protection.is_none_or(|p| date > p) {
                t.space.transition(
                    old,
                    t.space.rule.qualifies(spot.max(f64::MIN_POSITIVE), strike),
                )
            } else {
                old
            };
            next = next - old * t.stride + new * t.stride;
        }
        next
    }
    fn active(&self, state: usize, event: &ResolvedEvent, rule: Option<&TriggerRule>) -> bool {
        rule.is_none()
            || self
                .triggers
                .iter()
                .find(|t| event.source_id.starts_with(&t.prefix))
                .is_some_and(|t| t.space.active((state / t.stride) % t.space.state_count))
    }
}

enum PairContract<'a> {
    Cross(&'a CrossCurrencyCcbConfig),
    Ah(&'a AhDualListedCcbConfig),
}
impl PairContract<'_> {
    fn limits(&self) -> GridLimits {
        match self {
            Self::Cross(c) => GridLimits {
                per_year: c.steps_per_year,
                steps: c.max_steps,
                nodes: c.max_nodes,
                states: c.max_legal_states,
            },
            Self::Ah(c) => GridLimits {
                per_year: c.steps_per_year,
                steps: c.max_steps,
                nodes: c.max_nodes,
                states: c.max_legal_states,
            },
        }
    }
    fn payoff(&self, ratio: f64, s: f64, x: f64, fixing: f64) -> f64 {
        match self {
            Self::Cross(c) => match c.conversion_mode {
                CrossCurrencyConversionMode::FixedConversionFxPhysicalDelivery {
                    conversion_fx,
                } => ratio * s * x / conversion_fx,
                CrossCurrencyConversionMode::CashQuantoFixedFx {
                    conversion_fx,
                    settlement_fx,
                } => ratio * s * settlement_fx / conversion_fx,
                CrossCurrencyConversionMode::FloatingFxResetStrike { .. } => ratio * s * x / fixing,
            },
            Self::Ah(c) => {
                if c.rights == AhConversionRights::DualConversionRights {
                    (ratio * s).max(ratio * c.h_conversion_ratio_multiplier * x)
                } else {
                    ratio * s
                }
            }
        }
    }
    fn secondary(&self) -> (f64, f64, f64) {
        match self {
            Self::Cross(c) => (
                c.fx_spot_dom_per_for,
                c.fx_volatility,
                c.equity_fx_correlation,
            ),
            Self::Ah(c) => {
                let var = c.h_volatility * c.h_volatility
                    + c.fx_volatility * c.fx_volatility
                    + 2.0 * c.correlations[1][2] * c.h_volatility * c.fx_volatility;
                let sigma = var.max(0.0).sqrt();
                let rho = if sigma > 0.0 {
                    (c.correlations[0][1] * c.h_volatility + c.correlations[0][2] * c.fx_volatility)
                        / sigma
                } else {
                    0.0
                };
                (c.h_spot * c.fx_spot_cny_per_hkd, sigma, rho)
            }
        }
    }
    fn fixings(&self) -> (f64, &[Date]) {
        match self {
            Self::Cross(c) => match &c.conversion_mode {
                CrossCurrencyConversionMode::FloatingFxResetStrike {
                    initial_fx_fixing,
                    fixing_dates,
                } => (*initial_fx_fixing, fixing_dates),
                _ => (1.0, &[]),
            },
            Self::Ah(_) => (1.0, &[]),
        }
    }
}
struct PairGrid {
    times: Vec<f64>,
    primary: Vec<Vec<f64>>,
    secondary: Vec<Vec<f64>>,
    rows: Vec<[[f64; 3]; 3]>,
    fixing_offsets: Vec<Option<usize>>,
    fixings: Vec<f64>,
}
fn axis(root: f64, center: f64, h: f64, step: usize) -> Vec<f64> {
    if h == 0.0 {
        vec![root * center.exp()]
    } else {
        (0..=2 * step)
            .map(|j| root * (center + (j as f64 - step as f64) * h).exp())
            .collect()
    }
}
fn pair_grid(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    pair: &PairContract<'_>,
    legal: &LegalLayers,
) -> Result<PairGrid, CbPricingError> {
    let bounds = pair.limits();
    bounds.validate()?;
    let maturity = c
        .event_grid
        .times
        .last()
        .copied()
        .ok_or_else(|| invalid("missing resolved maturity"))?;
    let steps = (maturity * bounds.per_year as f64).ceil().max(1.0);
    if !maturity.is_finite()
        || maturity <= 0.0
        || steps > bounds.steps as f64
        || steps >= bounds.nodes.min(50_000_000) as f64
    {
        return Err(limit("hybrid time grid exceeds max_steps"));
    }
    let mut times = crate::afv::pde_time_grid(c, m, maturity, steps as usize)?;
    let (_, fixing_dates) = pair.fixings();
    if fixing_dates.iter().any(|d| *d > c.spec.spec.maturity_date) {
        return Err(invalid("FX fixing after contractual maturity"));
    }
    times.extend(
        fixing_dates
            .iter()
            .filter(|d| **d >= c.valuation_date)
            .map(|d| (*d - c.valuation_date) as f64 / 365.0),
    );
    if !legal.triggers.is_empty() {
        times.extend(
            c.future_exchange_dates
                .iter()
                .map(|d| (*d - c.valuation_date) as f64 / 365.0),
        );
    }
    match pair {
        PairContract::Cross(cfg) => {
            let shift =
                (m.valuation_date - cfg.foreign_discount_curve.reference_date) as f64 / 365.0;
            times.extend(
                cfg.foreign_discount_curve
                    .times
                    .iter()
                    .map(|t| t - shift)
                    .filter(|t| *t > 0.0 && *t < maturity),
            );
        }
        PairContract::Ah(cfg) => {
            let shift = (m.valuation_date - cfg.hkd_discount_curve.reference_date) as f64 / 365.0;
            times.extend(
                cfg.h_carry_curve
                    .times
                    .iter()
                    .map(|t| t - shift)
                    .filter(|t| *t > 0.0 && *t < maturity),
            );
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let n = times.len() - 1;
    if n > bounds.steps {
        return Err(limit("event-enriched hybrid grid exceeds max_steps"));
    }
    let sigma = m
        .equity_surface
        .as_ref()
        .ok_or_else(|| invalid("equity volatility required"))?
        .flat_volatility;
    let (secondary_root, mut sigma2, mut rho) = pair.secondary();
    if matches!(pair, PairContract::Ah(cfg) if cfg.rights==AhConversionRights::SingleALegWithHProxyHedge)
    {
        sigma2 = 0.0;
        rho = 0.0;
    }
    let max_dt = times.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
    let h = sigma * (3.0 * max_dt).sqrt();
    let g = sigma2 * (3.0 * max_dt).sqrt();
    let mut cells = 0usize;
    let mut layers = 1usize;
    for (i, t) in times.iter().enumerate() {
        let n1 = if h == 0.0 { 1 } else { 2 * i + 1 };
        let n2 = if g == 0.0 { 1 } else { 2 * i + 1 };
        cells = cells
            .checked_add(
                n1.checked_mul(n2)
                    .ok_or_else(|| limit("hybrid grid overflow"))?,
            )
            .ok_or_else(|| limit("hybrid grid overflow"))?;
        if fixing_dates
            .iter()
            .any(|d| (*d - c.valuation_date) as f64 / 365.0 == *t)
        {
            layers = layers
                .checked_add(n2)
                .ok_or_else(|| limit("FX fixing layers overflow"))?;
        }
    }
    if layers
        .checked_mul(legal.count)
        .is_none_or(|x| x > bounds.states)
        || cells
            .checked_mul(layers)
            .and_then(|x| x.checked_mul(legal.count))
            .is_none_or(|x| x > bounds.nodes)
    {
        return Err(limit(
            "joint spot/FX/legal grid exceeds max_nodes or max_legal_states",
        ));
    }
    let mut grid = PairGrid {
        times,
        primary: vec![vec![m.spot]],
        secondary: vec![vec![secondary_root]],
        rows: vec![],
        fixing_offsets: vec![None; n + 1],
        fixings: vec![if fixing_dates.iter().any(|d| *d < c.valuation_date) {
            secondary_root
        } else {
            pair.fixings().0
        }],
    };
    let mut center_s = 0.0;
    let mut center_x = 0.0;
    for i in 0..n {
        let t = grid.times[i];
        let u = grid.times[i + 1];
        let dt = u - t;
        let r = m.instantaneous_rate(t, u);
        let q = m.average_borrow_rate(t, u);
        let hazard = m.average_hazard_rate(t, u);
        if ![r, q, hazard].iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite hybrid curve interval"));
        }
        let p = marginal(sigma, dt, h)?;
        let p2 = marginal(sigma2, dt, g)?;
        let row = joint_row(p, p2, h, g, rho * sigma * sigma2 * dt)?;
        let ex: f64 = (0..3).map(|j| p[j] * ((j as f64 - 1.0) * h).exp()).sum();
        let ey: f64 = (0..3).map(|j| p2[j] * ((j as f64 - 1.0) * g).exp()).sum();
        let exy: f64 = (0..3)
            .flat_map(|a| {
                (0..3).map(move |b| row[a][b] * ((a as f64 - 1.0) * h + (b as f64 - 1.0) * g).exp())
            })
            .sum();
        let (ds, dx) = match pair {
            PairContract::Cross(cfg) => {
                let origin =
                    (m.valuation_date - cfg.foreign_discount_curve.reference_date) as f64 / 365.0;
                let rf = -(cfg.foreign_discount_curve.discount_factor(u + origin)
                    / cfg.foreign_discount_curve.discount_factor(t + origin))
                .ln()
                    / dt;
                let dx = (r - rf) * dt - ey.ln();
                ((r - q + hazard) * dt - dx - exy.ln(), dx)
            }
            PairContract::Ah(cfg) => {
                let mut proxy = m.clone();
                proxy.borrow_curve = Some(cfg.h_carry_curve.clone());
                let origin =
                    (m.valuation_date - cfg.hkd_discount_curve.reference_date) as f64 / 365.0;
                let qh = proxy.average_borrow_rate(t + origin, u + origin);
                if !qh.is_finite() {
                    return Err(invalid("H carry extrapolation is outside domain"));
                }
                (
                    (r - q + hazard) * dt - ex.ln(),
                    (r - qh + hazard) * dt - ey.ln(),
                )
            }
        };
        if h == 0.0 && t > 0.0 {
            let date = crate::afv::numerical_date(c, t);
            if (date - c.valuation_date) as f64 / 365.0 == t {
                let old = grid.primary[i][0];
                let mut ex = old;
                for event in c.events_on(date) {
                    if let Some(action) = crate::afv::continuation_action(&event.kind) {
                        ex = corporate_action_spot(ex, action);
                    }
                }
                let dividends: f64 = if m.dividends.iter().any(|d| d.date == date) {
                    m.dividends
                        .iter()
                        .filter(|d| d.date == date)
                        .map(|d| d.amount)
                        .sum()
                } else {
                    c.events_on(date)
                        .iter()
                        .filter(|e| matches!(e.kind, EventKind::Dividend))
                        .map(|e| e.cash_amount)
                        .sum()
                };
                ex = (ex - dividends).max(0.0);
                if old > 0.0 {
                    center_s += (ex / old).ln();
                }
            }
        }
        center_s += ds;
        center_x += dx;
        grid.primary.push(axis(m.spot, center_s, h, i + 1));
        grid.secondary
            .push(axis(secondary_root, center_x, g, i + 1));
        grid.rows.push(row);
    }
    for i in 0..=n {
        if fixing_dates
            .iter()
            .any(|d| (*d - c.valuation_date) as f64 / 365.0 == grid.times[i])
        {
            grid.fixing_offsets[i] = Some(grid.fixings.len());
            grid.fixings.extend(&grid.secondary[i]);
        }
    }
    if grid
        .primary
        .iter()
        .flat_map(|v| v.iter())
        .any(|x| !nonnegative(*x))
        || grid
            .secondary
            .iter()
            .flat_map(|v| v.iter())
            .any(|x| !positive(*x))
    {
        return Err(invalid("hybrid grid overflows"));
    }
    Ok(grid)
}

fn root_reset_anchor(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut anchored = contract.clone();
    for event in contract.events_on(contract.valuation_date) {
        if let EventKind::Reset {
            price,
            trigger: None,
            ..
        } = event.kind
        {
            let strike = anchored.state.conversion_price.min(price);
            anchored.state.conversion_ratio *= anchored.state.conversion_price / strike;
            anchored.state.conversion_price = strike;
        }
    }
    anchored
}

fn domestic_parity(
    valuation: &mut ConvertibleBondReport,
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    pair: &PairContract<'_>,
) {
    let (root, _, _) = pair.secondary();
    let (initial, dates) = pair.fixings();
    let fixing = if dates.contains(&contract.valuation_date) {
        root
    } else {
        initial
    };
    let anchored = root_reset_anchor(contract);
    valuation.parity = pair.payoff(anchored.state.conversion_ratio, market.spot, root, fixing)
        * 100.0
        / contract.spec.spec.face_per_unit;
    valuation.premium =
        valuation.model_price * 100.0 / contract.spec.spec.face_per_unit - valuation.parity;
}

fn pair_price(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    pair: &PairContract<'_>,
) -> Result<PriceComponents, CbPricingError> {
    let anchored = root_reset_anchor(contract);
    let contract = &anchored;
    market.validate_for_pricing()?;
    let spec = &contract.spec.spec;
    if market.cross_currency.is_some()
        || market.equity_smile.is_some()
        || spec.default_terms.equity_loss != 1.0
        || spec.default_terms.accrued_coupon
        || !spec.default_terms.policy.deterministic_supported()
        || spec.conversion_settlement.settlement_lag_days != 0
        || spec.conversion.settlement_lag_days != 0
        || spec.issuer_calls.iter().any(|c| c.notice_days > 0)
        || spec.holder_puts.iter().any(|p| p.notice_days > 0)
        || spec.resets.iter().any(|r| r.trigger.is_some())
        || spec.make_whole.is_some()
    {
        return Err(CbPricingError::UnsupportedClause("hybrid lattice requires flat single-name diffusion, principal recovery, immediate settlement and deterministic resets; notice commitments, conditional resets and make-whole are unsupported".into()));
    }
    if spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
        && spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
        && spec
            .corporate_actions
            .iter()
            .any(|a| matches!(a, CorporateAction::Dividend { .. }))
    {
        return Err(CbPricingError::UnsupportedClause(
            "spot-dependent EB dividend strike requires an additional strike layer".into(),
        ));
    }
    let legal = LegalLayers::new(contract, pair.limits().states)?;
    let grid = pair_grid(contract, market, pair, &legal)?;
    let layers = legal.count * grid.fixings.len();
    let n = grid.times.len() - 1;
    let mut future = Vec::<f64>::new();
    let mut future_b = Vec::<f64>::new();
    let recovery = market
        .credit_recovery
        .unwrap_or(spec.default_terms.recovery_rate);
    let recovery = if spec.credit_support.secured || spec.credit_support.guarantor.is_some() {
        0.25 + 0.75 * recovery
    } else {
        recovery
    };
    for step in (0..=n).rev() {
        let t = grid.times[step];
        let ss = &grid.primary[step];
        let xx = &grid.secondary[step];
        let cells = ss.len() * xx.len();
        let mut raw = vec![0.0; cells * layers];
        let mut raw_b = vec![0.0; cells * layers];
        if step < n {
            let dt = grid.times[step + 1] - t;
            let r = market.instantaneous_rate(t, grid.times[step + 1]);
            let h = market.average_hazard_rate(t, grid.times[step + 1]);
            let discount = (-(r + h) * dt).exp();
            let source = h
                * recovery
                * contract.outstanding_principal_after_events_at(t)
                * annuity(r + h, dt);
            let ns = grid.primary[step + 1].len();
            let nx = grid.secondary[step + 1].len();
            for layer in 0..layers {
                for i in 0..ss.len() {
                    for j in 0..xx.len() {
                        let index = layer * cells + i * xx.len() + j;
                        for a in 0..3 {
                            for b in 0..3 {
                                let p = grid.rows[step][a][b];
                                if p == 0.0 {
                                    continue;
                                }
                                let si = if ns == 1 { 0 } else { i + a };
                                let xj = if nx == 1 { 0 } else { j + b };
                                let dst = layer * ns * nx + si * nx + xj;
                                raw[index] += p * future[dst];
                                raw_b[index] += p * future_b[dst];
                            }
                        }
                        raw[index] = discount * raw[index] + source;
                        raw_b[index] = discount * raw_b[index] + source;
                    }
                }
            }
        }
        let date = crate::afv::numerical_date(contract, t);
        let exact = (date - contract.valuation_date) as f64 / 365.0 == t;
        let events = if exact { contract.events_on(date) } else { &[] };
        let observation = exact && step > 0 && contract.calendar.is_business_day(date)?;
        let before = conversion_terms_at(contract, Some(date), !exact);
        let after = conversion_terms_at(contract, Some(date), true);
        let available = contract.conversion_is_available(date);
        let dividend = if step > 0 {
            let market_dividend: f64 = market
                .dividends
                .iter()
                .filter(|d| exact && d.date == date)
                .map(|d| d.amount)
                .sum();
            if market.dividends.iter().any(|d| exact && d.date == date) {
                market_dividend
            } else {
                events
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::Dividend))
                    .map(|e| e.cash_amount)
                    .sum()
            }
        } else {
            0.0
        };
        let mut current = vec![0.0; raw.len()];
        let mut current_b = vec![0.0; raw.len()];
        for fixing in 0..grid.fixings.len() {
            for state in 0..legal.count {
                for (i, &s) in ss.iter().enumerate() {
                    for (j, &x) in xx.iter().enumerate() {
                        let index = (fixing * legal.count + state) * cells + i * xx.len() + j;
                        let mut ex_spot = s;
                        if step > 0 {
                            for e in events {
                                if let Some(a) = crate::afv::continuation_action(&e.kind) {
                                    ex_spot = corporate_action_spot(ex_spot, a);
                                }
                            }
                            ex_spot = (ex_spot - dividend).max(0.0);
                        }
                        let next_state = if observation {
                            legal.observe(state, date, ex_spot, after.0, false)
                        } else {
                            state
                        };
                        let next_fixing =
                            grid.fixing_offsets[step].map_or(fixing, |offset| offset + j);
                        let layer = next_fixing * legal.count + next_state;
                        let zero = raw_b[layer * cells + j];
                        let value_at = |array: &[f64], cash_zero: f64| {
                            if ss.len() == 1 {
                                array[layer * cells + j]
                            } else if ex_spot < ss[0] {
                                cash_zero + ex_spot / ss[0] * (array[layer * cells + j] - cash_zero)
                            } else {
                                let hi =
                                    ss.partition_point(|s| *s < ex_spot).clamp(1, ss.len() - 1);
                                let lo = hi - 1;
                                let weight = (ex_spot - ss[lo]) / (ss[hi] - ss[lo]);
                                (1.0 - weight) * array[layer * cells + lo * xx.len() + j]
                                    + weight * array[layer * cells + hi * xx.len() + j]
                            }
                        };
                        let mut value = value_at(&raw, zero);
                        let mut bond = value_at(&raw_b, zero);
                        let conversion =
                            pair.payoff(after.1, ex_spot, x, grid.fixings[next_fixing]);
                        let pre_conversion = pair.payoff(before.1, s, x, grid.fixings[fixing]);
                        let active = |e: &ResolvedEvent| match &e.kind {
                            EventKind::IssuerCall { trigger, .. }
                            | EventKind::HolderPut { trigger, .. } => {
                                legal.active(next_state, e, trigger.as_ref())
                            }
                            _ => true,
                        };
                        let winner =
                            contract
                                .event_book
                                .conflict_policy
                                .priority
                                .iter()
                                .find(|p| {
                                    events.iter().any(|e| {
                                        exercise_priority(&e.kind).as_ref() == Some(p) && active(e)
                                    })
                                });
                        let deterministic_default =
                            events.iter().find(|e| matches!(e.kind, EventKind::Default));
                        let mandatory = events
                            .iter()
                            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
                        for e in events {
                            if e.kind.is_exercise()
                                && (exercise_priority(&e.kind).as_ref() != winner || !active(e))
                            {
                                continue;
                            }
                            match &e.kind {
                                EventKind::Coupon | EventKind::Redemption => {
                                    value += e.cash_amount;
                                    bond += e.cash_amount;
                                }
                                EventKind::CorporateAction(a)
                                    if crate::afv::continuation_action(&e.kind).is_some() =>
                                {
                                    let _ = a;
                                    value += e.cash_amount;
                                    bond += e.cash_amount;
                                }
                                EventKind::IssuerCall { price, .. } => {
                                    let ceiling = if available {
                                        price.max(conversion)
                                    } else {
                                        *price
                                    };
                                    if ceiling < value {
                                        value = ceiling;
                                        bond = if available && conversion > *price {
                                            0.0
                                        } else {
                                            *price
                                        };
                                    }
                                }
                                EventKind::HolderPut { price, .. } => {
                                    if *price > value {
                                        value = *price;
                                        bond = *price;
                                    }
                                }
                                EventKind::MandatoryConversion => {
                                    value = conversion;
                                    bond = 0.0;
                                }
                                _ => {}
                            }
                        }
                        if let Some(e) = deterministic_default {
                            value = default_settlement(contract, date, e.cash_amount);
                            bond = value;
                        } else if available && !mandatory {
                            let exercise = conversion.max(pre_conversion);
                            if exercise > value {
                                value = exercise;
                                bond = 0.0;
                            }
                        }
                        current[index] = value;
                        current_b[index] = bond;
                    }
                }
            }
        }
        if current.iter().chain(&current_b).any(|x| !x.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        future = current;
        future_b = current_b;
    }
    let value = future[legal.initial];
    let floor = future_b[legal.initial];
    let mut diagnostics =
        crate::diagnostics::ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability.status = CapabilityStatus::Approximation;
    diagnostics.capability.mode = "resolved two-factor moment-matched lattice".into();
    diagnostics.capability.details=vec!["nonnegative joint rows conserve domestic FX and stock-product moments; bounded exact rolling masks and FX-fixing layers; deterministic reset strikes".into()];
    diagnostics.convergence.grid_sizes =
        vec![grid.primary[n].len() * grid.secondary[n].len() * layers];
    diagnostics.convergence.time_steps = vec![n];
    diagnostics.action_trace.event_count = contract.event_book.events.len();
    Ok((value, floor, value - floor, diagnostics))
}

pub fn price_cross_currency_ccb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CrossCurrencyCcbConfig,
) -> Result<HybridCcbReport, CbPricingError> {
    validate_cross(config, contract.valuation_date)?;
    let price =
        |c: &ResolvedConvertibleBond, m: &ConvertibleMarketSnapshot, _: &DiagnosticsRequest| {
            pair_price(c, m, &PairContract::Cross(config))
        };
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    let mut valuation = price_with_callback(contract, market, &request, &price)?;
    domestic_parity(
        &mut valuation,
        contract,
        market,
        &PairContract::Cross(config),
    );
    let clause_attribution = clause_attribution_with(contract, market, &|c, m, _| {
        price(c, m, &config.diagnostics).map(|r| r.0)
    })?;
    let bump = config.risk.spot_bump;
    if !positive(bump) || bump >= 1.0 {
        return Err(invalid("FX bump must be in (0,1)"));
    }
    let mut up = config.clone();
    let mut down = config.clone();
    up.fx_spot_dom_per_for *= 1.0 + bump;
    down.fx_spot_dom_per_for *= 1.0 - bump;
    let fx_delta = (pair_price(contract, market, &PairContract::Cross(&up))?.0
        - pair_price(contract, market, &PairContract::Cross(&down))?.0)
        / (up.fx_spot_dom_per_for - down.fx_spot_dom_per_for);
    Ok(HybridCcbReport {
        valuation,
        clause_attribution,
        fx_delta,
        secondary_equity_delta: None,
        proxy_hedge: None,
    })
}

pub fn price_ah_dual_listed_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AhDualListedCcbConfig,
) -> Result<HybridCcbReport, CbPricingError> {
    validate_ah(config, contract.valuation_date)?;
    let price =
        |c: &ResolvedConvertibleBond, m: &ConvertibleMarketSnapshot, _: &DiagnosticsRequest| {
            pair_price(c, m, &PairContract::Ah(config))
        };
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    let mut valuation = price_with_callback(contract, market, &request, &price)?;
    domestic_parity(&mut valuation, contract, market, &PairContract::Ah(config));
    let clause_attribution = clause_attribution_with(contract, market, &|c, m, _| {
        price(c, m, &config.diagnostics).map(|r| r.0)
    })?;
    let bump = config.risk.spot_bump;
    if !positive(bump) || bump >= 1.0 {
        return Err(invalid("secondary spot bump must be in (0,1)"));
    }
    let mut up = config.clone();
    let mut down = config.clone();
    up.fx_spot_cny_per_hkd *= 1.0 + bump;
    down.fx_spot_cny_per_hkd *= 1.0 - bump;
    let fx_delta = (pair_price(contract, market, &PairContract::Ah(&up))?.0
        - pair_price(contract, market, &PairContract::Ah(&down))?.0)
        / (up.fx_spot_cny_per_hkd - down.fx_spot_cny_per_hkd);
    up = config.clone();
    down = config.clone();
    up.h_spot *= 1.0 + bump;
    down.h_spot *= 1.0 - bump;
    let h_delta = (pair_price(contract, market, &PairContract::Ah(&up))?.0
        - pair_price(contract, market, &PairContract::Ah(&down))?.0)
        / (up.h_spot - down.h_spot);
    let sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| invalid("equity volatility required"))?
        .flat_volatility;
    let y = config.h_spot * config.fx_spot_cny_per_hkd;
    let (_, sigma_y, rho) = PairContract::Ah(config).secondary();
    let delta = if config.risk.include_greeks {
        valuation.greeks.delta
    } else {
        let mut u = market.clone();
        let mut d = market.clone();
        u.spot *= 1.0 + bump;
        d.spot *= 1.0 - bump;
        if let Some(s) = &mut u.equity_surface {
            s.spot = u.spot;
        }
        if let Some(s) = &mut d.equity_surface {
            s.spot = d.spot;
        }
        (price(contract, &u, &config.diagnostics)?.0 - price(contract, &d, &config.diagnostics)?.0)
            / (u.spot - d.spot)
    };
    let executable_a = config.a_hedge_shares.min(config.a_sellable_shares);
    let residual_a = (delta - executable_a) * market.spot * sigma;
    let direct_h = h_delta / config.fx_spot_cny_per_hkd;
    let proxy_hedge = if sigma_y > 0.0 {
        let unconstrained = direct_h + residual_a * rho / (y * sigma_y);
        let constrained = unconstrained.clamp(
            config.h_min_shares,
            config.h_max_shares.min(config.h_locate_capacity_shares),
        );
        let residual_h = (direct_h - constrained) * y * sigma_y;
        Some(AhProxyHedgeDiagnostics {
            unconstrained_h_shares: unconstrained,
            constrained_h_shares: constrained,
            executable_a_shares: executable_a,
            blocked_a_shares: (config.a_hedge_shares - executable_a).abs(),
            residual_variance: (residual_a * residual_a
                + residual_h * residual_h
                + 2.0 * rho * residual_a * residual_h)
                .max(0.0),
        })
    } else {
        None
    };
    Ok(HybridCcbReport {
        valuation,
        clause_attribution,
        fx_delta,
        secondary_equity_delta: Some(h_delta),
        proxy_hedge,
    })
}
