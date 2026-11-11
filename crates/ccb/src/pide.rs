//! Resolved jump and multi-currency kernels. Prices and risks are cash per
//! contract unit; primary deltas are with respect to the raw primary share.
use crate::afv::ift::Jet;
use crate::afv::{AfvPdeConfig, price_afv_with_jumps};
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
    parameters: Vec<JumpRiskParameter>,
    pub(crate) tangent_enabled: std::cell::Cell<bool>,
    tangent_bins: Vec<(JumpJet, JumpJet)>,
    pub(crate) rollbacks: std::cell::Cell<usize>,
    tangent_output: std::cell::RefCell<Option<JumpGridTangents>>,
    topology_kink: std::cell::Cell<bool>,
    geometry: Option<PreparedJumpGeometry>,
    pending_recovery_lane: Option<usize>,
    separate_pending_recovery: bool,
    aggregate_work: bool,
    transport_steps: std::cell::Cell<usize>,
    work_used: std::cell::Cell<usize>,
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
            parameters: Vec::new(),
            tangent_enabled: std::cell::Cell::new(false),
            tangent_bins: Vec::new(),
            rollbacks: std::cell::Cell::new(0),
            tangent_output: std::cell::RefCell::new(None),
            topology_kink: std::cell::Cell::new(false),
            geometry: None,
            pending_recovery_lane: None,
            separate_pending_recovery: false,
            aggregate_work: false,
            transport_steps: std::cell::Cell::new(0),
            work_used: std::cell::Cell::new(0),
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
            let raw = self.grid_intensity * (w[1] - w[0]) / 0.1;
            if self.geometry.is_none()
                && raw >= 1.0
                && (raw - raw.round()).abs() <= 32.0 * f64::EPSILON.sqrt() * raw.max(1.0)
            {
                self.topology_kink.set(true);
            }
            let n = raw.ceil().max(1.0);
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
    pub(crate) fn check_tangent_cells(
        &self,
        nodes: usize,
        steps: usize,
        max_cells: usize,
    ) -> Result<(), CbPricingError> {
        if self.has_tangents()
            && (nodes
                .checked_mul(steps)
                .and_then(|n| n.checked_mul(2 * 33))
                .is_none_or(|n| n > max_cells)
                || nodes.checked_mul(33 * 16).is_none_or(|n| n > max_cells))
        {
            return Err(limit(
                "jump value/cash tangent lanes exceed max_working_cells",
            ));
        }
        Ok(())
    }
    pub(crate) fn check_work(&self, nodes: usize, steps: usize) -> Result<(), CbPricingError> {
        if nodes
            .checked_mul(steps)
            .and_then(|x| x.checked_mul(if self.has_tangents() { 33 } else { 1 }))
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
        self.record_transport(spots.len(), false)?;
        let prob = self.lambda * dt;
        let jump_mean: f64 = self.bins.iter().map(|(x, p)| x * p).sum();
        // Normalize the stock moment, never the row mass. The Bernoulli jump
        // step converges to the compound-Poisson generator as dt -> 0.
        let forward = ((r - q + h) * dt).exp() / (1.0 + prob * (jump_mean - 1.0));
        let dx = (spots[1] / spots[0]).ln();
        let diffusion = self.diffusion_row(forward, sigma, dt, dx)?;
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
/// Preserve both pre-interpolation stock moments. If a drift-centred row
/// is infeasible, translate the support instead of discarding diffusion.
fn jump_diffusion_row<T: Real>(
    forward: T,
    sigma: T,
    dt: f64,
    dx: f64,
) -> Result<Vec<(T, T)>, CbPricingError> {
    if sigma.val() == 0.0 {
        return Ok(vec![(forward, T::one())]);
    }
    let width = ((sigma.val() * (3.0 * dt).sqrt()).max(forward.val().ln().abs() * 1.1) / dx)
        .ceil()
        .max(1.0)
        * dx;
    let up = width.exp_m1();
    let down = (-width).exp_m1();
    let mean = forward - T::one();
    let second = forward * forward * (sigma * sigma * dt).exp() - T::one() - mean * 2.0;
    let pu = (second - mean * down) / (up * (up - down));
    let pd = (second - mean * up) / (down * (down - up));
    if pu.val() >= 0.0 && pd.val() >= 0.0 && pu.val() + pd.val() <= 1.0 {
        return Ok(vec![
            (T::from_f64(1.0 + down), pd),
            (T::one(), T::one() - pu - pd),
            (T::from_f64(1.0 + up), pu),
        ]);
    }
    let width = width.max(((sigma.val().powi(2) * dt + std::f64::consts::LN_2) / dx).ceil() * dx);
    let up = width.exp_m1();
    let down = (-width).exp_m1();
    let second = (sigma * sigma * dt).exp() - T::one();
    let pu = second / (up * (up - down));
    let pd = second / (down * (down - up));
    if ![pu.val(), pd.val(), up, down].iter().all(|p| p.is_finite())
        || pu.val() < 0.0
        || pd.val() < 0.0
        || pu.val() + pd.val() > 1.0
    {
        return Err(CbPricingError::Solver(
            "jump diffusion stock moments have no finite nonnegative row".into(),
        ));
    }
    Ok(vec![
        (forward * (1.0 + down), pd),
        (forward, T::one() - pu - pd),
        (forward * (1.0 + up), pu),
    ])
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
    let law = JumpLaw::new(jumps, config)?;
    price_jump_with_law(contract, market, config, &law).map(|(report, _)| report)
}

fn price_jump_with_law(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
    law: &JumpLaw,
) -> Result<(JumpAfvPideReport, Option<JumpGridTangents>), CbPricingError> {
    let anchored = root_reset_anchor(contract);
    let contract = &anchored;
    validate_jump_contract(contract, market, config)?;
    let price = |c: &ResolvedConvertibleBond,
                 m: &ConvertibleMarketSnapshot,
                 d: &DiagnosticsRequest,
                 straight: bool|
     -> Result<PriceComponents, CbPricingError> {
        let mut afv = config.afv;
        if straight {
            afv.mandatory_terms = None;
        }
        let mut r = price_afv_with_jumps(c, m, &afv, d, &law)?;
        {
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
    let tangent_result = law.tangent_output.borrow().clone();
    law.tangent_enabled.set(false);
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
            parameters: Vec::new(),
            tangent_enabled: std::cell::Cell::new(false),
            tangent_bins: Vec::new(),
            rollbacks: std::cell::Cell::new(0),
            tangent_output: std::cell::RefCell::new(None),
            topology_kink: std::cell::Cell::new(false),
            geometry: None,
            pending_recovery_lane: None,
            separate_pending_recovery: false,
            aggregate_work: false,
            transport_steps: std::cell::Cell::new(0),
            work_used: std::cell::Cell::new(0),
        };
        let control = price_afv_with_jumps(
            contract,
            market,
            &config.afv,
            &config.diagnostics,
            &no_jumps,
        )?
        .total_price;
        law.rollbacks
            .set(law.rollbacks.get() + no_jumps.rollbacks.get());
        control
    };
    Ok((
        JumpAfvPideReport {
            jump_convexity_uplift: valuation.model_price - control,
            valuation,
            clause_attribution,
        },
        tangent_result,
    ))
}

fn validate_jump_contract(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
) -> Result<(), CbPricingError> {
    if contract.valuation_date != market.valuation_date
        || contract.spec.spec.currency != market.currency
        || contract.spec.spec.venue != market.venue
    {
        return Err(invalid(
            "jump market identity must match the resolved contract",
        ));
    }
    crate::resolve::validate_clause_owners(contract)?;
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
    Ok(())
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
        let n_calls = c
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter(|c| c.trigger.is_some())
            .count();
        let n_resets = c
            .spec
            .spec
            .resets
            .iter()
            .filter(|c| c.trigger.is_some())
            .count();
        for (index, (rule, start, end, protection, waivers, prefix)) in
            calls.chain(puts).enumerate()
        {
            let space = TriggerStateSpace::new(rule, max)
                .map_err(|_| limit("rolling trigger state space exceeds max_legal_states"))?;
            let stride = out.count;
            out.count = out
                .count
                .checked_mul(space.state_count)
                .filter(|n| *n <= max)
                .ok_or_else(|| limit("joint trigger state space exceeds max_legal_states"))?;
            let offset = if index < n_calls {
                index
            } else {
                index + n_resets
            };
            let counter = crate::resolve::owning_counter(c, offset)?;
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
            && price > 0.0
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
    require_immediate_conversion(contract)?;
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
    let mut grid = pair_grid(contract, market, pair, &legal)?;
    // A=0 is a live H-share claim, not the bond cash component. Keep a
    // separate zero-A row under the secondary marginal generator and events.
    let a_zero_values = matches!(pair, PairContract::Ah(_));
    if a_zero_values {
        for row in &mut grid.primary {
            row.insert(0, 0.0);
        }
        let work = grid
            .primary
            .iter()
            .zip(&grid.secondary)
            .try_fold(0usize, |sum, (s, x)| {
                s.len()
                    .checked_mul(x.len())
                    .and_then(|n| n.checked_mul(legal.count))
                    .and_then(|n| n.checked_mul(grid.fixings.len()))
                    .and_then(|n| sum.checked_add(n))
            });
        if work.is_none_or(|n| n > pair.limits().nodes) {
            return Err(limit("A/H zero boundary exceeds max_nodes"));
        }
    }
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
                                let si = if a_zero_values && i == 0 {
                                    0
                                } else if ns == 1 {
                                    0
                                } else if a_zero_values && ns == 2 {
                                    1
                                } else {
                                    i + a
                                };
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
        let terms_date = crate::afv::conversion_eligibility_date(contract, t);
        let before = conversion_terms_at(contract, Some(terms_date), !exact);
        let after = conversion_terms_at(contract, Some(terms_date), true);
        let available =
            contract.conversion_is_available(crate::afv::conversion_eligibility_date(contract, t));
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
                        let mut value = value_at(
                            &raw,
                            if a_zero_values {
                                raw[layer * cells + j]
                            } else {
                                zero
                            },
                        );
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
    let root_index = legal.initial * grid.primary[0].len() + usize::from(a_zero_values);
    let value = future[root_index];
    let floor = future_b[root_index];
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

/// Resolve legacy/new lag fields without silently choosing between contradictory terms.
pub(crate) fn effective_conversion_lag(
    contract: &ResolvedConvertibleBond,
) -> Result<u32, CbPricingError> {
    let old = contract.spec.spec.conversion.settlement_lag_days;
    let new = contract.spec.spec.conversion_settlement.settlement_lag_days;
    if old != 0 && new != 0 && old != new {
        return Err(invalid("contradictory conversion settlement lags"));
    }
    Ok(old.max(new))
}

pub(crate) fn require_immediate_conversion(
    contract: &ResolvedConvertibleBond,
) -> Result<(), CbPricingError> {
    if effective_conversion_lag(contract)? != 0 {
        return Err(CbPricingError::UnsupportedClause(
            "delayed conversion requires an explicit conversion-delivery policy".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpRiskParameter {
    FlatVolatility,
    ParallelRate,
    ParallelHazard,
    DiscountPillar(usize),
    HazardPillar(usize),
    ParallelBorrow,
    Recovery,
    JumpIntensity,
    MertonMean,
    MertonStdDev,
    KouUpProbability,
    KouUpDecay,
    KouDownDecay,
}

pub struct JumpTangentRequest<'a> {
    pub parameters: &'a [JumpRiskParameter],
    pub include_spatial_greeks: bool,
    pub theta_days: Option<u32>,
}

pub struct JumpAfvTangentReport {
    pub valuation: JumpAfvPideReport,
    /// Derivatives in request order, cash per contract unit per parameter unit.
    pub price_tangents: Vec<f64>,
    pub cash_component_tangents: Vec<f64>,
    pub spatial_delta: f64,
    pub spatial_gamma: f64,
    pub spatial_vanna: Option<f64>,
    pub active_set_kink: bool,
    /// Includes convergence, control, attribution and optional theta rollbacks.
    pub primal_rollbacks: usize,
}

type JumpJet = Jet<32>;
fn jc(x: f64) -> JumpJet {
    JumpJet::from_value(x)
}
use ql_ad::Real;

#[derive(Clone)]
struct JumpGridTangents {
    values: Vec<f64>,
    spots: Vec<f64>,
    derivatives: Vec<[f64; 32]>,
    cash_derivatives: Vec<[f64; 32]>,
    kink: bool,
}

impl JumpLaw {
    pub(crate) fn has_tangents(&self) -> bool {
        self.tangent_enabled.get()
    }

    fn seed(&self, x: f64, parameter: JumpRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|j| {
                f64::from(
                    self.parameters.get(j) == Some(&parameter)
                        && self.pending_recovery_lane != Some(j),
                )
            }),
        }
    }

    fn prepare_tangents(
        &mut self,
        model: CcbJumpModel,
        config: &JumpAfvPideConfig,
        market: &ConvertibleMarketSnapshot,
        parameters: &[JumpRiskParameter],
    ) -> Result<(), CbPricingError> {
        if parameters.len() > 32 {
            return Err(limit("at most 32 jump tangent lanes are supported"));
        }
        for p in parameters {
            match p {
                JumpRiskParameter::MertonMean | JumpRiskParameter::MertonStdDev
                    if !matches!(model, CcbJumpModel::Merton { .. }) =>
                {
                    return Err(invalid("Merton tangent requested on Kou model"));
                }
                JumpRiskParameter::KouUpProbability
                | JumpRiskParameter::KouUpDecay
                | JumpRiskParameter::KouDownDecay
                    if !matches!(model, CcbJumpModel::Kou { .. }) =>
                {
                    return Err(invalid("Kou tangent requested on Merton model"));
                }
                JumpRiskParameter::DiscountPillar(i) if *i >= market.discount_curve.times.len() => {
                    return Err(invalid("discount pillar index out of range"));
                }
                JumpRiskParameter::HazardPillar(i)
                    if market
                        .credit_curve
                        .as_ref()
                        .is_none_or(|c| *i >= c.hazard_rates.len()) =>
                {
                    return Err(invalid("hazard pillar index out of range"));
                }
                _ => {}
            }
        }
        self.parameters = parameters.to_vec();
        self.tangent_enabled.set(true);
        self.topology_kink.set(match model {
            CcbJumpModel::Merton {
                lambda, sigma_j, ..
            } => lambda == 0.0 || sigma_j == 0.0,
            CcbJumpModel::Kou { lambda, p_up, .. } => lambda == 0.0 || p_up == 0.0 || p_up == 1.0,
        });
        let mut bins = Vec::new();
        let mean;
        match model {
            CcbJumpModel::Merton { mu_j, sigma_j, .. } => {
                let mu = self.seed(mu_j, JumpRiskParameter::MertonMean);
                let sigma = self.seed(sigma_j, JumpRiskParameter::MertonStdDev);
                mean = (mu + sigma * sigma * 0.5).exp();
                if sigma_j == 0.0 {
                    bins.push((mu.exp(), jc(1.0)));
                } else if let Some(edges) =
                    self.geometry.as_ref().and_then(|g| g.merton_edges.as_ref())
                {
                    let cdf = |x: f64, shift: JumpJet| {
                        if x.is_infinite() {
                            jc(if x > 0.0 { 1.0 } else { 0.0 })
                        } else {
                            ((jc(x) - mu) / sigma - shift).norm_cdf()
                        }
                    };
                    for edges in edges.windows(2) {
                        let mass = cdf(edges[1], jc(0.0)) - cdf(edges[0], jc(0.0));
                        let moment = mean * (cdf(edges[1], sigma) - cdf(edges[0], sigma));
                        if mass.val > 1e-300 && moment.val > 0.0 {
                            bins.push((moment / mass, mass));
                        }
                    }
                } else {
                    let n = config.jump_nodes;
                    let width =
                        ql_math::inv_norm_cdf(1.0 - config.jump_tail_tolerance * 0.5).max(4.0);
                    for i in 0..n {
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
                        let p = ql_math::norm_cdf(hi) - ql_math::norm_cdf(lo);
                        let cdf = |x: f64| {
                            if x.is_infinite() {
                                jc(if x > 0.0 { 1.0 } else { 0.0 })
                            } else {
                                (jc(x) - sigma).norm_cdf()
                            }
                        };
                        if p > 0.0 {
                            bins.push((mean * (cdf(hi) - cdf(lo)) / p, jc(p)));
                        }
                    }
                }
            }
            CcbJumpModel::Kou {
                p_up,
                eta_up,
                eta_down,
                ..
            } => {
                let p = self.seed(p_up, JumpRiskParameter::KouUpProbability);
                let up = self.seed(eta_up, JumpRiskParameter::KouUpDecay);
                let down = self.seed(eta_down, JumpRiskParameter::KouDownDecay);
                mean = p * up / (up - 1.0) + (jc(1.0) - p) * down / (down + 1.0);
                let n = config.jump_nodes / 2;
                for (eta, sign, weight) in [(up, 1.0_f64, p), (down, -1.0_f64, jc(1.0) - p)] {
                    // Finite adaptive endpoints move with eta; the infinite tail is analytic.
                    let end = self.geometry.as_ref().map_or_else(
                        || jc(-config.jump_tail_tolerance.ln()) / (eta - sign.max(0.0)),
                        |g| jc(g.kou_ends[usize::from(sign < 0.0)]),
                    );
                    for i in 0..n {
                        let lo = end * i as f64 / n as f64;
                        let hi = (i + 1 < n).then_some(end * (i + 1) as f64 / n as f64);
                        let difference = |rate: JumpJet| {
                            let low = (-rate * lo).exp();
                            hi.map_or(low, |hi| low * (jc(1.0) - (-rate * (hi - lo)).exp()))
                        };
                        let mass = difference(eta);
                        let moment = eta / (eta - sign) * difference(eta - sign);
                        if mass.val > 0.0 {
                            bins.push((moment / mass, mass * weight));
                        }
                    }
                }
            }
        }
        let mass = bins.iter().fold(jc(0.0), |a, x| a + x.1);
        let moment = bins.iter().fold(jc(0.0), |a, x| a + x.0 * x.1 / mass);
        self.tangent_bins = bins
            .into_iter()
            .map(|(x, p)| (x * mean / moment, p / mass))
            .collect();
        // Use identical primal representatives for the differentiated operator.
        self.bins = self
            .tangent_bins
            .iter()
            .map(|(x, p)| (x.val, p.val))
            .collect();
        Ok(())
    }

    pub(crate) fn event_seeds(
        &self,
        market: &ConvertibleMarketSnapshot,
        left: f64,
        right: f64,
    ) -> [[f64; 32]; 6] {
        let mut seeds = [[0.0; 32]; 6];
        for (lane, p) in self.parameters.iter().enumerate() {
            if self.pending_recovery_lane == Some(lane) {
                continue;
            }
            match p {
                JumpRiskParameter::FlatVolatility => seeds[1][lane] = 1.0,
                JumpRiskParameter::ParallelRate => seeds[2][lane] = 1.0,
                JumpRiskParameter::ParallelHazard => seeds[3][lane] = 1.0,
                JumpRiskParameter::Recovery => seeds[4][lane] = 1.0,
                JumpRiskParameter::ParallelBorrow => seeds[5][lane] = 1.0,
                JumpRiskParameter::DiscountPillar(i) => {
                    let discounts = market
                        .discount_curve
                        .discounts
                        .iter()
                        .enumerate()
                        .map(|(j, &d)| {
                            let mut v = jc(d);
                            if j == *i {
                                v.d[lane] = -market.discount_curve.times[j] * d;
                            }
                            v
                        })
                        .collect();
                    let curve = DiscountCurve::new(
                        market.valuation_date,
                        market.discount_curve.times.clone(),
                        discounts,
                    );
                    let r = -(curve.discount_factor(right) / curve.discount_factor(left)).ln()
                        / (right - left);
                    seeds[2][lane] = r.d[lane];
                }
                JumpRiskParameter::HazardPillar(i) => {
                    if let Some(curve) = &market.credit_curve {
                        let start = if *i == 0 {
                            0.0
                        } else {
                            curve.pillar_times[i - 1]
                        };
                        let end = if *i + 1 == curve.pillar_times.len() {
                            f64::INFINITY
                        } else {
                            curve.pillar_times[*i]
                        };
                        seeds[3][lane] =
                            (right.min(end) - left.max(start)).max(0.0) / (right - left);
                    }
                }
                _ => {}
            }
        }
        seeds
    }

    pub(crate) fn save_tangents<const N: usize, const B: usize>(
        &self,
        spots: &[f64],
        values: &[f64],
        _bonds: &[f64],
        derivatives: &[[f64; N]],
        cash: &[[f64; B]],
        exercise_kink: bool,
    ) {
        assert!(N == 32 && B == 32, "jump output requires 32 tangent lanes");
        *self.tangent_output.borrow_mut() = Some(JumpGridTangents {
            spots: spots.to_vec(),
            values: values.to_vec(),
            derivatives: derivatives
                .iter()
                .map(|row| std::array::from_fn(|j| row[j]))
                .collect(),
            cash_derivatives: cash
                .iter()
                .map(|row| std::array::from_fn(|j| row[j]))
                .collect(),
            kink: exercise_kink
                || self.topology_kink.get()
                || self.bins.iter().all(|(y, _)| *y == 1.0),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transport_jets(
        &self,
        spots: &[f64],
        values: &[JumpJet],
        bonds: &[JumpJet],
        dt: f64,
        r: JumpJet,
        q: JumpJet,
        h: JumpJet,
        sigma: JumpJet,
        recovery: JumpJet,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.record_transport(spots.len(), true)?;
        let probability = self.seed(self.lambda, JumpRiskParameter::JumpIntensity) * dt;
        let mean = self
            .tangent_bins
            .iter()
            .fold(jc(0.0), |a, (x, p)| a + *x * *p);
        let forward = ((r - q + h) * dt).exp() / (jc(1.0) + probability * (mean - 1.0));
        let dx = (spots[1] / spots[0]).ln();
        let diffusion = self.diffusion_row(forward, sigma, dt, dx)?;
        let discount = (-(r + h) * dt).exp();
        let source = h * recovery * jet_annuity(r + h, dt);
        let mut out = vec![jc(0.0); spots.len()];
        let mut cash = out.clone();
        for (i, &s) in spots.iter().enumerate() {
            for &(d, p) in &diffusion {
                let target = d * s;
                out[i] +=
                    p * (jc(1.0) - probability) * self.interpolate(spots, values, bonds[0], target);
                cash[i] +=
                    p * (jc(1.0) - probability) * self.interpolate(spots, bonds, bonds[0], target);
                // Keep zero-intensity and zero-side-mass derivatives alive.
                for &(jump, mass) in &self.tangent_bins {
                    out[i] += p
                        * probability
                        * mass
                        * self.interpolate(spots, values, bonds[0], target * jump);
                    cash[i] += p
                        * probability
                        * mass
                        * self.interpolate(spots, bonds, bonds[0], target * jump);
                }
            }
            out[i] = discount * out[i] + source;
            cash[i] = discount * cash[i] + source;
        }
        if out
            .iter()
            .chain(&cash)
            .any(|v| !v.val.is_finite() || v.d.iter().any(|d| !d.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok((out, cash))
    }
}

fn jet_annuity(rate: JumpJet, dt: f64) -> JumpJet {
    let (value, derivative) = crate::afv::recovery_annuity(rate.val, dt);
    JumpJet {
        val: value,
        d: rate.d.map(|d| d * derivative),
    }
}

pub(crate) fn jet_linear<const N: usize>(
    spots: &[f64],
    values: &[Jet<N>],
    zero: Jet<N>,
    target: Jet<N>,
) -> Jet<N> {
    if target.val < spots[0] {
        return zero + target.max_val(Jet::from_value(0.0)) / spots[0] * (values[0] - zero);
    }
    let hi = spots
        .partition_point(|s| *s < target.val)
        .clamp(1, spots.len() - 1);
    let lo = hi - 1;
    values[lo] + (target - spots[lo]) / (spots[hi] - spots[lo]) * (values[hi] - values[lo])
}
fn stock_reconstruction(spots: &[f64], values: &[f64], mid: usize) -> (f64, f64) {
    let a = spots[mid] - spots[mid - 1];
    let b = spots[mid + 1] - spots[mid];
    let delta = -b * values[mid - 1] / (a * (a + b))
        + (b - a) * values[mid] / (a * b)
        + a * values[mid + 1] / (b * (a + b));
    let gamma = 2.0
        * (values[mid - 1] / (a * (a + b)) - values[mid] / (a * b)
            + values[mid + 1] / (b * (a + b)));
    (delta, gamma)
}

pub fn price_jump_diffusion_afv_pide_with_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: CcbJumpModel,
    config: &JumpAfvPideConfig,
    risk: &JumpTangentRequest<'_>,
) -> Result<JumpAfvTangentReport, CbPricingError> {
    if risk
        .theta_days
        .is_some_and(|d| d == 0 || d > i32::MAX as u32)
    {
        return Err(invalid("invalid theta days"));
    }
    let mut law = JumpLaw::new(jumps, config)?;
    law.prepare_tangents(jumps, config, market, risk.parameters)?;
    let mut cfg = *config;
    cfg.risk.include_greeks = false;
    let (mut valuation, grid) = price_jump_with_law(contract, market, &cfg, &law)?;
    let grid = grid.ok_or_else(|| invalid("missing jump tangent grid"))?;
    let mid = grid.spots.len() / 2;
    let price_tangents = grid.derivatives[mid][..risk.parameters.len()].to_vec();
    let cash_component_tangents = grid.cash_derivatives[mid][..risk.parameters.len()].to_vec();
    let (spatial_delta, spatial_gamma) = if risk.include_spatial_greeks {
        stock_reconstruction(&grid.spots, &grid.values, mid)
    } else {
        (0.0, 0.0)
    };
    let spatial_vanna = risk
        .parameters
        .iter()
        .position(|p| *p == JumpRiskParameter::FlatVolatility)
        .filter(|_| risk.include_spatial_greeks)
        .map(|lane| {
            stock_reconstruction(
                &grid.spots,
                &grid.derivatives.iter().map(|d| d[lane]).collect::<Vec<_>>(),
                mid,
            )
            .0
        });
    let greeks = &mut valuation.valuation.greeks;
    greeks.delta = spatial_delta;
    greeks.gamma = spatial_gamma;
    for (p, &value) in risk.parameters.iter().zip(&price_tangents) {
        match p {
            JumpRiskParameter::FlatVolatility => greeks.vega = value,
            JumpRiskParameter::ParallelRate => greeks.rho = value,
            JumpRiskParameter::ParallelHazard => greeks.cs01 = value,
            _ => {}
        }
    }
    if let Some(days) = risk.theta_days {
        let rolled = crate::risk::rolled_price_with(contract, market, days as i32, &|c, m| {
            price_afv_with_jumps(
                c,
                m,
                &cfg.afv,
                &DiagnosticsRequest {
                    include_convergence: false,
                    ..cfg.diagnostics
                },
                &law,
            )
            .map(|r| r.total_price)
        })?;
        greeks.theta = (rolled - valuation.valuation.model_price) / days as f64;
    }
    Ok(JumpAfvTangentReport {
        valuation,
        price_tangents,
        cash_component_tangents,
        spatial_delta,
        spatial_gamma,
        spatial_vanna,
        active_set_kink: grid.kink,
        primal_rollbacks: law.rollbacks.get(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingDividendEntitlement {
    NoneBeforeDelivery,
    FromElection,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PendingDefaultSettlement {
    Zero,
    DeliverPostDefaultShares,
    CashRecoveryFractionOfElectionValue(f64),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConversionDeliveryPolicy {
    pub dividend_entitlement: PendingDividendEntitlement,
    pub default_settlement: PendingDefaultSettlement,
    pub adjust_elected_shares_for_corporate_actions: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConversionDelivery {
    pub election_date: Date,
    pub settlement_date: Date,
    pub shares: f64,
    /// Residual principal/cash-in-lieu fixed at election, not a fractional share.
    pub fixed_cash: f64,
    pub election_value_for_recovery: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConversionDeliverySlices {
    pub election_dates: Vec<Date>,
    pub settlement_dates: Vec<Date>,
    /// Cash per contract unit, in the AFV physical spot-grid order.
    pub values: Vec<Vec<f64>>,
    pub cash_components: Vec<Vec<f64>>,
    /// Election, requested parameter, then spot-grid order.
    pub tangents: Vec<Vec<Vec<f64>>>,
}

fn pending_default_date(
    contract: &ResolvedConvertibleBond,
) -> Result<Option<Date>, CbPricingError> {
    if let Some(event) = contract
        .event_book
        .events
        .iter()
        .find(|e| matches!(e.kind, EventKind::Default))
    {
        return Ok(Some(event.date));
    }
    contract
        .spec
        .spec
        .default_terms
        .default_date
        .map(|date| {
            contract
                .calendar
                .adjust(date, ql_time::BusinessDayConvention::Following)
                .map_err(CbPricingError::from)
        })
        .transpose()
}

fn validate_delivery_policy(
    contract: &ResolvedConvertibleBond,
    policy: &ConversionDeliveryPolicy,
) -> Result<(), CbPricingError> {
    effective_conversion_lag(contract)?;
    if let PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) =
        policy.default_settlement
        && (!r.is_finite() || !(0.0..=1.0).contains(&r))
    {
        return Err(invalid("pending recovery must lie in [0,1]"));
    }
    if contract.spec.spec.default_terms.equity_loss != 1.0 {
        return Err(CbPricingError::UnsupportedClause(
            "pending delivery currently requires total-loss equity default".into(),
        ));
    }
    Ok(())
}

/// Elect on the post-action side. Fractional shares settle as residual
/// principal cash at the election strike; position rounding is done only here.
pub fn resolve_conversion_delivery(
    contract: &ResolvedConvertibleBond,
    election_date: Date,
    units: f64,
    election_spot: f64,
    policy: &ConversionDeliveryPolicy,
) -> Result<ResolvedConversionDelivery, CbPricingError> {
    resolve_delivery_election(
        contract,
        election_date,
        units,
        election_spot,
        policy,
        false,
        None,
    )
}

fn resolve_delivery_election(
    contract: &ResolvedConvertibleBond,
    election_date: Date,
    units: f64,
    election_spot: f64,
    policy: &ConversionDeliveryPolicy,
    authorized_forced: bool,
    terms: Option<(f64, f64)>,
) -> Result<ResolvedConversionDelivery, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    let spec = &contract.spec.spec;
    if !units.is_finite()
        || units
            < spec
                .conversion
                .minimum_units
                .max(spec.conversion_settlement.minimum_units)
        || !nonnegative(election_spot)
        || (!authorized_forced && !contract.conversion_is_available(election_date))
    {
        return Err(invalid("invalid conversion election date, units or spot"));
    }
    if pending_default_date(contract)?.is_some_and(|d| d <= election_date) {
        return Err(invalid(
            "conversion cannot be elected after contractual default",
        ));
    }
    let lag = effective_conversion_lag(contract)?;
    let settlement_date = if lag == 0 {
        election_date
    } else {
        let adjusted = contract
            .calendar
            .adjust(election_date, ql_time::BusinessDayConvention::Following)?;
        contract.calendar.advance_business_days(adjusted, lag)?
    };
    let (strike, ratio) =
        terms.unwrap_or_else(|| conversion_terms_at(contract, Some(election_date), true));
    let raw_shares = units * ratio;
    if !raw_shares.is_finite() || raw_shares >= (1_u64 << 53) as f64 {
        return Err(limit("conversion share count exceeds exact integer range"));
    }
    let shares = raw_shares.floor();
    let residual = raw_shares - shares;
    if residual > 0.0
        && !(spec.conversion.fractional_cash_in_lieu
            && spec.conversion_settlement.fractional_cash_in_lieu)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fractional conversion requires explicit cash-in-lieu terms".into(),
        ));
    }
    let accrued = if spec.conversion.accrued_interest
        || spec.conversion_settlement.accrued_interest_on_conversion
    {
        if election_date != contract.valuation_date {
            return Err(CbPricingError::UnsupportedClause(
                "future accrued conversion cash requires a resolved election-date state".into(),
            ));
        }
        crate::analytics::accrued_interest_per_100(contract) * spec.face_per_unit / 100.0 * units
    } else {
        0.0
    };
    let fixed_cash = residual * strike + accrued;
    let election_value_for_recovery = shares * election_spot + fixed_cash;
    if !fixed_cash.is_finite() || !election_value_for_recovery.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(ResolvedConversionDelivery {
        election_date,
        settlement_date,
        shares,
        fixed_cash,
        election_value_for_recovery,
    })
}

fn delivery_spots(
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
) -> Result<Vec<f64>, CbPricingError> {
    if config.afv.spot_nodes < 3
        || config.afv.time_steps == 0
        || !config.afv.smoothing_width.is_finite()
        || config.afv.smoothing_width < 0.0
    {
        return Err(invalid("invalid delivery grid or smoothing parameters"));
    }
    let n = config.afv.spot_nodes.max(15) | 1;
    if n > config.afv.max_working_cells
        || !positive(config.afv.log_half_width)
        || !positive(market.spot)
    {
        return Err(limit("invalid or oversized delivery spot grid"));
    }
    let spots: Vec<_> = (0..n)
        .map(|i| {
            market.spot
                * (-config.afv.log_half_width
                    + 2.0 * config.afv.log_half_width * i as f64 / (n - 1) as f64)
                    .exp()
        })
        .collect();
    if spots.iter().any(|s| !positive(*s)) {
        return Err(invalid("delivery spot grid overflows its finite domain"));
    }
    Ok(spots)
}

#[derive(Clone)]
struct DeliveryBasis {
    share: Vec<JumpJet>,
    share_cash: Vec<JumpJet>,
    cash: Vec<JumpJet>,
    recovery: Vec<JumpJet>,
}

fn pending_action_factor(
    action: &CorporateAction,
    policy: &ConversionDeliveryPolicy,
) -> Result<f64, CbPricingError> {
    if !policy.adjust_elected_shares_for_corporate_actions {
        return Ok(1.0);
    }
    match action {
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. } => Ok(*factor),
        CorporateAction::DownwardReset { .. }
        | CorporateAction::Dividend { .. }
        | CorporateAction::PartialRedemption { .. } => Ok(1.0),
        CorporateAction::EquityDistribution {
            bonus_share_rate,
            new_share_rate,
            ..
        } if *new_share_rate == 0.0 => Ok(1.0 + bonus_share_rate),
        _ => Err(CbPricingError::UnsupportedClause(
            "pending rights/additional issues require explicit subscription entitlements".into(),
        )),
    }
}

/// One streamed basis rollback per settlement cohort; cash and recovery are
/// distinct bases because election-value recovery freezes a third amount.
#[allow(clippy::too_many_arguments)]
fn delivery_basis_cohort(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JumpAfvPideConfig,
    law: &JumpLaw,
    policy: &ConversionDeliveryPolicy,
    spots: &[f64],
    settlement: Date,
    elections: &[Date],
) -> Result<std::collections::BTreeMap<Date, DeliveryBasis>, CbPricingError> {
    let start = *elections
        .iter()
        .min()
        .ok_or_else(|| invalid("empty delivery cohort"))?;
    let horizon = (settlement - market.valuation_date) as f64 / 365.0;
    let start_time = (start - market.valuation_date) as f64 / 365.0;
    if start_time < 0.0 || horizon < start_time {
        return Err(invalid("delivery basis dates precede valuation"));
    }
    let n = spots.len();
    let mut basis = DeliveryBasis {
        share: spots.iter().map(|s| jc(*s)).collect(),
        share_cash: vec![jc(0.0); n],
        cash: vec![jc(1.0); n],
        recovery: vec![jc(0.0); n],
    };
    let mut times = vec![start_time, horizon];
    let count = ((horizon - start_time) * config.afv.time_steps.max(8) as f64)
        .ceil()
        .max(1.0);
    if count > config.afv.max_working_cells as f64 {
        return Err(limit("delivery time grid exceeds resource bound"));
    }
    for i in 1..count as usize {
        times.push(start_time + (horizon - start_time) * i as f64 / count);
    }
    times.extend(
        elections
            .iter()
            .map(|d| (*d - market.valuation_date) as f64 / 365.0),
    );
    times.extend(
        market
            .curve_knot_times(horizon)
            .into_iter()
            .filter(|t| *t > start_time),
    );
    let actions = delivery_passive_maps(contract, market, start, settlement)?;
    times.extend(
        actions
            .keys()
            .map(|date| (*date - market.valuation_date) as f64 / 365.0),
    );
    if let Some(date) = pending_default_date(contract)?.filter(|d| *d > start && *d <= settlement) {
        times.push((date - market.valuation_date) as f64 / 365.0);
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    let times = law.refine_times(&times, n * 33 * 4, config.afv.max_working_cells)?;
    law.check_work(n * 3, times.len())?;
    let pending_recovery = match policy.default_settlement {
        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => {
            if let Some(lane) = law.pending_recovery_lane {
                let mut value = jc(r);
                value.d[lane] = 1.0;
                value
            } else if law.separate_pending_recovery {
                jc(r)
            } else {
                law.seed(r, JumpRiskParameter::Recovery)
            }
        }
        _ => jc(0.0),
    };
    let default_date = pending_default_date(contract)?;
    let mut output = std::collections::BTreeMap::new();
    for index in (0..times.len()).rev() {
        let t = times[index];
        let date = market.valuation_date.add_days((t * 365.0).round() as i32);
        let exact = (date - market.valuation_date) as f64 / 365.0 == t;
        // Elections are post-action; capture before pulling this event back.
        if exact && elections.contains(&date) {
            output.insert(date, basis.clone());
        }
        if exact && date > start {
            if default_date == Some(date) {
                basis.share.fill(jc(0.0));
                basis.share_cash.fill(jc(0.0));
                basis.cash.fill(jc(0.0));
                basis.recovery.fill(pending_recovery);
            } else {
                for action in actions.get(&date).into_iter().flatten().rev() {
                    let factor = pending_action_factor(action, policy)?;
                    let entitled = if policy.dividend_entitlement
                        == PendingDividendEntitlement::FromElection
                    {
                        match action {
                            CorporateAction::Dividend {
                                amount_per_share, ..
                            } => *amount_per_share,
                            CorporateAction::EquityDistribution {
                                cash_dividend_per_share,
                                ..
                            } => *cash_dividend_per_share,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let old = basis.clone();
                    for (i, &spot) in spots.iter().enumerate() {
                        let target = jc(corporate_action_spot(spot, action));
                        basis.share[i] = jet_linear(spots, &old.share, old.share_cash[0], target)
                            * factor
                            + entitled;
                        basis.share_cash[i] =
                            jet_linear(spots, &old.share_cash, old.share_cash[0], target) * factor
                                + entitled;
                    }
                }
            }
        }
        if index == 0 {
            break;
        }
        let left = times[index - 1];
        let dt = t - left;
        let seeds = law.event_seeds(market, left, t);
        let jet = |val, row: usize| JumpJet { val, d: seeds[row] };
        let r = jet(market.instantaneous_rate(left, t), 2);
        let h = jet(market.average_hazard_rate(left, t), 3);
        let q = jet(market.average_borrow_rate(left, t), 5);
        let sigma = jet(
            market
                .equity_surface
                .ok_or_else(|| invalid("delivery volatility missing"))?
                .flat_volatility,
            1,
        );
        (basis.share, basis.share_cash) = law.transport_jets(
            spots,
            &basis.share,
            &basis.share_cash,
            dt,
            r,
            q,
            h,
            sigma,
            jc(0.0),
        )?;
        let discount = (-(r + h) * dt).exp();
        let source = h * pending_recovery * jet_annuity(r + h, dt);
        for i in 0..n {
            basis.cash[i] *= discount;
            basis.recovery[i] = discount * basis.recovery[i] + source;
        }
    }
    Ok(output)
}

pub fn price_conversion_delivery_slices(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    election_dates: &[Date],
    risk_parameters: &[JumpRiskParameter],
) -> Result<ConversionDeliverySlices, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    market.validate_for_pricing()?;
    if market.cross_currency.is_some()
        || config.afv.jdcev.is_some()
        || config.afv.use_volatility_smile
    {
        return Err(CbPricingError::UnsupportedClause(
            "delivery bases require flat single-currency total-loss dynamics".into(),
        ));
    }
    let spots = delivery_spots(market, config)?;
    if election_dates
        .len()
        .checked_mul(spots.len())
        .and_then(|n| n.checked_mul(4 * 33 + risk_parameters.len() + 2))
        .is_none_or(|n| n > config.afv.max_working_cells)
    {
        return Err(limit("delivery slice tensor exceeds max_working_cells"));
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(model, config)?;
    law.prepare_tangents(model, config, market, risk_parameters)?;
    let mut cohorts: std::collections::BTreeMap<Date, Vec<Date>> =
        std::collections::BTreeMap::new();
    let mut resolved = Vec::new();
    for &date in election_dates {
        let delivery = resolve_conversion_delivery(contract, date, 1.0, market.spot, policy)?;
        // Whole-share rounding is position dependent: unit slices are not a
        // license to multiply arbitrary fractional positions.
        if conversion_terms_at(contract, Some(date), true).1.fract() != 0.0 {
            return Err(CbPricingError::UnsupportedClause(
                "nonlinear fractional election requires an explicit ResolvedConversionDelivery"
                    .into(),
            ));
        }
        cohorts
            .entry(delivery.settlement_date)
            .or_default()
            .push(date);
        resolved.push(delivery);
    }
    let mut bases = std::collections::BTreeMap::new();
    for (settlement, dates) in cohorts {
        for (date, basis) in delivery_basis_cohort(
            contract, market, config, &law, policy, &spots, settlement, &dates,
        )? {
            bases.insert((date, settlement), basis);
        }
    }
    let mut report = ConversionDeliverySlices {
        election_dates: election_dates.to_vec(),
        settlement_dates: Vec::new(),
        values: Vec::new(),
        cash_components: Vec::new(),
        tangents: Vec::new(),
    };
    for delivery in resolved {
        let basis = &bases[&(delivery.election_date, delivery.settlement_date)];
        let values: Vec<_> = spots
            .iter()
            .enumerate()
            .map(|(i, &spot)| {
                basis.share[i] * delivery.shares
                    + basis.cash[i] * delivery.fixed_cash
                    + basis.recovery[i] * (delivery.shares * spot + delivery.fixed_cash)
            })
            .collect();
        report.settlement_dates.push(delivery.settlement_date);
        report.values.push(values.iter().map(|v| v.val).collect());
        report.cash_components.push(
            spots
                .iter()
                .enumerate()
                .map(|(i, &spot)| {
                    (basis.share_cash[i] * delivery.shares
                        + basis.cash[i] * delivery.fixed_cash
                        + basis.recovery[i] * (delivery.shares * spot + delivery.fixed_cash))
                        .val
                })
                .collect(),
        );
        report.tangents.push(
            (0..risk_parameters.len())
                .map(|lane| values.iter().map(|v| v.d[lane]).collect())
                .collect(),
        );
    }
    Ok(report)
}

/// Price an already elected position, including dates beyond bond maturity.
/// Settled deliveries/default payments have zero remaining ex-claim value.
pub fn price_resolved_conversion_delivery(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    delivery: &ResolvedConversionDelivery,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    risk_parameters: &[JumpRiskParameter],
) -> Result<(f64, Vec<f64>), CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    market.validate_for_pricing()?;
    if market.cross_currency.is_some()
        || config.afv.jdcev.is_some()
        || config.afv.use_volatility_smile
    {
        return Err(CbPricingError::UnsupportedClause(
            "pending delivery requires flat single-currency dynamics".into(),
        ));
    }

    if market.valuation_date < delivery.election_date
        || delivery.settlement_date < delivery.election_date
        || ![
            delivery.shares,
            delivery.fixed_cash,
            delivery.election_value_for_recovery,
        ]
        .iter()
        .all(|x| nonnegative(*x))
    {
        return Err(invalid("invalid frozen delivery state"));
    }
    if market.valuation_date >= delivery.settlement_date
        || pending_default_date(contract)?.is_some_and(|d| d <= market.valuation_date)
    {
        return Ok((0.0, vec![0.0; risk_parameters.len()]));
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(model, config)?;
    law.prepare_tangents(model, config, market, risk_parameters)?;
    let spots = delivery_spots(market, config)?;
    let mut shares = delivery.shares;
    for action in &contract.spec.spec.corporate_actions {
        let date = contract
            .calendar
            .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
        if date > delivery.election_date && date <= market.valuation_date {
            shares *= pending_action_factor(action, policy)?;
        }
    }
    let bases = delivery_basis_cohort(
        contract,
        market,
        config,
        &law,
        policy,
        &spots,
        delivery.settlement_date,
        &[market.valuation_date],
    )?;
    let basis = &bases[&market.valuation_date];
    let i = spots.len() / 2;
    let value = basis.share[i] * shares
        + basis.cash[i] * delivery.fixed_cash
        + basis.recovery[i] * delivery.election_value_for_recovery;
    Ok((value.val, value.d[..risk_parameters.len()].to_vec()))
}

/// Explicit-policy entry point. Legacy routes continue to reject unspecified
/// delivery economics. Elections are on exchange-session post-action nodes.
pub fn price_cb_with_conversion_delivery_policy(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
) -> Result<ConvertibleBondReport, CbPricingError> {
    validate_delivery_policy(contract, policy)?;
    if config.risk.include_greeks
        && effective_conversion_lag(contract)? > 0
        && contract
            .valuation_date
            .add_days(config.risk.theta_days as i32)
            >= contract.spec.spec.maturity_date
    {
        return Err(CbPricingError::UnsupportedClause("theta crossing conversion election requires the explicit frozen pending-delivery state".into()));
    }
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, d| {
        delivery_cb_core(c, m, jumps, config, policy, d)
    })
}

fn delivery_cb_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    diagnostics: &DiagnosticsRequest,
) -> Result<PriceComponents, CbPricingError> {
    let result = delivery_engine(
        contract,
        market,
        jumps,
        config,
        policy,
        &DeliveryClauseConfig::default(),
        &[],
    )?;
    Ok(delivery_components(contract, diagnostics, &result))
}

/// Immutable numerical geometry for one admitted calibration box. Translated
/// diffusion support avoids the adaptive centred/fallback switch entirely.
#[derive(Clone)]
pub(crate) struct PreparedJumpGeometry {
    merton_edges: Option<Vec<f64>>,
    kou_ends: [f64; 2],
    sigma_max: f64,
    lambda_max: f64,
}
impl PreparedJumpGeometry {
    pub(crate) fn new(
        low: CcbJumpModel,
        high: CcbJumpModel,
        sigma_max: f64,
        config: &JumpAfvPideConfig,
    ) -> Result<Self, CbPricingError> {
        JumpLaw::new(low, config)?;
        JumpLaw::new(high, config)?;
        if !nonnegative(sigma_max) {
            return Err(invalid("invalid prepared volatility bound"));
        }
        let mut g = Self {
            merton_edges: None,
            kou_ends: [0.0; 2],
            sigma_max,
            lambda_max: 0.0,
        };
        match (low, high) {
            (
                CcbJumpModel::Merton { mu_j: lo, .. },
                CcbJumpModel::Merton {
                    lambda,
                    mu_j: hi,
                    sigma_j,
                },
            ) => {
                g.lambda_max = lambda;
                let w = ql_math::inv_norm_cdf(1.0 - config.jump_tail_tolerance * 0.5).max(4.0)
                    * sigma_j;
                let n = config.jump_nodes;
                let mut edges = vec![f64::NEG_INFINITY];
                for i in 0..n - 1 {
                    edges.push(lo - w + (hi - lo + 2.0 * w).max(1e-8) * i as f64 / (n - 2) as f64);
                }
                edges.push(f64::INFINITY);
                g.merton_edges = Some(edges);
            }
            (
                CcbJumpModel::Kou {
                    eta_up, eta_down, ..
                },
                CcbJumpModel::Kou { lambda, .. },
            ) => {
                g.lambda_max = lambda;
                g.kou_ends = [
                    -config.jump_tail_tolerance.ln() / (eta_up - 1.0),
                    -config.jump_tail_tolerance.ln() / eta_down,
                ];
            }
            _ => return Err(invalid("calibration must use one jump family")),
        }
        Ok(g)
    }
}
impl JumpLaw {
    fn diffusion_row<T: Real>(
        &self,
        forward: T,
        sigma: T,
        dt: f64,
        dx: f64,
    ) -> Result<Vec<(T, T)>, CbPricingError> {
        if let Some(g) = &self.geometry {
            if sigma.val() > g.sigma_max + 1e-12 || sigma.val() < 0.0 {
                return Err(invalid("trial leaves prepared diffusion domain"));
            }
            let variance = g.sigma_max.powi(2) * dt;
            let width = ((2.02 * (0.5 * variance.exp_m1().sqrt()).asinh())
                .max((3.0 * variance).sqrt())
                / dx)
                .ceil()
                .max(1.0)
                * dx;
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let second = (sigma * sigma * dt).exp() - T::one();
            let pu = second / (up * (up - down));
            let pd = second / (down * (down - up));
            if ![pu.val(), pd.val(), forward.val()]
                .iter()
                .all(|v| v.is_finite())
                || pu.val() < 0.0
                || pd.val() < 0.0
                || pu.val() + pd.val() > 1.0
                || forward.val() <= 0.0
            {
                return Err(invalid("trial leaves positive prepared transition domain"));
            }
            return Ok(vec![
                (forward * (1.0 + down), pd),
                (forward, T::one() - pu - pd),
                (forward * (1.0 + up), pu),
            ]);
        }
        let raw = (sigma.val() * (3.0 * dt).sqrt()).max(forward.val().ln().abs() * 1.1) / dx;
        if sigma.val() == 0.0
            || (raw - raw.round()).abs() <= 32.0 * f64::EPSILON.sqrt() * raw.abs().max(1.0)
        {
            self.topology_kink.set(true);
        }
        if sigma.val() > 0.0 {
            let width = raw.ceil().max(1.0) * dx;
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let mean = forward.val() - 1.0;
            let second =
                forward.val().powi(2) * (sigma.val().powi(2) * dt).exp() - 1.0 - 2.0 * mean;
            let pu = (second - mean * down) / (up * (up - down));
            let pd = (second - mean * up) / (down * (down - up));
            if [pu, pd, 1.0 - pu - pd]
                .iter()
                .any(|p| p.abs() < 32.0 * f64::EPSILON.sqrt())
            {
                self.topology_kink.set(true);
            }
        }
        let row = jump_diffusion_row(forward, sigma, dt, dx)?;
        if row
            .iter()
            .any(|(_, p)| p.val().abs() < 1e-12 || (p.val() - 1.0).abs() < 1e-12)
        {
            self.topology_kink.set(true);
        }
        Ok(row)
    }
}

#[derive(Clone)]
pub(crate) struct PreparedJumpResult {
    pub price: f64,
    pub cash: f64,
    pub jacobian: Vec<f64>,
    pub cash_jacobian: Vec<f64>,
    pub kink: bool,
    pub solves: usize,
}
pub(crate) fn price_prepared_jump_core(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    model: CcbJumpModel,
    config: &JumpAfvPideConfig,
    parameters: &[JumpRiskParameter],
    geometry: &PreparedJumpGeometry,
) -> Result<PreparedJumpResult, CbPricingError> {
    validate_jump_contract(contract, market, config)?;
    let anchored = root_reset_anchor(contract);
    let mut law = JumpLaw::new(model, config)?;
    law.geometry = Some(geometry.clone());
    law.grid_intensity = geometry.lambda_max;
    if law.lambda > geometry.lambda_max + 1e-12 {
        return Err(invalid("trial leaves prepared intensity domain"));
    }
    law.prepare_tangents(model, config, market, parameters)?;
    let diagnostics = DiagnosticsRequest {
        include_convergence: false,
        ..config.diagnostics
    };
    let price = price_afv_with_jumps(&anchored, market, &config.afv, &diagnostics, &law)?;
    let grid = law.tangent_output.borrow();
    let grid = grid
        .as_ref()
        .ok_or_else(|| invalid("missing prepared tangent grid"))?;
    let mid = grid.spots.len() / 2;
    Ok(PreparedJumpResult {
        price: price.total_price,
        cash: price.bond_floor,
        jacobian: grid.derivatives[mid][..parameters.len()].to_vec(),
        cash_jacobian: grid.cash_derivatives[mid][..parameters.len()].to_vec(),
        kink: grid.kink,
        solves: law.rollbacks.get(),
    })
}

/// One canonical forward sequence, including actions beyond bond maturity.
/// Backward callers reverse this sequence as a whole, never by action class.
fn delivery_passive_maps(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    start: Date,
    end: Date,
) -> Result<std::collections::BTreeMap<Date, Vec<CorporateAction>>, CbPricingError> {
    let mut maps: std::collections::BTreeMap<Date, Vec<CorporateAction>> =
        std::collections::BTreeMap::new();
    for action in &contract.spec.spec.corporate_actions {
        action.validate()?;
        let date = contract
            .calendar
            .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
        if date > start
            && date <= end
            && !matches!(
                action,
                CorporateAction::DownwardReset { .. } | CorporateAction::PartialRedemption { .. }
            )
        {
            maps.entry(date).or_default().push(action.clone());
        }
    }
    for event in &contract.event_book.events {
        if event.date <= start || event.date > end {
            continue;
        }
        let actions = maps.entry(event.date).or_default();
        if actions.iter().any(|a| a.source_id() == event.source_id) {
            continue;
        }
        match &event.kind {
            EventKind::Dividend => actions.push(CorporateAction::Dividend {
                source_id: event.source_id.clone(),
                ex_date: event.date,
                amount_per_share: event.cash_amount,
            }),
            EventKind::CorporateAction(action)
                if !matches!(
                    action,
                    CorporateAction::DownwardReset { .. }
                        | CorporateAction::PartialRedemption { .. }
                ) =>
            {
                actions.push(action.clone())
            }
            _ => {}
        }
    }
    for dividend in &market.dividends {
        if dividend.date > start && dividend.date <= end {
            maps.entry(dividend.date).or_default();
        }
    }
    for (&date, actions) in &mut maps {
        if market.dividends.iter().any(|d| d.date == date) {
            let total: f64 = market
                .dividends
                .iter()
                .filter(|d| d.date == date)
                .map(|d| d.amount)
                .sum();
            let embedded: f64 = actions
                .iter()
                .filter_map(|a| match a {
                    CorporateAction::EquityDistribution {
                        cash_dividend_per_share,
                        ..
                    } => Some(*cash_dividend_per_share),
                    _ => None,
                })
                .sum();
            if total < embedded {
                return Err(invalid(
                    "market dividend conflicts with embedded distribution cash",
                ));
            }
            actions.retain(|a| !matches!(a, CorporateAction::Dividend { .. }));
            if total > embedded {
                actions.push(CorporateAction::Dividend {
                    source_id: "market-dividend".into(),
                    ex_date: date,
                    amount_per_share: total - embedded,
                });
            }
        }
        actions.sort_by(|a, b| {
            (a.canonical_rank(), a.source_id()).cmp(&(b.canonical_rank(), b.source_id()))
        });
    }
    Ok(maps)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoticeClock {
    ExchangeSessions,
    CalendarDays {
        adjustment: ql_time::BusinessDayConvention,
    },
    ResolvedSchedules,
}
#[derive(Clone, Debug)]
pub struct DeliveryClauseConfig {
    pub notice_clock: NoticeClock,
    /// Optional source-ID-specific deadlines, superseding the selected clock.
    pub resolved_deadlines: Vec<(String, Date)>,
    pub conversion_during_notice: bool,
    pub puts_during_notice: bool,
    pub resets_during_notice: bool,
    pub conversion_at_call_deadline: bool,
    pub allow_post_maturity_deadlines: bool,
}
impl Default for DeliveryClauseConfig {
    fn default() -> Self {
        Self {
            notice_clock: NoticeClock::ResolvedSchedules,
            resolved_deadlines: vec![],
            conversion_during_notice: true,
            puts_during_notice: true,
            resets_during_notice: true,
            conversion_at_call_deadline: true,
            allow_post_maturity_deadlines: false,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryRiskParameter {
    Market(JumpRiskParameter),
    PendingRecovery,
}
pub struct DeliveryTangentRequest<'a> {
    pub parameters: &'a [DeliveryRiskParameter],
    pub include_spatial_greeks: bool,
}
pub struct ConversionDeliveryTangentReport {
    pub valuation: ConvertibleBondReport,
    pub price_tangents: Vec<f64>,
    pub cash_component_tangents: Vec<f64>,
    pub spatial_delta: f64,
    pub spatial_gamma: f64,
    pub spatial_vanna: Option<f64>,
    pub active_set_kink: bool,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub legal_states: usize,
}

pub fn price_cb_with_conversion_delivery_policy_and_clauses(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
) -> Result<ConvertibleBondReport, CbPricingError> {
    let request = CbPricingRequest {
        risk: config.risk,
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    price_with_callback(contract, market, &request, &|c, m, d| {
        let r = delivery_engine(c, m, jumps, config, delivery, clauses, &[])?;
        Ok(delivery_components(c, d, &r))
    })
}

pub fn price_cb_with_conversion_delivery_policy_and_tangents(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    config: &JumpAfvPideConfig,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &DeliveryTangentRequest<'_>,
) -> Result<ConversionDeliveryTangentReport, CbPricingError> {
    let output = std::cell::RefCell::new(None);
    let request = CbPricingRequest {
        risk: RiskRequest {
            include_greeks: false,
            ..config.risk
        },
        diagnostics: config.diagnostics,
        ..Default::default()
    };
    let mut valuation = price_with_callback(contract, market, &request, &|c, m, d| {
        let r = delivery_engine(c, m, jumps, config, delivery, clauses, risk.parameters)?;
        let result = delivery_components(c, d, &r);
        *output.borrow_mut() = Some(r);
        Ok(result)
    })?;
    let r = output
        .into_inner()
        .ok_or_else(|| invalid("missing delivery tangent result"))?;
    let mid = r.spots.len() / 2;
    let (delta, gamma) = if risk.include_spatial_greeks {
        stock_reconstruction(
            &r.spots,
            &r.value.iter().map(|v| v.val).collect::<Vec<_>>(),
            mid,
        )
    } else {
        (0.0, 0.0)
    };
    let vanna = risk
        .parameters
        .iter()
        .position(|p| *p == DeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility))
        .filter(|_| risk.include_spatial_greeks)
        .map(|j| {
            stock_reconstruction(
                &r.spots,
                &r.value.iter().map(|v| v.d[j]).collect::<Vec<_>>(),
                mid,
            )
            .0
        });
    valuation.greeks.delta = delta;
    valuation.greeks.gamma = gamma;
    Ok(ConversionDeliveryTangentReport {
        valuation,
        price_tangents: r.value[mid].d[..risk.parameters.len()].to_vec(),
        cash_component_tangents: r.cash[mid].d[..risk.parameters.len()].to_vec(),
        spatial_delta: delta,
        spatial_gamma: gamma,
        spatial_vanna: vanna,
        active_set_kink: r.kink,
        primal_rollbacks: r.rollbacks,
        transport_steps: r.steps,
        legal_states: r.states,
    })
}

type DeliveryGrid = (Vec<Vec<JumpJet>>, Vec<Vec<JumpJet>>);
#[derive(Clone)]
struct NoticeClaim {
    start: Date,
    end: Date,
    price: f64,
    put: bool,
}
struct DeliveryEngineResult {
    spots: Vec<f64>,
    value: Vec<JumpJet>,
    cash: Vec<JumpJet>,
    kink: bool,
    rollbacks: usize,
    steps: usize,
    states: usize,
}
struct DeliveryEngine<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    config: &'a JumpAfvPideConfig,
    policy: &'a ConversionDeliveryPolicy,
    clauses: &'a DeliveryClauseConfig,
    law: JumpLaw,
    spots: Vec<f64>,
    times: Vec<f64>,
    legal: LegalLayers,
    resets: Vec<(usize, String)>,
    variants: Vec<ResolvedConvertibleBond>,
    maps: std::collections::BTreeMap<Date, Vec<CorporateAction>>,
    projection_times: Vec<f64>,
    bases: std::cell::RefCell<std::collections::BTreeMap<(Date, Date), DeliveryBasis>>,
    notices: std::collections::BTreeMap<String, DeliveryGrid>,
    kink: std::cell::Cell<bool>,
    rollbacks: std::cell::Cell<usize>,
}
impl LegalLayers {
    fn for_delivery(c: &ResolvedConvertibleBond, max: usize) -> Result<Self, CbPricingError> {
        let mut legal = Self::new(c, max)?;
        let calls = c
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter(|x| x.trigger.is_some())
            .count();
        for (j, (i, reset)) in c
            .spec
            .spec
            .resets
            .iter()
            .enumerate()
            .filter(|(_, x)| x.trigger.is_some())
            .enumerate()
        {
            let space = TriggerStateSpace::new(reset.trigger.unwrap(), max)
                .map_err(|_| limit("delivery reset mask exceeds state bound"))?;
            let stride = legal.count;
            legal.count = legal
                .count
                .checked_mul(space.state_count)
                .filter(|n| *n <= max)
                .ok_or_else(|| limit("delivery joint masks exceed state bound"))?;
            let counter = crate::resolve::owning_counter(c, calls + j)?;
            legal.initial += stride * space.seed_state(counter);
            legal.triggers.push(TriggerLayer {
                space,
                start: c.valuation_date.add_days(1),
                end: c.calendar.adjust(
                    reset.effective_date,
                    ql_time::BusinessDayConvention::Following,
                )?,
                protection: None,
                waivers: vec![],
                prefix: if reset.source_id.is_empty() {
                    format!("reset-{i}")
                } else {
                    reset.source_id.clone()
                },
                stride,
            });
        }
        Ok(legal)
    }
}
fn delivery_components(
    c: &ResolvedConvertibleBond,
    d: &DiagnosticsRequest,
    r: &DeliveryEngineResult,
) -> PriceComponents {
    let mid = r.spots.len() / 2;
    let mut diagnostics =
        crate::diagnostics::ModelDiagnostics::baseline(c.state.event_version.clone());
    diagnostics.capability.status = CapabilityStatus::Approximation;
    diagnostics.capability.mode = "clause-coupled conversion delivery transport".into();
    diagnostics.capability.details.push("post-action exercise; frozen elected claims; backward conditional notice values; exact masks only in ExactDiscreteState mode".into());
    diagnostics.convergence.grid_sizes = vec![r.spots.len()];
    diagnostics.convergence.time_steps = vec![r.steps];
    diagnostics.convergence.values = vec![r.value[mid].val];
    diagnostics.convergence.tolerance = d.convergence_tolerance;
    (
        r.value[mid].val,
        r.cash[mid].val,
        r.value[mid].val - r.cash[mid].val,
        diagnostics,
    )
}
fn notice_deadline(
    c: &ResolvedConvertibleBond,
    event: &ResolvedEvent,
    days: u32,
    clauses: &DeliveryClauseConfig,
) -> Result<Date, CbPricingError> {
    let date = if let Some((_, date)) = clauses
        .resolved_deadlines
        .iter()
        .find(|(id, _)| id == &event.source_id)
    {
        *date
    } else {
        match clauses.notice_clock {
            NoticeClock::ExchangeSessions => c.calendar.advance_business_days(event.date, days)?,
            NoticeClock::CalendarDays { adjustment } => {
                let days = i32::try_from(days).map_err(|_| invalid("notice days overflow"))?;
                c.calendar.adjust(event.date.add_days(days), adjustment)?
            }
            NoticeClock::ResolvedSchedules => c
                .exercise_schedules
                .iter()
                .find(|s| s.source_id == event.source_id)
                .map(|s| s.exercise_date)
                .ok_or_else(|| invalid("missing resolved notice deadline"))?,
        }
    };
    if date < event.date
        || (!clauses.allow_post_maturity_deadlines
            && date
                > c.calendar.adjust(
                    c.spec.spec.maturity_date,
                    ql_time::BusinessDayConvention::Following,
                )?)
    {
        return Err(invalid("unauthorized notice deadline"));
    }
    Ok(date)
}
fn delivery_engine(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &[DeliveryRiskParameter],
) -> Result<DeliveryEngineResult, CbPricingError> {
    crate::resolve::validate_clause_owners(c)?;
    validate_delivery_policy(c, policy)?;
    m.validate_for_pricing()?;
    if c.valuation_date != m.valuation_date
        || c.spec.spec.venue != m.venue
        || c.spec.spec.currency != m.currency
    {
        return Err(invalid("delivery market identity mismatch"));
    }
    let s = &c.spec.spec;
    if cfg.afv.jdcev.is_some()
        || cfg.afv.use_volatility_smile
        || m.cross_currency.is_some()
        || cfg.afv.mandatory_terms.is_some()
        || cfg.afv.dilution.is_some()
        || s.make_whole.is_some()
        || (s.default_terms.accrued_coupon
            && (m
                .credit_curve
                .as_ref()
                .is_some_and(|c| c.hazard_rates.iter().any(|h| *h > 0.0))
                || risk.iter().any(|p| {
                    matches!(
                        p,
                        DeliveryRiskParameter::Market(
                            JumpRiskParameter::ParallelHazard | JumpRiskParameter::HazardPillar(_)
                        )
                    )
                })))
        || !s.default_terms.policy.deterministic_supported()
        || s.resets.iter().any(|r| r.statutory_floor.is_some())
    {
        return Err(CbPricingError::UnsupportedClause("delivery requires flat total-loss dynamics and finite prescribed resets without governance or dilution".into()));
    }
    if risk.len() > 32 {
        return Err(limit("delivery market and pending lanes exceed 32"));
    }
    if risk
        .iter()
        .filter(|p| **p == DeliveryRiskParameter::PendingRecovery)
        .count()
        > 1
    {
        return Err(invalid("duplicate pending recovery direction"));
    }
    if risk.contains(&DeliveryRiskParameter::PendingRecovery)
        && !matches!(
            policy.default_settlement,
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
        )
    {
        return Err(invalid(
            "pending recovery direction requires cash-recovery policy",
        ));
    }
    for (i, (id, _)) in clauses.resolved_deadlines.iter().enumerate() {
        if clauses.resolved_deadlines[..i]
            .iter()
            .any(|(old, _)| old == id)
            || !c.event_book.events.iter().any(|e| {
                &e.source_id == id
                    && matches!(
                        e.kind,
                        EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
                    )
            })
        {
            return Err(invalid("invalid or duplicate notice deadline owner"));
        }
    }
    let exact = cfg.afv.future_trigger_mode == crate::state::FutureTriggerMode::ExactDiscreteState;
    if cfg.afv.future_trigger_mode == crate::state::FutureTriggerMode::UnsupportedClause
        && s.issuer_calls.iter().any(|x| x.trigger.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "trigger mode rejects clauses".into(),
        ));
    }
    let legal = if exact {
        LegalLayers::for_delivery(c, cfg.max_legal_states)?
    } else {
        LegalLayers {
            triggers: vec![],
            count: 1,
            initial: 0,
        }
    };
    let resets: Vec<_> = s
        .resets
        .iter()
        .enumerate()
        .filter(|(_, r)| r.trigger.is_some())
        .map(|(i, r)| {
            (
                i,
                if r.source_id.is_empty() {
                    format!("reset-{i}")
                } else {
                    r.source_id.clone()
                },
            )
        })
        .collect();
    let variants_count = 1usize
        .checked_shl(resets.len() as u32)
        .ok_or_else(|| limit("reset-state product overflow"))?;
    let states = variants_count
        .checked_mul(legal.count)
        .filter(|n| *n <= cfg.max_legal_states)
        .ok_or_else(|| limit("persistent reset/mask product exceeds legal-state bound"))?;
    let spots = delivery_spots(m, cfg)?;
    if states
        .checked_mul(spots.len())
        .and_then(|n| n.checked_mul(33 * 8))
        .is_none_or(|n| n > cfg.afv.max_working_cells)
    {
        return Err(limit(
            "delivery 32-lane state storage exceeds working-cell bound",
        ));
    }
    let mut variants = Vec::with_capacity(variants_count);
    for mask in 0..variants_count {
        let mut variant = root_reset_anchor(c);
        variant.state.reset_active = false;
        for event in &mut variant.event_book.events {
            if let Some(j) = resets.iter().position(|(_, id)| id == &event.source_id) {
                if let EventKind::Reset { price, trigger, .. } = &mut event.kind {
                    if mask & (1 << j) == 0 {
                        *price = 0.0;
                    }
                    *trigger = None;
                }
            }
        }
        variants.push(root_reset_anchor(&variant));
    }
    let maturity = c
        .calendar
        .adjust(s.maturity_date, ql_time::BusinessDayConvention::Following)?;
    let mut claims = Vec::new();
    let mut end = maturity;
    for event in &c.event_book.events {
        if pending_default_date(c)?.is_some_and(|d| event.date >= d) {
            continue;
        }
        let (days, price, put) = match event.kind {
            EventKind::IssuerCall {
                notice_days, price, ..
            } => (notice_days, price, false),
            EventKind::HolderPut { price, .. } => {
                let owner = crate::resolve::clause_owner(c, event)?;
                let crate::resolve::ClauseOwner::Put(i) = owner else {
                    return Err(invalid("invalid put owner"));
                };
                (s.holder_puts[i].notice_days, price, true)
            }
            _ => continue,
        };
        if days == 0
            && !clauses
                .resolved_deadlines
                .iter()
                .any(|(id, _)| id == &event.source_id)
        {
            continue;
        }
        let deadline = notice_deadline(c, event, days, clauses)?;
        end = end.max(deadline);
        claims.push((
            event.source_id.clone(),
            NoticeClaim {
                start: event.date,
                end: deadline,
                price,
                put,
            },
        ));
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(model, cfg)?;
    let parameters: Vec<_> = risk
        .iter()
        .map(|p| match p {
            DeliveryRiskParameter::Market(p) => *p,
            DeliveryRiskParameter::PendingRecovery => JumpRiskParameter::Recovery,
        })
        .collect();
    law.prepare_tangents(model, cfg, m, &parameters)?;
    // Reserve a separate lane even when market recovery was also requested.
    law.separate_pending_recovery = true;
    law.aggregate_work = true;
    law.pending_recovery_lane = risk
        .iter()
        .position(|p| *p == DeliveryRiskParameter::PendingRecovery);
    let horizon = (end - c.valuation_date) as f64 / 365.0;
    if horizon < 0.0 {
        return Err(invalid("delivery bond has matured"));
    }
    let mut times = vec![0.0, horizon];
    let nt = cfg.afv.time_steps.max(8);
    for j in 1..nt {
        times.push(horizon * j as f64 / nt as f64);
    }
    times.extend(
        c.event_grid
            .times
            .iter()
            .copied()
            .filter(|t| *t >= 0.0 && *t <= horizon),
    );
    times.extend(m.curve_knot_times(horizon));
    times.extend(crate::afv::conversion_grid_times(c, horizon));
    let maps = delivery_passive_maps(c, m, c.valuation_date, end)?;
    times.extend(maps.keys().map(|d| (*d - c.valuation_date) as f64 / 365.0));
    for day in 1..=(end - c.valuation_date) {
        let date = c.valuation_date.add_days(day);
        if (effective_conversion_lag(c)? > 0 || !legal.triggers.is_empty())
            && c.calendar.is_business_day(date)?
        {
            times.push(day as f64 / 365.0);
        }
    }
    times.extend(
        claims
            .iter()
            .map(|(_, cl)| (cl.end - c.valuation_date) as f64 / 365.0),
    );
    times.sort_by(f64::total_cmp);
    times.dedup();
    let times = law.refine_times(&times, spots.len(), cfg.afv.max_working_cells)?;
    let substeps = crate::afv::pde_substeps(c, m, &times, cfg.afv.scheme);
    let projection_times = times.clone();
    let mut times = times;
    times.extend(substeps.iter().flat_map(|s| [s.left, s.right]));
    times.sort_by(f64::total_cmp);
    times.dedup();
    if claims
        .len()
        .checked_add(4)
        .and_then(|n| n.checked_mul(states))
        .and_then(|n| n.checked_mul(66))
        .and_then(|n| n.checked_add(6 * 33))
        .and_then(|n| n.checked_mul(spots.len()))
        .is_none_or(|n| n > cfg.afv.max_working_cells)
    {
        return Err(limit("notice cohort storage exceeds working-cell bound"));
    }
    let mut engine = DeliveryEngine {
        contract: c,
        market: m,
        config: cfg,
        policy,
        clauses,
        law,
        spots,
        times,
        legal,
        resets,
        variants,
        maps,
        projection_times,
        bases: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        notices: std::collections::BTreeMap::new(),
        kink: std::cell::Cell::new(false),
        rollbacks: std::cell::Cell::new(0),
    };
    // Deferred puts are fixed cash claims; solve them before optional call notices.
    claims.sort_by_key(|(_, cl)| !cl.put);
    for (id, claim) in claims {
        let grid = engine.rollback(claim.start, claim.end, Some(&claim))?;
        engine.notices.insert(id, grid);
    }
    let (values, cash) = engine.rollback(c.valuation_date, maturity, None)?;
    Ok(DeliveryEngineResult {
        value: values[engine.legal.initial].clone(),
        cash: cash[engine.legal.initial].clone(),
        spots: engine.spots,
        kink: engine.kink.get() || engine.law.topology_kink.get(),
        rollbacks: engine.rollbacks.get(),
        steps: engine.law.transport_steps.get(),
        states,
    })
}
impl DeliveryEngine<'_> {
    fn terms(
        &self,
        mask: usize,
        date: Date,
        inclusive: bool,
        notice: Option<&NoticeClaim>,
    ) -> (f64, f64) {
        if let Some(claim) = notice.filter(|_| !self.clauses.resets_during_notice) {
            let mut c = self.variants[mask].clone();
            for e in &mut c.event_book.events {
                if e.date > claim.start
                    && matches!(
                        e.kind,
                        EventKind::Reset { .. }
                            | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                    )
                {
                    e.kind = EventKind::MakeWhole;
                }
            }
            conversion_terms_at(&c, Some(date), inclusive)
        } else {
            conversion_terms_at(&self.variants[mask], Some(date), inclusive)
        }
    }
    fn active(
        &self,
        state: usize,
        event: &ResolvedEvent,
        rule: Option<&TriggerRule>,
        spot: f64,
        strike: f64,
    ) -> Result<bool, CbPricingError> {
        let Some(rule) = rule else {
            return Ok(true);
        };
        match self.config.afv.future_trigger_mode {
            crate::state::FutureTriggerMode::ExactDiscreteState => {
                let layer = self
                    .legal
                    .triggers
                    .iter()
                    .find(|t| {
                        if matches!(event.kind, EventKind::Reset { .. }) {
                            event.source_id == t.prefix
                        } else {
                            event.source_id.starts_with(&t.prefix)
                        }
                    })
                    .ok_or_else(|| invalid("missing delivery clause owner"))?;
                Ok(layer
                    .space
                    .active((state / layer.stride) % layer.space.state_count))
            }
            crate::state::FutureTriggerMode::FrozenTriggerStatus => {
                crate::resolve::frozen_clause_active(self.contract, event)
            }
            crate::state::FutureTriggerMode::ImpliedBarrierApproximation => {
                Ok(rule.qualifies(spot, strike))
            }
            _ => Err(CbPricingError::UnsupportedClause(
                "delivery trigger mode rejects clause".into(),
            )),
        }
    }
    fn election(
        &self,
        date: Date,
        terms: (f64, f64),
        forced: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let delivery = resolve_delivery_election(
            self.contract,
            date,
            1.0,
            self.market.spot,
            self.policy,
            forced,
            Some(terms),
        )?;
        self.bases.borrow_mut().retain(|(e, _), _| *e == date);
        let key = (date, delivery.settlement_date);
        if !self.bases.borrow().contains_key(&key) {
            self.rollbacks.set(self.rollbacks.get() + 1);
            let basis = delivery_basis_cohort(
                self.contract,
                self.market,
                self.config,
                &self.law,
                self.policy,
                &self.spots,
                delivery.settlement_date,
                &[date],
            )?
            .remove(&date)
            .ok_or_else(|| invalid("missing election basis"))?;
            self.bases.borrow_mut().insert(key, basis);
        }
        let bases = self.bases.borrow();
        let b = &bases[&key];
        let mut v = Vec::new();
        let mut cash = Vec::new();
        for (i, &spot) in self.spots.iter().enumerate() {
            let common = b.cash[i] * delivery.fixed_cash
                + b.recovery[i] * (delivery.shares * spot + delivery.fixed_cash);
            v.push(b.share[i] * delivery.shares + common);
            cash.push(b.share_cash[i] * delivery.shares + common);
        }
        Ok((v, cash))
    }
    fn choose(
        &self,
        a: JumpJet,
        ab: JumpJet,
        b: JumpJet,
        bb: JumpJet,
        maximum: bool,
    ) -> (JumpJet, JumpJet) {
        let hard = self.choose_hard(a, ab, b, bb, maximum);
        let width = self.config.afv.smoothing_width;
        if width == 0.0 {
            return hard;
        }
        let difference = a - b;
        let sign = if maximum { 1.0 } else { -1.0 };
        let value = (a + b + (difference * difference + width * width).sqrt() * sign) * 0.5;
        (
            value,
            hard.1.max_val(jc(0.0)).min_val(value.max_val(jc(0.0))),
        )
    }
    fn choose_hard(
        &self,
        a: JumpJet,
        ab: JumpJet,
        b: JumpJet,
        bb: JumpJet,
        maximum: bool,
    ) -> (JumpJet, JumpJet) {
        if (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs()) && a.d != b.d {
            self.kink.set(true);
        }
        if (b.val > a.val) == maximum && a.val != b.val {
            (b, bb)
        } else {
            (a, ab)
        }
    }
    fn rollback(
        &self,
        start: Date,
        end: Date,
        notice: Option<&NoticeClaim>,
    ) -> Result<DeliveryGrid, CbPricingError> {
        self.rollbacks.set(self.rollbacks.get() + 1);
        let default = pending_default_date(self.contract)?;
        let end = default.filter(|d| *d >= start).map_or(end, |d| end.min(d));
        let start_time = (start - self.contract.valuation_date) as f64 / 365.0;
        let end_time = (end - self.contract.valuation_date) as f64 / 365.0;
        let mut times: Vec<_> = self
            .times
            .iter()
            .copied()
            .filter(|t| *t >= start_time && *t <= end_time)
            .collect();
        times.extend([start_time, end_time]);
        times.sort_by(f64::total_cmp);
        times.dedup();
        let n = self.spots.len();
        let states = self.variants.len() * self.legal.count;

        let mut values = vec![vec![jc(0.0); n]; states];
        let mut cash = values.clone();
        for k in (0..times.len()).rev() {
            let t = times[k];
            let date = self
                .contract
                .valuation_date
                .add_days((t * 365.0).round() as i32);
            let exact = (date - self.contract.valuation_date) as f64 / 365.0 == t;
            let legal_date = crate::afv::conversion_eligibility_date(self.contract, t);
            let terminal = k + 1 == times.len();
            // A notice is elected AFTER announcement-date coupons/actions/close.
            if notice.is_some() && k == 0 && !terminal {
                break;
            }
            let events = if exact {
                self.contract.events_on(date)
            } else {
                &[]
            };
            let dated_default = exact && default == Some(date);
            if dated_default {
                let amount = if let Some(claim) = notice.filter(|c| c.put) {
                    claim.price * self.contract.spec.spec.default_terms.recovery_rate
                } else if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default))
                {
                    default_settlement(self.contract, date, e.cash_amount)
                } else {
                    self.contract.outstanding_principal_after_events_at(t)
                        * self.contract.spec.spec.default_terms.recovery_rate
                };
                for row in &mut values {
                    row.fill(jc(amount));
                }
                for row in &mut cash {
                    row.fill(jc(amount));
                }
            } else if terminal
                || self
                    .projection_times
                    .binary_search_by(|x| x.total_cmp(&t))
                    .is_ok()
            {
                let put_claim = notice.is_some_and(|cl| cl.put);
                let mandatory = events
                    .iter()
                    .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
                let deadline = terminal && notice.is_some_and(|cl| !cl.put);
                let forced = mandatory || (deadline && self.clauses.conversion_at_call_deadline);
                let voluntary = !put_claim
                    && self.contract.conversion_is_available(legal_date)
                    && (effective_conversion_lag(self.contract)? == 0
                        || (exact && self.contract.calendar.is_business_day(date)?))
                    && notice.is_none_or(|_| self.clauses.conversion_during_notice);
                let available = !put_claim && forced || voluntary;
                let common: f64 = if put_claim || (notice.is_some() && k == 0) {
                    0.0
                } else {
                    events
                        .iter()
                        .filter(|e| {
                            matches!(e.kind, EventKind::Coupon)
                                || (matches!(e.kind, EventKind::Redemption)
                                    && e.source_id != "redemption")
                        })
                        .map(|e| e.cash_amount)
                        .sum()
                };
                let redemption: f64 = events
                    .iter()
                    .filter(|e| {
                        matches!(e.kind, EventKind::Redemption) && e.source_id == "redemption"
                    })
                    .map(|e| e.cash_amount)
                    .sum();
                for mask in 0..self.variants.len() {
                    let terms = self.terms(mask, legal_date, true, notice);
                    let election = if available {
                        Some(self.election(legal_date, terms, forced)?)
                    } else {
                        None
                    };
                    for history in 0..self.legal.count {
                        let row = mask * self.legal.count + history;
                        for i in 0..n {
                            let (mut v, mut b) = if terminal {
                                let amount = notice.map_or(redemption, |cl| cl.price);
                                (jc(amount), jc(amount))
                            } else {
                                (values[row][i], cash[row][i])
                            };
                            let mut winner = None;
                            for priority in &self.contract.event_book.conflict_policy.priority {
                                for e in events {
                                    if exercise_priority(&e.kind) != Some(*priority) {
                                        continue;
                                    }
                                    let active = match &e.kind {
                                        EventKind::IssuerCall { trigger, .. } => {
                                            notice.is_none()
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )?
                                        }
                                        EventKind::HolderPut { trigger, .. } => {
                                            !put_claim
                                                && notice
                                                    .is_none_or(|_| self.clauses.puts_during_notice)
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )?
                                        }
                                        EventKind::MandatoryConversion => !put_claim,
                                        _ => false,
                                    };
                                    if active {
                                        winner = Some(*priority);
                                        break;
                                    }
                                }
                                if winner.is_some() {
                                    break;
                                }
                            }
                            let active_election = election.as_ref().filter(|_| voluntary
                                || deadline && self.clauses.conversion_at_call_deadline
                                || winner == Some(crate::events::ExerciseConflictPriority::MandatoryConversion));
                            if winner
                                == Some(
                                    crate::events::ExerciseConflictPriority::MandatoryConversion,
                                )
                            {
                                let (dv, db) = active_election.ok_or_else(|| {
                                    invalid("mandatory election has no lawful delivery")
                                })?;
                                v = dv[i];
                                b = db[i];
                            } else {
                                for e in events {
                                    if exercise_priority(&e.kind) != winner {
                                        continue;
                                    }
                                    match &e.kind {
                                        EventKind::IssuerCall { price, trigger, .. }
                                            if notice.is_none()
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )? =>
                                        {
                                            let (ceiling, cb) = if let Some((nv, nb)) =
                                                self.notices.get(&e.source_id)
                                            {
                                                (nv[row][i], nb[row][i])
                                            } else if let Some((dv, db)) = active_election {
                                                self.choose(
                                                    jc(*price),
                                                    jc(*price),
                                                    dv[i],
                                                    db[i],
                                                    true,
                                                )
                                            } else {
                                                (jc(*price), jc(*price))
                                            };
                                            (v, b) = self.choose(v, b, ceiling, cb, false);
                                        }
                                        EventKind::HolderPut { price, trigger, .. }
                                            if !put_claim
                                                && notice.is_none_or(|_| {
                                                    self.clauses.puts_during_notice
                                                })
                                                && self.active(
                                                    history,
                                                    e,
                                                    trigger.as_ref(),
                                                    self.spots[i],
                                                    terms.0,
                                                )? =>
                                        {
                                            let (pv, pb) =
                                                self.notices.get(&e.source_id).map_or(
                                                    (jc(*price), jc(*price)),
                                                    |(nv, nb)| (nv[row][i], nb[row][i]),
                                                );
                                            (v, b) = self.choose(v, b, pv, pb, true);
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some((dv, db)) = active_election {
                                    (v, b) = if terminal {
                                        self.choose_hard(v, b, dv[i], db[i], true)
                                    } else {
                                        self.choose(v, b, dv[i], db[i], true)
                                    };
                                }
                            }
                            values[row][i] = (v + common).max_val(jc(0.0));
                            cash[row][i] = (b + common).max_val(jc(0.0)).min_val(values[row][i]);
                        }
                    }
                }
                // Pull persistent legal states back on the same post-action spot grid.
                if exact && !(notice.is_some() && k == 0) && !put_claim {
                    let old = values.clone();
                    let old_cash = cash.clone();
                    for mask in 0..self.variants.len() {
                        let strike = self.terms(mask, date, false, notice).0;
                        for history in 0..self.legal.count {
                            let row = mask * self.legal.count + history;
                            for (i, &spot) in self.spots.iter().enumerate() {
                                let observed = if self.contract.calendar.is_business_day(date)? {
                                    self.legal.observe(
                                        history,
                                        date,
                                        spot,
                                        strike,
                                        date == self.contract.valuation_date,
                                    )
                                } else {
                                    history
                                };
                                let mut next_mask = mask;
                                if notice.is_none() || self.clauses.resets_during_notice {
                                    for e in events {
                                        if let EventKind::Reset {
                                            trigger: Some(rule),
                                            ..
                                        } = &e.kind
                                        {
                                            if self.active(observed, e, Some(rule), spot, strike)? {
                                                let j = self
                                                    .resets
                                                    .iter()
                                                    .position(|(_, id)| id == &e.source_id)
                                                    .ok_or_else(|| {
                                                        invalid("missing persistent reset owner")
                                                    })?;
                                                next_mask |= 1 << j;
                                            }
                                        }
                                    }
                                }
                                let dest = next_mask * self.legal.count + observed;
                                values[row][i] = old[dest][i];
                                cash[row][i] = old_cash[dest][i];
                            }
                        }
                    }
                    if date > self.contract.valuation_date {
                        for action in self.maps.get(&date).into_iter().flatten().rev() {
                            for row in 0..states {
                                let old = values[row].clone();
                                let old_cash = cash[row].clone();
                                for (i, &spot) in self.spots.iter().enumerate() {
                                    let target = jc(corporate_action_spot(spot, action));
                                    values[row][i] =
                                        jet_linear(&self.spots, &old, old_cash[0], target);
                                    cash[row][i] =
                                        jet_linear(&self.spots, &old_cash, old_cash[0], target);
                                }
                            }
                        }
                    }
                }
            }
            if k > 0 {
                let left = times[k - 1];
                let dt = t - left;
                let seeds = self.law.event_seeds(self.market, left, t);
                let jet = |v, j: usize| JumpJet {
                    val: v,
                    d: seeds[j],
                };
                let r = jet(self.market.instantaneous_rate(left, t), 2);
                let h = jet(self.market.average_hazard_rate(left, t), 3);
                let q = jet(self.market.average_borrow_rate(left, t), 5);
                let sigma = jet(
                    self.market
                        .equity_surface
                        .ok_or_else(|| invalid("delivery volatility missing"))?
                        .flat_volatility,
                    1,
                );
                let mut recovery = jet(
                    self.market
                        .credit_recovery
                        .unwrap_or(self.contract.spec.spec.default_terms.recovery_rate),
                    4,
                );
                if self.contract.spec.spec.credit_support.secured
                    || self.contract.spec.spec.credit_support.guarantor.is_some()
                {
                    recovery = jc(0.25) + recovery * 0.75;
                }
                let principal = notice.filter(|cl| cl.put).map_or_else(
                    || self.contract.outstanding_principal_after_events_at(left),
                    |cl| cl.price,
                );
                for row in 0..states {
                    (values[row], cash[row]) = self.law.transport_jets(
                        &self.spots,
                        &values[row],
                        &cash[row],
                        dt,
                        r,
                        q,
                        h,
                        sigma,
                        recovery * principal,
                    )?;
                }
            }
        }
        Ok((values, cash))
    }
}

impl JumpLaw {
    fn record_transport(&self, nodes: usize, jets: bool) -> Result<(), CbPricingError> {
        self.transport_steps.set(self.transport_steps.get() + 1);
        if self.aggregate_work {
            let work = nodes
                .checked_mul(if jets { 33 } else { 1 })
                .and_then(|n| n.checked_mul(3 * (self.bins.len() + 1)))
                .and_then(|n| n.checked_add(self.work_used.get()))
                .filter(|n| *n <= self.max_work)
                .ok_or_else(|| {
                    limit("aggregate delivery/notice transport exceeds max_jump_work")
                })?;
            self.work_used.set(work);
        }
        Ok(())
    }
    fn interpolate(
        &self,
        spots: &[f64],
        values: &[JumpJet],
        zero: JumpJet,
        target: JumpJet,
    ) -> JumpJet {
        if target.d.iter().any(|d| *d != 0.0) {
            let index = spots.partition_point(|s| *s < target.val);
            for k in [index.saturating_sub(1), index] {
                if k > 0
                    && k + 1 < spots.len()
                    && (target.val - spots[k]).abs()
                        <= 32.0 * f64::EPSILON * (1.0 + target.val.abs())
                {
                    let left = (values[k].val - values[k - 1].val) / (spots[k] - spots[k - 1]);
                    let right = (values[k + 1].val - values[k].val) / (spots[k + 1] - spots[k]);
                    if (left - right).abs() > 1e-10 * (1.0 + left.abs() + right.abs()) {
                        self.topology_kink.set(true);
                    }
                }
            }
        }
        jet_linear(spots, values, zero, target)
    }
}
