//! Resolved jump and multi-currency kernels. Prices and risks are cash per
//! contract unit; primary deltas are with respect to the raw primary share.
mod eb_panel;
pub use eb_panel::*;
mod eb_rolling_pledge;
pub mod price_cage_mm_arb;
pub mod regime_delisting_lending;
mod rolling_delivery;
mod vwap_rolling_reset;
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
pub use eb_rolling_pledge::*;
#[doc(hidden)]
pub use price_cage_mm_arb as w17_k2_price_cage_mm_arb;
pub use price_cage_mm_arb::*;
pub use regime_delisting_lending::*;
pub use rolling_delivery::*;
use serde::{Deserialize, Serialize};
pub use vwap_rolling_reset::*;
pub mod csdc_repo_solvency;
pub use csdc_repo_solvency::*;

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

struct PideWorkSink {
    counts: [u64; 2],
    limits: [u64; 2],
    max_total: u64,
    message: &'static str,
    exhausted: bool,
}

std::thread_local! {
    // Pricing is synchronous. A scoped sink reaches shared anchor/rollback
    // entry points without changing their public signatures or leaking work
    // between concurrent calls; the guard restores even on unwinding.
    static PIDE_WORK: std::cell::RefCell<Option<PideWorkSink>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(crate) fn with_pide_work<T>(
    work: &mut [u64; 2],
    limits: [u64; 2],
    max_total: u64,
    message: &'static str,
    price: impl FnOnce() -> Result<T, CbPricingError>,
) -> Result<T, CbPricingError> {
    struct Scope<'a> {
        work: &'a mut [u64; 2],
        previous: Option<PideWorkSink>,
    }
    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            PIDE_WORK.with(|slot| {
                if let Some(sink) = slot.replace(self.previous.take()) {
                    *self.work = sink.counts;
                }
            });
        }
    }
    let previous = PIDE_WORK.with(|slot| {
        slot.replace(Some(PideWorkSink {
            counts: *work,
            limits,
            max_total,
            message,
            exhausted: false,
        }))
    });
    let _scope = Scope { work, previous };
    charge_pide_work(0, 0)?;
    let result = price();
    // Scalar root solvers may turn a pricing error into NaN; a spent budget
    // must still terminate the enclosing panel evaluation, not reject a trial.
    charge_pide_work(0, 0)?;
    result
}

pub(crate) fn charge_pide_work(rollbacks: usize, transport: usize) -> Result<(), CbPricingError> {
    PIDE_WORK.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(sink) = slot.as_mut() else {
            return Ok(());
        };
        let next = u64::try_from(rollbacks)
            .ok()
            .and_then(|n| sink.counts[0].checked_add(n))
            .zip(
                u64::try_from(transport)
                    .ok()
                    .and_then(|n| sink.counts[1].checked_add(n)),
            );
        if sink.exhausted
            || next.is_none_or(|(r, t)| {
                r > sink.limits[0]
                    || t > sink.limits[1]
                    || r.checked_add(t).is_none_or(|total| total > sink.max_total)
            })
        {
            sink.exhausted = true;
            return Err(limit(sink.message));
        }
        let (rollbacks, transport) = next.unwrap();
        sink.counts = [rollbacks, transport];
        Ok(())
    })
}

pub(crate) fn price_eb_two_name_anchor_with_work(
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    charge_pide_work(1, 0)?;
    price_eb_two_name_anchor_with_tangents(market, model, anchor, numerics, risk)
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
    nonmarket_lanes: [bool; 32],
    liquidity_oas: JumpJet,
    pending_borrow: JumpJet,
    include_pending_share_oas: bool,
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
            nonmarket_lanes: [false; 32],
            liquidity_oas: jc(0.0),
            pending_borrow: jc(0.0),
            include_pending_share_oas: false,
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
        if !dt.is_finite() || dt < 0.0 || !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(invalid("invalid Bernoulli interval/probability"));
        }
        let jump_mean: f64 = self.bins.iter().map(|(x, p)| x * p).sum();
        // Normalize the stock moment, never the row mass. The Bernoulli jump
        // step converges to the compound-Poisson generator as dt -> 0.
        let forward = ((r - q + h) * dt).exp() / (1.0 + prob * (jump_mean - 1.0));
        let start = usize::from(spots[0] == 0.0);
        let dx = (spots[start + 1] / spots[start]).ln();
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
fn validate_diffusion_inputs<T: Real>(
    forward: T,
    sigma: T,
    dt: f64,
    dx: f64,
) -> Result<(), CbPricingError> {
    if !forward.all_lanes_finite()
        || forward.val() <= 0.0
        || !sigma.all_lanes_finite()
        || sigma.val() < 0.0
        || !dt.is_finite()
        || dt < 0.0
        || !dx.is_finite()
        || dx <= 0.0
    {
        return Err(invalid("invalid diffusion row domain"));
    }
    Ok(())
}
/// Preserve both pre-interpolation stock moments. If a drift-centred row
/// is infeasible, translate the support instead of discarding diffusion.
fn jump_diffusion_row<T: Real>(
    forward: T,
    sigma: T,
    dt: f64,
    dx: f64,
) -> Result<Vec<(T, T)>, CbPricingError> {
    validate_diffusion_inputs(forward, sigma, dt, dx)?;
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
        let mut r = price_afv_with_jumps(c, m, &afv, d, law)?;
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
            nonmarket_lanes: [false; 32],
            liquidity_oas: jc(0.0),
            pending_borrow: jc(0.0),
            include_pending_share_oas: false,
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
        } if !positive(*initial_fx_fixing)
            || fixing_dates.windows(2).any(|w| w[0] >= w[1])
            || fixing_dates.iter().any(|d| *d < date) =>
        {
            return Err(invalid(
                "FX fixings must be positive, ordered and not historical",
            ));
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

pub(crate) struct TriggerLayer {
    pub(crate) space: TriggerStateSpace,
    quotient: Option<rolling_delivery::HistoryDfa>,
    start: Date,
    end: Date,
    protection: Option<Date>,
    waivers: Vec<(Date, Date)>,
    pub(crate) owner: crate::resolve::ClauseOwner,
    pub(crate) stride: usize,
}
pub(crate) struct LegalLayers {
    pub(crate) triggers: Vec<TriggerLayer>,
    pub(crate) count: usize,
    pub(crate) initial: usize,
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
                        crate::resolve::ClauseOwner::Call(i),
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
                        crate::resolve::ClauseOwner::Put(i),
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
        for (index, (rule, start, end, protection, waivers, owner)) in calls.chain(puts).enumerate()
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
                quotient: None,
                start,
                end,
                protection,
                waivers,
                owner,
                stride,
            });
        }
        Ok(out)
    }
    pub(crate) fn observe(
        &self,
        state: usize,
        date: Date,
        spot: f64,
        strike: f64,
        root: bool,
    ) -> usize {
        if root {
            return state;
        }
        let mut next = state;
        for t in &self.triggers {
            let old = (state / t.stride) % t.space.state_count;
            let new = if t.waivers.iter().any(|(a, b)| date >= *a && date <= *b) {
                0
            } else if date >= t.start && date <= t.end && t.protection.is_none_or(|p| date > p) {
                t.transition(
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
    fn active(
        &self,
        contract: &ResolvedConvertibleBond,
        state: usize,
        event: &ResolvedEvent,
        rule: Option<&TriggerRule>,
    ) -> bool {
        rule.is_none()
            || self
                .triggers
                .iter()
                .find(|t| crate::resolve::clause_owner(contract, event).ok() == Some(t.owner))
                .is_some_and(|t| t.active((state / t.stride) % t.space.state_count))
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
        let n1: usize = if h == 0.0 { 1 } else { 2 * i + 1 };
        let n2: usize = if g == 0.0 { 1 } else { 2 * i + 1 };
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

pub(crate) fn root_reset_anchor(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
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

#[allow(clippy::needless_range_loop)]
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
                                let si = if (a_zero_values && i == 0) || ns == 1 {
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
                                legal.active(contract, next_state, e, trigger.as_ref())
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

    /// Scatter a compact transport request without inventing market directions.
    fn scatter_lanes(&mut self, lanes: &[usize], count: usize) {
        let scatter = |v: &mut JumpJet| {
            let d = v.d;
            v.d = [0.0; 32];
            for (local, &global) in lanes.iter().enumerate() {
                v.d[global] = d[local];
            }
        };
        for (x, p) in &mut self.tangent_bins {
            scatter(x);
            scatter(p);
        }
        scatter(&mut self.liquidity_oas);
        scatter(&mut self.pending_borrow);
        let parameters = self.parameters.clone();
        let nonmarket = self.nonmarket_lanes;
        self.parameters = vec![JumpRiskParameter::Recovery; count];
        self.nonmarket_lanes = [true; 32];
        for (local, &global) in lanes.iter().enumerate() {
            self.parameters[global] = parameters[local];
            self.nonmarket_lanes[global] = nonmarket[local];
        }
        self.pending_recovery_lane = self.pending_recovery_lane.map(|j| lanes[j]);
    }

    fn seed(&self, x: f64, parameter: JumpRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|j| {
                f64::from(
                    self.parameters.get(j) == Some(&parameter)
                        && !self.nonmarket_lanes[j]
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
            } => {
                (lambda == 0.0 && parameters.contains(&JumpRiskParameter::JumpIntensity))
                    || (sigma_j == 0.0 && parameters.contains(&JumpRiskParameter::MertonStdDev))
            }
            CcbJumpModel::Kou { lambda, p_up, .. } => {
                (lambda == 0.0 && parameters.contains(&JumpRiskParameter::JumpIntensity))
                    || ((p_up == 0.0 || p_up == 1.0)
                        && parameters.contains(&JumpRiskParameter::KouUpProbability))
            }
        });
        let mut bins = Vec::new();
        let mean;
        match model {
            CcbJumpModel::Merton { mu_j, sigma_j, .. } => {
                let mu = self.seed(mu_j, JumpRiskParameter::MertonMean);
                let sigma = self.seed(sigma_j, JumpRiskParameter::MertonStdDev);
                mean = (mu + sigma * sigma * 0.5).exp();
                if let Some(edges) = self.geometry.as_ref().and_then(|g| g.merton_edges.as_ref()) {
                    for interval in edges.windows(2) {
                        if sigma_j == 0.0 {
                            let mass = f64::from(mu_j >= interval[0] && mu_j < interval[1]);
                            bins.push((mu.exp(), jc(mass)));
                            continue;
                        }
                        let normal_interval = |shift: JumpJet| {
                            let z = |x: f64| {
                                if x.is_infinite() {
                                    jc(x)
                                } else {
                                    (jc(x) - mu) / sigma - shift
                                }
                            };
                            let lo = z(interval[0]);
                            let hi = z(interval[1]);
                            let cdf = |x: JumpJet| {
                                if x.val.is_infinite() {
                                    jc(f64::from(x.val > 0.0))
                                } else {
                                    x.norm_cdf()
                                }
                            };
                            if lo.val > 0.0 {
                                cdf(-lo) - cdf(-hi)
                            } else {
                                cdf(hi) - cdf(lo)
                            }
                        };
                        let mass = normal_interval(jc(0.0));
                        let moment = mean * normal_interval(sigma);
                        if mass.val > 0.0 && moment.val > 0.0 {
                            let ratio = moment.val / mass.val;
                            let representative = JumpJet {
                                val: ratio,
                                d: std::array::from_fn(|j| {
                                    (moment.d[j] - ratio * mass.d[j]) / mass.val
                                }),
                            };
                            bins.push((representative, mass));
                        } else if mass.val == 0.0
                            && moment.val == 0.0
                            && mass.d.iter().chain(&moment.d).all(|d| *d == 0.0)
                        {
                            // Keep the prepared zero-mass cell; never drop support.
                            bins.push((jc(1.0), jc(0.0)));
                        } else {
                            return Err(invalid(
                                "prepared Merton tail is outside representable moment domain",
                            ));
                        }
                    }
                } else if sigma_j == 0.0 {
                    bins.push((mu.exp(), jc(1.0)));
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
                        } else if self.geometry.is_some() {
                            if mass.d.iter().chain(&moment.d).any(|d| *d != 0.0)
                                || moment.val != 0.0
                            {
                                return Err(invalid(
                                    "prepared Kou tail is outside representable moment domain",
                                ));
                            }
                            bins.push((jc(1.0), jc(0.0)));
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
            if self.nonmarket_lanes[lane] || self.pending_recovery_lane == Some(lane) {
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
        self.transport_jets_discount(
            spots,
            values,
            bonds,
            dt,
            r,
            q,
            h,
            sigma,
            recovery,
            self.liquidity_oas,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn transport_jets_discount(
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
        z: JumpJet,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.record_transport(spots.len(), true)?;
        let probability = self.seed(self.lambda, JumpRiskParameter::JumpIntensity) * dt;
        if !dt.is_finite()
            || dt < 0.0
            || !probability.all_lanes_finite()
            || !(0.0..=1.0).contains(&probability.val)
        {
            return Err(invalid("invalid tangent Bernoulli interval/probability"));
        }
        let mean = self
            .tangent_bins
            .iter()
            .fold(jc(0.0), |a, (x, p)| a + *x * *p);
        let forward = ((r - q + h) * dt).exp() / (jc(1.0) + probability * (mean - 1.0));
        let start = usize::from(spots[0] == 0.0);
        let dx = (spots[start + 1] / spots[start]).ln();
        let diffusion = self.diffusion_row(forward, sigma, dt, dx)?;
        let discount = (-(r + h + z) * dt).exp();
        let source = h * recovery * jet_annuity(r + h + z, dt);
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

pub(crate) fn pending_default_date(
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

pub(crate) fn validate_delivery_policy(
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

pub(crate) fn resolve_delivery_election(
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
    let (strike, _) =
        terms.unwrap_or_else(|| conversion_terms_at(contract, Some(election_date), true));
    let (shares, residual) =
        crate::resolve::conversion_entitlement(contract, election_date, units, strike)?;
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
    let fixed_cash = residual + accrued;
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

pub(crate) fn pending_action_factor(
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
        let q = jet(market.average_borrow_rate(left, t), 5) + law.pending_borrow;
        let sigma = jet(
            market
                .equity_surface
                .ok_or_else(|| invalid("delivery volatility missing"))?
                .flat_volatility,
            1,
        );
        let share_oas = if law.include_pending_share_oas {
            law.liquidity_oas
        } else {
            jc(0.0)
        };
        let stock: Vec<_> = basis
            .share
            .iter()
            .zip(&basis.share_cash)
            .map(|(v, b)| *v - *b)
            .collect();
        let zero = vec![jc(0.0); n];
        let (stock, _) = law.transport_jets_discount(
            spots,
            &stock,
            &zero,
            dt,
            r,
            q,
            h,
            sigma,
            jc(0.0),
            share_oas,
        )?;
        let (_, share_cash) = law.transport_jets_discount(
            spots,
            &basis.share_cash,
            &basis.share_cash,
            dt,
            r,
            q,
            h,
            sigma,
            jc(0.0),
            law.liquidity_oas,
        )?;
        basis.share = stock
            .iter()
            .zip(&share_cash)
            .map(|(s, b)| *s + *b)
            .collect();
        basis.share_cash = share_cash;
        let discount = (-(r + h + law.liquidity_oas) * dt).exp();
        let source = h * pending_recovery * jet_annuity(r + h + law.liquidity_oas, dt);
        for i in 0..n {
            basis.cash[i] *= discount;
            basis.recovery[i] = discount * basis.recovery[i] + source;
        }
    }
    Ok(output)
}

pub(crate) fn validate_delivery_market(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<(), CbPricingError> {
    market.validate()?;
    if market.currency != contract.spec.spec.currency || market.venue != contract.spec.spec.venue {
        return Err(invalid("delivery market currency/venue mismatch"));
    }
    Ok(())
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
    validate_delivery_market(contract, market)?;
    if market.valuation_date != contract.valuation_date {
        return Err(invalid(
            "delivery slices require the live contract valuation anchor",
        ));
    }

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
    validate_delivery_market(contract, market)?;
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
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(
            contract,
            config.risk.theta_days as i32,
            &DeliveryClauseConfig::default(),
        )?;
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

/// A live-bond roll cannot manufacture the frozen state of a pending election.
pub(crate) fn guard_pending_delivery_theta(
    c: &ResolvedConvertibleBond,
    days: i32,
    clauses: &DeliveryClauseConfig,
) -> Result<(), CbPricingError> {
    let lag = effective_conversion_lag(c)?;
    if lag == 0 || days <= 0 {
        return Ok(());
    }
    let rolled = c.valuation_date.add_days(days);
    let mut elections = Vec::new();
    let last = days.min((c.spec.spec.conversion.window_end - c.valuation_date).max(0));
    for day in 1..=last {
        let date = c.valuation_date.add_days(day);
        if c.conversion_is_available(date) && c.calendar.is_business_day(date)? {
            elections.push(date);
        }
    }
    for e in &c.event_book.events {
        match e.kind {
            EventKind::MandatoryConversion => elections.push(e.date),
            EventKind::IssuerCall { notice_days, .. }
                if clauses.conversion_at_call_deadline && e.date <= rolled =>
            {
                elections.push(notice_deadline(c, e, notice_days, clauses)?);
            }
            _ => {}
        }
    }
    let default = pending_default_date(c)?;
    for election in elections {
        if election > c.valuation_date && election <= rolled && default.is_none_or(|d| d > election)
        {
            let settlement = c.calendar.advance_business_days(
                c.calendar
                    .adjust(election, ql_time::BusinessDayConvention::Following)?,
                lag,
            )?;
            if settlement > rolled {
                return Err(CbPricingError::UnsupportedClause(
                    "theta crossing conversion election requires the explicit frozen pending-delivery state".into()));
            }
        }
    }
    Ok(())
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
    pub(crate) drift_bound: f64,
}
impl PreparedJumpGeometry {
    pub(crate) fn include(&mut self, other: Self) -> Result<(), CbPricingError> {
        match (&mut self.merton_edges, other.merton_edges) {
            (Some(edges), Some(more)) => {
                edges.extend(more);
                edges.sort_by(f64::total_cmp);
                edges.dedup();
            }
            (None, None) => {
                for i in 0..2 {
                    self.kou_ends[i] = self.kou_ends[i].max(other.kou_ends[i]);
                }
            }
            _ => return Err(invalid("reference and trial require one jump family")),
        }
        self.sigma_max = self.sigma_max.max(other.sigma_max);
        self.lambda_max = self.lambda_max.max(other.lambda_max);
        self.drift_bound = self.drift_bound.max(other.drift_bound);
        Ok(())
    }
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
            drift_bound: 0.0,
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
                g.drift_bound = lambda * (2.0 + (hi + 0.5 * sigma_j * sigma_j).exp());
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
                g.drift_bound = lambda * (2.0 + eta_up / (eta_up - 1.0));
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
        validate_diffusion_inputs(forward, sigma, dt, dx)?;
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
pub(crate) fn delivery_passive_maps(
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
        if matches!(
            event.kind,
            EventKind::Dividend | EventKind::CorporateAction(_)
        ) {
            actions.retain(|a| a.source_id() != event.source_id);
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
            (
                crate::resolve::passive_event_key(contract, date, a),
                a.source_id(),
            )
                .cmp(&(
                    crate::resolve::passive_event_key(contract, date, b),
                    b.source_id(),
                ))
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
impl From<DeliveryRiskParameter> for DeliveryDirection {
    fn from(p: DeliveryRiskParameter) -> Self {
        match p {
            DeliveryRiskParameter::Market(p) => Self::Market(p),
            DeliveryRiskParameter::PendingRecovery => Self::PendingRecovery,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeliveryDirection {
    Market(JumpRiskParameter),
    PendingRecovery,
    LiquidityOas,
    PendingBorrowShift,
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
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(contract, config.risk.theta_days as i32, clauses)?;
    }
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
    config.risk.validate()?;
    if config.risk.include_greeks {
        guard_pending_delivery_theta(contract, config.risk.theta_days as i32, clauses)?;
    }
    let requested: Vec<DeliveryDirection> =
        risk.parameters.iter().copied().map(Into::into).collect();
    let mut parameters = requested.clone();
    if !parameters.is_empty() {
        for p in [
            JumpRiskParameter::FlatVolatility,
            JumpRiskParameter::ParallelRate,
            JumpRiskParameter::ParallelHazard,
        ] {
            let p = DeliveryDirection::Market(p);
            if !parameters.contains(&p) {
                parameters.push(p);
            }
        }
    }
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
        let r = delivery_engine(c, m, jumps, config, delivery, clauses, &parameters)?;
        let result = delivery_components(c, d, &r);
        *output.borrow_mut() = Some(r);
        Ok(result)
    })?;
    let mut r = output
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
    let vanna = requested
        .iter()
        .position(|p| *p == DeliveryDirection::Market(JumpRiskParameter::FlatVolatility))
        .filter(|_| risk.include_spatial_greeks)
        .map(|j| {
            stock_reconstruction(
                &r.spots,
                &r.value.iter().map(|v| v.d[j]).collect::<Vec<_>>(),
                mid,
            )
            .0
        });
    for (p, field) in [
        (
            JumpRiskParameter::FlatVolatility,
            &mut valuation.greeks.vega,
        ),
        (JumpRiskParameter::ParallelRate, &mut valuation.greeks.rho),
        (
            JumpRiskParameter::ParallelHazard,
            &mut valuation.greeks.cs01,
        ),
    ] {
        if let Some(j) = parameters
            .iter()
            .position(|x| *x == DeliveryDirection::Market(p))
        {
            *field = r.value[mid].d[j];
        }
    }
    if config.risk.include_greeks {
        let days = config.risk.theta_days as i32;
        let theta_work = std::cell::Cell::new((0, 0));
        let rolled = crate::risk::rolled_price_with(contract, market, days, &|c, m| {
            let result = delivery_engine(c, m, jumps, config, delivery, clauses, &[])?;
            theta_work.set((result.rollbacks, result.steps));
            Ok(result.value[result.spots.len() / 2].val)
        })?;
        r.rollbacks += theta_work.get().0;
        r.steps += theta_work.get().1;
        valuation.greeks.theta = (rolled - valuation.model_price) / f64::from(days);
    }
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
    status: DeliveryDerivativeStatus,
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
    hybrid: Option<&'a dyn DeliveryTransport>,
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
    pub(crate) fn for_delivery(
        c: &ResolvedConvertibleBond,
        max: usize,
    ) -> Result<Self, CbPricingError> {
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
                quotient: None,
                start: c.valuation_date.add_days(1),
                end: c.calendar.adjust(
                    reset.effective_date,
                    ql_time::BusinessDayConvention::Following,
                )?,
                protection: None,
                waivers: vec![],
                owner: crate::resolve::ClauseOwner::Reset(i),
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
pub(crate) fn notice_deadline(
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
    } else if days == 0 {
        event.date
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
    risk: &[DeliveryDirection],
) -> Result<DeliveryEngineResult, CbPricingError> {
    delivery_engine_prepared(
        c,
        m,
        jumps,
        cfg,
        policy,
        clauses,
        risk,
        DeliverySpreads::default(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn delivery_engine_prepared(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
) -> Result<DeliveryEngineResult, CbPricingError> {
    delivery_engine_full(
        c, m, jumps, cfg, policy, clauses, risk, spreads, geometry, None,
    )
}
#[allow(clippy::too_many_arguments)]
fn delivery_engine_full<'a>(
    c: &'a ResolvedConvertibleBond,
    m: &'a ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &'a JumpAfvPideConfig,
    policy: &'a ConversionDeliveryPolicy,
    clauses: &'a DeliveryClauseConfig,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
    hybrid: Option<&'a dyn DeliveryTransport>,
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
        .filter(|p| **p == DeliveryDirection::PendingRecovery)
        .count()
        > 1
    {
        return Err(invalid("duplicate pending recovery direction"));
    }
    if risk.contains(&DeliveryDirection::PendingRecovery)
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
        if let Some(legal) = hybrid
            .map(|h| h.legal_layers(c, cfg.max_legal_states))
            .transpose()?
            .flatten()
        {
            legal
        } else {
            LegalLayers::for_delivery(c, cfg.max_legal_states)?
        }
    } else {
        LegalLayers {
            triggers: vec![],
            count: 1,
            initial: 0,
        }
    };
    let mut resets: Vec<_> = s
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
    if hybrid.is_some_and(|h| h.chronological_reset_layers()) {
        resets.sort_by_key(|(i, id)| (s.resets[*i].effective_date, id.clone()));
    }
    let variants_count = 1usize
        .checked_shl(resets.len() as u32)
        .ok_or_else(|| limit("reset-state product overflow"))?;
    let states = variants_count
        .checked_mul(legal.count)
        .filter(|n| *n <= cfg.max_legal_states)
        .ok_or_else(|| limit("persistent reset/mask product exceeds legal-state bound"))?;
    let spots = if let Some(h) = hybrid {
        (0..h.dimensions()).map(|i| h.primary_spot(i)).collect()
    } else {
        delivery_spots(m, cfg)?
    };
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
            if let Some(j) = resets.iter().position(|(_, id)| id == &event.source_id)
                && let EventKind::Reset { price, trigger, .. } = &mut event.kind
            {
                if mask & (1 << j) == 0 {
                    *price = 0.0;
                }
                *trigger = None;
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
            && (put || !clauses.conversion_at_call_deadline)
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
    if let Some(h) = hybrid {
        h.reserve(states, claims.len())?;
    }
    let model = jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let law = delivery_law(model, m, cfg, policy, risk, spreads, geometry)?;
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
    if let Some(h) = hybrid {
        h.append_times(c.valuation_date, horizon, &mut times);
    }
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
        hybrid,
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
        status: if engine.kink.get() {
            DeliveryDerivativeStatus::ExerciseTie
        } else if engine.law.topology_kink.get() {
            DeliveryDerivativeStatus::InterpolationKnot
        } else {
            DeliveryDerivativeStatus::SmoothBranch
        },
        rollbacks: engine.rollbacks.get(),
        steps: hybrid.map_or(engine.law.transport_steps.get(), |h| h.transport_steps()),
        states,
    })
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum TermsStage {
    PreAction,
    CloseObservation,
    PostAction,
}
impl DeliveryEngine<'_> {
    fn terms(
        &self,
        mask: usize,
        date: Date,
        stage: TermsStage,
        notice: Option<&NoticeClaim>,
    ) -> (f64, f64) {
        let mut c = self.variants[mask].clone();
        for e in &mut c.event_book.events {
            let conditional_close = stage == TermsStage::CloseObservation
                && e.date == date
                && self.contract.events_on(date).iter().any(|original| {
                    original.source_id == e.source_id
                        && matches!(
                            original.kind,
                            EventKind::Reset {
                                trigger: Some(_),
                                ..
                            }
                        )
                });
            let disabled_notice_reset = notice.is_some_and(|claim| {
                !self.clauses.resets_during_notice
                    && e.date > claim.start
                    && matches!(
                        e.kind,
                        EventKind::Reset { .. }
                            | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                    )
            });
            let disabled_reset = self.hybrid.is_some_and(|h| !h.clauses_enabled())
                && matches!(
                    e.kind,
                    EventKind::Reset { .. }
                        | EventKind::CorporateAction(CorporateAction::DownwardReset { .. })
                );
            if conditional_close || disabled_notice_reset || disabled_reset {
                e.kind = EventKind::MakeWhole;
            }
        }
        conversion_terms_at(&c, Some(date), stage != TermsStage::PreAction)
    }
    fn active(
        &self,
        state: usize,
        event: &ResolvedEvent,
        rule: Option<&TriggerRule>,
        spot: f64,
        strike: f64,
    ) -> Result<bool, CbPricingError> {
        if self.hybrid.is_some_and(|h| !h.clauses_enabled()) {
            return Ok(false);
        }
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
                        crate::resolve::clause_owner(self.contract, event).ok() == Some(t.owner)
                    })
                    .ok_or_else(|| invalid("missing delivery clause owner"))?;
                Ok(layer.active((state / layer.stride) % layer.space.state_count))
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
        if let Some(h) = self.hybrid {
            return h.election(self, date, terms);
        }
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
        if (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs())
            && (a.d != b.d || ab.d != bb.d)
        {
            self.kink.set(true);
            if self
                .hybrid
                .is_some_and(|h| h.reverse_exercise_tie(a, ab, b, bb))
            {
                return (b, bb);
            }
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
        if let Some(h) = self.hybrid {
            h.begin_rollback();
            // The infallible hook latches any budget failure in the work sink.
            charge_pide_work(0, 0)?;
        } else {
            charge_pide_work(1, 0)?;
        }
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
                let conversion_enabled = self.hybrid.is_none_or(|h| h.conversion_enabled());
                let mandatory = conversion_enabled
                    && events
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
                let deadline = terminal && notice.is_some_and(|cl| !cl.put);
                let forced = mandatory || (deadline && self.clauses.conversion_at_call_deadline);
                let voluntary = conversion_enabled
                    && !put_claim
                    && self.contract.conversion_is_available(legal_date)
                    && if let Some(h) = self.hybrid {
                        exact && h.has_election(date)
                    } else {
                        effective_conversion_lag(self.contract)? == 0
                            || (exact && self.contract.calendar.is_business_day(date)?)
                    }
                    && notice.is_none_or(|_| self.clauses.conversion_during_notice);
                let available = conversion_enabled && (!put_claim && forced || voluntary);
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
                    let terms = self.terms(mask, legal_date, TermsStage::PostAction, notice);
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
                                        EventKind::MandatoryConversion => {
                                            conversion_enabled && !put_claim
                                        }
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
                    let previous = (values.clone(), cash.clone());
                    if let Some(projected) = self
                        .hybrid
                        .map(|h| h.project_history(self, &previous, date, notice))
                        .transpose()?
                        .flatten()
                    {
                        (values, cash) = projected;
                    } else {
                        let (old, old_cash) = previous;
                        for mask in 0..self.variants.len() {
                            let strike = self
                                .terms(mask, date, TermsStage::CloseObservation, notice)
                                .0;
                            for history in 0..self.legal.count {
                                let row = mask * self.legal.count + history;
                                for (i, &spot) in self.spots.iter().enumerate() {
                                    let observed =
                                        if self.contract.calendar.is_business_day(date)? {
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
                                                && self.active(
                                                    observed,
                                                    e,
                                                    Some(rule),
                                                    spot,
                                                    strike,
                                                )?
                                            {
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
                                    let dest = next_mask * self.legal.count + observed;
                                    values[row][i] = old[dest][i];
                                    cash[row][i] = old_cash[dest][i];
                                }
                            }
                        }
                    }
                    if date > self.contract.valuation_date
                        && let Some(hybrid) = self.hybrid
                    {
                        for action in hybrid.secondary_actions(date).into_iter().rev() {
                            for row in 0..states {
                                let old = values[row].clone();
                                let old_cash = cash[row].clone();
                                for i in 0..n {
                                    values[row][i] = hybrid.action_value(&old, i, action, 1)?;
                                    cash[row][i] = hybrid.action_value(&old_cash, i, action, 1)?;
                                }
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
                                    if let Some(h) = self.hybrid {
                                        values[row][i] = h.action_value(&old, i, action, 0)?;
                                        cash[row][i] = h.action_value(&old_cash, i, action, 0)?;
                                    } else {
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
                    if let Some(hybrid) = self.hybrid {
                        (values[row], cash[row]) = hybrid.transport_live(
                            self,
                            row,
                            &values[row],
                            &cash[row],
                            left,
                            t,
                            principal,
                            self.terms(
                                row / self.legal.count,
                                crate::afv::conversion_eligibility_date(self.contract, left),
                                TermsStage::PostAction,
                                notice,
                            )
                            .1,
                        )?;
                    } else {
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

/// OAS is discount-only; pending borrow changes only election-to-delivery carry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeliverySpreads {
    pub liquidity_oas: f64,
    pub pending_borrow_shift: f64,
    pub include_pending_share_oas: bool,
}

#[allow(clippy::too_many_arguments)]
fn delivery_law(
    model: CcbJumpModel,
    market: &ConvertibleMarketSnapshot,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: Option<&PreparedJumpGeometry>,
) -> Result<JumpLaw, CbPricingError> {
    if !spreads.liquidity_oas.is_finite()
        || !spreads.pending_borrow_shift.is_finite()
        || risk.len() > 32
        || risk.iter().enumerate().any(|(i, p)| risk[..i].contains(p))
    {
        return Err(invalid(
            "invalid delivery spreads or duplicate/excess tangent lanes",
        ));
    }
    if risk.contains(&DeliveryDirection::PendingRecovery)
        && !matches!(
            policy.default_settlement,
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
        )
    {
        return Err(invalid("pending recovery direction requires cash recovery"));
    }
    let mut law = JumpLaw::new(model, cfg)?;
    if let Some(g) = geometry {
        law.geometry = Some(g.clone());
        law.grid_intensity = g.lambda_max;
        if law.lambda > g.lambda_max + 1e-12 {
            return Err(invalid("delivery trial leaves prepared jump domain"));
        }
    }
    for (i, p) in risk.iter().enumerate() {
        law.nonmarket_lanes[i] = !matches!(p, DeliveryDirection::Market(_));
    }
    let parameters: Vec<_> = risk
        .iter()
        .map(|p| match p {
            DeliveryDirection::Market(p) => *p,
            _ => JumpRiskParameter::Recovery,
        })
        .collect();
    law.prepare_tangents(model, cfg, market, &parameters)?;
    let seed = |value, p| JumpJet {
        val: value,
        d: std::array::from_fn(|j| f64::from(risk.get(j) == Some(&p))),
    };
    law.liquidity_oas = seed(spreads.liquidity_oas, DeliveryDirection::LiquidityOas);
    law.pending_borrow = seed(
        spreads.pending_borrow_shift,
        DeliveryDirection::PendingBorrowShift,
    );
    law.include_pending_share_oas = spreads.include_pending_share_oas;
    law.separate_pending_recovery = true;
    law.aggregate_work = true;
    law.pending_recovery_lane = risk
        .iter()
        .position(|p| *p == DeliveryDirection::PendingRecovery);
    Ok(law)
}

pub(crate) struct PreparedDeliveryResult {
    pub price: f64,
    pub cash: f64,
    pub jacobian: Vec<f64>,
    pub cash_jacobian: Vec<f64>,
    pub status: DeliveryDerivativeStatus,
    pub rollbacks: usize,
    pub steps: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepared_delivery_value(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    jumps: Option<CcbJumpModel>,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    claim: Option<&ResolvedConversionDelivery>,
    risk: &[DeliveryDirection],
    spreads: DeliverySpreads,
    geometry: &PreparedJumpGeometry,
) -> Result<PreparedDeliveryResult, CbPricingError> {
    if let Some(claim) = claim {
        validate_delivery_market(c, m)?;
        validate_delivery_policy(c, policy)?;
        if m.valuation_date < claim.election_date
            || claim.settlement_date < claim.election_date
            || ![
                claim.shares,
                claim.fixed_cash,
                claim.election_value_for_recovery,
            ]
            .iter()
            .all(|x| nonnegative(*x))
        {
            return Err(invalid("invalid frozen delivery panel claim"));
        }
        if m.cross_currency.is_some() || cfg.afv.jdcev.is_some() || cfg.afv.use_volatility_smile {
            return Err(CbPricingError::UnsupportedClause(
                "frozen delivery requires flat single-currency dynamics".into(),
            ));
        }
        let model = jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        });
        let law = delivery_law(model, m, cfg, policy, risk, spreads, Some(geometry))?;
        let (mut value, mut cash) = (jc(0.0), jc(0.0));
        let mut rollbacks = 0;
        if m.valuation_date < claim.settlement_date
            && pending_default_date(c)?.is_none_or(|d| d > m.valuation_date)
        {
            rollbacks = 1;
            let spots = delivery_spots(m, cfg)?;
            let mut shares = claim.shares;
            for action in &c.spec.spec.corporate_actions {
                let date = c
                    .calendar
                    .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
                if date > claim.election_date && date <= m.valuation_date {
                    shares *= pending_action_factor(action, policy)?;
                }
            }
            let bases = delivery_basis_cohort(
                c,
                m,
                cfg,
                &law,
                policy,
                &spots,
                claim.settlement_date,
                &[m.valuation_date],
            )?;
            let b = &bases[&m.valuation_date];
            let i = spots.len() / 2;
            let fixed =
                b.cash[i] * claim.fixed_cash + b.recovery[i] * claim.election_value_for_recovery;
            value = b.share[i] * shares + fixed;
            cash = b.share_cash[i] * shares + fixed;
        }
        Ok(PreparedDeliveryResult {
            price: value.val,
            cash: cash.val,
            jacobian: value.d[..risk.len()].to_vec(),
            cash_jacobian: cash.d[..risk.len()].to_vec(),
            status: if law.topology_kink.get() {
                DeliveryDerivativeStatus::InterpolationKnot
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            },
            rollbacks,
            steps: law.transport_steps.get(),
        })
    } else {
        let result = delivery_engine_prepared(
            c,
            m,
            jumps,
            cfg,
            policy,
            clauses,
            risk,
            spreads,
            Some(geometry),
        )?;
        let i = result.spots.len() / 2;
        Ok(PreparedDeliveryResult {
            price: result.value[i].val,
            cash: result.cash[i].val,
            jacobian: result.value[i].d[..risk.len()].to_vec(),
            cash_jacobian: result.cash[i].d[..risk.len()].to_vec(),
            status: result.status,
            rollbacks: result.rollbacks,
            steps: result.steps,
        })
    }
}

pub use crate::calibration::DeliveryDerivativeStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StockConnectRoute {
    Local,
    Northbound,
    Southbound,
}
#[derive(Clone, Copy, Debug)]
pub struct ResolvedDeliveryDates {
    pub election_date: Date,
    pub share_delivery_date: Date,
    pub first_sellable_date: Date,
    pub cash_settlement_date: Date,
}
#[derive(Clone, Debug)]
pub struct ResolvedHybridDeliverySchedule {
    pub route: StockConnectRoute,
    pub dates: Vec<ResolvedDeliveryDates>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeliveryFxSettlement {
    DeliveryDateFx,
    ElectionSpotLocked,
    ContractualFixed { domestic_per_foreign: f64 },
}
#[derive(Clone, Debug)]
pub struct HybridDeliveryPideConfig {
    pub primary_nodes: usize,
    pub secondary_nodes: usize,
    pub primary_log_half_width: f64,
    pub secondary_log_half_width: f64,
    pub time_steps: usize,
    pub axis_volatility_caps: [f64; 2],
    pub max_legal_states: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
    pub future_trigger_mode: crate::state::FutureTriggerMode,
    pub smoothing_width: f64,
}
impl Default for HybridDeliveryPideConfig {
    fn default() -> Self {
        Self {
            primary_nodes: 31,
            secondary_nodes: 31,
            primary_log_half_width: 2.0,
            secondary_log_half_width: 2.0,
            time_steps: 32,
            axis_volatility_caps: [0.6, 0.6],
            max_legal_states: 64,
            max_working_cells: 20_000_000,
            max_transport_work: 200_000_000,
            future_trigger_mode: crate::state::FutureTriggerMode::ExactDiscreteState,
            smoothing_width: 0.0,
        }
    }
}
pub struct CrossCurrencyDeliveryConfig<'a> {
    pub foreign_discount_curve: &'a ql_curves::DiscountCurve<f64>,
    pub fx_spot_dom_per_for: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation: f64,
    pub conversion_fx_dom_per_for: f64,
    pub fx_settlement: DeliveryFxSettlement,
    pub schedule: &'a ResolvedHybridDeliverySchedule,
    pub spreads: DeliverySpreads,
    pub numerics: &'a HybridDeliveryPideConfig,
}
#[derive(Clone, Copy, Debug)]
pub struct ResolvedHConversionTerms {
    pub effective_date: Date,
    pub shares_per_unit: f64,
    pub fixed_domestic_cash_per_unit: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhDualConversionChoice {
    AOnly,
    HOnly,
    BestOfAOrH,
}
pub struct AhDeliveryConfig<'a> {
    pub h_spot_hkd: f64,
    pub h_volatility: f64,
    pub h_carry_curve: &'a crate::market::CurveSnapshot,
    pub hkd_discount_curve: &'a ql_curves::DiscountCurve<f64>,
    pub fx_spot_cny_per_hkd: f64,
    pub fx_volatility: f64,
    pub correlations: [[f64; 3]; 3],
    pub h_conversion_terms: &'a [ResolvedHConversionTerms],
    pub h_corporate_actions: &'a [CorporateAction],
    pub choice: AhDualConversionChoice,
    pub h_fx_settlement: DeliveryFxSettlement,
    pub a_schedule: &'a ResolvedHybridDeliverySchedule,
    pub h_schedule: &'a ResolvedHybridDeliverySchedule,
    pub a_delivery: &'a ConversionDeliveryPolicy,
    pub h_delivery: &'a ConversionDeliveryPolicy,
    pub spreads: DeliverySpreads,
    pub h_delivery_borrow: f64,
    pub numerics: &'a HybridDeliveryPideConfig,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridDeliveryRiskParameter {
    PrimarySpot,
    HSpot,
    FxSpot,
    PrimaryVolatility,
    HVolatility,
    FxVolatility,
    EquityFxCorrelation,
    AhCorrelation,
    AFxCorrelation,
    HFxCorrelation,
    DomesticParallelRate,
    ForeignParallelRate,
    PrimaryCarry,
    HCarry,
    ParallelHazard,
    MarketRecovery,
    PrimaryPendingRecovery,
    HPendingRecovery,
    PrimaryDeliveryBorrow,
    HDeliveryBorrow,
    LiquidityOas,
}
pub struct HybridDeliveryTangentRequest<'a> {
    pub parameters: &'a [HybridDeliveryRiskParameter],
}
pub struct HybridDeliveryTangentReport {
    /// Only requested delta/vega/rho/cs01 are populated; gamma/theta are not computed.
    pub valuation: ConvertibleBondReport,
    pub parameters: Vec<HybridDeliveryRiskParameter>,
    pub price_tangents: Vec<f64>,
    pub cash_component_tangents: Vec<f64>,
    pub derivative_status: Vec<DeliveryDerivativeStatus>,
    pub legal_states: usize,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub peak_working_cells: usize,
}

enum HybridKind<'a> {
    Cross(&'a CrossCurrencyDeliveryConfig<'a>),
    Ah(&'a AhDeliveryConfig<'a>),
}
struct HybridContext<'a> {
    kind: HybridKind<'a>,
    cfg: &'a HybridDeliveryPideConfig,
    risk: &'a [HybridDeliveryRiskParameter],
    axes: [Vec<f64>; 2],
    primary_root: f64,
    kink: std::cell::Cell<bool>,
    election_ties: std::cell::Cell<[bool; 32]>,
    left_direction: std::cell::Cell<bool>,
    covariance_knot: std::cell::Cell<bool>,
    work: std::cell::Cell<usize>,
    steps: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
    recovery_base: f64,
    supported_credit: bool,
    homogeneous: bool,
    bases: std::cell::RefCell<std::collections::BTreeMap<(Date, usize), HybridPendingBasis>>,
}
#[derive(Clone)]
struct HybridPendingBasis {
    shares: Vec<JumpJet>,
    share_cash: Vec<JumpJet>,
    cash: JumpJet,
    recovery: JumpJet,
}
impl HybridContext<'_> {
    fn seed(&self, x: f64, p: HybridDeliveryRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|j| f64::from(self.risk.get(j) == Some(&p))),
        }
    }
    fn spreads(&self) -> DeliverySpreads {
        match self.kind {
            HybridKind::Cross(c) => c.spreads,
            HybridKind::Ah(c) => c.spreads,
        }
    }
    fn foreign(&self) -> &ql_curves::DiscountCurve<f64> {
        match self.kind {
            HybridKind::Cross(c) => c.foreign_discount_curve,
            HybridKind::Ah(c) => c.hkd_discount_curve,
        }
    }
    fn schedule(&self, leg: usize) -> &ResolvedHybridDeliverySchedule {
        match self.kind {
            HybridKind::Cross(c) => c.schedule,
            HybridKind::Ah(c) => {
                if leg == 0 {
                    c.a_schedule
                } else {
                    c.h_schedule
                }
            }
        }
    }
    fn fx_rule(&self) -> DeliveryFxSettlement {
        match self.kind {
            HybridKind::Cross(c) => c.fx_settlement,
            HybridKind::Ah(c) => c.h_fx_settlement,
        }
    }
    fn fixed_h(&self) -> bool {
        matches!(
            self.fx_rule(),
            DeliveryFxSettlement::ContractualFixed { .. }
        )
    }
    fn dimensions(&self) -> usize {
        self.axes[0].len() * self.axes[1].len()
    }
    fn coords(&self, i: usize) -> (f64, f64) {
        (
            self.axes[0][i / self.axes[1].len()],
            self.axes[1][i % self.axes[1].len()],
        )
    }
    fn axis_jet(&self, axis: usize, index: usize) -> JumpJet {
        use HybridDeliveryRiskParameter::*;
        let value = self.axes[axis][index];
        let root = if axis == 0 {
            self.seed(self.primary_root, PrimarySpot)
        } else {
            match self.kind {
                HybridKind::Cross(c) => self.seed(c.fx_spot_dom_per_for, FxSpot),
                HybridKind::Ah(c) => {
                    let h = self.seed(c.h_spot_hkd, HSpot);
                    if self.fixed_h() {
                        h
                    } else {
                        h * self.seed(c.fx_spot_cny_per_hkd, FxSpot)
                    }
                }
            }
        };
        JumpJet {
            val: value,
            d: root.d.map(|d| d * value / root.val),
        }
    }
    fn node(&self, i: usize) -> (JumpJet, JumpJet) {
        (
            self.axis_jet(0, i / self.axes[1].len()),
            self.axis_jet(1, i % self.axes[1].len()),
        )
    }
    fn election_schedule(&self) -> &ResolvedHybridDeliverySchedule {
        self.schedule(usize::from(
            matches!(self.kind,HybridKind::Ah(c) if c.choice==AhDualConversionChoice::HOnly),
        ))
    }
    fn has_election(&self, date: Date) -> bool {
        self.election_schedule()
            .dates
            .iter()
            .any(|r| r.election_date == date)
    }
    fn reserve(&self, states: usize, notices: usize) -> Result<(), CbPricingError> {
        let layers = notices
            .checked_add(6)
            .and_then(|n| n.checked_mul(states))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(12))
            .ok_or_else(|| limit("hybrid layer product overflow"))?;
        let cells=self.dimensions().checked_mul(33).and_then(|n| n.checked_mul(layers))
            .filter(|n| *n<=self.cfg.max_working_cells).ok_or_else(||limit("hybrid value/cash, pending, legal and tangent grids exceed working-cell budget"))?;
        self.peak.set(cells);
        Ok(())
    }
    fn interp(&self, values: &[JumpJet], s: JumpJet, x: JumpJet) -> JumpJet {
        let bracket = |axis: &[f64], v: f64| {
            let hi = axis.partition_point(|a| *a < v).clamp(1, axis.len() - 1);
            (hi - 1, hi)
        };
        // For an admitted homogeneous terminal A/H claim, interpolate the
        // ratio and radial scale separately. The origin carries the uniform
        // default-cash source (including its tangent), not an equity boundary.
        if self.homogeneous && matches!(self.kind, HybridKind::Ah(_)) && s.val > 0.0 {
            let row = self.axes[0].len() / 2;
            let anchor = self.axis_jet(0, row);
            let target = x * anchor / s;
            let (lo, hi) = bracket(&self.axes[1], target.val);
            let w = (target - self.axis_jet(1, lo)) / (self.axis_jet(1, hi) - self.axis_jet(1, lo));
            let left = values[row * self.axes[1].len() + lo];
            let right = values[row * self.axes[1].len() + hi];
            let at = left + w * (right - left);
            return values[0] + (at - values[0]) * s / anchor;
        }
        let (a, b) = bracket(&self.axes[0], s.val);
        let (c, d) = bracket(&self.axes[1], x.val);
        let ws = (s - self.axis_jet(0, a)) / (self.axis_jet(0, b) - self.axis_jet(0, a));
        let wx = (x - self.axis_jet(1, c)) / (self.axis_jet(1, d) - self.axis_jet(1, c));
        let at = |i, j| values[i * self.axes[1].len() + j];
        let low = at(a, c) * (jc(1.0) - wx) + at(a, d) * wx;
        let high = at(b, c) * (jc(1.0) - wx) + at(b, d) * wx;
        low * (jc(1.0) - ws) + high * ws
    }
    fn root(&self, m: &ConvertibleMarketSnapshot, values: &[JumpJet]) -> JumpJet {
        use HybridDeliveryRiskParameter::*;
        let s = self.seed(m.spot, PrimarySpot);
        let x = match self.kind {
            HybridKind::Cross(c) => self.seed(c.fx_spot_dom_per_for, FxSpot),
            HybridKind::Ah(c) => {
                let h = self.seed(c.h_spot_hkd, HSpot);
                if self.fixed_h() {
                    h
                } else {
                    h * self.seed(c.fx_spot_cny_per_hkd, FxSpot)
                }
            }
        };
        self.interp(values, s, x)
    }
    // Variances/covariance, not an effective correlation divided by sigma_Z.
    #[allow(clippy::type_complexity)]
    fn dynamics(
        &self,
        m: &ConvertibleMarketSnapshot,
        left: f64,
        right: f64,
        pending: Option<usize>,
    ) -> Result<([JumpJet; 2], [JumpJet; 2], JumpJet, JumpJet, JumpJet), CbPricingError> {
        use HybridDeliveryRiskParameter::*;
        let dt = right - left;
        let rd = self.seed(m.instantaneous_rate(left, right), DomesticParallelRate);
        let rf = self.seed(
            -(self.foreign().discount_factor(right) / self.foreign().discount_factor(left)).ln()
                / dt,
            ForeignParallelRate,
        );
        let h = self.seed(m.average_hazard_rate(left, right), ParallelHazard);
        let q = self.seed(m.average_borrow_rate(left, right), PrimaryCarry);
        let sigma = self.seed(
            m.equity_surface
                .ok_or_else(|| invalid("hybrid volatility missing"))?
                .flat_volatility,
            PrimaryVolatility,
        );
        let borrow = self.seed(self.spreads().pending_borrow_shift, PrimaryDeliveryBorrow);
        let out = match self.kind {
            HybridKind::Cross(c) => {
                let fx = self.seed(c.fx_volatility, FxVolatility);
                let covariance =
                    self.seed(c.equity_fx_correlation, EquityFxCorrelation) * sigma * fx;
                (
                    [
                        rf - q + h - covariance - if pending.is_some() { borrow } else { jc(0.0) },
                        rd - rf,
                    ],
                    [sigma * sigma, fx * fx],
                    covariance,
                    rd,
                    h,
                )
            }
            HybridKind::Ah(c) => {
                let sh = self.seed(c.h_volatility, HVolatility);
                let sx = self.seed(c.fx_volatility, FxVolatility);
                let rhx = self.seed(c.correlations[1][2], HFxCorrelation);
                let mut proxy = m.clone();
                proxy.borrow_curve = Some(c.h_carry_curve.clone());
                let qh = self.seed(proxy.average_borrow_rate(left, right), HCarry);
                let bh = self.seed(c.h_delivery_borrow, HDeliveryBorrow);
                let covariance = if self.fixed_h() {
                    sigma * sh * self.seed(c.correlations[0][1], AhCorrelation)
                } else {
                    sigma
                        * (sh * self.seed(c.correlations[0][1], AhCorrelation)
                            + sx * self.seed(c.correlations[0][2], AFxCorrelation))
                };
                let var = if self.fixed_h() {
                    sh * sh
                } else {
                    sh * sh + sx * sx + rhx * sh * sx * 2.0
                };
                (
                    [
                        rd - q + h - if pending == Some(0) { borrow } else { jc(0.0) },
                        if self.fixed_h() {
                            rf - qh + h - rhx * sh * sx
                        } else {
                            rd - qh + h
                        } - if pending == Some(1) { bh } else { jc(0.0) },
                    ],
                    [sigma * sigma, var],
                    covariance,
                    rd,
                    h,
                )
            }
        };
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    fn transport(
        &self,
        m: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        left: f64,
        right: f64,
        principal: f64,
        pending: Option<usize>,
        share_oas: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        use HybridDeliveryRiskParameter::*;
        let work = self
            .dimensions()
            .checked_mul(33 * 9 * 8)
            .and_then(|n| n.checked_add(self.work.get()))
            .filter(|n| *n <= self.cfg.max_transport_work)
            .ok_or_else(|| limit("hybrid transport work budget exceeded"))?;
        self.work.set(work);
        self.steps.set(self.steps.get() + 1);
        let (drift, var, cov, rd, h) = self.dynamics(m, left, right, pending)?;
        let dt = right - left;
        let mut p = [[jc(0.0); 3]; 2];
        let mut factors = [[1.0; 3]; 2];
        for k in 0..2 {
            if var[k].val < -1e-12 || var[k].val > self.cfg.axis_volatility_caps[k].powi(2) + 1e-12
            {
                return Err(invalid("hybrid trial leaves prepared variance support"));
            }
            let cap = self.cfg.axis_volatility_caps[k];
            let width = (3.0 * cap * cap * dt).sqrt().max(1e-5);
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let second = (var[k] * dt).exp() - 1.0;
            p[k][2] = second / (up * (up - down));
            p[k][0] = second / (down * (down - up));
            p[k][1] = jc(1.0) - p[k][0] - p[k][2];
            factors[k] = [1.0 + down, 1.0, 1.0 + up];
            if p[k].iter().any(|v| v.val < -1e-12 || !v.val.is_finite()) {
                return Err(invalid("hybrid marginal support is not positive"));
            }
        }
        let weights = if cov.val == 0.0 && cov.d.iter().any(|d| *d != 0.0) {
            self.covariance_knot.set(true);
            let mut positive = hybrid_joint_row(p, factors, cov * dt, &self.kink, false)?;
            let negative = hybrid_joint_row(p, factors, cov * dt, &self.kink, true)?;
            for i in 0..3 {
                for j in 0..3 {
                    for lane in 0..32 {
                        if (cov.d[lane] < 0.0) != self.left_direction.get() {
                            positive[i][j].d[lane] = negative[i][j].d[lane];
                        }
                    }
                }
            }
            positive
        } else {
            hybrid_joint_row(p, factors, cov * dt, &self.kink, cov.val < 0.0)?
        };
        let z = if share_oas {
            self.seed(self.spreads().liquidity_oas, LiquidityOas)
        } else {
            jc(0.0)
        };
        let recovery = self.seed(
            m.credit_recovery.unwrap_or(self.recovery_base),
            MarketRecovery,
        );
        let recovery = if self.supported_credit {
            jc(0.25) + recovery * 0.75
        } else {
            recovery
        };
        let forward = drift.map(|d| (d * dt).exp());
        let discount = (-(rd + h + z) * dt).exp();
        let source = h * recovery * principal * jet_annuity(rd + h + z, dt);
        let mut out = vec![jc(0.0); v.len()];
        let mut cash = out.clone();
        for i in 0..v.len() {
            let (s, x) = self.node(i);
            for a in 0..3 {
                for d in 0..3 {
                    let target_s = forward[0] * (s * factors[0][a]);
                    let target_x = forward[1] * (x * factors[1][d]);
                    out[i] += weights[a][d] * self.interp(v, target_s, target_x);
                    cash[i] += weights[a][d] * self.interp(b, target_s, target_x);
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
    fn pending_basis(
        &self,
        engine: &DeliveryEngine<'_>,
        date: Date,
        leg: usize,
    ) -> Result<HybridPendingBasis, CbPricingError> {
        if let Some(b) = self.bases.borrow().get(&(date, leg)) {
            return Ok(b.clone());
        }
        let settlement = self
            .schedule(leg)
            .dates
            .iter()
            .find(|d| d.election_date == date)
            .ok_or_else(|| invalid("hybrid schedule does not cover election"))?
            .share_delivery_date;
        let policy = match self.kind {
            HybridKind::Cross(_) => engine.policy,
            HybridKind::Ah(c) => {
                if leg == 0 {
                    c.a_delivery
                } else {
                    c.h_delivery
                }
            }
        };
        let mut shares: Vec<_> = (0..self.dimensions())
            .map(|i| {
                let (s, x) = self.node(i);
                match self.kind {
                    HybridKind::Cross(c) => match c.fx_settlement {
                        DeliveryFxSettlement::DeliveryDateFx => s * x,
                        DeliveryFxSettlement::ElectionSpotLocked => s,
                        DeliveryFxSettlement::ContractualFixed {
                            domestic_per_foreign,
                        } => s * domestic_per_foreign,
                    },
                    HybridKind::Ah(c) => {
                        if leg == 0 {
                            s
                        } else {
                            match c.h_fx_settlement {
                                DeliveryFxSettlement::ContractualFixed {
                                    domestic_per_foreign,
                                } => x * domestic_per_foreign,
                                _ => x,
                            }
                        }
                    }
                }
            })
            .collect();
        let mut share_cash = vec![jc(0.0); shares.len()];
        let mut cash = jc(1.0);
        let mut recovery = jc(0.0);
        let start = (date - engine.market.valuation_date) as f64 / 365.0;
        let end = (settlement - engine.market.valuation_date) as f64 / 365.0;
        let mut times = vec![start, end];
        let count = ((end - start) * self.cfg.time_steps as f64).ceil().max(1.0) as usize;
        if count > self.cfg.max_transport_work {
            return Err(limit("hybrid pending mesh too large"));
        }
        times.extend((1..count).map(|i| start + (end - start) * i as f64 / count as f64));
        times.extend(
            engine
                .market
                .curve_knot_times(end)
                .into_iter()
                .filter(|t| *t > start),
        );
        times.extend(
            self.foreign()
                .times
                .iter()
                .copied()
                .filter(|t| *t > start && *t < end),
        );
        let default = pending_default_date(engine.contract)?;
        if let Some(d) = default.filter(|d| *d > date && *d <= settlement) {
            times.push((d - engine.market.valuation_date) as f64 / 365.0);
        }
        let actions = if leg == 0 {
            delivery_passive_maps(engine.contract, engine.market, date, settlement)?
        } else {
            let mut maps: std::collections::BTreeMap<Date, Vec<CorporateAction>> =
                std::collections::BTreeMap::new();
            if let HybridKind::Ah(c) = self.kind {
                for a in c.h_corporate_actions {
                    if a.date() > date && a.date() <= settlement {
                        maps.entry(a.date()).or_default().push(a.clone());
                    }
                }
            }
            for actions in maps.values_mut() {
                actions.sort_by(|a, b| {
                    (crate::resolve::passive_priority(a), a.source_id())
                        .cmp(&(crate::resolve::passive_priority(b), b.source_id()))
                });
            }
            maps
        };
        times.extend(
            actions
                .keys()
                .map(|d| (*d - engine.market.valuation_date) as f64 / 365.0),
        );
        if let HybridKind::Ah(c) = self.kind {
            times.extend(
                c.h_carry_curve
                    .times
                    .iter()
                    .copied()
                    .filter(|t| *t > start && *t < end),
            );
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        let rp = match policy.default_settlement {
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => self.seed(
                r,
                if leg == 0 {
                    HybridDeliveryRiskParameter::PrimaryPendingRecovery
                } else {
                    HybridDeliveryRiskParameter::HPendingRecovery
                },
            ),
            _ => jc(0.0),
        };
        for k in (1..times.len()).rev() {
            let t = times[k];
            let left = times[k - 1];
            let dt = t - left;
            let event_date = engine
                .market
                .valuation_date
                .add_days((t * 365.0).round() as i32);
            if default.is_some_and(|d| (d - engine.market.valuation_date) as f64 / 365.0 == t) {
                shares.fill(jc(0.0));
                share_cash.fill(jc(0.0));
                cash = jc(0.0);
                recovery = rp;
            } else if (event_date - engine.market.valuation_date) as f64 / 365.0 == t {
                for action in actions.get(&event_date).into_iter().flatten().rev() {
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
                    let old = shares.clone();
                    let old_cash = share_cash.clone();
                    for i in 0..shares.len() {
                        let (s, x) = self.node(i);
                        let (s1, x1) = if leg == 0 {
                            (corporate_action_spot(s, action), x)
                        } else {
                            (s, corporate_action_spot(x, action))
                        };
                        let fx = match self.kind {
                            HybridKind::Cross(c) => match c.fx_settlement {
                                DeliveryFxSettlement::DeliveryDateFx => x,
                                DeliveryFxSettlement::ElectionSpotLocked => jc(1.0),
                                DeliveryFxSettlement::ContractualFixed {
                                    domestic_per_foreign,
                                } => jc(domestic_per_foreign),
                            },
                            HybridKind::Ah(c) => {
                                if leg == 0 {
                                    jc(1.0)
                                } else {
                                    match c.h_fx_settlement {
                                        DeliveryFxSettlement::ContractualFixed {
                                            domestic_per_foreign,
                                        } => jc(domestic_per_foreign),
                                        _ => jc(1.0),
                                    }
                                }
                            }
                        };
                        shares[i] = self.interp(&old, s1, x1) * factor + fx * entitled;
                        share_cash[i] = self.interp(&old_cash, s1, x1) * factor + fx * entitled;
                    }
                }
            }
            let effective_pending = Some(leg);
            let stock: Vec<_> = shares
                .iter()
                .zip(&share_cash)
                .map(|(v, b)| *v - *b)
                .collect();
            let (stock, _) = self.transport(
                engine.market,
                &stock,
                &vec![jc(0.0); shares.len()],
                left,
                t,
                0.0,
                effective_pending,
                self.spreads().include_pending_share_oas,
            )?;
            let (paid, _) = self.transport(
                engine.market,
                &share_cash,
                &share_cash,
                left,
                t,
                0.0,
                effective_pending,
                true,
            )?;
            shares = stock.iter().zip(&paid).map(|(s, b)| *s + *b).collect();
            share_cash = paid;
            let (_, _, _, rd, h) = self.dynamics(engine.market, left, t, effective_pending)?;
            let z = self.seed(
                self.spreads().liquidity_oas,
                HybridDeliveryRiskParameter::LiquidityOas,
            );
            let df = (-(rd + h + z) * dt).exp();
            cash *= df;
            recovery = df * recovery + h * rp * jet_annuity(rd + h + z, dt);
        }
        if matches!(self.kind,HybridKind::Cross(c) if c.fx_settlement==DeliveryFxSettlement::ElectionSpotLocked)
        {
            for (i, v) in shares.iter_mut().enumerate() {
                *v *= self.node(i).1;
                share_cash[i] *= self.node(i).1;
            }
        }
        // In (A,Z), an election FX lock differs from floating delivery only by
        // the pending quanto/rate differential, not by the live Z drift.
        if let HybridKind::Ah(c) = self.kind
            && leg == 1
            && c.h_fx_settlement == DeliveryFxSettlement::ElectionSpotLocked
        {
            use HybridDeliveryRiskParameter::*;
            let rd = self.seed(
                engine.market.instantaneous_rate(start, end),
                DomesticParallelRate,
            );
            let rf = if end > start {
                self.seed(
                    -(self.foreign().discount_factor(end) / self.foreign().discount_factor(start))
                        .ln()
                        / (end - start),
                    ForeignParallelRate,
                )
            } else {
                jc(0.0)
            };
            let quanto = self.seed(c.correlations[1][2], HFxCorrelation)
                * self.seed(c.h_volatility, HVolatility)
                * self.seed(c.fx_volatility, FxVolatility);
            let factor = (-(rd - rf + quanto) * (end - start)).exp();
            for v in &mut shares {
                *v *= factor;
            }
        }
        let b = HybridPendingBasis {
            shares,
            share_cash,
            cash,
            recovery,
        };
        self.bases.borrow_mut().retain(|(d, _), _| *d == date);
        self.bases.borrow_mut().insert((date, leg), b.clone());
        engine.rollbacks.set(engine.rollbacks.get() + 1);
        Ok(b)
    }
    fn election(
        &self,
        engine: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let legs: Vec<_> = match self.kind {
            HybridKind::Cross(_) => vec![0],
            HybridKind::Ah(c) => match c.choice {
                AhDualConversionChoice::AOnly => vec![0],
                AhDualConversionChoice::HOnly => vec![1],
                AhDualConversionChoice::BestOfAOrH => vec![0, 1],
            },
        };
        let mut value = vec![jc(0.0); self.dimensions()];
        let mut cash = value.clone();
        for (leg_index, leg) in legs.into_iter().enumerate() {
            let b = self.pending_basis(engine, date, leg)?;
            let (shares, fixed) = match self.kind {
                HybridKind::Cross(c) => (terms.1 / c.conversion_fx_dom_per_for, 0.0),
                HybridKind::Ah(c) => {
                    if leg == 0 {
                        crate::resolve::conversion_entitlement(engine.contract, date, 1.0, terms.0)?
                    } else {
                        let terms = c
                            .h_conversion_terms
                            .iter()
                            .rev()
                            .find(|r| r.effective_date <= date)
                            .ok_or_else(|| invalid("missing H conversion terms"))?;
                        (terms.shares_per_unit, terms.fixed_domestic_cash_per_unit)
                    }
                }
            };
            if matches!(self.kind, HybridKind::Cross(_)) && shares.fract() != 0.0 {
                return Err(CbPricingError::UnsupportedClause(
                    "foreign fractional cash-in-lieu needs explicit foreign cash terms".into(),
                ));
            }
            for i in 0..value.len() {
                let (s, x) = self.node(i);
                let election = match self.kind {
                    HybridKind::Cross(c) => {
                        s * match c.fx_settlement {
                            DeliveryFxSettlement::ContractualFixed {
                                domestic_per_foreign,
                            } => jc(domestic_per_foreign),
                            _ => x,
                        }
                    }
                    HybridKind::Ah(c) => {
                        if leg == 0 {
                            s
                        } else {
                            match c.h_fx_settlement {
                                DeliveryFxSettlement::ContractualFixed {
                                    domestic_per_foreign,
                                } => x * domestic_per_foreign,
                                _ => x,
                            }
                        }
                    }
                };
                let common = b.cash * fixed + b.recovery * (election * shares + fixed);
                let v = b.shares[i] * shares + common;
                // Choice is made now, between conditional delivery marks.
                if leg_index == 0 || v.val > value[i].val {
                    value[i] = v;
                    cash[i] = b.share_cash[i] * shares + common;
                } else if (v.val - value[i].val).abs() < 1e-12 && jets_differ(v, value[i]) {
                    let mut ties = self.election_ties.get();
                    for (j, tie) in ties.iter_mut().enumerate() {
                        *tie |= (v.d[j] - value[i].d[j]).abs()
                            > 64.0 * f64::EPSILON * (1.0 + v.d[j].abs() + value[i].d[j].abs());
                    }
                    self.election_ties.set(ties);
                }
            }
        }
        Ok((value, cash))
    }
}

fn jets_differ(a: JumpJet, b: JumpJet) -> bool {
    a.d.iter()
        .zip(&b.d)
        .any(|(x, y)| (x - y).abs() > 64.0 * f64::EPSILON * (1.0 + x.abs() + y.abs()))
}

fn hybrid_joint_row(
    p: [[JumpJet; 3]; 2],
    f: [[f64; 3]; 2],
    cov: JumpJet,
    kink: &std::cell::Cell<bool>,
    negative: bool,
) -> Result<[[JumpJet; 3]; 3], CbPricingError> {
    let base =
        std::array::from_fn::<_, 3, _>(|i| std::array::from_fn::<_, 3, _>(|j| p[0][i] * p[1][j]));
    let mean = |row: &[[JumpJet; 3]; 3]| {
        let mut out = jc(0.0);
        for i in 0..3 {
            for j in 0..3 {
                out += row[i][j] * (f[0][i] * f[1][j]);
            }
        }
        out
    };
    let mut extreme = [[jc(0.0); 3]; 3];
    let mut left = p[0];
    let mut right = p[1];
    let (mut i, mut jj) = (0, 0);
    while i < 3 && jj < 3 {
        let j = if !negative { jj } else { 2 - jj };
        if (left[i].val - right[j].val).abs() < 1e-14 && jets_differ(left[i], right[j]) {
            kink.set(true);
        }
        let mass = left[i].min_val(right[j]);
        extreme[i][j] += mass;
        left[i] -= mass;
        right[j] -= mass;
        if left[i].val <= 1e-15 {
            i += 1;
        }
        if right[j].val <= 1e-15 {
            jj += 1;
        }
    }
    let baseline = mean(&base);
    let span = mean(&extreme) - baseline;
    if span.val.abs() < 1e-15 {
        if cov.val.abs() > 1e-14 || cov.d.iter().any(|d| d.abs() > 1e-14) {
            return Err(invalid(
                "hybrid covariance has no feasible finite-stencil direction",
            ));
        }
        return Ok(base);
    }
    let weight = baseline * (cov.exp() - 1.0) / span;
    if !weight.val.is_finite() || weight.val < -1e-10 || weight.val > 1.0 + 1e-10 {
        return Err(invalid(
            "hybrid covariance outside positive fixed transport support",
        ));
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| base[i][j] * (jc(1.0) - weight) + extreme[i][j] * weight)
    }))
}

fn validate_hybrid_schedule(
    c: &ResolvedConvertibleBond,
    s: &ResolvedHybridDeliverySchedule,
    clauses: &DeliveryClauseConfig,
) -> Result<(), CbPricingError> {
    if s.dates.is_empty()
        || s.dates
            .windows(2)
            .any(|w| w[0].election_date >= w[1].election_date)
        || s.dates.iter().any(|r| {
            r.election_date < c.valuation_date
                || r.share_delivery_date < r.election_date
                || r.first_sellable_date < r.share_delivery_date
                || r.cash_settlement_date < r.first_sellable_date
        })
    {
        return Err(invalid(
            "hybrid delivery dates must be ordered, covered and chronological",
        ));
    }
    let mut elections = Vec::new();
    for day in 0..=(c.spec.spec.maturity_date - c.valuation_date) {
        let date = c.valuation_date.add_days(day);
        if c.conversion_is_available(date) && c.calendar.is_business_day(date)? {
            elections.push(date);
        }
    }
    for event in &c.event_book.events {
        match event.kind {
            EventKind::MandatoryConversion => elections.push(event.date),
            EventKind::IssuerCall { notice_days, .. } if clauses.conversion_at_call_deadline => {
                elections.push(notice_deadline(c, event, notice_days, clauses)?)
            }
            _ => {}
        }
    }
    let default = pending_default_date(c)?;
    if elections
        .iter()
        .any(|e| default.is_none_or(|d| *e < d) && !s.dates.iter().any(|r| r.election_date == *e))
    {
        return Err(invalid(
            "hybrid schedule missing authorized election/deadline",
        ));
    }
    Ok(())
}
fn validate_hybrid_numerics(n: &HybridDeliveryPideConfig) -> Result<(), CbPricingError> {
    if n.primary_nodes < 3
        || n.secondary_nodes < 3
        || n.time_steps == 0
        || n.max_legal_states == 0
        || !positive(n.primary_log_half_width)
        || !positive(n.secondary_log_half_width)
        || n.axis_volatility_caps.iter().any(|s| !nonnegative(*s))
        || !nonnegative(n.smoothing_width)
        || n.primary_nodes
            .checked_add(1)
            .and_then(|a| {
                n.secondary_nodes
                    .checked_add(1)
                    .and_then(|b| a.checked_mul(b))
            })
            .and_then(|a| a.checked_mul(33 * 20))
            .is_none_or(|a| a > n.max_working_cells)
    {
        return Err(limit("invalid or excessive hybrid grid dimensions"));
    }
    Ok(())
}
fn hybrid_axis(root: f64, n: usize, width: f64) -> Result<Vec<f64>, CbPricingError> {
    let mut out = vec![0.0];
    out.extend((0..n).map(|i| root * (-width + 2.0 * width * i as f64 / (n - 1) as f64).exp()));
    if out.iter().skip(1).any(|x| !positive(*x)) {
        return Err(invalid("hybrid axis overflows"));
    }
    Ok(out)
}
fn hybrid_report(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    context: &HybridContext<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
) -> Result<HybridDeliveryTangentReport, CbPricingError> {
    validate_delivery_market(c, m)?;
    if m.valuation_date != c.valuation_date
        || m.cross_currency.is_some()
        || m.equity_smile.is_some()
        || c.spec.spec.default_terms.equity_loss != 1.0
    {
        return Err(CbPricingError::UnsupportedClause(
            "hybrid delivery requires explicit diffusion/common total-loss default inputs".into(),
        ));
    }
    if context.risk.len() > 32
        || context
            .risk
            .iter()
            .enumerate()
            .any(|(i, p)| context.risk[..i].contains(p))
    {
        return Err(invalid("duplicate or excess hybrid directions"));
    }
    for (parameter, policy) in [
        (
            HybridDeliveryRiskParameter::PrimaryPendingRecovery,
            delivery,
        ),
        (
            HybridDeliveryRiskParameter::HPendingRecovery,
            match context.kind {
                HybridKind::Ah(c) => c.h_delivery,
                _ => delivery,
            },
        ),
    ] {
        if context.risk.contains(&parameter)
            && !matches!(
                policy.default_settlement,
                PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
            )
        {
            return Err(invalid(
                "hybrid pending recovery direction requires cash-recovery policy",
            ));
        }
        validate_delivery_policy(c, policy)?;
    }
    let cfg = JumpAfvPideConfig {
        afv: AfvPdeConfig {
            spot_nodes: context.cfg.primary_nodes,
            time_steps: context.cfg.time_steps,
            log_half_width: context.cfg.primary_log_half_width,
            max_working_cells: context.cfg.max_working_cells,
            future_trigger_mode: context.cfg.future_trigger_mode,
            smoothing_width: context.cfg.smoothing_width,
            ..Default::default()
        },
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        diagnostics: DiagnosticsRequest {
            include_convergence: false,
            ..Default::default()
        },
        max_legal_states: context.cfg.max_legal_states,
        max_jump_work: context.cfg.max_transport_work,
        ..Default::default()
    };
    let result = delivery_engine_full(
        c,
        m,
        None,
        &cfg,
        delivery,
        clauses,
        &[],
        context.spreads(),
        None,
        Some(context),
    )?;
    let price = context.root(m, &result.value);
    let cash = context.root(m, &result.cash);
    let mut directional_kinks = [false; 32];
    if context.covariance_knot.get() {
        context.left_direction.set(true);
        context.bases.borrow_mut().clear();
        let left = delivery_engine_full(
            c,
            m,
            None,
            &cfg,
            delivery,
            clauses,
            &[],
            context.spreads(),
            None,
            Some(context),
        )?;
        let lp = context.root(m, &left.value);
        let lc = context.root(m, &left.cash);
        for j in 0..context.risk.len() {
            directional_kinks[j] = (price.d[j] - lp.d[j]).abs()
                > 1e-9 * (1.0 + price.d[j].abs() + lp.d[j].abs())
                || (cash.d[j] - lc.d[j]).abs() > 1e-9 * (1.0 + cash.d[j].abs() + lc.d[j].abs());
        }
    }
    let request = CbPricingRequest {
        risk: cfg.risk,
        diagnostics: cfg.diagnostics,
        ..Default::default()
    };
    let mut valuation = price_with_callback(c, m, &request, &|c, _, d| {
        let mut components = delivery_components(c, d, &result);
        components.0 = price.val;
        components.1 = cash.val;
        components.2 = price.val - cash.val;
        components.3.capability.mode =
            "two-factor delivery transport with common-default domestic measure".into();
        Ok(components)
    })?;
    let domestic_parity = match context.kind {
        HybridKind::Cross(x) => {
            c.state.conversion_ratio / x.conversion_fx_dom_per_for
                * m.spot
                * match x.fx_settlement {
                    DeliveryFxSettlement::ContractualFixed {
                        domestic_per_foreign,
                    } => domestic_per_foreign,
                    _ => x.fx_spot_dom_per_for,
                }
        }
        HybridKind::Ah(x) => {
            let (shares, cash) = crate::resolve::conversion_entitlement(
                c,
                c.valuation_date,
                1.0,
                c.state.conversion_price,
            )?;
            let a = shares * m.spot + cash;
            let h = x
                .h_conversion_terms
                .iter()
                .rev()
                .find(|t| t.effective_date <= c.valuation_date)
                .map_or(0.0, |t| {
                    t.shares_per_unit
                        * x.h_spot_hkd
                        * match x.h_fx_settlement {
                            DeliveryFxSettlement::ContractualFixed {
                                domestic_per_foreign,
                            } => domestic_per_foreign,
                            _ => x.fx_spot_cny_per_hkd,
                        }
                        + t.fixed_domestic_cash_per_unit
                });
            match x.choice {
                AhDualConversionChoice::AOnly => a,
                AhDualConversionChoice::HOnly => h,
                AhDualConversionChoice::BestOfAOrH => a.max(h),
            }
        }
    };
    valuation.parity = domestic_parity * 100.0 / c.spec.spec.face_per_unit;
    valuation.premium =
        valuation.model_price * 100.0 / c.spec.spec.face_per_unit - valuation.parity;
    use HybridDeliveryRiskParameter::*;
    for (p, field) in [
        (PrimarySpot, &mut valuation.greeks.delta),
        (PrimaryVolatility, &mut valuation.greeks.vega),
        (DomesticParallelRate, &mut valuation.greeks.rho),
        (ParallelHazard, &mut valuation.greeks.cs01),
    ] {
        if let Some(j) = context.risk.iter().position(|q| *q == p) {
            *field = price.d[j];
        }
    }
    Ok(HybridDeliveryTangentReport {
        valuation,
        parameters: context.risk.to_vec(),
        price_tangents: price.d[..context.risk.len()].to_vec(),
        cash_component_tangents: cash.d[..context.risk.len()].to_vec(),
        derivative_status: context
            .risk
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let boundary = match p {
                    PrimaryVolatility => m
                        .equity_surface
                        .as_ref()
                        .is_some_and(|s| s.flat_volatility == 0.0),
                    HVolatility => matches!(context.kind,HybridKind::Ah(c) if c.h_volatility==0.0),
                    FxVolatility => match context.kind {
                        HybridKind::Cross(c) => c.fx_volatility == 0.0,
                        HybridKind::Ah(c) => c.fx_volatility == 0.0,
                    },
                    ParallelHazard => m
                        .credit_curve
                        .as_ref()
                        .is_none_or(|c| c.hazard_rates.contains(&0.0)),
                    _ => false,
                };
                if context.kink.get() || directional_kinks[j] {
                    DeliveryDerivativeStatus::InterpolationKnot
                } else if result.kink || context.election_ties.get()[j] {
                    DeliveryDerivativeStatus::ExerciseTie
                } else if boundary {
                    DeliveryDerivativeStatus::ParameterBoundary
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                }
            })
            .collect(),
        legal_states: result.states,
        primal_rollbacks: result.rollbacks,
        transport_steps: context.steps.get(),
        peak_working_cells: context.peak.get(),
    })
}
pub fn price_cross_currency_ccb_with_delivery_and_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    config: &CrossCurrencyDeliveryConfig<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    risk: &HybridDeliveryTangentRequest<'_>,
) -> Result<HybridDeliveryTangentReport, CbPricingError> {
    validate_hybrid_numerics(config.numerics)?;
    validate_curve(config.foreign_discount_curve, m.valuation_date)?;
    validate_hybrid_schedule(c, config.schedule, clauses)?;
    if !positive(config.fx_spot_dom_per_for)
        || !positive(config.conversion_fx_dom_per_for)
        || !nonnegative(config.fx_volatility)
        || !config.equity_fx_correlation.is_finite()
        || config.equity_fx_correlation.abs() > 1.0
        || matches!(config.fx_settlement,DeliveryFxSettlement::ContractualFixed{domestic_per_foreign} if !positive(domestic_per_foreign))
        || risk.parameters.iter().any(|p| {
            matches!(
                p,
                HybridDeliveryRiskParameter::HSpot
                    | HybridDeliveryRiskParameter::HVolatility
                    | HybridDeliveryRiskParameter::AhCorrelation
                    | HybridDeliveryRiskParameter::AFxCorrelation
                    | HybridDeliveryRiskParameter::HFxCorrelation
                    | HybridDeliveryRiskParameter::HCarry
                    | HybridDeliveryRiskParameter::HPendingRecovery
                    | HybridDeliveryRiskParameter::HDeliveryBorrow
            )
        })
    {
        return Err(invalid("invalid cross-currency delivery inputs/directions"));
    }
    let context = HybridContext {
        kind: HybridKind::Cross(config),
        primary_root: m.spot,
        cfg: config.numerics,
        risk: risk.parameters,
        axes: [
            hybrid_axis(
                m.spot,
                config.numerics.primary_nodes,
                config.numerics.primary_log_half_width,
            )?,
            hybrid_axis(
                config.fx_spot_dom_per_for,
                config.numerics.secondary_nodes,
                config.numerics.secondary_log_half_width,
            )?,
        ],
        kink: std::cell::Cell::new(false),
        work: std::cell::Cell::new(0),
        steps: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(0),
        election_ties: std::cell::Cell::new([false; 32]),
        left_direction: std::cell::Cell::new(false),
        covariance_knot: std::cell::Cell::new(false),
        recovery_base: c.spec.spec.default_terms.recovery_rate,
        supported_credit: c.spec.spec.credit_support.secured
            || c.spec.spec.credit_support.guarantor.is_some(),
        homogeneous: c.spec.spec.coupons.is_empty()
            && c.spec.spec.corporate_actions.is_empty()
            && c.spec.spec.issuer_calls.is_empty()
            && c.spec.spec.holder_puts.is_empty()
            && c.spec.spec.resets.is_empty()
            && c.state.conversion_ratio.fract() == 0.0
            && c.spec.spec.conversion.window_start >= c.spec.spec.maturity_date
            && c.spec.spec.conversion.mandatory_conversion_date == Some(c.spec.spec.maturity_date),
        bases: std::cell::RefCell::new(std::collections::BTreeMap::new()),
    };
    hybrid_report(c, m, &context, delivery, clauses)
}
pub fn price_ah_dual_listed_cb_with_delivery_and_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    config: &AhDeliveryConfig<'_>,
    clauses: &DeliveryClauseConfig,
    risk: &HybridDeliveryTangentRequest<'_>,
) -> Result<HybridDeliveryTangentReport, CbPricingError> {
    validate_hybrid_numerics(config.numerics)?;
    validate_curve(config.hkd_discount_curve, m.valuation_date)?;
    if config.choice != AhDualConversionChoice::HOnly {
        validate_hybrid_schedule(c, config.a_schedule, clauses)?;
    }
    if config.choice != AhDualConversionChoice::AOnly {
        validate_hybrid_schedule(c, config.h_schedule, clauses)?;
    }
    let r = &config.correlations;
    for i in 0..3 {
        for j in 0..3 {
            if !r[i][j].is_finite()
                || r[i][j].abs() > 1.0
                || (r[i][j] - r[j][i]).abs() > 1e-12
                || (i == j && r[i][j] != 1.0)
            {
                return Err(invalid(
                    "A/H/FX matrix must be symmetric with unit diagonal",
                ));
            }
        }
    }
    let determinant = 1.0 + 2.0 * r[0][1] * r[0][2] * r[1][2]
        - r[0][1].powi(2)
        - r[0][2].powi(2)
        - r[1][2].powi(2);
    if determinant < -1e-12 {
        return Err(invalid("A/H/FX correlation matrix is not PSD"));
    }
    let mut proxy = m.clone();
    proxy.borrow_curve = Some(config.h_carry_curve.clone());
    proxy.validate()?;
    if !positive(config.h_spot_hkd)
        || !positive(config.fx_spot_cny_per_hkd)
        || !nonnegative(config.h_volatility)
        || !nonnegative(config.fx_volatility)
        || !config.h_delivery_borrow.is_finite()
        || (config.choice != AhDualConversionChoice::AOnly
            && (config.h_conversion_terms.is_empty()
                || config.h_conversion_terms[0].effective_date > c.valuation_date
                || config
                    .h_conversion_terms
                    .windows(2)
                    .any(|w| w[0].effective_date >= w[1].effective_date)
                || config.h_conversion_terms.iter().any(|t| {
                    !positive(t.shares_per_unit) || !nonnegative(t.fixed_domestic_cash_per_unit)
                })))
        || matches!(config.h_fx_settlement,DeliveryFxSettlement::ContractualFixed{domestic_per_foreign} if !positive(domestic_per_foreign))
        || risk
            .parameters
            .contains(&HybridDeliveryRiskParameter::EquityFxCorrelation)
    {
        return Err(invalid("invalid A/H delivery inputs/directions"));
    }
    // Prescribed H terms are a separate schedule. Raw-H cash actions cannot be
    // recovered from (A,H*X), nor can mixed fixed/floating H settlement rules.
    for action in config
        .h_corporate_actions
        .iter()
        .filter(|_| config.choice != AhDualConversionChoice::AOnly)
    {
        action.validate()?;
        let homogeneous = matches!(
            action,
            CorporateAction::BonusOrSplit { .. } | CorporateAction::CapitalReduction { .. }
        ) || matches!(action,CorporateAction::EquityDistribution{cash_dividend_per_share, new_share_rate,..} if *cash_dividend_per_share==0.0 && *new_share_rate==0.0);
        if !homogeneous
            && !(matches!(
                config.h_fx_settlement,
                DeliveryFxSettlement::ContractualFixed { .. }
            ) && matches!(action, CorporateAction::Dividend { .. }))
        {
            return Err(CbPricingError::UnsupportedClause("H action is not Markov in the admitted 2D state (fixed-HKD dividends require raw H)".into()));
        }
    }
    let fixed = matches!(
        config.h_fx_settlement,
        DeliveryFxSettlement::ContractualFixed { .. }
    );
    let root = config.h_spot_hkd
        * if fixed {
            1.0
        } else {
            config.fx_spot_cny_per_hkd
        };
    let context = HybridContext {
        kind: HybridKind::Ah(config),
        primary_root: m.spot,
        cfg: config.numerics,
        risk: risk.parameters,
        axes: [
            hybrid_axis(
                m.spot,
                config.numerics.primary_nodes,
                config.numerics.primary_log_half_width,
            )?,
            hybrid_axis(
                root,
                config.numerics.secondary_nodes,
                config.numerics.secondary_log_half_width,
            )?,
        ],
        kink: std::cell::Cell::new(determinant.abs() < 1e-12),
        work: std::cell::Cell::new(0),
        steps: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(0),
        election_ties: std::cell::Cell::new([false; 32]),
        left_direction: std::cell::Cell::new(false),
        covariance_knot: std::cell::Cell::new(false),
        recovery_base: c.spec.spec.default_terms.recovery_rate,
        supported_credit: c.spec.spec.credit_support.secured
            || c.spec.spec.credit_support.guarantor.is_some(),
        homogeneous: (config.choice == AhDualConversionChoice::AOnly
            || (config
                .h_conversion_terms
                .iter()
                .all(|t| t.fixed_domestic_cash_per_unit == 0.0)
                && config.h_corporate_actions.is_empty()))
            && c.spec.spec.coupons.is_empty()
            && (c.spec.spec.corporate_actions.is_empty()
                || config.choice == AhDualConversionChoice::HOnly
                    && !c
                        .spec
                        .spec
                        .corporate_actions
                        .iter()
                        .any(|a| matches!(a, CorporateAction::PartialRedemption { .. })))
            && c.spec.spec.issuer_calls.is_empty()
            && c.spec.spec.holder_puts.is_empty()
            && c.spec.spec.resets.is_empty()
            && (config.choice == AhDualConversionChoice::HOnly
                || c.state.conversion_ratio.fract() == 0.0)
            && !m.dividends.iter().any(|d| {
                d.amount != 0.0
                    && d.date > m.valuation_date
                    && d.date
                        <= [config.a_schedule, config.h_schedule]
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| match config.choice {
                                AhDualConversionChoice::AOnly => *i == 0,
                                AhDualConversionChoice::HOnly => *i == 1,
                                _ => true,
                            })
                            .flat_map(|(_, s)| &s.dates)
                            .map(|r| r.share_delivery_date)
                            .max()
                            .unwrap_or(c.spec.spec.maturity_date)
            })
            && c.spec.spec.conversion.window_start >= c.spec.spec.maturity_date
            && c.spec.spec.conversion.mandatory_conversion_date == Some(c.spec.spec.maturity_date),
        bases: std::cell::RefCell::new(std::collections::BTreeMap::new()),
    };
    hybrid_report(c, m, &context, config.a_delivery, clauses)
}

/// Prepared n/C/E bases, shared with AMC; never rolls back a live bond per path.
pub(crate) struct PendingBasisBridge {
    pub(crate) work: usize,
    spots: Vec<f64>,
    basis: DeliveryBasis,
    deterministic: Option<DeterministicPendingBridge>,
}
struct DeterministicPendingBridge {
    market: ConvertibleMarketSnapshot,
    law: JumpLaw,
    policy: ConversionDeliveryPolicy,
    actions: std::collections::BTreeMap<Date, Vec<CorporateAction>>,
    election: Date,
    settlement: Date,
    default: Option<Date>,
}
impl DeterministicPendingBridge {
    fn share(&self, spot: f64) -> Result<(JumpJet, JumpJet), CbPricingError> {
        let start = (self.election - self.market.valuation_date) as f64 / 365.0;
        let end = (self.settlement - self.market.valuation_date) as f64 / 365.0;
        let mut times = vec![start, end];
        times.extend(
            self.market
                .curve_knot_times(end)
                .into_iter()
                .filter(|t| *t > start),
        );
        times.extend(
            self.actions
                .keys()
                .map(|d| (*d - self.market.valuation_date) as f64 / 365.0),
        );
        if let Some(d) = self
            .default
            .filter(|d| *d > self.election && *d <= self.settlement)
        {
            times.push((d - self.market.valuation_date) as f64 / 365.0);
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        let mut s = jc(spot);
        s.d[31] = 1.0;
        let mut shares = 1.0;
        let mut discount = jc(1.0);
        let mut share_discount = jc(1.0);
        let mut cash = jc(0.0);
        for w in times.windows(2) {
            let dt = w[1] - w[0];
            let seeds = self.law.event_seeds(&self.market, w[0], w[1]);
            let r = JumpJet {
                val: self.market.instantaneous_rate(w[0], w[1]),
                d: seeds[2],
            };
            let h = JumpJet {
                val: self.market.average_hazard_rate(w[0], w[1]),
                d: seeds[3],
            };
            let q = JumpJet {
                val: self.market.average_borrow_rate(w[0], w[1]),
                d: seeds[5],
            } + self.law.pending_borrow;
            s *= ((r - q + h) * dt).exp();
            discount *= (-(r + h + self.law.liquidity_oas) * dt).exp();
            share_discount *= (-(r
                + h
                + if self.law.include_pending_share_oas {
                    self.law.liquidity_oas
                } else {
                    jc(0.0)
                })
                * dt)
                .exp();
            let date = self
                .market
                .valuation_date
                .add_days((w[1] * 365.0).round() as i32);
            if self.default == Some(date) {
                return Ok((cash, cash));
            }
            for action in self.actions.get(&date).into_iter().flatten() {
                if self.policy.dividend_entitlement == PendingDividendEntitlement::FromElection {
                    let amount = match action {
                        CorporateAction::Dividend {
                            amount_per_share, ..
                        } => *amount_per_share,
                        CorporateAction::EquityDistribution {
                            cash_dividend_per_share,
                            ..
                        } => *cash_dividend_per_share,
                        _ => 0.0,
                    };
                    cash += discount * (shares * amount);
                }
                s = corporate_action_spot(s, action);
                shares *= pending_action_factor(action, &self.policy)?;
            }
        }
        Ok((s * shares * share_discount + cash, cash))
    }
}
impl PendingBasisBridge {
    #[allow(clippy::type_complexity)]
    pub(crate) fn evaluate(
        &self,
        spot: f64,
    ) -> Result<([f64; 4], [[f64; 32]; 4], [f64; 4]), CbPricingError> {
        if !spot.is_finite() || spot < 0.0 || spot > *self.spots.last().unwrap() {
            return Err(invalid(
                "pending bridge query outside prepared physical stock support",
            ));
        }
        let n = self.spots.len();
        let hi = self.spots.partition_point(|s| *s < spot).clamp(1, n - 1);
        let lo = hi - 1;
        let dx = self.spots[hi] - self.spots[lo];
        let w = (spot - self.spots[lo]) / dx;
        let mut values = [0.0; 4];
        let mut derivatives = [[0.0; 32]; 4];
        let mut slopes = [0.0; 4];
        for (k, b) in [
            &self.basis.share,
            &self.basis.share_cash,
            &self.basis.cash,
            &self.basis.recovery,
        ]
        .iter()
        .enumerate()
        {
            let v = b[lo] * (1.0 - w) + b[hi] * w;
            values[k] = v.val;
            derivatives[k] = v.d;
            slopes[k] = (b[hi].val - b[lo].val) / dx;
        }
        if let Some(d) = &self.deterministic {
            let (share, cash) = d.share(spot)?;
            for (k, v) in [share, cash].into_iter().enumerate() {
                values[k] = v.val;
                derivatives[k] = v.d;
                slopes[k] = v.d[31];
                derivatives[k][31] = 0.0;
            }
        }
        Ok((values, derivatives, slopes))
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_pending_basis_bridge(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    cfg: &JumpAfvPideConfig,
    policy: &ConversionDeliveryPolicy,
    spreads: DeliverySpreads,
    directions: &[DeliveryDirection],
    election: Date,
    settlement: Date,
    election_support: (f64, f64),
) -> Result<PendingBasisBridge, CbPricingError> {
    validate_delivery_market(c, m)?;
    validate_delivery_policy(c, policy)?;
    let mut spots = delivery_spots(m, cfg)?;
    if !nonnegative(election_support.0)
        || !nonnegative(election_support.1)
        || election_support.0 > election_support.1
    {
        return Err(invalid("invalid election stock support"));
    }
    let low = if election_support.0 > 0.0 {
        spots[0].min(election_support.0)
    } else {
        spots[0]
    };
    let high = spots[spots.len() - 1].max(election_support.1);
    let n = spots.len();
    for (i, s) in spots.iter_mut().enumerate() {
        *s = (low.ln() + (high.ln() - low.ln()) * i as f64 / (n - 1) as f64).exp();
    }
    spots[n - 1] = high;
    spots.insert(0, 0.0);
    let law = delivery_law(
        CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        },
        m,
        cfg,
        policy,
        directions,
        spreads,
        None,
    )?;
    let basis = delivery_basis_cohort(c, m, cfg, &law, policy, &spots, settlement, &[election])?
        .remove(&election)
        .ok_or_else(|| invalid("missing prepared pending basis"))?;
    let work = law.work_used.get();
    let deterministic = if m.equity_surface.is_some_and(|s| s.flat_volatility == 0.0) {
        Some(DeterministicPendingBridge {
            market: m.clone(),
            law,
            policy: *policy,
            actions: delivery_passive_maps(c, m, election, settlement)?,
            election,
            settlement,
            default: pending_default_date(c)?,
        })
    } else {
        None
    };
    Ok(PendingBasisBridge {
        spots,
        basis,
        work,
        deterministic,
    })
}

fn action_floor_shadow(
    spot: JumpJet,
    action: &CorporateAction,
    positive_side: bool,
) -> (JumpJet, bool) {
    let (offset, divisor) = match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } => (-amount_per_share, 1.0),
        CorporateAction::EquityDistribution {
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            ..
        } if *bonus_share_rate >= 0.0 && *new_share_rate >= 0.0 => (
            new_share_price * new_share_rate - cash_dividend_per_share,
            1.0 + bonus_share_rate + new_share_rate,
        ),
        _ => return (corporate_action_spot(spot, action), false),
    };
    let raw = spot + offset;
    let tie = raw.val.abs() <= 1e-12 * (1.0 + offset.abs()) && raw.d.iter().any(|d| *d != 0.0);
    let mut result = corporate_action_spot(spot, action);
    if tie && positive_side {
        result.d = raw.d.map(|d| d / divisor);
    }
    (result, tie)
}

trait DeliveryTransport {
    fn conversion_enabled(&self) -> bool {
        true
    }
    fn clauses_enabled(&self) -> bool {
        true
    }
    fn chronological_reset_layers(&self) -> bool {
        false
    }
    fn legal_layers(
        &self,
        _c: &ResolvedConvertibleBond,
        _max: usize,
    ) -> Result<Option<LegalLayers>, CbPricingError> {
        Ok(None)
    }
    fn project_history(
        &self,
        _e: &DeliveryEngine<'_>,
        _old: &DeliveryGrid,
        _date: Date,
        _notice: Option<&NoticeClaim>,
    ) -> Result<Option<DeliveryGrid>, CbPricingError> {
        Ok(None)
    }
    fn reverse_exercise_tie(&self, _a: JumpJet, _ab: JumpJet, _b: JumpJet, _bb: JumpJet) -> bool {
        false
    }
    fn dimensions(&self) -> usize;
    fn primary_spot(&self, index: usize) -> f64;
    fn reserve(&self, states: usize, notices: usize) -> Result<(), CbPricingError>;
    fn append_times(&self, valuation: Date, horizon: f64, times: &mut Vec<f64>);
    fn has_election(&self, date: Date) -> bool;
    fn secondary_actions(&self, date: Date) -> Vec<&CorporateAction>;
    fn action_value(
        &self,
        values: &[JumpJet],
        index: usize,
        action: &CorporateAction,
        axis: usize,
    ) -> Result<JumpJet, CbPricingError>;
    fn election(
        &self,
        engine: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError>;
    #[allow(clippy::too_many_arguments)]
    fn transport(
        &self,
        m: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        left: f64,
        right: f64,
        principal: f64,
        pending: Option<usize>,
        share_oas: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError>;
    fn transport_steps(&self) -> usize;
    fn begin_rollback(&self) {
        let _ = charge_pide_work(1, 0);
    }
    #[allow(clippy::too_many_arguments)]
    fn transport_live(
        &self,
        e: &DeliveryEngine<'_>,
        _row: usize,
        v: &[JumpJet],
        b: &[JumpJet],
        left: f64,
        right: f64,
        principal: f64,
        _ratio: f64,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.transport(e.market, v, b, left, right, principal, None, true)
    }
}
impl DeliveryTransport for HybridContext<'_> {
    fn dimensions(&self) -> usize {
        self.dimensions()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        self.coords(i).0
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        self.reserve(s, n)
    }
    fn append_times(&self, valuation: Date, horizon: f64, times: &mut Vec<f64>) {
        times.extend(
            self.election_schedule()
                .dates
                .iter()
                .map(|d| (d.election_date - valuation) as f64 / 365.0)
                .filter(|t| *t >= 0.0 && *t <= horizon),
        );
        times.extend(
            self.foreign()
                .times
                .iter()
                .copied()
                .filter(|t| *t >= 0.0 && *t <= horizon),
        );
        if let HybridKind::Ah(c) = self.kind {
            times.extend(
                c.h_carry_curve
                    .times
                    .iter()
                    .copied()
                    .filter(|t| *t >= 0.0 && *t <= horizon),
            );
            times.extend(
                c.h_corporate_actions
                    .iter()
                    .map(|a| (a.date() - valuation) as f64 / 365.0)
                    .filter(|t| *t > 0.0 && *t <= horizon),
            );
            times.extend(
                c.h_conversion_terms
                    .iter()
                    .map(|a| (a.effective_date - valuation) as f64 / 365.0)
                    .filter(|t| *t > 0.0 && *t <= horizon),
            );
        }
    }
    fn has_election(&self, date: Date) -> bool {
        self.has_election(date)
    }
    fn secondary_actions(&self, date: Date) -> Vec<&CorporateAction> {
        let mut actions = match self.kind {
            HybridKind::Ah(c) => c
                .h_corporate_actions
                .iter()
                .filter(|a| a.date() == date)
                .collect::<Vec<_>>(),
            _ => vec![],
        };
        actions.sort_by_key(|a| (crate::resolve::passive_priority(a), a.source_id()));
        actions
    }
    fn action_value(
        &self,
        v: &[JumpJet],
        i: usize,
        a: &CorporateAction,
        axis: usize,
    ) -> Result<JumpJet, CbPricingError> {
        let (s, x) = self.node(i);
        Ok(if axis == 0 {
            self.interp(v, corporate_action_spot(s, a), x)
        } else {
            self.interp(v, s, corporate_action_spot(x, a))
        })
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        d: Date,
        t: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.election(e, d, t)
    }
    fn transport(
        &self,
        m: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        leg: Option<usize>,
        z: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        self.transport(m, v, b, l, r, p, leg, z)
    }
    fn transport_steps(&self) -> usize {
        self.steps.get()
    }
}

#[derive(Clone, Debug)]
pub struct AhRawAfxNumerics {
    // Positive log nodes, excluding explicit zero faces; order A, H, X.
    pub nodes: [usize; 3],
    pub log_half_widths: [f64; 3],
    pub time_steps_per_year: usize,
    pub volatility_caps: [f64; 3],
    pub normal_quadrature_order: usize, // supported: 3, 5, or 7
    pub moment_tolerance: f64,
    pub max_moment_iterations: usize,
    pub max_legal_states: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
    pub future_trigger_mode: crate::state::FutureTriggerMode,
    pub smoothing_width: f64,
    pub validate_refinement: bool,
}

pub struct AhRawAfxDeliveryConfig<'a> {
    pub h_spot_hkd: f64,
    pub h_volatility: f64,
    pub h_carry_curve: &'a crate::market::CurveSnapshot,
    pub hkd_discount_curve: &'a DiscountCurve<f64>,
    pub fx_spot_cny_per_hkd: f64,
    pub fx_volatility: f64,
    pub correlations: [[f64; 3]; 3], // raw A, raw H, FX
    pub h_conversion_terms: &'a [ResolvedHConversionTerms],
    pub h_corporate_actions: &'a [CorporateAction], // cash in HKD
    pub choice: AhDualConversionChoice,
    pub h_fx_settlement: DeliveryFxSettlement,
    pub a_schedule: &'a ResolvedHybridDeliverySchedule,
    pub h_schedule: &'a ResolvedHybridDeliverySchedule,
    pub a_delivery: &'a ConversionDeliveryPolicy,
    pub h_delivery: &'a ConversionDeliveryPolicy,
    pub spreads: DeliverySpreads,
    pub h_delivery_borrow: f64,
    pub numerics: &'a AhRawAfxNumerics,
}

#[derive(Clone, Debug)]
pub struct AhRawAfxSensitivity {
    pub parameter: HybridDeliveryRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}

#[derive(Clone, Debug)]
pub struct AhRawAfxDeliveryReport {
    pub valuation: ConvertibleBondReport,
    pub sensitivities: Vec<AhRawAfxSensitivity>,
    pub max_moment_residual: f64,
    pub min_transport_weight: f64,
    pub legal_states: usize,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub peak_working_cells: usize,
    pub refinement_price_change: Option<f64>,
}

impl Default for AhRawAfxNumerics {
    fn default() -> Self {
        Self {
            nodes: [17; 3],
            log_half_widths: [2.0, 2.0, 1.0],
            time_steps_per_year: 64,
            volatility_caps: [0.6; 3],
            normal_quadrature_order: 3,
            moment_tolerance: 1e-12,
            max_moment_iterations: 40,
            max_legal_states: 64,
            max_working_cells: 40_000_000,
            max_transport_work: 2_000_000_000,
            future_trigger_mode: crate::state::FutureTriggerMode::ExactDiscreteState,
            smoothing_width: 0.0,
            validate_refinement: false,
        }
    }
}

fn small_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, CbPricingError> {
    let n = b.len();
    for j in 0..n {
        let p = (j..n)
            .max_by(|&i, &k| a[i][j].abs().total_cmp(&a[k][j].abs()))
            .unwrap();
        if !a[p][j].is_finite() || a[p][j].abs() < 1e-15 {
            return Err(CbPricingError::Solver("singular fixed moment chart".into()));
        }
        a.swap(j, p);
        b.swap(j, p);
        for i in j + 1..n {
            let w = a[i][j] / a[j][j];
            for k in j + 1..n {
                a[i][k] -= w * a[j][k];
            }
            b[i] -= w * b[j];
        }
    }
    for j in (0..n).rev() {
        for k in j + 1..n {
            b[j] -= a[j][k] * b[k];
        }
        b[j] /= a[j][j];
    }
    Ok(b)
}

/// Fixed physical-order Cholesky; skipped zero pivots define a principal
/// fixed-rank chart. Reconstruction checks also police every tangent direction.
fn raw_covariance_factor(
    c: [[JumpJet; 3]; 3],
) -> Result<(Vec<[JumpJet; 3]>, [bool; 32]), CbPricingError> {
    if c.iter()
        .flatten()
        .any(|x| !x.val.is_finite() || x.d.iter().any(|d| !d.is_finite()))
    {
        return Err(invalid("nonfinite raw covariance or tangent"));
    }
    let scale = (0..3)
        .map(|i| c[i][i].val)
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let tol = 128.0 * f64::EPSILON * scale;
    let det = c[0][0].val * (c[1][1].val * c[2][2].val - c[1][2].val * c[2][1].val)
        - c[0][1].val * (c[1][0].val * c[2][2].val - c[1][2].val * c[2][0].val)
        + c[0][2].val * (c[1][0].val * c[2][1].val - c[1][1].val * c[2][0].val);
    let pd = c[0][0].val > 0.0
        && c[0][0].val * c[1][1].val - c[0][1].val * c[1][0].val > 0.0
        && det > 0.0;
    let mut b = Vec::<[JumpJet; 3]>::new();
    for j in 0..3 {
        let pivot = c[j][j] - b.iter().fold(jc(0.0), |s, v| s + v[j] * v[j]);
        if pivot.val < -tol {
            return Err(invalid("raw covariance is not positive semidefinite"));
        }
        if pivot.val <= if pd { 0.0 } else { tol } {
            continue;
        }
        let root = pivot.sqrt();
        let mut v = [jc(0.0); 3];
        for i in 0..3 {
            v[i] = (c[i][j] - b.iter().fold(jc(0.0), |s, v| s + v[i] * v[j])) / root;
        }
        b.push(v);
    }
    let mut unavailable = [false; 32];
    for i in 0..3 {
        for j in 0..3 {
            let reconstructed = b.iter().fold(jc(0.0), |s, v| s + v[i] * v[j]);
            if (reconstructed.val - c[i][j].val).abs() > 8.0 * tol {
                return Err(invalid("raw covariance fixed-rank reconstruction failed"));
            }
            for (k, bad) in unavailable.iter_mut().enumerate() {
                *bad |= (reconstructed.d[k] - c[i][j].d[k]).abs()
                    > 1e-10 * (scale + c[i][j].d[k].abs());
            }
        }
    }
    for v in &mut b {
        for x in v {
            for k in 0..32 {
                if unavailable[k] {
                    x.d[k] = 0.0;
                }
            }
        }
    }
    Ok((b, unavailable))
}
fn normal_rule(order: usize) -> Vec<(f64, f64)> {
    match order {
        3 => vec![
            (-3.0_f64.sqrt(), 1.0 / 6.0),
            (0.0, 2.0 / 3.0),
            (3.0_f64.sqrt(), 1.0 / 6.0),
        ],
        5 => {
            let a = (5.0 - 10.0_f64.sqrt()).sqrt();
            let b = (5.0 + 10.0_f64.sqrt()).sqrt();
            let wa = (7.0 + 2.0 * 10.0_f64.sqrt()) / 60.0;
            let wb = (7.0 - 2.0 * 10.0_f64.sqrt()) / 60.0;
            vec![(-b, wb), (-a, wa), (0.0, 8.0 / 15.0), (a, wa), (b, wb)]
        }
        _ => vec![
            (-3.7504397177257425, 0.0005482688559722178),
            (-2.3667594107345415, 0.030757123967586498),
            (-1.1544053947399682, 0.2401231786050127),
            (0.0, 0.45714285714285713),
            (1.1544053947399682, 0.2401231786050127),
            (2.3667594107345415, 0.030757123967586498),
            (3.7504397177257425, 0.0005482688559722178),
        ],
    }
}
struct RawMomentRow {
    nodes: Vec<([JumpJet; 3], JumpJet)>,
    residual: f64,
    min_weight: f64,
    unavailable: [bool; 32],
}
fn raw_moment_row(
    mu: [JumpJet; 3],
    cov: [[JumpJet; 3]; 3],
    dt: f64,
    n: &AhRawAfxNumerics,
) -> Result<RawMomentRow, CbPricingError> {
    let (factor, unavailable) = raw_covariance_factor(cov)?;
    let rule = normal_rule(n.normal_quadrature_order);
    let count = rule
        .len()
        .checked_pow(factor.len() as u32)
        .filter(|k| *k <= n.max_transport_work)
        .ok_or_else(|| limit("raw normal support budget"))?;
    count
        .checked_mul(33 * 24 + 32)
        .filter(|cells| *cells <= n.max_working_cells)
        .ok_or_else(|| limit("raw support, features and moment tangent storage"))?;
    let means = mu.map(|x| (x * dt).exp());
    let mut targets = [jc(0.0); 9];
    targets[..3].copy_from_slice(&means);
    let mut z = 3;
    for i in 0..3 {
        for j in i..3 {
            targets[z] = means[i] * means[j] * cov[i][j].exp();
            z += 1;
        }
    }
    let mut multipliers = Vec::with_capacity(count);
    let mut q = Vec::with_capacity(count);
    let mut phi = Vec::with_capacity(count);
    for k in 0..count {
        let mut code = k;
        let mut log = std::array::from_fn(|i| mu[i] * dt - cov[i][i] * 0.5);
        let mut mass = 1.0;
        for f in &factor {
            let (z, w) = rule[code % rule.len()];
            code /= rule.len();
            mass *= w;
            for i in 0..3 {
                log[i] += f[i] * z;
            }
        }
        let m = log.map(|x| x.exp());
        let mut features = [jc(0.0); 9];
        features[..3].copy_from_slice(&m);
        let mut z = 3;
        for i in 0..3 {
            for j in i..3 {
                features[z] = m[i] * m[j];
                z += 1;
            }
        }
        multipliers.push(m);
        q.push(mass);
        phi.push(features);
    }
    // A fixed, q-orthonormal affine constraint chart avoids the nearly
    // collinear first/second raw moments on short slabs. Dependent equations
    // are still checked in original financial units after the solve.
    let mut chart = Vec::<[f64; 9]>::new();
    let mut columns = Vec::<Vec<f64>>::new();
    for j in 0..9 {
        let mut coefficients = [0.0; 9];
        coefficients[j] = 1.0;
        let mut column: Vec<_> = phi.iter().map(|p| p[j].val - targets[j].val).collect();
        let original = column
            .iter()
            .zip(&q)
            .map(|(v, w)| v * v * w)
            .sum::<f64>()
            .sqrt();
        for _ in 0..2 {
            for (c, u) in chart.iter().zip(&columns) {
                let dot = column
                    .iter()
                    .zip(u)
                    .zip(&q)
                    .map(|((x, y), w)| x * y * w)
                    .sum::<f64>();
                for k in 0..count {
                    column[k] -= dot * u[k];
                }
                for k in 0..9 {
                    coefficients[k] -= dot * c[k];
                }
            }
        }
        let norm = column
            .iter()
            .zip(&q)
            .map(|(v, w)| v * v * w)
            .sum::<f64>()
            .sqrt();
        if norm > 1e-10 * original.max(1e-8) && chart.len() < count - 1 {
            for x in &mut column {
                *x /= norm;
            }
            for x in &mut coefficients {
                *x /= norm;
            }
            chart.push(coefficients);
            columns.push(column);
        }
    }
    let d = chart.len();
    let features: Vec<Vec<JumpJet>> = phi
        .iter()
        .map(|p| {
            chart
                .iter()
                .map(|c| (0..9).fold(jc(0.0), |s, j| s + (p[j] - targets[j]) * c[j]))
                .collect()
        })
        .collect();
    let evaluate = |lambda: &[f64]| {
        let logits: Vec<_> = features
            .iter()
            .zip(&q)
            .map(|(p, q)| q.ln() + p.iter().zip(lambda).map(|(x, l)| x.val * l).sum::<f64>())
            .collect();
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<_> = logits.iter().map(|x| (x - top).exp()).collect();
        let sum = p.iter().sum::<f64>();
        for x in &mut p {
            *x /= sum;
        }
        let mean: Vec<_> = (0..d)
            .map(|j| {
                p.iter()
                    .zip(&features)
                    .map(|(w, f)| w * f[j].val)
                    .sum::<f64>()
            })
            .collect();
        let hessian: Vec<Vec<_>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| {
                        p.iter()
                            .zip(&features)
                            .map(|(w, f)| w * (f[i].val - mean[i]) * (f[j].val - mean[j]))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        (p, mean, hessian)
    };
    let mut lambda = vec![0.0; d];
    let mut converged = d == 0;
    for _ in 0..n.max_moment_iterations {
        let (_, mean, j) = evaluate(&lambda);
        let norm = mean.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        if norm < 1e-10 {
            converged = true;
            break;
        }
        let step = small_solve(j, mean)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let trial: Vec<_> = lambda
                .iter()
                .zip(&step)
                .map(|(a, s)| a - alpha * s)
                .collect();
            let (_, res, _) = evaluate(&trial);
            if res.iter().fold(0.0_f64, |a, x| a.max(x.abs())) < norm {
                lambda = trial;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let (p, mean, jac) = evaluate(&lambda);
    let mut weights: Vec<_> = p.iter().map(|w| jc(*w)).collect();
    for lane in 0..32 {
        if unavailable[lane] {
            continue;
        }
        let h: Vec<_> = features
            .iter()
            .map(|f| {
                f.iter()
                    .zip(&lambda)
                    .map(|(v, l)| l * v.d[lane])
                    .sum::<f64>()
            })
            .collect();
        let eh = p.iter().zip(&h).map(|(w, h)| w * h).sum::<f64>();
        // J dλ = dm - E[dφ] - Cov(φ, λ·dφ); here ψ=chart(φ-m).
        let rhs: Vec<_> = (0..d)
            .map(|i| {
                -p.iter()
                    .zip(&features)
                    .zip(&h)
                    .map(|((w, f), h)| w * (f[i].d[lane] + (f[i].val - mean[i]) * (h - eh)))
                    .sum::<f64>()
            })
            .collect();
        let dl = if d == 0 {
            vec![]
        } else {
            small_solve(jac.clone(), rhs)?
        };
        let dlmean = mean.iter().zip(&dl).map(|(a, b)| a * b).sum::<f64>();
        for k in 0..count {
            weights[k].d[lane] = p[k]
                * (h[k] - eh
                    + features[k]
                        .iter()
                        .zip(&dl)
                        .map(|(f, d)| f.val * d)
                        .sum::<f64>()
                    - dlmean);
        }
    }
    let mut residual = 0.0_f64;
    for j in 0..9 {
        let actual = weights
            .iter()
            .zip(&phi)
            .fold(jc(0.0), |s, (w, f)| s + *w * f[j]);
        residual = residual.max((actual.val - targets[j].val).abs());
        if (actual.val - targets[j].val).abs() > n.moment_tolerance * (1.0 + targets[j].val.abs()) {
            return Err(CbPricingError::Solver(
                "infeasible finite positive moment support".into(),
            ));
        }
        for lane in 0..32 {
            if !unavailable[lane]
                && (actual.d[lane] - targets[j].d[lane]).abs()
                    > 1e-7 * (1.0 + targets[j].d[lane].abs())
            {
                return Err(CbPricingError::Solver(
                    "moving-support moment tangent residual".into(),
                ));
            }
        }
    }
    if !converged && d > 0 {
        return Err(CbPricingError::Solver(
            "entropic moment Newton iterations exhausted".into(),
        ));
    }
    let min_weight = p.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(RawMomentRow {
        nodes: multipliers.into_iter().zip(weights).collect(),
        residual,
        min_weight,
        unavailable,
    })
}

struct RawAfxContext<'a> {
    config: &'a AhRawAfxDeliveryConfig<'a>,
    risk: &'a [HybridDeliveryRiskParameter],
    axes: [Vec<f64>; 3],
    roots: [f64; 3],
    recovery: f64,
    supported: bool,
    steps: std::cell::Cell<usize>,
    work: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
    residual: std::cell::Cell<f64>,
    min_weight: std::cell::Cell<f64>,
    unavailable: std::cell::Cell<[bool; 32]>,
    knot: std::cell::Cell<bool>,
    left: std::cell::Cell<bool>,
    bases: std::cell::RefCell<std::collections::BTreeMap<(Date, usize), HybridPendingBasis>>,
}
impl RawAfxContext<'_> {
    fn seed(&self, x: f64, p: HybridDeliveryRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|j| f64::from(self.risk.get(j) == Some(&p))),
        }
    }
    fn axis_node(&self, axis: usize, i: usize) -> JumpJet {
        let p = [
            HybridDeliveryRiskParameter::PrimarySpot,
            HybridDeliveryRiskParameter::HSpot,
            HybridDeliveryRiskParameter::FxSpot,
        ][axis];
        self.seed(self.roots[axis], p) * (self.axes[axis][i] / self.roots[axis])
    }
    fn node(&self, i: usize) -> [JumpJet; 3] {
        let nx = self.axes[2].len();
        let nh = self.axes[1].len();
        [
            self.axis_node(0, i / (nh * nx)),
            self.axis_node(1, i / nx % nh),
            self.axis_node(2, i % nx),
        ]
    }
    fn at(&self, v: &[JumpJet], i: [usize; 3]) -> JumpJet {
        v[(i[0] * self.axes[1].len() + i[1]) * self.axes[2].len() + i[2]]
    }
    fn interpolation(&self, v: &[JumpJet], x: [JumpJet; 3], lo: [usize; 3]) -> JumpJet {
        let w: [JumpJet; 3] = std::array::from_fn(|a| {
            (x[a] - self.axis_node(a, lo[a]))
                / (self.axis_node(a, lo[a] + 1) - self.axis_node(a, lo[a]))
        });
        let mut out = jc(0.0);
        for mask in 0..8 {
            let mut indices = lo;
            let mut weight = jc(1.0);
            for a in 0..3 {
                if mask & (1 << a) != 0 {
                    indices[a] += 1;
                    weight *= w[a];
                } else {
                    weight *= jc(1.0) - w[a];
                }
            }
            out += self.at(v, indices) * weight;
        }
        out
    }
    fn interp(&self, v: &[JumpJet], x: [JumpJet; 3]) -> Result<JumpJet, CbPricingError> {
        if x.iter().any(|x| !x.val.is_finite())
            || x[0].val < 0.0
            || x[1].val < 0.0
            || x[2].val <= 0.0
        {
            return Err(invalid("raw physical interpolation domain"));
        }
        let lo = std::array::from_fn(|a| {
            self.axes[a]
                .partition_point(|s| *s < x[a].val)
                .clamp(1, self.axes[a].len() - 1)
                - 1
        });
        let mut out = self.interpolation(v, x, lo);
        // The outermost cell defines a physical affine/bilinear continuation.
        // Check its extension is nonnegative; never clamp a failed tail.
        if out.val < -1e-10 || !out.val.is_finite() {
            return Err(invalid(
                "raw affine upper/lower FX continuation is outside its nonnegative domain",
            ));
        }
        for lane in 0..self.risk.len() {
            let mut directional = lo;
            for a in 0..3 {
                if let Ok(k) = self.axes[a].binary_search_by(|s| s.total_cmp(&x[a].val)) {
                    let speed = x[a].d[lane] - self.axis_node(a, k).d[lane];
                    if speed != 0.0 && k > 0 && k + 1 < self.axes[a].len() {
                        self.knot.set(true);
                        directional[a] = if (speed > 0.0) != self.left.get() {
                            k
                        } else {
                            k - 1
                        };
                    }
                }
            }
            if directional != lo {
                out.d[lane] = self.interpolation(v, x, directional).d[lane];
            }
        }
        Ok(out)
    }
    fn schedule(&self, leg: usize) -> &ResolvedHybridDeliverySchedule {
        if leg == 0 {
            self.config.a_schedule
        } else {
            self.config.h_schedule
        }
    }
    fn policy(&self, leg: usize) -> &ConversionDeliveryPolicy {
        if leg == 0 {
            self.config.a_delivery
        } else {
            self.config.h_delivery
        }
    }
    fn fx(&self, node: [JumpJet; 3], leg: usize, pending: bool) -> JumpJet {
        if leg == 0 {
            return jc(1.0);
        }
        match self.config.h_fx_settlement {
            DeliveryFxSettlement::DeliveryDateFx => node[2],
            DeliveryFxSettlement::ElectionSpotLocked => {
                if pending {
                    jc(1.0)
                } else {
                    node[2]
                }
            }
            DeliveryFxSettlement::ContractualFixed {
                domestic_per_foreign,
            } => jc(domestic_per_foreign),
        }
    }
    #[allow(clippy::type_complexity)]
    fn dynamics(
        &self,
        m: &ConvertibleMarketSnapshot,
        l: f64,
        r: f64,
        leg: Option<usize>,
    ) -> Result<([JumpJet; 3], [[JumpJet; 3]; 3], JumpJet, JumpJet), CbPricingError> {
        use HybridDeliveryRiskParameter::*;
        let c = self.config;
        let dt = r - l;
        let rd = self.seed(m.instantaneous_rate(l, r), DomesticParallelRate);
        let rf = self.seed(
            -(c.hkd_discount_curve.discount_factor(r) / c.hkd_discount_curve.discount_factor(l))
                .ln()
                / dt,
            ForeignParallelRate,
        );
        let h = self.seed(m.average_hazard_rate(l, r), ParallelHazard);
        let mut foreign = m.clone();
        foreign.borrow_curve = Some(c.h_carry_curve.clone());
        let qh = self.seed(foreign.average_borrow_rate(l, r), HCarry);
        let qa = self.seed(m.average_borrow_rate(l, r), PrimaryCarry);
        let sig = [
            self.seed(
                m.equity_surface
                    .ok_or_else(|| invalid("raw primary volatility missing"))?
                    .flat_volatility,
                PrimaryVolatility,
            ),
            self.seed(c.h_volatility, HVolatility),
            self.seed(c.fx_volatility, FxVolatility),
        ];
        let mut covariance = [[jc(0.0); 3]; 3];
        for i in 0..3 {
            for j in i..3 {
                let rho = if i == j {
                    jc(1.0)
                } else {
                    self.seed(
                        c.correlations[i][j],
                        match (i, j) {
                            (0, 1) => AhCorrelation,
                            (0, 2) => AFxCorrelation,
                            _ => HFxCorrelation,
                        },
                    )
                };
                covariance[i][j] = rho * sig[i] * sig[j];
                covariance[j][i] = covariance[i][j];
            }
        }
        let mu = [
            rd - qa + h
                - if leg == Some(0) {
                    self.seed(c.spreads.pending_borrow_shift, PrimaryDeliveryBorrow)
                } else {
                    jc(0.0)
                },
            rf - qh + h
                - covariance[1][2]
                - if leg == Some(1) {
                    self.seed(c.h_delivery_borrow, HDeliveryBorrow)
                } else {
                    jc(0.0)
                },
            rd - rf,
        ];
        Ok((mu, covariance.map(|r| r.map(|c| c * dt)), rd, h))
    }
    fn pending(
        &self,
        e: &DeliveryEngine<'_>,
        date: Date,
        leg: usize,
    ) -> Result<HybridPendingBasis, CbPricingError> {
        if let Some(b) = self.bases.borrow().get(&(date, leg)) {
            return Ok(b.clone());
        }
        e.rollbacks.set(e.rollbacks.get() + 1);
        let end = self
            .schedule(leg)
            .dates
            .iter()
            .find(|r| r.election_date == date)
            .ok_or_else(|| invalid("raw pending election missing"))?
            .share_delivery_date;
        let n = self.dimensions();
        let mut shares: Vec<_> = (0..n)
            .map(|i| {
                let p = self.node(i);
                p[leg] * self.fx(p, leg, true)
            })
            .collect();
        let mut share_cash = vec![jc(0.0); n];
        let mut cash = jc(1.0);
        let mut recovery = jc(0.0);
        let start = (date - e.market.valuation_date) as f64 / 365.0;
        let finish = (end - e.market.valuation_date) as f64 / 365.0;
        let mut times = vec![start, finish];
        self.append_times(e.market.valuation_date, finish, &mut times);
        times.extend(e.market.curve_knot_times(finish));
        let count =
            ((finish - start) * self.config.numerics.time_steps_per_year as f64).ceil() as usize;
        if count > self.config.numerics.max_transport_work {
            return Err(limit("raw pending time budget"));
        }
        for k in 1..count {
            times.push(start + (finish - start) * k as f64 / count as f64);
        }
        let actions = if leg == 0 {
            delivery_passive_maps(e.contract, e.market, date, end)?
        } else {
            let mut maps = std::collections::BTreeMap::<Date, Vec<CorporateAction>>::new();
            for a in self.config.h_corporate_actions {
                if a.date() > date && a.date() <= end {
                    maps.entry(a.date()).or_default().push(a.clone());
                }
            }
            for a in maps.values_mut() {
                a.sort_by_key(|a| {
                    (
                        crate::resolve::passive_priority(a),
                        a.source_id().to_owned(),
                    )
                });
            }
            maps
        };
        times.extend(
            actions
                .keys()
                .map(|d| (*d - e.market.valuation_date) as f64 / 365.0),
        );
        let default = pending_default_date(e.contract)?;
        if let Some(d) = default {
            times.push((d - e.market.valuation_date) as f64 / 365.0);
        }
        times.retain(|t| *t >= start && *t <= finish);
        times.sort_by(f64::total_cmp);
        times.dedup();
        let policy = self.policy(leg);
        let rp = match policy.default_settlement {
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => self.seed(
                r,
                if leg == 0 {
                    HybridDeliveryRiskParameter::PrimaryPendingRecovery
                } else {
                    HybridDeliveryRiskParameter::HPendingRecovery
                },
            ),
            _ => jc(0.0),
        };
        for w in times.windows(2).rev() {
            let d = e
                .market
                .valuation_date
                .add_days((w[1] * 365.0).round() as i32);
            if default == Some(d) {
                shares.fill(jc(0.0));
                share_cash.fill(jc(0.0));
                cash = jc(0.0);
                recovery = rp;
            } else if (d - e.market.valuation_date) as f64 / 365.0 == w[1] {
                for action in actions.get(&d).into_iter().flatten().rev() {
                    let factor = pending_action_factor(action, policy)?;
                    let amount = if policy.dividend_entitlement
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
                    let old = shares.clone();
                    let old_cash = share_cash.clone();
                    for i in 0..n {
                        let mut x = self.node(i);
                        let fx = self.fx(x, leg, true);
                        let (mapped, tie) = action_floor_shadow(x[leg], action, self.left.get());
                        self.knot.set(self.knot.get() || tie);
                        x[leg] = mapped;
                        shares[i] = self.interp(&old, x)? * factor + fx * amount;
                        share_cash[i] = self.interp(&old_cash, x)? * factor + fx * amount;
                    }
                }
            }
            let stock: Vec<_> = shares
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s - *c)
                .collect();
            let (stock, _) = self.transport(
                e.market,
                &stock,
                &vec![jc(0.0); n],
                w[0],
                w[1],
                0.0,
                Some(leg),
                self.config.spreads.include_pending_share_oas,
            )?;
            let (paid, _) = self.transport(
                e.market,
                &share_cash,
                &share_cash,
                w[0],
                w[1],
                0.0,
                Some(leg),
                true,
            )?;
            shares = stock.iter().zip(&paid).map(|(s, c)| *s + *c).collect();
            share_cash = paid;
            let (_, _, r, h) = self.dynamics(e.market, w[0], w[1], Some(leg))?;
            let z = self.seed(
                self.config.spreads.liquidity_oas,
                HybridDeliveryRiskParameter::LiquidityOas,
            );
            let dt = w[1] - w[0];
            let df = (-(r + h + z) * dt).exp();
            cash *= df;
            recovery = df * recovery + h * rp * jet_annuity(r + h + z, dt);
        }
        if leg == 1 && self.config.h_fx_settlement == DeliveryFxSettlement::ElectionSpotLocked {
            for i in 0..n {
                shares[i] *= self.node(i)[2];
                share_cash[i] *= self.node(i)[2];
            }
        }
        let b = HybridPendingBasis {
            shares,
            share_cash,
            cash,
            recovery,
        };
        self.bases.borrow_mut().retain(|(d, _), _| *d == date);
        self.bases.borrow_mut().insert((date, leg), b.clone());
        Ok(b)
    }
}
impl DeliveryTransport for RawAfxContext<'_> {
    fn dimensions(&self) -> usize {
        self.axes.iter().map(Vec::len).product()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        self.node(i)[0].val
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        let cells = self
            .dimensions()
            .checked_mul(33)
            .and_then(|x| x.checked_mul((n + 8) * s * 2 + 20))
            .and_then(|x| {
                self.config
                    .numerics
                    .normal_quadrature_order
                    .checked_pow(3)
                    .and_then(|q| q.checked_mul(33 * 24 + 32))
                    .and_then(|q| x.checked_add(q))
            })
            .filter(|x| *x <= self.config.numerics.max_working_cells)
            .ok_or_else(|| limit("raw A/H/X cells × legal states × actual jet lanes"))?;
        self.peak.set(cells);
        Ok(())
    }
    fn append_times(&self, val: Date, horizon: f64, times: &mut Vec<f64>) {
        let c = self.config;
        times.extend(
            [c.a_schedule, c.h_schedule]
                .into_iter()
                .flat_map(|s| &s.dates)
                .map(|d| (d.election_date - val) as f64 / 365.0)
                .filter(|t| *t >= 0.0 && *t <= horizon),
        );
        times.extend(
            c.h_carry_curve
                .times
                .iter()
                .chain(&c.hkd_discount_curve.times)
                .copied()
                .filter(|t| *t >= 0.0 && *t <= horizon),
        );
        times.extend(
            c.h_corporate_actions
                .iter()
                .map(|a| (a.date() - val) as f64 / 365.0)
                .chain(
                    c.h_conversion_terms
                        .iter()
                        .map(|a| (a.effective_date - val) as f64 / 365.0),
                )
                .filter(|t| *t > 0.0 && *t <= horizon),
        );
    }
    fn has_election(&self, d: Date) -> bool {
        self.schedule(usize::from(
            self.config.choice == AhDualConversionChoice::HOnly,
        ))
        .dates
        .iter()
        .any(|r| r.election_date == d)
    }
    fn secondary_actions(&self, d: Date) -> Vec<&CorporateAction> {
        let mut a: Vec<_> = self
            .config
            .h_corporate_actions
            .iter()
            .filter(|a| a.date() == d)
            .collect();
        a.sort_by_key(|a| (crate::resolve::passive_priority(a), a.source_id()));
        a
    }
    fn action_value(
        &self,
        v: &[JumpJet],
        i: usize,
        a: &CorporateAction,
        axis: usize,
    ) -> Result<JumpJet, CbPricingError> {
        let mut x = self.node(i);
        let original = x[axis];
        x[axis] = corporate_action_spot(x[axis], a);
        if x[axis].val == 0.0 && original.d.iter().any(|d| *d != 0.0) {
            let threshold = corporate_action_spot(jc(original.val + 1e-8), a).val;
            if threshold > 0.0 {
                self.knot.set(true);
                let mut bad = self.unavailable.get();
                for j in 0..32 {
                    bad[j] |= original.d[j] != 0.0;
                }
                self.unavailable.set(bad);
            }
        }
        self.interp(v, x)
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let legs = match self.config.choice {
            AhDualConversionChoice::AOnly => vec![0],
            AhDualConversionChoice::HOnly => vec![1],
            AhDualConversionChoice::BestOfAOrH => vec![0, 1],
        };
        let mut value = vec![jc(0.0); self.dimensions()];
        let mut cash = value.clone();
        for (order, leg) in legs.into_iter().enumerate() {
            let b = self.pending(e, date, leg)?;
            let (n, c) = if leg == 0 {
                crate::resolve::conversion_entitlement(e.contract, date, 1.0, terms.0)?
            } else {
                let t = self
                    .config
                    .h_conversion_terms
                    .iter()
                    .rev()
                    .find(|t| t.effective_date <= date)
                    .ok_or_else(|| invalid("raw H conversion terms missing"))?;
                (t.shares_per_unit, t.fixed_domestic_cash_per_unit)
            };
            for i in 0..value.len() {
                let x = self.node(i);
                let election = x[leg] * self.fx(x, leg, false) * n + c;
                let fixed = b.cash * c + b.recovery * election;
                let v = b.shares[i] * n + fixed;
                let cb = b.share_cash[i] * n + fixed;
                if order == 0 || v.val > value[i].val {
                    value[i] = v;
                    cash[i] = cb;
                } else if v.val == value[i].val && jets_differ(v, value[i]) {
                    let mut bad = self.unavailable.get();
                    for j in 0..32 {
                        bad[j] |= v.d[j] != value[i].d[j];
                    }
                    self.unavailable.set(bad);
                }
            }
        }
        Ok((value, cash))
    }
    fn transport(
        &self,
        m: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        principal: f64,
        leg: Option<usize>,
        share_oas: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let (mu, cov, rd, h) = self.dynamics(m, l, r, leg)?;
        let row = raw_moment_row(mu, cov, r - l, self.config.numerics)?;
        let work = v
            .len()
            .checked_mul(row.nodes.len())
            .and_then(|n| n.checked_mul(33 * 8 * 2))
            .and_then(|n| n.checked_add(self.work.get()))
            .filter(|n| *n <= self.config.numerics.max_transport_work)
            .ok_or_else(|| limit("raw A/H/X transport work"))?;
        self.work.set(work);
        self.steps.set(self.steps.get() + 1);
        self.residual.set(self.residual.get().max(row.residual));
        self.min_weight
            .set(self.min_weight.get().min(row.min_weight));
        let mut unavailable = self.unavailable.get();
        for j in 0..32 {
            unavailable[j] |= row.unavailable[j];
        }
        self.unavailable.set(unavailable);
        let z = if share_oas {
            self.seed(
                self.config.spreads.liquidity_oas,
                HybridDeliveryRiskParameter::LiquidityOas,
            )
        } else {
            jc(0.0)
        };
        let rec = self.seed(
            m.credit_recovery.unwrap_or(self.recovery),
            HybridDeliveryRiskParameter::MarketRecovery,
        );
        let rec = if self.supported {
            jc(0.25) + rec * 0.75
        } else {
            rec
        };
        let df = (-(rd + h + z) * (r - l)).exp();
        let source = h * rec * principal * jet_annuity(rd + h + z, r - l);
        let mut value = vec![jc(0.0); v.len()];
        let mut cash = value.clone();
        for i in 0..v.len() {
            let x = self.node(i);
            for (mult, w) in &row.nodes {
                let target = std::array::from_fn(|j| x[j] * mult[j]);
                value[i] += *w * self.interp(v, target)?;
                cash[i] += *w * self.interp(b, target)?;
            }
            value[i] = value[i] * df + source;
            cash[i] = cash[i] * df + source;
        }
        Ok((value, cash))
    }
    fn transport_steps(&self) -> usize {
        self.steps.get()
    }
}

/// Raw domestic A, foreign H and FX transport on a fixed positive moment chart.
/// Refinement is separate; unavailable directions never represent an exact Jacobian.
pub fn price_ah_raw_afx_delivery_with_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    config: &AhRawAfxDeliveryConfig<'_>,
    clauses: &DeliveryClauseConfig,
    request: &HybridDeliveryTangentRequest<'_>,
) -> Result<AhRawAfxDeliveryReport, CbPricingError> {
    let n = config.numerics;
    validate_delivery_market(c, m)?;
    m.validate_for_pricing()?;
    if n.nodes.iter().any(|n| *n < 3)
        || n.log_half_widths.iter().any(|x| !positive(*x))
        || n.volatility_caps.iter().any(|x| !nonnegative(*x))
        || n.time_steps_per_year == 0
        || !matches!(n.normal_quadrature_order, 3 | 5 | 7)
        || !positive(n.moment_tolerance)
        || n.max_moment_iterations == 0
        || !nonnegative(n.smoothing_width)
        || request.parameters.len() > 32
        || request
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| request.parameters[..i].contains(p))
    {
        return Err(invalid("invalid raw A/H/X numerics/directions"));
    }
    let cells = n.nodes[0]
        .checked_add(1)
        .and_then(|x| n.nodes[1].checked_add(1).and_then(|y| x.checked_mul(y)))
        .and_then(|x| x.checked_mul(n.nodes[2]))
        .and_then(|x| x.checked_mul(33 * 36))
        .filter(|x| *x <= n.max_working_cells)
        .ok_or_else(|| limit("raw physical faces and jet allocation budget"))?;
    if !positive(config.h_spot_hkd)
        || !positive(config.fx_spot_cny_per_hkd)
        || !nonnegative(config.h_volatility)
        || !nonnegative(config.fx_volatility)
        || !config.h_delivery_borrow.is_finite()
        || !config.spreads.liquidity_oas.is_finite()
        || !config.spreads.pending_borrow_shift.is_finite()
        || request
            .parameters
            .contains(&HybridDeliveryRiskParameter::EquityFxCorrelation)
    {
        return Err(invalid("invalid raw A/H/X financial inputs"));
    }
    for (sigma, cap) in [
        m.equity_surface
            .ok_or_else(|| invalid("raw primary volatility missing"))?
            .flat_volatility,
        config.h_volatility,
        config.fx_volatility,
    ]
    .iter()
    .zip(n.volatility_caps)
    {
        if *sigma > cap {
            return Err(invalid("raw volatility exceeds fixed preparation cap"));
        }
    }
    if m.cross_currency.is_some()
        || m.equity_smile.is_some()
        || c.spec.spec.default_terms.equity_loss != 1.0
    {
        return Err(CbPricingError::UnsupportedClause(
            "raw A/H/X requires explicit flat common total-loss dynamics".into(),
        ));
    }
    validate_curve(config.hkd_discount_curve, m.valuation_date)?;
    if config.h_carry_curve.times.len() != config.h_carry_curve.values.len()
        || config.h_carry_curve.times.is_empty()
        || config.h_carry_curve.times.iter().any(|t| !nonnegative(*t))
        || config.h_carry_curve.values.iter().any(|x| !x.is_finite())
        || config.h_carry_curve.times.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid("invalid raw H carry curve"));
    }
    for i in 0..3 {
        for j in 0..3 {
            let x = config.correlations[i][j];
            if !x.is_finite()
                || x.abs() > 1.0
                || (x - config.correlations[j][i]).abs() > 1e-14
                || i == j && x != 1.0
            {
                return Err(invalid("invalid raw correlation matrix"));
            }
        }
    }
    raw_covariance_factor(config.correlations.map(|r| r.map(jc)))?;
    for policy in [config.a_delivery, config.h_delivery] {
        validate_delivery_policy(c, policy)?;
    }
    for (p, policy) in [
        (
            HybridDeliveryRiskParameter::PrimaryPendingRecovery,
            config.a_delivery,
        ),
        (
            HybridDeliveryRiskParameter::HPendingRecovery,
            config.h_delivery,
        ),
    ] {
        if request.parameters.contains(&p)
            && !matches!(
                policy.default_settlement,
                PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
            )
        {
            return Err(invalid(
                "raw pending recovery direction requires cash recovery",
            ));
        }
    }
    if matches!(config.h_fx_settlement,DeliveryFxSettlement::ContractualFixed{domestic_per_foreign} if !positive(domestic_per_foreign))
        || config.h_conversion_terms.is_empty()
        || config.h_conversion_terms[0].effective_date > c.valuation_date
        || config
            .h_conversion_terms
            .windows(2)
            .any(|w| w[0].effective_date >= w[1].effective_date)
        || config.h_conversion_terms.iter().any(|t| {
            !nonnegative(t.shares_per_unit) || !nonnegative(t.fixed_domestic_cash_per_unit)
        })
    {
        return Err(invalid("invalid raw H terms/FX convention"));
    }
    for action in config.h_corporate_actions {
        action.validate()?;
    }
    if config.choice != AhDualConversionChoice::HOnly {
        validate_hybrid_schedule(c, config.a_schedule, clauses)?;
    }
    if config.choice != AhDualConversionChoice::AOnly {
        validate_hybrid_schedule(c, config.h_schedule, clauses)?;
    }
    let roots = [m.spot, config.h_spot_hkd, config.fx_spot_cny_per_hkd];
    let mut axes = [vec![], vec![], vec![]];
    for a in 0..3 {
        axes[a] = (0..n.nodes[a])
            .map(|i| {
                roots[a]
                    * (-n.log_half_widths[a]
                        + 2.0 * n.log_half_widths[a] * i as f64 / (n.nodes[a] - 1) as f64)
                        .exp()
            })
            .collect();
        if axes[a].iter().any(|s| !positive(*s)) {
            return Err(invalid("raw grid overflow"));
        }
        if a < 2 {
            axes[a].insert(0, 0.0);
        }
    }
    let context = RawAfxContext {
        config,
        risk: request.parameters,
        axes,
        roots,
        recovery: c.spec.spec.default_terms.recovery_rate,
        supported: c.spec.spec.credit_support.secured
            || c.spec.spec.credit_support.guarantor.is_some(),
        steps: std::cell::Cell::new(0),
        work: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(cells),
        residual: std::cell::Cell::new(0.0),
        min_weight: std::cell::Cell::new(1.0),
        unavailable: std::cell::Cell::new([false; 32]),
        knot: std::cell::Cell::new(false),
        left: std::cell::Cell::new(false),
        bases: std::cell::RefCell::new(std::collections::BTreeMap::new()),
    };
    let horizon = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
    let steps = (horizon * n.time_steps_per_year as f64).ceil().max(1.0);
    if steps > n.max_transport_work as f64 {
        return Err(limit("raw time/support budget"));
    }
    let cfg = JumpAfvPideConfig {
        afv: AfvPdeConfig {
            spot_nodes: n.nodes[0],
            time_steps: steps as usize,
            max_working_cells: n.max_working_cells,
            log_half_width: n.log_half_widths[0],
            future_trigger_mode: n.future_trigger_mode,
            smoothing_width: n.smoothing_width,
            ..Default::default()
        },
        max_legal_states: n.max_legal_states,
        max_jump_work: n.max_transport_work,
        risk: RiskRequest {
            include_greeks: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let run = || {
        delivery_engine_full(
            c,
            m,
            None,
            &cfg,
            config.a_delivery,
            clauses,
            &[],
            config.spreads,
            None,
            Some(&context),
        )
    };
    let result = run()?;
    let root = [
        context.seed(m.spot, HybridDeliveryRiskParameter::PrimarySpot),
        context.seed(config.h_spot_hkd, HybridDeliveryRiskParameter::HSpot),
        context.seed(
            config.fx_spot_cny_per_hkd,
            HybridDeliveryRiskParameter::FxSpot,
        ),
    ];
    let price = context.interp(&result.value, root)?;
    let cash = context.interp(&result.cash, root)?;
    let mut bad = context.unavailable.get();
    let mut rollbacks = result.rollbacks;
    if context.knot.get() {
        context.left.set(true);
        context.bases.borrow_mut().clear();
        let other = run()?;
        rollbacks += other.rollbacks;
        let lp = context.interp(&other.value, root)?;
        let lc = context.interp(&other.cash, root)?;
        for j in 0..request.parameters.len() {
            bad[j] |= (lp.d[j] - price.d[j]).abs() > 1e-8 * (1.0 + price.d[j].abs())
                || (lc.d[j] - cash.d[j]).abs() > 1e-8 * (1.0 + cash.d[j].abs());
        }
    }
    let mut valuation = price_with_callback(
        c,
        m,
        &CbPricingRequest {
            risk: cfg.risk,
            ..Default::default()
        },
        &|c, _, d| {
            let mut p = delivery_components(c, d, &result);
            p.0 = price.val;
            p.1 = cash.val;
            p.2 = price.val - cash.val;
            p.3.capability.mode = "raw A/H/X positive moment transport".into();
            Ok(p)
        },
    )?;
    let (a, ac) =
        crate::resolve::conversion_entitlement(c, c.valuation_date, 1.0, c.state.conversion_price)?;
    let a = a * m.spot + ac;
    let ht = config
        .h_conversion_terms
        .iter()
        .rev()
        .find(|t| t.effective_date <= c.valuation_date)
        .unwrap();
    let h = ht.shares_per_unit * config.h_spot_hkd * context.fx(root, 1, false).val
        + ht.fixed_domestic_cash_per_unit;
    let parity = match config.choice {
        AhDualConversionChoice::AOnly => a,
        AhDualConversionChoice::HOnly => h,
        AhDualConversionChoice::BestOfAOrH => a.max(h),
    };
    valuation.parity = parity * 100.0 / c.spec.spec.face_per_unit;
    valuation.premium = (price.val - parity) * 100.0 / c.spec.spec.face_per_unit;
    let sensitivities = request
        .parameters
        .iter()
        .enumerate()
        .map(|(j, &parameter)| {
            let boundary = match parameter {
                HybridDeliveryRiskParameter::PrimaryVolatility => {
                    m.equity_surface.unwrap().flat_volatility == 0.0
                }
                HybridDeliveryRiskParameter::HVolatility => config.h_volatility == 0.0,
                HybridDeliveryRiskParameter::FxVolatility => config.fx_volatility == 0.0,
                _ => false,
            };
            let status = if bad[j] {
                DeliveryDerivativeStatus::InterpolationKnot
            } else if result.kink {
                DeliveryDerivativeStatus::ExerciseTie
            } else if boundary {
                DeliveryDerivativeStatus::ParameterBoundary
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            };
            AhRawAfxSensitivity {
                parameter,
                price: (!bad[j] && !boundary).then_some(price.d[j]),
                cash_component: (!bad[j] && !boundary).then_some(cash.d[j]),
                status,
            }
        })
        .collect();
    for (parameter, field) in [
        (
            HybridDeliveryRiskParameter::PrimarySpot,
            &mut valuation.greeks.delta,
        ),
        (
            HybridDeliveryRiskParameter::PrimaryVolatility,
            &mut valuation.greeks.vega,
        ),
        (
            HybridDeliveryRiskParameter::DomesticParallelRate,
            &mut valuation.greeks.rho,
        ),
        (
            HybridDeliveryRiskParameter::ParallelHazard,
            &mut valuation.greeks.cs01,
        ),
    ] {
        if let Some(j) = request
            .parameters
            .iter()
            .position(|p| *p == parameter)
            .filter(|j| !bad[*j])
        {
            *field = price.d[j];
        }
    }
    let refinement_price_change = if n.validate_refinement {
        let mut refined = n.clone();
        for a in &mut refined.nodes {
            *a = a
                .checked_mul(2)
                .and_then(|n| n.checked_sub(1))
                .ok_or_else(|| limit("raw refinement size"))?;
        }
        refined.time_steps_per_year = refined
            .time_steps_per_year
            .checked_mul(2)
            .ok_or_else(|| limit("raw refinement time"))?;
        refined.validate_refinement = false;
        let cfg = AhRawAfxDeliveryConfig {
            numerics: &refined,
            ..*config
        };
        Some(
            price_ah_raw_afx_delivery_with_tangents(
                c,
                m,
                &cfg,
                clauses,
                &HybridDeliveryTangentRequest { parameters: &[] },
            )?
            .valuation
            .model_price
                - price.val,
        )
    } else {
        None
    };
    Ok(AhRawAfxDeliveryReport {
        valuation,
        sensitivities,
        max_moment_residual: context.residual.get(),
        min_transport_weight: context.min_weight.get(),
        legal_states: result.states,
        primal_rollbacks: rollbacks,
        transport_steps: context.steps.get(),
        peak_working_cells: context.peak.get(),
        refinement_price_change,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbNameState {
    BothAlive,
    IssuerDefaulted,
    UnderlyingDefaulted,
    BothDefaulted,
}

#[derive(Clone, Debug)]
pub struct EbMarkedIntensityCurve {
    // Segment k covers (end_times[k-1], end_times[k]], starting at 0.
    // Last segment extrapolates flat. Annual continuous intensities.
    pub end_times: Vec<f64>,
    pub issuer_only: Vec<f64>,
    pub underlying_only: Vec<f64>,
    pub common: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
pub enum EbLiveDefaultSettlement {
    CashFractionOfPrincipal {
        recovery: f64,
    },
    PostDefaultShares {
        fraction_of_conversion_shares: f64,
    },
    GreaterOfCashAndShares {
        cash_recovery: f64,
        fraction_of_conversion_shares: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum EbPendingIssuerDefault {
    CashFractionOfFrozenElectionValue { recovery: f64 },
    // Shares continue to contractual delivery; fixed cash is closed out now.
    SegregatedShares { fixed_cash_recovery: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct EbTwoNameDeliveryPolicy {
    pub issuer_default: EbPendingIssuerDefault,
    pub dividend_entitlement: PendingDividendEntitlement,
    pub adjust_elected_shares_for_corporate_actions: bool,
}

#[derive(Clone, Debug)]
pub struct EbTwoNameJumpModel {
    pub intensities: EbMarkedIntensityCurve,
    // S jumps to (1-loss)*S at issuer-only default; common/underlying default
    // wipe the underlying to zero. No second issuer-only jump after default.
    pub issuer_only_stock_loss: f64,
    pub nondefault_jumps: Option<CcbJumpModel>,
    pub live_default: EbLiveDefaultSettlement,
}

#[derive(Clone, Debug)]
pub struct EbTwoNamePideConfig {
    pub spot_nodes: usize,
    pub log_half_width: f64,
    pub time_steps_per_year: usize,
    pub jump_nodes: usize,
    pub jump_tail_tolerance: f64,
    pub poisson_tail_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_legal_states: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
    pub smoothing_width: f64,
    pub validate_refinement: bool,
}

#[derive(Clone, Copy)]
pub enum EbTwoNameClaim<'a> {
    LiveConvertible,
    FrozenDelivery {
        delivery: &'a ResolvedConversionDelivery,
        state: EbNameState,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTwoNameRiskParameter {
    Spot,
    FlatVolatility,
    ParallelRate,
    Carry,
    IssuerIntensityPillar(usize),
    UnderlyingIntensityPillar(usize),
    CommonIntensityPillar(usize),
    IssuerOnlyStockLoss,
    LiveCashRecovery,
    PendingCashRecovery,
    LiquidityOas,
    PendingBorrow,
    JumpIntensity,
    MertonMean,
    MertonStdDev,
    KouUpProbability,
    KouUpDecay,
    KouDownDecay,
}

pub struct EbTwoNameTangentRequest<'a> {
    pub parameters: &'a [EbTwoNameRiskParameter],
}

#[derive(Clone, Debug)]
pub struct EbTwoNameSensitivity {
    pub parameter: EbTwoNameRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}

#[derive(Clone, Debug)]
pub struct EbTwoNameDeliveryReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub sensitivities: Vec<EbTwoNameSensitivity>,
    pub legal_states: usize,
    pub pending_cohorts: usize,
    pub transport_steps: usize,
    pub max_martingale_residual: f64,
    /// Sum of local primal/tangent Poisson remainder bounds, before legal composition.
    pub uniformization_tail_bound: f64,
    pub peak_working_cells: usize,
    pub refinement_price_change: Option<f64>,
}

impl Default for EbTwoNamePideConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 81,
            log_half_width: 2.0,
            time_steps_per_year: 160,
            jump_nodes: 41,
            jump_tail_tolerance: 1e-9,
            poisson_tail_tolerance: 1e-12,
            max_uniformization_terms: 512,
            max_legal_states: 64,
            max_working_cells: 20_000_000,
            max_transport_work: 500_000_000,
            smoothing_width: 0.0,
            validate_refinement: false,
        }
    }
}
impl EbNameState {
    fn index(self) -> usize {
        match self {
            Self::BothAlive => 0,
            Self::IssuerDefaulted => 1,
            Self::UnderlyingDefaulted => 2,
            Self::BothDefaulted => 3,
        }
    }
}
#[derive(Clone, Copy)]
enum EbComponent {
    Live {
        principal: f64,
        ratio: f64,
        cash: bool,
    },
    Share,
    Cash,
    Recovery,
    Equity,
}
struct EbBasis {
    share: Vec<JumpJet>,
    share_cash: Vec<JumpJet>,
    cash: Vec<JumpJet>,
    recovery: Vec<JumpJet>,
}
struct EbAffineContinuation {
    time: f64,
    edges: [JumpJet; 8],
    coefficients: [JumpJet; 8],
}
struct EbContext<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    model: &'a EbTwoNameJumpModel,
    policy: &'a EbTwoNameDeliveryPolicy,
    spreads: DeliverySpreads,
    numerics: &'a EbTwoNamePideConfig,
    risk: &'a [EbTwoNameRiskParameter],
    pledge: Option<&'a EbPledgeCloseoutTerms>,
    pledge_risk: &'a [EbPledgeRiskParameter],
    // Invocation-local actual-share overrides for the finite collateral ledger.
    collateral_shares: std::cell::Cell<Option<f64>>,
    segregated_fraction: std::cell::Cell<Option<JumpJet>>,
    geometry: Option<&'a EbPanelGeometry>,
    rolling_law: Option<&'a JumpLaw>,
    spots: Vec<f64>,
    coordinates: Vec<JumpJet>,
    left: std::cell::Cell<bool>,
    exercise_ties: std::cell::Cell<[bool; 32]>,
    jumps: Vec<(JumpJet, JumpJet)>,
    jump_rate: JumpJet,
    affine: std::cell::RefCell<std::collections::BTreeMap<(usize, usize), EbAffineContinuation>>,
    work: std::cell::Cell<usize>,
    steps: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
    tail: std::cell::Cell<f64>,
    martingale: std::cell::Cell<f64>,
    kinks: std::cell::Cell<[bool; 32]>,
    cohorts: std::cell::Cell<usize>,
}
impl EbContext<'_> {
    fn seed(&self, x: f64, p: EbTwoNameRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|i| f64::from(self.risk.get(i) == Some(&p))),
        }
    }
    fn pledge_seed(&self, x: f64, p: EbPledgeRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|i| {
                f64::from(
                    i >= self.risk.len()
                        && self.pledge_risk.get(i.wrapping_sub(self.risk.len())) == Some(&p),
                )
            }),
        }
    }
    fn gamma(&self) -> JumpJet {
        if let Some(gamma) = self.segregated_fraction.get() {
            return gamma;
        }
        self.pledge.map_or(jc(1.0), |p| {
            self.pledge_seed(
                p.pending_segregated_fraction,
                EbPledgeRiskParameter::PendingSegregatedFraction,
            )
        })
    }
    fn mark(&self, x: JumpJet) {
        let mut k = self.kinks.get();
        for j in 0..32 {
            k[j] |= x.d[j] != 0.0;
        }
        self.kinks.set(k);
    }
    fn stock(&self, i: usize) -> JumpJet {
        self.coordinates[i]
    }
    fn intensity(&self, t: f64) -> [JumpJet; 3] {
        let c = &self.model.intensities;
        let k = c
            .end_times
            .partition_point(|x| *x < t)
            .min(c.end_times.len() - 1);
        [
            self.seed(
                c.issuer_only[k],
                EbTwoNameRiskParameter::IssuerIntensityPillar(k),
            ),
            self.seed(
                c.underlying_only[k],
                EbTwoNameRiskParameter::UnderlyingIntensityPillar(k),
            ),
            self.seed(
                c.common[k],
                EbTwoNameRiskParameter::CommonIntensityPillar(k),
            ),
        ]
    }
    fn pending_policy(&self) -> ConversionDeliveryPolicy {
        ConversionDeliveryPolicy {
            dividend_entitlement: self.policy.dividend_entitlement,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: self
                .policy
                .adjust_elected_shares_for_corporate_actions,
        }
    }
    fn live_recovery(&self, recovery: f64) -> JumpJet {
        let r = self.seed(recovery, EbTwoNameRiskParameter::LiveCashRecovery);
        if self.rolling_law.is_some() {
            let supported = self.contract.spec.spec.credit_support.secured
                || self.contract.spec.spec.credit_support.guarantor.is_some();
            (if supported { jc(0.25) + r * 0.75 } else { r })
                * crate::resolve::default_cash_recovery_fraction(self.contract)
        } else {
            r
        }
    }
    fn closeout(
        &self,
        stock: JumpJet,
        principal: f64,
        ratio: f64,
        cash_only: bool,
        tail: bool,
    ) -> JumpJet {
        if let Some(p) = self.pledge {
            let EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } =
                self.model.live_default
            else {
                unreachable!()
            };
            let r = self.live_recovery(recovery);
            let coverage = self.pledge_seed(p.live_coverage, EbPledgeRiskParameter::LiveCoverage);
            let haircut = self.pledge_seed(
                p.liquidation_haircut,
                EbPledgeRiskParameter::LiquidationHaircut,
            );
            let shares = self.collateral_shares.get().map_or(coverage * ratio, jc);
            let collateral = (jc(1.0) - haircut) * shares * stock;
            let tie = (collateral.val - principal).abs() <= 1e-12 * (1.0 + principal);
            if tie && r.val < 1.0 {
                self.mark(collateral);
            }
            let capped = if if tie {
                self.left.get()
            } else {
                collateral.val < principal
            } {
                collateral
            } else {
                jc(principal)
            };
            return r * principal + (jc(1.0) - r) * capped;
        }
        let (recovery, fraction, greater) = match self.model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => (recovery, 0.0, false),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => (0.0, fraction_of_conversion_shares, false),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => (cash_recovery, fraction_of_conversion_shares, true),
        };
        let cash = self.live_recovery(recovery) * principal;
        let shares = stock * (ratio * fraction);
        let use_shares = if tail {
            fraction * ratio > 0.0
        } else if greater {
            if cash.val == shares.val && jets_differ(cash, shares) {
                self.mark(cash - shares);
            }
            shares.val > cash.val || (shares.val == cash.val && self.left.get())
        } else {
            fraction > 0.0
        };
        if use_shares {
            if cash_only { jc(0.0) } else { shares }
        } else {
            cash
        }
    }
    /// Bounded affine continuation for default recovery above the finite
    /// stock grid.  If the principal cap lies above `S_max`, the [S_max,
    /// S_cap] segment is affine but the infinite tail is constant principal;
    /// extending the affine slope beyond the cap would violate recovery.
    fn live_default_asymptote(
        &self,
        retention: JumpJet,
        principal: f64,
        ratio: f64,
        cash_only: bool,
    ) -> [JumpJet; 2] {
        if let Some(p) = self.pledge {
            let EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } =
                self.model.live_default
            else {
                unreachable!()
            };
            // Keep the asymptotic continuation on the same seeded parameter
            // chart as the finite-grid closeout.  In particular, a panel
            // loading on coverage or haircut must not disappear only because
            // the path has left the last stock node.
            let coverage = self.pledge_seed(p.live_coverage, EbPledgeRiskParameter::LiveCoverage);
            let haircut = self.pledge_seed(
                p.liquidation_haircut,
                EbPledgeRiskParameter::LiquidationHaircut,
            );
            let shares = self.collateral_shares.get().map_or(coverage * ratio, jc);
            let retained = retention * shares * (jc(1.0) - haircut);
            let recovery = self.live_recovery(recovery);
            let base = recovery * principal;
            if retained.val <= 0.0 {
                return [jc(0.0), base];
            }
            let cap = jc(principal) / retained;
            let top = self.stock(self.spots.len() - 1);
            let up = top - self.stock(self.spots.len() - 2);
            let mut reach = top + up;
            for (x, _) in &self.jumps {
                if (x.val * top.val) > reach.val {
                    reach = *x * top;
                }
            }
            if cap.val <= top.val {
                if (cap.val - top.val).abs() <= 1e-12 * (1.0 + cap.val.abs())
                    && recovery.val < 1.0
                    && (cap - top).d.iter().any(|d| *d != 0.0)
                {
                    self.mark(cap - top);
                }
                return [jc(0.0), jc(principal)];
            }
            if cap.val >= reach.val {
                if (cap.val - reach.val).abs() <= 1e-12 * (1.0 + cap.val.abs())
                    && recovery.val < 1.0
                    && (cap - reach).d.iter().any(|d| *d != 0.0)
                {
                    self.mark(cap - reach);
                }
                return [(jc(1.0) - recovery) * retained * top, base];
            }
            // The upper support crosses the collateral cap.  A bounded secant
            // through the last grid node and the furthest reachable jump/node
            // is the unique affine continuation which remains in [rP, P].
            let r_top = base + (jc(1.0) - recovery) * retained * top;
            let slope = (jc(principal) - r_top) / (reach - top);
            let a = slope * top;
            return [a, r_top - a];
        }
        let (recovery, fraction, greater) = match self.model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => (recovery, 0.0, false),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => (0.0, fraction_of_conversion_shares, false),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => (cash_recovery, fraction_of_conversion_shares, true),
        };
        let slope = retention * (ratio * fraction);
        if slope.val > 0.0 || !greater && fraction > 0.0 {
            [
                if cash_only {
                    jc(0.0)
                } else {
                    slope * self.stock(self.spots.len() - 1)
                },
                jc(0.0),
            ]
        } else {
            [jc(0.0), self.live_recovery(recovery) * principal]
        }
    }
    fn interval(&self, x: JumpJet) -> usize {
        let n = self.spots.len();
        let hi = self.spots.partition_point(|s| *s < x.val).clamp(1, n - 1);
        // A shadow stencil may change only at an exact shared endpoint. Even
        // a locally small tolerance could put the query outside its bracket.
        if x.val == self.spots[hi] {
            let relative = x - self.stock(hi);
            if relative.d.iter().any(|d| d.abs() > 1e-14) {
                self.mark(relative);
                if self.left.get() && hi + 1 < n {
                    return hi + 1;
                }
            }
        }
        hi
    }
    fn action_spot(&self, x: JumpJet, a: &CorporateAction) -> JumpJet {
        let (mapped, tie) = action_floor_shadow(x, a, self.left.get());
        if tie {
            self.mark(x);
        }
        mapped
    }
    #[allow(clippy::type_complexity)]
    fn matrix(
        &self,
        l: f64,
        r: f64,
        component: EbComponent,
        share_oas: bool,
        scale: f64,
    ) -> Result<(Vec<Vec<(usize, JumpJet)>>, JumpJet), CbPricingError> {
        let n = self.spots.len();
        let tail = 4 * n;
        let source = tail + 8;
        let mut rows = vec![vec![]; source + 1];
        let mut rd = self.seed(
            self.market.instantaneous_rate(l, r),
            EbTwoNameRiskParameter::ParallelRate,
        );
        let mut q = self.seed(
            self.market.average_borrow_rate(l, r),
            EbTwoNameRiskParameter::Carry,
        ) + if matches!(component, EbComponent::Live { .. } | EbComponent::Equity) {
            jc(0.0)
        } else {
            self.seed(
                self.spreads.pending_borrow_shift,
                EbTwoNameRiskParameter::PendingBorrow,
            )
        };
        let mut sigma = self.seed(
            self.market.equity_surface.unwrap().flat_volatility,
            EbTwoNameRiskParameter::FlatVolatility,
        );
        let [mut li, le, lc] = self.intensity((l + r) * 0.5);
        if let Some(law) = self.rolling_law {
            let seeds = law.event_seeds(self.market, l, r);
            rd.d = seeds[2];
            sigma.d = seeds[1];
            q.d = std::array::from_fn(|j| {
                seeds[5][j]
                    + if matches!(component, EbComponent::Live { .. } | EbComponent::Equity) {
                        0.0
                    } else {
                        self.seed(
                            self.spreads.pending_borrow_shift,
                            EbTwoNameRiskParameter::PendingBorrow,
                        )
                        .d[j]
                    }
            });
            li = JumpJet {
                val: self.market.average_hazard_rate(l, r),
                d: seeds[3],
            };
        }
        let alpha = jc(1.0)
            - self.seed(
                self.model.issuer_only_stock_loss,
                EbTwoNameRiskParameter::IssuerOnlyStockLoss,
            );
        let kappa = self
            .jumps
            .iter()
            .fold(jc(0.0), |s, (x, p)| s + (*x - 1.0) * *p);
        let recovery = match self.policy.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => recovery,
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fixed_cash_recovery,
        };
        let pending_rec = if let Some(p) = self.pledge {
            if matches!(component, EbComponent::Recovery) {
                (jc(1.0) - self.gamma())
                    * self.pledge_seed(
                        p.pending_unsecured_recovery,
                        EbPledgeRiskParameter::PendingUnsecuredRecovery,
                    )
            } else {
                self.pledge_seed(
                    p.pending_fixed_cash_recovery,
                    EbPledgeRiskParameter::PendingFixedCashRecovery,
                )
            }
        } else {
            self.seed(recovery, EbTwoNameRiskParameter::PendingCashRecovery)
        };
        let unsecured = self.pledge.is_none()
            && !matches!(component, EbComponent::Equity)
            && matches!(
                self.policy.issuer_default,
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { .. }
            );
        let top = self.stock(n - 1);
        // All extrapolation is through these explicit coupled affine tail
        // coordinates (a*Smax,b), never through negative grid weights.
        let interpolate = |state: usize, x: JumpJet| -> Vec<(usize, JumpJet)> {
            if state >= 2 {
                return vec![(state * n, jc(1.0))];
            }
            if x.val > top.val {
                return vec![(tail + 2 * state, x / top), (tail + 2 * state + 1, jc(1.0))];
            }
            let hi = self.interval(x);
            let lo = hi - 1;
            let w = (x - self.stock(lo)) / (self.stock(hi) - self.stock(lo));
            vec![(state * n + lo, jc(1.0) - w), (state * n + hi, w)]
        };
        for state in 0..4 {
            let issuer = state == 0 || state == 2;
            let equity = state < 2;
            let alive_obligation = match component {
                EbComponent::Live { .. } | EbComponent::Cash | EbComponent::Recovery => issuer,
                EbComponent::Share | EbComponent::Equity => issuer || !unsecured,
            };
            if !alive_obligation {
                continue;
            }
            let drift = rd - q
                + if issuer {
                    li * (jc(1.0) - alpha)
                } else {
                    jc(0.0)
                }
                + le
                + lc
                - self.jump_rate * kappa;
            for i in 0..n {
                let row = state * n + i;
                let s = if equity { self.stock(i) } else { jc(0.0) };
                let mut add = |col, rate: JumpJet| {
                    rows[row].push((col, rate));
                };
                if equity && i > 0 {
                    let down = self.stock(i) - self.stock(i - 1);
                    let up = if i + 1 < n {
                        self.stock(i + 1) - self.stock(i)
                    } else {
                        down
                    };
                    let variance = sigma * sigma * (s * s);
                    let diffusion_down = variance / (down * (down + up));
                    let diffusion_up = variance / (up * (down + up));
                    let tie = drift.val.abs() <= 1e-14 && drift.d.iter().any(|d| *d != 0.0);
                    if tie {
                        self.mark(drift);
                    }
                    let upwind = if tie {
                        !self.left.get()
                    } else {
                        drift.val >= 0.0
                    };
                    let positive = if upwind { drift } else { jc(0.0) };
                    let negative = if !upwind { -drift } else { jc(0.0) };
                    let lower = diffusion_down + negative * (s / down);
                    let upper = diffusion_up + positive * (s / up);
                    add(row, -lower - upper - self.jump_rate);
                    add(state * n + i - 1, lower);
                    for (col, w) in interpolate(state, s + up) {
                        add(col, upper * w);
                    }
                    for (x, p) in &self.jumps {
                        for (col, w) in interpolate(state, *x * s) {
                            add(col, self.jump_rate * *p * w);
                        }
                    }
                }
                let mut shock = |rate: JumpJet, dest: usize, post: JumpJet, kills_issuer: bool| {
                    add(row, -rate);
                    if kills_issuer {
                        match component {
                            EbComponent::Live {
                                principal,
                                ratio,
                                cash,
                            } => add(
                                source,
                                rate * self.closeout(post, principal, ratio, cash, false) / scale,
                            ),
                            EbComponent::Recovery if unsecured || self.pledge.is_some() => {
                                add(source, rate * pending_rec / scale)
                            }
                            EbComponent::Cash if !unsecured => {
                                add(source, rate * pending_rec / scale)
                            }
                            EbComponent::Share | EbComponent::Equity if !unsecured => {
                                for (col, w) in interpolate(dest, post) {
                                    add(col, rate * w);
                                }
                            }
                            _ => {}
                        }
                    } else {
                        for (col, w) in interpolate(dest, post) {
                            add(col, rate * w);
                        }
                    }
                };
                if issuer {
                    shock(li, if equity { 1 } else { 3 }, alpha * s, true);
                }
                if equity {
                    shock(le, if issuer { 2 } else { 3 }, jc(0.0), false);
                }
                if issuer || equity {
                    shock(lc, 3, jc(0.0), issuer);
                }
            }
            // Exact name-coupled ODEs for a_s*S+b_s. Diffusion vanishes;
            // the very same discrete jump mean enters drift and jump action.
            for part in 0..2 {
                let row = tail + 2 * state + part;
                let mut add = |col, rate: JumpJet| rows[row].push((col, rate));
                if equity && part == 0 {
                    add(row, drift + self.jump_rate * kappa);
                }
                let mut shock =
                    |rate: JumpJet, dest: usize, retention: JumpJet, kills_issuer: bool| {
                        add(row, -rate);
                        if kills_issuer {
                            match component {
                                EbComponent::Live {
                                    principal,
                                    ratio,
                                    cash,
                                } => {
                                    let coefficients = self
                                        .live_default_asymptote(retention, principal, ratio, cash);
                                    add(source, rate * coefficients[part] / scale);
                                }
                                EbComponent::Recovery
                                    if (unsecured || self.pledge.is_some()) && part == 1 =>
                                {
                                    add(source, rate * pending_rec / scale)
                                }
                                EbComponent::Cash if !unsecured && part == 1 => {
                                    add(source, rate * pending_rec / scale)
                                }
                                EbComponent::Share | EbComponent::Equity if !unsecured => add(
                                    tail + 2 * dest + part,
                                    rate * if part == 0 { retention } else { jc(1.0) },
                                ),
                                _ => {}
                            }
                        } else {
                            add(
                                tail + 2 * dest + part,
                                rate * if part == 0 { retention } else { jc(1.0) },
                            );
                        }
                    };
                if issuer {
                    shock(
                        li,
                        if equity { 1 } else { 3 },
                        if equity { alpha } else { jc(0.0) },
                        true,
                    );
                }
                if equity {
                    shock(le, if issuer { 2 } else { 3 }, jc(0.0), false);
                }
                if issuer || equity {
                    shock(lc, 3, jc(0.0), issuer);
                }
            }
        }
        // Discount is separated. The constant source coordinate grows at rd+z
        // so the discounted augmented exponential integrates immediate closeouts.
        let discount = rd
            + if share_oas {
                self.seed(
                    self.spreads.liquidity_oas,
                    EbTwoNameRiskParameter::LiquidityOas,
                )
            } else {
                jc(0.0)
            };
        rows[source].push((source, discount));
        for row in &mut rows {
            let mut combined = std::collections::BTreeMap::<usize, JumpJet>::new();
            for (j, v) in std::mem::take(row) {
                *combined.entry(j).or_insert(jc(0.0)) += v;
            }
            *row = combined.into_iter().collect();
        }
        Ok((rows, discount))
    }
    fn evolve(
        &self,
        values: &[JumpJet],
        key: (usize, usize),
        l: f64,
        r: f64,
        component: EbComponent,
        share_oas: bool,
    ) -> Result<Vec<JumpJet>, CbPricingError> {
        let n = self.spots.len();
        let mut initial = values.to_vec();
        let top = self.stock(n - 1);
        let edges: [JumpJet; 8] = std::array::from_fn(|i| values[(i / 2) * n + n - 2 + i % 2]);
        let prior = self.affine.borrow();
        if let Some(tail) = prior.get(&key).filter(|tail| {
            tail.time == r
                && tail
                    .edges
                    .iter()
                    .zip(&edges)
                    .all(|(a, b)| a.val == b.val && a.d == b.d)
        }) {
            initial.extend(tail.coefficients);
        } else {
            for state in 0..4 {
                let slope = (values[state * n + n - 1] - values[state * n + n - 2])
                    / (self.stock(n - 1) - self.stock(n - 2));
                initial.push(slope * top);
                initial.push(values[state * n + n - 1] - slope * top);
            }
        }
        drop(prior);
        let scale = initial.iter().map(|v| v.val.abs()).fold(1.0_f64, f64::max)
            + match component {
                EbComponent::Live {
                    principal, ratio, ..
                } => principal + ratio * top.val,
                _ => 1.0,
            };
        initial.push(jc(scale));
        let (rows, discount) = self.matrix(l, r, component, share_oas, scale)?;
        let (stock_operator, _) = self.matrix(l, r, EbComponent::Equity, false, 1.0)?;
        let mut stock = vec![0.0; 4 * n + 9];
        for state in 0..2 {
            stock[state * n..(state + 1) * n].copy_from_slice(&self.spots);
            stock[4 * n + 2 * state] = top.val;
        }
        let carry = self.market.instantaneous_rate(l, r) - self.market.average_borrow_rate(l, r);
        let mut constant = vec![1.0; 4 * n + 9];
        for state in 0..4 {
            constant[4 * n + 2 * state] = 0.0;
        }
        constant[4 * n + 8] = 0.0;
        let mut residual = 0.0_f64;
        for (i, row) in stock_operator.iter().take(4 * n).enumerate() {
            let mut sum = 0.0;
            let mut correction = 0.0;
            for (j, v) in row {
                let x = v.val * stock[*j] - correction;
                let t = sum + x;
                correction = (t - sum) - x;
                sum = t;
            }
            residual = residual.max((sum - carry * stock[i]).abs());
            let mass: f64 = row.iter().map(|(j, v)| v.val * constant[*j]).sum();
            if mass.abs() > 1e-11
                || row
                    .iter()
                    .any(|(j, v)| !v.val.is_finite() || *j != i && v.val < -1e-13)
            {
                return Err(CbPricingError::Solver(
                    "EB positive lifted generator/mass invariant".into(),
                ));
            }
        }
        self.martingale.set(self.martingale.get().max(residual));
        if residual > 1e-10 * (1.0 + top.val) {
            return Err(CbPricingError::Solver(
                "EB lifted stock martingale residual".into(),
            ));
        }
        let mut nu = 1.0_f64;
        for (i, row) in rows.iter().enumerate() {
            let diagonal = row
                .iter()
                .filter(|(j, _)| *j == i)
                .map(|(_, v)| v.val)
                .sum::<f64>();
            nu = nu.max(-diagonal);
        }
        // Freeze a strict local dominance neighborhood, including the discount
        // source coordinate. No derivative of a max/dominating-rate selection.
        nu = self
            .geometry
            .map_or(1.25 * (nu + discount.val.abs() + 1.0), |g| {
                g.uniformization_rate
            });
        let mut p = rows;
        for (i, row) in p.iter_mut().enumerate() {
            for (_, v) in row.iter_mut() {
                *v = *v / nu;
            }
            if let Some((_, d)) = row.iter_mut().find(|(j, _)| *j == i) {
                *d += jc(1.0);
            } else {
                row.push((i, jc(1.0)));
            }
        }
        let norm = p
            .iter()
            .map(|r| r.iter().map(|(_, x)| x.val.abs()).sum::<f64>())
            .fold(1.0_f64, f64::max);
        let dnorm = (0..self.risk.len() + self.pledge_risk.len())
            .map(|j| {
                p.iter()
                    .map(|r| r.iter().map(|(_, x)| x.d[j].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max)
            })
            .fold(0.0_f64, f64::max);
        let pieces = (nu * (r - l) / 8.0).ceil().max(1.0) as usize;
        if pieces > self.numerics.max_transport_work {
            return Err(limit("EB uniformization slab budget"));
        }
        let dt = (r - l) / pieces as f64;
        let mean = nu * dt;
        for _ in 0..pieces {
            let vmax = initial.iter().map(|x| x.val.abs()).fold(0.0_f64, f64::max);
            let dmax = initial
                .iter()
                .flat_map(|x| x.d)
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            let mut term = initial.clone();
            let mut weight = (-mean).exp();
            let mut result: Vec<_> = term.iter().map(|v| *v * weight).collect();
            let mut converged = false;
            let mut norm_power = 1.0;
            for k in 0..self.numerics.max_uniformization_terms {
                let ratio = mean * norm / (k + 2) as f64;
                let next_weight = weight * mean / (k + 1) as f64;
                if ratio < 1.0 {
                    let tail = next_weight * norm_power * norm / (1.0 - ratio);
                    let first = tail * ((k + 1) as f64 + ratio / (1.0 - ratio));
                    let bound = (tail * (vmax + dmax) + first * dnorm * vmax / norm)
                        * (-discount.val * dt).exp();
                    if bound < self.numerics.poisson_tail_tolerance {
                        self.tail.set(self.tail.get() + bound);
                        converged = true;
                        break;
                    }
                }
                let work = p
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>()
                    .checked_mul(33)
                    .and_then(|n| n.checked_add(self.work.get()))
                    .filter(|n| *n <= self.numerics.max_transport_work)
                    .ok_or_else(|| limit("EB uniformization work budget"))?;
                // Count every started slab, including consistency shadows.
                if k == 0 {
                    charge_pide_work(0, 1)?;
                }
                self.work.set(work);
                term = p
                    .iter()
                    .map(|row| row.iter().fold(jc(0.0), |sum, (j, w)| sum + *w * term[*j]))
                    .collect();
                weight = next_weight;
                norm_power *= norm;
                for (i, x) in term.iter().enumerate() {
                    result[i] += *x * weight;
                }
            }
            if !converged {
                return Err(CbPricingError::Solver(
                    "EB primal/tangent Poisson tail tolerance exhausted".into(),
                ));
            }
            let df = (-discount * dt).exp();
            for x in &mut result {
                *x *= df;
            }
            // The source coordinate is exactly constant after deterministic discount.
            *result.last_mut().unwrap() = jc(scale);
            initial = result;
        }
        self.steps.set(self.steps.get() + pieces);
        if initial
            .iter()
            .any(|v| !v.val.is_finite() || v.d.iter().any(|x| !x.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        self.affine.borrow_mut().insert(
            key,
            EbAffineContinuation {
                time: l,
                edges: std::array::from_fn(|i| initial[(i / 2) * n + n - 2 + i % 2]),
                coefficients: std::array::from_fn(|i| initial[4 * n + i]),
            },
        );
        Ok(initial[..4 * n].to_vec())
    }
    fn interpolate(
        &self,
        values: &[JumpJet],
        state: usize,
        s: JumpJet,
    ) -> Result<JumpJet, CbPricingError> {
        let n = self.spots.len();
        let slice = &values[state * n..(state + 1) * n];
        if state >= 2 {
            return Ok(slice[0]);
        }
        let hi = self.interval(s);
        let lo = hi - 1;
        let value = slice[lo]
            + (s - self.stock(lo)) / (self.stock(hi) - self.stock(lo)) * (slice[hi] - slice[lo]);
        if value.val < -1e-9 || !value.val.is_finite() {
            return Err(invalid(
                "EB affine continuation outside positive claim domain",
            ));
        }
        Ok(value)
    }
    fn pending(&self, start: Date, end: Date) -> Result<EbBasis, CbPricingError> {
        self.affine
            .borrow_mut()
            .retain(|(component, _), _| *component < 2);
        self.cohorts.set(self.cohorts.get() + 1);
        let n = self.spots.len();
        let unsecured = self.pledge.is_none()
            && matches!(
                self.policy.issuer_default,
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { .. }
            );
        let mut share: Vec<_> = (0..4 * n)
            .map(|i| {
                if i / n < 2 && (!unsecured || i / n == 0) {
                    self.stock(i % n) * if i / n == 1 { self.gamma() } else { jc(1.0) }
                } else {
                    jc(0.0)
                }
            })
            .collect();
        let mut share_cash = vec![jc(0.0); 4 * n];
        let mut cash: Vec<_> = (0..4 * n)
            .map(|i| jc(f64::from(i / n == 0 || i / n == 2)))
            .collect();
        let mut recovery = share_cash.clone();
        let left = (start - self.market.valuation_date) as f64 / 365.0;
        let right = (end - self.market.valuation_date) as f64 / 365.0;
        let mut times = vec![left, right];
        self.append_times(self.market.valuation_date, right, &mut times);
        times.extend(self.market.curve_knot_times(right));
        let count = ((right - left) * self.numerics.time_steps_per_year as f64)
            .ceil()
            .max(1.0) as usize;
        if count > self.numerics.max_transport_work {
            return Err(limit("EB pending clock budget"));
        }
        for k in 1..count {
            times.push(left + (right - left) * k as f64 / count as f64);
        }
        let dated_default = if self.rolling_law.is_some() {
            pending_default_date(self.contract)?
        } else {
            None
        };
        if let Some(d) = dated_default {
            times.push((d - self.market.valuation_date) as f64 / 365.0);
        }
        let maps = delivery_passive_maps(self.contract, self.market, start, end)?;
        times.extend(
            maps.keys()
                .map(|d| (*d - self.market.valuation_date) as f64 / 365.0),
        );
        times.retain(|t| *t >= left && *t <= right);
        times.sort_by(f64::total_cmp);
        times.dedup();
        for w in times.windows(2).rev() {
            let date = self
                .market
                .valuation_date
                .add_days((w[1] * 365.0).round() as i32);
            if (date - self.market.valuation_date) as f64 / 365.0 == w[1] {
                if dated_default == Some(date) {
                    share.fill(jc(0.0));
                    share_cash.fill(jc(0.0));
                    cash.fill(jc(0.0));
                    let rec = match self.policy.issuer_default {
                        EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                            self.seed(recovery, EbTwoNameRiskParameter::PendingCashRecovery)
                        }
                        _ => jc(0.0),
                    };
                    for (i, r) in recovery.iter_mut().enumerate() {
                        *r = if i / n == 0 || i / n == 2 {
                            rec
                        } else {
                            jc(0.0)
                        };
                    }
                }
                for a in maps.get(&date).into_iter().flatten().rev() {
                    let factor = pending_action_factor(a, &self.pending_policy())?;
                    let amount = if self.policy.dividend_entitlement
                        == PendingDividendEntitlement::FromElection
                    {
                        match a {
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
                    let old = share.clone();
                    let oldcash = share_cash.clone();
                    for i in 0..4 * n {
                        let state = i / n;
                        let x = if state < 2 {
                            self.action_spot(self.stock(i % n), a)
                        } else {
                            jc(0.0)
                        };
                        let entitled = if state < 2 && (!unsecured || state == 0) {
                            jc(amount) * if state == 1 { self.gamma() } else { jc(1.0) }
                        } else {
                            jc(0.0)
                        };
                        share[i] = self.interpolate(&old, state, x)? * factor + entitled;
                        share_cash[i] = self.interpolate(&oldcash, state, x)? * factor + entitled;
                    }
                }
            }
            let stock: Vec<_> = share
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s - *c)
                .collect();
            let stock = self.evolve(
                &stock,
                (2, 0),
                w[0],
                w[1],
                EbComponent::Share,
                self.spreads.include_pending_share_oas,
            )?;
            share_cash = self.evolve(&share_cash, (3, 0), w[0], w[1], EbComponent::Share, true)?;
            share = stock
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s + *c)
                .collect();
            cash = self.evolve(&cash, (4, 0), w[0], w[1], EbComponent::Cash, true)?;
            recovery = self.evolve(&recovery, (5, 0), w[0], w[1], EbComponent::Recovery, true)?;
        }
        self.affine
            .borrow_mut()
            .retain(|(component, _), _| *component < 2);
        Ok(EbBasis {
            share,
            share_cash,
            cash,
            recovery,
        })
    }
}
impl DeliveryTransport for EbContext<'_> {
    fn reverse_exercise_tie(&self, a: JumpJet, ab: JumpJet, b: JumpJet, bb: JumpJet) -> bool {
        let mut ties = self.exercise_ties.get();
        for (j, tie) in ties.iter_mut().enumerate() {
            *tie |= (a.d[j] - b.d[j]).abs() > 1e-10 * (1.0 + a.d[j].abs().max(b.d[j].abs()))
                || (ab.d[j] - bb.d[j]).abs() > 1e-10 * (1.0 + ab.d[j].abs().max(bb.d[j].abs()));
        }
        self.exercise_ties.set(ties);
        self.left.get()
    }
    fn dimensions(&self) -> usize {
        4 * self.spots.len()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        if i / self.spots.len() < 2 {
            self.spots[i % self.spots.len()]
        } else {
            0.0
        }
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        let cells = self
            .dimensions()
            .checked_add(9)
            .and_then(|x| x.checked_mul(33))
            .and_then(|x| x.checked_mul((n + 8) * 2 * s + 24))
            .and_then(|x| {
                self.dimensions()
                    .checked_add(9)
                    .and_then(|r| r.checked_mul(self.jumps.len() * 2 + 20))
                    .and_then(|r| r.checked_mul(33 * 2))
                    .and_then(|r| x.checked_add(r))
            })
            .filter(|x| *x <= self.numerics.max_working_cells)
            .ok_or_else(|| limit("EB name/legal state and tangent storage"))?;
        self.peak.set(cells);
        Ok(())
    }
    fn append_times(&self, _: Date, horizon: f64, times: &mut Vec<f64>) {
        if let Some(g) = self.geometry {
            times.extend(
                g.coefficient_times
                    .iter()
                    .copied()
                    .filter(|t| *t <= horizon),
            );
        }

        times.extend(
            self.model
                .intensities
                .end_times
                .iter()
                .copied()
                .filter(|t| *t <= horizon),
        );
    }
    fn has_election(&self, _: Date) -> bool {
        true
    }
    fn secondary_actions(&self, _: Date) -> Vec<&CorporateAction> {
        vec![]
    }
    fn action_value(
        &self,
        v: &[JumpJet],
        i: usize,
        a: &CorporateAction,
        _: usize,
    ) -> Result<JumpJet, CbPricingError> {
        let state = i / self.spots.len();
        self.interpolate(
            v,
            state,
            if state < 2 {
                self.action_spot(self.stock(i % self.spots.len()), a)
            } else {
                jc(0.0)
            },
        )
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let d = resolve_delivery_election(
            e.contract,
            date,
            1.0,
            e.market.spot,
            &self.pending_policy(),
            true,
            Some(terms),
        )?;
        let basis = self.pending(date, d.settlement_date)?;
        let mut value = vec![jc(0.0); self.dimensions()];
        let mut cash = value.clone();
        for i in 0..value.len() {
            let state = i / self.spots.len();
            if state == 0 || state == 2 {
                let spot = if state == 0 {
                    self.stock(i % self.spots.len())
                } else {
                    jc(0.0)
                };
                let election = spot * d.shares + d.fixed_cash;
                let fixed = basis.cash[i] * d.fixed_cash
                    + basis.recovery[i]
                        * if self.pledge.is_some() {
                            election - d.fixed_cash
                        } else {
                            election
                        };
                value[i] = basis.share[i] * d.shares + fixed;
                cash[i] = basis.share_cash[i] * d.shares + fixed;
            }
        }
        Ok((value, cash))
    }
    fn transport(
        &self,
        _: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        _: Option<usize>,
        _: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let ratio = conversion_terms_at(
            self.contract,
            Some(
                self.contract
                    .valuation_date
                    .add_days((l * 365.0).floor() as i32),
            ),
            true,
        )
        .1;
        Ok((
            self.evolve(
                v,
                (0, 0),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: false,
                },
                true,
            )?,
            self.evolve(
                b,
                (1, 0),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: true,
                },
                true,
            )?,
        ))
    }
    fn begin_rollback(&self) {
        let _ = charge_pide_work(1, 0);
        self.affine.borrow_mut().clear();
    }
    fn transport_live(
        &self,
        _: &DeliveryEngine<'_>,
        row: usize,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        ratio: f64,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        Ok((
            self.evolve(
                v,
                (0, row),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: false,
                },
                true,
            )?,
            self.evolve(
                b,
                (1, row),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: true,
                },
                true,
            )?,
        ))
    }
    fn transport_steps(&self) -> usize {
        self.steps.get()
    }
}

/// Explicit two-name marked default law with coupled affine tails and
/// fixed-rate, primal-and-tangent-controlled uniformization.
#[allow(clippy::too_many_arguments)]
pub fn price_eb_two_name_jump_delivery_with_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    Ok(eb_price(
        c,
        m,
        model,
        claim,
        delivery,
        None,
        clauses,
        spreads,
        numerics,
        risk,
        &[],
        None,
    )?
    .pricing)
}

fn eb_parameter_boundary(
    parameter: EbTwoNameRiskParameter,
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    delivery: &EbTwoNameDeliveryPolicy,
) -> bool {
    use EbTwoNameRiskParameter::*;
    match parameter {
        IssuerIntensityPillar(i) => model.intensities.issuer_only[i] == 0.0,
        UnderlyingIntensityPillar(i) => model.intensities.underlying_only[i] == 0.0,
        CommonIntensityPillar(i) => model.intensities.common[i] == 0.0,
        IssuerOnlyStockLoss => {
            model.issuer_only_stock_loss == 0.0 || model.issuer_only_stock_loss == 1.0
        }
        FlatVolatility => market.equity_surface.unwrap().flat_volatility == 0.0,
        JumpIntensity => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Merton { lambda: 0.0, .. } | CcbJumpModel::Kou { lambda: 0.0, .. })
        ),
        MertonStdDev => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Merton { sigma_j: 0.0, .. })
        ),
        KouUpProbability => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Kou {
                p_up: 0.0 | 1.0,
                ..
            })
        ),
        LiveCashRecovery => match model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => {
                recovery == 0.0 || recovery == 1.0
            }
            EbLiveDefaultSettlement::GreaterOfCashAndShares { cash_recovery, .. } => {
                cash_recovery == 0.0 || cash_recovery == 1.0
            }
            _ => false,
        },
        PendingCashRecovery => match delivery.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                recovery == 0.0 || recovery == 1.0
            }
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fixed_cash_recovery == 0.0 || fixed_cash_recovery == 1.0,
        },
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_eb_inputs(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
) -> Result<(ConvertibleMarketSnapshot, bool), CbPricingError> {
    if let Some(p) = pledge {
        p.validate(model, delivery)?;
    }
    if risk.parameters.len() + pledge_risk.len() > 32
        || pledge_risk
            .iter()
            .enumerate()
            .any(|(i, p)| pledge_risk[..i].contains(p))
    {
        return Err(invalid("duplicate or excessive EB tangent lanes"));
    }
    let dead = matches!(
        claim,
        EbTwoNameClaim::FrozenDelivery {
            state: EbNameState::UnderlyingDefaulted | EbNameState::BothDefaulted,
            ..
        }
    );
    if dead && m.spot != 0.0 {
        return Err(invalid("equity-dead EB frozen state requires S=0"));
    }
    let volatility = m
        .equity_surface
        .as_ref()
        .ok_or_else(|| invalid("delivery volatility missing"))?
        .flat_volatility;
    if !nonnegative(volatility) {
        return Err(invalid("invalid delivery volatility"));
    }
    let mut market = m.clone();
    if dead || market.spot == 0.0 {
        market.spot = 1.0;
        if let Some(s) = &mut market.equity_surface {
            s.spot = 1.0;
        }
    }
    market.validate_for_pricing()?;
    if c.spec.spec.venue != m.venue
        || c.spec.spec.currency != m.currency
        || matches!(claim, EbTwoNameClaim::LiveConvertible) && c.valuation_date != m.valuation_date
    {
        return Err(invalid("EB market identity/anchor mismatch"));
    }
    if m.credit_curve.is_some()
        || m.credit_recovery.is_some()
        || c.spec.spec.default_terms.default_date.is_some()
        || c.event_book
            .events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default))
        || c.spec.spec.credit_support.secured
        || c.spec.spec.credit_support.guarantor.is_some()
        || m.cross_currency.is_some()
        || m.equity_smile.is_some()
    {
        return Err(CbPricingError::UnsupportedClause("EB explicit marked law excludes legacy credit/recovery/default/support/FX/smile inputs".into()));
    }
    let curves = &model.intensities;
    let len = curves.end_times.len();
    if len == 0
        || [
            curves.issuer_only.len(),
            curves.underlying_only.len(),
            curves.common.len(),
        ]
        .iter()
        .any(|n| *n != len)
        || curves.end_times.iter().any(|t| !positive(*t))
        || curves.end_times.windows(2).any(|w| w[0] >= w[1])
        || curves
            .issuer_only
            .iter()
            .chain(&curves.underlying_only)
            .chain(&curves.common)
            .any(|x| !nonnegative(*x))
    {
        return Err(invalid("invalid EB marked intensity curve"));
    }
    let fraction = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
    if !fraction(model.issuer_only_stock_loss)
        || !match model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => fraction(recovery),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => fraction(fraction_of_conversion_shares),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => fraction(cash_recovery) && fraction(fraction_of_conversion_shares),
        }
        || !match delivery.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                fraction(recovery)
            }
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fraction(fixed_cash_recovery),
        }
    {
        return Err(invalid("invalid EB retention/closeout fraction"));
    }
    let n = numerics;
    if n.max_legal_states < 4
        || n.spot_nodes < 3
        || !positive(n.log_half_width)
        || n.time_steps_per_year == 0
        || !positive(n.poisson_tail_tolerance)
        || n.poisson_tail_tolerance >= 1.0
        || n.max_uniformization_terms == 0
        || !nonnegative(n.smoothing_width)
        || !spreads.liquidity_oas.is_finite()
        || !spreads.pending_borrow_shift.is_finite()
        || risk.parameters.len() > 32
        || risk
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| risk.parameters[..i].contains(p))
    {
        return Err(invalid("invalid EB numerical controls/directions"));
    }
    n.spot_nodes
        .checked_add(1)
        .and_then(|x| x.checked_mul(4 * 33 * 48))
        .and_then(|x| {
            n.jump_nodes
                .checked_mul(33 * 6)
                .and_then(|j| x.checked_add(j))
        })
        .filter(|x| *x <= n.max_working_cells)
        .ok_or_else(|| limit("EB preallocation name/tangent bound"))?;
    for p in risk.parameters {
        use EbTwoNameRiskParameter::*;
        match p {
            IssuerIntensityPillar(i) | UnderlyingIntensityPillar(i) | CommonIntensityPillar(i)
                if *i >= len =>
            {
                return Err(invalid("EB intensity direction out of range"));
            }
            LiveCashRecovery
                if matches!(
                    model.live_default,
                    EbLiveDefaultSettlement::PostDefaultShares { .. }
                ) =>
            {
                return Err(invalid("EB live cash recovery is absent"));
            }
            JumpIntensity | MertonMean | MertonStdDev | KouUpProbability | KouUpDecay
            | KouDownDecay
                if model.nondefault_jumps.is_none() =>
            {
                return Err(invalid("EB nondefault jump direction is absent"));
            }
            MertonMean | MertonStdDev
                if !matches!(model.nondefault_jumps, Some(CcbJumpModel::Merton { .. })) =>
            {
                return Err(invalid("EB Merton direction on another jump law"));
            }
            KouUpProbability | KouUpDecay | KouDownDecay
                if !matches!(model.nondefault_jumps, Some(CcbJumpModel::Kou { .. })) =>
            {
                return Err(invalid("EB Kou direction on another jump law"));
            }
            _ => {}
        }
    }
    Ok((market, dead))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eb_price(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
    geometry: Option<&EbPanelGeometry>,
) -> Result<EbPledgedDeliveryReport, CbPricingError> {
    Ok(eb_price_measured(
        c,
        m,
        model,
        claim,
        delivery,
        pledge,
        clauses,
        spreads,
        numerics,
        risk,
        pledge_risk,
        geometry,
    )?
    .0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eb_price_measured(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
    geometry: Option<&EbPanelGeometry>,
) -> Result<(EbPledgedDeliveryReport, usize), CbPricingError> {
    let (market, dead) = validate_eb_inputs(
        c,
        m,
        model,
        claim,
        delivery,
        pledge,
        spreads,
        numerics,
        risk,
        pledge_risk,
    )?;
    let n = numerics;
    let cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        max_legal_states: n.max_legal_states / 4,
        max_jump_work: n.max_transport_work,
        ..Default::default()
    };
    let jump = model.nondefault_jumps.unwrap_or(CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    });
    let mut law = JumpLaw::new(jump, &cfg)?;
    law.geometry = geometry.map(|g| g.jumps.clone());
    let jump_parameters: Vec<_> = risk
        .parameters
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            Some((
                i,
                match p {
                    EbTwoNameRiskParameter::JumpIntensity => JumpRiskParameter::JumpIntensity,
                    EbTwoNameRiskParameter::MertonMean => JumpRiskParameter::MertonMean,
                    EbTwoNameRiskParameter::MertonStdDev => JumpRiskParameter::MertonStdDev,
                    EbTwoNameRiskParameter::KouUpProbability => JumpRiskParameter::KouUpProbability,
                    EbTwoNameRiskParameter::KouUpDecay => JumpRiskParameter::KouUpDecay,
                    EbTwoNameRiskParameter::KouDownDecay => JumpRiskParameter::KouDownDecay,
                    _ => return None,
                },
            ))
        })
        .collect();
    law.prepare_tangents(
        jump,
        &cfg,
        &market,
        &jump_parameters.iter().map(|(_, p)| *p).collect::<Vec<_>>(),
    )?;
    for (x, p) in &mut law.tangent_bins {
        for v in [x, p] {
            let old = v.d;
            v.d = [0.0; 32];
            for (j, (lane, _)) in jump_parameters.iter().enumerate() {
                v.d[*lane] = old[j];
            }
        }
    }
    // Select a fixed integer-width chart whose last two positive nodes lie
    // beyond every admitted terminal/closeout cash-to-share switch and cash
    // action floor. A cash-only finite grid is not an equity tail closure.
    let mut tail_threshold = c.spec.spec.conversion.initial_price.max(f64::MIN_POSITIVE);
    if matches!(claim, EbTwoNameClaim::LiveConvertible) {
        let cash = c
            .event_book
            .events
            .iter()
            .map(|e| match e.kind {
                EventKind::IssuerCall { price, .. } | EventKind::HolderPut { price, .. } => price,
                _ => e.cash_amount,
            })
            .fold(c.spec.spec.face_per_unit, f64::max);
        let mut ratio = c.state.conversion_ratio;
        for &date in &c.event_grid.dates {
            ratio = ratio.min(conversion_terms_at(c, Some(date), true).1);
        }
        if ratio > 0.0 {
            tail_threshold = tail_threshold.max(cash / ratio);
        }
    }
    for a in &c.spec.spec.corporate_actions {
        tail_threshold += match a {
            CorporateAction::Dividend {
                amount_per_share, ..
            } => *amount_per_share,
            CorporateAction::EquityDistribution {
                cash_dividend_per_share,
                ..
            } => *cash_dividend_per_share,
            _ => 0.0,
        };
    }
    tail_threshold += m.dividends.iter().map(|d| d.amount).sum::<f64>();
    let root = JumpJet {
        val: market.spot,
        d: std::array::from_fn(|i| {
            f64::from(risk.parameters.get(i) == Some(&EbTwoNameRiskParameter::Spot) && m.spot > 0.0)
        }),
    };
    let a = jc(n.log_half_width);
    let b = jc(4.0_f64.ln());
    let d = jc((4.0 * tail_threshold).ln()) - root.ln();
    let shift = a.val.max(b.val).max(d.val);
    let width = jc(shift) + ((a - shift).exp() + (b - shift).exp() + (d - shift).exp()).ln();
    let mut coordinates = vec![jc(0.0)];
    coordinates.extend(
        (0..n.spot_nodes)
            .map(|i| root * (width * (-1.0 + 2.0 * i as f64 / (n.spot_nodes - 1) as f64)).exp()),
    );
    if let Some(g) = geometry {
        coordinates = g.spots.iter().map(|s| jc(*s)).collect();
    }
    let spots: Vec<_> = coordinates.iter().map(|s| s.val).collect();
    if spots.iter().any(|x| !x.is_finite()) || spots.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("EB stock grid overflow"));
    }
    let context = EbContext {
        contract: c,
        market: &market,
        model,
        policy: delivery,
        spreads,
        numerics: n,
        risk: risk.parameters,
        pledge,
        pledge_risk,
        collateral_shares: Default::default(),
        segregated_fraction: Default::default(),
        geometry,
        rolling_law: None,
        spots,
        coordinates,
        left: std::cell::Cell::new(false),
        exercise_ties: std::cell::Cell::new([false; 32]),
        jumps: law.tangent_bins,
        jump_rate: JumpJet {
            val: law.lambda,
            d: std::array::from_fn(|i| {
                f64::from(risk.parameters.get(i) == Some(&EbTwoNameRiskParameter::JumpIntensity))
            }),
        },
        affine: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        work: std::cell::Cell::new(0),
        steps: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(0),
        tail: std::cell::Cell::new(0.0),
        martingale: std::cell::Cell::new(0.0),
        kinks: std::cell::Cell::new([false; 32]),
        cohorts: std::cell::Cell::new(0),
    };
    context.reserve(1, 0)?;
    let run = || -> Result<_, CbPricingError> {
        Ok(match claim {
            EbTwoNameClaim::FrozenDelivery { delivery: d, state } => {
                charge_pide_work(1, 0)?;
                if d.election_date > m.valuation_date
                    || d.settlement_date < d.election_date
                    || [d.shares, d.fixed_cash, d.election_value_for_recovery]
                        .iter()
                        .any(|x| !nonnegative(*x))
                {
                    return Err(invalid("invalid frozen EB chronology/entitlement"));
                }
                if d.settlement_date <= m.valuation_date {
                    (jc(0.0), jc(0.0), 4)
                } else {
                    let b = context.pending(m.valuation_date, d.settlement_date)?;
                    let mut shares = d.shares;
                    for (_, actions) in
                        delivery_passive_maps(c, &market, d.election_date, m.valuation_date)?
                    {
                        for action in actions {
                            shares *= pending_action_factor(&action, &context.pending_policy())?;
                        }
                    }
                    let stock = if dead {
                        jc(0.0)
                    } else {
                        context.seed(m.spot, EbTwoNameRiskParameter::Spot)
                    };
                    let s = state.index();
                    let fixed = context.interpolate(&b.cash, s, stock)? * d.fixed_cash
                        + context.interpolate(&b.recovery, s, stock)?
                            * if pledge.is_some() {
                                (d.election_value_for_recovery - d.fixed_cash).max(0.0)
                            } else {
                                d.election_value_for_recovery
                            };
                    (
                        context.interpolate(&b.share, s, stock)? * shares + fixed,
                        context.interpolate(&b.share_cash, s, stock)? * shares + fixed,
                        4,
                    )
                }
            }
            EbTwoNameClaim::LiveConvertible => {
                let horizon = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
                let steps = (horizon * n.time_steps_per_year as f64).ceil().max(1.0);
                if steps > n.max_transport_work as f64 {
                    return Err(limit("EB time budget"));
                }
                let cfg = JumpAfvPideConfig {
                    afv: AfvPdeConfig {
                        spot_nodes: n.spot_nodes,
                        time_steps: steps as usize,
                        log_half_width: n.log_half_width,
                        max_working_cells: n.max_working_cells,
                        smoothing_width: n.smoothing_width,
                        future_trigger_mode: crate::state::FutureTriggerMode::ExactDiscreteState,
                        ..Default::default()
                    },
                    ..cfg
                };
                let policy = context.pending_policy();
                let result = delivery_engine_full(
                    c,
                    &market,
                    None,
                    &cfg,
                    &policy,
                    clauses,
                    &[],
                    spreads,
                    None,
                    Some(&context),
                )?;
                let spot = context.seed(m.spot, EbTwoNameRiskParameter::Spot);
                (
                    context.interpolate(&result.value, 0, spot)?,
                    context.interpolate(&result.cash, 0, spot)?,
                    result.states * 4,
                )
            }
        })
    };
    let (price, cash, states) = run()?;
    let candidates = context.kinks.get();
    let ties = context.exercise_ties.get();
    let mut unavailable = [false; 32];
    if candidates.iter().chain(&ties).any(|v| *v) {
        context.left.set(true);
        context.affine.borrow_mut().clear();
        let (other, other_cash, _) = run()?;
        for j in 0..risk.parameters.len() + pledge_risk.len() {
            let scale = 1.0 + price.val.abs() + price.d[j].abs().max(other.d[j].abs());
            let cash_scale = 1.0 + cash.val.abs() + cash.d[j].abs().max(other_cash.d[j].abs());
            unavailable[j] = (price.d[j] - other.d[j]).abs() > 1e-10 * scale
                || (cash.d[j] - other_cash.d[j]).abs() > 1e-10 * cash_scale;
        }
    }
    if price.val < -1e-9 || cash.val < -1e-9 || cash.val > price.val + 1e-8 {
        return Err(invalid("EB positive total/cash decomposition failed"));
    }
    let sensitivities = risk
        .parameters
        .iter()
        .enumerate()
        .map(|(j, &parameter)| {
            let unavailable = dead && parameter == EbTwoNameRiskParameter::Spot || unavailable[j];
            let boundary = eb_parameter_boundary(parameter, &market, model, delivery);
            let status = if unavailable {
                if ties[j] && !candidates[j] {
                    DeliveryDerivativeStatus::ExerciseTie
                } else {
                    DeliveryDerivativeStatus::InterpolationKnot
                }
            } else if boundary {
                DeliveryDerivativeStatus::ParameterBoundary
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            };
            EbTwoNameSensitivity {
                parameter,
                price: (!unavailable).then_some(price.d[j]),
                cash_component: (!unavailable).then_some(cash.d[j]),
                status,
            }
        })
        .collect();
    let refinement_price_change = if n.validate_refinement {
        let mut refine = n.clone();
        refine.spot_nodes = refine
            .spot_nodes
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| limit("EB refinement space"))?;
        refine.time_steps_per_year = refine
            .time_steps_per_year
            .checked_mul(2)
            .ok_or_else(|| limit("EB refinement time"))?;
        refine.validate_refinement = false;
        Some(
            eb_price(
                c,
                m,
                model,
                claim,
                delivery,
                pledge,
                clauses,
                spreads,
                &refine,
                &EbTwoNameTangentRequest { parameters: &[] },
                &[],
                None,
            )?
            .pricing
            .dirty_value
                - price.val,
        )
    } else {
        None
    };
    let pledge_sensitivities = pledge_risk
        .iter()
        .enumerate()
        .map(|(k, &parameter)| {
            let j = risk.parameters.len() + k;
            EbPledgeSensitivity {
                parameter,
                price: (!unavailable[j]).then_some(price.d[j]),
                cash_component: (!unavailable[j]).then_some(cash.d[j]),
                status: if unavailable[j] {
                    if ties[j] && !candidates[j] {
                        DeliveryDerivativeStatus::ExerciseTie
                    } else {
                        DeliveryDerivativeStatus::InterpolationKnot
                    }
                } else if pledge.is_some_and(|p| match parameter {
                    EbPledgeRiskParameter::LiveCoverage => p.live_coverage == 0.0,
                    EbPledgeRiskParameter::LiquidationHaircut => {
                        p.liquidation_haircut == 0.0 || p.liquidation_haircut == 1.0
                    }
                    EbPledgeRiskParameter::PendingSegregatedFraction => {
                        p.pending_segregated_fraction == 0.0 || p.pending_segregated_fraction == 1.0
                    }
                    EbPledgeRiskParameter::PendingUnsecuredRecovery => {
                        p.pending_unsecured_recovery == 0.0 || p.pending_unsecured_recovery == 1.0
                    }
                    EbPledgeRiskParameter::PendingFixedCashRecovery => {
                        p.pending_fixed_cash_recovery == 0.0 || p.pending_fixed_cash_recovery == 1.0
                    }
                }) {
                    DeliveryDerivativeStatus::ParameterBoundary
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                },
            }
        })
        .collect();
    Ok((
        EbPledgedDeliveryReport {
            pledge_sensitivities,
            pricing: EbTwoNameDeliveryReport {
                dirty_value: price.val,
                cash_component: cash.val,
                sensitivities,
                legal_states: states,
                pending_cohorts: context.cohorts.get(),
                transport_steps: context.steps.get(),
                max_martingale_residual: context.martingale.get(),
                uniformization_tail_bound: context.tail.get(),
                peak_working_cells: context.peak.get(),
                refinement_price_change,
            },
        },
        context.work.get(),
    ))
}

#[cfg(test)]
mod kernel_tests {
    use super::*;
    #[test]
    fn raw_cholesky_and_moving_support_tangents_include_every_moment() {
        let n = AhRawAfxNumerics {
            normal_quadrature_order: 5,
            ..Default::default()
        };
        for rank in 0..=3 {
            let sig = [
                if rank > 0 { 0.2 } else { 0.0 },
                if rank > 1 { 0.2 } else { 0.0 },
                if rank > 2 { 0.2 } else { 0.0 },
            ];
            let cov = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let mut c = jc(if i == j { sig[i] * sig[j] * 0.07 } else { 0.0 });
                    if i == 0 && j == 1 || i == 1 && j == 0 {
                        c.d[0] = sig[i] * sig[j] * 0.07;
                    }
                    c
                })
            });
            let (factor, bad) = raw_covariance_factor(cov).unwrap();
            assert_eq!(factor.len(), rank);
            assert!(!bad[0]);
            let row = raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], cov, 0.07, &n).unwrap();
            assert!(row.residual < 1e-11);
            let mass = row.nodes.iter().fold(jc(0.0), |s, (_, p)| s + *p);
            assert!((mass.val - 1.0).abs() < 1e-12);
            assert!(mass.d[0].abs() < 1e-10);
            if rank == 3 {
                let value = |row: &RawMomentRow| {
                    row.nodes.iter().fold(jc(0.0), |s, (m, p)| {
                        s + *p * (m[0] * m[1] - 1.01).max_val(jc(0.0))
                    })
                };
                let actual = value(&row);
                let h = 1e-5;
                let mut up = cov;
                let mut down = cov;
                up[0][1].val += h * 0.04 * 0.07;
                up[1][0] = up[0][1];
                down[0][1].val -= h * 0.04 * 0.07;
                down[1][0] = down[0][1];
                let fd =
                    (value(&raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], up, 0.07, &n).unwrap())
                        .val
                        - value(
                            &raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], down, 0.07, &n)
                                .unwrap(),
                        )
                        .val)
                        / (2.0 * h);
                assert!((actual.d[0] - fd).abs() < 1e-7, "{} vs {fd}", actual.d[0]);
            }
        }
        let mut covariance = [[jc(0.0); 3]; 3];
        covariance[0][0] = jc(0.04);
        covariance[1][1].d[0] = 1.0;
        assert!(raw_covariance_factor(covariance).unwrap().1[0]);
        covariance[1][1].val = -0.01;
        assert!(raw_covariance_factor(covariance).is_err());
    }
    #[test]
    fn bridge_queries_reject_negative_and_upper_out_of_domain() {
        let b = PendingBasisBridge {
            work: 0,
            spots: vec![0.0, 1.0, 2.0],
            basis: DeliveryBasis {
                share: vec![jc(0.0), jc(1.0), jc(2.0)],
                share_cash: vec![jc(0.0); 3],
                cash: vec![jc(1.0); 3],
                recovery: vec![jc(0.0); 3],
            },
            deterministic: None,
        };
        assert!(b.evaluate(-0.01).is_err());
        assert!(b.evaluate(2.01).is_err());
        assert!(b.evaluate(f64::NAN).is_err());
        assert_eq!(b.evaluate(0.0).unwrap().0[0], 0.0);
    }
}

#[cfg(test)]
pub(crate) mod panel_work_tests {
    use super::*;
    use crate::*;

    #[test]
    fn work_sink_retains_failed_steps_enforces_both_limits_and_restores_scope() {
        let mut work = [0, 0];
        let result: Result<(), CbPricingError> =
            with_pide_work(&mut work, [3, 20], 23, "test work budget", || {
                charge_pide_work(1, 7)?;
                charge_pide_work(1, 5)?;
                Err(invalid("partial row"))
            });
        assert!(matches!(result, Err(CbPricingError::InvalidRequest(_))));
        assert_eq!(work, [2, 12]);
        for (limits, total, next) in [
            ([2, 20], 23, (1, 0)),
            ([3, 12], 23, (0, 1)),
            ([3, 20], 14, (0, 1)),
        ] {
            let result = with_pide_work(&mut work, limits, total, "test work budget", || {
                // Even a root finder swallowing the error cannot discard the budget failure.
                let _ = charge_pide_work(next.0, next.1);
                Ok(())
            });
            assert!(matches!(result, Err(CbPricingError::ResourceLimit(_))));
            assert_eq!(work, [2, 12]);
        }
        assert!(charge_pide_work(usize::MAX, usize::MAX).is_ok());
        with_pide_work(&mut work, [3, 20], 23, "test work budget", || {
            charge_pide_work(1, 8)
        })
        .unwrap();
        assert_eq!(work, [3, 20]);
    }

    pub(crate) fn eb_fixture() -> (
        ResolvedConvertibleBond,
        ConvertibleMarketSnapshot,
        EbTwoNameJumpModel,
        EbTwoNameDeliveryPolicy,
        ResolvedConversionDelivery,
    ) {
        let valuation = Date::from_ymd(2024, 1, 3).unwrap();
        let maturity = valuation.add_days(2);
        let spec = ConvertibleBondSpec {
            schema_version: CbSchemaVersion::default(),
            id: InstrumentId::new("panel-work").unwrap(),
            venue: Venue::Sse,
            currency: Currency::Cny,
            instrument_class: InstrumentClass::PublicOffering,
            credit_support: CreditSupport::default(),
            transfer_restrictions: Default::default(),
            conversion_settlement: ConversionSettlementTerms::default(),
            face_per_unit: 100.0,
            issue_date: valuation.add_days(-1),
            accrual_start_date: None,
            listing_date: valuation,
            maturity_date: maturity,
            coupons: vec![],
            conversion: ConversionTerms {
                exchangeable_dividend_rule: Default::default(),
                window_start: maturity,
                window_end: maturity,
                initial_ratio: 1.0,
                initial_price: 100.0,
                minimum_units: 1.0,
                fractional_cash_in_lieu: true,
                settlement_lag_days: 0,
                accrued_interest: false,
                mandatory_conversion_date: None,
                suspension_windows: vec![],
            },
            issuer_calls: vec![],
            holder_puts: vec![],
            resets: vec![],
            make_whole: None,
            corporate_actions: vec![],
            default_terms: DefaultTerms::default(),
            maturity_redemption_pct: 100.0,
            final_coupon_included_in_redemption: false,
        };
        let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
            id: "panel-work".into(),
            venue: Venue::Sse,
            valid_from: valuation.add_days(-10),
            valid_to: maturity.add_days(10),
            release_date: valuation,
            revision: 1,
            source: "test".into(),
        })
        .unwrap();
        let contract =
            resolve_contract(spec.validate().unwrap(), &calendar, valuation, None).unwrap();
        let market = ConvertibleMarketSnapshot::try_new(
            valuation,
            Venue::Sse,
            Currency::Cny,
            DiscountCurveSnapshot {
                reference_date: valuation,
                times: vec![1.0],
                discounts: vec![(-0.02_f64).exp()],
                extrapolation: CurveExtrapolation::FlatForward,
            },
            None,
            Some(EquityVolSnapshot {
                valuation_date: valuation,
                spot: 80.0,
                flat_volatility: 0.2,
                min_time: 0.0,
                max_time: 1.0,
            }),
            80.0,
            vec![],
            None,
            None,
        )
        .unwrap();
        let model = EbTwoNameJumpModel {
            intensities: EbMarkedIntensityCurve {
                end_times: vec![1.0],
                issuer_only: vec![0.2],
                underlying_only: vec![0.1],
                common: vec![0.05],
            },
            issuer_only_stock_loss: 0.2,
            nondefault_jumps: None,
            live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
        };
        let policy = EbTwoNameDeliveryPolicy {
            issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue {
                recovery: 0.4,
            },
            dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
            adjust_elected_shares_for_corporate_actions: true,
        };
        let delivery = ResolvedConversionDelivery {
            election_date: valuation,
            settlement_date: maturity,
            shares: 1.0,
            fixed_cash: 5.0,
            election_value_for_recovery: 85.0,
        };
        (contract, market, model, policy, delivery)
    }

    #[test]
    fn eb_refinement_and_failed_internal_transport_retain_panel_work() {
        let (contract, market, model, policy, delivery) = eb_fixture();
        let numerics = EbTwoNamePideConfig {
            spot_nodes: 3,
            time_steps_per_year: 8,
            ..Default::default()
        };
        let price = |n: &EbTwoNamePideConfig| {
            price_eb_two_name_jump_delivery_with_tangents(
                &contract,
                &market,
                &model,
                EbTwoNameClaim::FrozenDelivery {
                    delivery: &delivery,
                    state: EbNameState::BothAlive,
                },
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                n,
                &EbTwoNameTangentRequest { parameters: &[] },
            )
        };
        let mut coarse_work = [0, 0];
        let coarse = with_pide_work(
            &mut coarse_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&numerics),
        )
        .unwrap();
        let fine_numerics = EbTwoNamePideConfig {
            spot_nodes: 2 * numerics.spot_nodes - 1,
            time_steps_per_year: 2 * numerics.time_steps_per_year,
            ..numerics.clone()
        };
        let mut fine_work = [0, 0];
        let fine = with_pide_work(
            &mut fine_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&fine_numerics),
        )
        .unwrap();
        assert_eq!(coarse_work[0], 1);
        assert_eq!(fine_work[0], 1);
        assert_eq!(coarse_work[1], coarse.transport_steps as u64);
        assert_eq!(fine_work[1], fine.transport_steps as u64);
        let mut checked = EbTwoNamePideConfig {
            validate_refinement: true,
            ..numerics.clone()
        };
        let mut checked_work = [0, 0];
        let report = with_pide_work(
            &mut checked_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&checked),
        )
        .unwrap();
        assert_eq!(checked_work, [2, coarse_work[1] + fine_work[1]]);
        assert_eq!(report.dirty_value, coarse.dirty_value);
        assert_eq!(
            report.refinement_price_change,
            Some(fine.dirty_value - coarse.dirty_value)
        );

        let (_, coarse_uniformization_work) = eb_price_measured(
            &contract,
            &market,
            &model,
            EbTwoNameClaim::FrozenDelivery {
                delivery: &delivery,
                state: EbNameState::BothAlive,
            },
            &policy,
            None,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &numerics,
            &EbTwoNameTangentRequest { parameters: &[] },
            &[],
            None,
        )
        .unwrap();
        // The coarse solve succeeds; the refinement fails after real transport.
        checked.max_transport_work = coarse_uniformization_work;
        let mut partial = [0, 0];
        assert!(matches!(
            with_pide_work(
                &mut partial,
                [u64::MAX; 2],
                u64::MAX,
                "test work budget",
                || price(&checked)
            ),
            Err(CbPricingError::ResourceLimit(_))
        ));
        assert_eq!(partial[0], 2);
        assert!(partial[1] > coarse_work[1] && partial[1] < checked_work[1]);

        let broken = EbTwoNamePideConfig {
            max_uniformization_terms: 1,
            ..numerics
        };
        let before = partial;
        assert!(matches!(
            with_pide_work(
                &mut partial,
                [u64::MAX; 2],
                u64::MAX,
                "test work budget",
                || price(&broken)
            ),
            Err(CbPricingError::Solver(_))
        ));
        assert_eq!(partial[0], before[0] + 1);
        assert!(partial[1] > before[1]);
        let mut capped = [0, 0];
        assert!(matches!(
            with_pide_work(&mut capped, [1, u64::MAX], u64::MAX, "test work budget", || price(&checked)),
            Err(CbPricingError::ResourceLimit(message)) if message == "test work budget"
        ));
        assert_eq!(capped, coarse_work);

        let collateral = EbRollingCollateralTerms {
            share_levels: &[1.0],
            initial_level: 0,
            observation_dates: &[],
            maintenance_rule: TriggerRule {
                threshold: 0.8,
                window_days: 1,
                required_days: 1,
                direction: TriggerDirection::AtMost,
                missing_policy: MissingObservationPolicy::Skip,
            },
            initial_maintenance_history: None,
            restore_coverage: 1.0,
            liquidation_haircut: 0.1,
            pending_segregated_fraction: 0.2,
            pending_unsecured_recovery: 0.3,
            pending_fixed_cash_recovery: 0.4,
        };
        let panel_numerics = EbRollingPledgePideConfig {
            rolling: CbRollingDeliveryPideConfig {
                pide: JumpAfvPideConfig::default(),
                positive_spot_bounds: (1.0, 200.0),
                volatility_cap: 0.5,
                subgrid: CbRollingSubgrid::CellAverage,
            },
            poisson_tail_tolerance: 1e-8,
            max_uniformization_terms: 16,
            max_collateral_states: 2,
        };
        let loadings = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::CommonIntensityPillar(0),
            )),
            coefficient: 1.0,
        }];
        let rows = [EbRollingPanelRow {
            row_id: "refinement-budget",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &policy,
            collateral: &collateral,
            clauses: &DeliveryClauseConfig::default(),
            future_sessions: &[],
            spreads: DeliverySpreads::default(),
            numerics: &panel_numerics,
            instrument: EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            }),
            quote: DeliveryFitQuote::CashPerPosition {
                target: (-0.25_f64).exp(),
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = EbRollingPanelFitConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                validate_refinement: true,
                bounds: vec![(-0.04, 0.1)],
                ..Default::default()
            },
            transforms: vec![],
            quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
            quote_tolerance: 1e-8,
            inverse_backward_tolerance: 1e-8,
            max_rows: 1,
            max_total_work: 1,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        assert!(matches!(
            calibrate_eb_rolling_pledge_panel_joint(&panel),
            Err(CbPricingError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));
        config.max_total_work = 2;
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(fit.primal_rollbacks, 2);
        assert_eq!(fit.validation_rollbacks, 1);
        assert_eq!(fit.transport_steps, 0);
    }
}
