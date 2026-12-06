use super::*;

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
    pub(super) lambda: f64,
    pub(super) grid_intensity: f64,
    pub(super) bins: Vec<(f64, f64)>,
    pub(super) max_work: usize,
    pub(super) parameters: Vec<JumpRiskParameter>,
    pub(crate) tangent_enabled: std::cell::Cell<bool>,
    pub(super) tangent_bins: Vec<(JumpJet, JumpJet)>,
    pub(crate) rollbacks: std::cell::Cell<usize>,
    pub(super) tangent_output: std::cell::RefCell<Option<JumpGridTangents>>,
    pub(super) topology_kink: std::cell::Cell<bool>,
    pub(super) geometry: Option<PreparedJumpGeometry>,
    pub(super) pending_recovery_lane: Option<usize>,
    pub(super) nonmarket_lanes: [bool; 32],
    pub(super) liquidity_oas: JumpJet,
    pub(super) pending_borrow: JumpJet,
    pub(super) include_pending_share_oas: bool,
    pub(super) separate_pending_recovery: bool,
    pub(super) aggregate_work: bool,
    pub(super) transport_steps: std::cell::Cell<usize>,
    pub(super) work_used: std::cell::Cell<usize>,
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
    pub(super) fn new(
        model: CcbJumpModel,
        cfg: &JumpAfvPideConfig,
    ) -> Result<Self, CbPricingError> {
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
    pub(super) fn identity(&self) -> bool {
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
pub(super) fn validate_diffusion_inputs<T: Real>(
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
pub(super) fn jump_diffusion_row<T: Real>(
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

pub(super) fn annuity(rate: f64, dt: f64) -> f64 {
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

pub(super) fn validate_jump_contract(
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

pub(super) type JumpJet = Jet<32>;
pub(super) fn jc(x: f64) -> JumpJet {
    JumpJet::from_value(x)
}

#[derive(Clone)]
pub(super) struct JumpGridTangents {
    pub(super) values: Vec<f64>,
    pub(super) spots: Vec<f64>,
    pub(super) derivatives: Vec<[f64; 32]>,
    pub(super) cash_derivatives: Vec<[f64; 32]>,
    pub(super) kink: bool,
}

impl JumpLaw {
    pub(crate) fn has_tangents(&self) -> bool {
        self.tangent_enabled.get()
    }

    /// Scatter a compact transport request without inventing market directions.
    pub(super) fn scatter_lanes(&mut self, lanes: &[usize], count: usize) {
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

    pub(super) fn seed(&self, x: f64, parameter: JumpRiskParameter) -> JumpJet {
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

    pub(super) fn prepare_tangents(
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
    pub(super) fn transport_jets_discount(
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

pub(super) fn jet_annuity(rate: JumpJet, dt: f64) -> JumpJet {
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
pub(super) fn stock_reconstruction(spots: &[f64], values: &[f64], mid: usize) -> (f64, f64) {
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
