use super::cross_currency_ah::{
    conversion_cash, domestic_quotes, require_ah_currency, validate_ah_correlations,
};
use super::*;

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
/// Supplied share and cash settlement dates for each authorized election.
/// Optional elections also require an exchange session. The schedule can
/// be empty when no elections remain, even ahead of a final cash payment.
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
    /// Contractual cash in addition to any coupon interest earned on election.
    pub fixed_domestic_cash_per_unit: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhDualConversionChoice {
    AOnly,
    HOnly,
    BestOfAOrH,
}
/// Two-factor delivery for a CNY contract, with H shares quoted in HKD.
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
    support_recovery: f64,
    homogeneous: bool,
    bases: std::cell::RefCell<std::collections::BTreeMap<(Date, usize), HybridPendingBasis>>,
}
#[derive(Clone)]
pub(super) struct HybridPendingBasis {
    pub(super) shares: Vec<JumpJet>,
    pub(super) share_cash: Vec<JumpJet>,
    pub(super) cash: JumpJet,
    pub(super) recovery: JumpJet,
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
        let relative = value / root.val;
        JumpJet {
            val: value,
            d: root.d.map(|d| d * relative),
        }
    }
    fn node(&self, i: usize) -> (JumpJet, JumpJet) {
        (
            self.axis_jet(0, i / self.axes[1].len()),
            self.axis_jet(1, i % self.axes[1].len()),
        )
    }
    fn election_schedule(&self) -> &ResolvedHybridDeliverySchedule {
        self.schedule(usize::from(!self.uses_primary_conversion()))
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
            let target = x * (anchor / s);
            let (lo, hi) = bracket(&self.axes[1], target.val);
            let w = (target - self.axis_jet(1, lo)) / (self.axis_jet(1, hi) - self.axis_jet(1, lo));
            let left = values[row * self.axes[1].len() + lo];
            let right = values[row * self.axes[1].len() + hi];
            let at = left + w * (right - left);
            return values[0] + (at - values[0]) * (s / anchor);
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
                let qh = self.seed(c.h_carry_curve.average_borrow_rate(left, right), HCarry);
                let bh = self.seed(c.h_delivery_borrow, HDeliveryBorrow);
                let covariance = if self.fixed_h() {
                    sigma * sh * self.seed(c.correlations[0][1], AhCorrelation)
                } else {
                    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
                    ql_ad::sum_products(&[
                        (
                            unit,
                            [sigma, sh, self.seed(c.correlations[0][1], AhCorrelation)],
                        ),
                        (
                            unit,
                            [sigma, sx, self.seed(c.correlations[0][2], AFxCorrelation)],
                        ),
                    ])
                };
                let var = if self.fixed_h() {
                    sh * sh
                } else {
                    // Work in variance so the correlation derivative survives
                    // even at exact H / FX cancellation.
                    let gap = sh - sx;
                    gap * gap + (jc(1.) + rhx) * sh * sx * 2.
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
        let mut moves = [[0.0; 3]; 2];
        for k in 0..2 {
            if var[k].val < -1e-12 || var[k].val > self.cfg.axis_volatility_caps[k].powi(2) + 1e-12
            {
                return Err(invalid("hybrid trial leaves prepared variance support"));
            }
            let cap = self.cfg.axis_volatility_caps[k];
            let width = (3.0 * cap * cap * dt).sqrt().max(1e-5);
            let up = width.exp_m1();
            let down = (-width).exp_m1();
            let second = (var[k] * dt).exp_m1();
            p[k][2] = second / (up * (up - down));
            p[k][0] = second / (down * (down - up));
            p[k][1] = jc(1.0) - p[k][0] - p[k][2];
            moves[k] = [down, 0.0, up];
            if p[k].iter().any(|v| v.val < -1e-12 || !v.val.is_finite()) {
                return Err(invalid("hybrid marginal support is not positive"));
            }
        }
        let weights = if cov.val == 0.0 && cov.d.iter().any(|d| *d != 0.0) {
            self.covariance_knot.set(true);
            let mut positive = hybrid_joint_row(p, moves, cov * dt, &self.kink, false)?;
            let negative = hybrid_joint_row(p, moves, cov * dt, &self.kink, true)?;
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
            hybrid_joint_row(p, moves, cov * dt, &self.kink, cov.val < 0.0)?
        };
        let cash_oas = self.seed(self.spreads().liquidity_oas, LiquidityOas);
        let z = if share_oas { cash_oas } else { jc(0.0) };
        let recovery = crate::resolve::effective_recovery_rate_jet(
            self.seed(
                m.credit_recovery.unwrap_or(self.recovery_base),
                MarketRecovery,
            ),
            self.supported_credit,
            self.support_recovery,
        )
        .0;
        let forward = drift.map(|d| (d * dt).exp());
        let discount = (-(rd + h + z) * dt).exp();
        let cash_discount = if share_oas {
            discount
        } else {
            (-(rd + h + cash_oas) * dt).exp()
        };
        let source = h * recovery * principal * jet_annuity(rd + h + z, dt);
        let mut out = vec![jc(0.0); v.len()];
        let mut cash = out.clone();
        for i in 0..v.len() {
            let (s, x) = self.node(i);
            for a in 0..3 {
                for d in 0..3 {
                    let target_s = forward[0] * (s * (1.0 + moves[0][a]));
                    let target_x = forward[1] * (x * (1.0 + moves[1][d]));
                    out[i] += weights[a][d] * self.interp(v, target_s, target_x);
                    cash[i] += weights[a][d] * self.interp(b, target_s, target_x);
                }
            }
            out[i] = discount * out[i] + source;
            cash[i] = cash_discount * cash[i] + source;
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
        let count = ((end - start) * self.cfg.time_steps as f64).ceil().max(1.0) as usize;
        if count > self.cfg.max_transport_work {
            return Err(limit("hybrid pending mesh too large"));
        }
        let mut times =
            crate::afv::uniform_pde_times(start, end, count, 1, self.cfg.max_working_cells)?;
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
            // Share and dividend legs share a transition law. Only the cash
            // leg always carries the liquidity spread.
            for (v, b) in shares.iter_mut().zip(&share_cash) {
                *v -= *b;
            }
            (shares, share_cash) = self.transport(
                engine.market,
                &shares,
                &share_cash,
                left,
                t,
                0.0,
                Some(leg),
                self.spreads().include_pending_share_oas,
            )?;
            for (v, b) in shares.iter_mut().zip(&share_cash) {
                *v += *b;
            }
            let rd = self.seed(
                engine.market.instantaneous_rate(left, t),
                HybridDeliveryRiskParameter::DomesticParallelRate,
            );
            let h = self.seed(
                engine.market.average_hazard_rate(left, t),
                HybridDeliveryRiskParameter::ParallelHazard,
            );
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
        let accrued = engine.contract.conversion_accrual(date);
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
            let fixed = fixed + accrued;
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

pub(super) fn jets_differ(a: JumpJet, b: JumpJet) -> bool {
    a.d.iter()
        .zip(&b.d)
        .any(|(x, y)| (x - y).abs() > 64.0 * f64::EPSILON * (1.0 + x.abs() + y.abs()))
}

fn hybrid_joint_row(
    p: [[JumpJet; 3]; 2],
    moves: [[f64; 3]; 2],
    cov: JumpJet,
    kink: &std::cell::Cell<bool>,
    negative: bool,
) -> Result<[[JumpJet; 3]; 3], CbPricingError> {
    let mut row = super::cross_currency_ah::coupled_row(
        p,
        moves,
        negative,
        |left, right| {
            if jets_differ(left, right) {
                kink.set(true);
            }
        },
        |span| {
            if span.val == 0.0 {
                if cov.val.abs() > 1e-14 || cov.d.iter().any(|d| d.abs() > 1e-14) {
                    return Err(invalid(
                        "hybrid covariance has no feasible finite-stencil direction",
                    ));
                }
                return Ok(jc(0.0));
            }
            // Each delivery marginal is already centered at a unit stock multiplier.
            let weight = cov.exp_m1() / span;
            if !weight.all_lanes_finite() || weight.val < -1e-10 || weight.val > 1.0 + 1e-10 {
                return Err(invalid(
                    "hybrid covariance outside positive fixed transport support",
                ));
            }
            Ok(weight)
        },
    )?;
    // At a tie, moving probability between the central cells must preserve
    // both marginals. Only the four corners enter the centered covariance.
    for i in [0, 2] {
        row[i][1].d = (p[0][i] - row[i][0] - row[i][2]).d;
        row[1][i].d = (p[1][i] - row[0][i] - row[2][i]).d;
    }
    row[1][1].d = (p[0][1] - row[1][0] - row[1][2]).d;
    Ok(row)
}

pub(super) fn validate_hybrid_schedule(
    c: &ResolvedConvertibleBond,
    s: &ResolvedHybridDeliverySchedule,
    clauses: &DeliveryClauseConfig,
) -> Result<(), CbPricingError> {
    let closed = c.closed_lifecycle();
    if s.dates
        .windows(2)
        .any(|w| w[0].election_date >= w[1].election_date)
        || s.dates.iter().any(|r| {
            (!closed && r.election_date < c.valuation_date)
                || r.share_delivery_date < r.election_date
                || r.first_sellable_date < r.share_delivery_date
                || r.cash_settlement_date < r.first_sellable_date
        })
    {
        return Err(invalid(
            "hybrid delivery dates must be ordered, covered and chronological",
        ));
    }
    // A settled ledger can retain historical rows. Empty schedules are
    // also valid between the last election and an adjusted redemption.
    if closed {
        return Ok(());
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
    if elections.iter().any(|e| {
        *e >= c.valuation_date
            && default.is_none_or(|d| *e < d)
            && !s.dates.iter().any(|r| r.election_date == *e)
    }) {
        return Err(invalid(
            "hybrid schedule missing authorized election/deadline",
        ));
    }
    Ok(())
}
pub(super) fn validate_hybrid_numerics(n: &HybridDeliveryPideConfig) -> Result<(), CbPricingError> {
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
pub(super) fn hybrid_axis(root: f64, n: usize, width: f64) -> Result<Vec<f64>, CbPricingError> {
    crate::afv::spot_axis(
        root,
        (0..n).map(|i| -width + 2.0 * width * i as f64 / (n - 1) as f64),
        true,
    )
}
impl DeliveryFxSettlement {
    pub(super) fn mark(self, spot: f64) -> f64 {
        match self {
            Self::ContractualFixed {
                domestic_per_foreign,
            } => domestic_per_foreign,
            _ => spot,
        }
    }
}

pub(super) fn ah_delivery_parity(
    c: &ResolvedConvertibleBond,
    a_spot: f64,
    choice: AhDualConversionChoice,
    h_terms: &[ResolvedHConversionTerms],
    h_spot: f64,
    fx: f64,
) -> Result<f64, CbPricingError> {
    if c.closed_lifecycle() {
        return Ok(0.);
    }
    let a = if choice == AhDualConversionChoice::HOnly {
        0.
    } else {
        let (shares, cash) = crate::resolve::conversion_entitlement(
            c,
            c.valuation_date,
            1.,
            c.state.conversion_price,
        )?;
        shares * a_spot + cash
    };
    if choice == AhDualConversionChoice::AOnly {
        return Ok(a);
    }
    let h = h_terms
        .iter()
        .rev()
        .find(|t| t.effective_date <= c.valuation_date)
        .ok_or_else(|| invalid("missing H conversion terms"))?;
    let mark = conversion_cash(h.shares_per_unit, h_spot, fx, 1.) + h.fixed_domestic_cash_per_unit;
    Ok(a.max(mark))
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
    let run = || {
        delivery_engine_full(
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
        )
    };
    let mut result = run()?;
    let settled = c.closed_lifecycle();
    let (price, cash) = if settled {
        (jc(0.), jc(0.))
    } else {
        (
            context.root(m, &result.value),
            context.root(m, &result.cash),
        )
    };
    if !price.all_lanes_finite() || !cash.all_lanes_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut directional_kinks = [false; 32];
    if context.covariance_knot.get() {
        context.left_direction.set(true);
        context.bases.borrow_mut().clear();
        let left = run()?;
        result.rollbacks += left.rollbacks;
        result.steps = context.steps.get();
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
        Ok(result.components_at(
            c,
            d,
            price,
            cash,
            "two-factor delivery transport with common-default domestic measure",
        ))
    })?;
    let conversion = match context.kind {
        HybridKind::Cross(_) if settled => 0.,
        HybridKind::Cross(x) => conversion_cash(
            c.state.conversion_ratio,
            m.spot,
            x.fx_settlement.mark(x.fx_spot_dom_per_for),
            x.conversion_fx_dom_per_for,
        ),
        HybridKind::Ah(x) => ah_delivery_parity(
            c,
            m.spot,
            x.choice,
            x.h_conversion_terms,
            x.h_spot_hkd,
            x.h_fx_settlement.mark(x.fx_spot_cny_per_hkd),
        )?,
    };
    domestic_quotes(&mut valuation, c, conversion)?;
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
                if settled {
                    return DeliveryDerivativeStatus::SmoothBranch;
                }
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
        support_recovery: c.spec.spec.credit_support.recovery_rate,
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
    require_ah_currency(c)?;
    if config.choice != AhDualConversionChoice::HOnly {
        validate_hybrid_schedule(c, config.a_schedule, clauses)?;
    }
    if config.choice != AhDualConversionChoice::AOnly {
        validate_hybrid_schedule(c, config.h_schedule, clauses)?;
    }
    let determinant = validate_ah_correlations(&config.correlations, 1e-12)?;
    config.h_carry_curve.validate_nodes()?;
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
        support_recovery: c.spec.spec.credit_support.recovery_rate,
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
    pub(super) spots: Vec<f64>,
    pub(super) basis: DeliveryBasis,
    pub(super) deterministic: Option<DeterministicPendingBridge>,
}
pub(super) struct DeterministicPendingBridge {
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

pub(super) fn action_floor_shadow(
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

pub(super) trait DeliveryTransport {
    fn valuation_quote(&self) -> Option<rolling_delivery::ValuationQuote<'_>> {
        None
    }
    fn uses_primary_conversion(&self) -> bool {
        true
    }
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
    fn uses_primary_conversion(&self) -> bool {
        !matches!(self.kind, HybridKind::Ah(c) if c.choice == AhDualConversionChoice::HOnly)
    }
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
