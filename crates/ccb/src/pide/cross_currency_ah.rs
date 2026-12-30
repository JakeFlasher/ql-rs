use super::*;
use ql_ad::ScaledJetCoeff as Wide;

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

pub(super) fn validate_curve(curve: &DiscountCurve<f64>, date: Date) -> Result<(), CbPricingError> {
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
// All three A/H APIs quote the foreign leg in HKD and FX in CNY per HKD.
pub(super) fn require_ah_currency(c: &ResolvedConvertibleBond) -> Result<(), CbPricingError> {
    if c.spec.spec.currency != crate::contract::Currency::Cny {
        return Err(invalid("A/H valuation requires CNY domestic cashflows"));
    }
    Ok(())
}

fn validate_ah(c: &AhDualListedCcbConfig, date: Date) -> Result<(), CbPricingError> {
    validate_curve(&c.hkd_discount_curve, date)?;
    c.h_carry_curve
        .validate_nodes()
        .map_err(|_| invalid("invalid H carry curve"))?;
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
    validate_ah_correlations(&c.correlations, 1e-12)?;
    Ok(())
}

pub(super) fn validate_ah_correlations(
    r: &[[f64; 3]; 3],
    symmetry_tolerance: f64,
) -> Result<f64, CbPricingError> {
    for i in 0..3 {
        for j in 0..3 {
            if !(-1.0..=1.0).contains(&r[i][j])
                || (r[i][j] - r[j][i]).abs() > symmetry_tolerance
                || (i == j && r[i][j] != 1.0)
            {
                return Err(invalid(
                    "A/H/FX correlations must be symmetric with unit diagonal",
                ));
            }
        }
    }
    let (a, b, c) = (r[0][1], r[0][2], r[1][2]);
    if !ql_math::is_psd_correlation3(a, b, c) {
        return Err(invalid("A/H/FX correlation matrix is not PSD"));
    }
    Ok(ql_math::correlation3_determinant(a, b, c))
}

// Symmetric three-point increments with exact normalized stock variance.
pub(super) fn marginal(sigma: f64, dt: f64, h: f64) -> Result<[f64; 3], CbPricingError> {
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
// Couple the same three-point marginals independently and at the selected
// correlation extreme. Center the product before subtracting expectations.
pub(super) fn coupled_row<T: Real>(
    marginals: [[T; 3]; 2],
    moves: [[f64; 3]; 2],
    negative: bool,
    on_tie: impl Fn(T, T),
    weight: impl FnOnce(T) -> Result<T, CbPricingError>,
) -> Result<[[T; 3]; 3], CbPricingError> {
    let [mut left, mut right] = marginals;
    let base =
        std::array::from_fn::<_, 3, _>(|i| std::array::from_fn::<_, 3, _>(|j| left[i] * right[j]));
    let mut extreme = [[T::zero(); 3]; 3];
    let (mut i, mut jj) = (0, 0);
    while i < 3 && jj < 3 {
        let j = if negative { 2 - jj } else { jj };
        if (left[i].val() - right[j].val()).abs() < 1e-14 {
            on_tie(left[i], right[j]);
        }
        let mass = left[i].min_val(right[j]);
        extreme[i][j] += mass;
        left[i] -= mass;
        right[j] -= mass;
        if left[i].val() <= 1e-15 {
            i += 1;
        }
        if right[j].val() <= 1e-15 {
            jj += 1;
        }
    }
    let mut span = T::zero();
    for i in 0..3 {
        for j in 0..3 {
            span += (extreme[i][j] - base[i][j]) * (moves[0][i] * moves[1][j]);
        }
    }
    let w = weight(span)?;
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| base[i][j] * (T::one() - w) + extreme[i][j] * w)
    }))
}

fn joint_row(
    p: [f64; 3],
    q: [f64; 3],
    h: f64,
    g: f64,
    covariance_dt: f64,
) -> Result<[[f64; 3]; 3], CbPricingError> {
    if h == 0.0 || g == 0.0 || covariance_dt == 0.0 {
        return Ok(std::array::from_fn(|i| {
            std::array::from_fn(|j| p[i] * q[j])
        }));
    }
    let moves = [h, g].map(|x| [(-x).exp_m1(), 0.0, x.exp_m1()]);
    let mean = |p: [f64; 3], x: [f64; 3]| 1.0 + p[0] * x[0] + p[2] * x[2];
    let excess = mean(p, moves[0]) * mean(q, moves[1]) * covariance_dt.exp_m1();
    coupled_row(
        [p, q],
        moves,
        covariance_dt < 0.0,
        |_, _| {},
        |span| {
            let weight = excess / span;
            if !weight.is_finite() || !(-1e-10..=1.0 + 1e-10).contains(&weight) {
                return Err(CbPricingError::Solver(
                    "requested covariance is infeasible on the joint destinations; refine the grid"
                        .into(),
                ));
            }
            Ok(weight.clamp(0.0, 1.0))
        },
    )
}

pub(crate) struct TriggerLayer {
    pub(crate) space: TriggerStateSpace,
    pub(super) quotient: Option<rolling_delivery::HistoryDfa>,
    pub(super) start: Date,
    pub(super) end: Date,
    pub(super) protection: Option<Date>,
    pub(super) waivers: Vec<(Date, Date)>,
    pub(crate) owner: crate::resolve::ClauseOwner,
    pub(crate) stride: usize,
}
pub(crate) struct LegalLayers {
    pub(crate) triggers: Vec<TriggerLayer>,
    pub(crate) count: usize,
    pub(crate) initial: usize,
}
impl LegalLayers {
    pub(super) fn new(c: &ResolvedConvertibleBond, max: usize) -> Result<Self, CbPricingError> {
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
        contract: &ResolvedConvertibleBond,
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
                    t.history_start(contract, date, old),
                    t.space.rule.qualifies(spot.max(f64::MIN_POSITIVE), strike),
                )
            } else {
                old
            };
            next = next - old * t.stride + new * t.stride;
        }
        next
    }
    pub(super) fn active(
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

// The FX fixing and the physical conversion ratio can have offsetting
// scales. Keep the product until division even outside binary64 range.
pub(super) fn conversion_cash(ratio: f64, spot: f64, fx: f64, fixing: f64) -> f64 {
    let foreign = ratio * spot;
    let domestic = foreign * fx;
    if foreign.is_normal() && domestic.is_normal() {
        domestic / fixing
    } else {
        (Wide::from_f64(ratio) * spot * fx / fixing).to_f64()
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
                } => conversion_cash(ratio, s, x, conversion_fx),
                CrossCurrencyConversionMode::CashQuantoFixedFx {
                    conversion_fx,
                    settlement_fx,
                } => conversion_cash(ratio, s, settlement_fx, conversion_fx),
                CrossCurrencyConversionMode::FloatingFxResetStrike { .. } => {
                    conversion_cash(ratio, s, x, fixing)
                }
            },
            Self::Ah(c) => {
                if c.rights == AhConversionRights::DualConversionRights {
                    (ratio * s).max(conversion_cash(
                        ratio,
                        c.h_conversion_ratio_multiplier,
                        x,
                        1.,
                    ))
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
                // Domestic H×FX has the sum of the signed Brownian loadings.
                let sigma = ql_math::correlated_difference_std_dev(
                    c.h_volatility,
                    -c.fx_volatility,
                    c.correlations[1][2],
                );
                let rho = if sigma > 0. {
                    let projection = Wide::from_f64(c.h_volatility) * c.correlations[0][1]
                        + Wide::from_f64(c.fx_volatility) * c.correlations[0][2];
                    (projection / sigma).to_f64().clamp(-1., 1.)
                } else {
                    0.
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
pub(super) fn axis(root: f64, center: f64, h: f64, step: usize) -> Vec<f64> {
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
                let origin =
                    (m.valuation_date - cfg.hkd_discount_curve.reference_date) as f64 / 365.0;
                let qh = cfg
                    .h_carry_curve
                    .average_borrow_rate(t + origin, u + origin);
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
                let ex = crate::resolve::passive_actions_on(c, m, date)
                    .iter()
                    .fold(old, corporate_action_spot);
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
    for event in contract.live_events_on(contract.valuation_date) {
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

pub(super) fn domestic_quotes(
    valuation: &mut ConvertibleBondReport,
    contract: &ResolvedConvertibleBond,
    conversion: f64,
) -> Result<(), CbPricingError> {
    valuation.parity = crate::risk::cash_to_per_100(contract, conversion);
    valuation.premium =
        crate::risk::cash_to_per_100(contract, valuation.model_price) - valuation.parity;
    if !valuation.parity.is_finite() || !valuation.premium.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(())
}

fn domestic_parity(
    valuation: &mut ConvertibleBondReport,
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    pair: &PairContract<'_>,
) -> Result<(), CbPricingError> {
    if contract.closed_lifecycle() {
        return domestic_quotes(valuation, contract, 0.);
    }
    let (root, _, _) = pair.secondary();
    let (initial, dates) = pair.fixings();
    let fixing = if dates.contains(&contract.valuation_date) {
        root
    } else {
        initial
    };
    let anchored = root_reset_anchor(contract);
    domestic_quotes(
        valuation,
        contract,
        pair.payoff(anchored.state.conversion_ratio, market.spot, root, fixing),
    )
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
    if contract.closed_lifecycle() {
        pair.limits().validate()?;
        if market.equity_surface.is_none() {
            return Err(invalid("equity volatility required"));
        }
        return Ok((
            0.,
            0.,
            0.,
            crate::diagnostics::ModelDiagnostics::settled(contract),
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
    let recovery = contract.effective_recovery_rate(market);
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
        let events = if exact {
            contract.live_events_on(date)
        } else {
            &[]
        };
        let observation = exact && step > 0 && contract.calendar.is_business_day(date)?;
        let terms_date = crate::afv::conversion_eligibility_date(contract, t);
        let after = conversion_terms_at(contract, Some(terms_date), true);
        let available = contract.conversion_is_available(terms_date)
            && contract.calendar.is_business_day(terms_date)?;
        let actions = if step > 0 && exact {
            crate::resolve::passive_actions_on(contract, market, date)
        } else {
            Vec::new()
        };
        // A market dividend without a contractual event uses the cum-dividend spot.
        let pre_dividend = events.is_empty() && !actions.is_empty();
        let accrued = contract.conversion_accrual(terms_date);
        let common = crate::resolve::common_due_cash(contract, events);
        let redemption = crate::resolve::final_redemption_cash(contract, events);
        let deterministic_default = events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default))
            .map(|e| default_settlement(contract, date, e.cash_amount));
        let mandatory = events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        let rollback = contract.rollback_events(events);
        let mut current = vec![0.0; raw.len()];
        let mut current_b = vec![0.0; raw.len()];
        for fixing in 0..grid.fixings.len() {
            for state in 0..legal.count {
                for (i, &s) in ss.iter().enumerate() {
                    let ex_spot = actions.iter().fold(s, corporate_action_spot);
                    let election_spot = if pre_dividend { s } else { ex_spot };
                    let next_state = if observation {
                        legal.observe(contract, state, date, ex_spot, after.0, false)
                    } else {
                        state
                    };
                    for (j, &x) in xx.iter().enumerate() {
                        let index = (fixing * legal.count + state) * cells + i * xx.len() + j;
                        let next_fixing =
                            grid.fixing_offsets[step].map_or(fixing, |offset| offset + j);
                        let layer = next_fixing * legal.count + next_state;
                        let zero = raw_b[layer * cells + j];
                        let value_at = |array: &[f64], cash_zero: f64| {
                            // Deterministic rows already carry the spot jump in pair_grid.
                            if ss.len() == 1 + usize::from(a_zero_values) {
                                array[layer * cells + i * xx.len() + j]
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
                        ) + redemption;
                        let mut bond = value_at(&raw_b, zero) + redemption;
                        let conversion =
                            pair.payoff(after.1, election_spot, x, grid.fixings[next_fixing])
                                + accrued;
                        let active = |e: &ResolvedEvent| match &e.kind {
                            EventKind::IssuerCall { trigger, .. }
                            | EventKind::HolderPut { trigger, .. } => {
                                legal.active(contract, next_state, e, trigger.as_ref())
                            }
                            _ => true,
                        };
                        for e in rollback.clone() {
                            if !active(e) {
                                continue;
                            }
                            match &e.kind {
                                EventKind::IssuerCall { price, .. } => {
                                    let ceiling = if available {
                                        price.max(conversion)
                                    } else {
                                        *price
                                    };
                                    if ceiling < value {
                                        value = ceiling;
                                        bond = if available && conversion > *price {
                                            accrued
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
                        if let Some(cash) = deterministic_default {
                            value = cash;
                            bond = cash;
                        } else {
                            if available && !mandatory && conversion > value {
                                value = conversion;
                                bond = accrued;
                            }
                            value += common;
                            bond += common;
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
    let mut diagnostics = crate::diagnostics::ModelDiagnostics::for_contract(contract);
    diagnostics.capability.status = CapabilityStatus::Approximation;
    diagnostics.capability.mode = "resolved two-factor moment-matched lattice".into();
    diagnostics.capability.details=vec!["nonnegative joint rows conserve domestic FX and stock-product moments; bounded exact rolling masks and FX-fixing layers; deterministic reset strikes".into()];
    diagnostics.convergence.grid_sizes =
        vec![grid.primary[n].len() * grid.secondary[n].len() * layers];
    diagnostics.convergence.time_steps = vec![n];
    Ok((value, floor, value - floor, diagnostics))
}

fn spot_delta(
    spot: f64,
    bump: f64,
    mut price: impl FnMut(f64) -> Result<f64, CbPricingError>,
) -> Result<f64, CbPricingError> {
    let hi = spot * (1. + bump);
    let lo = spot * (1. - bump);
    if !hi.is_finite() || !(0. < lo && lo < spot && spot < hi) {
        return Err(invalid(
            "hybrid bump requires two distinct positive finite spot moves",
        ));
    }
    let delta = (price(hi)? - price(lo)?) / (hi - lo);
    if !delta.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(delta)
}

/// Immediate delivery with FX quoted as domestic currency per foreign unit.
/// The market and contract share the same domestic currency.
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
    )?;
    let clause_attribution = clause_attribution_with(contract, market, &|c, m, _| {
        price(c, m, &config.diagnostics).map(|r| r.0)
    })?;
    let bump = config.risk.spot_bump;
    let fx_delta = if contract.closed_lifecycle() {
        0.
    } else {
        let mut trial = config.clone();
        spot_delta(config.fx_spot_dom_per_for, bump, |fx| {
            trial.fx_spot_dom_per_for = fx;
            pair_price(contract, market, &PairContract::Cross(&trial)).map(|r| r.0)
        })?
    };
    Ok(HybridCcbReport {
        valuation,
        clause_attribution,
        fx_delta,
        secondary_equity_delta: None,
        proxy_hedge: None,
    })
}

/// Domestic CNY value with an HKD share leg translated at CNY per HKD.
/// A settled contract and a riskless H/FX proxy have no hedge recommendation.
pub fn price_ah_dual_listed_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AhDualListedCcbConfig,
) -> Result<HybridCcbReport, CbPricingError> {
    validate_ah(config, contract.valuation_date)?;
    require_ah_currency(contract)?;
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
    domestic_parity(&mut valuation, contract, market, &PairContract::Ah(config))?;
    let clause_attribution = clause_attribution_with(contract, market, &|c, m, _| {
        price(c, m, &config.diagnostics).map(|r| r.0)
    })?;
    let bump = config.risk.spot_bump;
    if contract.closed_lifecycle() {
        return Ok(HybridCcbReport {
            valuation,
            clause_attribution,
            fx_delta: 0.,
            secondary_equity_delta: Some(0.),
            proxy_hedge: None,
        });
    }
    let mut trial = config.clone();
    let fx_delta = spot_delta(config.fx_spot_cny_per_hkd, bump, |fx| {
        trial.fx_spot_cny_per_hkd = fx;
        pair_price(contract, market, &PairContract::Ah(&trial)).map(|r| r.0)
    })?;
    trial.fx_spot_cny_per_hkd = config.fx_spot_cny_per_hkd;
    let h_delta = spot_delta(config.h_spot, bump, |spot| {
        trial.h_spot = spot;
        pair_price(contract, market, &PairContract::Ah(&trial)).map(|r| r.0)
    })?;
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
        let mut shifted = market.clone();
        spot_delta(market.spot, bump, |spot| {
            shifted.spot = spot;
            if let Some(s) = &mut shifted.equity_surface {
                s.spot = spot;
            }
            price(contract, &shifted, &config.diagnostics).map(|r| r.0)
        })?
    };
    let executable_a = config.a_hedge_shares.min(config.a_sellable_shares);
    let proxy_hedge = if sigma_y > 0.0 {
        let residual_a =
            (Wide::from_f64(delta) - Wide::from_f64(executable_a)) * market.spot * sigma;
        let direct_h = Wide::from_f64(h_delta) / config.fx_spot_cny_per_hkd;
        let loading = Wide::from_f64(y) * sigma_y;
        let unconstrained = (direct_h + residual_a * rho / loading).to_f64();
        let constrained = unconstrained.clamp(
            config.h_min_shares,
            config.h_max_shares.min(config.h_locate_capacity_shares),
        );
        // Orthogonal variance plus any unfilled part of the projected hedge.
        let unfilled = residual_a * rho + (direct_h - Wide::from_f64(constrained)) * loading;
        let variance =
            (residual_a * residual_a * (1. - rho) * (1. + rho) + unfilled * unfilled).to_f64();
        if !unconstrained.is_finite() || !variance.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        Some(AhProxyHedgeDiagnostics {
            unconstrained_h_shares: unconstrained,
            constrained_h_shares: constrained,
            executable_a_shares: executable_a,
            blocked_a_shares: (config.a_hedge_shares - executable_a).abs(),
            residual_variance: variance,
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
