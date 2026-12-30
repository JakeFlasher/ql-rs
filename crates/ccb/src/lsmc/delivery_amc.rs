use super::*;

use crate::hybrid_amc::HwHazardCbModel;
use crate::pide::{
    ConversionDeliveryPolicy, DeliveryClauseConfig, DeliverySpreads, JumpAfvPideConfig,
    PendingDefaultSettlement, PendingDividendEntitlement, ResolvedConversionDelivery,
};
use ql_ad::{Dual, Real};
use ql_time::Date;
#[derive(Clone, Copy)]
pub enum DeliveryAmcModel<'a> {
    Gbm,
    HullWhiteHazard(&'a HwHazardCbModel),
}

#[derive(Clone, Copy)]
pub enum DeliveryAmcClaim<'a> {
    LiveConvertible,
    FrozenDelivery(&'a ResolvedConversionDelivery),
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum DeliveryPendingEstimator {
    // GBM only; reuse private share/cash/recovery basis rollback and jets.
    PideBridge(JumpAfvPideConfig),
    /// Estimate pending marks before exercise. A frozen election already
    /// has fixed holdings and uses the independent evaluation paths directly.
    ConditionalRegression {
        training_paths: usize,
        seed: u64,
        basis_degree: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcRiskParameter {
    Spot,
    FlatVolatility,
    ParallelRate,
    ParallelHazard,
    MarketRecovery,
    PendingRecovery,
    Carry,
    PendingBorrow,
    LiquidityOas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcDerivativeMode {
    FrozenPolicyWeak,
    DifferentiatedRegression,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcDerivativeStatus {
    Smooth,
    WeakDefault,
    ExerciseBoundary,
    DividendKink,
    RegressionRankChange,
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct CbDeliveryAmcConfig {
    pub lsmc: LsmcConfig, // training path/basis/seed configuration
    pub evaluation_paths: usize,
    pub evaluation_seed: u64, // distinct out-of-sample stream
    pub pending_estimator: DeliveryPendingEstimator,
    pub max_pending_cohorts: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
}

pub struct DeliveryAmcTangentRequest<'a> {
    pub parameters: &'a [DeliveryAmcRiskParameter],
    pub mode: DeliveryAmcDerivativeMode,
    pub validate_with_crn_bumps: bool,
}

#[derive(Clone, Debug)]
pub struct DeliveryAmcSensitivity {
    pub parameter: DeliveryAmcRiskParameter,
    // Raw cash/parameter-unit derivatives. No implicit 1bp scaling.
    pub value: Option<f64>,
    pub standard_error: Option<f64>,
    pub cash_component_value: Option<f64>,
    pub crn_validation_value: Option<f64>,
    pub status: DeliveryAmcDerivativeStatus,
}

#[derive(Clone, Debug)]
pub struct CbDeliveryAmcReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub standard_error: f64,
    pub sensitivities: Vec<DeliveryAmcSensitivity>,
    pub derivative_mode: DeliveryAmcDerivativeMode,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub pending_cohorts: usize,
    pub regression_ranks: Vec<usize>,
    pub pending_bridge_rollbacks: usize,
    pub validation_rollbacks: usize,
    pub last_delivery_date: Date,
}

impl Default for CbDeliveryAmcConfig {
    fn default() -> Self {
        Self {
            lsmc: LsmcConfig {
                num_paths: 1024,
                ..Default::default()
            },
            evaluation_paths: 1024,
            evaluation_seed: 0xE1A1_0001,
            pending_estimator: DeliveryPendingEstimator::PideBridge(JumpAfvPideConfig::default()),
            max_pending_cohorts: 1024,
            max_working_cells: 50_000_000,
            max_transport_work: 200_000_000,
        }
    }
}
type DeliveryJet = Dual<9>;
fn dc(x: f64) -> DeliveryJet {
    DeliveryJet::from_value(x)
}
impl DeliveryAmcRiskParameter {
    fn lane(self) -> usize {
        match self {
            Self::Spot => 0,
            Self::FlatVolatility => 1,
            Self::ParallelRate => 2,
            Self::ParallelHazard => 3,
            Self::MarketRecovery => 4,
            Self::PendingRecovery => 5,
            Self::Carry => 6,
            Self::PendingBorrow => 7,
            Self::LiquidityOas => 8,
        }
    }
}
fn ds(x: f64, p: DeliveryAmcRiskParameter) -> DeliveryJet {
    let mut x = dc(x);
    x.d[p.lane()] = 1.0;
    x
}
#[derive(Clone)]
struct DeliveryAmcPoint {
    spot: DeliveryJet,
    z: f64,
    y: f64,
    growth: DeliveryJet,
    rate: DeliveryJet,
    hazard: DeliveryJet,
    legal: usize,
}
#[derive(Clone)]
struct DeliveryAmcInterval {
    dt: f64,
    rate: f64,
    carry: f64,
    factor: [[f64; 4]; 4],
    scale: DeliveryJet,
}
struct DeliveryAmcGrid {
    times: Vec<f64>,
    dates: Vec<Option<Date>>,
    maps: Vec<Vec<CorporateAction>>,
    elections: std::collections::BTreeMap<usize, usize>,
    last: Date,
    maturity: usize,
    default: Option<usize>,
    notices: Vec<AmcNotice>,
}
fn amc_error(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}
fn amc_budget(parts: &[usize], max: usize) -> Result<(), CbPricingError> {
    if parts
        .iter()
        .try_fold(1usize, |v, n| v.checked_mul(*n))
        .is_none_or(|v| v > max)
    {
        return Err(CbPricingError::ResourceLimit(
            "delivery AMC paths/dates/cohorts/basis/tangent budget".into(),
        ));
    }
    Ok(())
}
fn amc_grid(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    claim: DeliveryAmcClaim<'_>,
    clauses: &DeliveryClauseConfig,
    cfg: &CbDeliveryAmcConfig,
    default_date: Option<Date>,
) -> Result<DeliveryAmcGrid, CbPricingError> {
    let frozen = match claim {
        DeliveryAmcClaim::LiveConvertible => None,
        DeliveryAmcClaim::FrozenDelivery(d) => Some(d),
    };
    let maturity = c.calendar.adjust(
        c.spec.spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let claims = if frozen.is_none() {
        clauses.delivery_notices(c, default_date)?
    } else {
        Vec::new()
    };
    let live_end = claims
        .iter()
        .fold(maturity, |end, (_, claim)| end.max(claim.end));
    let deadlines: std::collections::BTreeSet<_> = claims
        .iter()
        .filter(|(_, claim)| !claim.put && clauses.conversion_at_call_deadline)
        .map(|(_, claim)| claim.end)
        .collect();
    let mut pairs = vec![];
    let mut last = frozen
        .map_or(maturity, |d| d.settlement_date)
        .max(m.valuation_date);
    if let Some(d) = frozen {
        if d.settlement_date > m.valuation_date {
            pairs.push((m.valuation_date, d.settlement_date));
        }
    } else {
        let lag = crate::pide::effective_conversion_lag(c)?;
        let days = live_end - m.valuation_date;
        if !(0..=20_000).contains(&days) {
            return Err(amc_error("invalid delivery AMC live horizon"));
        }
        for day in 0..=days {
            let e = m.valuation_date.add_days(day);
            if default_date.is_some_and(|d| d <= e) {
                break;
            }
            let exercise = c.conversion_is_available(e)
                || deadlines.contains(&e)
                || c.events_on(e)
                    .iter()
                    .any(|x| matches!(x.kind, EventKind::MandatoryConversion));
            if exercise
                && (c.calendar.is_business_day(e)?
                    || e == maturity
                    || e == m.valuation_date
                    || deadlines.contains(&e))
            {
                let d = if lag == 0 {
                    e
                } else {
                    c.calendar.advance_business_days(
                        c.calendar
                            .adjust(e, ql_time::BusinessDayConvention::Following)?,
                        lag,
                    )?
                };
                pairs.push((e, d));
                last = last.max(d);
            }
        }
    }
    if pairs.len() > cfg.max_pending_cohorts {
        return Err(CbPricingError::ResourceLimit(
            "delivery AMC pending cohort count".into(),
        ));
    }
    last = last.max(if frozen.is_none() {
        live_end
    } else {
        m.valuation_date
    });
    let horizon = (last - m.valuation_date) as f64 / 365.0;
    let subdivisions = (horizon * cfg.lsmc.steps_per_year as f64).ceil().max(1.0) as usize;
    if subdivisions > 20_000 || last - m.valuation_date > 20_000 {
        return Err(CbPricingError::ResourceLimit("delivery AMC horizon".into()));
    }
    let mut times = vec![0.0, horizon];
    for day in 1..=last - m.valuation_date {
        times.push(day as f64 / 365.0);
    }
    for k in 1..subdivisions {
        times.push(horizon * k as f64 / subdivisions as f64);
    }
    times.extend(m.curve_knot_times(horizon));
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    times.retain(|t| *t >= 0.0 && *t <= horizon);
    let dates: Vec<_> = times
        .iter()
        .map(|t| {
            let date = m.valuation_date.add_days((t * 365.0).round() as i32);
            (((date - m.valuation_date) as f64 / 365.0 - t).abs() < 1e-12).then_some(date)
        })
        .collect();
    let index = |date| {
        dates
            .iter()
            .position(|d| *d == Some(date))
            .ok_or_else(|| amc_error("missing delivery AMC date"))
    };
    let mut elections = std::collections::BTreeMap::new();
    for (e, d) in pairs {
        elections.insert(index(e)?, index(d)?);
    }
    let maps = crate::pide::delivery_passive_maps(c, m, m.valuation_date, last)?;
    let maps = dates
        .iter()
        .map(|d| d.and_then(|d| maps.get(&d)).cloned().unwrap_or_default())
        .collect();
    let end = if frozen.is_some() {
        0
    } else {
        index(maturity)?
    };
    let default = default_date
        .filter(|d| *d >= m.valuation_date && *d <= last)
        .map(index)
        .transpose()?;
    let mut notices = Vec::new();
    for (source, claim) in claims {
        if claim.end > claim.start {
            notices.push(AmcNotice {
                source,
                start: index(claim.start)?,
                end: index(claim.end)?,
                price: claim.price,
                put: claim.put,
            });
        }
    }
    notices.sort_by(|a, b| {
        b.put
            .cmp(&a.put)
            .then(b.start.cmp(&a.start))
            .then(a.source.cmp(&b.source))
    });
    Ok(DeliveryAmcGrid {
        times,
        dates,
        maps,
        elections,
        last,
        maturity: end,
        default,
        notices,
    })
}

// Counter address high bits reserve disjoint calibration, policy-training,
// pending-training and evaluation streams even when user seeds are identical.
fn amc_normals(seed: u64, role: u64, path: usize, step: usize) -> [f64; 4] {
    let mut z = PhiloxRng::new(seed).normal4((role << 56) | (path / 2) as u64, step as u32);
    if path % 2 == 1 {
        for x in &mut z {
            *x = -*x;
        }
    }
    z
}
fn amc_intervals(
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    grid: &DeliveryAmcGrid,
    cfg: &CbDeliveryAmcConfig,
) -> Result<Vec<DeliveryAmcInterval>, CbPricingError> {
    use crate::hybrid_amc::{
        SMALL_PROBABILITY, bisect_hazard, factor_psd_covariance, fit_conditional_loss,
        hw_discount_shift, hw_gaussian_step, integrate_borrow, integrate_hazard,
    };
    let count = match model {
        DeliveryAmcModel::HullWhiteHazard(m) if m.hazard_log_volatility > 0.0 => {
            cfg.lsmc.num_paths.clamp(256, 4096)
        }
        _ => 0,
    };
    let mut ys = vec![0.0; count];
    let mut weights = vec![dc(1.0); count];
    let mut intervals = vec![];
    for (k, t) in grid.times.windows(2).enumerate() {
        let dt = t[1] - t[0];
        let hazard = integrate_hazard(m, t[0], t[1]);
        let mut interval = DeliveryAmcInterval {
            dt,
            rate: -(m.discount_factor(t[1]) / m.discount_factor(t[0])).ln(),
            carry: integrate_borrow(m, t[0], t[1])?,
            factor: [[0.0; 4]; 4],
            scale: ds(hazard / dt, DeliveryAmcRiskParameter::ParallelHazard),
        };
        if let DeliveryAmcModel::HullWhiteHazard(model) = model {
            interval.rate = hw_discount_shift(model, m, t[0], t[1])?;
            interval.factor = factor_psd_covariance(
                hw_gaussian_step(
                    model.rate_mean_reversion,
                    model.rate_volatility,
                    model.hazard_mean_reversion,
                    model.hazard_log_volatility,
                    model.equity_rate_correlation,
                    model.equity_hazard_correlation,
                    model.rate_hazard_correlation,
                    dt,
                    0.0,
                    0.0,
                )?
                .covariance,
            )?;
            let target = (-integrate_hazard(m, 0.0, t[1])).exp();
            if target < 1e-100 {
                return Err(amc_error("hybrid delivery survival underflow"));
            }
            if model.hazard_log_volatility == 0.0 {
                intervals.push(interval);
                continue;
            }
            let mut mass = vec![0.0; count];
            for i in 0..count {
                let z = amc_normals(cfg.lsmc.seed, 1, i, k);
                let next = (-model.hazard_mean_reversion * dt).exp() * ys[i]
                    + (0..4).map(|j| interval.factor[2][j] * z[j]).sum::<f64>();
                mass[i] = 0.5 * dt * (ys[i].exp() + next.exp());
                ys[i] = next;
            }
            if mass.iter().any(|m| !m.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            let scale = if hazard == 0.0 {
                0.0
            } else if hazard < SMALL_PROBABILITY {
                let w: Vec<_> = weights.iter().map(|w| w.val).collect();
                fit_conditional_loss(&w, &mass, hazard)?
            } else {
                bisect_hazard((hazard / dt).max(1.0), |s| {
                    weights
                        .iter()
                        .zip(&mass)
                        .map(|(w, a)| w.val * (-s * a).exp())
                        .sum::<f64>()
                        / count as f64
                        - target
                })?
            };
            let denominator = weights
                .iter()
                .zip(&mass)
                .map(|(w, a)| -w.val * a * (-scale * a).exp())
                .sum::<f64>()
                / count as f64;
            let previous = weights
                .iter()
                .zip(&mass)
                .map(|(w, a)| w.d[3] * (-scale * a).exp())
                .sum::<f64>()
                / count as f64;
            interval.scale = dc(scale);
            interval.scale.d[3] = (-t[1] * target - previous) / denominator;
            for (w, a) in weights.iter_mut().zip(&mass) {
                *w *= (-interval.scale * *a).exp();
            }
        }
        intervals.push(interval);
    }
    Ok(intervals)
}
#[allow(clippy::too_many_arguments)]
fn amc_paths(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    grid: &DeliveryAmcGrid,
    intervals: &[DeliveryAmcInterval],
    layers: &crate::lattice::LatticeResetLayers,
    count: usize,
    seed: u64,
    role: u64,
    live: bool,
) -> Result<Vec<Vec<DeliveryAmcPoint>>, CbPricingError> {
    let sigma = ds(
        m.equity_surface
            .as_ref()
            .ok_or_else(|| amc_error("missing AMC volatility"))?
            .flat_volatility,
        DeliveryAmcRiskParameter::FlatVolatility,
    );
    let mut paths = Vec::with_capacity(count);
    for i in 0..count {
        let mut path = Vec::with_capacity(grid.times.len());
        let mut spot = ds(m.spot, DeliveryAmcRiskParameter::Spot);
        let (mut z, mut y) = (0.0, 0.0);
        let mut history = layers.legal.initial;
        let mut mask = 0;
        for k in 0..grid.times.len() {
            let (mut growth, mut rate, mut hazard) = (dc(1.0), dc(0.0), dc(0.0));
            if k > 0 {
                let q = &intervals[k - 1];
                let normals = amc_normals(seed, role, i, k - 1);
                rate = ds(q.rate / q.dt, DeliveryAmcRiskParameter::ParallelRate) * q.dt;
                let brownian = if let DeliveryAmcModel::HullWhiteHazard(model) = model {
                    let shock: Vec<f64> = (0..4)
                        .map(|r| (0..4).map(|j| q.factor[r][j] * normals[j]).sum())
                        .collect();
                    rate += dc(
                        crate::hybrid_amc::hw_b_kernel(model.rate_mean_reversion, q.dt) * z
                            + shock[1],
                    );
                    z = (-model.rate_mean_reversion * q.dt).exp() * z + shock[0];
                    let next = (-model.hazard_mean_reversion * q.dt).exp() * y + shock[2];
                    hazard = q.scale * (0.5 * q.dt * (y.exp() + next.exp()));
                    y = next;
                    shock[3]
                } else {
                    hazard = q.scale * q.dt;
                    normals[0] * q.dt.sqrt()
                };
                let carry = ds(q.carry / q.dt, DeliveryAmcRiskParameter::Carry) * q.dt;
                let mut compensation = hazard;
                compensation.val = crate::hybrid_amc::default_jump_compensator(hazard.val, 1.0);
                growth = (rate - carry + compensation - sigma * sigma * (0.5 * q.dt)
                    + sigma * brownian)
                    .exp();
                spot *= growth;
                for action in &grid.maps[k] {
                    spot = corporate_action_spot(spot, action);
                }
            }
            if live
                && k <= grid.maturity
                && let Some(date) = grid.dates[k]
            {
                let strike = layers.terms(mask, date, true).0;
                if c.calendar.is_business_day(date)? {
                    history = layers
                        .legal
                        .observe(c, history, date, spot.val, strike, k == 0);
                }
                for e in c.events_on(date) {
                    if let Some(bit) = layers.resets.iter().position(|id| *id == e.source_id)
                        && layers.active(
                            c,
                            history,
                            e,
                            spot.val,
                            strike,
                            crate::state::FutureTriggerMode::ExactDiscreteState,
                        )?
                    {
                        mask |= 1 << bit;
                    }
                }
            }
            if !spot.val.is_finite() || !hazard.val.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            path.push(DeliveryAmcPoint {
                spot,
                z,
                y,
                growth,
                rate,
                hazard,
                legal: mask * layers.legal.count + history,
            });
        }
        paths.push(path);
    }
    Ok(paths)
}
fn amc_features(
    point: &DeliveryAmcPoint,
    root: f64,
    degree: usize,
    hybrid: bool,
) -> Vec<DeliveryJet> {
    let x = point.spot / ds(root, DeliveryAmcRiskParameter::Spot);
    let mut b = vec![dc(1.0)];
    for _ in 0..degree {
        b.push(*b.last().unwrap() * x);
    }
    if hybrid {
        let z = dc(point.z / 0.02);
        let y = dc(point.y / 0.2);
        b.extend([z, y, z * z, y * y, z * y, x * z, x * y]);
    }
    b
}
#[derive(Clone)]
struct AmcRegression {
    coefficients: Vec<DeliveryJet>,
    rank: usize,
    rank_change: [bool; 9],
}
impl AmcRegression {
    fn fit(
        b: &[Vec<DeliveryJet>],
        y: &[DeliveryJet],
        differentiate: bool,
    ) -> Result<Self, CbPricingError> {
        if b.iter()
            .flatten()
            .chain(y)
            .any(|v| !v.val.is_finite() || v.d.iter().any(|d| !d.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let rows: Vec<Vec<_>> = b
            .iter()
            .map(|b| b.iter().map(|x| x.val).collect())
            .collect();
        let rhs: Vec<_> = y.iter().map(|x| x.val).collect();
        let svd = crate::calibration::DataSvd::new(&rows);
        let mut coefficients: Vec<_> = svd.solve(&rhs, 1e-10).into_iter().map(dc).collect();
        let mut rank_change = [false; 9];
        if differentiate {
            for lane in 0..9 {
                let drows: Vec<Vec<_>> = b
                    .iter()
                    .map(|b| b.iter().map(|x| x.d[lane]).collect())
                    .collect();
                rank_change[lane] = svd.rank_changes(&drows, 1e-10);
                let dy: Vec<_> = y.iter().map(|x| x.d[lane]).collect();
                for (c, d) in coefficients
                    .iter_mut()
                    .zip(svd.differentiate(&rows, &rhs, &drows, &dy, 1e-10))
                {
                    c.d[lane] = d;
                }
            }
        }
        if coefficients
            .iter()
            .any(|v| !v.val.is_finite() || v.d.iter().any(|d| !d.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(Self {
            coefficients,
            rank: svd.rank(1e-10),
            rank_change,
        })
    }
    fn value(&self, b: &[DeliveryJet]) -> DeliveryJet {
        self.coefficients
            .iter()
            .zip(b)
            .fold(dc(0.0), |v, (c, b)| v + *c * *b)
    }
}
struct AmcPendingFit {
    fits: [AmcRegression; 4],
    degree: usize,
}
#[allow(clippy::large_enum_variant)]
enum AmcPending {
    Bridge {
        basis: crate::pide::PendingBasisBridge,
        lanes: Vec<usize>,
    },
    Regression(AmcPendingFit),
}
impl AmcPending {
    fn value(
        &self,
        p: &DeliveryAmcPoint,
        root: f64,
        hybrid: bool,
    ) -> Result<[DeliveryJet; 4], CbPricingError> {
        let value = match self {
            Self::Bridge { basis, lanes } => {
                let (v, d, s) = basis.evaluate(p.spot.val)?;
                std::array::from_fn(|i| {
                    let mut out = dc(v[i]);
                    for j in 0..9 {
                        out.d[j] = s[i] * p.spot.d[j];
                    }
                    for (k, &j) in lanes.iter().enumerate() {
                        out.d[j] += d[i][k];
                    }
                    out
                })
            }
            Self::Regression(f) => {
                let b = amc_features(p, root, f.degree, hybrid);
                std::array::from_fn(|i| f.fits[i].value(&b))
            }
        };
        if value.iter().any(|v| !v.all_lanes_finite() || v.val < 0.0) || value[1].val > value[0].val
        {
            return Err(amc_error(
                "pending regression left the nonnegative cash/equity domain",
            ));
        }
        Ok(value)
    }
}
fn amc_pending_sample(
    grid: &DeliveryAmcGrid,
    path: &[DeliveryAmcPoint],
    e: usize,
    end: usize,
    policy: &ConversionDeliveryPolicy,
    spreads: DeliverySpreads,
) -> Result<[DeliveryJet; 4], CbPricingError> {
    let mut spot = path[e].spot;
    let mut shares = 1.0;
    let mut discount = dc(1.0);
    let mut share_discount = dc(1.0);
    let mut dividends = dc(0.0);
    let mut recovery = dc(0.0);
    let z = ds(
        spreads.liquidity_oas,
        DeliveryAmcRiskParameter::LiquidityOas,
    );
    let borrow = ds(
        spreads.pending_borrow_shift,
        DeliveryAmcRiskParameter::PendingBorrow,
    );
    let rp = match policy.default_settlement {
        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => {
            ds(r, DeliveryAmcRiskParameter::PendingRecovery)
        }
        _ => dc(0.0),
    };
    for k in e + 1..=end {
        let dt = grid.times[k] - grid.times[k - 1];
        let point = &path[k];
        let kill = point.rate + point.hazard + z * dt;
        recovery += discount * rp * point.hazard * crate::afv::recovery_annuity(kill, 1.0);
        discount *= (-kill).exp();
        share_discount *= (-(point.rate
            + point.hazard
            + if spreads.include_pending_share_oas {
                z * dt
            } else {
                dc(0.0)
            }))
        .exp();
        spot *= point.growth * (-borrow * dt).exp();
        if grid.default == Some(k) {
            return Ok([dividends, dividends, dc(0.0), recovery + discount * rp]);
        }
        for action in &grid.maps[k] {
            if policy.dividend_entitlement == PendingDividendEntitlement::FromElection {
                let cash = match action {
                    CorporateAction::Dividend {
                        amount_per_share, ..
                    } => *amount_per_share,
                    CorporateAction::EquityDistribution {
                        cash_dividend_per_share,
                        ..
                    } => *cash_dividend_per_share,
                    _ => 0.0,
                };
                dividends += discount * (shares * cash);
            }
            spot = corporate_action_spot(spot, action);
            shares *= crate::pide::pending_action_factor(action, policy)?;
        }
    }
    Ok([
        share_discount * spot * shares + dividends,
        dividends,
        discount,
        recovery,
    ])
}

#[derive(Clone)]
struct AmcNotice {
    source: String,
    start: usize,
    end: usize,
    price: f64,
    put: bool,
}
#[derive(Clone)]
struct AmcContextFit {
    continuations: Vec<std::collections::BTreeMap<usize, AmcRegression>>,
    marks: std::collections::BTreeMap<usize, (AmcRegression, AmcRegression)>,
}
#[derive(Clone)]
struct AmcPolicy {
    contexts: Vec<AmcContextFit>,
}
struct AmcContextValue {
    total: Vec<DeliveryJet>,
    cash: Vec<DeliveryJet>,
}
struct AmcEvaluation {
    values: AmcContextValue,
    policy: AmcPolicy,
    actions: Vec<Vec<Vec<usize>>>,
    boundary: [bool; 9],
    ranks: Vec<usize>,
    rank_change: [bool; 9],
}
struct AmcProblem<'a> {
    c: &'a ResolvedConvertibleBond,
    m: &'a ConvertibleMarketSnapshot,
    grid: &'a DeliveryAmcGrid,
    layers: &'a crate::lattice::LatticeResetLayers,
    pending: &'a std::collections::BTreeMap<usize, AmcPending>,
    delivery: &'a ConversionDeliveryPolicy,
    clauses: &'a DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &'a CbDeliveryAmcConfig,
    hybrid: bool,
    mode: DeliveryAmcDerivativeMode,
}
fn amc_group_fit(
    paths: &[Vec<DeliveryAmcPoint>],
    k: usize,
    y: &[DeliveryJet],
    root: f64,
    degree: usize,
    hybrid: bool,
    differentiate: bool,
) -> Result<std::collections::BTreeMap<usize, AmcRegression>, CbPricingError> {
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, p) in paths.iter().enumerate() {
        groups.entry(p[k].legal).or_default().push(i);
    }
    groups
        .into_iter()
        .map(|(state, indices)| {
            let b: Vec<_> = indices
                .iter()
                .map(|&i| amc_features(&paths[i][k], root, degree, hybrid))
                .collect();
            let y: Vec<_> = indices.iter().map(|&i| y[i]).collect();
            Ok((state, AmcRegression::fit(&b, &y, differentiate)?))
        })
        .collect()
}
fn amc_predicted(
    fits: &std::collections::BTreeMap<usize, AmcRegression>,
    p: &DeliveryAmcPoint,
    problem: &AmcProblem<'_>,
) -> Result<DeliveryJet, CbPricingError> {
    let fit = fits
        .get(&p.legal)
        .ok_or_else(|| amc_error("unobserved legal state in delivery continuation training"))?;
    Ok(fit.value(&amc_features(
        p,
        problem.m.spot,
        problem.config.lsmc.basis_degree,
        problem.hybrid,
    )))
}
fn amc_terms(
    problem: &AmcProblem<'_>,
    p: &DeliveryAmcPoint,
    date: Date,
    notice: Option<&AmcNotice>,
    close: bool,
) -> (f64, f64) {
    let mask = p.legal / problem.layers.legal.count;
    if let Some(n) = notice.filter(|_| !problem.clauses.resets_during_notice) {
        problem
            .layers
            .notice_terms(mask, date, problem.grid.dates[n.start].unwrap(), close)
    } else {
        problem.layers.terms(mask, date, close)
    }
}
fn amc_election(
    problem: &AmcProblem<'_>,
    p: &DeliveryAmcPoint,
    k: usize,
    notice: Option<&AmcNotice>,
) -> Result<(DeliveryJet, DeliveryJet), CbPricingError> {
    let date =
        problem.grid.dates[k].ok_or_else(|| amc_error("election requires a resolved date"))?;
    let terms = amc_terms(problem, p, date, notice, false);
    let claim = crate::pide::resolve_delivery_election(
        problem.c,
        date,
        1.0,
        p.spot.val,
        problem.delivery,
        true,
        Some(terms),
    )?;
    let b = problem
        .pending
        .get(&k)
        .ok_or_else(|| amc_error("missing conditional pending cohort"))?
        .value(p, problem.m.spot, problem.hybrid)?;
    let election = p.spot * claim.shares + claim.fixed_cash;
    let cash = b[2] * claim.fixed_cash + b[3] * election;
    Ok((b[0] * claim.shares + cash, b[1] * claim.shares + cash))
}
fn amc_backward(
    problem: &AmcProblem<'_>,
    paths: &[Vec<DeliveryAmcPoint>],
    policy: Option<&AmcPolicy>,
    frozen: Option<&[Vec<Vec<usize>>]>,
) -> Result<AmcEvaluation, CbPricingError> {
    let count = paths.len();
    let nt = problem.grid.times.len();
    let training = policy.is_none();
    let nc = problem.grid.notices.len() + 1;
    let mut output = Vec::<AmcContextValue>::new();
    let mut fits = Vec::new();
    let mut actions = vec![vec![vec![0; count]; nt]; nc];
    let mut boundary = [false; 9];
    let mut ranks = vec![];
    let mut rank_change = [false; 9];
    let base_recovery = ds(
        problem
            .m
            .credit_recovery
            .unwrap_or(problem.c.spec.spec.default_terms.recovery_rate),
        DeliveryAmcRiskParameter::MarketRecovery,
    );
    let recovery = crate::resolve::effective_recovery_rate_jet(
        base_recovery,
        problem.c.spec.spec.credit_support.secured
            || problem.c.spec.spec.credit_support.guarantor.is_some(),
        problem.c.spec.spec.credit_support.recovery_rate,
    )
    .0 * crate::resolve::default_cash_recovery_fraction(problem.c);
    let z = ds(
        problem.spreads.liquidity_oas,
        DeliveryAmcRiskParameter::LiquidityOas,
    );
    for context in 0..nc {
        let notice = problem.grid.notices.get(context);
        let start = notice.map_or(0, |n| n.start);
        let end = notice.map_or(problem.grid.maturity, |n| n.end);
        let end = problem.grid.default.map_or(end, |d| end.min(d));
        let adjusted = if let Some(n) = notice.filter(|_| !problem.clauses.resets_during_notice) {
            let mut adjusted = paths.to_vec();
            let start_date = problem.grid.dates[n.start].unwrap();
            for p in &mut adjusted {
                let mask = p[n.start].legal / problem.layers.legal.count;
                let mut history = p[n.start].legal % problem.layers.legal.count;
                for k in n.start + 1..=end {
                    if let Some(date) = problem.grid.dates[k] {
                        let strike = problem.layers.notice_terms(mask, date, start_date, true).0;
                        if problem.c.calendar.is_business_day(date)? {
                            history = problem.layers.legal.observe(
                                problem.c,
                                history,
                                date,
                                p[k].spot.val,
                                strike,
                                false,
                            );
                        }
                    }
                    p[k].legal = mask * problem.layers.legal.count + history;
                }
            }
            Some(adjusted)
        } else {
            None
        };
        let paths = adjusted.as_deref().unwrap_or(paths);
        let mut total = vec![dc(0.0); count];
        let mut cash = total.clone();
        let mut continuations = vec![std::collections::BTreeMap::new(); nt];
        for k in (start..=end).rev() {
            let date = problem.grid.dates[k];
            let events = date.map_or(&[][..], |d| problem.c.live_events_on(d));
            let default_cash = date.filter(|_| problem.grid.default == Some(k)).map(|d| {
                dc(problem
                    .c
                    .delivery_default_cash(d, notice.filter(|n| n.put).map(|n| n.price)))
            });
            let common = if default_cash.is_some() || notice.is_some_and(|n| n.put || k == start) {
                0.0
            } else {
                crate::resolve::common_due_cash(problem.c, events)
            };
            let terminal = k == end;
            let maturity_cash = events
                .iter()
                .filter(|e| {
                    matches!(e.kind, EventKind::Redemption)
                        && !crate::resolve::is_common_due_cash(problem.c, e)
                })
                .map(|e| e.cash_amount)
                .sum::<f64>();
            for i in 0..count {
                if terminal {
                    let pay = notice.map_or(maturity_cash, |n| n.price);
                    total[i] = dc(pay);
                    cash[i] = dc(pay);
                } else {
                    let p = &paths[i][k + 1];
                    let dt = problem.grid.times[k + 1] - problem.grid.times[k];
                    let kill = p.rate + p.hazard + z * dt;
                    let principal = notice.filter(|n| n.put).map_or_else(
                        || {
                            problem
                                .c
                                .outstanding_principal_after_events_at(problem.grid.times[k])
                        },
                        |n| n.price,
                    );
                    let rec =
                        recovery * principal * p.hazard * crate::afv::recovery_annuity(kill, 1.0);
                    total[i] = (-kill).exp() * total[i] + rec;
                    cash[i] = (-kill).exp() * cash[i] + rec;
                }
            }
            let reg = if training {
                amc_group_fit(
                    paths,
                    k,
                    &total,
                    problem.m.spot,
                    problem.config.lsmc.basis_degree,
                    problem.hybrid,
                    problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
                )?
            } else {
                policy.unwrap().contexts[context].continuations[k].clone()
            };
            ranks.extend(reg.values().map(|f| f.rank));
            for f in reg.values() {
                for j in 0..9 {
                    rank_change[j] |= f.rank_change[j];
                }
            }
            continuations[k] = reg;
            for i in 0..count {
                let p = &paths[i][k];
                let mut estimate = amc_predicted(&continuations[k], p, problem)?;
                let mut actual = total[i];
                let mut actual_cash = cash[i];
                let mut selected = 0usize;
                let put_claim = notice.is_some_and(|n| n.put);
                let mandatory = !put_claim
                    && events
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
                let mut call = None;
                let mut put = None;
                for e in problem.c.rollback_events(events) {
                    let target = match e.kind {
                        EventKind::IssuerCall { .. } if notice.is_none() => &mut call,
                        EventKind::HolderPut { .. }
                            if !put_claim
                                && notice.is_none_or(|n| {
                                    n.start < k && problem.clauses.puts_during_notice
                                }) =>
                        {
                            &mut put
                        }
                        _ => continue,
                    };
                    if problem.layers.active(
                        problem.c,
                        p.legal % problem.layers.legal.count,
                        e,
                        p.spot.val,
                        amc_terms(problem, p, e.date, notice, false).0,
                        crate::state::FutureTriggerMode::ExactDiscreteState,
                    )? {
                        *target = Some(e);
                    }
                }
                let immediate_call = call.is_some_and(|e| {
                    !problem
                        .grid
                        .notices
                        .iter()
                        .any(|n| n.source == e.source_id && n.end > k)
                });
                let forced = mandatory
                    || problem.clauses.conversion_at_call_deadline
                        && (immediate_call || terminal && notice.is_some_and(|n| !n.put));
                let voluntary = date.is_some_and(|d| problem.c.conversion_is_available(d))
                    && notice.is_none_or(|_| problem.clauses.conversion_during_notice);
                let election = if !put_claim
                    && (forced || voluntary)
                    && problem.pending.contains_key(&k)
                    && default_cash.is_none()
                {
                    Some(amc_election(problem, p, k, notice)?)
                } else {
                    None
                };
                let mut candidates = std::collections::BTreeMap::new();
                candidates.insert(0, (actual, actual_cash));
                if let Some(pay) = default_cash {
                    actual = pay;
                    actual_cash = pay;
                    selected = 2;
                    candidates.insert(2, (pay, pay));
                } else if mandatory {
                    let (v, b) =
                        election.ok_or_else(|| amc_error("mandatory delivery unavailable"))?;
                    actual = v;
                    actual_cash = b;
                    selected = 1;
                    candidates.insert(1, (v, b));
                } else {
                    let rights = if problem.c.event_book.conflict_policy.put_precedes_call() {
                        [call, put]
                    } else {
                        [put, call]
                    };
                    for e in rights.into_iter().flatten() {
                        let (price, is_put) = match e.kind {
                            EventKind::IssuerCall { price, .. } => (price, false),
                            EventKind::HolderPut { price, .. } => (price, true),
                            _ => continue,
                        };
                        let pending = problem
                            .grid
                            .notices
                            .iter()
                            .position(|n| n.source == e.source_id && n.end > k);
                        let (mut mark, mut v, mut b, mut code) = if let Some(n) = pending {
                            let f = if training {
                                &fits[n]
                            } else {
                                &policy.unwrap().contexts[n]
                            };
                            let (f, cash_fit) = f
                                .marks
                                .get(&p.legal)
                                .ok_or_else(|| amc_error("unobserved notice state"))?;
                            let features = amc_features(
                                p,
                                problem.m.spot,
                                problem.config.lsmc.basis_degree,
                                problem.hybrid,
                            );
                            let dirty_mark = f.value(&features);
                            let cash_mark = cash_fit.value(&features);
                            if !dirty_mark.all_lanes_finite()
                                || !cash_mark.all_lanes_finite()
                                || cash_mark.val < 0.0
                                || cash_mark.val > dirty_mark.val
                            {
                                return Err(amc_error(
                                    "notice regression left the nonnegative cash/equity domain",
                                ));
                            }
                            (dirty_mark, output[n].total[i], output[n].cash[i], 3 + n)
                        } else {
                            // Keep distinct actions for frozen-policy replay of overlapping rights.
                            let immediate = if is_put {
                                3 + problem.grid.notices.len()
                            } else {
                                2
                            };
                            (dc(price), dc(price), dc(price), immediate)
                        };
                        if !is_put
                            && pending.is_none()
                            && let Some((conversion, cb)) = election
                            && conversion.val >= mark.val
                        {
                            mark = conversion;
                            v = conversion;
                            b = cb;
                            code = 1;
                        }
                        candidates.insert(code, (v, b));
                        if (mark.val - estimate.val).abs() < 1e-10 && mark.d != estimate.d {
                            for (lane, flag) in boundary.iter_mut().enumerate() {
                                *flag |= mark.d[lane] != estimate.d[lane];
                            }
                        }
                        if is_put && mark.val > estimate.val || !is_put && mark.val < estimate.val {
                            estimate = mark;
                            actual = v;
                            actual_cash = b;
                            selected = code;
                        }
                    }
                    if let Some((conversion, b)) = election {
                        candidates.insert(1, (conversion, b));
                        if (conversion.val - estimate.val).abs() < 1e-10
                            && conversion.d != estimate.d
                        {
                            for (lane, flag) in boundary.iter_mut().enumerate() {
                                *flag |= conversion.d[lane] != estimate.d[lane];
                            }
                        }
                        if conversion.val > estimate.val {
                            actual = conversion;
                            actual_cash = b;
                            selected = 1;
                        }
                    }
                }
                if let Some(frozen) = frozen {
                    selected = frozen[context][k][i];
                    let (v, b) = candidates.get(&selected).copied().ok_or_else(|| {
                        amc_error("frozen delivery action left its admissible branch")
                    })?;
                    actual = v;
                    actual_cash = b;
                }
                actions[context][k][i] = selected;
                total[i] = actual + common;
                cash[i] = actual_cash + common;
                if !total[i].all_lanes_finite() || !cash[i].all_lanes_finite() {
                    return Err(CbPricingError::NonFiniteResult);
                }
                if cash[i].val < 0.0 || total[i].val < cash[i].val {
                    return Err(amc_error(
                        "delivery regression left the nonnegative cash/equity domain",
                    ));
                }
            }
        }
        let marks = if training {
            let a = amc_group_fit(
                paths,
                start,
                &total,
                problem.m.spot,
                problem.config.lsmc.basis_degree,
                problem.hybrid,
                problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
            )?;
            let b = amc_group_fit(
                paths,
                start,
                &cash,
                problem.m.spot,
                problem.config.lsmc.basis_degree,
                problem.hybrid,
                problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
            )?;
            a.into_iter()
                .map(|(key, a)| (key, (a, b[&key].clone())))
                .collect()
        } else {
            policy.unwrap().contexts[context].marks.clone()
        };
        fits.push(AmcContextFit {
            continuations,
            marks,
        });
        output.push(AmcContextValue { total, cash });
    }
    Ok(AmcEvaluation {
        values: output.pop().unwrap(),
        policy: AmcPolicy { contexts: fits },
        actions,
        boundary,
        ranks,
        rank_change,
    })
}

struct DeliveryAmcRun {
    report: CbDeliveryAmcReport,
    policy: AmcPolicy,
    actions: Vec<Vec<Vec<usize>>>,
}
#[allow(clippy::too_many_arguments)]
fn delivery_amc_run(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    claim: DeliveryAmcClaim<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    cfg: &CbDeliveryAmcConfig,
    request: &DeliveryAmcTangentRequest<'_>,
    fixed: Option<&DeliveryAmcRun>,
) -> Result<DeliveryAmcRun, CbPricingError> {
    crate::pide::validate_delivery_market(c, m)?;
    crate::pide::validate_delivery_policy(c, delivery)?;
    c.validate_settled_state()?;
    crate::resolve::validate_clause_owners(c)?;
    cfg.lsmc.validate_path_controls()?;
    let frozen = match claim {
        DeliveryAmcClaim::LiveConvertible => None,
        DeliveryAmcClaim::FrozenDelivery(d) => Some(d),
    };
    if frozen.is_none() && m.equity_surface.is_none() {
        return Err(amc_error("missing AMC volatility"));
    }
    if frozen.is_none() && c.valuation_date != m.valuation_date {
        return Err(amc_error("live delivery AMC anchor mismatch"));
    }
    if let Some(d) = frozen
        && (m.valuation_date < d.election_date
            || d.settlement_date < d.election_date
            || [d.shares, d.fixed_cash, d.election_value_for_recovery]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0))
    {
        return Err(amc_error("invalid frozen AMC delivery"));
    }
    if !spreads.liquidity_oas.is_finite()
        || !spreads.pending_borrow_shift.is_finite()
        || cfg.lsmc.num_paths < 2
        || cfg.evaluation_paths < 2
        || request.parameters.len() > 9
        || request
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| request.parameters[..i].contains(p))
    {
        return Err(amc_error(
            "invalid delivery AMC numerics/directions/spreads",
        ));
    }
    if m.cross_currency.is_some()
        || m.equity_smile.is_some()
        || cfg.lsmc.jdcev.is_some()
        || cfg.lsmc.endogenous_reset.is_some()
        || cfg.lsmc.enable_auto_downward_reset
        || cfg.lsmc.face_value_delisting.is_some()
        || cfg.lsmc.dilution.is_some()
        || cfg.lsmc.mandatory_terms.is_some()
        || cfg.lsmc.daily_stock_price_limit_pct.is_some()
        || cfg.lsmc.daily_suspension_probability.is_some()
        || cfg.lsmc.sampling_method != LsmcSamplingMethod::PhiloxAntithetic
        || (frozen.is_none() && c.spec.spec.make_whole.is_some())
        || c.spec
            .spec
            .resets
            .iter()
            .any(|r| r.statutory_floor.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "delivery AMC requires flat total-loss dynamics and prescribed legal terms".into(),
        ));
    }
    if frozen.is_none()
        && c.spec.spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
        && c.spec.spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
        && c.spec
            .spec
            .corporate_actions
            .iter()
            .any(|a| matches!(a, CorporateAction::Dividend { .. }))
    {
        return Err(CbPricingError::UnsupportedClause("path-dependent rounded proportional-dividend strike is not a finite prescribed delivery layer".into()));
    }
    let hybrid = matches!(model, DeliveryAmcModel::HullWhiteHazard(_));
    if let DeliveryAmcModel::HullWhiteHazard(model) = model {
        model.validate()?;
        if model.default_stock_jump_fraction != 1.0 {
            return Err(CbPricingError::UnsupportedClause(
                "delivery AMC requires total-loss default".into(),
            ));
        }
    }
    if hybrid
        && matches!(
            cfg.pending_estimator,
            DeliveryPendingEstimator::PideBridge(_)
        )
    {
        return Err(amc_error("PIDE pending bridge is GBM-only"));
    }
    let pending_count = match cfg.pending_estimator {
        DeliveryPendingEstimator::ConditionalRegression {
            training_paths,
            basis_degree,
            ..
        } => {
            if training_paths < 2 || basis_degree > 12 {
                return Err(amc_error("invalid pending regression dimensions"));
            }
            training_paths
        }
        DeliveryPendingEstimator::PideBridge(ref pide) => {
            crate::pide::validate_delivery_grid(m, pide)?;
            0
        }
    };
    let total_paths = cfg
        .lsmc
        .num_paths
        .checked_add(cfg.evaluation_paths)
        .and_then(|v| v.checked_add(pending_count))
        .filter(|v| (*v as u64) < 1_u64 << 56)
        .ok_or_else(|| CbPricingError::ResourceLimit("delivery path count overflow".into()))?;
    let default_date = crate::pide::pending_default_date(c)?;
    // An election can survive settlement of the underlying bond. Test a
    // frozen election against its own payment and default dates.
    let settled = match frozen {
        Some(d) => (d.settlement_date <= m.valuation_date
            || default_date.is_some_and(|date| date <= m.valuation_date))
        .then_some(d.settlement_date),
        None if c.closed_lifecycle() => {
            clauses.delivery_notices(c, default_date)?;
            Some(m.valuation_date)
        }
        None => None,
    };
    if let Some(last_delivery_date) = settled {
        return Ok(DeliveryAmcRun {
            report: CbDeliveryAmcReport {
                dirty_value: 0.0,
                cash_component: 0.0,
                standard_error: 0.0,
                sensitivities: request
                    .parameters
                    .iter()
                    .map(|&parameter| DeliveryAmcSensitivity {
                        parameter,
                        value: Some(0.0),
                        standard_error: Some(0.0),
                        cash_component_value: Some(0.0),
                        crn_validation_value: request.validate_with_crn_bumps.then_some(0.0),
                        status: DeliveryAmcDerivativeStatus::Smooth,
                    })
                    .collect(),
                derivative_mode: request.mode,
                training_paths: 0,
                evaluation_paths: 0,
                pending_cohorts: 0,
                regression_ranks: vec![],
                pending_bridge_rollbacks: 0,
                validation_rollbacks: 0,
                last_delivery_date,
            },
            policy: AmcPolicy { contexts: vec![] },
            actions: vec![],
        });
    }
    let grid = amc_grid(c, m, claim, clauses, cfg, default_date)?;
    amc_budget(
        &[total_paths, grid.times.len(), 9 * 5],
        cfg.max_working_cells,
    )?;
    amc_budget(
        &[
            total_paths,
            grid.times.len(),
            (cfg.lsmc.basis_degree.max(match cfg.pending_estimator {
                DeliveryPendingEstimator::ConditionalRegression { basis_degree, .. } => {
                    basis_degree
                }
                _ => 0,
            }) + 1
                + if hybrid { 7 } else { 0 })
            .pow(2),
            9,
        ],
        cfg.max_transport_work,
    )?;
    amc_budget(
        &[
            pending_count.max(1),
            grid.times.len(),
            grid.elections.len().max(1),
            9,
        ],
        cfg.max_transport_work,
    )?;
    if let DeliveryPendingEstimator::PideBridge(pide) = cfg.pending_estimator {
        let path_cells = total_paths * grid.times.len() * 45;
        amc_budget(
            &[grid.elections.len(), pide.afv.spot_nodes.max(15) | 1, 33, 4],
            cfg.max_working_cells.saturating_sub(path_cells),
        )?;
    }
    amc_budget(
        &[grid.notices.len() + 1, grid.times.len(), total_paths],
        cfg.max_working_cells,
    )?;
    let layers =
        crate::lattice::LatticeResetLayers::new(c, cfg.max_working_cells.min(1_048_576), true)?;
    let intervals = amc_intervals(m, model, &grid, cfg)?;
    let mut ranks = vec![];
    let mut rank_change = [false; 9];
    let mut bridges = 0;
    let mut bridge_work = 0;
    let mut pending = std::collections::BTreeMap::new();
    let pending_paths = if frozen.is_none()
        && !grid.elections.is_empty()
        && let DeliveryPendingEstimator::ConditionalRegression {
            training_paths,
            seed,
            ..
        } = cfg.pending_estimator
    {
        Some(amc_paths(
            c,
            m,
            model,
            &grid,
            &intervals,
            &layers,
            training_paths,
            seed,
            3,
            false,
        )?)
    } else {
        None
    };
    let eval = amc_paths(
        c,
        m,
        model,
        &grid,
        &intervals,
        &layers,
        cfg.evaluation_paths,
        cfg.evaluation_seed,
        4,
        frozen.is_none(),
    )?;
    let train = if frozen.is_none() && fixed.is_none() {
        Some(amc_paths(
            c,
            m,
            model,
            &grid,
            &intervals,
            &layers,
            cfg.lsmc.num_paths,
            cfg.lsmc.seed,
            2,
            true,
        )?)
    } else {
        None
    };
    for (&e, &end) in &grid.elections {
        let estimator = match &cfg.pending_estimator {
            DeliveryPendingEstimator::PideBridge(pide) => {
                use crate::pide::{DeliveryDirection as D, JumpRiskParameter as J};
                let mut directions = vec![
                    D::Market(J::FlatVolatility),
                    D::Market(J::ParallelRate),
                    D::Market(J::ParallelHazard),
                    D::Market(J::Recovery),
                    D::Market(J::ParallelBorrow),
                    D::PendingBorrowShift,
                    D::LiquidityOas,
                ];
                let mut lanes = vec![1, 2, 3, 4, 6, 7, 8];
                if matches!(
                    delivery.default_settlement,
                    PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
                ) {
                    directions.push(D::PendingRecovery);
                    lanes.push(5);
                }
                bridges += 1;
                let mut prepared = *pide;
                prepared.max_jump_work = prepared
                    .max_jump_work
                    .min(cfg.max_transport_work.saturating_sub(bridge_work));
                prepared.afv.max_working_cells =
                    prepared.afv.max_working_cells.min(cfg.max_working_cells);
                let basis = crate::pide::prepare_pending_basis_bridge(
                    c,
                    m,
                    &prepared,
                    delivery,
                    spreads,
                    &directions,
                    grid.dates[e].unwrap(),
                    grid.dates[end].unwrap(),
                    eval.iter()
                        .chain(train.iter().flatten())
                        .map(|p| p[e].spot.val)
                        .fold((f64::INFINITY, 0.0_f64), |(lo, hi), s| {
                            (lo.min(s), hi.max(s))
                        }),
                )?;
                bridge_work += basis.work;
                AmcPending::Bridge { basis, lanes }
            }
            DeliveryPendingEstimator::ConditionalRegression { basis_degree, .. } => {
                let Some(paths) = &pending_paths else {
                    // A fixed election has no remaining exercise obstacle.
                    continue;
                };
                let b: Vec<_> = paths
                    .iter()
                    .map(|p| amc_features(&p[e], m.spot, *basis_degree, hybrid))
                    .collect();
                let values = paths
                    .iter()
                    .map(|p| amc_pending_sample(&grid, p, e, end, delivery, spreads))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut fitted = Vec::with_capacity(4);
                for j in 0..4 {
                    fitted.push(AmcRegression::fit(
                        &b,
                        &values.iter().map(|v| v[j]).collect::<Vec<_>>(),
                        true,
                    )?);
                }
                let fits: [AmcRegression; 4] = fitted
                    .try_into()
                    .map_err(|_| amc_error("pending basis dimension"))?;
                ranks.extend(fits.iter().map(|f| f.rank));
                for f in &fits {
                    for j in 0..9 {
                        rank_change[j] |= f.rank_change[j];
                    }
                }
                AmcPending::Regression(AmcPendingFit {
                    fits,
                    degree: *basis_degree,
                })
            }
        };
        pending.insert(e, estimator);
    }
    let problem = AmcProblem {
        c,
        m,
        grid: &grid,
        layers: &layers,
        pending: &pending,
        delivery,
        clauses,
        spreads,
        config: cfg,
        hybrid,
        mode: request.mode,
    };
    let (values, policy, actions, boundary) = if let Some(claim) = frozen {
        let mut shares = claim.shares;
        for action in &c.spec.spec.corporate_actions {
            let date = c
                .calendar
                .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
            if date > claim.election_date && date <= m.valuation_date {
                shares *= crate::pide::pending_action_factor(action, delivery)?;
            }
        }
        let mut total = vec![];
        let mut cash = vec![];
        for p in &eval {
            let b = if matches!(
                cfg.pending_estimator,
                DeliveryPendingEstimator::ConditionalRegression { .. }
            ) {
                amc_pending_sample(
                    &grid,
                    p,
                    0,
                    *grid.elections.get(&0).unwrap(),
                    delivery,
                    spreads,
                )?
            } else {
                pending
                    .get(&0)
                    .ok_or_else(|| amc_error("missing frozen pending basis"))?
                    .value(&p[0], m.spot, hybrid)?
            };
            let fixed = b[2] * claim.fixed_cash + b[3] * claim.election_value_for_recovery;
            total.push(b[0] * shares + fixed);
            cash.push(b[1] * shares + fixed);
        }
        (
            AmcContextValue { total, cash },
            AmcPolicy { contexts: vec![] },
            vec![],
            [false; 9],
        )
    } else {
        let trained = if let Some(f) = fixed {
            f.policy.clone()
        } else {
            let fit = amc_backward(&problem, train.as_ref().unwrap(), None, None)?;
            ranks.extend(fit.ranks);
            for j in 0..9 {
                rank_change[j] |= fit.rank_change[j];
            }
            fit.policy
        };
        let result = amc_backward(
            &problem,
            &eval,
            Some(&trained),
            fixed.map(|f| f.actions.as_slice()),
        )?;
        (result.values, trained, result.actions, result.boundary)
    };
    let (dirty_value, standard_error) =
        pair_mean_and_se(&values.total.iter().map(|v| v.val).collect::<Vec<_>>());
    let cash_component = path_mean(values.cash.iter().map(|v| v.val));
    let mut dividend_kink = [false; 9];
    for p in &eval {
        for k in 1..p.len() {
            let mut spot = p[k - 1].spot * p[k].growth;
            for action in &grid.maps[k] {
                let floor = match action {
                    CorporateAction::Dividend {
                        amount_per_share, ..
                    } => Some(*amount_per_share),
                    CorporateAction::EquityDistribution {
                        cash_dividend_per_share,
                        new_share_rate,
                        new_share_price,
                        ..
                    } => Some(cash_dividend_per_share - new_share_rate * new_share_price),
                    _ => None,
                };
                if floor.is_some_and(|cash| (spot.val - cash).abs() <= 1e-12 * (1.0 + cash.abs())) {
                    for j in 0..9 {
                        dividend_kink[j] |= spot.d[j].abs() > 1e-12;
                    }
                }
                spot = corporate_action_spot(spot, action);
            }
        }
    }
    let mut sensitivities = vec![];
    let legal_discontinuity = frozen.is_none() && !layers.legal.triggers.is_empty();
    for &parameter in request.parameters {
        let lane = parameter.lane();
        let (value, se) =
            pair_mean_and_se(&values.total.iter().map(|v| v.d[lane]).collect::<Vec<_>>());
        let cash = path_mean(values.cash.iter().map(|v| v.d[lane]));
        let unavailable = dividend_kink[lane]
            || rank_change[lane]
            || legal_discontinuity
                && matches!(
                    parameter,
                    DeliveryAmcRiskParameter::Spot
                        | DeliveryAmcRiskParameter::FlatVolatility
                        | DeliveryAmcRiskParameter::ParallelRate
                        | DeliveryAmcRiskParameter::ParallelHazard
                        | DeliveryAmcRiskParameter::Carry
                );
        let status = if dividend_kink[lane] {
            DeliveryAmcDerivativeStatus::DividendKink
        } else if rank_change[lane] {
            DeliveryAmcDerivativeStatus::RegressionRankChange
        } else if unavailable {
            DeliveryAmcDerivativeStatus::Unsupported
        } else if boundary[lane] {
            DeliveryAmcDerivativeStatus::ExerciseBoundary
        } else if parameter == DeliveryAmcRiskParameter::ParallelHazard {
            DeliveryAmcDerivativeStatus::WeakDefault
        } else {
            DeliveryAmcDerivativeStatus::Smooth
        };
        sensitivities.push(DeliveryAmcSensitivity {
            parameter,
            value: (!unavailable).then_some(value),
            standard_error: (!unavailable).then_some(se),
            cash_component_value: (!unavailable).then_some(cash),
            crn_validation_value: None,
            status,
        });
    }
    if !dirty_value.is_finite() || !cash_component.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(DeliveryAmcRun {
        report: CbDeliveryAmcReport {
            dirty_value,
            cash_component,
            standard_error,
            sensitivities,
            derivative_mode: request.mode,
            training_paths: if frozen.is_some() {
                0
            } else {
                cfg.lsmc.num_paths
            },
            evaluation_paths: cfg.evaluation_paths,
            pending_cohorts: grid.elections.len(),
            regression_ranks: ranks,
            pending_bridge_rollbacks: bridges,
            validation_rollbacks: 0,
            last_delivery_date: grid.last,
        },
        policy,
        actions,
    })
}

/// Independently evaluated stopping policy with conditional pending marks.
/// Default indicators are integrated out; errors are conditional on the trained
/// regressions and calibrated hybrid law. Tangents are raw cash/unit, not bp.
#[allow(clippy::too_many_arguments)]
pub fn price_cb_delivery_amc_with_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    claim: DeliveryAmcClaim<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &CbDeliveryAmcConfig,
    request: &DeliveryAmcTangentRequest<'_>,
) -> Result<CbDeliveryAmcReport, CbPricingError> {
    let mut result = delivery_amc_run(
        c, m, model, claim, delivery, clauses, spreads, config, request, None,
    )?;
    if request.validate_with_crn_bumps {
        for (j, &p) in request.parameters.iter().enumerate() {
            // An extinguished claim has zero exposure under every market bump.
            if result.report.sensitivities[j]
                .crn_validation_value
                .is_some()
            {
                continue;
            }
            let h = if p == DeliveryAmcRiskParameter::Spot {
                (m.spot * 1e-4).max(f64::from_bits(1))
            } else {
                1e-5
            };
            let mut values = vec![];
            for sign in [-1.0, 1.0] {
                let mut market = m.clone();
                let mut policy = *delivery;
                let mut spread = spreads;
                let mut bump = sign * h;
                match p {
                    DeliveryAmcRiskParameter::Spot => {
                        market = lsmc_bump_spot(m, bump);
                        if !market.spot.is_finite() || market.spot <= 0.0 {
                            continue;
                        }
                        bump = market.spot - m.spot;
                    }
                    DeliveryAmcRiskParameter::FlatVolatility => {
                        let v = market
                            .equity_surface
                            .as_mut()
                            .ok_or_else(|| amc_error("missing AMC volatility"))?;
                        if v.flat_volatility + bump < 0.0 {
                            continue;
                        }
                        v.flat_volatility += bump;
                    }
                    DeliveryAmcRiskParameter::ParallelRate => market = lsmc_bump_discount(m, bump),
                    DeliveryAmcRiskParameter::ParallelHazard => {
                        if market
                            .credit_curve
                            .as_ref()
                            .is_none_or(|c| c.hazard_rates.iter().any(|v| v + bump < 0.0))
                            && bump < 0.0
                        {
                            continue;
                        }
                        market = crate::calibration::apply_oas_shift(
                            m,
                            bump,
                            crate::calibration::OasShiftMode::CreditOnly,
                        );
                    }
                    DeliveryAmcRiskParameter::MarketRecovery => {
                        let r = market
                            .credit_recovery
                            .unwrap_or(c.spec.spec.default_terms.recovery_rate)
                            + bump;
                        if !(0.0..=1.0).contains(&r) {
                            continue;
                        }
                        market.credit_recovery = Some(r);
                    }
                    DeliveryAmcRiskParameter::PendingRecovery => {
                        if let PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) =
                            &mut policy.default_settlement
                        {
                            if !(0.0..=1.0).contains(&(*r + bump)) {
                                continue;
                            }
                            *r += bump;
                        } else {
                            continue;
                        }
                    }
                    DeliveryAmcRiskParameter::Carry => {
                        let curve =
                            market
                                .borrow_curve
                                .get_or_insert(crate::market::CurveSnapshot {
                                    times: vec![1.0],
                                    values: vec![0.0],
                                    extrapolation: crate::market::CurveExtrapolation::FlatForward,
                                });
                        for x in &mut curve.values {
                            *x += bump;
                        }
                    }
                    DeliveryAmcRiskParameter::PendingBorrow => spread.pending_borrow_shift += bump,
                    DeliveryAmcRiskParameter::LiquidityOas => spread.liquidity_oas += bump,
                }
                let r = delivery_amc_run(
                    c,
                    &market,
                    model,
                    claim,
                    &policy,
                    clauses,
                    spread,
                    config,
                    request,
                    (request.mode == DeliveryAmcDerivativeMode::FrozenPolicyWeak)
                        .then_some(&result),
                )?;
                result.report.validation_rollbacks += 1;
                values.push((bump, r.report.dirty_value));
            }
            let validation = match values.as_slice() {
                [(a, x), (b, y)] => Some((y - x) / (b - a)),
                [(a, x)] => Some((x - result.report.dirty_value) / a),
                _ => None,
            };
            if validation.is_some_and(|v| !v.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            result.report.sensitivities[j].crn_validation_value = validation;
        }
    }
    Ok(result.report)
}
