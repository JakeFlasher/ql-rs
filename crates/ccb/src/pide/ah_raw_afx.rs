use super::cross_currency_ah::{domestic_quotes, require_ah_currency, validate_ah_correlations};
use super::hybrid_delivery::ah_delivery_parity;
use super::*;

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

/// Three-factor delivery for a CNY contract, with H shares quoted in HKD.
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

fn small_solve<T: Real>(mut a: Vec<Vec<f64>>, mut b: Vec<T>) -> Result<Vec<T>, CbPricingError> {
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
            let elimination = b[j] * w;
            b[i] -= elimination;
        }
    }
    for j in (0..n).rev() {
        for k in j + 1..n {
            let elimination = b[k] * a[j][k];
            b[j] -= elimination;
        }
        b[j] = b[j] / a[j][j];
        if !b[j].all_lanes_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
    }
    Ok(b)
}

/// Fixed physical-order Cholesky; skipped zero pivots define a principal
/// fixed-rank chart. Reconstruction checks also police every tangent direction.
pub(crate) fn raw_covariance_factor(
    c: [[JumpJet; 3]; 3],
) -> Result<(Vec<[JumpJet; 3]>, [bool; 32]), CbPricingError> {
    if c.iter().flatten().any(|x| !x.all_lanes_finite()) {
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
        if !pivot.all_lanes_finite() || pivot.val < -tol {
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
            if !reconstructed.all_lanes_finite()
                || (reconstructed.val - c[i][j].val).abs() > 8.0 * tol
            {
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
#[allow(clippy::type_complexity)]
pub(crate) fn raw_moment_row_nodes(
    mu: [JumpJet; 3],
    cov: [[JumpJet; 3]; 3],
    dt: f64,
    n: &AhRawAfxNumerics,
) -> Result<(Vec<([JumpJet; 3], JumpJet)>, f64), CbPricingError> {
    let row = raw_moment_row(mu, cov, dt, n)?;
    Ok((row.nodes, row.residual))
}

pub(crate) fn eval_pending_basis_bridge(
    spots: Vec<f64>,
    share: Vec<f64>,
    share_cash: Vec<f64>,
    cash: Vec<f64>,
    recovery: Vec<f64>,
    query_spot: f64,
) -> Result<[f64; 4], CbPricingError> {
    let bridge = PendingBasisBridge {
        work: 0,
        spots,
        basis: DeliveryBasis {
            share: share.into_iter().map(jc).collect(),
            share_cash: share_cash.into_iter().map(jc).collect(),
            cash: cash.into_iter().map(jc).collect(),
            recovery: recovery.into_iter().map(jc).collect(),
        },
        deterministic: None,
    };
    bridge.evaluate(query_spot).map(|(values, _, _)| values)
}

fn valid_moment_controls(n: &AhRawAfxNumerics) -> bool {
    matches!(n.normal_quadrature_order, 3 | 5 | 7)
        && positive(n.moment_tolerance)
        && n.max_moment_iterations > 0
}

fn raw_moment_row(
    mu: [JumpJet; 3],
    cov: [[JumpJet; 3]; 3],
    dt: f64,
    n: &AhRawAfxNumerics,
) -> Result<RawMomentRow, CbPricingError> {
    if !valid_moment_controls(n) || !nonnegative(dt) || mu.iter().any(|x| !x.all_lanes_finite()) {
        return Err(invalid("invalid raw drift, interval or moment controls"));
    }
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
    if targets
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val <= 0.0)
    {
        return Err(CbPricingError::NonFiniteResult);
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
        if features
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val <= 0.0)
        {
            return Err(CbPricingError::NonFiniteResult);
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
    if features.iter().flatten().any(|x| !x.all_lanes_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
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
        (p, mean)
    };
    let hessian = |p: &[f64], mean: &[f64]| -> Vec<Vec<f64>> {
        (0..d)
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
            .collect()
    };
    let norm = |v: &[f64]| {
        v.iter().fold(0.0_f64, |a, x| {
            if x.is_finite() {
                a.max(x.abs())
            } else {
                f64::INFINITY
            }
        })
    };
    let mut lambda = vec![0.0; d];
    let (mut p, mut mean) = evaluate(&lambda);
    for _ in 0..n.max_moment_iterations {
        let error = norm(&mean);
        if error < 1e-10 {
            break;
        }
        let step = small_solve(hessian(&p, &mean), mean.clone())?;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let trial: Vec<_> = lambda
                .iter()
                .zip(&step)
                .map(|(a, s)| a - alpha * s)
                .collect();
            let (trial_p, res) = evaluate(&trial);
            if norm(&res) < error {
                p = trial_p;
                mean = res;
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
    if norm(&mean) >= 1e-10 {
        return Err(CbPricingError::Solver(
            "entropic moment Newton iterations exhausted".into(),
        ));
    }
    let mut weights: Vec<_> = p.iter().map(|w| jc(*w)).collect();
    if features
        .iter()
        .flatten()
        .any(|f| f.has_nonzero_derivative_lanes())
    {
        // In the fixed chart, J dλ = −E[dψ] − Cov(ψ, λ·dψ).
        // One pivot sequence solves all tangent right-hand sides.
        let scores: Vec<_> = features
            .iter()
            .map(|f| f.iter().zip(&lambda).fold(jc(0.0), |s, (v, l)| s + *v * *l))
            .collect();
        let average = p.iter().zip(&scores).fold(jc(0.0), |s, (w, h)| s + *h * *w);
        let rhs: Vec<_> = (0..d)
            .map(|i| {
                let mut rhs = jc(0.0);
                for ((w, f), h) in p.iter().zip(&features).zip(&scores) {
                    rhs -= (f[i] + (*h - average) * (f[i].val - mean[i])) * *w;
                }
                rhs.val = 0.0;
                rhs
            })
            .collect();
        let dl = small_solve(hessian(&p, &mean), rhs)?;
        let dlmean = mean.iter().zip(&dl).fold(jc(0.0), |s, (a, b)| s + *b * *a);
        for ((weight, score), f) in weights.iter_mut().zip(scores).zip(&features) {
            let response = f.iter().zip(&dl).fold(jc(0.0), |s, (f, d)| s + *d * f.val);
            let dlog = score - average + response - dlmean;
            weight.d = std::array::from_fn(|j| {
                if unavailable[j] {
                    0.0
                } else {
                    weight.val * dlog.d[j]
                }
            });
        }
    }
    if weights.iter().any(|w| !w.all_lanes_finite() || w.val < 0.0) {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut residual = 0.0_f64;
    for j in 0..9 {
        let actual = weights
            .iter()
            .zip(&phi)
            .fold(jc(0.0), |s, (w, f)| s + *w * f[j]);
        if !actual.all_lanes_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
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
    support_recovery: f64,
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
    fn interpolation<const N: usize>(
        &self,
        values: [&[JumpJet]; N],
        x: [JumpJet; 3],
        lo: [usize; 3],
    ) -> [JumpJet; N] {
        let w: [JumpJet; 3] = std::array::from_fn(|a| {
            (x[a] - self.axis_node(a, lo[a]))
                / (self.axis_node(a, lo[a] + 1) - self.axis_node(a, lo[a]))
        });
        let mut out = [jc(0.0); N];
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
            for (s, v) in out.iter_mut().zip(values) {
                *s += self.at(v, indices) * weight;
            }
        }
        out
    }
    fn interp(&self, v: &[JumpJet], x: [JumpJet; 3]) -> Result<JumpJet, CbPricingError> {
        Ok(self.interpolate([v], x)?[0])
    }
    fn interpolate<const N: usize>(
        &self,
        values: [&[JumpJet]; N],
        x: [JumpJet; 3],
    ) -> Result<[JumpJet; N], CbPricingError> {
        if x.iter().any(|x| !x.all_lanes_finite())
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
        let mut out = self.interpolation(values, x, lo);
        // The outermost cell defines a physical affine/bilinear continuation.
        // Check its extension is nonnegative; never clamp a failed tail.
        if out.iter().any(|x| x.val < -1e-10 || !x.val.is_finite()) {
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
                for (s, x) in out
                    .iter_mut()
                    .zip(self.interpolation(values, x, directional))
                {
                    s.d[lane] = x.d[lane];
                }
            }
        }
        if out.iter().any(|x| !x.all_lanes_finite()) {
            return Err(CbPricingError::NonFiniteResult);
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
        let qh = self.seed(c.h_carry_curve.average_borrow_rate(l, r), HCarry);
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
    fn transition(
        &self,
        m: &ConvertibleMarketSnapshot,
        l: f64,
        r: f64,
        leg: Option<usize>,
    ) -> Result<(RawMomentRow, JumpJet, JumpJet), CbPricingError> {
        let (mu, cov, rd, h) = self.dynamics(m, l, r, leg)?;
        let row = raw_moment_row(mu, cov, r - l, self.config.numerics)?;
        let work = self
            .dimensions()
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
        Ok((row, rd, h))
    }
    fn propagate(
        &self,
        row: &RawMomentRow,
        v: &[JumpJet],
        b: &[JumpJet],
        discount: [JumpJet; 2],
        source: JumpJet,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let mut value = vec![jc(0.0); v.len()];
        let mut cash = value.clone();
        for i in 0..v.len() {
            let x = self.node(i);
            for (mult, w) in &row.nodes {
                let target = std::array::from_fn(|j| x[j] * mult[j]);
                let [total, paid] = self.interpolate([v, b], target)?;
                value[i] += *w * total;
                cash[i] += *w * paid;
            }
            value[i] = value[i] * discount[0] + source;
            cash[i] = cash[i] * discount[1] + source;
            if !value[i].all_lanes_finite() || !cash[i].all_lanes_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
        }
        Ok((value, cash))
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
            let at_close = (d - e.market.valuation_date) as f64 / 365.0 == w[1];
            if at_close && default == Some(d) {
                shares.fill(jc(0.0));
                share_cash.fill(jc(0.0));
                cash = jc(0.0);
                recovery = rp;
            } else if at_close {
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
                        let [share, paid] = self.interpolate([&old, &old_cash], x)?;
                        shares[i] = share * factor + fx * amount;
                        share_cash[i] = paid * factor + fx * amount;
                    }
                }
            }
            let stock: Vec<_> = shares
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s - *c)
                .collect();
            let (row, r, h) = self.transition(e.market, w[0], w[1], Some(leg))?;
            let z = self.seed(
                self.config.spreads.liquidity_oas,
                HybridDeliveryRiskParameter::LiquidityOas,
            );
            let dt = w[1] - w[0];
            let df = (-(r + h + z) * dt).exp();
            let stock_df = if self.config.spreads.include_pending_share_oas {
                df
            } else {
                (-(r + h) * dt).exp()
            };
            let (stock, paid) =
                self.propagate(&row, &stock, &share_cash, [stock_df, df], jc(0.0))?;
            shares = stock.iter().zip(&paid).map(|(s, c)| *s + *c).collect();
            share_cash = paid;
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
    fn uses_primary_conversion(&self) -> bool {
        self.config.choice != AhDualConversionChoice::HOnly
    }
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
            .and_then(|x| {
                n.checked_add(8)?
                    .checked_mul(s)?
                    .checked_mul(2)?
                    .checked_add(20)?
                    .checked_mul(x)
            })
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
        self.peak.set(cells.max(self.peak.get()));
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
        self.schedule(usize::from(!self.uses_primary_conversion()))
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
        let accrued = e.contract.conversion_accrual(date);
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
            let c = c + accrued;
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
        let (row, rd, h) = self.transition(m, l, r, leg)?;
        let z = if share_oas {
            self.seed(
                self.config.spreads.liquidity_oas,
                HybridDeliveryRiskParameter::LiquidityOas,
            )
        } else {
            jc(0.0)
        };
        let rec = crate::resolve::effective_recovery_rate_jet(
            self.seed(
                m.credit_recovery.unwrap_or(self.recovery),
                HybridDeliveryRiskParameter::MarketRecovery,
            ),
            self.supported,
            self.support_recovery,
        )
        .0;
        let df = (-(rd + h + z) * (r - l)).exp();
        let source = h * rec * principal * jet_annuity(rd + h + z, r - l);
        self.propagate(&row, v, b, [df, df], source)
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
    require_ah_currency(c)?;
    m.validate_for_pricing()?;
    if n.nodes.iter().any(|n| *n < 3)
        || n.log_half_widths.iter().any(|x| !positive(*x))
        || n.volatility_caps.iter().any(|x| !nonnegative(*x))
        || n.time_steps_per_year == 0
        || !valid_moment_controls(n)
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
    config
        .h_carry_curve
        .validate_nodes()
        .map_err(|_| invalid("invalid raw H carry curve"))?;
    validate_ah_correlations(&config.correlations, 1e-14)?;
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
        if axes[a].iter().any(|s| !positive(*s)) || axes[a].windows(2).any(|w| w[0] >= w[1]) {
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
        support_recovery: c.spec.spec.credit_support.recovery_rate,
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
    let horizon = c.pricing_horizon();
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
    let settled = c.closed_lifecycle();
    let [price, cash] = if settled {
        [jc(0.); 2]
    } else {
        context.interpolate([&result.value, &result.cash], root)?
    };
    let mut bad = context.unavailable.get();
    let mut rollbacks = result.rollbacks;
    if context.knot.get() {
        context.left.set(true);
        context.bases.borrow_mut().clear();
        let other = run()?;
        rollbacks += other.rollbacks;
        let [lp, lc] = context.interpolate([&other.value, &other.cash], root)?;
        let unavailable = context.unavailable.get();
        for j in 0..request.parameters.len() {
            bad[j] |= unavailable[j]
                || (lp.d[j] - price.d[j]).abs() > 1e-8 * (1.0 + price.d[j].abs())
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
            Ok(result.components_at(c, d, price, cash, "raw A/H/X positive moment transport"))
        },
    )?;
    let parity = ah_delivery_parity(
        c,
        m.spot,
        config.choice,
        config.h_conversion_terms,
        config.h_spot_hkd,
        config.h_fx_settlement.mark(config.fx_spot_cny_per_hkd),
    )?;
    domestic_quotes(&mut valuation, c, parity)?;
    let sensitivities = request
        .parameters
        .iter()
        .enumerate()
        .map(|(j, &parameter)| {
            let boundary = !settled
                && match parameter {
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
    let refinement_price_change = if n.validate_refinement && settled {
        Some(0.)
    } else if n.validate_refinement {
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
        peak_working_cells: if settled { 0 } else { context.peak.get() },
        refinement_price_change,
    })
}
