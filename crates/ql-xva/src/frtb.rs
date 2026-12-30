use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbRiskClass {
    Girr,
    CsrNonSec,
    Equity,
    Commodity,
    Fx,
}
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSensitivityBucket<T: Real> {
    pub risk_class: FrtbRiskClass,
    pub bucket_id: usize,
    pub delta_sensitivities: Vec<T>,
    pub delta_risk_weights: Vec<f64>,
    pub vega_sensitivities: Vec<T>,
    pub vega_risk_weights: Vec<f64>,
    pub curvature_up_pnl: Vec<T>,
    pub curvature_down_pnl: Vec<T>,
    pub curvature_shock_weights: Vec<f64>,
    pub intra_bucket_corr: Vec<Vec<f64>>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbDrcObligor<T: Real> {
    pub bucket_id: usize,
    pub notional: T,
    pub mark_to_market_pnl: T,
    pub lgd: f64,
    pub maturity: f64,
    pub default_risk_weight: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSaSpec<T: Real> {
    pub buckets: Vec<FrtbSensitivityBucket<T>>,
    pub inter_bucket_corr: Vec<(FrtbRiskClass, usize, usize, f64)>,
    pub drc_obligors: Vec<FrtbDrcObligor<T>>,
    pub exotic_residual_notionals: Vec<T>,
    pub other_residual_notionals: Vec<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbSaReport<T: Real> {
    pub sbm_low: T,
    pub sbm_med: T,
    pub sbm_high: T,
    pub sbm_charge: T,
    pub drc_charge: T,
    pub rrao_charge: T,
    pub total_capital: T,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FrtbSaError {
    InvalidDimension(String),
    NonFiniteInput(String),
    InvalidCorrelation(String),
    InvalidParameter(String),
}

impl std::fmt::Display for FrtbSaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDimension(name) => write!(f, "invalid FRTB dimensions: {name}"),
            Self::NonFiniteInput(name) => write!(f, "non-finite FRTB input: {name}"),
            Self::InvalidCorrelation(name) => write!(f, "invalid FRTB correlation: {name}"),
            Self::InvalidParameter(name) => write!(f, "invalid FRTB parameter: {name}"),
        }
    }
}

impl std::error::Error for FrtbSaError {}

pub(crate) fn psd_symmetric(matrix: &[Vec<f64>], label: &str) -> Result<(), FrtbSaError> {
    let n = matrix.len();
    if matrix.iter().any(|row| row.len() != n) {
        return Err(FrtbSaError::InvalidDimension(label.to_owned()));
    }
    for i in 0..n {
        for j in 0..n {
            let x = matrix[i][j];
            if !x.is_finite() || x.abs() > 1.0 {
                return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
            }
            if i == j && (x - 1.0).abs() > 1e-10 {
                return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
            }
            if (x - matrix[j][i]).abs() > 1e-10 {
                return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
            }
        }
    }
    if !correlation_psd(n, |i, j| matrix[i][j], 1e-10) {
        return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
    }
    Ok(())
}

pub(crate) fn correlation_psd(n: usize, entry: impl Fn(usize, usize) -> f64, tol: f64) -> bool {
    if !ql_math::consistent_correlation_loadings(n, &entry) {
        return false;
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut pivot = entry(i, j);
            for k in 0..j {
                pivot -= l[i * n + k] * l[j * n + k];
            }
            if !pivot.is_finite() {
                return false;
            }
            if i == j {
                if pivot < -tol {
                    return false;
                }
                l[i * n + j] = pivot.max(0.0).sqrt();
            } else if l[j * n + j] > 0.0 {
                l[i * n + j] = pivot / l[j * n + j];
            } else if pivot.abs() > tol {
                // In a PSD Schur complement a zero diagonal forces its row to zero.
                return false;
            }
        }
    }
    true
}

fn validate_vec<T: Real>(xs: &[T], label: &str) -> Result<(), FrtbSaError> {
    if xs.iter().any(|x| !x.all_lanes_finite()) {
        Err(FrtbSaError::NonFiniteInput(label.to_owned()))
    } else {
        Ok(())
    }
}

fn validate_frtb_sa<T: Real>(s: &FrtbSaSpec<T>) -> Result<(), FrtbSaError> {
    for (bi, bucket) in s.buckets.iter().enumerate() {
        if s.buckets[..bi].iter().any(|other| {
            other.risk_class == bucket.risk_class && other.bucket_id == bucket.bucket_id
        }) {
            return Err(FrtbSaError::InvalidParameter("duplicate bucket key".into()));
        }
        let n = bucket.delta_sensitivities.len();
        if bucket.delta_risk_weights.len() != n
            || bucket.vega_sensitivities.len() != n
            || bucket.vega_risk_weights.len() != n
            || bucket.curvature_up_pnl.len() != n
            || bucket.curvature_down_pnl.len() != n
            || bucket.curvature_shock_weights.len() != n
        {
            return Err(FrtbSaError::InvalidDimension(format!("bucket {bi}")));
        }
        if bucket.intra_bucket_corr.len() != n
            || bucket.intra_bucket_corr.iter().any(|row| row.len() != n)
        {
            return Err(FrtbSaError::InvalidDimension(format!(
                "bucket {bi} correlation"
            )));
        }
        psd_symmetric(
            &bucket.intra_bucket_corr,
            &format!("bucket {bi} intra correlation"),
        )?;
        for (name, weights) in [
            ("delta risk weights", &bucket.delta_risk_weights),
            ("vega risk weights", &bucket.vega_risk_weights),
            ("curvature shock weights", &bucket.curvature_shock_weights),
        ] {
            if weights.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(FrtbSaError::NonFiniteInput(name.to_owned()));
            }
        }
        validate_vec(&bucket.delta_sensitivities, "delta sensitivities")?;
        validate_vec(&bucket.vega_sensitivities, "vega sensitivities")?;
        validate_vec(&bucket.curvature_up_pnl, "curvature up PnL")?;
        validate_vec(&bucket.curvature_down_pnl, "curvature down PnL")?;
    }
    for (i, &(class, left, right, rho)) in s.inter_bucket_corr.iter().enumerate() {
        if s.inter_bucket_corr[..i].iter().any(|&(c, l, r, v)| {
            c == class && ((l == left && r == right) || (l == right && r == left && v != rho))
        }) {
            return Err(FrtbSaError::InvalidCorrelation(
                "duplicate/conflicting correlation key".into(),
            ));
        }
        if !rho.is_finite() || rho.abs() > 1.0 {
            return Err(FrtbSaError::InvalidCorrelation("inter-bucket".to_owned()));
        }
        if !s
            .buckets
            .iter()
            .any(|bucket| bucket.risk_class == class && bucket.bucket_id == left)
            || !s
                .buckets
                .iter()
                .any(|bucket| bucket.risk_class == class && bucket.bucket_id == right)
        {
            return Err(FrtbSaError::InvalidParameter(
                "inter-bucket key is not present".to_owned(),
            ));
        }
        if left == right && (rho - 1.0).abs() > 1e-10 {
            return Err(FrtbSaError::InvalidCorrelation(
                "inter-bucket diagonal".to_owned(),
            ));
        }
        if left != right
            && !s.inter_bucket_corr.iter().any(|&(other, l, r, reverse)| {
                other == class && l == right && r == left && (reverse - rho).abs() <= 1e-10
            })
            && rho.abs() > 1e-12
        {
            return Err(FrtbSaError::InvalidCorrelation(
                "inter-bucket matrix is not symmetric".to_owned(),
            ));
        }
    }
    for class in [
        FrtbRiskClass::Girr,
        FrtbRiskClass::CsrNonSec,
        FrtbRiskClass::Equity,
        FrtbRiskClass::Commodity,
        FrtbRiskClass::Fx,
    ] {
        let ids: Vec<usize> = s
            .buckets
            .iter()
            .filter(|bucket| bucket.risk_class == class)
            .map(|bucket| bucket.bucket_id)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let mut matrix = vec![vec![0.0; ids.len()]; ids.len()];
        for i in 0..ids.len() {
            matrix[i][i] = 1.0;
            for j in (i + 1)..ids.len() {
                let rho = s
                    .inter_bucket_corr
                    .iter()
                    .find_map(|&(rc, left, right, value)| {
                        (rc == class
                            && ((left == ids[i] && right == ids[j])
                                || (left == ids[j] && right == ids[i])))
                            .then_some(value)
                    })
                    .unwrap_or(0.0);
                matrix[i][j] = rho;
                matrix[j][i] = rho;
            }
        }
        psd_symmetric(&matrix, "inter-bucket correlation")?;
    }
    for obligor in &s.drc_obligors {
        validate_vec(
            &[obligor.notional, obligor.mark_to_market_pnl],
            "DRC obligor",
        )?;
        if !obligor.lgd.is_finite()
            || !(0.0..=1.0).contains(&obligor.lgd)
            || !obligor.maturity.is_finite()
            || obligor.maturity < 0.0
            || !obligor.default_risk_weight.is_finite()
            || obligor.default_risk_weight < 0.0
        {
            return Err(FrtbSaError::InvalidParameter("DRC obligor".to_owned()));
        }
    }
    validate_vec(&s.exotic_residual_notionals, "exotic residual notionals")?;
    validate_vec(&s.other_residual_notionals, "other residual notionals")?;
    Ok(())
}

/// Checked FRTB-SA evaluator.  Unlike the legacy compatibility function, no
/// vector is truncated and no missing correlation entry is silently replaced.
pub fn try_compute_frtb_sa<T: Real>(s: &FrtbSaSpec<T>) -> Result<FrtbSaReport<T>, FrtbSaError> {
    try_compute_frtb_sa_v16(s).map(|d| d.report)
}

fn checked_frtb_report<T: Real>(report: FrtbSaReport<T>) -> Result<FrtbSaReport<T>, FrtbSaError> {
    if ![
        report.sbm_low,
        report.sbm_med,
        report.sbm_high,
        report.sbm_charge,
        report.drc_charge,
        report.rrao_charge,
        report.total_capital,
    ]
    .iter()
    .all(|x| x.all_lanes_finite())
    {
        return Err(FrtbSaError::NonFiniteInput("FRTB output".to_owned()));
    }
    Ok(report)
}
pub(crate) fn corr_scen(rho: f64, scale: f64) -> f64 {
    use crate::frtb_sbm_qccp::{FrtbSbmScenarioV17 as Scenario, scenario_correlation_v17};
    let scenario = if scale < 1. {
        Scenario::Low
    } else if scale > 1. {
        Scenario::High
    } else {
        Scenario::Medium
    };
    scenario_correlation_v17(rho, scenario)
}

// MAR21.5(3)(a)(iii) uses a strict comparison of signed sums when K
// ties. A second tie therefore selects the downward sensitivity.
pub(crate) fn select_curvature<T: Real>(up: (T, &[T]), down: (T, &[T])) -> (T, T) {
    // The positive part can hide a nonfinite loss even before the maximum.
    if !up.0.all_lanes_finite()
        || !down.0.all_lanes_finite()
        || !up.1.iter().chain(down.1).all(Real::all_lanes_finite)
    {
        return (T::from_f64(f64::NAN), T::zero());
    }
    let up_wins = if up.0.val() == down.0.val() {
        // Compare one exact difference. Two separately rounded sums can
        // spuriously tie or favour the wrong direction after cancellation.
        debug_assert_eq!(up.1.len(), down.1.len());
        let differences =
            up.1.iter()
                .zip(down.1)
                .filter(|(u, d)| u.val() != d.val())
                .flat_map(|(u, d)| [u.val(), -d.val()]);
        crate::large_exposures::cash_sum(differences) > 0.
    } else {
        up.0.val() > down.0.val()
    };
    let (k, cvr) = if up_wins { up } else { down };
    (k, crate::sa_cva::net_sensitivities(cvr.iter().copied()))
}

pub(crate) enum SbmInputs<'a, T> {
    Weighted(&'a [T]),
    Curvature(&'a [T]),
    Buckets(&'a [(T, T)], bool),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SbmReduction {
    Full,
    Upper,
    Diagonal,
    Scaled,
}

#[derive(Default)]
pub(crate) struct SbmFlags {
    nondiff: bool,
    pub(crate) negative_after_cap: bool,
}

pub(crate) const NEGATIVE_CAPPED_SBM: &str =
    "negative inter-bucket quadratic after MAR21.4(5) capping";

// |S_b| <= K_b after capping. Custom stressed weights have magnitude
// at most 1.25. Bound roundoff in the same binary units as the square.
pub(crate) fn negative_after_cap(q: f64, k: impl ExactSizeIterator<Item = f64> + Clone) -> bool {
    if q >= 0. {
        return false;
    }
    let n = k.len() as f64;
    let exponent = ql_math::scaled_math::frexp(k.clone().fold(0., f64::max)).1;
    let sum = k
        .map(|x| ql_math::scaled_math::scalbn(x, -exponent))
        .sum::<f64>();
    q < -1.25 * (n * n + 2.) * f64::EPSILON * sum * sum
}

// Perfectly correlated, opposing weights have norm |sum w|. Squaring
// them separately can lose the entire residual and its derivatives.
pub(crate) fn perfect_offset_root<T: Real>(
    weights: &[T],
    same_factor: impl Fn(usize, usize) -> bool,
) -> Option<T> {
    if weights.len() < 2
        || !weights.iter().any(|x| x.val() > 0.)
        || !weights.iter().any(|x| x.val() < 0.)
        || !(0..weights.len()).all(|i| (i + 1..weights.len()).all(|j| same_factor(i, j)))
    {
        return None;
    }
    let net = crate::sa_cva::net_sensitivities(weights.iter().copied());
    Some(if net.val() == 0. && net.all_lanes_finite() {
        T::zero()
    } else {
        net.abs()
    })
}

// K² = sum d_i² + 2 sum c_ij p_i p_j. Keep each API's original
// reduction order. The SA-CVA lift handles nearly offsetting products,
// active correlations and the zero radial curvature of a norm.
pub(crate) fn sbm_root<T: Real>(
    n: usize,
    row: impl Fn(usize) -> (T, T),
    coeff: impl Fn(usize, usize) -> T,
    mut order: SbmReduction,
    weighted: bool,
) -> Result<(T, f64), crate::sa_cva::SaCvaErrorV16> {
    use crate::sa_cva::SaCvaErrorV16;
    use SbmReduction::*;
    use ql_math::scaled_math::{frexp, scalbn};
    let pairs = n > 1 && order != Diagonal;
    let mut peak = 0_f64;
    let mut active = false;
    let mut nonzero_diag = false;
    for i in 0..n {
        let (d, p) = row(i);
        if !d.all_lanes_finite() || (pairs && !p.all_lanes_finite()) {
            return Err(SaCvaErrorV16::NonFinite("SbM amount".into()));
        }
        active |= d.has_nonzero_derivative_lanes() || (pairs && p.has_nonzero_derivative_lanes());
        nonzero_diag |= d.val() != 0.;
        peak = peak.max(d.val().abs());
        if pairs {
            peak = peak.max(p.val().abs());
        }
    }
    if peak == 0. {
        return Ok((T::zero(), 0.));
    }
    if !(1e-90..=1e90).contains(&peak) && pairs {
        order = Scaled;
    }
    let exp = frexp(peak).1;
    let scale = order == Scaled || !(1e-90..=1e90).contains(&peak);
    let cash = |x: T| {
        if scale {
            scalbn(x.val(), -exp)
        } else {
            x.val()
        }
    };
    let mut q = 0.;
    let mut absolute = 0.;
    let mut add = |term: f64| {
        q += term;
        absolute += term.abs();
    };
    if order == Scaled {
        for i in 0..n {
            let d = cash(row(i).0);
            add(d * d);
        }
    }
    for i in 0..n {
        let (d, p) = row(i);
        let d = cash(d);
        if order != Scaled && !(order == Full && weighted) {
            add(d * d);
        }
        let start = match order {
            Diagonal => continue,
            Full => 0,
            Upper | Scaled => i + 1,
        };
        let x = cash(p);
        for j in start..n {
            if i == j {
                if order == Full && weighted {
                    add(d * d);
                }
                continue;
            }
            let c = coeff(i, j);
            if !c.all_lanes_finite() {
                return Err(SaCvaErrorV16::NonFinite("SbM coefficient".into()));
            }
            active |= c.has_nonzero_derivative_lanes();
            let y = cash(row(j).1);
            add(match order {
                Full => c.val() * x * y,
                Upper => x * y * (2. * c.val()),
                Scaled => 2. * c.val() * x * y,
                Diagonal => unreachable!(),
            });
        }
    }
    if !scale {
        q = scalbn(q, -2 * exp);
        absolute = scalbn(absolute, -2 * exp);
    }
    // All squares can underflow when a large, unused pair term sets the unit.
    if absolute == 0. && nonzero_diag {
        absolute = f64::MIN_POSITIVE;
    }
    let dim = if weighted || !pairs { n } else { 2 * n };
    crate::sa_cva::lift_quadratic_norm(
        dim,
        |i| if i < n { row(i).0 } else { row(i - n).1 },
        |i, j| {
            if i == j {
                return T::from_f64(if i < n { 1. } else { 0. });
            }
            if !pairs || (!weighted && (i < n || j < n)) {
                return T::zero();
            }
            let (i, j) = (i % n, j % n);
            if order != Full && i > j {
                coeff(j, i)
            } else {
                coeff(i, j)
            }
        },
        exp,
        q,
        absolute,
        active,
    )
}

// MAR21.6 and .100–101 use the same quadratic form within and across
// buckets. Preserve the existing reduction orders for the two SA engines.
pub(crate) fn fixed_sbm_root<T: Real>(
    inputs: SbmInputs<'_, T>,
    order: SbmReduction,
    scale: f64,
    correlation: impl Fn(usize, usize) -> f64,
    flags: &mut SbmFlags,
) -> T {
    use SbmInputs::*;
    use SbmReduction::*;
    let (n, curvature) = match inputs {
        Weighted(xs) => (xs.len(), false),
        Curvature(xs) => (xs.len(), true),
        Buckets(rows, c) => (rows.len(), c),
    };
    if n == 0 {
        return T::zero();
    }
    let row = |i: usize, cap: bool| match inputs {
        Weighted(xs) => (xs[i], xs[i]),
        Curvature(xs) => (xs[i].max_val(T::zero()), xs[i]),
        Buckets(rows, _) => {
            let (k, s) = rows[i];
            (
                k,
                if order == Diagonal {
                    T::zero()
                } else if cap {
                    s.max_val(-k).min_val(k)
                } else {
                    s
                },
            )
        }
    };
    let coeff = |i, j| {
        if order == Diagonal {
            return 0.0;
        }
        let rho = correlation(i, j);
        corr_scen(if curvature { rho * rho } else { rho }, scale)
    };
    if let Weighted(xs) = inputs
        && let Some(root) = perfect_offset_root(xs, |i, j| coeff(i, j) == 1.)
    {
        flags.nondiff |= root.val() == 0.;
        return root;
    }
    let eval = |cap: bool| {
        sbm_root(
            n,
            |i| row(i, cap),
            |i, j| {
                let skip = curvature && row(i, cap).1.val() < 0. && row(j, cap).1.val() < 0.;
                T::from_f64(if skip { 0. } else { coeff(i, j) })
            },
            order,
            matches!(inputs, Weighted(_)),
        )
        .unwrap_or_else(|_| (T::from_f64(f64::NAN), f64::NAN))
    };
    let mut result = eval(false);
    if let Buckets(rows, false) = inputs
        && result.1 < 0.0
    {
        result = eval(true);
        flags.negative_after_cap |= negative_after_cap(result.1, rows.iter().map(|(k, _)| k.val()));
    }
    flags.nondiff |= result.1 <= 0.0;
    result.0
}

fn bucket_quad<T: Real>(
    sens: &[T],
    weights: &[f64],
    corr: &[Vec<f64>],
    scale: f64,
    ws: &mut Vec<T>,
    flags: &mut SbmFlags,
) -> (T, T) {
    let n = sens.len().min(weights.len());
    ws.clear();
    ws.reserve(n);
    ws.extend(sens.iter().zip(weights).map(|(&s, &w)| s * w));
    let s_sum = crate::sa_cva::net_sensitivities(ws.iter().copied());
    let k = fixed_sbm_root(
        SbmInputs::Weighted(ws),
        SbmReduction::Full,
        scale,
        |i, j| corr.get(i).and_then(|r| r.get(j)).copied().unwrap_or(0.0),
        flags,
    );
    (k, s_sum)
}

fn bucket_curv<T: Real>(
    b: &FrtbSensitivityBucket<T>,
    scale: f64,
    c_up: &mut Vec<T>,
    c_dn: &mut Vec<T>,
    flags: &mut SbmFlags,
) -> (T, T) {
    let n = b
        .curvature_up_pnl
        .len()
        .min(b.curvature_down_pnl.len())
        .min(b.curvature_shock_weights.len());
    if n == 0 {
        return (T::zero(), T::zero());
    }
    c_up.clear();
    c_dn.clear();
    c_up.reserve(n);
    c_dn.reserve(n);
    for k in 0..n {
        let rw = T::from_f64(b.curvature_shock_weights[k]);
        let d = b.delta_sensitivities.get(k).copied().unwrap_or(T::zero());
        c_up.push(-b.curvature_up_pnl[k] + rw * d);
        c_dn.push(-b.curvature_down_pnl[k] - rw * d);
    }
    let mut eval_dir = |cvr: &[T]| {
        fixed_sbm_root(
            SbmInputs::Curvature(cvr),
            SbmReduction::Full,
            scale,
            |i, j| {
                b.intra_bucket_corr
                    .get(i)
                    .and_then(|r| r.get(j))
                    .copied()
                    .unwrap_or(0.0)
            },
            flags,
        )
    };
    let up = eval_dir(c_up);
    let down = eval_dir(c_dn);
    flags.nondiff |= up.val() == down.val();
    select_curvature((up, c_up), (down, c_dn))
}
fn sbm_scenario_charge<T: Real>(s: &FrtbSaSpec<T>, scale: f64, flags: &mut SbmFlags) -> T {
    let classes = [
        FrtbRiskClass::Girr,
        FrtbRiskClass::CsrNonSec,
        FrtbRiskClass::Equity,
        FrtbRiskClass::Commodity,
        FrtbRiskClass::Fx,
    ];
    let mut total = T::zero();
    let mut ws = Vec::new();
    let mut c_up = Vec::new();
    let mut c_dn = Vec::new();
    let mut idx = Vec::new();
    let mut kd = Vec::new();
    let mut kv = Vec::new();
    let mut kc = Vec::new();
    let mut baseline_corr = Vec::new();
    for rc in classes {
        idx.clear();
        idx.extend(
            s.buckets
                .iter()
                .enumerate()
                .filter_map(|(i, b)| (b.risk_class == rc).then_some(i)),
        );
        if idx.is_empty() {
            continue;
        }
        kd.clear();
        kv.clear();
        kc.clear();
        kd.reserve(idx.len());
        kv.reserve(idx.len());
        kc.reserve(idx.len());
        for &bi in &idx {
            let b = &s.buckets[bi];
            kd.push(bucket_quad(
                &b.delta_sensitivities,
                &b.delta_risk_weights,
                &b.intra_bucket_corr,
                scale,
                &mut ws,
                flags,
            ));
            kv.push(bucket_quad(
                &b.vega_sensitivities,
                &b.vega_risk_weights,
                &b.intra_bucket_corr,
                scale,
                &mut ws,
                flags,
            ));
            kc.push(bucket_curv(b, scale, &mut c_up, &mut c_dn, flags));
        }
        baseline_corr.clear();
        baseline_corr.resize(idx.len() * idx.len(), 0.0);
        for (u, &bi_u) in idx.iter().enumerate() {
            let b_u = s.buckets[bi_u].bucket_id;
            for (v, &bi_v) in idx.iter().enumerate() {
                let b_v = s.buckets[bi_v].bucket_id;
                baseline_corr[u * idx.len() + v] = s
                    .inter_bucket_corr
                    .iter()
                    .find_map(|&(c_rc, id1, id2, g)| {
                        (c_rc == rc && ((id1 == b_u && id2 == b_v) || (id1 == b_v && id2 == b_u)))
                            .then_some(g)
                    })
                    .unwrap_or(0.0);
            }
        }
        for (pairs, is_curv) in [(&kd, false), (&kv, false), (&kc, true)] {
            total += fixed_sbm_root(
                SbmInputs::Buckets(pairs, is_curv),
                SbmReduction::Full,
                scale,
                |i, j| baseline_corr[i * idx.len() + j],
                flags,
            );
        }
    }
    total
}

pub fn compute_frtb_sa<T: Real>(s: &FrtbSaSpec<T>) -> FrtbSaReport<T> {
    compute_frtb_sa_inner(s, &mut SbmFlags::default())
}

// When the gross cannot be represented, sum the payable amounts directly.
pub(crate) fn gross_charge<T: Real>(amounts: impl Iterator<Item = T> + Clone, weight: f64) -> T {
    let gross = amounts.clone().fold(T::zero(), |s, x| s + x);
    if gross.all_lanes_finite() {
        gross * weight
    } else {
        amounts.fold(T::zero(), |s, x| s + x * weight)
    }
}

fn compute_frtb_sa_inner<T: Real>(s: &FrtbSaSpec<T>, flags: &mut SbmFlags) -> FrtbSaReport<T> {
    let sc = [
        sbm_scenario_charge(s, 0.75, flags),
        sbm_scenario_charge(s, 1.0, flags),
        sbm_scenario_charge(s, 1.25, flags),
    ];
    let mut drc = T::zero();
    if !s.drc_obligors.is_empty() {
        let ids: std::collections::BTreeSet<_> =
            s.drc_obligors.iter().map(|o| o.bucket_id).collect();
        for bucket in ids {
            let legs = s
                .drc_obligors
                .iter()
                .filter(|o| o.bucket_id == bucket)
                .map(|o| {
                    let long = o.notional.val() >= 0.;
                    let raw = o.notional * o.lgd + o.mark_to_market_pnl;
                    let amount = (if long { raw } else { -raw }).max_val(T::zero())
                        * o.maturity.clamp(0.25, 1.);
                    (long, amount, T::from_f64(o.default_risk_weight))
                });
            let mut totals = crate::frtb_drc::JtdTotals::default();
            for (long, jtd, rw) in legs.clone() {
                totals.add(long, jtd, rw);
            }
            let [l, r] = totals.amounts();
            let hbr = crate::frtb_drc::hedge_benefit_ratio(l, r);
            let charge = totals.net(hbr, None, legs);
            flags.nondiff |= charge.val() == 0.;
            if !charge.all_lanes_finite() || !l.all_lanes_finite() || !r.all_lanes_finite() {
                drc = T::from_f64(f64::NAN);
                break;
            }
            drc += charge.max_val(T::zero());
        }
    }
    let rrao = gross_charge(
        s.exotic_residual_notionals.iter().copied().map(|x| x.abs()),
        0.01,
    ) + gross_charge(
        s.other_residual_notionals.iter().copied().map(|x| x.abs()),
        0.001,
    );
    let ch = sc[0].max_val(sc[1]).max_val(sc[2]);
    FrtbSaReport {
        sbm_low: sc[0],
        sbm_med: sc[1],
        sbm_high: sc[2],
        sbm_charge: ch,
        drc_charge: drc,
        rrao_charge: rrao,
        total_capital: ch + drc + rrao,
    }
}

pub fn compute_frtb_ima<T: Real>(s: &FrtbImaSpec<T>) -> FrtbImaReport<T> {
    ima_horizons(s).0
}

// Price each scenario and sort once. The checked adapter also consumes the
// cutoff-tie and finiteness flags produced by this pass.
fn ima_horizons<T: Real>(s: &FrtbImaSpec<T>) -> (FrtbImaReport<T>, bool, bool) {
    use crate::frtb_ima::{empirical_tail_mean, exact_tail_parameters};
    let k_len = s.position_weights.len();
    let mults: [f64; 5] = [1.0, 1.0, 2.0, 2.0, 6.0];
    let mut h = [T::zero(); 5];
    let mut h_grad = vec![[0.0_f64; 5]; k_len];
    let mut p: Vec<(usize, T)> = Vec::new();
    let mut nondiff = false;
    let mut finite = true;
    for (i, scen) in s.horizon_scenario_pnls.iter().enumerate() {
        if scen.is_empty() {
            continue;
        }
        p.clear();
        p.extend(scen.iter().enumerate().map(|(idx, row)| {
            let pnl =
                crate::saccr::signed_sum(row.iter().zip(&s.position_weights).map(|(&x, &w)| x * w));
            finite &= pnl.all_lanes_finite();
            (idx, pnl)
        }));
        p.sort_by(|a, b| {
            let (x, y) = (a.1.val(), b.1.val());
            if x == y {
                std::cmp::Ordering::Equal
            } else {
                x.total_cmp(&y)
            }
        });
        let (mass, whole, rem) =
            exact_tail_parameters(p.len(), s.confidence).unwrap_or_else(|_| {
                let mass = (1. - s.confidence) * p.len() as f64;
                let whole = (mass.floor() as usize).min(p.len());
                (mass, whole, mass - whole as f64)
            });
        let fractional = whole < p.len() && rem > 0.;
        if whole == 0 && !fractional {
            continue;
        }
        let across_cutoff = |k: usize| k > 0 && k < p.len() && p[k - 1].1.val() == p[k].1.val();
        nondiff |= across_cutoff(whole) || (fractional && across_cutoff(whole + 1));
        let full = &p[..whole];
        h[i] = crate::saccr::signed_sum(
            full.iter()
                .map(|&(_, pnl)| -pnl * (1. / mass))
                .chain(fractional.then(|| -p[whole].1 * (rem / mass))),
        );
        for (k, grad) in h_grad.iter_mut().enumerate() {
            let loss = |idx: usize| -scen[idx].get(k).map_or(0., |x| x.val());
            grad[i] = empirical_tail_mean(
                full.iter().map(|&(idx, _)| loss(idx)),
                fractional.then(|| (rem, loss(p[whole].0))),
                mass,
            );
        }
    }
    let scaled = std::array::from_fn::<_, 5, _>(|i| h[i] * mults[i].sqrt());
    let liq = crate::sa_cva::norm_v16(&scaled, |i, j| T::from_f64(if i == j { 1.0 } else { 0.0 }))
        .map_or_else(|_| T::from_f64(f64::NAN), |x| x.0);
    let denom = if liq.val() == 0.0 { 1.0 } else { liq.val() };
    let mut marginal_es = vec![0.0; k_len];
    let mut euler_component_es = vec![0.0; k_len];
    for k in 0..k_len {
        let mut g = 0.0;
        for i in 0..5 {
            g += mults[i] * ql_math::scaled_math::mul_ratio(h_grad[k][i], h[i].val(), denom);
        }
        marginal_es[k] = g;
        euler_component_es[k] = s.position_weights[k].val() * g;
    }
    (
        FrtbImaReport {
            horizon_es: h,
            liquidity_adjusted_es: liq,
            total_ima_capital: liq + s.ses_addon,
            marginal_es,
            euler_component_es,
        },
        nondiff,
        finite,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbImaSpec<T: Real> {
    pub position_weights: Vec<T>,
    pub horizon_scenario_pnls: [Vec<Vec<T>>; 5],
    pub confidence: f64,
    pub ses_addon: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbImaReport<T: Real> {
    pub horizon_es: [T; 5],
    pub liquidity_adjusted_es: T,
    pub total_ima_capital: T,
    pub marginal_es: Vec<f64>,
    pub euler_component_es: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcbsD424OutputFloorAndSmaOpRiskSpec<T: Real = f64> {
    pub irb_credit_rwa: T,
    pub ima_market_rwa: T,
    pub standardized_credit_rwa: T,
    pub standardized_market_rwa: T,
    pub standardized_cva_rwa: T,
    pub output_floor_multiplier: T,
    pub interest_lease_dividend_component: T,
    pub services_component: T,
    pub financial_component: T,
    pub average_annual_operational_loss: T,
    pub cet1_capital: T,
    pub at1_and_tier2_capital: T,
    pub eligible_tlac_senior_debt: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcbsD424OutputFloorAndSmaOpRiskReport<T: Real = f64> {
    pub business_indicator_bi: T,
    pub business_indicator_component_bic: T,
    pub internal_loss_multiplier_ilm: T,
    pub sma_operational_risk_capital: T,
    pub sma_operational_risk_rwa: T,
    pub unfloored_total_rwa: T,
    pub standardized_total_rwa: T,
    pub floored_total_rwa: T,
    pub output_floor_rwa_add_on: T,
    pub floored_cet1_ratio: T,
    pub tlac_to_floored_rwa_ratio: T,
}
#[inline]
/// Historical locally smoothed educational convention; the checked sibling uses exact branches.
pub fn evaluate_bcbs_d424_output_floor_and_sma_op_risk<T: Real>(
    s: &BcbsD424OutputFloorAndSmaOpRiskSpec<T>,
) -> BcbsD424OutputFloorAndSmaOpRiskReport<T> {
    let bi = s.interest_lease_dividend_component + s.services_component + s.financial_component;
    let smooth_min = |a: T, b: T| {
        if (a - b).val().abs() > 1e-4 {
            a.min_val(b)
        } else {
            (a + b - ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0)
        }
    };
    let smooth_max = |a: T, b: T| {
        if (a - b).val().abs() > 1e-4 {
            a.max_val(b)
        } else {
            (a + b + ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0)
        }
    };
    let b1 = smooth_min(bi, T::one());
    let b2 = smooth_min(smooth_max(bi - T::one(), T::zero()), T::from_f64(29.0));
    let b3 = smooth_max(bi - T::from_f64(30.0), T::zero());
    let bic = b1 * T::from_f64(0.12) + b2 * T::from_f64(0.15) + b3 * T::from_f64(0.18);
    let loss_cap = s.average_annual_operational_loss * T::from_f64(15.0);
    let ratio = (loss_cap / bic.max_val(T::from_f64(1e-10))).max_val(T::from_f64(1e-10));
    let ilm = (T::from_f64(std::f64::consts::E - 1.0) + ratio.powf(0.8)).ln();
    let capital = bic * ilm;
    let op_rwa = capital * 12.5;
    let unfloored = s.irb_credit_rwa + s.ima_market_rwa + op_rwa;
    let standardized =
        s.standardized_credit_rwa + s.standardized_market_rwa + s.standardized_cva_rwa + op_rwa;
    let floor = standardized * s.output_floor_multiplier.max_val(T::zero());
    let floored = unfloored.max_val(floor);
    let floored_den = floored.max_val(T::from_f64(1e-10));
    BcbsD424OutputFloorAndSmaOpRiskReport {
        business_indicator_bi: bi,
        business_indicator_component_bic: bic,
        internal_loss_multiplier_ilm: ilm,
        sma_operational_risk_capital: capital,
        sma_operational_risk_rwa: op_rwa,
        unfloored_total_rwa: unfloored,
        standardized_total_rwa: standardized,
        floored_total_rwa: floored,
        output_floor_rwa_add_on: (floored - unfloored).max_val(T::zero()),
        floored_cet1_ratio: s.cet1_capital / floored_den,
        tlac_to_floored_rwa_ratio: (s.cet1_capital
            + s.at1_and_tier2_capital
            + s.eligible_tlac_senior_debt)
            / floored_den,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbSaDiagnosticsV16<T: Real> {
    pub report: FrtbSaReport<T>,
    pub non_differentiable: bool,
}

pub fn try_compute_frtb_sa_v16<T: Real>(
    s: &FrtbSaSpec<T>,
) -> Result<FrtbSaDiagnosticsV16<T>, FrtbSaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_frtb_sa(s)?;
        let mut flags = SbmFlags::default();
        let report = checked_frtb_report(compute_frtb_sa_inner(s, &mut flags))?;
        if flags.negative_after_cap {
            return Err(FrtbSaError::InvalidCorrelation(NEGATIVE_CAPPED_SBM.into()));
        }
        Ok(FrtbSaDiagnosticsV16 {
            report,
            non_differentiable: flags.nondiff,
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbImaDiagnosticsV16<T: Real> {
    pub report: FrtbImaReport<T>,
    pub non_differentiable: bool,
}

/// Empty horizon samples contribute zero ES. Nonempty rows have exactly one
/// entry per position; a fractional tail tie selects source order and is flagged.
pub fn try_compute_frtb_ima<T: Real>(
    s: &FrtbImaSpec<T>,
) -> Result<FrtbImaDiagnosticsV16<T>, FrtbSaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_vec(&s.position_weights, "IMA weights")?;
        validate_vec(&[s.ses_addon], "SES add-on")?;
        if !s.confidence.is_finite()
            || s.confidence <= 0.0
            || s.confidence >= 1.0
            || s.ses_addon.val() < 0.0
        {
            return Err(FrtbSaError::InvalidParameter(
                "IMA confidence/add-on".into(),
            ));
        }
        for row in s.horizon_scenario_pnls.iter().flatten() {
            if row.len() != s.position_weights.len() {
                return Err(FrtbSaError::InvalidDimension("IMA row".into()));
            }
            validate_vec(row, "IMA scenarios")?;
        }
        let (report, mut nondiff, finite) = ima_horizons(s);
        if !finite {
            return Err(FrtbSaError::NonFiniteInput("IMA scenario P&L".into()));
        }
        validate_vec(&report.horizon_es, "IMA ES")?;
        validate_vec(
            &[report.liquidity_adjusted_es, report.total_ima_capital],
            "IMA capital",
        )?;
        if report
            .marginal_es
            .iter()
            .chain(&report.euler_component_es)
            .any(|x| !x.is_finite())
        {
            return Err(FrtbSaError::NonFiniteInput("IMA allocation".into()));
        }
        nondiff |= report.liquidity_adjusted_es.val() == 0.0
            && s.horizon_scenario_pnls.iter().any(|x| !x.is_empty());
        Ok(FrtbImaDiagnosticsV16 {
            report,
            non_differentiable: nondiff,
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcbsD424DiagnosticsV16<T: Real> {
    pub report: BcbsD424OutputFloorAndSmaOpRiskReport<T>,
    pub non_differentiable: bool,
}

/// Exact output-floor/SMA branches; amounts use the legacy billions convention.
#[inline]
pub fn try_evaluate_bcbs_d424_output_floor_and_sma_op_risk<T: Real>(
    s: &BcbsD424OutputFloorAndSmaOpRiskSpec<T>,
) -> Result<BcbsD424DiagnosticsV16<T>, FrtbSaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let inputs = [
            s.irb_credit_rwa,
            s.ima_market_rwa,
            s.standardized_credit_rwa,
            s.standardized_market_rwa,
            s.standardized_cva_rwa,
            s.output_floor_multiplier,
            s.interest_lease_dividend_component,
            s.services_component,
            s.financial_component,
            s.average_annual_operational_loss,
            s.cet1_capital,
            s.at1_and_tier2_capital,
            s.eligible_tlac_senior_debt,
        ];
        validate_vec(&inputs, "SMA inputs")?;
        if inputs.iter().any(|x| x.val() < 0.0) || s.output_floor_multiplier.val() > 1.0 {
            return Err(FrtbSaError::InvalidParameter(
                "SMA nonnegative inputs/floor".into(),
            ));
        }
        let bi = crate::operational_risk_sma::business_indicator(
            [
                s.interest_lease_dividend_component,
                s.services_component,
                s.financial_component,
            ],
            1.,
        );
        let (bucket, bic) = crate::operational_risk_sma::business_indicator_component(bi, 1.);
        let mut nondiff = bi.val() == 0.0 || bi.val() == 1.0 || bi.val() == 30.0;
        let (ilm, capital) = if bucket == 1 {
            (T::one(), bic)
        } else {
            let lc = s.average_annual_operational_loss * 15.;
            nondiff |= lc.val() == 0.;
            crate::operational_risk_sma::loss_adjusted_capital(lc, bic)
        };
        let op_rwa = capital * 12.5;
        let unfloored = s.irb_credit_rwa + s.ima_market_rwa + op_rwa;
        let standardized =
            s.standardized_credit_rwa + s.standardized_market_rwa + s.standardized_cva_rwa + op_rwa;
        let floor = standardized * s.output_floor_multiplier;
        nondiff |= unfloored.val() == floor.val();
        let floored = unfloored.max_val(floor);
        if floored.val() <= 0.0 {
            return Err(FrtbSaError::InvalidParameter(
                "zero total RWA: ratios undefined".into(),
            ));
        }
        let report = BcbsD424OutputFloorAndSmaOpRiskReport {
            business_indicator_bi: bi,
            business_indicator_component_bic: bic,
            internal_loss_multiplier_ilm: ilm,
            sma_operational_risk_capital: capital,
            sma_operational_risk_rwa: op_rwa,
            unfloored_total_rwa: unfloored,
            standardized_total_rwa: standardized,
            floored_total_rwa: floored,
            output_floor_rwa_add_on: floored - unfloored,
            floored_cet1_ratio: s.cet1_capital / floored,
            tlac_to_floored_rwa_ratio: (s.cet1_capital
                + s.at1_and_tier2_capital
                + s.eligible_tlac_senior_debt)
                / floored,
        };
        validate_vec(
            &[
                bi,
                bic,
                ilm,
                capital,
                op_rwa,
                unfloored,
                standardized,
                floored,
                report.output_floor_rwa_add_on,
                report.floored_cet1_ratio,
                report.tlac_to_floored_rwa_ratio,
            ],
            "SMA output",
        )?;
        Ok(BcbsD424DiagnosticsV16 {
            report,
            non_differentiable: nondiff,
        })
    })
}

/// P&L-based JTD with explicit caller-validated netting eligibility and seniority.
/// `None` prevents offsets even when obligor IDs coincide.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcPositionV16<T: Real> {
    pub position_id: String,
    pub obligor_id: String,
    pub seniority: String,
    pub eligible_netting_set_id: Option<String>,
    pub exposure: FrtbDrcObligor<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbDrcDiagnosticsV16<T: Real> {
    pub capital: T,
    pub non_differentiable: bool,
}

pub fn try_compute_frtb_drc_v16<T: Real>(
    positions: &[FrtbDrcPositionV16<T>],
) -> Result<FrtbDrcDiagnosticsV16<T>, FrtbSaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let mut ids = std::collections::BTreeSet::new();
        let mut groups = std::collections::BTreeMap::new();
        let mut nondiff = false;
        for p in positions {
            if p.position_id.trim().is_empty()
                || !ids.insert(&p.position_id)
                || p.obligor_id.trim().is_empty()
                || p.seniority.trim().is_empty()
                || p.eligible_netting_set_id
                    .as_ref()
                    .is_some_and(|x| x.trim().is_empty())
            {
                return Err(FrtbSaError::InvalidParameter("DRC identifiers".into()));
            }
            let x = p.exposure;
            validate_vec(&[x.notional, x.mark_to_market_pnl], "JTD inputs")?;
            if !x.lgd.is_finite()
                || !(0.0..=1.0).contains(&x.lgd)
                || !x.maturity.is_finite()
                || x.maturity < 0.0
                || !x.default_risk_weight.is_finite()
                || x.default_risk_weight < 0.0
            {
                return Err(FrtbSaError::InvalidParameter("JTD parameters".into()));
            }
            let raw = x.notional * x.lgd + x.mark_to_market_pnl;
            validate_vec(&[raw], "JTD")?;
            nondiff |= raw.val() == 0.0;
            let signed = if x.notional.val() >= 0.0 {
                raw.max_val(T::zero())
            } else {
                raw.min_val(T::zero())
            } * x.maturity.clamp(0.25, 1.0);
            let key = (
                &p.obligor_id,
                &p.seniority,
                p.eligible_netting_set_id.as_ref(),
                if p.eligible_netting_set_id.is_none() {
                    Some(&p.position_id)
                } else {
                    None
                },
            );
            let entry = groups.entry(key).or_insert((
                ql_math::sample_moments::OrderedSum::default(),
                x.bucket_id,
                x.default_risk_weight,
            ));
            if entry.1 != x.bucket_id || entry.2 != x.default_risk_weight {
                return Err(FrtbSaError::InvalidParameter(
                    "inconsistent netting metadata".into(),
                ));
            }
            entry.0.add(signed);
        }
        let mut obligors = Vec::new();
        for (_, (sum, bucket_id, rw)) in groups {
            let net = sum.value();
            nondiff |= net.val() == 0.0;
            obligors.push(FrtbDrcObligor {
                bucket_id,
                notional: net,
                mark_to_market_pnl: T::zero(),
                lgd: 1.0,
                maturity: 1.0,
                default_risk_weight: rw,
            });
        }
        let report = try_compute_frtb_sa(&FrtbSaSpec {
            buckets: vec![],
            inter_bucket_corr: vec![],
            drc_obligors: obligors,
            exotic_residual_notionals: vec![],
            other_residual_notionals: vec![],
        })?;
        Ok(FrtbDrcDiagnosticsV16 {
            capital: report.drc_charge,
            non_differentiable: nondiff,
        })
    })
}
