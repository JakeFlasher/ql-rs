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
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut pivot = matrix[i][j];
            for k in 0..j {
                pivot -= l[i][k] * l[j][k];
            }
            if i == j {
                if pivot < -1e-10 || !pivot.is_finite() {
                    return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
                }
                l[i][j] = pivot.max(0.0).sqrt();
            } else if l[j][j] > 1e-14 {
                l[i][j] = pivot / l[j][j];
            } else if pivot.abs() > 1e-10 {
                return Err(FrtbSaError::InvalidCorrelation(label.to_owned()));
            }
        }
    }
    Ok(())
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
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_frtb_sa(s)?;
        checked_frtb_report(compute_frtb_sa(s))
    })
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
    if scale < 1.0 {
        (2.0 * rho - 1.0).max(0.75 * rho).clamp(-1.0, 1.0)
    } else if scale > 1.0 {
        (1.25 * rho).clamp(-1.0, 1.0)
    } else {
        rho.clamp(-1.0, 1.0)
    }
}

fn bucket_quad<T: Real>(
    sens: &[T],
    weights: &[f64],
    corr: &[Vec<f64>],
    scale: f64,
    ws: &mut Vec<T>,
    nondiff: &mut bool,
) -> (T, T) {
    let n = sens.len().min(weights.len());
    ws.clear();
    ws.reserve(n.saturating_sub(ws.capacity()));
    let mut s_sum = T::zero();
    for i in 0..n {
        let w = sens[i] * T::from_f64(weights[i]);
        s_sum += w;
        ws.push(w);
    }
    let mut q = T::zero();
    for i in 0..n {
        for j in 0..n {
            let c = if i == j {
                1.0
            } else {
                corr_scen(
                    corr.get(i).and_then(|r| r.get(j)).copied().unwrap_or(0.0),
                    scale,
                )
            };
            q += T::from_f64(c) * ws[i] * ws[j];
        }
    }
    (frtb_norm(q, n > 0, nondiff), s_sum)
}

fn bucket_curv<T: Real>(
    b: &FrtbSensitivityBucket<T>,
    scale: f64,
    c_up: &mut Vec<T>,
    c_dn: &mut Vec<T>,
    nondiff: &mut bool,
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
    c_up.reserve(n.saturating_sub(c_up.capacity()));
    c_dn.reserve(n.saturating_sub(c_dn.capacity()));
    for k in 0..n {
        let rw = T::from_f64(b.curvature_shock_weights[k]);
        let d = b.delta_sensitivities.get(k).copied().unwrap_or(T::zero());
        c_up.push(-b.curvature_up_pnl[k] + rw * d);
        c_dn.push(-b.curvature_down_pnl[k] - rw * d);
    }
    let mut eval_dir = |cvr: &[T]| -> (T, T) {
        let s_sum = cvr.iter().copied().fold(T::zero(), |a, z| a + z);
        let mut q = T::zero();
        for i in 0..n {
            let pos = cvr[i].max_val(T::zero());
            q += pos * pos;
            for j in 0..n {
                if i != j && !(cvr[i].val() < 0.0 && cvr[j].val() < 0.0) {
                    let rho = corr_scen(
                        b.intra_bucket_corr
                            .get(i)
                            .and_then(|r| r.get(j))
                            .copied()
                            .unwrap_or(0.0),
                        scale,
                    );
                    q += T::from_f64(rho * rho) * cvr[i] * cvr[j];
                }
            }
        }
        (frtb_norm(q, n > 0, nondiff), s_sum)
    };
    let (k_up, s_up) = eval_dir(c_up);
    let (k_dn, s_dn) = eval_dir(c_dn);
    *nondiff |= k_up.val() == k_dn.val();
    if k_up.val() >= k_dn.val() {
        (k_up, s_up)
    } else {
        (k_dn, s_dn)
    }
}
fn sbm_scenario_charge<T: Real>(s: &FrtbSaSpec<T>, scale: f64, nondiff: &mut bool) -> T {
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
        kd.reserve(idx.len().saturating_sub(kd.capacity()));
        kv.reserve(idx.len().saturating_sub(kv.capacity()));
        kc.reserve(idx.len().saturating_sub(kc.capacity()));
        for &bi in &idx {
            let b = &s.buckets[bi];
            kd.push(bucket_quad(
                &b.delta_sensitivities,
                &b.delta_risk_weights,
                &b.intra_bucket_corr,
                scale,
                &mut ws,
                nondiff,
            ));
            kv.push(bucket_quad(
                &b.vega_sensitivities,
                &b.vega_risk_weights,
                &b.intra_bucket_corr,
                scale,
                &mut ws,
                nondiff,
            ));
            kc.push(bucket_curv(b, scale, &mut c_up, &mut c_dn, nondiff));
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
            let eval_agg = |use_cap: bool| -> T {
                let mut q = T::zero();
                for (u, &(k_u, s_u0)) in pairs.iter().enumerate() {
                    q += k_u * k_u;
                    let s_u = if use_cap {
                        s_u0.max_val(-k_u).min_val(k_u)
                    } else {
                        s_u0
                    };
                    for (v, &(k_v, s_v0)) in pairs.iter().enumerate() {
                        if u != v {
                            let s_v = if use_cap {
                                s_v0.max_val(-k_v).min_val(k_v)
                            } else {
                                s_v0
                            };
                            if is_curv && s_u.val() < 0.0 && s_v.val() < 0.0 {
                                continue;
                            }
                            let g0 = baseline_corr[u * idx.len() + v];
                            let g = corr_scen(g0, scale);
                            let g_eff = if is_curv { g * g } else { g };
                            q += T::from_f64(g_eff) * s_u * s_v;
                        }
                    }
                }
                q
            };
            let mut q = eval_agg(false);
            if !is_curv && q.val() < 0.0 {
                q = eval_agg(true);
            }
            total += frtb_norm(q, !pairs.is_empty(), nondiff);
        }
    }
    total
}

pub fn compute_frtb_sa<T: Real>(s: &FrtbSaSpec<T>) -> FrtbSaReport<T> {
    compute_frtb_sa_inner(s, &mut false)
}

fn frtb_norm<T: Real>(q: T, active: bool, nondiff: &mut bool) -> T {
    if !q.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if q.val() <= 0.0 {
        *nondiff |= active;
        T::zero()
    } else {
        q.sqrt()
    }
}

// Error-free two-sum accumulation keeps small JTD/RW contributions until the
// bucket reduction; fused products below retain cancellation residuals.
fn compensated_add<T: Real>(sum: &mut T, correction: &mut T, value: T) {
    let next = *sum + value;
    let z = next - *sum;
    *correction += (*sum - (next - z)) + (value - z);
    *sum = next;
}

fn compute_frtb_sa_inner<T: Real>(s: &FrtbSaSpec<T>, nondiff: &mut bool) -> FrtbSaReport<T> {
    let sc = [
        sbm_scenario_charge(s, 0.75, nondiff),
        sbm_scenario_charge(s, 1.0, nondiff),
        sbm_scenario_charge(s, 1.25, nondiff),
    ];
    let mut drc = T::zero();
    if !s.drc_obligors.is_empty() {
        let ids: std::collections::BTreeSet<_> =
            s.drc_obligors.iter().map(|o| o.bucket_id).collect();
        for bucket in ids {
            let mut gl = T::zero();
            let mut gs = T::zero();
            let mut wl = T::zero();
            let mut ws = T::zero();
            let mut errors = [T::zero(); 4];
            for o in s.drc_obligors.iter().filter(|o| o.bucket_id == bucket) {
                let wm = T::from_f64(o.maturity.clamp(0.25, 1.0));
                let rw = T::from_f64(o.default_risk_weight);
                if o.notional.val() >= 0.0 {
                    let jtd = (o.notional * o.lgd + o.mark_to_market_pnl).max_val(T::zero()) * wm;
                    compensated_add(&mut gl, &mut errors[0], jtd);
                    let product = jtd * rw;
                    compensated_add(&mut wl, &mut errors[2], product);
                    errors[2] += jtd.mul_add(rw, -product);
                } else {
                    let jtd =
                        ((-o.notional) * o.lgd - o.mark_to_market_pnl).max_val(T::zero()) * wm;
                    compensated_add(&mut gs, &mut errors[1], jtd);
                    let product = jtd * rw;
                    compensated_add(&mut ws, &mut errors[3], product);
                    errors[3] += jtd.mul_add(rw, -product);
                }
            }
            gl += errors[0];
            gs += errors[1];
            wl += errors[2];
            ws += errors[3];
            let scale = gl.val().max(gs.val());
            if scale > 0.0 {
                let l = gl / scale;
                let r = gs / scale;
                // (wl*gl + wl*gs - gl*ws)/(gl+gs); preserve a small equal-RW
                // residual instead of rounding HBR to one before subtraction.
                let mut weights = s
                    .drc_obligors
                    .iter()
                    .filter(|o| o.bucket_id == bucket)
                    .map(|o| o.default_risk_weight);
                let first = weights.next().unwrap_or(0.0);
                if weights.all(|rw| rw == first) {
                    drc += (gl * (l / (l + r))) * first;
                    continue;
                }
                let product = ws * l;
                let error = (-ws).mul_add(l, product);
                let difference = wl.mul_add(r, -product) + error;
                let numerator = wl.mul_add(l, difference);
                let charge = numerator / (l + r);
                *nondiff |= charge.val() == 0.0;
                drc += charge.max_val(T::zero());
            }
        }
    }
    let rrao = s
        .exotic_residual_notionals
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a + x.abs())
        * 0.01
        + s.other_residual_notionals
            .iter()
            .copied()
            .fold(T::zero(), |a, x| a + x.abs())
            * 0.001;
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
    let k_len = s.position_weights.len();
    let mults: [f64; 5] = [1.0, 1.0, 2.0, 2.0, 6.0];
    let mut h = [T::zero(); 5];
    let mut h_grad = vec![[0.0_f64; 5]; k_len];
    let mut p: Vec<(usize, T)> = Vec::new();
    for i in 0..5 {
        let scen = &s.horizon_scenario_pnls[i];
        if scen.is_empty() {
            continue;
        }
        p.clear();
        p.extend(scen.iter().enumerate().map(|(idx, r)| {
            let pnl = r
                .iter()
                .zip(&s.position_weights)
                .map(|(x, w)| *x * *w)
                .fold(T::zero(), |a, z| a + z);
            (idx, pnl)
        }));
        p.sort_by(|a, b| a.1.val().total_cmp(&b.1.val()));
        let alpha_m = (1.0 - s.confidence) * p.len() as f64;
        let whole = (alpha_m.floor() as usize).min(p.len());
        let rem = alpha_m - whole as f64;
        let inv_alpha_m = 1.0 / alpha_m;
        let rem_over_alpha = rem / alpha_m;
        let mut es_i = T::zero();
        for &(idx, pnl) in p.iter().take(whole) {
            es_i -= pnl * inv_alpha_m;
            for (k, x) in scen[idx].iter().enumerate().take(k_len) {
                h_grad[k][i] -= x.val() * inv_alpha_m;
            }
        }
        if whole < p.len() && rem > 0.0 {
            let (idx, pnl) = p[whole];
            es_i -= pnl * rem_over_alpha;
            for (k, x) in scen[idx].iter().enumerate().take(k_len) {
                h_grad[k][i] -= x.val() * rem_over_alpha;
            }
        }
        h[i] = es_i;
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
            g += mults[i] * h[i].val() * h_grad[k][i] / denom;
        }
        marginal_es[k] = g;
        euler_component_es[k] = s.position_weights[k].val() * g;
    }
    FrtbImaReport {
        horizon_es: h,
        liquidity_adjusted_es: liq,
        total_ima_capital: liq + s.ses_addon,
        marginal_es,
        euler_component_es,
    }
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
        let mut non_differentiable = false;
        let report = checked_frtb_report(compute_frtb_sa_inner(s, &mut non_differentiable))?;
        Ok(FrtbSaDiagnosticsV16 {
            report,
            non_differentiable,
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
        let mut nondiff = false;
        for rows in &s.horizon_scenario_pnls {
            let mut pnls = Vec::with_capacity(rows.len());
            for row in rows {
                if row.len() != s.position_weights.len() {
                    return Err(FrtbSaError::InvalidDimension("IMA row".into()));
                }
                validate_vec(row, "IMA scenarios")?;
                let pnl = row
                    .iter()
                    .zip(&s.position_weights)
                    .fold(T::zero(), |a, (&x, &w)| a + x * w);
                validate_vec(&[pnl], "IMA scenario P&L")?;
                pnls.push(pnl.val());
            }
            pnls.sort_by(f64::total_cmp);
            let tail = (1.0 - s.confidence) * pnls.len() as f64;
            if !rows.is_empty() && tail == 0.0 {
                return Err(FrtbSaError::InvalidParameter(
                    "unrepresentable IMA tail".into(),
                ));
            }
            let i = tail.floor() as usize;
            if i > 0 && i < pnls.len() && pnls[i - 1] == pnls[i] {
                nondiff = true;
            }
            if tail.fract() > 0.0 && i + 1 < pnls.len() && pnls[i] == pnls[i + 1] {
                nondiff = true;
            }
        }
        let report = compute_frtb_ima(s);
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
        let bi = s.interest_lease_dividend_component + s.services_component + s.financial_component;
        let bic = bi.min_val(T::one()) * 0.12
            + (bi - T::one())
                .max_val(T::zero())
                .min_val(T::from_f64(29.0))
                * 0.15
            + (bi - 30.0).max_val(T::zero()) * 0.18;
        if bic.val() == 0.0 && s.average_annual_operational_loss.val() > 0.0 {
            return Err(FrtbSaError::InvalidParameter(
                "loss with zero business indicator".into(),
            ));
        }
        let mut nondiff = bi.val() == 0.0 || bi.val() == 1.0 || bi.val() == 30.0;
        let ilm = if bic.val() == 0.0 {
            T::one()
        } else {
            let ratio = s.average_annual_operational_loss * 15.0 / bic;
            let power = if ratio.val() == 0.0 {
                nondiff = true;
                T::zero()
            } else {
                ratio.powf(0.8)
            };
            (T::from_f64(std::f64::consts::E - 1.0) + power).ln()
        };
        let capital = bic * ilm;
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
            let entry =
                groups
                    .entry(key)
                    .or_insert((T::zero(), x.bucket_id, x.default_risk_weight));
            if entry.1 != x.bucket_id || entry.2 != x.default_risk_weight {
                return Err(FrtbSaError::InvalidParameter(
                    "inconsistent netting metadata".into(),
                ));
            }
            entry.0 += signed;
        }
        let mut obligors = Vec::new();
        for (_, (net, bucket_id, rw)) in groups {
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
