use ql_ad::{Real, ScaledJetCoeff};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const FRTB_SBM_QCCP_VERSION_V17: &str = "v17.0";
pub const FRTB_SBM_PROOF_SCOPE_V17: &str = "frtb_sbm_mar21_mar23_cre54_nfra_order4_v17";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbSbmScenarioV17 {
    Low,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbSbmRiskClassV17 {
    Girr,
    CsrNonSec,
    Equity,
    Commodity,
    Fx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbSbmRiskTypeV17 {
    Delta,
    Vega,
    Curvature,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbSbmRegulatoryProfileV17 {
    BaselMar21,
    NfraOrder4Annex14V17,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QccpRegulatoryProfileV17 {
    BaselCre54,
    NfraOrder4Annex10V17,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmInterBucketCorrelationV17<T: Real = f64> {
    pub risk_class: FrtbSbmRiskClassV17,
    pub left_bucket: u32,
    pub right_bucket: u32,
    pub rho: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmBucketV17<T: Real = f64> {
    pub risk_class: FrtbSbmRiskClassV17,
    pub bucket_id: u32,
    pub delta_sensitivities: Vec<T>,
    pub delta_risk_weights: Vec<f64>,
    pub vega_sensitivities: Vec<T>,
    pub vega_risk_weights: Vec<f64>,
    pub curvature_up_pnl: Vec<T>,
    pub curvature_down_pnl: Vec<T>,
    pub curvature_shock_weights: Vec<f64>,
    pub intra_bucket_corr: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmSpecV17<T: Real = f64> {
    pub profile: FrtbSbmRegulatoryProfileV17,
    pub buckets: Vec<FrtbSbmBucketV17<T>>,
    pub inter_bucket_corr: Vec<FrtbSbmInterBucketCorrelationV17<T>>,
    pub exotic_residual_notionals: Vec<T>,
    pub other_residual_notionals: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbSbmKinkKindV17 {
    CurvaturePositivePartBoundary,
    CurvaturePsiBoundary,
    CurvatureScenarioTie,
    DeltaVegaFallbackBranch,
    RadicandFloorBoundary,
    ScenarioChargeTie,
    CorrelationScenarioBranch,
    RraoZeroNotionalBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrtbSbmKinkV17 {
    pub scenario: Option<FrtbSbmScenarioV17>,
    pub risk_class: Option<FrtbSbmRiskClassV17>,
    pub bucket_id: Option<u32>,
    pub risk_type: Option<FrtbSbmRiskTypeV17>,
    pub factor_index: Option<usize>,
    pub kind: FrtbSbmKinkKindV17,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmScenarioChargeV17<T: Real = f64> {
    pub delta: T,
    pub vega: T,
    pub curvature: T,
    pub total: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbRraoReportV17<T: Real = f64> {
    pub exotic_residual_charge: T,
    pub other_residual_charge: T,
    pub total: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmReportV17<T: Real = f64> {
    pub profile: FrtbSbmRegulatoryProfileV17,
    pub low: FrtbSbmScenarioChargeV17<T>,
    pub medium: FrtbSbmScenarioChargeV17<T>,
    pub high: FrtbSbmScenarioChargeV17<T>,
    pub charge: T,
    pub rrao: FrtbRraoReportV17<T>,
    pub non_differentiable: bool,
    pub kinks: Vec<FrtbSbmKinkV17>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QccpSubAccountIdentityV17 {
    Client,
    House,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QccpClientProtectionV17 {
    Protected,
    Unprotected,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpAccountEadV17<T: Real = f64> {
    pub account_id: String,
    pub member_id: String,
    pub identity: QccpSubAccountIdentityV17,
    pub ead: T,
    pub client_protection: Option<QccpClientProtectionV17>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpDefaultFundV17<T: Real = f64> {
    pub member_id: String,
    pub member_prefunded: T,
    pub ccp_own_prefunded: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpSpecV17<T: Real = f64> {
    pub profile: QccpRegulatoryProfileV17,
    pub accounts: Vec<QccpAccountEadV17<T>>,
    pub default_funds: Vec<QccpDefaultFundV17<T>>,
    pub non_qccp_cap: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpMemberChargeV17<T: Real = f64> {
    pub account_id: String,
    pub member_id: String,
    pub identity: QccpSubAccountIdentityV17,
    pub ead: T,
    pub trade_exposure_risk_weight: T,
    pub trade_exposure_capital: T,
    pub default_fund_capital: T,
    pub k_cm: T,
    pub cap_applied: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpReportV17<T: Real = f64> {
    pub profile: QccpRegulatoryProfileV17,
    pub k_ccp: T,
    pub members: Vec<QccpMemberChargeV17<T>>,
    pub total_trade_exposure_capital: T,
    pub total_default_fund_capital: T,
    pub uncapped_k_cm: T,
    pub total_k_cm: T,
    pub non_qccp_cap: Option<T>,
    pub cap_applied: bool,
    pub non_differentiable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FrtbSbmQccpErrorV17 {
    InvalidDimension(String),
    NonFiniteInput(String),
    InvalidCorrelation(String),
    InvalidParameter(String),
    InvalidQccp(String),
    Numerical(String),
}

impl fmt::Display for FrtbSbmQccpErrorV17 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, msg) = match self {
            Self::InvalidDimension(s) => ("InvalidDimension", s),
            Self::NonFiniteInput(s) => ("NonFiniteInput", s),
            Self::InvalidCorrelation(s) => ("InvalidCorrelation", s),
            Self::InvalidParameter(s) => ("InvalidParameter", s),
            Self::InvalidQccp(s) => ("InvalidQccp", s),
            Self::Numerical(s) => ("Numerical", s),
        };
        write!(f, "{name}: {msg}")
    }
}
impl std::error::Error for FrtbSbmQccpErrorV17 {}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSbmQccpReportV17<T: Real = f64> {
    pub sbm: FrtbSbmReportV17<T>,
    pub qccp: Option<QccpReportV17<T>>,
    pub bilateral_capital: T,
    pub qccp_capital: Option<T>,
    pub total_capital: T,
}

#[inline]
pub fn scenario_correlation_v17<T: Real>(rho: T, scenario: FrtbSbmScenarioV17) -> T {
    match scenario {
        FrtbSbmScenarioV17::Low => {
            let a = rho * 2.0 - 1.0;
            let b = rho * 0.75;
            if a.val() >= b.val() { a } else { b }
        }
        FrtbSbmScenarioV17::Medium => rho,
        FrtbSbmScenarioV17::High => {
            let a = rho * 1.25;
            if a.val() <= 1.0 { a } else { T::one() }
        }
    }
}

#[inline]
pub fn psi_v17<T: Real>(x: T, y: T) -> T {
    if x.val() < 0.0 && y.val() < 0.0 {
        T::zero()
    } else {
        T::one()
    }
}

#[doc(hidden)]
pub fn profile_multiplier(profile: FrtbSbmRegulatoryProfileV17, class: FrtbSbmRiskClassV17) -> f64 {
    match (profile, class) {
        (FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17, FrtbSbmRiskClassV17::Girr) => 0.75,
        (FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17, FrtbSbmRiskClassV17::CsrNonSec) => 0.85,
        _ => 1.0,
    }
}

fn push_kink(
    kinks: &mut Vec<FrtbSbmKinkV17>,
    scenario: Option<FrtbSbmScenarioV17>,
    class: Option<FrtbSbmRiskClassV17>,
    bucket: Option<u32>,
    risk_type: Option<FrtbSbmRiskTypeV17>,
    factor: Option<usize>,
    kind: FrtbSbmKinkKindV17,
) {
    kinks.push(FrtbSbmKinkV17 {
        scenario,
        risk_class: class,
        bucket_id: bucket,
        risk_type,
        factor_index: factor,
        kind,
    });
}

fn finite_vec<T: Real>(xs: &[T], what: &str) -> Result<(), FrtbSbmQccpErrorV17> {
    if xs.iter().all(Real::all_lanes_finite) {
        Ok(())
    } else {
        Err(FrtbSbmQccpErrorV17::NonFiniteInput(what.into()))
    }
}

fn validate_corr_matrix<T: Real>(corr: &[T], n: usize) -> Result<(), FrtbSbmQccpErrorV17> {
    let want = n.checked_mul(n).ok_or_else(|| {
        FrtbSbmQccpErrorV17::InvalidDimension("correlation dimension overflow".into())
    })?;
    if corr.len() != want {
        return Err(FrtbSbmQccpErrorV17::InvalidDimension(format!(
            "intra correlation has {}, expected {want}",
            corr.len()
        )));
    }
    finite_vec(corr, "intra-bucket correlation")?;
    for i in 0..n {
        if corr[i * n + i].val() != 1.0 {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "correlation diagonal must equal one".into(),
            ));
        }
        for j in 0..i {
            if (corr[i * n + j].val() - corr[j * n + i].val()).abs() > 1e-12 {
                return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                    "correlation matrix is not symmetric".into(),
                ));
            }
        }
    }
    // A Cholesky test is deterministic and catches non-PSD matrices without
    // imposing a dimension limit.  Tiny negative pivots are not PSD.
    let mut l = vec![0.0; want];
    for i in 0..n {
        for j in 0..=i {
            let mut x = corr[i * n + j].val();
            for k in 0..j {
                x -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if x < -1e-12 {
                    return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                        "correlation matrix is not PSD".into(),
                    ));
                }
                l[i * n + j] = x.max(0.0).sqrt();
            } else if l[j * n + j] > 0.0 {
                l[i * n + j] = x / l[j * n + j];
            }
        }
    }
    Ok(())
}

fn validate_sbm_spec<T: Real>(spec: &FrtbSbmSpecV17<T>) -> Result<(), FrtbSbmQccpErrorV17> {
    let mut seen = BTreeSet::new();
    for b in &spec.buckets {
        if !seen.insert((b.risk_class, b.bucket_id)) {
            return Err(FrtbSbmQccpErrorV17::InvalidParameter(
                "duplicate bucket".into(),
            ));
        }
        let n = b.delta_sensitivities.len();
        if b.delta_risk_weights.len() != n
            || b.curvature_up_pnl.len() != n
            || b.curvature_down_pnl.len() != n
            || b.curvature_shock_weights.len() != n
        {
            return Err(FrtbSbmQccpErrorV17::InvalidDimension(format!(
                "bucket {} factor lengths differ",
                b.bucket_id
            )));
        }
        let m = b.vega_sensitivities.len();
        if b.vega_risk_weights.len() != m || (m != 0 && m != n && m != 1) {
            return Err(FrtbSbmQccpErrorV17::InvalidDimension(format!(
                "bucket {} vega dimensions invalid",
                b.bucket_id
            )));
        }
        if !(n == 0 && m == 1 && b.intra_bucket_corr.len() == 1) {
            validate_corr_matrix(&b.intra_bucket_corr, n)?;
        } else if b.intra_bucket_corr[0].val() != 1.0 || !b.intra_bucket_corr[0].all_lanes_finite()
        {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "single-factor vega correlation must equal one".into(),
            ));
        }
        finite_vec(&b.delta_sensitivities, "delta sensitivities")?;
        finite_vec(&b.vega_sensitivities, "vega sensitivities")?;
        finite_vec(&b.curvature_up_pnl, "curvature up pnl")?;
        finite_vec(&b.curvature_down_pnl, "curvature down pnl")?;
        for (name, xs) in [
            ("delta risk weights", &b.delta_risk_weights),
            ("vega risk weights", &b.vega_risk_weights),
            ("curvature shock weights", &b.curvature_shock_weights),
        ] {
            if xs.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(FrtbSbmQccpErrorV17::InvalidParameter(name.into()));
            }
        }
    }
    let mut corr_seen = BTreeSet::new();
    for c in &spec.inter_bucket_corr {
        if !c.rho.all_lanes_finite() || !(-1.0..=1.0).contains(&c.rho.val()) {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "invalid inter-bucket correlation".into(),
            ));
        }
        if c.left_bucket == c.right_bucket {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "inter-bucket diagonal is not permitted".into(),
            ));
        }
        let key = (
            c.risk_class,
            c.left_bucket.min(c.right_bucket),
            c.left_bucket.max(c.right_bucket),
        );
        if !corr_seen.insert(key) {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "duplicate or reversed inter-bucket correlation".into(),
            ));
        }
        if !seen.contains(&(c.risk_class, c.left_bucket))
            || !seen.contains(&(c.risk_class, c.right_bucket))
        {
            return Err(FrtbSbmQccpErrorV17::InvalidCorrelation(
                "inter-bucket key has no matching bucket".into(),
            ));
        }
    }
    finite_vec(&spec.exotic_residual_notionals, "exotic residual notionals")?;
    finite_vec(&spec.other_residual_notionals, "other residual notionals")?;
    Ok(())
}

#[doc(hidden)]
pub fn power_two_scale(max_abs: f64) -> f64 {
    if max_abs == 0.0 {
        return 1.0;
    }
    let e = max_abs.log2().floor().clamp(-1074.0, 1023.0) as i32;
    let s = 2.0_f64.powi(e);
    if s == 0.0 || !s.is_finite() {
        max_abs
    } else {
        s
    }
}

/// Exact power-of-two scaling handling subnormal inputs without reciprocal overflow/underflow.
#[inline]
fn sbm_scalbn(mut x: f64, mut exp: i32) -> f64 {
    if exp > 1023 {
        x *= f64::from_bits(2046_u64 << 52);
        exp -= 1023;
    } else if exp < -1022 {
        x *= f64::from_bits(54_u64 << 52); // 2^-969
        exp += 969;
    }
    x * f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn pair_index(n: usize, i: usize, j: usize) -> usize {
    i * n - i * (i + 1) / 2 + j - i - 1
}
fn pair_from_index(n: usize, k: usize) -> (usize, usize) {
    if n < 2 {
        return (0, 0);
    }
    let a = (2 * n - 1) as f64;
    let mut i = ((a - (a * a - 8.0 * k as f64).max(0.0).sqrt()) * 0.5).floor() as usize;
    i = i.min(n - 2);
    while i + 1 < n - 1 && k >= (i + 1) * n - (i + 1) * (i + 2) / 2 {
        i += 1;
    }
    let offset = i * n - i * (i + 1) / 2;
    (i, i + 1 + k.saturating_sub(offset))
}

/// Lift `sqrt(sum d_i^2 + 2 sum c_ij p_i p_j)` directly on unscaled inputs using
/// exponent-separated `ScaledJetCoeff` partials so tiny/huge scales never overflow AD lanes.
fn mixed_root<T: Real>(
    diag: &[T],
    pair: &[T],
    coeff: &[T],
) -> Result<(T, f64), FrtbSbmQccpErrorV17> {
    let n = diag.len();
    if n != pair.len() {
        return Err(FrtbSbmQccpErrorV17::InvalidDimension(
            "quadratic vectors differ".into(),
        ));
    }
    if n == 0 {
        return Ok((T::zero(), 0.0));
    }
    let max_abs = diag
        .iter()
        .chain(pair)
        .map(|x| x.val().abs())
        .fold(0.0_f64, f64::max);
    if !max_abs.is_finite() {
        return Err(FrtbSbmQccpErrorV17::NonFiniteInput(
            "quadratic input".into(),
        ));
    }
    if max_abs == 0.0 {
        return Ok((T::zero(), 0.0));
    }

    let exp = ScaledJetCoeff::from_f64(max_abs).exp2 as i32;
    let d_hat: Vec<f64> = diag.iter().map(|x| sbm_scalbn(x.val(), -exp)).collect();
    let p_hat: Vec<f64> = pair.iter().map(|x| sbm_scalbn(x.val(), -exp)).collect();

    let mut q_hat = 0.0_f64;
    for &z in &d_hat {
        q_hat += z * z;
    }
    let mut p_idx = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            q_hat += 2.0 * coeff[p_idx].val() * p_hat[i] * p_hat[j];
            p_idx += 1;
        }
    }
    if !q_hat.is_finite() {
        return Err(FrtbSbmQccpErrorV17::Numerical(
            "non-finite quadratic value".into(),
        ));
    }
    if q_hat <= 0.0 {
        return Ok((T::zero(), q_hat));
    }

    let r_hat = q_hat.sqrt();
    let k0 = sbm_scalbn(r_hat, exp);
    if !k0.is_finite() || k0 == 0.0 {
        return Err(FrtbSbmQccpErrorV17::Numerical(
            "non-finite quadratic root".into(),
        ));
    }

    let coeff_active = coeff.iter().any(Real::has_nonzero_derivative_lanes);
    if !coeff_active
        && !diag.iter().any(Real::has_nonzero_derivative_lanes)
        && !pair.iter().any(Real::has_nonzero_derivative_lanes)
    {
        return Ok((T::from_f64(k0), q_hat));
    }

    let extra = if coeff_active { coeff.len() } else { 0 };
    let mut inputs = Vec::with_capacity(2 * n + extra);
    inputs.extend_from_slice(diag);
    inputs.extend_from_slice(pair);
    if coeff_active {
        inputs.extend_from_slice(coeff);
    }

    // Dimensionless scaled first derivatives k_hat[a] = (dQ_hat / d x_hat_a) / (2 * r_hat):
    // - for a < 2*n: dK / d x_a = k_hat[a] (scale-invariant, exp2 shift = 0)
    // - for a >= 2*n: dK / d c_k = 2^exp * k_hat[a] (exp2 shift = +exp)
    let mut k_hat = vec![0.0_f64; 2 * n + extra];
    for a in 0..n {
        k_hat[a] = d_hat[a] / r_hat;
    }
    for i in 0..n {
        let mut s = 0.0_f64;
        for (j, &pj) in p_hat.iter().enumerate() {
            if j != i {
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                s += coeff[pair_index(n, lo, hi)].val() * pj;
            }
        }
        k_hat[n + i] = s / r_hat;
    }
    if coeff_active {
        for k in 0..coeff.len() {
            let (i, j) = pair_from_index(n, k);
            k_hat[2 * n + k] = (p_hat[i] * p_hat[j]) / r_hat;
        }
    }

    let exp_i64 = i64::from(exp);
    let grad = |a: usize| {
        let c = ScaledJetCoeff::from_f64(k_hat[a]);
        if a < 2 * n { c } else { c.scale_exp2(exp_i64) }
    };
    let hess = |a: usize, b: usize| {
        if a < 2 * n && b < 2 * n {
            let half_h = if a < n && b < n {
                if a == b { 1.0 } else { 0.0 }
            } else if a >= n && b >= n {
                let i = a - n;
                let j = b - n;
                if i == j {
                    0.0
                } else {
                    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                    coeff[pair_index(n, lo, hi)].val()
                }
            } else {
                0.0
            };
            ScaledJetCoeff::from_f64((half_h - k_hat[a] * k_hat[b]) / r_hat).scale_exp2(-exp_i64)
        } else if a >= 2 * n && b >= 2 * n {
            ScaledJetCoeff::from_f64(-(k_hat[a] * k_hat[b]) / r_hat).scale_exp2(exp_i64)
        } else {
            let (v_idx, c_idx) = if a < 2 * n {
                (a, b - 2 * n)
            } else {
                (b, a - 2 * n)
            };
            let half_h = if v_idx >= n {
                let i = v_idx - n;
                let (u, v) = pair_from_index(n, c_idx);
                if i == u {
                    p_hat[v]
                } else if i == v {
                    p_hat[u]
                } else {
                    0.0
                }
            } else {
                0.0
            };
            ScaledJetCoeff::from_f64((half_h - k_hat[a] * k_hat[b]) / r_hat)
        }
    };

    let out = T::lift_jet2_fn(&inputs, k0, grad, hess);
    if !out.all_lanes_finite() {
        return Err(FrtbSbmQccpErrorV17::Numerical(
            "non-finite quadratic lanes".into(),
        ));
    }
    Ok((out, q_hat))
}

fn scenario_corr<T: Real>(
    rho: T,
    scenario: FrtbSbmScenarioV17,
    kinks: &mut Vec<FrtbSbmKinkV17>,
    class: Option<FrtbSbmRiskClassV17>,
    bucket: Option<u32>,
    risk_type: Option<FrtbSbmRiskTypeV17>,
) -> T {
    if scenario == FrtbSbmScenarioV17::Low && (2.0 * rho.val() - 1.0) == 0.75 * rho.val()
        || scenario == FrtbSbmScenarioV17::High && 1.25 * rho.val() == 1.0
    {
        push_kink(
            kinks,
            Some(scenario),
            class,
            bucket,
            risk_type,
            None,
            FrtbSbmKinkKindV17::CorrelationScenarioBranch,
        );
    }
    scenario_correlation_v17(rho, scenario)
}

fn within<T: Real>(vars: &[T], coeff: &[T]) -> Result<(T, f64), FrtbSbmQccpErrorV17> {
    mixed_root(vars, vars, coeff)
}

fn inter_for<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
    class: FrtbSbmRiskClassV17,
    left: u32,
    right: u32,
    scenario: FrtbSbmScenarioV17,
    kinks: &mut Vec<FrtbSbmKinkV17>,
    risk_type: FrtbSbmRiskTypeV17,
) -> T {
    spec.inter_bucket_corr
        .iter()
        .find(|c| {
            c.risk_class == class
                && ((c.left_bucket == left && c.right_bucket == right)
                    || (c.left_bucket == right && c.right_bucket == left))
        })
        .map(|c| scenario_corr(c.rho, scenario, kinks, Some(class), None, Some(risk_type)))
        .unwrap_or_else(T::zero)
}

#[inline(never)]
fn class_delta_vega<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
    class: FrtbSbmRiskClassV17,
    scenario: FrtbSbmScenarioV17,
    risk_type: FrtbSbmRiskTypeV17,
    kinks: &mut Vec<FrtbSbmKinkV17>,
    nondiff: &mut bool,
) -> Result<T, FrtbSbmQccpErrorV17> {
    let mut rows: Vec<(u32, T, T)> = Vec::new();
    for b in spec.buckets.iter().filter(|b| b.risk_class == class) {
        let (sens, rw): (&[T], &[f64]) = match risk_type {
            FrtbSbmRiskTypeV17::Delta => (&b.delta_sensitivities, &b.delta_risk_weights),
            FrtbSbmRiskTypeV17::Vega => (&b.vega_sensitivities, &b.vega_risk_weights),
            _ => (&[], &[]),
        };
        if sens.is_empty() {
            continue;
        }
        let mult = profile_multiplier(spec.profile, class);
        let ws: Vec<T> = sens.iter().zip(rw).map(|(&x, &w)| x * (w * mult)).collect();
        let n = ws.len();
        let mut coeff = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                let c = if n == 1 {
                    T::one()
                } else {
                    scenario_corr(
                        b.intra_bucket_corr[i * n + j],
                        scenario,
                        kinks,
                        Some(class),
                        Some(b.bucket_id),
                        Some(risk_type),
                    )
                };
                coeff.push(c);
            }
        }
        let (kb, qv) = within(&ws, &coeff)?;
        if qv == 0.0 {
            *nondiff = true;
            push_kink(
                kinks,
                Some(scenario),
                Some(class),
                Some(b.bucket_id),
                Some(risk_type),
                None,
                FrtbSbmKinkKindV17::RadicandFloorBoundary,
            );
        }
        let s = ws.iter().copied().fold(T::zero(), |a, x| a + x);
        rows.push((b.bucket_id, kb, s));
    }
    if rows.is_empty() {
        return Ok(T::zero());
    }
    let mut diag = Vec::with_capacity(rows.len());
    let mut pair = Vec::with_capacity(rows.len());
    for (_, k, s) in &rows {
        diag.push(*k);
        pair.push(*s);
    }
    let mut coeff = Vec::with_capacity(rows.len().saturating_mul(rows.len().saturating_sub(1)) / 2);
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            coeff.push(inter_for(
                spec, class, rows[i].0, rows[j].0, scenario, kinks, risk_type,
            ));
        }
    }
    let (mut out, qv) = mixed_root(&diag, &pair, &coeff)?;
    if qv < 0.0 {
        *nondiff = true;
        push_kink(
            kinks,
            Some(scenario),
            Some(class),
            None,
            Some(risk_type),
            None,
            FrtbSbmKinkKindV17::DeltaVegaFallbackBranch,
        );
        let mut clamped = Vec::with_capacity(pair.len());
        for (i, s) in pair.iter().enumerate() {
            let k = diag[i].val();
            clamped.push(if s.val() > k {
                diag[i]
            } else if s.val() < -k {
                -diag[i]
            } else {
                *s
            });
        }
        out = mixed_root(&diag, &clamped, &coeff)?.0;
    }
    Ok(out)
}

#[inline(never)]
fn class_curvature<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
    class: FrtbSbmRiskClassV17,
    scenario: FrtbSbmScenarioV17,
    kinks: &mut Vec<FrtbSbmKinkV17>,
    nondiff: &mut bool,
) -> Result<T, FrtbSbmQccpErrorV17> {
    let mut rows: Vec<(u32, T, T, T)> = Vec::new();
    for b in spec.buckets.iter().filter(|b| b.risk_class == class) {
        let mult = profile_multiplier(spec.profile, class);
        let mut up = Vec::with_capacity(b.delta_sensitivities.len());
        let mut down = Vec::with_capacity(b.delta_sensitivities.len());
        for i in 0..b.delta_sensitivities.len() {
            let shock = b.curvature_shock_weights[i] * mult;
            let u = -b.curvature_up_pnl[i] + b.delta_sensitivities[i] * shock;
            let d = -b.curvature_down_pnl[i] - b.delta_sensitivities[i] * shock;
            if u.val() == 0.0 || d.val() == 0.0 {
                *nondiff = true;
                push_kink(
                    kinks,
                    Some(scenario),
                    Some(class),
                    Some(b.bucket_id),
                    Some(FrtbSbmRiskTypeV17::Curvature),
                    Some(i),
                    FrtbSbmKinkKindV17::CurvaturePositivePartBoundary,
                );
            }
            up.push(u);
            down.push(d);
        }
        let mut bucket_charge =
            |xs: &[T], kinks: &mut Vec<FrtbSbmKinkV17>| -> Result<(T, f64), FrtbSbmQccpErrorV17> {
                let n = xs.len();
                let mut coeff = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
                for i in 0..n {
                    for j in (i + 1)..n {
                        let rho = if n == 1 {
                            T::one()
                        } else {
                            scenario_corr(
                                b.intra_bucket_corr[i * n + j],
                                scenario,
                                kinks,
                                Some(class),
                                Some(b.bucket_id),
                                Some(FrtbSbmRiskTypeV17::Curvature),
                            )
                        };
                        let psi = psi_v17(xs[i], xs[j]);
                        if (xs[i].val() < 0.0 && xs[j].val() == 0.0)
                            || (xs[j].val() < 0.0 && xs[i].val() == 0.0)
                        {
                            *nondiff = true;
                            push_kink(
                                kinks,
                                Some(scenario),
                                Some(class),
                                Some(b.bucket_id),
                                Some(FrtbSbmRiskTypeV17::Curvature),
                                None,
                                FrtbSbmKinkKindV17::CurvaturePsiBoundary,
                            );
                        }
                        coeff.push(rho * rho * psi);
                    }
                }
                let diag: Vec<T> = xs
                    .iter()
                    .map(|&x| if x.val() > 0.0 { x } else { T::zero() })
                    .collect();
                mixed_root(&diag, xs, &coeff)
            };
        let (kup, _) = bucket_charge(&up, kinks)?;
        let (kdown, _) = bucket_charge(&down, kinks)?;
        let sup = up.iter().copied().fold(T::zero(), |a, x| a + x);
        let sdown = down.iter().copied().fold(T::zero(), |a, x| a + x);
        let selected = if kup.val() > kdown.val() {
            (kup, sup)
        } else if kdown.val() > kup.val() {
            (kdown, sdown)
        } else {
            *nondiff = true;
            push_kink(
                kinks,
                Some(scenario),
                Some(class),
                Some(b.bucket_id),
                Some(FrtbSbmRiskTypeV17::Curvature),
                None,
                FrtbSbmKinkKindV17::CurvatureScenarioTie,
            );
            if sup.val() > sdown.val() {
                (kup, sup)
            } else {
                (kdown, sdown)
            }
        };
        rows.push((b.bucket_id, selected.0, selected.1, selected.1));
    }
    if rows.is_empty() {
        return Ok(T::zero());
    }
    let diag: Vec<T> = rows.iter().map(|r| r.1).collect();
    let pair: Vec<T> = rows.iter().map(|r| r.2).collect();
    let mut coeff = Vec::with_capacity(rows.len().saturating_mul(rows.len().saturating_sub(1)) / 2);
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let gamma = inter_for(
                spec,
                class,
                rows[i].0,
                rows[j].0,
                scenario,
                kinks,
                FrtbSbmRiskTypeV17::Curvature,
            );
            let p = psi_v17(rows[i].2, rows[j].2);
            if (rows[i].2.val() < 0.0 && rows[j].2.val() == 0.0)
                || (rows[j].2.val() < 0.0 && rows[i].2.val() == 0.0)
            {
                *nondiff = true;
                push_kink(
                    kinks,
                    Some(scenario),
                    Some(class),
                    None,
                    Some(FrtbSbmRiskTypeV17::Curvature),
                    None,
                    FrtbSbmKinkKindV17::CurvaturePsiBoundary,
                );
            }
            coeff.push(gamma * gamma * p);
        }
    }
    let (out, qv) = mixed_root(&diag, &pair, &coeff)?;
    if qv == 0.0 {
        *nondiff = true;
        push_kink(
            kinks,
            Some(scenario),
            Some(class),
            None,
            Some(FrtbSbmRiskTypeV17::Curvature),
            None,
            FrtbSbmKinkKindV17::RadicandFloorBoundary,
        );
    }
    Ok(out)
}

#[inline(never)]
fn scenario_charge<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
    scenario: FrtbSbmScenarioV17,
    kinks: &mut Vec<FrtbSbmKinkV17>,
    nondiff: &mut bool,
) -> Result<Box<FrtbSbmScenarioChargeV17<T>>, FrtbSbmQccpErrorV17> {
    let mut d = T::zero();
    let mut v = T::zero();
    let mut c = T::zero();
    for class in [
        FrtbSbmRiskClassV17::Girr,
        FrtbSbmRiskClassV17::CsrNonSec,
        FrtbSbmRiskClassV17::Equity,
        FrtbSbmRiskClassV17::Commodity,
        FrtbSbmRiskClassV17::Fx,
    ] {
        d += class_delta_vega(
            spec,
            class,
            scenario,
            FrtbSbmRiskTypeV17::Delta,
            kinks,
            nondiff,
        )?;
        v += class_delta_vega(
            spec,
            class,
            scenario,
            FrtbSbmRiskTypeV17::Vega,
            kinks,
            nondiff,
        )?;
        c += class_curvature(spec, class, scenario, kinks, nondiff)?;
    }
    Ok(Box::new(FrtbSbmScenarioChargeV17 {
        delta: d,
        vega: v,
        curvature: c,
        total: d + v + c,
    }))
}

#[inline(never)]
pub fn try_compute_frtb_sbm_v17<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
) -> Result<FrtbSbmReportV17<T>, FrtbSbmQccpErrorV17> {
    ql_ad::TapeScope::rollback_on_err(|| try_compute_frtb_sbm_v17_inner(spec))
}

fn try_compute_frtb_sbm_v17_inner<T: Real>(
    spec: &FrtbSbmSpecV17<T>,
) -> Result<FrtbSbmReportV17<T>, FrtbSbmQccpErrorV17> {
    validate_sbm_spec(spec)?;
    let mut kinks = Vec::new();
    let mut nondiff = false;
    let low = scenario_charge(spec, FrtbSbmScenarioV17::Low, &mut kinks, &mut nondiff)?;
    let medium = scenario_charge(spec, FrtbSbmScenarioV17::Medium, &mut kinks, &mut nondiff)?;
    let high = scenario_charge(spec, FrtbSbmScenarioV17::High, &mut kinks, &mut nondiff)?;
    for sc in [low.as_ref(), medium.as_ref(), high.as_ref()] {
        if !sc.delta.all_lanes_finite()
            || !sc.vega.all_lanes_finite()
            || !sc.curvature.all_lanes_finite()
            || !sc.total.all_lanes_finite()
        {
            return Err(FrtbSbmQccpErrorV17::Numerical(
                "non-finite scenario output".into(),
            ));
        }
    }
    let (charge, ties) =
        if low.total.val() >= medium.total.val() && low.total.val() >= high.total.val() {
            (
                low.total,
                (low.total.val() == medium.total.val()) || (low.total.val() == high.total.val()),
            )
        } else if medium.total.val() >= high.total.val() {
            (medium.total, medium.total.val() == high.total.val())
        } else {
            (high.total, false)
        };
    if ties {
        nondiff = true;
        push_kink(
            &mut kinks,
            None,
            None,
            None,
            None,
            None,
            FrtbSbmKinkKindV17::ScenarioChargeTie,
        );
    }
    if kinks.iter().any(|k| {
        matches!(
            k.kind,
            FrtbSbmKinkKindV17::CorrelationScenarioBranch
                | FrtbSbmKinkKindV17::CurvaturePsiBoundary
        )
    }) {
        nondiff = true;
    }
    let mut exotic = T::zero();
    let mut other = T::zero();
    for x in &spec.exotic_residual_notionals {
        if x.val() == 0.0 {
            nondiff = true;
            push_kink(
                &mut kinks,
                None,
                None,
                None,
                None,
                None,
                FrtbSbmKinkKindV17::RraoZeroNotionalBoundary,
            );
        }
        exotic += x.abs() * 0.01;
    }
    for x in &spec.other_residual_notionals {
        if x.val() == 0.0 {
            nondiff = true;
            push_kink(
                &mut kinks,
                None,
                None,
                None,
                None,
                None,
                FrtbSbmKinkKindV17::RraoZeroNotionalBoundary,
            );
        }
        other += x.abs() * 0.001;
    }
    let rrao = FrtbRraoReportV17 {
        exotic_residual_charge: exotic,
        other_residual_charge: other,
        total: exotic + other,
    };
    if !charge.all_lanes_finite() || !rrao.total.all_lanes_finite() {
        return Err(FrtbSbmQccpErrorV17::Numerical(
            "non-finite SbM output".into(),
        ));
    }
    Ok(FrtbSbmReportV17 {
        profile: spec.profile,
        low: *low,
        medium: *medium,
        high: *high,
        charge,
        rrao,
        non_differentiable: nondiff,
        kinks,
    })
}

#[doc(hidden)]
pub fn qccp_rw(profile: QccpRegulatoryProfileV17) -> f64 {
    match profile {
        QccpRegulatoryProfileV17::BaselCre54 => 0.20,
        QccpRegulatoryProfileV17::NfraOrder4Annex10V17 => 0.15,
    }
}

#[inline]
pub(crate) fn exact_quotient<T: Real>(num: T, den: T) -> T {
    let a = num.val();
    let b = den.val();
    let val = a / b;
    if !val.is_finite() || !a.is_finite() || !b.is_finite() || b == 0.0 {
        return num / den;
    }
    if !num.has_nonzero_derivative_lanes() && !den.has_nonzero_derivative_lanes() {
        return T::from_f64(val);
    }
    // Scale numerator and denominator by exact powers of two so 1/b_hat, 1/b_hat^2,
    // and 1/b_hat^3 stay in [1, 8] with full 53-bit precision even when 1/b^3 would
    // be IEEE-754 subnormal or overflow/underflow.
    let exp_b = ScaledJetCoeff::from_f64(b).exp2 as i32;
    let b_hat = sbm_scalbn(b, -exp_b);
    let inv_b_hat = 1.0 / b_hat;
    let inv_b2_hat = inv_b_hat * inv_b_hat;
    let inv_b3_hat = inv_b2_hat * inv_b_hat;

    let (exp_a, a_hat) = if a == 0.0 {
        (0_i32, 0.0_f64)
    } else {
        let ea = ScaledJetCoeff::from_f64(a).exp2 as i32;
        (ea, sbm_scalbn(a, -ea))
    };

    let eb = i64::from(exp_b);
    let ea = i64::from(exp_a);
    let g_num = ScaledJetCoeff::from_f64(inv_b_hat).scale_exp2(-eb);
    let g_den = ScaledJetCoeff::from_f64(-a_hat * inv_b2_hat).scale_exp2(ea - 2 * eb);
    let h_ab = ScaledJetCoeff::from_f64(-inv_b2_hat).scale_exp2(-2 * eb);
    let h_bb = ScaledJetCoeff::from_f64(2.0 * a_hat * inv_b3_hat).scale_exp2(ea - 3 * eb);

    T::lift_jet2_fn(
        &[num, den],
        val,
        |idx| if idx == 0 { g_num } else { g_den },
        |i, j| match (i, j) {
            (0, 0) => ScaledJetCoeff::ZERO,
            (0, 1) | (1, 0) => h_ab,
            _ => h_bb,
        },
    )
}

#[inline(never)]
pub fn try_compute_qccp_v17<T: Real>(
    spec: &QccpSpecV17<T>,
) -> Result<QccpReportV17<T>, FrtbSbmQccpErrorV17> {
    ql_ad::TapeScope::rollback_on_err(|| try_compute_qccp_v17_inner(spec))
}

fn try_compute_qccp_v17_inner<T: Real>(
    spec: &QccpSpecV17<T>,
) -> Result<QccpReportV17<T>, FrtbSbmQccpErrorV17> {
    if spec.accounts.is_empty() {
        return Err(FrtbSbmQccpErrorV17::InvalidQccp(
            "at least one account is required".into(),
        ));
    }
    let mut account_ids = BTreeSet::new();
    let mut members = BTreeSet::new();
    for a in &spec.accounts {
        if a.account_id.is_empty()
            || a.member_id.is_empty()
            || !account_ids.insert(a.account_id.clone())
        {
            return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                "duplicate or empty account id".into(),
            ));
        }
        if !a.ead.all_lanes_finite() || a.ead.val() < 0.0 {
            return Err(FrtbSbmQccpErrorV17::InvalidQccp("invalid EAD".into()));
        }
        match (a.identity, a.client_protection) {
            (QccpSubAccountIdentityV17::House, None) => {}
            (QccpSubAccountIdentityV17::House, Some(_)) => {
                return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                    "house account cannot have client protection".into(),
                ));
            }
            (QccpSubAccountIdentityV17::Client, Some(_)) => {}
            (QccpSubAccountIdentityV17::Client, None) => {
                return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                    "client protection status is required".into(),
                ));
            }
        }
        members.insert(a.member_id.clone());
    }
    let mut funds = BTreeMap::new();
    let mut ccp: Option<T> = None;
    for d in &spec.default_funds {
        if !members.contains(&d.member_id) || funds.contains_key(&d.member_id) {
            return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                "default-fund rows must match unique members".into(),
            ));
        }
        if !d.member_prefunded.all_lanes_finite()
            || !d.ccp_own_prefunded.all_lanes_finite()
            || d.member_prefunded.val() < 0.0
            || d.ccp_own_prefunded.val() < 0.0
        {
            return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                "invalid default-fund resources".into(),
            ));
        }
        if let Some(ref x) = ccp {
            if x.val() != d.ccp_own_prefunded.val() {
                return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                    "CCP prefunded resource differs between rows".into(),
                ));
            }
        } else {
            ccp = Some(d.ccp_own_prefunded);
        }
        funds.insert(d.member_id.clone(), d.member_prefunded);
    }
    if funds.len() != members.len() {
        return Err(FrtbSbmQccpErrorV17::InvalidQccp(
            "each member needs exactly one default-fund row".into(),
        ));
    }
    let ccp_pref = ccp.unwrap_or_else(T::zero);
    let df_cm = funds.values().copied().fold(T::zero(), |a, x| a + x);
    let denom = ccp_pref + df_cm;
    if df_cm.val() > 0.0 && denom.val() <= 0.0 {
        return Err(FrtbSbmQccpErrorV17::InvalidQccp(
            "default-fund denominator is zero".into(),
        ));
    }
    let total_ead = spec
        .accounts
        .iter()
        .map(|a| a.ead)
        .fold(T::zero(), |a, x| a + x);
    let k_ccp = total_ead * (qccp_rw(spec.profile) * 0.08);
    let mut by_member: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, a) in spec.accounts.iter().enumerate() {
        by_member.entry(a.member_id.clone()).or_default().push(i);
    }
    let mut df_alloc = vec![T::zero(); spec.accounts.len()];
    let mut q_non_diff = false;
    for (m, idxs) in &by_member {
        let df = funds[m];
        let numerator = k_ccp * df;
        let member_ead = idxs
            .iter()
            .map(|&i| spec.accounts[i].ead)
            .fold(T::zero(), |a, x| a + x);
        let k_member = if denom.val() == 0.0 {
            T::zero()
        } else {
            let ratio = exact_quotient(numerator, denom);
            if !ratio.all_lanes_finite() {
                return Err(FrtbSbmQccpErrorV17::Numerical(
                    "non-finite default-fund ratio".into(),
                ));
            }
            let floor = df * 0.08 * 0.02;
            if ratio.val() >= floor.val() {
                if ratio.val() == floor.val() {
                    q_non_diff = true;
                }
                ratio
            } else {
                floor
            }
        };
        for &i in idxs {
            let share = if member_ead.val() > 0.0 {
                exact_quotient(spec.accounts[i].ead, member_ead)
            } else {
                q_non_diff = true;
                T::from_f64(1.0 / idxs.len() as f64)
            };
            df_alloc[i] = k_member * share;
        }
    }
    let mut charges = Vec::with_capacity(spec.accounts.len());
    let mut total_trade = T::zero();
    let mut total_df = T::zero();
    for (i, a) in spec.accounts.iter().enumerate() {
        let rw = match (a.identity, a.client_protection) {
            (QccpSubAccountIdentityV17::Client, Some(QccpClientProtectionV17::Unprotected)) => 0.04,
            _ => 0.02,
        };
        let trade = a.ead * (0.08 * rw);
        total_trade += trade;
        total_df += df_alloc[i];
        charges.push(QccpMemberChargeV17 {
            account_id: a.account_id.clone(),
            member_id: a.member_id.clone(),
            identity: a.identity,
            ead: a.ead,
            trade_exposure_risk_weight: T::from_f64(rw),
            trade_exposure_capital: trade,
            default_fund_capital: df_alloc[i],
            k_cm: trade + df_alloc[i],
            cap_applied: false,
        });
    }
    let uncapped = total_trade + total_df;
    let (total, cap_applied) = if let Some(cap) = spec.non_qccp_cap {
        if !cap.all_lanes_finite() || cap.val() < 0.0 {
            return Err(FrtbSbmQccpErrorV17::InvalidQccp(
                "invalid non-QCCP cap".into(),
            ));
        }
        if cap.val() < uncapped.val() {
            (cap, true)
        } else {
            if cap.val() == uncapped.val() {
                q_non_diff = true;
            }
            (uncapped, false)
        }
    } else {
        (uncapped, false)
    };
    if cap_applied {
        for c in &mut charges {
            c.cap_applied = true;
        }
    }
    if !k_ccp.all_lanes_finite()
        || !total_trade.all_lanes_finite()
        || !total_df.all_lanes_finite()
        || !uncapped.all_lanes_finite()
        || !total.all_lanes_finite()
        || charges.iter().any(|c| {
            !c.trade_exposure_capital.all_lanes_finite()
                || !c.default_fund_capital.all_lanes_finite()
                || !c.k_cm.all_lanes_finite()
        })
    {
        return Err(FrtbSbmQccpErrorV17::Numerical(
            "non-finite QCCP output".into(),
        ));
    }
    Ok(QccpReportV17 {
        profile: spec.profile,
        k_ccp,
        members: charges,
        total_trade_exposure_capital: total_trade,
        total_default_fund_capital: total_df,
        uncapped_k_cm: uncapped,
        total_k_cm: total,
        non_qccp_cap: spec.non_qccp_cap,
        cap_applied,
        non_differentiable: q_non_diff,
    })
}

pub fn try_compute_frtb_sbm_qccp_v17<T: Real>(
    sbm: &FrtbSbmSpecV17<T>,
    qccp: Option<&QccpSpecV17<T>>,
) -> Result<FrtbSbmQccpReportV17<T>, FrtbSbmQccpErrorV17> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let sbm_report = try_compute_frtb_sbm_v17(sbm)?;
        let bilateral = sbm_report.charge + sbm_report.rrao.total;
        let qreport = qccp.map(try_compute_qccp_v17).transpose()?;
        let qcap = qreport.as_ref().map(|q| bilateral + q.total_k_cm);
        let total = qcap.unwrap_or(bilateral);
        if !bilateral.all_lanes_finite()
            || qcap.as_ref().is_some_and(|x| !x.all_lanes_finite())
            || !total.all_lanes_finite()
        {
            return Err(FrtbSbmQccpErrorV17::Numerical(
                "non-finite combined capital".into(),
            ));
        }
        Ok(FrtbSbmQccpReportV17 {
            sbm: sbm_report,
            qccp: qreport,
            bilateral_capital: bilateral,
            qccp_capital: qcap,
            total_capital: total,
        })
    })
}

pub type FrtbSbmScenario = FrtbSbmScenarioV17;
pub type FrtbSbmRiskClass = FrtbSbmRiskClassV17;
pub type FrtbSbmRiskType = FrtbSbmRiskTypeV17;
pub type FrtbSbmRegulatoryProfile = FrtbSbmRegulatoryProfileV17;
pub type QccpRegulatoryProfile = QccpRegulatoryProfileV17;
pub type FrtbSbmInterBucketCorrelation<T = f64> = FrtbSbmInterBucketCorrelationV17<T>;
pub type FrtbSbmBucket<T = f64> = FrtbSbmBucketV17<T>;
pub type FrtbSbmSpec<T = f64> = FrtbSbmSpecV17<T>;
pub type FrtbSbmKinkKind = FrtbSbmKinkKindV17;
pub type FrtbSbmKink = FrtbSbmKinkV17;
pub type FrtbSbmScenarioCharge<T = f64> = FrtbSbmScenarioChargeV17<T>;
pub type FrtbRraoReport<T = f64> = FrtbRraoReportV17<T>;
pub type FrtbSbmReport<T = f64> = FrtbSbmReportV17<T>;
pub type QccpSubAccountIdentity = QccpSubAccountIdentityV17;
pub type QccpClientProtection = QccpClientProtectionV17;
pub type QccpAccountEad<T = f64> = QccpAccountEadV17<T>;
pub type QccpDefaultFund<T = f64> = QccpDefaultFundV17<T>;
pub type QccpSpec<T = f64> = QccpSpecV17<T>;
pub type QccpMemberCharge<T = f64> = QccpMemberChargeV17<T>;
pub type QccpReport<T = f64> = QccpReportV17<T>;
pub type FrtbSbmQccpError = FrtbSbmQccpErrorV17;
pub type FrtbSbmQccpReport<T = f64> = FrtbSbmQccpReportV17<T>;

pub use self::try_compute_frtb_sbm_qccp_v17 as try_compute_frtb_sbm_qccp;
pub use self::try_compute_frtb_sbm_v17 as try_compute_frtb_sbm;
pub use self::try_compute_qccp_v17 as try_compute_qccp;
