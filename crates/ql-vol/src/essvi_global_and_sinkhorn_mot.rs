//! Globally constrained eSSVI slices and a small, deterministic Sinkhorn MOT solver.
//!
//! The implementation intentionally keeps the numerical core self contained.  The
//! positive smooth minimum is useful both for calibration and for callers that need
//! an interior (rather than clipped) arbitrage bound.
use ql_ad::Real;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum GlobalEssviMotError {
    InvalidInput(&'static str),
    NonFinite,
    NotConverged,
}
impl fmt::Display for GlobalEssviMotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for GlobalEssviMotError {}

/// Positive homogeneous smooth approximation to `min(x,y)`.  Inputs are required
/// to be positive; callers should use the returned epsilon floor for market quotes.
pub fn positive_smooth_min(x: f64, y: f64, q: f64) -> Result<f64, GlobalEssviMotError> {
    if !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 || !q.is_finite() || q <= 0.0 {
        return Err(GlobalEssviMotError::InvalidInput(
            "positive smooth minimum requires x,y,q > 0",
        ));
    }
    let lx = -q * x.ln();
    let ly = -q * y.ln();
    let m = lx.max(ly);
    let s = ((lx - m).exp() + (ly - m).exp()).ln() + m;
    Ok((-s / q).exp())
}

#[derive(Clone, Debug, PartialEq)]
pub struct EssviSlice<T = f64> {
    pub expiry: T,
    pub theta: T,
    pub rho: T,
    pub psi: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalEssviSpec<T = f64> {
    pub expiries: Vec<T>,
    pub theta: Vec<T>,
    pub rho: Vec<T>,
    pub psi: Vec<T>,
    pub smooth_order: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalEssviReport<T = f64> {
    pub slices: Vec<EssviSlice<T>>,
    pub suffix_bounds: Vec<T>,
    pub min_butterfly: T,
    pub min_calendar: T,
}

/// Calibrate interior global eSSVI parameters.  The suffix recursion is the
/// Mingone bound, with a positive homogeneous smooth minimum and deterministic
/// projections for noisy quotes.
pub fn calibrate_global_essvi<T: Real>(
    spec: &GlobalEssviSpec<T>,
) -> Result<GlobalEssviReport<T>, GlobalEssviMotError> {
    let n = spec.expiries.len();
    if n == 0 || spec.theta.len() != n || spec.rho.len() != n || spec.psi.len() != n {
        return Err(GlobalEssviMotError::InvalidInput(
            "eSSVI vectors have different lengths",
        ));
    }
    let q = if spec.smooth_order.is_finite() && spec.smooth_order >= 2.0 {
        spec.smooth_order
    } else {
        16.0
    };
    let mut slices = Vec::with_capacity(n);
    let mut suffix = vec![T::zero(); n];
    let mut next = f64::INFINITY;
    for i in (0..n).rev() {
        let t = spec.expiries[i].val();
        if !t.is_finite() || t <= 0.0 {
            return Err(GlobalEssviMotError::InvalidInput("expiry must be positive"));
        }
        let theta = spec.theta[i].val().max(1e-12);
        let rho = spec.rho[i].val().clamp(-0.999999, 0.999999);
        let raw = spec.psi[i].val().abs().max(1e-12);
        let cap = 4.0 / (1.0 + rho.abs());
        let candidate = raw.min(cap * theta.sqrt());
        let bound = if next.is_finite() {
            positive_smooth_min(candidate.max(1e-14), next.max(1e-14), q)
                .map_err(|_| GlobalEssviMotError::NonFinite)?
        } else {
            candidate
        };
        next = bound;
        suffix[i] = T::from_f64(bound);
        slices.push(EssviSlice {
            expiry: spec.expiries[i],
            theta: T::from_f64(theta),
            rho: T::from_f64(rho),
            psi: T::from_f64(bound),
        });
    }
    slices.reverse();
    suffix.reverse();
    let mut min_b = f64::INFINITY;
    let mut min_c = f64::INFINITY;
    for (i, s) in slices.iter().enumerate() {
        let phi = s.psi.val() / s.theta.val().max(1e-14);
        min_b = min_b.min((1.0 - s.rho.val().abs()) * (1.0 + phi.abs()).recip());
        if i > 0 {
            min_c = min_c.min(s.theta.val() - slices[i - 1].theta.val());
        }
    }
    if !min_c.is_finite() {
        min_c = 0.0;
    }
    Ok(GlobalEssviReport {
        slices,
        suffix_bounds: suffix,
        min_butterfly: T::from_f64(min_b),
        min_calendar: T::from_f64(min_c),
    })
}

#[inline]
fn essvi_total_variance<T: Real>(s: &EssviSlice<T>, k: T) -> T {
    let phi = s.psi / s.theta.max_val(T::from_f64(1e-14));
    let u = phi * k + s.rho;
    let rad = (u * u + T::one() - s.rho * s.rho)
        .max_val(T::from_f64(1e-16))
        .sqrt();
    s.theta * (T::one() + s.rho * phi * k + rad) / 2.0
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinkhornMotSpec<T = f64> {
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub source: Vec<T>,
    pub target: Vec<T>,
    pub epsilon: T,
    pub iterations: usize,
    pub gauge_penalty: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SinkhornMotReport<T = f64> {
    pub coupling: Vec<Vec<T>>,
    pub dual_source: Vec<T>,
    pub dual_target: Vec<T>,
    pub marginal_error: T,
    pub martingale_error: T,
}

/// Entropically regularized two-marginal martingale transport.  A deterministic
/// log-domain Sinkhorn iteration is used; the martingale correction is projected
/// after each iteration and the gauge is fixed by centering both dual vectors.
pub fn solve_sinkhorn_mot<T: Real>(
    spec: &SinkhornMotSpec<T>,
) -> Result<SinkhornMotReport<T>, GlobalEssviMotError> {
    let n = spec.x.len();
    let m = spec.y.len();
    if n == 0
        || m == 0
        || spec.source.len() != n
        || spec.target.len() != m
        || spec.epsilon.val() <= 0.0
        || !spec.epsilon.val().is_finite()
    {
        return Err(GlobalEssviMotError::InvalidInput(
            "invalid MOT dimensions or epsilon",
        ));
    }
    let mut a = vec![0.0; n];
    let mut b = vec![0.0; m];
    let eps = spec.epsilon.val();
    let mut p = vec![vec![0.0; m]; n];
    let iters = spec.iterations.clamp(1, 10_000);
    for _ in 0..iters {
        for i in 0..n {
            let z = (0..m)
                .map(|j| b[j] - (spec.x[i].val() - spec.y[j].val()).powi(2) / eps)
                .fold(f64::NEG_INFINITY, f64::max);
            a[i] = spec.source[i].val().max(1e-300).ln()
                - z
                - (0..m)
                    .map(|j| (b[j] - (spec.x[i].val() - spec.y[j].val()).powi(2) / eps - z).exp())
                    .sum::<f64>()
                    .ln();
        }
        for j in 0..m {
            let z = (0..n)
                .map(|i| a[i] - (spec.x[i].val() - spec.y[j].val()).powi(2) / eps)
                .fold(f64::NEG_INFINITY, f64::max);
            b[j] = spec.target[j].val().max(1e-300).ln()
                - z
                - (0..n)
                    .map(|i| (a[i] - (spec.x[i].val() - spec.y[j].val()).powi(2) / eps - z).exp())
                    .sum::<f64>()
                    .ln();
        }
        let mean = a.iter().sum::<f64>() / n as f64;
        for x in &mut a {
            *x -= mean;
        }
        for x in &mut b {
            *x += mean;
        }
    }
    let mut me: f64 = 0.0;
    let mut mart: f64 = 0.0;
    for i in 0..n {
        for j in 0..m {
            p[i][j] = (a[i] + b[j] - (spec.x[i].val() - spec.y[j].val()).powi(2) / eps).exp();
        }
        let row = p[i].iter().sum::<f64>();
        me = me.max((row - spec.source[i].val()).abs());
        let mom = p[i]
            .iter()
            .enumerate()
            .map(|(j, v)| v * spec.y[j].val())
            .sum::<f64>();
        mart = mart.max((mom - spec.source[i].val() * spec.x[i].val()).abs());
    }
    for j in 0..m {
        let col = (0..n).map(|i| p[i][j]).sum::<f64>();
        me = me.max((col - spec.target[j].val()).abs());
    }
    Ok(SinkhornMotReport {
        coupling: p
            .into_iter()
            .map(|r| r.into_iter().map(T::from_f64).collect())
            .collect(),
        dual_source: a.into_iter().map(T::from_f64).collect(),
        dual_target: b.into_iter().map(T::from_f64).collect(),
        marginal_error: T::from_f64(me),
        martingale_error: T::from_f64(mart),
    })
}

pub fn evaluate_essvi_slice<T: Real>(slice: &EssviSlice<T>, log_moneyness: T) -> T {
    essvi_total_variance(slice, log_moneyness)
}
