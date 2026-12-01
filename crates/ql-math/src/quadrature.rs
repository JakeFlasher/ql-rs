use std::sync::LazyLock;

/// A Legendre rule either borrows an immutable cached array or owns a rule for
/// an uncommon order.  The cached orders are the ones used by the hot CMS/G2
/// paths, so those calls perform no root finding and no heap allocation.
pub enum GaussLegendreRule {
    Cached(&'static [f64], &'static [f64]),
    Owned(Vec<f64>, Vec<f64>),
}

impl GaussLegendreRule {
    pub fn nodes(&self) -> &[f64] {
        match self {
            Self::Cached(x, _) => x,
            Self::Owned(x, _) => x,
        }
    }
    pub fn weights(&self) -> &[f64] {
        match self {
            Self::Cached(_, w) => w,
            Self::Owned(_, w) => w,
        }
    }
}

#[inline]
fn legendre_p_and_dp(n: usize, z: f64) -> (f64, f64) {
    let mut p0 = 1.0;
    let mut p1 = z;
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    let dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
    (p1, dp)
}

fn compute_gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n.div_ceil(2) {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..32 {
            let (p1, dp) = legendre_p_and_dp(n, z);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        let (_, dp) = legendre_p_and_dp(n, z);
        let wi = 2.0 / ((1.0 - z * z) * dp * dp);
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    (x, w)
}

fn cached_rule<const N: usize>() -> ([f64; N], [f64; N]) {
    let (x, w) = compute_gauss_legendre(N);
    let mut xa = [0.0; N];
    let mut wa = [0.0; N];
    xa.copy_from_slice(&x);
    wa.copy_from_slice(&w);
    (xa, wa)
}

static GAUSS_LEGENDRE_16: LazyLock<([f64; 16], [f64; 16])> = LazyLock::new(cached_rule::<16>);
static GAUSS_LEGENDRE_24: LazyLock<([f64; 24], [f64; 24])> = LazyLock::new(cached_rule::<24>);
static GAUSS_LEGENDRE_32: LazyLock<([f64; 32], [f64; 32])> = LazyLock::new(cached_rule::<32>);

/// Nodes and weights for integrating polynomials of degree at most 2n−1 on
/// [-1,1] (up to floating-point error). A zero order yields an empty rule.
pub fn gauss_legendre(n: usize) -> GaussLegendreRule {
    match n {
        16 => {
            let (x, w) = &*GAUSS_LEGENDRE_16;
            GaussLegendreRule::Cached(&x[..], &w[..])
        }
        24 => {
            let (x, w) = &*GAUSS_LEGENDRE_24;
            GaussLegendreRule::Cached(&x[..], &w[..])
        }
        32 => {
            let (x, w) = &*GAUSS_LEGENDRE_32;
            GaussLegendreRule::Cached(&x[..], &w[..])
        }
        _ => {
            let (x, w) = compute_gauss_legendre(n);
            GaussLegendreRule::Owned(x, w)
        }
    }
}
