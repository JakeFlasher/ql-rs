use std::sync::LazyLock;

/// A Legendre rule either borrows an immutable cached array or owns a rule for
/// an uncommon order.  The cached orders are the ones used by the hot CMS/G2
/// paths, so those calls perform no root finding and no heap allocation.
pub enum GaussLegendreRule {
    Cached(&'static [f64], &'static [f64]),
    Owned(Vec<f64>, Vec<f64>),
}

impl GaussLegendreRule {
    fn cached<const N: usize>((x, w): &'static ([f64; N], [f64; N])) -> Self {
        Self::Cached(x, w)
    }

    /// Nodes and weights mapped to [0, 1], in the original order.
    pub fn unit_interval(&self) -> impl Iterator<Item = (f64, f64)> {
        self.nodes()
            .iter()
            .zip(self.weights())
            .map(|(&x, &w)| ((x + 1.) * 0.5, w * 0.5))
    }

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

static GAUSS_LEGENDRE_2: LazyLock<([f64; 2], [f64; 2])> = LazyLock::new(cached_rule::<2>);
static GAUSS_LEGENDRE_8: LazyLock<([f64; 8], [f64; 8])> = LazyLock::new(cached_rule::<8>);
static GAUSS_LEGENDRE_16: LazyLock<([f64; 16], [f64; 16])> = LazyLock::new(cached_rule::<16>);
static GAUSS_LEGENDRE_24: LazyLock<([f64; 24], [f64; 24])> = LazyLock::new(cached_rule::<24>);
static GAUSS_LEGENDRE_32: LazyLock<([f64; 32], [f64; 32])> = LazyLock::new(cached_rule::<32>);

/// Nodes and weights for integrating polynomials of degree at most 2n−1 on
/// [-1,1] (up to floating-point error). A zero order yields an empty rule.
pub fn gauss_legendre(n: usize) -> GaussLegendreRule {
    match n {
        2 => GaussLegendreRule::cached(&GAUSS_LEGENDRE_2),
        8 => GaussLegendreRule::cached(&GAUSS_LEGENDRE_8),
        16 => GaussLegendreRule::cached(&GAUSS_LEGENDRE_16),
        24 => GaussLegendreRule::cached(&GAUSS_LEGENDRE_24),
        32 => GaussLegendreRule::cached(&GAUSS_LEGENDRE_32),
        _ => {
            let (x, w) = compute_gauss_legendre(n);
            GaussLegendreRule::Owned(x, w)
        }
    }
}

/// Integral of `1 - exp(x)` on `[a,0]`, without the COS normalization.
/// Pass `a.exp_m1()` as the second argument.
#[inline]
pub fn cos_put_vk_zero_unscaled<T: ql_ad::Real>(a: T, exp_m1: T) -> T {
    if a.val() >= 0.0 {
        return T::zero();
    }
    if a.val() > -0.5 {
        a * a * crate::ou_moments::decay_moment2(-a)
    } else {
        exp_m1 - a
    }
}

/// Integral of `(1 - exp(x)) cos(om (x-a))` on `[a,0]` for a negative lower
/// limit and nonzero frequency. Pass `a.exp_m1()` and the cosine and sine of
/// `-om * a`. This form avoids subtracting two nearly equal payoff integrals.
#[inline]
pub fn cos_put_vk_phasor_unscaled<T: ql_ad::Real>(exp_m1: T, om: T, cos_ang: T, sin_ang: T) -> T {
    let one_minus_cos = if cos_ang.val() > 0.0 {
        (sin_ang * sin_ang) / (T::one() + cos_ang)
    } else {
        T::one() - cos_ang
    };
    (exp_m1 + one_minus_cos + sin_ang / om) / (T::one() + om * om)
}
