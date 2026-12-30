use crate::digital_american::discounted_cash;
use ql_ad::{Dual, Jet2Term, Real, ScaledJetCoeff};
use ql_instruments::{BarrierType, OptionType};

pub use ql_vol::lookback::BGK_BETA;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitoringFrequency {
    Continuous,
    /// Future observations after the contractual time-zero test.
    Discrete {
        observations: usize,
    },
}

impl MonitoringFrequency {
    pub(crate) fn has_future_checks(self) -> bool {
        !matches!(self, Self::Discrete { observations: 0 })
    }
    pub(crate) fn shift_per_sd(self) -> f64 {
        match self {
            Self::Discrete { observations } if observations > 0 => {
                BGK_BETA / (observations as f64).sqrt()
            }
            _ => 0.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrierOptionSpec<T: Real> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    pub rebate: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
    pub monitoring: MonitoringFrequency,
}

#[inline]
pub fn bgk_adjusted_barrier<T: Real>(
    spot: T,
    barrier: T,
    vol: T,
    expiry: T,
    observations: usize,
) -> T {
    if observations == 0 {
        return barrier;
    }
    let shift = vol * expiry.sqrt() * MonitoringFrequency::Discrete { observations }.shift_per_sd();
    if barrier.val() > spot.val() {
        barrier * shift.exp()
    } else if barrier.val() < spot.val() {
        barrier * (-shift).exp()
    } else {
        barrier
    }
}

fn frexp(x: f64) -> (f64, i64) {
    let (m, e) = ql_math::scaled_math::frexp(x);
    (m, i64::from(e))
}

fn scalbn(x: f64, n: i64) -> f64 {
    ql_math::scaled_math::scalbn(x, n.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

// A binary exponent is kept outside the double-double significand. In particular,
// small probabilities are not rounded before multiplying a cash amount or a Greek.
#[derive(Clone, Copy, Debug, Default)]
struct Wide {
    hi: f64,
    lo: f64,
    e: i64,
}

impl Wide {
    const ZERO: Self = Self {
        hi: 0.0,
        lo: 0.0,
        e: 0,
    };
    const ONE: Self = Self {
        hi: 0.5,
        lo: 0.0,
        e: 1,
    };

    fn new(hi: f64, lo: f64, e: i64) -> Self {
        let s = hi + lo;
        if s == 0.0 {
            return Self::ZERO;
        }
        if !s.is_finite() {
            return Self {
                hi: s,
                lo: 0.0,
                e: 0,
            };
        }
        let t = lo - (s - hi);
        let (m, shift) = frexp(s);
        Self {
            hi: m,
            lo: scalbn(t, -shift),
            e: e.saturating_add(shift),
        }
    }

    fn from(x: f64) -> Self {
        let (hi, e) = frexp(x);
        Self { hi, lo: 0.0, e }
    }

    fn pair(hi: f64, lo: f64) -> Self {
        Self::new(hi, lo, 0)
    }
    fn value(self) -> f64 {
        if (-1074..=-1022).contains(&self.e) {
            let units = scalbn(self.hi, self.e + 1074);
            let mut rounded = units.round_ties_even();
            let remainder = units - rounded;
            if remainder == 0.5 && self.lo > 0.0 {
                rounded += 1.0;
            } else if remainder == -0.5 && self.lo < 0.0 {
                rounded -= 1.0;
            }
            return rounded * f64::from_bits(1);
        }
        scalbn(self.hi + self.lo, self.e)
    }
    fn max(self, rhs: Self) -> Self {
        if self >= rhs { self } else { rhs }
    }
    fn clamp_f64(self) -> f64 {
        self.value()
    }
    fn abs(self) -> Self {
        if self.hi < 0.0 { -self } else { self }
    }
    fn shift(self, e: i64) -> Self {
        Self {
            e: self.e.saturating_add(e),
            ..self
        }
    }

    fn sqrt(self) -> Self {
        if self.hi == 0.0 {
            return self;
        }
        let e = self.e.div_euclid(2);
        let x = self.shift(e.saturating_mul(-2));
        let s = Self::from(x.value().sqrt());
        (s + (x - s * s) / (s * 2.0)).shift(e)
    }

    fn exp(self) -> Self {
        if !self.hi.is_finite() {
            return if self.hi.is_nan() {
                Self::from(f64::NAN)
            } else if self.hi < 0.0 {
                Self::ZERO
            } else {
                Self::from(f64::INFINITY)
            };
        }
        if self.hi == 0.0 {
            return Self::ONE;
        }
        if self.e < -60 {
            return Self::ONE + self + self * self * 0.5;
        }
        if self.e > 60 {
            return if self.hi < 0.0 {
                Self::ZERO
            } else {
                Self::from(f64::INFINITY)
            };
        }
        let mut k = (self.value() * std::f64::consts::LOG2_E).round() as i64;
        // Split the integer as well as ln(2): each product is exact in a
        // double-double, even when range reduction cancels sixty leading bits.
        let kh = Self::from((k >> 24) as f64).shift(24);
        let kl = Self::from((k - ((k >> 24) << 24)) as f64);
        let mut x = self;
        let ln2 = [
            std::f64::consts::LN_2,
            2.3190468138462996e-17,
            5.707708438416212e-34,
            -3.5824322106018114e-50,
        ];
        for limb in ln2 {
            x = x - kh * limb;
            x = x - kl * limb;
        }
        let correction = (x.value() * std::f64::consts::LOG2_E).round() as i64;
        if correction != 0 {
            k = k.saturating_add(correction);
            for limb in ln2 {
                x = x - Self::from(correction as f64) * limb;
            }
        }
        let mut term = Self::ONE;
        let mut sum = term;
        for n in 1..=28 {
            term = term * x / n as f64;
            sum = sum + term;
        }
        sum.shift(k)
    }

    fn exp_m1(self) -> Self {
        if self.value().abs() > 0.5 {
            return self.exp() - Self::ONE;
        }
        let mut term = self;
        let mut sum = term;
        for n in 2..=28 {
            term = term * self / n as f64;
            sum = sum + term;
        }
        sum
    }

    fn ln2() -> Self {
        Self::pair(std::f64::consts::LN_2, 2.3190468138462996e-17)
    }
    fn inv_sqrt_tau() -> Self {
        Self::pair(0.3989422804014327, -2.49232720227773e-17)
    }
}

impl std::ops::Neg for Wide {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            ..self
        }
    }
}
impl std::ops::Add for Wide {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.hi == 0.0 {
            return rhs;
        }
        if rhs.hi == 0.0 {
            return self;
        }
        if !self.hi.is_finite() || !rhs.hi.is_finite() {
            return Self::from(self.hi + rhs.hi);
        }
        if self.e.saturating_sub(rhs.e) > 120 {
            return self;
        }
        if rhs.e.saturating_sub(self.e) > 120 {
            return rhs;
        }
        let e = self.e.max(rhs.e);
        let a = scalbn(self.hi, self.e.saturating_sub(e));
        let b = scalbn(rhs.hi, rhs.e - e);
        let s = a + b;
        let v = s - a;
        let error = (a - (s - v)) + (b - v);
        Self::new(
            s,
            error + scalbn(self.lo, self.e.saturating_sub(e)) + scalbn(rhs.lo, rhs.e - e),
            e,
        )
    }
}
impl std::ops::Sub for Wide {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}
impl std::ops::Mul for Wide {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self.hi == 0.0 || rhs.hi == 0.0 {
            return Self::ZERO;
        }
        let p = self.hi * rhs.hi;
        if !p.is_finite() {
            return Self::from(p);
        }
        let err = self.hi.mul_add(rhs.hi, -p) + self.hi * rhs.lo + self.lo * rhs.hi;
        Self::new(p, err, self.e.saturating_add(rhs.e))
    }
}
impl std::ops::Div for Wide {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if self.hi == 0.0 {
            return Self::ZERO;
        }
        let q = self.hi / rhs.hi;
        if !q.is_finite() {
            return Self::from(q);
        }
        let r = (-q).mul_add(rhs.hi, self.hi) + self.lo - q * rhs.lo;
        Self::new(q, r / rhs.hi, self.e.saturating_sub(rhs.e))
    }
}
impl std::ops::Mul<f64> for Wide {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        self * Self::from(rhs)
    }
}
impl std::ops::Div<f64> for Wide {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        let (m, e) = frexp(rhs);
        let q = self.hi / m;
        Self::new(
            q,
            ((-q).mul_add(m, self.hi) + self.lo) / m,
            self.e.saturating_sub(e),
        )
    }
}

// One atanh expansion on centered frexp mantissas: no ratio overflow, and no
// switch between logarithm approximations at the old Sterbenz endpoints.
fn dd_ln_ratio(num: f64, den: f64) -> Wide {
    let (mut n, en) = frexp(num);
    let (d, ed) = frexp(den);
    let shift =
        i64::from(n > d * std::f64::consts::SQRT_2) - i64::from(d > n * std::f64::consts::SQRT_2);
    n = scalbn(n, -shift);
    let y = Wide::from(n - d) / (Wide::from(n) + Wide::from(d));
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    for j in 1..=23 {
        term = term * y2;
        sum = sum + term / (2 * j + 1) as f64;
    }
    sum * 2.0 + Wide::ln2() * (en.saturating_sub(ed).saturating_add(shift)) as f64
}

impl PartialEq for Wide {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(std::cmp::Ordering::Equal)
    }
}
impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        if self.hi.is_nan() || other.hi.is_nan() {
            return None;
        }
        if self.hi == 0.0
            || other.hi == 0.0
            || self.hi.signum() != other.hi.signum()
            || !self.hi.is_finite()
            || !other.hi.is_finite()
        {
            return self.hi.partial_cmp(&other.hi);
        }
        let order = self.e.cmp(&other.e);
        if order != std::cmp::Ordering::Equal {
            return Some(if self.hi > 0.0 {
                order
            } else {
                order.reverse()
            });
        }
        match self.hi.partial_cmp(&other.hi)? {
            std::cmp::Ordering::Equal => self.lo.partial_cmp(&other.lo),
            order => Some(order),
        }
    }
}

const N: usize = 6;
// Coordinates are (log(H/S), log(K/S), rT, qT, v sqrt(T), relative maturity).
// The last direction holds r, q, v fixed, avoiding canceled maturity Greeks.
#[derive(Clone, Copy)]
struct Jet {
    v: Wide,
    g: [Wide; N],
    h: [[Wide; N]; N],
}

impl Jet {
    fn constant(v: Wide) -> Self {
        Self {
            v,
            g: [Wide::ZERO; N],
            h: [[Wide::ZERO; N]; N],
        }
    }
    fn from(v: f64) -> Self {
        Self::constant(Wide::from(v))
    }
    fn variable(v: Wide, i: usize) -> Self {
        let mut x = Self::constant(v);
        x.g[i] = Wide::ONE;
        x
    }
    fn unary(self, v: Wide, d: Wide, d2: Wide) -> Self {
        let mut out = Self::constant(v);
        for i in 0..N {
            out.g[i] = d * self.g[i];
            for j in i..N {
                out.h[i][j] = d * self.h[i][j] + d2 * self.g[i] * self.g[j];
                out.h[j][i] = out.h[i][j];
            }
        }
        out
    }
    fn exp(self) -> Self {
        let v = self.v.exp();
        self.unary(v, v, v)
    }
    fn exp_m1(self) -> Self {
        let derivative = self.v.exp();
        self.unary(self.v.exp_m1(), derivative, derivative)
    }
    fn sqrt(self) -> Self {
        let v = self.v.sqrt();
        self.unary(v, Wide::ONE / (v * 2.0), -Wide::ONE / (self.v * v * 4.0))
    }
    fn reciprocal(self) -> Self {
        let v = Wide::ONE / self.v;
        self.unary(v, -v * v, v * v * v * 2.0)
    }
    fn cdf(self) -> Self {
        let pdf = (-self.v * self.v * 0.5).exp() * Wide::inv_sqrt_tau();
        let tail = normal_tail(self.v.abs()).0 * (-self.v * self.v * 0.5).exp() * 0.5;
        let cdf = if self.v.hi < 0.0 {
            tail
        } else {
            Wide::ONE - tail
        };
        self.unary(cdf, pdf, -self.v * pdf)
    }
    fn tail(self) -> Self {
        let (v, d, d2) = normal_tail(self.v);
        self.unary(v, d, d2)
    }
}
impl std::ops::Add for Jet {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let mut out = Self::constant(self.v + rhs.v);
        for i in 0..N {
            out.g[i] = self.g[i] + rhs.g[i];
            for j in i..N {
                out.h[i][j] = self.h[i][j] + rhs.h[i][j];
                out.h[j][i] = out.h[i][j];
            }
        }
        out
    }
}
impl std::ops::Neg for Jet {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.0
    }
}
impl std::ops::Sub for Jet {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}
impl std::ops::Mul for Jet {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = Self::constant(self.v * rhs.v);
        for i in 0..N {
            out.g[i] = self.g[i] * rhs.v + self.v * rhs.g[i];
            for j in i..N {
                out.h[i][j] = self.h[i][j] * rhs.v
                    + self.v * rhs.h[i][j]
                    + self.g[i] * rhs.g[j]
                    + self.g[j] * rhs.g[i];
                out.h[j][i] = out.h[i][j];
            }
        }
        out
    }
}
impl std::ops::Mul<f64> for Jet {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        let mut out = Self::constant(self.v * rhs);
        for i in 0..N {
            out.g[i] = self.g[i] * rhs;
            for j in i..N {
                out.h[i][j] = self.h[i][j] * rhs;
                out.h[j][i] = out.h[i][j];
            }
        }
        out
    }
}
impl std::ops::Div for Jet {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        std::ops::Mul::mul(self, rhs.reciprocal())
    }
}
impl std::ops::Div<f64> for Jet {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        self * Jet::constant(Wide::ONE / Wide::from(rhs))
    }
}

// erfc(x/sqrt(2))*exp(x*x/2), including derivatives. The continued fraction
// converges monotonically by parity; the asymptotic branch never squares x.
fn normal_tail(x: Wide) -> (Wide, Wide, Wide) {
    let c = Wide::inv_sqrt_tau() * 2.0;
    if x.value() < 4.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1.. {
            term = term * x2 / (2 * n + 1) as f64;
            sum = sum + term;
            if n > 8 && term.abs().value() < 1e-36 {
                break;
            }
        }
        let v = (x2 * 0.5).exp() - sum * c;
        let d = x * v - c;
        return (v, d, v + x * d);
    }
    if x.value() >= 18.0 {
        let inv = Wide::ONE / x;
        let z = inv * inv;
        let mut t = Wide::ONE;
        let (mut s0, mut s1, mut s2) = (t, t, t);
        for n in 1.. {
            t = -t * z * (2 * n - 1) as f64;
            s0 = s0 + t;
            s1 = s1 + t * (2 * n + 1) as f64;
            s2 = s2 + t * ((n + 1) * (2 * n + 1)) as f64;
            if t.value().abs() * (((n + 1) * (2 * n + 1)) as f64) < 1e-34 {
                break;
            }
        }
        return (c * inv * s0, -c * z * s1, c * inv * z * s2 * 2.0);
    }
    let mut count = 32;
    let mut old = Wide::ZERO;
    loop {
        let (mut v, mut d, mut d2) = (Wide::ZERO, Wide::ZERO, Wide::ZERO);
        for n in (1..=count).rev() {
            let inv = Wide::ONE / (x + v);
            let next_d = -inv * inv * (Wide::ONE + d) * n as f64;
            let next_d2 = (inv * inv * inv * (Wide::ONE + d) * (Wide::ONE + d) * 2.0
                - inv * inv * d2)
                * n as f64;
            v = inv * n as f64;
            d = next_d;
            d2 = next_d2;
        }
        let inv = Wide::ONE / (x + v);
        let f = c * inv;
        let df = -c * inv * inv * (Wide::ONE + d);
        let ddf = c * (inv * inv * inv * (Wide::ONE + d) * (Wide::ONE + d) * 2.0 - inv * inv * d2);
        if (f - old).abs().value() < f.abs().value() * 1e-33 {
            return (f, df, ddf);
        }
        old = f;
        count *= 2;
    }
}

// High/low GL16 constants avoid binary64 node error in small, canceled lanes.
const GL16: [(f64, f64, f64, f64); 8] = [
    (
        0.09501250983763744,
        -3.275947755433097e-19,
        0.1894506104550685,
        -5.883843495582664e-18,
    ),
    (
        0.2816035507792589,
        -2.1958791252592132e-18,
        0.18260341504492358,
        5.090226510905207e-18,
    ),
    (
        0.45801677765722737,
        1.6662404170959257e-17,
        0.16915651939500254,
        2.323299329564479e-18,
    ),
    (
        0.6178762444026438,
        -2.2123521973463665e-17,
        0.14959598881657674,
        -3.887619883741701e-18,
    ),
    (
        0.755404408355003,
        3.5241085894430354e-17,
        0.12462897125553388,
        -4.841529802320495e-18,
    ),
    (
        0.8656312023878318,
        -1.1315677979849837e-17,
        0.09515851168249279,
        -8.783003597087393e-19,
    ),
    (
        0.9445750230732326,
        -2.4190068142444825e-17,
        0.062253523938647894,
        -7.690264522605704e-19,
    ),
    (
        0.9894009349916499,
        -5.914095566469922e-18,
        0.027152459411754096,
        -1.56154670271636e-18,
    ),
];

fn negative_discriminant_rebate(ell: Jet, mu: Jet, w: Jet, rt: Jet) -> Jet {
    let x = -ell / w.sqrt();
    let x = if x.v.hi < 0.0 { -x } else { x };
    let z = x * x * 0.5;
    let kap = -rt - mu * mu * w * 0.5;
    let xf = x.v.value();
    let kf = kap.v.value();
    // Gaussian truncation is exp(-96); the endpoint bound also covers the
    // inverse-distance powers in the differentiated moments. No panel cap.
    let mut end = 192.0 / xf / (xf.hypot(192.0_f64.sqrt()) + xf);
    let cutoff = 128.0 + 6.0 * (1.0 / xf).max(1.0).ln();
    if kf > cutoff * 2.0 {
        let t = cutoff / kf;
        let root = (1.0 - t).sqrt();
        end = end.min(t / (root * (1.0 + root)));
    }
    let initial = 0.125_f64
        .min(0.125 / kf.max(1.0).sqrt())
        .min(0.125 / xf.max(1.0));
    let decay =
        |u: f64| 0.5 * xf * xf * u * (2.0 + u) + kf * (u / (1.0 + u)) * (1.0 + 1.0 / (1.0 + u));
    let mut partial = [Wide::ZERO; 6];
    let (mut left, mut width, mut left_decay) = (0.0, initial, 0.0);
    while left < end {
        let mut right = (left + width)
            .min((2.0 * left).max(left + initial))
            .min(end);
        while decay(right) - left_decay > 2.5 {
            right = left + (right - left) * 0.5;
        }
        let half = (Wide::from(right) - Wide::from(left)) * 0.5;
        let mid = Wide::from(left) + half;
        for (nh, nl, wh, wl) in GL16 {
            for sign in [-1.0, 1.0] {
                let u = mid + half * Wide::pair(nh, nl) * sign;
                let inv = Wide::ONE / (Wide::ONE + u);
                let inv2 = inv * inv;
                let a = u * (Wide::from(2.0) + u);
                let b = u * inv * (Wide::ONE + inv);
                let e = (-z.v * a - kap.v * b).exp() * half * Wide::pair(wh, wl);
                let f = -(-kap.v * inv2).exp_m1();
                let fk = inv2 - f;
                let fkk = f - inv2 * (Wide::ONE + b);
                let terms = [f, -a * f, fk, a * a * f, -a * fk, fkk];
                for i in 0..6 {
                    partial[i] = partial[i] + e * terms[i];
                }
            }
        }
        width = (right - left) * 2.0;
        left = right;
        left_decay = decay(right);
    }
    let mut integral = Jet::constant(partial[0]);
    for i in 0..N {
        integral.g[i] = partial[1] * z.g[i] + partial[2] * kap.g[i];
        for j in i..N {
            integral.h[i][j] = partial[1] * z.h[i][j]
                + partial[2] * kap.h[i][j]
                + partial[3] * z.g[i] * z.g[j]
                + partial[4] * (z.g[i] * kap.g[j] + kap.g[i] * z.g[j])
                + partial[5] * kap.g[i] * kap.g[j];
            integral.h[j][i] = integral.h[i][j];
        }
    }
    let endpoint = -rt - (ell - mu * w) * (ell - mu * w) / w * 0.5;
    (mu * ell - z).exp() * x.tail()
        + endpoint.exp() * x * integral * Jet::constant(Wide::inv_sqrt_tau() * 2.0)
}

fn hit_rebate(ell: Jet, rt: Jet, qt: Jet, w: Jet, eta: f64) -> (Jet, Option<[Wide; 2]>) {
    let st = w.sqrt();
    let mu = (rt - qt) / w - Jet::from(0.5);
    let big_a = rt - qt - w * 0.5;
    let big_b = rt - qt + w * 0.5;
    let near_zero = rt.v.abs() <= qt.v.abs();
    let w_disc = if near_zero {
        big_a * big_a + rt * w * 2.0
    } else {
        big_b * big_b + qt * w * 2.0
    };
    let scale = (ell.v * ell.v + w.v).max(Wide::ONE);
    let scaled_disc = w_disc.v / w.v / w.v * scale;
    if scaled_disc < Wide::from(-0.05) {
        return (negative_discriminant_rebate(ell, mu, w, rt), None);
    }
    if scaled_disc <= Wide::from(0.05) {
        let disc = w_disc / w / w;
        let x = ell / st * eta;
        let mut even = x.cdf();
        let mut source = st * (-(x * x) * 0.5).exp() * Jet::constant(Wide::inv_sqrt_tau()) * eta;
        let mut sum = even;
        for m in 0..18 {
            let odd = (ell * even + source) / (2 * m + 1) as f64;
            even = ell * odd * disc / (2 * m + 2) as f64;
            source = -(source * w * disc) / (2 * m + 2) as f64;
            sum = sum + even;
        }
        return ((mu * ell).exp() * sum * 2.0, None);
    }
    let big_l = w_disc.sqrt();
    let (pp, pm) = if near_zero {
        if big_a.v.hi < 0.0 {
            (
                rt * 2.0 / (big_l - big_a),
                if big_b.v.hi >= 0.0 {
                    Jet::from(-1.0) - qt * 2.0 / (big_b + big_l)
                } else {
                    (big_a - big_l) / w
                },
            )
        } else {
            ((big_a + big_l) / w, -(rt * 2.0) / (big_a + big_l))
        }
    } else if big_b.v.hi < 0.0 {
        (
            Jet::from(-1.0) + qt * 2.0 / (big_l - big_b),
            Jet::from(-1.0) + (big_b - big_l) / w,
        )
    } else {
        (
            Jet::from(-1.0) + (big_b + big_l) / w,
            Jet::from(-1.0) - qt * 2.0 / (big_b + big_l),
        )
    };
    let mp1 = if big_b.v.hi >= 0.0 {
        -(qt.v * 2.0) / (big_b.v + big_l.v)
    } else {
        (big_b.v - big_l.v) / w.v
    };
    let endpoint = -rt - (ell - mu * w) * (ell - mu * w) / w * 0.5;
    let term = |p: Jet, s: Jet| {
        if s.v.hi < 0.0 {
            endpoint.exp() * (-s).tail() * 0.5
        } else {
            (p * ell).exp() * s.cdf()
        }
    };
    let lambda_st = big_l / st;
    let fp = term(pp, (ell / st + lambda_st) * eta);
    let fm = term(pm, (ell / st - lambda_st) * eta);
    let pp1 = if big_b.v.hi < 0.0 {
        qt.v * 2.0 / (big_l.v - big_b.v)
    } else {
        (big_b.v + big_l.v) / w.v
    };
    let lambda = big_l.v / w.v;
    let delta = (rt.v * 2.0 - qt.v - w.v) / w.v * 2.0;
    let pp_minus_one = if (mu.v - Wide::ONE).hi < 0.0 {
        delta / (lambda - mu.v + Wide::ONE)
    } else {
        mu.v - Wide::ONE + lambda
    };
    let pm_minus_one = if (mu.v - Wide::ONE).hi >= 0.0 {
        -delta / (mu.v - Wide::ONE + lambda)
    } else {
        mu.v - Wide::ONE - lambda
    };
    let pdf = endpoint.v.exp() * Wide::inv_sqrt_tau();
    // Binomial factors, not cancellation of log-coordinate Hessian lanes.
    let ss = pp.v * pp1 * fp.v
        + pm.v * mp1 * fm.v
        + pdf * ((mu.v * 4.0 + Wide::from(2.0)) - ell.v / w.v * 2.0) / st.v * eta;
    let hh = pp.v * pp_minus_one * fp.v
        + pm.v * pm_minus_one * fm.v
        + pdf * ((mu.v * 4.0 - Wide::from(2.0)) - ell.v / w.v * 2.0) / st.v * eta;
    (fp + fm, Some([ss, hh]))
}

fn exp_cdf(a: Jet, x: Jet) -> Jet {
    if x.v.hi < 0.0 {
        (a - x * x * 0.5).exp() * (-x).tail() * 0.5
    } else {
        a.exp() * x.cdf()
    }
}

fn exp_cdf_scalar(a: Wide, x: Wide) -> Wide {
    let tail = normal_tail(x.abs()).0 * 0.5;
    if x.hi < 0.0 {
        (a - x * x * 0.5).exp() * tail
    } else {
        a.exp() * (Wide::ONE - (-x * x * 0.5).exp() * tail)
    }
}

// CDF, density, and structural legs must meet only after physical pullback.
// A normalized cash CDF can dwarf the share delta or the strike density.
struct Payoff {
    values: Vec<Wide>,
    terms: Vec<PayoffTerm>,
}

enum PayoffTerm {
    General(Jet),
    Strip(Jet),
    Cash(Jet),
    Cdf {
        log: Jet,
        value: Wide,
        cash: bool,
        reflected: bool,
    },
}

impl Payoff {
    fn general(jet: Jet) -> Self {
        Self {
            values: vec![jet.v],
            terms: vec![PayoffTerm::General(jet)],
        }
    }

    fn cdf(log: Jet, value: Wide, cash: bool, reflected: bool) -> Self {
        Self {
            values: vec![value],
            terms: vec![PayoffTerm::Cdf {
                log,
                value,
                cash,
                reflected,
            }],
        }
    }

    fn exp_cdf(log: Jet, x: Jet, cash: bool, reflected: bool) -> Self {
        let value = exp_cdf_scalar(log.v, x.v);
        let pdf = (log.v - x.v * x.v * 0.5).exp() * Wide::inv_sqrt_tau();
        let mut density = Jet::from(0.0);
        for i in 0..N {
            density.g[i] = pdf * x.g[i];
            for j in i..N {
                density.h[i][j] = pdf
                    * (x.h[i][j] + log.g[i] * x.g[j] + log.g[j] * x.g[i] - x.v * x.g[i] * x.g[j]);
                density.h[j][i] = density.h[i][j];
            }
        }
        Self::cdf(log, value, cash, reflected) + Self::general(density)
    }

    // Tail symmetry is applied before subtraction. A straddling interval keeps
    // its full mass and both tails separate until the final exact summation.
    fn exp_cdf_interval(log: Jet, lo: Jet, hi: Jet, cash: bool, reflected: bool) -> Self {
        let width = hi.v - lo.v;
        let mut result = if width <= Wide::from(0.5) {
            Self::cdf(log, gaussian_interval(log.v, lo.v, width), cash, reflected)
        } else if lo.v.hi >= 0.0 {
            Self::cdf(
                log,
                exp_cdf_scalar(log.v, -lo.v) - exp_cdf_scalar(log.v, -hi.v),
                cash,
                reflected,
            )
        } else if hi.v.hi <= 0.0 {
            Self::cdf(
                log,
                exp_cdf_scalar(log.v, hi.v) - exp_cdf_scalar(log.v, lo.v),
                cash,
                reflected,
            )
        } else {
            Self::cdf(log, log.v.exp(), cash, reflected)
                - Self::cdf(log, exp_cdf_scalar(log.v, lo.v), cash, reflected)
                - Self::cdf(log, exp_cdf_scalar(log.v, -hi.v), cash, reflected)
        };
        for (x, sign) in [(hi, 1.0), (lo, -1.0)] {
            let pdf = (log.v - x.v * x.v * 0.5).exp() * Wide::inv_sqrt_tau() * sign;
            let mut density = Jet::from(0.0);
            for i in 0..N {
                density.g[i] = pdf * x.g[i];
                for j in i..N {
                    density.h[i][j] = pdf
                        * (x.h[i][j] + log.g[i] * x.g[j] + log.g[j] * x.g[i]
                            - x.v * x.g[i] * x.g[j]);
                    density.h[j][i] = density.h[i][j];
                }
            }
            result.terms.push(PayoffTerm::General(density));
        }
        result
    }
}

impl std::ops::Add for Payoff {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self {
        self.values.extend(rhs.values);
        self.terms.extend(rhs.terms);
        self
    }
}
impl std::ops::Mul<f64> for Payoff {
    type Output = Self;
    fn mul(mut self, rhs: f64) -> Self {
        for value in &mut self.values {
            *value = *value * rhs;
        }
        for term in &mut self.terms {
            match term {
                PayoffTerm::General(jet) | PayoffTerm::Strip(jet) | PayoffTerm::Cash(jet) => {
                    *jet = *jet * rhs
                }
                PayoffTerm::Cdf { value, .. } => *value = *value * rhs,
            }
        }
        self
    }
}
impl std::ops::Sub for Payoff {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + rhs * -1.0
    }
}

// Price the paired legs together; differentiating their normal arguments
// separately loses the density cancellation at very small total volatility.
fn bs_pair(alpha: Jet, beta: Jet, st: Jet, sign: f64) -> Payoff {
    bs_pair_delta(alpha, beta, alpha - beta, st, sign, false)
}

fn bs_pair_delta(alpha: Jet, beta: Jet, delta: Jet, st: Jet, sign: f64, reflected: bool) -> Payoff {
    let u = delta.v / st.v;
    let z = u + st.v * 0.5;
    let z2 = u - st.v * 0.5;
    let density =
        ((alpha.v + beta.v) * 0.5 - u * u * 0.5 - st.v * st.v * 0.125).exp() * Wide::inv_sqrt_tau();
    let p1 = exp_cdf_scalar(alpha.v, z * sign) * sign;
    let p2 = exp_cdf_scalar(beta.v, z2 * sign) * sign;
    let otm_sign = if delta.v.hi > 0.0 { -1.0 } else { 1.0 };
    let otm = if st.v <= Wide::from(0.5) && density.hi == 0.0 {
        Wide::ZERO
    } else if st.v <= Wide::from(0.5) {
        // Positive OTM payoff integral. The symmetric sinh form is identical
        // for calls and puts; expm1 retains prices far below a CDF ulp.
        let u = u.abs();
        let end = Wide::from(192.0) / ((u * u + Wide::from(192.0)).sqrt() + u);
        let half = end / 48.0;
        let mut integral = Wide::ZERO;
        for panel in 0..24 {
            let mid = half * (2 * panel + 1) as f64;
            for (nh, nl, wh, wl) in GL16 {
                for side in [-1.0, 1.0] {
                    let t = mid + half * Wide::pair(nh, nl) * side;
                    let v = st.v * t;
                    integral = integral
                        + (-u * t - t * t * 0.5 + v * 0.5).exp() * -(-v).exp_m1() / st.v
                            * half
                            * Wide::pair(wh, wl);
                }
            }
        }
        st.v * density * integral
    } else {
        (exp_cdf_scalar(alpha.v, z * otm_sign) - exp_cdf_scalar(beta.v, z2 * otm_sign)) * otm_sign
    };
    let intrinsic = if delta.v.hi * sign > 0.0 {
        // The larger exponential times -expm1(-|delta|) never forms Inf*0
        // from an overflowing undiscounted forward.
        let larger = if sign > 0.0 { alpha.v } else { beta.v };
        larger.exp() * -(-delta.v.abs()).exp_m1()
    } else {
        Wide::ZERO
    };
    let out = bs_density(alpha, beta, delta, st);
    let mut paired = Payoff::cdf(alpha, p1, false, reflected)
        - Payoff::cdf(beta, p2, true, reflected)
        + Payoff::general(out);
    paired.values = if delta.v.hi * sign > 0.0 && delta.v.abs() > Wide::from(0.5) {
        vec![alpha.v.exp() * sign, -beta.v.exp() * sign, otm]
    } else {
        vec![intrinsic, otm]
    };
    paired
}

// Paired strike-endpoint derivatives: the share/cash density identity is
// imposed before cancellation, including vanishing total volatility.
fn bs_density(alpha: Jet, beta: Jet, delta: Jet, st: Jet) -> Jet {
    let u = delta.v / st.v;
    let density =
        ((alpha.v + beta.v) * 0.5 - u * u * 0.5 - st.v * st.v * 0.125).exp() * Wide::inv_sqrt_tau();
    let mut out = Jet::from(0.0);
    for i in 0..N {
        let di = delta.g[i];
        out.g[i] = density * st.g[i];
        for j in i..N {
            let dj = delta.g[j];
            let curvature = if density.hi == 0.0 {
                Wide::ZERO
            } else if i == 4 && j == 5 {
                density
                    * ((Wide::ONE - u) * (Wide::ONE + u) * 0.5
                        + u * ((delta.v - delta.g[5]) / st.v)
                        + delta.g[4] * ((delta.g[5] - delta.v * 0.5) / st.v)
                        + (alpha.g[4] + beta.g[4]) * st.v * 0.25
                        + (alpha.g[5] + beta.g[5]) * 0.5
                        - st.v * st.v * 0.125)
            } else if i == 5 && j == 5 {
                // Along relative maturity st'=st/2, st''=-st/4. Factor
                // the density's difference of squares before it can cancel.
                let m = delta.g[5] - delta.v * 0.5;
                density
                    * ((m - st.v * 0.5) * (m + st.v * 0.5) / st.v
                        + (alpha.g[5] + beta.g[5]) * st.v * 0.5
                        - st.v * st.v * st.v * 0.0625)
            } else {
                density
                    * (st.h[i][j]
                        + di * dj / st.v
                        + ((alpha.g[i] + beta.g[i]) * 0.5 - u * di / st.v) * st.g[j]
                        + ((alpha.g[j] + beta.g[j]) * 0.5 - u * dj / st.v) * st.g[i]
                        + (u * u / st.v - st.v * 0.25) * st.g[i] * st.g[j])
            };
            out.h[i][j] = curvature;
            out.h[j][i] = out.h[i][j];
        }
    }
    out
}

// One scalar GL16 panel avoids tail cancellation on a short interval.
fn gaussian_interval(log: Wide, lower: Wide, width: Wide) -> Wide {
    let mut mass = Wide::ZERO;
    for (nh, nl, wh, wl) in GL16 {
        for side in [-1.0, 1.0] {
            let t = (Wide::ONE + Wide::pair(nh, nl) * side) * 0.5;
            let y = lower + width * t;
            mass = mass + (log - y * y * 0.5).exp() * Wide::pair(wh, wl);
        }
    }
    mass * Wide::inv_sqrt_tau() * width * 0.5
}

// Keep carry maturity-independent before introducing the physical T direction.
fn payoff_coordinates(z: [Jet; N], bgk_coeff: Wide) -> [Jet; N] {
    let [ell, k, rt, qt, st, _] = z;
    let carry = (rt - qt) / (st * st);
    let maturity = Jet::variable(Wide::ONE, 5);
    [
        ell - st * maturity.sqrt() * Jet::constant(bgk_coeff),
        k,
        rt * maturity,
        qt * maturity,
        st * maturity.sqrt(),
        carry,
    ]
}

// The payoff vanishes at strike: cancel that moving endpoint analytically.
// All strike partials then belong to the cash leg, including its positive
// endpoint density. The share and cash Gaussians have different tilted means.
fn strip_payoff(z: [Jet; N], phi: f64, reflected: bool, ell_to_k: bool) -> Payoff {
    let [ell, k, rt, qt, st, carry] = z;
    let w = st * st;
    let reflection = if reflected { ell * 2.0 } else { Jet::from(0.0) };
    let mean = rt - qt + reflection;
    let share_log = -qt + (carry + Jet::from(0.5)) * reflection;
    let cash_log = -rt + (carry - Jet::from(0.5)) * reflection;
    let share_mean = mean + w * 0.5;
    let cash_mean = mean - w * 0.5;
    let interval = |log, mean, cash| {
        let at_k = Jet::constant(((k - mean) / st).v);
        let at_h = (ell - mean) / st;
        let (lo, hi) = if ell_to_k { (at_h, at_k) } else { (at_k, at_h) };
        Payoff::exp_cdf_interval(log, lo, hi, cash, reflected)
    };
    let share = interval(share_log, share_mean, false);
    let mut cash = interval(cash_log, cash_mean, true);
    let ek = k.v.exp();
    for value in &mut cash.values {
        *value = *value * ek;
    }
    for term in &mut cash.terms {
        match term {
            PayoffTerm::Cdf { log, value, .. } => {
                *log = *log + k;
                *value = *value * ek;
            }
            PayoffTerm::General(a) => {
                *term = PayoffTerm::Cash(*a);
            }
            _ => unreachable!(),
        }
    }
    let endpoint = bs_density(share_log, cash_log + k, reflection - k + rt - qt, st);
    let mut boundary = endpoint;
    for i in 0..N {
        boundary.g[i] = endpoint.g[i] / ek;
        for j in 0..N {
            boundary.h[i][j] = (endpoint.h[i][j]
                - if i == 1 { endpoint.g[j] } else { Wide::ZERO }
                - if j == 1 { endpoint.g[i] } else { Wide::ZERO })
                / ek;
        }
    }
    let mut result = (share - cash) * phi;
    result.terms.push(PayoffTerm::Cash(boundary));
    if st.v < Wide::from(1e-8) && (reflection.v - k.v + rt.v - qt.v).abs() <= st.v * 20.0 {
        let paired = bs_pair_delta(
            share_log,
            cash_log + k,
            reflection - k + rt - qt,
            st,
            phi,
            reflected,
        );
        let at_h_share = (share_mean - ell) / st * phi;
        let at_h_cash = (cash_mean - ell) / st * phi;
        result.values = paired.values;
        result
            .values
            .push(-exp_cdf_scalar(share_log.v, at_h_share.v) * phi);
        result
            .values
            .push(exp_cdf_scalar((cash_log + k).v, at_h_cash.v) * phi);
    }
    result
}

// A surviving finite strip is cubic at K=H. Use log(K/H), which is
// independent of spot, and a K prefactor so its tiny spot lanes never arise
// by cancellation of two quadratic endpoint sensitivities.
fn surviving_strip(mut z: [Jet; N], bgk_coeff: Wide, eta: f64, phi: f64) -> Payoff {
    let log_strike = z[1].v;
    z[1] = z[0] + Jet::variable(z[1].v - z[0].v, 1);
    let [ell, k, rt, qt, st, _] = payoff_coordinates(z, bgk_coeff);
    let width = k - ell;
    if width.v.hi * eta <= 0.0 {
        return Payoff::general(Jet::from(0.0));
    }
    let mean = rt - qt - st * st * 0.5;
    let mut out = Jet::from(0.0);
    let panels = ((width.v / st.v).abs().value() / 0.75)
        .ceil()
        .clamp(1.0, 32.0) as usize;
    for panel in 0..panels {
        for (nh, nl, wh, wl) in GL16 {
            for side in [-1.0, 1.0] {
                let u = Jet::constant(
                    (Wide::from((2 * panel + 1) as f64) + Wide::pair(nh, nl) * side)
                        / (2 * panels) as f64,
                );
                let normal = (ell + width * u - mean) / st;
                let killed = -(ell * width * u / st / st * 2.0).exp_m1();
                out = out
                    + (-rt - normal * normal * 0.5).exp() / st
                        * ((u - Jet::from(1.0)) * width).exp_m1()
                        * killed
                        * width
                        * Jet::constant(
                            Wide::inv_sqrt_tau() * Wide::pair(wh, wl) * (eta * phi)
                                / (2 * panels) as f64,
                        );
            }
        }
    }
    Payoff {
        values: vec![log_strike.exp() * out.v],
        terms: vec![PayoffTerm::Strip(out)],
    }
}

// Positive killed transition density. Bounds have zero integrand; their second
// derivatives are the two explicit endpoint terms below, not numerical bumps.
fn survival_leg(z: [Jet; N], eta: f64, phi: f64, cash: bool) -> Jet {
    let [ell, k, rt, qt, w, _] = z;
    let tilt = if cash { -0.5 } else { 0.5 };
    let (l, k0, wr) = (ell.v, k.v, w.v);
    let st = wr.sqrt();
    let a = rt.v - qt.v + wr * tilt;
    let discount = if cash { -rt.v } else { -qt.v };
    let finite_strip = eta != phi;
    if finite_strip && (k0 - l).hi * eta <= 0.0 {
        return Jet::from(0.0);
    }
    let (mut left, mut right) = if finite_strip {
        if eta > 0.0 { (l, k0) } else { (k0, l) }
    } else {
        let mean = a;
        if eta > 0.0 {
            let bound = if k0 > l { k0 } else { l };
            let left = if (bound - mean) / st < Wide::from(-20.0) {
                mean - st * 20.0
            } else {
                bound
            };
            let distance = ((bound - mean) / st).max(Wide::ZERO);
            (
                left,
                if distance > Wide::ZERO {
                    bound
                        + st * (Wide::from(192.0)
                            / ((distance * distance + Wide::from(192.0)).sqrt() + distance))
                } else {
                    mean + st * 20.0
                },
            )
        } else {
            let bound = if k0 < l { k0 } else { l };
            let right = if (bound - mean) / st > Wide::from(20.0) {
                mean + st * 20.0
            } else {
                bound
            };
            let distance = ((mean - bound) / st).max(Wide::ZERO);
            (
                if distance > Wide::ZERO {
                    bound
                        - st * (Wide::from(192.0)
                            / ((distance * distance + Wide::from(192.0)).sqrt() + distance))
                } else {
                    mean - st * 20.0
                },
                right,
            )
        }
    };
    let inv = Wide::ONE / wr;
    let inv2 = inv * inv;
    let mut out = Jet::from(0.0);
    let mean = a;
    let outside = ((left - mean) / st)
        .max((mean - right) / st)
        .max(Wide::ZERO);
    if finite_strip {
        let reach =
            st * Wide::from(192.0) / ((outside * outside + Wide::from(192.0)).sqrt() + outside);
        if mean < left && right > left + reach {
            right = left + reach;
        } else if mean > right && left < right - reach {
            left = right - reach;
        } else if mean >= left && mean <= right {
            if left < mean - st * 20.0 {
                left = mean - st * 20.0;
            }
            if right > mean + st * 20.0 {
                right = mean + st * 20.0;
            }
        }
    }
    let length = right - left;
    let stiffness = if finite_strip {
        (l / st).abs().max(outside)
    } else {
        outside
    };
    if (discount - outside * outside * 0.5).exp().hi == 0.0 {
        return out;
    }
    // Resolve both the Gaussian endpoint layer and the reflected density,
    // rather than imposing a fixed number of panels on a narrow strip.
    let panels = (length / st * (Wide::ONE + stiffness) / 2.0)
        .clamp_f64()
        .ceil()
        .clamp(1.0, 32.0) as usize;
    for panel in 0..panels {
        let half = length / (2 * panels) as f64;
        let mid = left + half * (2 * panel + 1) as f64;
        for (nh, nl, wh, wl) in GL16 {
            for sign in [-1.0, 1.0] {
                let y = mid + half * Wide::pair(nh, nl) * sign;
                let z = y - a;
                let b = -l * (y - l) * inv * 2.0;
                let eb = (-b).exp();
                let m = -(-b).exp_m1();
                let gauss = (discount - z * z * inv * 0.5).exp() * Wide::inv_sqrt_tau() / st
                    * half
                    * Wide::pair(wh, wl);
                let mut lg = [Wide::ZERO; N];
                lg[2] = z * inv - if cash { Wide::ONE } else { Wide::ZERO };
                lg[3] = -z * inv - if cash { Wide::ZERO } else { Wide::ONE };
                lg[4] = -inv * 0.5 + z * inv * tilt + z * z * inv2 * 0.5;
                let mut lh = [[Wide::ZERO; N]; N];
                lh[2][2] = -inv;
                lh[2][3] = inv;
                lh[3][3] = -inv;
                lh[2][4] = -inv * tilt - z * inv2;
                lh[3][4] = -lh[2][4];
                lh[4][4] =
                    inv2 * 0.5 - inv * (tilt * tilt) - z * inv2 * (2.0 * tilt) - z * z * inv2 * inv;
                let mut bg = [Wide::ZERO; N];
                bg[0] = (l * 4.0 - y * 2.0) * inv;
                bg[4] = -b * inv;
                let mut bh = [[Wide::ZERO; N]; N];
                bh[0][0] = inv * 4.0;
                bh[0][4] = -bg[0] * inv;
                bh[4][4] = b * inv2 * 2.0;
                out.v = out.v + gauss * m;
                for i in 0..5 {
                    let di = lg[i] * m + eb * bg[i];
                    out.g[i] = out.g[i] + gauss * di;
                    for j in i..5 {
                        let dh = (lh[i][j] + lg[i] * lg[j]) * m
                            + eb * (lg[i] * bg[j] + lg[j] * bg[i] + bh[i][j] - bg[i] * bg[j]);
                        out.h[i][j] = out.h[i][j] + gauss * dh;
                    }
                }
            }
        }
    }
    let density = (discount - (l - a) * (l - a) * inv * 0.5).exp() * Wide::inv_sqrt_tau() / st;
    if finite_strip || (l - k0).hi * phi > 0.0 {
        out.h[0][0] = out.h[0][0] + density * (-l * inv * 2.0) * eta;
    }
    for i in 0..N {
        for j in i + 1..N {
            out.h[j][i] = out.h[i][j];
        }
    }
    let time = [Wide::ZERO, Wide::ZERO, rt.v, qt.v, wr];
    for i in 0..5 {
        out.g[5] = out.g[5] + out.g[i] * time[i];
        for j in 0..5 {
            out.h[i][5] = out.h[i][5] + out.h[i][j] * time[j];
            out.h[5][5] = out.h[5][5] + out.h[i][j] * time[i] * time[j];
        }
        if i >= 2 {
            out.h[i][5] = out.h[i][5] + out.g[i];
        }
        out.h[5][i] = out.h[i][5];
    }
    out.h[4][5] = out.h[4][5] * st * 2.0;
    out.h[5][4] = out.h[4][5];
    let gw = out.g[4];
    out.g[4] = gw * st * 2.0;
    out.h[4][4] = out.h[4][4] * wr * 4.0 + gw * 2.0;
    for i in 0..4 {
        out.h[i][4] = out.h[i][4] * st * 2.0;
        out.h[4][i] = out.h[i][4];
    }
    // The integral was differentiated at fixed log barrier. Compose its
    // moving BGK boundary only afterwards, including the relative-time lane.
    let mut moving = Jet::variable(l, 0);
    moving.g[4] = ell.g[4];
    moving.g[5] = ell.g[5];
    moving.h = ell.h;
    let compose = |f: Jet| {
        let mut result = f;
        for i in 0..N {
            let di = moving.g[i] - if i == 0 { Wide::ONE } else { Wide::ZERO };
            result.g[i] = f.g[i] + f.g[0] * di;
            for j in 0..N {
                let dj = moving.g[j] - if j == 0 { Wide::ONE } else { Wide::ZERO };
                result.h[i][j] = f.h[i][j]
                    + f.h[0][i] * dj
                    + f.h[0][j] * di
                    + f.h[0][0] * di * dj
                    + f.g[0] * moving.h[i][j];
            }
        }
        result
    };
    compose(out)
}

fn survival_payoff(ell: Jet, k: Jet, rt: Jet, qt: Jet, w: Jet, eta: f64, phi: f64) -> Payoff {
    let z = [ell, k, rt, qt, w, Jet::from(0.0)];
    let share = survival_leg(z, eta, phi, false) * phi;
    let cash = survival_leg(z, eta, phi, true) * -phi;
    let mut boundary = Jet::from(0.0);
    if (k.v - ell.v).hi * eta > 0.0 {
        let mean = rt.v - qt.v - w.v * 0.5;
        let normal = (k.v - mean) / w.v.sqrt();
        boundary.h[1][1] = (-rt.v - normal * normal * 0.5).exp() * Wide::inv_sqrt_tau()
            / w.v.sqrt()
            * -(ell.v * (k.v - ell.v) / w.v * 2.0).exp_m1();
    }
    Payoff {
        values: vec![share.v, k.v.exp() * cash.v],
        terms: vec![
            PayoffTerm::General(share),
            PayoffTerm::Cash(cash),
            PayoffTerm::Cash(boundary),
        ],
    }
}

fn continuous_parts(
    z: [Jet; N],
    down: bool,
    call: bool,
    knock_in: bool,
    bgk_coeff: Wide,
) -> (Payoff, Jet, Option<[Wide; 2]>) {
    let coords @ [ell, k, rt, qt, st, carry] = payoff_coordinates(z, bgk_coeff);
    let w = st * st;
    let eta = if down { 1.0 } else { -1.0 };
    let phi = if call { 1.0 } else { -1.0 };
    let mu = carry - Jet::from(0.5);
    let x2 = (-ell + rt - qt + w * 0.5) / st;
    let y2 = (ell + rt - qt + w * 0.5) / st;
    let a = || bs_pair(-qt, k - rt, st, phi);
    let b = || {
        (Payoff::exp_cdf(-qt, x2 * phi, false, false)
            - Payoff::exp_cdf(k - rt, (x2 - st) * phi, true, false))
            * phi
    };
    // Keep the exponent difference separate from its huge common reflection.
    let c = || {
        bs_pair_delta(
            -qt + (mu + Jet::from(1.0)) * ell * 2.0,
            k - rt + mu * ell * 2.0,
            ell * 2.0 - k + rt - qt,
            st,
            eta,
            true,
        ) * (phi * eta)
    };
    let d = || {
        (Payoff::exp_cdf(
            -qt + (mu + Jet::from(1.0)) * ell * 2.0,
            y2 * eta,
            false,
            true,
        ) - Payoff::exp_cdf(k - rt + mu * ell * 2.0, (y2 - st) * eta, true, true))
            * phi
    };
    let ge = k.v >= ell.v;
    let impossible = (down && !call && !ge) || (!down && call && ge);
    let strip = (k.v - ell.v) / st.v;
    let mean = rt.v - qt.v + w.v * (phi * 0.5);
    let inc = || {
        // The two strip endpoint curvatures cancel exactly at the common
        // strike/barrier. Use the shared C² continuation at this tie.
        if k.v == ell.v {
            return if eta == phi { c() } else { a() };
        }
        if eta != phi
            && strip.hi * eta > 0.0
            && strip.abs() <= Wide::from(0.01)
            && (k.v - ell.v).abs() <= Wide::from(0.01)
            && (ell.v / st.v * strip).abs() * 2.0 < Wide::from(0.5)
        {
            return a() - surviving_strip(z, bgk_coeff, eta, phi);
        }
        match (down, call, ge) {
            (true, true, true) | (false, false, false) => c(),
            (true, false, false) | (false, true, true) => a(),
            (true, true, false) | (false, false, true) => {
                strip_payoff(coords, phi, false, ge) + d()
            }
            _ => b() + strip_payoff(coords, phi, true, ge),
        }
    };
    let peak_distance = (mean - ell.v) * eta / st.v;
    let saturated = peak_distance > Wide::from(2.0)
        && (ell.v / st.v).abs() * peak_distance * 2.0 > Wide::from(2.0);
    // In the zero-width limit the two very large image exponents can
    // cancel even in double-double arithmetic. If both endpoint densities
    // have vanished at Wide's exponent range the event is already certain.
    let far = |x: Wide| (-x * x * 0.5).exp().hi == 0.;
    let clear = far(ell.v / st.v) && far(peak_distance) && st.v < Wide::ONE;
    let payoff = if clear {
        if (peak_distance.hi < 0.) == knock_in {
            a()
        } else {
            Payoff::general(Jet::from(0.))
        }
    } else if knock_in {
        inc()
    } else if impossible || (eta != phi && k.v == ell.v) {
        Payoff::general(Jet::from(0.0))
    } else if eta == phi
        && (saturated || (ell.v / st.v).abs() >= Wide::from(0.01) || st.v > Wide::from(8.0))
    {
        if (k.v - ell.v).hi * eta > 0.0 {
            a() - c()
        } else {
            b() - d()
        }
    } else if eta != phi
        && strip.hi * eta > 0.0
        && strip.abs() <= Wide::from(0.01)
        && (k.v - ell.v).abs() <= Wide::from(0.01)
    {
        surviving_strip(z, bgk_coeff, eta, phi)
    } else if eta == phi || (ell.v / st.v).abs() < Wide::from(0.0001) {
        survival_payoff(ell, k, rt, qt, w, eta, phi)
    } else {
        strip_payoff(coords, phi, false, ge) - strip_payoff(coords, phi, true, ge)
    };
    let (rebate, geometry) = if clear && peak_distance.hi > 0. {
        (if knock_in { (-rt).exp() } else { Jet::from(0.) }, None)
    } else if clear && knock_in {
        (Jet::from(0.), None)
    } else if knock_in {
        (
            exp_cdf(-rt, (x2 - st) * eta) - exp_cdf(-rt + mu * ell * 2.0, (y2 - st) * eta),
            None,
        )
    } else {
        hit_rebate(ell, rt, qt, w, eta)
    };
    (payoff, rebate, geometry)
}

fn coefficient(x: Wide) -> ScaledJetCoeff {
    ScaledJetCoeff::from_dd_exp2(x.hi, x.lo, x.e)
}

fn jet_term<const M: usize>(g: [Wide; M], h: [[Wide; M]; M]) -> Jet2Term<M> {
    let mut term = Jet2Term::zero();
    for i in 0..M {
        term.grad[i] = coefficient(g[i]);
        for j in i..M {
            term.hess[i][j] = coefficient(h[i][j]);
            term.hess[j][i] = term.hess[i][j];
        }
    }
    term
}

// Reuse ql-ad's exact expansion for the primal as well as the market lanes.
fn sum_values(values: impl Iterator<Item = Wide>) -> f64 {
    let terms: Vec<_> = values.map(|v| (coefficient(v), [])).collect();
    f64::sum_products(&terms)
}

#[derive(Clone, Copy)]
enum FixedFlow {
    Vanilla,
    Rebate(Wide),
    AtHit,
}

fn deterministic_flow(
    ell: Wide,
    drift: Wide,
    down: bool,
    knock_in: bool,
    monitoring: MonitoringFrequency,
) -> FixedFlow {
    let crossed = (drift - ell).hi * if down { 1. } else { -1. } <= 0.;
    if crossed == knock_in {
        return FixedFlow::Vanilla;
    }
    if knock_in {
        return FixedFlow::Rebate(Wide::ONE);
    }
    match monitoring {
        MonitoringFrequency::Continuous => FixedFlow::AtHit,
        MonitoringFrequency::Discrete { observations } => {
            let m = Wide::from(observations as f64);
            let fraction = ell / drift;
            let mut date = (fraction * m).value().ceil().max(1.0) as usize;
            // Check a rounded integer against the wide crossing time.
            if Wide::from(date as f64) < fraction * m {
                date += 1;
            }
            if date > 1 && Wide::from((date - 1) as f64) >= fraction * m {
                date -= 1;
            }
            FixedFlow::Rebate(Wide::from(date.min(observations) as f64) / m)
        }
    }
}

fn deterministic_parts(
    z: [Jet; N],
    call: bool,
    flow: FixedFlow,
) -> (Payoff, Jet, Option<[Wide; 2]>) {
    let [ell, k, rt, qt, _, _] = z;
    let time = Jet::variable(Wide::ONE, 5);
    let drift = rt - qt;
    let discount = match flow {
        FixedFlow::AtHit => -ell - ell * qt / drift,
        FixedFlow::Rebate(fraction) => -rt * time * Jet::constant(fraction),
        FixedFlow::Vanilla => {
            let phi = if call { 1.0 } else { -1.0 };
            let intrinsic = if (drift.v - k.v).hi * phi >= 0.0 {
                let alpha = -qt * time;
                let beta = k - rt * time;
                let mut payoff = (Payoff::cdf(alpha, alpha.v.exp(), false, false)
                    - Payoff::cdf(beta, beta.v.exp(), true, false))
                    * phi;
                let larger = if call { alpha.v } else { beta.v };
                payoff.values = vec![larger.exp() * -(-(drift.v - k.v).abs()).exp_m1()];
                payoff
            } else {
                Payoff::general(Jet::from(0.0))
            };
            return (intrinsic, Jet::from(0.0), None);
        }
    };
    (Payoff::general(Jet::from(0.0)), discount.exp(), None)
}

// A linear contrast has an exactly zero common-scale tangent. Construct it
// in one exact lift, not as a difference of independently rounded ratios.
fn scale_contrast<T: Real>(a: T, b: T) -> (T, Wide) {
    let av = Wide::from(a.val());
    let bv = Wide::from(b.val());
    let exponent = (av.e + bv.e).div_euclid(2).max(av.e.max(bv.e) - 1024);
    let term = jet_term(
        [-bv.shift(-exponent), av.shift(-exponent)],
        [[Wide::ZERO; 2]; 2],
    );
    (
        T::lift_jet2_terms(&[a, b], 0.0, &[term]),
        (av * bv).shift(-exponent),
    )
}

// Active counterpart of surviving_strip. Over a short strip the two
// digitals can both round to zero while strike derivatives remain live.
fn short_strip<T: Real>(
    spec: &BarrierOptionSpec<T>,
    down: bool,
    width: T,
    shift_per_sd: f64,
) -> Option<T> {
    use ql_math::scaled_math::log_ratio;
    if spec.option_type.is_call() == down
        || spec.strike.val() <= 0.
        || width.val() <= 0.
        || !width.val().is_finite()
    {
        return None;
    }
    let eta = if down { 1. } else { -1. };
    let shift = width * shift_per_sd;
    let cut = log_ratio(spec.strike, spec.barrier) * eta + shift;
    let strip = cut / width;
    if !(0.0..=0.01).contains(&strip.val()) || cut.val() > 0.01 {
        return None;
    }
    if cut.val() == 0. {
        return Some(T::zero());
    }
    let a = (log_ratio(spec.spot, spec.barrier) * eta + shift) / width;
    let d = ((spec.rate - spec.div_yield) * spec.expiry / width - width * 0.5) * eta;
    if strip.val() * (1. + a.val() + d.val().abs()) > 0.25 {
        return None;
    }
    let mut out = T::zero();
    for (node, _, weight, _) in GL16 {
        for side in [-1., 1.] {
            let u = 0.5 + 0.5 * node * side;
            let z = strip * u;
            let killed = -(a * z * (-2.)).exp_m1();
            let payoff = (cut * ((u - 1.) * eta)).exp_m1() * (-eta);
            out += (z - a - d).norm_pdf() * killed * payoff * (0.5 * weight);
        }
    }
    Some(out * strip * spec.strike * (-spec.rate * spec.expiry).exp())
}

// A plain call is the difference of the share and strike digitals on
// the same event. At K <= 0 the event is unconditional for a call, and
// the signed cash leg still carries strike risk even at K = 0.
fn digital_legs<T: Real>(
    spec: &BarrierOptionSpec<T>,
    flow: Option<FixedFlow>,
    down: bool,
    knock_in: bool,
) -> T {
    use crate::{
        AnalyticBinaryBarrierEngine,
        BinaryBarrierPayoff::{AssetOrNothing, CashOrNothing},
        BinaryBarrierSettlement::{AtExpiry, AtHit},
        SingleBarrierBinarySpec,
    };
    let (s, k, r, q, t) = (
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.expiry,
    );
    let call = spec.option_type.is_call();
    match flow {
        Some(FixedFlow::Vanilla) if spec.vol.val() > 0. && k.val() > 0. => {
            return ql_vol::black_scholes_price(s, k, spec.vol, t, r, q, call);
        }
        Some(FixedFlow::Vanilla) => {
            let value = discounted_cash(s, -q * t) - discounted_cash(k, -r * t);
            return (if call { value } else { -value }).max_val(T::zero());
        }
        Some(FixedFlow::Rebate(fraction)) => {
            return discounted_cash(spec.rebate, -r * t * fraction.value());
        }
        Some(FixedFlow::AtHit) => {
            let wall = ql_math::scaled_math::log_ratio(spec.barrier, s);
            return discounted_cash(spec.rebate, -r * wall / (r - q));
        }
        None => {}
    }
    let width = spec.vol * t.sqrt();
    let shift = spec.monitoring.shift_per_sd();
    let binary = |option_type, strike, barrier_type, payoff_type, settlement| {
        AnalyticBinaryBarrierEngine::value(
            &SingleBarrierBinarySpec {
                option_type,
                barrier_type,
                payoff_type,
                settlement,
                spot: s,
                strike,
                barrier: spec.barrier,
                rate: r,
                div_yield: q,
                vol: spec.vol,
                expiry: t,
            },
            shift,
        )
    };
    let event = |payment| {
        binary(
            spec.option_type,
            k.max_val(T::zero()),
            spec.barrier_type,
            payment,
            AtExpiry,
        )
    };
    let intrinsic = if let Some(strip) = short_strip(spec, down, width, shift) {
        if knock_in {
            ql_vol::black_scholes_price(s, k, spec.vol, t, r, q, call) - strip
        } else {
            strip
        }
    } else {
        (event(AssetOrNothing) - event(CashOrNothing { cash: k })) * if call { 1. } else { -1. }
    };
    if spec.rebate.val() == 0. && !spec.rebate.has_nonzero_derivative_lanes() {
        return intrinsic;
    }
    let opposite = match (down, knock_in) {
        (true, true) => BarrierType::DownOut,
        (true, false) => BarrierType::DownIn,
        (false, true) => BarrierType::UpOut,
        (false, false) => BarrierType::UpIn,
    };
    intrinsic
        + binary(
            OptionType::Call,
            T::zero(),
            opposite,
            CashOrNothing { cash: spec.rebate },
            if knock_in { AtExpiry } else { AtHit },
        )
}

fn price_wide<T: Real>(spec: &BarrierOptionSpec<T>, vanilla: bool) -> T {
    let down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    let knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    if spec.expiry.val() <= 0.0 {
        if !vanilla && knock_in {
            return spec.rebate;
        }
        let intrinsic = if spec.option_type.is_call() {
            spec.spot - spec.strike
        } else {
            spec.strike - spec.spot
        };
        return intrinsic.max_val(T::zero());
    }
    // Relative coordinates keep their Jacobians O(1), even for subnormal T.
    let x = [
        spec.rebate,
        spec.spot,
        spec.barrier,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.vol,
        spec.expiry,
    ];
    // Nonfinite coordinates cannot satisfy the Gaussian tail's convergence
    // test. Check only a live price, after settled and triggered payoffs.
    if x.iter().any(|v| !v.val().is_finite()) {
        return T::from_f64(f64::NAN);
    }
    let v = x.map(|x| Wide::from(x.val()));
    let deterministic = spec.vol.val() <= 0.0;
    let w = if deterministic {
        Wide::ZERO
    } else {
        v[6] * v[6] * v[7]
    };
    let rt = v[4] * v[7];
    let qt = v[5] * v[7];
    let ell = dd_ln_ratio(spec.barrier.val(), spec.spot.val());
    let flow = if vanilla {
        Some(FixedFlow::Vanilla)
    } else if deterministic {
        Some(deterministic_flow(
            ell,
            rt - qt,
            down,
            knock_in,
            spec.monitoring,
        ))
    } else {
        None
    };
    if v[3].hi <= 0. {
        return digital_legs(spec, flow, down, knock_in);
    }
    let coordinates = [
        ell,
        dd_ln_ratio(spec.strike.val(), spec.spot.val()),
        rt,
        qt,
        w.sqrt(),
        Wide::ZERO,
    ];
    let bgk_coeff = match spec.monitoring {
        MonitoringFrequency::Discrete { observations } if observations > 0 && !vanilla => {
            Wide::from(if down { BGK_BETA } else { -BGK_BETA })
                / Wide::from(observations as f64).sqrt()
        }
        _ => Wide::ZERO,
    };
    let z = std::array::from_fn(|i| Jet::variable(coordinates[i], i));
    let (payoff, q, geometry) = if let Some(fixed) = flow
        && deterministic
    {
        deterministic_parts(z, spec.option_type.is_call(), fixed)
    } else if vanilla {
        let [_, k, rt, qt, st, _] = payoff_coordinates(z, Wide::ZERO);
        (
            bs_pair(
                -qt,
                k - rt,
                st,
                if spec.option_type.is_call() {
                    1.0
                } else {
                    -1.0
                },
            ),
            Jet::from(0.0),
            None,
        )
    } else {
        continuous_parts(z, down, spec.option_type.is_call(), knock_in, bgk_coeff)
    };
    let value = sum_values(
        payoff
            .values
            .into_iter()
            .map(|a| v[1] * a)
            .chain(std::iter::once(v[0] * q.v)),
    );
    if T::derivative_order() == 0 {
        return T::from_f64(value);
    }
    // A quadratic lift cannot supply higher derivatives. Keep the wide
    // price and differentiate the exact share and cash legs in live T.
    if T::derivative_order() > 2 {
        let active = digital_legs(spec, flow, down, knock_in);
        return T::from_f64(value) + (active - active.val());
    }
    let rate_scale = Wide::ONE.shift(-v[7].e);
    let scale = [
        Wide::ONE,
        v[1],
        v[2],
        v[3],
        rate_scale,
        rate_scale,
        if deterministic { Wide::ONE } else { v[6] },
        v[7],
    ];
    let mut j = [[Wide::ZERO; 8]; N];
    j[0][1] = -Wide::ONE;
    j[0][2] = Wide::ONE;
    j[1][1] = -Wide::ONE;
    j[1][3] = Wide::ONE;
    j[2][4] = rate_scale * v[7];
    j[3][5] = rate_scale * v[7];
    j[4][6] = coordinates[4];
    j[5][7] = Wide::ONE;
    let mut strip_j = j;
    strip_j[1][1] = Wide::ZERO;
    strip_j[1][2] = -Wide::ONE;
    let gradient = |f: Jet, i: usize| (0..N).fold(Wide::ZERO, |s, n| s + f.g[n] * j[n][i]);
    // Every mixed term here has a linear rate, volatility or time column.
    // Its sole nonzero map is k -> k - 2. The log price terms are pulled
    // back separately below, including their coordinate curvature.
    let hessian = |f: Jet, i: usize, k: usize, strip: bool| {
        debug_assert!(k >= 4);
        let m = k - 2;
        let jac = if strip { &strip_j } else { &j };
        (0..N).fold(Wide::ZERO, |s, n| s + f.h[n][m] * jac[n][i] * j[m][k])
    };
    // These contrasts represent dH/H-dS/S, dK/K-dS/S and dK/K-dH/H.
    // Store their quadratic form directly, never a rounded physical Euler sum.
    let (xh, nh) = scale_contrast(x[1], x[2]);
    let (xk, nk) = scale_contrast(x[1], x[3]);
    let (xkh, nkh) = scale_contrast(x[2], x[3]);
    let mut terms = Vec::with_capacity(payoff.terms.len() + 1);
    for piece in payoff.terms {
        let strip = matches!(&piece, PayoffTerm::Strip(_));
        let cash = matches!(&piece, PayoffTerm::Cash(_));
        let mut g = [Wide::ZERO; 11];
        let mut h = [[Wide::ZERO; 11]; 11];
        match piece {
            PayoffTerm::General(a) | PayoffTerm::Strip(a) | PayoffTerm::Cash(a) => {
                let prefactor = if strip || cash { 3 } else { 1 };
                let amount = v[prefactor];
                let (other, norm) = if strip { (10, nkh) } else { (9, nk) };
                g[prefactor] = a.v;
                g[8] = amount * a.g[0] / nh;
                g[other] = amount * a.g[1] / norm;
                let sign = if strip { 1.0 } else { -1.0 };
                h[8][8] = amount * (a.h[0][0] + a.g[0] * sign) / nh / nh;
                h[8][other] = amount
                    * (a.h[0][1] + if prefactor == 3 { a.g[0] } else { Wide::ZERO })
                    / nh
                    / norm;
                h[other][other] = amount
                    * (a.h[1][1] + a.g[1] * if prefactor == 3 { 1.0 } else { -1.0 })
                    / norm
                    / norm;

                for i in 1..8 {
                    if i >= 4 {
                        g[i] = amount * gradient(a, i) / scale[i];
                    }
                    for k in i.max(4)..8 {
                        let dpay = hessian(a, i, k, strip)
                            + if i == prefactor {
                                gradient(a, k)
                            } else {
                                Wide::ZERO
                            };
                        h[i][k] = amount * dpay / scale[i] / scale[k];
                    }
                }
            }
            PayoffTerm::Cdf {
                log,
                value,
                cash,
                reflected,
            } => {
                let mut powers = [Wide::ZERO; 8];
                for (i, power) in powers.iter_mut().enumerate().skip(4) {
                    *power = gradient(log, i);
                }
                let c = if reflected {
                    (rt - qt) / w * 2.0
                } else {
                    Wide::ZERO
                };
                let ph = if reflected {
                    c + Wide::from(if cash { -1.0 } else { 1.0 })
                } else {
                    Wide::ZERO
                };
                let amount = v[1] * value;
                // Anchor the share leg on H near c=0, or on S near c=-1,
                // so neither small power is recovered by subtracting ones.
                let anchor_h = reflected && !cash && c.abs() < ph.abs();
                let prefactor = if cash {
                    3
                } else if anchor_h {
                    2
                } else {
                    1
                };
                g[prefactor] = amount / v[prefactor];
                g[8] = amount * if anchor_h { c } else { ph } / nh;
                if reflected {
                    h[8][8] = amount * ph * c / nh / nh;
                    if cash {
                        h[8][10] = amount * ph / nh / nkh;
                    }
                }
                powers[1] = if reflected {
                    if cash { Wide::ONE - c } else { -c }
                } else if cash {
                    Wide::ZERO
                } else {
                    Wide::ONE
                };
                powers[2] = ph;
                powers[3] = if cash { Wide::ONE } else { Wide::ZERO };
                for i in 1..8 {
                    if i >= 4 {
                        g[i] = amount * powers[i] / scale[i];
                    }
                    for k in i.max(4)..8 {
                        let factor = hessian(log, i, k, false) + powers[i] * powers[k];
                        h[i][k] = amount * factor / scale[i] / scale[k];
                    }
                }
            }
        }
        terms.push(jet_term(g, h));
    }
    // Terminal first-passage density avoids cancellation of saturated rebate
    // terms. For discrete monitoring include the moving log-barrier chain rule.
    let shift = bgk_coeff * coordinates[4];
    let ell = coordinates[0] - shift;
    let drift = rt - qt - w * 0.5;
    let distance = ell - drift;
    let mut qt_final = q.g[5] / v[7];
    let mut time: [Wide; 8] = std::array::from_fn(|i| hessian(q, i, 7, false) / scale[i] / v[7]);
    if !vanilla && !deterministic {
        let qt_hit = (-rt - distance * distance / w * 0.5).exp() * ell.abs() * Wide::inv_sqrt_tau()
            / w.sqrt()
            / v[7];
        let geom = (w - ell * distance) / (ell * w);
        let ell_t = -shift / v[7] * 0.5;
        time[1] = -qt_hit * geom / v[1];
        time[2] = qt_hit * geom / v[2];
        time[4] = qt_hit * v[7] * (distance / w - Wide::ONE);
        time[5] = -qt_hit * v[7] * distance / w;
        time[6] = qt_hit * (distance * distance / w - distance - Wide::ONE - geom * shift) / v[6];
        time[7] = qt_hit
            * (-rt + (ell * ell - drift * drift) / w * 0.5 - Wide::from(1.5) - geom * shift * 0.5)
            / v[7];
        qt_final = (if knock_in {
            -v[4] * q.v - qt_hit
        } else {
            qt_hit
        }) + q.g[0] * ell_t;
        if knock_in {
            for i in 1..7 {
                time[i] = -v[4] * gradient(q, i) / scale[i]
                    - time[i]
                    - if i == 4 { q.v } else { Wide::ZERO };
            }
            time[7] = -v[4] * qt_final - time[7];
        }
        for i in 1..8 {
            let q_ell_i = (0..N).fold(Wide::ZERO, |s, n| s + q.h[0][n] * j[n][i]) / scale[i];
            time[i] = time[i]
                + q_ell_i * ell_t
                + q.g[0]
                    * match i {
                        6 => ell_t / v[6],
                        7 => -ell_t / v[7] * 0.5,
                        _ => Wide::ZERO,
                    };
        }
    }
    let mut g = [Wide::ZERO; 11];
    let mut h = [[Wide::ZERO; 11]; 11];
    g[0] = q.v;
    for i in 1..8 {
        let dq = if i == 7 {
            qt_final
        } else {
            gradient(q, i) / scale[i]
        };
        if i >= 4 {
            g[i] = v[0] * dq;
        }
        h[0][i] = dq;
        for k in i.max(4)..8 {
            h[i][k] = v[0]
                * if k == 7 {
                    time[i]
                } else {
                    hessian(q, i, k, false) / scale[i] / scale[k]
                };
        }
    }
    g[8] = v[0] * q.g[0] / nh;
    // Degree-zero rebate geometry. Choose the representation retaining the
    // smaller diagonal before taking its difference with the first derivative.
    let [ss, hh] = geometry.unwrap_or([q.h[0][0] + q.g[0], q.h[0][0] - q.g[0]]);
    if ss.abs() <= hh.abs() {
        h[8][8] = v[0] * ss / nh / nh;
        h[2][8] = -v[0] * q.g[0] / v[2] / nh;
    } else {
        h[8][8] = v[0] * hh / nh / nh;
        h[1][8] = -v[0] * q.g[0] / v[1] / nh;
    }
    terms.push(jet_term(g, h));
    let inputs = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], xh, xk, xkh];
    T::lift_jet2_terms(&inputs, value, &terms)
}

pub fn price_barrier_option<T: Real>(spec: &BarrierOptionSpec<T>) -> T {
    let down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    // Contractual breach is tested against the contractual barrier.  The BGK
    // continuity correction only changes the analytic barrier used after the
    // initial-state check; using it here incorrectly knocks in/out a trade
    // that starts between the true and adjusted levels.
    let breached = if down {
        spec.spot.val() <= spec.barrier.val()
    } else {
        spec.spot.val() >= spec.barrier.val()
    };
    let knocked_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    if breached && !knocked_in {
        return spec.rebate;
    }
    if !breached && !spec.monitoring.has_future_checks() && knocked_in {
        return if spec.expiry.val() <= 0. {
            spec.rebate
        } else {
            discounted_cash(spec.rebate, -spec.rate * spec.expiry)
        };
    }
    price_wide(spec, breached || !spec.monitoring.has_future_checks())
}

pub fn barrier_option_greeks_dual5(spec: &BarrierOptionSpec<f64>) -> (f64, [f64; 5]) {
    let d = BarrierOptionSpec {
        option_type: spec.option_type,
        barrier_type: spec.barrier_type,
        spot: Dual::<5>::variable(spec.spot, 0),
        strike: Dual::from_value(spec.strike),
        barrier: Dual::from_value(spec.barrier),
        rebate: Dual::from_value(spec.rebate),
        rate: Dual::variable(spec.rate, 2),
        div_yield: Dual::variable(spec.div_yield, 3),
        vol: Dual::variable(spec.vol, 1),
        expiry: Dual::variable(spec.expiry, 4),
        monitoring: spec.monitoring,
    };
    let p = price_barrier_option(&d);
    (p.val, [p.d[0], p.d[1], p.d[2], p.d[3], -p.d[4]])
}
