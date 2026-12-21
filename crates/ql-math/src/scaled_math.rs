//! Scaled double-double log and exponential functions for sensitive cash and probability differences.
use ql_ad::ScaledJetCoeff;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dd(pub(crate) f64, pub(crate) f64);

impl Dd {
    pub(crate) fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    pub(crate) fn scaled(self) -> ScaledJetCoeff {
        ScaledJetCoeff::from_dd_exp2(self.0, self.1, 0)
    }
}

const DD_LN2: Dd = Dd(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

pub(crate) fn dd_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let v = hi - a;
    Dd(hi, (a - (hi - v)) + (b - v))
}

fn dd_quick_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    Dd(hi, b - (hi - a))
}

fn dd_two_prod(a: f64, b: f64) -> Dd {
    let hi = a * b;
    Dd(hi, a.mul_add(b, -hi))
}

pub(crate) fn dd_add(a: Dd, b: Dd) -> Dd {
    let hi = dd_two_sum(a.0, b.0);
    let lo = dd_two_sum(a.1, b.1);
    let sum = dd_quick_two_sum(hi.0, hi.1 + lo.0);
    dd_quick_two_sum(sum.0, sum.1 + lo.1)
}

pub(crate) fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, Dd(-b.0, -b.1))
}

pub(crate) fn dd_add_f64(a: Dd, b: f64) -> Dd {
    dd_add(a, Dd(b, 0.0))
}

fn dd_sub_f64(a: Dd, b: f64) -> Dd {
    dd_add_f64(a, -b)
}

pub(crate) fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = dd_two_prod(a.0, b.0);
    dd_quick_two_sum(p.0, p.1 + a.0 * b.1 + a.1 * b.0 + a.1 * b.1)
}

pub(crate) fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = dd_two_prod(a.0, b);
    dd_quick_two_sum(p.0, p.1 + a.1 * b)
}

pub(crate) fn dd_div(a: Dd, b: Dd) -> Dd {
    let q = a.0 / b.0;
    let r = dd_sub(a, dd_mul_f64(b, q));
    let q2 = r.0 / b.0;
    let r = dd_sub(r, dd_mul_f64(b, q2));
    dd_add_f64(dd_two_sum(q, q2), r.0 / b.0)
}

pub(crate) fn dd_div_f64(a: Dd, b: f64) -> Dd {
    dd_div(a, Dd(b, 0.0))
}

fn dd_ldexp(mut x: Dd, mut k: i32) -> Dd {
    // Bounded factors also handle subnormal inputs and final underflow.
    while k != 0 {
        let step = k.clamp(-512, 512);
        let scale = 2.0_f64.powi(step);
        x = Dd(x.0 * scale, x.1 * scale);
        k -= step;
    }
    dd_two_sum(x.0, x.1)
}

pub(crate) fn dd_exp_reduced(x: Dd) -> (Dd, i32) {
    let k = (x.0 * std::f64::consts::LOG2_E).round() as i32;
    let r = dd_sub(x, dd_mul_f64(DD_LN2, k as f64));
    // exp(r)-1 through degree 26, |r| <= ln(2)/2; no rounded 1/n! table.
    let mut p = Dd(1.0, 0.0);
    for n in (2..=26).rev() {
        p = dd_add_f64(dd_div_f64(dd_mul(r, p), n as f64), 1.0);
    }
    (dd_mul(r, p), k)
}

pub(crate) fn dd_expm1(x: Dd) -> Dd {
    if x.0 < -1075.0 * std::f64::consts::LN_2 {
        return Dd(-1.0, 0.0);
    }
    let (r, k) = dd_exp_reduced(x);
    if k == 0 {
        r
    } else {
        dd_sub_f64(dd_ldexp(dd_add_f64(r, 1.0), k), 1.0)
    }
}

pub(crate) fn dd_exp(x: Dd) -> Dd {
    if x.0 < -1075.0 * std::f64::consts::LN_2 {
        return Dd(0.0, 0.0);
    }
    let (r, k) = dd_exp_reduced(x);
    dd_ldexp(dd_add_f64(r, 1.0), k)
}

pub(crate) fn dd_ln_pos(x: Dd) -> Dd {
    let (x, offset) = if x.0 < f64::MIN_POSITIVE {
        (dd_ldexp(x, 54), -54)
    } else {
        (x, 0)
    };
    let mut k = ((x.0.to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let mut m = dd_ldexp(x, -k);
    if m.0 == 0.5 && m.1 <= 0.0 {
        m = dd_ldexp(m, 1);
        k -= 1;
    }
    // m in (1/2, 1]: m-1 is exact for scalar inputs, including near one.
    let d = dd_sub_f64(m, 1.0);
    let x0 = d.to_f64().ln_1p();
    let em1 = dd_expm1(Dd(x0, 0.0));
    let correction = dd_div(dd_sub(d, em1), dd_add_f64(em1, 1.0));
    let correction = dd_sub(correction, dd_mul_f64(dd_mul(correction, correction), 0.5));
    dd_add(
        dd_add_f64(correction, x0),
        dd_mul_f64(DD_LN2, (k + offset) as f64),
    )
}

/// Natural log of a positive normalized scaled coefficient.
pub fn scaled_ln(x: ScaledJetCoeff) -> ScaledJetCoeff {
    if !x.hi.is_finite() || x.hi <= 0. {
        return ScaledJetCoeff::from_f64(x.hi.ln());
    }
    if x.exp2 == 0 || x.exp2 == 1 {
        let v = dd_ldexp(Dd(x.hi, x.lo), x.exp2 as i32);
        let d = dd_sub_f64(v, 1.);
        if d.0.abs() < 1e-16 {
            return dd_sub(d, dd_mul_f64(dd_mul(d, d), 0.5)).scaled();
        }
        return dd_ln_pos(v).scaled();
    }
    let hi = x.exp2 as f64;
    let low = (i128::from(x.exp2) - hi as i128) as f64;
    dd_add(dd_ln_pos(Dd(x.hi, x.lo)), dd_mul(DD_LN2, Dd(hi, low))).scaled()
}

/// Two-part exponential, with binary range reduction before final scaling.
/// Far tails beyond |x|=10,000 use the scaled coefficient's log-product convention.
pub fn scaled_exp(x: ScaledJetCoeff) -> ScaledJetCoeff {
    let v = x.to_f64();
    if v.abs() < 1e-16 {
        return ScaledJetCoeff::from_f64(1.) + (x + x * x * 0.5);
    }
    if !v.is_finite() || v.abs() > 10000. {
        return ScaledJetCoeff::from_log_product(1., v);
    }
    let low = (x - ScaledJetCoeff::from_f64(v)).to_f64();
    let (em1, k) = dd_exp_reduced(Dd(v, low));
    dd_add_f64(em1, 1.).scaled().scale_exp2(i64::from(k))
}

pub(crate) fn dd_ln_f64(x: f64) -> Dd {
    dd_ln_pos(Dd(x, 0.0))
}

/// Natural log of one plus a coefficient, preserving a near-zero input.
pub fn scaled_ln_1p(r: ScaledJetCoeff) -> ScaledJetCoeff {
    if r.is_zero() {
        return r;
    }
    if r.to_f64().abs() >= 0.125 {
        return scaled_ln(ScaledJetCoeff::from_f64(1.) + r);
    }
    let (mut sum, mut term) = (r, r);
    for n in 2..=40 {
        term = -term * r;
        sum = sum + term / f64::from(n);
        if term.exp2 < r.exp2.saturating_sub(110) {
            break;
        }
    }
    sum
}

/// exp(x)−1 without subtracting two rounded unit marks.
pub fn scaled_exp_m1(x: ScaledJetCoeff) -> ScaledJetCoeff {
    let h = x.to_f64();
    if h.abs() < 1e-16 {
        return x + x * x * (ScaledJetCoeff::from_f64(0.5) + x / 6.);
    }
    if h.abs() < 0.5 {
        return dd_expm1(Dd(h, (x - ScaledJetCoeff::from_f64(h)).to_f64())).scaled();
    }
    scaled_exp(x) - ScaledJetCoeff::from_f64(1.)
}
