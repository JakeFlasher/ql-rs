use crate::{bivariate_normal_cdf, inv_norm_cdf};
use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff};

fn clamp_unit<T: Real>(x: T) -> T {
    // `min_val`/`max_val` are value-selecting operations; on a NaN they would
    // otherwise select the finite bound and erase the invalid input (and any
    // poisoned forward lanes).  Propagate the failure before tail clamping.
    if !x.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    x.max_val(T::from_f64(1e-14))
        .min_val(T::from_f64(1.0 - 1e-14))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GaussianCopula<T: Real> {
    pub rho: T,
}
impl<T: Real> GaussianCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        bivariate_normal_cdf(
            inv_norm_cdf(clamp_unit(u)),
            inv_norm_cdf(clamp_unit(v)),
            self.rho,
        )
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let x = inv_norm_cdf(clamp_unit(u));
        let y = inv_norm_cdf(clamp_unit(v));
        ((y - self.rho * x) / (T::one() - self.rho * self.rho).sqrt()).norm_cdf()
    }
    pub fn kendall_tau(&self) -> T {
        T::from_f64(2.0 / std::f64::consts::PI)
            * (self.rho / (T::one() - self.rho * self.rho).sqrt()).atan()
    }
    pub fn spearman_rho(&self) -> T {
        let x = self.rho * 0.5;
        T::from_f64(6.0 / std::f64::consts::PI) * (x / (T::one() - x * x).sqrt()).atan()
    }
}

/// Clayton copula with supported parameter domain `theta >= 0`.
///
/// The checked methods require interior probabilities. Legacy unchecked methods
/// also accept negative theta, using the zero-truncated defining expression.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClaytonCopula<T: Real> {
    pub theta: T,
}

// G = (ln C - a - b) / theta, analytic even at theta=0. Keep theta outside
// this jet so its subnormal factors survive later probability rescaling.
fn clayton_excess_small(theta: Dual2<3>, a: Dual2<3>, b: Dual2<3>) -> Dual2<3> {
    fn expm1_over_x(x: Dual2<3>) -> Dual2<3> {
        if x.val.abs() > 1e-3 {
            return x.exp_m1() / x;
        }
        let mut p = Dual2::one();
        for k in (2..=13).rev() {
            p = Dual2::one() + x * p / k as f64;
        }
        p
    }

    fn neg_ln1p_neg_over_w(w: Dual2<3>) -> Dual2<3> {
        if w.val.abs() > 1e-3 {
            return -(-w).ln_1p() / w;
        }
        let mut p = Dual2::from_value(1.0 / 17.0);
        for k in (1..=16).rev() {
            p = Dual2::from_value(1.0 / k as f64) + w * p;
        }
        p
    }

    let pa = -a * expm1_over_x(theta * a);
    let pb = -b * expm1_over_x(theta * b);
    let w = (theta * pa) * (theta * pb);
    pa * pb * neg_ln1p_neg_over_w(w)
}

fn sc_from(x: f64) -> ScaledJetCoeff {
    ScaledJetCoeff::from_f64(x)
}

fn sc_neg(a: ScaledJetCoeff) -> ScaledJetCoeff {
    -a
}

fn sc_mul(a: ScaledJetCoeff, b: ScaledJetCoeff) -> ScaledJetCoeff {
    if !a.hi.is_finite() || !b.hi.is_finite() {
        return sc_from(a.hi * b.hi);
    }
    if a.is_zero() || b.is_zero() {
        return ScaledJetCoeff::ZERO;
    }
    let hi = a.hi * b.hi;
    let lo = a.hi.mul_add(b.hi, -hi) + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    ScaledJetCoeff::from_dd_exp2(hi, lo, a.exp2.saturating_add(b.exp2))
}

fn sc_mul_f64(a: ScaledJetCoeff, f: f64) -> ScaledJetCoeff {
    sc_mul(a, sc_from(f))
}

fn sc_div_f64(a: ScaledJetCoeff, d: f64) -> ScaledJetCoeff {
    let b = sc_from(d);
    if !a.hi.is_finite() || !b.hi.is_finite() || b.is_zero() {
        return sc_from(a.hi / b.hi);
    }
    let q = a.hi / b.hi;
    let rem = (-q).mul_add(b.hi, a.hi) + a.lo;
    ScaledJetCoeff::from_dd_exp2(q, rem / b.hi, a.exp2.saturating_sub(b.exp2))
}

fn sc_add(a: ScaledJetCoeff, b: ScaledJetCoeff) -> ScaledJetCoeff {
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    }
    if !a.hi.is_finite() || !b.hi.is_finite() {
        return sc_from(a.hi + b.hi);
    }
    if a.is_zero() {
        return b;
    }
    if b.is_zero() {
        return a;
    }
    let (a, b) = if a.exp2 >= b.exp2 { (a, b) } else { (b, a) };
    let shift = b.exp2.saturating_sub(a.exp2);
    if shift < -1074 {
        return a;
    }
    let scale = 2.0_f64.powi(shift as i32);
    let (hi, rem) = two_sum(a.hi, b.hi * scale);
    let (lo, tail) = two_sum(a.lo, b.lo * scale);
    let (hi, rem) = two_sum(hi, rem + lo);
    ScaledJetCoeff::from_dd_exp2(hi, rem + tail, a.exp2)
}

// The split ln(2) product is exact for |k| < 2^21. Beyond this range no
// binary64 input seeds or inverse probabilities can recover a nonzero jet.
fn sc_exp(x: f64) -> ScaledJetCoeff {
    if !x.is_finite() {
        return sc_from(x.exp());
    }
    if x < -1.0e6 {
        return ScaledJetCoeff::ZERO;
    }
    if x > 1.0e6 {
        return sc_from(f64::INFINITY);
    }
    let k = (x * std::f64::consts::LOG2_E).round();
    let r = (x - k * 0.693_147_180_369_123_8) - k * 1.908_214_929_270_587_7e-10;
    sc_from(r.exp()).scale_exp2(k as i64)
}

fn clayton_small_jet(t: f64, a: f64, b: f64, conditional: bool) -> (f64, Jet2Term<3>) {
    let g = clayton_excess_small(
        Dual2::variable(t, 0),
        Dual2::variable(a, 1),
        Dual2::variable(b, 2),
    );
    let t_sc = sc_from(t);
    let et = g.val + t * g.d1[0];
    let ett = 2.0 * g.d1[0] + t * g.d2[0][0];
    let bar_p = sc_neg(sc_mul_f64(t_sc, g.d1[1]));
    let p = sc_add(sc_from(1.0), sc_neg(bar_p));
    let q = sc_add(sc_from(1.0), sc_mul_f64(t_sc, g.d1[2]));
    let l_ta = sc_from(g.d1[1] + t * g.d2[0][1]);
    let l_tb = sc_from(g.d1[2] + t * g.d2[0][2]);
    let e = sc_mul_f64(t_sc, g.val);
    let ba = sc_add(sc_from(b), e);
    let ab = sc_add(sc_from(a), e);
    let l = sc_add(sc_from(a + b), e).to_f64();
    let mut term = Jet2Term::zero();
    if conditional {
        let tp1 = t + 1.0;
        let m = sc_mul_f64(ba, tp1).to_f64();
        let m_t = sc_add(ba, sc_from(tp1 * et));
        let m_tt = sc_from(2.0 * et + tp1 * ett);
        let m_a = sc_neg(sc_mul_f64(bar_p, tp1));
        let m_b = sc_mul_f64(q, tp1);
        let m_ta = sc_add(sc_neg(bar_p), sc_mul_f64(l_ta, tp1));
        let m_tb = sc_add(q, sc_mul_f64(l_tb, tp1));
        // Factor theta before forming any curvature: m_b - 1 would otherwise
        // round to zero at subnormal theta, before the 1/v² rescaling.
        // The equivalent weight identity also avoids G_aa - G_a cancellation
        // at theta=1 with probabilities near one.
        let aa = sc_mul(
            sc_mul_f64(bar_p, tp1),
            sc_add(sc_mul_f64(p, 1.0 - t), sc_mul_f64(bar_p, t + 2.0)),
        );
        let bb = sc_mul_f64(
            t_sc,
            tp1 * (g.d2[2][2] + (1.0 + t * g.d1[2]) * (1.0 + tp1 * g.d1[2])),
        );
        let ab = sc_mul_f64(
            t_sc,
            tp1 * (g.d2[1][2] + tp1 * g.d1[1] * (1.0 + t * g.d1[2])),
        );
        term.grad = [
            sc_mul(sc_exp(m), m_t),
            sc_mul(sc_exp(m - a), m_a),
            sc_mul(sc_exp(m - b), m_b),
        ];
        term.hess[0][0] = sc_mul(sc_exp(m), sc_add(m_tt, sc_mul(m_t, m_t)));
        term.hess[0][1] = sc_mul(sc_exp(m - a), sc_add(m_ta, sc_mul(m_t, m_a)));
        term.hess[0][2] = sc_mul(sc_exp(m - b), sc_add(m_tb, sc_mul(m_t, m_b)));
        term.hess[1][1] = sc_mul(sc_exp(m - 2.0 * a), aa);
        term.hess[2][2] = sc_mul(sc_exp(m - 2.0 * b), bb);
        term.hess[1][2] = sc_mul(sc_exp(m - a - b), ab);
        (m.exp(), term)
    } else {
        let ba = ba.to_f64();
        let ab = ab.to_f64();
        term.grad = [
            sc_mul_f64(sc_exp(l), et),
            sc_mul(sc_exp(ba), p),
            sc_mul(sc_exp(ab), q),
        ];
        term.hess[0][0] = sc_mul_f64(sc_exp(l), ett + et * et);
        term.hess[0][1] = sc_mul(sc_exp(ba), sc_add(l_ta, sc_mul_f64(p, et)));
        term.hess[0][2] = sc_mul(sc_exp(ab), sc_add(l_tb, sc_mul_f64(q, et)));
        term.hess[1][1] = sc_mul(
            sc_exp(ba - a),
            sc_mul_f64(t_sc, g.d2[1][1] + (1.0 + t * g.d1[1]) * g.d1[1]),
        );
        term.hess[2][2] = sc_mul(
            sc_exp(ab - b),
            sc_mul_f64(t_sc, g.d2[2][2] + (1.0 + t * g.d1[2]) * g.d1[2]),
        );
        term.hess[1][2] = sc_mul(
            sc_exp(e.to_f64()),
            sc_add(sc_mul_f64(t_sc, g.d2[1][2]), sc_mul(p, q)),
        );
        (l.exp(), term)
    }
}

// x * expm1(theta * y) + y, retaining the residual when 1 + theta*x = 0.
fn clayton_k(t: f64, x: f64, y: f64) -> ScaledJetCoeff {
    let ty = t * y;
    if ty.abs() <= 0.5 {
        let mut rel = 1.0;
        for k in (3..=16).rev() {
            rel = 1.0 + ty * rel / k as f64;
        }
        rel *= ty * 0.5;
        sc_add(sc_from(y * (1.0 + t * x)), sc_from(y * (t * x) * rel))
    } else {
        sc_add(sc_from(y - x), sc_mul_f64(sc_exp(ty), x))
    }
}

fn clayton_positive_jet(t: f64, a: f64, b: f64, conditional: bool) -> (f64, Jet2Term<3>) {
    let (a_star, b_star) = if a <= b { (a, b) } else { (b, a) };
    let delta_ab = a_star - b_star;
    let e_delta = sc_exp(t * delta_ab);
    let e_astar = sc_exp(t * a_star);
    let m_astar = -(t * a_star).exp_m1();
    let m_bstar = -(t * b_star).exp_m1();
    let delta = sc_mul_f64(e_delta, m_bstar);
    let dv = delta.to_f64();
    let d = 1.0 + dv;
    let phi1 = if dv <= 1e-4 {
        1.0 - dv * (0.5 - dv * (1.0 / 3.0 - 0.25 * dv))
    } else {
        dv.ln_1p() / dv
    };
    let big_l = sc_mul_f64(delta, phi1);
    let p_star = sc_from(1.0 / d);
    let bar_p_star = sc_div_f64(delta, d);
    let q_star = sc_div_f64(e_delta, d);
    let bar_q_star = sc_from(m_astar / d);
    let (p, bar_p, q, bar_q) = if a <= b {
        (p_star, bar_p_star, q_star, bar_q_star)
    } else {
        (q_star, bar_q_star, p_star, bar_p_star)
    };
    let neg_l_over_t = sc_neg(sc_div_f64(big_l, t));
    let ba = if a <= b {
        neg_l_over_t
    } else {
        sc_add(sc_from(b - a), neg_l_over_t)
    };
    let ab = if a <= b {
        sc_add(sc_from(a - b), neg_l_over_t)
    } else {
        neg_l_over_t
    };
    let l = sc_add(sc_from(a_star), neg_l_over_t).to_f64();
    let e = sc_add(sc_from(-b_star), neg_l_over_t);
    // Equivalent to q_star*delta_ab - r*a_star, without subtracting nearly
    // equal exponentials when b_star is near zero.
    let l_big_t = sc_neg(sc_mul(q_star, clayton_k(t, a_star, b_star)));
    // Divide twice: forming theta² first would overflow for finite curvature.
    let l_t = sc_div_f64(
        sc_div_f64(sc_add(big_l, sc_neg(sc_mul_f64(l_big_t, t))), t),
        t,
    );
    let pq = sc_mul(p, q);
    let l_ta = sc_mul(pq, clayton_k(t, a, b));
    let l_tb = sc_mul(pq, clayton_k(t, b, a));
    let l_big_tt = sc_neg(sc_add(sc_mul_f64(l_ta, a), sc_mul_f64(l_tb, b)));
    let l_tt = sc_neg(sc_div_f64(sc_add(l_big_tt, sc_mul_f64(l_t, 2.0)), t));
    let tp1 = sc_add(sc_from(t), sc_from(1.0));
    let mut term = Jet2Term::zero();
    if conditional {
        let m = sc_mul(tp1, ba).to_f64();
        // Cancel -L/theta + theta*(L/theta²) before floating-point evaluation.
        let one_plus_inv_t = 1.0 + 1.0 / t;
        let tail = sc_add(
            sc_div_f64(sc_div_f64(big_l, t), t),
            sc_neg(sc_mul_f64(l_big_t, one_plus_inv_t)),
        );
        let m_t = if a <= b {
            tail
        } else {
            sc_add(sc_from(b - a), tail)
        };
        let m_tt = sc_neg(sc_add(
            sc_div_f64(sc_mul_f64(l_t, 2.0), t),
            sc_mul_f64(l_big_tt, one_plus_inv_t),
        ));
        let m_a = sc_neg(sc_mul(tp1, bar_p));
        let m_b = sc_mul(tp1, q);
        let m_ta = sc_add(sc_neg(bar_p), sc_mul(tp1, l_ta));
        let m_tb = sc_add(q, sc_mul(tp1, l_tb));
        // These retain exponentially small differences even when p = bar_p
        // rounds to 1/2. The swapped weight uses 1 - exp(theta*a_star).
        let star_diff = sc_div_f64(sc_add(sc_from((t * delta_ab).exp_m1()), sc_neg(e_astar)), d);
        let other_diff = sc_div_f64(sc_add(sc_from(m_astar), sc_neg(e_delta)), d);
        let p_diff = if a <= b { star_diff } else { other_diff };
        let q_diff = if b <= a { star_diff } else { other_diff };
        let uu = if t <= 2.0 {
            sc_add(sc_mul_f64(p, 1.0 - t), sc_mul_f64(bar_p, t + 2.0))
        } else {
            sc_add(sc_mul_f64(p_diff, t), sc_add(p, sc_mul_f64(bar_p, 2.0)))
        };
        let vv = if t <= 2.0 {
            sc_add(sc_mul_f64(q, t), sc_neg(sc_mul_f64(bar_q, t + 1.0)))
        } else {
            sc_add(sc_neg(sc_mul_f64(q_diff, t)), sc_neg(bar_q))
        };
        let uv = if t <= 2.0 {
            sc_add(sc_mul_f64(p, t), sc_neg(sc_mul_f64(bar_p, t + 1.0)))
        } else {
            sc_add(sc_neg(sc_mul_f64(p_diff, t)), sc_neg(bar_p))
        };
        term.grad = [
            sc_mul(sc_exp(m), m_t),
            sc_mul(sc_exp(m - a), m_a),
            sc_mul(sc_exp(m - b), m_b),
        ];
        term.hess[0][0] = sc_mul(sc_exp(m), sc_add(m_tt, sc_mul(m_t, m_t)));
        term.hess[0][1] = sc_mul(sc_exp(m - a), sc_add(m_ta, sc_mul(m_t, m_a)));
        term.hess[0][2] = sc_mul(sc_exp(m - b), sc_add(m_tb, sc_mul(m_t, m_b)));
        term.hess[1][1] = sc_mul(sc_exp(m - 2.0 * a), sc_mul(sc_mul(tp1, bar_p), uu));
        term.hess[2][2] = sc_mul(sc_exp(m - 2.0 * b), sc_mul(sc_mul(tp1, q), vv));
        term.hess[1][2] = sc_mul(sc_exp(m - a - b), sc_mul(sc_mul(tp1, q), uv));
        (m.exp(), term)
    } else {
        let ba = ba.to_f64();
        let ab = ab.to_f64();
        term.grad = [
            sc_mul(sc_exp(l), l_t),
            sc_mul(sc_exp(ba), p),
            sc_mul(sc_exp(ab), q),
        ];
        term.hess[0][0] = sc_mul(sc_exp(l), sc_add(l_tt, sc_mul(l_t, l_t)));
        term.hess[0][1] = sc_mul(sc_exp(ba), sc_add(l_ta, sc_mul(l_t, p)));
        term.hess[0][2] = sc_mul(sc_exp(ab), sc_add(l_tb, sc_mul(l_t, q)));
        term.hess[1][1] = sc_neg(sc_mul(sc_exp(ba - a), sc_mul(tp1, sc_mul(p, bar_p))));
        term.hess[2][2] = sc_neg(sc_mul(sc_exp(ab - b), sc_mul(tp1, sc_mul(q, bar_q))));
        term.hess[1][2] = sc_mul(sc_exp(e.to_f64()), sc_mul(tp1, pq));
        (l.exp(), term)
    }
}

// Extra precision is local to negative-theta support cancellation.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
    fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    fn scaled(self) -> ScaledJetCoeff {
        ScaledJetCoeff::from_dd_exp2(self.0, self.1, 0)
    }
}

const DD_LN2: Dd = Dd(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

fn dd_two_sum(a: f64, b: f64) -> Dd {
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

fn dd_add(a: Dd, b: Dd) -> Dd {
    let hi = dd_two_sum(a.0, b.0);
    let lo = dd_two_sum(a.1, b.1);
    let sum = dd_quick_two_sum(hi.0, hi.1 + lo.0);
    dd_quick_two_sum(sum.0, sum.1 + lo.1)
}

fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, Dd(-b.0, -b.1))
}

fn dd_add_f64(a: Dd, b: f64) -> Dd {
    dd_add(a, Dd(b, 0.0))
}

fn dd_sub_f64(a: Dd, b: f64) -> Dd {
    dd_add_f64(a, -b)
}

fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = dd_two_prod(a.0, b.0);
    dd_quick_two_sum(p.0, p.1 + a.0 * b.1 + a.1 * b.0 + a.1 * b.1)
}

fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = dd_two_prod(a.0, b);
    dd_quick_two_sum(p.0, p.1 + a.1 * b)
}

fn dd_div(a: Dd, b: Dd) -> Dd {
    let q = a.0 / b.0;
    let r = dd_sub(a, dd_mul_f64(b, q));
    let q2 = r.0 / b.0;
    let r = dd_sub(r, dd_mul_f64(b, q2));
    dd_add_f64(dd_two_sum(q, q2), r.0 / b.0)
}

fn dd_div_f64(a: Dd, b: f64) -> Dd {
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

fn dd_exp_reduced(x: Dd) -> (Dd, i32) {
    let k = (x.0 * std::f64::consts::LOG2_E).round() as i32;
    let r = dd_sub(x, dd_mul_f64(DD_LN2, k as f64));
    // exp(r)-1 through degree 26, |r| <= ln(2)/2; no rounded 1/n! table.
    let mut p = Dd(1.0, 0.0);
    for n in (2..=26).rev() {
        p = dd_add_f64(dd_div_f64(dd_mul(r, p), n as f64), 1.0);
    }
    (dd_mul(r, p), k)
}

fn dd_expm1(x: Dd) -> Dd {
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

fn dd_exp(x: Dd) -> Dd {
    if x.0 < -1075.0 * std::f64::consts::LN_2 {
        return Dd(0.0, 0.0);
    }
    let (r, k) = dd_exp_reduced(x);
    dd_ldexp(dd_add_f64(r, 1.0), k)
}

fn dd_ln_pos(x: Dd) -> Dd {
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

fn dd_ln_f64(x: f64) -> Dd {
    dd_ln_pos(Dd(x, 0.0))
}

fn clayton_negative_jet(
    t: f64,
    u0: f64,
    v0: f64,
    a: f64,
    b: f64,
    conditional: bool,
) -> (f64, Jet2Term<3>) {
    let s = -t;
    if !(s.is_finite() && a.is_finite() && b.is_finite()) {
        let primal = if t.is_nan() || a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            0.0
        };
        return (primal, Jet2Term::zero());
    }
    let (u_hi, u_lo) = if u0 >= v0 { (u0, v0) } else { (v0, u0) };
    let (first, _) = if a >= b { (a, b) } else { (b, a) };
    if u_hi <= 0.0 || u_lo <= 0.0 || s * (-first) > 1.0 {
        return (0.0, Jet2Term::zero());
    }
    let exact_b = if s == 1.0 {
        if u_hi < 0.5 {
            return (0.0, Jet2Term::zero());
        }
        // Sterbenz-exact subtraction, then the exact binary64 support sum.
        let base = dd_two_sum(u_hi - 1.0, u_lo);
        if base.0 <= 0.0 {
            return (0.0, Jet2Term::zero());
        }
        base
    } else {
        Dd(0.0, 0.0)
    };
    let ln_hi = dd_ln_f64(u_hi);
    let ln_lo = dd_ln_f64(u_lo);
    let (hi_m1, lo_exp, lo_m1) = if s == 1.0 {
        (Dd(u_hi - 1.0, 0.0), Dd(u_lo, 0.0), dd_two_sum(u_lo, -1.0))
    } else {
        let hi = dd_mul_f64(ln_hi, s);
        let lo = dd_mul_f64(ln_lo, s);
        (dd_expm1(hi), dd_exp(lo), dd_expm1(lo))
    };
    let big_b_dd = if s == 1.0 {
        exact_b
    } else {
        dd_add(hi_m1, lo_exp)
    };
    if big_b_dd.0 <= 0.0 {
        return (0.0, Jet2Term::zero());
    }
    let (ln_u_dd, ln_v_dd) = if u0 >= v0 {
        (ln_hi, ln_lo)
    } else {
        (ln_lo, ln_hi)
    };
    let (a, b) = (ln_u_dd.to_f64(), ln_v_dd.to_f64());
    let (first, second) = (ln_hi.to_f64(), ln_lo.to_f64());
    let ln_b_dd = dd_ln_pos(big_b_dd);
    let hi_exp = dd_add_f64(hi_m1, 1.0);
    let (u_exp, v_exp, u_m1, v_m1) = if u0 >= v0 {
        (hi_exp, lo_exp, hi_m1, lo_m1)
    } else {
        (lo_exp, hi_exp, lo_m1, hi_m1)
    };
    let p = dd_div(u_exp, big_b_dd).scaled();
    let q = dd_div(v_exp, big_b_dd).scaled();
    let bar_p = dd_div(v_m1, big_b_dd).scaled();
    let bar_q = dd_div(u_m1, big_b_dd).scaled();
    let pq = sc_mul(p, q);
    let l_dd = dd_div_f64(ln_b_dd, s);
    let ba_dd = dd_sub(l_dd, ln_u_dd);
    let tp1_dd = dd_two_sum(t, 1.0);
    let tp1 = tp1_dd.scaled();
    // B = exp(s*second)*(1-delta). Keep the near-one/large-|theta| path.
    let delta = dd_div(dd_mul_f64(hi_m1, -1.0), lo_exp);
    let near_boundary = delta.0 > 0.5;
    let beta1 = sc_neg(sc_add(sc_mul_f64(p, a), sc_mul_f64(q, b)));
    let alpha_c = sc_div_f64(sc_div_f64(ln_b_dd.scaled(), t), t);
    let r_q = sc_neg(sc_div_f64(tp1, t));
    let l_ta = sc_mul(pq, clayton_k(t, a, b));
    let l_tb = sc_mul(pq, clayton_k(t, b, a));
    let (theta_first, theta_second) = if near_boundary {
        let beta2 = sc_add(sc_mul_f64(p, a * a), sc_mul_f64(q, b * b));
        let alpha = if conditional {
            sc_add(alpha_c, sc_from(-a))
        } else {
            alpha_c
        };
        let r = if conditional {
            r_q
        } else {
            sc_div_f64(sc_from(-1.0), t)
        };
        let gamma = sc_div_f64(sc_mul_f64(alpha_c, -2.0), t);
        let cross = sc_add(sc_div_f64(sc_div_f64(sc_from(1.0), t), t), sc_mul(r, alpha));
        // r*(r-1) is exactly zero at theta=-1 (C,Q) and theta=-1/2 (Q).
        let quadratic = sc_div_f64(
            sc_div_f64(
                if conditional {
                    sc_mul_f64(tp1, 2.0 * t + 1.0)
                } else {
                    tp1
                },
                t,
            ),
            t,
        );
        (
            sc_add(alpha, sc_mul(r, beta1)),
            sc_add(
                sc_add(gamma, sc_mul(alpha, alpha)),
                sc_add(
                    sc_mul_f64(sc_mul(cross, beta1), 2.0),
                    sc_add(sc_mul(r, beta2), sc_mul(quadratic, sc_mul(beta1, beta1))),
                ),
            ),
        )
    } else {
        let big_l = dd_ln_pos(dd_sub(Dd(1.0, 0.0), delta)).scaled();
        let first_weight = if u0 >= v0 { p } else { q };
        let l_big_t = sc_neg(sc_mul(first_weight, clayton_k(t, second, first)));
        let l_t = sc_div_f64(
            sc_div_f64(sc_add(big_l, sc_neg(sc_mul_f64(l_big_t, t))), t),
            t,
        );
        let l_big_tt = sc_neg(sc_add(sc_mul_f64(l_ta, a), sc_mul_f64(l_tb, b)));
        let l_tt = sc_neg(sc_div_f64(sc_add(l_big_tt, sc_mul_f64(l_t, 2.0)), t));
        if conditional {
            let m_t = sc_add(sc_add(sc_mul_f64(bar_p, -a), sc_mul_f64(q, b)), l_t);
            let m_tt = sc_add(sc_add(sc_mul_f64(l_ta, a), sc_mul_f64(l_tb, b)), l_tt);
            (m_t, sc_add(m_tt, sc_mul(m_t, m_t)))
        } else {
            (l_t, sc_add(l_tt, sc_mul(l_t, l_t)))
        }
    };
    let mut term = Jet2Term::zero();
    if conditional {
        let m_dd = dd_mul(tp1_dd, ba_dd);
        let (exp_m1, k) = dd_exp_reduced(m_dd);
        let value = dd_add_f64(exp_m1, 1.0).scaled().scale_exp2(k as i64);
        let over_u = sc_div_f64(value, u0);
        let over_v = sc_div_f64(value, v0);
        let m_a = sc_neg(sc_mul(tp1, bar_p));
        let m_b = sc_mul(tp1, q);
        let (mixed_a, mixed_b) = if near_boundary {
            let alpha_q = sc_add(alpha_c, sc_from(-a));
            let r_minus_one = sc_div_f64(sc_from(-(2.0 * t + 1.0)), t);
            // Factor the same vanishing 2*theta+1 in the mixed Q lanes.
            (
                sc_add(
                    sc_neg(bar_p),
                    sc_neg(sc_mul(
                        tp1,
                        sc_add(
                            sc_add(sc_mul_f64(p, a), sc_mul(bar_p, alpha_q)),
                            sc_mul(sc_add(sc_from(1.0), sc_mul(bar_p, r_minus_one)), beta1),
                        ),
                    )),
                ),
                sc_mul(
                    q,
                    sc_add(
                        sc_from(1.0),
                        sc_mul(
                            tp1,
                            sc_add(sc_add(alpha_q, sc_from(-b)), sc_mul(r_minus_one, beta1)),
                        ),
                    ),
                ),
            )
        } else {
            let m_ta = sc_add(sc_neg(bar_p), sc_mul(tp1, l_ta));
            let m_tb = sc_add(q, sc_mul(tp1, l_tb));
            (
                sc_add(m_ta, sc_mul(theta_first, m_a)),
                sc_add(m_tb, sc_mul(theta_first, m_b)),
            )
        };
        let two_t_plus_1 = 2.0 * t + 1.0;
        let uu = sc_add(sc_from(1.0 - t), sc_mul_f64(bar_p, two_t_plus_1));
        let vv = sc_add(sc_from(t), sc_neg(sc_mul_f64(bar_q, two_t_plus_1)));
        let uv = sc_add(sc_from(t), sc_neg(sc_mul_f64(bar_p, two_t_plus_1)));
        term.grad = [
            sc_mul(value, theta_first),
            sc_mul(over_u, m_a),
            sc_mul(over_v, m_b),
        ];
        term.hess[0][0] = sc_mul(value, theta_second);
        term.hess[0][1] = sc_mul(over_u, mixed_a);
        term.hess[0][2] = sc_mul(over_v, mixed_b);
        term.hess[1][1] = sc_mul(sc_div_f64(over_u, u0), sc_mul(sc_mul(tp1, bar_p), uu));
        term.hess[2][2] = sc_mul(sc_div_f64(over_v, v0), sc_mul(sc_mul(tp1, q), vv));
        term.hess[1][2] = sc_mul(sc_div_f64(over_u, v0), sc_mul(sc_mul(tp1, q), uv));
        (value.to_f64(), term)
    } else {
        let value = if s == 1.0 {
            big_b_dd.scaled()
        } else {
            let (exp_m1, k) = dd_exp_reduced(l_dd);
            dd_add_f64(exp_m1, 1.0).scaled().scale_exp2(k as i64)
        };
        let over_u = sc_div_f64(value, u0);
        let over_v = sc_div_f64(value, v0);
        let (mixed_a, mixed_b) = if near_boundary {
            let tail = sc_add(alpha_c, sc_mul(r_q, beta1));
            (
                sc_mul(p, sc_add(tail, sc_from(-a))),
                sc_mul(q, sc_add(tail, sc_from(-b))),
            )
        } else {
            (
                sc_add(l_ta, sc_mul(theta_first, p)),
                sc_add(l_tb, sc_mul(theta_first, q)),
            )
        };
        term.grad = [
            sc_mul(value, theta_first),
            sc_mul(over_u, p),
            sc_mul(over_v, q),
        ];
        term.hess[0][0] = sc_mul(value, theta_second);
        term.hess[0][1] = sc_mul(over_u, mixed_a);
        term.hess[0][2] = sc_mul(over_v, mixed_b);
        term.hess[1][1] = sc_neg(sc_mul(
            sc_div_f64(over_u, u0),
            sc_mul(tp1, sc_mul(p, bar_p)),
        ));
        term.hess[2][2] = sc_neg(sc_mul(
            sc_div_f64(over_v, v0),
            sc_mul(tp1, sc_mul(q, bar_q)),
        ));
        term.hess[1][2] = sc_mul(sc_div_f64(over_u, v0), sc_mul(tp1, pq));
        (value.to_f64(), term)
    }
}

fn clayton_lift<T: Real>(theta: T, u: T, v: T, conditional: bool) -> T {
    let t = theta.val();
    let a = u.val().ln();
    let b = v.val().ln();
    let (primal, mut term) = if t.abs() * a.abs().max(b.abs()) <= 0.25 {
        clayton_small_jet(t, a, b, conditional)
    } else if t < 0.0 {
        clayton_negative_jet(t, u.val(), v.val(), a, b, conditional)
    } else {
        clayton_positive_jet(t, a, b, conditional)
    };
    let inputs = [theta, u, v];
    if !primal.is_finite()
        || (!T::needs_second_order() && inputs.iter().all(|x| !x.has_nonzero_derivative_lanes()))
    {
        return T::from_f64(primal);
    }
    for i in 0..3 {
        for j in i + 1..3 {
            term.hess[j][i] = term.hess[i][j];
        }
    }
    T::lift_jet2::<3>(&inputs, primal, &term)
}

impl<T: Real> ClaytonCopula<T> {
    /// Checked Clayton domain: interior probabilities and nonnegative dependence.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, crate::solvers::MathError> {
        self.check_inputs(u, v)?;
        let out = clayton_lift(self.theta, u, v, false);
        if out.all_lanes_finite() {
            Ok(out)
        } else {
            Err(crate::solvers::MathError::NonFiniteEvaluation)
        }
    }
    pub fn try_conditional_cdf_v_given_u(
        &self,
        u: T,
        v: T,
    ) -> Result<T, crate::solvers::MathError> {
        self.check_inputs(u, v)?;
        let out = clayton_lift(self.theta, u, v, true);
        if out.all_lanes_finite() {
            Ok(out)
        } else {
            Err(crate::solvers::MathError::NonFiniteEvaluation)
        }
    }
    fn check_inputs(&self, u: T, v: T) -> Result<(), crate::solvers::MathError> {
        if !self.theta.all_lanes_finite() || !u.all_lanes_finite() || !v.all_lanes_finite() {
            return Err(crate::solvers::MathError::NonFiniteEvaluation);
        }
        if self.theta.val() < 0.0
            || u.val() <= 0.0
            || u.val() >= 1.0
            || v.val() <= 0.0
            || v.val() >= 1.0
        {
            return Err(crate::solvers::MathError::NotBracketed);
        }
        Ok(())
    }
    pub fn cdf(&self, u: T, v: T) -> T {
        clayton_lift(self.theta, clamp_unit(u), clamp_unit(v), false)
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        clayton_lift(self.theta, clamp_unit(u), clamp_unit(v), true)
    }
    pub fn kendall_tau(&self) -> T {
        self.theta / (self.theta + 2.0)
    }
    pub fn lower_tail_dependence(&self) -> T {
        if self.theta.val() == 0.0 {
            T::zero()
        } else {
            (-T::from_f64(std::f64::consts::LN_2) / self.theta).exp()
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FrankCopula<T: Real> {
    pub theta: T,
}
// expm1(x)/x through degree 16: no division by theta at independence.
fn exp_m1_over_x<T: Real>(x: T) -> T {
    let mut p = T::one();
    for k in (2..=17).rev() {
        p = T::one() + x * p / k as f64;
    }
    p
}

const LN_2: f64 = std::f64::consts::LN_2;

/// `log(1 - exp(-x))` for a positive `x`, evaluated without losing the
/// small difference when `x` is close to zero and without overflowing for
/// large dependence parameters.
fn log_one_minus_exp_neg<T: Real>(x: T) -> T {
    if x.val() <= LN_2 {
        (-(-x).exp_m1()).ln()
    } else {
        (-(-x).exp()).ln_1p()
    }
}

/// `log(exp(x) - 1)` for a positive `x`.
fn log_exp_m1_pos<T: Real>(x: T) -> T {
    if x.val() <= LN_2 {
        x.exp_m1().ln()
    } else {
        x + (-(-x).exp()).ln_1p()
    }
}

#[inline]
fn log_add_exp<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// For positive `theta`, the logarithm of
/// `exp(-theta*u) + exp(-theta*v) - exp(-theta) - exp(-theta*(u+v))`.
/// The two terms below are non-negative individually, so this remains stable
/// even when all of the original `expm1` values round to `-1`.
fn positive_theta_log_numerator<T: Real>(theta: T, u: T, v: T) -> T {
    let xu = theta * u;
    let xv = theta * v;
    let left_log = log_one_minus_exp_neg(xv);
    let right_log = log_one_minus_exp_neg(theta * (T::one() - v));
    let left = -xu + left_log;
    let right = -xv + right_log;
    log_add_exp(left, right)
}

fn frank_positive_cdf<T: Real>(theta: T, u: T, v: T) -> T {
    let numerator = positive_theta_log_numerator(theta, u, v);
    let denominator = log_one_minus_exp_neg(theta);
    -(numerator - denominator) / theta
}

fn frank_positive_conditional<T: Real>(theta: T, u: T, v: T) -> T {
    let numerator = -theta * u + log_one_minus_exp_neg(theta * v);
    let denominator = positive_theta_log_numerator(theta, u, v);
    (numerator - denominator).exp()
}

/// For `theta = -t < 0`, the positive numerator of the defining logarithm is
/// `exp(t) + exp(t*(u+v)) - exp(t*u) - exp(t*v)`.  This decomposition avoids
/// the enormous exponentials and their cancellation.
fn negative_theta_log_numerator<T: Real>(t: T, u: T, v: T) -> T {
    let left = t + log_one_minus_exp_neg(t * (T::one() - u));
    let right = t * v + log_exp_m1_pos(t * u);
    log_add_exp(left, right)
}

fn frank_negative_cdf<T: Real>(t: T, u: T, v: T) -> T {
    let numerator = negative_theta_log_numerator(t, u, v);
    let denominator = log_exp_m1_pos(t);
    (numerator - denominator) / t
}

fn frank_negative_conditional<T: Real>(t: T, u: T, v: T) -> T {
    let numerator = t * u + log_exp_m1_pos(t * v);
    let denominator = negative_theta_log_numerator(t, u, v);
    (numerator - denominator).exp()
}

impl<T: Real> FrankCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 0.1 {
            let a = -u * exp_m1_over_x(-self.theta * u);
            let b = -v * exp_m1_over_x(-self.theta * v);
            let d = -exp_m1_over_x(-self.theta);
            let r = a * b / d;
            let x = self.theta * r;
            // Factored theta series: -r * log1p(theta*r)/(theta*r).
            // Retains all even/odd powers through degree 16 and their jets.
            let mut p = T::from_f64(1.0 / 17.0);
            for k in (1..17).rev() {
                p = x * p + if k % 2 == 0 { -1.0 } else { 1.0 } / k as f64;
            }
            -r * p
        } else if self.theta.val() > 0.0 && self.theta.val().is_finite() {
            frank_positive_cdf(self.theta, u, v)
        } else if self.theta.val() < 0.0 && self.theta.val().is_finite() {
            frank_negative_cdf(-self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        if self.theta.val().abs() <= 0.1 {
            let a = -u * exp_m1_over_x(-self.theta * u);
            let b = -v * exp_m1_over_x(-self.theta * v);
            let d = -exp_m1_over_x(-self.theta);
            (T::one() + self.theta * a) * b / (d + self.theta * a * b)
        } else if self.theta.val() > 0.0 && self.theta.val().is_finite() {
            frank_positive_conditional(self.theta, u, v)
        } else if self.theta.val() < 0.0 && self.theta.val().is_finite() {
            frank_negative_conditional(-self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GumbelCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> GumbelCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let u = clamp_unit(u);
        let v = clamp_unit(v);
        (-((-u.ln()).pow(self.theta) + (-v.ln()).pow(self.theta)).pow(T::one() / self.theta)).exp()
    }
    pub fn kendall_tau(&self) -> T {
        T::one() - T::one() / self.theta
    }
    pub fn upper_tail_dependence(&self) -> T {
        T::from_f64(2.0) - T::from_f64(2.0).pow(T::one() / self.theta)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FarlieGumbelMorgensternCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> FarlieGumbelMorgensternCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let uv = u * v;
        uv + self.theta * uv * (T::one() - u) * (T::one() - v)
    }
}
