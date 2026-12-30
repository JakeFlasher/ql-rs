use crate::scaled_math::{
    Dd, dd_add, dd_add_f64, dd_div, dd_div_f64, dd_exp, dd_exp_reduced, dd_expm1, dd_ln_f64,
    dd_ln_pos, dd_mul, dd_mul_f64, dd_sub, dd_two_sum,
};
mod gaussian;
mod gumbel;
use ql_ad::{Dual2, Jet2Term, Real, ScaledJetCoeff};

fn ordered_margins<T: Real>(u: T, v: T) -> (T, T) {
    if u.val() <= v.val() { (u, v) } else { (v, u) }
}

// u + v − uv is exactly one at either upper margin.
pub(crate) fn margin_union<T: Real>(u: T, v: T) -> T {
    let (lo, hi) = ordered_margins(u, v);
    hi + (T::one() - hi) * lo
}

// u + v - 1. Subtract the larger probability from 1 first to retain
// the signed distance to the lower Fréchet support, including exact ties.
pub(crate) fn support_gap<T: Real>(u: T, v: T) -> T {
    let (lo, hi) = ordered_margins(u, v);
    if hi.val() < 0.5 {
        (u - 0.5) + (v - 0.5)
    } else {
        lo - (T::one() - hi)
    }
}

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
    pub fn kendall_tau(&self) -> T {
        let rv = self.rho.val();
        if rv.abs() == 1.0
            && self.rho.all_lanes_finite()
            && !self.rho.has_nonzero_derivative_lanes()
        {
            return T::from_f64(rv.signum());
        }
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
fn clayton_excess_small<T: Real>(theta: T, a: T, b: T) -> T {
    fn expm1_over_x<T: Real>(x: T) -> T {
        if x.val().abs() > 1e-3 {
            x.exp_m1() / x
        } else {
            expm1_series::<T, 13>(x)
        }
    }
    let pa = -a * expm1_over_x(theta * a);
    let pb = -b * expm1_over_x(theta * b);
    let w = (theta * pa) * (theta * pb);
    let factor = if w.val().abs() > 1e-3 {
        -(-w).ln_1p() / w
    } else {
        log_series(w)
    };
    pa * pb * factor
}

fn sc_from(x: f64) -> ScaledJetCoeff {
    ScaledJetCoeff::from_f64(x)
}

fn sc_exp(x: f64) -> ScaledJetCoeff {
    ScaledJetCoeff::from_log_product(1., x)
}

fn clayton_small_jet(t: f64, a: f64, b: f64, conditional: bool) -> (f64, Jet2Term<3>) {
    let g = clayton_excess_small(
        Dual2::<3>::variable(t, 0),
        Dual2::variable(a, 1),
        Dual2::variable(b, 2),
    );
    let t_sc = sc_from(t);
    let et = g.val + t * g.d1[0];
    let ett = 2.0 * g.d1[0] + t * g.d2[0][0];
    let bar_p = -(t_sc * g.d1[1]);
    let p = sc_from(1.0) - bar_p;
    let q = sc_from(1.0) + t_sc * g.d1[2];
    let l_ta = sc_from(g.d1[1] + t * g.d2[0][1]);
    let l_tb = sc_from(g.d1[2] + t * g.d2[0][2]);
    let e = t_sc * g.val;
    let ba = sc_from(b) + e;
    let ab = sc_from(a) + e;
    let l = (sc_from(a + b) + e).to_f64();
    let mut term = Jet2Term::zero();
    if conditional {
        let tp1 = t + 1.0;
        let m = (ba * tp1).to_f64();
        let m_t = ba + sc_from(tp1 * et);
        let m_tt = sc_from(2.0 * et + tp1 * ett);
        let m_a = -(bar_p * tp1);
        let m_b = q * tp1;
        let m_ta = -bar_p + l_ta * tp1;
        let m_tb = q + l_tb * tp1;
        // Factor theta before forming any curvature: m_b - 1 would otherwise
        // round to zero at subnormal theta, before the 1/v² rescaling.
        // The equivalent weight identity also avoids G_aa - G_a cancellation
        // at theta=1 with probabilities near one.
        let aa = bar_p * tp1 * (p * (1.0 - t) + bar_p * (t + 2.0));
        let bb = t_sc * (tp1 * (g.d2[2][2] + (1.0 + t * g.d1[2]) * (1.0 + tp1 * g.d1[2])));
        let ab = t_sc * (tp1 * (g.d2[1][2] + tp1 * g.d1[1] * (1.0 + t * g.d1[2])));
        term.grad = [sc_exp(m) * m_t, sc_exp(m - a) * m_a, sc_exp(m - b) * m_b];
        term.hess[0][0] = sc_exp(m) * (m_tt + m_t * m_t);
        term.hess[0][1] = sc_exp(m - a) * (m_ta + m_t * m_a);
        term.hess[0][2] = sc_exp(m - b) * (m_tb + m_t * m_b);
        term.hess[1][1] = sc_exp(m - 2.0 * a) * aa;
        term.hess[2][2] = sc_exp(m - 2.0 * b) * bb;
        term.hess[1][2] = sc_exp(m - a - b) * ab;
        (m.exp(), term)
    } else {
        let ba = ba.to_f64();
        let ab = ab.to_f64();
        term.grad = [sc_exp(l) * et, sc_exp(ba) * p, sc_exp(ab) * q];
        term.hess[0][0] = sc_exp(l) * (ett + et * et);
        term.hess[0][1] = sc_exp(ba) * (l_ta + p * et);
        term.hess[0][2] = sc_exp(ab) * (l_tb + q * et);
        term.hess[1][1] = sc_exp(ba - a) * (t_sc * (g.d2[1][1] + (1.0 + t * g.d1[1]) * g.d1[1]));
        term.hess[2][2] = sc_exp(ab - b) * (t_sc * (g.d2[2][2] + (1.0 + t * g.d1[2]) * g.d1[2]));
        term.hess[1][2] = sc_exp(e.to_f64()) * (t_sc * g.d2[1][2] + p * q);
        (l.exp(), term)
    }
}

// x * expm1(theta * y) + y, retaining the residual when 1 + theta*x = 0.
fn clayton_k(t: f64, x: f64, y: f64, y_minus_x: f64) -> ScaledJetCoeff {
    let ty = t * y;
    if ty.abs() <= 0.5 {
        let mut rel = 1.0;
        for k in (3..=16).rev() {
            rel = 1.0 + ty * rel / k as f64;
        }
        rel *= ty * 0.5;
        sc_from(y * (1.0 + t * x)) + sc_from(y * (t * x) * rel)
    } else {
        sc_from(y_minus_x) + sc_exp(ty) * x
    }
}

fn clayton_positive_jet(
    t: f64,
    u: f64,
    v: f64,
    a: f64,
    b: f64,
    conditional: bool,
) -> (f64, Jet2Term<3>) {
    // At strong dependence even adjacent margins can be well separated
    // after multiplication by theta. Their rounded logarithms can coincide.
    let (a_star, b_star, lo, hi) = if u <= v { (a, b, u, v) } else { (b, a, v, u) };
    let delta_ab = if lo > 0.5 * hi {
        ((lo - hi) / hi).ln_1p()
    } else {
        a_star - b_star
    };
    let b_minus_a = if u <= v { -delta_ab } else { delta_ab };
    let e_delta = sc_exp(t * delta_ab);
    let e_astar = sc_exp(t * a_star);
    let m_astar = -(t * a_star).exp_m1();
    let m_bstar = -(t * b_star).exp_m1();
    let delta = e_delta * m_bstar;
    let dv = delta.to_f64();
    let d = 1.0 + dv;
    let phi1 = if dv <= 1e-4 {
        1.0 - dv * (0.5 - dv * (1.0 / 3.0 - 0.25 * dv))
    } else {
        dv.ln_1p() / dv
    };
    let big_l = delta * phi1;
    let p_star = sc_from(1.0 / d);
    let bar_p_star = delta / d;
    let q_star = e_delta / d;
    let bar_q_star = sc_from(m_astar / d);
    let (p, bar_p, q, bar_q) = if u <= v {
        (p_star, bar_p_star, q_star, bar_q_star)
    } else {
        (q_star, bar_q_star, p_star, bar_p_star)
    };
    let neg_l_over_t = -(big_l / t);
    let ba = if u <= v {
        neg_l_over_t
    } else {
        sc_from(b_minus_a) + neg_l_over_t
    };
    let ab = if u <= v {
        sc_from(-b_minus_a) + neg_l_over_t
    } else {
        neg_l_over_t
    };
    let l = (sc_from(a_star) + neg_l_over_t).to_f64();
    let e = sc_from(-b_star) + neg_l_over_t;
    // Equivalent to q_star*delta_ab - r*a_star, without subtracting nearly
    // equal exponentials when b_star is near zero.
    let l_big_t = -(q_star * clayton_k(t, a_star, b_star, -delta_ab));
    // Divide twice: forming theta² first would overflow for finite curvature.
    let l_t = (big_l - l_big_t * t) / t / t;
    let pq = p * q;
    let l_ta = pq * clayton_k(t, a, b, b_minus_a);
    let l_tb = pq * clayton_k(t, b, a, -b_minus_a);
    // -a L_ta - b L_tb, retaining the squared gap on close margins.
    let l_big_tt = if delta_ab.abs() < 0.25 * b_star.abs() {
        pq * (sc_from(delta_ab * delta_ab) - sc_exp(t * b) * (a * a) - sc_exp(t * a) * (b * b))
    } else {
        -(l_ta * a + l_tb * b)
    };
    let l_tt = -((l_big_tt + l_t * 2.0) / t);
    let tp1 = sc_from(t) + sc_from(1.0);
    let mut term = Jet2Term::zero();
    if conditional {
        let m = (tp1 * ba).to_f64();
        // Cancel -L/theta + theta*(L/theta²) before floating-point evaluation.
        let one_plus_inv_t = 1.0 + 1.0 / t;
        let tail = big_l / t / t - l_big_t * one_plus_inv_t;
        let m_t = if u <= v {
            tail
        } else {
            sc_from(b_minus_a) + tail
        };
        let m_tt = -(l_t * 2.0 / t + l_big_tt * one_plus_inv_t);
        let m_a = -(tp1 * bar_p);
        let m_b = tp1 * q;
        let m_ta = -bar_p + tp1 * l_ta;
        let m_tb = q + tp1 * l_tb;
        // These retain exponentially small differences even when p = bar_p
        // rounds to 1/2. The swapped weight uses 1 - exp(theta*a_star).
        let star_diff = (sc_from((t * delta_ab).exp_m1()) - e_astar) / d;
        let other_diff = (sc_from(m_astar) - e_delta) / d;
        let p_diff = if u <= v { star_diff } else { other_diff };
        let q_diff = if v <= u { star_diff } else { other_diff };
        let uu = if t <= 2.0 {
            p * (1.0 - t) + bar_p * (t + 2.0)
        } else {
            p_diff * t + (p + bar_p * 2.0)
        };
        let vv = if t <= 2.0 {
            q * t - bar_q * (t + 1.0)
        } else {
            -(q_diff * t) - bar_q
        };
        let uv = if t <= 2.0 {
            p * t - bar_p * (t + 1.0)
        } else {
            -(p_diff * t) - bar_p
        };
        term.grad = [sc_exp(m) * m_t, sc_exp(m - a) * m_a, sc_exp(m - b) * m_b];
        term.hess[0][0] = sc_exp(m) * (m_tt + m_t * m_t);
        term.hess[0][1] = sc_exp(m - a) * (m_ta + m_t * m_a);
        term.hess[0][2] = sc_exp(m - b) * (m_tb + m_t * m_b);
        term.hess[1][1] = sc_exp(m - 2.0 * a) * (tp1 * bar_p * uu);
        term.hess[2][2] = sc_exp(m - 2.0 * b) * (tp1 * q * vv);
        term.hess[1][2] = sc_exp(m - a - b) * (tp1 * q * uv);
        (m.exp(), term)
    } else {
        let ba = ba.to_f64();
        let ab = ab.to_f64();
        term.grad = [sc_exp(l) * l_t, sc_exp(ba) * p, sc_exp(ab) * q];
        term.hess[0][0] = sc_exp(l) * (l_tt + l_t * l_t);
        term.hess[0][1] = sc_exp(ba) * (l_ta + l_t * p);
        term.hess[0][2] = sc_exp(ab) * (l_tb + l_t * q);
        term.hess[1][1] = -(sc_exp(ba - a) * (tp1 * (p * bar_p)));
        term.hess[2][2] = -(sc_exp(ab - b) * (tp1 * (q * bar_q)));
        term.hess[1][2] = sc_exp(e.to_f64()) * (tp1 * pq);
        (lo * neg_l_over_t.to_f64().exp(), term)
    }
}

fn clayton_negative_jet(
    t: f64,
    u0: f64,
    v0: f64,
    a: f64,
    b: f64,
    conditional: bool,
) -> ((f64, Jet2Term<3>), f64) {
    let s = -t;
    if !(s.is_finite() && a.is_finite() && b.is_finite()) {
        let primal = if t.is_nan() || a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            0.0
        };
        return ((primal, Jet2Term::zero()), 0.);
    }
    let (u_hi, u_lo) = if u0 >= v0 { (u0, v0) } else { (v0, u0) };
    let (first, _) = if a >= b { (a, b) } else { (b, a) };
    if u_hi <= 0.0 || u_lo <= 0.0 || s * (-first) > 1.0 {
        return ((0.0, Jet2Term::zero()), 0.);
    }
    let exact_b = if s == 1.0 {
        if u_hi < 0.5 {
            return ((0.0, Jet2Term::zero()), 0.);
        }
        // Sterbenz-exact subtraction, then the exact binary64 support sum.
        let base = dd_two_sum(u_hi - 1.0, u_lo);
        if base.0 <= 0.0 {
            return ((0.0, Jet2Term::zero()), 0.);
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
        return ((0.0, Jet2Term::zero()), 0.);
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
    let pq = p * q;
    let l_dd = dd_div_f64(ln_b_dd, s);
    let ba_dd = dd_sub(l_dd, ln_u_dd);
    let tp1_dd = dd_two_sum(t, 1.0);
    let tp1 = tp1_dd.scaled();
    // B = exp(s*second)*(1-delta). Keep the near-one/large-|theta| path.
    let delta = dd_div(dd_mul_f64(hi_m1, -1.0), lo_exp);
    let near_boundary = delta.0 > 0.5;
    let beta1 = -(p * a + q * b);
    let alpha_c = ln_b_dd.scaled() / t / t;
    let r_q = -(tp1 / t);
    let l_ta = pq * clayton_k(t, a, b, b - a);
    let l_tb = pq * clayton_k(t, b, a, a - b);
    let (theta_first, theta_second) = if near_boundary {
        let beta2 = p * (a * a) + q * (b * b);
        let alpha = if conditional {
            alpha_c + sc_from(-a)
        } else {
            alpha_c
        };
        let r = if conditional { r_q } else { sc_from(-1.0) / t };
        let gamma = alpha_c * -2.0 / t;
        let cross = sc_from(1.0) / t / t + r * alpha;
        // r*(r-1) is exactly zero at theta=-1 (C,Q) and theta=-1/2 (Q).
        let numerator = if conditional {
            tp1 * (2.0 * t + 1.0)
        } else {
            tp1
        };
        let quadratic = numerator / t / t;
        (
            alpha + r * beta1,
            gamma
                + alpha * alpha
                + (cross * beta1 * 2.0 + (r * beta2 + quadratic * (beta1 * beta1))),
        )
    } else {
        let big_l = dd_ln_pos(dd_sub(Dd(1.0, 0.0), delta)).scaled();
        let first_weight = if u0 >= v0 { p } else { q };
        let l_big_t = -(first_weight * clayton_k(t, second, first, first - second));
        let l_t = (big_l - l_big_t * t) / t / t;
        let l_big_tt = -(l_ta * a + l_tb * b);
        let l_tt = -((l_big_tt + l_t * 2.0) / t);
        if conditional {
            let m_t = bar_p * -a + q * b + l_t;
            let m_tt = l_ta * a + l_tb * b + l_tt;
            (m_t, m_tt + m_t * m_t)
        } else {
            (l_t, l_tt + l_t * l_t)
        }
    };
    let mut term = Jet2Term::zero();
    if conditional {
        let m_dd = dd_mul(tp1_dd, ba_dd);
        let (exp_m1, k) = dd_exp_reduced(m_dd);
        let value = dd_add_f64(exp_m1, 1.0).scaled().scale_exp2(k as i64);
        let over_u = value / u0;
        let over_v = value / v0;
        let m_a = -(tp1 * bar_p);
        let m_b = tp1 * q;
        let (mixed_a, mixed_b) = if near_boundary {
            let alpha_q = alpha_c + sc_from(-a);
            let r_minus_one = sc_from(-(2.0 * t + 1.0)) / t;
            // Factor the same vanishing 2*theta+1 in the mixed Q lanes.
            (
                -bar_p
                    - tp1
                        * (p * a + bar_p * alpha_q + (sc_from(1.0) + bar_p * r_minus_one) * beta1),
                q * (sc_from(1.0) + tp1 * (alpha_q + sc_from(-b) + r_minus_one * beta1)),
            )
        } else {
            let m_ta = -bar_p + tp1 * l_ta;
            let m_tb = q + tp1 * l_tb;
            (m_ta + theta_first * m_a, m_tb + theta_first * m_b)
        };
        let two_t_plus_1 = 2.0 * t + 1.0;
        let uu = sc_from(1.0 - t) + bar_p * two_t_plus_1;
        let vv = sc_from(t) - bar_q * two_t_plus_1;
        let uv = sc_from(t) - bar_p * two_t_plus_1;
        term.grad = [value * theta_first, over_u * m_a, over_v * m_b];
        term.hess[0][0] = value * theta_second;
        term.hess[0][1] = over_u * mixed_a;
        term.hess[0][2] = over_v * mixed_b;
        term.hess[1][1] = over_u / u0 * (tp1 * bar_p * uu);
        term.hess[2][2] = over_v / v0 * (tp1 * q * vv);
        term.hess[1][2] = over_u / v0 * (tp1 * q * uv);
        ((value.to_f64(), term), big_b_dd.to_f64())
    } else {
        let value = if s == 1.0 {
            big_b_dd.scaled()
        } else {
            let (exp_m1, k) = dd_exp_reduced(l_dd);
            dd_add_f64(exp_m1, 1.0).scaled().scale_exp2(k as i64)
        };
        let over_u = value / u0;
        let over_v = value / v0;
        let (mixed_a, mixed_b) = if near_boundary {
            let tail = alpha_c + r_q * beta1;
            (p * (tail + sc_from(-a)), q * (tail + sc_from(-b)))
        } else {
            (l_ta + theta_first * p, l_tb + theta_first * q)
        };
        term.grad = [value * theta_first, over_u * p, over_v * q];
        term.hess[0][0] = value * theta_second;
        term.hess[0][1] = over_u * mixed_a;
        term.hess[0][2] = over_v * mixed_b;
        term.hess[1][1] = -(over_u / u0 * (tp1 * (p * bar_p)));
        term.hess[2][2] = -(over_v / v0 * (tp1 * (q * bar_q)));
        term.hess[1][2] = over_u / v0 * (tp1 * pq);
        ((value.to_f64(), term), big_b_dd.to_f64())
    }
}

// Keep the same rounded scalar while differentiating a smooth local expression.
pub(crate) fn at_value<T: Real>(value: f64, expression: T) -> T {
    T::from_f64(value) + (expression - expression.val())
}

// ln(2 cosh z)/t. At a tie integrate the Taylor coefficients of
// tanh from f′=1−f², carrying 1/t before powers of the margin seed.
pub(crate) fn log_cosh_scaled<T: Real>(z: T, t: T) -> T {
    if z.val() != 0. {
        return (z.cosh().ln() + LN_2) / t;
    }
    let count = T::derivative_order() / 2;
    let mut odd = Vec::with_capacity(count);
    let mut power = z / t;
    let mut out = T::from_f64(LN_2) / t;
    for n in 0..count {
        let c = if n == 0 {
            1.
        } else {
            power *= z;
            -(0..n).map(|i| odd[i] * odd[n - 1 - i]).sum::<f64>() / (2 * n + 1) as f64
        };
        odd.push(c);
        power *= z;
        out += power * (c / (2 * n + 2) as f64);
    }
    out
}

fn clayton_nested<T: Real>(t: T, u: T, v: T, conditional: bool, support: f64) -> T {
    if t.val() == 0. && !t.has_nonzero_derivative_lanes() {
        return if conditional { v } else { u * v };
    }
    let (a, b) = (u.ln(), v.ln());
    if t.val().abs() * a.val().abs().max(b.val().abs()) <= 0.25 {
        let shift = t * clayton_excess_small(t, a, b);
        return if conditional {
            v * (t * b + (t + 1.) * shift).exp()
        } else {
            u * v * shift.exp()
        };
    }
    if t.val() < 0. {
        // Use the compensated support from the scalar branch. At an
        // integer exponent keep the power itself outside the logarithm.
        if support == 0. {
            return T::zero();
        }
        let k = -(t + 1.);
        let base = at_value(support, u * (k * a).exp() + v * (k * b).exp());
        let offset = f64::from(conditional);
        let n = (-1. / t.val() - offset)
            .round()
            .clamp(0., T::derivative_order() as f64) as usize;
        let remainder = -t.mul_add(T::from_f64(n as f64 + offset), T::one()) / t;
        let extra = if conditional { k * a } else { T::zero() };
        return (0..n).fold((extra + remainder * base.ln()).exp(), |x, _| x * base);
    }
    let (lo, hi) = ordered_margins(u, v);
    let angle = crate::scaled_math::log_ratio(lo, hi);
    if t.val() >= 2. && t.val() * angle.val().abs() < 0.5 {
        // Factor (uv)^(−θ/2). The remaining even function of the
        // margin gap has vanishing odd derivatives at equality.
        let d = if u.val() <= v.val() { angle } else { -angle };
        let z = t * (d * 0.5);
        let m = ((a + b) * (t * 0.5)).exp();
        let (shift, den) = if m.val() == 0. && !m.has_nonzero_derivative_lanes() {
            (log_cosh_scaled(z, t), T::from_f64(2.))
        } else {
            let c = z.cosh();
            ((c * 2. - m).ln() / t, T::from_f64(2.) - m / c)
        };
        let ratio = (-(shift + d * 0.5)).exp();
        return if conditional {
            ratio * (T::one() - z.tanh()) / den
        } else {
            u * ratio
        };
    }
    // C = lo (1 + (lo/hi)^θ (1−hi^θ))^(−1/θ).
    // Preserve the linear factor at θ=1, including mixed θ partials.
    let power = if (t.val() - 1.).abs() < 0.25 {
        (lo / hi) * ((t - 1.) * angle).exp()
    } else {
        (t * angle).exp()
    };
    let shift = (power * -(t * hi.ln()).exp_m1()).ln_1p() / t;
    if conditional {
        let d = if u.val() > v.val() { angle } else { T::zero() };
        ((d - shift) * (t + 1.)).exp()
    } else {
        lo * (-shift).exp()
    }
}

fn clayton_lift<T: Real>(theta: T, u: T, v: T, conditional: bool) -> T {
    let t = theta.val();
    let a = u.val().ln();
    let b = v.val().ln();
    let ((primal, mut term), support) = if t.abs() * a.abs().max(b.abs()) <= 0.25 {
        (clayton_small_jet(t, a, b, conditional), 0.)
    } else if t < 0.0 {
        clayton_negative_jet(t, u.val(), v.val(), a, b, conditional)
    } else {
        (
            clayton_positive_jet(t, u.val(), v.val(), a, b, conditional),
            0.,
        )
    };
    let inputs = [theta, u, v];
    if !primal.is_finite()
        || (!T::needs_second_order() && inputs.iter().all(|x| !x.has_nonzero_derivative_lanes()))
    {
        return T::from_f64(primal);
    }
    if T::derivative_order() > 2 {
        return at_value(primal, clayton_nested(theta, u, v, conditional, support));
    }
    if t > 0. && u.val() == v.val() && -t * a > 0.25 {
        // On the diagonal H=(2−u^θ)^(−1−1/θ). Preserve H' and H'' in
        // the common direction before large opposite partials are rounded.
        let x = u.val();
        let k = sc_from(t) + sc_from(1.);
        let y = sc_exp(t * a);
        let q = sc_from(1.) / (sc_from(2.) - y);
        let p = y * q;
        let h = if conditional {
            sc_from(primal)
        } else {
            term.grad[1]
        };
        let dh = h * k * p / x;
        let tangent = if conditional {
            let ku = h * k / x / x;
            let curvature = dh / x * (p * (k + sc_from(t)) + sc_from(t - 1.));
            let du = ku * ((sc_from(1.) - k * p) * (sc_from(1.) - q) + p * q * t);
            let dv = ku * q * (p * (k + sc_from(t)) - sc_from(1.));
            let dt = p / x * (term.grad[0] * k + h * (sc_from(1.) + k * q * 2. * a));
            [dh, curvature, du, dv, dt]
        } else {
            [h * 2., dh * 2., dh, dh, term.hess[0][1] * 2.]
        };
        let [[tt, ut, vt], [_, uu, uv], [_, _, vv]] = term.hess;
        let [dt, du, dv] = term.grad;
        return crate::copula_tangent::tangent_lift(
            [u, v, theta],
            primal,
            [du, dv, dt],
            [uu, uv, ut, vv, vt, tt],
            1.,
            tangent,
        );
    }
    for i in 0..3 {
        for j in i + 1..3 {
            term.hess[j][i] = term.hess[i][j];
        }
    }
    T::lift_jet2::<3>(&inputs, primal, &term)
}

fn checked_interior<T: Real>(
    u: T,
    v: T,
    theta: T,
    lower: f64,
    f: impl FnOnce() -> T,
) -> Result<T, crate::MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![theta, u, v].iter().all(Real::all_lanes_finite) {
            return Err(crate::MathError::NonFiniteEvaluation);
        }
        if theta.val() < lower || u.val() <= 0. || u.val() >= 1. || v.val() <= 0. || v.val() >= 1. {
            return Err(crate::MathError::NotBracketed);
        }
        let out = f();
        out.all_lanes_finite()
            .then_some(out)
            .ok_or(crate::MathError::NonFiniteEvaluation)
    })
}

impl<T: Real> ClaytonCopula<T> {
    /// Checked Clayton domain: interior probabilities and nonnegative dependence.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, crate::solvers::MathError> {
        checked_interior(u, v, self.theta, 0., || {
            clayton_lift(self.theta, u, v, false)
        })
    }
    pub fn try_conditional_cdf_v_given_u(
        &self,
        u: T,
        v: T,
    ) -> Result<T, crate::solvers::MathError> {
        checked_interior(u, v, self.theta, 0., || {
            clayton_lift(self.theta, u, v, true)
        })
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
        if self.theta.val() <= 0.0 {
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
// Regular power series at independence shared by Clayton and Frank.
fn expm1_series<T: Real, const N: usize>(x: T) -> T {
    let mut p = T::one();
    for k in (2..=N + T::derivative_order().saturating_sub(2)).rev() {
        p = T::one() + x * p / k as f64;
    }
    p
}

// −ln(1−w)/w through degree 16, with extra terms for higher orders.
fn log_series<T: Real>(w: T) -> T {
    let n = 17 + T::derivative_order().saturating_sub(2);
    let mut p = T::from_f64(1.0 / n as f64);
    for k in (1..n).rev() {
        p = T::from_f64(1.0 / k as f64) + w * p;
    }
    p
}

fn frank_series_terms<T: Real>(t: T, u: T, v: T) -> (T, T, T) {
    let factor = |x: T| -x * expm1_series::<T, 17>(-t * x);
    (factor(u), factor(v), factor(T::one()))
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

// log(1+exp(x))/t with x bounded above. Scale before the second
// derivative contraction, since x can have a derivative of order t.
fn frank_softplus<T: Real>(x: T, t: T) -> T {
    let f = x.val().exp().ln_1p();
    let value = f / t.val();
    if !x.has_nonzero_derivative_lanes() && !t.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    if T::derivative_order() > 2 {
        if x.val().abs() <= 1. {
            let z = x * 0.5;
            return at_value(value, z / t + log_cosh_scaled(z, t));
        }
        return at_value(value, x.exp().ln_1p() / t);
    }
    let e = sc_exp(x.val());
    let inv = sc_from(1.) / t.val();
    let dx = e * inv / (sc_from(1.) + e);
    let dt = -sc_from(f) * inv * inv;
    let xt = -dx * inv;
    T::lift_jet2(
        &[x, t],
        value,
        &Jet2Term {
            grad: [dx, dt],
            hess: [[dx / (sc_from(1.) + e), xt], [xt, -dt * inv * 2.]],
        },
    )
}

// Frank with negative parameter −t on u+v≤1. Reflect the other cells
// to this one before multiplying a small signed margin difference by t.
fn frank_cell<T: Real>(t: T, u: T, v: T, gap: T) -> T {
    if t.val() * u.val().min(v.val()) < 0.25 {
        // Keep small factors outside the logarithm. Its 1/u and 1/u²
        // terms would cancel only after the second derivative contraction.
        let odds = (-t * u).exp_m1() * (-t * v).exp_m1() / (-(-t).exp_m1());
        return (odds * (t * gap).exp()).ln_1p() / t;
    }
    let shift =
        log_one_minus_exp_neg(t * u) + log_one_minus_exp_neg(t * v) - log_one_minus_exp_neg(t);
    frank_softplus(t * gap + shift, t)
}

fn frank_positive_cdf<T: Real>(t: T, u: T, v: T) -> T {
    let (lo, hi) = ordered_margins(u, v);
    if t.val() * hi.val() <= 1. {
        let r = (-t * u).exp_m1() * (-t * v).exp_m1() / (-(-t).exp_m1());
        return -(-r).ln_1p() / t;
    }
    lo - frank_cell(t, lo, T::one() - hi, lo - hi)
}

fn frank_negative_cdf<T: Real>(t: T, u: T, v: T) -> T {
    let gap = support_gap(u, v);
    if gap.val() > 0. {
        gap + frank_cell(t, T::one() - u, T::one() - v, -gap)
    } else {
        frank_cell(t, u, v, gap)
    }
}

// The log odds use the signed margin gap, so no difference of two
// order-theta logarithms is needed around a conditional step.
fn frank_conditional<T: Real>(theta: T, u: T, v: T) -> T {
    let (t, d) = if theta.val() > 0. {
        (theta, u - v)
    } else {
        (-theta, -support_gap(u, v))
    };
    if t.val() * v.val().min(1. - v.val()) < 0.25 {
        let a = -(-t * v).exp_m1();
        let b = -(-t * (T::one() - v)).exp_m1();
        let (p, q) = if d.val() >= 0. {
            (a * (-t * d).exp(), b)
        } else {
            (a, b * (t * d).exp())
        };
        return if p.val() <= q.val() {
            p / (p + q)
        } else {
            T::one() - q / (p + q)
        };
    }
    let x = t * d + log_one_minus_exp_neg(t * (T::one() - v)) - log_one_minus_exp_neg(t * v);
    let a = -x.val().abs();
    let e = a.exp();
    let value = if x.val() < 0. {
        1. / (1. + e)
    } else {
        e / (1. + e)
    };
    if !x.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    if T::derivative_order() > 2 {
        if x.val().abs() <= 1. {
            return at_value(value, (T::one() - (x * 0.5).tanh()) * 0.5);
        }
        let low = if x.val() > 0. { -x } else { x };
        let term = low.exp();
        let denominator = term + 1.;
        return at_value(
            value,
            if x.val() > 0. {
                term / denominator
            } else {
                T::one() / denominator
            },
        );
    }
    let slope = -sc_exp(a) / (1. + e) / (1. + e);
    let second = slope * (a.exp_m1() * x.val().signum() / (1. + e));
    T::lift_jet2(
        &[x],
        value,
        &Jet2Term {
            grad: [slope],
            hess: [[second]],
        },
    )
}

impl<T: Real> FrankCopula<T> {
    /// Legacy projection onto `[10⁻¹⁴,1−10⁻¹⁴]`. See [`Self::try_cdf`] for interior margins.
    pub fn cdf(&self, u: T, v: T) -> T {
        self.joint(clamp_unit(u), clamp_unit(v))
    }
    /// Joint CDF for interior margins and any finite dependence parameter.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, crate::MathError> {
        checked_interior(u, v, self.theta, f64::NEG_INFINITY, || self.joint(u, v))
    }
    /// Conditional probability with the same projection as [`Self::cdf`].
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.conditional(clamp_unit(u), clamp_unit(v))
    }
    /// P(V≤v | U=u) for interior margins and any finite dependence parameter.
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, crate::MathError> {
        checked_interior(u, v, self.theta, f64::NEG_INFINITY, || {
            self.conditional(u, v)
        })
    }
    fn joint(&self, u: T, v: T) -> T {
        if self.theta.val().abs() <= 0.1 {
            let (a, b, d) = frank_series_terms(self.theta, u, v);
            let r = a * b / d;
            -r * log_series(-self.theta * r)
        } else if self.theta.val() > 0.0 && self.theta.val().is_finite() {
            frank_positive_cdf(self.theta, u, v)
        } else if self.theta.val() < 0.0 && self.theta.val().is_finite() {
            frank_negative_cdf(-self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
    fn conditional(&self, u: T, v: T) -> T {
        if self.theta.val().abs() <= 0.1 {
            let (a, b, d) = frank_series_terms(self.theta, u, v);
            (T::one() + self.theta * a) * b / (d + self.theta * a * b)
        } else if self.theta.val().is_finite() {
            frank_conditional(self.theta, u, v)
        } else {
            T::from_f64(f64::NAN)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GumbelCopula<T: Real> {
    pub theta: T,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FarlieGumbelMorgensternCopula<T: Real> {
    pub theta: T,
}
impl<T: Real> FarlieGumbelMorgensternCopula<T> {
    pub fn cdf(&self, u: T, v: T) -> T {
        let factor = if self.theta.val() < 0. {
            (self.theta + 1.) - self.theta * margin_union(u, v)
        } else {
            T::one() + self.theta * (T::one() - u) * (T::one() - v)
        };
        if (u.val() * v.val()).abs() < f64::MIN_POSITIVE {
            let (lo, hi) = ordered_margins(u, v);
            lo * (hi * factor)
        } else {
            u * v * factor
        }
    }
}
