//! Two lognormal assets with constant volatilities, yields and correlation.

use crate::{black_scholes_price, black76_undiscounted};
use ql_ad::Real;
use ql_math::scaled_math::log_ratio;
use ql_math::{bivariate_normal_cdf, correlated_difference_std_dev, normal_cdf_increment};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RainbowKind {
    CallOnMin,
    CallOnMax,
    PutOnMin,
    PutOnMax,
}

// Price the positive part of one lognormal behind a second Gaussian
// exercise condition. h and g are signed *cash-measure* thresholds.
fn gated_black<T: Real>(a: T, k: T, sd: T, h: T, g: T, rho: T, cp: f64) -> T {
    let v = sd * cp;
    if rho.val() == -1. {
        let width = h + g;
        if width.val() <= 0. {
            return T::zero();
        }
        if width.val() < 0.1 {
            // The one-factor exercise interval can itself be tiny.
            let rule = ql_math::quadrature::gauss_legendre(8);
            let mut value = T::zero();
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = width * ((x + 1.) * 0.5);
                value += (t - h).norm_pdf() * (v * t).exp_m1() * w;
            }
            return k * width * value * (cp * 0.5);
        }
    }
    let cash = bivariate_normal_cdf(h, g, rho);
    if sd.val() > 1e-4 || !h.val().is_finite() || !g.val().is_finite() {
        let asset = bivariate_normal_cdf(h + v, g + rho * v, rho);
        return (a * asset - k * cash) * cp;
    }
    let log = v * (h + v * 0.5);
    let gap = if log.val().abs() < 0.5 {
        k * log.exp_m1()
    } else {
        a - k
    };
    // Integrate d Phi_2(h+t,g+rho*t;rho)/dt over the short tilt,
    // keeping the possibly sub-ulp probability change separate.
    let change = if rho.val() == 1. {
        normal_cdf_increment(h.min_val(g), v)
    } else if rho.val() == -1. {
        normal_cdf_increment(h, v) + normal_cdf_increment(g, -v)
    } else {
        let q = ((T::one() - rho) * (T::one() + rho)).sqrt();
        let p = normal_cdf_increment(h, v) * ((g - rho * h) / q).norm_cdf();
        let arg = (h - rho * g) / q;
        let mut sum = T::zero();
        for x in [0.5 - 0.5 / 3_f64.sqrt(), 0.5 + 0.5 / 3_f64.sqrt()] {
            let t = v * x;
            sum += (g + rho * t).norm_pdf() * (arg + q * t).norm_cdf();
        }
        p + rho * v * sum * 0.5
    };
    (gap * cash + a * change) * cp
}

// If the exercise region lies between nearly opposite half-planes, integrate
// the positive payoff directly. With t = width*z the conditional test is
// Z <= offset-z. The second integral is the tilted exercise probability.
fn thin_payoff([a, k]: [f64; 2], u: f64, h: f64, offset: f64, width: f64, cp: f64) -> (f64, f64) {
    // Beyond the gate, its Gaussian tail and the (possibly tilted)
    // density decay together. The density can still be rising at
    // the gate. Integrate 55 log units past their joint peak.
    let start = offset.max(0.);
    let rate = 1. + width * width;
    let center = if cp > 0. { h + u } else { h };
    let slope = start - offset + width * (width * start - center);
    let extent = start
        + if slope > 0. {
            112. / (slope.hypot((112. * rate).sqrt()) + slope)
        } else {
            -slope / rate + 11. / rate.sqrt()
        };
    let spacing = (16. / (width * (h.abs() + u) + (-offset).max(0.))).min(3.);
    let panels = (extent / spacing).ceil().max(1.) as usize;
    let rule = ql_math::quadrature::gauss_legendre(16);
    let step = extent / (panels as f64);
    let mut payoff = 0.;
    let mut asset_mass = 0.;
    for i in 0..panels {
        for (x, w) in rule.unit_interval() {
            let z = (i as f64 + x) * step;
            let t = width * z;
            let gate = (offset - z).norm_cdf() * w * width * step;
            let density = (t - h - cp * u).norm_pdf();
            // Always exponentiate the negative log payoff distance.
            let amount = if cp > 0. {
                a * density
            } else {
                k * (t - h).norm_pdf()
            };
            payoff -= amount * (-u * t).exp_m1() * gate;
            asset_mass += density * gate;
        }
    }
    (payoff, asset_mass)
}

fn thin_region(h: f64, g: f64, r: f64, eta: f64, width: f64) -> bool {
    // With |h| < 40 and positive finite prepaid levels, width < 108
    // follows from the range of log(a/k). Bound work on overflowed inputs.
    width < 108. && r < -0.9 && h + g < 12. * eta && h.abs().max(g.abs()) < 40.
}

// Signed distance in standard deviations. Near a singular correlation
// the last bits of the drift can locate the entire exercise region.
fn threshold(s: f64, k: f64, [r, q]: [f64; 2], v: f64, t: f64, sd: f64, rho: f64) -> f64 {
    if rho.abs() < 0.99 {
        return (log_ratio(s, k) + (r - q) * t) / sd - sd * 0.5;
    }
    let c = ql_ad::ScaledJetCoeff::from_f64;
    let m = ql_math::scaled_math::scaled_ln(c(s) / k);
    ((m + ((c(r) - c(q)) - c(v) * v * 0.5) * t) / sd).to_f64()
}

// Along a zero-primal AD displacement, a first variation of order n
// is a polynomial of degree at most n−1 in the path parameter.
fn variation<T: Real>(change: impl Fn(f64) -> T) -> T {
    if T::derivative_order() <= 2 {
        return change(0.5);
    }
    let rule = ql_math::quadrature::gauss_legendre(T::derivative_order().div_ceil(2));
    rule.unit_interval()
        .fold(T::zero(), |sum, (t, w)| sum + change(t) * w)
}

// Conditional strike on the line where both terminal asset values coincide.
// u and v are total log deviations and w is the log-ratio deviation.
fn crossing<T: Real>(u: T, v: T, r: T, w: T, x: T, y: T) -> T {
    let eta = ((T::one() - r) * (T::one() + r)).sqrt();
    ((T::one() - r) * (v + u) * (x + y) * 0.5 + (T::one() + r) * (v - u) * (x - y) * 0.5)
        / (w * eta)
        + u * v * eta / w
}

fn conditional<T: Real>(x: T, y: T, r: T, eta: T) -> T {
    let sign = r.val().signum();
    (y - x * sign + x * (T::from_f64(sign) - r)) / eta
}

// The signed changes of log forward, strike and volatility enter both
// Gaussian exercise problems through the same Black curvature.
fn black_curvature<T: Real>(a: T, k: T, u: T, h: T, du: T) -> T {
    let m = a - k - h * du;
    m * m / u + (k * 2. + h * du) * du
}

// Stulz (1982), call on minimum or put on maximum. Retain the independent
// loading when a projected correlation rounds to ±1.
fn joint_payoff<T: Real>(inputs: [T; 6], [h1, h2]: [f64; 2], log_ratio: f64, cp: f64) -> T {
    let [a, b, k, u, v, r] = inputs.map(|x| x.val());
    let w = correlated_difference_std_dev(u, v, r);
    let d = log_ratio / w + w * 0.5;
    let eta = ((1. - r) * (1. + r)).sqrt();
    let x0 = (-r).mul_add(h1, h2) / eta;
    let y0 = (-r).mul_add(h2, h1) / eta;
    let cash = bivariate_normal_cdf(cp * h1, cp * h2, r);
    let (price, m1, m2) = if thin_region(cp * h1, cp * h2, r, eta, u.max(v)) {
        let (p, m1) = thin_payoff([a, k], u, cp * h1, cp * x0, eta / (u / v - r), cp);
        let (q, m2) = thin_payoff([b, k], v, cp * h2, cp * y0, eta / (v / u - r), cp);
        (p + q, m1, m2)
    } else {
        let l1 = r.mul_add(v, -u);
        let l2 = r.mul_add(u, -v);
        let m1 = ql_math::bivariate_normal_cdf_from_factors(cp * (h1 + u), -cp * d, l1, v * eta);
        let m2 =
            ql_math::bivariate_normal_cdf_from_factors(cp * (h2 + v), cp * (d - w), l2, u * eta);
        let price = if u.min(v) < 1e-4 {
            let g = (0.5 * (u - v) * (u + v) - log_ratio) / w * cp;
            gated_black(a, k, u, cp * h1, g, (l1 / w).clamp(-1., 1.), cp)
                + gated_black(b, k, v, cp * h2, -g, (l2 / w).clamp(-1., 1.), cp)
        } else {
            (a * m1 + b * m2 - k * cash) * cp
        };
        (price, m1, m2)
    };
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(price);
    }
    let [da, db, dk, du, dv, dr] = inputs.map(|x| x - x.val());
    // Each strike boundary contributes its own conditional vega. On
    // the exchange boundary the contribution is minus vega times dw.
    let f10 = k * h1.norm_pdf() * (cp * x0).norm_cdf();
    let f20 = k * h2.norm_pdf() * (cp * y0).norm_cdf();
    let m0 = a * d.norm_pdf() * (cp * crossing(u, v, r, w, h1, h2)).norm_cdf();
    let mut result = T::from_f64(price) + (da * m1 + db * m2 - dk * cash) * cp;
    result += du * f10 + dv * f20 - (du * (-r).mul_add(v, u) + dv * (-r).mul_add(u, v)) * (m0 / w);
    if !T::needs_second_order() {
        return result + dr * ((u / w) * v * m0);
    }
    let terms = |t: f64| {
        let l1 = (da * t / a).ln_1p();
        let l2 = (db * t / b).ln_1p();
        let lk = (dk * t / k).ln_1p();
        let hu = du * t + u;
        let hv = dv * t + v;
        let x = T::from_f64(h1) + ((l1 - lk) - du * t * ((hu + u) * 0.5 + h1)) / hu;
        let y = T::from_f64(h2) + ((l2 - lk) - dv * t * ((hv + v) * 0.5 + h2)) / hv;
        [hu, hv, x, y, l1 - l2 + log_ratio]
    };
    // First move cash and volatility with the correlation held fixed.
    // The Hessian combines two Black strike terms, the exchange term
    // and one joint density where all three prices agree.
    let fixed_r = T::from_f64(r);
    let full = dr.has_nonzero_derivative_lanes().then(|| terms(1.));
    result
        + variation(|t| {
            let [hu, hv, x, y, ratio] = terms(t);
            let w = correlated_difference_std_dev(hu, hv, fixed_r);
            let d = ratio / w + w * 0.5;
            let ga = conditional(x, y, fixed_r, T::from_f64(eta));
            let gb = conditional(y, x, fixed_r, T::from_f64(eta));
            let f1 = (dk * t + k) * x.norm_pdf() * (ga * cp).norm_cdf();
            let f2 = (dk * t + k) * y.norm_pdf() * (gb * cp).norm_cdf();
            let exchange =
                (da * t + a) * d.norm_pdf() * (crossing(hu, hv, fixed_r, w, x, y) * cp).norm_cdf();
            let dw = ((-fixed_r).mul_add(hv, hu) * du + (-fixed_r).mul_add(hu, hv) * dv) / w;
            let ra = da / (da * t + a);
            let rb = db / (db * t + b);
            let rk = dk / (dk * t + k);
            let edge1 = black_curvature(ra, rk, hu, x, du);
            let edge2 = black_curvature(rb, rk, hv, y, dv);
            let turn = (hv * du - hu * dv) / w;
            let bend = turn * eta;
            let edge = black_curvature(ra, rb, w, d - w, dw) + bend * bend / w;
            let joint = (dk * t + k) * x.norm_pdf() * ga.norm_pdf();
            let wedge = ((x + hu) * du - (y + hv) * dv - (ra - rb) * 2.) * turn
                - dw * ((hv / w) * (w - d) * du + (hu / w) * d * dv);
            let mut answer = (f1 * edge1 + f2 * edge2 - exchange * edge
                + joint * wedge * (cp * eta) / w)
                * (1. - t);
            // Price's theorem gives dV/drho = uv/w times the asset density
            // on X=Y times the conditional strike probability there.
            if let Some([u, v, x, y, ratio]) = full {
                let rho = dr * t + r;
                let sd = correlated_difference_std_dev(u, v, rho);
                let d = ratio / sd + sd * 0.5;
                let p = (crossing(u, v, rho, sd, x, y) * cp).norm_cdf();
                answer += dr * (inputs[0] * d.norm_pdf() * p) * (u / sd) * v;
            }
            answer
        })
}

pub struct StulzRainbowEngine;
impl StulzRainbowEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        s1: T,
        s2: T,
        k: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        kind: RainbowKind,
    ) -> T {
        use RainbowKind::*;
        let call = matches!(kind, CallOnMin | CallOnMax);
        let on_min = matches!(kind, CallOnMin | PutOnMin);
        let a = s1 * (-q1 * t).exp();
        let b = s2 * (-q2 * t).exp();
        let strike = k * (-r * t).exp();
        let sig = correlated_difference_std_dev(v1, v2, rho);
        if t.val() <= 0. || sig.val() == 0. {
            // With a deterministic asset ratio the ordering is known.
            let (asset, vol) = if (a.val() <= b.val()) == on_min {
                (a, v1)
            } else {
                (b, v2)
            };
            return black76_undiscounted(asset, strike, vol, t, call);
        }

        let first_fixed = v1.val() == 0. || s1.val() == 0.;
        if first_fixed || v2.val() == 0. || s2.val() == 0. {
            // A call on the minimum or put on the maximum is a capped vanilla.
            // Use exchange volatility at the cap to retain risk in the fixed leg.
            let (fixed, other, vol) = if first_fixed { (a, b, v2) } else { (b, a, v1) };
            let cash = if call { fixed - strike } else { strike - fixed };
            let vanilla = || black76_undiscounted(other, strike, vol, t, call);
            let capped = call == on_min;
            if cash.val() <= 0. {
                return if capped { T::zero() } else { vanilla() };
            }
            let exchange = black76_undiscounted(other, fixed, sig, t, call);
            return if capped {
                vanilla() - exchange
            } else {
                cash + exchange
            };
        }

        let sqrt_t = t.sqrt();
        let ratio = || log_ratio(s1, s2) + (q2 - q1) * t;
        if k.val() <= 0. || strike.val() == 0. {
            if !call {
                return T::zero();
            }
            let w = sig * sqrt_t;
            let d = ratio() / w + w * 0.5;
            let min = a * (-d).norm_cdf() + b * (d - w).norm_cdf();
            return (if on_min { min } else { a + b - min }) - strike;
        }
        let cp = if call { 1. } else { -1. };
        let st1 = v1 * sqrt_t;
        let st2 = v2 * sqrt_t;
        let joint = if rho.val().abs() == 1. {
            let y1 = ((log_ratio(s1, k) + (r - q1) * t) / st1 - st1 * 0.5) * cp;
            let y2 = ((log_ratio(s2, k) + (r - q2) * t) / st2 - st2 * 0.5) * cp;
            let g = ((st1 - st2) * (st1 + st2) * 0.5 - ratio()) / (sig * sqrt_t) * cp;
            let r1 = T::from_f64(rho.val().mul_add(v2.val(), -v1.val()).signum());
            let r2 = T::from_f64(rho.val().mul_add(v1.val(), -v2.val()).signum());
            if st1.val().min(st2.val()) < 1e-4 {
                gated_black(a, strike, st1, y1, g, r1, cp)
                    + gated_black(b, strike, st2, y2, -g, r2, cp)
            } else {
                // At exactly ±1 keep the joint CDF's unsupported
                // correlation sensitivity and its tie conventions.
                let w = sig * sqrt_t;
                let d = ratio() / w + w * 0.5;
                (a * bivariate_normal_cdf(y1 + st1 * cp, -d * cp, r1)
                    + b * bivariate_normal_cdf(y2 + st2 * cp, (d - w) * cp, r2)
                    - strike * bivariate_normal_cdf(y1, y2, rho))
                    * cp
            }
        } else {
            let h = [
                threshold(
                    s1.val(),
                    k.val(),
                    [r.val(), q1.val()],
                    v1.val(),
                    t.val(),
                    st1.val(),
                    rho.val(),
                ),
                threshold(
                    s2.val(),
                    k.val(),
                    [r.val(), q2.val()],
                    v2.val(),
                    t.val(),
                    st2.val(),
                    rho.val(),
                ),
            ];
            let spread = log_ratio(s1.val(), s2.val()) + (q2.val() - q1.val()) * t.val();
            joint_payoff([a, b, strike, st1, st2, rho], h, spread, cp)
        };
        // Price the joint side directly. Put-call parity loses deep put tails.
        if call == on_min {
            joint
        } else {
            black_scholes_price(s1, k, v1, t, r, q1, call)
                + black_scholes_price(s2, k, v2, t, r, q2, call)
                - joint
        }
    }
}

// X pays a vanilla when Y crosses its trigger. g and h are already
// signed for the call or put. On the trigger, dV/drho = u M where M
// is the tilted density times the conditional exercise probability.
fn gate<T: Real>(inputs: [T; 5], h: f64, cp: f64) -> T {
    let [a, k, u, g, r] = inputs.map(|x| x.val());
    let eta = ((1. - r) * (1. + r)).sqrt();
    let x = (-r).mul_add(h, g) / eta;
    let y = (-r).mul_add(g, h) / eta;
    let cash = bivariate_normal_cdf(h, g, r);
    let (price, mass) = if thin_region(h, g, r, eta, u) {
        thin_payoff([a, k], u, h, x, -eta / r, cp)
    } else {
        let mass = bivariate_normal_cdf(h + cp * u, g + cp * r * u, r);
        let p = if u > 1e-4 {
            (a * mass - k * cash) * cp
        } else {
            gated_black(a, k, u, h, g, r, cp)
        };
        (p, mass)
    };
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(price);
    }
    let m = (g + cp * r * u).norm_pdf() * a * (y + cp * u * eta).norm_cdf();
    let n = g.norm_pdf() * k * y.norm_cdf();
    let f = k * h.norm_pdf() * x.norm_cdf();
    let [da, dk, du, dg, dr] = inputs.map(|x| x - x.val());
    let pv = T::from_f64(price) + ((da * mass - dk * cash) + dg * (m - n)) * cp + du * (f + r * m);
    if !T::needs_second_order() {
        return pv + dr * (u * m);
    }
    let terms = |t: f64| {
        let v = du * t + u;
        let y = ((da * t / a).ln_1p() - (dk * t / k).ln_1p()) * cp
            - du * t * ((v + u) * (0.5 * cp) + h);
        (T::from_f64(h) + y / v, v)
    };
    let full = dr.has_nonzero_derivative_lanes().then(|| terms(1.).0);
    pv + variation(|t| {
        let (h, v) = terms(t);
        let a = da * t + a;
        let k = dk * t + k;
        let ga = dg * t + g;
        let gb = ga + v * (cp * r);
        let x = conditional(h, ga, T::from_f64(r), T::from_f64(eta));
        let y = conditional(ga, h, T::from_f64(r), T::from_f64(eta));
        let m = a * gb.norm_pdf() * (y + v * (cp * eta)).norm_cdf();
        let n = k * ga.norm_pdf() * y.norm_cdf();
        let f = k * h.norm_pdf() * x.norm_cdf();
        let joint = k * h.norm_pdf() * x.norm_pdf();
        let ra = da / a;
        let rk = dk / k;
        let db = dg + du * (r * cp);
        let mut answer = (f * black_curvature(ra, rk, v, h * cp, du)
            + (m * (ra * 2. - gb * db) * db - n * (rk * 2. - ga * dg) * dg) * cp
            + joint * eta * du * (dg + db))
            * (1. - t);
        if let Some(h_full) = full {
            let [asset, _, sd, trigger, _] = inputs;
            let z = dr * t + r;
            let eta = ((T::one() - z) * (T::one() + z)).sqrt();
            let b = conditional(trigger, h_full, z, eta) + sd * eta * cp;
            answer += dr * sd * asset * (trigger + z * sd * cp).norm_pdf() * b.norm_cdf();
        }
        answer
    })
}

pub struct TwoAssetCorrelationEngine;
impl TwoAssetCorrelationEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        s1: T,
        s2: T,
        k1: T,
        k2: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        is_call: bool,
    ) -> T {
        let cp = if is_call { 1. } else { -1. };
        let vanilla = || black_scholes_price(s2, k2, v2, t, r, q2, is_call);
        if t.val() <= 0. || v1.val() == 0. || s1.val() == 0. || k1.val() <= 0. {
            // A deterministic trigger at equality pays neither side.
            let hit = if s1.val() > 0. && k1.val() > 0. {
                (log_ratio(s1, k1) + (r - q1) * t).val() * cp > 0.
            } else {
                (s1.val() - k1.val()) * cp > 0.
            };
            return if hit { vanilla() } else { T::zero() };
        }
        let st1 = v1 * t.sqrt();
        let st2 = v2 * t.sqrt();
        let g = ((log_ratio(s1, k1) + (r - q1) * t) / st1 - st1 * 0.5) * cp;
        if st2.val() == 0.
            || s2.val() == 0.
            || (rho.val() == 0. && !rho.has_nonzero_derivative_lanes())
        {
            return vanilla() * g.norm_cdf();
        }
        let a = s2 * (-q2 * t).exp();
        let k = k2 * (-r * t).exp();
        if k2.val() <= 0. {
            return if is_call {
                a * (g + rho * st2).norm_cdf() - k * g.norm_cdf()
            } else {
                T::zero()
            };
        }
        if rho.val().abs() == 1. {
            let h = ((log_ratio(s2, k2) + (r - q2) * t) / st2 - st2 * 0.5) * cp;
            return gated_black(a, k, st2, h, g, rho, cp).max_val(T::zero());
        }
        let h = cp
            * threshold(
                s2.val(),
                k2.val(),
                [r.val(), q2.val()],
                v2.val(),
                t.val(),
                st2.val(),
                rho.val(),
            );
        let center = cp
            * threshold(
                s1.val(),
                k1.val(),
                [r.val(), q1.val()],
                v1.val(),
                t.val(),
                st1.val(),
                rho.val(),
            );
        let g = T::from_f64(center) + (g - g.val());
        gate([a, k, st2, g, rho], h, cp).max_val(T::zero())
    }
}
