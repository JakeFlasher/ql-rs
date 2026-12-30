//! Positive logistic exponent for the Gumbel–Hougaard copula. Upper
//! exceedance takes tail probabilities directly, not complements rounded to one.
use super::{GumbelCopula, clamp_unit};
use crate::{
    MathError,
    copula_ev::{
        EvMargins, Family, Mode, boundary, centered_log, contact_ratio, decay,
        directional_geometry, logistic_scores, loss, wide_log1p,
    },
};
use ql_ad::{Real, ScaledJetCoeff as W};
use std::f64::consts::LN_2;

fn w(x: f64) -> W {
    W::from_f64(x)
}
fn exp(x: f64) -> W {
    W::from_log_product(1., x)
}
fn exprel(x: f64) -> f64 {
    if x == 0. { 1. } else { x.exp_m1() / x }
}
fn logrel(x: f64) -> f64 {
    if x == 0. { 1. } else { x.ln_1p() / x }
}
struct Norm {
    u: f64,
    v: f64,
    x: f64,
    y: f64,
    dx: f64,
    d: f64,
    theta: f64,
    soft: f64,
    delta: f64,
    upper: bool,
}
impl Norm {
    fn new(p: f64, q: f64, t: f64, upper: bool) -> Self {
        let EvMargins { u, v, x, y, dx, d } = EvMargins::new(p, q, upper);
        let soft = (-t * d.abs()).exp().ln_1p();
        let delta = x.max(y) * (soft / t).exp_m1();
        Self {
            u,
            v,
            x,
            y,
            dx,
            d,
            theta: t,
            soft,
            delta,
            upper,
        }
    }
    fn value(&self, p: f64, q: f64, mode: Mode) -> f64 {
        let Self {
            x,
            y,
            dx,
            d,
            theta: t,
            delta,
            soft,
            ..
        } = *self;
        if t == 1. {
            return if mode == Mode::Conditional { q } else { p * q };
        }
        let c = self.u.min(self.v) * (-delta).exp();
        match mode {
            Mode::Joint => c,
            Mode::Conditional => {
                (-(-dx).max(0.) - delta - (t - 1.) * (-d).max(0.) - (t - 1.) / t * soft).exp()
            }
            Mode::Exceedance => {
                let a = (t - 1.) / t;
                let r = (-d.abs()).exp();
                let z = -(-(t - 1.) * d.abs()).exp_m1();
                let wrz = (r / (1. + r)) * z;
                let dep = a * r.ln_1p() - (-wrz).ln_1p() / t;
                // K=x+y−L, as min(x,y) times bounded, positive divided differences.
                let share = ((1. + r) * a * logrel(r) + z / t * logrel(-wrz)) * exprel(-dep);
                let k = x.min(y) * share;
                let mass = if k < f64::MIN_POSITIVE && p * q < f64::MIN_POSITIVE {
                    (w(p) * q + w(x.min(y)) * share * c).to_f64()
                } else {
                    p.mul_add(q, c * (-(-k).exp_m1()))
                };
                mass.clamp((p.min(q) - (1. - p.max(q))).max(0.), p.min(q))
            }
        }
    }
    fn jet<T: Real>(&self, args: [T; 3], value: f64, mode: Mode) -> T {
        let Self {
            u,
            v,
            x,
            y,
            dx,
            d,
            theta: t,
            upper,
            ..
        } = *self;
        let one = w(1.);
        let zero = W::ZERO;
        let tau = t - 1.;
        let big = x.max(y);
        // wx=x^θ/(x^θ+y^θ), wy=1−wx. Their entropy gives −∂θ log L.
        // exp(−8000) cannot survive even the inverse margin factors of a
        // conditional Hessian followed by two maximum finite seeds.
        let hd = (d * t).abs();
        let (small, soft, ent) = if hd > 8000. {
            (zero, zero, zero)
        } else {
            let ed = exp(-hd);
            let e = (-hd).exp();
            let small = ed / (1. + e);
            let soft = ed * logrel(e);
            (small, soft, soft + small * hd)
        };
        let (wx, wy) = if d >= 0. {
            (one - small, small)
        } else {
            (small, one - small)
        };
        let wz = wx * wy;
        let s = soft / t;
        let delta = s * exprel(s.to_f64()) * big;
        let ell = w(big) + delta;
        // gx=L−x and lx=−log L_x, hence C_u=exp(−gx−lx).
        let gx = delta + w((-dx).max(0.));
        let gy = delta + w(dx.max(0.));
        let lx = soft * (tau / t) + w((-d).max(0.)) * tau;
        let ly = soft * (tau / t) + w(d.max(0.)) * tau;
        let ay = decay(ly);
        let hx = decay(gx + lx);
        let hy = decay(gy + ly);
        let (pu, pv) = (args[0].val(), args[1].val());
        let iu = if upper { one + w(pu) / u } else { one / u };
        let iv = if upper { one + w(pv) / v } else { one / v };
        let weak_edge = tau < 0.125 && x.min(y) < 0.125 && d.abs() > 0.125;
        let mark = |p: f64, z: f64| {
            if weak_edge && z < 0.125 {
                -wide_log1p(w(if upper { -p } else { p - 1. }))
            } else {
                w(z)
            }
        };
        let ku = iu / mark(pu, x);
        let kv = iv / mark(pv, y);
        let c = if upper {
            (one - w(pu.max(pv))) * decay(delta)
        } else {
            w(u.min(v)) * decay(delta)
        };
        let j = ent / t / t;
        let cl = c * ell;
        // x−1 and y−1 at the stationary point of −u log u. The split
        // constant prevents subtracting independently rounded near-unit logs.
        let xm = centered_log(x, u);
        let ym = centered_log(y, v);
        let lm = w(if d >= 0. { xm } else { ym }) + delta;
        let radial = lm * j;
        let mut ht = radial + wy * d;
        let mut kt = radial - wx * d;
        let small_score =
            |score: W| score.is_zero() || score.exp2 + 12 < (ell * j).exp2.max(j.exp2);
        if !j.is_zero() && (small_score(ht) || small_score(kt)) {
            (ht, kt) = logistic_scores::<false>(pu, pv, upper, d, t);
        }
        let au = loss(lx) * iu + wy * tau * ku;
        let bv = ay * iv + wy * tau * kv;
        let cuu = -hx * au;
        let cuv = hx * bv;
        let cvv = -hy * (loss(ly) * iv + wx * tau * kv);
        // Directions of the homogeneous log norm. d=log(x/y);
        // x−y is retained even when the two rounded x,y are equal.
        let (dk, dkk) = directional_geometry(dx, d, y, xm, ym, ku, kv);
        let xt = -ku;
        let yt = -kv;
        let mu = wx * xt + wy * yt;
        let m = ell + w(tau);
        let cpair = |xi: W, xj: W, yi: W, yj: W, di: W, dj: W| {
            cl * (wx * gx * xi * xj + wy * gy * yi * yj - m * wz * di * dj)
        };
        let (mut g, mut h, mut tang);
        if mode == Mode::Conditional {
            let sx = -au;
            let sy = bv;
            let st = gx * ku + m * wy * dk;
            let hpair = |fi: W, fj: W, xi: W, xj: W, di: W, dj: W, dij: W| {
                hx * (fi * fj - gx * x * xi * xj + ell * wy * (xi * dj + xj * di) + m * wy * dij
                    - wy * (ell * wy + m * wx * t) * di * dj)
            };
            let cross =
                |fi: W, mi: W, di: W| hx * (fi * ht + ell * j * mi + wy * (one - m * wx * d) * di);
            let ubar = loss(lx);
            let vbar = loss(ly);
            let tzu = wy * tau / x;
            let imbalance = -(d * (0.5 * t)).tanh(); // z−w, including the zero at equal marks
            let ti = (w(t) + one) * imbalance;
            let ap = decay(lx) * loss(w((-d).max(0.)) + s);
            let ax = decay(lx);
            let bp = ay * loss(w(d.max(0.)) + s);
            let frac = w(tau) / m.to_f64();
            let small = ell / m.to_f64();
            // H_uv and H_vv are the two marginal derivatives of the same
            // symmetric copula density. Center near independence or strong association.
            let (dsx, dsy) = if t < 2. {
                (
                    ubar * x + w(tau) * imbalance - wx * frac,
                    vbar * y - w(tau) * imbalance - wy * frac,
                )
            } else {
                (
                    ubar * xm - ap + w(t) * imbalance + wx * small,
                    vbar * ym - bp - w(t) * imbalance + wy * small,
                )
            };
            let mut uv = -cuv * ku * dsx;
            let mut vv = -cuv * kv * dsy;
            if d.abs() < 0.125 {
                let ba = if d >= 0. {
                    -ax * loss(w(d) * tau)
                } else {
                    ay * loss(w(-d) * tau)
                };
                let diff = w(dx) * ubar + ba * y + (w(tau) * 2. + frac) * imbalance;
                let dh = cuv * (-ku * diff + dk * dsy);
                if !uv.is_zero()
                    && !vv.is_zero()
                    && (dh.is_zero() || dh.exp2 + 4 < uv.exp2.max(vv.exp2))
                {
                    if uv.exp2 > vv.exp2 {
                        uv = vv + dh;
                    } else {
                        vv = uv - dh;
                    }
                }
            }
            // As u approaches one, 3*(x-1) loses x before the leading
            // constants cancel at theta=2. Use ubar+ap=wy on this edge.
            let score = if x < 0.125 && d < -0.125 {
                let score = ubar * x * 3. + wy * (t - 2.) - wx * (w(t) + one);
                if score.to_f64().abs() < 0.001 * x {
                    // A second cancellation occurs when x is close to y².
                    let odds = crate::scaled_math::scaled_exp(contact_ratio(pu, pv, false, d) * t);
                    let x = -wide_log1p(w(u - 1.));
                    ubar * x * 3. + (w(t - 2.) - odds * (w(t) + one)) / (one + odds)
                } else {
                    score
                }
            } else {
                ubar * (3. * xm) + ti - ap * 3.
            };
            g = [hx * sx, hx * sy, hx * ht];
            h = [
                hx * iu * iu * (ubar * (one + ubar) + tzu / x * score),
                uv,
                cross(sx, wx * xt, xt),
                vv,
                cross(sy, wy * yt, -yt),
                hx * (ht * ht - ell * j * j - lm * j * 2. / t - m * wz * d * d / t),
            ];
            let diff = h[0] - h[1];
            if !h[0].is_zero()
                && (diff.is_zero() || diff.exp2 + 12 < h[0].exp2)
                && (u * x / v - 1.).abs() < 0.125
            {
                // Huu−Huv at the opposite-margin cancellation ux≈v. Keep the
                // log displacement before multiplying by 1/x².
                let ux = -super::dd_ln_f64(u).scaled() * u;
                let rr = ux / v;
                let gm = (ux - w(v)) / v + rr * (wy * tau / y - vbar);
                let cz = wx / m.to_f64();
                let bracket =
                    wy * tau * imbalance - wx * (one + wy) - cz + gm * (w(imbalance) - cz);
                let dh = hx
                    * iu
                    * iu
                    * (ubar * (one + ubar)
                        + ubar * tzu * 3.
                        + ubar * (ay + wy * tau / y) * u / v
                        + w(tau) / x / x * bracket);
                h[0] = h[1] + dh;
            }
            tang = [
                hx * st,
                hpair(st, st, xt, xt, dk, dk, dkk),
                hpair(st, sx, xt, xt, dk, xt, ku * ku * xm),
                hpair(st, sy, xt, zero, dk, -yt, -kv * kv * ym),
                cross(st, mu, dk),
            ];
            if tau < 0.125 {
                // Center the tangent log-H slope around its independence
                // value 1/v. Every remaining marginal curvature is O(theta−1).
                let e = -ubar * iu - vbar * iv + wy * tau * dk;
                tang[0] = hx * (iv + e);
                let cf = w(tau) * (ax * wy * iu - ay * wx * iv - wz * t * dk);
                let dn = wy * tau;
                let (aa, bb) = (ubar * iu * iu, vbar * iv * iv);
                tang[1] = hx * (e * (iv * 2. + e) + aa + bb + cf * dk + dn * dkk);
                tang[2] = hx * ((iv + e) * sx + aa - cf * ku + dn * ku * ku * xm);
                let ev = -vbar * iv + dn * kv;
                tang[3] = hx * (iv * (ev + e) + ev * e + bb + cf * kv - dn * kv * kv * ym);
            }
            if t == 1. {
                g[0] = zero;
                g[1] = one;
                h[0] = zero;
                h[1] = zero;
                h[3] = zero;
                tang[0] = one;
                tang[1] = zero;
                tang[2] = zero;
                tang[3] = zero;
            }
        } else {
            let (mut hu, mut hv) = if upper {
                (loss(gx + lx), loss(gy + ly))
            } else {
                (hx, hy)
            };
            let lr = -dx - tau * d;
            let mut ut = hx * ht;
            let mut vt = hy * kt;
            if lr.abs() < 0.125 {
                // H−K and its θ derivative for opposing marginal shocks.
                let diff = if lr >= 0. {
                    -hy * loss(w(lr))
                } else {
                    hx * loss(w(-lr))
                };
                if upper {
                    if hu.is_zero() || (!hv.is_zero() && hu.exp2 < hv.exp2) {
                        hv = hu + diff;
                    } else {
                        hu = hv - diff;
                    }
                } else if lr >= 0. {
                    hu = hv + diff;
                } else {
                    hv = hu - diff;
                }
                let dt = diff * ht + hy * d;
                if ut.exp2 > vt.exp2 {
                    ut = vt + dt;
                } else {
                    vt = ut - dt;
                }
            }
            g = [hu, hv, cl * j];
            h = [
                cuu,
                cuv,
                ut,
                cvv,
                vt,
                cl * (lm * j * j - j * 2. / t - wz * d * d / t),
            ];
            tang = [
                hu + hv,
                cpair(xt, xt, yt, yt, dk, dk),
                cpair(xt, xt, yt, zero, dk, xt),
                cpair(xt, zero, yt, yt, dk, -yt),
                cl * (-lm * j * mu - wz * d * dk),
            ];
            if weak_edge {
                // In the weak-dependence corner the two angular terms
                // can dwarf the actual curvature. Sum the marginal slopes.
                tang[2] = cuu + cuv;
                tang[3] = cuv + cvv;
                tang[1] = tang[2] + tang[3];
            }
            if t == 1. {
                g[0] = w(pv);
                g[1] = w(pu);
                h[0] = zero;
                h[1] = one;
                h[3] = zero;
                tang[0] = g[0] + g[1];
                tang[1] = w(2.);
                tang[2] = one;
                tang[3] = one;
            }
            if upper {
                h[2] = -h[2];
                h[4] = -h[4];
                tang[4] = -tang[4];
            }
        }
        Family::Logistic.lift(args, value, mode, g, h, tang)
    }
}

impl<T: Real> GumbelCopula<T> {
    /// Logistic extreme-value CDF, for θ≥1. Invalid-range compatibility calls
    /// retain the old expression; valid margins are never epsilon-clamped.
    pub fn cdf(&self, u: T, v: T) -> T {
        if self.theta.val() < 1. || !(0. ..=1.).contains(&u.val()) || !(0. ..=1.).contains(&v.val())
        {
            let u = clamp_unit(u);
            let v = clamp_unit(v);
            return (-((-u.ln()).pow(self.theta) + (-v.ln()).pow(self.theta))
                .pow(T::one() / self.theta))
            .exp();
        }
        self.eval(u, v, Mode::Joint, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    /// Closed margins and finite θ≥1. Except for exact boundary reductions,
    /// a moving endpoint is rejected rather than assigned a two-sided jet.
    /// Parameter risk at independence is the smooth right-hand expansion.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Joint, true))
    }
    /// P(V≤v | U=u); for unchecked null conditioning endpoints the fixed-v
    /// interior limit is used (v=0 or 1 first). Checked evaluation rejects them.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Conditional, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Conditional, true))
    }
    /// P(U>1−p, V>1−q) from the actual upper marginal probabilities.
    pub fn joint_exceedance(&self, p: T, q: T) -> T {
        self.eval(p, q, Mode::Exceedance, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_joint_exceedance(&self, p: T, q: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(p, q, Mode::Exceedance, true))
    }
    fn eval(&self, p: T, q: T, mode: Mode, checked: bool) -> Result<T, MathError> {
        let t = self.theta;
        let (a, b) = (p.val(), q.val());
        if ![p, q, t].iter().all(Real::all_lanes_finite) {
            return Err(MathError::NonFiniteEvaluation);
        }
        if t.val() < 1. || !(0. ..=1.).contains(&a) || !(0. ..=1.).contains(&b) {
            return Err(MathError::NotBracketed);
        }
        let out = if let Some(v) = boundary(p, q, t, 1., mode, checked)? {
            v
        } else {
            let geom = Norm::new(a, b, t.val(), mode == Mode::Exceedance);
            let value = geom.value(a, b, mode);
            let args = [p, q, t];
            if args.iter().any(Real::has_nonzero_derivative_lanes) {
                geom.jet(args, value, mode)
            } else {
                T::from_f64(value)
            }
        };
        if checked && !out.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(out)
        }
    }
    pub fn kendall_tau(&self) -> T {
        let t = self.theta;
        if !t.val().is_finite() || t.val() < 1. {
            return T::one() - T::one() / t;
        }
        let v = t.val();
        if T::derivative_order() > 2 {
            return super::at_value((v - 1.) / v, T::one() - T::one() / t);
        }
        let j = w(1.) / v / v;
        T::lift_jet2_fn(&[t], (v - 1.) / v, |_| j, |_, _| j * (-2.) / v)
    }
    pub fn upper_tail_dependence(&self) -> T {
        let t = self.theta;
        let v = t.val();
        if !v.is_finite() || v < 1. {
            return T::from_f64(2.) - T::from_f64(2.).pow(T::one() / t);
        }
        if T::derivative_order() > 2 {
            return super::at_value(
                -2. * (-LN_2 * ((v - 1.) / v)).exp_m1(),
                -((T::one() / t - 1.) * LN_2).exp_m1() * 2.,
            );
        }
        let l = LN_2 / v;
        let j = w(l.exp()) * LN_2 / v / v;
        T::lift_jet2_fn(
            &[t],
            -2. * (-LN_2 * ((v - 1.) / v)).exp_m1(),
            |_| j,
            |_, _| j * (-2. - l) / v,
        )
    }
}
