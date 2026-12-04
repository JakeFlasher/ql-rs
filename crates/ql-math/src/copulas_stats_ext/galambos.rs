//! Negative logistic stable-tail exponent. Its shared power T is both the
//! reduction from independence in log space and the positive upper-tail mass.
use super::{GalambosCopula, check_param_range, check_unit_prob, clamp_prob_closed};
use crate::copula_ev::{contact_ratio, wide_log1p};
use crate::scaled_math::{scaled_exp as dd_exp_coeff, scaled_ln as dd_log_coeff};
use crate::{
    MathError,
    copula_ev::{
        EvMargins, Mode, boundary, centered_log, decay, directional_geometry, independent, loss,
    },
    copula_tangent::tangent_lift,
};
use ql_ad::{Real, ScaledJetCoeff as W};
use std::f64::consts::LN_2;
fn w(x: f64) -> W {
    W::from_f64(x)
}
fn exp(x: f64) -> W {
    W::from_log_product(1., x)
}
fn logrel(x: f64) -> f64 {
    if x == 0. { 1. } else { x.ln_1p() / x }
}

struct NegativeLogistic {
    margins: EvMargins,
    theta: f64,
    soft: f64,
    s: f64,
    upper: bool,
}
impl NegativeLogistic {
    fn new(p: f64, q: f64, t: f64, upper: bool) -> Self {
        let margins = EvMargins::new(p, q, upper);
        let soft = (-t * margins.d.abs()).exp().ln_1p();
        Self {
            margins,
            theta: t,
            soft,
            s: soft / t,
            upper,
        }
    }
    fn value(&self, p: f64, q: f64, mode: Mode) -> f64 {
        let EvMargins { u, v, x, y, dx, d } = self.margins;
        let m = x.min(y);
        let del = m * (-(-self.s).exp_m1());
        let c = u.min(v) * (-del).exp();
        match mode {
            Mode::Joint => c,
            Mode::Conditional => {
                let xcut = (self.theta + 1.) * d.max(0.) + (1. + 1. / self.theta) * self.soft;
                (-del - (-dx).max(0.)).exp() * (-(-xcut).exp_m1())
            }
            Mode::Exceedance => {
                let dep = m * (-self.s).exp();
                let v = if dep < f64::MIN_POSITIVE && p * q < f64::MIN_POSITIVE {
                    (w(p) * q + w(m) * exp(-self.s) * c).to_f64()
                } else {
                    p.mul_add(q, c * (-(-dep).exp_m1()))
                };
                v.clamp((p.min(q) - (1. - p.max(q))).max(0.), p.min(q))
            }
        }
    }
    // A θ-slope vanishes on a radial surface, not just at a parameter
    // boundary. Recover the actual binary margin displacements and entropy
    // before cancellation in J[x−(1+T)w]+wz log(x/y).
    fn contact_theta(&self, p: f64, q: f64) -> (W, W) {
        let t = self.theta;
        let one = w(1.);
        let log_mark = |p: f64| {
            if self.upper && p < 0.125 {
                -wide_log1p(w(-p))
            } else {
                -dd_log_coeff(if self.upper { one - w(p) } else { w(p) })
            }
        };
        let x = log_mark(p);
        let y = log_mark(q);
        let d = if self.margins.d.abs() < 0.125 {
            contact_ratio(p, q, self.upper, self.margins.d)
        } else {
            dd_log_coeff(x / y)
        };
        let positive = d.hi >= 0.;
        let h = if positive { d * t } else { -d * t };
        let e = dd_exp_coeff(-h);
        let a = one / (one + e);
        let sm = e * a;
        let (wx, z) = if positive { (sm, a) } else { (a, sm) };
        let soft = wide_log1p(e);
        let power = (if positive { y } else { x }) * dd_exp_coeff(-soft / t);
        let j = (soft + sm * h) / t / t;
        let cross = wx * z * d;
        (
            power / x * (j * (x - (one + power) * wx) + cross),
            power / y * (j * (y - (one + power) * z) - cross),
        )
    }
    fn jet<T: Real>(self, args: [T; 3], value: f64, mode: Mode) -> T {
        let EvMargins { u, v, x, y, dx, d } = self.margins;
        let t = self.theta;
        let m = x.min(y);
        let one = w(1.);
        let n = w(t) + one;
        let hd = t * d.abs();
        let ed = exp(-hd);
        let ef = (-hd).exp();
        let small = ed / (1. + ef);
        let soft = ed * logrel(ef);
        let ent = soft + small * hd;
        let (wx, z) = if d >= 0. {
            (small, one - small)
        } else {
            (one - small, small)
        };
        let wz = wx * z;
        let imbalance = (0.5 * t * d).tanh(); // z−wx
        let s = soft / t;
        let frac = decay(s);
        let power = frac * m;
        let delta = loss(s) * m;
        let gx = delta + w((-dx).max(0.));
        let gy = delta + w(dx.max(0.));
        let bx = w(d.max(0.)) + s;
        let by = w((-d).max(0.)) + s;
        let rx = wx * loss(bx);
        let ry = z * loss(by);
        let px = wx * decay(bx);
        let py = z * decay(by); // T_x,T_y
        let ax = z + rx;
        let ay = wx + ry;
        let mass = rx + ry; // L_x,L_y,L_x+L_y−1
        let (p, q) = (args[0].val(), args[1].val());
        let iu = if self.upper { one + w(p) / u } else { one / u };
        let iv = if self.upper { one + w(q) / v } else { one / v };
        let (m_u, m_v) = if self.upper {
            (one - w(p), one - w(q))
        } else {
            (w(u), w(v))
        };
        let power_val = power.to_f64();
        let norm = if power_val < 0.125 {
            one + power
                * if power_val == 0. {
                    1.
                } else {
                    power_val.exp_m1() / power_val
                }
        } else {
            exp(power_val)
        }; // C/(uv)
        let (fx, fy, c) = if power_val < 0.125 {
            (m_v * norm, m_u * norm, m_u * m_v * norm)
        } else {
            let (fx, fy) = (decay(gx), decay(gy));
            (fx, fy, if d >= 0. { m_u * fx } else { m_v * fy })
        };
        let (h, k) = (fx * ax, fy * ay);
        let (ku, kv) = (iu / x, iv / y);
        let (xm, ym) = (centered_log(x, u), centered_log(y, v));
        let (dk, dkk) = directional_geometry(dx, d, y, xm, ym, ku, kv);
        let di = if self.upper {
            (w(q) - w(p)) * iu * iv
        } else {
            (w(u) - w(v)) * iu * iv
        };
        let j = ent / t / t;
        let jt = power * j;
        let curvature = n * power * wz;
        let spectral = curvature / x / y;
        let (sx, sy) = if d >= 0. {
            (w(dx), W::ZERO)
        } else {
            (W::ZERO, w(-dx))
        };
        // The weak-association θ score can vanish at x=1/2, just as
        // the complete-dependence tangent has a stationary point at x=1.
        let half = |r: f64, prob: W| {
            if (r - 0.5).abs() < 0.05 {
                -dd_log_coeff(prob) - w(0.5)
            } else {
                w(r - 0.5)
            }
        };
        let xhalf = half(x, m_u);
        let yhalf = half(y, m_v);
        let (xx, yy) = if self.s < 0.125 {
            let mm = if d >= 0. { ym } else { xm };
            (
                sx + z * mm + w(imbalance) + wx * delta,
                sy + wx * mm - w(imbalance) + z * delta,
            )
        } else {
            (
                xhalf + w(imbalance) * 0.5 - wx * power,
                yhalf - w(imbalance) * 0.5 - z * power,
            )
        };
        let (cx, cy) = (power / x * xx, power / y * yy); // T L_x−T_x and its transpose
        let mut gtheta = j * cx + px * z * d;
        let mut ktheta = j * cy - py * wx * d;
        let magnitude = |a: W| if a.is_zero() { i64::MIN / 2 } else { a.exp2 };
        let near = |g: W, f: W, side: W| magnitude(g) + 12 < magnitude(j * f).max(magnitude(side));
        let contact =
            near(gtheta, power * ax + px, px * z * d) || near(ktheta, power * ay + py, py * wx * d);
        if contact {
            (gtheta, ktheta) = self.contact_theta(p, q);
        }
        let hu = -fx * px * iu * (ax + n * z / x);
        let cv = norm * (ax * ay + spectral);
        let gv = -fy * py * iv * (ay + n * wx / y);
        let (mut gu, mut hv) = (fx * gtheta, fy * ktheta);
        let abdiff = if d >= 0. {
            py * loss(n * d)
        } else {
            -px * loss(n * (-d))
        }; // L_x−L_y= T_y−T_x
        let angle = if d >= 0. {
            fx * (abdiff + ay * loss(w(dx)))
        } else {
            fy * (abdiff - ax * loss(w(-dx)))
        };
        let lm = if (u - v).abs() < 0.25 * u.min(v) {
            mass * iu + ay * di
        } else {
            -px * iu + ay * iv
        };
        let mu = -wx * ku - z * kv;
        let (g, mut hh, mut tang);
        if mode == Mode::Conditional {
            let ti = (n + one) * imbalance;
            let ls = (1. / t).ln_1p();
            // (1+θ)z−θw vanishes at θd=−log(1+1/θ). Keep the
            // original two-part marginal contrast on this narrow contact.
            let root = |r: f64, wi: W, pair: W, sg: f64| {
                if r.abs() < 0.001 * ls {
                    let a = wide_log1p(one / t) + contact_ratio(p, q, self.upper, d) * (sg * t);
                    let v = a.to_f64();
                    let e = if v == 0. { a } else { a * (v.exp_m1() / v) };
                    Some(wi * t * e)
                } else if x.max(y) < 0.125 {
                    Some(pair)
                } else {
                    None
                }
            };
            let xu = if let Some(score) = root(ls + t * d, wx, z + w(t) * imbalance, 1.) {
                (one - px * 2.) * x - ay * y + score
            } else {
                (one - px * 2.) * xm - ay * ym + ti + rx * 2. - ry
            };
            let yv = if let Some(score) = root(ls - t * d, z, wx - w(t) * imbalance, -1.) {
                (one - py * 2.) * y - ax * x + score
            } else {
                (one - py * 2.) * ym - ax * xm - ti + ry * 2. - rx
            };
            let mut uv = norm * iu * (-px * ax * ay + spectral / x * xu);
            let mut vv = norm * iv * (-py * ax * ay + spectral / y * yv);
            let diff = cv * (abdiff * iu + py * di)
                + norm
                    * spectral
                    * ((ku + kv) * (w(dx) + power * imbalance) + (n + w(t)) * imbalance * ku
                        - (wx - w(t) * imbalance) * dk);
            if !uv.is_zero()
                && !vv.is_zero()
                && (diff.is_zero() || diff.exp2 + 4 < uv.exp2.max(vv.exp2))
            {
                if uv.exp2 > vv.exp2 {
                    uv = vv + diff;
                } else {
                    vv = uv - diff;
                }
            }
            let l1 = -px * iu;
            let l2 = ay * iv;
            let df = n * px * z;
            let ctheta =
                px * z * (one + n * (one + power) * j - (w(t) * imbalance + z) * d) - wz * d * cx;
            let mix = |ell: W, m: W, dinc: W| fx * (ell * gtheta + jt * ax * m + ctheta * dinc);
            g = [hu, cv, gu];
            hh = [
                fx * px
                    * iu
                    * iu
                    * (ax * (one + px) + n * z / x / x * (px * (3. * xm) - ti - rx * 3.)),
                uv,
                mix(l1, -wx * ku, -ku),
                vv,
                mix(l2, -z * kv, kv),
                fx * (jt * gtheta + (j * j - j * 2. / t - wz * d * d / t) * cx
                    - power * px * j * j
                    + px * z * d * ((power + w(2.)) * j - w(imbalance) * d)),
            ];
            // Along the ridge use actual angle derivatives instead of trying to
            // cancel marginal curvatures of order θ² after contraction.
            let tails = px * iu + py * iv;
            let dt2 = if mass.to_f64() > 0.5 {
                tails * (tails - iv * 2.) + px * iu * iu + py * iv * iv
            } else {
                lm * lm - mass * iu * iu - ay * di * (iu + iv)
            };
            let pair = |base: W, l: W, e: W, e2: W| {
                fx * (ax * (base - curvature * dk * e)
                    + df * (e2 + lm * e + l * dk - (w(t) * imbalance + z) * dk * e))
            };
            tang = [
                fx * (ax * lm + df * dk),
                pair(dt2, lm, dk, dkk),
                pair(px * iu * (tails - di), l1, -ku, ku * ku * xm),
                pair(-l2 * tails, l2, kv, -kv * kv * ym),
                mix(lm, mu, dk),
            ];
        } else {
            let (mu0, mv0) = if self.upper {
                (px + ax * loss(gx), py + ay * loss(gy))
            } else {
                (h, k)
            };
            let (mut cu, mut cv0) = (mu0, mv0);
            let delta = if self.upper { -angle } else { angle };
            if !cu.is_zero()
                && !cv0.is_zero()
                && (delta.is_zero() || delta.exp2 + 4 < cu.exp2.max(cv0.exp2))
            {
                if cu.exp2 > cv0.exp2 {
                    cu = cv0 + delta;
                } else {
                    cv0 = cu - delta;
                }
            }
            let dd = if d >= 0. {
                fx * (-abdiff + py * loss(w(dx)))
            } else {
                fy * (-abdiff - px * loss(w(-dx)))
            };
            let td = if contact {
                gu - hv
            } else {
                jt * angle - j * dd + w(d) * (fx * px * z + fy * py * wx)
            };
            if !gu.is_zero()
                && !hv.is_zero()
                && (td.is_zero() || td.exp2 + 4 < gu.exp2.max(hv.exp2))
            {
                if gu.exp2 > hv.exp2 {
                    gu = hv + td;
                } else {
                    hv = gu - td;
                }
            }
            let sign = if self.upper { -1. } else { 1. };
            g = [cu, cv0, c * jt];
            hh = [
                hu,
                cv,
                gu * sign,
                gv,
                hv * sign,
                c * power * ((power + one) * j * j - j * 2. / t - wz * d * d / t),
            ];
            let form = |weighted: W, e: W, delta: W| {
                c * (mass * weighted - ax * ay * (-di) * e - curvature * dk * delta)
            };
            let qa = ax * iu * iu;
            let qb = ay * iv * iv;
            tang = [
                cu + cv0,
                form(qa + qb, -di, dk),
                form(qa, iu, -ku),
                form(qb, -iv, kv),
                c * power
                    * (j * ((if mass.to_f64() > 0.5 {
                        ku * (xhalf * 2. - (px + py) * x)
                    } else {
                        mass * iu + ku * xm
                    }) + ay * di
                        - z * dk)
                        - wz * d * dk)
                    * sign,
            ];
        }
        if contact && mode != Mode::Conditional {
            tang[4] = hh[2] + hh[4];
        }
        if (u - v).abs() > 0.125 * u.min(v) {
            tang = [
                g[0] + g[1],
                hh[0] + hh[1] * 2. + hh[3],
                hh[0] + hh[1],
                hh[1] + hh[3],
                hh[2] + hh[4],
            ];
        }
        if mode == Mode::Conditional && !hh[1].is_zero() {
            if tang[2].is_zero() || tang[2].exp2 + 6 < hh[1].exp2 {
                hh[0] = tang[2] - hh[1];
            }
            if tang[3].is_zero() || tang[3].exp2 + 6 < hh[1].exp2 {
                hh[3] = tang[3] - hh[1];
            }
        }
        tangent_lift(args, value, g, hh, 1., tang)
    }
}
impl<T: Real> GalambosCopula<T> {
    /// Negative logistic CDF; finite invalid margins retain the old closed projection.
    pub fn cdf(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Joint, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Joint, true))
    }
    /// Ordinary V|U=u CDF. At a null conditioning endpoint unchecked calls
    /// use the fixed-interior-v limit, with v=0,1 evaluated first.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Conditional, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Conditional, true))
    }
    /// Joint upper-tail probability on supplied marginal exceedance probabilities.
    pub fn joint_exceedance(&self, p: T, q: T) -> T {
        self.eval(p, q, Mode::Exceedance, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_joint_exceedance(&self, p: T, q: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(p, q, Mode::Exceedance, true))
    }
    pub fn upper_tail_dependence(&self) -> T {
        let t = self.theta;
        let p = t.val();
        if check_param_range(t, 0., f64::INFINITY).is_err() {
            return T::from_f64(f64::NAN);
        }
        if p == 0. || LN_2 / p > 10000. {
            return T::zero();
        }
        let ln2 = w(LN_2) + w(2.319_046_813_846_299_6e-17);
        let v = exp(-LN_2 / p);
        let g = v * ln2 / p / p;
        T::lift_jet2_fn(
            &[t],
            v.to_f64(),
            |_| g,
            |_, _| g * (ln2 - w(p) * 2.) / p / p,
        )
    }
    fn eval(&self, mut p: T, mut q: T, mode: Mode, checked: bool) -> Result<T, MathError> {
        let t = self.theta;
        check_param_range(t, 0., f64::INFINITY)?;
        if checked {
            check_unit_prob(p, q)?;
        } else {
            p = clamp_prob_closed(p).ok_or(MathError::NonFiniteEvaluation)?;
            q = clamp_prob_closed(q).ok_or(MathError::NonFiniteEvaluation)?;
        }
        let out = if let Some(value) = boundary(p, q, t, 0., mode, checked)? {
            value
        } else if t.val() == 0. {
            independent(p, q, mode)
        } else {
            let a = NegativeLogistic::new(p.val(), q.val(), t.val(), mode == Mode::Exceedance);
            // Beyond these scales not even a second marginal derivative and two
            // largest finite seeds can recover a nonzero exponential correction.
            if a.s > 10000. {
                independent(p, q, mode)
            } else if a.margins.d.abs() * t.val() > 10000. {
                if mode == Mode::Conditional {
                    T::from_f64(f64::from(a.margins.d > 0.))
                } else {
                    p.min_val(q)
                }
            } else {
                let value = a.value(p.val(), q.val(), mode);
                let args = [p, q, t];
                if args.iter().any(Real::has_nonzero_derivative_lanes) {
                    a.jet(args, value, mode)
                } else {
                    T::from_f64(value)
                }
            }
        };
        if checked && !out.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(out)
        }
    }
}
