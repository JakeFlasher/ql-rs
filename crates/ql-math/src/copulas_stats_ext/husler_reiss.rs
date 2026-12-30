//! Hüsler–Reiss has Gaussian *spectral* scores, not a Gaussian copula.
//! QuantLib's strength θ is the reciprocal of the Gaussian-maxima parameter λ.
use super::{HuslerReissCopula, check_param_range, check_unit_prob, clamp_prob_closed};
use crate::copula_ev::{
    EvMargins, Family, Mode, boundary, centered_log, contact_ratio, decay, directional_geometry,
    independent, loss,
};
use crate::{MathError, normal_log_cdf, normal_mills_ratio};
use ql_ad::{Real, ScaledJetCoeff as W};
use std::f64::consts::FRAC_1_SQRT_2;

fn w(v: f64) -> W {
    W::from_f64(v)
}
fn exp(v: f64) -> W {
    W::from_log_product(1., v)
}
const LOG_NORMAL: f64 = 0.918_938_533_204_672_7;
fn pdf(x: f64) -> W {
    exp(-0.5 * x * x - LOG_NORMAL)
}
fn lower(z: f64) -> W {
    if z < -35. {
        exp(normal_log_cdf(z))
    } else {
        w(z.norm_cdf())
    }
}
// Both tails and 2Φ(z)−1, including sub-ulp offsets about the median.
fn cut(x: W) -> (W, W, W) {
    let z = x.to_f64();
    let e = if z.abs() < 1e-8 {
        x * 0.797_884_560_802_865_4
    } else {
        w(libm::erf(z * FRAC_1_SQRT_2))
    };
    if z.abs() < 0.4 {
        ((w(1.) + e) * 0.5, (w(1.) - e) * 0.5, e)
    } else {
        let t = lower(-z.abs());
        if z < 0. {
            (t, w(1.) - t, e)
        } else {
            (w(1.) - t, t, e)
        }
    }
}
const RULE: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];
// Φ(c+h)−Φ(c−h), c,h≥0. Keep the actual width when c±h round to c.
fn band(c: f64, h: f64) -> W {
    if h * (1. + c) < 0.125 {
        let mut f = 0.;
        for (s, w) in RULE {
            let t = s * h;
            f += w * (-0.5 * t * t).exp() * (c * t).cosh();
        }
        pdf(c) * h * (2. * f)
    } else {
        lower(h - c) - lower(-h - c)
    }
}
// −d[Φ(−s)/φ(s)]/ds. Integrating this positive moment avoids subtracting
// nearly identical Mills ratios at strong dependence.
fn slope(s: f64) -> f64 {
    if s < 12. {
        return (-s).mul_add(normal_mills_ratio(s), 1.);
    }
    let r = 1. / (s * s);
    let (mut sum, mut t) = (1., 1.);
    for n in 1..=20 {
        t *= -f64::from(2 * n + 1) * r;
        sum += t;
        if t.abs() < 1e-17 {
            break;
        }
    }
    r * sum
}

struct Geometry {
    margins: EvMargins,
    theta: f64,
    k: f64,
    z: f64,
    upper: bool,
}
impl Geometry {
    fn new(p: f64, q: f64, t: f64, upper: bool) -> Self {
        let margins = EvMargins::new(p, q, upper);
        Self {
            margins,
            theta: t,
            k: 1. / t,
            z: (0.5 * t) * margins.d,
            upper,
        }
    }
    // Two well-separated normal cuts in the body need neither extended
    // coefficients nor a Mills-difference quadrature for the price.
    fn body(&self, p: f64, q: f64, mode: Mode) -> Option<f64> {
        let EvMargins { u, v, x, y, dx, d } = self.margins;
        let (k, z) = (self.k, self.z.abs());
        if !(0.125..=8.).contains(&k) || z > 8. || (self.upper && p.min(q) < 1e-80) {
            return None;
        }
        let big = x.max(y);
        let small = x.min(y);
        let lo = (-(k + z)).norm_cdf();
        let hi = (k - z).norm_cdf();
        let excess = small.mul_add(hi, -big * lo).max(0.);
        let c = u.min(v) * (-excess).exp();
        let bound = |f: f64| f.clamp((p.min(q) - (1. - p.max(q))).max(0.), p.min(q));
        Some(match mode {
            Mode::Joint => bound(c),
            Mode::Conditional => {
                (-(-dx).max(0.) - excess).exp() * if d >= 0. { 1. - lo } else { hi }
            }
            Mode::Exceedance => {
                let joint = small.mul_add((z - k).norm_cdf(), big * lo);
                bound(p.mul_add(q, c * (-(-joint).exp_m1())))
            }
        })
    }
    fn eval<T: Real>(self, args: [T; 3], mode: Mode) -> T {
        let Self {
            margins: EvMargins { u, v, x, y, dx, d },
            theta: t,
            k,
            z,
            upper,
        } = self;
        let [p, q, _] = args;
        let (pv, qv) = (p.val(), q.val());
        if z.abs() - k > 160. {
            // Opposite cuts >160σ: even two largest finite seeds and inverse
            // marginals cannot recover a nonzero normal-density correction.
            return if mode == Mode::Conditional {
                T::from_f64(f64::from(d > 0.))
            } else {
                p.min_val(q)
            };
        }
        let active = args.iter().any(Real::has_nonzero_derivative_lanes);
        let body = self.body(pv, qv, mode);
        if let Some(value) = body
            && !active
        {
            return T::from_f64(value);
        }
        let one = w(1.);
        let kw = one / t;
        let dw = if active && (z.abs() - k).abs() < 0.001 * k {
            contact_ratio(pv, qv, upper, d)
        } else {
            w(d)
        };
        let zw = dw * (0.5 * t);
        let (a, b) = (kw + zw, kw - zw);
        let (fa, sa, ea) = cut(a);
        let (fb, sb, eb) = cut(b);
        // L=xΦ(a)+yΦ(b), a=k+z, b=k−z and j=xφ(a)=yφ(b).
        let j = w(x.sqrt()) * y.sqrt() * exp(-0.5 * k * k - 0.5 * z * z - LOG_NORMAL);
        let (m, big) = (x.min(y), x.max(y));
        let excess = if d == 0. {
            w(x) * cut(kw).2
        } else if k < 5e-8 {
            j * kw * (2. * slope(z.abs()))
        } else if k < 0.125 {
            let c = z.abs();
            let mut mean = 0.;
            for (s, w) in RULE {
                mean += w * (slope(c - k * s) + slope(c + k * s));
            }
            j * kw * mean
        } else if d >= 0. {
            fb * m - sa * big
        } else {
            fa * m - sb * big
        };
        let gx = excess + w((-dx).max(0.));
        let gy = excess + w(dx.max(0.));
        let fx = decay(gx);
        let fy = decay(gy);
        let ux = if upper { one - w(pv) } else { w(u) };
        let vy = if upper { one - w(qv) } else { w(v) };
        let c = if d >= 0. { ux * fx } else { vy * fy };
        let h = fx * fa;
        let f = fy * fb;
        let value = body.unwrap_or_else(|| match mode {
            Mode::Joint => c
                .to_f64()
                .clamp((pv.min(qv) - (1. - pv.max(qv))).max(0.), pv.min(qv)),
            Mode::Conditional => h.to_f64().clamp(0., 1.),
            Mode::Exceedance => {
                let joint = sa * x + sb * y;
                (w(pv) * qv + c * loss(joint))
                    .to_f64()
                    .clamp((pv.min(qv) - (1. - pv.max(qv))).max(0.), pv.min(qv))
            }
        });
        if !active {
            return T::from_f64(value);
        }
        let iu = if upper { one + w(pv) / u } else { one / u };
        let iv = if upper { one + w(qv) / v } else { one / v };
        let (ku, kv) = (iu / x, iv / y);
        let alpha = t * 0.5;
        let (pa, pb) = (j / x, j / y);
        let xm = centered_log(x, u);
        let ym = centered_log(y, v);
        let (dk, dkk) = directional_geometry(dx, d, y, xm, ym, ku, kv);
        let di = if upper {
            (w(qv) - w(pv)) * iu * iv
        } else {
            (w(u) - w(v)) * iu * iv
        }; // 1/v−1/u
        let mass = band(z.abs(), k);
        let abdiff = band(k, z.abs()) * z.signum();
        let tiny = j * alpha;
        let gtheta = j * kw * kw * 2.; // −Lθ
        let a2d = zw * alpha;
        let mi = b * t;
        let mj = a * t;
        let gi = if mi.to_f64().abs() < 0.25 {
            fa * x * 2. - mi
        } else {
            w(xm) + ea * x + a2d * 2.
        };
        let gj = if mj.to_f64().abs() < 0.25 {
            fb * y * 2. - mj
        } else {
            w(ym) + eb * y - a2d * 2.
        };
        let hu = -fx * iu * (fa * sa + pa * alpha / x);
        let cv = h * iv * fb + (c * ku) * kv * tiny;
        let gv = -fy * iv * (fb * sb + pb * alpha / y);
        let itheta = fx * pa * kw * kw;
        let rawht = itheta * gi;
        let rawkt = fy * pb * kw * kw * gj;
        let (g, mut hh, mut tang);
        if mode == Mode::Conditional {
            let dens = c * iu * iv;
            let spectral = tiny / x / y;
            let xu = if mj.to_f64().abs() < 0.25 {
                ea * x - fb * y + mj * 0.5
            } else {
                ea * x - fb * ym - eb * 0.5 + a2d
            };
            let yv = if mi.to_f64().abs() < 0.25 {
                eb * y - fa * x + mi * 0.5
            } else {
                eb * y - fa * xm - ea * 0.5 - a2d
            };
            let mut uv = dens * iu * (-sa * fa * fb + spectral / x * xu);
            let mut vv = dens * iv * (-sb * fa * fb + spectral / y * yv);
            if d.abs() < 0.125 {
                let fd = if d >= 0. {
                    pa * (-d.exp_m1())
                } else {
                    pb * (-d).exp_m1()
                }; // φ(a)−φ(b)
                let density_diff = cv * (abdiff * iu + sb * di)
                    + dens
                        * ((fa * fd - pa * abdiff) * (ku + kv) * (-alpha)
                            + spectral * (-dk + w(alpha) * (zw * 2. * ku + a * dk)));
                if !uv.is_zero()
                    && !vv.is_zero()
                    && (density_diff.is_zero() || density_diff.exp2 + 4 < uv.exp2.max(vv.exp2))
                {
                    if uv.exp2 > vv.exp2 {
                        uv = vv + density_diff;
                    } else {
                        vv = uv - density_diff;
                    }
                }
            }
            let l1 = -sa * iu;
            let l2 = fb * iv;
            let nearby = (u - v).abs() < 0.25 * u.min(v);
            let lt = if nearby { mass * iu + fb * di } else { l1 + l2 };
            let scale = w(alpha) * (j * 2. + w(t) - a * gi);
            let ct =
                |l: W, delta: W, du: f64| itheta * (gi * l + scale * delta - fa * (2. * du) * iu);
            g = [hu, cv, rawht];
            hh = [
                fx * iu
                    * iu
                    * (fa * sa * (one + sa)
                        + pa * alpha / x / x * (sa * (3. * xm) - ea * 1.5 - a2d)),
                uv,
                ct(l1, -ku, 1.),
                vv,
                ct(l2, kv, 0.),
                itheta * (gi * (gtheta + kw * (a * b - w(2.))) + zw * 2. - j * kw * b * 2.),
            ];
            // On u and v moving together the angular derivative is K_v−K_u,
            // not two separately rounded enormous scores. Center f=C/u
            // about independence when both Gaussian upper tails are small.
            let tails = sa * iu + sb * iv;
            let dt2 = if mass.to_f64() > 0.5 {
                tails * (tails - iv * 2.) + sa * iu * iu + sb * iv * iv
            } else {
                lt * lt - mass * iu * iu - fb * di * (iu + iv)
            };
            let pair = |base: W, l: W, e: W, e2: W| {
                fx * (fa * (base - tiny * dk * e)
                    + pa * alpha * (e2 + lt * e + l * dk - a * alpha * dk * e))
            };
            tang = [
                fx * (fa * lt + pa * alpha * dk),
                pair(dt2, lt, dk, dkk),
                pair(sa * iu * (tails - di), l1, -ku, ku * ku * xm),
                pair(-l2 * tails, l2, kv, -kv * kv * ym),
                ct(lt, dk, 1.),
            ];
        } else {
            let mut cu = if upper { sa + fa * loss(gx) } else { h };
            let mut c_v = if upper { sb + fb * loss(gy) } else { f };
            let angle_diff = if d >= 0. {
                fx * (abdiff + fb * loss(w(dx)))
            } else {
                fy * (abdiff - fa * loss(w(-dx)))
            };
            if d.abs() < 0.125 {
                let delta = if upper { -angle_diff } else { angle_diff };
                if cu.exp2 > c_v.exp2 {
                    cu = c_v + delta;
                } else {
                    c_v = cu - delta;
                }
            }
            let (mut ut, mut vt) = (rawht, rawkt);
            let opposite = gtheta * angle_diff + c * j * kw * (zw * 2. * ku + a * dk);
            if !ut.is_zero()
                && !vt.is_zero()
                && (opposite.is_zero() || opposite.exp2 + 4 < ut.exp2.max(vt.exp2))
            {
                if ut.exp2 > vt.exp2 {
                    ut = vt + opposite;
                } else {
                    vt = ut - opposite;
                }
            }
            let sg = if upper { -1. } else { 1. };
            g = [cu, c_v, c * gtheta];
            hh = [
                hu,
                cv,
                ut * sg,
                gv,
                vt * sg,
                c * gtheta * (gtheta + kw * (a * b - w(2.))),
            ];
            let pair = |weighted: W, e: W, delta: W| {
                c * (mass * weighted - fa * fb * (-di) * e - tiny * dk * delta)
            };
            let gu = fa * iu * iu;
            let g_v = fb * iv * iv;
            let ct = c * (gtheta * (mass * iu + ku * xm + fb * di) - kw * j * a * dk);
            tang = [
                cu + c_v,
                pair(gu + g_v, -di, dk),
                pair(gu, iu, -ku),
                pair(g_v, -iv, kv),
                ct * sg,
            ];
        }
        if (u - v).abs() > 0.125 * u.min(v) {
            // Far from the diagonal the original marginal directions are
            // better conditioned than a difference of disparate inverse margins.
            tang = [
                g[0] + g[1],
                hh[0] + hh[1] * 2. + hh[3],
                hh[0] + hh[1],
                hh[1] + hh[3],
                hh[2] + hh[4],
            ];
        }
        if mode == Mode::Conditional && !hh[1].is_zero() {
            // Correlate the raw normals with a small tangent–margin curvature.
            // This also preserves the independently computed Huv−Hvv when a
            // second seed moves the margins in opposite directions.
            if tang[2].is_zero() || tang[2].exp2 + 6 < hh[1].exp2 {
                hh[0] = tang[2] - hh[1];
            }
            if tang[3].is_zero() || tang[3].exp2 + 6 < hh[1].exp2 {
                hh[3] = tang[3] - hh[1];
            }
        }
        Family::HuslerReiss(mass).lift(args, value, mode, g, hh, tang)
    }
}

impl<T: Real> HuslerReissCopula<T> {
    /// Joint CDF; finite out-of-range margins retain the closed projection.
    pub fn cdf(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Joint, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    /// Checked closed margins. A moving constrained endpoint is not assigned a
    /// two-sided jet, except where an exact marginal reduction applies.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Joint, true))
    }
    /// P(V≤v | U=u). The compatibility method uses the fixed-interior-v
    /// limit at null conditioning endpoints, with v=0,1 evaluated first.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, Mode::Conditional, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(u, v, Mode::Conditional, true))
    }
    /// Joint exceedance for supplied upper marginal probabilities p and q.
    pub fn joint_exceedance(&self, p: T, q: T) -> T {
        self.eval(p, q, Mode::Exceedance, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_joint_exceedance(&self, p: T, q: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| self.eval(p, q, Mode::Exceedance, true))
    }
    pub fn upper_tail_dependence(&self) -> T {
        let t = self.theta;
        let x = t.val();
        if check_param_range(t, 0., f64::INFINITY).is_err() {
            return T::from_f64(f64::NAN);
        }
        if x == 0. || 1. / x > 160. {
            return T::zero();
        }
        let k = 1. / x;
        if T::derivative_order() > 2 {
            return crate::copulas::at_value(
                libm::erfc(k * FRAC_1_SQRT_2),
                (-T::one() / t).norm_cdf() * 2.,
            );
        }
        let j = pdf(k) * 2. / x / x;
        let c = if (0.5..1.).contains(&x) {
            w((-2. * x).mul_add(x, 1.)) / x / x
        } else {
            w(k) * k - w(2.)
        };
        T::lift_jet2_fn(&[t], libm::erfc(k * FRAC_1_SQRT_2), |_| j, |_, _| j * c / x)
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
        let (u, v) = (p.val(), q.val());
        let out = if let Some(v) = boundary(p, q, t, 0., mode, checked)? {
            v
        } else if t.val() == 0. || 1. / t.val() > 160. {
            independent(p, q, mode)
        } else {
            Geometry::new(u, v, t.val(), mode == Mode::Exceedance).eval([p, q, t], mode)
        };
        if checked && !out.all_lanes_finite() {
            Err(MathError::NonFiniteEvaluation)
        } else {
            Ok(out)
        }
    }
}
