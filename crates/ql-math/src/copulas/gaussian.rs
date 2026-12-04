//! Gaussian copula in probability coordinates. Inverting an AD marginal first
//! can overflow even when the pulled-back copula derivative is finite.
use super::{GaussianCopula, clamp_unit, sc_add, sc_exp, sc_mul_f64};
use crate::{
    MathError, distributions::gaussian_copula_primal, inv_norm_cdf_f64, normal_log_cdf,
    normal_mills_ratio,
};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as Coeff};

// Φ(a+h)−Φ(a), in units of φ(a), integrating exp(−ah t−h²t²/2) on [0,1].
// Only used for a small variation of the log density.
fn increment(a: f64, h: f64) -> f64 {
    let (x, y) = (-a * h, -h * h);
    let (mut last, mut cur) = (1., x);
    let mut sum = 1. + 0.5 * x;
    for n in 2..=18 {
        let c = x.mul_add(cur, y * last) / f64::from(n);
        sum += c / f64::from(n + 1);
        last = cur;
        cur = c;
        if last.abs() + cur.abs() < 1e-18 {
            break;
        }
    }
    h * sum
}

// min(u,v)−(1−max(u,v)); near the countermonotone support the inner
// subtraction is exact. Do not compare v with rounded 1−u.
fn support_gap(u: f64, v: f64) -> f64 {
    if u.max(v) < 0.5 {
        (u - 0.5) + (v - 0.5)
    } else {
        u.min(v) - (1. - u.max(v))
    }
}

struct Geometry {
    x: f64,
    y: f64,
    r: f64,
    s: f64,
    z: f64,
    w: f64,
    local: Option<f64>,
}
impl Geometry {
    fn new(u: f64, v: f64, r: f64, gap: f64) -> Self {
        let x = inv_norm_cdf_f64(u);
        let sig = if r >= 0. { 1. } else { -1. };
        let dp = if r >= 0. { v - u } else { gap };
        let y = if dp == 0. {
            sig * x
        } else {
            inv_norm_cdf_f64(v)
        };
        let s = ((1. - r) * (1. + r)).sqrt();
        let local = if r.abs() > 0.5 && (y - sig * x).abs() * (1. + x.abs()) < 0.09 {
            let a = sig * x;
            let v0 = dp / u.min(1. - u) * normal_mills_ratio(x.abs());
            let mut h = v0;
            if v0.abs() * (1. + a.abs()) > 1e-8 {
                for _ in 0..3 {
                    h += (v0 - increment(a, h)) / (-h * (a + 0.5 * h)).exp();
                }
            } else {
                h += 0.5 * a * h * h;
            }
            Some(h)
        } else {
            None
        };
        let (z, w) = if let Some(d) = local {
            (
                ((sig - r).mul_add(x, d)) / s,
                ((sig - r).mul_add(y, -sig * d)) / s,
            )
        } else {
            ((-r).mul_add(x, y) / s, (-r).mul_add(y, x) / s)
        };
        Self {
            x,
            y,
            r,
            s,
            z,
            w,
            local,
        }
    }
}

fn log_pdf(x: f64) -> f64 {
    -0.5 * x * x - 0.918_938_533_204_672_7
}
fn cdf_coeff(x: f64) -> Coeff {
    if x < -35. {
        sc_exp(normal_log_cdf(x))
    } else {
        Coeff::from_f64(x.norm_cdf())
    }
}
fn scaled(log: f64, k: f64) -> Coeff {
    sc_mul_f64(sc_exp(log), k)
}

impl Geometry {
    // Plackett's C_r=φ(x)φ(z)/s and C_u=Φ(z). Hessian of Φ(z)
    // uses z_u=−r/(sφ(x)), z_v=1/(sφ(y)), z_r=−w/s².
    fn jet<T: Real>(&self, inputs: [T; 3], value: f64, conditional: bool) -> T {
        let Self {
            x,
            y,
            r,
            s,
            z,
            w,
            local,
        } = *self;
        let sig = if r >= 0. { 1. } else { -1. };
        let (fx, fy, fz, fw, ls) = (log_pdf(x), log_pdf(y), log_pdf(z), log_pdf(w), s.ln());
        let (u, v) = (inputs[0].val(), inputs[1].val());
        let mut g;
        let mut h;
        let rr = z.mul_add(w, r);
        if conditional {
            let sx_rz = if let Some(d) = local {
                r.mul_add(d, (sig - r) * (sig + 2. * r) * x) / s
            } else {
                (-2. * r).mul_add(r, 1.).mul_add(x, r * y) / s
            };
            g = [
                scaled(fz - ls - fx, -r),
                sc_exp(fz - ls - fy),
                scaled(fz - 2. * ls, -w),
            ];
            h = [
                sc_mul_f64(scaled(fz - 2. * (ls + fx), -r), sx_rz),
                sc_mul_f64(scaled(fz - 2. * ls - fx - fy, r), z),
                scaled(fz - 3. * ls - fx, -(r * z).mul_add(w, 1.)),
                sc_mul_f64(scaled(fz - 2. * (ls + fy), r), w),
                scaled(fz - 3. * ls - fy, rr),
                scaled(fz - 4. * ls, z.mul_add((-w).mul_add(w, 1.), -2. * r * w)),
            ];
        } else {
            let joint = fx + fz - ls;
            g = [cdf_coeff(z), cdf_coeff(w), sc_exp(joint)];
            h = [
                scaled(fz - ls - fx, -r),
                sc_exp(fz - ls - fy),
                scaled(fz - 2. * ls, -w),
                scaled(fw - ls - fy, -r),
                scaled(fw - 2. * ls, -z),
                scaled(joint - 2. * ls, rr),
            ];
        }
        if r == 0. {
            // Do not round-trip the input marginal or erase cross-rho risk.
            if conditional {
                g[1] = Coeff::from_f64(1.);
                h[4] = Coeff::from_f64(x * y);
            } else {
                g[0] = Coeff::from_f64(v);
                g[1] = Coeff::from_f64(u);
                h[1] = Coeff::from_f64(1.);
            }
        }
        let mut args = inputs;
        if let Some(d) = local
            && r.abs() > 0.99
            && z.abs().max(w.abs()) < 4.
        {
            // Local coordinates (t,e)=(u,v−σu). Applying two separately
            // rounded enormous partials to co-moving margins loses tangent
            // risk even at an ordinary quote, not just in a subnormal tail.
            let e = if sig > 0. {
                inputs[1] - inputs[0]
            } else {
                inputs[1] + inputs[0]
            };
            if e.all_lanes_finite() {
                args[1] = e;
                let a = 0.5 * d * (y + sig * x);
                let em = a.exp_m1(); // φ(x)/φ(y)−1
                let l = 1. + em;
                let j = sig.mul_add(em, sig - r);
                if conditional {
                    g[0] = scaled(fz - ls - fx, j);
                    let k = d.mul_add(l * l, ((2. * a).exp_m1() * sig + (sig - r)) * x);
                    h[0] = scaled(fz - 2. * (ls + fx), (-z * j).mul_add(j, s * k));
                    h[1] = scaled(fz - 2. * ls - fx - fy, (-z).mul_add(j, s * sig * y * l));
                    h[2] = scaled(
                        fz - 3. * ls - fx,
                        (z * w).mul_add(j, (sig * r).mul_add(em, sig * r - 1.)),
                    );
                } else {
                    let width = (1. + r) * (y - x) / s;
                    g[0] = if sig < 0. && width.abs() * (1. + w.abs()) < 0.125 {
                        scaled(fw, increment(w, width))
                    } else {
                        sc_add(g[0], sc_mul_f64(g[1], sig))
                    };
                    h[0] = scaled(fz - ls - fx, (-r * em).mul_add(em, 2. * (sig - r) * l));
                    h[1] = scaled(fz - ls - fx, l * (-sig * r).mul_add(em, 1. - sig * r));
                    h[2] = scaled(
                        fz - 2. * ls,
                        -(sig * z).mul_add(em, (1. - sig * r) * (x + sig * y) / s),
                    );
                }
            }
        }
        let [aa, ab, ar, bb, br, rr] = h;
        T::lift_jet2(
            &args,
            value,
            &Jet2Term {
                grad: g,
                hess: [[aa, ab, ar], [ab, bb, br], [ar, br, rr]],
            },
        )
    }
}

// At a boundary we define a primal, not an artificial two-sided transverse
// derivative. Only AD lanes which move the constrained coordinate are marked.
fn marker<T: Real>(x: T, checked: bool) -> Result<T, MathError> {
    if !x.has_nonzero_derivative_lanes() {
        return Ok(T::zero());
    }
    if checked {
        return Err(MathError::Singular);
    }
    Ok((T::one() + (x - x.val())).powf(f64::NAN) - T::one())
}

fn finite<T: Real>(out: T) -> Result<T, MathError> {
    if out.all_lanes_finite() {
        Ok(out)
    } else {
        Err(MathError::NonFiniteEvaluation)
    }
}

impl<T: Real> GaussianCopula<T> {
    /// Joint CDF on closed probability margins. Out-of-range finite arguments
    /// retain the legacy epsilon projection; use `try_cdf` for strict inputs.
    pub fn cdf(&self, u: T, v: T) -> T {
        self.eval(u, v, false, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    /// Checked closed-domain CDF. A boundary-crossing seed or non-finite
    /// forward output lane is rejected. Reverse risk is evaluated on the tape.
    pub fn try_cdf(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| finite(self.eval(u, v, false, true)?))
    }
    /// P(V≤v | U=u). At |ρ|=1 the step is right-continuous. For a null
    /// conditioning endpoint and |ρ|<1 use the fixed-interior-v limit, with
    /// v=0,1 returning v; the checked method rejects such conditioning.
    pub fn conditional_cdf_v_given_u(&self, u: T, v: T) -> T {
        self.eval(u, v, true, false)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    pub fn try_conditional_cdf_v_given_u(&self, u: T, v: T) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| finite(self.eval(u, v, true, true)?))
    }

    fn eval(&self, mut u: T, mut v: T, h: bool, checked: bool) -> Result<T, MathError> {
        let r = self.rho;
        if !u.all_lanes_finite()
            || !v.all_lanes_finite()
            || !r.val().is_finite()
            || (checked && !r.all_lanes_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        if r.val().abs() > 1. {
            return Err(MathError::NotBracketed);
        }
        if !(0. ..=1.).contains(&u.val()) || !(0. ..=1.).contains(&v.val()) {
            if checked {
                return Err(MathError::NotBracketed);
            }
            u = clamp_unit(u);
            v = clamp_unit(v);
        }
        let (a, b, r0) = (u.val(), v.val(), r.val());
        let (ea, eb) = (a == 0. || a == 1., b == 0. || b == 1.);
        let gap = support_gap(a, b);
        if h && ea && checked {
            return Err(MathError::NotBracketed);
        }
        if !h && (ea || eb) {
            let c = if a == 0. || b == 0. {
                T::zero()
            } else if a == 1. {
                v
            } else {
                u
            };
            let ma = if ea { marker(u, checked)? } else { T::zero() };
            let mb = if eb { marker(v, checked)? } else { T::zero() };
            return Ok(c + ma + mb);
        }
        if r0.abs() == 1. {
            let (delta, margin) = if r0 > 0. {
                (b - a, v - u)
            } else {
                (gap, v + u)
            };
            let c = if h {
                T::from_f64(f64::from(delta >= 0.))
            } else if r0 > 0. {
                u.min_val(v)
            } else if gap > 0. {
                if a >= b { (u - 1.) + v } else { (v - 1.) + u }
            } else {
                T::zero()
            };
            let md = if delta == 0. && !(r0 > 0. && u.shares_recorded_node(&v)) {
                marker(margin, checked)?
            } else {
                T::zero()
            };
            return Ok(c + md + marker(r, checked)?);
        }
        if eb {
            return Ok(T::from_f64(b) + marker(v, checked)?);
        }
        if ea {
            let c = if r0 == 0. {
                v + marker(r, checked)?
            } else {
                T::from_f64(f64::from((a == 0.) == (r0 > 0.)))
            };
            return Ok(c + marker(u, checked)?);
        }
        if r0 == 0. && !r.has_nonzero_derivative_lanes() {
            return Ok(if h { v } else { u * v });
        }
        let geo = Geometry::new(a, b, r0, gap);
        let value = if r0 == 0. {
            if h { b } else { a * b }
        } else if h {
            geo.z.norm_cdf()
        } else {
            gaussian_copula_primal([a, b], [geo.x, geo.y], r0, geo.s, [geo.z, geo.w], gap)
        };
        let inputs = [u, v, r];
        let out = if inputs.iter().any(Real::has_nonzero_derivative_lanes) {
            geo.jet(inputs, value, h)
        } else {
            T::from_f64(value)
        };
        Ok(out)
    }
}
