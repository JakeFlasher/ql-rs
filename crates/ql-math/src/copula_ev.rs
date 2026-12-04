//! Compensated marginal geometry for bivariate extreme-value copulas.
pub(crate) use crate::scaled_math::scaled_ln_1p as wide_log1p;
use crate::{MathError, scaled_math::scaled_ln as dd_log_coeff};
use ql_ad::{Real, ScaledJetCoeff as W};
#[derive(Clone, Copy)]
pub(crate) struct EvMargins {
    pub(crate) u: f64,
    pub(crate) v: f64,
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) dx: f64,
    pub(crate) d: f64,
}
impl EvMargins {
    pub(crate) fn new(p: f64, q: f64, upper: bool) -> Self {
        let (u, v, x, y) = if upper {
            (1. - p, 1. - q, -(-p).ln_1p(), -(-q).ln_1p())
        } else {
            (p, q, -p.ln(), -q.ln())
        };
        let (dx, d) = if (x - y).abs() < 0.5 * y.min(x) {
            // log x−log y may disappear in two separately rounded log marks.
            let gap = if upper { p - q } else { q - p };
            let dx = if gap.abs() < 0.5 * u {
                (gap / u).ln_1p()
            } else if (v / u).is_normal() {
                (v / u).ln()
            } else {
                v.ln() - u.ln()
            };
            (dx, (dx / y).ln_1p())
        } else {
            let r = x / y;
            (
                x - y,
                if r.is_normal() {
                    r.ln()
                } else {
                    x.ln() - y.ln()
                },
            )
        };
        Self { u, v, x, y, dx, d }
    }
}
fn log1pmx(r: f64) -> f64 {
    if r.abs() > 0.01 {
        return r.ln_1p() - r;
    }
    let mut p = -1. / 12.;
    for i in (2..12).rev() {
        p = if i % 2 == 0 { -1. } else { 1. } / i as f64 + r * p;
    }
    r * r * p
}

// x−1 at the stationary point of −u log u.
pub(crate) fn centered_log(z: f64, a: f64) -> f64 {
    if (z - 1.).abs() < 0.06 {
        let ie = 0.36787944117144233;
        -(((a - ie) + 1.2428753672788363e-17) / ie).ln_1p()
    } else {
        z - 1.
    }
}
// First and second common-direction differentials of log(x/y).
pub(crate) fn directional_geometry(
    dx: f64,
    d: f64,
    y: f64,
    xm: f64,
    ym: f64,
    ku: W,
    kv: W,
) -> (W, W) {
    let ratio = dx / y;
    let dklog = if ratio.abs() < 0.125 {
        log1pmx(ratio) - ratio * ym
    } else {
        d - dx
    };
    if dklog.abs() < 0.125 {
        (
            ku * dklog.exp_m1(),
            ku * ku * (W::from_f64(dx) - W::from_f64(ym) * (2. * dklog).exp_m1()),
        )
    } else {
        (kv - ku, ku * ku * xm - kv * kv * ym)
    }
}

pub(crate) fn independent<T: Real>(p: T, q: T, mode: Mode) -> T {
    if mode == Mode::Conditional {
        return q;
    }
    T::lift_jet2_fn(
        &[p, q],
        p.val() * q.val(),
        |i| W::from_f64(if i == 0 { q.val() } else { p.val() }),
        |i, j| W::from_f64(f64::from(i != j)),
    )
}
pub(crate) fn marker<T: Real>(x: T, checked: bool) -> Result<T, MathError> {
    if !x.has_nonzero_derivative_lanes() {
        Ok(T::zero())
    } else if checked {
        Err(MathError::Singular)
    } else {
        Ok((T::one() + (x - x.val())).powf(f64::NAN) - T::one())
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Joint,
    Conditional,
    Exceedance,
}
/// Resolve constrained endpoints and fixed-parameter independence after
/// the caller has checked its model's admissible parameter and margins.
pub(crate) fn boundary<T: Real>(
    p: T,
    q: T,
    t: T,
    independent_theta: f64,
    mode: Mode,
    checked: bool,
) -> Result<Option<T>, MathError> {
    let (u, v) = (p.val(), q.val());
    let (ea, eb) = (u == 0. || u == 1., v == 0. || v == 1.);
    if checked && mode == Mode::Conditional && ea {
        return Err(MathError::NotBracketed);
    }
    let out = if t.val() == independent_theta && !t.has_nonzero_derivative_lanes() {
        independent(p, q, mode)
    } else if ea || eb {
        if mode == Mode::Conditional {
            if eb {
                T::from_f64(v) + marker(q, checked)?
            } else {
                (if t.val() == independent_theta {
                    q + marker(t, checked)?
                } else {
                    T::from_f64(f64::from(u == 0.))
                }) + marker(p, checked)?
            }
        } else {
            for (x, a) in [(p, q), (q, p)] {
                if !x.has_nonzero_derivative_lanes()
                    && (!a.has_nonzero_derivative_lanes() || (a.val() > 0. && a.val() < 1.))
                {
                    if x.val() == 0. {
                        return Ok(Some(T::zero()));
                    }
                    if x.val() == 1. {
                        return Ok(Some(a));
                    }
                }
            }
            let c = if u == 0. || v == 0. {
                T::zero()
            } else if u == 1. {
                q
            } else {
                p
            };
            c + if ea { marker(p, checked)? } else { T::zero() }
                + if eb { marker(q, checked)? } else { T::zero() }
        }
    } else {
        return Ok(None);
    };
    Ok(Some(out))
}

// 1−exp(−x), preserving the scale of vanishing scores.
pub(crate) fn loss(x: W) -> W {
    let y = x.to_f64();
    if y.abs() < 1e-8 {
        x * (1. - 0.5 * y)
    } else if y > 0.69 {
        W::from_f64(1.) - W::from_log_product(1., -y)
    } else {
        W::from_f64(-(-y).exp_m1())
    }
}
pub(crate) fn decay(x: W) -> W {
    let y = x.to_f64();
    if y < 0.125 {
        W::from_f64(1.) - loss(x)
    } else {
        W::from_log_product(1., -y)
    }
}

pub(crate) fn contact_ratio(p: f64, q: f64, upper: bool, d: f64) -> W {
    let u = if upper {
        W::from_f64(1.) - W::from_f64(p)
    } else {
        W::from_f64(p)
    };
    let v = if upper {
        W::from_f64(1.) - W::from_f64(q)
    } else {
        W::from_f64(q)
    };
    let neglog = |s: f64, a: W| {
        if upper && s < 0.125 {
            -wide_log1p(W::from_f64(-s))
        } else {
            -dd_log_coeff(a)
        }
    };
    let y = neglog(q, v);
    if d.abs() < 0.125 {
        let gap = if upper {
            W::from_f64(p) - W::from_f64(q)
        } else {
            W::from_f64(q) - W::from_f64(p)
        };
        let inc = gap / u;
        let dx = if inc.to_f64().abs() < 0.125 {
            wide_log1p(inc)
        } else {
            dd_log_coeff(v / u)
        };
        wide_log1p(dx / y)
    } else {
        dd_log_coeff(neglog(p, u) / y)
    }
}
