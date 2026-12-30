//! Two-name count probabilities and conditional-linear rank cash from disjoint copula rectangles.
use super::{
    BespokeCopulaError as E, FactorCopulaFamily, expm1_over_x_ad, inv_student_t_cdf_exact,
    resolve_loadings, student_t_cdf_exact, student_t_pdf_f64,
};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::{FRAC_PI_2, PI};

#[derive(Copy, Clone)]
enum Pair<T> {
    Student { nu: f64, rho: T },
    Clayton(T),
}

impl<T: Real> Pair<T> {
    fn new(model: &FactorCopulaFamily<T>) -> Result<Self, E> {
        Ok(match model {
            FactorCopulaFamily::StudentT {
                loadings,
                df_market,
            } if df_market.is_finite() && *df_market > 2. => {
                let b = resolve_loadings(loadings, 2)?;
                Self::Student {
                    nu: *df_market,
                    rho: b[0] * b[1],
                }
            }
            FactorCopulaFamily::Clayton { theta }
                if theta.all_lanes_finite() && theta.val() >= 0. =>
            {
                Self::Clayton(*theta)
            }
            _ => {
                return Err(E::InvalidInput(
                    "expected a valid two-name Student-t or Clayton copula",
                ));
            }
        })
    }

    // P(l < U <= h, V <= v), or V > v for an upper strip. Constant corners
    // need no inverse CDF. A zero-width *moving* strip still carries risk.
    fn strip(&self, l: T, h: T, v: T, upper: bool) -> Result<T, E> {
        if h.same_value_and_risk(&l) {
            return Ok(T::zero());
        }
        if v.val() == 0. || v.val() == 1. {
            return Ok(if upper == (v.val() == 0.) {
                h - l
            } else {
                T::zero()
            });
        }
        let p = match *self {
            Self::Student { nu, rho } => {
                let y = inv_student_t_cdf_exact(v, nu)?;
                student_strip(
                    l,
                    h,
                    if upper { -y } else { y },
                    if upper { -rho } else { rho },
                    nu,
                )?
            }
            Self::Clayton(t) => clay_strip(l, h, v, t, upper),
        };
        if !p.all_lanes_finite() || p.val() < 0. {
            Err(E::SolverFailed(
                "non-finite or negative pair rectangle".into(),
            ))
        } else {
            Ok(p)
        }
    }
}

fn log1p_over_x<T: Real>(x: T) -> T {
    if x.val().abs() < 1e-4 {
        T::one()
            + x * (T::from_f64(-0.5)
                + x * (T::from_f64(1. / 3.) + x * (T::from_f64(-0.25) + x * 0.2)))
    } else {
        x.ln_1p() / x
    }
}
// Factor out the smallest marginal in (sum q_i^-theta - n + 1)^(-1/theta).
// The two expm1/log1p ratios retain the independence limit and both derivatives.
pub(super) fn clayton_joint<T: Real>(probs: &[T], survival: &[T], theta: T) -> Result<(T, T), E> {
    if !theta.all_lanes_finite() || theta.val() < 0.0 {
        return Err(E::InvalidInput("invalid Clayton parameter"));
    }
    if probs.len() == 1 {
        return Ok((probs[0], survival[0]));
    }
    if probs.iter().any(|q| q.val() == 0.0) {
        return Ok((T::zero(), T::one()));
    }
    let logs: Vec<_> = probs
        .iter()
        .zip(survival)
        .map(|(&p, &s)| if p.val() < 0.5 { p.ln() } else { (-s).ln_1p() })
        .collect();
    let (i, &min) = logs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.val().total_cmp(&b.1.val()))
        .unwrap();
    let mut w = T::zero();
    for (j, &l) in logs.iter().enumerate() {
        if j != i {
            w -= (theta * (min - l)).exp() * l * expm1_over_x_ad(theta * l);
        }
    }
    let log_p = min - w * log1p_over_x(theta * w);
    Ok((log_p.exp(), -log_p.exp_m1()))
}

fn softplus<T: Real>(x: T) -> T {
    if x.val() > 0. {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

// A=log(C(u,v)/u); z=log(u^theta (v^-theta-1)) when needed for
// log-sum-exp in the near-comonotone limit. At theta=0 the removable
// singularity is evaluated in T, retaining both right derivatives.
fn clay_node<T: Real>(u: T, v: T, t: T) -> (T, T) {
    let a = -v.ln();
    let ta = t * a;
    if ta.val() <= 0.5 {
        let w = (t * u.ln()).exp() * a * expm1_over_x_ad(ta);
        let z = if (t * w).val() > 0. {
            (t * w).ln()
        } else {
            T::from_f64(f64::NEG_INFINITY)
        };
        (-w * log1p_over_x(t * w), z)
    } else {
        let z = t * (u.ln() - v.ln()) + (-(-ta).exp_m1()).ln();
        (-softplus(z) / t, z)
    }
}

// 1 - [1 - b(1-exp(-t*width))]^(1/t), where b or 1-b
// is C(u,v)^t/u^t. Never subtract rounded endpoint CDFs.
fn drop_ratio<T: Real>(a: T, z: T, width: T, t: T, complement: bool) -> T {
    let b = if complement {
        -(t * a).exp_m1()
    } else {
        (t * a).exp()
    };
    let k = width * expm1_over_x_ad(-t * width);
    let g = t * (b * k);
    let log_ratio = if g.val() < 0.8 {
        -b * k * log1p_over_x(-g)
    } else {
        let (lb, lc) = if complement {
            (-softplus(-z), t * a)
        } else {
            (t * a, -softplus(-z))
        };
        let d = lb - t * width;
        (if lc.val() < d.val() {
            d + (lc - d).exp().ln_1p()
        } else {
            lc + (d - lc).exp().ln_1p()
        }) / t
    };
    -log_ratio.exp_m1()
}
fn clay_strip<T: Real>(l: T, h: T, v: T, t: T, upper: bool) -> T {
    let (ah, zh) = clay_node(h, v, t);
    if l.val() == 0. {
        return h * if upper { -ah.exp_m1() } else { ah.exp() };
    }
    let width = if l.val() > 0.5 * h.val() {
        ((h - l) / l).ln_1p()
    } else {
        h.ln() - l.ln()
    };
    let (al, zl) = clay_node(l, v, t);
    if upper {
        (h - l) * (-ah.exp_m1()) + l * al.exp() * drop_ratio(ah, zh, width, t, true)
    } else {
        h * ah.exp() * drop_ratio(al, zl, width, t, false)
    }
}

fn gauss<T: Real>(lo: T, hi: T, n: usize, f: &impl Fn(T) -> T) -> T {
    let h = (hi - lo) * 0.5;
    let rule = gauss_legendre(n);
    let mut s = T::zero();
    for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
        s += f(lo + h * (x + 1.)) * w;
    }
    s * h
}
fn panel<T: Real>(
    lo: T,
    hi: T,
    f: &impl Fn(T) -> T,
    rel: f64,
    abs: f64,
    depth: usize,
) -> Result<T, E> {
    let a = gauss(lo, hi, 16, f);
    let b = gauss(lo, hi, 32, f);
    let tol = abs.max(rel * b.val().abs());
    if (b.val() - a.val()).abs() <= tol {
        return Ok(b);
    }
    if depth == 0 || !b.all_lanes_finite() {
        return Err(E::SolverFailed(
            "Student-t rectangle quadrature did not converge".into(),
        ));
    }
    let m = lo + (hi - lo) * 0.5;
    Ok(panel(lo, m, f, rel, tol * 0.5, depth - 1)? + panel(m, hi, f, rel, tol * 0.5, depth - 1)?)
}
fn angle<T: Real>(p: T, nu: f64) -> Result<T, E> {
    if p.val() == 0. {
        return Ok(T::zero());
    }
    let x = inv_student_t_cdf_exact(p, nu)? / nu.sqrt();
    Ok(if x.val() < -1. {
        (-T::one() / x).atan()
    } else {
        T::from_f64(FRAC_PI_2) + x.atan()
    })
}

// Reflect into the lower half of U; no pi-small subtraction at a tiny tail.
// x=-sqrt(nu)*cot(u) gives a smooth bounded integrand even at probability zero.
fn student_strip<T: Real>(l: T, h: T, y: T, rho: T, nu: f64) -> Result<T, E> {
    if l.val() >= 0.5 {
        return student_lower(T::one() - h, T::one() - l, y, -rho, nu);
    }
    if h.val() > 0.5 {
        let mid = T::from_f64(0.5);
        return Ok(
            student_lower(l, mid, y, rho, nu)? + student_lower(T::one() - h, mid, y, -rho, nu)?
        );
    }
    student_lower(l, h, y, rho, nu)
}

fn student_lower<T: Real>(l: T, h: T, y: T, rho: T, nu: f64) -> Result<T, E> {
    let lo = angle(l, nu)?;
    let hi = angle(h, nu)?;
    let a = y / nu.sqrt();
    let scale = T::from_f64((nu + 1.).sqrt()) / ((T::one() - rho) * (T::one() + rho)).sqrt();
    let norm = nu.sqrt() * student_t_pdf_f64(0., nu);
    let cond = |u: T| student_t_cdf_exact(scale * (a * u.sin() + rho * u.cos()), nu + 1.);
    // If the span is narrower than the angular resolving scale, integrate in
    // marginal probability instead: even adjacent representable p's have cash.
    let angular_scale = (scale.val() * a.val().hypot(rho.val())).max(nu.sqrt());
    if l.val() > 0. && (h - l).val() < 1e-5 * l.val() && (hi - lo).val() * angular_scale < 0.01 {
        let mut sum = T::zero();
        let rule = gauss_legendre(16);
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            sum += cond(angle(l + (h - l) * ((x + 1.) * 0.5), nu)?) * (0.5 * w);
        }
        return Ok((h - l) * sum);
    }
    let f = |u: T| {
        let log_sin = if u.val() > 1. {
            let d = (T::from_f64(FRAC_PI_2) - u) * 0.5;
            let s = d.sin();
            (-(s * s) * 2.).ln_1p()
        } else {
            u.sin().ln()
        };
        cond(u) * (log_sin * (nu - 1.)).exp() * norm
    };
    let mut cuts = vec![lo];
    let mut cut = |x: f64| {
        if x > lo.val() && x < hi.val() {
            cuts.push(T::from_f64(x))
        }
    };
    let zero = (-rho.val()).atan2(a.val()).rem_euclid(PI);
    let amp = scale.val() * a.val().hypot(rho.val());
    if !amp.is_finite() {
        return Err(E::SolverFailed("unresolved Student-t angular scale".into()));
    }
    if amp > 0. {
        for z in [zero - PI, zero] {
            cut(z);
            let mut d = 1. / amp;
            while d < 2. * PI {
                cut(z - d);
                cut(z + d);
                d *= 4.;
            }
        }
    }
    for k in [0.5, 2., 6., 12., 24.] {
        cut(FRAC_PI_2 - k / nu.sqrt());
    }
    cuts.push(hi);
    cuts.sort_by(|a, b| a.val().total_cmp(&b.val()));
    cuts.dedup_by(|a, b| a.val() == b.val());
    // Near a singular correlation the conditional transition may span only
    // a few ulps of its abscissa. Respect that roundoff floor, not an
    // absolute cutoff on the probability being integrated.
    let rel = 4e-11 + (4. * f64::EPSILON * scale.val()).min(2e-7);
    let mut total = T::zero();
    for pair in cuts.windows(2) {
        let (l, r) = (pair[0], pair[1]);
        total += if l.val() == 0. {
            panel(
                T::zero(),
                T::one(),
                &|u: T| {
                    let s = u * u;
                    f(r * s * s) * r * 4. * s * u
                },
                rel,
                0.,
                14,
            )?
        } else if r.val() > 4. * l.val() {
            panel(
                l.ln(),
                r.ln(),
                &|x: T| {
                    let u = x.exp();
                    u * f(u)
                },
                rel,
                0.,
                14,
            )?
        } else {
            panel(l, r, &f, rel, 0., 14)?
        };
    }
    Ok(total)
}

fn valid<T: Real>(qs: &[T]) -> bool {
    qs.len() == 2
        && qs.iter().all(|q| {
            q.all_lanes_finite()
                && (0.0..=1.).contains(&q.val())
                && (q.val() != 0. && q.val() != 1. || !q.has_nonzero_derivative_lanes())
        })
}

/// Disjoint cells, computing the two mixed quadrants and the upper joint
/// directly rather than subtracting nearly equal cumulative probabilities.
pub(super) fn masses<T: Real>(qs: &[T], copula: &FactorCopulaFamily<T>) -> Result<[T; 3], E> {
    if !valid(qs) {
        return Err(E::InvalidInput("invalid pair default probabilities"));
    }
    let model = Pair::new(copula)?;
    let (a, b) = if qs[0].val() < qs[1].val() {
        (qs[0], qs[1])
    } else {
        (qs[1], qs[0])
    };
    let z = T::zero();
    let o = T::one();
    let m2 = model.strip(z, a, b, false)?;
    let m0 = model.strip(b, o, a, true)?;
    // P(only the more likely name) = b-a + P(only the less likely name).
    let m1 = (b - a) + model.strip(z, a, b, true)? * 2.;
    if ((m0 + m1 + m2).val() - 1.).abs() > 5e-10 {
        return Err(E::SolverFailed(
            "two-name probability mass did not normalize".into(),
        ));
    }
    Ok([m0, m1, m2])
}

pub(super) fn conditional_linear_loss<T: Real>(
    before: &[T],
    after: &[T],
    copula: &FactorCopulaFamily<T>,
    rank: usize,
    lgd: &[T],
) -> Result<T, E> {
    if !valid(before)
        || !valid(after)
        || !(1..=2).contains(&rank)
        || lgd.len() != 2
        || lgd.iter().any(|x| !x.all_lanes_finite() || x.val() < 0.)
        || (0..2).any(|i| after[i].val() < before[i].val())
    {
        return Err(E::InvalidInput("invalid two-name rank interval"));
    }
    let model = Pair::new(copula)?;
    let mut val = T::zero();
    for i in 0..2 {
        let strip = |v| model.strip(before[i], after[i], v, rank == 1);
        val += lgd[i] * (strip(before[1 - i])? * 0.5 + strip(after[1 - i])? * 0.5);
    }
    Ok(val)
}
