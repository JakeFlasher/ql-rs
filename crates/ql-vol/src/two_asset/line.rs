//! Exercise intervals of a signed sum of two exponential Gaussian martingales.
use super::{TwoAssetError as Error, atom, check};
use ql_ad::{Real, try_ift_lift_1d};
use ql_math::brent_solve;

pub(super) struct Cuts {
    pub roots: Vec<f64>,
    pub first_positive: bool,
    pub atom: bool,
    pub tangent: bool,
}
/// Solve sign(a exp(pz−p²/2 + tilt) + b exp(qz−q²/2) + c) on the whole line.
/// Factoring out the smallest exponential leaves a constant plus two increasing
/// exponentials. Their derivative changes sign at most once.
pub(super) fn cuts(a: [f64; 2], p: [f64; 2], tilt: f64, c: f64) -> Result<Cuts, Error> {
    let mut t: Vec<(f64, f64)> = Vec::with_capacity(3);
    for (i, (s, coef)) in [
        (p[0], a[0] * (-0.5 * p[0] * p[0] + tilt).exp()),
        (p[1], a[1] * (-0.5 * p[1] * p[1]).exp()),
        (0., c),
    ]
    .into_iter()
    .enumerate()
    {
        if i < 2 && a[i] != 0. && coef == 0. {
            return Err(Error::Numerical);
        }
        if !s.is_finite() || !coef.is_finite() {
            return Err(Error::Numerical);
        }
        if coef != 0. {
            if let Some(w) = t.iter_mut().find(|w| w.0 == s) {
                w.1 += coef;
            } else {
                t.push((s, coef));
            }
        }
    }
    t.retain(|w| w.1 != 0.);
    t.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = Cuts {
        roots: Vec::new(),
        first_positive: t.first().is_some_and(|w| w.1 > 0.),
        atom: t.is_empty(),
        tangent: false,
    };
    if t.len() < 2 {
        return Ok(out);
    }
    let mut logs = [0.; 3];
    for (i, w) in t.iter().enumerate() {
        logs[i] = w.1.abs().ln();
    }
    if t.len() == 2 {
        if t[0].1.signum() != t[1].1.signum() {
            out.roots
                .push(check((logs[0] - logs[1]) / (t[1].0 - t[0].0))?);
        }
        return Ok(out);
    }
    let (p, q) = (t[1].0 - t[0].0, t[2].0 - t[0].0);
    let opposed = t[1].1.signum() != t[2].1.signum();
    let center = if opposed {
        check(((logs[1] - logs[2]) + (p.ln() - q.ln())) / (q - p))?
    } else {
        0.
    };
    let value = |z: f64| {
        let x = [logs[0], p.mul_add(z, logs[1]), q.mul_add(z, logs[2])];
        let top = x[0].max(x[1]).max(x[2]);
        (x[0] - top).exp() * t[0].1.signum()
            + (x[1] - top).exp() * t[1].1.signum()
            + (x[2] - top).exp() * t[2].1.signum()
    };
    let yc = check(value(center))?;
    if yc == 0. {
        if opposed {
            out.tangent = true;
        } else {
            out.roots.push(center);
        }
        return Ok(out);
    }
    for (dir, sign) in [(-1.0_f64, t[0].1.signum()), (1., t[2].1.signum())] {
        if sign == yc.signum() {
            continue;
        }
        let mut width = (center.abs() * f64::EPSILON).max(1.);
        loop {
            let edge = check(dir.mul_add(width, center))?;
            let y = check(value(edge))?;
            if y == 0. {
                out.roots.push(edge);
                break;
            }
            if y.signum() != yc.signum() {
                let r = brent_solve(
                    value,
                    edge.min(center),
                    edge.max(center),
                    4. * f64::EPSILON,
                    128,
                )
                .map_err(|_| Error::NoConvergence)?;
                out.roots.push(r);
                break;
            }
            width = check(width * 2.)?;
        }
    }
    Ok(out)
}

pub(super) fn mass<T: Real>(lo: Option<T>, hi: Option<T>, shift: T) -> T {
    match (lo, hi) {
        (None, None) => T::one(),
        (None, Some(b)) => (b - shift).norm_cdf(),
        (Some(a), None) => (shift - a).norm_cdf(),
        (Some(a), Some(b)) if a.val() > shift.val() => {
            (shift - a).norm_cdf() - (shift - b).norm_cdf()
        }
        (Some(a), Some(b)) => (b - shift).norm_cdf() - (a - shift).norm_cdf(),
    }
}
pub(super) fn moments<T: Real>(
    a: [T; 2],
    p: [T; 2],
    [level, c]: [T; 2],
    call: bool,
    at: bool,
    [mean, gap]: [T; 2],
) -> Result<[T; 3], Error> {
    let cuts = cuts(a.map(Real::val), p.map(Real::val), 0., c.val())?;
    let active = p
        .iter()
        .chain(&a)
        .chain([&c])
        .any(|v| v.has_nonzero_derivative_lanes());
    if cuts.atom {
        let stochastic_risk = (p[0] - p[1]).has_nonzero_derivative_lanes()
            || (a[0] + a[1]).has_nonzero_derivative_lanes();
        return atom(mean, gap, call, at, stochastic_risk);
    }
    if cuts.tangent && active {
        return Err(Error::UndefinedRisk);
    }
    if cuts.roots.is_empty() {
        return Ok(if cuts.first_positive == call {
            [if call { gap } else { -gap }, T::one(), mean]
        } else {
            [T::zero(); 3]
        });
    }
    let mut pos = cuts.first_positive;
    let mut low = None;
    let mut result = [T::zero(); 3];
    let xs = |z: T| {
        [
            a[0] * (p[0] * (z - p[0] * 0.5)).exp(),
            a[1] * (p[1] * (z - p[1] * 0.5)).exp(),
        ]
    };
    for r in cuts.roots.into_iter().map(Some).chain([None]) {
        let high = if let Some(r) = r {
            if active {
                let [x, y] = xs(T::from_f64(r));
                let slope = check(p[0].mul_add(x, p[1] * y))?;
                let scale = slope.val().abs();
                if scale == 0. {
                    return Err(Error::UndefinedRisk);
                }
                // At a simple crossing differentiate its position; otherwise
                // digital risk misses the entire moving-boundary contribution.
                let root = try_ift_lift_1d(
                    r,
                    |z| {
                        let [x, y] = xs(z);
                        (x + y + c) / scale
                    },
                    slope / scale,
                    (p[0] * p[0] * x + p[1] * p[1] * y).val() / scale,
                )
                .map_err(|_| Error::UndefinedRisk)?;
                Some(root)
            } else {
                Some(T::from_f64(r))
            }
        } else {
            None
        };
        if pos == call {
            let prob = mass(low, high, T::zero());
            result[1] += prob;
            let m0 = mass(low, high, p[0]);
            let m1 = mass(low, high, p[1]);
            result[0] += a[0].mul_add(m0, a[1].mul_add(m1, c * prob)) * if call { 1. } else { -1. };
            result[2] += a[0].mul_add(m0, a[1].mul_add(m1, level * prob));
        }
        low = high;
        pos = !pos;
    }
    Ok(result)
}
