//! Condition on the second Gaussian shock. Integration boundaries include the
//! zero and wing contours of the *conditional* option, even near rank loss.
use super::{TwoAssetError as Error, TwoAssetIntegration, check, line::cuts};
use ql_ad::Real;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};

pub(super) fn conditional<T: Real>(
    a: [T; 2],
    s: [T; 2],
    [level, c]: [T; 2],
    [mean, gap]: [T; 2],
    r: T,
    call: bool,
    cfg: TwoAssetIntegration,
) -> Result<[T; 3], Error> {
    let small = s.iter().all(|v| v.val().abs() <= super::tiny::MAX_LOAD);
    let p = check(r * s[0])?;
    let q = s[1];
    let sd = check(s[0] * ((T::one() - r) * (T::one() + r)).sqrt())?;
    if sd.val() <= 0. {
        return Err(Error::Numerical);
    }
    let sign = if a[0].val() > 0. { 1. } else { -1. };
    let cond_call = call == (sign > 0.);
    // The expected absolute exponential terms have Gaussian tail densities
    // centered at p and q. Cover these tails, not merely the probability tail.
    let scale = [
        a[0].val().abs(),
        a[1].val().abs(),
        c.val().abs(),
        level.val().abs(),
        1.,
    ]
    .into_iter()
    .fold(1., f64::max);
    let cover = (2. * (scale.ln() - cfg.abs_tolerance.ln() + 32f64.ln()).max(0.))
        .sqrt()
        .max(8.);
    let cover = if small { 96. } else { cover };
    let lo = check(0f64.min(p.val()).min(q.val()) - cover)?;
    let hi = check(0f64.max(p.val()).max(q.val()) + cover)?;
    let mut nodes = vec![lo, hi, 0., p.val(), q.val()];
    let av = a.map(Real::val);
    let pq = [p.val(), q.val()];
    // Near rank loss the conditional digital step can be far narrower
    // than its motion under a bump. Integrate over the *orthogonal* small
    // shock instead when the common loading is monotone throughout the
    // represented Gaussian range. The exact moving-front moments then have
    // well-conditioned second derivatives, not two divergent cancelling lobes.
    let ap = av[0] * p.val();
    let bq = av[1] * q.val();
    let monotone = ap == 0.
        || bq == 0.
        || ap.signum() == bq.signum()
        || ((ap.abs().ln() - bq.abs().ln()) - 0.5 * (s[0].val().powi(2) - q.val().powi(2))).abs()
            > (sd.val() + (p.val() - q.val()).abs()) * (cover + 1.);
    let mut orthogonal = small && monotone && av[0].abs() * sd.val() < 0.01 * (ap + bq).abs();
    if small
        && !monotone
        && av[0].abs() * sd.val()
            < 0.005 * (av[0] * (p.val() * p.val()) + av[1] * (q.val() * q.val())).abs()
    {
        // In a quadratic-dominated near-rank loss the common factor may have
        // two roots. Changing the orthogonal shock shifts the entire residual
        // monotonically. Reverse the conditioning only if the two regions
        // persist even at both ends, avoiding differentiation through a fold.
        let topology = |v: f64| -> Result<_, Error> {
            let e = sd.val() * (v - 0.5 * sd.val());
            let (roots, positive, tangent) = super::tiny::cuts(
                [av[0] * e.exp(), av[1]],
                pq,
                gap.val() + av[0] * e.exp_m1(),
                0.,
                cover,
            )?;
            Ok((roots.len(), positive, tangent))
        };
        let left = topology(-cover)?;
        let right = topology(cover)?;
        orthogonal = left.0 == 2 && !left.2 && left == right;
    }
    // d2(z) = b means first_conditional_mean * exp(-b*sd - sd²/2)
    // + second(z) + cash - strike = 0. Bracketing these soft digital steps
    // prevents two agreeing low-order estimates from missing a narrow feature.
    for b in [-12.0_f64, -7., -2., 0., 2., 7., 12.] {
        if orthogonal || (!small && b.abs() == 12.) {
            continue;
        }
        let tilt = -b * sd.val() - 0.5 * sd.val() * sd.val();
        if small {
            nodes.extend(super::tiny::cuts(av, pq, gap.val(), tilt, cover + 1.)?.0);
        } else {
            nodes.extend(cuts(av, pq, tilt, c.val())?.roots);
        }
    }
    if small {
        nodes.extend([-38., -28., -18., -10., -6., -3., 3., 6., 10., 18., 28., 38.]);
    } else {
        nodes.extend(cuts([0., av[1]], pq, 0., c.val())?.roots);
    }
    let centered = small.then(|| super::tiny::Center::new(a, [p, q]));
    nodes.retain(|z| *z >= lo && *z <= hi);
    nodes.sort_by(f64::total_cmp);
    nodes.dedup();
    let eval = |z: f64| -> Result<[T; 3], Error> {
        let z = T::from_f64(z);
        if orthogonal {
            let e = sd * (z - sd * 0.5);
            let d = a[0] * e.exp_m1();
            let v = super::tiny::moments(
                [a[0] * e.exp(), a[1]],
                [p, q],
                mean + d,
                gap + d,
                call,
                false,
            )?;
            let phi = z.norm_pdf();
            return Ok([check(v[0] * phi)?, check(v[1] * phi)?, check(v[2] * phi)?]);
        }
        let f = check((a[0] * sign) * (p * (z - p * 0.5)).exp())?;
        if let Some(c) = &centered {
            let d = c.value(z, gap);
            let coef = f * sign;
            let value = super::one_black(coef, coef - d, d, c.value(z, mean), sd, call)?;
            let phi = z.norm_pdf();
            return Ok([
                check(value[0] * phi)?,
                check(value[1] * phi)?,
                check(value[2] * phi)?,
            ]);
        }
        let second = (q * (z - q * 0.5)).exp();
        let k = check(-second.mul_add(a[1], c) * sign)?;
        let (value, prob, tilted) = if k.val() <= 0. {
            if cond_call {
                (f - k, T::one(), T::one())
            } else {
                (T::zero(), T::zero(), T::zero())
            }
        } else {
            if f.val() <= 0. {
                return Err(Error::Numerical);
            }
            let log = if (f.val() - k.val()).abs() < 0.25 * k.val() {
                ((f - k) / k).ln_1p()
            } else {
                f.ln() - k.ln()
            };
            let d2 = log / sd - sd * 0.5;
            let value = crate::black76_undiscounted(f, k, sd, T::one(), cond_call);
            let sgn = if cond_call { 1. } else { -1. };
            (value, (d2 * sgn).norm_cdf(), ((d2 + sd) * sgn).norm_cdf())
        };
        let phi = z.norm_pdf();
        let asset = (f * sign).mul_add(tilted, second.mul_add(a[1], level) * prob);
        Ok([check(value * phi)?, check(prob * phi)?, check(asset * phi)?])
    };
    let coarse = gauss_legendre(8);
    let fine = gauss_legendre(16);
    let quad = |l: f64, h: f64, g: &GaussLegendreRule| -> Result<[T; 3], Error> {
        let half = (h - l) * 0.5;
        let mid = l + half;
        let mut y = [T::zero(); 3];
        for (&z, &w) in g.nodes().iter().zip(g.weights()) {
            let q = eval(z.mul_add(half, mid))?;
            for i in 0..3 {
                y[i] += q[i] * w;
            }
        }
        Ok([
            check(y[0] * half)?,
            check(y[1] * half)?,
            check(y[2] * half)?,
        ])
    };
    let mut remain = cfg.max_evaluations;
    let mut total = [T::zero(); 3];
    // Rare tiny-payoff books need a scale from the payoff itself, rather
    // than an absolute rate floor. Allocate a *global* budget so roundoff
    // deep in an immaterial wing cannot exhaust all refinement.
    let mut scale = [0.; 3];
    let mut cells = Vec::with_capacity(nodes.len() - 1);
    for w in nodes.windows(2) {
        remain = remain.checked_sub(16).ok_or(Error::NoConvergence)?;
        let b = quad(w[0], w[1], &fine)?;
        for j in 0..3 {
            scale[j] += b[j].val().abs();
        }
        cells.push((w[0], w[1], b));
    }
    let tol = scale.map(|s| {
        (if small {
            cfg.abs_tolerance.min(1e-11 * s)
        } else {
            cfg.abs_tolerance
        }) * 0.5
            / (cells.len() as f64)
    });
    for (l, h, b) in cells {
        let mut work = vec![(l, h, b, tol)];
        while let Some((l, h, b, tol)) = work.pop() {
            remain = remain.checked_sub(8).ok_or(Error::NoConvergence)?;
            let a = quad(l, h, &coarse)?;
            if (0..3).all(|i| {
                (b[i].val() - a[i].val()).abs()
                    <= tol[i] + cfg.rel_tolerance * b[i].val().abs() + f64::from_bits(32)
            }) {
                for i in 0..3 {
                    total[i] += b[i];
                }
            } else {
                let m = l + (h - l) * 0.5;
                if m == l || m == h {
                    return Err(Error::NoConvergence);
                }
                remain = remain.checked_sub(32).ok_or(Error::NoConvergence)?;
                let t = tol.map(|x| 0.5 * x);
                work.push((m, h, quad(m, h, &fine)?, t));
                work.push((l, m, quad(l, m, &fine)?, t));
            }
        }
    }
    Ok(total)
}
