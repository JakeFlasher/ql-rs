//! Condition on the second Gaussian shock. Integration boundaries include the
//! zero and wing contours of the *conditional* option, even near rank loss.
use super::{TwoAssetError as Error, TwoAssetIntegration, check, line::cuts};
use ql_ad::Real;
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};

pub(super) fn conditional<T: Real>(
    mut a: [T; 2],
    mut s: [T; 2],
    [level, c]: [T; 2],
    [mean, gap]: [T; 2],
    r: T,
    call: bool,
    cfg: TwoAssetIntegration,
) -> Result<[T; 3], Error> {
    let small = s.iter().all(|v| v.val().abs() <= super::tiny::MAX_LOAD);

    // The first leg supplies the residual volatility. Conditioning on a
    // nearly deterministic leg avoids an arbitrarily sharp digital step.
    if !small && a[0].val().abs() * s[0].val() < 0.01 * a[1].val().abs() * s[1].val() {
        a.swap(0, 1);
        s.swap(0, 1);
    }
    let p = check(r.val() * s[0].val())?;
    let q = s[1].val();
    let sd = check(s[0].val() * ((1. - r.val()) * (1. + r.val())).sqrt())?;
    if sd <= 0. {
        return Err(Error::Numerical);
    }
    let av = a.map(Real::val);
    let tail = gap.val().abs() > 2. * (av[0].abs() * s[0].val() + av[1].abs() * s[1].val());
    let wide = s[0].val().max(s[1].val()) > 8.;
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
    let cover = if small {
        96.
    } else if tail || wide {
        cover.max(24.)
    } else {
        cover
    };
    let lo = check(0f64.min(p).min(q) - cover)?;
    let hi = check(0f64.max(p).max(q) + cover)?;
    let mut nodes = vec![lo, hi, 0., p, q];
    if p.abs().max(q) > cover {
        for center in [0., p, q] {
            nodes.extend([center - cover, center + cover]);
        }
    }
    let pq = [p, q];
    // Near rank loss the conditional digital step can be far narrower
    // than its motion under a bump. Integrate over the *orthogonal* small
    // shock instead when the common loading is monotone throughout the
    // represented Gaussian range. The exact moving-front moments then have
    // well-conditioned second derivatives, not two divergent cancelling lobes.
    let ap = av[0] * p;
    let bq = av[1] * q;
    let monotone = ap == 0.
        || bq == 0.
        || ap.signum() == bq.signum()
        || ((ap.abs().ln() - bq.abs().ln()) - 0.5 * (s[0].val().powi(2) - q.powi(2))).abs()
            > (sd + (p - q).abs()) * (cover + 1.);
    let mut orthogonal = small && monotone && av[0].abs() * sd < 0.01 * (ap + bq).abs();
    if small && !monotone && av[0].abs() * sd < 0.005 * (av[0] * (p * p) + av[1] * (q * q)).abs() {
        // In a quadratic-dominated near-rank loss the common factor may have
        // two roots. Changing the orthogonal shock shifts the entire residual
        // monotonically. Reverse the conditioning only if the two regions
        // persist even at both ends, avoiding differentiation through a fold.
        let topology = |v: f64| -> Result<_, Error> {
            let e = sd * (v - 0.5 * sd);
            let (roots, positive, tangent) = super::tiny::cuts(
                [av[0] * e.exp(), av[1]],
                pq,
                gap.val() + av[0] * e.exp_m1(),
                0.,
                cover,
                av[0] * e.exp() + av[1],
            )?;
            Ok((roots.len(), positive, tangent))
        };
        let left = topology(-cover)?;
        let right = topology(cover)?;
        orthogonal = left.0 == 2 && !left.2 && left == right;
    }
    if !small && r.val().abs() > 0.999 {
        // Reverse the conditioning only when all simple exercise boundaries
        // persist as the small shock moves across its integration domain.
        let level_scale = (ap + bq).abs().max((ap * p + bq * q).abs());
        if (av[0] * sd).abs() < 0.05 * level_scale {
            let topology = |z: f64| {
                let tilt = sd * (z - 0.5 * sd);
                let b = cuts(av, pq, tilt, c.val()).ok()?;
                (!b.tangent && !b.atom).then_some((b.first_positive, b.roots.len()))
            };
            let left = topology(lo);
            orthogonal = left.is_some() && left == topology(hi);
        }
    }
    // d2(z) = b means first_conditional_mean * exp(-b*sd - sd²/2)
    // + second(z) + cash - strike = 0. Bracketing these soft digital steps
    // prevents two agreeing low-order estimates from missing a narrow feature.
    for b in [-12.0_f64, -7., -2., 0., 2., 7., 12.] {
        if orthogonal || (!small && b.abs() == 12.) {
            continue;
        }
        let tilt = -b * sd - 0.5 * sd * sd;
        if small {
            nodes.extend(super::tiny::cuts(av, pq, gap.val(), tilt, cover + 1., av[0] + av[1])?.0);
        } else {
            nodes.extend(cuts(av, pq, tilt, c.val())?.roots);
        }
    }
    if small {
        nodes.extend([-38., -28., -18., -10., -6., -3., 3., 6., 10., 18., 28., 38.]);
    } else if orthogonal {
        nodes.extend([-6., -3., 3., 6.]);
    } else {
        if tail {
            nodes.extend([-18., -12., -8., -5., -3., 3., 5., 8., 12., 18.]);
        }
        nodes.extend(cuts([0., av[1]], pq, 0., c.val())?.roots);
    }
    nodes.retain(|z| *z >= lo && *z <= hi);
    nodes.sort_by(f64::total_cmp);
    nodes.dedup();

    // Choose the smaller exercise event separately under the payment
    // and both asset measures. A wide basket can be nearly always out of
    // the money under one measure and nearly always in under another.
    let events = (wide && !orthogonal).then(|| {
        let rare_call = |x: f64, y: f64| {
            let x = av[0].abs().ln() + x;
            let y = av[1].abs().ln() + y;
            let z = c.val().abs().ln();
            let peak = x.max(y).max(z);
            (x - peak).exp() * av[0].signum()
                + (y - peak).exp() * av[1].signum()
                + (z - peak).exp() * c.val().signum()
                <= 0.
        };
        let u = 0.5 * s[0].val().powi(2);
        let v = 0.5 * q * q;
        [
            rare_call(u, p * q - v),
            rare_call(-u, -v),
            rare_call(p * q - u, v),
        ]
    });
    let scale = c.val().abs().max(level.val().abs()).max(1.);
    let mode = Mode {
        small,
        orthogonal,
        cover,
        events,
        scale,
    };
    let finish = |[x, mass, y]: [T; 3]| {
        if let Some(events) = events {
            let choose = |i: usize, total: T, value: T| {
                if call == events[i] {
                    value
                } else {
                    total - value
                }
            };
            let legs = choose(0, a[0], x) + choose(2, a[1], y);
            let cash = |amount: T| {
                let w = ql_ad::ScaledJetCoeff::from_f64(1.) / scale;
                choose(1, amount, T::sum_products(&[(w, [amount, mass])]))
            };
            let sign = if call { 1. } else { -1. };
            [(legs + cash(c)) * sign, cash(T::one()), legs + cash(level)]
        } else {
            [x, mass, y]
        }
    };
    // Refine on passive values. Only accepted nodes belong on a reverse tape.
    let passive = evaluator(
        av,
        s.map(Real::val),
        [level.val(), c.val()],
        [mean.val(), gap.val()],
        r.val(),
        call,
        mode,
    );
    let active = a
        .iter()
        .chain(&s)
        .chain([&c, &level, &mean, &gap, &r])
        .any(Real::has_nonzero_derivative_lanes);
    let mut accepted = Vec::new();
    let coarse = gauss_legendre(8);
    let fine = gauss_legendre(16);
    let mut remain = cfg.max_evaluations;
    let mut total = [0.; 3];
    // Rare tiny-payoff books need a scale from the payoff itself, rather
    // than an absolute rate floor. Allocate a *global* budget so roundoff
    // deep in an immaterial wing cannot exhaust all refinement.
    let mut scale = [0.; 3];
    let mut cells = Vec::with_capacity(nodes.len() - 1);
    for w in nodes.windows(2) {
        remain = remain.checked_sub(16).ok_or(Error::NoConvergence)?;
        let b = quad(&passive, w[0], w[1], &fine)?;
        for j in 0..3 {
            scale[j] += b[j].abs();
        }
        cells.push((w[0], w[1], b));
    }
    // Reserve a small part of the relative budget globally. For distant
    // tilted measures an individual panel can be arbitrarily tiny compared
    // with an otherwise well-resolved probability or first moment.
    let reserve = if wide { cfg.rel_tolerance * 0.05 } else { 0. };
    // Each accepted panel costs at least 8 + 16 function evaluations.
    let floor = scale.map(|s| s * reserve * (24. / cfg.max_evaluations as f64));
    let tol = scale.map(|s| {
        (if small || tail || wide {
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
            let a = quad(&passive, l, h, &coarse)?;
            if (0..3).all(|i| {
                (b[i] - a[i]).abs()
                    <= tol[i]
                        + floor[i]
                        + (cfg.rel_tolerance - reserve) * b[i].abs()
                        + f64::from_bits(32)
            }) {
                if active {
                    accepted.push((l, h));
                }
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
                work.push((m, h, quad(&passive, m, h, &fine)?, t));
                work.push((l, m, quad(&passive, l, m, &fine)?, t));
            }
        }
    }
    if !active {
        return Ok(finish(total.map(T::from_f64)));
    }
    let live = evaluator(a, s, [level, c], [mean, gap], r, call, mode);
    let mut value = [T::zero(); 3];
    for (l, h) in accepted {
        let cell = quad(&live, l, h, &fine)?;
        for i in 0..3 {
            value[i] += cell[i];
        }
    }
    Ok(finish(value))
}

#[derive(Clone, Copy)]
struct Mode {
    small: bool,
    orthogonal: bool,
    cover: f64,
    events: Option<[bool; 3]>,
    scale: f64,
}

// For widely separated measures, F(z) or K(z) may not fit binary64
// even though their probability-weighted contributions are ordinary.
// Complete the Gaussian squares and evaluate each tilted density directly.
fn tilted<T: Real>(
    [a, b]: [T; 2],
    [p, q]: [T; 2],
    c: T,
    sd: T,
    z: T,
    calls: [bool; 3],
    scale: f64,
) -> [T; 3] {
    let up = a.val() > 0.;
    let y = q * (z - q * 0.5);
    let top = y.val().max(0.);
    let fixed = (y - top).exp().mul_add(b, c * (-top).exp());
    let strike = if up { -fixed } else { fixed };
    let sides = calls.map(|call| call == up);
    let d = if strike.val() > 0. {
        let x = p * (z - p * 0.5);
        let d = (ql_math::scaled_math::log_ratio(a.abs(), strike) + (x - top)) / sd;
        let d2 = d - sd * 0.5;
        Some([d + sd * 0.5, d2, d2])
    } else {
        None
    };
    let amounts = [a, T::from_f64(scale), b];
    let shocks = [z - p, z, z - q];
    std::array::from_fn(|i| {
        if d.is_none() && !sides[i] {
            return T::zero();
        }
        let cdf = d.map(|x| if sides[i] { x[i] } else { -x[i] });
        super::gaussian_cash(amounts[i], Some(shocks[i]), cdf)
    })
}

fn evaluator<T: Real>(
    a: [T; 2],
    s: [T; 2],
    [level, c]: [T; 2],
    [mean, gap]: [T; 2],
    r: T,
    call: bool,
    Mode {
        small,
        orthogonal,
        cover,
        events,
        scale,
    }: Mode,
) -> impl Fn(f64) -> Result<[T; 3], Error> {
    // Price's theorem supplies rho jets at the moving roots, avoiding
    // differentiation of sqrt(1-rho²) on a nearly singular Gaussian.
    let (rho, dr) = if orthogonal && r.has_nonzero_derivative_lanes() {
        (T::from_f64(r.val()), Some([r - r.val(), s[0], s[1]]))
    } else {
        (r, None)
    };
    let p = rho * s[0];
    let q = s[1];
    let sd = s[0] * ((T::one() - rho) * (T::one() + rho)).sqrt();
    // If the second asset alone crosses the strike, the conditional
    // probability may change over less than one ulp in z. Carry its root
    // with the active quadrature, retaining the moving boundary risk.
    let shift = if events.is_some() && c.val().signum() != a[1].val().signum() && c.val() != 0. {
        let cut = ql_math::scaled_math::log_ratio(c.abs(), a[1].abs()) / q + q * 0.5;
        if cut.val().abs() <= cover + q.val().max(p.val().abs()) {
            cut - cut.val()
        } else {
            T::zero()
        }
    } else {
        T::zero()
    };
    let centered = (small && !orthogonal).then(|| super::tiny::Center::new(a, [p, q], a[0] + a[1]));
    let contrast = (!small
        && !orthogonal
        && a[0].val().is_sign_positive() != a[1].val().is_sign_positive()
        && (p.val() - q.val()).abs() * cover < 0.1)
        .then(|| r.mul_add(s[0], -q));
    move |z: f64| {
        let z = shift + z;
        if let Some(calls) = events {
            return Ok(tilted(a, [p, q], c, sd, z, calls, scale));
        }
        let value = if orthogonal {
            let e = sd * (z - sd * 0.5);
            let d = a[0] * e.exp_m1();
            let tilted = [a[0] * e.exp(), a[1]];
            let mut factor = super::line::OneFactor {
                amounts: tilted,
                loads: [p, q],
                net: tilted[0] + tilted[1],
                tilted: None,
            };
            if small {
                super::tiny::moments(&mut factor, mean + d, gap + d, call, false, dr)?
            } else {
                super::line::moments(
                    &mut factor,
                    [level, c],
                    call,
                    false,
                    [mean + d, gap + d],
                    dr,
                )?
            }
        } else {
            let f = check(a[0] * (p * (z - p * 0.5)).exp())?;
            if f.val() == 0. {
                return Err(Error::Numerical);
            }
            let (k, d, conditional_mean, fixed) = if let Some(center) = &centered {
                let d = center.value(z, gap);
                (f - d, d, center.value(z, mean), None)
            } else if let Some(dp) = contrast {
                // Difference of nearly identical stochastic exponentials.
                // Center before multiplying by the common shock.
                let common = q * (z - q * 0.5);
                let dx = dp * (z - (p + q) * 0.5);
                let shift = (a[0] + a[1]) * common.exp_m1() + a[0] * common.exp() * dx.exp_m1();
                let d = gap + shift;
                (f - d, d, mean + shift, None)
            } else {
                let second = (q * (z - q * 0.5)).exp();
                let k = check(-second.mul_add(a[1], c))?;
                let fixed = second.mul_add(a[1], level);
                (k, f - k, f + fixed, Some(fixed))
            };
            super::one_black(
                f,
                k,
                d,
                [
                    conditional_mean,
                    fixed.unwrap_or_else(|| conditional_mean - f),
                ],
                sd,
                1.,
                call,
            )?
        };
        let phi = z.norm_pdf();
        Ok([
            check(value[0] * phi)?,
            check(value[1] * phi)?,
            check(value[2] * phi)?,
        ])
    }
}

fn quad<T: Real>(
    eval: &impl Fn(f64) -> Result<[T; 3], Error>,
    l: f64,
    h: f64,
    g: &GaussLegendreRule,
) -> Result<[T; 3], Error> {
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
}
