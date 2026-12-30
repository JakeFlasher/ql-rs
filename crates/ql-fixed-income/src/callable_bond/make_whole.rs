//! Incremental value of the earlier make-whole right over a later par call.
//!
//! The one-dimensional integral uses 16-point Gauss–Legendre panels split
//! at four standard deviations, exercise crossings and Gaussian transitions.
//! At 40 standard deviations the normal density has rounded to zero. Layers
//! narrower than 1e-8 in the factor use the integrated crossing curvature.

use ql_ad::Real;

struct NormalPremium {
    time_value: f64,
    probability: f64,
    density: f64,
    z: f64,
}

fn normal_premium(gap: f64, width: f64) -> NormalPremium {
    let z = if gap == 0. {
        0.
    } else {
        (gap / width).clamp(-40., 40.)
    };
    let tail = (-z.abs()).norm_cdf();
    let density = z.norm_pdf();
    NormalPremium {
        time_value: width * density - gap.abs() * tail,
        probability: if gap > 0. { 1. - tail } else { tail },
        density,
        z,
    }
}

fn add_square(hess: &mut [[f64; 8]; 8], v: [f64; 8], weight: f64) {
    for (row, a) in hess.iter_mut().zip(v) {
        for (x, b) in row.iter_mut().zip(v) {
            *x += weight * a * b;
        }
    }
}

// A very thin Bachelier gamma converges to a density at the crossing.
// Integrate its zeroth, first and second Gaussian moments in width units
// before converting back to z, including a split at the par floor.
fn crossing_gamma(
    hess: &mut [[f64; 8]; 8],
    d: [f64; 8],
    density: f64,
    q: f64,
    a: f64,
    b: f64,
) -> f64 {
    let (lo, hi) = if q == 0. {
        (-40., 40.)
    } else {
        (
            (a.min(b) / q).clamp(-40., 40.),
            (a.max(b) / q).clamp(-40., 40.),
        )
    };
    let mass = density * ql_math::normal_cdf_increment(lo, hi - lo);
    let first = density * (lo.norm_pdf() - hi.norm_pdf());
    let second = mass + density * (lo * lo.norm_pdf() - hi * hi.norm_pdf());
    add_square(hess, d, mass);
    for (i, v) in d.into_iter().enumerate() {
        hess[i][7] -= first * v;
        hess[7][i] -= first * v;
    }
    hess[7][7] += second;
    q * mass
}

// Conditional on the corporate yield shock z, h is the early bond premium
// over par less the value of waiting. The premium of the redemption quote
// before its par floor is normal with mean m and residual width q.
pub(super) fn increment<T: Real>(terms: [T; 8]) -> T {
    let [gap, shock, deferred, short, late, premium, loading, q] = terms.map(Real::val);
    let point = |z: f64| {
        let x = gap + shock * z;
        let put = normal_premium(-x, deferred);
        let wait = (-x).max(0.) + put.time_value;
        let slope = short + late * put.probability;
        let dh = [slope, slope * z, -late * put.density, x, -wait, 0., 0., 0.];
        (short * x - late * wait, premium + loading * z, put, dh)
    };
    let h = |z| point(z).0;

    // h is strictly increasing. At h <= 0 the issuer always waits.
    if h(40.) <= 0. {
        return T::zero();
    }
    let mut extra = 0.;
    let mut grad = [0.; 8];
    let mut hess = [[0.; 8]; 8];
    let second = T::needs_second_order();
    let active = second || terms.iter().any(Real::has_nonzero_derivative_lanes);
    let left = if h(-40.) >= 0. {
        -40.
    } else {
        let Ok(root) = ql_math::brent_solve(h, -40., 40., 0., 128) else {
            return T::from_f64(f64::NAN);
        };
        // At a moving positive-part crossing, the Hessian gains the density
        // of the gap at zero times the outer product of its gradient.
        if second {
            let (_, m, _, dh) = point(root);
            let density = root.norm_pdf() / (shock * dh[0]);
            if q == 0. && m == 0. && loading == 0. {
                // A fixed-at-par quote acquires a one-sided normal premium.
                let mut move_right = dh;
                move_right[7] = -0_f64.norm_pdf();
                add_square(&mut hess, move_right, density);
                hess[7][7] += density * (0.5 - move_right[7] * move_right[7]);
            } else {
                add_square(&mut hess, dh, density * normal_premium(-m, q).probability);
            }
        }
        root
    };
    let delta = |z| {
        let x = if left > -40. && z == left { 0. } else { h(z) };
        x - (premium + loading * z)
    };
    let mut cuts = vec![left, 40.];
    let mut cut = |z: f64| {
        if z > left && z < 40. {
            cuts.push(z);
        }
    };
    for i in -9..=9 {
        cut((i * 4) as f64);
    }
    for i in [1., 4., 10.] {
        cut((i * deferred - gap) / shock);
    }

    // h - m is concave. Locate both rising and falling crossings and
    // resolve their Gaussian transitions even for a tiny residual width.
    let mut ranges = vec![left, 40.];
    let peak = (loading / shock - short) / late;
    if peak > 0. && peak < 0.5 {
        let z = (-deferred * ql_math::inv_norm_cdf_f64(peak) - gap) / shock;
        if z > left && z < 40. {
            ranges.insert(1, z);
            cut(z);
        }
    }
    let thin_floor = loading > 0. && q <= loading * 1e-8;
    let thin_upper = q == 0.
        || (q <= shock * short * 1e-8 && (ranges.len() == 2 || delta(ranges[1]).abs() > 10. * q));
    if active && thin_floor {
        let root = ((-premium) / loading).clamp(left, 40.);
        if q > 0. || (root > left && root < 40.) {
            grad[7] += crossing_gamma(
                &mut hess,
                [0., 0., 0., 0., 0., -1., -root, 0.],
                -root.norm_pdf() / loading,
                q,
                -premium - loading * left,
                -premium - loading * 40.,
            );
        }
    }
    for multiple in [-10., -4., 0., 4., 10.] {
        if q == 0. && multiple != 0. {
            continue;
        }
        let target = q * multiple;
        if loading > 0. {
            cut((target - premium) / loading);
        }
        for interval in ranges.windows(2) {
            let (lo, hi) = (interval[0], interval[1]);
            let (a, b) = (delta(lo), delta(hi));
            let root = if a.min(b) < target && target < a.max(b) {
                let Ok(root) = ql_math::brent_solve(|z| delta(z) - target, lo, hi, 0., 128) else {
                    return T::from_f64(f64::NAN);
                };
                root
            } else if thin_upper && multiple == 0. && a.abs().min(b.abs()) < 10. * q {
                if a.abs() < b.abs() { lo } else { hi }
            } else {
                continue;
            };
            cut(root);
            if active && thin_upper && multiple == 0. {
                let mut d = point(root).3;
                d[5] = -1.;
                d[6] = -root;
                let density = root.norm_pdf() / (shock * d[0] - loading).abs();
                grad[7] += crossing_gamma(&mut hess, d, density, q, a, b);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let rule = ql_math::quadrature::gauss_legendre(16);
    for range in cuts.windows(2) {
        let half = 0.5 * (range[1] - range[0]);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let z = range[0] + (1. + node) * half;
            let mass = z.norm_pdf() * weight * half;
            let (h, m, put, dh) = point(z);
            // E[(h - max(M, 0))^+] is a normal call spread.
            let upper = normal_premium(h - m, q);
            let lower = normal_premium(-m, q);
            extra += mass * ((h - m.max(0.)).max(0.) + (upper.time_value - lower.time_value));
            if !active {
                continue;
            }
            let p = mass * upper.probability;
            for (g, d) in grad.iter_mut().zip(dh) {
                *g += p * d;
            }
            let dp = mass * (lower.probability - upper.probability);
            grad[5] += dp;
            grad[6] += dp * z;
            if !thin_upper {
                grad[7] += mass * upper.density;
            }
            if !thin_floor {
                grad[7] -= mass * lower.density;
            }
            if !second {
                continue;
            }
            // Normal positive-part curvature is phi(d)/width times
            // (dgap - d*dwidth)^2. Also propagate the curvature of h.
            if !thin_upper {
                let mut d = dh;
                d[5] = -1.;
                d[6] = -z;
                d[7] = -upper.z;
                add_square(&mut hess, d, mass * upper.density / q);
            }
            if !thin_floor && q > 0. {
                add_square(
                    &mut hess,
                    [0., 0., 0., 0., 0., 1., z, lower.z],
                    -mass * lower.density / q,
                );
            }
            add_square(
                &mut hess,
                [1., z, put.z, 0., 0., 0., 0., 0.],
                -p * late * put.density / deferred,
            );
            for (i, j, a) in [
                (0, 3, 1.),
                (1, 3, z),
                (0, 4, put.probability),
                (1, 4, put.probability * z),
                (2, 4, -put.density),
            ] {
                hess[i][j] += p * a;
                hess[j][i] += p * a;
            }
        }
    }
    if !active {
        return T::from_f64(extra);
    }
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    T::lift_jet2(
        &terms,
        extra,
        &ql_ad::Jet2Term {
            grad: grad.map(wide),
            hess: hess.map(|r| r.map(wide)),
        },
    )
}
