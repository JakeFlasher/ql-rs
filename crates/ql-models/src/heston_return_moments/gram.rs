//! Exact integrated exposures in a constant-parameter Heston segment.
use super::{Segment, W, damping, w};
use ql_ad::{Real, sum_products};
use ql_math::ou_moments::{decay_ratio, lift_maclaurin};

pub(super) type Term<T> = (W, [T; 6]);
// Powers of e^(-xr) and (1-e^(-xr))/x, where r is the remaining
// fraction of the interval. Scale out 1/x on the large-x branch.
const AB: [(usize, usize); 5] = [(2, 0), (1, 1), (0, 2), (1, 0), (0, 1)];
const N: usize = 44;
// Integral of (ju+l(1−u))^n on [0,1], times n+1.
const fn coefficient(j: i64, l: i64, n: usize) -> i64 {
    let (mut a, mut v, mut i) = (1_i64, 1_i64, 0);
    while i < n {
        a *= j;
        v = l * v + a;
        i += 1;
    }
    v
}
const fn differences(j: i64, a: usize, b: usize, n: usize) -> i64 {
    let c = coefficient(j, a as i64, n);
    match b {
        0 => c,
        1 => c - coefficient(j, a as i64 + 1, n),
        _ => c - 2 * coefficient(j, a as i64 + 1, n) + coefficient(j, a as i64 + 2, n),
    }
}
// e^(-xu) and (1−e^(-xu))/x separately. Finite differences remove the
// powers of x analytically, including all boundary derivatives at x=0.
const SERIES: [[[f64; N]; 5]; 2] = {
    let mut tab = [[[0.; N]; 5]; 2];
    let mut j = 0;
    while j < 2 {
        let mut i = 0;
        while i < 5 {
            let (a, b) = AB[i];
            let mut n = 0;
            while n < N {
                let m = n + b + j;
                let mut v = if j == 0 {
                    differences(1, a, b, m)
                } else {
                    differences(0, a, b, m) - differences(1, a, b, m)
                };
                if m % 2 != 0 {
                    v = -v;
                }
                let mut fac = 1.;
                let mut z = 2;
                while z <= m + 1 {
                    fac *= z as f64;
                    z += 1;
                }
                tab[j][i][n] = v as f64 / fac;
                n += 1;
            }
            i += 1;
        }
        j += 1;
    }
    tab
};

fn weights<T: Real>(x: T) -> [[(W, T); 5]; 2] {
    let one = T::one();
    let unit = w(1.);
    if x.val() <= 2. {
        std::array::from_fn(|j: usize| {
            std::array::from_fn(|i: usize| (unit, lift_maclaurin(x, &SERIES[j][i])))
        })
    } else {
        let (u, e) = damping(x);
        let f = decay_ratio(x);
        let b2 = sum_products(&[(w(0.5), [f, one]), (u * 0.5, [f, e])]);
        let m02 = sum_products(&[(unit, [f, one]), (u * -2., [e, one]), (u, [e, f])]);
        let t02 = sum_products(&[
            (unit, [one, one]),
            (w(-2.5), [f, one]),
            (u * 2., [e, one]),
            (u * -0.5, [f, e]),
        ]);
        let fm = sum_products(&[(unit, [f]), (-u, [e])]);
        let fe = [
            (u, e * f),
            (u, e * (one - f)),
            (unit, m02),
            (u, e),
            (unit, fm),
        ];
        let ft = [
            (unit, T::from_f64(0.5) * f * (-(-x).exp_m1())),
            (unit, sum_products(&[(unit, [b2]), (-u, [e])])),
            (unit, t02),
            (unit, fm),
            (
                unit,
                sum_products(&[(unit, [one]), (w(-2.), [f]), (u, [e])]),
            ),
        ];
        [fe, ft]
    }
}

/// Variance of the integral with a possible deferred observation start.
/// On an unobserved slab only the exposure to the future, e^(−κr)·B_right,
/// is present. Integrate ξ² E[V] B² for the same two mean components.
pub(crate) fn integrated_variance_terms<T: Real>(
    terms: &mut Vec<(W, [T; 7])>,
    p: crate::PtdHestonPiece<T>,
    m: T,
    h: f64,
    b: T,
    on: bool,
) {
    let one = T::one();
    let x = p.kappa * h;
    let [initial, inflow] = weights(x);
    let (scale, d, k, theta_scale) = if x.val() <= 2. {
        (w(h), one, p.kappa, w(h) * h)
    } else {
        (w(1.), one / p.kappa, one, w(h))
    };
    let xi = p.sigma_v;
    for (lev, k, scl, ws) in [(m, one, w(h), initial), (p.theta, k, theta_scale, inflow)] {
        let [(n0, c0), (n1, c1), (n2, c2), ..] = ws;
        terms.push((scl * n0, [lev, k, c0, xi, xi, b, b]));
        if on {
            terms.extend([
                (scl * n1 * scale * 2., [lev, k, c1, xi, xi, b, d]),
                (scl * n2 * scale * scale, [lev, k, c2, xi, xi, d, d]),
            ]);
        }
    }
}

/// B(u,T) = e^(−κr)·B_right + (1−e^(−κr))/κ, r time remaining in
/// this segment. The centered log noise has squared loading
/// (1−σB/2)^2 + (1−ρ)σB. Integrate both terms with the actual CIR mean.
pub(super) fn accumulate<T: Real>(
    terms: &mut Vec<Term<T>>,
    s: Segment<T>,
    b: T,
    right_y: T,
    level: W,
) {
    let Segment { h, p, m, .. } = s;
    let one = T::one();
    let x = p.kappa * h;
    let rate = p.kappa - p.sigma_v * 0.5;
    let weights = weights(x);
    let (delta, d_beta, scale, theta_factor, theta_scale) = if x.val() <= 2. {
        (rate, one, w(h), p.kappa, level * h)
    } else {
        (rate / p.kappa, one / p.kappa, w(1.), one, level)
    };
    for (lev, k, scl, ws) in [
        (m, one, w(h), weights[0]),
        (p.theta, theta_factor, theta_scale * h, weights[1]),
    ] {
        let [(n0, c0), (n1, c1), (n2, c2), (n3, c3), (n4, c4)] = ws;
        terms.extend([
            (scl * n0, [lev, k, c0, right_y, right_y, one]),
            (scl * n1 * scale * 2., [lev, k, c1, right_y, delta, one]),
            (scl * n2 * scale * scale, [lev, k, c2, delta, delta, one]),
            (scl * n3, [lev, k, c3, one - p.rho, p.sigma_v, b]),
            (
                scl * n4 * scale,
                [lev, k, c4, one - p.rho, p.sigma_v, d_beta],
            ),
        ]);
    }
}
