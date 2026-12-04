//! Monetary products with an additive, term-local derivative structure.
use crate::{Dual, Dual2, Real, ScaledJetCoeff as Coeff, scalar::WideVal};

/// Sum `scale * product(factors)` without rounding individual terms first.
/// Built-in scalars contract finite products (including all their factors and
/// seeds) in binary expansions. Mixed local partials occur only within a term.
/// An empty sum is zero; an empty product is one. Nonfinite primal factors use
/// IEEE multiplication; as in the other local jets, inactive tangent lanes are masked.
pub fn sum_products<T: Real, const N: usize>(terms: &[(Coeff, [T; N])]) -> T {
    T::sum_products(terms)
}

pub(crate) fn partial<T: Real, const N: usize>(
    scale: Coeff,
    x: &[T; N],
    skip: usize,
    skip2: usize,
) -> WideVal {
    let mut p = WideVal::default();
    p.add_coeff(scale);
    for (j, v) in x.iter().enumerate() {
        if j != skip && j != skip2 {
            let v = v.val();
            if v == 1.0 {
                continue;
            }
            // The product being differentiated uses IEEE 0·∞, *not* the
            // inactive-seed convention of WideVal::mul_f64.
            if (v == 0. && p.raw_parts().1 != 0.) || (!v.is_finite() && p.is_zero()) {
                return WideVal::from_f64(f64::NAN);
            }
            p = p.mul_f64(v);
        }
    }
    p
}

pub(crate) fn primal<T: Real, const M: usize>(terms: &[(Coeff, [T; M])]) -> f64 {
    let mut value = WideVal::default();
    for (scale, x) in terms {
        value.add_assign(&partial(*scale, x, M, M));
    }
    value.to_f64()
}

pub(crate) fn fallback<T: Real, const M: usize>(terms: &[(Coeff, [T; M])]) -> T {
    let mut y = T::from_f64(primal(terms));
    for (scale, x) in terms {
        let c = |a, b| {
            x.iter().enumerate().fold(
                *scale,
                |v, (j, t)| {
                    if j == a || j == b { v } else { v * t.val() }
                },
            )
        };
        y += T::lift_jet2_fn(
            x,
            0.,
            |j| c(j, M),
            |j, k| if j == k { Coeff::ZERO } else { c(j, k) },
        );
    }
    y
}

pub(crate) fn first<const N: usize, const M: usize>(terms: &[(Coeff, [Dual<N>; M])]) -> Dual<N> {
    let mut ds: [WideVal; N] = std::array::from_fn(|_| WideVal::default());
    for (w, xs) in terms {
        for (i, x) in xs
            .iter()
            .enumerate()
            .filter(|(_, x)| x.has_nonzero_derivative_lanes())
        {
            let g = partial(*w, xs, i, M);
            for (dst, &d) in ds.iter_mut().zip(&x.d) {
                if d != 0. {
                    dst.add_assign(&g.mul_f64(d));
                }
            }
        }
    }
    Dual {
        val: primal(terms),
        d: ds.map(|d| d.to_f64()),
    }
}

pub(crate) fn second<const N: usize, const M: usize>(terms: &[(Coeff, [Dual2<N>; M])]) -> Dual2<N> {
    let mut ds: [WideVal; N] = std::array::from_fn(|_| WideVal::default());
    let mut hs: Vec<[WideVal; N]> = (0..N)
        .map(|_| std::array::from_fn(|_| WideVal::default()))
        .collect();
    for (w, xs) in terms {
        for (i, x) in xs
            .iter()
            .enumerate()
            .filter(|(_, x)| x.has_nonzero_derivative_lanes())
        {
            let g = partial(*w, xs, i, M);
            for (p, acc) in ds.iter_mut().enumerate() {
                if x.d1[p] != 0. {
                    acc.add_assign(&g.mul_f64(x.d1[p]));
                }
                for (q, &h) in x.d2[p].iter().enumerate().filter(|(_, d)| **d != 0.) {
                    hs[p][q].add_assign(&g.mul_f64(h));
                }
            }
            if x.d1.iter().all(|d| *d == 0.) {
                continue;
            }
            for (j, y) in xs
                .iter()
                .enumerate()
                .filter(|(j, y)| *j != i && y.d1.iter().any(|d| *d != 0.))
            {
                let h = partial(*w, xs, i, j);
                for (p, &dx) in x.d1.iter().enumerate().filter(|(_, d)| **d != 0.) {
                    let hx = h.mul_f64(dx);
                    for (q, &dy) in y.d1.iter().enumerate().filter(|(_, d)| **d != 0.) {
                        hs[p][q].add_assign(&hx.mul_f64(dy));
                    }
                }
            }
        }
    }
    Dual2 {
        val: primal(terms),
        d1: ds.map(|d| d.to_f64()),
        d2: std::array::from_fn(|p| std::array::from_fn(|q| hs[p][q].to_f64())),
    }
}
