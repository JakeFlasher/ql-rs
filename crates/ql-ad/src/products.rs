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

#[inline]
pub(crate) fn partial<T: Real>(scale: Coeff, x: &[T], skip: usize, skip2: usize) -> WideVal {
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

// A plain sum needs no coefficient products. TwoSum keeps one exact
// residual until its own first rounding error or an overflowing partial
// sum. At that point the wide expansion takes over without dropping bits.
#[inline]
fn plain_sum(mut entries: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut residual) = (0., 0.);
    while let Some(x) = entries.next() {
        let (hi, e) = crate::scalar::two_sum(sum, x);
        let (lo, rest) = crate::scalar::two_sum(residual, e);
        if rest != 0. {
            let mut wide = WideVal::default();
            wide.add_f64(sum);
            wide.add_f64(residual);
            wide.add_f64(x);
            for y in entries {
                wide.add_f64(y);
            }
            return wide.to_f64();
        }
        sum = hi;
        residual = lo;
    }
    sum + residual
}

#[inline]
fn is_plain_sum<T>(terms: &[(Coeff, impl AsRef<[T]>)]) -> bool {
    terms
        .iter()
        .all(|(w, x)| x.as_ref().len() == 1 && *w == Coeff::from_f64(1.))
}

pub(crate) fn primal<T: Real>(terms: &[(Coeff, impl AsRef<[T]>)]) -> f64 {
    if is_plain_sum(terms) {
        return plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].val()));
    }
    let mut value = WideVal::default();
    for (scale, x) in terms {
        let x = x.as_ref();
        value.add_assign(&partial(*scale, x, x.len(), x.len()));
    }
    value.to_f64()
}

pub(crate) fn fallback<T: Real>(terms: &[(Coeff, impl AsRef<[T]>)]) -> T {
    let mut y = T::from_f64(primal(terms));
    for (scale, x) in terms {
        let x = x.as_ref();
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
            |j| c(j, x.len()),
            |j, k| if j == k { Coeff::ZERO } else { c(j, k) },
        );
    }
    y
}

pub(crate) fn first<const N: usize>(terms: &[(Coeff, impl AsRef<[Dual<N>]>)]) -> Dual<N> {
    if is_plain_sum(terms) {
        return Dual {
            val: plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].val)),
            d: std::array::from_fn(|i| plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].d[i]))),
        };
    }
    let mut ds: [WideVal; N] = std::array::from_fn(|_| WideVal::default());
    for (w, xs) in terms {
        let xs = xs.as_ref();
        for (i, x) in xs
            .iter()
            .enumerate()
            .filter(|(_, x)| x.has_nonzero_derivative_lanes())
        {
            let g = partial(*w, xs, i, xs.len());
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

pub(crate) fn second<const N: usize>(terms: &[(Coeff, impl AsRef<[Dual2<N>]>)]) -> Dual2<N> {
    if is_plain_sum(terms) {
        return Dual2 {
            val: plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].val)),
            d1: std::array::from_fn(|i| plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].d1[i]))),
            d2: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    plain_sum(terms.iter().map(|(_, x)| x.as_ref()[0].d2[i][j]))
                })
            }),
        };
    }
    let mut ds: [WideVal; N] = std::array::from_fn(|_| WideVal::default());
    let mut hs: Vec<[WideVal; N]> = (0..N)
        .map(|_| std::array::from_fn(|_| WideVal::default()))
        .collect();
    for (w, xs) in terms {
        let xs = xs.as_ref();
        for (i, x) in xs
            .iter()
            .enumerate()
            .filter(|(_, x)| x.has_nonzero_derivative_lanes())
        {
            let g = partial(*w, xs, i, xs.len());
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
