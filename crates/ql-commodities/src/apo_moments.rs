//! Lognormal moments in units of the future average and a common volatility.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::mul_ratio;

/// Positive weights need a common unit only when their raw sum overflows.
pub(crate) fn weight_total(weights: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let sum = weights.clone().sum::<f64>();
    if sum.is_finite() {
        return (1., sum);
    }
    let scale = weights.clone().fold(0., f64::max);
    (scale, weights.map(|w| w / scale).sum())
}

/// Keep very small loadings out of products before taking a square root.
/// Use an active unit so a common volatility bump cancels in each ratio.
pub(crate) fn vol_unit<T: Real>(vols: impl IntoIterator<Item = T>) -> T {
    let v = vols
        .into_iter()
        .fold(T::zero(), |a, b| if b.val() > a.val() { b } else { a });
    if v.val() > 0. && v.val() < 1e-5 {
        v
    } else {
        T::one()
    }
}

pub(crate) fn in_units<T: Real>(value: T, unit: T) -> T {
    if unit.val() == 1. {
        value
    } else {
        mul_ratio(T::one(), value, unit)
    }
}

/// Scale small annual quotes only if the total width is small too.
pub(crate) fn quote_unit<T: Real>(vols: &[T], times: impl Iterator<Item = f64>) -> T {
    let unit = vol_unit(vols.iter().copied());
    if unit.val() != 1. && unit.val() * times.fold(0., f64::max).sqrt() >= 1e-5 {
        T::one()
    } else {
        unit
    }
}

pub(crate) fn quoted_vols<'a, T: Real>(
    vols: &'a [T],
    times: &[f64],
) -> (T, std::borrow::Cow<'a, [T]>) {
    let unit = quote_unit(vols, times.iter().copied());
    let scaled = if unit.val() == 1. {
        std::borrow::Cow::Borrowed(vols)
    } else {
        std::borrow::Cow::Owned(vols.iter().map(|&v| in_units(v, unit)).collect())
    };
    (unit, scaled)
}

pub(crate) fn centered_covariance<T: Real>(c: T, u: T, v: T) -> T {
    if u.val() == 1. && v.val() == 1. {
        c.exp_m1()
    } else {
        // expm1(c u v)/(u v) remains regular as either unit tends to zero.
        c * ql_math::ou_moments::decay_ratio(-c * u * v)
    }
}

pub(crate) fn log_covariance<T: Real>(r: T, u: T, v: T) -> T {
    if u.val() == 1. && v.val() == 1. {
        return r.ln_1p();
    }
    r * ql_math::ou_moments::log_ratio(r * u * v)
}

pub(crate) fn weighted_variance<T: Real>(
    weights: &[T],
    mut covariance: impl FnMut(usize, usize) -> T,
) -> T {
    let mut r = T::zero();
    for (i, &w) in weights.iter().enumerate() {
        r += w * w * covariance(i, i);
        for (j, &v) in weights[..i].iter().enumerate() {
            r += w * v * covariance(i, j) * 2.;
        }
    }
    r
}

/// Var[A] / E[A]² in units of exp(log_scale). This ratio can overflow
/// even when both the matched volatility and E[A²] fit.
#[derive(Clone, Copy)]
pub(crate) struct RelativeVariance<T> {
    value: T,
    log_scale: f64,
}

impl<T: Real> RelativeVariance<T> {
    pub fn zero() -> Self {
        Self {
            value: T::zero(),
            log_scale: 0.,
        }
    }

    pub fn valid(self) -> bool {
        self.value.all_lanes_finite() && self.value.val() >= -1e-10
    }

    pub fn add(&mut self, w: T, v: T, c: T, factor: f64) {
        if self.log_scale == 0. && c.val() < 500. {
            self.value += if (w.val() * v.val()).is_normal() {
                w * v * c.exp_m1() * factor
            } else {
                T::sum_products(&[(Wide::from_f64(factor), [w, v, c.exp_m1()])])
            };
            return;
        }
        let log_term = c.val() + w.val().abs().ln() + v.val().abs().ln();
        let next = self.log_scale.max(log_term);
        let unit = Wide::from_log_product;
        self.value = T::sum_products(&[
            (
                unit(1., self.log_scale - next),
                [self.value, T::one(), T::one()],
            ),
            (unit(factor, c.val() - next), [w, v, (c - c.val()).exp()]),
            (unit(-factor, -next), [w, v, T::one()]),
        ]);
        self.log_scale = next;
    }

    pub fn log_variance(self) -> T {
        if self.log_scale == 0. {
            self.value.ln_1p()
        } else {
            (self.value + (-self.log_scale).exp()).ln() + self.log_scale
        }
    }

    /// The published portion contributes to the mean only.
    pub fn second_moment(self, mean: T, random_mean: T) -> T {
        T::sum_products(&[
            (Wide::from_f64(1.), [mean, mean, T::one()]),
            (
                Wide::from_log_product(1., self.log_scale),
                [random_mean, random_mean, self.value],
            ),
        ])
    }
}

/// Inputs are normalized contributions wᵢFᵢ/E[A] and log covariances in
/// units of u². Return both the matched log deviation and Var[A]/E[A]².
pub(crate) fn match_lognormal<T: Real>(
    weights: &[T],
    unit: T,
    mut covariance: impl FnMut(usize, usize) -> T,
) -> (T, RelativeVariance<T>) {
    let (variance, rv) = if unit.val() == 1. {
        let mut r = RelativeVariance::zero();
        for (i, &w) in weights.iter().enumerate() {
            r.add(w, w, covariance(i, i), 1.);
            for (j, &v) in weights[..i].iter().enumerate() {
                r.add(w, v, covariance(i, j), 2.);
            }
        }
        (r.log_variance(), r)
    } else {
        // With opposite shocks the first-order covariance can vanish.
        // Sum the convex remainder separately to retain the remaining risk.
        let mut remainder = T::zero();
        let linear = weighted_variance(weights, |i, j| {
            let c = covariance(i, j);
            let u = c * unit;
            let factor = if i == j { 1. } else { 2. };
            remainder += weights[i]
                * weights[j]
                * u
                * u
                * ql_math::ou_moments::decay_moment2(-u * unit)
                * factor;
            c
        });
        let r = linear + remainder;
        (
            log_covariance(r, unit, unit),
            RelativeVariance {
                value: r * unit * unit,
                log_scale: 0.,
            },
        )
    };
    let sd = if variance.val() <= 0. {
        T::zero()
    } else {
        variance.sqrt() * unit
    };
    (sd, rv)
}

/// Keep the observation clock in the product when annual covariance
/// alone would overflow or underflow.
pub(crate) fn quoted_covariance<T: Real>(v: T, w: T, rho: T, t: f64) -> T {
    let annual = rho.val() * v.val() * w.val();
    if annual.is_normal() {
        rho * v * w * t
    } else {
        T::sum_products(&[(Wide::from_f64(t), [rho, v, w])])
    }
}

/// Covariance of term-quoted fixing returns. Decorrelation is by fixing
/// time in the energy and undated specifications.
pub(crate) fn term_covariance<T: Real>(
    vols: &[T],
    times: &[f64],
    beta: T,
    i: usize,
    j: usize,
) -> T {
    let corr = if i == j {
        T::one()
    } else {
        (-beta * (times[i] - times[j]).abs()).exp()
    };
    quoted_covariance(vols[i], vols[j], corr, times[i].min(times[j]))
}
