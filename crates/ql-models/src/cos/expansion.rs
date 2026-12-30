use super::{CosHestonEngine, CosMarket, try_heston_cos_single_adjoint};
use crate::{Complex, HestonParams, contour_and_certified_cos::step_phasor_real_32};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
use ql_math::{cos_put_vk_phasor_unscaled, cos_put_vk_zero_unscaled};

#[derive(Clone, Copy)]
pub(crate) enum CosStripTermLimit {
    RejectOver { max_terms: usize, max_work: usize },
    Clamp(usize),
}

impl CosStripTermLimit {
    pub(crate) const STANDARD: Self = Self::RejectOver {
        max_terms: 65_536,
        max_work: 16_777_216,
    };

    fn terms(self, base: usize, ratio: f64, count: usize) -> Option<usize> {
        let needed = (base as f64 * ratio).ceil();
        let n = (needed as usize).max(base);
        match self {
            Self::RejectOver {
                max_terms,
                max_work,
            } => (needed.is_finite() && n <= max_terms && n.checked_mul(count)? <= max_work)
                .then_some(n),
            Self::Clamp(max) => Some(n.min(max)),
        }
    }
}

/// At high frequencies d² cos(phase) can overflow even when the weighted
/// term and both of its derivatives fit. Contract the weight in the same jet.
pub(crate) fn weighted_projection<T: Real>(z: Complex<T>, angle: T) -> T {
    if T::has_nested_derivatives() {
        return z.re * angle.cos() - z.im * angle.sin();
    }
    let (s, c) = angle.val().sin_cos();
    let value = z.re.val() * c - z.im.val() * s;
    let slope = -z.re.val() * s - z.im.val() * c;
    let w = ScaledJetCoeff::from_f64;
    let zero = ScaledJetCoeff::ZERO;
    T::lift_jet2(
        &[z.re, z.im, angle],
        value,
        &Jet2Term {
            grad: [w(c), w(-s), w(slope)],
            hess: [
                [zero, zero, w(-s)],
                [zero, zero, w(-c)],
                [w(-s), w(-c), w(-value)],
            ],
        },
    )
}

// Leave headroom for the largest mode of the 65,536-term expansion.
const NARROW: f64 = 1e140;

/// A single strike consumes the weighted coefficients as they arrive. A
/// strip stores them once and changes only the phase for each new strike.
fn coefficients<T: Real>(
    mut cf: impl FnMut(Complex<T>) -> Complex<T>,
    a: T,
    step: T,
    inv_width: T,
    n_terms: usize,
) -> impl Iterator<Item = Complex<T>> {
    let em1 = a.exp_m1();
    let angle = -step * a;
    let narrow = inv_width.val() > NARROW;
    let (dc, ds) = if narrow {
        (T::one(), T::zero())
    } else {
        (angle.cos(), angle.sin())
    };
    let (mut c, mut s) = (T::one(), T::zero());
    (0..n_terms).map(move |n| {
        if n == 0 {
            if narrow {
                let vk = (a * inv_width) * a * ql_math::ou_moments::decay_moment2(-a);
                return cf(Complex::zero()) * vk;
            }
            return cf(Complex::zero()) * (cos_put_vk_zero_unscaled(a, em1) * 0.5);
        }
        let omega = step * n as f64;
        if narrow {
            // Fold 2/width into each coefficient before rounding. Here
            // 1 + omega² would overflow while its reciprocal is subnormal.
            let d = T::one() / omega;
            let scale = (inv_width * d * 2.) * d / (T::one() + d * d);
            let oscillation =
                weighted_projection(Complex::new(-scale, -scale * d), angle * n as f64);
            return cf(Complex::from_real(omega)) * (scale * em1 + (scale + oscillation));
        }
        step_phasor_real_32(n, angle, dc, ds, &mut c, &mut s);
        cf(Complex::from_real(omega)) * cos_put_vk_phasor_unscaled(em1, omega, c, s)
    })
}

fn unit_put<T: Real>(terms: impl Iterator<Item = Complex<T>>, phase: T, inv_width: T) -> T {
    if inv_width.val() > NARROW {
        return terms.enumerate().fold(T::zero(), |sum, (n, z)| {
            sum + weighted_projection(z, phase * n as f64)
        });
    }
    let (dc, ds) = (phase.cos(), phase.sin());
    let (mut c, mut s) = (T::one(), T::zero());
    let mut put = T::zero();
    for (n, term) in terms.enumerate() {
        if n == 0 {
            put = term.re;
        } else {
            step_phasor_real_32(n, phase, dc, ds, &mut c, &mut s);
            put += term.re * c - term.im * s;
        }
    }
    put * (inv_width * 2.)
}

/// COS over log(S_T/F), with a characteristic function normalized to unit forward.
pub(crate) struct CosExpansion<T> {
    market: CosMarket<T>,
    window: (T, T),
    terms: usize,
}

impl<T: Real> CosExpansion<T> {
    pub(crate) fn new(engine: &CosHestonEngine, market: CosMarket<T>, window: (T, T)) -> Self {
        Self {
            market,
            window,
            terms: engine.n_terms,
        }
    }

    fn shift(&self, k: T) -> Option<T> {
        let (lo, hi) = self.window;
        if self.market.expiry.val() == 0.
            || self.market.spot.val() <= 0.
            || k.val() <= 0.
            || !k.all_lanes_finite()
            || !self.market.spot.all_lanes_finite()
        {
            return None;
        }
        let x = self.market.log_fk(k);
        // Keep the far-wing intrinsic approximation when the window
        // contains the forward. A wholly negative window misses the stock
        // moment, so its upper wing must retain the bounded put projection.
        if lo.val() < hi.val()
            && lo.all_lanes_finite()
            && hi.all_lanes_finite()
            && (x.val() >= -lo.val() || (hi.val() > 0. && x.val() <= -hi.val()))
        {
            None
        } else {
            Some(x)
        }
    }

    pub(crate) fn single(
        &self,
        k: T,
        cf: impl FnMut(Complex<T>) -> Complex<T>,
        heston_adjoint: Option<&HestonParams<T>>,
    ) -> T {
        let Some(x) = self.shift(k) else {
            return self.market.intrinsic(k);
        };
        let (lo, hi) = self.window;
        let a = lo + x.max_val(-hi);
        let width = hi - lo;
        if let Some(p) = heston_adjoint
            && let Some(put) =
                try_heston_cos_single_adjoint(p, self.terms, self.market.expiry, a, width, -lo)
        {
            return self.market.price(k, x, hi, put);
        }
        let inv_width = T::one() / width;
        let step = T::from_f64(std::f64::consts::PI) * inv_width;
        let terms = coefficients(cf, a, step, inv_width, self.terms);
        self.market
            .price(k, x, hi, unit_put(terms, -step * lo, inv_width))
    }

    pub(crate) fn strip(
        &self,
        strikes: &[T],
        cf: impl FnMut(Complex<T>) -> Complex<T>,
        limit: CosStripTermLimit,
    ) -> Vec<T> {
        if let [k] = strikes {
            return vec![self.single(*k, cf, None)];
        }
        let shifts: Vec<_> = strikes.iter().map(|&k| self.shift(k)).collect();
        let (lo, hi) = self.window;
        let mut regular = shifts.iter().flatten().map(|&x| x.max_val(-hi));
        let Some(first) = regular.next() else {
            return strikes.iter().map(|&k| self.market.intrinsic(k)).collect();
        };
        let (mut min, mut max, mut count) = (first, first, 1);
        for x in regular {
            min = min.min_val(x);
            max = max.max_val(x);
            count += 1;
        }
        // Only the integer work estimate is passive. The endpoints of
        // the union and the strike phases keep all live sensitivities.
        let a = lo + min;
        let width = (hi - lo) + (max - min);
        let ratio = width.val() / (hi.val() - lo.val());
        let Some(n) = limit.terms(self.terms, ratio, count) else {
            return vec![T::from_f64(f64::NAN); strikes.len()];
        };
        let inv_width = T::one() / width;
        let step = T::from_f64(std::f64::consts::PI) * inv_width;
        let terms: Vec<_> = coefficients(cf, a, step, inv_width, n).collect();
        strikes
            .iter()
            .zip(shifts)
            .map(|(&k, x)| {
                let Some(x) = x else {
                    return self.market.intrinsic(k);
                };
                let phase = step * ((x.max_val(-hi) - min) - lo);
                let put = unit_put(terms.iter().copied(), phase, inv_width);
                self.market.price(k, x, hi, put)
            })
            .collect()
    }
}
