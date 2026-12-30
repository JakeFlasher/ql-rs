//! Static Gaussian large-homogeneous-pool layer risk in original pool units.
use crate::TrancheError;
use ql_ad::Real;
use ql_math::{inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio};

const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
type Result<T> = std::result::Result<T, TrancheError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossTail {
    Strict,
    Inclusive,
}

#[derive(Debug, Clone, Copy)]
pub struct GaussianLhpLossLaw {
    pd: f64,
    lgd: f64,
    rho: f64,
    probit: f64,
}

fn probability(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}

fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let hi = x + y;
    let b = hi - x;
    (hi, (x - (hi - b)) + (y - b))
}

pub(crate) fn log_sf(z: f64) -> f64 {
    normal_log_cdf(-z)
}

pub(crate) fn probit(p: f64) -> f64 {
    if p == 0. {
        f64::NEG_INFINITY
    } else if p == 1. {
        f64::INFINITY
    } else if p <= 0.5 {
        inv_norm_cdf_f64(p)
    } else {
        -inv_norm_cdf_f64(1. - p)
    }
}
pub(crate) fn cut_probit(g: f64, hi: f64, lo: f64) -> f64 {
    let lower = |a: f64, b: f64| {
        let q = (a + b) / g;
        let mut z = probit(q);
        if q.is_subnormal() {
            // q itself has lost relative resolution. Retain the actual log
            // ratio via a scaled division residual, then refine its probit.
            let sc = 2.0_f64.powi(512);
            let d = (-g).mul_add(q * sc, a * sc) + b * sc;
            let lq = q.ln() + (d / ((q * sc) * g)).ln_1p();
            for _ in 0..2 {
                z -= (normal_log_cdf(z) - lq) * normal_mills_ratio(-z);
            }
        }
        z
    };
    if hi <= g * 0.5 {
        lower(hi, lo)
    } else {
        -lower(g - hi, -lo)
    }
}

// (Φ(a+h)−Φ(a))/φ(a), by integrating exp(−ah t−h²t²/2) on [0,1].
// Used only for |h|(1+|a|)<0.2.
pub(crate) fn local_increment<T: Real>(a: T, h: T) -> T {
    let (x, y) = (-a * h, -h * h);
    let (mut last, mut cur) = (T::one(), x);
    let mut s = T::one() + x * 0.5;
    for n in 2..=18 + T::derivative_order() {
        let v = x.mul_add(cur, y * last) / n as f64;
        s += v / ((n + 1) as f64);
        last = cur;
        cur = v;
    }
    h * s
}
fn local_inverse<T: Real>(a: T, v: T) -> T {
    let mut h = v;
    for _ in 0..3.max(T::newton_lift_steps()) {
        h += (v - local_increment(a, h)) / (-h * (a + h * 0.5)).exp();
    }
    h
}

// Near perfect correlation even rounding sqrt(rho) can change which tranche
// is hit. Invert the small probability gap before dividing by sqrt(1−rho).
pub(crate) fn complementary_threshold<T: Real>(
    pd: T,
    alpha: T,
    base: T,
    z: T,
    r: T,
    s: T,
) -> Option<T> {
    if r.val() < 0.9 || (base.val() + z.val()).abs() * (1. + z.val().abs()) >= 0.05 {
        return None;
    }
    let gap = if alpha.val() >= 0.5 {
        pd - (T::one() - alpha)
    } else if pd.val() >= 0.5 {
        alpha - (T::one() - pd)
    } else {
        (pd - 0.5) + (alpha - 0.5)
    };
    let dz = local_inverse(-z, gap / z.norm_pdf());
    Some(dz / s - z * s / (T::one() + r))
}

/// Systematic-factor cut at a two-part portfolio strike hi+lo. Parameters
/// are nondegenerate. Infinite cuts at the endpoints are intentional.
pub(crate) fn factor_cut(p: f64, a: f64, g: f64, rho: f64, hi: f64, lo: f64) -> f64 {
    let (k, e) = two_sum(hi, lo);
    if k < 0. || (k == 0. && e <= 0.) {
        return f64::NEG_INFINITY;
    }
    if k > g || (k == g && e >= 0.) {
        return f64::INFINITY;
    }
    // Scale rare probabilities before the FMA so even a below-subnormal
    // K−gp residual can still locate a finite systematic-factor threshold.
    let sc = if p < 1e-260 { 2.0_f64.powi(512) } else { 1.0 };
    let gap = (-g).mul_add(p * sc, k * sc) + e * sc;
    let v = (gap / (p.min(1. - p) * sc)) / g * normal_mills_ratio(a.abs());
    let r = rho.sqrt();
    let s = (1. - rho).sqrt();
    if v.abs() * (1. + a.abs()) < 0.1 {
        s * (local_inverse(a, v) / r) - a * (r / (1. + s))
    } else {
        s.mul_add(cut_probit(g, k, e), -a) / r
    }
}

/// Difference of the two probits on lo/g and hi/g, including narrow bands.
pub(crate) fn lhp_quantile_span(g: f64, lo: f64, hi: f64) -> f64 {
    if lo == hi {
        return 0.;
    }
    if lo == 0. || hi == g {
        return f64::INFINITY;
    }
    let a = cut_probit(g, lo, 0.);
    let v = (hi - lo) / lo.min(g - lo) * normal_mills_ratio(a.abs());
    if v.abs() * (1. + a.abs()) < 0.1 {
        local_inverse(a, v)
    } else {
        cut_probit(g, hi, 0.) - a
    }
}

impl GaussianLhpLossLaw {
    /// rho is the latent asset correlation, not the factor loading.
    pub fn new(pd: f64, recovery: f64, rho: f64) -> Result<Self> {
        if ![pd, recovery, rho].into_iter().all(probability) {
            return Err(TrancheError::Domain);
        }
        Ok(Self {
            pd,
            lgd: 1. - recovery,
            rho,
            probit: probit(pd),
        })
    }

    fn width(&self, a: f64, d: f64) -> Result<f64> {
        if !probability(a) || !probability(d) || d < a {
            return Err(TrancheError::Domain);
        }
        Ok((d.min(self.lgd) - a).max(0.))
    }

    fn point(&self, a: f64, w: f64) -> Option<f64> {
        if w == 0. || self.pd == 0. {
            Some(0.)
        } else if self.pd == 1. {
            Some(w)
        } else if self.rho == 0. {
            Some(self.lgd.mul_add(self.pd, -a).clamp(0., w))
        } else {
            None
        }
    }

    /// Probability that the layer loss is > (or ≥) the amount threshold.
    /// Amounts, including threshold, are fractions of original pool face.
    pub fn tail_probability(
        &self,
        a: f64,
        d: f64,
        threshold: f64,
        boundary: LossTail,
    ) -> Result<f64> {
        let w = self.width(a, d)?;
        if !threshold.is_finite() {
            return Err(TrancheError::Domain);
        }
        let inclusive = boundary == LossTail::Inclusive;
        if let Some(y) = self.point(a, w) {
            return Ok(f64::from(if inclusive {
                y >= threshold
            } else {
                y > threshold
            }));
        }
        if threshold < 0. || (threshold == 0. && inclusive) {
            return Ok(1.);
        }
        if threshold > w || (threshold == w && !inclusive) {
            return Ok(0.);
        }
        if self.rho == 1. {
            return Ok(self.pd);
        }
        let (hi, lo) = if threshold == w {
            (d.min(self.lgd), 0.)
        } else {
            (a, threshold)
        };
        let cut = factor_cut(self.pd, self.probit, self.lgd, self.rho, hi, lo);
        Ok((-cut).norm_cdf())
    }

    /// Generalized inverse of the tranche-loss CDF. At zero/one return the
    /// essential infimum/supremum rather than an artificial percentile.
    pub fn quantile(&self, a: f64, d: f64, confidence: f64) -> Result<f64> {
        let w = self.width(a, d)?;
        if !probability(confidence) {
            return Err(TrancheError::Domain);
        }
        if let Some(y) = self.point(a, w) {
            return Ok(y);
        }
        if confidence == 0. {
            return Ok(0.);
        }
        if confidence == 1. {
            return Ok(w);
        }
        if self.rho == 1. {
            // Compare on the side where subtraction from one is exact.
            let high = if self.pd < 0.5 {
                confidence > 0.5 && 1. - confidence < self.pd
            } else {
                confidence > 1. - self.pd
            };
            return Ok(if high { w } else { 0. });
        }
        let layer = FactorLayer::new(*self, a, d, w);
        Ok(layer.value(probit(confidence), Some(confidence)))
    }

    /// Mean loss in the top (1−confidence) probability mass. This takes only
    /// the required fraction of an atom at VaR; it does not condition on Y>VaR.
    pub fn expected_shortfall(&self, a: f64, d: f64, confidence: f64) -> Result<f64> {
        let w = self.width(a, d)?;
        if !probability(confidence) {
            return Err(TrancheError::Domain);
        }
        if let Some(y) = self.point(a, w) {
            return Ok(y);
        }
        if confidence == 1. {
            return Ok(w);
        }
        let tail = 1. - confidence;
        if self.rho == 1. {
            return Ok(w * (self.pd / tail).min(1.));
        }
        if confidence == 0. && a == 0. && d >= self.lgd {
            return Ok(self.lgd * self.pd);
        }
        let l = FactorLayer::new(*self, a, d, w);
        let z = probit(confidence);
        let minimum = l.value(z, Some(confidence));
        if minimum == w {
            return Ok(w);
        }
        let log_tail = (-confidence).ln_1p();
        if l.s < 1e-3 {
            let bounds = [l.xa, cut_probit(self.lgd, d.min(self.lgd), 0.)];
            let avg = conditional_log_mean(bounds, self.probit, l.r, l.s, z, log_tail)?;
            return Ok((w * avg.exp()).clamp(minimum, w));
        }
        let lower = z.max(l.floor).max(-42.);
        let upper = l.cap.min(42.);
        // At |Z|>42 the unconditional omitted mass is <1e-385;
        // dividing by even 2^-53 still leaves it below the smallest f64.
        let mut total = w.ln() + log_sf(l.cap) - log_tail;
        if total.exp() == (w.ln() + log_sf(z.max(l.floor)) - log_tail).exp() {
            return Ok(total.exp().min(w));
        }
        if lower < upper {
            let mut cuts = vec![lower, upper];
            let mut split = |x: f64| {
                if lower < x && x < upper {
                    cuts.push(x);
                }
            };
            for j in -20..=20 {
                split(2. * f64::from(j));
            }
            // Resolve the narrow conditional-normal transition as rho→1.
            for x in [
                -40., -32., -24., -16., -12., -8., -4., -2., 0., 2., 4., 8., 12., 16., 24., 32.,
                40.,
            ] {
                split(l.s.mul_add(x, -self.probit) / l.r);
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup();
            for c in cuts.windows(2) {
                let peak = 0.0_f64.clamp(c[0], c[1]);
                let upper_log = l.log_value(c[1]) + (c[1] - c[0]).ln()
                    - (0.5 * peak) * peak
                    - LOG_SQRT_2PI
                    - log_tail;
                if upper_log > -780. {
                    total = log_add(
                        total,
                        log_panel(
                            &|x| l.log_value(x) - (0.5 * x) * x - LOG_SQRT_2PI - log_tail,
                            c[0],
                            c[1],
                            0,
                        )?,
                    );
                }
            }
        }
        let loss = total.exp();
        let ulp_floor = f64::from_bits(2);
        if !loss.is_finite()
            || loss - w > (2e-11 * w).max(ulp_floor)
            || minimum - loss > (2e-11 * minimum).max(ulp_floor)
        {
            return Err(TrancheError::Numerical);
        }
        Ok(loss.clamp(minimum, w))
    }
}

struct FactorLayer {
    law: GaussianLhpLossLaw,
    a: f64,
    w: f64,
    r: f64,
    s: f64,
    floor: f64,
    cap: f64,
    xa: f64,
}
impl FactorLayer {
    fn new(law: GaussianLhpLossLaw, a: f64, d: f64, w: f64) -> Self {
        let cut = |k| factor_cut(law.pd, law.probit, law.lgd, law.rho, k, 0.);
        Self {
            law,
            a,
            w,
            r: law.rho.sqrt(),
            s: (1. - law.rho).sqrt(),
            floor: cut(a),
            cap: cut(d.min(law.lgd)),
            xa: cut_probit(law.lgd, a, 0.),
        }
    }
    fn value(&self, z: f64, confidence: Option<f64>) -> f64 {
        let Self {
            law,
            a,
            w,
            r,
            s,
            xa,
            ..
        } = *self;
        let local = confidence
            .and_then(|alpha| complementary_threshold(law.pd, alpha, law.probit, z, r, s));
        let (x, da, dp) = if let Some(x) = local {
            (x, x - xa, x - law.probit)
        } else {
            if z <= self.floor {
                return 0.;
            }
            if z >= self.cap {
                return w;
            }
            (
                r.mul_add(z, law.probit) / s,
                (z - self.floor) * (r / s),
                (r / s) * (z + law.probit * r / (1. + s)),
            )
        };
        // The small difference in CDFs near attachment is a normal mass.
        let v = if local.is_some() && x.abs() < 0.1 {
            let from_median = Real::erf(x * std::f64::consts::FRAC_1_SQRT_2) * 0.5;
            law.lgd.mul_add(from_median, law.lgd.mul_add(0.5, -a))
        } else if a > 0. && da.abs() * (1. + xa.abs()) < 0.1 {
            (law.lgd * xa.norm_pdf()) * local_increment(xa, da)
        } else if dp.abs() * (1. + law.probit.abs()) < 0.1 {
            (law.lgd * law.probit.norm_pdf())
                .mul_add(local_increment(law.probit, dp), law.lgd.mul_add(law.pd, -a))
        } else if x > 0. {
            (-law.lgd).mul_add((-x).norm_cdf(), law.lgd - a)
        } else {
            law.lgd.mul_add(x.norm_cdf(), -a)
        };
        v.clamp(0., w)
    }
    fn log_value(&self, z: f64) -> f64 {
        if z <= self.floor {
            return f64::NEG_INFINITY;
        }
        if z >= self.cap {
            return self.w.ln();
        }
        let x = self.r.mul_add(z, self.law.probit) / self.s;
        let g = self.law.lgd;
        if self.a == 0. {
            return self.w.ln().min(g.ln() + log_sf(-x));
        }
        let v = self.value(z, None);
        if v.is_normal() {
            return v.ln();
        }
        // Subnormal layer amounts must not turn into a staircase *before*
        // the quadrature. Recover the local normal mass directly in log units.
        let dx = (z - self.floor) * (self.r / self.s);
        if dx * (1. + self.xa.abs()) < 0.1 {
            (g.ln() - 0.5 * self.xa * self.xa - LOG_SQRT_2PI + local_increment(self.xa, dx).ln())
                .min(self.w.ln())
        } else {
            log_excess(x, g, self.a, g - self.a).min(self.w.ln())
        }
    }
}
// log(g Phi(x) - a) for a positive ramp too small to round directly.
pub(crate) fn log_excess(x: f64, g: f64, a: f64, upper: f64) -> f64 {
    let (big, small) = if x <= 0. {
        (g.ln() + log_sf(-x), a.ln())
    } else {
        (upper.ln(), g.ln() + log_sf(x))
    };
    if small >= big {
        f64::NEG_INFINITY
    } else {
        big + (-(small - big).exp_m1()).ln()
    }
}

// Near unit correlation a whole conditional-normal transition can lie
// inside a few ulps of the common factor. Integrate the capped tail probability
// over strike, using u = Phi^-1(strike / LGD) and its Gaussian density.
// The ratio also handles adjacent strikes whose probits almost coincide.
pub(crate) fn conditional_log_mean(
    [lo, hi]: [f64; 2],
    a: f64,
    r: f64,
    s: f64,
    z: f64,
    log_tail: f64,
) -> Result<f64> {
    let tail = |u: f64| (log_sf(s.mul_add(u, -a) / r) - log_tail).min(0.);
    if lo >= hi {
        return Ok(tail(lo));
    }
    // For s < 10^-3 and finite p, |d log(tail)/du| < .04 on [-72,72].
    // Outside 12 standard deviations of the density peak within the
    // interval, the omitted share is below 10^-29 even with this tilt.
    let peak = 0_f64.clamp(lo, hi);
    let (l, h) = (lo.max(peak - 12.), hi.min(peak + 12.));
    let split = (r.mul_add(z, a) / s).clamp(l, h);
    let density = |u: f64| -0.5 * u * u;
    let (mut value, mut total) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (x, y) in [(l, split), (split, h)] {
        let n = ((y - x) * 0.5).ceil() as usize;
        for i in 0..n {
            let at = |i| x + (y - x) * (i as f64 / n as f64);
            let (left, right) = (at(i), at(i + 1));
            value = log_add(value, log_panel(&|u| density(u) + tail(u), left, right, 0)?);
            total = log_add(total, log_panel(&density, left, right, 0)?);
        }
    }
    Ok((value - total).min(0.))
}

pub(crate) fn log_add(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    if hi == f64::NEG_INFINITY {
        hi
    } else {
        hi + (a.min(b) - hi).exp().ln_1p()
    }
}

// Scale each positive quadrature sum before exponentiation, so a conditional
// ES need not round through zero just because its unconditional numerator does.
pub(crate) fn log_panel(f: &impl Fn(f64) -> f64, a: f64, b: f64, depth: u8) -> Result<f64> {
    let half = (b - a) * 0.5;
    let mid = a.midpoint(b);
    let eval = |order| {
        let q = ql_math::quadrature::gauss_legendre(order);
        let mut exps = [0.0; 32];
        let mut scale = f64::NEG_INFINITY;
        for (i, &node) in q.nodes().iter().enumerate() {
            exps[i] = f(half.mul_add(node, mid));
            if exps[i].is_nan() || exps[i] == f64::INFINITY {
                return Err(TrancheError::Numerical);
            }
            scale = scale.max(exps[i]);
        }
        if scale == f64::NEG_INFINITY {
            return Ok(scale);
        }
        let sum = q
            .weights()
            .iter()
            .zip(exps)
            .map(|(&w, v)| w * (v - scale).exp())
            .sum::<f64>();
        Ok(half.ln() + scale + sum.ln())
    };
    let coarse = eval(16)?;
    let fine = eval(32)?;
    if coarse == fine
        || (coarse - fine).abs() < 4e-12
        || (b - a) <= 64. * f64::EPSILON * mid.abs().max(1.)
    {
        return Ok(fine);
    }
    if depth == 20 {
        return Err(TrancheError::Numerical);
    }
    Ok(log_add(
        log_panel(f, a, mid, depth + 1)?,
        log_panel(f, mid, b, depth + 1)?,
    ))
}
