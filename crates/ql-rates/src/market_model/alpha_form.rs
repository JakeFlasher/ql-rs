use super::{
    CoterminalFit, CoterminalFitError, MarketModelError, TenorCurve,
    calibration::{FitMarket, finite, fraction_roots, norm},
};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::mul_ratio;
use std::cmp::Ordering;
use thiserror::Error;

/// Shape of the early swap volatility term structure at the slab **end** time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaForm {
    /// 1/(1+αt), with positive denominator.
    InverseLinear,
    /// sqrt(1+z(atan(z)−π/2)), z=αt.
    LinearHyperbolic,
}

impl AlphaForm {
    fn log_value(self, alpha: f64, t: f64) -> f64 {
        let z = alpha * t;
        let log_abs = || alpha.abs().ln() + t.ln();
        match self {
            Self::InverseLinear if z > f64::MAX / 2. => -log_abs(),
            Self::InverseLinear if z < -0.5 => -alpha.mul_add(t, 1.).ln(),
            Self::InverseLinear => -z.ln_1p(),
            Self::LinearHyperbolic if z > 8. => {
                // 1-z atan(1/z) = z^-2(1/3-z^-2/5+z^-4/7-...).
                let x = -z.recip().powi(2);
                let poly = (0..10)
                    .rev()
                    .fold(0., |p, j| 1. / (2 * j + 3) as f64 + x * p);
                0.5 * poly.ln() - log_abs()
            }
            Self::LinearHyperbolic if z < -1. => {
                0.5 * (log_abs() + (std::f64::consts::FRAC_PI_2 - z.atan() - z.recip()).ln())
            }
            Self::LinearHyperbolic if z > 1. => 0.5 * (-z * z.recip().atan()).ln_1p(),
            Self::LinearHyperbolic => 0.5 * (z * (z.atan() - std::f64::consts::FRAC_PI_2)).ln_1p(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaPolicy {
    /// Prefer the initial alpha, then the closest located feasible shape;
    /// at a fixed shape use the lower admissible early-volatility scale.
    NearestFeasible,
    /// Minimize the squared change to the original row's slab loadings.
    LeastDeformation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlphaBounds {
    pub min: f64,
    pub initial: f64,
    pub max: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AlphaFormCalibration {
    pub displacement: f64,
    pub form: AlphaForm,
    pub policy: AlphaPolicy,
    pub max_iterations: usize,
    /// Maximum absolute annual-volatility residual on the original market.
    pub vol_tolerance: f64,
    /// Subintervals explored on either side of the initial alpha.
    pub search_steps: usize,
    /// Absolute alpha bracket tolerance for bounded local refinement.
    pub alpha_tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct AlphaFormFit {
    pub alpha: Vec<f64>,
    pub fit: CoterminalFit,
}

#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum AlphaFormFitError {
    #[error(transparent)]
    Calibration(#[from] CoterminalFitError),
    #[error("bounded alpha search found no admissible fit for caplet {caplet}")]
    NoFeasibleShape { caplet: usize },
}

impl From<MarketModelError> for AlphaFormFitError {
    fn from(e: MarketModelError) -> Self {
        Self::Calibration(e.into())
    }
}

impl AlphaFormCalibration {
    /// Fit co-terminal swap and caplet quotes to a bounded shape family.
    /// Slabs through each rate's reset preserve its original total swap variance
    /// and factor directions. Caplet quotes are verified using the full frozen
    /// Jacobian, not just the adjacent-rate approximation used to choose alpha.
    pub fn fit(
        &self,
        curve: &TenorCurve<f64>,
        reset_times: &[f64],
        swap_roots: &[Vec<f64>],
        caplet_vols: &[f64],
        bounds: &[AlphaBounds],
    ) -> Result<AlphaFormFit, AlphaFormFitError> {
        if bounds.len() != reset_times.len() {
            return Err(MarketModelError::Shape.into());
        }
        if self.search_steps == 0
            || !self.alpha_tolerance.is_finite()
            || self.alpha_tolerance <= 0.
            || bounds.iter().zip(reset_times).any(|(b, &t)| {
                !b.min.is_finite()
                    || !b.initial.is_finite()
                    || !b.max.is_finite()
                    || !(b.min..=b.max).contains(&b.initial)
                    || (self.form == AlphaForm::InverseLinear && b.min.mul_add(t, 1.) <= 0.)
            })
        {
            return Err(MarketModelError::Domain.into());
        }
        let m = FitMarket::new(
            self.displacement,
            self.max_iterations,
            self.vol_tolerance,
            curve,
            reset_times,
            swap_roots,
            caplet_vols,
        )?;
        let mut alpha: Vec<_> = bounds.iter().map(|b| b.initial).collect();
        let n = reset_times.len();
        let k = m.k;
        let levels: Vec<Vec<_>> = (0..n)
            .map(|i| {
                swap_roots[..=i]
                    .iter()
                    .map(|r| norm(&r[i * k..(i + 1) * k]))
                    .collect()
            })
            .collect();
        let support = |i: usize| levels[i][..i].iter().filter(|&&s| s > 0.).take(2).count();
        let adjustable = |p: usize| {
            let i = p + 1;
            let sd = &levels[i];
            let count = support(i);
            m.w[p * n + i] != 0.
                && count > 0
                && (sd[i] > 0. || (count > 1 && bounds[i].min != bounds[i].max))
        };
        let fit = m.run(adjustable, |working| -> Result<_, AlphaFormFitError> {
            let mut roots = swap_roots.to_vec();
            for i in 1..n {
                let p = i - 1;
                let iw = &m.w[p * n..(p + 1) * n];
                let w0 = iw[i + 1..].iter().fold(iw[p], |a, b| a + b);
                let row = i * k..(i + 1) * k;
                let sd = &levels[i];
                let count = support(i);
                // No shape or scale can move this row. All its old loadings
                // remain admissible; later rows can still move the full caplet.
                if count == 0 || (count == 1 && sd[i] == 0.) {
                    continue;
                }
                let can_fit = adjustable(p);
                let total = m.totals[i];
                let unit = |x: f64| x / total;
                let mut terms = Vec::with_capacity(i * k);
                for h in 0..i {
                    for j in 0..k {
                        let m = finite(w0 * roots[h][p * k + j])?;
                        let v = if sd[h] > 0. {
                            finite(iw[i] * mul_ratio(total, swap_roots[h][i * k + j], sd[h]))?
                        } else {
                            0.
                        };
                        terms.push((m, v));
                    }
                }
                let fixed = (sd[i] == 0.).then_some(1.);
                let target = finite(working[p] * reset_times[p].sqrt())?;
                let fixed_tol = self.vol_tolerance * reset_times[p].sqrt() * 0.125;
                let direction = |a: f64| {
                    let mut q: Vec<_> = sd[..i]
                        .iter()
                        .zip(reset_times)
                        .map(|(&s, &t)| s.ln() + self.form.log_value(a, t))
                        .collect();
                    let top = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if top == f64::NEG_INFINITY {
                        q.fill(0.);
                    } else {
                        for v in &mut q {
                            *v = (*v - top).exp();
                        }
                        let den = norm(&q);
                        for v in &mut q {
                            *v /= den;
                        }
                    }
                    q
                };
                let evaluate = |a: f64| {
                    let q = direction(a);
                    let pairs: Vec<_> = terms
                        .iter()
                        .enumerate()
                        .map(|(h, &(u, v))| (u, v * q[h / k]))
                        .collect();
                    // If the caplet equation is independent of this row, pick the
                    // nearest deformation rather than an arbitrary point on the circle.
                    let projection = q.iter().zip(sd).map(|(v, s)| v * unit(*s)).sum::<f64>();
                    let den = projection.hypot(unit(sd[i]));
                    let prior = if den > 0. { projection / den } else { 0. };
                    let (candidates, miss, signed) = if !can_fit {
                        // Only the *full* frozen Jacobian prices this caplet.
                        // Preserve the requested shape rather than testing an
                        // adjacent proxy that cannot react to the row.
                        ([Some(fixed.unwrap_or(prior)), None], 0., None)
                    } else if let Some(x) = fixed {
                        // With zero final variance there is no free scale:
                        // solve the signed caplet residual in alpha instead.
                        let r = pairs
                            .iter()
                            .fold(0.0_f64, |z, (m, v)| z.hypot(x.mul_add(*v, *m)))
                            - target;
                        (
                            [(r.abs() <= fixed_tol).then_some(x), None],
                            r.abs(),
                            Some(r),
                        )
                    } else {
                        let (roots, miss) = fraction_roots(pairs, target, prior, None);
                        (roots, miss, None)
                    };
                    let mut out = Probe {
                        alpha: a,
                        x: None,
                        score: miss,
                        signed,
                    };
                    for x in candidates.into_iter().flatten() {
                        let score = match self.policy {
                            AlphaPolicy::NearestFeasible => (a - bounds[i].initial).abs(),
                            AlphaPolicy::LeastDeformation => {
                                let last = (1. - x).sqrt() * (1. + x).sqrt();
                                q.iter()
                                    .zip(sd)
                                    .fold((last - unit(sd[i])).abs(), |s, (&v, &b)| {
                                        s.hypot(x.mul_add(v, -unit(b)))
                                    })
                            }
                        };
                        if out.x.is_none()
                            || score < out.score
                            || (score == out.score && Some(x) < out.x)
                        {
                            out.x = Some(x);
                            out.score = score;
                        }
                    }
                    out
                };
                // With at most one nonzero early slab, a positive shape
                // cannot change the normalized early direction.
                let best = if count < 2 {
                    evaluate(bounds[i].initial)
                } else {
                    self.search(bounds[i], evaluate)?
                };
                let x = best
                    .x
                    .ok_or(AlphaFormFitError::NoFeasibleShape { caplet: p })?;
                alpha[i] = best.alpha;
                let mut shapes = direction(best.alpha);
                let anchor = shapes
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let unit = shapes[anchor];
                shapes.iter_mut().for_each(|s| *s *= x);
                shapes.push(((1. - x) * (1. + x)).sqrt());
                for (h, &portion) in shapes.iter().enumerate() {
                    if sd[h] > 0. {
                        // A normalized direction can vanish even when the
                        // signed loading is representable. Recover its scale
                        // from the largest early slab before projecting it.
                        if h < i && x > 0. && !portion.is_normal() {
                            let form = |j| self.form.log_value(best.alpha, reset_times[j]);
                            let factor =
                                ScaledJetCoeff::from_log_product(unit, form(h) - form(anchor))
                                    * total
                                    * x
                                    / sd[anchor];
                            for j in row.clone() {
                                roots[h][j] = finite((factor * swap_roots[h][j]).to_f64())?;
                            }
                        } else {
                            for j in row.clone() {
                                roots[h][j] =
                                    finite(mul_ratio(total * portion, swap_roots[h][j], sd[h]))?;
                            }
                        }
                    }
                }
            }
            Ok(roots)
        })?;
        Ok(AlphaFormFit { alpha, fit })
    }

    fn search(
        &self,
        b: AlphaBounds,
        eval: impl Fn(f64) -> Probe,
    ) -> Result<Probe, AlphaFormFitError> {
        let initial = eval(b.initial);
        if b.min == b.max
            || (initial.x.is_some()
                && (self.policy == AlphaPolicy::NearestFeasible || initial.score == 0.))
        {
            return Ok(initial);
        }
        let count = self
            .search_steps
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(MarketModelError::Shape)?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| MarketModelError::Shape)?;
        samples.push(eval(b.min));
        for (lo, hi) in [(b.min, b.initial), (b.initial, b.max)] {
            if lo == hi {
                continue;
            }
            for j in 1..=self.search_steps {
                let a = if j == self.search_steps {
                    hi
                } else {
                    lerp(lo, hi, j as f64 / self.search_steps as f64)
                };
                if a > samples.last().unwrap().alpha {
                    samples.push(eval(a));
                }
            }
        }
        let mut best = initial;
        let better = |a: Probe, b_: Probe| a.cmp(b_, b.initial) == Ordering::Less;
        let mut retain = |p: Probe| {
            if better(p, best) {
                best = p
            }
        };
        for &p in &samples {
            retain(p);
        }
        for pair in samples.windows(2) {
            let (mut l, mut r) = (pair[0], pair[1]);
            if let (Some(left), Some(right)) = (l.signed, r.signed)
                && left.is_sign_negative() != right.is_sign_negative()
            {
                // Refine price, not alpha: the quote can require much more
                // alpha accuracy than the shape's optimization tolerance.
                loop {
                    let x = l.alpha.midpoint(r.alpha);
                    if x == l.alpha || x == r.alpha {
                        break;
                    }
                    let p = eval(x);
                    retain(p);
                    if p.x.is_some() {
                        break;
                    }
                    if p.signed.unwrap().is_sign_negative() == left.is_sign_negative() {
                        l = p;
                    } else {
                        r = p;
                    }
                }
                continue;
            }
            if l.x.is_some() == r.x.is_some() {
                continue;
            }
            // Keep the feasible endpoint of a boundary, not the midpoint.
            while r.alpha - l.alpha > self.alpha_tolerance {
                let x = l.alpha.midpoint(r.alpha);
                if x <= l.alpha || x >= r.alpha {
                    break;
                }
                let p = eval(x);
                retain(p);
                if p.x.is_some() == l.x.is_some() {
                    l = p;
                } else {
                    r = p;
                }
            }
        }
        // Refine local minima of the attainable-range miss, too: a thin
        // feasible interval need not contain an initial grid point.
        let mut minimize = |mut l: f64, mut r: f64| {
            const FRACTION: f64 = 0.3819660112501051;
            let (mut u, mut v) = (eval(lerp(l, r, FRACTION)), eval(lerp(l, r, 1. - FRACTION)));
            retain(u);
            retain(v);
            while (r - l > self.alpha_tolerance
                || (u.signed.is_some() && u.x.is_none() && v.x.is_none()))
                && l < u.alpha
                && u.alpha < v.alpha
                && v.alpha < r
            {
                if better(u, v) {
                    r = v.alpha;
                    v = u;
                    u = eval(lerp(l, r, FRACTION));
                    retain(u);
                } else {
                    l = u.alpha;
                    u = v;
                    v = eval(lerp(l, r, 1. - FRACTION));
                    retain(v);
                }
            }
        };
        let last = samples.len() - 1;
        if last > 0 {
            minimize(samples[0].alpha, samples[1].alpha);
            if last > 1 {
                minimize(samples[last - 1].alpha, samples[last].alpha);
            }
        }
        for a in samples.windows(3) {
            if (better(a[1], a[0]) && !better(a[2], a[1]))
                || (better(a[1], a[2]) && !better(a[0], a[1]))
            {
                minimize(a[0].alpha, a[2].alpha);
            }
        }
        Ok(best)
    }
}

#[derive(Clone, Copy)]
struct Probe {
    signed: Option<f64>,
    alpha: f64,
    x: Option<f64>,
    score: f64,
}
impl Probe {
    fn cmp(self, other: Self, initial: f64) -> Ordering {
        other
            .x
            .is_some()
            .cmp(&self.x.is_some())
            .then(self.score.total_cmp(&other.score))
            .then(
                (self.alpha - initial)
                    .abs()
                    .total_cmp(&(other.alpha - initial).abs()),
            )
            .then(self.alpha.total_cmp(&other.alpha))
    }
}
fn lerp(lo: f64, hi: f64, w: f64) -> f64 {
    if lo.signum() == hi.signum() {
        (hi - lo).mul_add(w, lo)
    } else {
        (1. - w) * lo + w * hi
    }
}
