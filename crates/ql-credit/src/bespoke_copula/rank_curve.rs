//! Rank loss along affine cumulative marginal hazards. Conditional on issuer i
//! crossing, its *own* marginal increment multiplies the Palm predecessor count.
use super::{
    BespokeCopulaError as E, ConditionalScenario, FactorCopulaFamily as Family,
    build_fixed_scenarios, expm1_over_x_ad, inv_student_t_cdf_exact, rank_cash_interval,
    resolve_loadings, student_t_cdf_exact,
};
use ql_ad::Real;
use ql_math::{
    inv_norm_cdf_f64,
    quadrature::{GaussLegendreRule, gauss_legendre},
    try_inv_norm_cdf,
};
fn invalid() -> E {
    E::InvalidInput("invalid continuous marginal-hazard rank interval")
}
fn failed() -> E {
    E::SolverFailed("continuous rank integration failed its numerical control".into())
}
fn finite<T: Real>(v: T) -> Result<T, E> {
    v.all_lanes_finite().then_some(v).ok_or_else(failed)
}
fn zero<T: Real>(v: T) -> bool {
    v.val() == 0. && !v.has_nonzero_derivative_lanes()
}
struct Hazards<'a, T: Real> {
    start: &'a [T],
    change: Vec<T>,
}
impl<T: Real> Hazards<'_, T> {
    fn marginal(&self, i: usize, u: f64) -> (T, T) {
        let s = T::one() - self.start[i];
        let x = -self.change[i] * u;
        (self.start[i] + s * (-x.exp_m1()), s * x.exp())
    }
}
struct Rules {
    low: GaussLegendreRule,
    high: GaussLegendreRule,
}
impl Rules {
    fn integral<T: Real, F: FnMut(f64) -> Result<T, E>>(
        &self,
        cuts: &[f64],
        mut f: F,
        rtol: f64,
    ) -> Result<T, E> {
        let mut quad = |a: f64, b: f64, r: &GaussLegendreRule| -> Result<T, E> {
            let h = (b - a) * 0.5;
            let mut v = T::zero();
            for (&z, &w) in r.nodes().iter().zip(r.weights()) {
                v += f((a + h) + h * z)? * w;
            }
            finite(v * h)
        };
        let mut todo = Vec::new();
        let mut rough = 0.;
        for c in cuts.windows(2) {
            let pr = quad(c[0], c[1], &self.high)?;
            rough += pr.val().abs();
            todo.push((c[0], c[1], pr, 0));
        }
        let mut sum = T::zero();
        while let Some((a, b, v, d)) = todo.pop() {
            let old = quad(a, b, &self.low)?;
            let tol = rtol * (v.val().abs() + rough * (b - a) / (cuts[cuts.len() - 1] - cuts[0]))
                + f64::from_bits(64);
            if (old.val() - v.val()).abs() <= tol {
                sum += v;
                continue;
            }
            let m = (a + b) * 0.5;
            if d >= 24 || m == a || m == b {
                return Err(failed());
            }
            todo.push((m, b, quad(m, b, &self.high)?, d + 1));
            todo.push((a, m, quad(a, m, &self.high)?, d + 1));
        }
        finite(sum)
    }
}
fn quant<T: Real>(p: T, s: T) -> Result<T, E> {
    let v = if p.val() <= 0.5 {
        try_inv_norm_cdf(p)
    } else {
        try_inv_norm_cdf(s).map(core::ops::Neg::neg)
    };
    v.map_err(|_| failed())
}
fn predecessor<T: Real>(a: &[(T, T, T)], k: usize, y: f64, v: &mut [T]) -> T {
    v.fill(T::zero());
    v[0] = T::one();
    for (j, &(offset, slope, den)) in a.iter().enumerate() {
        let z = (offset - slope * y) / den;
        let (p, s) = (z.norm_cdf(), (-z).norm_cdf());
        for l in (1..k.min(j + 2)).rev() {
            v[l] = s.mul_add(v[l], p * v[l - 1]);
        }
        v[0] *= s;
    }
    v[k - 1]
}
struct Normal<T> {
    beta: Vec<T>,
    id: Vec<T>,
    rule: Rules,
}
impl<T: Real> Normal<T> {
    fn before(&self, i: usize, th: &[Option<T>], k: usize) -> Result<T, E> {
        let zi = th[i].ok_or_else(failed)?;
        let bi = self.beta[i];
        let di = self.id[i];
        let other: Vec<_> = th
            .iter()
            .enumerate()
            .filter_map(|(j, &z)| {
                z.filter(|_| j != i)
                    .map(|z| (z - self.beta[j] * bi * zi, self.beta[j] * di, self.id[j]))
            })
            .collect();
        if k > other.len() + 1 {
            return Ok(T::zero());
        }
        if other.len() == 1 {
            let (o, s, d) = other[0];
            let x = o / (s * s + d * d).sqrt();
            return finite(if k == 1 {
                (-x).norm_cdf()
            } else {
                x.norm_cdf()
            });
        }
        // Two remaining names reduce to a bivariate normal. For a very
        // small joint mass use the positive posterior integral below: the
        // correlation-CDF formula can lose a small difference in the wings.
        if let [(a, b, d), (c, e, f)] = other[..] {
            let v = (b * b + d * d).sqrt();
            let w = (e * e + f * f).sqrt();
            let (x, y, r) = (a / v, c / w, (b / v) * (e / w));
            let p = match k {
                1 => ql_math::bivariate_normal_cdf(-x, -y, r),
                2 => {
                    ql_math::bivariate_normal_cdf(-x, y, -r)
                        + ql_math::bivariate_normal_cdf(x, -y, -r)
                }
                _ => ql_math::bivariate_normal_cdf(x, y, r),
            };
            if p.val() > 1e-4 && p.val() <= 1. + 1e-14 && p.all_lanes_finite() {
                return Ok(p);
            }
        }
        let mut pmf = vec![T::zero(); k];
        if other.iter().all(|v| zero(v.1)) {
            return finite(predecessor(&other, k, 0., &mut pmf));
        }
        let mut cuts = vec![-39., -28., -18., -10., -5., 0., 5., 10., 18., 28., 39.];
        for &(o, b, d) in &other {
            if b.val() != 0. {
                for z in [-12., -6., -3., 0., 3., 6., 12.] {
                    let x = (o.val() - d.val() * z) / b.val();
                    if x.abs() < 39. {
                        cuts.push(x)
                    }
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        self.rule.integral(
            &cuts,
            |y| Ok(predecessor(&other, k, y, &mut pmf) * y.norm_pdf()),
            3e-12,
        )
    }
    // Almost collinear pairs can move an exercise region through a very small
    // time interval. Locate conditional tail contours rather than rely solely
    // on two quadratures agreeing at a few time nodes.
    fn time_cuts(&self, h: &Hazards<'_, T>) -> Vec<f64> {
        let mut cuts = vec![0., 1.];
        let z = |i, w: f64| {
            let (p, s) = h.marginal(i, w.powi(4));
            if p.val() <= 0. {
                f64::NEG_INFINITY
            } else if p.val() < 0.5 {
                inv_norm_cdf_f64(p.val())
            } else {
                -inv_norm_cdf_f64(s.val())
            }
        };
        for i in 0..self.beta.len() {
            for j in 0..self.beta.len() {
                let r = self.beta[i].val() * self.beta[j].val();
                if j == i || r.abs() < 0.97 || zero(h.change[i]) {
                    continue;
                }
                let sd = ((1. - r) * (1. + r)).sqrt();
                let score = |w: f64| (z(j, w) - r * z(i, w)) / sd;
                add_cuts(&mut cuts, h, i, j, score);
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        cuts
    }
}
fn add_cuts<T: Real>(
    cuts: &mut Vec<f64>,
    h: &Hazards<'_, T>,
    i: usize,
    j: usize,
    score: impl Fn(f64) -> f64,
) {
    let mut probes = vec![1e-16, 0.01, 0.08, 0.25, 0.5, 0.75, 1.];
    let dh = h.change[i].val() - h.change[j].val();
    if dh != 0. {
        let t = ((-h.start[i].val()).ln_1p() - (-h.start[j].val()).ln_1p()) / dh;
        if t > 0. && t < 1. {
            probes.push(t.sqrt().sqrt());
        }
    }
    probes.sort_by(f64::total_cmp);
    probes.dedup();
    for w in probes.windows(2) {
        let (l, h) = (w[0], w[1]);
        let (fl, fh) = (score(l), score(h));
        for target in [-32., -12., -6., -2., 0., 2., 6., 12., 32.] {
            if (fl < target && target < fh) || (fh < target && target < fl) {
                let (mut a, mut b) = (l, h);
                for _ in 0..56 {
                    let m = (a + b) * 0.5;
                    if (score(m) < target) == (fl < target) {
                        a = m
                    } else {
                        b = m
                    }
                }
                cuts.push((a + b) * 0.5);
            }
        }
    }
}
fn two_cuts<T: Real>(cop: &Family<T>, h: &Hazards<'_, T>) -> Result<Vec<f64>, E> {
    let mut cuts = vec![0., 1.];
    for i in 0..2 {
        let j = 1 - i;
        match cop {
            Family::StudentT {
                loadings,
                df_market,
            } => {
                let bs = resolve_loadings(loadings, 2)?;
                let r = bs[0].val() * bs[1].val();
                if r.abs() > 0.97 {
                    let nu = *df_market;
                    add_cuts(&mut cuts, h, i, j, |w| {
                        let u = w.powi(4);
                        let x = super::inv_student_t_cdf_f64(h.marginal(i, u).0.val(), nu);
                        let y = super::inv_student_t_cdf_f64(h.marginal(j, u).0.val(), nu);
                        (y - r * x) / (((1. - r) * (1. + r)) * ((nu + x * x) / (nu + 1.))).sqrt()
                    });
                }
            }
            Family::Clayton { theta } if theta.val() > 20. => {
                add_cuts(&mut cuts, h, i, j, |w| {
                    let u = w.powi(4);
                    theta.val() * (h.marginal(i, u).0.val().ln() - h.marginal(j, u).0.val().ln())
                });
            }
            _ => {}
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    Ok(cuts)
}
fn bivariate<T: Real>(cop: &Family<T>, p: T, q: T, k: usize) -> Result<T, E> {
    let logp = match cop {
        Family::Clayton { theta } => {
            if theta.val() < 0. || !theta.all_lanes_finite() {
                return Err(invalid());
            }
            // CDF of the other uniform given U_i=p. Retain theta derivatives at independence.
            let t = *theta;
            let z = -q.ln();
            if t.val() > 0.01 {
                let log_x = t * (p.ln() - q.ln()) + (-(-t * z).exp_m1()).ln();
                let l = if log_x.val() > 0. {
                    log_x + (-log_x).exp().ln_1p()
                } else {
                    log_x.exp().ln_1p()
                };
                -(T::one() + T::one() / t) * l
            } else {
                let b = (t * (p.ln() - q.ln())).exp() * z * expm1_over_x_ad(-t * z);
                let x = t * b;
                let l = if x.val().abs() < 1e-5 {
                    T::one() + x * (x * (T::from_f64(1. / 3.) - x * 0.25) - 0.5)
                } else {
                    x.ln_1p() / x
                };
                -(T::one() + t) * b * l
            }
        }
        Family::StudentT {
            df_market,
            loadings,
        } => {
            let b = resolve_loadings(loadings, 2)?;
            let r = b[0] * b[1];
            let nu = *df_market;
            if !nu.is_finite() || nu <= 2. {
                return Err(invalid());
            }
            let i = inv_student_t_cdf_exact(p, nu)?;
            let j = inv_student_t_cdf_exact(q, nu)?;
            let x = (j - r * i)
                / (((T::one() - r) * (T::one() + r)) * ((i * i + nu) / (nu + 1.))).sqrt();
            return finite(student_t_cdf_exact(if k == 1 { -x } else { x }, nu + 1.));
        }
        _ => unreachable!(),
    };
    finite(if k == 1 { -logp.exp_m1() } else { logp.exp() })
}
pub(super) fn loss<T: Real>(
    q0: &[T],
    q1: &[T],
    cop: &Family<T>,
    k: usize,
    lgd: &[T],
) -> Result<T, E> {
    let n = q1.len();
    if n == 0
        || q0.len() != n
        || lgd.len() != n
        || k == 0
        || k > n
        || lgd.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
        || q0.iter().zip(q1).any(|(a, b)| {
            !a.all_lanes_finite()
                || !b.all_lanes_finite()
                || a.val() < 0.
                || b.val() < a.val()
                || b.val() >= 1.
        })
        || matches!(cop, Family::MarshallOlkin { .. })
    {
        return Err(invalid());
    }
    if matches!(cop,Family::StudentT{df_market,..} if !df_market.is_finite() || *df_market<=2.)
        || matches!(cop,Family::Clayton{theta} if !theta.all_lanes_finite() || theta.val()<0.)
    {
        return Err(invalid());
    }
    if n == 1 {
        return finite((q1[0] - q0[0]) * lgd[0]);
    }
    let h = Hazards {
        start: q0,
        change: q0
            .iter()
            .zip(q1)
            .map(|(&a, &b)| ((b - a) / (T::one() - b)).ln_1p())
            .collect(),
    };
    if h.change.iter().all(|v| zero(*v)) {
        return Ok(T::zero());
    }
    let rules = || Rules {
        low: gauss_legendre(8),
        high: gauss_legendre(16),
    };
    let normal = if let Family::Gaussian { loadings } = cop {
        let beta = resolve_loadings(loadings, n)?;
        let id = beta
            .iter()
            .map(|&b| ((T::one() - b) * (T::one() + b)).sqrt())
            .collect();
        Some(Normal {
            beta,
            id,
            rule: rules(),
        })
    } else {
        None
    };
    if normal.is_none()
        && !(n == 2 && matches!(cop, Family::StudentT { .. } | Family::Clayton { .. }))
    {
        return finite_factor(&h, q1, cop, k, lgd);
    }
    let cuts = if let Some(c) = &normal {
        c.time_cuts(&h)
    } else {
        two_cuts(cop, &h)?
    };
    let value = rules().integral(
        &cuts,
        |w| {
            let u = w.powi(4);
            let ps: Vec<_> = (0..n).map(|i| h.marginal(i, u)).collect();
            let thresholds = if normal.is_some() {
                ps.iter()
                    .map(|&(p, s)| {
                        if p.val() == 0. {
                            Ok(None)
                        } else {
                            quant(p, s).map(Some)
                        }
                    })
                    .collect::<Result<Vec<_>, E>>()?
            } else {
                vec![]
            };
            let mut total = T::zero();
            for i in 0..n {
                if !zero(h.change[i]) && !zero(lgd[i]) {
                    let cond = if let Some(c) = &normal {
                        c.before(i, &thresholds, k)?
                    } else if ps[1 - i].0.val() == 0. {
                        if k == 1 { T::one() } else { T::zero() }
                    } else {
                        bivariate(cop, ps[i].0, ps[1 - i].0, k)?
                    };
                    total += lgd[i] * h.change[i] * ps[i].1 * cond;
                }
            }
            finite(total * (4. * w.powi(3)))
        },
        5e-10,
    )?;
    (value.val() >= 0.).then_some(value).ok_or_else(failed)
}
// The same factors must be held fixed over the whole hazard interpolation.
// Under the finite factor rule, a chord integrates exactly for its
// interpolated conditional probabilities. Refine *the physical hazard path*
// and test successive extrapolations; never call a one-chord result exact.
fn finite_factor<T: Real>(
    h: &Hazards<'_, T>,
    q1: &[T],
    cop: &Family<T>,
    k: usize,
    lgd: &[T],
) -> Result<T, E> {
    if matches!(cop,Family::Clayton{theta} if theta.val()<=1e-14 && theta.has_nonzero_derivative_lanes())
    {
        return Err(invalid());
    }
    let snap = |w: f64| -> Result<Vec<ConditionalScenario<T>>, E> {
        let q = if w == 0. {
            h.start.to_vec()
        } else if w == 1. {
            q1.to_vec()
        } else {
            (0..q1.len()).map(|i| h.marginal(i, w.powi(4)).0).collect()
        };
        let out = build_fixed_scenarios(&q, cop)?;
        for (i, &v) in q.iter().enumerate() {
            let small = v.val().min(1. - v.val());
            let mass = out
                .iter()
                .map(|s| {
                    let p = s.cond_probs[i].val();
                    s.weight.val() * (if v.val() < 0.5 { p } else { 1. - p })
                })
                .sum::<f64>();
            if !mass.is_finite()
                || (mass - small).abs()
                    > 2e-7 * small
                        + 2e-13 * (q1[i].val() - h.start[i].val())
                        + 8. * f64::EPSILON * v.val()
                        + f64::from_bits(32)
            {
                return Err(failed());
            }
        }
        Ok(out)
    };
    let rule = gauss_legendre(lgd.len().div_ceil(2));
    let mut prev = None;
    let mut ext = None;
    for power in 0..=10 {
        let n = 1usize << power;
        let mut left = snap(0.)?;
        let mut val = T::zero();
        for i in 1..=n {
            let right = snap(i as f64 / n as f64)?;
            val += rank_cash_interval(Some(&left), &right, lgd, k, Some(&rule)).2;
            left = right;
        }
        finite(val)?;
        if let Some(last) = prev {
            let r: T = val + (val - last) / 3.;
            if let Some(old) = ext {
                let d: T = r - old;
                if power >= 3
                    && r.val() >= 0.
                    && d.val().abs() <= (2e-8 * r.val() + f64::from_bits(32))
                {
                    return finite(r);
                }
            }
            ext = Some(r);
        }
        prev = Some(val);
    }
    Err(failed())
}
