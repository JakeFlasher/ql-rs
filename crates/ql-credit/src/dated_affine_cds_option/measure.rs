//! Law of a surviving raw CIR state (the Laplace transform is the killed
//! semigroup), represented as a positive Poisson mixture of gamma measures.
use super::{AffineCdsOptionError as E, CirIntensity, Result, Wide, finite};
use ql_math::{lgamma_f64, quadrature::gauss_legendre, try_incomplete_gamma_pq_f64};

#[derive(Clone, Copy)]
struct Component {
    index: usize,
    shape: f64,
    w: f64,
    lg: f64,
}
pub(super) enum ExerciseLaw {
    Point { state: f64, omitted: f64 },
    Random(Mixture),
}
pub(super) struct Mixture {
    scale: f64,
    parts: Vec<Component>,
    log_poisson: f64,
    limit: usize,
    pub atom: f64,
    pub hi: f64,
    pub missing: f64,
}
impl ExerciseLaw {
    pub fn new(
        p: CirIntensity,
        x: f64,
        d: f64,
        b: Wide,
        bp: Wide,
        tol: f64,
        budget: usize,
    ) -> Result<Self> {
        if d == 0. {
            return Ok(Self::Point {
                state: x,
                omitted: 0.,
            });
        }
        if p.sigma == 0. {
            let z = (-p.kappa * d).exp();
            let state = if z > 0.5 {
                (x - p.theta).mul_add((-p.kappa * d).exp_m1(), x)
            } else {
                (x - p.theta).mul_add(z, p.theta)
            };
            return Ok(Self::Point { state, omitted: 0. });
        }
        let w = Wide::from_f64;
        let v = w(p.sigma) * w(p.sigma);
        let shape = w(p.kappa) * w(p.theta) * 2. / v;
        let k = finite(shape.to_f64())?;
        let sw = v * b * 0.5;
        let scale = finite(sw.to_f64())?;
        if shape.is_zero() && x == 0. {
            return Ok(Self::Point {
                state: 0.,
                omitted: 0.,
            });
        }
        let mu_w = w(x) * bp / sw;
        let mu = finite(mu_w.to_f64())?;
        if k == 0. && !shape.is_zero() || tol <= 0. || scale <= 0. || mu >= usize::MAX as f64 {
            return Err(E::Unresolved);
        }
        // A vanishing Poisson mean leaves the central gamma law. The omitted
        // probability of a positive Poisson count is at most μ. Only a true
        // zero shape has an atom at zero.
        let omitted = if mu == 0. && x > 0. {
            f64::from_bits(1)
        } else {
            0.
        };
        if k == 0. && mu == 0. {
            return Ok(Self::Point { state: 0., omitted });
        }
        let log_poisson = if mu.is_normal() {
            mu.ln()
        } else {
            mu_w.hi.ln() + mu_w.exp2 as f64 * std::f64::consts::LN_2
        };
        let mid = mu.floor() as usize;
        let f = mid as f64;
        let lw = if mu == 0. {
            0.
        } else if mid < 32 {
            -mu + f * mu.ln() - lgamma_f64(f + 1.)
        } else {
            // Center Stirling at the Poisson mode rather than subtracting two
            // nearly equal O(μ log μ) terms.
            let delta = mu - f;
            -0.5 * (2. * std::f64::consts::PI * f).ln() + f * (delta / f).ln_1p()
                - delta
                - (1. / 12. - (1. / 360. - 1. / (1260. * f * f)) / (f * f)) / f
        };
        let w0 = lw.exp();
        if w0 <= 0. || !w0.is_finite() {
            return Err(E::Unresolved);
        }
        let mut coeff = vec![(mid, w0)];
        let (mut j, mut wt) = (mid, w0);
        let lower = loop {
            if j == 0 {
                break 0.;
            }
            let next = wt * (j as f64 / mu);
            let bound = next / (1. - (j - 1) as f64 / mu);
            if bound <= tol * 0.25 {
                break bound;
            }
            if coeff.len() >= budget {
                return Err(E::Unresolved);
            }
            j -= 1;
            wt = next;
            coeff.push((j, wt));
        };
        coeff.reverse();
        (j, wt) = (mid, w0);
        let upper = loop {
            let next = wt * (mu / (j as f64 + 1.));
            let bound = next / (1. - mu / (j as f64 + 2.));
            if bound <= tol * 0.25 && !(k == 0. && j == 0) {
                break bound;
            }
            if coeff.len() >= budget {
                return Err(E::Unresolved);
            }
            j = j.checked_add(1).ok_or(E::Unresolved)?;
            wt = next;
            coeff.push((j, wt));
        };
        let atom = if k == 0. { (-mu).exp() } else { 0. };
        let mut parts = Vec::new();
        for (j, w) in coeff {
            let shape = k + j as f64;
            if shape != 0. {
                parts.push(Component {
                    index: j,
                    shape,
                    w,
                    lg: lgamma_f64(shape),
                })
            }
        }
        // Noncentral chi-square Chernoff concentration bound, in gamma units.
        let mean = (sw * (k + mu)).to_f64();
        let std = (sw * (k + 2. * mu).sqrt()).to_f64();
        if mean - std == mean && mean + std == mean {
            return Err(E::Unresolved);
        }
        let t = -tol.ln();
        let hi = finite((sw * (k + mu + ((2. * k + 4. * mu) * t).sqrt() + t)).to_f64())?;
        if hi <= 0. {
            return Err(E::Unresolved);
        }
        Ok(Self::Random(Mixture {
            scale,
            parts,
            log_poisson,
            limit: budget,
            atom,
            hi,
            missing: upper + lower + tol + omitted,
        }))
    }
}
const BIN: [[f64; 6]; 6] = [
    [1., 0., 0., 0., 0., 0.],
    [1., 1., 0., 0., 0., 0.],
    [1., 2., 1., 0., 0., 0.],
    [1., 3., 3., 1., 0., 0.],
    [1., 4., 6., 4., 1., 0.],
    [1., 5., 10., 10., 5., 1.],
];
fn gp(k: f64, x: f64) -> Result<(f64, f64)> {
    try_incomplete_gamma_pq_f64(k, x).map_err(|_| E::Unresolved)
}
fn interval_gamma(k: f64, l: f64, r: f64) -> Result<f64> {
    if l == 0. {
        return Ok(gp(k, r)?.0);
    }
    let (p0, q0) = gp(k, l)?;
    let (p1, q1) = gp(k, r)?;
    let (x, v) = if p1 < q0 {
        (p1 - p0, p1)
    } else {
        (q0 - q1, q0)
    };
    if x >= 1e-6 * v && x >= 0. {
        return Ok(x);
    }
    // A very narrow interval needs its own positive mass, not two almost
    // equal CDFs. The log-density varies little over this branch's panel.
    if r.is_finite() && (r - l) * ((k - 1.).abs() / l + 1.) < 2. {
        let rule = gauss_legendre(8);
        let mid = l + (r - l) * 0.5;
        let h = (r - l) * 0.5;
        let g = lgamma_f64(k);
        return Ok(rule
            .nodes()
            .iter()
            .zip(rule.weights())
            .map(|(&z, &w)| {
                let u = h.mul_add(z, mid);
                ((k - 1.) * u.ln() - u - g + h.ln() + w.ln()).exp()
            })
            .sum());
    }
    if x >= 0. { Ok(x) } else { Err(E::Unresolved) }
}
impl Mixture {
    pub fn tail(&self, y: f64) -> Result<f64> {
        let mut p = 0.;
        for c in &self.parts {
            p += c.w * gp(c.shape, y / self.scale)?.1;
        }
        finite(p)
    }
    pub fn mass(&self, a: f64, b: f64) -> Result<f64> {
        if a == b {
            return Ok(0.);
        }
        let (l, r) = (a / self.scale, b / self.scale);
        let mut p = 0.;
        for c in &self.parts {
            p += c.w * interval_gamma(c.shape, l, r)?;
        }
        finite(p)
    }
    fn log_density(&self, y: f64, complete: bool) -> Result<f64> {
        if y <= 0. {
            return Err(E::Unresolved);
        }
        let z = y / self.scale;
        let lz = y.ln() - self.scale.ln();
        let mut top = f64::NEG_INFINITY;
        let mut s = 0.;
        let mut left = f64::NEG_INFINITY;
        let mut right = left;
        for (i, c) in self.parts.iter().enumerate() {
            let gamma = if c.shape >= 32. {
                let k = c.shape;
                let d = (-self.scale).mul_add(k, y) / (self.scale * k);
                let l = if d.abs() < 0.5 {
                    d.ln_1p()
                } else {
                    lz - k.ln()
                };
                let rem = if d.abs() < 0.125 {
                    (ql_math::scaled_math::scaled_ln_1p(Wide::from_f64(d)) - Wide::from_f64(d))
                        .to_f64()
                } else {
                    l - d
                };
                let inv = 1. / k;
                -0.5 * (2. * std::f64::consts::PI).ln()
                    - 0.5 * k.ln()
                    - inv * (1. / 12. - inv * inv * (1. / 360. - inv * inv / 1260.))
                    + k * rem
                    - l
            } else {
                (c.shape - 1.) * lz - z - c.lg
            };
            let term = c.w.ln() + gamma - self.scale.ln();
            if i == 0 {
                left = term;
            }
            right = term;
            if term == f64::NEG_INFINITY {
                continue;
            }
            if !term.is_finite() {
                return Err(E::Numerical);
            }
            if term > top {
                s = s * (top - term).exp() + 1.;
                top = term;
            } else {
                s += (term - top).exp();
            }
        }
        let mut answer = top + s.ln();
        if complete && self.log_poisson.is_finite() {
            // A small omitted *probability* bounds price, not boundary gamma.
            // Extend the density's own Poisson/gamma terms until their
            // monotonically declining ratio gives a relative remainder bound.
            let log_prod = self.log_poisson + lz;
            let first = self.parts.first().ok_or(E::Unresolved)?;
            let last = self.parts.last().unwrap();
            for (up, c, mut term) in [(true, last, right), (false, first, left)] {
                let mut j = c.index;
                let mut k = c.shape;
                let mut work = 0;
                loop {
                    if !up && (j == 0 || k <= 1.) {
                        break;
                    }
                    let r = if up {
                        log_prod - (j as f64 + 1.).ln() - k.ln()
                    } else {
                        (j as f64).ln() + (k - 1.).ln() - log_prod
                    };
                    if !r.is_finite() {
                        return Err(E::Unresolved);
                    }
                    if r < 0. && term + r - (-r.exp_m1()).ln() < answer - 35. {
                        break;
                    }
                    if work >= self.limit {
                        return Err(E::Unresolved);
                    }
                    term += r;
                    let hi = answer.max(term);
                    let lo = answer.min(term);
                    answer = hi + (lo - hi).exp().ln_1p();
                    work += 1;
                    if up {
                        j = j.checked_add(1).ok_or(E::Unresolved)?;
                        k += 1.;
                    } else {
                        j -= 1;
                        k -= 1.;
                    }
                }
            }
        }
        Ok(answer)
    }
    /// f(y)·k²/|slope|. Do not lose a material boundary Hessian by rounding
    /// the tail density or the squared strike exposure separately.
    pub fn bend(&self, y: f64, k: f64, slope: f64) -> Result<f64> {
        if k == 0. {
            return Ok(0.);
        }
        finite((self.log_density(y, true)? + 2. * k.abs().ln() - slope.abs().ln()).exp())
    }
    /// Integrate the six degree-5 Bernstein basis functions on this interval.
    /// On wide intervals use gamma shifted-shape moments. On narrow intervals
    /// integrate positive local weights; no alternating high raw powers.
    pub fn weights(&self, a: f64, b: f64, mass: f64) -> Result<[f64; 6]> {
        let l = a / self.scale;
        let r = b / self.scale;
        let f = a / b;
        if f <= 0.15 {
            let mut raw = [0.; 6];
            for c in &self.parts {
                let mut k = Wide::from_f64(c.w);
                for (i, p) in raw.iter_mut().enumerate() {
                    let order = c.shape + i as f64;
                    *p += (k * interval_gamma(order, l, r)?).to_f64();
                    k = k * order * (self.scale / b);
                }
            }
            let mut h = [0.; 6];
            let den = (1. - f).powi(5);
            for (i, d) in h.iter_mut().enumerate() {
                let mut v = Wide::ZERO;
                for u in 0..=i {
                    for w in 0..=5 - i {
                        let k = BIN[i][u]
                            * BIN[5 - i][w]
                            * (-f).powi((i - u) as i32)
                            * if w % 2 == 0 { 1. } else { -1. };
                        v = v + Wide::from_f64(raw[u + w]) * k;
                    }
                }
                *d = (v * BIN[5][i] / den).to_f64();
            }
            if h.iter().all(|x| *x >= 0. && x.is_finite())
                && (h.iter().sum::<f64>() - mass).abs() <= mass * 2e-10
            {
                return Ok(h);
            }
        }
        let mut budget = 4096;
        self.local([a, b], [a, b], mass, 0, &mut budget)
    }
    fn local(
        &self,
        whole: [f64; 2],
        cell: [f64; 2],
        mass: f64,
        depth: u32,
        budget: &mut usize,
    ) -> Result<[f64; 6]> {
        let [a, b] = whole;
        let [lo, hi] = cell;
        let half = (hi - lo) * 0.5;
        let mid = lo + half;
        if depth > 64 || *budget == 0 || !(lo < mid && mid < hi) {
            return Err(E::Unresolved);
        }
        *budget -= 1;
        let integrate = |order| -> Result<[f64; 6]> {
            let rule = gauss_legendre(order);
            let mut out = [0.; 6];
            for (&x, &ww) in rule.nodes().iter().zip(rule.weights()) {
                let y = half.mul_add(x, mid);
                let z = (y - a) / (b - a);
                let p = (self.log_density(y, false)? + half.ln() + ww.ln()).exp();
                for (i, v) in out.iter_mut().enumerate() {
                    *v += p * BIN[5][i] * z.powi(i as i32) * (1. - z).powi(5 - i as i32);
                }
            }
            Ok(out)
        };
        let out = integrate(16)?;
        let sum: f64 = out.iter().sum();
        let tol = (mass * 3e-11).max(4. * f64::from_bits(1));
        if sum > 0. && (sum - mass).abs() <= tol {
            let low = integrate(8)?;
            if out.iter().zip(low).all(|(&hi, lo)| (hi - lo).abs() <= tol) {
                return Ok(out.map(|p| p * (mass / sum)));
            }
        }
        if mass == 0. && sum == 0. {
            return Ok([0.; 6]);
        }
        let left = self.mass(lo, mid)?;
        let right = self.mass(mid, hi)?;
        let x = self.local(whole, [lo, mid], left, depth + 1, budget)?;
        let y = self.local(whole, [mid, hi], right, depth + 1, budget)?;
        Ok(std::array::from_fn(|i| x[i] + y[i]))
    }
}
