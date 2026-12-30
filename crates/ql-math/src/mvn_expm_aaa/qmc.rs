//! Genz separation of variables with shifted, antithetic Halton draws.
use super::MvnExpmAaaError;
use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct MvnQmcConfig {
    /// Requested number of draws, rounded down to complete antithetic
    /// blocks across eight shifts, with a minimum of 64.
    pub samples: usize,
    pub seed: u64,
    /// Caller target. The fixed-budget estimator does not certify this error.
    pub tolerance: f64,
    pub max_samples: usize,
}
impl Default for MvnQmcConfig {
    fn default() -> Self {
        Self {
            samples: 16_384,
            seed: 0x5eed_5eed,
            tolerance: 2.5e-4,
            max_samples: 262_144,
        }
    }
}
impl MvnQmcConfig {
    pub fn with_samples(samples: usize) -> Self {
        Self {
            samples: samples.max(64),
            ..Self::default()
        }
    }
}

fn halton(n: usize, base: u64) -> f64 {
    let mut n = n as u64;
    let mut f = 1.0 / base as f64;
    let mut x = 0.0;
    while n > 0 {
        x += f * (n % base) as f64;
        n /= base;
        f /= base as f64;
    }
    x
}

/// The first `count` primes in ascending order for independent Halton coordinates.
/// Each coordinate advances from the last accepted prime, including across gaps.
pub fn try_halton_bases(count: usize) -> Result<Vec<u64>, MvnExpmAaaError> {
    use MvnExpmAaaError::InvalidDimension;
    use std::sync::{LazyLock, RwLock};

    static PRIMES: LazyLock<RwLock<Vec<u64>>> = LazyLock::new(|| RwLock::new(vec![2, 3]));
    let mut bases = Vec::new();
    bases
        .try_reserve_exact(count)
        .map_err(|_| InvalidDimension)?;
    {
        let primes = PRIMES.read().unwrap_or_else(|e| e.into_inner());
        if primes.len() >= count {
            bases.extend_from_slice(&primes[..count]);
            return Ok(bases);
        }
    }
    let mut primes = PRIMES.write().unwrap_or_else(|e| e.into_inner());
    let additional = count.saturating_sub(primes.len());
    primes
        .try_reserve_exact(additional)
        .map_err(|_| InvalidDimension)?;
    let mut candidate = *primes.last().expect("seeded prime cache");
    'candidate: while primes.len() < count {
        candidate = candidate.checked_add(2).ok_or(InvalidDimension)?;
        let limit = candidate.isqrt();
        for &p in &primes[1..] {
            if p > limit {
                break;
            }
            if candidate.is_multiple_of(p) {
                continue 'candidate;
            }
        }
        primes.push(candidate);
    }
    bases.extend_from_slice(&primes[..count]);
    Ok(bases)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn uniform_shift(seed: u64, shift_idx: usize, dim: usize) -> f64 {
    let h = splitmix64(
        seed ^ ((shift_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((dim as u64)
                .wrapping_add(1)
                .wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[inline]
fn inv_norm_cdf_sov<T: Real>(p: T) -> T {
    // A subnormal conditional mass can round the final draw to an endpoint.
    // The inverse-normal jet handles every representable interior probability.
    if p.val() == 0. || p.val() == 1. {
        T::from_f64(crate::inv_norm_cdf_f64(
            p.val().clamp(f64::from_bits(1), 1_f64.next_down()),
        ))
    } else {
        crate::inv_norm_cdf(p)
    }
}

#[inline]
fn thin_interval(a: f64, b: f64) -> bool {
    (b - a) * (1. + a.abs().max(b.abs())) < 0.01
}

/// Evaluate one Genz (1992) Separation-of-Variables conditional probability factor
/// over `<T: Real>` for a $d \ge 3$ Gaussian rectangle with lower-triangular Cholesky
/// factor `l`, uniform draws `u` of length `d - 1`, and positive radial scale `scale`.
fn genz_sov_point<T: Real>(
    lower: &[T],
    upper: &[T],
    l: &[Vec<T>],
    u: &[f64],
    scale: f64,
    y_scratch: &mut [T],
    tilt: &Tilt,
) -> T {
    let d = lower.len();
    let mut prod = T::one();
    for k in 0..d {
        let mut s = T::zero();
        for j in 0..k {
            s += l[k][j] * y_scratch[j];
        }
        let l_kk = l[k][k];
        let bound = |x: T| {
            x.val().is_finite().then(|| {
                let v = if scale == 1. { x } else { x * scale };
                (v - s) / l_kk
            })
        };
        let mut a_k = bound(lower[k]);
        let mut b_k = bound(upper[k]);
        let shift = tilt.shift(k, scale, a_k, b_k);
        if shift != 0. {
            a_k = a_k.map(|a| a - shift);
            b_k = b_k.map(|b| b - shift);
        }

        // Keep the original width on thin strips. Conditional centering
        // alone can round the two limits to the same floating-point value.
        let thin = a_k
            .zip(b_k)
            .filter(|(a, b)| thin_interval(a.val(), b.val()));
        let reflect = a_k.is_some_and(|a| a.val() > 0.);
        let start = match a_k {
            None => T::zero(),
            Some(a) if reflect => (-a).norm_cdf(),
            Some(a) => a.norm_cdf(),
        };
        let mut f_k = if let Some((a, _)) = thin {
            crate::normal_cdf_increment(a, (upper[k] - lower[k]) * scale / l_kk)
        } else if reflect {
            start - b_k.map_or(T::zero(), |b| (-b).norm_cdf())
        } else {
            b_k.map_or(T::one(), |b| b.norm_cdf()) - start
        };
        if f_k.val() <= 0. {
            return T::zero();
        }
        if k + 1 < d {
            let uk = u[k].clamp(1e-12, 1. - 1e-12);
            let draw = if reflect {
                -inv_norm_cdf_sov(start - f_k * uk)
            } else {
                inv_norm_cdf_sov(start + f_k * uk)
            };
            if shift != 0. {
                // φ(draw + μ)/φ(draw) is the likelihood ratio under
                // the shifted, truncated normal (Botev, 2017, §3).
                f_k *= (-(draw + 0.5 * shift) * shift).exp();
                y_scratch[k] = draw + shift;
            } else {
                y_scratch[k] = draw;
            }
        }
        prod *= f_k;
    }
    prod
}

fn mvt_radial_scale_f64(u0: f64, nu: f64) -> f64 {
    let p = u0.clamp(1e-12, 1.0 - 1e-12);
    if nu == 1.0 {
        return crate::distributions::inv_norm_cdf_f64(0.5 + 0.5 * p).abs();
    }
    if nu == 2.0 {
        return (-(-p).ln_1p()).sqrt();
    }
    if nu < 1e5 {
        let chi2 = crate::copulas_stats_ext::inv_chi_square_cdf(p, nu);
        if chi2.is_finite() && chi2 >= 0.0 {
            return (chi2 / nu).sqrt();
        }
    }
    let z = crate::distributions::inv_norm_cdf_f64(p);
    let t = (1.0 - 2.0 / (9.0 * nu) + z * (2.0 / (9.0 * nu)).sqrt()).max(1e-6);
    t * t.sqrt()
}

// Approximate the nearest point of the box in independent normal coordinates.
// The projection only chooses a proposal. We always integrate the original
// bounds, so imperfect convergence changes variance, not the target law.
struct Tilt {
    nearest: f64,
    distance: f64,
    shifts: Vec<f64>,
}

impl Tilt {
    fn for_box<T: Real>(lower: &[T], upper: &[T], l: &[Vec<T>]) -> Self {
        let nearest = lower
            .iter()
            .zip(upper)
            .fold(0.0_f64, |m, (&lo, &hi)| m.max(lo.val()).max(-hi.val()));
        let mut tilt = Self {
            nearest,
            distance: 0.,
            shifts: Vec::new(),
        };
        if nearest == 0. {
            return tilt;
        }
        // Coordinate ascent on the dual of min ||z||²/2 with lo ≤ Lz ≤ hi.
        // Each row has unit norm. Scale the bounds before solving, keeping
        // very distant boxes representable until multiplied by the radius.
        let mut z = vec![0.; l.len()];
        let mut multipliers = vec![0.; l.len()];
        for _ in 0..96 {
            let mut change = 0_f64;
            for (i, row) in l.iter().enumerate() {
                let x = z[..=i]
                    .iter()
                    .zip(row)
                    .map(|(&s, &r)| s * r.val())
                    .sum::<f64>()
                    - multipliers[i];
                let lambda = x.clamp(lower[i].val() / nearest, upper[i].val() / nearest) - x;
                let step = lambda - multipliers[i];
                change = change.max(step.abs());
                for (p, &w) in z[..=i].iter_mut().zip(row) {
                    *p += step * w.val();
                }
                multipliers[i] = lambda;
            }
            if change < 1e-12 {
                break;
            }
        }
        tilt.distance = z.into_iter().fold(0., f64::hypot);
        if nearest * tilt.distance >= 1. {
            // The current truncation already accounts for L_ii λ_i.
            // Shift only for the contribution of later constraints.
            tilt.shifts = (0..l.len() - 1)
                .map(|i| {
                    l[i + 1..]
                        .iter()
                        .zip(&multipliers[i + 1..])
                        .map(|(r, &p)| r[i].val() * p)
                        .sum()
                })
                .collect();
        }
        tilt
    }

    fn shift<T: Real>(&self, i: usize, scale: f64, a: Option<T>, b: Option<T>) -> f64 {
        let Some(&v) = self.shifts.get(i) else {
            return 0.;
        };
        let mu = (self.nearest * scale) * v;
        // Limit the shift so the proposal CDF and likelihood ratio
        // remain representable separately, even at a narrow endpoint.
        let near = a.map_or(0., |x| x.val().max(0.)) + b.map_or(0., |x| x.val().min(0.));
        if mu.is_finite() && near.abs() < 32. {
            mu.clamp(near.max(0.) - 32., near.min(0.) + 32.)
        } else {
            0.
        }
    }
}

// In the Student mixture S = χ_ν / sqrt(ν), a remote finite box may
// depend entirely on radii below the smallest sampled quantile. Use
// the same first Halton coordinate to integrate z = log S directly.
struct LogRadius {
    df: f64,
    center: f64,
    scale: f64,
    start: f64,
    width: f64,
    log_weight: f64,
    origin: f64,
}

// Move a common dilation of the bounds into the radial density. Without
// this change of variable, derivatives of a small power-law decay are
// estimated by cancellation of much larger Gaussian boundary terms.
struct Dilation<T> {
    lower: Vec<T>,
    upper: Vec<T>,
    log_scale: T,
    exponent: T,
}

impl LogRadius {
    fn for_box<T: Real>(lower: &[T], upper: &[T], tilt: &Tilt, df: f64) -> Option<Self> {
        let root = df.sqrt();
        let nearest = tilt.nearest;
        let mut largest = root;
        let mut bounded = false;
        for (&lo, &hi) in lower.iter().zip(upper) {
            bounded |= lo.val().is_finite() && hi.val().is_finite();
            for x in [lo.val(), hi.val()] {
                if x.is_finite() {
                    largest = largest.max(x.abs());
                }
            }
        }
        if df >= 1e14 || (df >= 0.25 && nearest * tilt.distance < 1.) {
            return None;
        }
        // The left tail is either indistinguishable from the orthant
        // at S = 0 or has negligible mass. For z = -v < 0 the log-density
        // drops by at least νv²/(1+2v) from its maximum.
        let cut = 750. / df;
        let min_z = -cut - cut.hypot(cut.sqrt());
        let lo = (-largest.ln() - 40.).max(min_z);
        let hi = (root + 40.).ln() - root.hypot(nearest).ln();
        let norm = crate::copulas_stats_ext::gamma_edge_d(df * 0.5, df * 0.5).ln();
        let origin = if bounded || lo == min_z {
            0.
        } else {
            (norm + df * (lo + 0.5)).exp()
        };
        // A sinh mesh resolves both the central χ law and the mode
        // after weighting by a distant Gaussian tail.
        let (center, scale) = if nearest > 0. {
            let energy = if nearest > root {
                nearest.ln() + tilt.distance.hypot(root / nearest).ln()
            } else {
                root.hypot(nearest * tilt.distance).ln()
            };
            let mode = 0.5 * df.ln_1p() - energy;
            (mode.clamp(lo, hi.max(lo)), 1. / (df + 1.).sqrt())
        } else {
            (lo.midpoint(hi), (hi - lo).max(1.))
        };
        let start = ((lo - center) / scale).asinh();
        let width = (((hi - center) / scale).asinh() - start).max(0.);
        Some(Self {
            df,
            center,
            scale,
            start,
            width,
            log_weight: norm + df.ln() + (width * scale).ln(),
            origin,
        })
    }

    fn dilation<T: Real>(&self, lower: &[T], upper: &[T], nearest: f64) -> Option<Dilation<T>> {
        // A unit-valued change of scale leaves every primal draw intact.
        // Use the relative motion of the finite faces away from the origin,
        // damped by ν when the χ density itself pins down the radius.
        let unit = nearest.max(self.df.sqrt());
        let mut norm = (self.df.sqrt() / unit).powi(2);
        let mut motion = T::zero();
        for &face in lower
            .iter()
            .filter(|x| x.val() > 0.)
            .chain(upper.iter().filter(|x| x.val() < 0.))
        {
            let x = face.val() / unit;
            norm += x * x;
            if face.has_nonzero_derivative_lanes() {
                motion += (face - face.val()) / unit * x;
            }
        }
        if !motion.has_nonzero_derivative_lanes() {
            return None;
        }
        let change = motion / norm;
        let log = change.ln_1p();
        let inverse = T::one() / (T::one() + change);
        let adjust = |xs: &[T]| {
            xs.iter()
                .map(|&x| if x.val().is_finite() { x * inverse } else { x })
                .collect()
        };
        Some(Dilation {
            lower: adjust(lower),
            upper: adjust(upper),
            log_scale: -log * self.df,
            exponent: (-log * 2.).exp_m1() * -0.5,
        })
    }

    fn point<T: Real>(&self, u: f64, mut eval: impl FnMut(f64) -> T) -> T {
        let t = self.width.mul_add(u, self.start);
        let z = self.scale.mul_add(t.sinh(), self.center);
        // Subtract the modal log density before multiplying by ν.
        let decay = if z > 350. {
            0.5 * (self.df.ln() + 2. * z).exp()
        } else if z.abs() < 0.01 {
            2. * self.df * z * z * crate::ou_moments::decay_moment2(-2. * z)
        } else {
            0.5 * self.df * ((2. * z).exp_m1() - 2. * z)
        };
        let weight = (self.log_weight - decay).exp() * t.cosh();
        let mut value = if weight > 0. {
            eval(z.exp()) * weight
        } else {
            T::zero()
        };
        if self.origin > 0. {
            value += eval(0.) * self.origin;
        }
        value
    }
}

pub(super) fn genz_sov_qmc<T: Real>(
    lower: &[T],
    upper: &[T],
    l: &[Vec<T>],
    nu: Option<f64>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    let d = lower.len();
    let n = cfg.samples.max(64).min(cfg.max_samples.max(64));
    let shifts = 8_usize;
    let pairs_per_shift = (n / (2 * shifts)).max(1);
    let qmc_dim = if nu.is_some() { d } else { d - 1 };
    let primes = try_halton_bases(qmc_dim)?;
    let mut u = vec![0.0_f64; qmc_dim];
    let mut u_anti = vec![0.0_f64; qmc_dim];
    let mut y_scratch = vec![T::zero(); d - 1];
    let mut total = T::zero();
    let tilt = Tilt::for_box(lower, upper, l);
    let radial = nu.and_then(|df| LogRadius::for_box(lower, upper, &tilt, df));
    let dilation = radial
        .as_ref()
        .and_then(|r| r.dilation(lower, upper, tilt.nearest));
    let (lo, hi) = dilation
        .as_ref()
        .map_or((lower, upper), |d| (&d.lower, &d.upper));
    let mut at = |u: &[f64]| {
        if let Some(df) = nu {
            let mut eval = |scale| {
                let p = genz_sov_point(lo, hi, l, &u[1..], scale, &mut y_scratch, &tilt);
                match &dilation {
                    // χ density ratio including the radial Jacobian.
                    Some(d) => p * (d.log_scale + d.exponent * (scale * df.sqrt()).powi(2)).exp(),
                    None => p,
                }
            };
            match &radial {
                Some(log) => log.point(u[0], eval),
                None => eval(mvt_radial_scale_f64(u[0], df)),
            }
        } else {
            genz_sov_point(lower, upper, l, u, 1., &mut y_scratch, &tilt)
        }
    };

    for sh in 0..shifts {
        let shift_vec: Vec<f64> = (0..qmc_dim)
            .map(|k| uniform_shift(cfg.seed, sh, k))
            .collect();
        let mut shift_sum = T::zero();
        for q in 0..pairs_per_shift {
            for k in 0..qmc_dim {
                let mut h = halton(q + 1, primes[k]);
                if k == 0 && radial.is_some() && pairs_per_shift.is_power_of_two() {
                    // Use one point per dyadic cell of the log radius.
                    // With a one-based van der Corput sequence the last
                    // point sits halfway into the otherwise empty cell.
                    let cells = pairs_per_shift as f64;
                    h = (h * cells).floor() / cells;
                }
                let v = (h + shift_vec[k]).fract();
                u[k] = v;
                u_anti[k] = 1.0 - v;
            }
            shift_sum += at(&u);
            shift_sum += at(&u_anti);
        }
        total += shift_sum / ((2 * pairs_per_shift) as f64);
    }

    let avg = total / (shifts as f64);
    if !avg.all_lanes_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let out = avg.max_val(T::zero()).min_val(T::one());
    Ok(out)
}
