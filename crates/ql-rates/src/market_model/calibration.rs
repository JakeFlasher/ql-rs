use super::{ForwardDynamics, MarketModelError, TenorCurve};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationRoot {
    Lower,
    NearestOne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapletApproximation {
    /// Only the two adjacent swap rows enter each inner quadratic.
    Neighbors,
    /// Include the later swap rows at their prior loadings in the inner solve.
    Full,
}

/// Two-multiplier co-terminal swap market model calibration to shifted-log
/// caplet and swaption quotes, using the initial swap/forward Jacobian.
#[derive(Clone, Copy, Debug)]
pub struct CoterminalCalibration {
    pub displacement: f64,
    pub root_policy: CalibrationRoot,
    pub approximation: CapletApproximation,
    pub max_iterations: usize,
    /// Maximum absolute error in annualized volatility, for both quote families.
    pub vol_tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct CoterminalFit {
    /// Calibrated step-integrated relative swap loadings, in the prior's factor basis.
    pub swap_roots: Vec<Vec<f64>>,
    pub caplet_vols: Vec<f64>,
    pub swaption_vols: Vec<f64>,
    pub iterations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum CoterminalFitError {
    #[error(transparent)]
    Market(#[from] MarketModelError),
    #[error("caplet {caplet} is infeasible in the current calibration step")]
    Infeasible { caplet: usize },
    #[error("after {iterations} iterations the maximum annual volatility error is {max_error}")]
    NotConverged { iterations: usize, max_error: f64 },
}

type Result<T> = std::result::Result<T, CoterminalFitError>;

pub(super) fn finite(x: f64) -> Result<f64> {
    x.is_finite()
        .then_some(x)
        .ok_or(MarketModelError::Numerical.into())
}

pub(super) fn identity(n: usize) -> std::result::Result<Vec<f64>, MarketModelError> {
    let mut m = vec![0.; n.checked_mul(n).ok_or(MarketModelError::Shape)?];
    for j in 0..n {
        m[j * n + j] = 1.;
    }
    Ok(m)
}

pub(super) fn check_roots(
    roots: &[Vec<f64>],
    n: usize,
    k: usize,
) -> std::result::Result<(), MarketModelError> {
    if k == 0
        || k > n
        || roots.len() != n
        || roots.iter().any(|r| n.checked_mul(k) != Some(r.len()))
    {
        return Err(MarketModelError::Shape);
    }
    for (h, r) in roots.iter().enumerate() {
        if r.iter().any(|x| !x.is_finite()) || r[..h * k].iter().any(|&x| x != 0.) {
            return Err(MarketModelError::Domain);
        }
    }
    Ok(())
}

// Slabs through the first fixing, in the supplied signed factor order.
pub(super) fn swap_sd(roots: &[Vec<f64>], i: usize, k: usize) -> f64 {
    roots[..=i]
        .iter()
        .flat_map(|r| &r[i * k..(i + 1) * k])
        .copied()
        .fold(0., f64::hypot)
}

pub(super) fn frozen_vol(
    roots: &[Vec<f64>],
    weights: &[f64],
    i: usize,
    k: usize,
    reset: f64,
) -> std::result::Result<f64, MarketModelError> {
    let mut sd = 0.0_f64;
    for slab in &roots[..=i] {
        for f in 0..k {
            let v = (i..weights.len()).fold(0., |v, j| weights[j].mul_add(slab[j * k + f], v));
            sd = sd.hypot(v);
        }
    }
    super::finite(sd / reset.sqrt())
}

impl CoterminalCalibration {
    /// Slab h ends at reset h. Its row-major N×K root must have zero expired
    /// rows. The prior total marginal variances specify the swaption quotes;
    /// alpha deforms their time profiles but not their totals. A fit verifies
    /// the complete frozen-Jacobian quotes, not Monte Carlo option prices.
    pub fn fit(
        &self,
        curve: &TenorCurve<f64>,
        reset_times: &[f64],
        swap_roots: &[Vec<f64>],
        caplet_vols: &[f64],
        alpha: &[f64],
    ) -> Result<CoterminalFit> {
        if alpha.len() != reset_times.len() {
            return Err(MarketModelError::Shape.into());
        }
        if alpha.iter().any(|a| !a.is_finite()) {
            return Err(MarketModelError::Domain.into());
        }
        let market = FitMarket::new(
            self.displacement,
            self.max_iterations,
            self.vol_tolerance,
            curve,
            reset_times,
            swap_roots,
            caplet_vols,
        )?;
        let (n, k, totals, w) = (reset_times.len(), market.k, &market.totals, &market.w);
        let mut base = swap_roots.to_vec();
        let mut early = vec![0.0; n];
        let mut last = vec![0.0; n];
        for i in 0..n {
            let row = i * k..(i + 1) * k;
            let mut profile = Vec::with_capacity(i + 1);
            let mut lo = f64::INFINITY;
            for h in 0..=i {
                let t = if h == 0 { 0.0 } else { reset_times[h - 1] };
                let den = alpha[i].mul_add(t, 1.0);
                if !(den > 0.0 && den.is_finite()) {
                    return Err(MarketModelError::Domain.into());
                }
                let u = norm(&base[h][row.clone()]);
                if u > 0.0 {
                    lo = lo.min(den);
                }
                profile.push(den);
            }
            if totals[i] == 0.0 {
                continue;
            }
            let mut s = 0.0_f64;
            for (h, &den) in profile.iter().enumerate() {
                for v in &mut base[h][row.clone()] {
                    if *v != 0.0 {
                        *v *= lo / den;
                    }
                    s = s.hypot(*v);
                }
            }
            for (h, r) in base[..=i].iter_mut().enumerate() {
                for x in &mut r[row.clone()] {
                    *x = finite((*x / s) * totals[i])?;
                }
                let u = norm(&r[row.clone()]);
                if h < i {
                    early[i] = u.hypot(early[i]);
                } else {
                    last[i] = u;
                }
            }
        }
        market.run(
            |_| true,
            |working| {
                let mut roots = base.clone();
                for i in 1..n {
                    let p = i - 1;
                    // x is the fraction of total *standard deviation* assigned
                    // to early steps. Solving on [0,1] enforces the variance budget.
                    let mut terms = Vec::with_capacity(i * k);
                    for h in 0..i {
                        for j in 0..k {
                            let mut m = w[p * n + p] * roots[h][p * k + j];
                            if self.approximation == CapletApproximation::Full {
                                for q in i + 1..n {
                                    m = w[p * n + q].mul_add(base[h][q * k + j], m);
                                }
                            }
                            let v = if early[i] > 0.0 {
                                w[p * n + i] * ((base[h][i * k + j] / early[i]) * totals[i])
                            } else {
                                0.0
                            };
                            terms.push((finite(m)?, finite(v)?));
                        }
                    }
                    let target = finite(working[p] * reset_times[p].sqrt())?;
                    let prior = if totals[i] > 0.0 {
                        early[i] / totals[i]
                    } else {
                        0.0
                    };
                    let fixed = if early[i] == 0.0 {
                        Some(0.0)
                    } else if last[i] == 0.0 {
                        Some(1.0)
                    } else {
                        None
                    };
                    let x = fraction_roots(terms, target, prior, fixed)
                        .0
                        .into_iter()
                        .flatten()
                        .min_by(|x, y| match self.root_policy {
                            CalibrationRoot::Lower => x.total_cmp(y),
                            CalibrationRoot::NearestOne => (x - prior)
                                .abs()
                                .total_cmp(&(y - prior).abs())
                                .then(x.total_cmp(y)),
                        })
                        .ok_or(CoterminalFitError::Infeasible { caplet: p })?;
                    let tail = ((1.0 - x) * (1.0 + x)).sqrt();
                    for h in 0..=i {
                        let (sd, portion) = if h < i {
                            (early[i], x)
                        } else {
                            (last[i], tail)
                        };
                        if sd > 0.0 {
                            for j in i * k..(i + 1) * k {
                                roots[h][j] = finite((base[h][j] / sd) * (totals[i] * portion))?;
                            }
                        }
                    }
                }
                Ok(roots)
            },
        )
    }
}

/// Common prior, frozen inverse Jacobian and commercial quote checks.
pub(super) struct FitMarket<'a> {
    pub k: usize,
    pub w: Vec<f64>,
    pub totals: Vec<f64>,
    swap_targets: Vec<f64>,
    times: &'a [f64],
    caps: &'a [f64],
    max_iterations: usize,
    vol_tolerance: f64,
}
impl<'a> FitMarket<'a> {
    pub(super) fn new(
        displacement: f64,
        max_iterations: usize,
        vol_tolerance: f64,
        curve: &TenorCurve<f64>,
        reset_times: &'a [f64],
        swap_roots: &[Vec<f64>],
        caplet_vols: &'a [f64],
    ) -> Result<Self> {
        let n = curve.forwards().len();
        if swap_roots.len() != n || caplet_vols.len() != n || reset_times.len() != n {
            return Err(MarketModelError::Shape.into());
        }
        let k = swap_roots[0].len() / n;
        check_roots(swap_roots, n, k)?;
        if max_iterations == 0
            || !(vol_tolerance.is_finite() && vol_tolerance > 0.0)
            || !displacement.is_finite()
            || reset_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || reset_times.windows(2).any(|p| p[0] >= p[1])
            || caplet_vols.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(MarketModelError::Domain.into());
        }
        let d = ForwardDynamics::DisplacedLognormal(vec![displacement; n]);
        let w = curve.forward_factor_root(0, n, &identity(n)?, &d, &d)?;
        let mut totals = vec![0.0; n];
        let mut swap_targets = vec![0.0; n];
        for i in 0..n {
            for slab in &swap_roots[..=i] {
                totals[i] = norm(&slab[i * k..(i + 1) * k]).hypot(totals[i]);
            }
            swap_targets[i] = finite(totals[i] / reset_times[i].sqrt())?;
        }
        Ok(Self {
            k,
            w,
            totals,
            swap_targets,
            times: reset_times,
            caps: caplet_vols,
            max_iterations,
            vol_tolerance,
        })
    }

    pub(super) fn reprice(&self, roots: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (n, k, w, reset_times) = (self.times.len(), self.k, &self.w, self.times);
        let mut caps = vec![0.0; n];
        let mut swaps = vec![0.0; n];
        for i in 0..n {
            caps[i] = frozen_vol(roots, &w[i * n..(i + 1) * n], i, k, reset_times[i])?;
            swaps[i] = finite(swap_sd(roots, i, k) / reset_times[i].sqrt())?;
        }
        Ok((caps, swaps))
    }
    pub(super) fn run<E: From<CoterminalFitError>>(
        &self,
        adjustable: impl Fn(usize) -> bool,
        mut solve: impl FnMut(&[f64]) -> std::result::Result<Vec<Vec<f64>>, E>,
    ) -> std::result::Result<CoterminalFit, E> {
        let (caplet_vols, swap_targets) = (self.caps, &self.swap_targets);
        let n = self.times.len();
        let terminal = swap_targets[n - 1];
        if (terminal - caplet_vols[n - 1]).abs()
            > 64.0 * n as f64 * f64::EPSILON * terminal.max(caplet_vols[n - 1])
        {
            return Err(CoterminalFitError::Infeasible { caplet: n - 1 }.into());
        }
        let mut working = caplet_vols.to_vec();
        for it in 1..=self.max_iterations {
            let roots = solve(&working)?;
            let (caps, swaps) = self.reprice(&roots)?;
            let err = caps
                .iter()
                .zip(caplet_vols)
                .chain(swaps.iter().zip(swap_targets))
                .map(|(x, q)| (x - q).abs())
                .fold(0.0_f64, f64::max);
            if err <= self.vol_tolerance {
                return Ok(CoterminalFit {
                    swap_roots: roots,
                    caplet_vols: caps,
                    swaption_vols: swaps,
                    iterations: it,
                });
            }
            if it == self.max_iterations {
                return Err(CoterminalFitError::NotConverged {
                    iterations: it,
                    max_error: err,
                }
                .into());
            }
            for p in 0..n - 1 {
                if !adjustable(p) {
                    continue;
                }
                if caps[p] > 0.0 {
                    working[p] = finite(working[p] * (caplet_vols[p] / caps[p]))?;
                } else if caplet_vols[p] > 0.0 {
                    return Err(CoterminalFitError::Infeasible { caplet: p }.into());
                }
            }
        }
        unreachable!("positive iteration budget")
    }
}

pub(super) fn norm(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::hypot)
}

// sqrt(r²−q²) for nonnegative radii. Avoid losing a representable
// root, especially at q=0 where a single ULP can erase a signed solution.
pub(super) fn residual_radius(r: f64, q: f64) -> f64 {
    if q >= r {
        return 0.;
    }
    if q == 0. {
        return r;
    }
    if r + q == f64::INFINITY {
        return (r - q).sqrt() * r.sqrt() * (1. + q / r).sqrt();
    }
    (r - q).sqrt() * (r + q).sqrt()
}

// Solve ||m+x v||=target in standard-deviation units. Check each candidate
// against the unsquared equation, including flat, boundary and repeated roots.
pub(super) fn fraction_roots(
    mut pairs: Vec<(f64, f64)>,
    target: f64,
    prior: f64,
    fixed: Option<f64>,
) -> ([Option<f64>; 2], f64) {
    let scale = pairs
        .iter()
        .fold(target, |s, (m, v)| s.max(m.abs()).max(v.abs()));
    if scale == 0.0 {
        return ([Some(fixed.unwrap_or(prior)), None], 0.);
    }
    let target = target / scale;
    let (mut vnorm, mut mnorm) = (0.0_f64, 0.0_f64);
    for (m, v) in &mut pairs {
        *m /= scale;
        *v /= scale;
        vnorm = vnorm.hypot(*v);
        mnorm = mnorm.hypot(*m);
    }
    let tol = 32.0 * f64::EPSILON * (pairs.len() + 1) as f64;
    let residual = |x: f64| {
        pairs
            .iter()
            .fold(0.0_f64, |z, (m, v)| z.hypot(x.mul_add(*v, *m)))
    };
    let check = |x: f64| -> Option<f64> {
        if !(-tol..=1.0 + tol).contains(&x) {
            return None;
        }
        let x = x.clamp(0.0, 1.0);
        ((residual(x) - target).abs() <= tol * (mnorm + vnorm + target)).then_some(x)
    };
    if fixed.is_some() || vnorm == 0.0 {
        let x = fixed.unwrap_or(prior);
        return ([check(x), None], (residual(x) - target).abs() * scale);
    }
    // Compute the discriminant from the residual orthogonal to v, not the
    // difference of two nearly identical squares at a tangency or a tiny cap.
    let along = pairs
        .iter()
        .fold(0.0, |z, (m, v)| (v / vnorm).mul_add(*m, z));
    let perp = pairs.iter().fold(0.0_f64, |z, (m, v)| {
        z.hypot((-along).mul_add(v / vnorm, *m))
    });
    let min = residual((-along / vnorm).clamp(0.0, 1.0));
    let max = mnorm.max(residual(1.0));
    let miss = (min - target).max(target - max).max(0.0) * scale;
    if perp - target > tol * (mnorm + target) {
        return ([None, None], miss);
    }
    let gap = residual_radius(target, perp);
    let q = -along - gap.copysign(along);
    let candidates = if q == 0.0 {
        [-along / vnorm, -along / vnorm]
    } else if mnorm == target {
        // The small root is exactly zero. Do not form 0 * infinity
        // when the second profile has subnormal magnitude.
        [q / vnorm, 0.0_f64.copysign(q)]
    } else {
        [
            q / vnorm,
            ((mnorm - target) / q) * ((mnorm + target) / vnorm),
        ]
    };
    (candidates.map(check), miss)
}
