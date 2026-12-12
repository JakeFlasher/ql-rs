use super::{
    CoterminalFit, CoterminalFitError, MarketModelError, TenorCurve,
    calibration::{FitMarket, finite, norm},
    profile_geometry::{
        ProfileGeometry, ProfileGeometryError, closest_profile, orthant_extrema,
        profile_cylinder_range,
    },
};
use thiserror::Error;

/// Sequential closest-profile calibration of a co-terminal swap market model.
/// Each slab retains its signed factor direction; a zero prior has no direction.
#[derive(Clone, Copy, Debug)]
pub struct MaxHomogeneityCalibration {
    pub displacement: f64,
    pub max_iterations: usize,
    /// Maximum absolute annualized volatility residual on the original market.
    pub vol_tolerance: f64,
    /// Numerical tolerance for each local minimum-deformation solve.
    pub geometry_tolerance: f64,
    /// Maximum work per local geometry solve.
    pub geometry_budget: usize,
}
#[derive(Clone, Debug)]
pub struct MaxHomogeneityFit {
    pub fit: CoterminalFit,
    /// Sum of squared changes to the individual signed factor loadings.
    pub squared_deformation: f64,
    /// As above, using the local objective's weight on each row's last slab.
    pub weighted_deformation: f64,
}

/// Local priority when the requested caplet and the prior swap variance conflict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HomogeneityPriority {
    Swaptions,
    Caplets,
    /// Interpolate the caplet-priority and swaption-priority nonnegative slab
    /// magnitudes *within each row*, with weight `w` in `[0, 1]` on swaption priority.
    SwaptionWeight(f64),
}
impl HomogeneityPriority {
    fn weight(self) -> Result<f64> {
        match self {
            Self::Swaptions => Ok(1.0),
            Self::Caplets => Ok(0.0),
            Self::SwaptionWeight(w) if (0.0..=1.0).contains(&w) => Ok(w),
            Self::SwaptionWeight(_) => Err(MarketModelError::Domain.into()),
        }
    }
}

/// A single priority projection, not a certificate of a joint market fit.
/// Errors below use the original annual vol quotes and the full frozen Jacobian.
#[derive(Clone, Debug)]
pub struct HomogeneityProjection {
    pub priority: HomogeneityPriority,
    pub swap_roots: Vec<Vec<f64>>,
    pub caplet_vols: Vec<f64>,
    pub swaption_vols: Vec<f64>,
    pub max_caplet_error: f64,
    pub max_swaption_error: f64,
    pub squared_deformation: f64,
    pub weighted_deformation: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Error)]
pub enum HomogeneityError {
    #[error(transparent)]
    Calibration(#[from] CoterminalFitError),
    #[error("no admissible local joint caplet/swaption geometry for caplet {caplet}")]
    Infeasible { caplet: usize },
    #[error("closest admissible point not resolved within the geometry budget for caplet {caplet}")]
    GeometryLimit { caplet: usize },
}
impl From<MarketModelError> for HomogeneityError {
    fn from(e: MarketModelError) -> Self {
        Self::Calibration(e.into())
    }
}
type Result<T> = std::result::Result<T, HomogeneityError>;

impl MaxHomogeneityCalibration {
    /// Preserve original swap variances and seek a fit to every caplet using
    /// adjacent-swap geometry followed by full frozen quote repricing. A global
    /// closest point in each local geometry need not minimize *book-wide* deformation.
    pub fn fit(
        &self,
        curve: &TenorCurve<f64>,
        reset_times: &[f64],
        prior: &[Vec<f64>],
        caplet_vols: &[f64],
    ) -> Result<MaxHomogeneityFit> {
        let m = self.market(curve, reset_times, prior, caplet_vols)?;
        let rows = profiles(&m, prior);
        let already_fit = max_error(&m.reprice(prior)?.0, caplet_vols) <= self.vol_tolerance;
        let fit = m.run(
            |p| rows[p + 1].adjustable && m.w[p * reset_times.len() + p + 1] != 0.,
            |working| {
                if already_fit {
                    Ok(prior.to_vec())
                } else {
                    self.pass(&m, &rows, reset_times, prior, working, None)
                }
            },
        )?;
        let (squared_deformation, weighted_deformation) = deformation(m.k, prior, &fit.swap_roots)?;
        Ok(MaxHomogeneityFit {
            fit,
            squared_deformation,
            weighted_deformation,
        })
    }

    /// Reprice one bounded priority pass; this is **not** a least-squares fit
    /// to all market quotes. Swaptions keeps each original row variance. Caplets
    /// first minimizes each adjacent caplet miss and then its swap-SD miss.
    /// On the final row its preferred total variance comes from the terminal
    /// caplet. An interior priority uses (1−w)·cap + w·swap for each slab
    /// magnitude before solving the next row. No unsupported direction is introduced;
    /// neither variance nor premium is linearly interpolated.
    pub fn project(
        &self,
        curve: &TenorCurve<f64>,
        reset_times: &[f64],
        prior: &[Vec<f64>],
        caplet_vols: &[f64],
        priority: HomogeneityPriority,
    ) -> Result<HomogeneityProjection> {
        let weight = priority.weight()?;
        let m = self.market(curve, reset_times, prior, caplet_vols)?;
        let (initial_cap, initial_swap) = m.reprice(prior)?;
        let (swap_roots, caps, swaps) =
            if max_error(&initial_cap, caplet_vols) <= self.vol_tolerance {
                (prior.to_vec(), initial_cap, initial_swap)
            } else {
                let swap_roots = self.pass(
                    &m,
                    &profiles(&m, prior),
                    reset_times,
                    prior,
                    caplet_vols,
                    Some(weight),
                )?;
                let (caps, swaps) = m.reprice(&swap_roots)?;
                (swap_roots, caps, swaps)
            };
        let max_caplet_error = max_error(&caps, caplet_vols);
        let max_swaption_error = swaps
            .iter()
            .enumerate()
            .map(|(i, a)| (a - m.totals[i] / reset_times[i].sqrt()).abs())
            .fold(0., f64::max);
        let (squared_deformation, weighted_deformation) = deformation(m.k, prior, &swap_roots)?;
        Ok(HomogeneityProjection {
            priority,
            swap_roots,
            caplet_vols: caps,
            swaption_vols: swaps,
            max_caplet_error,
            max_swaption_error,
            squared_deformation,
            weighted_deformation,
        })
    }

    fn market<'a>(
        &self,
        c: &TenorCurve<f64>,
        t: &'a [f64],
        r: &[Vec<f64>],
        v: &'a [f64],
    ) -> Result<FitMarket<'a>> {
        if self.geometry_budget == 0
            || !self.geometry_tolerance.is_finite()
            || self.geometry_tolerance <= 0.
        {
            return Err(MarketModelError::Domain.into());
        }
        Ok(FitMarket::new(
            self.displacement,
            self.max_iterations,
            self.vol_tolerance,
            c,
            t,
            r,
            v,
        )?)
    }

    fn pass(
        &self,
        m: &FitMarket<'_>,
        rows: &[Profile],
        t: &[f64],
        base: &[Vec<f64>],
        caps: &[f64],
        weight: Option<f64>,
    ) -> Result<Vec<Vec<f64>>> {
        let n = t.len();
        let k = m.k;
        let mut out = base.to_vec();
        if n == 1
            && let Some(w) = weight
            && w != 1.
            && m.totals[0] > 0.
        {
            let r = blend(finite(caps[0] * t[0].sqrt())?, m.totals[0], w);
            set_magnitude(&mut out[0], &base[0], m.totals[0], r);
        }
        for i in 1..n {
            let p = i - 1;
            let slice = i * k..(i + 1) * k;
            let row = &rows[i];
            let r = m.totals[i];
            let cap_radius = if i == n - 1 && weight.is_some_and(|w| w != 1.) {
                finite(caps[i] * t[i].sqrt())?
            } else {
                r
            };
            let wi = &m.w[p * n..(p + 1) * n];
            let w1 = wi[i];
            if row.steps.is_empty() || w1 == 0. || (!row.adjustable && weight.is_none()) {
                if let Some(w) = weight
                    && r > 0.
                    && cap_radius != r
                {
                    let pref = blend(cap_radius, r, w);
                    for h in 0..=i {
                        set_magnitude(&mut out[h][slice.clone()], &base[h][slice.clone()], r, pref);
                    }
                }
                continue;
            }
            // Folding the later inverse-Jacobian coefficients into w0 is the
            // local approximation; the outer repricer never drops the tail.
            let w0 = finite(wi[i + 1..].iter().fold(wi[p], |a, b| a + b))?;
            let mut center = Vec::with_capacity(row.steps.len());
            let mut orth = 0.0_f64;
            for h in 0..i {
                let v = &base[h][slice.clone()];
                let prev = &out[h][p * k..i * k];
                let u = row.sd[h];
                if u == 0. {
                    for &x in prev {
                        orth = orth.hypot(w0 * x);
                    }
                    continue;
                }
                let (dot, residual) = row_projection(prev, v, u);
                center.push(finite(-(w0 * dot) / w1)?);
                orth = orth.hypot(w0 * residual);
            }
            // On a locked sphere with zero center, no early rotation can
            // alter the adjacent caplet variance. The full Jacobian may still
            // price that caplet through later swaps; don't certify or reject
            // the market on the basis of the local equation.
            if weight.is_none() && row.sd[i] == 0. && center.iter().all(|&x| x == 0.) {
                continue;
            }
            finite(orth)?;
            let target = finite(caps[p] * t[p].sqrt())?;
            let early: Vec<_> = row.steps.iter().map(|&h| row.sd[h]).collect();
            let pair = |mode: Option<HomogeneityPriority>| {
                let rad = if mode == Some(HomogeneityPriority::Caplets) {
                    cap_radius
                } else {
                    r
                };
                radii(rad, target, orth, w1.abs(), &center, row.sd[i] > 0., mode)
                    .map_err(|e| geometry_error(p, e))
            };
            let solve = |(radius, cylinder)| {
                closest_profile(
                    ProfileGeometry {
                        center: &center,
                        prior: &early,
                        final_prior: row.sd[i],
                        sphere_radius: radius,
                        cylinder_radius: cylinder,
                        final_weight: last_weight(p),
                        final_allowed: row.sd[i] > 0.,
                    },
                    self.geometry_tolerance,
                    self.geometry_budget,
                )
                .map(|solution| (solution.early, solution.final_loading))
                .map_err(|e| geometry_error(p, e))
            };
            let (x, z) = match weight {
                None => solve(pair(None)?)?,
                Some(1.) => solve(pair(Some(HomogeneityPriority::Swaptions))?)?,
                Some(0.) => solve(pair(Some(HomogeneityPriority::Caplets))?)?,
                Some(w) => {
                    let cap = pair(Some(HomogeneityPriority::Caplets))?;
                    let swap = pair(Some(HomogeneityPriority::Swaptions))?;
                    let (mut x, z) = solve(cap)?;
                    if cap == swap {
                        (x, z)
                    } else {
                        let (y, s) = solve(swap)?;
                        for (a, b) in x.iter_mut().zip(y) {
                            *a = blend(*a, b, w);
                        }
                        (x, blend(z, s, w))
                    }
                }
            };
            for (&h, &amount) in row.steps.iter().zip(&x) {
                set_magnitude(
                    &mut out[h][slice.clone()],
                    &base[h][slice.clone()],
                    row.sd[h],
                    amount,
                );
            }
            if row.sd[i] > 0. {
                set_magnitude(&mut out[i][slice.clone()], &base[i][slice], row.sd[i], z);
            }
        }
        Ok(out)
    }
}

struct Profile {
    sd: Vec<f64>,
    steps: Vec<usize>,
    adjustable: bool,
}
fn profiles(m: &FitMarket<'_>, r: &[Vec<f64>]) -> Vec<Profile> {
    (0..r.len())
        .map(|i| {
            let sd: Vec<_> = r[..=i]
                .iter()
                .map(|v| norm(&v[i * m.k..(i + 1) * m.k]))
                .collect();
            let steps: Vec<_> = (0..i).filter(|&h| sd[h] > 0.).collect();
            let adjustable = !steps.is_empty() && (sd[i] > 0. || steps.len() > 1);
            Profile {
                sd,
                steps,
                adjustable,
            }
        })
        .collect()
}
// Subtract a multiple of the factor direction *before* projecting the
// perpendicular residual. Otherwise two exactly proportional raw rows can
// acquire a fictitious irreducible caplet variance solely by normalizing them.
fn row_projection(v: &[f64], axis: &[f64], sd: f64) -> (f64, f64) {
    if axis.len() == 1 {
        return (v[0] * axis[0].signum(), 0.);
    }
    let pivot = axis
        .iter()
        .enumerate()
        .fold(0, |p, (i, x)| if x.abs() > axis[p].abs() { i } else { p });
    let ratio = v[pivot] / axis[pivot];
    let multiple = if ratio.is_finite() { ratio } else { 0. };
    let residual = |x: f64, y: f64| (-multiple).mul_add(x, y);
    let dot = v
        .iter()
        .zip(axis)
        .fold(0., |s, (b, a)| (a / sd).mul_add(*b, s));
    let rem = v
        .iter()
        .zip(axis)
        .fold(0., |s, (b, a)| (a / sd).mul_add(residual(*a, *b), s));
    let perp = v.iter().zip(axis).fold(0.0_f64, |s, (b, a)| {
        s.hypot((-rem).mul_add(a / sd, residual(*a, *b)))
    });
    (dot, perp)
}
fn blend(cap: f64, swap: f64, w: f64) -> f64 {
    if w == 0. || cap == swap {
        cap
    } else if w == 1. {
        swap
    } else if cap <= swap {
        (swap - cap).mul_add(w, cap)
    } else {
        (cap - swap).mul_add(1. - w, swap)
    }
}
fn max_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}
fn set_magnitude(out: &mut [f64], base: &[f64], old: f64, new: f64) {
    if old == new {
        out.copy_from_slice(base);
        return;
    }
    for (x, a) in out.iter_mut().zip(base) {
        *x = (a / old) * new;
    }
}
fn last_weight(p: usize) -> f64 {
    if p > 1 { (p - 1) as f64 / 2. } else { 1. }
}
fn deformation(k: usize, base: &[Vec<f64>], new: &[Vec<f64>]) -> Result<(f64, f64)> {
    let (mut d, mut w) = (0.0_f64, 0.0_f64);
    for (h, (a, b)) in base.iter().zip(new).enumerate() {
        for (j, (u, v)) in a.iter().zip(b).enumerate() {
            let i = j / k;
            let diff = u - v;
            d = d.hypot(diff);
            w = w.hypot(if h == i && i > 0 {
                last_weight(i - 1).sqrt() * diff
            } else {
                diff
            });
        }
    }
    Ok((finite(d * d)?, finite(w * w)?))
}

fn geometry_error(p: usize, e: ProfileGeometryError) -> HomogeneityError {
    match e {
        ProfileGeometryError::Infeasible => HomogeneityError::Infeasible { caplet: p },
        ProfileGeometryError::Budget => HomogeneityError::GeometryLimit { caplet: p },
        ProfileGeometryError::InvalidInput => MarketModelError::Domain.into(),
        ProfileGeometryError::Numerical => MarketModelError::Numerical.into(),
    }
}
// Pair each extreme dot product c·v with its actual perpendicular norm.
// Avoid subtracting squares when the local caplet is nearly deterministic.
fn extreme_rays(c: &[f64]) -> [(f64, f64); 2] {
    let (lo, hi) = orthant_extrema(c);
    let perp = |z: f64, maximum: bool| {
        if (maximum && z > 0.) || (!maximum && z < 0.) {
            c.iter()
                .filter(|&&x| if maximum { x < 0. } else { x > 0. })
                .copied()
                .fold(0., f64::hypot)
        } else {
            let mut used = false;
            c.iter()
                .copied()
                .filter(|x| {
                    if !used && *x == z {
                        used = true;
                        false
                    } else {
                        true
                    }
                })
                .fold(0., f64::hypot)
        }
    };
    [(lo, perp(lo, false)), (hi, perp(hi, true))]
}

fn sqrt_difference(a: f64, b: f64) -> f64 {
    if a == 0. || a <= b {
        0.
    } else {
        (a - b).sqrt() * a.sqrt() * (1. + b / a).sqrt()
    }
}

// Select exact radii, or the boundary pair for a stated priority. For a fixed
// early norm y, distances range from hypot(y−max c·v,peri) to the analogous
// minimum-direction distance. The final coordinate permits every y in [0,R].
fn radii(
    r: f64,
    target: f64,
    orth: f64,
    w: f64,
    c: &[f64],
    last: bool,
    priority: Option<HomogeneityPriority>,
) -> std::result::Result<(f64, f64), ProfileGeometryError> {
    let tol = 64. * (c.len() + 1) as f64 * f64::EPSILON;
    if priority.is_none() && orth - target > tol * orth.max(target) {
        return Err(ProfileGeometryError::Infeasible);
    }
    let mut s = sqrt_difference(target, orth) / w;
    if !s.is_finite() {
        return Err(ProfileGeometryError::Numerical);
    }
    let Some(priority) = priority else {
        return Ok((r, s));
    };
    let (low, high) = profile_cylinder_range(c, r, last)?;
    if priority == HomogeneityPriority::Swaptions {
        return Ok((r, s.clamp(low, high)));
    }
    let [minimum, maximum] = extreme_rays(c);
    // Clip first to the target attainable by *any* nonnegative early
    // profile, before considering the preferred swap variance.
    s = s.max(maximum.0.min(0.).hypot(maximum.1));
    if s >= low && s <= high {
        return Ok((r, s));
    }
    let mut nearest = None;
    for (proj, perp) in [minimum, maximum] {
        if perp - s > tol * s.max(perp) {
            continue;
        }
        let delta = sqrt_difference(s, perp);
        // All boundary radii are on the two extremal rays. Use the root
        // product for the small conjugate to avoid cancellation near zero.
        let large = proj + delta.copysign(proj);
        let c_norm = proj.hypot(perp);
        let small = if large == 0. {
            0.
        } else {
            ((c_norm - s) / large) * c_norm + ((c_norm - s) / large) * s
        };
        for y in [large, small] {
            if y >= 0.
                && y.is_finite()
                && nearest.is_none_or(|z: f64| (y - r).abs() < (z - r).abs())
            {
                nearest = Some(y);
            }
        }
    }
    nearest
        .map(|y| (y, s))
        .ok_or(ProfileGeometryError::Numerical)
}
