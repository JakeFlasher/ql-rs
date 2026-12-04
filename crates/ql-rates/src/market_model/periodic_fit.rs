use super::{
    ForwardDynamics, HomogeneityError, HomogeneityPriority, MarketModelError,
    MaxHomogeneityCalibration, MaxHomogeneityFit, PeriodicSwaptionPrior, TenorCurve,
};
use nalgebra::{DMatrix, DVector};
use thiserror::Error;

/// Jointly calibrate fine caplets and periodic co-terminal swaptions in shifted-log
/// quote units, using the initial single-curve Jacobians for both markets.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicCalibration {
    pub inner: MaxHomogeneityCalibration,
    /// Number of accepted scale vectors, including the initial one.
    pub max_iterations: usize,
    /// Maximum number of trial scale valuations, including finite differences.
    pub max_evaluations: usize,
    /// Maximum absolute error in annualized volatility on either original market.
    pub vol_tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct PeriodicFit {
    /// Scales actually used to generate the fitted prior, not a proposed next update.
    pub applied_scales: Vec<f64>,
    pub fine_fit: MaxHomogeneityFit,
    pub coarse_swaption_vols: Vec<f64>,
    pub iterations: usize,
    pub evaluations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodicStop {
    IterationLimit,
    EvaluationLimit,
    Stalled,
}

#[derive(Clone, Copy, Debug, PartialEq, Error)]
pub enum PeriodicFitError {
    #[error(transparent)]
    Market(#[from] MarketModelError),
    #[error(transparent)]
    Inner(#[from] HomogeneityError),
    #[error("single terminal reset caplet and restricted swaption quotes are incompatible")]
    IncompatibleTerminal,
    #[error("coarse swaption {coarse} violates bounds from the fine caplet variances")]
    IncompatibleVariance { coarse: usize },
    #[error(
        "periodic calibration stopped ({reason:?}) after {iterations} iterates and {evaluations} valuations; max annual vol errors {caplet_error}, {swaption_error}"
    )]
    Search {
        reason: PeriodicStop,
        iterations: usize,
        evaluations: usize,
        caplet_error: f64,
        swaption_error: f64,
        inner_error: Option<HomogeneityError>,
    },
}

type Result<T> = std::result::Result<T, PeriodicFitError>;

struct QuoteMap<'a> {
    resets: &'a [f64],
    coarse_bonds: &'a [usize],
    factors: usize,
    // Both sets of rows act directly on the original fine swap noise basis.
    fine: Vec<f64>,
    coarse: Vec<f64>,
    from_forwards: Vec<f64>,
}

fn identity(n: usize) -> std::result::Result<Vec<f64>, MarketModelError> {
    let mut m = vec![0.; n.checked_mul(n).ok_or(MarketModelError::Shape)?];
    for j in 0..n {
        m[j * n + j] = 1.;
    }
    Ok(m)
}

impl<'a> QuoteMap<'a> {
    fn new(
        curve: &TenorCurve<f64>,
        p: &'a PeriodicSwaptionPrior,
        displacement: f64,
    ) -> std::result::Result<Self, MarketModelError> {
        let resets = p.reset_times();
        let n = resets.len();
        let m = p.coarse_targets().len();
        if curve.forwards().len() != n {
            return Err(MarketModelError::Shape);
        }
        let coarse_curve = p.restriction().curve(curve)?;
        let fd = ForwardDynamics::DisplacedLognormal(vec![displacement; n]);
        let cd = ForwardDynamics::DisplacedLognormal(vec![displacement; m]);
        let id = identity(n)?;
        let fine = curve.forward_factor_root(0, n, &id, &fd, &fd)?;
        let y = p.restriction().factor_root(curve, 0, n, &id, &fd, &cd)?;
        let z = coarse_curve.coterminal_factor_root(0, m, &identity(m)?, &cd, &cd)?;
        // Composing maps avoids imposing factors<=coarse rates on the noise basis.
        let product =
            |a: &[f64], b: &[f64], k: usize| -> std::result::Result<Vec<f64>, MarketModelError> {
                let mut out = vec![0.; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let x = (0..k).fold(0., |s, h| a[i * k + h].mul_add(b[h * n + j], s));
                        if !x.is_finite() {
                            return Err(MarketModelError::Numerical);
                        }
                        out[i * n + j] = x;
                    }
                }
                Ok(out)
            };
        let from_forwards = product(&z, &y, m)?;
        let coarse = product(&from_forwards, &fine, n)?;
        Ok(Self {
            resets,
            coarse_bonds: p.coarse_bonds(),
            factors: p.factors(),
            fine,
            coarse,
            from_forwards,
        })
    }

    // A forward's accumulated loading up to an earlier exercise cannot
    // exceed its caplet standard deviation. At its own reset that norm is known.
    fn check_variance_bounds(&self, caps: &[f64], quotes: &[f64], tol: f64) -> Result<()> {
        let n = self.resets.len();
        for (c, (&a, &quote)) in self.coarse_bonds.iter().zip(quotes).enumerate() {
            let w = &self.from_forwards[c * n..(c + 1) * n];
            let t = self.resets[a].sqrt();
            let other = (a + 1..n).fold(0., |s, i| {
                s + w[i].abs() * (caps[i] + tol) * (self.resets[i].sqrt() / t)
            });
            let (lo, hi) = (
                w[a].abs() * (caps[a] - tol).max(0.) - other,
                w[a].abs() * (caps[a] + tol) + other,
            );
            let eps = 128. * n as f64 * f64::EPSILON;
            if (hi.is_finite() && quote - tol > hi + eps * hi.max(quote))
                || (lo.is_finite() && lo - quote > tol + eps * hi.max(quote))
            {
                return Err(PeriodicFitError::IncompatibleVariance { coarse: c });
            }
        }
        Ok(())
    }

    fn vols(
        &self,
        roots: &[Vec<f64>],
    ) -> std::result::Result<(Vec<f64>, Vec<f64>), MarketModelError> {
        let n = self.resets.len();
        let k = self.factors;
        if roots.len() != n || roots.iter().any(|r| n.checked_mul(k) != Some(r.len())) {
            return Err(MarketModelError::Shape);
        }
        for (h, r) in roots.iter().enumerate() {
            if r.iter().any(|x| !x.is_finite()) || r[..h * k].iter().any(|&x| x != 0.) {
                return Err(MarketModelError::Domain);
            }
        }
        let eval = |j: usize, w: &[f64]| {
            let mut s = 0.0_f64;
            for r in &roots[..=j] {
                for f in 0..k {
                    let b = (j..n).fold(0., |v, i| w[i].mul_add(r[i * k + f], v));
                    s = s.hypot(b);
                }
            }
            let v = s / self.resets[j].sqrt();
            v.is_finite()
                .then_some(v)
                .ok_or(MarketModelError::Numerical)
        };
        let f = self
            .fine
            .chunks_exact(n)
            .enumerate()
            .map(|(i, w)| eval(i, w))
            .collect::<std::result::Result<_, _>>()?;
        let c = self
            .coarse
            .chunks_exact(n)
            .zip(self.coarse_bonds)
            .map(|(w, &i)| eval(i, w))
            .collect::<std::result::Result<_, _>>()?;
        Ok((f, c))
    }
}
impl PeriodicSwaptionPrior {
    /// Independently of the prior scales, reprice fine caplets and restricted
    /// co-terminal swaptions from signed fine swap roots. A coarse rate stops
    /// accumulating variance at its first fixing, not the last fine rate it spans.
    pub fn market_vols(
        &self,
        curve: &TenorCurve<f64>,
        displacement: f64,
        roots: &[Vec<f64>],
    ) -> std::result::Result<(Vec<f64>, Vec<f64>), MarketModelError> {
        QuoteMap::new(curve, self, displacement)?.vols(roots)
    }
}

// A zero terminal cap freezes the last swap. The penultimate fine forward's
// whole variance then comes from its own swap row, whose norm the inner fit
// cannot change. If only one positive pillar shapes that row, its scale is
// identified; asking the inner fit to correct it creates a spurious residual.
fn terminal_anchor(prior: &PeriodicSwaptionPrior, caps: &[f64]) -> Option<(usize, usize)> {
    let p = caps.len().checked_sub(2)?;
    if caps[p + 1] != 0. || caps[p] == 0. {
        return None;
    }
    let q = prior.coarse_targets();
    let knots = &prior.coarse_bonds()[..q.len()];
    let hi = knots.partition_point(|&b| b < p);
    let j = if hi == 0 {
        0
    } else if hi == q.len() {
        hi - 1
    } else if knots[hi] == p || q[hi - 1] == 0. {
        hi
    } else if q[hi] == 0. {
        hi - 1
    } else {
        return None;
    };
    (q[j] > 0.).then_some((p, j))
}

struct Trial {
    anchor_vol: Option<f64>,
    scales: Vec<f64>,
    coarse: Vec<f64>,
    residual: Vec<f64>,
    fine_fit: std::result::Result<MaxHomogeneityFit, HomogeneityError>,
    cap_error: f64,
    coarse_error: f64,
    rms: f64,
}

impl Trial {
    fn accepted(&self, tol: f64) -> bool {
        self.fine_fit.is_ok() && self.cap_error.max(self.coarse_error) <= tol
    }
    fn improves(&self, old: &Trial, tol: f64) -> bool {
        if old.accepted(tol) {
            return self.accepted(tol) && self.rms < old.rms;
        }
        self.accepted(tol)
            || self.rms < old.rms * (1. - 16. * f64::EPSILON)
            || (self.rms <= old.rms && self.fine_fit.is_ok() && old.fine_fit.is_err())
    }
    fn finish(self, iterations: usize, evaluations: usize) -> Result<PeriodicFit> {
        Ok(PeriodicFit {
            applied_scales: self.scales,
            fine_fit: self.fine_fit?,
            coarse_swaption_vols: self.coarse,
            iterations,
            evaluations,
        })
    }
    fn error(
        &self,
        reason: PeriodicStop,
        iterations: usize,
        evaluations: usize,
    ) -> PeriodicFitError {
        PeriodicFitError::Search {
            reason,
            iterations,
            evaluations,
            caplet_error: self.cap_error,
            swaption_error: self.coarse_error,
            inner_error: self.fine_fit.as_ref().err().copied(),
        }
    }
}
struct Market<'a> {
    cfg: MaxHomogeneityCalibration,
    curve: &'a TenorCurve<f64>,
    prior: &'a PeriodicSwaptionPrior,
    caps: &'a [f64],
    map: QuoteMap<'a>,
    anchor: Option<(usize, usize)>,
    evaluations: usize,
}
impl Market<'_> {
    fn evaluate(&mut self, scales: Vec<f64>) -> Result<Trial> {
        self.evaluations += 1;
        let n = self.caps.len();
        let base = self.prior.roots(&scales, self.caps[n - 1])?;
        let anchor_vol = self.anchor.map(|(p, _)| {
            let k = self.map.factors;
            let sd = base[..=p]
                .iter()
                .flat_map(|r| &r[p * k..(p + 1) * k])
                .copied()
                .fold(0., f64::hypot);
            sd / self.map.resets[p].sqrt() * self.map.fine[p * n + p].abs()
        });
        let (fit, (fine, coarse)) = if let Some((p, _)) = self.anchor
            && let Some(v) = anchor_vol
            && (v - self.caps[p]).abs() > self.cfg.vol_tolerance
        {
            // No reallocation among slabs can repair this particular scale.
            (
                Err(HomogeneityError::Infeasible { caplet: p }),
                self.map.vols(&base)?,
            )
        } else {
            let fit = self.cfg.fit(self.curve, self.map.resets, &base, self.caps);
            let (fine, coarse) = match &fit {
                Ok(fit) => self.map.vols(&fit.fit.swap_roots)?,
                Err(e @ HomogeneityError::GeometryLimit { .. }) => return Err((*e).into()),
                Err(
                    HomogeneityError::Infeasible { .. }
                    | HomogeneityError::Calibration(
                        super::CoterminalFitError::Infeasible { .. }
                        | super::CoterminalFitError::NotConverged { .. },
                    ),
                ) => {
                    // A swap-budget-preserving diagnostic guides the scale search
                    // out of infeasible regions. It can never become a PeriodicFit.
                    match self.cfg.project(
                        self.curve,
                        self.map.resets,
                        &base,
                        self.caps,
                        HomogeneityPriority::Swaptions,
                    ) {
                        Ok(partial) => self.map.vols(&partial.swap_roots)?,
                        // If the local projection is also unresolved, the prior
                        // alone can guide a trial, never certify the fitted market.
                        Err(
                            HomogeneityError::Infeasible { .. }
                            | HomogeneityError::Calibration(super::CoterminalFitError::Market(
                                MarketModelError::Numerical,
                            )),
                        ) => self.map.vols(&base)?,
                        Err(e) => return Err(e.into()),
                    }
                }
                Err(e) => return Err((*e).into()),
            };
            (fit, (fine, coarse))
        };
        let d: Vec<_> = fine
            .iter()
            .chain(&coarse)
            .zip(self.caps.iter().chain(self.prior.coarse_targets()))
            .map(|(x, q)| x - q)
            .collect();
        let err = |v: &[f64]| v.iter().fold(0.0_f64, |z, v| z.max(v.abs()));
        let norm = (d.len() as f64).sqrt();
        let rms = d.iter().fold(0.0_f64, |s, v| s.hypot(v / norm));
        Ok(Trial {
            anchor_vol,
            scales,
            coarse,
            cap_error: err(&d[..n]),
            coarse_error: err(&d[n..]),
            rms,
            residual: d,
            fine_fit: fit,
        })
    }
    fn trial(&mut self, scales: &[f64], step: &[f64], alpha: f64) -> Result<Option<Trial>> {
        let proposal: Vec<_> = scales
            .iter()
            .zip(step)
            .map(|(&s, &z)| s * (alpha * z).exp())
            .collect();
        if proposal == scales || proposal.iter().any(|s| !s.is_finite() || *s <= 0.) {
            return Ok(None);
        }
        match self.evaluate(proposal) {
            Ok(p) => Ok(Some(p)),
            // A legal log step may still give an unrepresentable or locally
            // infeasible trial. Backtrack; don't silently replace the initial market.
            Err(
                PeriodicFitError::Market(MarketModelError::Numerical | MarketModelError::Domain)
                | PeriodicFitError::Inner(
                    HomogeneityError::Infeasible { .. }
                    | HomogeneityError::Calibration(super::CoterminalFitError::Market(
                        MarketModelError::Numerical,
                    )),
                ),
            ) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl PeriodicCalibration {
    /// Search for positive pillar amplitudes in log coordinates. Fine and
    /// coarse quotes are both repriced from the returned roots. The search
    /// neither promises unique scales nor certifies that a stalled market is infeasible.
    pub fn fit(
        &self,
        curve: &TenorCurve<f64>,
        prior: &PeriodicSwaptionPrior,
        caplet_vols: &[f64],
        initial_scales: &[f64],
    ) -> Result<PeriodicFit> {
        let t = prior.reset_times();
        let q = prior.coarse_targets();
        let n = t.len();
        let m = q.len();
        if caplet_vols.len() != n || initial_scales.len() != m {
            return Err(MarketModelError::Shape.into());
        }
        if self.max_iterations == 0
            || self.max_evaluations == 0
            || !self.inner.vol_tolerance.is_finite()
            || self.inner.vol_tolerance <= 0.
            || !self.vol_tolerance.is_finite()
            || self.vol_tolerance <= 0.
            || caplet_vols.iter().any(|v| !v.is_finite() || *v < 0.)
            || initial_scales.iter().any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(MarketModelError::Domain.into());
        }
        let map = QuoteMap::new(curve, prior, self.inner.displacement)?;
        if prior.coarse_bonds()[m - 1] == n - 1 {
            let v = caplet_vols[n - 1] * map.coarse[m * n - 1].abs() / map.fine[n * n - 1].abs();
            if !v.is_finite() {
                return Err(MarketModelError::Numerical.into());
            }
            if (v - q[m - 1]).abs() > self.vol_tolerance + 64. * f64::EPSILON * v.max(q[m - 1]) {
                return Err(PeriodicFitError::IncompatibleTerminal);
            }
        }
        map.check_variance_bounds(caplet_vols, q, self.vol_tolerance)?;
        let inner = MaxHomogeneityCalibration {
            vol_tolerance: self.inner.vol_tolerance.min(self.vol_tolerance),
            ..self.inner
        };
        let anchor = terminal_anchor(prior, caplet_vols);
        let mut market = Market {
            anchor,
            cfg: inner,
            curve,
            prior,
            caps: caplet_vols,
            map,
            evaluations: 0,
        };
        let mut current = market.evaluate(initial_scales.to_vec())?;
        // An amplitude multiplying a zero market pillar is unidentifiable, not
        // a reason to silently omit that pillar's commercial quote residual.
        let active: Vec<_> = (0..m)
            .filter(|&j| q[j] > 0. && anchor.is_none_or(|(_, k)| k != j))
            .collect();
        for it in 1..=self.max_iterations {
            if current.accepted(self.vol_tolerance) {
                return current.finish(it, market.evaluations);
            }
            if it == self.max_iterations {
                return Err(current.error(PeriodicStop::IterationLimit, it, market.evaluations));
            }
            if market.evaluations >= self.max_evaluations {
                return Err(current.error(PeriodicStop::EvaluationLimit, it, market.evaluations));
            }
            if it == 1
                && let Some((p, j)) = anchor
                && let Some(v) = current.anchor_vol
            {
                let target = caplet_vols[p];
                if (v - target).abs() > 32. * n as f64 * f64::EPSILON * v.max(target) {
                    let mut scales = current.scales.clone();
                    let x = scales[j] * (target / v);
                    scales[j] = if x.is_normal() {
                        x
                    } else {
                        (scales[j].ln() + target.ln() - v.ln()).exp()
                    };
                    if !scales[j].is_finite() || scales[j] <= 0. {
                        return Err(MarketModelError::Numerical.into());
                    }
                    // This is a new applied prior: it costs a valuation and an
                    // iterate. All later trials leave the identified scale fixed.
                    current = market.evaluate(scales)?;
                    continue;
                }
            }
            let mut best: Option<Trial> = None;
            let mut retain = |v: Trial| {
                if v.improves(&current, self.vol_tolerance)
                    && best
                        .as_ref()
                        .is_none_or(|b| v.improves(b, self.vol_tolerance))
                {
                    best = Some(v);
                }
            };
            let mut jac = DMatrix::zeros(n + m, active.len());
            for (col, &j) in active.iter().enumerate() {
                let mut axis = vec![0.; m];
                axis[j] = 1.;
                for h in [1e-4, -1e-4] {
                    if market.evaluations >= self.max_evaluations {
                        break;
                    }
                    if let Some(trial) = market.trial(&current.scales, &axis, h)? {
                        if trial.accepted(self.vol_tolerance) {
                            return trial.finish(it + 1, market.evaluations);
                        }
                        for (i, (a, b)) in trial.residual.iter().zip(&current.residual).enumerate()
                        {
                            jac[(i, col)] = (a - b) / h;
                        }
                        retain(trial);
                        break;
                    }
                }
            }
            // Rank-revealing least squares retains coupled and zero-target
            // residuals; unresolved log-scale directions are left unchanged.
            let scale = jac.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            let mut directions = vec![];
            if scale.is_finite() && scale > 0. && !active.is_empty() {
                jac.apply(|v| *v /= scale);
                let rhs =
                    DVector::from_iterator(n + m, current.residual.iter().map(|x| -x / scale));
                if rhs.iter().all(|v| v.is_finite())
                    && let Some(svd) = nalgebra::linalg::SVD::try_new(
                        jac,
                        true,
                        true,
                        f64::EPSILON,
                        64usize.saturating_mul(active.len()),
                    )
                {
                    let largest = svd.singular_values.max();
                    if let Ok(dy) = svd.solve(&rhs, largest * f64::EPSILON.sqrt()) {
                        let limit = dy.iter().fold(1.0_f64, |s, v| s.max(v.abs()));
                        let mut v = vec![0.; m];
                        for (&j, &d) in active.iter().zip(dy.iter()) {
                            v[j] = d / limit;
                        }
                        if v.iter().all(|x| x.is_finite()) {
                            directions.push(v);
                        }
                    }
                }
            }
            let mut ratio = vec![0.; m];
            for &j in &active {
                ratio[j] = if current.coarse[j] > 0. {
                    (q[j].ln() - current.coarse[j].ln()).clamp(-1., 1.)
                } else {
                    1.
                };
            }
            directions.push(ratio);
            for v in directions {
                for a in [1., 0.5, 0.25, 0.125, 0.0625] {
                    if market.evaluations >= self.max_evaluations {
                        break;
                    }
                    if let Some(next) = market.trial(&current.scales, &v, a)? {
                        if next.accepted(self.vol_tolerance) {
                            return next.finish(it + 1, market.evaluations);
                        }
                        let good = next.rms < current.rms;
                        retain(next);
                        if good {
                            break;
                        }
                    }
                }
            }
            if best.is_none() {
                'mesh: for h in [0.25, 0.05, 0.01, 0.002] {
                    for &j in &active {
                        for sign in [1., -1.] {
                            if market.evaluations >= self.max_evaluations {
                                break 'mesh;
                            }
                            let mut e = vec![0.; m];
                            e[j] = sign;
                            if let Some(trial) = market.trial(&current.scales, &e, h)?
                                && trial.improves(&current, self.vol_tolerance)
                            {
                                best = Some(trial);
                                break 'mesh;
                            }
                        }
                    }
                }
            }
            let Some(v) = best else {
                let reason = if market.evaluations >= self.max_evaluations {
                    PeriodicStop::EvaluationLimit
                } else {
                    PeriodicStop::Stalled
                };
                return Err(current.error(reason, it, market.evaluations));
            };
            current = v;
        }
        unreachable!("positive iteration bound")
    }
}
