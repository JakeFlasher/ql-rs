//! Likelihood-ratio directional risks for deterministic translations of the
//! observed log increments. Covariance, initial prices and payoff are fixed;
//! the payoff must have the corresponding Gaussian-weighted moments.
use crate::{DatedLognormalPath, EquityPathError as Error, EquityPathEstimate, EquitySamplingPlan};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};
use ql_ad::ScaledJetCoeff as Wide;

type Result<T> = std::result::Result<T, Error>;
fn rational(x: f64) -> Q {
    Q::from_float(x).expect("validated finite binary64")
}
fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or(Error::Numerical)
}
fn direction(x: &Q) -> Result<f64> {
    let d = finite(x.to_f64().ok_or(Error::Numerical)?)?;
    if d == 0. && !x.is_zero() {
        Err(Error::Numerical)
    } else {
        Ok(d)
    }
}
fn require_finite(xs: &[f64]) -> Result<()> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Numerical)
    }
}
fn near_cancellation(v: Wide, scale: Wide) -> bool {
    !scale.is_zero() && (v.is_zero() || v.exp2 < scale.exp2 - 32)
}

/// For independent standard normals Z, perturb their mean to εh; the
/// observed law Y=m+BZ then has mean m+εBh. This is neither a spot delta
/// nor a change in volatility. Different h with the same Bh can differ in
/// sampling variance. No inversion or regularization of B is performed.
#[derive(Clone, Debug)]
pub struct DatedGaussianTilt<'a> {
    path: &'a DatedLognormalPath,
    h: Vec<f64>,
    increments: Vec<f64>,
    h2: Wide,
    exact_h2: Q,
    noop: bool,
}

impl<'a> DatedGaussianTilt<'a> {
    /// Independent coordinates follow the exact path layout, including
    /// volatility/correlation knots between requested observation dates.
    pub fn from_normal_shift(path: &'a DatedLognormalPath, h: &[f64]) -> Result<Self> {
        if h.len() != path.normal_count() {
            return Err(Error::Shape);
        }
        require_finite(h)?;
        let n = path.assets().len();
        let mut increments = vec![0.; path.dates().len().checked_mul(n).ok_or(Error::Shape)?];
        let q: Vec<_> = h.iter().copied().map(rational).collect();
        let mut offset = 0;
        for cells in path
            .cells()
            .chunk_by(|a, b| a.observation_index() == b.observation_index())
        {
            let begin = cells[0].observation_index() * n;
            for (i, output) in increments[begin..begin + n].iter_mut().enumerate() {
                let mut d = Q::zero();
                for (cell, hs) in cells.iter().zip(q[offset..].chunks_exact(n)) {
                    for (&b, h) in cell.loadings()[i].iter().zip(hs) {
                        if b != 0. && !h.is_zero() {
                            d += rational(b) * h;
                        }
                    }
                }
                *output = direction(&d)?;
            }
            offset += cells.len() * n;
        }
        // Every nonzero exact direction has survived conversion. No rank
        // tolerance or rounded-to-zero dot product certifies a null risk.
        let noop = increments.iter().all(|&x| x == 0.);
        let exact_h2 = if noop {
            Q::zero()
        } else {
            q.iter().map(|x| x * x).sum()
        };
        let h2 = h.iter().fold(Wide::ZERO, |a, &x| a + Wide::from_f64(x) * x);
        Ok(Self {
            path,
            h: h.to_vec(),
            increments,
            h2,
            exact_h2,
            noop,
        })
    }

    /// Input λ is an observation-space *tilt*, not a requested mean shift.
    /// Form h=Bᵀλ (round each independent coordinate once), then report Bh.
    /// In exact arithmetic this is the minimum-norm lift for the induced
    /// shift BBᵀλ. Multipliers on as-of/deterministic rows have no effect.
    pub fn from_observation_tilt(path: &'a DatedLognormalPath, lambda: &[f64]) -> Result<Self> {
        let n = path.assets().len();
        if path.dates().len().checked_mul(n) != Some(lambda.len()) {
            return Err(Error::Shape);
        }
        require_finite(lambda)?;
        let q: Vec<_> = lambda.iter().copied().map(rational).collect();
        let mut h = Vec::with_capacity(path.normal_count());
        for c in path.cells() {
            let i = c.observation_index() * n;
            for j in 0..n {
                let mut v = Q::zero();
                for (l, row) in q[i..i + n].iter().zip(c.loadings()) {
                    if !l.is_zero() && row[j] != 0. {
                        v += l * rational(row[j]);
                    }
                }
                h.push(direction(&v)?);
            }
        }
        Self::from_normal_shift(path, &h)
    }

    pub fn normal_shift(&self) -> &[f64] {
        &self.h
    }
    /// Time-major mean shifts of the observed *increments*, not cumulative
    /// log-level changes. An observation at as-of has an all-zero row.
    pub fn log_increment_shift(&self) -> &[f64] {
        &self.increments
    }

    /// [cash, first, second] contributions on the same supplied normal path.
    /// Cash must depend on economic observations, not directly on unobserved
    /// factor noise. The fixed centering amount is in the same units as cash;
    /// do not substitute the mean of the same sample.
    pub fn contributions(&self, z: &[f64], cash: f64, center: f64) -> Result<[f64; 3]> {
        if z.len() != self.h.len() {
            return Err(Error::Shape);
        }
        require_finite(z)?;
        finite(cash)?;
        finite(center)?;
        if self.noop || cash == center {
            return Ok([cash, 0., 0.]);
        }
        let (mut u, mut l1) = (Wide::ZERO, Wide::ZERO);
        for (&h, &z) in self.h.iter().zip(z) {
            let t = Wide::from_f64(h) * z;
            u = u + t;
            l1 = l1 + if t.hi < 0. { -t } else { t };
        }
        let sq = u * u;
        let v = sq - self.h2;
        if near_cancellation(u, l1) || near_cancellation(v, self.h2) {
            // Preserve a small coordinate after cancelling huge squared terms.
            // E.g. h=(2^700,1), z=(1,0) has second score exactly −1.
            let dot: Q = self
                .h
                .iter()
                .zip(z)
                .filter(|(h, z)| **h != 0. && **z != 0.)
                .map(|(&h, &z)| rational(h) * rational(z))
                .sum();
            let x = rational(cash) - rational(center);
            let round = |x: Q| finite(x.to_f64().ok_or(Error::Numerical)?);
            Ok([
                cash,
                round(&x * &dot)?,
                round(x * (&dot * &dot - &self.exact_h2))?,
            ])
        } else {
            let x = Wide::from_f64(cash) - Wide::from_f64(center);
            Ok([cash, finite((x * u).to_f64())?, finite((x * v).to_f64())?])
        }
    }

    /// Evaluate supplied normals; all three entries use this exact same path.
    pub fn evaluate<E: From<Error>>(
        &self,
        normals: &[f64],
        center: f64,
        cash: impl FnOnce(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[f64; 3], E> {
        self.evaluate_scenario(normals, center, |s| cash(s.increments()))
    }

    /// Like evaluate, but retains common-factor contrasts before rounding
    /// individual increments. Suitable for a payoff decided by a close rank.
    pub fn evaluate_scenario<E: From<Error>>(
        &self,
        normals: &[f64],
        center: f64,
        cash: impl FnOnce(crate::EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[f64; 3], E> {
        finite(center)?;
        let mut rows = vec![0.; self.increments.len()];
        let sc = self.path.scenario(normals, &mut rows)?;
        Ok(self.contributions(normals, cash(sc)?, center)?)
    }

    /// MC pairs or randomized-net replicates, shared by all three estimates.
    pub fn estimate<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        center: f64,
        mut cash: impl FnMut(&[f64]) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[EquityPathEstimate; 3], E> {
        self.estimate_scenarios(plan, center, |s| cash(s.increments()))
    }

    /// Scenario-aware price and the two mean-shift risks. A proven null
    /// direction has exact zero risks even when its price still needs sampling.
    pub fn estimate_scenarios<'s, E: From<Error>>(
        &self,
        plan: impl Into<EquitySamplingPlan<'s>>,
        center: f64,
        mut cash: impl FnMut(crate::EquityPathScenario<'_>) -> std::result::Result<f64, E>,
    ) -> std::result::Result<[EquityPathEstimate; 3], E> {
        finite(center)?;
        if self.noop {
            let z = EquityPathEstimate::exact(0.)?;
            return Ok([self.path.estimate_scenarios(plan, cash)?, z, z]);
        }
        self.path.estimate_joint(plan, |sc, z| {
            Ok(self.contributions(z, cash(sc)?, center)?)
        })
    }
}
