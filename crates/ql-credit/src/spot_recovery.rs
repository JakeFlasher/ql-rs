//! Single-name Gaussian recovery *at default*. The recovery and default
//! latents share the supplied market factors but have independent idiosyncratics.
use crate::TrancheError;
use ql_math::{bivariate_normal_cdf_from_factors, inv_norm_cdf_f64, norm_cdf, norm_pdf};

/// One joint default/recovery draw; reuse it across horizons and default
/// buckets. Loss is a fraction of original name face.
#[derive(Clone, Copy, Debug)]
pub struct GaussianSpotDraw {
    default_latent: f64,
    recovery: f64,
    loss_given_default: f64,
}

impl GaussianSpotDraw {
    pub fn default_latent(&self) -> f64 {
        self.default_latent
    }
    pub fn recovery(&self) -> f64 {
        self.recovery
    }
    /// Evaluated as a normal tail rather than 1 minus rounded recovery.
    pub fn loss_given_default(&self) -> f64 {
        self.loss_given_default
    }
    pub fn loss_at(&self, pd: f64) -> Result<f64, TrancheError> {
        probability(pd)?;
        Ok(
            if pd == 1. || (pd > 0. && self.default_latent <= inv_norm_cdf_f64(pd)) {
                self.loss_given_default
            } else {
                0.
            },
        )
    }
}

/// Li's Gaussian spot recovery (eqs. 42–45), with signed multifactor loadings.
/// Shape a>0 sets dispersion: larger a concentrates recovery at its market mean.
#[derive(Clone, Debug)]
pub struct GaussianSpotRecovery {
    defaults: Vec<f64>,
    recoveries: Vec<f64>,
    // Coefficients of U=(W-cY)/v, where c=cov(W,Y), v²=var(W-cY).
    residual: Vec<f64>,
    sd: f64,
    c: f64,
    v: f64,
    default_idio: f64,
    recovery_idio: f64,
    lambda: f64, // 1/hypot(1,a)
    kappa: f64,  // a/hypot(1,a)
    h: f64,
    denom: f64,
    market: f64,
    r: f64,
}

fn probability(p: f64) -> Result<(), TrancheError> {
    (0. ..=1.)
        .contains(&p)
        .then_some(())
        .ok_or(TrancheError::Domain)
}

// Product and summation roundoff matter in 1−||d||² and in a signed dot
// of almost collinear loadings. Do not square a rounded loading norm.
fn dot(terms: impl Iterator<Item = (f64, f64)> + Clone, bias: f64) -> f64 {
    let n = terms.size_hint().1.unwrap_or(usize::MAX);
    let sum = |scale: f64| {
        let (mut h, mut l) = (bias * scale, 0.);
        for (a, b) in terms.clone() {
            let b = b * scale;
            let p = a * b;
            let t = h + p;
            l += a.mul_add(b, -p)
                + if h.abs() >= p.abs() {
                    (h - t) + p
                } else {
                    (p - t) + h
                };
            h = t;
        }
        (h + l) / scale
    };
    let v = sum(1.);
    if v.is_finite() {
        v
    } else {
        // Loadings are bounded. Scale before adding extreme observations that
        // could otherwise overflow transiently and then cancel.
        sum(2f64.powi(-((usize::BITS - n.leading_zeros()) as i32) - 1))
    }
}

fn joint(x: f64, y: f64, shared: f64, independent: f64, cp: f64) -> Result<f64, TrancheError> {
    let loss = bivariate_normal_cdf_from_factors(x, y, shared, independent);
    if !loss.is_finite() || loss < 0. || loss > cp * (1. + 32. * f64::EPSILON) {
        return Err(TrancheError::Numerical);
    }
    // Roundoff at the upper probability bound; never floor a negative result.
    Ok(loss.min(cp))
}

impl GaussianSpotRecovery {
    pub fn factor_count(&self) -> usize {
        self.defaults.len()
    }
    pub fn market_recovery(&self) -> f64 {
        self.market
    }

    /// Each loading vector has squared norm strictly below one. Empty
    /// vectors describe pure idiosyncratic normals (no market factors).
    pub fn new(
        default_loadings: &[f64],
        recovery_loadings: &[f64],
        market_recovery: f64,
        shape: f64,
    ) -> Result<Self, TrancheError> {
        if default_loadings.len() != recovery_loadings.len() {
            return Err(TrancheError::Shape);
        }
        probability(market_recovery)?;
        if !(shape.is_finite() && shape > 0.)
            || default_loadings
                .iter()
                .chain(recovery_loadings)
                .any(|x| !x.is_finite() || x.abs() >= 1.)
        {
            return Err(TrancheError::Domain);
        }
        let variance = |v: &[f64]| dot(v.iter().map(|&x| (-x, x)), 1.);
        let (vd, vl) = (variance(default_loadings), variance(recovery_loadings));
        if !(vd > 0. && vl > 0.) {
            return Err(TrancheError::Domain);
        }
        let (sd, sl) = (vd.sqrt(), vl.sqrt());
        let c = dot(
            default_loadings
                .iter()
                .copied()
                .zip(recovery_loadings.iter().copied()),
            0.,
        );
        let mut residual: Vec<_> = default_loadings
            .iter()
            .zip(recovery_loadings)
            .map(|(&d, &l)| (-c).mul_add(d, l))
            .collect();
        // Compute v from the residual vector. This stays positive even for
        // valid loadings whose rounded c*c is indistinguishable from one.
        let v = residual.iter().fold(sl.hypot(c * sd), |n, &z| n.hypot(z));
        for z in &mut residual {
            *z /= v;
        }
        let (default_idio, recovery_idio) = (-c * sd / v, sl / v);
        let norm = shape.hypot(1.);
        let (lambda, kappa) = (1. / norm, shape / norm);
        let h = kappa.hypot(lambda * recovery_idio);
        let shared = lambda * default_idio;
        let denom = h.hypot(shared);
        Ok(Self {
            defaults: default_loadings.to_vec(),
            recoveries: recovery_loadings.to_vec(),
            residual,
            sd,
            c,
            v,
            default_idio,
            recovery_idio,
            lambda,
            kappa,
            h,
            denom,
            market: market_recovery,
            r: if market_recovery == 0. || market_recovery == 1. {
                0.
            } else {
                inv_norm_cdf_f64(market_recovery)
            },
        })
    }

    fn factors(&self, f: &[f64]) -> Result<(), TrancheError> {
        if f.len() != self.defaults.len() {
            Err(TrancheError::Shape)
        } else if f.iter().any(|x| !x.is_finite()) {
            Err(TrancheError::Domain)
        } else {
            Ok(())
        }
    }

    fn threshold(&self, p: f64, f: &[f64]) -> Result<f64, TrancheError> {
        probability(p)?;
        self.factors(f)?;
        if p == 0. {
            return Ok(f64::NEG_INFINITY);
        }
        if p == 1. {
            return Ok(f64::INFINITY);
        }
        let gap = dot(
            self.defaults.iter().zip(f).map(|(&d, &m)| (-d, m)),
            inv_norm_cdf_f64(p),
        );
        (!gap.is_nan())
            .then_some(gap / self.sd)
            .ok_or(TrancheError::Numerical)
    }

    pub fn conditional_default_probability(
        &self,
        pd: f64,
        factors: &[f64],
    ) -> Result<f64, TrancheError> {
        Ok(norm_cdf(self.threshold(pd, factors)?))
    }

    /// Mean recovery conditional on factors AND an exact default latent
    /// Y=Φ⁻¹(pd), not mean recovery on all defaults up to that horizon.
    /// This exact-time conditioning requires 0<pd<1 and a continuous PD clock.
    pub fn conditional_spot_recovery(&self, pd: f64, factors: &[f64]) -> Result<f64, TrancheError> {
        self.factors(factors)?;
        if !(pd > 0. && pd < 1.) {
            return Err(TrancheError::Domain);
        }
        if self.market == 0. || self.market == 1. {
            return Ok(self.market);
        }
        let y = inv_norm_cdf_f64(pd);
        let terms = self
            .recoveries
            .iter()
            .copied()
            .zip(factors.iter().copied())
            .chain(std::iter::once((-self.c, y)));
        let l_minus_cy = dot(terms.clone(), 0.);
        let z = if l_minus_cy.is_finite() {
            (self.lambda / self.v).mul_add(l_minus_cy, self.r)
        } else {
            // The unscaled factor sum can overflow before a large shape damps it.
            dot(terms.map(|(l, m)| (l, self.lambda * m)), 0.) / self.v + self.r
        } / self.h;
        (!z.is_nan())
            .then(|| norm_cdf(z))
            .ok_or(TrancheError::Numerical)
    }

    /// Conditional expectation of cumulative name loss through pd. Integrates
    /// spot LGD over all prior default latents; fixing the terminal recovery
    /// and multiplying it by the conditional PD generally gives a different law.
    pub fn conditional_expected_loss(&self, pd: f64, factors: &[f64]) -> Result<f64, TrancheError> {
        let x = self.threshold(pd, factors)?;
        let cp = norm_cdf(x);
        if cp == 0. || self.market == 1. {
            return Ok(0.);
        }
        if self.market == 0. {
            return Ok(cp);
        }
        let y = dot(
            self.residual
                .iter()
                .zip(factors)
                .map(|(&l, &m)| (-self.lambda * l, m)),
            -self.r,
        ) / self.denom;
        joint(x, y, self.lambda * self.default_idio, self.h, cp)
    }

    /// Strict conditional probability that cumulative *loss* exceeds the
    /// threshold. Includes the no-default atom at zero and the full continuous
    /// severity distribution, not default probability times mean LGD.
    pub fn conditional_loss_exceedance(
        &self,
        pd: f64,
        factors: &[f64],
        threshold: f64,
    ) -> Result<f64, TrancheError> {
        let x = self.threshold(pd, factors)?;
        if !threshold.is_finite() {
            return Err(TrancheError::Domain);
        }
        if threshold < 0. {
            return Ok(1.);
        }
        if threshold >= 1. || self.market == 1. {
            return Ok(0.);
        }
        let cp = norm_cdf(x);
        if cp == 0. || threshold == 0. || self.market == 0. {
            return Ok(cp);
        }
        let z = inv_norm_cdf_f64(threshold);
        let offset = if self.kappa <= self.lambda {
            // Retain κz even when 1 + κ rounds to one.
            self.kappa.mul_add(z, self.r) / self.lambda
        } else {
            // At large shape and k near 1−R use the small probability gap
            // for Q(k)−Q(1−R), and 1−κ = λ²/(1+κ).
            let dp = dot([(1., threshold), (1., self.market)].into_iter(), -1.);
            let delta = dp / norm_pdf(self.r);
            let shift = if delta.abs() * (1. + self.r.abs()) < 2e-5 {
                delta * (1. + delta * (-0.5 * self.r + delta * (1. + 2. * self.r * self.r) / 6.))
            } else {
                z + self.r
            };
            shift / self.lambda - z * self.lambda / (1. + self.kappa)
        };
        let terms = self.residual.iter().copied().zip(factors.iter().copied());
        let cutoff = if offset.is_finite() {
            dot(terms, offset)
        } else {
            dot(
                terms.map(|(l, m)| (l, self.lambda * m)),
                self.kappa.mul_add(z, self.r),
            ) / self.lambda
        };
        let y = -cutoff / self.default_idio.hypot(self.recovery_idio);
        joint(x, y, self.default_idio, self.recovery_idio, cp)
    }

    /// Given independent standard-normal market/default/recovery shocks,
    /// mark recovery using the actual sampled Y, never an observation-bin end.
    pub fn sample(
        &self,
        factors: &[f64],
        default_idio: f64,
        recovery_idio: f64,
    ) -> Result<GaussianSpotDraw, TrancheError> {
        self.factors(factors)?;
        if !default_idio.is_finite() || !recovery_idio.is_finite() {
            return Err(TrancheError::Domain);
        }
        let y = dot(
            self.defaults
                .iter()
                .copied()
                .zip(factors.iter().copied())
                .chain(std::iter::once((self.sd, default_idio))),
            0.,
        );
        if !y.is_finite() {
            return Err(TrancheError::Numerical);
        }
        let (recovery, lgd) = if self.market == 0. || self.market == 1. {
            (self.market, 1. - self.market)
        } else {
            let z = dot(
                self.residual
                    .iter()
                    .zip(factors)
                    .map(|(&l, &m)| (self.lambda * l, m))
                    .chain([
                        (self.lambda * self.default_idio, default_idio),
                        (self.lambda * self.recovery_idio, recovery_idio),
                    ]),
                self.r,
            ) / self.kappa;
            if z.is_nan() {
                return Err(TrancheError::Numerical);
            }
            (norm_cdf(z), norm_cdf(-z))
        };
        Ok(GaussianSpotDraw {
            default_latent: y,
            recovery,
            loss_given_default: lgd,
        })
    }
}
