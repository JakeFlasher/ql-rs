//! Signed Black FX market deltas, not all ordinary spot sensitivities of the premium.
//! Spot and strike are domestic currency per unit foreign; discounts correspond to delivery.
mod anchors;
pub use anchors::FxVvAnchors;
pub(crate) use anchors::{vv_premium, vv_weight};
use ql_ad::{Real, try_ift_lift_1d};
pub(crate) use ql_math::scaled_math::log_ratio;
use ql_math::{normal_inverse_mills_ratio_ad as hazard, normal_mills_ratio_ad, try_inv_norm_cdf};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxOptionSide {
    Call,
    Put,
}
impl FxOptionSide {
    fn sign(self) -> f64 {
        if self == Self::Call { 1. } else { -1. }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxDeltaConvention {
    Spot,
    Forward,
    PremiumAdjustedSpot,
    PremiumAdjustedForward,
}
impl FxDeltaConvention {
    fn premium(self) -> bool {
        matches!(
            self,
            Self::PremiumAdjustedForward | Self::PremiumAdjustedSpot
        )
    }
    fn spot(self) -> bool {
        matches!(self, Self::Spot | Self::PremiumAdjustedSpot)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxAtmConvention {
    Spot,
    Forward,
    DeltaNeutral,
    VegaMax,
    GammaMax,
    PutCall50,
}
#[derive(Clone, Debug, Copy, PartialEq, Eq, Error)]
pub enum FxDeltaError {
    #[error("invalid FX quote, discount factor, strike or standard deviation")]
    InvalidInput,
    #[error("signed delta has no finite interior strike on the requested branch")]
    UnattainableDelta,
    #[error("a deterministic delta does not identify a smooth quoted wing strike")]
    NotIdentified,
    #[error("premium-adjusted call delta is at its stationary maximum")]
    SingularInverse,
    #[error("50-delta ATM requires an unadjusted forward delta")]
    InvalidAtm,
    #[error("vanna-volga needs positive distinct ordered strikes and a regular ATM vega")]
    SingularAnchors,
    #[error("unrepresentable FX quote result")]
    Numerical,
}
#[derive(Clone, Debug)]
pub struct FxDeltaCalculator<T: Real = f64> {
    side: FxOptionSide,
    convention: FxDeltaConvention,
    spot: T,
    forward: T,
    weight: T,
    std_dev: T,
}
fn positive<T: Real>(v: T) -> bool {
    v.all_lanes_finite() && v.val() > 0.
}
fn checked<T: Real>(v: T) -> Result<T, FxDeltaError> {
    if v.all_lanes_finite() {
        Ok(v)
    } else {
        Err(FxDeltaError::Numerical)
    }
}
pub(crate) fn forward_level<T: Real>(spot: T, growth: T) -> T {
    if growth.val().abs() < 700. {
        spot * growth.exp()
    } else {
        (spot.ln() + growth).exp()
    }
}
pub(crate) fn strike_at<T: Real>(f: T, x: T) -> Result<T, FxDeltaError> {
    let k = forward_level(f, x);
    if positive(k) {
        Ok(k)
    } else {
        Err(FxDeltaError::Numerical)
    }
}
// Combine exponents where the Mills continued fraction replaces the direct CDF.
const LOG_PA_TAIL: f64 = -4.;
fn log_phi<T: Real>(z: T) -> T {
    if z.val() >= 0. {
        (-(-z).norm_cdf()).ln_1p()
    } else {
        z.norm_cdf().ln()
    }
}
pub(crate) fn log_pa_at_strike<T: Real>(x: T, z: T, s: T, phi: f64) -> T {
    if z.val() <= LOG_PA_TAIL {
        log_pa(z, s, phi)
    } else {
        x + log_phi(z)
    }
}
fn log_pa<T: Real>(z: T, s: T, phi: f64) -> T {
    // z = phi*d2; combine the exponents before evaluating in the far Gaussian tail.
    if z.val() <= LOG_PA_TAIL {
        let h = z + s * phi;
        -h * h * 0.5 - 0.5 * std::f64::consts::TAU.ln() + normal_mills_ratio_ad(-z).ln()
    } else {
        log_phi(z) - s * (z * phi + s * 0.5)
    }
}
/// Bisect a monotone residual over ordered floating-point values; unlike a
/// fixed absolute tolerance this resolves log strikes on very small vol scales.
fn root(lo: f64, hi: f64, f: impl Fn(f64) -> f64) -> Result<f64, FxDeltaError> {
    const SIGN: u64 = 1 << 63;
    let bits = |x: f64| {
        let u = x.to_bits();
        if u & SIGN == 0 { u ^ SIGN } else { !u }
    };
    let real = |u: u64| f64::from_bits(if u & SIGN == 0 { !u } else { u ^ SIGN });
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(FxDeltaError::Numerical);
    }
    let (mut a, mut b) = (bits(lo), bits(hi));
    let (mut fa, mut fb) = (f(lo), f(hi));
    if fa.is_nan() || fb.is_nan() || fa > 0. || fb < 0. {
        return Err(FxDeltaError::UnattainableDelta);
    }
    if fa == 0. {
        return Ok(lo);
    }
    if fb == 0. {
        return Ok(hi);
    }
    while b - a > 1 {
        let m = a + (b - a) / 2;
        let fm = f(real(m));
        if fm.is_nan() {
            return Err(FxDeltaError::Numerical);
        }
        if fm == 0. {
            return Ok(real(m));
        }
        if fm > 0. {
            b = m;
            fb = fm;
        } else {
            a = m;
            fa = fm;
        }
    }
    Ok(if fa.abs() < fb.abs() {
        real(a)
    } else {
        real(b)
    })
}
fn peak_z(s: f64) -> Result<f64, FxDeltaError> {
    root(-s.max(1.) - 1., 40., |z| s - hazard(z))
}

// In standardized normal units the premium adjustment adds
// −s(φz + s/2) to log Φ(z). Keep the scaled analytic lift for
// gradients and Hessians, then correct only higher derivative orders.
fn lift_quantile<T: Real>(
    z0: f64,
    lp: T,
    adjustment: Option<(T, f64)>,
) -> Result<T, ql_ad::AdError> {
    let (s, phi) = adjustment.unwrap_or((T::zero(), 1.));
    let h = hazard(z0);
    let slope = T::from_f64(h) - s * phi;
    let mut z = try_ift_lift_1d(
        z0,
        |z| {
            if adjustment.is_some() {
                log_pa(z, s, phi) - lp
            } else {
                T::from_f64(ql_math::normal_log_cdf(z0)) - lp
            }
        },
        slope,
        -h * (z0 + h),
    )?;
    for _ in 2..T::derivative_order() {
        let r = log_pa(z, s, phi) - lp;
        z -= (r - r.val()) / slope.val();
        if !z.all_lanes_finite() {
            return Err(ql_ad::AdError::NonFiniteJacobian);
        }
    }
    Ok(z)
}

pub(crate) fn unadjusted_quantile<T: Real>(target: T, weight: T) -> Result<T, FxDeltaError> {
    if !positive(target) || !positive(weight) || target.val() >= weight.val() {
        return Err(FxDeltaError::UnattainableDelta);
    }
    let z = if target.val() / weight.val() < f64::MIN_POSITIVE {
        // Invert log Phi directly when the unit delta loses precision.
        let lp = log_ratio(target, weight);
        let z0 = root(-(-2. * lp.val()).sqrt(), 0., |z| {
            ql_math::normal_log_cdf(z) - lp.val()
        })?;
        lift_quantile(z0, lp, None).map_err(|_| FxDeltaError::Numerical)?
    } else {
        try_inv_norm_cdf(target / weight).map_err(|_| FxDeltaError::Numerical)?
    };
    Ok(z)
}

impl<T: Real> FxDeltaCalculator<T> {
    pub fn new(
        side: FxOptionSide,
        convention: FxDeltaConvention,
        spot: T,
        domestic_df: T,
        foreign_df: T,
        std_dev: T,
    ) -> Result<Self, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if ![spot, domestic_df, foreign_df].into_iter().all(positive)
                || !std_dev.all_lanes_finite()
                || std_dev.val() < 0.
            {
                return Err(FxDeltaError::InvalidInput);
            }
            let forward = crate::fx_forward_rate(spot, domestic_df, foreign_df);
            if !positive(forward) {
                return Err(FxDeltaError::Numerical);
            }
            Ok(Self {
                side,
                convention,
                spot,
                forward,
                weight: if convention.spot() {
                    foreign_df
                } else {
                    T::one()
                },
                std_dev,
            })
        })
    }
    pub fn forward(&self) -> T {
        self.forward
    }
    pub fn delta_from_strike(&self, k: T) -> Result<T, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !k.all_lanes_finite() || k.val() < 0. {
                return Err(FxDeltaError::InvalidInput);
            }
            let (s, f, phi) = (self.std_dev, self.forward, self.side.sign());
            let pa = self.convention.premium();
            if k.val() == 0. {
                return checked(if self.side == FxOptionSide::Put {
                    T::zero()
                } else if pa {
                    self.weight * (k / f)
                } else {
                    self.weight
                });
            }
            if s.val() == 0. {
                let d = f - k;
                let prob = if d.val() == 0. {
                    if d.has_nonzero_derivative_lanes() {
                        return Err(FxDeltaError::NotIdentified);
                    }
                    (s * (if pa { -0.5 } else { 0.5 }) * phi).norm_cdf()
                } else if d.val() * phi > 0. {
                    T::one()
                } else {
                    T::zero()
                };
                return checked(if pa {
                    if prob.val() == 0. {
                        T::zero()
                    } else {
                        strike_at(self.weight, log_ratio(k, f))? * prob * phi
                    }
                } else {
                    self.weight * prob * phi
                });
            }
            if !pa {
                // d1(F,K) = -d2(K,F). The cash digital keeps the discount
                // inside the tail calculation, including both derivative orders.
                return checked(
                    ql_vol::black76_digital_with_difference(k, f, k - f, s, self.weight, phi < 0.)
                        * phi,
                );
            }
            let x = log_ratio(k, f);
            let z = (-x / s - s * 0.5) * phi;
            if self.side == FxOptionSide::Put && z.val() > 48. {
                return Ok(-strike_at(self.weight, x)?);
            }
            let v = log_pa_at_strike(x, z, s, phi) + self.weight.ln();
            checked(v.exp() * phi)
        })
    }
    // A mathematical root can round onto F (or onto a much different tail
    // probability) when a standard deviation spans too few floating-point strikes.
    fn quoted_strike(&self, x: T, delta: T) -> Result<T, FxDeltaError> {
        let k = strike_at(self.forward, x)?;
        let scalar = FxDeltaCalculator {
            side: self.side,
            convention: self.convention,
            spot: self.spot.val(),
            forward: self.forward.val(),
            weight: self.weight.val(),
            std_dev: self.std_dev.val(),
        };
        let observed = scalar.delta_from_strike(k.val())?;
        if ((observed - delta.val()) / delta.val()).abs() > f64::EPSILON.sqrt() {
            Err(FxDeltaError::Numerical)
        } else {
            Ok(k)
        }
    }
    /// Invert the high-strike branch of an adjusted call (not necessarily K ≥ F).
    /// A delta at the maximum has no regular inverse sensitivity. At zero variance
    /// only an adjusted put strictly in its linear ITM region is invertible here. A
    /// floating-point strike must reproduce its delta to sqrt(machine epsilon) relative.
    pub fn strike_from_delta(&self, delta: T) -> Result<T, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !delta.all_lanes_finite() {
                return Err(FxDeltaError::InvalidInput);
            }
            let phi = self.side.sign();
            let target = delta * phi;
            if target.val() <= 0. {
                return Err(FxDeltaError::UnattainableDelta);
            }
            let s = self.std_dev;
            let v = s.val();
            if v == 0. {
                return if self.convention.premium() && phi < 0. && target.val() > self.weight.val()
                {
                    self.quoted_strike(log_ratio(target, self.weight), delta)
                } else {
                    Err(FxDeltaError::NotIdentified)
                };
            }
            if !self.convention.premium() {
                let z = unadjusted_quantile(target, self.weight)?;
                return self.quoted_strike(s * (s * 0.5 - z * phi), delta);
            }
            let lp = log_ratio(target, self.weight);
            let lower = f64::from_bits(1).ln() - self.forward.val().ln();
            let upper = f64::MAX.ln() - self.forward.val().ln();
            let xlo = if phi > 0. {
                let peak = peak_z(v)?;
                let max_log = log_pa(peak, v, 1.);
                let gap = max_log - lp.val();
                let tol = 4. * f64::EPSILON * (1. + max_log.abs());
                if gap < -tol {
                    return Err(FxDeltaError::UnattainableDelta);
                }
                if gap <= tol {
                    return Err(FxDeltaError::SingularInverse);
                }
                (-v * (peak + 0.5 * v)).max(lower)
            } else {
                lower
            };
            let residual = |x: f64| {
                let z = (-x / v - 0.5 * v) * phi;
                (lp.val() - log_pa_at_strike(x, z, v, phi)) * phi
            };
            let x = root(xlo, upper, residual)?;
            // Work in standardized d2 units for the implicit derivatives; a small
            // total vol should not square an already huge log-strike derivative.
            let z0 = (-x / v - v * 0.5) * phi;
            if z0 > 48. && phi < 0. {
                return self.quoted_strike(lp, delta);
            }
            let z =
                lift_quantile(z0, lp, Some((s, phi))).map_err(|_| FxDeltaError::SingularInverse)?;
            self.quoted_strike(-s * (z * phi + s * 0.5), delta)
        })
    }
    pub fn atm_strike(&self, mode: FxAtmConvention) -> Result<T, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let s = self.std_dev;
            match mode {
                FxAtmConvention::Spot => Ok(self.spot),
                FxAtmConvention::Forward => Ok(self.forward),
                FxAtmConvention::PutCall50 if self.convention != FxDeltaConvention::Forward => {
                    Err(FxDeltaError::InvalidAtm)
                }
                FxAtmConvention::DeltaNeutral if self.convention.premium() => {
                    strike_at(self.forward, -s * s * 0.5)
                }
                _ => strike_at(self.forward, s * s * 0.5),
            }
        })
    }
}
