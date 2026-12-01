//! European option, probability and asset digital on a signed sum of two
//! normal or shifted-lognormal assets under a specified payment measure.
mod integrate;
mod line;
mod tiny;
use ql_ad::Real;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TwoAssetModel<T: Real = f64> {
    Normal,
    ShiftedLognormal { shifts: [T; 2] },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoAssetLaw<T: Real = f64> {
    pub means: [T; 2],
    pub annual_vols: [T; 2],
    /// Signed coefficients, including any outer coupon gearing.
    pub weights: [T; 2],
    pub spread: T,
    pub expiry: f64,
    pub correlation: T,
    pub model: TwoAssetModel<T>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoAssetIntegration {
    /// Absolute accuracy in undiscounted option-rate and probability units.
    pub abs_tolerance: f64,
    pub rel_tolerance: f64,
    pub max_evaluations: usize,
}
impl Default for TwoAssetIntegration {
    fn default() -> Self {
        Self {
            abs_tolerance: 1e-12,
            rel_tolerance: 1e-9,
            max_evaluations: 50000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoAssetPayoff<T: Real = f64> {
    pub mean: T,
    /// E[(±(Y−K))+]. A cash digital pays its specified amount times probability.
    pub option_rate: T,
    pub probability: T,
    /// E[Y 1{exercise}], which need not be positive.
    pub asset_digital: T,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TwoAssetError {
    #[error("invalid joint CMS model input")]
    InvalidInput,
    #[error("joint CMS risk is undefined or unsupported at this boundary")]
    UndefinedRisk,
    #[error("unrepresentable joint CMS option or probability")]
    Numerical,
    #[error("joint CMS integration did not converge within the work limit")]
    NoConvergence,
}
fn check<T: Real>(v: T) -> Result<T, TwoAssetError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(TwoAssetError::Numerical)
}
fn atom<T: Real>(
    mean: T,
    diff: T,
    call: bool,
    at: bool,
    active_atom_risk: bool,
) -> Result<[T; 3], TwoAssetError> {
    let gap = if call { diff } else { -diff };
    if gap.val() == 0. && (gap.has_nonzero_derivative_lanes() || active_atom_risk) {
        return Err(TwoAssetError::UndefinedRisk);
    }
    let p = if gap.val() > 0. || gap.val() == 0. && at {
        T::one()
    } else {
        T::zero()
    };
    Ok([gap.max_val(T::zero()), p, mean * p])
}
// One stochastic exponential plus cash. Use the spread's own moneyness:
// adding a deterministic shift can round nearby economic strikes together.
fn one_black<T: Real>(
    coefficient: T,
    net_strike: T,
    gap: T,
    mean: T,
    sd: T,
    is_call: bool,
) -> Result<[T; 3], TwoAssetError> {
    let positive = coefficient.val() > 0.;
    let side = is_call == positive;
    let f = coefficient.abs();
    let k = if positive { net_strike } else { -net_strike };
    let diff = if positive { gap } else { -gap };
    if k.val() <= 0. {
        return Ok(if side {
            [diff, T::one(), mean]
        } else {
            [T::zero(); 3]
        });
    }
    let log_fk = if diff.val().abs() < 0.5 * k.val() {
        (diff / k).ln_1p()
    } else {
        f.ln() - k.ln()
    };
    let z = log_fk / sd - sd * 0.5;
    let pr = if side { z.norm_cdf() } else { (-z).norm_cdf() };
    // E[Y 1{exercise}] = mean*P + signed coefficient times the
    // probability mass between the two Black d's. Preserve a short interval.
    let m0 = if sd.val() * (1. + z.val().abs()) < 0.10 {
        let mut q = T::zero();
        for (x, w) in [
            (0.3399810435848563, 0.6521451548625461),
            (0.8611363115940526, 0.3478548451374538),
        ] {
            for u in [0.5 - 0.5 * x, 0.5 + 0.5 * x] {
                q += (z + sd * u).norm_pdf() * w;
            }
        }
        sd * q * 0.5
    } else if z.val() > 0. {
        (-z).norm_cdf() - (-z - sd).norm_cdf()
    } else {
        (z + sd).norm_cdf() - z.norm_cdf()
    };
    let value = crate::black::black76_with_difference(f, k, diff, sd, T::one(), side);
    Ok([
        check(value)?,
        check(pr)?,
        check(mean.mul_add(pr, coefficient * if side { m0 } else { -m0 }))?,
    ])
}
impl<T: Real> TwoAssetLaw<T> {
    pub fn mean(&self) -> T {
        let raw = (self.weights[0] * self.means[0] + self.weights[1] * self.means[1]) + self.spread;
        tiny::gap(self.weights, self.means, self.spread, T::zero(), raw)
    }
    /// `include_atm` affects atoms only. At a correlation endpoint the law
    /// itself is one-factor; do not request derivatives transverse to that endpoint.
    pub fn price(
        &self,
        strike: T,
        is_call: bool,
        include_atm: bool,
        cfg: TwoAssetIntegration,
    ) -> Result<TwoAssetPayoff<T>, TwoAssetError> {
        use TwoAssetError::*;
        if !self.expiry.is_finite()
            || self.expiry < 0.
            || self.correlation.val().abs() > 1.
            || !self.correlation.all_lanes_finite()
            || !self.spread.all_lanes_finite()
            || !strike.all_lanes_finite()
            || self
                .means
                .iter()
                .chain(&self.weights)
                .any(|v| !v.all_lanes_finite())
            || self
                .annual_vols
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.)
            || !cfg.abs_tolerance.is_finite()
            || cfg.abs_tolerance <= 0.
            || !cfg.rel_tolerance.is_finite()
            || cfg.rel_tolerance < 0.
            || cfg.max_evaluations == 0
        {
            return Err(InvalidInput);
        }
        let mean = check(self.mean())?;
        let mut gap = check(mean - strike)?;
        let sign = if is_call { 1. } else { -1. };
        let s = self.annual_vols.map(|v| v * self.expiry.sqrt());
        let [w1, w2] = self.weights;
        let r = self.correlation;
        if s.iter().any(|v| !v.all_lanes_finite()) {
            return Err(Numerical);
        }
        let rank = r.val().abs() == 1.;
        let live = [0, 1].map(|i| s[i].val() != 0. && self.weights[i].val() != 0.);
        if live == [true, true] && rank && r.has_nonzero_derivative_lanes() {
            return Err(UndefinedRisk);
        }
        let small = s.iter().all(|v| v.val().abs() <= tiny::MAX_LOAD);
        if small && live.iter().any(|&v| v) {
            gap = check(tiny::gap(
                self.weights,
                self.means,
                self.spread,
                strike,
                gap,
            ))?;
        }
        let boundary =
            (0..2).any(|i| !live[i] && (s[i] * self.weights[i]).has_nonzero_derivative_lanes());
        let [option, p, asset] = if !live[0] && !live[1] {
            atom(mean, gap, is_call, include_atm, boundary)?
        } else if matches!(self.model, TwoAssetModel::Normal) {
            // Factor the variance; the direct sum of squares and cross term
            // loses small but meaningful residual volatility near correlation ±1.
            if boundary {
                return Err(UndefinedRisk);
            }
            let (u, v) = if !live[0] {
                (w2 * s[1], T::zero())
            } else if !live[1] {
                (w1 * s[0], T::zero())
            } else {
                let u = check(w1 * s[0] + r * w2 * s[1])?;
                let v = if rank {
                    T::zero()
                } else {
                    w2 * s[1] * ((T::one() - r) * (T::one() + r)).sqrt()
                };
                (u, v)
            };
            let scale = u.val().abs().max(v.val().abs());
            if scale == 0. {
                atom(
                    mean,
                    gap,
                    is_call,
                    include_atm,
                    u.has_nonzero_derivative_lanes() || v.has_nonzero_derivative_lanes(),
                )?
            } else {
                let sd = ((u / scale) * (u / scale) + (v / scale) * (v / scale)).sqrt() * scale;
                let z = gap / sd * sign;
                let prob = z.norm_cdf();
                [
                    crate::bachelier_price(gap, T::zero(), sd, T::one(), T::one(), is_call),
                    prob,
                    mean.mul_add(prob, sd * sign * z.norm_pdf()),
                ]
            }
        } else {
            let TwoAssetModel::ShiftedLognormal { shifts } = self.model else {
                unreachable!()
            };
            if shifts.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.) {
                return Err(InvalidInput);
            }
            if boundary {
                return Err(UndefinedRisk);
            }
            // Merge a deterministic marginal into the cash term without imposing
            // a displaced-lognormal support restriction on an observed value.
            let mut fixed = [T::zero(); 2];
            let mut coeff = [T::zero(); 2];
            for i in 0..2 {
                let w = self.weights[i];
                if live[i] {
                    let shifted = check(self.means[i] + shifts[i])?;
                    if shifted.val() <= 0. {
                        return Err(InvalidInput);
                    }
                    coeff[i] = check(w * shifted)?;
                    fixed[i] = -w * shifts[i];
                } else {
                    fixed[i] = w * self.means[i];
                }
            }
            let level = check((fixed[0] + fixed[1]) + self.spread)?;
            let c = check((fixed[0] + fixed[1]) + (self.spread - strike))?;
            let equal = s[0] - s[1];
            // Deep probabilities can round to one while their sensitivities
            // are material. Integrate the scarce event and use exact parity.
            let complement = small && live[0] && live[1] && sign * gap.val() > 0.;
            let side = is_call != complement;
            let value = if !live[0] || !live[1] {
                let i = usize::from(!live[0]);
                one_black(coeff[i], -c, gap, mean, s[i], side)?
            } else if r.val() == 1.
                && equal.val() == 0.
                && !equal.has_nonzero_derivative_lanes()
                && (coeff[0] + coeff[1]).val() != 0.
            {
                one_black(coeff[0] + coeff[1], -c, gap, mean, s[0], side)?
            } else if rank {
                let loads = [r * s[0], s[1]];
                if small {
                    tiny::moments(coeff, loads, mean, gap, side, include_atm)?
                } else {
                    line::moments(coeff, loads, [level, c], side, include_atm, [mean, gap])?
                }
            } else {
                integrate::conditional(coeff, s, [level, c], [mean, gap], r, side, cfg)?
            };
            if complement {
                [gap * sign + value[0], T::one() - value[1], mean - value[2]]
            } else {
                value
            }
        };
        check(option)?;
        check(p)?;
        let scale = 1. + mean.val().abs().max(strike.val().abs());
        if option.val() < -64. * f64::EPSILON * scale
            || p.val() < -64. * f64::EPSILON
            || p.val() > 1. + 64. * f64::EPSILON
        {
            return Err(Numerical);
        }
        let asset_digital = check(asset)?;
        Ok(TwoAssetPayoff {
            mean,
            option_rate: option.max_val(T::zero()),
            probability: p.max_val(T::zero()).min_val(T::one()),
            asset_digital,
        })
    }
}
