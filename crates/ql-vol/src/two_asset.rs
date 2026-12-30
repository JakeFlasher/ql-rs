//! European option, probability and asset digital on a signed sum of two
//! normal or shifted-lognormal assets under a specified payment measure.
mod integrate;
mod line;
pub mod rainbow;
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
// Cash times a normal CDF and/or density. Weight remote tails before
// rounding and keep the first two derivatives when the CDF rounds to one.
fn gaussian_cash<T: Real>(cash: T, density: Option<T>, cdf: Option<T>) -> T {
    use ql_ad::ScaledJetCoeff as W;
    let inputs = [
        cash,
        density.unwrap_or_else(T::zero),
        cdf.unwrap_or_else(T::zero),
    ];
    let [_, z, d] = inputs;
    if z.val().abs().max(d.val().abs()) < 36. {
        return density.map_or(cash, |z| cash * z.norm_pdf())
            * cdf.map_or_else(T::one, Real::norm_cdf);
    }
    let one = W::from_f64(1.);
    let pdf = density.map_or(one, |z| {
        W::from_log_product(0.3989422804014327, -0.5 * z.val() * z.val())
    });
    let (prob, slope) = if let Some(d) = cdf {
        let (tail, phi) = ql_math::scaled_math::scaled_normal_tail(W::from_f64(d.val().abs()));
        (if d.val() > 0. { one - tail } else { tail }, phi)
    } else {
        (one, W::ZERO)
    };
    let value = pdf * prob * cash.val();
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(value.to_f64());
    }
    if T::derivative_order() > 2 {
        let dz = z - z.val();
        let weight = (-dz * (dz * 0.5 + z.val())).exp();
        let h = d - d.val();
        let shift = h * ql_math::scaled_math::normal_shift_weight(d.val(), h);
        return T::sum_products(&[
            (pdf * prob, [cash, weight, T::one()]),
            (pdf * slope, [cash, weight, shift]),
        ]);
    }
    let (z, d) = (W::from_f64(z.val()), W::from_f64(d.val()));
    let p = pdf * prob;
    let g = pdf * slope;
    let dg = g * cash.val();
    let term = ql_ad::Jet2Term {
        grad: [p, -z * value, dg],
        hess: [
            [W::ZERO, -z * p, g],
            [-z * p, (z * z - one) * value, -z * dg],
            [g, -z * dg, -d * dg],
        ],
    };
    T::lift_jet2(&inputs, value.to_f64(), &term)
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
    [mean, level]: [T; 2],
    vol: T,
    expiry: f64,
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
    let value = crate::black::black76_with_difference(f, k, diff, vol, T::from_f64(expiry), side);
    let sign = if side { 1. } else { -1. };
    let width = vol.val() * expiry.sqrt();
    // Center at the true mean for tight spreads. The small probability
    // increment can be material even when both endpoint CDFs round together.
    if (1e-40..=2.).contains(&width) && (1e-75..=1e75).contains(&k.val()) {
        let log = if diff.val().abs() < 0.5 * k.val() {
            (diff / k).ln_1p()
        } else {
            ql_math::scaled_math::log_ratio(f, k)
        };
        let sd = vol * expiry.sqrt();
        let z = log / sd - sd * 0.5;
        if z.val().abs() < 32. {
            let prob = (z * sign).norm_cdf();
            let mass = ql_math::normal_cdf_increment(z, sd);
            return Ok([value, prob, mean.mul_add(prob, coefficient * (mass * sign))]);
        }
    }

    // Work in tilted measures for wide or remote tails. A probability may
    // round to zero before multiplication by the corresponding amount.
    use crate::black::scaled::Black;
    let point = Black::new([f.val(), k.val(), vol.val(), expiry, 1.], diff.val(), side);
    let digital = |cash| point.digital(f, k, diff, vol, cash, sign);
    let prob = digital(T::one());
    let asset = if mean.val().abs() < 0.5 * f.val() && width < 1. {
        // A common displacement can dwarf the whole spread.
        let strike = mean - gap;
        digital(strike) + if is_call { value } else { -value }
    } else {
        // Under the asset tilt the two levels and the exercise side swap.
        let dual = Black::new(
            [k.val(), f.val(), vol.val(), expiry, 1.],
            -diff.val(),
            !side,
        );
        digital(level) + dual.digital(k, f, -diff, vol, coefficient, -sign)
    };
    Ok([value, prob, asset])
}
// At zero net strike the positive and negative legs form an exchange
// option. A live cash term still moves the exercise boundary.
fn exchange<T: Real>(
    a: [T; 2],
    s: [T; 2],
    [level, cash]: [T; 2],
    gap: T,
    rho: T,
    call: bool,
    tilted: Option<(&mut [T; 2], bool)>,
) -> Result<[T; 3], TwoAssetError> {
    let i = usize::from(a[0].val() < 0.);
    let (x, y) = (a[i], -a[1 - i]);
    let (u, v) = (s[i], s[1 - i]);
    let d = check(ql_math::correlated_difference_std_dev(u, v, rho))?;
    if d.val() <= 0. {
        return Err(TwoAssetError::Numerical);
    }
    let diff = gap - cash;
    let log_ratio = if diff.val().abs() < 0.5 * y.val() {
        (diff / y).ln_1p()
    } else {
        ql_math::scaled_math::log_ratio(x, y)
    };
    let (z, h) = if (1e-150..=1e150).contains(&u.val().max(v.val())) {
        let drift = (u - v) * (u + v) * 0.5;
        ((log_ratio - drift) / d, drift / d)
    } else {
        let h = ((u - v) / d) * (u * 0.5 + v * 0.5);
        (log_ratio / d - h, h)
    };
    let sign = if call { 1. } else { -1. };
    // Exponential tilts move the log ratio by ±d²/2. Keep that
    // displacement in standard deviations, even when both tilted
    // means would round to exactly the same number. On X=Y both
    // unnormalized masses have cash derivative phi(z)/d.
    let mut tilted = tilted.map(|(m, side)| {
        let cp = if side { 1. } else { -1. };
        m[i] = ((log_ratio / d + d * 0.5) * cp).norm_cdf();
        m[1 - i] = ((log_ratio / d - d * 0.5) * cp).norm_cdf();
        if cash.has_nonzero_derivative_lanes() {
            let first = gaussian_cash(cash, Some(z), None) * cp / d;
            m[i] += first / x;
            m[1 - i] += first / y;
        }
        (m, cp)
    });
    let prob = (z * sign).norm_cdf();
    let value = crate::black::black76_with_difference(x, y, diff, d, T::one(), call);
    if !cash.has_nonzero_derivative_lanes() {
        let asset = if z.val().abs() >= 36. {
            gaussian_cash(level, None, Some(z * sign)) + value * sign
        } else {
            level.mul_add(prob, value * sign)
        };
        return Ok([value, prob, asset]);
    }

    // Write X-Y = 2 exp(L) sinh(D/2), L = log(sqrt(XY)), D = log(X/Y).
    // Conditioning L on D=0 gives the density and its derivative at zero.
    let variance = u * u + v * v;
    let ln_phi = -0.5 * std::f64::consts::TAU.ln();
    if T::derivative_order() > 2 {
        // For cash order n, tilt by exp(-n L). The log ratio's normal
        // argument becomes z - n h. Changing variables from D to
        // 2 sinh(D/2) applies the operators d/dD + (n/2 - j), 1 <= j < n,
        // to that density. Integrate the resulting digital term once for PV.
        let mut mass = prob;
        let mut option = value + cash * prob * sign;
        let mut asset = value;
        let unit = (cash / x.sqrt()) / y.sqrt() / d;
        let mut power = -T::one();
        for n in 1..=T::derivative_order() {
            let k = n as f64;
            let t = z - h * k;
            let mut hermite = vec![T::one(), t];
            // One extra Hermite value differentiates the term with
            // respect to its normal argument for the tilted masses.
            let derive = tilted.is_some() && n < T::derivative_order();
            let count = n + usize::from(derive);
            for j in 2..count {
                hermite.push(t * hermite[j - 1] - hermite[j - 2] * (j - 1) as f64);
            }
            for j in 1..n {
                let shift = d * (0.5 * k - j as f64);
                for i in 0..count - j {
                    hermite[i] = hermite[i + 1] + shift * hermite[i];
                }
            }
            let log_weight =
                variance * (0.25 * k * (k + 1.)) - d * d * (0.125 * k * k) - t * t * 0.5 + ln_phi;
            power *= -unit / k;
            let density = log_weight.exp();
            let term = power * hermite[0] * density;
            mass += term * sign;
            let pv = cash * term / (k + 1.);
            if derive && let Some((m, cp)) = &mut tilted {
                let dc = cash * power * density * hermite[1] / (k + 1.) / d;
                m[i] -= (dc + pv * (0.5 * k)) * *cp / x;
                m[1 - i] -= (dc - pv * (0.5 * k)) * *cp / y;
            }
            option += pv;
            asset -= pv * k;
        }
        return Ok([option, mass, level.mul_add(mass, asset * sign)]);
    }
    let log_d = d.ln();
    let log_xy = x.ln() + y.ln();
    let log_density =
        (variance - log_xy - (z - h) * (z - h)) * 0.5 - d * d * 0.125 - log_d + ln_phi;
    let density = check(log_density.exp())?;
    let mut mass = prob + cash * density * sign;
    let mut adjustment = T::zero();
    if T::needs_second_order() {
        let t = z.val() - 2. * h.val();
        let log_scale = ln_phi + 1.5 * variance.val()
            - 0.5 * (d.val() * d.val() + t * t)
            - log_xy.val()
            - 2. * log_d.val();
        let slope = ql_ad::ScaledJetCoeff::from_log_product(t, log_scale);
        mass -= T::sum_products(&[(slope * (0.5 * sign), [cash, cash])]);
        adjustment = cash * cash * (0.5 * density.val());
        if let Some((m, cp)) = tilted {
            let t = (z.val() - h.val()) / d.val();
            m[i] -= adjustment * ((t + 0.5) * cp / x.val());
            m[1 - i] -= adjustment * ((t - 0.5) * cp / y.val());
        }
    }
    Ok([
        value + cash * prob * sign + adjustment,
        mass,
        level.mul_add(mass, (value - adjustment) * sign),
    ])
}

/// Change the payment unit before forming a conditional forward or a
/// shifted strike that could overflow. Keep the binary scale off the tape.
#[doc(hidden)]
pub fn scaled_spread_inputs<T: Real>(
    means: [T; 2],
    strike: T,
    full_rank: bool,
) -> ([T; 2], T, f64) {
    let levels = [means[0].val(), means[1].val(), strike.val()];
    let peak = levels.into_iter().map(f64::abs).fold(0., f64::max);
    if peak > f64::MAX.sqrt() && peak.is_finite() {
        use ql_math::scaled_math::{frexp, scalbn};
        // A full-rank spread approaches the exchange option smoothly
        // when K disappears in relative units. On a perfect hedge K can
        // be the entire premium, so keep it representable too.
        let protected = if full_rank { &levels[..2] } else { &levels[..] };
        let shift = protected
            .iter()
            .copied()
            .filter(|&x| x != 0.)
            .fold(frexp(peak).1 - 7, |e, x| {
                e.min(frexp(x.abs()).1 - f64::MIN_EXP)
            });
        if shift > 0 {
            let inv = scalbn(1., -shift);
            return (means.map(|x| x * inv), strike * inv, scalbn(1., shift));
        }
    }
    (means, strike, 1.)
}

/// Undiscounted lognormal forward spread, with total log deviations.
/// At correlation ±1 a marginal change in correlation uses the limit from
/// inside the interval. This is the commodity convention at simple crossings.
/// A zero volatility can carry a one-sided sensitivity through the
/// covariance with its live counterpart. Tangencies and atoms on an
/// active boundary have undefined risk.
#[doc(hidden)]
pub fn lognormal_spread_price<T: Real>(
    means: [T; 2],
    deviations: [T; 2],
    correlation: T,
    strike: T,
    is_call: bool,
) -> Result<T, TwoAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        // The analytic limits already weight tiny Gaussian tails by cash
        // before rounding. Retain them unless a shifted strike overflows.
        let conditional = correlation.val().abs() < 1.
            && strike.val() != 0.
            && deviations.iter().all(|s| s.val() > 0.);
        let (means, strike, unit) = if conditional
            || !(means[0].val() - strike.val()).is_finite()
            || !(means[1].val() + strike.val()).is_finite()
        {
            scaled_spread_inputs(means, strike, conditional)
        } else {
            (means, strike, 1.)
        };
        let law = TwoAssetLaw {
            means,
            annual_vols: deviations,
            weights: [T::one(), -T::one()],
            spread: T::zero(),
            expiry: 1.,
            correlation,
            model: TwoAssetModel::ShiftedLognormal {
                shifts: [T::zero(); 2],
            },
        };
        let payoff = law.price_inner(strike, is_call, false, Default::default(), true, None)?;
        check(if unit == 1. {
            payoff.option_rate
        } else {
            payoff.option_rate * unit
        })
    })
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_inner(strike, is_call, include_atm, cfg, false, None)
        })
    }

    /// As [`Self::price`], with exercise probabilities under each
    /// normalized shifted asset, in input order. For a normal model
    /// these are both the cash probability. The smooth sensitivity to
    /// mean i is its weight times the i-th probability for calls, or
    /// minus that product for puts.
    pub fn price_with_tilted_probabilities(
        &self,
        strike: T,
        is_call: bool,
        include_atm: bool,
        cfg: TwoAssetIntegration,
    ) -> Result<(TwoAssetPayoff<T>, [T; 2]), TwoAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let mut m = [T::zero(); 2];
            let pay = self.price_inner(strike, is_call, include_atm, cfg, false, Some(&mut m))?;
            Ok((pay, [check(m[0])?, check(m[1])?]))
        })
    }

    // Exponential weighting by asset i shifts each marginal log mean
    // by its covariance with i. A common positive scale preserves exercise.
    fn tilted_law(&self, i: usize, strike: T, s: [T; 2], shifts: [T; 2]) -> (Self, T) {
        use ql_ad::ScaledJetCoeff as W;
        let corr = |j| if i == j { T::one() } else { self.correlation };
        let load = |j| s[i] * s[j] * corr(j);
        let top = load(0).val().max(load(1).val());
        let shift = if top > 512. { top * 0.5 } else { 0. };
        let unit = (-shift).exp();
        let mut law = *self;
        let mut offset = W::ZERO;
        if shift > 0. {
            law.spread *= T::from_f64(unit);
            law.model = TwoAssetModel::ShiftedLognormal {
                shifts: shifts.map(|v| v * unit),
            };
        }
        let w = W::from_f64;
        for j in 0..2 {
            let base = self.means[j];
            if s[j].val() == 0. || self.weights[j].val() == 0. {
                law.means[j] = base * unit;
                continue;
            }
            let delta = load(j);
            law.means[j] = (base + shifts[j]) * (delta - shift).exp() - shifts[j] * unit;
            if shift == 0. && delta.val().abs() < 0.25 {
                // Both narrow tilts can disappear when rounded into
                // matching means. Carry the low bits in the cash term.
                let arg = w(s[i].val()) * s[j].val() * corr(j).val();
                let change =
                    (w(base.val()) + w(shifts[j].val())) * ql_math::scaled_math::scaled_exp_m1(arg);
                let actual = w(law.means[j].val()) - w(base.val());
                offset = offset + (change - actual) * self.weights[j].val();
            }
        }
        law.spread += T::from_f64(offset.to_f64());
        (law, strike * unit)
    }

    fn price_inner(
        &self,
        strike: T,
        is_call: bool,
        include_atm: bool,
        cfg: TwoAssetIntegration,
        one_sided: bool,
        mut tilted: Option<&mut [T; 2]>,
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
        if let TwoAssetModel::ShiftedLognormal { shifts } = self.model
            && shifts.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
        {
            return Err(InvalidInput);
        }
        let mean = check(self.mean())?;
        let gap = check(tiny::gap(
            self.weights,
            self.means,
            self.spread,
            strike,
            mean - strike,
        ))?;
        let sign = if is_call { 1. } else { -1. };
        let normal = matches!(self.model, TwoAssetModel::Normal);
        let root = self.expiry.sqrt();
        let r = self.correlation;
        let rank = r.val().abs() == 1.;
        let live = [0, 1]
            .map(|i| root != 0. && self.annual_vols[i].val() != 0. && self.weights[i].val() != 0.);
        let mut s = self.annual_vols.map(|v| v * root);
        let mut expiry = 1.;
        if normal {
            // Keep the time scale separate when applying it before the
            // portfolio weights would lose a representable Gaussian loading.
            if (0..2).any(|i| {
                !s[i].all_lanes_finite()
                    || live[i]
                        && (!s[i].val().is_normal()
                            || !(s[i].val() * self.weights[i].val()).is_normal())
            }) {
                s = [0, 1].map(|i| self.weights[i] * self.annual_vols[i]);
                expiry = self.expiry;
            } else {
                s = [0, 1].map(|i| self.weights[i] * s[i]);
            }
        }
        if s.iter().any(|v| !v.all_lanes_finite()) {
            return Err(Numerical);
        }
        if (normal || live == [true, true]) && (0..2).any(|i| live[i] && s[i].val() == 0.) {
            return Err(Numerical);
        }
        let transverse = live == [true, true] && rank && r.has_nonzero_derivative_lanes();
        if transverse && !one_sided {
            return Err(UndefinedRisk);
        }
        let small = s.iter().all(|v| v.val().abs() <= tiny::MAX_LOAD);
        let boundary = (0..2).any(|i| {
            !live[i]
                && (if normal { s[i] } else { s[i] * self.weights[i] })
                    .has_nonzero_derivative_lanes()
        });
        let [option, p, asset] = if !live[0] && !live[1] {
            atom(mean, gap, is_call, include_atm, boundary)?
        } else if normal {
            // Factor the variance; the direct sum of squares and cross term
            // loses small but meaningful residual volatility near correlation ±1.
            if boundary {
                return Err(UndefinedRisk);
            }
            let [u, v] = s;
            let sd = check(ql_math::correlated_difference_std_dev(u, -v, r))?;
            if sd.val() == 0. {
                atom(
                    mean,
                    gap,
                    is_call,
                    include_atm,
                    (u + r * v).has_nonzero_derivative_lanes(),
                )?
            } else {
                crate::bachelier::normal_moments(mean, strike, gap, sd, expiry, is_call)
            }
        } else {
            let TwoAssetModel::ShiftedLognormal { shifts } = self.model else {
                unreachable!()
            };
            if boundary && !one_sided {
                return Err(UndefinedRisk);
            }
            // A live tangent at zero volatility still changes the covariance
            // with the other leg. Keep both in the one-factor expansion.
            let live = if boundary { [true, true] } else { live };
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
            let fixed_values =
                std::array::from_fn(|i| if live[i] { -shifts[i] } else { self.means[i] });
            let level = check(tiny::gap(
                self.weights,
                fixed_values,
                self.spread,
                T::zero(),
                (fixed[0] + fixed[1]) + self.spread,
            ))?;
            let c = check(tiny::gap(
                self.weights,
                fixed_values,
                self.spread,
                strike,
                level - strike,
            ))?;
            // At a common shock the coefficients multiply the same random
            // factor. Keep the low parts of both displacements and weights.
            let shared = r.val() == 1.
                && !transverse
                && self.annual_vols[0].same_value_and_risk(&self.annual_vols[1]);
            let net = if (rank || boundary) && live == [true, true] {
                let one = ql_ad::ScaledJetCoeff::from_f64(1.);
                let [x, y] = self.weights;
                T::sum_products(&[
                    (one, [x, self.means[0]]),
                    (one, [y, self.means[1]]),
                    (one, [x, shifts[0]]),
                    (one, [y, shifts[1]]),
                ])
            } else {
                T::zero()
            };
            // Deep probabilities can round to one while their sensitivities
            // are material. Integrate the scarce event and use exact parity.
            let center = c.val()
                + coeff[0].val() * (-0.5 * s[0].val().powi(2)).exp()
                + coeff[1].val() * (-0.5 * s[1].val().powi(2)).exp();
            let complement = live == [true, true]
                && sign * gap.val() > 0.
                && (small || (!rank && c.val() != 0. && sign * center > 0.));
            let side = is_call != complement;
            let value = if !live[0] || !live[1] {
                let i = usize::from(!live[0]);
                one_black(
                    coeff[i],
                    -c,
                    gap,
                    [mean, level],
                    self.annual_vols[i],
                    self.expiry,
                    side,
                )?
            } else if c.val() == 0.
                && coeff[0].val().is_sign_positive() != coeff[1].val().is_sign_positive()
                && (r.val() != 1. || s[0].val() != s[1].val())
            {
                exchange(
                    coeff,
                    s,
                    [level, c],
                    gap,
                    r,
                    side,
                    tilted.take().map(|m| (m, is_call)),
                )?
            } else if shared && net.val() != 0. {
                check(net)?;
                if let Some(out) = tilted.take() {
                    // Under the common asset measure d2 becomes d1.
                    let sign = net.val().signum();
                    let mass = crate::black76_digital_with_difference(
                        -c * sign,
                        net.abs(),
                        -gap * sign,
                        s[0],
                        T::one(),
                        is_call != (sign > 0.),
                    );
                    *out = [mass; 2];
                }
                one_black(
                    net,
                    -c,
                    gap,
                    [mean, level],
                    self.annual_vols[0],
                    self.expiry,
                    side,
                )?
            } else if rank || boundary {
                // Hold the common shock fixed. Price's theorem differentiates
                // the covariance at each simple exercise boundary.
                let sign = if rank { r.val() } else { 1. };
                let loads = [s[0] * sign, s[1]];
                let dr = (transverse || boundary).then(|| [r - sign, s[0], s[1]]);
                let mut factor = line::OneFactor {
                    amounts: coeff,
                    loads,
                    net,
                    tilted: tilted.take(),
                };
                let values = if small {
                    tiny::moments(&mut factor, mean, gap, side, include_atm, dr)?
                } else {
                    line::moments(&mut factor, [level, c], side, include_atm, [mean, gap], dr)?
                };
                if complement {
                    factor.flip();
                }
                values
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
        let pay = TwoAssetPayoff {
            mean,
            option_rate: option.max_val(T::zero()),
            probability: p.max_val(T::zero()).min_val(T::one()),
            asset_digital,
        };
        if let Some(m) = tilted {
            *m = [pay.probability; 2];
            if let TwoAssetModel::ShiftedLognormal { shifts } = self.model {
                for i in 0..2 {
                    if s[i].val() != 0. && live.contains(&true) {
                        let (law, k) = self.tilted_law(i, strike, s, shifts);
                        m[i] = law.price(k, is_call, include_atm, cfg)?.probability;
                    }
                }
            }
        }
        Ok(pay)
    }
}
