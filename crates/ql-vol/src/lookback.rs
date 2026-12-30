//! Black–Scholes lookbacks under continuous or discrete monitoring.

use crate::black_scholes_price;
use ql_ad::Real;
use ql_math::scaled_math::log_ratio;

#[doc(hidden)]
pub mod reflection;

/// Broadie–Glasserman–Kou continuity correction constant.
pub const BGK_BETA: f64 = 0.5825971579390107;

/// Goldman–Sosin–Gatto floating and Conze–Viswanathan fixed lookbacks.
/// For a floating call or fixed put, `extremum` is the minimum so far.
/// For a floating put or fixed call, it is the historical maximum.
/// Include the current spot in the observed extremum. At zero volatility
/// use right-hand volatility derivatives.
#[allow(clippy::too_many_arguments)]
pub fn continuous<T: Real>(
    spot: T,
    extremum: T,
    fixed_strike: Option<T>,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    call: bool,
) -> T {
    let extremum = if call == fixed_strike.is_some() {
        extremum.max_val(spot)
    } else {
        extremum.min_val(spot)
    };
    let sign = if call { 1. } else { -1. };
    if expiry.val() <= 0. {
        let amount = if let Some(k) = fixed_strike {
            extremum - k
        } else {
            spot - extremum
        };
        return (amount * sign).max_val(T::zero());
    }
    let dr = (-rate * expiry).exp();
    let (strike, locked, side) = if let Some(k) = fixed_strike {
        let m = if (extremum.val() - k.val()) * sign >= 0. {
            extremum
        } else {
            k
        };
        (m, (m - k) * sign * dr, -sign)
    } else {
        (extremum, T::zero(), sign)
    };
    let vanilla = black_scholes_price(spot, strike, vol, expiry, rate, dividend, call);
    if vol.val() < 0. || strike.val() <= 0. {
        return locked + vanilla;
    }
    let width = vol * expiry.sqrt();
    let log = ql_math::scaled_math::log_ratio(spot, strike);
    if vol.val() == 0. {
        let b = rate - dividend;
        let dq = (-dividend * expiry).exp();
        let bonus = if b.val() == 0. {
            if spot.val() == strike.val() {
                // The Brownian maximum has twice the ATM vanilla slope.
                width
                    * (T::from_f64(1. / std::f64::consts::TAU.sqrt()) - width * (side * 0.25))
                    * dq
            } else {
                T::zero()
            }
        } else {
            // Only a binding deterministic endpoint contributes at O(σ²).
            let end = (log + b * expiry) * side;
            let weight = if b.val() * side > 0. && spot.val() == strike.val() {
                dr
            } else if end.val() < 0. {
                dq
            } else if end.val() == 0. {
                dq * 0.5
            } else {
                T::zero()
            };
            vol * vol * weight * 0.5 / b.abs()
        };
        return locked + vanilla + spot * bonus;
    }
    // Outside the Gaussian range the reflection term is either zero
    // or a pure exponential. Take this limit before dividing by width:
    // even log-moneyness divided by a positive deviation can overflow.
    let growth = (rate - dividend) * expiry;
    let distance = log.val() * side;
    let carry = growth.val() * side;
    let tail = width.val() * (80. + width.val() * 0.5);
    if distance > growth.val().abs() + tail {
        return locked + vanilla;
    }
    // Keep the density or image in scaled form until the cash amount
    // has entered the product, including for differentiation.
    let cash = |exponent: T, weight: T| {
        let scale = ql_ad::ScaledJetCoeff::from_log_product(1., exponent.val());
        if scale.is_zero() {
            return T::zero();
        }
        T::sum_products(&[(
            scale,
            [spot, width, weight, (exponent - exponent.val()).exp()],
        )])
    };
    if carry < -distance - tail {
        return locked + vanilla + cash(-dividend * expiry, (width / growth) * (-side * 0.5));
    }
    let log_image = || {
        if spot.shares_recorded_node(&strike)
            || (log.val() == 0. && !log.has_nonzero_derivative_lanes())
        {
            -rate * expiry
        } else {
            -rate * expiry - (log / width) * (growth / width) * 2.
        }
    };
    if carry > distance + tail {
        let exponent = (log.val() / width.val()) * (growth.val() / width.val());
        if exponent > 1200. {
            return locked + vanilla;
        }
        return locked + vanilla + cash(log_image(), (width / growth) * (side * 0.5));
    }
    let u = (log / width + width * 0.5) * side;
    let h = growth / width * side;
    // Reflection bonus in units of S exp(−qT) sigma sqrt(T):
    // [exp(−2uh) Phi(h−u) − Phi(−h−u)] / (2h).
    let z = u + h;
    if u.val() - h.val().abs() >= 8. {
        // Factor out the common density before differencing the two tails.
        let slope = ql_math::normal_mills_tail_slope(u - h, z);
        return locked
            + vanilla
            + cash(
                -dividend * expiry - z * z * 0.5,
                slope / std::f64::consts::TAU.sqrt(),
            );
    }
    if z.val() >= 8. && h.val() >= 0.5 {
        // Phi(−z) = exp(−2uh) phi(u−h) Mills(z).
        let j = u - h;
        let weight =
            ((-j).norm_cdf() - j.norm_pdf() * ql_math::normal_mills_ratio_ad(z)) / (h * 2.);
        return locked + vanilla + cash(log_image(), weight);
    }
    let ratio = if h.val().abs() * (1. + u.val().abs()) < 0.03 {
        // Taylor coefficients from F' = phi(u+h) − 2u F for
        // F(h) = exp(−2uh) Phi(h−u). Keep both carry derivatives at h=0.
        let mut f = (-u).norm_cdf();
        let mut p = u.norm_pdf();
        let mut prev = T::zero();
        let mut sum = T::zero();
        let mut power = T::one();
        for n in 1..=11 {
            let k = n as f64;
            sum += power * ((p - u * f) / k);
            f = (p - u * f * 2.) / k;
            (prev, p) = (p, (-u * p - prev) / k);
            power *= h;
        }
        sum
    } else {
        let reflection = if u.val() >= h.val() {
            z.norm_pdf() * ql_math::normal_mills_ratio_ad(u - h)
        } else {
            (-u * h * 2.).exp() * (h - u).norm_cdf()
        };
        (reflection - (-z).norm_cdf()) / (h * 2.)
    };
    locked + vanilla + spot * ((-dividend * expiry).exp() * width * ratio)
}

/// Discrete observation of the same extremum as [`continuous`]. Count
/// future checks after today's observation, including expiry for a
/// positive count. The BGK shift only approximates intermediate checks.
/// A real count keeps sensitivity to the monitoring frequency.
#[allow(clippy::too_many_arguments)]
pub fn discrete<T: Real>(
    spot: T,
    extremum: T,
    fixed_strike: Option<T>,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    call: bool,
    observations: T,
) -> T {
    let Some(strike) = fixed_strike else {
        let shift = discrete_shift(vol, expiry, observations);
        return floating_with_shift(spot, extremum, rate, dividend, vol, expiry, call, shift);
    };
    let (level, sign) = if call {
        (extremum.max_val(spot).max_val(strike), 1.)
    } else {
        (extremum.min_val(spot).min_val(strike), -1.)
    };
    let locked = (level - strike) * sign;
    if expiry.val() <= 0. {
        return locked;
    }
    let locked = locked * (-rate * expiry).exp();
    if observations.val() <= 0. {
        return locked;
    }
    let terminal = black_scholes_price(spot, level, vol, expiry, rate, dividend, call);
    let shift = discrete_shift(vol, expiry, observations);
    if shift.log.val() == 0. {
        return locked
            + terminal
            + shift.zero_width_bonus(spot, level, rate, dividend, expiry, sign);
    }
    locked
        + shifted_increment(spot, level, rate, dividend, vol, expiry, call, shift.log)
            .max_val(terminal)
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct DiscreteShift<T> {
    log: T,
    per_sd: T,
}

#[doc(hidden)]
pub fn discrete_shift<T: Real>(vol: T, expiry: T, count: T) -> DiscreteShift<T> {
    if expiry.val() <= 0. || vol.val() < 0. || count.val() <= 1. {
        return DiscreteShift {
            log: T::zero(),
            per_sd: T::zero(),
        };
    }
    let per_sd = T::from_f64(BGK_BETA) / count.sqrt();
    DiscreteShift {
        log: vol * expiry.sqrt() * per_sd,
        per_sd,
    }
}

impl<T: Real> DiscreteShift<T> {
    pub fn deflator(self) -> T {
        (-self.log).exp()
    }

    // At zero carry the normalized future increment tends to (|Z|−a)+.
    // Differentiate the reflected tail at zero width and subtract the
    // vanilla slope already included by the terminal fixing.
    fn zero_width_bonus(self, spot: T, level: T, rate: T, dividend: T, expiry: T, sign: f64) -> T {
        let a = self.per_sd;
        if a.val() == 0.
            || spot.val() != level.val()
            || rate.val() != dividend.val()
            || !self.log.has_nonzero_derivative_lanes()
        {
            return T::zero();
        }
        let (p, q) = (a.norm_pdf(), (-a).norm_cdf());
        let delta = (p - a * q) * 2. - std::f64::consts::TAU.sqrt().recip();
        if delta.val() <= 0. {
            return T::zero();
        }
        let curvature = (T::one() + a * a * 3.) * q - a * p * 3.;
        let w = self.log / a;
        spot * (-rate * expiry).exp() * w * (delta + w * curvature * (0.5 * sign))
    }
}

// Apply a discrete monitoring shift to the future extremum only. The
// historical observation remains locked, including at the valuation date.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn floating_with_shift<T: Real>(
    spot: T,
    extremum: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    call: bool,
    shift: DiscreteShift<T>,
) -> T {
    if expiry.val() <= 0. {
        return (if call {
            spot - extremum
        } else {
            extremum - spot
        })
        .max_val(T::zero());
    }
    let (observed, side, sign) = if call {
        (extremum.min_val(spot), false, 1.)
    } else {
        (extremum.max_val(spot), true, -1.)
    };
    let vanilla = black_scholes_price(spot, observed, vol, expiry, rate, dividend, call);
    if shift.log.val() == 0. {
        return vanilla + shift.zero_width_bonus(spot, observed, rate, dividend, expiry, -sign);
    }
    let growth = (rate - dividend) * expiry;
    let gap = if growth.val().abs() < 0.5 {
        spot.mul_add(growth.exp_m1(), spot - observed) * (-rate * expiry).exp()
    } else {
        spot * (-dividend * expiry).exp() - observed * (-rate * expiry).exp()
    };
    // An asymptotic shift can otherwise push a low-volatility claim
    // below its final-fixing value, even below zero.
    let bgk = gap * sign
        + shifted_increment(spot, observed, rate, dividend, vol, expiry, side, shift.log);
    bgk.max_val(vanilla)
}

// BGK Theorem 3 and the fixed-strike analogue both shift only the
// future extremum. Integrate the strike derivative when the shifted level
// can round back to spot while the log shift spans a finite fraction of σ√T.
#[allow(clippy::too_many_arguments)]
fn shifted_increment<T: Real>(
    spot: T,
    level: T,
    rate: T,
    dividend: T,
    vol: T,
    expiry: T,
    call: bool,
    shift: T,
) -> T {
    let sign = if call { 1. } else { -1. };
    let width = vol * expiry.sqrt();
    let value = |k| continuous(spot, spot, Some(k), rate, dividend, vol, expiry, call);
    let factor = (-shift * sign).exp();
    if width.val() >= 1e-5 {
        return value(level * (shift * sign).exp()) * factor;
    }
    let distance = log_ratio(level, spot) * sign;
    let drift = ((rate - dividend) * expiry / width - width * 0.5) * sign;
    let rule = ql_math::quadrature::gauss_legendre(8);
    let mut correction = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let u = shift * ((node + 1.) * 0.5);
        let a = (distance + u) / width;
        let hit = reflection::discounted_probability(a, drift, drift - a, true, T::zero());
        correction += hit * (u * sign).exp() * weight;
    }
    factor * (value(level) - level * ((-rate * expiry).exp() * (shift * 0.5) * correction))
}
