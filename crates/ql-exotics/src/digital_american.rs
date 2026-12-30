//! Analytical digital American option engines (`AnalyticDigitalAmericanEngine`
//! and `AnalyticDigitalAmericanKOEngine`).
//!
//! Implements Reiner & Rubinstein (1991) closed-form pricing for American
//! cash-or-nothing and asset-or-nothing binary options under both immediate
//! (`KnockInAtHit`) and deferred-to-expiry (`KnockInAtExpiry`, `KnockOutAtExpiry`)
//! settlement conventions, generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).

use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_instruments::OptionType;
use ql_math::scaled_math::{log_ratio, scaled_ln, scaled_ln_1p};
use ql_vol::lookback::reflection::discounted_probability as reflection;
pub(crate) use ql_vol::lookback::reflection::{exp_power_times_norm_cdf, log_norm_cdf_real};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DigitalAmericanError {
    #[error("invalid digital American option input: {0}")]
    InvalidInput(&'static str),
}

/// Binary payoff structure for an American digital option.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DigitalPayoffKind<T> {
    /// Pays a fixed cash amount $C \ge 0$.
    CashOrNothing(T),
    /// Pays one unit of the underlying asset ($S_{\tau}$ at hit, or $S_T$ at expiry).
    AssetOrNothing,
}

/// Settlement and barrier-direction convention for an American digital option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitalAmericanVariant {
    /// One-touch / American binary paying immediately upon first hitting the strike (`payoffAtExpiry = false`).
    KnockInAtHit,
    /// One-touch / American binary paying at expiry `T` if the strike is hit on `[0, T]` (`payoffAtExpiry = true`, `knock_in = true`).
    KnockInAtExpiry,
    /// No-touch binary paying at expiry `T` if the strike is never hit on `[0, T]` (`payoffAtExpiry = true`, `knock_in = false`).
    KnockOutAtExpiry,
}

/// Specification for `price_analytic_digital_american`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DigitalAmericanSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub payoff: DigitalPayoffKind<T>,
    pub variant: DigitalAmericanVariant,
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

pub(crate) fn touch_probability<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    carry: T,
    option_type: OptionType,
    hit: bool,
) -> T {
    price_analytic_digital_american(&DigitalAmericanSpec {
        option_type,
        spot,
        strike,
        vol,
        expiry,
        rate: T::zero(),
        div_yield: -carry,
        payoff: DigitalPayoffKind::CashOrNothing(T::one()),
        variant: if hit {
            DigitalAmericanVariant::KnockInAtExpiry
        } else {
            DigitalAmericanVariant::KnockOutAtExpiry
        },
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Evaluates $\exp(\text{log\_power}) \cdot (\Phi(a) - \Phi(b))$ in `T: Real` without
/// intermediate `inf * 0 = NaN`, `inf - inf = NaN`, or right-tail `1 - 1` cancellation.
#[inline]
pub(crate) fn exp_power_times_norm_cdf_diff<T: Real>(log_power: T, a: T, b: T) -> T {
    if a.val() > 0.0 && b.val() > 0.0 {
        exp_power_times_norm_cdf(log_power, -b) - exp_power_times_norm_cdf(log_power, -a)
    } else {
        exp_power_times_norm_cdf(log_power, a) - exp_power_times_norm_cdf(log_power, b)
    }
}

// The forward can be within a few ulps of the wall, many standard
// deviations away at very low volatility. Keep the low part of both log
// moneyness and carry before dividing by the deviation.
pub(crate) fn barrier_log_gap<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    dividend: T,
    expiry: T,
    wall: T,
) -> T {
    let gap = (rate - dividend) * expiry - wall;
    if gap.val().abs() >= 0.5 * wall.val().abs() {
        return gap;
    }
    let w = ScaledJetCoeff::from_f64;
    let (h, s) = (w(strike.val()), w(spot.val()));
    let ell = if (strike.val() - spot.val()).abs() <= 0.5 * spot.val() {
        scaled_ln_1p((h - s) / s)
    } else {
        scaled_ln(h / s)
    };
    let growth = (w(rate.val()) - w(dividend.val())) * expiry.val();
    (gap - gap.val()) + (growth - ell).to_f64()
}

// Delay taking the exponential in the tails. A unit payoff can round
// to zero while a larger payment still has a representable value.
fn payment_scale<T: Real>(payment: T, tail: bool) -> (T, T) {
    if tail && payment.val() != 0. {
        (T::from_f64(payment.val().signum()), payment.abs().ln())
    } else {
        (payment, T::zero())
    }
}

// A discounted payment can remain representable after the unit discount
// factor has rounded to zero or infinity. Keep the cash and its seeds live.
pub(crate) fn discounted_cash<T: Real>(amount: T, exponent: T) -> T {
    let v = exponent.val();
    if v.abs() <= 700. {
        return amount * exponent.exp();
    }
    let scale = ql_math::scaled_math::scaled_exp(ScaledJetCoeff::from_f64(v));
    if scale.is_zero() {
        return T::zero();
    }
    if scale.hi.is_infinite() && amount.val() == 0. {
        let w = |live| if live { scale } else { ScaledJetCoeff::ZERO };
        return T::lift_jet2_fn(&[amount, exponent], 0., |i| w(i == 0), |i, j| w(i != j));
    }
    T::sum_products(&[(scale, [amount, (exponent - v).exp()])])
}

/// Prices an American digital (cash-or-nothing or asset-or-nothing) option using
/// Reiner & Rubinstein (1991) / QuantLib `AnalyticDigitalAmericanEngine` and
/// `AnalyticDigitalAmericanKOEngine`.
pub fn price_analytic_digital_american<T: Real>(
    spec: &DigitalAmericanSpec<T>,
) -> Result<T, DigitalAmericanError> {
    TapeScope::rollback_on_err(|| {
        let base_inputs = [
            spec.spot,
            spec.strike,
            spec.rate,
            spec.div_yield,
            spec.vol,
            spec.expiry,
        ];
        if base_inputs.iter().any(|x| !x.all_lanes_finite()) {
            return Err(DigitalAmericanError::InvalidInput(
                "all market and contract parameters must be finite",
            ));
        }
        if let DigitalPayoffKind::CashOrNothing(c) = spec.payoff
            && (!c.all_lanes_finite() || c.val() < 0.0)
        {
            return Err(DigitalAmericanError::InvalidInput(
                "cash payoff must be finite and non-negative",
            ));
        }
        if spec.spot.val() <= 0.0 {
            return Err(DigitalAmericanError::InvalidInput(
                "spot must be strictly positive",
            ));
        }
        if spec.strike.val() <= 0.0 {
            return Err(DigitalAmericanError::InvalidInput(
                "strike must be strictly positive",
            ));
        }
        if spec.vol.val() < 0.0 {
            return Err(DigitalAmericanError::InvalidInput(
                "volatility must be non-negative",
            ));
        }
        if spec.expiry.val() < 0.0 {
            return Err(DigitalAmericanError::InvalidInput(
                "expiry must be non-negative",
            ));
        }

        let is_call = spec.option_type.is_call();
        let already_triggered = if is_call {
            spec.spot.val() >= spec.strike.val()
        } else {
            spec.spot.val() <= spec.strike.val()
        };

        let at_expiry = || match spec.payoff {
            DigitalPayoffKind::CashOrNothing(cash) => {
                discounted_cash(cash, -spec.rate * spec.expiry)
            }
            DigitalPayoffKind::AssetOrNothing => {
                discounted_cash(spec.spot, -spec.div_yield * spec.expiry)
            }
        };
        let at_hit = || match spec.payoff {
            DigitalPayoffKind::CashOrNothing(cash) => cash,
            DigitalPayoffKind::AssetOrNothing if already_triggered => spec.spot,
            DigitalPayoffKind::AssetOrNothing => spec.strike,
        };
        use DigitalAmericanVariant::*;
        let log_wall = || log_ratio(spec.strike, spec.spot);
        let out = if already_triggered {
            match spec.variant {
                KnockInAtHit => at_hit(),
                KnockInAtExpiry => at_expiry(),
                KnockOutAtExpiry => T::zero(),
            }
        } else if spec.vol.val() == 0. || spec.expiry.val() == 0. {
            // Deterministic and monotone. An untouched initial spot with a
            // subsequent hit necessarily has nonzero carry.
            let carry = spec.rate - spec.div_yield;
            let forward = spec.spot * (carry * spec.expiry).exp();
            let hits = if is_call {
                forward.val() >= spec.strike.val()
            } else {
                forward.val() <= spec.strike.val()
            };
            match spec.variant {
                KnockInAtHit if hits => {
                    discounted_cash(at_hit(), -spec.rate * (log_wall() / carry))
                }
                KnockInAtExpiry if hits => at_expiry(),
                KnockOutAtExpiry if !hits => at_expiry(),
                _ => T::zero(),
            }
        } else {
            live_touch(spec, spec.vol * spec.expiry.sqrt())
        };
        if !out.all_lanes_finite() {
            return Err(DigitalAmericanError::InvalidInput(
                "non-finite digital American option valuation",
            ));
        }
        Ok(out)
    })
}

// Live, unbreached boundary with positive diffusion. The dated binary
// engines also use this kernel for signed cash and at-hit asset payouts.
pub(crate) fn live_touch<T: Real>(spec: &DigitalAmericanSpec<T>, sd: T) -> T {
    live_touch_shifted(spec, sd, 0.)
}

// Keep a monitoring shift separate from the contractual level. The shifted
// wall can round back to the original level even with a material shift in σ units.
pub(crate) fn live_touch_shifted<T: Real>(
    spec: &DigitalAmericanSpec<T>,
    sd: T,
    shift_per_sd: f64,
) -> T {
    use DigitalAmericanVariant::*;
    // Standardized log distance and drift toward the wall. Under
    // the share measure the log drift increases by one variance.
    let sign = if spec.option_type.is_call() { 1. } else { -1. };

    let wall = log_ratio(spec.strike, spec.spot);
    if !(sd.val() * sd.val()).is_finite()
        && (spec.rate.val().abs() / spec.vol.val() + spec.div_yield.val().abs() / spec.vol.val())
            / spec.vol.val()
            <= 0.0625
    {
        return saturated_touch(spec, wall, shift_per_sd);
    }
    let log_shift = if shift_per_sd == 0. {
        T::zero()
    } else {
        sd * shift_per_sd
    };
    let distance = wall * sign + log_shift;
    let carry = (spec.rate - spec.div_yield) * spec.expiry;
    let gap = barrier_log_gap(
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.expiry,
        wall,
    ) * sign
        - log_shift;
    let shift = if spec.variant != KnockInAtHit
        && matches!(spec.payoff, DigitalPayoffKind::AssetOrNothing)
    {
        sign * 0.5
    } else {
        -sign * 0.5
    };
    let drift = (carry * sign) + sd * sd * shift;
    let direct = gap + sd * sd * shift;
    let rt = spec.rate * spec.expiry;
    match spec.variant {
        KnockInAtHit => {
            let (cash, power) = payment_scale(
                match spec.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => cash,
                    DigitalPayoffKind::AssetOrNothing => spec.strike * (log_shift * sign).exp(),
                },
                direct.val() < -25. * sd.val() || rt.val().abs() > 200.,
            );
            cash * hit_from_logs(distance, drift, sd, rt, direct, power)
        }
        KnockInAtExpiry | KnockOutAtExpiry => {
            let knock_in = spec.variant == KnockInAtExpiry;
            let (amount, discount) = match spec.payoff {
                DigitalPayoffKind::CashOrNothing(cash) => (cash, -rt),
                DigitalPayoffKind::AssetOrNothing => (spec.spot, -spec.div_yield * spec.expiry),
            };
            let tail = hit_tail(-discount.val()) * sd.val();
            if direct.val() > tail {
                if knock_in {
                    discounted_cash(amount, discount)
                } else {
                    T::zero()
                }
            } else if direct.val() < -tail && distance.val() > tail {
                if knock_in {
                    T::zero()
                } else {
                    discounted_cash(amount, discount)
                }
            } else {
                let (cash, power) = payment_scale(
                    amount,
                    (if knock_in {
                        -direct.val()
                    } else {
                        direct.val()
                    }) > 25. * sd.val()
                        || discount.val().abs() > 200.,
                );
                // A zero strike or rebate can have a nonzero tangent.
                // There is no log-payment scale to absorb a large discount.
                let separate = amount.val() == 0. && discount.val().abs() > 700.;
                let price = reflection(
                    distance / sd,
                    carry * sign / sd + sd * shift,
                    gap / sd + sd * shift,
                    knock_in,
                    if separate {
                        T::zero()
                    } else {
                        power + discount
                    },
                );
                if separate {
                    discounted_cash(cash * price, discount)
                } else {
                    cash * price
                }
            }
        }
    }
}

// With overflowing total variance and |r| + |q| <= σ²/16, every
// Gaussian endpoint is saturated even after discounting. Only the image
// powers and the first-passage Laplace root survive. Work per unit variance.
fn saturated_touch<T: Real>(spec: &DigitalAmericanSpec<T>, wall: T, shift_per_sd: f64) -> T {
    use DigitalAmericanVariant::*;
    let (r, q, v, t) = (spec.rate, spec.div_yield, spec.vol, spec.expiry);
    let up = spec.option_type.is_call();
    let (payment, stock) = match spec.payoff {
        DigitalPayoffKind::CashOrNothing(cash) => (cash, false),
        DigitalPayoffKind::AssetOrNothing => (spec.spot, true),
    };
    let mu = (r / v - q / v) / v - 0.5;
    let drift = if stock { mu + 1. } else { mu };
    if spec.variant == KnockInAtHit {
        let root = (mu * mu + r / v / v * 2.).sqrt();
        let log = if stock == up {
            // Rationalize the small root before multiplying by the BGK shift.
            let (rate, sign) = if stock { (-q, 1.) } else { (r, -1.) };
            rate / v * 2. / (root + drift * sign) * (wall / v + t.sqrt() * (shift_per_sd * sign))
        } else if shift_per_sd > 0. {
            return T::zero();
        } else {
            (drift + if up { -root } else { root }) * wall
        };
        return discounted_cash(payment, log);
    }
    let hit = spec.variant == KnockInAtExpiry;
    let probability = if stock == up || shift_per_sd > 0. {
        if hit == (stock == up) {
            T::one()
        } else {
            T::zero()
        }
    } else {
        let log = drift * wall * 2.;
        if hit { log.exp() } else { -log.exp_m1() }
    };
    discounted_cash(payment * probability, -(if stock { q } else { r }) * t)
}

// Reflection principle. For a nonnegative image argument pull out the
// density at the *direct* argument before evaluating the Gaussian tail.
pub(crate) fn expiry_probability<T: Real>(a: T, drift: T, knock_in: bool) -> T {
    reflection(a, drift, drift - a, knock_in, T::zero())
}

pub(crate) fn hit_tail(rt: f64) -> f64 {
    56. + (-rt).max(0.).sqrt() * std::f64::consts::SQRT_2
}

// Keep the physical log units when first passage is essentially certain.
// Normalizing both distance and drift by a tiny volatility before dividing
// them can lose the entire first or second derivative.
fn hit_from_logs<T: Real>(distance: T, drift: T, width: T, rt: T, gap: T, log_payment: T) -> T {
    let tail = hit_tail(rt.val()) * width.val();
    if gap.val() < -tail && distance.val() > tail {
        return T::zero();
    }
    if gap.val() > tail {
        let u = width / drift;
        let rad = T::one() + rt * u * u * 2.;
        if rad.val() > 0. && drift.val() * rad.val().sqrt() - distance.val() > tail {
            let mean = drift * ((T::one() + rad.sqrt()) * 0.5);
            return (log_payment - rt * (distance / mean)).exp();
        }
    }
    first_passage(
        distance / width,
        drift / width,
        rt,
        gap / width,
        log_payment,
    )
}

// Laplace transform of first passage on the unit interval. Here a > 0 and
// drift are in standard deviations, so the discriminant has no 1/variance².
pub(crate) fn discounted_hit<T: Real>(a: T, drift: T, rt: T) -> T {
    if a.val() - drift.val().max(0.) > hit_tail(rt.val()) {
        return T::zero();
    }
    first_passage(a, drift, rt, drift - a, T::zero())
}

fn first_passage<T: Real>(a: T, drift: T, rt: T, direct: T, log_payment: T) -> T {
    let rad = drift * drift + rt * 2.;
    if rad.val().abs() * (a.val().powi(2) + 1.) < 1e-3 {
        // Even expansion in sqrt(rad) keeps the first two derivatives at zero.
        let mut even = ql_math::normal_mills_ratio_ad(a);
        let mut source = -T::one();
        let mut sum = even;
        for m in 0..8 {
            let odd = (a * even + source) / (2 * m + 1) as f64;
            even = a * odd * rad / (2 * m + 2) as f64;
            source = -(source * rad) / (2 * m + 2) as f64;
            sum += even;
        }
        (log_payment + (drift - a * 0.5) * a).exp() * sum * (2. / std::f64::consts::TAU.sqrt())
    } else if rad.val() < 0. {
        // Finite-horizon discounted inverse-Gaussian first-passage density
        // on (0, T] under y = a / sqrt(u) = a + t, t in [0, L].
        const GL12_X: [f64; 6] = [
            0.125_233_408_511_468_9,
            0.367_831_498_998_180_2,
            0.587_317_954_286_617_4,
            0.769_902_674_194_304_7,
            0.904_117_256_370_474_9,
            0.981_560_634_246_719_2,
        ];
        const GL12_W: [f64; 6] = [
            0.249_147_045_813_402_8,
            0.233_492_536_538_354_8,
            0.203_167_426_723_065_9,
            0.160_078_328_543_346_2,
            0.106_939_325_995_318_4,
            0.047_175_336_386_511_8,
        ];
        let kap = -rad * 0.5;
        let a_val = a.val().max(0.0);
        let kap_val = kap.val().max(0.0);
        let tail_len = (a_val * a_val + 90.0).sqrt() - a_val;
        let h0 = (a_val / (1.0 + 2.0 * kap_val))
            .min(1.0 / (1.0 + a_val))
            .max(1e-12 * tail_len)
            .min(tail_len / 16.0);
        // Keep the ratio of successive panels below two. A near-zero
        // wall distance needs extra panels near the density peak.
        let panels = 16_usize.max(1 + (tail_len / h0).log2().ceil() as usize);
        let ratio = (tail_len / h0).powf(1.0 / (panels - 1) as f64);
        let mu_ell = log_payment + drift * a;
        let mut acc = T::zero();
        let mut left = 0.0;
        for p_idx in 0..panels {
            let right = if p_idx + 1 == panels {
                tail_len
            } else if p_idx == 0 {
                h0
            } else {
                h0 * ratio.powi(p_idx as i32)
            };
            let mid = 0.5 * (left + right);
            let half = 0.5 * (right - left);
            for k in 0..6 {
                for sg in [-1.0, 1.0] {
                    let t = mid + sg * half * GL12_X[k];
                    let y = a + T::from_f64(t);
                    let s = a / y;
                    let arg = mu_ell - y * y * 0.5 + kap * (s * s);
                    acc += arg.exp() * (half * GL12_W[k]);
                }
            }
            left = right;
        }
        acc * (2.0 / std::f64::consts::TAU.sqrt())
    } else {
        let lambda = if drift.val().abs() > f64::MAX.sqrt() {
            let d = drift.abs();
            d * (T::one() + rt / d / d * 2.).sqrt()
        } else {
            rad.sqrt()
        };
        // lambda - a = (drift - a) + 2 rt / (lambda + drift).
        let shift = if drift.val() >= 0. {
            rt / (drift * 0.5 + lambda * 0.5)
        } else {
            lambda - drift
        };
        let z = if drift.val() >= 0. {
            direct + shift
        } else {
            lambda - a
        };
        reflection(a, lambda, z, true, log_payment - shift * a)
    }
}
