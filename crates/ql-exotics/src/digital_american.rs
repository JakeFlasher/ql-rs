//! Analytical digital American option engines (`AnalyticDigitalAmericanEngine`
//! and `AnalyticDigitalAmericanKOEngine`).
//!
//! Implements Reiner & Rubinstein (1991) closed-form pricing for American
//! cash-or-nothing and asset-or-nothing binary options under both immediate
//! (`KnockInAtHit`) and deferred-to-expiry (`KnockInAtExpiry`, `KnockOutAtExpiry`)
//! settlement conventions, generic over `T: Real` (`f64`, `Dual`, `Dual2`).

use ql_ad::Real;
use ql_instruments::OptionType;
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

/// Evaluates $\ln \Phi(z)$ smoothly in `T: Real` without underflow for $z \ll 0$.
#[inline]
pub(crate) fn log_norm_cdf_real<T: Real>(z: T) -> T {
    if z.val() > -25.0 {
        z.norm_cdf().ln()
    } else {
        // Asymptotic Mills-ratio expansion:
        // Phi(z) = phi(z) / (-z) * (1 - u + 3 u^2 - 15 u^3 + 105 u^4 - 945 u^5
        //                           + 10395 u^6 - 135135 u^7 + 2027025 u^8), u = 1 / z^2.
        let u = T::one() / (z * z);
        let poly = T::one()
            - u * (T::from_f64(3.0)
                - u * (T::from_f64(15.0)
                    - u * (T::from_f64(105.0)
                        - u * (T::from_f64(945.0)
                            - u * (T::from_f64(10_395.0)
                                - u * (T::from_f64(135_135.0) - u * 2_027_025.0))))));
        let series_m1 = -u * poly;
        -z * z * 0.5 - (-z).ln() - 0.5 * std::f64::consts::TAU.ln() + series_m1.ln_1p()
    }
}

/// Evaluates $\exp(\text{log\_power}) \cdot \Phi(z)$ in `T: Real` without intermediate
/// overflow/underflow `inf * 0 = NaN` at small volatility or large carry.
#[inline]
pub(crate) fn exp_power_times_norm_cdf<T: Real>(log_power: T, z: T) -> T {
    if log_power.val().abs() < 200.0 && z.val() > -25.0 {
        log_power.exp() * z.norm_cdf()
    } else {
        let total_log = log_power + log_norm_cdf_real(z);
        if total_log.val() < -745.0 {
            T::zero()
        } else {
            total_log.exp()
        }
    }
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

/// Prices an American digital (cash-or-nothing or asset-or-nothing) option using
/// Reiner & Rubinstein (1991) / QuantLib `AnalyticDigitalAmericanEngine` and
/// `AnalyticDigitalAmericanKOEngine`.
pub fn price_analytic_digital_american<T: Real>(
    spec: &DigitalAmericanSpec<T>,
) -> Result<T, DigitalAmericanError> {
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

    if already_triggered {
        return Ok(match spec.variant {
            DigitalAmericanVariant::KnockInAtHit => match spec.payoff {
                DigitalPayoffKind::CashOrNothing(cash) => cash,
                DigitalPayoffKind::AssetOrNothing => spec.spot,
            },
            DigitalAmericanVariant::KnockInAtExpiry => match spec.payoff {
                DigitalPayoffKind::CashOrNothing(cash) => cash * (-spec.rate * spec.expiry).exp(),
                DigitalPayoffKind::AssetOrNothing => {
                    spec.spot * (-spec.div_yield * spec.expiry).exp()
                }
            },
            DigitalAmericanVariant::KnockOutAtExpiry => T::zero(),
        });
    }

    let variance = spec.vol * spec.vol * spec.expiry;
    if variance.val() < f64::EPSILON {
        // Deterministic limit: S(t) = S_0 * exp((r - q) * t) on [0, T].
        if spec.expiry.val() == 0.0 {
            return Ok(match spec.variant {
                DigitalAmericanVariant::KnockInAtHit | DigitalAmericanVariant::KnockInAtExpiry => {
                    T::zero()
                }
                DigitalAmericanVariant::KnockOutAtExpiry => match spec.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => cash,
                    DigitalPayoffKind::AssetOrNothing => spec.spot,
                },
            });
        }
        let b = spec.rate - spec.div_yield;
        let forward = spec.spot * (b * spec.expiry).exp();
        let hits = if is_call {
            forward.val() >= spec.strike.val()
        } else {
            forward.val() <= spec.strike.val()
        };
        return Ok(match spec.variant {
            DigitalAmericanVariant::KnockInAtHit => {
                if !hits {
                    T::zero()
                } else {
                    let hit_time = if b.val().abs() > f64::EPSILON {
                        (spec.strike / spec.spot).ln() / b
                    } else {
                        T::zero()
                    };
                    let hit_payoff = match spec.payoff {
                        DigitalPayoffKind::CashOrNothing(cash) => cash,
                        DigitalPayoffKind::AssetOrNothing => spec.strike,
                    };
                    hit_payoff * (-spec.rate * hit_time).exp()
                }
            }
            DigitalAmericanVariant::KnockInAtExpiry => {
                if !hits {
                    T::zero()
                } else {
                    match spec.payoff {
                        DigitalPayoffKind::CashOrNothing(cash) => {
                            cash * (-spec.rate * spec.expiry).exp()
                        }
                        DigitalPayoffKind::AssetOrNothing => {
                            spec.spot * (-spec.div_yield * spec.expiry).exp()
                        }
                    }
                }
            }
            DigitalAmericanVariant::KnockOutAtExpiry => {
                if hits {
                    T::zero()
                } else {
                    match spec.payoff {
                        DigitalPayoffKind::CashOrNothing(cash) => {
                            cash * (-spec.rate * spec.expiry).exp()
                        }
                        DigitalPayoffKind::AssetOrNothing => {
                            spec.spot * (-spec.div_yield * spec.expiry).exp()
                        }
                    }
                }
            }
        });
    }

    let std = variance.sqrt();
    let log_h_s = (spec.strike / spec.spot).ln();

    match spec.variant {
        DigitalAmericanVariant::KnockInAtHit => {
            let b_t = (spec.rate - spec.div_yield) * spec.expiry;
            let r_t = spec.rate * spec.expiry;
            let mu = b_t / variance - 0.5;
            let two_r_over_var = (r_t * 2.0) / variance;
            let rad = mu * mu + two_r_over_var;
            if rad.val() < 0.0 {
                return Err(DigitalAmericanError::InvalidInput(
                    "negative radicand mu^2 + 2*r/sigma^2 in American-at-hit formula",
                ));
            }
            let lambda = rad.sqrt();
            // Rationalize mu +- lambda to avoid catastrophic cancellation at low volatility.
            let (mu_plus_lambda, mu_minus_lambda) = if mu.val() >= 0.0 {
                let mpl = mu + lambda;
                let mml = if mpl.val().abs() > 1e-15 {
                    -two_r_over_var / mpl
                } else {
                    mu - lambda
                };
                (mpl, mml)
            } else {
                let mml = mu - lambda;
                let mpl = if mml.val().abs() > 1e-15 {
                    -two_r_over_var / mml
                } else {
                    mu + lambda
                };
                (mpl, mml)
            };

            let d1 = log_h_s / std + lambda * std;
            let d2 = log_h_s / std - lambda * std;
            let sign = if is_call { -1.0 } else { 1.0 };

            let term1 = exp_power_times_norm_cdf(mu_plus_lambda * log_h_s, d1 * sign);
            let term2 = exp_power_times_norm_cdf(mu_minus_lambda * log_h_s, d2 * sign);
            let k_pay = match spec.payoff {
                DigitalPayoffKind::CashOrNothing(cash) => cash,
                DigitalPayoffKind::AssetOrNothing => spec.strike,
            };
            Ok(k_pay * (term1 + term2))
        }
        DigitalAmericanVariant::KnockInAtExpiry | DigitalAmericanVariant::KnockOutAtExpiry => {
            let knock_in = spec.variant == DigitalAmericanVariant::KnockInAtExpiry;
            let dr = (-spec.rate * spec.expiry).exp();
            let dq = (-spec.div_yield * spec.expiry).exp();
            let mu_base = (spec.rate - spec.div_yield) * spec.expiry / variance - 0.5;
            let (disc_payoff, mu) = match spec.payoff {
                DigitalPayoffKind::CashOrNothing(cash) => (cash * dr, mu_base),
                DigitalPayoffKind::AssetOrNothing => (spec.spot * dq, mu_base + 1.0),
            };
            let (eta, phi) = match (is_call, knock_in) {
                (true, true) => (-1.0, 1.0),
                (true, false) => (-1.0, -1.0),
                (false, true) => (1.0, -1.0),
                (false, false) => (1.0, 1.0),
            };
            let log_s_h = -log_h_s;
            let d1 = (log_s_h / std + mu * std) * phi;
            let d2 = (log_h_s / std + mu * std) * eta;
            let term1 = d1.norm_cdf();
            let term2 = exp_power_times_norm_cdf(mu * 2.0 * log_h_s, d2);
            let prob = if knock_in {
                term1 + term2
            } else {
                (term1 - term2).max_val(T::zero())
            };
            Ok(disc_payoff * prob)
        }
    }
}
