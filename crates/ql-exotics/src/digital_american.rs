//! Analytical digital American option engines (`AnalyticDigitalAmericanEngine`
//! and `AnalyticDigitalAmericanKOEngine`).
//!
//! Implements Reiner & Rubinstein (1991) closed-form pricing for American
//! cash-or-nothing and asset-or-nothing binary options under both immediate
//! (`KnockInAtHit`) and deferred-to-expiry (`KnockInAtExpiry`, `KnockOutAtExpiry`)
//! settlement conventions, generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).

use ql_ad::{Real, TapeScope};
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

        let out = if already_triggered {
            match spec.variant {
                DigitalAmericanVariant::KnockInAtHit => match spec.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => cash,
                    DigitalPayoffKind::AssetOrNothing => spec.spot,
                },
                DigitalAmericanVariant::KnockInAtExpiry => match spec.payoff {
                    DigitalPayoffKind::CashOrNothing(cash) => {
                        cash * (-spec.rate * spec.expiry).exp()
                    }
                    DigitalPayoffKind::AssetOrNothing => {
                        spec.spot * (-spec.div_yield * spec.expiry).exp()
                    }
                },
                DigitalAmericanVariant::KnockOutAtExpiry => T::zero(),
            }
        } else {
            let variance = spec.vol * spec.vol * spec.expiry;
            if variance.val() < f64::EPSILON {
                // Deterministic limit: S(t) = S_0 * exp((r - q) * t) on [0, T].
                if spec.expiry.val() == 0.0 {
                    match spec.variant {
                        DigitalAmericanVariant::KnockInAtHit
                        | DigitalAmericanVariant::KnockInAtExpiry => T::zero(),
                        DigitalAmericanVariant::KnockOutAtExpiry => match spec.payoff {
                            DigitalPayoffKind::CashOrNothing(cash) => cash,
                            DigitalPayoffKind::AssetOrNothing => spec.spot,
                        },
                    }
                } else {
                    let b = spec.rate - spec.div_yield;
                    let forward = spec.spot * (b * spec.expiry).exp();
                    let hits = if is_call {
                        forward.val() >= spec.strike.val()
                    } else {
                        forward.val() <= spec.strike.val()
                    };
                    match spec.variant {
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
                    }
                }
            } else {
                let std = variance.sqrt();
                let log_h_s = (spec.strike / spec.spot).ln();

                match spec.variant {
                    DigitalAmericanVariant::KnockInAtHit => {
                        let b_t = (spec.rate - spec.div_yield) * spec.expiry;
                        let r_t = spec.rate * spec.expiry;
                        let mu = b_t / variance - 0.5;
                        let two_r_over_var = (r_t * 2.0) / variance;
                        let rad = mu * mu + two_r_over_var;
                        let sign = if is_call { -1.0 } else { 1.0 };
                        let k_pay = match spec.payoff {
                            DigitalPayoffKind::CashOrNothing(cash) => cash,
                            DigitalPayoffKind::AssetOrNothing => spec.strike,
                        };
                        let hit_df = if rad.val().abs() * (log_h_s.val().powi(2) + variance.val())
                            < 1e-3
                        {
                            // Smooth even entire series in rad = lambda^2 around rad = 0,
                            // removing the spurious rad.sqrt() Dual2 singularity as rad -> 0+.
                            let s0 = (log_h_s / std) * sign;
                            let s1 = std * sign;
                            let mu_ell = mu * log_h_s;
                            if mu_ell.val().abs() < 200.0 && s0.val() > -25.0 {
                                let mut even = s0.norm_cdf();
                                let mut source = s1 * s0.norm_pdf();
                                let mut sum = even;
                                for m in 0..8 {
                                    let odd = (log_h_s * even + source) / (2 * m + 1) as f64;
                                    even = log_h_s * odd * rad / (2 * m + 2) as f64;
                                    source = -(source * variance * rad) / (2 * m + 2) as f64;
                                    sum += even;
                                }
                                mu_ell.exp() * sum * 2.0
                            } else {
                                let log_phi = -s0 * s0 * 0.5 - 0.5 * std::f64::consts::TAU.ln();
                                let log_pref = mu_ell + log_phi;
                                if log_pref.val() < -745.0 {
                                    T::zero()
                                } else {
                                    let mut even = (log_norm_cdf_real(s0) - log_phi).exp();
                                    let mut source = s1;
                                    let mut sum = even;
                                    for m in 0..8 {
                                        let odd = (log_h_s * even + source) / (2 * m + 1) as f64;
                                        even = log_h_s * odd * rad / (2 * m + 2) as f64;
                                        source = -(source * variance * rad) / (2 * m + 2) as f64;
                                        sum += even;
                                    }
                                    log_pref.exp() * sum * 2.0
                                }
                            }
                        } else if rad.val() < 0.0 {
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
                            let a = -(log_h_s * sign) / std;
                            let kap = -(variance * rad) * 0.5;
                            let a_val = a.val().max(0.0);
                            let kap_val = kap.val().max(0.0);
                            let tail_len = (a_val * a_val + 90.0).sqrt() - a_val;
                            let h0 = (a_val / (1.0 + 2.0 * kap_val))
                                .min(1.0 / (1.0 + a_val))
                                .max(1e-12 * tail_len)
                                .min(tail_len / 16.0);
                            let panels = 16usize;
                            let ratio = (tail_len / h0).powf(1.0 / (panels - 1) as f64);
                            let mu_ell = mu * log_h_s;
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
                                        if arg.val() > -740.0 {
                                            acc += arg.exp() * (half * GL12_W[k]);
                                        }
                                    }
                                }
                                left = right;
                            }
                            acc * (2.0 / std::f64::consts::TAU.sqrt())
                        } else {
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

                            let term1 =
                                exp_power_times_norm_cdf(mu_plus_lambda * log_h_s, d1 * sign);
                            let term2 =
                                exp_power_times_norm_cdf(mu_minus_lambda * log_h_s, d2 * sign);
                            term1 + term2
                        };
                        k_pay * hit_df
                    }
                    DigitalAmericanVariant::KnockInAtExpiry
                    | DigitalAmericanVariant::KnockOutAtExpiry => {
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
                        disc_payoff * prob
                    }
                }
            }
        };
        if !out.all_lanes_finite() {
            return Err(DigitalAmericanError::InvalidInput(
                "non-finite digital American option valuation",
            ));
        }
        Ok(out)
    })
}
