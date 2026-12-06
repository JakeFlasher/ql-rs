//! Holder-extensible European options (`QuantLib::HolderExtensibleOption`,
//! `QuantLib::AnalyticHolderExtensibleOptionEngine`, Longstaff 1990 *"Pricing Options with
//! Extendible Maturities: Analysis and Applications"*), with complete critical-boundary
//! regime classification, safeguarded Brent + `try_ift_lift_1d` implicit differentiation
//! across `f64`, `Dual`, `Dual2`, and `TapeVar`, and dated term-structure lifecycle support.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, DatedEquityMarket, DatedEquityMarketError, OptionType,
};
use ql_math::{bivariate_normal_cdf, brent_solve};
use ql_models::ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum HolderExtensibleError {
    #[error("invalid holder-extensible option parameters or dates: {0}")]
    InvalidInput(&'static str),
    #[error("missing historical election or spot observation on {0}")]
    MissingObservation(Date),
    #[error("critical exercise boundary root failed to converge or lift")]
    BoundaryFailure,
    #[error("non-finite holder-extensible option valuation")]
    Numerical,
    #[error(transparent)]
    EquityMarket(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

/// Scalar specification for a Longstaff (1990) / QuantLib [`HolderExtensibleOptionSpec`].
///
/// At initial expiry $T_1$, the holder chooses the maximum of:
/// - immediate exercise $\bigl(\phi(S_{T_1} - K_1)\bigr)^+$,
/// - paying extension fee $A \ge 0$ at $T_1$ to extend into a European option with strike $K_2$
///   and expiry $T_2 > T_1$: $V_{\text{BS}}(S_{T_1}, K_2, T_2 - T_1) - A$,
/// - lapsing for $0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HolderExtensibleOptionSpec<T: Real = f64> {
    pub spot: T,
    pub first_strike: T,
    pub second_strike: T,
    pub extension_fee: T,
    pub first_expiry: T,
    pub second_expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub is_call: bool,
}

/// Detailed valuation report for [`AnalyticHolderExtensibleOptionEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct HolderExtensibleValuation<T: Real = f64> {
    pub npv: T,
    pub european_t1_npv: T,
    pub extension_value: T,
    /// Primal spot intervals $(I_{\text{lo}}, I_{\text{hi}}) \subseteq (0, \infty)$ at $T_1$ on
    /// which extending strictly dominates both immediate exercise and lapse.
    pub extension_intervals: Vec<(f64, f64)>,
}

#[derive(Clone, Copy, Debug)]
enum LogSpotBound<T: Real> {
    NegInfinity,
    Finite(T),
    PosInfinity,
}

impl<T: Real> LogSpotBound<T> {
    fn to_spot_f64(self) -> f64 {
        match self {
            Self::NegInfinity => 0.0,
            Self::Finite(u) => u.val().exp(),
            Self::PosInfinity => f64::INFINITY,
        }
    }
}

/// Cancellation-free evaluation of $V_2(e^u)$ in `f64` where $V_2(S)$ has share factor `alpha_s`,
/// discounted strike `beta_k`, and residual standard deviation `v2 > 0`.
#[inline]
fn v2_log_spot_f64(u: f64, alpha_s: f64, beta_k: f64, v2: f64, is_call: bool) -> f64 {
    let s = u.exp();
    let f = alpha_s * s;
    let log_fk = u + (alpha_s / beta_k).ln();
    let d1 = log_fk / v2 + 0.5 * v2;
    let d2 = d1 - v2;
    if is_call {
        if d1 <= 0.0 {
            f * d1.norm_cdf() - beta_k * d2.norm_cdf()
        } else {
            (f - beta_k) + (beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf())
        }
    } else if d1 >= 0.0 {
        beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf()
    } else {
        (beta_k - f) + (f * d1.norm_cdf() - beta_k * d2.norm_cdf())
    }
}

/// Cancellation-free evaluation of $V_2(e^u)$ in `<T: Real>`.
#[inline]
fn v2_log_spot_t<T: Real>(u: T, alpha_s: T, beta_k: T, v2: T, is_call: bool) -> T {
    let s = u.exp();
    let f = alpha_s * s;
    let log_fk = u + (alpha_s / beta_k).ln();
    let d1 = log_fk / v2 + v2 * 0.5;
    let d2 = d1 - v2;
    if is_call {
        if d1.val() <= 0.0 {
            f * d1.norm_cdf() - beta_k * d2.norm_cdf()
        } else {
            (f - beta_k) + (beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf())
        }
    } else if d1.val() >= 0.0 {
        beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf()
    } else {
        (beta_k - f) + (f * d1.norm_cdf() - beta_k * d2.norm_cdf())
    }
}

/// Cancellation-free evaluation of $f_{\text{itm}}(e^u) = V_2(e^u) - A - D_{\text{pay1}} \phi (e^u - K_1)$ in `f64`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn fitm_log_spot_f64(
    u: f64,
    alpha_s: f64,
    beta_k: f64,
    v2: f64,
    df_pay1: f64,
    k1: f64,
    fee: f64,
    is_call: bool,
) -> f64 {
    let s = u.exp();
    let f = alpha_s * s;
    let log_fk = u + (alpha_s / beta_k).ln();
    let d1 = log_fk / v2 + 0.5 * v2;
    let d2 = d1 - v2;
    if is_call {
        if d1 > 0.0 {
            let put_tv = beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf();
            (alpha_s - df_pay1) * s + (df_pay1 * k1 - beta_k - fee) + put_tv
        } else {
            (f * d1.norm_cdf() - beta_k * d2.norm_cdf()) - fee - df_pay1 * (s - k1)
        }
    } else if d1 < 0.0 {
        let call_tv = f * d1.norm_cdf() - beta_k * d2.norm_cdf();
        (df_pay1 - alpha_s) * s + (beta_k - df_pay1 * k1 - fee) + call_tv
    } else {
        (beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf()) - fee - df_pay1 * (k1 - s)
    }
}

/// Cancellation-free evaluation of $f_{\text{itm}}(e^u)$ in `<T: Real>`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn fitm_log_spot_t<T: Real>(
    u: T,
    alpha_s: T,
    beta_k: T,
    v2: T,
    df_pay1: T,
    k1: T,
    fee: T,
    is_call: bool,
) -> T {
    let s = u.exp();
    let f = alpha_s * s;
    let log_fk = u + (alpha_s / beta_k).ln();
    let d1 = log_fk / v2 + v2 * 0.5;
    let d2 = d1 - v2;
    if is_call {
        if d1.val() > 0.0 {
            let put_tv = beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf();
            (alpha_s - df_pay1) * s + (df_pay1 * k1 - beta_k - fee) + put_tv
        } else {
            (f * d1.norm_cdf() - beta_k * d2.norm_cdf()) - fee - df_pay1 * (s - k1)
        }
    } else if d1.val() < 0.0 {
        let call_tv = f * d1.norm_cdf() - beta_k * d2.norm_cdf();
        (df_pay1 - alpha_s) * s + (beta_k - df_pay1 * k1 - fee) + call_tv
    } else {
        (beta_k * (-d2).norm_cdf() - f * (-d1).norm_cdf()) - fee - df_pay1 * (k1 - s)
    }
}

/// Solve $g(u) = V_2(e^u) - A = 0$ on bracket `[u_lo, u_hi]` and lift $u^*$ to `<T: Real>`.
fn solve_and_lift_lapse_root<T: Real>(
    u_lo: f64,
    u_hi: f64,
    alpha_s: T,
    beta_k: T,
    v2: T,
    fee: T,
    is_call: bool,
) -> Result<T, HolderExtensibleError> {
    let as0 = alpha_s.val();
    let bk0 = beta_k.val();
    let v20 = v2.val();
    let fee0 = fee.val();
    let g0 = |u: f64| v2_log_spot_f64(u, as0, bk0, v20, is_call) - fee0;

    let mut u_star = brent_solve(g0, u_lo, u_hi, 1e-14, 200)
        .map_err(|_| HolderExtensibleError::BoundaryFailure)?;
    // Polish with 2 safeguarded Newton steps in `f64` for full 53-bit mantissa accuracy.
    for _ in 0..2 {
        let s = u_star.exp();
        let d1 = (u_star + (as0 / bk0).ln()) / v20 + 0.5 * v20;
        let slope = if is_call {
            as0 * s * d1.norm_cdf()
        } else {
            -as0 * s * (-d1).norm_cdf()
        };
        if slope.abs() > 1e-18 {
            let step = g0(u_star) / slope;
            let cand = u_star - step;
            if cand >= u_lo && cand <= u_hi && cand.is_finite() {
                u_star = cand;
            }
        }
    }

    let u_t0 = T::from_f64(u_star);
    let s_t0 = u_t0.exp();
    let d1_t = (u_t0 + (alpha_s / beta_k).ln()) / v2 + v2 * 0.5;
    let g_u = if is_call {
        alpha_s * s_t0 * d1_t.norm_cdf()
    } else {
        -alpha_s * s_t0 * (-d1_t).norm_cdf()
    };
    let gamma_u = (as0 * u_star.exp() * d1_t.val().norm_pdf()) / v20;
    let g_uu = g_u.val() + gamma_u;

    let scale = 1.0 / g_u.val().abs().max(1e-30);
    try_ift_lift_1d(
        u_star,
        |u| (v2_log_spot_t(u, alpha_s, beta_k, v2, is_call) - fee) * scale,
        g_u * scale,
        g_uu * scale,
    )
    .map_err(|_| HolderExtensibleError::BoundaryFailure)
}

/// Solve $f_{\text{itm}}(u) = V_2(e^u) - A - D_{\text{pay1}} \phi(e^u - K_1) = 0$ on `[u_lo, u_hi]`
/// and lift $u^*$ to `<T: Real>`.
#[allow(clippy::too_many_arguments)]
fn solve_and_lift_itm_root<T: Real>(
    u_lo: f64,
    u_hi: f64,
    alpha_s: T,
    beta_k: T,
    v2: T,
    df_pay1: T,
    k1: T,
    fee: T,
    is_call: bool,
) -> Result<T, HolderExtensibleError> {
    let (as0, bk0, v20, dp10, k10, fee0) = (
        alpha_s.val(),
        beta_k.val(),
        v2.val(),
        df_pay1.val(),
        k1.val(),
        fee.val(),
    );
    let f0 = |u: f64| fitm_log_spot_f64(u, as0, bk0, v20, dp10, k10, fee0, is_call);

    let mut u_star = brent_solve(f0, u_lo, u_hi, 1e-14, 200)
        .map_err(|_| HolderExtensibleError::BoundaryFailure)?;
    for _ in 0..2 {
        let s = u_star.exp();
        let d1 = (u_star + (as0 / bk0).ln()) / v20 + 0.5 * v20;
        let slope_per_s = if is_call {
            (as0 - dp10) - as0 * (-d1).norm_cdf()
        } else {
            (dp10 - as0) + as0 * d1.norm_cdf()
        };
        let slope = s * slope_per_s;
        if slope.abs() > 1e-18 {
            let cand = u_star - f0(u_star) / slope;
            if cand >= u_lo && cand <= u_hi && cand.is_finite() {
                u_star = cand;
            }
        }
    }

    let u_t0 = T::from_f64(u_star);
    let s_t0 = u_t0.exp();
    let d1_t = (u_t0 + (alpha_s / beta_k).ln()) / v2 + v2 * 0.5;
    let f_u = if is_call {
        s_t0 * ((alpha_s - df_pay1) - alpha_s * (-d1_t).norm_cdf())
    } else {
        s_t0 * ((df_pay1 - alpha_s) + alpha_s * d1_t.norm_cdf())
    };
    let gamma_u = (as0 * u_star.exp() * d1_t.val().norm_pdf()) / v20;
    let f_uu = f_u.val() + gamma_u;

    let scale = 1.0 / f_u.val().abs().max(1e-30);
    try_ift_lift_1d(
        u_star,
        |u| fitm_log_spot_t(u, alpha_s, beta_k, v2, df_pay1, k1, fee, is_call) * scale,
        f_u * scale,
        f_uu * scale,
    )
    .map_err(|_| HolderExtensibleError::BoundaryFailure)
}

fn norm_inv_f64(p: f64) -> Result<f64, HolderExtensibleError> {
    if !(0.0 < p && p < 1.0) {
        return Err(HolderExtensibleError::BoundaryFailure);
    }
    brent_solve(|z| z.norm_cdf() - p, -12.0, 12.0, 1e-14, 120)
        .map_err(|_| HolderExtensibleError::BoundaryFailure)
}

type LogSpotInterval<T> = (LogSpotBound<T>, LogSpotBound<T>);

/// Classify and lift all log-spot intervals $(u_{\text{lo}}, u_{\text{hi}})$ at $T_1$ on which
/// $V_2(e^u) - A > D_{\text{pay1}} (\phi(e^u - K_1))^+$.
#[allow(clippy::too_many_arguments)]
fn resolve_extension_intervals<T: Real>(
    alpha_s: T,
    beta_k: T,
    v2: T,
    df_pay1: T,
    k1: T,
    fee: T,
    is_call: bool,
) -> Result<Vec<LogSpotInterval<T>>, HolderExtensibleError> {
    let (as0, bk0, v20, dp10, k10, fee0) = (
        alpha_s.val(),
        beta_k.val(),
        v2.val(),
        df_pay1.val(),
        k1.val(),
        fee.val(),
    );
    let u_k1 = k10.ln();
    let f_at_k1 = v2_log_spot_f64(u_k1, as0, bk0, v20, is_call) - fee0;

    if is_call {
        // On (-inf, u_k1]: f(u) = V_2(e^u) - fee is strictly increasing from -fee to f_at_k1.
        let lower_opt = if f_at_k1 <= 0.0 {
            None
        } else if fee0 == 0.0 {
            Some(LogSpotBound::NegInfinity)
        } else {
            let mut u_lo = u_k1 - (v20.max(0.25) * 4.0);
            for _ in 0..80 {
                if v2_log_spot_f64(u_lo, as0, bk0, v20, true) - fee0 < 0.0 {
                    break;
                }
                u_lo -= (u_k1 - u_lo).max(1.0);
            }
            if v2_log_spot_f64(u_lo, as0, bk0, v20, true) - fee0 >= 0.0 {
                return Err(HolderExtensibleError::BoundaryFailure);
            }
            Some(LogSpotBound::Finite(solve_and_lift_lapse_root(
                u_lo, u_k1, alpha_s, beta_k, v2, fee, true,
            )?))
        };

        // On [u_k1, +inf): f_itm''(S) > 0.
        if as0 <= dp10 {
            // f_itm is strictly decreasing on [u_k1, +inf).
            let Some(lo_bound) = lower_opt else {
                return Ok(Vec::new());
            };
            let lim_inf = if as0 < dp10 {
                f64::NEG_INFINITY
            } else {
                dp10 * k10 - bk0 - fee0
            };
            if lim_inf >= 0.0 {
                return Ok(vec![(lo_bound, LogSpotBound::PosInfinity)]);
            }
            let mut u_hi = u_k1.max((bk0 / as0).ln()) + (v20.max(0.25) * 4.0);
            for _ in 0..80 {
                if fitm_log_spot_f64(u_hi, as0, bk0, v20, dp10, k10, fee0, true) < 0.0 {
                    break;
                }
                u_hi += (u_hi - u_k1).max(2.0);
            }
            if fitm_log_spot_f64(u_hi, as0, bk0, v20, dp10, k10, fee0, true) >= 0.0 {
                return Ok(vec![(lo_bound, LogSpotBound::PosInfinity)]);
            }
            let u2 =
                solve_and_lift_itm_root(u_k1, u_hi, alpha_s, beta_k, v2, df_pay1, k1, fee, true)?;
            Ok(vec![(lo_bound, LogSpotBound::Finite(u2))])
        } else {
            // Negative carry (alpha_s > df_pay1): lim_{u -> +inf} f_itm(u) = +inf.
            // Unique minimum of f_itm wrt S is at Phi(d1) = df_pay1 / alpha_s.
            let z_min = norm_inv_f64(dp10 / as0)?;
            let u_min = (bk0 / as0).ln() + v20 * (z_min - 0.5 * v20);

            let find_upper_crossing = |left: f64| -> Result<T, HolderExtensibleError> {
                let mut right = left + (v20.max(0.25) * 4.0);
                for _ in 0..80 {
                    if fitm_log_spot_f64(right, as0, bk0, v20, dp10, k10, fee0, true) > 0.0 {
                        break;
                    }
                    right += (right - left).max(2.0);
                }
                solve_and_lift_itm_root(left, right, alpha_s, beta_k, v2, df_pay1, k1, fee, true)
            };

            match lower_opt {
                None => {
                    // f(u_k1) <= 0 and f(+inf) = +inf => single upward crossing on [max(u_k1, u_min), +inf).
                    let start = if u_min > u_k1 { u_min } else { u_k1 };
                    let u3 = find_upper_crossing(start)?;
                    Ok(vec![(LogSpotBound::Finite(u3), LogSpotBound::PosInfinity)])
                }
                Some(lo_bound) => {
                    if u_min <= u_k1 {
                        // f_itm is strictly increasing on [u_k1, +inf) from f_at_k1 > 0.
                        Ok(vec![(lo_bound, LogSpotBound::PosInfinity)])
                    } else {
                        let f_min = fitm_log_spot_f64(u_min, as0, bk0, v20, dp10, k10, fee0, true);
                        if f_min >= 0.0 {
                            Ok(vec![(lo_bound, LogSpotBound::PosInfinity)])
                        } else {
                            let u2 = solve_and_lift_itm_root(
                                u_k1, u_min, alpha_s, beta_k, v2, df_pay1, k1, fee, true,
                            )?;
                            let u3 = find_upper_crossing(u_min)?;
                            Ok(vec![
                                (lo_bound, LogSpotBound::Finite(u2)),
                                (LogSpotBound::Finite(u3), LogSpotBound::PosInfinity),
                            ])
                        }
                    }
                }
            }
        }
    } else {
        // PUT:
        // On [u_k1, +inf): f(u) = V_2(e^u) - fee is strictly decreasing from f_at_k1 to -fee.
        let upper_opt = if f_at_k1 <= 0.0 {
            None
        } else if fee0 == 0.0 {
            Some(LogSpotBound::PosInfinity)
        } else {
            let mut u_hi = u_k1.max((bk0 / as0).ln()) + (v20.max(0.25) * 4.0);
            for _ in 0..80 {
                if v2_log_spot_f64(u_hi, as0, bk0, v20, false) - fee0 < 0.0 {
                    break;
                }
                u_hi += (u_hi - u_k1).max(2.0);
            }
            if v2_log_spot_f64(u_hi, as0, bk0, v20, false) - fee0 >= 0.0 {
                return Err(HolderExtensibleError::BoundaryFailure);
            }
            Some(LogSpotBound::Finite(solve_and_lift_lapse_root(
                u_k1, u_hi, alpha_s, beta_k, v2, fee, false,
            )?))
        };

        let lim_zero = bk0 - dp10 * k10 - fee0;
        if as0 <= dp10 {
            // f_itm is strictly increasing on (-inf, u_k1] from lim_zero to f_at_k1.
            let Some(hi_bound) = upper_opt else {
                return Ok(Vec::new());
            };
            if lim_zero >= 0.0 {
                return Ok(vec![(LogSpotBound::NegInfinity, hi_bound)]);
            }
            let mut u_lo = u_k1.min((bk0 / as0).ln()) - (v20.max(0.25) * 4.0);
            for _ in 0..80 {
                if fitm_log_spot_f64(u_lo, as0, bk0, v20, dp10, k10, fee0, false) < 0.0 {
                    break;
                }
                u_lo -= (u_k1 - u_lo).max(2.0);
            }
            if fitm_log_spot_f64(u_lo, as0, bk0, v20, dp10, k10, fee0, false) >= 0.0 {
                return Ok(vec![(LogSpotBound::NegInfinity, hi_bound)]);
            }
            let u1 =
                solve_and_lift_itm_root(u_lo, u_k1, alpha_s, beta_k, v2, df_pay1, k1, fee, false)?;
            Ok(vec![(LogSpotBound::Finite(u1), hi_bound)])
        } else {
            // Negative carry (alpha_s > df_pay1): f_itm'(0+) = df_pay1 - alpha_s < 0, convex on (0, K_1].
            let z_min = norm_inv_f64(dp10 / as0)?;
            let u_min = (bk0 / as0).ln() + v20 * (-z_min - 0.5 * v20);

            let find_lower_crossing = |right: f64| -> Result<T, HolderExtensibleError> {
                let mut left = right - (v20.max(0.25) * 4.0);
                for _ in 0..80 {
                    if fitm_log_spot_f64(left, as0, bk0, v20, dp10, k10, fee0, false) > 0.0 {
                        break;
                    }
                    left -= (right - left).max(2.0);
                }
                solve_and_lift_itm_root(left, right, alpha_s, beta_k, v2, df_pay1, k1, fee, false)
            };

            match upper_opt {
                None => {
                    if lim_zero <= 0.0 {
                        Ok(Vec::new())
                    } else {
                        let right = if u_min < u_k1 { u_min } else { u_k1 };
                        let u0 = find_lower_crossing(right)?;
                        Ok(vec![(LogSpotBound::NegInfinity, LogSpotBound::Finite(u0))])
                    }
                }
                Some(hi_bound) => {
                    if u_min >= u_k1 {
                        // f_itm strictly decreasing on (-inf, u_k1] down to f_at_k1 > 0 => always > 0!
                        Ok(vec![(LogSpotBound::NegInfinity, hi_bound)])
                    } else {
                        let f_min = fitm_log_spot_f64(u_min, as0, bk0, v20, dp10, k10, fee0, false);
                        if f_min >= 0.0 {
                            Ok(vec![(LogSpotBound::NegInfinity, hi_bound)])
                        } else {
                            let u1 = solve_and_lift_itm_root(
                                u_min, u_k1, alpha_s, beta_k, v2, df_pay1, k1, fee, false,
                            )?;
                            if lim_zero > 0.0 {
                                let u0 = find_lower_crossing(u_min)?;
                                Ok(vec![
                                    (LogSpotBound::NegInfinity, LogSpotBound::Finite(u0)),
                                    (LogSpotBound::Finite(u1), hi_bound),
                                ])
                            } else {
                                Ok(vec![(LogSpotBound::Finite(u1), hi_bound)])
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Terminal piecewise-linear fallback when residual variance $v_2 = \sigma \sqrt{T_2 - T_1}$ vanishes:
/// $H(S) = \max\bigl(D_{\text{pay1}}(\phi(S - K_1))^+, (\phi(\alpha_S S - \beta_K))^+ - A, 0\bigr)$.
#[allow(clippy::too_many_arguments)]
fn price_zero_residual_vol<T: Real>(
    f1: T,
    df_r1: T,
    v1: T,
    df_pay1: T,
    k1: T,
    alpha_s: T,
    beta_k: T,
    fee: T,
    is_call: bool,
) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
    let bs1 = |strike: T, call: bool| -> T {
        if strike.val() <= 0.0 {
            if call {
                df_r1 * (f1 - strike)
            } else {
                T::zero()
            }
        } else if v1.val() <= 0.0 {
            let intr = if call { f1 - strike } else { strike - f1 };
            df_r1 * intr.max_val(T::zero())
        } else {
            black76_price(f1, strike, v1, T::one(), df_r1, call)
        }
    };

    let euro_t1 = df_pay1 * bs1(k1, is_call);
    if is_call {
        // Extended payoff at T_1 is alpha_s * (S - k_ext)^+ where k_ext = (beta_k + fee) / alpha_s.
        let k_ext = (beta_k + fee) / alpha_s;
        if (alpha_s - df_pay1).val().abs() <= 1e-14
            && !(alpha_s - df_pay1).has_nonzero_derivative_lanes()
        {
            if k_ext.val() < k1.val() {
                let npv = alpha_s * bs1(k_ext, true);
                return Ok(HolderExtensibleValuation {
                    npv,
                    european_t1_npv: euro_t1,
                    extension_value: npv - euro_t1,
                    extension_intervals: vec![(k_ext.val(), f64::INFINITY)],
                });
            }
            return Ok(HolderExtensibleValuation {
                npv: euro_t1,
                european_t1_npv: euro_t1,
                extension_value: T::zero(),
                extension_intervals: Vec::new(),
            });
        }
        if alpha_s.val() < df_pay1.val() {
            if k_ext.val() >= k1.val() {
                return Ok(HolderExtensibleValuation {
                    npv: euro_t1,
                    european_t1_npv: euro_t1,
                    extension_value: T::zero(),
                    extension_intervals: Vec::new(),
                });
            }
            let s_cross = (df_pay1 * k1 - beta_k - fee) / (df_pay1 - alpha_s);
            let ext =
                alpha_s * bs1(k_ext, true) + (df_pay1 - alpha_s) * bs1(s_cross, true) - euro_t1;
            let npv = euro_t1 + ext;
            return Ok(HolderExtensibleValuation {
                npv,
                european_t1_npv: euro_t1,
                extension_value: ext,
                extension_intervals: vec![(k_ext.val(), s_cross.val())],
            });
        }
        // alpha_s > df_pay1:
        if k_ext.val() <= k1.val() {
            let npv = alpha_s * bs1(k_ext, true);
            return Ok(HolderExtensibleValuation {
                npv,
                european_t1_npv: euro_t1,
                extension_value: npv - euro_t1,
                extension_intervals: vec![(k_ext.val(), f64::INFINITY)],
            });
        }
        let s_cross = (beta_k + fee - df_pay1 * k1) / (alpha_s - df_pay1);
        let ext = (alpha_s - df_pay1) * bs1(s_cross, true);
        let npv = euro_t1 + ext;
        Ok(HolderExtensibleValuation {
            npv,
            european_t1_npv: euro_t1,
            extension_value: ext,
            extension_intervals: vec![(s_cross.val(), f64::INFINITY)],
        })
    } else {
        // Put: extended payoff at T_1 is (beta_k - fee - alpha_s * S)^+.
        if (beta_k - fee).val() <= 0.0 {
            return Ok(HolderExtensibleValuation {
                npv: euro_t1,
                european_t1_npv: euro_t1,
                extension_value: T::zero(),
                extension_intervals: Vec::new(),
            });
        }
        let k_ext = (beta_k - fee) / alpha_s;
        if (alpha_s - df_pay1).val().abs() <= 1e-14
            && !(alpha_s - df_pay1).has_nonzero_derivative_lanes()
        {
            if k_ext.val() > k1.val() {
                let npv = alpha_s * bs1(k_ext, false);
                return Ok(HolderExtensibleValuation {
                    npv,
                    european_t1_npv: euro_t1,
                    extension_value: npv - euro_t1,
                    extension_intervals: vec![(0.0, k_ext.val())],
                });
            }
            return Ok(HolderExtensibleValuation {
                npv: euro_t1,
                european_t1_npv: euro_t1,
                extension_value: T::zero(),
                extension_intervals: Vec::new(),
            });
        }
        if alpha_s.val() < df_pay1.val() {
            if k_ext.val() <= k1.val() {
                return Ok(HolderExtensibleValuation {
                    npv: euro_t1,
                    european_t1_npv: euro_t1,
                    extension_value: T::zero(),
                    extension_intervals: Vec::new(),
                });
            }
            let s_cross = (df_pay1 * k1 - beta_k + fee) / (df_pay1 - alpha_s);
            let ext = if s_cross.val() <= 0.0 {
                alpha_s * bs1(k_ext, false) - euro_t1
            } else {
                alpha_s * bs1(k_ext, false) + (df_pay1 - alpha_s) * bs1(s_cross, false) - euro_t1
            };
            let npv = euro_t1 + ext;
            return Ok(HolderExtensibleValuation {
                npv,
                european_t1_npv: euro_t1,
                extension_value: ext,
                extension_intervals: vec![(s_cross.val().max(0.0), k_ext.val())],
            });
        }
        if k_ext.val() >= k1.val() {
            let npv = alpha_s * bs1(k_ext, false);
            return Ok(HolderExtensibleValuation {
                npv,
                european_t1_npv: euro_t1,
                extension_value: npv - euro_t1,
                extension_intervals: vec![(0.0, k_ext.val())],
            });
        }
        let s_cross = (beta_k - fee - df_pay1 * k1) / (alpha_s - df_pay1);
        if s_cross.val() <= 0.0 {
            return Ok(HolderExtensibleValuation {
                npv: euro_t1,
                european_t1_npv: euro_t1,
                extension_value: T::zero(),
                extension_intervals: Vec::new(),
            });
        }
        let ext = (alpha_s - df_pay1) * bs1(s_cross, false);
        let npv = euro_t1 + ext;
        Ok(HolderExtensibleValuation {
            npv,
            european_t1_npv: euro_t1,
            extension_value: ext,
            extension_intervals: vec![(0.0, s_cross.val())],
        })
    }
}

/// Core closed-form bivariate-normal pricing kernel parameterized by general two-period
/// discount/carry factors and variance increments.
#[allow(clippy::too_many_arguments)]
fn price_holder_extensible_from_factors<T: Real>(
    spot: T,
    k1: T,
    k2: T,
    fee_t1: T,
    is_call: bool,
    df_r1: T,
    df_q1: T,
    df_pay1: T,
    v1: T,
    df_r12: T,
    df_q12: T,
    df_pay2: T,
    v2: T,
) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
    let f1 = spot * (df_q1 / df_r1);
    let alpha_s = df_pay2 * df_q12;
    let beta_k = df_pay2 * df_r12 * k2;

    if v2.val() <= 1e-13 {
        if v2.val() == 0.0 && v2.has_nonzero_derivative_lanes() {
            return Err(HolderExtensibleError::BoundaryFailure);
        }
        return price_zero_residual_vol(
            f1, df_r1, v1, df_pay1, k1, alpha_s, beta_k, fee_t1, is_call,
        );
    }

    if v1.val() <= 1e-14 {
        if v1.val() == 0.0 && v1.has_nonzero_derivative_lanes() {
            return Err(HolderExtensibleError::BoundaryFailure);
        }
        let intr1 = if is_call {
            df_pay1 * (f1 - k1).max_val(T::zero())
        } else {
            df_pay1 * (k1 - f1).max_val(T::zero())
        };
        let euro_t1 = df_r1 * intr1;
        let ext_val_t1 = v2_log_spot_t(f1.ln(), alpha_s, beta_k, v2, is_call) - fee_t1;
        let best_t1 = intr1.max_val(ext_val_t1).max_val(T::zero());
        let npv = df_r1 * best_t1;
        let ext = npv - euro_t1;
        let intervals = if ext_val_t1.val() > intr1.val() {
            vec![(f1.val(), f1.val())]
        } else {
            Vec::new()
        };
        return Ok(HolderExtensibleValuation {
            npv,
            european_t1_npv: euro_t1,
            extension_value: ext,
            extension_intervals: intervals,
        });
    }

    let euro_t1 = df_pay1 * black76_price(f1, k1, v1, T::one(), df_r1, is_call);
    let intervals = resolve_extension_intervals(alpha_s, beta_k, v2, df_pay1, k1, fee_t1, is_call)?;
    if intervals.is_empty() {
        return Ok(HolderExtensibleValuation {
            npv: euro_t1,
            european_t1_npv: euro_t1,
            extension_value: T::zero(),
            extension_intervals: Vec::new(),
        });
    }

    let ln_f1 = f1.ln();
    let half_v1_sq = v1 * v1 * 0.5;
    let d2_1 = |u: T| (ln_f1 - u - half_v1_sq) / v1;
    let d1_1 = |u: T| d2_1(u) + v1;

    // Univariate normal probability P(u_lo < ln(S_{T_1}) < u_hi) under measure shifted by `is_d1`.
    let uni_prob = |lo: LogSpotBound<T>, hi: LogSpotBound<T>, is_d1: bool| -> T {
        let eval_cdf = |b: LogSpotBound<T>| -> T {
            match b {
                LogSpotBound::NegInfinity => T::one(),
                LogSpotBound::PosInfinity => T::zero(),
                LogSpotBound::Finite(u) => {
                    let d = if is_d1 { d1_1(u) } else { d2_1(u) };
                    d.norm_cdf()
                }
            }
        };
        eval_cdf(lo) - eval_cdf(hi)
    };

    let v_tot = (v1 * v1 + v2 * v2).sqrt();
    let rho = v1 / v_tot;
    let f2 = f1 * (df_q12 / df_r12);
    let d2_2 = ((f2 / k2).ln() - v_tot * v_tot * 0.5) / v_tot;
    let d1_2 = d2_2 + v_tot;
    let (b_d1, b_d2, corr) = if is_call {
        (d1_2, d2_2, rho)
    } else {
        (-d1_2, -d2_2, -rho)
    };

    // Bivariate normal probability P(u_lo < ln(S_{T_1}) < u_hi, ITM at T_2).
    let biv_prob = |lo: LogSpotBound<T>, hi: LogSpotBound<T>, is_d1: bool| -> T {
        let b2 = if is_d1 { b_d1 } else { b_d2 };
        let eval_biv = |b: LogSpotBound<T>| -> T {
            match b {
                LogSpotBound::NegInfinity => b2.norm_cdf(),
                LogSpotBound::PosInfinity => T::zero(),
                LogSpotBound::Finite(u) => {
                    let a = if is_d1 { d1_1(u) } else { d2_1(u) };
                    bivariate_normal_cdf(a, b2, corr)
                }
            }
        };
        eval_biv(lo) - eval_biv(hi)
    };

    let share_pv_2 = spot * df_q1 * df_q12 * df_pay2;
    let strike_pv_2 = k2 * df_r1 * df_r12 * df_pay2;
    let share_pv_1 = spot * df_q1 * df_pay1;
    let strike_pv_1 = k1 * df_r1 * df_pay1;
    let u_k1_t = k1.ln();

    let clamp_ge_k1 = |b: LogSpotBound<T>| -> LogSpotBound<T> {
        match b {
            LogSpotBound::NegInfinity => LogSpotBound::Finite(u_k1_t),
            LogSpotBound::PosInfinity => LogSpotBound::PosInfinity,
            LogSpotBound::Finite(u) => {
                if u.val() >= u_k1_t.val() {
                    LogSpotBound::Finite(u)
                } else {
                    LogSpotBound::Finite(u_k1_t)
                }
            }
        }
    };
    let clamp_le_k1 = |b: LogSpotBound<T>| -> LogSpotBound<T> {
        match b {
            LogSpotBound::NegInfinity => LogSpotBound::NegInfinity,
            LogSpotBound::PosInfinity => LogSpotBound::Finite(u_k1_t),
            LogSpotBound::Finite(u) => {
                if u.val() <= u_k1_t.val() {
                    LogSpotBound::Finite(u)
                } else {
                    LogSpotBound::Finite(u_k1_t)
                }
            }
        }
    };

    let mut ext_value = T::zero();
    let mut spot_intervals = Vec::with_capacity(intervals.len());

    for &(lo, hi) in &intervals {
        spot_intervals.push((lo.to_spot_f64(), hi.to_spot_f64()));

        let v2_pv = if is_call {
            share_pv_2 * biv_prob(lo, hi, true) - strike_pv_2 * biv_prob(lo, hi, false)
        } else {
            strike_pv_2 * biv_prob(lo, hi, false) - share_pv_2 * biv_prob(lo, hi, true)
        };
        let fee_pv = fee_t1 * df_r1 * uni_prob(lo, hi, false);

        let intr1_pv = if is_call {
            let lo_c = clamp_ge_k1(lo);
            let hi_c = clamp_ge_k1(hi);
            if lo_c.to_spot_f64() < hi_c.to_spot_f64() {
                share_pv_1 * uni_prob(lo_c, hi_c, true) - strike_pv_1 * uni_prob(lo_c, hi_c, false)
            } else {
                T::zero()
            }
        } else {
            let lo_c = clamp_le_k1(lo);
            let hi_c = clamp_le_k1(hi);
            if lo_c.to_spot_f64() < hi_c.to_spot_f64() {
                strike_pv_1 * uni_prob(lo_c, hi_c, false) - share_pv_1 * uni_prob(lo_c, hi_c, true)
            } else {
                T::zero()
            }
        };

        ext_value += v2_pv - fee_pv - intr1_pv;
    }

    let npv = euro_t1 + ext_value;
    if ![npv, euro_t1, ext_value].iter().all(Real::all_lanes_finite) {
        return Err(HolderExtensibleError::Numerical);
    }

    Ok(HolderExtensibleValuation {
        npv,
        european_t1_npv: euro_t1,
        extension_value: ext_value,
        extension_intervals: spot_intervals,
    })
}

/// Longstaff (1990) / QuantLib analytic bivariate-normal engine for [`HolderExtensibleOptionSpec`].
pub struct AnalyticHolderExtensibleOptionEngine;

impl AnalyticHolderExtensibleOptionEngine {
    pub fn price_details<T: Real>(
        spec: &HolderExtensibleOptionSpec<T>,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if ![
                spec.spot,
                spec.first_strike,
                spec.second_strike,
                spec.extension_fee,
                spec.first_expiry,
                spec.second_expiry,
                spec.rate,
                spec.div_yield,
                spec.vol,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || spec.spot.val() <= 0.0
                || spec.first_strike.val() <= 0.0
                || spec.second_strike.val() <= 0.0
                || spec.extension_fee.val() < 0.0
                || spec.first_expiry.val() < 0.0
                || spec.second_expiry.val() <= spec.first_expiry.val()
                || spec.vol.val() <= 0.0
            {
                return Err(HolderExtensibleError::InvalidInput(
                    "invalid HolderExtensibleOptionSpec parameters",
                ));
            }
            let t1 = spec.first_expiry;
            let tau = spec.second_expiry - t1;
            let df_r1 = (-spec.rate * t1).exp();
            let df_q1 = (-spec.div_yield * t1).exp();
            let df_r12 = (-spec.rate * tau).exp();
            let df_q12 = (-spec.div_yield * tau).exp();
            let v1 = if t1.val() == 0.0 && !t1.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                spec.vol * t1.sqrt()
            };
            let v2 = spec.vol * tau.sqrt();

            price_holder_extensible_from_factors(
                spec.spot,
                spec.first_strike,
                spec.second_strike,
                spec.extension_fee,
                spec.is_call,
                df_r1,
                df_q1,
                T::one(),
                v1,
                df_r12,
                df_q12,
                T::one(),
                v2,
            )
        })
    }

    pub fn price<T: Real>(
        spec: &HolderExtensibleOptionSpec<T>,
    ) -> Result<T, HolderExtensibleError> {
        Ok(Self::price_details(spec)?.npv)
    }
}

pub fn try_price_holder_extensible_option<T: Real>(
    spec: &HolderExtensibleOptionSpec<T>,
) -> Result<T, HolderExtensibleError> {
    AnalyticHolderExtensibleOptionEngine::price(spec)
}

/// Recorded holder action once `as_of > first_expiry` on [`DatedHolderExtensibleOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolderExtensibleStatus {
    Extended,
    ExercisedFirst,
    Lapsed,
}

/// Dated wrapper for [`HolderExtensibleOptionSpec`] supporting pre-decision (`as_of <= first_expiry`)
/// and post-decision (`first_expiry < as_of <= second_expiry`) valuation over [`DatedEquityMarket`]
/// or explicit [`YieldTermStructure`] curves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedHolderExtensibleOption<T: Real = f64> {
    pub option_type: OptionType,
    pub first_strike: T,
    pub second_strike: T,
    pub extension_fee: T,
    pub first_expiry: Date,
    pub second_expiry: Date,
    pub first_payment: Date,
    pub second_payment: Date,
    pub fee_payment: Date,
    pub notional: T,
}

impl<T: Real> DatedHolderExtensibleOption<T> {
    pub fn new(
        option_type: OptionType,
        first_strike: T,
        second_strike: T,
        extension_fee: T,
        first_expiry: Date,
        second_expiry: Date,
        notional: T,
    ) -> Result<Self, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if ![first_strike, second_strike, extension_fee, notional]
                .iter()
                .all(Real::all_lanes_finite)
                || first_strike.val() <= 0.0
                || second_strike.val() <= 0.0
                || extension_fee.val() < 0.0
                || notional.val() <= 0.0
                || second_expiry <= first_expiry
            {
                return Err(HolderExtensibleError::InvalidInput(
                    "invalid DatedHolderExtensibleOption strikes, fee, notional, or dates",
                ));
            }
            Ok(Self {
                option_type,
                first_strike,
                second_strike,
                extension_fee,
                first_expiry,
                second_expiry,
                first_payment: first_expiry,
                second_payment: second_expiry,
                fee_payment: first_expiry,
                notional,
            })
        })
    }

    pub fn with_payment_dates(
        mut self,
        first_payment: Date,
        second_payment: Date,
        fee_payment: Date,
    ) -> Result<Self, HolderExtensibleError> {
        if first_payment < self.first_expiry
            || second_payment < self.second_expiry
            || fee_payment < self.first_expiry
        {
            return Err(HolderExtensibleError::InvalidInput(
                "payment dates cannot precede their corresponding exercise/decision dates",
            ));
        }
        self.first_payment = first_payment;
        self.second_payment = second_payment;
        self.fee_payment = fee_payment;
        Ok(self)
    }

    /// Price on or before `first_expiry` against a [`DatedEquityMarket`].
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        market: &DatedEquityMarket<T>,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if as_of > self.first_expiry {
                return Err(HolderExtensibleError::MissingObservation(self.first_expiry));
            }
            if !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(HolderExtensibleError::InvalidInput("spot must be positive"));
            }
            let df_r1 = market
                .risk_free
                .relative_discount(as_of, self.first_expiry)?;
            let df_q1 = market.carry.relative_discount(as_of, self.first_expiry)?;
            let df_pay1 = market
                .risk_free
                .relative_discount(self.first_expiry, self.first_payment)?;
            let df_r12 = market
                .risk_free
                .relative_discount(self.first_expiry, self.second_expiry)?;
            let df_q12 = market
                .carry
                .relative_discount(self.first_expiry, self.second_expiry)?;
            let df_pay2 = market
                .risk_free
                .relative_discount(self.second_expiry, self.second_payment)?;
            let df_fee = market
                .risk_free
                .relative_discount(self.first_expiry, self.fee_payment)?;

            let var1 = market
                .variance
                .variance_increment(as_of, self.first_expiry)?;
            let var2 = market
                .variance
                .variance_increment(self.first_expiry, self.second_expiry)?;
            let v1 = if var1.val() == 0.0 {
                if var1.has_nonzero_derivative_lanes() {
                    return Err(HolderExtensibleError::BoundaryFailure);
                }
                T::zero()
            } else {
                var1.sqrt()
            };
            let v2 = if var2.val() == 0.0 {
                if var2.has_nonzero_derivative_lanes() {
                    return Err(HolderExtensibleError::BoundaryFailure);
                }
                T::zero()
            } else {
                var2.sqrt()
            };

            let unit = price_holder_extensible_from_factors(
                spot,
                self.first_strike,
                self.second_strike,
                self.extension_fee * df_fee,
                self.option_type.is_call(),
                df_r1,
                df_q1,
                df_pay1,
                v1,
                df_r12,
                df_q12,
                df_pay2,
                v2,
            )?;

            Ok(HolderExtensibleValuation {
                npv: unit.npv * self.notional,
                european_t1_npv: unit.european_t1_npv * self.notional,
                extension_value: unit.extension_value * self.notional,
                extension_intervals: unit.extension_intervals,
            })
        })
    }

    /// Price on or before `first_expiry` against [`YieldTermStructure`] risk-free and dividend curves
    /// and constant annualized volatility `vol`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_curves<
        R: YieldTermStructure<T> + ?Sized,
        Q: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        spot: T,
        risk_free: &R,
        dividend: &Q,
        clock: &DayCounter,
        vol: T,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if as_of > self.first_expiry {
                return Err(HolderExtensibleError::MissingObservation(self.first_expiry));
            }
            if !spot.all_lanes_finite()
                || spot.val() <= 0.0
                || !vol.all_lanes_finite()
                || vol.val() <= 0.0
            {
                return Err(HolderExtensibleError::InvalidInput(
                    "spot and vol must be strictly positive",
                ));
            }
            let disc_r = CashflowDiscount::new(risk_free, clock, as_of)?;
            let disc_q = CashflowDiscount::new(dividend, clock, as_of)?;

            let df_r1 = disc_r.at(self.first_expiry)?;
            let df_q1 = disc_q.at(self.first_expiry)?;
            let df_pay1 = disc_r.at(self.first_payment)? / df_r1;
            let df_r12 = disc_r.at(self.second_expiry)? / df_r1;
            let df_q12 = disc_q.at(self.second_expiry)? / df_q1;
            let df_pay2 = disc_r.at(self.second_payment)? / disc_r.at(self.second_expiry)?;
            let df_fee = disc_r.at(self.fee_payment)? / df_r1;

            let t1 = clock.year_fraction(as_of, self.first_expiry, None, None);
            let tau = clock.year_fraction(self.first_expiry, self.second_expiry, None, None);
            if !t1.is_finite() || t1 < 0.0 || !tau.is_finite() || tau <= 0.0 {
                return Err(HolderExtensibleError::InvalidInput("invalid year fraction"));
            }
            let v1 = if t1 == 0.0 {
                T::zero()
            } else {
                vol * t1.sqrt()
            };
            let v2 = vol * tau.sqrt();

            let unit = price_holder_extensible_from_factors(
                spot,
                self.first_strike,
                self.second_strike,
                self.extension_fee * df_fee,
                self.option_type.is_call(),
                df_r1,
                df_q1,
                df_pay1,
                v1,
                df_r12,
                df_q12,
                df_pay2,
                v2,
            )?;

            Ok(HolderExtensibleValuation {
                npv: unit.npv * self.notional,
                european_t1_npv: unit.european_t1_npv * self.notional,
                extension_value: unit.extension_value * self.notional,
                extension_intervals: unit.extension_intervals,
            })
        })
    }

    /// Seasoned valuation after `first_expiry` given the recorded `status` (and optional past
    /// exercise fixing if awaiting delayed settlement).
    pub fn price_seasoned(
        &self,
        as_of: Date,
        spot: T,
        market: &DatedEquityMarket<T>,
        status: HolderExtensibleStatus,
        past_fixing: Option<T>,
    ) -> Result<T, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if as_of <= self.first_expiry {
                return Err(HolderExtensibleError::InvalidInput(
                    "use `price` on or before first_expiry",
                ));
            }
            let is_call = self.option_type.is_call();
            match status {
                HolderExtensibleStatus::Lapsed => Ok(T::zero()),
                HolderExtensibleStatus::ExercisedFirst => {
                    if as_of > self.first_payment {
                        return Ok(T::zero());
                    }
                    let s_fix = past_fixing
                        .ok_or(HolderExtensibleError::MissingObservation(self.first_expiry))?;
                    let df = market
                        .risk_free
                        .relative_discount(as_of, self.first_payment)?;
                    let intr = if is_call {
                        (s_fix - self.first_strike).max_val(T::zero())
                    } else {
                        (self.first_strike - s_fix).max_val(T::zero())
                    };
                    Ok(self.notional * df * intr)
                }
                HolderExtensibleStatus::Extended => {
                    let fee_owed = if as_of <= self.fee_payment {
                        self.extension_fee
                            * market
                                .risk_free
                                .relative_discount(as_of, self.fee_payment)?
                    } else {
                        T::zero()
                    };
                    if as_of > self.second_payment {
                        return Ok(-self.notional * fee_owed);
                    }
                    let df_pay2 = market
                        .risk_free
                        .relative_discount(as_of, self.second_payment)?;
                    let opt2 = if as_of >= self.second_expiry {
                        let s_fix = past_fixing
                            .or_else(|| (as_of == self.second_expiry).then_some(spot))
                            .ok_or(HolderExtensibleError::MissingObservation(
                                self.second_expiry,
                            ))?;
                        let intr = if is_call {
                            (s_fix - self.second_strike).max_val(T::zero())
                        } else {
                            (self.second_strike - s_fix).max_val(T::zero())
                        };
                        df_pay2 * intr
                    } else {
                        if !spot.all_lanes_finite() || spot.val() <= 0.0 {
                            return Err(HolderExtensibleError::InvalidInput(
                                "spot must be positive",
                            ));
                        }
                        let df_r2 = market
                            .risk_free
                            .relative_discount(as_of, self.second_expiry)?;
                        let df_q2 = market.carry.relative_discount(as_of, self.second_expiry)?;
                        let var2 = market
                            .variance
                            .variance_increment(as_of, self.second_expiry)?;
                        let fwd = spot * (df_q2 / df_r2);
                        if var2.val() <= 0.0 {
                            let intr = if is_call {
                                (fwd - self.second_strike).max_val(T::zero())
                            } else {
                                (self.second_strike - fwd).max_val(T::zero())
                            };
                            df_pay2 * intr
                        } else {
                            black76_price(
                                fwd,
                                self.second_strike,
                                var2.sqrt(),
                                T::one(),
                                df_pay2,
                                is_call,
                            )
                        }
                    };
                    Ok(self.notional * (opt2 - fee_owed))
                }
            }
        })
    }
}
