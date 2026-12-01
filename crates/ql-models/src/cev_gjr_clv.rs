use crate::HestonParams;
use crate::short_rate::decay_integral_ratio;
use crate::slv::slv_particle_shock;
use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
use ql_math::{Interpolator1D, MonotoneCubicInterpolator, brent_solve, inv_norm_cdf_f64};
use std::sync::Arc;

// =============================================================================
// Generic `Real` Gamma & Non-Central Chi-Squared Primitives (shared internally)
// =============================================================================

/// Godfrey 15-term Lanczos `ln(Gamma(z))` for `z > 0` in generic `T: Real` (53-bit accuracy).
pub(crate) fn ln_gamma_real<T: Real>(z: T) -> T {
    const G: f64 = 607.0 / 128.0;
    const C: [f64; 15] = [
        0.999_999_999_999_997_1,
        57.156_235_665_862_92,
        -59.597_960_355_475_49,
        14.136_097_974_741_747,
        -0.491_913_816_097_620_2,
        3.399_464_998_481_189e-5,
        4.652_362_892_704_858e-5,
        -9.837_447_530_487_956e-5,
        1.580_887_032_249_125e-4,
        -2.102_644_417_241_048_8e-4,
        2.174_396_181_152_126_5e-4,
        -1.643_181_065_367_639e-4,
        8.441_822_398_385_275e-5,
        -2.619_083_840_158_140_8e-5,
        3.689_918_265_953_162_5e-6,
    ];
    let mut sum = T::from_f64(C[0]);
    for (k, &ck) in C.iter().enumerate().skip(1) {
        sum += T::from_f64(ck) / (z + T::from_f64((k - 1) as f64));
    }
    let t = z + T::from_f64(G - 0.5);
    let half_ln_2pi = T::from_f64(0.5 * std::f64::consts::TAU.ln());
    half_ln_2pi + (z - T::from_f64(0.5)) * t.ln() - t + sum.ln()
}

/// Cancellation-free `ln(1 + d) - d` for `d > -1`.
#[inline]
fn ln1p_minus_delta<T: Real>(d: T) -> T {
    if d.val().abs() < 0.15 {
        let mut sum = T::zero();
        let mut power = T::one();
        for m in 0..18 {
            sum += power / T::from_f64((m + 2) as f64);
            power *= -d;
        }
        -d * d * sum
    } else {
        (T::one() + d).ln() - d
    }
}

/// Cancellation-free `x^(a - 1) * exp(-x) / Gamma(a)` for `a > 0, x > 0`.
pub(crate) fn gamma_p_derivative_real<T: Real>(a: T, x: T) -> T {
    if x.val() <= 0.0 || a.val() <= 0.0 {
        return T::zero();
    }
    if a.val() >= 15.0 && (x.val() - a.val()).abs() <= 0.5 * a.val() {
        let d = (x - a) / a;
        let inv_a = T::one() / a;
        let inv_a2 = inv_a * inv_a;
        // Stirling series remainder for ln Gamma(a)
        let stirling_rem = inv_a
            * (T::from_f64(1.0 / 12.0)
                + inv_a2
                    * (-T::from_f64(1.0 / 360.0)
                        + inv_a2
                            * (T::from_f64(1.0 / 1260.0)
                                + inv_a2
                                    * (-T::from_f64(1.0 / 1680.0)
                                        + inv_a2 * T::from_f64(1.0 / 1188.0)))));
        let log_val = a * ln1p_minus_delta(d) - x.ln()
            + (a / T::from_f64(std::f64::consts::TAU)).ln() * 0.5
            - stirling_rem;
        if log_val.val() < -740.0 {
            T::zero()
        } else {
            log_val.exp()
        }
    } else {
        let log_val = (a - T::one()) * x.ln() - x - ln_gamma_real(a);
        if log_val.val() < -740.0 {
            T::zero()
        } else {
            log_val.exp()
        }
    }
}

/// Regularized incomplete gamma `(P(a, x), Q(a, x))` in generic `T: Real`.
pub(crate) fn reg_gamma_pq<T: Real>(a: T, x: T) -> (T, T) {
    if x.val() <= 0.0 {
        return (T::zero(), T::one());
    }
    // Temme (1979) uniform normal asymptotic when `a` is very large and `x ~ a`
    if a.val() > 1500.0 && (x.val() - a.val()).abs() < 12.0 * a.val().sqrt() {
        let d = (x - a) / a;
        let phi_d = -ln1p_minus_delta(d); // d - ln(1 + d) >= 0
        let sign = if d.val() >= 0.0 { 1.0 } else { -1.0 };
        let eta = if d.val().abs() < 1e-5 {
            d * (T::one() - d / 3.0 + d * d * (7.0 / 36.0))
        } else {
            (phi_d * 2.0).sqrt() * sign
        };
        let z = eta * a.sqrt();
        let c0 = if eta.val().abs() < 1e-4 {
            -T::from_f64(1.0 / 3.0) + eta / 12.0 - eta * eta * (2.0 / 135.0)
        } else {
            T::one() / d - T::one() / eta
        };
        let corr = (-z * z * 0.5).exp() / (a * std::f64::consts::TAU).sqrt() * c0;
        let p = (z.norm_cdf() - corr).max_val(T::zero()).min_val(T::one());
        let q = ((-z).norm_cdf() + corr)
            .max_val(T::zero())
            .min_val(T::one());
        return (p, q);
    }

    if x.val() < a.val() + 1.0 {
        let pref = gamma_p_derivative_real(a + T::one(), x);
        if pref.val() == 0.0 {
            return (T::zero(), T::one());
        }
        let mut term = T::one();
        let mut sum = term;
        for m in 1..=2000 {
            term *= x / (a + T::from_f64(m as f64));
            sum += term;
            if term.val().abs() <= 1e-16 * sum.val().abs() {
                break;
            }
        }
        let p = (pref * sum).min_val(T::one());
        (p, T::one() - p)
    } else {
        let pref = gamma_p_derivative_real(a, x);
        if pref.val() == 0.0 {
            return (T::one(), T::zero());
        }
        let tiny = 1e-300;
        let mut b = x + T::one() - a;
        let mut c = T::from_f64(1.0 / tiny);
        let mut d = T::one() / b;
        let mut h = d;
        for m in 1..=2000 {
            let mf = m as f64;
            let an = (a - T::from_f64(mf)) * mf;
            b += T::from_f64(2.0);
            d = an * d + b;
            if d.val().abs() < tiny {
                d = T::from_f64(tiny);
            }
            c = b + an / c;
            if c.val().abs() < tiny {
                c = T::from_f64(tiny);
            }
            d = T::one() / d;
            let delta = d * c;
            h *= delta;
            if (delta.val() - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let q = (pref * x * h).min_val(T::one());
        (T::one() - q, q)
    }
}

pub(crate) fn reg_gamma_p<T: Real>(a: T, x: T) -> T {
    reg_gamma_pq(a, x).0
}

/// Non-central chi-squared CDF `P(X <= x)` (`invert = false`) or survival function
/// `P(X > x)` (`invert = true`) via Benton–Krishnamoorthy (2003) / Ding (1992),
/// preserving `Dual` and `Dual2` derivatives across all parameters.
pub(crate) fn nc_chi2_cdf_or_sf<T: Real>(df: T, ncp: T, x: T, survival: bool) -> T {
    if x.val() <= 0.0 {
        return if survival { T::one() } else { T::zero() };
    }
    if ncp.val() <= 0.0 {
        let (p, q) = reg_gamma_pq(df * 0.5, x * 0.5);
        return if survival { q } else { p };
    }

    // Ultra-large parameter regime: Sankaran (1963) 3-cumulant normal transformation
    if df.val() + ncp.val() > 200_000.0 {
        let m1 = df + ncp;
        let s2 = df + ncp * 2.0;
        let s3 = df + ncp * 3.0;
        let h = T::one() - m1 * s3 * 2.0 / (s2 * s2 * 3.0);
        let p = s2 / (m1 * m1);
        let m = (h - T::one()) * (T::one() - h * 3.0);
        let ratio_h = ((x / m1).ln() * h).exp();
        let numer =
            ratio_h - (T::one() + h * p * (h - T::one() - (T::from_f64(2.0) - h) * m * p * 0.5));
        let denom = h * (p * 2.0).sqrt() * (T::one() + m * p * 0.5);
        let z = numer / denom;
        return if survival {
            (-z).norm_cdf()
        } else {
            z.norm_cdf()
        };
    }

    let errtol = 1e-16;
    let max_iter = 200_000usize;
    let y = x * 0.5;
    let del = df * 0.5;
    let lam = ncp * 0.5;

    if x.val() > df.val() + ncp.val() {
        // Upper tail is smaller: sum Poisson-weighted Q(del + j, y) around k = round(lam)
        let k = lam.val().round().max(0.0) as usize;
        let kf = T::from_f64(k as f64);
        let poisf0 = gamma_p_derivative_real(kf + T::one(), lam);
        let gamf0 = reg_gamma_pq(del + kf, y).1;
        let xtermf0 = gamma_p_derivative_real(del + kf + T::one(), y);

        let mut sum = T::zero();
        let mut poisf = poisf0;
        let mut gamf = gamf0;
        let mut xtermf = xtermf0;
        let mut post_conv = 0usize;
        for step in 0..max_iter {
            let i = k + step;
            let term = poisf * gamf;
            sum += term;
            poisf *= lam / T::from_f64((i + 1) as f64);
            gamf += xtermf;
            xtermf *= y / (del + T::from_f64((i + 1) as f64));
            if (sum.val() == 0.0 || (term.val() / sum.val()).abs() < errtol)
                && term.val() >= (poisf * gamf).val()
            {
                post_conv += 1;
                if post_conv >= 5 {
                    break;
                }
            }
        }

        if k > 0 {
            let mut poisb = poisf0 * kf / lam;
            let mut xtermb = xtermf0 * (del + kf) / y;
            let mut gamb = gamf0 - xtermb;
            let mut post_conv_b = 0usize;
            for i in (0..k).rev() {
                let term = poisb * gamb;
                sum += term;
                if sum.val() == 0.0 || (term.val() / sum.val()).abs() < errtol {
                    post_conv_b += 1;
                    if post_conv_b >= 5 {
                        break;
                    }
                }
                if i > 0 {
                    poisb *= T::from_f64(i as f64) / lam;
                    xtermb *= (del + T::from_f64(i as f64)) / y;
                    gamb -= xtermb;
                }
            }
        }
        let q = sum.max_val(T::zero()).min_val(T::one());
        if survival { q } else { T::one() - q }
    } else if ncp.val() < 200.0 {
        // Ding (1992) forward recursion for small/moderate ncp
        let mut tk = gamma_p_derivative_real(del + T::one(), y);
        let mut uk = (-lam).exp();
        let mut vk = uk;
        let mut sum = tk * vk;
        if sum.val() > 0.0 {
            let mut prev_term = sum.val();
            let mut post_conv = 0usize;
            for i in 1..max_iter {
                tk *= x / (df + T::from_f64((2 * i) as f64));
                uk *= lam / T::from_f64(i as f64);
                vk += uk;
                let term = vk * tk;
                sum += term;
                if (term.val() / sum.val()).abs() < errtol && term.val() <= prev_term {
                    post_conv += 1;
                    if post_conv >= 6 {
                        break;
                    }
                }
                prev_term = term.val();
            }
        }
        let p = sum.max_val(T::zero()).min_val(T::one());
        if survival { T::one() - p } else { p }
    } else {
        // Benton–Krishnamoorthy (2003) bidirectional series for P around k = round(lam)
        let k = lam.val().round().max(0.0) as usize;
        let kf = T::from_f64(k as f64);
        let a = del + kf;
        let gamkf0 = reg_gamma_pq(a, y).0;
        let poiskf0 = gamma_p_derivative_real(kf + T::one(), lam);
        let xtermf0 = gamma_p_derivative_real(a, y);

        let mut sum = poiskf0 * gamkf0;
        if sum.val() > 0.0 {
            let mut gamkb = gamkf0;
            let mut poiskb = poiskf0;
            let mut xtermb = xtermf0 * y / a;
            let mut prev_err = f64::INFINITY;
            let mut post_conv_b = 0usize;
            for i in 1..=k {
                let if64 = i as f64;
                xtermb *= (a - T::from_f64(if64 - 1.0)) / y;
                gamkb += xtermb;
                poiskb *= T::from_f64((k - i + 1) as f64) / lam;
                let errb = gamkb * poiskb;
                sum += errb;
                if (errb.val() / sum.val()).abs() < errtol && errb.val() <= prev_err {
                    post_conv_b += 1;
                    if post_conv_b >= 5 {
                        break;
                    }
                }
                prev_err = errb.val();
            }

            let mut gamkf = gamkf0;
            let mut poiskf = poiskf0;
            let mut xtermf = xtermf0;
            let mut post_conv_f = 0usize;
            for i in 1..max_iter {
                let if64 = i as f64;
                xtermf *= y / (a + T::from_f64(if64 - 1.0));
                gamkf -= xtermf;
                poiskf *= lam / T::from_f64((k + i) as f64);
                let errf = poiskf * gamkf;
                sum += errf;
                if (errf.val() / sum.val()).abs() < errtol {
                    post_conv_f += 1;
                    if post_conv_f >= 5 {
                        break;
                    }
                }
            }
        }
        let p = sum.max_val(T::zero()).min_val(T::one());
        if survival { T::one() - p } else { p }
    }
}

pub(crate) fn nc_chi2_cdf<T: Real>(df: T, ncp: T, x: T) -> T {
    nc_chi2_cdf_or_sf(df, ncp, x, false)
}

pub(crate) fn nc_chi2_sf<T: Real>(df: T, ncp: T, x: T) -> T {
    nc_chi2_cdf_or_sf(df, ncp, x, true)
}

pub(crate) fn nc_chi2_pdf_f64(df: f64, ncp: f64, x: f64) -> f64 {
    if x <= 0.0 || df <= 0.0 || ncp < 0.0 {
        return 0.0;
    }
    if ncp == 0.0 {
        return 0.5 * gamma_p_derivative_real(0.5 * df, 0.5 * x);
    }
    let x2 = 0.5 * x;
    let n2 = 0.5 * df;
    let l2 = 0.5 * ncp;
    let k = l2.trunc().max(0.0) as usize;
    let p0 =
        gamma_p_derivative_real((k + 1) as f64, l2) * gamma_p_derivative_real(n2 + k as f64, x2);
    if p0 == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut pois = p0;
    for i in k..(k + 200_000) {
        sum += pois;
        if pois / sum < 1e-15 {
            break;
        }
        pois *= l2 * x2 / (((i + 1) as f64) * (n2 + i as f64));
    }
    let mut poisb = p0;
    for i in (0..k).rev() {
        poisb *= ((i + 1) as f64) * (n2 + i as f64) / (l2 * x2);
        sum += poisb;
        if poisb / sum < 1e-15 {
            break;
        }
    }
    0.5 * sum
}

pub(crate) fn nc_chi2_inv_cdf_f64(df: f64, ncp: f64, q: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return f64::INFINITY;
    }
    let mean = df + ncp;
    let std = (2.0 * (df + 2.0 * ncp)).sqrt();
    let z = inv_norm_cdf_f64(q);
    // Sankaran initial guess
    let h = 1.0 - 2.0 * mean * (df + 3.0 * ncp) / (3.0 * (df + 2.0 * ncp).powi(2));
    let p = (df + 2.0 * ncp) / (mean * mean);
    let m = (h - 1.0) * (1.0 - 3.0 * h);
    let base = 1.0
        + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)
        + z * h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p);
    let mut guess = if base > 0.0 {
        mean * base.powf(1.0 / h)
    } else {
        (mean + z * std).max(1e-8)
    };
    if !guess.is_finite() || guess <= 0.0 {
        guess = mean.max(1e-4);
    }

    let mut lo = guess * 0.5;
    let mut hi = guess * 1.5 + 1e-6;
    for _ in 0..80 {
        if nc_chi2_cdf(df, ncp, lo) <= q {
            break;
        }
        hi = lo;
        lo *= 0.25;
        if lo < 1e-300 {
            lo = 0.0;
            break;
        }
    }
    for _ in 0..80 {
        if nc_chi2_cdf(df, ncp, hi) >= q {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    brent_solve(|x| nc_chi2_cdf(df, ncp, x) - q, lo, hi, 1e-13, 200).unwrap_or(guess)
}

// =============================================================================
// 1. Cox (1975) / Schroder (1989) Analytical CEV Engine (`AnalyticCEVEngine`)
// =============================================================================

/// Boundary convention at `S -> infinity` for `\beta > 1` CEV pricing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum CevBetaAboveOneMode {
    /// Standard Schroder (1989) martingale formula satisfying `C - P = S_0 e^{-qT} - K e^{-rT}`.
    #[default]
    MartingaleSchroder,
    /// Minimal Feller / Heston–Loewenstein–Willard supermartingale convention used by
    /// `QuantLib::CEVCalculator` (`E[F_T] = F_0 * P(0.5*delta - 1, x_0 / (2t)) <= F_0`).
    QuantLibSupermartingale,
}

/// Parameters for the Constant Elasticity of Variance model
/// `dS_t = (r - q) S_t dt + \alpha S_t^\beta dW_t` with absorption at `0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AnalyticCevParams<T: Real = f64> {
    pub alpha: T,
    pub beta: T,
}

impl<T: Real> AnalyticCevParams<T> {
    pub fn new(alpha: T, beta: T) -> Self {
        Self { alpha, beta }
    }
}

/// Price a European Call or Put under `dS_t = (r - q) S_t dt + \alpha S_t^\beta dW_t`
/// (Cox 1975; Schroder 1989), supporting `0 <= \beta < 1`, `\beta < 0`, `\beta = 1`
/// (exact Black–Scholes–Merton limit), and `\beta > 1`, with smooth `Dual` / `Dual2` Greeks.
#[allow(clippy::too_many_arguments)]
pub fn price_cev_european<T: Real>(
    params: &AnalyticCevParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
) -> T {
    price_cev_european_with_mode(
        params,
        spot,
        strike,
        expiry,
        rate,
        div,
        is_call,
        CevBetaAboveOneMode::MartingaleSchroder,
    )
}

/// Price a European Call or Put on a CEV forward `df_t = \alpha f_t^\beta dW_t` matching
/// `QuantLib::AnalyticCEVEngine(f0, alpha, beta, discountCurve)` across all `\beta`.
pub fn price_cev_forward_ql<T: Real>(
    params: &AnalyticCevParams<T>,
    forward: T,
    strike: T,
    expiry: T,
    discount_factor: T,
    is_call: bool,
) -> T {
    assert!(
        forward.val() > 0.0
            && strike.val() > 0.0
            && expiry.val() >= 0.0
            && params.alpha.val() >= 0.0,
        "CEV requires positive forward/strike and nonnegative expiry/alpha"
    );
    let undisc = price_cev_undiscounted_core(
        params,
        forward,
        strike,
        params.alpha * params.alpha * expiry,
        expiry,
        is_call,
        CevBetaAboveOneMode::QuantLibSupermartingale,
    );
    discount_factor * undisc
}

#[allow(clippy::too_many_arguments)]
pub fn price_cev_european_with_mode<T: Real>(
    params: &AnalyticCevParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
    mode: CevBetaAboveOneMode,
) -> T {
    assert!(
        spot.val() > 0.0 && strike.val() > 0.0 && expiry.val() >= 0.0 && params.alpha.val() >= 0.0,
        "CEV requires positive spot/strike and nonnegative expiry/alpha"
    );
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let fwd = spot * df_q / df_r;
    if expiry.val() == 0.0 || params.alpha.val() == 0.0 {
        return df_r
            * if is_call {
                (fwd - strike).max_val(T::zero())
            } else {
                (strike - fwd).max_val(T::zero())
            };
    }

    // Exact Itô time-changed variance clock for F_t = S_t e^{(r - q)(T - t)}:
    // dF_t = alpha * e^{(r - q)(1 - beta)(T - t)} F_t^beta dW_t
    // => v_eff = \int_0^T alpha^2 e^{2(r - q)(1 - beta) u} du
    let one_m_beta = T::one() - params.beta;
    let carry = rate - div;
    let v_eff = params.alpha
        * params.alpha
        * expiry
        * decay_integral_ratio(-carry * one_m_beta * expiry * 2.0);

    df_r * price_cev_undiscounted_core(params, fwd, strike, v_eff, expiry, is_call, mode)
}

fn price_cev_undiscounted_core<T: Real>(
    params: &AnalyticCevParams<T>,
    fwd: T,
    strike: T,
    v_eff: T,
    expiry: T,
    is_call: bool,
    mode: CevBetaAboveOneMode,
) -> T {
    if expiry.val() <= 0.0 || v_eff.val() <= 0.0 {
        return if is_call {
            (fwd - strike).max_val(T::zero())
        } else {
            (strike - fwd).max_val(T::zero())
        };
    }
    let one_m_beta = T::one() - params.beta;

    // Smooth analytic continuation across the beta -> 1 Black-Scholes-Merton limit:
    // Hagan-Woodward (1999) CEV implied volatility is exact to O((1 - beta)^4),
    // giving < 1e-10 error at |1 - beta| = 1e-4 and exact value/gradient/Hessian at beta = 1.
    if one_m_beta.val().abs() < 1e-4 {
        let log_fk = (fwd / strike).ln();
        let f_av = (fwd * strike).sqrt();
        let f_av_eps = (f_av.ln() * one_m_beta).exp();
        let eps2 = one_m_beta * one_m_beta;
        let denom = T::one()
            + eps2 * log_fk * log_fk / 24.0
            + eps2 * eps2 * log_fk * log_fk * log_fk * log_fk / 1920.0;
        let v_scaled = v_eff / (f_av_eps * f_av_eps);
        let numer = T::one() + eps2 * v_scaled / 24.0;
        let total_std = v_scaled.sqrt() * numer / denom;
        let bsm_vol = total_std / expiry.sqrt();
        return ql_vol::black76_undiscounted(fwd, strike, bsm_vol, expiry, is_call);
    }

    let denom = v_eff * one_m_beta * one_m_beta;
    let y0 = (fwd.ln() * (one_m_beta * 2.0)).exp() / denom;
    let yk = (strike.ln() * (one_m_beta * 2.0)).exp() / denom;
    let delta = (T::one() - params.beta * 2.0) / one_m_beta;

    if one_m_beta.val() > 0.0 {
        // beta < 1 (delta < 2): absorbing boundary at 0, true martingale (E[F_T] = F_0)
        let df_hi = T::from_f64(4.0) - delta;
        let df_lo = T::from_f64(2.0) - delta;
        if is_call {
            fwd * nc_chi2_sf(df_hi, y0, yk) - strike * nc_chi2_cdf(df_lo, yk, y0)
        } else {
            strike * nc_chi2_sf(df_lo, yk, y0) - fwd * nc_chi2_cdf(df_hi, y0, yk)
        }
    } else {
        // beta > 1 (delta > 2)
        let df_lo = delta - T::from_f64(2.0);
        let df_hi = delta;
        if is_call {
            match mode {
                CevBetaAboveOneMode::MartingaleSchroder => {
                    fwd * nc_chi2_sf(df_lo, yk, y0) - strike * nc_chi2_cdf(df_hi, y0, yk)
                }
                CevBetaAboveOneMode::QuantLibSupermartingale => {
                    let g = reg_gamma_p(delta * 0.5 - T::one(), y0 * 0.5);
                    fwd * (g - nc_chi2_cdf(df_lo, yk, y0)) - strike * nc_chi2_cdf(df_hi, y0, yk)
                }
            }
        } else {
            strike * nc_chi2_sf(df_hi, y0, yk) - fwd * nc_chi2_cdf(df_lo, yk, y0)
        }
    }
}

// =============================================================================
// 2. Duan (1995) Risk-Neutral GJR-GARCH(1,1) Analytic & Monte Carlo Engines
// =============================================================================

/// Parameters for Duan (1995) / Glosten–Jagannathan–Runkle (1993) GJR-GARCH(1,1)
/// option pricing (`QuantLib::GJRGARCHModel` / `AnalyticGJRGARCHEngine`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GjrGarchParams<T: Real = f64> {
    /// Daily variance intercept `\omega > 0`.
    pub omega: T,
    /// Symmetric ARCH innovation weight `\alpha >= 0`.
    pub alpha: T,
    /// Autoregressive GARCH persistence weight `\beta >= 0`.
    pub beta: T,
    /// Asymmetric negative-return leverage weight `\gamma` (`\beta + \gamma >= 0`).
    pub gamma: T,
    /// Unit market price of risk `\lambda`.
    pub lambda: T,
    /// Continuously compounded risk-free rate `r`.
    pub r: T,
    /// Continuously compounded dividend yield `q`.
    pub q: T,
    /// Initial daily conditional variance `v_0 = h_1 > 0`.
    pub v0: T,
    /// Trading/calendar days per year (QuantLib default: `365.0`).
    pub days_per_year: f64,
}

impl<T: Real> GjrGarchParams<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(omega: T, alpha: T, beta: T, gamma: T, lambda: T, r: T, q: T, v0: T) -> Self {
        Self {
            omega,
            alpha,
            beta,
            gamma,
            lambda,
            r,
            q,
            v0,
            days_per_year: 365.0,
        }
    }

    pub fn with_days_per_year(mut self, days_per_year: f64) -> Self {
        self.days_per_year = days_per_year;
        self
    }

    /// Risk-neutral daily persistence `m_1 = \beta + (\alpha + \gamma N(\lambda))(1 + \lambda^2) + \gamma \lambda n(\lambda)`.
    pub fn persistence_m1(&self) -> T {
        let n_cdf = self.lambda.norm_cdf();
        let n_pdf = self.lambda.norm_pdf();
        self.beta
            + (self.alpha + self.gamma * n_cdf) * (T::one() + self.lambda * self.lambda)
            + self.gamma * self.lambda * n_pdf
    }

    /// Unconditional risk-neutral daily variance `\omega / (1 - m_1)`.
    pub fn stationary_variance(&self) -> T {
        self.omega / (T::one() - self.persistence_m1())
    }
}

/// Safe geometric sum `\sum_{j=0}^{k-1} m^j = (1 - m^k) / (1 - m)` avoiding `0/0` near `m = 1`.
#[inline]
fn geom_sum<T: Real>(m: T, m_pow_k: T, k: usize) -> T {
    if k == 0 {
        return T::zero();
    }
    if (T::one() - m).val().abs() < 1e-6 {
        let mut s = T::zero();
        let mut p = T::one();
        for _ in 0..k {
            s += p;
            p *= m;
        }
        s
    } else {
        (T::one() - m_pow_k) / (T::one() - m)
    }
}

/// Safe divided difference `(a^k - b^k) / (a - b)` avoiding `0/0` when `a ~ b`.
#[inline]
fn pow_div_diff<T: Real>(a: T, b: T, a_pow_k: T, b_pow_k: T, k: usize) -> T {
    if k == 0 {
        return T::zero();
    }
    if (a - b).val().abs() < 1e-6 {
        let mut s = T::zero();
        let mut pa = T::one();
        for j in 0..k {
            let mut pb = T::one();
            for _ in 0..(k - 1 - j) {
                pb *= b;
            }
            s += pa * pb;
            pa *= a;
        }
        s
    } else {
        (a_pow_k - b_pow_k) / (a - b)
    }
}

/// Analytical four-moment Edgeworth European option approximation under GJR-GARCH(1,1),
/// matching `QuantLib::AnalyticGJRGARCHEngine` (Yee Man Chan 2008 / Duan et al. 1999)
/// while reducing the inner loop from `O(T^3)` to exact `O(T^2)` via geometric prefix sums.
pub fn price_gjr_garch_analytic<T: Real>(
    params: &GjrGarchParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    is_call: bool,
) -> T {
    assert!(
        spot.val() > 0.0 && strike.val() > 0.0 && expiry >= 0.0 && params.days_per_year > 0.0,
        "GJR-GARCH requires positive spot, strike, days_per_year, and nonnegative expiry"
    );
    let n_days = (params.days_per_year * expiry).round() as usize;
    let df_r = (-params.r * T::from_f64(expiry)).exp();
    let df_q = (-params.q * T::from_f64(expiry)).exp();
    if n_days == 0 || expiry == 0.0 {
        return if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
    }

    let t_f = T::from_f64(n_days as f64);
    let r_daily = (params.r - params.q) * T::from_f64(expiry) / t_f;
    let h1 = params.v0;
    let b0 = params.omega;
    let b2 = params.alpha;
    let b1 = params.beta;
    let b3 = params.gamma;
    let la = params.lambda;

    let n_cdf = la.norm_cdf();
    let n_pdf = la.norm_pdf();
    let la2 = la * la;
    let la3 = la2 * la;
    let la4 = la2 * la2;
    let la5 = la4 * la;
    let la6 = la3 * la3;

    let m1 = b1 + (b2 + b3 * n_cdf) * (T::one() + la2) + b3 * la * n_pdf;
    let e_z4_neg = la4 * n_cdf + la3 * n_pdf + la2 * n_cdf * 6.0 + la * n_pdf * 5.0 + n_cdf * 3.0;
    let m2 = b1 * b1
        + b2 * b2 * (la4 + la2 * 6.0 + T::from_f64(3.0))
        + (b3 * b3 + b2 * b3 * 2.0) * e_z4_neg
        + b1 * b2 * (T::one() + la2) * 2.0
        + b3 * b1 * (la2 * n_cdf + la * n_pdf + n_cdf) * 2.0;
    let m3 = b1 * b1 * b1
        + (b3 * b3 * b1 * 3.0 + b1 * b2 * b3 * 6.0) * e_z4_neg
        + b2 * b2 * b2 * (T::from_f64(15.0) + la6 + la4 * 15.0 + la2 * 45.0)
        + (b3 * b3 * b3 + b2 * b2 * b3 * 3.0 + b3 * b3 * b2 * 3.0)
            * (la5 * n_pdf
                + la3 * n_pdf * 14.0
                + la * n_pdf * 33.0
                + n_cdf * 15.0
                + la4 * n_cdf * 15.0
                + la2 * n_cdf * 45.0
                + la6 * n_cdf)
        + b1 * b1 * b2 * (T::one() + la2) * 3.0
        + b1 * b1 * b3 * (la * n_pdf + n_cdf + la2 * n_cdf) * 3.0
        + b1 * b2 * b2 * (T::from_f64(3.0) + la4 + la2 * 6.0) * 3.0;

    let v1 = -b2 * la * 2.0 - b3 * (n_pdf + la * n_cdf) * 2.0;
    let v2 = -b2 * b2 * (la * 3.0 + la3) * 4.0
        - (b3 * b3 * 4.0 + b2 * b3 * 8.0)
            * (la2 * n_pdf + n_pdf * 2.0 + la3 * n_cdf + la * n_cdf * 3.0)
        - b1 * b2 * la * 4.0
        - b3 * b1 * (n_pdf + la * n_cdf) * 4.0;
    let z1 = b1 + b2 * (T::from_f64(3.0) + la2) + b3 * (la * n_pdf + n_cdf * 3.0 + la2 * n_cdf);
    let x1 = -b2 * la * 6.0 - b3 * (n_pdf * 4.0 + la * n_cdf * 3.0) * 2.0;

    let mut m1ai = vec![T::one(); n_days + 1];
    let mut m2ai = vec![T::one(); n_days + 1];
    // Exact division-free polynomial conditional moment coefficients over lag L = 0..=n_days:
    //   E[h_{t+L}   | h_t = H] = c10[L] + c11[L]*H
    //   E[h_{t+L}^2 | h_t = H] = c20[L] + c21[L]*H + c22[L]*H^2
    //   E[h_{t+L}^3 | h_t = H] = c30[L] + c31[L]*H + c32[L]*H^2 + c33[L]*H^3
    // Avoids 0/0 singularities when m1 == m2 (e.g. BSM limit alpha = gamma = 0) or m1 == 1 (IGARCH).
    let mut c10 = vec![T::zero(); n_days + 1];
    let mut c11 = vec![T::one(); n_days + 1];
    let mut c20 = vec![T::zero(); n_days + 1];
    let mut c21 = vec![T::zero(); n_days + 1];
    let mut c22 = vec![T::one(); n_days + 1];
    let mut c30 = vec![T::zero(); n_days + 1];
    let mut c31 = vec![T::zero(); n_days + 1];
    let mut c32 = vec![T::zero(); n_days + 1];
    let mut c33 = vec![T::one(); n_days + 1];
    // Prefix sums `pref_m1[len] = \sum_{k=0}^{len-1} m1^k` and `pref_g1[len] = \sum_{k=0}^{len-1} (1 - m1^{k+1})/(1 - m1)`
    let mut pref_m1 = vec![T::zero(); n_days + 1];
    let mut pref_m1_shift = vec![T::zero(); n_days + 1];
    let mut pref_g1 = vec![T::zero(); n_days + 1];
    let b0_2 = b0 * b0;
    let b0_3 = b0_2 * b0;
    for idx in 1..=n_days {
        let p = idx - 1;
        m1ai[idx] = m1ai[p] * m1;
        m2ai[idx] = m2ai[p] * m2;
        c10[idx] = b0 + m1 * c10[p];
        c11[idx] = m1ai[idx];
        c20[idx] = b0_2 + b0 * m1 * c10[p] * 2.0 + m2 * c20[p];
        c21[idx] = b0 * m1 * c11[p] * 2.0 + m2 * c21[p];
        c22[idx] = m2ai[idx];
        c30[idx] = b0_3 + b0_2 * m1 * c10[p] * 3.0 + b0 * m2 * c20[p] * 3.0 + m3 * c30[p];
        c31[idx] = b0_2 * m1 * c11[p] * 3.0 + b0 * m2 * c21[p] * 3.0 + m3 * c31[p];
        c32[idx] = b0 * m2 * c22[p] * 3.0 + m3 * c32[p];
        c33[idx] = c33[p] * m3;
        pref_m1[idx] = pref_m1[p] + m1ai[p];
        pref_m1_shift[idx] = pref_m1_shift[p] + m1ai[idx];
        pref_g1[idx] = pref_g1[p] + geom_sum(m1, m1ai[idx], idx);
    }

    let mut s_eh = T::zero();
    let mut s_eh2 = T::zero();
    let mut s_eh3 = T::zero();
    let mut s_ehh = T::zero();
    let mut s_eh1_2eh = T::zero();
    let mut s_ehh2 = T::zero();
    let mut s_eh2h = T::zero();
    let mut s_eh1_2eh2 = T::zero();
    let mut s_eh3_2eh = T::zero();
    let mut s_ehe2h = T::zero();
    let mut s_eh3_2e3h = T::zero();
    let mut s_ehhh = T::zero();
    let mut s_eh1_2ehh = T::zero();
    let mut s_ehh1_2eh = T::zero();
    let mut s_eh1_2eh1_2eh = T::zero();

    let h1_2 = h1 * h1;
    let h1_3 = h1_2 * h1;
    for i in 0..n_days {
        let eh = c10[i] + c11[i] * h1;
        let eh2 = c20[i] + c21[i] * h1 + c22[i] * h1_2;
        let eh3 = c30[i] + c31[i] * h1 + c32[i] * h1_2 + c33[i] * h1_3;

        let sqrt_eh = eh.sqrt();
        let eh3_2 = eh2 / sqrt_eh * 0.375 + sqrt_eh * eh * 0.625;
        let eh5_2 = sqrt_eh * eh2 * 1.875 - sqrt_eh * eh * eh * 0.875;

        s_eh += eh;
        s_eh2 += eh2;
        s_eh3 += eh3;

        for j in 0..(n_days.saturating_sub(i + 1)) {
            let jp1 = j + 1;
            let d12_jp1 = pow_div_diff(m1, m2, m1ai[jp1], m2ai[jp1], jp1);

            let ehh = c10[jp1] * eh + c11[jp1] * eh2;
            let ehh2 = c20[jp1] * eh + c21[jp1] * eh2 + c22[jp1] * eh3;
            let eh2h = c10[jp1] * eh2 + c11[jp1] * eh3;
            let eh1_2eh = v1 * m1ai[j] * eh3_2;
            let eh1_2eh2 = b0 * v1 * d12_jp1 * eh3_2 * 2.0 + v2 * m2ai[j] * eh5_2;

            let ijp1 = i + j + 1;
            let ehij = c10[ijp1] + c11[ijp1] * h1;
            let sqrt_ehij = ehij.sqrt();
            let ehh3_2 =
                ehh2 / sqrt_ehij * 0.375 + sqrt_ehij * ehh * 0.75 - sqrt_ehij * ehij * eh * 0.125;
            let eh3_2eh = v1 * m1ai[j] * eh5_2;
            let eh3_2e3h = x1 * m1ai[j] * eh5_2;
            let eh1_2eh3_2 = eh1_2eh2 / sqrt_ehij * 0.375 + sqrt_ehij * eh1_2eh * 0.75;

            s_ehh += ehh;
            s_eh1_2eh += eh1_2eh;
            s_ehh2 += ehh2;
            s_eh2h += eh2h;
            s_eh1_2eh2 += eh1_2eh2;
            s_eh3_2eh += eh3_2eh;
            s_ehe2h += c10[jp1] * eh + z1 * m1ai[j] * eh2;
            s_eh3_2e3h += eh3_2e3h;

            let k_len = n_days.saturating_sub(i + j + 2);
            if k_len > 0 {
                let sum_g1_kp1 = pref_g1[k_len];
                let sum_m1_kp1 = pref_m1_shift[k_len];
                let sum_m1_k = pref_m1[k_len];

                s_ehhh += b0 * ehh * sum_g1_kp1 + ehh2 * sum_m1_kp1;
                s_eh1_2ehh += b0 * eh1_2eh * sum_g1_kp1 + eh1_2eh2 * sum_m1_kp1;
                s_ehh1_2eh += v1 * ehh3_2 * sum_m1_k;
                s_eh1_2eh1_2eh += v1 * eh1_2eh3_2 * sum_m1_k;
            }
        }
    }

    let tr = t_f * r_daily;
    let tr2 = tr * tr;
    let tr3 = tr2 * tr;
    let tr4 = tr2 * tr2;

    let ex = tr - s_eh * 0.5;
    let sd1 = s_ehh * 2.0 + s_eh2;
    let sd2 = s_eh;
    let sd3 = s_eh1_2eh;
    let quad_s = sd1 * 0.25 + sd2 - sd3;
    let ex2 = tr2 - tr * s_eh + quad_s;

    let st1 = s_ehhh * 6.0 + s_ehh2 * 3.0 + s_eh2h * 3.0 + s_eh3;
    let st2 = s_eh1_2eh * 3.0;
    let st3 = s_ehh1_2eh * 2.0 + s_eh1_2ehh * 2.0 + s_eh3_2eh * 2.0 + s_eh1_2eh2;
    let st4 = s_ehe2h + s_ehh + s_eh2 + s_eh1_2eh1_2eh * 2.0;
    let ex3 =
        tr3 - tr2 * s_eh * 1.5 + tr * quad_s * 3.0 + (st2 - st1 * 0.125 + st3 * 0.75 - st4 * 1.5);

    let sq2 = s_ehe2h * 6.0 + s_eh1_2eh1_2eh * 12.0 + s_eh2 * 3.0;
    let sq4 = s_ehhh * 2.0 + s_ehh2 * 2.0;
    let sq5 = s_ehh1_2eh * 3.0 + s_eh1_2ehh * 3.0 + s_eh3_2eh * 3.0 + s_eh1_2eh2 * 3.0 + s_eh3_2e3h;
    let ex4 = tr4 - tr3 * s_eh * 2.0
        + tr2 * quad_s * 6.0
        + tr * (st2 * 4.0 - st1 * 0.5 + st3 * 3.0 - st4 * 6.0)
        + (sq2 + sq4 * 1.5 - sq5 * 2.0);

    let var = (ex2 - ex * ex).max_val(T::from_f64(1e-16));
    let stdev = var.sqrt();
    let mu3 = ex3 - var * ex * 3.0 - ex * ex * ex;
    let mu4 = ex4 + ex * ex * ex2 * 6.0 - ex * ex * ex * ex * 3.0 - ex * ex3 * 4.0;
    let k3 = mu3 / (var * stdev);
    let k4 = mu4 / (var * var);

    let del = (ex - tr + var * 0.5) / stdev;
    let d = ((spot / strike).ln() + tr + var * 0.5) / stdev;
    let d_star = d + del;
    let pdf_d_star = d_star.norm_pdf();
    let cdf_d_star = d_star.norm_cdf();

    let s_adj = spot * df_q * (del * stdev).exp();
    let c_bs = s_adj * cdf_d_star - strike * df_r * (d_star - stdev).norm_cdf();
    let a3 = s_adj * stdev * ((stdev * 2.0 - d_star) * pdf_d_star + var * cdf_d_star) / 6.0;
    let a4 = s_adj
        * stdev
        * ((d_star * d_star - T::one() - stdev * (d_star - stdev) * 3.0) * pdf_d_star
            - var * stdev * cdf_d_star)
        / 24.0;
    let call_app = c_bs + k3 * a3 + (k4 - T::from_f64(3.0)) * a4;

    if is_call {
        call_app
    } else {
        call_app + strike * df_r - spot * df_q
    }
}

/// Seeded antithetic Monte Carlo European option pricer under Duan (1995) risk-neutral
/// GJR-GARCH(1,1) dynamics:
/// `\ln(S_{t+1}/S_t) = (r_d - q_d) - 0.5 h_{t+1} + \sqrt{h_{t+1}} \xi_{t+1}`,
/// `h_{t+2} = \omega + [\beta + (\alpha + \gamma \mathbf{1}_{\xi_{t+1} < \lambda})(\xi_{t+1} - \lambda)^2] h_{t+1}`.
pub fn simulate_gjr_garch_european<T: Real>(
    params: &GjrGarchParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    n_paths: usize,
    seed: u64,
    is_call: bool,
) -> T {
    assert!(
        spot.val() > 0.0 && strike.val() > 0.0 && expiry >= 0.0 && n_paths >= 2,
        "GJR-GARCH MC requires positive spot/strike, nonnegative expiry, and n_paths >= 2"
    );
    let n_days = (params.days_per_year * expiry).round() as usize;
    let df_r = (-params.r * T::from_f64(expiry)).exp();
    if n_days == 0 || expiry == 0.0 {
        return if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
    }

    let r_daily = (params.r - params.q) * T::from_f64(expiry / (n_days as f64));
    let mut sum_payoff = T::zero();
    for path in 0..n_paths {
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let pair_idx = (path / 2) as u64;
        let mut log_ret = T::zero();
        let mut h = params.v0;
        for step in 0..n_days {
            let z = slv_particle_shock(seed, step as u64, pair_idx, 0) * sign;
            let z_t = T::from_f64(z);
            let h_pos = h.max_val(T::zero());
            log_ret += r_daily - h_pos * 0.5 + h_pos.sqrt() * z_t;
            let eps_phys = z_t - params.lambda;
            let ind = if eps_phys.val() < 0.0 {
                T::one()
            } else {
                T::zero()
            };
            h = params.omega
                + (params.beta + (params.alpha + params.gamma * ind) * eps_phys * eps_phys) * h_pos;
        }
        let s_t = spot * log_ret.exp();
        sum_payoff += if is_call {
            (s_t - strike).max_val(T::zero())
        } else {
            (strike - s_t).max_val(T::zero())
        };
    }
    df_r * (sum_payoff / T::from_f64(n_paths as f64))
}

// =============================================================================
// 3. Grzelak (2016) Collocated Local Volatility (`NormalClvMapping`, `SquareRootClvMapping`)
// =============================================================================

/// Spatial interpolation scheme across collocation nodes `(x_j, s_j)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ClvSpatialInterp {
    /// Berrut–Trefethen (2004) barycentric Lagrange polynomial (`QuantLib::LagrangeInterpolation`).
    #[default]
    Lagrange,
    /// Fritsch–Carlson shape-preserving monotonic cubic Hermite spline with linear tail continuation.
    MonotoneCubic,
}

#[derive(Clone, Debug)]
enum SpatialCollocator {
    Lagrange {
        x: Vec<f64>,
        y: Vec<f64>,
        weights: Vec<f64>,
    },
    MonotoneSpline {
        spline: MonotoneCubicInterpolator<f64>,
    },
}

impl SpatialCollocator {
    fn new(x: Vec<f64>, y: Vec<f64>, kind: ClvSpatialInterp) -> Self {
        assert!(
            x.len() >= 2 && x.len() == y.len(),
            "CLV collocation requires at least 2 aligned points"
        );
        match kind {
            ClvSpatialInterp::Lagrange => {
                let n = x.len();
                let scale = 4.0 / (x[n - 1] - x[0]).abs().max(1e-12);
                let mut weights = vec![1.0; n];
                for i in 0..n {
                    let mut prod = 1.0;
                    for j in 0..n {
                        if i != j {
                            prod *= scale * (x[i] - x[j]);
                        }
                    }
                    weights[i] = 1.0 / prod;
                }
                Self::Lagrange { x, y, weights }
            }
            ClvSpatialInterp::MonotoneCubic => Self::MonotoneSpline {
                spline: MonotoneCubicInterpolator::new(x, y),
            },
        }
    }

    fn eval(&self, z: f64) -> f64 {
        match self {
            Self::Lagrange { x, y, weights } => eval_barycentric_lagrange(x, y, weights, z),
            Self::MonotoneSpline { spline } => {
                let n = spline.x.len();
                if z < spline.x[0] {
                    spline.y[0] + spline.slopes[0] * (z - spline.x[0])
                } else if z > spline.x[n - 1] {
                    spline.y[n - 1] + spline.slopes[n - 1] * (z - spline.x[n - 1])
                } else {
                    spline.eval(z)
                }
            }
        }
    }
}

fn eval_barycentric_lagrange(x: &[f64], y: &[f64], weights: &[f64], z: f64) -> f64 {
    for (i, &xi) in x.iter().enumerate() {
        if (z - xi).abs() <= 16.0 * f64::EPSILON * (1.0 + z.abs()) {
            return y[i];
        }
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..x.len() {
        let alpha = weights[i] / (z - x[i]);
        num += alpha * y[i];
        den += alpha;
    }
    num / den
}

/// Target market marginal distribution at a single maturity `T_k` for CLV collocation.
#[derive(Clone)]
pub struct ClvMarginalSlice {
    pub maturity: f64,
    pub forward: f64,
    cdf_fn: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    inv_cdf_fn: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
}

impl std::fmt::Debug for ClvMarginalSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClvMarginalSlice")
            .field("maturity", &self.maturity)
            .field("forward", &self.forward)
            .finish()
    }
}

impl ClvMarginalSlice {
    /// Exact lognormal Black–Scholes marginal at `maturity`.
    pub fn from_black_vol(maturity: f64, spot: f64, rate: f64, div: f64, vol: f64) -> Self {
        assert!(maturity > 0.0 && spot > 0.0 && vol > 0.0);
        let forward = spot * ((rate - div) * maturity).exp();
        let std_t = vol * maturity.sqrt();
        let cdf_fn = move |k: f64| -> f64 {
            if k <= 0.0 {
                return 0.0;
            }
            let d2 = ((forward / k).ln() - 0.5 * std_t * std_t) / std_t;
            (-d2).norm_cdf()
        };
        let inv_cdf_fn = move |q: f64| -> f64 {
            let q_clamped = q.clamp(1e-15, 1.0 - 1e-15);
            let z = inv_norm_cdf_f64(q_clamped);
            forward * (-0.5 * std_t * std_t + std_t * z).exp()
        };
        Self {
            maturity,
            forward,
            cdf_fn: Arc::new(cdf_fn),
            inv_cdf_fn: Arc::new(inv_cdf_fn),
        }
    }

    /// Market smile marginal from a strike-dependent implied Black volatility `vol_fn(K)`,
    /// using the Breeden–Litzenberger digital relation (`QuantLib::GBSMRNDCalculator`).
    pub fn from_smile_vol_fn<F>(maturity: f64, spot: f64, rate: f64, div: f64, vol_fn: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        assert!(maturity > 0.0 && spot > 0.0);
        let forward = spot * ((rate - div) * maturity).exp();
        let vol_arc = Arc::new(vol_fn);
        let vol_for_cdf = Arc::clone(&vol_arc);
        let cdf_impl = move |k: f64| -> f64 {
            if k <= 0.0 {
                return 0.0;
            }
            let dk = (1e-3 * k).max(1e-7);
            let v_mid = vol_for_cdf(k).max(1e-8);
            let v_up = vol_for_cdf(k + dk).max(1e-8);
            let v_dn = vol_for_cdf((k - dk).max(1e-12)).max(1e-8);
            let dvol_dk = (v_up - v_dn) / (2.0 * dk);
            let std_dev = v_mid * maturity.sqrt();
            let d1 = ((forward / k).ln() + 0.5 * std_dev * std_dev) / std_dev;
            let d2 = d1 - std_dev;
            let vega_undisc = forward * d1.norm_pdf() * maturity.sqrt();
            let raw = if forward <= k {
                1.0 - d2.norm_cdf() + vega_undisc * dvol_dk
            } else {
                (-d2).norm_cdf() + vega_undisc * dvol_dk
            };
            raw.clamp(0.0, 1.0)
        };
        let cdf_arc: Arc<dyn Fn(f64) -> f64 + Send + Sync> = Arc::new(cdf_impl);
        let cdf_for_inv = Arc::clone(&cdf_arc);
        let atm_std = (vol_arc(forward).max(1e-4) * maturity.sqrt()).max(1e-4);
        let inv_cdf_impl = move |q: f64| -> f64 {
            let q_c = q.clamp(1e-14, 1.0 - 1e-14);
            let z = inv_norm_cdf_f64(q_c);
            let guess = forward * (atm_std * z).exp();
            let mut lo = guess;
            while guess / lo < 65_535.0 && cdf_for_inv(lo) > q_c {
                lo *= 0.5;
            }
            let mut hi = guess;
            while hi / guess < 65_535.0 && cdf_for_inv(hi) < q_c {
                hi *= 2.0;
            }
            brent_solve(|k| cdf_for_inv(k) - q_c, lo, hi, 1e-11, 200).unwrap_or(guess)
        };
        Self {
            maturity,
            forward,
            cdf_fn: cdf_arc,
            inv_cdf_fn: Arc::new(inv_cdf_impl),
        }
    }

    /// Exact Heston risk-neutral marginal via direct analytical COS cumulative
    /// distribution function & Brent inversion (`QuantLib::HestonRNDCalculator`).
    pub fn from_heston(
        maturity: f64,
        spot: f64,
        rate: f64,
        div: f64,
        params: HestonParams<f64>,
    ) -> Self {
        assert!(maturity > 0.0 && spot > 0.0);
        let forward = spot * ((rate - div) * maturity).exp();
        let ptd =
            crate::PiecewiseTimeDependentHestonModel::from_constant(&params, vec![0.0, maturity]);
        let (c1, c2) = ptd.log_return_cumulants_c1_c2(rate, div, maturity);
        let w = 14.0 * (c2.max(1e-12) + 0.5 * c2.abs()).sqrt();
        let a = c1 - w;
        let b = c1 + w;
        let width = b - a;
        let n_terms = 256usize;
        let phis: Vec<crate::Complex<f64>> = (0..n_terms)
            .map(|n| {
                let om = (n as f64) * std::f64::consts::PI / width;
                params.char_func_unit_spot(crate::Complex::from_real(om), rate, div, maturity)
            })
            .collect();

        let cdf_impl = move |k: f64| -> f64 {
            if k <= 0.0 {
                return 0.0;
            }
            let y_max = (k / spot).ln();
            if y_max <= a {
                return 0.0;
            }
            if y_max >= b {
                return 1.0;
            }
            let span = y_max - a;
            let mut sum = 0.0;
            for (n, &ph_n) in phis.iter().enumerate() {
                let om = (n as f64) * std::f64::consts::PI / width;
                let psi = if n == 0 { span } else { (om * span).sin() / om };
                let vk = 2.0 / width * psi;
                let phase = crate::Complex::new(0.0, -om * a).exp();
                let term = (ph_n * phase).re * vk;
                sum += if n == 0 { 0.5 * term } else { term };
            }
            sum.clamp(0.0, 1.0)
        };
        let cdf_arc: Arc<dyn Fn(f64) -> f64 + Send + Sync> = Arc::new(cdf_impl);
        let cdf_for_inv = Arc::clone(&cdf_arc);
        let atm_std = (params.v0.max(params.theta).max(1e-4).sqrt() * maturity.sqrt()).max(1e-4);
        let inv_cdf_impl = move |q: f64| -> f64 {
            let q_c = q.clamp(1e-13, 1.0 - 1e-13);
            let z = inv_norm_cdf_f64(q_c);
            let guess = forward * (atm_std * z).exp();
            let mut lo = guess * 0.8;
            while guess / lo < 65_535.0 && cdf_for_inv(lo) > q_c {
                lo *= 0.5;
            }
            let mut hi = guess * 1.25;
            while hi / guess < 65_535.0 && cdf_for_inv(hi) < q_c {
                hi *= 2.0;
            }
            brent_solve(|k| cdf_for_inv(k) - q_c, lo, hi, 1e-12, 200).unwrap_or(guess)
        };
        Self {
            maturity,
            forward,
            cdf_fn: cdf_arc,
            inv_cdf_fn: Arc::new(inv_cdf_impl),
        }
    }

    pub fn from_inv_cdf_fn<C, Q>(maturity: f64, forward: f64, cdf_fn: C, inv_cdf_fn: Q) -> Self
    where
        C: Fn(f64) -> f64 + Send + Sync + 'static,
        Q: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        Self {
            maturity,
            forward,
            cdf_fn: Arc::new(cdf_fn),
            inv_cdf_fn: Arc::new(inv_cdf_fn),
        }
    }

    pub fn cdf(&self, strike: f64) -> f64 {
        (self.cdf_fn)(strike)
    }

    pub fn inv_cdf(&self, q: f64) -> f64 {
        (self.inv_cdf_fn)(q)
    }
}

/// Ornstein–Uhlenbeck kernel `dX_t = speed * (level - X_t) dt + sigma dW_t`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OuKernelParams {
    pub speed: f64,
    pub level: f64,
    pub sigma: f64,
    pub x0: f64,
}

impl OuKernelParams {
    pub fn new(speed: f64, sigma: f64, x0: f64, level: f64) -> Self {
        Self {
            speed,
            level,
            sigma,
            x0,
        }
    }

    pub fn expectation(&self, t: f64) -> f64 {
        self.level + (self.x0 - self.level) * (-self.speed * t).exp()
    }

    pub fn variance(&self, t: f64) -> f64 {
        self.sigma * self.sigma * t * decay_integral_ratio(2.0 * self.speed * t)
    }

    pub fn std_deviation(&self, t: f64) -> f64 {
        self.variance(t).max(0.0).sqrt()
    }
}

/// Sorted probabilist Gauss–Hermite nodes `z_0 < z_1 < ... < z_{n-1}` (`\sqrt{2} x_i^{GH}`)
/// via Golub–Welsch symmetric tridiagonal eigendecomposition.
fn probabilist_gauss_hermite_nodes_and_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1);
    if n == 1 {
        return (vec![0.0], vec![1.0]);
    }
    let mut j_mat = DMatrix::<f64>::zeros(n, n);
    for k in 1..n {
        let off = (k as f64).sqrt();
        j_mat[(k - 1, k)] = off;
        j_mat[(k, k - 1)] = off;
    }
    let eig = SymmetricEigen::new(j_mat);
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|col| {
            let v0 = eig.eigenvectors[(0, col)];
            (eig.eigenvalues[col], v0 * v0)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

/// Grzelak (2016) Normal Collocated Local Volatility mapping (`QuantLib::NormalCLVModel`).
#[derive(Clone, Debug)]
pub struct NormalClvMapping {
    pub ou: OuKernelParams,
    pub maturities: Vec<f64>,
    pub std_normal_nodes: Vec<f64>,
    pub gh_weights: Vec<f64>,
    pub sigma_scale: f64,
    /// `collocation_y[slice_idx][node_idx]`
    pub collocation_y: Vec<Vec<f64>>,
    bary_weights: Vec<f64>,
    interp_kind: ClvSpatialInterp,
}

impl NormalClvMapping {
    pub fn new(
        ou: OuKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        Self::with_tail_probs(ou, slices, lagrange_order, None, None, interp_kind)
    }

    pub fn with_tail_probs(
        ou: OuKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        assert!(
            !slices.is_empty(),
            "NormalClvMapping requires at least one maturity slice"
        );
        assert!(lagrange_order >= 2, "CLV requires lagrange_order >= 2");
        for w in slices.windows(2) {
            assert!(
                w[0].maturity < w[1].maturity,
                "CLV maturity slices must be strictly increasing"
            );
        }

        let (std_normal_nodes, gh_weights) =
            probabilist_gauss_hermite_nodes_and_weights(lagrange_order);
        let sigma_scale = if let Some(pmax) = p_max {
            *std_normal_nodes.last().unwrap() / inv_norm_cdf_f64(pmax)
        } else if let Some(pmin) = p_min {
            std_normal_nodes[0] / inv_norm_cdf_f64(pmin)
        } else {
            1.0
        };

        let mut maturities = Vec::with_capacity(slices.len());
        let mut collocation_y = Vec::with_capacity(slices.len());
        for slice in slices {
            maturities.push(slice.maturity);
            let y: Vec<f64> = std_normal_nodes
                .iter()
                .map(|&zi| slice.inv_cdf((zi / sigma_scale).norm_cdf()))
                .collect();
            collocation_y.push(y);
        }

        let scale = 4.0
            / (std_normal_nodes[lagrange_order - 1] - std_normal_nodes[0])
                .abs()
                .max(1e-12);
        let mut bary_weights = vec![1.0; lagrange_order];
        for i in 0..lagrange_order {
            let mut prod = 1.0;
            for j in 0..lagrange_order {
                if i != j {
                    prod *= scale * (std_normal_nodes[i] - std_normal_nodes[j]);
                }
            }
            bary_weights[i] = 1.0 / prod;
        }

        Self {
            ou,
            maturities,
            std_normal_nodes,
            gh_weights,
            sigma_scale,
            collocation_y,
            bary_weights,
            interp_kind,
        }
    }

    pub fn collocation_points_x(&self, t: f64) -> Vec<f64> {
        let mu = self.ou.expectation(t);
        let sd = self.ou.std_deviation(t);
        self.std_normal_nodes.iter().map(|&z| mu + sd * z).collect()
    }

    pub fn collocation_points_y(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_y[slice_idx]
    }

    fn interpolated_y_at(&self, t: f64) -> Vec<f64> {
        let m = self.maturities.len();
        if m == 1 {
            return self.collocation_y[0].clone();
        }
        let idx = if t <= self.maturities[0] {
            0
        } else if t >= self.maturities[m - 1] {
            m - 2
        } else {
            self.maturities
                .partition_point(|&tk| tk <= t)
                .saturating_sub(1)
                .min(m - 2)
        };
        let t0 = self.maturities[idx];
        let t1 = self.maturities[idx + 1];
        let w = (t - t0) / (t1 - t0);
        (0..self.std_normal_nodes.len())
            .map(|j| self.collocation_y[idx][j] * (1.0 - w) + self.collocation_y[idx + 1][j] * w)
            .collect()
    }

    /// Evaluate `S(t) = g(t, X_t)` for OU kernel value `x = X_t`.
    pub fn map(&self, t: f64, x: f64) -> f64 {
        let y = self.interpolated_y_at(t);
        let mu = self.ou.expectation(t);
        let sd = self.ou.std_deviation(t).max(1e-15);
        let r = self.sigma_scale * (x - mu) / sd;
        match self.interp_kind {
            ClvSpatialInterp::Lagrange => {
                eval_barycentric_lagrange(&self.std_normal_nodes, &y, &self.bary_weights, r)
            }
            ClvSpatialInterp::MonotoneCubic => SpatialCollocator::new(
                self.std_normal_nodes.clone(),
                y,
                ClvSpatialInterp::MonotoneCubic,
            )
            .eval(r),
        }
    }

    /// Price a European Call or Put at time `t` by exact Gaussian quadrature over `X_t`
    /// (split at the strike exercise boundary so the payoff kink is resolved cleanly).
    pub fn price_european(&self, t: f64, strike: f64, discount_factor: f64, is_call: bool) -> f64 {
        let mu = self.ou.expectation(t);
        let sd = self.ou.std_deviation(t);
        let (z_lo, z_hi) = match self.interp_kind {
            ClvSpatialInterp::Lagrange => (
                self.std_normal_nodes[0] / self.sigma_scale,
                *self.std_normal_nodes.last().unwrap() / self.sigma_scale,
            ),
            ClvSpatialInterp::MonotoneCubic => (-8.5, 8.5),
        };
        let s_lo = self.map(t, mu + sd * z_lo);
        let s_hi = self.map(t, mu + sd * z_hi);
        let z_star = if s_lo < strike && strike < s_hi {
            brent_solve(
                |z| self.map(t, mu + sd * z) - strike,
                z_lo,
                z_hi,
                1e-12,
                100,
            )
            .unwrap_or(0.5 * (z_lo + z_hi))
        } else if strike <= s_lo {
            z_lo
        } else {
            z_hi
        };
        let (a, b) = if is_call {
            (z_star, z_hi)
        } else {
            (z_lo, z_star)
        };
        if b <= a {
            return 0.0;
        }
        let rule = gauss_legendre(96);
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let mut expected = 0.0;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
            let z = mid + half * node;
            let s = self.map(t, mu + sd * z);
            let payoff = if is_call {
                (s - strike).max(0.0)
            } else {
                (strike - s).max(0.0)
            };
            expected += payoff * z.norm_pdf() * half * weight;
        }
        discount_factor * expected
    }
}

/// Square-root (CIR) kernel `dY_t = kappa * (theta - Y_t) dt + sigma \sqrt{Y_t} dW_t`
/// for `SquareRootClvMapping`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirKernelParams {
    pub kappa: f64,
    pub theta: f64,
    pub sigma: f64,
    pub x0: f64,
}

impl CirKernelParams {
    pub fn new(kappa: f64, theta: f64, sigma: f64, x0: f64) -> Self {
        Self {
            kappa,
            theta,
            sigma,
            x0,
        }
    }

    /// Degrees of freedom and non-centrality `(df, ncp)` of the normalized variable
    /// `X(t) = \frac{4 \kappa}{\sigma^2 (1 - e^{-\kappa t})} Y(t)` (`QuantLib::SquareRootCLVModel`).
    pub fn nc_chi2_params(&self, t: f64) -> (f64, f64) {
        let sig2 = self.sigma * self.sigma;
        let df = 4.0 * self.theta * self.kappa / sig2;
        let exp_kt = (-self.kappa * t).exp();
        let ncp = 4.0 * self.kappa * exp_kt / (sig2 * (1.0 - exp_kt)) * self.x0;
        (df, ncp)
    }

    /// Factor `c(t) = \frac{4 \kappa}{\sigma^2 (1 - e^{-\kappa t})}` mapping raw CIR state `Y_t` to `X_t`.
    pub fn state_to_chi2_scale(&self, t: f64) -> f64 {
        let sig2 = self.sigma * self.sigma;
        4.0 * self.kappa / (sig2 * (1.0 - (-self.kappa * t).exp()))
    }
}

/// Exact Gaussian quadrature nodes `x_0 < x_1 < ... < x_{n-1}` for the non-central
/// `\chi^2(df, ncp)` distribution (`QuantLib::GaussNonCentralChiSquaredPolynomial`),
/// computed without Hankel ill-conditioning via Wheeler's modified Chebyshev algorithm
/// on monic generalized Laguerre polynomials (`E[\pi_l(X)] = ncp^l`) + Golub–Welsch.
pub(crate) fn gauss_nc_chi2_nodes(n: usize, df: f64, ncp: f64) -> Vec<f64> {
    assert!(n >= 1 && df > 0.0 && ncp >= 0.0);
    if n == 1 {
        return vec![df + ncp];
    }
    let m = 2 * n;
    // Monic Laguerre polynomials pi_l(x) = (-2)^l l! L_l^{(df/2 - 1)}(x/2) satisfy:
    // x * pi_l(x) = pi_{l+1}(x) + b_l * pi_l(x) + c_l * pi_{l-1}(x)
    // with b_l = 4*l + df, c_l = 2*l*(2*l - 2 + df), and exact modified moments E[pi_l(X)] = ncp^l!
    let b = |l: usize| -> f64 { 4.0 * (l as f64) + df };
    let c = |l: usize| -> f64 {
        if l == 0 {
            0.0
        } else {
            2.0 * (l as f64) * (2.0 * (l as f64) - 2.0 + df)
        }
    };

    let mut sigma_prev = vec![0.0; m];
    // Scale modified moments by (1 / s)^l (scaling b_l -> b_l/s, c_l -> c_l/s^2)
    // so large non-centrality parameters never overflow intermediate recurrences.
    let s = ncp.max(df).max(1.0);
    let ratio = ncp / s;
    let mut sigma_curr: Vec<f64> = (0..m).map(|l| ratio.powi(l as i32)).collect();

    let mut alpha = vec![0.0; n];
    let mut beta = vec![0.0; n];
    alpha[0] = b(0) / s + sigma_curr[1] / sigma_curr[0];

    for k in 1..n {
        let mut sigma_next = vec![0.0; m];
        for l in k..(m - k) {
            let bl = b(l) / s;
            let cl = c(l) / (s * s);
            let left = if l > 0 { cl * sigma_curr[l - 1] } else { 0.0 };
            sigma_next[l] = sigma_curr[l + 1]
                - (alpha[k - 1] - bl) * sigma_curr[l]
                - beta[k - 1] * sigma_prev[l]
                + left;
        }
        beta[k] = (sigma_next[k] / sigma_curr[k - 1]).max(1e-30);
        alpha[k] = b(k) / s + sigma_next[k + 1] / sigma_next[k] - sigma_curr[k] / sigma_curr[k - 1];
        sigma_prev = sigma_curr;
        sigma_curr = sigma_next;
    }

    let mut j_mat = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        j_mat[(i, i)] = alpha[i] * s;
        if i > 0 {
            let off = beta[i].sqrt() * s;
            j_mat[(i - 1, i)] = off;
            j_mat[(i, i - 1)] = off;
        }
    }
    let eig = SymmetricEigen::new(j_mat);
    let mut nodes: Vec<f64> = eig.eigenvalues.iter().copied().collect();
    nodes.sort_by(|a, b| a.total_cmp(b));
    nodes
}

/// Grzelak (2016) Square-Root (CIR) Collocated Local Volatility mapping
/// (`QuantLib::SquareRootCLVModel`).
#[derive(Clone, Debug)]
pub struct SquareRootClvMapping {
    pub cir: CirKernelParams,
    pub maturities: Vec<f64>,
    pub collocation_x: Vec<Vec<f64>>,
    pub collocation_y: Vec<Vec<f64>>,
    collocators: Vec<SpatialCollocator>,
}

impl SquareRootClvMapping {
    pub fn new(
        cir: CirKernelParams,
        slices: &[ClvMarginalSlice],
        lagrange_order: usize,
        p_max: Option<f64>,
        p_min: Option<f64>,
        interp_kind: ClvSpatialInterp,
    ) -> Self {
        assert!(
            !slices.is_empty(),
            "SquareRootClvMapping requires at least one maturity slice"
        );
        assert!(lagrange_order >= 2, "CLV requires lagrange_order >= 2");
        for w in slices.windows(2) {
            assert!(
                w[0].maturity < w[1].maturity,
                "CLV maturity slices must be strictly increasing"
            );
        }

        let mut maturities = Vec::with_capacity(slices.len());
        let mut collocation_x = Vec::with_capacity(slices.len());
        let mut collocation_y = Vec::with_capacity(slices.len());
        let mut collocators = Vec::with_capacity(slices.len());

        for slice in slices {
            let t = slice.maturity;
            let (df, ncp) = cir.nc_chi2_params(t);
            let mut x = gauss_nc_chi2_nodes(lagrange_order, df, ncp);
            let x_front = x[0];
            let x_back = *x.last().unwrap();

            let x_min = x_front.max(p_min.map_or(0.0, |pm| nc_chi2_inv_cdf_f64(df, ncp, pm)));
            let x_max = x_back.min(p_max.map_or(f64::MAX, |pm| nc_chi2_inv_cdf_f64(df, ncp, pm)));
            if (x_back - x_front).abs() > 1e-14 && x_max > x_min {
                let a = (x_max - x_min) / (x_back - x_front);
                for xi in &mut x {
                    *xi = x_min + a * (*xi - x_front);
                }
            }

            let y: Vec<f64> = x
                .iter()
                .map(|&xi| slice.inv_cdf(nc_chi2_cdf(df, ncp, xi)))
                .collect();
            let colloc = SpatialCollocator::new(x.clone(), y.clone(), interp_kind);

            maturities.push(t);
            collocation_x.push(x);
            collocation_y.push(y);
            collocators.push(colloc);
        }

        Self {
            cir,
            maturities,
            collocation_x,
            collocation_y,
            collocators,
        }
    }

    pub fn collocation_points_x(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_x[slice_idx]
    }

    pub fn collocation_points_y(&self, slice_idx: usize) -> &[f64] {
        &self.collocation_y[slice_idx]
    }

    /// Evaluate `S(t) = g(t, X_t)` for normalized `\chi'^2` kernel variable `x_chi2`
    /// (matching `QuantLib::SquareRootCLVModel::g()(t, x)`).
    pub fn map(&self, t: f64, x_chi2: f64) -> f64 {
        let m = self.maturities.len();
        if m == 1 || t <= self.maturities[0] {
            return self.collocators[0].eval(x_chi2);
        }
        if t >= self.maturities[m - 1] {
            return self.collocators[m - 1].eval(x_chi2);
        }
        let idx = self
            .maturities
            .partition_point(|&tk| tk <= t)
            .saturating_sub(1)
            .min(m - 2);
        let t0 = self.maturities[idx];
        let t1 = self.maturities[idx + 1];
        if (t - t0).abs() <= 1e-14 {
            return self.collocators[idx].eval(x_chi2);
        }
        if (t - t1).abs() <= 1e-14 {
            return self.collocators[idx + 1].eval(x_chi2);
        }
        let y0 = self.collocators[idx].eval(x_chi2);
        let y1 = self.collocators[idx + 1].eval(x_chi2);
        y0 + (y1 - y0) * ((t - t0) / (t1 - t0))
    }

    /// Evaluate `S(t)` directly from unnormalized CIR state `Y_t`.
    pub fn map_cir_state(&self, t: f64, y_cir: f64) -> f64 {
        self.map(t, self.cir.state_to_chi2_scale(t) * y_cir)
    }

    /// Price a European Call or Put at time `t` by integrating over the `\chi'^2(df, ncp)`
    /// density across the collocation support `[x_min, x_max]` (matching
    /// `testSquareRootCLVVanillaPricing` in QuantLib).
    pub fn price_european(&self, t: f64, strike: f64, discount_factor: f64, is_call: bool) -> f64 {
        let (df, ncp) = self.cir.nc_chi2_params(t);
        let m = self.maturities.len();
        let (lo, hi) = if m == 1 || t <= self.maturities[0] {
            (
                self.collocation_x[0][0],
                *self.collocation_x[0].last().unwrap(),
            )
        } else if t >= self.maturities[m - 1] {
            (
                self.collocation_x[m - 1][0],
                *self.collocation_x[m - 1].last().unwrap(),
            )
        } else {
            let idx = self
                .maturities
                .partition_point(|&tk| tk <= t)
                .saturating_sub(1)
                .min(m - 2);
            let t0 = self.maturities[idx];
            let t1 = self.maturities[idx + 1];
            let w = (t - t0) / (t1 - t0);
            let lo0 = self.collocation_x[idx][0];
            let lo1 = self.collocation_x[idx + 1][0];
            let hi0 = *self.collocation_x[idx].last().unwrap();
            let hi1 = *self.collocation_x[idx + 1].last().unwrap();
            (lo0 + w * (lo1 - lo0), hi0 + w * (hi1 - hi0))
        };
        let s_lo = self.map(t, lo);
        let s_hi = self.map(t, hi);
        let x_star = if s_lo < strike && strike < s_hi {
            brent_solve(|xi| self.map(t, xi) - strike, lo, hi, 1e-12, 100)
                .unwrap_or(0.5 * (lo + hi))
        } else if strike <= s_lo {
            lo
        } else {
            hi
        };
        let (a, b) = if is_call { (x_star, hi) } else { (lo, x_star) };
        if b <= a {
            return 0.0;
        }
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let rule = gauss_legendre(96);
        let mut expected = 0.0;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi = mid + half * node;
            let s = self.map(t, xi);
            let payoff = if is_call {
                (s - strike).max(0.0)
            } else {
                (strike - s).max(0.0)
            };
            expected += payoff * nc_chi2_pdf_f64(df, ncp, xi) * half * weight;
        }
        discount_factor * expected
    }
}
