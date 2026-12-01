//! Analytical engines for Heynen--Kat continuous partial-time lookback options
//! and Bjerksund--Stensland American Margrabe exchange options:
//!
//! - `price_continuous_partial_fixed_lookback` (`AnalyticContinuousPartialFixedLookbackEngine`)
//! - `price_continuous_partial_floating_lookback` (`AnalyticContinuousPartialFloatingLookbackEngine`)
//! - `price_american_margrabe` (`AnalyticAmericanMargrabeEngine`)

use crate::lookback::{price_fixed_lookback_continuous, price_floating_lookback_continuous};
use ql_ad::{Real, ift_lift_1d};
use ql_instruments::{BjerksundStensland2002Engine, OptionType};
use ql_math::bivariate_normal_cdf;
use ql_vol::black_scholes_price;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PartialLookbackMargrabeError {
    #[error("invalid exotic option input: {0}")]
    InvalidInput(&'static str),
    #[error("double-boundary American exchange regime (q1 < 0 and q2 < q1) is not supported")]
    UnsupportedDoubleBoundary,
}

// ============================================================================
// Removable-singularity Taylor jet helpers at zero carry (x = 2*(r-q)/sigma^2 -> 0)
// ============================================================================

/// Given $g(\xi) = \Phi_2(h_0 + c_1 \xi, k_0 + c_2 \xi; \rho)$ with $|\rho| < 1$
/// and $H(\xi) = e^{\gamma \xi} g(\xi)$, returns $(H'(0), H''(0), H'''(0), H^{(4)}(0))$
/// in `T: Real` so that $\frac{N(x)}{x} = \sum_{m=0}^3 \frac{N^{(m+1)}(0)}{(m+1)!} x^m$
/// eliminates $0/0$ cancellation across $|x| < 10^{-3}$ while retaining exact primal,
/// `Dual` gradient, and `Dual2` Hessian across $r = q$.
#[inline]
fn exp_bvn_jets_at_zero<T: Real>(gamma: T, h0: T, c1: T, k0: T, c2: T, rho: T) -> (T, T, T, T) {
    let g0 = bivariate_normal_cdf(h0, k0, rho);
    let one_minus_rho2 = (T::one() - rho) * (T::one() + rho);
    let (g1, g2, g3, g4) = if one_minus_rho2.val() <= 1e-24 {
        if rho.val() >= 0.0 {
            if h0.val() <= k0.val() {
                return exp_cdf_jets_at_zero(gamma, h0, c1);
            } else {
                return exp_cdf_jets_at_zero(gamma, k0, c2);
            }
        } else if (h0 + k0).val() > 0.0 {
            let ph = h0.norm_pdf();
            let pk = k0.norm_pdf();
            let p1 = c1 * ph + c2 * pk;
            let p2 = -c1 * c1 * h0 * ph - c2 * c2 * k0 * pk;
            let p3 = c1 * c1 * c1 * (h0 * h0 - 1.0) * ph + c2 * c2 * c2 * (k0 * k0 - 1.0) * pk;
            let p4 = c1 * c1 * c1 * c1 * h0 * (T::from_f64(3.0) - h0 * h0) * ph
                + c2 * c2 * c2 * c2 * k0 * (T::from_f64(3.0) - k0 * k0) * pk;
            (p1, p2, p3, p4)
        } else {
            (T::zero(), T::zero(), T::zero(), T::zero())
        }
    } else {
        let z = one_minus_rho2.sqrt();
        // Term A: psi_A(xi) = c1 * phi(h0 + c1*xi) * Phi(a0 + alpha1*xi)
        let a0 = (k0 - rho * h0) / z;
        let alpha1 = (c2 - rho * c1) / z;
        let phi_h0 = h0.norm_pdf();
        let cdf_a0 = a0.norm_cdf();
        let pdf_a0 = a0.norm_pdf();
        let h0_2 = h0 * h0;
        let a0_2 = a0 * a0;
        let psi_a0 = c1 * phi_h0 * cdf_a0;
        let psi_a1 = c1 * phi_h0 * (-c1 * h0 * cdf_a0 + alpha1 * pdf_a0);
        let psi_a2 = c1
            * phi_h0
            * (c1 * c1 * (h0_2 - 1.0) * cdf_a0
                - (c1 * alpha1 * h0 * 2.0 + alpha1 * alpha1 * a0) * pdf_a0);
        let psi_a3 = c1
            * phi_h0
            * (c1 * c1 * c1 * h0 * (T::from_f64(3.0) - h0_2) * cdf_a0
                + (c1 * c1 * alpha1 * (h0_2 - 1.0) * 3.0
                    + c1 * alpha1 * alpha1 * h0 * a0 * 3.0
                    + alpha1 * alpha1 * alpha1 * (a0_2 - 1.0))
                    * pdf_a0);

        // Term B: psi_B(xi) = c2 * phi(k0 + c2*xi) * Phi(b0 + beta1*xi)
        let b0 = (h0 - rho * k0) / z;
        let beta1 = (c1 - rho * c2) / z;
        let phi_k0 = k0.norm_pdf();
        let cdf_b0 = b0.norm_cdf();
        let pdf_b0 = b0.norm_pdf();
        let k0_2 = k0 * k0;
        let b0_2 = b0 * b0;
        let psi_b0 = c2 * phi_k0 * cdf_b0;
        let psi_b1 = c2 * phi_k0 * (-c2 * k0 * cdf_b0 + beta1 * pdf_b0);
        let psi_b2 = c2
            * phi_k0
            * (c2 * c2 * (k0_2 - 1.0) * cdf_b0
                - (c2 * beta1 * k0 * 2.0 + beta1 * beta1 * b0) * pdf_b0);
        let psi_b3 = c2
            * phi_k0
            * (c2 * c2 * c2 * k0 * (T::from_f64(3.0) - k0_2) * cdf_b0
                + (c2 * c2 * beta1 * (k0_2 - 1.0) * 3.0
                    + c2 * beta1 * beta1 * k0 * b0 * 3.0
                    + beta1 * beta1 * beta1 * (b0_2 - 1.0))
                    * pdf_b0);

        (
            psi_a0 + psi_b0,
            psi_a1 + psi_b1,
            psi_a2 + psi_b2,
            psi_a3 + psi_b3,
        )
    };

    let gam2 = gamma * gamma;
    let h1 = gamma * g0 + g1;
    let h2 = gam2 * g0 + gamma * g1 * 2.0 + g2;
    let h3 = gam2 * gamma * g0 + gam2 * g1 * 3.0 + gamma * g2 * 3.0 + g3;
    let h4 = gam2 * gam2 * g0 + gam2 * gamma * g1 * 4.0 + gam2 * g2 * 6.0 + gamma * g3 * 4.0 + g4;
    (h1, h2, h3, h4)
}

/// Returns $(H'(0), H''(0), H'''(0), H^{(4)}(0))$ for $H(\xi) = e^{\gamma \xi} \Phi(a_0 + c_1 \xi)$.
#[inline]
fn exp_cdf_jets_at_zero<T: Real>(gamma: T, a0: T, c1: T) -> (T, T, T, T) {
    let g0 = a0.norm_cdf();
    let pdf = a0.norm_pdf();
    let a0_2 = a0 * a0;
    let g1 = c1 * pdf;
    let g2 = -c1 * c1 * a0 * pdf;
    let g3 = c1 * c1 * c1 * (a0_2 - 1.0) * pdf;
    let g4 = c1 * c1 * c1 * c1 * a0 * (T::from_f64(3.0) - a0_2) * pdf;
    let gam2 = gamma * gamma;
    let h1 = gamma * g0 + g1;
    let h2 = gam2 * g0 + gamma * g1 * 2.0 + g2;
    let h3 = gam2 * gamma * g0 + gam2 * g1 * 3.0 + gamma * g2 * 3.0 + g3;
    let h4 = gam2 * gam2 * g0 + gam2 * gamma * g1 * 4.0 + gam2 * g2 * 6.0 + gamma * g3 * 4.0 + g4;
    (h1, h2, h3, h4)
}

/// Returns $(H'(0), H''(0), H'''(0), H^{(4)}(0))$ for $H(\xi) = e^{\gamma \xi} \Phi(a_0 + c_1 \xi) \Phi(b_0 + c_2 \xi)$.
#[inline]
fn exp_prod_cdf_jets_at_zero<T: Real>(gamma: T, a0: T, c1: T, b0: T, c2: T) -> (T, T, T, T) {
    let fa0 = a0.norm_cdf();
    let pa0 = a0.norm_pdf();
    let a0_2 = a0 * a0;
    let fa1 = c1 * pa0;
    let fa2 = -c1 * c1 * a0 * pa0;
    let fa3 = c1 * c1 * c1 * (a0_2 - 1.0) * pa0;
    let fa4 = c1 * c1 * c1 * c1 * a0 * (T::from_f64(3.0) - a0_2) * pa0;

    let fb0 = b0.norm_cdf();
    let pb0 = b0.norm_pdf();
    let b0_2 = b0 * b0;
    let fb1 = c2 * pb0;
    let fb2 = -c2 * c2 * b0 * pb0;
    let fb3 = c2 * c2 * c2 * (b0_2 - 1.0) * pb0;
    let fb4 = c2 * c2 * c2 * c2 * b0 * (T::from_f64(3.0) - b0_2) * pb0;

    let g0 = fa0 * fb0;
    let g1 = fa1 * fb0 + fa0 * fb1;
    let g2 = fa2 * fb0 + fa1 * fb1 * 2.0 + fa0 * fb2;
    let g3 = fa3 * fb0 + (fa2 * fb1 + fa1 * fb2) * 3.0 + fa0 * fb3;
    let g4 = fa4 * fb0 + (fa3 * fb1 + fa1 * fb3) * 4.0 + fa2 * fb2 * 6.0 + fa0 * fb4;

    let gam2 = gamma * gamma;
    let h1 = gamma * g0 + g1;
    let h2 = gam2 * g0 + gamma * g1 * 2.0 + g2;
    let h3 = gam2 * gamma * g0 + gam2 * g1 * 3.0 + gamma * g2 * 3.0 + g3;
    let h4 = gam2 * gam2 * g0 + gam2 * gamma * g1 * 4.0 + gam2 * g2 * 6.0 + gamma * g3 * 4.0 + g4;
    (h1, h2, h3, h4)
}

// ============================================================================
// 1. Heynen--Kat Continuous Partial-Time Fixed-Strike Lookback
// ============================================================================

/// Specification for `price_continuous_partial_fixed_lookback`
/// (`AnalyticContinuousPartialFixedLookbackEngine`), monitoring the underlying
/// over $[t_1, T]$ where $0 \le t_1 \le T$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousPartialFixedLookbackSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot: T,
    pub strike: T,
    pub lookback_start: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Prices a Heynen & Kat (1994) continuous partial-time fixed-strike lookback option
/// (`AnalyticContinuousPartialFixedLookbackEngine`).
pub fn price_continuous_partial_fixed_lookback<T: Real>(
    spec: &ContinuousPartialFixedLookbackSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    let inputs = [
        spec.spot,
        spec.strike,
        spec.lookback_start,
        spec.expiry,
        spec.rate,
        spec.div_yield,
        spec.vol,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "all partial fixed lookback parameters must be finite",
        ));
    }
    if spec.spot.val() <= 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "spot must be strictly positive",
        ));
    }
    if spec.option_type.is_call() {
        if spec.strike.val() < 0.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "call strike must be non-negative",
            ));
        }
    } else if spec.strike.val() <= 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "put strike must be strictly positive",
        ));
    }
    if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "volatility and expiry must be strictly positive",
        ));
    }
    if spec.lookback_start.val() < 0.0 || spec.lookback_start.val() > spec.expiry.val() {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "lookback_start must satisfy 0 <= lookback_start <= expiry",
        ));
    }

    let s0 = spec.spot;
    let k = spec.strike;
    let t1 = spec.lookback_start;
    let t = spec.expiry;
    let r = spec.rate;
    let q = spec.div_yield;
    let vol = spec.vol;

    // Degenerate limit t1 == T: single terminal observation reduces to a European vanilla option.
    let rem = t - t1;
    if rem.val() <= 1e-15 && !rem.has_nonzero_derivative_lanes() {
        if k.val() == 0.0 {
            return Ok(s0 * (-q * t).exp());
        }
        return Ok(
            black_scholes_price(s0, k, vol, t, r, q, spec.option_type.is_call()).max_val(T::zero()),
        );
    }

    // Degenerate limit t1 == 0: full-period fixed-strike lookback with running extremum = spot.
    if t1.val() <= 1e-15 && !t1.has_nonzero_derivative_lanes() {
        return Ok(price_fixed_lookback_continuous(
            s0,
            s0,
            k,
            r,
            q,
            vol,
            t,
            spec.option_type,
        ));
    }

    // Zero-strike call: E[e^{-r T} max_{t1 <= u <= T} S_u] = e^{-q t1} * full_fixed_call(S0, S0, K=0, T - t1).
    if spec.option_type.is_call() && k.val() == 0.0 {
        let unit_full = price_fixed_lookback_continuous(
            s0,
            s0,
            T::from_f64(f64::MIN_POSITIVE),
            r,
            q,
            vol,
            rem,
            OptionType::Call,
        );
        return Ok((-q * t1).exp() * unit_full);
    }

    let eta_f64 = if spec.option_type.is_call() {
        1.0
    } else {
        -1.0
    };
    let eta = T::from_f64(eta_f64);
    let carry = r - q;
    let var_rate = vol * vol;
    let x = carry * 2.0 / var_rate;

    let a = vol * t.sqrt();
    let u = vol * t1.sqrt();
    let v = vol * rem.sqrt();

    let ratio_s = s0 / k;
    let ls = ratio_s.ln();

    let d1_0 = ls / a + a * 0.5;
    let d1 = d1_0 + a * x * 0.5;
    let d2 = d1 - a;

    let e1_0 = v * 0.5;
    let e1 = e1_0 + v * x * 0.5;
    let e2_0 = -v * 0.5;
    let e2 = e1 - v;

    let f1_0 = ls / u + u * 0.5;
    let f1 = f1_0 + u * x * 0.5;
    let f2 = f1 - u;

    let rho1 = -u / a;
    let rho2 = v / a;
    let rho3 = -v / a;

    let n1 = (eta * d1).norm_cdf();
    let n2 = (eta * d2).norm_cdf();
    let n5 = bivariate_normal_cdf(-eta * e1, eta * d1, rho3);
    let n6 = bivariate_normal_cdf(eta * f2, -eta * d2, rho1);
    let n7 = (eta * f1).norm_cdf();
    let n8 = (-eta * e2).norm_cdf();

    let dr = (-r * t).exp();
    let dq = (-q * t).exp();
    let exp_b_t1 = (carry * t1).exp();

    let q_quotient = if x.val().abs() < 1e-3 {
        let (t3_1, t3_2, t3_3, t3_4) = exp_bvn_jets_at_zero(
            -ls,
            eta * d1_0,
            -eta * a * 0.5,
            -eta * f1_0,
            eta * u * 0.5,
            rho1,
        );
        let (t4_1, t4_2, t4_3, t4_4) = exp_bvn_jets_at_zero(
            a * a * 0.5,
            eta * e1_0,
            eta * v * 0.5,
            eta * d1_0,
            eta * a * 0.5,
            rho2,
        );
        let (t78_1, t78_2, t78_3, t78_4) = exp_prod_cdf_jets_at_zero(
            u * u * 0.5,
            eta * f1_0,
            eta * u * 0.5,
            -eta * e2_0,
            -eta * v * 0.5,
        );
        let q0 = -t3_1 + t4_1 - t78_1;
        let q1 = (-t3_2 + t4_2 - t78_2) * 0.5;
        let q2 = (-t3_3 + t4_3 - t78_3) / 6.0;
        let q3 = (-t3_4 + t4_4 - t78_4) / 24.0;
        q0 + x * (q1 + x * (q2 + x * q3))
    } else {
        let n3 = bivariate_normal_cdf(eta * (d1 - x * a), eta * (-f1 + x * u), rho1);
        let n4 = bivariate_normal_cdf(eta * e1, eta * d1, rho2);
        let pow_s = (-x * ls).exp();
        (-pow_s * n3 + (dq / dr) * n4 - exp_b_t1 * n7 * n8) / x
    };

    let price = eta
        * (s0 * dq * (n1 - n5) - k * dr * (n2 + n6)
            + s0 * dr * exp_b_t1 * n7 * n8
            + s0 * dr * q_quotient);
    Ok(price.max_val(T::zero()))
}

// ============================================================================
// 2. Heynen--Kat Continuous Partial-Time Floating-Strike Lookback
// ============================================================================

/// Specification for `price_continuous_partial_floating_lookback`
/// (`AnalyticContinuousPartialFloatingLookbackEngine`), monitoring the extremum
/// over $[0, t_1]$ with prior extremum `minmax` and fractional multiplier
/// `lambda` ($\lambda \ge 1$ for calls, $0 < \lambda \le 1$ for puts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousPartialFloatingLookbackSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot: T,
    pub minmax: T,
    pub lambda: T,
    pub lookback_end: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
}

/// Prices a Heynen & Kat (1994) continuous partial-time fractional floating-strike
/// lookback option (`AnalyticContinuousPartialFloatingLookbackEngine`).
pub fn price_continuous_partial_floating_lookback<T: Real>(
    spec: &ContinuousPartialFloatingLookbackSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    let inputs = [
        spec.spot,
        spec.minmax,
        spec.lambda,
        spec.lookback_end,
        spec.expiry,
        spec.rate,
        spec.div_yield,
        spec.vol,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "all partial floating lookback parameters must be finite",
        ));
    }
    if spec.spot.val() <= 0.0 || spec.minmax.val() <= 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "spot and minmax must be strictly positive",
        ));
    }
    if spec.option_type.is_call() {
        if spec.lambda.val() < 1.0 {
            return Err(PartialLookbackMargrabeError::InvalidInput(
                "lambda must be >= 1.0 for partial floating lookback calls",
            ));
        }
    } else if spec.lambda.val() <= 0.0 || spec.lambda.val() > 1.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "lambda must satisfy 0 < lambda <= 1.0 for partial floating lookback puts",
        ));
    }
    if spec.vol.val() <= 0.0 || spec.expiry.val() <= 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "volatility and expiry must be strictly positive",
        ));
    }
    if spec.lookback_end.val() < 0.0 || spec.lookback_end.val() > spec.expiry.val() {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "lookback_end must satisfy 0 <= lookback_end <= expiry",
        ));
    }

    let s0 = spec.spot;
    let m_ext = spec.minmax;
    let lam = spec.lambda;
    let t1 = spec.lookback_end;
    let t = spec.expiry;
    let r = spec.rate;
    let q = spec.div_yield;
    let vol = spec.vol;

    // Degenerate limit t1 == 0: monitoring ends immediately, so strike is fixed at lambda * extremum_0.
    if t1.val() <= 1e-15 && !t1.has_nonzero_derivative_lanes() {
        let eff_ext = if spec.option_type.is_call() {
            m_ext.min_val(s0)
        } else {
            m_ext.max_val(s0)
        };
        return Ok(black_scholes_price(
            s0,
            lam * eff_ext,
            vol,
            t,
            r,
            q,
            spec.option_type.is_call(),
        )
        .max_val(T::zero()));
    }

    let rem = t - t1;
    let full_period = rem.val() <= 1e-15 && !rem.has_nonzero_derivative_lanes();
    if full_period && (lam.val() - 1.0).abs() <= 1e-15 && !lam.has_nonzero_derivative_lanes() {
        return Ok(price_floating_lookback_continuous(
            s0,
            m_ext,
            r,
            q,
            vol,
            t,
            spec.option_type,
        ));
    }

    let eta_f64 = if spec.option_type.is_call() {
        1.0
    } else {
        -1.0
    };
    let eta = T::from_f64(eta_f64);
    let carry = r - q;
    let var_rate = vol * vol;
    let x = carry * 2.0 / var_rate;

    let a = vol * t.sqrt();
    let ratio_s = s0 / m_ext;
    let ls = ratio_s.ln();
    let ln_lam = lam.ln();
    let g1 = ln_lam / a;

    let d1_0 = ls / a + a * 0.5;
    let d1 = d1_0 + a * x * 0.5;
    let d2 = d1 - a;

    let n1 = (eta * (d1 - g1)).norm_cdf();
    let n2 = (eta * (d2 - g1)).norm_cdf();
    let dr = (-r * t).exp();
    let dq = (-q * t).exp();

    if full_period {
        // Full-period fractional floating lookback (t1 == T, arbitrary valid lambda).
        let q_quotient = if x.val().abs() < 1e-3 {
            // Since eta * g1 >= 0, min(eta*(-d1 + x*a), eta*(-d1 + x*a - g1)) = eta*(-d1 + x*a - g1).
            let z0 = -eta * (d1_0 + g1);
            let (t3_1, t3_2, t3_3, t3_4) = exp_cdf_jets_at_zero(-ls, z0, eta * a * 0.5);
            let (t4_1, t4_2, t4_3, t4_4) =
                exp_cdf_jets_at_zero(a * a * 0.5 + ln_lam, z0, -eta * a * 0.5);
            let q0 = t3_1 - t4_1;
            let q1 = (t3_2 - t4_2) * 0.5;
            let q2 = (t3_3 - t4_3) / 6.0;
            let q3 = (t3_4 - t4_4) / 24.0;
            q0 + x * (q1 + x * (q2 + x * q3))
        } else {
            let n3 = (eta * (-d1 + x * a - g1)).norm_cdf();
            let n4 = (-eta * (d1 + g1)).norm_cdf();
            let pow_s = (-x * ls).exp();
            let pow_l = (x * ln_lam).exp();
            (pow_s * n3 - (dq / dr) * pow_l * n4) / x
        };
        let price = eta * (s0 * dq * n1 - lam * m_ext * dr * n2 + s0 * dr * lam * q_quotient);
        return Ok(price.max_val(T::zero()));
    }

    let u = vol * t1.sqrt();
    let v = vol * rem.sqrt();
    let g2 = ln_lam / v;

    let e1_0 = v * 0.5;
    let e1 = e1_0 + v * x * 0.5;
    let e2_0 = -v * 0.5;
    let e2 = e1 - v;

    let f1_0 = ls / u + u * 0.5;
    let f1 = f1_0 + u * x * 0.5;
    let f2 = f1 - u;

    let rho1 = u / a;
    let rho2 = -v / a;
    let rho3 = -u / a;

    let n5 = bivariate_normal_cdf(-eta * (d1 - g1), eta * (e1 - g2), rho2);
    let n6 = bivariate_normal_cdf(-eta * f2, eta * (d2 - g1), rho3);
    let n7 = (eta * (e2 - g2)).norm_cdf();
    let n8 = (-eta * f1).norm_cdf();
    let exp_b_t1 = (carry * t1).exp();

    let q_quotient = if x.val().abs() < 1e-3 {
        let (t3_1, t3_2, t3_3, t3_4) = exp_bvn_jets_at_zero(
            -ls,
            -eta * f1_0,
            eta * u * 0.5,
            -eta * (d1_0 + g1),
            eta * a * 0.5,
            rho1,
        );
        let (t4_1, t4_2, t4_3, t4_4) = exp_bvn_jets_at_zero(
            a * a * 0.5 + ln_lam,
            -eta * (d1_0 + g1),
            -eta * a * 0.5,
            eta * (e1_0 + g2),
            eta * v * 0.5,
            rho2,
        );
        let (t78_1, t78_2, t78_3, t78_4) = exp_prod_cdf_jets_at_zero(
            u * u * 0.5,
            eta * (e2_0 - g2),
            eta * v * 0.5,
            -eta * f1_0,
            -eta * u * 0.5,
        );
        let q0 = t3_1 - t4_1 - t78_1;
        let q1 = (t3_2 - t4_2 - t78_2) * 0.5;
        let q2 = (t3_3 - t4_3 - t78_3) / 6.0;
        let q3 = (t3_4 - t4_4 - t78_4) / 24.0;
        q0 + x * (q1 + x * (q2 + x * q3))
    } else {
        let n3 = bivariate_normal_cdf(eta * (-f1 + x * u), eta * (-d1 + x * a - g1), rho1);
        let n4 = bivariate_normal_cdf(-eta * (d1 + g1), eta * (e1 + g2), rho2);
        let pow_s = (-x * ls).exp();
        let pow_l = (x * ln_lam).exp();
        (pow_s * n3 - (dq / dr) * pow_l * n4 - exp_b_t1 * n7 * n8) / x
    };

    let price = eta
        * (s0 * dq * (n1 + n5) - lam * m_ext * dr * (n2 - n6) - lam * s0 * dr * exp_b_t1 * n7 * n8
            + lam * s0 * dr * q_quotient);
    Ok(price.max_val(T::zero()))
}

// ============================================================================
// 3. Bjerksund--Stensland American Margrabe Exchange Option Engine
// ============================================================================

/// Bjerksund--Stensland approximation variant for `price_american_margrabe_with_model`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AmericanMargrabeModel {
    /// QuantLib `AnalyticAmericanMargrabeEngine` (`BjerksundStenslandApproximationEngine`
    /// with optimal flat-trigger search for negative carry and smooth $\beta \to 1$ limit).
    #[default]
    QuantLibBjerksundStensland,
    /// Two-stage Bjerksund & Stensland (2002) numeraire reduction (`BjerksundStensland2002Engine`).
    BjerksundStensland2002,
}

/// Specification for `price_american_margrabe` (`AnalyticAmericanMargrabeEngine`):
/// American option to exchange `quantity2 * spot2` for `quantity1 * spot1` at any time in `[0, expiry]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmericanMargrabeSpec<T: Real = f64> {
    pub spot1: T,
    pub spot2: T,
    pub quantity1: T,
    pub quantity2: T,
    pub div_yield1: T,
    pub div_yield2: T,
    pub rate: T,
    pub vol1: T,
    pub vol2: T,
    pub correlation: T,
    pub expiry: T,
}

#[derive(Clone, Copy)]
struct Jet2<T: Real> {
    v: T,
    d: T,
    dd: T,
}

impl<T: Real> Jet2<T> {
    #[inline]
    fn cst(v: T) -> Self {
        Self {
            v,
            d: T::zero(),
            dd: T::zero(),
        }
    }
    #[inline]
    fn var(v: T) -> Self {
        Self {
            v,
            d: T::one(),
            dd: T::zero(),
        }
    }
    #[inline]
    fn ln(self) -> Self {
        let inv = T::one() / self.v;
        Self {
            v: self.v.ln(),
            d: self.d * inv,
            dd: (self.dd - self.d * self.d * inv) * inv,
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let ev = self.v.exp();
        Self {
            v: ev,
            d: ev * self.d,
            dd: ev * (self.dd + self.d * self.d),
        }
    }
    #[inline]
    fn pow(self, p: T) -> Self {
        (self.ln() * Self::cst(p)).exp()
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        let pdf = self.v.norm_pdf();
        Self {
            v: self.v.norm_cdf(),
            d: pdf * self.d,
            dd: pdf * (self.dd - self.v * self.d * self.d),
        }
    }
}

impl<T: Real> core::ops::Add for Jet2<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
            dd: self.dd + rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Sub for Jet2<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
            dd: self.dd - rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Mul for Jet2<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
            dd: self.dd * rhs.v + self.d * rhs.d * 2.0 + self.v * rhs.dd,
        }
    }
}

impl<T: Real> core::ops::Div for Jet2<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.v;
        let v = self.v * inv;
        let d = (self.d - v * rhs.d) * inv;
        let dd = (self.dd - d * rhs.d * 2.0 - v * rhs.dd) * inv;
        Self { v, d, dd }
    }
}

#[inline]
fn bs_phi_flat<T: Real>(s: T, gamma: T, h: T, i: T, r_t: T, b_t: T, variance: T) -> T {
    let sv = variance.sqrt();
    let lambda = -r_t + gamma * b_t + gamma * (gamma - 1.0) * variance * 0.5;
    let d = -((s / h).ln() + b_t + (gamma - 0.5) * variance) / sv;
    let kappa = b_t * 2.0 / variance + (gamma * 2.0 - 1.0);
    let log_is = (i / s).ln();
    let d2 = d - log_is * 2.0 / sv;
    let refl = crate::digital_american::exp_power_times_norm_cdf(kappa * log_is, d2);
    lambda.exp() * (d.norm_cdf() - refl)
}

#[inline]
fn bs_phi_flat_jet2<T: Real>(
    s: T,
    gamma: T,
    h: Jet2<T>,
    i: Jet2<T>,
    r_t: T,
    b_t: T,
    variance: T,
) -> Jet2<T> {
    let sv = Jet2::cst(variance.sqrt());
    let s_j = Jet2::cst(s);
    let lambda = (-r_t + gamma * b_t + gamma * (gamma - 1.0) * variance * 0.5).exp();
    let drift = Jet2::cst(b_t + (gamma - 0.5) * variance);
    let d = (Jet2::cst(T::zero()) - ((s_j / h).ln() + drift)) / sv;
    let kappa = b_t * 2.0 / variance + (gamma * 2.0 - 1.0);
    let i_over_s = i / s_j;
    let log_is = i_over_s.ln();
    let d2 = d - (log_is * Jet2::cst(T::from_f64(2.0))) / sv;
    let refl = (log_is * Jet2::cst(kappa)).exp() * d2.norm_cdf();
    Jet2::cst(lambda) * (d.norm_cdf() - refl)
}

#[inline]
fn flat_trigger_value_scalar<T: Real>(s: T, x: T, i: T, beta: T, r_t: T, b_t: T, variance: T) -> T {
    if s.val() >= i.val() {
        return s - x;
    }
    let phi_b = bs_phi_flat(s, beta, i, i, r_t, b_t, variance);
    let phi_1_i = bs_phi_flat(s, T::one(), i, i, r_t, b_t, variance);
    let phi_1_x = bs_phi_flat(s, T::one(), x, i, r_t, b_t, variance);
    let phi_0_i = bs_phi_flat(s, T::zero(), i, i, r_t, b_t, variance);
    let phi_0_x = bs_phi_flat(s, T::zero(), x, i, r_t, b_t, variance);
    (i - x) * (s / i).pow(beta) * (T::one() - phi_b) + s * (phi_1_i - phi_1_x)
        - x * (phi_0_i - phi_0_x)
}

#[inline]
fn flat_trigger_jets<T: Real>(s: T, x: T, i: T, beta: T, r_t: T, b_t: T, variance: T) -> Jet2<T> {
    let ij = Jet2::var(i);
    let s_j = Jet2::cst(s);
    let x_j = Jet2::cst(x);
    let one_j = Jet2::cst(T::one());
    let phi_b = bs_phi_flat_jet2(s, beta, ij, ij, r_t, b_t, variance);
    let phi_1_i = bs_phi_flat_jet2(s, T::one(), ij, ij, r_t, b_t, variance);
    let phi_1_x = bs_phi_flat_jet2(s, T::one(), x_j, ij, r_t, b_t, variance);
    let phi_0_i = bs_phi_flat_jet2(s, T::zero(), ij, ij, r_t, b_t, variance);
    let phi_0_x = bs_phi_flat_jet2(s, T::zero(), x_j, ij, r_t, b_t, variance);
    (ij - x_j) * (s_j / ij).pow(beta) * (one_j - phi_b) + s_j * (phi_1_i - phi_1_x)
        - x_j * (phi_0_i - phi_0_x)
}

#[allow(clippy::too_many_arguments)]
fn optimal_flat_trigger_f64(
    s: f64,
    x: f64,
    lower: f64,
    upper: f64,
    beta: f64,
    r_t: f64,
    b_t: f64,
    v: f64,
) -> f64 {
    let g = (5.0_f64.sqrt() - 1.0) * 0.5;
    let mut a = lower.ln();
    let mut b = upper.ln();
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    let mut fc = flat_trigger_value_scalar(s, x, c.exp(), beta, r_t, b_t, v);
    let mut fd = flat_trigger_value_scalar(s, x, d.exp(), beta, r_t, b_t, v);
    while b - a > 1e-8 {
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = flat_trigger_value_scalar(s, x, c.exp(), beta, r_t, b_t, v);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = flat_trigger_value_scalar(s, x, d.exp(), beta, r_t, b_t, v);
        }
    }
    let mut best = (if fc >= fd { c } else { d }).exp();
    // Polish stationary trigger via analytical Newton on dV/dI = 0 so IFT/FD derivatives are exact.
    for _ in 0..8 {
        let j = flat_trigger_jets(s, x, best, beta, r_t, b_t, v);
        if !j.d.is_finite() || !j.dd.is_finite() || j.dd >= -1e-15 {
            break;
        }
        let next = (best - j.d / j.dd).clamp(lower, upper);
        if flat_trigger_value_scalar(s, x, next, beta, r_t, b_t, v) + 1e-16 >= j.v {
            let diff = (next - best).abs();
            best = next;
            if diff <= 1e-14 * best {
                break;
            }
        } else {
            break;
        }
    }
    best
}

fn quantlib_bjerksund_stensland_call<T: Real>(
    s: T,
    x: T,
    rate: T,
    div_yield: T,
    variance: T,
    expiry: T,
) -> T {
    let intrinsic = (s - x).max_val(T::zero());
    let vol = (variance / expiry).sqrt();
    let euro = black_scholes_price(s, x, vol, expiry, rate, div_yield, true).max_val(T::zero());

    if div_yield.val() <= 0.0 && div_yield.val() <= rate.val() {
        return euro.max_val(intrinsic);
    }

    let b_t = (rate - div_yield) * expiry;
    let r_t = rate * expiry;
    let b_over_v = b_t / variance;
    let term = b_over_v - 0.5;
    let rad = (term * term + r_t * 2.0 / variance).max_val(T::zero());
    let beta = (T::from_f64(0.5) - b_over_v) + rad.sqrt();

    let b0 = if (div_yield.val().abs() <= f64::EPSILON && !div_yield.has_nonzero_derivative_lanes())
        || rate.val() <= div_yield.val()
    {
        x
    } else {
        rate / div_yield * x
    };

    let a = (b_t + variance.sqrt() * 2.0) * b0;
    let eps_beta = beta - 1.0;
    let denom = beta * x - eps_beta * b0;
    let ht = -a * eps_beta / denom;
    // Smooth evaluation of B0 + (B_inf - B0)*(1 - exp(ht)) = B0 + a * (-expm1(ht) / -ht)
    // across beta -> 1 (ht -> 0).
    let ratio_ht = if ht.val().abs() <= 1e-4 {
        let mut p = T::one();
        for k in (2..=16).rev() {
            p = T::one() + ht * p / (k as f64);
        }
        p
    } else {
        -ht.exp_m1() / (-ht)
    };
    let mut trigger = b0 + a * ratio_ht;

    // Check negative-carry optimal flat trigger (QuantLib `optimalFlatTrigger`).
    if eps_beta.val() > 1e-8 {
        let b_inf_f64 = beta.val() / eps_beta.val() * x.val();
        let lower_f64 = trigger.val().max(s.val());
        if lower_f64 < b_inf_f64 {
            let v_hi = flat_trigger_value_scalar(
                s.val(),
                x.val(),
                lower_f64 * (1.0 + 1e-6),
                beta.val(),
                r_t.val(),
                b_t.val(),
                variance.val(),
            );
            let v_lo = flat_trigger_value_scalar(
                s.val(),
                x.val(),
                lower_f64,
                beta.val(),
                r_t.val(),
                b_t.val(),
                variance.val(),
            );
            if v_hi > v_lo {
                let i_star = optimal_flat_trigger_f64(
                    s.val(),
                    x.val(),
                    lower_f64,
                    b_inf_f64,
                    beta.val(),
                    r_t.val(),
                    b_t.val(),
                    variance.val(),
                );
                if [s, x, rate, div_yield, variance, expiry]
                    .iter()
                    .any(|v| v.has_nonzero_derivative_lanes())
                {
                    let v_ii_t =
                        flat_trigger_jets(s, x, T::from_f64(i_star), beta, r_t, b_t, variance).dd;
                    let v_iii_f64 = flat_trigger_jets(
                        ql_ad::Dual::<1>::from_f64(s.val()),
                        ql_ad::Dual::<1>::from_f64(x.val()),
                        ql_ad::Dual::<1>::variable(i_star, 0),
                        ql_ad::Dual::<1>::from_f64(beta.val()),
                        ql_ad::Dual::<1>::from_f64(r_t.val()),
                        ql_ad::Dual::<1>::from_f64(b_t.val()),
                        ql_ad::Dual::<1>::from_f64(variance.val()),
                    )
                    .dd
                    .d[0];
                    if v_ii_t.val().abs() > 1e-14 && v_iii_f64.is_finite() {
                        trigger = ift_lift_1d(
                            i_star,
                            |i_t| flat_trigger_jets(s, x, i_t, beta, r_t, b_t, variance).d,
                            v_ii_t,
                            v_iii_f64,
                        );
                    } else {
                        trigger = T::from_f64(i_star);
                    }
                } else {
                    trigger = T::from_f64(i_star);
                }
            }
        }
    }

    if s.val() >= trigger.val() {
        return intrinsic;
    }

    let fwd = s * b_t.exp();
    let q_runaway = (trigger / fwd).ln() / variance.sqrt();
    if q_runaway.val() > 12.5 {
        return euro.max_val(intrinsic);
    }

    let approx = flat_trigger_value_scalar(s, x, trigger, beta, r_t, b_t, variance);
    approx.max_val(euro).max_val(intrinsic)
}

/// Prices an American Margrabe exchange option (`AnalyticAmericanMargrabeEngine`)
/// using the chosen Bjerksund--Stensland approximation variant.
pub fn price_american_margrabe_with_model<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
    model: AmericanMargrabeModel,
) -> Result<T, PartialLookbackMargrabeError> {
    let inputs = [
        spec.spot1,
        spec.spot2,
        spec.quantity1,
        spec.quantity2,
        spec.div_yield1,
        spec.div_yield2,
        spec.rate,
        spec.vol1,
        spec.vol2,
        spec.correlation,
        spec.expiry,
    ];
    if inputs.iter().any(|v| !v.all_lanes_finite()) {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "all American Margrabe parameters must be finite",
        ));
    }
    if spec.spot1.val() <= 0.0
        || spec.spot2.val() <= 0.0
        || spec.quantity1.val() <= 0.0
        || spec.quantity2.val() <= 0.0
    {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "spots and quantities must be strictly positive",
        ));
    }
    if spec.vol1.val() < 0.0 || spec.vol2.val() < 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "volatilities must be non-negative",
        ));
    }
    if spec.correlation.val().abs() > 1.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "correlation must lie in [-1, 1]",
        ));
    }
    if spec.expiry.val() < 0.0 {
        return Err(PartialLookbackMargrabeError::InvalidInput(
            "expiry must be non-negative",
        ));
    }

    // Double-boundary check on reduced American call (rate = q2, div = q1).
    if spec.div_yield1.val() < 0.0 && spec.div_yield2.val() < spec.div_yield1.val() {
        return Err(PartialLookbackMargrabeError::UnsupportedDoubleBoundary);
    }

    let s = spec.quantity1 * spec.spot1;
    let x = spec.quantity2 * spec.spot2;
    let intrinsic = (s - x).max_val(T::zero());

    if spec.expiry.val() == 0.0 {
        return Ok(intrinsic);
    }

    // Cancellation-safe composite variance rate:
    // sigma_M^2 = (sigma1 - sigma2)^2 + 2*(1 - rho)*sigma1*sigma2  for rho >= 0
    //           = (sigma1 + sigma2)^2 - 2*(1 + rho)*sigma1*sigma2  for rho < 0
    let v1 = spec.vol1;
    let v2 = spec.vol2;
    let rho = spec.correlation;
    let var_rate = if rho.val() >= 0.0 {
        let diff = v1 - v2;
        diff * diff + (T::one() - rho) * v1 * v2 * 2.0
    } else {
        let sum = v1 + v2;
        sum * sum - (T::one() + rho) * v1 * v2 * 2.0
    }
    .max_val(T::zero());

    let variance = var_rate * spec.expiry;
    if variance.val() < f64::EPSILON {
        let det_euro = (s * (-spec.div_yield1 * spec.expiry).exp()
            - x * (-spec.div_yield2 * spec.expiry).exp())
        .max_val(T::zero());
        return Ok(det_euro.max_val(intrinsic));
    }

    match model {
        AmericanMargrabeModel::QuantLibBjerksundStensland => Ok(quantlib_bjerksund_stensland_call(
            s,
            x,
            spec.div_yield2,
            spec.div_yield1,
            variance,
            spec.expiry,
        )),
        AmericanMargrabeModel::BjerksundStensland2002 => {
            let vol = var_rate.sqrt();
            Ok(BjerksundStensland2002Engine::price(
                s,
                x,
                spec.div_yield2,
                spec.div_yield1,
                vol,
                spec.expiry,
                true,
            )
            .max_val(intrinsic))
        }
    }
}

/// Prices an American Margrabe exchange option (`AnalyticAmericanMargrabeEngine`)
/// to exchange `quantity2 * spot2` for `quantity1 * spot1` via numeraire reduction
/// to Bjerksund--Stensland.
pub fn price_american_margrabe<T: Real>(
    spec: &AmericanMargrabeSpec<T>,
) -> Result<T, PartialLookbackMargrabeError> {
    price_american_margrabe_with_model(spec, AmericanMargrabeModel::QuantLibBjerksundStensland)
}
