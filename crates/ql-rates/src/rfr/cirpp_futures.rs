//! Fontana (2023) CIR++ exact affine 1M & 3M SOFR futures.
use crate::sv_cheyette::{Cplx, step_riccati_segment};
use ql_ad::{Jet1, Real};
use ql_curves::{YieldTermStructure, log_discount_ratio};
use ql_math::ou_moments::{decay_moment2, decay_ratio, log_ratio};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CirppSofrFuturesSpec<T: Real = f64> {
    pub start_time: f64,
    pub end_time: f64,
    pub x0: T,
    pub b_drift: T,
    pub beta_mean_reversion: T,
    pub sigma: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CirppSofrFuturesValuation<T: Real = f64> {
    pub ois_forward_rate: T,
    pub futures_rate_3m_compounded: T,
    pub convexity_adjustment_3m: T,
    pub futures_rate_1m_arithmetic: T,
    pub convexity_adjustment_1m: T,
    pub shift_integral_l: T,
}

// log E[exp(q ∫X ds + u Xτ) | X₀=x] = b ∫B ds + B x, q = ±1.
// Use the same Riccati flow for both signs. The square-root closed form
// loses precision at sigma=0 and loses derivatives at beta²=2 sigma².
fn cir_integral<T: Real>(b: T, beta: T, variance: T, tau: f64, q: f64, u: T) -> (T, T) {
    let invalid = || (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
    // Reject the first pole before analytic continuation can produce a
    // spurious finite value for a non-existent positive exponential moment.
    let omega_sq = 2. * q * variance.val() - beta.val().powi(2);
    if omega_sq > 0. {
        let omega = omega_sq.sqrt();
        if omega * tau * 0.5 >= std::f64::consts::FRAC_PI_2 + (beta.val() / omega).atan() {
            return invalid();
        }
    }
    match step_riccati_segment(
        Cplx::from_real(u),
        Cplx::from_real(beta),
        Cplx::from_real(T::from_f64(q)),
        variance,
        tau,
        false,
    ) {
        Ok((psi, integral)) => (b * integral.re, psi.re),
        Err(_) => invalid(),
    }
}

// Log CIR bond ratio and log convexity factor of the compounded future.
fn log_moments<T: Real>(
    b: T,
    beta: T,
    variance: T,
    x0: T,
    [s, t]: [f64; 2],
    b_s: T,
    e_bs: T,
) -> (T, T) {
    // Continue the negative flow over just the accrual interval. Its
    // integral is the increment of the affine constant in the bond ratio.
    let (_, psi_s) = cir_integral(b, beta, variance, s, -1., T::zero());
    let (delta_phi, psi_t) = cir_integral(b, beta, variance, t - s, -1., psi_s);
    let ratio = delta_phi + (psi_t - psi_s) * x0;
    let (phi_tau_pos, u_s) = cir_integral(b, beta, variance, t - s, 1., T::zero());
    let w = u_s * variance * b_s * 0.5;
    let phi_s_u = b * u_s * b_s * log_ratio(-w);
    let psi_s_u = u_s * e_bs / (T::one() - w);
    (ratio, ratio + phi_tau_pos + phi_s_u + psi_s_u * x0)
}

/// Fontana (2023) CIR++ exact affine 1M (arithmetic average) & 3M (compounded in-arrears)
/// SOFR futures rates and futures-forward convexity adjustments (Proposition 2.5, Eq. 6.1, Prop. 6.2-6.3).
pub fn price_cirpp_sofr_futures<T: Real>(
    spec: &CirppSofrFuturesSpec<T>,
    curve: &impl YieldTermStructure<T>,
) -> CirppSofrFuturesValuation<T> {
    let s = spec.start_time.max(0.0);
    let t = spec.end_time.max(s + 1e-8);
    let dt = t - s;
    let b = spec.b_drift;
    let beta = spec.beta_mean_reversion.max_val(T::zero());
    let sigma = spec.sigma;
    let x0 = spec.x0;

    let ps = curve.discount_factor(s);
    let pt = curve.discount_factor(t);
    let log_bond_ratio = log_discount_ratio(curve, s, ps, t, pt);
    let ois_fwd = log_bond_ratio.exp_m1() / dt;

    let e_bs = (-beta * s).exp();
    let b_s = decay_ratio(beta * s) * s;
    let ex_s = x0 * e_bs + b * b_s;
    let b_dt = decay_ratio(beta * dt) * dt;
    let ey_st = ex_s * b_dt + b * (dt * dt) * decay_moment2(beta * dt);

    let (shift, arithmetic_bias, log_adjustment) =
        if sigma.val() == 0. && !sigma.has_nonzero_derivative_lanes() {
            (log_bond_ratio - ey_st, T::zero(), T::zero())
        } else if sigma.val().abs() * (b_s.val() + e_bs.val() * b_dt.val()) <= 1e-2 {
            // Both biases vanish at zero variance. Two-point Gauss integration
            // of the variance derivatives avoids subtracting the deterministic
            // carry, with relative remainder O((sigma B(t))^8).
            let half = sigma * sigma * 0.5;
            let node = 1. / 3_f64.sqrt();
            let [(a, p), (b, q)] = [1. - node, 1. + node].map(|u| {
                let c = Jet1::<T>::constant;
                let (ratio, adj) = log_moments(
                    c(b),
                    c(beta),
                    Jet1::variable(half * u),
                    c(x0),
                    [s, t],
                    c(b_s),
                    c(e_bs),
                );
                (ratio.dv, adj.dv)
            });
            let bias = half * (a + b);
            (log_bond_ratio - ey_st + bias, bias, half * (p + q))
        } else {
            let (ratio, adj) = log_moments(b, beta, sigma * sigma, x0, [s, t], b_s, e_bs);
            (log_bond_ratio + ratio, ratio + ey_st, adj)
        };
    let conv_3m = log_bond_ratio.exp() * log_adjustment.exp_m1() / dt;
    let fut_3m = ois_fwd + conv_3m;
    let conv_1m = arithmetic_bias / dt;
    let fut_1m = log_bond_ratio / dt + conv_1m;

    CirppSofrFuturesValuation {
        ois_forward_rate: ois_fwd,
        futures_rate_3m_compounded: fut_3m,
        convexity_adjustment_3m: conv_3m,
        futures_rate_1m_arithmetic: fut_1m,
        convexity_adjustment_1m: conv_1m,
        shift_integral_l: shift,
    }
}
