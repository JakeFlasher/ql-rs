//! Fontana (2023) CIR++ exact affine 1M & 3M SOFR futures.
use ql_ad::Real;
use ql_curves::YieldTermStructure;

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

fn cir_bond_phi_psi<T: Real>(b: T, beta: T, sigma: T, tau: f64) -> (T, T) {
    if tau <= 1e-12 {
        return (T::zero(), T::zero());
    }
    let s2 = (sigma * sigma).max_val(T::from_f64(1e-14));
    let th1 = (beta * beta + s2 * 2.0).sqrt();
    let e_th = (th1 * tau).exp();
    let denom = th1 * 2.0 + (beta + th1) * (e_th - T::one());
    let num = th1 * 2.0 * ((th1 + beta) * (0.5 * tau)).exp();
    let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
    let psi = -(e_th - T::one()) * 2.0 / denom;
    (phi, psi)
}

fn cir_compounded_phi_psi<T: Real>(b: T, beta: T, sigma: T, tau: f64) -> (T, T) {
    if tau <= 1e-12 {
        return (T::zero(), T::zero());
    }
    let s2 = (sigma * sigma).max_val(T::from_f64(1e-14));
    let disc = beta * beta - s2 * 2.0;
    if disc.val() > 1e-10 {
        let th = disc.sqrt();
        let e_th = (th * tau).exp();
        let denom = th * 2.0 + (beta + th) * (e_th - T::one());
        let num = th * 2.0 * ((th + beta) * (0.5 * tau)).exp();
        let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
        let psi = (e_th - T::one()) * 2.0 / denom;
        (phi, psi)
    } else if disc.val() < -1e-10 {
        let om = (-disc).sqrt();
        let half_om = om * (0.5 * tau);
        let denom = om * half_om.cos() + beta * half_om.sin();
        let num = om * (beta * (0.5 * tau)).exp();
        let phi = (b * 2.0 / s2) * (num / denom).max_val(T::from_f64(1e-14)).ln();
        let psi = half_om.sin() * 2.0 / denom;
        (phi, psi)
    } else {
        let denom = T::from_f64(2.0) + beta * tau;
        let phi = (b * 2.0 / s2)
            * (T::from_f64(2.0) * (beta * (0.5 * tau)).exp() / denom)
                .max_val(T::from_f64(1e-14))
                .ln();
        let psi = T::from_f64(2.0 * tau) / denom;
        (phi, psi)
    }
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
    let beta = spec.beta_mean_reversion.max_val(T::from_f64(1e-8));
    let sigma = spec.sigma;
    let x0 = spec.x0;

    let ps = curve.discount_factor(s).max_val(T::from_f64(1e-12));
    let pt = curve.discount_factor(t).max_val(T::from_f64(1e-12));
    let ois_fwd = (ps / pt - T::one()) / dt;
    let log_bond_ratio = (ps / pt).ln();

    if sigma.val().abs() < 1e-10 {
        let cont_fwd = log_bond_ratio / dt;
        return CirppSofrFuturesValuation {
            ois_forward_rate: ois_fwd,
            futures_rate_3m_compounded: ois_fwd,
            convexity_adjustment_3m: T::zero(),
            futures_rate_1m_arithmetic: cont_fwd,
            convexity_adjustment_1m: T::zero(),
            shift_integral_l: log_bond_ratio,
        };
    }

    let (phi_s_neg, psi_s_neg) = cir_bond_phi_psi(b, beta, sigma, s);
    let (phi_t_neg, psi_t_neg) = cir_bond_phi_psi(b, beta, sigma, t);
    let l_st = log_bond_ratio + (phi_t_neg - phi_s_neg) + (psi_t_neg - psi_s_neg) * x0;

    let (phi_tau_pos, u_s) = cir_compounded_phi_psi(b, beta, sigma, dt);
    let s2 = sigma * sigma;
    let e_bs = (-beta * s).exp();
    let one_minus_eb = T::one() - e_bs;
    let denom_s = (T::one() - u_s * s2 * one_minus_eb / (beta * 2.0)).max_val(T::from_f64(1e-12));
    let phi_s_u = -(b * 2.0 / s2) * denom_s.ln();
    let psi_s_u = u_s * e_bs / denom_s;

    let log_mgf_3m = l_st + phi_tau_pos + phi_s_u + psi_s_u * x0;
    let fut_3m = (log_mgf_3m.exp() - T::one()) / dt;
    let conv_3m = fut_3m - ois_fwd;

    let ey_st = (b / beta) * dt + (x0 - b / beta) * (e_bs - (-beta * t).exp()) / beta;
    let fut_1m = (l_st + ey_st) / dt;
    let cont_fwd = log_bond_ratio / dt;
    let conv_1m = fut_1m - cont_fwd;

    CirppSofrFuturesValuation {
        ois_forward_rate: ois_fwd,
        futures_rate_3m_compounded: fut_3m,
        convexity_adjustment_3m: conv_3m,
        futures_rate_1m_arithmetic: fut_1m,
        convexity_adjustment_1m: conv_1m,
        shift_integral_l: l_st,
    }
}
