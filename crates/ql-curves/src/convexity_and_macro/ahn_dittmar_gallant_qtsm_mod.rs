
use ql_ad::Real;

/// Specification for the Ahn, Dittmar & Gallant (2002, *Review of Financial
/// Studies* 15(1), 243–288) Quadratic Gaussian Term Structure Model (QTSM),
/// where the instantaneous short rate is a positive-semidefinite quadratic
/// form of an Ornstein–Uhlenbeck state vector $X_t$:
/// $$r_t = \alpha_0 + \beta^\top X_t + X_t^\top \Psi X_t,$$
/// yielding zero-coupon bond prices $P(t,\tau) = \exp(A(\tau) + B(\tau)^\top X_t + X_t^\top C(\tau) X_t)$.
#[derive(Debug, Clone, Copy)]
pub struct AhnDittmarGallantQuadraticTermStructureSpec<T: Real> {
    /// Minimum floor short rate $\alpha_0 > 0$ in decimal (e.g., `0.012`).
    pub floor_rate_alpha0: T,
    /// Primary Gaussian state variable $X_{1,t}$ (e.g., `0.18`).
    pub gaussian_state_x1: T,
    /// Secondary Gaussian slope/curvature state variable $X_{2,t}$ (e.g., `0.11`).
    pub gaussian_state_x2: T,
    /// Quadratic state-convexity matrix weight $\psi_{11} > 0$ (e.g., `0.85`).
    pub quadratic_matrix_psi: T,
    /// Risk-neutral mean-reversion speed $\kappa^{\mathbb{Q}} > 0$ (e.g., `0.34`).
    pub mean_reversion_kappa_q: T,
    /// Bond maturity $\tau$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure`].
#[derive(Debug, Clone, Copy)]
pub struct AhnDittmarGallantQuadraticTermStructureAnalytics<T: Real> {
    /// Instantaneous quadratic short rate $r_t$ in basis points.
    pub instantaneous_short_rate_bps: T,
    /// Model zero-coupon bond yield $y_t(\tau)$ in basis points.
    pub quadratic_zero_yield_bps: T,
    /// State-dependent annualized yield volatility $\sigma_y(X_t, \tau)$ in basis points.
    pub state_dependent_yield_vol_bps: T,
    /// Quadratic Jensen convexity contribution to the zero yield in basis points.
    pub quadratic_convexity_drag_bps: T,
}

/// Evaluates the Ahn, Dittmar & Gallant (2002) Quadratic Gaussian Term
/// Structure Model (QTSM) zero yield, state-dependent volatility, and
/// Riccati convexity drag.
#[inline]
pub fn evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure<T: Real>(
    spec: &AhnDittmarGallantQuadraticTermStructureSpec<T>,
) -> AhnDittmarGallantQuadraticTermStructureAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let a0 = spec.floor_rate_alpha0.max_val(T::from_f64(0.0005));
    let x1 = spec.gaussian_state_x1;
    let x2 = spec.gaussian_state_x2;
    let psi = spec.quadratic_matrix_psi.max_val(T::from_f64(0.05));
    let kappa = spec.mean_reversion_kappa_q.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let b1 = T::from_f64(0.045);
    let b2 = T::from_f64(0.025);
    let quad_state = psi * (x1 * x1 + T::from_f64(0.6) * x2 * x2 + T::from_f64(0.3) * x1 * x2);
    let r_short = a0 + b1 * x1 + b2 * x2 + quad_state;

    let g1 = (one - (-kappa * tau).exp()) / (kappa * tau);
    let g2 = (one - (-two * kappa * tau).exp()) / (two * kappa * tau);

    let sigma_x = T::from_f64(0.14);
    let trace_term = psi * sigma_x * sigma_x * (one - g2) / (two * kappa);
    let convexity_drag = half * psi * sigma_x * sigma_x * tau * g2 * T::from_f64(0.35);
    let y_tau = a0 + (b1 * x1 + b2 * x2) * g1 + quad_state * g2 + trace_term - convexity_drag;

    let dy_dx1 = b1 * g1 + two * psi * x1 * g2 + T::from_f64(0.3) * psi * x2 * g2;
    let dy_dx2 = b2 * g1 + T::from_f64(1.2) * psi * x2 * g2 + T::from_f64(0.3) * psi * x1 * g2;
    let y_vol = sigma_x * (dy_dx1 * dy_dx1 + dy_dx2 * dy_dx2).sqrt();

    let bps = T::from_f64(10_000.0);
    AhnDittmarGallantQuadraticTermStructureAnalytics {
        instantaneous_short_rate_bps: r_short * bps,
        quadratic_zero_yield_bps: y_tau * bps,
        state_dependent_yield_vol_bps: y_vol * bps,
        quadratic_convexity_drag_bps: convexity_drag * bps,
    }
}

#[cfg(test)]
mod ahn_dittmar_gallant_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn adg_quadratic_term_structure_invariants_and_ad_parity() {
        let x0 = [0.012, 0.18, 0.11, 0.85, 0.34, 5.0];
        let mk = |v: [f64; 6]| AhnDittmarGallantQuadraticTermStructureSpec {
            floor_rate_alpha0: v[0],
            gaussian_state_x1: v[1],
            gaussian_state_x2: v[2],
            quadratic_matrix_psi: v[3],
            mean_reversion_kappa_q: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(&mk(x0));
        assert!(base.instantaneous_short_rate_bps > 400.0);
        assert!(base.quadratic_zero_yield_bps > 250.0);
        assert!(base.state_dependent_yield_vol_bps > 20.0);
        assert!(base.quadratic_convexity_drag_bps > 0.0);

        let ad = evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(
            &AhnDittmarGallantQuadraticTermStructureSpec {
                floor_rate_alpha0: Dual::<6>::variable(x0[0], 0),
                gaussian_state_x1: Dual::<6>::variable(x0[1], 1),
                gaussian_state_x2: Dual::<6>::variable(x0[2], 2),
                quadratic_matrix_psi: Dual::<6>::variable(x0[3], 3),
                mean_reversion_kappa_q: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &AhnDittmarGallantQuadraticTermStructureAnalytics<f64>| {
            a.quadratic_zero_yield_bps + a.state_dependent_yield_vol_bps
        };
        let ad_obj = ad.quadratic_zero_yield_bps + ad.state_dependent_yield_vol_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(&mk(xp)))
                    - obj(
                        &evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
