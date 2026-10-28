
use ql_ad::Real;

/// Specification for the Aït-Sahalia, Karaman & Mancini (2020, *Journal of
/// Econometrics* 219(1), 204–226) two-factor stochastic volatility and jump
/// variance-swap term structure and horizon-dependent variance risk premium
/// decomposition.
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaKaramanManciniVarSwapTermSpec<T: Real> {
    /// Short-horizon diffusive variance factor $v_{1,t}$ (e.g., `0.036`).
    pub fast_variance_factor: T,
    /// Long-horizon persistent variance factor $v_{2,t}$ (e.g., `0.044`).
    pub slow_variance_factor: T,
    /// Risk-neutral jump variance intensity $\lambda^{\mathbb{Q}} \mu_J^2$ (e.g., `0.014`).
    pub risk_neutral_jump_variance: T,
    /// Fast factor risk-neutral mean-reversion speed $\kappa_1^{\mathbb{Q}}$ (e.g., `4.8`).
    pub fast_mean_reversion_q: T,
    /// Slow factor risk-neutral mean-reversion speed $\kappa_2^{\mathbb{Q}}$ (e.g., `0.55`).
    pub slow_mean_reversion_q: T,
    /// Variance swap maturity $\tau$ in years (e.g., `0.50`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_karaman_mancini_varswap_term_structure`].
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaKaramanManciniVarSwapTermAnalytics<T: Real> {
    /// Model variance swap strike $VS_t(\tau)$ at horizon $\tau$.
    pub variance_swap_strike: T,
    /// Physical expected integrated variance $\mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub physical_expected_variance: T,
    /// Horizon-dependent variance risk premium $VRP_t(\tau) = VS_t(\tau) - \mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub term_variance_risk_premium: T,
    /// Share of variance risk premium attributable to tail jump risk.
    pub jump_vrp_share: T,
}

/// Evaluates the Aït-Sahalia, Karaman & Mancini (2020) two-factor + jump
/// variance swap term structure and variance risk premium decomposition.
#[inline]
pub fn evaluate_ait_sahalia_karaman_mancini_varswap_term_structure<T: Real>(
    spec: &AitSahaliaKaramanManciniVarSwapTermSpec<T>,
) -> AitSahaliaKaramanManciniVarSwapTermAnalytics<T> {
    let one = T::from_f64(1.0);
    let v1 = spec.fast_variance_factor.max_val(T::from_f64(1e-4));
    let v2 = spec.slow_variance_factor.max_val(T::from_f64(1e-4));
    let j_q = spec.risk_neutral_jump_variance.max_val(T::from_f64(1e-5));
    let k1_q = spec.fast_mean_reversion_q.max_val(T::from_f64(0.2));
    let k2_q = spec.slow_mean_reversion_q.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(1.0 / 12.0));

    let b1_q = (one - (-k1_q * tau).exp()) / (k1_q * tau);
    let b2_q = (one - (-k2_q * tau).exp()) / (k2_q * tau);
    let theta_q = T::from_f64(0.048);

    let vs_strike =
        b1_q * v1 + b2_q * v2 + (one - T::from_f64(0.5) * (b1_q + b2_q)) * theta_q + j_q;

    let k1_p = k1_q * T::from_f64(1.35);
    let k2_p = k2_q * T::from_f64(1.45);
    let b1_p = (one - (-k1_p * tau).exp()) / (k1_p * tau);
    let b2_p = (one - (-k2_p * tau).exp()) / (k2_p * tau);
    let theta_p = T::from_f64(0.032);
    let j_p = j_q * T::from_f64(0.38);

    let phys_var = b1_p * v1 + b2_p * v2 + (one - T::from_f64(0.5) * (b1_p + b2_p)) * theta_p + j_p;
    let vrp = vs_strike - phys_var;
    let jump_vrp = j_q - j_p;
    let jump_share = jump_vrp / vrp.abs().max_val(T::from_f64(1e-5));

    AitSahaliaKaramanManciniVarSwapTermAnalytics {
        variance_swap_strike: vs_strike,
        physical_expected_variance: phys_var,
        term_variance_risk_premium: vrp,
        jump_vrp_share: jump_share,
    }
}

#[cfg(test)]
mod akm_varswap_term_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn akm_varswap_term_invariants_and_ad_parity() {
        let x0 = [0.036, 0.044, 0.014, 4.8, 0.55, 0.50];
        let mk = |v: [f64; 6]| AitSahaliaKaramanManciniVarSwapTermSpec {
            fast_variance_factor: v[0],
            slow_variance_factor: v[1],
            risk_neutral_jump_variance: v[2],
            fast_mean_reversion_q: v[3],
            slow_mean_reversion_q: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(&mk(x0));
        assert!(base.variance_swap_strike > base.physical_expected_variance);
        assert!(base.term_variance_risk_premium > 0.0);
        assert!(base.jump_vrp_share > 0.0);

        let ad = evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
            &AitSahaliaKaramanManciniVarSwapTermSpec {
                fast_variance_factor: Dual::<6>::variable(x0[0], 0),
                slow_variance_factor: Dual::<6>::variable(x0[1], 1),
                risk_neutral_jump_variance: Dual::<6>::variable(x0[2], 2),
                fast_mean_reversion_q: Dual::<6>::variable(x0[3], 3),
                slow_mean_reversion_q: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &AitSahaliaKaramanManciniVarSwapTermAnalytics<f64>| {
            a.variance_swap_strike + a.term_variance_risk_premium
        };
        let ad_obj = ad.variance_swap_strike + ad.term_variance_risk_premium;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(&mk(xp)))
                - obj(&evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
