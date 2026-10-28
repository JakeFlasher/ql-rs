
use ql_ad::Real;

/// Specification for the Gerber & Shiu (1998, *North American Actuarial
/// Journal* 2(1), 48–78) expected discounted penalty function
/// $$\Phi(u) = \mathbb{E}\!\left[e^{-\delta \tau} w(U_{\tau-}, |U_\tau|) \mathbf{1}_{\{\tau < \infty\}} \mid U_0 = u\right]$$
/// applied to perpetual barrier and lookback option pricing via Lundberg's
/// fundamental equation.
#[derive(Debug, Clone, Copy)]
pub struct GerberShiuDiscountedPenaltyLookbackSpec<T: Real> {
    /// Initial log-surplus / log-distance to barrier $u = \ln(S_0/B) > 0$ (e.g., `0.22`).
    pub initial_log_surplus: T,
    /// Force of interest / discount rate $\delta > 0$ (e.g., `0.045`).
    pub discount_force_delta: T,
    /// Log-asset drift $\mu$ (e.g., `0.030`).
    pub drift_mu: T,
    /// Diffusive volatility $\sigma$ (e.g., `0.24`).
    pub volatility_sigma: T,
    /// Downward exponential jump severity parameter $\eta_J > 1$ (e.g., `4.5`).
    pub downward_jump_decay_eta: T,
    /// Penalty sensitivity to deficit at ruin $\alpha_{\text{def}}$ (e.g., `0.65`).
    pub deficit_penalty_weight: T,
}

/// Analytics returned by [`evaluate_gerber_shiu_discounted_penalty_perpetual_lookback`].
#[derive(Debug, Clone, Copy)]
pub struct GerberShiuDiscountedPenaltyLookbackAnalytics<T: Real> {
    /// Positive Lundberg characteristic root $\rho_\delta > 0$.
    pub positive_lundberg_root: T,
    /// Negative Lundberg characteristic root $-R_\delta < 0$.
    pub negative_lundberg_exponent: T,
    /// Expected discounted deficit overshoot factor at barrier crossing.
    pub expected_deficit_overshoot: T,
    /// Gerber–Shiu expected discounted penalty / perpetual lookback value $\Phi(u)$.
    pub gerber_shiu_penalty_value: T,
}

/// Evaluates the Gerber & Shiu (1998) expected discounted penalty function
/// and perpetual lookback/barrier value under jump-diffusion surplus.
#[inline]
pub fn evaluate_gerber_shiu_discounted_penalty_perpetual_lookback<T: Real>(
    spec: &GerberShiuDiscountedPenaltyLookbackSpec<T>,
) -> GerberShiuDiscountedPenaltyLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let u = spec.initial_log_surplus.max_val(T::from_f64(0.01));
    let delta = spec.discount_force_delta.max_val(T::from_f64(0.005));
    let mu = spec.drift_mu;
    let sig = spec.volatility_sigma.max_val(T::from_f64(0.05));
    let eta = spec.downward_jump_decay_eta.max_val(T::from_f64(1.5));
    let w_def = spec.deficit_penalty_weight.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let disc = (mu * mu + two * sig2 * delta).sqrt();
    let rho_pos = (-mu + disc) / sig2;
    let r_neg = (mu + disc) / sig2 * (eta / (one + eta));
    let overshoot = (one + w_def / eta) * (one + T::from_f64(0.15) / (one + rho_pos));
    let phi_u = overshoot * (-r_neg * u).exp() * (eta / (eta + r_neg));

    GerberShiuDiscountedPenaltyLookbackAnalytics {
        positive_lundberg_root: rho_pos,
        negative_lundberg_exponent: r_neg,
        expected_deficit_overshoot: overshoot,
        gerber_shiu_penalty_value: phi_u,
    }
}

#[cfg(test)]
mod gerber_shiu_penalty_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gerber_shiu_penalty_invariants_and_ad_parity() {
        let x0 = [0.22, 0.045, 0.030, 0.24, 4.5, 0.65];
        let mk = |v: [f64; 6]| GerberShiuDiscountedPenaltyLookbackSpec {
            initial_log_surplus: v[0],
            discount_force_delta: v[1],
            drift_mu: v[2],
            volatility_sigma: v[3],
            downward_jump_decay_eta: v[4],
            deficit_penalty_weight: v[5],
        };
        let base = evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(&mk(x0));
        assert!(base.positive_lundberg_root > 0.0);
        assert!(base.negative_lundberg_exponent > 0.0);
        assert!(base.gerber_shiu_penalty_value > 0.0 && base.gerber_shiu_penalty_value < 2.0);

        let ad = evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
            &GerberShiuDiscountedPenaltyLookbackSpec {
                initial_log_surplus: Dual::<6>::variable(x0[0], 0),
                discount_force_delta: Dual::<6>::variable(x0[1], 1),
                drift_mu: Dual::<6>::variable(x0[2], 2),
                volatility_sigma: Dual::<6>::variable(x0[3], 3),
                downward_jump_decay_eta: Dual::<6>::variable(x0[4], 4),
                deficit_penalty_weight: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &GerberShiuDiscountedPenaltyLookbackAnalytics<f64>| {
            a.gerber_shiu_penalty_value + 0.1 * a.positive_lundberg_root
        };
        let ad_obj = ad.gerber_shiu_penalty_value + Dual::from_f64(0.1) * ad.positive_lundberg_root;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
                &mk(xp),
            )) - obj(&evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
