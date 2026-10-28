
use ql_ad::Real;

/// Specification for the Bekaert, Cho & Moreno (2010, *Journal of Money,
/// Credit and Banking* 42(1), 33–62) structural New Keynesian macro-finance
/// affine yield curve model with a time-varying inflation target $\pi_t^*$,
/// IS output gap $y_t$, and forward-looking Taylor rule.
#[derive(Debug, Clone, Copy)]
pub struct BekaertChoMorenoNewKeynesianYieldSpec<T: Real> {
    /// Central bank shifting inflation target $\pi_t^*$ (e.g., `0.024`).
    pub shifting_inflation_target: T,
    /// Current inflation gap $\pi_t - \pi_t^*$ (e.g., `0.008`).
    pub inflation_gap: T,
    /// IS real output gap $y_t$ (e.g., `0.011`).
    pub output_gap: T,
    /// Taylor-rule policy inertia $\rho_i \in (0, 1)$ (e.g., `0.78`).
    pub policy_rate_smoothing_rho: T,
    /// Inflation-target persistence parameter $\phi_{\pi^*} \in (0, 1)$ (e.g., `0.985`).
    pub target_persistence_phi: T,
    /// Bond maturity $\tau$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield`].
#[derive(Debug, Clone, Copy)]
pub struct BekaertChoMorenoNewKeynesianYieldAnalytics<T: Real> {
    /// Implied New Keynesian policy short rate $i_t$ in basis points.
    pub implied_policy_short_rate_bps: T,
    /// Long-end loading on the shifting inflation target $B_{\pi^*}(\tau)$.
    pub inflation_target_loading: T,
    /// Cyclical macro-gap slope contribution in basis points.
    pub cyclical_macro_slope_bps: T,
    /// Structural New Keynesian zero-coupon yield $y_t(\tau)$ in basis points.
    pub model_zero_yield_bps: T,
}

/// Evaluates the Bekaert, Cho & Moreno (2010) New Keynesian macro-finance
/// affine yield curve with endogenous shifting inflation target.
#[inline]
pub fn evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield<T: Real>(
    spec: &BekaertChoMorenoNewKeynesianYieldSpec<T>,
) -> BekaertChoMorenoNewKeynesianYieldAnalytics<T> {
    let one = T::from_f64(1.0);
    let pi_star = spec.shifting_inflation_target.max_val(T::from_f64(0.002));
    let pi_gap = spec.inflation_gap;
    let y_gap = spec.output_gap;
    let rho_i = spec
        .policy_rate_smoothing_rho
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let phi_star = spec
        .target_persistence_phi
        .max_val(T::from_f64(0.80))
        .min_val(T::from_f64(0.999));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let r_nat = T::from_f64(0.015);
    // Forward-looking Taylor rule short rate
    let i_short = r_nat
        + pi_star
        + (one - rho_i) * (T::from_f64(1.65) * pi_gap + T::from_f64(0.55) * y_gap)
        + rho_i * (T::from_f64(0.85) * pi_gap + T::from_f64(0.35) * y_gap);

    let k_star = (one - phi_star).max_val(T::from_f64(1e-4)) * T::from_f64(4.0);
    let b_star = (one - (-k_star * tau).exp()) / (k_star * tau);

    let k_cyc = (one - rho_i) * T::from_f64(2.2);
    let b_cyc = (one - (-k_cyc * tau).exp()) / (k_cyc * tau);

    let cyc_component = (b_cyc - one) * (T::from_f64(1.25) * pi_gap + T::from_f64(0.45) * y_gap);
    let tp_component = T::from_f64(0.0012) * tau * b_star * (one + T::from_f64(8.0) * pi_star);
    let y_tau = r_nat + b_star * pi_star + b_cyc * (i_short - r_nat - pi_star) + tp_component;

    let bps = T::from_f64(10_000.0);
    BekaertChoMorenoNewKeynesianYieldAnalytics {
        implied_policy_short_rate_bps: i_short * bps,
        inflation_target_loading: b_star,
        cyclical_macro_slope_bps: cyc_component * bps,
        model_zero_yield_bps: y_tau * bps,
    }
}

#[cfg(test)]
mod bekaert_cho_moreno_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bcm_new_keynesian_yield_invariants_and_ad_parity() {
        let x0 = [0.024, 0.008, 0.011, 0.78, 0.985, 10.0];
        let mk = |v: [f64; 6]| BekaertChoMorenoNewKeynesianYieldSpec {
            shifting_inflation_target: v[0],
            inflation_gap: v[1],
            output_gap: v[2],
            policy_rate_smoothing_rho: v[3],
            target_persistence_phi: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(&mk(x0));
        assert!(base.implied_policy_short_rate_bps > 350.0);
        assert!(base.inflation_target_loading > 0.70 && base.inflation_target_loading < 1.0);
        assert!(base.model_zero_yield_bps > 300.0);

        let ad = evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(
            &BekaertChoMorenoNewKeynesianYieldSpec {
                shifting_inflation_target: Dual::<6>::variable(x0[0], 0),
                inflation_gap: Dual::<6>::variable(x0[1], 1),
                output_gap: Dual::<6>::variable(x0[2], 2),
                policy_rate_smoothing_rho: Dual::<6>::variable(x0[3], 3),
                target_persistence_phi: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &BekaertChoMorenoNewKeynesianYieldAnalytics<f64>| {
            a.model_zero_yield_bps + a.cyclical_macro_slope_bps
        };
        let ad_obj = ad.model_zero_yield_bps + ad.cyclical_macro_slope_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(&mk(xp)))
                    - obj(
                        &evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
