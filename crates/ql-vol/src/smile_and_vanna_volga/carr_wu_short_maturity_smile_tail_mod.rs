
use ql_ad::Real;

/// Specification for the Carr & Wu (2003, *Journal of Finance* 58(6),
/// 2581–2610) short-maturity OTM option tail-type identification model
/// ("What Type of Process Underlies Options? A Simple Robust Test"),
/// distinguishing diffusive $O(e^{-c/T})$ vs. jump $O(T)$ OTM option decay.
#[derive(Debug, Clone, Copy)]
pub struct CarrWuShortMaturitySmileTailSpec<T: Real> {
    /// Instantaneous continuous diffusive volatility $\sigma_c > 0$ (e.g., `0.17`).
    pub continuous_diffusive_vol: T,
    /// Jump arrival intensity $\lambda_J > 0$ (e.g., `1.15`).
    pub jump_arrival_intensity: T,
    /// Mean negative jump size $\mu_J < 0$ (e.g., `-0.085`).
    pub mean_jump_size: T,
    /// Out-of-the-money log-moneyness $|k| = |\ln(K/F)| > 0$ (e.g., `0.10`).
    pub otm_log_moneyness: T,
    /// Short time to maturity $T$ in years (e.g., `0.04`).
    pub short_maturity_years: T,
}

/// Analytics returned by [`evaluate_carr_wu_short_maturity_smile_tail_type`].
#[derive(Debug, Clone, Copy)]
pub struct CarrWuShortMaturitySmileTailAnalytics<T: Real> {
    /// Time-normalized OTM option value $P_{\text{OTM}}(k, T) / (F \cdot T)$.
    pub normalized_otm_option_over_t: T,
    /// Log-time decay slope $\partial \ln(P_{\text{OTM}}/T) / \partial \ln T$ ($\to 0$ when jump-dominated).
    pub log_time_decay_exponent: T,
    /// Short-maturity implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub short_maturity_implied_vol: T,
    /// Jump-tail share of total short-maturity OTM option value.
    pub jump_tail_dominance_share: T,
}

/// Evaluates the Carr & Wu (2003) short-maturity OTM option scaling $P/T$,
/// log-time decay exponent, and implied volatility wing.
#[inline]
pub fn evaluate_carr_wu_short_maturity_smile_tail_type<T: Real>(
    spec: &CarrWuShortMaturitySmileTailSpec<T>,
) -> CarrWuShortMaturitySmileTailAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let sig_c = spec.continuous_diffusive_vol.max_val(T::from_f64(0.02));
    let lam_j = spec.jump_arrival_intensity.max_val(T::from_f64(0.01));
    let mu_j = spec.mean_jump_size.abs().max_val(T::from_f64(0.01));
    let k_otm = spec.otm_log_moneyness.abs().max_val(T::from_f64(0.01));
    let t_mat = spec.short_maturity_years.max_val(T::from_f64(0.002));

    // Diffusive OTM price / T decays exponentially: ~ exp(-k^2 / (2 * sig_c^2 * T))
    let z2 = k_otm * k_otm / (sig_c * sig_c * t_mat);
    let diff_over_t =
        T::from_f64(0.39894228) * (sig_c / (k_otm * (one + z2).sqrt())) * (-half * z2).exp();

    // Jump OTM price / T converges to the Levy tail integral > 0 as T -> 0
    let jump_over_t = lam_j * mu_j * (-k_otm / mu_j).exp() * T::from_f64(0.45);
    let total_over_t = diff_over_t + jump_over_t;
    let jump_share = jump_over_t / total_over_t.max_val(T::from_f64(1e-8));

    // Pure diffusion has d ln(P/T)/d ln T = +z^2/2 - 0.5 >> 0; pure jump has 0
    let diff_slope = half * z2;
    let decay_exp = (one - jump_share) * diff_slope;

    let imp_vol = (sig_c * sig_c
        + lam_j * mu_j * mu_j * (one + k_otm / (mu_j * (one + t_mat * T::from_f64(4.0)))))
    .sqrt();

    CarrWuShortMaturitySmileTailAnalytics {
        normalized_otm_option_over_t: total_over_t,
        log_time_decay_exponent: decay_exp,
        short_maturity_implied_vol: imp_vol,
        jump_tail_dominance_share: jump_share,
    }
}

#[cfg(test)]
mod carr_wu_short_maturity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carr_wu_short_maturity_smile_invariants_and_ad_parity() {
        let x0 = [0.17, 1.15, -0.085, 0.10, 0.04];
        let mk = |v: [f64; 5]| CarrWuShortMaturitySmileTailSpec {
            continuous_diffusive_vol: v[0],
            jump_arrival_intensity: v[1],
            mean_jump_size: v[2],
            otm_log_moneyness: v[3],
            short_maturity_years: v[4],
        };
        let base = evaluate_carr_wu_short_maturity_smile_tail_type(&mk(x0));
        assert!(base.normalized_otm_option_over_t > 0.01);
        assert!(base.jump_tail_dominance_share > 0.50);
        assert!(base.short_maturity_implied_vol > 0.17);

        let ad =
            evaluate_carr_wu_short_maturity_smile_tail_type(&CarrWuShortMaturitySmileTailSpec {
                continuous_diffusive_vol: Dual::<5>::variable(x0[0], 0),
                jump_arrival_intensity: Dual::<5>::variable(x0[1], 1),
                mean_jump_size: Dual::<5>::variable(x0[2], 2),
                otm_log_moneyness: Dual::<5>::variable(x0[3], 3),
                short_maturity_years: Dual::<5>::variable(x0[4], 4),
            });
        let obj = |a: &CarrWuShortMaturitySmileTailAnalytics<f64>| {
            100.0 * a.normalized_otm_option_over_t
                + 10.0 * a.short_maturity_implied_vol
                + a.log_time_decay_exponent
        };
        let ad_obj = Dual::from_f64(100.0) * ad.normalized_otm_option_over_t
            + Dual::from_f64(10.0) * ad.short_maturity_implied_vol
            + ad.log_time_decay_exponent;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_carr_wu_short_maturity_smile_tail_type(&mk(xp)))
                - obj(&evaluate_carr_wu_short_maturity_smile_tail_type(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
