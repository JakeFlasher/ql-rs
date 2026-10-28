
use ql_ad::Real;

/// Specification for the Podolskij & Vetter (2009, *Bernoulli* 15(3),
/// 634–668) Modulated Bipower Variation ($MBV(Y, r, l)_n$) estimator,
/// achieving simultaneously jump-robust and market-microstructure-noise-robust
/// estimation of integrated volatility at the optimal $n^{1/4}$ convergence rate.
#[derive(Debug, Clone, Copy)]
pub struct PodolskijVetterModulatedBipowerSpec<T: Real> {
    /// Raw pre-averaged adjacent return product $\overline{MBV}_{\text{raw}}$ (e.g., `0.00024`).
    pub raw_preaveraged_bipower: T,
    /// High-frequency microstructure noise variance $\omega^2$ (e.g., `4.5e-8`).
    pub microstructure_noise_variance: T,
    /// Total observation tick count $n$ (e.g., `6400.0`).
    pub sample_size_n: T,
    /// Pre-averaging block tuning parameter $\theta \in (0.2, 2.0)$ where $k_n = \lfloor \theta \sqrt{n} \rfloor$ (e.g., `0.65`).
    pub block_tuning_theta: T,
    /// Integrated quarticity $\int_0^1 \sigma_s^4\,ds$ (e.g., `3.2e-8`).
    pub integrated_quarticity: T,
}

/// Analytics returned by [`evaluate_podolskij_vetter_modulated_bipower_variation`].
#[derive(Debug, Clone, Copy)]
pub struct PodolskijVetterModulatedBipowerAnalytics<T: Real> {
    /// Bias-corrected Modulated Bipower Variation $\widehat{IV}_{\text{MBV}}$ of daily integrated variance.
    pub bias_corrected_mbv_variance: T,
    /// Annualized jump-and-noise-robust volatility $\sqrt{252 \cdot \widehat{IV}_{\text{MBV}}}$.
    pub annualized_mbv_volatility: T,
    /// Microstructure-noise bias correction term $\frac{\psi_1}{\theta^2 \psi_2} \hat{\omega}^2$.
    pub noise_bias_correction: T,
    /// Asymptotic standard error at $n^{-1/4}$ convergence rate.
    pub asymptotic_standard_error: T,
}

/// Evaluates the Podolskij & Vetter (2009) Modulated Bipower Variation (MBV)
/// jump- and noise-robust integrated volatility estimator.
#[inline]
pub fn evaluate_podolskij_vetter_modulated_bipower_variation<T: Real>(
    spec: &PodolskijVetterModulatedBipowerSpec<T>,
) -> PodolskijVetterModulatedBipowerAnalytics<T> {
    let raw_mbv = spec.raw_preaveraged_bipower.max_val(T::from_f64(1e-6));
    let omega2 = spec
        .microstructure_noise_variance
        .max_val(T::from_f64(1e-10));
    let n = spec.sample_size_n.max_val(T::from_f64(100.0));
    let theta = spec.block_tuning_theta.max_val(T::from_f64(0.15));
    let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-10));

    // Standard triangular kernel constants: psi_1 = 1, psi_2 = 1/12 => psi_1 / psi_2 = 12
    let psi_ratio = T::from_f64(12.0);
    let bias_corr = (psi_ratio / (theta * theta)) * omega2;
    let mbv_var = (raw_mbv - bias_corr).max_val(T::from_f64(1e-6));
    let ann_vol = (mbv_var * T::from_f64(252.0)).sqrt();

    // Asymptotic variance at n^{-1/2} (std error at n^{-1/4})
    let n_sqrt = n.sqrt();
    let asymp_var = (T::from_f64(2.61) * theta * iq
        + T::from_f64(24.0) * (mbv_var * omega2) / theta
        + T::from_f64(144.0) * omega2 * omega2 / (theta * theta * theta))
        / n_sqrt;
    let asymp_se = asymp_var.sqrt();

    PodolskijVetterModulatedBipowerAnalytics {
        bias_corrected_mbv_variance: mbv_var,
        annualized_mbv_volatility: ann_vol,
        noise_bias_correction: bias_corr,
        asymptotic_standard_error: asymp_se,
    }
}

#[cfg(test)]
mod podolskij_vetter_mbv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pv_modulated_bipower_invariants_and_ad_parity() {
        let x0 = [0.00024, 4.5e-8, 6400.0, 0.65, 3.2e-8];
        let mk = |v: [f64; 5]| PodolskijVetterModulatedBipowerSpec {
            raw_preaveraged_bipower: v[0],
            microstructure_noise_variance: v[1],
            sample_size_n: v[2],
            block_tuning_theta: v[3],
            integrated_quarticity: v[4],
        };
        let base = evaluate_podolskij_vetter_modulated_bipower_variation(&mk(x0));
        assert!(base.bias_corrected_mbv_variance > 0.0);
        assert!(base.annualized_mbv_volatility > 0.15 && base.annualized_mbv_volatility < 0.35);
        assert!(base.asymptotic_standard_error > 0.0);

        let ad = evaluate_podolskij_vetter_modulated_bipower_variation(
            &PodolskijVetterModulatedBipowerSpec {
                raw_preaveraged_bipower: Dual::<5>::variable(x0[0], 0),
                microstructure_noise_variance: Dual::<5>::variable(x0[1], 1),
                sample_size_n: Dual::<5>::variable(x0[2], 2),
                block_tuning_theta: Dual::<5>::variable(x0[3], 3),
                integrated_quarticity: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &PodolskijVetterModulatedBipowerAnalytics<f64>| {
            a.annualized_mbv_volatility + 1000.0 * a.asymptotic_standard_error
        };
        let ad_obj =
            ad.annualized_mbv_volatility + Dual::from_f64(1000.0) * ad.asymptotic_standard_error;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_podolskij_vetter_modulated_bipower_variation(&mk(
                xp,
            ))) - obj(&evaluate_podolskij_vetter_modulated_bipower_variation(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
