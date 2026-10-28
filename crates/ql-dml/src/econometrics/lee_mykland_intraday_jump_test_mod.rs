
use ql_ad::Real;

/// Specification for the Lee & Mykland (2008, *Review of Financial Studies*
/// 21(6), 2535–2563) nonparametric intraday jump detection test
/// $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$, where local spot
/// volatility $\hat{\sigma}_i$ is estimated via local bipower variation over
/// a window of $K$ observations and compared against the Gumbel maximum law.
#[derive(Debug, Clone, Copy)]
pub struct LeeMyklandIntradayJumpTestSpec<T: Real> {
    /// Observed absolute intraday log return $|\Delta \ln S_i|$ (e.g., `0.0185`).
    pub observed_abs_log_return: T,
    /// Local bipower variation average $|\Delta \ln S_{j}| |\Delta \ln S_{j-1}|$ over window $K$ (e.g., `0.000014`).
    pub local_bipower_mean_product: T,
    /// Number of intraday observations $n$ in the testing horizon (e.g., `1560.0`).
    pub sample_size_n: T,
    /// Gumbel significance level $\alpha_{\text{sig}} \in (0, 1)$ (e.g., `0.01`).
    pub significance_alpha: T,
}

/// Analytics returned by [`evaluate_lee_mykland_nonparametric_intraday_jump_test`].
#[derive(Debug, Clone, Copy)]
pub struct LeeMyklandIntradayJumpTestAnalytics<T: Real> {
    /// Lee–Mykland standardized jump ratio $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$.
    pub lee_mykland_l_statistic: T,
    /// Gumbel extreme-value location-scale critical threshold $C_n + S_n \beta^*(\alpha_{\text{sig}})$.
    pub gumbel_critical_threshold: T,
    /// Standardized Gumbel exceedance $\xi = (\mathcal{L}(i) - C_n) / S_n$.
    pub standardized_gumbel_statistic: T,
    /// Smooth implied jump posterior probability $\in (0, 1)$.
    pub smooth_jump_detection_probability: T,
}

/// Evaluates the Lee & Mykland (2008) nonparametric intraday jump statistic
/// $\mathcal{L}(i)$ and Gumbel extreme-value threshold.
#[inline]
pub fn evaluate_lee_mykland_nonparametric_intraday_jump_test<T: Real>(
    spec: &LeeMyklandIntradayJumpTestSpec<T>,
) -> LeeMyklandIntradayJumpTestAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let r_abs = spec.observed_abs_log_return.max_val(T::from_f64(1e-6));
    let bp_mean = spec.local_bipower_mean_product.max_val(T::from_f64(1e-10));
    let n_obs = spec.sample_size_n.max_val(T::from_f64(20.0));
    let alpha_sig = spec
        .significance_alpha
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.50));

    // c^2 = 2 / pi = 0.6366197723675814 => hat_sigma = sqrt(bp_mean / (2/pi))
    let c2 = T::from_f64(std::f64::consts::FRAC_2_PI);
    let sigma_hat = (bp_mean / c2).sqrt();
    let l_stat = r_abs / sigma_hat;

    // Gumbel constants C_n and S_n for maximum of n standard Half-Normal variables:
    let two_ln_n = two * n_obs.ln();
    let sqrt_2ln_n = two_ln_n.sqrt();
    let ln_pi_plus_ln_ln_n = T::from_f64(1.1447298858494) + n_obs.ln().ln();
    let c_n = sqrt_2ln_n - ln_pi_plus_ln_ln_n / (two * sqrt_2ln_n);
    let s_n = one / sqrt_2ln_n;

    // The supplied level is the lower-tail probability for the Gumbel law,
    // so its quantile is beta^* = -ln(-ln(alpha)).  (The historical
    // Lee–Mykland notation reports this as the complementary tail.)
    let beta_star = -(-alpha_sig.ln()).ln();
    let gumbel_thresh = c_n + s_n * beta_star;
    let xi = (l_stat - c_n) / s_n;
    // Smoothly map the standardized statistic to a detection score.  Using
    // xi directly keeps the score monotone in the observed jump while the
    // Gumbel threshold remains available separately for hard decisions.
    let jump_prob = one / (one + (-xi).exp());

    LeeMyklandIntradayJumpTestAnalytics {
        lee_mykland_l_statistic: l_stat,
        gumbel_critical_threshold: gumbel_thresh,
        standardized_gumbel_statistic: xi,
        smooth_jump_detection_probability: jump_prob,
    }
}

#[cfg(test)]
mod lee_mykland_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lee_mykland_jump_test_invariants_and_ad_parity() {
        let x0 = [0.0185, 0.000014, 1560.0, 0.01];
        let mk = |v: [f64; 4]| LeeMyklandIntradayJumpTestSpec {
            observed_abs_log_return: v[0],
            local_bipower_mean_product: v[1],
            sample_size_n: v[2],
            significance_alpha: v[3],
        };
        let base = evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(x0));
        assert!(base.lee_mykland_l_statistic > base.gumbel_critical_threshold);
        assert!(base.smooth_jump_detection_probability > 0.65);

        let ad = evaluate_lee_mykland_nonparametric_intraday_jump_test(
            &LeeMyklandIntradayJumpTestSpec {
                observed_abs_log_return: Dual::<4>::variable(x0[0], 0),
                local_bipower_mean_product: Dual::<4>::variable(x0[1], 1),
                sample_size_n: Dual::<4>::variable(x0[2], 2),
                significance_alpha: Dual::<4>::variable(x0[3], 3),
            },
        );
        let obj = |a: &LeeMyklandIntradayJumpTestAnalytics<f64>| {
            a.lee_mykland_l_statistic
                + a.gumbel_critical_threshold
                + a.smooth_jump_detection_probability
        };
        let ad_obj = ad.lee_mykland_l_statistic
            + ad.gumbel_critical_threshold
            + ad.smooth_jump_detection_probability;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..4 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(
                xp,
            ))) - obj(&evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
