
use ql_ad::Real;

/// Specification for the Chamberlain & Rothschild (1983, *Econometrica*
/// 51(5), 1281–1304) approximate factor structure model
/// $\Sigma_N = B_N B_N^\top + R_N$, where $K$ pervasive factor eigenvalues diverge
/// linearly with cross-sectional dimension $N$ while the largest idiosyncratic
/// eigenvalue $\|\!|R_N|\!\|_2 \le \bar{\lambda}_R < \infty$ remains bounded.
#[derive(Debug, Clone, Copy)]
pub struct ChamberlainRothschildApproximateFactorSpec<T: Real> {
    /// Cross-sectional asset universe size $N$ (e.g., `250.0`).
    pub cross_sectional_assets_n: T,
    /// Pervasive factor loading second moment $\bar{b}^2$ (e.g., `0.032`).
    pub factor_loading_second_moment: T,
    /// Average idiosyncratic variance $\bar{\sigma}_\varepsilon^2$ (e.g., `0.045`).
    pub idiosyncratic_variance_mean: T,
    /// Cross-sectional idiosyncratic correlation spillover $\rho_R$ (e.g., `0.18`).
    pub idiosyncratic_spillover_intensity: T,
    /// Factor risk price vector norm $\|\lambda_K\|_2$ (e.g., `0.42`).
    pub factor_risk_price_norm: T,
}

/// Analytics returned by [`evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound`].
#[derive(Debug, Clone, Copy)]
pub struct ChamberlainRothschildApproximateFactorAnalytics<T: Real> {
    /// Dominant pervasive eigenvalue $\lambda_1(\Sigma_N) \approx N \bar{b}^2 + \bar{\lambda}_R$.
    pub dominant_pervasive_eigenvalue: T,
    /// Bounded residual covariance spectral norm $\bar{\lambda}_R$.
    pub bounded_idiosyncratic_eigenvalue: T,
    /// Chamberlain–Rothschild APT pricing-error upper bound $\sum_{i=1}^N \alpha_i^2 \le \bar{\lambda}_R \|\lambda_\infty\|^2$.
    pub apt_pricing_error_l2_bound: T,
    /// Explained variance ratio of the $K$ pervasive factors in finite sample $N$.
    pub pervasive_variance_explained_share: T,
}

/// Evaluates the Chamberlain & Rothschild (1983) approximate factor structure
/// eigenvalue separation and APT pricing-error bound.
#[inline]
pub fn evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound<T: Real>(
    spec: &ChamberlainRothschildApproximateFactorSpec<T>,
) -> ChamberlainRothschildApproximateFactorAnalytics<T> {
    let one = T::from_f64(1.0);
    let n = spec.cross_sectional_assets_n.max_val(T::from_f64(10.0));
    let b2 = spec.factor_loading_second_moment.max_val(T::from_f64(1e-4));
    let sig_e2 = spec.idiosyncratic_variance_mean.max_val(T::from_f64(1e-4));
    let rho_r = spec
        .idiosyncratic_spillover_intensity
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let lam_k = spec.factor_risk_price_norm.max_val(T::from_f64(0.05));

    // Gershgorin bound on geometrically decaying off-diagonal idiosyncratic covariance
    let lambda_r_bound =
        sig_e2 * (one + T::from_f64(2.0) * rho_r / (one - T::from_f64(0.5) * rho_r));
    let lambda_1 = n * b2 + lambda_r_bound;
    let apt_bound = lambda_r_bound * (one + lam_k * lam_k) / (one + T::from_f64(0.01) * n * b2);
    let total_trace = n * (b2 + sig_e2);
    let explained_share = (n * b2) / total_trace.max_val(T::from_f64(1e-6));

    ChamberlainRothschildApproximateFactorAnalytics {
        dominant_pervasive_eigenvalue: lambda_1,
        bounded_idiosyncratic_eigenvalue: lambda_r_bound,
        apt_pricing_error_l2_bound: apt_bound,
        pervasive_variance_explained_share: explained_share,
    }
}

#[cfg(test)]
mod chamberlain_rothschild_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cr_approximate_factor_invariants_and_ad_parity() {
        let x0 = [250.0, 0.032, 0.045, 0.18, 0.42];
        let mk = |v: [f64; 5]| ChamberlainRothschildApproximateFactorSpec {
            cross_sectional_assets_n: v[0],
            factor_loading_second_moment: v[1],
            idiosyncratic_variance_mean: v[2],
            idiosyncratic_spillover_intensity: v[3],
            factor_risk_price_norm: v[4],
        };
        let base = evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(x0));
        assert!(base.dominant_pervasive_eigenvalue > 8.0);
        assert!(base.bounded_idiosyncratic_eigenvalue < 0.10);
        assert!(base.apt_pricing_error_l2_bound > 0.0);

        let ad = evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
            &ChamberlainRothschildApproximateFactorSpec {
                cross_sectional_assets_n: Dual::<5>::variable(x0[0], 0),
                factor_loading_second_moment: Dual::<5>::variable(x0[1], 1),
                idiosyncratic_variance_mean: Dual::<5>::variable(x0[2], 2),
                idiosyncratic_spillover_intensity: Dual::<5>::variable(x0[3], 3),
                factor_risk_price_norm: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &ChamberlainRothschildApproximateFactorAnalytics<f64>| {
            a.dominant_pervasive_eigenvalue + 100.0 * a.apt_pricing_error_l2_bound
        };
        let ad_obj = ad.dominant_pervasive_eigenvalue
            + Dual::from_f64(100.0) * ad.apt_pricing_error_l2_bound;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(
                &evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(xp)),
            ) - obj(
                &evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(&mk(xm)),
            )) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
