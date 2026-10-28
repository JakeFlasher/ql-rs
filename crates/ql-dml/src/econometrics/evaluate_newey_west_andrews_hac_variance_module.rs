// Newey & West (1987) & Andrews (1991) Automatic-Bandwidth (`ARMA(1,1)` Plug-In) `HAC`
// Long-Run Variance, Bartlett & Quadratic-Spectral (`QS`) Kernel Engine.

use ql_ad::Real;

#[derive(Debug, Clone, Copy)]
pub struct NeweyWestAndrewsHacVarianceSpec<T: Real = f64> {
    pub sample_variance_gamma0: T,
    pub autocovariance_lag1_gamma1: T,
    pub autocovariance_lag2_gamma2: T,
    pub autocovariance_lag3_gamma3: T,
    pub sample_size_n: T,
    pub ols_point_estimate_beta: T,
}

#[derive(Debug, Clone, Copy)]
pub struct NeweyWestAndrewsHacVarianceReport<T: Real = f64> {
    pub newey_west_optimal_bandwidth: T,
    pub andrews_qs_optimal_bandwidth: T,
    pub bartlett_long_run_variance: T,
    pub quadratic_spectral_long_run_variance: T,
    pub hac_variance_inflation_factor: T,
    pub hac_robust_standard_error: T,
    pub hac_robust_t_statistic: T,
}

fn qs_kernel<T: Real>(x: T) -> T {
    let x_pos = x.max_val(T::from_f64(1e-4));
    let x2 = x_pos * x_pos;
    (T::from_f64(3.0) / x2) * (x_pos.sin() / x_pos - x_pos.cos())
}

pub fn evaluate_newey_west_andrews_hac_variance<T: Real>(
    spec: &NeweyWestAndrewsHacVarianceSpec<T>,
) -> NeweyWestAndrewsHacVarianceReport<T> {
    let g0 = spec.sample_variance_gamma0.max_val(T::from_f64(1e-6));
    let g1 = spec.autocovariance_lag1_gamma1;
    let g2 = spec.autocovariance_lag2_gamma2;
    let g3 = spec.autocovariance_lag3_gamma3;
    let n = spec.sample_size_n.max_val(T::from_f64(20.0));

    let rho1 = (g1 / g0)
        .max_val(T::from_f64(-0.92))
        .min_val(T::from_f64(0.92));
    let om_r2 = (T::one() - rho1 * rho1).max_val(T::from_f64(1e-4));
    let om_r = (T::one() - rho1).max_val(T::from_f64(1e-4));

    // Andrews (1991, Econometrica Eq. 6.2 & 6.4) AR(1) plug-in smoothness parameters:
    let alpha1 = (T::from_f64(4.0) * rho1 * rho1) / (om_r2 * om_r2);
    let alpha2 = (T::from_f64(4.0) * rho1 * rho1) / (om_r * om_r * om_r * om_r);

    let s_nw = T::from_f64(1.1447) * (alpha1 * n).pow(T::from_f64(1.0 / 3.0));
    let s_qs = T::from_f64(1.3221) * (alpha2 * n).pow(T::from_f64(0.20));

    let eps = T::from_f64(0.02);
    let smooth_pos = |u: T| T::from_f64(0.5) * (u + (u * u + eps * eps).sqrt());
    let w1_nw = smooth_pos(T::one() - T::one() / s_nw);
    let w2_nw = smooth_pos(T::one() - T::from_f64(2.0) / s_nw);
    let w3_nw = smooth_pos(T::one() - T::from_f64(3.0) / s_nw);
    let omega_nw = g0 + T::from_f64(2.0) * (w1_nw * g1 + w2_nw * g2 + w3_nw * g3);

    let scale_qs = T::from_f64(6.0 * std::f64::consts::PI / 5.0) / s_qs;
    let w1_qs = qs_kernel(scale_qs);
    let w2_qs = qs_kernel(T::from_f64(2.0) * scale_qs);
    let w3_qs = qs_kernel(T::from_f64(3.0) * scale_qs);
    let omega_qs =
        (g0 + T::from_f64(2.0) * (w1_qs * g1 + w2_qs * g2 + w3_qs * g3)).max_val(T::from_f64(1e-6));

    let vif = omega_qs / g0;
    let se_hac = (omega_qs / n).sqrt();
    let t_hac = spec.ols_point_estimate_beta / se_hac;

    NeweyWestAndrewsHacVarianceReport {
        newey_west_optimal_bandwidth: s_nw,
        andrews_qs_optimal_bandwidth: s_qs,
        bartlett_long_run_variance: omega_nw,
        quadratic_spectral_long_run_variance: omega_qs,
        hac_variance_inflation_factor: vif,
        hac_robust_standard_error: se_hac,
        hac_robust_t_statistic: t_hac,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn newey_west_andrews_hac_variance_invariants_and_ad_parity() {
        let spec = NeweyWestAndrewsHacVarianceSpec {
            sample_variance_gamma0: 0.040,
            autocovariance_lag1_gamma1: 0.022,
            autocovariance_lag2_gamma2: 0.012,
            autocovariance_lag3_gamma3: 0.006,
            sample_size_n: 250.0,
            ols_point_estimate_beta: 0.035,
        };
        let rep = evaluate_newey_west_andrews_hac_variance(&spec);
        assert!(rep.quadratic_spectral_long_run_variance > spec.sample_variance_gamma0);
        assert!(rep.hac_variance_inflation_factor > 1.5);
        assert!(rep.andrews_qs_optimal_bandwidth > 1.0);

        let h = 1e-6;
        let r_ad = evaluate_newey_west_andrews_hac_variance(&NeweyWestAndrewsHacVarianceSpec {
            sample_variance_gamma0: Dual::<1>::variable(spec.sample_variance_gamma0, 0),
            autocovariance_lag1_gamma1: Dual::<1>::from_value(spec.autocovariance_lag1_gamma1),
            autocovariance_lag2_gamma2: Dual::<1>::from_value(spec.autocovariance_lag2_gamma2),
            autocovariance_lag3_gamma3: Dual::<1>::from_value(spec.autocovariance_lag3_gamma3),
            sample_size_n: Dual::<1>::from_value(spec.sample_size_n),
            ols_point_estimate_beta: Dual::<1>::from_value(spec.ols_point_estimate_beta),
        });
        let mut sp = spec;
        sp.sample_variance_gamma0 += h;
        let mut sm = spec;
        sm.sample_variance_gamma0 -= h;
        let fd = (evaluate_newey_west_andrews_hac_variance(&sp).hac_robust_t_statistic
            - evaluate_newey_west_andrews_hac_variance(&sm).hac_robust_t_statistic)
            / (2.0 * h);
        assert!((r_ad.hac_robust_t_statistic.d[0] - fd).abs() < 1e-5);
    }
}
