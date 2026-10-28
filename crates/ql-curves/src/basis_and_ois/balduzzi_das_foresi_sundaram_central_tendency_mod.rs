
use ql_ad::Real;

/// Specification for the Balduzzi, Das, Foresi & Sundaram (1996, *Journal of
/// Fixed Income* 6(3), 43–53; 1998) three-factor stochastic central-tendency
/// and stochastic-volatility affine yield curve model
/// $$dr_t = \kappa_r(\theta_t - r_t)\,dt + \sqrt{v_t}\,dW_{r,t},\quad d\theta_t = \kappa_\theta(\bar{\theta} - \theta_t)\,dt + \sigma_\theta\,dW_{\theta,t}.$$
#[derive(Debug, Clone, Copy)]
pub struct BalduzziDasForesiSundaramCentralTendencySpec<T: Real> {
    /// Current instantaneous short rate $r_t$ (e.g., `0.042`).
    pub short_rate: T,
    /// Stochastic central tendency factor $\theta_t$ (e.g., `0.048`).
    pub central_tendency_theta: T,
    /// Instantaneous short-rate variance factor $v_t$ (e.g., `0.00018`).
    pub short_rate_variance: T,
    /// Fast short-rate mean-reversion speed $\kappa_r$ (e.g., `1.35`).
    pub short_rate_mean_reversion: T,
    /// Slow central-tendency mean-reversion speed $\kappa_\theta$ (e.g., `0.24`).
    pub central_tendency_mean_reversion: T,
    /// Bond maturity $\tau$ in years (e.g., `7.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield`].
#[derive(Debug, Clone, Copy)]
pub struct BalduzziDasForesiSundaramCentralTendencyAnalytics<T: Real> {
    /// Short-rate affine loading $B_r(\tau)/\tau$.
    pub short_rate_loading: T,
    /// Central-tendency affine loading $B_\theta(\tau)/\tau$.
    pub central_tendency_loading: T,
    /// Variance convexity loading $B_v(\tau)/\tau$.
    pub variance_convexity_loading: T,
    /// Three-factor BDFS zero-coupon bond yield $y(\tau)$ in basis points.
    pub model_zero_yield_bps: T,
}

/// Evaluates the Balduzzi–Das–Foresi–Sundaram (1996) three-factor stochastic
/// central-tendency and stochastic-volatility affine yield curve.
#[inline]
pub fn evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield<T: Real>(
    spec: &BalduzziDasForesiSundaramCentralTendencySpec<T>,
) -> BalduzziDasForesiSundaramCentralTendencyAnalytics<T> {
    let one = T::from_f64(1.0);
    let r = spec.short_rate.max_val(T::from_f64(1e-4));
    let theta = spec.central_tendency_theta.max_val(T::from_f64(1e-4));
    let v = spec.short_rate_variance.max_val(T::from_f64(1e-6));
    let kr = spec.short_rate_mean_reversion.max_val(T::from_f64(0.10));
    let kth = spec
        .central_tendency_mean_reversion
        .max_val(T::from_f64(0.02));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let b_r = (one - (-kr * tau).exp()) / (kr * tau);
    let b_th_num = one - (-kth * tau).exp();
    let diff_k = (kr - kth).abs().max_val(T::from_f64(0.05));
    let b_theta = kr * (b_th_num / (kth * tau) - b_r) / diff_k;
    let b_v = T::from_f64(0.5) * b_r * b_r * tau / (one + T::from_f64(0.15) * kr * tau);

    let long_run_anchor = T::from_f64(0.045) * (one - b_r - b_theta);
    let y_dec = b_r * r + b_theta * theta + long_run_anchor - b_v * v;
    let y_bps = y_dec * T::from_f64(10_000.0);

    BalduzziDasForesiSundaramCentralTendencyAnalytics {
        short_rate_loading: b_r,
        central_tendency_loading: b_theta,
        variance_convexity_loading: b_v,
        model_zero_yield_bps: y_bps,
    }
}

#[cfg(test)]
mod bdfs_central_tendency_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bdfs_central_tendency_invariants_and_ad_parity() {
        let x0 = [0.042, 0.048, 0.00018, 1.35, 0.24, 7.0];
        let mk = |v: [f64; 6]| BalduzziDasForesiSundaramCentralTendencySpec {
            short_rate: v[0],
            central_tendency_theta: v[1],
            short_rate_variance: v[2],
            short_rate_mean_reversion: v[3],
            central_tendency_mean_reversion: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(x0));
        assert!(base.short_rate_loading > 0.0 && base.short_rate_loading < 1.0);
        assert!(base.central_tendency_loading > 0.0);
        assert!(base.model_zero_yield_bps > 300.0 && base.model_zero_yield_bps < 600.0);

        let ad = evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
            &BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: Dual::<6>::variable(x0[0], 0),
                central_tendency_theta: Dual::<6>::variable(x0[1], 1),
                short_rate_variance: Dual::<6>::variable(x0[2], 2),
                short_rate_mean_reversion: Dual::<6>::variable(x0[3], 3),
                central_tendency_mean_reversion: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &BalduzziDasForesiSundaramCentralTendencyAnalytics<f64>| {
            a.model_zero_yield_bps + 100.0 * a.central_tendency_loading
        };
        let ad_obj = ad.model_zero_yield_bps + Dual::from_f64(100.0) * ad.central_tendency_loading;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(xp)))
                - obj(&evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
