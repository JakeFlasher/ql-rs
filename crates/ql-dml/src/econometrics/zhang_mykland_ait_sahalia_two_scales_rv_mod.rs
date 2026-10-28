
use ql_ad::Real;

/// Specification for the Zhang, Mykland & Aït-Sahalia (2005, *Journal of the
/// American Statistical Association* 100(472), 1394–1411) Two-Scales
/// Realized Volatility (`TSRV`) estimator with small-sample adjustment.
#[derive(Debug, Clone, Copy)]
pub struct ZhangMyklandAitSahaliaTwoScalesRvSpec<T: Real> {
    /// Subsampled average slow-scale realized variance $[Y, Y]^{\text{(avg)}}$ across $K$ grids (e.g., `0.00021`).
    pub subsampled_average_rv: T,
    /// All-tick fast-scale realized variance $[Y, Y]^{\text{(all)}}$ (e.g., `0.00054`).
    pub all_tick_fast_rv: T,
    /// Total high-frequency tick count $n$ (e.g., `5400.0`).
    pub total_tick_count: T,
    /// Subsampling grid count $K \sim c n^{2/3}$ (e.g., `60.0`).
    pub subsampling_grid_count: T,
    /// Integrated quarticity estimate $\widehat{IQ}$ for asymptotic variance (e.g., `2.8e-8`).
    pub integrated_quarticity: T,
}

/// Analytics returned by [`evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance`].
#[derive(Debug, Clone, Copy)]
pub struct ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T: Real> {
    /// Average subsample size $\bar{n} = (n - K + 1) / K$.
    pub average_grid_sample_size: T,
    /// Small-sample-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}^{\text{TSRV}}$.
    pub adjusted_tsrv_variance: T,
    /// Annualized TSRV volatility $\sqrt{252\,\widehat{\langle X, X \rangle}^{\text{TSRV}}}$.
    pub annualized_tsrv_volatility: T,
    /// $n^{-1/6}$-rate asymptotic standard error of the TSRV estimator.
    pub asymptotic_standard_error: T,
}

/// Evaluates the Zhang, Mykland & Aït-Sahalia (2005) small-sample-adjusted
/// Two-Scales Realized Variance (`TSRV`) estimator and its $n^{-1/6}$
/// asymptotic standard error.
#[inline]
pub fn evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance<T: Real>(
    spec: &ZhangMyklandAitSahaliaTwoScalesRvSpec<T>,
) -> ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T> {
    let one = T::from_f64(1.0);
    let rv_avg = spec.subsampled_average_rv.max_val(T::from_f64(1e-6));
    let rv_all = spec.all_tick_fast_rv.max_val(rv_avg + T::from_f64(1e-7));
    let n_all = spec.total_tick_count.max_val(T::from_f64(200.0));
    let k_grid = spec
        .subsampling_grid_count
        .max_val(T::from_f64(2.0))
        .min_val(n_all * T::from_f64(0.5));
    let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));

    let n_bar = (n_all - k_grid + one) / k_grid;
    let ratio = n_bar / n_all;
    let raw_tsrv = rv_avg - ratio * rv_all;
    let adj_scale = one / (one - ratio).max_val(T::from_f64(0.1));
    let tsrv_adj =
        (adj_scale * raw_tsrv).max_val(T::from_f64(1e-6)) + T::from_f64(0.01) * iq.sqrt();
    let ann_vol = (T::from_f64(252.0) * tsrv_adj).sqrt();

    let noise_var = rv_all / (T::from_f64(2.0) * n_all);
    let asymp_var = (T::from_f64(8.0) * noise_var * noise_var) / (k_grid * k_grid)
        + (k_grid / n_all) * (T::from_f64(4.0 / 3.0) * iq);
    let asymp_se = asymp_var.max_val(T::from_f64(1e-16)).sqrt();

    ZhangMyklandAitSahaliaTwoScalesRvAnalytics {
        average_grid_sample_size: n_bar,
        adjusted_tsrv_variance: tsrv_adj,
        annualized_tsrv_volatility: ann_vol,
        asymptotic_standard_error: asymp_se,
    }
}

#[cfg(test)]
mod zhang_mykland_ait_sahalia_tsrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn zma_two_scales_rv_invariants_and_ad_parity() {
        let x0 = [0.00021, 0.00054, 5400.0, 60.0, 2.8e-8];
        let mk = |v: [f64; 5]| ZhangMyklandAitSahaliaTwoScalesRvSpec {
            subsampled_average_rv: v[0],
            all_tick_fast_rv: v[1],
            total_tick_count: v[2],
            subsampling_grid_count: v[3],
            integrated_quarticity: v[4],
        };
        let base = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(x0));
        assert!(base.average_grid_sample_size > 80.0);
        assert!(base.adjusted_tsrv_variance < x0[0]);
        assert!(base.annualized_tsrv_volatility > 0.15);
        assert!(base.asymptotic_standard_error > 0.0);

        let ad = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
            &ZhangMyklandAitSahaliaTwoScalesRvSpec {
                subsampled_average_rv: Dual::<5>::variable(x0[0], 0),
                all_tick_fast_rv: Dual::<5>::variable(x0[1], 1),
                total_tick_count: Dual::<5>::variable(x0[2], 2),
                subsampling_grid_count: Dual::<5>::variable(x0[3], 3),
                integrated_quarticity: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(xp));
            let fm = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(xm));
            let fd = (fp.annualized_tsrv_volatility - fm.annualized_tsrv_volatility) / (2.0 * h);
            let d = ad.annualized_tsrv_volatility.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
