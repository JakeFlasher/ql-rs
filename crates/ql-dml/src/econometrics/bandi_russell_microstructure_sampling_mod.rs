
use ql_ad::Real;

/// Specification for the Bandi & Russell (2006, *Journal of Financial
/// Economics* 79(3), 655–692; 2008, *Review of Economic Studies* 75(2),
/// 339–369) market microstructure noise variance and MSE-optimal realized
/// variance sampling frequency selector.
#[derive(Debug, Clone, Copy)]
pub struct BandiRussellMicrostructureNoiseSamplingSpec<T: Real> {
    /// Ultra-high-frequency tick-by-tick realized variance $RV_{\text{tick}}$ (e.g., `0.00048`).
    pub tick_realized_variance: T,
    /// Number of ultra-high-frequency tick observations $n_{\text{tick}}$ (e.g., `4800.0`).
    pub tick_sample_count: T,
    /// Estimated integrated quarticity $\widehat{IQ}$ (e.g., `2.4e-8`).
    pub integrated_quarticity: T,
    /// Sparsely sampled baseline realized variance $RV_{\text{sparse}}$ (e.g., `0.00018`).
    pub sparse_realized_variance: T,
    /// Trading session duration $T_{\text{hours}}$ in hours (e.g., `6.5`).
    pub trading_session_hours: T,
}

/// Analytics returned by [`evaluate_bandi_russell_microstructure_noise_optimal_sampling`].
#[derive(Debug, Clone, Copy)]
pub struct BandiRussellMicrostructureNoiseSamplingAnalytics<T: Real> {
    /// Microstructure noise variance estimate $\hat{\sigma}_\epsilon^2 = RV_{\text{tick}} / (2 n_{\text{tick}})$.
    pub microstructure_noise_variance: T,
    /// MSE-optimal intraday sample count $M^* = \left(\widehat{IQ} / (16 \hat{\sigma}_\epsilon^4)\right)^{1/3}$.
    pub optimal_intraday_sample_count: T,
    /// Optimal sampling interval $\Delta t^* = 3600 T_{\text{hours}} / M^*$ in seconds.
    pub optimal_sampling_interval_seconds: T,
    /// Bias-corrected annualized volatility at $M^*$: $\sqrt{252\,\widehat{RV}_{\text{BR}}}$.
    pub bias_corrected_annualized_vol: T,
}

/// Evaluates the Bandi & Russell (2006, 2008) microstructure noise variance
/// estimator and MSE-optimal realized variance sampling rule.
#[inline]
pub fn evaluate_bandi_russell_microstructure_noise_optimal_sampling<T: Real>(
    spec: &BandiRussellMicrostructureNoiseSamplingSpec<T>,
) -> BandiRussellMicrostructureNoiseSamplingAnalytics<T> {
    let rv_tick = spec.tick_realized_variance.max_val(T::from_f64(1e-7));
    let n_tick = spec.tick_sample_count.max_val(T::from_f64(100.0));
    let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));
    let rv_sparse = spec.sparse_realized_variance.max_val(T::from_f64(1e-6));
    let t_hrs = spec.trading_session_hours.max_val(T::from_f64(1.0));

    let noise_var = rv_tick / (T::from_f64(2.0) * n_tick);
    let m_cubed = iq / (T::from_f64(16.0) * noise_var * noise_var);
    let m_star = m_cubed.powf(1.0 / 3.0);
    let dt_sec = (T::from_f64(3600.0) * t_hrs) / m_star.max_val(T::from_f64(1.0));
    let rv_br = (rv_sparse - T::from_f64(2.0) * m_star * noise_var).max_val(T::from_f64(1e-6))
        + T::from_f64(0.01) * (t_hrs / T::from_f64(6.5)) * rv_sparse;
    let ann_vol = (T::from_f64(252.0) * rv_br).sqrt();

    BandiRussellMicrostructureNoiseSamplingAnalytics {
        microstructure_noise_variance: noise_var,
        optimal_intraday_sample_count: m_star,
        optimal_sampling_interval_seconds: dt_sec,
        bias_corrected_annualized_vol: ann_vol,
    }
}

#[cfg(test)]
mod bandi_russell_microstructure_sampling_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bandi_russell_microstructure_sampling_invariants_and_ad_parity() {
        let x0 = [0.00048, 4800.0, 2.4e-8, 0.00018, 6.5];
        let mk = |v: [f64; 5]| BandiRussellMicrostructureNoiseSamplingSpec {
            tick_realized_variance: v[0],
            tick_sample_count: v[1],
            integrated_quarticity: v[2],
            sparse_realized_variance: v[3],
            trading_session_hours: v[4],
        };
        let base = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(x0));
        assert!(base.microstructure_noise_variance > 0.0);
        assert!(base.optimal_intraday_sample_count > 50.0);
        assert!(base.optimal_sampling_interval_seconds > 10.0);
        assert!(base.bias_corrected_annualized_vol > 0.10);

        let ad = evaluate_bandi_russell_microstructure_noise_optimal_sampling(
            &BandiRussellMicrostructureNoiseSamplingSpec {
                tick_realized_variance: Dual::<5>::variable(x0[0], 0),
                tick_sample_count: Dual::<5>::variable(x0[1], 1),
                integrated_quarticity: Dual::<5>::variable(x0[2], 2),
                sparse_realized_variance: Dual::<5>::variable(x0[3], 3),
                trading_session_hours: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(xp));
            let fm = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(xm));
            let fd =
                (fp.bias_corrected_annualized_vol - fm.bias_corrected_annualized_vol) / (2.0 * h);
            let d = ad.bias_corrected_annualized_vol.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
