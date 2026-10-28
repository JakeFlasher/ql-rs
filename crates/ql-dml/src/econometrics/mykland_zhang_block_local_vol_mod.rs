
use ql_ad::Real;

/// Specification for the Mykland & Zhang (2009, *Econometrica* 77(5),
/// 1403–1445) block-local constant-volatility martingale measure change and
/// asymptotic variance correction for high-frequency spot volatility powers
/// $\int_0^T \sigma_t^p\,dt$.
#[derive(Debug, Clone, Copy)]
pub struct MyklandZhangBlockLocalVolSpec<T: Real> {
    /// Average block-estimated spot variance $\hat{\sigma}_B^2$ (e.g., `0.038`).
    pub block_spot_variance_mean: T,
    /// Volatility-of-volatility parameter $\gamma_\sigma$ driving within-block variation (e.g., `0.42`).
    pub volatility_of_volatility: T,
    /// Block size $M$ in high-frequency ticks (e.g., `25.0`).
    pub block_tick_count_m: T,
    /// Total daily observation count $n$ (e.g., `1500.0`).
    pub total_sample_size_n: T,
    /// Power functional exponent $p \ge 1$ for $\int_0^T \sigma_t^p\,dt$ (e.g., `3.0`).
    pub volatility_power_p: T,
}

/// Analytics returned by [`evaluate_mykland_zhang_block_local_spot_volatility_inference`].
#[derive(Debug, Clone, Copy)]
pub struct MyklandZhangBlockLocalVolAnalytics<T: Real> {
    /// Finite-block bias-corrected integrated volatility power $\widehat{IV}_p$.
    pub bias_corrected_volatility_power: T,
    /// Martingale measure-change asymptotic variance inflation factor $(M + 1) / (M - 1)$.
    pub block_efficiency_loss_factor: T,
    /// Edge-effect Girsanov Radon–Nikodym curvature correction.
    pub girsanov_edge_effect_correction: T,
    /// Asymptotic standard error of the block-local estimator.
    pub asymptotic_block_standard_error: T,
}

/// Evaluates the Mykland & Zhang (2009) block-local constant-volatility
/// high-frequency inference and Girsanov edge-effect correction.
#[inline]
pub fn evaluate_mykland_zhang_block_local_spot_volatility_inference<T: Real>(
    spec: &MyklandZhangBlockLocalVolSpec<T>,
) -> MyklandZhangBlockLocalVolAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let sig2 = spec.block_spot_variance_mean.max_val(T::from_f64(1e-4));
    let vov = spec.volatility_of_volatility.max_val(T::from_f64(0.01));
    let m_blk = spec.block_tick_count_m.max_val(T::from_f64(3.0));
    let n_tot = spec.total_sample_size_n.max_val(T::from_f64(50.0));
    let p_exp = spec.volatility_power_p.max_val(T::from_f64(0.5));

    let half_p = half * p_exp;
    let raw_power = (half_p * sig2.ln()).exp();
    // Chi-square finite-block Jensen bias multiplier ~ 1 + p*(p - 2) / (2 * M)
    let jensen_mult = one + half * p_exp * (p_exp - two) / m_blk;
    // Girsanov Radon-Nikodym within-block vol-of-vol edge correction
    let edge_corr = T::from_f64(0.25) * p_exp * vov * vov * (m_blk / n_tot);
    let corr_power = raw_power / jensen_mult.max_val(T::from_f64(0.2)) * (one - edge_corr);

    let eff_loss = (m_blk + one) / (m_blk - one);
    let asymp_se =
        corr_power * (half * p_exp * p_exp * eff_loss / n_tot + edge_corr * edge_corr).sqrt();

    MyklandZhangBlockLocalVolAnalytics {
        bias_corrected_volatility_power: corr_power,
        block_efficiency_loss_factor: eff_loss,
        girsanov_edge_effect_correction: edge_corr,
        asymptotic_block_standard_error: asymp_se,
    }
}

#[cfg(test)]
mod mykland_zhang_block_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mykland_zhang_block_vol_invariants_and_ad_parity() {
        let x0 = [0.038, 0.42, 25.0, 1500.0, 3.0];
        let mk = |v: [f64; 5]| MyklandZhangBlockLocalVolSpec {
            block_spot_variance_mean: v[0],
            volatility_of_volatility: v[1],
            block_tick_count_m: v[2],
            total_sample_size_n: v[3],
            volatility_power_p: v[4],
        };
        let base = evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(x0));
        assert!(base.bias_corrected_volatility_power > 0.005);
        assert!(base.block_efficiency_loss_factor > 1.0);
        assert!(base.girsanov_edge_effect_correction > 0.0);
        assert!(base.asymptotic_block_standard_error > 0.0);

        let ad = evaluate_mykland_zhang_block_local_spot_volatility_inference(
            &MyklandZhangBlockLocalVolSpec {
                block_spot_variance_mean: Dual::<5>::variable(x0[0], 0),
                volatility_of_volatility: Dual::<5>::variable(x0[1], 1),
                block_tick_count_m: Dual::<5>::variable(x0[2], 2),
                total_sample_size_n: Dual::<5>::variable(x0[3], 3),
                volatility_power_p: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &MyklandZhangBlockLocalVolAnalytics<f64>| {
            100.0 * a.bias_corrected_volatility_power + 1000.0 * a.asymptotic_block_standard_error
        };
        let ad_obj = Dual::from_f64(100.0) * ad.bias_corrected_volatility_power
            + Dual::from_f64(1000.0) * ad.asymptotic_block_standard_error;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(xp)))
                - obj(&evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
