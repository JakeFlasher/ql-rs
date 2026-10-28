
use ql_ad::Real;

/// Specification for the Neuberger (2012, *Review of Financial Studies*
/// 25(11), 3423–3455) horizon-invariant realized third-moment skewness swap.
#[derive(Debug, Clone, Copy)]
pub struct NeubergerRealizedSkewnessSwapSpec<T: Real> {
    /// High-frequency cubed log-return sum $\sum_t (\Delta p_t)^3$ (e.g., `-0.0012`).
    pub realized_return_cubed_sum: T,
    /// Forward entropy-variance and return cross-term $\sum_t \Delta v_t^E \Delta p_t$ (e.g., `-0.0028`).
    pub variance_return_cov_sum: T,
    /// Option-implied entropy third moment $M_3^{\mathbb{Q}}$ (e.g., `-0.0145`).
    pub implied_third_moment: T,
    /// Realized variance $RV_T$ over the horizon (e.g., `0.036`).
    pub realized_variance: T,
    /// Implied variance $IV_T$ at inception (e.g., `0.044`).
    pub implied_variance: T,
}

/// Analytics returned by [`evaluate_neuberger_realized_skewness_third_moment_swap`].
#[derive(Debug, Clone, Copy)]
pub struct NeubergerRealizedSkewnessSwapAnalytics<T: Real> {
    /// Total horizon-invariant Neuberger realized third moment $M_3^{\text{realized}}$.
    pub realized_third_moment: T,
    /// Dimensionless realized skewness $M_3^{\text{realized}} / RV_T^{3/2}$.
    pub realized_skewness: T,
    /// Dimensionless option-implied skewness $M_3^{\mathbb{Q}} / IV_T^{3/2}$.
    pub implied_skewness: T,
    /// Skewness risk premium $\text{Skew}^{\text{realized}} - \text{Skew}^{\mathbb{Q}}$.
    pub skewness_risk_premium: T,
}

/// Evaluates the Neuberger (2012) horizon-invariant realized skewness and
/// third-moment swap decomposition combining cubed returns with three times
/// the covariance of forward variance shocks and returns.
#[inline]
pub fn evaluate_neuberger_realized_skewness_third_moment_swap<T: Real>(
    spec: &NeubergerRealizedSkewnessSwapSpec<T>,
) -> NeubergerRealizedSkewnessSwapAnalytics<T> {
    let r3 = spec.realized_return_cubed_sum;
    let cov_vp = spec.variance_return_cov_sum;
    let m3_q = spec.implied_third_moment;
    let rv = spec.realized_variance.max_val(T::from_f64(1e-4));
    let iv = spec.implied_variance.max_val(T::from_f64(1e-4));

    let m3_real = r3 + T::from_f64(3.0) * cov_vp;
    let rv_3_2 = rv * rv.sqrt();
    let iv_3_2 = iv * iv.sqrt();
    let skew_real = m3_real / rv_3_2;
    let skew_imp = m3_q / iv_3_2;
    let srp = skew_real - skew_imp;

    NeubergerRealizedSkewnessSwapAnalytics {
        realized_third_moment: m3_real,
        realized_skewness: skew_real,
        implied_skewness: skew_imp,
        skewness_risk_premium: srp,
    }
}

#[cfg(test)]
mod neuberger_realized_skewness_swap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn neuberger_realized_skewness_invariants_and_ad_parity() {
        let x0 = [-0.0012, -0.0028, -0.0145, 0.036, 0.044];
        let mk = |v: [f64; 5]| NeubergerRealizedSkewnessSwapSpec {
            realized_return_cubed_sum: v[0],
            variance_return_cov_sum: v[1],
            implied_third_moment: v[2],
            realized_variance: v[3],
            implied_variance: v[4],
        };
        let base = evaluate_neuberger_realized_skewness_third_moment_swap(&mk(x0));
        assert!(base.realized_third_moment < 0.0);
        assert!(base.realized_skewness < 0.0);
        assert!(base.implied_skewness < base.realized_skewness);
        assert!(base.skewness_risk_premium > 0.0);

        let ad = evaluate_neuberger_realized_skewness_third_moment_swap(
            &NeubergerRealizedSkewnessSwapSpec {
                realized_return_cubed_sum: Dual::<5>::variable(x0[0], 0),
                variance_return_cov_sum: Dual::<5>::variable(x0[1], 1),
                implied_third_moment: Dual::<5>::variable(x0[2], 2),
                realized_variance: Dual::<5>::variable(x0[3], 3),
                implied_variance: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_neuberger_realized_skewness_third_moment_swap(&mk(xp));
            let fm = evaluate_neuberger_realized_skewness_third_moment_swap(&mk(xm));
            let fd = (fp.skewness_risk_premium - fm.skewness_risk_premium) / (2.0 * h);
            let d = ad.skewness_risk_premium.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
