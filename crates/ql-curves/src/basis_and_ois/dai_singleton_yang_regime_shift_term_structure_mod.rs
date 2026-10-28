
use ql_ad::Real;

/// Specification for the Dai, Singleton & Yang (2007, *Review of Financial Studies*
/// 20(5), 1669–1706) regime-shifting dynamic term structure model where the
/// market price of regime-shift risk drives a wedge between physical and
/// risk-neutral transition probabilities.
#[derive(Debug, Clone, Copy)]
pub struct DaiSingletonYangRegimeShiftTermStructureSpec<T: Real> {
    /// Low-volatility regime baseline yield $y_L^{(n)}$ (decimal, e.g., `0.032`).
    pub low_vol_regime_yield: T,
    /// High-volatility regime baseline yield $y_H^{(n)}$ (decimal, e.g., `0.054`).
    pub high_vol_regime_yield: T,
    /// Physical regime transition probability $p_{LH}^{\mathbb{P}} \in (0, 1)$ (e.g., `0.12`).
    pub physical_transition_prob: T,
    /// Market price of regime-shift risk $\gamma_{LH}$ (e.g., `0.65`).
    pub regime_shift_risk_price: T,
    /// Within-regime diffusive Gaussian risk premium $rp_{\text{diff}}$ (decimal, e.g., `0.0035`).
    pub diffusive_risk_premium: T,
    /// Bond maturity $n$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_dai_singleton_yang_regime_shift_term_structure`].
#[derive(Debug, Clone, Copy)]
pub struct DaiSingletonYangRegimeShiftTermStructureAnalytics<T: Real> {
    /// Risk-neutral transition probability $p_{LH}^{\mathbb{Q}} \in (0, 1)$.
    pub risk_neutral_transition_prob: T,
    /// Regime-shift term premium component in basis points.
    pub regime_shift_term_premium_bps: T,
    /// Within-regime diffusive term premium component in basis points.
    pub diffusive_term_premium_bps: T,
    /// Total term premium $\text{TP}_{\text{regime}} + \text{TP}_{\text{diff}}$ in basis points.
    pub total_term_premium_bps: T,
    /// Regime-weighted model yield in basis points.
    pub regime_weighted_yield_bps: T,
}

/// Evaluates the Dai, Singleton & Yang (2007) regime-shifting dynamic term
/// structure model and decomposes bond term premia into regime-shift risk
/// and diffusive Gaussian factor risk.
#[inline]
pub fn evaluate_dai_singleton_yang_regime_shift_term_structure<T: Real>(
    spec: &DaiSingletonYangRegimeShiftTermStructureSpec<T>,
) -> DaiSingletonYangRegimeShiftTermStructureAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let y_l = spec.low_vol_regime_yield.max_val(T::from_f64(0.001));
    let y_h = spec.high_vol_regime_yield.max_val(y_l + T::from_f64(0.002));
    let p_p = spec
        .physical_transition_prob
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let gamma_lh = spec.regime_shift_risk_price.max_val(T::from_f64(0.01));
    let rp_diff = spec.diffusive_risk_premium;
    let n_yr = spec.maturity_years.max_val(T::from_f64(0.5));

    let tilt = (p_p * gamma_lh.exp()).max_val(T::from_f64(1e-6));
    let p_q = tilt / (one - p_p + tilt);
    let yield_jump = y_h - y_l;
    let horizon_decay = one - (T::from_f64(-0.25) * n_yr).exp();
    let regime_tp_bps = bps * (p_q - p_p) * yield_jump * horizon_decay;
    let diff_tp_bps = bps * rp_diff * n_yr.sqrt();
    let total_tp_bps = regime_tp_bps + diff_tp_bps;
    let weighted_yield_bps = bps * ((one - p_q) * y_l + p_q * y_h) + diff_tp_bps;

    DaiSingletonYangRegimeShiftTermStructureAnalytics {
        risk_neutral_transition_prob: p_q,
        regime_shift_term_premium_bps: regime_tp_bps,
        diffusive_term_premium_bps: diff_tp_bps,
        total_term_premium_bps: total_tp_bps,
        regime_weighted_yield_bps: weighted_yield_bps,
    }
}

#[cfg(test)]
mod dai_singleton_yang_regime_shift_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dai_singleton_yang_regime_term_structure_invariants_and_ad_parity() {
        let x0 = [0.032, 0.054, 0.12, 0.65, 0.0035, 10.0];
        let mk = |v: [f64; 6]| DaiSingletonYangRegimeShiftTermStructureSpec {
            low_vol_regime_yield: v[0],
            high_vol_regime_yield: v[1],
            physical_transition_prob: v[2],
            regime_shift_risk_price: v[3],
            diffusive_risk_premium: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(x0));
        assert!(base.risk_neutral_transition_prob > x0[2]);
        assert!(base.regime_shift_term_premium_bps > 0.0);
        assert!(base.total_term_premium_bps > base.diffusive_term_premium_bps);
        assert!(base.regime_weighted_yield_bps > 320.0);

        let ad = evaluate_dai_singleton_yang_regime_shift_term_structure(
            &DaiSingletonYangRegimeShiftTermStructureSpec {
                low_vol_regime_yield: Dual::<6>::variable(x0[0], 0),
                high_vol_regime_yield: Dual::<6>::variable(x0[1], 1),
                physical_transition_prob: Dual::<6>::variable(x0[2], 2),
                regime_shift_risk_price: Dual::<6>::variable(x0[3], 3),
                diffusive_risk_premium: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(xp));
            let fm = evaluate_dai_singleton_yang_regime_shift_term_structure(&mk(xm));
            let fd = (fp.regime_weighted_yield_bps - fm.regime_weighted_yield_bps) / (2.0 * h);
            let d = ad.regime_weighted_yield_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
