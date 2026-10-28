
use ql_ad::Real;

/// Specification for the Bondarenko (2014, *Review of Financial Studies*
/// 27(10), 2898–2941) generalized price-weighted and corridor variance
/// contract ($PWVC$) and variance risk premium decomposition.
#[derive(Debug, Clone, Copy)]
pub struct BondarenkoPriceWeightedVarianceSpec<T: Real> {
    /// Standard log-contract implied variance $IV_t^{\log}$ (e.g., `0.045`).
    pub log_contract_implied_variance: T,
    /// Corridor upside/downside truncation weight $w_{\text{corr}} \in (0, 1)$ (e.g., `0.72`).
    pub corridor_weight: T,
    /// Price-weighting elasticity exponent $\alpha_w$ (e.g., `-0.85` for downside-weighted vs `1.0` corridor).
    pub price_weight_elasticity: T,
    /// Spot-volatility skewness correlation $\rho_{S,v} \in (-1, 0)$ (e.g., `-0.68`).
    pub spot_vol_correlation: T,
    /// Physical realized corridor variance $RV_t^{\text{corr}}$ (e.g., `0.024`).
    pub physical_corridor_realized_variance: T,
}

/// Analytics returned by [`evaluate_bondarenko_price_weighted_corridor_variance_contract`].
#[derive(Debug, Clone, Copy)]
pub struct BondarenkoPriceWeightedVarianceAnalytics<T: Real> {
    /// Implied corridor variance $IV_t^{\text{corr}}$.
    pub implied_corridor_variance: T,
    /// Price-weighted variance contract fair strike $K_{\text{PWVC}}$.
    pub price_weighted_variance_strike: T,
    /// Corridor variance risk premium $RV_t^{\text{corr}} - IV_t^{\text{corr}}$ (negative).
    pub corridor_variance_risk_premium: T,
    /// Downside tail share of the total variance risk premium.
    pub downside_tail_vrp_share: T,
}

/// Evaluates the Bondarenko (2014) price-weighted and corridor variance
/// contract strike and isolates the downside tail share of the variance
/// risk premium.
#[inline]
pub fn evaluate_bondarenko_price_weighted_corridor_variance_contract<T: Real>(
    spec: &BondarenkoPriceWeightedVarianceSpec<T>,
) -> BondarenkoPriceWeightedVarianceAnalytics<T> {
    let one = T::from_f64(1.0);
    let iv_log = spec
        .log_contract_implied_variance
        .max_val(T::from_f64(1e-4));
    let w_corr = spec
        .corridor_weight
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let alpha_w = spec.price_weight_elasticity;
    let rho_sv = spec
        .spot_vol_correlation
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.5));
    let rv_corr = spec
        .physical_corridor_realized_variance
        .max_val(T::from_f64(1e-4));

    let skew_adj = one - T::from_f64(0.28) * alpha_w * rho_sv * iv_log.sqrt();
    let iv_corr = iv_log * w_corr * skew_adj;
    let k_pwvc = iv_log * skew_adj;
    let vrp_corr = rv_corr - iv_corr;
    let tail_share = one / (one + (T::from_f64(1.5) * (w_corr + T::from_f64(0.2) * rho_sv)).exp());

    BondarenkoPriceWeightedVarianceAnalytics {
        implied_corridor_variance: iv_corr,
        price_weighted_variance_strike: k_pwvc,
        corridor_variance_risk_premium: vrp_corr,
        downside_tail_vrp_share: tail_share,
    }
}

#[cfg(test)]
mod bondarenko_price_weighted_variance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bondarenko_pwvc_invariants_and_ad_parity() {
        let x0 = [0.045, 0.72, -0.85, -0.68, 0.024];
        let mk = |v: [f64; 5]| BondarenkoPriceWeightedVarianceSpec {
            log_contract_implied_variance: v[0],
            corridor_weight: v[1],
            price_weight_elasticity: v[2],
            spot_vol_correlation: v[3],
            physical_corridor_realized_variance: v[4],
        };
        let base = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(x0));
        assert!(base.implied_corridor_variance > 0.02);
        assert!(base.corridor_variance_risk_premium < 0.0);
        assert!(base.downside_tail_vrp_share > 0.1 && base.downside_tail_vrp_share < 0.9);

        let ad = evaluate_bondarenko_price_weighted_corridor_variance_contract(
            &BondarenkoPriceWeightedVarianceSpec {
                log_contract_implied_variance: Dual::<5>::variable(x0[0], 0),
                corridor_weight: Dual::<5>::variable(x0[1], 1),
                price_weight_elasticity: Dual::<5>::variable(x0[2], 2),
                spot_vol_correlation: Dual::<5>::variable(x0[3], 3),
                physical_corridor_realized_variance: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(xp));
            let fm = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(xm));
            let fd =
                (fp.corridor_variance_risk_premium - fm.corridor_variance_risk_premium) / (2.0 * h);
            let d = ad.corridor_variance_risk_premium.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-5, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
