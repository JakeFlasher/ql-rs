
use ql_ad::Real;

/// Specification for the Ericsson, Jacobs & Oviedo (2009, *Journal of
/// Financial and Quantitative Analysis* 44(1), 109–136) structural-factor
/// determinants of credit default swap premia (firm leverage, equity
/// volatility, and riskless interest rate).
#[derive(Debug, Clone, Copy)]
pub struct EricssonJacobsOviedoCdsDeterminantsSpec<T: Real> {
    /// Firm book-debt to market-value leverage ratio $\ell_t \in (0, 1)$ (e.g., `0.44`).
    pub firm_leverage_ratio: T,
    /// Annualized equity volatility $\sigma_E$ (decimal, e.g., `0.36`).
    pub equity_volatility: T,
    /// Risk-free 10-year Treasury yield $r_{10}$ (decimal, e.g., `0.042`).
    pub risk_free_yield: T,
    /// Leverage sensitivity coefficient $\beta_\ell$ in bps (e.g., `240.0`).
    pub leverage_sensitivity_bps: T,
    /// Volatility sensitivity coefficient $\beta_\sigma$ in bps (e.g., `310.0`).
    pub volatility_sensitivity_bps: T,
    /// Riskless rate sensitivity coefficient $\beta_r$ in bps (e.g., `180.0`).
    pub rate_sensitivity_bps: T,
}

/// Analytics returned by [`evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity`].
#[derive(Debug, Clone, Copy)]
pub struct EricssonJacobsOviedoCdsDeterminantsAnalytics<T: Real> {
    /// Leverage-driven CDS spread component in basis points.
    pub leverage_component_bps: T,
    /// Volatility-driven CDS spread component in basis points.
    pub volatility_component_bps: T,
    /// Risk-free drift dampening component in basis points (negative).
    pub risk_free_drift_relief_bps: T,
    /// Total structural-determinant CDS spread in basis points.
    pub model_cds_spread_bps: T,
}

/// Evaluates the Ericsson, Jacobs & Oviedo (2009) three-determinant CDS
/// spread model where leverage and volatility widen spreads while higher
/// riskless yields increase risk-neutral asset drift and compress spreads.
#[inline]
pub fn evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity<T: Real>(
    spec: &EricssonJacobsOviedoCdsDeterminantsSpec<T>,
) -> EricssonJacobsOviedoCdsDeterminantsAnalytics<T> {
    let one = T::from_f64(1.0);
    let lev = spec
        .firm_leverage_ratio
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.95));
    let sig_e = spec.equity_volatility.max_val(T::from_f64(0.05));
    let r_f = spec.risk_free_yield.max_val(T::from_f64(0.001));
    let b_lev = spec.leverage_sensitivity_bps.max_val(T::from_f64(10.0));
    let b_vol = spec.volatility_sensitivity_bps.max_val(T::from_f64(10.0));
    let b_rate = spec.rate_sensitivity_bps.max_val(T::from_f64(5.0));

    let lev_comp = b_lev * lev * (one + T::from_f64(0.6) * lev);
    let vol_comp = b_vol * sig_e * (one + T::from_f64(0.8) * lev);
    let rate_relief = -b_rate * r_f * (one + T::from_f64(0.5) * lev);
    let total_cds = (lev_comp + vol_comp + rate_relief).max_val(T::from_f64(5.0));

    EricssonJacobsOviedoCdsDeterminantsAnalytics {
        leverage_component_bps: lev_comp,
        volatility_component_bps: vol_comp,
        risk_free_drift_relief_bps: rate_relief,
        model_cds_spread_bps: total_cds,
    }
}

#[cfg(test)]
mod ericsson_jacobs_oviedo_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ejo_cds_determinants_invariants_and_ad_parity() {
        let x0 = [0.44, 0.36, 0.042, 240.0, 310.0, 180.0];
        let mk = |v: [f64; 6]| EricssonJacobsOviedoCdsDeterminantsSpec {
            firm_leverage_ratio: v[0],
            equity_volatility: v[1],
            risk_free_yield: v[2],
            leverage_sensitivity_bps: v[3],
            volatility_sensitivity_bps: v[4],
            rate_sensitivity_bps: v[5],
        };
        let base = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(x0));
        assert!(base.leverage_component_bps > 100.0);
        assert!(base.volatility_component_bps > 100.0);
        assert!(base.risk_free_drift_relief_bps < 0.0);
        assert!(base.model_cds_spread_bps > 200.0);

        let ad = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(
            &EricssonJacobsOviedoCdsDeterminantsSpec {
                firm_leverage_ratio: Dual::<6>::variable(x0[0], 0),
                equity_volatility: Dual::<6>::variable(x0[1], 1),
                risk_free_yield: Dual::<6>::variable(x0[2], 2),
                leverage_sensitivity_bps: Dual::<6>::variable(x0[3], 3),
                volatility_sensitivity_bps: Dual::<6>::variable(x0[4], 4),
                rate_sensitivity_bps: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(xp));
            let fm = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(xm));
            let fd = (fp.model_cds_spread_bps - fm.model_cds_spread_bps) / (2.0 * h);
            let d = ad.model_cds_spread_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
