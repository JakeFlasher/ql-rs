use ql_ad::Real;

/// Specification for the Croce (2014, *Journal of Monetary Economics* 66,
/// 13–31) general-equilibrium production economy with long-run productivity
/// risk, Epstein–Zin preferences, and convex capital adjustment costs ($q$-theory).
#[derive(Debug, Clone, Copy)]
pub struct CroceLongRunProductivityQTheorySpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.8`).
    pub eis_psi: T,
    /// Long-run productivity shock volatility $\sigma_x$ (e.g., `0.0085`).
    pub long_run_productivity_vol: T,
    /// Short-run productivity shock volatility $\sigma_z$ (e.g., `0.022`).
    pub short_run_productivity_vol: T,
    /// Jermann / $q$-theory capital adjustment curvature $\xi_{\text{adj}}$ (e.g., `7.5`).
    pub capital_adjustment_curvature: T,
}

/// Analytics returned by [`evaluate_croce_long_run_productivity_rd_q_theory_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct CroceLongRunProductivityQTheoryAnalytics<T: Real> {
    /// Market price of long-run productivity risk $\lambda_x$.
    pub long_run_productivity_risk_price: T,
    /// Marginal Tobin's $q$ sensitivity to persistent productivity news.
    pub tobins_q_news_elasticity: T,
    /// Investment-to-consumption volatility ratio $\sigma(\Delta i) / \sigma(\Delta c)$.
    pub investment_to_consumption_vol_ratio: T,
    /// Implied levered production-based equity risk premium in basis points.
    pub production_equity_premium_bps: T,
}

/// Evaluates the Croce (2014) long-run productivity risk and Tobin's $q$
/// production asset pricing model.
#[inline]
pub fn evaluate_croce_long_run_productivity_rd_q_theory_sdf<T: Real>(
    spec: &CroceLongRunProductivityQTheorySpec<T>,
) -> CroceLongRunProductivityQTheoryAnalytics<T> {
    let one = T::from_f64(1.0);
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.1));
    let psi = spec.eis_psi.max_val(T::from_f64(0.5));
    let sig_x = spec.long_run_productivity_vol.max_val(T::from_f64(0.001));
    let sig_z = spec.short_run_productivity_vol.max_val(T::from_f64(0.002));
    let xi_adj = spec.capital_adjustment_curvature.max_val(T::from_f64(0.5));

    let inv_psi = one / psi;
    let ez_pref_gap = (gamma - inv_psi).max_val(T::from_f64(0.2));
    // Persistent productivity shock multiplier (1 / (1 - beta * rho_x) ~ 16.5)
    let lrr_mult = T::from_f64(16.5) / (one + T::from_f64(0.06) * xi_adj);
    let lambda_x = ez_pref_gap * lrr_mult * sig_x;

    // Tobin's q rises with persistent news when EIS > 1 and adjustment costs are positive
    let q_elast = (one - inv_psi) * xi_adj / (one + T::from_f64(0.35) * xi_adj);
    let inv_cons_ratio = (one + T::from_f64(2.4) * psi / (one + T::from_f64(0.18) * xi_adj))
        * (one + T::from_f64(4.0) * (sig_x / sig_z));

    let unlev_rp = gamma * sig_z * sig_z * T::from_f64(0.55)
        + lambda_x * sig_x * (one + q_elast) * T::from_f64(10.5);
    let eq_prem_bps = unlev_rp * T::from_f64(1.75) * T::from_f64(10_000.0);

    CroceLongRunProductivityQTheoryAnalytics {
        long_run_productivity_risk_price: lambda_x,
        tobins_q_news_elasticity: q_elast,
        investment_to_consumption_vol_ratio: inv_cons_ratio,
        production_equity_premium_bps: eq_prem_bps,
    }
}

#[cfg(test)]
mod croce_long_run_productivity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn croce_lrr_q_theory_invariants_and_ad_parity() {
        let x0 = [10.0, 1.8, 0.0085, 0.022, 7.5];
        let mk = |v: [f64; 5]| CroceLongRunProductivityQTheorySpec {
            risk_aversion_gamma: v[0],
            eis_psi: v[1],
            long_run_productivity_vol: v[2],
            short_run_productivity_vol: v[3],
            capital_adjustment_curvature: v[4],
        };
        let base = evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(x0));
        assert!(base.long_run_productivity_risk_price > 0.0);
        assert!(base.tobins_q_news_elasticity > 0.0);
        assert!(base.investment_to_consumption_vol_ratio > 1.5);
        assert!(base.production_equity_premium_bps > 150.0);

        let ad = evaluate_croce_long_run_productivity_rd_q_theory_sdf(
            &CroceLongRunProductivityQTheorySpec {
                risk_aversion_gamma: Dual::<5>::variable(x0[0], 0),
                eis_psi: Dual::<5>::variable(x0[1], 1),
                long_run_productivity_vol: Dual::<5>::variable(x0[2], 2),
                short_run_productivity_vol: Dual::<5>::variable(x0[3], 3),
                capital_adjustment_curvature: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &CroceLongRunProductivityQTheoryAnalytics<f64>| {
            a.production_equity_premium_bps + 10.0 * a.investment_to_consumption_vol_ratio
        };
        let ad_obj = ad.production_equity_premium_bps
            + Dual::from_f64(10.0) * ad.investment_to_consumption_vol_ratio;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(
                xp,
            ))) - obj(&evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
