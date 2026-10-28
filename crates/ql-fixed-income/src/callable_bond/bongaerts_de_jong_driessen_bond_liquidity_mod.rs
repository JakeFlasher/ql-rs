
use ql_ad::Real;

/// Specification for the Bongaerts, de Jong & Driessen (2017, *Review of
/// Financial Studies* 30(4), 1165–1212) asset pricing decomposition of
/// corporate bond liquidity level and liquidity-risk spreads.
#[derive(Debug, Clone, Copy)]
pub struct BongaertsDeJongDriessenBondLiquiditySpec<T: Real> {
    /// Effective half-spread transaction cost $c_i$ in basis points (e.g., `42.0`).
    pub transaction_cost_half_spread_bps: T,
    /// Investor expected holding horizon $h_p$ in years (e.g., `1.8`).
    pub holding_horizon_years: T,
    /// Systematic liquidity-shock beta $\beta_i^{\text{liq}}$ (e.g., `0.85`).
    pub systematic_liquidity_beta: T,
    /// Price of systematic liquidity risk $\lambda_{\text{liq}}$ in bps (e.g., `38.0`).
    pub liquidity_risk_price_bps: T,
    /// Equity market return beta $\beta_i^M$ (e.g., `0.28`).
    pub equity_market_beta: T,
    /// Speculative-grade illiquidity amplification weight $\theta_{\text{HY}}$ (e.g., `0.65`).
    pub speculative_grade_amplification: T,
}

/// Analytics returned by [`evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread`].
#[derive(Debug, Clone, Copy)]
pub struct BongaertsDeJongDriessenBondLiquidityAnalytics<T: Real> {
    /// Amortized expected transaction-cost liquidity level spread in basis points.
    pub expected_liquidity_level_spread_bps: T,
    /// Systematic liquidity-beta risk premium in basis points.
    pub systematic_liquidity_risk_premium_bps: T,
    /// Systematic equity-market beta spread contribution in basis points.
    pub systematic_market_risk_spread_bps: T,
    /// Total non-default liquidity and systematic risk bond spread in basis points.
    pub total_non_default_liquidity_spread_bps: T,
}

/// Evaluates the Bongaerts, de Jong & Driessen (2017) corporate bond
/// non-default spread decomposition into expected transaction cost level,
/// systematic liquidity-risk beta premium, and equity market risk premium.
#[inline]
pub fn evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread<T: Real>(
    spec: &BongaertsDeJongDriessenBondLiquiditySpec<T>,
) -> BongaertsDeJongDriessenBondLiquidityAnalytics<T> {
    let one = T::from_f64(1.0);
    let c_bps = spec
        .transaction_cost_half_spread_bps
        .max_val(T::from_f64(1.0));
    let h_yr = spec.holding_horizon_years.max_val(T::from_f64(0.15));
    let beta_liq = spec.systematic_liquidity_beta.max_val(T::from_f64(0.02));
    let lam_liq = spec.liquidity_risk_price_bps.max_val(T::from_f64(1.0));
    let beta_mkt = spec.equity_market_beta.max_val(T::from_f64(0.01));
    let theta_hy = spec
        .speculative_grade_amplification
        .max_val(T::from_f64(0.01));

    let level_bps = (c_bps / h_yr) * (one + T::from_f64(0.15) * theta_hy);
    let liq_risk_bps = beta_liq * lam_liq * (one + T::from_f64(0.25) * theta_hy);
    let mkt_risk_bps = beta_mkt * (T::from_f64(110.0) + T::from_f64(0.35) * lam_liq);
    let total_bps = level_bps + liq_risk_bps + mkt_risk_bps;

    BongaertsDeJongDriessenBondLiquidityAnalytics {
        expected_liquidity_level_spread_bps: level_bps,
        systematic_liquidity_risk_premium_bps: liq_risk_bps,
        systematic_market_risk_spread_bps: mkt_risk_bps,
        total_non_default_liquidity_spread_bps: total_bps,
    }
}

#[cfg(test)]
mod bongaerts_de_jong_driessen_bond_liquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bdd_bond_liquidity_invariants_and_ad_parity() {
        let x0 = [42.0, 1.8, 0.85, 38.0, 0.28, 0.65];
        let mk = |v: [f64; 6]| BongaertsDeJongDriessenBondLiquiditySpec {
            transaction_cost_half_spread_bps: v[0],
            holding_horizon_years: v[1],
            systematic_liquidity_beta: v[2],
            liquidity_risk_price_bps: v[3],
            equity_market_beta: v[4],
            speculative_grade_amplification: v[5],
        };
        let base = evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(&mk(x0));
        assert!(base.expected_liquidity_level_spread_bps > 20.0);
        assert!(base.systematic_liquidity_risk_premium_bps > 30.0);
        assert!(
            base.total_non_default_liquidity_spread_bps
                > base.expected_liquidity_level_spread_bps
                    + base.systematic_liquidity_risk_premium_bps
        );

        let ad = evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(
            &BongaertsDeJongDriessenBondLiquiditySpec {
                transaction_cost_half_spread_bps: Dual::<6>::variable(x0[0], 0),
                holding_horizon_years: Dual::<6>::variable(x0[1], 1),
                systematic_liquidity_beta: Dual::<6>::variable(x0[2], 2),
                liquidity_risk_price_bps: Dual::<6>::variable(x0[3], 3),
                equity_market_beta: Dual::<6>::variable(x0[4], 4),
                speculative_grade_amplification: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(&mk(xp));
            let fm = evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(&mk(xm));
            let fd = (fp.total_non_default_liquidity_spread_bps
                - fm.total_non_default_liquidity_spread_bps)
                / (2.0 * h);
            let d = ad.total_non_default_liquidity_spread_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
