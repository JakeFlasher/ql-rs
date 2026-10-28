
use ql_ad::Real;

/// Specification for the Friewald, Jankowitsch & Subrahmanyam (2012,
/// *Journal of Financial Economics* 105(1), 18–36) corporate bond yield
/// spread decomposition across normal and financial-crisis regimes using
/// Roll effective bid-ask spread, Amihud price impact, and Imputed
/// Round-trip Cost (IRC) illiquidity factors alongside CDS credit risk.
#[derive(Debug, Clone, Copy)]
pub struct FriewaldJankowitschSubrahmanyamIlliquiditySpec<T: Real> {
    /// Five-year CDS spread $s_{\text{CDS}}$ in basis points (e.g., `165.0`).
    pub cds_spread_bps: T,
    /// Roll covariance effective bid-ask spread proxy in bps (e.g., `62.0`).
    pub roll_effective_spread_bps: T,
    /// Imputed Round-trip Cost (IRC) dealer markup in bps (e.g., `48.0`).
    pub imputed_roundtrip_cost_bps: T,
    /// Amihud price-impact illiquidity ratio (% per $1M volume, e.g., `0.38`).
    pub amihud_price_impact: T,
    /// Crisis funding-stress multiplier $\psi_{\text{crisis}} \ge 1$ (e.g., `1.75`).
    pub crisis_regime_multiplier: T,
    /// Speculative-grade credit quality indicator weight $\theta_{\text{HY}}$ (e.g., `0.45`).
    pub speculative_grade_intensity: T,
}

/// Analytics returned by [`evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity`].
#[derive(Debug, Clone, Copy)]
pub struct FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T: Real> {
    /// Composite microstructure illiquidity premium in basis points.
    pub composite_illiquidity_spread_bps: T,
    /// Pure credit default component of corporate yield spread in basis points.
    pub credit_default_component_bps: T,
    /// Total model corporate bond yield spread over benchmark in basis points.
    pub total_corporate_yield_spread_bps: T,
    /// Share of corporate yield spread explained by illiquidity in the active regime.
    pub illiquidity_spread_share: T,
}

/// Evaluates the Friewald, Jankowitsch & Subrahmanyam (2012) corporate bond
/// illiquidity vs. credit deterioration decomposition.
#[inline]
pub fn evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity<T: Real>(
    spec: &FriewaldJankowitschSubrahmanyamIlliquiditySpec<T>,
) -> FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T> {
    let one = T::from_f64(1.0);
    let cds = spec.cds_spread_bps.max_val(T::from_f64(5.0));
    let roll = spec.roll_effective_spread_bps.max_val(T::from_f64(1.0));
    let irc = spec.imputed_roundtrip_cost_bps.max_val(T::from_f64(1.0));
    let amihud = spec.amihud_price_impact.max_val(T::from_f64(0.01));
    let crisis = spec.crisis_regime_multiplier.max_val(T::from_f64(0.5));
    let hy_wt = spec.speculative_grade_intensity.max_val(T::from_f64(0.01));

    let quality_amp = one + T::from_f64(0.85) * hy_wt;
    let illiq_bps = crisis
        * quality_amp
        * (T::from_f64(0.42) * roll + T::from_f64(0.58) * irc + T::from_f64(45.0) * amihud);
    let credit_bps = cds * (one + T::from_f64(0.12) * hy_wt);
    let total_bps = credit_bps + illiq_bps;
    let illiq_share = illiq_bps / total_bps.max_val(T::from_f64(1e-6));

    FriewaldJankowitschSubrahmanyamIlliquidityAnalytics {
        composite_illiquidity_spread_bps: illiq_bps,
        credit_default_component_bps: credit_bps,
        total_corporate_yield_spread_bps: total_bps,
        illiquidity_spread_share: illiq_share,
    }
}

#[cfg(test)]
mod fjs_crisis_illiquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fjs_crisis_illiquidity_invariants_and_ad_parity() {
        let x0 = [165.0, 62.0, 48.0, 0.38, 1.75, 0.45];
        let mk = |v: [f64; 6]| FriewaldJankowitschSubrahmanyamIlliquiditySpec {
            cds_spread_bps: v[0],
            roll_effective_spread_bps: v[1],
            imputed_roundtrip_cost_bps: v[2],
            amihud_price_impact: v[3],
            crisis_regime_multiplier: v[4],
            speculative_grade_intensity: v[5],
        };
        let base = evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(x0));
        assert!(base.composite_illiquidity_spread_bps > 50.0);
        assert!(base.total_corporate_yield_spread_bps > base.credit_default_component_bps);
        assert!(base.illiquidity_spread_share > 0.20 && base.illiquidity_spread_share < 0.80);

        let ad = evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(
            &FriewaldJankowitschSubrahmanyamIlliquiditySpec {
                cds_spread_bps: Dual::<6>::variable(x0[0], 0),
                roll_effective_spread_bps: Dual::<6>::variable(x0[1], 1),
                imputed_roundtrip_cost_bps: Dual::<6>::variable(x0[2], 2),
                amihud_price_impact: Dual::<6>::variable(x0[3], 3),
                crisis_regime_multiplier: Dual::<6>::variable(x0[4], 4),
                speculative_grade_intensity: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<f64>| {
            a.total_corporate_yield_spread_bps + 100.0 * a.illiquidity_spread_share
        };
        let ad_obj = ad.total_corporate_yield_spread_bps
            + Dual::from_f64(100.0) * ad.illiquidity_spread_share;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(xp)))
                    - obj(
                        &evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(
                            xm,
                        )),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
