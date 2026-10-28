
use ql_ad::Real;

/// Specification for the Cremers, Driessen, Maenhout & Weinbaum (2008, *JFQA*
/// 43(3), 579–612; *Review of Financial Studies* 21(5), 2209–2242) structural
/// jump-diffusion credit spread model linking individual equity option
/// implied volatility and out-of-the-money put skew to corporate bond credit
/// spreads.
#[derive(Debug, Clone, Copy)]
pub struct CremersDriessenMaenhoutOptionCreditSpec<T: Real> {
    /// Individual firm ATM equity implied volatility $\sigma_{\text{ATM}}$ (e.g., `0.31`).
    pub atm_implied_volatility: T,
    /// Individual firm OTM put-minus-ATM implied volatility skew $S_{\text{put}}$ (e.g., `0.075`).
    pub otm_put_volatility_skew: T,
    /// Market-index implied volatility $\sigma_{M}$ (e.g., `0.19`).
    pub market_implied_volatility: T,
    /// Market-index put volatility skew $S_{M}$ (e.g., `0.055`).
    pub market_put_skew: T,
    /// Firm financial leverage ratio $L$ (e.g., `0.44`).
    pub firm_leverage: T,
    /// Jump risk-premium multiplier $\xi_{\text{jump}}$ (e.g., `2.4`).
    pub jump_risk_premium_multiplier: T,
}

/// Analytics returned by [`evaluate_cremers_driessen_maenhout_option_skew_credit_spread`].
#[derive(Debug, Clone, Copy)]
pub struct CremersDriessenMaenhoutOptionCreditAnalytics<T: Real> {
    /// Diffusive volatility component of credit spread in basis points.
    pub diffusive_credit_spread_bps: T,
    /// Option-skew-implied downward jump credit spread component in basis points.
    pub jump_skew_credit_spread_bps: T,
    /// Systematic market-jump risk premium share of total spread.
    pub systematic_jump_premium_share: T,
    /// Total option-implied corporate credit spread in basis points.
    pub total_option_implied_spread_bps: T,
}

/// Evaluates the Cremers–Driessen–Maenhout–Weinbaum (2008) option-implied
/// volatility and put-skew corporate credit spread decomposition.
#[inline]
pub fn evaluate_cremers_driessen_maenhout_option_skew_credit_spread<T: Real>(
    spec: &CremersDriessenMaenhoutOptionCreditSpec<T>,
) -> CremersDriessenMaenhoutOptionCreditAnalytics<T> {
    let sig_i = spec.atm_implied_volatility.max_val(T::from_f64(0.05));
    let skew_i = spec.otm_put_volatility_skew.max_val(T::from_f64(0.005));
    let sig_m = spec.market_implied_volatility.max_val(T::from_f64(0.05));
    let skew_m = spec.market_put_skew.max_val(T::from_f64(0.005));
    let lev = spec.firm_leverage.max_val(T::from_f64(0.05));
    let xi = spec.jump_risk_premium_multiplier.max_val(T::from_f64(1.0));

    let diff_bps = T::from_f64(420.0) * lev * (sig_i * sig_i + T::from_f64(0.25) * sig_m * sig_m);
    let idio_jump_bps =
        T::from_f64(680.0) * lev * skew_i * (T::from_f64(0.6) + T::from_f64(0.4) * xi);
    let sys_jump_bps = T::from_f64(540.0) * lev * skew_m * xi * (sig_i / sig_m);
    let jump_bps = idio_jump_bps + sys_jump_bps;
    let total_bps = diff_bps + jump_bps;
    let sys_share = sys_jump_bps / total_bps.max_val(T::from_f64(1e-6));

    CremersDriessenMaenhoutOptionCreditAnalytics {
        diffusive_credit_spread_bps: diff_bps,
        jump_skew_credit_spread_bps: jump_bps,
        systematic_jump_premium_share: sys_share,
        total_option_implied_spread_bps: total_bps,
    }
}

#[cfg(test)]
mod cremers_driessen_maenhout_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cdmw_option_credit_invariants_and_ad_parity() {
        let x0 = [0.31, 0.075, 0.19, 0.055, 0.44, 2.4];
        let mk = |v: [f64; 6]| CremersDriessenMaenhoutOptionCreditSpec {
            atm_implied_volatility: v[0],
            otm_put_volatility_skew: v[1],
            market_implied_volatility: v[2],
            market_put_skew: v[3],
            firm_leverage: v[4],
            jump_risk_premium_multiplier: v[5],
        };
        let base = evaluate_cremers_driessen_maenhout_option_skew_credit_spread(&mk(x0));
        assert!(base.diffusive_credit_spread_bps > 0.0);
        assert!(base.jump_skew_credit_spread_bps > 0.0);
        assert!(base.total_option_implied_spread_bps > base.diffusive_credit_spread_bps);

        let ad = evaluate_cremers_driessen_maenhout_option_skew_credit_spread(
            &CremersDriessenMaenhoutOptionCreditSpec {
                atm_implied_volatility: Dual::<6>::variable(x0[0], 0),
                otm_put_volatility_skew: Dual::<6>::variable(x0[1], 1),
                market_implied_volatility: Dual::<6>::variable(x0[2], 2),
                market_put_skew: Dual::<6>::variable(x0[3], 3),
                firm_leverage: Dual::<6>::variable(x0[4], 4),
                jump_risk_premium_multiplier: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &CremersDriessenMaenhoutOptionCreditAnalytics<f64>| {
            a.total_option_implied_spread_bps + 100.0 * a.systematic_jump_premium_share
        };
        let ad_obj = ad.total_option_implied_spread_bps
            + Dual::from_f64(100.0) * ad.systematic_jump_premium_share;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_cremers_driessen_maenhout_option_skew_credit_spread(&mk(xp)))
                - obj(&evaluate_cremers_driessen_maenhout_option_skew_credit_spread(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
