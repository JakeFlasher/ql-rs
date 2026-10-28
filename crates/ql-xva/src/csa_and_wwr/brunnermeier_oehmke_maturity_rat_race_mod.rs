use ql_ad::Real;

/// Specification for the Brunnermeier & Oehmke (2013, *Journal of Finance*
/// 68(2), 483–521) "Maturity Rat Race" model of creditor maturity shortening,
/// rollover dilution externality, and short-term funding liquidity XVA.
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierOehmkeMaturityRatRaceXvaSpec<T: Real> {
    /// Interim fundamental asset information volatility $\sigma_{\text{info}}$ (e.g., `0.26`).
    pub interim_signal_volatility: T,
    /// Premature asset fire-sale liquidation discount $\Delta_{\text{liq}} \in (0, 1)$ (e.g., `0.32`).
    pub fire_sale_liquidation_discount: T,
    /// Short-term debt rollover share $\alpha_{\text{ST}} \in (0, 1)$ (e.g., `0.64`).
    pub short_term_debt_fraction: T,
    /// Baseline long-term credit spread in basis points (e.g., `125.0`).
    pub baseline_long_term_spread_bps: T,
    /// Creditor rollover coordination fragility $\eta_{\text{coord}}$ (e.g., `0.48`).
    pub rollover_fragility_intensity: T,
}

/// Analytics returned by [`evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva`].
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T: Real> {
    /// Dilution externality imposed on unmatured long-term creditors in bps.
    pub long_term_dilution_externality_bps: T,
    /// Equilibrium short-term rollover FVA/LVA spread in bps.
    pub rollover_rat_race_fva_bps: T,
    /// Total maturity-shortened counterparty credit & funding spread in bps.
    pub total_rat_race_xva_spread_bps: T,
    /// Equilibrium incentive to shorten debt maturity (rat-race wedge $> 0$).
    pub maturity_shortening_incentive_bps: T,
}

/// Evaluates the Brunnermeier & Oehmke (2013) maturity rat race rollover
/// dilution externality and funding XVA spread.
#[inline]
pub fn evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva<T: Real>(
    spec: &BrunnermeierOehmkeMaturityRatRaceXvaSpec<T>,
) -> BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_i = spec.interim_signal_volatility.max_val(T::from_f64(0.02));
    let fire_disc = spec
        .fire_sale_liquidation_discount
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.95));
    let alpha_st = spec
        .short_term_debt_fraction
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let s_base = spec.baseline_long_term_spread_bps.max_val(T::from_f64(5.0));
    let eta = spec.rollover_fragility_intensity.max_val(T::from_f64(0.02));

    // Short-term creditors reprice or withdraw on negative interim news sig_i,
    // shifting liquidation loss onto remaining long-term creditors
    let dilution_bps = s_base * sig_i * alpha_st * (one + fire_disc) * T::from_f64(1.45);
    // Inefficient early liquidation loss from rollover failure
    let rollover_fva_bps =
        s_base * fire_disc * alpha_st * alpha_st * (one + eta * sig_i) * T::from_f64(1.20);
    let total_xva_bps = s_base + dilution_bps + rollover_fva_bps;

    // Individual creditor's gain from shortening maturity = priority capture minus shared run cost
    let shorten_incentive_bps = s_base
        * sig_i
        * (one - T::from_f64(0.35) * alpha_st)
        * (one + T::from_f64(0.5) * eta)
        * T::from_f64(0.85);

    BrunnermeierOehmkeMaturityRatRaceXvaAnalytics {
        long_term_dilution_externality_bps: dilution_bps,
        rollover_rat_race_fva_bps: rollover_fva_bps,
        total_rat_race_xva_spread_bps: total_xva_bps,
        maturity_shortening_incentive_bps: shorten_incentive_bps,
    }
}

#[cfg(test)]
mod brunnermeier_oehmke_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_oehmke_rat_race_invariants_and_ad_parity() {
        let x0 = [0.26, 0.32, 0.64, 125.0, 0.48];
        let mk = |v: [f64; 5]| BrunnermeierOehmkeMaturityRatRaceXvaSpec {
            interim_signal_volatility: v[0],
            fire_sale_liquidation_discount: v[1],
            short_term_debt_fraction: v[2],
            baseline_long_term_spread_bps: v[3],
            rollover_fragility_intensity: v[4],
        };
        let base = evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(x0));
        assert!(base.long_term_dilution_externality_bps > 20.0);
        assert!(base.rollover_rat_race_fva_bps > 15.0);
        assert!(base.total_rat_race_xva_spread_bps > 160.0);
        assert!(base.maturity_shortening_incentive_bps > 10.0);

        let ad = evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
            &BrunnermeierOehmkeMaturityRatRaceXvaSpec {
                interim_signal_volatility: Dual::<5>::variable(x0[0], 0),
                fire_sale_liquidation_discount: Dual::<5>::variable(x0[1], 1),
                short_term_debt_fraction: Dual::<5>::variable(x0[2], 2),
                baseline_long_term_spread_bps: Dual::<5>::variable(x0[3], 3),
                rollover_fragility_intensity: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<f64>| {
            a.total_rat_race_xva_spread_bps + a.maturity_shortening_incentive_bps
        };
        let ad_obj = ad.total_rat_race_xva_spread_bps + ad.maturity_shortening_incentive_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(xp)))
                - obj(&evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
