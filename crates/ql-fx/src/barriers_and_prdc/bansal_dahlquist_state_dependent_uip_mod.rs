
use ql_ad::Real;

/// Specification for the Bansal & Dahlquist (2000, *Journal of Business*
/// 73(2), 115–144) state-dependent Uncovered Interest Parity (UIP) model
/// ("The Forward Premium Puzzle: Different Tales from Developed and Emerging
/// Economies"), capturing the sign switch in Fama slope between low-inflation
/// developed states ($\beta < 0$) and high-inflation emerging states ($\beta > 0$).
#[derive(Debug, Clone, Copy)]
pub struct BansalDahlquistStateDependentUipSpec<T: Real> {
    /// Domestic-minus-foreign nominal interest differential $i_t^d - i_t^f$ in bps (e.g., `165.0`).
    pub nominal_rate_differential_bps: T,
    /// Foreign annual inflation rate $\pi_t^f$ in decimal (e.g., `0.024`).
    pub foreign_inflation_rate: T,
    /// Sovereign per-capita GDP / institutional resilience score $g_{\text{dev}} \in (0, 1)$ (e.g., `0.82`).
    pub institutional_development_score: T,
    /// Global dollar risk-appetite volatility $\sigma_{\text{G}}$ (e.g., `0.11`).
    pub global_dollar_volatility: T,
    /// Country sovereign default / convertibility spread in bps (e.g., `45.0`).
    pub sovereign_risk_spread_bps: T,
}

/// Analytics returned by [`evaluate_bansal_dahlquist_state_dependent_uip_asymmetry`].
#[derive(Debug, Clone, Copy)]
pub struct BansalDahlquistStateDependentUipAnalytics<T: Real> {
    /// State-dependent conditional UIP Fama slope $\beta_{\text{UIP}}(\pi_t^f, g_{\text{dev}})$.
    pub conditional_fama_uip_slope: T,
    /// Expected annualized exchange-rate depreciation in basis points.
    pub expected_fx_depreciation_bps: T,
    /// Expected currency excess return (carry + spot change) in basis points.
    pub expected_currency_excess_return_bps: T,
    /// Smooth regime weight on the developed-market forward-bias anomaly $\in (0, 1)$.
    pub developed_anomaly_regime_weight: T,
}

/// Evaluates the Bansal & Dahlquist (2000) state-dependent UIP slope and
/// conditional FX excess return.
#[inline]
pub fn evaluate_bansal_dahlquist_state_dependent_uip_asymmetry<T: Real>(
    spec: &BansalDahlquistStateDependentUipSpec<T>,
) -> BansalDahlquistStateDependentUipAnalytics<T> {
    let one = T::from_f64(1.0);
    let di_bps = spec.nominal_rate_differential_bps;
    let pi_f = spec.foreign_inflation_rate.max_val(T::from_f64(0.001));
    let g_dev = spec
        .institutional_development_score
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));
    let sig_g = spec.global_dollar_volatility.max_val(T::from_f64(0.01));
    let sov_bps = spec.sovereign_risk_spread_bps.max_val(T::from_f64(1.0));

    // Smooth transition between developed low-inflation anomaly regime and high-inflation PPP pass-through
    let z_reg = T::from_f64(4.5) * (g_dev - T::from_f64(0.50))
        - T::from_f64(18.0) * (pi_f - T::from_f64(0.06))
        - T::from_f64(0.004) * sov_bps;
    let w_dev = one / (one + (-z_reg).exp());

    let beta_dev = -T::from_f64(0.85) * (one + T::from_f64(1.5) * sig_g);
    let beta_em = T::from_f64(0.78);
    let beta_cond = w_dev * beta_dev + (one - w_dev) * beta_em;

    let exp_dep_bps = beta_cond * di_bps;
    let excess_ret_bps = di_bps - exp_dep_bps;

    BansalDahlquistStateDependentUipAnalytics {
        conditional_fama_uip_slope: beta_cond,
        expected_fx_depreciation_bps: exp_dep_bps,
        expected_currency_excess_return_bps: excess_ret_bps,
        developed_anomaly_regime_weight: w_dev,
    }
}

#[cfg(test)]
mod bansal_dahlquist_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bansal_dahlquist_uip_invariants_and_ad_parity() {
        let x0 = [165.0, 0.024, 0.82, 0.11, 45.0];
        let mk = |v: [f64; 5]| BansalDahlquistStateDependentUipSpec {
            nominal_rate_differential_bps: v[0],
            foreign_inflation_rate: v[1],
            institutional_development_score: v[2],
            global_dollar_volatility: v[3],
            sovereign_risk_spread_bps: v[4],
        };
        let base = evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(&mk(x0));
        assert!(base.developed_anomaly_regime_weight > 0.70);
        assert!(base.conditional_fama_uip_slope < -0.40);
        assert!(base.expected_currency_excess_return_bps > 200.0);

        let ad = evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
            &BansalDahlquistStateDependentUipSpec {
                nominal_rate_differential_bps: Dual::<5>::variable(x0[0], 0),
                foreign_inflation_rate: Dual::<5>::variable(x0[1], 1),
                institutional_development_score: Dual::<5>::variable(x0[2], 2),
                global_dollar_volatility: Dual::<5>::variable(x0[3], 3),
                sovereign_risk_spread_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &BansalDahlquistStateDependentUipAnalytics<f64>| {
            a.expected_currency_excess_return_bps + 10.0 * a.conditional_fama_uip_slope
        };
        let ad_obj = ad.expected_currency_excess_return_bps
            + Dual::from_f64(10.0) * ad.conditional_fama_uip_slope;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
                &mk(xp),
            )) - obj(&evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
