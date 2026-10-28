
use ql_ad::Real;

/// Specification for the Jurek (2014, *Journal of Finance* 69(3), 935–981)
/// crash-neutral FX carry trade engine decomposing unhedged currency carry
/// excess returns using deep out-of-the-money (10-delta / 25-delta) FX put
/// options and risk reversals.
#[derive(Debug, Clone, Copy)]
pub struct JurekCrashNeutralFxCarrySpec<T: Real> {
    /// Forward interest-rate differential $i^f - i^d$ in basis points (e.g., `420.0`).
    pub interest_rate_differential_bps: T,
    /// Expected physical depreciation of high-yield currency in bps (e.g., `85.0`).
    pub expected_depreciation_bps: T,
    /// 25-delta FX risk-reversal implied volatility skew $RR_{25}$ (e.g., `0.032`).
    pub risk_reversal_25d_vol: T,
    /// 10-delta OTM put crash protection premium in basis points (e.g., `95.0`).
    pub otm_put_crash_cost_bps: T,
    /// Put option Black–Scholes delta $|\Delta_p|$ used for delta-adjustment (e.g., `0.10`).
    pub put_option_abs_delta: T,
}

/// Analytics returned by [`evaluate_jurek_crash_neutral_delta_hedged_fx_carry`].
#[derive(Debug, Clone, Copy)]
pub struct JurekCrashNeutralFxCarryAnalytics<T: Real> {
    /// Unhedged currency carry trade expected excess return in basis points.
    pub unhedged_carry_excess_return_bps: T,
    /// Delta-adjusted crash insurance cost in basis points.
    pub delta_adjusted_crash_hedge_cost_bps: T,
    /// Crash-neutral (put-protected) currency carry excess return in basis points.
    pub crash_neutral_carry_return_bps: T,
    /// Share of unhedged carry excess return explained by currency crash risk premium.
    pub crash_risk_premium_share: T,
}

/// Evaluates the Jurek (2014) crash-neutral and delta-hedged FX carry trade
/// excess return decomposition.
#[inline]
pub fn evaluate_jurek_crash_neutral_delta_hedged_fx_carry<T: Real>(
    spec: &JurekCrashNeutralFxCarrySpec<T>,
) -> JurekCrashNeutralFxCarryAnalytics<T> {
    let one = T::from_f64(1.0);
    let ir_diff = spec.interest_rate_differential_bps;
    let exp_dep = spec.expected_depreciation_bps;
    let rr25 = spec.risk_reversal_25d_vol.max_val(T::from_f64(0.001));
    let put_cost = spec.otm_put_crash_cost_bps.max_val(T::from_f64(5.0));
    let delta_p = spec
        .put_option_abs_delta
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.45));

    let unhedged_bps = ir_diff - exp_dep;
    // Delta-hedged carry scales spot exposure by (1 + |Delta_p|) and adds skew cost
    let hedge_cost_bps = (put_cost * (one + T::from_f64(4.5) * rr25)
        - delta_p * unhedged_bps * T::from_f64(0.35))
        / (one - delta_p);
    let crash_neutral_bps = unhedged_bps - hedge_cost_bps;
    let crash_share = hedge_cost_bps / unhedged_bps.abs().max_val(T::from_f64(10.0));

    JurekCrashNeutralFxCarryAnalytics {
        unhedged_carry_excess_return_bps: unhedged_bps,
        delta_adjusted_crash_hedge_cost_bps: hedge_cost_bps,
        crash_neutral_carry_return_bps: crash_neutral_bps,
        crash_risk_premium_share: crash_share,
    }
}

#[cfg(test)]
mod jurek_crash_neutral_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jurek_crash_neutral_fx_invariants_and_ad_parity() {
        let x0 = [420.0, 85.0, 0.032, 95.0, 0.10];
        let mk = |v: [f64; 5]| JurekCrashNeutralFxCarrySpec {
            interest_rate_differential_bps: v[0],
            expected_depreciation_bps: v[1],
            risk_reversal_25d_vol: v[2],
            otm_put_crash_cost_bps: v[3],
            put_option_abs_delta: v[4],
        };
        let base = evaluate_jurek_crash_neutral_delta_hedged_fx_carry(&mk(x0));
        assert!(base.unhedged_carry_excess_return_bps > 300.0);
        assert!(base.crash_neutral_carry_return_bps > 150.0);
        assert!(base.crash_risk_premium_share > 0.10 && base.crash_risk_premium_share < 0.60);

        let ad =
            evaluate_jurek_crash_neutral_delta_hedged_fx_carry(&JurekCrashNeutralFxCarrySpec {
                interest_rate_differential_bps: Dual::<5>::variable(x0[0], 0),
                expected_depreciation_bps: Dual::<5>::variable(x0[1], 1),
                risk_reversal_25d_vol: Dual::<5>::variable(x0[2], 2),
                otm_put_crash_cost_bps: Dual::<5>::variable(x0[3], 3),
                put_option_abs_delta: Dual::<5>::variable(x0[4], 4),
            });
        let obj = |a: &JurekCrashNeutralFxCarryAnalytics<f64>| {
            a.crash_neutral_carry_return_bps + 100.0 * a.crash_risk_premium_share
        };
        let ad_obj =
            ad.crash_neutral_carry_return_bps + Dual::from_f64(100.0) * ad.crash_risk_premium_share;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_jurek_crash_neutral_delta_hedged_fx_carry(&mk(xp)))
                - obj(&evaluate_jurek_crash_neutral_delta_hedged_fx_carry(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
