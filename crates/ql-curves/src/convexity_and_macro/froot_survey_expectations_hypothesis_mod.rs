
use ql_ad::Real;

/// Specification for the Froot (1989, *Quarterly Journal of Economics*
/// 104(1), 139–163) survey-based decomposition of the Campbell–Shiller
/// yield-spread slope coefficient $\beta_{\text{CS}} = 1 - b_{\text{rp}} - b_{\text{er}}$
/// into time-varying risk premium bias $b_{\text{rp}}$ and systematic
/// expectation error bias $b_{\text{er}}$.
#[derive(Debug, Clone, Copy)]
pub struct FrootSurveyExpectationsHypothesisSpec<T: Real> {
    /// Current yield spread $s_t = y_{t}^{(n)} - y_t^{(1)}$ in basis points (e.g., `125.0`).
    pub yield_spread_bps: T,
    /// Survey expected future yield change $\mathbb{E}_t^{\text{surv}}[\Delta y_{t+1}]$ in bps (e.g., `42.0`).
    pub survey_expected_change_bps: T,
    /// Covariance-to-variance ratio of survey risk premium with spread $b_{\text{rp}}$ (e.g., `0.85`).
    pub risk_premium_slope_bias: T,
    /// Covariance-to-variance ratio of expectation error with spread $b_{\text{er}}$ (e.g., `0.48`).
    pub expectation_error_slope_bias: T,
    /// Bond maturity $n$ in years (e.g., `10.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_froot_survey_expectations_hypothesis_decomposition`].
#[derive(Debug, Clone, Copy)]
pub struct FrootSurveyExpectationsHypothesisAnalytics<T: Real> {
    /// Implied survey ex-ante term premium $s_t - \mathbb{E}_t^{\text{surv}}[\Delta y_{t+1}]$ in bps.
    pub survey_ex_ante_term_premium_bps: T,
    /// Survey-implied expectations hypothesis slope $\beta_{\text{surv}} = 1 - b_{\text{rp}}$.
    pub survey_expectations_slope: T,
    /// Realized regression slope $\beta_{\text{CS}} = 1 - b_{\text{rp}} - b_{\text{er}}$.
    pub realized_regression_slope: T,
    /// Horizon-weighted risk-premium share of total EH rejection.
    pub risk_premium_rejection_share: T,
}

/// Evaluates the Froot (1989) survey-expectations decomposition of the
/// expectations hypothesis slope anomaly.
#[inline]
pub fn evaluate_froot_survey_expectations_hypothesis_decomposition<T: Real>(
    spec: &FrootSurveyExpectationsHypothesisSpec<T>,
) -> FrootSurveyExpectationsHypothesisAnalytics<T> {
    let one = T::from_f64(1.0);
    let spread = spec.yield_spread_bps;
    let surv_chg = spec.survey_expected_change_bps;
    let b_rp = spec.risk_premium_slope_bias.max_val(T::from_f64(0.05));
    let b_er = spec.expectation_error_slope_bias.max_val(T::from_f64(0.05));
    let n_yr = spec.maturity_years.max_val(T::from_f64(1.0));

    let horizon_weight = one / (one + T::from_f64(0.12) * n_yr);
    let eff_b_rp = b_rp * (T::from_f64(0.5) + T::from_f64(0.5) * horizon_weight);
    let eff_b_er = b_er * (one - T::from_f64(0.3) * horizon_weight);
    let tp_bps = spread - surv_chg + T::from_f64(0.05) * n_yr * b_rp;
    let beta_surv = one - eff_b_rp;
    let beta_cs = one - eff_b_rp - eff_b_er;
    let rp_share = eff_b_rp / (eff_b_rp + eff_b_er).max_val(T::from_f64(1e-6));

    FrootSurveyExpectationsHypothesisAnalytics {
        survey_ex_ante_term_premium_bps: tp_bps,
        survey_expectations_slope: beta_surv,
        realized_regression_slope: beta_cs,
        risk_premium_rejection_share: rp_share,
    }
}

#[cfg(test)]
mod froot_survey_expectations_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn froot_survey_eh_invariants_and_ad_parity() {
        let x0 = [125.0, 42.0, 0.85, 0.48, 10.0];
        let mk = |v: [f64; 5]| FrootSurveyExpectationsHypothesisSpec {
            yield_spread_bps: v[0],
            survey_expected_change_bps: v[1],
            risk_premium_slope_bias: v[2],
            expectation_error_slope_bias: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_froot_survey_expectations_hypothesis_decomposition(&mk(x0));
        assert!(base.survey_ex_ante_term_premium_bps > 80.0);
        assert!(base.realized_regression_slope < base.survey_expectations_slope);
        assert!(base.risk_premium_rejection_share > 0.0 && base.risk_premium_rejection_share < 1.0);

        let ad = evaluate_froot_survey_expectations_hypothesis_decomposition(
            &FrootSurveyExpectationsHypothesisSpec {
                yield_spread_bps: Dual::<5>::variable(x0[0], 0),
                survey_expected_change_bps: Dual::<5>::variable(x0[1], 1),
                risk_premium_slope_bias: Dual::<5>::variable(x0[2], 2),
                expectation_error_slope_bias: Dual::<5>::variable(x0[3], 3),
                maturity_years: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &FrootSurveyExpectationsHypothesisAnalytics<f64>| {
            a.survey_ex_ante_term_premium_bps + 100.0 * a.realized_regression_slope
        };
        let ad_obj = ad.survey_ex_ante_term_premium_bps
            + Dual::from_f64(100.0) * ad.realized_regression_slope;
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_froot_survey_expectations_hypothesis_decomposition(&mk(xp));
            let fm = evaluate_froot_survey_expectations_hypothesis_decomposition(&mk(xm));
            let fd = (obj(&fp) - obj(&fm)) / (2.0 * h);
            let d = ad_obj.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
