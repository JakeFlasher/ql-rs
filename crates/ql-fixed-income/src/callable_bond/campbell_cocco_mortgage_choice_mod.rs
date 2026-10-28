
use ql_ad::Real;

/// Specification for the Campbell & Cocco (2003, *Quarterly Journal of
/// Economics* 118(4), 1449–1494) household mortgage choice model between
/// fixed-rate mortgages (FRM, exposed to nominal wealth risk under low
/// inflation) and adjustable-rate mortgages (ARM, exposed to real income /
/// payment shock risk when real rates spike).
#[derive(Debug, Clone, Copy)]
pub struct CampbellCoccoMortgageChoiceSpec<T: Real> {
    /// Expected inflation volatility $\sigma_\pi$ (e.g., `0.024`).
    pub inflation_volatility: T,
    /// Real interest-rate volatility $\sigma_r$ (e.g., `0.018`).
    pub real_rate_volatility: T,
    /// Loan-to-income ratio $L/Y$ (e.g., `3.4`).
    pub loan_to_income_ratio: T,
    /// Household relative risk aversion $\gamma$ (e.g., `3.5`).
    pub household_risk_aversion: T,
    /// Labor-income volatility $\sigma_y$ (e.g., `0.085`).
    pub labor_income_volatility: T,
    /// Prepayment refinancing cost $c_{\text{refi}}$ in decimal (e.g., `0.015`).
    pub refinancing_cost_fraction: T,
}

/// Analytics returned by [`evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread`].
#[derive(Debug, Clone, Copy)]
pub struct CampbellCoccoMortgageChoiceAnalytics<T: Real> {
    /// FRM real-wealth inflation risk penalty in basis points.
    pub frm_wealth_risk_penalty_bps: T,
    /// ARM real payment-shock income risk penalty in basis points.
    pub arm_income_risk_penalty_bps: T,
    /// Refinancing option value of callable FRM in basis points.
    pub frm_refinancing_option_value_bps: T,
    /// Welfare-equivalent ARM-over-FRM certainty-equivalent spread in bps.
    pub arm_over_frm_welfare_spread_bps: T,
}

/// Evaluates the Campbell & Cocco (2003) FRM vs. ARM household mortgage
/// welfare and certainty-equivalent spread decomposition.
#[inline]
pub fn evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread<T: Real>(
    spec: &CampbellCoccoMortgageChoiceSpec<T>,
) -> CampbellCoccoMortgageChoiceAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_pi = spec.inflation_volatility.max_val(T::from_f64(0.002));
    let sig_r = spec.real_rate_volatility.max_val(T::from_f64(0.002));
    let lti = spec.loan_to_income_ratio.max_val(T::from_f64(0.5));
    let gamma = spec.household_risk_aversion.max_val(T::from_f64(0.5));
    let sig_y = spec.labor_income_volatility.max_val(T::from_f64(0.01));
    let c_refi = spec.refinancing_cost_fraction.max_val(T::from_f64(0.001));

    let bps_scale = T::from_f64(10_000.0);
    let frm_wealth_bps =
        T::from_f64(0.5) * gamma * lti * sig_pi * sig_pi * T::from_f64(8.5) * bps_scale;
    let borrowing_constraint_mult = one + T::from_f64(2.2) * sig_y * lti;
    let arm_income_bps = T::from_f64(0.5)
        * gamma
        * lti
        * (sig_r * sig_r + T::from_f64(0.35) * sig_pi * sig_r)
        * borrowing_constraint_mult
        * T::from_f64(6.0)
        * bps_scale;

    let total_rate_vol = (sig_pi * sig_pi + sig_r * sig_r).sqrt();
    let refi_opt_bps =
        (T::from_f64(0.42) * total_rate_vol / (one + T::from_f64(18.0) * c_refi)) * bps_scale;
    let welfare_spread_bps =
        frm_wealth_bps - refi_opt_bps * T::from_f64(0.35) + arm_income_bps * T::from_f64(0.45);

    CampbellCoccoMortgageChoiceAnalytics {
        frm_wealth_risk_penalty_bps: frm_wealth_bps,
        arm_income_risk_penalty_bps: arm_income_bps,
        frm_refinancing_option_value_bps: refi_opt_bps,
        arm_over_frm_welfare_spread_bps: welfare_spread_bps,
    }
}

#[cfg(test)]
mod campbell_cocco_mortgage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_cocco_mortgage_invariants_and_ad_parity() {
        let x0 = [0.024, 0.018, 3.4, 3.5, 0.085, 0.015];
        let mk = |v: [f64; 6]| CampbellCoccoMortgageChoiceSpec {
            inflation_volatility: v[0],
            real_rate_volatility: v[1],
            loan_to_income_ratio: v[2],
            household_risk_aversion: v[3],
            labor_income_volatility: v[4],
            refinancing_cost_fraction: v[5],
        };
        let base = evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(&mk(x0));
        assert!(base.frm_wealth_risk_penalty_bps > 0.0);
        assert!(base.arm_income_risk_penalty_bps > 0.0);
        assert!(base.frm_refinancing_option_value_bps > 0.0);

        let ad = evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
            &CampbellCoccoMortgageChoiceSpec {
                inflation_volatility: Dual::<6>::variable(x0[0], 0),
                real_rate_volatility: Dual::<6>::variable(x0[1], 1),
                loan_to_income_ratio: Dual::<6>::variable(x0[2], 2),
                household_risk_aversion: Dual::<6>::variable(x0[3], 3),
                labor_income_volatility: Dual::<6>::variable(x0[4], 4),
                refinancing_cost_fraction: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &CampbellCoccoMortgageChoiceAnalytics<f64>| {
            a.arm_over_frm_welfare_spread_bps + a.frm_refinancing_option_value_bps
        };
        let ad_obj = ad.arm_over_frm_welfare_spread_bps + ad.frm_refinancing_option_value_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
                &mk(xp),
            )) - obj(&evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
