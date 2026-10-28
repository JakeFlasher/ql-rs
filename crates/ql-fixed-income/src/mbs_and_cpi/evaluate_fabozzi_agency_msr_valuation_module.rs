// Fabozzi (2012) & Hayre (2001) Agency Mortgage Servicing Rights (`MSR`) Net Servicing
// Strip, S-Curve Prepayment Velocity & Recapture Convexity Engine.

use ql_ad::Real;

#[derive(Debug, Clone, Copy)]
pub struct FabozziAgencyMsrValuationSpec<T: Real = f64> {
    pub gross_servicing_fee_rate: T,
    pub ancillary_float_income_rate: T,
    pub annual_servicing_cost_rate: T,
    pub wac_mortgage_coupon: T,
    pub current_primary_mortgage_rate: T,
    pub base_turnover_cpr: T,
    pub max_refi_cpr: T,
    pub refi_scurve_steepness_kappa: T,
    pub lender_recapture_fraction_alpha: T,
    pub ois_discount_plus_oas_rate: T,
}

#[derive(Debug, Clone, Copy)]
pub struct FabozziAgencyMsrValuationReport<T: Real = f64> {
    pub net_servicing_strip_bps: T,
    pub scurve_conditional_prepayment_rate: T,
    pub unmitigated_msr_fair_value_pct: T,
    pub recapture_adjusted_msr_fair_value_pct: T,
    pub msr_servicing_multiple_x: T,
    pub effective_mortgage_rate_duration: T,
    pub recapture_value_uplift_bps: T,
}

#[allow(clippy::too_many_arguments)]
fn msr_recap_value<T: Real>(
    s_net: T,
    wac: T,
    r_mtg: T,
    cpr_base: T,
    cpr_max: T,
    kappa: T,
    alpha_recap: T,
    y_disc: T,
) -> (T, T, T, T) {
    let refi_incentive = wac - r_mtg - T::from_f64(0.0050);
    let cpr = cpr_base + (cpr_max - cpr_base) / (T::one() + (-kappa * refi_incentive).exp());
    let a_sched = T::from_f64(0.022);
    let lam_gross = cpr + a_sched * (T::one() - cpr);
    let lam_eff = (T::one() - alpha_recap) * cpr + a_sched * (T::one() - cpr);
    let horizon = T::from_f64(10.0);

    let r_gross = (y_disc + lam_gross).max_val(T::from_f64(1e-4));
    let r_eff = (y_disc + lam_eff).max_val(T::from_f64(1e-4));
    let ann_gross = (T::one() - (-r_gross * horizon).exp()) / r_gross;
    let ann_recap = (T::one() - (-r_eff * horizon).exp()) / r_eff;

    let v_gross = T::from_f64(100.0) * s_net * ann_gross;
    let v_recap = T::from_f64(100.0) * s_net * ann_recap;
    (cpr, v_gross, v_recap, ann_recap)
}

pub fn evaluate_fabozzi_agency_msr_valuation<T: Real>(
    spec: &FabozziAgencyMsrValuationSpec<T>,
) -> FabozziAgencyMsrValuationReport<T> {
    let s_net = (spec.gross_servicing_fee_rate + spec.ancillary_float_income_rate
        - spec.annual_servicing_cost_rate)
        .max_val(T::from_f64(1e-5));
    let net_bps = s_net * T::from_f64(10_000.0);

    let cpr_base = spec.base_turnover_cpr.max_val(T::from_f64(0.01));
    let cpr_max = spec.max_refi_cpr.max_val(cpr_base + T::from_f64(0.05));
    let kappa = spec.refi_scurve_steepness_kappa.max_val(T::one());
    let alpha = spec
        .lender_recapture_fraction_alpha
        .max_val(T::zero())
        .min_val(T::from_f64(0.90));
    let y_disc = spec.ois_discount_plus_oas_rate.max_val(T::from_f64(0.01));

    let (cpr, v_gross, v_recap, mult) = msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );

    let dr = T::from_f64(0.0025);
    let (_, _, v_up, _) = msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate + dr,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );
    let (_, _, v_dn, _) = msr_recap_value(
        s_net,
        spec.wac_mortgage_coupon,
        spec.current_primary_mortgage_rate - dr,
        cpr_base,
        cpr_max,
        kappa,
        alpha,
        y_disc,
    );
    // Effective duration D = -(V(r + dr) - V(r - dr)) / (2 dr V) < 0 for IO-like MSR strip
    let eff_dur = -(v_up - v_dn) / (T::from_f64(2.0) * dr * v_recap.max_val(T::from_f64(1e-6)));
    let uplift_bps = (v_recap - v_gross) * T::from_f64(100.0);

    FabozziAgencyMsrValuationReport {
        net_servicing_strip_bps: net_bps,
        scurve_conditional_prepayment_rate: cpr,
        unmitigated_msr_fair_value_pct: v_gross,
        recapture_adjusted_msr_fair_value_pct: v_recap,
        msr_servicing_multiple_x: mult,
        effective_mortgage_rate_duration: eff_dur,
        recapture_value_uplift_bps: uplift_bps,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fabozzi_agency_msr_valuation_invariants_and_ad_parity() {
        let spec = FabozziAgencyMsrValuationSpec {
            gross_servicing_fee_rate: 0.0025,
            ancillary_float_income_rate: 0.0004,
            annual_servicing_cost_rate: 0.0006,
            wac_mortgage_coupon: 0.060,
            current_primary_mortgage_rate: 0.052,
            base_turnover_cpr: 0.06,
            max_refi_cpr: 0.42,
            refi_scurve_steepness_kappa: 120.0,
            lender_recapture_fraction_alpha: 0.28,
            ois_discount_plus_oas_rate: 0.075,
        };
        let rep = evaluate_fabozzi_agency_msr_valuation(&spec);
        assert!(rep.recapture_adjusted_msr_fair_value_pct > rep.unmitigated_msr_fair_value_pct);
        assert!(rep.effective_mortgage_rate_duration < 0.0);
        assert!(rep.msr_servicing_multiple_x > 2.0);

        let h = 1e-6;
        let r_ad = evaluate_fabozzi_agency_msr_valuation(&FabozziAgencyMsrValuationSpec {
            gross_servicing_fee_rate: Dual::<1>::from_value(spec.gross_servicing_fee_rate),
            ancillary_float_income_rate: Dual::<1>::from_value(spec.ancillary_float_income_rate),
            annual_servicing_cost_rate: Dual::<1>::from_value(spec.annual_servicing_cost_rate),
            wac_mortgage_coupon: Dual::<1>::from_value(spec.wac_mortgage_coupon),
            current_primary_mortgage_rate: Dual::<1>::variable(
                spec.current_primary_mortgage_rate,
                0,
            ),
            base_turnover_cpr: Dual::<1>::from_value(spec.base_turnover_cpr),
            max_refi_cpr: Dual::<1>::from_value(spec.max_refi_cpr),
            refi_scurve_steepness_kappa: Dual::<1>::from_value(spec.refi_scurve_steepness_kappa),
            lender_recapture_fraction_alpha: Dual::<1>::from_value(
                spec.lender_recapture_fraction_alpha,
            ),
            ois_discount_plus_oas_rate: Dual::<1>::from_value(spec.ois_discount_plus_oas_rate),
        });
        let mut sp = spec;
        sp.current_primary_mortgage_rate += h;
        let mut sm = spec;
        sm.current_primary_mortgage_rate -= h;
        let fd = (evaluate_fabozzi_agency_msr_valuation(&sp).recapture_adjusted_msr_fair_value_pct
            - evaluate_fabozzi_agency_msr_valuation(&sm).recapture_adjusted_msr_fair_value_pct)
            / (2.0 * h);
        assert!((r_ad.recapture_adjusted_msr_fair_value_pct.d[0] - fd).abs() < 1e-5);
    }
}
