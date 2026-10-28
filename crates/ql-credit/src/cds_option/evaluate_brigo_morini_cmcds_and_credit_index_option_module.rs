
use ql_ad::Real;
#[derive(Clone, Debug)]
pub struct BrigoMoriniCmcdsCreditOptionSpec<T: Real = f64> {
    pub reset_times: Vec<T>,
    pub forward_cds_spreads: Vec<T>,
    pub spread_volatility: T,
    pub annuity_convexity_gamma: T,
    pub flat_par_cds_spread: T,
    pub option_expiry: T,
    pub option_strike_spread: T,
    pub risky_pv01_annuity: T,
    pub hazard_rate: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Copy, Debug)]
pub struct BrigoMoriniCmcdsCreditOptionReport<T: Real = f64> {
    pub cmcds_convexity_uplift_bps: T,
    pub cmcds_equilibrium_participation_rate: T,
    pub front_end_protection_pv: T,
    pub fep_adjusted_forward_spread: T,
    pub fep_adjusted_strike_spread: T,
    pub morini_brigo_payer_swaption_pv: T,
    pub naive_unadjusted_swaption_pv: T,
}
pub fn evaluate_brigo_morini_cmcds_and_credit_index_option<T: Real>(
    s: &BrigoMoriniCmcdsCreditOptionSpec<T>,
) -> BrigoMoriniCmcdsCreditOptionReport<T> {
    let mut den = T::zero();
    let mut num = T::zero();
    let mut up = T::zero();
    for i in 0..s.reset_times.len().min(s.forward_cds_spreads.len()) {
        let t = s.reset_times[i];
        let dt = if i == 0 { t } else { t - s.reset_times[i - 1] };
        let w = dt * (-s.risk_free_rate * t).exp() * (-s.hazard_rate * t).exp();
        let u = (s.annuity_convexity_gamma * s.spread_volatility * s.spread_volatility * t).exp();
        den += w * s.forward_cds_spreads[i] * u;
        num += w * s.flat_par_cds_spread;
        up += w * s.forward_cds_spreads[i] * (u - T::one());
    }
    let part = (num / den.max_val(T::from_f64(1e-8))).min_val(T::one());
    let df = (-s.risk_free_rate * s.option_expiry).exp();
    let surv = (-s.hazard_rate * s.option_expiry).exp();
    let fep = (T::one() - s.recovery_rate) * (T::one() - surv) * df;
    let adjf = s.flat_par_cds_spread + fep / s.risky_pv01_annuity.max_val(T::from_f64(1e-8));
    let adjk = s.option_strike_spread + fep / s.risky_pv01_annuity.max_val(T::from_f64(1e-8));
    let vol = s.spread_volatility * s.option_expiry.sqrt();
    let d1 = ((adjf / adjk.max_val(T::from_f64(1e-8))).ln() + T::from_f64(0.5) * vol * vol)
        / vol.max_val(T::from_f64(1e-8));
    let d2 = d1 - vol;
    let pv = s.risky_pv01_annuity * (adjf * d1.norm_cdf() - adjk * d2.norm_cdf()) * df;
    let d1_naive = ((s.flat_par_cds_spread / s.option_strike_spread.max_val(T::from_f64(1e-8)))
        .ln()
        + T::from_f64(0.5) * vol * vol)
        / vol.max_val(T::from_f64(1e-8));
    let d2_naive = d1_naive - vol;
    let naive = s.risky_pv01_annuity
        * (s.flat_par_cds_spread * d1_naive.norm_cdf()
            - s.option_strike_spread * d2_naive.norm_cdf())
        * df;
    BrigoMoriniCmcdsCreditOptionReport {
        cmcds_convexity_uplift_bps: up / den.max_val(T::from_f64(1e-8)) * T::from_f64(1e4),
        cmcds_equilibrium_participation_rate: part,
        front_end_protection_pv: fep,
        fep_adjusted_forward_spread: adjf,
        fep_adjusted_strike_spread: adjk,
        morini_brigo_payer_swaption_pv: pv,
        naive_unadjusted_swaption_pv: naive,
    }
}
#[cfg(test)]
mod domain_suite_44_tests {
    use super::*;
    use ql_ad::Dual;

    fn spec<T: Real>(x: T) -> BrigoMoriniCmcdsCreditOptionSpec<T> {
        BrigoMoriniCmcdsCreditOptionSpec {
            reset_times: vec![T::one(), T::from_f64(2.0)],
            forward_cds_spreads: vec![T::from_f64(0.01), T::from_f64(0.01)],
            spread_volatility: T::from_f64(0.2),
            annuity_convexity_gamma: T::from_f64(0.5),
            flat_par_cds_spread: T::from_f64(0.01) + x,
            option_expiry: T::one(),
            option_strike_spread: T::from_f64(0.01),
            risky_pv01_annuity: T::from_f64(4.0),
            hazard_rate: T::from_f64(0.02),
            recovery_rate: T::from_f64(0.4),
            risk_free_rate: T::from_f64(0.02),
        }
    }

    #[test]
    fn fep_positive() {
        let r = evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(0.0));
        assert!(r.cmcds_equilibrium_participation_rate < 1.0);
        assert!(r.fep_adjusted_forward_spread > 0.01);
        let h = 1e-6;
        let fd = (evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(h))
            .morini_brigo_payer_swaption_pv
            - evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(-h))
                .morini_brigo_payer_swaption_pv)
            / (2.0 * h);
        let ad =
            evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(Dual::<1>::variable(0.0, 0)))
                .morini_brigo_payer_swaption_pv;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
    }
}
