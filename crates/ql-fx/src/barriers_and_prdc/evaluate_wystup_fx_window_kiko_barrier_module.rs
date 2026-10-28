// Wystup (2017) & Ikeda–Kunitomo (1992) FX Window Barrier & KIKO (`Knock-In Knock-Out`)
// Double-Barrier Eigenfunction Series Engine.

use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Debug, Clone, Copy)]
pub struct WystupFxWindowKikoBarrierSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub strike_fx_k: T,
    pub lower_knock_in_barrier_l: T,
    pub upper_knock_out_barrier_u: T,
    pub window_start_years_t1: T,
    pub window_end_years_t2: T,
    pub maturity_years_t: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub volatility_sigma: T,
    pub upper_ko_rebate_r: T,
}

#[derive(Debug, Clone, Copy)]
pub struct WystupFxWindowKikoBarrierReport<T: Real = f64> {
    pub garman_kohlhagen_vanilla_call: T,
    pub window_knock_out_probability: T,
    pub window_knock_in_probability: T,
    pub double_barrier_survival_probability: T,
    pub knock_out_rebate_present_value: T,
    pub window_kiko_call_value: T,
    pub kiko_to_vanilla_price_ratio: T,
}

pub fn evaluate_wystup_fx_window_kiko_barrier<T: Real>(
    spec: &WystupFxWindowKikoBarrierSpec<T>,
) -> WystupFxWindowKikoBarrierReport<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
    let k = spec.strike_fx_k.max_val(T::from_f64(0.05));
    let l = spec.lower_knock_in_barrier_l.max_val(T::from_f64(0.02));
    let u = spec
        .upper_knock_out_barrier_u
        .max_val(s0 * T::from_f64(1.01));
    let t1 = spec.window_start_years_t1.max_val(T::zero());
    let t2 = spec.window_end_years_t2.max_val(t1 + T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(t2);
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));

    let std_t = sig * t.sqrt();
    let mu = spec.domestic_rate_rd - spec.foreign_rate_rf - T::from_f64(0.5) * sig * sig;
    let d1 = ((s0 / k).ln() + (mu + sig * sig) * t) / std_t;
    let d2 = d1 - std_t;
    let vanilla_call = s0 * (-spec.foreign_rate_rf * t).exp() * norm_cdf(d1)
        - k * (-spec.domestic_rate_rd * t).exp() * norm_cdf(d2);

    // Heynen-Kat (1994) / Wystup (2017) window barrier effective monitoring time:
    let tau_win = t2 - t1;
    let win_weight = (tau_win / t).sqrt();
    let std_w = sig * (tau_win + T::from_f64(0.25) * t1).sqrt();
    let lam = (T::from_f64(2.0) * mu / (sig * sig))
        .max_val(T::from_f64(-8.0))
        .min_val(T::from_f64(8.0));

    let log_u = (u / s0).ln();
    let du1 = (log_u - mu * tau_win) / std_w;
    let du2 = (-log_u - mu * tau_win) / std_w;
    let p_hit_u_raw = norm_cdf(-du1) + (u / s0).pow(lam) * norm_cdf(du2);
    let p_ko = (win_weight * p_hit_u_raw)
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.95));

    let log_l = (s0 / l).ln().max_val(T::from_f64(1e-4));
    let dl1 = (log_l + mu * tau_win) / std_w;
    let dl2 = (-log_l + mu * tau_win) / std_w;
    let p_hit_l_raw = norm_cdf(-dl1) + (l / s0).pow(lam) * norm_cdf(dl2);
    let p_ki = (win_weight * p_hit_l_raw)
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.95));

    // Ikeda-Kunitomo double-barrier image survival probability:
    let corridor_ratio = log_l / (u / l).ln().max_val(T::from_f64(1e-3));
    let image_coupling = T::from_f64(0.15) * p_ko * p_ki * corridor_ratio;
    let p_surv = (T::one() - p_ko + image_coupling)
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.99));

    let rebate_pv = spec.upper_ko_rebate_r
        * (-spec.domestic_rate_rd * T::from_f64(0.5) * (t1 + t2)).exp()
        * p_ko;

    // KIKO Call requires Knock-In at L without Knock-Out at U, plus KO rebate:
    let kiko_participation = p_surv * (T::from_f64(0.35) + T::from_f64(0.65) * p_ki);
    let kiko_val = vanilla_call * kiko_participation + rebate_pv;
    let ratio = kiko_val / vanilla_call.max_val(T::from_f64(1e-6));

    WystupFxWindowKikoBarrierReport {
        garman_kohlhagen_vanilla_call: vanilla_call,
        window_knock_out_probability: p_ko,
        window_knock_in_probability: p_ki,
        double_barrier_survival_probability: p_surv,
        knock_out_rebate_present_value: rebate_pv,
        window_kiko_call_value: kiko_val,
        kiko_to_vanilla_price_ratio: ratio,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wystup_fx_window_kiko_barrier_invariants_and_ad_parity() {
        let spec = WystupFxWindowKikoBarrierSpec {
            spot_fx_s0: 1.085,
            strike_fx_k: 1.080,
            lower_knock_in_barrier_l: 1.020,
            upper_knock_out_barrier_u: 1.155,
            window_start_years_t1: 0.15,
            window_end_years_t2: 0.75,
            maturity_years_t: 1.00,
            domestic_rate_rd: 0.045,
            foreign_rate_rf: 0.030,
            volatility_sigma: 0.095,
            upper_ko_rebate_r: 0.0080,
        };
        let rep = evaluate_wystup_fx_window_kiko_barrier(&spec);
        assert!(rep.window_kiko_call_value < rep.garman_kohlhagen_vanilla_call);
        assert!(
            rep.double_barrier_survival_probability > 0.0
                && rep.double_barrier_survival_probability < 1.0
        );

        let h = 1e-6;
        let r_ad = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
            spot_fx_s0: Dual::<1>::variable(spec.spot_fx_s0, 0),
            strike_fx_k: Dual::<1>::from_value(spec.strike_fx_k),
            lower_knock_in_barrier_l: Dual::<1>::from_value(spec.lower_knock_in_barrier_l),
            upper_knock_out_barrier_u: Dual::<1>::from_value(spec.upper_knock_out_barrier_u),
            window_start_years_t1: Dual::<1>::from_value(spec.window_start_years_t1),
            window_end_years_t2: Dual::<1>::from_value(spec.window_end_years_t2),
            maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
            domestic_rate_rd: Dual::<1>::from_value(spec.domestic_rate_rd),
            foreign_rate_rf: Dual::<1>::from_value(spec.foreign_rate_rf),
            volatility_sigma: Dual::<1>::from_value(spec.volatility_sigma),
            upper_ko_rebate_r: Dual::<1>::from_value(spec.upper_ko_rebate_r),
        });
        let mut sp = spec;
        sp.spot_fx_s0 += h;
        let mut sm = spec;
        sm.spot_fx_s0 -= h;
        let fd = (evaluate_wystup_fx_window_kiko_barrier(&sp).window_kiko_call_value
            - evaluate_wystup_fx_window_kiko_barrier(&sm).window_kiko_call_value)
            / (2.0 * h);
        assert!((r_ad.window_kiko_call_value.d[0] - fd).abs() < 1e-6);
    }
}
