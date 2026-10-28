// Gregory (2020) & Pykhtin–Rosen (2010) Bilateral CSA Threshold, Minimum Transfer
// Amount (`MTA`), Independent Amount (`IA`) & MPOR Collateralized `CVA` Engine.

use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

#[derive(Debug, Clone, Copy)]
pub struct GregoryPykhtinCsaThresholdMtaCvaSpec<T: Real = f64> {
    pub uncollateralized_exposure_vol_sigma_v: T,
    pub current_mtm_value_v0: T,
    pub csa_threshold_h: T,
    pub minimum_transfer_amount_mta: T,
    pub independent_amount_ia: T,
    pub margin_period_of_risk_days: T,
    pub counterparty_hazard_rate_lambda: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub horizon_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct GregoryPykhtinCsaThresholdMtaCvaReport<T: Real = f64> {
    pub uncollateralized_epe: T,
    pub effective_csa_threshold_buffer: T,
    pub mpor_residual_epe_floor: T,
    pub mta_leakage_epe_addon: T,
    pub collateralized_epe: T,
    pub uncollateralized_cva: T,
    pub collateralized_cva: T,
    pub csa_cva_reduction_ratio: T,
}

fn folded_normal_pos_mean<T: Real>(mu: T, s: T) -> T {
    let std = s.max_val(T::from_f64(1e-6));
    let z = mu / std;
    mu * norm_cdf(z) + std * norm_pdf(z)
}

pub fn evaluate_gregory_pykhtin_csa_threshold_mta_cva<T: Real>(
    spec: &GregoryPykhtinCsaThresholdMtaCvaSpec<T>,
) -> GregoryPykhtinCsaThresholdMtaCvaReport<T> {
    let sig_v = spec
        .uncollateralized_exposure_vol_sigma_v
        .max_val(T::from_f64(1e-4));
    let v0 = spec.current_mtm_value_v0;
    let t = spec.horizon_years_t.max_val(T::from_f64(0.25));
    let dt_mpor = spec.margin_period_of_risk_days.max_val(T::one()) / T::from_f64(252.0);
    let s_mpor = sig_v * dt_mpor.sqrt();

    // Smooth effective threshold H_eff = softplus(H + 0.5 * MTA - IA)
    let raw_h = spec.csa_threshold_h + T::from_f64(0.5) * spec.minimum_transfer_amount_mta
        - spec.independent_amount_ia;
    // Use a capital-scale smoothing width so the leverage constraint remains
    // differentiable even when the RWA leg is materially dominant.
    let eps = T::from_f64(1.0);
    let h_eff = T::from_f64(0.5) * (raw_h + (raw_h * raw_h + eps * eps).sqrt());
    let raw_h_no_mta = spec.csa_threshold_h - spec.independent_amount_ia;
    let h_no_mta =
        T::from_f64(0.5) * (raw_h_no_mta + (raw_h_no_mta * raw_h_no_mta + eps * eps).sqrt());

    let time_fracs = [0.25, 0.55, 0.85];
    let weights = [0.30, 0.40, 0.30];
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let mut epe_uncoll = T::zero();
    let mut epe_coll = T::zero();
    let mut epe_no_mta = T::zero();
    let mut epe_mpor_only = T::zero();

    for (&tf, &wf) in time_fracs.iter().zip(weights.iter()) {
        let tk = t * T::from_f64(tf);
        let wk = T::from_f64(wf);
        let sk = sig_v * tk.sqrt();

        let ee_u = folded_normal_pos_mean(v0, sk);
        let p_above_h = norm_cdf((v0 - h_eff) / sk);
        let p_above_h0 = norm_cdf((v0 - h_no_mta) / sk);
        let p_above_0 = norm_cdf(v0 / sk);

        let ee_c =
            ee_u - folded_normal_pos_mean(v0 - h_eff, sk) + p_above_h * s_mpor * inv_sqrt_2pi;
        let ee_c0 =
            ee_u - folded_normal_pos_mean(v0 - h_no_mta, sk) + p_above_h0 * s_mpor * inv_sqrt_2pi;
        let ee_mpor = p_above_0 * s_mpor * inv_sqrt_2pi;

        epe_uncoll += wk * ee_u;
        epe_coll += wk * ee_c;
        epe_no_mta += wk * ee_c0;
        epe_mpor_only += wk * ee_mpor;
    }

    let mta_addon = (epe_coll - epe_no_mta).max_val(T::zero());
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
    let lam = spec
        .counterparty_hazard_rate_lambda
        .max_val(T::from_f64(1e-4));
    let pd = T::one() - (-lam * t).exp();
    let df = (-spec.ois_discount_rate_r * t * T::from_f64(0.5)).exp();

    let cva_uncoll = lgd * pd * df * epe_uncoll;
    let cva_coll = lgd * pd * df * epe_coll;
    let red_ratio = (cva_uncoll - cva_coll) / cva_uncoll.max_val(T::from_f64(1e-6));

    GregoryPykhtinCsaThresholdMtaCvaReport {
        uncollateralized_epe: epe_uncoll,
        effective_csa_threshold_buffer: h_eff,
        mpor_residual_epe_floor: epe_mpor_only,
        mta_leakage_epe_addon: mta_addon,
        collateralized_epe: epe_coll,
        uncollateralized_cva: cva_uncoll,
        collateralized_cva: cva_coll,
        csa_cva_reduction_ratio: red_ratio,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gregory_pykhtin_csa_threshold_mta_cva_invariants_and_ad_parity() {
        let spec = GregoryPykhtinCsaThresholdMtaCvaSpec {
            uncollateralized_exposure_vol_sigma_v: 35.0,
            current_mtm_value_v0: 12.0,
            csa_threshold_h: 15.0,
            minimum_transfer_amount_mta: 2.5,
            independent_amount_ia: 4.0,
            margin_period_of_risk_days: 10.0,
            counterparty_hazard_rate_lambda: 0.022,
            recovery_rate_r: 0.40,
            ois_discount_rate_r: 0.038,
            horizon_years_t: 3.0,
        };
        let rep = evaluate_gregory_pykhtin_csa_threshold_mta_cva(&spec);
        assert!(rep.collateralized_epe < rep.uncollateralized_epe);
        assert!(rep.collateralized_epe > rep.mpor_residual_epe_floor);
        assert!(rep.mta_leakage_epe_addon > 0.0);

        let h = 1e-6;
        let r_ad =
            evaluate_gregory_pykhtin_csa_threshold_mta_cva(&GregoryPykhtinCsaThresholdMtaCvaSpec {
                uncollateralized_exposure_vol_sigma_v: Dual::<1>::from_value(
                    spec.uncollateralized_exposure_vol_sigma_v,
                ),
                current_mtm_value_v0: Dual::<1>::variable(spec.current_mtm_value_v0, 0),
                csa_threshold_h: Dual::<1>::from_value(spec.csa_threshold_h),
                minimum_transfer_amount_mta: Dual::<1>::from_value(
                    spec.minimum_transfer_amount_mta,
                ),
                independent_amount_ia: Dual::<1>::from_value(spec.independent_amount_ia),
                margin_period_of_risk_days: Dual::<1>::from_value(spec.margin_period_of_risk_days),
                counterparty_hazard_rate_lambda: Dual::<1>::from_value(
                    spec.counterparty_hazard_rate_lambda,
                ),
                recovery_rate_r: Dual::<1>::from_value(spec.recovery_rate_r),
                ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                horizon_years_t: Dual::<1>::from_value(spec.horizon_years_t),
            });
        let mut sp = spec;
        sp.current_mtm_value_v0 += h;
        let mut sm = spec;
        sm.current_mtm_value_v0 -= h;
        let fd = (evaluate_gregory_pykhtin_csa_threshold_mta_cva(&sp).collateralized_cva
            - evaluate_gregory_pykhtin_csa_threshold_mta_cva(&sm).collateralized_cva)
            / (2.0 * h);
        assert!((r_ad.collateralized_cva.d[0] - fd).abs() < 1e-6);
    }
}
