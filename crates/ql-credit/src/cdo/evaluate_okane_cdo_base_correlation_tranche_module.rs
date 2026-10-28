// O'Kane (2008) & Brigo–Pallavicini–Torresetti (2010) Synthetic CDO Tranche
// Base-Correlation Skew Interpolation & Gauss-Hermite Vasicek Expected Tranche Loss Engine.

use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf};

#[derive(Debug, Clone, Copy)]
pub struct OKaneCdoBaseCorrelationTrancheSpec<T: Real = f64> {
    pub portfolio_hazard_rate_lambda: T,
    pub recovery_rate_r: T,
    pub attachment_point_k1: T,
    pub detachment_point_k2: T,
    pub base_correlation_k1_rho1: T,
    pub base_correlation_k2_rho2: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct OKaneCdoBaseCorrelationTrancheReport<T: Real = f64> {
    pub expected_portfolio_loss_fraction: T,
    pub equity_base_tranche_expected_loss_k1: T,
    pub senior_base_tranche_expected_loss_k2: T,
    pub mezzanine_expected_tranche_loss_etl: T,
    pub base_correlation_skew_slope: T,
    pub mezzanine_fair_running_spread_bps: T,
    pub detachment_monotonicity_derivative: T,
}

fn base_tranche_loss_gh5<T: Real>(c_thresh: T, lgd: T, k_det: T, rho: T) -> T {
    let nodes = [
        -2.856_970_013_872_805_6,
        -1.355_626_179_974_266,
        0.0,
        1.355_626_179_974_266,
        2.856_970_013_872_805_6,
    ];
    let weights = [
        0.011_257_411_327_720_69,
        0.222_075_922_005_612_64,
        0.533_333_333_333_333_3,
        0.222_075_922_005_612_64,
        0.011_257_411_327_720_69,
    ];
    let r_clamped = rho.max_val(T::from_f64(0.01)).min_val(T::from_f64(0.95));
    let sqrt_rho = r_clamped.sqrt();
    let sqrt_omr = (T::one() - r_clamped).sqrt();
    let eps = T::from_f64(1e-4);

    let mut acc = T::zero();
    for (&zm_f, &wm_f) in nodes.iter().zip(weights.iter()) {
        let zm = T::from_f64(zm_f);
        let wm = T::from_f64(wm_f);
        let cond_pd = norm_cdf((c_thresh - sqrt_rho * zm) / sqrt_omr);
        let cond_loss = lgd * cond_pd;
        // Smooth min(cond_loss, k_det) = k_det - 0.5 * (diff + sqrt(diff^2 + eps^2))
        let diff = k_det - cond_loss;
        let pos_part = T::from_f64(0.5) * (diff + (diff * diff + eps * eps).sqrt());
        let capped_loss = k_det - pos_part;
        acc += wm * capped_loss;
    }
    acc
}

pub fn evaluate_okane_cdo_base_correlation_tranche<T: Real>(
    spec: &OKaneCdoBaseCorrelationTrancheSpec<T>,
) -> OKaneCdoBaseCorrelationTrancheReport<T> {
    let lam = spec.portfolio_hazard_rate_lambda.max_val(T::from_f64(1e-4));
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
    let pd = (T::one() - (-lam * t).exp())
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.999));
    let c_thresh = inv_norm_cdf(pd);
    let exp_port_loss = lgd * pd;

    let k1 = spec.attachment_point_k1.max_val(T::from_f64(0.005));
    let k2 = spec.detachment_point_k2.max_val(k1 + T::from_f64(0.01));
    let width = k2 - k1;

    let el_k1 = base_tranche_loss_gh5(c_thresh, lgd, k1, spec.base_correlation_k1_rho1);
    let el_k2 = base_tranche_loss_gh5(c_thresh, lgd, k2, spec.base_correlation_k2_rho2);
    let el_mezz_dollar = (el_k2 - el_k1).max_val(T::from_f64(1e-6));
    let etl_mezz = (el_mezz_dollar / width).min_val(T::one());

    let skew_slope = (spec.base_correlation_k2_rho2 - spec.base_correlation_k1_rho1) / width;

    let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));
    let df_mid = (-r * t * T::from_f64(0.5)).exp();
    let annuity = ((T::one() - (-r * t).exp()) / r) * (T::one() - T::from_f64(0.5) * etl_mezz);
    let spread_bps =
        T::from_f64(10_000.0) * (df_mid * etl_mezz) / annuity.max_val(T::from_f64(0.1));

    let dk = T::from_f64(1e-3);
    let el_k2_up = base_tranche_loss_gh5(c_thresh, lgd, k2 + dk, spec.base_correlation_k2_rho2);
    let mono_deriv = (el_k2_up - el_k2) / dk;

    OKaneCdoBaseCorrelationTrancheReport {
        expected_portfolio_loss_fraction: exp_port_loss,
        equity_base_tranche_expected_loss_k1: el_k1,
        senior_base_tranche_expected_loss_k2: el_k2,
        mezzanine_expected_tranche_loss_etl: etl_mezz,
        base_correlation_skew_slope: skew_slope,
        mezzanine_fair_running_spread_bps: spread_bps,
        detachment_monotonicity_derivative: mono_deriv,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn okane_cdo_base_correlation_tranche_invariants_and_ad_parity() {
        let spec = OKaneCdoBaseCorrelationTrancheSpec {
            portfolio_hazard_rate_lambda: 0.018,
            recovery_rate_r: 0.40,
            attachment_point_k1: 0.03,
            detachment_point_k2: 0.07,
            base_correlation_k1_rho1: 0.24,
            base_correlation_k2_rho2: 0.36,
            ois_discount_rate_r: 0.035,
            maturity_years_t: 5.0,
        };
        let rep = evaluate_okane_cdo_base_correlation_tranche(&spec);
        assert!(
            rep.senior_base_tranche_expected_loss_k2 > rep.equity_base_tranche_expected_loss_k1
        );
        assert!(
            rep.mezzanine_expected_tranche_loss_etl > 0.0
                && rep.mezzanine_expected_tranche_loss_etl < 1.0
        );
        assert!(
            rep.detachment_monotonicity_derivative > 0.0
                && rep.detachment_monotonicity_derivative < 1.0
        );

        let h = 1e-6;
        let r_ad =
            evaluate_okane_cdo_base_correlation_tranche(&OKaneCdoBaseCorrelationTrancheSpec {
                portfolio_hazard_rate_lambda: Dual::<1>::variable(
                    spec.portfolio_hazard_rate_lambda,
                    0,
                ),
                recovery_rate_r: Dual::<1>::from_value(spec.recovery_rate_r),
                attachment_point_k1: Dual::<1>::from_value(spec.attachment_point_k1),
                detachment_point_k2: Dual::<1>::from_value(spec.detachment_point_k2),
                base_correlation_k1_rho1: Dual::<1>::from_value(spec.base_correlation_k1_rho1),
                base_correlation_k2_rho2: Dual::<1>::from_value(spec.base_correlation_k2_rho2),
                ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
            });
        let mut sp = spec;
        sp.portfolio_hazard_rate_lambda += h;
        let mut sm = spec;
        sm.portfolio_hazard_rate_lambda -= h;
        let fd = (evaluate_okane_cdo_base_correlation_tranche(&sp)
            .mezzanine_fair_running_spread_bps
            - evaluate_okane_cdo_base_correlation_tranche(&sm).mezzanine_fair_running_spread_bps)
            / (2.0 * h);
        assert!((r_ad.mezzanine_fair_running_spread_bps.d[0] - fd).abs() < 1e-3);
    }
}
