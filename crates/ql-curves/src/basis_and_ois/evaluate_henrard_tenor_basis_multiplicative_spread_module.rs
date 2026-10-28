// Henrard (2014) & Andersen–Piterbarg (2010) Multi-Curve Tenor-Basis Multiplicative
// Spread Factor `K_mult` & Sub-Period 3M-vs-6M Compounded FRA Convexity Engine.

use ql_ad::Real;

#[derive(Debug, Clone, Copy)]
pub struct HenrardTenorBasisMultiplicativeSpreadSpec<T: Real = f64> {
    pub ois_discount_rate_r: T,
    pub forward_3m_period1_f1: T,
    pub forward_3m_period2_f2: T,
    pub quoted_forward_6m_f6: T,
    pub vol_3m_period1_sigma1: T,
    pub vol_3m_period2_sigma2: T,
    pub subperiod_correlation_rho12: T,
    pub start_time_years_t0: T,
}

#[derive(Debug, Clone, Copy)]
pub struct HenrardTenorBasisMultiplicativeSpreadReport<T: Real = f64> {
    pub deterministic_compounded_3m_rate: T,
    pub convexity_adjusted_compounded_3m_rate: T,
    pub subperiod_fra_convexity_bps: T,
    pub multiplicative_spread_factor_k_mult: T,
    pub additive_tenor_basis_bps: T,
    pub multiplicative_equivalent_basis_bps: T,
    pub ois_discounted_basis_swaplet_pv: T,
}

pub fn evaluate_henrard_tenor_basis_multiplicative_spread<T: Real>(
    spec: &HenrardTenorBasisMultiplicativeSpreadSpec<T>,
) -> HenrardTenorBasisMultiplicativeSpreadReport<T> {
    let d1 = T::from_f64(0.25);
    let d2 = T::from_f64(0.25);
    let d6 = T::from_f64(0.50);

    let f1 = spec.forward_3m_period1_f1.max_val(T::from_f64(1e-4));
    let f2 = spec.forward_3m_period2_f2.max_val(T::from_f64(1e-4));
    let f6 = spec.quoted_forward_6m_f6.max_val(T::from_f64(1e-4));
    let sig1 = spec.vol_3m_period1_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.vol_3m_period2_sigma2.max_val(T::from_f64(1e-4));
    let rho = spec
        .subperiod_correlation_rho12
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));
    let t0 = spec.start_time_years_t0.max_val(T::from_f64(0.05));

    let g1 = T::one() + d1 * f1;
    let g2 = T::one() + d2 * f2;
    let g_det = g1 * g2;
    let f_comp_det = (g_det - T::one()) / d6;

    // Henrard (2014, Ch. 3) / Mercurio (2010) sub-period log-FRA covariance multiplier:
    let w1 = (d1 * f1) / g1;
    let w2 = (d2 * f2) / g2;
    let gamma_conv = (w1 * w2 * rho * sig1 * sig2 * t0).exp();
    let g_conv = g_det * gamma_conv;
    let f_comp_conv = (g_conv - T::one()) / d6;
    let conv_bps = (f_comp_conv - f_comp_det) * T::from_f64(10_000.0);

    let k_mult = (T::one() + d6 * f6) / g_conv;
    let add_basis_bps = (f6 - f_comp_conv) * T::from_f64(10_000.0);
    let mult_basis_bps = ((k_mult - T::one()) / d6) * T::from_f64(10_000.0);

    let df_pay = (-spec.ois_discount_rate_r * (t0 + d6)).exp();
    let pv_swaplet = T::from_f64(10_000.0) * d6 * df_pay * (f6 - f_comp_conv);

    HenrardTenorBasisMultiplicativeSpreadReport {
        deterministic_compounded_3m_rate: f_comp_det,
        convexity_adjusted_compounded_3m_rate: f_comp_conv,
        subperiod_fra_convexity_bps: conv_bps,
        multiplicative_spread_factor_k_mult: k_mult,
        additive_tenor_basis_bps: add_basis_bps,
        multiplicative_equivalent_basis_bps: mult_basis_bps,
        ois_discounted_basis_swaplet_pv: pv_swaplet,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn henrard_tenor_basis_multiplicative_spread_invariants_and_ad_parity() {
        let spec = HenrardTenorBasisMultiplicativeSpreadSpec {
            ois_discount_rate_r: 0.038,
            forward_3m_period1_f1: 0.041,
            forward_3m_period2_f2: 0.043,
            quoted_forward_6m_f6: 0.0445,
            vol_3m_period1_sigma1: 0.18,
            vol_3m_period2_sigma2: 0.19,
            subperiod_correlation_rho12: 0.85,
            start_time_years_t0: 1.0,
        };
        let rep = evaluate_henrard_tenor_basis_multiplicative_spread(&spec);
        assert!(rep.subperiod_fra_convexity_bps > 0.0);
        assert!(rep.multiplicative_spread_factor_k_mult > 1.0);
        assert!(rep.additive_tenor_basis_bps > 0.0);

        let h = 1e-6;
        let r_ad = evaluate_henrard_tenor_basis_multiplicative_spread(
            &HenrardTenorBasisMultiplicativeSpreadSpec {
                ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                forward_3m_period1_f1: Dual::<1>::variable(spec.forward_3m_period1_f1, 0),
                forward_3m_period2_f2: Dual::<1>::from_value(spec.forward_3m_period2_f2),
                quoted_forward_6m_f6: Dual::<1>::from_value(spec.quoted_forward_6m_f6),
                vol_3m_period1_sigma1: Dual::<1>::from_value(spec.vol_3m_period1_sigma1),
                vol_3m_period2_sigma2: Dual::<1>::from_value(spec.vol_3m_period2_sigma2),
                subperiod_correlation_rho12: Dual::<1>::from_value(
                    spec.subperiod_correlation_rho12,
                ),
                start_time_years_t0: Dual::<1>::from_value(spec.start_time_years_t0),
            },
        );
        let mut sp = spec;
        sp.forward_3m_period1_f1 += h;
        let mut sm = spec;
        sm.forward_3m_period1_f1 -= h;
        let fd = (evaluate_henrard_tenor_basis_multiplicative_spread(&sp)
            .ois_discounted_basis_swaplet_pv
            - evaluate_henrard_tenor_basis_multiplicative_spread(&sm)
                .ois_discounted_basis_swaplet_pv)
            / (2.0 * h);
        assert!((r_ad.ois_discounted_basis_swaplet_pv.d[0] - fd).abs() < 1e-5);
    }
}
