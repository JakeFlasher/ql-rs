
use ql_ad::Real;

/// Specification for the Colacito & Croce (2011, *Journal of Political
/// Economy* 119(1), 153–187) two-country long-run risk model of the real
/// exchange rate and international SDF correlation.
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceLongRunRiskFxSpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `8.5`).
    pub risk_aversion_gamma: T,
    /// Inverse elasticity of intertemporal substitution $1/\psi$ (e.g., `0.65`).
    pub inverse_eis: T,
    /// Short-run consumption growth volatility $\sigma_c$ (e.g., `0.018`).
    pub short_run_consumption_vol: T,
    /// Cross-country short-run consumption correlation $\rho_c$ (e.g., `0.30`).
    pub short_run_cross_country_corr: T,
    /// Long-run growth component effective volatility $\sigma_z$ (e.g., `0.014`).
    pub long_run_growth_vol: T,
    /// Cross-country long-run risk correlation $\rho_z$ (e.g., `0.94`).
    pub long_run_cross_country_corr: T,
}

/// Analytics returned by [`evaluate_colacito_croce_long_run_risk_real_fx_corr`].
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceLongRunRiskFxAnalytics<T: Real> {
    /// Domestic log pricing kernel variance $\text{Var}(m_t)$.
    pub domestic_sdf_variance: T,
    /// Cross-country log pricing kernel covariance $\text{Cov}(m_t, m_t^*)$.
    pub cross_country_sdf_covariance: T,
    /// Cross-country pricing kernel correlation $\text{Corr}(m_t, m_t^*)$.
    pub cross_country_sdf_correlation: T,
    /// Implied real exchange rate volatility $\sigma(\Delta q_t) = \sqrt{2(\text{Var}(m_t) - \text{Cov}(m_t, m_t^*))}$.
    pub real_exchange_rate_volatility: T,
}

/// Evaluates the Colacito & Croce (2011) two-country long-run risk FX
/// pricing kernel correlation and real exchange rate volatility.
#[inline]
pub fn evaluate_colacito_croce_long_run_risk_real_fx_corr<T: Real>(
    spec: &ColacitoCroceLongRunRiskFxSpec<T>,
) -> ColacitoCroceLongRunRiskFxAnalytics<T> {
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let inv_psi = spec.inverse_eis.max_val(T::from_f64(0.1));
    let sig_c = spec.short_run_consumption_vol.max_val(T::from_f64(0.002));
    let rho_c = spec
        .short_run_cross_country_corr
        .max_val(T::from_f64(-0.9))
        .min_val(T::from_f64(0.98));
    let sig_z = spec.long_run_growth_vol.max_val(T::from_f64(0.001));
    let rho_z = spec
        .long_run_cross_country_corr
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));

    let lr_pref_wedge = gamma - inv_psi;
    let var_sr = gamma * gamma * sig_c * sig_c;
    let var_lr = lr_pref_wedge * lr_pref_wedge * sig_z * sig_z;
    let var_m = var_sr + var_lr;
    let cov_m = var_sr * rho_c + var_lr * rho_z;
    let corr_m = cov_m / var_m.max_val(T::from_f64(1e-8));
    let fx_var = (T::from_f64(2.0) * (var_m - cov_m)).max_val(T::from_f64(1e-8));
    let fx_vol = fx_var.sqrt();

    ColacitoCroceLongRunRiskFxAnalytics {
        domestic_sdf_variance: var_m,
        cross_country_sdf_covariance: cov_m,
        cross_country_sdf_correlation: corr_m,
        real_exchange_rate_volatility: fx_vol,
    }
}

#[cfg(test)]
mod colacito_croce_long_run_risk_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn colacito_croce_long_run_fx_invariants_and_ad_parity() {
        let x0 = [8.5, 0.65, 0.018, 0.30, 0.014, 0.94];
        let mk = |v: [f64; 6]| ColacitoCroceLongRunRiskFxSpec {
            risk_aversion_gamma: v[0],
            inverse_eis: v[1],
            short_run_consumption_vol: v[2],
            short_run_cross_country_corr: v[3],
            long_run_growth_vol: v[4],
            long_run_cross_country_corr: v[5],
        };
        let base = evaluate_colacito_croce_long_run_risk_real_fx_corr(&mk(x0));
        assert!(base.cross_country_sdf_correlation > x0[3]);
        assert!(base.real_exchange_rate_volatility > 0.05);

        let ad =
            evaluate_colacito_croce_long_run_risk_real_fx_corr(&ColacitoCroceLongRunRiskFxSpec {
                risk_aversion_gamma: Dual::<6>::variable(x0[0], 0),
                inverse_eis: Dual::<6>::variable(x0[1], 1),
                short_run_consumption_vol: Dual::<6>::variable(x0[2], 2),
                short_run_cross_country_corr: Dual::<6>::variable(x0[3], 3),
                long_run_growth_vol: Dual::<6>::variable(x0[4], 4),
                long_run_cross_country_corr: Dual::<6>::variable(x0[5], 5),
            });
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_colacito_croce_long_run_risk_real_fx_corr(&mk(xp));
            let fm = evaluate_colacito_croce_long_run_risk_real_fx_corr(&mk(xm));
            let fd =
                (fp.real_exchange_rate_volatility - fm.real_exchange_rate_volatility) / (2.0 * h);
            let d = ad.real_exchange_rate_volatility.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-5, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
