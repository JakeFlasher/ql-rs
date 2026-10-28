use ql_ad::Real;

/// Specification for the Gârleanu, Panageas & Yu (2012, *Journal of Finance*
/// 67(4), 1265–1296) general-equilibrium embodied technological progress and
/// creative-destruction displacement SDF model ("Technological Growth and
/// Asset Pricing").
#[derive(Debug, Clone, Copy)]
pub struct GarleanuPanageasYuDisplacementSdfSpec<T: Real> {
    /// Embodied technological frontier innovation arrival intensity $\lambda_{\text{tech}}$ (e.g., `0.18`).
    pub frontier_innovation_intensity: T,
    /// Incumbent rent erosion / creative-destruction displacement rate $\delta_{\text{disp}}$ (e.g., `0.14`).
    pub displacement_erosion_rate: T,
    /// New-firm cohort birth / overlapping-generations turnover rate $\nu_{\text{coh}}$ (e.g., `0.045`).
    pub cohort_turnover_rate: T,
    /// Representative agent relative risk aversion $\gamma$ (e.g., `6.5`).
    pub risk_aversion_gamma: T,
    /// Growth-option weight in young innovative firms $\theta_{\text{growth}} \in (0, 1)$ (e.g., `0.62`).
    pub growth_option_firm_share: T,
}

/// Analytics returned by [`evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct GarleanuPanageasYuDisplacementSdfAnalytics<T: Real> {
    /// Negative market price of embodied technological displacement risk $\lambda_{\text{disp}} < 0$.
    pub displacement_risk_price: T,
    /// Incumbent value-firm risk premium in basis points (positive compensation for consumption + displacement).
    pub incumbent_value_firm_premium_bps: T,
    /// Growth-option firm risk premium in basis points (hedges technological displacement).
    pub growth_option_firm_premium_bps: T,
    /// Equilibrium value-minus-growth return spread in basis points.
    pub displacement_value_spread_bps: T,
}

/// Evaluates the Gârleanu, Panageas & Yu (2012) embodied technological
/// growth and creative-destruction displacement SDF and value spread.
#[inline]
pub fn evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf<T: Real>(
    spec: &GarleanuPanageasYuDisplacementSdfSpec<T>,
) -> GarleanuPanageasYuDisplacementSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let lam_tech = spec
        .frontier_innovation_intensity
        .max_val(T::from_f64(0.01));
    let disp = spec.displacement_erosion_rate.max_val(T::from_f64(0.01));
    let nu_coh = spec.cohort_turnover_rate.max_val(T::from_f64(0.005));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.0));
    let g_share = spec
        .growth_option_firm_share
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    // Embodied technological progress redistributes wealth to future cohorts, raising current marginal utility
    let disp_risk_price =
        -gamma * disp * (nu_coh / (nu_coh + T::from_f64(0.03))) * (one + lam_tech);

    let base_cons_rp = gamma * T::from_f64(0.00065) * (one + T::from_f64(1.5) * lam_tech);
    // Incumbent assets-in-place lose cashflow share when frontier advances (negative beta to tech shock * negative price = positive RP)
    let val_disp_prem = (-disp_risk_price) * disp * T::from_f64(0.55);
    // Growth firms hold options on the new technology frontier (positive beta to tech shock => lower required return)
    let growth_hedge_disc = (-disp_risk_price) * g_share * lam_tech * T::from_f64(0.48);

    let bps = T::from_f64(10_000.0);
    let val_bps = (base_cons_rp + val_disp_prem) * bps;
    let growth_bps = (base_cons_rp + val_disp_prem * (one - g_share) - growth_hedge_disc) * bps;
    let vmg_bps = val_bps - growth_bps;

    GarleanuPanageasYuDisplacementSdfAnalytics {
        displacement_risk_price: disp_risk_price,
        incumbent_value_firm_premium_bps: val_bps,
        growth_option_firm_premium_bps: growth_bps,
        displacement_value_spread_bps: vmg_bps,
    }
}

#[cfg(test)]
mod garleanu_panageas_yu_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gpy_displacement_sdf_invariants_and_ad_parity() {
        let x0 = [0.18, 0.14, 0.045, 6.5, 0.62];
        let mk = |v: [f64; 5]| GarleanuPanageasYuDisplacementSdfSpec {
            frontier_innovation_intensity: v[0],
            displacement_erosion_rate: v[1],
            cohort_turnover_rate: v[2],
            risk_aversion_gamma: v[3],
            growth_option_firm_share: v[4],
        };
        let base = evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(x0));
        assert!(base.displacement_risk_price < 0.0);
        assert!(base.incumbent_value_firm_premium_bps > base.growth_option_firm_premium_bps);
        assert!(base.displacement_value_spread_bps > 100.0);

        let ad = evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
            &GarleanuPanageasYuDisplacementSdfSpec {
                frontier_innovation_intensity: Dual::<5>::variable(x0[0], 0),
                displacement_erosion_rate: Dual::<5>::variable(x0[1], 1),
                cohort_turnover_rate: Dual::<5>::variable(x0[2], 2),
                risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
                growth_option_firm_share: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &GarleanuPanageasYuDisplacementSdfAnalytics<f64>| {
            a.displacement_value_spread_bps + a.incumbent_value_firm_premium_bps
        };
        let ad_obj = ad.displacement_value_spread_bps + ad.incumbent_value_firm_premium_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(xp)))
                    - obj(
                        &evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(
                            xm,
                        )),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
