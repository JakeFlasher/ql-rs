use ql_ad::Real;

/// Specification for the Duffie, Scheicher & Vuillemey (2015, *Journal of
/// Financial Economics* 116(2), 237–256) OTC derivatives network collateral
/// demand model comparing bilateral CSA initial/variation margin against
/// central clearing (CCP) multilateral netting and cross-asset fragmentation.
#[derive(Debug, Clone, Copy)]
pub struct DuffieScheicherVuillemeyCollateralDemandSpec<T: Real> {
    /// Gross bilateral exposure volatility across dealer pairs $V_{\text{gross}}$ (e.g., `145.0`).
    pub gross_bilateral_exposure_vol: T,
    /// Number of clearing dealers $N_D$ in the core network (e.g., `14.0`).
    pub dealer_network_count: T,
    /// Fraction of standardizable derivatives cleared at CCP $\alpha_{\text{CCP}} \in (0, 1)$ (e.g., `0.68`).
    pub central_clearing_share: T,
    /// Cross-asset bilateral netting correlation $\rho_{\text{cross}}$ lost upon single-asset clearing (e.g., `0.35`).
    pub cross_asset_netting_correlation: T,
    /// Collateral funding spread $s_{\text{MVA}}$ in basis points (e.g., `42.0`).
    pub collateral_funding_spread_bps: T,
}

/// Analytics returned by [`evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand`].
#[derive(Debug, Clone, Copy)]
pub struct DuffieScheicherVuillemeyCollateralDemandAnalytics<T: Real> {
    /// Uncleared bilateral initial margin demand across dealers.
    pub bilateral_initial_margin_demand: T,
    /// Centrally cleared multilateral initial margin demand.
    pub ccp_initial_margin_demand: T,
    /// Net system-wide initial margin change (% of baseline bilateral demand).
    pub net_collateral_saving_ratio: T,
    /// Implied Margin Valuation Adjustment (MVA) in basis points.
    pub clearing_adjusted_mva_bps: T,
}

/// Evaluates the Duffie, Scheicher & Vuillemey (2015) central clearing and
/// system-wide collateral / MVA demand model.
#[inline]
pub fn evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand<T: Real>(
    spec: &DuffieScheicherVuillemeyCollateralDemandSpec<T>,
) -> DuffieScheicherVuillemeyCollateralDemandAnalytics<T> {
    let one = T::from_f64(1.0);
    let v_gross = spec.gross_bilateral_exposure_vol.max_val(T::from_f64(1.0));
    let n_d = spec.dealer_network_count.max_val(T::from_f64(2.0));
    let alpha = spec
        .central_clearing_share
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let rho_cross = spec
        .cross_asset_netting_correlation
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let s_mva = spec.collateral_funding_spread_bps.max_val(T::from_f64(1.0));

    // Bilateral cross-asset netted margin across (N_D - 1) counterparties
    let cross_netting_factor = (one - T::from_f64(0.45) * rho_cross * (one - alpha)).sqrt();
    let bilat_im = v_gross * (one - alpha) * (n_d - one).sqrt() * cross_netting_factor;

    // Multilateral CCP netting compresses sqrt(N_D - 1) into 1 central node + un-netted cross-asset fragmentation
    let frag_penalty = one + T::from_f64(0.32) * rho_cross * alpha * (one - alpha);
    let ccp_im = v_gross * alpha * frag_penalty * T::from_f64(1.35);

    let baseline_unv_im =
        v_gross * (n_d - one).sqrt() * (one - T::from_f64(0.45) * rho_cross).sqrt();
    let total_im = bilat_im + ccp_im;
    let saving_ratio = (baseline_unv_im - total_im) / baseline_unv_im.max_val(T::from_f64(1e-6));
    let mva_bps = (total_im / (v_gross + one)) * s_mva * T::from_f64(0.42);

    DuffieScheicherVuillemeyCollateralDemandAnalytics {
        bilateral_initial_margin_demand: bilat_im,
        ccp_initial_margin_demand: ccp_im,
        net_collateral_saving_ratio: saving_ratio,
        clearing_adjusted_mva_bps: mva_bps,
    }
}

#[cfg(test)]
mod dsv_collateral_demand_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dsv_collateral_demand_invariants_and_ad_parity() {
        let x0 = [145.0, 14.0, 0.68, 0.35, 42.0];
        let mk = |v: [f64; 5]| DuffieScheicherVuillemeyCollateralDemandSpec {
            gross_bilateral_exposure_vol: v[0],
            dealer_network_count: v[1],
            central_clearing_share: v[2],
            cross_asset_netting_correlation: v[3],
            collateral_funding_spread_bps: v[4],
        };
        let base = evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(&mk(x0));
        assert!(base.bilateral_initial_margin_demand > 0.0);
        assert!(base.ccp_initial_margin_demand > 0.0);
        assert!(base.net_collateral_saving_ratio > 0.15);
        assert!(base.clearing_adjusted_mva_bps > 10.0);

        let ad = evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
            &DuffieScheicherVuillemeyCollateralDemandSpec {
                gross_bilateral_exposure_vol: Dual::<5>::variable(x0[0], 0),
                dealer_network_count: Dual::<5>::variable(x0[1], 1),
                central_clearing_share: Dual::<5>::variable(x0[2], 2),
                cross_asset_netting_correlation: Dual::<5>::variable(x0[3], 3),
                collateral_funding_spread_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &DuffieScheicherVuillemeyCollateralDemandAnalytics<f64>| {
            a.clearing_adjusted_mva_bps + 100.0 * a.net_collateral_saving_ratio
        };
        let ad_obj =
            ad.clearing_adjusted_mva_bps + Dual::from_f64(100.0) * ad.net_collateral_saving_ratio;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
                &mk(xp),
            )) - obj(&evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
