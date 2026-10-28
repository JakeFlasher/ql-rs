
use ql_ad::Real;

/// Specification for the Coval, Jurek & Stafford (2009, *American Economic
/// Review* 99(3), 628–666) "Economic Catastrophe Bonds" model comparing
/// senior CDO tranches against rating-matched single-name corporate bonds
/// and deep OTM index put options.
#[derive(Debug, Clone, Copy)]
pub struct CovalJurekStaffordCatastropheTrancheSpec<T: Real> {
    /// Physical expected tranche default loss rate $EL^{\mathbb{P}}$ in bps (e.g., `28.0`).
    pub physical_expected_loss_bps: T,
    /// Pairwise asset return correlation $\rho_A \in (0, 1)$ in the underlying pool (e.g., `0.32`).
    pub asset_pool_correlation: T,
    /// Arrow–Debreu state-price multiplier in deep market crash states $M_{\text{crash}}$ (e.g., `4.6`).
    pub crash_state_price_multiplier: T,
    /// Index OTM put implied-to-realized volatility skew wedge $\Delta\sigma_{\text{skew}}$ (e.g., `0.085`).
    pub index_put_skew_wedge: T,
    /// Tranche attachment point $K_A$ in decimal of pool notional (e.g., `0.07`).
    pub tranche_attachment_point: T,
}

/// Analytics returned by [`evaluate_coval_jurek_stafford_economic_catastrophe_tranche`].
#[derive(Debug, Clone, Copy)]
pub struct CovalJurekStaffordCatastropheTrancheAnalytics<T: Real> {
    /// Rating-matched single-name bond spread (diversifiable idiosyncratic risk) in bps.
    pub rating_matched_single_name_spread_bps: T,
    /// Option-implied economic catastrophe senior tranche spread in bps.
    pub catastrophe_tranche_fair_spread_bps: T,
    /// Excess systematic catastrophe risk premium over rating-matched bond in bps.
    pub catastrophe_systematic_wedge_bps: T,
    /// Implied Arrow–Debreu risk-neutral to physical loss ratio $EL^{\mathbb{Q}} / EL^{\mathbb{P}}$.
    pub risk_neutral_to_physical_loss_multiple: T,
}

/// Evaluates the Coval, Jurek & Stafford (2009) economic catastrophe bond
/// senior CDO tranche spread and Arrow–Debreu tail multiple.
#[inline]
pub fn evaluate_coval_jurek_stafford_economic_catastrophe_tranche<T: Real>(
    spec: &CovalJurekStaffordCatastropheTrancheSpec<T>,
) -> CovalJurekStaffordCatastropheTrancheAnalytics<T> {
    let one = T::from_f64(1.0);
    let el_p = spec.physical_expected_loss_bps.max_val(T::from_f64(1.0));
    let rho = spec
        .asset_pool_correlation
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let m_crash = spec.crash_state_price_multiplier.max_val(T::from_f64(1.1));
    let skew = spec.index_put_skew_wedge.max_val(T::from_f64(0.005));
    let k_att = spec.tranche_attachment_point.max_val(T::from_f64(0.01));

    // Single-name bond with same physical EL has mostly idiosyncratic default risk
    let single_name_mult = one + T::from_f64(0.55) * rho * (m_crash - one);
    let single_name_bps = el_p * single_name_mult;

    // Senior tranche concentrates defaults purely in systematic crash states (high k_att & rho)
    let tail_concentration = (one + T::from_f64(3.8) * rho) * (one + T::from_f64(4.5) * k_att);
    let q_over_p_mult = one
        + (m_crash - one)
            * (one + T::from_f64(6.0) * skew)
            * (tail_concentration / (one + tail_concentration));
    let tranche_bps = el_p * q_over_p_mult;
    let wedge_bps = tranche_bps - single_name_bps;

    CovalJurekStaffordCatastropheTrancheAnalytics {
        rating_matched_single_name_spread_bps: single_name_bps,
        catastrophe_tranche_fair_spread_bps: tranche_bps,
        catastrophe_systematic_wedge_bps: wedge_bps,
        risk_neutral_to_physical_loss_multiple: q_over_p_mult,
    }
}

#[cfg(test)]
mod coval_jurek_stafford_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cjs_catastrophe_tranche_invariants_and_ad_parity() {
        let x0 = [28.0, 0.32, 4.6, 0.085, 0.07];
        let mk = |v: [f64; 5]| CovalJurekStaffordCatastropheTrancheSpec {
            physical_expected_loss_bps: v[0],
            asset_pool_correlation: v[1],
            crash_state_price_multiplier: v[2],
            index_put_skew_wedge: v[3],
            tranche_attachment_point: v[4],
        };
        let base = evaluate_coval_jurek_stafford_economic_catastrophe_tranche(&mk(x0));
        assert!(
            base.catastrophe_tranche_fair_spread_bps > base.rating_matched_single_name_spread_bps
        );
        assert!(base.catastrophe_systematic_wedge_bps > 40.0);
        assert!(base.risk_neutral_to_physical_loss_multiple > 3.0);

        let ad = evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
            &CovalJurekStaffordCatastropheTrancheSpec {
                physical_expected_loss_bps: Dual::<5>::variable(x0[0], 0),
                asset_pool_correlation: Dual::<5>::variable(x0[1], 1),
                crash_state_price_multiplier: Dual::<5>::variable(x0[2], 2),
                index_put_skew_wedge: Dual::<5>::variable(x0[3], 3),
                tranche_attachment_point: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &CovalJurekStaffordCatastropheTrancheAnalytics<f64>| {
            a.catastrophe_tranche_fair_spread_bps + 10.0 * a.risk_neutral_to_physical_loss_multiple
        };
        let ad_obj = ad.catastrophe_tranche_fair_spread_bps
            + Dual::from_f64(10.0) * ad.risk_neutral_to_physical_loss_multiple;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
                &mk(xp),
            )) - obj(&evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
