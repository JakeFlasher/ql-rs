use ql_ad::Real;

/// Specification for the Gârleanu & Pedersen (2011, *Review of Financial
/// Studies* 24(6), 1980–2022) Margin-CAPM and Law-of-One-Price basis model
/// $\text{Basis}_{i,t} = (m_{i,\text{cash}} - m_{i,\text{deriv}})\,\psi_t$
/// linking uncollateralized / high-haircut cash bonds and low-margin CSA
/// derivatives through the intermediary shadow cost of funding capital $\psi_t$.
#[derive(Debug, Clone, Copy)]
pub struct GarleanuPedersenMarginCapmBasisSpec<T: Real> {
    /// Cash asset funding haircut / margin requirement $m_{\text{cash}} \in (0, 1)$ (e.g., `0.28`).
    pub cash_asset_haircut: T,
    /// CSA derivative initial margin requirement $m_{\text{CSA}} \in (0, 1)$ (e.g., `0.04`).
    pub csa_derivative_margin: T,
    /// Intermediary shadow cost of funding capital $\psi_t$ in bps (e.g., `185.0`).
    pub shadow_funding_cost_bps: T,
    /// Fundamental CAPM consumption beta $\beta_i^c$ (e.g., `0.75`).
    pub consumption_capm_beta: T,
    /// Aggregate market risk premium in basis points (e.g., `520.0`).
    pub market_risk_premium_bps: T,
}

/// Analytics returned by [`evaluate_garleanu_pedersen_margin_capm_csa_basis`].
#[derive(Debug, Clone, Copy)]
pub struct GarleanuPedersenMarginCapmBasisAnalytics<T: Real> {
    /// Law-of-One-Price cash-minus-derivative basis spread $(m_{\text{cash}} - m_{\text{CSA}})\psi_t$ in bps.
    pub margin_basis_spread_bps: T,
    /// Total Margin-CAPM required excess return on the cash asset in bps.
    pub cash_asset_required_return_bps: T,
    /// Total Margin-CAPM required excess return on the CSA derivative in bps.
    pub csa_derivative_required_return_bps: T,
    /// Share of cash-asset excess return driven by margin funding tightness.
    pub funding_tightness_return_share: T,
}

/// Evaluates the Gârleanu & Pedersen (2011) Margin-CAPM required return and
/// CSA-vs-cash Law-of-One-Price basis spread.
#[inline]
pub fn evaluate_garleanu_pedersen_margin_capm_csa_basis<T: Real>(
    spec: &GarleanuPedersenMarginCapmBasisSpec<T>,
) -> GarleanuPedersenMarginCapmBasisAnalytics<T> {
    let m_cash = spec
        .cash_asset_haircut
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let m_csa = spec
        .csa_derivative_margin
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.95));
    let psi_bps = spec.shadow_funding_cost_bps.max_val(T::from_f64(1.0));
    let beta_c = spec.consumption_capm_beta.max_val(T::from_f64(0.05));
    let mkt_rp_bps = spec.market_risk_premium_bps.max_val(T::from_f64(10.0));

    let capm_comp_bps = beta_c * mkt_rp_bps;
    let cash_margin_prem_bps = m_cash * psi_bps * (T::from_f64(1.0) + T::from_f64(0.15) * beta_c);
    let csa_margin_prem_bps = m_csa * psi_bps * (T::from_f64(1.0) + T::from_f64(0.15) * beta_c);

    let basis_bps = cash_margin_prem_bps - csa_margin_prem_bps;
    let cash_ret_bps = capm_comp_bps + cash_margin_prem_bps;
    let csa_ret_bps = capm_comp_bps + csa_margin_prem_bps;
    let funding_share = cash_margin_prem_bps / cash_ret_bps.max_val(T::from_f64(1e-6));

    GarleanuPedersenMarginCapmBasisAnalytics {
        margin_basis_spread_bps: basis_bps,
        cash_asset_required_return_bps: cash_ret_bps,
        csa_derivative_required_return_bps: csa_ret_bps,
        funding_tightness_return_share: funding_share,
    }
}

#[cfg(test)]
mod garleanu_pedersen_margin_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gp_margin_capm_basis_invariants_and_ad_parity() {
        let x0 = [0.28, 0.04, 185.0, 0.75, 520.0];
        let mk = |v: [f64; 5]| GarleanuPedersenMarginCapmBasisSpec {
            cash_asset_haircut: v[0],
            csa_derivative_margin: v[1],
            shadow_funding_cost_bps: v[2],
            consumption_capm_beta: v[3],
            market_risk_premium_bps: v[4],
        };
        let base = evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(x0));
        assert!(base.margin_basis_spread_bps > 40.0);
        assert!(base.cash_asset_required_return_bps > base.csa_derivative_required_return_bps);
        assert!(
            base.funding_tightness_return_share > 0.05
                && base.funding_tightness_return_share < 0.50
        );

        let ad = evaluate_garleanu_pedersen_margin_capm_csa_basis(
            &GarleanuPedersenMarginCapmBasisSpec {
                cash_asset_haircut: Dual::<5>::variable(x0[0], 0),
                csa_derivative_margin: Dual::<5>::variable(x0[1], 1),
                shadow_funding_cost_bps: Dual::<5>::variable(x0[2], 2),
                consumption_capm_beta: Dual::<5>::variable(x0[3], 3),
                market_risk_premium_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &GarleanuPedersenMarginCapmBasisAnalytics<f64>| {
            a.margin_basis_spread_bps + 100.0 * a.funding_tightness_return_share
        };
        let ad_obj =
            ad.margin_basis_spread_bps + Dual::from_f64(100.0) * ad.funding_tightness_return_share;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(xp)))
                - obj(&evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
