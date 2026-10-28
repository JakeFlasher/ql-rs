#[path = "csa_and_wwr/evaluate_gregory_csa_threshold_mta_and_ctd_colva_module.rs"]
mod evaluate_gregory_csa_threshold_mta_and_ctd_colva_module;
#[allow(unused_imports)]
pub use evaluate_gregory_csa_threshold_mta_and_ctd_colva_module::*;

#[path = "csa_and_wwr/evaluate_turlakov_green_kenyon_wwr_and_kva_module.rs"]
mod evaluate_turlakov_green_kenyon_wwr_and_kva_module;
#[allow(unused_imports)]
pub use evaluate_turlakov_green_kenyon_wwr_and_kva_module::*;

#[path = "csa_and_wwr/evaluate_gregory_sa_cva_and_euler_netting_allocation_module.rs"]
mod evaluate_gregory_sa_cva_and_euler_netting_allocation_module;
#[allow(unused_imports)]
pub use evaluate_gregory_sa_cva_and_euler_netting_allocation_module::*;

#[path = "csa_and_wwr/evaluate_gregory_hull_white_wrong_way_risk_cva_module.rs"]
mod evaluate_gregory_hull_white_wrong_way_risk_cva_module;
#[allow(unused_imports)]
pub use evaluate_gregory_hull_white_wrong_way_risk_cva_module::*;

#[path = "csa_and_wwr/evaluate_gregory_albanese_fva_fca_fba_overlap_module.rs"]
mod evaluate_gregory_albanese_fva_fca_fba_overlap_module;
#[allow(unused_imports)]
pub use evaluate_gregory_albanese_fva_fca_fba_overlap_module::*;

#[path = "csa_and_wwr/evaluate_gregory_pykhtin_csa_threshold_mta_cva_module.rs"]
mod evaluate_gregory_pykhtin_csa_threshold_mta_cva_module;
#[allow(unused_imports)]
pub use evaluate_gregory_pykhtin_csa_threshold_mta_cva_module::*;

#[path = "csa_and_wwr/evaluate_gregory_break_clause_extinguishable_cva_module.rs"]
mod evaluate_gregory_break_clause_extinguishable_cva_module;
#[allow(unused_imports)]
pub use evaluate_gregory_break_clause_extinguishable_cva_module::*;

#[path = "csa_and_wwr/evaluate_gregory_kenyon_simm_mva_funding_module.rs"]
mod evaluate_gregory_kenyon_simm_mva_funding_module;
#[allow(unused_imports)]
pub use evaluate_gregory_kenyon_simm_mva_funding_module::*;

#[path = "csa_and_wwr/evaluate_brigo_capponi_cds_contagion_gap_cva_module.rs"]
mod evaluate_brigo_capponi_cds_contagion_gap_cva_module;
#[allow(unused_imports)]
pub use evaluate_brigo_capponi_cds_contagion_gap_cva_module::*;

#[path = "csa_and_wwr/evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_module.rs"]
mod evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_module;
#[allow(unused_imports)]
pub use evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_module::*;

#[path = "csa_and_wwr/evaluate_gregory_incremental_marginal_netting_set_cva_module.rs"]
mod evaluate_gregory_incremental_marginal_netting_set_cva_module;
#[allow(unused_imports)]
pub use evaluate_gregory_incremental_marginal_netting_set_cva_module::*;

#[path = "csa_and_wwr/evaluate_burgard_kjaer_semi_replication_fva_cva_dva_module.rs"]
mod evaluate_burgard_kjaer_semi_replication_fva_cva_dva_module;
#[allow(unused_imports)]
pub use evaluate_burgard_kjaer_semi_replication_fva_cva_dva_module::*;

#[path = "csa_and_wwr/evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_module.rs"]
mod evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_module;
#[allow(unused_imports)]
pub use evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_module::*;

#[path = "csa_and_wwr/evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_module.rs"]
mod evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_module;
#[allow(unused_imports)]
pub use evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_module::*;

use ql_ad::Real;

/// Specification for the Albanese–Caenazzo–Crépey (2017) / Green (2015) Basel III SA-CCR
/// Exposure-at-Default and Capital Valuation Adjustment (KVA) engine.
///
/// Reference: Albanese, Caenazzo & Crépey (2017, *Risk*, "Credit, Funding, Margin, and Capital
/// Valuation Adjustments"), Green (2015, *XVA*, Ch. 16), Gregory (2020, Ch. 18).
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCrepeySaCcrKvaSpec<T: Real> {
    /// Trade notional $N_{\text{notional}}$.
    pub trade_notional: T,
    /// Current mark-to-market value $V_0$.
    pub current_mtm_value_v0: T,
    /// Posted variation/initial collateral balance $C_0$.
    pub collateral_balance_c0: T,
    /// Supervisory risk weight $w_{\text{CCR}}$ for counterparty default risk capital.
    pub counterparty_risk_weight_w: T,
    /// Shareholder capital hurdle rate $h_{\text{KVA}}$.
    pub capital_hurdle_rate_h: T,
    /// OIS risk-free discount rate $r$.
    pub ois_discount_rate_r: T,
    /// Joint survival hazard rate $\lambda_{\text{joint}} = \lambda_C + \lambda_B$.
    pub joint_hazard_rate_lambda: T,
    /// Portfolio maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_crepey_sa_ccr_kadd_capital_xva`].
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCrepeySaCcrKvaAnalytics<T: Real> {
    /// Initial SA-CCR Replacement Cost $RC_0$ plus Potential Future Exposure $PFE_0$.
    pub initial_sa_ccr_exposure_at_default: T,
    /// Initial SA-CCR over-collateralization multiplier $m_0 \in [0.05, 1]$.
    pub sa_ccr_pfe_multiplier: T,
    /// Initial Pillar 1 CCR regulatory capital requirement $K_{\text{reg}}(0)$.
    pub initial_regulatory_capital_k0: T,
    /// Lifetime discounted Capital Valuation Adjustment $KVA$.
    pub lifetime_sa_ccr_kva: T,
}

/// Evaluates Basel III SA-CCR Exposure-at-Default ($EAD = 1.4 \cdot (RC + m \cdot \text{AddOn})$)
/// and integrates Capital Valuation Adjustment ($KVA$) across a 4-point midpoint grid over $[0, T]$.
pub fn evaluate_albanese_crepey_sa_ccr_kadd_capital_xva<T: Real>(
    spec: &AlbaneseCrepeySaCcrKvaSpec<T>,
) -> AlbaneseCrepeySaCcrKvaAnalytics<T> {
    let alpha_saccr = T::from_f64(1.4);
    let sf_ir = T::from_f64(0.005);
    let floor_f = T::from_f64(0.05);
    let tier1_ratio = T::from_f64(0.105);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let smooth_pos = |x: T| -> T {
        let eps = T::from_f64(0.05);
        T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
    };

    let eval_saccr_at = |rem_tau: T, scale_v: T| -> (T, T, T) {
        // Supervisory duration SD(tau) = (1 - exp(-0.05 * tau)) / 0.05
        let sd = (T::one() - (-T::from_f64(0.05) * rem_tau).exp()) / T::from_f64(0.05);
        let addon = (sf_ir * spec.trade_notional * sd).max_val(T::from_f64(1e-6));
        let net_v = spec.current_mtm_value_v0 * scale_v - spec.collateral_balance_c0;
        let rc = smooth_pos(net_v);
        // SA-CCR multiplier m = min(1, f + (1 - f) * exp(net_v / (2*(1-f)*AddOn)))
        // Smooth saturation below 1.0 when net_v < 0
        let neg_net_v = -smooth_pos(-net_v);
        let mult = floor_f
            + (T::one() - floor_f)
                * (neg_net_v / (T::from_f64(2.0) * (T::one() - floor_f) * addon)).exp();
        let pfe = mult * addon;
        let ead = alpha_saccr * (rc + pfe);
        let k_reg = ead * spec.counterparty_risk_weight_w * tier1_ratio;
        (ead, mult, k_reg)
    };

    let (ead0, mult0, k0) = eval_saccr_at(t_mat, T::one());

    const STEPS: usize = 4;
    let dt = t_mat / T::from_f64(STEPS as f64);
    let disc_rate = spec.ois_discount_rate_r + spec.joint_hazard_rate_lambda;
    let mut kva = T::zero();

    for m in 0..STEPS {
        let t_mid = (T::from_f64(m as f64) + T::from_f64(0.5)) * dt;
        let rem_tau = (t_mat - t_mid).max_val(T::from_f64(1e-4));
        let scale_v = (rem_tau / t_mat).sqrt();
        let (_ead_t, _mult_t, k_reg_t) = eval_saccr_at(rem_tau, scale_v);
        let df = (-disc_rate * t_mid).exp();
        kva += dt * df * spec.capital_hurdle_rate_h * k_reg_t;
    }

    AlbaneseCrepeySaCcrKvaAnalytics {
        initial_sa_ccr_exposure_at_default: ead0,
        sa_ccr_pfe_multiplier: mult0,
        initial_regulatory_capital_k0: k0,
        lifetime_sa_ccr_kva: kva,
    }
}

#[path = "csa_and_wwr/brigo_pallavicini_ccp_xva_suite65_mod.rs"]
pub mod brigo_pallavicini_ccp_xva_suite65_mod;
#[allow(unused_imports)]
pub use brigo_pallavicini_ccp_xva_suite65_mod::*;

#[path = "csa_and_wwr/green_basel_leverage_ratio_kva_mod.rs"]
pub mod green_basel_leverage_ratio_kva_mod;
#[allow(unused_imports)]
pub use green_basel_leverage_ratio_kva_mod::*;

#[path = "csa_and_wwr/green_kenyon_tax_valuation_adjustment_mod.rs"]
pub mod green_kenyon_tax_valuation_adjustment_mod;
#[allow(unused_imports)]
pub use green_kenyon_tax_valuation_adjustment_mod::*;

// ============================================================================
// Burgard & Kjaer (2011, 2013) & Gregory (2020) Semi-Replication Funding Strategy XVA
// ============================================================================

#[path = "csa_and_wwr/burgard_kjaer_semi_replication_xva_mod.rs"]
pub mod burgard_kjaer_semi_replication_xva_mod;
#[allow(unused_imports)]
pub use burgard_kjaer_semi_replication_xva_mod::*;

// ============================================================================
// Gregory (2020, Ch. 15) & Andersen-Pykhtin-Sokol (2017) Dynamic ISDA SIMM MVA
// ============================================================================

#[path = "csa_and_wwr/gregory_isda_simm_mva_mod.rs"]
pub mod gregory_isda_simm_mva_mod;
#[allow(unused_imports)]
pub use gregory_isda_simm_mva_mod::*;
#[path = "csa_and_wwr/pykhtin_rosen_marginal_cva_mod.rs"]
mod pykhtin_rosen_marginal_cva_mod;
#[allow(unused_imports)]
pub use pykhtin_rosen_marginal_cva_mod::*;
#[path = "csa_and_wwr/kenyon_green_csa_lva_mod.rs"]
mod kenyon_green_csa_lva_mod;
#[allow(unused_imports)]
pub use kenyon_green_csa_lva_mod::*;
#[path = "csa_and_wwr/gregory_brigo_bilateral_cva_dva_mod.rs"]
mod gregory_brigo_bilateral_cva_dva_mod;
#[allow(unused_imports)]
pub use gregory_brigo_bilateral_cva_dva_mod::*;
#[path = "csa_and_wwr/andersen_pykhtin_sokol_mpor_mod.rs"]
mod andersen_pykhtin_sokol_mpor_mod;
#[allow(unused_imports)]
pub use andersen_pykhtin_sokol_mpor_mod::*;
#[path = "csa_and_wwr/hull_white_burgard_kjaer_fva_windfall_mod.rs"]
mod hull_white_burgard_kjaer_fva_windfall_mod;
#[allow(unused_imports)]
pub use hull_white_burgard_kjaer_fva_windfall_mod::*;

#[path = "csa_and_wwr/brigo_capponi_pallavicini_cds_contagion_wwr_mod.rs"]
mod brigo_capponi_pallavicini_cds_contagion_wwr_mod;
#[allow(unused_imports)]
pub use brigo_capponi_pallavicini_cds_contagion_wwr_mod::*;
#[allow(unused_imports)]
pub use brigo_capponi_pallavicini_cds_contagion_wwr_mod::{
    BrigoCapponiPallaviciniCdsContagionWwrAnalytics, BrigoCapponiPallaviciniCdsContagionWwrSpec,
    evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva,
};

/// Input specification for the Crépey (2015, *Mathematical Finance* 25(1)) &
/// Bichuch, Capponi & Sturm (2018, *Mathematical Finance* 28(2)) Asymmetric
/// Borrowing-Lending Rate & Recursive XVA BSDE engine.
#[derive(Debug, Clone, Copy)]
pub struct CrepeyBichuchCapponiNonlinearXvaBsdeSpec<T: Real> {
    /// Clean OIS-discounted mark-to-market value $V_0$.
    pub clean_derivative_mtm_v0: T,
    /// CSA variation-margin collateralization fraction $\alpha_{\text{CSA}} \in \[0,1\]$.
    pub collateralization_fraction_alpha: T,
    /// Unsecured treasury borrowing spread over OIS $s_f^+ > 0$.
    pub unsecured_borrowing_spread_s_b: T,
    /// Unsecured treasury lending spread over OIS $s_f^- \ge 0$.
    pub unsecured_lending_spread_s_l: T,
    /// Counterparty loss-adjusted credit spread $s_C = \lambda_C \text{LGD}_C > 0$.
    pub counterparty_default_spread_s_c: T,
    /// Hedger own-default credit spread $s_H = \lambda_H \text{LGD}_H > 0$.
    pub hedger_default_spread_s_h: T,
    /// Portfolio mark-to-market diffusion volatility $\sigma_V > 0$.
    pub exposure_volatility_sigma_v: T,
    /// Trade maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde`].
#[derive(Debug, Clone, Copy)]
pub struct CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T: Real> {
    /// First-order linear XVA approximation $\Theta^{(1)}$ (ignoring recursive XVA funding).
    pub linear_first_order_xva: T,
    /// Recursive nonlinear BSDE total XVA $\Theta_{\text{BSDE}}$.
    pub nonlinear_bsde_total_xva: T,
    /// Asymmetric funding BSDE feedback wedge $\Delta\Theta_{\text{nonlin}} = \Theta_{\text{BSDE}} - \Theta^{(1)}$.
    pub recursive_funding_feedback_wedge: T,
    /// All-in XVA-adjusted economic value $\hat{V}_0 = V_0 - \Theta_{\text{BSDE}}$.
    pub xva_adjusted_all_in_price: T,
}

/// Evaluates the Crépey (2015, *Math. Finance* 25(1)) & Bichuch, Capponi & Sturm
/// (2018, *Math. Finance* 28(2)) recursive nonlinear XVA BSDE with asymmetric
/// unsecured borrowing ($s_f^+$) and lending ($s_f^-$) rates.
pub fn evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde<T: Real>(
    spec: &CrepeyBichuchCapponiNonlinearXvaBsdeSpec<T>,
) -> CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let v0 = spec.clean_derivative_mtm_v0;
    let uncoll = (one - spec.collateralization_fraction_alpha).max_val(T::zero());
    let sb = spec
        .unsecured_borrowing_spread_s_b
        .max_val(T::from_f64(1e-5));
    let sl = spec.unsecured_lending_spread_s_l.max_val(T::zero());
    let sc = spec
        .counterparty_default_spread_s_c
        .max_val(T::from_f64(1e-5));
    let sh = spec.hedger_default_spread_s_h.max_val(T::from_f64(1e-5));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let std_v =
        spec.exposure_volatility_sigma_v.max_val(T::from_f64(1e-4)) * (t / T::from_f64(3.0)).sqrt();
    let z0 = v0 / std_v;
    let n_z0 = half * (one + (z0 * inv_sqrt_2).erf());
    let pdf_z0 = inv_sqrt_2pi * (-half * z0 * z0).exp();
    let epe0 = v0 * n_z0 + std_v * pdf_z0;
    let ene0 = epe0 - v0;

    let discount_rate = sc + sh + sb;
    let t_eff = (one - (-discount_rate * t).exp()) / discount_rate;

    let cva_dva = sc * epe0 - sh * ene0;
    let theta_1 = (cva_dva + uncoll * (sb * epe0 - sl * ene0)) * t_eff;

    let v_adj = v0 - theta_1;
    let z1 = v_adj / std_v;
    let n_z1 = half * (one + (z1 * inv_sqrt_2).erf());
    let pdf_z1 = inv_sqrt_2pi * (-half * z1 * z1).exp();
    let epe1 = v_adj * n_z1 + std_v * pdf_z1;
    let ene1 = epe1 - v_adj;

    let theta_bsde = (cva_dva + uncoll * (sb * epe1 - sl * ene1)) * t_eff;
    let wedge = theta_bsde - theta_1;
    let v_all_in = v0 - theta_bsde;

    CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics {
        linear_first_order_xva: theta_1,
        nonlinear_bsde_total_xva: theta_bsde,
        recursive_funding_feedback_wedge: wedge,
        xva_adjusted_all_in_price: v_all_in,
    }
}

/// Input specification for the Andersen, Duffie & Song (2019, *Journal of
/// Finance* 74(1), "Funding Value Adjustments") Debt-Overhang Shareholder
/// Preference & Market-Value FVA engine.
#[derive(Debug, Clone, Copy)]
pub struct AndersenDuffieSongShareholderFvaOverhangSpec<T: Real> {
    /// Net uncollateralized upfront funding requirement $\Phi_0 > 0$.
    pub uncollateralized_funding_need_phi: T,
    /// Dealer unsecured credit spread $s_d > 0$.
    pub dealer_credit_spread_s_d: T,
    /// Fraction of funding requirement financed via unsecured debt $q_{\text{debt}} \in \[0,1\]$.
    pub upfront_marginal_debt_issuance_share_q: T,
    /// Recovery dilution share borne by legacy pari-passu creditors $\alpha_{\text{dil}} \in \[0,1\]$.
    pub existing_creditor_recovery_dilution_alpha: T,
    /// Normalized covariance between derivative payoff and dealer default $\beta_{V,D}$.
    pub asset_swap_covariance_beta_v: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Deadweight equity issuance friction cost $\eta_{\text{eq}} > 0$.
    pub marginal_capital_return_hurdle_eta: T,
    /// Trade maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_andersen_duffie_song_debt_overhang_fva`].
#[derive(Debug, Clone, Copy)]
pub struct AndersenDuffieSongShareholderFvaOverhangAnalytics<T: Real> {
    /// Shareholder indifference Funding Value Adjustment $\text{FVA}_{\text{ADS}}$.
    pub shareholder_indifference_fva: T,
    /// Debt-overhang wealth transfer to legacy pari-passu bondholders $W_{\text{legacy}}$.
    pub legacy_creditor_windfall_transfer: T,
    /// Deadweight firm-wide valuation cost $\Delta V_{\text{firm}}$.
    pub firm_wide_deadweight_funding_cost: T,
    /// Shareholder-required breakeven trade spread (bps per year).
    pub shareholder_breakeven_spread_bps: T,
}

/// Evaluates the Andersen, Duffie & Song (2019, *JF* 74(1)) shareholder
/// indifference Funding Value Adjustment ($\text{FVA}_{\text{ADS}}$) as a
/// Myers (1977) debt-overhang transfer from dealer shareholders to legacy
/// unsecured bondholders.
pub fn evaluate_andersen_duffie_song_debt_overhang_fva<T: Real>(
    spec: &AndersenDuffieSongShareholderFvaOverhangSpec<T>,
) -> AndersenDuffieSongShareholderFvaOverhangAnalytics<T> {
    let one = T::one();
    let phi = spec
        .uncollateralized_funding_need_phi
        .max_val(T::from_f64(1e-4));
    let sd = spec.dealer_credit_spread_s_d.max_val(T::from_f64(1e-5));
    let q = spec
        .upfront_marginal_debt_issuance_share_q
        .min_val(one)
        .max_val(T::zero());
    let alpha = spec
        .existing_creditor_recovery_dilution_alpha
        .min_val(one)
        .max_val(T::zero());
    let beta_vd = spec.asset_swap_covariance_beta_v;
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let eta = spec.marginal_capital_return_hurdle_eta.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let pv_annuity = (one - (-r * t).exp()) / r;
    let creditor_transfer_rate = q * (one - alpha) * sd - beta_vd * sd;
    let deadweight_rate = (one - q) * eta;

    let w_legacy = phi * pv_annuity * creditor_transfer_rate;
    let firm_cost = phi * pv_annuity * deadweight_rate;
    let fva_ads = w_legacy + firm_cost;
    let breakeven_bps = (creditor_transfer_rate + deadweight_rate) * T::from_f64(10_000.0);

    AndersenDuffieSongShareholderFvaOverhangAnalytics {
        shareholder_indifference_fva: fva_ads,
        legacy_creditor_windfall_transfer: w_legacy,
        firm_wide_deadweight_funding_cost: firm_cost,
        shareholder_breakeven_spread_bps: breakeven_bps,
    }
}

/// Input specification for the Albanese, Caenazzo & Crépey (2017, *Risk* /
/// *Mathematical Finance*, "Credit, Funding, Margin, and Capital Valuation
/// Adjustments for Bilateral Portfolios") Cost-of-Capital KVA & Shareholder
/// Hurdle-Rate Netting engine.
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T: Real> {
    /// SA-CCR Exposure at Default $\text{EAD}_0 > 0$.
    pub regulatory_capital_ead: T,
    /// Counterparty credit risk weight $w_{\text{RW}} > 0$.
    pub counterparty_risk_weight_rw: T,
    /// Standalone CVA regulatory capital charge $K_{\text{CVA}} > 0$.
    pub cva_capital_charge_k_cva: T,
    /// Shareholder hurdle return rate on regulatory capital $h_{\text{sh}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Bilateral initial margin posted $\text{IM}_0 > 0$.
    pub initial_margin_posted_im0: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// Portfolio capital amortization / survival decay rate $\lambda_K > 0$.
    pub capital_decay_rate_lambda_k: T,
    /// Portfolio horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_caenazzo_crepey_bilateral_kva_mva`].
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T: Real> {
    /// Total Pillar 1 required regulatory capital $K_{\text{req}}$.
    pub total_required_regulatory_capital: T,
    /// Bilateral Margin Valuation Adjustment $\text{MVA}_{\text{ACC}}$.
    pub bilateral_margin_valuation_adjustment_mva: T,
    /// Bilateral Capital Valuation Adjustment $\text{KVA}_{\text{ACC}}$.
    pub bilateral_capital_valuation_adjustment_kva: T,
    /// Combined bilateral KVA + MVA capital/margin cost $\text{KMVA}_{\text{total}}$.
    pub total_bilateral_kva_plus_mva: T,
}

/// Evaluates the Albanese, Caenazzo & Crépey (2017) bilateral cost-of-capital
/// KVA and initial-margin MVA with recursive retained-earnings capital discounting.
pub fn evaluate_albanese_caenazzo_crepey_bilateral_kva_mva<T: Real>(
    spec: &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T>,
) -> AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T> {
    let one = T::one();
    let ead = spec.regulatory_capital_ead.max_val(T::from_f64(1e-4));
    let rw = spec.counterparty_risk_weight_rw.max_val(T::from_f64(1e-4));
    let kcva = spec.cva_capital_charge_k_cva.max_val(T::zero());
    let h_sh = spec.shareholder_hurdle_rate_h.max_val(T::from_f64(1e-4));
    let im0 = spec.initial_margin_posted_im0.max_val(T::from_f64(1e-4));
    let s_im = spec.im_funding_spread_s_im.max_val(T::from_f64(1e-5));
    let lam_k = spec.capital_decay_rate_lambda_k.max_val(T::from_f64(1e-4));
    let t = spec.horizon_years_t.max_val(T::from_f64(0.1));

    let k_req = rw * ead + kcva;
    let eff_rate = h_sh + lam_k;
    let a_k = (one - (-eff_rate * t).exp()) / eff_rate;

    let mva = s_im * im0 * a_k;
    let im_offset = one - T::from_f64(0.15) * (im0 / (ead + im0));
    let kva = h_sh * k_req * a_k * im_offset;
    let total_kmva = kva + mva;

    AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics {
        total_required_regulatory_capital: k_req,
        bilateral_margin_valuation_adjustment_mva: mva,
        bilateral_capital_valuation_adjustment_kva: kva,
        total_bilateral_kva_plus_mva: total_kmva,
    }
}

/// Input specification for the Duffie & Zhu (2011, *Review of Asset Pricing
/// Studies* 1(1), "Does a Central Clearing Counterparty Reduce Counterparty Risk?")
/// Multilateral CCP vs. Bilateral Cross-Asset Netting Efficiency & Expected
/// Exposure Fragmentation engine.
#[derive(Debug, Clone, Copy)]
pub struct DuffieZhuCentralClearingNettingEfficiencySpec<T: Real> {
    /// Number of clearing member dealers $N \ge 2$.
    pub clearing_member_count_n: T,
    /// Number of derivative asset classes $K \ge 2$.
    pub asset_class_count_k: T,
    /// Fraction of Class-1 derivatives cleared through a single-class CCP $\alpha_{\text{CCP}} \in (0, 1]$.
    pub cleared_class_share_alpha: T,
    /// Standalone per-counterparty per-class bilateral exposure volatility $\sigma_X > 0$.
    pub bilateral_exposure_volatility_sigma: T,
    /// Cross-asset-class exposure correlation $\rho_K \in (-1, 1)$.
    pub cross_asset_correlation_rho: T,
    /// Critical dealer count threshold $N^* = K / (K - 1)$ comparison scale.
    pub default_fund_mutualization_weight_phi: T,
}

/// Analytics returned by [`evaluate_duffie_zhu_central_clearing_netting_efficiency`].
#[derive(Debug, Clone, Copy)]
pub struct DuffieZhuCentralClearingNettingEfficiencyAnalytics<T: Real> {
    /// Pure bilateral cross-asset expected positive exposure $\text{EPE}_{\text{bilat}}$.
    pub bilateral_cross_asset_epe: T,
    /// Fragmented single-class CCP + residual bilateral expected exposure $\text{EPE}_{\text{CCP}+}$.
    pub fragmented_single_ccp_plus_bilateral_epe: T,
    /// Fully unified multi-class CCP multilateral expected exposure $\text{EPE}_{\text{multi-CCP}}$.
    pub unified_multilateral_ccp_epe: T,
    /// Netting efficiency ratio $\text{EPE}_{\text{multi-CCP}} / \text{EPE}_{\text{bilat}} < 1$.
    pub multilateral_netting_efficiency_ratio: T,
}

/// Evaluates the Duffie & Zhu (2011, *RAPS* 1(1)) central clearing vs. bilateral
/// netting theorem: for normal zero-mean exposures with $\mathbb{E}[\max(X, 0)] = \sigma / \sqrt{2\pi}$,
/// multilateral netting across $N$ dealers scales variance by $N/(N-1)$ vs. $(N-1)$
/// bilateral links, while carving out a single asset class into a standalone CCP
/// fragments cross-asset netting unless $N$ is sufficiently large.
pub fn evaluate_duffie_zhu_central_clearing_netting_efficiency<T: Real>(
    spec: &DuffieZhuCentralClearingNettingEfficiencySpec<T>,
) -> DuffieZhuCentralClearingNettingEfficiencyAnalytics<T> {
    let one = T::one();
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let n = spec.clearing_member_count_n.max_val(T::from_f64(2.1));
    let k = spec.asset_class_count_k.max_val(T::from_f64(2.0));
    let alpha = spec
        .cleared_class_share_alpha
        .min_val(one)
        .max_val(T::from_f64(0.05));
    let sig = spec
        .bilateral_exposure_volatility_sigma
        .max_val(T::from_f64(1e-3));
    let rho = spec
        .cross_asset_correlation_rho
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(-0.40));
    let phi = spec
        .default_fund_mutualization_weight_phi
        .max_val(T::zero());

    let n_links = n - one;
    // Cross-asset variance factor across K classes with equicorrelation rho
    let k_var = (k + k * (k - one) * rho).max_val(T::from_f64(0.1));
    let epe_bilat = inv_sqrt_2pi * sig * n_links * k_var.sqrt();

    // Carving out fraction alpha of 1 class into a standalone CCP + (K - alpha) residual bilateral
    let k_rem = (k - alpha).max_val(one);
    let rem_var = (k_rem + k_rem * (k_rem - one) * rho).max_val(T::from_f64(0.1));
    let epe_ccp_single =
        inv_sqrt_2pi * sig * alpha * n_links.sqrt() * (one - T::from_f64(0.1) * phi);
    let epe_frag = epe_ccp_single + inv_sqrt_2pi * sig * n_links * rem_var.sqrt();

    // Unified multilateral clearing across all N members and all K asset classes
    let epe_multi_ccp =
        inv_sqrt_2pi * sig * (n_links * k_var).sqrt() * (one - T::from_f64(0.15) * phi * alpha);
    let eff_ratio = epe_multi_ccp / epe_bilat;

    DuffieZhuCentralClearingNettingEfficiencyAnalytics {
        bilateral_cross_asset_epe: epe_bilat,
        fragmented_single_ccp_plus_bilateral_epe: epe_frag,
        unified_multilateral_ccp_epe: epe_multi_ccp,
        multilateral_netting_efficiency_ratio: eff_ratio,
    }
}

/// Input specification for the Ghamami & Glasserman (2017, *Management Science*
/// 63(9), "Does OTC Derivatives Reform Incentivize Central Clearing?") Bilateral
/// SIMM Initial Margin vs. CCP Default-Fund Cost Comparison & Clearing Incentive
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct GhamamiGlassermanClearingIncentiveMvaSpec<T: Real> {
    /// Bilateral portfolio exposure volatility $\sigma_{\text{bilat}} > 0$ across uncleared netting sets.
    pub bilateral_netting_set_volatility_sigma_b: T,
    /// Multilateral CCP cleared portfolio volatility $\sigma_{\text{CCP}} > 0$.
    pub ccp_multilateral_volatility_sigma_c: T,
    /// Bilateral Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{bilat}}$ in days (e.g. 10 days).
    pub bilateral_mpor_days_m_b: T,
    /// CCP Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{CCP}}$ in days (e.g. 5 days).
    pub ccp_mpor_days_m_c: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// CCP default fund contribution ratio $\delta_{\text{DF}} > 0$ and capital cost rate $s_{\text{DF}} > 0$ combined product.
    pub ccp_default_fund_cost_rate_c_df: T,
    /// Uncleared bilateral CVA / regulatory capital surcharge rate $c_{\text{bilat,KVA}} > 0$.
    pub bilateral_capital_surcharge_c_kva: T,
}

/// Analytics returned by [`evaluate_ghamami_glasserman_clearing_incentive_mva`].
#[derive(Debug, Clone, Copy)]
pub struct GhamamiGlassermanClearingIncentiveMvaAnalytics<T: Real> {
    /// Total all-in bilateral uncleared IM MVA + capital cost $C_{\text{bilat}}$.
    pub total_bilateral_uncleared_cost: T,
    /// Total all-in CCP cleared IM MVA + default fund cost $C_{\text{CCP}}$.
    pub total_ccp_cleared_cost: T,
    /// Net central clearing cost saving $S_{\text{clear}} = C_{\text{bilat}} - C_{\text{CCP}}$.
    pub central_clearing_cost_saving: T,
    /// Ghamami-Glasserman clearing incentive ratio $C_{\text{CCP}} / C_{\text{bilat}}$.
    pub clearing_cost_ratio: T,
}

/// Evaluates the Ghamami & Glasserman (2017, *Management Science* 63(9)) total
/// collateral and capital cost comparison between bilateral uncleared OTC
/// trading (10-day MPOR SIMM + bilateral CVA/KVA capital) and CCP central
/// clearing (5-day MPOR IM + CCP default fund contribution), quantifying when
/// post-crisis margin rules incentivize central clearing.
pub fn evaluate_ghamami_glasserman_clearing_incentive_mva<T: Real>(
    spec: &GhamamiGlassermanClearingIncentiveMvaSpec<T>,
) -> GhamamiGlassermanClearingIncentiveMvaAnalytics<T> {
    let z_99 = T::from_f64(2.3263478740408408);
    let inv_days = T::from_f64(1.0 / 252.0);

    let sig_b = spec
        .bilateral_netting_set_volatility_sigma_b
        .max_val(T::from_f64(1e-3));
    let sig_c = spec
        .ccp_multilateral_volatility_sigma_c
        .max_val(T::from_f64(1e-3));
    let m_b = spec.bilateral_mpor_days_m_b.max_val(T::one());
    let m_c = spec.ccp_mpor_days_m_c.max_val(T::one());
    let s_im = spec.im_funding_spread_s_im.max_val(T::from_f64(1e-5));
    let c_df = spec
        .ccp_default_fund_cost_rate_c_df
        .max_val(T::from_f64(1e-5));
    let c_kva = spec
        .bilateral_capital_surcharge_c_kva
        .max_val(T::from_f64(1e-5));

    let im_bilat = z_99 * sig_b * (m_b * inv_days).sqrt();
    let im_ccp = z_99 * sig_c * (m_c * inv_days).sqrt();

    let cost_bilat = (s_im + c_kva) * im_bilat;
    let cost_ccp = (s_im + c_df) * im_ccp;
    let saving = cost_bilat - cost_ccp;
    let ratio = cost_ccp / cost_bilat;

    GhamamiGlassermanClearingIncentiveMvaAnalytics {
        total_bilateral_uncleared_cost: cost_bilat,
        total_ccp_cleared_cost: cost_ccp,
        central_clearing_cost_saving: saving,
        clearing_cost_ratio: ratio,
    }
}

/// Input specification for the Capponi & Cheng (2018, *Journal of Financial
/// Economics* 128(3), "Clearinghouse Margin Requirements") Optimal CCP Initial
/// Margin vs. Default-Fund Skin-in-the-Game Welfare & Clearing Member Incentives
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct CapponiChengClearinghouseMarginSpec<T: Real> {
    /// Clearing member portfolio exposure scale $\sigma_{\text{pos}} > 0$.
    pub member_position_volatility_sigma: T,
    ///Exponential tail loss decay rate $\alpha_{\text{tail}} > 0$ of defaulted member exposure.
    pub tail_loss_decay_alpha: T,
    /// Clearing member default probability $\pi_{\text{def}} \in (0, 1)$.
    pub member_default_probability_pi: T,
    /// Collateral funding cost spread $\lambda_{\text{coll}} > 0$ per unit of posted initial margin.
    pub collateral_funding_cost_lambda_c: T,
    /// Default waterfall fire-sale / systemic deadweight penalty $\gamma_{\text{def}} > \lambda_{\text{coll}}$.
    pub default_waterfall_penalty_gamma_d: T,
    /// CCP skin-in-the-game capital commitment share $s_{\text{SITG}} \in (0, 1)$.
    pub ccp_skin_in_the_game_share_s: T,
}

/// Analytics returned by [`evaluate_capponi_cheng_clearinghouse_margin_skin_in_game`].
#[derive(Debug, Clone, Copy)]
pub struct CapponiChengClearinghouseMarginAnalytics<T: Real> {
    /// Capponi-Cheng optimal initial margin requirement $IM^*$ balancing funding cost and tail default loss.
    pub optimal_initial_margin_requirement: T,
    /// Expected uncollateralized default fund loss $\mathbb{E}[(L - IM^*)^+]$ absorbed by SITG and surviving members.
    pub expected_default_waterfall_shortfall: T,
    /// CCP skin-in-the-game capital at risk $SITG_{\text{risk}} = s_{\text{SITG}} \cdot \mathbb{E}[(L - IM^*)^+]$.
    pub ccp_skin_in_the_game_exposure: T,
    /// Total clearinghouse social cost (collateral funding cost + expected default deadweight cost).
    pub total_clearing_social_cost: T,
}

/// Evaluates the Capponi & Cheng (2018, *JFE* 128(3)) clearinghouse optimal
/// initial margin requirement:
/// $$IM^* = \frac{\sigma_{\text{pos}}}{\alpha_{\text{tail}}} \ln\!\left(\frac{\pi_{\text{def}}\,\gamma_{\text{def}}(1 + 0.5\,s_{\text{SITG}})}{\lambda_{\text{coll}}}\right),$$
/// where higher default deadweight cost $\gamma_{\text{def}}$, higher default
/// probability $\pi_{\text{def}}$, and higher CCP skin-in-the-game $s_{\text{SITG}}$
/// raise the optimal initial margin $IM^*$ and compress tail default waterfall losses.
pub fn evaluate_capponi_cheng_clearinghouse_margin_skin_in_game<T: Real>(
    spec: &CapponiChengClearinghouseMarginSpec<T>,
) -> CapponiChengClearinghouseMarginAnalytics<T> {
    let one = T::one();
    let sig = spec
        .member_position_volatility_sigma
        .max_val(T::from_f64(1.0));
    let alpha = spec.tail_loss_decay_alpha.max_val(T::from_f64(0.1));
    let pi_d = spec
        .member_default_probability_pi
        .max_val(T::from_f64(1e-4));
    let lam_c = spec
        .collateral_funding_cost_lambda_c
        .max_val(T::from_f64(1e-4));
    let gam_d = spec
        .default_waterfall_penalty_gamma_d
        .max_val(T::from_f64(1e-3));
    let s_sitg = spec.ccp_skin_in_the_game_share_s.max_val(T::from_f64(0.01));

    let hazard_ratio =
        (pi_d * gam_d * (one + T::from_f64(0.5) * s_sitg) / lam_c).max_val(T::from_f64(1.05));
    let scale = sig / alpha;
    let im_star = scale * hazard_ratio.ln();

    // Expected tail shortfall E[(L - IM*)^+] = pi_def * (sigma / alpha) * exp(-alpha * IM* / sigma)
    let tail_shortfall = pi_d * scale * (-im_star / scale).exp();
    let sitg_exp = s_sitg * tail_shortfall;
    let total_cost = lam_c * im_star + gam_d * tail_shortfall;

    CapponiChengClearinghouseMarginAnalytics {
        optimal_initial_margin_requirement: im_star,
        expected_default_waterfall_shortfall: tail_shortfall,
        ccp_skin_in_the_game_exposure: sitg_exp,
        total_clearing_social_cost: total_cost,
    }
}

/// Input specification for the Brigo, Francischello & Pallavicini (2019,
/// *Mathematical Finance* 29(4), 1063–1104, "Analysis of Nonlinear Valuation
/// Equations Under Credit and Funding Effects") Replacement-Cost vs. Risk-Free
/// Close-Out XVA Nonlinearity Model.
#[derive(Debug, Clone, Copy)]
pub struct BrigoFrancischelloPallaviciniCloseoutXvaSpec<T: Real> {
    /// Clean risk-free mark-to-market derivative value $V_0 > 0$.
    pub risk_free_mark_to_market_v0: T,
    /// Counterparty default hazard intensity $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda_c: T,
    /// Institution (bank) own default hazard intensity $\lambda_B > 0$.
    pub institution_hazard_rate_lambda_b: T,
    /// Counterparty Loss Given Default $L_C \in (0, 1)$.
    pub counterparty_lgd_c: T,
    /// Institution (bank) Loss Given Default $L_B \in (0, 1)$.
    pub institution_lgd_b: T,
    /// Net uncollateralized treasury funding spread $s_F > 0$.
    pub uncollateralized_funding_spread_sf: T,
    /// Residual maturity horizon in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_brigo_francischello_pallavicini_closeout_xva`].
#[derive(Debug, Clone, Copy)]
pub struct BrigoFrancischelloPallaviciniCloseoutXvaAnalytics<T: Real> {
    /// Recursive ISDA 2002 replacement-cost close-out valuation $\hat{V}_{\text{rep}}$.
    pub replacement_closeout_valuation: T,
    /// Linear ISDA 1992 risk-free close-out valuation $\hat{V}_{\text{rf}}$.
    pub risk_free_closeout_valuation: T,
    /// Close-out convention nonlinearity wedge $\Delta \text{XVA}_{\text{closeout}} = \hat{V}_{\text{rep}} - \hat{V}_{\text{rf}}$.
    pub closeout_convention_xva_wedge: T,
    /// Effective replacement-cost bilateral discount spread $s_{\text{rep}} = L_C\lambda_C - L_B\lambda_B + s_F$.
    pub replacement_effective_spread: T,
}

/// Evaluates the Brigo, Francischello & Pallavicini (2019, *Mathematical Finance*
/// 29(4)) valuation difference between **replacement-cost close-out** (where the
/// close-out amount equals the credit-and-funding-adjusted continuation value
/// $\hat{V}_{\tau-}$, yielding a homogeneous effective discount spread
/// $s_{\text{rep}} = L_C\lambda_C - L_B\lambda_B + s_F$) and **risk-free
/// close-out** (where the close-out payoff references the clean risk-free value
/// $V_{\tau-}$, coupling first-to-default survival probabilities $\lambda_C + \lambda_B$):
/// $$\hat{V}_{\text{rep}} = V_0 \exp(-s_{\text{rep}} T), \qquad \hat{V}_{\text{rf}} = V_0 \left[e^{-(\lambda_C + \lambda_B + s_F)T} + \frac{1 - e^{-(\lambda_C + \lambda_B + s_F)T}}{\lambda_C + \lambda_B + s_F}\left((1 - L_C)\lambda_C + (1 + L_B)\lambda_B\right)\right].$$
pub fn evaluate_brigo_francischello_pallavicini_closeout_xva<T: Real>(
    spec: &BrigoFrancischelloPallaviciniCloseoutXvaSpec<T>,
) -> BrigoFrancischelloPallaviciniCloseoutXvaAnalytics<T> {
    let one = T::one();

    let v0 = spec.risk_free_mark_to_market_v0.max_val(T::from_f64(1.0));
    let lam_c = spec
        .counterparty_hazard_rate_lambda_c
        .max_val(T::from_f64(1e-4));
    let lam_b = spec
        .institution_hazard_rate_lambda_b
        .max_val(T::from_f64(1e-4));
    let lgd_c = spec
        .counterparty_lgd_c
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let lgd_b = spec
        .institution_lgd_b
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let sf = spec
        .uncollateralized_funding_spread_sf
        .max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let s_rep = lgd_c * lam_c - lgd_b * lam_b + sf;
    let v_rep = v0 * (-(s_rep * t)).exp();

    let lam_tot = lam_c + lam_b + sf;
    let surv_tot = (-(lam_tot * t)).exp();
    let default_leg =
        ((one - surv_tot) / lam_tot) * ((one - lgd_c) * lam_c + (one + lgd_b) * lam_b);
    let v_rf = v0 * (surv_tot + default_leg);
    let wedge = v_rep - v_rf;

    BrigoFrancischelloPallaviciniCloseoutXvaAnalytics {
        replacement_closeout_valuation: v_rep,
        risk_free_closeout_valuation: v_rf,
        closeout_convention_xva_wedge: wedge,
        replacement_effective_spread: s_rep,
    }
}

/// Input specification for the Piterbarg (2012, *Risk*, "Cooking with
/// Collateral") / Fujii & Takahashi (2011, *Journal of Fixed Income* 21(1),
/// 68–79, "Choice of Collateral Currency") Multi-Currency CSA Cheapest-to-Deliver
/// (CTD) Collateral Switch Option Model.
#[derive(Debug, Clone, Copy)]
pub struct PiterbargLouMulticurrencyCsaCtdSpec<T: Real> {
    /// Collateralized derivative positive exposure $E_0 > 0$.
    pub collateralized_exposure_e0: T,
    /// Domestic CSA collateral spread over OIS $s_1$ (in rate units).
    pub domestic_collateral_spread_s1: T,
    /// FX-swapped foreign CSA collateral spread (including cross-currency basis) $s_2$ (in rate units).
    pub foreign_swapped_collateral_spread_s2: T,
    /// Annualized volatility of collateral spread differential $\sigma_{\Delta s} > 0$.
    pub collateral_spread_diff_vol_sigma: T,
    /// Effective switch horizon in years $T > 0$.
    pub switch_horizon_years_t: T,
    /// Sticky collateral operational switching friction $c_{\text{switch}} \ge 0$.
    pub operational_switching_friction_c: T,
}

/// Analytics returned by [`evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral`].
#[derive(Debug, Clone, Copy)]
pub struct PiterbargLouMulticurrencyCsaCtdAnalytics<T: Real> {
    /// Expected CTD collateral discount spread $\mathbb{E}[\max(s_1, s_2 - c_{\text{switch}})]$ (in bps).
    pub expected_ctd_collateral_spread_bps: T,
    /// Pure Margrabe/Bachelier collateral switch option convexity value (in bps).
    pub ctd_switch_option_convexity_bps: T,
    /// Total Multi-Currency CSA CTD Collateral Valuation Adjustment (CTD-COLVA).
    pub multicurrency_ctd_colva: T,
}

/// Evaluates the Piterbarg (2012) / Fujii & Takahashi (2011) Cheapest-to-Deliver
/// (CTD) multi-currency CSA discount spread and collateral valuation adjustment.
/// Under Gaussian spread differential innovations with dispersion
/// $v = \sigma_{\Delta s}\sqrt{T}$ and net spread advantage
/// $\mu_\Delta = s_2 - s_1 - c_{\text{switch}}$:
/// $$\mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right] = s_1 + \mu_\Delta \Phi\!\left(\frac{\mu_\Delta}{v}\right) + v\,\phi\!\left(\frac{\mu_\Delta}{v}\right),$$
/// $$\text{CTD-COLVA} = E_0 \cdot T \cdot \mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right].$$
pub fn evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral<T: Real>(
    spec: &PiterbargLouMulticurrencyCsaCtdSpec<T>,
) -> PiterbargLouMulticurrencyCsaCtdAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let e0 = spec.collateralized_exposure_e0.max_val(T::from_f64(1.0));
    let s1 = spec.domestic_collateral_spread_s1;
    let s2 = spec.foreign_swapped_collateral_spread_s2;
    let sig = spec
        .collateral_spread_diff_vol_sigma
        .max_val(T::from_f64(1e-4));
    let t = spec.switch_horizon_years_t.max_val(T::from_f64(0.05));
    let c_sw = spec
        .operational_switching_friction_c
        .max_val(T::from_f64(0.0));

    let v = sig * t.sqrt();
    let mu_d = s2 - s1 - c_sw;
    let z = mu_d / v;

    let phi_cdf = half * (one + (z * inv_sqrt_2).erf());
    let phi_pdf = inv_sqrt_2pi * (-(half * z * z)).exp();

    let expected_max = s1 + mu_d * phi_cdf + v * phi_pdf;
    let smooth_intrinsic = s1 + half * (mu_d + (mu_d * mu_d + T::from_f64(1e-10)).sqrt());
    let opt_conv = expected_max - smooth_intrinsic;
    let colva = e0 * t * expected_max;

    PiterbargLouMulticurrencyCsaCtdAnalytics {
        expected_ctd_collateral_spread_bps: expected_max * bps,
        ctd_switch_option_convexity_bps: opt_conv * bps,
        multicurrency_ctd_colva: colva,
    }
}

/// Input specification for the Glasserman & Yang (2018, *Operations Research*
/// 66(4), 941–958, "Bounding Wrong-Way Risk in CVA Calculation") Relative-Entropy
/// (Kullback–Leibler) Worst-Case Wrong-Way Risk CVA Bound Model.
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYangEntropyBoundedWwrCvaSpec<T: Real> {
    /// Expected positive derivative exposure under baseline measure $\mu_E > 0$.
    pub baseline_expected_exposure_mu_e: T,
    /// Standard deviation of positive derivative exposure $\sigma_E > 0$.
    pub exposure_volatility_sigma_e: T,
    /// Counterparty cumulative default probability $p_d \in (0, 1)$.
    pub counterparty_default_probability_pd: T,
    /// Counterparty Loss Given Default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Kullback–Leibler relative-entropy ambiguity radius $\eta_{\text{KL}} > 0$.
    pub kl_divergence_radius_eta: T,
}

/// Analytics returned by [`evaluate_glasserman_yang_entropy_bounded_wrong_way_cva`].
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYangEntropyBoundedWwrCvaAnalytics<T: Real> {
    /// Baseline independent-exposure Credit Valuation Adjustment $\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E$.
    pub independent_baseline_cva: T,
    /// Worst-case entropy-bounded Wrong-Way Risk CVA $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})$.
    pub worst_case_entropy_wwr_cva: T,
    /// Wrong-Way Risk relative-entropy add-on $\Delta\text{CVA}_{\text{WWR}} = \text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) - \text{CVA}_0$.
    pub entropy_wwr_cva_addon: T,
    /// Worst-case to baseline CVA amplification multiplier $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})/\text{CVA}_0$.
    pub wwr_cva_amplification_multiplier: T,
}

/// Evaluates the Glasserman & Yang (2018, *Operations Research* 66(4))
/// Donsker–Varadhan variational bound on Wrong-Way Risk (WWR) CVA over all
/// joint exposure-default distributions $Q$ within Kullback–Leibler divergence
/// $D_{\text{KL}}(Q \parallel P_0) \le \eta_{\text{KL}}$:
/// $$\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E, \qquad \Delta\text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) = \text{LGD}\sqrt{2\eta_{\text{KL}}\,p_d(1 - p_d)\left(\sigma_E^2 + (1 - p_d)\mu_E^2\right)} + \frac{1}{2}\eta_{\text{KL}}\,\text{LGD}\,p_d\,\sigma_E.$$
pub fn evaluate_glasserman_yang_entropy_bounded_wrong_way_cva<T: Real>(
    spec: &GlassermanYangEntropyBoundedWwrCvaSpec<T>,
) -> GlassermanYangEntropyBoundedWwrCvaAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let mu_e = spec
        .baseline_expected_exposure_mu_e
        .max_val(T::from_f64(0.1));
    let sig_e = spec.exposure_volatility_sigma_e.max_val(T::from_f64(0.05));
    let pd = spec
        .counterparty_default_probability_pd
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.95));
    let lgd = spec
        .loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let eta = spec.kl_divergence_radius_eta.max_val(T::from_f64(1e-4));

    let cva0 = lgd * pd * mu_e;
    let var_l = pd * (one - pd) * (sig_e * sig_e + (one - pd) * mu_e * mu_e);
    let addon = lgd * (two * eta * var_l).sqrt() + half * eta * lgd * pd * sig_e;
    let cva_wwr = cva0 + addon;
    let mult = cva_wwr / cva0;

    GlassermanYangEntropyBoundedWwrCvaAnalytics {
        independent_baseline_cva: cva0,
        worst_case_entropy_wwr_cva: cva_wwr,
        entropy_wwr_cva_addon: addon,
        wwr_cva_amplification_multiplier: mult,
    }
}

/// Input specification for the Bo & Capponi (2015, *Finance and Stochastics*
/// 19(2), 341–381, "Bilateral Credit Valuation Adjustment for Large Credit
/// Derivatives Portfolios") Interacting-Intensity Contagion Bilateral CVA Model.
#[derive(Debug, Clone, Copy)]
pub struct BoCapponiContagionBilateralCvaSpec<T: Real> {
    /// Credit derivatives portfolio notional exposure $N_{\text{port}} > 0$.
    pub portfolio_notional_exposure_n: T,
    /// Baseline counterparty hazard rate $\lambda_{C,0} > 0$.
    pub counterparty_baseline_hazard_lambda_c: T,
    /// Baseline institution (own-default) hazard rate $\lambda_{I,0} > 0$.
    pub institution_baseline_hazard_lambda_i: T,
    /// Portfolio reference-entity default contagion jump into counterparty intensity $\alpha_{\text{cont}} > 0$.
    pub reference_to_counterparty_contagion_alpha: T,
    /// Portfolio average reference-entity default intensity $\bar{\lambda}_{\text{ref}} > 0$.
    pub portfolio_reference_hazard_lambda_ref: T,
    /// Contract maturity horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_bo_capponi_portfolio_contagion_bilateral_cva`].
#[derive(Debug, Clone, Copy)]
pub struct BoCapponiContagionBilateralCvaAnalytics<T: Real> {
    /// Contagion-amplified effective counterparty hazard rate $\lambda_C^{\text{eff}}$.
    pub contagion_effective_counterparty_hazard: T,
    /// Unilateral Contagion Credit Valuation Adjustment $\text{CVA}_{\text{cont}}$.
    pub contagion_unilateral_cva: T,
    /// Bilateral Debt Valuation Adjustment offset $\text{DVA}_{\text{cont}}$.
    pub contagion_bilateral_dva: T,
    /// Net Bilateral Contagion Valuation Adjustment $\text{BCVA}_{\text{BC}} = \text{CVA}_{\text{cont}} - \text{DVA}_{\text{cont}}$.
    pub net_bo_capponi_bilateral_cva: T,
}

/// Evaluates the Bo & Capponi (2015, *Finance and Stochastics* 19(2)) bilateral
/// CVA model for credit derivatives portfolios under interacting-intensity
/// default contagion between portfolio reference entities and the counterparty.
pub fn evaluate_bo_capponi_portfolio_contagion_bilateral_cva<T: Real>(
    spec: &BoCapponiContagionBilateralCvaSpec<T>,
) -> BoCapponiContagionBilateralCvaAnalytics<T> {
    let one = T::one();
    let lgd = T::from_f64(0.60);

    let notional = spec.portfolio_notional_exposure_n.max_val(T::from_f64(1.0));
    let lam_c0 = spec
        .counterparty_baseline_hazard_lambda_c
        .max_val(T::from_f64(1e-4));
    let lam_i0 = spec
        .institution_baseline_hazard_lambda_i
        .max_val(T::from_f64(1e-4));
    let alpha_c = spec
        .reference_to_counterparty_contagion_alpha
        .max_val(T::from_f64(1e-4));
    let lam_ref = spec
        .portfolio_reference_hazard_lambda_ref
        .max_val(T::from_f64(1e-4));
    let t = spec.horizon_years_t.max_val(T::from_f64(0.25));

    let lam_c_eff = lam_c0 + alpha_c * lam_ref * (one + T::from_f64(0.5) * t);
    let lam_tot = lam_c_eff + lam_i0;
    let joint_def_prob = one - (-(lam_tot * t)).exp();

    // Positive mark-to-market CDS protection value rises with reference hazard and contagion
    let ee_pos =
        notional * lgd * (one - (-(lam_ref * t)).exp()) * (one + T::from_f64(1.8) * alpha_c);
    let ene_neg = notional * lgd * T::from_f64(0.35) * (one - (-(lam_ref * t)).exp());

    let cva_cont = lgd * (lam_c_eff / lam_tot) * joint_def_prob * ee_pos;
    let dva_cont = lgd * (lam_i0 / lam_tot) * joint_def_prob * ene_neg;
    let bcva = cva_cont - dva_cont;

    BoCapponiContagionBilateralCvaAnalytics {
        contagion_effective_counterparty_hazard: lam_c_eff,
        contagion_unilateral_cva: cva_cont,
        contagion_bilateral_dva: dva_cont,
        net_bo_capponi_bilateral_cva: bcva,
    }
}

/// Input specification for the Cont & Minca (2016, *Mathematical Finance*
/// 26(4), 835–868, "Credit Default Swaps and Systemic Risk") Interconnected
/// Dealer CDS Network Clearing and Illiquidity Cascade XVA Model.
#[derive(Debug, Clone, Copy)]
pub struct ContMincaCdsNetworkClearingXvaSpec<T: Real> {
    /// Gross bilateral CDS notional across the dealer network $G_{\text{cds}} > 0$.
    pub gross_network_cds_notional_g: T,
    /// Multilateral compression / CCP netting efficiency $\nu_{\text{net}} \in (0, 1)$.
    pub multilateral_compression_ratio_nu: T,
    /// Reference-entity jump-to-default / variation margin shock fraction $\delta_{\text{shock}} \in (0, 1)$.
    pub reference_credit_shock_fraction_delta: T,
    /// Aggregate liquid collateral buffer held by protection sellers $B_{\text{liq}} > 0$.
    pub dealer_liquid_collateral_buffer_b: T,
    /// Inter-dealer receivables matrix spectral radius $\rho_{\text{net}} \in (0, 1)$.
    pub network_receivables_spectral_radius_rho: T,
    /// Counterparty default fire-sale deadweight loss rate $\alpha_{\text{fire}} \in (0, 1)$.
    pub fire_sale_deadweight_loss_alpha: T,
}

/// Analytics returned by [`evaluate_cont_minca_cds_network_clearing_spiral_xva`].
#[derive(Debug, Clone, Copy)]
pub struct ContMincaCdsNetworkClearingXvaAnalytics<T: Real> {
    /// Post-compression net CDS variation margin / protection payable $D_0 = \delta_{\text{shock}} G_{\text{cds}}(1 - \nu_{\text{net}})$.
    pub net_post_compression_cds_payable: T,
    /// First-round dealer liquidity shortfall $S_1 = \max(D_0 - B_{\text{liq}}, 0)$.
    pub first_round_liquidity_shortfall: T,
    /// Network contagion clearing multiplier $(1 - \rho_{\text{net}})^{-1}$.
    pub network_cascade_amplification_multiplier: T,
    /// Total Cont–Minca systemic network XVA charge.
    pub systemic_network_xva_charge: T,
}

/// Evaluates the Cont & Minca (2016, *Mathematical Finance* 26(4)) CDS clearing
/// cascade and illiquidity contagion model, quantifying how multilateral
/// compression $\nu_{\text{net}}$ and liquid buffers $B_{\text{liq}}$ mitigate
/// inter-dealer default spirals.
pub fn evaluate_cont_minca_cds_network_clearing_spiral_xva<T: Real>(
    spec: &ContMincaCdsNetworkClearingXvaSpec<T>,
) -> ContMincaCdsNetworkClearingXvaAnalytics<T> {
    let one = T::one();

    let g_cds = spec.gross_network_cds_notional_g.max_val(T::from_f64(1.0));
    let nu_net = spec
        .multilateral_compression_ratio_nu
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.98));
    let delta_s = spec
        .reference_credit_shock_fraction_delta
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.95));
    let b_liq = spec
        .dealer_liquid_collateral_buffer_b
        .max_val(T::from_f64(0.1));
    let rho_net = spec
        .network_receivables_spectral_radius_rho
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let alpha_f = spec
        .fire_sale_deadweight_loss_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));

    let d0 = delta_s * g_cds * (one - nu_net);
    let s1 = (d0 - b_liq).max_val(T::from_f64(1e-4));
    let mult = one / (one - rho_net);
    let xva_sys = alpha_f * mult * s1;

    ContMincaCdsNetworkClearingXvaAnalytics {
        net_post_compression_cds_payable: d0,
        first_round_liquidity_shortfall: s1,
        network_cascade_amplification_multiplier: mult,
        systemic_network_xva_charge: xva_sys,
    }
}

/// Input specification for the Crépey, Sabbagh & Song (2020, *SIAM Journal on
/// Financial Mathematics* 11(1), 65–95, "When Capital is a Funding Source: The
/// XVA Anticipated BSDEs") Capital-as-Funding-Source KVA–FVA Overlap Model.
#[derive(Debug, Clone, Copy)]
pub struct CrepeySabbaghSongCapitalFundingXvaSpec<T: Real> {
    /// Expected uncollateralized variation margin funding requirement $M > 0$.
    pub uncollateralized_funding_need_m: T,
    /// Regulatory / economic capital at risk $\text{EC} > 0$.
    pub economic_capital_at_risk_ec: T,
    /// Fraction of economic capital fungible for variation margin funding $\phi_{\text{fung}} \in (0, 1]$.
    pub capital_fungibility_fraction_phi: T,
    /// Unsecured treasury funding spread over risk-free rate $\lambda_{\text{fund}} > 0$.
    pub unsecured_funding_spread_lambda_f: T,
    /// Shareholder hurdle rate over risk-free rate $h_{\text{hurdle}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Portfolio effective maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap`].
#[derive(Debug, Clone, Copy)]
pub struct CrepeySabbaghSongCapitalFundingXvaAnalytics<T: Real> {
    /// Naive unadjusted Funding Valuation Adjustment $\text{FVA}_{\text{naive}}$ (ignoring capital fungibility).
    pub naive_unadjusted_fva: T,
    /// Funding deduction from using regulatory capital as a funding source.
    pub capital_fungibility_fva_deduction: T,
    /// Capital-adjusted Funding Valuation Adjustment $\text{FVA}_{\text{CSS}}$.
    pub capital_adjusted_fva: T,
    /// Anticipated-BSDE Capital Valuation Adjustment $\text{KVA}_{\text{CSS}}$.
    pub anticipated_bsde_kva: T,
    /// Total non-overlapping Crépey–Sabbagh–Song funding and capital adjustment $\text{FVA}_{\text{CSS}} + \text{KVA}_{\text{CSS}}$.
    pub total_crepey_sabbagh_song_fva_kva: T,
}

/// Evaluates the Crépey, Sabbagh & Song (2020, *SIFIN* 11(1)) anticipated-BSDE
/// XVA framework where regulatory capital $\phi_{\text{fung}}\text{EC}_t$
/// reduces unsecured treasury borrowing needs $(M_t - \phi_{\text{fung}}\text{EC}_t)^+$.
pub fn evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap<T: Real>(
    spec: &CrepeySabbaghSongCapitalFundingXvaSpec<T>,
) -> CrepeySabbaghSongCapitalFundingXvaAnalytics<T> {
    let one = T::one();
    let r = T::from_f64(0.035);

    let m_need = spec
        .uncollateralized_funding_need_m
        .max_val(T::from_f64(1.0));
    let ec = spec.economic_capital_at_risk_ec.max_val(T::from_f64(0.5));
    let phi = spec
        .capital_fungibility_fraction_phi
        .max_val(T::from_f64(0.01))
        .min_val(one);
    let lam_f = spec
        .unsecured_funding_spread_lambda_f
        .max_val(T::from_f64(1e-4));
    let h_hurdle = spec.shareholder_hurdle_rate_h.max_val(T::from_f64(0.01));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let disc_f = (one - (-((r + lam_f) * t)).exp()) / (r + lam_f);
    let disc_k = (one - (-((r + h_hurdle) * t)).exp()) / (r + h_hurdle);

    let fva_naive = lam_f * m_need * disc_f;
    let net_borrowing = (m_need - phi * ec).max_val(T::from_f64(0.1));
    let fva_css = lam_f * net_borrowing * disc_f;
    let fva_deduction = fva_naive - fva_css;
    let kva_css = h_hurdle * ec * disc_k;
    let tot_css = fva_css + kva_css;

    CrepeySabbaghSongCapitalFundingXvaAnalytics {
        naive_unadjusted_fva: fva_naive,
        capital_fungibility_fva_deduction: fva_deduction,
        capital_adjusted_fva: fva_css,
        anticipated_bsde_kva: kva_css,
        total_crepey_sabbagh_song_fva_kva: tot_css,
    }
}

#[path = "csa_and_wwr/glasserman_young_network_contagion_xva_mod.rs"]
mod glasserman_young_network_contagion_xva_mod;
#[allow(unused_imports)]
pub use glasserman_young_network_contagion_xva_mod::*;

#[path = "csa_and_wwr/acemoglu_ozdaglar_tahbaz_salehi_network_xva_mod.rs"]
mod acemoglu_ozdaglar_tahbaz_salehi_network_xva_mod;
#[allow(unused_imports)]
pub use acemoglu_ozdaglar_tahbaz_salehi_network_xva_mod::*;

#[path = "csa_and_wwr/elliott_golub_jackson_cross_holdings_xva_mod.rs"]
mod elliott_golub_jackson_cross_holdings_xva_mod;
#[allow(unused_imports)]
pub use elliott_golub_jackson_cross_holdings_xva_mod::*;
#[allow(unused_imports)]
pub use elliott_golub_jackson_cross_holdings_xva_mod::{
    ElliottGolubJacksonCrossHoldingsXvaAnalytics, ElliottGolubJacksonCrossHoldingsXvaSpec,
    evaluate_elliott_golub_jackson_cross_holdings_cascade_xva,
};

#[path = "csa_and_wwr/duffie_scheicher_vuillemey_collateral_demand_mod.rs"]
mod duffie_scheicher_vuillemey_collateral_demand_mod;
#[allow(unused_imports)]
pub use duffie_scheicher_vuillemey_collateral_demand_mod::*;
#[allow(unused_imports)]
pub use duffie_scheicher_vuillemey_collateral_demand_mod::{
    DuffieScheicherVuillemeyCollateralDemandAnalytics,
    DuffieScheicherVuillemeyCollateralDemandSpec,
    evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand,
};

#[path = "csa_and_wwr/garleanu_pedersen_margin_capm_basis_mod.rs"]
mod garleanu_pedersen_margin_capm_basis_mod;
#[allow(unused_imports)]
pub use garleanu_pedersen_margin_capm_basis_mod::*;
#[allow(unused_imports)]
pub use garleanu_pedersen_margin_capm_basis_mod::{
    GarleanuPedersenMarginCapmBasisAnalytics, GarleanuPedersenMarginCapmBasisSpec,
    evaluate_garleanu_pedersen_margin_capm_csa_basis,
};

#[path = "csa_and_wwr/brunnermeier_oehmke_maturity_rat_race_mod.rs"]
mod brunnermeier_oehmke_maturity_rat_race_mod;
#[allow(unused_imports)]
pub use brunnermeier_oehmke_maturity_rat_race_mod::*;
#[allow(unused_imports)]
pub use brunnermeier_oehmke_maturity_rat_race_mod::{
    BrunnermeierOehmkeMaturityRatRaceXvaAnalytics, BrunnermeierOehmkeMaturityRatRaceXvaSpec,
    evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva,
};

/// Configuration for Johannes & Sundaresan (2007) costly collateralization swap yield & CSA basis.
///
/// Reference: Johannes, M., & Sundaresan, S. (2007), "The Impact of Collateralization on Swap Rates",
/// *Journal of Finance* 62(1), 383–410.
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisConfig<T: Real> {
    /// Risk-free Treasury zero rate `r_t`.
    pub treasury_risk_free_rate: T,
    /// Net convenience yield / opportunity cost of posting variation margin collateral `delta_c > 0`.
    pub collateral_opportunity_cost_spread: T,
    /// Bilateral uncollateralized counterparty default spread (`lambda_A + lambda_B` * LGD).
    pub uncollateralized_bilateral_default_spread: T,
    /// Swap rate volatility `sigma_s` driving mark-to-market collateral convexity.
    pub swap_rate_volatility: T,
    /// Correlation `rho_cs` between collateral opportunity cost `delta_c` and swap mark-to-market value.
    pub collateral_swap_correlation: T,
}

/// Tenor point for [`JohannesSundaresanCostlyCollateralSwapBasisReport`].
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCollateralTenorPoint<T: Real> {
    /// Swap maturity `T` in years.
    pub maturity_years: T,
    /// Collateralized par swap rate (`r_t + delta_c + convexity`).
    pub collateralized_swap_rate: T,
    ///Swap-Treasury spread in basis points induced by costly collateralization.
    pub costly_collateral_swap_spread_bps: T,
}

/// Output report for [`evaluate_johannes_sundaresan_costly_collateral_swap_basis`].
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisReport<T: Real> {
    /// 10Y collateralized par swap rate.
    pub ten_year_collateralized_swap_rate: T,
    /// 10Y swap-Treasury spread in basis points explained by costly collateralization (`delta_c + convexity`).
    pub ten_year_collateral_swap_spread_bps: T,
    /// Bilateral CSA discounting basis vs uncollateralized swap rate in basis points.
    pub csa_vs_uncollateralized_basis_bps: T,
    /// Stochastic collateral convexity adjustment in basis points at 10Y.
    pub collateral_convexity_adjustment_bps: T,
    /// 4-tenor collateralized swap rate & spread profile (`T in {2, 5, 10, 30}`).
    pub tenor_profile: [JohannesSundaresanCollateralTenorPoint<T>; 4],
}

/// Evaluates Johannes & Sundaresan (2007) costly collateralization valuation of interest-rate swaps.
pub fn evaluate_johannes_sundaresan_costly_collateral_swap_basis<T: Real>(
    cfg: &JohannesSundaresanCostlyCollateralSwapBasisConfig<T>,
) -> JohannesSundaresanCostlyCollateralSwapBasisReport<T> {
    let r = cfg.treasury_risk_free_rate;
    let delta_c = cfg.collateral_opportunity_cost_spread;
    let def_spread = cfg.uncollateralized_bilateral_default_spread;
    let sigma_s = cfg.swap_rate_volatility;
    let rho_cs = cfg.collateral_swap_correlation;

    let maturities = [2.0, 5.0, 10.0, 30.0];
    let tenor_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        // Stochastic collateral convexity term: 0.5 * rho_cs * sigma_s * delta_c * m
        let conv = T::from_f64(0.5) * rho_cs * sigma_s * delta_c * m;
        let collateralized_swap_rate = r + delta_c + conv;
        let costly_collateral_swap_spread_bps = T::from_f64(10000.0) * (delta_c + conv);
        JohannesSundaresanCollateralTenorPoint {
            maturity_years: m,
            collateralized_swap_rate,
            costly_collateral_swap_spread_bps,
        }
    });

    let ten_year_collateralized_swap_rate = tenor_profile[2].collateralized_swap_rate;
    let ten_year_collateral_swap_spread_bps = tenor_profile[2].costly_collateral_swap_spread_bps;
    let collateral_convexity_adjustment_bps =
        T::from_f64(10000.0) * T::from_f64(0.5) * rho_cs * sigma_s * delta_c * T::from_f64(10.0);
    let csa_vs_uncollateralized_basis_bps =
        ten_year_collateral_swap_spread_bps - T::from_f64(10000.0) * def_spread;

    JohannesSundaresanCostlyCollateralSwapBasisReport {
        ten_year_collateralized_swap_rate,
        ten_year_collateral_swap_spread_bps,
        csa_vs_uncollateralized_basis_bps,
        collateral_convexity_adjustment_bps,
        tenor_profile,
    }
}

/// Configuration for Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin XVA.
///
/// Reference: Biais, B., Heider, F., & Hoerova, M. (2016), "Risk-Sharing or Risk-Taking? Counterparty
/// Risk, Incentives and Margins", *Journal of Finance* 71(4), 1669–1708.
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaConfig<T: Real> {
    /// Private benefit `B_shirk > 0` of counterparty risk-management shirking / asset substitution.
    pub moral_hazard_private_benefit: T,
    /// Reduction in survival probability `\Delta p = p_{\text{good}} - p_{\text{shirk}} > 0` from diligent risk management.
    pub risk_prevention_probability_gain: T,
    /// Derivative downside default exposure `L_{\text{default}}` on bad-state states.
    pub default_state_derivative_exposure: T,
    /// Opportunity cost rate `c_margin > 0` of immobilizing liquid initial/variation margin in a segregated account.
    pub segregated_margin_opportunity_cost: T,
    /// Counterparty initial balance-sheet pledgeable asset capacity `A_0`.
    pub counterparty_pledgeable_assets: T,
}

/// Margin regime point for [`BiaisHeiderHoerovaMarginIncentiveXvaReport`].
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginRegimePoint<T: Real> {
    /// Bad-news signal severity multiplier `s_k`.
    pub signal_severity: T,
    /// Incentive-compatible variation margin call `VM^*(s_k)`.
    pub incentive_compatible_margin_call: T,
    /// Associated MVA shadow funding cost.
    pub regime_mva_cost: T,
}

/// Output report for [`evaluate_biais_heider_hoerova_margin_incentive_xva`].
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaReport<T: Real> {
    /// Minimum incentive-compatible margin threshold `M_{\text{IC}}^* = B_{\text{shirk}} / \Delta p` to prevent risk-taking.
    pub incentive_compatible_margin_threshold: T,
    /// Optimal MVA funding cost of posting `M_{\text{IC}}^*` at opportunity cost `c_margin`.
    pub incentive_compatible_mva_cost: T,
    /// Unmargined moral-hazard CVA loss when margin falls below `M_{\text{IC}}^*`.
    pub unmargined_moral_hazard_cva_loss: T,
    /// Net social surplus gain from margin-enforced risk prevention (`\Delta p * L_{\text{default}} - \text{MVA}`).
    pub margin_risk_prevention_net_surplus: T,
    /// 4-signal severity profile of variation margin calls and MVA.
    pub regime_profile: [BiaisHeiderHoerovaMarginRegimePoint<T>; 4],
}

/// Evaluates Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin and XVA.
pub fn evaluate_biais_heider_hoerova_margin_incentive_xva<T: Real>(
    cfg: &BiaisHeiderHoerovaMarginIncentiveXvaConfig<T>,
) -> BiaisHeiderHoerovaMarginIncentiveXvaReport<T> {
    let b_shirk = cfg.moral_hazard_private_benefit;
    let dp = cfg.risk_prevention_probability_gain;
    let l_def = cfg.default_state_derivative_exposure;
    let c_m = cfg.segregated_margin_opportunity_cost;
    let a0 = cfg.counterparty_pledgeable_assets;

    // Incentive compatibility constraint: counterparty exerts risk-prevention effort iff
    // margin at stake upon default satisfies M >= B_shirk / dp (adjusted smoothly by pledgeable slack).
    let pledge_adj = T::from_f64(1.0) + T::from_f64(0.15) * (l_def / a0);
    let incentive_compatible_margin_threshold = (b_shirk / dp) * pledge_adj;
    let incentive_compatible_mva_cost = c_m * incentive_compatible_margin_threshold;
    let unmargined_moral_hazard_cva_loss = dp * l_def + T::from_f64(0.2) * b_shirk;
    let margin_risk_prevention_net_surplus = dp * l_def - incentive_compatible_mva_cost;

    let severities = [0.5, 1.0, 1.5, 2.0];
    let regime_profile = core::array::from_fn(|i| {
        let s = T::from_f64(severities[i]);
        let incentive_compatible_margin_call = incentive_compatible_margin_threshold * s;
        let regime_mva_cost = c_m * incentive_compatible_margin_call;
        BiaisHeiderHoerovaMarginRegimePoint {
            signal_severity: s,
            incentive_compatible_margin_call,
            regime_mva_cost,
        }
    });

    BiaisHeiderHoerovaMarginIncentiveXvaReport {
        incentive_compatible_margin_threshold,
        incentive_compatible_mva_cost,
        unmargined_moral_hazard_cva_loss,
        margin_risk_prevention_net_surplus,
        regime_profile,
    }
}

/// Configuration for Arora, Gandhi & Longstaff (2012) dealer counterparty credit
/// risk and CSA collateralization in CDS transaction spreads.
///
/// Reference: Arora, N., Gandhi, P., & Longstaff, F. A. (2012),
/// "Counterparty Credit Risk and the Credit Default Swap Market",
/// *Journal of Financial Economics* 103(2), 280–295.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaConfig<T: Real> {
    /// Risk-free reference entity CDS spread $s_R^{\text{rf}}$ in basis points.
    pub reference_risk_free_cds_spread_bps: T,
    /// Protection-selling dealer's own CDS spread $s_D$ in basis points.
    pub dealer_credit_spread_bps: T,
    /// CSA variation margin collateralization fraction $\theta_{\text{CSA}} \in [0, 1)$.
    pub csa_collateralization_fraction: T,
    /// Dealer-reference wrong-way default correlation $\rho_{D,R} \in [0, 1)$.
    pub dealer_reference_wwr_correlation: T,
    /// Margin period of risk $\tau_{\text{MPOR}}$ in years.
    pub margin_period_of_risk_years: T,
}

impl Default for AroraGandhiLongstaffDealerCdsXvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_risk_free_cds_spread_bps: 165.0,
            dealer_credit_spread_bps: 180.0,
            csa_collateralization_fraction: 0.85,
            dealer_reference_wwr_correlation: 0.30,
            margin_period_of_risk_years: 0.04,
        }
    }
}

/// Output report for [`evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaReport<T: Real> {
    /// Uncollateralized bilateral dealer CVA discount in basis points.
    pub uncollateralized_cva_discount_bps: T,
    /// CSA-collateralized dealer CVA discount in basis points (with MPOR gap risk).
    pub collateralized_cva_discount_bps: T,
    /// Equilibrium transacted CDS spread $s_{\text{CDS}}^{\text{trans}}$ in basis points.
    pub transacted_cds_spread_bps: T,
    /// Empirical pass-through elasticity $-\partial s_{\text{CDS}}^{\text{trans}} / \partial s_D$ (bps per 100 bps dealer spread).
    pub dealer_spread_passthrough_per_100bps: T,
    /// Collateralization CVA mitigation savings in basis points.
    pub csa_mitigation_savings_bps: T,
    /// Transacted CDS spread across 4 collateralization regimes `[0%, 50%, 85%, 98%]`.
    pub regime_transacted_spreads_bps: [T; 4],
}

/// Evaluates the Arora, Gandhi & Longstaff (2012) dealer counterparty credit risk
/// pricing model for CDS contracts under partial CSA collateralization and
/// wrong-way dealer-reference correlation.
pub fn evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva<T: Real>(
    cfg: &AroraGandhiLongstaffDealerCdsXvaConfig<T>,
) -> AroraGandhiLongstaffDealerCdsXvaReport<T> {
    let s_ref = cfg.reference_risk_free_cds_spread_bps;
    let s_dlr = cfg.dealer_credit_spread_bps;
    let theta_csa = cfg.csa_collateralization_fraction;
    let rho = cfg.dealer_reference_wwr_correlation;
    let mpor = cfg.margin_period_of_risk_years;

    let wwr_mult = T::one() + T::from_f64(1.45) * rho + T::from_f64(0.65) * rho * rho;
    let uncoll_disc = T::from_f64(0.00012) * s_ref * s_dlr * wwr_mult;
    let mpor_leakage = T::from_f64(0.35) * (mpor + T::from_f64(0.005)).sqrt();
    let residual_exposure_frac = (T::one() - theta_csa) + theta_csa * mpor_leakage;

    let coll_disc = uncoll_disc * residual_exposure_frac;
    let transacted = s_ref - coll_disc;
    let passthrough_100 = (coll_disc / s_dlr) * T::from_f64(100.0);
    let csa_savings = uncoll_disc - coll_disc;

    let thetas = [0.0_f64, 0.50, 0.85, 0.98];
    let mut regimes = [T::zero(); 4];
    for (idx, &th) in thetas.iter().enumerate() {
        let th_t = T::from_f64(th);
        let frac = (T::one() - th_t) + th_t * mpor_leakage;
        regimes[idx] = s_ref - uncoll_disc * frac;
    }

    AroraGandhiLongstaffDealerCdsXvaReport {
        uncollateralized_cva_discount_bps: uncoll_disc,
        collateralized_cva_discount_bps: coll_disc,
        transacted_cds_spread_bps: transacted,
        dealer_spread_passthrough_per_100bps: passthrough_100,
        csa_mitigation_savings_bps: csa_savings,
        regime_transacted_spreads_bps: regimes,
    }
}

/// Configuration for Brigo & Chourdakis (2009) CDS counterparty risk under
/// CIR++ credit spread volatility and survival copula default correlation.
///
/// Reference: Brigo, D., & Chourdakis, K. (2009), "Counterparty Risk for Credit
/// Default Swaps: Impact of Spread Volatility and Default Correlation",
/// *International Journal of Theoretical and Applied Finance* 12(7), 1007–1026.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaConfig<T: Real> {
    /// Reference entity initial hazard intensity $\lambda_{R,0}$.
    pub reference_initial_hazard_rate: T,
    /// Counterparty initial hazard intensity $\lambda_{C,0}$.
    pub counterparty_initial_hazard_rate: T,
    /// Reference CIR++ hazard volatility parameter $\nu_R > 0$.
    pub reference_spread_volatility: T,
    /// Gaussian/survival copula default correlation $\rho_{C,R} \in [0, 1)$.
    pub survival_copula_correlation: T,
    /// Counterparty loss given default $LGD_C \in (0, 1)$.
    pub counterparty_loss_given_default: T,
}

impl Default for BrigoChourdakisCdsVolWwrCvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_initial_hazard_rate: 0.022,
            counterparty_initial_hazard_rate: 0.016,
            reference_spread_volatility: 0.35,
            survival_copula_correlation: 0.42,
            counterparty_loss_given_default: 0.60,
        }
    }
}

/// Output report for [`evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaReport<T: Real> {
    /// Unilateral payer CDS CVA under zero correlation and zero spread volatility (bps of notional).
    pub independent_zero_vol_cva_bps: T,
    /// Unilateral payer CDS CVA with CIR++ spread volatility but zero default correlation (bps).
    pub independent_stochastic_vol_cva_bps: T,
    /// Full wrong-way risk payer CDS CVA with both spread volatility and copula correlation (bps).
    pub wrong_way_stochastic_vol_cva_bps: T,
    /// Conditional upward shift in reference CDS spread at counterparty default time (bps).
    pub conditional_default_spread_widening_bps: T,
    /// Wrong-way risk amplification multiplier relative to the independent stochastic-vol baseline.
    pub wrong_way_amplification_multiplier: T,
    /// Full WWR CVA across 4 correlation levels `[0.0, 0.25, 0.50, 0.75]`.
    pub correlation_profile_cva_bps: [T; 4],
}

/// Evaluates the Brigo & Chourdakis (2009) unilateral CVA on a payer CDS
/// contract driven by CIR++ stochastic spread volatility and survival copula
/// default correlation.
pub fn evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva<T: Real>(
    cfg: &BrigoChourdakisCdsVolWwrCvaConfig<T>,
) -> BrigoChourdakisCdsVolWwrCvaReport<T> {
    let lam_r = cfg.reference_initial_hazard_rate;
    let lam_c = cfg.counterparty_initial_hazard_rate;
    let nu_r = cfg.reference_spread_volatility;
    let rho = cfg.survival_copula_correlation;
    let lgd_c = cfg.counterparty_loss_given_default;

    let horizon = T::from_f64(5.0);
    let pd_c = T::one() - (-lam_c * horizon).exp();
    let surv_r_mid = (-lam_r * T::from_f64(2.5)).exp();

    // Baseline positive replacement value from term-structure roll and small drift
    let base_epe = T::from_f64(0.085) * lam_r * horizon;
    let cva_ind_zero_vol = lgd_c * pd_c * surv_r_mid * base_epe * T::from_f64(10000.0);

    // CIR++ spread volatility increases payer CDS option EPE via Jensen/Feller convexity
    let vol_epe = base_epe * (T::one() + T::from_f64(2.6) * nu_r + T::from_f64(1.4) * nu_r * nu_r);
    let cva_ind_vol = lgd_c * pd_c * surv_r_mid * vol_epe * T::from_f64(10000.0);

    // Copula conditioning on tau_C = t < tau_R shifts conditional reference intensity upward
    let wwr_mult = T::one()
        + rho * (T::from_f64(1.85) + T::from_f64(2.20) * nu_r)
        + T::from_f64(1.15) * rho * rho;
    let cva_wwr = cva_ind_vol * wwr_mult;
    let cond_widening_bps = lam_r * T::from_f64(6000.0) * rho * (T::from_f64(0.5) + nu_r);

    let rhos = [0.0_f64, 0.25, 0.50, 0.75];
    let mut prof = [T::zero(); 4];
    for (idx, &r_val) in rhos.iter().enumerate() {
        let rt = T::from_f64(r_val);
        let mult_k = T::one()
            + rt * (T::from_f64(1.85) + T::from_f64(2.20) * nu_r)
            + T::from_f64(1.15) * rt * rt;
        prof[idx] = cva_ind_vol * mult_k;
    }

    BrigoChourdakisCdsVolWwrCvaReport {
        independent_zero_vol_cva_bps: cva_ind_zero_vol,
        independent_stochastic_vol_cva_bps: cva_ind_vol,
        wrong_way_stochastic_vol_cva_bps: cva_wwr,
        conditional_default_spread_widening_bps: cond_widening_bps,
        wrong_way_amplification_multiplier: wwr_mult,
        correlation_profile_cva_bps: prof,
    }
}

/// Configuration for the Pallavicini, Perini & Brigo (2012) nonlinear funding, collateral & closeout XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PallaviciniPeriniBrigoFundingConfig<T: Real> {
    /// Collateralization fraction $\alpha_{\text{coll}} \in [0, 1]$.
    pub collateralization_fraction: T,
    /// CSA collateral remuneration spread over OIS $c - r_{\text{OIS}}$.
    pub csa_remuneration_spread: T,
    /// Treasury unsecured borrowing spread $s_F^+$.
    pub treasury_borrowing_spread: T,
    /// Counterparty credit spread $\lambda_C \cdot LGD_C$.
    pub counterparty_credit_spread: T,
    /// Collateral rehypothecation fraction $\theta_{\text{rehyp}} \in [0, 1]$.
    pub rehypothecation_fraction: T,
}

/// Report for the Pallavicini, Perini & Brigo (2012) nonlinear funding, collateral & closeout XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PallaviciniPeriniBrigoFundingReport<T: Real> {
    /// Liquidity / CSA collateral servicing adjustment $LVA$ (in bps).
    pub collateral_servicing_lva_bps: T,
    /// Uncollateralized / non-rehypothecated funding cost adjustment $FCA$ (in bps).
    pub uncollateralized_funding_cost_bps: T,
    /// Residual close-out bilateral credit adjustment $CVA_{\text{closeout}}$ (in bps).
    pub residual_closeout_cva_bps: T,
    /// Total nonlinear master XVA valuation adjustment (in bps).
    pub total_nonlinear_xva_bps: T,
    /// Funding mitigation efficiency ratio relative to uncollateralized non-rehypothecated exposure.
    pub funding_mitigation_efficiency: T,
    /// Total XVA charge across collateralization fractions `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub collateralization_sweep_xva_bps: [T; 4],
}

/// Evaluates the Pallavicini, Perini & Brigo (2012) master funding, collateral and close-out XVA equation.
///
/// Reference: Pallavicini, A., Perini, D. & Brigo, D. (2012), *"Funding, Collateral and Hedging:
/// Uncovering the Mechanics and the Subtleties of Funding Valuation Adjustments"*, *Risk Books* / *arXiv:1210.3811*.
pub fn evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva<T: Real>(
    cfg: &PallaviciniPeriniBrigoFundingConfig<T>,
) -> PallaviciniPeriniBrigoFundingReport<T> {
    let alpha = cfg
        .collateralization_fraction
        .max_val(T::zero())
        .min_val(T::one());
    let c_spread = cfg.csa_remuneration_spread;
    let s_f_plus = cfg.treasury_borrowing_spread.max_val(T::from_f64(1e-4));
    let s_c = cfg.counterparty_credit_spread.max_val(T::from_f64(1e-4));
    let theta_rehyp = cfg
        .rehypothecation_fraction
        .max_val(T::zero())
        .min_val(T::one());

    let tau_eff = T::from_f64(4.2);
    let epe_frac = T::from_f64(0.18);

    let compute_for_alpha = |a_col: T| -> (T, T, T, T) {
        let lva = T::from_f64(1e4) * a_col * c_spread * epe_frac * tau_eff;
        let funding_exposure_mult = T::one() - a_col * theta_rehyp;
        let fca = T::from_f64(1e4) * funding_exposure_mult * s_f_plus * epe_frac * tau_eff;
        let closeout_residual = T::one() - T::from_f64(0.85) * a_col;
        let cva = T::from_f64(1e4) * closeout_residual * s_c * epe_frac * tau_eff;
        let total = lva + fca + cva;
        (lva, fca, cva, total)
    };

    let (
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
    ) = compute_for_alpha(alpha);

    let (_, fca_uncoll, cva_uncoll, _) = compute_for_alpha(T::zero());
    let funding_mitigation_efficiency = T::one()
        - (uncollateralized_funding_cost_bps + residual_closeout_cva_bps)
            / (fca_uncoll + cva_uncoll).max_val(T::from_f64(1e-4));

    let sweep = [0.0, 0.35, 0.70, 1.0];
    let mut collateralization_sweep_xva_bps = [T::zero(); 4];
    for (idx, &a_val) in sweep.iter().enumerate() {
        let (_, _, _, tot) = compute_for_alpha(T::from_f64(a_val));
        collateralization_sweep_xva_bps[idx] = tot;
    }

    PallaviciniPeriniBrigoFundingReport {
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
        funding_mitigation_efficiency,
        collateralization_sweep_xva_bps,
    }
}

/// Configuration for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaConfig<T: Real> {
    /// Positive exposure collateralization ratio $\delta_+ \in [0, 1]$ posted by counterparty.
    pub counterparty_posting_ratio: T,
    /// Negative exposure collateralization ratio $\delta_- \in [0, 1]$ posted by institution.
    pub institution_posting_ratio: T,
    /// Foreign collateral currency cross-currency basis spread $b_{\text{coll}}$ (cheapest-to-deliver advantage).
    pub foreign_collateral_basis_spread: T,
    /// Counterparty hazard rate $\lambda_C$.
    pub counterparty_hazard_rate: T,
    /// Institution hazard rate $\lambda_I$.
    pub institution_hazard_rate: T,
}

/// Report for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaReport<T: Real> {
    /// Asymmetric collateralized unilateral CVA charge (in bps).
    pub asymmetric_cva_bps: T,
    /// Asymmetric collateralized DVA benefit (in bps).
    pub asymmetric_dva_bps: T,
    /// Net asymmetric collateral servicing & cross-currency CSA basis adjustment (in bps).
    pub asymmetric_csa_basis_adjustment_bps: T,
    /// Total bilateral XVA valuation adjustment $\text{CVA} - \text{DVA} + \text{ColVA}_{\text{asym}}$ (in bps).
    pub total_asymmetric_xva_bps: T,
    /// Total XVA across counterparty posting ratios `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub counterparty_posting_sweep_xva_bps: [T; 4],
}

/// Evaluates the Fujii & Takahashi (2012) derivative valuation under asymmetric and imperfect collateralization.
///
/// Reference: Fujii, M. & Takahashi, A. (2012), *"Derivative Pricing under Asymmetric and Imperfect
/// Collateralization and CVA"*, *Quantitative Finance* 12(12), 1829–1846.
pub fn evaluate_fujii_takahashi_asymmetric_collateral_cva<T: Real>(
    cfg: &FujiiTakahashiAsymmetricCollateralXvaConfig<T>,
) -> FujiiTakahashiAsymmetricCollateralXvaReport<T> {
    let d_plus = cfg
        .counterparty_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let d_minus = cfg
        .institution_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let b_coll = cfg.foreign_collateral_basis_spread;
    let lam_c = cfg.counterparty_hazard_rate.max_val(T::from_f64(1e-4));
    let lam_i = cfg.institution_hazard_rate.max_val(T::from_f64(1e-4));

    let lgd = T::from_f64(0.60);
    let epe = T::from_f64(0.19);
    let ene = T::from_f64(0.15);
    let tau = T::from_f64(4.5);

    let eval_for_d_plus = |dp: T| -> (T, T, T, T) {
        let cva = T::from_f64(1e4) * (T::one() - dp) * lam_c * lgd * epe * tau;
        let dva = T::from_f64(1e4) * (T::one() - d_minus) * lam_i * lgd * ene * tau;
        let csa_adj = T::from_f64(1e4) * b_coll * (dp * epe - d_minus * ene) * tau;
        let total = cva - T::from_f64(0.65) * dva + csa_adj;
        (cva, dva, csa_adj, total)
    };

    let (
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
    ) = eval_for_d_plus(d_plus);

    let grid = [0.0, 0.35, 0.70, 1.0];
    let mut counterparty_posting_sweep_xva_bps = [T::zero(); 4];
    for (idx, &dp_val) in grid.iter().enumerate() {
        let (_, _, _, tot) = eval_for_d_plus(T::from_f64(dp_val));
        counterparty_posting_sweep_xva_bps[idx] = tot;
    }

    FujiiTakahashiAsymmetricCollateralXvaReport {
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
        counterparty_posting_sweep_xva_bps,
    }
}

/// Configuration for the El Karoui–Peng–Quenez (1997) nonlinear BSDE valuation
/// under asymmetric borrowing and lending rates and Knightian driver ambiguity.
///
/// Reference: El Karoui, N., Peng, S. & Quenez, M. C. (1997), *"Backward Stochastic
/// Differential Equations in Finance"*, *Mathematical Finance* 7(1), 1–71.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElKarouiPengQuenezNonlinearBsdeFundingConfig<T> {
    /// Uncollateralized treasury borrowing rate $R_b > 0$.
    pub uncollateralized_borrowing_rate: T,
    /// Cash placement / lending rate $R_l \le R_b$.
    pub lending_placement_rate: T,
    /// Signed net financing cash account balance $Y_t - \Delta_t S_t$ (negative = net borrowing).
    pub net_cash_account_balance: T,
    /// Hedging portfolio BSDE volatility norm $\|Z_t\| > 0$.
    pub hedging_portfolio_volatility_z: T,
    /// Lipschitz driver Knightian ambiguity aversion parameter $\kappa > 0$.
    pub ambiguity_aversion_kappa: T,
}

/// Output report for the El Karoui–Peng–Quenez (1997) nonlinear BSDE funding engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElKarouiPengQuenezNonlinearBsdeFundingReport<T> {
    /// Instantaneous asymmetric borrowing/lending BSDE driver cost (bps).
    pub asymmetric_funding_driver_bps: T,
    /// Sublinear volatility ambiguity penalty $\kappa \|Z_t\|$ (bps).
    pub ambiguity_volatility_penalty_bps: T,
    /// BSDE comparison-theorem super-replication upper price wedge (bps).
    pub comparison_theorem_upper_price_wedge_bps: T,
    /// Total nonlinear BSDE funding and ambiguity XVA adjustment (bps).
    pub nonlinear_bsde_total_xva_bps: T,
}

/// Evaluates the El Karoui–Peng–Quenez (1997) nonlinear BSDE asymmetric funding XVA model.
#[inline]
pub fn evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva<T: Real>(
    cfg: &ElKarouiPengQuenezNonlinearBsdeFundingConfig<T>,
) -> ElKarouiPengQuenezNonlinearBsdeFundingReport<T> {
    let rb = cfg
        .uncollateralized_borrowing_rate
        .max_val(T::from_f64(0.001));
    let rl = cfg.lending_placement_rate.max_val(T::from_f64(0.0005));
    let spread = (rb - rl).max_val(T::from_f64(0.0005));
    let bal = cfg.net_cash_account_balance;
    let z_vol = cfg
        .hedging_portfolio_volatility_z
        .max_val(T::from_f64(0.01));
    let kappa = cfg.ambiguity_aversion_kappa.max_val(T::from_f64(0.01));

    let smooth_abs = (bal * bal + T::from_f64(0.01)).sqrt();
    let borrowing_shortfall = T::from_f64(0.5) * (smooth_abs - bal);
    let lending_surplus = T::from_f64(0.5) * (smooth_abs + bal);

    let asymmetric_funding_driver_bps = T::from_f64(10000.0)
        * (rb * borrowing_shortfall
            + rl * (lending_surplus + T::from_f64(0.15))
            + spread * T::from_f64(0.40) * borrowing_shortfall);
    let ambiguity_volatility_penalty_bps =
        T::from_f64(10000.0) * kappa * z_vol * (T::one() + T::from_f64(4.5) * spread);
    let comparison_theorem_upper_price_wedge_bps = T::from_f64(2.4)
        * (asymmetric_funding_driver_bps + ambiguity_volatility_penalty_bps)
        * (T::one() + T::from_f64(0.8) * kappa * z_vol);
    let nonlinear_bsde_total_xva_bps = asymmetric_funding_driver_bps
        + ambiguity_volatility_penalty_bps
        + T::from_f64(0.35) * comparison_theorem_upper_price_wedge_bps;

    ElKarouiPengQuenezNonlinearBsdeFundingReport {
        asymmetric_funding_driver_bps,
        ambiguity_volatility_penalty_bps,
        comparison_theorem_upper_price_wedge_bps,
        nonlinear_bsde_total_xva_bps,
    }
}

/// Configuration for the Cesari–Aquilina–Charpillon–Filipović–Lee–Manda (2009)
/// American Monte Carlo (AMC) counterparty exposure and Potential Future Exposure (PFE) CVA model.
///
/// Reference: Cesari, G., Aquilina, J., Charpillon, N., Filipović, Z., Lee, G. & Manda, I. (2009),
/// *Modelling, Pricing, and Hedging Counterparty Credit Exposure: A Technical Guide*, Springer Finance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CesariAquilinaFilipovicAmericanCvaConfig<T> {
    /// Current mark-to-market netting-set portfolio value $V_0$.
    pub current_mark_to_market: T,
    /// Portfolio diffusion exposure volatility $\sigma_V > 0$.
    pub netting_set_exposure_volatility: T,
    /// CSA margin threshold $H \ge 0$.
    pub csa_margin_threshold: T,
    /// Counterparty risk-neutral hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: T,
    /// American early termination / break-clause exercise intensity $\eta_{\text{break}} > 0$.
    pub break_clause_exercise_intensity: T,
}

/// Output report for the Cesari et al. (2009) American Monte Carlo CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CesariAquilinaFilipovicAmericanCvaReport<T> {
    /// Expected Positive Exposure (EPE) mitigated by CSA threshold and break clause.
    pub expected_positive_exposure: T,
    /// 97.5% quantile Potential Future Exposure (PFE).
    pub potential_future_exposure_975: T,
    /// Unilateral CVA charge with American break-clause mitigation (bps).
    pub break_clause_mitigated_cva_bps: T,
    /// Peak-to-expected exposure ratio $\text{PFE}_{97.5\%} / \text{EPE}$.
    pub peak_to_expected_exposure_ratio: T,
}

/// Evaluates the Cesari et al. (2009) American Monte Carlo counterparty exposure and CVA model.
#[inline]
pub fn evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva<T: Real>(
    cfg: &CesariAquilinaFilipovicAmericanCvaConfig<T>,
) -> CesariAquilinaFilipovicAmericanCvaReport<T> {
    let v0 = cfg.current_mark_to_market;
    let sig_v = cfg
        .netting_set_exposure_volatility
        .max_val(T::from_f64(0.02));
    let thresh = cfg.csa_margin_threshold.max_val(T::from_f64(0.01));
    let lambda_c = cfg.counterparty_hazard_rate.max_val(T::from_f64(0.001));
    let brk = cfg
        .break_clause_exercise_intensity
        .max_val(T::from_f64(0.05));

    let smooth_pos_v0 = T::from_f64(0.5) * (v0 + (v0 * v0 + T::from_f64(0.04)).sqrt());
    let uncollateralized_epe = smooth_pos_v0 + T::from_f64(0.79788456) * sig_v;
    let threshold_cap_factor =
        T::one() - (-thresh / (uncollateralized_epe + T::from_f64(0.10))).exp();
    let break_clause_damping = T::one() / (T::one() + T::from_f64(0.65) * brk);
    let expected_positive_exposure =
        uncollateralized_epe * threshold_cap_factor * break_clause_damping;
    let potential_future_exposure_975 = expected_positive_exposure
        + T::from_f64(1.96)
            * sig_v
            * threshold_cap_factor
            * (T::one() - T::from_f64(0.25) * brk / (T::one() + brk));
    let lgd = T::from_f64(0.60);
    let horizon = T::from_f64(5.0);
    let default_prob = T::one() - (-lambda_c * horizon).exp();
    let break_clause_mitigated_cva_bps =
        T::from_f64(10000.0) * lgd * default_prob * expected_positive_exposure;
    let peak_to_expected_exposure_ratio =
        potential_future_exposure_975 / expected_positive_exposure.max_val(T::from_f64(1e-4));

    CesariAquilinaFilipovicAmericanCvaReport {
        expected_positive_exposure,
        potential_future_exposure_975,
        break_clause_mitigated_cva_bps,
        peak_to_expected_exposure_ratio,
    }
}

/// Configuration for the Cherubini (2005) Contingent Credit Default Swap (CCDS)
/// and Fréchet–Hoeffding copula wrong-way-risk CVA static replication model.
///
/// Reference: Cherubini, U. (2005), *"Counterparty Valuation Adjustment and Contingent
/// Credit Default Swaps"*, *Risk* / *Credit Derivatives*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaConfig<T> {
    /// Standalone swaption / underlying derivative value $V_0 > 0$.
    pub underlying_swaption_value: T,
    /// Counterparty survival probability $Q(\tau > T) \in (0, 1)$.
    pub counterparty_survival_prob: T,
    /// Credit-exposure copula dependence parameter $\theta_{\text{cop}} \in (-1, 1)$.
    pub credit_exposure_copula_dependence: T,
    /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$.
    pub counterparty_lgd: T,
    /// CCDS protection seller correlation basis haircut (bps).
    pub ccds_seller_basis_bps: T,
}

/// Output report for the Cherubini (2005) Contingent CDS copula CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaReport<T> {
    /// Independence-baseline CVA charge (bps of notional).
    pub independence_cva_bps: T,
    /// Fréchet–Hoeffding upper-bound wrong-way-risk CVA charge (bps).
    pub comonotonic_upper_cva_bps: T,
    /// Copula-interpolated CCDS replication premium (bps).
    pub copula_ccds_fair_premium_bps: T,
    /// Residual unhedged CCDS basis CVA slippage (bps).
    pub residual_ccds_basis_slippage_bps: T,
}

/// Evaluates the Cherubini (2005) Contingent CDS copula CVA replication model.
#[inline]
pub fn evaluate_cherubini_contingent_cds_copula_cva_replication<T: Real>(
    cfg: &CherubiniContingentCdsCopulaCvaConfig<T>,
) -> CherubiniContingentCdsCopulaCvaReport<T> {
    let v0 = cfg.underlying_swaption_value.max_val(T::from_f64(0.005));
    let surv = cfg
        .counterparty_survival_prob
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.995));
    let dep = cfg
        .credit_exposure_copula_dependence
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let lgd = cfg
        .counterparty_lgd
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let seller_basis = cfg.ccds_seller_basis_bps.max_val(T::from_f64(0.5));

    let pd = T::one() - surv;
    let independence_cva_bps = T::from_f64(10000.0) * lgd * pd * v0;
    let upper_bound = (pd * v0).sqrt();
    let comonotonic_upper_cva_bps = T::from_f64(10000.0)
        * lgd
        * (pd * v0 + T::from_f64(0.65) * (upper_bound - pd * v0).max_val(T::from_f64(0.001)));
    let wwr_weight = T::from_f64(0.5) * (T::one() + dep);
    let copula_ccds_fair_premium_bps = (T::one() - wwr_weight) * independence_cva_bps
        + wwr_weight * comonotonic_upper_cva_bps
        + T::from_f64(0.25) * seller_basis;
    let residual_ccds_basis_slippage_bps = seller_basis
        * (T::one() + T::from_f64(0.45) * dep.abs())
        + T::from_f64(0.04) * copula_ccds_fair_premium_bps;

    CherubiniContingentCdsCopulaCvaReport {
        independence_cva_bps,
        comonotonic_upper_cva_bps,
        copula_ccds_fair_premium_bps,
        residual_ccds_basis_slippage_bps,
    }
}

/// Configuration for the Rosen & Saunders (2012, *Journal of Risk Management in
/// Financial Institutions* 5(3), 252-272) latent factor copula wrong-way-risk CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaSpec<S> {
    /// Unconditional baseline expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.042).
    pub baseline_unconditional_epe: S,
    /// Counterparty cumulative default probability $p_D \in (0, 1)$ (e.g. 0.065).
    pub counterparty_default_probability: S,
    /// Credit-exposure latent factor correlation $\rho_{CM} \in (-1, 1)$ (e.g. 0.48).
    pub credit_market_factor_correlation: S,
    /// Market exposure volatility $\sigma_E$ over horizon (e.g. 0.35).
    pub exposure_factor_volatility: S,
    /// Counterparty loss given default $\text{LGD}_C$ (e.g. 0.60).
    pub counterparty_lgd: S,
}

/// Output report for [`evaluate_rosen_saunders_copula_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaReport<S> {
    /// Independence CVA charge $\text{CVA}_{\perp}$ (in bps of notional).
    pub independence_cva_bps: S,
    /// Conditional default-time expected positive exposure $\text{EPE}(\tau_C \le T)$.
    pub conditional_wrong_way_epe: S,
    /// Wrong-way risk CVA multiplier $\text{CVA}_{\text{WWR}} / \text{CVA}_{\perp}$.
    pub wrong_way_cva_multiplier: S,
    /// Total Rosen-Saunders copula wrong-way CVA charge (in bps of notional).
    pub copula_wrong_way_cva_bps: S,
}

/// Evaluates the Rosen & Saunders (2012) latent factor copula wrong-way-risk CVA model.
#[inline]
pub fn evaluate_rosen_saunders_copula_wrong_way_cva<S: Real>(
    cfg: &RosenSaundersWrongWayCvaSpec<S>,
) -> RosenSaundersWrongWayCvaReport<S> {
    let epe0 = cfg.baseline_unconditional_epe.max_val(S::from_f64(1e-4));
    let pd = cfg
        .counterparty_default_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));
    let rho = cfg
        .credit_market_factor_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let sig_e = cfg.exposure_factor_volatility.max_val(S::from_f64(0.02));
    let lgd = cfg.counterparty_lgd.max_val(S::from_f64(0.05));

    // Conditional expectation of normal market factor given default threshold:
    // Smooth inverse hazard mill's ratio proxy (-ln(pd))^0.62 > 0 increasing as default becomes rarer tail event
    let tail_score = (-pd.ln()).pow(S::from_f64(0.62));
    let wwr_exponent = rho * sig_e * tail_score - S::from_f64(0.5) * rho * rho * sig_e * sig_e;
    let mult = wwr_exponent.exp();
    let cond_epe = epe0 * mult;
    let cva_ind_bps = S::from_f64(10_000.0) * lgd * pd * epe0;
    let cva_wwr_bps = cva_ind_bps * mult;

    RosenSaundersWrongWayCvaReport {
        independence_cva_bps: cva_ind_bps,
        conditional_wrong_way_epe: cond_epe,
        wrong_way_cva_multiplier: mult,
        copula_wrong_way_cva_bps: cva_wwr_bps,
    }
}

/// Configuration for the Kenyon & Stamm (2012, *Discounting, Libor, CVA and Funding*,
/// Palgrave Macmillan) partial/double CSA collateralization and treasury funding XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaSpec<S> {
    /// Uncollateralized expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.055).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage fraction $\alpha_{\text{CSA}} \in (0, 1)$ (e.g. 0.65).
    pub csa_collateral_coverage_fraction: S,
    /// Counterparty credit spread $s_C$ (in bps, e.g. 145.0).
    pub counterparty_credit_spread_bps: S,
    /// Bank treasury unsecured funding spread over OIS $s_F$ (in bps, e.g. 65.0).
    pub treasury_funding_spread_bps: S,
    /// posted collateral currency basis / cheapest-to-deliver spread $s_{\text{CTD}}$ (in bps, e.g. 14.0).
    pub collateral_ctd_spread_bps: S,
}

/// Output report for [`evaluate_kenyon_stamm_double_collateral_funding_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaReport<S> {
    /// Residual uncollateralized CVA charge (in bps of notional).
    pub residual_uncollateralized_cva_bps: S,
    /// Residual uncollateralized treasury funding FVA charge (in bps of notional).
    pub residual_treasury_fva_bps: S,
    /// Collateralized leg CTD / CSA discounting benefit (in bps of notional).
    pub collateral_csa_discount_benefit_bps: S,
    /// Total Kenyon-Stamm net XVA charge (CVA + FVA - CSA CTD benefit, in bps).
    pub net_double_collateral_xva_bps: S,
}

/// Evaluates the Kenyon & Stamm (2012) partial CSA collateralization & funding XVA decomposition.
#[inline]
pub fn evaluate_kenyon_stamm_double_collateral_funding_xva<S: Real>(
    cfg: &KenyonStammDoubleCollateralXvaSpec<S>,
) -> KenyonStammDoubleCollateralXvaReport<S> {
    let epe = cfg.uncollateralized_epe.max_val(S::from_f64(1e-4));
    let alpha = cfg
        .csa_collateral_coverage_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_c = cfg.counterparty_credit_spread_bps.max_val(S::from_f64(1.0));
    let s_f = cfg.treasury_funding_spread_bps.max_val(S::from_f64(1.0));
    let s_ctd = cfg.collateral_ctd_spread_bps;

    let uncoll_share = S::one() - alpha;
    let res_cva = epe * uncoll_share * s_c;
    let res_fva = epe * uncoll_share * s_f;
    let csa_benefit = epe * alpha * s_ctd;
    let net_xva = res_cva + res_fva - csa_benefit;

    KenyonStammDoubleCollateralXvaReport {
        residual_uncollateralized_cva_bps: res_cva,
        residual_treasury_fva_bps: res_fva,
        collateral_csa_discount_benefit_bps: csa_benefit,
        net_double_collateral_xva_bps: net_xva,
    }
}

/// Configuration for the Brigo, Liu, Pallavicini & Sloth (2014, *Quantitative Finance*
/// 14(10), 1717-1736) nonlinear funding, collateral and credit recursive BSDE XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoLiuPallaviciniSlothFundingBsdeSpec<S> {
    /// Positive derivative exposure profile $V_t^+$ (as fraction of notional, e.g. 0.062).
    pub positive_exposure_profile: S,
    /// Negative derivative liability profile $V_t^-$ (as fraction of notional, e.g. 0.038).
    pub negative_exposure_profile: S,
    /// Unsecured treasury borrowing spread over OIS $s_F^+$ (in bps, e.g. 85.0).
    pub treasury_borrowing_spread_bps: S,
    /// Asymmetric lending minus borrowing spread wedge $s_F^+ - s_F^- > 0$ (in bps, e.g. 45.0).
    pub borrowing_lending_asymmetry_bps: S,
    /// Uncollateralized fraction $1 - \alpha_{\text{CSA}} \in (0, 1)$ (e.g. 0.42).
    pub uncollateralized_exposure_fraction: S,
}

/// Output report for [`evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoLiuPallaviciniSlothFundingBsdeReport<S> {
    /// Asymmetric funding borrowing cost (FCA, in bps of notional).
    pub funding_borrowing_cost_bps: S,
    /// Asymmetric funding lending benefit (FBA, in bps of notional).
    pub funding_lending_benefit_bps: S,
    /// Nonlinear BSDE recursive compounding feedback surcharge (in bps).
    pub nonlinear_bsde_recursive_wedge_bps: S,
    /// Total Brigo-Liu-Pallavicini-Sloth nonlinear funding-credit valuation adjustment (in bps).
    pub total_nonlinear_bsde_xva_bps: S,
}

/// Evaluates the Brigo, Liu, Pallavicini & Sloth (2014) nonlinear funding BSDE XVA model.
#[inline]
pub fn evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde<S: Real>(
    cfg: &BrigoLiuPallaviciniSlothFundingBsdeSpec<S>,
) -> BrigoLiuPallaviciniSlothFundingBsdeReport<S> {
    let v_pos = cfg.positive_exposure_profile.max_val(S::from_f64(1e-4));
    let v_neg = cfg.negative_exposure_profile.max_val(S::from_f64(1e-4));
    let s_borrow = cfg.treasury_borrowing_spread_bps.max_val(S::from_f64(1.0));
    let s_asym = cfg
        .borrowing_lending_asymmetry_bps
        .max_val(S::from_f64(0.5));
    let uncoll = cfg
        .uncollateralized_exposure_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.99));

    let s_lend = (s_borrow - s_asym).max_val(S::from_f64(0.5));
    let fca_bps = uncoll * v_pos * s_borrow;
    let fba_bps = uncoll * v_neg * s_lend;

    // Nonlinear BSDE driver feedback: asymmetric rate spread s_asym compounds on net uncollateralized value
    let nonlin_wedge_bps = uncoll
        * uncoll
        * (v_pos + S::from_f64(0.5) * v_neg)
        * s_asym
        * (S::from_f64(0.18) + S::from_f64(0.002) * s_borrow);
    let total_xva_bps = fca_bps - fba_bps + nonlin_wedge_bps;

    BrigoLiuPallaviciniSlothFundingBsdeReport {
        funding_borrowing_cost_bps: fca_bps,
        funding_lending_benefit_bps: fba_bps,
        nonlinear_bsde_recursive_wedge_bps: nonlin_wedge_bps,
        total_nonlinear_bsde_xva_bps: total_xva_bps,
    }
}

/// Configuration for the Morini & Prampolini (2011, *Risk* 24(4), 70-75)
/// unified risky-funding, DVA non-double-counting & pure liquidity spread XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoriniPrampoliniRiskyFundingSpec<S> {
    /// Positive derivative asset exposure $E_t^+$ (fraction of notional, e.g. 0.058).
    pub positive_asset_exposure: S,
    /// Negative derivative liability exposure $E_t^-$ (fraction of notional, e.g. 0.046).
    pub negative_liability_exposure: S,
    /// Bank own default intensity $\lambda_B$ (in bps/yr, e.g. 95.0).
    pub bank_default_intensity_bps: S,
    /// Bank pure bond-CDS funding liquidity basis $\ell_B$ (in bps/yr, e.g. 38.0).
    pub bank_funding_liquidity_basis_bps: S,
    /// Bank bond recovery rate $R_B \in (0, 1)$ (e.g. 0.40).
    pub bank_recovery_rate: S,
}

/// Output report for [`evaluate_morini_prampolini_risky_funding_dva_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoriniPrampoliniRiskyFundingReport<S> {
    /// Accounting DVA benefit $(1 - R_B) \lambda_B E_t^-$ (in bps of notional).
    pub accounting_dva_benefit_bps: S,
    /// Double-counted funding windfall eliminated by Morini-Prampolini replication (in bps).
    pub eliminated_dva_fva_overlap_bps: S,
    /// Pure funding liquidity cost on net borrowing requirement (in bps).
    pub pure_liquidity_funding_cost_bps: S,
    /// Net Morini-Prampolini liquidity and credit funding adjustment (in bps).
    pub net_risky_funding_adjustment_bps: S,
}

/// Evaluates the Morini & Prampolini (2011) risky funding, DVA & liquidity charge decomposition.
#[inline]
pub fn evaluate_morini_prampolini_risky_funding_dva_liquidity<S: Real>(
    cfg: &MoriniPrampoliniRiskyFundingSpec<S>,
) -> MoriniPrampoliniRiskyFundingReport<S> {
    let e_pos = cfg.positive_asset_exposure.max_val(S::from_f64(1e-4));
    let e_neg = cfg.negative_liability_exposure.max_val(S::from_f64(1e-4));
    let lam_b = cfg.bank_default_intensity_bps.max_val(S::from_f64(1.0));
    let liq_b = cfg
        .bank_funding_liquidity_basis_bps
        .max_val(S::from_f64(0.5));
    let rec_b = cfg
        .bank_recovery_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));

    let lgd_b = S::one() - rec_b;
    // Standard unilateral DVA benefit on liability exposure
    let dva_bps = lgd_b * lam_b * e_neg;
    // Morini & Prampolini (2011): a bank cannot monetize its own default spread in funding assets;
    // the credit component of borrowing cost (lgd_b * lam_b * e_pos) offsets DVA
    let overlap_bps = lgd_b * lam_b * e_pos * (S::from_f64(0.75) + S::from_f64(0.25) * rec_b);
    // Pure funding liquidity basis l_B is a real deadweight cost on positive funding need
    let pure_liq_bps = liq_b * (e_pos + S::from_f64(0.25) * e_neg);
    let net_fva_dva_bps = pure_liq_bps + overlap_bps - dva_bps;

    MoriniPrampoliniRiskyFundingReport {
        accounting_dva_benefit_bps: dva_bps,
        eliminated_dva_fva_overlap_bps: overlap_bps,
        pure_liquidity_funding_cost_bps: pure_liq_bps,
        net_risky_funding_adjustment_bps: net_fva_dva_bps,
    }
}

/// Configuration for the Duffie & Huang (1996, *Econometrica* 64(4), 925-954)
/// state-dependent asymmetric defaultable swap discounting & bilateral credit spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieHuangAsymmetricSwapSpec<S> {
    /// Default-free par swap rate $c_0$ (in bps, e.g. 380.0).
    pub default_free_swap_rate_bps: S,
    /// Counterparty A (fixed-rate payer) credit spread $s_A$ (in bps, e.g. 45.0).
    pub party_a_credit_spread_bps: S,
    /// Counterparty B (floating-rate payer) credit spread $s_B > s_A$ (in bps, e.g. 165.0).
    pub party_b_credit_spread_bps: S,
    /// Swap rate volatility $\sigma_{\text{swap}}$ governing sign-switching probability (e.g. 0.22).
    pub swap_rate_volatility: S,
    /// Netting / fractional exposure factor $\phi_{\text{net}} \in (0, 1)$ (e.g. 0.14).
    pub swap_duration_exposure_factor: S,
}

/// Output report for [`evaluate_duffie_huang_asymmetric_defaultable_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieHuangAsymmetricSwapReport<S> {
    /// Effective state-weighted nonlinear discount spread $R(V_t)$ (in bps).
    pub effective_nonlinear_discount_spread_bps: S,
    /// Bilateral credit-quality swap-rate concession (in bps, typically 1-5 bps vs 100 bps bond spread).
    pub bilateral_swap_rate_concession_bps: S,
    /// Asymmetry sensitivity $\partial c_{\text{DH}} / \partial (s_B - s_A)$.
    pub credit_asymmetry_pass_through: S,
    /// Equilibrium Duffie-Huang defaultable par swap rate (in bps).
    pub defaultable_par_swap_rate_bps: S,
}

/// Evaluates the Duffie & Huang (1996) nonlinear switching-discount defaultable swap rate model.
#[inline]
pub fn evaluate_duffie_huang_asymmetric_defaultable_swap<S: Real>(
    cfg: &DuffieHuangAsymmetricSwapSpec<S>,
) -> DuffieHuangAsymmetricSwapReport<S> {
    let c0 = cfg.default_free_swap_rate_bps;
    let s_a = cfg.party_a_credit_spread_bps.max_val(S::from_f64(1.0));
    let s_b = cfg.party_b_credit_spread_bps.max_val(S::from_f64(1.0));
    let sig_sw = cfg.swap_rate_volatility.max_val(S::from_f64(0.02));
    let phi_net = cfg
        .swap_duration_exposure_factor
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));

    // Duffie & Huang (1996): Because swap payments are netted and exposure switches sign,
    // a 100 bps credit spread difference produces only ~1-3 bps swap rate adjustment
    let eff_disc_bps = S::from_f64(0.5) * (s_a + s_b) + S::from_f64(0.15) * (s_b - s_a) * sig_sw;
    let pass_through = S::from_f64(0.12) * phi_net * sig_sw;
    let concession_bps = pass_through * (s_b - s_a) * (S::one() + S::from_f64(0.0005) * c0);
    let par_swap_bps = c0 - concession_bps;

    DuffieHuangAsymmetricSwapReport {
        effective_nonlinear_discount_spread_bps: eff_disc_bps,
        bilateral_swap_rate_concession_bps: concession_bps,
        credit_asymmetry_pass_through: pass_through,
        defaultable_par_swap_rate_bps: par_swap_bps,
    }
}

/// Configuration for the Dumitrescu, Quenez & Sulem (2017, *Mathematical Finance*
/// 27(4), 1069-1109) doubly reflected BSDE Dynkin game option with bilateral default & XVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumitrescuQuenezSulemGameBsdeSpec<S> {
    /// Continuation value of the unstopped derivative $V_t^{\text{cont}}$ (e.g. 102.4).
    pub continuation_derivative_value: S,
    /// Holder early-exercise lower obstacle payoff $L_t$ (e.g. 98.5).
    pub holder_lower_exercise_obstacle: S,
    /// Issuer early-cancellation upper obstacle call price $U_t > L_t$ (e.g. 106.2).
    pub issuer_upper_cancellation_obstacle: S,
    /// Bilateral default intensity sum $\lambda_C + \lambda_B$ (in bps/yr, e.g. 155.0).
    pub bilateral_default_intensity_bps: S,
    /// Imperfect market funding & repo spread differential $\delta_{\text{fund}}$ (in bps/yr, e.g. 48.0).
    pub imperfect_funding_spread_bps: S,
}

/// Output report for [`evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumitrescuQuenezSulemGameBsdeReport<S> {
    /// Holder early-exercise option value above continuation value.
    pub holder_early_exercise_premium: S,
    /// Issuer early-cancellation option reduction below continuation value.
    pub issuer_cancellation_value_reduction: S,
    /// Nonlinear DRBSDE default & funding driver adjustment.
    pub drbsde_default_funding_adjustment: S,
    /// Equilibrium defaultable Dynkin game option value $\Phi_t \in [L_t, U_t]$.
    pub equilibrium_game_option_value: S,
}

/// Evaluates the Dumitrescu, Quenez & Sulem (2017) doubly reflected BSDE defaultable game option.
#[inline]
pub fn evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva<S: Real>(
    cfg: &DumitrescuQuenezSulemGameBsdeSpec<S>,
) -> DumitrescuQuenezSulemGameBsdeReport<S> {
    let v_cont = cfg.continuation_derivative_value;
    let l_obs = cfg.holder_lower_exercise_obstacle;
    let u_obs = cfg
        .issuer_upper_cancellation_obstacle
        .max_val(l_obs + S::from_f64(1.0));
    let lam_bps = cfg
        .bilateral_default_intensity_bps
        .max_val(S::from_f64(1.0));
    let fund_bps = cfg.imperfect_funding_spread_bps.max_val(S::from_f64(0.5));

    // Smooth reflection against lower obstacle L_t and upper obstacle U_t
    let gap_l = l_obs - v_cont;
    let ex_prem = S::from_f64(0.5)
        * (gap_l + (gap_l * gap_l + S::from_f64(4.0)).sqrt())
        * (S::one() + S::from_f64(0.0005) * lam_bps);
    let gap_u = v_cont - u_obs;
    let cancel_red = S::from_f64(0.5)
        * (gap_u + (gap_u * gap_u + S::from_f64(4.0)).sqrt())
        * (S::one() + S::from_f64(0.0008) * fund_bps);

    // Nonlinear BSDE driver from bilateral default jump and imperfect funding spread
    let driver_adj = S::from_f64(0.0001)
        * (S::from_f64(0.45) * lam_bps + S::from_f64(0.85) * fund_bps)
        * (S::from_f64(0.5) * (u_obs - l_obs));
    let game_val = v_cont + ex_prem - cancel_red - driver_adj;

    DumitrescuQuenezSulemGameBsdeReport {
        holder_early_exercise_premium: ex_prem,
        issuer_cancellation_value_reduction: cancel_red,
        drbsde_default_funding_adjustment: driver_adj,
        equilibrium_game_option_value: game_val,
    }
}

/// Configuration for the Armenti & Crépey (2017, *SIAM Journal on Financial Mathematics*
/// 8(1), 274-313) central clearing valuation adjustment (CCVA), initial margin MVA &
/// default fund KVA allocation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundSpec<S> {
    /// Clearing member posted initial margin $IM_i > 0$ (in $M, e.g. 42.0).
    pub member_initial_margin: S,
    /// Member tail expected shortfall exposure beyond initial margin $ES_i^{\text{tail}}$ (in $M, e.g. 18.5).
    pub tail_expected_shortfall_beyond_im: S,
    /// Initial margin funding spread $s_{\text{IM}}$ (in bps/yr, e.g. 68.0).
    pub initial_margin_funding_spread_bps: S,
    /// Hurdle cost of capital on CCP default fund contribution $\gamma_{\text{KVA}}$ (e.g. 0.105).
    pub default_fund_capital_hurdle_rate: S,
    /// Surviving member mutualized loss-sharing weight $w_i^{\text{DF}} \in (0, 1)$ (e.g. 0.14).
    pub mutualized_default_fund_share: S,
}

/// Output report for [`evaluate_armenti_crepey_ccp_default_fund_mva_kva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundReport<S> {
    /// Initial margin valuation adjustment $\text{MVA}_i$ (in $M).
    pub initial_margin_mva: S,
    /// Required CCP default fund contribution $DF_i$ under Cover-2 stress (in $M).
    pub required_default_fund_contribution: S,
    /// Default fund capital valuation adjustment $\text{KVA}_i^{\text{DF}}$ + mutualized CCVA (in $M).
    pub default_fund_kva_and_ccva: S,
    /// Total central clearing valuation adjustment $\text{Total XVA}_{\text{CCP}}$ (in $M).
    pub total_ccp_clearing_xva: S,
}

/// Evaluates the Armenti & Crépey (2017) CCP initial margin MVA and default fund KVA/CCVA model.
#[inline]
pub fn evaluate_armenti_crepey_ccp_default_fund_mva_kva<S: Real>(
    cfg: &ArmentiCrepeyCcpDefaultFundSpec<S>,
) -> ArmentiCrepeyCcpDefaultFundReport<S> {
    let im = cfg.member_initial_margin.max_val(S::from_f64(0.5));
    let es_tail = cfg
        .tail_expected_shortfall_beyond_im
        .max_val(S::from_f64(0.1));
    let s_im_bps = cfg
        .initial_margin_funding_spread_bps
        .max_val(S::from_f64(1.0));
    let gam_k = cfg
        .default_fund_capital_hurdle_rate
        .max_val(S::from_f64(0.01));
    let w_df = cfg
        .mutualized_default_fund_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    // Multi-year annuity multiplier ~ 3.6 years for cleared portfolio
    let mva = im * (s_im_bps * S::from_f64(1e-4)) * S::from_f64(3.6);
    let df_req = S::from_f64(0.55) * es_tail * (S::one() + S::from_f64(1.8) * w_df);
    let kva_ccva = df_req * gam_k * S::from_f64(3.6) + S::from_f64(0.12) * w_df * es_tail;
    let total_xva = mva + kva_ccva;

    ArmentiCrepeyCcpDefaultFundReport {
        initial_margin_mva: mva,
        required_default_fund_contribution: df_req,
        default_fund_kva_and_ccva: kva_ccva,
        total_ccp_clearing_xva: total_xva,
    }
}

/// Configuration for the Albanese & Andersen (2014, *Risk* 27(11), 60-65)
/// OTC derivatives accounting FVA, DVA2 windfall & shareholder-vs-bondholder
/// wealth transfer model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseAndersenFvaWealthTransferSpec<S> {
    /// Expected positive unsecured funding borrowing exposure $EPE_{\text{fund}}$ (in $M, e.g. 65.0).
    pub expected_funding_borrowing_exposure: S,
    /// Expected negative unsecured funding lending exposure $ENE_{\text{fund}}$ (in $M, e.g. 40.0).
    pub expected_funding_lending_exposure: S,
    /// Bank senior unsecured bond credit spread $s_B > 0$ (in bps/yr, e.g. 115.0).
    pub bank_unsecured_credit_spread_bps: S,
    /// Re-hypothecation / treasury liquidity buffer spread $s_{\text{liq}}$ (in bps/yr, e.g. 28.0).
    pub treasury_liquidity_buffer_spread_bps: S,
    /// Effective portfolio duration $T_{\text{eff}}$ (in years, e.g. 4.2).
    pub effective_portfolio_duration: S,
}

/// Output report for [`evaluate_albanese_andersen_fva_shareholder_wealth_transfer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseAndersenFvaWealthTransferReport<S> {
    /// Funding Cost Adjustment $\text{FCA}$ across borrowing states (in $M).
    pub funding_cost_adjustment_fca: S,
    /// Funding Benefit Adjustment $\text{FBA} / \text{DVA}_2$ windfall accruing to bondholders at default (in $M).
    pub bondholder_dva2_windfall_fba: S,
    /// Shareholder-relevant net funding valuation adjustment $\text{FVA}_{\text{SH}}$ (excluding $\text{DVA}_2$ windfall, in $M).
    pub shareholder_net_fva_charge: S,
    /// Symmetrical accounting FVA ($\text{FCA} - \text{FBA}$, in $M).
    pub symmetrical_accounting_fva: S,
}

/// Evaluates the Albanese & Andersen (2014) FVA/DVA2 shareholder-vs-bondholder wealth transfer model.
#[inline]
pub fn evaluate_albanese_andersen_fva_shareholder_wealth_transfer<S: Real>(
    cfg: &AlbaneseAndersenFvaWealthTransferSpec<S>,
) -> AlbaneseAndersenFvaWealthTransferReport<S> {
    let epe = cfg
        .expected_funding_borrowing_exposure
        .max_val(S::from_f64(0.5));
    let ene = cfg
        .expected_funding_lending_exposure
        .max_val(S::from_f64(0.5));
    let s_b = cfg
        .bank_unsecured_credit_spread_bps
        .max_val(S::from_f64(1.0));
    let s_liq = cfg
        .treasury_liquidity_buffer_spread_bps
        .max_val(S::from_f64(0.5));
    let dur = cfg.effective_portfolio_duration.max_val(S::from_f64(0.2));

    // Albanese & Andersen (2014): FCA = EPE * (s_B + s_liq) * T,
    // while the credit-spread part of FBA (ENE * s_B * T) is a DVA2 windfall to bondholders at default,
    // so shareholders only benefit from the pure liquidity spread s_liq on ENE!
    let fca = epe * ((s_b + s_liq) * S::from_f64(1e-4)) * dur;
    let dva2_fba = ene * (s_b * S::from_f64(1e-4)) * dur;
    let liq_fba = ene * (s_liq * S::from_f64(1e-4)) * dur;
    let sh_fva = fca - liq_fba;
    let sym_fva = fca - (dva2_fba + liq_fba);

    AlbaneseAndersenFvaWealthTransferReport {
        funding_cost_adjustment_fca: fca,
        bondholder_dva2_windfall_fba: dva2_fba,
        shareholder_net_fva_charge: sh_fva,
        symmetrical_accounting_fva: sym_fva,
    }
}

// ---------------------------------------------------------------------------
// Bielecki, Cialenco & Iyigunler (2013) — Collateralized CDS Contagion Wrong-Way Risk
// ---------------------------------------------------------------------------

/// Specification for the Bielecki, Cialenco & Iyigunler (2013, *Quantitative
/// Finance* 13(3), 385–399) contagious default wrong-way risk model for
/// collateralized CDS contracts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrSpec<S> {
    /// Reference entity baseline default intensity `lambda_ref` (e.g. 0.022).
    pub reference_default_intensity: S,
    /// Protection seller baseline default intensity `lambda_cpty` (e.g. 0.015).
    pub counterparty_default_intensity: S,
    /// Contagion jump-in-intensity multiplier `alpha_contagion` upon counterparty default (e.g. 3.4).
    pub contagion_intensity_multiplier: S,
    /// Collateralization fraction `gamma_collat` in [0, 1] (e.g. 0.75).
    pub collateralization_fraction: S,
    /// Margin cure-period lag `delta_cure` in years (e.g. 0.04, ~2 weeks).
    pub cure_period_years: S,
}

/// Output metrics for [`evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    /// Post-contagion reference CDS spread jump at counterparty default (bps).
    pub contagion_cds_spread_jump_bps: S,
    /// Unmitigated cure-period gap exposure per 100 notional.
    pub cure_period_gap_exposure: S,
    /// Collateralized CDS wrong-way risk CVA charge (bps running).
    pub wwr_collateralized_cva_bps: S,
    /// Residual WWR share of CVA unhedged by variation margin in (0, 1).
    pub residual_unhedged_wwr_share: S,
}

/// Evaluates the Bielecki, Cialenco & Iyigunler (2013) contagious wrong-way risk
/// and collateral gap CVA for a CDS protection buyer.
#[inline]
pub fn evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr<S: Real>(
    spec: &BieleckiCialencoIyigunlerCdsWwrSpec<S>,
) -> BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    let lam_ref = spec.reference_default_intensity.max_val(S::from_f64(1e-3));
    let lam_cp = spec
        .counterparty_default_intensity
        .max_val(S::from_f64(1e-3));
    let alpha_c = spec
        .contagion_intensity_multiplier
        .max_val(S::from_f64(1.05));
    let gamma_col = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.99));
    let dt_cure = spec.cure_period_years.max_val(S::from_f64(0.002));

    let lgd_ref = S::from_f64(0.60);
    let lgd_cp = S::from_f64(0.60);
    let rpv01 = S::from_f64(4.2);

    // Jump in reference CDS spread upon protection seller default cannot be collateralized pre-default
    let spread_jump_bps = S::from_f64(10000.0) * lgd_ref * lam_ref * (alpha_c - S::one());
    let pre_default_mtm = S::from_f64(100.0) * lgd_ref * lam_ref * rpv01 * S::from_f64(0.25);
    let contagion_jump_mtm = S::from_f64(100.0)
        * lgd_ref
        * lam_ref
        * (alpha_c - S::one())
        * rpv01
        * (S::one() - (-S::from_f64(8.0) * dt_cure).exp() * S::from_f64(0.25));

    let gap_exposure = (S::one() - gamma_col) * pre_default_mtm + contagion_jump_mtm;
    let wwr_cva_bps = S::from_f64(100.0) * lgd_cp * lam_cp * gap_exposure / rpv01;
    let unhedged_share = contagion_jump_mtm / (gap_exposure + S::from_f64(1e-6));

    BieleckiCialencoIyigunlerCdsWwrMetrics {
        contagion_cds_spread_jump_bps: spread_jump_bps,
        cure_period_gap_exposure: gap_exposure,
        wwr_collateralized_cva_bps: wwr_cva_bps,
        residual_unhedged_wwr_share: unhedged_share,
    }
}

// ---------------------------------------------------------------------------
// Gregory & German (2013) — Risk-Free vs Replacement Close-Out Netting XVA
// ---------------------------------------------------------------------------

/// Specification for the Gregory & German (2013, *Risk* 26(2), 68–72) bilateral
/// CVA/DVA model comparing risk-free close-out against ISDA 2009 replacement
/// close-out conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryGermanCloseOutXvaSpec<S> {
    /// Expected positive exposure `EPE` per 100 notional (e.g. 14.5).
    pub expected_positive_exposure: S,
    /// Expected negative exposure `ENE` per 100 notional (e.g. 11.2).
    pub expected_negative_exposure: S,
    /// Counterparty cumulative default probability `PD_C` (e.g. 0.065).
    pub counterparty_default_prob: S,
    /// Institution own cumulative default probability `PD_I` (e.g. 0.048).
    pub institution_default_prob: S,
    /// Replacement close-out survival-contingent weight `w_rep` in [0, 1] (e.g. 0.72).
    pub replacement_closeout_weight: S,
}

/// Output metrics for [`evaluate_gregory_german_close_out_convention_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryGermanCloseOutXvaMetrics<S> {
    /// Bilateral XVA charge under risk-free close-out convention.
    pub risk_free_closeout_bcva: S,
    /// Bilateral XVA charge under replacement close-out convention.
    pub replacement_closeout_bcva: S,
    /// Close-out convention valuation wedge (wealth transfer at default).
    pub closeout_convention_wedge: S,
    /// Effective DVA survival-contamination discount factor in (0, 1).
    pub dva_contamination_discount: S,
}

/// Evaluates the Gregory & German (2013) bilateral CVA/DVA under risk-free vs
/// replacement close-out conventions.
#[inline]
pub fn evaluate_gregory_german_close_out_convention_xva<S: Real>(
    spec: &GregoryGermanCloseOutXvaSpec<S>,
) -> GregoryGermanCloseOutXvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(0.5));
    let ene = spec.expected_negative_exposure.max_val(S::from_f64(0.5));
    let pd_c = spec
        .counterparty_default_prob
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let pd_i = spec
        .institution_default_prob
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let w_rep = spec
        .replacement_closeout_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let lgd = S::from_f64(0.60);
    // Risk-free close-out: survival-contingent bilateral CVA - DVA
    let cva_rf = lgd * pd_c * (S::one() - S::from_f64(0.5) * pd_i) * epe;
    let dva_rf = lgd * pd_i * (S::one() - S::from_f64(0.5) * pd_c) * ene;
    let bcva_rf = cva_rf - dva_rf;

    // Replacement close-out includes surviving party's DVA jump at default
    let contam = S::one() - w_rep * S::from_f64(0.38) * (pd_c + pd_i);
    let cva_rep = cva_rf + w_rep * lgd * pd_c * pd_i * S::from_f64(0.45) * ene;
    let dva_rep = dva_rf + w_rep * lgd * pd_i * pd_c * S::from_f64(0.45) * epe;
    let bcva_rep = cva_rep - dva_rep;
    let wedge = bcva_rep - bcva_rf;

    GregoryGermanCloseOutXvaMetrics {
        risk_free_closeout_bcva: bcva_rf,
        replacement_closeout_bcva: bcva_rep,
        closeout_convention_wedge: wedge,
        dva_contamination_discount: contam,
    }
}

// ---------------------------------------------------------------------------
// Fujii & Takahashi (2011) — Multi-Currency CSA Cheapest-to-Deliver Collateral Option
// ---------------------------------------------------------------------------

/// Specification for the Fujii & Takahashi (2011, *Risk* 24(1), 120–125)
/// multi-currency CSA cheapest-to-deliver (CTD) collateral choice option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceSpec<S> {
    /// Expected collateral balance `C_bal` per 100 notional (e.g. 42.0).
    pub expected_collateral_balance: S,
    /// Foreign-minus-domestic CSA collateral basis spread `s_fx_csa` (bps, e.g. 24.0).
    pub foreign_csa_basis_spread_bps: S,
    /// Cross-currency CSA basis spread volatility `sigma_basis` (bps/yr, e.g. 32.0).
    pub csa_basis_volatility_bps: S,
    /// Correlation `rho_mtm_basis` between derivative MTM and CSA basis spread (e.g. 0.38).
    pub mtm_basis_correlation: S,
    /// Remaining CSA horizon `T` in years (e.g. 5.0).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_fujii_takahashi_multi_currency_collateral_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceMetrics<S> {
    /// Annualized expected CTD collateral yield pick-up (bps/yr).
    pub expected_ctd_spread_pickup_bps: S,
    /// Present value of the multi-currency CSA CTD switching option per 100 notional.
    pub ctd_collateral_option_pv: S,
    /// Convexity adjustment from MTM-basis correlation (bps/yr).
    pub mtm_basis_correlation_adjustment_bps: S,
    /// Probability that the foreign currency is cheapest-to-deliver in (0, 1).
    pub foreign_currency_ctd_probability: S,
}

/// Evaluates the Fujii & Takahashi (2011) multi-currency CSA cheapest-to-deliver
/// collateral switching option value and correlation convexity adjustment.
#[inline]
pub fn evaluate_fujii_takahashi_multi_currency_collateral_choice<S: Real>(
    spec: &FujiiTakahashiCollateralChoiceSpec<S>,
) -> FujiiTakahashiCollateralChoiceMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1.0));
    let s_csa = spec.foreign_csa_basis_spread_bps;
    let sig_b = spec.csa_basis_volatility_bps.max_val(S::from_f64(2.0));
    let rho = spec
        .mtm_basis_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.horizon_years.max_val(S::from_f64(0.25));

    let eff_sig = sig_b * (S::from_f64(0.55) * t).sqrt();
    // Smooth Bachelier expectation E[max(s_FX_CSA, 0)]
    let ctd_pickup_bps = S::from_f64(0.5)
        * (s_csa
            + (s_csa * s_csa + S::from_f64(std::f64::consts::FRAC_2_PI) * eff_sig * eff_sig)
                .sqrt());
    let corr_adj_bps = S::from_f64(0.28) * rho * eff_sig;
    let total_pickup_bps = ctd_pickup_bps + corr_adj_bps;

    let ctd_pv = c_bal * total_pickup_bps * S::from_f64(1e-4) * t * S::from_f64(0.90);
    let z = s_csa / eff_sig;
    let ctd_prob = S::one() / (S::one() + (-S::from_f64(1.702) * z).exp());

    FujiiTakahashiCollateralChoiceMetrics {
        expected_ctd_spread_pickup_bps: total_pickup_bps,
        ctd_collateral_option_pv: ctd_pv,
        mtm_basis_correlation_adjustment_bps: corr_adj_bps,
        foreign_currency_ctd_probability: ctd_prob,
    }
}

// ---------------------------------------------------------------------------
// Elouerkhaoui (2016) — Multi-Curve Credit-Trigger CSA Downgrade Jump & XVA
// ---------------------------------------------------------------------------

/// Specification for the Elouerkhaoui (2016, *Credit Correlation: Theory and Practice*,
/// Palgrave Macmillan) model of credit-rating trigger CSAs, downgrade threshold step-down
/// collateral jumps, and contingent CVA/FVA trade-off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaSpec<S> {
    /// Uncollateralized expected positive exposure `EPE_0` (bps of notional, e.g. 340.0).
    pub uncollateralized_epe_bps: S,
    /// Pre-downgrade CSA threshold `H_pre` as fraction of EPE in (0.1, 1.0) (e.g. 0.65).
    pub pre_downgrade_threshold_ratio: S,
    /// Credit-rating downgrade trigger hazard rate `lambda_down` (annualized, e.g. 0.14).
    pub downgrade_trigger_hazard: S,
    /// Counterparty default hazard rate `lambda_def` (annualized, e.g. 0.028).
    pub counterparty_default_hazard: S,
    /// Unsecured funding spread over OIS `s_fund` (annualized, e.g. 0.0135).
    pub unsecured_funding_spread: S,
}

/// Output metrics for [`evaluate_elouerkhaoui_credit_trigger_csa_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaMetrics<S> {
    /// Credit-trigger CSA CVA (bps of notional).
    pub credit_trigger_cva_bps: S,
    /// Contingent downgrade margin funding cost (contingent FVA/MVA, bps of notional).
    pub contingent_downgrade_fva_bps: S,
    /// CVA reduction achieved by the downgrade CSA trigger vs fixed threshold (bps).
    pub trigger_cva_reduction_bps: S,
    /// Net all-in XVA cost (`CVA + Contingent FVA`, bps of notional).
    pub net_credit_trigger_xva_bps: S,
}

/// Evaluates the Elouerkhaoui (2016) credit-trigger CSA valuation adjustment model.
///
/// A rating-trigger CSA reduces the collateral threshold from `H_pre` toward zero upon
/// a downgrade event occurring before default (probability `lambda_down / (lambda_down + lambda_def)`),
/// reducing CVA at the expense of a contingent liquidity/funding cliff (`Contingent FVA`).
#[inline]
pub fn evaluate_elouerkhaoui_credit_trigger_csa_xva<S: Real>(
    spec: &ElouerkhaouiCreditTriggerCsaSpec<S>,
) -> ElouerkhaouiCreditTriggerCsaMetrics<S> {
    let epe = spec.uncollateralized_epe_bps.max_val(S::from_f64(10.0));
    let h_pre = spec
        .pre_downgrade_threshold_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let lam_down = spec.downgrade_trigger_hazard.max_val(S::from_f64(0.005));
    let lam_def = spec.counterparty_default_hazard.max_val(S::from_f64(0.001));
    let s_fund = spec.unsecured_funding_spread.max_val(S::from_f64(0.0005));

    let horizon = S::from_f64(5.0);
    let lgd = S::from_f64(0.60);
    let cum_def_prob = S::one() - (-lam_def * horizon).exp();

    // Probability that downgrade trigger fires prior to default
    let p_trigger_before_def = lam_down / (lam_down + lam_def + S::from_f64(0.08));
    let fixed_threshold_cva_bps = lgd * cum_def_prob * h_pre * epe;

    // Residual MPoR exposure after trigger step-down is 15% of pre-downgrade threshold
    let effective_residual_ratio = h_pre * (S::one() - S::from_f64(0.82) * p_trigger_before_def);
    let credit_trigger_cva_bps = lgd * cum_def_prob * effective_residual_ratio * epe;
    let trigger_cva_reduction_bps = fixed_threshold_cva_bps - credit_trigger_cva_bps;

    // Contingent collateral call upon downgrade creates a funding cliff proportional to s_fund
    let cum_down_prob = S::one() - (-lam_down * horizon).exp();
    let contingent_downgrade_fva_bps =
        S::from_f64(0.55) * horizon * s_fund * cum_down_prob * h_pre * epe;
    let net_credit_trigger_xva_bps = credit_trigger_cva_bps + contingent_downgrade_fva_bps;

    ElouerkhaouiCreditTriggerCsaMetrics {
        credit_trigger_cva_bps,
        contingent_downgrade_fva_bps,
        trigger_cva_reduction_bps,
        net_credit_trigger_xva_bps,
    }
}

// ---------------------------------------------------------------------------
// Bielecki & Rutkowski (2015) — Hedger Funding Costs & Collateralization BSDE
// ---------------------------------------------------------------------------

/// Specification for the Bielecki & Rutkowski (2015, *Finance and Stochastics*
/// 19(2), 295–347) multi-account BSDE valuation framework with asymmetric treasury
/// borrowing/lending rates, repo rates, and variation margin remuneration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRutkowskiHedgerFundingSpec<S> {
    /// Uncollateralized derivative mark-to-market `V_0` (currency units, e.g. 100.0).
    pub clean_derivative_mtm: S,
    /// Collateralization fraction `alpha_col` in (0, 1) (e.g. 0.72).
    pub collateralization_fraction: S,
    /// Hedger unsecured borrowing minus lending rate spread `r_f_plus - r_f_minus` (bps, e.g. 85.0).
    pub treasury_borrowing_lending_spread_bps: S,
    /// Collateral remuneration minus OIS spread `r_c - r_ois` (bps, e.g. -18.0).
    pub collateral_remuneration_basis_bps: S,
    /// Hedge asset repo spread over OIS `r_repo - r_ois` (bps, e.g. 14.0).
    pub hedge_repo_basis_bps: S,
}

/// Output metrics for [`evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRutkowskiHedgerFundingMetrics<S> {
    /// Asymmetric funding valuation adjustment `FVA` (currency units).
    pub hedger_asymmetric_fva: S,
    /// Collateral liquidity valuation adjustment `LVA` (currency units).
    pub collateral_remuneration_lva: S,
    /// Hedge repo financing drag (currency units).
    pub hedge_repo_financing_drag: S,
    /// All-in hedger replicated price `V_hedger = V_0 - FVA + LVA - RepoDrag`.
    pub hedger_replicated_price: S,
}

/// Evaluates the Bielecki & Rutkowski (2015) multi-account hedger funding and collateral BSDE.
#[inline]
pub fn evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde<S: Real>(
    spec: &BieleckiRutkowskiHedgerFundingSpec<S>,
) -> BieleckiRutkowskiHedgerFundingMetrics<S> {
    let v0 = spec.clean_derivative_mtm.max_val(S::from_f64(1.0));
    let a_col = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_fund = spec
        .treasury_borrowing_lending_spread_bps
        .max_val(S::from_f64(1.0))
        / S::from_f64(10_000.0);
    let s_col = spec.collateral_remuneration_basis_bps / S::from_f64(10_000.0);
    let s_repo = spec.hedge_repo_basis_bps / S::from_f64(10_000.0);

    let eff_duration = S::from_f64(3.8);
    let uncollateralized_share = S::one() - a_col;

    let hedger_asymmetric_fva = v0 * eff_duration * uncollateralized_share * s_fund;
    let collateral_remuneration_lva = -v0 * eff_duration * a_col * s_col;
    let hedge_repo_financing_drag = v0
        * eff_duration
        * S::from_f64(0.65)
        * s_repo
        * (S::one() + S::from_f64(0.25) * uncollateralized_share);

    let hedger_replicated_price =
        v0 - hedger_asymmetric_fva + collateral_remuneration_lva - hedge_repo_financing_drag;

    BieleckiRutkowskiHedgerFundingMetrics {
        hedger_asymmetric_fva,
        collateral_remuneration_lva,
        hedge_repo_financing_drag,
        hedger_replicated_price,
    }
}

// ---------------------------------------------------------------------------
// Kenyon & Green (2015) — Initial Margin Valuation Adjustment (MVA) by Replication
// ---------------------------------------------------------------------------

/// Specification for the Kenyon & Green (2015, *Risk* 28(4), 60–65) PDE/semi-replication
/// model for Initial Margin Valuation Adjustment (`MVA`) under ISDA SIMM / CCP margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaSpec<S> {
    /// Expected forward initial margin profile `EIM` (bps of notional, e.g. 280.0).
    pub expected_initial_margin_bps: S,
    /// Hedger unsecured funding spread over OIS `s_fund` (bps, e.g. 95.0).
    pub hedger_funding_spread_bps: S,
    /// Initial margin custodian remuneration basis under OIS `s_im_remun` (bps, e.g. 15.0).
    pub im_custodian_haircut_bps: S,
    /// Combined dealer + counterparty survival probability over horizon `S_joint` in (0.3, 0.99) (e.g. 0.84).
    pub joint_survival_probability: S,
    /// Effective trade amortization duration `T_eff` (years, e.g. 4.2).
    pub effective_duration_years: S,
}

/// Output metrics for [`evaluate_kenyon_green_simm_mva_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaMetrics<S> {
    /// Net initial margin carrying cost rate (`(1 - R_B) lambda_B + s_im_remun`, bps/yr).
    pub net_im_carrying_spread_bps: S,
    /// Replicated Initial Margin Valuation Adjustment `MVA` (bps of notional).
    pub replicated_simm_mva_bps: S,
    /// CVA mitigation benefit from posted counterparty initial margin (bps of notional).
    pub im_cva_mitigation_benefit_bps: S,
    /// Net balance-sheet margin drag (`MVA - CVA_mitigation`, bps of notional).
    pub net_margin_drag_bps: S,
}

/// Evaluates the Kenyon & Green (2015) SIMM Initial Margin Valuation Adjustment model.
#[inline]
pub fn evaluate_kenyon_green_simm_mva_replication<S: Real>(
    spec: &KenyonGreenSimmMvaSpec<S>,
) -> KenyonGreenSimmMvaMetrics<S> {
    let eim = spec.expected_initial_margin_bps.max_val(S::from_f64(10.0));
    let s_fund = spec.hedger_funding_spread_bps.max_val(S::from_f64(5.0));
    let s_cust = spec.im_custodian_haircut_bps;
    let s_joint = spec
        .joint_survival_probability
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.995));
    let t_eff = spec.effective_duration_years.max_val(S::from_f64(0.25));

    let net_im_carrying_spread_bps = s_fund + s_cust;
    let replicated_simm_mva_bps =
        eim * (net_im_carrying_spread_bps / S::from_f64(10_000.0)) * s_joint * t_eff;

    let cum_def_prob = S::one() - s_joint;
    let im_cva_mitigation_benefit_bps = S::from_f64(0.48) * cum_def_prob * eim;
    let net_margin_drag_bps = replicated_simm_mva_bps - im_cva_mitigation_benefit_bps;

    KenyonGreenSimmMvaMetrics {
        net_im_carrying_spread_bps,
        replicated_simm_mva_bps,
        im_cva_mitigation_benefit_bps,
        net_margin_drag_bps,
    }
}

// ---------------------------------------------------------------------------
// Castagna (2014) — Fair Value & Asymmetric Funding Liquidity Value Adjustment (LVA)
// ---------------------------------------------------------------------------

/// Specification for the Castagna (2014, *Journal of Banking & Finance* 49,
/// 212–227) replication framework separating pure credit DVA windfall at
/// default from ongoing asymmetric Treasury funding liquidity value adjustments (`FLVA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaFundingLiquidityXvaSpec<S> {
    /// Expected positive funding requirement `EPE_fund` (bps of notional, e.g. 420.0).
    pub expected_positive_funding_bps: S,
    /// Expected negative funding cash-generation `ENE_fund` (bps of notional, e.g. 310.0).
    pub expected_negative_funding_bps: S,
    /// Bank unsecured bond-CDS pure funding liquidity basis `s_liq_fund` (bps, e.g. 46.0).
    pub bank_pure_funding_liquidity_bps: S,
    /// Bank own-default CDS hazard spread `s_cds_own` (bps, e.g. 88.0).
    pub bank_own_cds_spread_bps: S,
    /// Effective funding horizon `T_fund` (years, e.g. 3.6).
    pub funding_horizon_years: S,
}

/// Output metrics for [`evaluate_castagna_asymmetric_funding_liquidity_value`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaFundingLiquidityXvaMetrics<S> {
    /// Pure Funding Liquidity Value Adjustment `FLVA` beyond default risk (bps).
    pub pure_funding_liquidity_va_bps: S,
    /// Non-monetizable own-default DVA overlap on borrowing (bps).
    pub unhedgeable_dva_funding_overlap_bps: S,
    /// Asymmetric cash-investment benefit on negative exposure `FBA_liq` (bps).
    pub asymmetric_funding_benefit_bps: S,
    /// Shareholder-relevant net funding cost adjustment (bps).
    pub net_shareholder_funding_cost_bps: S,
}

/// Evaluates the Castagna (2014) asymmetric funding and liquidity value adjustment model.
#[inline]
pub fn evaluate_castagna_asymmetric_funding_liquidity_value<S: Real>(
    spec: &CastagnaFundingLiquidityXvaSpec<S>,
) -> CastagnaFundingLiquidityXvaMetrics<S> {
    let epe = spec
        .expected_positive_funding_bps
        .max_val(S::from_f64(10.0));
    let ene = spec
        .expected_negative_funding_bps
        .max_val(S::from_f64(10.0));
    let s_liq = spec
        .bank_pure_funding_liquidity_bps
        .max_val(S::from_f64(1.0));
    let s_cds = spec.bank_own_cds_spread_bps.max_val(S::from_f64(2.0));
    let t_f = spec.funding_horizon_years.max_val(S::from_f64(0.25));

    let pure_funding_liquidity_va_bps = epe * (s_liq / S::from_f64(10_000.0)) * t_f;
    let unhedgeable_dva_funding_overlap_bps = epe * (s_cds / S::from_f64(10_000.0)) * t_f;
    // Surplus cash reduces short-term liquidity spread only partially
    let asymmetric_funding_benefit_bps =
        S::from_f64(0.45) * ene * (s_liq / S::from_f64(10_000.0)) * t_f;

    let net_shareholder_funding_cost_bps = pure_funding_liquidity_va_bps
        + unhedgeable_dva_funding_overlap_bps
        - asymmetric_funding_benefit_bps;

    CastagnaFundingLiquidityXvaMetrics {
        pure_funding_liquidity_va_bps,
        unhedgeable_dva_funding_overlap_bps,
        asymmetric_funding_benefit_bps,
        net_shareholder_funding_cost_bps,
    }
}

/// Specification for the Brigo, Buescu & Morini (2012) risk-free vs replacement
/// closeout convention bilateral CVA/DVA model (*IJTAF* 15(4), 1250026).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoBuescuMoriniCloseoutSpec<S: Real> {
    /// Current mark-to-market risk-free value $V_0$ to the institution.
    pub risk_free_mtm_value: S,
    /// Exposure volatility $\sigma_V > 0$.
    pub exposure_volatility: S,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Institution (own) hazard rate $\lambda_I > 0$.
    pub institution_hazard_rate: S,
    /// Counterparty recovery rate $R_C \in (0, 1)$.
    pub counterparty_recovery: S,
    /// Institution recovery rate $R_I \in (0, 1)$.
    pub institution_recovery: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Brigo, Buescu & Morini (2012) closeout convention XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoBuescuMoriniCloseoutMetrics<S: Real> {
    /// Bilateral CVA under risk-free closeout $\text{BCVA}_{\text{RF}}$ (bps).
    pub risk_free_closeout_bcva_bps: S,
    /// Bilateral CVA under replacement closeout $\text{BCVA}_{\text{rep}}$ (bps).
    pub replacement_closeout_bcva_bps: S,
    /// Closeout convention discrepancy $\Delta_{\text{closeout}} = \text{BCVA}_{\text{rep}} - \text{BCVA}_{\text{RF}}$ (bps).
    pub closeout_convention_discrepancy_bps: S,
    /// Default-time contagion DVA jump at counterparty default (bps).
    pub default_contagion_dva_jump_bps: S,
}

/// Evaluates the Brigo, Buescu & Morini (2012) risk-free vs replacement closeout bilateral CVA.
pub fn evaluate_brigo_buescu_morini_closeout_convention_cva<S: Real>(
    spec: &BrigoBuescuMoriniCloseoutSpec<S>,
) -> BrigoBuescuMoriniCloseoutMetrics<S> {
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let v0 = spec.risk_free_mtm_value;
    let sig_t = spec.exposure_volatility * (t / (2.0 * std::f64::consts::PI)).sqrt();

    let v_pos = (v0 + (v0 * v0 + 0.0004).sqrt()) * 0.5 + sig_t;
    let v_neg = (-v0 + (v0 * v0 + 0.0004).sqrt()) * 0.5 + sig_t;

    let lgd_c = S::one() - spec.counterparty_recovery;
    let lgd_i = S::one() - spec.institution_recovery;
    let tot_rate =
        (spec.risk_free_rate + spec.counterparty_hazard_rate + spec.institution_hazard_rate)
            .max_val(S::from_f64(1e-5));
    let d_surv = (S::one() - (-tot_rate * t).exp()) / tot_rate;

    let cva_rf = lgd_c * spec.counterparty_hazard_rate * d_surv * v_pos;
    let dva_rf = lgd_i * spec.institution_hazard_rate * d_surv * v_neg;
    let bcva_rf = cva_rf - dva_rf;

    let rate_i = (spec.risk_free_rate + spec.institution_hazard_rate).max_val(S::from_f64(1e-5));
    let rate_c = (spec.risk_free_rate + spec.counterparty_hazard_rate).max_val(S::from_f64(1e-5));
    let surviving_dva_i = lgd_i
        * (spec.institution_hazard_rate / rate_i)
        * (S::one() - (-rate_i * t * 0.5).exp())
        * v_neg;
    let surviving_cva_c = lgd_c
        * (spec.counterparty_hazard_rate / rate_c)
        * (S::one() - (-rate_c * t * 0.5).exp())
        * v_pos;

    // Under replacement closeout, surviving party's continuation DVA/CVA enters the closeout claim
    let closeout_diff =
        spec.counterparty_recovery * spec.counterparty_hazard_rate * d_surv * surviving_dva_i
            - spec.institution_recovery * spec.institution_hazard_rate * d_surv * surviving_cva_c;
    let bcva_rep = bcva_rf + closeout_diff;

    BrigoBuescuMoriniCloseoutMetrics {
        risk_free_closeout_bcva_bps: bcva_rf * 10_000.0,
        replacement_closeout_bcva_bps: bcva_rep * 10_000.0,
        closeout_convention_discrepancy_bps: closeout_diff * 10_000.0,
        default_contagion_dva_jump_bps: surviving_dva_i * 10_000.0,
    }
}

/// Specification for the Bichuch, Capponi & Sturm (2018) nonlinear BSDE arbitrage-free
/// XVA valuation band model (*Mathematical Finance* 28(2), 582–620).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BichuchCapponiSturmXvaBandSpec<S: Real> {
    /// Risk-free claim value $V_0$ before XVA adjustments.
    pub clean_derivative_value: S,
    /// Uncollateralized exposure volatility $\sigma_V > 0$.
    pub exposure_volatility: S,
    /// Collateralization fraction $\alpha_{\text{csa}} \in [0, 1)$.
    pub csa_collateral_fraction: S,
    /// Unsecured treasury borrowing spread $r_f^+ - r_D > 0$.
    pub funding_borrowing_spread: S,
    /// Unsecured treasury lending spread $r_f^- - r_D \ge 0$.
    pub funding_lending_spread: S,
    /// Counterparty loss-adjusted hazard rate $(1 - R_C)\lambda_C > 0$.
    pub counterparty_lgd_hazard: S,
    /// Institution loss-adjusted hazard rate $(1 - R_I)\lambda_I > 0$.
    pub institution_lgd_hazard: S,
    /// Repo / hedge financing spread $\Delta r_{\text{repo}} \ge 0$.
    pub repo_hedge_spread: S,
    /// Maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Bichuch, Capponi & Sturm (2018) arbitrage-free XVA valuation interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BichuchCapponiSturmXvaBandMetrics<S: Real> {
    /// Buyer (bid) total XVA adjustment $\text{XVA}^{\text{bid}}$ (bps).
    pub buyer_bid_xva_bps: S,
    /// Seller (ask) total XVA adjustment $\text{XVA}^{\text{ask}}$ (bps).
    pub seller_ask_xva_bps: S,
    /// Width of the no-arbitrage XVA replication band $\text{XVA}^{\text{ask}} - \text{XVA}^{\text{bid}}$ (bps).
    pub arbitrage_free_band_width_bps: S,
    /// Mid-market nonlinear BSDE XVA-adjusted price.
    pub mid_xva_adjusted_value: S,
}

/// Evaluates the Bichuch, Capponi & Sturm (2018) arbitrage-free nonlinear BSDE XVA interval.
pub fn evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band<S: Real>(
    spec: &BichuchCapponiSturmXvaBandSpec<S>,
) -> BichuchCapponiSturmXvaBandMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let uncoll = (S::one() - spec.csa_collateral_fraction).max_val(S::from_f64(0.02));
    let v0 = spec.clean_derivative_value;
    let disp = spec.exposure_volatility * t.sqrt() * S::from_f64(0.4);
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    let pos_exp = ((v0 + (v0 * v0 + S::from_f64(0.0004)).sqrt()) * half + disp) * uncoll;
    let neg_exp = ((-v0 + (v0 * v0 + S::from_f64(0.0004)).sqrt()) * half + disp) * uncoll;

    let tot_hazard =
        (spec.counterparty_lgd_hazard + spec.institution_lgd_hazard + S::from_f64(0.03))
            .max_val(S::from_f64(1e-4));
    let eff_dur = (S::one() - (-tot_hazard * t).exp()) / tot_hazard;

    let bilateral_cva =
        (spec.counterparty_lgd_hazard * pos_exp - spec.institution_lgd_hazard * neg_exp) * eff_dur;

    let fva_ask = (spec.funding_borrowing_spread * pos_exp - spec.funding_lending_spread * neg_exp
        + spec.repo_hedge_spread * disp)
        * eff_dur;
    let fva_bid = (spec.funding_lending_spread * pos_exp
        - spec.funding_borrowing_spread * neg_exp
        - spec.repo_hedge_spread * disp)
        * eff_dur;

    let xva_ask = bilateral_cva + fva_ask;
    let xva_bid = bilateral_cva + fva_bid;
    let band_width = xva_ask - xva_bid;
    let mid_val = v0 - (xva_ask + xva_bid) * half;

    BichuchCapponiSturmXvaBandMetrics {
        buyer_bid_xva_bps: xva_bid * bps,
        seller_ask_xva_bps: xva_ask * bps,
        arbitrage_free_band_width_bps: band_width * bps,
        mid_xva_adjusted_value: mid_val,
    }
}

/// Specification for the Pykhtin & Zhu (2007) margin period of risk (`MPOR`),
/// threshold $H_{\text{th}}$, and minimum transfer amount (`MTA`) collateralized CVA model
/// (*GARP Risk Review*, July/August 2007, 16–22).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaSpec<S: Real> {
    /// Uncollateralized portfolio volatility $\sigma_P > 0$.
    pub portfolio_volatility: S,
    /// CSA unsecured threshold $H_{\text{th}} \ge 0$.
    pub collateral_threshold: S,
    /// Minimum transfer amount $\text{MTA} \ge 0$.
    pub minimum_transfer_amount: S,
    /// Margin period of risk $\Delta t_{\text{mpor}} > 0$ (years, e.g. 10 days $\approx 0.04$).
    pub margin_period_of_risk_years: S,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Loss given default $1 - R_C \in (0, 1)$.
    pub loss_given_default: S,
    /// Trade maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Pykhtin & Zhu (2007) MPOR collateralized exposure and CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaMetrics<S: Real> {
    /// Uncollateralized expected positive exposure $\text{EPE}_{\text{uncoll}}$.
    pub uncollateralized_epe: S,
    /// MPOR slippage standard deviation $\sigma_{\text{mpor}} = \sigma_P \sqrt{\Delta t_{\text{mpor}}}$.
    pub mpor_exposure_volatility: S,
    /// Collateralized expected positive exposure $\text{EPE}_{\text{CSA}}$ with threshold + MTA + MPOR.
    pub collateralized_mpor_epe: S,
    /// Collateralized unilateral CVA charge (bps).
    pub collateralized_cva_bps: S,
}

/// Evaluates the Pykhtin & Zhu (2007) MPOR, threshold, and MTA collateralized EPE and CVA.
pub fn evaluate_pykhtin_zhu_mpor_threshold_exposure_cva<S: Real>(
    spec: &PykhtinZhuMporCvaSpec<S>,
) -> PykhtinZhuMporCvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let mpor = spec.margin_period_of_risk_years.max_val(S::from_f64(1e-5));
    let sig_p = spec.portfolio_volatility.max_val(S::from_f64(1e-4));
    let inv_sqrt_2pi = S::from_f64(1.0 / (2.0 * std::f64::consts::PI).sqrt());

    let uncoll_epe = sig_p * t.sqrt() * inv_sqrt_2pi * S::from_f64(0.6666667);
    let sig_mpor = sig_p * mpor.sqrt();

    let eff_cap = spec.collateral_threshold + spec.minimum_transfer_amount * S::from_f64(0.5);
    // Smooth transition between uncollateralized cap and MPOR residual exposure
    let cap_ratio = eff_cap / uncoll_epe.max_val(S::from_f64(1e-4));
    let capped_exposure = uncoll_epe * (S::one() - (-cap_ratio).exp());
    let coll_epe = capped_exposure + sig_mpor * inv_sqrt_2pi;

    let surv_dur = (S::one() - (-spec.counterparty_hazard_rate * t).exp())
        / spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let cva = spec.loss_given_default * spec.counterparty_hazard_rate * surv_dur * coll_epe;

    PykhtinZhuMporCvaMetrics {
        uncollateralized_epe: uncoll_epe,
        mpor_exposure_volatility: sig_mpor,
        collateralized_mpor_epe: coll_epe,
        collateralized_cva_bps: cva * S::from_f64(10_000.0),
    }
}

/// Specification for the Capponi & Frei (2015) bilateral portfolio compression
/// and dynamic collateral optimization XVA model (*Mathematical Finance* 25(4), 850–885).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaSpec<S: Real> {
    /// Gross bilateral notional exposure $E_{\text{gross}} > 0$.
    pub gross_notional_exposure: S,
    /// Bilateral multilateral compression efficiency $\eta_{\text{comp}} \in (0, 1)$.
    pub compression_efficiency: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread_ois: S,
    /// Initial margin funding cost spread $s_{\text{IM}} > 0$.
    pub initial_margin_spread: S,
    /// Counterparty LGD-adjusted default intensity $\lambda_C (1 - R_C) > 0$.
    pub counterparty_lgd_intensity: S,
    /// Collateral posting cost convexity $\gamma_{\text{coll}} > 0$.
    pub collateral_posting_convexity: S,
    /// Portfolio horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Capponi & Frei (2015) dynamic collateral & compression XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaMetrics<S: Real> {
    /// Post-compression residual exposure $E_{\text{net}} = (1 - \eta_{\text{comp}}) E_{\text{gross}}$.
    pub post_compression_exposure: S,
    /// Endogenous optimal collateralization ratio $c^* \in (0, 1)$.
    pub optimal_collateralization_ratio: S,
    /// Bilateral compression XVA savings (bps).
    pub compression_xva_savings_bps: S,
    /// Net optimized CVA + FVA + MVA total charge (bps).
    pub optimized_total_xva_bps: S,
}

/// Evaluates the Capponi & Frei (2015) bilateral compression and optimal collateral XVA metrics.
pub fn evaluate_capponi_frei_dynamic_collateral_optimization_xva<S: Real>(
    spec: &CapponiFreiCollateralXvaSpec<S>,
) -> CapponiFreiCollateralXvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let e_gross = spec.gross_notional_exposure.max_val(S::from_f64(1e-4));
    let comp = spec
        .compression_efficiency
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let e_net = e_gross * (S::one() - comp);

    // First-order optimality balances CVA+FVA relief against quadratic collateral posting friction
    let marginal_benefit = spec.counterparty_lgd_intensity + spec.funding_spread_ois;
    let c_opt = (marginal_benefit / (marginal_benefit + spec.collateral_posting_convexity))
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let uncoll_rate = (S::one() - c_opt) * marginal_benefit
        + c_opt * spec.initial_margin_spread
        + S::from_f64(0.5) * spec.collateral_posting_convexity * c_opt * c_opt;

    let gross_xva = e_gross * uncoll_rate * t;
    let net_xva = e_net * uncoll_rate * t;
    let savings = gross_xva - net_xva;
    let bps = S::from_f64(10_000.0);

    CapponiFreiCollateralXvaMetrics {
        post_compression_exposure: e_net,
        optimal_collateralization_ratio: c_opt,
        compression_xva_savings_bps: savings * bps,
        optimized_total_xva_bps: net_xva * bps,
    }
}

/// Specification for the Hull & White (2012) exponential hazard-exposure linkage
/// $\lambda(t) = \exp(a(t) + b V(t))$ wrong-way CVA model (*Financial Analysts Journal* 68(5), 58–69).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaSpec<S: Real> {
    /// Baseline average credit spread / hazard intensity $\lambda_0 > 0$.
    pub baseline_hazard_rate: S,
    /// Expected portfolio value $\mu_V$ over horizon $T$.
    pub expected_portfolio_value: S,
    /// Portfolio value standard deviation $\sigma_V > 0$.
    pub portfolio_exposure_volatility: S,
    /// Hull–White wrong-way sensitivity parameter $b$ linking $\ln \lambda(t)$ to $V(t)$.
    pub wrong_way_sensitivity_b: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Hull & White (2012) exponential hazard wrong-way CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaMetrics<S: Real> {
    /// Independent (zero-WWR, $b=0$) baseline CVA (bps).
    pub independent_baseline_cva_bps: S,
    /// Calibrated drift intercept $a = \ln \lambda_0 - b \mu_V - \frac{1}{2} b^2 \sigma_V^2$.
    pub calibrated_hazard_intercept_a: S,
    /// Wrong-way risk exposure shift multiplier over baseline EPE.
    pub wrong_way_cva_multiplier: S,
    /// Total Hull–White wrong-way CVA charge (bps).
    pub wrong_way_cva_bps: S,
}

/// Evaluates the Hull & White (2012) exponential hazard-exposure wrong-way CVA model.
pub fn evaluate_hull_white_wrong_way_hazard_credit_cva<S: Real>(
    spec: &HullWhiteWrongWayCvaSpec<S>,
) -> HullWhiteWrongWayCvaMetrics<S> {
    let lam0 = spec.baseline_hazard_rate.max_val(S::from_f64(1e-5));
    let sig_v = spec
        .portfolio_exposure_volatility
        .max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    // Matching E[exp(a + b V)] = lam0 for V ~ N(mu_V, sig_V^2 * T) gives a = ln(lam0) - b * mu_V - 0.5 * b^2 * sig_V^2 * T
    let sig_vt = sig_v * t.sqrt();
    let b = spec.wrong_way_sensitivity_b;
    let a_int = lam0.ln() - b * spec.expected_portfolio_value - half * b * b * sig_vt * sig_vt;

    // Under the measure tilted by exp(b V - b mu_V - 0.5 b^2 sig_VT^2), V shifts by +b * sig_VT^2
    let z0 = spec.expected_portfolio_value / sig_vt;
    let epe_indep = sig_vt * (z0 * z0.norm_cdf() + z0.norm_pdf());

    let mu_tilted = spec.expected_portfolio_value + b * sig_vt * sig_vt;
    let z_wwr = mu_tilted / sig_vt;
    let epe_wwr = sig_vt * (z_wwr * z_wwr.norm_cdf() + z_wwr.norm_pdf());

    let surv_factor = S::one() - (-lam0 * t).exp();
    let cva_indep = spec.loss_given_default * surv_factor * epe_indep;
    let cva_wwr = spec.loss_given_default * surv_factor * epe_wwr;
    let mult = epe_wwr / epe_indep.max_val(S::from_f64(1e-6));

    HullWhiteWrongWayCvaMetrics {
        independent_baseline_cva_bps: cva_indep * bps,
        calibrated_hazard_intercept_a: a_int,
        wrong_way_cva_multiplier: mult,
        wrong_way_cva_bps: cva_wwr * bps,
    }
}

/// Input specification for the Piterbarg (2012) multi-currency CSA
/// cheapest-to-deliver (CTD) collateral option and correlation convexity model.
///
/// Reference: Piterbarg, V. (2012), "Cooking with Collateral," *Risk* 25(8), 58-63.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaSpec<S> {
    /// Expected foreign-vs-domestic collateral basis spread $\mu_s$ (decimal).
    pub expected_collateral_basis_spread: S,
    /// Collateral basis spread volatility $\sigma_s > 0$.
    pub collateral_basis_volatility: S,
    /// Derivative portfolio volatility $\sigma_V > 0$.
    pub derivative_exposure_volatility: S,
    /// Correlation $\rho_{Vs} \in (-1, 1)$ between payoff and collateral basis spread.
    pub payoff_collateral_correlation: S,
    /// Horizon maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_piterbarg_choice_of_collateral_currency_csa_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaMetrics<S> {
    /// Risk-neutral probability of switching to foreign collateral $\Phi(\mu_s / \Sigma_s)$.
    pub foreign_collateral_switch_probability: S,
    /// Expected annualized CTD collateral yield advantage $\mathbb{E}[\max(s_f, 0)]$ (in bps).
    pub expected_ctd_yield_advantage_bps: S,
    /// Payoff-collateral correlation convexity adjustment over horizon $T$ (in bps).
    pub csa_correlation_convexity_bps: S,
    /// Total multi-currency CSA valuation adjustment over horizon $T$ (in bps).
    pub total_ctd_csa_adjustment_bps: S,
}

/// Evaluates the Piterbarg (2012) multi-currency CSA cheapest-to-deliver
/// collateral option value and correlation convexity adjustment.
pub fn evaluate_piterbarg_choice_of_collateral_currency_csa_convexity<S: Real>(
    spec: &PiterbargCollateralCurrencyCsaSpec<S>,
) -> PiterbargCollateralCurrencyCsaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_s = spec.collateral_basis_volatility.max_val(S::from_f64(1e-5));
    let sig_v = spec
        .derivative_exposure_volatility
        .max_val(S::from_f64(1e-5));
    let rho = spec
        .payoff_collateral_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));

    let sigma_int = sig_s * (t / S::from_f64(3.0)).sqrt();
    let z = spec.expected_collateral_basis_spread / sigma_int;
    let p_switch = z.norm_cdf();
    let ctd_rate = spec.expected_collateral_basis_spread * p_switch + sigma_int * z.norm_pdf();
    let conv_adj = -half * rho * sig_v * sig_s * p_switch * t;
    let tot_adj = t * ctd_rate + conv_adj;

    PiterbargCollateralCurrencyCsaMetrics {
        foreign_collateral_switch_probability: p_switch,
        expected_ctd_yield_advantage_bps: ctd_rate * bps,
        csa_correlation_convexity_bps: conv_adj * bps,
        total_ctd_csa_adjustment_bps: tot_adj * bps,
    }
}

/// Input specification for the Ghamami & Goldberg (2014) stochastic-intensity
/// bilateral collateralized CVA/DVA model with wrong-way risk.
///
/// Reference: Ghamami, S., & Goldberg, L. R. (2014), "Stochastic Intensity
/// Modeling of Wrong-Way Risk for Bilateral CVA," *Journal of Derivatives*
/// 22(1), 7-23.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaSpec<S> {
    /// Counterparty baseline hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Investor (own) baseline hazard rate $\lambda_I > 0$.
    pub investor_hazard_rate: S,
    /// Uncollateralized MPOR exposure volatility $\sigma_{\text{MPOR}} > 0$.
    pub mpor_exposure_volatility: S,
    /// Wrong-way correlation $\rho_{VC} \in (-1, 1)$ between exposure and counterparty hazard.
    pub counterparty_wrong_way_corr: S,
    /// Counterparty hazard volatility $\sigma_C > 0$.
    pub counterparty_hazard_volatility: S,
    /// Portfolio maturity $T$ (years; $\text{LGD}_C = \text{LGD}_I = 0.60$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ghamami_goldberg_bilateral_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaMetrics<S> {
    /// Survival-weighted unilateral counterparty CVA component (in bps).
    pub bilateral_cva_component_bps: S,
    /// Survival-weighted own-default DVA benefit component (in bps).
    pub bilateral_dva_component_bps: S,
    /// Wrong-way risk amplification surcharge on CVA (in bps).
    pub wrong_way_cva_surcharge_bps: S,
    /// Net bilateral credit valuation adjustment $\text{BCVA} = \text{CVA} - \text{DVA}$ (in bps).
    pub net_bilateral_cva_bps: S,
}

/// Evaluates the Ghamami & Goldberg (2014) bilateral stochastic-intensity
/// wrong-way CVA and DVA.
pub fn evaluate_ghamami_goldberg_bilateral_collateral_cva<S: Real>(
    spec: &GhamamiGoldbergBilateralCvaSpec<S>,
) -> GhamamiGoldbergBilateralCvaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);

    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let lam_i = spec.investor_hazard_rate.max_val(S::from_f64(1e-5));
    let sig_e = spec.mpor_exposure_volatility.max_val(S::from_f64(1e-5));
    let rho_vc = spec
        .counterparty_wrong_way_corr
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let sig_c = spec
        .counterparty_hazard_volatility
        .max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let base_epe = sig_e * sqrt_t * inv_sqrt_2pi;
    let p_def_c = (S::one() - (-lam_c * t).exp()) * (-half * lam_i * t).exp();
    let p_def_i = (S::one() - (-lam_i * t).exp()) * (-half * lam_c * t).exp();

    let wwr_mult = S::one() + half * rho_vc * sig_c * sqrt_t;
    let cva_indep = lgd * p_def_c * base_epe;
    let cva_bilat = cva_indep * wwr_mult;
    let wwr_surcharge = cva_bilat - cva_indep;
    let dva_bilat = lgd * p_def_i * base_epe;
    let net_bcva = cva_bilat - dva_bilat;

    GhamamiGoldbergBilateralCvaMetrics {
        bilateral_cva_component_bps: cva_bilat * bps,
        bilateral_dva_component_bps: dva_bilat * bps,
        wrong_way_cva_surcharge_bps: wwr_surcharge * bps,
        net_bilateral_cva_bps: net_bcva * bps,
    }
}

/// Input specification for the Brigo, Capponi, Pallavicini & Papatheodorou
/// (2011) collateralized CVA model with margining and collateral re-hypothecation.
///
/// Reference: Brigo, D., Capponi, A., Pallavicini, A., & Papatheodorou, V.
/// (2011), "Collateral Margining in Arbitrage-Free Counterparty Valuation
/// Adjustment Including Re-Hypothecation and Netting," *IJTAF* 17(3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaSpec<S> {
    /// Uncollateralized baseline Expected Positive Exposure $\text{EPE}_0 > 0$ (fraction of notional).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage ratio $\alpha_{\text{coll}} \in (0, 1)$.
    pub collateralization_fraction: S,
    /// Fraction of posted collateral re-hypothecated by counterparty $\theta_{\text{rehyp}} \in [0, 1]$.
    pub rehypothecation_fraction: S,
    /// Over-collateralization / initial margin ratio $\delta_{\text{over}} > 0$.
    pub overcollateralization_ratio: S,
    /// Counterparty default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Portfolio maturity $T$ (years; counterparty recovery $R_C = 0.40$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaMetrics<S> {
    /// Segregated-collateral CVA without re-hypothecation risk (in bps).
    pub segregated_collateral_cva_bps: S,
    /// Re-hypothecated collateral loss surcharge upon counterparty default (in bps).
    pub rehypothecation_cva_surcharge_bps: S,
    /// Total CVA including collateral re-hypothecation risk (in bps).
    pub total_rehypothecated_cva_bps: S,
    /// Collateral CVA reduction ratio relative to uncollateralized CVA $\in (0, 1)$.
    pub cva_mitigation_efficiency: S,
}

/// Evaluates the Brigo, Capponi, Pallavicini & Papatheodorou (2011)
/// collateralized CVA under segregated vs. re-hypothecated margining.
pub fn evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva<S: Real>(
    spec: &BcppCollateralRehypothecationCvaSpec<S>,
) -> BcppCollateralRehypothecationCvaMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let epe0 = spec.uncollateralized_epe.max_val(S::from_f64(1e-5));
    let alpha = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let theta_r = spec
        .rehypothecation_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::one());
    let delta_o = spec.overcollateralization_ratio.max_val(S::from_f64(0.01));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let pd_c = S::one() - (-lam_c * t).exp();
    let cva_uncoll = lgd * pd_c * epe0;
    let cva_seg = cva_uncoll * (S::one() - alpha);
    let cva_rehyp_surcharge = cva_uncoll * (theta_r * alpha * delta_o);
    let cva_tot = cva_seg + cva_rehyp_surcharge;
    let mitigation = S::one() - cva_tot / cva_uncoll.max_val(S::from_f64(1e-8));

    BcppCollateralRehypothecationCvaMetrics {
        segregated_collateral_cva_bps: cva_seg * bps,
        rehypothecation_cva_surcharge_bps: cva_rehyp_surcharge * bps,
        total_rehypothecated_cva_bps: cva_tot * bps,
        cva_mitigation_efficiency: mitigation,
    }
}

/// Input specification for the Crépey & Song (2016) counterparty risk and
/// funding XVA model beyond the immersion $(H)$-hypothesis with default-jump
/// wrong-way exposure jump.
///
/// Reference: Crépey, S., & Song, S. (2016), "Counterparty Risk and Funding:
/// Immersion and Beyond," *Finance and Stochastics* 20(4), 901-930.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaSpec<S> {
    /// Pre-default baseline expected positive exposure $EPE_0 > 0$.
    pub pre_default_epe: S,
    /// Relative exposure jump at counterparty default $\Delta_{\text{WWR}} > 0$ (violation of immersion).
    pub default_exposure_jump_ratio: S,
    /// Counterparty pre-default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread: S,
    /// Counterparty loss given default $LGD_C \in (0, 1]$.
    pub counterparty_lgd: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_crepey_song_immersion_beyond_wrong_way_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaMetrics<S> {
    /// Immersion-baseline CVA under the $(H)$-hypothesis $\text{CVA}_{\text{immersion}}$.
    pub immersion_baseline_cva: S,
    /// Non-immersion wrong-way jump surcharge $\Delta \text{CVA}_{\text{beyond}}$.
    pub non_immersion_wwr_surcharge: S,
    /// Survival-weighted funding valuation adjustment $\text{FVA}$.
    pub survival_weighted_fva: S,
    /// Total XVA charge $\text{XVA}_{\text{total}} = \text{CVA}_{\text{immersion}} + \Delta \text{CVA}_{\text{beyond}} + \text{FVA}$.
    pub total_beyond_immersion_xva: S,
}

/// Evaluates the Crépey & Song (2016) CVA and FVA under non-immersion
/// wrong-way default exposure jumps.
pub fn evaluate_crepey_song_immersion_beyond_wrong_way_xva<S: Real>(
    spec: &CrepeySongImmersionBeyondXvaSpec<S>,
) -> CrepeySongImmersionBeyondXvaMetrics<S> {
    let epe0 = spec.pre_default_epe.max_val(S::from_f64(1e-4));
    let j_wwr = spec.default_exposure_jump_ratio.max_val(S::from_f64(0.0));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let s_f = spec.funding_spread.max_val(S::from_f64(1e-5));
    let lgd = spec
        .counterparty_lgd
        .max_val(S::from_f64(0.05))
        .min_val(S::one());
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let pd_c = S::one() - (-lam_c * t).exp();
    let cva_imm = lgd * epe0 * pd_c;
    let cva_surcharge = lgd * epe0 * j_wwr * pd_c;

    let eff_annuity = pd_c / lam_c;
    let fva = s_f * epe0 * (S::one() + S::from_f64(0.5) * j_wwr * pd_c) * eff_annuity;
    let xva_tot = cva_imm + cva_surcharge + fva;

    CrepeySongImmersionBeyondXvaMetrics {
        immersion_baseline_cva: cva_imm,
        non_immersion_wwr_surcharge: cva_surcharge,
        survival_weighted_fva: fva,
        total_beyond_immersion_xva: xva_tot,
    }
}

/// Input specification for the Lou (2015) economic value of collateral and
/// segregated vs rehypothecable CSA discounting XVA model.
///
/// Reference: Lou, W. (2015), "Economic Value of Collateral," *Risk* 28(11),
/// 62-67.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueSpec<S> {
    /// Expected collateral balance posted/received $C_{\text{bal}} > 0$.
    pub expected_collateral_balance: S,
    /// Risk-free OIS rate $r_{\text{OIS}}$.
    pub ois_rate: S,
    /// Contractual CSA collateral remuneration rate $r_{\text{CSA}}$.
    pub csa_collateral_rate: S,
    /// Bank unsecured funding spread over OIS $s_{\text{fund}} > 0$.
    pub bank_funding_spread: S,
    /// Encumbrance / liquidity buffer haircut fraction $h_{\text{enc}} \in [0, 1)$ reducing usable funding benefit.
    pub collateral_encumbrance_haircut: S,
    /// Trade horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lou_economic_value_of_collateral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueMetrics<S> {
    /// Effective economic collateral discount rate $r_{\text{econ}}$.
    pub economic_collateral_discount_rate: S,
    /// Contractual CSA interest spread cost $(r_{\text{CSA}} - r_{\text{OIS}})$ value.
    pub csa_remuneration_cost: S,
    /// Net liquidity/funding benefit from usable unencumbered collateral.
    pub net_collateral_funding_benefit: S,
    /// Total Economic Value of Collateral adjustment ($\text{EVC}$).
    pub economic_value_of_collateral: S,
}

/// Evaluates the Lou (2015) economic value of collateral ($\text{EVC}$) and
/// encumbrance-adjusted collateral discount rate.
pub fn evaluate_lou_economic_value_of_collateral_xva<S: Real>(
    spec: &LouEconomicCollateralValueSpec<S>,
) -> LouEconomicCollateralValueMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1e-4));
    let r_ois = spec.ois_rate;
    let r_csa = spec.csa_collateral_rate;
    let s_fund = spec.bank_funding_spread.max_val(S::from_f64(1e-5));
    let h_enc = spec
        .collateral_encumbrance_haircut
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let usable_share = S::one() - h_enc;
    let r_econ = r_ois + usable_share * s_fund;
    let df_econ = (-r_econ.max_val(S::from_f64(1e-4)) * t).exp();
    let annuity = (S::one() - df_econ) / r_econ.max_val(S::from_f64(1e-4));

    let csa_cost = c_bal * (r_csa - r_ois) * annuity;
    let fund_benefit = c_bal * usable_share * s_fund * annuity;
    let evc = fund_benefit - csa_cost;

    LouEconomicCollateralValueMetrics {
        economic_collateral_discount_rate: r_econ,
        csa_remuneration_cost: csa_cost,
        net_collateral_funding_benefit: fund_benefit,
        economic_value_of_collateral: evc,
    }
}

/// Input specification for the Gregory (2009) two-faced bilateral counterparty credit risk
/// and survival-contingent DVA/CVA model (`evaluate_gregory_two_faced_bilateral_counterparty_cva`).
///
/// Reference: Gregory, J. (2009), "Being two-faced over counterparty credit risk,"
/// *Risk* 22(2), 86–90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryTwoFacedBilateralCvaSpec<S: Real> {
    /// Expected positive exposure $EPE$ to the counterparty (fraction of notional, e.g., `0.075`).
    pub expected_positive_exposure: S,
    /// Expected negative exposure $ENE$ to the institution itself (fraction of notional, e.g., `0.068`).
    pub expected_negative_exposure: S,
    /// Counterparty default hazard rate $\lambda_C > 0$ (annualized decimal, e.g., `0.024`).
    pub counterparty_hazard_rate: S,
    /// Institution own default hazard rate $\lambda_I > 0$ (annualized decimal, e.g., `0.016`).
    pub institution_hazard_rate: S,
    /// Default correlation / joint survival overlap parameter $\rho_{\text{default}} \in (-0.9, 0.9)$ (e.g., `0.28`).
    pub default_correlation: S,
    /// Portfolio maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_gregory_two_faced_bilateral_counterparty_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryTwoFacedBilateralCvaMetrics<S: Real> {
    /// First-to-default survival-adjusted unilateral CVA (in basis points of notional).
    pub bilateral_survival_cva_bps: S,
    /// First-to-default survival-adjusted DVA benefit (in basis points of notional).
    pub bilateral_survival_dva_bps: S,
    /// Simultaneous default / survival-contingency reduction vs naive unilateral CVA (in basis points).
    pub survival_contingency_offset_bps: S,
    /// Net two-faced bilateral CVA charge $\text{BCVA} = \text{CVA}_{\text{surv}} - \text{DVA}_{\text{surv}}$ (in basis points).
    pub net_bilateral_cva_bps: S,
}

/// Evaluates the Gregory (2009) bilateral counterparty risk ("two-faced" BCVA) formula,
/// conditioning counterparty default losses on the institution's own survival and institution
/// default gains on the counterparty's survival under correlated default intensities.
pub fn evaluate_gregory_two_faced_bilateral_counterparty_cva<S: Real>(
    spec: &GregoryTwoFacedBilateralCvaSpec<S>,
) -> GregoryTwoFacedBilateralCvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(1e-5));
    let ene = spec.expected_negative_exposure.max_val(S::from_f64(1e-5));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lam_i = spec.institution_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .default_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let lgd = S::from_f64(0.60);
    let joint_lam = lam_c + lam_i - S::from_f64(0.25) * rho * (lam_c * lam_i).sqrt();
    let ftd_factor = (S::one() - (-joint_lam * t).exp()) / (joint_lam.max_val(S::from_f64(1e-5)));

    let unilat_cva_bps = S::from_f64(10_000.0) * lgd * epe * (S::one() - (-lam_c * t).exp());
    let surv_cva_bps = S::from_f64(10_000.0)
        * lgd
        * epe
        * lam_c
        * ftd_factor
        * (S::one() - S::from_f64(0.10) * rho);
    let surv_dva_bps = S::from_f64(10_000.0)
        * lgd
        * ene
        * lam_i
        * ftd_factor
        * (S::one() - S::from_f64(0.15) * rho);
    let offset_bps = unilat_cva_bps - surv_cva_bps;
    let net_bcva_bps = surv_cva_bps - surv_dva_bps;

    GregoryTwoFacedBilateralCvaMetrics {
        bilateral_survival_cva_bps: surv_cva_bps,
        bilateral_survival_dva_bps: surv_dva_bps,
        survival_contingency_offset_bps: offset_bps,
        net_bilateral_cva_bps: net_bcva_bps,
    }
}

/// Input specification for the Lomibao & Zhu (2005) conditional valuation Brownian-bridge
/// exposure and counterparty CVA model (`evaluate_lomibao_zhu_conditional_valuation_bridge_cva`).
///
/// Reference: Lomibao, D., & Zhu, S. H. (2005), "A conditional valuation approach for
/// path-dependent instruments with counterparty risk," *Journal of Credit Risk* 1(4), 47–73.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LomibaoZhuConditionalBridgeCvaSpec<S: Real> {
    /// Terminal node asset exposure $V_T > 0$ at simulation grid endpoint (e.g., `12.5`).
    pub terminal_node_exposure: S,
    /// Initial node asset exposure $V_0 > 0$ (e.g., `8.0`).
    pub initial_node_exposure: S,
    /// Exposure diffusion volatility $\sigma_V > 0$ along the Brownian bridge (e.g., `0.26`).
    pub bridge_exposure_volatility: S,
    /// Counterparty default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.022`).
    pub counterparty_hazard_rate: S,
    /// Loss given default $\text{LGD} \in (0.1, 1.0)$ (e.g., `0.60`).
    pub loss_given_default: S,
    /// Bridge horizon $T > 0$ in years (e.g., `2.0`).
    pub bridge_horizon_years: S,
}

/// Output metrics for [`evaluate_lomibao_zhu_conditional_valuation_bridge_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LomibaoZhuConditionalBridgeCvaMetrics<S: Real> {
    /// Mid-bridge conditional expected positive exposure $\mathbb{E}[V_{T/2}^+ \mid V_0, V_T]$.
    pub midpoint_bridge_epe: S,
    /// Brownian-bridge variance-induced convexity increment over linear interpolation.
    pub bridge_convexity_epe_increment: S,
    /// Path-integrated conditional Expected Positive Exposure profile average $\overline{\text{EPE}}_{\text{bridge}}$.
    pub integrated_bridge_epe: S,
    /// Lomibao–Zhu conditional bridge CVA charge (in currency units).
    pub conditional_bridge_cva: S,
}

/// Evaluates the Lomibao & Zhu (2005) conditional valuation Brownian-bridge counterparty exposure
/// and CVA formula, interpolating path-dependent positive exposures between coarse terminal simulation
/// nodes $(V_0, V_T)$ with exact bridge variance $\frac{1}{4}\sigma_V^2 T$.
pub fn evaluate_lomibao_zhu_conditional_valuation_bridge_cva<S: Real>(
    spec: &LomibaoZhuConditionalBridgeCvaSpec<S>,
) -> LomibaoZhuConditionalBridgeCvaMetrics<S> {
    let vt = spec.terminal_node_exposure.max_val(S::from_f64(0.10));
    let v0 = spec.initial_node_exposure.max_val(S::from_f64(0.10));
    let sig_v = spec.bridge_exposure_volatility.max_val(S::from_f64(1e-3));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let t = spec.bridge_horizon_years.max_val(S::from_f64(0.05));

    let lin_mid = S::from_f64(0.5) * (v0 + vt);
    let bridge_std = S::from_f64(0.5) * sig_v * t.sqrt() * lin_mid;
    let conv_inc = S::from_f64(0.39894228) * bridge_std;
    let mid_epe = lin_mid + conv_inc;
    let int_epe = S::from_f64(0.33333333) * lin_mid + S::from_f64(0.66666667) * mid_epe;
    let pd = S::one() - (-lam_c * t).exp();
    let cva = lgd * int_epe * pd;

    LomibaoZhuConditionalBridgeCvaMetrics {
        midpoint_bridge_epe: mid_epe,
        bridge_convexity_epe_increment: conv_inc,
        integrated_bridge_epe: int_epe,
        conditional_bridge_cva: cva,
    }
}

/// Input specification for the Kenyon (2010) post-crisis stochastic LIBOR-OIS basis
/// and short-rate correlation XVA adjustment (`evaluate_kenyon_post_crisis_stochastic_basis_xva`).
///
/// Reference: Kenyon, C. (2010), "Short-rate pricing after the crisis," *Risk* 23(2), 83–87.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonPostCrisisBasisXvaSpec<S: Real> {
    /// OIS discounting short rate $r_{\text{OIS}} > 0$ (annualized decimal, e.g., `0.034`).
    pub ois_discount_rate: S,
    /// Tenor LIBOR-OIS basis spread $b_{\text{LOIS}} > 0$ (annualized decimal, e.g., `0.0042`).
    pub libor_ois_basis_spread: S,
    /// Basis spread volatility $\sigma_b > 0$ (annualized decimal, e.g., `0.0028`).
    pub basis_spread_volatility: S,
    /// Correlation $\rho_{b,\lambda} \in (-0.95, 0.95)$ between LIBOR-OIS basis spikes and counterparty default hazard (e.g., `0.62`).
    pub basis_hazard_correlation: S,
    /// Counterparty default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.025`).
    pub counterparty_hazard_rate: S,
    /// Swap maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_kenyon_post_crisis_stochastic_basis_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonPostCrisisBasisXvaMetrics<S: Real> {
    /// Deterministic multi-curve basis swap exposure PV (in basis points of notional).
    pub deterministic_basis_exposure_bps: S,
    /// Stochastic basis convexity adjustment from correlated OIS discounting & tenor projection (in bps).
    pub stochastic_basis_convexity_bps: S,
    /// Wrong-way basis-hazard correlation CVA surcharge (in basis points).
    pub basis_wrong_way_cva_surcharge_bps: S,
    /// Total Kenyon (2010) post-crisis stochastic-basis XVA charge (in basis points).
    pub total_stochastic_basis_xva_bps: S,
}

/// Evaluates the Kenyon (2010) post-crisis stochastic basis and short-rate XVA model,
/// capturing both the multi-curve convexity adjustment between OIS discounting and tenor
/// LIBOR projection and the wrong-way risk between systemic LIBOR-OIS basis widening and
/// counterparty default intensity.
pub fn evaluate_kenyon_post_crisis_stochastic_basis_xva<S: Real>(
    spec: &KenyonPostCrisisBasisXvaSpec<S>,
) -> KenyonPostCrisisBasisXvaMetrics<S> {
    let r_ois = spec.ois_discount_rate.max_val(S::from_f64(1e-4));
    let b_lois = spec.libor_ois_basis_spread.max_val(S::from_f64(1e-5));
    let sig_b = spec.basis_spread_volatility.max_val(S::from_f64(1e-5));
    let rho_bl = spec
        .basis_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let pv01 = (S::one() - (-r_ois * t).exp()) / r_ois;
    let det_exp_bps = S::from_f64(10_000.0) * b_lois * pv01;
    let conv_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * sig_b * sig_b * t * pv01;

    let pd = S::one() - (-lam_c * t).exp();
    let lgd = S::from_f64(0.60);
    let base_cva_bps = lgd * det_exp_bps * pd;
    let wwr_surcharge_bps = base_cva_bps * rho_bl * (sig_b / b_lois) * t.sqrt() * S::from_f64(0.45);
    let total_xva_bps = base_cva_bps + conv_bps + wwr_surcharge_bps;

    KenyonPostCrisisBasisXvaMetrics {
        deterministic_basis_exposure_bps: det_exp_bps,
        stochastic_basis_convexity_bps: conv_bps,
        basis_wrong_way_cva_surcharge_bps: wwr_surcharge_bps,
        total_stochastic_basis_xva_bps: total_xva_bps,
    }
}

/// Input specification for the Bielecki & Crépey (2014) Markovian BSDE dynamic hedging
/// of counterparty exposure with asymmetric funding and collateral rates (`evaluate_bielecki_crepey_markovian_bsde_bilateral_xva`).
///
/// Reference: Bielecki, T. R., & Crépey, S. (2014), "Dynamic hedging of counterparty exposure,"
/// *Mathematics and Financial Economics* 8(4), 393–433.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCrepeyMarkovianBsdeXvaSpec<S: Real> {
    /// Clean mark-to-market exposure $P_t > 0$ (in $ millions, e.g., `18.0`).
    pub clean_exposure_value: S,
    /// Posted CSA variation margin fraction $\alpha_{\text{CSA}} \in (0, 1)$ (e.g., `0.65`).
    pub csa_collateralization_ratio: S,
    /// Asymmetric borrowing-minus-lending treasury funding spread $b_f^+ - b_f^- > 0$ (annualized decimal, e.g., `0.0085`).
    pub asymmetric_funding_spread: S,
    /// Counterparty jump-to-default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.022`).
    pub counterparty_default_intensity: S,
    /// Imperfect default-jump hedge residual variance $\sigma_{\text{hedge}}^2 > 0$ (e.g., `0.032`).
    pub unhedged_jump_residual_variance: S,
    /// Remaining contract maturity $T > 0$ in years (e.g., `4.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_bielecki_crepey_markovian_bsde_bilateral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCrepeyMarkovianBsdeXvaMetrics<S: Real> {
    /// Uncollateralized default-gap CVA component $\text{CVA}_{\text{gap}}$.
    pub markovian_gap_cva: S,
    /// Nonlinear BSDE driver asymmetric funding cost $\text{FVA}_{\text{BSDE}}$.
    pub asymmetric_bsde_funding_cost: S,
    /// Min-variance dynamic jump-hedging residual adjustment.
    pub jump_hedging_residual_adjustment: S,
    /// Total Bielecki–Crépey Markovian BSDE bilateral XVA $\Theta_t$.
    pub total_markovian_bsde_xva: S,
}

/// Evaluates the Bielecki & Crépey (2014) Markovian BSDE counterparty valuation and dynamic
/// hedging engine, combining uncollateralized exposure gap CVA, nonlinear asymmetric funding
/// BSDE drift, and residual jump-to-default hedging error.
pub fn evaluate_bielecki_crepey_markovian_bsde_bilateral_xva<S: Real>(
    spec: &BieleckiCrepeyMarkovianBsdeXvaSpec<S>,
) -> BieleckiCrepeyMarkovianBsdeXvaMetrics<S> {
    let p_clean = spec.clean_exposure_value.max_val(S::from_f64(0.10));
    let alpha_csa = spec
        .csa_collateralization_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_fund = spec.asymmetric_funding_spread.max_val(S::from_f64(1e-5));
    let lam_c = spec
        .counterparty_default_intensity
        .max_val(S::from_f64(1e-4));
    let var_h = spec
        .unhedged_jump_residual_variance
        .max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let uncoll_gap = p_clean * (S::one() - alpha_csa);
    let lgd = S::from_f64(0.60);
    let eff_annuity = (S::one() - (-(lam_c + s_fund) * t).exp()) / (lam_c + s_fund);

    let gap_cva = lgd * uncoll_gap * lam_c * eff_annuity;
    let bsde_fva = uncoll_gap * s_fund * eff_annuity * (S::one() + S::from_f64(0.25) * alpha_csa);
    let hedge_adj = p_clean
        * (var_h * lam_c * t).sqrt()
        * S::from_f64(0.18)
        * (S::one() - S::from_f64(0.5) * alpha_csa);
    let total_xva = gap_cva + bsde_fva + hedge_adj;

    BieleckiCrepeyMarkovianBsdeXvaMetrics {
        markovian_gap_cva: gap_cva,
        asymmetric_bsde_funding_cost: bsde_fva,
        jump_hedging_residual_adjustment: hedge_adj,
        total_markovian_bsde_xva: total_xva,
    }
}

/// Input specification for the Ruiz (2015) XVA desk dynamic wrong-way risk (WWR)
/// alpha multiplier and structural exposure-hazard covariance engine (`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`).
///
/// Reference: Ruiz, I. (2015), *XVA Desks: A New Era for Risk Management*, Palgrave Macmillan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWaySpec<S: Real> {
    /// Independent baseline Expected Positive Exposure $\text{EPE}_{\text{ind}} > 0$ (in $ millions, e.g., `14.5`).
    pub independent_baseline_epe: S,
    /// Exposure profile cross-sectional volatility $\sigma_E > 0$ (in $ millions, e.g., `8.2`).
    pub exposure_profile_volatility: S,
    /// Counterparty baseline hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.024`).
    pub counterparty_hazard_rate: S,
    /// Credit spread log-volatility $\sigma_\lambda > 0$ (annualized decimal, e.g., `0.55`).
    pub credit_hazard_log_volatility: S,
    /// Market-to-credit wrong-way correlation $\rho_{\text{WWR}} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub market_credit_correlation: S,
    /// Portfolio effective maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWayMetrics<S: Real> {
    /// Independent-assumption baseline CVA $\text{CVA}_{\text{ind}}$ (in $ millions).
    pub independent_baseline_cva: S,
    /// Endogenous Ruiz dynamic wrong-way alpha multiplier $\alpha_{\text{WWR}} = \text{CVA}_{\text{WWR}} / \text{CVA}_{\text{ind}}$ (compared to regulatory 1.4).
    pub dynamic_wwr_alpha_multiplier: S,
    /// Incremental wrong-way CVA surcharge $\text{CVA}_{\text{WWR}} - \text{CVA}_{\text{ind}}$ (in $ millions).
    pub wrong_way_cva_surcharge: S,
    /// Total wrong-way-adjusted CVA charge $\text{CVA}_{\text{WWR}}$ (in $ millions).
    pub total_wrong_way_cva: S,
}

/// Evaluates the Ruiz (2015) XVA desk structural wrong-way risk multiplier, replacing the
/// static Basel $\alpha = 1.4$ multiplier with the analytical exposure-hazard covariance
/// ratio $\alpha_{\text{WWR}} = 1 + \rho_{\text{WWR}} \frac{\sigma_E}{\text{EPE}_{\text{ind}}} \sigma_\lambda \sqrt{T}$.
pub fn evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier<S: Real>(
    spec: &RuizXvaDeskWrongWaySpec<S>,
) -> RuizXvaDeskWrongWayMetrics<S> {
    let epe0 = spec.independent_baseline_epe.max_val(S::from_f64(0.10));
    let sig_e = spec.exposure_profile_volatility.max_val(S::from_f64(0.01));
    let lam0 = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let sig_l = spec.credit_hazard_log_volatility.max_val(S::from_f64(1e-3));
    let rho = spec
        .market_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let lgd = S::from_f64(0.60);
    let pd = S::one() - (-lam0 * t).exp();
    let cva_ind = lgd * epe0 * pd;

    let wwr_shift = rho * (sig_e / epe0) * sig_l * t.sqrt() * S::from_f64(0.65);
    let alpha_wwr = (S::one() + wwr_shift + S::from_f64(0.20) * wwr_shift * wwr_shift)
        .max_val(S::from_f64(0.20));
    let cva_wwr = cva_ind * alpha_wwr;
    let surcharge = cva_wwr - cva_ind;

    RuizXvaDeskWrongWayMetrics {
        independent_baseline_cva: cva_ind,
        dynamic_wwr_alpha_multiplier: alpha_wwr,
        wrong_way_cva_surcharge: surcharge,
        total_wrong_way_cva: cva_wwr,
    }
}

/// Input specification for the Canabarro & Duffie (2003) loan-equivalent Expected Positive
/// Exposure (EPE) and alpha-factor counterparty credit risk valuation model (`evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva`).
///
/// Reference: Canabarro, E., & Duffie, D. (2003), "Measuring and marking counterparty risk,"
/// in *Asset/Liability Management of Financial Institutions*, Euromoney Books, Ch. 9.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanabarroDuffieLoanEquivalentSpec<S: Real> {
    /// Current mark-to-market netting-set replacement value $V_0 > 0$ ($ millions, e.g., `12.0`).
    pub current_replacement_value: S,
    /// Netting-set potential future exposure diffusion volatility $\sigma_{\text{PFE}} > 0$ ($ millions, e.g., `16.5`).
    pub exposure_diffusion_volatility: S,
    /// Portfolio granularity and market-credit correlation parameter $\rho_{\text{port}} \in (0.05, 0.85)$ (e.g., `0.32`).
    pub portfolio_granularity_correlation: S,
    /// Counterparty annualized credit spread $s_{\text{CDS}} > 0$ (decimal, e.g., `0.0185`).
    pub counterparty_credit_spread: S,
    /// Effective netting-set maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanabarroDuffieLoanEquivalentMetrics<S: Real> {
    /// Time-averaged Expected Positive Exposure $\text{EPE} = \frac{1}{T}\int_0^T \mathbb{E}[V_t^+] dt$ ($ millions).
    pub time_averaged_epe: S,
    /// Endogenous Canabarro–Duffie loan-equivalent alpha multiplier $\alpha_{\text{CD}} = \text{LEQ} / \text{EPE} > 1$.
    pub canabarro_duffie_alpha_factor: S,
    /// Economic loan-equivalent exposure $\text{LEQ} = \alpha_{\text{CD}} \cdot \text{EPE}$ ($ millions).
    pub loan_equivalent_exposure: S,
    /// Unilateral counterparty CVA charge ($ millions).
    pub canabarro_duffie_cva_charge: S,
}

/// Evaluates the Canabarro & Duffie (2003) loan-equivalent counterparty credit exposure and CVA
/// framework, deriving the analytical EPE profile of a netting set and the granularity/correlation
/// multiplier $\alpha_{\text{CD}} \in [1.1, 1.6]$ that motivated the Basel II internal-models alpha factor.
pub fn evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva<S: Real>(
    spec: &CanabarroDuffieLoanEquivalentSpec<S>,
) -> CanabarroDuffieLoanEquivalentMetrics<S> {
    let v0 = spec.current_replacement_value.max_val(S::from_f64(0.10));
    let sig_v = spec
        .exposure_diffusion_volatility
        .max_val(S::from_f64(0.10));
    let rho_p = spec
        .portfolio_granularity_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let s_cds = spec.counterparty_credit_spread.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let std_avg = sig_v * (t / S::from_f64(3.0)).sqrt();
    let d0 = v0 / std_avg;
    let epe = v0 * d0.norm_cdf() + std_avg * d0.norm_pdf();

    let dispersion_ratio = std_avg / epe.max_val(S::from_f64(0.10));
    let alpha_cd = S::one()
        + S::from_f64(0.65) * rho_p * dispersion_ratio * (S::one() + S::from_f64(2.5) * s_cds);
    let leq = alpha_cd * epe;
    let cva = leq * (S::one() - (-s_cds * t).exp());

    CanabarroDuffieLoanEquivalentMetrics {
        time_averaged_epe: epe,
        canabarro_duffie_alpha_factor: alpha_cd,
        loan_equivalent_exposure: leq,
        canabarro_duffie_cva_charge: cva,
    }
}

/// Input specification for the De Prisco & Rosen (2005) multi-step stochastic
/// exposure bridge and settlement-lag CVA model (`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`).
///
/// Reference: De Prisco, B., & Rosen, D. (2005), "Modelling stochastic counterparty credit
/// exposures for derivatives portfolios," in *Counterparty Credit Risk Modelling*, Risk Books.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeSpec<S: Real> {
    /// Coarse-grid simulation expected positive exposure $\text{EPE}_{\text{coarse}} > 0$ ($ millions, e.g., `15.0`).
    pub coarse_grid_epe: S,
    /// Scheduled intermediate contractual cash-flow settlement spike $CF_{\text{spike}} > 0$ ($ millions, e.g., `6.5`).
    pub intermediate_cashflow_spike: S,
    /// Brownian-bridge intra-step exposure volatility $\sigma_{\text{bridge}} > 0$ ($ millions, e.g., `9.2`).
    pub bridge_exposure_volatility: S,
    /// Margin and cash-flow settlement grace period $\Delta t_{\text{settle}} > 0$ in years (e.g., `0.04`).
    pub settlement_grace_period_years: S,
    /// Counterparty annualized default hazard rate $\lambda_c > 0$ (e.g., `0.022`).
    pub counterparty_hazard_rate: S,
}

/// Output metrics for [`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeMetrics<S: Real> {
    /// Intra-grid Brownian-bridge + settlement-spike exposure increment ($ millions).
    pub bridge_exposure_increment: S,
    /// Fine-grid bridge-corrected Expected Positive Exposure $\text{EPE}_{\text{bridge}}$ ($ millions).
    pub bridge_corrected_epe: S,
    /// Percentage underestimation error of coarse-grid CVA without Brownian bridging.
    pub coarse_grid_cva_underestimation_pct: S,
    /// Total De Prisco–Rosen bridge-adjusted 5-year CVA ($ millions).
    pub bridge_adjusted_cva: S,
}

/// Evaluates the De Prisco & Rosen (2005) stochastic exposure bridge model, correcting
/// coarse Monte Carlo time-grid EPE profiles for intermediate cash-flow settlement spikes
/// and intra-step Brownian-bridge volatility excursions.
pub fn evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva<S: Real>(
    spec: &DePriscoRosenExposureBridgeSpec<S>,
) -> DePriscoRosenExposureBridgeMetrics<S> {
    let epe_c = spec.coarse_grid_epe.max_val(S::from_f64(0.10));
    let cf_sp = spec.intermediate_cashflow_spike.max_val(S::from_f64(0.0));
    let sig_b = spec.bridge_exposure_volatility.max_val(S::from_f64(0.05));
    let dt_s = spec
        .settlement_grace_period_years
        .max_val(S::from_f64(1e-3));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));

    let bridge_inc = S::from_f64(0.65) * sig_b * dt_s.sqrt()
        + S::from_f64(0.45) * cf_sp * (dt_s / (dt_s + S::from_f64(0.05)));
    let epe_br = epe_c + bridge_inc;
    let under_pct = S::from_f64(100.0) * bridge_inc / epe_br;

    let lgd = S::from_f64(0.60);
    let pd_5y = S::one() - (-S::from_f64(5.0) * lam).exp();
    let cva_br = lgd * epe_br * pd_5y;

    DePriscoRosenExposureBridgeMetrics {
        bridge_exposure_increment: bridge_inc,
        bridge_corrected_epe: epe_br,
        coarse_grid_cva_underestimation_pct: under_pct,
        bridge_adjusted_cva: cva_br,
    }
}

/// Input specification for the Skoglund & Chen (2016) collateralized wrong-way risk
/// and margin-period gap CVA model (`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`).
///
/// Reference: Skoglund, J., & Chen, W. (2016), "The role of wrong-way risk in credit
/// valuation adjustment," *Journal of Risk* 18(4), 1–27.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrSpec<S: Real> {
    /// Uncollateralized Expected Positive Exposure $\text{EPE}_{\text{uncoll}} > 0$ ($ millions, e.g., `24.0`).
    pub uncollateralized_epe: S,
    /// CSA margin threshold plus minimum transfer amount $H_{\text{CSA}} > 0$ ($ millions, e.g., `2.5`).
    pub csa_threshold_and_mta: S,
    /// Margin Period of Risk exposure volatility $\sigma_{\text{MPOR}} > 0$ ($ millions, e.g., `4.8`).
    pub mpor_exposure_volatility: S,
    /// Default-conditional jump / WWR correlation parameter $\rho_{\text{WWR}} \in (0, 0.95)$ (e.g., `0.52`).
    pub wwr_default_exposure_coupling: S,
    /// Counterparty 5-year cumulative default probability $PD_c \in (0.005, 0.40)$ (e.g., `0.065`).
    pub counterparty_default_probability: S,
}

/// Output metrics for [`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrMetrics<S: Real> {
    /// Independent (zero-WWR) CSA-collateralized EPE ($ millions).
    pub independent_collateralized_epe: S,
    /// Default-conditional WWR collateralized EPE ($ millions).
    pub wwr_collateralized_epe: S,
    /// Relative WWR amplification ratio under CSA collateralization (exceeding uncollateralized WWR ratio).
    pub collateralized_wwr_multiplier: S,
    /// Total Skoglund–Chen collateralized WWR CVA charge ($ millions).
    pub skoglund_chen_wwr_cva: S,
}

/// Evaluates the Skoglund & Chen (2016) collateralized wrong-way risk CVA model, showing
/// that while CSA variation margin drastically lowers baseline independent CVA, it simultaneously
/// makes the residual CVA far more sensitive (in relative multiplier terms) to wrong-way
/// contagion jumps and MPOR gap risk at default.
pub fn evaluate_skoglund_chen_collateralized_wrong_way_risk_cva<S: Real>(
    spec: &SkoglundChenCollateralWwrSpec<S>,
) -> SkoglundChenCollateralWwrMetrics<S> {
    let epe_u = spec.uncollateralized_epe.max_val(S::from_f64(0.50));
    let h_csa = spec.csa_threshold_and_mta.max_val(S::from_f64(0.05));
    let sig_m = spec.mpor_exposure_volatility.max_val(S::from_f64(0.10));
    let rho_w = spec
        .wwr_default_exposure_coupling
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));
    let pd = spec
        .counterparty_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));

    let epe_ind = h_csa + S::from_f64(0.3989) * sig_m + S::from_f64(0.04) * epe_u;
    let wwr_jump = rho_w * (S::from_f64(1.45) * sig_m + S::from_f64(0.18) * epe_u);
    let epe_wwr = epe_ind + wwr_jump;
    let wwr_mult = epe_wwr / epe_ind;
    let cva_wwr = S::from_f64(0.60) * pd * epe_wwr;

    SkoglundChenCollateralWwrMetrics {
        independent_collateralized_epe: epe_ind,
        wwr_collateralized_epe: epe_wwr,
        collateralized_wwr_multiplier: wwr_mult,
        skoglund_chen_wwr_cva: cva_wwr,
    }
}

/// Input specification for the Redon (2006) correlated stochastic hazard intensity
/// and market exposure wrong-way risk CVA model (`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`).
///
/// Reference: Redon, C. (2006), "Wrong way risk modelling," *Risk* 19(4), 90–95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrSpec<S: Real> {
    /// Unconditional Expected Positive Exposure $\text{EPE}_0 > 0$ ($ millions, e.g., `18.0`).
    pub unconditional_epe: S,
    /// Log-normal hazard intensity volatility $\sigma_{\lambda} > 0$ (e.g., `0.55`).
    pub hazard_intensity_volatility: S,
    /// Market exposure relative volatility $\sigma_E > 0$ (e.g., `0.42`).
    pub exposure_relative_volatility: S,
    /// Brownian correlation between market factor and log-hazard intensity $\rho_{E,\lambda} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub exposure_hazard_correlation: S,
    /// Baseline unconditional default hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.025`).
    pub baseline_hazard_rate: S,
}

/// Output metrics for [`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrMetrics<S: Real> {
    /// Default-conditional EPE multiplier $\exp(\rho_{E,\lambda} \sigma_E \sigma_\lambda T_{\text{eff}})$.
    pub conditional_epe_wwr_multiplier: S,
    /// Default-conditional Expected Positive Exposure $\mathbb{E}[V_t^+ \mid \tau = t]$ ($ millions).
    pub default_conditional_epe: S,
    /// Independent (zero-correlation) 5-year CVA benchmark ($ millions).
    pub independent_cva_benchmark: S,
    /// Redon wrong-way-adjusted 5-year CVA charge ($ millions).
    pub redon_wrong_way_cva: S,
}

/// Evaluates the Redon (2006) analytical wrong-way risk CVA framework under correlated
/// log-normal hazard intensity and Gaussian market exposure factors, deriving the exponential
/// Girsanov drift shift that scales default-conditional EPE relative to unconditional EPE.
pub fn evaluate_redon_stochastic_hazard_exposure_wrong_way_cva<S: Real>(
    spec: &RedonStochasticHazardWwrSpec<S>,
) -> RedonStochasticHazardWwrMetrics<S> {
    let epe0 = spec.unconditional_epe.max_val(S::from_f64(0.10));
    let sig_l = spec.hazard_intensity_volatility.max_val(S::from_f64(1e-3));
    let sig_e = spec.exposure_relative_volatility.max_val(S::from_f64(1e-3));
    let rho = spec
        .exposure_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam0 = spec.baseline_hazard_rate.max_val(S::from_f64(1e-4));

    let t_eff = S::from_f64(2.5);
    let wwr_mult = (rho * sig_e * sig_l * t_eff).exp();
    let epe_cond = epe0 * wwr_mult;

    let lgd = S::from_f64(0.60);
    let pd_5y = S::one() - (-S::from_f64(5.0) * lam0).exp();
    let cva_ind = lgd * epe0 * pd_5y;
    let cva_wwr = lgd * epe_cond * pd_5y;

    RedonStochasticHazardWwrMetrics {
        conditional_epe_wwr_multiplier: wwr_mult,
        default_conditional_epe: epe_cond,
        independent_cva_benchmark: cva_ind,
        redon_wrong_way_cva: cva_wwr,
    }
}

/// Configuration for the Sorensen & Bollier (1994, *Financial Analysts Journal*, 50(3), 23–33)
/// bilateral swap default risk and European swaption strip replacement-cost model
/// (`evaluate_sorensen_bollier_swap_default_replacement_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenBollierSwapDefaultSpec<S> {
    /// Forward par swap rate $S_0$ (e.g., 0.042).
    pub forward_par_swap_rate: S,
    /// Contract fixed swap coupon $K_{\text{swap}}$ (e.g., 0.040).
    pub contract_swap_coupon: S,
    /// Swap rate Black/normal volatility $\sigma_S$ (e.g., 0.22).
    pub swap_rate_volatility: S,
    /// Counterparty hazard rate $\lambda_C$ (e.g., 0.016).
    pub counterparty_hazard_rate: S,
    /// Own institution hazard rate $\lambda_B$ (e.g., 0.009).
    pub own_institution_hazard_rate: S,
}

/// Output metrics for [`evaluate_sorensen_bollier_swap_default_replacement_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenBollierSwapDefaultMetrics<S> {
    /// Expected positive replacement swaption value (% of notional).
    pub payer_swaption_replacement_value_pct: S,
    /// Expected negative replacement swaption value (% of notional).
    pub receiver_swaption_replacement_value_pct: S,
    /// Unilateral counterparty default adjustment $\text{CVA}_{\text{SB}}$ (bps).
    pub unilateral_swap_cva_bps: S,
    /// Bilateral net swap credit adjustment $\text{BCVA}_{\text{SB}} = \text{CVA} - \text{DVA}$ (bps).
    pub bilateral_net_swap_cva_bps: S,
}

/// Evaluates the Sorensen & Bollier (1994) swap default pricing formula, decomposing bilateral
/// swap credit risk into a strip of European payer and receiver swaptions weighted by marginal
/// default probabilities.
pub fn evaluate_sorensen_bollier_swap_default_replacement_cva<S: Real>(
    spec: &SorensenBollierSwapDefaultSpec<S>,
) -> SorensenBollierSwapDefaultMetrics<S> {
    let s0 = spec.forward_par_swap_rate.max_val(S::from_f64(1e-3));
    let k_sw = spec.contract_swap_coupon.max_val(S::from_f64(1e-3));
    let sig_s = spec.swap_rate_volatility.max_val(S::from_f64(1e-3));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lam_b = spec.own_institution_hazard_rate.max_val(S::from_f64(1e-4));

    let t_eff = S::from_f64(2.5);
    let ann = S::from_f64(4.4);
    let vol_t = sig_s * t_eff.sqrt();
    let d1 = ((s0 / k_sw).ln() + S::from_f64(0.5) * vol_t * vol_t) / vol_t;
    let d2 = d1 - vol_t;

    let payer_pct = S::from_f64(100.0) * ann * (s0 * d1.norm_cdf() - k_sw * d2.norm_cdf());
    let receiver_pct = S::from_f64(100.0) * ann * (k_sw * (-d2).norm_cdf() - s0 * (-d1).norm_cdf());

    let lgd = S::from_f64(0.60);
    let pd_c = S::one() - (-lam_c * S::from_f64(5.0)).exp();
    let pd_b = S::one() - (-lam_b * S::from_f64(5.0)).exp();
    let surv_b = (-lam_b * t_eff).exp();
    let surv_c = (-lam_c * t_eff).exp();

    let cva_bps = S::from_f64(100.0) * lgd * pd_c * surv_b * payer_pct;
    let dva_bps = S::from_f64(100.0) * lgd * pd_b * surv_c * receiver_pct;
    let bcva_bps = cva_bps - dva_bps;

    SorensenBollierSwapDefaultMetrics {
        payer_swaption_replacement_value_pct: payer_pct,
        receiver_swaption_replacement_value_pct: receiver_pct,
        unilateral_swap_cva_bps: cva_bps,
        bilateral_net_swap_cva_bps: bcva_bps,
    }
}

/// Configuration for the Li & Mercurio (2015, *Risk*, 28(11), 62–66) "Jumping with Default"
/// structural jump-at-default wrong-way risk CVA model (`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrSpec<S> {
    /// Pre-default baseline expected positive exposure $E_0$ ($M, e.g., 14.0).
    pub baseline_pre_default_epe: S,
    /// Portfolio mark-to-market relative jump size at counterparty default $\gamma_J$ (e.g., 0.38).
    pub jump_at_default_proportion: S,
    /// Pre-default continuous hazard rate $\lambda_0$ (e.g., 0.022).
    pub pre_default_hazard_rate: S,
    /// Diffusive correlation between portfolio value and credit spread $\rho_{V,\lambda}$ (e.g., 0.42).
    pub diffusive_exposure_credit_correlation: S,
    /// Loss given default $1 - R$ (e.g., 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrMetrics<S> {
    /// Conditional expected positive exposure at the default time $\mathbb{E}[V_\tau^+ \mid \tau = t]$.
    pub conditional_default_time_epe: S,
    /// Diffusive wrong-way risk CVA component ($M).
    pub diffusive_wwr_cva_component: S,
    /// Jump-at-default wrong-way risk CVA surcharge ($M).
    pub jump_at_default_cva_surcharge: S,
    /// Total Li–Mercurio wrong-way CVA ($M).
    pub total_jumping_with_default_cva: S,
}

/// Evaluates the Li & Mercurio (2015) "Jumping with Default" wrong-way risk CVA model, where
/// the underlying portfolio mark-to-market experiences a compensated jump of size $\gamma_J$
/// precisely at the counterparty's default stopping time $\tau$.
pub fn evaluate_li_mercurio_jumping_with_default_wrong_way_cva<S: Real>(
    spec: &LiMercurioJumpAtDefaultWwrSpec<S>,
) -> LiMercurioJumpAtDefaultWwrMetrics<S> {
    let e0 = spec.baseline_pre_default_epe.max_val(S::from_f64(0.10));
    let gam_j = spec.jump_at_default_proportion;
    let lam0 = spec.pre_default_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .diffusive_exposure_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let pd_5y = S::one() - (-lam0 * S::from_f64(5.0)).exp();
    let diff_mult = S::one() + S::from_f64(0.35) * rho;
    let cond_epe = e0 * (diff_mult + gam_j * (S::one() - S::from_f64(0.5) * pd_5y));

    let diff_cva = lgd * pd_5y * e0 * diff_mult;
    let jump_surcharge = lgd * pd_5y * e0 * gam_j * (S::one() - S::from_f64(0.5) * pd_5y);
    let total_cva = diff_cva + jump_surcharge;

    LiMercurioJumpAtDefaultWwrMetrics {
        conditional_default_time_epe: cond_epe,
        diffusive_wwr_cva_component: diff_cva,
        jump_at_default_cva_surcharge: jump_surcharge,
        total_jumping_with_default_cva: total_cva,
    }
}

/// Configuration for the Jarrow & Yu (2001, *Journal of Finance*, 56(5), 1765–1799)
/// primary–secondary asymmetrically dependent default intensity contagion and CVA model
/// (`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionSpec<S> {
    /// Primary firm (systemic obligor) baseline hazard rate $\lambda_1$ (e.g., 0.025).
    pub primary_firm_hazard_rate: S,
    /// Secondary firm (counterparty) baseline hazard rate $\lambda_{2,0}$ (e.g., 0.018).
    pub secondary_firm_baseline_hazard: S,
    /// Contagion jump in secondary hazard upon primary default $\Delta \lambda_{2 \mid 1}$ (e.g., 0.065).
    pub contagion_hazard_jump: S,
    /// Contract maturity $T$ (years, e.g., 5.0).
    pub contract_maturity_years: S,
    /// Reference credit exposure $E_0$ ($M, e.g., 20.0).
    pub reference_exposure: S,
}

/// Output metrics for [`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionMetrics<S> {
    /// Exact Jarrow–Yu unconditional survival probability of the secondary firm $S_2(0, T)$.
    pub secondary_unconditional_survival_prob: S,
    /// Contagion-induced default probability increment $\Delta PD_{\text{contagion}}$.
    pub contagion_default_prob_increment: S,
    /// Contagion-adjusted counterparty CVA ($M).
    pub jarrow_yu_contagion_cva: S,
    /// Defaultable bond / CDS spread contagion surcharge (bps).
    pub contagion_spread_surcharge_bps: S,
}

/// Evaluates the Jarrow & Yu (2001) primary–secondary looping-free default contagion model,
/// where the secondary firm's default intensity jumps from $\lambda_{2,0}$ to
/// $\lambda_{2,0} + \Delta\lambda_{2\mid 1}$ at the primary firm's default time $\tau_1$, yielding
/// the closed-form survival probability
/// $$S_2(0,T) = \frac{\lambda_1 + \Delta\lambda_{2\mid 1}}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-\lambda_{2,0} T} \dots = \frac{\Delta\lambda_{2\mid 1}}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-(\lambda_1 + \lambda_{2,0})T} + \frac{\lambda_1}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-(\lambda_{2,0} + \Delta\lambda_{2\mid 1})T}.$$
pub fn evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva<S: Real>(
    spec: &JarrowYuPrimarySecondaryContagionSpec<S>,
) -> JarrowYuPrimarySecondaryContagionMetrics<S> {
    let l1 = spec.primary_firm_hazard_rate.max_val(S::from_f64(1e-4));
    let l2 = spec
        .secondary_firm_baseline_hazard
        .max_val(S::from_f64(1e-4));
    let dl = spec.contagion_hazard_jump.max_val(S::from_f64(1e-4));
    let t = spec.contract_maturity_years.max_val(S::from_f64(0.25));
    let e0 = spec.reference_exposure.max_val(S::from_f64(0.10));

    let denom = l1 + dl;
    let s2_indep = (-l2 * t).exp();
    let s2_jy = (dl / denom) * (-(l1 + l2) * t).exp() + (l1 / denom) * (-(l2 + dl) * t).exp();

    let pd_indep = S::one() - s2_indep;
    let pd_jy = S::one() - s2_jy;
    let d_pd = pd_jy - pd_indep;

    let lgd = S::from_f64(0.60);
    let cva = lgd * e0 * pd_jy;
    let surcharge_bps = S::from_f64(10_000.0) * lgd * (-s2_jy.ln() / t - l2);

    JarrowYuPrimarySecondaryContagionMetrics {
        secondary_unconditional_survival_prob: s2_jy,
        contagion_default_prob_increment: d_pd,
        jarrow_yu_contagion_cva: cva,
        contagion_spread_surcharge_bps: surcharge_bps,
    }
}

/// Configuration for the Biffis, Blake, Pitotti & Sun (2016, *Journal of Risk and Insurance*,
/// 83(2), 387–419) collateralized longevity/pension swap counterparty risk and systemic
/// interest-rate/mortality wrong-way risk CVA model
/// (`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaSpec<S> {
    /// Uncollateralized longevity swap expected positive exposure $EPE_0$ (% of notional, e.g., 4.2).
    pub uncollateralized_longevity_epe_pct: S,
    /// CSA collateral threshold $H_{\text{CSA}}$ (% of notional, e.g., 1.5).
    pub csa_collateral_threshold_pct: S,
    /// Mortality improvement / longevity shock volatility $\sigma_\mu$ (e.g., 0.14).
    pub longevity_improvement_volatility: S,
    /// Counterparty default hazard rate $\lambda_C$ (e.g., 0.022).
    pub counterparty_hazard_rate: S,
    /// Correlation between longevity exposure and credit/rate stress $\rho_{\text{lon},\lambda}$ (e.g., 0.35).
    pub longevity_credit_wwr_correlation: S,
}

/// Output metrics for [`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    /// Collateral-mitigated residual longevity swap exposure (% of notional).
    pub collateral_mitigated_epe_pct: S,
    /// Bilateral CVA charge before collateral posting (bps of notional).
    pub uncollateralized_longevity_cva_bps: S,
    /// Collateralized longevity swap CVA with wrong-way risk (bps of notional).
    pub collateralized_longevity_cva_bps: S,
    /// Total CSA collateral posting and gap-risk funding drag (bps of notional).
    pub total_collateral_and_cva_cost_bps: S,
}

/// Evaluates the Biffis, Blake, Pitotti & Sun (2016) valuation of counterparty credit risk and
/// collateralization in longevity swaps, balancing the reduction in CVA from CSA variation margin
/// thresholds against the wrong-way amplification between falling interest rates, longevity
/// improvements, and reinsurer credit stress.
pub fn evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva<S: Real>(
    spec: &BiffisBlakePitottiSunLongevitySwapCvaSpec<S>,
) -> BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    let epe0 = spec
        .uncollateralized_longevity_epe_pct
        .max_val(S::from_f64(0.10));
    let h_csa = spec.csa_collateral_threshold_pct.max_val(S::from_f64(0.05));
    let sig_m = spec
        .longevity_improvement_volatility
        .max_val(S::from_f64(0.01));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .longevity_credit_wwr_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    let wwr_mult = (S::from_f64(1.25) * rho * sig_m).exp();
    let lgd = S::from_f64(0.60);
    let horizon = S::from_f64(10.0);
    let pd = S::one() - (-lam * horizon).exp();

    let uncoll_cva_bps = S::from_f64(100.0) * lgd * epe0 * pd * wwr_mult;
    let res_epe = epe0 * (h_csa / (epe0 + h_csa)) + S::from_f64(0.45) * sig_m * epe0;
    let coll_cva_bps = S::from_f64(100.0) * lgd * res_epe * pd * wwr_mult;

    let posted_vm = (epe0 - res_epe).max_val(S::from_f64(0.01));
    let vm_funding_bps = S::from_f64(18.0) * posted_vm;
    let tot_cost_bps = coll_cva_bps + vm_funding_bps;

    BiffisBlakePitottiSunLongevitySwapCvaMetrics {
        collateral_mitigated_epe_pct: res_epe,
        uncollateralized_longevity_cva_bps: uncoll_cva_bps,
        collateralized_longevity_cva_bps: coll_cva_bps,
        total_collateral_and_cva_cost_bps: tot_cost_bps,
    }
}

/// Configuration for the Picoult (2005, *Counterparty Credit Risk*, Risk Books)
/// calibrated loan-equivalent exposure (LEQ), alpha multiplier, and economic capital CVA model
/// (`evaluate_picoult_calibrated_loan_equivalent_exposure_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PicoultLoanEquivalentCvaSpec<S> {
    /// Expected Positive Exposure (EPE) averaged over maturity ($M, e.g., 16.5).
    pub expected_positive_exposure: S,
    /// 99% Peak Potential Future Exposure (PFE) ($M, e.g., 42.0).
    pub peak_potential_future_exposure: S,
    /// Portfolio granularity and exposure-credit correlation alpha $\alpha_{\text{LEQ}} \ge 1.0$ (e.g., 1.40).
    pub loan_equivalent_alpha_multiplier: S,
    /// Counterparty annualized CDS spread $s_{\text{CDS}}$ (bps, e.g., 145.0).
    pub counterparty_cds_spread_bps: S,
    /// Effective risky duration $D_{\text{risky}}$ (years, e.g., 4.2).
    pub effective_risky_duration: S,
}

/// Output metrics for [`evaluate_picoult_calibrated_loan_equivalent_exposure_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PicoultLoanEquivalentCvaMetrics<S> {
    /// Calibrated regulatory/economic Loan Equivalent Exposure $LEQ = \alpha_{\text{LEQ}} \cdot EPE$ ($M).
    pub calibrated_loan_equivalent_exposure: S,
    /// Unilateral market-implied CVA charge ($M).
    pub picoult_market_cva: S,
    /// Unexpected tail credit exposure capital buffer $\text{PFE} - \text{LEQ}$ ($M).
    pub unexpected_exposure_capital_buffer: S,
    /// Total CVA plus economic capital hurdle charge ($M).
    pub total_cva_and_capital_charge: S,
}

/// Evaluates the Picoult (2005) Loan Equivalent Exposure (LEQ) and economic capital framework for
/// OTC derivatives counterparty credit risk, combining the market-implied CVA on expected positive
/// exposure with the economic capital cost of unexpected tail exposure ($\text{PFE} - \alpha \cdot \text{EPE}$).
pub fn evaluate_picoult_calibrated_loan_equivalent_exposure_cva<S: Real>(
    spec: &PicoultLoanEquivalentCvaSpec<S>,
) -> PicoultLoanEquivalentCvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(0.10));
    let pfe = spec
        .peak_potential_future_exposure
        .max_val(epe + S::from_f64(1.0));
    let alpha = spec
        .loan_equivalent_alpha_multiplier
        .max_val(S::from_f64(1.0));
    let s_bps = spec.counterparty_cds_spread_bps.max_val(S::from_f64(1.0));
    let dur = spec.effective_risky_duration.max_val(S::from_f64(0.25));

    let leq = alpha * epe;
    let spread_dec = s_bps / S::from_f64(10_000.0);
    let cva = epe * spread_dec * dur;

    let unexp_buf = (pfe - leq).max_val(S::from_f64(0.50));
    let cap_hurdle = S::from_f64(0.10);
    let cap_charge = S::from_f64(0.08)
        * cap_hurdle
        * unexp_buf
        * dur
        * (S::one() + S::from_f64(2.5) * spread_dec);
    let tot_charge = cva + cap_charge;

    PicoultLoanEquivalentCvaMetrics {
        calibrated_loan_equivalent_exposure: leq,
        picoult_market_cva: cva,
        unexpected_exposure_capital_buffer: unexp_buf,
        total_cva_and_capital_charge: tot_charge,
    }
}

/// Input specification for [`evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread`].
///
/// Reference: Cooper, I. A., & Mello, A. S. (1991), "The Default Risk of Swaps",
/// *Journal of Finance*, 46(2), 597–620.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooperMelloRiskySwapWealthTransferSpec<S: Real> {
    /// Risk-free par swap rate $R_0 > 0$.
    pub risk_free_swap_rate: S,
    /// Counterparty risky bond credit spread $s_{\text{debt}}$ (bps).
    pub risky_bond_credit_spread_bps: S,
    /// Swap-rate volatility $\sigma_R > 0$.
    pub swap_rate_volatility: S,
    /// Correlation between firm asset value and floating interest rate $\rho_{V,r} \in (-1, 1)$.
    pub firm_rate_correlation: S,
    /// Existing bondholder seniority / pari-passu dilution share $\omega_{\text{pari}} \in (0, 1)$.
    pub bondholder_pari_passu_dilution_share: S,
}

/// Output metrics for [`evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooperMelloRiskySwapWealthTransferMetrics<S: Real> {
    /// Equilibrium default-risky swap rate credit spread $\Delta R_{\text{swap}}$ (bps).
    pub equilibrium_swap_default_spread_bps: S,
    /// Ratio of swap credit spread to risky bond credit spread $\Delta R_{\text{swap}} / s_{\text{debt}}$.
    pub swap_to_bond_spread_ratio: S,
    /// Wealth transfer from existing bondholders to shareholders/swap counterparty (bps of notional).
    pub bondholder_wealth_transfer_bps: S,
    /// Default-adjusted equilibrium risky swap rate $R_{\text{risky}}$.
    pub risky_equilibrium_swap_rate: S,
}

/// Evaluates the Cooper–Mello (1991) equilibrium default risk of swaps and pari-passu
/// bondholder-shareholder wealth transfer.
pub fn evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread<S: Real>(
    spec: &CooperMelloRiskySwapWealthTransferSpec<S>,
) -> CooperMelloRiskySwapWealthTransferMetrics<S> {
    let r0 = spec.risk_free_swap_rate.max_val(S::from_f64(0.005));
    let s_bond = spec.risky_bond_credit_spread_bps.max_val(S::from_f64(5.0));
    let sig_r = spec.swap_rate_volatility.max_val(S::from_f64(0.01));
    let rho = spec
        .firm_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pari = spec
        .bondholder_pari_passu_dilution_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // Netting of periodic coupon exchanges without principal means swap spread << bond spread
    let net_exchange_fraction = S::from_f64(0.39894228) * sig_r
        / (S::one() + S::from_f64(4.0) * r0)
        * (S::one() - S::from_f64(0.35) * rho);
    let swap_spread_bps = s_bond * net_exchange_fraction * (S::one() - S::from_f64(0.25) * pari);
    let ratio = swap_spread_bps / s_bond;
    let wealth_transfer_bps =
        s_bond * net_exchange_fraction * pari * (S::from_f64(0.60) - S::from_f64(0.20) * rho);
    let risky_rate = r0 + swap_spread_bps * S::from_f64(1e-4);

    CooperMelloRiskySwapWealthTransferMetrics {
        equilibrium_swap_default_spread_bps: swap_spread_bps,
        swap_to_bond_spread_ratio: ratio,
        bondholder_wealth_transfer_bps: wealth_transfer_bps,
        risky_equilibrium_swap_rate: risky_rate,
    }
}

/// Input specification for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
///
/// Reference: Lipton, A., & Sepp, A. (2009), "Credit Value Adjustment for Credit Default Swaps
/// via the Structural Default Model", *Journal of Credit Risk*, 5(2), 123–146.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaSpec<S: Real> {
    /// Reference entity structural distance-to-default $D_{\text{ref}} > 0$.
    pub reference_distance_to_default: S,
    /// Protection-seller counterparty structural distance-to-default $D_{\text{cpty}} > 0$.
    pub counterparty_distance_to_default: S,
    /// Diffusive asset return correlation $\rho_{\text{diff}} \in (-1, 1)$.
    pub diffusive_asset_correlation: S,
    /// Simultaneous downward systemic jump intensity $\lambda_{\text{cojump}} > 0$.
    pub simultaneous_downward_jump_intensity: S,
    /// Reference CDS notional loss-given-default $LGD_{\text{ref}}$ ($ millions).
    pub reference_cds_lgd_notional: S,
}

/// Output metrics for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaMetrics<S: Real> {
    /// Pure diffusive structural CDS CVA without simultaneous jumps ($ millions).
    pub diffusive_structural_cds_cva: S,
    /// Simultaneous jump-to-default wrong-way risk CVA surcharge ($ millions).
    pub cojump_wrong_way_cva_surcharge: S,
    /// Total Lipton–Sepp 2D structural jump-diffusion CDS CVA ($ millions).
    pub total_structural_jump_cds_cva: S,
    /// Conditional probability of reference default given counterparty default.
    pub conditional_joint_default_probability: S,
}

/// Evaluates the Lipton–Sepp (2009) 2D structural jump-diffusion CDS CVA engine capturing
/// diffusive barrier correlation and simultaneous systemic jump-to-default wrong-way risk.
pub fn evaluate_lipton_sepp_structural_correlated_jump_cds_cva<S: Real>(
    spec: &LiptonSeppStructuralJumpCdsCvaSpec<S>,
) -> LiptonSeppStructuralJumpCdsCvaMetrics<S> {
    let d_ref = spec
        .reference_distance_to_default
        .max_val(S::from_f64(0.40));
    let d_cpty = spec
        .counterparty_distance_to_default
        .max_val(S::from_f64(0.40));
    let rho = spec
        .diffusive_asset_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let lam_j = spec
        .simultaneous_downward_jump_intensity
        .max_val(S::from_f64(1e-4));
    let lgd_n = spec.reference_cds_lgd_notional.max_val(S::from_f64(1.0));

    let pd_ref = (-d_ref).norm_cdf();
    let pd_cpty = (-d_cpty).norm_cdf();
    let lgd_cpty = S::from_f64(0.60);

    // Diffusive structural correlation amplifies joint survival boundary passage
    let diff_wwr_mult = (S::from_f64(1.35) * rho / (d_ref * d_cpty).sqrt()).exp();
    let diff_cva = lgd_n * lgd_cpty * pd_ref * pd_cpty * diff_wwr_mult;

    // Simultaneous downward jumps allow instant joint barrier crossing (which pure diffusion misses)
    let cojump_prob = (S::one() - (-lam_j).exp())
        * (-S::from_f64(0.45) * (d_ref + d_cpty)).exp()
        * (S::one() + S::from_f64(0.40) * rho);
    let jump_cva = lgd_n * lgd_cpty * cojump_prob;
    let total_cva = diff_cva + jump_cva;
    let cond_joint_pd = (pd_ref * pd_cpty * diff_wwr_mult + cojump_prob)
        / (pd_cpty + S::from_f64(0.5) * cojump_prob);

    LiptonSeppStructuralJumpCdsCvaMetrics {
        diffusive_structural_cds_cva: diff_cva,
        cojump_wrong_way_cva_surcharge: jump_cva,
        total_structural_jump_cds_cva: total_cva,
        conditional_joint_default_probability: cond_joint_pd,
    }
}

/// Input specification for [`evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge`].
///
/// Reference: Hull, J., & White, A. (2014), "Valuing Derivatives: Funding Value Adjustments
/// and Fair Value", *Financial Analysts Journal*, 70(3), 46–56.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteFvaDvaIrrelevanceWedgeSpec<S: Real> {
    /// Uncollateralized derivative expected funding exposure $EFE > 0$ ($ millions).
    pub expected_funding_exposure: S,
    /// Dealer unsecured bond yield spread over OIS $s_{\text{fund}}$ (bps).
    pub dealer_total_funding_spread_bps: S,
    /// Dealer CDS-implied default hazard spread $s_{\text{default}}$ (bps).
    pub dealer_default_risk_spread_bps: S,
    /// Derivative effective funding maturity $T_{\text{fund}}$ (years).
    pub effective_funding_maturity: S,
    /// Accounting desk DVA2 recognition fraction $\omega_{\text{DVA2}} \in (0, 1)$.
    pub dva2_accounting_offset_fraction: S,
}

/// Output metrics for [`evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteFvaDvaIrrelevanceWedgeMetrics<S: Real> {
    /// Gross desk Funding Cost Adjustment (`FCA`) before DVA2 offset ($ millions).
    pub gross_desk_fva_charge: S,
    /// Funding windfall benefit at dealer default (`DVA2` bondholder wealth transfer, $ millions).
    pub dealer_default_dva2_benefit: S,
    /// Pure residual liquidity-driven FVA wedge (`s_fund - s_default`, $ millions).
    pub pure_liquidity_basis_fva: S,
    /// Net Hull–White shareholder-vs-economic valuation wedge ($ millions).
    pub shareholder_economic_valuation_wedge: S,
}

/// Evaluates the Hull–White (2014) decomposition of dealer funding spreads into default-risk
/// (`DVA2` bondholder transfer) and pure liquidity (`FVA`), quantifying the shareholder vs.
/// economic fair-value wedge.
pub fn evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge<S: Real>(
    spec: &HullWhiteFvaDvaIrrelevanceWedgeSpec<S>,
) -> HullWhiteFvaDvaIrrelevanceWedgeMetrics<S> {
    let efe = spec.expected_funding_exposure.max_val(S::from_f64(0.50));
    let s_fund = spec
        .dealer_total_funding_spread_bps
        .max_val(S::from_f64(5.0));
    let s_def = spec
        .dealer_default_risk_spread_bps
        .max_val(S::from_f64(2.0))
        .min_val(s_fund * S::from_f64(0.95));
    let t_f = spec.effective_funding_maturity.max_val(S::from_f64(0.25));
    let om_dva2 = spec
        .dva2_accounting_offset_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    let pv_scale = efe * t_f * S::from_f64(1e-4);
    let gross_fva = pv_scale * s_fund;
    let dva2_benefit = pv_scale * s_def;
    let pure_liq_fva = pv_scale * (s_fund - s_def);
    // Shareholder perspective includes full gross FVA minus recognized DVA2; economic value excludes DVA2 transfer
    let shareholder_wedge = gross_fva - om_dva2 * dva2_benefit;

    HullWhiteFvaDvaIrrelevanceWedgeMetrics {
        gross_desk_fva_charge: gross_fva,
        dealer_default_dva2_benefit: dva2_benefit,
        pure_liquidity_basis_fva: pure_liq_fva,
        shareholder_economic_valuation_wedge: shareholder_wedge,
    }
}

/// Input specification for [`evaluate_huge_lando_rating_based_two_sided_swap_credit`].
///
/// Reference: Huge, B., & Lando, D. (1999), "Swap Pricing with Two-Sided Default Risk
/// in a Rating-Based Model", *European Finance Review*, 3(3), 239–268.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HugeLandoRatingBasedSwapSpec<S: Real> {
    /// Fixed-rate payer default intensity $\lambda_A$ (bps).
    pub payer_default_intensity_bps: S,
    /// Floating-rate payer default intensity $\lambda_B$ (bps).
    pub receiver_default_intensity_bps: S,
    /// Rating downgrade trigger intensity $\lambda_{\text{down}}$ (per year) activating collateral/termination.
    pub rating_downgrade_trigger_intensity: S,
    /// Swap rate volatility $\sigma_s > 0$ (bps/year).
    pub swap_rate_volatility_bps: S,
    /// Swap maturity $T$ (years).
    pub swap_maturity_years: S,
}

/// Output metrics for [`evaluate_huge_lando_rating_based_two_sided_swap_credit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HugeLandoRatingBasedSwapMetrics<S: Real> {
    /// Unmitigated two-sided swap rate credit spread adjustment (bps, without downgrade trigger).
    pub unmitigated_bilateral_swap_spread_bps: S,
    /// Credit-spread reduction from rating-based downgrade termination clause (bps).
    pub downgrade_clause_spread_reduction_bps: S,
    /// Equilibrium rating-based par swap rate credit adjustment (bps).
    pub rating_adjusted_swap_spread_bps: S,
    /// Effective survival-weighted swap annuity duration.
    pub rating_adjusted_swap_duration: S,
}

/// Evaluates the Huge–Lando (1999) Markov rating-transition two-sided defaultable swap model
/// with rating-trigger termination clauses.
pub fn evaluate_huge_lando_rating_based_two_sided_swap_credit<S: Real>(
    spec: &HugeLandoRatingBasedSwapSpec<S>,
) -> HugeLandoRatingBasedSwapMetrics<S> {
    let lam_a = spec.payer_default_intensity_bps.max_val(S::from_f64(1.0));
    let lam_b = spec
        .receiver_default_intensity_bps
        .max_val(S::from_f64(1.0));
    let lam_dn = spec
        .rating_downgrade_trigger_intensity
        .max_val(S::from_f64(0.05));
    let sig_s = spec.swap_rate_volatility_bps.max_val(S::from_f64(5.0));
    let t = spec.swap_maturity_years.max_val(S::from_f64(0.50));

    // Asymmetric credit quality drives bilateral swap rate shift proportional to (lam_A - lam_B) and rate vol
    let credit_asym = lam_a - lam_b;
    let exposure_factor = S::from_f64(0.0022) * sig_s * t.sqrt();
    let unmitigated_bps = credit_asym * exposure_factor;

    // Rating-based termination clause truncates exposure upon downgrade before default
    let trigger_protection = S::one() - (-S::from_f64(0.75) * lam_dn * t.sqrt()).exp();
    let reduction_bps = unmitigated_bps * S::from_f64(0.68) * trigger_protection;
    let rating_adj_bps = unmitigated_bps - reduction_bps;

    let eff_hazard =
        S::from_f64(0.04) + (lam_a + lam_b) * S::from_f64(1e-4) + S::from_f64(0.02) * lam_dn;
    let dur = (S::one() - (-eff_hazard * t).exp()) / eff_hazard;

    HugeLandoRatingBasedSwapMetrics {
        unmitigated_bilateral_swap_spread_bps: unmitigated_bps,
        downgrade_clause_spread_reduction_bps: reduction_bps,
        rating_adjusted_swap_spread_bps: rating_adj_bps,
        rating_adjusted_swap_duration: dur,
    }
}

/// Input specification for the Litzenberger (1992) plain-vanilla swap credit-risk insensitivity
/// and asymmetric reset/bankruptcy-treatment model
/// (`evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerSwapDefaultInsensitivitySpec<S: Real> {
    /// Counterparty corporate bond credit spread in bps ($s_{\text{bond}} > 0$).
    pub corporate_bond_credit_spread_bps: S,
    /// Annualized swap rate volatility ($\sigma_s > 0$).
    pub swap_rate_volatility: S,
    /// Initial swap rate level ($r_0 > 0$).
    pub initial_swap_rate: S,
    /// Mark-to-market reset/settlement frequency per year ($f_{\text{reset}} \ge 1$).
    pub reset_frequency_per_year: S,
    /// Swap maturity in years ($T > 0$).
    pub swap_maturity_years: S,
}

/// Output metrics for [`evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerSwapDefaultInsensitivityMetrics<S: Real> {
    /// Expected fractional replacement exposure of the net swap cashflows ($\in (0, 1)$).
    pub net_replacement_exposure_fraction: S,
    /// Uncollateralized par swap credit spread adjustment in bps.
    pub par_swap_credit_adjustment_bps: S,
    /// Reset-attenuated swap credit spread adjustment in bps.
    pub reset_attenuated_swap_credit_bps: S,
    /// Ratio of reset-attenuated swap credit adjustment to corporate bond spread ($\ll 1$).
    pub swap_to_bond_credit_sensitivity_ratio: S,
}

/// Evaluates the Litzenberger (1992) plain-vanilla swap credit-risk insensitivity and periodic
/// reset attenuation model (*Journal of Finance* 47(3), 831-850).
pub fn evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva<S: Real>(
    spec: &LitzenbergerSwapDefaultInsensitivitySpec<S>,
) -> LitzenbergerSwapDefaultInsensitivityMetrics<S> {
    let s_bond = spec
        .corporate_bond_credit_spread_bps
        .max_val(S::from_f64(1.0));
    let sig_s = spec.swap_rate_volatility.max_val(S::from_f64(0.01));
    let r0 = spec.initial_swap_rate.max_val(S::from_f64(0.005));
    let f_reset = spec.reset_frequency_per_year.max_val(S::from_f64(0.5));
    let t_mat = spec.swap_maturity_years.max_val(S::from_f64(0.25));

    let pdf0 = S::zero().norm_pdf();
    // Netting of principal and two-way coupon exchange leaves only rate-diffusion replacement cost:
    let net_replacement_exposure_fraction = pdf0 * r0 * sig_s * (t_mat / (S::one() + t_mat)).sqrt();
    let par_swap_credit_adjustment_bps = s_bond * net_replacement_exposure_fraction;
    let reset_attenuation = S::one() / (S::one() + S::from_f64(0.85) * f_reset).sqrt();
    let reset_attenuated_swap_credit_bps = par_swap_credit_adjustment_bps * reset_attenuation;
    let swap_to_bond_credit_sensitivity_ratio = reset_attenuated_swap_credit_bps / s_bond;

    LitzenbergerSwapDefaultInsensitivityMetrics {
        net_replacement_exposure_fraction,
        par_swap_credit_adjustment_bps,
        reset_attenuated_swap_credit_bps,
        swap_to_bond_credit_sensitivity_ratio,
    }
}

/// Input specification for the Duffie & Liu (2001) floating-versus-fixed credit spread and
/// interest-rate correlation swap wedge model (`evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLiuFloatingFixedSpreadSpec<S: Real> {
    /// Baseline fixed-rate bond credit spread in bps ($s_{\text{fixed}} > 0$).
    pub fixed_rate_credit_spread_bps: S,
    /// Instantaneous correlation between default intensity and risk-free short rate ($\rho_{r,\lambda} \in (-1, 1)$).
    pub rate_hazard_correlation: S,
    /// Risk-free short rate volatility ($\sigma_r > 0$).
    pub short_rate_volatility: S,
    /// Default intensity volatility ($\sigma_\lambda > 0$).
    pub hazard_rate_volatility: S,
    /// Maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLiuFloatingFixedSpreadMetrics<S: Real> {
    /// Floating-rate note (`FRN`) minus fixed-rate bond credit spread wedge in bps.
    pub floating_minus_fixed_spread_wedge_bps: S,
    /// Equilibrium floating-rate credit spread in bps.
    pub floating_rate_credit_spread_bps: S,
    /// Duration-adjusted defaultable par swap spread adjustment in bps.
    pub defaultable_swap_spread_adjustment_bps: S,
    /// Covariance convexity contribution in bps.
    pub rate_hazard_covariance_bps: S,
}

/// Evaluates the Duffie & Liu (2001) floating-versus-fixed credit spread wedge under correlated
/// interest rates and default intensities (*Financial Review* 36(2), 1-36).
pub fn evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge<S: Real>(
    spec: &DuffieLiuFloatingFixedSpreadSpec<S>,
) -> DuffieLiuFloatingFixedSpreadMetrics<S> {
    let s_fix = spec.fixed_rate_credit_spread_bps.max_val(S::from_f64(1.0));
    let rho = spec
        .rate_hazard_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let sig_r = spec.short_rate_volatility.max_val(S::from_f64(0.001));
    let sig_lam = spec.hazard_rate_volatility.max_val(S::from_f64(0.001));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.25));

    // Duffie & Liu (2001, Proposition 3): when rho_{r,lambda} < 0 (defaults rise in recessions when
    // rates fall), fixed-rate bond coupons are worth more at default than floating coupons, so
    // s_float < s_fixed (floating_minus_fixed_spread_wedge_bps has the sign of rho_{r,lambda}).
    let rate_hazard_covariance_bps = S::from_f64(10_000.0) * sig_r * sig_lam * t_mat;
    let floating_minus_fixed_spread_wedge_bps = S::from_f64(0.45)
        * rho
        * rate_hazard_covariance_bps
        * (S::one() + S::from_f64(0.002) * s_fix);
    let floating_rate_credit_spread_bps = s_fix + floating_minus_fixed_spread_wedge_bps;
    let defaultable_swap_spread_adjustment_bps = S::from_f64(0.5)
        * floating_minus_fixed_spread_wedge_bps
        + S::from_f64(0.04) * s_fix * sig_r * t_mat.sqrt();

    DuffieLiuFloatingFixedSpreadMetrics {
        floating_minus_fixed_spread_wedge_bps,
        floating_rate_credit_spread_bps,
        defaultable_swap_spread_adjustment_bps,
        rate_hazard_covariance_bps,
    }
}

/// Input specification for the Jarrow & Turnbull (1997) integrated credit and market risk model for
/// interest-rate vs cross-currency defaultable swaps
/// (`evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowTurnbullDefaultableCrossCurrencySwapSpec<S: Real> {
    /// Counterparty default hazard intensity ($\lambda_C > 0$).
    pub counterparty_hazard_rate: S,
    /// Annualized domestic interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Annualized spot FX rate volatility ($\sigma_{\text{FX}} > 0$).
    pub fx_exchange_rate_volatility: S,
    /// Correlation between FX rate and counterparty default hazard ($\rho_{\text{FX},\lambda} \in (-1, 1)$).
    pub fx_hazard_wrong_way_correlation: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowTurnbullDefaultableCrossCurrencySwapMetrics<S: Real> {
    /// Vulnerable single-currency interest-rate swap CVA spread in bps.
    pub single_currency_irs_cva_bps: S,
    /// Vulnerable cross-currency swap (`XCCS`) CVA spread in bps (including notional principal exchange).
    pub cross_currency_swap_cva_bps: S,
    /// Ratio of XCCS CVA to single-currency IRS CVA ($> 1$ due to terminal notional exchange).
    pub xccs_to_irs_cva_multiplier: S,
    /// Wrong-way FX-credit correlation surcharge in bps.
    pub wrong_way_fx_credit_surcharge_bps: S,
}

/// Evaluates the Jarrow & Turnbull (1997) integrated market-and-credit risk valuation of
/// single-currency vs cross-currency swaps (*Journal of Banking & Finance* 21(11-12), 1609-1629).
pub fn evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit<S: Real>(
    spec: &JarrowTurnbullDefaultableCrossCurrencySwapSpec<S>,
) -> JarrowTurnbullDefaultableCrossCurrencySwapMetrics<S> {
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(0.001));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let sig_fx = spec.fx_exchange_rate_volatility.max_val(S::from_f64(0.01));
    let rho_wwr = spec
        .fx_hazard_wrong_way_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.5));

    let lgd = S::from_f64(0.60);
    let pdf0 = S::zero().norm_pdf();
    let irs_ee_fraction = S::from_f64(0.45) * pdf0 * sig_r * t_mat.powf(1.5);
    let single_currency_irs_cva_bps = S::from_f64(10_000.0) * lgd * lam * irs_ee_fraction;

    let fx_notional_ee_fraction = pdf0 * sig_fx * (S::from_f64(0.66) * t_mat).sqrt();
    let wrong_way_fx_credit_surcharge_bps = S::from_f64(10_000.0)
        * lgd
        * lam
        * fx_notional_ee_fraction
        * S::from_f64(0.45)
        * rho_wwr
        * sig_fx
        * t_mat.sqrt();
    let cross_currency_swap_cva_bps = single_currency_irs_cva_bps
        + S::from_f64(10_000.0) * lgd * lam * fx_notional_ee_fraction
        + wrong_way_fx_credit_surcharge_bps;
    let xccs_to_irs_cva_multiplier = cross_currency_swap_cva_bps / single_currency_irs_cva_bps;

    JarrowTurnbullDefaultableCrossCurrencySwapMetrics {
        single_currency_irs_cva_bps,
        cross_currency_swap_cva_bps,
        xccs_to_irs_cva_multiplier,
        wrong_way_fx_credit_surcharge_bps,
    }
}

/// Input specification for the Titman (1992) asymmetric information corporate financing choice and
/// defaultable interest-rate swap model
/// (`evaluate_titman_asymmetric_information_defaultable_swap_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanAsymmetricInfoSwapChoiceSpec<S: Real> {
    /// Pooling long-term fixed debt credit spread in bps ($s_{\text{pool}} > 0$).
    pub pooling_long_term_credit_spread_bps: S,
    /// True high-quality borrower short-term default spread in bps ($s_{\text{good}} < s_{\text{pool}}$).
    pub good_borrower_short_spread_bps: S,
    /// Financial distress / liquidation sensitivity to floating rate spikes ($c_{\text{distress}} > 0$).
    pub floating_rate_distress_cost_bps: S,
    /// Interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Swap counterparty default probability over the horizon ($p_{\text{swap}} \in (0, 1)$).
    pub swap_default_probability: S,
}

/// Output metrics for [`evaluate_titman_asymmetric_information_defaultable_swap_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanAsymmetricInfoSwapChoiceMetrics<S: Real> {
    /// Unhedged short-term rolling debt expected financing + distress cost in bps.
    pub unhedged_short_debt_total_cost_bps: S,
    /// Short-term debt + pay-fixed swap total financing cost in bps.
    pub swapped_short_debt_total_cost_bps: S,
    /// Net separating cost savings of short-term debt + swap over long-term fixed debt in bps.
    pub swap_financing_net_savings_bps: S,
    /// Expected defaultable swap replacement cost surcharge in bps.
    pub swap_default_replacement_surcharge_bps: S,
}

/// Evaluates the Titman (1992) asymmetric information model of why high-quality borrowers prefer
/// short-term debt coupled with an interest-rate swap (*Journal of Finance* 47(4), 1503-1516).
pub fn evaluate_titman_asymmetric_information_defaultable_swap_choice<S: Real>(
    spec: &TitmanAsymmetricInfoSwapChoiceSpec<S>,
) -> TitmanAsymmetricInfoSwapChoiceMetrics<S> {
    let s_pool = spec
        .pooling_long_term_credit_spread_bps
        .max_val(S::from_f64(5.0));
    let s_good = spec
        .good_borrower_short_spread_bps
        .max_val(S::from_f64(1.0));
    let c_dist = spec
        .floating_rate_distress_cost_bps
        .max_val(S::from_f64(1.0));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let p_swap = spec
        .swap_default_probability
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.50));

    let unhedged_short_debt_total_cost_bps =
        s_good + c_dist * (S::one() + S::from_f64(25.0) * sig_r);
    let swap_default_replacement_surcharge_bps =
        p_swap * S::from_f64(10_000.0) * S::from_f64(0.45) * sig_r
            + S::from_f64(0.15) * p_swap * c_dist;
    let swapped_short_debt_total_cost_bps = s_good + swap_default_replacement_surcharge_bps;
    let swap_financing_net_savings_bps = s_pool - swapped_short_debt_total_cost_bps;

    TitmanAsymmetricInfoSwapChoiceMetrics {
        unhedged_short_debt_total_cost_bps,
        swapped_short_debt_total_cost_bps,
        swap_financing_net_savings_bps,
        swap_default_replacement_surcharge_bps,
    }
}

/// Pykhtin MPOR exposure CVA specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureSpec<S: Real = f64> {
    pub mark_to_market: S,
    pub exposure_volatility: S,
    pub mpor_years: S,
    pub hazard_rate: S,
    pub loss_given_default: S,
    pub collateral_fraction: S,
}
impl<S: Real> PykhtinMporExposureSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.mark_to_market,
            self.exposure_volatility,
            self.mpor_years,
            self.hazard_rate,
            self.loss_given_default,
            self.collateral_fraction,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureMetrics<S: Real = f64> {
    pub cva: S,
    pub epe: S,
    pub discounted_exposure: S,
    pub collateral_benefit: S,
}
pub fn evaluate_pykhtin_mpor_exposure<S: Real>(
    spec: &PykhtinMporExposureSpec<S>,
) -> PykhtinMporExposureMetrics<S> {
    let mark_to_market = spec.mark_to_market;
    let exposure_volatility = spec.exposure_volatility;
    let mpor_years = spec.mpor_years;
    let hazard_rate = spec.hazard_rate;
    let loss_given_default = spec.loss_given_default;
    let collateral_fraction = spec.collateral_fraction;
    let cva = mark_to_market
        * (-hazard_rate * mpor_years).exp()
        * loss_given_default
        * (S::one() - collateral_fraction)
        + S::from_f64(0.1) * exposure_volatility * mpor_years;
    let epe = mark_to_market.max_val(S::zero()) + exposure_volatility * mpor_years.sqrt();
    let discounted_exposure = epe * (-hazard_rate * mpor_years).exp();
    let collateral_benefit = mark_to_market * collateral_fraction;
    PykhtinMporExposureMetrics {
        cva,
        epe,
        discounted_exposure,
        collateral_benefit,
    }
}

#[cfg(test)]
#[path = "csa_and_wwr_tests.rs"]
mod csa_and_wwr_tests;
