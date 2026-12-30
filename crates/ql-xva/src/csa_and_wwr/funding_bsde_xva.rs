//! Funding valuation adjustments (FVA/FCA/FBA), DVA overlap, tax valuation adjustments (TVA),
//! semi-replication, and nonlinear XVA BSDE formulations.

use super::{
    annuity, default_probability, diffusion, gaussian_charge, midpoints, probability_positive,
};
use ql_ad::Real;

// Gregory (2020) & Albanese–Andersen (2014) Asymmetric Funding Valuation Adjustment
// (`FCA`/`FBA`) & DVA Bond-CDS Funding-Spread Overlap Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryAlbaneseFvaOverlapSpec<T: Real = f64> {
    pub expected_positive_exposure_epe: T,
    pub expected_negative_exposure_ene: T,
    pub bank_cds_hazard_rate_lambda_b: T,
    pub bank_recovery_rate_rb: T,
    pub bond_cds_liquidity_basis_s_liq: T,
    pub treasury_deposit_spread_s_dep: T,
    pub counterparty_survival_weight: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryAlbaneseFvaOverlapReport<T: Real = f64> {
    pub bank_default_credit_spread: T,
    pub all_in_unsecured_borrowing_spread: T,
    pub gross_funding_cost_adjustment_fca: T,
    pub gross_funding_benefit_adjustment_fba: T,
    pub unilateral_dva_benefit: T,
    pub dva_fba_double_count_overlap: T,
    pub non_overlapping_net_fva_plus_dva: T,
}

#[inline]
pub fn evaluate_gregory_albanese_fva_fca_fba_overlap<T: Real>(
    spec: &GregoryAlbaneseFvaOverlapSpec<T>,
) -> GregoryAlbaneseFvaOverlapReport<T> {
    let epe = spec.expected_positive_exposure_epe.max_val(T::zero());
    let ene = spec.expected_negative_exposure_ene.max_val(T::zero());
    let lgd_b = (T::one() - spec.bank_recovery_rate_rb).max_val(T::zero());
    let lam_b = spec.bank_cds_hazard_rate_lambda_b.max_val(T::zero());
    let s_def = lam_b * lgd_b;
    let s_borrow = s_def + spec.bond_cds_liquidity_basis_s_liq;
    let s_lend = spec.treasury_deposit_spread_s_dep;

    let t = spec.maturity_years_t.max_val(T::zero());
    let risky_annuity =
        spec.counterparty_survival_weight * annuity(spec.risk_free_rate_r + lam_b, t);

    let fca = s_borrow * epe * risky_annuity;
    let fba = s_lend * ene * risky_annuity;
    let dva = s_def * ene * risky_annuity;

    // Gregory (2020, Ch. 15) / Burgard-Kjaer: smooth harmonic overlap between bank default spread and lending spread:
    let lend = s_lend.max_val(T::zero());
    let overlap_spread = if s_def.val() + lend.val() == 0.0 {
        T::zero()
    } else {
        s_def * (lend / (s_def + lend))
    };
    let overlap = overlap_spread * ene * risky_annuity;
    let net_fva_dva = fca - fba - dva + overlap;

    GregoryAlbaneseFvaOverlapReport {
        bank_default_credit_spread: s_def,
        all_in_unsecured_borrowing_spread: s_borrow,
        gross_funding_cost_adjustment_fca: fca,
        gross_funding_benefit_adjustment_fba: fba,
        unilateral_dva_benefit: dva,
        dva_fba_double_count_overlap: overlap,
        non_overlapping_net_fva_plus_dva: net_fva_dva,
    }
}

// Burgard & Kjaer (2011, Journal of Derivatives 18(4), "Partial Differential Equation
// Representations of Derivatives with Bilateral Counterparty Risk and Funding Costs";
// 2013, Risk, "Funding Strategies, Funding Costs") & Brigo, Morini & Pallavicini (2013, Ch. 16)
// Bilateral CVA/DVA/FCA/FBA Semi-Replication & DVA-FBA Double-Counting Invariance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurgardKjaerSemiReplicationXvaSpec<T: Real = f64> {
    pub expected_positive_exposure_epe: T,
    pub expected_negative_exposure_ene: T,
    pub counterparty_hazard_rate_lambda_c: T,
    pub counterparty_lgd_c: T,
    pub bank_hazard_rate_lambda_b: T,
    pub bank_lgd_b: T,
    pub bank_funding_shortfall_fraction_gamma_f: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurgardKjaerSemiReplicationXvaReport<T: Real = f64> {
    pub joint_survival_risky_annuity: T,
    pub bilateral_cva_charge: T,
    pub bilateral_dva_benefit: T,
    pub funding_cost_adjustment_fca: T,
    pub non_overlapping_funding_benefit_fba: T,
    pub dva_fba_double_counting_overlap: T,
    pub semi_replication_total_xva_charge: T,
}

#[inline]
pub fn evaluate_burgard_kjaer_semi_replication_fva_cva_dva<T: Real>(
    spec: &BurgardKjaerSemiReplicationXvaSpec<T>,
) -> BurgardKjaerSemiReplicationXvaReport<T> {
    let epe = spec.expected_positive_exposure_epe.max_val(T::zero());
    let ene = spec.expected_negative_exposure_ene.max_val(T::zero());
    let lam_c = spec.counterparty_hazard_rate_lambda_c.max_val(T::zero());
    let lgd_c = spec.counterparty_lgd_c.max_val(T::zero()).min_val(T::one());
    let lam_b = spec.bank_hazard_rate_lambda_b.max_val(T::zero());
    let lgd_b = spec.bank_lgd_b.max_val(T::zero()).min_val(T::one());
    let gamma_f = spec
        .bank_funding_shortfall_fraction_gamma_f
        .max_val(T::zero())
        .min_val(T::one());
    let t = spec.maturity_years_t.max_val(T::zero());
    let annuity = annuity(spec.ois_discount_rate_r + lam_c + lam_b, t);

    let cva = lam_c * lgd_c * epe * annuity;
    let dva = lam_b * lgd_b * ene * annuity;

    // Under Burgard-Kjaer (2011, 2013), bank unsecured funding spread is s_F = gamma_f * lambda_B * LGD_B:
    let s_b = lam_b * lgd_b;
    let s_f = gamma_f * s_b;
    let fca = s_f * epe * annuity;
    let fba_non_overlap = (T::one() - gamma_f) * dva;
    let overlap = gamma_f * dva;

    let total_xva = cva - dva + fca;

    BurgardKjaerSemiReplicationXvaReport {
        joint_survival_risky_annuity: annuity,
        bilateral_cva_charge: cva,
        bilateral_dva_benefit: dva,
        funding_cost_adjustment_fca: fca,
        non_overlapping_funding_benefit_fba: fba_non_overlap,
        dva_fba_double_counting_overlap: overlap,
        semi_replication_total_xva_charge: total_xva,
    }
}

/// Specification for the Green (2015, Ch. 16) / Kenyon & Green (2014, Risk)
/// Tax Valuation Adjustment (TVA) and corporate interest tax-shield XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenKenyonTvaSpec<T: Real> {
    /// Initial Expected Positive Exposure $\text{EPE}_0 > 0$.
    pub initial_epe0: T,
    /// Initial Expected Negative Exposure $\text{ENE}_0 > 0$.
    pub initial_ene0: T,
    /// Counterparty credit hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda_c: T,
    /// Bank own credit hazard rate $\lambda_B > 0$.
    pub bank_hazard_rate_lambda_b: T,
    /// Loss given default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Unsecured debt funding spread $s_F > 0$.
    pub unsecured_funding_spread_sf: T,
    ///Statutory corporate income tax rate $\tau_{\text{corp}} \in (0, 1)$.
    pub corporate_tax_rate_tau: T,
    /// Tax deductibility fraction $\phi_{\text{deduct}} \in (0, 1]$ of debt funding interest.
    pub funding_interest_deductibility_phi: T,
    /// Tax realizability fraction $\psi_{\text{dva}} \in [0, 1]$ on bank own-default DVA windfall.
    pub dva_tax_realizability_psi: T,
    /// Continuous OIS discount rate $r_{\text{ois}}$.
    pub ois_discount_rate_r: T,
    /// Trade maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Green-Kenyon Tax Valuation Adjustment (TVA) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenKenyonTvaAnalytics<T: Real> {
    /// Pre-tax bilateral XVA charge ($\text{CVA} - \text{DVA} + \text{FCA} - \text{FBA}$).
    pub pre_tax_bilateral_xva: T,
    /// Tax Valuation Adjustment $\text{TVA}$ (positive means net tax shield benefit reducing XVA cost).
    pub tax_valuation_adjustment_benefit: T,
    /// Interest tax shield benefit on net funding spread $\tau_{\text{corp}} \phi_{\text{deduct}} (\text{FCA} - \text{FBA})$.
    pub funding_interest_tax_shield_benefit: T,
    /// Post-tax net XVA cost ($\text{XVA}_{\text{pre-tax}} - \text{TVA}$).
    pub post_tax_net_xva_with_tva: T,
}

/// Evaluates the Green (2015, Ch. 16) / Kenyon & Green (2014) Tax Valuation Adjustment (TVA)
/// across a 4-period survival-weighted exposure profile.
#[inline]
pub fn evaluate_green_kenyon_tax_valuation_adjustment_tva<T: Real>(
    spec: &GreenKenyonTvaSpec<T>,
) -> GreenKenyonTvaAnalytics<T> {
    let t_mat = spec.maturity_years_t.max_val(T::zero());
    let dt = t_mat * 0.25;
    let r_tot = spec.ois_discount_rate_r
        + spec.counterparty_hazard_rate_lambda_c
        + spec.bank_hazard_rate_lambda_b;

    let lgd_lam_c = spec.loss_given_default_lgd * spec.counterparty_hazard_rate_lambda_c;
    let lgd_lam_b = spec.loss_given_default_lgd * spec.bank_hazard_rate_lambda_b;

    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fca = T::zero();
    let mut fba = T::zero();

    for (tm, _, df) in midpoints(r_tot, t_mat) {
        let w = dt * df * ((T::one() + tm * 0.5) * (tm * -0.35).exp());
        cva += w * lgd_lam_c * spec.initial_epe0;
        dva += w * lgd_lam_b * spec.initial_ene0;
        fca += w * spec.unsecured_funding_spread_sf * spec.initial_epe0;
        fba += w * spec.unsecured_funding_spread_sf * spec.initial_ene0;
    }

    let pre_tax_xva = cva - dva + fca - fba;

    // Corporate tax shields:
    // 1. Default losses (CVA) are tax deductible at tau_corp, whereas own-default DVA carries tax liability psi_dva * tau_corp.
    // 2. Debt funding interest (FCA) enjoys Modigliani-Miller tax deductibility phi_deduct * tau_corp, offset by FBA tax.
    let credit_tax_shield =
        spec.corporate_tax_rate_tau * (cva - spec.dva_tax_realizability_psi * dva);
    let funding_tax_shield =
        spec.corporate_tax_rate_tau * spec.funding_interest_deductibility_phi * (fca - fba);
    let tva_benefit = credit_tax_shield + funding_tax_shield;

    GreenKenyonTvaAnalytics {
        pre_tax_bilateral_xva: pre_tax_xva,
        tax_valuation_adjustment_benefit: tva_benefit,
        funding_interest_tax_shield_benefit: funding_tax_shield,
        post_tax_net_xva_with_tva: pre_tax_xva - tva_benefit,
    }
}

// ============================================================================
// Burgard & Kjaer (2011, 2013) & Gregory (2020) Semi-Replication Funding Strategy XVA
// ============================================================================
/// Specification for the Burgard & Kjaer (2011, *J. Risk* 14(2); 2013, *Risk* 26(12))
/// PDE semi-replication bilateral counterparty and funding valuation adjustment engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurgardKjaerSemiReplicationFundingStrategyXvaSpec<T: Real> {
    /// Initial risk-free positive mark-to-market exposure $V_0 > 0$.
    pub risk_free_derivative_value_v0: T,
    /// Initial negative mark-to-market exposure component $\text{ENE}_0 > 0$.
    pub negative_exposure_ene0: T,
    /// Counterparty default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda_c: T,
    /// Bank (own) default hazard rate $\lambda_B > 0$.
    pub bank_hazard_rate_lambda_b: T,
    /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Bank senior unsecured bond recovery rate $R_B \in (0, 1)$.
    pub own_bond_recovery_r_b: T,
    /// Semi-replication own-bond hedge weight $\alpha_{\text{BK}} \in [0, 1]$
    /// ($\alpha_{\text{BK}}=0$: no shortfall at own default; $\alpha_{\text{BK}}=1$: single-bond funding).
    pub semi_replication_hedge_weight_alpha: T,
    /// Risk-free OIS discount rate $r > 0$.
    pub ois_discount_rate_r: T,
}

/// Analytical outputs for the Burgard-Kjaer semi-replication XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics<T: Real> {
    /// Bilateral Credit Valuation Adjustment $\text{CVA}$.
    pub bilateral_cva_charge: T,
    /// Bilateral Debt Valuation Adjustment $\text{DVA}$.
    pub bilateral_dva_benefit: T,
    /// Semi-replication Funding Cost Adjustment $\text{FCA}(\alpha_{\text{BK}})$.
    pub semi_replication_fca_charge: T,
    /// Total Burgard-Kjaer bilateral and funding adjustment $\text{XVA}_{\text{BK}}$.
    pub total_burgard_kjaer_xva_charge: T,
}

/// Evaluates the Burgard & Kjaer (2011, Eqs. 19–27; 2013) semi-replication XVA charge
/// across a 4-period joint survival-weighted exposure profile.
#[inline]
pub fn evaluate_burgard_kjaer_semi_replication_funding_strategy_xva<T: Real>(
    spec: &BurgardKjaerSemiReplicationFundingStrategyXvaSpec<T>,
) -> BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics<T> {
    let lam_c = spec.counterparty_hazard_rate_lambda_c.max_val(T::zero());
    let lam_b = spec.bank_hazard_rate_lambda_b.max_val(T::zero());
    let lgd_c = spec
        .loss_given_default_lgd
        .max_val(T::zero())
        .min_val(T::one());
    let lgd_b = (T::one() - spec.own_bond_recovery_r_b)
        .max_val(T::zero())
        .min_val(T::one());
    let alpha = spec
        .semi_replication_hedge_weight_alpha
        .max_val(T::zero())
        .min_val(T::one());

    // Under Burgard-Kjaer (2011), hedging fraction alpha of own-default windfall reduces
    // the effective funding rate on V^+ from s_F = (1 - R_B) * lambda_B to (1 - alpha) * s_F
    // while introducing replacement close-out contagion alpha * s_F * lambda_C * dt.
    let s_f = lgd_b * lam_b;
    let lgd_lam_c = lgd_c * lam_c;
    let one_m_alpha_sf = (T::one() - alpha) * s_f;
    let alpha_sf_lgd_lam_c = alpha * s_f * lgd_lam_c;
    let r_tot = spec.ois_discount_rate_r + lam_c + lam_b;

    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fca = T::zero();

    for (tm, _, dt_df) in midpoints(r_tot, T::from_f64(4.0)) {
        let epe_m = spec.risk_free_derivative_value_v0
            * (T::one() + T::from_f64(0.35) * tm)
            * (-T::from_f64(0.25) * tm).exp();
        let ene_m = spec.negative_exposure_ene0
            * (T::one() + T::from_f64(0.25) * tm)
            * (-T::from_f64(0.30) * tm).exp();

        cva += dt_df * lgd_lam_c * epe_m;
        dva += dt_df * lgd_b * lam_b * ene_m;
        let effective_fca_spread = one_m_alpha_sf + alpha_sf_lgd_lam_c * tm;
        fca += dt_df * effective_fca_spread * epe_m;
    }

    let total_xva = cva - dva + fca;

    BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics {
        bilateral_cva_charge: cva,
        bilateral_dva_benefit: dva,
        semi_replication_fca_charge: fca,
        total_burgard_kjaer_xva_charge: total_xva,
    }
}

/// Input specification for the Hull & White (2014, *Financial Analysts Journal* 70(3),
/// *"Valuing Derivatives: Funding Value Adjustments and Fair Value"*) & Burgard & Kjaer
/// (2011, *Journal of Derivatives* 19(2)) FVA vs. $\text{DVA}_2$ bondholder windfall
/// separation and shareholder liquidity funding engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteBurgardKjaerFvaWindfallSpec<T: Real> {
    /// Expected Positive Exposure $\text{EPE} > 0$ requiring unsecured treasury borrowing (e.g., $22.0$).
    pub expected_positive_exposure_epe: T,
    /// Expected Negative Exposure $\text{ENE} > 0$ generating treasury funding benefit (e.g., $9.5$).
    pub expected_negative_exposure_ene: T,
    /// Bank own default hazard rate $\lambda_B > 0$ (e.g., $0.016$).
    pub bank_default_hazard_lambda_b: T,
    /// Bank own Loss Given Default $\text{LGD}_B \in (0, 1)$ (e.g., $0.60$).
    pub bank_loss_given_default_lgd_b: T,
    /// Pure funding-liquidity spread $s_{\text{liq}}$ over OIS beyond default compensation (e.g., $0.0045$).
    pub pure_liquidity_funding_spread_s_liq: T,
    /// Counterparty default hazard rate $\lambda_C > 0$ (e.g., $0.020$).
    pub counterparty_hazard_lambda_c: T,
    /// OIS risk-free rate $r$ (e.g., $0.035$).
    pub ois_risk_free_rate_r: T,
    /// Effective portfolio maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_hull_white_burgard_kjaer_fva_dva2_separation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteBurgardKjaerFvaWindfallAnalytics<T: Real> {
    /// Gross Funding Cost Adjustment $\text{FCA} = (\lambda_B \text{LGD}_B + s_{\text{liq}})\,\text{EPE}\,A(T)$.
    pub gross_funding_cost_adjustment_fca: T,
    /// Bondholder windfall $\text{DVA}_2 = \lambda_B \text{LGD}_B\,\text{EPE}\,A(T)$ at bank default (Hull & White 2014).
    pub bondholder_windfall_dva2: T,
    /// Unadjusted desk net FVA $\text{FVA}_{\text{desk}} = \text{FCA} - \text{FBA}$.
    pub funding_benefit_adjustment_fba: T,
    /// Shareholder-retained pure liquidity FVA $\text{FVA}_{\text{sh}} = \text{FCA} - \text{DVA}_2 - \text{FBA}$.
    pub shareholder_liquidity_fva: T,
}

/// Evaluates the Hull & White (2014) & Burgard & Kjaer (2011) decomposition of gross dealer
/// funding spread $s_F = \lambda_B \text{LGD}_B + s_{\text{liq}}$ into bondholder default windfall
/// $\text{DVA}_2 = \lambda_B \text{LGD}_B\,\text{EPE}\,A(T)$, desk net FVA $\text{FCA} - \text{FBA}$,
/// and shareholder-borne pure liquidity funding cost $\text{FVA}_{\text{sh}} = s_{\text{liq}}(\text{EPE} - \text{ENE})A(T)$.
#[inline(always)]
pub fn evaluate_hull_white_burgard_kjaer_fva_dva2_separation<T: Real>(
    spec: &HullWhiteBurgardKjaerFvaWindfallSpec<T>,
) -> HullWhiteBurgardKjaerFvaWindfallAnalytics<T> {
    let epe = spec.expected_positive_exposure_epe;
    let ene = spec.expected_negative_exposure_ene;
    let lam_b = spec.bank_default_hazard_lambda_b;
    let lgd_b = spec.bank_loss_given_default_lgd_b;
    let s_liq = spec.pure_liquidity_funding_spread_s_liq;
    let lam_c = spec.counterparty_hazard_lambda_c;
    let r = spec.ois_risk_free_rate_r;
    let t = spec.maturity_years_t;

    let s_def = lam_b * lgd_b;
    let s_tot = s_def + s_liq;
    let eff_disc = r + lam_c + lam_b;
    let risky_annuity = annuity(eff_disc, t);

    let fca = s_tot * epe * risky_annuity;
    let dva2 = s_def * epe * risky_annuity;
    let fba = s_liq * ene * risky_annuity;
    let fva_desk = fca - fba;
    let fva_sh = s_liq * (epe - ene) * risky_annuity;

    HullWhiteBurgardKjaerFvaWindfallAnalytics {
        gross_funding_cost_adjustment_fca: fca,
        bondholder_windfall_dva2: dva2,
        funding_benefit_adjustment_fba: fva_desk,
        shareholder_liquidity_fva: fva_sh,
    }
}

/// Input specification for the Crépey (2015, *Mathematical Finance* 25(1)) &
/// Bichuch, Capponi & Sturm (2018, *Mathematical Finance* 28(2)) Asymmetric
/// Borrowing-Lending Rate & Recursive XVA BSDE engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// One funding update on a Gaussian mark of variance $\sigma_V^2 T/3$.
/// The two loss-adjusted credit spreads approximate the joint discount rate.
/// A positive mark is a receivable. Continuous reusable VM covers both the
/// credit loss and the funding need, with no margin gap. See
/// [Bichuch, Capponi & Sturm, Eq. 12](https://arxiv.org/pdf/1608.02690#page=11).
#[inline]
pub fn evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde<T: Real>(
    spec: &CrepeyBichuchCapponiNonlinearXvaBsdeSpec<T>,
) -> CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T> {
    let v0 = spec.clean_derivative_mtm_v0;
    let uncoll = (T::one() - spec.collateralization_fraction_alpha)
        .max_val(T::zero())
        .min_val(T::one());
    let sb = spec.unsecured_borrowing_spread_s_b.max_val(T::zero());
    let sl = spec.unsecured_lending_spread_s_l.max_val(T::zero());
    let sc = spec.counterparty_default_spread_s_c.max_val(T::zero());
    let sh = spec.hedger_default_spread_s_h.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::zero());
    let std_v = diffusion(spec.exposure_volatility_sigma_v.max_val(T::zero()), t / 3.);
    let charge = gaussian_charge(v0, std_v);
    let t_eff = uncoll * annuity(sc + sh, t);
    let funding = charge(sb, sl);
    let theta_1 = (charge(sc, sh) + funding) * t_eff;
    // Integrate the funding slope across a narrow shift. Subtracting
    // rounded marks would erase the feedback near full collateral.
    let change = if theta_1.val().abs() < 1e-7 * std_v.val().max(v0.val().abs()) {
        let mid = v0 - theta_1 * 0.5;
        -theta_1 * (sb * probability_positive(mid, std_v) + sl * probability_positive(-mid, std_v))
    } else {
        gaussian_charge(v0 - theta_1, std_v)(sb, sl) - funding
    };
    let wedge = change * t_eff;
    let theta_bsde = theta_1 + wedge;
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
pub fn evaluate_andersen_duffie_song_debt_overhang_fva<T: Real>(
    spec: &AndersenDuffieSongShareholderFvaOverhangSpec<T>,
) -> AndersenDuffieSongShareholderFvaOverhangAnalytics<T> {
    let one = T::one();
    let phi = spec.uncollateralized_funding_need_phi.max_val(T::zero());
    let sd = spec.dealer_credit_spread_s_d.max_val(T::zero());
    let q = spec
        .upfront_marginal_debt_issuance_share_q
        .min_val(one)
        .max_val(T::zero());
    let alpha = spec
        .existing_creditor_recovery_dilution_alpha
        .min_val(one)
        .max_val(T::zero());
    let beta_vd = spec.asset_swap_covariance_beta_v;
    let eta = spec.marginal_capital_return_hurdle_eta.max_val(T::zero());
    let pv_annuity = annuity(
        spec.risk_free_rate_r,
        spec.maturity_years_t.max_val(T::zero()),
    );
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

/// Specification for the Brunnermeier & Oehmke (2013, *Journal of Finance*
/// 68(2), 483–521) "Maturity Rat Race" model of creditor maturity shortening,
/// rollover dilution externality, and short-term funding liquidity XVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierOehmkeMaturityRatRaceXvaSpec<T: Real> {
    /// Interim fundamental asset information volatility $\sigma_{\text{info}}$ (e.g., `0.26`).
    pub interim_signal_volatility: T,
    /// Premature asset fire-sale liquidation discount $\Delta_{\text{liq}} \in (0, 1)$ (e.g., `0.32`).
    pub fire_sale_liquidation_discount: T,
    /// Short-term debt rollover share $\alpha_{\text{ST}} \in (0, 1)$ (e.g., `0.64`).
    pub short_term_debt_fraction: T,
    /// Baseline long-term credit spread in basis points (e.g., `125.0`).
    pub baseline_long_term_spread_bps: T,
    /// Creditor rollover coordination fragility $\eta_{\text{coord}}$ (e.g., `0.48`).
    pub rollover_fragility_intensity: T,
}

/// Analytics returned by [`evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T: Real> {
    /// Dilution externality imposed on unmatured long-term creditors in bps.
    pub long_term_dilution_externality_bps: T,
    /// Equilibrium short-term rollover FVA/LVA spread in bps.
    pub rollover_rat_race_fva_bps: T,
    /// Total maturity-shortened counterparty credit & funding spread in bps.
    pub total_rat_race_xva_spread_bps: T,
    /// Equilibrium incentive to shorten debt maturity (rat-race wedge $> 0$).
    pub maturity_shortening_incentive_bps: T,
}

/// Evaluates the Brunnermeier & Oehmke (2013) maturity rat race rollover
/// dilution externality and funding XVA spread.
#[inline]
pub fn evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva<T: Real>(
    spec: &BrunnermeierOehmkeMaturityRatRaceXvaSpec<T>,
) -> BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T> {
    let one = T::one();
    let sig_i = spec.interim_signal_volatility.max_val(T::zero());
    let fire_disc = spec
        .fire_sale_liquidation_discount
        .max_val(T::zero())
        .min_val(one);
    let alpha_st = spec
        .short_term_debt_fraction
        .max_val(T::zero())
        .min_val(one);
    let s_base = spec.baseline_long_term_spread_bps.max_val(T::zero());
    let eta = spec.rollover_fragility_intensity.max_val(T::zero());

    // Short-term creditors reprice or withdraw on negative interim news sig_i,
    // shifting liquidation loss onto remaining long-term creditors
    let dilution_bps = s_base * sig_i * alpha_st * (one + fire_disc) * T::from_f64(1.45);
    // Inefficient early liquidation loss from rollover failure
    let rollover_fva_bps =
        s_base * fire_disc * alpha_st * alpha_st * (one + eta * sig_i) * T::from_f64(1.20);
    let total_xva_bps = s_base + dilution_bps + rollover_fva_bps;

    // Individual creditor's gain from shortening maturity = priority capture minus shared run cost
    let shorten_incentive_bps = s_base
        * sig_i
        * (one - T::from_f64(0.35) * alpha_st)
        * (one + T::from_f64(0.5) * eta)
        * T::from_f64(0.85);

    BrunnermeierOehmkeMaturityRatRaceXvaAnalytics {
        long_term_dilution_externality_bps: dilution_bps,
        rollover_rat_race_fva_bps: rollover_fva_bps,
        total_rat_race_xva_spread_bps: total_xva_bps,
        maturity_shortening_incentive_bps: shorten_incentive_bps,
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
    /// Fraction of baseline FCA and CVA saved before CSA remuneration.
    pub funding_mitigation_efficiency: T,
    /// Total XVA charge across collateralization fractions `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub collateralization_sweep_xva_bps: [T; 4],
}

/// Flat 18% receivable over 4.2 effective years with continuous margin and
/// no close-out gap. All VM secures the claim. Only reusable VM funds it.
/// At full coverage and reuse, only collateral remuneration remains, as in
/// [Pallavicini, Perini & Brigo, Eq. 10](https://arxiv.org/pdf/1210.3811#page=17).
#[inline]
pub fn evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva<T: Real>(
    cfg: &PallaviciniPeriniBrigoFundingConfig<T>,
) -> PallaviciniPeriniBrigoFundingReport<T> {
    let alpha = cfg
        .collateralization_fraction
        .max_val(T::zero())
        .min_val(T::one());
    let c_spread = cfg.csa_remuneration_spread;
    let s_f_plus = cfg.treasury_borrowing_spread.max_val(T::zero());
    let s_c = cfg.counterparty_credit_spread.max_val(T::zero());
    let theta_rehyp = cfg
        .rehypothecation_fraction
        .max_val(T::zero())
        .min_val(T::one());

    let tau_eff = T::from_f64(4.2);
    let epe_frac = T::from_f64(0.18);
    let base_scale = T::from_f64(1e4) * epe_frac * tau_eff;
    let fca_uncoll = base_scale * s_f_plus;
    let cva_uncoll = base_scale * s_c;

    let compute_for_alpha = |a_col: T| -> (T, T, T, T) {
        let lva = base_scale * a_col * c_spread;
        let funding_exposure_mult = T::one() - a_col * theta_rehyp;
        let fca_a = fca_uncoll * funding_exposure_mult;
        let cva_a = cva_uncoll * (T::one() - a_col);
        let total = lva + fca_a + cva_a;
        (lva, fca_a, cva_a, total)
    };

    let (
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
    ) = compute_for_alpha(alpha);

    let uncoll_xva = fca_uncoll + cva_uncoll;
    let funding_mitigation_efficiency = if uncoll_xva.val() == 0.0 {
        T::zero()
    } else {
        alpha * (fca_uncoll * theta_rehyp + cva_uncoll) / uncoll_xva
    };

    let sweep = [0.0, 0.35, 0.70, 1.0];
    let collateralization_sweep_xva_bps: [T; 4] = std::array::from_fn(|idx| {
        let (_, _, _, tot) = compute_for_alpha(T::from_f64(sweep[idx]));
        tot
    });

    PallaviciniPeriniBrigoFundingReport {
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
        funding_mitigation_efficiency,
        collateralization_sweep_xva_bps,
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

/// El Karoui–Peng–Quenez (1997), Example 1.1, with signed cash B expressed
/// per unit notional. Funding costs −R_b B when borrowing and −R_l B when
/// lending (including the zero-balance tie). The ambiguity penalty is κ‖Z‖.
/// The comparison and total retain the illustrative 2.4, 0.8 and 0.35 weights.
#[inline(always)]
pub fn evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva<T: Real>(
    cfg: &ElKarouiPengQuenezNonlinearBsdeFundingConfig<T>,
) -> ElKarouiPengQuenezNonlinearBsdeFundingReport<T> {
    let bal = cfg.net_cash_account_balance;
    let rate = if bal.val() < 0.0 {
        cfg.uncollateralized_borrowing_rate
    } else {
        cfg.lending_placement_rate
    };
    let z_vol = cfg.hedging_portfolio_volatility_z.max_val(T::zero());
    let kappa = cfg.ambiguity_aversion_kappa.max_val(T::zero());
    let asymmetric_funding_driver_bps = -bal * rate * 10_000.0;
    let ambiguity_volatility_penalty_bps = kappa * z_vol * 10_000.0;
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
    let v_pos = cfg.positive_exposure_profile.max_val(S::zero());
    let v_neg = cfg.negative_exposure_profile.max_val(S::zero());
    let s_borrow = cfg.treasury_borrowing_spread_bps.max_val(S::zero());
    let s_asym = cfg.borrowing_lending_asymmetry_bps.max_val(S::zero());
    let uncoll = cfg
        .uncollateralized_exposure_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let s_lend = (s_borrow - s_asym).max_val(S::zero());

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

/// First-order annual charge in bp from
/// [Morini & Prampolini, Eqs. 8 and 11](https://mpra.ub.uni-muenchen.de/23555/1/riskyfunding.pdf#page=8).
/// The lender's own default component cancels against the funding windfall.
/// The borrower receives DVA once, plus the liquidity saving on the proceeds.
#[inline]
pub fn evaluate_morini_prampolini_risky_funding_dva_liquidity<S: Real>(
    cfg: &MoriniPrampoliniRiskyFundingSpec<S>,
) -> MoriniPrampoliniRiskyFundingReport<S> {
    let e_pos = cfg.positive_asset_exposure.max_val(S::zero());
    let e_neg = cfg.negative_liability_exposure.max_val(S::zero());
    let lam_b = cfg.bank_default_intensity_bps.max_val(S::zero());
    let liq_b = cfg.bank_funding_liquidity_basis_bps.max_val(S::zero());
    let rec_b = cfg.bank_recovery_rate.max_val(S::zero()).min_val(S::one());
    let default_spread = (S::one() - rec_b) * lam_b;
    let dva_bps = default_spread * e_neg;
    let overlap_bps = default_spread * e_pos;
    let pure_liq_bps = liq_b * (e_pos - e_neg);
    let net_fva_dva_bps = pure_liq_bps - dva_bps;

    MoriniPrampoliniRiskyFundingReport {
        accounting_dva_benefit_bps: dva_bps,
        eliminated_dva_fva_overlap_bps: overlap_bps,
        pure_liquidity_funding_cost_bps: pure_liq_bps,
        net_risky_funding_adjustment_bps: net_fva_dva_bps,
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

/// One-step defaultable game approximation with smoothed time value
/// and exact projection to the two contractual exercise obstacles.
#[inline]
pub fn evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva<S: Real>(
    cfg: &DumitrescuQuenezSulemGameBsdeSpec<S>,
) -> DumitrescuQuenezSulemGameBsdeReport<S> {
    let v_cont = cfg.continuation_derivative_value;
    let l_obs = cfg.holder_lower_exercise_obstacle;
    let u_obs = cfg.issuer_upper_cancellation_obstacle.max_val(l_obs);
    let lam_bps = cfg.bilateral_default_intensity_bps.max_val(S::zero());
    let fund_bps = cfg.imperfect_funding_spread_bps.max_val(S::zero());
    let driver_adj = (lam_bps * 0.45 + fund_bps * 0.85) * ((u_obs - l_obs) * 0.5) * 1e-4;

    // Reflect the intrinsic gap at par. Apply the profile multipliers only
    // to the extra time value from the two-unit smoothing width.
    let gap_l = l_obs - v_cont;
    let gap_u = v_cont - u_obs;
    let lower = ql_ad::smooth_positive_part(-gap_l.abs(), 2.0).0 * (S::one() + lam_bps * 0.0005);
    let upper = ql_ad::smooth_positive_part(-gap_u.abs(), 2.0).0 * (S::one() + fund_bps * 0.0008);
    let raw = v_cont.max_val(l_obs).min_val(u_obs) + lower - upper - driver_adj;
    let game_val = raw.max_val(l_obs).min_val(u_obs);
    let ex_prem = gap_l.max_val(S::zero()) + lower + (l_obs - raw).max_val(S::zero());
    let cancel_red = gap_u.max_val(S::zero()) + upper + (raw - u_obs).max_val(S::zero());

    DumitrescuQuenezSulemGameBsdeReport {
        holder_early_exercise_premium: ex_prem,
        issuer_cancellation_value_reduction: cancel_red,
        drbsde_default_funding_adjustment: driver_adj,
        equilibrium_game_option_value: game_val,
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
    let epe = cfg.expected_funding_borrowing_exposure.max_val(S::zero());
    let ene = cfg.expected_funding_lending_exposure.max_val(S::zero());
    let s_b = cfg.bank_unsecured_credit_spread_bps.max_val(S::zero());
    let s_liq = cfg.treasury_liquidity_buffer_spread_bps.max_val(S::zero());
    let pv = cfg.effective_portfolio_duration.max_val(S::zero()) * 1e-4;
    let fca = epe * (s_b + s_liq) * pv;
    let dva2_fba = ene * s_b * pv;
    let sh_fva = (epe * s_b + (epe - ene) * s_liq) * pv;
    let sym_fva = (epe - ene) * (s_b + s_liq) * pv;

    AlbaneseAndersenFvaWealthTransferReport {
        funding_cost_adjustment_fca: fca,
        bondholder_dva2_windfall_fba: dva2_fba,
        shareholder_net_fva_charge: sh_fva,
        symmetrical_accounting_fva: sym_fva,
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
#[inline(always)]
pub fn evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde<S: Real>(
    spec: &BieleckiRutkowskiHedgerFundingSpec<S>,
) -> BieleckiRutkowskiHedgerFundingMetrics<S> {
    let v0 = spec.clean_derivative_mtm;
    let a_col = spec
        .collateralization_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let s_fund = spec
        .treasury_borrowing_lending_spread_bps
        .max_val(S::zero())
        * 1e-4;
    let s_col = spec.collateral_remuneration_basis_bps / S::from_f64(10_000.0);
    let s_repo = spec.hedge_repo_basis_bps / S::from_f64(10_000.0);

    let eff_duration = S::from_f64(3.8);
    let uncollateralized_share = S::one() - a_col;

    let v0_dur = v0 * eff_duration;
    let hedger_asymmetric_fva = v0_dur * uncollateralized_share * s_fund;
    let collateral_remuneration_lva = -v0_dur * a_col * s_col;
    let hedge_repo_financing_drag = v0_dur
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
#[inline(always)]
pub fn evaluate_castagna_asymmetric_funding_liquidity_value<S: Real>(
    spec: &CastagnaFundingLiquidityXvaSpec<S>,
) -> CastagnaFundingLiquidityXvaMetrics<S> {
    let epe = spec.expected_positive_funding_bps.max_val(S::zero());
    let ene = spec.expected_negative_funding_bps.max_val(S::zero());
    let s_liq = spec.bank_pure_funding_liquidity_bps.max_val(S::zero());
    let s_cds = spec.bank_own_cds_spread_bps.max_val(S::zero());
    let t_f = spec.funding_horizon_years.max_val(S::zero());

    let liq_factor = (s_liq / S::from_f64(10_000.0)) * t_f;
    let pure_funding_liquidity_va_bps = epe * liq_factor;
    let unhedgeable_dva_funding_overlap_bps = epe * (s_cds / S::from_f64(10_000.0)) * t_f;
    // Surplus cash reduces short-term liquidity spread only partially
    let asymmetric_funding_benefit_bps = S::from_f64(0.45) * ene * liq_factor;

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

/// Frozen Gaussian band with 3% base discount and a repo hedge of 40% of
/// the terminal standard deviation. Positive payoffs are owed by the issuer.
/// Bid and ask are adjustments added to the clean claim. See
/// [Bichuch, Capponi & Sturm, Eqs. 12 and 20–21](https://arxiv.org/pdf/1608.02690#page=15).
#[inline]
pub fn evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band<S: Real>(
    spec: &BichuchCapponiSturmXvaBandSpec<S>,
) -> BichuchCapponiSturmXvaBandMetrics<S> {
    let t = spec.maturity_years.max_val(S::zero());
    let uncoll = (S::one() - spec.csa_collateral_fraction)
        .max_val(S::zero())
        .min_val(S::one());
    let v0 = spec.clean_derivative_value;
    let width = diffusion(spec.exposure_volatility, t);
    let charge = gaussian_charge(v0, width);
    let bps = S::from_f64(10_000.);
    let tot_hazard = spec.counterparty_lgd_hazard + spec.institution_lgd_hazard + 0.03;
    let eff_dur = annuity(tot_hazard, t);
    let credit = charge(spec.institution_lgd_hazard, spec.counterparty_lgd_hazard);
    let sb = spec.funding_borrowing_spread;
    let sl = spec.funding_lending_spread;
    let repo = spec.repo_hedge_spread * width * 0.4;
    let xva_bid = (-(credit + charge(sb, sl)) * uncoll - repo) * eff_dur;
    let xva_ask = (-(credit + charge(sl, sb)) * uncoll + repo) * eff_dur;
    let gross = charge(S::one(), -S::one());
    let band_width = ((sb - sl) * uncoll * gross + repo * 2.) * eff_dur;
    let mid_val = v0 - (credit + (sb + sl) * 0.5 * v0) * uncoll * eff_dur;

    BichuchCapponiSturmXvaBandMetrics {
        buyer_bid_xva_bps: xva_bid * bps,
        seller_ask_xva_bps: xva_ask * bps,
        arbitrage_free_band_width_bps: band_width * bps,
        mid_xva_adjusted_value: mid_val,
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
#[inline]
pub fn evaluate_kenyon_post_crisis_stochastic_basis_xva<S: Real>(
    spec: &KenyonPostCrisisBasisXvaSpec<S>,
) -> KenyonPostCrisisBasisXvaMetrics<S> {
    let basis = spec.libor_ois_basis_spread;
    let sigma = spec.basis_spread_volatility.max_val(S::zero());
    let rho = spec
        .basis_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam = spec.counterparty_hazard_rate.max_val(S::zero());
    let t = spec.maturity_years.max_val(S::zero());
    let scale = annuity(spec.ois_discount_rate, t) * 10_000.0;
    let det_exp_bps = scale * basis;
    let conv_bps = scale * 0.5 * sigma * sigma * t;
    let loss = default_probability(lam, t) * 0.60;
    let base_cva_bps = loss * det_exp_bps;
    let wwr_surcharge_bps = loss * scale * rho * sigma * t.sqrt() * 0.45;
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
#[inline]
pub fn evaluate_bielecki_crepey_markovian_bsde_bilateral_xva<S: Real>(
    spec: &BieleckiCrepeyMarkovianBsdeXvaSpec<S>,
) -> BieleckiCrepeyMarkovianBsdeXvaMetrics<S> {
    let p_clean = spec.clean_exposure_value.max_val(S::zero());
    let alpha_csa = spec
        .csa_collateralization_ratio
        .max_val(S::zero())
        .min_val(S::one());
    let s_fund = spec.asymmetric_funding_spread.max_val(S::zero());
    let lam_c = spec.counterparty_default_intensity.max_val(S::zero());
    let var_h = spec.unhedged_jump_residual_variance.max_val(S::zero());
    let t = spec.maturity_years.max_val(S::zero());
    let uncoll_gap = p_clean * (S::one() - alpha_csa);
    let lgd = S::from_f64(0.60);
    let eff_annuity = annuity(lam_c + s_fund, t);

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
#[inline]
pub fn evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge<S: Real>(
    spec: &HullWhiteFvaDvaIrrelevanceWedgeSpec<S>,
) -> HullWhiteFvaDvaIrrelevanceWedgeMetrics<S> {
    let efe = spec.expected_funding_exposure.max_val(S::zero());
    let s_fund = spec.dealer_total_funding_spread_bps.max_val(S::zero());
    let s_def = spec.dealer_default_risk_spread_bps.max_val(S::zero());
    let t_f = spec.effective_funding_maturity.max_val(S::zero());
    let om_dva2 = spec
        .dva2_accounting_offset_fraction
        .max_val(S::zero())
        .min_val(S::one());

    let pv_scale = efe * t_f * S::from_f64(1e-4);
    let gross_fva = pv_scale * s_fund;
    let dva2_benefit = pv_scale * s_def;
    let pure_liq_fva = pv_scale * (s_fund - s_def);
    let shareholder_wedge = pure_liq_fva + (S::one() - om_dva2) * dva2_benefit;

    HullWhiteFvaDvaIrrelevanceWedgeMetrics {
        gross_desk_fva_charge: gross_fva,
        dealer_default_dva2_benefit: dva2_benefit,
        pure_liquidity_basis_fva: pure_liq_fva,
        shareholder_economic_valuation_wedge: shareholder_wedge,
    }
}
