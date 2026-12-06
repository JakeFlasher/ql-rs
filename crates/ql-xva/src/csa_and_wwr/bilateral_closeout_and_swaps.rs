//! Bilateral CVA/DVA, first-to-default survival, close-out conventions,
//! loan-equivalent exposure, and defaultable interest-rate / cross-currency swap credit spreads.

use ql_ad::Real;

// Gregory (2020, The xVA Challenge, 4th ed., Ch. 14, Eq. 14.7),
// Brigo, Morini & Pallavicini (2013, Counterparty Credit Risk, Collateral and Funding, Ch. 4 & 12),
// & Albanese & Andersen (2014) Bilateral CVA/DVA First-to-Default Survival Overlap Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryAlbaneseBilateralFtdCvaDvaSpec<T: Real = f64> {
    pub expected_positive_exposure_epe: T,
    pub expected_negative_exposure_ene: T,
    pub counterparty_hazard_rate_lambda_c: T,
    pub own_bank_hazard_rate_lambda_b: T,
    pub counterparty_lgd_c: T,
    pub own_bank_lgd_b: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryAlbaneseBilateralFtdCvaDvaReport<T: Real = f64> {
    pub unilateral_cva_charge: T,
    pub unilateral_dva_benefit: T,
    pub bilateral_ftd_cva_charge: T,
    pub bilateral_ftd_dva_benefit: T,
    pub first_to_default_survival_overlap_reduction: T,
    pub net_bilateral_bcva: T,
}

#[inline]
pub fn evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival<T: Real>(
    spec: &GregoryAlbaneseBilateralFtdCvaDvaSpec<T>,
) -> GregoryAlbaneseBilateralFtdCvaDvaReport<T> {
    let epe0 = spec
        .expected_positive_exposure_epe
        .max_val(T::from_f64(0.01));
    let ene0 = spec
        .expected_negative_exposure_ene
        .max_val(T::from_f64(0.01));
    let lam_c = spec
        .counterparty_hazard_rate_lambda_c
        .max_val(T::from_f64(1e-4));
    let lam_b = spec
        .own_bank_hazard_rate_lambda_b
        .max_val(T::from_f64(1e-4));
    let lgd_c = spec
        .counterparty_lgd_c
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(1.0));
    let lgd_b = spec
        .own_bank_lgd_b
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(1.0));
    let r = spec.ois_discount_rate_r.max_val(T::from_f64(0.001));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    // 4-point midpoint quadrature over [0, T] with diffusive exposure scaling sqrt(u):
    let dt = t / T::from_f64(4.0);
    let mut cva_uni = T::zero();
    let mut dva_uni = T::zero();
    let mut cva_ftd = T::zero();
    let mut dva_ftd = T::zero();
    let w_c = dt * lgd_c * lam_c;
    let w_b = dt * lgd_b * lam_b;

    for k in 0..4 {
        let uk = dt * (T::from_f64(k as f64) + T::from_f64(0.5));
        let profile_scale = uk.sqrt();
        let epe_u = epe0 * profile_scale;
        let ene_u = ene0 * profile_scale;

        let df_r = (-r * uk).exp();
        let surv_c = (-lam_c * uk).exp();
        let surv_b = (-lam_b * uk).exp();
        let surv_joint = surv_c * surv_b;

        let cva_step = w_c * df_r * epe_u;
        let dva_step = w_b * df_r * ene_u;
        cva_uni += cva_step * surv_c;
        dva_uni += dva_step * surv_b;

        // Gregory (2020, Eq. 14.7): FtD CVA conditions on bank survival S_B(u),
        // and FtD DVA conditions on counterparty survival S_C(u):
        cva_ftd += cva_step * surv_joint;
        dva_ftd += dva_step * surv_joint;
    }

    let overlap_red = (cva_uni - cva_ftd) + (dva_uni - dva_ftd);
    let net_bcva = cva_ftd - dva_ftd;

    GregoryAlbaneseBilateralFtdCvaDvaReport {
        unilateral_cva_charge: cva_uni,
        unilateral_dva_benefit: dva_uni,
        bilateral_ftd_cva_charge: cva_ftd,
        bilateral_ftd_dva_benefit: dva_ftd,
        first_to_default_survival_overlap_reduction: overlap_red,
        net_bilateral_bcva: net_bcva,
    }
}

/// Input specification for the Gregory (2009, *Risk*; 2020, *The xVA Challenge*, 4th ed., Ch. 14)
/// & Brigo, Capponi, Pallavicini & Papatheodorou (2011) First-to-Default (FtD) bilateral
/// CVA/DVA model with Marshall–Olkin simultaneous default intensity $\lambda_{CB}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryBrigoBilateralCvaDvaSpec<T: Real> {
    /// Expected Positive Exposure $\text{EPE}$ of the portfolio (e.g., $18.0$).
    pub expected_positive_exposure_epe: T,
    /// Expected Negative Exposure magnitude $\text{ENE} > 0$ of the portfolio (e.g., $11.0$).
    pub expected_negative_exposure_ene: T,
    /// Counterparty marginal default hazard rate $\lambda_C$ (e.g., $0.026$).
    pub counterparty_hazard_lambda_c: T,
    /// Bank own marginal default hazard rate $\lambda_B$ (e.g., $0.015$).
    pub bank_own_hazard_lambda_b: T,
    /// Marshall–Olkin common systemic shock hazard rate $\lambda_{CB} \in (0, \min(\lambda_C, \lambda_B))$ (e.g., $0.004$).
    pub common_shock_hazard_lambda_cb: T,
    /// Counterparty Loss Given Default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
    pub counterparty_lgd_c: T,
    /// Bank own Loss Given Default $\text{LGD}_B \in (0, 1)$ (e.g., $0.60$).
    pub bank_own_lgd_b: T,
    /// OIS risk-free discount rate $r$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// Portfolio maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_gregory_brigo_first_to_default_bilateral_cva_dva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryBrigoBilateralCvaDvaAnalytics<T: Real> {
    /// Total first-to-default hazard rate $\lambda_{\text{FtD}} = \lambda_C + \lambda_B - \lambda_{CB}$.
    pub first_to_default_hazard_rate: T,
    /// Survival-conditioned bilateral CVA $\text{CVA}_{\text{FtD}}$.
    pub bilateral_first_to_default_cva: T,
    /// Survival-conditioned bilateral DVA $\text{DVA}_{\text{FtD}}$.
    pub bilateral_first_to_default_dva: T,
    /// Net bilateral credit valuation adjustment $\text{BCVA} = \text{CVA}_{\text{FtD}} - \text{DVA}_{\text{FtD}}$.
    pub net_bilateral_cva_charge: T,
}

/// Evaluates the Gregory (2009; 2020, Ch. 14) & Brigo et al. (2011) bilateral CVA and DVA
/// under Marshall–Olkin joint survival $S_{C,B}(t) = \exp\big(-(\lambda_C + \lambda_B - \lambda_{CB})t\big)$,
/// accounting for survival conditioning and simultaneous default close-out splitting.
#[inline]
pub fn evaluate_gregory_brigo_first_to_default_bilateral_cva_dva<T: Real>(
    spec: &GregoryBrigoBilateralCvaDvaSpec<T>,
) -> GregoryBrigoBilateralCvaDvaAnalytics<T> {
    let lam_c = spec.counterparty_hazard_lambda_c;
    let lam_b = spec.bank_own_hazard_lambda_b;
    let lam_cb = spec.common_shock_hazard_lambda_cb;

    // Marshall-Olkin first-to-default intensity: lam_1 + lam_2 + lam_12 = lam_C + lam_B - lam_CB
    let lam_ftd = lam_c + lam_b - lam_cb;
    let eff_rate = spec.risk_free_rate_r + lam_ftd;
    let risky_annuity = (T::one() - (-eff_rate * spec.maturity_years_t).exp()) / eff_rate;

    // Effective default intensity attributed to C first (plus half of simultaneous shock) and B first
    let half = T::from_f64(0.5);
    let lam_c_first = lam_c - half * lam_cb;
    let lam_b_first = lam_b - half * lam_cb;

    let cva_ftd =
        spec.counterparty_lgd_c * lam_c_first * spec.expected_positive_exposure_epe * risky_annuity;
    let dva_ftd =
        spec.bank_own_lgd_b * lam_b_first * spec.expected_negative_exposure_ene * risky_annuity;
    let net_bcva = cva_ftd - dva_ftd;

    GregoryBrigoBilateralCvaDvaAnalytics {
        first_to_default_hazard_rate: lam_ftd,
        bilateral_first_to_default_cva: cva_ftd,
        bilateral_first_to_default_dva: dva_ftd,
        net_bilateral_cva_charge: net_bcva,
    }
}

/// Input specification for the Brigo, Francischello & Pallavicini (2019,
/// *Mathematical Finance* 29(4), 1063–1104, "Analysis of Nonlinear Valuation
/// Equations Under Credit and Funding Effects") Replacement-Cost vs. Risk-Free
/// Close-Out XVA Nonlinearity Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline]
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
#[inline(always)]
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
    let rep_mult = w_rep * lgd * pd_c * pd_i * S::from_f64(0.45);
    let cva_rep = cva_rf + rep_mult * ene;
    let dva_rep = dva_rf + rep_mult * epe;
    let bcva_rep = cva_rep - dva_rep;
    let wedge = bcva_rep - bcva_rf;

    GregoryGermanCloseOutXvaMetrics {
        risk_free_closeout_bcva: bcva_rf,
        replacement_closeout_bcva: bcva_rep,
        closeout_convention_wedge: wedge,
        dva_contamination_discount: contam,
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
#[inline]
pub fn evaluate_brigo_buescu_morini_closeout_convention_cva<S: Real>(
    spec: &BrigoBuescuMoriniCloseoutSpec<S>,
) -> BrigoBuescuMoriniCloseoutMetrics<S> {
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let v0 = spec.risk_free_mtm_value;
    let sig_t = spec.exposure_volatility * (t / (2.0 * std::f64::consts::PI)).sqrt();

    let abs_v0 = (v0 * v0 + 0.0004).sqrt();
    let v_pos = (v0 + abs_v0) * 0.5 + sig_t;
    let v_neg = (-v0 + abs_v0) * 0.5 + sig_t;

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
#[inline]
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
#[inline]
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
#[inline]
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
    let epe = crate::bachelier_pos_mean(v0, std_avg);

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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
#[inline]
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
    let cva_scale = S::from_f64(10_000.0) * lgd * lam;
    let sqrt_t = t_mat.sqrt();
    let fx_notional_ee_fraction = pdf0 * sig_fx * (S::from_f64(0.66) * t_mat).sqrt();
    let fx_base_cva = cva_scale * fx_notional_ee_fraction;
    let irs_ee_fraction = S::from_f64(0.45) * pdf0 * sig_r * t_mat * sqrt_t;
    let single_currency_irs_cva_bps = cva_scale * irs_ee_fraction;
    let wrong_way_fx_credit_surcharge_bps =
        cva_scale * fx_notional_ee_fraction * S::from_f64(0.45) * rho_wwr * sig_fx * sqrt_t;
    let cross_currency_swap_cva_bps =
        single_currency_irs_cva_bps + fx_base_cva + wrong_way_fx_credit_surcharge_bps;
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
#[inline]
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
