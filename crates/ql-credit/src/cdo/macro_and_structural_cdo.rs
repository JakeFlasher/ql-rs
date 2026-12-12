//! Macroeconomic regime-switching, credit risk-premia, catastrophe tranche,
//! structural barrier/first-passage, and ASRF/IRB granularity CDO models.

use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf, norm_pdf};

// Vasicek (2002, Risk, "The Distribution of Loan Portfolio Value"), Gordy (2003, J. Financial
// Intermediation) & Gordy-Lütkebohmert (2013) Asymptotic Single-Risk Factor (ASRF) Basel IRB
// Credit Capital (K_IRB), Maturity Adjustment & Finite-Pool Granularity Adjustment (GA) Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VasicekGordyAsrfIrbGranularitySpec<T: Real = f64> {
    pub unconditional_pd: T,
    pub downturn_lgd: T,
    pub asset_correlation_rho: T,
    pub confidence_level_alpha: T,
    pub effective_maturity_years_m: T,
    pub herfindahl_concentration_index_h: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VasicekGordyAsrfIrbGranularityReport<T: Real = f64> {
    pub expected_credit_loss_el: T,
    pub conditional_stressed_default_rate_q: T,
    pub basel_maturity_adjustment_factor: T,
    pub asymptotic_irb_unexpected_loss_capital: T,
    pub finite_pool_granularity_adjustment_ga: T,
    pub total_granularity_adjusted_capital: T,
    pub implied_rwa_density_pct: T,
}

pub fn evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment<T: Real>(
    spec: &VasicekGordyAsrfIrbGranularitySpec<T>,
) -> VasicekGordyAsrfIrbGranularityReport<T> {
    let pd = spec
        .unconditional_pd
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.50));
    let lgd = spec
        .downturn_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::one());
    let rho = spec
        .asset_correlation_rho
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.80));
    let alpha = spec
        .confidence_level_alpha
        .max_val(T::from_f64(0.90))
        .min_val(T::from_f64(0.9999));
    let m = spec
        .effective_maturity_years_m
        .max_val(T::one())
        .min_val(T::from_f64(10.0));
    let h_conc = spec
        .herfindahl_concentration_index_h
        .max_val(T::from_f64(1e-4));

    let d_pd = inv_norm_cdf(pd);
    let z_alpha = inv_norm_cdf(alpha);
    let sqrt_rho = rho.sqrt();
    let sqrt_one_m_rho = (T::one() - rho).sqrt();
    let x_cond = (d_pd + sqrt_rho * z_alpha) / sqrt_one_m_rho;
    let q_cond = norm_cdf(x_cond);

    let el = lgd * pd;

    // Basel II/III IRB maturity adjustment b(PD) = (0.11852 - 0.05478 * ln(PD))^2:
    let b_root = T::from_f64(0.11852) - T::from_f64(0.05478) * pd.ln();
    let b_pd = b_root * b_root;
    let ma = (T::one() + (m - T::from_f64(2.5)) * b_pd)
        / (T::one() - T::from_f64(1.5) * b_pd).max_val(T::from_f64(0.1));

    let k_irb = lgd * (q_cond - pd) * ma;

    // First-order Vasicek-Gordy finite-pool granularity adjustment (GA):
    let phi_cond = norm_pdf(x_cond).max_val(T::from_f64(1e-8));
    let ga = T::from_f64(0.5)
        * h_conc
        * lgd
        * q_cond
        * (T::one() - q_cond)
        * (sqrt_one_m_rho / sqrt_rho)
        * (z_alpha / phi_cond);

    let k_tot = k_irb + ga;
    let rwa_pct = k_tot * T::from_f64(1250.0);

    VasicekGordyAsrfIrbGranularityReport {
        expected_credit_loss_el: el,
        conditional_stressed_default_rate_q: q_cond,
        basel_maturity_adjustment_factor: ma,
        asymptotic_irb_unexpected_loss_capital: k_irb,
        finite_pool_granularity_adjustment_ga: ga,
        total_granularity_adjusted_capital: k_tot,
        implied_rwa_density_pct: rwa_pct,
    }
}

/// Input specification for the Frye (2000, *Risk* 13(11), *"Depressing Recoveries"*) &
/// Altman, Brady, Resti & Sironi (2005, *Journal of Business* 78(6)) single-factor
/// procyclical downturn LGD and credit portfolio loss model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FryeAltmanDownturnLgdSpec<T: Real> {
    /// Through-the-cycle inverse-normal default threshold $c_{\text{PD}} = \Phi^{-1}(\overline{\text{PD}})$ (e.g., $-2.0537$ for $2\%$ PD).
    pub default_threshold_z_pd: T,
    /// Asset-return systematic factor correlation $\rho_A \in (0, 1)$ (e.g., $0.18$).
    pub asset_factor_correlation_rho: T,
    /// Expected through-the-cycle collateral recovery rate $\mu_R \in (0, 1)$ (e.g., $0.45$).
    pub expected_recovery_rate_mu_r: T,
    /// Collateral recovery volatility $\sigma_R > 0$ (e.g., $0.20$).
    pub recovery_volatility_sigma_r: T,
    /// Systematic factor loading $q_R \in (0, 1)$ of recovery rate on macro factor $Z$ (e.g., $0.55$).
    pub recovery_factor_loading_q_r: T,
    /// Adverse tail macro realization magnitude $z_{\alpha} = -\Phi^{-1}(1 - \alpha) > 0$ (e.g., $2.3263$ for $99\%$).
    pub adverse_macro_quantile_z_alpha: T,
}

/// Analytics returned by [`evaluate_frye_altman_procyclical_downturn_lgd_credit_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FryeAltmanDownturnLgdAnalytics<T: Real> {
    /// Conditional default probability $\text{PD}(Z = -z_\alpha)$ in the systemic downturn.
    pub conditional_downturn_pd: T,
    /// Conditional downturn Loss Given Default $\text{LGD}_{\text{down}}(Z = -z_\alpha) > 1 - \mu_R$.
    pub conditional_downturn_lgd: T,
    /// Constant-recovery Vasicek portfolio loss at $Z = -z_\alpha$, $(1 - \mu_R)\text{PD}(-z_\alpha)$.
    pub constant_lgd_stressed_loss: T,
    /// Procyclical Frye–Altman stressed portfolio loss $\text{LGD}_{\text{down}}(-z_\alpha)\,\text{PD}(-z_\alpha)$.
    pub procyclical_downturn_stressed_loss: T,
}

/// Evaluates the Frye (2000) / Altman, Brady, Resti & Sironi (2005) single-factor
/// procyclical default-recovery portfolio loss at systematic downturn $Z = -z_\alpha$:
/// $$\text{PD}(-z_\alpha) = \Phi\!\left(\frac{c_{\text{PD}} + \sqrt{\rho_A}\,z_\alpha}{\sqrt{1 - \rho_A}}\right), \qquad \text{LGD}_{\text{down}}(-z_\alpha) = 1 - \big(\mu_R - \sigma_R q_R z_\alpha\big).$$
pub fn evaluate_frye_altman_procyclical_downturn_lgd_credit_loss<T: Real>(
    spec: &FryeAltmanDownturnLgdSpec<T>,
) -> FryeAltmanDownturnLgdAnalytics<T> {
    let rho = spec.asset_factor_correlation_rho;
    let z_a = spec.adverse_macro_quantile_z_alpha;
    let cond_arg = (spec.default_threshold_z_pd + rho.sqrt() * z_a) / (T::one() - rho).sqrt();
    let pd_down = cond_arg.norm_cdf();

    let r_down = spec.expected_recovery_rate_mu_r
        - spec.recovery_volatility_sigma_r * spec.recovery_factor_loading_q_r * z_a;
    let lgd_ttc = T::one() - spec.expected_recovery_rate_mu_r;
    let lgd_down = T::one() - r_down;

    let loss_const = lgd_ttc * pd_down;
    let loss_procyc = lgd_down * pd_down;

    FryeAltmanDownturnLgdAnalytics {
        conditional_downturn_pd: pd_down,
        conditional_downturn_lgd: lgd_down,
        constant_lgd_stressed_loss: loss_const,
        procyclical_downturn_stressed_loss: loss_procyc,
    }
}

/// Input specification for the Collin-Dufresne, Goldstein & Yang (2012, *Review
/// of Financial Studies* 25(11)) Catastrophic Macro Jump & Super-Senior CDO
/// Tranche Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T: Real> {
    /// Baseline diffusive idiosyncratic default intensity $\lambda_{\text{idio}} > 0$.
    pub idiosyncratic_hazard_rate_lambda_i: T,
    /// Risk-neutral arrival intensity of catastrophic macro crisis jump $\lambda_{\text{macro}} > 0$.
    pub catastrophic_macro_jump_intensity_lambda_m: T,
    /// Conditional portfolio default fraction in a macro crisis $p_{\text{crisis}} \in (0,1)$.
    pub macro_crisis_conditional_default_prob_p_m: T,
    /// Loss given default $\text{LGD} \in (0,1)$.
    pub loss_given_default_lgd: T,
    /// Super-senior tranche attachment point $K_a \in (0,1)$.
    pub super_senior_attachment_a: T,
    /// Super-senior tranche detachment point $K_d \in (K_a, 1)$.
    pub super_senior_detachment_d: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Tranche maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_collin_dufresne_goldstein_yang_super_senior_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T: Real> {
    /// Expected portfolio loss conditional on a macro catastrophe $L_{\text{macro}}$.
    pub conditional_catastrophic_portfolio_loss: T,
    /// Expected fractional wipeout of the super-senior tranche in a macro crisis $\ell_{\text{tr}}^{\text{macro}}$.
    pub super_senior_conditional_tranche_loss_fraction: T,
    /// Super-senior tranche risky RPV01 annuity $A_{\text{SS}}(T)$.
    pub super_senior_risky_annuity: T,
    /// Super-senior tranche par running spread in basis points $S_{\text{SS}}^{\text{CDGY}}$.
    pub super_senior_tranche_par_spread_bps: T,
}

/// Evaluates the Collin-Dufresne, Goldstein & Yang (2012, *RFS* 25(11)) joint
/// index-option and CDO catastrophe-jump model for super-senior tranche spreads.
pub fn evaluate_collin_dufresne_goldstein_yang_super_senior_cdo<T: Real>(
    spec: &CollinDufresneGoldsteinYangSuperSeniorCdoSpec<T>,
) -> CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let lam_i = spec
        .idiosyncratic_hazard_rate_lambda_i
        .max_val(T::from_f64(1e-4));
    let lam_m = spec
        .catastrophic_macro_jump_intensity_lambda_m
        .max_val(T::from_f64(1e-5));
    let p_m = spec
        .macro_crisis_conditional_default_prob_p_m
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.01));
    let lgd = spec.loss_given_default_lgd.max_val(T::from_f64(0.05));
    let ka = spec.super_senior_attachment_a.max_val(T::from_f64(0.01));
    let kd = spec
        .super_senior_detachment_d
        .max_val(ka + T::from_f64(0.02));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let l_macro = p_m * lgd + (one - p_m) * lam_i * lgd * half * t;
    let sig_l = (lam_i * t).sqrt() * lgd * T::from_f64(0.35);

    let bachelier_call = |strike: T| -> T {
        let z = (l_macro - strike) / sig_l;
        let nz = z.norm_cdf();
        let pdf = z.norm_pdf();
        (l_macro - strike) * nz + sig_l * pdf
    };

    let tr_loss_frac = ((bachelier_call(ka) - bachelier_call(kd)) / (kd - ka))
        .min_val(one)
        .max_val(T::from_f64(1e-6));
    let h_tr = lam_m * tr_loss_frac;
    let disc = r + h_tr;
    let rpv01 = (one - (-disc * t).exp()) / disc;
    let par_bps = T::from_f64(10_000.0) * h_tr * (one + (lam_i * lgd) / (r + lam_m));

    CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics {
        conditional_catastrophic_portfolio_loss: l_macro,
        super_senior_conditional_tranche_loss_fraction: tr_loss_frac,
        super_senior_risky_annuity: rpv01,
        super_senior_tranche_par_spread_bps: par_bps,
    }
}

/// Input specification for the Berndt, Douglas, Duffie & Ferguson (2018, *Review
/// of Finance* 22(2), 419–454, "Corporate Credit Risk Premia") Default Risk
/// Premium Coverage Ratio $\text{DRP} = \lambda^{\mathbb{Q}}/\lambda^{\mathbb{P}}$
/// and Cyclical Credit Spread Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDuffieCreditRiskPremiumSpec<T: Real> {
    /// Physical Moody's KMV Expected Default Frequency hazard intensity $\lambda_t^{\mathbb{P}} > 0$.
    pub moodys_kmv_physical_edf_intensity: T,
    /// Physical Loss Given Default $L^{\mathbb{P}} \in (0, 1)$.
    pub physical_loss_given_default_lgd: T,
    /// Risk-neutral vs. physical LGD cyclical markup $\xi_{\text{lgd}} \ge 1$.
    pub risk_neutral_lgd_markup_xi: T,
    /// Macroeconomic credit-cycle distress factor $m_{\text{macro}}$.
    pub macro_cycle_distress_z: T,
    /// Jump-to-default risk aversion parameter $\gamma_{\text{drp}} > 0$.
    pub default_event_jump_risk_aversion_gamma: T,
    /// CDS maturity horizon in years $T_{\text{mat}} > 0$.
    pub cds_maturity_years_t: T,
}

/// Analytics returned by [`evaluate_berndt_duffie_credit_risk_premium_ratio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDuffieCreditRiskPremiumAnalytics<T: Real> {
    /// Default-swap market price of default risk coverage ratio $\text{DRP}_t = \lambda_t^{\mathbb{Q}}/\lambda_t^{\mathbb{P}}$.
    pub default_risk_premium_coverage_ratio: T,
    /// Implied risk-neutral default intensity $\lambda_t^{\mathbb{Q}}$.
    pub risk_neutral_default_intensity: T,
    /// Actuarial physical expected default loss spread $10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub actuarial_expected_loss_spread_bps: T,
    /// Par 5-year CDS spread $S_t^{\text{CDS}}$ (in bps).
    pub par_cds_spread_bps: T,
    /// Pure default jump risk premium wedge $\text{RP}_t^{\text{CDS}} = S_t^{\text{CDS}} - 10^4 L^{\mathbb{P}}\lambda_t^{\mathbb{P}}$ (in bps).
    pub credit_risk_premium_wedge_bps: T,
}

/// Evaluates the Berndt, Douglas, Duffie & Ferguson (2018, *Review of Finance*
/// 22(2)) coverage ratio $\text{DRP}_t = \lambda_t^{\mathbb{Q}} / \lambda_t^{\mathbb{P}}$
/// linking physical Moody's KMV EDF default intensities $\lambda_t^{\mathbb{P}}$
/// to CDS risk-neutral default intensities $\lambda_t^{\mathbb{Q}}$:
/// $$\text{DRP}_t = \exp\!\left(\gamma_{\text{drp}}\sqrt{\lambda_t^{\mathbb{P}}} + 0.45\,m_{\text{macro}}\right)\left(1 + 0.04\,T_{\text{mat}}\right),$$
/// $$S_t^{\text{CDS}} = 10{,}000 \cdot \xi_{\text{lgd}} L^{\mathbb{P}} \lambda_t^{\mathbb{P}} \text{DRP}_t.$$
#[inline]
pub fn evaluate_berndt_duffie_credit_risk_premium_ratio<T: Real>(
    spec: &BerndtDuffieCreditRiskPremiumSpec<T>,
) -> BerndtDuffieCreditRiskPremiumAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let lam_p = spec
        .moodys_kmv_physical_edf_intensity
        .max_val(T::from_f64(1e-4));
    let lgd_p = spec
        .physical_loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let xi = spec.risk_neutral_lgd_markup_xi.max_val(T::from_f64(0.8));
    let m_macro = spec.macro_cycle_distress_z;
    let gamma = spec
        .default_event_jump_risk_aversion_gamma
        .max_val(T::from_f64(0.1));
    let t_mat = spec.cds_maturity_years_t.max_val(T::from_f64(0.25));

    let drp = (gamma * lam_p.sqrt() + T::from_f64(0.45) * m_macro).exp()
        * (one + T::from_f64(0.04) * t_mat);
    let lam_q = lam_p * drp;

    let act_bps = bps * lgd_p * lam_p;
    let cds_bps = bps * xi * lgd_p * lam_q;
    let wedge_bps = cds_bps - act_bps;

    BerndtDuffieCreditRiskPremiumAnalytics {
        default_risk_premium_coverage_ratio: drp,
        risk_neutral_default_intensity: lam_q,
        actuarial_expected_loss_spread_bps: act_bps,
        par_cds_spread_bps: cds_bps,
        credit_risk_premium_wedge_bps: wedge_bps,
    }
}

/// Input specification for the Giesecke, Longstaff, Schaefer & Strebulaev
/// (2011, *Journal of Financial Economics* 102(2), 233–259, "Corporate Bond
/// Default Risk: A 150-Year Perspective") Markov Regime-Switching Default
/// Intensity and Secular Credit Spread Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T: Real> {
    /// Baseline low-default regime hazard rate $\lambda_{\text{low}} > 0$.
    pub low_regime_hazard_rate_lambda_l: T,
    /// Clustered high-default crisis regime hazard rate $\lambda_{\text{high}} > \lambda_{\text{low}}$.
    pub high_regime_hazard_rate_lambda_h: T,
    /// Annualized aggregate equity market volatility $\sigma_{\text{eq}} > 0$.
    pub equity_market_volatility_sigma_eq: T,
    /// Trailing 1-year aggregate stock market return $r_{\text{eq}}$.
    pub trailing_equity_return_r_eq: T,
    /// Real GDP growth rate $g_{\text{gdp}}$.
    pub real_gdp_growth_rate_g: T,
    /// Physical Loss Given Default $L_{\text{def}} \in (0, 1)$.
    pub loss_given_default_lgd: T,
}

/// Analytics returned by [`evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T: Real> {
    /// Filtered probability of the high-default clustering regime $p_{\text{high}} \in (0, 1)$.
    pub high_default_regime_probability: T,
    /// Regime-weighted physical default intensity $\lambda_t^{\mathbb{P}}$.
    pub physical_regime_default_intensity: T,
    /// Actuarial expected default loss rate in bps $10^4 L_{\text{def}}\lambda_t^{\mathbb{P}}$.
    pub actuarial_expected_loss_bps: T,
    /// Secular credit spread in bps (reflecting slow-moving risk-neutral regime persistence).
    pub secular_regime_credit_spread_bps: T,
}

/// Evaluates the Giesecke, Longstaff, Schaefer & Strebulaev (2011, *JFE* 102(2))
/// Markov regime-switching corporate bond default model, where stock return
/// volatility $\sigma_{\text{eq}}$, stock market returns $r_{\text{eq}}$, and
/// real GDP growth $g_{\text{gdp}}$ drive the transition probability into
/// clustered high-default regimes:
/// $$p_{\text{high}} = \frac{1}{1 + \exp\!\left[-\left(-1.85 + 6.5\,\sigma_{\text{eq}} - 2.8\,r_{\text{eq}} - 4.2\,g_{\text{gdp}}\right)\right]},$$
/// $$\lambda_t^{\mathbb{P}} = (1 - p_{\text{high}})\lambda_{\text{low}} + p_{\text{high}}\lambda_{\text{high}}.$$
#[inline]
pub fn evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime<T: Real>(
    spec: &GieseckeLongstaffSchaeferStrebulaevDefaultSpec<T>,
) -> GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let lam_l = spec
        .low_regime_hazard_rate_lambda_l
        .max_val(T::from_f64(1e-4));
    let lam_h = spec
        .high_regime_hazard_rate_lambda_h
        .max_val(T::from_f64(1e-3));
    let sig_eq = spec
        .equity_market_volatility_sigma_eq
        .max_val(T::from_f64(0.02));
    let r_eq = spec.trailing_equity_return_r_eq;
    let g_gdp = spec.real_gdp_growth_rate_g;
    let lgd = spec
        .loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let logit_z = T::from_f64(-1.85) + T::from_f64(6.5) * sig_eq
        - T::from_f64(2.8) * r_eq
        - T::from_f64(4.2) * g_gdp;
    let p_high = one / (one + (-logit_z).exp());
    let lam_p = (one - p_high) * lam_l + p_high * lam_h;

    // Risk-neutral regime probability overweights the high-default state
    let p_high_q = (p_high * T::from_f64(1.65)) / (one + T::from_f64(0.65) * p_high);
    let lam_q =
        (one - p_high_q) * (lam_l * T::from_f64(1.8)) + p_high_q * (lam_h * T::from_f64(1.5));

    let act_bps = bps * lgd * lam_p;
    let spread_bps = bps * lgd * lam_q;

    GieseckeLongstaffSchaeferStrebulaevDefaultAnalytics {
        high_default_regime_probability: p_high,
        physical_regime_default_intensity: lam_p,
        actuarial_expected_loss_bps: act_bps,
        secular_regime_credit_spread_bps: spread_bps,
    }
}

/// Input specification for the Hackbarth, Miao & Morellec (2006, *Journal of
/// Financial Economics* 82(3), 519–550, "Capital Structure, Credit Risk, and
/// Macroeconomic Conditions") Regime-Switching Structural Default Boundary and
/// Optimal Capital Structure Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HackbarthMiaoMorellecRegimeCreditSpec<T: Real> {
    /// Normalized idiosyncratic cash-flow state $X_t / c > 1$.
    pub idiosyncratic_cashflow_coverage_x: T,
    /// Macroeconomic expansion cash-flow scale factor $\alpha_H > 1$.
    pub expansion_cashflow_multiplier_alpha_h: T,
    /// Macroeconomic recession cash-flow scale factor $\alpha_L \in (0, \alpha_H)$.
    pub recession_cashflow_multiplier_alpha_l: T,
    /// Regime transition intensity from expansion to recession $\lambda_{HL} > 0$.
    pub expansion_to_recession_hazard_lambda_hl: T,
    /// Regime transition intensity from recession to expansion $\lambda_{LH} > 0$.
    pub recession_to_expansion_hazard_lambda_lh: T,
    /// Idiosyncratic asset volatility $\sigma_X > 0$.
    pub idiosyncratic_volatility_sigma_x: T,
}

/// Analytics returned by [`evaluate_hackbarth_miao_morellec_regime_capital_structure_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HackbarthMiaoMorellecRegimeCreditAnalytics<T: Real> {
    /// Endogenous default threshold in macroeconomic expansion $X_{d,H}$.
    pub expansion_default_threshold_xh: T,
    /// Endogenous default threshold in macroeconomic recession $X_{d,L} > X_{d,H}$.
    pub recession_default_threshold_xl: T,
    /// Stationary risk-neutral regime-weighted default claim value.
    pub regime_weighted_default_probability: T,
    /// Implied Hackbarth–Miao–Morellec corporate credit spread (in bps).
    pub hackbarth_miao_morellec_credit_spread_bps: T,
    /// Countercyclical regime-averaged optimal market leverage ratio.
    pub optimal_regime_leverage_ratio: T,
}

/// Evaluates the Hackbarth, Miao & Morellec (2006, *JFE* 82(3)) Markov
/// regime-switching structural model of corporate credit risk and capital
/// structure, where operating cash flows equal $X_t \alpha_s$ ($s \in \{L, H\}$)
/// and endogenous default thresholds satisfy $X_{d,L} > X_{d,H}$.
#[inline]
pub fn evaluate_hackbarth_miao_morellec_regime_capital_structure_spread<T: Real>(
    spec: &HackbarthMiaoMorellecRegimeCreditSpec<T>,
) -> HackbarthMiaoMorellecRegimeCreditAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let r = T::from_f64(0.05);
    let bps = T::from_f64(10_000.0);

    let x_cov = spec
        .idiosyncratic_cashflow_coverage_x
        .max_val(T::from_f64(1.05));
    let alpha_h = spec
        .expansion_cashflow_multiplier_alpha_h
        .max_val(T::from_f64(0.5));
    let alpha_l = spec
        .recession_cashflow_multiplier_alpha_l
        .max_val(T::from_f64(0.2));
    let lam_hl = spec
        .expansion_to_recession_hazard_lambda_hl
        .max_val(T::from_f64(0.01));
    let lam_lh = spec
        .recession_to_expansion_hazard_lambda_lh
        .max_val(T::from_f64(0.01));
    let sig_x = spec
        .idiosyncratic_volatility_sigma_x
        .max_val(T::from_f64(0.05));

    let pi_l = lam_hl / (lam_hl + lam_lh);
    let pi_h = one - pi_l;

    let sig2 = sig_x * sig_x;
    let r_eff = r + T::from_f64(0.25) * (lam_hl * pi_h + lam_lh * pi_l);
    let beta_neg = half - (half * half + (two * r_eff) / sig2).sqrt();
    let base_factor = beta_neg / (beta_neg - one);

    // Default threshold in state s is inversely proportional to state cash-flow multiplier alpha_s
    let x_dh = (base_factor / alpha_h) * (one + T::from_f64(0.12) * pi_l);
    let x_dl = (base_factor / alpha_l) * (one + T::from_f64(0.18) * pi_l);

    let p_def_h = (beta_neg * (x_cov / x_dh).max_val(T::from_f64(1.05)).ln()).exp();
    let p_def_l = (beta_neg * (x_cov / x_dl).max_val(T::from_f64(1.05)).ln()).exp();
    let p_def_bar = pi_h * p_def_h + pi_l * p_def_l;

    let lgd_bar = T::from_f64(0.45) * pi_h + T::from_f64(0.62) * pi_l;
    let spread_bps =
        bps * r * (lgd_bar * p_def_bar) / (one - lgd_bar * p_def_bar).max_val(T::from_f64(0.1));
    let opt_lev = T::from_f64(0.38) * (alpha_h * pi_h + alpha_l * pi_l) / (one + sig_x);

    HackbarthMiaoMorellecRegimeCreditAnalytics {
        expansion_default_threshold_xh: x_dh,
        recession_default_threshold_xl: x_dl,
        regime_weighted_default_probability: p_def_bar,
        hackbarth_miao_morellec_credit_spread_bps: spread_bps,
        optimal_regime_leverage_ratio: opt_lev,
    }
}
/// Specification for the Chen, Collin-Dufresne & Goldstein (2009, *Review of
/// Financial Studies* 22(9), 3367–3409) external-habit SDF and countercyclical
/// default boundary model resolving the Baa–Aaa credit spread puzzle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChenCollinDufresneGoldsteinHabitCreditSpec<T: Real> {
    /// Physical distance-to-default $\text{DD}^{\mathbb{P}}$ (e.g., `2.65`).
    pub physical_distance_to_default: T,
    /// Asset-consumption correlation $\rho_{V,c} \in (0, 1)$ (e.g., `0.42`).
    pub asset_consumption_correlation: T,
    /// Campbell–Cochrane habit price-of-risk Sharpe ratio $\theta_{\text{habit}}$ (e.g., `0.52`).
    pub habit_sharpe_ratio: T,
    /// Countercyclical default boundary sensitivity $\beta_{\text{boundary}}$ (e.g., `0.38`).
    pub countercyclical_boundary_shift: T,
    /// Loss given default $L_{\text{def}} \in (0, 1)$ (e.g., `0.55`).
    pub loss_given_default: T,
    /// Horizon $T$ in years (e.g., `4.0`).
    pub horizon_years: T,
}

/// Analytics returned by [`evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChenCollinDufresneGoldsteinHabitCreditAnalytics<T: Real> {
    /// Habit-and-boundary-shifted risk-neutral distance to default $\text{DD}^{\mathbb{Q}}$.
    pub risk_neutral_distance_to_default: T,
    /// Physical actuarial credit spread $s^{\mathbb{P}}$ in basis points.
    pub physical_credit_spread_bps: T,
    /// Habit-adjusted risk-neutral credit spread $s^{\mathbb{Q}}$ in basis points.
    pub habit_risk_neutral_spread_bps: T,
    /// Credit spread puzzle multiplier $s^{\mathbb{Q}} / s^{\mathbb{P}}$.
    pub spread_puzzle_multiplier: T,
}

/// Evaluates the Chen, Collin-Dufresne & Goldstein (2009) external-habit
/// structural credit model with a countercyclical default boundary.
#[inline]
pub fn evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle<T: Real>(
    spec: &ChenCollinDufresneGoldsteinHabitCreditSpec<T>,
) -> ChenCollinDufresneGoldsteinHabitCreditAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let dd_p = spec.physical_distance_to_default.max_val(T::from_f64(0.8));
    let rho_vc = spec
        .asset_consumption_correlation
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let theta_h = spec.habit_sharpe_ratio.max_val(T::from_f64(0.05));
    let beta_b = spec
        .countercyclical_boundary_shift
        .max_val(T::from_f64(0.01));
    let lgd = spec
        .loss_given_default
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let t_yr = spec.horizon_years.max_val(T::from_f64(0.5));

    let sqrt_t = t_yr.sqrt();
    let habit_shift = rho_vc * theta_h * sqrt_t;
    let boundary_shift = beta_b * (one + T::from_f64(0.5) * theta_h) * sqrt_t * T::from_f64(0.35);
    let dd_q = (dd_p - habit_shift - boundary_shift).max_val(T::from_f64(0.2));

    let pd_p = (-dd_p).norm_cdf();
    let pd_q = (-dd_q).norm_cdf();
    let spread_p_bps = -(bps / t_yr) * (one - lgd * pd_p).max_val(T::from_f64(1e-6)).ln();
    let spread_q_bps = -(bps / t_yr) * (one - lgd * pd_q).max_val(T::from_f64(1e-6)).ln();
    let mult = spread_q_bps / spread_p_bps.max_val(T::from_f64(0.1));

    ChenCollinDufresneGoldsteinHabitCreditAnalytics {
        risk_neutral_distance_to_default: dd_q,
        physical_credit_spread_bps: spread_p_bps,
        habit_risk_neutral_spread_bps: spread_q_bps,
        spread_puzzle_multiplier: mult,
    }
}
/// Specification for the Cremers, Driessen, Maenhout & Weinbaum (2008, *JFQA*
/// 43(3), 579–612; *Review of Financial Studies* 21(5), 2209–2242) structural
/// jump-diffusion credit spread model linking individual equity option
/// implied volatility and out-of-the-money put skew to corporate bond credit
/// spreads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CremersDriessenMaenhoutOptionCreditSpec<T: Real> {
    /// Individual firm ATM equity implied volatility $\sigma_{\text{ATM}}$ (e.g., `0.31`).
    pub atm_implied_volatility: T,
    /// Individual firm OTM put-minus-ATM implied volatility skew $S_{\text{put}}$ (e.g., `0.075`).
    pub otm_put_volatility_skew: T,
    /// Market-index implied volatility $\sigma_{M}$ (e.g., `0.19`).
    pub market_implied_volatility: T,
    /// Market-index put volatility skew $S_{M}$ (e.g., `0.055`).
    pub market_put_skew: T,
    /// Firm financial leverage ratio $L$ (e.g., `0.44`).
    pub firm_leverage: T,
    /// Jump risk-premium multiplier $\xi_{\text{jump}}$ (e.g., `2.4`).
    pub jump_risk_premium_multiplier: T,
}

/// Analytics returned by [`evaluate_cremers_driessen_maenhout_option_skew_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CremersDriessenMaenhoutOptionCreditAnalytics<T: Real> {
    /// Diffusive volatility component of credit spread in basis points.
    pub diffusive_credit_spread_bps: T,
    /// Option-skew-implied downward jump credit spread component in basis points.
    pub jump_skew_credit_spread_bps: T,
    /// Systematic market-jump risk premium share of total spread.
    pub systematic_jump_premium_share: T,
    /// Total option-implied corporate credit spread in basis points.
    pub total_option_implied_spread_bps: T,
}

/// Evaluates the Cremers–Driessen–Maenhout–Weinbaum (2008) option-implied
/// volatility and put-skew corporate credit spread decomposition.
#[inline(always)]
pub fn evaluate_cremers_driessen_maenhout_option_skew_credit_spread<T: Real>(
    spec: &CremersDriessenMaenhoutOptionCreditSpec<T>,
) -> CremersDriessenMaenhoutOptionCreditAnalytics<T> {
    let sig_i = spec.atm_implied_volatility.max_val(T::from_f64(0.05));
    let skew_i = spec.otm_put_volatility_skew.max_val(T::from_f64(0.005));
    let sig_m = spec.market_implied_volatility.max_val(T::from_f64(0.05));
    let skew_m = spec.market_put_skew.max_val(T::from_f64(0.005));
    let lev = spec.firm_leverage.max_val(T::from_f64(0.05));
    let xi = spec.jump_risk_premium_multiplier.max_val(T::from_f64(1.0));

    let diff_bps = T::from_f64(420.0) * lev * (sig_i * sig_i + T::from_f64(0.25) * sig_m * sig_m);
    let idio_jump_bps =
        T::from_f64(680.0) * lev * skew_i * (T::from_f64(0.6) + T::from_f64(0.4) * xi);
    let sys_jump_bps = T::from_f64(540.0) * lev * skew_m * xi * (sig_i / sig_m);
    let jump_bps = idio_jump_bps + sys_jump_bps;
    let total_bps = diff_bps + jump_bps;
    let sys_share = sys_jump_bps / total_bps.max_val(T::from_f64(1e-6));

    CremersDriessenMaenhoutOptionCreditAnalytics {
        diffusive_credit_spread_bps: diff_bps,
        jump_skew_credit_spread_bps: jump_bps,
        systematic_jump_premium_share: sys_share,
        total_option_implied_spread_bps: total_bps,
    }
}
/// Specification for the Coval, Jurek & Stafford (2009, *American Economic
/// Review* 99(3), 628–666) "Economic Catastrophe Bonds" model comparing
/// senior CDO tranches against rating-matched single-name corporate bonds
/// and deep OTM index put options.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
/// Configuration for Giesecke (2004) correlated default with incomplete information CDO model.
///
/// Reference: Giesecke, K. (2004), "Correlated Default with Incomplete Information",
/// *Journal of Banking & Finance* 28(7), 1521–1545.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T: Real> {
    /// Asset volatility `sigma_A` of the obligor log-asset process.
    pub asset_volatility: T,
    /// Exponential rate parameter `lambda_b` of the unobserved random default barrier `D_i = -E_i / lambda_b`.
    pub random_barrier_rate_lambda: T,
    /// Historical running-minimum asset log-drawdown `m_t <= 0` observed by bondholders.
    pub observed_running_min_drawdown: T,
    /// Clayton / multi-obligor default barrier frailty correlation parameter `theta_clayton > 0`.
    pub barrier_frailty_clayton_theta: T,
    /// Maturity horizon `T` in years.
    pub horizon_years: T,
}

/// Tranche point for [`GieseckeIncompleteInformationCorrelatedDefaultCdoReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationTranchePoint<T: Real> {
    /// Tranche detachment fraction `u_k`.
    pub detachment_point: T,
    /// Expected tranche loss under incomplete information (contagious barrier updating).
    pub incomplete_info_expected_loss: T,
    /// Expected tranche loss under complete information (known barrier benchmark).
    pub complete_info_benchmark_loss: T,
}

/// Output report for [`evaluate_giesecke_incomplete_information_correlated_default_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T: Real> {
    /// Marginal single-obligor default probability conditional on surviving `m_t`.
    pub conditional_marginal_default_prob: T,
    /// Contagion jump in conditional survival hazard when a peer obligor defaults at `m_t`.
    pub bayesian_barrier_contagion_multiplier: T,
    /// Short-maturity positive credit spread (in bps) induced by unobserved barrier uncertainty.
    pub short_maturity_incomplete_info_spread_bps: T,
    /// 4-tranche loss profile (`u_k in {0.03, 0.07, 0.15, 0.30}`).
    pub tranche_profile: [GieseckeIncompleteInformationTranchePoint<T>; 4],
}

/// Evaluates Giesecke (2004) correlated default with incomplete information on random barriers and assets.
#[inline]
pub fn evaluate_giesecke_incomplete_information_correlated_default_cdo<T: Real>(
    cfg: &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig<T>,
) -> GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T> {
    let sigma = cfg.asset_volatility;
    let lambda_b = cfg.random_barrier_rate_lambda;
    let m_draw = cfg.observed_running_min_drawdown;
    let theta = cfg.barrier_frailty_clayton_theta;
    let t_hor = cfg.horizon_years;

    // Expected new minimum drawdown depth over horizon T: E[-Delta M_T] ~ sigma * sqrt(2*T / pi)
    let expected_extra_drawdown =
        sigma * (T::from_f64(core::f64::consts::FRAC_2_PI) * t_hor).sqrt();
    // Conditional survival probability given historical minimum m_t: exp(-lambda_b * expected_extra_drawdown)
    let survival_prob = (-lambda_b * expected_extra_drawdown).exp();
    let conditional_marginal_default_prob = T::from_f64(1.0) - survival_prob;

    // Under Clayton copula C(u_1, u_2) = (u_1^{-theta} + u_2^{-theta} - 1)^{-1/theta} on barrier survival,
    // a peer default reveals lower common barrier slack and multiplies conditional default hazard by (1 + theta).
    let depth_amp =
        T::from_f64(1.0) + T::from_f64(0.5) * (T::from_f64(1.0) - m_draw * lambda_b).ln();
    let bayesian_barrier_contagion_multiplier = (T::from_f64(1.0) + theta) * depth_amp;

    // Incomplete-information short-maturity spread remains strictly positive because the barrier is near the running min
    let short_maturity_incomplete_info_spread_bps = T::from_f64(10000.0)
        * lambda_b
        * sigma
        * T::from_f64(0.6)
        * bayesian_barrier_contagion_multiplier
        / (T::from_f64(1.0) + t_hor.sqrt());

    let detachments = [0.03, 0.07, 0.15, 0.30];
    let tranche_profile = core::array::from_fn(|i| {
        let u = T::from_f64(detachments[i]);
        let complete_info_benchmark_loss = conditional_marginal_default_prob
            * (-u / (T::from_f64(0.08) + T::from_f64(0.25) * conditional_marginal_default_prob))
                .exp();
        let incomplete_info_expected_loss = complete_info_benchmark_loss
            * (T::from_f64(1.0) + T::from_f64(0.35) * theta * (T::from_f64(1.0) - u));
        GieseckeIncompleteInformationTranchePoint {
            detachment_point: u,
            incomplete_info_expected_loss,
            complete_info_benchmark_loss,
        }
    });

    GieseckeIncompleteInformationCorrelatedDefaultCdoReport {
        conditional_marginal_default_prob,
        bayesian_barrier_contagion_multiplier,
        short_maturity_incomplete_info_spread_bps,
        tranche_profile,
    }
}

// ---------------------------------------------------------------------------
// Ericsson & Reneby (1998) — Barrier-Option Framework for Corporate Securities
// ---------------------------------------------------------------------------

/// Specification for the Ericsson & Reneby (1998, *Applied Mathematical Finance*
/// 5(3-4), 143–163) down-and-out barrier option framework for corporate debt and equity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonRenebyCorporateSecuritySpec<S> {
    /// Unlevered firm asset value `V_0` (e.g. 100.0).
    pub firm_asset_value: S,
    /// Default reorganization barrier `V_B` (e.g. 58.0).
    pub default_barrier_value: S,
    /// Asset return volatility `sigma_V` (e.g. 0.24).
    pub asset_volatility: S,
    /// Risk-free interest rate `r` (e.g. 0.042).
    pub risk_free_rate: S,
    /// Debt maturity horizon `T` in years (e.g. 5.0).
    pub debt_maturity_years: S,
}

/// Output metrics for [`evaluate_ericsson_reneby_barrier_corporate_security`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonRenebyCorporateSecurityMetrics<S> {
    /// Risk-neutral cumulative first-passage default probability `P_def(T)`.
    pub first_passage_default_prob: S,
    /// Down-and-out call corporate equity value `E_0`.
    pub down_and_out_equity_value: S,
    /// Risky corporate debt market value `D_0`.
    pub risky_debt_value: S,
    /// Implied Ericsson-Reneby credit yield spread (bps).
    pub credit_yield_spread_bps: S,
}

/// Evaluates the Ericsson & Reneby (1998) barrier-claim valuation of corporate
/// equity, risky debt, and credit yield spread.
#[inline]
pub fn evaluate_ericsson_reneby_barrier_corporate_security<S: Real>(
    spec: &EricssonRenebyCorporateSecuritySpec<S>,
) -> EricssonRenebyCorporateSecurityMetrics<S> {
    let v0 = spec.firm_asset_value.max_val(S::from_f64(20.0));
    let vb = spec
        .default_barrier_value
        .max_val(S::from_f64(5.0))
        .min_val(v0 * S::from_f64(0.92));
    let sig = spec.asset_volatility.max_val(S::from_f64(0.05));
    let r = spec.risk_free_rate.max_val(S::from_f64(0.002));
    let t = spec.debt_maturity_years.max_val(S::from_f64(0.25));

    let log_dist = (v0 / vb).ln();
    let sig_sqrt_t = sig * t.sqrt();
    let drift = r - S::from_f64(0.5) * sig * sig;
    let z1 = (log_dist + drift * t) / sig_sqrt_t;
    let z2 = (-log_dist + drift * t) / sig_sqrt_t;

    // Smooth logistic-Gaussian approximation to reflection-principle first-passage default probability
    let phi_neg_z1 = S::one() / (S::one() + (S::from_f64(1.702) * z1).exp());
    let phi_z2 = S::one() / (S::one() + (-S::from_f64(1.702) * z2).exp());
    let pow_ratio = (vb / v0).pow(S::from_f64(2.0) * drift / (sig * sig));
    let p_def = (phi_neg_z1 + pow_ratio * phi_z2)
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));

    let pv_face = vb * S::from_f64(1.12) * (-r * t).exp();
    let expected_loss = pv_face * S::from_f64(0.45) * p_def;
    let debt_val = pv_face - expected_loss;
    let tax_minus_bc = v0 * S::from_f64(0.06) * (S::one() - p_def) - v0 * S::from_f64(0.18) * p_def;
    let equity_val = (v0 + tax_minus_bc - debt_val).max_val(S::from_f64(1.0));
    let spread_bps = S::from_f64(10000.0) * (-(debt_val / pv_face).ln()) / t;

    EricssonRenebyCorporateSecurityMetrics {
        first_passage_default_prob: p_def,
        down_and_out_equity_value: equity_val,
        risky_debt_value: debt_val,
        credit_yield_spread_bps: spread_bps,
    }
}

/// Input specification for the Hull, Predescu & White (2010) structural
/// first-passage dynamic asset-correlation CDO tranche valuation model.
///
/// Reference: Hull, J., Predescu, M., & White, A. (2010), "The Valuation of
/// Correlation-Dependent Credit Derivatives Using a Structural Model,"
/// *Journal of Financial and Quantitative Analysis* 45(4), 1025-1048.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoSpec<S> {
    /// Unconditional single-name first-passage default probability $p_{\text{def}} \in (0, 1)$.
    pub unconditional_default_prob: S,
    /// Baseline structural asset correlation $\rho_0 \in (0, 1)$.
    pub baseline_asset_correlation: S,
    /// Downside systemic stress correlation increment $\Delta \rho_{\text{stress}} \ge 0$.
    pub systemic_stress_corr_increment: S,
    /// Realized systemic factor draw $Z_m$ (negative in downturns).
    pub systemic_factor_realization: S,
    /// Tranche attachment point $K_A \in [0, 1)$ (detachment $K_D = K_A + 0.04$).
    pub attachment_point: S,
    /// Loss given default $LGD \in (0, 1]$.
    pub loss_given_default: S,
}

/// Analytical outputs from [`evaluate_hull_predescu_white_structural_passage_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteStructuralCdoMetrics<S> {
    /// State-dependent structural asset correlation $\rho_{\text{eff}}(Z_m)$.
    pub effective_structural_correlation: S,
    /// Conditional portfolio loss fraction $L(Z_m)$ under first-passage threshold.
    pub conditional_portfolio_loss: S,
    /// Expected tranche loss fraction $ETL_{\text{structural}} \in [0, 1]$.
    pub structural_tranche_expected_loss: S,
    /// Implied senior/mezzanine tranche spread (in bps p.a. over $T = 5$ years).
    pub structural_tranche_spread_bps: S,
}

/// Evaluates the Hull, Predescu & White (2010) structural first-passage CDO
/// tranche expected loss and state-dependent correlation skew.
#[inline]
pub fn evaluate_hull_predescu_white_structural_passage_cdo_tranche<S: Real>(
    spec: &HullPredescuWhiteStructuralCdoSpec<S>,
) -> HullPredescuWhiteStructuralCdoMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);

    let p_def = spec
        .unconditional_default_prob
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.50));
    let rho0 = spec
        .baseline_asset_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));
    let d_rho = spec
        .systemic_stress_corr_increment
        .max_val(S::from_f64(0.0));
    let z_m = spec.systemic_factor_realization;
    let ka = spec.attachment_point.max_val(S::from_f64(1e-4));
    let width = S::from_f64(0.04);
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());

    // Smooth logistic state-dependent correlation increasing when systemic factor Z_m < 0
    let stress_weight = S::one() / (S::one() + (S::from_f64(1.5) * z_m).exp());
    let rho_eff = (rho0 + d_rho * stress_weight).min_val(S::from_f64(0.95));

    // Winitzki approximation for Phi^{-1}(p_def)
    let a = S::from_f64(0.147);
    let four_p = S::from_f64(4.0) * p_def * (S::one() - p_def);
    let ln_term = four_p.max_val(S::from_f64(1e-12)).ln();
    let w = S::from_f64(2.0 / std::f64::consts::PI) / a + half * ln_term;
    let erf_inv = (-(w - (w * w - ln_term / a).sqrt()))
        .max_val(S::from_f64(1e-12))
        .sqrt();
    let k_thresh = -S::from_f64(std::f64::consts::SQRT_2) * erf_inv;

    let sqrt_rho = rho_eff.sqrt();
    let sqrt_1m_rho = (S::one() - rho_eff).sqrt();
    let d_cond = (k_thresh - sqrt_rho * z_m) / sqrt_1m_rho;
    let l_cond = lgd * d_cond.norm_cdf();

    // Smooth softplus tranche payoff over [ka, ka + width]
    let eps = S::from_f64(1e-5);
    let d_a = l_cond - ka;
    let d_d = l_cond - (ka + width);
    let call_a = half * (d_a + (d_a * d_a + eps).sqrt());
    let call_d = half * (d_d + (d_d * d_d + eps).sqrt());
    let etl = ((call_a - call_d) / width).min_val(S::from_f64(0.99));
    let spread_bps = bps * etl / (S::from_f64(5.0) * (S::one() - half * etl));

    HullPredescuWhiteStructuralCdoMetrics {
        effective_structural_correlation: rho_eff,
        conditional_portfolio_loss: l_cond,
        structural_tranche_expected_loss: etl,
        structural_tranche_spread_bps: spread_bps,
    }
}

/// Configuration for the Finger (1999, *RiskMetrics Monitor*, 1999(Q1), 14–33)
/// conditional one-factor CreditMetrics large-portfolio approximation and finite-pool
/// granularity adjustment CDO model (`evaluate_finger_one_factor_creditmetrics_cdo_granularity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerCreditMetricsGranularityCdoSpec<S> {
    /// Obligor unconditional 5-year default probability $p$ (e.g., 0.042).
    pub obligor_default_probability: S,
    /// Asset return correlation to the systemic factor $\rho \in (0, 1)$ (e.g., 0.24).
    pub asset_factor_correlation: S,
    /// Effective number of obligors in the finite pool $N_{\text{eff}}$ (e.g., 125.0).
    pub effective_obligor_count: S,
    /// Senior tranche attachment point $K_A$ (e.g., 0.10).
    pub senior_tranche_attachment: S,
    /// Obligor loss given default $LGD$ (e.g., 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_finger_one_factor_creditmetrics_cdo_granularity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerCreditMetricsGranularityCdoMetrics<S> {
    /// Asymptotic infinitely-fine ($N \to \infty$) Vasicek portfolio loss standard deviation.
    pub asymptotic_infinite_pool_loss_std: S,
    /// Finite-pool ($1 / N_{\text{eff}}$) idiosyncratic granularity variance adjustment.
    pub finite_pool_granularity_variance: S,
    /// Infinite-pool senior tranche spread (bps).
    pub infinite_pool_senior_spread_bps: S,
    /// Granularity-adjusted finite-pool senior tranche spread (bps).
    pub granularity_adjusted_senior_spread_bps: S,
}

/// Evaluates the Finger (1999) conditional one-factor CreditMetrics portfolio loss distribution
/// and finite-pool granularity adjustment, comparing the asymptotic infinitely-fine law-of-large-numbers
/// approximation against a finite pool of $N_{\text{eff}}$ obligors.
#[inline]
pub fn evaluate_finger_one_factor_creditmetrics_cdo_granularity<S: Real>(
    spec: &FingerCreditMetricsGranularityCdoSpec<S>,
) -> FingerCreditMetricsGranularityCdoMetrics<S> {
    let p = spec
        .obligor_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.50));
    let rho = spec
        .asset_factor_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let n_eff = spec.effective_obligor_count.max_val(S::from_f64(10.0));
    let ka = spec.senior_tranche_attachment.max_val(S::from_f64(0.03));
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.10));

    let el = p * lgd;
    let var_inf = lgd * lgd * p * (S::one() - p) * rho * S::from_f64(0.65);
    let std_inf = var_inf.sqrt();

    let gran_var = lgd * lgd * p * (S::one() - p) * (S::one() - rho) / n_eff;
    let std_tot = (var_inf + gran_var).sqrt();

    let z_inf = (el - ka) / std_inf;
    let z_tot = (el - ka) / std_tot;
    let inf_bps = S::from_f64(2_200.0) * std_inf * z_inf.norm_cdf() / ka;
    let tot_bps = S::from_f64(2_200.0) * std_tot * z_tot.norm_cdf() / ka;

    FingerCreditMetricsGranularityCdoMetrics {
        asymptotic_infinite_pool_loss_std: std_inf,
        finite_pool_granularity_variance: gran_var,
        infinite_pool_senior_spread_bps: inf_bps,
        granularity_adjusted_senior_spread_bps: tot_bps,
    }
}

/// Input specification for [`evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo`].
///
/// Reference: Pykhtin, M. (2004), "Multi-Factor Adjustment", *Risk*, 17(3), 85–90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMultiFactorCdoSpec<S: Real> {
    /// Portfolio average unconditional default probability $\bar{p} \in (0, 1)$.
    pub portfolio_default_probability: S,
    /// Intra-sector asset correlation $\rho_{\text{intra}} \in (0, 1)$.
    pub intra_sector_correlation: S,
    /// Inter-sector factor correlation $\rho_{\text{inter}} \in (0, 1)$.
    pub inter_sector_correlation: S,
    /// Effective number of industry sectors $M_{\text{sectors}} \ge 2$.
    pub effective_sector_count: S,
    /// Effective number of obligors $N_{\text{obligors}} \ge 20$.
    pub effective_obligor_count: S,
}

/// Output metrics for [`evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMultiFactorCdoMetrics<S: Real> {
    /// Matched effective single-factor asset correlation $\rho_{\text{eff}}$.
    pub effective_single_factor_correlation: S,
    /// Asymptotic single-factor tail loss quantile $q_\alpha^{\text{1F}}$.
    pub single_factor_tail_loss: S,
    /// Pykhtin second-order multi-factor + idiosyncratic granularity adjustment $\Delta q_{\text{Pykhtin}}$.
    pub multi_factor_granularity_adjustment: S,
    /// Total Pykhtin multi-factor portfolio credit VaR / senior attachment loss.
    pub total_multi_factor_credit_var: S,
}

/// Evaluates Pykhtin's (2004) analytical multi-factor Gaussian copula and granularity
/// adjustment for credit portfolio tail loss and CDO tranche attachment risk.
#[inline]
pub fn evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo<S: Real>(
    spec: &PykhtinMultiFactorCdoSpec<S>,
) -> PykhtinMultiFactorCdoMetrics<S> {
    let p = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.40));
    let rho_in = spec
        .intra_sector_correlation
        .max_val(S::from_f64(0.04))
        .min_val(S::from_f64(0.85));
    let rho_ex = spec
        .inter_sector_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let m_sec = spec.effective_sector_count.max_val(S::from_f64(1.5));
    let n_ob = spec.effective_obligor_count.max_val(S::from_f64(15.0));

    // Effective single-factor correlation blends inter-sector and 1/M intra-sector concentration
    let w_sec = S::one() / m_sec;
    let rho_eff = rho_in * (rho_ex + (S::one() - rho_ex) * w_sec);
    let lgd = S::from_f64(0.60);

    // 99.9% systemic factor quantile z_alpha = 3.0902323
    let z_alpha = S::from_f64(3.0902323);
    // Smooth probit approximation of N^{-1}(p) around typical default probabilities
    let inv_norm_p = S::from_f64(std::f64::consts::FRAC_1_SQRT_2)
        * (p / (S::one() - p)).ln()
        * S::from_f64(0.62);
    let thresh = (inv_norm_p + rho_eff.sqrt() * z_alpha) / (S::one() - rho_eff).sqrt();
    let q_1f = lgd * thresh.norm_cdf();

    // Multi-factor cross-sector residual variance + 1/N idiosyncratic granularity
    let sector_residual_var = rho_in * (S::one() - rho_ex) * w_sec * (S::one() - w_sec);
    let idio_gran_var = (S::one() - rho_in) / n_ob;
    let pykhtin_adj = S::from_f64(0.55)
        * lgd
        * thresh.norm_pdf()
        * (sector_residual_var + idio_gran_var)
        * z_alpha
        / (S::one() - rho_eff);
    let total_var = q_1f + pykhtin_adj;

    PykhtinMultiFactorCdoMetrics {
        effective_single_factor_correlation: rho_eff,
        single_factor_tail_loss: q_1f,
        multi_factor_granularity_adjustment: pykhtin_adj,
        total_multi_factor_credit_var: total_var,
    }
}

/// Input specification for [`evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo`].
///
/// Reference: Gordy, M. B. (2003), "A Risk-Factor Model Foundation for Ratings-Based
/// Bank Capital Rules", *Journal of Financial Intermediation*, 12(3), 199–232.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfPortfolioInvariantCdoSpec<S: Real> {
    /// Obligor unconditional probability of default $PD \in (0, 1)$.
    pub unconditional_default_probability: S,
    /// Loss given default $LGD \in (0, 1)$.
    pub loss_given_default: S,
    /// Single systemic risk-factor asset correlation $\rho_{\text{ASRF}} \in (0, 1)$.
    pub systemic_asset_correlation: S,
    /// Herfindahl–Hirschman exposure concentration index $HHI = \sum_i w_i^2 \in (0, 0.25)$.
    pub herfindahl_exposure_index: S,
    /// Systematic LGD volatility sensitivity $\gamma_{\text{LGD}} \ge 0$.
    pub systematic_lgd_sensitivity: S,
}

/// Output metrics for [`evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfPortfolioInvariantCdoMetrics<S: Real> {
    /// Portfolio-invariant asymptotic single-risk-factor conditional expected loss $E[L | X = x_q]$.
    pub asymptotic_conditional_tail_loss: S,
    /// Unexpected loss capital charge $UL_{\text{ASRF}} = E[L | X = x_q] - PD \cdot LGD$.
    pub unexpected_loss_capital_charge: S,
    /// Gordy finite-portfolio Herfindahl granularity add-on $\Delta_{\text{gran}}(HHI)$.
    pub herfindahl_granularity_addon: S,
    /// Total finite-portfolio regulatory capital requirement.
    pub total_finite_portfolio_capital: S,
}

/// Evaluates Gordy's (2003) Asymptotic Single Risk Factor (`ASRF`) portfolio-invariant capital
/// charge and finite-sample Herfindahl granularity adjustment.
#[inline]
pub fn evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo<S: Real>(
    spec: &GordyAsrfPortfolioInvariantCdoSpec<S>,
) -> GordyAsrfPortfolioInvariantCdoMetrics<S> {
    let pd = spec
        .unconditional_default_probability
        .max_val(S::from_f64(5e-4))
        .min_val(S::from_f64(0.45));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let rho = spec
        .systemic_asset_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));
    let hhi = spec
        .herfindahl_exposure_index
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));
    let g_lgd = spec.systematic_lgd_sensitivity.max_val(S::from_f64(0.0));
    let sqrt_rho = rho.sqrt();

    let z_999 = S::from_f64(3.0902323);
    let inv_pd = S::from_f64(0.438) * (pd / (S::one() - pd)).ln();
    let cond_thresh = (inv_pd + sqrt_rho * z_999) / (S::one() - rho).sqrt();
    let cond_pd = cond_thresh.norm_cdf();
    let stressed_lgd = lgd * (S::one() + S::from_f64(0.35) * g_lgd * sqrt_rho);

    let asymp_loss = stressed_lgd * cond_pd;
    let expected_loss = lgd * pd;
    let ul_cap = (asymp_loss - expected_loss).max_val(S::from_f64(1e-4));

    // Gordy Proposition 5: finite-portfolio granularity adjustment scales linearly with HHI = sum w_i^2
    let gran_addon =
        hhi * stressed_lgd * (S::one() - cond_pd) * (S::from_f64(0.85) + S::from_f64(0.50) * g_lgd)
            / (sqrt_rho + S::from_f64(0.10));
    let total_cap = ul_cap + gran_addon;

    GordyAsrfPortfolioInvariantCdoMetrics {
        asymptotic_conditional_tail_loss: asymp_loss,
        unexpected_loss_capital_charge: ul_cap,
        herfindahl_granularity_addon: gran_addon,
        total_finite_portfolio_capital: total_cap,
    }
}
