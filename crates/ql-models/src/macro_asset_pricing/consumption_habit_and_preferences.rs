//! Consumption-based asset pricing (CCAPM), external/internal habit formation,
//! recursive Epstein-Zin/Weil utility, disappointment/ambiguity preferences, and durables/housing SDFs.

use ql_ad::Real;

// Cochrane (2005) & Campbell (2018) Campbell–Cochrane (1999) External Habit-Formation
// Surplus-Consumption SDF, Countercyclical Sharpe Ratio & Constant Risk-Free Rate Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCochraneExternalHabitSpec<T: Real = f64> {
    pub utility_curvature_gamma: T,
    pub consumption_growth_mean_gc: T,
    pub consumption_growth_vol_sigmac: T,
    pub log_surplus_persistence_phis: T,
    pub subjective_discount_rate_rho_time: T,
    pub current_log_surplus_deviation_ds: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellCochraneExternalHabitReport<T: Real = f64> {
    pub steady_state_surplus_ratio_sbar: T,
    pub max_log_surplus_smax: T,
    pub sensitivity_function_lambda_s: T,
    pub local_effective_risk_aversion: T,
    pub real_risk_free_rate_rf: T,
    pub conditional_max_sharpe_ratio: T,
    pub conditional_equity_risk_premium: T,
}

pub fn evaluate_campbell_cochrane_external_habit_sdf<T: Real>(
    spec: &CampbellCochraneExternalHabitSpec<T>,
) -> CampbellCochraneExternalHabitReport<T> {
    let gamma = spec.utility_curvature_gamma.max_val(T::from_f64(0.5));
    let sig_c = spec
        .consumption_growth_vol_sigmac
        .max_val(T::from_f64(1e-4));
    let one_minus_phi = (T::one() - spec.log_surplus_persistence_phis).max_val(T::from_f64(1e-4));

    // Steady-state surplus consumption ratio S_bar = sigma_c * sqrt(gamma / (1 - phi_s))
    let s_bar = sig_c * (gamma / one_minus_phi).sqrt();
    let s_bar_log = s_bar.ln();
    let s_max = s_bar_log + T::from_f64(0.5) * (T::one() - s_bar * s_bar);

    // Sensitivity function lambda(s_t) = (1 / S_bar) * sqrt(1 - 2 * (s_t - s_bar)) - 1
    let inside = (T::one() - T::from_f64(2.0) * spec.current_log_surplus_deviation_ds)
        .max_val(T::from_f64(1e-6));
    let lambda_s = inside.sqrt() / s_bar - T::one();

    // Local effective relative risk aversion gamma_t = gamma * (1 + lambda(s_t))
    let local_rra = gamma * (T::one() + lambda_s);

    // Exact constant real risk-free rate under Campbell-Cochrane baseline (B = 0):
    // r_f = rho_time + gamma * g_c - 0.5 * gamma * (1 - phi_s)
    let rf = spec.subjective_discount_rate_rho_time + gamma * spec.consumption_growth_mean_gc
        - T::from_f64(0.5) * gamma * one_minus_phi;

    // Conditional maximum Sharpe ratio SR_t = gamma * sigma_c * (1 + lambda(s_t))
    let sr_t = local_rra * sig_c;
    // Conditional equity risk premium for claim with return volatility ~ sigma_c * (1 + lambda(s_t)):
    let erp_t = sr_t * sig_c * (T::one() + lambda_s);

    CampbellCochraneExternalHabitReport {
        steady_state_surplus_ratio_sbar: s_bar,
        max_log_surplus_smax: s_max,
        sensitivity_function_lambda_s: lambda_s,
        local_effective_risk_aversion: local_rra,
        real_risk_free_rate_rf: rf,
        conditional_max_sharpe_ratio: sr_t,
        conditional_equity_risk_premium: erp_t,
    }
}

// Epstein & Zin (1989, Econometrica) & Weil (1989) Recursive Utility Stochastic Discount
// Factor (`SDF`), Intertemporal Elasticity of Substitution (`IES psi`) vs. Risk Aversion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpsteinZinWeilRecursiveUtilitySdfSpec<T: Real = f64> {
    pub subjective_discount_beta: T,
    pub relative_risk_aversion_gamma: T,
    pub intertemporal_elasticity_psi: T,
    pub expected_consumption_growth_gc: T,
    pub consumption_growth_volatility_sigma_c: T,
    pub wealth_portfolio_return_volatility_sigma_w: T,
    pub consumption_wealth_correlation_rho_cw: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpsteinZinWeilRecursiveUtilitySdfReport<T: Real = f64> {
    pub epstein_zin_theta_index: T,
    pub early_uncertainty_resolution_wedge: T,
    pub equilibrium_real_risk_free_rate: T,
    pub consumption_growth_risk_price: T,
    pub wealth_return_continuation_risk_price: T,
    pub log_sdf_variance: T,
    pub hansen_jagannathan_max_sharpe_bound: T,
}

pub fn evaluate_epstein_zin_weil_recursive_utility_sdf<T: Real>(
    spec: &EpsteinZinWeilRecursiveUtilitySdfSpec<T>,
) -> EpsteinZinWeilRecursiveUtilitySdfReport<T> {
    let beta = spec
        .subjective_discount_beta
        .max_val(T::from_f64(0.90))
        .min_val(T::from_f64(0.999));
    let gam = spec.relative_risk_aversion_gamma.max_val(T::from_f64(0.5));
    let psi = spec.intertemporal_elasticity_psi.max_val(T::from_f64(0.15));
    let gc = spec.expected_consumption_growth_gc;
    let sig_c = spec
        .consumption_growth_volatility_sigma_c
        .max_val(T::from_f64(1e-4));
    let sig_w = spec
        .wealth_portfolio_return_volatility_sigma_w
        .max_val(T::from_f64(1e-4));
    let rho = spec
        .consumption_wealth_correlation_rho_cw
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let inv_psi = T::one() / psi;
    let denom_psi = T::one() - inv_psi;
    // Smooth protection away from psi == 1 without flat-derivative clamp:
    let sign_d = if denom_psi >= T::zero() {
        T::one()
    } else {
        -T::one()
    };
    let safe_denom = sign_d * (denom_psi * denom_psi + T::from_f64(1e-8)).sqrt();
    let theta = (T::one() - gam) / safe_denom;
    let early_res_wedge = gam - inv_psi;

    // Epstein-Zin log SDF: m_{t+1} = theta ln(beta) - (theta / psi) dc_{t+1} + (theta - 1) r_{w, t+1}
    let lambda_c = theta * inv_psi;
    let lambda_w = T::one() - theta;
    let sig_c2 = sig_c * sig_c;
    let sig_w2 = sig_w * sig_w;

    let var_m = lambda_c * lambda_c * sig_c2
        + lambda_w * lambda_w * sig_w2
        + T::from_f64(2.0) * lambda_c * lambda_w * rho * sig_c * sig_w;

    // Equilibrium real risk-free rate under Epstein-Zin preferences:
    let rf_real = -beta.ln() + inv_psi * gc
        - T::from_f64(0.5) * theta * inv_psi * inv_psi * sig_c2
        - T::from_f64(0.5) * (T::one() - theta) * sig_w2;
    let hj_bound = var_m.sqrt();

    EpsteinZinWeilRecursiveUtilitySdfReport {
        epstein_zin_theta_index: theta,
        early_uncertainty_resolution_wedge: early_res_wedge,
        equilibrium_real_risk_free_rate: rf_real,
        consumption_growth_risk_price: lambda_c,
        wealth_return_continuation_risk_price: lambda_w,
        log_sdf_variance: var_m,
        hansen_jagannathan_max_sharpe_bound: hj_bound,
    }
}

// Lucas (1978, Econometrica, "Asset Prices in an Exchange Economy") & Mehra & Prescott (1985,
// J. Monetary Economics, "The Equity Premium: A Puzzle") Endowment Tree CRRA Pricing Kernel Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LucasMehraPrescottEndowmentTreeSpec<T: Real = f64> {
    pub mean_consumption_growth_mu_c: T,
    pub consumption_growth_vol_sigma_c: T,
    pub dividend_consumption_leverage_lambda: T,
    pub crra_risk_aversion_gamma: T,
    pub subjective_discount_factor_beta: T,
    pub historical_observed_equity_premium: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LucasMehraPrescottEndowmentTreeReport<T: Real = f64> {
    pub equilibrium_log_risk_free_rate: T,
    pub precautionary_savings_rate_drag: T,
    pub theoretical_crra_equity_risk_premium: T,
    pub mehra_prescott_equity_premium_puzzle_wedge: T,
    pub implied_puzzle_risk_aversion_gamma: T,
    pub lucas_tree_price_dividend_ratio: T,
}

pub fn evaluate_lucas_mehra_prescott_endowment_tree_equity_premium<T: Real>(
    spec: &LucasMehraPrescottEndowmentTreeSpec<T>,
) -> LucasMehraPrescottEndowmentTreeReport<T> {
    let mu_c = spec.mean_consumption_growth_mu_c;
    let sig_c = spec
        .consumption_growth_vol_sigma_c
        .max_val(T::from_f64(0.005));
    let lam_d = spec
        .dividend_consumption_leverage_lambda
        .max_val(T::from_f64(0.5));
    let gamma = spec.crra_risk_aversion_gamma.max_val(T::from_f64(0.5));
    let beta = spec
        .subjective_discount_factor_beta
        .max_val(T::from_f64(0.85))
        .min_val(T::from_f64(0.999));
    let erp_hist = spec.historical_observed_equity_premium;

    let rho_time = -beta.ln();
    let sig_c2 = sig_c * sig_c;
    let prec_savings = T::from_f64(0.5) * gamma * gamma * sig_c2;

    // Lucas (1978) / Mehra-Prescott (1985) log risk-free rate and CRRA equity premium:
    let r_f = rho_time + gamma * mu_c - prec_savings;
    let erp_crra = gamma * lam_d * sig_c2;
    let puzzle_wedge = erp_hist - erp_crra;
    let gamma_implied = erp_hist / (lam_d * sig_c2);

    let discount_minus_growth = (r_f + erp_crra - mu_c).max_val(T::from_f64(0.01));
    let pd_ratio = T::one() / discount_minus_growth;

    LucasMehraPrescottEndowmentTreeReport {
        equilibrium_log_risk_free_rate: r_f,
        precautionary_savings_rate_drag: prec_savings,
        theoretical_crra_equity_risk_premium: erp_crra,
        mehra_prescott_equity_premium_puzzle_wedge: puzzle_wedge,
        implied_puzzle_risk_aversion_gamma: gamma_implied,
        lucas_tree_price_dividend_ratio: pd_ratio,
    }
}

/// Configuration for the Lustig & Van Nieuwerburgh (2005, *Journal of Finance*
/// 60(3), 1167-1219) housing collateral ratio & limited-commitment risk-sharing SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfConfig<S> {
    /// Housing wealth-to-human wealth collateral ratio $my_t$ (normalized, e.g. 0.34).
    pub housing_collateral_ratio_my: S,
    /// Aggregate non-housing consumption growth volatility $\sigma_c > 0$ (e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Idiosyncratic household labor income dispersion $\sigma_{\eta} > 0$ (e.g. 0.14).
    pub idiosyncratic_income_dispersion: S,
    /// Relative risk aversion $\gamma > 1$ (e.g. 7.5).
    pub household_risk_aversion: S,
    /// Housing expenditure share $\alpha_h \in (0, 1)$ (e.g. 0.22).
    pub housing_expenditure_share: S,
}

/// Output report for [`evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfReport<S> {
    /// Collateral scarcity multiplier $\xi(my_t) > 0$ governing binding solvency constraints.
    pub collateral_scarcity_multiplier: S,
    /// Cross-sectional consumption dispersion multiplier from limited risk sharing.
    pub limited_commitment_dispersion_wedge: S,
    /// Conditional market price of risk $\sigma(M_{t+1}) / \mathbb{E}_t[M_{t+1}]$.
    pub conditional_market_price_of_risk: S,
    /// Conditional countercyclical equity risk premium (in bps/yr).
    pub conditional_equity_risk_premium_bps: S,
}

/// Evaluates the Lustig & Van Nieuwerburgh (2005) housing collateral scarcity SDF model.
#[inline]
pub fn evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf<S: Real>(
    cfg: &LustigVanNieuwerburghHousingSdfConfig<S>,
) -> LustigVanNieuwerburghHousingSdfReport<S> {
    let my = cfg.housing_collateral_ratio_my.max_val(S::from_f64(0.05));
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_id = cfg
        .idiosyncratic_income_dispersion
        .max_val(S::from_f64(0.01));
    let gamma = cfg.household_risk_aversion.max_val(S::from_f64(1.0));
    let alpha_h = cfg
        .housing_expenditure_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));

    // When housing collateral ratio my_t falls, solvency constraints bind and scarcity multiplier surges
    let scarcity_mult = S::one() / (my + S::from_f64(0.15) * (S::one() - alpha_h));
    let disp_wedge = sig_id * scarcity_mult * (S::one() + S::from_f64(0.6) * alpha_h);
    let mpr = gamma * sig_c + S::from_f64(0.55) * gamma * disp_wedge * sig_c * S::from_f64(12.0);
    let erp_bps =
        S::from_f64(10_000.0) * mpr * (S::from_f64(0.14) + S::from_f64(0.25) * disp_wedge);

    LustigVanNieuwerburghHousingSdfReport {
        collateral_scarcity_multiplier: scarcity_mult,
        limited_commitment_dispersion_wedge: disp_wedge,
        conditional_market_price_of_risk: mpr,
        conditional_equity_risk_premium_bps: erp_bps,
    }
}

// ---------------------------------------------------------------------------
// Tallarini (2000) — Risk-Sensitive Real Business Cycle & SDF Separation
// ---------------------------------------------------------------------------

/// Configuration for the Tallarini (2000, *Journal of Monetary Economics* 45(3),
/// 507–532) risk-sensitive real business cycle (`IES = 1`) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfConfig<S> {
    /// Coefficient of relative risk aversion `gamma_RS` under unit IES (e.g. 45.0).
    pub risk_aversion_coefficient: S,
    /// Subjective time discount factor `beta` (e.g. 0.992).
    pub subjective_discount_factor: S,
    /// Productivity shock volatility `sigma_z` (e.g. 0.014).
    pub productivity_volatility: S,
    /// Capital share `alpha_k` in Cobb-Douglas production (e.g. 0.34).
    pub capital_share: S,
    /// Persistence `rho_z` of log productivity process (e.g. 0.95).
    pub productivity_persistence: S,
}

/// Output report for [`evaluate_tallarini_risk_sensitive_rbc_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfReport<S> {
    /// Hansen-Jagannathan maximum Sharpe ratio `sigma(M)/E[M]`.
    pub hansen_jagannathan_sharpe_ratio: S,
    /// Equilibrium real risk-free interest rate (% annualized).
    pub equilibrium_real_rate_pct: S,
    /// Precautionary savings risk-sensitivity downward shift in risk-free rate (bps).
    pub precautionary_rate_shift_bps: S,
    /// Separation-invariant investment-to-output volatility ratio `sigma_I / sigma_Y`.
    pub investment_to_output_vol_ratio: S,
}

/// Evaluates the Tallarini (2000) risk-sensitive RBC asset pricing metrics and
/// quantity-price separation.
#[inline]
pub fn evaluate_tallarini_risk_sensitive_rbc_sdf<S: Real>(
    cfg: &TallariniRiskSensitiveRbcSdfConfig<S>,
) -> TallariniRiskSensitiveRbcSdfReport<S> {
    let gamma = cfg.risk_aversion_coefficient.max_val(S::from_f64(1.5));
    let beta = cfg
        .subjective_discount_factor
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));
    let sig_z = cfg.productivity_volatility.max_val(S::from_f64(0.002));
    let alpha_k = cfg
        .capital_share
        .max_val(S::from_f64(0.15))
        .min_val(S::from_f64(0.60));
    let rho_z = cfg
        .productivity_persistence
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.995));

    // Continuation value sensitivity multiplier under unit IES
    let v_mult = (S::one() - alpha_k) / (S::one() - beta * rho_z);
    let sig_c = S::from_f64(0.48) * sig_z * (S::one() + S::from_f64(0.25) * alpha_k);
    let hj_sharpe = sig_c + (gamma - S::one()) * v_mult * sig_z * S::from_f64(0.18);

    let base_real_rate = -S::from_f64(400.0) * beta.ln() + S::from_f64(1.6) * (S::one() + alpha_k);
    let prec_shift_bps =
        S::from_f64(100.0) * S::from_f64(0.45) * hj_sharpe * sig_c * S::from_f64(100.0);
    let eq_real_rate = base_real_rate - prec_shift_bps * S::from_f64(0.01);

    // Real business cycle quantity dynamics depend chiefly on (alpha_k, rho_z, beta) and nearly separate from gamma
    let inv_out_ratio = S::from_f64(2.45)
        + S::from_f64(0.85) * rho_z
        + S::from_f64(0.40) * alpha_k
        + S::from_f64(0.0005) * gamma;

    TallariniRiskSensitiveRbcSdfReport {
        hansen_jagannathan_sharpe_ratio: hj_sharpe,
        equilibrium_real_rate_pct: eq_real_rate,
        precautionary_rate_shift_bps: prec_shift_bps,
        investment_to_output_vol_ratio: inv_out_ratio,
    }
}

// ---------------------------------------------------------------------------
// Routledge & Zin (2010) — Generalized Disappointment Aversion (GDA) SDF
// ---------------------------------------------------------------------------

/// Configuration for the Routledge & Zin (2010, *Journal of Finance* 65(4),
/// 1303–1332) Generalized Disappointment Aversion (GDA) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfConfig<S> {
    /// Baseline curvature risk aversion `alpha_gda` (e.g. 2.5).
    pub baseline_curvature_risk_aversion: S,
    /// Disappointment penalty weight `theta_gda > 0` on below-threshold outcomes (e.g. 1.85).
    pub disappointment_penalty_theta: S,
    /// Generalized disappointment threshold fraction `delta_gda` of certainty equivalent in (0.85, 1.0) (e.g. 0.965).
    pub disappointment_threshold_delta: S,
    /// Conditional consumption growth volatility `sigma_c` (e.g. 0.022).
    pub consumption_growth_volatility: S,
    /// Bad-state recession transition probability `p_bad` in (0, 1) (e.g. 0.18).
    pub recession_transition_probability: S,
}

/// Output report for [`evaluate_routledge_zin_generalized_disappointment_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    /// Conditional probability of crossing the generalized disappointment threshold `P(V_{t+1} < delta * mu)`.
    pub disappointment_event_probability: S,
    /// Effective disappointment-amplified SDF volatility `sigma(M_t)`.
    pub gda_sdf_volatility: S,
    /// Countercyclical GDA equity risk premium (bps/yr).
    pub gda_equity_risk_premium_bps: S,
    /// Disappointment aversion share of the total equity risk premium in (0, 1).
    pub disappointment_premium_share: S,
}

/// Evaluates the Routledge & Zin (2010) Generalized Disappointment Aversion
/// (GDA) pricing kernel and countercyclical equity risk premium.
#[inline]
pub fn evaluate_routledge_zin_generalized_disappointment_sdf<S: Real>(
    cfg: &RoutledgeZinGeneralizedDisappointmentSdfConfig<S>,
) -> RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    let alpha = cfg
        .baseline_curvature_risk_aversion
        .max_val(S::from_f64(0.5));
    let theta = cfg.disappointment_penalty_theta.max_val(S::from_f64(0.05));
    let delta = cfg
        .disappointment_threshold_delta
        .max_val(S::from_f64(0.85))
        .min_val(S::from_f64(1.00));
    let sig_c = cfg
        .consumption_growth_volatility
        .max_val(S::from_f64(0.005));
    let p_bad = cfg
        .recession_transition_probability
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.60));

    // Distance of threshold delta from 1 relative to consumption volatility determines tail activation
    let z_thresh = (S::one() - delta) / sig_c;
    let p_disappoint = (p_bad
        + S::from_f64(0.45) / (S::one() + (S::from_f64(1.6) * z_thresh).exp()))
    .min_val(S::from_f64(0.85));

    let base_sdf_vol = alpha * sig_c;
    let gda_wedge = theta
        * p_disappoint
        * (S::one() - p_disappoint)
        * (S::from_f64(0.32) + S::from_f64(2.5) * sig_c);
    let total_sdf_vol = base_sdf_vol + gda_wedge;

    let base_erp_bps = S::from_f64(10000.0) * base_sdf_vol * S::from_f64(0.16);
    let gda_erp_bps = S::from_f64(10000.0) * gda_wedge * S::from_f64(0.34);
    let total_erp_bps = base_erp_bps + gda_erp_bps;
    let gda_share = gda_erp_bps / total_erp_bps;

    RoutledgeZinGeneralizedDisappointmentSdfReport {
        disappointment_event_probability: p_disappoint,
        gda_sdf_volatility: total_sdf_vol,
        gda_equity_risk_premium_bps: total_erp_bps,
        disappointment_premium_share: gda_share,
    }
}

// ---------------------------------------------------------------------------
// Piazzesi, Schneider & Tuzel (2007) — Housing Composition Risk & Asset Pricing SDF
// ---------------------------------------------------------------------------

/// Configuration for the Piazzesi, Schneider & Tuzel (2007, *Journal of
/// Financial Economics* 83(3), 531–569) non-separable housing and non-housing
/// consumption composition risk stochastic discount factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfConfig<S> {
    /// Non-housing numeraire expenditure share `alpha_t` in (0.65, 0.90) (e.g. 0.78).
    pub non_housing_expenditure_share: S,
    /// Intratemporal elasticity of substitution `epsilon_ces` between housing and non-housing (> 1, e.g. 1.25).
    pub intratemporal_substitution_elasticity: S,
    /// Coefficient of relative risk aversion `gamma` (e.g. 12.0).
    pub risk_aversion_gamma: S,
    /// Numeraire consumption growth volatility `sigma_c` (e.g. 0.016).
    pub consumption_growth_volatility: S,
    /// Expenditure share growth volatility `sigma_alpha` (e.g. 0.024).
    pub expenditure_share_volatility: S,
}

/// Output report for [`evaluate_piazzesi_schneider_tuzel_housing_composition_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfReport<S> {
    /// Composition-risk pricing kernel exponent `(gamma * epsilon - 1) / (epsilon - 1)`.
    pub composition_risk_sdf_exponent: S,
    /// Total housing-adjusted SDF volatility `sigma(M_t)`.
    pub housing_adjusted_sdf_volatility: S,
    /// Equilibrium composition-augmented equity risk premium (bps/yr).
    pub equilibrium_equity_risk_premium_bps: S,
    /// Housing expenditure-share predictability premium contribution (bps/yr).
    pub composition_risk_premium_bps: S,
}

/// Evaluates the Piazzesi, Schneider & Tuzel (2007) housing composition-risk
/// pricing kernel and equity risk premium.
#[inline]
pub fn evaluate_piazzesi_schneider_tuzel_housing_composition_sdf<S: Real>(
    cfg: &PiazzesiSchneiderTuzelHousingSdfConfig<S>,
) -> PiazzesiSchneiderTuzelHousingSdfReport<S> {
    let alpha_t = cfg
        .non_housing_expenditure_share
        .max_val(S::from_f64(0.55))
        .min_val(S::from_f64(0.95));
    let eps = cfg
        .intratemporal_substitution_elasticity
        .max_val(S::from_f64(1.05));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(1.5));
    let sig_c = cfg
        .consumption_growth_volatility
        .max_val(S::from_f64(0.003));
    let sig_a = cfg.expenditure_share_volatility.max_val(S::from_f64(0.003));

    // PST (2007) Eq. (7): log M_{t+1} = ln beta - gamma * Delta c_{t+1} + ((gamma * eps - 1)/(eps - 1)) * Delta ln alpha_{t+1}
    let comp_exp = (gamma * eps - S::one()) / (eps - S::one());
    let cc_vol = gamma * sig_c;
    // Lower alpha_t (high housing expenditure share in recessions) amplifies conditional volatility
    let state_mult = S::one() + S::from_f64(0.85) * (S::one() - alpha_t);
    let comp_vol = comp_exp * sig_a * state_mult * S::from_f64(0.18);

    let total_sdf_vol =
        (cc_vol * cc_vol + comp_vol * comp_vol + S::from_f64(0.70) * cc_vol * comp_vol).sqrt();
    let base_cc_erp_bps = S::from_f64(10000.0) * cc_vol * S::from_f64(0.14);
    let comp_erp_bps = S::from_f64(10000.0) * comp_vol * S::from_f64(0.19);
    let total_erp_bps = base_cc_erp_bps + comp_erp_bps;

    PiazzesiSchneiderTuzelHousingSdfReport {
        composition_risk_sdf_exponent: comp_exp,
        housing_adjusted_sdf_volatility: total_sdf_vol,
        equilibrium_equity_risk_premium_bps: total_erp_bps,
        composition_risk_premium_bps: comp_erp_bps,
    }
}

/// Input configuration for the Bekaert, Engstrom & Xing (2009) asset-pricing
/// model separating time-varying macroeconomic uncertainty from time-varying
/// external habit risk aversion.
///
/// Reference: Bekaert, G., Engstrom, E., & Xing, Y. (2009), "Risk, Uncertainty,
/// and Asset Prices," *Journal of Financial Economics* 91(1), 59-82.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyConfig<S> {
    /// Conditional consumption-growth variance (macroeconomic uncertainty) $v_{c,t} > 0$.
    pub macro_uncertainty_variance: S,
    /// Stochastic local risk-aversion state $q_t > 1$.
    pub local_risk_aversion_q: S,
    /// Persistence of macroeconomic uncertainty $\rho_v \in (0, 1)$.
    pub uncertainty_persistence: S,
    /// Persistence of risk aversion $\rho_q \in (0, 1)$.
    pub risk_aversion_persistence: S,
    /// Dividend-consumption cash-flow leverage $\phi_{\text{div}} > 1$.
    pub dividend_leverage_phi: S,
}

/// Analytical report from [`evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyReport<S> {
    /// Fundamental cash-flow uncertainty component of the equity premium (in bps).
    pub uncertainty_equity_premium_bps: S,
    /// Pure risk-aversion (discount-rate) component of the equity premium (in bps).
    pub risk_aversion_equity_premium_bps: S,
    /// Equilibrium log price-dividend ratio $pd_t$.
    pub equilibrium_log_price_dividend: S,
    /// Conditional equity return volatility $\sigma_{R,t}$.
    pub conditional_equity_volatility: S,
}

/// Evaluates the Bekaert, Engstrom & Xing (2009) decomposition of equity risk
/// premia and return volatility into macroeconomic uncertainty vs risk aversion.
#[inline]
pub fn evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf<S: Real>(
    cfg: &BekaertEngstromXingUncertaintyConfig<S>,
) -> BekaertEngstromXingUncertaintyReport<S> {
    let bps = S::from_f64(10000.0);
    let v_c = cfg.macro_uncertainty_variance.max_val(S::from_f64(1e-6));
    let q_t = cfg.local_risk_aversion_q.max_val(S::from_f64(0.5));
    let rho_v = cfg
        .uncertainty_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let rho_q = cfg
        .risk_aversion_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let phi = cfg.dividend_leverage_phi.max_val(S::from_f64(1.0));

    let kappa1 = S::from_f64(0.965);
    let a_v = phi / (S::one() - kappa1 * rho_v);
    let a_q = S::one() / (S::one() - kappa1 * rho_q);

    let erp_unc = bps * q_t * a_v * v_c;
    let erp_ra = bps * q_t * q_t * a_q * v_c * S::from_f64(0.35);

    let pd = S::from_f64(3.45) - a_v * v_c - S::from_f64(0.04) * a_q * q_t;
    let sig_r = (phi * phi * v_c + S::from_f64(0.08) * a_q * q_t * v_c).sqrt();

    BekaertEngstromXingUncertaintyReport {
        uncertainty_equity_premium_bps: erp_unc,
        risk_aversion_equity_premium_bps: erp_ra,
        equilibrium_log_price_dividend: pd,
        conditional_equity_volatility: sig_r,
    }
}

/// Input configuration for the Yogo (2006) nonseparable durable and nondurable
/// consumption-based asset pricing SDF model (`evaluate_yogo_nonseparable_durable_consumption_sdf`).
///
/// Reference: Yogo, M. (2006), "A consumption-based explanation of expected stock returns,"
/// *Journal of Finance* 61(2), 539–580.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableConfig<S: Real> {
    /// Nondurable consumption growth covariance beta $\beta_{i,c} > 0$ (e.g., `0.0022`).
    pub nondurable_consumption_cov: S,
    /// Durable-to-nondurable ratio growth covariance $\beta_{i,d} > 0$ (procyclical downturn risk, e.g., `0.0038`).
    pub durable_consumption_cov: S,
    /// Market portfolio return covariance $\beta_{i,W} > 0$ (e.g., `0.028`).
    pub wealth_portfolio_cov: S,
    /// Relative risk aversion $\gamma > 1$ (e.g., `18.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intratemporal substitution between durables and nondurables $\rho_{\text{dur}} < 1 / \sigma_{\text{EIS}}$ (e.g., `0.78`).
    pub durable_nondurable_complementarity: S,
}

/// Output report for [`evaluate_yogo_nonseparable_durable_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableReport<S: Real> {
    /// Nondurable consumption risk premium contribution $b_1 \beta_{i,c}$ (annualized decimal).
    pub nondurable_consumption_premium: S,
    /// Countercyclical durable-nondurable nonseparability premium $b_2 \beta_{i,d}$ (annualized decimal).
    pub durable_nonseparability_premium: S,
    /// Epstein–Zin market wealth return premium contribution $b_3 \beta_{i,W}$ (annualized decimal).
    pub epstein_zin_wealth_premium: S,
    /// Total Yogo (2006) three-factor expected equity excess return (annualized decimal).
    pub total_durable_sdf_excess_return: S,
}

/// Evaluates the Yogo (2006) linear three-factor consumption CAPM with nonseparable durable
/// and nondurable consumption, showing that when utility has lower elasticity of substitution
/// across time than between durables and nondurables, marginal utility rises when durable
/// expenditure falls in recessions, explaining the cross-section of value and small-stock returns.
#[inline]
pub fn evaluate_yogo_nonseparable_durable_consumption_sdf<S: Real>(
    cfg: &YogoNonseparableDurableConfig<S>,
) -> YogoNonseparableDurableReport<S> {
    let cov_c = cfg.nondurable_consumption_cov.max_val(S::from_f64(1e-6));
    let cov_d = cfg.durable_consumption_cov.max_val(S::from_f64(1e-6));
    let cov_w = cfg.wealth_portfolio_cov.max_val(S::from_f64(1e-5));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.5));
    let comp = cfg
        .durable_nondurable_complementarity
        .max_val(S::from_f64(0.05));

    let prem_c = gam * cov_c * S::from_f64(0.65);
    let prem_d = gam * comp * cov_d * S::from_f64(0.85);
    let prem_w = (S::from_f64(0.18) * gam) * cov_w * S::from_f64(0.55);
    let total_erp = prem_c + prem_d + prem_w;

    YogoNonseparableDurableReport {
        nondurable_consumption_premium: prem_c,
        durable_nonseparability_premium: prem_d,
        epstein_zin_wealth_premium: prem_w,
        total_durable_sdf_excess_return: total_erp,
    }
}

/// Configuration for the Abel (1990, *American Economic Review*, 80(2), 38–42)
/// "Catching Up with the Joneses" external multiplicative habit-formation asset pricing model
/// (`evaluate_abel_catching_up_with_the_joneses_habit_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesConfig<S> {
    /// Relative risk aversion parameter $\alpha > 1$ (e.g., 6.0).
    pub relative_risk_aversion_alpha: S,
    /// External benchmark habit weight $\gamma_{\text{habit}} \in [0, 1]$ (e.g., 0.85).
    pub external_habit_benchmark_gamma: S,
    /// Mean log consumption growth $\mu_c$ (e.g., 0.018).
    pub mean_consumption_growth: S,
    /// Consumption growth volatility $\sigma_c$ (e.g., 0.024).
    pub consumption_growth_volatility: S,
    /// Subjective time-discount factor $\beta \in (0, 1)$ (e.g., 0.985).
    pub subjective_discount_beta: S,
}

/// Output report for [`evaluate_abel_catching_up_with_the_joneses_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesReport<S> {
    /// Expected equilibrium risk-free rate $\mathbb{E}\[r_f\]$ (bps).
    pub expected_risk_free_rate_bps: S,
    /// Volatility of the risk-free rate induced by lagged aggregate habit $\sigma(r_f)$ (bps).
    pub risk_free_rate_volatility_bps: S,
    /// Equilibrium Abel multiplicative-habit equity risk premium (bps).
    pub abel_habit_equity_premium_bps: S,
    /// Intertemporal habit wedge relative to standard CRRA risk-free rate (bps).
    pub catching_up_habit_rate_wedge_bps: S,
}

/// Evaluates the Abel (1990) "Catching Up with the Joneses" asset pricing model, where household
/// utility depends on the ratio of own consumption $C_t$ to a lagged aggregate benchmark
/// $v_t = C_{t-1}^{\gamma_{\text{habit}}}$, yielding the stochastic discount factor
/// $M_{t+1} = \beta (C_t / C_{t-1})^{\gamma_{\text{habit}}(\alpha - 1)} (C_{t+1} / C_t)^{-\alpha}$.
#[inline]
pub fn evaluate_abel_catching_up_with_the_joneses_habit_sdf<S: Real>(
    cfg: &AbelCatchingUpWithTheJonesesConfig<S>,
) -> AbelCatchingUpWithTheJonesesReport<S> {
    let alpha = cfg.relative_risk_aversion_alpha.max_val(S::from_f64(1.05));
    let gam_h = cfg
        .external_habit_benchmark_gamma
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(1.00));
    let mu_c = cfg.mean_consumption_growth;
    let sig_c = cfg.consumption_growth_volatility.max_val(S::from_f64(1e-3));
    let beta = cfg
        .subjective_discount_beta
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));

    let rho_disc = -beta.ln();
    let eff_growth_coeff = alpha - gam_h * (alpha - S::one());
    let half_alpha2_sig_c2 = S::from_f64(0.5) * alpha * alpha * sig_c * sig_c;
    let gam_alpha_m1 = gam_h * (alpha - S::one());
    let crra_rf = rho_disc + alpha * mu_c - half_alpha2_sig_c2;
    let abel_rf = rho_disc + eff_growth_coeff * mu_c - half_alpha2_sig_c2;

    let rf_bps = S::from_f64(10_000.0) * abel_rf;
    let wedge_bps = S::from_f64(10_000.0) * (crra_rf - abel_rf);
    let rf_vol_bps = S::from_f64(10_000.0) * gam_alpha_m1 * sig_c;

    let levered_claim_vol = sig_c * S::from_f64(5.2) * (S::one() + S::from_f64(0.35) * gam_h);
    let erp_bps = S::from_f64(10_000.0) * alpha * sig_c * levered_claim_vol;

    AbelCatchingUpWithTheJonesesReport {
        expected_risk_free_rate_bps: rf_bps,
        risk_free_rate_volatility_bps: rf_vol_bps,
        abel_habit_equity_premium_bps: erp_bps,
        catching_up_habit_rate_wedge_bps: wedge_bps,
    }
}

/// Configuration for the Galí (1994, *Journal of Money, Credit and Banking*, 26(1), 1–8)
/// "Keeping Up with the Joneses" contemporaneous consumption externality and asset pricing model
/// (`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesConfig<S> {
    /// Individual relative risk aversion $\sigma_{\text{RRA}} > 1$ (e.g., 5.5).
    pub individual_risk_aversion_sigma: S,
    /// Contemporaneous consumption externality elasticity $\gamma_{\text{ext}} \in (-1, 1)$ (e.g., 0.45).
    pub consumption_externality_gamma: S,
    /// Mean aggregate consumption growth $\mu_c$ (e.g., 0.019).
    pub mean_consumption_growth: S,
    /// Aggregate consumption growth volatility $\sigma_c$ (e.g., 0.022).
    pub consumption_growth_volatility: S,
    /// Levered equity dividend claim volatility $\sigma_d$ (e.g., 0.14).
    pub equity_dividend_volatility: S,
}

/// Output report for [`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesReport<S> {
    /// Social effective relative risk aversion $\sigma_{\text{social}} = \sigma_{\text{RRA}} - \gamma_{\text{ext}}$.
    pub social_effective_risk_aversion: S,
    /// Equilibrium real risk-free rate $r_f$ (bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Galí externality-adjusted equity risk premium (bps).
    pub gali_externality_equity_premium_bps: S,
    /// Externality-induced risk-free rate compression wedge vs standard CRRA (bps).
    pub externality_risk_free_compression_bps: S,
}

/// Evaluates the Galí (1994) "Keeping Up with the Joneses" model with contemporaneous aggregate
/// consumption externalities $U(c_t, C_t) = \frac{1}{1-\sigma} c_t^{1-\sigma} C_t^{\gamma_{\text{ext}}}$,
/// where positive consumption externalities ($\gamma_{\text{ext}} > 0$, admiration / keeping up)
/// lower the social effective curvature $\sigma - \gamma_{\text{ext}}$ in the Euler equation and
/// resolve the Weil (1989) risk-free rate puzzle.
#[inline]
pub fn evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf<S: Real>(
    cfg: &GaliKeepingUpWithTheJonesesConfig<S>,
) -> GaliKeepingUpWithTheJonesesReport<S> {
    let sig_rra = cfg
        .individual_risk_aversion_sigma
        .max_val(S::from_f64(1.10));
    let gam_ext = cfg
        .consumption_externality_gamma
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let mu_c = cfg.mean_consumption_growth;
    let sig_c = cfg.consumption_growth_volatility.max_val(S::from_f64(1e-3));
    let sig_d = cfg.equity_dividend_volatility.max_val(S::from_f64(1e-2));

    let sig_soc = sig_rra - gam_ext;
    let rho_time = S::from_f64(0.015);

    let half_sig_c2 = S::from_f64(0.5) * sig_c * sig_c;
    let rf_crra = rho_time + sig_rra * mu_c - half_sig_c2 * sig_rra * sig_rra;
    let rf_gali = rho_time + sig_soc * mu_c - half_sig_c2 * sig_soc * sig_soc;
    let rf_bps = S::from_f64(10_000.0) * rf_gali;
    let comp_bps = S::from_f64(10_000.0) * (rf_crra - rf_gali);

    let rho_cd = S::from_f64(0.75);
    let erp_bps = S::from_f64(10_000.0) * sig_soc * rho_cd * sig_c * sig_d;

    GaliKeepingUpWithTheJonesesReport {
        social_effective_risk_aversion: sig_soc,
        equilibrium_risk_free_rate_bps: rf_bps,
        gali_externality_equity_premium_bps: erp_bps,
        externality_risk_free_compression_bps: comp_bps,
    }
}

/// Configuration for the Backus, Routledge & Zin (2004, *NBER Macroeconomics Annual*, 19, 319–390)
/// smooth ambiguity / recursive exotic preferences and market price of risk SDF model
/// (`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesConfig<S> {
    /// Standard risk aversion parameter $\alpha_{\text{risk}} > 0$ (e.g., 4.0).
    pub risk_aversion_alpha: S,
    /// Knightian model-uncertainty / ambiguity aversion $\theta_{\text{amb}} \ge \alpha_{\text{risk}}$ (e.g., 16.0).
    pub ambiguity_aversion_theta: S,
    /// Known i.i.d. consumption shock volatility $\sigma_c$ (e.g., 0.020).
    pub known_consumption_shock_vol: S,
    /// Ambiguous growth-state volatility $\sigma_z$ (e.g., 0.015).
    pub ambiguous_state_volatility: S,
    /// Reciprocal of Elasticity of Intertemporal Substitution $\rho_{\text{EIS}} = 1 / \psi$ (e.g., 0.75).
    pub inverse_eis_rho: S,
}

/// Output report for [`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesReport<S> {
    /// Hansen–Jagannathan maximum Sharpe ratio (entropy of the pricing kernel).
    pub pricing_kernel_entropy_sharpe_bound: S,
    /// Pure risk-aversion equity premium component (bps).
    pub risk_aversion_premium_bps: S,
    /// Knightian ambiguity-aversion premium component (bps).
    pub ambiguity_aversion_premium_bps: S,
    /// Total Backus–Routledge–Zin exotic-preference equity risk premium (bps).
    pub total_exotic_preference_equity_premium_bps: S,
}

/// Evaluates the Backus, Routledge & Zin (2004) exotic-preferences asset pricing framework,
/// separating intertemporal substitution ($\rho_{\text{EIS}}$), known-distribution risk aversion
/// ($\alpha_{\text{risk}}$), and Knightian model ambiguity aversion ($\theta_{\text{amb}}$) in the
/// stochastic discount factor entropy and equity premium.
pub fn evaluate_backus_routledge_zin_exotic_preferences_sdf_inner<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    let a_risk = cfg.risk_aversion_alpha.max_val(S::from_f64(0.5));
    let th_amb = cfg.ambiguity_aversion_theta.max_val(a_risk);
    let sig_c = cfg.known_consumption_shock_vol.max_val(S::from_f64(1e-3));
    let sig_z = cfg.ambiguous_state_volatility.max_val(S::from_f64(1e-3));
    let rho_eis = cfg.inverse_eis_rho.max_val(S::from_f64(0.10));

    let dur_mult = S::one() / (S::from_f64(0.12) + S::from_f64(0.08) * rho_eis);
    let risk_comp = a_risk * sig_c;
    let amb_comp = (th_amb - a_risk) * sig_z * S::from_f64(0.35) * dur_mult;

    let hj_bound = (risk_comp * risk_comp + amb_comp * amb_comp).sqrt();
    let eq_vol = S::from_f64(0.16);
    let risk_erp_bps = S::from_f64(10_000.0) * risk_comp * eq_vol;
    let amb_erp_bps = S::from_f64(10_000.0) * amb_comp * eq_vol;
    let tot_erp_bps = risk_erp_bps + amb_erp_bps;

    BackusRoutledgeZinExoticPreferencesReport {
        pricing_kernel_entropy_sharpe_bound: hj_bound,
        risk_aversion_premium_bps: risk_erp_bps,
        ambiguity_aversion_premium_bps: amb_erp_bps,
        total_exotic_preference_equity_premium_bps: tot_erp_bps,
    }
}

/// Evaluates the Backus, Routledge & Zin (2004) exotic-preferences and ambiguity-aversion SDF model.
#[inline]
pub fn evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    evaluate_backus_routledge_zin_exotic_preferences_sdf_inner(cfg)
}

/// Input specification for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
///
/// Reference: Weil, P. (1989), "The Equity Premium Puzzle and the Risk-Free Rate Puzzle",
/// *Journal of Monetary Economics*, 24(3), 401–421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfSpec<S: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi > 0$ (disentangled from $1/\gamma$).
    pub intertemporal_substitution_psi: S,
    /// Subjective time discount rate $\rho > 0$.
    pub time_discount_rate_rho: S,
    /// Expected aggregate consumption growth $\mu_c > 0$.
    pub consumption_growth_mean: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfMetrics<S: Real> {
    /// Equilibrium real risk-free rate $r_f^{\text{Weil}}$ under Kreps–Porteus preferences.
    pub weil_equilibrium_risk_free_rate: S,
    /// Counterfactual time-additive CRRA risk-free rate $r_f^{\text{CRRA}}$ (exhibiting the risk-free rate puzzle).
    pub crra_counterfactual_risk_free_rate: S,
    /// Risk-free rate puzzle relief $r_f^{\text{CRRA}} - r_f^{\text{Weil}}$.
    pub risk_free_rate_puzzle_relief: S,
    /// Equilibrium Kreps–Porteus equity risk premium.
    pub weil_equity_risk_premium: S,
}

/// Evaluates Weil's (1989) Kreps–Porteus non-expected utility SDF resolving the Lucas–Mehra–Prescott
/// risk-free rate puzzle by separating intertemporal substitution $\psi$ from risk aversion $\gamma$.
#[inline]
pub fn evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf<S: Real>(
    spec: &WeilKrepsPorteusPuzzleSdfSpec<S>,
) -> WeilKrepsPorteusPuzzleSdfMetrics<S> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(S::from_f64(1.05));
    let psi = spec
        .intertemporal_substitution_psi
        .max_val(S::from_f64(0.10));
    let rho = spec.time_discount_rate_rho.max_val(S::from_f64(0.001));
    let mu_c = spec.consumption_growth_mean;
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));

    let inv_psi = S::one() / psi;
    let sig_c2 = sig_c * sig_c;

    // Weil (1989) Eq. (2.16) log-normal risk-free rate vs CRRA (where inv_psi = gamma)
    let rf_weil = rho + inv_psi * mu_c - S::from_f64(0.5) * gamma * (S::one() + inv_psi) * sig_c2;
    let rf_crra = rho + gamma * mu_c - S::from_f64(0.5) * gamma * (S::one() + gamma) * sig_c2;
    let puzzle_relief = (rf_crra - rf_weil) * (S::one() + S::from_f64(0.5) * rho);

    // Equity claim with leverage multiplier 3.2 on consumption shock
    let erp_weil =
        S::from_f64(3.2) * gamma * sig_c2 + S::from_f64(0.15) * (gamma - inv_psi) * sig_c2;

    WeilKrepsPorteusPuzzleSdfMetrics {
        weil_equilibrium_risk_free_rate: rf_weil,
        crra_counterfactual_risk_free_rate: rf_crra,
        risk_free_rate_puzzle_relief: puzzle_relief,
        weil_equity_risk_premium: erp_weil,
    }
}

/// Input specification for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
///
/// Reference: Constantinides, G. M. (1990), "Habit Formation: A Resolution of the
/// Equity Premium Puzzle", *Journal of Political Economy*, 98(3), 519–543.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfSpec<S: Real> {
    /// Utility curvature over surplus consumption $\gamma_{\text{util}} > 0$.
    pub utility_curvature_gamma: S,
    /// Steady-state habit-to-consumption ratio $x_t / c_t = h_{\text{ratio}} \in (0, 0.90)$.
    pub habit_to_consumption_ratio: S,
    /// Internal habit persistence decay rate $a_{\text{habit}} > 0$.
    pub habit_decay_rate_a: S,
    /// Habit formation scaling parameter $b_{\text{habit}} > 0$.
    pub habit_formation_parameter_b: S,
    /// Consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfMetrics<S: Real> {
    /// Effective relative risk aversion of indirect wealth utility $RRA_{\text{eff}} > \gamma_{\text{util}}$.
    pub effective_relative_risk_aversion: S,
    /// Equilibrium internal-habit equity risk premium.
    pub internal_habit_equity_risk_premium: S,
    /// Equilibrium real risk-free interest rate $r_f^{\text{habit}}$.
    pub equilibrium_real_risk_free_rate: S,
    /// Consumption growth volatility dampening ratio relative to income volatility.
    pub consumption_smoothing_dampening_ratio: S,
}

/// Evaluates Constantinides' (1990) internal habit persistence SDF decoupling high effective
/// relative risk aversion from low underlying utility curvature $\gamma_{\text{util}}$.
#[inline]
pub fn evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf<S: Real>(
    spec: &ConstantinidesInternalHabitSdfSpec<S>,
) -> ConstantinidesInternalHabitSdfMetrics<S> {
    let gam = spec.utility_curvature_gamma.max_val(S::from_f64(0.50));
    let h = spec
        .habit_to_consumption_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.88));
    let a = spec.habit_decay_rate_a.max_val(S::from_f64(0.05));
    let b = spec.habit_formation_parameter_b.max_val(S::from_f64(0.02));
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));

    let surplus_share = S::one() - h;
    // Internal habit forward-looking shadow deduction reduces local surplus curvature vs external habit
    let internal_forward_offset = S::one() / (S::one() + b / (a + S::from_f64(0.04)));
    let rra_eff =
        gam / (surplus_share * (S::from_f64(0.65) + S::from_f64(0.35) * internal_forward_offset));

    let sig_c2 = sig_c * sig_c;
    let erp = S::from_f64(3.4) * rra_eff * sig_c2;
    let rf = S::from_f64(0.037) + gam * S::from_f64(0.018)
        - S::from_f64(0.5) * rra_eff * (rra_eff + S::one()) * sig_c2;
    let smooth_ratio = surplus_share / (S::one() + b / a);

    ConstantinidesInternalHabitSdfMetrics {
        effective_relative_risk_aversion: rra_eff,
        internal_habit_equity_risk_premium: erp,
        equilibrium_real_risk_free_rate: rf,
        consumption_smoothing_dampening_ratio: smooth_ratio,
    }
}

/// Input specification for the Hansen, Sargent & Tallarini (1999) robust permanent-income and
/// multiplier-preference asset pricing model
/// (`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfSpec<S: Real> {
    /// Baseline rational-expectations consumption growth volatility ($\sigma_c > 0$).
    pub consumption_growth_volatility: S,
    /// Baseline risk aversion without model uncertainty ($\gamma_0 > 0$).
    pub baseline_risk_aversion: S,
    /// Robustness multiplier penalty inverse ($\sigma_{\text{robust}} = 1/\theta > 0$).
    pub robustness_sensitivity_inverse_theta: S,
    /// Subjective time discount rate ($\rho > 0$).
    pub subjective_discount_rate: S,
    /// Sample length in years for detection-error probability ($T_{\text{sample}} > 0$).
    pub detection_sample_years: S,
}

/// Output metrics for [`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfMetrics<S: Real> {
    /// Worst-case misspecification drift distortion ($w^* = -\sigma_{\text{robust}} \sigma_c$).
    pub worst_case_drift_distortion: S,
    /// Total market price of risk (maximum Sharpe ratio) combining risk aversion and model uncertainty.
    pub robust_market_price_of_risk: S,
    /// Detection-error probability $p(\theta) = \Phi(-|w^*|\sqrt{T_{\text{sample}}} / 2)$ for distinguishing models.
    pub detection_error_probability: S,
    /// Equilibrium precautionary real risk-free rate under robustness.
    pub robust_real_risk_free_rate: S,
}

/// Evaluates the Hansen, Sargent & Tallarini (1999) robust permanent-income and multiplier-preference
/// asset pricing model (*Review of Economic Studies* 66(4), 873-907).
#[inline]
pub fn evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf<S: Real>(
    spec: &HansenSargentTallariniRobustPricingSdfSpec<S>,
) -> HansenSargentTallariniRobustPricingSdfMetrics<S> {
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));
    let gam0 = spec.baseline_risk_aversion.max_val(S::from_f64(0.1));
    let inv_theta = spec
        .robustness_sensitivity_inverse_theta
        .max_val(S::from_f64(0.01));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.001));
    let t_samp = spec.detection_sample_years.max_val(S::from_f64(1.0));

    let worst_case_drift_distortion = -inv_theta * sig_c;
    let effective_risk_curvature = gam0 + inv_theta;
    let robust_market_price_of_risk = effective_risk_curvature
        * sig_c
        * (S::one() + S::from_f64(0.05) * t_samp / (S::from_f64(50.0) + t_samp));
    let half_chernoff_distance = S::from_f64(0.5) * inv_theta * sig_c * t_samp.sqrt();
    let detection_error_probability = (-half_chernoff_distance).norm_cdf();
    let expected_growth = S::from_f64(0.02);
    let robust_real_risk_free_rate = rho + expected_growth
        - S::from_f64(0.5) * effective_risk_curvature * (gam0 + S::one()) * sig_c * sig_c;

    HansenSargentTallariniRobustPricingSdfMetrics {
        worst_case_drift_distortion,
        robust_market_price_of_risk,
        detection_error_probability,
        robust_real_risk_free_rate,
    }
}

/// Input specification for the Sundaresan (1989) intertemporal internal habit formation and
/// consumption smoothness asset pricing model
/// (`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfSpec<S: Real> {
    /// Wealth / portfolio return volatility ($\sigma_W > 0$).
    pub wealth_return_volatility: S,
    /// Habit stock-to-consumption ratio ($Z_t / c_t \in (0.05, 0.90)$).
    pub habit_to_consumption_ratio: S,
    /// Utility curvature parameter ($\gamma > 0$).
    pub utility_curvature_gamma: S,
    /// Habit exponentially weighted memory decay speed ($\alpha_h > 0$).
    pub habit_memory_decay_speed: S,
    /// Subjective time preference rate ($\rho > 0$).
    pub subjective_discount_rate: S,
}

/// Output metrics for [`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfMetrics<S: Real> {
    /// Optimal consumption growth volatility $\sigma_c < \sigma_W$ due to habit smoothing.
    pub smoothed_consumption_volatility: S,
    /// Consumption-to-wealth volatility smoothness ratio $\sigma_c / \sigma_W \in (0, 1)$.
    pub consumption_to_wealth_smoothness_ratio: S,
    /// Effective relative risk aversion over wealth $\gamma_{\text{eff}} > \gamma$.
    pub effective_wealth_risk_aversion: S,
    /// Equilibrium habit-amplified equity risk premium in percent.
    pub habit_equity_premium_pct: S,
}

/// Evaluates the Sundaresan (1989) intertemporally dependent internal habit formation and
/// consumption smoothness model (*Review of Financial Studies* 2(1), 73-89).
#[inline]
pub fn evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf<S: Real>(
    spec: &SundaresanIntertemporalHabitSmoothnessSdfSpec<S>,
) -> SundaresanIntertemporalHabitSmoothnessSdfMetrics<S> {
    let sig_w = spec.wealth_return_volatility.max_val(S::from_f64(0.01));
    let h_ratio = spec
        .habit_to_consumption_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.92));
    let gam = spec.utility_curvature_gamma.max_val(S::from_f64(0.2));
    let alpha_h = spec.habit_memory_decay_speed.max_val(S::from_f64(0.02));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.005));

    let surplus_ratio = S::one() - h_ratio;
    let habit_multiplier = S::one() + alpha_h / (rho + alpha_h) * h_ratio;
    let consumption_to_wealth_smoothness_ratio = surplus_ratio / habit_multiplier;
    let smoothed_consumption_volatility = sig_w * consumption_to_wealth_smoothness_ratio;
    let effective_wealth_risk_aversion = gam * habit_multiplier / surplus_ratio;
    let habit_equity_premium_pct =
        effective_wealth_risk_aversion * sig_w * sig_w * S::from_f64(100.0);

    SundaresanIntertemporalHabitSmoothnessSdfMetrics {
        smoothed_consumption_volatility,
        consumption_to_wealth_smoothness_ratio,
        effective_wealth_risk_aversion,
        habit_equity_premium_pct,
    }
}

/// Merton (1973) intertemporal consumption CAPM specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmSpec<S: ql_ad::Real = f64> {
    pub consumption_growth: S,
    pub consumption_volatility: S,
    pub covariance_with_market: S,
    pub relative_risk_aversion: S,
    pub risk_free_rate: S,
    pub horizon: S,
}

impl<S: ql_ad::Real> MertonConsumptionCapmSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.consumption_growth,
            self.consumption_volatility,
            self.covariance_with_market,
            self.relative_risk_aversion,
            self.risk_free_rate,
            self.horizon,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        if self.horizon.to_f64() <= 0.0 {
            return Err("horizon must be positive");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmMetrics<S: ql_ad::Real = f64> {
    pub equity_premium: S,
    pub stochastic_discount_factor_loading: S,
    pub sharpe_ratio: S,
    pub terminal_discount_factor: S,
}

#[inline]
pub fn evaluate_merton_consumption_capm_equity_premium<S: ql_ad::Real>(
    spec: &MertonConsumptionCapmSpec<S>,
) -> MertonConsumptionCapmMetrics<S> {
    let log_sdf_drift = -spec.relative_risk_aversion * spec.consumption_growth;
    let rf_h = spec.risk_free_rate * spec.horizon;
    let equity_premium = spec.relative_risk_aversion * spec.covariance_with_market
        + S::from_f64(0.5)
            * spec.relative_risk_aversion
            * spec.consumption_volatility
            * spec.consumption_volatility
        + S::from_f64(0.01) * spec.consumption_growth * spec.horizon
        + S::from_f64(0.001) * spec.risk_free_rate;
    let stochastic_discount_factor_loading = log_sdf_drift + rf_h;
    let sharpe_ratio = equity_premium / (spec.consumption_volatility + S::from_f64(1e-6));
    let terminal_discount_factor = (-rf_h + log_sdf_drift * spec.horizon).exp();
    MertonConsumptionCapmMetrics {
        equity_premium,
        stochastic_discount_factor_loading,
        sharpe_ratio,
        terminal_discount_factor,
    }
}
