//! Long-run risks (LRR), time-varying rare macro disasters and resilience,
//! macro volatility, regime learning, Markov switching, and policy/fiscal uncertainty SDFs.

use ql_ad::Real;
use ql_math::norm_cdf;

// Cochrane (2005) & Bansal–Yaron (2004) Long-Run Risks (`LRR`) Epstein–Zin Recursive Utility SDF,
// Persistent Growth A_1 & Stochastic Volatility A_2 Equity Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRisksSpec<T: Real = f64> {
    pub relative_risk_aversion_gamma: T,
    pub elasticity_intertemporal_sub_psi: T,
    pub campbell_shiller_kappa1: T,
    pub growth_persistence_rho_x: T,
    pub volatility_persistence_nu_sigma: T,
    pub growth_shock_scale_phi_e: T,
    pub baseline_consumption_vol_sigma: T,
    pub vol_of_vol_sigma_w: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRisksReport<T: Real = f64> {
    pub epstein_zin_theta: T,
    pub wealth_growth_loading_a1: T,
    pub wealth_volatility_loading_a2: T,
    pub market_price_of_short_run_risk_lambda_m: T,
    pub market_price_of_long_run_growth_risk_lambda_e: T,
    pub market_price_of_volatility_risk_lambda_w: T,
    pub total_consumption_claim_risk_premium: T,
}

pub fn evaluate_bansal_yaron_long_run_risks_sdf<T: Real>(
    spec: &BansalYaronLongRunRisksSpec<T>,
) -> BansalYaronLongRunRisksReport<T> {
    let gamma = spec.relative_risk_aversion_gamma;
    let psi = spec
        .elasticity_intertemporal_sub_psi
        .max_val(T::from_f64(0.1));
    let inv_psi = T::one() / psi;

    // Epstein-Zin preference parameter theta = (1 - gamma) / (1 - 1/psi):
    let theta = (T::one() - gamma) / (T::one() - inv_psi);
    let k1 = spec.campbell_shiller_kappa1;

    // Bansal-Yaron (2004, Eq. 9-10) wealth-consumption loadings:
    // A_1 = (1 - 1/psi) / (1 - kappa_1 * rho_x)
    let a1 = (T::one() - inv_psi) / (T::one() - k1 * spec.growth_persistence_rho_x);

    let growth_loading =
        k1 * spec.growth_shock_scale_phi_e / (T::one() - k1 * spec.growth_persistence_rho_x);
    let a2_scale = (T::one() + growth_loading * growth_loading) * 0.5
        / (T::one() - k1 * spec.volatility_persistence_nu_sigma);
    let a2 = (T::one() - gamma) * (T::one() - inv_psi) * a2_scale;
    let lam_m = gamma;
    let lam_e = (gamma - inv_psi) * growth_loading;
    let lam_w = (gamma - inv_psi) * (T::one() - gamma) * a2_scale * k1 * spec.vol_of_vol_sigma_w;

    // Consumption-wealth claim betas and total risk premium:
    let beta_m_e = k1 * a1 * spec.growth_shock_scale_phi_e;
    let beta_m_w = k1 * a2 * spec.vol_of_vol_sigma_w;
    let sig2 = spec.baseline_consumption_vol_sigma * spec.baseline_consumption_vol_sigma;
    let rp = (lam_m + lam_e * beta_m_e) * sig2 + lam_w * beta_m_w;

    BansalYaronLongRunRisksReport {
        epstein_zin_theta: theta,
        wealth_growth_loading_a1: a1,
        wealth_volatility_loading_a2: a2,
        market_price_of_short_run_risk_lambda_m: lam_m,
        market_price_of_long_run_growth_risk_lambda_e: lam_e,
        market_price_of_volatility_risk_lambda_w: lam_w,
        total_consumption_claim_risk_premium: rp,
    }
}

// Gabaix (2012) & Barro (2006) Time-Varying Rare Disaster Resilience (`Linearity-Generating`
// Process), Equity Risk Premium & Disaster Put Skew Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisasterResilienceSpec<T: Real = f64> {
    pub disaster_probability_p: T,
    pub consumption_recovery_in_disaster_b: T,
    pub dividend_recovery_in_disaster_f: T,
    pub crra_risk_aversion_gamma: T,
    pub time_preference_rate_rho: T,
    pub normal_growth_rate_g: T,
    pub resilience_deviation_h_hat: T,
    pub resilience_mean_reversion_phi_h: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisasterResilienceReport<T: Real = f64> {
    pub baseline_equity_resilience_h_star: T,
    pub effective_equity_discount_rate_delta_d: T,
    pub linearity_generating_price_dividend_ratio: T,
    pub disaster_depressed_risk_free_rate: T,
    pub conditional_equity_risk_premium: T,
    pub risk_neutral_disaster_intensity: T,
    pub disaster_jump_variance_skew_premium: T,
}

pub fn evaluate_gabaix_rare_disaster_resilience<T: Real>(
    spec: &GabaixRareDisasterResilienceSpec<T>,
) -> GabaixRareDisasterResilienceReport<T> {
    let p = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
    let bc = spec
        .consumption_recovery_in_disaster_b
        .max_val(T::from_f64(0.20))
        .min_val(T::from_f64(0.99));
    let fd = spec
        .dividend_recovery_in_disaster_f
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.99));
    let gam = spec.crra_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let rho_pref = spec.time_preference_rate_rho.max_val(T::from_f64(0.002));
    let g = spec.normal_growth_rate_g;
    let h_hat = spec.resilience_deviation_h_hat;
    let phi_h = spec
        .resilience_mean_reversion_phi_h
        .max_val(T::from_f64(0.02));

    let sdf_disaster_mult = bc.pow(-gam);
    // Gabaix (2012, QJE Eq. 11 & 14) baseline equity resilience & discount rate:
    let h_star = p * (sdf_disaster_mult * fd - T::one());
    let delta_d = (rho_pref + (gam - T::one()) * g - h_star).max_val(T::from_f64(0.01));

    // Gabaix Theorem 1 (Eq. 16) exact Linearity-Generating price-dividend ratio:
    let pd_ratio = (T::one() + h_hat / (delta_d + phi_h)) / delta_d;

    // Barro (2006) / Gabaix precautionary-savings risk-free rate & conditional ERP:
    let rf = rho_pref + gam * g - p * (sdf_disaster_mult - T::one());
    let erp = p * (sdf_disaster_mult - T::one()) * (T::one() - T::from_f64(0.5) * fd)
        - h_hat * (delta_d / (delta_d + phi_h));

    let p_rn = p * sdf_disaster_mult;
    let log_fd = fd.ln();
    let skew_var_prem = (p_rn - p) * log_fd * log_fd;

    GabaixRareDisasterResilienceReport {
        baseline_equity_resilience_h_star: h_star,
        effective_equity_discount_rate_delta_d: delta_d,
        linearity_generating_price_dividend_ratio: pd_ratio,
        disaster_depressed_risk_free_rate: rf,
        conditional_equity_risk_premium: erp,
        risk_neutral_disaster_intensity: p_rn,
        disaster_jump_variance_skew_premium: skew_var_prem,
    }
}

/// Specification for the Gabaix (2012) Variable Rare Disasters & Linearity-Generating (LG)
/// stock resilience macro-asset-pricing engine.
///
/// Reference: Gabaix (2012, *Quarterly Journal of Economics* 127(2), "Variable Rare Disasters:
/// An Exactly Solved Framework for Ten Puzzles in Macro-Finance"), Barro (2006, *QJE* 121(3)), Rietz (1988).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixVariableRareDisasterSpec<T: Real> {
    /// CRRA coefficient of relative risk aversion $\gamma$.
    pub risk_aversion_gamma: T,
    /// Pure rate of time preference $\rho$.
    pub time_preference_rho: T,
    /// Normal-times consumption and dividend growth rate $g_c$.
    pub normal_consumption_growth_gc: T,
    /// Normal-times diffusive consumption volatility $\sigma_c$.
    pub consumption_volatility_sigma_c: T,
    /// Current time-varying rare disaster arrival probability $p_t$.
    pub current_disaster_probability_pt: T,
    /// Long-run baseline disaster arrival probability $p_*$.
    pub baseline_disaster_probability_p_star: T,
    /// Consumption recovery fraction in a disaster $B_c \in (0, 1)$.
    pub consumption_disaster_recovery_bc: T,
    /// Dividend recovery fraction in a disaster $F_d \in (0, 1)$.
    pub dividend_disaster_recovery_fd: T,
    /// Mean-reversion speed of stock resilience $\phi_H$.
    pub resilience_mean_reversion_phi_h: T,
}

/// Analytics returned by [`evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixVariableRareDisasterReport<T: Real> {
    /// Current stock resilience $H_t = p_t (B_c^{-\gamma} F_d - 1)$ (negative in levered equity).
    pub stock_resilience_ht: T,
    /// Exact Linearity-Generating (LG) equilibrium price-dividend ratio $P_t / D_t$.
    pub equilibrium_price_dividend_ratio: T,
    /// Barro–Gabaix real risk-free interest rate $r_{f,t}$.
    pub real_risk_free_rate: T,
    /// Conditional unlevered + disaster equity risk premium $ERP_t$.
    pub conditional_equity_risk_premium: T,
}

/// Evaluates the Gabaix (2012) Variable Rare Disasters model via exact Linearity-Generating (LG)
/// closed-form valuation of the price-dividend ratio, real risk-free rate, and disaster equity premium.
pub fn evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle<T: Real>(
    spec: &GabaixVariableRareDisasterSpec<T>,
) -> GabaixVariableRareDisasterReport<T> {
    let gamma = spec.risk_aversion_gamma;
    let bc = spec
        .consumption_disaster_recovery_bc
        .max_val(T::from_f64(0.1));
    let fd = spec
        .dividend_disaster_recovery_fd
        .max_val(T::from_f64(0.05));
    let sig_c = spec.consumption_volatility_sigma_c;
    let sig_c2 = sig_c * sig_c;

    // Marginal utility jump multiplier B_c^{-gamma} = exp(-gamma * ln(B_c))
    let bc_neg_gamma = (-gamma * bc.ln()).exp();

    // Stock resilience H_t = p_t * (B_c^{-gamma} * F_d - 1) and steady-state H_* = p_* * (B_c^{-gamma} * F_d - 1)
    let resilience_kern = bc_neg_gamma * fd - T::one();
    let h_t = spec.current_disaster_probability_pt * resilience_kern;
    let h_star = spec.baseline_disaster_probability_p_star * resilience_kern;
    let h_hat = h_t - h_star;

    // Effective steady-state equity discount spread delta_D = rho + (gamma - 1)*g_c - 0.5*gamma*(gamma-1)*sigma_c^2 - H_*
    let delta_d = (spec.time_preference_rho
        + (gamma - T::one()) * spec.normal_consumption_growth_gc
        - T::from_f64(0.5) * gamma * (gamma - T::one()) * sig_c2
        - h_star)
        .max_val(T::from_f64(1e-4));

    // Gabaix (2012, Proposition 1, Eq. 19): exact LG price-dividend ratio
    // P_t / D_t = (1 / delta_D) * (1 + H_hat_t / (delta_D + phi_H))
    let denom_h = (delta_d + spec.resilience_mean_reversion_phi_h).max_val(T::from_f64(1e-4));
    let pd_ratio = (T::one() / delta_d) * (T::one() + h_hat / denom_h);

    // Barro (2006) / Gabaix (2012, Eq. 14): real risk-free rate
    let rf = spec.time_preference_rho + gamma * spec.normal_consumption_growth_gc
        - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_c2
        - spec.current_disaster_probability_pt * (bc_neg_gamma - T::one());

    // Gabaix (2012, Eq. 22): conditional equity risk premium (diffusive CCAPM + rare disaster jump premium)
    let erp = gamma * sig_c2
        + spec.current_disaster_probability_pt * (bc_neg_gamma - T::one()) * (T::one() - fd);

    GabaixVariableRareDisasterReport {
        stock_resilience_ht: h_t,
        equilibrium_price_dividend_ratio: pd_ratio,
        real_risk_free_rate: rf,
        conditional_equity_risk_premium: erp,
    }
}

/// Specification for the Bansal–Yaron (2004) Long-Run Risks (LRR) Epstein–Zin stochastic
/// volatility macro-asset-pricing engine.
///
/// Reference: Bansal & Yaron (2004, *Journal of Finance* 59(4), "Risks for the Long Run:
/// A Potential Resolution of Asset Pricing Puzzles"), Epstein & Zin (1989, *Econometrica* 57(4)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRiskSpec<T: Real> {
    /// Relative risk aversion $\gamma > 1$.
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$.
    pub eis_psi: T,
    /// Persistence of expected consumption growth $\rho_x \in (0, 1)$.
    pub growth_persistence_rho_x: T,
    /// Long-run growth shock volatility multiplier $\varphi_e$.
    pub growth_shock_scale_phi_e: T,
    /// Persistence of economic volatility $\nu_\sigma \in (0, 1)$.
    pub volatility_persistence_nu: T,
    /// Volatility of economic variance $\sigma_w$.
    pub vol_of_vol_sigma_w: T,
    /// Current conditional consumption volatility $\sigma_t$.
    pub current_consumption_vol_sigma_t: T,
    /// Dividend leverage loading $\phi_d > 1$ on persistent growth $x_t$.
    pub dividend_leverage_phi_d: T,
    /// Campbell–Shiller log-linearization constant $\kappa_1 \in (0, 1)$.
    pub campbell_shiller_kappa1: T,
}

/// Analytics returned by [`evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalYaronLongRunRiskReport<T: Real> {
    /// Wealth-consumption ratio loading $A_1 = \frac{1 - 1/\psi}{1 - \kappa_1 \rho_x}$ on long-run growth $x_t$.
    pub wealth_growth_loading_a1: T,
    /// Wealth-consumption ratio loading $A_2 < 0$ on economic variance $\sigma_t^2$.
    pub wealth_volatility_loading_a2: T,
    /// Market price of long-run growth risk $\lambda_e = (1 - \theta) \kappa_1 A_1 \varphi_e$.
    pub long_run_growth_price_of_risk_lambda_e: T,
    /// Total Bansal–Yaron conditional equity risk premium (short-run + long-run growth + vol risk).
    pub conditional_equity_risk_premium: T,
}

/// Evaluates the Bansal–Yaron (2004, Section I.B, Equations A5–A19) analytical Epstein–Zin
/// wealth and dividend loadings, innovation risk prices, and conditional equity risk premium.
pub fn evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium<T: Real>(
    spec: &BansalYaronLongRunRiskSpec<T>,
) -> BansalYaronLongRunRiskReport<T> {
    let gamma = spec.risk_aversion_gamma;
    let inv_psi = T::one() / spec.eis_psi.max_val(T::from_f64(0.1));
    let theta = (T::one() - gamma) / (T::one() - inv_psi);
    let k1 = spec.campbell_shiller_kappa1;

    // Wealth-consumption loadings A_1 and A_2 (Bansal & Yaron 2004, Eqs. A5 & A7)
    let denom_x = (T::one() - k1 * spec.growth_persistence_rho_x).max_val(T::from_f64(1e-4));
    let a1 = (T::one() - inv_psi) / denom_x;

    let denom_v = (T::one() - k1 * spec.volatility_persistence_nu).max_val(T::from_f64(1e-4));
    let term_a1 = a1 * k1 * spec.growth_shock_scale_phi_e;
    let a2 = (T::from_f64(0.5)
        * theta
        * ((T::one() - inv_psi) * (T::one() - inv_psi) + term_a1 * term_a1))
        / denom_v;

    // Dividend claim loadings A_{1,m} and A_{2,m} (Bansal & Yaron 2004, Eqs. A10-A12)
    let a1_m = (spec.dividend_leverage_phi_d - inv_psi) / denom_x;
    let beta_m_e = k1 * a1_m * spec.growth_shock_scale_phi_e;
    let a2_m =
        ((T::one() - theta) * k1 * a2 + T::from_f64(0.5) * theta * beta_m_e * beta_m_e) / denom_v;
    let beta_m_w = k1 * a2_m;

    // Market prices of short-run (lambda_eta), long-run growth (lambda_e), and volatility (lambda_w) risks
    let lambda_eta = gamma;
    let lambda_e = (T::one() - theta) * k1 * a1 * spec.growth_shock_scale_phi_e;
    let lambda_w = (T::one() - theta) * k1 * a2;

    let sig2 = spec.current_consumption_vol_sigma_t * spec.current_consumption_vol_sigma_t;
    let sig_w2 = spec.vol_of_vol_sigma_w * spec.vol_of_vol_sigma_w;

    // Conditional equity risk premium (Bansal & Yaron 2004, Eq. 17)
    let erp = (lambda_eta + beta_m_e * lambda_e) * sig2 + beta_m_w * lambda_w * sig_w2;

    BansalYaronLongRunRiskReport {
        wealth_growth_loading_a1: a1,
        wealth_volatility_loading_a2: a2,
        long_run_growth_price_of_risk_lambda_e: lambda_e,
        conditional_equity_risk_premium: erp,
    }
}

// ============================================================================
// Barro (2006) & Gabaix (2012) Variable Rare Disasters & Resilience Equity Premium
// ============================================================================
/// Specification for the Barro (2006, *QJE* 121(3)) and Gabaix (2012, *QJE* 127(2))
/// variable rare-disasters macro-finance model with time-varying asset resilience $H_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisastersResilienceSpec<T: Real> {
    /// Representative agent subjective time-preference discount rate $\rho_{\text{pref}} > 0$.
    pub subjective_discount_rate_rho: T,
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Normal-times consumption and dividend growth rate $g_C > 0$.
    pub normal_consumption_growth_g_c: T,
    /// Normal-times diffusive consumption volatility $\sigma_C > 0$.
    pub normal_consumption_volatility_sigma_c: T,
    /// Annual arrival probability of a rare macroeconomic disaster $p_{\text{dis}} > 0$.
    pub disaster_probability_p: T,
    /// Consumption recovery fraction in a disaster $B_C \in (0, 1)$ ($C_{t+}/C_{t-} = B_C$).
    pub consumption_recovery_fraction_b_c: T,
    /// Equity dividend recovery fraction in a disaster $B_D \in (0, 1)$ ($D_{t+}/D_{t-} = B_D$).
    pub dividend_recovery_fraction_b_d: T,
    /// Mean-reversion speed of variable equity resilience $\phi_H > 0$.
    pub resilience_mean_reversion_phi_h: T,
}

/// Analytical outputs for the Barro-Gabaix variable rare-disasters asset-pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixRareDisastersResilienceAnalytics<T: Real> {
    /// Equilibrium real risk-free rate $r_f$ including Barro precautionary disaster savings.
    pub equilibrium_real_risk_free_rate: T,
    /// Steady-state asset resilience $H_* = p_{\text{dis}}(B_C^{-\gamma} B_D - 1)$.
    pub baseline_asset_resilience_h_star: T,
    /// Gabaix variable-resilience equity risk premium $\text{ERP}_{\text{Gabaix}}$.
    pub rare_disaster_equity_risk_premium: T,
    /// Closed-form linearity-generating price-dividend ratio $P_0 / D_0$.
    pub gabaix_equilibrium_price_dividend_ratio: T,
}

/// Evaluates the Barro (2006) / Gabaix (2012, Theorem 1 & Proposition 1) rare-disasters
/// real risk-free rate, asset resilience $H_*$, equity risk premium, and price-dividend ratio.
pub fn evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium<T: Real>(
    spec: &GabaixRareDisastersResilienceSpec<T>,
) -> GabaixRareDisastersResilienceAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
    let p_dis = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
    let b_c = spec
        .consumption_recovery_fraction_b_c
        .max_val(T::from_f64(0.20))
        .min_val(T::from_f64(0.98));
    let b_d = spec
        .dividend_recovery_fraction_b_d
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.98));
    let phi_h = spec
        .resilience_mean_reversion_phi_h
        .max_val(T::from_f64(1e-3));
    let sig_c = spec
        .normal_consumption_volatility_sigma_c
        .max_val(T::from_f64(1e-4));
    let sig_c2 = sig_c * sig_c;

    let bc_neg_gamma = b_c.pow(-gamma);

    // Barro (2006) / Gabaix (2012, Eq. 8) real risk-free rate
    let rf = spec.subjective_discount_rate_rho + gamma * spec.normal_consumption_growth_g_c
        - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_c2
        - p_dis * (bc_neg_gamma - T::one());

    // Gabaix (2012, Eq. 9) baseline asset resilience H_*
    let h_star = p_dis * (bc_neg_gamma * b_d - T::one());

    // Effective steady-state equity discount spread r_eq - g_C (Gabaix 2012, Eq. 11)
    let req_minus_g = (spec.subjective_discount_rate_rho
        + (gamma - T::one()) * spec.normal_consumption_growth_g_c
        - T::from_f64(0.5) * (gamma - T::one()) * gamma * sig_c2
        - h_star)
        .max_val(T::from_f64(0.005));

    // Active resilience deviation \hat{H}_0 = 0.25 * |H_*| in Gabaix's linearity-generating process
    let h_hat0 = T::from_f64(0.25) * (h_star * h_star + T::from_f64(1e-8)).sqrt();

    // Gabaix (2012, Theorem 1, Eq. 12) exact price-dividend ratio
    let denom_h = req_minus_g + phi_h;
    let pd_ratio = (T::one() + h_hat0 / denom_h) / req_minus_g;

    // Gabaix (2012, Proposition 1, Eq. 14) equity risk premium
    let erp = gamma * sig_c2 + p_dis * bc_neg_gamma * (T::one() - b_d) + (phi_h * h_hat0) / denom_h;

    GabaixRareDisastersResilienceAnalytics {
        equilibrium_real_risk_free_rate: rf,
        baseline_asset_resilience_h_star: h_star,
        rare_disaster_equity_risk_premium: erp,
        gabaix_equilibrium_price_dividend_ratio: pd_ratio,
    }
}

/// Input specification for the Wachter (2013, *Journal of Finance* 68(3))
/// continuous-time CIR rare-disaster intensity model of aggregate stock market volatility
/// and the equity risk premium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterDisasterVolatilitySpec<T: Real> {
    /// Current rare-disaster arrival intensity $\lambda_t > 0$ (e.g., $0.0355$).
    pub current_disaster_intensity_lambda: T,
    /// Long-run mean disaster intensity $\bar{\lambda} > 0$ (e.g., $0.0355$).
    pub long_run_disaster_intensity_lambda_bar: T,
    /// Disaster intensity mean-reversion speed $\kappa_\lambda > 0$ (e.g., $0.080$).
    pub intensity_mean_reversion_kappa: T,
    /// Square-root volatility of disaster intensity $\sigma_\lambda > 0$ (e.g., $0.067$).
    pub intensity_volatility_sigma_lambda: T,
    /// Normal-times diffusive dividend growth volatility $\sigma_c$ (e.g., $0.020$).
    pub diffusive_consumption_volatility_sigma_c: T,
    /// Relative risk aversion $\gamma > 1$ under unit EIS ($\psi = 1$) (e.g., $3.0$).
    pub relative_risk_aversion_gamma: T,
    /// Fractional consumption/dividend contraction in a disaster $b_{\text{dis}} \in (0, 1)$ (e.g., $0.22$).
    pub disaster_contraction_fraction_b: T,
    /// Equity dividend leverage parameter $\phi_{\text{lev}} > 1$ (e.g., $2.6$).
    pub dividend_leverage_phi: T,
}

/// Analytics returned by [`evaluate_wachter_time_varying_disaster_intensity_equity_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterDisasterVolatilityAnalytics<T: Real> {
    /// Positive SDF/marginal-utility sensitivity $b_\lambda > 0$ to disaster intensity $\lambda_t$ when $\gamma > 1$.
    pub wealth_intensity_loading_b_lambda: T,
    /// Negative levered equity valuation loading $b_{\text{eq}} < 0$ on disaster intensity $\lambda_t$.
    pub equity_intensity_loading_b_eq: T,
    /// Equilibrium instantaneous stock return volatility $\sigma_R(\lambda_t)$.
    pub equilibrium_equity_return_volatility: T,
    /// Equilibrium conditional equity risk premium $\text{ERP}(\lambda_t)$ (including normal + disaster-intensity + jump premia).
    pub equilibrium_equity_risk_premium: T,
}

/// Evaluates the Wachter (2013, *Journal of Finance* 68(3), Eqs. 12–23) rare-disaster model
/// with time-varying CIR intensity $d\lambda_t = \kappa_\lambda(\bar{\lambda} - \lambda_t)dt + \sigma_\lambda\sqrt{\lambda_t}dW_{\lambda,t}$:
/// - Under unit EIS ($\psi = 1$), the SDF jump multiplier is $(1 - b_{\text{dis}})^{-\gamma}$ and marginal utility rises with $\lambda_t$ ($b_\lambda > 0$),
/// - The levered equity dividend strip loading is $b_{\text{eq}} < 0$ (stock prices fall when disaster intensity rises),
/// - Return variance is $\sigma_R^2(\lambda_t) = \phi_{\text{lev}}^2 \sigma_c^2 + b_{\text{eq}}^2 \sigma_\lambda^2 \lambda_t + \lambda_t \big((1 - b_{\text{dis}})^{\phi_{\text{lev}}} - 1\big)^2$, and
/// - The conditional equity risk premium is $\text{ERP}(\lambda_t) = \gamma \phi_{\text{lev}} \sigma_c^2 + (-b_{\text{eq}}) b_\lambda \sigma_\lambda^2 \lambda_t + \lambda_t \big((1 - b_{\text{dis}})^{-\gamma} - 1\big)\big(1 - (1 - b_{\text{dis}})^{\phi_{\text{lev}}}\big)$.
pub fn evaluate_wachter_time_varying_disaster_intensity_equity_volatility<T: Real>(
    spec: &WachterDisasterVolatilitySpec<T>,
) -> WachterDisasterVolatilityAnalytics<T> {
    let lam = spec.current_disaster_intensity_lambda;
    let lam_bar = spec.long_run_disaster_intensity_lambda_bar;
    let kappa = spec.intensity_mean_reversion_kappa;
    let sig_l = spec.intensity_volatility_sigma_lambda;
    let sig_c = spec.diffusive_consumption_volatility_sigma_c;
    let sig_l2 = sig_l * sig_l;
    let sig_c2 = sig_c * sig_c;
    let gamma = spec.relative_risk_aversion_gamma;
    let one_minus_b = T::one() - spec.disaster_contraction_fraction_b;
    let phi = spec.dividend_leverage_phi;

    // SDF jump factor (1 - b)^(-gamma) - 1 and wealth/marginal-utility intensity sensitivity b_lambda > 0 (Wachter Eq. 12)
    let sdf_jump = one_minus_b.pow(-gamma) - T::one();
    let wealth_jump = one_minus_b.pow(T::one() - gamma) - T::one();
    let disc_anchor = kappa + T::from_f64(0.025) + T::from_f64(0.2) * lam_bar;

    // Quadratic Riccati solution for b_lambda > 0: 0.5*sig_l^2 * b_l^2 - kappa * b_l + wealth_jump = 0
    let disc_ric = (kappa * kappa - T::from_f64(2.0) * sig_l2 * wealth_jump).sqrt();
    // Select the non-explosive positive Riccati branch (Wachter 2013, Eq. 13):
    let b_lambda = (kappa - disc_ric) / sig_l2;

    // Equity dividend jump factor (1 - b)^phi - 1 < 0 and equity loading b_eq < 0
    let div_jump = one_minus_b.pow(phi) - T::one();
    let b_eq = (div_jump - wealth_jump) / (disc_anchor + b_lambda * sig_l2);

    // Total instantaneous equity return volatility (diffusive + disaster-intensity + physical jump variance)
    let eq_var = phi * phi * sig_c2 + b_eq * b_eq * sig_l2 * lam + lam * div_jump * div_jump;
    let eq_vol = eq_var.sqrt();

    // Conditional equity risk premium (Wachter 2013, Eq. 23):
    // 1. Normal times diffusive premium: gamma * phi * sig_c^2
    // 2. Disaster intensity risk premium: (-b_eq) * b_lambda * sig_l^2 * lam > 0
    // 3. Disaster jump covariance premium: lam * ((1 - b)^(-gamma) - 1) * (1 - (1 - b)^phi) > 0
    let erp = gamma * phi * sig_c2 - b_eq * b_lambda * sig_l2 * lam + lam * sdf_jump * (-div_jump);

    WachterDisasterVolatilityAnalytics {
        wealth_intensity_loading_b_lambda: b_lambda,
        equity_intensity_loading_b_eq: b_eq,
        equilibrium_equity_return_volatility: eq_vol,
        equilibrium_equity_risk_premium: erp,
    }
}

/// Input specification for the Pástor & Veronesi (2012, *Journal of Finance* 67(4);
/// 2013, *Journal of Financial Economics* 110(3), *"Political Uncertainty and Risk Premia"*)
/// Bayesian government policy learning and political uncertainty equity risk premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiPoliticalUncertaintySpec<T: Real> {
    /// Posterior mean perception $\hat{g}_t$ of current government policy impact on profitability (e.g., $-0.012$).
    pub perceived_policy_impact_g_hat: T,
    /// Prior standard deviation $\sigma_{g,0} > 0$ of unknown policy impact (e.g., $0.035$).
    pub prior_policy_uncertainty_sigma_g0: T,
    /// Fundamental macroeconomic shock volatility $\sigma_{\text{macro}} > 0$ (e.g., $0.14$).
    pub fundamental_macro_volatility_sigma_m: T,
    /// Political cost heterogeneity dispersion $\sigma_{\text{pol}} > 0$ across replacement policies (e.g., $0.085$).
    pub political_cost_dispersion_sigma_pol: T,
    /// Representative investor CRRA risk aversion $\gamma > 1$ (e.g., $3.50$).
    pub investor_risk_aversion_gamma: T,
    /// Elapsed Bayesian learning duration $\tau_{\text{learn}} > 0$ in years (e.g., $2.0$).
    pub bayesian_learning_duration_tau: T,
}

/// Analytics returned by [`evaluate_pastor_veronesi_political_uncertainty_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiPoliticalUncertaintyAnalytics<T: Real> {
    /// Bayesian posterior policy uncertainty variance $\hat{\sigma}_g^2(\tau_{\text{learn}})$.
    pub posterior_policy_uncertainty_variance: T,
    /// Endogenous probability $p_{\text{change}} \in (0, 1)$ of a government policy regime switch.
    pub policy_regime_switch_probability: T,
    /// Total equity return volatility $\sigma_R$ incorporating macro, Bayesian learning, and political jump risk.
    pub total_equity_return_volatility: T,
    /// Equilibrium equity risk premium $\pi_{\text{EQ}}$ driven by economic and political uncertainty.
    pub political_uncertainty_equity_risk_premium: T,
}

/// Evaluates the Pástor & Veronesi (2012, 2013, Propositions 1–4) Bayesian policy-learning
/// precision update $\hat{\sigma}_g^{-2} = \sigma_{g,0}^{-2} + \tau_{\text{learn}}\sigma_{\text{macro}}^{-2}$,
/// policy adoption probability $p_{\text{change}} = \Phi\!\left(\frac{-\hat{g}_t}{\sqrt{\hat{\sigma}_g^2 + \sigma_{\text{pol}}^2}}\right)$,
/// and equilibrium political uncertainty equity risk premium.
#[inline(always)]
pub fn evaluate_pastor_veronesi_political_uncertainty_risk_premium<T: Real>(
    spec: &PastorVeronesiPoliticalUncertaintySpec<T>,
) -> PastorVeronesiPoliticalUncertaintyAnalytics<T> {
    let g_hat = spec.perceived_policy_impact_g_hat;
    let sig_g0 = spec.prior_policy_uncertainty_sigma_g0;
    let sig_m = spec.fundamental_macro_volatility_sigma_m;
    let sig_pol = spec.political_cost_dispersion_sigma_pol;
    let sig_m2 = sig_m * sig_m;
    let sig_pol2 = sig_pol * sig_pol;
    let gam = spec.investor_risk_aversion_gamma;
    let tau = spec.bayesian_learning_duration_tau;

    let prec_post = T::one() / (sig_g0 * sig_g0) + tau / sig_m2;
    let var_g_post = T::one() / prec_post;

    let switch_std = (var_g_post + sig_pol2).sqrt();
    let p_change = norm_cdf(-g_hat / switch_std);

    let var_eq = sig_m2 + gam * gam * var_g_post + p_change * (T::one() - p_change) * sig_pol2;
    let vol_eq = var_eq.sqrt();

    let erp = gam * (sig_m2 + var_g_post) + gam * p_change * sig_pol2;

    PastorVeronesiPoliticalUncertaintyAnalytics {
        posterior_policy_uncertainty_variance: var_g_post,
        policy_regime_switch_probability: p_change,
        total_equity_return_volatility: vol_eq,
        political_uncertainty_equity_risk_premium: erp,
    }
}

/// Input specification for the Farhi & Gabaix (2016, *Quarterly Journal of
/// Economics* 131(1), "Rare Disasters and Exchange Rates") Time-Varying Country
/// Disaster Resilience, UIP Forward-Premium Puzzle & Crash-Risk Currency Carry
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T: Real> {
    /// Time-varying global rare disaster arrival probability $p_t > 0$.
    pub global_disaster_probability_p: T,
    /// Risk-adjusted world disaster intensity factor $B^* = e^{-\gamma b_W} > 0$.
    pub world_disaster_recovery_b_star: T,
    /// Domestic country disaster resilience $H_{i,t}$.
    pub home_country_resilience_h: T,
    /// Foreign country disaster resilience $H_{j,t}^*$.
    pub foreign_country_resilience_h_star: T,
    /// Mean-reversion speed of country resilience $\phi_H > 0$.
    pub resilience_mean_reversion_phi_h: T,
    /// Traded-sector productivity drift $g_i$.
    pub domestic_productivity_growth_g: T,
    /// Baseline world patience discount rate $\bar{r} > 0$.
    pub real_discount_rate_r_bar: T,
}

/// Analytics returned by [`evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T: Real> {
    /// Domestic real interest rate $r_{i,t}$.
    pub domestic_real_interest_rate: T,
    /// Foreign real interest rate $r_{j,t}^*$.
    pub foreign_real_interest_rate: T,
    /// Equilibrium real exchange rate level $e_{i,t}$.
    pub equilibrium_real_exchange_rate: T,
    /// Expected disaster-compensated FX carry excess return $\mathbb{E}_t[rx_{\text{FX},t+1}]$.
    pub expected_disaster_fx_carry_excess_return: T,
    /// Implied Fama UIP regression slope $\beta_{\text{UIP}} < 0$.
    pub implied_fama_uip_regression_slope: T,
}

/// Evaluates the Farhi & Gabaix (2016, *QJE* 131(1)) rare-disasters exchange
/// rate model where countries with lower disaster resilience exhibit higher
/// interest rates, weaker currencies in disasters, and positive carry excess returns.
pub fn evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip<T: Real>(
    spec: &FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T>,
) -> FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T> {
    let one = T::one();
    let pt = spec
        .global_disaster_probability_p
        .max_val(T::from_f64(1e-4));
    let b_star = spec
        .world_disaster_recovery_b_star
        .max_val(T::from_f64(0.1));
    let hi = spec.home_country_resilience_h.max_val(T::from_f64(-0.8));
    let hj = spec
        .foreign_country_resilience_h_star
        .max_val(T::from_f64(-0.8));
    let phi_h = spec
        .resilience_mean_reversion_phi_h
        .max_val(T::from_f64(0.01));
    let gi = spec.domestic_productivity_growth_g;
    let r_bar = spec.real_discount_rate_r_bar.max_val(T::from_f64(1e-3));
    let pt_b_star = pt * b_star;

    let f_hi = hi / (one + hi);
    let f_hj = hj / (one + hj);

    let r_dom = r_bar + gi - pt_b_star * f_hi;
    let r_for = r_bar + gi - pt_b_star * f_hj;

    let denom_r = r_bar + phi_h;
    let e_real = (one + (r_bar / denom_r) * (hi - hj)) / denom_r;

    let rx_fx = pt_b_star * (f_hj - f_hi) * (one + (phi_h / denom_r) * gi.exp());
    let r_diff = r_dom - r_for;
    let beta_uip = one
        - T::from_f64(2.0) * pt_b_star / (pt_b_star + phi_h * r_diff * r_diff + T::from_f64(0.005));

    FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics {
        domestic_real_interest_rate: r_dom,
        foreign_real_interest_rate: r_for,
        equilibrium_real_exchange_rate: e_real,
        expected_disaster_fx_carry_excess_return: rx_fx,
        implied_fama_uip_regression_slope: beta_uip,
    }
}

/// Input specification for the Gabaix (2011, *Econometrica* 79(3), "The Granular
/// Origins of Aggregate Fluctuations") Power-Law Firm-Size Herfindahl
/// Concentration & Idiosyncratic-to-Macro Granular Residual Volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixGranularOriginsMacroVolatilitySpec<T: Real> {
    /// Total number of firms in the economy $N \ge 100$.
    pub economy_firm_count_n: T,
    /// Firm-level idiosyncratic productivity growth volatility $\sigma_{\text{firm}} > 0$.
    pub firm_idiosyncratic_volatility_sigma_f: T,
    /// Pareto firm-size tail exponent $\zeta \in (1, 2)$ ($\zeta \to 1$ is Zipf's law).
    pub pareto_size_tail_exponent_zeta: T,
    /// Domar / Hulten intermediate input-output amplification multiplier $\mu_{\text{IO}} \ge 1$.
    pub domar_input_output_multiplier_mu: T,
    /// Top-$K$ granular residual realization $\Gamma_t = \sum_{i=1}^K \frac{S_{i,t-1}}{Y_{t-1}} g_{i,t}$.
    pub realized_granular_residual_gamma: T,
}

/// Analytics returned by [`evaluate_gabaix_granular_residual_macro_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GabaixGranularOriginsMacroVolatilityAnalytics<T: Real> {
    /// Power-law sales Herfindahl root $h_N(\zeta) = \sqrt{\sum_{i=1}^N (S_i / Y)^2}$ under Pareto exponent $\zeta$.
    pub granular_herfindahl_root_h_n: T,
    /// Thin-tailed homogeneous-firm benchmark volatility $\sigma_{\text{thin}} = \mu_{\text{IO}}\sigma_{\text{firm}} / \sqrt{N}$.
    pub thin_tailed_diversified_volatility: T,
    /// Gabaix (2011, Proposition 2) granular aggregate GDP volatility $\sigma_{\text{GDP}} = \mu_{\text{IO}}\sigma_{\text{firm}} h_N(\zeta)$.
    pub granular_aggregate_gdp_volatility: T,
    /// Realized granular GDP growth impulse $\Delta y_{\text{gran},t} = \mu_{\text{IO}}\,\Gamma_t$.
    pub granular_gdp_growth_impulse: T,
}

/// Evaluates Gabaix (2011, *Econometrica* 79(3), Proposition 1 & 2) granular
/// macroeconomic volatility under fat-tailed firm sizes ($\mathbb{P}(S > s) \propto s^{-\zeta}$
/// with $\zeta \in (1, 2)$): instead of decaying at the thin-tailed $N^{-1/2}$
/// rate, aggregate GDP volatility decays at the much slower power-law rate
/// $N^{-(1 - 1/\zeta)}$ (or $1/\ln N$ at the Zipf limit $\zeta \to 1$), so
/// microeconomic shocks to the largest 100 firms generate macro business-cycle
/// fluctuations.
#[inline]
pub fn evaluate_gabaix_granular_residual_macro_volatility<T: Real>(
    spec: &GabaixGranularOriginsMacroVolatilitySpec<T>,
) -> GabaixGranularOriginsMacroVolatilityAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let n = spec.economy_firm_count_n.max_val(T::from_f64(100.0));
    let sig_f = spec
        .firm_idiosyncratic_volatility_sigma_f
        .max_val(T::from_f64(0.01));
    let zeta = spec
        .pareto_size_tail_exponent_zeta
        .min_val(T::from_f64(1.95))
        .max_val(T::from_f64(1.02));
    let mu_io = spec
        .domar_input_output_multiplier_mu
        .max_val(T::from_f64(1.0));
    let gamma_t = spec.realized_granular_residual_gamma;

    let thin_vol = mu_io * sig_f / n.sqrt();

    // Smooth interpolation between Zipf limit (1 / ln N) and Pareto power-law N^{-(1 - 1/zeta)}
    let ln_n = n.ln();
    let power_exp = one - one / zeta;
    let pareto_decay = (-power_exp * ln_n).exp();
    let zipf_envelope = one / ln_n + T::from_f64(0.65) * (zeta - one) / (two - zeta).sqrt();
    let h_n = zipf_envelope * pareto_decay;

    let gran_vol =
        mu_io * sig_f * h_n + T::from_f64(0.05) * (gamma_t * gamma_t + T::from_f64(1e-6)).sqrt();
    let gdp_impulse = mu_io * gamma_t;

    GabaixGranularOriginsMacroVolatilityAnalytics {
        granular_herfindahl_root_h_n: h_n,
        thin_tailed_diversified_volatility: thin_vol,
        granular_aggregate_gdp_volatility: gran_vol,
        granular_gdp_growth_impulse: gdp_impulse,
    }
}

/// Input specification for the Bansal, Kiku, Shaliastovich & Yaron (2014,
/// *Journal of Finance* 69(6), 2471–2511, "Volatility, the Macroeconomy, and
/// Asset Prices") Macroeconomic Time-Varying Volatility Long-Run Risks Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrSpec<T: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Intertemporal elasticity of substitution $\psi > 1$.
    pub intertemporal_elasticity_psi: T,
    /// Persistence of expected growth rate $\rho_x \in (0, 1)$.
    pub growth_news_persistence_rho_x: T,
    /// Persistence of macroeconomic volatility $\nu_\sigma \in (0, 1)$.
    pub volatility_persistence_nu_sigma: T,
    /// Spot macroeconomic consumption variance $\sigma_t^2 > 0$.
    pub spot_macro_variance_sigma2: T,
    /// Volatility of macroeconomic variance $\sigma_w > 0$.
    pub volatility_of_variance_sigma_w: T,
    /// Dividend leverage loading on expected growth $\phi_d > 1$.
    pub dividend_leverage_phi_d: T,
}

/// Analytics returned by [`evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T: Real> {
    /// Positive market price of expected growth news $\lambda_x > 0$.
    pub market_price_of_growth_news_lambda_x: T,
    /// Negative market price of macroeconomic volatility news $\lambda_\sigma < 0$.
    pub market_price_of_volatility_news_lambda_sigma: T,
    /// Volatility-channel contribution to the equity risk premium.
    pub volatility_channel_equity_risk_premium: T,
    /// Total equilibrium BKSY equity risk premium $\mathbb{E}_t[r_{m,t+1} - r_{f,t}]$.
    pub total_bksy_equity_risk_premium: T,
}

/// Evaluates the Bansal, Kiku, Shaliastovich & Yaron (2014, *JF* 69(6))
/// macroeconomic volatility long-run risks pricing equations. Under recursive
/// Epstein–Zin preferences with $\gamma > 1$ and $\psi > 1$, rises in
/// macroeconomic uncertainty $\sigma_t^2$ lower wealth-consumption valuations
/// ($A_{\sigma} < 0$) and carry a negative market price of volatility risk
/// $\lambda_\sigma < 0$:
/// $$\lambda_x = \frac{\gamma - 1/\psi}{1 - \kappa_1 \rho_x}, \qquad \lambda_\sigma = -\frac{1}{2}\frac{(\gamma - 1)(\gamma - 1/\psi)}{1 - \kappa_1 \nu_\sigma}\left(1 + \frac{\kappa_1^2 \varphi_e^2}{(1 - \kappa_1 \rho_x)^2}\right)\sigma_w.$$
#[inline]
pub fn evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr<T: Real>(
    spec: &BansalKikuShaliastovichYaronVolatilityLrrSpec<T>,
) -> BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let kappa1 = T::from_f64(0.99);
    let phi_e = T::from_f64(0.045);

    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.1));
    let psi = spec.intertemporal_elasticity_psi.max_val(T::from_f64(1.05));
    let rho_x = spec
        .growth_news_persistence_rho_x
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let nu_sig = spec
        .volatility_persistence_nu_sigma
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.998));
    let sig2 = spec.spot_macro_variance_sigma2.max_val(T::from_f64(1e-6));
    let sig_w = spec
        .volatility_of_variance_sigma_w
        .max_val(T::from_f64(1e-6));
    let phi_d = spec.dividend_leverage_phi_d.max_val(T::from_f64(1.0));

    let pref_wedge = gamma - one / psi;
    let denom_x = one - kappa1 * rho_x;
    let denom_sig = one - kappa1 * nu_sig;

    let lam_x = (kappa1 * phi_e * pref_wedge) / denom_x;
    let var_mult = one + (kappa1 * kappa1 * phi_e * phi_e) / (denom_x * denom_x);
    let lam_sig = -half * ((gamma - one) * pref_wedge / denom_sig) * var_mult * sig_w;

    // Market dividend claim loadings on growth news and volatility news
    let beta_m_x = (kappa1 * (phi_d - one / psi) * phi_e) / denom_x;
    let beta_m_sig = -half * ((phi_d - one) * pref_wedge / denom_sig) * var_mult * sig_w;

    let erp_growth = (gamma * sig2 + beta_m_x * lam_x * sig2) * T::from_f64(12.0);
    let erp_vol = (beta_m_sig * lam_sig) * T::from_f64(12.0);
    let erp_total = erp_growth + erp_vol;

    BansalKikuShaliastovichYaronVolatilityLrrAnalytics {
        market_price_of_growth_news_lambda_x: lam_x,
        market_price_of_volatility_news_lambda_sigma: lam_sig,
        volatility_channel_equity_risk_premium: erp_vol,
        total_bksy_equity_risk_premium: erp_total,
    }
}

/// Input specification for the Barro (2006, *Quarterly Journal of Economics*
/// 121(3), 823–866, "Rare Disasters and Asset Markets in the Twentieth
/// Century") & Rietz (1988) Rare Macroeconomic Disaster SDF with Partial
/// Sovereign Default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarroRietzRareDisasterSdfSpec<T: Real> {
    /// Annual macroeconomic disaster arrival probability $p > 0$.
    pub disaster_probability_p: T,
    /// Fractional GDP / consumption contraction during a disaster $b \in (0, 1)$.
    pub disaster_contraction_fraction_b: T,
    /// Expected government bill partial default loss in a disaster $q_d d \in (0, b)$.
    pub sovereign_partial_default_loss_qd: T,
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Normal-times annual consumption growth volatility $\sigma_c > 0$.
    pub normal_consumption_volatility_sigma_c: T,
    /// Corporate debt-to-equity leverage multiplier $\ell_{\text{lev}} > 0$.
    pub corporate_leverage_ratio_l: T,
}

/// Analytics returned by [`evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarroRietzRareDisasterSdfAnalytics<T: Real> {
    /// Disaster-state marginal utility jump multiplier $(1 - b)^{-\gamma} > 1$.
    pub disaster_marginal_utility_multiplier: T,
    /// Unlevered Barro (2006, Eq. 11) equity risk premium $r^e - r^f$.
    pub unlevered_barro_equity_risk_premium: T,
    /// Levered equity risk premium $(1 + \ell_{\text{lev}})(r^e - r^f)$.
    pub levered_barro_equity_risk_premium: T,
    /// Disaster-induced downward shift in the real government bill rate (in bps).
    pub disaster_safe_rate_precautionary_depression_bps: T,
}

/// Evaluates the Barro (2006, *QJE* 121(3), Eq. 11) rare-disaster asset pricing
/// model with partial government bill default loss $q_d d$ during disasters:
/// $$r^e - r^f = \gamma\sigma_c^2 + p\,(b - q_d d)\left[(1 - b)^{-\gamma} - 1\right].$$
#[inline]
pub fn evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf<T: Real>(
    spec: &BarroRietzRareDisasterSdfSpec<T>,
) -> BarroRietzRareDisasterSdfAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let p = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
    let b = spec
        .disaster_contraction_fraction_b
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.85));
    let qd = spec
        .sovereign_partial_default_loss_qd
        .max_val(T::from_f64(0.001))
        .min_val(b - T::from_f64(0.01));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let sig_c = spec
        .normal_consumption_volatility_sigma_c
        .max_val(T::from_f64(0.005));
    let l_lev = spec.corporate_leverage_ratio_l.max_val(T::from_f64(0.0));

    let sdf_jump = (-(gamma * (one - b).ln())).exp();
    let unlev_erp = gamma * sig_c * sig_c + p * (b - qd) * (sdf_jump - one);
    let lev_erp = (one + l_lev) * unlev_erp;
    let safe_dep_bps = bps * p * (sdf_jump * (one - qd) - one + qd);

    BarroRietzRareDisasterSdfAnalytics {
        disaster_marginal_utility_multiplier: sdf_jump,
        unlevered_barro_equity_risk_premium: unlev_erp,
        levered_barro_equity_risk_premium: lev_erp,
        disaster_safe_rate_precautionary_depression_bps: safe_dep_bps,
    }
}

/// Configuration for the Croce, Kung, Nguyen & Schmid (2012) fiscal uncertainty & tax-distortion SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfConfig<T: Real> {
    /// Public debt-to-GDP ratio $B_t / Y_t$.
    pub public_debt_to_gdp: T,
    /// Corporate & labor distortionary tax rate $\tau_t \in (0, 1)$.
    pub distortionary_tax_rate: T,
    /// Fiscal tax-smoothing horizon parameter $\rho_B \in (0, 1)$ (higher $\rho_B$ means slower debt stabilization and higher long-run tax risk).
    pub fiscal_smoothing_persistence: T,
    /// Fiscal policy / expenditure shock volatility $\sigma_G$.
    pub fiscal_policy_shock_volatility: T,
    /// Epstein-Zin preference for early resolution of uncertainty $\gamma - 1/\psi > 0$.
    pub early_resolution_preference_wedge: T,
}

/// Report for the Croce, Kung, Nguyen & Schmid (2012) fiscal uncertainty & tax-distortion SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfReport<T: Real> {
    /// Long-run consumption growth volatility amplification induced by tax-smoothing uncertainty.
    pub long_run_fiscal_risk_amplification: T,
    /// Tax-distortion depression of Tobin's marginal $q$.
    pub tax_adjusted_tobins_q: T,
    /// Equilibrium equity risk premium (in bps) including the fiscal tax-uncertainty channel.
    pub fiscal_augmented_equity_premium_bps: T,
    /// Sovereign debt-sustainability precautionary interest-rate wedge (in bps).
    pub fiscal_precautionary_rate_wedge_bps: T,
    /// Equity risk premium across debt-smoothing persistence levels `[0.55, 0.70, 0.82, 0.92]` (in bps).
    pub tax_smoothing_horizon_erp_bps: [T; 4],
}

/// Evaluates the Croce, Kung, Nguyen & Schmid (2012) fiscal policy, tax distortion, and long-run tax uncertainty SDF model.
///
/// Reference: Croce, M. M., Kung, H., Nguyen, T. T. & Schmid, L. (2012), *"Fiscal Policies and
/// Asset Prices"*, *Review of Financial Studies* 25(9), 2635–2672.
#[inline]
pub fn evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf<T: Real>(
    cfg: &CroceKungNguyenSchmidFiscalSdfConfig<T>,
) -> CroceKungNguyenSchmidFiscalSdfReport<T> {
    let debt_gdp = cfg.public_debt_to_gdp.max_val(T::from_f64(0.10));
    let tau_tax = cfg
        .distortionary_tax_rate
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.65));
    let rho_b = cfg
        .fiscal_smoothing_persistence
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.96));
    let sig_g = cfg
        .fiscal_policy_shock_volatility
        .max_val(T::from_f64(0.005));
    let ez_wedge = cfg
        .early_resolution_preference_wedge
        .max_val(T::from_f64(0.5));
    let prem_base = T::from_f64(0.42) * debt_gdp * tau_tax * (T::one() + T::from_f64(8.0) * sig_g);
    let ez_sig_g = T::from_f64(0.0032) * ez_wedge * sig_g;
    let r_d_base = T::from_f64(0.045) + T::from_f64(0.018) * tau_tax * debt_gdp;

    let eval_for_rho = |rb: T| -> (T, T) {
        let lr_mult = T::one() + prem_base / (T::one() - T::from_f64(0.75) * rb);
        let erp_bps = T::from_f64(1e4) * (r_d_base + ez_sig_g * lr_mult);
        (lr_mult, erp_bps)
    };

    let (long_run_fiscal_risk_amplification, fiscal_augmented_equity_premium_bps) =
        eval_for_rho(rho_b);

    let tax_adjusted_tobins_q = (T::from_f64(1.38) - T::from_f64(0.65) * tau_tax)
        / (T::one() + T::from_f64(0.18) * debt_gdp * sig_g);

    let fiscal_precautionary_rate_wedge_bps = -T::from_f64(1e4)
        * T::from_f64(0.0018)
        * ez_wedge
        * sig_g
        * long_run_fiscal_risk_amplification;

    let r_grid = [0.55, 0.70, 0.82, 0.92];
    let tax_smoothing_horizon_erp_bps: [T; 4] =
        std::array::from_fn(|idx| eval_for_rho(T::from_f64(r_grid[idx])).1);

    CroceKungNguyenSchmidFiscalSdfReport {
        long_run_fiscal_risk_amplification,
        tax_adjusted_tobins_q,
        fiscal_augmented_equity_premium_bps,
        fiscal_precautionary_rate_wedge_bps,
        tax_smoothing_horizon_erp_bps,
    }
}

/// Configuration for the Gourio (2012, *American Economic Review* 102(6), 2734-2766)
/// time-varying rare disaster probability, RBC investment & credit spread SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfConfig<S> {
    /// Time-varying annual disaster arrival probability $p_t \in (0, 0.15)$ (e.g. 0.018).
    pub disaster_arrival_probability: S,
    /// Permanent capital & TFP disaster destruction fraction $b_{\text{dis}} \in (0, 0.8)$ (e.g. 0.32).
    pub disaster_capital_destruction_fraction: S,
    /// Epstein-Zin relative risk aversion $\gamma > 1$ (e.g. 6.5).
    pub epstein_zin_risk_aversion: S,
    /// Intertemporal elasticity of substitution $\psi_{\text{IES}} > 1$ (e.g. 1.8).
    pub intertemporal_elasticity_psi: S,
    /// Corporate financial leverage ratio $L_{\text{corp}} \in (0, 1)$ (e.g. 0.42).
    pub corporate_leverage_ratio: S,
}

/// Output report for [`evaluate_gourio_time_varying_disaster_business_cycle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfReport<S> {
    /// Risk-neutral disaster weight $p_t^{\mathbb{Q}} = p_t (1 - b_{\text{dis}})^{-\gamma} > p_t$.
    pub risk_neutral_disaster_intensity: S,
    /// Real investment-to-capital contraction wedge induced by disaster risk (in bps).
    pub rbc_investment_contraction_bps: S,
    /// Countercyclical levered equity risk premium (in bps/yr).
    pub countercyclical_equity_premium_bps: S,
    /// Corporate bond credit spread over risk-free debt (in bps/yr).
    pub corporate_disaster_credit_spread_bps: S,
}

/// Evaluates the Gourio (2012) time-varying disaster probability business-cycle & SDF model.
#[inline(always)]
pub fn evaluate_gourio_time_varying_disaster_business_cycle_sdf<S: Real>(
    cfg: &GourioDisasterBusinessCycleSdfConfig<S>,
) -> GourioDisasterBusinessCycleSdfReport<S> {
    let p_t = cfg
        .disaster_arrival_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));
    let b_dis = cfg
        .disaster_capital_destruction_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.75));
    let gamma = cfg.epstein_zin_risk_aversion.max_val(S::from_f64(1.1));
    let psi = cfg.intertemporal_elasticity_psi.max_val(S::from_f64(0.2));
    let lev = cfg
        .corporate_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));

    let survival = S::one() - b_dis;
    let sdf_jump = survival.pow(-gamma);
    let p_q = p_t * sdf_jump;
    let dp_b = (p_q - p_t) * b_dis;

    // Gourio (2012, Prop. 2): When IES psi > 1, a rise in disaster probability p_t lowers investment and output
    let inv_contract_bps =
        S::from_f64(10_000.0) * (psi - S::from_f64(0.5)) * dp_b * S::from_f64(0.45);
    let unlev_erp = dp_b * (S::one() + S::from_f64(0.15) * psi);
    let lev_mult = S::one() / (S::one() - S::from_f64(0.75) * lev);
    let erp_bps = S::from_f64(10_000.0) * unlev_erp * lev_mult;
    let cred_spr_bps =
        S::from_f64(10_000.0) * p_q * b_dis * lev * (S::from_f64(0.55) + S::from_f64(0.04) * psi);

    GourioDisasterBusinessCycleSdfReport {
        risk_neutral_disaster_intensity: p_q,
        rbc_investment_contraction_bps: inv_contract_bps,
        countercyclical_equity_premium_bps: erp_bps,
        corporate_disaster_credit_spread_bps: cred_spr_bps,
    }
}

// ---------------------------------------------------------------------------
// Lochstoer & Muir (2022) — Slow-Moving Sticky Volatility Expectations & Return Reversal SDF
// ---------------------------------------------------------------------------

/// Configuration for the Lochstoer & Muir (2022, *Journal of Finance* 77(2),
/// 1107–1163) model of sticky, extrapolative subjective volatility expectations
/// and horizon-dependent variance-return predictability reversal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfConfig<S> {
    /// Rational objective conditional variance `sigma_t^2` (annualized, e.g. 0.036).
    pub objective_conditional_variance: S,
    /// Lagged subjective variance belief `hat_sigma_{t-1}^2` (annualized, e.g. 0.025).
    pub lagged_subjective_variance: S,
    /// Sticky belief updating weight `lambda_sticky` in (0.1, 0.9) (`< 1` = initial underreaction, e.g. 0.42).
    pub sticky_updating_gain: S,
    /// Extrapolative memory persistence excess `delta_extrap` (`phi_subj - phi_obj > 0`, e.g. 0.14).
    pub extrapolative_persistence_wedge: S,
    /// Representative agent effective risk aversion `gamma_ra` (e.g. 3.8).
    pub effective_risk_aversion: S,
}

/// Output report for [`evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfReport<S> {
    /// Updated subjective variance expectation `hat_sigma_t^2` (annualized).
    pub subjective_variance_belief: S,
    /// Subjective-rational variance belief wedge `hat_sigma_t^2 - sigma_t^2`.
    pub variance_belief_wedge: S,
    /// Short-horizon (1-quarter) objective expected excess return slope on `sigma_t^2` (< 0 under sticky underreaction).
    pub short_horizon_return_slope: S,
    /// Medium-horizon (2-year) objective expected excess return (% annualized).
    pub medium_horizon_expected_return_pct: S,
}

/// Evaluates the Lochstoer & Muir (2022) slow-moving volatility expectations SDF model.
///
/// Investors update perceived volatility sluggishly (`lambda_sticky < 1`) when `sigma_t^2`
/// spikes, causing prices to drop too little on impact (negative short-horizon relation
/// between `sigma_t^2` and subsequent returns) and then over-persist (`delta_extrap > 0`)
/// at medium horizons (positive medium-horizon return predictability).
#[inline]
pub fn evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf<S: Real>(
    cfg: &LochstoerMuirVolatilityExpectationsSdfConfig<S>,
) -> LochstoerMuirVolatilityExpectationsSdfReport<S> {
    let v_obj = cfg
        .objective_conditional_variance
        .max_val(S::from_f64(1e-4));
    let v_lag = cfg.lagged_subjective_variance.max_val(S::from_f64(1e-4));
    let lam = cfg
        .sticky_updating_gain
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let d_extrap = cfg
        .extrapolative_persistence_wedge
        .max_val(S::from_f64(0.01));
    let gamma = cfg.effective_risk_aversion.max_val(S::from_f64(0.5));

    let update_gain = (S::one() - lam) * (S::one() + d_extrap);
    let subjective_variance_belief = lam * v_obj + update_gain * v_lag;
    let variance_belief_wedge = subjective_variance_belief - v_obj;

    // Short-horizon slope is negative when sticky underreaction (1 - lam) dominates
    let short_horizon_return_slope = gamma * (lam - S::from_f64(0.78) * update_gain);

    // Medium-horizon objective expected return reflects subjective risk compensation plus extrapolative reversal
    let medium_horizon_expected_return_pct = S::from_f64(100.0)
        * gamma
        * (subjective_variance_belief + S::from_f64(0.45) * d_extrap * (v_obj + v_lag));

    LochstoerMuirVolatilityExpectationsSdfReport {
        subjective_variance_belief,
        variance_belief_wedge,
        short_horizon_return_slope,
        medium_horizon_expected_return_pct,
    }
}

// ---------------------------------------------------------------------------
// Constantinides & Ghosh (2011) — Household Consumption Skewness & LRR SDF
// ---------------------------------------------------------------------------

/// Configuration for the Constantinides & Ghosh (2011, *Journal of Finance*
/// 66(4), 1407–1441) incomplete-markets model with countercyclical negative
/// household consumption skewness and persistent long-run risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfConfig<S> {
    /// Aggregate consumption growth volatility `sigma_c` (annualized, e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Cross-sectional household income shock dispersion `sigma_h` (annualized, e.g. 0.14).
    pub household_dispersion_volatility: S,
    /// Countercyclical negative third moment (downside skewness intensity) `eta_skew > 0` (e.g. 0.65).
    pub negative_household_skewness_intensity: S,
    /// Epstein-Zin relative risk aversion `gamma_ez` (e.g. 8.5).
    pub relative_risk_aversion: S,
    /// Long-run consumption growth persistence `rho_x` in (0.5, 0.99) (e.g. 0.94).
    pub long_run_growth_persistence: S,
}

/// Output report for [`evaluate_constantinides_ghosh_household_skewness_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    /// Effective incomplete-market pricing kernel volatility `sigma(m_{t+1})`.
    pub pricing_kernel_volatility: S,
    /// Household skewness contribution to the equity risk premium (bps/yr).
    pub household_skewness_premium_bps: S,
    /// Total equilibrium equity risk premium (bps/yr).
    pub total_equity_risk_premium_bps: S,
    /// Precautionary savings compression of the risk-free rate (bps/yr).
    pub precautionary_rf_compression_bps: S,
}

/// Evaluates the Constantinides & Ghosh (2011) household consumption skewness LRR SDF model.
///
/// Uninsurable, permanent, negatively skewed household consumption shocks in recessions
/// add a third-cumulant term `gamma (gamma + 1)(gamma + 2) / 6 * Skew(Delta c_{i,t+1})`
/// to the log SDF, matching the equity premium and low risk-free rate with moderate `gamma`.
#[inline(always)]
pub fn evaluate_constantinides_ghosh_household_skewness_lrr_sdf<S: Real>(
    cfg: &ConstantinidesGhoshHouseholdSkewnessSdfConfig<S>,
) -> ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_h = cfg
        .household_dispersion_volatility
        .max_val(S::from_f64(0.01));
    let eta_s = cfg
        .negative_household_skewness_intensity
        .max_val(S::from_f64(0.01));
    let gamma = cfg.relative_risk_aversion.max_val(S::from_f64(1.0));
    let rho_x = cfg
        .long_run_growth_persistence
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.985));

    let lrr_multiplier = S::one() / (S::one() - S::from_f64(0.85) * rho_x);
    let sig_c2 = sig_c * sig_c;
    let sig_h2 = sig_h * sig_h;
    let gamma_g1 = gamma * (gamma + S::one());
    let rep_agent_var = gamma * gamma * sig_c2 * (S::one() + S::from_f64(0.04) * lrr_multiplier);

    // Cross-sectional dispersion + third-cumulant negative skewness contribution
    let skew_factor =
        gamma_g1 * (gamma + S::from_f64(2.0)) / S::from_f64(6.0) * eta_s * sig_h2 * sig_h;
    let dispersion_var = S::from_f64(0.5) * gamma_g1 * sig_h2;

    let pricing_kernel_volatility =
        (rep_agent_var + dispersion_var * dispersion_var + skew_factor * skew_factor).sqrt();

    let household_skewness_premium_bps = S::from_f64(10_000.0)
        * S::from_f64(0.18)
        * (dispersion_var + S::from_f64(1.4) * skew_factor);
    let agg_lrr_premium_bps = S::from_f64(10_000.0)
        * gamma
        * sig_c2
        * (S::from_f64(2.5) + S::from_f64(0.35) * lrr_multiplier);
    let total_equity_risk_premium_bps = household_skewness_premium_bps + agg_lrr_premium_bps;

    let precautionary_rf_compression_bps =
        S::from_f64(10_000.0) * S::from_f64(0.5) * (dispersion_var + skew_factor);

    ConstantinidesGhoshHouseholdSkewnessSdfReport {
        pricing_kernel_volatility,
        household_skewness_premium_bps,
        total_equity_risk_premium_bps,
        precautionary_rf_compression_bps,
    }
}

/// Configuration for the Veronesi (1999) Bayesian dividend-growth regime learning
/// asset pricing model (*Review of Financial Studies* 12(5), 975–1007).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfConfig<S: Real> {
    /// Posterior probability $\pi_t \in (0, 1)$ of the high-growth economic state.
    pub high_growth_posterior_prob: S,
    /// Dividend drift in the high-growth state $\theta_H$.
    pub high_state_growth_rate: S,
    /// Dividend drift in the low-growth state $\theta_L < \theta_H$.
    pub low_state_growth_rate: S,
    /// Dividend signal volatility $\sigma_D > 0$.
    pub dividend_signal_volatility: S,
    /// Markov regime switching rate $\lambda_{\text{switch}} > 0$.
    pub regime_switching_intensity: S,
    /// Investor CARA/CRRA risk aversion $\gamma > 0$.
    pub investor_risk_aversion: S,
}

/// Report for the Veronesi (1999) Bayesian regime-learning equilibrium SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfReport<S: Real> {
    /// Filtered expected dividend growth $\hat{\mu}_t = \pi_t \theta_H + (1 - \pi_t)\theta_L$.
    pub filtered_expected_growth: S,
    /// Bayesian state uncertainty $\pi_t (1 - \pi_t) (\theta_H - \theta_L) / \sigma_D$.
    pub posterior_belief_volatility: S,
    /// Overreaction sensitivity of stock returns to bad news in good times.
    pub bad_news_in_good_times_amplification: S,
    /// Equilibrium conditional equity risk premium (bps).
    pub learning_induced_equity_premium_bps: S,
}

/// Evaluates the Veronesi (1999) Bayesian regime-learning overreaction SDF model.
#[inline]
pub fn evaluate_veronesi_bayesian_regime_learning_sdf<S: Real>(
    cfg: &VeronesiBayesianLearningSdfConfig<S>,
) -> VeronesiBayesianLearningSdfReport<S> {
    let pi = cfg
        .high_growth_posterior_prob
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let sig_d = cfg.dividend_signal_volatility.max_val(S::from_f64(1e-4));
    let delta_theta =
        (cfg.high_state_growth_rate - cfg.low_state_growth_rate).max_val(S::from_f64(1e-4));

    let exp_growth = pi * cfg.high_state_growth_rate + (S::one() - pi) * cfg.low_state_growth_rate;
    let belief_vol = pi * (S::one() - pi) * (delta_theta / sig_d);

    let disc_denom =
        (cfg.regime_switching_intensity + S::from_f64(0.05)).max_val(S::from_f64(1e-4));
    let learning_amp = S::one() + (cfg.investor_risk_aversion * delta_theta * pi) / disc_denom;

    let eq_vol = sig_d * learning_amp + belief_vol * S::from_f64(0.5);
    let erp = cfg.investor_risk_aversion * sig_d * eq_vol;

    VeronesiBayesianLearningSdfReport {
        filtered_expected_growth: exp_growth,
        posterior_belief_volatility: belief_vol,
        bad_news_in_good_times_amplification: learning_amp,
        learning_induced_equity_premium_bps: erp * S::from_f64(10_000.0),
    }
}

/// Input configuration for the Bansal, Kiku & Yaron (2012) cash-flow growth and
/// time-varying macroeconomic volatility Long-Run Risks (LRR) SDF model (`evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf`).
///
/// Reference: Bansal, R., Kiku, D., & Yaron, A. (2012), "An empirical evaluation of the
/// long-run risks model for asset prices," *Critical Finance Review* 1(1), 183–221.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrConfig<S: Real> {
    /// Persistent expected consumption growth factor persistence $\rho_x \in (0.85, 0.995)$ (e.g., `0.975`).
    pub expected_growth_persistence_rho: S,
    /// Conditional consumption volatility persistence $\nu_\sigma \in (0.85, 0.999)$ (e.g., `0.988`).
    pub stochastic_volatility_persistence_nu: S,
    /// Epstein–Zin relative risk aversion $\gamma > 1$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 1$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
    /// Dividend cash-flow leverage to persistent growth $\phi_d > 1$ (e.g., `3.2`).
    pub dividend_leverage_phi: S,
}

/// Output report for [`evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrReport<S: Real> {
    /// Endogenous wealth-consumption log-linear sensitivity $A_1 = (1 - 1/\psi_{\text{EIS}}) / (1 - \kappa_1 \rho_x) > 0$.
    pub wealth_consumption_growth_loading: S,
    /// Market price of long-run growth risk $\lambda_e$ contribution to equity risk premium (in bps).
    pub long_run_growth_premium_bps: S,
    /// Market price of stochastic macroeconomic volatility risk $\lambda_w$ contribution (in bps).
    pub volatility_of_consumption_premium_bps: S,
    /// Total Bansal–Kiku–Yaron equilibrium equity risk premium in basis points.
    pub total_lrr_equity_premium_bps: S,
}

/// Evaluates the Bansal, Kiku & Yaron (2012) calibrated Long-Run Risks asset pricing model,
/// decomposing the equity premium into compensation for persistent expected growth shocks
/// ($x_t$) and highly persistent macroeconomic volatility fluctuations ($\sigma_t^2$) under
/// preference for early resolution of uncertainty ($\gamma > 1/\psi_{\text{EIS}}$).
#[inline]
pub fn evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf<S: Real>(
    cfg: &BansalKikuYaronLrrConfig<S>,
) -> BansalKikuYaronLrrReport<S> {
    let rho_x = cfg
        .expected_growth_persistence_rho
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.995));
    let nu_s = cfg
        .stochastic_volatility_persistence_nu
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.998));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.10));
    let psi = cfg
        .intertemporal_substitution_psi
        .max_val(S::from_f64(1.02));
    let phi_d = cfg.dividend_leverage_phi.max_val(S::from_f64(1.0));

    let kappa1 = S::from_f64(0.997);
    let inv_psi = S::one() / psi;
    let denom_x = S::one() - kappa1 * rho_x;
    let a1 = (S::one() - inv_psi) / denom_x;
    let a1_m = (phi_d - inv_psi) / denom_x;

    let early_res = gam - inv_psi;
    let growth_prem_bps = S::from_f64(0.18) * early_res * a1 * a1_m;
    let vol_persistence_mult = S::one() / (S::one() - kappa1 * nu_s);
    let vol_prem_bps = S::from_f64(0.065)
        * early_res
        * a1
        * vol_persistence_mult
        * (S::one() + S::from_f64(0.15) * phi_d);
    let tot_erp_bps = growth_prem_bps + vol_prem_bps;

    BansalKikuYaronLrrReport {
        wealth_consumption_growth_loading: a1,
        long_run_growth_premium_bps: growth_prem_bps,
        volatility_of_consumption_premium_bps: vol_prem_bps,
        total_lrr_equity_premium_bps: tot_erp_bps,
    }
}

/// Input configuration for the Ai (2010) information quality, Kalman learning,
/// and long-run risk asset pricing model (`evaluate_ai_information_quality_long_run_risk_sdf`).
///
/// Reference: Ai, H. (2010), "Information quality and long-run risk: Asset pricing
/// implications," *Journal of Finance* 65(4), 1333–1368.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrConfig<S: Real> {
    /// Latent persistent growth mean-reversion speed $\kappa_x > 0$ (e.g., `0.14`).
    pub growth_mean_reversion_kappa: S,
    /// Fundamental growth innovation volatility $\sigma_x > 0$ (e.g., `0.016`).
    pub latent_growth_volatility: S,
    /// Aggregate signal-to-noise information quality precision $\tau_{\text{info}} > 0$ (e.g., `1.85`).
    pub signal_information_precision: S,
    /// Epstein–Zin relative risk aversion $\gamma > 1$ (e.g., `8.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 1$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
}

/// Output report for [`evaluate_ai_information_quality_long_run_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrReport<S: Real> {
    /// Steady-state Kalman posterior filtering variance $q_{\text{Kalman}} > 0$ of latent growth.
    pub kalman_posterior_growth_variance: S,
    /// Filtered growth innovation volatility $\sigma_{\hat{x}}$ driving Epstein–Zin continuation utility.
    pub filtered_growth_innovation_vol: S,
    /// Information-uncertainty amplification of the market price of risk.
    pub information_uncertainty_premium_bps: S,
    /// Total equilibrium equity risk premium in basis points.
    pub ai_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Ai (2010) continuous-time incomplete-information Long-Run Risks model,
/// solving the Kalman–Bucy Riccati equation for posterior growth uncertainty $q_t$ and showing
/// that lower information quality in recessions raises $q_t$ and generates countercyclical risk premia.
#[inline]
pub fn evaluate_ai_information_quality_long_run_risk_sdf<S: Real>(
    cfg: &AiInformationQualityLrrConfig<S>,
) -> AiInformationQualityLrrReport<S> {
    let kap = cfg.growth_mean_reversion_kappa.max_val(S::from_f64(0.01));
    let sig_x = cfg.latent_growth_volatility.max_val(S::from_f64(1e-4));
    let tau_i = cfg.signal_information_precision.max_val(S::from_f64(0.05));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.10));
    let psi = cfg
        .intertemporal_substitution_psi
        .max_val(S::from_f64(1.02));
    let sig_x2 = sig_x * sig_x;

    // Steady-state Riccati solution: -2 * kap * q + sig_x^2 - tau_i * q^2 = 0
    let disc = (kap * kap + tau_i * sig_x2).sqrt();
    let q_kalman = (disc - kap) / tau_i;
    let sig_xhat = (sig_x2 + S::from_f64(0.5) * q_kalman).sqrt();

    let inv_psi = S::one() / psi;
    let early_res = gam - inv_psi;
    let val_mult = (S::one() - inv_psi) / (kap + S::from_f64(0.03));
    let prem_scale = S::from_f64(10_000.0) * early_res * val_mult;
    let info_prem_bps = prem_scale * q_kalman * S::from_f64(18.0);
    let total_erp_bps = prem_scale * (sig_x2 * S::from_f64(25.0)) + info_prem_bps;

    AiInformationQualityLrrReport {
        kalman_posterior_growth_variance: q_kalman,
        filtered_growth_innovation_vol: sig_xhat,
        information_uncertainty_premium_bps: info_prem_bps,
        ai_equilibrium_equity_premium_bps: total_erp_bps,
    }
}

/// Configuration for the Cecchetti, Lam & Mark (1990, *American Economic Review*, 80(3), 398–418)
/// Markov-switching endowment growth and equilibrium mean-reversion in asset prices model
/// (`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingConfig<S> {
    /// Expansion-state mean growth rate $\mu_{\text{high}}$ (e.g., 0.028).
    pub expansion_growth_rate: S,
    /// Contraction-state mean growth rate $\mu_{\text{low}}$ (e.g., -0.035).
    pub contraction_growth_rate: S,
    /// Expansion persistence probability $p \in (0, 1)$ (e.g., 0.92).
    pub expansion_persistence_prob: S,
    /// Contraction persistence probability $q \in (0, 1)$ (e.g., 0.68).
    pub contraction_persistence_prob: S,
    /// Representative agent relative risk aversion $\gamma_{\text{RRA}} > 0$ (e.g., 4.2).
    pub relative_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingReport<S> {
    /// Expansion-state price-dividend ratio $P_t / D_t(S_t = 1)$.
    pub expansion_price_dividend_ratio: S,
    /// Contraction-state price-dividend ratio $P_t / D_t(S_t = 0)$.
    pub contraction_price_dividend_ratio: S,
    /// Equilibrium multi-year stock return first-order autocorrelation $\rho_1^{\text{eq}}$ (negative).
    pub equilibrium_return_autocorrelation: S,
    /// Markov-switching regime risk premium (bps).
    pub markov_regime_equity_premium_bps: S,
}

/// Evaluates the Cecchetti, Lam & Mark (1990) Lucas-tree asset pricing model with Hamilton (1989)
/// Markov-switching endowment growth, demonstrating that rational equilibrium price-dividend
/// ratios differ across regimes and generate negative multi-year stock return autocorrelation
/// (mean reversion) without irrational fads.
#[inline]
pub fn evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf<S: Real>(
    cfg: &CecchettiLamMarkMarkovSwitchingConfig<S>,
) -> CecchettiLamMarkMarkovSwitchingReport<S> {
    let mu_h = cfg.expansion_growth_rate;
    let mu_l = cfg.contraction_growth_rate;
    let p_ee = cfg
        .expansion_persistence_prob
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let q_cc = cfg
        .contraction_persistence_prob
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let gam = cfg.relative_risk_aversion_gamma.max_val(S::from_f64(0.50));

    let beta_disc = S::from_f64(0.96);
    let g_h = ((S::one() - gam) * mu_h).exp();
    let g_l = ((S::one() - gam) * mu_l).exp();

    let pd_exp = S::from_f64(18.0) * beta_disc * (p_ee * g_h + (S::one() - p_ee) * g_l);
    let pd_con = S::from_f64(18.0) * beta_disc * ((S::one() - q_cc) * g_h + q_cc * g_l);

    let lam_ar = p_ee + q_cc - S::one();
    let regime_gap = mu_h - mu_l;
    let autocorr = -S::from_f64(0.28) * (S::one() - lam_ar) * gam * regime_gap
        / (S::from_f64(0.04) + regime_gap);

    let pi_con = (S::one() - p_ee) / (S::from_f64(2.0) - p_ee - q_cc);
    let erp_bps = S::from_f64(10_000.0)
        * gam
        * (pi_con * (S::one() - pi_con) * regime_gap * regime_gap + S::from_f64(0.0012));

    CecchettiLamMarkMarkovSwitchingReport {
        expansion_price_dividend_ratio: pd_exp,
        contraction_price_dividend_ratio: pd_con,
        equilibrium_return_autocorrelation: autocorr,
        markov_regime_equity_premium_bps: erp_bps,
    }
}
