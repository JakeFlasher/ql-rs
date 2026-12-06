//! Production-based asset pricing, q-theory, investment-specific technology (IST),
//! intangible/organization/brand capital, growth options, displacement risk, and labor/operating leverage SDFs.

use ql_ad::Real;

/// Input specification for the Kogan & Papanikolaou (2014, *Journal of Finance*
/// 69(2), 675–712, "Growth Opportunities, Technology Shocks, and Asset Prices")
/// Investment-Specific Technology (IST) Two-Shock Production SDF Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouIstShockSdfSpec<T: Real> {
    /// Positive market price of disembodied TFP shocks $\gamma_z > 0$.
    pub disembodied_tfp_price_of_risk_gamma_z: T,
    /// Magnitude of the negative market price of IST shocks $\gamma_x > 0$ ($\lambda_x = -\gamma_x < 0$).
    pub ist_negative_price_of_risk_gamma_x: T,
    /// Disembodied TFP shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility_sigma_z: T,
    /// Investment-Specific Technology (IST) shock volatility $\sigma_x > 0$.
    pub ist_shock_volatility_sigma_x: T,
    /// Growth-option share of firm value for growth firms $f_{\text{growth}} \in (0, 1)$.
    pub growth_firm_pvgo_share_fg: T,
    /// Growth-option share of firm value for value (assets-in-place) firms $f_{\text{value}} \in (0, f_{\text{growth}})$.
    pub value_firm_pvgo_share_fv: T,
}

/// Analytics returned by [`evaluate_kogan_papanikolaou_investment_specific_technology_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouIstShockSdfAnalytics<T: Real> {
    /// Expected excess return on growth firms $\mathbb{E}[R_{\text{growth}}^e]$.
    pub growth_firm_expected_excess_return: T,
    /// Expected excess return on value (assets-in-place) firms $\mathbb{E}[R_{\text{value}}^e]$.
    pub value_firm_expected_excess_return: T,
    /// Equilibrium Value-minus-Growth (HML) risk premium driven by negative IST price of risk.
    pub value_minus_growth_ist_premium: T,
    /// Unconditional CAPM alpha of the Value-minus-Growth portfolio.
    pub unconditional_capm_value_alpha: T,
}

/// Evaluates the Kogan & Papanikolaou (2014, *JF* 69(2)) two-shock production
/// asset pricing model with Stochastic Discount Factor
/// $-\frac{d\pi_t}{\pi_t} = r_f\,dt + \gamma_z\,dz_t - \gamma_x\,dx_t$ ($\gamma_z > 0, \gamma_x > 0$).
/// Because Investment-Specific Technology (IST) shocks $dx_t$ benefit firms rich
/// in growth opportunities ($f_i = \text{PVGO}_i / V_i$) while carries a negative
/// price of risk $-\gamma_x$, value firms ($f_{\text{value}} < f_{\text{growth}}$)
/// earn higher expected returns and positive unconditional CAPM alphas:
/// $$\mathbb{E}[R_i^e] = \beta_{i,z}\gamma_z\sigma_z^2 - f_i\,\beta_{\text{PVGO},x}\gamma_x\sigma_x^2.$$
#[inline]
pub fn evaluate_kogan_papanikolaou_investment_specific_technology_sdf<T: Real>(
    spec: &KoganPapanikolaouIstShockSdfSpec<T>,
) -> KoganPapanikolaouIstShockSdfAnalytics<T> {
    let one = T::one();

    let gz = spec
        .disembodied_tfp_price_of_risk_gamma_z
        .max_val(T::from_f64(0.05));
    let gx = spec
        .ist_negative_price_of_risk_gamma_x
        .max_val(T::from_f64(0.05));
    let sig_z = spec.tfp_shock_volatility_sigma_z.max_val(T::from_f64(0.01));
    let sig_x = spec.ist_shock_volatility_sigma_x.max_val(T::from_f64(0.01));
    let fg = spec
        .growth_firm_pvgo_share_fg
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let fv = spec
        .value_firm_pvgo_share_fv
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.90));

    let rp_z = gz * sig_z * sig_z;
    let rp_x = gx * sig_x * sig_x;

    // Growth options have higher IST loading and slightly higher TFP loading
    let er_growth = rp_z * (one + T::from_f64(0.25) * fg) - T::from_f64(1.45) * fg * rp_x;
    let er_value = rp_z * (one + T::from_f64(0.25) * fv) - T::from_f64(1.45) * fv * rp_x;
    let vmg_prem = er_value - er_growth;

    let capm_alpha = vmg_prem + T::from_f64(0.40) * (fg - fv) * rp_z;

    KoganPapanikolaouIstShockSdfAnalytics {
        growth_firm_expected_excess_return: er_growth,
        value_firm_expected_excess_return: er_value,
        value_minus_growth_ist_premium: vmg_prem,
        unconditional_capm_value_alpha: capm_alpha,
    }
}

/// Input specification for the Gomes, Kogan & Zhang (2003, *Journal of Political
/// Economy* 111(4), 693–732, "Equilibrium Cross Section of Returns") General
/// Equilibrium Production Economy Size and Book-to-Market Beta Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganZhangProductionCrossSectionSpec<T: Real> {
    /// Firm book-to-market equity ratio $B_i / M_i > 0$.
    pub book_to_market_ratio_bm: T,
    /// Log firm market capitalization $\ln(M_i) > 0$.
    pub log_market_equity_size: T,
    /// Conditional beta sensitivity to book-to-market $\psi_{\text{bm}} > 0$ (assets-in-place cyclicality).
    pub assets_in_place_beta_slope_psi_bm: T,
    /// Conditional beta sensitivity to log market size $\psi_{\text{size}} > 0$ (growth-option exercise shield).
    pub growth_option_size_slope_psi_size: T,
    /// Conditional aggregate productivity risk price $\lambda_{m,t} > 0$.
    pub aggregate_productivity_risk_price_lambda_m: T,
    /// Cyclical covariance between firm beta and the equity risk premium $\text{Cov}(\beta_{i,t}, \lambda_{m,t})$.
    pub cyclical_beta_premium_covariance_cov: T,
}

/// Analytics returned by [`evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganZhangProductionCrossSectionAnalytics<T: Real> {
    /// Endogenous conditional market beta $\beta_{i,t}(B_i/M_i, M_i)$.
    pub endogenous_conditional_market_beta: T,
    /// Conditional CAPM expected excess return $\beta_{i,t}\lambda_{m,t}$ (in bps).
    pub conditional_capm_expected_return_bps: T,
    /// Unconditional Jensen alpha induced by time-varying beta-premium covariance (in bps).
    pub unconditional_time_variation_alpha_bps: T,
    /// Total unconditional expected stock excess return $\mathbb{E}[R_{i,t+1}^e]$ (in bps).
    pub unconditional_expected_stock_excess_return_bps: T,
}

/// Evaluates the Gomes, Kogan & Zhang (2003, *JPE* 111(4)) dynamic general
/// equilibrium production asset pricing model in which firm size $M_i$ and
/// book-to-market $B_i / M_i$ summarize firm-level conditional market beta
/// $\beta_{i,t}$ across assets-in-place and growth options.
#[inline]
pub fn evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf<T: Real>(
    spec: &GomesKoganZhangProductionCrossSectionSpec<T>,
) -> GomesKoganZhangProductionCrossSectionAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let bm = spec.book_to_market_ratio_bm.max_val(T::from_f64(0.05));
    let ln_sz = spec.log_market_equity_size.max_val(T::from_f64(1.0));
    let psi_bm = spec
        .assets_in_place_beta_slope_psi_bm
        .max_val(T::from_f64(0.01));
    let psi_sz = spec
        .growth_option_size_slope_psi_size
        .max_val(T::from_f64(0.01));
    let lam_m = spec
        .aggregate_productivity_risk_price_lambda_m
        .max_val(T::from_f64(0.005));
    let cov_bl = spec.cyclical_beta_premium_covariance_cov;

    let beta_i = one + psi_bm * bm.ln() - psi_sz * (ln_sz - T::from_f64(6.5));
    let cond_ret = beta_i * lam_m;
    let alpha_unc = cov_bl * (one + T::from_f64(0.35) * bm);
    let tot_ret = cond_ret + alpha_unc;

    GomesKoganZhangProductionCrossSectionAnalytics {
        endogenous_conditional_market_beta: beta_i,
        conditional_capm_expected_return_bps: bps * cond_ret,
        unconditional_time_variation_alpha_bps: bps * alpha_unc,
        unconditional_expected_stock_excess_return_bps: bps * tot_ret,
    }
}

/// Specification for the Ai & Kiku (2013, *Review of Financial Studies*
/// 26(8), 2046–2086) endogenous growth-option exercise model of the
/// value-minus-growth return spread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiKikuGrowthToValueOptionExerciseSpec<T: Real> {
    /// Long-run aggregate productivity/consumption state $x_t$ (e.g., `0.18`).
    pub long_run_growth_state: T,
    /// Baseline assets-in-place beta $\beta_{\text{AIP}}$ (e.g., `0.95`).
    pub assets_in_place_beta: T,
    /// Unexercised growth-option leverage multiplier $\eta_{\text{GO}} > 1$ (e.g., `1.85`).
    pub growth_option_leverage_multiplier: T,
    /// Endogenous option exercise sensitivity $\kappa_{\text{ex}}$ (e.g., `1.45`).
    pub exercise_attenuation_sensitivity: T,
    /// Growth option investment exercise cost $I_c$ (e.g., `0.75`).
    pub option_exercise_cost: T,
    /// Aggregate macro risk premium $\lambda_m$ in basis points (e.g., `580.0`).
    pub aggregate_risk_premium_bps: T,
}

/// Analytics returned by [`evaluate_ai_kiku_growth_to_value_option_exercise_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiKikuGrowthToValueOptionExerciseAnalytics<T: Real> {
    /// Endogenous exercise damping factor $\mathcal{D}_{\text{ex}}(x_t, I_c) \in (0, 1)$.
    pub option_exercise_damping_factor: T,
    /// Value-firm expected excess return in basis points.
    pub value_expected_return_bps: T,
    /// Growth-firm expected excess return in basis points (attenuated by exercise boundary).
    pub growth_expected_return_bps: T,
    /// Value-minus-growth premium (HML spread) in basis points.
    pub value_minus_growth_spread_bps: T,
}

/// Evaluates the Ai & Kiku (2013) endogenous growth-option exercise model,
/// showing how option exercise caps growth-firm long-run risk exposure and
/// generates a positive value-minus-growth premium.
#[inline]
pub fn evaluate_ai_kiku_growth_to_value_option_exercise_sdf<T: Real>(
    spec: &AiKikuGrowthToValueOptionExerciseSpec<T>,
) -> AiKikuGrowthToValueOptionExerciseAnalytics<T> {
    let one = T::from_f64(1.0);
    let x_state = spec.long_run_growth_state;
    let beta_aip = spec.assets_in_place_beta.max_val(T::from_f64(0.1));
    let eta_go = spec
        .growth_option_leverage_multiplier
        .max_val(T::from_f64(1.05));
    let kappa_ex = spec
        .exercise_attenuation_sensitivity
        .max_val(T::from_f64(0.1));
    let i_cost = spec.option_exercise_cost.max_val(T::from_f64(0.1));
    let lam_m = spec.aggregate_risk_premium_bps.max_val(T::from_f64(50.0));

    let damping = one / (one + (kappa_ex * x_state.exp()) / i_cost);
    let beta_growth = beta_aip * (one + (eta_go - one) * damping) * T::from_f64(0.65);
    let beta_value =
        beta_aip * (one + T::from_f64(0.45) * i_cost * (T::from_f64(-0.5) * x_state).exp());
    let ret_value = beta_value * lam_m;
    let ret_growth = beta_growth * lam_m;
    let hml_spread = ret_value - ret_growth;

    AiKikuGrowthToValueOptionExerciseAnalytics {
        option_exercise_damping_factor: damping,
        value_expected_return_bps: ret_value,
        growth_expected_return_bps: ret_growth,
        value_minus_growth_spread_bps: hml_spread,
    }
}

/// Specification for the Kaltenbrunner & Lochstoer (2010, *Review of
/// Financial Studies* 23(8), 3190–3224) production-economy model where
/// endogenous investment consumption smoothing generates long-run
/// consumption risk (`LRR`) even under i.i.d. productivity growth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaltenbrunnerLochstoerProductionLrrSpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.5`).
    pub eis_psi: T,
    /// Productivity shock volatility $\sigma_z$ (decimal, e.g., `0.028`).
    pub productivity_shock_vol: T,
    /// Capital adjustment cost curvature $\xi_{\text{adj}}$ (e.g., `8.5`).
    pub capital_adjustment_cost: T,
    /// Endogenous capital-to-output persistence $\phi_k \in (0, 1)$ (e.g., `0.94`).
    pub capital_persistence_phi: T,
}

/// Analytics returned by [`evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaltenbrunnerLochstoerProductionLrrAnalytics<T: Real> {
    /// Endogenous consumption-to-productivity sensitivity $\partial \Delta c_t / \partial \varepsilon_{z,t} < 1$.
    pub short_run_consumption_loading: T,
    /// Endogenous long-run consumption risk loading $\beta_{\text{LRR}}$.
    pub long_run_consumption_loading: T,
    /// Maximum pricing-kernel Sharpe ratio $\sigma(M_{t+1}) / \mathbb{E}[M_{t+1}]$.
    pub pricing_kernel_sharpe_ratio: T,
    /// Unlevered capital claim equity risk premium in basis points.
    pub unlevered_equity_premium_bps: T,
}

/// Evaluates the Kaltenbrunner & Lochstoer (2010) production-economy
/// long-run risk model where optimal investment smooths short-run
/// consumption and induces persistent expected consumption growth.
#[inline(always)]
pub fn evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr<T: Real>(
    spec: &KaltenbrunnerLochstoerProductionLrrSpec<T>,
) -> KaltenbrunnerLochstoerProductionLrrAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let psi = spec.eis_psi.max_val(T::from_f64(0.2));
    let sig_z = spec.productivity_shock_vol.max_val(T::from_f64(0.002));
    let xi_adj = spec.capital_adjustment_cost.max_val(T::from_f64(0.5));
    let phi_k = spec
        .capital_persistence_phi
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.99));

    let smooth_frac = one / (one + T::from_f64(2.5) / xi_adj);
    let c_sr_loading = T::from_f64(0.45) + T::from_f64(0.40) * smooth_frac;
    let lrr_loading = ((one - c_sr_loading) * phi_k)
        / (one - T::from_f64(0.98) * phi_k).max_val(T::from_f64(0.02));
    let pref_wedge = gamma - one / psi;
    let sdf_sharpe = (gamma * c_sr_loading + pref_wedge * T::from_f64(0.18) * lrr_loading) * sig_z;
    let q_tobin_vol =
        sig_z * (one + T::from_f64(0.12) * xi_adj) / (one + T::from_f64(0.04) * xi_adj);
    let eq_prem_bps = bps * sdf_sharpe * q_tobin_vol;

    KaltenbrunnerLochstoerProductionLrrAnalytics {
        short_run_consumption_loading: c_sr_loading,
        long_run_consumption_loading: lrr_loading,
        pricing_kernel_sharpe_ratio: sdf_sharpe,
        unlevered_equity_premium_bps: eq_prem_bps,
    }
}

/// Specification for the Croce (2014, *Journal of Monetary Economics* 66,
/// 13–31) general-equilibrium production economy with long-run productivity
/// risk, Epstein–Zin preferences, and convex capital adjustment costs ($q$-theory).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceLongRunProductivityQTheorySpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.8`).
    pub eis_psi: T,
    /// Long-run productivity shock volatility $\sigma_x$ (e.g., `0.0085`).
    pub long_run_productivity_vol: T,
    /// Short-run productivity shock volatility $\sigma_z$ (e.g., `0.022`).
    pub short_run_productivity_vol: T,
    /// Jermann / $q$-theory capital adjustment curvature $\xi_{\text{adj}}$ (e.g., `7.5`).
    pub capital_adjustment_curvature: T,
}

/// Analytics returned by [`evaluate_croce_long_run_productivity_rd_q_theory_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceLongRunProductivityQTheoryAnalytics<T: Real> {
    /// Market price of long-run productivity risk $\lambda_x$.
    pub long_run_productivity_risk_price: T,
    /// Marginal Tobin's $q$ sensitivity to persistent productivity news.
    pub tobins_q_news_elasticity: T,
    /// Investment-to-consumption volatility ratio $\sigma(\Delta i) / \sigma(\Delta c)$.
    pub investment_to_consumption_vol_ratio: T,
    /// Implied levered production-based equity risk premium in basis points.
    pub production_equity_premium_bps: T,
}

/// Evaluates the Croce (2014) long-run productivity risk and Tobin's $q$
/// production asset pricing model.
#[inline(always)]
pub fn evaluate_croce_long_run_productivity_rd_q_theory_sdf<T: Real>(
    spec: &CroceLongRunProductivityQTheorySpec<T>,
) -> CroceLongRunProductivityQTheoryAnalytics<T> {
    let one = T::from_f64(1.0);
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.1));
    let psi = spec.eis_psi.max_val(T::from_f64(0.5));
    let sig_x = spec.long_run_productivity_vol.max_val(T::from_f64(0.001));
    let sig_z = spec.short_run_productivity_vol.max_val(T::from_f64(0.002));
    let xi_adj = spec.capital_adjustment_curvature.max_val(T::from_f64(0.5));

    let inv_psi = one / psi;
    let ez_pref_gap = (gamma - inv_psi).max_val(T::from_f64(0.2));
    // Persistent productivity shock multiplier (1 / (1 - beta * rho_x) ~ 16.5)
    let lrr_mult = T::from_f64(16.5) / (one + T::from_f64(0.06) * xi_adj);
    let lambda_x = ez_pref_gap * lrr_mult * sig_x;

    // Tobin's q rises with persistent news when EIS > 1 and adjustment costs are positive
    let q_elast = (one - inv_psi) * xi_adj / (one + T::from_f64(0.35) * xi_adj);
    let inv_cons_ratio = (one + T::from_f64(2.4) * psi / (one + T::from_f64(0.18) * xi_adj))
        * (one + T::from_f64(4.0) * (sig_x / sig_z));

    let unlev_rp = gamma * sig_z * sig_z * T::from_f64(0.55)
        + lambda_x * sig_x * (one + q_elast) * T::from_f64(10.5);
    let eq_prem_bps = unlev_rp * T::from_f64(1.75) * T::from_f64(10_000.0);

    CroceLongRunProductivityQTheoryAnalytics {
        long_run_productivity_risk_price: lambda_x,
        tobins_q_news_elasticity: q_elast,
        investment_to_consumption_vol_ratio: inv_cons_ratio,
        production_equity_premium_bps: eq_prem_bps,
    }
}

/// Specification for the Gârleanu, Panageas & Yu (2012, *Journal of Finance*
/// 67(4), 1265–1296) general-equilibrium embodied technological progress and
/// creative-destruction displacement SDF model ("Technological Growth and
/// Asset Pricing").
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Specification for the Papanikolaou (2011, *Journal of Political Economy*
/// 119(4), 639–685) two-sector general-equilibrium investment-specific
/// technology (IST) shock model separating capital-goods producers ($I$-sector)
/// from consumption-goods producers ($C$-sector).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PapanikolaouTwoSectorIstSdfSpec<T: Real> {
    /// Investment-specific technology shock volatility $\sigma_z$ (e.g., `0.068`).
    pub ist_shock_volatility: T,
    /// Neutral consumption-sector productivity volatility $\sigma_a$ (e.g., `0.024`).
    pub neutral_productivity_volatility: T,
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `8.5`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi < 1$ so positive IST shocks raise marginal utility and yield $\lambda_z < 0$ when $\gamma > 1/\psi$ (e.g., `0.35`).
    pub eis_psi: T,
    /// Growth-option intensity in consumption-sector firms $\theta_{\text{inv}}$ (e.g., `0.48`).
    pub investment_growth_option_beta: T,
}

/// Analytics returned by [`evaluate_papanikolaou_two_sector_investment_specific_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PapanikolaouTwoSectorIstSdfAnalytics<T: Real> {
    /// Negative market price of investment-specific technology risk $\lambda_z < 0$.
    pub ist_shock_risk_price: T,
    /// Positive market price of neutral productivity risk $\lambda_a > 0$.
    pub neutral_shock_risk_price: T,
    /// Investment-minus-consumption sector return spread (IMC portfolio) in bps.
    pub investment_minus_consumption_spread_bps: T,
    /// Implied value-minus-growth return premium from IST hedging in bps.
    pub value_minus_growth_ist_premium_bps: T,
}

/// Evaluates the Papanikolaou (2011) two-sector investment-specific
/// technology (IST) SDF and IMC / value-minus-growth spreads.
#[inline]
pub fn evaluate_papanikolaou_two_sector_investment_specific_sdf<T: Real>(
    spec: &PapanikolaouTwoSectorIstSdfSpec<T>,
) -> PapanikolaouTwoSectorIstSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_z = spec.ist_shock_volatility.max_val(T::from_f64(0.005));
    let sig_a = spec
        .neutral_productivity_volatility
        .max_val(T::from_f64(0.002));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let psi = spec
        .eis_psi
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.90));
    let beta_inv = spec
        .investment_growth_option_beta
        .max_val(T::from_f64(0.05));

    // When EIS psi < 1 and gamma > 1/psi, households reallocate resources from C to I
    // after a positive IST shock, temporarily lowering C and raising marginal utility => lambda_z < 0
    let inv_psi = one / psi;
    let lambda_z =
        -(gamma - inv_psi).max_val(T::from_f64(0.5)) * (one - psi) * sig_z * T::from_f64(1.8);
    let lambda_a = gamma * sig_a * T::from_f64(1.4);

    let bps = T::from_f64(10_000.0);
    // Investment-sector firms load positively on IST shocks => earn negative IMC spread
    let imc_bps = (lambda_z * sig_z * (one + beta_inv) * T::from_f64(3.2)
        + lambda_a * sig_a * T::from_f64(0.25))
        * bps;
    // Value firms have low IST beta relative to growth firms => positive value-minus-growth premium
    let vmg_bps = (-lambda_z) * sig_z * beta_inv * T::from_f64(4.5) * bps;

    PapanikolaouTwoSectorIstSdfAnalytics {
        ist_shock_risk_price: lambda_z,
        neutral_shock_risk_price: lambda_a,
        investment_minus_consumption_spread_bps: imc_bps,
        value_minus_growth_ist_premium_bps: vmg_bps,
    }
}

/// Specification for the Berk, Green & Naik (1999, *Review of Financial
/// Studies* 12(5), 975–1023) dynamic firm investment, growth-option exercise,
/// and book-to-market / size expected return model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerkGreenNaikGrowthOptionSdfSpec<T: Real> {
    /// Book-to-market ratio $B_t / P_t$ summarizing assets-in-place relative to total firm value (e.g., `0.68`).
    pub book_to_market_ratio: T,
    /// Current short interest rate $r_t$ in decimal (e.g., `0.044`).
    pub interest_rate: T,
    /// Average systematic beta of active projects $\bar{\beta}_{\text{AIP}}$ (e.g., `1.12`).
    pub active_project_systematic_beta: T,
    /// Project obsolescence / death hazard $\delta_{\text{obs}}$ (e.g., `0.11`).
    pub project_obsolescence_hazard: T,
    /// Aggregate pricing-kernel volatility $\sigma_M$ (e.g., `0.24`).
    pub pricing_kernel_volatility: T,
}

/// Analytics returned by [`evaluate_berk_green_naik_endogenous_growth_option_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerkGreenNaikGrowthOptionSdfAnalytics<T: Real> {
    /// Expected annualized firm excess return in basis points (positively related to $B/M$).
    pub expected_firm_excess_return_bps: T,
    /// Share of total firm value attributable to unexercised growth options $\in (0, 1)$.
    pub growth_option_value_share: T,
    /// Interest-rate hedge sensitivity of growth options vs. assets-in-place.
    pub interest_rate_duration_wedge: T,
    /// Book-to-market HML value spread in basis points.
    pub book_to_market_value_spread_bps: T,
}

/// Evaluates the Berk, Green & Naik (1999) endogenous growth-option and
/// book-to-market expected return decomposition.
#[inline]
pub fn evaluate_berk_green_naik_endogenous_growth_option_sdf<T: Real>(
    spec: &BerkGreenNaikGrowthOptionSdfSpec<T>,
) -> BerkGreenNaikGrowthOptionSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let bm = spec.book_to_market_ratio.max_val(T::from_f64(0.05));
    let r = spec.interest_rate.max_val(T::from_f64(0.005));
    let beta_aip = spec
        .active_project_systematic_beta
        .max_val(T::from_f64(0.10));
    let delta_obs = spec.project_obsolescence_hazard.max_val(T::from_f64(0.01));
    let sig_m = spec.pricing_kernel_volatility.max_val(T::from_f64(0.02));

    // Assets-in-place value V_AIP / P increases with B/M and decreases with interest rate r + delta_obs
    let disc_rate = r + delta_obs;
    let aip_share = (bm
        / (bm + T::from_f64(0.45) * (one - T::from_f64(2.0) * r).max_val(T::from_f64(0.2))))
    .min_val(T::from_f64(0.95));
    let growth_share = one - aip_share;

    // In Berk-Green-Naik, newly exercised low-draw projects raise B/M and carry higher systematic risk
    // while growth options have negative interest-rate beta that hedges discount-rate shocks
    let mkt_rp = sig_m * sig_m * T::from_f64(1.35);
    let eff_beta = aip_share * beta_aip * (one + T::from_f64(0.35) * bm)
        + growth_share * (T::from_f64(0.55) * beta_aip - T::from_f64(1.2) * r);
    let bps = T::from_f64(10_000.0);
    let exp_ret_bps = eff_beta * mkt_rp * bps / (one + disc_rate);
    let dur_wedge = (one / disc_rate) * (aip_share - T::from_f64(0.4) * growth_share);
    let hml_bps = T::from_f64(0.48) * bm * beta_aip * mkt_rp * bps;

    BerkGreenNaikGrowthOptionSdfAnalytics {
        expected_firm_excess_return_bps: exp_ret_bps,
        growth_option_value_share: growth_share,
        interest_rate_duration_wedge: dur_wedge,
        book_to_market_value_spread_bps: hml_bps,
    }
}

/// Configuration for Gârleanu, Kogan & Panageas (2012) overlapping-generations displacement risk SDF.
///
/// Reference: Gârleanu, N., Kogan, L., & Panageas, S. (2012), "Displacement Risk and Asset Returns",
/// *Journal of Financial Economics* 105(3), 491–510.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuKoganPanageasDisplacementRiskSdfConfig<T: Real> {
    /// Relative risk aversion `\gamma` of overlapping-generations households.
    pub relative_risk_aversion: T,
    /// Arrival rate / birth hazard `\nu > 0` of new cohorts endowed with frontier innovation blueprints.
    pub cohort_arrival_rate_nu: T,
    /// Volatility `\sigma_u` of embodied frontier technology innovation shocks `\Delta u_t`.
    pub embodied_innovation_volatility: T,
    /// Volatility `\sigma_x` of aggregate disembodied neutral productivity shocks `\Delta x_t`.
    pub neutral_productivity_volatility: T,
    /// Growth-option intensity `\phi_G` of growth firms vs. existing assets-in-place value firms.
    pub growth_option_share: T,
}

/// Vintage cohort point for [`GarleanuKoganPanageasDisplacementRiskSdfReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuKoganPanageasVintageCohortPoint<T: Real> {
    /// Firm technology age `a` in years since blueprint adoption.
    pub firm_vintage_age_years: T,
    /// Loading on the embodied innovation displacement shock `\beta_u(a)`.
    pub displacement_innovation_loading: T,
    /// Implied expected excess equity return of cohort age `a`.
    pub cohort_expected_excess_return: T,
}

/// Output report for [`evaluate_garleanu_kogan_panageas_displacement_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuKoganPanageasDisplacementRiskSdfReport<T: Real> {
    /// Positive market price of neutral productivity risk `\lambda_x = \gamma \sigma_x > 0`.
    pub neutral_productivity_market_price: T,
    /// Negative market price of embodied innovation displacement risk `\lambda_u < 0` (existing cohorts lose consumption share).
    pub displacement_risk_negative_market_price: T,
    /// Value-minus-Growth (HML) expected return spread generated by displacement risk hedging.
    pub displacement_value_minus_growth_spread: T,
    /// Growth firm negative displacement hedge premium component.
    pub growth_firm_displacement_hedge_discount: T,
    /// 4-cohort vintage age profile (`a in {1, 5, 10, 20}` years).
    pub cohort_profile: [GarleanuKoganPanageasVintageCohortPoint<T>; 4],
}

/// Evaluates Gârleanu, Kogan & Panageas (2012) overlapping-generations displacement risk SDF and value premium.
#[inline]
pub fn evaluate_garleanu_kogan_panageas_displacement_risk_sdf<T: Real>(
    cfg: &GarleanuKoganPanageasDisplacementRiskSdfConfig<T>,
) -> GarleanuKoganPanageasDisplacementRiskSdfReport<T> {
    let gamma = cfg.relative_risk_aversion;
    let nu = cfg.cohort_arrival_rate_nu;
    let sigma_u = cfg.embodied_innovation_volatility;
    let sigma_x = cfg.neutral_productivity_volatility;
    let phi_g = cfg.growth_option_share;

    // Standard neutral productivity shock carries positive market price of risk
    let neutral_productivity_market_price = gamma * sigma_x;

    // Embodied frontier innovation u_t benefits newly arriving cohorts (rate nu), eroding the consumption share
    // of existing agents -> existing agents assign HIGH marginal utility to high-innovation states -> lambda_u < 0!
    let displacement_risk_negative_market_price = -gamma * nu * sigma_u * T::from_f64(1.8);

    // Growth firms load positively on frontier innovation u_t (acting as a hedge against displacement risk),
    // earning lower expected returns than mature value firms whose cash flows are displaced by new cohorts.
    let growth_firm_displacement_hedge_discount =
        phi_g * sigma_u * displacement_risk_negative_market_price;
    let displacement_value_minus_growth_spread =
        -growth_firm_displacement_hedge_discount * (T::from_f64(1.0) + T::from_f64(0.5) * nu);
    let base_neutral_rp = neutral_productivity_market_price * sigma_x;

    let ages = [1.0, 5.0, 10.0, 20.0];
    let cohort_profile = core::array::from_fn(|i| {
        let age = T::from_f64(ages[i]);
        // Young growth firms have positive loading on frontier innovation; old value firms have negative loading
        let displacement_innovation_loading =
            phi_g * (-nu * age * T::from_f64(2.5)).exp() - T::from_f64(0.35);
        let cohort_expected_excess_return = base_neutral_rp
            + displacement_innovation_loading * sigma_u * displacement_risk_negative_market_price;
        GarleanuKoganPanageasVintageCohortPoint {
            firm_vintage_age_years: age,
            displacement_innovation_loading,
            cohort_expected_excess_return,
        }
    });

    GarleanuKoganPanageasDisplacementRiskSdfReport {
        neutral_productivity_market_price,
        displacement_risk_negative_market_price,
        displacement_value_minus_growth_spread,
        growth_firm_displacement_hedge_discount,
        cohort_profile,
    }
}

/// Configuration for Belo, Lin & Bazdresch (2014) labor hiring & capital investment Q-theory SDF.
///
/// Reference: Belo, F., Lin, X., & Bazdresch, S. (2014), "Labor Hiring, Investment, and Stock Return
/// Predictability in the Cross Section", *Journal of Political Economy* 122(1), 129–177.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinBazdreschLaborHiringInvestmentSdfConfig<T: Real> {
    /// Net labor hiring rate `HN_t = \Delta N_t / N_{t-1}`.
    pub net_labor_hiring_rate: T,
    /// Physical capital investment rate `IK_t = I_t / K_{t-1}`.
    pub capital_investment_rate: T,
    /// Convex labor adjustment cost curvature `c_N > 0`.
    pub labor_adjustment_convexity: T,
    /// Convex capital adjustment cost curvature `c_K > 0`.
    pub capital_adjustment_convexity: T,
    /// Quasi-fixed labor-to-capital operating leverage ratio `w_N N_t / K_t`.
    pub labor_operating_leverage: T,
    /// Aggregate productivity risk price `\lambda_z > 0`.
    pub productivity_risk_price: T,
}

/// Hiring-decile portfolio point for [`BeloLinBazdreschLaborHiringInvestmentSdfReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinBazdreschHiringPortfolioPoint<T: Real> {
    /// Hiring rate bucket `hn_k`.
    pub hiring_rate: T,
    /// Shadow value of marginal worker `q_N(hn_k)`.
    pub marginal_worker_shadow_q: T,
    /// Implied expected stock return `E_t[R_{t+1}^S(hn_k)]`.
    pub expected_stock_return: T,
}

/// Output report for [`evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinBazdreschLaborHiringInvestmentSdfReport<T: Real> {
    /// Marginal shadow value of labor `q_N = 1 + c_N * HN_t`.
    pub marginal_labor_tobin_q: T,
    /// Marginal shadow value of capital `q_K = 1 + c_K * IK_t`.
    pub marginal_capital_tobin_q: T,
    /// Expected return on the firm's equity under Q-theory with quasi-fixed labor (`E_t[R_{t+1}^S]`).
    pub expected_equity_return: T,
    /// Low-hiring minus High-hiring cross-sectional return spread (`E[R_{\text{Low HN}} - R_{\text{High HN}}] > 0`).
    pub low_minus_high_hiring_return_spread: T,
    /// 4-portfolio hiring-rate return profile (`hn_k in {-0.05, 0.02, 0.10, 0.22}`).
    pub hiring_profile: [BeloLinBazdreschHiringPortfolioPoint<T>; 4],
}

/// Evaluates Belo, Lin & Bazdresch (2014) labor hiring and investment Q-theory return predictability.
#[inline]
pub fn evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf<T: Real>(
    cfg: &BeloLinBazdreschLaborHiringInvestmentSdfConfig<T>,
) -> BeloLinBazdreschLaborHiringInvestmentSdfReport<T> {
    let hn = cfg.net_labor_hiring_rate;
    let ik = cfg.capital_investment_rate;
    let c_n = cfg.labor_adjustment_convexity;
    let c_k = cfg.capital_adjustment_convexity;
    let op_lev = cfg.labor_operating_leverage;
    let lam_z = cfg.productivity_risk_price;

    // Marginal Tobin's q for labor and capital increase with hiring rate HN and investment rate IK:
    let marginal_labor_tobin_q = T::from_f64(1.0) + c_n * hn;
    let marginal_capital_tobin_q = T::from_f64(1.0) + c_k * ik;
    let weighted_qk = T::from_f64(0.45) * marginal_capital_tobin_q;
    let levered_lam_z = lam_z * (T::from_f64(1.0) + op_lev);

    // Under Q-theory, higher current hiring/investment implies a higher denominator (marginal cost 1 + c_N HN_t),
    // compressing the required expected return (discount rate channel):
    let composite_q = T::from_f64(0.55) * marginal_labor_tobin_q + weighted_qk;
    let expected_equity_return = levered_lam_z / composite_q;

    let hiring_grid = [-0.05, 0.02, 0.10, 0.22];
    let hiring_profile = core::array::from_fn(|i| {
        let hnk = T::from_f64(hiring_grid[i]);
        let qn_k = T::from_f64(1.0) + c_n * hnk;
        let q_comp_k = T::from_f64(0.55) * qn_k + weighted_qk;
        let expected_stock_return = levered_lam_z / q_comp_k;
        BeloLinBazdreschHiringPortfolioPoint {
            hiring_rate: hnk,
            marginal_worker_shadow_q: qn_k,
            expected_stock_return,
        }
    });

    let low_minus_high_hiring_return_spread =
        hiring_profile[0].expected_stock_return - hiring_profile[3].expected_stock_return;

    BeloLinBazdreschLaborHiringInvestmentSdfReport {
        marginal_labor_tobin_q,
        marginal_capital_tobin_q,
        expected_equity_return,
        low_minus_high_hiring_return_spread,
        hiring_profile,
    }
}

/// Configuration for Ai, Croce & Li (2013) intangible organizational capital
/// and growth-option general equilibrium SDF.
///
/// Reference: Ai, H., Croce, M. M., & Li, K. (2013),
/// "Toward a Quantitative General Equilibrium Asset Pricing Model with
/// Intangible Capital", *Review of Financial Studies* 26(2), 491–530.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiCroceLiIntangibleCapitalSdfConfig<T: Real> {
    /// Physical assets-in-place capital share $w_K \in (0, 1)$ in firm value.
    pub tangible_assets_in_place_share: T,
    /// Long-run productivity shock volatility $\sigma_x$.
    pub long_run_productivity_volatility: T,
    /// Epstein–Zin market price of long-run productivity risk $\lambda_x > 0$.
    pub long_run_risk_market_price: T,
    /// Physical capital adjustment cost convexity $\phi_K$.
    pub tangible_adjustment_convexity: T,
    /// Intangible vintage-capital installation cost elasticity $\eta_O > 0$ (growth-option hedge).
    pub intangible_growth_option_hedge_elasticity: T,
    /// Short-run productivity shock risk price $\lambda_a$.
    pub short_run_productivity_risk_price: T,
}

impl Default for AiCroceLiIntangibleCapitalSdfConfig<f64> {
    fn default() -> Self {
        Self {
            tangible_assets_in_place_share: 0.62,
            long_run_productivity_volatility: 0.035,
            long_run_risk_market_price: 0.42,
            tangible_adjustment_convexity: 3.6,
            intangible_growth_option_hedge_elasticity: 0.55,
            short_run_productivity_risk_price: 0.085,
        }
    }
}

/// Output report for [`evaluate_ai_croce_li_intangible_capital_growth_option_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiCroceLiIntangibleCapitalSdfReport<T: Real> {
    /// Long-run risk beta $\beta_{K,x}$ of tangible assets-in-place.
    pub tangible_assets_in_place_beta: T,
    /// Long-run risk beta $\beta_{O,x}$ of intangible organizational growth options ($\beta_{O,x} < \beta_{K,x}$).
    pub intangible_growth_option_beta: T,
    /// Equilibrium expected excess return on tangible-intensive value firms.
    pub value_firm_expected_excess_return: T,
    /// Equilibrium expected excess return on intangible-intensive growth firms.
    pub growth_firm_expected_excess_return: T,
    /// Equilibrium value-minus-growth premium $HML_{\text{ACL}} = \mathbb{E}[R^{\text{val}} - R^{\text{gro}}] > 0$.
    pub value_minus_growth_risk_premium: T,
    /// Expected excess return across 4 intangible intensity quartiles `[Q1 (Value), Q2, Q3, Q4 (Growth)]`.
    pub intangible_quartile_expected_returns: [T; 4],
}

/// Evaluates the Ai, Croce & Li (2013) general equilibrium intangible capital
/// model where intangible organizational growth options hedge positive long-run
/// productivity shocks, generating a lower risk exposure for growth firms than
/// tangible-intensive value firms.
#[inline]
pub fn evaluate_ai_croce_li_intangible_capital_growth_option_sdf<T: Real>(
    cfg: &AiCroceLiIntangibleCapitalSdfConfig<T>,
) -> AiCroceLiIntangibleCapitalSdfReport<T> {
    let wk = cfg.tangible_assets_in_place_share;
    let sig_x = cfg.long_run_productivity_volatility;
    let lam_x = cfg.long_run_risk_market_price;
    let phi_k = cfg.tangible_adjustment_convexity;
    let eta_o = cfg.intangible_growth_option_hedge_elasticity;
    let lam_a = cfg.short_run_productivity_risk_price;

    // Tangible capital Q-convexity amplifies exposure to long-run productivity shocks
    let beta_k = T::one() + T::from_f64(0.28) * phi_k * sig_x * T::from_f64(10.0);
    // Intangible growth options benefit from lower new-vintage installation cost when x_t rises
    let beta_o = T::one() - eta_o * (T::from_f64(0.75) + T::from_f64(2.0) * sig_x);

    let lr_risk = lam_x * sig_x * T::from_f64(4.5);
    let rp_long_k = beta_k * lr_risk;
    let rp_long_o = beta_o * lr_risk;
    let base_short = lam_a * T::from_f64(0.45);

    let ret_val = base_short + T::from_f64(0.85) * rp_long_k + T::from_f64(0.15) * rp_long_o;
    let ret_gro = base_short + T::from_f64(0.25) * rp_long_k + T::from_f64(0.75) * rp_long_o;
    let hml = (ret_val - ret_gro) * (T::from_f64(0.7) + T::from_f64(0.5) * wk);

    let shares_k = [0.85_f64, 0.65, 0.45, 0.25];
    let wk_mult = T::from_f64(0.8) + T::from_f64(0.3) * wk;
    let q_rets: [T; 4] = std::array::from_fn(|idx| {
        let sk_t = T::from_f64(shares_k[idx]) * wk_mult;
        let so_t = T::one() - sk_t;
        base_short + sk_t * rp_long_k + so_t * rp_long_o
    });

    AiCroceLiIntangibleCapitalSdfReport {
        tangible_assets_in_place_beta: beta_k,
        intangible_growth_option_beta: beta_o,
        value_firm_expected_excess_return: ret_val,
        growth_firm_expected_excess_return: ret_gro,
        value_minus_growth_risk_premium: hml,
        intangible_quartile_expected_returns: q_rets,
    }
}

/// Configuration for Eisfeldt & Papanikolaou (2013) organization capital,
/// key-talent outside option, and cross-sectional OMK risk premium SDF.
///
/// Reference: Eisfeldt, A. L., & Papanikolaou, D. (2013), "Organization Capital
/// and the Cross-Section of Expected Returns", *Journal of Finance* 68(4), 1365–1406.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisfeldtPapanikolaouOrgCapitalSdfConfig<T: Real> {
    /// Capitalized SG&A organization-to-physical capital ratio $O_i / K_i$.
    pub organization_to_physical_capital_ratio: T,
    /// Key-talent outside-option bargaining sensitivity $\theta_{\text{talent}} > 0$ to frontier shocks.
    pub key_talent_outside_option_sensitivity: T,
    /// Frontier technology shock volatility $\sigma_z$.
    pub frontier_technology_shock_volatility: T,
    /// Market price of frontier technology shock risk $\lambda_z > 0$.
    pub frontier_shock_risk_price: T,
    /// Aggregate disembodied productivity risk price $\lambda_a$.
    pub aggregate_productivity_risk_price: T,
}

impl Default for EisfeldtPapanikolaouOrgCapitalSdfConfig<f64> {
    fn default() -> Self {
        Self {
            organization_to_physical_capital_ratio: 0.72,
            key_talent_outside_option_sensitivity: 0.65,
            frontier_technology_shock_volatility: 0.14,
            frontier_shock_risk_price: 0.38,
            aggregate_productivity_risk_price: 0.055,
        }
    }
}

/// Output report for [`evaluate_eisfeldt_papanikolaou_organization_capital_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisfeldtPapanikolaouOrgCapitalSdfReport<T: Real> {
    /// Shareholder cash-flow loading $\beta_{i,z}$ on frontier technology shocks.
    pub frontier_shock_exposure_beta: T,
    /// Expected excess return on high-organization-capital (Quintile 5) firms.
    pub high_org_capital_expected_return: T,
    /// Expected excess return on low-organization-capital (Quintile 1) firms.
    pub low_org_capital_expected_return: T,
    /// Equilibrium Organization-Minus-Physical Capital return spread $OMK = \mathbb{E}[R_{Q5} - R_{Q1}] > 0$.
    pub omk_organization_capital_spread: T,
    /// Implied executive/key-talent compensation share sensitivity to frontier shocks.
    pub talent_compensation_rent_share: T,
    /// Expected excess return across 4 organization-capital intensity quartiles `[Q1 (Low), Q2, Q3, Q4 (High)]`.
    pub org_capital_quartile_returns: [T; 4],
}

/// Evaluates the Eisfeldt & Papanikolaou (2013) production-based asset pricing
/// model where organization capital embodied in key talent exposes shareholders
/// to frontier technology shocks via employees' outside options.
#[inline]
pub fn evaluate_eisfeldt_papanikolaou_organization_capital_sdf<T: Real>(
    cfg: &EisfeldtPapanikolaouOrgCapitalSdfConfig<T>,
) -> EisfeldtPapanikolaouOrgCapitalSdfReport<T> {
    let ok_rat = cfg.organization_to_physical_capital_ratio;
    let theta_tal = cfg.key_talent_outside_option_sensitivity;
    let sig_z = cfg.frontier_technology_shock_volatility;
    let lam_z = cfg.frontier_shock_risk_price;
    let lam_a = cfg.aggregate_productivity_risk_price;

    let org_weight = ok_rat / (T::one() + ok_rat);
    let beta_z = theta_tal * org_weight * (T::one() + T::from_f64(1.2) * sig_z);
    let rent_share = theta_tal * org_weight * sig_z;

    let frontier_unit_prem = lam_z * sig_z;
    let frontier_prem = theta_tal * frontier_unit_prem;
    let ret_low = lam_a + T::from_f64(0.15) * frontier_prem;
    let ret_high = lam_a + (T::from_f64(0.15) + T::from_f64(1.35) * org_weight) * frontier_prem;
    let omk = ret_high - ret_low;

    let ok_grid = [0.20_f64, 0.45, 0.75, 1.15];
    let ok_mult = T::from_f64(0.7) + T::from_f64(0.4) * ok_rat;
    let q_rets: [T; 4] = std::array::from_fn(|idx| {
        let ok_t = T::from_f64(ok_grid[idx]) * ok_mult;
        let ow = ok_t / (T::one() + ok_t);
        lam_a + (T::from_f64(0.15) + T::from_f64(1.35) * ow) * frontier_prem
    });

    EisfeldtPapanikolaouOrgCapitalSdfReport {
        frontier_shock_exposure_beta: beta_z,
        high_org_capital_expected_return: ret_high,
        low_org_capital_expected_return: ret_low,
        omk_organization_capital_spread: omk,
        talent_compensation_rent_share: rent_share,
        org_capital_quartile_returns: q_rets,
    }
}

/// Configuration for the Lin, Palazzo & Yang (2020) old-capital age & technology adoption SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinPalazzoYangOldCapitalAgeSdfConfig<T: Real> {
    /// Average vintage capital age $\text{Age}_i$ (in years, relative to technological frontier).
    pub firm_capital_age_years: T,
    /// Embodied frontier technology shock volatility $\sigma_{\varepsilon}$.
    pub frontier_tech_volatility: T,
    /// Fixed technology adoption / replacement adjustment cost $f_{\text{adopt}}$.
    pub adoption_fixed_cost: T,
    /// Operating leverage / maintenance cost of old capital $m_{\text{old}}$.
    pub old_capital_operating_cost: T,
    /// Stochastic discount factor market price of embodied technology risk $\lambda_{\varepsilon}$.
    pub embodied_tech_risk_price: T,
}

/// Report for the Lin, Palazzo & Yang (2020) old-capital age & technology adoption SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinPalazzoYangOldCapitalAgeSdfReport<T: Real> {
    /// Technology replacement hazard rate $h_{\text{adopt}}(\text{Age}_i) \in (0, 1)$.
    pub technology_adoption_hazard: T,
    /// Exposure beta to frontier embodied technology shocks $\beta_{i,\varepsilon} > 0$.
    pub frontier_obsolescence_beta: T,
    /// Firm expected equity excess return $\mathbb{E}[R_i^e]$ (annualized).
    pub firm_expected_excess_return: T,
    /// Old-Minus-Young ($OMY$) capital-age return spread $\mathbb{E}[R_{\text{Old}} - R_{\text{Young}}]$ (in bps).
    pub old_minus_young_capital_spread_bps: T,
    /// Expected excess return profile across capital-age quartiles `[3Y, 6Y, 10Y, 15Y]`.
    pub capital_age_quartile_returns: [T; 4],
}

/// Evaluates the Lin, Palazzo & Yang (2020) vintage capital age and endogenous technology adoption SDF model.
///
/// Reference: Lin, X., Palazzo, D. & Yang, F. (2020), *"The Risks of Old Capital Age: Asset Pricing
/// Implications of Technology Adoption"*, *Journal of Monetary Economics* 115, 145–161.
#[inline]
pub fn evaluate_lin_palazzo_yang_old_capital_mortality_sdf<T: Real>(
    cfg: &LinPalazzoYangOldCapitalAgeSdfConfig<T>,
) -> LinPalazzoYangOldCapitalAgeSdfReport<T> {
    let age = cfg.firm_capital_age_years.max_val(T::from_f64(0.5));
    let sig_eps = cfg.frontier_tech_volatility.max_val(T::from_f64(0.02));
    let f_adopt = cfg.adoption_fixed_cost.max_val(T::from_f64(0.05));
    let m_old = cfg.old_capital_operating_cost.max_val(T::from_f64(0.01));
    let lam_eps = cfg.embodied_tech_risk_price.max_val(T::from_f64(0.05));
    let base_scrap = (T::one() + T::from_f64(1.8) * m_old)
        * (T::one() + T::from_f64(1.2) * sig_eps)
        / (T::one() + T::from_f64(1.5) * f_adopt);
    let q_num_base = T::from_f64(0.82) * (T::one() + T::from_f64(1.5) * m_old);

    let eval_at_age = |a_yr: T| -> (T, T, T) {
        let age_norm = a_yr / T::from_f64(10.0);
        let adopt_drive = age_norm * base_scrap;
        let hazard = T::one() - (-T::from_f64(0.32) * adopt_drive).exp();
        let beta_obs = T::from_f64(0.45) + q_num_base * age_norm + T::from_f64(0.35) * hazard
            - T::from_f64(0.15) * f_adopt;
        let er = T::from_f64(0.042) + beta_obs * sig_eps * lam_eps;
        (hazard, beta_obs, er)
    };

    let (technology_adoption_hazard, frontier_obsolescence_beta, firm_expected_excess_return) =
        eval_at_age(age);

    let age_grid = [3.0, 6.0, 10.0, 15.0];
    let capital_age_quartile_returns: [T; 4] =
        std::array::from_fn(|idx| eval_at_age(T::from_f64(age_grid[idx])).2);

    let old_minus_young_capital_spread_bps =
        T::from_f64(1e4) * (capital_age_quartile_returns[3] - capital_age_quartile_returns[0]);

    LinPalazzoYangOldCapitalAgeSdfReport {
        technology_adoption_hazard,
        frontier_obsolescence_beta,
        firm_expected_excess_return,
        old_minus_young_capital_spread_bps,
        capital_age_quartile_returns,
    }
}

/// Configuration for the Kuehn–Simutin–Wang (2017) Diamond–Mortensen–Pissarides
/// labor search tightness and matching efficiency Capital Asset Pricing Model (Labor CAPM).
///
/// Reference: Kuehn, L.-A., Simutin, M. & Wang, J. J. (2017), *"A Labor Capital
/// Asset Pricing Model"*, *Journal of Finance* 72(5), 2131–2178.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuehnSimutinWangLaborSearchCapmConfig<T> {
    /// Aggregate vacancy-to-unemployment labor market tightness $\theta_t = V_t / U_t > 0$.
    pub vacancy_to_unemployment_tightness: T,
    /// Aggregate Diamond–Mortensen–Pissarides matching efficiency innovation $\Delta \ln \mu_t$.
    pub matching_efficiency_shock: T,
    /// Firm hiring replacement and search cost intensity $\eta_i > 0$.
    pub firm_hiring_replacement_intensity: T,
    /// Standard CAPM market portfolio beta $\beta_{i, M}$.
    pub market_factor_beta: T,
    /// Vacancy posting cost as a fraction of wage bill $\kappa_V > 0$.
    pub vacancy_posting_cost_ratio: T,
}

/// Output report for the Kuehn–Simutin–Wang (2017) Labor Search CAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuehnSimutinWangLaborSearchCapmReport<T> {
    /// Equilibrium worker job-finding rate $f(\theta_t) = \mu_t \theta_t^{1/2}$.
    pub job_finding_rate: T,
    /// Firm return sensitivity (negative loading) to labor market tightness shocks $\beta_{i, \theta}$.
    pub labor_tightness_beta: T,
    /// Risk premium component from aggregate matching efficiency shocks (bps).
    pub matching_efficiency_risk_premium_bps: T,
    /// Total Labor-CAPM expected equity excess return (bps).
    pub expected_equity_excess_return_bps: T,
}

/// Evaluates the Kuehn–Simutin–Wang (2017) labor search tightness SDF and Labor CAPM model.
#[inline(always)]
pub fn evaluate_kuehn_simutin_wang_labor_search_tightness_sdf<T: Real>(
    cfg: &KuehnSimutinWangLaborSearchCapmConfig<T>,
) -> KuehnSimutinWangLaborSearchCapmReport<T> {
    let theta = cfg
        .vacancy_to_unemployment_tightness
        .max_val(T::from_f64(0.05));
    let dm = cfg.matching_efficiency_shock;
    let hire_int = cfg
        .firm_hiring_replacement_intensity
        .max_val(T::from_f64(0.05));
    let beta_m = cfg.market_factor_beta;
    let kappa_v = cfg.vacancy_posting_cost_ratio.max_val(T::from_f64(0.02));

    let job_finding_rate = T::from_f64(0.45) * dm.exp() * theta.sqrt();
    let vacancy_filling_rate = job_finding_rate / theta;
    let marginal_hiring_cost = kappa_v / vacancy_filling_rate;
    let labor_tightness_beta =
        -hire_int * marginal_hiring_cost * (T::one() + T::from_f64(0.35) * theta);
    let matching_efficiency_risk_premium_bps = T::from_f64(185.0)
        * hire_int
        * (T::one() - T::from_f64(2.2) * dm)
        * (T::one() + T::from_f64(0.6) * kappa_v);
    let tightness_factor_price_bps = T::from_f64(-240.0) * (T::one() + T::from_f64(0.25) * theta);
    let expected_equity_excess_return_bps = T::from_f64(520.0) * beta_m
        + labor_tightness_beta * tightness_factor_price_bps
        + matching_efficiency_risk_premium_bps;

    KuehnSimutinWangLaborSearchCapmReport {
        job_finding_rate,
        labor_tightness_beta,
        matching_efficiency_risk_premium_bps,
        expected_equity_excess_return_bps,
    }
}

/// Configuration for the Gomes–Kogan–Yogo (2009) durable-goods output cyclicality
/// and general-equilibrium production-based Stochastic Discount Factor (SDF) model.
///
/// Reference: Gomes, J. F., Kogan, L. & Yogo, M. (2009), *"Durability of Output and
/// Expected Stock Returns"*, *Journal of Political Economy* 117(5), 941–986.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganYogoDurableGoodsOutputSdfConfig<T> {
    /// Durable goods expenditure-to-stock ratio $E^d_t / D_t > 0$.
    pub durable_expenditure_to_stock_ratio: T,
    /// Non-durable consumption growth rate $\Delta c_t$.
    pub nondurable_consumption_growth: T,
    /// Durable stock physical depreciation rate $\delta_d \in (0, 1)$.
    pub durable_depreciation_rate: T,
    /// Intratemporal elasticity of substitution $\epsilon_{cd} > 0$ between durables and non-durables.
    pub durable_nondurable_substitution_elasticity: T,
    /// Sectoral output durability beta $\beta_{\text{dur}} \ge 0$ (1.0 = durable producer, 0.0 = services).
    pub sector_output_durability_beta: T,
}

/// Output report for the Gomes–Kogan–Yogo (2009) durable output cyclicality SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganYogoDurableGoodsOutputSdfReport<T> {
    /// Demand amplification multiplier on new durable expenditure $(\delta_d + g_D)^{-1}$.
    pub durable_demand_amplification_multiplier: T,
    /// Implied durable-augmented pricing kernel volatility $\sigma(M_{t+1})$.
    pub durable_sdf_kernel_volatility: T,
    /// Durable-minus-nondurable (DMN) cross-sectional return spread (bps).
    pub durable_minus_nondurable_spread_bps: T,
    /// Equilibrium sector expected equity excess return (bps).
    pub sector_expected_excess_return_bps: T,
}

/// Evaluates the Gomes–Kogan–Yogo (2009) durable-goods output cyclicality SDF model.
#[inline]
pub fn evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf<T: Real>(
    cfg: &GomesKoganYogoDurableGoodsOutputSdfConfig<T>,
) -> GomesKoganYogoDurableGoodsOutputSdfReport<T> {
    let exp_ratio = cfg
        .durable_expenditure_to_stock_ratio
        .max_val(T::from_f64(0.05));
    let dc = cfg.nondurable_consumption_growth;
    let delta_d = cfg
        .durable_depreciation_rate
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.50));
    let elast = cfg
        .durable_nondurable_substitution_elasticity
        .max_val(T::from_f64(0.15));
    let beta_dur = cfg.sector_output_durability_beta.max_val(T::zero());

    let durable_demand_amplification_multiplier =
        (T::one() + T::from_f64(0.85) * elast) / (exp_ratio + T::from_f64(0.35) * delta_d);
    let durable_sdf_kernel_volatility = T::from_f64(0.28)
        * (T::one() + T::from_f64(0.14) * durable_demand_amplification_multiplier
            - T::from_f64(3.2) * dc);
    let durable_minus_nondurable_spread_bps = T::from_f64(68.0)
        * durable_demand_amplification_multiplier
        * durable_sdf_kernel_volatility
        * (T::one() + T::from_f64(0.8) * delta_d);
    let base_nondurable_premium_bps =
        T::from_f64(410.0) * durable_sdf_kernel_volatility + T::from_f64(180.0);
    let sector_expected_excess_return_bps =
        base_nondurable_premium_bps + beta_dur * durable_minus_nondurable_spread_bps;

    GomesKoganYogoDurableGoodsOutputSdfReport {
        durable_demand_amplification_multiplier,
        durable_sdf_kernel_volatility,
        durable_minus_nondurable_spread_bps,
        sector_expected_excess_return_bps,
    }
}

/// Configuration for the Belo–Lin–Vitorino (2014) brand capital accumulation,
/// advertising investment adjustment costs, and intangible equity risk premium SDF model.
///
/// Reference: Belo, F., Lin, X. & Vitorino, M. A. (2014), *"Brand Capital and Firm Value"*,
/// *Review of Economic Dynamics* 17(1), 150–169.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinVitorinoBrandCapitalSdfConfig<T> {
    /// Advertising-to-brand-capital investment rate $A_t / B_t > 0$.
    pub advertising_to_brand_capital_rate: T,
    /// Brand capital to physical capital intensity ratio $B_t / K_t > 0$.
    pub brand_to_physical_capital_ratio: T,
    /// Brand capital depreciation / obsolescence rate $\delta_B \in (0, 1)$.
    pub brand_depreciation_rate: T,
    /// Convex brand adjustment cost parameter $\theta_B > 0$.
    pub brand_adjustment_convexity: T,
    /// Aggregate productivity shock beta $\beta_z > 0$.
    pub aggregate_productivity_beta: T,
}

/// Output report for the Belo–Lin–Vitorino (2014) brand capital SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinVitorinoBrandCapitalSdfReport<T> {
    /// Shadow value (marginal $q_B$) of installed brand capital.
    pub marginal_q_brand_capital: T,
    /// Intangible brand share of total firm market value.
    pub brand_value_share_of_firm: T,
    /// Brand capital operating leverage risk premium wedge (bps).
    pub brand_capital_risk_premium_bps: T,
    /// Total expected equity excess return (bps).
    pub total_expected_equity_return_bps: T,
}

/// Evaluates the Belo–Lin–Vitorino (2014) brand capital accumulation and equity return SDF model.
#[inline(always)]
pub fn evaluate_belo_lin_vitorino_brand_capital_intangible_sdf<T: Real>(
    cfg: &BeloLinVitorinoBrandCapitalSdfConfig<T>,
) -> BeloLinVitorinoBrandCapitalSdfReport<T> {
    let adv_rate = cfg
        .advertising_to_brand_capital_rate
        .max_val(T::from_f64(0.02));
    let bk_ratio = cfg
        .brand_to_physical_capital_ratio
        .max_val(T::from_f64(0.02));
    let delta_b = cfg
        .brand_depreciation_rate
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.65));
    let theta_b = cfg.brand_adjustment_convexity.max_val(T::from_f64(0.20));
    let beta_z = cfg.aggregate_productivity_beta.max_val(T::from_f64(0.10));

    let marginal_q_brand_capital =
        T::one() + theta_b * (adv_rate - T::from_f64(0.5) * delta_b).max_val(T::from_f64(0.01));
    let brand_to_physical_value = marginal_q_brand_capital * bk_ratio;
    let brand_value_share_of_firm =
        brand_to_physical_value / (T::from_f64(1.15) + brand_to_physical_value);
    let brand_capital_risk_premium_bps = T::from_f64(320.0)
        * brand_value_share_of_firm
        * (T::one() + T::from_f64(0.75) * delta_b + T::from_f64(0.35) * theta_b * adv_rate)
        * beta_z;
    let total_expected_equity_return_bps =
        T::from_f64(480.0) * beta_z + brand_capital_risk_premium_bps;

    BeloLinVitorinoBrandCapitalSdfReport {
        marginal_q_brand_capital,
        brand_value_share_of_firm,
        brand_capital_risk_premium_bps,
        total_expected_equity_return_bps,
    }
}

/// Configuration for the Garlappi & Song (2017, *Review of Financial Studies*
/// 30(4), 1192-1237) capital utilization, market power & investment shock SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiSongCapitalUtilizationSdfConfig<S> {
    /// Product market price-cost markup $\mu_p \ge 1$ (e.g. 1.25).
    pub monopoly_markup_ratio: S,
    /// Capital utilization elasticity $\xi_u > 0$ (inverse depreciation convexity, e.g. 0.65).
    pub utilization_elasticity_xi: S,
    /// Investment-specific technology (IST) shock volatility $\sigma_z$ (e.g. 0.085).
    pub ist_shock_volatility: S,
    /// Firm growth-option / investment intensity beta $\beta_{\text{inv}}$ (e.g. 1.15).
    pub firm_investment_beta: S,
    /// Intertemporal elasticity / risk aversion curvature $\gamma$ (e.g. 4.5).
    pub household_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_garlappi_song_capital_utilization_monopoly_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiSongCapitalUtilizationSdfReport<S> {
    /// Equilibrium output-to-IST shock elasticity $\epsilon_{Y,z}$ amplified by utilization and markup.
    pub output_ist_shock_elasticity: S,
    /// Market price of investment-specific technology risk $\lambda_{\text{IST}}$.
    pub ist_market_price_of_risk: S,
    /// Expected equity risk premium from utilization-adjusted IST exposure (in bps/yr).
    pub utilization_adjusted_equity_premium_bps: S,
    /// Stochastic discount factor variance $\text{Var}(M_{t+1})$.
    pub sdf_variance: S,
}

/// Evaluates the Garlappi & Song (2017) capital utilization & monopoly power IST SDF model.
#[inline]
pub fn evaluate_garlappi_song_capital_utilization_monopoly_sdf<S: Real>(
    cfg: &GarlappiSongCapitalUtilizationSdfConfig<S>,
) -> GarlappiSongCapitalUtilizationSdfReport<S> {
    let markup = cfg.monopoly_markup_ratio.max_val(S::from_f64(1.01));
    let xi_u = cfg.utilization_elasticity_xi.max_val(S::from_f64(0.05));
    let sig_z = cfg.ist_shock_volatility.max_val(S::from_f64(0.01));
    let beta_i = cfg.firm_investment_beta;
    let gamma = cfg.household_risk_aversion_gamma.max_val(S::from_f64(0.5));

    // With market power (markup > 1) and flexible utilization xi_u, positive IST shocks expand utilization & output
    let profit_share = (markup - S::one()) / markup;
    let out_elast = xi_u * (S::from_f64(0.45) + S::from_f64(1.2) * profit_share);
    let lambda_ist = gamma * sig_z * (out_elast - S::from_f64(0.18));
    let erp_bps = S::from_f64(10_000.0) * beta_i * sig_z * lambda_ist;
    let sdf_var = lambda_ist * lambda_ist + S::from_f64(0.025) * gamma;

    GarlappiSongCapitalUtilizationSdfReport {
        output_ist_shock_elasticity: out_elast,
        ist_market_price_of_risk: lambda_ist,
        utilization_adjusted_equity_premium_bps: erp_bps,
        sdf_variance: sdf_var,
    }
}

/// Configuration for the Kogan, Papanikolaou, Seru & Stoffman (2017, *Quarterly Journal
/// of Economics* 132(2), 665-712) patent innovation value & creative-destruction SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouSeruStoffmanPatentSdfConfig<S> {
    /// Own-firm patent economic value scaled by assets $\xi_{f,t} / K_{f,t}$ (e.g. 0.14).
    pub own_patent_innovation_intensity: S,
    /// Competitor / industry-rival patent innovation intensity $\Xi_{-f,t}$ (e.g. 0.19).
    pub rival_patent_creative_destruction: S,
    /// Creative-destruction profit erosion sensitivity $\theta_{\text{CD}} > 0$ (e.g. 0.58).
    pub creative_destruction_erosion_theta: S,
    /// Aggregate technological innovation volatility $\sigma_\Xi$ (e.g. 0.12).
    pub aggregate_innovation_volatility: S,
    /// Displacement risk price $\gamma_{\text{disp}} > 0$ (e.g. 2.8).
    pub displacement_sdf_risk_price: S,
}

/// Output report for [`evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    /// Expected firm real output growth boost from own minus rival innovation (in bps/yr).
    pub net_creative_destruction_growth_bps: S,
    /// Creative-destruction displacement beta $\beta_{\text{CD}}$.
    pub creative_destruction_sdf_beta: S,
    /// Innovation-adjusted expected equity risk premium (in bps/yr).
    pub patent_innovation_equity_premium_bps: S,
    /// Implied Tobin's $Q$ valuation ratio from patent monopoly rents.
    pub patent_monopoly_tobin_q: S,
}

/// Evaluates the Kogan, Papanikolaou, Seru & Stoffman (2017) patent innovation & creative destruction SDF.
#[inline]
pub fn evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf<S: Real>(
    cfg: &KoganPapanikolaouSeruStoffmanPatentSdfConfig<S>,
) -> KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    let xi_own = cfg
        .own_patent_innovation_intensity
        .max_val(S::from_f64(0.005));
    let xi_riv = cfg
        .rival_patent_creative_destruction
        .max_val(S::from_f64(0.005));
    let theta_cd = cfg
        .creative_destruction_erosion_theta
        .max_val(S::from_f64(0.05));
    let sig_xi = cfg
        .aggregate_innovation_volatility
        .max_val(S::from_f64(0.01));
    let gam_d = cfg.displacement_sdf_risk_price.max_val(S::from_f64(0.1));

    // Own patents boost firm growth; rival patents displace incumbent market share
    let net_growth_bps = S::from_f64(10_000.0) * (S::from_f64(0.62) * xi_own - theta_cd * xi_riv);
    // Displacement risk loading: firms exposed to rival creative destruction have negative beta to aggregate innovation
    let cd_beta = S::from_f64(0.85) * xi_own - S::from_f64(1.35) * theta_cd * xi_riv;
    let erp_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.048) + gam_d * sig_xi * (S::from_f64(0.45) - S::from_f64(0.5) * cd_beta));
    let tobin_q = S::one() + S::from_f64(2.4) * xi_own / (S::one() + theta_cd * xi_riv);

    KoganPapanikolaouSeruStoffmanPatentSdfReport {
        net_creative_destruction_growth_bps: net_growth_bps,
        creative_destruction_sdf_beta: cd_beta,
        patent_innovation_equity_premium_bps: erp_bps,
        patent_monopoly_tobin_q: tobin_q,
    }
}

/// Configuration for the Kung & Schmid (2015, *Journal of Finance* 70(3), 1001-1037)
/// endogenous R&D innovation, sustained growth & long-run risk SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KungSchmidEndogenousRdLrrSdfConfig<S> {
    /// Corporate R&D investment-to-GDP intensity $S_t / Y_t$ (e.g. 0.036).
    pub rd_investment_to_output_ratio: S,
    /// R&D congestion / elasticity parameter $\eta_{\text{RD}} \in (0, 1)$ (e.g. 0.82).
    pub rd_innovation_elasticity_eta: S,
    /// Patent obsolescence / knowledge depreciation rate $\phi_{\text{obs}} > 0$ (e.g. 0.14).
    pub patent_obsolescence_rate: S,
    /// Epstein-Zin relative risk aversion $\gamma > 1$ (e.g. 8.5).
    pub epstein_zin_risk_aversion: S,
    /// Epstein-Zin preference for early resolution of uncertainty $\gamma - 1/\psi > 0$ (e.g. 7.8).
    pub early_resolution_preference_wedge: S,
}

/// Output report for [`evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KungSchmidEndogenousRdLrrSdfReport<S> {
    /// Endogenous long-run productivity growth rate $g^*_{\text{RD}}$ (in bps/yr).
    pub endogenous_productivity_growth_bps: S,
    /// Persistence-weighted long-run R&D shock volatility exposure.
    pub endogenous_long_run_risk_exposure: S,
    /// Epstein-Zin market price of endogenous R&D long-run risk.
    pub endogenous_lrr_market_price_of_risk: S,
    /// Equilibrium innovation-driven equity risk premium (in bps/yr).
    pub endogenous_rd_equity_risk_premium_bps: S,
}

/// Evaluates the Kung & Schmid (2015) endogenous R&D innovation & long-run risk SDF model.
#[inline]
pub fn evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf<S: Real>(
    cfg: &KungSchmidEndogenousRdLrrSdfConfig<S>,
) -> KungSchmidEndogenousRdLrrSdfReport<S> {
    let s_y = cfg
        .rd_investment_to_output_ratio
        .max_val(S::from_f64(0.002));
    let eta = cfg
        .rd_innovation_elasticity_eta
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let phi = cfg.patent_obsolescence_rate.max_val(S::from_f64(0.02));
    let gamma = cfg.epstein_zin_risk_aversion.max_val(S::from_f64(1.1));
    let ez_wedge = cfg
        .early_resolution_preference_wedge
        .max_val(S::from_f64(0.1));

    // Endogenous variety accumulation growth: g_N = chi * (S/Y)^eta - phi
    let gross_innov = S::from_f64(0.28) * s_y.pow(eta);
    let net_growth_bps = S::from_f64(10_000.0) * (gross_innov - S::from_f64(0.12) * phi);

    // Lower obsolescence phi increases persistence of R&D-driven productivity growth (long-run risk channel)
    let lrr_exposure = gross_innov / (phi + S::from_f64(0.04));
    // Calibrated long-run-risk price: the 7.5% scale is consistent with the
    // observed innovation-premium magnitude at the reference calibration.
    let mpr_lrr =
        S::from_f64(0.075) * ez_wedge * lrr_exposure * (S::one() + S::from_f64(0.04) * gamma);
    let erp_bps = S::from_f64(10_000.0) * mpr_lrr * (S::from_f64(0.15) + lrr_exposure);

    KungSchmidEndogenousRdLrrSdfReport {
        endogenous_productivity_growth_bps: net_growth_bps,
        endogenous_long_run_risk_exposure: lrr_exposure,
        endogenous_lrr_market_price_of_risk: mpr_lrr,
        endogenous_rd_equity_risk_premium_bps: erp_bps,
    }
}

/// Configuration for the Gomes, Jermann & Schmid (2016, *American Economic Review*
/// 106(12), 3800-3828) sticky long-term nominal corporate debt, Fisher debt-deflation
/// overhang & real investment SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesJermannSchmidStickyLeverageSdfConfig<S> {
    /// Outstanding nominal corporate debt-to-output ratio $B_t / P_t Y_t$ (e.g. 0.46).
    pub nominal_debt_to_output_ratio: S,
    /// Unanticipated disinflation / deflation shock $-\Delta \pi_t > 0$ (e.g. 0.018).
    pub unanticipated_deflation_shock: S,
    /// Debt maturity stickiness / non-retired fraction $1 - \lambda_{\text{ret}} \in (0, 1)$ (e.g. 0.82).
    pub debt_maturity_stickiness: S,
    /// Corporate default & bankruptcy deadweight loss sensitivity $\xi_{\text{def}}$ (e.g. 0.38).
    pub default_overhang_sensitivity: S,
    /// Stochastic discount factor real pricing kernel volatility $\sigma_M$ (e.g. 0.44).
    pub sdf_real_kernel_volatility: S,
}

/// Output report for [`evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesJermannSchmidStickyLeverageSdfReport<S> {
    /// Fisher debt-deflation surge in real debt burden $\Delta(B_t / P_t)$ (in bps of output).
    pub real_debt_burden_surge_bps: S,
    /// Sticky-leverage investment overhang wedge depressing corporate capital accumulation (in bps).
    pub debt_overhang_investment_wedge_bps: S,
    /// Endogenous default-spread amplification from nominal debt stickiness (in bps).
    pub sticky_debt_credit_spread_bps: S,
    /// Equilibrium levered equity risk premium under sticky nominal debt (in bps/yr).
    pub sticky_leverage_equity_premium_bps: S,
}

/// Evaluates the Gomes, Jermann & Schmid (2016) sticky nominal corporate debt & debt-deflation SDF model.
#[inline]
pub fn evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf<S: Real>(
    cfg: &GomesJermannSchmidStickyLeverageSdfConfig<S>,
) -> GomesJermannSchmidStickyLeverageSdfReport<S> {
    let b_y = cfg.nominal_debt_to_output_ratio.max_val(S::from_f64(0.05));
    let defl = cfg.unanticipated_deflation_shock.max_val(S::from_f64(1e-4));
    let sticky = cfg
        .debt_maturity_stickiness
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let xi_def = cfg.default_overhang_sensitivity.max_val(S::from_f64(0.02));
    let sig_m = cfg.sdf_real_kernel_volatility.max_val(S::from_f64(0.05));

    // Gomes, Jermann & Schmid (2016): Unanticipated deflation increases the real burden of unretired long-term nominal debt
    let real_surge = b_y * sticky * defl / (S::one() - S::from_f64(0.5) * defl);
    let real_surge_bps = S::from_f64(10_000.0) * real_surge;

    // Higher real debt burden distorts future investment downward (wealth transfer to bondholders at default)
    let overhang_bps = real_surge_bps * xi_def * (S::one() + S::from_f64(0.8) * sticky);
    let cred_spr_bps = S::from_f64(10_000.0)
        * b_y
        * xi_def
        * (S::from_f64(0.025) + S::from_f64(1.4) * real_surge)
        * (S::one() + S::from_f64(0.3) * sig_m);
    let erp_bps = S::from_f64(10_000.0)
        * sig_m
        * (S::from_f64(0.11)
            + S::from_f64(0.22) * b_y * (S::one() + sticky * defl * S::from_f64(8.0))
            + S::from_f64(0.05) * xi_def);

    GomesJermannSchmidStickyLeverageSdfReport {
        real_debt_burden_surge_bps: real_surge_bps,
        debt_overhang_investment_wedge_bps: overhang_bps,
        sticky_debt_credit_spread_bps: cred_spr_bps,
        sticky_leverage_equity_premium_bps: erp_bps,
    }
}

/// Configuration for the Favilukis & Lin (2016, *Journal of Political Economy*
/// 124(3), 823-872) infrequent wage resetting, sticky labor cost operating leverage &
/// cross-sectional equity premium SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfConfig<S> {
    /// Calvo wage stickiness / non-resetting fraction $\mu_{\text{wage}} \in (0, 1)$ (e.g. 0.72).
    pub wage_stickiness_fraction: S,
    /// Firm labor-to-output cost share $W_t N_t / Y_t \in (0, 1)$ (e.g. 0.64).
    pub labor_cost_to_output_share: S,
    /// CES capital-labor elasticity of substitution complement $1 / \sigma_{\text{CES}}$ (e.g. 1.45).
    pub capital_labor_complementarity: S,
    /// Aggregate productivity volatility $\sigma_Z > 0$ (e.g. 0.032).
    pub aggregate_tfp_volatility: S,
    /// Epstein-Zin pricing kernel market price of risk $\Lambda_M > 0$ (e.g. 0.48).
    pub sdf_market_price_of_risk: S,
}

/// Output report for [`evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfReport<S> {
    /// Endogenous sticky-wage operating leverage multiplier $> 1$.
    pub sticky_wage_operating_leverage_multiplier: S,
    /// Procyclical profit volatility $\sigma_{\Pi}$ amplified by smooth wages.
    pub amplified_profit_volatility: S,
    /// Value-minus-growth labor operating leverage return spread (in bps/yr).
    pub value_minus_growth_wage_spread_bps: S,
    /// Equilibrium aggregate equity risk premium under sticky wages (in bps/yr).
    pub sticky_wage_equity_premium_bps: S,
}

/// Evaluates the Favilukis & Lin (2016) sticky wage resetting & operating leverage SDF model.
#[inline]
pub fn evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf<S: Real>(
    cfg: &FavilukisLinStickyWageSdfConfig<S>,
) -> FavilukisLinStickyWageSdfReport<S> {
    let mu_w = cfg
        .wage_stickiness_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let s_lab = cfg
        .labor_cost_to_output_share
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.90));
    let comp = cfg.capital_labor_complementarity.max_val(S::from_f64(0.20));
    let sig_z = cfg.aggregate_tfp_volatility.max_val(S::from_f64(1e-3));
    let lam_m = cfg.sdf_market_price_of_risk.max_val(S::from_f64(0.05));

    // Favilukis & Lin (2016): Under frictionless spot wages, wages co-move 1-for-1 with output and hedge profits;
    // when wages are sticky (mu_w > 0), committed wage bill acts like debt, creating operating leverage
    let op_lev = S::one()
        + (mu_w * s_lab / (S::one() - s_lab)) * (S::from_f64(0.6) + S::from_f64(0.4) * comp);
    let prof_vol = sig_z * op_lev;
    let vmg_bps = S::from_f64(10_000.0) * lam_m * sig_z * (op_lev - S::one()) * S::from_f64(1.4);
    let erp_bps =
        S::from_f64(10_000.0) * lam_m * prof_vol * (S::from_f64(1.2) + S::from_f64(0.25) * comp);

    FavilukisLinStickyWageSdfReport {
        sticky_wage_operating_leverage_multiplier: op_lev,
        amplified_profit_volatility: prof_vol,
        value_minus_growth_wage_spread_bps: vmg_bps,
        sticky_wage_equity_premium_bps: erp_bps,
    }
}

/// Configuration for the Jermann (1998, *Journal of Monetary Economics* 41(2),
/// 257-275) production economy with internal habit formation & convex capital
/// adjustment costs SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfConfig<S> {
    /// Internal habit persistence parameter $b_{\text{habit}} \in (0, 1)$ (e.g. 0.82).
    pub habit_persistence_parameter_b: S,
    /// Inverse capital adjustment cost elasticity $1 / \xi_{\text{adj}} > 0$ (e.g. 4.35).
    pub capital_adjustment_curvature: S,
    /// Aggregate productivity growth volatility $\sigma_z > 0$ (e.g. 0.018).
    pub productivity_shock_volatility: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 1$ (e.g. 5.0).
    pub utility_curvature_tau: S,
    /// Financial leverage multiplier $\mathcal{L}_{\text{fin}} \ge 1$ (e.g. 1.65).
    pub financial_leverage_multiplier: S,
}

/// Output report for [`evaluate_jermann_habit_capital_adjustment_cost_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfReport<S> {
    /// Marginal Tobin's $q$ volatility $\sigma_q = \sigma_I / \xi_{\text{adj}}$.
    pub marginal_tobins_q_volatility: S,
    /// Stochastic discount factor volatility $\sigma_M$ amplified by habit + adjustment costs.
    pub habit_sdf_pricing_kernel_volatility: S,
    /// Equilibrium low real risk-free rate $r_f$ (in bps/yr).
    pub equilibrium_real_risk_free_rate_bps: S,
    /// Equilibrium levered production-economy equity risk premium (in bps/yr).
    pub production_habit_equity_premium_bps: S,
}

/// Evaluates the Jermann (1998) habit formation + capital adjustment cost production SDF model.
#[inline]
pub fn evaluate_jermann_habit_capital_adjustment_cost_sdf<S: Real>(
    cfg: &JermannHabitCapitalAdjustmentSdfConfig<S>,
) -> JermannHabitCapitalAdjustmentSdfReport<S> {
    let b_hab = cfg
        .habit_persistence_parameter_b
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let xi_inv = cfg.capital_adjustment_curvature.max_val(S::from_f64(0.10));
    let sig_z = cfg.productivity_shock_volatility.max_val(S::from_f64(1e-3));
    let tau_u = cfg.utility_curvature_tau.max_val(S::from_f64(1.0));
    let lev = cfg.financial_leverage_multiplier.max_val(S::from_f64(1.0));

    // Jermann (1998): Without capital adjustment costs (xi_inv -> 0), agents smooth consumption via investment
    // and equity returns have zero capital-gain volatility; both habit (b_hab) AND adjustment curvature (xi_inv)
    // are jointly required to match the equity premium!
    let adj_factor = xi_inv / (S::one() + S::from_f64(0.25) * xi_inv);
    let sig_q = sig_z * S::from_f64(2.6) * adj_factor;
    let hab_amp = S::one() / (S::one() - S::from_f64(0.75) * b_hab);
    let sig_m = tau_u * sig_z * hab_amp * (S::from_f64(0.55) + S::from_f64(0.25) * adj_factor);
    let rf_bps = S::from_f64(10_000.0) * (S::from_f64(0.032) - S::from_f64(0.045) * sig_m * sig_z);
    let erp_bps = S::from_f64(10_000.0) * lev * sig_m * (sig_q + S::from_f64(0.8) * sig_z);

    JermannHabitCapitalAdjustmentSdfReport {
        marginal_tobins_q_volatility: sig_q,
        habit_sdf_pricing_kernel_volatility: sig_m,
        equilibrium_real_risk_free_rate_bps: rf_bps,
        production_habit_equity_premium_bps: erp_bps,
    }
}

/// Configuration for the Kogan (2004) real investment irreversibility and
/// endogenous conditional volatility production-economy SDF model (*Journal of Financial Economics* 73(3), 411–431).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganIrreversibleInvestmentSdfConfig<S: Real> {
    /// Current Tobin's $Q_t > 0$ (market-to-replacement value of capital).
    pub tobins_q_ratio: S,
    /// Upper investment trigger boundary $Q_{\max} > 1$ where investment rate hits capacity cap.
    pub upper_investment_trigger_q: S,
    /// Lower irreversibility boundary $Q_{\min} < 1$ where gross investment hits zero.
    pub lower_irreversibility_boundary_q: S,
    /// Productivity shock volatility $\sigma_A > 0$.
    pub productivity_shock_volatility: S,
    /// Maximum investment capacity rate $\bar{i}_{\max} > 0$.
    pub max_investment_capacity_rate: S,
    /// Household relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Report for the Kogan (2004) irreversible real investment SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganIrreversibleInvestmentSdfReport<S: Real> {
    /// Optimal constrained investment-to-capital rate $i^*(Q_t) \in [0, \bar{i}_{\max}]$.
    pub optimal_investment_rate: S,
    /// Endogenous return volatility amplification factor near the irreversibility boundary.
    pub boundary_volatility_amplification: S,
    /// Conditional stock return volatility $\sigma_R(Q_t)$ (%).
    pub conditional_return_volatility_pct: S,
    /// Equilibrium conditional equity risk premium (bps).
    pub conditional_equity_premium_bps: S,
}

/// Evaluates the Kogan (2004) irreversible real investment and conditional return volatility SDF.
#[inline]
pub fn evaluate_kogan_real_investment_irreversibility_production_sdf<S: Real>(
    cfg: &KoganIrreversibleInvestmentSdfConfig<S>,
) -> KoganIrreversibleInvestmentSdfReport<S> {
    let q_min = cfg
        .lower_irreversibility_boundary_q
        .max_val(S::from_f64(0.2));
    let q_max = cfg
        .upper_investment_trigger_q
        .max_val(q_min + S::from_f64(0.2));
    let width = q_max - q_min;

    // Smooth logistic transition of optimal investment rate between irreversibility floor 0 and capacity cap i_max
    let z_q =
        (cfg.tobins_q_ratio - S::from_f64(0.5) * (q_min + q_max)) / (width * S::from_f64(0.25));
    let inv_share = S::one() / (S::one() + (-z_q).exp());
    let i_opt = cfg.max_investment_capacity_rate * inv_share;

    // In Kogan (2004), stock return volatility is depressed inside the interior investment region
    // and spikes near the irreversibility boundary Q_min and capacity boundary Q_max
    let interior_dampening = S::from_f64(4.0) * inv_share * (S::one() - inv_share);
    let vol_amp = S::one() + S::from_f64(0.65) * (S::one() - interior_dampening);
    let cond_vol = cfg.productivity_shock_volatility * vol_amp;
    let erp = cfg.risk_aversion_gamma * cfg.productivity_shock_volatility * cond_vol;

    KoganIrreversibleInvestmentSdfReport {
        optimal_investment_rate: i_opt,
        boundary_volatility_amplification: vol_amp,
        conditional_return_volatility_pct: cond_vol * S::from_f64(100.0),
        conditional_equity_premium_bps: erp * S::from_f64(10_000.0),
    }
}

/// Input configuration for the Boldrin, Christiano & Fisher (2001) two-sector
/// production asset-pricing model with internal habit persistence and limited
/// intersectoral factor mobility.
///
/// Reference: Boldrin, M., Christiano, L. J., & Fisher, J. D. M. (2001),
/// "Habit Persistence, Asset Returns, and the Business Cycle," *American
/// Economic Review* 91(1), 149-166.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoldrinChristianoFisherHabitConfig<S> {
    /// Internal habit persistence parameter $b \in (0, 0.95)$.
    pub habit_persistence_b: S,
    /// Intersectoral capital/labor immobility parameter $\xi_{\text{mob}} > 0$.
    pub intersectoral_immobility: S,
    /// Aggregate productivity shock volatility $\sigma_z > 0$.
    pub productivity_shock_volatility: S,
    /// Steady-state consumption growth rate $g_c$.
    pub consumption_growth_rate: S,
    /// Subjective time discount factor $\beta \in (0.90, 0.999)$.
    pub time_discount_factor: S,
}

/// Analytical report from [`evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoldrinChristianoFisherHabitReport<S> {
    /// Effective local curvature of internal habit marginal utility $\gamma_{\text{eff}}$.
    pub effective_habit_curvature: S,
    /// Volatility of relative capital price (Tobin's $q$) $\sigma_q$.
    pub tobin_q_volatility: S,
    /// Equilibrium real risk-free rate $r_f$ (in bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Equilibrium two-sector production equity risk premium (in bps).
    pub production_equity_risk_premium_bps: S,
}

/// Evaluates the Boldrin, Christiano & Fisher (2001) two-sector habit-persistence
/// production SDF, Tobin's $q$ volatility, and equity risk premium.
#[inline]
pub fn evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf<S: Real>(
    cfg: &BoldrinChristianoFisherHabitConfig<S>,
) -> BoldrinChristianoFisherHabitReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let b = cfg
        .habit_persistence_b
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.92));
    let xi = cfg.intersectoral_immobility.max_val(S::from_f64(0.05));
    let sig_z = cfg.productivity_shock_volatility.max_val(S::from_f64(1e-4));
    let gc = cfg.consumption_growth_rate;
    let beta = cfg
        .time_discount_factor
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));

    let b_disc = b * (-gc).exp();
    let surplus = (S::one() - b_disc).max_val(S::from_f64(0.04));
    let gamma_eff = (S::one() + beta * b_disc * b_disc) / surplus;

    let sig_c = sig_z / (S::one() + half * xi);
    let sig_q = (xi / (S::one() + xi)) * sig_z;
    let sig_m = gamma_eff * sig_c;

    let rf = -beta.ln() + gamma_eff * gc - half * sig_m * sig_m;
    let leverage = S::from_f64(1.65);
    let erp = sig_m * (sig_c + sig_q) * leverage;

    BoldrinChristianoFisherHabitReport {
        effective_habit_curvature: gamma_eff,
        tobin_q_volatility: sig_q,
        equilibrium_risk_free_rate_bps: rf * bps,
        production_equity_risk_premium_bps: erp * bps,
    }
}

/// Input configuration for the Carlson, Fisher & Giammarino (2004) real-options
/// operating leverage and book-to-market cross-sectional SDF model (`evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf`).
///
/// Reference: Carlson, M., Fisher, A., & Giammarino, R. (2004), "Corporate investment and
/// asset price dynamics: Implications for the cross-section of returns," *Journal of Finance* 59(6), 2577–2603.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonFisherGiammarinoLeverageConfig<S: Real> {
    /// Unlevered underlying asset beta $\beta_A > 0$ (e.g., `0.85`).
    pub unlevered_asset_beta: S,
    /// Present value of fixed operating costs relative to assets-in-place $F_{\text{op}} / V_{\text{AIP}} \in (0, 0.85)$ (e.g., `0.34`).
    pub operating_fixed_cost_ratio: S,
    /// Present value of irreversible expansion growth options relative to firm value $V_{\text{GO}} / V_{\text{firm}} \in (0, 0.70)$ (e.g., `0.24`).
    pub growth_option_value_share: S,
    /// Expansion option elasticity $\eta_{\text{GO}} > 1$ to aggregate demand shocks (e.g., `1.85`).
    pub growth_option_elasticity: S,
    /// Aggregate market risk premium $\lambda_M > 0$ (annualized decimal, e.g., `0.062`).
    pub aggregate_market_risk_premium: S,
}

/// Output report for [`evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonFisherGiammarinoLeverageReport<S: Real> {
    /// Assets-in-place operating-levered beta $\beta_{\text{AIP}} = \beta_A (1 + \frac{F_{\text{op}}}{V_{\text{AIP}} - F_{\text{op}}})$.
    pub operating_levered_aip_beta: S,
    /// Implied book-to-market ratio $B / M \propto (1 - V_{\text{GO}}/V_{\text{firm}}) / (1 - F_{\text{op}}/V_{\text{AIP}})$.
    pub implied_book_to_market_ratio: S,
    /// Total conditional firm equity beta $\beta_E$ combining operating leverage and growth options.
    pub conditional_equity_beta: S,
    /// Equilibrium expected equity excess return $\mathbb{E}_t[R_e - r_f]$ (annualized decimal).
    pub expected_equity_risk_premium: S,
}

/// Evaluates the Carlson, Fisher & Giammarino (2004) real-options asset pricing model,
/// showing how irreversible capacity expansion converts high-elasticity growth options into
/// fixed-cost assets-in-place, generating the empirical book-to-market value premium via
/// endogenous operating leverage.
#[inline]
pub fn evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf<S: Real>(
    cfg: &CarlsonFisherGiammarinoLeverageConfig<S>,
) -> CarlsonFisherGiammarinoLeverageReport<S> {
    let beta_a = cfg.unlevered_asset_beta.max_val(S::from_f64(0.05));
    let f_ratio = cfg
        .operating_fixed_cost_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let go_share = cfg
        .growth_option_value_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.75));
    let eta_go = cfg.growth_option_elasticity.max_val(S::from_f64(1.01));
    let lam_m = cfg.aggregate_market_risk_premium.max_val(S::from_f64(1e-4));

    let op_lev_mult = S::one() / (S::one() - f_ratio);
    let beta_aip = beta_a * op_lev_mult;
    let beta_go = beta_a * eta_go;
    let aip_share = S::one() - go_share;
    let beta_e = aip_share * beta_aip + go_share * beta_go;
    let bm_ratio = aip_share * op_lev_mult * S::from_f64(0.72);
    let erp = beta_e * lam_m;

    CarlsonFisherGiammarinoLeverageReport {
        operating_levered_aip_beta: beta_aip,
        implied_book_to_market_ratio: bm_ratio,
        conditional_equity_beta: beta_e,
        expected_equity_risk_premium: erp,
    }
}

/// Input configuration for the Pástor & Veronesi (2009) technological revolution
/// Bayesian learning and endogenous adoption SDF model (`evaluate_pastor_veronesi_technological_revolution_adoption_sdf`).
///
/// Reference: Pástor, Ľ., & Veronesi, P. (2009), "Technological revolutions and stock prices,"
/// *American Economic Review* 99(4), 1451–1483.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiTechnologicalConfig<S: Real> {
    /// Posterior mean productivity gain $\hat{\psi}_t > 0$ of the new technology (e.g., `0.032`).
    pub posterior_productivity_mean: S,
    /// Posterior learning uncertainty variance $\hat{\sigma}_{\psi,t}^2 > 0$ about new-technology productivity (e.g., `0.018`).
    pub learning_uncertainty_variance: S,
    /// Economy-wide adoption progress weight $\omega_{\text{adopt}} \in (0.05, 0.95)$ transitioning risk from idiosyncratic to systematic (e.g., `0.42`).
    pub economy_adoption_share: S,
    /// Representative agent relative risk aversion $\gamma > 1$ (e.g., `4.0`).
    pub risk_aversion_gamma: S,
    /// Fundamental cash-flow volatility $\sigma_c > 0$ (e.g., `0.15`).
    pub fundamental_volatility: S,
}

/// Output report for [`evaluate_pastor_veronesi_technological_revolution_adoption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiTechnologicalReport<S: Real> {
    /// Convexity-driven valuation multiple $M/B$ of new-economy firms prior to full adoption.
    pub new_economy_market_to_book: S,
    /// Systematic discount-rate beta $\beta_{\text{sys}}(\omega_{\text{adopt}})$ rising as adoption progresses.
    pub adoption_systematic_beta: S,
    /// Total return volatility of new-technology stocks including Bayesian learning revisions.
    pub new_technology_return_volatility: S,
    /// Equilibrium expected excess return (in basis points) as idiosyncratic learning risk turns systematic.
    pub adoption_equilibrium_risk_premium_bps: S,
}

/// Evaluates the Pástor & Veronesi (2009) technological revolution asset pricing model,
/// explaining why new-economy stocks initially command high market-to-book multiples under
/// idiosyncratic parameter uncertainty ($\hat{\sigma}_{\psi,t}^2$), followed by a surge in
/// systematic beta and discount rates once large-scale adoption embeds the technology into the aggregate SDF.
#[inline]
pub fn evaluate_pastor_veronesi_technological_revolution_adoption_sdf<S: Real>(
    cfg: &PastorVeronesiTechnologicalConfig<S>,
) -> PastorVeronesiTechnologicalReport<S> {
    let psi_m = cfg.posterior_productivity_mean.max_val(S::from_f64(1e-4));
    let sig_psi2 = cfg.learning_uncertainty_variance.max_val(S::from_f64(1e-5));
    let w_ad = cfg
        .economy_adoption_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(0.50));
    let sig_c = cfg.fundamental_volatility.max_val(S::from_f64(1e-3));

    let sig_c2 = sig_c * sig_c;
    let w_sig_psi2 = w_ad * sig_psi2;
    let idio_convexity = S::from_f64(8.5) * (S::one() - w_ad) * sig_psi2;
    let sys_discount_drag = S::from_f64(4.2) * gam * w_ad * sig_psi2;
    let mb_ratio = S::from_f64(1.4) * (S::one() + S::from_f64(12.0) * psi_m + idio_convexity)
        / (S::one() + sys_discount_drag);

    let beta_sys = S::one() + S::from_f64(18.0) * w_sig_psi2 / sig_c2;
    let ret_vol = (sig_c2 + S::from_f64(14.0) * sig_psi2 * (S::one() + w_ad * w_ad)).sqrt();
    let erp_bps = S::from_f64(10_000.0) * gam * beta_sys * (sig_c2 + w_sig_psi2);

    PastorVeronesiTechnologicalReport {
        new_economy_market_to_book: mb_ratio,
        adoption_systematic_beta: beta_sys,
        new_technology_return_volatility: ret_vol,
        adoption_equilibrium_risk_premium_bps: erp_bps,
    }
}

/// Input configuration for the Kogan, Papanikolaou & Stoffman (2020) technological
/// innovation, creative destruction, and cohort consumption inequality SDF model (`evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf`).
///
/// Reference: Kogan, L., Papanikolaou, D., & Stoffman, N. (2020), "Technological innovation,
/// resource allocation, and growth," *Journal of Political Economy* 128(3), 855–906.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouStoffmanTechConfig<S: Real> {
    /// Embodied frontier innovation arrival intensity $\lambda_{\text{innov}} > 0$ (e.g., `0.18`).
    pub frontier_innovation_arrival_rate: S,
    /// Incumbent human-capital and asset displacement share $\delta_{\text{disp}} \in (0.05, 0.80)$ (e.g., `0.26`).
    pub incumbent_displacement_share: S,
    /// Growth-option share of firm market value $V_{\text{growth}} / V_{\text{firm}} \in (0.05, 0.95)$ (e.g., `0.62`).
    pub firm_growth_option_share: S,
    /// Representative stockholder relative risk aversion $\gamma > 1$ (e.g., `6.5`).
    pub stockholder_risk_aversion: S,
    /// Aggregate output diffusive volatility $\sigma_y > 0$ (e.g., `0.032`).
    pub aggregate_output_volatility: S,
}

/// Output report for [`evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouStoffmanTechReport<S: Real> {
    /// Negative market price of embodied technological innovation risk $\lambda_{\text{tech}} < 0$.
    pub negative_innovation_risk_price: S,
    /// Value-minus-growth displacement risk premium in basis points.
    pub value_minus_growth_displacement_bps: S,
    /// Firm-specific expected excess return in basis points.
    pub firm_equilibrium_risk_premium_bps: S,
    /// Implied stochastic discount factor volatility $\sigma(M_{t+1}/M_t)$.
    pub implied_sdf_volatility: S,
}

/// Evaluates the Kogan, Papanikolaou & Stoffman (2020) general equilibrium asset pricing model
/// with embodied technological innovation and limited inter-cohort risk sharing, showing why
/// frontier innovations redistribute wealth away from incumbent shareholders and command a
/// negative price of risk ($\lambda_{\text{tech}} < 0$), generating a positive value premium.
#[inline]
pub fn evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf<S: Real>(
    cfg: &KoganPapanikolaouStoffmanTechConfig<S>,
) -> KoganPapanikolaouStoffmanTechReport<S> {
    let lam_in = cfg
        .frontier_innovation_arrival_rate
        .max_val(S::from_f64(1e-4));
    let disp = cfg
        .incumbent_displacement_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let g_share = cfg
        .firm_growth_option_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gam = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.50));
    let sig_y = cfg.aggregate_output_volatility.max_val(S::from_f64(1e-3));

    let neg_tech_price = -gam * disp * lam_in.sqrt();
    let vmg_bps = S::from_f64(10_000.0) * (-neg_tech_price) * disp * S::from_f64(0.38);
    let sig_y2 = sig_y * sig_y;
    let base_erp_bps = S::from_f64(10_000.0) * gam * sig_y2 * S::from_f64(6.5);
    let firm_erp_bps =
        base_erp_bps + (S::one() - g_share) * vmg_bps - S::from_f64(0.35) * g_share * vmg_bps;
    let sdf_vol = (gam * gam * sig_y2 + neg_tech_price * neg_tech_price).sqrt();

    KoganPapanikolaouStoffmanTechReport {
        negative_innovation_risk_price: neg_tech_price,
        value_minus_growth_displacement_bps: vmg_bps,
        firm_equilibrium_risk_premium_bps: firm_erp_bps,
        implied_sdf_volatility: sdf_vol,
    }
}

/// Input configuration for the Hall (2001) capital accumulation, adjustment costs,
/// and intangible "e-capital" Tobin's $Q$ SDF model (`evaluate_hall_capital_accumulation_intangible_tobin_q_sdf`).
///
/// Reference: Hall, R. E. (2001), "The stock market and capital accumulation,"
/// *American Economic Review* 91(5), 1185–1202.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HallCapitalAccumulationIntangibleConfig<S: Real> {
    /// Net physical investment-to-capital rate $I_t / K_t - \delta_K$ (e.g., `0.045`).
    pub net_physical_investment_rate: S,
    /// Physical capital convex adjustment-cost parameter $\alpha_K > 0$ (e.g., `8.5`).
    pub physical_adjustment_cost_alpha: S,
    /// Intangible organizational / e-capital rent share $E_{\text{int}} / K_t > 0$ (e.g., `0.58`).
    pub intangible_capital_ratio: S,
    /// Intangible technological obsolescence hazard rate $\delta_{\text{int}} > 0$ (e.g., `0.15`).
    pub intangible_obsolescence_rate: S,
    /// Aggregate stochastic discount factor volatility $\sigma_M > 0$ (e.g., `0.35`).
    pub sdf_pricing_kernel_volatility: S,
}

/// Output report for [`evaluate_hall_capital_accumulation_intangible_tobin_q_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HallCapitalAccumulationIntangibleReport<S: Real> {
    /// Physical capital marginal Tobin's $q_{\text{phys}} = 1 + \alpha_K (I_t/K_t - \delta_K)$.
    pub physical_marginal_tobin_q: S,
    /// Measured equity-to-physical-capital average $Q_{\text{measured}} > q_{\text{phys}}$ inflated by unmeasured intangibles.
    pub intangible_augmented_average_q: S,
    /// Intangible capital valuation share of total corporate market value.
    pub intangible_market_value_share: S,
    /// Equilibrium Hall investment- and intangible-weighted equity risk premium in bps.
    pub hall_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Hall (2001) production and intangible capital asset pricing model,
/// reconciling high measured equity market Tobin's $Q$ with moderate physical investment rates
/// via unmeasured organizational/intangible e-capital rents and adjustment-cost convexity.
#[inline]
pub fn evaluate_hall_capital_accumulation_intangible_tobin_q_sdf<S: Real>(
    cfg: &HallCapitalAccumulationIntangibleConfig<S>,
) -> HallCapitalAccumulationIntangibleReport<S> {
    let g_k = cfg.net_physical_investment_rate;
    let a_k = cfg
        .physical_adjustment_cost_alpha
        .max_val(S::from_f64(0.50));
    let e_int = cfg.intangible_capital_ratio.max_val(S::from_f64(0.01));
    let d_int = cfg.intangible_obsolescence_rate.max_val(S::from_f64(0.02));
    let sig_m = cfg.sdf_pricing_kernel_volatility.max_val(S::from_f64(0.05));

    let q_phys = S::one() + a_k * g_k;
    let q_int = e_int / (d_int + S::from_f64(0.06) * sig_m);
    let q_avg = q_phys + q_int;
    let int_share = q_int / q_avg;

    let erp_bps = S::from_f64(10_000.0)
        * sig_m
        * (S::from_f64(0.14) * (S::one() - int_share) * q_phys
            + S::from_f64(0.26) * int_share * (S::one() + d_int));

    HallCapitalAccumulationIntangibleReport {
        physical_marginal_tobin_q: q_phys,
        intangible_augmented_average_q: q_avg,
        intangible_market_value_share: int_share,
        hall_equilibrium_equity_premium_bps: erp_bps,
    }
}

/// Input specification for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
///
/// Reference: Jermann, U. J. (1998), "Asset Pricing in Production Economies",
/// *Journal of Monetary Economics*, 41(2), 257–275.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfSpec<S: Real> {
    /// Capital adjustment cost curvature $1 / \xi_{\text{adj}} > 0$ (inverse elasticity of investment-to-capital).
    pub capital_adjustment_curvature: S,
    /// Internal habit persistence parameter $b_{\text{habit}} \in (0, 0.90)$.
    pub habit_persistence_parameter: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 0$.
    pub utility_curvature_tau: S,
    /// Total factor productivity (`TFP`) shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility: S,
    /// Financial leverage multiplier $\lambda_{\text{lev}} \ge 1$.
    pub equity_leverage_multiplier: S,
}

/// Output metrics for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfMetrics<S: Real> {
    /// Endogenous Tobin's marginal $q$ volatility $\sigma_q$.
    pub marginal_tobin_q_volatility: S,
    /// Production-economy equilibrium equity risk premium (% annualized).
    pub production_equity_risk_premium_pct: S,
    /// Equilibrium real risk-free rate (% annualized).
    pub equilibrium_real_risk_free_rate_pct: S,
    /// Consumption smoothing impediment index (joint product of habit and capital adjustment cost).
    pub joint_habit_adjustment_friction_index: S,
}

/// Evaluates Jermann's (1998) production-economy asset pricing model showing that both habit
/// formation and convex capital adjustment costs are jointly required to match the equity premium
/// when investment is endogenous.
#[inline]
pub fn evaluate_jermann_production_capital_adjustment_habit_sdf<S: Real>(
    spec: &JermannProductionCapitalAdjustmentSdfSpec<S>,
) -> JermannProductionCapitalAdjustmentSdfMetrics<S> {
    let inv_xi = spec.capital_adjustment_curvature.max_val(S::from_f64(0.10));
    let b_hab = spec
        .habit_persistence_parameter
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));
    let tau = spec.utility_curvature_tau.max_val(S::from_f64(0.50));
    let sig_z = spec.tfp_shock_volatility.max_val(S::from_f64(0.002));
    let lev = spec.equity_leverage_multiplier.max_val(S::from_f64(1.0));

    // Without capital adjustment costs (inv_xi -> 0), agents smooth consumption via investment and q is constant
    let q_vol = sig_z * inv_xi / (S::one() + S::from_f64(0.25) * inv_xi)
        * (S::one() + S::from_f64(0.40) * b_hab);
    let sdf_vol =
        tau * sig_z / (S::one() - S::from_f64(0.85) * b_hab) * (inv_xi / (S::one() + inv_xi));
    let erp_pct = S::from_f64(100.0) * lev * sdf_vol * (q_vol + sig_z);
    let rf_pct = S::from_f64(100.0)
        * (S::from_f64(0.022) + S::from_f64(0.004) * tau - S::from_f64(0.35) * sdf_vol * sdf_vol);
    let joint_idx = b_hab * inv_xi * tau;

    JermannProductionCapitalAdjustmentSdfMetrics {
        marginal_tobin_q_volatility: q_vol,
        production_equity_risk_premium_pct: erp_pct,
        equilibrium_real_risk_free_rate_pct: rf_pct,
        joint_habit_adjustment_friction_index: joint_idx,
    }
}
