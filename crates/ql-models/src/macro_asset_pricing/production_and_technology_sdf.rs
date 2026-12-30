//! Production-based asset pricing, q-theory, investment-specific technology (IST),
//! intangible/organization/brand capital, growth options, displacement risk, and labor/operating leverage SDFs.
//!
//! The cited papers motivate each mechanism. Unless a calibration is
//! specified, loadings, portfolio weights and reference levels are illustrative.
//! The evaluators assume finite inputs, positive substitution elasticities,
//! nonnegative risk aversion and shock sizes, and shares in [0, 1].
//! Enter returns as annual decimals unless a field indicates other units.

use crate::{ModelsError, cross_asset_model::apply_log_growth, equity_valuation::positive_or};
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::mul_ratio;

fn nonnegative<T: Real>(x: T) -> bool {
    x.val().is_finite() && x.val() >= 0.
}

// Differentiate the smaller share when the larger one rounds to unity.
fn weighted_share<T: Real>(weight: T, value: T, other: T) -> T {
    let total = value + other;
    if value.val() > other.val() {
        weight - mul_ratio(weight, other, total)
    } else {
        mul_ratio(weight, value, total)
    }
}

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

/// Two independent state shocks as in [Kogan & Papanikolaou, Proposition 3](https://dimitris-papanikolaou.github.io/website/assets/papers/GrowthOpt.pdf#page=10).
/// The API uses $z$ for disembodied productivity and $x$ for IST,
/// reversing the paper's symbols. The inputs price state shocks, so
/// Brownian prices are $\gamma_z\sigma_z$ and $-\gamma_x\sigma_x$.
/// Both firms have unit disembodied exposure. The project parameter
/// $\alpha=0.85$ gives IST elasticity $\alpha/(1-\alpha)$ for growth
/// options. CAPM alpha uses the equally weighted pair as the market.
/// When both shocks vanish all returns and alpha are zero.
#[inline]
pub fn evaluate_kogan_papanikolaou_investment_specific_technology_sdf<T: Real>(
    spec: &KoganPapanikolaouIstShockSdfSpec<T>,
) -> KoganPapanikolaouIstShockSdfAnalytics<T> {
    let one = T::one();

    let gz = spec
        .disembodied_tfp_price_of_risk_gamma_z
        .max_val(T::zero());
    let gx = spec.ist_negative_price_of_risk_gamma_x.max_val(T::zero());
    let sig_z = spec.tfp_shock_volatility_sigma_z.max_val(T::zero());
    let sig_x = spec.ist_shock_volatility_sigma_x.max_val(T::zero());
    let fg = spec
        .growth_firm_pvgo_share_fg
        .max_val(T::zero())
        .min_val(one);
    let fv = spec
        .value_firm_pvgo_share_fv
        .max_val(T::zero())
        .min_val(one);

    let rp_z = gz * sig_z * sig_z;
    let rp_x = gx * sig_x * sig_x;

    const ELASTICITY: f64 = 17. / 3.;
    let growth = fg * ELASTICITY;
    let value = fv * ELASTICITY;
    let er_growth = (-growth).mul_add(rp_x, rp_z);
    let er_value = (-value).mul_add(rp_x, rp_z);
    let difference = (fg - fv) * ELASTICITY;
    let vmg_prem = difference * rp_x;

    // Project HML onto the equal-weight return. Factor out the common
    // volatility scale before forming the market variance.
    let market = (growth + value) * 0.5;
    let scale = sig_z.val().max(sig_x.val());
    let capm_alpha = if scale == 0. {
        T::zero()
    } else {
        let z = sig_z / scale;
        let x = market * (sig_x / scale);
        let variance = z * z + x * x;
        if variance.val() == 0. {
            vmg_prem
        } else {
            let common = sig_x * z;
            difference * (gx + market * gz) * common * common / variance
        }
    };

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

/// Conditional CAPM with a log-linear beta centered at log size 6.5.
/// For the unconditional illustration the inputs are the mean beta
/// predictors and mean market premium. Add the supplied beta-premium
/// covariance to their product once.
#[inline]
pub fn evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf<T: Real>(
    spec: &GomesKoganZhangProductionCrossSectionSpec<T>,
) -> GomesKoganZhangProductionCrossSectionAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let bm = positive_or(spec.book_to_market_ratio_bm, 0.05);
    let ln_sz = spec.log_market_equity_size;
    let psi_bm = spec.assets_in_place_beta_slope_psi_bm.max_val(T::zero());
    let psi_sz = spec.growth_option_size_slope_psi_size.max_val(T::zero());
    let lam_m = spec.aggregate_productivity_risk_price_lambda_m;

    let cov_bl = spec.cyclical_beta_premium_covariance_cov;

    let beta_i = one + psi_bm * bm.ln() - psi_sz * (ln_sz - T::from_f64(6.5));
    let cond_ret = beta_i * lam_m;
    let tot_ret = cond_ret + cov_bl;

    GomesKoganZhangProductionCrossSectionAnalytics {
        endogenous_conditional_market_beta: beta_i,
        conditional_capm_expected_return_bps: bps * cond_ret,
        unconditional_time_variation_alpha_bps: bps * cov_bl,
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

/// Exercise illustration with a positive investment cost and nonnegative
/// exercise sensitivity. Both firms price their signed beta at the same
/// market premium. The value spread may have either sign.
#[inline]
pub fn evaluate_ai_kiku_growth_to_value_option_exercise_sdf<T: Real>(
    spec: &AiKikuGrowthToValueOptionExerciseSpec<T>,
) -> AiKikuGrowthToValueOptionExerciseAnalytics<T> {
    let one = T::from_f64(1.0);
    let x_state = spec.long_run_growth_state;
    let beta_aip = spec.assets_in_place_beta;
    let eta_go = spec.growth_option_leverage_multiplier.max_val(one);
    let kappa_ex = spec.exercise_attenuation_sensitivity.max_val(T::zero());
    let i_cost = positive_or(spec.option_exercise_cost, 0.1);
    let lam_m = spec.aggregate_risk_premium_bps;

    let damping = if x_state.val() > 0. {
        let cost = i_cost * (-x_state).exp();
        if cost.val() == 0. && kappa_ex.val() == 0. {
            one
        } else {
            cost / (cost + kappa_ex)
        }
    } else {
        i_cost / (i_cost + kappa_ex * x_state.exp())
    };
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

/// Single productivity shock with short-run and persistent consumption
/// loadings. The Sharpe bound is unsigned. The premium uses the signed
/// covariance. Capital persistence can range from zero to one.
#[inline(always)]
pub fn evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr<T: Real>(
    spec: &KaltenbrunnerLochstoerProductionLrrSpec<T>,
) -> KaltenbrunnerLochstoerProductionLrrAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let gamma = spec.risk_aversion_gamma.max_val(T::zero());
    let psi = positive_or(spec.eis_psi, 0.2);
    let sig_z = spec.productivity_shock_vol.max_val(T::zero());
    let xi_adj = spec.capital_adjustment_cost.max_val(T::zero());
    let phi_k = spec.capital_persistence_phi.max_val(T::zero()).min_val(one);

    let smooth_frac = xi_adj / (xi_adj + 2.5);
    let c_sr_loading = T::from_f64(0.45) + T::from_f64(0.40) * smooth_frac;
    let lrr_loading = (one - c_sr_loading) * phi_k / (one - phi_k * 0.98);
    let pref_wedge = gamma - one / psi;
    let sdf_sharpe = (gamma * c_sr_loading + pref_wedge * T::from_f64(0.18) * lrr_loading) * sig_z;
    let q_tobin_vol =
        sig_z * (one + T::from_f64(0.12) * xi_adj) / (one + T::from_f64(0.04) * xi_adj);
    let eq_prem_bps = bps * sdf_sharpe * q_tobin_vol;

    KaltenbrunnerLochstoerProductionLrrAnalytics {
        short_run_consumption_loading: c_sr_loading,
        long_run_consumption_loading: lrr_loading,
        pricing_kernel_sharpe_ratio: sdf_sharpe.abs(),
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
    /// Infinite if only persistent volatility is nonzero and undefined
    /// (`NaN`) when both volatilities vanish.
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
    let gamma = spec.risk_aversion_gamma.max_val(T::zero());
    let psi = positive_or(spec.eis_psi, 0.5);
    let sig_x = spec.long_run_productivity_vol.max_val(T::zero());
    let sig_z = spec.short_run_productivity_vol.max_val(T::zero());
    let xi_adj = spec.capital_adjustment_curvature.max_val(T::zero());

    let inv_psi = one / psi;
    let ez_pref_gap = gamma - inv_psi;
    // Persistent productivity shock multiplier (1 / (1 - beta * rho_x) ~ 16.5)
    let lrr_mult = T::from_f64(16.5) / (one + T::from_f64(0.06) * xi_adj);
    let lambda_x = ez_pref_gap * lrr_mult * sig_x;

    // Tobin's q rises with persistent news when EIS > 1 and adjustment costs are positive
    let q_elast = (one - inv_psi) * xi_adj / (one + T::from_f64(0.35) * xi_adj);
    let inv_cons_ratio = if sig_z.val() == 0. {
        T::from_f64(if sig_x.val() == 0. {
            f64::NAN
        } else {
            f64::INFINITY
        })
    } else {
        (one + psi * 2.4 / (one + xi_adj * 0.18)) * (one + (sig_x / sig_z) * 4.)
    };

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
/// 67(4), 1265–1292) technology epoch illustration.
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

// A compensated Poisson shock has variance equal to its arrival rate.
// Price its covariance directly to preserve the finite slope at zero.
// The separate square-root quote has no finite right slope at zero.
fn innovation_prices<T: Real>(rate: T, loss_loading: T) -> (T, T) {
    let price = if rate.val() == 0. {
        T::zero()
    } else {
        -loss_loading * rate.sqrt()
    };
    (price, loss_loading * rate)
}

/// [Poisson technology epochs](https://nbgarleanu.github.io/GPY.pdf#page=10)
/// with an illustrative cohort exposure. Competing turnover and a 3%
/// discount rate determine the exposed share. Installed assets lose
/// 55% of the displacement amount per epoch and growth options gain
/// 0.48. A common consumption variance of 0.00065 cancels in the spread.
/// At zero intensity the price quote uses the inactive branch.
#[inline]
pub fn evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf<T: Real>(
    spec: &GarleanuPanageasYuDisplacementSdfSpec<T>,
) -> GarleanuPanageasYuDisplacementSdfAnalytics<T> {
    let rate = spec.frontier_innovation_intensity.max_val(T::zero());
    let loss = spec.displacement_erosion_rate.max_val(T::zero());
    let turnover = spec.cohort_turnover_rate.max_val(T::zero());
    let gamma = spec.risk_aversion_gamma.max_val(T::zero());
    let share = spec
        .growth_option_firm_share
        .max_val(T::zero())
        .min_val(T::one());

    let exposed = turnover / (turnover + 0.03);
    let (price, premium) = innovation_prices(rate, gamma * loss * exposed);
    let value = gamma * 0.00065 + loss * 0.55 * premium;
    let spread = share * (loss * 0.55 + 0.48) * premium;
    GarleanuPanageasYuDisplacementSdfAnalytics {
        displacement_risk_price: price,
        incumbent_value_firm_premium_bps: value * 10_000.,
        growth_option_firm_premium_bps: (value - spread) * 10_000.,
        displacement_value_spread_bps: spread * 10_000.,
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
    /// Signed price of IST risk, zero for time-separable preferences.
    pub ist_shock_risk_price: T,
    /// Price of neutral productivity risk.
    pub neutral_shock_risk_price: T,
    /// Investment-minus-consumption sector return spread (IMC portfolio) in bps.
    pub investment_minus_consumption_spread_bps: T,
    /// Implied value-minus-growth return premium from IST hedging in bps.
    pub value_minus_growth_ist_premium_bps: T,
}

/// Two-sector illustration. The IST price is negative when substitution
/// elasticity is below one and risk aversion exceeds inverse elasticity.
/// IMC also carries neutral risk. HML isolates the IST factor.
#[inline]
pub fn evaluate_papanikolaou_two_sector_investment_specific_sdf<T: Real>(
    spec: &PapanikolaouTwoSectorIstSdfSpec<T>,
) -> PapanikolaouTwoSectorIstSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_z = spec.ist_shock_volatility.max_val(T::zero());
    let sig_a = spec.neutral_productivity_volatility.max_val(T::zero());
    let gamma = spec.risk_aversion_gamma.max_val(T::zero());
    let psi = positive_or(spec.eis_psi, 0.1);
    let beta_inv = spec.investment_growth_option_beta.max_val(T::zero());

    let inv_psi = one / psi;
    let lambda_z = -(gamma - inv_psi) * (one - psi) * sig_z * 1.8;
    let lambda_a = gamma * sig_a * T::from_f64(1.4);

    let bps = T::from_f64(10_000.0);
    // The IMC illustration also has a neutral productivity loading.
    let imc_bps = (lambda_z * sig_z * (one + beta_inv) * T::from_f64(3.2)
        + lambda_a * sig_a * T::from_f64(0.25))
        * bps;
    // The value-minus-growth portfolio isolates the IST factor.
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
    /// Fraction of firm value attributable to unexercised growth options.
    pub growth_option_value_share: T,
    /// Interest-rate hedge sensitivity of growth options vs. assets-in-place.
    pub interest_rate_duration_wedge: T,
    /// Book-to-market HML value spread in basis points.
    pub book_to_market_value_spread_bps: T,
}

/// Project allocation illustration. Use positive book-to-market, a
/// nonnegative hazard and $r+\delta>0$ for a finite duration. Rates and
/// systematic betas are signed. The option weight vanishes for $r\ge 0.5$.
#[inline]
pub fn evaluate_berk_green_naik_endogenous_growth_option_sdf<T: Real>(
    spec: &BerkGreenNaikGrowthOptionSdfSpec<T>,
) -> BerkGreenNaikGrowthOptionSdfAnalytics<T> {
    let one = T::from_f64(1.0);
    let bm = spec.book_to_market_ratio.max_val(T::zero());
    let r = spec.interest_rate;
    let beta_aip = spec.active_project_systematic_beta;
    let delta_obs = spec.project_obsolescence_hazard.max_val(T::zero());
    let sig_m = spec.pricing_kernel_volatility.max_val(T::zero());

    let disc_rate = r + delta_obs;
    let option_weight = (one - r * 2.).max_val(T::zero()) * 0.45;
    let growth_share = option_weight / (bm + option_weight);
    let aip_share = bm / (bm + option_weight);

    // In Berk-Green-Naik, newly exercised low-draw projects raise B/M and carry higher systematic risk
    // while growth options have negative interest-rate beta that hedges discount-rate shocks
    let mkt_rp = sig_m * sig_m * T::from_f64(1.35);
    let eff_beta = aip_share * beta_aip * (one + T::from_f64(0.35) * bm)
        + growth_share * (T::from_f64(0.55) * beta_aip - T::from_f64(1.2) * r);
    let bps = T::from_f64(10_000.0);
    let exp_ret_bps = eff_beta * mkt_rp * bps / (one + disc_rate);
    let dur_wedge = (aip_share - growth_share * 0.4) / disc_rate;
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

/// Cohort illustration. HML compares a fully mature firm with a new
/// vintage (age zero). The same option exposure decays with age in
/// the four intermediate vintages.
#[inline]
pub fn evaluate_garleanu_kogan_panageas_displacement_risk_sdf<T: Real>(
    cfg: &GarleanuKoganPanageasDisplacementRiskSdfConfig<T>,
) -> GarleanuKoganPanageasDisplacementRiskSdfReport<T> {
    let gamma = cfg.relative_risk_aversion;
    let nu = cfg.cohort_arrival_rate_nu;
    let sigma_u = cfg.embodied_innovation_volatility;
    let sigma_x = cfg.neutral_productivity_volatility;
    let phi_g = cfg.growth_option_share;

    let neutral_productivity_market_price = gamma * sigma_x;
    let displacement_risk_negative_market_price = -gamma * nu * sigma_u * 1.8;
    let growth_firm_displacement_hedge_discount =
        phi_g * sigma_u * displacement_risk_negative_market_price;
    let displacement_value_minus_growth_spread = -growth_firm_displacement_hedge_discount;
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
    /// Monthly net hires divided by beginning employment.
    pub net_labor_hiring_rate: T,
    /// Monthly gross investment divided by beginning capital.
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
    /// NaN without firm shock exposures.
    pub expected_stock_return: T,
}

/// Output report for [`evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinBazdreschLaborHiringInvestmentSdfReport<T: Real> {
    /// Convex marginal hiring cost in units of the labor numeraire.
    pub marginal_labor_tobin_q: T,
    /// Marginal shadow value of capital `q_K = 1 + c_K * IK_t`.
    pub marginal_capital_tobin_q: T,
    /// NaN without firm shock exposures.
    pub expected_equity_return: T,
    /// NaN without portfolio shock exposures.
    pub low_minus_high_hiring_return_spread: T,
    /// 4-portfolio hiring-rate return profile (`hn_k in {-0.05, 0.02, 0.10, 0.22}`).
    pub hiring_profile: [BeloLinBazdreschHiringPortfolioPoint<T>; 4],
}

/// [Belo, Lin & Bazdresch, equations (2)–(6) and Table 5](https://www.anderson.ucla.edu/documents/sites/about/clubs/asam/3-Labor-Hiring-Investment-and-Stock-Return-Predictability-in-the-Cross-Section.pdf#page=17).
/// Evaluate the convex components at the mean cost shock. Gross hires
/// include replacements for the monthly 1% quit rate. Disinvestment
/// cannot exceed the stock after 1% monthly depreciation.
/// Only capital includes a unit purchase cost.
/// Fixed costs at inaction and the return exposures of equation (16)
/// require additional inputs.
#[inline]
pub fn evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf<T: Real>(
    cfg: &BeloLinBazdreschLaborHiringInvestmentSdfConfig<T>,
) -> BeloLinBazdreschLaborHiringInvestmentSdfReport<T> {
    let na = T::from_f64(f64::NAN);
    let cn = cfg.labor_adjustment_convexity;
    let ck = cfg.capital_adjustment_convexity;
    let investment = cfg.capital_investment_rate;
    let labor_q = |rate: T| {
        if nonnegative(cn) && rate.val() >= -1. && rate.val().is_finite() {
            cn * (rate + 0.01)
        } else {
            na
        }
    };
    BeloLinBazdreschLaborHiringInvestmentSdfReport {
        marginal_labor_tobin_q: labor_q(cfg.net_labor_hiring_rate),
        marginal_capital_tobin_q: if nonnegative(ck)
            && investment.val().is_finite()
            && investment.val() >= -0.99
        {
            ck.mul_add(investment, T::one())
        } else {
            na
        },
        expected_equity_return: na,
        low_minus_high_hiring_return_spread: na,
        hiring_profile: [-0.05, 0.02, 0.10, 0.22].map(|h| {
            let hiring_rate = T::from_f64(h);
            BeloLinBazdreschHiringPortfolioPoint {
                hiring_rate,
                marginal_worker_shadow_q: labor_q(hiring_rate),
                expected_stock_return: na,
            }
        }),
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

/// Quartile illustration with common short-run risk. Value and growth
/// are the first and fourth intangible-intensity quartiles. Only the
/// difference in their long-run exposures contributes to HML.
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

    // Q1 and Q4 are the two legs of the reported long-short portfolio.
    let share_scale = T::from_f64(0.8) + wk * 0.3;
    let shares = [0.85, 0.65, 0.45, 0.25].map(|s| share_scale * s);
    let q_rets = shares.map(|s| base_short + s * rp_long_k + (T::one() - s) * rp_long_o);
    let hml = (shares[0] - shares[3]) * (beta_k - beta_o) * lr_risk;

    AiCroceLiIntangibleCapitalSdfReport {
        tangible_assets_in_place_beta: beta_k,
        intangible_growth_option_beta: beta_o,
        value_firm_expected_excess_return: q_rets[0],
        growth_firm_expected_excess_return: q_rets[3],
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
    /// Magnitude of the negative frontier risk price.
    pub frontier_shock_risk_price: T,
    /// Common premium for disembodied productivity exposure.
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
    /// Local compensation response to a one-standard-deviation frontier shock.
    pub talent_compensation_rent_share: T,
    /// Expected returns at O/K of 0.2, 0.45, 0.75 and 1.15 under equal unit values.
    pub org_capital_quartile_returns: [T; 4],
}

/// [Eisfeldt & Papanikolaou, equations (14)–(15)](https://dimitris-papanikolaou.github.io/website/assets/papers/OrganizationCapital.pdf#page=15).
/// Better outside options for key talent reduce shareholder value.
/// Here the supplied sensitivity is per unit of organization value.
/// For the firm and four scenarios use equal unit market values of
/// physical and organization capital. For the two benchmark portfolios
/// use the organization value shares in Table III, panel B.
#[inline]
pub fn evaluate_eisfeldt_papanikolaou_organization_capital_sdf<T: Real>(
    cfg: &EisfeldtPapanikolaouOrgCapitalSdfConfig<T>,
) -> EisfeldtPapanikolaouOrgCapitalSdfReport<T> {
    let ratio = cfg.organization_to_physical_capital_ratio;
    let theta = cfg.key_talent_outside_option_sensitivity;
    let sigma = cfg.frontier_technology_shock_volatility;
    let price = cfg.frontier_shock_risk_price;
    let common = cfg.aggregate_productivity_risk_price;
    let na = T::from_f64(f64::NAN);
    let sensitivity = if nonnegative(theta) && nonnegative(ratio) {
        weighted_share(theta, ratio, T::one())
    } else {
        na
    };
    let priced = [theta, sigma, price].into_iter().all(nonnegative);
    let premium = |base, weight| {
        if priced {
            T::sum_products(&[
                (ScaledJetCoeff::from_f64(1.), [base, T::one(), T::one()]),
                (ScaledJetCoeff::from_f64(weight), [theta, sigma, price]),
            ])
        } else {
            na
        }
    };
    const LOW: f64 = 0.0403;
    const HIGH: f64 = 0.373;
    EisfeldtPapanikolaouOrgCapitalSdfReport {
        frontier_shock_exposure_beta: -sensitivity,
        high_org_capital_expected_return: premium(common, HIGH),
        low_org_capital_expected_return: premium(common, LOW),
        omk_organization_capital_spread: premium(T::zero(), HIGH - LOW),
        talent_compensation_rent_share: if nonnegative(sigma) && sensitivity.val().is_finite() {
            if (theta.val() * sigma.val()).is_finite() {
                weighted_share(theta * sigma, ratio, T::one())
            } else {
                sensitivity * sigma
            }
        } else {
            na
        },
        org_capital_quartile_returns: [0.20, 0.45, 0.75, 1.15]
            .map(|ok| premium(common, ok / (1. + ok))),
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
    /// NaN. Age alone does not determine the adoption policy.
    pub technology_adoption_hazard: T,
    /// NaN without firm return covariances.
    pub frontier_obsolescence_beta: T,
    /// NaN without firm return covariances.
    pub firm_expected_excess_return: T,
    /// Frontier contribution is zero when unpriced, otherwise NaN.
    pub old_minus_young_capital_spread_bps: T,
    /// NaN for the four portfolios without return covariances.
    pub capital_age_quartile_returns: [T; 4],
}

impl<T: Real> LinPalazzoYangOldCapitalAgeSdfConfig<T> {
    /// Capital relative to the technology frontier at this mean vintage
    /// age. Invert [Lin, Palazzo & Yang, equation (13)](https://business.gwu.edu/sites/g/files/zaxdzs5326/files/Xiaoji%20Lin%20-%20GWSB%20Finance%20Department%202018%20Seminar%20Series%20paper.pdf#page=14)
    /// with quarterly depreciation 2.8% and annual log frontier growth 2%.
    pub fn try_vintage_capital_ratio(&self) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let age = self.firm_capital_age_years;
            if !age.all_lanes_finite() || age.val() < 0. {
                return Err(ModelsError::InvalidInput("invalid capital age"));
            }
            let decay = 4. * (-0.028_f64).ln_1p() - 0.02;
            let ratio = (age * decay).exp();
            if ratio.val() > 0. && ratio.all_lanes_finite() {
                Ok(ratio)
            } else {
                Err(ModelsError::InvalidInput(
                    "unrepresentable vintage capital ratio",
                ))
            }
        })
    }
}

/// Lin, Palazzo & Yang, equations (11)–(14). Adoption needs the
/// optimal policy given productivity, installed capital and the frontier
/// innovation. A return premium also requires exposure to each shock.
/// For the identified age calculation use
/// [`LinPalazzoYangOldCapitalAgeSdfConfig::try_vintage_capital_ratio`].
#[inline]
pub fn evaluate_lin_palazzo_yang_old_capital_mortality_sdf<T: Real>(
    cfg: &LinPalazzoYangOldCapitalAgeSdfConfig<T>,
) -> LinPalazzoYangOldCapitalAgeSdfReport<T> {
    let na = T::from_f64(f64::NAN);
    let unpriced =
        cfg.frontier_tech_volatility.val() == 0. || cfg.embodied_tech_risk_price.val() == 0.;
    LinPalazzoYangOldCapitalAgeSdfReport {
        technology_adoption_hazard: na,
        frontier_obsolescence_beta: na,
        firm_expected_excess_return: na,
        old_minus_young_capital_spread_bps: if unpriced { T::zero() } else { na },
        capital_age_quartile_returns: [na; 4],
    }
}

/// Configuration for the Kuehn–Simutin–Wang (2017) Diamond–Mortensen–Pissarides
/// labor search tightness and matching efficiency Capital Asset Pricing Model (Labor CAPM).
///
/// Reference: Kuehn, L.-A., Simutin, M. & Wang, J. J. (2017), *"A Labor Capital
/// Asset Pricing Model"*, *Journal of Finance* 72(5), 2131–2178.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuehnSimutinWangLaborSearchCapmConfig<T> {
    /// Nonnegative vacancy-to-unemployment ratio $\theta_t = V_t / U_t$.
    pub vacancy_to_unemployment_tightness: T,
    /// Log matching efficiency relative to the zero-shock baseline.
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
    /// Monthly worker job-finding rate from the calibrated matching function.
    pub job_finding_rate: T,
    /// Labor tightness loading, unavailable without return exposures.
    pub labor_tightness_beta: T,
    /// Matching component (bp), unavailable without return exposures.
    pub matching_efficiency_risk_premium_bps: T,
    /// NaN without the two factor prices and conditional betas.
    pub expected_equity_excess_return_bps: T,
}

/// [Kuehn, Simutin & Wang, equations (13)–(14) and Table VIII](https://www.ecgi.global/sites/default/files/A%20Labor%20Capital%20Asset%20Pricing%20Model.pdf#page=16).
/// The job-finding rate is matches per unemployed worker, θ times
/// the vacancy filling rate. A current efficiency realization does
/// not identify the loadings in equations (26)–(27). The isolated
/// hiring channel is absent when there are no hires.
#[inline]
pub fn evaluate_kuehn_simutin_wang_labor_search_tightness_sdf<T: Real>(
    cfg: &KuehnSimutinWangLaborSearchCapmConfig<T>,
) -> KuehnSimutinWangLaborSearchCapmReport<T> {
    const XI: f64 = 1.27;
    let theta = cfg.vacancy_to_unemployment_tightness;
    let shock = cfg.matching_efficiency_shock;
    let na = T::from_f64(f64::NAN);
    let rate = if nonnegative(theta) && shock.val().is_finite() {
        if theta.val() <= 1. {
            // Taking log(theta) loses curvature as vacancies become scarce.
            let log_fill = if theta.val() == 0. {
                shock
            } else {
                shock - theta.powf(XI).ln_1p() / XI
            };
            apply_log_growth(theta, log_fill)
        } else {
            (shock - theta.powf(-XI).ln_1p() / XI).exp()
        }
    } else {
        na
    };
    let loading = if cfg.firm_hiring_replacement_intensity.val() == 0. {
        T::zero()
    } else {
        na
    };
    KuehnSimutinWangLaborSearchCapmReport {
        job_finding_rate: rate,
        labor_tightness_beta: loading,
        matching_efficiency_risk_premium_bps: loading,
        expected_equity_excess_return_bps: na,
    }
}

/// Configuration for the Gomes–Kogan–Yogo (2009) durable-goods output cyclicality
/// and general-equilibrium production-based Stochastic Discount Factor (SDF) model.
///
/// Reference: Gomes, J. F., Kogan, L. & Yogo, M. (2009), *"Durability of Output and
/// Expected Stock Returns"*, *Journal of Political Economy* 117(5), 941–986.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganYogoDurableGoodsOutputSdfConfig<T> {
    /// Current durable expenditure divided by end-of-period stock, strictly between zero and one.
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

/// [Gomes, Kogan & Yogo, equation (1)](https://web.mit.edu/lkogan2/www/Papers/GKY_2009.pdf#page=20)
/// gives $D_t=(1-\delta)D_{t-1}+E_t$. Thus the expenditure multiplier
/// is $D_{t-1}/E_t$. Both the end-of-period expenditure ratio and
/// depreciation must lie strictly between zero and one. The illustrative
/// substitution response affects the kernel loading separately.
#[inline]
pub fn evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf<T: Real>(
    cfg: &GomesKoganYogoDurableGoodsOutputSdfConfig<T>,
) -> GomesKoganYogoDurableGoodsOutputSdfReport<T> {
    let exp_ratio = positive_or(cfg.durable_expenditure_to_stock_ratio, 0.05);
    let dc = cfg.nondurable_consumption_growth;
    let delta_d = cfg
        .durable_depreciation_rate
        .max_val(T::zero())
        .min_val(T::one());
    let elast = cfg
        .durable_nondurable_substitution_elasticity
        .max_val(T::zero());
    let beta_dur = cfg.sector_output_durability_beta.max_val(T::zero());

    let durable_demand_amplification_multiplier =
        (T::one() - exp_ratio) / ((T::one() - delta_d) * exp_ratio);
    let demand_loading = (T::one() + elast * 0.85) * durable_demand_amplification_multiplier;
    let kernel_loading = (T::one() + demand_loading * 0.14 - dc * 3.2) * 0.28;
    let durable_sdf_kernel_volatility = kernel_loading.abs();
    let durable_minus_nondurable_spread_bps = T::from_f64(68.0)
        * durable_demand_amplification_multiplier
        * kernel_loading
        * (T::one() + T::from_f64(0.8) * delta_d);
    let base_nondurable_premium_bps = T::from_f64(410.0) * kernel_loading + T::from_f64(180.0);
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
    /// Monthly advertising divided by beginning brand capital.
    pub advertising_to_brand_capital_rate: T,
    /// Brand capital to physical capital intensity ratio $B_t / K_t > 0$.
    pub brand_to_physical_capital_ratio: T,
    /// Monthly depreciation, which affects the next stock.
    pub brand_depreciation_rate: T,
    /// Nonnegative brand adjustment cost convexity.
    pub brand_adjustment_convexity: T,
    /// Aggregate productivity shock beta $\beta_z > 0$.
    pub aggregate_productivity_beta: T,
}

/// Output report for the Belo–Lin–Vitorino (2014) brand capital SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinVitorinoBrandCapitalSdfReport<T> {
    /// Shadow value (marginal $q_B$) of installed brand capital.
    pub marginal_q_brand_capital: T,
    /// Brand share of the two installed stocks at marginal cost.
    pub brand_value_share_of_firm: T,
    /// Zero without brand exposure, otherwise unavailable.
    pub brand_capital_risk_premium_bps: T,
    /// NaN without an SDF covariance or a risk price.
    pub total_expected_equity_return_bps: T,
}

/// [Belo, Lin & Vitorino, equations (7)–(10)](https://www.maria-ana-vitorino.com/docs/BeloLinVitorino2014.pdf#page=10).
/// Differentiate advertising plus its quadratic adjustment cost
/// at fixed existing brand capital. For physical capital use gross
/// replacement investment and Table 4's monthly parameters. Equation
/// (22) additionally needs a return covariance to price equity.
#[inline]
pub fn evaluate_belo_lin_vitorino_brand_capital_intangible_sdf<T: Real>(
    cfg: &BeloLinVitorinoBrandCapitalSdfConfig<T>,
) -> BeloLinVitorinoBrandCapitalSdfReport<T> {
    let adv = cfg.advertising_to_brand_capital_rate;
    let cost = cfg.brand_adjustment_convexity;
    let bk = cfg.brand_to_physical_capital_ratio;
    let na = T::from_f64(f64::NAN);
    let q = if nonnegative(adv) && nonnegative(cost) {
        cost.mul_add(adv, T::one())
    } else {
        na
    };
    let physical = T::from_f64(1. + 6. * 0.12 / 12.);
    let share = if nonnegative(bk) && q.val() >= 1. {
        if bk.val() > 1. {
            weighted_share(T::one(), bk, physical / q)
        } else {
            // Marginal cost can overflow while the stock value remains finite.
            let brand = if q.val().is_finite() {
                bk * q
            } else {
                bk + T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [bk, cost, adv])])
            };
            weighted_share(T::one(), brand, physical)
        }
    } else {
        na
    };
    BeloLinVitorinoBrandCapitalSdfReport {
        marginal_q_brand_capital: q,
        brand_value_share_of_firm: share,
        brand_capital_risk_premium_bps: if bk.val() == 0. { T::zero() } else { na },
        total_expected_equity_return_bps: na,
    }
}

/// Configuration for the Garlappi & Song (2017, *Journal of Financial Economics*
/// 126(3), 447–470) capital utilization and investment shock illustration.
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
    /// Variance of the single IST shock in the normalized discount factor.
    pub sdf_variance: S,
}

/// Single-factor illustration. The supplied signed beta sets the firm's
/// own IST exposure. Utilization and the markup determine the price of
/// that risk. A markup of one denotes perfect competition.
#[inline]
pub fn evaluate_garlappi_song_capital_utilization_monopoly_sdf<S: Real>(
    cfg: &GarlappiSongCapitalUtilizationSdfConfig<S>,
) -> GarlappiSongCapitalUtilizationSdfReport<S> {
    let markup = cfg.monopoly_markup_ratio.max_val(S::one());
    let xi_u = cfg.utilization_elasticity_xi.max_val(S::zero());
    let sig_z = cfg.ist_shock_volatility.max_val(S::zero());
    let beta_i = cfg.firm_investment_beta;
    let gamma = cfg.household_risk_aversion_gamma.max_val(S::zero());

    // With market power (markup > 1) and flexible utilization xi_u, positive IST shocks expand utilization & output
    let profit_share = (markup - S::one()) / markup;
    let out_elast = xi_u * (S::from_f64(0.45) + S::from_f64(1.2) * profit_share);
    let lambda_ist = gamma * sig_z * (out_elast - S::from_f64(0.18));
    let erp_bps = S::from_f64(10_000.0) * beta_i * sig_z * lambda_ist;
    let sdf_var = lambda_ist * lambda_ist;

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
    /// Magnitude of the negative rival slope. The one-year replication
    /// estimate on economic patent values is 0.07279445672954349.
    pub creative_destruction_erosion_theta: S,
    /// Aggregate innovation volatility. Does not identify firm exposure.
    pub aggregate_innovation_volatility: S,
    /// Displacement price. Does not identify unrelated risk premia.
    pub displacement_sdf_risk_price: S,
}

/// Output report for [`evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    /// One-year log output growth contribution from patent activity (bp).
    pub net_creative_destruction_growth_bps: S,
    /// NaN without a firm return loading. Zero for no patent exposure.
    pub creative_destruction_sdf_beta: S,
    /// NaN. Output growth regressions cannot price equity.
    pub patent_innovation_equity_premium_bps: S,
    /// Replacement value plus own patents per unit of book assets.
    pub patent_monopoly_tobin_q: S,
}

/// KPSS (2017), equations (1), (10)–(12), Table 4(b). The own slope
/// comes from the [replication code](https://github.com/KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Replication-Kit/blob/fab66196e860e3cf98d2fcbd018b3fc98cb4007b/Code/FirmOutputRegressionSM.do#L9-L38).
/// Regressing the one-year change in log output on lagged firm and rival
/// innovation with the authors' controls gives 0.1623791654 and −0.1617654594
/// on announcement values (148,818 observations, 1951–2010). Economic
/// patent values include expected grants, so both slopes are multiplied
/// by the kit's surprise share 1 − 0.55. The rival slope is user supplied.
/// The separate Q calculation assumes other assets are worth book.
#[inline]
pub fn evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf<S: Real>(
    cfg: &KoganPapanikolaouSeruStoffmanPatentSdfConfig<S>,
) -> KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    let own = cfg.own_patent_innovation_intensity;
    let rival = cfg.rival_patent_creative_destruction;
    let erosion = cfg.creative_destruction_erosion_theta;
    let na = S::from_f64(f64::NAN);
    let growth = if [own, rival, erosion].into_iter().all(nonnegative) {
        let own_slope = S::from_f64(0.162_379_165_384_611_67 * 0.45);
        let bps = ScaledJetCoeff::from_f64(10_000.);
        S::sum_products(&[(bps, [own_slope, own]), (-bps, [erosion, rival])])
    } else {
        na
    };
    KoganPapanikolaouSeruStoffmanPatentSdfReport {
        net_creative_destruction_growth_bps: growth,
        creative_destruction_sdf_beta: if own.val() == 0. && rival.val() == 0. {
            S::zero()
        } else {
            na
        },
        patent_innovation_equity_premium_bps: na,
        patent_monopoly_tobin_q: if nonnegative(own) { S::one() + own } else { na },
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

/// Variety-stock illustration based on [Kung & Schmid, equations (23)–(24)](https://conference.nber.org/confer/2012/APs12/Kung_Schmid.pdf#page=15).
/// Normalize the current stock to output. New varieties contribute
/// $0.28(S/Y)^\eta$ and existing varieties survive at $1-\phi$.
/// The risk loadings are illustrative. Zero research uses the
/// no-entry branch, where the fractional power has no finite right slope.
#[inline]
pub fn evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf<S: Real>(
    cfg: &KungSchmidEndogenousRdLrrSdfConfig<S>,
) -> KungSchmidEndogenousRdLrrSdfReport<S> {
    let s_y = cfg.rd_investment_to_output_ratio;
    let eta = cfg
        .rd_innovation_elasticity_eta
        .max_val(S::zero())
        .min_val(S::one());
    let phi = cfg
        .patent_obsolescence_rate
        .max_val(S::zero())
        .min_val(S::one());
    let gamma = cfg.epstein_zin_risk_aversion.max_val(S::zero());
    let ez_wedge = cfg.early_resolution_preference_wedge;
    let gross_innov = if s_y.val() <= 0. {
        S::zero()
    } else {
        s_y.pow(eta) * 0.28
    };
    let net_growth_bps = (gross_innov - phi) * 10_000.;

    // Lower obsolescence phi increases persistence of R&D-driven productivity growth (long-run risk channel)
    let lrr_exposure = gross_innov / (phi + S::from_f64(0.04));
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
    /// Debt divided by output valued at the expected price level (e.g. 0.46).
    pub nominal_debt_to_output_ratio: S,
    /// Signed shortfall of the price level relative to forecast, d < 1 (e.g. 0.018).
    pub unanticipated_deflation_shock: S,
    /// Debt maturity stickiness / non-retired fraction $1 - \lambda_{\text{ret}} \in (0, 1)$ (e.g. 0.82).
    pub debt_maturity_stickiness: S,
    /// Local investment loss per extra unit of surviving real debt (e.g. 0.38).
    pub default_overhang_sensitivity: S,
    /// Stochastic discount factor real pricing kernel volatility $\sigma_M$ (e.g. 0.44).
    pub sdf_real_kernel_volatility: S,
}

/// Output report for [`evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesJermannSchmidStickyLeverageSdfReport<S> {
    /// Change in the real burden of unretired debt (bp of output).
    pub real_debt_burden_surge_bps: S,
    /// Local investment loss (bp of output), negative for a price increase.
    pub debt_overhang_investment_wedge_bps: S,
    /// NaN. Default probabilities, recovery and debt prices are absent.
    pub sticky_debt_credit_spread_bps: S,
    /// NaN without equity covariance. Zero for a deterministic positive SDF.
    pub sticky_leverage_equity_premium_bps: S,
}

/// [Gomes, Jermann & Schmid, equation (5)](https://faculty.wharton.upenn.edu/wp-content/uploads/2016/09/GJS_2016_L.pdf#page=6).
/// If the price level is 1 − d times forecast, surviving real debt
/// increases by a fraction d/(1 − d). Multiply this change by the
/// supplied marginal overhang sensitivity to get the local investment
/// loss. A nonpositive realized price leaves both changes undefined.
#[inline]
pub fn evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf<S: Real>(
    cfg: &GomesJermannSchmidStickyLeverageSdfConfig<S>,
) -> GomesJermannSchmidStickyLeverageSdfReport<S> {
    let debt = cfg.nominal_debt_to_output_ratio;
    let d = cfg.unanticipated_deflation_shock;
    let sticky = cfg.debt_maturity_stickiness;
    let sensitivity = cfg.default_overhang_sensitivity;
    let na = S::from_f64(f64::NAN);
    let change = if nonnegative(debt)
        && (0.0..=1.0).contains(&sticky.val())
        && d.val().is_finite()
        && d.val() < 1.
    {
        let price = S::one() - d;
        // The quotient keeps small surprises. The reciprocal keeps
        // derivatives when a price increase overwhelms the unit term.
        let shock = if d.val() < -1. {
            S::one() / price - S::one()
        } else {
            d / price
        };
        S::sum_products(&[(ScaledJetCoeff::from_f64(10_000.), [debt, sticky, shock])])
    } else {
        na
    };
    GomesJermannSchmidStickyLeverageSdfReport {
        real_debt_burden_surge_bps: change,
        debt_overhang_investment_wedge_bps: if change.val().is_finite() && nonnegative(sensitivity)
        {
            change * sensitivity
        } else {
            na
        },
        sticky_debt_credit_spread_bps: na,
        sticky_leverage_equity_premium_bps: if cfg.sdf_real_kernel_volatility.val() == 0. {
            S::zero()
        } else {
            na
        },
    }
}

/// Favilukis & Lin (2016, *Review of Financial Studies* 29, 148–192),
/// infrequent wage resetting and operating leverage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfConfig<S> {
    /// Calvo wage stickiness / non-resetting fraction $\mu_{\text{wage}} \in (0, 1)$ (e.g. 0.72).
    pub wage_stickiness_fraction: S,
    /// Firm labor-to-output cost share $W_t N_t / Y_t \in (0, 1)$ (e.g. 0.64).
    pub labor_cost_to_output_share: S,
    /// CES capital-labor elasticity of substitution complement $1 / \sigma_{\text{CES}}$ (e.g. 1.45).
    pub capital_labor_complementarity: S,
    /// Annual TFP volatility in output units at fixed inputs (e.g. 0.032).
    pub aggregate_tfp_volatility: S,
    /// Epstein-Zin pricing kernel market price of risk $\Lambda_M > 0$ (e.g. 0.48).
    pub sdf_market_price_of_risk: S,
}

/// Output report for [`evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfReport<S> {
    /// Local elasticity of operating profit to output.
    pub sticky_wage_operating_leverage_multiplier: S,
    /// Annual volatility of operating profit.
    pub amplified_profit_volatility: S,
    /// Sticky minus flexible wage claim, all else equal (bp per year).
    pub value_minus_growth_wage_spread_bps: S,
    /// Premium on a claim to operating profit (bp per year).
    pub sticky_wage_equity_premium_bps: S,
}

/// Local fixed-input experiment from [Favilukis & Lin, equations (4)–(5)
/// and Section 3.3](https://conference.nber.org/confer/2012/APf12/Favilukis_Lin.pdf#page=9).
/// Use constant returns and start at the competitive wage. For labor
/// share s and inverse CES elasticity u the marginal product of labor
/// has output elasticity (1 − u(1 − s))/s. Resetting a share
/// 1 − μ of the wage bill gives profit elasticity (1 − μ)u + μ/(1 − s).
/// The comparison values one-period profit claims at a common price
/// of TFP risk. The growth comparator has fully flexible wages.
#[inline]
pub fn evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf<S: Real>(
    cfg: &FavilukisLinStickyWageSdfConfig<S>,
) -> FavilukisLinStickyWageSdfReport<S> {
    let mu = cfg.wage_stickiness_fraction;
    let s = cfg.labor_cost_to_output_share;
    let u = cfg.capital_labor_complementarity;
    let sigma = cfg.aggregate_tfp_volatility;
    let price = cfg.sdf_market_price_of_risk;
    let na = S::from_f64(f64::NAN);
    let (elasticity, wedge) =
        if !(0.0..=1.0).contains(&mu.val()) || !(0.0..1.0).contains(&s.val()) || !nonnegative(u) {
            (na, na)
        } else if s.val() == 0. {
            (S::one(), S::zero())
        } else {
            let one = S::one();
            let profit = one - s;
            let unit = ScaledJetCoeff::from_f64(1.);
            let change =
                S::sum_products(&[(unit, [one, one]), (-unit, [u, one]), (unit, [u, s])]) / profit;
            ((S::one() - mu) * u + mu / profit, mu * change)
        };
    let valid_vol = nonnegative(sigma) && elasticity.val().is_finite();
    let premium = |exposure| {
        if valid_vol && price.val().is_finite() {
            S::sum_products(&[(ScaledJetCoeff::from_f64(10_000.), [price, sigma, exposure])])
        } else {
            na
        }
    };
    FavilukisLinStickyWageSdfReport {
        sticky_wage_operating_leverage_multiplier: elasticity,
        amplified_profit_volatility: if valid_vol { sigma * elasticity } else { na },
        value_minus_growth_wage_spread_bps: premium(wedge),
        sticky_wage_equity_premium_bps: premium(elasticity),
    }
}

/// Configuration for the Jermann (1998, *Journal of Monetary Economics* 41(2),
/// 257-275) production economy with internal habit formation & convex capital
/// adjustment costs SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfConfig<S> {
    /// Internal habit persistence parameter $b_{\text{habit}} \in [0, 1]$ (e.g. 0.82).
    pub habit_persistence_parameter_b: S,
    /// Inverse capital adjustment cost elasticity $1 / \xi_{\text{adj}} \ge 0$ (e.g. 4.35).
    pub capital_adjustment_curvature: S,
    /// Annualized TFP innovation volatility $\sigma_z \ge 0$ (e.g. 0.018).
    pub productivity_shock_volatility: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 0$ (e.g. 5.0).
    pub utility_curvature_tau: S,
    /// Financial leverage multiplier $\mathcal{L}_{\text{fin}} \ge 1$ (e.g. 1.65).
    pub financial_leverage_multiplier: S,
}

/// Output report for [`evaluate_jermann_habit_capital_adjustment_cost_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfReport<S> {
    /// Annualized conditional log-volatility of marginal Tobin's $q$.
    pub marginal_tobins_q_volatility: S,
    /// Annualized conditional log-volatility of the stochastic discount factor.
    pub habit_sdf_pricing_kernel_volatility: S,
    /// Annualized arithmetic mean real risk-free rate (bps).
    pub equilibrium_real_risk_free_rate_bps: S,
    /// Equilibrium levered production-economy equity risk premium (in bps/yr).
    pub production_habit_equity_premium_bps: S,
}

/// Jermann (1998), linearized internal-habit economy. The quarterly
/// calibration follows [Pfeifer's replication](https://github.com/JohannesPfeifer/DSGE_mod/blob/26c21f79e4c6a6b19b18e6330edc5b23489907a4/Jermann_1998/Jermann_1998.mod#L88-L138).
/// Both reports use annualized innovation volatilities. Rates are four
/// times the quarterly arithmetic mean. Equity is a leveraged claim on
/// marginal capital, priced with a conditionally lognormal return.
/// The paper simulates a separate stream of dividend strips.
#[inline]
pub fn evaluate_jermann_habit_capital_adjustment_cost_sdf<S: Real>(
    cfg: &JermannHabitCapitalAdjustmentSdfConfig<S>,
) -> JermannHabitCapitalAdjustmentSdfReport<S> {
    let curvature = cfg.capital_adjustment_curvature.max_val(S::zero());
    let habit = cfg
        .habit_persistence_parameter_b
        .max_val(S::zero())
        .min_val(S::one());
    let tau = positive_or(cfg.utility_curvature_tau, 1.);
    let sigma = cfg.productivity_shock_volatility.max_val(S::zero());
    let leverage = cfg.financial_leverage_multiplier.max_val(S::one());

    const G: f64 = 1.005; // gross trend growth
    const R: f64 = 1.011138; // steady-state gross return
    const BETA: f64 = G / R;
    const RHO: f64 = 0.99; // log TFP persistence
    const CAPITAL_SHARE: f64 = 0.36;
    const DEPRECIATION: f64 = 0.025;
    const INVESTMENT: f64 = G - 1. + DEPRECIATION;
    const MPK: f64 = R - 1. + DEPRECIATION;
    const OUTPUT: f64 = MPK / CAPITAL_SHARE;
    const CONSUMPTION: f64 = OUTPUT - INVESTMENT;
    const H: f64 = (1. - CAPITAL_SHARE) * MPK / R;
    const V: f64 = MPK / R;

    let one = S::one();
    let lag = habit / G;
    let lead = habit / R;
    let marginal = tau / ((one - lag) * (one - lead));
    let adj = curvature * (G / INVESTMENT);
    let a = tau * (R / CONSUMPTION) + adj;
    let b = marginal * lag * (R / CONSUMPTION);

    // In x = (1-r)(1-βr)/r the homogeneous Euler equation is
    // b x² - a x + H = 0. Factor it symmetrically to keep the two
    // stable roots even at zero habit or a conjugate pair.
    let d = 1. + BETA;
    let e = (1. - BETA) * (1. - BETA);
    let j = b * e + H;
    let s = (j * j + a * (a * e + j * (2. * d)) + b * (16. * BETA * H)).sqrt();
    let t = (a * a + b * 2. * (a * d + j + s - 2. * H)).sqrt();
    let inv =
        S::from_f64(4.) / (b * (4. * BETA) + (s + a * d + j) * (one + (b * (2. * d) + a) / t));
    let product = b * inv;
    let z = (one - product * BETA) * (1. - BETA);
    let gap = inv * (2. * H) / (z + (z * z + inv * (4. * BETA * H)).sqrt());
    let sum = one + product - gap;

    // With u = sum and v = product, (1-u+v) is gap and
    // (1-βu+β²v) is z+β*gap. These pin down consumption's
    // loadings on capital and lagged consumption.
    let cap = (z + gap * BETA) * (R / CONSUMPTION);
    let past = product * BETA;
    let delayed = past * (OUTPUT / G);
    let annuity = gap * (1. - RHO);
    let weight = marginal * (one + lead * (lag - past - RHO));
    let a0 = weight * (OUTPUT / CONSUMPTION);
    let a1 = weight * (G / CONSUMPTION) + marginal * lead * cap;
    let b0 = delayed * H / annuity + V * RHO / (1. - RHO);
    let b1 = adj * BETA + S::from_f64(H) / annuity;
    // Equate marginal utility (a0-a1*capital) to the discounted
    // capital payoff (b1*capital-b0) for a unit TFP innovation.
    let capital = (a0 + b0) / (a1 + b1);
    let sdf = (a0 * b1 - a1 * b0) / (a1 + b1);
    let q = adj * capital;
    let return_loading = q * BETA + V;

    // Forecast changes in log marginal utility have AR polynomial
    // (1-ρL)(1-sum L+product L²). The three moving average weights
    // follow from E[Δ log λ] = log q - E[log gross capital payoff].
    let q2 = adj * delayed;
    let q1 = -q - q2;
    let f1 = q1 - (q2 - q * (product + sum * RHO)) * BETA - delayed * H + sum * (V * RHO);
    let f2 = q2 - q * product * (BETA * RHO) - product * (V * RHO);
    // Use f(1) = sdf*annuity instead of differencing the three weights.
    // Yule-Walker reflection coefficients give the stationary variance.
    // Compute their complements directly for persistent productivity.
    let k3 = product * RHO;
    let s3 = (one - k3) * (one + k3);
    let gap2 = (one - product) * ((one - k3) * (1. - RHO) + gap * RHO) / s3;
    let plus2 = S::from_f64(2.) - gap2;
    let gap1 = annuity / ((one - k3) * plus2);
    let s1 = gap1 * (S::from_f64(2.) - gap1);
    let weight0 = sdf * annuity - f1 * gap1 - f2 * s1 * plus2;
    let weight1 = f1 + (one - gap1) * plus2 * f2;
    let forecast_variance =
        ((weight0 * weight0 / s1 + weight1 * weight1) / (gap2 * plus2) + f2 * f2) / s3;

    let quarterly = sigma * 0.5;
    let risk_free_adjustment = (forecast_variance - sdf * sdf) * quarterly * quarterly * 0.5;
    let premium = (return_loading * quarterly * sdf * quarterly).exp_m1();
    JermannHabitCapitalAdjustmentSdfReport {
        marginal_tobins_q_volatility: q * sigma,
        habit_sdf_pricing_kernel_volatility: sdf.abs() * sigma,
        equilibrium_real_risk_free_rate_bps: (risk_free_adjustment.exp_m1() * R + (R - 1.))
            * 40_000.,
        production_habit_equity_premium_bps: leverage
            * premium
            * risk_free_adjustment.exp()
            * (40_000. * R),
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

/// Two-trigger interpolation of [Kogan's bounded investment mechanism](https://web.mit.edu/lkogan2/www/Papers/FinalVersion_JFE2.pdf#page=16).
/// The paper has a single switching point. Here the two specified
/// triggers bound a logistic transition. Use $0<Q_{min}<1<Q_{max}$.
/// The constrained branch applies at each boundary.
#[inline]
pub fn evaluate_kogan_real_investment_irreversibility_production_sdf<S: Real>(
    cfg: &KoganIrreversibleInvestmentSdfConfig<S>,
) -> KoganIrreversibleInvestmentSdfReport<S> {
    let q = cfg.tobins_q_ratio;
    let lower = cfg.lower_irreversibility_boundary_q;
    let upper = cfg.upper_investment_trigger_q;
    let inv_share = if q.val() <= lower.val() {
        S::zero()
    } else if q.val() >= upper.val() {
        S::one()
    } else {
        let centered = ((q - lower) - (upper - q)) / (upper - lower);
        centered.tanh() * (0.5 / 1_f64.tanh()) + 0.5
    };
    let i_opt = cfg.max_investment_capacity_rate * inv_share;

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

/// Two-sector habit illustration with fixed leverage 1.65.
/// Enter log consumption growth $g_c$ satisfying $b\exp(-g_c)<1$.
#[inline]
pub fn evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf<S: Real>(
    cfg: &BoldrinChristianoFisherHabitConfig<S>,
) -> BoldrinChristianoFisherHabitReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let b = cfg.habit_persistence_b.max_val(S::zero()).min_val(S::one());
    let xi = cfg.intersectoral_immobility.max_val(S::zero());
    let sig_z = cfg.productivity_shock_volatility.max_val(S::zero());
    let gc = cfg.consumption_growth_rate;
    let beta = positive_or(cfg.time_discount_factor, 0.90).min_val(S::one());

    let b_disc = b * (-gc).exp();
    let surplus = (-b).mul_add((-gc).exp_m1(), S::one() - b);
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
    /// Present value of fixed operating costs relative to assets in place (e.g., `0.34`).
    pub operating_fixed_cost_ratio: S,
    /// Value of expansion options relative to total firm value (e.g., `0.24`).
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

/// Combine the operating-levered asset beta with the expansion option
/// beta by value share. The fixed-cost ratio can range from zero to
/// 0.85 and the option value share from zero to one.
#[inline]
pub fn evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf<S: Real>(
    cfg: &CarlsonFisherGiammarinoLeverageConfig<S>,
) -> CarlsonFisherGiammarinoLeverageReport<S> {
    let beta_a = cfg.unlevered_asset_beta;
    let f_ratio = cfg
        .operating_fixed_cost_ratio
        .max_val(S::zero())
        .min_val(S::from_f64(0.85));
    let go_share = cfg
        .growth_option_value_share
        .max_val(S::zero())
        .min_val(S::one());
    let eta_go = cfg.growth_option_elasticity.max_val(S::one());
    let lam_m = cfg.aggregate_market_risk_premium;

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
    /// Posterior mean log productivity gain of the new technology (e.g., `0.032`).
    pub posterior_productivity_mean: S,
    /// Posterior learning uncertainty variance $\hat{\sigma}_{\psi,t}^2 > 0$ about new-technology productivity (e.g., `0.018`).
    pub learning_uncertainty_variance: S,
    /// Adoption share between zero and one (e.g., `0.42`).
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
    /// Systematic beta relative to the old economy. Requires positive old-economy variance.
    pub adoption_systematic_beta: S,
    /// Total return volatility of new-technology stocks including Bayesian learning revisions.
    pub new_technology_return_volatility: S,
    /// Equilibrium expected excess return (in basis points) as idiosyncratic learning risk turns systematic.
    pub adoption_equilibrium_risk_premium_bps: S,
}

/// Discount-channel illustration of [Pástor & Veronesi, p. 1464](https://people.duke.edu/~rampini/PastorVeronesi2009.pdf#page=14).
/// Beta regresses new returns on old. Both have the same fundamental
/// shock and share discount news with loadings $\sqrt{14}w$ and $w$,
/// respectively. Only the new firm bears independent private news with
/// loading $\sqrt{14}$. Both news variances equal the supplied learning
/// variance. The factor 14 is illustrative. For one-period log cash
/// growth with mean $\hat\psi$, Gaussian pricing in risk-free units
/// gives $\log(M/B)=\hat\psi+V_{new}/2-\gamma\,Cov(new,old)$.
/// The premium is the corresponding annualized instantaneous drift.
#[inline]
pub fn evaluate_pastor_veronesi_technological_revolution_adoption_sdf<S: Real>(
    cfg: &PastorVeronesiTechnologicalConfig<S>,
) -> PastorVeronesiTechnologicalReport<S> {
    let learning = cfg.learning_uncertainty_variance.max_val(S::zero());
    let adoption = cfg
        .economy_adoption_share
        .max_val(S::zero())
        .min_val(S::one());
    let gamma = cfg.risk_aversion_gamma.max_val(S::zero());
    let sigma = cfg.fundamental_volatility.max_val(S::zero());
    let fundamental = sigma * sigma;
    let shared = adoption * adoption * learning;
    let old_variance = fundamental + shared;
    let new_variance = fundamental + (learning + shared) * 14.;
    let covariance = fundamental + shared * 14_f64.sqrt();
    let premium = gamma * covariance;
    let log_value = cfg.posterior_productivity_mean + new_variance * 0.5 - premium;

    PastorVeronesiTechnologicalReport {
        new_economy_market_to_book: log_value.exp(),
        adoption_systematic_beta: covariance / old_variance,
        new_technology_return_volatility: new_variance.sqrt(),
        adoption_equilibrium_risk_premium_bps: premium * 10_000.,
    }
}

/// Input configuration for the Kogan, Papanikolaou & Stoffman (2020) technological
/// innovation, creative destruction, and cohort consumption inequality SDF model (`evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf`).
///
/// Reference: Kogan, L., Papanikolaou, D., & Stoffman, N. (2020), "Left Behind: Creative
/// Destruction, Inequality, and the Stock Market," *Journal of Political Economy* 128(3), 855–906.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouStoffmanTechConfig<S: Real> {
    /// Embodied frontier innovation arrival intensity $\lambda_{\text{innov}} > 0$ (e.g., `0.18`).
    pub frontier_innovation_arrival_rate: S,
    /// Incumbent human-capital and asset displacement share $\delta_{\text{disp}} \in (0.05, 0.80)$ (e.g., `0.26`).
    pub incumbent_displacement_share: S,
    /// Growth-option share of firm value between zero and one (e.g., `0.62`).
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

/// Two independent shocks illustrate [Kogan, Papanikolaou & Stoffman's
/// displacement channel](https://dimitris-papanikolaou.github.io/website/assets/papers/KPS_GE.pdf#page=22).
/// Firms have unit diffusive exposure. Per innovation, installed capital
/// loses $0.38\delta$ and growth options gain 35% of this amount.
/// The SDF loads on the household loss $\gamma\delta$. Return premia
/// scale with Poisson intensity. The square-root price quote at zero
/// intensity and zero total volatility use inactive tangents.
#[inline]
pub fn evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf<S: Real>(
    cfg: &KoganPapanikolaouStoffmanTechConfig<S>,
) -> KoganPapanikolaouStoffmanTechReport<S> {
    let rate = cfg.frontier_innovation_arrival_rate.max_val(S::zero());
    let loss = cfg
        .incumbent_displacement_share
        .max_val(S::zero())
        .min_val(S::one());
    let share = cfg
        .firm_growth_option_share
        .max_val(S::zero())
        .min_val(S::one());
    let gamma = cfg.stockholder_risk_aversion.max_val(S::zero());
    let sigma = cfg.aggregate_output_volatility.max_val(S::zero());

    let (price, premium) = innovation_prices(rate, gamma * loss);
    let installed = loss * 0.38 * premium;
    let spread = installed * 1.35;
    let firm = gamma * sigma * sigma + installed - share * spread;
    let variance = sigma * sigma + loss * loss * rate;
    let volatility = if variance.val() == 0. {
        S::zero()
    } else {
        gamma * variance.sqrt()
    };
    KoganPapanikolaouStoffmanTechReport {
        negative_innovation_risk_price: price,
        value_minus_growth_displacement_bps: spread * 10_000.,
        firm_equilibrium_risk_premium_bps: firm * 10_000.,
        implied_sdf_volatility: volatility,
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
    /// Market value of intangibles per unit of physical capital at replacement cost (e.g., `0.58`).
    pub intangible_capital_ratio: S,
    /// Obsolescence affects future stocks. The supplied value is already current.
    pub intangible_obsolescence_rate: S,
    /// Aggregate stochastic discount factor volatility $\sigma_M > 0$ (e.g., `0.35`).
    pub sdf_pricing_kernel_volatility: S,
}

/// Output report for [`evaluate_hall_capital_accumulation_intangible_tobin_q_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HallCapitalAccumulationIntangibleReport<S: Real> {
    /// Physical capital marginal Tobin's $q_{\text{phys}} = 1 + \alpha_K (I_t/K_t - \delta_K)$.
    pub physical_marginal_tobin_q: S,
    /// Measured securities value divided by physical capital at replacement cost.
    pub intangible_augmented_average_q: S,
    /// Intangible capital valuation share of total corporate market value.
    pub intangible_market_value_share: S,
    /// NaN without return covariance. Zero for a deterministic positive SDF.
    pub hall_equilibrium_equity_premium_bps: S,
}

/// [Hall (2001), equations (5), (10) and (14)](https://web.stanford.edu/~rehall/SMCA-AER-Dec-2001.pdf#page=4).
/// Physical q follows the specified adjustment cost on net investment.
/// The market value of unmeasured capital enters once. The SDF's
/// volatility cannot recover its covariance with securities returns.
#[inline]
pub fn evaluate_hall_capital_accumulation_intangible_tobin_q_sdf<S: Real>(
    cfg: &HallCapitalAccumulationIntangibleConfig<S>,
) -> HallCapitalAccumulationIntangibleReport<S> {
    let alpha = cfg.physical_adjustment_cost_alpha;
    let growth = cfg.net_physical_investment_rate;
    let e = cfg.intangible_capital_ratio;
    let na = S::from_f64(f64::NAN);
    let physical = if nonnegative(alpha) && growth.val().is_finite() {
        alpha.mul_add(growth, S::one())
    } else {
        na
    };
    let total = if nonnegative(e) && physical.val().is_finite() {
        physical + e
    } else {
        na
    };
    let share = if physical.val() >= 0. && total.val() > 0. {
        if total.val().is_finite() {
            e / total
        } else {
            // The individual values can be finite even if their sum overflows.
            (e * 0.5) / (physical * 0.5 + e * 0.5)
        }
    } else {
        na
    };
    HallCapitalAccumulationIntangibleReport {
        physical_marginal_tobin_q: physical,
        intangible_augmented_average_q: total,
        intangible_market_value_share: share,
        hall_equilibrium_equity_premium_bps: if cfg.sdf_pricing_kernel_volatility.val() == 0. {
            S::zero()
        } else {
            na
        },
    }
}

/// Input specification for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
///
/// Reference: Jermann, U. J. (1998), "Asset Pricing in Production Economies",
/// *Journal of Monetary Economics*, 41(2), 257–275.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfSpec<S: Real> {
    /// Capital adjustment cost curvature $1 / \xi_{\text{adj}} \ge 0$ (inverse elasticity of investment-to-capital).
    pub capital_adjustment_curvature: S,
    /// Internal habit persistence parameter $b_{\text{habit}} \in [0, 1]$.
    pub habit_persistence_parameter: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 0$.
    pub utility_curvature_tau: S,
    /// Annualized TFP innovation volatility $\sigma_z \ge 0$.
    pub tfp_shock_volatility: S,
    /// Financial leverage multiplier $\lambda_{\text{lev}} \ge 1$.
    pub equity_leverage_multiplier: S,
}

/// Output metrics for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfMetrics<S: Real> {
    /// Annualized conditional log-volatility of marginal Tobin's $q$.
    pub marginal_tobin_q_volatility: S,
    /// Production-economy equilibrium equity risk premium (% annualized).
    pub production_equity_risk_premium_pct: S,
    /// Equilibrium real risk-free rate (% annualized).
    pub equilibrium_real_risk_free_rate_pct: S,
    /// Product of habit persistence, adjustment curvature and utility curvature.
    pub joint_habit_adjustment_friction_index: S,
}

/// Same production economy as [`evaluate_jermann_habit_capital_adjustment_cost_sdf`].
/// Returns are expressed in percentage points.
#[inline]
pub fn evaluate_jermann_production_capital_adjustment_habit_sdf<S: Real>(
    spec: &JermannProductionCapitalAdjustmentSdfSpec<S>,
) -> JermannProductionCapitalAdjustmentSdfMetrics<S> {
    let report = evaluate_jermann_habit_capital_adjustment_cost_sdf(
        &JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: spec.habit_persistence_parameter,
            capital_adjustment_curvature: spec.capital_adjustment_curvature,
            productivity_shock_volatility: spec.tfp_shock_volatility,
            utility_curvature_tau: spec.utility_curvature_tau,
            financial_leverage_multiplier: spec.equity_leverage_multiplier,
        },
    );
    let friction = spec
        .habit_persistence_parameter
        .max_val(S::zero())
        .min_val(S::one())
        * spec.capital_adjustment_curvature.max_val(S::zero())
        * positive_or(spec.utility_curvature_tau, 1.);
    JermannProductionCapitalAdjustmentSdfMetrics {
        marginal_tobin_q_volatility: report.marginal_tobins_q_volatility,
        production_equity_risk_premium_pct: report.production_habit_equity_premium_bps / 100.,
        equilibrium_real_risk_free_rate_pct: report.equilibrium_real_risk_free_rate_bps / 100.,
        joint_habit_adjustment_friction_index: friction,
    }
}
