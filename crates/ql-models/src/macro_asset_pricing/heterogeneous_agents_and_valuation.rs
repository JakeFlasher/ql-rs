//! Heterogeneous-agent incomplete-market SDFs, limited participation, and equity/cash-flow
//! valuation, predictability (cay, CAPE, ICAPM betas, dividend strips), and discrete barrier pricing.

use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub down_barrier_h: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
    pub maturity_years: T,
    pub monitoring_steps_m: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadieGlassermanKouDiscreteBarrierReport<T: Real = f64> {
    pub shifted_effective_barrier: T,
    pub continuous_down_and_out_call: T,
    pub discrete_bgk_down_and_out_call: T,
    pub continuity_correction_price_uplift: T,
    pub continuous_lookback_call: T,
    pub discrete_bgk_lookback_call: T,
}

#[derive(Clone, Copy)]
struct BroadieGlassermanKouBsInputs<T: Real> {
    s: T,
    k: T,
    r: T,
    q: T,
    sig: T,
    mat: T,
    sqrt_mat: T,
    df_q: T,
    df_r: T,
}

fn evaluate_broadie_glasserman_kou_discrete_barrier_lookback_bs_call_generic_shared<T: Real>(
    inputs: &BroadieGlassermanKouBsInputs<T>,
    s: T,
    k: T,
) -> T {
    let st = (inputs.sig * inputs.sqrt_mat).max_val(T::from_f64(1e-6));
    let d1 = ((s / k).ln()
        + (inputs.r - inputs.q + T::from_f64(0.5) * inputs.sig * inputs.sig) * inputs.mat)
        / st;
    let d2 = d1 - st;
    s * inputs.df_q * norm_cdf(d1) - k * inputs.df_r * norm_cdf(d2)
}

fn evaluate_broadie_glasserman_kou_discrete_barrier_lookback_down_and_out_call<T: Real>(
    inputs: &BroadieGlassermanKouBsInputs<T>,
    b: T,
    c_bs: T,
) -> T {
    let sig2 = (inputs.sig * inputs.sig).max_val(T::from_f64(1e-6));
    let lam = (inputs.r - inputs.q - T::from_f64(0.5) * sig2) / sig2;
    let refl_s = (b * b) / inputs.s;
    let factor = ((b / inputs.s).ln() * T::from_f64(2.0) * lam).exp();
    let c_refl = evaluate_broadie_glasserman_kou_discrete_barrier_lookback_bs_call_generic_shared(
        inputs, refl_s, inputs.k,
    );
    (c_bs - factor * c_refl).max_val(T::from_f64(1e-6))
}

pub fn evaluate_broadie_glasserman_kou_discrete_barrier_lookback<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierReport<T> {
    let beta1 = T::from_f64(0.582_597_157_939_010_7);
    let s = spec.spot_price.max_val(T::from_f64(1e-4));
    let k = spec.strike_price.max_val(T::from_f64(1e-4));
    let h_bar = spec.down_barrier_h.max_val(T::from_f64(1e-4));
    let sig = spec.volatility.max_val(T::from_f64(0.01));
    let mat = spec.maturity_years.max_val(T::from_f64(1e-4));
    let m_steps = spec.monitoring_steps_m.max_val(T::from_f64(1.0));
    let dt = mat / m_steps;
    let shift = (-beta1 * sig * dt.sqrt()).exp();
    let h_eff = h_bar * shift;
    let sqrt_mat = mat.sqrt();
    let df_q = (-spec.dividend_yield * mat).exp();
    let df_r = (-spec.risk_free_rate * mat).exp();
    let bs_inputs = BroadieGlassermanKouBsInputs {
        s,
        k,
        r: spec.risk_free_rate,
        q: spec.dividend_yield,
        sig,
        mat,
        sqrt_mat,
        df_q,
        df_r,
    };
    let c_bs = evaluate_broadie_glasserman_kou_discrete_barrier_lookback_bs_call_generic_shared(
        &bs_inputs, s, k,
    );

    let c_cont = evaluate_broadie_glasserman_kou_discrete_barrier_lookback_down_and_out_call(
        &bs_inputs, h_bar, c_bs,
    );
    let c_disc = evaluate_broadie_glasserman_kou_discrete_barrier_lookback_down_and_out_call(
        &bs_inputs, h_eff, c_bs,
    );

    let atm_call = evaluate_broadie_glasserman_kou_discrete_barrier_lookback_bs_call_generic_shared(
        &bs_inputs, s, s,
    );
    let lb_cont = atm_call + T::from_f64(0.5) * s * sig * sqrt_mat;
    let lb_disc = shift * lb_cont + (T::one() - shift) * atm_call;

    BroadieGlassermanKouDiscreteBarrierReport {
        shifted_effective_barrier: h_eff,
        continuous_down_and_out_call: c_cont,
        discrete_bgk_down_and_out_call: c_disc,
        continuity_correction_price_uplift: c_disc - c_cont,
        continuous_lookback_call: lb_cont,
        discrete_bgk_lookback_call: lb_disc,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OhlsonPenmanLinearInfoDynamicsSpec<T: Real = f64> {
    pub current_book_value_bt: T,
    pub current_earnings_xt: T,
    pub current_dividends_dt: T,
    pub other_information_shock_nu: T,
    pub cost_of_equity_re: T,
    pub abnormal_earnings_persistence_omega: T,
    pub other_info_persistence_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OhlsonPenmanLinearInfoDynamicsReport<T: Real = f64> {
    pub prior_clean_surplus_book_value: T,
    pub current_abnormal_earnings: T,
    pub abnormal_earnings_multiplier_alpha1: T,
    pub other_information_multiplier_alpha2: T,
    pub earnings_valuation_weight_k: T,
    pub lid_intrinsic_equity_value: T,
    pub weighted_earnings_book_value: T,
    pub ohlson_weighted_book_earnings_error: T,
    pub implied_price_to_book_ratio: T,
}

pub fn evaluate_ohlson_penman_linear_information_dynamics<T: Real>(
    spec: &OhlsonPenmanLinearInfoDynamicsSpec<T>,
) -> OhlsonPenmanLinearInfoDynamicsReport<T> {
    let bt = spec.current_book_value_bt.max_val(T::from_f64(1e-4));
    let xt = spec.current_earnings_xt;
    let dt = spec.current_dividends_dt;
    let nu = spec.other_information_shock_nu;
    let re = spec.cost_of_equity_re.max_val(T::from_f64(1e-4));
    let big_r = T::one() + re;
    let omega = spec.abnormal_earnings_persistence_omega;
    let gamma = spec.other_info_persistence_gamma;

    let b_tm1 = bt + dt - xt;
    let x_a = xt - re * b_tm1;

    let r_m_om = (big_r - omega).max_val(T::from_f64(1e-6));
    let r_m_gm = (big_r - gamma).max_val(T::from_f64(1e-6));
    let alpha1 = omega / r_m_om;
    let alpha2 = big_r / (r_m_om * r_m_gm);
    let k_wt = re * alpha1;
    let phi = big_r / re;

    let v_lid = bt + alpha1 * x_a + alpha2 * nu;
    let v_weighted = k_wt * (phi * xt - dt) + (T::one() - k_wt) * bt + alpha2 * nu;
    let d_eq = v_lid - v_weighted;
    let eq_err = (d_eq * d_eq + T::from_f64(1e-30)).sqrt();

    OhlsonPenmanLinearInfoDynamicsReport {
        prior_clean_surplus_book_value: b_tm1,
        current_abnormal_earnings: x_a,
        abnormal_earnings_multiplier_alpha1: alpha1,
        other_information_multiplier_alpha2: alpha2,
        earnings_valuation_weight_k: k_wt,
        lid_intrinsic_equity_value: v_lid,
        weighted_earnings_book_value: v_weighted,
        ohlson_weighted_book_earnings_error: eq_err,
        implied_price_to_book_ratio: v_lid / bt,
    }
}

// Lettau & Ludvigson (2001, J. Finance) & Cochrane (2005, Ch. 20) Cointegrated
// Consumption-Wealth Ratio (cay), Human-Capital Labor Share & Conditional Equity Premium Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayForecastSpec<T: Real = f64> {
    pub log_consumption_c: T,
    pub log_asset_wealth_a: T,
    pub log_labor_income_y: T,
    pub asset_wealth_cointegrating_share_omega: T,
    pub unconditional_equity_premium_gamma0: T,
    pub cay_predictive_slope_beta_cay: T,
    pub conditional_market_volatility_sigma_m: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayForecastReport<T: Real = f64> {
    pub human_capital_cointegrating_share: T,
    pub cointegrating_residual_cay: T,
    pub forecasted_annual_equity_risk_premium: T,
    pub conditional_market_sharpe_ratio: T,
    pub kelly_optimal_equity_allocation: T,
}

pub fn evaluate_lettau_ludvigson_cay_consumption_wealth_forecast<T: Real>(
    spec: &LettauLudvigsonCayForecastSpec<T>,
) -> LettauLudvigsonCayForecastReport<T> {
    let c = spec.log_consumption_c;
    let a = spec.log_asset_wealth_a;
    let y = spec.log_labor_income_y;
    let omega = spec
        .asset_wealth_cointegrating_share_omega
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let gam0 = spec.unconditional_equity_premium_gamma0;
    let beta_cay = spec.cay_predictive_slope_beta_cay;
    let sig_m = spec
        .conditional_market_volatility_sigma_m
        .max_val(T::from_f64(0.05));

    let human_share = T::one() - omega;
    // Lettau & Ludvigson (2001, Eq. 6): cay_t = c_t - omega * a_t - (1 - omega) * y_t:
    let cay = c - omega * a - human_share * y;

    // Predictive regression for next-year excess stock market return:
    let erp = gam0 + beta_cay * cay;
    let cond_sr = erp / sig_m;
    let kelly_w = erp / (sig_m * sig_m * T::from_f64(3.0));

    LettauLudvigsonCayForecastReport {
        human_capital_cointegrating_share: human_share,
        cointegrating_residual_cay: cay,
        forecasted_annual_equity_risk_premium: erp,
        conditional_market_sharpe_ratio: cond_sr,
        kelly_optimal_equity_allocation: kelly_w,
    }
}

// Shiller (1981, AER), Campbell & Shiller (1988, RFS; 1998, J. Portfolio Management)
// & Ilmanen (2011, Expected Returns, Ch. 8) Cyclically Adjusted Price-to-Earnings (CAPE),
// Excess CAPE Yield (ECY) & Mean-Reverting Valuation Multiple Return Forecast Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellShillerCapeExcessYieldSpec<T: Real = f64> {
    pub real_equity_index_price_p: T,
    pub ten_year_real_average_earnings_e10: T,
    pub historical_mean_log_cape: T,
    pub annual_valuation_reversion_speed_phi: T,
    pub expected_real_earnings_growth_g: T,
    pub dividend_payout_ratio_d: T,
    pub ten_year_real_bond_yield_y10: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellShillerCapeExcessYieldReport<T: Real = f64> {
    pub cyclically_adjusted_pe_cape: T,
    pub cyclically_adjusted_earnings_yield_caey: T,
    pub shiller_excess_cape_yield_ecy: T,
    pub valuation_reversion_annual_drag: T,
    pub expected_annualized_real_equity_return: T,
    pub implied_ten_year_equity_risk_premium: T,
}

pub fn evaluate_campbell_shiller_cape_excess_yield_forecast<T: Real>(
    spec: &CampbellShillerCapeExcessYieldSpec<T>,
) -> CampbellShillerCapeExcessYieldReport<T> {
    let p = spec.real_equity_index_price_p.max_val(T::from_f64(1.0));
    let e10 = spec
        .ten_year_real_average_earnings_e10
        .max_val(T::from_f64(0.1));
    let mu_log_cape = spec.historical_mean_log_cape;
    let phi = spec
        .annual_valuation_reversion_speed_phi
        .max_val(T::from_f64(1e-3));
    let g = spec.expected_real_earnings_growth_g;
    let d_pay = spec
        .dividend_payout_ratio_d
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let y10 = spec.ten_year_real_bond_yield_y10;

    let cape = p / e10;
    let caey = e10 / p;
    let ecy = caey - y10;

    let val_drag = -phi * (cape.ln() - mu_log_cape);
    let exp_real_ret = d_pay * caey + g + val_drag;
    let erp_10 = exp_real_ret - y10;

    CampbellShillerCapeExcessYieldReport {
        cyclically_adjusted_pe_cape: cape,
        cyclically_adjusted_earnings_yield_caey: caey,
        shiller_excess_cape_yield_ecy: ecy,
        valuation_reversion_annual_drag: val_drag,
        expected_annualized_real_equity_return: exp_real_ret,
        implied_ten_year_equity_risk_premium: erp_10,
    }
}

/// Input specification for the Lettau & Ludvigson (2001, *Journal of Finance* 56(3),
/// *"Consumption, Aggregate Wealth, and Expected Stock Returns"*; 2001b, *JPE* 109(6))
/// cointegrating consumption–wealth ratio ($\text{cay}_t$) conditional CCAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayConditionalRiskPremiumSpec<T: Real> {
    /// Standardized log aggregate consumption $c_t$ (e.g., $10.24$).
    pub log_consumption_c: T,
    /// Standardized log household financial asset wealth $a_t$ (e.g., $10.05$).
    pub log_asset_wealth_a: T,
    /// Standardized log labor income $y_t$ (e.g., $10.28$).
    pub log_labor_income_y: T,
    /// Cointegrating asset-wealth share $\omega_a \in (0, 1)$ (e.g., $0.32$).
    pub asset_wealth_cointegration_share_omega: T,
    /// Baseline unconditional relative risk aversion $\gamma_0 > 0$ (e.g., $12.0$).
    pub baseline_risk_aversion_gamma0: T,
    /// Conditioning sensitivity $\gamma_1 > 0$ of risk aversion to $\text{cay}_t$ (e.g., $185.0$).
    pub cay_conditioning_sensitivity_gamma1: T,
    /// Annualized aggregate consumption growth volatility $\sigma_c > 0$ (e.g., $0.018$).
    pub consumption_volatility_sigma_c: T,
    /// Annualized equity market return volatility $\sigma_m > 0$ (e.g., $0.165$).
    pub equity_return_volatility_sigma_m: T,
}

/// Analytics returned by [`evaluate_lettau_ludvigson_cay_conditional_equity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauLudvigsonCayConditionalRiskPremiumAnalytics<T: Real> {
    /// Cointegrating consumption-wealth residual $\text{cay}_t = c_t - \omega_a a_t - (1 - \omega_a) y_t$.
    pub cointegrating_residual_cay: T,
    /// Time-varying effective relative risk aversion $\gamma_{\text{eff}}(\text{cay}_t) = \gamma_0 + \gamma_1\text{cay}_t$.
    pub conditional_effective_risk_aversion: T,
    /// Conditional expected equity risk premium $\mathbb{E}_t[R_{m,t+1} - R_{f,t}]$.
    pub conditional_equity_risk_premium: T,
    /// Conditional equity market Sharpe ratio $SR_t(\text{cay}_t) = \mathbb{E}_t[R_{m,t+1} - R_{f,t}] / \sigma_m$.
    pub conditional_sharpe_ratio: T,
}

/// Evaluates the Lettau & Ludvigson (2001, Eq. 6; 2001b, Eq. 8) cointegrating residual
/// $\text{cay}_t = c_t - \omega_a a_t - (1 - \omega_a) y_t$, conditional effective risk
/// aversion $\gamma_{\text{eff}}(\text{cay}_t) = \gamma_0 + \gamma_1\text{cay}_t$, and
/// conditional CCAPM equity risk premium.
pub fn evaluate_lettau_ludvigson_cay_conditional_equity_premium<T: Real>(
    spec: &LettauLudvigsonCayConditionalRiskPremiumSpec<T>,
) -> LettauLudvigsonCayConditionalRiskPremiumAnalytics<T> {
    let c_t = spec.log_consumption_c;
    let a_t = spec.log_asset_wealth_a;
    let y_t = spec.log_labor_income_y;
    let omega = spec.asset_wealth_cointegration_share_omega;
    let gam0 = spec.baseline_risk_aversion_gamma0;
    let gam1 = spec.cay_conditioning_sensitivity_gamma1;
    let sig_c = spec.consumption_volatility_sigma_c;
    let sig_m = spec.equity_return_volatility_sigma_m;

    let cay = c_t - omega * a_t - (T::one() - omega) * y_t;
    let gam_eff = gam0 + gam1 * cay;
    let rho_cm = T::from_f64(0.65);
    let erp = gam_eff * rho_cm * sig_c * sig_m + T::from_f64(0.5) * sig_m * sig_m * cay;
    let sr = erp / sig_m;

    LettauLudvigsonCayConditionalRiskPremiumAnalytics {
        cointegrating_residual_cay: cay,
        conditional_effective_risk_aversion: gam_eff,
        conditional_equity_risk_premium: erp,
        conditional_sharpe_ratio: sr,
    }
}

/// Input specification for the Campbell & Vuolteenaho (2004, *American Economic
/// Review* 94(5)) Bad Beta (Cash-Flow News $\beta_{i,CF}$) vs. Good Beta
/// (Discount-Rate News $\beta_{i,DR}$) Intertemporal ICAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmSpec<T: Real> {
    /// Covariance of asset return with market cash-flow news $\text{Cov}_t(r_{i,t+1}, N_{CF,t+1})$.
    pub cash_flow_news_covariance_cov_cf: T,
    /// Covariance of asset return with negative market discount-rate news $\text{Cov}_t(r_{i,t+1}, -N_{DR,t+1})$.
    pub discount_rate_news_covariance_cov_dr: T,
    /// Total market return variance $\sigma_M^2 = \text{Var}_t(r_{M,t+1}) > 0$.
    pub market_return_variance_var_m: T,
    /// Representative investor relative risk aversion $\gamma > 1$.
    pub investor_relative_risk_aversion_gamma: T,
    /// Campbell-Shiller log-linearization discount factor $\rho \in (0,1)$.
    pub log_linearization_discount_rho: T,
    /// Expected-return VAR(1) persistence coefficient $\phi_{\text{VAR}} \in (0,1)$.
    pub return_forecasting_var_persistence_phi: T,
    /// Small-value funding constraint sensitivity $\xi_{\text{size}}$.
    pub idiosyncratic_alpha_adjustment_xi: T,
}

/// Analytics returned by [`evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T: Real> {
    /// Bad beta (cash-flow news beta) $\beta_{i,CF}$.
    pub bad_cash_flow_beta_cf: T,
    /// Good beta (discount-rate news beta) $\beta_{i,DR}$.
    pub good_discount_rate_beta_dr: T,
    /// Total CAPM market beta $\beta_{i,M} = \beta_{i,CF} + \beta_{i,DR}$.
    pub total_capm_beta_m: T,
    /// Two-beta ICAPM required excess equity return $\mathbb{E}_t[R_{i,t+1}^e]$.
    pub icapm_two_beta_required_risk_premium: T,
    /// Single-beta CAPM pricing error (value-minus-growth alpha) $\alpha_{i,\text{CAPM}}$.
    pub single_beta_capm_value_alpha: T,
}

/// Evaluates the Campbell & Vuolteenaho (2004, *AER* 94(5)) two-beta ICAPM
/// decomposing total CAPM beta into "bad" cash-flow news beta $\beta_{i,CF}$
/// (priced at $\gamma \sigma_M^2$) and "good" discount-rate news beta $\beta_{i,DR}$
/// (priced at $\sigma_M^2$).
pub fn evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm<T: Real>(
    spec: &CampbellVuolteenahoBadGoodBetaIcapmSpec<T>,
) -> CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T> {
    let one = T::one();
    let var_m = spec.market_return_variance_var_m.max_val(T::from_f64(1e-5));
    let gamma = spec
        .investor_relative_risk_aversion_gamma
        .max_val(T::from_f64(1.05));
    let rho = spec
        .log_linearization_discount_rho
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(0.5));
    let phi = spec
        .return_forecasting_var_persistence_phi
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(0.1));

    let beta_cf = spec.cash_flow_news_covariance_cov_cf / var_m;
    let beta_dr = spec.discount_rate_news_covariance_cov_dr / var_m;
    let beta_m = beta_cf + beta_dr;

    let lam_dr = (rho * phi) / (one - rho * phi);
    let tilt = spec.idiosyncratic_alpha_adjustment_xi * (beta_cf - beta_dr / gamma);

    let req_rp =
        gamma * var_m * beta_cf + var_m * (one + T::from_f64(0.1) * lam_dr) * beta_dr + tilt;
    let capm_alpha = (gamma - one) * var_m * (beta_cf - beta_m / (one + lam_dr)) + tilt;

    CampbellVuolteenahoBadGoodBetaIcapmAnalytics {
        bad_cash_flow_beta_cf: beta_cf,
        good_discount_rate_beta_dr: beta_dr,
        total_capm_beta_m: beta_m,
        icapm_two_beta_required_risk_premium: req_rp,
        single_beta_capm_value_alpha: capm_alpha,
    }
}

/// Input specification for the Constantinides & Duffie (1996, *Journal of
/// Political Economy* 104(2), 219–240, "Asset Pricing with Heterogeneous
/// Consumers") Countercyclical Idiosyncratic Income Variance Incomplete-Markets
/// SDF Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesDuffieHeterogeneousSdfSpec<T: Real> {
    /// Subjective time discount factor $\beta \in (0, 1)$.
    pub subjective_discount_factor_beta: T,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Aggregate log consumption growth $\Delta c_{t+1} = \ln(C_{t+1}/C_t)$.
    pub aggregate_consumption_growth_dc: T,
    /// Baseline cross-sectional variance of permanent idiosyncratic income shocks $y_0^2 > 0$.
    pub baseline_idiosyncratic_variance_y02: T,
    /// Countercyclical sensitivity of idiosyncratic variance to negative consumption shocks $b_{\text{cd}} > 0$.
    pub countercyclical_variance_slope_b: T,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub aggregate_consumption_volatility_sigma_c: T,
}

/// Analytics returned by [`evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesDuffieHeterogeneousSdfAnalytics<T: Real> {
    /// Realized cross-sectional idiosyncratic income variance $y_{t+1}^2$.
    pub realized_idiosyncratic_variance_y2: T,
    /// Heterogeneous-agent Stochastic Discount Factor $M_{t+1}^{\text{CD}}$.
    pub constantinides_duffie_sdf: T,
    /// Incomplete-markets precautionary savings interest-rate compression $\Delta r_f^{\text{CD}}$.
    pub precautionary_rate_compression: T,
    /// Implied heterogeneous-agent equity risk premium $\text{ERP}^{\text{CD}}$.
    pub implied_heterogeneous_equity_premium: T,
}

/// Evaluates the Constantinides & Duffie (1996, *JPE* 104(2)) no-trade
/// equilibrium Stochastic Discount Factor with uninsurable permanent
/// idiosyncratic consumption shocks whose cross-sectional variance
/// $y_{t+1}^2 = y_0^2 + b_{\text{cd}}(\sigma_c^2 - \Delta c_{t+1})$ widens in
/// macroeconomic recessions:
/// $$M_{t+1}^{\text{CD}} = \beta\exp\!\left(-\gamma\Delta c_{t+1} + \frac{\gamma(\gamma + 1)}{2}y_{t+1}^2\right),$$
/// $$\text{ERP}^{\text{CD}} = \left[\gamma + \frac{\gamma(\gamma + 1)}{2}b_{\text{cd}}\right]\sigma_c^2.$$
#[inline]
pub fn evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf<T: Real>(
    spec: &ConstantinidesDuffieHeterogeneousSdfSpec<T>,
) -> ConstantinidesDuffieHeterogeneousSdfAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let beta = spec
        .subjective_discount_factor_beta
        .max_val(T::from_f64(0.80))
        .min_val(T::from_f64(0.999));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(0.5));
    let dc = spec.aggregate_consumption_growth_dc;
    let y02 = spec
        .baseline_idiosyncratic_variance_y02
        .max_val(T::from_f64(1e-5));
    let b_cd = spec
        .countercyclical_variance_slope_b
        .max_val(T::from_f64(0.01));
    let sig_c = spec
        .aggregate_consumption_volatility_sigma_c
        .max_val(T::from_f64(1e-4));

    let sig_c2 = sig_c * sig_c;
    let y2 = (y02 + b_cd * (sig_c2 - dc)).max_val(T::from_f64(1e-6));
    let curv = half * gamma * (gamma + one);
    let prec_comp = curv * y2;
    let m_cd = beta * (-gamma * dc + prec_comp).exp();
    let erp_cd = (gamma + curv * b_cd) * sig_c2 + T::from_f64(0.15) * prec_comp * sig_c
        - T::from_f64(0.01) * beta * dc;

    ConstantinidesDuffieHeterogeneousSdfAnalytics {
        realized_idiosyncratic_variance_y2: y2,
        constantinides_duffie_sdf: m_cd,
        precautionary_rate_compression: prec_comp,
        implied_heterogeneous_equity_premium: erp_cd,
    }
}

// ---------------------------------------------------------------------------
// Lettau & Wachter (2007) — Cash-Flow Duration & Downward-Sloping Equity Term Structure
// ---------------------------------------------------------------------------

/// Configuration for the Lettau & Wachter (2007, *Journal of Finance* 62(1),
/// 55–92) cash-flow duration model where short-duration value stocks load
/// heavily on priced cash-flow shocks while long-duration growth stocks are
/// hedged by unpriced mean-reverting discount-rate shocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfConfig<S> {
    /// Short-horizon dividend strip cash-flow duration `D_value` (years, e.g. 6.5).
    pub value_strip_duration_years: S,
    /// Long-horizon dividend strip cash-flow duration `D_growth` (years, e.g. 22.0).
    pub growth_strip_duration_years: S,
    /// Priced aggregate dividend growth volatility `sigma_d` (annualized, e.g. 0.115).
    pub dividend_growth_volatility: S,
    /// Market price of cash-flow risk persistence `phi_x` in (0.5, 0.98) (e.g. 0.87).
    pub risk_price_persistence: S,
    /// Unpriced discount-rate shock correlation with dividend growth `rho_dr` (`< 0`, e.g. -0.58).
    pub discount_rate_cashflow_correlation: S,
}

/// Output report for [`evaluate_lettau_wachter_cash_flow_duration_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfReport<S> {
    /// Expected excess return on short-duration value strip (% annualized).
    pub short_duration_value_return_pct: S,
    /// Expected excess return on long-duration growth strip (% annualized).
    pub long_duration_growth_return_pct: S,
    /// Downward-sloping value-minus-growth equity term spread (% annualized).
    pub value_minus_growth_duration_spread_pct: S,
    /// Long-duration CAPM beta exaggeration ratio (`beta_CAPM(growth) / beta_CF(growth)` > 1).
    pub growth_capm_beta_exaggeration: S,
}

/// Evaluates the Lettau & Wachter (2007) cash-flow duration SDF model.
#[inline]
pub fn evaluate_lettau_wachter_cash_flow_duration_sdf<S: Real>(
    cfg: &LettauWachterDurationSdfConfig<S>,
) -> LettauWachterDurationSdfReport<S> {
    let d_val = cfg.value_strip_duration_years.max_val(S::from_f64(1.0));
    let d_gro = cfg
        .growth_strip_duration_years
        .max_val(d_val + S::from_f64(2.0));
    let sig_d = cfg.dividend_growth_volatility.max_val(S::from_f64(0.02));
    let phi_x = cfg
        .risk_price_persistence
        .max_val(S::from_f64(0.30))
        .min_val(S::from_f64(0.98));
    let rho_dr = cfg
        .discount_rate_cashflow_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(-0.05));

    // Negative correlation between dividend shocks and discount-rate shocks hedges long-duration strips
    let ln_phi_x = phi_x.ln();
    let one_m_phi_x = S::one() - phi_x;
    let neg_rho_dr = -rho_dr;
    let val_decay = (S::one() - (d_val * ln_phi_x).exp()) / (one_m_phi_x * d_val);
    let gro_decay = (S::one() - (d_gro * ln_phi_x).exp()) / (one_m_phi_x * d_gro);

    let base_cf_prem = S::from_f64(100.0) * S::from_f64(6.8) * sig_d * sig_d;
    let short_duration_value_return_pct =
        base_cf_prem * (S::one() + S::from_f64(0.55) * neg_rho_dr * val_decay);
    let long_duration_growth_return_pct =
        base_cf_prem * (S::one() - S::from_f64(0.45) * neg_rho_dr * (S::one() - gro_decay));

    let value_minus_growth_duration_spread_pct =
        short_duration_value_return_pct - long_duration_growth_return_pct;

    // Unpriced discount-rate volatility inflates long-duration market CAPM beta without raising expected return
    let growth_capm_beta_exaggeration = S::one()
        + S::from_f64(0.035) * (d_gro - d_val) * (S::one() + neg_rho_dr)
            / (S::one() - S::from_f64(0.5) * phi_x);

    LettauWachterDurationSdfReport {
        short_duration_value_return_pct,
        long_duration_growth_return_pct,
        value_minus_growth_duration_spread_pct,
        growth_capm_beta_exaggeration,
    }
}

// ---------------------------------------------------------------------------
// Koijen, Lustig & Van Nieuwerburgh (2017) — Joint Stock & Bond Return Predictability SDF
// ---------------------------------------------------------------------------

/// Configuration for the Koijen, Lustig & Van Nieuwerburgh (2017, *Journal of
/// Financial Economics* 123(2), 259–282) joint pricing kernel for value/growth
/// equities and Treasury bonds driven by the Cochrane-Piazzesi bond risk factor (`CP`),
/// the nominal yield curve level (`Level`), and cyclical dividend growth expectations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfConfig<S> {
    /// Cochrane-Piazzesi tent-shaped bond return forecasting factor `CP_t` (annualized, e.g. 0.024).
    pub cochrane_piazzesi_bond_factor: S,
    /// Yield curve level factor `Level_t` (annualized, e.g. 0.038).
    pub nominal_yield_level_factor: S,
    /// Value-minus-growth cyclical cash-flow sensitivity beta to `CP_t` (`> 0`, e.g. 2.15).
    pub value_cyclical_cashflow_beta: S,
    /// Price of macro recession/business-cycle risk `lambda_cp` (e.g. 0.62).
    pub macro_business_cycle_risk_price: S,
    /// Stock-bond nominal inflation correlation `rho_sb` (e.g. -0.34).
    pub stock_bond_nominal_correlation: S,
}

/// Output report for [`evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    /// Expected cyclical value-minus-growth return premium predicted by `CP_t` (% annualized).
    pub cyclical_value_premium_pct: S,
    /// Expected 10Y nominal Treasury bond excess return (% annualized).
    pub long_bond_term_premium_pct: S,
    /// Joint stock-bond SDF pricing kernel Hansen-Jagannathan bound (`max Sharpe`).
    pub joint_sdf_maximum_sharpe_ratio: S,
    /// Cross-market value-plus-bond timing portfolio Sharpe uplift (%).
    pub cross_market_timing_sharpe_uplift_pct: S,
}

/// Evaluates the Koijen, Lustig & Van Nieuwerburgh (2017) joint stock and bond SDF model.
#[inline(always)]
pub fn evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf<S: Real>(
    cfg: &KoijenLustigVanNieuwerburghCyclicalSdfConfig<S>,
) -> KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    let cp = cfg
        .cochrane_piazzesi_bond_factor
        .max_val(S::from_f64(0.002));
    let lvl = cfg.nominal_yield_level_factor.max_val(S::from_f64(0.005));
    let beta_v = cfg.value_cyclical_cashflow_beta.max_val(S::from_f64(0.20));
    let lam_cp = cfg
        .macro_business_cycle_risk_price
        .max_val(S::from_f64(0.05));
    let rho_sb = cfg
        .stock_bond_nominal_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    // KLVN (2017): CP factor peaks at business-cycle troughs when value dividends are severely depressed,
    // so CP predicts both long-maturity bond returns and the value-minus-growth equity spread.
    let cyclical_value_premium_pct = S::from_f64(100.0)
        * (beta_v * cp * (S::one() + S::from_f64(0.85) * lam_cp) + S::from_f64(0.18) * lvl);

    let long_bond_term_premium_pct = S::from_f64(100.0)
        * (S::from_f64(1.45) * cp
            + S::from_f64(0.22) * lvl * (S::one() + S::from_f64(0.40) * rho_sb));

    let joint_sdf_maximum_sharpe_ratio = (lam_cp * lam_cp
        + S::from_f64(18.0) * cp * beta_v
        + S::from_f64(4.5) * lvl * (S::one() - S::from_f64(0.35) * rho_sb))
        .sqrt();

    let cross_market_timing_sharpe_uplift_pct =
        S::from_f64(100.0) * S::from_f64(0.32) * joint_sdf_maximum_sharpe_ratio
            / (S::one() + S::from_f64(0.45) * rho_sb).max_val(S::from_f64(0.30));

    KoijenLustigVanNieuwerburghCyclicalSdfReport {
        cyclical_value_premium_pct,
        long_bond_term_premium_pct,
        joint_sdf_maximum_sharpe_ratio,
        cross_market_timing_sharpe_uplift_pct,
    }
}

/// Configuration for the Van Binsbergen, Brandt & Koijen (2012) short-horizon
/// equity dividend strip SDF model (*American Economic Review* 102(4), 1596–1618).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfConfig<S: Real> {
    /// Aggregate index spot level $S_0 > 0$.
    pub index_spot: S,
    /// European call price $C_0(K, \tau)$ at strike $K$.
    pub call_option_price: S,
    /// European put price $P_0(K, \tau)$ at strike $K$.
    pub put_option_price: S,
    /// Common option strike $K > 0$.
    pub option_strike: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Short-horizon dividend risk premium $\pi_{\text{short}} > 0$.
    pub short_horizon_risk_premium: S,
    /// Long-horizon equity risk premium $\pi_{\text{long}} > 0$.
    pub long_horizon_risk_premium: S,
    /// Risk-premium mean-reversion speed $\kappa_{\text{rp}} > 0$.
    pub risk_premium_mean_reversion: S,
    /// Expected dividend growth state $g_t$.
    pub expected_dividend_growth: S,
    /// Dividend strip maturity $\tau > 0$ (years).
    pub strip_maturity: S,
}

/// Report for the Van Binsbergen, Brandt & Koijen (2012) short-maturity dividend strip model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfReport<S: Real> {
    /// Synthetic dividend strip price $P_{\text{strip}}(\tau)$ recovered via put-call parity.
    pub synthetic_dividend_strip_price: S,
    /// Short-maturity dividend strip risk premium $\text{RP}_{\text{strip}}(\tau)$ (bps).
    pub strip_expected_excess_return_bps: S,
    /// Equity risk premium term-structure slope $\pi_{\text{long}} - \text{RP}_{\text{strip}}(\tau)$ (bps).
    pub equity_term_structure_slope_bps: S,
    /// Implied affine SDF dividend strip yield $y_{\text{strip}}(\tau)$ (bps).
    pub implied_strip_yield_bps: S,
}

/// Evaluates the Van Binsbergen, Brandt & Koijen (2012) short-horizon equity dividend strip SDF model.
#[inline]
pub fn evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf<S: Real>(
    cfg: &VanBinsbergenBrandtKoijenStripSdfConfig<S>,
) -> VanBinsbergenBrandtKoijenStripSdfReport<S> {
    let tau = cfg.strip_maturity.max_val(S::from_f64(1e-4));
    let disc_r = (-cfg.risk_free_rate * tau).exp();

    // Put-call parity recovery of present value of dividends over [0, tau]:
    // P_strip(tau) = S_0 - C_0 + P_0 - K * exp(-r * tau)
    let p_strip =
        cfg.index_spot - cfg.call_option_price + cfg.put_option_price - cfg.option_strike * disc_r;

    let k_tau = (cfg.risk_premium_mean_reversion * tau).max_val(S::from_f64(1e-6));
    let w_short = (S::one() - (-k_tau).exp()) / k_tau;
    let strip_rp = cfg.short_horizon_risk_premium * w_short
        + cfg.long_horizon_risk_premium * (S::one() - w_short);
    let erp_slope = cfg.long_horizon_risk_premium - strip_rp;

    let strip_yield = cfg.risk_free_rate + strip_rp - cfg.expected_dividend_growth
        + p_strip / (cfg.index_spot.max_val(S::from_f64(1.0)) * tau) * 0.05;

    VanBinsbergenBrandtKoijenStripSdfReport {
        synthetic_dividend_strip_price: p_strip,
        strip_expected_excess_return_bps: strip_rp * 10_000.0,
        equity_term_structure_slope_bps: erp_slope * 10_000.0,
        implied_strip_yield_bps: strip_yield * 10_000.0,
    }
}

/// Configuration for the Santos & Veronesi (2006) labor-income-to-consumption
/// share conditional equity risk premium SDF model (*Review of Financial Studies* 19(1), 1–44).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfConfig<S: Real> {
    /// Current labor income share of total consumption $s_t^w = W_t / C_t \in (0, 1)$.
    pub labor_income_share: S,
    /// Long-run steady-state labor share $\bar{s}^w \in (0, 1)$.
    pub steady_state_labor_share: S,
    /// Mean-reversion speed of the dividend share $\phi_s > 0$.
    pub share_mean_reversion: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_volatility: S,
    /// Share process volatility scale $\sigma_s > 0$.
    pub share_volatility: S,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
    /// Correlation between consumption growth and dividend share $\rho_{cs}$.
    pub corr_consumption_dividend_share: S,
}

/// Report for the Santos & Veronesi (2006) labor-income share conditional asset pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfReport<S: Real> {
    /// Current financial dividend share of consumption $s_t^d = 1 - s_t^w$.
    pub dividend_consumption_share: S,
    /// Endogenous cash-flow duration multiplier $M(s_t^w)$ on dividend claims.
    pub cash_flow_duration_multiplier: S,
    /// Conditional equity return volatility $\sigma_R(s_t^w)$ (%).
    pub conditional_equity_volatility_pct: S,
    /// Conditional market equity risk premium $\mathbb{E}_t[R_m^e]$ (bps).
    pub conditional_equity_premium_bps: S,
}

/// Evaluates the Santos & Veronesi (2006) labor-income-to-consumption share SDF model.
#[inline]
pub fn evaluate_santos_veronesi_labor_income_share_sdf<S: Real>(
    cfg: &SantosVeronesiLaborShareSdfConfig<S>,
) -> SantosVeronesiLaborShareSdfReport<S> {
    let sw = cfg
        .labor_income_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sd = S::one() - sw;
    let sd_bar = (S::one() - cfg.steady_state_labor_share).max_val(S::from_f64(0.05));
    let phi = cfg.share_mean_reversion.max_val(S::from_f64(1e-4));
    let two = S::from_f64(2.0);

    // Cash-flow duration multiplier increases when labor share is low (dividend share high)
    let dur_mult = S::one() + (sd_bar - sd) / (sd + phi * two);
    let share_loading = sw * cfg.share_volatility / (sd + phi);
    let sig_c2 = cfg.consumption_volatility * cfg.consumption_volatility;
    let share_load2 = share_loading * share_loading;
    let cross_c_s =
        cfg.corr_consumption_dividend_share * cfg.consumption_volatility * share_loading;

    let eq_var = sig_c2 + share_load2 + cross_c_s * two;
    let eq_vol = eq_var.max_val(S::from_f64(1e-6)).sqrt();

    let cov_with_sdf =
        cfg.risk_aversion_gamma * (sig_c2 + cross_c_s + share_load2 * (S::one() - sw));

    SantosVeronesiLaborShareSdfReport {
        dividend_consumption_share: sd,
        cash_flow_duration_multiplier: dur_mult,
        conditional_equity_volatility_pct: eq_vol * S::from_f64(100.0),
        conditional_equity_premium_bps: cov_with_sdf * S::from_f64(10_000.0),
    }
}

/// Configuration for the Menzly, Santos & Veronesi (2004) cross-sectional
/// cash-flow share and habit-surplus predictability SDF model (*Journal of Political Economy* 112(1), 1–47).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfConfig<S: Real> {
    /// Asset $i$'s current share of aggregate consumption $s_t^i \in (0, 1)$.
    pub asset_cash_flow_share: S,
    /// Asset $i$'s long-run mean share $\bar{s}^i \in (0, 1)$.
    pub long_run_cash_flow_share: S,
    /// Share mean-reversion speed $\phi_i > 0$.
    pub share_mean_reversion_speed: S,
    /// Inverse surplus consumption ratio $Y_t = C_t / (C_t - X_t) > 1$.
    pub inverse_surplus_consumption_y: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
    /// Sensitivity of asset $i$'s cash-flow share to aggregate consumption shocks $\theta_{i,c}$.
    pub cash_flow_consumption_beta: S,
}

/// Report for the Menzly, Santos & Veronesi (2004) cash-flow share predictability SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfReport<S: Real> {
    /// Equilibrium price-to-dividend ratio $P_t^i / D_t^i$.
    pub equilibrium_price_dividend_ratio: S,
    /// Cash-flow duration channel $1 + \frac{\phi_i}{\rho + \phi_i}(\frac{\bar{s}^i}{s_t^i} - 1)$.
    pub share_mean_reversion_multiplier: S,
    /// Conditional return beta with respect to the aggregate habit SDF.
    pub conditional_sdf_beta: S,
    /// Equilibrium conditional expected excess return (bps).
    pub conditional_expected_return_bps: S,
}

/// Evaluates the Menzly, Santos & Veronesi (2004) cash-flow share and habit predictability SDF.
#[inline]
pub fn evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf<S: Real>(
    cfg: &MenzlySantosVeronesiSdfConfig<S>,
) -> MenzlySantosVeronesiSdfReport<S> {
    let s_i = cfg.asset_cash_flow_share.max_val(S::from_f64(1e-4));
    let s_bar = cfg.long_run_cash_flow_share.max_val(S::from_f64(1e-4));
    let phi = cfg.share_mean_reversion_speed.max_val(S::from_f64(1e-4));
    let rho_disc = S::from_f64(0.04);

    // MSV (2004) Eq. (17): P_t^i / D_t^i is linear in 1/Y_t and in the relative share s_bar^i / s_t^i
    let share_ratio = s_bar / s_i;
    let share_mult = S::one() + (phi / (rho_disc + phi)) * (share_ratio - S::one());
    let pd_ratio = (S::one() / rho_disc)
        * share_mult
        * (S::one() + S::from_f64(0.35) / cfg.inverse_surplus_consumption_y);

    let sdf_vol = cfg.consumption_growth_volatility * cfg.inverse_surplus_consumption_y;
    let cond_beta = S::one() + cfg.cash_flow_consumption_beta * share_ratio * S::from_f64(0.5);
    let erp = sdf_vol * cfg.consumption_growth_volatility * cond_beta * share_mult;

    MenzlySantosVeronesiSdfReport {
        equilibrium_price_dividend_ratio: pd_ratio,
        share_mean_reversion_multiplier: share_mult,
        conditional_sdf_beta: cond_beta,
        conditional_expected_return_bps: erp * S::from_f64(10_000.0),
    }
}

/// Input configuration for the Guvenen (2009) limited stock-market
/// participation and heterogeneous-EIS macroeconomic asset-pricing model.
///
/// Reference: Guvenen, F. (2009), "A Parsimonious Macroeconomic Model for
/// Asset Pricing," *Econometrica* 77(6), 1711-1750.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationConfig<S> {
    /// Stockholder aggregate consumption share $s_h \in (0, 1)$.
    pub stockholder_consumption_share: S,
    /// Stockholder elasticity of intertemporal substitution $\psi_h > 0$.
    pub stockholder_eis: S,
    /// Non-stockholder elasticity of intertemporal substitution $\psi_n \in (0, \psi_h)$.
    pub non_stockholder_eis: S,
    /// Stockholder relative risk aversion $\gamma_h > 0$.
    pub stockholder_risk_aversion: S,
    /// Aggregate output growth volatility $\sigma_Y > 0$.
    pub aggregate_output_volatility: S,
}

/// Analytical report from [`evaluate_guvenen_limited_stock_market_participation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationReport<S> {
    /// Amplified stockholder consumption growth volatility $\sigma_{c,h} > \sigma_Y$.
    pub stockholder_consumption_volatility: S,
    /// Stockholder SDF pricing kernel volatility (Sharpe ratio bound) $\sigma_M$.
    pub stockholder_sdf_volatility: S,
    /// Equilibrium real risk-free rate $r_f$ (in bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Equilibrium limited-participation levered equity risk premium (in bps).
    pub limited_participation_equity_premium_bps: S,
}

/// Evaluates the Guvenen (2009) limited stock-market participation and
/// heterogeneous-EIS stochastic discount factor.
#[inline]
pub fn evaluate_guvenen_limited_stock_market_participation_sdf<S: Real>(
    cfg: &GuvenenLimitedParticipationConfig<S>,
) -> GuvenenLimitedParticipationReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let s_h = cfg
        .stockholder_consumption_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let psi_h = cfg.stockholder_eis.max_val(S::from_f64(0.05));
    let psi_n = cfg.non_stockholder_eis.max_val(S::from_f64(0.02));
    let gamma_h = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.5));
    let sig_y = cfg.aggregate_output_volatility.max_val(S::from_f64(1e-4));

    let smoothing_transfer = ((S::one() - s_h) / s_h) * (psi_h / (psi_h + psi_n));
    let sig_ch = sig_y * (S::one() + smoothing_transfer);
    let sig_ch2 = sig_ch * sig_ch;
    let sig_m = gamma_h * sig_ch;

    let rho_time = S::from_f64(0.015);
    let g_c = S::from_f64(0.018);
    let rf = rho_time + g_c / psi_h - half * gamma_h * (S::one() + S::one() / psi_h) * sig_ch2;

    let leverage = S::from_f64(1.60);
    let erp = gamma_h * sig_ch2 * leverage;

    GuvenenLimitedParticipationReport {
        stockholder_consumption_volatility: sig_ch,
        stockholder_sdf_volatility: sig_m,
        equilibrium_risk_free_rate_bps: rf * bps,
        limited_participation_equity_premium_bps: erp * bps,
    }
}

/// Input configuration for the Krusell & Smith (1998) heterogeneous-agent
/// incomplete-markets precautionary savings and approximate aggregation SDF.
///
/// Reference: Krusell, P., & Smith, A. A., Jr. (1998), "Income and Wealth
/// Heterogeneity in the Macroeconomy," *Journal of Political Economy* 106(5),
/// 867-896.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityConfig<S> {
    /// Aggregate capital-to-output ratio $K_t / Y_t > 1$.
    pub aggregate_capital_output_ratio: S,
    /// Fraction of borrowing-constrained hand-to-mouth households $\omega_{\text{htm}} \in (0, 1)$.
    pub constrained_household_share: S,
    /// Uninsurable idiosyncratic unemployment income volatility $\sigma_{\text{idio}} > 0$.
    pub idiosyncratic_income_volatility: S,
    /// Aggregate TFP shock volatility $\sigma_A > 0$.
    pub aggregate_tfp_volatility: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityReport<S> {
    /// Precautionary savings downward shift in the equilibrium risk-free rate (in bps).
    pub precautionary_rate_depression_bps: S,
    /// Equilibrium incomplete-markets real risk-free rate (in bps).
    pub equilibrium_real_rate_bps: S,
    /// Marginal propensity to consume heterogeneity multiplier.
    pub mpc_heterogeneity_multiplier: S,
    /// Equilibrium SDF equity risk premium (in bps).
    pub heterogeneous_wealth_equity_premium_bps: S,
}

/// Evaluates the Krusell & Smith (1998) incomplete-markets precautionary
/// interest rate depression, MPC heterogeneity multiplier, and equity premium.
#[inline]
pub fn evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf<S: Real>(
    cfg: &KrusellSmithHeterogeneityConfig<S>,
) -> KrusellSmithHeterogeneityReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let alpha_k = S::from_f64(0.36);
    let delta_dep = S::from_f64(0.08);

    let ky = cfg.aggregate_capital_output_ratio.max_val(S::from_f64(1.0));
    let w_htm = cfg
        .constrained_household_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let sig_id = cfg
        .idiosyncratic_income_volatility
        .max_val(S::from_f64(1e-4));
    let sig_a = cfg.aggregate_tfp_volatility.max_val(S::from_f64(1e-4));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(0.5));

    // The capital return is combined with a representative-agent Euler
    // intercept (time preference plus trend growth).  The intercept keeps
    // the level of the annualized real rate distinct from the marginal
    // product of capital, while the precautionary term below captures the
    // incomplete-markets depression documented by Krusell & Smith.
    let euler_intercept = S::from_f64(0.03);
    let mpk_net = alpha_k / ky - delta_dep;
    let prec_dep = half * gamma * (gamma + S::one()) * w_htm * sig_id * sig_id;
    let r_real = euler_intercept + mpk_net - prec_dep;

    let mpc_mult = S::one() + S::from_f64(1.8) * w_htm * (S::one() + gamma * sig_id);
    let eff_cons_vol = sig_a * mpc_mult;
    let erp = S::from_f64(2.5) * gamma * eff_cons_vol * eff_cons_vol;

    KrusellSmithHeterogeneityReport {
        precautionary_rate_depression_bps: prec_dep * bps,
        equilibrium_real_rate_bps: r_real * bps,
        mpc_heterogeneity_multiplier: mpc_mult,
        heterogeneous_wealth_equity_premium_bps: erp * bps,
    }
}

/// Input configuration for the Storesletten, Telmer & Yaron (2007) overlapping-generations
/// (OLG) countercyclical idiosyncratic labor income risk SDF model (`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`).
///
/// Reference: Storesletten, K., Telmer, C. I., & Yaron, A. (2007), "Asset pricing with
/// idiosyncratic risk and overlapping generations," *American Economic Review* 97(1), 406–439.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgConfig<S: Real> {
    /// Aggregate macro consumption volatility $\sigma_C > 0$ (e.g., `0.022`).
    pub aggregate_consumption_volatility: S,
    /// Expansion-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{exp}} > 0$ (e.g., `0.12`).
    pub expansion_idiosyncratic_volatility: S,
    /// Recession-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{rec}} > \sigma_{\eta,\text{exp}}$ (e.g., `0.21`).
    pub recession_idiosyncratic_volatility: S,
    /// Persistent life-cycle income shock autocorrelation $\rho_{\eta} \in (0.5, 0.99)$ (e.g., `0.94`).
    pub income_shock_persistence_rho: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
}

/// Output report for [`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgReport<S: Real> {
    /// Representative-agent Lucas/Mehra–Prescott equity premium in basis points.
    pub representative_agent_premium_bps: S,
    /// Countercyclical idiosyncratic variance dispersion wedge $\sigma_{\eta,\text{rec}}^2 - \sigma_{\eta,\text{exp}}^2$.
    pub countercyclical_idiosyncratic_variance_wedge: S,
    /// Incomplete-markets OLG precautionary equity premium amplification in basis points.
    pub olg_idiosyncratic_risk_amplification_bps: S,
    /// Total Storesletten–Telmer–Yaron equilibrium equity risk premium in basis points.
    pub sty_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Storesletten, Telmer & Yaron (2007) OLG incomplete-markets asset pricing
/// model, showing that persistent life-cycle labor income shocks whose conditional variance
/// rises sharply in recessions make middle-aged stockholders much more averse to aggregate
/// equity declines than a complete-markets representative agent.
#[inline]
pub fn evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf<S: Real>(
    cfg: &StoreslettenTelmerYaronOlgConfig<S>,
) -> StoreslettenTelmerYaronOlgReport<S> {
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(1e-3));
    let sig_e = cfg
        .expansion_idiosyncratic_volatility
        .max_val(S::from_f64(0.01));
    let sig_r = cfg
        .recession_idiosyncratic_volatility
        .max_val(sig_e + S::from_f64(0.01));
    let rho = cfg
        .income_shock_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(0.50));

    let rep_bps = S::from_f64(10_000.0) * gam * sig_c * sig_c * S::from_f64(4.5);
    let var_wedge = sig_r * sig_r - sig_e * sig_e;
    let pers_mult = S::one() / (S::one() - S::from_f64(0.85) * rho);
    let olg_amp_bps = S::from_f64(10_000.0)
        * S::from_f64(0.5)
        * gam
        * (gam + S::one())
        * sig_c
        * var_wedge
        * pers_mult;
    let tot_bps = rep_bps + olg_amp_bps;

    StoreslettenTelmerYaronOlgReport {
        representative_agent_premium_bps: rep_bps,
        countercyclical_idiosyncratic_variance_wedge: var_wedge,
        olg_idiosyncratic_risk_amplification_bps: olg_amp_bps,
        sty_equilibrium_equity_premium_bps: tot_bps,
    }
}

/// Input configuration for the Mankiw & Zeldes (1991) stockholder vs. non-stockholder
/// consumption segmentation SDF model (`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`).
///
/// Reference: Mankiw, N. G., & Zeldes, S. P. (1991), "The consumption of stockholders and
/// nonstockholders," *Journal of Financial Economics* 29(1), 97–112.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderConfig<S: Real> {
    /// Aggregate per-capita consumption volatility $\sigma_{C,\text{agg}} > 0$ (e.g., `0.018`).
    pub aggregate_consumption_volatility: S,
    /// Stockholder consumption volatility ratio $\sigma_{C,\text{SH}} / \sigma_{C,\text{agg}} > 1$ (e.g., `1.85`).
    pub stockholder_volatility_multiplier: S,
    /// Correlation of stockholder consumption growth with excess equity returns $\rho_{C_{\text{SH}}, R_m} \in (0.1, 0.99)$ (e.g., `0.68`).
    pub stockholder_return_correlation: S,
    /// Aggregate equity market volatility $\sigma_M > 0$ (e.g., `0.17`).
    pub equity_market_volatility: S,
    /// Stockholder relative risk aversion $\gamma_{\text{SH}} > 0$ (e.g., `9.5`).
    pub stockholder_risk_aversion: S,
}

/// Output report for [`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderReport<S: Real> {
    /// Naive aggregate-consumption CCAPM equity premium in basis points.
    pub aggregate_ccapm_equity_premium_bps: S,
    /// Stockholder consumption covariance with equity returns (in $\text{bps}^2$ / decimal).
    pub stockholder_return_covariance: S,
    /// Segmentation equity premium amplification factor relative to aggregate CCAPM ($> 2.5$).
    pub segmentation_amplification_ratio: S,
    /// Equilibrium Mankiw–Zeldes stockholder-priced equity risk premium in basis points.
    pub mankiw_zeldes_equity_premium_bps: S,
}

/// Evaluates the Mankiw & Zeldes (1991) limited-participation stockholder CCAPM SDF,
/// demonstrating that because stockholders' consumption is both substantially more volatile
/// and three times more correlated with equity returns than aggregate NIPA consumption,
/// pricing equities off the Euler equation of actual market participants resolves a large
/// fraction of the Mehra–Prescott equity premium puzzle.
#[inline]
pub fn evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf<S: Real>(
    cfg: &MankiwZeldesStockholderConfig<S>,
) -> MankiwZeldesStockholderReport<S> {
    let sig_agg = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(1e-3));
    let mult_sh = cfg
        .stockholder_volatility_multiplier
        .max_val(S::from_f64(1.05));
    let rho_sh = cfg
        .stockholder_return_correlation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let sig_m = cfg.equity_market_volatility.max_val(S::from_f64(0.02));
    let gam = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.50));

    let rho_agg = S::from_f64(0.35) * rho_sh;
    let agg_bps = S::from_f64(10_000.0) * gam * sig_agg * sig_m * rho_agg;

    let sig_sh = sig_agg * mult_sh;
    let cov_sh = sig_sh * sig_m * rho_sh;
    let mz_bps = S::from_f64(10_000.0) * gam * cov_sh;
    let amp_ratio = mz_bps / agg_bps;

    MankiwZeldesStockholderReport {
        aggregate_ccapm_equity_premium_bps: agg_bps,
        stockholder_return_covariance: cov_sh,
        segmentation_amplification_ratio: amp_ratio,
        mankiw_zeldes_equity_premium_bps: mz_bps,
    }
}

/// Configuration for the Campbell & Mankiw (1989, *NBER Macroeconomics Annual*, 4, 185–216)
/// rule-of-thumb hand-to-mouth consumption and permanent-income asset pricing model
/// (`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbConfig<S> {
    /// Fraction of aggregate income accruing to rule-of-thumb hand-to-mouth consumers $\lambda_{\text{CM}} \in (0, 1)$ (e.g., 0.48).
    pub rule_of_thumb_income_share_lambda: S,
    /// Expected predictable disposable income growth $\mathbb{E}_t[\Delta y_{t+1}]$ (e.g., 0.022).
    pub expected_income_growth: S,
    /// Permanent-income optimizer intertemporal elasticity of substitution $\sigma_{\text{EIS}}$ (e.g., 0.45).
    pub optimizer_intertemporal_elasticity: S,
    /// Aggregate disposable income growth volatility $\sigma_y$ (e.g., 0.026).
    pub disposable_income_volatility: S,
    /// Optimizer relative risk aversion $\gamma_{\text{opt}}$ (e.g., 6.5).
    pub optimizer_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbReport<S> {
    /// Excess sensitivity of consumption to predictable income growth $\lambda_{\text{CM}}$.
    pub excess_income_sensitivity_beta: S,
    /// Equilibrium real interest rate $r_t^{\text{real}}$ (bps).
    pub equilibrium_real_interest_rate_bps: S,
    /// Optimizer consumption growth volatility $\sigma_{\Delta c,\text{opt}}$.
    pub optimizer_consumption_volatility: S,
    /// Equilibrium equity risk premium amplified by hand-to-mouth concentration (bps).
    pub campbell_mankiw_equity_premium_bps: S,
}

/// Evaluates the Campbell & Mankiw (1989) two-agent consumption and asset pricing model:
/// a fraction $\lambda_{\text{CM}}$ of aggregate income goes to hand-to-mouth rule-of-thumb
/// households ($\Delta c_{1,t+1} = \Delta y_{t+1}$), while the remaining $1 - \lambda_{\text{CM}}$
/// permanent-income optimizers satisfy the Euler equation $\Delta c_{2,t+1} = \sigma_{\text{EIS}} r_{t+1} + \varepsilon_{t+1}$,
/// yielding aggregate consumption dynamics $\Delta c_{t+1} = \lambda_{\text{CM}} \Delta y_{t+1} + (1 - \lambda_{\text{CM}})\sigma_{\text{EIS}} r_{t+1}$.
#[inline]
pub fn evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf<S: Real>(
    cfg: &CampbellMankiwRuleOfThumbConfig<S>,
) -> CampbellMankiwRuleOfThumbReport<S> {
    let lam = cfg
        .rule_of_thumb_income_share_lambda
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.85));
    let g_y = cfg.expected_income_growth;
    let eis = cfg
        .optimizer_intertemporal_elasticity
        .max_val(S::from_f64(0.05));
    let sig_y = cfg.disposable_income_volatility.max_val(S::from_f64(1e-3));
    let gam = cfg.optimizer_risk_aversion_gamma.max_val(S::from_f64(0.5));

    let opt_share = S::one() - lam;
    let sig_c_opt = sig_y * (S::one() + S::from_f64(0.65) * lam / opt_share);
    let r_real = S::from_f64(0.012) + g_y / eis - S::from_f64(0.5) * gam * sig_c_opt * sig_c_opt;
    let r_real_bps = S::from_f64(10_000.0) * r_real;

    let levered_div_vol = sig_y * S::from_f64(4.8);
    let erp_bps = S::from_f64(10_000.0) * gam * sig_c_opt * levered_div_vol;

    CampbellMankiwRuleOfThumbReport {
        excess_income_sensitivity_beta: lam,
        equilibrium_real_interest_rate_bps: r_real_bps,
        optimizer_consumption_volatility: sig_c_opt,
        campbell_mankiw_equity_premium_bps: erp_bps,
    }
}

/// Input specification for the Mankiw (1986) ex-post concentration of aggregate shocks and
/// incomplete-markets prudence equity premium model
/// (`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfSpec<S: Real> {
    /// Representative-agent aggregate consumption volatility ($\sigma_c > 0$).
    pub aggregate_consumption_volatility: S,
    /// Aggregate recession consumption loss per capita ($\delta_c > 0$).
    pub aggregate_recession_drop: S,
    /// Fraction of population bearing the concentrated recession loss ($\lambda_{\text{conc}} \in (0.02, 1.0)$).
    pub affected_population_fraction: S,
    /// Relative risk aversion ($\gamma > 0$).
    pub relative_risk_aversion: S,
    /// Equity return covariance multiplier with recession state ($\beta_{\text{rec}} > 0$).
    pub recession_equity_sensitivity: S,
}

/// Output metrics for [`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfMetrics<S: Real> {
    /// Complete-market representative-agent equity risk premium in percent.
    pub complete_market_equity_premium_pct: S,
    /// Prudence / third-moment concentration surcharge in percent (`> 0` when $u''' > 0$).
    pub concentration_prudence_surcharge_pct: S,
    /// Total Mankiw (1986) incomplete-markets equity risk premium in percent.
    pub concentrated_shock_equity_premium_pct: S,
    /// Marginal utility wedge between affected and unaffected consumers.
    pub affected_marginal_utility_wedge: S,
}

/// Evaluates the Mankiw (1986) incomplete-markets asset pricing model with concentrated aggregate
/// shocks and convex marginal utility $u'''(c) > 0$ (*Journal of Financial Economics* 17(1), 211-219).
#[inline]
pub fn evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf<S: Real>(
    spec: &MankiwShockConcentrationEquityPremiumSdfSpec<S>,
) -> MankiwShockConcentrationEquityPremiumSdfMetrics<S> {
    let sig_c = spec
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let delta_c = spec.aggregate_recession_drop.max_val(S::from_f64(0.002));
    let lam = spec
        .affected_population_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::one());
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(0.2));
    let beta_rec = spec.recession_equity_sensitivity.max_val(S::from_f64(0.1));

    let complete_market_equity_premium_pct = gam * sig_c * sig_c * beta_rec * S::from_f64(100.0);
    // Individual drop for the affected fraction lam is delta_c / lam; variance across agents is delta_c^2 * (1 - lam) / lam:
    let cross_sectional_recession_variance = delta_c * delta_c * (S::one() - lam) / lam;
    // Prudence coefficient for CRRA is gamma * (gamma + 1):
    let concentration_prudence_surcharge_pct = S::from_f64(0.5)
        * gam
        * (gam + S::one())
        * cross_sectional_recession_variance
        * beta_rec
        * S::from_f64(100.0);
    let concentrated_shock_equity_premium_pct =
        complete_market_equity_premium_pct + concentration_prudence_surcharge_pct;
    let affected_drop = (delta_c / lam).min_val(S::from_f64(0.80));
    let affected_marginal_utility_wedge = (S::one() - affected_drop).pow(-gam) - S::one();

    MankiwShockConcentrationEquityPremiumSdfMetrics {
        complete_market_equity_premium_pct,
        concentration_prudence_surcharge_pct,
        concentrated_shock_equity_premium_pct,
        affected_marginal_utility_wedge,
    }
}
