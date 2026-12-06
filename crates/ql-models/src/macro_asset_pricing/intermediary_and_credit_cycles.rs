//! Financial intermediaries, collateral and enforcement credit cycles, bank runs, margin spirals,
//! monetary/New Keynesian equilibria, natural rate r*, and inflation term-premium models.

use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LjungqvistNewKeynesianReeSpec<T: Real = f64> {
    pub risk_aversion_sigma: T,
    pub discount_factor_beta: T,
    pub calvo_phillips_kappa: T,
    pub taylor_inflation_phi_pi: T,
    pub taylor_output_phi_y: T,
    pub natural_rate_persistence_rho: T,
    pub natural_rate_shock_rn: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LjungqvistNewKeynesianReeReport<T: Real = f64> {
    pub blanchard_kahn_determinacy_margin: T,
    pub output_gap_loading_psi_y: T,
    pub inflation_loading_psi_pi: T,
    pub equilibrium_output_gap: T,
    pub equilibrium_inflation: T,
    pub equilibrium_policy_rate: T,
    pub ex_ante_real_interest_rate: T,
    pub ree_is_nkpc_conservation_error: T,
}

pub fn evaluate_ljungqvist_new_keynesian_three_equation_ree<T: Real>(
    spec: &LjungqvistNewKeynesianReeSpec<T>,
) -> LjungqvistNewKeynesianReeReport<T> {
    let sig = spec.risk_aversion_sigma.max_val(T::from_f64(1e-6));
    let beta = spec.discount_factor_beta;
    let kappa = spec.calvo_phillips_kappa;
    let phi_pi = spec.taylor_inflation_phi_pi;
    let phi_y = spec.taylor_output_phi_y;
    let rho = spec.natural_rate_persistence_rho;
    let rn = spec.natural_rate_shock_rn;

    let bk_margin = kappa * (phi_pi - T::one()) + (T::one() - beta) * phi_y;
    let one_m_brho = T::one() - beta * rho;
    let lam_nk = ((sig * (T::one() - rho) + phi_y) * one_m_brho + kappa * (phi_pi - rho))
        .max_val(T::from_f64(1e-8));
    let psi_y = one_m_brho / lam_nk;
    let psi_pi = kappa / lam_nk;

    let y_t = psi_y * rn;
    let pi_t = psi_pi * rn;
    let i_t = phi_pi * pi_t + phi_y * y_t;
    let ey_tp1 = rho * y_t;
    let epi_tp1 = rho * pi_t;
    let real_r = i_t - epi_tp1;

    let res_is = y_t - (ey_tp1 - (real_r - rn) / sig);
    let res_nkpc = pi_t - (beta * epi_tp1 + kappa * y_t);
    let err = (res_is * res_is + res_nkpc * res_nkpc + T::from_f64(1e-30)).sqrt();

    LjungqvistNewKeynesianReeReport {
        blanchard_kahn_determinacy_margin: bk_margin,
        output_gap_loading_psi_y: psi_y,
        inflation_loading_psi_pi: psi_pi,
        equilibrium_output_gap: y_t,
        equilibrium_inflation: pi_t,
        equilibrium_policy_rate: i_t,
        ex_ante_real_interest_rate: real_r,
        ree_is_nkpc_conservation_error: err,
    }
}

// Laubach & Williams (2003) & Holston–Laubach–Williams (`HLW`, 2017) Natural Rate of
// Interest (`r^*`), Output-Gap Kalman Filter & Real Monetary Stance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaubachWilliamsNaturalRateRStarSpec<T: Real = f64> {
    pub prior_trend_growth_g0: T,
    pub prior_other_factor_z0: T,
    pub nominal_policy_rate_i: T,
    pub expected_inflation_pi_e: T,
    pub realized_core_inflation_pi: T,
    pub is_curve_surprise_dy: T,
    pub is_rate_sensitivity_a_r: T,
    pub phillips_slope_b_y: T,
    pub signal_to_noise_ratio_lambda_z: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaubachWilliamsNaturalRateRStarReport<T: Real = f64> {
    pub prior_natural_real_rate_r_star: T,
    pub posterior_natural_real_rate_r_star: T,
    pub ex_ante_real_policy_rate: T,
    pub real_monetary_policy_stance_gap: T,
    pub filtered_output_gap_pct: T,
    pub kalman_gain_on_r_star: T,
    pub taylor_rule_implied_nominal_rate: T,
}

pub fn evaluate_laubach_williams_natural_rate_r_star<T: Real>(
    spec: &LaubachWilliamsNaturalRateRStarSpec<T>,
) -> LaubachWilliamsNaturalRateRStarReport<T> {
    let g0 = spec.prior_trend_growth_g0;
    let z0 = spec.prior_other_factor_z0;
    let r_star_prior = g0 + z0;

    let real_rate = spec.nominal_policy_rate_i - spec.expected_inflation_pi_e;
    let a_r = spec.is_rate_sensitivity_a_r.max_val(T::from_f64(0.02));
    let b_y = spec.phillips_slope_b_y.max_val(T::from_f64(0.02));
    let lam_z = spec
        .signal_to_noise_ratio_lambda_z
        .max_val(T::from_f64(0.005));

    let lam_z2 = lam_z * lam_z;
    // Steady-state Riccati Kalman gain K_z from signal-to-noise ratio lambda_z = a_r * sigma_z / sigma_y:
    let p_ss = T::from_f64(0.5) * (lam_z2 + (lam_z2 * lam_z2 + T::from_f64(4.0) * lam_z2).sqrt());
    let denom_k = T::one() + a_r * a_r * p_ss + b_y * b_y * p_ss;
    let k_is = (a_r * p_ss) / denom_k;
    let k_pc = (b_y * p_ss) / denom_k;

    // IS-curve and Phillips-curve innovations:
    let pi_surprise = spec.realized_core_inflation_pi - spec.expected_inflation_pi_e;
    let is_implied_gap = spec.is_curve_surprise_dy + a_r * (real_rate - r_star_prior);
    let filtered_y_gap =
        T::from_f64(0.65) * is_implied_gap + T::from_f64(0.35) * (pi_surprise / b_y);

    // Posterior natural rate r*_t|t updated positively when output/inflation exceed IS prior:
    let r_star_post = r_star_prior + k_is * is_implied_gap + k_pc * pi_surprise;
    let stance_gap = real_rate - r_star_post;

    // Laubach-Williams augmented Taylor rule: i_TR = r*_post + pi + 0.5 * (pi - 0.02) + 0.5 * y_gap
    let taylor_nom = r_star_post
        + spec.realized_core_inflation_pi
        + T::from_f64(0.5) * (spec.realized_core_inflation_pi - T::from_f64(0.02))
        + T::from_f64(0.5) * filtered_y_gap;

    LaubachWilliamsNaturalRateRStarReport {
        prior_natural_real_rate_r_star: r_star_prior,
        posterior_natural_real_rate_r_star: r_star_post,
        ex_ante_real_policy_rate: real_rate,
        real_monetary_policy_stance_gap: stance_gap,
        filtered_output_gap_pct: filtered_y_gap * T::from_f64(100.0),
        kalman_gain_on_r_star: k_is,
        taylor_rule_implied_nominal_rate: taylor_nom,
    }
}

// Blanchard, L'Huillier & Lorenzoni (2013, American Economic Review 103(7), "News, Noise,
// and Fluctuations: An Empirical Exploration"), Sims (2003, JME 50(3), "Implications of
// Rational Inattention"), & Veldkamp (2011, Information Choice in Macroeconomics and Finance)
// News-vs-Noise Kalman Signal Extraction & Rational-Inattention Output-Inflation Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlanchardLhuillierLorenzoniNewsNoiseSpec<T: Real = f64> {
    pub fundamental_productivity_vol_sigma_a: T,
    pub exogenous_news_noise_vol_sigma_e: T,
    pub shannon_channel_capacity_bits_kappa: T,
    pub observed_macro_news_signal_s: T,
    pub consumption_demand_elasticity_gamma_c: T,
    pub phillips_curve_slope_kappa_pc: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlanchardLhuillierLorenzoniNewsNoiseReport<T: Real = f64> {
    pub rational_inattention_endogenous_noise_var: T,
    pub optimal_kalman_signal_extraction_gain: T,
    pub posterior_fundamental_productivity_hat_a: T,
    pub posterior_fundamental_variance: T,
    pub sentiment_driven_output_gap_impulse: T,
    pub phillips_curve_inflation_impulse: T,
}

pub fn evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter<T: Real>(
    spec: &BlanchardLhuillierLorenzoniNewsNoiseSpec<T>,
) -> BlanchardLhuillierLorenzoniNewsNoiseReport<T> {
    let sig_a = spec
        .fundamental_productivity_vol_sigma_a
        .max_val(T::from_f64(0.001));
    let sig_e = spec
        .exogenous_news_noise_vol_sigma_e
        .max_val(T::from_f64(0.001));
    let kappa_bits = spec
        .shannon_channel_capacity_bits_kappa
        .max_val(T::from_f64(0.10));
    let s_obs = spec.observed_macro_news_signal_s;
    let gamma_c = spec.consumption_demand_elasticity_gamma_c;
    let kappa_pc = spec.phillips_curve_slope_kappa_pc;

    let var_a = sig_a * sig_a;
    let var_e = sig_e * sig_e;

    // Sims (2003) Shannon channel capacity constraint I(a; s_ri) <= kappa_bits => var_ri = var_a / (2^{2*kappa_bits} - 1):
    let two_ln2 = T::from_f64(1.386_294_361_119_890_6);
    let cap_denom = ((two_ln2 * kappa_bits).exp() - T::one()).max_val(T::from_f64(1e-4));
    let var_ri = var_a / cap_denom;

    let var_tot = var_a + var_e + var_ri;
    let gain_g = var_a / var_tot;

    let a_hat = gain_g * s_obs;
    let post_var = (T::one() - gain_g) * var_a;
    let dy_impulse = gamma_c * a_hat;
    let dpi_impulse = kappa_pc * dy_impulse;

    BlanchardLhuillierLorenzoniNewsNoiseReport {
        rational_inattention_endogenous_noise_var: var_ri,
        optimal_kalman_signal_extraction_gain: gain_g,
        posterior_fundamental_productivity_hat_a: a_hat,
        posterior_fundamental_variance: post_var,
        sentiment_driven_output_gap_impulse: dy_impulse,
        phillips_curve_inflation_impulse: dpi_impulse,
    }
}

// Bernanke, Gertler & Gilchrist (1999, Handbook of Macroeconomics, Vol. 1C, Ch. 21,
// "The Financial Accelerator in a Quantitative Business Cycle Framework"),
// Townsend (1979, JET, "Costly State Verification"), & Kiyotaki & Moore (1997, JPE)
// External Finance Premium, Net-Worth Leverage Elasticity & Financial Accelerator Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeGertlerGilchristAcceleratorSpec<T: Real = f64> {
    pub capital_asset_value_qk: T,
    pub entrepreneur_net_worth_n: T,
    pub csv_auditing_cost_fraction_mu: T,
    pub efp_leverage_elasticity_nu: T,
    pub risk_free_real_rate_r: T,
    pub unexpected_asset_price_shock_dq: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernankeGertlerGilchristAcceleratorReport<T: Real = f64> {
    pub entrepreneurial_leverage_ratio_l: T,
    pub external_finance_premium_spread: T,
    pub required_expected_return_on_capital: T,
    pub net_worth_shock_multiplier: T,
    pub bgg_investment_accelerator_multiplier: T,
    pub amplified_investment_impulse: T,
}

pub fn evaluate_bernanke_gertler_gilchrist_financial_accelerator<T: Real>(
    spec: &BernankeGertlerGilchristAcceleratorSpec<T>,
) -> BernankeGertlerGilchristAcceleratorReport<T> {
    let qk = spec.capital_asset_value_qk.max_val(T::from_f64(1.0));
    let net_w = spec.entrepreneur_net_worth_n.max_val(T::from_f64(0.5));
    let mu_csv = spec
        .csv_auditing_cost_fraction_mu
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.50));
    let nu = spec.efp_leverage_elasticity_nu.max_val(T::from_f64(0.01));
    let r_f = spec.risk_free_real_rate_r;
    let dq = spec.unexpected_asset_price_shock_dq;

    let lev = (qk / net_w).max_val(T::from_f64(1.01));

    // BGG (1999) external finance premium s(L) = mu_csv * psi0 * (L^nu - 1) + base_agency:
    let psi0 = T::from_f64(0.15);
    let l_pow_nu = (nu * lev.ln()).exp();
    let efp = mu_csv * psi0 * l_pow_nu;
    let r_k = (T::one() + r_f) * (T::one() + efp) - T::one();

    // Leveraged net-worth elasticity dn / dq = L:
    let nw_mult = lev * dq;
    // BGG Financial Accelerator multiplier on Tobin's q investment impulse:
    let bgg_mult = T::one() + nu * (lev - T::one()) * (T::one() + efp);
    let inv_impulse = bgg_mult * dq;

    BernankeGertlerGilchristAcceleratorReport {
        entrepreneurial_leverage_ratio_l: lev,
        external_finance_premium_spread: efp,
        required_expected_return_on_capital: r_k,
        net_worth_shock_multiplier: nw_mult,
        bgg_investment_accelerator_multiplier: bgg_mult,
        amplified_investment_impulse: inv_impulse,
    }
}

// Kiyotaki & Moore (1997, Journal of Political Economy 105(2), "Credit Cycles",
// Section II, Eqs. 6-12) & Brunnermeier & Sannikov (2014, AER 104(2))
// Collateral Borrowing Constraint, User Cost Down-Payment & Credit Cycle Multiplier Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KiyotakiMooreCollateralCycleSpec<T: Real = f64> {
    pub land_asset_price_q: T,
    pub expected_next_land_price_q_next: T,
    pub gross_interest_rate_r_gross: T,
    pub farmer_productivity_a: T,
    pub existing_land_holding_k_prev: T,
    pub inherited_debt_b_prev: T,
    pub intertemporal_price_elasticity_eta: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KiyotakiMooreCollateralCycleReport<T: Real = f64> {
    pub required_down_payment_user_cost: T,
    pub constrained_farmer_net_worth: T,
    pub collateral_constrained_land_demand: T,
    pub maximum_pledgeable_debt_capacity: T,
    pub static_net_worth_leverage_multiplier: T,
    pub dynamic_credit_cycle_amplification_multiplier: T,
}

pub fn evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier<T: Real>(
    spec: &KiyotakiMooreCollateralCycleSpec<T>,
) -> KiyotakiMooreCollateralCycleReport<T> {
    let q_t = spec.land_asset_price_q.max_val(T::from_f64(1.0));
    let q_next = spec
        .expected_next_land_price_q_next
        .max_val(T::from_f64(0.5));
    let r_gross = spec.gross_interest_rate_r_gross.max_val(T::from_f64(1.005));
    let a_prod = spec.farmer_productivity_a.max_val(T::from_f64(0.01));
    let k_prev = spec.existing_land_holding_k_prev.max_val(T::from_f64(0.1));
    let b_prev = spec.inherited_debt_b_prev.max_val(T::zero());
    let eta = spec
        .intertemporal_price_elasticity_eta
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.50));

    // Kiyotaki & Moore (1997, Section II, Eqs. 6-10):
    // Down-payment user cost per unit of land u_t = q_t - q_{t+1} / R:
    let pv_q_next = q_next / r_gross;
    let user_cost_u = (q_t - pv_q_next).max_val(T::from_f64(0.05));

    // Constrained farmer net worth N_t = (a + q_t) * k_{t-1} - R * b_{t-1}:
    let net_worth = ((a_prod + q_t) * k_prev - r_gross * b_prev).max_val(T::from_f64(0.1));
    let k_demand = net_worth / user_cost_u;
    let max_debt = pv_q_next * k_demand;

    // Static leveraged net-worth multiplier (d ln k_t / d ln q_t) and dynamic credit-cycle multiplier:
    let mult_static = (q_t * k_prev) / net_worth;
    let raw_fb = eta * (pv_q_next / user_cost_u);
    let feedback = (T::from_f64(0.85) * raw_fb) / (T::from_f64(0.85) + raw_fb);
    let mult_dynamic = mult_static / (T::one() - feedback);

    KiyotakiMooreCollateralCycleReport {
        required_down_payment_user_cost: user_cost_u,
        constrained_farmer_net_worth: net_worth,
        collateral_constrained_land_demand: k_demand,
        maximum_pledgeable_debt_capacity: max_debt,
        static_net_worth_leverage_multiplier: mult_static,
        dynamic_credit_cycle_amplification_multiplier: mult_dynamic,
    }
}

/// Specification for the He & Krishnamurthy (2013, AER) / Adrian, Etula & Muir (2014, JF)
/// intermediary capital constraint Stochastic Discount Factor (SDF) and risk premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKrishnamurthyIntermediarySdfSpec<T: Real> {
    /// Intermediary specialist wealth share $w_I \in (0, 1)$ of aggregate wealth.
    pub intermediary_wealth_share_wi: T,
    /// Capital constraint binding threshold $w^* \in (0, 1)$.
    pub capital_constraint_threshold_w_star: T,
    /// Household equity intermediation pledgeability fraction $m_{\text{pledge}} \in (0, 1)$.
    pub equity_intermediation_pledgeability_m: T,
    /// Specialist relative risk aversion $\gamma_{\text{spec}} > 0$.
    pub specialist_risk_aversion_gamma: T,
    /// Fundamental dividend/output growth rate $g_A$.
    pub fundamental_growth_rate_ga: T,
    /// Fundamental risky asset return volatility $\sigma_A > 0$.
    pub asset_return_volatility_sigma_a: T,
    /// Subjective time discount rate $\rho_{\text{time}} > 0$.
    pub subjective_discount_rate_rho: T,
}

/// Analytical outputs for the He-Krishnamurthy intermediary asset pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeKrishnamurthyIntermediarySdfAnalytics<T: Real> {
    /// Effective intermediary risk-bearing leverage multiplier $\beta_{\text{lev}}(w_I) \ge 1$.
    pub effective_intermediary_leverage_multiplier: T,
    /// Intermediary SDF market price of risk (Sharpe ratio) $\Lambda_I(w_I) = \gamma_{\text{spec}} \sigma_A \beta_{\text{lev}}$.
    pub intermediary_sdf_market_price_of_risk: T,
    /// Equilibrium risk-free interest rate $r_f(w_I)$ including intermediary precautionary savings.
    pub equilibrium_risk_free_rate: T,
    /// Conditional intermediary-constrained equity risk premium $\mathbb{E}_t[r_A - r_f]$.
    pub conditional_intermediary_equity_premium: T,
}

/// Evaluates the He & Krishnamurthy (2013) intermediary capital constraint SDF, crisis
/// Sharpe ratio amplification, precautionary risk-free rate, and equity risk premium.
pub fn evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf<T: Real>(
    spec: &HeKrishnamurthyIntermediarySdfSpec<T>,
) -> HeKrishnamurthyIntermediarySdfAnalytics<T> {
    let wi = spec
        .intermediary_wealth_share_wi
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));
    let w_star = spec
        .capital_constraint_threshold_w_star
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let m_pledge = spec
        .equity_intermediation_pledgeability_m
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let gamma = spec
        .specialist_risk_aversion_gamma
        .max_val(T::from_f64(0.2));
    let sig_a = spec
        .asset_return_volatility_sigma_a
        .max_val(T::from_f64(1e-4));

    // Smooth capital shortfall below w*: when wi < w*, intermediary equity constraint binds
    // and intermediary risk exposure scales as 1 / (wi + m_pledge * (w_star - wi)_+)
    let eps = T::from_f64(0.01);
    let diff = w_star - wi;
    let shortfall = T::from_f64(0.5) * (diff + (diff * diff + eps * eps).sqrt());
    let effective_cap_share = (wi + m_pledge * shortfall) / w_star;
    let beta_lev = T::one() / effective_cap_share;

    let lambda_sdf = gamma * sig_a * beta_lev;
    let eq_prem = lambda_sdf * sig_a;
    let rf = spec.subjective_discount_rate_rho + gamma * spec.fundamental_growth_rate_ga
        - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_a * sig_a * beta_lev * beta_lev;

    HeKrishnamurthyIntermediarySdfAnalytics {
        effective_intermediary_leverage_multiplier: beta_lev,
        intermediary_sdf_market_price_of_risk: lambda_sdf,
        equilibrium_risk_free_rate: rf,
        conditional_intermediary_equity_premium: eq_prem,
    }
}

/// Specification for the Diamond & Dybvig (1983, JPE) & Goldstein & Pauzner (2005, JF)
/// global-games bank-run threshold, liquidity fire-sale, and deposit fragility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondDybvigGoldsteinPauznerBankRunSpec<T: Real> {
    /// Promised short-term demand deposit gross payout $r_1 > 1$ at $t=1$.
    pub short_term_deposit_payout_r1: T,
    /// Long-term asset productivity scale $R_{\text{bar}} > r_1$ at $t=2$.
    pub long_term_asset_return_r_bar: T,
    /// Liquid cash reserve share $\ell \in (0, 1)$ held by the bank.
    pub liquid_reserve_ratio_l: T,
    /// Early fire-sale recovery fraction $\psi_{\text{fire}} \in (0, 1)$ on illiquid assets.
    pub fire_sale_recovery_fraction_psi: T,
    /// Fraction $\lambda_{\text{imp}} \in (0, 1)$ of structurally impatient depositors.
    pub impatient_depositor_fraction_lambda: T,
    /// Prior mean $\mu_\theta$ of macroeconomic asset fundamental $\theta$.
    pub fundamental_prior_mean_mu_theta: T,
    /// Prior volatility $\sigma_\theta > 0$ of macroeconomic asset fundamental $\theta$.
    pub fundamental_volatility_sigma_theta: T,
}

/// Analytical outputs for the Diamond-Dybvig & Goldstein-Pauzner bank-run global game engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondDybvigGoldsteinPauznerBankRunAnalytics<T: Real> {
    /// Total early liquidation capacity $L_{\text{fire}} = \ell + (1 - \ell)\psi_{\text{fire}}$.
    pub early_liquidation_capacity_l_fire: T,
    /// Unique global-games equilibrium run threshold $\theta^*$ below which patient depositors run.
    pub critical_fundamental_run_threshold_theta_star: T,
    /// Ex-ante probability of a systemic bank run $P_{\text{run}} = \Phi((\theta^* - \mu_\theta)/\sigma_\theta)$.
    pub ex_ante_bank_run_probability: T,
    /// Expected depositor payout welfare across survival and run states.
    pub expected_depositor_welfare_value: T,
}

/// Evaluates the Diamond & Dybvig (1983) / Goldstein & Pauzner (2005) unique global-games
/// bank-run threshold $\theta^*$, run probability, and expected depositor welfare.
pub fn evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game<T: Real>(
    spec: &DiamondDybvigGoldsteinPauznerBankRunSpec<T>,
) -> DiamondDybvigGoldsteinPauznerBankRunAnalytics<T> {
    let r1 = spec
        .short_term_deposit_payout_r1
        .max_val(T::from_f64(1.001));
    let r_bar = spec
        .long_term_asset_return_r_bar
        .max_val(r1 * T::from_f64(1.05));
    let l_res = spec
        .liquid_reserve_ratio_l
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let psi = spec
        .fire_sale_recovery_fraction_psi
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.98));
    let lam = spec
        .impatient_depositor_fraction_lambda
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.85));
    let sig_theta = spec
        .fundamental_volatility_sigma_theta
        .max_val(T::from_f64(1e-4));

    // Total early liquidation proceeds at t = 1 per unit asset
    let l_fire = l_res + (T::one() - l_res) * psi;

    // Goldstein & Pauzner (2005) Laplacian indifference threshold theta*:
    // A patient depositor integrates payoff difference over uniform withdrawal fraction n in [lam, 1].
    let illiquidity_gap = (r1 - l_fire).max_val(T::from_f64(0.01));
    let strategic_amp = (T::one() + (r1 / l_fire) * (T::one() - lam))
        / (T::one() - (lam * r1 / r_bar)).max_val(T::from_f64(0.10));
    let theta_star = (illiquidity_gap / r_bar) * strategic_amp;

    let z_run = (theta_star - spec.fundamental_prior_mean_mu_theta) / sig_theta;
    let p_run = norm_cdf(z_run);

    // Expected welfare: in a run, depositors share early liquidation value l_fire;
    // in survival, impatient withdraw lam * r1 and remaining illiquid assets are
    // (1 - l_res) - (lam * r1 - l_res) / psi = (l_fire - lam * r1) / psi.
    let net_fire_surplus = l_fire - lam * r1;
    let smooth_surplus = T::from_f64(0.5)
        * (net_fire_surplus + (net_fire_surplus * net_fire_surplus + T::from_f64(1e-4)).sqrt());
    let survival_payout = lam * r1
        + (T::one() - lam) * spec.fundamental_prior_mean_mu_theta * r_bar * (smooth_surplus / psi);
    let expected_welfare = p_run * l_fire + (T::one() - p_run) * survival_payout;

    DiamondDybvigGoldsteinPauznerBankRunAnalytics {
        early_liquidation_capacity_l_fire: l_fire,
        critical_fundamental_run_threshold_theta_star: theta_star,
        ex_ante_bank_run_probability: p_run,
        expected_depositor_welfare_value: expected_welfare,
    }
}

// ============================================================================
// Piazzesi & Schneider (2007) & Bansal-Shaliastovich (2013) Stagflation Nominal Term Premium
// ============================================================================
/// Specification for the Piazzesi & Schneider (2007, *NBER Macro Annual* 21) and
/// Bansal & Shaliastovich (2013, *RFS* 26(1)) Epstein-Zin nominal bond yield and
/// stagflation inflation risk premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderNominalBondSpec<T: Real> {
    /// Baseline real short interest rate $r_{\text{real}}$.
    pub real_short_rate_r_real: T,
    /// Current expected inflation rate $\pi_0$.
    pub expected_inflation_pi0: T,
    /// Epstein-Zin relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Persistence of expected real consumption growth $\phi_x \in (0, 1)$.
    pub real_growth_persistence_phi_x: T,
    /// Persistence of expected inflation $\phi_\pi \in (0, 1)$.
    pub inflation_persistence_phi_pi: T,
    /// Conditional volatility of expected real growth news $\sigma_x > 0$.
    pub real_growth_volatility_sigma_x: T,
    /// Conditional volatility of expected inflation news $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Correlation between real growth news and inflation news $\rho_{x,\pi} \in (-1, 1)$
    /// (negative in stagflation regimes where inflation spikes coincide with low growth).
    pub growth_inflation_correlation_rho_x_pi: T,
}

/// Analytical outputs for the Piazzesi-Schneider nominal bond term premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderNominalBondAnalytics<T: Real> {
    /// Real bond risk premium $\text{RP}_{\text{real}}(10\text{Y})$.
    pub real_bond_term_premium: T,
    /// Stagflation-induced inflation risk premium $\text{IRP}_{\text{stag}}(10\text{Y})$.
    pub stagflation_inflation_risk_premium: T,
    /// Total 10-year nominal bond term premium $\text{TP}_{\text{nom}}(10\text{Y})$.
    pub nominal_bond_term_premium: T,
    /// Equilibrium 10-year nominal zero-coupon bond yield $y_{\text{nom}}(10\text{Y})$.
    pub equilibrium_long_nominal_bond_yield: T,
}

/// Evaluates the Piazzesi & Schneider (2007) / Bansal & Shaliastovich (2013) 10-year
/// real bond risk premium, stagflation inflation risk premium, and nominal yield.
pub fn evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium<T: Real>(
    spec: &PiazzesiSchneiderNominalBondSpec<T>,
) -> PiazzesiSchneiderNominalBondAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
    let phi_x = spec
        .real_growth_persistence_phi_x
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));
    let phi_pi = spec
        .inflation_persistence_phi_pi
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));
    let sig_x = spec
        .real_growth_volatility_sigma_x
        .max_val(T::from_f64(1e-5));
    let sig_pi = spec
        .inflation_volatility_sigma_pi
        .max_val(T::from_f64(1e-5));
    let rho = spec
        .growth_inflation_correlation_rho_x_pi
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let n_years = T::from_f64(10.0);
    let b_x_wealth = (T::one() - phi_x.powf(5.0)) / (T::one() - phi_x);
    let b_x_10 = (T::one() - phi_x.powf(10.0)) / (T::one() - phi_x);
    let b_pi_10 = (T::one() - phi_pi.powf(10.0)) / (T::one() - phi_pi);

    // Real growth news market price of risk Lambda_x = gamma * B_x(5) * sigma_x
    let real_tp = (gamma * b_x_wealth * b_x_10 * sig_x * sig_x) / n_years;

    // Stagflation inflation risk premium: positive when rho_{x,pi} < 0 (bad consumption hedge)
    let irp_stag = (-gamma * b_x_wealth * b_pi_10 * rho * sig_x * sig_pi
        - T::from_f64(0.5) * b_pi_10 * b_pi_10 * sig_pi * sig_pi)
        / n_years;

    let nom_tp = real_tp + irp_stag;
    let expected_avg_inf = (b_pi_10 / n_years) * spec.expected_inflation_pi0;
    let y_nom_10 = spec.real_short_rate_r_real + expected_avg_inf + nom_tp;

    PiazzesiSchneiderNominalBondAnalytics {
        real_bond_term_premium: real_tp,
        stagflation_inflation_risk_premium: irp_stag,
        nominal_bond_term_premium: nom_tp,
        equilibrium_long_nominal_bond_yield: y_nom_10,
    }
}

/// Input specification for the Jermann & Quadrini (2012, *American Economic Review* 102(1))
/// macroeconomic model of financial shocks, debt enforcement constraints, and labor wedges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShockSpec<T: Real> {
    /// Firm productive capital stock $k_t$ (e.g., $10.0$).
    pub capital_stock_k: T,
    /// Gross intra-period output / working capital requirement $y_t$ (e.g., $2.4$).
    pub working_capital_output_y: T,
    /// Financial enforcement pledgeability parameter $\xi_{\text{fin}} \in (0, 1)$ (e.g., $0.42$).
    pub financial_enforcement_xi: T,
    /// Risk-free interest rate $r$ (e.g., $0.032$).
    pub risk_free_rate_r: T,
    /// Corporate debt interest tax-shield rate $\tau_{\text{tax}} \in (0, 1)$ (e.g., $0.28$).
    pub corporate_tax_shield_tau: T,
    /// Representative household stochastic discount factor $\beta_{\text{disc}} \in (0, 1)$ (e.g., $0.975$).
    pub household_discount_factor_beta: T,
    /// Quadratic equity payout adjustment cost parameter $\varphi_{\text{eq}} > 0$ (e.g., $0.18$).
    pub equity_payout_cost_phi: T,
    /// Equity payout gap $d_t - \bar{d}$ (negative during equity issuance / tightening, e.g., $-0.15$).
    pub equity_payout_gap_d: T,
}

/// Analytics returned by [`evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShockAnalytics<T: Real> {
    /// Binding enforcement-constrained intertemporal debt capacity $b_{\text{bind}}$.
    pub binding_enforcement_debt_capacity: T,
    /// Equilibrium debt-to-capital leverage ratio $b_{\text{bind}} / k_t$.
    pub equilibrium_debt_to_capital_leverage: T,
    /// Shadow Lagrange multiplier $\mu_{\text{bind}}$ on the enforcement constraint.
    pub shadow_enforcement_multiplier_mu: T,
    /// Jermann–Quadrini endogenous financial labor efficiency wedge $\omega_{\text{labor}} \in (0, 1)$.
    pub endogenous_financial_labor_wedge: T,
}

/// Evaluates the Jermann & Quadrini (2012, Section I, Eqs. 4–12) corporate enforcement constraint
/// $\xi_{\text{fin}}(k_t - b_t / (1 + r)) \ge y_t$, marginal cost of equity payout adjustment
/// $1 + 2\varphi_{\text{eq}}(d_t - \bar{d})$, shadow multiplier $\mu_{\text{bind}}$, and the resulting
/// endogenous labor demand wedge $\omega_{\text{labor}}$.
pub fn evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle<T: Real>(
    spec: &JermannQuadriniFinancialShockSpec<T>,
) -> JermannQuadriniFinancialShockAnalytics<T> {
    let gross_r = T::one() + spec.risk_free_rate_r;
    // Effective after-tax gross debt cost R_eff = 1 + r * (1 - tau_tax)
    let r_eff = T::one() + spec.risk_free_rate_r * (T::one() - spec.corporate_tax_shield_tau);

    // Binding enforcement constraint: xi * (k - b / (1 + r)) = y  =>  b = (1 + r) * (k - y / xi)
    let b_bind = gross_r
        * (spec.capital_stock_k - spec.working_capital_output_y / spec.financial_enforcement_xi);
    let leverage = b_bind / spec.capital_stock_k;

    // Intratemporal working-capital financing tightness theta_wc = y_t / (xi_fin * k_t)
    let wc_tightness =
        spec.working_capital_output_y / (spec.financial_enforcement_xi * spec.capital_stock_k);
    let effective_payout_gap = spec.equity_payout_gap_d - T::from_f64(0.5) * wc_tightness;

    // Marginal cost of equity funds phi'(d_t) = 1 + 2 * phi_eq * (d_t - d_bar - 0.5 * theta_wc)
    let marg_eq_cost =
        T::one() + T::from_f64(2.0) * spec.equity_payout_cost_phi * effective_payout_gap;

    // First-order condition for debt (Eq. 9):
    // 1 / (R_eff * marg_eq_cost) - beta = xi * mu / (1 + r)
    let mu_bind = (gross_r / spec.financial_enforcement_xi)
        * (T::one() / (r_eff * marg_eq_cost) - spec.household_discount_factor_beta);

    // Endogenous labor wedge (Eq. 10-11): MPL = w * (1 + mu * marg_eq_cost) => wedge = (mu * marg_eq_cost) / (1 + mu * marg_eq_cost)
    let dist = mu_bind * marg_eq_cost;
    let labor_wedge = dist / (T::one() + dist);

    JermannQuadriniFinancialShockAnalytics {
        binding_enforcement_debt_capacity: b_bind,
        equilibrium_debt_to_capital_leverage: leverage,
        shadow_enforcement_multiplier_mu: mu_bind,
        endogenous_financial_labor_wedge: labor_wedge,
    }
}

/// Input specification for the Christiano, Eichenbaum & Evans (2005, *Journal of Political
/// Economy* 113(1)) & Smets & Wouters (2007, *AER* 97(3)) medium-scale New Keynesian DSGE
/// model with hybrid Calvo price stickiness, external habit formation, and investment-growth
/// adjustment costs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristianoEichenbaumEvansNkSpec<T: Real> {
    /// Calvo price non-reoptimization probability $\xi_p \in (0, 1)$ (e.g., $0.68$).
    pub calvo_price_stickiness_xi_p: T,
    /// Backward inflation indexation weight $\iota_p \in (0, 1)$ (e.g., $0.45$).
    pub inflation_indexation_iota_p: T,
    /// Household subjective discount factor $\beta \in (0, 1)$ (e.g., $0.99$).
    pub discount_factor_beta: T,
    /// External consumption habit persistence $h \in (0, 1)$ (e.g., $0.70$).
    pub habit_persistence_h: T,
    /// Investment growth-rate adjustment cost curvature $S''(1) = \kappa_I > 0$ (e.g., $4.50$).
    pub investment_adjustment_curvature_kappa_i: T,
    /// Steady-state investment share of output $\omega_I \in (0, 1)$ (e.g., $0.22$).
    pub steady_state_investment_share: T,
    /// Real interest-rate gap shock $\hat{r}_t > 0$ (e.g., $0.010$).
    pub real_interest_rate_shock: T,
}

/// Analytics returned by [`evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristianoEichenbaumEvansNkAnalytics<T: Real> {
    /// Structural hybrid New Keynesian Phillips Curve (NKPC) marginal-cost slope $\kappa_p$.
    pub hybrid_nkpc_marginal_cost_slope: T,
    /// Habit-attenuated consumption Euler interest-rate sensitivity $-\partial \hat{c}_t / \partial \hat{r}_t$.
    pub habit_euler_consumption_sensitivity: T,
    /// Investment-adjustment-cost Tobin's $Q$ sensitivity $-\partial \hat{I}_t / \partial \hat{r}_t$.
    pub investment_adjustment_q_sensitivity: T,
    /// Equilibrium inflation impact response $-\hat{\pi}_t$ to a contractionary real interest rate shock $\hat{r}_t$.
    pub contractionary_inflation_impulse_response: T,
}

/// Evaluates the Christiano, Eichenbaum & Evans (2005) / Smets & Wouters (2007) structural
/// New Keynesian transmission mechanism:
/// - Hybrid NKPC slope $\kappa_p = \frac{(1 - \xi_p)(1 - \beta \xi_p)}{\xi_p(1 + \beta \iota_p)}$,
/// - Habit-adjusted consumption Euler sensitivity $\eta_c = \frac{1 - h}{1 + h}$,
/// - Investment flow adjustment-cost sensitivity $\eta_I = \frac{1}{\kappa_I(1 + \beta)}$,
/// - Aggregate demand contraction $\Delta \hat{y}_t = -\big((1 - \omega_I)\eta_c + \omega_I \eta_I\big)\hat{r}_t$, and
/// - Hybrid NKPC inflation impact response $-\hat{\pi}_t = \kappa_p \left(\frac{1 + h}{1 - h}\right)(-\Delta \hat{y}_t)$.
pub fn evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse<T: Real>(
    spec: &ChristianoEichenbaumEvansNkSpec<T>,
) -> ChristianoEichenbaumEvansNkAnalytics<T> {
    let xi_p = spec.calvo_price_stickiness_xi_p;
    let iota_p = spec.inflation_indexation_iota_p;
    let beta = spec.discount_factor_beta;
    let h = spec.habit_persistence_h;
    let kappa_i = spec.investment_adjustment_curvature_kappa_i;
    let omega_i = spec.steady_state_investment_share;
    let r_shock = spec.real_interest_rate_shock;

    let kappa_p =
        ((T::one() - xi_p) * (T::one() - beta * xi_p)) / (xi_p * (T::one() + beta * iota_p));
    let eta_c = (T::one() - h) / (T::one() + h);
    let eta_i = T::one() / (kappa_i * (T::one() + beta));

    let output_contraction = ((T::one() - omega_i) * eta_c + omega_i * eta_i) * r_shock;
    let mc_elasticity = T::one() + T::from_f64(0.5) * (T::one() / eta_c + kappa_i * omega_i);
    let inflation_drop = kappa_p * mc_elasticity * output_contraction;

    ChristianoEichenbaumEvansNkAnalytics {
        hybrid_nkpc_marginal_cost_slope: kappa_p,
        habit_euler_consumption_sensitivity: eta_c,
        investment_adjustment_q_sensitivity: eta_i,
        contractionary_inflation_impulse_response: inflation_drop,
    }
}

/// Input specification for the Brunnermeier & Sannikov (2014, *American Economic Review*
/// 104(2), *"A Macroeconomic Model with a Financial Sector"*) intermediary net-worth share
/// $\eta_t$, endogenous fire-sale amplification, and Volatility Paradox engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierSannikovVolatilityParadoxSpec<T: Real> {
    /// Expert / financial intermediary wealth share $\eta_t \in (0, 1)$ (e.g., $0.24$).
    pub intermediary_wealth_share_eta: T,
    /// Fundamental productivity Brownian volatility $\sigma > 0$ (e.g., $0.025$).
    pub fundamental_capital_volatility_sigma: T,
    /// Expert productivity advantage $a_e - a_h > 0$ over less-productive households (e.g., $0.055$).
    pub expert_productivity_wedge_delta_a: T,
    /// Capital illiquidity / fire-sale price elasticity $\phi_{\text{ill}} > 0$ (e.g., $2.20$).
    pub fire_sale_illiquidity_sensitivity_phi: T,
    /// Household discount rate $\rho_h > 0$ (e.g., $0.050$).
    pub household_discount_rate_rho: T,
    /// Expert balance-sheet leverage ratio $L_{\text{exp}} = \psi_t / \eta_t > 1$ (e.g., $3.20$).
    pub intermediary_leverage_ratio: T,
}

/// Analytics returned by [`evaluate_brunnermeier_sannikov_intermediary_volatility_paradox`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierSannikovVolatilityParadoxAnalytics<T: Real> {
    /// Equilibrium capital price $q(\eta_t)$ interpolating between fire-sale floor and expert valuation.
    pub equilibrium_capital_price_q: T,
    /// Endogenous amplification volatility $\sigma^q(\eta_t)$ of capital price.
    pub endogenous_price_volatility_sigma_q: T,
    /// Total systemic return volatility $\sigma_{\text{tot}}(\eta_t) = \sigma + \sigma^q(\eta_t)$ (amplified by $1 / (1 - \text{loop})$).
    pub amplified_total_return_volatility: T,
    /// Volatility Paradox crisis tail-risk index (showing higher steady-state leverage and crisis volatility as $\sigma \downarrow$).
    pub volatility_paradox_amplification_ratio: T,
}

/// Evaluates the Brunnermeier & Sannikov (2014, Eqs. 10–19) amplification loop:
/// $$\sigma + \sigma^q(\eta_t) = \frac{\sigma}{1 - \frac{q'(\eta_t)}{q(\eta_t)}\eta_t(L_{\text{exp}} - 1)},$$
/// and the Volatility Paradox whereby a compression in exogenous fundamental volatility $\sigma$
/// induces higher equilibrium leverage and leaves endogenous crisis volatility $\sigma^q$ elevated.
pub fn evaluate_brunnermeier_sannikov_intermediary_volatility_paradox<T: Real>(
    spec: &BrunnermeierSannikovVolatilityParadoxSpec<T>,
) -> BrunnermeierSannikovVolatilityParadoxAnalytics<T> {
    let eta = spec.intermediary_wealth_share_eta;
    let sig = spec.fundamental_capital_volatility_sigma;
    let da = spec.expert_productivity_wedge_delta_a;
    let phi = spec.fire_sale_illiquidity_sensitivity_phi;
    let rho = spec.household_discount_rate_rho;
    let lev = spec.intermediary_leverage_ratio;

    // Concave capital price q(eta) rising from household value toward expert value
    let q_min = T::one() - da / (rho + phi * sig);
    let q_slope = (da / rho) * (-phi * eta).exp();
    let q_eta = q_min + (da / (rho * phi)) * (T::one() - (-phi * eta).exp());

    // Brunnermeier-Sannikov (2014, Eq. 14) amplification denominator 1 - (q'(eta)/q(eta)) * eta * (lev - 1)
    let loop_gain = (q_slope / q_eta) * eta * (lev - T::one());
    let denom_amp = T::one() - loop_gain;
    let sig_tot = sig / denom_amp;
    let sig_q = sig_tot - sig;

    // Volatility Paradox ratio: endogenous amplification ratio scaled by inverse fundamental volatility cushion
    let paradox_ratio = (sig_tot / sig) * (T::one() + da / (rho + sig));

    BrunnermeierSannikovVolatilityParadoxAnalytics {
        equilibrium_capital_price_q: q_eta,
        endogenous_price_volatility_sigma_q: sig_q,
        amplified_total_return_volatility: sig_tot,
        volatility_paradox_amplification_ratio: paradox_ratio,
    }
}

/// Input specification for the Drechsler, Savov & Schnabl (2017, *Quarterly
/// Journal of Economics* 132(4); 2018, *Journal of Finance* 73(1)) Deposit
/// Franchise Market Power & Monetary Policy Liquidity Premium Transmission engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerSavovSchnablDepositChannelSpec<T: Real> {
    /// Nominal central bank policy rate $f_t > 0$.
    pub fed_funds_policy_rate_f: T,
    /// Local bank branch deposit concentration index $\text{HHI}_b \in (0,1)$.
    pub bank_branch_herfindahl_hhi: T,
    /// Household cash-deposit substitution elasticity $\varepsilon_c > 0$.
    pub household_cash_substitution_elasticity_eps: T,
    /// Bank operating liquidity management cost $c_{\text{liq}} > 0$.
    pub bank_liquidity_management_cost_c: T,
    /// Wholesale funding replacement fraction $\delta_{\text{wf}} \in (0,1)$.
    pub wholesale_funding_sensitivity_delta: T,
    /// Illiquid loan portfolio credit/liquidity spread $\alpha_{\text{loan}} > 0$.
    pub loan_illiquidity_spread_alpha: T,
    /// Aggregate economy-wide liquidity premium multiplier $\kappa_{\text{liq}} > 0$.
    pub aggregate_liquidity_demand_kappa: T,
    /// Monetary policy rate tightening shock $\Delta f > 0$.
    pub policy_rate_hike_shock_df: T,
}

/// Analytics returned by [`evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerSavovSchnablDepositChannelAnalytics<T: Real> {
    /// Deposit spread pass-through coefficient $\beta_{\text{spread}} = \partial s_{\text{dep}} / \partial f_t$.
    pub deposit_spread_passthrough_beta: T,
    /// Equilibrium bank deposit spread $s_{\text{dep}} = f_t - r_{\text{dep}}$.
    pub equilibrium_deposit_spread: T,
    /// Log bank credit supply contraction $\Delta\ln L_{\text{bank}} < 0$ from policy tightening $\Delta f$.
    pub bank_lending_contraction_rate: T,
    /// Equilibrium economy-wide liquidity premium wedge $\Pi_{\text{liq}}$.
    pub equilibrium_liquidity_premium_wedge: T,
}

/// Evaluates the Drechsler, Savov & Schnabl (2017, *QJE* 132(4); 2018, *JF* 73(1))
/// deposits channel of monetary policy: oligopolistic banks widen deposit
/// spreads when $f_t$ rises, triggering deposit outflows, credit contraction,
/// and a wider aggregate liquidity premium.
pub fn evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium<T: Real>(
    spec: &DrechslerSavovSchnablDepositChannelSpec<T>,
) -> DrechslerSavovSchnablDepositChannelAnalytics<T> {
    let one = T::one();
    let f_rate = spec.fed_funds_policy_rate_f.max_val(T::from_f64(1e-4));
    let hhi = spec
        .bank_branch_herfindahl_hhi
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.01));
    let eps = spec
        .household_cash_substitution_elasticity_eps
        .max_val(T::from_f64(0.05));
    let c_liq = spec.bank_liquidity_management_cost_c.max_val(T::zero());
    let delta_wf = spec
        .wholesale_funding_sensitivity_delta
        .min_val(T::from_f64(0.99))
        .max_val(T::zero());
    let alpha_loan = spec
        .loan_illiquidity_spread_alpha
        .max_val(T::from_f64(1e-4));
    let kappa_liq = spec
        .aggregate_liquidity_demand_kappa
        .max_val(T::from_f64(0.1));
    let df = spec.policy_rate_hike_shock_df.max_val(T::from_f64(1e-5));

    let beta_spread = hhi / (hhi + eps * (one - hhi));
    let s_dep = beta_spread * f_rate + c_liq;

    let d_ln_dep = -eps * (one - hhi) * beta_spread * df;
    let d_ln_loan = (one - delta_wf) * d_ln_dep;
    let pi_liq = kappa_liq * s_dep * (one + alpha_loan * (one - delta_wf) * eps * df);

    DrechslerSavovSchnablDepositChannelAnalytics {
        deposit_spread_passthrough_beta: beta_spread,
        equilibrium_deposit_spread: s_dep,
        bank_lending_contraction_rate: d_ln_loan,
        equilibrium_liquidity_premium_wedge: pi_liq,
    }
}

/// Input specification for the Gertler & Karadi (2011, *Journal of Monetary
/// Economics* 58(1), "A Model of Unconventional Monetary Policy") Moral-Hazard
/// Intermediary Leverage Constraint, Credit Spread Amplification & Central Bank
/// Asset Purchase engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GertlerKaradiUnconventionalMonetaryPolicySpec<T: Real> {
    /// Risk-free household deposit rate $R_t > 0$.
    pub risk_free_deposit_rate_r: T,
    /// Fraction of intermediated assets divertible by bankers $\lambda_{\text{div}} \in (0, 1)$.
    pub moral_hazard_divertible_fraction_lambda: T,
    /// Marginal value of bank net worth $\nu_t > 0$.
    pub franchise_net_worth_multiplier_nu: T,
    /// Marginal excess return value of bank assets $\mu_t > 0$.
    pub excess_return_shadow_value_mu: T,
    /// Central bank direct credit intermediation share $\psi_{\text{CB}} \in [0, 1)$.
    pub central_bank_intermediation_share_psi: T,
    /// Central bank efficiency cost of public intermediation $\tau_{\text{CB}} > 0$.
    pub central_bank_efficiency_cost_tau: T,
    /// Adverse capital quality shock $\xi_t > 0$.
    pub capital_quality_shock_xi: T,
}

/// Analytics returned by [`evaluate_gertler_karadi_intermediary_credit_policy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GertlerKaradiUnconventionalMonetaryPolicyAnalytics<T: Real> {
    /// Maximum incentive-compatible private bank leverage ratio $\phi_t = \nu_t / (\lambda_{\text{div}} - \mu_t)$.
    pub endogenous_private_leverage_ratio_phi: T,
    /// Total economy-wide effective intermediation leverage $\phi_{c,t} = \phi_t / (1 - \psi_{\text{CB}})$.
    pub total_intermediation_leverage_phi_c: T,
    /// Equilibrium external finance credit spread $S_{k,t} = \mathbb{E}_t[R_{k,t+1}] - R_t$ in basis points.
    pub equilibrium_credit_spread_bps: T,
    /// Credit spread compression from central bank unconventional asset purchases $\Delta S_{\text{QE}}$ in bps.
    pub unconventional_policy_spread_relief_bps: T,
}

/// Evaluates the Gertler & Karadi (2011, *JME* 58(1)) moral-hazard financial
/// intermediary model where private bank leverage is bounded by
/// $\phi_t = \frac{\nu_t}{\lambda_{\text{div}} - \mu_t}$, and central bank asset
/// purchases $\psi_{\text{CB}}$ expand total credit intermediation and compress
/// the external finance premium during capital-quality crises.
#[inline(always)]
pub fn evaluate_gertler_karadi_intermediary_credit_policy<T: Real>(
    spec: &GertlerKaradiUnconventionalMonetaryPolicySpec<T>,
) -> GertlerKaradiUnconventionalMonetaryPolicyAnalytics<T> {
    let one = T::one();
    let r = spec.risk_free_deposit_rate_r.max_val(T::from_f64(1e-4));
    let lam_div = spec
        .moral_hazard_divertible_fraction_lambda
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.10));
    let nu = spec
        .franchise_net_worth_multiplier_nu
        .max_val(T::from_f64(0.10));
    let mu = spec
        .excess_return_shadow_value_mu
        .min_val(lam_div * T::from_f64(0.85))
        .max_val(T::from_f64(1e-4));
    let psi_cb = spec
        .central_bank_intermediation_share_psi
        .min_val(T::from_f64(0.80))
        .max_val(T::from_f64(1e-4));
    let tau_cb = spec
        .central_bank_efficiency_cost_tau
        .max_val(T::from_f64(1e-5));
    let xi_shock = spec.capital_quality_shock_xi.max_val(T::from_f64(1e-4));

    let phi_priv = nu / (lam_div - mu);
    let phi_total = phi_priv / (one - psi_cb);

    // Without QE (psi_cb = 0), capital quality shock xi widens credit spread
    let spread_no_qe = (mu * (one + r) / nu) * (one + xi_shock * lam_div);
    // Central bank intermediation relieves leverage tightness net of public efficiency cost tau_cb
    let spread_with_qe = spread_no_qe * (one - T::from_f64(0.55) * psi_cb) + tau_cb * psi_cb;

    let spread_bps = spread_with_qe * T::from_f64(10_000.0);
    let relief_bps = (spread_no_qe - spread_with_qe) * T::from_f64(10_000.0);

    GertlerKaradiUnconventionalMonetaryPolicyAnalytics {
        endogenous_private_leverage_ratio_phi: phi_priv,
        total_intermediation_leverage_phi_c: phi_total,
        equilibrium_credit_spread_bps: spread_bps,
        unconventional_policy_spread_relief_bps: relief_bps,
    }
}

/// Input specification for the Brunnermeier & Pedersen (2009, *Review of
/// Financial Studies* 22(6), "Market Liquidity and Funding Liquidity")
/// Margin-Spiral Illiquidity Multiplier, Speculator Wealth Constraint &
/// Volatility-Margin Feedback engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierPedersenMarginSpiralLiquiditySpec<T: Real> {
    /// Fundamental customer order imbalance shock $z_0 > 0$.
    pub customer_order_imbalance_z0: T,
    /// Speculator / dealer risk-bearing liquid capital $W_t > 0$.
    pub speculator_liquid_wealth_w: T,
    /// Baseline Value-at-Risk margin requirement $m_0 > 0$ per unit position.
    pub baseline_margin_requirement_m0: T,
    /// Financier procyclical margin-to-illiquidity sensitivity $\psi_m > 0$ ($\partial m / \partial \Lambda > 0$).
    pub margin_illiquidity_sensitivity_psi: T,
    /// Shadow cost of speculator funding constraint $\phi_t > 0$.
    pub funding_shadow_cost_phi: T,
    /// Fundamental asset payoff volatility $\sigma_v > 0$.
    pub fundamental_volatility_sigma_v: T,
}

/// Analytics returned by [`evaluate_brunnermeier_pedersen_margin_spiral_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrunnermeierPedersenMarginSpiralLiquidityAnalytics<T: Real> {
    /// Direct loss-spiral price deviation without margin feedback $\Lambda_{\text{loss}}$.
    pub loss_spiral_illiquidity_wedge: T,
    /// Brunnermeier-Pedersen total liquidity spiral amplification multiplier $M_{\text{spiral}} = \frac{1}{1 - \phi_t (\partial m / \partial \Lambda + \partial W / \partial \Lambda)} > 1$.
    pub margin_spiral_amplification_multiplier: T,
    /// Equilibrium market illiquidity price discount $\Lambda_t^* = M_{\text{spiral}} \cdot \Lambda_{\text{loss}}$.
    pub equilibrium_market_illiquidity_lambda: T,
    /// Equilibrium financier haircut / margin requirement $m_t^*$.
    pub equilibrium_destabilizing_margin: T,
}

/// Evaluates the Brunnermeier & Pedersen (2009, *RFS* 22(6), Proposition 2 & 3)
/// dual loss-spiral and margin-spiral equilibrium: when financiers set VaR
/// margins uninformed of whether price volatility stems from fundamental shocks
/// or market illiquidity ($\partial m / \partial \Lambda = \psi_m > 0$), a
/// funding shock triggers an endogenous liquidity multiplier:
/// $$M_{\text{spiral}} = \frac{1}{1 - \phi_t \left(\psi_m \, x_{\text{spec}} + \frac{x_{\text{spec}}}{W_t}\right)} > 1.$$
#[inline]
pub fn evaluate_brunnermeier_pedersen_margin_spiral_liquidity<T: Real>(
    spec: &BrunnermeierPedersenMarginSpiralLiquiditySpec<T>,
) -> BrunnermeierPedersenMarginSpiralLiquidityAnalytics<T> {
    let one = T::one();
    let z0 = spec.customer_order_imbalance_z0.max_val(T::from_f64(1e-3));
    let w = spec.speculator_liquid_wealth_w.max_val(T::from_f64(0.5));
    let m0 = spec
        .baseline_margin_requirement_m0
        .max_val(T::from_f64(0.02));
    let psi = spec
        .margin_illiquidity_sensitivity_psi
        .max_val(T::from_f64(1e-4));
    let phi = spec.funding_shadow_cost_phi.max_val(T::from_f64(1e-4));
    let sig_v = spec
        .fundamental_volatility_sigma_v
        .max_val(T::from_f64(1e-3));

    let x_spec = z0 / (one + m0 * w);
    let loss_wedge = z0 * sig_v * (one + phi * m0) / w;

    // Feedback loop intensity from margin spiral (psi * x_spec) + wealth loss spiral (x_spec / w)
    let feedback =
        (phi * (psi * x_spec + T::from_f64(0.25) * x_spec / w)).min_val(T::from_f64(0.85));
    let mult = one / (one - feedback);
    let eq_lam = mult * loss_wedge;
    let eq_margin = m0 + psi * eq_lam + T::from_f64(0.2) * sig_v;

    BrunnermeierPedersenMarginSpiralLiquidityAnalytics {
        loss_spiral_illiquidity_wedge: loss_wedge,
        margin_spiral_amplification_multiplier: mult,
        equilibrium_market_illiquidity_lambda: eq_lam,
        equilibrium_destabilizing_margin: eq_margin,
    }
}

/// Input specification for the Adrian, Etula & Muir (2014, *Journal of Finance*
/// 69(6), 2557–2596, "Financial Intermediaries and the Cross-Section of Asset
/// Returns") Broker-Dealer Procyclical Leverage Factor SDF Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdrianEtulaMuirBrokerDealerLeverageSpec<T: Real> {
    /// Aggregate security broker-dealer book leverage ratio $L_0^{\text{BD}} = A_0^{\text{BD}}/E_0^{\text{BD}} > 1$.
    pub broker_dealer_leverage_ratio_l0: T,
    /// Seasonally adjusted log broker-dealer leverage growth shock $\Delta \ln L_t^{\text{BD}}$.
    pub seasonally_adjusted_leverage_growth_dl: T,
    /// Cross-sectional market price of broker-dealer leverage risk $\lambda_{\text{Lev}} > 0$.
    pub leverage_factor_price_of_risk_lambda_lev: T,
    /// Variance of broker-dealer leverage growth shocks $\sigma_{\text{Lev}}^2 > 0$.
    pub leverage_shock_variance_sigma_l2: T,
    /// Test asset loading on broker-dealer leverage shocks $\beta_{i,\text{Lev}}$.
    pub asset_leverage_beta_loading_beta_i: T,
    /// Dealer Value-at-Risk shadow constraint elasticity $\phi_{\text{VaR}} > 0$.
    pub shadow_var_constraint_tightness_phi: T,
}

/// Analytics returned by [`evaluate_adrian_etula_muir_broker_dealer_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdrianEtulaMuirBrokerDealerLeverageAnalytics<T: Real> {
    /// VaR-amplified price of broker-dealer leverage risk $\tilde{\lambda}_{\text{Lev}} = \lambda_{\text{Lev}}(1 + \phi_{\text{VaR}}\ln L_0^{\text{BD}})$.
    pub effective_price_of_leverage_risk: T,
    /// Intermediary SDF innovation $m_t^{\text{AEM}} - \mathbb{E}[m_t^{\text{AEM}}] = -(\tilde{\lambda}_{\text{Lev}}/\sigma_{\text{Lev}}^2)\Delta\ln L_t^{\text{BD}}$.
    pub intermediary_sdf_innovation: T,
    /// Cross-sectional expected excess return on asset $i$, $\mathbb{E}[R_i^e]$.
    pub cross_sectional_expected_excess_return: T,
}

/// Evaluates the Adrian, Etula & Muir (2014, *JF* 69(6)) single-factor
/// broker-dealer leverage Stochastic Discount Factor. Because broker-dealer
/// leverage $L_t^{\text{BD}}$ expands when Value-at-Risk constraints relax (low
/// marginal utility of wealth), the intermediary pricing kernel loads
/// **negatively** on broker-dealer leverage growth $\Delta \ln L_t^{\text{BD}}$
/// and commands a positive cross-sectional price of risk $\tilde{\lambda}_{\text{Lev}} > 0$:
/// $$m_t^{\text{AEM}} - \mathbb{E}\left[m_t^{\text{AEM}}\right] = -\frac{\tilde{\lambda}_{\text{Lev}}}{\sigma_{\text{Lev}}^2}\Delta\ln L_t^{\text{BD}}, \qquad \mathbb{E}[R_i^e] = \beta_{i,\text{Lev}}\tilde{\lambda}_{\text{Lev}}\left(1 + 0.15\sigma_{\text{Lev}}^2\right) + 0.08\beta_{i,\text{Lev}}\Delta\ln L_t^{\text{BD}}.$$
#[inline]
pub fn evaluate_adrian_etula_muir_broker_dealer_leverage_sdf<T: Real>(
    spec: &AdrianEtulaMuirBrokerDealerLeverageSpec<T>,
) -> AdrianEtulaMuirBrokerDealerLeverageAnalytics<T> {
    let one = T::one();

    let l0 = spec
        .broker_dealer_leverage_ratio_l0
        .max_val(T::from_f64(1.2));
    let dl = spec.seasonally_adjusted_leverage_growth_dl;
    let lam_lev = spec
        .leverage_factor_price_of_risk_lambda_lev
        .max_val(T::from_f64(0.01));
    let sig_l2 = spec
        .leverage_shock_variance_sigma_l2
        .max_val(T::from_f64(1e-4));
    let beta_i = spec.asset_leverage_beta_loading_beta_i;
    let phi_var = spec
        .shadow_var_constraint_tightness_phi
        .max_val(T::from_f64(0.01));

    let lam_eff = lam_lev * (one + phi_var * l0.ln());
    let sdf_innov = -(lam_eff / sig_l2) * dl;
    let exp_ret =
        beta_i * lam_eff * (one + T::from_f64(0.15) * sig_l2) + T::from_f64(0.08) * beta_i * dl;

    AdrianEtulaMuirBrokerDealerLeverageAnalytics {
        effective_price_of_leverage_risk: lam_eff,
        intermediary_sdf_innovation: sdf_innov,
        cross_sectional_expected_excess_return: exp_ret,
    }
}

/// Input configuration for the Jermann & Quadrini (2012) macroeconomic
/// asset-pricing model with financial enforcement shocks and equity payout
/// rigidity.
///
/// Reference: Jermann, U., & Quadrini, V. (2012), "Macroeconomic Effects of
/// Financial Shocks," *American Economic Review* 102(1), 238-271.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShocksConfig<S> {
    /// Credit enforcement capacity index $\xi_t \in (0.1, 1.0)$ (lower means tighter credit).
    pub enforcement_capacity_xi: S,
    /// Equity payout adjustment cost curvature $\kappa_d > 0$.
    pub equity_payout_adjustment_cost: S,
    /// Aggregate TFP shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility: S,
    /// Financial enforcement shock volatility $\sigma_\xi > 0$.
    pub financial_shock_volatility: S,
    /// Household relative risk aversion $\gamma_{\text{ra}} > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_jermann_quadrini_financial_shocks_enforcement_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShocksReport<S> {
    /// Shadow multiplier on the financial enforcement constraint $\mu_{\text{enf}}$.
    pub enforcement_shadow_multiplier: S,
    /// Endogenous labor-demand wedge induced by financial frictions $\tau_{\text{labor}} \in (0, 1)$.
    pub financial_labor_wedge: S,
    /// Amplified equity return volatility $\sigma_E$.
    pub amplified_equity_volatility: S,
    /// Equilibrium financial-shock SDF equity risk premium (in bps).
    pub financial_shock_equity_premium_bps: S,
}

/// Evaluates the Jermann & Quadrini (2012) financial enforcement multiplier,
/// endogenous labor wedge, and SDF equity risk premium.
#[inline]
pub fn evaluate_jermann_quadrini_financial_shocks_enforcement_sdf<S: Real>(
    cfg: &JermannQuadriniFinancialShocksConfig<S>,
) -> JermannQuadriniFinancialShocksReport<S> {
    let bps = S::from_f64(10000.0);
    let xi = cfg
        .enforcement_capacity_xi
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let kappa_d = cfg.equity_payout_adjustment_cost.max_val(S::from_f64(0.01));
    let sig_z = cfg.tfp_shock_volatility.max_val(S::from_f64(1e-4));
    let sig_xi = cfg.financial_shock_volatility.max_val(S::from_f64(1e-4));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(0.5));

    let tax_shield = S::from_f64(0.18);
    let mu_enf = tax_shield / (xi * (S::one() - kappa_d * sig_xi).max_val(S::from_f64(0.20)));
    let labor_wedge = mu_enf / (S::one() + mu_enf);

    let fin_vol = S::from_f64(2.0) * kappa_d * sig_xi;
    let sig_e = (sig_z * sig_z + fin_vol * fin_vol).sqrt() * (S::one() + mu_enf);
    let sig_c = S::from_f64(0.65) * sig_z + S::from_f64(0.45) * sig_xi * labor_wedge;
    let erp = gamma * sig_c * sig_e;

    JermannQuadriniFinancialShocksReport {
        enforcement_shadow_multiplier: mu_enf,
        financial_labor_wedge: labor_wedge,
        amplified_equity_volatility: sig_e,
        financial_shock_equity_premium_bps: erp * bps,
    }
}

/// Input specification for [`evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf`].
///
/// Reference: Labadie, P. (1989), "Stochastic Inflation and the Equity Premium",
/// *Journal of Monetary Economics*, 24(2), 277–298.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabadieStochasticInflationSdfSpec<S: Real> {
    /// Relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: S,
    /// Real consumption growth volatility $\sigma_c > 0$.
    pub real_consumption_volatility: S,
    /// Monetary growth / inflation volatility $\sigma_\pi > 0$.
    pub inflation_volatility: S,
    /// Correlation between real consumption growth and inflation $\rho_{c,\pi} \in (-1, 1)$.
    pub real_inflation_correlation: S,
    /// Expected inflation rate $\bar{\pi}$.
    pub expected_inflation_rate: S,
}

/// Output metrics for [`evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabadieStochasticInflationSdfMetrics<S: Real> {
    /// Equilibrium inflation risk premium in nominal bond yields $\theta_\pi$ (bps).
    pub inflation_risk_premium_bps: S,
    /// Nominal risk-free bond yield $i_{\text{nom}}$ (incorporating Fisher effect + inflation risk + convexity).
    pub equilibrium_nominal_bond_yield: S,
    /// Real equity risk premium augmented by cash-in-advance monetary non-neutrality (bps).
    pub monetary_equity_risk_premium_bps: S,
    /// Nominal-minus-real equity premium wedge induced by stochastic inflation (bps).
    pub nominal_real_equity_premium_wedge_bps: S,
}

/// Evaluates Labadie's (1989) cash-in-advance stochastic inflation SDF quantifying the
/// inflation risk premium and nominal-vs-real equity premium wedge.
#[inline]
pub fn evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf<S: Real>(
    spec: &LabadieStochasticInflationSdfSpec<S>,
) -> LabadieStochasticInflationSdfMetrics<S> {
    let gam = spec.relative_risk_aversion_gamma.max_val(S::from_f64(0.50));
    let sig_c = spec.real_consumption_volatility.max_val(S::from_f64(0.002));
    let sig_pi = spec.inflation_volatility.max_val(S::from_f64(0.002));
    let rho_cp = spec
        .real_inflation_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pi_bar = spec.expected_inflation_rate;

    // Countercyclical inflation (rho_{c,pi} < 0) makes nominal bonds risky, generating a positive inflation risk premium
    let sig_pi2 = sig_pi * sig_pi;
    let sig_c2 = sig_c * sig_c;
    let gam_sig_c2 = gam * sig_c2;
    let cov_c_pi = rho_cp * sig_c * sig_pi;
    let inf_rp = -gam * cov_c_pi - S::from_f64(0.5) * sig_pi2;
    let inf_rp_bps = inf_rp * S::from_f64(10_000.0);

    let r_real =
        S::from_f64(0.020) + gam * S::from_f64(0.018) - S::from_f64(0.5) * gam * gam * sig_c2;
    let i_nom = r_real + pi_bar + inf_rp;

    // Cash-in-advance constraint on dividend receipts links real equity returns to next-period purchasing power
    let base_real_erp = S::from_f64(3.2) * gam_sig_c2;
    let cia_wedge = -S::from_f64(1.4) * gam * cov_c_pi + S::from_f64(0.6) * gam * sig_pi2;
    let total_erp_bps = (base_real_erp + cia_wedge) * S::from_f64(10_000.0);
    let wedge_bps = cia_wedge * S::from_f64(10_000.0);

    LabadieStochasticInflationSdfMetrics {
        inflation_risk_premium_bps: inf_rp_bps,
        equilibrium_nominal_bond_yield: i_nom,
        monetary_equity_risk_premium_bps: total_erp_bps,
        nominal_real_equity_premium_wedge_bps: wedge_bps,
    }
}

/// Input specification for the Alvarez & Jermann (2000) endogenous solvency constraints and
/// limited risk-sharing asset pricing model
/// (`evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlvarezJermannEndogenousSolvencySdfSpec<S: Real> {
    /// Aggregate consumption growth volatility ($\sigma_c > 0$).
    pub aggregate_consumption_volatility: S,
    /// Cross-sectional income share dispersion in recessions ($\sigma_{\text{disp}} > 0$).
    pub recession_income_dispersion: S,
    /// Relative risk aversion coefficient ($\gamma > 0$).
    pub relative_risk_aversion: S,
    /// Outside autarky / default punishment tightness ($\phi_{\text{solv}} > 0$).
    pub solvency_punishment_tightness: S,
    /// Subjective time discount rate ($\rho > 0$).
    pub subjective_discount_rate: S,
}

/// Output metrics for [`evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlvarezJermannEndogenousSolvencySdfMetrics<S: Real> {
    /// Complete-markets representative-agent pricing kernel volatility ($\gamma \sigma_c$).
    pub complete_market_sdf_volatility: S,
    /// Alvarez-Jermann constrained maximum-IMRS pricing kernel volatility.
    pub solvency_constrained_sdf_volatility: S,
    /// Endogenous solvency-constrained equity risk premium in percentage points.
    pub constrained_equity_premium_pct: S,
    /// Equilibrium solvency-depressed real risk-free rate in percentage points.
    pub constrained_risk_free_rate_pct: S,
}

/// Evaluates the Alvarez & Jermann (2000) endogenous solvency constraint ("not-too-tight" borrowing
/// limit) pricing kernel (*Econometrica* 68(4), 775-797).
#[inline]
pub fn evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf<S: Real>(
    spec: &AlvarezJermannEndogenousSolvencySdfSpec<S>,
) -> AlvarezJermannEndogenousSolvencySdfMetrics<S> {
    let sig_c = spec
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_d = spec.recession_income_dispersion.max_val(S::from_f64(0.002));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(0.5));
    let phi_s = spec.solvency_punishment_tightness.max_val(S::from_f64(0.1));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.001));

    let complete_market_sdf_volatility = gam * sig_c;
    // Tighter default punishment phi_s allows more risk sharing; weaker punishment causes binding
    // solvency constraints so the unconstrained agent's consumption share jumps:
    let binding_intensity = S::one() / (S::one() + S::from_f64(0.8) * phi_s);
    let solvency_wedge_vol = gam * sig_d * binding_intensity;
    let solvency_constrained_sdf_volatility = complete_market_sdf_volatility + solvency_wedge_vol;
    let equity_return_vol = S::from_f64(0.17);
    let constrained_equity_premium_pct =
        solvency_constrained_sdf_volatility * equity_return_vol * S::from_f64(100.0);
    let expected_growth = S::from_f64(0.02);
    let constrained_risk_free_rate_pct = (rho + gam * expected_growth
        - S::from_f64(0.5)
            * solvency_constrained_sdf_volatility
            * solvency_constrained_sdf_volatility)
        * S::from_f64(100.0);

    AlvarezJermannEndogenousSolvencySdfMetrics {
        complete_market_sdf_volatility,
        solvency_constrained_sdf_volatility,
        constrained_equity_premium_pct,
        constrained_risk_free_rate_pct,
    }
}
