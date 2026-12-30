//! Financial intermediaries, collateral and enforcement credit cycles, bank runs, margin spirals,
//! monetary/New Keynesian equilibria, natural rate r*, and inflation term-premium models.
//!
//! The evaluators assume finite inputs. Shares are fractions, interest rates
//! are per-period decimals unless specified gross, and shocks use nonnegative
//! standard deviations. Illustration coefficients describe the scenario.

use crate::ModelsError;
use crate::equity_valuation::positive_or;
use ql_ad::{Real, TapeScope};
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

/// Undetermined coefficients for the three-equation model with AR(1)
/// natural rates. The sign of the Taylor-rule margin is diagnostic.
/// A zero determinant gives undefined loadings. The equilibrium norm
/// reports a zero tangent at an exactly zero residual.
pub fn evaluate_ljungqvist_new_keynesian_three_equation_ree<T: Real>(
    spec: &LjungqvistNewKeynesianReeSpec<T>,
) -> LjungqvistNewKeynesianReeReport<T> {
    let sig = positive_or(spec.risk_aversion_sigma, 1e-6);
    let beta = spec.discount_factor_beta;
    let kappa = spec.calvo_phillips_kappa;
    let phi_pi = spec.taylor_inflation_phi_pi;
    let phi_y = spec.taylor_output_phi_y;
    let rho = spec.natural_rate_persistence_rho;
    let rn = spec.natural_rate_shock_rn;

    let bk_margin = kappa * (phi_pi - T::one()) + (T::one() - beta) * phi_y;
    let one_m_brho = (-beta).mul_add(rho, T::one());
    let lam_nk = (sig * (T::one() - rho) + phi_y).mul_add(one_m_brho, kappa * (phi_pi - rho));
    let psi_y = one_m_brho / lam_nk;
    let psi_pi = kappa / lam_nk;

    let y_t = psi_y * rn;
    let pi_t = psi_pi * rn;
    let i_t = phi_pi.mul_add(pi_t, phi_y * y_t);
    let real_r = (phi_pi - rho).mul_add(pi_t, phi_y * y_t);

    let res_is = (T::one() - rho).mul_add(y_t, (real_r - rn) / sig);
    let res_nkpc = one_m_brho.mul_add(pi_t, -kappa * y_t);
    let err = if res_is.val() == 0. && res_nkpc.val() == 0. {
        T::zero()
    } else {
        ql_math::scaled_math::hypot(res_is, res_nkpc)
    };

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
    /// Observed output gap net of its two autoregressive terms.
    pub is_curve_surprise_dy: T,
    /// Positive magnitude of the IS real-rate coefficient.
    pub is_rate_sensitivity_a_r: T,
    /// Slope on lagged output. With known gap history it has no direct loading on z.
    pub phillips_slope_b_y: T,
    /// Output signal-to-noise ratio $|a_r|\sigma_z/\sigma_y$.
    pub signal_to_noise_ratio_lambda_z: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaubachWilliamsNaturalRateRStarReport<T: Real = f64> {
    pub prior_natural_real_rate_r_star: T,
    pub posterior_natural_real_rate_r_star: T,
    pub ex_ante_real_policy_rate: T,
    pub real_monetary_policy_stance_gap: T,
    /// Fitted rate-driven output gap in percent, excluding the transitory IS disturbance.
    pub filtered_output_gap_pct: T,
    /// Sensitivity of the posterior natural rate to the observed gap.
    pub kalman_gain_on_r_star: T,
    pub taylor_rule_implied_nominal_rate: T,
}

/// Scalar specialization of [Holston, Laubach and Williams (1)–(5)](https://www.newyorkfed.org/medialibrary/media/research/economists/williams/HLW_2023#page=3).
/// Hold trend growth fixed with loading one. The two lagged real-rate
/// gaps coincide and lagged output contributions are known and removed.
/// Only the IS observation updates the random-walk factor z. Inflation
/// enters the Taylor rule directly. An invalid gain gives NaN estimates.
pub fn evaluate_laubach_williams_natural_rate_r_star<T: Real>(
    spec: &LaubachWilliamsNaturalRateRStarSpec<T>,
) -> LaubachWilliamsNaturalRateRStarReport<T> {
    let prior = spec.prior_trend_growth_g0 + spec.prior_other_factor_z0;
    let real = spec.nominal_policy_rate_i - spec.expected_inflation_pi_e;
    let a = spec.is_rate_sensitivity_a_r;
    let signal = spec.signal_to_noise_ratio_lambda_z;
    let gap = spec.is_curve_surprise_dy;

    // In output units P² = λ²(P+1) and K = P/(1+P).
    // For large λ compute the small prior weight as (K/λ)².
    let (gain, keep) =
        if !(a.val() > 0. && a.val().is_finite() && signal.val() >= 0. && signal.val().is_finite())
        {
            (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
        } else if signal.val() <= 1. {
            let k = signal / ((signal + (signal * signal + 4.).sqrt()) * 0.5);
            (k / a, T::one() - k)
        } else {
            let inv = T::one() / signal;
            let k = T::from_f64(2.) / ((inv * inv * 4. + 1.).sqrt() + 1.);
            let root = k * inv;
            (k / a, root * root)
        };

    let prior_stance = real - prior;
    let innovation = a.mul_add(prior_stance, gap);
    let posterior = gain.mul_add(innovation, prior);
    let stance = (-gain).mul_add(gap, keep * prior_stance);
    let fitted = -a * stance;
    let inflation = spec.realized_core_inflation_pi;
    let taylor = posterior + inflation + (inflation - 0.02 + fitted) * 0.5;

    LaubachWilliamsNaturalRateRStarReport {
        prior_natural_real_rate_r_star: prior,
        posterior_natural_real_rate_r_star: posterior,
        ex_ante_real_policy_rate: real,
        real_monetary_policy_stance_gap: stance,
        filtered_output_gap_pct: fitted * 100.,
        kalman_gain_on_r_star: gain,
        taylor_rule_implied_nominal_rate: taylor,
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
    /// Infinite at zero channel capacity for a nondegenerate prior.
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
    let sig_a = spec.fundamental_productivity_vol_sigma_a.max_val(T::zero());
    let sig_e = spec.exogenous_news_noise_vol_sigma_e.max_val(T::zero());
    let kappa_bits = spec.shannon_channel_capacity_bits_kappa.max_val(T::zero());
    let s_obs = spec.observed_macro_news_signal_s;
    let gamma_c = spec.consumption_demand_elasticity_gamma_c;
    let kappa_pc = spec.phillips_curve_slope_kappa_pc;

    let var_a = sig_a * sig_a;
    let var_e = sig_e * sig_e;

    // At capacity k, Gaussian extraction leaves 2^(-2k) of the prior variance.
    // Scale the Kalman ratio by 1 - 2^(-2k) before adding exogenous noise.
    let log_remaining = kappa_bits * (-2. * std::f64::consts::LN_2);
    let share = -log_remaining.exp_m1();
    let remaining = var_a * log_remaining.exp();
    let (var_ri, gain_g, post_var) = if var_a.val() == 0. {
        (T::zero(), T::zero(), T::zero())
    } else {
        let noise = if share.val() == 0. {
            T::from_f64(f64::INFINITY)
        } else {
            remaining / share
        };
        let scale = var_a / (var_a + share * var_e);
        (noise, scale * share, scale * (remaining + share * var_e))
    };

    let a_hat = gain_g * s_obs;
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

/// Local financing schedule with the [Bernanke, Gertler & Gilchrist
/// self-financing boundary, equations (3.8)–(3.9)](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/BernankeGertlerGilchrist.MacroHandbook1999.pdf#page=13).
/// For positive assets and net worth the illustrative fractional spread
/// is $s(L)=0.15\mu(L^\nu-1)$. A price shock moves log leverage by
/// $(1-L)dq$. Investment responds one for one to the price change
/// net of the change in log borrowing cost.
pub fn evaluate_bernanke_gertler_gilchrist_financial_accelerator<T: Real>(
    spec: &BernankeGertlerGilchristAcceleratorSpec<T>,
) -> BernankeGertlerGilchristAcceleratorReport<T> {
    let qk = positive_or(spec.capital_asset_value_qk, 1.);
    let net_w = positive_or(spec.entrepreneur_net_worth_n, 0.5);
    let mu_csv = spec
        .csv_auditing_cost_fraction_mu
        .max_val(T::zero())
        .min_val(T::one());
    let nu = spec.efp_leverage_elasticity_nu.max_val(T::zero());
    let r_f = spec.risk_free_real_rate_r;
    let dq = spec.unexpected_asset_price_shock_dq;

    let lev = (qk / net_w).max_val(T::one());

    let scale = mu_csv * 0.15;
    let efp = scale * (nu * lev.ln()).exp_m1();
    let r_k = efp.mul_add(T::one() + r_f, r_f);

    let nw_mult = lev * dq;
    let elasticity = nu * (scale + efp) / (T::one() + efp);
    let bgg_mult = T::one() + (lev - T::one()) * elasticity;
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

/// Current farmer balance sheet and steady-state residual land supply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KiyotakiMooreCollateralCycleSpec<T: Real = f64> {
    pub land_asset_price_q: T,
    pub expected_next_land_price_q_next: T,
    pub gross_interest_rate_r_gross: T,
    pub farmer_productivity_a: T,
    pub existing_land_holding_k_prev: T,
    pub inherited_debt_b_prev: T,
    /// Nonnegative steady-state elasticity of residual land supply to user cost.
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

/// [Kiyotaki & Moore, equations (9)–(10) and (18)](https://www-users.york.ac.uk/~psm509/ULB2012/KiyotakiMooreJPE1997.pdf#page=17).
/// For nonnegative positions and prices and $R>0$, show signed current
/// wealth and user cost. A nonpositive down payment leaves demand and
/// debt capacity undefined (NaN). With a positive down payment, no
/// purchases or new borrowing are feasible at nonpositive wealth.
/// The price elasticity of net worth $qK/N$ requires positive wealth.
/// Separately, the dynamic multiplier is the steady-state response
/// of landholdings to a productivity shock, defined only for $R>1$.
/// It depends only on the gross rate and residual supply elasticity.
pub fn evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier<T: Real>(
    spec: &KiyotakiMooreCollateralCycleSpec<T>,
) -> KiyotakiMooreCollateralCycleReport<T> {
    let q_t = spec.land_asset_price_q;
    let q_next = spec.expected_next_land_price_q_next;
    let gross = spec.gross_interest_rate_r_gross;
    let k_prev = spec.existing_land_holding_k_prev;
    let eta = spec.intertemporal_price_elasticity_eta;
    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    let invalid = T::from_f64(f64::NAN);

    // Price gains can cancel inherited debt down to the last unit of output.
    let net_worth = T::sum_products(&[
        (unit, [spec.farmer_productivity_a, k_prev]),
        (unit, [q_t, k_prev]),
        (-unit, [gross, spec.inherited_debt_b_prev]),
    ]);
    let user_cost_u = if gross.val() > 0. {
        q_t.mul_add(gross, -q_next) / gross
    } else {
        invalid
    };
    let (k_demand, max_debt) = if user_cost_u.val() > 0. {
        let cash = net_worth.max_val(T::zero());
        (
            cash / user_cost_u,
            ql_math::scaled_math::mul_ratio(cash, q_next / gross, user_cost_u),
        )
    } else {
        (invalid, invalid)
    };
    let mult_static = if net_worth.val() > 0. {
        ql_math::scaled_math::mul_ratio(q_t, k_prev, net_worth)
    } else {
        invalid
    };
    // Eq. (18), including its limit as η approaches zero.
    let mult_dynamic = if gross.val() > 1. && eta.val() >= 0. {
        T::one() + T::one() / (T::one() + eta) / (gross - T::one())
    } else {
        invalid
    };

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

/// Intermediary illustration with no baseline debt. Households replace
/// a fraction of missing intermediary equity below the capital target.
/// Above the target and at equality leverage is one.
pub fn evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf<T: Real>(
    spec: &HeKrishnamurthyIntermediarySdfSpec<T>,
) -> HeKrishnamurthyIntermediarySdfAnalytics<T> {
    let wi = spec
        .intermediary_wealth_share_wi
        .max_val(T::zero())
        .min_val(T::one());
    let target = positive_or(spec.capital_constraint_threshold_w_star, 0.05).min_val(T::one());
    let pledge = spec
        .equity_intermediation_pledgeability_m
        .max_val(T::zero())
        .min_val(T::one());
    let gamma = spec.specialist_risk_aversion_gamma.max_val(T::zero());
    let sig_a = spec.asset_return_volatility_sigma_a.max_val(T::zero());

    let beta_lev = if wi.val() >= target.val() {
        T::one()
    } else {
        target / pledge.mul_add(target - wi, wi)
    };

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
    /// Nonnegative prior standard deviation of the fundamental.
    pub fundamental_volatility_sigma_theta: T,
}

/// Analytical outputs for the Diamond-Dybvig & Goldstein-Pauzner bank-run global game engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondDybvigGoldsteinPauznerBankRunAnalytics<T: Real> {
    /// Total early liquidation capacity $L_{\text{fire}} = \ell + (1 - \ell)\psi_{\text{fire}}$.
    pub early_liquidation_capacity_l_fire: T,
    /// Threshold $\theta^*$ below which patient depositors run.
    /// Positive infinity if impatient withdrawals exhaust the bank.
    pub critical_fundamental_run_threshold_theta_star: T,
    /// Probability of a run or forced liquidation before the fundamental is known.
    pub ex_ante_bank_run_probability: T,
    /// Expected depositor payout welfare across survival and run states.
    pub expected_depositor_welfare_value: T,
}

/// Linear-payout specialization of the [Goldstein–Pauzner cutoff](https://www.tau.ac.il/~razin/Goldstein%20and%20Pauznerbankruns.pdf#page=12).
/// With vanishing private noise the marginal depositor averages over
/// withdrawals $n$ uniform on $[\lambda,1]$. Early claimants receive
/// $\min(r_1,L/n)$ in expectation. Reserves pay first. Waiting claimants
/// share unused reserves and unsold assets worth $R\theta$ each.
/// Welfare is total expected cash per unit deposited, without discounting.
/// The Gaussian prior is used for welfare and failure probability.
/// At zero volatility a tie survives. At reserve exhaustion the
/// one-sided cashflow derivative assumes no excess reserves.
pub fn evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game<T: Real>(
    spec: &DiamondDybvigGoldsteinPauznerBankRunSpec<T>,
) -> DiamondDybvigGoldsteinPauznerBankRunAnalytics<T> {
    let one = T::one();
    let r1 = spec.short_term_deposit_payout_r1;
    let r = spec.long_term_asset_return_r_bar;
    let liquid = spec.liquid_reserve_ratio_l;
    let recovery = spec.fire_sale_recovery_fraction_psi;
    let impatient = spec.impatient_depositor_fraction_lambda;
    let mu = spec.fundamental_prior_mean_mu_theta;
    let sigma = spec.fundamental_volatility_sigma_theta;
    let invested = one - liquid;
    let capacity = liquid + invested * recovery;
    let demand = impatient * r1;
    let report = |threshold, probability, welfare| DiamondDybvigGoldsteinPauznerBankRunAnalytics {
        early_liquidation_capacity_l_fire: capacity,
        critical_fundamental_run_threshold_theta_star: threshold,
        ex_ante_bank_run_probability: probability,
        expected_depositor_welfare_value: welfare,
    };
    if demand.val() >= capacity.val() || invested.val() == 0. {
        return report(T::from_f64(f64::INFINITY), one, capacity);
    }

    // Split the integral at n = liquid/r1 and n = capacity/r1.
    // The cash advantage of running and risky units from waiting
    // have the same normalizing factor 1/(1-impatient).
    let (cash, unused, surplus, assets) = if demand.val() < liquid.val() {
        let unused = ((liquid - demand) / (r1 - liquid)).ln_1p();
        (liquid, unused, invested * recovery, invested)
    } else {
        // The cutoff grows as 1/surplus². Net all proceeds and claims
        // before rounding, especially just short of liquidation.
        let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
        let surplus = T::sum_products(&[
            (unit, [one, liquid]),
            (unit, [one, recovery]),
            (-unit, [liquid, recovery]),
            (-unit, [impatient, r1]),
        ]);
        (demand, T::zero(), surplus, surplus / recovery)
    };
    let gap = (r1 - one) + invested * (one - recovery);
    let cash_advantage = (r1 - liquid) * unused + surplus + capacity * (gap / capacity).ln_1p();
    let risky_units = invested * unused + assets * sale_integral(surplus, gap);
    let threshold = cash_advantage / (r * risky_units);

    // In the deterministic limit or beyond the representable Gaussian
    // tails avoid recording derivatives of an overflowing z-score.
    let diff = threshold.val() - mu.val();
    if sigma.val() == 0. || diff.abs() > 40. * sigma.val() {
        return if diff > 0. {
            report(threshold, one, capacity)
        } else {
            report(threshold, T::zero(), cash + assets * r * mu)
        };
    }
    let z = (threshold - mu) / sigma;
    let run = norm_cdf(z);
    let survive = norm_cdf(-z);
    // E[θ 1{θ≥θ*}] includes the Gaussian selection term.
    let first_moment = mu.mul_add(survive, sigma * z.norm_pdf());
    let welfare = capacity * run + cash * survive + assets * r * first_moment;
    report(threshold, run, welfare)
}

// Integral of the unsold share per patient depositor during fire sales.
// For x = surplus/gap, 1 - ln(1+x)/x loses precision near insolvency.
fn sale_integral<T: Real>(surplus: T, gap: T) -> T {
    let x = surplus / gap;
    if x.val() < 0.0625 {
        let series = (2..=16)
            .rev()
            .fold(T::zero(), |s, j| T::from_f64(1. / f64::from(j)) - x * s);
        x * series
    } else {
        T::one() - x.ln_1p() / x
    }
}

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
    /// Real growth persistence from zero to one.
    pub real_growth_persistence_phi_x: T,
    /// Inflation persistence from zero to one.
    pub inflation_persistence_phi_pi: T,
    /// Conditional volatility of expected real growth news $\sigma_x > 0$.
    pub real_growth_volatility_sigma_x: T,
    /// Conditional volatility of expected inflation news $\sigma_\pi > 0$.
    pub inflation_volatility_sigma_pi: T,
    /// Correlation between growth and inflation news, including perfect correlation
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

/// Ten-year affine illustration with a five-year real-wealth exposure.
/// The fixed horizons and loadings are illustrative. The geometric sums
/// include their unit-persistence limits and allow deterministic news.
pub fn evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium<T: Real>(
    spec: &PiazzesiSchneiderNominalBondSpec<T>,
) -> PiazzesiSchneiderNominalBondAnalytics<T> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::one());
    let phi_x = spec
        .real_growth_persistence_phi_x
        .max_val(T::zero())
        .min_val(T::one());
    let phi_pi = spec
        .inflation_persistence_phi_pi
        .max_val(T::zero())
        .min_val(T::one());
    let sig_x = spec.real_growth_volatility_sigma_x.max_val(T::zero());
    let sig_pi = spec.inflation_volatility_sigma_pi.max_val(T::zero());
    let rho = spec
        .growth_inflation_correlation_rho_x_pi
        .max_val(-T::one())
        .min_val(T::one());

    let n_years = T::from_f64(10.);
    let loadings = |p: T| {
        let p2 = p * p;
        let p4 = p2 * p2;
        let five = (T::one() + p) * (T::one() + p2) + p4;
        (five, five * (T::one() + p4 * p))
    };
    let (b_x_wealth, b_x_10) = loadings(phi_x);
    let (_, b_pi_10) = loadings(phi_pi);

    // Real growth news market price of risk Lambda_x = gamma * B_x(5) * sigma_x
    let real_tp = (gamma * b_x_wealth * b_x_10 * sig_x * sig_x) / n_years;

    // Negative growth correlation raises the inflation premium before convexity.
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

/// Binding branch of [Jermann & Quadrini, equations (4) and (6)](https://faculty.marshall.usc.edu/Vincenzo-Quadrini/papers/CSpap.pdf).
/// The expected discounted inverse marginal payout cost next period
/// is the supplied household discount factor. The supplied payout gap
/// and capital use the same units as output. Current marginal payout
/// cost, gross borrowing rates, capital and pledgeability must be positive.
/// A negative multiplier or a wedge outside $[0,1)$ indicates inputs
/// inconsistent with the binding branch.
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

    let marginal_cost =
        (spec.equity_payout_cost_phi * 2.).mul_add(spec.equity_payout_gap_d, T::one());
    let debt_cost = r_eff * marginal_cost;
    let residual = (-spec.household_discount_factor_beta).mul_add(debt_cost, T::one());
    let mu_bind = (gross_r / spec.financial_enforcement_xi) * (residual / debt_cost);
    // w = MPL (1 - μ φ′).
    let labor_wedge = mu_bind * marginal_cost;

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

/// One-period Calvo response using consumption and investment sensitivities.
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
    let inflation_drop = ql_math::scaled_math::mul_ratio(kappa_p, output_contraction, eta_c);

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
    /// Local capital price from the specified fire-sale schedule.
    pub equilibrium_capital_price_q: T,
    /// Endogenous amplification volatility $\sigma^q(\eta_t)$ of capital price.
    pub endogenous_price_volatility_sigma_q: T,
    /// Total systemic return volatility $\sigma_{\text{tot}}(\eta_t) = \sigma + \sigma^q(\eta_t)$ (amplified by $1 / (1 - \text{loop})$).
    pub amplified_total_return_volatility: T,
    /// Total volatility divided by fundamental volatility, extended to zero by continuity.
    pub volatility_paradox_amplification_ratio: T,
}

/// [Brunnermeier and Sannikov (18), (21)](https://markus.scholar.princeton.edu/sites/g/files/toruqf2651/files/13e_BrunnermeierSannikov.pdf#page=23)
/// give local amplification $1/[1-(L-1)\eta q'/q]$ for a convergent loop.
/// Leverage is supplied. The scenario fixes $q(0)=1-\Delta a/(\rho+\phi\sigma)$
/// and $q'(\eta)=(\Delta a/\rho)e^{-\phi\eta}$. The equilibrium price ODE
/// requires additional boundary conditions.
/// A nonpositive price or unstable loop leaves volatility measures undefined.
pub fn evaluate_brunnermeier_sannikov_intermediary_volatility_paradox<T: Real>(
    spec: &BrunnermeierSannikovVolatilityParadoxSpec<T>,
) -> BrunnermeierSannikovVolatilityParadoxAnalytics<T> {
    let eta = spec.intermediary_wealth_share_eta;
    let sig = spec.fundamental_capital_volatility_sigma;
    let da = spec.expert_productivity_wedge_delta_a;
    let phi = spec.fire_sale_illiquidity_sensitivity_phi;
    let rho = spec.household_discount_rate_rho;
    let lev = spec.intermediary_leverage_ratio;

    let one = T::one();
    let nan = T::from_f64(f64::NAN);
    let q0 = phi.mul_add(sig, rho - da) / phi.mul_add(sig, rho);
    let width = phi * eta;
    let scale = da / rho * eta;
    let average = ql_math::ou_moments::decay_ratio(width);
    let slope = (-width).exp();
    let q_eta = scale.mul_add(average, q0);
    let feedback = scale * slope;
    // Near L=2 the difference between average and marginal prices can
    // be the whole residual even if both round to the same value.
    let residual = if width.val() < 0.5 && (lev.val() - 2.).abs() < 0.5 {
        let gap = width * (average - ql_math::ou_moments::decay_moment2(width));
        scale.mul_add((T::from_f64(2.) - lev).mul_add(slope, gap), q0)
    } else {
        (-feedback).mul_add(lev - one, q_eta)
    };
    let (sig_tot, sig_q, paradox_ratio) = if q_eta.val() > 0.
        && residual.val() > 0.
        && eta.val() > 0.
        && eta.val() < 1.
        && lev.val() >= 1.
        && sig.val() >= 0.
        && da.val() >= 0.
        && phi.val() >= 0.
        && rho.val() > 0.
    {
        let multiplier = q_eta / residual;
        (
            sig * multiplier,
            sig * (feedback * (lev - one) / residual),
            multiplier,
        )
    } else {
        (nan, nan, nan)
    };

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
    /// Cash-deposit substitution elasticity $\varepsilon>1$.
    pub household_cash_substitution_elasticity_eps: T,
    /// Set to zero in the baseline costless franchise.
    pub bank_liquidity_management_cost_c: T,
    /// Fraction of a deposit withdrawal replaced by wholesale funding, in $\[0, 1\]$.
    pub wholesale_funding_sensitivity_delta: T,
    /// Set to zero without a loan profit schedule.
    pub loan_illiquidity_spread_alpha: T,
    /// Set to one for the household price of liquidity.
    pub aggregate_liquidity_demand_kappa: T,
    /// Signed rate change, with positive initial and final rates.
    pub policy_rate_hike_shock_df: T,
}

/// Analytics returned by [`evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerSavovSchnablDepositChannelAnalytics<T: Real> {
    /// Deposit spread pass-through coefficient $\beta_{\text{spread}} = \partial s_{\text{dep}} / \partial f_t$.
    pub deposit_spread_passthrough_beta: T,
    /// Equilibrium bank deposit spread $s_{\text{dep}} = f_t - r_{\text{dep}}$.
    pub equilibrium_deposit_spread: T,
    /// Log change in loans, given the supplied funding replacement fraction.
    pub bank_lending_contraction_rate: T,
    /// Post-shock cost of one unit of the household liquidity composite.
    pub equilibrium_liquidity_premium_wedge: T,
}

/// Market concentration alone does not determine the deposit spread.
/// Only zero effects identified without the missing preferences are
/// reported. Use [the CES specification](DrechslerSavovSchnablDepositChannelSpec::try_with_household_preferences)
/// to identify prices and loan flows.
pub fn evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium<T: Real>(
    spec: &DrechslerSavovSchnablDepositChannelSpec<T>,
) -> DrechslerSavovSchnablDepositChannelAnalytics<T> {
    let zero_or_nan = |zero| {
        if zero {
            T::zero()
        } else {
            T::from_f64(f64::NAN)
        }
    };
    let competitive = spec.bank_branch_herfindahl_hhi.val() == 0.
        && spec.bank_liquidity_management_cost_c.val() == 0.
        && spec.loan_illiquidity_spread_alpha.val() == 0.;
    let fixed = spec.policy_rate_hike_shock_df.val() == 0.
        || spec.wholesale_funding_sensitivity_delta.val() == 1.;
    DrechslerSavovSchnablDepositChannelAnalytics {
        deposit_spread_passthrough_beta: zero_or_nan(competitive),
        equilibrium_deposit_spread: zero_or_nan(competitive),
        bank_lending_contraction_rate: zero_or_nan(fixed),
        equilibrium_liquidity_premium_wedge: zero_or_nan(competitive),
    }
}

impl<T: Real> DrechslerSavovSchnablDepositChannelSpec<T> {
    /// [Drechsler, Savov and Schnabl, Proposition 1](https://pages.stern.nyu.edu/~asavov/alexisavov/Alexi_Savov_files/DepositsChannel.pdf#page=16).
    /// Supply the wealth-liquidity elasticity $0\leq\rho<1$, bank
    /// substitution elasticity $\eta>1$ and deposit weight $\delta>0$.
    /// The costless franchise uses $N=1/HHI$. Both liquidity prices move
    /// proportionally with policy, giving $D_1/D_0=(f_1/f_0)^{-\rho}$.
    /// This flow ratio extends to zero spread by its interior limit.
    /// Starting from $L_0=D_0$, the given fixed replacement fraction
    /// finances the same share of outflows. Endogenous loan pricing
    /// would additionally require the loan and wholesale cost schedules.
    pub fn try_with_household_preferences(
        &self,
        rho: T,
        eta: T,
        delta: T,
    ) -> Result<DrechslerSavovSchnablDepositChannelAnalytics<T>, ModelsError> {
        let f = self.fed_funds_policy_rate_f;
        let df = self.policy_rate_hike_shock_df;
        let h = self.bank_branch_herfindahl_hhi;
        let eps = self.household_cash_substitution_elasticity_eps;
        let replace = self.wholesale_funding_sensitivity_delta;
        let inputs = [
            f,
            df,
            h,
            eps,
            replace,
            rho,
            eta,
            delta,
            self.bank_liquidity_management_cost_c,
            self.loan_illiquidity_spread_alpha,
            self.aggregate_liquidity_demand_kappa,
        ];
        if !(inputs.iter().all(Real::all_lanes_finite)
            && f.val() > 0.
            && f.val() + df.val() > 0.
            && (f.val() + df.val()).is_finite()
            && (0.0..=1.0).contains(&h.val())
            && (0.0..=1.0).contains(&replace.val())
            && (0.0..1.0).contains(&rho.val())
            && eta.val() > 1.
            && eps.val() > 1.
            && delta.val() > 0.
            && self.bank_liquidity_management_cost_c.val() == 0.
            && self.loan_illiquidity_spread_alpha.val() == 0.
            && self.aggregate_liquidity_demand_kappa.val() == 1.)
        {
            return Err(ModelsError::InvalidInput(
                "invalid CES deposit preferences, rates or franchise terms",
            ));
        }

        TapeScope::rollback_on_err(|| {
            let one = T::one();
            let after = f + df;
            // Keep h(M−ρ) accurate near the competitive boundary M=ρ.
            let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
            let active = T::sum_products(&[
                (unit, [one, one]),
                (-unit, [eta, one]),
                (unit, [h, eta]),
                (-unit, [h, rho]),
            ]);
            let (beta, liquidity) = if active.val() > 0. {
                let elasticity = eps - one;
                let other = elasticity * h + (eta - one) * (one - h);
                let a = ql_math::scaled_math::log_ratio(active, other);
                let weight = delta.ln();
                let beta = (weight + (weight + a) / elasticity).exp();
                let price =
                    (ql_math::scaled_math::log_ratio(active, h * (eps - rho)) / elasticity).exp();
                (beta, after * price)
            } else {
                (T::zero(), T::zero())
            };
            let log_move = if df.val().abs() <= 0.5 * f.val() {
                (df / f).ln_1p()
            } else {
                ql_math::scaled_math::log_ratio(after, f)
            };
            let deposits = -rho * log_move;
            let loans = if replace.val() == 0. && !replace.has_nonzero_derivative_lanes() {
                deposits
            } else if deposits.val() > -0.5 || replace.val() >= 0.5 {
                ((one - replace) * deposits.exp_m1()).ln_1p()
            } else {
                (replace + (one - replace) * deposits.exp()).ln()
            };
            let spread = f * beta;
            if active.val() > 0.
                && (beta.val() == 0. || spread.val() == 0. || liquidity.val() == 0.)
                || ![beta, spread, liquidity, loans]
                    .iter()
                    .all(Real::all_lanes_finite)
            {
                return Err(ModelsError::InvalidInput(
                    "unrepresentable CES deposit result",
                ));
            }
            Ok(DrechslerSavovSchnablDepositChannelAnalytics {
                deposit_spread_passthrough_beta: beta,
                equilibrium_deposit_spread: spread,
                bank_lending_contraction_rate: loans,
                equilibrium_liquidity_premium_wedge: liquidity,
            })
        })
    }
}

/// Input specification for the Gertler & Karadi (2011, *Journal of Monetary
/// Economics* 58(1), "A Model of Unconventional Monetary Policy") Moral-Hazard
/// Intermediary Leverage Constraint, Credit Spread Amplification & Central Bank
/// Asset Purchase engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GertlerKaradiUnconventionalMonetaryPolicySpec<T: Real> {
    /// Net household deposit rate. Leverage is conditional on the supplied shadow values.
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
    /// NaN without the expected capital return.
    pub equilibrium_credit_spread_bps: T,
    /// Zero at no intervention. Otherwise NaN without a counterfactual spread.
    pub unconventional_policy_spread_relief_bps: T,
}

/// [Gertler and Karadi (11)–(13), (19)–(20)](https://peterkaradi.github.io/website/Published/GertlerKaradi.pdf#page=5).
/// The incentive constraint sets a leverage ceiling, unbounded for
/// $\mu\geq\lambda$. A public share outside $[0,1)$ gives NaN total
/// leverage. The shadow value includes continuation profits and state
/// discounting. Neither a loan rate nor its counterfactual follows from
/// that value, the capital shock or the resource cost of public credit.
pub fn evaluate_gertler_karadi_intermediary_credit_policy<T: Real>(
    spec: &GertlerKaradiUnconventionalMonetaryPolicySpec<T>,
) -> GertlerKaradiUnconventionalMonetaryPolicyAnalytics<T> {
    let lambda = spec.moral_hazard_divertible_fraction_lambda;
    let nu = spec.franchise_net_worth_multiplier_nu;
    let mu = spec.excess_return_shadow_value_mu;
    let psi = spec.central_bank_intermediation_share_psi;
    let nan = T::from_f64(f64::NAN);
    let private = if !(lambda.val() > 0.
        && lambda.val() <= 1.
        && nu.val() > 0.
        && nu.val().is_finite()
        && mu.val() >= 0.
        && mu.val().is_finite())
    {
        nan
    } else if mu.val() >= lambda.val() {
        T::from_f64(f64::INFINITY)
    } else {
        nu / (lambda - mu)
    };
    let total = if (0.0..1.0).contains(&psi.val()) {
        private / (T::one() - psi)
    } else {
        nan
    };

    GertlerKaradiUnconventionalMonetaryPolicyAnalytics {
        endogenous_private_leverage_ratio_phi: private,
        total_intermediation_leverage_phi_c: total,
        equilibrium_credit_spread_bps: nan,
        unconventional_policy_spread_relief_bps: if psi.val() == 0. { T::zero() } else { nan },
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
    /// Total loss and margin amplification, including the no-feedback value of one.
    pub margin_spiral_amplification_multiplier: T,
    /// Equilibrium market illiquidity price discount $\Lambda_t^* = M_{\text{spiral}} \cdot \Lambda_{\text{loss}}$.
    pub equilibrium_market_illiquidity_lambda: T,
    /// Equilibrium financier haircut / margin requirement $m_t^*$.
    pub equilibrium_destabilizing_margin: T,
}

/// Linear loss and margin spiral inspired by Brunnermeier & Pedersen.
/// For $x=z_0/(1+m_0 W)$, feedback $f=\phi x(\psi+1/W)$ gives
/// $\Lambda=\Lambda_{loss}+f\Lambda$. The multiplier is infinite if
/// feedback reaches one or more and a positive spiral diverges.
/// Zero initial loss leaves the price unchanged even at instability.
/// The baseline haircut includes an illustrative volatility allowance of
/// 20% of payoff volatility. Dealer wealth must be strictly positive.
#[inline]
pub fn evaluate_brunnermeier_pedersen_margin_spiral_liquidity<T: Real>(
    spec: &BrunnermeierPedersenMarginSpiralLiquiditySpec<T>,
) -> BrunnermeierPedersenMarginSpiralLiquidityAnalytics<T> {
    let one = T::one();
    let z0 = spec.customer_order_imbalance_z0.max_val(T::zero());
    let w = positive_or(spec.speculator_liquid_wealth_w, 0.5);
    let m0 = spec.baseline_margin_requirement_m0.max_val(T::zero());
    let psi = spec.margin_illiquidity_sensitivity_psi.max_val(T::zero());
    let phi = spec.funding_shadow_cost_phi.max_val(T::zero());
    let sig_v = spec.fundamental_volatility_sigma_v.max_val(T::zero());

    let x_spec = z0 / (one + m0 * w);
    let loss_wedge = z0 * sig_v * (one + phi * m0) / w;
    let residual = (-phi).mul_add(psi * x_spec + x_spec / w, one);
    let (mult, eq_lam, margin) = if residual.val() > 0. {
        let multiplier = one / residual;
        let discount = loss_wedge * multiplier;
        (multiplier, discount, psi * discount)
    } else {
        let inf = T::from_f64(f64::INFINITY);
        let discount = if loss_wedge.val() == 0. {
            T::zero()
        } else {
            inf
        };
        (
            inf,
            discount,
            if psi.val() == 0. { T::zero() } else { discount },
        )
    };
    let eq_margin = m0 + margin + sig_v * 0.2;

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

/// [Adrian, Etula & Muir, equations (2)–(3)](https://www.chicagofed.org/-/media/others/events/2012/day-ahead/adrian-etula-muir-pdf.pdf#page=12)
/// price the exposure as $\beta_i \tilde{\lambda}$. The observed surprise
/// enters only the SDF innovation. Here the log-leverage adjustment of
/// the supplied factor price is a scenario assumption.
#[inline]
pub fn evaluate_adrian_etula_muir_broker_dealer_leverage_sdf<T: Real>(
    spec: &AdrianEtulaMuirBrokerDealerLeverageSpec<T>,
) -> AdrianEtulaMuirBrokerDealerLeverageAnalytics<T> {
    let one = T::one();

    let l0 = spec.broker_dealer_leverage_ratio_l0.max_val(one);
    let dl = spec.seasonally_adjusted_leverage_growth_dl;
    let lam_lev = spec.leverage_factor_price_of_risk_lambda_lev;
    let sig_l2 = positive_or(spec.leverage_shock_variance_sigma_l2, 1e-4);
    let beta_i = spec.asset_leverage_beta_loading_beta_i;
    let phi_var = spec.shadow_var_constraint_tightness_phi.max_val(T::zero());

    let lam_eff = lam_lev * (one + phi_var * l0.ln());
    let sdf_innov = -ql_math::scaled_math::mul_ratio(lam_eff, dl, sig_l2);
    let exp_ret = beta_i * lam_eff;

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
    /// Positive enforcement capacity up to one (lower means tighter credit).
    pub enforcement_capacity_xi: S,
    /// Nonnegative equity payout adjustment cost curvature.
    pub equity_payout_adjustment_cost: S,
    /// Quarterly log TFP innovation volatility, possibly zero.
    pub tfp_shock_volatility: S,
    /// Quarterly log enforcement innovation volatility, possibly zero.
    pub financial_shock_volatility: S,
    /// Household relative risk aversion $\gamma_{\text{ra}} > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_jermann_quadrini_financial_shocks_enforcement_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShocksReport<S> {
    /// Steady shadow multiplier, retained for diagnosing an infeasible labor wedge.
    pub enforcement_shadow_multiplier: S,
    /// Steady labor wedge. A multiplier of one or more rules out a positive wage.
    pub financial_labor_wedge: S,
    /// Amplified equity return volatility $\sigma_E$.
    pub amplified_equity_volatility: S,
    /// Equilibrium financial-shock SDF equity risk premium (in bps).
    pub financial_shock_equity_premium_bps: S,
}

/// Quarterly binding-constraint solution of [Jermann and Quadrini (3)–(9),
/// Table 2](https://faculty.marshall.usc.edu/Vincenzo-Quadrini/papers/CSpap.pdf#page=7).
/// The scenario holds steady hours at .30, uses the supplied CRRA and
/// treats the two log innovations as independent. Volatility is that of
/// the first-order simple equity return. The premium is its conditional
/// covariance with negative marginal-utility growth. An inadmissible
/// steady state or unstable solution leaves the risk measures undefined.
pub fn evaluate_jermann_quadrini_financial_shocks_enforcement_sdf<S: Real>(
    cfg: &JermannQuadriniFinancialShocksConfig<S>,
) -> JermannQuadriniFinancialShocksReport<S> {
    let nan = S::from_f64(f64::NAN);
    let mu = TapeScope::rollback_on_err(|| {
        enforcement::steady_wedge(cfg.enforcement_capacity_xi).ok_or(())
    })
    .unwrap_or(nan);
    let (vol, premium) =
        TapeScope::rollback_on_err(|| enforcement::risk(cfg, mu).ok_or(())).unwrap_or((nan, nan));
    JermannQuadriniFinancialShocksReport {
        enforcement_shadow_multiplier: mu,
        financial_labor_wedge: if mu.val() < 1. { mu } else { nan },
        amplified_equity_volatility: vol,
        financial_shock_equity_premium_bps: premium,
    }
}

mod enforcement;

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
    /// Standard deviation of log price growth, including the zero-volatility limit.
    pub inflation_volatility: S,
    /// Correlation between real consumption growth and inflation $\rho_{c,\pi} \in (-1, 1)$.
    pub real_inflation_correlation: S,
    /// Mean log inflation.
    pub expected_inflation_rate: S,
}

/// Output metrics for [`evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabadieStochasticInflationSdfMetrics<S: Real> {
    /// Expected real return on nominal debt minus the indexed rate, in basis points.
    pub inflation_risk_premium_bps: S,
    /// Continuously compounded yield on the one-period nominal bond.
    pub equilibrium_nominal_bond_yield: S,
    /// Expected real equity return in excess of indexed debt, in basis points.
    pub monetary_equity_risk_premium_bps: S,
    /// Change in measured equity premium when nominal debt replaces indexed debt, in basis points.
    pub nominal_real_equity_premium_wedge_bps: S,
}

/// IID lognormal case of [Labadie (1.9)–(1.19), (2.3)](https://www.minneapolisfed.org/research/dp/dp12.pdf#page=7).
/// The scenario sets log discount to .020 and mean log growth to .018.
/// For gross growth C, gross inflation P and real kernel M the delayed
/// dividend gives price/output $E\[M/P\]/(1-E\[MC\])$. If $E\[MC\]\ge1$
/// the equity premium is undefined. Debt diagnostics remain available.
pub fn evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf<S: Real>(
    spec: &LabadieStochasticInflationSdfSpec<S>,
) -> LabadieStochasticInflationSdfMetrics<S> {
    let gamma = spec.relative_risk_aversion_gamma;
    let sc = spec.real_consumption_volatility;
    let sp = spec.inflation_volatility;
    let rho = spec.real_inflation_correlation;
    let inflation = spec.expected_inflation_rate;
    let nan = S::from_f64(f64::NAN);
    if !(gamma.val() >= 0.
        && gamma.val().is_finite()
        && sc.val() >= 0.
        && sc.val().is_finite()
        && sp.val() >= 0.
        && sp.val().is_finite()
        && (-1.0..=1.0).contains(&rho.val())
        && inflation.val().is_finite())
    {
        return LabadieStochasticInflationSdfMetrics {
            inflation_risk_premium_bps: nan,
            equilibrium_nominal_bond_yield: nan,
            monetary_equity_risk_premium_bps: nan,
            nominal_real_equity_premium_wedge_bps: nan,
        };
    }

    let loading = gamma * sc;
    let real_log = gamma * 0.018 + 0.020 - loading * loading * 0.5;
    let exposure = -loading * rho * sp;
    let nominal_log = real_log + inflation + exposure - sp * sp * 0.5;
    let inflation_premium = real_log.exp() * exposure.exp_m1();

    let power = S::one() - gamma;
    let shock = power * sc;
    let log_q = power * 0.018 - 0.020 + shock * shock * 0.5;
    let equity_premium = if log_q.val() < 0. {
        // E[C] - R E[MC] plus the risk on delayed dividend cash.
        let growth = (sc * sc * 0.5 + 0.018).exp();
        -growth * (-loading * sc).exp_m1() - log_q.exp_m1() * inflation_premium
    } else {
        nan
    };
    let inflation_bps = inflation_premium * 10_000.;
    LabadieStochasticInflationSdfMetrics {
        inflation_risk_premium_bps: inflation_bps,
        equilibrium_nominal_bond_yield: nominal_log,
        monetary_equity_risk_premium_bps: equity_premium * 10_000.,
        nominal_real_equity_premium_wedge_bps: -inflation_bps,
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

/// Limited-sharing illustration with perfectly aligned aggregate and
/// dispersion shocks, fixed 17% annual equity volatility and 2% trend growth.
#[inline]
pub fn evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf<S: Real>(
    spec: &AlvarezJermannEndogenousSolvencySdfSpec<S>,
) -> AlvarezJermannEndogenousSolvencySdfMetrics<S> {
    let sig_c = spec.aggregate_consumption_volatility.max_val(S::zero());
    let sig_d = spec.recession_income_dispersion.max_val(S::zero());
    let gam = spec.relative_risk_aversion.max_val(S::zero());
    let phi_s = spec.solvency_punishment_tightness.max_val(S::zero());
    let rho = spec.subjective_discount_rate.max_val(S::zero());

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
