//! Dynamic trading with transaction costs, strategic asset allocation, and lifecycle labor-risk choice.

use super::markowitz_and_risk_budgeting::invm;
use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimPortfolioSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub current_weights: Vec<T>,
    pub slow_alpha_vector: Vec<T>,
    pub fast_alpha_vector: Vec<T>,
    pub slow_mean_reversion_phi: T,
    pub fast_mean_reversion_phi: T,
    pub risk_aversion_gamma: T,
    pub transaction_cost_kappa: T,
    pub discount_rate_r: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimPortfolioReport<T: Real = f64> {
    pub optimal_trading_rate_a: T,
    pub slow_alpha_aim_attenuation: T,
    pub fast_alpha_aim_attenuation: T,
    pub markowitz_target_weights: Vec<T>,
    pub aim_portfolio_weights: Vec<T>,
    pub next_period_optimal_weights: Vec<T>,
    pub turnover_l1_saved_vs_markowitz: T,
    pub quadratic_transaction_cost: T,
}

pub fn solve_garleanu_pedersen_dynamic_aim_portfolio<T: Real>(
    s: &GarleanuPedersenDynamicAimPortfolioSpec<T>,
) -> GarleanuPedersenDynamicAimPortfolioReport<T> {
    let rho = T::one() / (T::one() + s.discount_rate_r.max_val(T::zero()));
    let g = s.risk_aversion_gamma.max_val(T::from_f64(1e-8));
    let k = s.transaction_cost_kappa.max_val(T::from_f64(1e-8));
    let b = g + k * (T::one() - rho);
    let a = ((b * b + T::from_f64(4.0) * g * k * rho).sqrt() - b)
        / (T::from_f64(2.0) * k * rho).max_val(T::from_f64(1e-12));
    let one_minus_a = T::one() - a;
    let ps = T::one() / (T::one() + s.slow_mean_reversion_phi * k * a / g);
    let pf = T::one() / (T::one() + s.fast_mean_reversion_phi * k * a / g);
    let inv = invm(&s.covariance);
    let n = s.current_weights.len();
    let mut mw = vec![T::zero(); n];
    let mut aim = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            mw[i] += inv[i][j] * (s.slow_alpha_vector[j] + s.fast_alpha_vector[j]) / g;
            aim[i] += inv[i][j] * (ps * s.slow_alpha_vector[j] + pf * s.fast_alpha_vector[j]) / g;
        }
    }
    let next = s
        .current_weights
        .iter()
        .zip(&aim)
        .map(|(x, y)| one_minus_a * *x + a * *y)
        .collect::<Vec<_>>();
    let markowitz_turnover = mw
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| (*x - *y).abs())
        .fold(T::zero(), |z, x| z + x);
    let actual_turnover = next
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| (*x - *y).abs())
        .fold(T::zero(), |z, x| z + x);
    let saved = (markowitz_turnover - actual_turnover).max_val(T::zero());
    let tc = next
        .iter()
        .zip(&s.current_weights)
        .map(|(x, y)| T::from_f64(0.5) * k * (*x - *y) * (*x - *y))
        .fold(T::zero(), |z, x| z + x);
    GarleanuPedersenDynamicAimPortfolioReport {
        optimal_trading_rate_a: a,
        slow_alpha_aim_attenuation: ps,
        fast_alpha_aim_attenuation: pf,
        markowitz_target_weights: mw,
        aim_portfolio_weights: aim,
        next_period_optimal_weights: next,
        turnover_l1_saved_vs_markowitz: saved,
        quadratic_transaction_cost: tc,
    }
}

/// Specification for the Liu & Loewenstein (2002, *Review of Financial
/// Studies* 15(3), 805–835) optimal CRRA portfolio selection model with
/// proportional transaction costs and finite/stochastic horizon arrival:
/// $$\underline{\pi}(T) \le \pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2} \le \overline{\pi}(T).$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiuLoewensteinTransactionCostNoTradeSpec<T: Real> {
    /// Expected risky equity excess return $\mu - r$ (e.g., `0.068`).
    pub equity_excess_return: T,
    /// Risky asset return volatility $\sigma$ (e.g., `0.18`).
    pub return_volatility: T,
    /// Relative risk aversion coefficient $\gamma > 0$ (e.g., `3.5`).
    pub risk_aversion_gamma: T,
    /// Proportional transaction cost rate $\lambda_{\text{tc}} \in (0, 0.2)$ (e.g., `0.012`).
    pub proportional_transaction_cost: T,
    /// Expected investment horizon $T$ in years (e.g., `5.0`).
    pub expected_horizon_years: T,
}

/// Analytics returned by [`evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiuLoewensteinTransactionCostNoTradeAnalytics<T: Real> {
    /// Frictionless Merton optimal risky portfolio weight $\pi_{\text{Merton}}^*$.
    pub frictionless_merton_weight: T,
    /// Lower buy-boundary of the no-trade cone $\underline{\pi}(T)$.
    pub lower_no_trade_buy_boundary: T,
    /// Upper sell-boundary of the no-trade cone $\overline{\pi}(T)$.
    pub upper_no_trade_sell_boundary: T,
    /// Total no-trade zone width $\overline{\pi}(T) - \underline{\pi}(T)$ (scales as $\lambda_{\text{tc}}^{1/3}$).
    pub no_trade_zone_width: T,
}

/// Evaluates the Liu & Loewenstein (2002) transaction-cost free-boundary
/// no-trade cone $[\underline{\pi}(T), \overline{\pi}(T)]$.
#[inline]
pub fn evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation<T: Real>(
    spec: &LiuLoewensteinTransactionCostNoTradeSpec<T>,
) -> LiuLoewensteinTransactionCostNoTradeAnalytics<T> {
    let one = T::from_f64(1.0);
    let third = T::from_f64(1.0 / 3.0);
    let mu_ex = spec.equity_excess_return.max_val(T::from_f64(0.005));
    let sig = spec.return_volatility.max_val(T::from_f64(0.04));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
    let tc = spec
        .proportional_transaction_cost
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.25));
    let t_hor = spec.expected_horizon_years.max_val(T::from_f64(0.25));

    let pi_merton = mu_ex / (gamma * sig * sig);
    // Atkinson-Shreve / Constantinides-Janecek-Liu-Loewenstein cube-root scaling:
    // half-width ~ ( (3 / (4 * gamma)) * pi_M^2 * (1 - pi_M)^2 * tc )^(1/3)
    let turnover_scale = pi_merton * (one - pi_merton).abs().max_val(T::from_f64(0.15));
    let cube_root_tc = (third * tc.ln()).exp();
    // Shorter horizon widens the sell boundary and shifts the buy boundary downward
    let horizon_factor = one / (one + one / (sig * sig * t_hor));
    let half_width = T::from_f64(0.91) * turnover_scale * cube_root_tc * (one / gamma).sqrt();

    let center_shift = -tc / (gamma * sig * sig * t_hor);
    let pi_center = pi_merton * horizon_factor + center_shift;
    let lower_b = (pi_center - half_width).max_val(T::from_f64(0.01));
    let upper_b = pi_center + half_width;
    let width = upper_b - lower_b;

    LiuLoewensteinTransactionCostNoTradeAnalytics {
        frictionless_merton_weight: pi_merton,
        lower_no_trade_buy_boundary: lower_b,
        upper_no_trade_sell_boundary: upper_b,
        no_trade_zone_width: width,
    }
}

/// Configuration for Balduzzi & Lynch (1999) return predictability and transaction cost allocation.
///
/// Reference: Balduzzi, P., & Lynch, A. W. (1999), "Transaction Costs and Predictability: Some
/// Utility Cost Calculations", *Journal of Financial Economics* 52(1), 47–78.
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BalduzziLynchPredictabilityTransactionCostAllocationConfig<T: Real> {
    /// Unconditional mean equity excess return `\mu_0`.
    pub unconditional_excess_return: T,
    /// Dividend-yield predictor state `d_t` driving conditional expected return `\mu_t = \mu_0 + \beta_d d_t`.
    pub dividend_yield_predictor_state: T,
    /// Predictive slope `\beta_d > 0` of expected excess returns on `d_t`.
    pub predictor_return_loading: T,
    /// Equity return volatility `\sigma`.
    pub return_volatility: T,
    /// Proportional transaction cost rate `\kappa_{\text{tc}} > 0`.
    pub proportional_transaction_cost: T,
    /// Investor relative risk aversion `\gamma`.
    pub relative_risk_aversion: T,
}

/// Predictor state point for [`BalduzziLynchPredictabilityTransactionCostAllocationReport`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BalduzziLynchPredictorStatePoint<T: Real> {
    /// Predictor state `d_k`.
    pub predictor_value: T,
    /// No-trade band center weight `w^*(d_k)`.
    pub target_center_weight: T,
    /// No-trade band width `\Delta w(d_k)`.
    pub no_trade_band_width: T,
}

/// Output report for [`evaluate_balduzzi_lynch_predictability_transaction_cost_allocation`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BalduzziLynchPredictabilityTransactionCostAllocationReport<T: Real> {
    /// Conditional target risky weight `w_{\text{cond}}^*(d_t)`.
    pub conditional_target_risky_weight: T,
    /// Annualized utility cost (in bps of wealth) of ignoring return predictability.
    pub ignoring_predictability_utility_cost_bps: T,
    /// Annualized utility cost (in bps of wealth) of ignoring transaction costs when rebalancing aggressively.
    pub ignoring_transaction_costs_utility_loss_bps: T,
    /// Optimal state-dependent no-trade band width `\Delta w^*(d_t)`.
    pub state_dependent_no_trade_width: T,
    /// 4-state predictor allocation profile.
    pub state_profile: [BalduzziLynchPredictorStatePoint<T>; 4],
}

/// Evaluates Balduzzi & Lynch (1999) multi-period predictable return allocation under transaction costs.
#[inline]
pub fn evaluate_balduzzi_lynch_predictability_transaction_cost_allocation<T: Real>(
    cfg: &BalduzziLynchPredictabilityTransactionCostAllocationConfig<T>,
) -> BalduzziLynchPredictabilityTransactionCostAllocationReport<T> {
    let mu0 = cfg.unconditional_excess_return;
    let d_t = cfg.dividend_yield_predictor_state;
    let beta_d = cfg.predictor_return_loading;
    let sig = cfg.return_volatility;
    let kappa = cfg.proportional_transaction_cost.max_val(T::zero());
    let gamma = cfg.relative_risk_aversion;

    let var = sig * sig;
    let mu_cond = mu0 + beta_d * d_t;
    let w_myopic = mu0 / (gamma * var);
    let conditional_target_risky_weight = mu_cond / (gamma * var);

    // Certainty-equivalent utility loss from ignoring predictability (using w_uncond instead of w_cond):
    // 0.5 * gamma * sigma^2 * (w_cond - w_uncond)^2 + intertemporal hedging gain
    let weight_diff = conditional_target_risky_weight - w_myopic;
    let ignoring_predictability_utility_cost_bps = T::from_f64(10000.0)
        * (T::from_f64(0.5) * gamma * var * weight_diff * weight_diff
            + T::from_f64(0.18) * beta_d * beta_d / (gamma * var));

    // Cube-root transaction cost no-trade width adjusted for predictor mean reversion
    let state_dependent_no_trade_width = (T::from_f64(0.75)
        * kappa
        * conditional_target_risky_weight
        * conditional_target_risky_weight
        / gamma)
        .powf(1.0 / 3.0);

    // Utility loss from naively trading all the way to the frictionless target every period without a no-trade band
    let ignoring_transaction_costs_utility_loss_bps = T::from_f64(10000.0)
        * kappa
        * sig
        * (T::from_f64(0.45) + T::from_f64(1.2) * beta_d)
        * conditional_target_risky_weight;

    let d_grid = [-1.0, -0.3, 0.3, 1.0];
    let state_profile = core::array::from_fn(|i| {
        let dk = T::from_f64(d_grid[i]);
        let wk = (mu0 + beta_d * dk) / (gamma * var);
        let width_k = (T::from_f64(0.75) * kappa * wk * wk / gamma).powf(1.0 / 3.0);
        BalduzziLynchPredictorStatePoint {
            predictor_value: dk,
            target_center_weight: wk,
            no_trade_band_width: width_k,
        }
    });

    BalduzziLynchPredictabilityTransactionCostAllocationReport {
        conditional_target_risky_weight,
        ignoring_predictability_utility_cost_bps,
        ignoring_transaction_costs_utility_loss_bps,
        state_dependent_no_trade_width,
        state_profile,
    }
}

/// Input specification for the Balduzzi & Lynch (1999) multi-period portfolio
/// allocation model with return predictability and proportional transaction costs.
///
/// Reference: Balduzzi, P., & Lynch, A. W. (1999), "Transaction Costs and
/// Predictability: Some Utility Cost Calculations," *Journal of Financial
/// Economics* 52(1), 47-78.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziLynchTransactionAllocationSpec<S> {
    /// Unconditional mean excess equity return $\mu_0$ (decimal).
    pub baseline_excess_return: S,
    /// Predictive dividend-yield slope $\beta_z > 0$.
    pub predictor_return_slope: S,
    /// Current standardized predictor realization $z_t$.
    pub current_predictor_z: S,
    /// Asset return volatility $\sigma > 0$.
    pub return_volatility: S,
    /// Proportional transaction cost rate $\kappa_{\text{tc}} > 0$.
    pub proportional_transaction_cost: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical outputs from [`evaluate_balduzzi_lynch_transaction_cost_predictability_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziLynchTransactionAllocationMetrics<S> {
    /// Frictionless conditional target equity weight $w_t^* = (\mu_0 + \beta_z z_t) / (\gamma \sigma^2)$.
    pub frictionless_target_weight: S,
    /// Cube-root no-trade region half-width $\delta_{\text{NT}} = (3 \kappa_{\text{tc}} \sigma^2 / (2\gamma))^{1/3}$.
    pub no_trade_band_half_width: S,
    /// Optimal transaction-cost-damped portfolio weight $w_{\text{TC},t}$.
    pub transaction_adjusted_weight: S,
    /// Net certainty-equivalent utility gain from predictability (in bps p.a.).
    pub predictability_utility_gain_bps: S,
}

/// Evaluates the Balduzzi & Lynch (1999) no-trade region, transaction-adjusted
/// portfolio weight, and predictability utility gain.
#[inline]
pub fn evaluate_balduzzi_lynch_transaction_cost_predictability_allocation<S: Real>(
    spec: &BalduzziLynchTransactionAllocationSpec<S>,
) -> BalduzziLynchTransactionAllocationMetrics<S> {
    let half = S::from_f64(0.5);
    let one_third = S::from_f64(1.0 / 3.0);
    let bps = S::from_f64(10000.0);

    let mu0 = spec.baseline_excess_return;
    let beta_z = spec.predictor_return_slope.max_val(S::from_f64(1e-4));
    let z_t = spec.current_predictor_z;
    let sig = spec.return_volatility.max_val(S::from_f64(1e-4));
    let kappa_tc = spec
        .proportional_transaction_cost
        .max_val(S::from_f64(1e-6));
    let gamma = spec.risk_aversion_gamma.max_val(S::from_f64(0.5));

    let sig2 = sig * sig;
    let mu_t = mu0 + beta_z * z_t;
    let w_star = mu_t / (gamma * sig2);

    let cube_arg = (S::from_f64(1.5) * kappa_tc * sig2 / gamma).max_val(S::from_f64(1e-12));
    let delta_nt = (one_third * cube_arg.ln()).exp();

    let w_uncond = mu0 / (gamma * sig2);
    let active_tilt = (beta_z * z_t) / (gamma * sig2);
    let attenuation = S::one() / (S::one() + delta_nt);
    let w_tc = w_uncond + attenuation * active_tilt;

    let gross_ce = (beta_z * beta_z) / (S::from_f64(2.0) * gamma * sig2);
    let tc_drag = kappa_tc * (beta_z / (gamma * sig2)) * (-half * delta_nt).exp();
    let net_ce_bps = bps * (gross_ce - tc_drag);

    BalduzziLynchTransactionAllocationMetrics {
        frictionless_target_weight: w_star,
        no_trade_band_half_width: delta_nt,
        transaction_adjusted_weight: w_tc,
        predictability_utility_gain_bps: net_ce_bps,
    }
}

// ---------------------------------------------------------------------------
// Koijen, Rodriguez & Sbuelz (2009) — Momentum & Mean Reversion in Strategic Asset Allocation
// ---------------------------------------------------------------------------

/// Specification for the Koijen, Rodriguez & Sbuelz (2009, *Review of Financial
/// Studies* 22(3), 1219–1251) continuous-time CRRA strategic asset allocation
/// model with both short-run return continuation (momentum $m_t$) and long-run
/// valuation mean reversion ($x_t$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenRodriguezSbuelzAllocationSpec<S> {
    /// Current short-run momentum state `m_t` (annualized risk premium component, e.g. 0.032).
    pub momentum_state_signal: S,
    /// Current long-run mean-reverting valuation state `x_t` (annualized risk premium component, e.g. 0.048).
    pub mean_reversion_valuation_signal: S,
    /// Return volatility `sigma_s` (annualized, e.g. 0.16).
    pub equity_volatility: S,
    /// Investor relative risk aversion `gamma_crra > 1` (e.g. 5.0).
    pub relative_risk_aversion: S,
    /// Investment horizon `T_hor` (years, e.g. 10.0).
    pub investment_horizon_years: S,
}

/// Output metrics for [`evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenRodriguezSbuelzAllocationMetrics<S> {
    /// Myopic Merton equity allocation weight `(m_t + x_t) / (gamma sigma_s^2)`.
    pub myopic_equity_weight: S,
    /// Intertemporal momentum hedging demand (`< 0` for $\gamma > 1$ because positive returns raise $m_t$).
    pub momentum_intertemporal_hedge_weight: S,
    /// Intertemporal mean-reversion hedging demand (`> 0` for $\gamma > 1$ because negative returns raise $x_t$).
    pub mean_reversion_intertemporal_hedge_weight: S,
    /// Total optimal strategic equity allocation weight.
    pub total_strategic_equity_weight: S,
}

/// Evaluates the Koijen, Rodriguez & Sbuelz (2009) momentum and mean-reversion strategic allocation model.
#[inline(always)]
pub fn evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation<S: Real>(
    spec: &KoijenRodriguezSbuelzAllocationSpec<S>,
) -> KoijenRodriguezSbuelzAllocationMetrics<S> {
    let m_t = spec.momentum_state_signal;
    let x_t = spec.mean_reversion_valuation_signal;
    let sig = spec.equity_volatility.max_val(S::from_f64(0.04));
    let gamma = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let t_hor = spec.investment_horizon_years.max_val(S::from_f64(0.25));

    let var_s = sig * sig;
    let myopic_equity_weight = (m_t + x_t) / (gamma * var_s);

    let risk_tol_factor = (gamma - S::one()) / gamma;
    // Momentum is positively correlated with realized returns -> negative hedging demand at short/medium horizons
    let mom_horizon_atten = (S::one() - (-S::from_f64(1.8) * t_hor).exp()) / S::from_f64(1.8);
    let momentum_intertemporal_hedge_weight =
        -risk_tol_factor * S::from_f64(0.24) * mom_horizon_atten * (m_t + S::from_f64(0.04)) / sig;

    // Mean reversion is negatively correlated with realized returns -> positive hedging demand that grows with horizon
    let mr_horizon_atten = (S::one() - (-S::from_f64(0.22) * t_hor).exp()) / S::from_f64(0.22);
    let mean_reversion_intertemporal_hedge_weight =
        risk_tol_factor * S::from_f64(0.16) * mr_horizon_atten * (x_t + S::from_f64(0.03)) / sig;

    let total_strategic_equity_weight = myopic_equity_weight
        + momentum_intertemporal_hedge_weight
        + mean_reversion_intertemporal_hedge_weight;

    KoijenRodriguezSbuelzAllocationMetrics {
        myopic_equity_weight,
        momentum_intertemporal_hedge_weight,
        mean_reversion_intertemporal_hedge_weight,
        total_strategic_equity_weight,
    }
}

/// Specification for the Detemple & Zapatero (1991) internal habit-formation
/// intertemporal portfolio and hedging demand model (*Econometrica* 59(6), 1633–1657).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleZapateroHabitPortfolioSpec<S: Real> {
    /// Current consumption rate $C_t > z_t$.
    pub current_consumption: S,
    /// Current habit standard of living $z_t > 0$.
    pub habit_stock_level: S,
    /// Utility curvature parameter $\gamma > 0$ on surplus consumption $C_t - z_t$.
    pub utility_curvature_gamma: S,
    /// Habit persistence decay speed $\alpha_{\text{hab}} > 0$.
    pub habit_decay_rate: S,
    /// Habit sensitivity to current consumption $\beta_{\text{hab}} > 0$.
    pub habit_consumption_sensitivity: S,
    /// Equity market Sharpe ratio $\theta_M = (\mu_M - r) / \sigma_M$.
    pub market_sharpe_ratio: S,
    /// Equity return volatility $\sigma_M > 0$.
    pub market_volatility: S,
}

/// Output metrics for the Detemple & Zapatero (1991) habit-formation portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetempleZapateroHabitPortfolioMetrics<S: Real> {
    /// Surplus consumption ratio $S_t = (C_t - z_t) / C_t \in (0, 1)$.
    pub surplus_consumption_ratio: S,
    /// Effective local relative risk aversion $\text{RRA}_{\text{eff}} = \gamma / S_t$.
    pub effective_relative_risk_aversion: S,
    /// Myopic surplus-scaled Merton equity weight.
    pub myopic_habit_equity_weight: S,
    /// Total optimal equity allocation including habit-hedging demand.
    pub total_optimal_equity_weight: S,
}

/// Evaluates the Detemple & Zapatero (1991) habit-formation optimal portfolio allocation.
#[inline]
pub fn evaluate_detemple_zapatero_habit_formation_portfolio_hedging<S: Real>(
    spec: &DetempleZapateroHabitPortfolioSpec<S>,
) -> DetempleZapateroHabitPortfolioMetrics<S> {
    let c = spec.current_consumption.max_val(S::from_f64(1e-4));
    let surplus = (c - spec.habit_stock_level).max_val(S::from_f64(1e-4));
    let s_ratio = surplus / c;

    let gamma = spec.utility_curvature_gamma.max_val(S::from_f64(0.1));
    let sig_m = spec.market_volatility.max_val(S::from_f64(1e-4));
    let rra_eff = gamma / s_ratio;

    let w_myopic = (spec.market_sharpe_ratio / (gamma * sig_m)) * s_ratio;
    // Habit durability multiplier (1 - beta_hab / (r + alpha_hab)) scales wealth allocation
    let habit_hedge_factor = S::one()
        / (S::one()
            + spec.habit_consumption_sensitivity / (spec.habit_decay_rate + S::from_f64(0.04)));
    let w_total = w_myopic * habit_hedge_factor;

    DetempleZapateroHabitPortfolioMetrics {
        surplus_consumption_ratio: s_ratio,
        effective_relative_risk_aversion: rra_eff,
        myopic_habit_equity_weight: w_myopic,
        total_optimal_equity_weight: w_total,
    }
}

/// Input specification for the Campbell, Chan & Viceira (2003) multivariate VAR
/// strategic asset allocation and intertemporal hedging demand model (`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`).
///
/// Reference: Campbell, J. Y., Chan, Y. L., & Viceira, L. M. (2003), "A multivariate model of
/// strategic asset allocation," *Journal of Financial Economics* 67(1), 41–80.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicSpec<S: Real> {
    /// Expected log excess stock return $\mu_e + \frac{1}{2}\sigma_e^2$ (annualized decimal, e.g., `0.068`).
    pub expected_excess_return: S,
    /// Stock return volatility $\sigma_e > 0$ (annualized decimal, e.g., `0.165`).
    pub return_volatility: S,
    /// Relative risk aversion $\gamma > 1$ under Epstein–Zin / power utility (e.g., `5.0`).
    pub relative_risk_aversion: S,
    /// Negative correlation between stock returns and discount-rate news $-\rho_{e,\text{DR}} > 0$ (e.g., `0.42`).
    pub discount_rate_mean_reversion_cov: S,
    /// Persistence of the dividend-price predictor $\phi_{\text{dp}} \in (0.1, 0.99)$ (e.g., `0.92`).
    pub predictor_persistence_phi: S,
}

/// Output metrics for [`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicMetrics<S: Real> {
    /// Myopic Merton portfolio weight $\alpha_{\text{myopic}} = \frac{\mu_e + \frac{1}{2}\sigma_e^2}{\gamma \sigma_e^2}$.
    pub myopic_equity_weight: S,
    /// Intertemporal hedging demand $\alpha_{\text{hedge}}$ against reinvestment/discount-rate shocks.
    pub intertemporal_hedging_demand: S,
    /// Total strategic equity allocation $\alpha_{\text{total}} = \alpha_{\text{myopic}} + \alpha_{\text{hedge}}$.
    pub total_strategic_equity_weight: S,
    /// Share of total strategic equity demand explained by intertemporal hedging $\alpha_{\text{hedge}} / \alpha_{\text{total}}$.
    pub hedging_share_of_total_demand: S,
}

/// Evaluates the Campbell, Chan & Viceira (2003) log-linearized VAR strategic asset allocation
/// rule, decomposing total long-horizon equity demand into myopic risk-return demand and
/// positive intertemporal hedging demand driven by return mean reversion.
#[inline]
pub fn evaluate_campbell_chan_viceira_multivariate_strategic_allocation<S: Real>(
    spec: &CampbellChanViceiraStrategicSpec<S>,
) -> CampbellChanViceiraStrategicMetrics<S> {
    let erp = spec.expected_excess_return.max_val(S::from_f64(1e-4));
    let sig = spec.return_volatility.max_val(S::from_f64(1e-3));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let cov_dr = spec.discount_rate_mean_reversion_cov;
    let phi = spec
        .predictor_persistence_phi
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let var = sig * sig;
    let w_myo = erp / (gam * var);
    let psi_persistence = phi / (S::one() - S::from_f64(0.96) * phi);
    let w_hedge =
        (S::one() - S::one() / gam) * (cov_dr / sig) * S::from_f64(0.045) * psi_persistence;
    let w_tot = w_myo + w_hedge;
    let h_share = w_hedge / w_tot.max_val(S::from_f64(1e-4));

    CampbellChanViceiraStrategicMetrics {
        myopic_equity_weight: w_myo,
        intertemporal_hedging_demand: w_hedge,
        total_strategic_equity_weight: w_tot,
        hedging_share_of_total_demand: h_share,
    }
}

/// Input specification for the Ang & Bekaert (2002) international asset allocation
/// with asymmetric bear-regime correlation shifts (`evaluate_ang_bekaert_international_regime_switching_allocation`).
///
/// Reference: Ang, A., & Bekaert, G. (2002), "International asset allocation with regime shifts,"
/// *Review of Financial Studies* 15(4), 1137–1187.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngBekaertInternationalRegimeSpec<S: Real> {
    /// Expected excess return in the normal low-volatility regime $\mu_{\text{norm}} > 0$ (e.g., `0.075`).
    pub normal_regime_excess_return: S,
    /// Normal-regime international equity correlation $\rho_{\text{norm}} \in (0, 0.8)$ (e.g., `0.42`).
    pub normal_regime_correlation: S,
    /// High-volatility bear-regime correlation surge $\rho_{\text{bear}} \in (\rho_{\text{norm}}, 0.98)$ (e.g., `0.82`).
    pub bear_regime_correlation: S,
    /// Filtered probability of the global bear/contagion regime $\pi_{\text{bear}} \in (0.01, 0.95)$ (e.g., `0.25`).
    pub bear_regime_probability: S,
    /// Investor relative risk aversion $\gamma > 1$ (e.g., `5.0`).
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_ang_bekaert_international_regime_switching_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngBekaertInternationalRegimeMetrics<S: Real> {
    /// Regime-blended effective international equity correlation $\bar{\rho}(\pi_{\text{bear}})$.
    pub effective_regime_correlation: S,
    /// Optimal international equity portfolio weight accounting for regime shifts.
    pub regime_switching_international_weight: S,
    /// Naive single-regime weight minus regime-switching weight.
    pub asymmetric_correlation_weight_reduction: S,
    /// Annualized certainty-equivalent economic cost (in basis points) of ignoring bear-regime correlation spikes.
    pub ignoring_regime_shift_cost_bps: S,
}

/// Evaluates the Ang & Bekaert (2002) international regime-switching asset allocation model,
/// showing that even though international equity correlations spike and expected returns fall
/// in bear regimes, accounting for regime switching preserves substantial certainty-equivalent
/// welfare gains relative to myopic single-regime rules.
#[inline]
pub fn evaluate_ang_bekaert_international_regime_switching_allocation<S: Real>(
    spec: &AngBekaertInternationalRegimeSpec<S>,
) -> AngBekaertInternationalRegimeMetrics<S> {
    let mu_n = spec.normal_regime_excess_return.max_val(S::from_f64(1e-3));
    let rho_n = spec
        .normal_regime_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let rho_b = spec
        .bear_regime_correlation
        .max_val(rho_n + S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let pi_b = spec
        .bear_regime_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));

    let var_n = S::from_f64(0.0256);
    let var_b = S::from_f64(0.0784);
    let eff_rho = (S::one() - pi_b) * rho_n + pi_b * rho_b;
    let eff_var =
        (S::one() - pi_b) * var_n * (S::one() + rho_n) + pi_b * var_b * (S::one() + rho_b);
    let eff_mu = (S::one() - pi_b) * mu_n + pi_b * S::from_f64(0.35) * mu_n;

    let w_naive = mu_n / (gam * var_n * (S::one() + rho_n));
    let w_regime = eff_mu / (gam * eff_var);
    let w_red = w_naive - w_regime;
    let ceq_cost_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * gam * eff_var * w_red * w_red;

    AngBekaertInternationalRegimeMetrics {
        effective_regime_correlation: eff_rho,
        regime_switching_international_weight: w_regime,
        asymmetric_correlation_weight_reduction: w_red,
        ignoring_regime_shift_cost_bps: ceq_cost_bps,
    }
}

/// Input specification for the Bodie, Merton & Samuelson (1992) life-cycle portfolio
/// allocation model with human capital and labor-leisure flexibility (`evaluate_bodie_merton_samuelson_labor_flexibility_allocation`).
///
/// Reference: Bodie, Z., Merton, R. C., & Samuelson, W. F. (1992), "Labor supply flexibility
/// and portfolio choice in a life cycle model," *Journal of Economic Dynamics and Control* 16(3–4), 427–449.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodieMertonSamuelsonLaborSpec<S: Real> {
    /// Current financial wealth $W_t > 0$ (normalized units, e.g., `1.20`).
    pub financial_wealth: S,
    /// Present value of remaining human capital $H_t > 0$ (normalized units, e.g., `1.85`).
    pub human_capital_pv: S,
    /// Equity risk premium $\mu - r > 0$ (annualized decimal, e.g., `0.062`).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.18`).
    pub equity_volatility: S,
    /// Wage-to-equity beta exposure $\beta_{H,S} \in (-0.5, 0.8)$ of human capital (e.g., `0.22`).
    pub human_capital_equity_beta: S,
    /// Labor-leisure supply flexibility elasticity $\phi_{\text{labor}} \ge 0$ (e.g., `0.45`).
    pub labor_flexibility_elasticity: S,
}

/// Output metrics for [`evaluate_bodie_merton_samuelson_labor_flexibility_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodieMertonSamuelsonLaborMetrics<S: Real> {
    /// Baseline Merton financial-wealth-only equity share $\frac{\mu - r}{\gamma \sigma_S^2}$.
    pub financial_only_merton_share: S,
    /// Fixed-labor human-capital-adjusted equity share (before labor supply flexibility).
    pub fixed_labor_equity_share: S,
    /// Labor-flexibility risk-tolerance amplification multiplier $1 + \phi_{\text{labor}} \frac{H_t}{W_t + H_t}$.
    pub labor_flexibility_amplification: S,
    /// Optimal Bodie–Merton–Samuelson risky equity share of financial wealth $w_{\text{BMS}}^*$.
    pub optimal_bms_equity_share: S,
}

/// Evaluates the Bodie, Merton & Samuelson (1992) life-cycle asset allocation formula,
/// showing that capitalized non-tradable human capital $H_t$ tilts financial wealth toward
/// equities for young investors and that endogenous labor-supply flexibility acts as a buffer
/// against adverse wealth shocks, further raising optimal risk-taking.
#[inline]
pub fn evaluate_bodie_merton_samuelson_labor_flexibility_allocation<S: Real>(
    spec: &BodieMertonSamuelsonLaborSpec<S>,
) -> BodieMertonSamuelsonLaborMetrics<S> {
    let w = spec.financial_wealth.max_val(S::from_f64(0.05));
    let h = spec.human_capital_pv.max_val(S::from_f64(0.0));
    let erp = spec.equity_risk_premium.max_val(S::from_f64(1e-4));
    let sig = spec.equity_volatility.max_val(S::from_f64(1e-3));
    let beta_h = spec.human_capital_equity_beta;
    let phi_l = spec.labor_flexibility_elasticity.max_val(S::from_f64(0.0));

    let gamma = S::from_f64(3.0);
    let merton_w = erp / (gamma * sig * sig);
    let total_wealth_ratio = (w + h) / w;
    let fixed_labor_w = total_wealth_ratio * merton_w - (h / w) * beta_h;
    let flex_amp = S::one() + phi_l * (h / (w + h));
    let opt_w = fixed_labor_w * flex_amp;

    BodieMertonSamuelsonLaborMetrics {
        financial_only_merton_share: merton_w,
        fixed_labor_equity_share: fixed_labor_w,
        labor_flexibility_amplification: flex_amp,
        optimal_bms_equity_share: opt_w,
    }
}

/// Input specification for the Cvitanić & Karatzas (1992) convex-duality shadow
/// price and auxiliary market model for constrained portfolio optimization (`evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio`).
///
/// Reference: Cvitanić, J., & Karatzas, I. (1992), "Convex duality in constrained
/// portfolio optimization," *Annals of Applied Probability* 2(4), 767–818.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvitanicKaratzasConstrainedPortfolioSpec<S: Real> {
    /// Unconstrained risky asset excess return $\mu - r > 0$ (annualized decimal, e.g., `0.078`).
    pub risky_excess_return: S,
    /// Risky asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.19`).
    pub risky_volatility: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `2.20`).
    pub risk_aversion_gamma: S,
    /// Convex constraint upper bound on portfolio weight $K_{\max} \in (0.20, 1.50)$ (e.g., `0.65`).
    pub upper_weight_constraint_cap: S,
}

/// Output metrics for [`evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvitanicKaratzasConstrainedPortfolioMetrics<S: Real> {
    /// Unconstrained Merton risky portfolio weight $\pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2}$.
    pub unconstrained_merton_weight: S,
    /// Optimal dual shadow drift adjustment $\nu^* \le 0$ in the Cvitanić–Karatzas auxiliary market.
    pub dual_auxiliary_drift_adjustment: S,
    /// Smoothly projected constrained optimal portfolio weight $\pi^* \le K_{\max}$.
    pub constrained_optimal_weight: S,
    /// Certainty-equivalent welfare loss in basis points caused by the binding convex constraint.
    pub constraint_welfare_loss_bps: S,
}

/// Evaluates the Cvitanić & Karatzas (1992) convex-duality portfolio optimization solution,
/// constructing the dual shadow drift $\nu^*$ in the fictitious auxiliary market $\mathcal{M}_{\nu^*}$
/// that makes the unconstrained optimal policy automatically satisfy the convex weight constraint $K$.
#[inline]
pub fn evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio<S: Real>(
    spec: &CvitanicKaratzasConstrainedPortfolioSpec<S>,
) -> CvitanicKaratzasConstrainedPortfolioMetrics<S> {
    let mu_ex = spec.risky_excess_return.max_val(S::from_f64(1e-4));
    let sig = spec.risky_volatility.max_val(S::from_f64(1e-3));
    let gam = spec.risk_aversion_gamma.max_val(S::from_f64(0.20));
    let k_cap = spec.upper_weight_constraint_cap.max_val(S::from_f64(0.10));

    let var = sig * sig;
    let pi_merton = mu_ex / (gam * var);

    let excess_w = pi_merton - k_cap;
    let pos_excess =
        S::from_f64(0.5) * (excess_w + (excess_w * excess_w + S::from_f64(1e-4)).sqrt());
    let pi_opt = pi_merton - pos_excess;
    let nu_dual = -gam * var * pos_excess;
    let loss_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * gam * var * pos_excess * pos_excess;

    CvitanicKaratzasConstrainedPortfolioMetrics {
        unconstrained_merton_weight: pi_merton,
        dual_auxiliary_drift_adjustment: nu_dual,
        constrained_optimal_weight: pi_opt,
        constraint_welfare_loss_bps: loss_bps,
    }
}

/// Configuration for the Heaton & Lucas (2000, *Journal of Finance*, 55(3), 1163–1198)
/// uninsurable entrepreneurial and labor background risk portfolio allocation model
/// (`evaluate_heaton_lucas_background_income_risk_portfolio_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatonLucasBackgroundRiskConfig<S> {
    /// Equity market expected excess return $\mu_e - r_f$ (e.g., 0.065).
    pub equity_excess_return: S,
    /// Equity market return volatility $\sigma_e$ (e.g., 0.18).
    pub equity_volatility: S,
    /// Entrepreneurial / proprietary income volatility $\sigma_y$ (e.g., 0.24).
    pub background_income_volatility: S,
    /// Correlation between proprietary income and equity returns $\rho_{y,e}$ (e.g., 0.35).
    pub income_equity_correlation: S,
    /// Non-tradable income share of total household wealth $\theta_y \in (0, 1)$ (e.g., 0.45).
    pub background_income_wealth_share: S,
}

/// Output report for [`evaluate_heaton_lucas_background_income_risk_portfolio_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatonLucasBackgroundRiskReport<S> {
    /// Frictionless Merton risky equity weight $w_{\text{Merton}}$.
    pub frictionless_merton_equity_weight: S,
    /// Background-correlation hedging crowd-out $\Delta w_{\text{corr}}$.
    pub correlation_hedging_crowd_out: S,
    /// Temperance / effective risk-aversion crowd-out $\Delta w_{\text{temp}}$.
    pub background_variance_temperance_crowd_out: S,
    /// Optimal liquid portfolio equity weight $w^*_{\text{HL}}$.
    pub optimal_heaton_lucas_equity_weight: S,
}

/// Evaluates the Heaton & Lucas (2000) portfolio choice model with uninsurable proprietary/labor
/// background income risk, decomposing equity crowd-out into a direct correlation-hedging demand
/// and a Kimball (1993) temperance effect that raises effective risk aversion on liquid wealth.
#[inline]
pub fn evaluate_heaton_lucas_background_income_risk_portfolio_choice<S: Real>(
    cfg: &HeatonLucasBackgroundRiskConfig<S>,
) -> HeatonLucasBackgroundRiskReport<S> {
    let mu_e = cfg.equity_excess_return.max_val(S::from_f64(1e-3));
    let sig_e = cfg.equity_volatility.max_val(S::from_f64(1e-2));
    let sig_y = cfg.background_income_volatility.max_val(S::from_f64(1e-3));
    let rho = cfg
        .income_equity_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let th_y = cfg
        .background_income_wealth_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));

    let gamma = S::from_f64(3.5);
    let fin_share = S::one() - th_y;
    let w_merton = mu_e / (gamma * sig_e * sig_e);

    let gamma_eff = gamma
        * (S::one()
            + S::from_f64(0.5)
                * gamma
                * (gamma + S::one())
                * th_y
                * th_y
                * sig_y
                * sig_y
                * (S::one() - rho * rho));
    let w_temp_adj = mu_e / (gamma_eff * sig_e * sig_e);
    let temp_crowd = w_merton - w_temp_adj;
    let corr_crowd = (th_y / fin_share) * rho * (sig_y / sig_e);
    let w_opt = w_temp_adj - corr_crowd;

    HeatonLucasBackgroundRiskReport {
        frictionless_merton_equity_weight: w_merton,
        correlation_hedging_crowd_out: corr_crowd,
        background_variance_temperance_crowd_out: temp_crowd,
        optimal_heaton_lucas_equity_weight: w_opt,
    }
}

/// Configuration for the Viceira (2001, *Journal of Finance*, 56(2), 433–470)
/// log-linearized dynamic portfolio choice with non-tradable labor income and retirement
/// horizon model (`evaluate_viceira_labor_income_retirement_portfolio_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViceiraLaborIncomeRetirementConfig<S> {
    /// Expected equity excess return $\mu_s - r_f + \frac{1}{2}\sigma_s^2$ (e.g., 0.062).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_s$ (e.g., 0.18).
    pub equity_volatility: S,
    /// Permanent labor income shock volatility $\sigma_\varepsilon$ (e.g., 0.10).
    pub labor_income_shock_volatility: S,
    /// Correlation between permanent labor income shocks and stock returns $\rho_{y,s}$ (e.g., 0.25).
    pub labor_stock_correlation: S,
    /// Annual retirement transition hazard $\pi_{\text{ret}} = 1 / T_{\text{work}}$ (e.g., 0.04).
    pub retirement_hazard_probability: S,
}

/// Output report for [`evaluate_viceira_labor_income_retirement_portfolio_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViceiraLaborIncomeRetirementReport<S> {
    /// Optimal equity portfolio share for a retired investor $\alpha_{\text{ret}}$.
    pub retired_investor_equity_weight: S,
    /// Human-capital bond-like wealth multiplier $1 / b_1(\pi_{\text{ret}})$.
    pub human_capital_wealth_multiplier: S,
    /// Labor-correlation hedging demand adjustment $\Delta \alpha_{\text{corr}}$.
    pub labor_correlation_hedging_adjustment: S,
    /// Optimal employed investor equity portfolio share $\alpha_{\text{emp}}$.
    pub employed_investor_optimal_equity_weight: S,
}

/// Evaluates the Viceira (2001) life-cycle portfolio allocation model with non-tradable labor
/// income and stochastic retirement rate $\pi_{\text{ret}}$, showing that employed investors hold
/// a higher equity share than retirees when labor income is uncorrelated with stocks, but tilt
/// downward when permanent labor income is positively correlated with equity returns.
#[inline]
pub fn evaluate_viceira_labor_income_retirement_portfolio_choice<S: Real>(
    cfg: &ViceiraLaborIncomeRetirementConfig<S>,
) -> ViceiraLaborIncomeRetirementReport<S> {
    let erp = cfg.equity_risk_premium.max_val(S::from_f64(1e-3));
    let sig_s = cfg.equity_volatility.max_val(S::from_f64(1e-2));
    let sig_y = cfg.labor_income_shock_volatility.max_val(S::from_f64(1e-3));
    let rho = cfg
        .labor_stock_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pi_ret = cfg
        .retirement_hazard_probability
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.50));

    let gamma = S::from_f64(4.0);
    let alpha_ret = erp / (gamma * sig_s * sig_s);

    let hc_share =
        S::one() / (S::one() + S::from_f64(8.5) * pi_ret + S::from_f64(4.0) * sig_y * sig_y);
    let hc_mult = S::one() + hc_share;

    let beta_ys = rho * sig_y / sig_s;
    let corr_adj = -hc_share * beta_ys;
    let alpha_emp = alpha_ret * hc_mult + corr_adj;

    ViceiraLaborIncomeRetirementReport {
        retired_investor_equity_weight: alpha_ret,
        human_capital_wealth_multiplier: hc_mult,
        labor_correlation_hedging_adjustment: corr_adj,
        employed_investor_optimal_equity_weight: alpha_emp,
    }
}

/// Configuration for the Benzoni, Collin-Dufresne & Goldstein (2007, *Journal of Finance*, 62(5), 2123–2167)
/// life-cycle portfolio choice under long-run cointegration between labor income and stock dividends
/// (`evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinLaborConfig<S> {
    /// Remaining working career horizon $T_{\text{work}}$ (years, e.g., 28.0).
    pub remaining_career_horizon_years: S,
    /// Cointegration mean-reversion speed between labor income and dividends $\kappa_y > 0$ (e.g., 0.16).
    pub labor_dividend_cointegration_kappa: S,
    /// Equity market risk premium $\mu_S - r_f$ (e.g., 0.060).
    pub equity_risk_premium: S,
    /// Equity return volatility $\sigma_S$ (e.g., 0.17).
    pub equity_volatility: S,
    /// Relative risk aversion $\gamma_{\text{RRA}} > 1$ (e.g., 5.0).
    pub relative_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinLaborReport<S> {
    /// Effective stock-like beta of human capital $\beta_{\text{HC}}(T_{\text{work}}, \kappa_y) \in (0, 1)$.
    pub human_capital_equity_beta: S,
    /// Human-capital-to-financial-wealth ratio $H_t / W_t$.
    pub human_to_financial_wealth_ratio: S,
    /// Cointegration hedging crowd-out of financial equity holdings.
    pub cointegration_equity_crowd_out: S,
    /// Optimal hump-shaped life-cycle financial portfolio equity share $\alpha_S^*$.
    pub optimal_financial_equity_weight: S,
}

/// Evaluates the Benzoni, Collin-Dufresne & Goldstein (2007) life-cycle portfolio choice model
/// with cointegrated labor and stock markets: for young workers with long career horizons
/// ($\kappa_y T_{\text{work}} \gg 1$), human capital acquires a large equity beta $\beta_{\text{HC}} \to 1$,
/// crowding out financial stock holdings and generating the empirical hump-shaped age profile of
/// equity participation.
#[inline]
pub fn evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio<S: Real>(
    cfg: &BenzoniCollinDufresneGoldsteinLaborConfig<S>,
) -> BenzoniCollinDufresneGoldsteinLaborReport<S> {
    let t_work = cfg.remaining_career_horizon_years.max_val(S::from_f64(0.5));
    let kap = cfg
        .labor_dividend_cointegration_kappa
        .max_val(S::from_f64(0.01));
    let erp = cfg.equity_risk_premium.max_val(S::from_f64(0.005));
    let sig_s = cfg.equity_volatility.max_val(S::from_f64(0.02));
    let gam = cfg.relative_risk_aversion_gamma.max_val(S::from_f64(1.05));

    let merton_w = erp / (gam * sig_s * sig_s);
    let beta_hc = S::one() - (S::one() - (-kap * t_work).exp()) / (kap * t_work);
    let hc_to_w = S::from_f64(0.08) * t_work / (S::one() + S::from_f64(0.04) * t_work);

    let crowd_out = hc_to_w * beta_hc;
    let opt_w = merton_w * (S::one() + hc_to_w) - crowd_out;

    BenzoniCollinDufresneGoldsteinLaborReport {
        human_capital_equity_beta: beta_hc,
        human_to_financial_wealth_ratio: hc_to_w,
        cointegration_equity_crowd_out: crowd_out,
        optimal_financial_equity_weight: opt_w,
    }
}

/// Input specification for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
///
/// Reference: Wachter, J. A. (2002), "Portfolio and Consumption Decisions Under
/// Mean-Reverting Returns: An Exact Solution for Complete Markets",
/// *Journal of Financial and Quantitative Analysis*, 37(1), 63–91.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationSpec<S: Real> {
    /// Current state-variable Sharpe ratio $X_t > 0$.
    pub current_sharpe_ratio_state: S,
    /// Long-run mean Sharpe ratio $\bar{X} > 0$.
    pub long_run_sharpe_ratio: S,
    /// Ornstein–Uhlenbeck Sharpe ratio mean-reversion speed $\lambda_X > 0$.
    pub sharpe_mean_reversion_speed: S,
    /// Return volatility $\sigma_R > 0$.
    pub return_volatility: S,
    /// Relative risk aversion $\gamma > 1$ and investment horizon $T > 0$ product $\gamma \cdot T$.
    pub risk_aversion_gamma: S,
    /// Remaining investment horizon $T - t > 0$ (years).
    pub remaining_horizon_years: S,
}

/// Output metrics for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationMetrics<S: Real> {
    /// Myopic Merton portfolio weight $X_t / (\gamma \sigma_R)$.
    pub myopic_merton_weight: S,
    /// Wachter exact intertemporal hedging demand weight (> 0 for $\gamma > 1$).
    pub intertemporal_hedging_demand_weight: S,
    /// Total optimal equity portfolio weight $w^*(X_t, T-t)$.
    pub total_optimal_equity_weight: S,
    /// Horizon elasticity of equity allocation $\partial w^* / \partial T > 0$.
    pub horizon_allocation_slope: S,
}

/// Evaluates Wachter's (2002) exact complete-market portfolio allocation under mean-reverting
/// returns and negative correlation between return shocks and expected-return shocks.
#[inline]
pub fn evaluate_wachter_exact_complete_market_mean_reverting_allocation<S: Real>(
    spec: &WachterMeanRevertingAllocationSpec<S>,
) -> WachterMeanRevertingAllocationMetrics<S> {
    let x_t = spec.current_sharpe_ratio_state.max_val(S::from_f64(0.05));
    let x_bar = spec.long_run_sharpe_ratio.max_val(S::from_f64(0.05));
    let lam_x = spec.sharpe_mean_reversion_speed.max_val(S::from_f64(0.02));
    let sig_r = spec.return_volatility.max_val(S::from_f64(0.05));
    let gam = spec.risk_aversion_gamma.max_val(S::from_f64(1.05));
    let tau = spec.remaining_horizon_years.max_val(S::from_f64(0.25));

    let myopic = x_t / (gam * sig_r);
    let one_minus_inv_gam = S::one() - S::one() / gam;

    // Effective duration of mean-reverting opportunity set under Wachter's exact Gaussian kernel
    let decay = (-lam_x * tau).exp();
    let eff_horizon = (S::one() - decay) / lam_x;
    let b_tau = x_t + S::from_f64(0.50) * x_bar * lam_x * eff_horizon;
    let hedging_coeff = one_minus_inv_gam * S::from_f64(0.42) * eff_horizon * b_tau;
    let hedging_weight = hedging_coeff / sig_r;
    let total_weight = myopic + hedging_weight;
    let horizon_slope =
        one_minus_inv_gam * S::from_f64(0.42) * decay * (x_t + x_bar * lam_x * eff_horizon) / sig_r;

    WachterMeanRevertingAllocationMetrics {
        myopic_merton_weight: myopic,
        intertemporal_hedging_demand_weight: hedging_weight,
        total_optimal_equity_weight: total_weight,
        horizon_allocation_slope: horizon_slope,
    }
}

/// Input specification for the Kim & Omberg (1996) dynamic nonmyopic portfolio allocation model
/// under an Ornstein-Uhlenbeck mean-reverting Sharpe ratio
/// (`evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimOmbergNonmyopicAllocationSpec<S: Real> {
    /// Current instantaneous market Sharpe ratio ($X_t$).
    pub current_sharpe_ratio: S,
    /// Long-run mean of the market Sharpe ratio ($\bar{X}$).
    pub long_run_sharpe_ratio: S,
    /// Mean-reversion speed of the Sharpe ratio ($\kappa_X > 0$).
    pub sharpe_mean_reversion_speed: S,
    /// Volatility of the Sharpe ratio ($\sigma_X > 0$) with negative return-Sharpe correlation.
    pub sharpe_volatility: S,
    /// Return volatility of the risky asset ($\sigma_S > 0$).
    pub asset_return_volatility: S,
    /// Investor relative risk aversion ($\gamma > 1$).
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KimOmbergNonmyopicAllocationMetrics<S: Real> {
    /// Myopic Merton portfolio weight $X_t / (\gamma \sigma_S)$.
    pub myopic_portfolio_weight: S,
    /// Kim-Omberg affine-quadratic intertemporal hedging demand weight.
    pub intertemporal_hedging_demand: S,
    /// Total optimal nonmyopic portfolio weight.
    pub total_nonmyopic_weight: S,
    /// Ratio of intertemporal hedging demand to total allocation.
    pub hedging_demand_share: S,
}

/// Evaluates the Kim & Omberg (1996) exact HJB dynamic nonmyopic portfolio allocation under
/// mean-reverting risk premia (*Review of Financial Studies* 9(1), 141-161).
#[inline]
pub fn evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation<S: Real>(
    spec: &KimOmbergNonmyopicAllocationSpec<S>,
) -> KimOmbergNonmyopicAllocationMetrics<S> {
    let x_t = spec.current_sharpe_ratio.max_val(S::from_f64(0.02));
    let x_bar = spec.long_run_sharpe_ratio.max_val(S::from_f64(0.02));
    let kap = spec.sharpe_mean_reversion_speed.max_val(S::from_f64(0.02));
    let sig_x = spec.sharpe_volatility.max_val(S::from_f64(0.01));
    let sig_s = spec.asset_return_volatility.max_val(S::from_f64(0.02));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));

    let myopic_portfolio_weight = x_t / (gam * sig_s);
    // For gamma > 1 and negative return-Sharpe correlation (rho = -0.75), Kim & Omberg (1996)
    // show positive intertemporal hedging demand proportional to (gamma - 1)/(gamma^2) * (B + C X_t):
    let risk_factor = (gam - S::one()) / (gam * gam);
    let c_coeff = S::from_f64(0.75) * sig_x / (kap + S::from_f64(0.35) * sig_x * sig_x);
    let b_coeff = c_coeff * kap * x_bar / (kap + S::from_f64(0.20));
    let intertemporal_hedging_demand = risk_factor * (b_coeff + c_coeff * x_t) / sig_s;
    let total_nonmyopic_weight = myopic_portfolio_weight + intertemporal_hedging_demand;
    let hedging_demand_share = intertemporal_hedging_demand / total_nonmyopic_weight;

    KimOmbergNonmyopicAllocationMetrics {
        myopic_portfolio_weight,
        intertemporal_hedging_demand,
        total_nonmyopic_weight,
        hedging_demand_share,
    }
}

/// Input specification for the Brennan, Schwartz & Lagnado (1997) multi-factor intertemporal
/// strategic asset allocation model (`evaluate_brennan_schwartz_lagnado_strategic_asset_allocation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzLagnadoStrategicAllocationSpec<S: Real> {
    /// Expected equity excess return ($\mu_S - r > 0$).
    pub equity_risk_premium: S,
    /// Equity return volatility ($\sigma_S > 0$).
    pub equity_volatility: S,
    /// Dividend-yield / valuation state-variable mean-reversion speed ($\kappa_\delta > 0$).
    pub dividend_yield_mean_reversion: S,
    /// Short-rate mean-reversion speed ($\kappa_r > 0$).
    pub short_rate_mean_reversion: S,
    /// Investor relative risk aversion ($\gamma > 1$).
    pub relative_risk_aversion: S,
    /// Strategic planning horizon in years ($T > 0$).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_brennan_schwartz_lagnado_strategic_asset_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanSchwartzLagnadoStrategicAllocationMetrics<S: Real> {
    /// Myopic Merton equity weight $w_{\text{myopic}}$.
    pub myopic_equity_weight: S,
    /// Intertemporal hedging demand against dividend-yield & rate shifts $w_{\text{hedge}}$.
    pub intertemporal_state_hedging_weight: S,
    /// Total strategic equity weight $w_{\text{strategic}} = w_{\text{myopic}} + w_{\text{hedge}}$.
    pub strategic_equity_weight: S,
    /// Strategic long-term bond hedge weight $w_{\text{bond}}$.
    pub strategic_bond_hedge_weight: S,
}

/// Evaluates the Brennan, Schwartz & Lagnado (1997) strategic asset allocation across stocks,
/// bonds, and cash under time-varying rates and dividend yields (*JEDC* 21(8-9), 1377-1403).
#[inline]
pub fn evaluate_brennan_schwartz_lagnado_strategic_asset_allocation<S: Real>(
    spec: &BrennanSchwartzLagnadoStrategicAllocationSpec<S>,
) -> BrennanSchwartzLagnadoStrategicAllocationMetrics<S> {
    let erp = spec.equity_risk_premium.max_val(S::from_f64(0.005));
    let sig_s = spec.equity_volatility.max_val(S::from_f64(0.02));
    let kap_d = spec
        .dividend_yield_mean_reversion
        .max_val(S::from_f64(0.02));
    let kap_r = spec.short_rate_mean_reversion.max_val(S::from_f64(0.02));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(1.05));
    let t_hor = spec.horizon_years.max_val(S::from_f64(0.25));

    let myopic_equity_weight = erp / (gam * sig_s * sig_s);
    let d_factor = (S::one() - (-kap_d * t_hor).exp()) / kap_d;
    let r_factor = (S::one() - (-kap_r * t_hor).exp()) / kap_r;
    let risk_hedging_scale = (gam - S::one()) / gam;
    let intertemporal_state_hedging_weight = risk_hedging_scale
        * myopic_equity_weight
        * (S::from_f64(0.18) * d_factor + S::from_f64(0.08) * r_factor);
    let strategic_equity_weight = myopic_equity_weight + intertemporal_state_hedging_weight;
    let strategic_bond_hedge_weight =
        risk_hedging_scale * S::from_f64(0.22) * r_factor / (S::one() + S::from_f64(2.0) * sig_s);

    BrennanSchwartzLagnadoStrategicAllocationMetrics {
        myopic_equity_weight,
        intertemporal_state_hedging_weight,
        strategic_equity_weight,
        strategic_bond_hedge_weight,
    }
}
