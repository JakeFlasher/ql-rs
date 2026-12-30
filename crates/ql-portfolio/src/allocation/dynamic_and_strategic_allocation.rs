//! Dynamic trading with transaction costs, strategic asset allocation, and lifecycle labor-risk choice.

use super::markowitz_and_risk_budgeting::{AllocationError, checked_correlation, reduce_augmented};
use crate::execution::positive_or;
use ql_ad::{Real, TapeScope};

#[derive(Clone, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimPortfolioSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub current_weights: Vec<T>,
    pub slow_alpha_vector: Vec<T>,
    pub fast_alpha_vector: Vec<T>,
    /// One-period decay, with zero denoting a constant and 0 < φ < 2 a stationary signal.
    pub slow_mean_reversion_phi: T,
    /// One-period decay of the fast signal under the same convention.
    pub fast_mean_reversion_phi: T,
    pub risk_aversion_gamma: T,
    /// Nonnegative multiplier of return covariance in the quadratic trading cost.
    pub transaction_cost_kappa: T,
    /// Simple interest rate with one-period discount factor 1/(1+r).
    pub discount_rate_r: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimPortfolioReport<T: Real = f64> {
    /// Fraction of the distance traded toward the aim (a/λ in the paper).
    pub optimal_trading_rate_a: T,
    pub slow_alpha_aim_attenuation: T,
    pub fast_alpha_aim_attenuation: T,
    pub markowitz_target_weights: Vec<T>,
    pub aim_portfolio_weights: Vec<T>,
    pub next_period_optimal_weights: Vec<T>,
    /// Markowitz turnover minus executed turnover. Offsetting signals can make it negative.
    pub turnover_l1_saved_vs_markowitz: T,
    pub quadratic_transaction_cost: T,
}

// Gârleanu & Pedersen (2013), Assumption 1 and Eqs. (9), (14). With 1−ρ = 1/(1+r),
// k u² + (γ + k r) u = γ. Return the fraction u and k u/γ for the aim.
pub(crate) fn aim_trading_rate<T: Real>(gamma: T, k: T, r: T) -> (T, T) {
    // When γ/k underflows, its square root can still determine both
    // the trading rate and the signal attenuation at low discount rates.
    if k.val() > gamma.val() && !(gamma.val() / k.val()).is_normal() {
        let root = gamma.sqrt() / k.sqrt();
        let b = (gamma / k + r) * 0.5;
        let denom = b + ql_math::scaled_math::hypot(b, root);
        return (root * (root / denom), T::one() / denom);
    }
    // Normalize by the larger coefficient, then rationalize the positive root.
    let (g, cost) = if k.val() > gamma.val() {
        (gamma / k, T::one())
    } else {
        (T::one(), k / gamma)
    };
    let b = (g + cost * r) * 0.5;
    let denom = if b.val() > 1e150 {
        b * 2.
    } else {
        b + (b * b + g * cost).sqrt()
    };
    (g / denom, cost / denom)
}

pub fn solve_garleanu_pedersen_dynamic_aim_portfolio<T: Real>(
    s: &GarleanuPedersenDynamicAimPortfolioSpec<T>,
) -> GarleanuPedersenDynamicAimPortfolioReport<T> {
    TapeScope::rollback_on_err(|| dynamic_aim(s)).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        let invalid = vec![nan; s.current_weights.len()];
        GarleanuPedersenDynamicAimPortfolioReport {
            optimal_trading_rate_a: nan,
            slow_alpha_aim_attenuation: nan,
            fast_alpha_aim_attenuation: nan,
            markowitz_target_weights: invalid.clone(),
            aim_portfolio_weights: invalid.clone(),
            next_period_optimal_weights: invalid,
            turnover_l1_saved_vs_markowitz: nan,
            quadratic_transaction_cost: nan,
        }
    })
}

fn dynamic_aim<T: Real>(
    s: &GarleanuPedersenDynamicAimPortfolioSpec<T>,
) -> Result<GarleanuPedersenDynamicAimPortfolioReport<T>, AllocationError> {
    let n = s.current_weights.len();
    let g = s.risk_aversion_gamma;
    let k = s.transaction_cost_kappa;
    let r = s.discount_rate_r;
    if s.covariance.len() != n
        || s.slow_alpha_vector.len() != n
        || s.fast_alpha_vector.len() != n
        || g.val() <= 0.
        || k.val() < 0.
        || r.val() < 0.
        || !(0.0..2.0).contains(&s.slow_mean_reversion_phi.val())
        || !(0.0..2.0).contains(&s.fast_mean_reversion_phi.val())
        || s.current_weights
            .iter()
            .chain(&s.slow_alpha_vector)
            .chain(&s.fast_alpha_vector)
            .chain([
                &g,
                &k,
                &r,
                &s.slow_mean_reversion_phi,
                &s.fast_mean_reversion_phi,
            ])
            .any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let (mut system, factors) = checked_correlation(&s.covariance)?;
    let (a, duration) = aim_trading_rate(g, k, r);
    let ps = T::one() / (T::one() + s.slow_mean_reversion_phi * duration);
    let pf = T::one() / (T::one() + s.fast_mean_reversion_phi * duration);

    // One elimination with two right-hand sides in volatility units.
    for (i, row) in system.iter_mut().enumerate() {
        let (slow, fast) = (s.slow_alpha_vector[i], s.fast_alpha_vector[i]);
        row.push((slow + fast) / factors.vol[i] / g);
        row.push((ps * slow + pf * fast) / factors.vol[i] / g);
    }
    reduce_augmented(&mut system, 16. * f64::EPSILON * n as f64)?;
    let mut mw = Vec::with_capacity(n);
    let mut aim = Vec::with_capacity(n);
    let mut next = Vec::with_capacity(n);
    let mut trades = Vec::with_capacity(n);
    let mut markowitz_turnover = T::zero();
    let mut actual_turnover = T::zero();
    let scale = k.val().sqrt().max(1.);
    for (i, row) in system.iter().enumerate() {
        let w = row[n] / factors.vol[i];
        let target = row[n + 1] / factors.vol[i];
        let current = s.current_weights[i];
        let dx = a * (target - current);
        mw.push(w);
        aim.push(target);
        next.push((T::one() - a) * current + a * target);
        markowitz_turnover += (w - current).abs();
        actual_turnover += dx.abs();
        // Keep sub-ulp trades live in costs, even if next rounds to current.
        trades.push(dx * scale);
    }
    let (variance, _) =
        ql_math::covariance_variance_and_marginals(&s.covariance, &factors.loadings, &trades)
            .map_err(|_| AllocationError::SingularCovariance)?;
    let saved = markowitz_turnover - actual_turnover;
    let tc = (k / scale / scale) * variance * 0.5;
    if mw
        .iter()
        .chain(&aim)
        .chain(&next)
        .chain([&a, &ps, &pf, &saved, &tc])
        .any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(GarleanuPedersenDynamicAimPortfolioReport {
        optimal_trading_rate_a: a,
        slow_alpha_aim_attenuation: ps,
        fast_alpha_aim_attenuation: pf,
        markowitz_target_weights: mw,
        aim_portfolio_weights: aim,
        next_period_optimal_weights: next,
        turnover_l1_saved_vs_markowitz: saved,
        quadratic_transaction_cost: tc,
    })
}

/// Inputs to the local diffusion approximation of the stochastic-horizon
/// problem of Liu & Loewenstein (2002, *Review of Financial Studies* 15, 805–835).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiuLoewensteinTransactionCostNoTradeSpec<T: Real> {
    /// Expected risky equity excess return $\mu - r$ (e.g., `0.068`).
    pub equity_excess_return: T,
    /// Risky asset return volatility $\sigma$ (e.g., `0.18`).
    pub return_volatility: T,
    /// Relative risk aversion coefficient $\gamma > 0$ (e.g., `3.5`).
    pub risk_aversion_gamma: T,
    /// Full round-trip proportional spread k ≥ 0. Each trade pays k/2.
    pub proportional_transaction_cost: T,
    /// Mean time T > 0 to independent exponential exit, in years.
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
    /// Twice the half-width, also when the two boundaries round to the same weight.
    pub no_trade_zone_width: T,
}

// Invert z − tanh(z) = y on z > 0. Since atanh(t) − t ≥ t³/3,
// the starting point is an upper bound and the convex Newton step decreases.
fn no_trade_root<T: Real>(y: T) -> T {
    let mut z = y.val() + (3. * y.val()).cbrt().min(1.);
    for _ in 0..10 {
        let t = z.tanh();
        let difference = if t < 0.2 {
            // Sum atanh(t) − t without cancelling two nearly equal terms.
            let series = (1..=12)
                .rev()
                .fold(0., |p, j| 1. / (2 * j + 1) as f64 + t * t * p);
            t * t * t * series
        } else {
            z - t
        };
        let step = (difference - y.val()) / (t * t);
        z -= step;
        if step.abs() <= 4. * f64::EPSILON * z {
            break;
        }
    }
    // Lift only the converged root, using dz/dy = 1/tanh²(z).
    if T::has_nested_derivatives() {
        let mut x = T::from_f64(z);
        for _ in 0..3 {
            let t = x.tanh();
            let residual = x - t - y;
            x -= (residual - residual.val()) / (t * t);
        }
        return x;
    }
    let t = z.tanh();
    let dz = (y - y.val()) / (t * t);
    dz + z - dz * dz * ((1. - t * t) / t)
}

fn no_trade_half_width<T: Real>(pi: T, sigma: T, gamma: T, k: T, horizon: T) -> T {
    if k.val() == 0. {
        return T::zero();
    }
    let delta = k / gamma / sigma / sigma / horizon * 0.5;
    let exposure = (pi * (T::one() - pi)).abs();
    if exposure.val() == 0. {
        return delta;
    }
    let h = sigma * exposure * horizon.sqrt() * std::f64::consts::FRAC_1_SQRT_2;
    if delta.val() >= 20. * h.val() {
        return delta + h;
    }
    if delta.val() < 1e-5 * h.val() {
        // Revert z − tanh(z) at zero. Form the cube-root limit separately
        // since delta/h can underflow at long horizons.
        let limit =
            k.powf(1. / 3.) * (T::from_f64(0.75) / gamma).powf(1. / 3.) * exposure.powf(2. / 3.);
        let u = limit / h;
        let x = u * u;
        let p = x * (-16. / 202125.) + 2. / 1575.;
        return limit * (T::one() + x * (x * (x * p + 3. / 175.) + 2. / 15.));
    }
    h * no_trade_root(delta / h)
}

/// Symmetric no-trade band about the frictionless Merton weight π, with no
/// forced liquidation at exit. Freeze weight variance at D = σ²π²(1−π)²
/// and use a quadratic opportunity loss. Smooth pasting gives the half-width
/// b − h tanh(b/h) = k/(2γσ²T), where h = √(DT/2).
pub fn evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation<T: Real>(
    spec: &LiuLoewensteinTransactionCostNoTradeSpec<T>,
) -> LiuLoewensteinTransactionCostNoTradeAnalytics<T> {
    let sigma = positive_or(spec.return_volatility, 0.04);
    let gamma = positive_or(spec.risk_aversion_gamma, 0.5);
    let pi = spec.equity_excess_return / (gamma * sigma * sigma);
    let b = no_trade_half_width(
        pi,
        sigma,
        gamma,
        spec.proportional_transaction_cost.max_val(T::zero()),
        positive_or(spec.expected_horizon_years, 0.25),
    );
    LiuLoewensteinTransactionCostNoTradeAnalytics {
        frictionless_merton_weight: pi,
        lower_no_trade_buy_boundary: pi - b,
        upper_no_trade_sell_boundary: pi + b,
        no_trade_zone_width: b * 2.,
    }
}

fn observed<T: Real>(value: T, valid: bool) -> T {
    if valid && value.all_lanes_finite() {
        value
    } else {
        T::from_f64(f64::NAN)
    }
}

fn positive<T: Real>(value: T) -> T {
    observed(value, value.val() > 0.)
}

fn unit_interval<T: Real>(value: T) -> T {
    observed(value, (0.0..=1.0).contains(&value.val()))
}

fn risk_curvature<T: Real>(gamma: T, volatility: T) -> T {
    positive(gamma) * positive(volatility) * volatility
}

// Maximize q x − a x²/2 − κ |x| over the trade x from the unconditional
// target. The remaining marginal signal equals the cost of the last unit
// traded, or the full signal when sitting inside the band.
fn predictable_rebalance<T: Real>(
    baseline: T,
    signal: T,
    curvature: T,
    cost: T,
) -> (BalduzziLynchTransactionAllocationMetrics<T>, T) {
    let cost = observed(cost, cost.val() >= 0.);
    let (active, paid) = if !signal.all_lanes_finite() || !cost.all_lanes_finite() {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    } else if signal.val() > cost.val() {
        (signal - cost, cost)
    } else if signal.val() < -cost.val() {
        (signal + cost, cost)
    } else if cost.val() == 0. {
        (signal, T::zero())
    } else {
        (T::zero(), signal.abs())
    };
    let regret = (cost - paid * 0.5) * (paid / curvature) * 10_000.;
    let metrics = BalduzziLynchTransactionAllocationMetrics {
        frictionless_target_weight: (baseline + signal) / curvature,
        no_trade_band_half_width: cost / curvature,
        transaction_adjusted_weight: (baseline + active) / curvature,
        predictability_utility_gain_bps: active * (active / curvature) * 5_000.,
    };
    (metrics, regret)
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
    /// Nonnegative one-way cost κ per unit of risky weight traded.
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
    /// One-year net gain over keeping the unconditional target, in bps of wealth.
    pub ignoring_predictability_utility_cost_bps: T,
    /// One-year regret from moving to the frictionless target and paying the spread, in bps.
    pub ignoring_transaction_costs_utility_loss_bps: T,
    /// Full width 2κ/(γσ²). The state changes the center only under constant volatility.
    pub state_dependent_no_trade_width: T,
    /// 4-state predictor allocation profile.
    pub state_profile: [BalduzziLynchPredictorStatePoint<T>; 4],
}

/// One-year quadratic specialization of Balduzzi & Lynch (1999), Eqs. (3)–(4).
/// Take the inherited weight to be μ₀/(γσ²). With q = βd and a = γσ², a trade
/// x earns qx − ax²/2 − κ|x| over holding still. Trade to the nearer boundary
/// of the conditional target ± κ/a when outside the band. The two welfare
/// differences in bps are 5000 (|q| − κ)₊²/a and 5000 h(2κ − h)/a,
/// where h = min(|q|, κ).
/// A multi-period policy would need the inherited portfolio and state dynamics.
#[inline]
pub fn evaluate_balduzzi_lynch_predictability_transaction_cost_allocation<T: Real>(
    cfg: &BalduzziLynchPredictabilityTransactionCostAllocationConfig<T>,
) -> BalduzziLynchPredictabilityTransactionCostAllocationReport<T> {
    let baseline = cfg.unconditional_excess_return;
    let beta = cfg.predictor_return_loading;
    let curvature = risk_curvature(cfg.relative_risk_aversion, cfg.return_volatility);
    let (policy, regret) = predictable_rebalance(
        baseline,
        beta * cfg.dividend_yield_predictor_state,
        curvature,
        cfg.proportional_transaction_cost,
    );
    let width = policy.no_trade_band_half_width * 2.;
    let state_profile = [-1., -0.3, 0.3, 1.].map(|state| {
        let d = T::from_f64(state);
        BalduzziLynchPredictorStatePoint {
            predictor_value: d,
            target_center_weight: (baseline + beta * d) / curvature,
            no_trade_band_width: width,
        }
    });
    BalduzziLynchPredictabilityTransactionCostAllocationReport {
        conditional_target_risky_weight: policy.frictionless_target_weight,
        ignoring_predictability_utility_cost_bps: policy.predictability_utility_gain_bps,
        ignoring_transaction_costs_utility_loss_bps: regret,
        state_dependent_no_trade_width: width,
        state_profile,
    }
}

/// One-year predictable-return allocation with a one-way trading cost.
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
    /// Nonnegative one-way cost κ per unit of risky weight traded.
    pub proportional_transaction_cost: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical outputs from [`evaluate_balduzzi_lynch_transaction_cost_predictability_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalduzziLynchTransactionAllocationMetrics<S> {
    /// Frictionless conditional target equity weight $w_t^* = (\mu_0 + \beta_z z_t) / (\gamma \sigma^2)$.
    pub frictionless_target_weight: S,
    /// Half-width κ/(γσ²) in risky portfolio weight.
    pub no_trade_band_half_width: S,
    /// Inherited unconditional weight projected onto the conditional no-trade band.
    pub transaction_adjusted_weight: S,
    /// Net certainty-equivalent utility gain from predictability (in bps p.a.).
    pub predictability_utility_gain_bps: S,
}

/// The same one-year objective and initial holding as
/// [`evaluate_balduzzi_lynch_predictability_transaction_cost_allocation`].
/// The target is (μ₀ + βz)/(γσ²) before trading costs.
#[inline]
pub fn evaluate_balduzzi_lynch_transaction_cost_predictability_allocation<S: Real>(
    spec: &BalduzziLynchTransactionAllocationSpec<S>,
) -> BalduzziLynchTransactionAllocationMetrics<S> {
    predictable_rebalance(
        spec.baseline_excess_return,
        spec.predictor_return_slope * spec.current_predictor_z,
        risk_curvature(spec.risk_aversion_gamma, spec.return_volatility),
        spec.proportional_transaction_cost,
    )
    .0
}

// ---------------------------------------------------------------------------
// Koijen, Rodriguez & Sbuelz (2009) — Momentum & Mean Reversion in Strategic Asset Allocation
// ---------------------------------------------------------------------------

// An isolated value at a limit does not identify a derivative across it.
fn terminal_hedge<T: Real>(gamma: T, horizon: T) -> T {
    observed(
        T::zero(),
        gamma.same_value_and_risk(&T::one()) || horizon.same_value_and_risk(&T::zero()),
    )
}

/// Specification for the Koijen, Rodríguez & Sbuelz (2009, *Management
/// Science* 55(7), 1199–1213) continuous-time CRRA strategic asset allocation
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
    /// Zero in the no-hedging limits described below. Otherwise unavailable (NaN).
    pub momentum_intertemporal_hedge_weight: S,
    /// Zero in the no-hedging limits described below. Otherwise unavailable (NaN).
    pub mean_reversion_intertemporal_hedge_weight: S,
    /// Myopic weight at zero horizon or log utility. Otherwise unavailable.
    pub total_strategic_equity_weight: S,
}

/// Koijen, Rodríguez & Sbuelz (2009), Proposition 1. The supplied signals
/// are annual premia, so their sum identifies the myopic weight. The hedge
/// needs predictor dynamics and their shock loadings on stock returns.
/// Both hedge components vanish at zero horizon or under log utility.
#[inline(always)]
pub fn evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation<S: Real>(
    spec: &KoijenRodriguezSbuelzAllocationSpec<S>,
) -> KoijenRodriguezSbuelzAllocationMetrics<S> {
    let gamma = spec.relative_risk_aversion;
    let horizon = spec.investment_horizon_years;
    let myopic = (spec.momentum_state_signal + spec.mean_reversion_valuation_signal)
        / risk_curvature(gamma, spec.equity_volatility);
    let hedge = terminal_hedge(gamma, horizon);
    KoijenRodriguezSbuelzAllocationMetrics {
        myopic_equity_weight: myopic,
        momentum_intertemporal_hedge_weight: hedge,
        mean_reversion_intertemporal_hedge_weight: hedge,
        total_strategic_equity_weight: myopic + hedge,
    }
}

/// Consumption and surplus inputs for additive internal habit formation,
/// following Detemple & Zapatero (1991, 1992).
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
    /// Merton weight when both initial habit and habit feedback are zero. Otherwise unavailable.
    pub total_optimal_equity_weight: S,
}

/// For instantaneous utility of C − z, local relative risk aversion in C is
/// γC/(C − z). The implied myopic weight scales the Merton weight by (C − z)/C.
/// A dynamic allocation against habit liabilities requires total wealth and
/// the present value of future obligations, which consumption alone cannot supply.
#[inline]
pub fn evaluate_detemple_zapatero_habit_formation_portfolio_hedging<S: Real>(
    spec: &DetempleZapateroHabitPortfolioSpec<S>,
) -> DetempleZapateroHabitPortfolioMetrics<S> {
    let c = positive(spec.current_consumption);
    let habit = spec.habit_stock_level;
    let surplus = observed((c - habit) / c, habit.val() >= 0. && habit.val() <= c.val());
    let local_rra = positive(spec.utility_curvature_gamma) / positive(surplus);
    let myopic = spec.market_sharpe_ratio / (local_rra * positive(spec.market_volatility));
    let no_habit = habit.same_value_and_risk(&S::zero())
        && spec
            .habit_consumption_sensitivity
            .same_value_and_risk(&S::zero());
    DetempleZapateroHabitPortfolioMetrics {
        surplus_consumption_ratio: surplus,
        effective_relative_risk_aversion: local_rra,
        myopic_habit_equity_weight: myopic,
        total_optimal_equity_weight: observed(myopic, no_habit),
    }
}

/// Input specification for the Campbell, Chan & Viceira (2003) multivariate VAR
/// strategic asset allocation and intertemporal hedging demand model (`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`).
///
/// Reference: Campbell, J. Y., Chan, Y. L., & Viceira, L. M. (2003), "A multivariate model of
/// strategic asset allocation," *Journal of Financial Economics* 67(1), 41–80.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicSpec<S: Real> {
    /// Annualized log excess mean already adjusted by half the return variance.
    pub expected_excess_return: S,
    /// Stock return volatility $\sigma_e > 0$ (annualized decimal, e.g., `0.165`).
    pub return_volatility: S,
    /// Relative risk aversion $\gamma > 1$ under Epstein–Zin / power utility (e.g., `5.0`).
    pub relative_risk_aversion: S,
    /// Negative of the return–discount-rate news correlation, dimensionless.
    pub discount_rate_mean_reversion_cov: S,
    /// Persistence of the dividend-price predictor $\phi_{\text{dp}} \in (0.1, 0.99)$ (e.g., `0.92`).
    pub predictor_persistence_phi: S,
}

/// Output metrics for [`evaluate_campbell_chan_viceira_multivariate_strategic_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellChanViceiraStrategicMetrics<S: Real> {
    /// Myopic Merton portfolio weight $\alpha_{\text{myopic}} = \frac{\mu_e + \frac{1}{2}\sigma_e^2}{\gamma \sigma_e^2}$.
    pub myopic_equity_weight: S,
    /// Zero at the specified limits. Otherwise unavailable without the VAR innovations.
    pub intertemporal_hedging_demand: S,
    /// Myopic plus hedging demand when both are identified.
    pub total_strategic_equity_weight: S,
    /// Hedge divided by identified nonzero total demand. Otherwise NaN.
    pub hedging_share_of_total_demand: S,
}

/// Campbell, Chan & Viceira (2003), Eqs. (22)–(23). In this scalar
/// specialization only persistent predictor shocks generate reinvestment
/// risk. Log utility, zero persistence or zero return–news correlation
/// eliminates this hedge. Away from those limits the correlation lacks a
/// news volatility and the VAR covariance matrix needed to size the hedge.
#[inline]
pub fn evaluate_campbell_chan_viceira_multivariate_strategic_allocation<S: Real>(
    spec: &CampbellChanViceiraStrategicSpec<S>,
) -> CampbellChanViceiraStrategicMetrics<S> {
    let gamma = spec.relative_risk_aversion;
    let myopic = spec.expected_excess_return / risk_curvature(gamma, spec.return_volatility);
    let hedge = observed(
        S::zero(),
        gamma.same_value_and_risk(&S::one())
            || spec
                .predictor_persistence_phi
                .same_value_and_risk(&S::zero())
            || spec
                .discount_rate_mean_reversion_cov
                .same_value_and_risk(&S::zero()),
    );
    let total = myopic + hedge;
    CampbellChanViceiraStrategicMetrics {
        myopic_equity_weight: myopic,
        intertemporal_hedging_demand: hedge,
        total_strategic_equity_weight: total,
        hedging_share_of_total_demand: observed(
            hedge,
            total.val() != 0. && total.all_lanes_finite(),
        ),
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
    /// Filtered probability of the global bear/contagion regime $\pi_{\text{bear}} \in [0, 1]$ (e.g., `0.25`).
    pub bear_regime_probability: S,
    /// Investor relative risk aversion $\gamma > 1$ (e.g., `5.0`).
    pub relative_risk_aversion: S,
}

/// Output metrics for [`evaluate_ang_bekaert_international_regime_switching_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngBekaertInternationalRegimeMetrics<S: Real> {
    /// Correlation of one-year returns after mixing both conditional moments.
    pub effective_regime_correlation: S,
    /// Weight in each of two symmetric risky assets. The balance is held in cash.
    pub regime_switching_international_weight: S,
    /// Naive single-regime weight minus regime-switching weight.
    pub asymmetric_correlation_weight_reduction: S,
    /// Annualized certainty-equivalent economic cost (in basis points) of ignoring bear-regime correlation spikes.
    pub ignoring_regime_shift_cost_bps: S,
}

/// One-year mean-variance scenario inspired by Ang & Bekaert (2002).
/// Two symmetric stocks have volatility 16% in normal times and 28% in
/// the bear regime, whose mean excess return is 35% of the normal mean.
/// Between-regime mean dispersion enters both variance V and covariance C.
/// The objective for equal weights w is 2μw − γ(V + C)w². Its welfare
/// difference includes both positions and is quoted in bps of wealth.
#[inline]
pub fn evaluate_ang_bekaert_international_regime_switching_allocation<S: Real>(
    spec: &AngBekaertInternationalRegimeSpec<S>,
) -> AngBekaertInternationalRegimeMetrics<S> {
    const NORMAL_VARIANCE: f64 = 0.16 * 0.16;
    const BEAR_VARIANCE: f64 = 0.28 * 0.28;
    const BEAR_PREMIUM_RATIO: f64 = 0.35;
    let p = unit_interval(spec.bear_regime_probability);
    let q = S::one() - p;
    let normal = spec.normal_regime_excess_return;
    let bear = normal * BEAR_PREMIUM_RATIO;
    let rho_n = spec.normal_regime_correlation;
    let rho_b = spec.bear_regime_correlation;
    let rho_n = observed(rho_n, rho_n.val().abs() <= 1.);
    let rho_b = observed(rho_b, rho_b.val().abs() <= 1.);
    let gamma = positive(spec.relative_risk_aversion);
    let dispersion = q * p * (normal - bear) * (normal - bear);
    let variance = q * NORMAL_VARIANCE + p * BEAR_VARIANCE + dispersion;
    let covariance = q * NORMAL_VARIANCE * rho_n + p * BEAR_VARIANCE * rho_b + dispersion;
    let d_n = (S::one() + rho_n) * NORMAL_VARIANCE;
    let d_b = (S::one() + rho_b) * BEAR_VARIANCE;
    let d = positive(q * d_n + p * d_b + dispersion * 2.);
    let curvature = gamma * d;
    let weight = (q * normal + p * bear) / curvature;
    // Expand w_normal − w to retain a rare regime below one ulp of w.
    let naive = normal / (gamma * positive(d_n));
    let reduction = naive * ((p * (d_b - d_n * BEAR_PREMIUM_RATIO) + dispersion * 2.) / d);
    AngBekaertInternationalRegimeMetrics {
        effective_regime_correlation: covariance / variance,
        regime_switching_international_weight: weight,
        asymmetric_correlation_weight_reduction: reduction,
        ignoring_regime_shift_cost_bps: curvature * reduction * reduction * 10_000.,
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
    /// Fixed-labor equity share multiplied by the supplied flexibility scenario.
    pub optimal_bms_equity_share: S,
}

/// Bodie, Merton & Samuelson (1992), fixed labor with risk aversion 3.
/// Replicate target equity exposure on W + H, subtract βH already held in
/// human capital, then divide by W. The reported flexibility scenario
/// multiplies that liquid share by 1 + φH/(W + H). Solving endogenous labor
/// supply would also require preferences over leisure and a wage process.
#[inline]
pub fn evaluate_bodie_merton_samuelson_labor_flexibility_allocation<S: Real>(
    spec: &BodieMertonSamuelsonLaborSpec<S>,
) -> BodieMertonSamuelsonLaborMetrics<S> {
    let w = positive_or(spec.financial_wealth, 0.05);
    let h = spec.human_capital_pv.max_val(S::zero());
    let erp = spec.equity_risk_premium;
    let sig = positive_or(spec.equity_volatility, 1e-3);
    let beta_h = spec.human_capital_equity_beta;
    let phi_l = spec.labor_flexibility_elasticity.max_val(S::from_f64(0.0));

    let gamma = S::from_f64(3.0);
    let merton_w = erp / (gamma * sig * sig);
    let fixed_labor_w = merton_w + ql_math::scaled_math::mul_ratio(merton_w - beta_h, h, w);
    let human_share = if h.val() > w.val() {
        S::one() / (S::one() + w / h)
    } else {
        (h / w) / (S::one() + h / w)
    };
    let flex_amp = S::one() + phi_l * human_share;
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
    /// Signed annual excess drift μ (decimal).
    pub risky_excess_return: S,
    /// Risky asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.19`).
    pub risky_volatility: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `2.20`).
    pub risk_aversion_gamma: S,
    /// Finite upper bound on the risky weight. There is no lower bound.
    pub upper_weight_constraint_cap: S,
}

/// Output metrics for [`evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvitanicKaratzasConstrainedPortfolioMetrics<S: Real> {
    /// Unconstrained Merton risky portfolio weight $\pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2}$.
    pub unconstrained_merton_weight: S,
    /// Optimal dual shadow drift adjustment $\nu^* \le 0$ in the Cvitanić–Karatzas auxiliary market.
    pub dual_auxiliary_drift_adjustment: S,
    /// Constrained weight min(μ/(γσ²), cap).
    pub constrained_optimal_weight: S,
    /// Annual loss in certainty-equivalent growth in basis points.
    pub constraint_welfare_loss_bps: S,
}

/// Cvitanić & Karatzas (1992), one risky asset with constant coefficients.
/// The annual objective μw − γσ²w²/2 has unconstrained maximizer w₀.
/// A binding cap gives shadow drift γσ²(cap − w₀) and loss
/// 5000 γσ²(w₀ − cap)² bps. At equality the unconstrained branch is used.
#[inline]
pub fn evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio<S: Real>(
    spec: &CvitanicKaratzasConstrainedPortfolioSpec<S>,
) -> CvitanicKaratzasConstrainedPortfolioMetrics<S> {
    let curvature = risk_curvature(spec.risk_aversion_gamma, spec.risky_volatility);
    let weight = spec.risky_excess_return / curvature;
    let cap = spec.upper_weight_constraint_cap;
    let (optimal, shadow, loss) = if !weight.all_lanes_finite() || !cap.all_lanes_finite() {
        let nan = S::from_f64(f64::NAN);
        (nan, nan, nan)
    } else if weight.val() > cap.val() {
        let gap = weight - cap;
        let price = curvature * gap;
        (cap, -price, price * gap * 5_000.)
    } else {
        (weight, S::zero(), S::zero())
    };
    CvitanicKaratzasConstrainedPortfolioMetrics {
        unconstrained_merton_weight: weight,
        dual_auxiliary_drift_adjustment: shadow,
        constrained_optimal_weight: optimal,
        constraint_welfare_loss_bps: loss,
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
    /// Merton target as a share of total wealth under the fixed risk aversion of 3.5.
    pub frictionless_merton_equity_weight: S,
    /// Signed income beta times income wealth divided by liquid wealth.
    pub correlation_hedging_crowd_out: S,
    /// Zero absent residual risk. Otherwise unavailable without preferences over background risk.
    pub background_variance_temperance_crowd_out: S,
    /// Liquid equity share in the fully spanned case. Otherwise unavailable.
    pub optimal_heaton_lucas_equity_weight: S,
}

/// Heaton & Lucas (2000) background exposure with a fixed Merton benchmark
/// (γ = 3.5). For income wealth share θ the market beta embedded in income
/// is β = ρσᵧ/σₑ. The liquid account hedges θβ/(1 − θ). If the income is
/// fully spanned, total exposure (1 − θ)w + θβ equals the Merton target.
/// With unspanned risk these moments cannot price the temperance effect.
#[inline]
pub fn evaluate_heaton_lucas_background_income_risk_portfolio_choice<S: Real>(
    cfg: &HeatonLucasBackgroundRiskConfig<S>,
) -> HeatonLucasBackgroundRiskReport<S> {
    let sigma = positive(cfg.equity_volatility);
    let income = cfg.background_income_volatility;
    let income = observed(income, income.val() >= 0.);
    let rho = cfg.income_equity_correlation;
    let rho = observed(rho, rho.val().abs() <= 1.);
    let theta = unit_interval(cfg.background_income_wealth_share);
    let financial = positive(S::one() - theta);
    let merton = cfg.equity_excess_return / (sigma * 3.5 * sigma);
    let exposure = theta * rho * income / sigma;
    let spanned = theta.same_value_and_risk(&S::zero())
        || income.same_value_and_risk(&S::zero())
        || rho.same_value_and_risk(&S::one())
        || rho.same_value_and_risk(&-S::one());
    HeatonLucasBackgroundRiskReport {
        frictionless_merton_equity_weight: merton,
        correlation_hedging_crowd_out: exposure / financial,
        background_variance_temperance_crowd_out: observed(S::zero(), spanned),
        optimal_heaton_lucas_equity_weight: observed((merton - exposure) / financial, spanned),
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
    /// Reciprocal of the expected consumption elasticity, known at certain retirement.
    pub human_capital_wealth_multiplier: S,
    /// Zero for certain retirement or no wage covariance. Otherwise unavailable.
    pub labor_correlation_hedging_adjustment: S,
    /// Identified at certain retirement or when wage beta equals the retired risky share.
    pub employed_investor_optimal_equity_weight: S,
}

/// Viceira (2001), working paper Eqs. (15) and (19), with risk aversion 4.
/// For retirement probability p and employed consumption elasticity b,
/// let B = p + (1 − p)b.
/// The employed weight is αᵣ/B − (1 − B)ρσᵧ/(Bσₛ). The inputs do not identify
/// b. At certain retirement B = 1. When wage beta equals αᵣ, B cancels.
/// A derivative across either limit requires the missing elasticity.
#[inline]
pub fn evaluate_viceira_labor_income_retirement_portfolio_choice<S: Real>(
    cfg: &ViceiraLaborIncomeRetirementConfig<S>,
) -> ViceiraLaborIncomeRetirementReport<S> {
    let sigma = positive(cfg.equity_volatility);
    let retired = cfg.equity_risk_premium / (sigma * 4. * sigma);
    let p = unit_interval(cfg.retirement_hazard_probability);
    let certain = p.same_value_and_risk(&S::one());
    let rho = cfg.labor_stock_correlation;
    let income = cfg.labor_income_shock_volatility;
    let beta = observed(
        rho * income / sigma,
        rho.val().abs() <= 1. && income.val() >= 0.,
    );
    let no_covariance = beta.same_value_and_risk(&S::zero());
    let matched = p.all_lanes_finite() && beta.same_value_and_risk(&retired);
    ViceiraLaborIncomeRetirementReport {
        retired_investor_equity_weight: retired,
        human_capital_wealth_multiplier: observed(S::one(), certain),
        labor_correlation_hedging_adjustment: observed(S::zero(), certain || no_covariance),
        employed_investor_optimal_equity_weight: observed(retired, certain || matched),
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
    /// Mean beta of equally weighted wage claims, zero at retirement.
    pub human_capital_equity_beta: S,
    /// Zero at retirement. Otherwise unavailable without wage and financial wealth levels.
    pub human_to_financial_wealth_ratio: S,
    /// Zero if the wage beta vanishes. Otherwise the wealth ratio is required.
    pub cointegration_equity_crowd_out: S,
    /// Merton fraction at retirement. Otherwise unavailable without relative wealth.
    pub optimal_financial_equity_weight: S,
}

/// Scalar cointegration scenario inspired by Benzoni, Collin-Dufresne &
/// Goldstein (2007). Assume each future wage claim of maturity s has stock
/// beta 1 − exp(−κs) and equal present-value weight over `[0,T]`. The average
/// beta is 1 − (1 − exp(−κT))/(κT). Working paper Eqs. (36) and (42) require labor
/// and wealth dynamics to recover the value of the claims and optimal holdings.
#[inline]
pub fn evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio<S: Real>(
    cfg: &BenzoniCollinDufresneGoldsteinLaborConfig<S>,
) -> BenzoniCollinDufresneGoldsteinLaborReport<S> {
    let t = cfg.remaining_career_horizon_years;
    let k = cfg.labor_dividend_cointegration_kappa;
    let retired = t.same_value_and_risk(&S::zero());
    let beta = if t.val() >= 0. && k.val() >= 0. && t.all_lanes_finite() && k.all_lanes_finite() {
        ql_math::ou_moments::mean_reverting_weights(k * t).1
    } else {
        S::from_f64(f64::NAN)
    };
    let merton = cfg.equity_risk_premium
        / risk_curvature(cfg.relative_risk_aversion_gamma, cfg.equity_volatility);
    BenzoniCollinDufresneGoldsteinLaborReport {
        human_capital_equity_beta: beta,
        human_to_financial_wealth_ratio: observed(S::zero(), retired),
        cointegration_equity_crowd_out: observed(S::zero(), beta.same_value_and_risk(&S::zero())),
        optimal_financial_equity_weight: observed(merton, retired),
    }
}

// CRRA terminal-wealth HJB in Sharpe units. For log value B X + C X²/2,
// C' = −d − 2m C + ν² C², B' = κμ C + (ν² C − m) B, with B(0)=C(0)=0.
// Liu & Muhle-Karbe (2013), §3.5–3.6. None selects the stationary solution.
fn sharpe_hedge<T: Real>(
    x: T,
    mean: T,
    kappa: T,
    eta: T,
    rho: f64,
    gamma: T,
    horizon: Option<T>,
) -> (T, T) {
    // With fixed log utility the hedge vanishes even if κ² underflows.
    // Keep the full Riccati solution when differentiating through γ = 1.
    if gamma.same_value_and_risk(&T::one()) {
        return (T::zero(), T::zero());
    }
    let d = (gamma - 1.) / gamma;
    let scale = kappa.val().max(eta.val());
    let k = kappa / scale;
    let v = eta / scale;
    let m = k + d * v * rho;
    let nu2 = v * v * (T::from_f64(1. - rho * rho) + T::from_f64(rho * rho) / gamma);
    let omega2 = m * m + d * nu2;
    let (c, ratio, dc, dratio) = if let Some(t) = horizon
        && omega2.val().sqrt() * scale * t.val() < 0.1
    {
        // At log utility and slow reversion, differentiating sqrt(ω²)
        // separately loses curvature. Both hyperbolic ratios are even in ω.
        let u = t * scale;
        let z = omega2 * u * u;
        let cosh = crate::execution::sinh_series(z, 0);
        let sinh = u * crate::execution::sinh_series(z, 1);
        let denom = cosh + m * sinh;
        let dratio = k * mean / (cosh + T::one());
        (-d * sinh / denom, dratio * sinh, -d / denom / denom, dratio)
    } else {
        let omega = omega2.sqrt();
        let plus = if m.val() < 0. {
            d * nu2 / (omega - m)
        } else {
            omega + m
        };
        let (z, p1, p2) = match horizon {
            Some(t) => {
                let u = -(omega * scale) * t;
                (u.exp(), -u.exp_m1(), -(u * 2.).exp_m1())
            }
            None => (T::zero(), T::one(), T::one()),
        };
        // Multiply the hyperbolic solution by exp(−ωt) to avoid overflow.
        let denom = omega * z * z * 2. + plus * p2;
        let c = -d * p2 / denom;
        let ratio = k * mean * (p1 / (T::one() + z)) / omega;
        let sensitivity = omega * z * 2. / denom;
        let dc = -d * sensitivity * sensitivity;
        let dratio = k * mean * z * 2. / ((T::one() + z) * (T::one() + z));
        (c, ratio, dc, dratio)
    };
    let hedge = v * rho * c * (x + ratio);
    let slope = eta * rho * (dc * (x + ratio) + c * dratio);
    (hedge, slope)
}

/// Input specification for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
///
/// Reference: Wachter, J. A. (2002), "Portfolio and Consumption Decisions Under
/// Mean-Reverting Returns: An Exact Solution for Complete Markets",
/// *Journal of Financial and Quantitative Analysis*, 37(1), 63–91.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationSpec<S: Real> {
    /// Current state-variable Sharpe ratio $X_t$.
    pub current_sharpe_ratio_state: S,
    /// Long-run mean Sharpe ratio $\bar{X}$.
    pub long_run_sharpe_ratio: S,
    /// Ornstein–Uhlenbeck Sharpe ratio mean-reversion speed $\lambda_X > 0$.
    pub sharpe_mean_reversion_speed: S,
    /// Return volatility $\sigma_R > 0$.
    pub return_volatility: S,
    /// Relative risk aversion γ ≥ 1.
    pub risk_aversion_gamma: S,
    /// Remaining investment horizon in years, including zero.
    pub remaining_horizon_years: S,
}

/// Output metrics for [`evaluate_wachter_exact_complete_market_mean_reverting_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WachterMeanRevertingAllocationMetrics<S: Real> {
    /// Myopic Merton portfolio weight $X_t / (\gamma \sigma_R)$.
    pub myopic_merton_weight: S,
    /// Intertemporal hedging demand under terminal-wealth utility.
    pub intertemporal_hedging_demand_weight: S,
    /// Total optimal equity portfolio weight $w^*(X_t, T-t)$.
    pub total_optimal_equity_weight: S,
    /// Allocation derivative $\partial w^* / \partial T$ per year.
    pub horizon_allocation_slope: S,
}

/// Wachter (2002), Eq. (36) for terminal wealth in a complete market.
/// The Sharpe process has volatility 0.42 and correlation −1 with asset returns.
#[inline]
pub fn evaluate_wachter_exact_complete_market_mean_reverting_allocation<S: Real>(
    spec: &WachterMeanRevertingAllocationSpec<S>,
) -> WachterMeanRevertingAllocationMetrics<S> {
    let x = spec.current_sharpe_ratio_state;
    let gamma = spec.risk_aversion_gamma.max_val(S::one());
    let (hedge, slope) = sharpe_hedge(
        x,
        spec.long_run_sharpe_ratio,
        positive_or(spec.sharpe_mean_reversion_speed, 0.02),
        S::from_f64(0.42),
        -1.,
        gamma,
        Some(spec.remaining_horizon_years.max_val(S::zero())),
    );
    let denom = gamma * positive_or(spec.return_volatility, 0.05);
    let myopic = x / denom;
    let hedging_weight = hedge / denom;
    let total_weight = myopic + hedging_weight;
    let horizon_slope = slope / denom;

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
    /// Nonnegative Sharpe volatility, with return–Sharpe correlation −0.75.
    pub sharpe_volatility: S,
    /// Return volatility of the risky asset ($\sigma_S > 0$).
    pub asset_return_volatility: S,
    /// Investor relative risk aversion γ ≥ 1, including log utility.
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

/// Stationary Kim & Omberg (1996) allocation under mean-reverting risk premia
/// with return–Sharpe correlation −0.75. The log-utility and deterministic
/// Sharpe limits both have zero hedging demand.
#[inline]
pub fn evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation<S: Real>(
    spec: &KimOmbergNonmyopicAllocationSpec<S>,
) -> KimOmbergNonmyopicAllocationMetrics<S> {
    let x = spec.current_sharpe_ratio;
    let gamma = spec.relative_risk_aversion.max_val(S::one());
    let (hedge, _) = sharpe_hedge(
        x,
        spec.long_run_sharpe_ratio,
        positive_or(spec.sharpe_mean_reversion_speed, 0.02),
        spec.sharpe_volatility.max_val(S::zero()),
        -0.75,
        gamma,
        None,
    );
    let denom = gamma * positive_or(spec.asset_return_volatility, 0.02);
    let myopic_portfolio_weight = x / denom;
    let intertemporal_hedging_demand = hedge / denom;
    let total_nonmyopic_weight = myopic_portfolio_weight + intertemporal_hedging_demand;
    let hedging_demand_share = if hedge.val() == 0. && x.val() == 0. {
        S::zero()
    } else {
        hedge / (x + hedge)
    };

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
    /// Zero in the no-hedging limits described below. Otherwise unavailable (NaN).
    pub intertemporal_state_hedging_weight: S,
    /// Standalone myopic weight at zero horizon or log utility. Otherwise unavailable.
    pub strategic_equity_weight: S,
    /// Zero in the no-hedging limits described below. Otherwise unavailable (NaN).
    pub strategic_bond_hedge_weight: S,
}

/// Brennan, Schwartz & Lagnado (1997), Eqs. (14)–(16). Mean-reversion speeds
/// alone cannot identify stock or bond hedges without return–state covariances.
/// With only a stock and cash quoted here, the standalone myopic allocation
/// is also the zero-horizon and log-utility limit of the equity rule.
#[inline]
pub fn evaluate_brennan_schwartz_lagnado_strategic_asset_allocation<S: Real>(
    spec: &BrennanSchwartzLagnadoStrategicAllocationSpec<S>,
) -> BrennanSchwartzLagnadoStrategicAllocationMetrics<S> {
    let gamma = spec.relative_risk_aversion;
    let myopic = spec.equity_risk_premium / risk_curvature(gamma, spec.equity_volatility);
    let hedge = terminal_hedge(gamma, spec.horizon_years);
    BrennanSchwartzLagnadoStrategicAllocationMetrics {
        myopic_equity_weight: myopic,
        intertemporal_state_hedging_weight: hedge,
        strategic_equity_weight: myopic + hedge,
        strategic_bond_hedge_weight: hedge,
    }
}
