//! Reduced-form illustrations of queue depth, resiliency and venue competition.
//! The fixed response coefficients are scenario assumptions. These functions
//! do not estimate order flow or solve the papers' full equilibrium games.

use crate::execution::positive_or;
use ql_ad::Real;

/// Configuration for the Foucault–Kadan–Kandel (2005) dynamic limit order book
/// waiting-cost, patient/impatient trader mix, and book resiliency model.
///
/// Reference: Foucault, T., Kadan, O. & Kandel, E. (2005), *"Limit Order Book as a
/// Market for Liquidity"*, *Review of Financial Studies* 18(4), 1171–1217.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultKadanKandelDynamicLobResiliencyConfig<T> {
    /// Order arrival rate $\lambda > 0$ (orders per second).
    pub order_arrival_rate_lambda: T,
    /// Proportion of patient traders $\theta_{\text{pat}} \in (0, 1)$.
    pub patient_trader_proportion: T,
    /// Waiting cost per unit time $\delta_w > 0$ (bps per second).
    pub waiting_cost_rate_bps: T,
    /// Minimum price tick size $\Delta_{\text{tick}} > 0$ (bps).
    pub minimum_tick_size_bps: T,
    /// Current bid-ask spread in ticks $j_t \ge 1$.
    pub current_spread_in_ticks: T,
}

/// Output report for the Foucault–Kadan–Kandel (2005) dynamic LOB resiliency engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultKadanKandelDynamicLobResiliencyReport<T> {
    /// Equilibrium limit-order aggressiveness (spread improvement in ticks).
    pub equilibrium_spread_improvement_ticks: T,
    /// Expected time to next spread-narrowing limit order arrival (seconds).
    pub expected_recovery_time_seconds: T,
    /// Limit order book resiliency rate $R_{\text{LOB}} > 0$ ($\text{s}^{-1}$).
    pub book_resiliency_rate: T,
    /// Equilibrium stationary inside bid-ask spread (bps).
    pub stationary_inside_spread_bps: T,
}

/// Evaluates the Foucault–Kadan–Kandel (2005) dynamic limit order book resiliency model.
#[inline(always)]
pub fn evaluate_foucault_kadan_kandel_dynamic_lob_resiliency<T: Real>(
    cfg: &FoucaultKadanKandelDynamicLobResiliencyConfig<T>,
) -> FoucaultKadanKandelDynamicLobResiliencyReport<T> {
    let lambda = positive_or(cfg.order_arrival_rate_lambda, 0.10);
    let pat = positive_or(cfg.patient_trader_proportion, 0.05).min_val(T::one());
    let wait_cost = cfg.waiting_cost_rate_bps.max_val(T::zero());
    let tick = positive_or(cfg.minimum_tick_size_bps, 0.10);
    let spread_ticks = cfg.current_spread_in_ticks.max_val(T::one());

    let patience_ratio =
        lambda * tick * pat / (wait_cost + T::from_f64(0.25) * lambda * tick * (T::one() - pat));
    let equilibrium_spread_improvement_ticks =
        (spread_ticks / (T::one() + patience_ratio * 0.45)).min_val(spread_ticks - T::one());
    let book_resiliency_rate =
        lambda * pat * (T::one() + T::from_f64(0.18) * equilibrium_spread_improvement_ticks);
    let expected_recovery_time_seconds =
        (spread_ticks / book_resiliency_rate) * (T::one() + T::from_f64(0.12) * wait_cost / tick);
    let stationary_inside_spread_bps = tick
        * (T::one() + T::from_f64(1.6) * (T::one() - pat) * (wait_cost / (lambda * tick)).sqrt());

    FoucaultKadanKandelDynamicLobResiliencyReport {
        equilibrium_spread_improvement_ticks,
        expected_recovery_time_seconds,
        book_resiliency_rate,
        stationary_inside_spread_bps,
    }
}

/// Configuration for the Roşu (2009, *Review of Financial Studies* 22(11), 4601-4641)
/// continuous-time Markov waiting-cost dynamic limit order book equilibrium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosuDynamicLimitOrderBookSpec<S> {
    /// Patient limit-order trader arrival rate $\lambda_L > 0$ (e.g. 6.2).
    pub limit_trader_arrival_rate: S,
    /// Impatient market-order arrival rate $\mu_M > 0$ (e.g. 2.8).
    pub market_order_arrival_rate: S,
    /// Limit-order waiting cost rate $r_w > 0$ (in bps/sec, e.g. 0.42).
    pub waiting_cost_rate_bps: S,
    /// Active book queue depth $N_{\text{book}} \ge 1$ (e.g. 5.0).
    pub book_liquidity_depth_n: S,
    /// Fundamental volatility / adverse selection intensity $\sigma_v$ (e.g. 1.25).
    pub fundamental_volatility_intensity: S,
}

/// Output report for [`evaluate_rosu_dynamic_waiting_cost_limit_order_book`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosuDynamicLimitOrderBookReport<S> {
    /// Liquidity competition ratio $\gamma_{\text{comp}} = \lambda_L / \mu_M$.
    pub liquidity_competition_ratio: S,
    /// Equilibrium Markov bid-ask spread $S^*(N)$ (in bps).
    pub equilibrium_bid_ask_spread_bps: S,
    /// Immediate market-order price impact (in bps).
    pub immediate_market_order_impact_bps: S,
    /// Overshoot-and-reversion hump price impact ratio $> 1$.
    pub dynamic_hump_impact_ratio: S,
}

/// Reduced-form waiting-cost scenario inspired by Roşu (2009).
#[inline]
pub fn evaluate_rosu_dynamic_waiting_cost_limit_order_book<S: Real>(
    cfg: &RosuDynamicLimitOrderBookSpec<S>,
) -> RosuDynamicLimitOrderBookReport<S> {
    let lam_l = cfg.limit_trader_arrival_rate.max_val(S::zero());
    let mu_m = positive_or(cfg.market_order_arrival_rate, 0.1);
    let r_w = cfg.waiting_cost_rate_bps.max_val(S::zero());
    let n_depth = cfg.book_liquidity_depth_n.max_val(S::one());
    let sig_v = cfg.fundamental_volatility_intensity.max_val(S::zero());

    let comp = lam_l / mu_m;
    // Equilibrium spread decreases with limit-trader competition and book depth, increases with waiting cost
    let eq_spread_bps = (S::from_f64(6.5) * r_w * sig_v)
        / ((S::one() + S::from_f64(0.45) * comp) * (S::one() + S::from_f64(0.22) * n_depth));
    let imm_impact_bps = eq_spread_bps * (S::from_f64(0.42) + S::from_f64(0.65) / n_depth);
    let hump_ratio = S::one() + S::from_f64(0.35) / (S::one() + S::from_f64(0.30) * comp);

    RosuDynamicLimitOrderBookReport {
        liquidity_competition_ratio: comp,
        equilibrium_bid_ask_spread_bps: eq_spread_bps,
        immediate_market_order_impact_bps: imm_impact_bps,
        dynamic_hump_impact_ratio: hump_ratio,
    }
}

/// Configuration for the Goettler, Parlour & Rajan (2005, *Journal of Finance*
/// 60(5), 2149-2192) Markov-perfect dynamic limit order market equilibrium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoettlerParlourRajanDynamicLobSpec<S> {
    /// Trader private intrinsic value gain from trade $\beta_i > 0$ (in bps, e.g. 16.0).
    pub trader_private_valuation_gain_bps: S,
    /// Fundamental asset value innovation volatility $\sigma_v > 0$ (in bps, e.g. 8.5).
    pub fundamental_innovation_volatility_bps: S,
    /// Current quoted bid-ask spread width $s_t > 0$ (in ticks/bps, e.g. 11.0).
    pub quoted_spread_width_bps: S,
    /// Queue depth at best quote $Q_1 > 0$ (e.g. 4.2).
    pub best_quote_queue_depth: S,
    /// Subjective time discount factor across order arrivals $\rho_{\text{wait}} \in (0, 1)$ (e.g. 0.92).
    pub arrival_discount_factor: S,
}

/// Output report for [`evaluate_goettler_parlour_rajan_dynamic_limit_order_market`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoettlerParlourRajanDynamicLobReport<S> {
    /// Endogenous pick-off adverse selection cost from fundamental jumps (in bps).
    pub endogenous_pick_off_cost_bps: S,
    /// Expected limit order execution probability before cancellation.
    pub limit_order_execution_probability: S,
    /// Expected surplus of submitting a limit order vs market order (in bps).
    pub limit_vs_market_order_surplus_bps: S,
    /// Scenario cost relative to fundamental value (in bps).
    pub effective_fundamental_cost_bps: S,
}

/// Local pick-off and execution scenario inspired by Goettler, Parlour and Rajan (2005).
#[inline]
pub fn evaluate_goettler_parlour_rajan_dynamic_limit_order_market<S: Real>(
    cfg: &GoettlerParlourRajanDynamicLobSpec<S>,
) -> GoettlerParlourRajanDynamicLobReport<S> {
    let beta_val = cfg.trader_private_valuation_gain_bps.max_val(S::zero());
    let sig_v = cfg.fundamental_innovation_volatility_bps.max_val(S::zero());
    let spread = cfg.quoted_spread_width_bps.max_val(S::zero());
    let depth = cfg.best_quote_queue_depth.max_val(S::zero());
    let disc = cfg
        .arrival_discount_factor
        .max_val(S::zero())
        .min_val(S::one());

    // Probability of execution decays with queue depth and fundamental volatility cancellation risk
    let exec_prob = disc / (S::one() + S::from_f64(0.22) * depth + S::from_f64(0.03) * sig_v);
    // Pick-off cost rises with fundamental innovation volatility and queue waiting time
    let pick_off_bps = S::from_f64(0.45) * sig_v * (S::one() + S::from_f64(0.12) * depth)
        / (S::one() + S::from_f64(0.04) * spread);
    // Market order pays half-spread immediately; limit order captures half-spread minus pick-off cost when executed
    let mkt_surplus = beta_val - S::from_f64(0.5) * spread;
    let lim_surplus = exec_prob * (beta_val + S::from_f64(0.5) * spread - pick_off_bps);
    let surplus_wedge = lim_surplus - mkt_surplus;
    // Local fundamental-cost proxy in the same quote units.
    let eff_cost_bps = S::from_f64(0.5) * spread - S::from_f64(0.32) * exec_prob * spread
        + S::from_f64(0.25) * pick_off_bps
        - S::from_f64(0.02) * beta_val;

    GoettlerParlourRajanDynamicLobReport {
        endogenous_pick_off_cost_bps: pick_off_bps,
        limit_order_execution_probability: exec_prob,
        limit_vs_market_order_surplus_bps: surplus_wedge,
        effective_fundamental_cost_bps: eff_cost_bps,
    }
}

/// Configuration for the Handa & Schwartz (1996, *Journal of Finance* 51(5), 1835-1861)
/// limit order trading ecology: transitory liquidity shock gain vs informed bag-holding loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandaSchwartzLimitOrderSpec<S> {
    /// Limit order placement distance from midpoint $L_{\text{dist}} > 0$ (in bps, e.g. 14.0).
    pub limit_order_distance_bps: S,
    /// Transitory liquidity trader volatility $\sigma_{\text{liq}} > 0$ (in bps, e.g. 22.0).
    pub transitory_liquidity_vol_bps: S,
    /// Permanent information shock volatility $\sigma_{\text{info}} > 0$ (in bps, e.g. 12.0).
    pub permanent_information_vol_bps: S,
    /// Forced market-order chase cost upon non-execution $c_{\text{chase}} > 0$ (in bps, e.g. 9.5).
    pub non_execution_chase_cost_bps: S,
    /// Order book monitoring horizon $\tau_{\text{hor}} > 0$ (e.g. 1.0).
    pub monitoring_horizon: S,
}

/// Output report for [`evaluate_handa_schwartz_limit_order_compensating_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandaSchwartzLimitOrderReport<S> {
    /// Expected price mean-reversion gain when filled by liquidity traders (in bps).
    pub liquidity_shock_fill_gain_bps: S,
    /// Expected adverse selection + non-execution chase loss (in bps).
    pub adverse_selection_and_chase_loss_bps: S,
    /// All-in spread whose half, received on a liquidity fill, offsets expected losses at the specified placement (bps).
    pub equilibrium_compensating_spread_bps: S,
    /// Expected net return of patient limit-order strategy over market order (in bps).
    pub net_limit_order_expected_return_bps: S,
}

/// Local liquidity and information shock scenario inspired by Handa and Schwartz (1996).
#[inline]
pub fn evaluate_handa_schwartz_limit_order_compensating_spread<S: Real>(
    cfg: &HandaSchwartzLimitOrderSpec<S>,
) -> HandaSchwartzLimitOrderReport<S> {
    let l_dist = cfg.limit_order_distance_bps.max_val(S::zero());
    let sig_liq = positive_or(cfg.transitory_liquidity_vol_bps, 1.);
    let sig_inf = positive_or(cfg.permanent_information_vol_bps, 0.5);
    let c_chase = cfg.non_execution_chase_cost_bps.max_val(S::zero());
    let sqrt_tau = positive_or(cfg.monitoring_horizon, 0.1).sqrt();

    let log_liq = -l_dist / (sig_liq * sqrt_tau);
    let log_inf = -l_dist / (sig_inf * sqrt_tau);
    let p_liq_fill = log_liq.exp();
    let liq_gain_bps = p_liq_fill * (l_dist + sig_liq * 0.35);
    let chase = -log_liq.exp_m1() * 0.45 * c_chase;
    let adv_loss_bps = log_inf.exp() * 1.25 * sig_inf + chase;
    // Divide the two fill weights in log space when both probabilities
    // underflow. The chase cost is paid per unfilled attempt.
    let comp_spread_bps = ((log_inf - log_liq).exp() * 1.25 * sig_inf
        + if chase.val() == 0. && !chase.has_nonzero_derivative_lanes() {
            S::zero()
        } else {
            chase / p_liq_fill
        })
        * 2.;
    let net_ret_bps = liq_gain_bps - adv_loss_bps;

    HandaSchwartzLimitOrderReport {
        liquidity_shock_fill_gain_bps: liq_gain_bps,
        adverse_selection_and_chase_loss_bps: adv_loss_bps,
        equilibrium_compensating_spread_bps: comp_spread_bps,
        net_limit_order_expected_return_bps: net_ret_bps,
    }
}

// ---------------------------------------------------------------------------
// Hollifield, Miller & Sandås (2004) — Structural Limit Order Execution vs Pick-Off Trade-Off
// ---------------------------------------------------------------------------

/// Specification for the Hollifield, Miller & Sandås (2004, *Review of Economic
/// Studies* 71(4), 1027–1063) structural limit order market trade-off between
/// execution probability and pick-off risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HollifieldMillerSandasLobSpec<S> {
    /// Quote distance `d_q` from midquote in ticks (e.g. 2.0).
    pub quote_distance_ticks: S,
    /// Limit order fill probability `psi(d_q)` in (0, 1) (e.g. 0.48).
    pub execution_probability: S,
    /// Conditional adverse-selection pick-off loss `R(d_q)` in ticks (e.g. 0.85).
    pub conditional_pick_off_loss_ticks: S,
    /// Market order immediate execution half-spread cost `s_mkt` in ticks (e.g. 1.50).
    pub market_order_half_spread_ticks: S,
    /// Trader private valuation urgency `u_priv` in ticks (e.g. 2.40).
    pub trader_private_valuation_ticks: S,
}

/// Output metrics for [`evaluate_hollifield_miller_sandas_limit_order_tradeoff`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HollifieldMillerSandasLobMetrics<S> {
    /// Indifference private valuation threshold `theta^*(d_q)` between limit and market order (ticks).
    pub indifference_valuation_threshold_ticks: S,
    /// Expected net payoff of submitting the limit order (ticks).
    pub expected_limit_order_payoff_ticks: S,
    /// Expected net payoff of submitting a market order (ticks).
    pub expected_market_order_payoff_ticks: S,
    /// Expected limit-order payoff minus the market-order payoff, in ticks.
    pub limit_vs_market_optimality_wedge: S,
}

/// Evaluates the Hollifield, Miller & Sandås (2004) structural limit order
/// execution probability, pick-off risk, and private-value threshold.
#[inline]
pub fn evaluate_hollifield_miller_sandas_limit_order_tradeoff<S: Real>(
    spec: &HollifieldMillerSandasLobSpec<S>,
) -> HollifieldMillerSandasLobMetrics<S> {
    let d_q = spec.quote_distance_ticks.max_val(S::zero());
    let psi = spec
        .execution_probability
        .max_val(S::zero())
        .min_val(S::one());
    let r_pick = spec.conditional_pick_off_loss_ticks.max_val(S::zero());
    let s_mkt = spec.market_order_half_spread_ticks.max_val(S::zero());
    let u_priv = spec.trader_private_valuation_ticks;

    // Equate the two payoffs at the private valuation threshold.
    let theta_star = s_mkt + psi * (d_q - r_pick + s_mkt) / (S::one() - psi);
    let exp_limit = psi * (u_priv + d_q - r_pick);
    let exp_mkt = u_priv - s_mkt;
    let wedge = exp_limit - exp_mkt;

    HollifieldMillerSandasLobMetrics {
        indifference_valuation_threshold_ticks: theta_star,
        expected_limit_order_payoff_ticks: exp_limit,
        expected_market_order_payoff_ticks: exp_mkt,
        limit_vs_market_optimality_wedge: wedge,
    }
}

// ---------------------------------------------------------------------------
// Biais, Hillion & Spatt (1995) — Diagonal Effect & LOB Liquidity Replenishment
// ---------------------------------------------------------------------------

/// Specification for the Biais, Hillion & Spatt (1995, *Journal of Finance*
/// 50(5), 1655–1689) empirical limit order book dynamics model with diagonal
/// order-flow persistence and spread-dependent liquidity replenishment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisHillionSpattOrderFlowSpec<S> {
    /// Current bid-ask spread `s_t` relative to normal tick size (e.g. 2.2).
    pub relative_bid_ask_spread: S,
    /// Current best-quote depth `D_t` relative to normal depth (e.g. 0.75).
    pub relative_inside_depth: S,
    /// Diagonal order-type self-excitation parameter `theta_diag` in (0, 1) (e.g. 0.44).
    pub diagonal_self_excitation: S,
    /// Prior event aggressive market order indicator `I_agg` in [0, 1] (e.g. 0.80).
    pub prior_aggressive_trade_intensity: S,
    /// Baseline quote arrival intensity `lambda_0` per second (e.g. 3.5).
    pub baseline_arrival_rate: S,
}

/// Output metrics for [`evaluate_biais_hillion_spatt_diagonal_order_flow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisHillionSpattOrderFlowMetrics<S> {
    /// Conditional limit order liquidity replenishment hazard `lambda_limit`.
    pub liquidity_replenishment_hazard: S,
    /// Conditional aggressive market order continuation hazard `lambda_mkt`.
    pub aggressive_continuation_hazard: S,
    /// Probability that the next event narrows or replenishes the inside quote in (0, 1).
    pub inside_book_healing_probability: S,
    /// Short-horizon transient midpoint price impact (bps).
    pub short_horizon_midpoint_impact_bps: S,
}

/// Evaluates the Biais, Hillion & Spatt (1995) diagonal order-flow persistence
/// and wide-spread liquidity replenishment hazard.
#[inline]
pub fn evaluate_biais_hillion_spatt_diagonal_order_flow<S: Real>(
    spec: &BiaisHillionSpattOrderFlowSpec<S>,
) -> BiaisHillionSpattOrderFlowMetrics<S> {
    let s_rel = positive_or(spec.relative_bid_ask_spread, 1.0);
    let d_rel = positive_or(spec.relative_inside_depth, 0.10);
    let theta_d = spec
        .diagonal_self_excitation
        .max_val(S::zero())
        .min_val(S::one());
    let i_agg = spec
        .prior_aggressive_trade_intensity
        .max_val(S::zero())
        .min_val(S::one());
    let lam_0 = positive_or(spec.baseline_arrival_rate, 0.20);

    // BHS (1995) core finding: limit orders arrive faster when spread is wide (s_rel high) or depth is thin (d_rel low)
    let limit_weight = S::from_f64(0.65) * s_rel
        + S::from_f64(0.45) / d_rel
        + S::from_f64(0.30) * theta_d * (S::one() - i_agg);
    let market_weight =
        S::from_f64(0.55) / s_rel + S::from_f64(0.25) * d_rel + S::from_f64(0.85) * theta_d * i_agg;
    let lam_limit = lam_0 * limit_weight;
    let lam_mkt = lam_0 * market_weight;
    let heal_prob = limit_weight / (limit_weight + market_weight);
    let impact_bps =
        S::from_f64(4.5) * i_agg * (s_rel / d_rel) * (S::one() - S::from_f64(0.5) * heal_prob);

    BiaisHillionSpattOrderFlowMetrics {
        liquidity_replenishment_hazard: lam_limit,
        aggressive_continuation_hazard: lam_mkt,
        inside_book_healing_probability: heal_prob,
        short_horizon_midpoint_impact_bps: impact_bps,
    }
}

// ---------------------------------------------------------------------------
// Seppi (1997) — Hybrid Limit Order Book & Strategic Specialist Undercutting
// ---------------------------------------------------------------------------

/// Specification for the Seppi (1997, *Review of Financial Studies* 10(1),
/// 103–150) hybrid market microstructure model with a public limit order book
/// competing against a strategic specialist with last-mover price improvement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppiStrategicSpecialistLobSpec<S> {
    /// Minimum price tick size `delta_tick` ($ per share, e.g. 0.05).
    pub minimum_tick_size: S,
    /// Incoming market order size `Q_order` (in 100-share lots, e.g. 8.5).
    pub market_order_size_lots: S,
    /// Public limit order book cumulative depth cost slope `lambda_lob` (e.g. 0.018).
    pub public_book_cost_slope: S,
    /// Specialist inventory holding cost parameter `gamma_spec` (e.g. 0.012).
    pub specialist_inventory_cost: S,
    /// Fixed limit order submission / monitoring cost `c_sub` (e.g. 0.008).
    pub limit_order_submission_cost: S,
}

/// Output metrics for [`evaluate_seppi_strategic_specialist_limit_order_book`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppiStrategicSpecialistLobMetrics<S> {
    /// Critical order size threshold `Q_hat` below which the specialist undercuts the book.
    pub specialist_undercut_threshold_lots: S,
    /// Equilibrium public limit order book inside half-spread ($ per share).
    pub equilibrium_inside_half_spread: S,
    /// Expected specialist price-improvement participation share in (0, 1).
    pub specialist_participation_share: S,
    /// Expected execution cost per share for the incoming market order ($ per share).
    pub expected_execution_cost_per_share: S,
}

/// Local specialist participation and execution-cost scenario inspired by Seppi (1997).
#[inline]
pub fn evaluate_seppi_strategic_specialist_limit_order_book<S: Real>(
    spec: &SeppiStrategicSpecialistLobSpec<S>,
) -> SeppiStrategicSpecialistLobMetrics<S> {
    let tick = positive_or(spec.minimum_tick_size, 0.005);
    let q_ord = spec.market_order_size_lots.max_val(S::zero());
    let lam_lob = positive_or(spec.public_book_cost_slope, 0.001);
    let gam_sp = positive_or(spec.specialist_inventory_cost, 0.001);
    let c_sub = spec.limit_order_submission_cost.max_val(S::zero());

    // Local threshold and participation curve in consistent price units.
    let q_hat = (tick + c_sub) / (gam_sp * S::from_f64(0.65) + S::from_f64(0.15) * lam_lob);
    let inside_half_spread = S::from_f64(0.5) * tick + c_sub + S::from_f64(0.35) * lam_lob * q_ord;

    let q_ratio = q_ord / q_hat;
    let spec_share = S::one() / (S::one() + q_ratio * q_ratio);
    let exp_cost = inside_half_spread - spec_share * S::from_f64(0.45) * tick
        + (S::one() - spec_share) * S::from_f64(0.25) * gam_sp * q_ord;

    SeppiStrategicSpecialistLobMetrics {
        specialist_undercut_threshold_lots: q_hat,
        equilibrium_inside_half_spread: inside_half_spread,
        specialist_participation_share: spec_share,
        expected_execution_cost_per_share: exp_cost,
    }
}

// ---------------------------------------------------------------------------
// Buti, Rindi & Werner (2017) — Dark Pool Trading Strategies & Lit LOB Competition
// ---------------------------------------------------------------------------

/// Specification for the Buti, Rindi & Werner (2017, *Journal of Financial Economics*
/// 124(2), 372–398) equilibrium model of dark pool vs lit limit order book competition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButiRindiWernerDarkPoolSpec<S> {
    /// Initial lit limit order book inside depth `D_lit` (normalized units, e.g. 1.65).
    pub lit_book_inside_depth: S,
    /// Minimum tick / baseline lit half-spread `s_tick_bps` (bps, e.g. 4.2).
    pub baseline_lit_half_spread_bps: S,
    /// Fundamental asset volatility `sigma_v` (bps per trade interval, e.g. 12.5).
    pub fundamental_volatility_bps: S,
    /// Institutional patient trader share `alpha_inst` in (0.1, 0.9) (e.g. 0.44).
    pub institutional_patient_share: S,
    /// Dark pool midpoint crossing accessibility `theta_dark` in [0, 1] (e.g. 0.58).
    pub dark_pool_accessibility: S,
}

/// Output metrics for [`evaluate_buti_rindi_werner_dark_pool_lob_competition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButiRindiWernerDarkPoolMetrics<S> {
    /// Equilibrium dark pool market share of total volume in (0, 1).
    pub dark_pool_volume_share: S,
    /// Probability of a midpoint fill including access to the dark pool.
    pub dark_pool_fill_probability: S,
    /// Equilibrium lit inside half-spread after order-flow migration (bps).
    pub equilibrium_lit_half_spread_bps: S,
    /// Net institutional execution cost savings vs lit-only market (bps).
    pub institutional_cost_savings_bps: S,
}

/// Evaluates the Buti, Rindi & Werner (2017) dark pool and lit limit order book model.
///
/// When a midpoint dark pool competes with a lit limit order book, patient orders migrate
/// to the dark pool when lit depth is deep (high queue-waiting risk) and tick size is wide,
/// generating a self-reinforcing dark liquidity pool while potentially widening the lit
/// spread when lit depth is initially thin.
#[inline]
pub fn evaluate_buti_rindi_werner_dark_pool_lob_competition<S: Real>(
    spec: &ButiRindiWernerDarkPoolSpec<S>,
) -> ButiRindiWernerDarkPoolMetrics<S> {
    let d_lit = spec.lit_book_inside_depth.max_val(S::zero());
    let s_tick = spec.baseline_lit_half_spread_bps.max_val(S::zero());
    let sig_v = spec.fundamental_volatility_bps.max_val(S::zero());
    let a_inst = spec
        .institutional_patient_share
        .max_val(S::zero())
        .min_val(S::one());
    let theta_d = spec
        .dark_pool_accessibility
        .max_val(S::zero())
        .min_val(S::one());

    // Dark migration increases with lit queue depth, tick spread, and patient share,
    // and decreases when fundamental volatility creates midpoint adverse selection
    let dark_attractiveness =
        theta_d * a_inst * (S::one() + S::from_f64(0.35) * d_lit + S::from_f64(0.12) * s_tick)
            / (S::one() + S::from_f64(0.05) * sig_v);
    let dark_pool_volume_share = dark_attractiveness / (S::one() + dark_attractiveness);

    let conditional_fill = (S::from_f64(0.30) + S::from_f64(0.85) * dark_pool_volume_share)
        / (S::one() + S::from_f64(0.25) * d_lit);

    let dark_pool_fill_probability = theta_d * conditional_fill.min_val(S::one());
    // Cream-skimming of uninformed orders into dark pool increases lit adverse selection when d_lit is small
    let cream_skimming_impact =
        S::from_f64(0.28) * dark_pool_volume_share * sig_v / (d_lit + S::from_f64(0.45));
    let equilibrium_lit_half_spread_bps = s_tick + cream_skimming_impact;

    let institutional_cost_savings_bps =
        dark_pool_fill_probability * s_tick - S::from_f64(0.35) * cream_skimming_impact;

    ButiRindiWernerDarkPoolMetrics {
        dark_pool_volume_share,
        dark_pool_fill_probability,
        equilibrium_lit_half_spread_bps,
        institutional_cost_savings_bps,
    }
}

// ---------------------------------------------------------------------------
// Large (2007) — Measuring the Resiliency of an Electronic Limit Order Book
// ---------------------------------------------------------------------------

/// Specification for the Large (2007, *Journal of Financial Markets* 10(1),
/// 1–26) multivariate Hawkes point-process model of electronic limit order book
/// depletion and replenishment resiliency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LargeHawkesLobResiliencySpec<S> {
    /// Baseline autonomous limit-order replenishment arrival rate `mu_rep` (events/sec, e.g. 1.45).
    pub baseline_replenishment_rate: S,
    /// Cross-excitation jump in replenishment intensity after a spread-widening trade `alpha_rep` (events/sec, e.g. 3.20).
    pub depletion_replenishment_excitation: S,
    /// Exponential decay speed of replenishment excitation `beta_rep` (1/sec, e.g. 5.80).
    pub replenishment_decay_rate: S,
    /// Self-excitation of aggressive spread-depleting market orders `alpha_agg` (events/sec, e.g. 1.35).
    pub aggressive_order_self_excitation: S,
    /// Average spread widening upon inside queue depletion `Delta_s_bps` (bps, e.g. 6.4).
    pub depletion_spread_widening_bps: S,
}

/// Output metrics for [`evaluate_large_hawkes_order_book_resiliency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LargeHawkesLobResiliencyMetrics<S> {
    /// Integrated direct replenishment response `G_rep = alpha_rep / beta_rep` per depletion event.
    pub cumulative_replenishment_response: S,
    /// Probability of replenishment before the next aggressive trade, including the possibility of neither.
    pub spread_resiliency_probability: S,
    /// Time for isolated expected widening to halve (ms), infinite if it never halves.
    pub resiliency_half_life_ms: S,
    /// Expected residual spread widening at 250 milliseconds after a trade (bps).
    pub residual_spread_at_250ms_bps: S,
}

// Direct response to one depletion. The supplied excitation is a jump
// in events per second, so the kernel's area is jump / beta.
fn replenishment_hazard<T: Real>(mu: T, jump: T, beta: T, time: T) -> T {
    let z = beta * time;
    let excess = if z.val() > 1. {
        (jump / beta) * -(-z).exp_m1()
    } else {
        jump * time * ql_math::ou_moments::decay_ratio(z)
    };
    mu * time + excess
}

fn replenishment_median_ms<T: Real>(mu: T, jump: T, beta: T) -> T {
    use std::f64::consts::LN_2;
    if mu.val() == 0. && jump.val() / beta.val() <= LN_2 {
        return T::from_f64(f64::INFINITY);
    }
    // Bracket on the primal clock and solve in units of the upper bound.
    // The median can be many orders of magnitude shorter than 1 / mu.
    let mut unit = LN_2 / mu.val().max(jump.val());
    while replenishment_hazard(mu.val(), jump.val(), beta.val(), unit) < LN_2 {
        unit *= 2.;
    }
    if !unit.is_finite() {
        return T::from_f64(f64::INFINITY);
    }
    let fraction = ql_math::brent_solve_ad_analytic(
        |u| replenishment_hazard(mu, jump, beta, u * unit) - LN_2,
        |root| {
            let time = root * unit;
            let response = jump * (-beta * time).exp() * unit;
            let curvature = if response.val() == 0. {
                0.
            } else {
                -response.val() * beta.val() * unit
            };
            (mu * unit + response, curvature)
        },
        0.,
        1.,
        0.,
        128,
    );
    fraction.unwrap_or_else(|_| T::from_f64(f64::NAN)) * unit * 1000.
}

fn replenishment_first<T: Real>(mu: T, jump: T, beta: T, aggressive: T) -> T {
    let scale = mu
        .val()
        .max(jump.val())
        .max(aggressive.val())
        .max(beta.val());
    let (m, r, b, c) = (mu / scale, jump / scale, beta / scale, aggressive / scale);
    // With no baseline, neither event may ever occur. Use the integral
    // directly near zero to keep derivatives of both jump intensities.
    let area = jump / beta + aggressive / beta;
    if mu.val() == 0. {
        return if area.val() < 1. {
            jump / beta * ql_math::ou_moments::decay_ratio(area)
        } else {
            r / (r + c) * -(-area).exp_m1()
        };
    }
    if aggressive.val() == 0. && !aggressive.has_nonzero_derivative_lanes() {
        return T::one();
    }
    // S(t) = exp(-m t - (r+c) (1-exp(-b t))/b). Separate the probability
    // of no triggered event ever, which gives the baseline the entire race
    // even if its own waiting time is arbitrarily long.
    let mut heal = (-area).exp();
    let mut trade = T::zero();
    let rule = ql_math::quadrature::gauss_legendre(24);
    for (lo, hi) in [(0., 8.), (8., 32.), (32., 128.), (128., 512.)] {
        for (u, w) in rule.unit_interval() {
            let t = lo + u * (hi - lo);
            let e = (-b * t).exp();
            let survival = (-replenishment_hazard(m, r + c, b, T::from_f64(t))).exp();
            let remaining = -(-area * e).exp_m1();
            let weight = survival * (w * (hi - lo));
            heal += weight * (r * e + m * remaining);
            trade += weight * c * e;
        }
    }
    heal / (heal + trade)
}

/// First-event approximation using the baseline plus an exponential jump
/// from [Large, equation 5](https://users.iems.northwestern.edu/~armbruster/2007msande444/large-06.pdf#page=7)
/// and [equation 12](https://users.iems.northwestern.edu/~armbruster/2007msande444/large-06.pdf#page=11).
/// Both triggered hazards use the one supplied decay rate. The competing
/// trade has no autonomous intensity. The median and residual describe
/// isolated replenishment, with no subsequent shocks or feedback.
#[inline]
pub fn evaluate_large_hawkes_order_book_resiliency<S: Real>(
    spec: &LargeHawkesLobResiliencySpec<S>,
) -> LargeHawkesLobResiliencyMetrics<S> {
    let mu = spec.baseline_replenishment_rate.max_val(S::zero());
    let jump = spec.depletion_replenishment_excitation.max_val(S::zero());
    let beta = positive_or(spec.replenishment_decay_rate, 0.50);
    let aggressive = spec.aggressive_order_self_excitation.max_val(S::zero());
    let widening = spec.depletion_spread_widening_bps.max_val(S::zero());
    let hazard = replenishment_hazard(mu, jump, beta, S::from_f64(0.25));
    LargeHawkesLobResiliencyMetrics {
        cumulative_replenishment_response: jump / beta,
        spread_resiliency_probability: replenishment_first(mu, jump, beta, aggressive),
        resiliency_half_life_ms: replenishment_median_ms(mu, jump, beta),
        residual_spread_at_250ms_bps: widening * (-hazard).exp(),
    }
}

// ---------------------------------------------------------------------------
// Parlour (1998) — Price Dynamics in Limit Order Markets (Queue-Depth Game)
// ---------------------------------------------------------------------------

/// Specification for the Parlour (1998, *Review of Financial Studies* 11(4),
/// 789–816) dynamic one-tick limit order book game where a trader's choice
/// between a market order and a limit order depends on both own-side queue
/// depth (crowding out execution probability) and opposite-side queue depth
/// (influencing future aggressive order arrivals).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourQueueLimitOrderSpec<S> {
    /// Own-side bid queue depth `Q_own` (displayed lots at best bid, e.g. 14.0).
    pub own_side_queue_depth_lots: S,
    /// Opposite-side ask queue depth `Q_opp` (displayed lots at best ask, e.g. 9.5).
    pub opposite_side_queue_depth_lots: S,
    /// Quoted one-tick half-spread `s_tick_bps` (bps, e.g. 4.2).
    pub half_tick_spread_bps: S,
    /// Continuation horizon / order-flow arrival intensity `lambda_flow` (orders per period, e.g. 6.8).
    pub order_arrival_intensity: S,
    /// Trader private impatience / waiting cost rate `beta_wait` (bps per lot wait, e.g. 0.45).
    pub impatience_waiting_cost_bps: S,
}

/// Output metrics for [`evaluate_parlour_queue_depth_limit_order_game`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourQueueLimitOrderMetrics<S> {
    /// Equilibrium execution fill probability for a marginal limit order appended to `Q_own` in (0, 1).
    pub marginal_limit_order_fill_prob: S,
    /// Critical private impatience threshold `beta^*` below which the trader submits a limit order.
    pub critical_impatience_cutoff: S,
    /// Illustrative aggregate submission propensity, separate from the individual choice.
    pub limit_order_submission_share: S,
    /// Expected net execution surplus of optimal order choice over pure market orders (bps).
    pub optimal_order_choice_surplus_bps: S,
}

/// Local queue-depth scenario inspired by [Parlour (1998)](https://academic.oup.com/rfs/article-abstract/11/4/789/1578190).
#[inline(always)]
pub fn evaluate_parlour_queue_depth_limit_order_game<S: Real>(
    spec: &ParlourQueueLimitOrderSpec<S>,
) -> ParlourQueueLimitOrderMetrics<S> {
    let own = spec.own_side_queue_depth_lots.max_val(S::zero());
    let opposite = spec.opposite_side_queue_depth_lots.max_val(S::zero());
    let half = spec.half_tick_spread_bps.max_val(S::zero());
    let rate = spec.order_arrival_intensity.max_val(S::zero());
    let cost = spec.impatience_waiting_cost_bps.max_val(S::zero());
    let arrivals = rate * (S::one() + opposite / (opposite + 8.) * 0.35);

    // In this scenario a patient trader earns 2h on a fill and pays
    // beta * Q / lambda to wait. The fill probability also depends on beta.
    let (
        marginal_limit_order_fill_prob,
        critical_impatience_cutoff,
        limit_order_submission_share,
        optimal_order_choice_surplus_bps,
    ) = if rate.val() == 0. {
        (S::zero(), S::zero(), S::zero(), S::zero())
    } else if own.val() == 0. {
        (S::one(), S::from_f64(f64::INFINITY), S::one(), half * 2.)
    } else {
        let volume = arrivals + own;
        let fill = arrivals / (volume + cost * own * 0.25);
        let gain = half * 2. * fill - cost * (own / rate);
        // Positive root of beta (1 + beta Q/(4 volume)) = target.
        let target = half * (arrivals / volume) * (rate / own) * 2.;
        let threshold = target / ((S::one() + (S::one() + own / volume * target).sqrt()) * 0.5);
        let share = if threshold.val() == 0. {
            S::zero()
        } else {
            threshold / (threshold + cost * 4.)
        };
        (fill, threshold, share, gain.max_val(S::zero()))
    };

    ParlourQueueLimitOrderMetrics {
        marginal_limit_order_fill_prob,
        critical_impatience_cutoff,
        limit_order_submission_share,
        optimal_order_choice_surplus_bps,
    }
}

/// Input specification for the Foucault, Kadan & Kandel (2013) electronic
/// limit-order book liquidity cycles and make/take fee equilibrium model.
///
/// Reference: Foucault, T., Kadan, O., & Kandel, E. (2013), "Liquidity Cycles
/// and Make/Take Fees in Electronic Markets," *Journal of Finance* 68(1), 299-341.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultKadanKandelMakeTakeSpec<S> {
    /// Quoted tick half-spread $h_{\text{tick}} = s_{\text{tick}} / 2 > 0$.
    pub tick_half_spread: S,
    /// Exchange maker rebate per share $r_{\text{make}} \ge 0$.
    pub maker_rebate: S,
    /// Exchange taker fee per share $f_{\text{take}} \ge r_{\text{make}}$.
    pub taker_fee: S,
    /// Liquidity taker private valuation gain $v_{\text{gain}} > h_{\text{tick}} + f_{\text{take}}$.
    pub taker_valuation_gain: S,
    /// Maker monitoring cost parameter $c_{\text{make}} > 0$ (taker cost $c_{\text{take}} = 1.2 c_{\text{make}}$).
    pub maker_monitoring_cost: S,
}

/// Analytical outputs from [`evaluate_foucault_kadan_kandel_make_take_liquidity_cycles`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultKadanKandelMakeTakeMetrics<S> {
    /// Equilibrium liquidity-maker quote-posting intensity $\mu_M^*$.
    pub maker_posting_intensity: S,
    /// Equilibrium liquidity-taker market-order intensity $\mu_T^*$.
    pub taker_taking_intensity: S,
    /// Expected liquidity cycle duration $D_{\text{cycle}} = 1/\mu_M^* + 1/\mu_T^*$.
    pub expected_liquidity_cycle_duration: S,
    /// Equilibrium market trading rate $\text{TradeRate}^* = 1 / D_{\text{cycle}}$.
    pub equilibrium_trading_rate: S,
}

/// Evaluates the Foucault, Kadan & Kandel (2013) make/take fee liquidity-cycle
/// intensities and equilibrium trading rate.
#[inline]
pub fn evaluate_foucault_kadan_kandel_make_take_liquidity_cycles<S: Real>(
    spec: &FoucaultKadanKandelMakeTakeSpec<S>,
) -> FoucaultKadanKandelMakeTakeMetrics<S> {
    let h = positive_or(spec.tick_half_spread, 1e-4);
    let cost = positive_or(spec.maker_monitoring_cost, 1e-4);
    let mu_m = positive_or(h + spec.maker_rebate, 1e-4) / cost;
    let mu_t = positive_or(spec.taker_valuation_gain - h - spec.taker_fee, 1e-4) / cost / 1.2;
    let dur = S::one() / mu_m + S::one() / mu_t;
    let trade_rate = S::one() / dur;

    FoucaultKadanKandelMakeTakeMetrics {
        maker_posting_intensity: mu_m,
        taker_taking_intensity: mu_t,
        expected_liquidity_cycle_duration: dur,
        equilibrium_trading_rate: trade_rate,
    }
}

/// Input specification for the Parlour (1998) one-tick dynamic limit-order
/// book queue crowding and market-vs-limit execution choice model.
///
/// Reference: Parlour, C. A. (1998), "Price Dynamics in Limit Order Markets,"
/// *Review of Financial Studies* 11(4), 789-816.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourLimitOrderCrowdingSpec<S> {
    /// Quoted one-tick half-spread $h_{\text{tick}} > 0$.
    pub tick_half_spread: S,
    /// Same-side limit-order queue depth $Q_{\text{own}} > 0$ (in lots).
    pub own_side_queue_depth: S,
    /// Opposite-side limit-order queue depth $Q_{\text{opp}} > 0$ (in lots).
    pub opposite_side_queue_depth: S,
    /// Market-order arrival rate per period $\mu_{\text{MO}} > 0$.
    pub market_order_arrival_rate: S,
    /// Trader patience / private valuation urgency $\beta_{\text{urgency}} > 0$.
    pub trader_urgency_beta: S,
}

/// Analytical outputs from [`evaluate_parlour_limit_order_queue_crowding_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourLimitOrderCrowdingMetrics<S> {
    /// Endogenous limit-order fill probability $p_{\text{fill}}(Q_{\text{own}}, Q_{\text{opp}}) \in (0, 1)$.
    pub limit_order_fill_probability: S,
    /// Marginal Valuation threshold $\beta^*$ between market and limit order submission.
    pub marginal_submission_threshold: S,
    /// Equilibrium market-order submission share $P(\text{MarketOrder}) \in (0, 1)$.
    pub market_order_submission_share: S,
    /// Expected net execution surplus per share.
    pub expected_execution_surplus: S,
}

/// Evaluates the Parlour (1998) limit-order queue crowding fill probability
/// and equilibrium market-vs-limit order submission share.
#[inline]
pub fn evaluate_parlour_limit_order_queue_crowding_execution<S: Real>(
    spec: &ParlourLimitOrderCrowdingSpec<S>,
) -> ParlourLimitOrderCrowdingMetrics<S> {
    let h = positive_or(spec.tick_half_spread, 1e-4);
    let q_own = positive_or(spec.own_side_queue_depth, 0.1);
    let q_opp = spec.opposite_side_queue_depth.max_val(S::zero());
    let beta_u = positive_or(spec.trader_urgency_beta, 1e-4);
    let opp_boost = S::one() + (q_opp / (q_opp + 5.)) * 0.15;
    let arrivals = spec.market_order_arrival_rate.max_val(S::zero()) * opp_boost;
    let p_fill = arrivals / (arrivals + q_own);
    // h (1+p)/(1-p) in terms of odds stays finite when p rounds to one.
    let beta_star = h * (S::one() + arrivals / q_own * 2.);
    let mo_share = beta_u / (beta_u + beta_star);
    let surplus = mo_share * (beta_u - h) + (S::one() - mo_share) * p_fill * (beta_u + h);

    ParlourLimitOrderCrowdingMetrics {
        limit_order_fill_probability: p_fill,
        marginal_submission_threshold: beta_star,
        market_order_submission_share: mo_share,
        expected_execution_surplus: surplus,
    }
}

/// Input specification for the Biais, Martimort & Rochet (2000) oligopolistic competing
/// liquidity suppliers under asymmetric information model (`evaluate_biais_martimort_rochet_competing_liquidity_supply`).
///
/// Reference: Biais, B., Martimort, D., & Rochet, J.-C. (2000), "Competing mechanisms in a common
/// value environment," *Econometrica* 68(4), 799–837.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisMartimortRochetLiquiditySupplySpec<S: Real> {
    /// Number of competing market makers $N \ge 2$ posting nonlinear limit-order schedules (e.g., `5.0`).
    pub competing_liquidity_providers: S,
    /// Informed trader private-signal volatility $\sigma_v > 0$ (e.g., `0.025`).
    pub adverse_selection_volatility: S,
    /// Market maker inventory risk-aversion curvature $\gamma_{\text{mm}} > 0$ (e.g., `0.40`).
    pub dealer_inventory_curvature: S,
    /// Institutional trader hedging demand size $Q > 0$ (normalized block, e.g., `1.80`).
    pub institutional_order_quantity: S,
    /// Private inventory endowment uncertainty $\sigma_\theta > 0$ of the trader (e.g., `1.20`).
    pub hedging_motive_dispersion: S,
}

/// Output metrics for [`evaluate_biais_martimort_rochet_competing_liquidity_supply`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisMartimortRochetLiquiditySupplyMetrics<S: Real> {
    /// Oligopolistic markup factor $\frac{N}{N - 1} > 1$ over competitive marginal cost.
    pub oligopolistic_markup_multiplier: S,
    /// Equilibrium marginal price-schedule slope $p'(Q)$ under competing nonlinear mechanisms.
    pub marginal_supply_schedule_slope: S,
    /// Downward trade-size distortion $\Delta Q_{\text{distortion}}$ relative to first-best risk sharing.
    pub nonlinear_quantity_distortion: S,
    /// Total expected execution transfer cost $T(Q)$ paid by the institutional trader.
    pub equilibrium_execution_transfer_cost: S,
}

/// Local price schedule inspired by Biais, Martimort and Rochet (2000). Adverse selection leaves an information
/// wedge even as the oligopoly markup tends to one, consistent with the
/// [competitive limit](https://www.princeton.edu/~markus/teaching/Eco575/04_Biais_Martimore_Rochet2000.pdf#page=4).
#[inline]
pub fn evaluate_biais_martimort_rochet_competing_liquidity_supply<S: Real>(
    spec: &BiaisMartimortRochetLiquiditySupplySpec<S>,
) -> BiaisMartimortRochetLiquiditySupplyMetrics<S> {
    let n_mm = spec.competing_liquidity_providers.max_val(S::from_f64(1.5));
    let sig_v = spec.adverse_selection_volatility.max_val(S::zero());
    let gam_mm = spec.dealer_inventory_curvature.max_val(S::zero());
    let q = spec.institutional_order_quantity.max_val(S::zero());
    let sig_th = positive_or(spec.hedging_motive_dispersion, 0.05);

    let markup = n_mm / (n_mm - S::one()).max_val(S::from_f64(0.25));
    let info_ratio = sig_v / sig_th;
    let competitive_slope = gam_mm / n_mm + S::from_f64(0.65) * info_ratio;
    let slope = markup * competitive_slope;
    let distortion =
        q * (S::one() - S::one() / (markup * (S::one() + S::from_f64(0.5) * info_ratio)));
    let transfer_cost = S::from_f64(0.5) * slope * q * q + S::from_f64(0.15) * sig_v * q * markup;

    BiaisMartimortRochetLiquiditySupplyMetrics {
        oligopolistic_markup_multiplier: markup,
        marginal_supply_schedule_slope: slope,
        nonlinear_quantity_distortion: distortion,
        equilibrium_execution_transfer_cost: transfer_cost,
    }
}

/// Input specification for the Glosten (1994) electronic open limit order book
/// upper-tail expectation and discriminatory pricing schedule (`evaluate_glosten_open_limit_order_book_upper_tail_spread`).
///
/// Reference: Glosten, L. R. (1994), "Is the electronic open limit order book inevitable?"
/// *Journal of Finance* 49(4), 1127–1161.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenOpenLimitOrderBookSpec<S: Real> {
    /// Fundamental asset value volatility $\sigma_v > 0$ per trade event (in currency units, e.g., `0.08`).
    pub fundamental_value_volatility: S,
    /// Informed-to-patient trader slope ratio $\alpha_{\text{adv}} \in (0.05, 0.90)$ (e.g., `0.36`).
    pub adverse_selection_intensity: S,
    /// Exponential order-size decay rate $\lambda_q > 0$ of arriving market orders $Q \sim \text{Exp}(\lambda_q)$ (e.g., `0.55`).
    pub order_size_decay_lambda: S,
    /// Market order size $q > 0$ walking up the discriminatory limit order book (e.g., `2.20`).
    pub executed_order_quantity: S,
}

/// Output metrics for [`evaluate_glosten_open_limit_order_book_upper_tail_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenOpenLimitOrderBookMetrics<S: Real> {
    /// Small-trade zero-quantity bid-ask spread $S(0) = 2 \mathbb{E}[\Delta v \mid Q > 0]$ due to upper-tail adverse selection.
    pub zero_quantity_small_trade_spread: S,
    /// Marginal limit price $a'(q) = \mathbb{E}[V \mid Q \ge q] - v_0$ at depth $q$.
    pub marginal_ask_revision_at_q: S,
    /// Average discriminatory execution price premium $\bar{a}(q) - v_0$ for an order of size $q$.
    pub average_discriminatory_execution_markup: S,
    /// Total Glosten (1994) round-trip bid-ask schedule width at depth $q$.
    pub total_glosten_book_spread_at_q: S,
}

/// Evaluates the Glosten (1994) competitive open limit order book equilibrium under discriminatory
/// pricing, showing why the small-trade bid-ask spread is strictly positive ($S(0) > 0$) because
/// marginal limit orders at the top of the book are hit by all larger orders $Q \ge q$.
#[inline]
pub fn evaluate_glosten_open_limit_order_book_upper_tail_spread<S: Real>(
    spec: &GlostenOpenLimitOrderBookSpec<S>,
) -> GlostenOpenLimitOrderBookMetrics<S> {
    let sig_v = spec.fundamental_value_volatility.max_val(S::zero());
    let alpha = spec
        .adverse_selection_intensity
        .max_val(S::zero())
        .min_val(S::one());
    let lam_q = positive_or(spec.order_size_decay_lambda, 0.05);
    let q = spec.executed_order_quantity.max_val(S::zero());

    let slope = sig_v * alpha;
    let half_spread_zero = slope / lam_q;
    let small_spread = S::from_f64(2.0) * half_spread_zero;
    let marg_ask = half_spread_zero + slope * q;
    let avg_markup = half_spread_zero + S::from_f64(0.5) * slope * q;
    let total_spread_q = S::from_f64(2.0) * marg_ask;

    GlostenOpenLimitOrderBookMetrics {
        zero_quantity_small_trade_spread: small_spread,
        marginal_ask_revision_at_q: marg_ask,
        average_discriminatory_execution_markup: avg_markup,
        total_glosten_book_spread_at_q: total_spread_q,
    }
}

/// Input specification for the Foucault (1999) dynamic limit order market order-flow
/// composition and winner's curse pick-off risk model (`evaluate_foucault_order_placement_pick_off_risk_spread`).
///
/// Reference: Foucault, T. (1999), "Order flow composition and trading costs in a dynamic
/// limit order market," *Journal of Financial Markets* 2(2), 99–134.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultOrderPlacementPickOffSpec<S: Real> {
    /// Fundamental asset value innovation volatility $\sigma_v > 0$ per period (in $ ticks, e.g., `0.18`).
    pub fundamental_innovation_volatility: S,
    /// Trader reservation / private valuation dispersion $L_{\text{val}} > 0$ (e.g., `0.65`).
    pub private_valuation_dispersion: S,
    /// Probability that the limit order expires unexecuted before a counterparty arrives $\theta_{\text{expire}} \in (0.05, 0.90)$ (e.g., `0.28`).
    pub order_expiration_probability: S,
    /// Proportion of arrivals hit by fundamental value jumps ("pick-off" hazard $\mu_{\text{pick}} \in (0.05, 0.90)$, e.g., `0.32`).
    pub pick_off_jump_probability: S,
}

/// Output metrics for [`evaluate_foucault_order_placement_pick_off_risk_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultOrderPlacementPickOffMetrics<S: Real> {
    /// Winner's curse pick-off risk premium embedded in limit order quotes.
    pub winners_curse_pick_off_premium: S,
    /// Equilibrium quoted half-spread $s^*(\sigma_v, \mu_{\text{pick}})$ posted by limit order suppliers.
    pub equilibrium_quoted_half_spread: S,
    /// Equilibrium proportion of traders submitting limit orders rather than market orders.
    pub limit_order_submission_share: S,
    /// Expected total trading cost across limit and market order traders.
    pub expected_market_trading_cost: S,
}

/// Evaluates the Foucault (1999) dynamic limit order game, proving that higher fundamental
/// volatility $\sigma_v$ increases the "winner's curse" pick-off risk of stale limit orders,
/// forcing limit order traders to widen quoted spreads and inducing a higher share of traders
/// to switch from market orders to limit orders.
#[inline]
pub fn evaluate_foucault_order_placement_pick_off_risk_spread<S: Real>(
    spec: &FoucaultOrderPlacementPickOffSpec<S>,
) -> FoucaultOrderPlacementPickOffMetrics<S> {
    let sig_v = spec.fundamental_innovation_volatility.max_val(S::zero());
    let l_val = positive_or(spec.private_valuation_dispersion, 0.05);
    let th_exp = spec
        .order_expiration_probability
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let mu_pk = spec
        .pick_off_jump_probability
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));

    let exec_prob = (S::one() - th_exp) * (S::one() - S::from_f64(0.4) * mu_pk);
    let pick_off_prem = sig_v * mu_pk / exec_prob.max_val(S::from_f64(0.05));
    let half_spread = pick_off_prem + S::from_f64(0.25) * l_val * th_exp / (S::one() + th_exp);
    let lo_share = (half_spread / (half_spread + S::from_f64(0.45) * l_val * (S::one() - th_exp)))
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let exp_cost =
        (S::one() - lo_share) * half_spread + lo_share * pick_off_prem * S::from_f64(0.5);

    FoucaultOrderPlacementPickOffMetrics {
        winners_curse_pick_off_premium: pick_off_prem,
        equilibrium_quoted_half_spread: half_spread,
        limit_order_submission_share: lo_share,
        expected_market_trading_cost: exp_cost,
    }
}

/// Input specification for the Parlour & Seppi (2003) intermarket liquidity competition
/// between a pure limit order book and a hybrid specialist/limit-order exchange (`evaluate_parlour_seppi_intermarket_liquidity_competition`).
///
/// Reference: Parlour, C. A., & Seppi, D. J. (2003), "Liquidity-based competition for order flow,"
/// *Review of Financial Studies* 16(2), 301–343.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourSeppiLiquidityCompetitionSpec<S: Real> {
    /// Specialist price-improvement and last-mover cost advantage $\Delta c_{\text{spec}} > 0$ (e.g., `0.18`).
    pub specialist_cost_advantage: S,
    /// Pure electronic limit order book queue depth $D_{\text{LOB}} > 0$ (e.g., `1.45`).
    pub electronic_lob_depth: S,
    /// Order-routing friction / preferencing cost $\kappa_{\text{route}} > 0$ (e.g., `0.08`).
    pub routing_friction_cost: S,
    /// Institutional large-order arrival probability $\pi_{\text{large}} \in (0.05, 0.95)$ (e.g., `0.36`).
    pub large_order_arrival_share: S,
}

/// Output metrics for [`evaluate_parlour_seppi_intermarket_liquidity_competition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParlourSeppiLiquidityCompetitionMetrics<S: Real> {
    /// Equilibrium market-order flow share routed to the hybrid specialist venue.
    pub hybrid_specialist_market_share: S,
    /// Cream-skimming adverse impact on pure limit-order-book fill probability.
    pub lob_fill_rate_attenuation: S,
    /// Consolidated effective half-spread across competing venues.
    pub competing_venue_effective_spread: S,
    /// Intermarket competition welfare / liquidity improvement index.
    pub intermarket_liquidity_index: S,
}

/// Evaluates the Parlour & Seppi (2003) model of liquidity-based intermarket competition
/// between a pure electronic limit order book and a hybrid specialist exchange, quantifying
/// how specialist price-improvement ("cream-skimming") alters limit order queues and market shares.
#[inline]
pub fn evaluate_parlour_seppi_intermarket_liquidity_competition<S: Real>(
    spec: &ParlourSeppiLiquidityCompetitionSpec<S>,
) -> ParlourSeppiLiquidityCompetitionMetrics<S> {
    let adv_s = spec.specialist_cost_advantage.max_val(S::from_f64(0.01));
    let d_lob = spec.electronic_lob_depth.max_val(S::from_f64(0.10));
    let k_rt = spec.routing_friction_cost.max_val(S::from_f64(0.005));
    let pi_lg = spec
        .large_order_arrival_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    let spec_pull = adv_s * (S::one() + S::from_f64(0.6) * pi_lg);
    let lob_pull = S::from_f64(0.25) * d_lob + k_rt;
    let m_hybrid = spec_pull / (spec_pull + lob_pull);
    let fill_atten = m_hybrid * (S::one() - S::from_f64(0.3) * pi_lg);
    let eff_spread = S::from_f64(0.35) / (d_lob + S::from_f64(2.0) * adv_s)
        + S::from_f64(0.4) * k_rt * (S::one() + pi_lg);
    let liq_idx = (d_lob + S::from_f64(1.8) * adv_s) / (S::one() + eff_spread);

    ParlourSeppiLiquidityCompetitionMetrics {
        hybrid_specialist_market_share: m_hybrid,
        lob_fill_rate_attenuation: fill_atten,
        competing_venue_effective_spread: eff_spread,
        intermarket_liquidity_index: liq_idx,
    }
}

/// Input specification for the Harris (1994) minimum price variation (tick size),
/// discrete bid-ask spread floor, and quotation depth model (`evaluate_harris_minimum_tick_size_discrete_spread_depth`).
///
/// Reference: Harris, L. E. (1994), "Minimum price variations, discrete bid-ask spreads,
/// and quotation sizes," *Review of Financial Studies* 7(1), 149–178.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarrisMinimumTickSpreadSpec<S: Real> {
    /// Minimum discrete price tick size $\Delta_{\text{tick}} > 0$ (in dollars, e.g., `0.01`).
    pub minimum_tick_size: S,
    /// Latent continuous-market equilibrium bid-ask spread $S_{\text{latent}} > 0$ (in dollars, e.g., `0.014`).
    pub latent_continuous_spread: S,
    /// Stock price level $P_0 > 0$ (in dollars, e.g., `24.0`).
    pub stock_price_level: S,
    /// Time-priority rent / market-making queue competition elasticity $\eta_{\text{depth}} > 0$ (e.g., `1.35`).
    pub queue_depth_elasticity: S,
}

/// Output metrics for [`evaluate_harris_minimum_tick_size_discrete_spread_depth`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarrisMinimumTickSpreadMetrics<S: Real> {
    /// Probability that the minimum one-tick spread constraint is strictly binding.
    pub binding_one_tick_probability: S,
    /// Expected discrete quoted bid-ask spread in basis points.
    pub expected_discrete_spread_bps: S,
    /// Displayed top-of-book quotation depth multiplier induced by tick-size rent.
    pub displayed_depth_multiplier: S,
    /// Net small-order vs large-order liquidity quality score.
    pub tick_regime_liquidity_score: S,
}

/// Evaluates the Harris (1994) discrete tick-size microstructure model, showing how a binding
/// minimum price variation floors the bid-ask spread while subsidizing displayed top-of-book
/// queue depth via time-priority economic rents.
#[inline]
pub fn evaluate_harris_minimum_tick_size_discrete_spread_depth<S: Real>(
    spec: &HarrisMinimumTickSpreadSpec<S>,
) -> HarrisMinimumTickSpreadMetrics<S> {
    let tick = positive_or(spec.minimum_tick_size, 1e-4);
    let s_lat = positive_or(spec.latent_continuous_spread, 1e-4);
    let p0 = positive_or(spec.stock_price_level, 1.);
    let eta = spec.queue_depth_elasticity.max_val(S::zero());

    let z_bind = (tick - s_lat) / (S::from_f64(0.45) * s_lat);
    let p_bind = z_bind.norm_cdf();

    let diff = s_lat - tick;
    let radius = ql_math::scaled_math::hypot(diff, tick * 0.15_f64.sqrt());
    let s_disc = tick + (diff * 0.5 + radius * 0.5);
    let spread_bps = s_disc / p0 * 10_000.;

    let tick_rent = tick / s_lat;
    let depth_mult = S::one() + eta * p_bind * tick_rent;
    let liq_score = depth_mult / (S::one() + S::from_f64(0.10) * spread_bps);

    HarrisMinimumTickSpreadMetrics {
        binding_one_tick_probability: p_bind,
        expected_discrete_spread_bps: spread_bps,
        displayed_depth_multiplier: depth_mult,
        tick_regime_liquidity_score: liq_score,
    }
}
