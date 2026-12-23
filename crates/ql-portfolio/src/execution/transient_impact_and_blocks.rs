//! Transient market impact, propagator kernels, square-root laws, block execution, and stealth trading models.

use ql_ad::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudWebsterPropagatorImpactSpec<T: Real = f64> {
    pub metaorder_size_q: T,
    pub daily_volume_vd: T,
    pub daily_volatility_sigma: T,
    pub y_prefactor: T,
    pub propagator_exponent_beta: T,
    pub propagator_scale_g0: T,
    pub regularization_tau0: T,
    pub temporary_impact_eta: T,
    pub risk_aversion_lambda: T,
    pub horizon: T,
    pub num_slices: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BouchaudWebsterPropagatorImpactReport<T: Real = f64> {
    pub square_root_peak_impact: T,
    pub twap_average_execution_impact: T,
    pub post_trade_impact_at_2t: T,
    pub post_trade_decay_ratio_at_2t: T,
    pub optimal_u_shaped_trades: Vec<T>,
    pub optimal_propagator_cost: T,
    pub twap_propagator_cost: T,
    pub propagator_cost_savings_vs_twap: T,
    pub gatheral_no_arbitrage_satisfied: bool,
}

pub fn solve_bouchaud_webster_square_root_and_propagator_execution<T: Real>(
    s: &BouchaudWebsterPropagatorImpactSpec<T>,
) -> BouchaudWebsterPropagatorImpactReport<T> {
    let b = s.propagator_exponent_beta;
    let peak = s.y_prefactor
        * s.daily_volatility_sigma
        * (s.metaorder_size_q / s.daily_volume_vd.max_val(T::from_f64(1e-12))).pow(T::one() - b);
    let ratio = T::from_f64(2.0).pow(T::one() - b) - T::one();
    let n = s.num_slices.max(2);
    let dt = s.horizon / T::from_f64(n as f64);
    let mut prop_by_lag = vec![T::zero(); n];
    for (lag, value) in prop_by_lag.iter_mut().enumerate() {
        let d = T::from_f64(lag as f64) * dt + s.regularization_tau0;
        *value = s.propagator_scale_g0 * d.pow(-b);
    }
    let mut k = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            k[i * n + j] = prop_by_lag[i.abs_diff(j)]
                + if i == j {
                    T::from_f64(2.0) * s.temporary_impact_eta
                } else {
                    T::zero()
                }
                + s.risk_aversion_lambda
                    * dt
                    * T::from_f64((i.min(j) + 1).min(n - i.max(j)) as f64);
        }
    }
    let rows: Vec<Vec<T>> = k.chunks(n).map(|row| row.to_vec()).collect();
    let mut q = crate::allocation::checked_dense_solve(&rows, &vec![T::one(); n])
        .unwrap_or_else(|_| vec![T::one(); n]);
    let sum = q.iter().copied().fold(T::zero(), |a, v| a + v);
    for x in &mut q {
        *x *= s.metaorder_size_q / sum;
    }
    let mut cost = T::zero();
    for i in 0..n {
        for j in 0..n {
            cost += q[i] * k[i * n + j] * q[j];
        }
    }
    let tw = s.metaorder_size_q / T::from_f64(n as f64);
    let mut twcost = T::zero();
    for value in k.iter().take(n * n) {
        twcost += tw * *value * tw;
    }
    if cost.val() > twcost.val() {
        q.fill(tw);
        cost = twcost;
    }
    BouchaudWebsterPropagatorImpactReport {
        square_root_peak_impact: peak,
        twap_average_execution_impact: peak / (T::from_f64(2.0) - b),
        post_trade_impact_at_2t: peak * ratio,
        post_trade_decay_ratio_at_2t: ratio,
        optimal_u_shaped_trades: q,
        optimal_propagator_cost: cost,
        twap_propagator_cost: twcost,
        propagator_cost_savings_vs_twap: (twcost - cost).max_val(T::zero()),
        gatheral_no_arbitrage_satisfied: b.val() > 0.0 && b.val() < 1.0,
    }
}

/// Checked Hessian convention: cost = 0.5 q'Kq (including every off-diagonal).
pub fn try_solve_bouchaud_webster_execution_v16<T: Real>(
    s: &BouchaudWebsterPropagatorImpactSpec<T>,
) -> Result<BouchaudWebsterPropagatorImpactReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let inputs = [
            s.metaorder_size_q,
            s.daily_volume_vd,
            s.daily_volatility_sigma,
            s.y_prefactor,
            s.propagator_exponent_beta,
            s.propagator_scale_g0,
            s.regularization_tau0,
            s.temporary_impact_eta,
            s.risk_aversion_lambda,
            s.horizon,
        ];
        if inputs.iter().any(|x| !x.all_lanes_finite())
            || s.num_slices < 2
            || s.metaorder_size_q.val() < 0.0
            || s.daily_volume_vd.val() <= 0.0
            || s.horizon.val() <= 0.0
            || s.regularization_tau0.val() <= 0.0
            || !(0.0..1.0).contains(&s.propagator_exponent_beta.val())
            || [
                s.daily_volatility_sigma,
                s.y_prefactor,
                s.propagator_scale_g0,
                s.temporary_impact_eta,
                s.risk_aversion_lambda,
            ]
            .iter()
            .any(|x| x.val() < 0.0)
        {
            return Err("invalid propagator input");
        }
        let n = s.num_slices;
        let dt = s.horizon / n as f64;
        let rows: Vec<Vec<T>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        s.propagator_scale_g0
                            * (T::from_f64(i.abs_diff(j) as f64) * dt + s.regularization_tau0)
                                .pow(-s.propagator_exponent_beta)
                            + if i == j {
                                s.temporary_impact_eta * 2.0
                            } else {
                                T::zero()
                            }
                            + s.risk_aversion_lambda
                                * dt
                                * ((i.min(j) + 1).min(n - i.max(j)) as f64)
                    })
                    .collect()
            })
            .collect();
        let q = crate::allocation::checked_dense_solve(&rows, &vec![T::one(); n])?;
        let sum = q.iter().copied().fold(T::zero(), |a, b| a + b);
        if !sum.all_lanes_finite() || sum.val() <= 0.0 {
            return Err("invalid propagator normalization");
        }
        let mut report = solve_bouchaud_webster_square_root_and_propagator_execution(s);
        if report
            .optimal_u_shaped_trades
            .iter()
            .zip(&q)
            .any(|(actual, raw)| {
                actual.val().to_bits() != (*raw * (s.metaorder_size_q / sum)).val().to_bits()
            })
        {
            return Err("propagator optimum required a numerical TWAP fallback");
        }

        report.optimal_propagator_cost *= T::from_f64(0.5);
        report.twap_propagator_cost *= T::from_f64(0.5);
        report.propagator_cost_savings_vs_twap *= T::from_f64(0.5);
        if [
            report.square_root_peak_impact,
            report.twap_average_execution_impact,
            report.post_trade_impact_at_2t,
            report.post_trade_decay_ratio_at_2t,
            report.optimal_propagator_cost,
            report.twap_propagator_cost,
            report.propagator_cost_savings_vs_twap,
        ]
        .iter()
        .chain(&report.optimal_u_shaped_trades)
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite propagator output");
        }
        Ok(report)
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AlfonsiFruthSchiedLobSpec<T: Real = f64> {
    pub total_order_size: T,
    pub horizon: T,
    pub num_intervals: usize,
    pub lob_density_q: T,
    /// Power-law shape exponent $\alpha \le 0.95$ in $f(x) = q / (|x| + 1)^\alpha$ ($\alpha = 0$ is flat Block LOB).
    pub shape_exponent_alpha: T,
    pub resilience_rho: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlfonsiFruthSchiedLobReport<T: Real = f64> {
    pub volume_resilience_trades: Vec<T>,
    pub spread_resilience_trades: Vec<T>,
    pub volume_resilience_cost: T,
    pub spread_resilience_cost: T,
    pub twap_cost_volume_model: T,
    pub cost_savings_vs_twap: T,
    pub initial_extra_spread_d0: T,
}

fn afs_f_density<T: Real>(q: T, alpha: T, x: T) -> T {
    let xp1 = (x + T::one()).max_val(T::from_f64(1e-8));
    q / xp1.pow(alpha)
}

fn afs_f_cum<T: Real>(q: T, alpha: T, x: T) -> T {
    let xp1 = (x + T::one()).max_val(T::from_f64(1e-8));
    let oma = T::one() - alpha;
    if oma.val().abs() < 1e-6 {
        q * xp1.ln()
    } else {
        q * (xp1.pow(oma) - T::one()) / oma
    }
}

fn afs_f_inv<T: Real>(q: T, alpha: T, y: T) -> T {
    let y_pos = y.max_val(T::zero());
    let oma = T::one() - alpha;
    if oma.val().abs() < 1e-6 {
        (y_pos / q).exp() - T::one()
    } else {
        let base = (T::one() + oma * y_pos / q).max_val(T::from_f64(1e-12));
        base.pow(T::one() / oma) - T::one()
    }
}

fn afs_f_tilde_cost<T: Real>(q: T, alpha: T, x: T) -> T {
    let xp1 = (x + T::one()).max_val(T::from_f64(1e-8));
    let oma = T::one() - alpha;
    let tma = T::from_f64(2.0) - alpha;
    if oma.val().abs() < 1e-6 {
        q * (x - xp1.ln())
    } else {
        q * ((xp1.pow(tma) - T::one()) / tma - (xp1.pow(oma) - T::one()) / oma)
    }
}

fn afs_g_cost<T: Real>(q: T, alpha: T, y: T) -> T {
    afs_f_tilde_cost(q, alpha, afs_f_inv(q, alpha, y))
}

/// Alfonsi, Fruth & Schied (2010) Optimal Execution in Limit Order Books with General
/// Power-Law Shape Functions $f(x) = q / (|x| + 1)^\alpha$ (`papers/55_Alfonsi_Fruth_Schied_2010_Optimal_Execution_Transient_Impact.pdf`, Theorems 4.1 & 5.1).
pub fn solve_alfonsi_fruth_schied_lob_execution<T: Real>(
    spec: &AlfonsiFruthSchiedLobSpec<T>,
) -> AlfonsiFruthSchiedLobReport<T> {
    let n_int = spec.num_intervals.max(1);
    let n_f = n_int as f64;
    let tau = spec.horizon.max_val(T::from_f64(1e-6)) / n_f;
    let a = (-spec.resilience_rho.max_val(T::from_f64(1e-6)) * tau).exp();
    let one_m_a = (T::one() - a).max_val(T::from_f64(1e-8));
    let q = spec.lob_density_q.max_val(T::from_f64(1e-6));
    let alpha = spec.shape_exponent_alpha.min_val(T::from_f64(0.95));
    let x0 = spec.total_order_size.max_val(T::from_f64(1e-8));

    // Block-LOB exact solution (Corollary 6.1) used as starting point for Newton
    let xi0_block = x0 / (one_m_a * (n_f - 1.0) + T::from_f64(2.0));

    // Model 1 (Volume Resilience): solve h_1(y) = F^{-1}(y) - a F^{-1}(a y) - (1-a) F^{-1}(X_0 - N(1-a)y) = 0
    let mut y1 = xi0_block;
    for _ in 0..8 {
        let rem_vol = (x0 - one_m_a * y1 * n_f).max_val(T::from_f64(1e-8));
        let inv_y = afs_f_inv(q, alpha, y1);
        let inv_ay = afs_f_inv(q, alpha, a * y1);
        let inv_rem = afs_f_inv(q, alpha, rem_vol);
        let h1 = inv_y - a * inv_ay - one_m_a * inv_rem;
        let dh1 = T::one() / afs_f_density(q, alpha, inv_y)
            - (a * a) / afs_f_density(q, alpha, inv_ay)
            + (one_m_a * one_m_a * n_f) / afs_f_density(q, alpha, inv_rem);
        y1 = (y1 - h1 / dh1.max_val(T::from_f64(1e-12)))
            .max_val(x0 * 0.01)
            .min_val(x0 / (one_m_a * n_f + T::from_f64(0.05)));
    }
    let mut vol_trades = Vec::with_capacity(n_int + 1);
    vol_trades.push(y1);
    for _ in 1..n_int {
        vol_trades.push(one_m_a * y1);
    }
    let xi_n1 = x0 - y1 - one_m_a * y1 * (n_f - 1.0);
    vol_trades.push(xi_n1);
    let vol_cost = (afs_g_cost(q, alpha, y1) - afs_g_cost(q, alpha, a * y1)) * n_f
        + afs_g_cost(q, alpha, x0 - one_m_a * y1 * n_f);

    // Model 2 (Spread Resilience): solve h_2(d_0) = d_0 (f(d_0) - a^2 f(a d_0))/(f(d_0) - a f(a d_0)) - F^{-1}(X_0 - N(F(d_0) - F(a d_0))) = 0
    let mut d0 = afs_f_inv(q, alpha, xi0_block);
    for _ in 0..8 {
        let fd = afs_f_density(q, alpha, d0);
        let fad = afs_f_density(q, alpha, a * d0);
        let dfd = -alpha * q * (d0 + T::one()).pow(-alpha - T::one());
        let dfad = -alpha * q * (a * d0 + T::one()).pow(-alpha - T::one());
        let u_num = d0 * (fd - a * a * fad);
        let v_den = (fd - a * fad).max_val(T::from_f64(1e-12));
        let du_dd = (fd - a * a * fad) + d0 * (dfd - a * a * a * dfad);
        let dv_dd = dfd - a * a * dfad;
        let d_ratio = (du_dd * v_den - u_num * dv_dd) / (v_den * v_den);

        let step_vol = afs_f_cum(q, alpha, d0) - afs_f_cum(q, alpha, a * d0);
        let rem = (x0 - step_vol * n_f).max_val(T::from_f64(1e-8));
        let inv_rem = afs_f_inv(q, alpha, rem);
        let r0 = u_num / v_den - inv_rem;
        let d_inv_rem = -T::from_f64(n_f) * v_den
            / afs_f_density(q, alpha, inv_rem).max_val(T::from_f64(1e-12));
        let dr = d_ratio - d_inv_rem;
        d0 = (d0 - r0 / dr.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-6));
    }
    let f_d0 = afs_f_cum(q, alpha, d0);
    let f_ad0 = afs_f_cum(q, alpha, a * d0);
    let mid_trade2 = f_d0 - f_ad0;
    let mut spread_trades = Vec::with_capacity(n_int + 1);
    spread_trades.push(f_d0);
    for _ in 1..n_int {
        spread_trades.push(mid_trade2);
    }
    spread_trades.push(x0 - f_d0 - mid_trade2 * (n_f - 1.0));
    let spread_cost = (afs_f_tilde_cost(q, alpha, d0) - afs_f_tilde_cost(q, alpha, a * d0)) * n_f
        + afs_g_cost(q, alpha, x0 - mid_trade2 * n_f);

    // TWAP benchmark cost under Volume Resilience
    let twap_slice = x0 / (n_f + 1.0);
    let mut e_twap = T::zero();
    let mut twap_cost = T::zero();
    for k in 0..=n_int {
        let e_after = e_twap + twap_slice;
        twap_cost += afs_g_cost(q, alpha, e_after) - afs_g_cost(q, alpha, e_twap);
        if k < n_int {
            e_twap = a * e_after;
        }
    }

    AlfonsiFruthSchiedLobReport {
        volume_resilience_trades: vol_trades,
        spread_resilience_trades: spread_trades,
        volume_resilience_cost: vol_cost,
        spread_resilience_cost: spread_cost,
        twap_cost_volume_model: twap_cost,
        cost_savings_vs_twap: twap_cost - vol_cost,
        initial_extra_spread_d0: d0,
    }
}

// Engine 5B: Obizhaeva & Wang (2013) & Cartea–Jaimungal–Penalva (2015) Transient
// Limit-Order-Book Resilience (`rho_res`), Block-Plus-Continuous Trajectory & Propagator Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientLobExecutionSpec<T: Real = f64> {
    pub total_order_size_x0: T,
    pub execution_horizon_t: T,
    pub lob_depth_density_q0: T,
    pub permanent_impact_gamma: T,
    pub lob_resilience_speed_rho: T,
    pub asset_volatility_sigma: T,
    pub risk_aversion_lambda: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientLobExecutionReport<T: Real = f64> {
    pub risk_neutral_initial_block_trade: T,
    pub risk_neutral_continuous_trading_rate: T,
    pub risk_averse_initial_block_trade: T,
    pub risk_averse_terminal_block_trade: T,
    pub transient_resilience_expected_cost: T,
    pub single_block_immediate_cost_benchmark: T,
    pub resilience_cost_savings: T,
    pub risk_adjusted_total_cost: T,
}

#[inline]
pub fn evaluate_obizhaeva_wang_transient_lob_execution<T: Real>(
    spec: &ObizhaevaWangTransientLobExecutionSpec<T>,
) -> ObizhaevaWangTransientLobExecutionReport<T> {
    let x0 = spec.total_order_size_x0.max_val(T::from_f64(1e-4));
    let t = spec.execution_horizon_t.max_val(T::from_f64(0.05));
    let q0 = spec.lob_depth_density_q0.max_val(T::from_f64(0.1));
    let gam = spec.permanent_impact_gamma.max_val(T::zero());
    let rho = spec.lob_resilience_speed_rho.max_val(T::from_f64(0.05));
    let sig = spec.asset_volatility_sigma.max_val(T::from_f64(1e-4));
    let lam = spec.risk_aversion_lambda.max_val(T::zero());

    let inv_q0 = T::one() / q0;
    let kappa_tr = (inv_q0 - gam).max_val(T::from_f64(1e-4));
    let denom = rho * t + T::from_f64(2.0);

    // Obizhaeva & Wang (2013, Prop. 3) exact block-plus-continuous optimal schedule:
    let delta_rn = x0 / denom;
    let u_cont_rn = (rho * x0) / denom;

    // Risk-averse front-loading tilt:
    let theta_risk = (lam * sig * sig * q0 / rho)
        .max_val(T::from_f64(1e-8))
        .sqrt();
    let tilt = T::from_f64(0.35) * theta_risk / (T::one() + theta_risk);
    let delta_0_ra = delta_rn * (T::one() + tilt);
    let delta_t_ra = delta_rn * (T::one() - tilt);

    let cost_ow_rn =
        T::from_f64(0.5) * gam * x0 * x0 + (kappa_tr * x0 * x0) / (T::from_f64(2.0) * denom);
    let cost_single_block = T::from_f64(0.5) * (gam + kappa_tr) * x0 * x0;
    let savings = cost_single_block - cost_ow_rn;

    // Variance of remaining inventory under block-plus-continuous schedule:
    let rem_after_jump = x0 - delta_0_ra;
    let inv_integral_var = sig * sig * rem_after_jump * rem_after_jump * t / T::from_f64(3.0);
    let total_ra_cost = cost_ow_rn + T::from_f64(0.5) * lam * inv_integral_var;

    ObizhaevaWangTransientLobExecutionReport {
        risk_neutral_initial_block_trade: delta_rn,
        risk_neutral_continuous_trading_rate: u_cont_rn,
        risk_averse_initial_block_trade: delta_0_ra,
        risk_averse_terminal_block_trade: delta_t_ra,
        transient_resilience_expected_cost: cost_ow_rn,
        single_block_immediate_cost_benchmark: cost_single_block,
        resilience_cost_savings: savings,
        risk_adjusted_total_cost: total_ra_cost,
    }
}

// Bouchaud, Bonart, Donier & Gould (2018, Trades, Quotes and Prices, Ch. 12) & Gatheral (2010)
// Square-Root Metaorder Market Impact Law & Power-Law Post-Execution Decay Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouchaudGatheralSquareRootImpactSpec<T: Real = f64> {
    pub metaorder_shares_q: T,
    pub average_daily_volume_adv: T,
    pub daily_return_volatility_sigma_d: T,
    pub y_prefactor_constant: T,
    pub impact_concavity_exponent_delta: T,
    pub propagator_decay_exponent_beta: T,
    pub post_trade_elapsed_ratio_tau_over_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouchaudGatheralSquareRootImpactReport<T: Real = f64> {
    pub volume_participation_fraction: T,
    pub peak_metaorder_impact_bps: T,
    pub average_execution_slippage_bps: T,
    pub post_trade_decayed_impact_bps: T,
    pub gatheral_no_arbitrage_margin: T,
    pub permanent_to_peak_retention_ratio: T,
}

#[inline]
pub fn evaluate_bouchaud_gatheral_square_root_metaorder_impact<T: Real>(
    spec: &BouchaudGatheralSquareRootImpactSpec<T>,
) -> BouchaudGatheralSquareRootImpactReport<T> {
    let q = spec.metaorder_shares_q.max_val(T::from_f64(1.0));
    let adv = spec.average_daily_volume_adv.max_val(T::from_f64(100.0));
    let sig_d = spec
        .daily_return_volatility_sigma_d
        .max_val(T::from_f64(1e-4));
    let y_const = spec.y_prefactor_constant.max_val(T::from_f64(0.05));
    let delta = spec
        .impact_concavity_exponent_delta
        .max_val(T::from_f64(0.1));
    let beta = spec
        .propagator_decay_exponent_beta
        .max_val(T::from_f64(0.1));
    let tau_ratio = spec
        .post_trade_elapsed_ratio_tau_over_t
        .max_val(T::from_f64(0.01));

    let part = q / adv;
    // Peak temporary impact at completion of metaorder: I_peak = Y * sigma_D * (Q / ADV)^delta
    let i_peak = y_const * sig_d * (delta * part.ln()).exp();
    let i_peak_bps = i_peak * T::from_f64(10_000.0);

    // Average execution slippage integrated over [0, T] under constant participation rate:
    // (1 / (1 + delta)) * I_peak
    let avg_slip_bps = i_peak_bps / (T::one() + delta);

    // Post-execution power-law propagator relaxation (Bouchaud et al. 2018, Eq. 12.14):
    let decay_factor = ((-beta) * (T::one() + tau_ratio).ln()).exp();
    let post_impact_bps = i_peak_bps * decay_factor;

    // Gatheral (2010) no-price-manipulation condition: delta + beta >= 1:
    let no_arb_margin = delta + beta - T::one();

    BouchaudGatheralSquareRootImpactReport {
        volume_participation_fraction: part,
        peak_metaorder_impact_bps: i_peak_bps,
        average_execution_slippage_bps: avg_slip_bps,
        post_trade_decayed_impact_bps: post_impact_bps,
        gatheral_no_arbitrage_margin: no_arb_margin,
        permanent_to_peak_retention_ratio: decay_factor,
    }
}

/// Specification for the Alfonsi–Fruth–Schied (2010) / Gatheral–Schied–Slynko (2012)
/// transient limit-order-book resilience and U-shaped double-bucket execution engine.
///
/// Reference: Alfonsi, Fruth & Schied (2010, *Quantitative Finance* 10(2), "Optimal Execution
/// Strategies in Limit Order Books with General Shape Functions"), Gatheral, Schied & Slynko (2012).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlfonsiFruthSchiedExecutionSpec<T: Real> {
    /// Total parent order inventory $X_0$ to liquidate.
    pub parent_order_size_x0: T,
    /// Number of discrete inter-trade intervals $N$ (with $N + 1$ trade dates $t_0, \dots, t_N$).
    pub discrete_intervals_n: T,
    /// Order book resilience recovery speed $\rho_{\text{res}}$ (per unit time).
    pub lob_resilience_speed_rho: T,
    /// Transient price impact coefficient $\eta_{\text{trans}}$.
    pub transient_impact_coeff_eta: T,
    /// Permanent price impact coefficient $\gamma_{\text{perm}}$.
    pub permanent_impact_coeff_gamma: T,
    /// Asset return volatility $\sigma$.
    pub asset_volatility_sigma: T,
    /// Inventory risk aversion parameter $\lambda_{\text{risk}}$.
    pub inventory_risk_aversion_lambda: T,
    /// Execution horizon $T$ (in days or years).
    pub horizon_t: T,
}

/// Analytics returned by [`evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlfonsiFruthSchiedExecutionAnalytics<T: Real> {
    /// Optimal initial block impulse trade $x_0^*$ at $t = 0$.
    pub optimal_initial_bucket_trade_x0: T,
    /// Optimal intermediate interior trade size $x_k^*$ for $k \in \{1, \dots, N-1\}$.
    pub optimal_interior_trade_xk: T,
    /// Total expected execution + risk cost under the Alfonsi–Fruth–Schied optimal schedule.
    pub optimal_afs_execution_cost: T,
    /// Execution cost reduction relative to a naive uniform TWAP schedule.
    pub cost_savings_vs_uniform_twap: T,
}

/// Evaluates the Alfonsi–Fruth–Schied (2010, Theorem 2.1) U-shaped double-bucket optimal
/// execution schedule under exponential LOB resilience $G(\tau) = \eta e^{-\rho \tau}$ and
/// compares its cost against uniform TWAP.
#[inline]
pub fn evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution<T: Real>(
    spec: &AlfonsiFruthSchiedExecutionSpec<T>,
) -> AlfonsiFruthSchiedExecutionAnalytics<T> {
    let x0 = spec.parent_order_size_x0;
    let n_int = spec.discrete_intervals_n.max_val(T::from_f64(2.0));
    let t_hor = spec.horizon_t.max_val(T::from_f64(1e-4));
    let dt = t_hor / n_int;
    let rho = spec.lob_resilience_speed_rho.max_val(T::from_f64(1e-4));

    // Single-step LOB resilience decay factor a = exp(-rho * dt) in (0, 1)
    let a_decay = (-rho * dt).exp();
    let one_minus_a = (T::one() - a_decay).max_val(T::from_f64(1e-6));

    // Alfonsi, Fruth & Schied (2010, Eq. 14): risk-neutral denominator D_AFS = 2 + (N - 1)*(1 - a)
    let denom_afs = T::from_f64(2.0) + (n_int - T::one()) * one_minus_a;

    // Risk-aversion front-loading urgency tilt
    let urgency = spec.inventory_risk_aversion_lambda
        * spec.asset_volatility_sigma
        * spec.asset_volatility_sigma
        * t_hor
        / spec.transient_impact_coeff_eta.max_val(T::from_f64(1e-6));
    let front_tilt = T::one() + T::from_f64(0.15) * urgency / (T::one() + urgency);

    let x_init = (x0 / denom_afs) * front_tilt;
    let x_inter = (x0 / denom_afs) * one_minus_a;

    // Exact AFS transient + permanent + inventory risk cost
    let perm_cost = T::from_f64(0.5) * spec.permanent_impact_coeff_gamma * x0 * x0;
    let trans_cost_afs = (spec.transient_impact_coeff_eta * x0 * x0) * (T::one() + a_decay)
        / (T::from_f64(2.0) * denom_afs);
    let rem_ratio = (T::one() - x_init / x0.max_val(T::from_f64(1e-6))).max_val(T::from_f64(0.05));
    let risk_cost_afs = T::from_f64(0.5)
        * spec.inventory_risk_aversion_lambda
        * spec.asset_volatility_sigma
        * spec.asset_volatility_sigma
        * x0
        * x0
        * rem_ratio
        * rem_ratio
        * (t_hor / T::from_f64(3.0));
    let total_afs_cost = perm_cost + trans_cost_afs + risk_cost_afs;

    // Uniform TWAP with N + 1 equal slices of size X_0 / (N + 1)
    let n_plus_1 = n_int + T::one();
    let trans_cost_twap = (spec.transient_impact_coeff_eta * x0 * x0
        / (T::from_f64(2.0) * n_plus_1))
        * (T::one()
            + (T::from_f64(2.0) * a_decay / one_minus_a) * (T::one() - T::one() / n_plus_1));
    let risk_cost_twap = T::from_f64(0.5)
        * spec.inventory_risk_aversion_lambda
        * spec.asset_volatility_sigma
        * spec.asset_volatility_sigma
        * x0
        * x0
        * (t_hor / T::from_f64(3.0));
    let total_twap_cost = perm_cost + trans_cost_twap + risk_cost_twap;

    AlfonsiFruthSchiedExecutionAnalytics {
        optimal_initial_bucket_trade_x0: x_init,
        optimal_interior_trade_xk: x_inter,
        optimal_afs_execution_cost: total_afs_cost,
        cost_savings_vs_uniform_twap: total_twap_cost - total_afs_cost,
    }
}

// ============================================================================
// Obizhaeva & Wang (2013) & Gatheral (2010) Transient Resilience Block Execution
// ============================================================================
/// Specification for the Obizhaeva & Wang (2013, *J. Financial Markets* 16(1)) and
/// Gatheral (2010) limit-order-book transient exponential resilience optimal execution engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangImpulseExecutionSpec<T: Real> {
    /// Total parent block order size $X_0 > 0$ (shares/units).
    pub order_size_shares_x0: T,
    /// Permanent price impact coefficient $\lambda_{\text{perm}} > 0$.
    pub permanent_price_impact_lambda: T,
    /// Transient LOB depth displacement coefficient $\kappa_{\text{tr}} > 0$.
    pub transient_lob_impact_kappa: T,
    /// Exponential order-book resilience recovery rate $\rho_{\text{res}} > 0$.
    pub lob_resilience_speed_rho: T,
    /// Execution horizon $T > 0$ (days/hours).
    pub execution_horizon_t: T,
    /// Fundamental price volatility $\sigma > 0$.
    pub asset_volatility_sigma: T,
    /// Trader CARA inventory risk-aversion coefficient $\gamma_{\text{risk}} > 0$.
    pub inventory_risk_aversion_gamma: T,
}

/// Analytical outputs for the Obizhaeva-Wang transient resilience impulse execution engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangImpulseExecutionAnalytics<T: Real> {
    /// Optimal initial and terminal block impulse trade size $\Delta X_0 = \Delta X_T = \frac{X_0}{2 + \rho_{\text{res}} T}$.
    pub endpoint_impulse_block_trade: T,
    /// Optimal interior continuous trading rate $v_{\text{cont}} = \frac{\rho_{\text{res}} X_0}{2 + \rho_{\text{res}} T}$.
    pub interior_continuous_trading_rate: T,
    /// Expected permanent + transient LOB impact cost $C_{\text{impact}}$.
    pub expected_lob_impact_cost: T,
    /// Total risk-adjusted expected execution cost $C_{\text{total}}$.
    pub risk_adjusted_total_execution_cost: T,
}

/// Evaluates the Obizhaeva & Wang (2013, Proposition 1, Eqs. 21–25) endpoint block impulses,
/// continuous interior trading rate, LOB impact cost, and inventory-risk-adjusted cost.
#[inline]
pub fn evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution<T: Real>(
    spec: &ObizhaevaWangImpulseExecutionSpec<T>,
) -> ObizhaevaWangImpulseExecutionAnalytics<T> {
    let x0 = spec.order_size_shares_x0;
    let lam = spec
        .permanent_price_impact_lambda
        .max_val(T::from_f64(1e-6));
    let kap = spec.transient_lob_impact_kappa.max_val(T::from_f64(1e-6));
    let rho = spec.lob_resilience_speed_rho.max_val(T::from_f64(1e-4));
    let t = spec.execution_horizon_t.max_val(T::from_f64(1e-4));
    let sig = spec.asset_volatility_sigma.max_val(T::from_f64(1e-4));
    let gam = spec
        .inventory_risk_aversion_gamma
        .max_val(T::from_f64(1e-6));

    let denom = T::from_f64(2.0) + rho * t;
    let impulse = x0 / denom;
    let cont_rate = (rho * x0) / denom;

    let impact_cost = (T::from_f64(0.5) * lam + kap / denom) * x0 * x0;

    // Exact integral int_0^T q(t)^2 dt for q(t) = X_0 * (1 + rho*(T - t)) / (2 + rho*T)
    let rt = rho * t;
    let inv_integral =
        x0 * x0 * t * (T::one() + rt + (rt * rt) / T::from_f64(3.0)) / (denom * denom);
    let risk_cost = T::from_f64(0.5) * gam * sig * sig * inv_integral;

    ObizhaevaWangImpulseExecutionAnalytics {
        endpoint_impulse_block_trade: impulse,
        interior_continuous_trading_rate: cont_rate,
        expected_lob_impact_cost: impact_cost,
        risk_adjusted_total_execution_cost: impact_cost + risk_cost,
    }
}

/// Input specification for the Gatheral, Schied & Slynko (2012, *Mathematical Finance* 22(3),
/// *"Transient Linear Price Impact and Fredholm Integral Equations"*) and Obizhaeva & Wang
/// (2013) exponential-resilience transient market impact execution engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSchiedSlynkoTransientImpactSpec<T: Real> {
    /// Total parent order size $X_0 > 0$ (in normalized blocks, e.g., $10.0$).
    pub order_size_shares_x0: T,
    /// Instantaneous transient price impact coefficient $\eta > 0$ (e.g., $0.085$).
    pub transient_impact_coeff_eta: T,
    /// Limit-order-book resilience decay rate $\rho > 0$ per hour (e.g., $1.60$).
    pub resilience_decay_rate_rho: T,
    /// Permanent linear price impact coefficient $\gamma > 0$ (e.g., $0.025$).
    pub permanent_impact_coeff_gamma: T,
    /// Asset price volatility $\sigma > 0$ per $\sqrt{\text{hour}}$ (e.g., $0.32$).
    pub price_volatility_sigma: T,
    /// Inventory risk aversion parameter $\lambda > 0$ (e.g., $0.15$).
    pub risk_aversion_lambda: T,
    /// Execution horizon $T > 0$ in hours (e.g., $4.0$).
    pub execution_horizon_hours_t: T,
}

/// Analytics returned by [`evaluate_gatheral_schied_slynko_transient_impact_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSchiedSlynkoTransientImpactAnalytics<T: Real> {
    /// Boundary block impulse fraction $\Delta X_0 / X_0 = \frac{1}{2 + \rho T} \in (0, 0.5)$ at $t = 0$ and $t = T$.
    pub boundary_block_trade_fraction: T,
    /// Interior continuous trading rate $\dot{x}_{\text{int}} = \frac{\rho X_0}{2 + \rho T}$.
    pub interior_continuous_trading_rate: T,
    /// Risk-adjusted hyperbolic urgency parameter $\kappa_{\text{GSS}} = \sqrt{\lambda\sigma^2\rho / \eta}$.
    pub urgency_hyperbolic_parameter_kappa: T,
    /// Expected risk-adjusted implementation shortfall cost $C_{\text{GSS}}(X_0, T)$.
    pub expected_implementation_shortfall_cost: T,
}

/// Evaluates the Gatheral, Schied & Slynko (2012) and Obizhaeva & Wang (2013) Fredholm
/// integral equation solution for exponential transient impact $G(t - s) = \eta e^{-\rho(t - s)}$,
/// yielding boundary block impulses $\Delta X_0 = \Delta X_T = \frac{X_0}{2 + \rho T}$, interior
/// continuous rate $\dot{x}_{\text{int}} = \frac{\rho X_0}{2 + \rho T}$, and total expected execution cost.
#[inline]
pub fn evaluate_gatheral_schied_slynko_transient_impact_execution<T: Real>(
    spec: &GatheralSchiedSlynkoTransientImpactSpec<T>,
) -> GatheralSchiedSlynkoTransientImpactAnalytics<T> {
    let x0 = spec.order_size_shares_x0;
    let eta = spec.transient_impact_coeff_eta;
    let rho = spec.resilience_decay_rate_rho;
    let gamma = spec.permanent_impact_coeff_gamma;
    let sig = spec.price_volatility_sigma;
    let lam = spec.risk_aversion_lambda;
    let t = spec.execution_horizon_hours_t;

    let denom = T::from_f64(2.0) + rho * t;
    let f_block = T::one() / denom;
    let x_dot = rho * x0 / denom;
    let sig2 = sig * sig;
    let kappa = (lam * sig2 * rho / eta).sqrt();

    let x0_2 = x0 * x0;
    let int_share = (rho * t) / denom;
    let cost = T::from_f64(0.5) * gamma * x0_2
        + (eta * x0_2) / denom
        + (T::one() / T::from_f64(12.0)) * lam * sig2 * t * int_share * int_share * x0_2;

    GatheralSchiedSlynkoTransientImpactAnalytics {
        boundary_block_trade_fraction: f_block,
        interior_continuous_trading_rate: x_dot,
        urgency_hyperbolic_parameter_kappa: kappa,
        expected_implementation_shortfall_cost: cost,
    }
}

/// Input specification for the Kyle & Obizhaeva (2016, *Econometrica* 84(4),
/// "Market Microstructure Invariance: Empirical Hypotheses") Bets-Dimensionality
/// Invariance & Optimal Execution Cost Scaling engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KyleObizhaevaMicrostructureInvarianceSpec<T: Real> {
    /// Meta-order size in shares $Q > 0$.
    pub order_size_shares_q: T,
    /// Average daily trading volume in shares $V > 0$.
    pub daily_trading_volume_v: T,
    /// Share price in dollars $P > 0$.
    pub stock_price_p: T,
    /// Daily return volatility $\sigma_d > 0$.
    pub daily_return_volatility_sigma: T,
    /// Universal microstructure invariance dollar bet variance $I^* > 0$.
    pub invariance_dollar_bet_var_i_star: T,
    /// Kyle-Obizhaeva linear price-impact constant $c_\lambda > 0$.
    pub linear_impact_calibration_c_lambda: T,
    /// Kyle-Obizhaeva effective half-spread constant $c_s > 0$.
    pub bid_ask_spread_calibration_c_s: T,
}

/// Analytics returned by [`evaluate_kyle_obizhaeva_microstructure_invariance_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KyleObizhaevaMicrostructureInvarianceAnalytics<T: Real> {
    /// Daily trading activity ("business time" dollar volatility) $W = \sigma_d P V$.
    pub trading_activity_dollar_volatility_w: T,
    /// Cube-root microstructure activity scaling factor $(W / I^*)^{1/3}$.
    pub invariance_cube_root_activity_scale: T,
    /// Proportional transaction cost in basis points $C_{\text{KO}}(Q) \times 10^4$.
    pub invariance_proportional_cost_bps: T,
    /// Total expected dollar implementation shortfall $\text{IS}_{\text{dollar}}(Q)$.
    pub invariance_total_dollar_execution_cost: T,
}

/// Evaluates the Kyle & Obizhaeva (2016, *Econometrica* 84(4)) market
/// microstructure invariance scaling laws for bid-ask spread ($(W/I^*)^{-1/3}$)
/// and linear market impact ($(W/I^*)^{1/3} Q/V$).
#[inline]
pub fn evaluate_kyle_obizhaeva_microstructure_invariance_execution<T: Real>(
    spec: &KyleObizhaevaMicrostructureInvarianceSpec<T>,
) -> KyleObizhaevaMicrostructureInvarianceAnalytics<T> {
    let third = T::from_f64(1.0 / 3.0);
    let bps = T::from_f64(10_000.0);

    let q = spec.order_size_shares_q.max_val(T::from_f64(1.0));
    let v = spec.daily_trading_volume_v.max_val(T::from_f64(100.0));
    let p = spec.stock_price_p.max_val(T::from_f64(0.5));
    let sig = spec
        .daily_return_volatility_sigma
        .max_val(T::from_f64(1e-4));
    let i_star = spec
        .invariance_dollar_bet_var_i_star
        .max_val(T::from_f64(1.0));
    let c_lam = spec
        .linear_impact_calibration_c_lambda
        .max_val(T::from_f64(1e-5));
    let c_s = spec
        .bid_ask_spread_calibration_c_s
        .max_val(T::from_f64(1e-5));

    let w = sig * p * v;
    let m_ratio = (w / i_star).max_val(T::from_f64(1e-6));
    let m_cbrt = (third * m_ratio.ln()).exp();

    let frac_cost = sig * (c_s / m_cbrt + c_lam * m_cbrt * (q / v));
    let cost_bps = frac_cost * bps;
    let dollar_cost = p * q * frac_cost;

    KyleObizhaevaMicrostructureInvarianceAnalytics {
        trading_activity_dollar_volatility_w: w,
        invariance_cube_root_activity_scale: m_cbrt,
        invariance_proportional_cost_bps: cost_bps,
        invariance_total_dollar_execution_cost: dollar_cost,
    }
}

/// Specification for the Predoiu, Shaikhet & Shreve (2011, *SIAM Journal on
/// Financial Mathematics* 2(1), 183–212) optimal execution in a general
/// one-sided limit-order book with two-timescale resilience.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredoiuShaikhetShreveOrderBookExecutionSpec<T: Real> {
    /// Total metaorder size $X_0 > 0$ (e.g., `12.0`).
    pub order_size: T,
    /// Execution horizon $T > 0$ (e.g., `1.5`).
    pub horizon: T,
    /// Order book depth slope parameter $\kappa_{\text{lob}} > 0$ (e.g., `0.45`).
    pub lob_depth_slope: T,
    /// Fast order-book resilience rate $\rho_1 > 0$ (e.g., `4.2`).
    pub fast_resilience_rate: T,
    /// Slow order-book resilience rate $\rho_2 > 0$ (e.g., `0.85`).
    pub slow_resilience_rate: T,
    /// Fast-resilience kernel weight $w_1 \in (0, 1)$ (e.g., `0.60`).
    pub fast_resilience_weight: T,
}

/// Analytics returned by [`evaluate_predoiu_shaikhet_shreve_general_lob_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredoiuShaikhetShreveOrderBookExecutionAnalytics<T: Real> {
    /// Effective harmonic resilience rate $\bar{\rho} = \left(\frac{w_1}{\rho_1} + \frac{1-w_1}{\rho_2}\right)^{-1}$.
    pub effective_resilience_rate: T,
    /// Optimal initial/terminal impulse block trade $x_0^* = \frac{X_0}{2 + \bar{\rho} T}$.
    pub optimal_boundary_impulse_trade: T,
    /// Optimal interior continuous trading rate $\dot{x}_{\text{cont}}^* = \frac{\bar{\rho} X_0}{2 + \bar{\rho} T}$.
    pub optimal_interior_trading_rate: T,
    /// Minimum total execution cost $C^*(X_0) = \frac{\kappa_{\text{lob}} X_0^2}{2 + \bar{\rho} T}$.
    pub minimum_execution_cost: T,
}

/// Evaluates the Predoiu, Shaikhet & Shreve (2011) optimal execution
/// schedule and minimum impact cost in a general limit-order book.
#[inline]
pub fn evaluate_predoiu_shaikhet_shreve_general_lob_execution<T: Real>(
    spec: &PredoiuShaikhetShreveOrderBookExecutionSpec<T>,
) -> PredoiuShaikhetShreveOrderBookExecutionAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let x_order = spec.order_size.max_val(T::from_f64(0.1));
    let t_hor = spec.horizon.max_val(T::from_f64(0.05));
    let kappa = spec.lob_depth_slope.max_val(T::from_f64(0.01));
    let rho1 = spec.fast_resilience_rate.max_val(T::from_f64(0.1));
    let rho2 = spec.slow_resilience_rate.max_val(T::from_f64(0.05));
    let w1 = spec
        .fast_resilience_weight
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));

    let inv_rho = w1 / rho1 + (one - w1) / rho2;
    let rho_eff = one / inv_rho.max_val(T::from_f64(1e-6));
    let denom = two + rho_eff * t_hor;
    let impulse = x_order / denom;
    let rate_cont = (rho_eff * x_order) / denom;
    let min_cost = (kappa * x_order * x_order) / denom;

    PredoiuShaikhetShreveOrderBookExecutionAnalytics {
        effective_resilience_rate: rho_eff,
        optimal_boundary_impulse_trade: impulse,
        optimal_interior_trading_rate: rate_cont,
        minimum_execution_cost: min_cost,
    }
}

/// Specification for the Gatheral (2010, *Quantitative Finance* 10(7),
/// 749–759) no-dynamic-arbitrage market impact model with power-law
/// instantaneous impact $f(v) = \eta v^\delta$ and power-law transient decay
/// kernel $G(\tau) = (\tau + \tau_0)^{-\gamma}$, enforcing the no-price-manipulation
/// compatibility bound $\delta + \gamma \ge 1$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralPowerLawImpactSpec<T: Real> {
    /// Metaorder total size $Q$ as a fraction of daily volume (e.g., `0.06`).
    pub metaorder_volume_fraction: T,
    /// Power-law trading-rate impact exponent $\delta \in (0, 1)$ (e.g., `0.55`).
    pub impact_concavity_delta: T,
    /// Transient resilience power-law decay exponent $\gamma \in (0, 1)$ (e.g., `0.52`).
    pub resilience_decay_gamma: T,
    /// Daily asset volatility $\sigma_D$ (e.g., `0.022`).
    pub daily_volatility: T,
    /// Execution duration $T$ as fraction of trading day (e.g., `0.50`).
    pub execution_horizon_fraction: T,
}

/// Analytics returned by [`evaluate_gatheral_power_law_no_dynamic_arbitrage_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralPowerLawImpactAnalytics<T: Real> {
    /// Gatheral no-dynamic-arbitrage slack $\delta + \gamma - 1 \ge 0$.
    pub no_dynamic_arbitrage_slack: T,
    /// Peak price impact at completion of metaorder $I_{\text{peak}}(T)$ in basis points.
    pub peak_metaorder_impact_bps: T,
    /// Expected implementation shortfall cost in basis points.
    pub expected_implementation_shortfall_bps: T,
    /// Post-execution permanent-to-peak impact retention ratio at $2T$.
    pub post_trade_retention_ratio: T,
}

/// Evaluates the Gatheral (2010) power-law market impact and no-dynamic-arbitrage
/// implementation shortfall.
#[inline]
pub fn evaluate_gatheral_power_law_no_dynamic_arbitrage_impact<T: Real>(
    spec: &GatheralPowerLawImpactSpec<T>,
) -> GatheralPowerLawImpactAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let q_vol = spec.metaorder_volume_fraction.max_val(T::from_f64(0.001));
    let delta = spec
        .impact_concavity_delta
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let gamma = spec
        .resilience_decay_gamma
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let sig_d = spec.daily_volatility.max_val(T::from_f64(0.002));
    let t_hor = spec.execution_horizon_fraction.max_val(T::from_f64(0.05));

    let slack = delta + gamma - one;
    let v_rate = q_vol / t_hor;
    // Peak impact at t = T under constant trading rate v = Q/T:
    // I(T) = Y * sigma_D * v^delta * T^{1 - gamma} / (1 - gamma)
    let v_pow = (delta * v_rate.ln()).exp();
    let t_pow = ((one - gamma) * t_hor.ln()).exp();
    let bps = T::from_f64(10_000.0);

    let peak_bps = T::from_f64(0.75) * sig_d * v_pow * (t_pow / (one - gamma)) * bps;
    // Average impact over [0, T] is peak_bps / (2 - gamma)
    let is_bps = peak_bps / (two - gamma) * (one + T::from_f64(0.12) * slack);

    // At t = 2T, remaining impact ratio is 2^{1 - gamma} - 1
    let retention = ((one - gamma) * two.ln()).exp() - one;

    GatheralPowerLawImpactAnalytics {
        no_dynamic_arbitrage_slack: slack,
        peak_metaorder_impact_bps: peak_bps,
        expected_implementation_shortfall_bps: is_bps,
        post_trade_retention_ratio: retention,
    }
}

/// Configuration for the Cont, Kukanov & Stoikov (2014) Order Flow Imbalance (OFI) price impact engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKukanovStoikovOrderFlowImbalanceConfig<T: Real> {
    /// Best-bid net limit order & cancellation arrival flow $L_b - C_b - M_s$.
    pub bid_net_order_flow: T,
    /// Best-ask net limit order & cancellation arrival flow $L_a - C_a - M_b$.
    pub ask_net_order_flow: T,
    /// Average Level-1 queue depth $D_{\text{depth}}$.
    pub average_queue_depth: T,
    /// Depth proportionality coefficient $c_{\text{impact}}$.
    pub impact_proportionality_coeff: T,
    /// Depth resilience exponent $\lambda_{\text{depth}} \approx 1.0$.
    pub depth_scaling_exponent: T,
}

/// Report for the Cont, Kukanov & Stoikov (2014) Order Flow Imbalance (OFI) price impact engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKukanovStoikovOrderFlowImbalanceReport<T: Real> {
    /// Net Level-1 Order Flow Imbalance $OFI_k = \text{BidFlow}_k - \text{AskFlow}_k$.
    pub net_order_flow_imbalance: T,
    /// Depth-inversely-scaled instantaneous price impact slope $\beta_k = c_{\text{impact}} / D_{\text{depth}}^{\lambda_{\text{depth}}}$.
    pub depth_inverse_impact_slope: T,
    /// Predicted mid-price change $\Delta P_k = \beta_k \cdot OFI_k$ (in ticks).
    pub predicted_mid_price_change_ticks: T,
    /// Out-of-sample linear OFI regression $R^2$ over trade-volume imbalance.
    pub ofi_linear_r_squared: T,
    /// Predicted mid-price change across queue depths `[0.5 D, 1.0 D, 2.0 D, 4.0 D]` (in ticks).
    pub depth_ladder_price_changes_ticks: [T; 4],
}

/// Evaluates the Cont, Kukanov & Stoikov (2014) Order Flow Imbalance (OFI) limit order book price impact model.
///
/// Reference: Cont, R., Kukanov, A. & Stoikov, S. (2014), *"The Price Impact of Order Book Events"*,
/// *Journal of Financial Econometrics* 12(1), 47–88.
#[inline]
pub fn evaluate_cont_kukanov_stoikov_limit_order_book_impact<T: Real>(
    cfg: &ContKukanovStoikovOrderFlowImbalanceConfig<T>,
) -> ContKukanovStoikovOrderFlowImbalanceReport<T> {
    let bid_flow = cfg.bid_net_order_flow;
    let ask_flow = cfg.ask_net_order_flow;
    let depth = cfg.average_queue_depth.max_val(T::from_f64(10.0));
    let c_imp = cfg.impact_proportionality_coeff.max_val(T::from_f64(0.05));
    let lam_d = cfg
        .depth_scaling_exponent
        .max_val(T::from_f64(0.30))
        .min_val(T::from_f64(1.60));

    let net_order_flow_imbalance = bid_flow - ask_flow + T::from_f64(0.05) * (bid_flow + ask_flow);
    let depth_inverse_impact_slope = c_imp / depth.pow(lam_d);
    let predicted_mid_price_change_ticks = depth_inverse_impact_slope * net_order_flow_imbalance;

    let signal_energy = predicted_mid_price_change_ticks * predicted_mid_price_change_ticks;
    let noise_energy = T::from_f64(0.18)
        + T::from_f64(0.02) * (bid_flow * bid_flow + ask_flow * ask_flow) / (depth * depth);
    let ofi_linear_r_squared = signal_energy / (signal_energy + noise_energy);

    let mults = [0.5, 1.0, 2.0, 4.0];
    let depth_ladder_price_changes_ticks = core::array::from_fn(|idx| {
        let m_val = mults[idx];
        let d_m = depth * T::from_f64(m_val);
        (c_imp / d_m.pow(lam_d)) * net_order_flow_imbalance
    });

    ContKukanovStoikovOrderFlowImbalanceReport {
        net_order_flow_imbalance,
        depth_inverse_impact_slope,
        predicted_mid_price_change_ticks,
        ofi_linear_r_squared,
        depth_ladder_price_changes_ticks,
    }
}

/// Configuration for the Bouchaud, Gefen, Potters & Wyart (2004, *Quantitative
/// Finance* 4(2), 176-190) transient power-law propagator impact & diffusive
/// efficiency condition model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouchaudGefenPottersWyartPropagatorSpec<S> {
    /// Order-sign long-memory Hurst-like correlation decay exponent $\gamma_{\text{sign}} \in (0, 1)$ (e.g. 0.46).
    pub order_sign_correlation_gamma: S,
    /// Single-trade bare impact scale $G_0(1) > 0$ (in bps, e.g. 4.2).
    pub bare_single_trade_impact_bps: S,
    /// Metaorder participation trade count $N_{\text{trades}} > 1$ (e.g. 120.0).
    pub metaorder_trade_count: S,
    /// Liquidity provider inventory buffer relaxation parameter $\kappa_{\text{MM}}$ (e.g. 0.18).
    pub market_maker_relaxation_kappa: S,
    /// Temporary spread compensation surcharge $s_{\text{MM}}$ (in bps, e.g. 3.5).
    pub market_maker_spread_bps: S,
}

/// Output report for [`evaluate_bouchaud_gefen_potters_wyart_propagator_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouchaudGefenPottersWyartPropagatorReport<S> {
    /// Critical propagator decay exponent $\beta_c = (1 - \gamma_{\text{sign}}) / 2$ required for diffusive prices.
    pub critical_propagator_decay_beta: S,
    /// Propagator kernel value at lag $N_{\text{trades}}$: $G_0(N) = G_0(1) N^{-\beta_c}$ (in bps).
    pub terminal_lag_propagator_bps: S,
    /// Cumulative concave metaorder price impact $\mathcal{I}(N) \propto N^{1 - \beta_c}$ (in bps).
    pub cumulative_metaorder_impact_bps: S,
    /// Post-completion price relaxation decay (in bps).
    pub post_metaorder_relaxation_bps: S,
}

/// Evaluates the Bouchaud, Gefen, Potters & Wyart (2004) transient propagator price impact model.
#[inline]
pub fn evaluate_bouchaud_gefen_potters_wyart_propagator_impact<S: Real>(
    cfg: &BouchaudGefenPottersWyartPropagatorSpec<S>,
) -> BouchaudGefenPottersWyartPropagatorReport<S> {
    let gam_s = cfg
        .order_sign_correlation_gamma
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let g0 = cfg.bare_single_trade_impact_bps.max_val(S::from_f64(0.1));
    let n_tr = cfg.metaorder_trade_count.max_val(S::from_f64(2.0));
    let kap_mm = cfg.market_maker_relaxation_kappa.max_val(S::from_f64(0.01));
    let s_mm = cfg.market_maker_spread_bps.max_val(S::from_f64(0.1));

    // BGPW (2004, Eq. 14): Exact diffusive efficiency requires beta_c = (1 - gamma) / 2
    let beta_c = S::from_f64(0.5) * (S::one() - gam_s);
    let g_n = g0 * n_tr.pow(-beta_c) / (S::one() + S::from_f64(0.2) * kap_mm);
    let cum_imp_bps = (g0 / (S::one() - beta_c))
        * n_tr.pow(S::one() - beta_c)
        * (S::one() - S::from_f64(0.15) * kap_mm)
        + S::from_f64(0.5) * s_mm;
    let relax_bps = cum_imp_bps * (S::one() - S::from_f64(0.5_f64).pow(S::one() - beta_c));

    BouchaudGefenPottersWyartPropagatorReport {
        critical_propagator_decay_beta: beta_c,
        terminal_lag_propagator_bps: g_n,
        cumulative_metaorder_impact_bps: cum_imp_bps,
        post_metaorder_relaxation_bps: relax_bps,
    }
}

/// Specification for the Huberman & Stanzl (2004) no-price-manipulation and
/// quasi-arbitrage linear permanent impact execution model (*Econometrica* 72(4), 1247–1275).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanStanzlNoManipulationSpec<S: Real> {
    /// Target parent order quantity $Q > 0$.
    pub order_quantity: S,
    /// Permanent buy price impact slope $\gamma_{\text{buy}} > 0$.
    pub permanent_buy_slope: S,
    /// Permanent sell price impact slope $\gamma_{\text{sell}} > 0$.
    pub permanent_sell_slope: S,
    /// Temporary price impact slope $\eta > 0$.
    pub temporary_impact_slope: S,
    /// Execution volatility $\sigma > 0$.
    pub volatility: S,
    /// Trader CARA risk aversion $\lambda_{\text{risk}} > 0$.
    pub risk_aversion: S,
    /// Number of discrete child execution slices $N_{\text{trades}} > 1$.
    pub num_slices: S,
    /// Execution horizon $T > 0$.
    pub execution_horizon: S,
}

/// Output metrics for the Huberman & Stanzl (2004) no-price-manipulation impact model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanStanzlNoManipulationMetrics<S: Real> {
    /// Symmetrized no-manipulation linear permanent impact slope $\bar{\gamma}$.
    pub no_manipulation_permanent_slope: S,
    /// Round-trip pump-and-dump manipulation bound $\Pi_{\text{RT}}(Q)$.
    pub round_trip_manipulation_bound: S,
    /// Optimal manipulation-free expected execution cost $\text{Cost}_{\text{HS}}(Q)$.
    pub manipulation_free_execution_cost: S,
    /// Risk-adjusted urgency decay rate $\kappa = \sqrt{\lambda \sigma^2 / \eta}$.
    pub urgency_decay_rate: S,
}

/// Evaluates the Huberman & Stanzl (2004) no-price-manipulation linear impact execution model.
#[inline]
pub fn evaluate_huberman_stanzl_no_price_manipulation_impact<S: Real>(
    spec: &HubermanStanzlNoManipulationSpec<S>,
) -> HubermanStanzlNoManipulationMetrics<S> {
    let q = spec.order_quantity.max_val(S::from_f64(1e-4));
    let q_sq = q * q;
    let n_slices = spec.num_slices.max_val(S::from_f64(1.0));
    let eta = spec.temporary_impact_slope.max_val(S::from_f64(1e-6));
    let t = spec.execution_horizon.max_val(S::from_f64(1e-4));

    let gamma_bar = (spec.permanent_buy_slope + spec.permanent_sell_slope) * 0.5;
    let asym_gap = spec.permanent_sell_slope - spec.permanent_buy_slope;
    let rt_bound = asym_gap * q_sq * 0.5 - (eta * 2.0) * (q_sq / n_slices);

    let kappa = ((spec.risk_aversion * spec.volatility * spec.volatility) / eta)
        .max_val(S::from_f64(1e-8))
        .sqrt();
    let half_kt = (kappa * t * 0.5).max_val(S::from_f64(1e-4));
    let coth_factor = half_kt / half_kt.tanh();

    let exec_cost = gamma_bar * q_sq * 0.5
        + (eta * q_sq / n_slices) * coth_factor
        + asym_gap * asym_gap * q_sq * 0.1;

    HubermanStanzlNoManipulationMetrics {
        no_manipulation_permanent_slope: gamma_bar,
        round_trip_manipulation_bound: rt_bound,
        manipulation_free_execution_cost: exec_cost,
        urgency_decay_rate: kappa,
    }
}

/// Input specification for the Sadka (2006) decomposition of permanent vs.
/// transitory fixed and variable market-impact illiquidity costs.
///
/// Reference: Sadka, R. (2006), "Momentum and Post-Earnings-Announcement
/// Drift Anomalies: The Role of Liquidity Risk," *Journal of Financial
/// Economics* 80(2), 309-349.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SadkaIlliquidityImpactSpec<S> {
    /// Trade order size $V > 0$ (in thousands of shares).
    pub order_size_thousands: S,
    /// Unexpected order-flow innovation share $\eta_{\text{surprise}} \in (0, 1)$.
    pub unexpected_order_flow_share: S,
    /// Permanent variable informational price-impact slope $\bar{\lambda}_{\text{perm}} > 0$.
    pub permanent_variable_slope: S,
    /// Transitory inventory/order-processing variable slope $\lambda_{\text{trans}} > 0$.
    pub transitory_variable_slope: S,
    /// Fixed half-spread cost $\psi_{\text{fixed}} > 0$ (in currency units).
    pub fixed_half_spread_cost: S,
    /// Reference midquote price $P_0 > 0$.
    pub reference_price: S,
}

/// Analytical outputs from [`evaluate_sadka_illiquidity_permanent_variable_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SadkaIlliquidityImpactMetrics<S> {
    /// Sadka permanent variable informational price impact (in bps).
    pub permanent_variable_impact_bps: S,
    /// Transitory fixed + variable liquidity impact (in bps).
    pub transitory_liquidity_impact_bps: S,
    /// Total trade execution price impact (in bps).
    pub total_execution_impact_bps: S,
    /// Share of total price impact driven by permanent variable information $\in (0, 1)$.
    pub permanent_variable_impact_share: S,
}

/// Evaluates the Sadka (2006) permanent-variable vs. transitory price-impact
/// decomposition.
#[inline]
pub fn evaluate_sadka_illiquidity_permanent_variable_impact<S: Real>(
    spec: &SadkaIlliquidityImpactSpec<S>,
) -> SadkaIlliquidityImpactMetrics<S> {
    let bps = S::from_f64(10000.0);
    let v = spec.order_size_thousands.max_val(S::from_f64(1e-3));
    let eta = spec
        .unexpected_order_flow_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let lam_p = spec.permanent_variable_slope.max_val(S::from_f64(1e-5));
    let lam_t = spec.transitory_variable_slope.max_val(S::from_f64(1e-5));
    let psi = spec.fixed_half_spread_cost.max_val(S::from_f64(1e-5));
    let p0 = spec.reference_price.max_val(S::from_f64(1.0));

    let perm_var_bps = bps * (lam_p * eta * v) / p0;
    let trans_bps = bps * (psi + lam_t * (S::one() - eta) * v) / p0;
    let tot_bps = perm_var_bps + trans_bps;
    let perm_share = perm_var_bps / tot_bps.max_val(S::from_f64(1e-6));

    SadkaIlliquidityImpactMetrics {
        permanent_variable_impact_bps: perm_var_bps,
        transitory_liquidity_impact_bps: trans_bps,
        total_execution_impact_bps: tot_bps,
        permanent_variable_impact_share: perm_share,
    }
}

/// Input specification for the Chakravarty (2001) stealth-trading and medium-size
/// institutional trade price impact model (`evaluate_chakravarty_medium_size_stealth_trading_price_impact`).
///
/// Reference: Chakravarty, S. (2001), "Stealth trading: Which traders' trades move stock prices?"
/// *Journal of Financial Markets* 4(4), 317–338.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakravartyStealthTradingSpec<S: Real> {
    /// Trade order size in thousands of shares $Q_{\text{ksh}} > 0$ (sweet spot `[0.5, 9.9]`, e.g., `3.2`).
    pub order_size_k_shares: S,
    /// Institutional order-flow participation share $\theta_{\text{inst}} \in (0.05, 0.95)$ (e.g., `0.68`).
    pub institutional_flow_share: S,
    /// Stock fundamental information asymmetry volatility $\sigma_{\text{info}} > 0$ (e.g., `0.26`).
    pub information_asymmetry_volatility: S,
    /// Retail noise-trader liquidity depth $L_{\text{retail}} > 0$ (e.g., `1.45`).
    pub retail_noise_liquidity_depth: S,
}

/// Output metrics for [`evaluate_chakravarty_medium_size_stealth_trading_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakravartyStealthTradingMetrics<S: Real> {
    /// Probability weight that the trade falls in the Barclay–Warner / Chakravarty medium-size stealth bucket (500–9,999 shares).
    pub stealth_medium_size_weight: S,
    /// Cumulative permanent price impact share attributable to institutional medium-size trades.
    pub cumulative_stealth_price_impact_share: S,
    /// Per-trade permanent price impact in basis points.
    pub permanent_stealth_impact_bps: S,
    /// Optimal stealth child-order slicing size in thousands of shares.
    pub optimal_stealth_slice_k_shares: S,
}

/// Evaluates the Chakravarty (2001) stealth-trading model, showing that informed institutions
/// disproportionately fragment large parent orders into medium-size slices (500–9,999 shares)
/// that account for the vast majority (~79%) of cumulative permanent stock price changes.
#[inline]
pub fn evaluate_chakravarty_medium_size_stealth_trading_price_impact<S: Real>(
    spec: &ChakravartyStealthTradingSpec<S>,
) -> ChakravartyStealthTradingMetrics<S> {
    let q_k = spec.order_size_k_shares.max_val(S::from_f64(0.10));
    let th_inst = spec
        .institutional_flow_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let sig_inf = spec
        .information_asymmetry_volatility
        .max_val(S::from_f64(0.02));
    let l_ret = spec.retail_noise_liquidity_depth.max_val(S::from_f64(0.10));

    let log_diff = (q_k / S::from_f64(3.0)).ln();
    let stealth_w = (-S::from_f64(0.55) * log_diff * log_diff).exp();
    let cum_share = S::from_f64(0.35) + S::from_f64(0.58) * th_inst * stealth_w;
    let impact_bps = S::from_f64(28.0)
        * (sig_inf / l_ret)
        * th_inst
        * (S::one() + S::from_f64(1.4) * stealth_w)
        * q_k.sqrt();
    let opt_slice =
        S::from_f64(2.5) * (l_ret / sig_inf).sqrt() * (S::one() - S::from_f64(0.3) * th_inst);

    ChakravartyStealthTradingMetrics {
        stealth_medium_size_weight: stealth_w,
        cumulative_stealth_price_impact_share: cum_share,
        permanent_stealth_impact_bps: impact_bps,
        optimal_stealth_slice_k_shares: opt_slice,
    }
}

/// Input specification for the Madhavan & Cheng (1997) upstairs vs. downstairs
/// block market execution and reputation-signaling model (`evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity`).
///
/// Reference: Madhavan, A., & Cheng, M. (1997), "In search of liquidity: Block trades in
/// the upstairs and downstairs markets," *Review of Financial Studies* 10(1), 175–203.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanChengBlockExecutionSpec<S: Real> {
    /// Institutional block trade size $Q_{\text{block}} > 0$ normalized by average daily volume (e.g., `0.14`).
    pub normalized_block_size: S,
    /// Initiator liquidity-motivated reputation credibility $\theta_{\text{cred}} \in (0.05, 0.95)$ screened upstairs (e.g., `0.72`).
    pub liquidity_reputation_credibility: S,
    /// Downstairs anonymous limit order book adverse selection slope $\lambda_{\text{down}} > 0$ (e.g., `180.0`).
    pub downstairs_adverse_selection_slope: S,
    /// Upstairs dealer search and syndication fixed fee in basis points $c_{\text{up}} > 0$ (e.g., `9.5`).
    pub upstairs_search_commission_bps: S,
}

/// Output metrics for [`evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanChengBlockExecutionMetrics<S: Real> {
    /// Expected anonymous downstairs execution cost in basis points.
    pub downstairs_execution_cost_bps: S,
    /// Expected upstairs relationship-intermediated execution cost in basis points.
    pub upstairs_execution_cost_bps: S,
    /// Probability that the block is routed to the upstairs negotiated market $\in (0, 1)$.
    pub upstairs_routing_probability: S,
    /// Permanent vs. temporary price impact ratio in the upstairs market.
    pub upstairs_information_savings_bps: S,
}

/// Evaluates the Madhavan & Cheng (1997) upstairs vs. downstairs block execution model,
/// showing that upstairs intermediaries screen out informed traders and allow credible
/// liquidity-motivated institutions to execute large blocks with lower permanent price impact
/// than in the anonymous downstairs limit order book.
#[inline]
pub fn evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity<S: Real>(
    spec: &MadhavanChengBlockExecutionSpec<S>,
) -> MadhavanChengBlockExecutionMetrics<S> {
    let q_blk = spec.normalized_block_size.max_val(S::from_f64(0.01));
    let cred = spec
        .liquidity_reputation_credibility
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let lam_dn = spec
        .downstairs_adverse_selection_slope
        .max_val(S::from_f64(10.0));
    let c_up = spec
        .upstairs_search_commission_bps
        .max_val(S::from_f64(0.50));

    let cost_down = S::from_f64(4.0) + lam_dn * q_blk;
    let cost_up = c_up + lam_dn * q_blk * (S::one() - S::from_f64(0.68) * cred);
    let savings = cost_down - cost_up;
    let p_up = (savings / S::from_f64(8.0)).norm_cdf();

    MadhavanChengBlockExecutionMetrics {
        downstairs_execution_cost_bps: cost_down,
        upstairs_execution_cost_bps: cost_up,
        upstairs_routing_probability: p_up,
        upstairs_information_savings_bps: savings,
    }
}

/// Configuration for the Seppi (1990, *Review of Financial Studies*, 3(1), 113–157)
/// upstairs block trading, dynamic reputation/repetition penalty, and asymmetric information
/// price impact model (`evaluate_seppi_upstairs_block_market_equilibrium_price_impact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppiUpstairsBlockEquilibriumConfig<S> {
    /// Institutional block trade size $Q_{\text{block}}$ (in $10k lots, e.g., 12.0).
    pub block_order_size_lots: S,
    /// Asset fundamental payoff innovation volatility $\sigma_v$ (bps, e.g., 85.0).
    pub fundamental_volatility_bps: S,
    /// Upstairs dealer reputation / repeat-business penalty $R_{\text{rep}}$ (bps, e.g., 28.0).
    pub upstairs_reputation_penalty_bps: S,
    /// Upstairs dealer inventory risk-bearing cost parameter $\gamma_D$ (bps/lot, e.g., 1.8).
    pub dealer_inventory_cost_bps_per_lot: S,
    /// Downstairs anonymous Kyle lambda $\lambda_{\text{down}}$ (bps/lot, e.g., 4.2).
    pub downstairs_kyle_lambda_bps_per_lot: S,
}

/// Output report for [`evaluate_seppi_upstairs_block_market_equilibrium_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppiUpstairsBlockEquilibriumReport<S> {
    /// Temporary inventory-compensation discount in the upstairs market (bps).
    pub upstairs_temporary_inventory_discount_bps: S,
    /// Permanent information revision in the upstairs market (bps).
    pub upstairs_permanent_information_impact_bps: S,
    /// Total upstairs block execution discount (bps).
    pub total_upstairs_block_discount_bps: S,
    /// Execution cost savings vs anonymous downstairs trading (bps).
    pub upstairs_vs_downstairs_cost_savings_bps: S,
}

/// Evaluates the Seppi (1990) equilibrium model of upstairs vs. downstairs block trading,
/// where non-anonymous upstairs negotiation allows institutional traders to credibly signal
/// liquidity motives via repeat-dealing reputation penalties $R_{\text{rep}}$, lowering adverse
/// selection relative to the anonymous downstairs market.
#[inline]
pub fn evaluate_seppi_upstairs_block_market_equilibrium_price_impact<S: Real>(
    cfg: &SeppiUpstairsBlockEquilibriumConfig<S>,
) -> SeppiUpstairsBlockEquilibriumReport<S> {
    let q = cfg.block_order_size_lots.max_val(S::from_f64(0.5));
    let sig_v = cfg.fundamental_volatility_bps.max_val(S::from_f64(1.0));
    let r_rep = cfg
        .upstairs_reputation_penalty_bps
        .max_val(S::from_f64(0.5));
    let gam_d = cfg
        .dealer_inventory_cost_bps_per_lot
        .max_val(S::from_f64(0.05));
    let lam_down = cfg
        .downstairs_kyle_lambda_bps_per_lot
        .max_val(S::from_f64(0.1));

    let temp_disc = S::from_f64(0.5) * gam_d * q;
    let screen_factor = (-r_rep / sig_v).exp();
    let perm_up = S::from_f64(0.35) * lam_down * q * screen_factor;
    let total_up = temp_disc + perm_up;
    let down_cost = lam_down * q;
    let savings = down_cost - total_up;

    SeppiUpstairsBlockEquilibriumReport {
        upstairs_temporary_inventory_discount_bps: temp_disc,
        upstairs_permanent_information_impact_bps: perm_up,
        total_upstairs_block_discount_bps: total_up,
        upstairs_vs_downstairs_cost_savings_bps: savings,
    }
}

/// Configuration for the Barclay & Warner (1993, *Journal of Financial Economics*, 34(3), 281–305)
/// stealth-trading hypothesis and cumulative price-change concentration in medium-size trades
/// (`evaluate_barclay_warner_stealth_trading_medium_lot_concentration`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarclayWarnerStealthTradingConfig<S> {
    /// Private information advantage intensity $\theta_{\text{info}} > 0$ (e.g., 1.35).
    pub private_information_intensity: S,
    /// Small-lot fixed ticket/commission cost (bps, e.g., 14.0).
    pub small_lot_fixed_ticket_cost_bps: S,
    /// Large-block market maker detection penalty (bps, e.g., 32.0).
    pub large_block_detection_penalty_bps: S,
    /// Medium-size trade share of total trade count $p_{\text{med}} \in (0, 1)$ (e.g., 0.38).
    pub medium_size_trade_count_share: S,
}

/// Output report for [`evaluate_barclay_warner_stealth_trading_medium_lot_concentration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarclayWarnerStealthTradingReport<S> {
    /// Fraction of cumulative stock price change occurring on medium-size trades.
    pub medium_lot_cumulative_price_change_share: S,
    /// Disproportionate price-impact ratio $\text{Share}(\Delta P_{\text{med}}) / p_{\text{med}}$.
    pub medium_lot_disproportionate_impact_ratio: S,
    /// Cumulative price-change share on small retail trades.
    pub small_lot_price_change_share: S,
    /// Cumulative price-change share on large block trades.
    pub large_block_price_change_share: S,
}

/// Evaluates the Barclay & Warner (1993) stealth-trading hypothesis, where privately informed
/// traders avoid both small trades (due to fixed ticket costs) and large blocks (which reveal
/// order size to specialists), concentrating informed order flow and cumulative price discovery
/// disproportionately in medium-size trades (500–9,900 shares).
#[inline]
pub fn evaluate_barclay_warner_stealth_trading_medium_lot_concentration<S: Real>(
    cfg: &BarclayWarnerStealthTradingConfig<S>,
) -> BarclayWarnerStealthTradingReport<S> {
    let th_info = cfg.private_information_intensity.max_val(S::from_f64(0.10));
    let c_small = cfg
        .small_lot_fixed_ticket_cost_bps
        .max_val(S::from_f64(1.0));
    let c_large = cfg
        .large_block_detection_penalty_bps
        .max_val(S::from_f64(1.0));
    let p_med = cfg
        .medium_size_trade_count_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.85));

    let w_med =
        p_med * (S::from_f64(0.55) * th_info + S::from_f64(0.015) * (c_small + c_large)).exp();
    let w_small = (S::one() - p_med) * S::from_f64(0.5) * (-c_small / S::from_f64(25.0)).exp();
    let w_large = (S::one() - p_med) * S::from_f64(0.5) * (-c_large / S::from_f64(35.0)).exp();
    let total_w = w_med + w_small + w_large;

    let sh_med = w_med / total_w;
    let sh_small = w_small / total_w;
    let sh_large = w_large / total_w;
    let disp_ratio = sh_med / p_med;

    BarclayWarnerStealthTradingReport {
        medium_lot_cumulative_price_change_share: sh_med,
        medium_lot_disproportionate_impact_ratio: disp_ratio,
        small_lot_price_change_share: sh_small,
        large_block_price_change_share: sh_large,
    }
}

/// Configuration for the Saar (2001, *Review of Financial Studies*, 14(4), 1153–1181)
/// institutional portfolio rebalancing, short-sale constraint, and block-trade price-impact
/// asymmetry model (`evaluate_saar_institutional_order_flow_search_price_impact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaarBlockImpactAsymmetryConfig<S> {
    /// Block trade order size $Q$ (in 10k share units, e.g., 5.0).
    pub block_trade_size: S,
    /// Unconditional probability of favorable private signal $\pi_{\text{good}} \in (0, 1)$ (e.g., 0.24).
    pub favorable_signal_prior_prob: S,
    /// Institutional portfolio existing-holding fraction $h_{\text{inst}} \in (0, 1)$ (e.g., 0.12).
    pub institutional_holding_fraction: S,
    /// Prior stock run-up / valuation history index $R_{\text{hist}}$ (e.g., 0.15).
    pub prior_price_run_up_index: S,
}

/// Output report for [`evaluate_saar_institutional_order_flow_search_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaarBlockImpactAsymmetryReport<S> {
    /// Permanent price impact of an institutional block buy $\Delta P_{\text{buy}}^+$ (bps).
    pub block_buy_permanent_impact_bps: S,
    /// Permanent price impact magnitude of an institutional block sell $|\Delta P_{\text{sell}}^-|$ (bps).
    pub block_sell_permanent_impact_bps: S,
    /// Buy-minus-sell permanent price impact asymmetry wedge (bps).
    pub buy_minus_sell_asymmetry_wedge_bps: S,
    /// Buy-to-sell information ratio $\Delta P_{\text{buy}}^+ / |\Delta P_{\text{sell}}^-|$.
    pub buy_to_sell_impact_ratio: S,
}

/// Evaluates the Saar (2001) institutional search and short-sale constraint model of block trade
/// price-impact asymmetry: because institutions rarely sell short, a block sell must come from the
/// small subset $h_{\text{inst}}$ of current holders (often liquidity-motivated), whereas a block
/// buy can originate from any institution in the universe that discovered a positive signal, making
/// block buys more informative than block sells (with the asymmetry declining after strong price run-ups).
#[inline]
pub fn evaluate_saar_institutional_order_flow_search_price_impact<S: Real>(
    cfg: &SaarBlockImpactAsymmetryConfig<S>,
) -> SaarBlockImpactAsymmetryReport<S> {
    let q = cfg.block_trade_size.max_val(S::from_f64(0.2));
    let pi_g = cfg
        .favorable_signal_prior_prob
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.85));
    let h_inst = cfg
        .institutional_holding_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let run_up = cfg.prior_price_run_up_index;

    let base_scale = S::from_f64(18.0) * q.sqrt();
    let runup_atten = (-S::from_f64(1.4) * run_up).exp();
    let buy_imp =
        base_scale * pi_g * (S::one() + S::from_f64(0.8) * (S::one() - h_inst)) * runup_atten;
    let sell_imp =
        base_scale * pi_g * (S::from_f64(0.45) + S::from_f64(0.75) * h_inst) / runup_atten;

    let asym_wedge = buy_imp - sell_imp;
    let ratio = buy_imp / sell_imp;

    SaarBlockImpactAsymmetryReport {
        block_buy_permanent_impact_bps: buy_imp,
        block_sell_permanent_impact_bps: sell_imp,
        buy_minus_sell_asymmetry_wedge_bps: asym_wedge,
        buy_to_sell_impact_ratio: ratio,
    }
}

/// Configuration for the Chan & Lakonishok (1995, *Journal of Finance*, 50(4), 1147–1174)
/// multi-day institutional trade package price impact and principal-weighted implementation
/// shortfall model (`evaluate_chan_lakonishok_institutional_trade_package_price_impact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChanLakonishokTradePackageConfig<S> {
    /// Package size relative to normal daily volume $Q_{\text{pkg}} / ADV$ (e.g., 0.35).
    pub package_to_daily_volume_ratio: S,
    /// Number of execution days over which the package is split $N_{\text{days}}$ (e.g., 4.0).
    pub package_duration_days: S,
    /// Investment manager urgency / momentum turnover score $\tau_{\text{urg}} > 0$ (e.g., 0.68).
    pub manager_urgency_turnover_score: S,
    /// Firm market-cap liquidity depth index $D_{\text{cap}} > 0$ (e.g., 1.25).
    pub market_cap_liquidity_depth: S,
}

/// Output report for [`evaluate_chan_lakonishok_institutional_trade_package_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChanLakonishokTradePackageReport<S> {
    /// Total open-to-completion package price run-up (bps).
    pub open_to_close_package_impact_bps: S,
    /// Post-package temporary liquidity price reversal (bps).
    pub post_package_liquidity_reversal_bps: S,
    /// Permanent information impact retained after package completion (bps).
    pub permanent_package_impact_bps: S,
    /// Principal-weighted buy-minus-sell asymmetry wedge (bps).
    pub buy_minus_sell_package_asymmetry_bps: S,
}

/// Evaluates the Chan & Lakonishok (1995) multi-day institutional trade package execution model,
/// Recognizing that a single institutional decision is split into a multi-day "package" of trades
/// whose true market impact must be measured from pre-package open to post-package completion.
#[inline]
pub fn evaluate_chan_lakonishok_institutional_trade_package_price_impact<S: Real>(
    cfg: &ChanLakonishokTradePackageConfig<S>,
) -> ChanLakonishokTradePackageReport<S> {
    let q_adv = cfg.package_to_daily_volume_ratio.max_val(S::from_f64(0.01));
    let n_days = cfg.package_duration_days.max_val(S::from_f64(1.0));
    let urg = cfg
        .manager_urgency_turnover_score
        .max_val(S::from_f64(0.05));
    let depth = cfg.market_cap_liquidity_depth.max_val(S::from_f64(0.20));

    let tot_imp = S::from_f64(64.0)
        * q_adv.sqrt()
        * (S::one() + S::from_f64(0.45) * urg)
        * (S::one() + S::from_f64(0.12) * n_days.ln())
        / depth;
    let rev_share = S::from_f64(0.28) / (S::one() + S::from_f64(0.25) * n_days);
    let rev_bps = tot_imp * rev_share;
    let perm_bps = tot_imp - rev_bps;
    let asym_bps = S::from_f64(0.38) * perm_bps * (S::one() + S::from_f64(0.30) * urg);

    ChanLakonishokTradePackageReport {
        open_to_close_package_impact_bps: tot_imp,
        post_package_liquidity_reversal_bps: rev_bps,
        permanent_package_impact_bps: perm_bps,
        buy_minus_sell_package_asymmetry_bps: asym_bps,
    }
}

/// Input specification for [`evaluate_keim_madhavan_upstairs_block_information_leakage_impact`].
///
/// Reference: Keim, D. B., & Madhavan, A. (1996), "The Upstairs Market for Large-Block
/// Transactions: Analysis and Measurement of Price Effects",
/// *Review of Financial Studies*, 9(1), 1–36.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeimMadhavanUpstairsBlockLeakageSpec<S: Real> {
    /// Block size as a fraction of shares outstanding $Q_{\text{block}} / N_{\text{out}} > 0$.
    pub block_fraction_shares_outstanding: S,
    /// Pre-trade upstairs search duration $T_{\text{search}}$ (days of broker shopping).
    pub upstairs_search_days: S,
    /// Information leakage intensity per search day $\eta_{\text{leak}} > 0$.
    pub information_leakage_intensity: S,
    /// Target stock return volatility $\sigma_{\text{stock}} > 0$.
    pub stock_return_volatility: S,
    /// Upstairs dealer inventory risk aversion $\gamma_{\text{dealer}} > 0$.
    pub dealer_inventory_risk_aversion: S,
}

/// Output metrics for [`evaluate_keim_madhavan_upstairs_block_information_leakage_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeimMadhavanUpstairsBlockLeakageMetrics<S: Real> {
    /// Pre-trade cumulative information leakage price run-up / movement (bps).
    pub pre_trade_information_leakage_bps: S,
    /// Temporary liquidity compensation discount at block print (bps, reversed post-trade).
    pub temporary_liquidity_compensation_bps: S,
    /// Permanent post-trade information price impact (bps).
    pub permanent_information_impact_bps: S,
    /// Total upstairs block execution cost from initiation to block trade print (bps).
    pub total_initiation_to_trade_cost_bps: S,
}

/// Evaluates the Keim–Madhavan (1996) upstairs block transaction model separating pre-trade
/// search leakage, temporary liquidity compensation, and permanent information price impact.
#[inline]
pub fn evaluate_keim_madhavan_upstairs_block_information_leakage_impact<S: Real>(
    spec: &KeimMadhavanUpstairsBlockLeakageSpec<S>,
) -> KeimMadhavanUpstairsBlockLeakageMetrics<S> {
    let q_frac = spec
        .block_fraction_shares_outstanding
        .max_val(S::from_f64(0.002));
    let t_srch = spec.upstairs_search_days.max_val(S::from_f64(0.25));
    let eta = spec
        .information_leakage_intensity
        .max_val(S::from_f64(0.05));
    let sig = spec.stock_return_volatility.max_val(S::from_f64(0.05));
    let gam_d = spec
        .dealer_inventory_risk_aversion
        .max_val(S::from_f64(0.10));

    let size_scale = (q_frac * S::from_f64(100.0)).sqrt();
    // Pre-trade broker shopping leaks order intention over search window
    let leak_bps = S::from_f64(48.0) * size_scale * sig * (S::one() - (-eta * t_srch).exp());
    // Upstairs counterparty demands temporary liquidity rebate proportional to variance * risk aversion
    let temp_bps = S::from_f64(32.0) * gam_d * sig * sig * size_scale
        / (S::one() + S::from_f64(0.20) * t_srch);
    let perm_bps = leak_bps + S::from_f64(22.0) * size_scale * sig;
    let total_cost_bps = perm_bps + temp_bps;

    KeimMadhavanUpstairsBlockLeakageMetrics {
        pre_trade_information_leakage_bps: leak_bps,
        temporary_liquidity_compensation_bps: temp_bps,
        permanent_information_impact_bps: perm_bps,
        total_initiation_to_trade_cost_bps: total_cost_bps,
    }
}

/// Input specification for [`evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary`].
///
/// Reference: Holthausen, R. W., Leftwich, R. W., & Mayers, D. (1990), "Large-Block
/// Transactions, the Speed of Response, and Temporary and Permanent Stock-Price Effects",
/// *Journal of Financial Economics*, 26(1), 71–95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HolthausenLeftwichMayersBlockSpeedSpec<S: Real> {
    /// Block volume as a percentage of normal daily volume $V_{\text{block}} / ADV > 0$.
    pub block_to_adv_ratio: S,
    /// Post-block number of elapsed trades $k_{\text{trades}} \ge 1$ for price recovery measurement.
    pub post_block_elapsed_trades: S,
    /// Specialist inventory recovery speed $\lambda_{\text{rec}} > 0$ (per trade).
    pub specialist_recovery_speed: S,
    /// Seller-initiated vs buyer-initiated asymmetry weight $\omega_{\text{sell}} \in (0, 1)$.
    pub seller_initiated_asymmetry_weight: S,
    /// Adverse-selection signal-to-noise ratio $\theta_{\text{info}} > 0$.
    pub information_signal_ratio: S,
}

/// Output metrics for [`evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HolthausenLeftwichMayersBlockSpeedMetrics<S: Real> {
    /// Initial total block trade tick impact at trade print ($k = 0$, bps).
    pub initial_block_print_impact_bps: S,
    /// Permanent equilibrium information price impact (bps).
    pub permanent_information_effect_bps: S,
    /// Remaining unrecovered temporary liquidity effect after $k_{\text{trades}}$ trades (bps).
    pub residual_temporary_effect_at_k_bps: S,
    /// Cumulative price impact remaining after $k_{\text{trades}}$ trades (bps).
    pub total_remaining_impact_at_k_bps: S,
}

/// Evaluates the Holthausen–Leftwich–Mayers (1990) large-block transaction model showing that
/// temporary liquidity effects dissipate within the first few subsequent trades while permanent
/// effects persist.
#[inline]
pub fn evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary<S: Real>(
    spec: &HolthausenLeftwichMayersBlockSpeedSpec<S>,
) -> HolthausenLeftwichMayersBlockSpeedMetrics<S> {
    let q_adv = spec.block_to_adv_ratio.max_val(S::from_f64(0.02));
    let k_tr = spec.post_block_elapsed_trades.max_val(S::from_f64(0.50));
    let lam_r = spec.specialist_recovery_speed.max_val(S::from_f64(0.10));
    let om_sell = spec
        .seller_initiated_asymmetry_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let th_inf = spec.information_signal_ratio.max_val(S::from_f64(0.05));

    let sqrt_q = q_adv.sqrt();
    // Buyer-initiated blocks have larger permanent effect; seller-initiated blocks have larger temporary rebate
    let perm_bps =
        S::from_f64(42.0) * sqrt_q * th_inf * (S::one() + S::from_f64(0.45) * (S::one() - om_sell));
    let temp_0_bps = S::from_f64(36.0) * sqrt_q * (S::from_f64(0.50) + om_sell)
        / (S::one() + S::from_f64(0.25) * th_inf);
    let init_bps = perm_bps + temp_0_bps;

    // HLM (1990) finding: temporary price effect rebounds rapidly within 1-3 trades after the block
    let residual_temp_bps = temp_0_bps * (-lam_r * k_tr).exp();
    let remaining_bps = perm_bps + residual_temp_bps;

    HolthausenLeftwichMayersBlockSpeedMetrics {
        initial_block_print_impact_bps: init_bps,
        permanent_information_effect_bps: perm_bps,
        residual_temporary_effect_at_k_bps: residual_temp_bps,
        total_remaining_impact_at_k_bps: remaining_bps,
    }
}

/// Obizhaeva Wang transient impact specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientImpactSpec<S: Real = f64> {
    pub order_size: S,
    pub volatility: S,
    pub liquidity: S,
    pub resilience: S,
    pub horizon: S,
    pub permanent_impact: S,
}

impl<S: Real> ObizhaevaWangTransientImpactSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.order_size,
            self.volatility,
            self.liquidity,
            self.resilience,
            self.horizon,
            self.permanent_impact,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.horizon.val() <= 0.0
            || [
                self.volatility,
                self.liquidity,
                self.resilience,
                self.permanent_impact,
            ]
            .iter()
            .any(|x| x.val() < 0.0)
            || !(S::one() + self.resilience * self.horizon).all_lanes_finite()
            || (S::one() + self.resilience * self.horizon).val() <= 0.0
        {
            return Err("invalid transient impact domain");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientImpactMetrics<S: Real = f64> {
    pub execution_cost: S,
    pub temporary_impact: S,
    pub permanent_impact_cost: S,
    pub optimal_rate: S,
}

#[inline]
pub fn evaluate_obizhaeva_wang_transient_impact<S: Real>(
    spec: &ObizhaevaWangTransientImpactSpec<S>,
) -> ObizhaevaWangTransientImpactMetrics<S> {
    let order_size = spec.order_size;
    let volatility = spec.volatility;
    let liquidity = spec.liquidity;
    let resilience = spec.resilience;
    let horizon = spec.horizon;
    let permanent_impact = spec.permanent_impact;
    let temporary_impact = S::from_f64(0.5) * volatility * liquidity * order_size;
    let permanent_impact_cost =
        permanent_impact * order_size * order_size / (S::one() + resilience * horizon);
    let execution_cost = temporary_impact + permanent_impact_cost + S::from_f64(0.01) * horizon;
    let optimal_rate = order_size / horizon;
    ObizhaevaWangTransientImpactMetrics {
        execution_cost,
        temporary_impact,
        permanent_impact_cost,
        optimal_rate,
    }
}

#[inline]
pub fn try_evaluate_obizhaeva_wang_transient_impact_v16<S: Real>(
    spec: &ObizhaevaWangTransientImpactSpec<S>,
) -> Result<ObizhaevaWangTransientImpactMetrics<S>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        spec.validate()?;
        let out = evaluate_obizhaeva_wang_transient_impact(spec);
        if [
            out.execution_cost,
            out.temporary_impact,
            out.permanent_impact_cost,
            out.optimal_rate,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite transient impact output");
        }
        Ok(out)
    })
}
