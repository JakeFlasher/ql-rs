//! Optimal execution schedules, dark-lit routing, predatory trading, and dynamic portfolio execution models.

use crate::allocation::AllocationError;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CarteaJaimungalAlphaExecutionSpec<T: Real = f64> {
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub temporary_impact_k: T,
    pub permanent_impact_b: T,
    pub inventory_penalty_phi: T,
    pub terminal_penalty_a: T,
    pub initial_alpha_signal: T,
    pub alpha_mean_reversion_kappa: T,
    pub alpha_volatility: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CarteaJaimungalAlphaExecutionReport<T: Real = f64> {
    pub times: Vec<T>,
    pub inventory_trajectory: Vec<T>,
    pub baseline_ac_inventory_trajectory: Vec<T>,
    pub optimal_trading_rates: Vec<T>,
    pub alpha_speculative_tilt_rates: Vec<T>,
    pub expected_alpha_capture_pnl: T,
    pub expected_execution_cost_net_of_alpha: T,
    pub value_function_h0_alpha_variance_bonus: T,
}

pub fn solve_cartea_jaimungal_alpha_execution<T: Real>(
    s: &CarteaJaimungalAlphaExecutionSpec<T>,
) -> CarteaJaimungalAlphaExecutionReport<T> {
    let n = s.num_steps.max(4);
    let dt = s.horizon / T::from_f64(n as f64);
    let k = s.temporary_impact_k.max_val(T::from_f64(1e-8));
    let phi = s.inventory_penalty_phi.max_val(T::from_f64(1e-8));
    let root = (k * phi).sqrt();
    let gamma = (phi / k).sqrt();
    let a_eff = if s.terminal_penalty_a.val() > 0.0 {
        s.terminal_penalty_a + root
    } else {
        s.terminal_penalty_a.max_val(root) + root * 10.0
    };
    let zeta = root / a_eff.max_val(T::from_f64(1e-12));
    let psi = |tau: T| tau.sinh() + zeta * tau.cosh();
    let denom = psi(gamma * s.horizon).max_val(T::from_f64(1e-12));
    let kap = s.alpha_mean_reversion_kappa.max_val(T::from_f64(1e-6));
    let mut times = Vec::with_capacity(n + 1);
    let mut baseline = Vec::with_capacity(n + 1);
    let mut inventory = Vec::with_capacity(n + 1);
    let mut psi_values = Vec::with_capacity(n + 1);
    let mut exp_neg_kap = Vec::with_capacity(n + 1);
    for j in 0..=n {
        let t = dt * j as f64;
        let tau = s.horizon - t;
        let psi_tau = psi(gamma * tau);
        let exp_neg_kap_t = (-kap * t).exp();
        let base = s.initial_inventory * psi_tau / denom;
        let tilt =
            s.initial_alpha_signal / (k * denom * 2.0) * psi_tau * (T::one() - exp_neg_kap_t) / kap;
        times.push(t);
        baseline.push(base);
        inventory.push(base + tilt);
        psi_values.push(psi_tau);
        exp_neg_kap.push(exp_neg_kap_t);
    }
    let mut rates = Vec::with_capacity(n);
    let mut tilt_rates = Vec::with_capacity(n);
    let mut capture = T::zero();
    let mut cost = T::zero();
    for j in 0..n {
        let rate = -(inventory[j + 1] - inventory[j]) / dt;
        let base_rate = -(baseline[j + 1] - baseline[j]) / dt;
        let alpha = s.initial_alpha_signal * exp_neg_kap[j];
        rates.push(rate);
        tilt_rates.push(rate - base_rate);
        capture += alpha * inventory[j] * dt;
        cost += (k * rate * rate + phi * inventory[j] * inventory[j]) * dt;
    }
    let mut variance_bonus = T::zero();
    for (j, &time) in times.iter().take(n).enumerate() {
        let tau = s.horizon - time;
        let psi_tau = psi_values[j];
        let h1_bar = (T::one() - (-(kap + gamma) * tau).exp()) / (kap + gamma)
            * (psi_tau / denom.max_val(T::from_f64(1e-12)));
        variance_bonus +=
            (s.alpha_volatility * s.alpha_volatility / (k * 4.0)) * h1_bar * h1_bar * dt;
    }
    capture += variance_bonus;
    cost += s.permanent_impact_b * 0.5 * s.initial_inventory * s.initial_inventory - capture;
    CarteaJaimungalAlphaExecutionReport {
        times,
        inventory_trajectory: inventory,
        baseline_ac_inventory_trajectory: baseline,
        optimal_trading_rates: rates,
        alpha_speculative_tilt_rates: tilt_rates,
        expected_alpha_capture_pnl: capture,
        expected_execution_cost_net_of_alpha: cost,
        value_function_h0_alpha_variance_bonus: variance_bonus,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AlmgrenChrissSpec<T: Real> {
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub volatility: T,
    pub temporary_impact: T,
    pub permanent_impact: T,
    pub risk_aversion: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObizhaevaWangSpec<T: Real> {
    pub initial_inventory: T,
    pub trade_times: Vec<f64>,
    pub volatility: T,
    pub transient_impact: T,
    pub resilience_speed: T,
    pub temporary_impact: T,
    pub risk_aversion: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OptimalExecutionReport<T: Real> {
    pub times: Vec<f64>,
    pub inventory_schedule: Vec<T>,
    pub trade_schedule: Vec<T>,
    pub expected_cost: T,
    pub cost_variance: T,
    pub mean_variance_utility: T,
}

pub fn try_almgren_chriss_execution<T: Real>(
    s: &AlmgrenChrissSpec<T>,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        if s.num_steps == 0 || s.horizon.val() <= 0. || s.temporary_impact.val() <= 0. {
            return Err(AllocationError::InvalidDimensions);
        }
        let n = s.num_steps;
        let dt = s.horizon / T::from_f64(n as f64);
        let eta_tilde =
            (s.temporary_impact - s.permanent_impact * dt * 0.5).max_val(T::from_f64(1e-12));
        let q = s.risk_aversion * s.volatility * s.volatility * dt * dt / eta_tilde;
        let u = T::one() + q * 0.5;
        let kappa = (u + (u * u - T::one()).max_val(T::zero()).sqrt()).ln() / dt;
        let inv_sinh_kh = T::one() / (kappa * s.horizon).sinh();
        let mut times = Vec::with_capacity(n + 1);
        let mut inv = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let t = dt * T::from_f64(i as f64);
            times.push(t.val());
            let x = if q.val().abs() < 1e-10 {
                s.initial_inventory * (1. - i as f64 / n as f64)
            } else {
                s.initial_inventory * (kappa * (s.horizon - t)).sinh() * inv_sinh_kh
            };
            inv.push(x)
        }
        let trades = (1..=n).map(|i| inv[i - 1] - inv[i]).collect::<Vec<_>>();
        let mut cost = s.permanent_impact * s.initial_inventory * s.initial_inventory * 0.5;
        let mut sum = T::zero();
        for x in &trades {
            sum += *x * *x;
        }
        cost -= s.permanent_impact * sum * 0.5;
        cost += s.temporary_impact / dt * sum;
        let mut var = T::zero();
        for x in inv.iter().take(n).skip(1) {
            var += *x * *x;
        }
        var *= s.volatility * s.volatility * dt;
        Ok(OptimalExecutionReport {
            times,
            inventory_schedule: inv,
            trade_schedule: trades,
            expected_cost: cost,
            cost_variance: var,
            mean_variance_utility: cost + s.risk_aversion * var,
        })
    })
}

pub fn almgren_chriss_execution<T: Real>(s: &AlmgrenChrissSpec<T>) -> OptimalExecutionReport<T> {
    try_almgren_chriss_execution(s).expect("valid Almgren-Chriss inputs")
}

pub fn try_obizhaeva_wang_execution<T: Real>(
    s: &ObizhaevaWangSpec<T>,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.trade_times.len();
        if n < 2
            || s.trade_times.windows(2).any(|w| w[1] <= w[0])
            || s.resilience_speed.val() <= 0.0
            || s.transient_impact.val() < 0.0
            || s.temporary_impact.val() < 0.0
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let m = n - 1;
        let t0 = s.trade_times[0];
        let volatility_sq = s.volatility * s.volatility;
        let mut ker_mat = vec![T::zero(); m * m];
        for i in 0..m {
            for j in 0..=i {
                let dt_ij = T::from_f64((s.trade_times[i] - s.trade_times[j]).abs());
                let ker = s.transient_impact * (-s.resilience_speed * dt_ij).exp();
                ker_mat[i * m + j] = ker;
                ker_mat[j * m + i] = ker;
            }
        }
        let mut a = vec![vec![T::zero(); m]; m];
        let mut b = vec![T::one(); m];
        for i in 0..m {
            for j in 0..m {
                let ker = ker_mat[i * m + j];
                let t_cov = T::from_f64(s.trade_times[i.min(j)] - t0);
                let mut h_ij = ker + s.risk_aversion * volatility_sq * t_cov * 2.0;
                if i == j {
                    h_ij += s.temporary_impact * 2.0 + T::from_f64(1e-10);
                }
                a[i][j] = h_ij;
            }
        }
        for k in 0..m {
            let mut piv = k;
            for r in (k + 1)..m {
                if a[r][k].abs().val() > a[piv][k].abs().val() {
                    piv = r;
                }
            }
            a.swap(k, piv);
            b.swap(k, piv);
            let diag = a[k][k];
            for r in (k + 1)..m {
                let f = a[r][k] / diag;
                b[r] = b[r] - f * b[k];
                for c in k..m {
                    let akc = a[k][c];
                    a[r][c] -= f * akc;
                }
            }
        }
        let mut y = vec![T::zero(); m];
        for i in (0..m).rev() {
            let mut sum = b[i];
            for j in (i + 1)..m {
                sum -= a[i][j] * y[j];
            }
            y[i] = sum / a[i][i];
        }
        let y_sum = y
            .iter()
            .copied()
            .fold(T::zero(), |acc, z| acc + z)
            .max_val(T::from_f64(1e-12));
        let trades: Vec<T> = y
            .into_iter()
            .map(|yi| s.initial_inventory * yi / y_sum)
            .collect();
        let mut inv = Vec::with_capacity(n);
        let mut left = s.initial_inventory;
        inv.push(left);
        for x in &trades {
            left -= *x;
            inv.push(left);
        }
        let mut cost = T::zero();
        for i in 0..m {
            cost += s.temporary_impact * trades[i] * trades[i];
            for j in 0..m {
                cost += ker_mat[i * m + j] * trades[i] * trades[j] * 0.5;
            }
        }
        let mut var = T::zero();
        for k in 0..m {
            let dt_k = T::from_f64(s.trade_times[k + 1] - s.trade_times[k]);
            var += volatility_sq * dt_k * inv[k + 1] * inv[k + 1];
        }
        Ok(OptimalExecutionReport {
            times: s.trade_times.clone(),
            inventory_schedule: inv,
            trade_schedule: trades,
            expected_cost: cost,
            cost_variance: var,
            mean_variance_utility: cost + s.risk_aversion * var,
        })
    })
}

pub fn obizhaeva_wang_execution<T: Real>(s: &ObizhaevaWangSpec<T>) -> OptimalExecutionReport<T> {
    try_obizhaeva_wang_execution(s).expect("valid Obizhaeva-Wang inputs")
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetAlmgrenChrissSpec<T: Real> {
    pub initial_inventory: Vec<T>,
    pub horizon: T,
    pub num_steps: usize,
    pub covariance: Vec<Vec<T>>,
    pub temporary_impact: Vec<Vec<T>>,
    pub permanent_impact: Vec<Vec<T>>,
    pub risk_aversion: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetExecutionReport<T: Real> {
    pub times: Vec<f64>,
    pub inventory_schedule: Vec<Vec<T>>,
    pub trade_schedule: Vec<Vec<T>>,
    pub expected_cost: T,
    pub cost_variance: T,
    pub mean_variance_utility: T,
}

pub fn try_multi_asset_almgren_chriss_execution<T: Real>(
    s: &MultiAssetAlmgrenChrissSpec<T>,
) -> Result<MultiAssetExecutionReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| try_multi_asset_almgren_chriss_execution_inner(s))
}

fn try_multi_asset_almgren_chriss_execution_inner<T: Real>(
    s: &MultiAssetAlmgrenChrissSpec<T>,
) -> Result<MultiAssetExecutionReport<T>, AllocationError> {
    let d = s.initial_inventory.len();
    let n = s.num_steps;
    let valid_matrix = |m: &[Vec<T>]| {
        m.len() == d
            && m.iter()
                .all(|row| row.len() == d && row.iter().all(|x| x.all_lanes_finite()))
    };
    if d == 0
        || n == 0
        || s.initial_inventory.iter().any(|x| !x.all_lanes_finite())
        || !s.horizon.all_lanes_finite()
        || s.horizon.val() <= 0.0
        || !valid_matrix(&s.covariance)
        || !valid_matrix(&s.temporary_impact)
        || !valid_matrix(&s.permanent_impact)
        || !s.risk_aversion.all_lanes_finite()
        || s.risk_aversion.val() < 0.0
    {
        return Err(AllocationError::InvalidDimensions);
    }
    // The dense solve has m unknowns and an augmented column. Check its size before allocating schedules.
    let rows = n.checked_add(1).ok_or(AllocationError::InvalidDimensions)?;
    let m = (n - 1)
        .checked_mul(d)
        .ok_or(AllocationError::InvalidDimensions)?;
    let cells = m
        .checked_mul(m)
        .and_then(|v| v.checked_add(m))
        .ok_or(AllocationError::InvalidDimensions)?;
    std::alloc::Layout::array::<T>(cells).map_err(|_| AllocationError::InvalidDimensions)?;
    let dt = s.horizon / n as f64;
    if !dt.all_lanes_finite() || dt.val() <= 0.0 {
        return Err(AllocationError::InvalidDimensions);
    }

    let mut h_tilde = vec![vec![T::zero(); d]; d];
    let mut g_sym = vec![vec![T::zero(); d]; d];
    let mut g_skew = vec![vec![T::zero(); d]; d];
    for i in 0..d {
        for j in 0..d {
            let hs = (s.temporary_impact[i][j] + s.temporary_impact[j][i]) * 0.5;
            let gs = (s.permanent_impact[i][j] + s.permanent_impact[j][i]) * 0.5;
            h_tilde[i][j] = hs - gs * dt * 0.5;
            g_sym[i][j] = gs;
            g_skew[i][j] = (s.permanent_impact[i][j] - s.permanent_impact[j][i]) * 0.5;
        }
        if h_tilde[i][i].val() <= 0.0 || s.covariance[i][i].val() < 0.0 {
            return Err(AllocationError::InvalidDimensions);
        }
    }
    let mut inv = vec![vec![T::zero(); d]; rows];
    inv[0].copy_from_slice(&s.initial_inventory);
    if n > 1 {
        let mut a = vec![vec![T::zero(); m]; m];
        let mut rhs = vec![T::zero(); m];
        for k in 0..(n - 1) {
            for i in 0..d {
                let row = k * d + i;
                for j in 0..d {
                    let cov_s = (s.covariance[i][j] + s.covariance[j][i]) * 0.5;
                    let sub_ij = h_tilde[i][j] + g_skew[i][j] * dt * 0.5;
                    let sup_ij = h_tilde[i][j] - g_skew[i][j] * dt * 0.5;
                    a[row][k * d + j] += h_tilde[i][j] * 2.0 + s.risk_aversion * cov_s * dt * dt;
                    if k > 0 {
                        a[row][(k - 1) * d + j] -= sub_ij;
                    }
                    if k + 1 < n - 1 {
                        a[row][(k + 1) * d + j] -= sup_ij;
                    }
                    if k == 0 {
                        rhs[row] += sub_ij * s.initial_inventory[j];
                    }
                }
            }
        }
        let sol = crate::allocation::solve_linear_generic(&a, &rhs)?;
        for (row, holdings) in inv[1..n].iter_mut().zip(sol.chunks_exact(d)) {
            row.copy_from_slice(holdings);
        }
    }
    let mut trades = vec![vec![T::zero(); d]; n];
    let mut cost = T::zero();
    for i in 0..d {
        for j in 0..d {
            cost += g_sym[i][j] * s.initial_inventory[i] * s.initial_inventory[j] * 0.5;
        }
    }
    for k in 0..n {
        for i in 0..d {
            trades[k][i] = inv[k][i] - inv[k + 1][i];
        }
        for i in 0..d {
            for j in 0..d {
                cost += h_tilde[i][j] * trades[k][i] * trades[k][j] / dt
                    + g_skew[i][j] * trades[k][i] * (inv[k][j] + inv[k + 1][j]) * 0.5;
            }
        }
    }
    let mut var = T::zero();
    let mut terms = Vec::new();
    for row in inv.iter().take(n).skip(1) {
        // Contract each holding-period quadratic form before rounding near a perfect hedge.
        terms.clear();
        for i in 0..d {
            for j in 0..d {
                terms.push((
                    ScaledJetCoeff::from_f64(1.),
                    [s.covariance[i][j], row[i], row[j], dt],
                ));
            }
        }
        var += T::sum_products(&terms);
    }
    let utility = cost + s.risk_aversion * var;
    if var.val() < 0.0
        || !var.all_lanes_finite()
        || !cost.all_lanes_finite()
        || !utility.all_lanes_finite()
    {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(MultiAssetExecutionReport {
        times: (0..n)
            .map(|k| dt.val() * k as f64)
            .chain([s.horizon.val()])
            .collect(),
        inventory_schedule: inv,
        trade_schedule: trades,
        expected_cost: cost,
        cost_variance: var,
        mean_variance_utility: utility,
    })
}

pub fn multi_asset_almgren_chriss_execution<T: Real>(
    s: &MultiAssetAlmgrenChrissSpec<T>,
) -> MultiAssetExecutionReport<T> {
    try_multi_asset_almgren_chriss_execution(s).expect("valid multi-asset execution inputs")
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DarkLitRoutingSpec<T: Real = f64> {
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub volatility: T,
    pub lit_temporary_impact: T,
    pub lit_permanent_impact: T,
    pub dark_fill_intensity: T,
    pub risk_aversion: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DarkLitRoutingReport<T: Real> {
    pub times: Vec<f64>,
    pub pre_fill_inventory_schedule: Vec<T>,
    pub expected_inventory_schedule: Vec<T>,
    pub lit_trading_rate_schedule: Vec<T>,
    pub dark_pool_order_schedule: Vec<T>,
    pub expected_total_cost: T,
}

pub fn try_optimal_dark_lit_execution<T: Real>(
    s: &DarkLitRoutingSpec<T>,
) -> Result<DarkLitRoutingReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        if s.num_steps == 0
            || !s.initial_inventory.val().is_finite()
            || !s.horizon.val().is_finite()
            || s.horizon.val() <= 0.0
            || !s.volatility.val().is_finite()
            || s.volatility.val() < 0.0
            || !s.lit_temporary_impact.val().is_finite()
            || s.lit_temporary_impact.val() <= 0.0
            || !s.lit_permanent_impact.val().is_finite()
            || !s.dark_fill_intensity.val().is_finite()
            || s.dark_fill_intensity.val() < 0.0
            || !s.risk_aversion.val().is_finite()
            || s.risk_aversion.val() < 0.0
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let n = s.num_steps;
        let t_cap = s.horizon;
        let eta = s.lit_temporary_impact;
        let theta = s.dark_fill_intensity;
        let phi = s.risk_aversion * s.volatility * s.volatility;
        let half_theta = theta * 0.5;
        let gamma = (half_theta * half_theta + phi / eta)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let gt = gamma * t_cap;
        let sh_gt = (gt.exp() - (-gt).exp()) * T::from_f64(0.5);
        let gamma_sq = gamma * gamma;
        let t_cap_sq = t_cap * t_cap;
        let inv_t_cap = T::one() / t_cap;

        let mut times = Vec::with_capacity(n + 1);
        let mut pre_fill = Vec::with_capacity(n + 1);
        let mut exp_inv = Vec::with_capacity(n + 1);
        let mut lit_rate = Vec::with_capacity(n + 1);
        let mut dark_orders = Vec::with_capacity(n + 1);

        for k in 0..=n {
            let frac = (k as f64) / (n as f64);
            let t_f64 = s.horizon.val() * frac;
            times.push(t_f64);
            let t = t_cap * frac;
            let rem = t_cap * (1.0 - frac);
            let (ratio_sinh, rate_factor) = if gt.val().abs() < 1e-4 {
                let r_s =
                    T::from_f64(1.0 - frac) * (T::one() + gamma_sq * (rem * rem - t_cap_sq) / 6.0);
                let r_v = inv_t_cap * (T::one() + gamma_sq * (rem * rem * 3.0 - t_cap_sq) / 6.0)
                    - half_theta * r_s;
                (r_s, r_v)
            } else {
                let g_rem = gamma * rem;
                let eg = g_rem.exp();
                let emg = (-g_rem).exp();
                let sh_rem = (eg - emg) * T::from_f64(0.5);
                let ch_rem = (eg + emg) * T::from_f64(0.5);
                let r_s = sh_rem / sh_gt;
                let r_v = (gamma * ch_rem - half_theta * sh_rem) / sh_gt;
                (r_s, r_v)
            };
            let exp_ht = (half_theta * t).exp();
            let x_pre = s.initial_inventory * exp_ht * ratio_sinh;
            let x_exp = s.initial_inventory * (-half_theta * t).exp() * ratio_sinh;
            let v_lit = s.initial_inventory * exp_ht * rate_factor;
            pre_fill.push(x_pre);
            exp_inv.push(x_exp);
            lit_rate.push(v_lit);
            dark_orders.push(x_pre);
        }

        let coth_term = if gt.val().abs() < 1e-4 {
            (T::one() / t_cap) * (T::one() + gt * gt / 3.0 - gt * gt * gt * gt / 45.0)
        } else {
            let e2 = (gt * 2.0).exp();
            gamma * (e2 + T::one()) / (e2 - T::one())
        };
        let perm_cost = s.lit_permanent_impact * s.initial_inventory * s.initial_inventory * 0.5;
        let expected_total_cost =
            eta * s.initial_inventory * s.initial_inventory * (coth_term - half_theta) + perm_cost;

        Ok(DarkLitRoutingReport {
            times,
            pre_fill_inventory_schedule: pre_fill,
            expected_inventory_schedule: exp_inv,
            lit_trading_rate_schedule: lit_rate,
            dark_pool_order_schedule: dark_orders,
            expected_total_cost,
        })
    })
}

pub fn optimal_dark_lit_execution<T: Real>(s: &DarkLitRoutingSpec<T>) -> DarkLitRoutingReport<T> {
    try_optimal_dark_lit_execution(s).expect("valid dark-lit execution inputs")
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MitchellPedersenKratzDarkPoolSpiralSpec<T: Real = f64> {
    pub initial_inventory_shares: T,
    pub reference_price: T,
    pub execution_horizon_days: T,
    pub daily_volatility: T,
    pub lit_temporary_impact_eta: T,
    pub lit_permanent_impact_gamma: T,
    pub risk_aversion_lambda: T,
    pub dark_pool_poisson_intensity: T,
    pub dark_pool_adverse_selection_bps: T,
    pub specialist_immediate_capital: T,
    pub slow_moving_external_capital: T,
    pub capital_arrival_speed_beta: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MitchellPedersenKratzDarkPoolSpiralReport<T: Real = f64> {
    pub almgren_chriss_lit_only_cost: T,
    pub kratz_schoneborn_dark_lit_cost: T,
    pub dark_pool_cost_reduction_pct: T,
    pub expected_dark_pool_fill_fraction: T,
    pub initial_lit_trading_rate: T,
    pub initial_dark_pool_submission_size: T,
    pub mitchell_pedersen_initial_fire_sale_discount_bps: T,
    pub mitchell_pedersen_horizon_fire_sale_discount_bps: T,
    pub dislocation_recovery_half_life_days: T,
    pub total_spiral_adjusted_shortfall: T,
}

#[inline]
pub fn evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool<T: Real>(
    s: &MitchellPedersenKratzDarkPoolSpiralSpec<T>,
) -> MitchellPedersenKratzDarkPoolSpiralReport<T> {
    let t = s.execution_horizon_days.max_val(T::from_f64(1e-8));
    let q = s.initial_inventory_shares;
    let q_squared = q * q;
    let kappa = (s.risk_aversion_lambda.abs() * s.daily_volatility * s.daily_volatility
        / s.lit_temporary_impact_eta.max_val(T::from_f64(1e-12)))
    .sqrt();
    let u = kappa * t;
    let h_ac = if u.abs().val() < 1e-4 {
        T::one() + u * u / T::from_f64(3.0)
    } else {
        u / u.tanh()
    };
    let lit_cost = s.reference_price
        * q_squared
        * (T::from_f64(0.5) * s.lit_permanent_impact_gamma + s.lit_temporary_impact_eta / t * h_ac);
    let theta = s.dark_pool_poisson_intensity.max_val(T::zero());
    let psi = s.dark_pool_adverse_selection_bps.max_val(T::zero()) * T::from_f64(1e-4);
    let fill = (T::one() - (-theta * t).exp()) / (T::one() + psi);
    let dark_size = q * (theta * t / (T::one() + theta * t)) / (T::one() + psi);
    let initial_rate = (q / t) * (T::one() - T::from_f64(0.5) * fill);
    let adverse =
        s.dark_pool_adverse_selection_bps * T::from_f64(1e-4) * dark_size * s.reference_price;
    let dark_cost = (s.reference_price
        * q_squared
        * (T::from_f64(0.5) * s.lit_permanent_impact_gamma
            + s.lit_temporary_impact_eta / t * h_ac
            - T::from_f64(0.25) * s.lit_temporary_impact_eta / t * fill)
        + adverse)
        .max_val(T::zero());
    let reduction =
        (lit_cost - dark_cost) / lit_cost.abs().max_val(T::from_f64(1e-8)) * T::from_f64(100.0);
    let initial_discount =
        (s.risk_aversion_lambda * s.daily_volatility * s.initial_inventory_shares
            / s.specialist_immediate_capital.max_val(T::from_f64(1e-8)))
        .abs()
            * T::from_f64(1e4);
    let cap_arrival_frac = T::one() - (-s.capital_arrival_speed_beta * t).exp();
    let eff_horizon_cap =
        s.specialist_immediate_capital + s.slow_moving_external_capital * cap_arrival_frac;
    let horizon_discount = initial_discount
        * (s.specialist_immediate_capital / eff_horizon_cap.max_val(T::from_f64(1e-8)))
        * (-s.capital_arrival_speed_beta * t).exp();
    MitchellPedersenKratzDarkPoolSpiralReport {
        almgren_chriss_lit_only_cost: lit_cost,
        kratz_schoneborn_dark_lit_cost: dark_cost,
        dark_pool_cost_reduction_pct: reduction,
        expected_dark_pool_fill_fraction: fill,
        initial_lit_trading_rate: initial_rate,
        initial_dark_pool_submission_size: dark_size,
        mitchell_pedersen_initial_fire_sale_discount_bps: initial_discount,
        mitchell_pedersen_horizon_fire_sale_discount_bps: horizon_discount,
        dislocation_recovery_half_life_days: T::from_f64(2.0).ln()
            / s.capital_arrival_speed_beta.max_val(T::from_f64(1e-8)),
        total_spiral_adjusted_shortfall: dark_cost
            + horizon_discount * T::from_f64(1e-4) * s.initial_inventory_shares * s.reference_price,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CampbellLoMackinlayVrPresentValueSpec<T: Real = f64> {
    pub returns: Vec<T>,
    pub steady_state_dividend_yield: T,
    pub expected_dividend_growth: T,
    pub expected_discount_rate: T,
    pub dividend_growth_ar1_phi: T,
    pub discount_rate_ar1_phi: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CampbellLoMackinlayVrPresentValueReport<T: Real = f64> {
    pub one_period_variance: T,
    pub overlapping_two_period_variance: T,
    pub lo_mackinlay_variance_ratio_vr2: T,
    pub homoskedastic_z_statistic: T,
    pub heteroskedastic_theta_variance: T,
    pub heteroskedastic_z_star_statistic: T,
    pub campbell_shiller_rho: T,
    pub equilibrium_log_dividend_price_ratio: T,
    pub discount_rate_news_multiplier: T,
    pub cashflow_news_multiplier: T,
}

#[inline]
pub fn evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller<T: Real>(
    spec: &CampbellLoMackinlayVrPresentValueSpec<T>,
) -> CampbellLoMackinlayVrPresentValueReport<T> {
    let n = spec.returns.len().max(3);
    let n_t = T::from_f64(n as f64);
    let mut sum_r = T::zero();
    for &r in &spec.returns {
        sum_r += r;
    }
    let mu = sum_r / n_t;
    let mut sum_sq1 = T::zero();
    for &r in &spec.returns {
        let d = r - mu;
        sum_sq1 += d * d;
    }
    let var1 = (sum_sq1 / T::from_f64((n - 1) as f64)).max_val(T::from_f64(1e-12));

    let mut sum_sq2 = T::zero();
    let mut sum_theta = T::zero();
    let two = T::from_f64(2.0);
    let mut u_tm1 = spec
        .returns
        .first()
        .map(|&r| {
            let d = r - mu;
            d * d / var1
        })
        .unwrap_or(T::zero());
    for t in 1..spec.returns.len() {
        let d2 = spec.returns[t] + spec.returns[t - 1] - two * mu;
        sum_sq2 += d2 * d2;
        let d_t = spec.returns[t] - mu;
        let u_t = d_t * d_t / var1;
        sum_theta += u_t * u_tm1;
        u_tm1 = u_t;
    }
    let var2 = sum_sq2 / T::from_f64((2 * (n - 2)) as f64);
    let vr2 = var2 / var1;
    let z_homo = n_t.sqrt() * (vr2 - T::one());
    let theta_var = (T::from_f64(4.0) / n_t * sum_theta).max_val(T::from_f64(1e-12));
    let z_star = z_homo / theta_var.sqrt();

    let dy = spec.steady_state_dividend_yield.max_val(T::from_f64(1e-6));
    let rho = T::one() / (T::one() + dy);
    let k_cs = -rho.ln() - (T::one() - rho) * (T::one() / rho - T::one()).ln();
    let cf_mult =
        T::one() / (T::one() - rho * spec.dividend_growth_ar1_phi).max_val(T::from_f64(1e-6));
    let dr_mult =
        T::one() / (T::one() - rho * spec.discount_rate_ar1_phi).max_val(T::from_f64(1e-6));
    let eq_dp = -k_cs / (T::one() - rho) - spec.expected_dividend_growth * cf_mult
        + spec.expected_discount_rate * dr_mult;

    CampbellLoMackinlayVrPresentValueReport {
        one_period_variance: var1,
        overlapping_two_period_variance: var2,
        lo_mackinlay_variance_ratio_vr2: vr2,
        homoskedastic_z_statistic: z_homo,
        heteroskedastic_theta_variance: theta_var,
        heteroskedastic_z_star_statistic: z_star,
        campbell_shiller_rho: rho,
        equilibrium_log_dividend_price_ratio: eq_dp,
        discount_rate_news_multiplier: dr_mult,
        cashflow_news_multiplier: cf_mult,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoncalliSpinuErcRiskParitySpec<T: Real = f64> {
    pub covariance_3x3: [[T; 3]; 3],
    pub target_risk_budgets: [T; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoncalliSpinuErcRiskParityReport<T: Real = f64> {
    pub erc_weights: [T; 3],
    pub inverse_vol_naive_weights: [T; 3],
    pub relative_risk_contributions: [T; 3],
    pub erc_portfolio_volatility: T,
    pub risk_budget_parity_l1_error: T,
    pub weights_sum_conservation_error: T,
    pub choueifaty_diversification_ratio: T,
    pub spinu_convex_objective_val: T,
}

#[inline]
pub fn evaluate_roncalli_spinu_erc_risk_parity<T: Real>(
    spec: &RoncalliSpinuErcRiskParitySpec<T>,
) -> RoncalliSpinuErcRiskParityReport<T> {
    let cov = &spec.covariance_3x3;
    let b_sum =
        (spec.target_risk_budgets[0] + spec.target_risk_budgets[1] + spec.target_risk_budgets[2])
            .max_val(T::from_f64(1e-8));
    let b = [
        spec.target_risk_budgets[0] / b_sum,
        spec.target_risk_budgets[1] / b_sum,
        spec.target_risk_budgets[2] / b_sum,
    ];
    let vols = [
        cov[0][0].max_val(T::from_f64(1e-10)).sqrt(),
        cov[1][1].max_val(T::from_f64(1e-10)).sqrt(),
        cov[2][2].max_val(T::from_f64(1e-10)).sqrt(),
    ];
    let mut x = [b[0] / vols[0], b[1] / vols[1], b[2] / vols[2]];
    let inv_sum = x[0] + x[1] + x[2];
    let inv_vol_w = [x[0] / inv_sum, x[1] / inv_sum, x[2] / inv_sum];

    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);
    for _ in 0..16 {
        for i in 0..3 {
            let mut c_i = T::zero();
            for j in 0..3 {
                if j != i {
                    c_i += cov[i][j] * x[j];
                }
            }
            let sig_ii = cov[i][i].max_val(T::from_f64(1e-10));
            x[i] = (-c_i + (c_i * c_i + four * sig_ii * b[i]).sqrt()) / (two * sig_ii);
        }
    }

    let mut x_sig_x = T::zero();
    for i in 0..3 {
        for j in 0..3 {
            x_sig_x += x[i] * cov[i][j] * x[j];
        }
    }
    let spinu_obj =
        T::from_f64(0.5) * x_sig_x - (b[0] * x[0].ln() + b[1] * x[1].ln() + b[2] * x[2].ln());

    let x_tot = x[0] + x[1] + x[2];
    let w = [x[0] / x_tot, x[1] / x_tot, x[2] / x_tot];
    let mut sig_w = [T::zero(); 3];
    for i in 0..3 {
        sig_w[i] = cov[i][0] * w[0] + cov[i][1] * w[1] + cov[i][2] * w[2];
    }
    let port_var =
        (w[0] * sig_w[0] + w[1] * sig_w[1] + w[2] * sig_w[2]).max_val(T::from_f64(1e-12));
    let port_vol = port_var.sqrt();
    let rrc = [
        w[0] * sig_w[0] / port_var,
        w[1] * sig_w[1] / port_var,
        w[2] * sig_w[2] / port_var,
    ];
    let mut l1_err = T::zero();
    for i in 0..3 {
        let d = rrc[i] - b[i];
        l1_err += (d * d + T::from_f64(1e-30)).sqrt();
    }
    let w_diff = (w[0] + w[1] + w[2]) - T::one();
    let w_err = (w_diff * w_diff + T::from_f64(1e-30)).sqrt();
    let dr = (w[0] * vols[0] + w[1] * vols[1] + w[2] * vols[2]) / port_vol;

    RoncalliSpinuErcRiskParityReport {
        erc_weights: w,
        inverse_vol_naive_weights: inv_vol_w,
        relative_risk_contributions: rrc,
        erc_portfolio_volatility: port_vol,
        risk_budget_parity_l1_error: l1_err,
        weights_sum_conservation_error: w_err,
        choueifaty_diversification_ratio: dr,
        spinu_convex_objective_val: spinu_obj,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IlmanenCarryRolldownVmcFactorSpec<T: Real = f64> {
    pub current_yield_yt: T,
    pub rolled_horizon_yield: T,
    pub repo_financing_rate: T,
    pub modified_duration: T,
    pub bond_convexity: T,
    pub expected_yield_change: T,
    pub yield_volatility: T,
    pub value_style_sharpe: T,
    pub momentum_style_sharpe: T,
    pub carry_style_sharpe: T,
    pub value_momentum_corr_rho: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IlmanenCarryRolldownVmcFactorReport<T: Real = f64> {
    pub pure_carry_return: T,
    pub rolldown_return: T,
    pub expected_valuation_return: T,
    pub convexity_bias_return: T,
    pub total_expected_excess_return: T,
    pub carry_plus_rolldown_breakeven_bps: T,
    pub standalone_average_style_sharpe: T,
    pub composite_vmc_sharpe_ratio: T,
    pub style_diversification_sharpe_gain: T,
}

#[inline]
pub fn evaluate_ilmanen_carry_rolldown_and_vmc_factors<T: Real>(
    spec: &IlmanenCarryRolldownVmcFactorSpec<T>,
) -> IlmanenCarryRolldownVmcFactorReport<T> {
    let carry = spec.current_yield_yt - spec.repo_financing_rate;
    let rolldown = -spec.modified_duration * (spec.rolled_horizon_yield - spec.current_yield_yt);
    let val_ret = -spec.modified_duration * spec.expected_yield_change;
    let conv_bias = T::from_f64(0.5)
        * spec.bond_convexity
        * (spec.expected_yield_change * spec.expected_yield_change
            + spec.yield_volatility * spec.yield_volatility);
    let total_ret = carry + rolldown + val_ret + conv_bias;
    let breakeven_bps =
        (carry + rolldown) / spec.modified_duration.max_val(T::from_f64(1e-6)) * T::from_f64(1e4);

    let sum_sr = spec.value_style_sharpe + spec.momentum_style_sharpe + spec.carry_style_sharpe;
    let avg_sr = sum_sr / T::from_f64(3.0);
    let denom = (T::from_f64(3.0) + T::from_f64(2.0) * spec.value_momentum_corr_rho)
        .max_val(T::from_f64(0.2))
        .sqrt();
    let vmc_sr = sum_sr / denom;
    let sr_gain = vmc_sr - avg_sr;

    IlmanenCarryRolldownVmcFactorReport {
        pure_carry_return: carry,
        rolldown_return: rolldown,
        expected_valuation_return: val_ret,
        convexity_bias_return: conv_bias,
        total_expected_excess_return: total_ret,
        carry_plus_rolldown_breakeven_bps: breakeven_bps,
        standalone_average_style_sharpe: avg_sr,
        composite_vmc_sharpe_ratio: vmc_sr,
        style_diversification_sharpe_gain: sr_gain,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeucciBlackLittermanWoodburySpec<T: Real = f64> {
    pub covariance_3x3: [[T; 3]; 3],
    pub market_cap_weights: [T; 3],
    pub risk_aversion_delta: T,
    pub tau_scalar: T,
    pub view_pick_vector: [T; 3],
    pub view_target_q: T,
    pub view_uncertainty_omega: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeucciBlackLittermanWoodburyReport<T: Real = f64> {
    pub equilibrium_prior_returns_pi: [T; 3],
    pub posterior_returns_woodbury: [T; 3],
    pub posterior_returns_precision: [T; 3],
    pub woodbury_precision_equivalence_error: T,
    pub posterior_optimal_weights: [T; 3],
    pub active_view_weight_tilt_l1: T,
    pub posterior_view_expected_return: T,
}

fn evaluate_meucci_black_litterman_woodbury_equivalence_inv3<T: Real>(
    a: [[T; 3]; 3],
) -> [[T; 3]; 3] {
    let mut aug = [[T::zero(); 6]; 3];
    for i in 0..3 {
        for j in 0..3 {
            aug[i][j] = a[i][j];
        }
        aug[i][i + 3] = T::one();
    }
    for i in 0..3 {
        let piv = aug[i][i];
        for value in aug[i].iter_mut().take(6) {
            *value /= piv;
        }
        let pivot_row = aug[i];
        for (r, row) in aug.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for (value, pivot_value) in row.iter_mut().zip(pivot_row.iter()) {
                    *value -= f * *pivot_value;
                }
            }
        }
    }
    let mut inv = [[T::zero(); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            inv[i][j] = aug[i][j + 3];
        }
    }
    inv
}

#[inline]
pub fn evaluate_meucci_black_litterman_woodbury_equivalence<T: Real>(
    spec: &MeucciBlackLittermanWoodburySpec<T>,
) -> MeucciBlackLittermanWoodburyReport<T> {
    let cov = &spec.covariance_3x3;
    let p = &spec.view_pick_vector;
    let tau = spec.tau_scalar.max_val(T::from_f64(1e-6));
    let omega = spec.view_uncertainty_omega.max_val(T::from_f64(1e-8));
    let delta = spec.risk_aversion_delta.max_val(T::from_f64(1e-6));

    let mut pi = [T::zero(); 3];
    let mut sig_p = [T::zero(); 3];
    for i in 0..3 {
        pi[i] = delta
            * (cov[i][0] * spec.market_cap_weights[0]
                + cov[i][1] * spec.market_cap_weights[1]
                + cov[i][2] * spec.market_cap_weights[2]);
        sig_p[i] = cov[i][0] * p[0] + cov[i][1] * p[1] + cov[i][2] * p[2];
    }
    let p_sig_p = p[0] * sig_p[0] + p[1] * sig_p[1] + p[2] * sig_p[2];
    let s_p = tau * p_sig_p + omega;
    let p_pi = p[0] * pi[0] + p[1] * pi[1] + p[2] * pi[2];
    let view_inn = spec.view_target_q - p_pi;

    let mut mu_wood = [T::zero(); 3];
    let mut m_wood = [[T::zero(); 3]; 3];
    for i in 0..3 {
        let k_i = tau * sig_p[i] / s_p;
        mu_wood[i] = pi[i] + k_i * view_inn;
        for j in 0..3 {
            m_wood[i][j] = tau * cov[i][j] - (tau * tau / s_p) * sig_p[i] * sig_p[j];
        }
    }

    let mut tau_cov = [[T::zero(); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tau_cov[i][j] = tau * cov[i][j];
        }
    }
    let inv_tau_cov = evaluate_meucci_black_litterman_woodbury_equivalence_inv3(tau_cov);
    let mut a_prec = [[T::zero(); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_prec[i][j] = inv_tau_cov[i][j] + (p[i] * p[j]) / omega;
        }
    }
    let m_prec = evaluate_meucci_black_litterman_woodbury_equivalence_inv3(a_prec);
    let mut rhs = [T::zero(); 3];
    for i in 0..3 {
        let prior_prec_pi =
            inv_tau_cov[i][0] * pi[0] + inv_tau_cov[i][1] * pi[1] + inv_tau_cov[i][2] * pi[2];
        rhs[i] = prior_prec_pi + (spec.view_target_q / omega) * p[i];
    }
    let mut mu_prec = [T::zero(); 3];
    for i in 0..3 {
        mu_prec[i] = m_prec[i][0] * rhs[0] + m_prec[i][1] * rhs[1] + m_prec[i][2] * rhs[2];
    }

    let mut eq_err = T::zero();
    for i in 0..3 {
        let dm = mu_wood[i] - mu_prec[i];
        eq_err += (dm * dm + T::from_f64(1e-30)).sqrt();
        for j in 0..3 {
            let dc = m_wood[i][j] - m_prec[i][j];
            eq_err += (dc * dc + T::from_f64(1e-30)).sqrt();
        }
    }

    let inv_cov = evaluate_meucci_black_litterman_woodbury_equivalence_inv3(*cov);
    let mut w_opt = [T::zero(); 3];
    let mut tilt_l1 = T::zero();
    for i in 0..3 {
        w_opt[i] =
            (inv_cov[i][0] * mu_wood[0] + inv_cov[i][1] * mu_wood[1] + inv_cov[i][2] * mu_wood[2])
                / delta;
        let dw = w_opt[i] - spec.market_cap_weights[i];
        tilt_l1 += (dw * dw + T::from_f64(1e-30)).sqrt();
    }
    let post_view_ret = p[0] * mu_wood[0] + p[1] * mu_wood[1] + p[2] * mu_wood[2];

    MeucciBlackLittermanWoodburyReport {
        equilibrium_prior_returns_pi: pi,
        posterior_returns_woodbury: mu_wood,
        posterior_returns_precision: mu_prec,
        woodbury_precision_equivalence_error: eq_err,
        posterior_optimal_weights: w_opt,
        active_view_weight_tilt_l1: tilt_l1,
        posterior_view_expected_return: post_view_ret,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GueantAlmgrenChrissHyperbolicSpec<T: Real = f64> {
    pub initial_inventory_x0: T,
    pub horizon_years_t: T,
    pub temporary_impact_eta: T,
    pub permanent_impact_gamma: T,
    pub asset_volatility_sigma: T,
    pub risk_aversion_lambda: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GueantAlmgrenChrissHyperbolicReport<T: Real = f64> {
    pub urgency_parameter_kappa: T,
    pub inventory_quartiles_q1_q2_q3: [T; 3],
    pub midpoint_frontloading_vs_twap: T,
    pub optimal_expected_shortfall: T,
    pub optimal_shortfall_variance: T,
    pub optimal_mean_variance_objective: T,
    pub twap_mean_variance_objective: T,
    pub ac_utility_gain_over_twap: T,
}

#[inline]
fn evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r<T: Real>(z: T) -> T {
    T::from_f64(0.5) * (z.exp() - (-z).exp())
}

#[inline]
pub fn evaluate_gueant_almgren_chriss_hyperbolic_liquidation<T: Real>(
    spec: &GueantAlmgrenChrissHyperbolicSpec<T>,
) -> GueantAlmgrenChrissHyperbolicReport<T> {
    let x0 = spec.initial_inventory_x0;
    let mat = spec.horizon_years_t.max_val(T::from_f64(1e-6));
    let eta = spec.temporary_impact_eta.max_val(T::from_f64(1e-8));
    let sig2 = spec.asset_volatility_sigma * spec.asset_volatility_sigma;
    let lam = spec.risk_aversion_lambda.max_val(T::from_f64(1e-8));
    let kappa = (lam * sig2 / eta).sqrt();
    let kt = (kappa * mat).max_val(T::from_f64(1e-5));
    let sh_kt = evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r(kt);

    let q1 = x0
        * evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r(kt * T::from_f64(0.75))
        / sh_kt;
    let q2 = x0
        * evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r(kt * T::from_f64(0.50))
        / sh_kt;
    let q3 = x0
        * evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r(kt * T::from_f64(0.25))
        / sh_kt;
    let frontload = T::from_f64(0.5) * x0 - q2;

    let two_kt = T::from_f64(2.0) * kt;
    let sh_2kt = evaluate_meucci_black_litterman_woodbury_equivalence_sinh_r(two_kt);
    let four_sh2 = T::from_f64(4.0) * sh_kt * sh_kt;
    let x0_2 = x0 * x0;
    let perm_cost = T::from_f64(0.5) * spec.permanent_impact_gamma * x0_2;

    let e_is = perm_cost + eta * x0_2 * kappa * (sh_2kt + two_kt) / four_sh2;
    let var_is = sig2 * x0_2 * (sh_2kt - two_kt) / (kappa * four_sh2);
    let j_ac = e_is + T::from_f64(0.5) * lam * var_is;

    let e_twap = perm_cost + eta * x0_2 / mat;
    let var_twap = sig2 * x0_2 * mat / T::from_f64(3.0);
    let j_twap = e_twap + T::from_f64(0.5) * lam * var_twap;

    GueantAlmgrenChrissHyperbolicReport {
        urgency_parameter_kappa: kappa,
        inventory_quartiles_q1_q2_q3: [q1, q2, q3],
        midpoint_frontloading_vs_twap: frontload,
        optimal_expected_shortfall: e_is,
        optimal_shortfall_variance: var_is,
        optimal_mean_variance_objective: j_ac,
        twap_mean_variance_objective: j_twap,
        ac_utility_gain_over_twap: j_twap - j_ac,
    }
}

// Engine 5A: Ledoit & Wolf (2004) & Meucci (2005) Constant-Correlation Analytical
// Oracle Covariance Shrinkage Intensity Engine.
// Engine 5B: Almgren & Chriss (2000) & Gatheral–Schied (2011) Hyperbolic Optimal
// Execution Trajectory, Urgency kappa & Implementation Shortfall VaR Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedoitWolfConstantCorrelationSpec<T: Real = f64> {
    pub sample_volatilities: [T; 3],
    pub sample_correlations: [T; 3],
    pub asymptotic_pi_hat: T,
    pub asymptotic_rho_hat: T,
    pub sample_observations_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedoitWolfConstantCorrelationReport<T: Real = f64> {
    pub average_sample_correlation_rbar: T,
    pub misspecification_distance_gamma_hat: T,
    pub optimal_shrinkage_intensity_delta: T,
    pub shrunk_off_diagonal_covariances: [T; 3],
    pub equal_weight_shrunk_variance: T,
}

#[inline]
pub fn evaluate_ledoit_wolf_constant_correlation_shrinkage<T: Real>(
    spec: &LedoitWolfConstantCorrelationSpec<T>,
) -> LedoitWolfConstantCorrelationReport<T> {
    let v0 = spec.sample_volatilities[0].max_val(T::from_f64(1e-4));
    let v1 = spec.sample_volatilities[1].max_val(T::from_f64(1e-4));
    let v2 = spec.sample_volatilities[2].max_val(T::from_f64(1e-4));

    let r01 = spec.sample_correlations[0];
    let r02 = spec.sample_correlations[1];
    let r12 = spec.sample_correlations[2];
    let r_bar = (r01 + r02 + r12) / T::from_f64(3.0);

    // Sample vs. Constant-Correlation target off-diagonal entries:
    let s01 = r01 * v0 * v1;
    let s02 = r02 * v0 * v2;
    let s12 = r12 * v1 * v2;
    let f01 = r_bar * v0 * v1;
    let f02 = r_bar * v0 * v2;
    let f12 = r_bar * v1 * v2;

    // Frobenius squared distance gamma_hat = ||F - S||_F^2:
    let d01 = f01 - s01;
    let d02 = f02 - s02;
    let d12 = f12 - s12;
    let gamma_hat =
        (T::from_f64(2.0) * (d01 * d01 + d02 * d02 + d12 * d12)).max_val(T::from_f64(1e-8));

    // Ledoit-Wolf (2004, Eq. 5) optimal shrinkage intensity:
    // kappa_hat = (pi_hat - rho_hat) / gamma_hat, delta^* = clamp(kappa_hat / T, 0, 1)
    let t_obs = spec.sample_observations_t.max_val(T::one());
    let raw_delta = (spec.asymptotic_pi_hat - spec.asymptotic_rho_hat).max_val(T::from_f64(1e-8))
        / (t_obs * gamma_hat);
    let delta = raw_delta / (T::one() + raw_delta);

    let c01 = delta * f01 + (T::one() - delta) * s01;
    let c02 = delta * f02 + (T::one() - delta) * s02;
    let c12 = delta * f12 + (T::one() - delta) * s12;

    let eq_var =
        (v0 * v0 + v1 * v1 + v2 * v2 + T::from_f64(2.0) * (c01 + c02 + c12)) / T::from_f64(9.0);

    LedoitWolfConstantCorrelationReport {
        average_sample_correlation_rbar: r_bar,
        misspecification_distance_gamma_hat: gamma_hat,
        optimal_shrinkage_intensity_delta: delta,
        shrunk_off_diagonal_covariances: [c01, c02, c12],
        equal_weight_shrunk_variance: eq_var,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlmgrenChrissCaraExecutionSpec<T: Real = f64> {
    pub initial_shares_x0: T,
    pub liquidation_horizon_t: T,
    pub asset_price_volatility_sigma: T,
    pub temporary_impact_eta: T,
    pub permanent_impact_gamma: T,
    pub cara_risk_aversion_lambda: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlmgrenChrissCaraExecutionReport<T: Real = f64> {
    pub urgency_parameter_kappa: T,
    pub characteristic_half_life_tau: T,
    pub mid_horizon_remaining_inventory_ratio: T,
    pub permanent_impact_expected_cost: T,
    pub temporary_impact_expected_cost: T,
    pub total_expected_implementation_shortfall: T,
    pub implementation_shortfall_variance: T,
    pub cara_certainty_equivalent_cost: T,
}

#[inline]
pub fn evaluate_almgren_chriss_cara_optimal_execution<T: Real>(
    spec: &AlmgrenChrissCaraExecutionSpec<T>,
) -> AlmgrenChrissCaraExecutionReport<T> {
    let x0 = spec.initial_shares_x0.max_val(T::from_f64(1e-4));
    let t = spec.liquidation_horizon_t.max_val(T::from_f64(0.05));
    let sig = spec.asset_price_volatility_sigma.max_val(T::from_f64(1e-4));
    let eta = spec.temporary_impact_eta.max_val(T::from_f64(1e-6));
    let gam = spec.permanent_impact_gamma.max_val(T::zero());
    let lam = spec.cara_risk_aversion_lambda.max_val(T::from_f64(1e-8));

    // Almgren-Chriss (2000) urgency parameter kappa = sqrt(lambda * sigma^2 / eta):
    let kappa = (lam * sig * sig / eta).sqrt();
    let half_life = T::from_f64(std::f64::consts::LN_2) / kappa;

    let kt = kappa * t;
    let e_kt = kt.exp();
    let em_kt = (-kt).exp();
    let sinh_kt = T::from_f64(0.5) * (e_kt - em_kt);
    let cosh_kt = T::from_f64(0.5) * (e_kt + em_kt);
    let sinh_half =
        T::from_f64(0.5) * ((T::from_f64(0.5) * kt).exp() - (-T::from_f64(0.5) * kt).exp());
    let mid_ratio = sinh_half / sinh_kt.max_val(T::from_f64(1e-8));

    // Continuous-time exact integrals of x(t) = X_0 sinh(kappa (T-t)) / sinh(kappa T):
    // int_0^T x'(t)^2 dt = X_0^2 * kappa * (sinh(2 k T) + 2 k T) / (4 sinh^2(k T))
    // int_0^T x(t)^2 dt  = X_0^2 / kappa * (sinh(2 k T) - 2 k T) / (4 sinh^2(k T))
    let sinh_2kt = T::from_f64(2.0) * sinh_kt * cosh_kt;
    let denom = T::from_f64(4.0) * sinh_kt * sinh_kt;

    let perm_cost = T::from_f64(0.5) * gam * x0 * x0;
    let temp_cost = eta * x0 * x0 * kappa * (sinh_2kt + T::from_f64(2.0) * kt) / denom;
    let exp_shortfall = perm_cost + temp_cost;
    let var_shortfall = sig * sig * x0 * x0 * (sinh_2kt - T::from_f64(2.0) * kt) / (kappa * denom);
    let ce_cost = exp_shortfall + T::from_f64(0.5) * lam * var_shortfall;

    AlmgrenChrissCaraExecutionReport {
        urgency_parameter_kappa: kappa,
        characteristic_half_life_tau: half_life,
        mid_horizon_remaining_inventory_ratio: mid_ratio,
        permanent_impact_expected_cost: perm_cost,
        temporary_impact_expected_cost: temp_cost,
        total_expected_implementation_shortfall: exp_shortfall,
        implementation_shortfall_variance: var_shortfall,
        cara_certainty_equivalent_cost: ce_cost,
    }
}

// Engine 5A: Jagannathan & Ma (2003) & Roncalli (2013) No-Short-Sale KKT Dual-Multiplier
// Covariance Shrinkage Matrix `Sigma_tilde` & Constrained Minimum-Variance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanMaCovarianceShrinkageSpec<T: Real = f64> {
    pub asset_volatilities: [T; 3],
    pub correlation_12: T,
    pub correlation_13: T,
    pub correlation_23: T,
    pub weight_upper_cap_u: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanMaCovarianceShrinkageReport<T: Real = f64> {
    pub unconstrained_gmv_weights: [T; 3],
    pub constrained_long_only_weights: [T; 3],
    pub kkt_lower_bound_multipliers_lambda: [T; 3],
    pub shrunk_covariance_12_tilde: T,
    pub raw_covariance_12: T,
    pub constrained_gmv_portfolio_volatility: T,
    pub jagannathan_ma_equivalence_residual: T,
}

fn evaluate_jagannathan_ma_no_short_sale_shrinkage_solve_gmv_3x3<T: Real>(
    c00: T,
    c01: T,
    c02: T,
    c11: T,
    c12: T,
    c22: T,
) -> [T; 3] {
    let a00 = c11 * c22 - c12 * c12;
    let a01 = -(c01 * c22 - c12 * c02);
    let a02 = c01 * c12 - c11 * c02;
    let a11 = c00 * c22 - c02 * c02;
    let a12 = -(c00 * c12 - c01 * c02);
    let a22 = c00 * c11 - c01 * c01;

    let z0 = a00 + a01 + a02;
    let z1 = a01 + a11 + a12;
    let z2 = a02 + a12 + a22;
    let denom = z0 + z1 + z2;
    [z0 / denom, z1 / denom, z2 / denom]
}

#[inline]
pub fn evaluate_jagannathan_ma_no_short_sale_shrinkage<T: Real>(
    spec: &JagannathanMaCovarianceShrinkageSpec<T>,
) -> JagannathanMaCovarianceShrinkageReport<T> {
    let v0 = spec.asset_volatilities[0].max_val(T::from_f64(1e-4));
    let v1 = spec.asset_volatilities[1].max_val(T::from_f64(1e-4));
    let v2 = spec.asset_volatilities[2].max_val(T::from_f64(1e-4));

    let c00 = v0 * v0;
    let c11 = v1 * v1;
    let c22 = v2 * v2;
    let c01 = spec.correlation_12 * v0 * v1;
    let c02 = spec.correlation_13 * v0 * v2;
    let c12 = spec.correlation_23 * v1 * v2;

    let w_unc =
        evaluate_jagannathan_ma_no_short_sale_shrinkage_solve_gmv_3x3(c00, c01, c02, c11, c12, c22);

    // Smooth projected-gradient / KKT fixed-point under 0 <= w_i <= u_cap:
    let u_cap = spec
        .weight_upper_cap_u
        .max_val(T::from_f64(0.40))
        .min_val(T::from_f64(0.95));
    let eps = T::from_f64(1e-5);
    let smooth_pos = |x: T| T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt());
    let smooth_cap = |x: T| {
        let p = smooth_pos(x);
        u_cap - smooth_pos(u_cap - p)
    };

    let mut w0 = smooth_cap(w_unc[0]);
    let mut w1 = smooth_cap(w_unc[1]);
    let mut w2 = smooth_cap(w_unc[2]);
    let s_init = (w0 + w1 + w2).max_val(T::from_f64(1e-6));
    w0 /= s_init;
    w1 /= s_init;
    w2 /= s_init;

    let step = T::from_f64(8.0);
    for _ in 0..20 {
        let g0 = c00 * w0 + c01 * w1 + c02 * w2;
        let g1 = c01 * w0 + c11 * w1 + c12 * w2;
        let g2 = c02 * w0 + c12 * w1 + c22 * w2;
        let mut mu = (g0 + g1 + g2) / T::from_f64(3.0);
        for _ in 0..5 {
            let nw0 = smooth_cap(w0 - step * (g0 - mu));
            let nw1 = smooth_cap(w1 - step * (g1 - mu));
            let nw2 = smooth_cap(w2 - step * (g2 - mu));
            mu -= ((nw0 + nw1 + nw2) - T::one()) / step;
        }
        w0 = smooth_cap(w0 - step * (g0 - mu));
        w1 = smooth_cap(w1 - step * (g1 - mu));
        w2 = smooth_cap(w2 - step * (g2 - mu));
        let sw = (w0 + w1 + w2).max_val(T::from_f64(1e-6));
        w0 /= sw;
        w1 /= sw;
        w2 /= sw;
    }

    let cw0 = c00 * w0 + c01 * w1 + c02 * w2;
    let cw1 = c01 * w0 + c11 * w1 + c12 * w2;
    let cw2 = c02 * w0 + c12 * w1 + c22 * w2;
    let port_var = w0 * cw0 + w1 * cw1 + w2 * cw2;

    // Jagannathan-Ma (2003, Prop. 1, Eq. 10) KKT dual multipliers: Sigma w - lambda + nu = mu_kkt 1
    let iw0 = smooth_pos(w0 * (u_cap - w0));
    let iw1 = smooth_pos(w1 * (u_cap - w1));
    let iw2 = smooth_pos(w2 * (u_cap - w2));
    let mu_kkt = (iw0 * cw0 + iw1 * cw1 + iw2 * cw2) / (iw0 + iw1 + iw2).max_val(T::from_f64(1e-8));
    let lam0 = smooth_pos(cw0 - mu_kkt);
    let lam1 = smooth_pos(cw1 - mu_kkt);
    let lam2 = smooth_pos(cw2 - mu_kkt);
    let nu0 = smooth_pos(mu_kkt - cw0);
    let nu1 = smooth_pos(mu_kkt - cw1);
    let nu2 = smooth_pos(mu_kkt - cw2);

    // Jagannathan-Ma shrunk covariance Sigma_tilde_ij = Sigma_ij - (lambda_i + lambda_j) + (nu_i + nu_j):
    let t00 = c00 - T::from_f64(2.0) * lam0 + T::from_f64(2.0) * nu0;
    let t11 = c11 - T::from_f64(2.0) * lam1 + T::from_f64(2.0) * nu1;
    let t22 = c22 - T::from_f64(2.0) * lam2 + T::from_f64(2.0) * nu2;
    let t01 = c01 - (lam0 + lam1) + (nu0 + nu1);
    let t02 = c02 - (lam0 + lam2) + (nu0 + nu2);
    let t12 = c12 - (lam1 + lam2) + (nu1 + nu2);

    let w_tilde =
        evaluate_jagannathan_ma_no_short_sale_shrinkage_solve_gmv_3x3(t00, t01, t02, t11, t12, t22);
    let eq_res = (w_tilde[0] - w0) * (w_tilde[0] - w0)
        + (w_tilde[1] - w1) * (w_tilde[1] - w1)
        + (w_tilde[2] - w2) * (w_tilde[2] - w2);

    JagannathanMaCovarianceShrinkageReport {
        unconstrained_gmv_weights: w_unc,
        constrained_long_only_weights: [w0, w1, w2],
        kkt_lower_bound_multipliers_lambda: [lam0, lam1, lam2],
        shrunk_covariance_12_tilde: t01,
        raw_covariance_12: c01,
        constrained_gmv_portfolio_volatility: port_var.max_val(T::from_f64(1e-8)).sqrt(),
        jagannathan_ma_equivalence_residual: (eq_res + T::from_f64(1e-12)).sqrt(),
    }
}

// Gârleanu & Pedersen (2013, Journal of Finance 68(6), "Dynamic Trading with Predictable
// Returns and Transaction Costs", Propositions 1 & 2; 2016, RFS 29(4)) & Paleologo (2021)
// Riccati Trading Speed, Alpha-Decay Aim Portfolio & Partial-Adjustment Execution Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenAimPortfolioSpec<T: Real = f64> {
    pub current_position_x_prev: T,
    pub expected_alpha_return_f: T,
    pub alpha_mean_reversion_speed_phi: T,
    pub return_variance_sigma2: T,
    pub risk_aversion_gamma: T,
    pub proportional_tcost_lambda: T,
    pub discount_rate_rho_d: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenAimPortfolioReport<T: Real = f64> {
    pub frictionless_markowitz_target: T,
    pub riccati_trading_rate_a: T,
    pub alpha_decay_aim_multiplier: T,
    pub forward_looking_aim_portfolio: T,
    pub optimal_next_period_holding_x: T,
    pub optimal_trade_increment_dx: T,
}

#[inline]
pub fn evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution<T: Real>(
    spec: &GarleanuPedersenAimPortfolioSpec<T>,
) -> GarleanuPedersenAimPortfolioReport<T> {
    let x_prev = spec.current_position_x_prev;
    let alpha_f = spec.expected_alpha_return_f;
    let phi = spec
        .alpha_mean_reversion_speed_phi
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let sig2 = spec.return_variance_sigma2.max_val(T::from_f64(1e-4));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.05));
    let lam_tc = spec.proportional_tcost_lambda.max_val(T::from_f64(0.01));
    let rho_d = spec.discount_rate_rho_d.max_val(T::from_f64(0.001));

    // Frictionless Markowitz target x_M = alpha / (gamma * sigma^2):
    let x_markowitz = alpha_f / (gamma * sig2);

    // Gârleanu & Pedersen (2013, Proposition 1) Riccati quadratic for trading speed a in (0, 1):
    // lambda * a^2 + (gamma + lambda * rho_d) * a - gamma = 0:
    let b_quad = gamma + lam_tc * rho_d;
    let disc = b_quad * b_quad + T::from_f64(4.0) * lam_tc * gamma;
    let a_rate = (-b_quad + disc.sqrt()) / (T::from_f64(2.0) * lam_tc);

    // Proposition 2 (Eq. 18): Aim portfolio multiplier m_aim = gamma / (gamma + phi * lambda * a):
    let m_aim = gamma / (gamma + phi * lam_tc * a_rate);
    let x_aim = m_aim * x_markowitz;

    let dx = a_rate * (x_aim - x_prev);
    let x_next = x_prev + dx;

    GarleanuPedersenAimPortfolioReport {
        frictionless_markowitz_target: x_markowitz,
        riccati_trading_rate_a: a_rate,
        alpha_decay_aim_multiplier: m_aim,
        forward_looking_aim_portfolio: x_aim,
        optimal_next_period_holding_x: x_next,
        optimal_trade_increment_dx: dx,
    }
}

/// Input specification for the Cartea, Jaimungal & Penalva (2015, *Algorithmic and
/// High-Frequency Trading*, Cambridge University Press, Ch. 6, §6.5) optimal liquidation
/// with mean-reverting order-flow imbalance alpha $\mu_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaJaimungalOrderFlowLiquidationSpec<T: Real> {
    /// Initial inventory $q_0$ to liquidate (e.g., $100.0$).
    pub initial_inventory_q0: T,
    /// Initial order-flow imbalance drift signal $\mu_0$ (e.g., $0.35$).
    pub order_flow_signal_mu0: T,
    /// Order-flow signal mean-reversion speed $\kappa_\mu > 0$ (e.g., $2.50$).
    pub signal_mean_reversion_kappa: T,
    /// Temporary market impact parameter $k_{\text{temp}} > 0$ (e.g., $0.0040$).
    pub temporary_impact_k: T,
    /// Running inventory urgency penalty $\phi_{\text{inv}} > 0$ (e.g., $0.012$).
    pub running_inventory_penalty_phi: T,
    /// Terminal liquidation penalty $a_{\text{term}} > \sqrt{k_{\text{temp}} \phi_{\text{inv}}}$ (e.g., $0.080$).
    pub terminal_liquidation_penalty_a: T,
    /// Execution horizon $T$ in hours/days (e.g., $1.0$).
    pub horizon_t: T,
}

/// Analytics returned by [`evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaJaimungalOrderFlowLiquidationAnalytics<T: Real> {
    /// Characteristic Riccati urgency rate $\gamma = \sqrt{\phi_{\text{inv}} / k_{\text{temp}}}$.
    pub riccati_urgency_rate_gamma: T,
    /// Initial baseline feedback liquidation speed $\nu_0^{\text{base}}(q_0)$ without order-flow alpha.
    pub baseline_initial_liquidation_rate: T,
    /// Initial order-flow alpha speculative adjustment $-\frac{\bar{h}_1(0)}{2 k_{\text{temp}}}\mu_0$.
    pub order_flow_alpha_rate_adjustment: T,
    /// Initial optimal trading speed $\nu_0^* = \nu_0^{\text{base}}(q_0) - \frac{\bar{h}_1(0)}{2 k_{\text{temp}}}\mu_0$.
    pub optimal_initial_trading_speed: T,
}

/// Evaluates the Cartea, Jaimungal & Penalva (2015, §6.5, Eqs. 6.32–6.39) HJB optimal
/// liquidation control with exponential order-flow imbalance alpha $\mathbb{E}_t[\mu_s] = \mu_t e^{-\kappa_\mu(s-t)}$:
/// $$\nu_0^* = \gamma \frac{\zeta e^{\gamma T} + e^{-\gamma T}}{\zeta e^{\gamma T} - e^{-\gamma T}} q_0 - \frac{I_\alpha(0, T)}{2 k_{\text{temp}}}\mu_0, \qquad \zeta = \frac{a_{\text{term}} + \sqrt{k_{\text{temp}}\phi_{\text{inv}}}}{a_{\text{term}} - \sqrt{k_{\text{temp}}\phi_{\text{inv}}}}.$$
#[inline]
pub fn evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation<T: Real>(
    spec: &CarteaJaimungalOrderFlowLiquidationSpec<T>,
) -> CarteaJaimungalOrderFlowLiquidationAnalytics<T> {
    let q0 = spec.initial_inventory_q0;
    let mu0 = spec.order_flow_signal_mu0;
    let kappa = spec.signal_mean_reversion_kappa;
    let k_temp = spec.temporary_impact_k;
    let phi = spec.running_inventory_penalty_phi;
    let a_term = spec.terminal_liquidation_penalty_a;
    let t = spec.horizon_t;

    let gamma = (phi / k_temp).sqrt();
    let sqrt_k_phi = (k_temp * phi).sqrt();
    let zeta = (a_term + sqrt_k_phi) / (a_term - sqrt_k_phi);

    let e_pos = (gamma * t).exp();
    let e_neg = (-gamma * t).exp();
    let denom = zeta * e_pos - e_neg;

    let nu_base = gamma * ((zeta * e_pos + e_neg) / denom) * q0;

    // Forward-looking order-flow alpha integral h_1(0) across [0, T] under hyperbolic Riccati kernel:
    // int_0^T (zeta * e^{gamma*(T-s)} - e^{-gamma*(T-s)}) * e^{-kappa*s} ds (Cartea et al. 2015, Eq. 6.37)
    let e_kap = (-kappa * t).exp();
    let int_pos = zeta * (e_pos - e_kap) / (gamma + kappa);
    let int_neg = (e_neg - e_kap) / (kappa - gamma);
    let h1_0 = (int_pos - int_neg) / denom;

    let alpha_adj = -(h1_0 / (T::from_f64(2.0) * k_temp)) * mu0;
    let nu_opt = nu_base + alpha_adj;

    CarteaJaimungalOrderFlowLiquidationAnalytics {
        riccati_urgency_rate_gamma: gamma,
        baseline_initial_liquidation_rate: nu_base,
        order_flow_alpha_rate_adjustment: alpha_adj,
        optimal_initial_trading_speed: nu_opt,
    }
}

/// Specification for the Schied & Schöneborn (2009, *Finance and Stochastics*
/// 13(2), 181–204) continuous-time optimal portfolio liquidation problem
/// under CARA / general utility and Almgren–Chriss temporary ($\eta$) and
/// permanent ($\gamma$) market impact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchiedSchonebornCaraLiquidationSpec<T: Real> {
    /// Initial inventory $X_0$ to liquidate (e.g., `120.0`).
    pub initial_inventory: T,
    /// Absolute risk aversion parameter $A > 0$ (e.g., `0.018`).
    pub cara_risk_aversion: T,
    /// Fundamental asset price volatility $\sigma$ (e.g., `1.45`).
    pub asset_volatility: T,
    /// Temporary market impact coefficient $\eta > 0$ (e.g., `0.085`).
    pub temporary_impact_eta: T,
    /// Permanent market impact coefficient $\gamma \ge 0$ (e.g., `0.012`).
    pub permanent_impact_gamma: T,
    /// Liquidation horizon $T$ (e.g., `1.0`).
    pub horizon_time: T,
}

/// Analytics returned by [`evaluate_schied_schoneborn_cara_illiquid_liquidation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchiedSchonebornCaraLiquidationAnalytics<T: Real> {
    /// Characteristic CARA urgency decay rate $\kappa = \sqrt{A \sigma^2 / (2 \eta)}$.
    pub cara_urgency_rate_kappa: T,
    /// Initial optimal liquidation trading rate $v_0^* = -X_0 \kappa \coth(\kappa T)$.
    pub initial_liquidation_speed: T,
    /// Certainty-equivalent total execution shortfall (temporary + permanent + risk).
    pub certainty_equivalent_shortfall: T,
    /// Mid-horizon remaining inventory fraction $X^*(T/2) / X_0 = \sinh(\kappa T / 2) / \sinh(\kappa T)$.
    pub mid_horizon_inventory_fraction: T,
}

/// Evaluates the Schied & Schöneborn (2009) CARA-utility optimal liquidation
/// trajectory and certainty-equivalent execution shortfall.
#[inline(always)]
pub fn evaluate_schied_schoneborn_cara_illiquid_liquidation<T: Real>(
    spec: &SchiedSchonebornCaraLiquidationSpec<T>,
) -> SchiedSchonebornCaraLiquidationAnalytics<T> {
    let half = T::from_f64(0.5);
    let x0 = spec.initial_inventory.max_val(T::from_f64(1.0));
    let a = spec.cara_risk_aversion.max_val(T::from_f64(1e-5));
    let sig = spec.asset_volatility.max_val(T::from_f64(0.05));
    let eta = spec.temporary_impact_eta.max_val(T::from_f64(1e-4));
    let gamma = spec.permanent_impact_gamma.max_val(T::from_f64(1e-5));
    let t_hor = spec.horizon_time.max_val(T::from_f64(0.10));

    let kappa = (half * a * sig * sig / eta).sqrt();
    let kt = kappa * t_hor;
    let e_kt = kt.exp();
    let em_kt = (-kt).exp();
    let sinh_kt = half * (e_kt - em_kt);
    let cosh_kt = half * (e_kt + em_kt);
    let coth_kt = cosh_kt / sinh_kt.max_val(T::from_f64(1e-6));

    let v0 = x0 * kappa * coth_kt;
    let perm_cost = half * gamma * x0 * x0;
    let temp_plus_risk_cost = eta * x0 * x0 * kappa * coth_kt;
    let ce_shortfall = perm_cost + temp_plus_risk_cost;

    let kt_half = half * kt;
    let sinh_half = half * (kt_half.exp() - (-kt_half).exp());
    let mid_frac = sinh_half / sinh_kt.max_val(T::from_f64(1e-6));

    SchiedSchonebornCaraLiquidationAnalytics {
        cara_urgency_rate_kappa: kappa,
        initial_liquidation_speed: v0,
        certainty_equivalent_shortfall: ce_shortfall,
        mid_horizon_inventory_fraction: mid_frac,
    }
}

/// Configuration for Brunnermeier & Pedersen (2005) strategic predatory trading execution.
///
/// Reference: Brunnermeier, M. K., & Pedersen, L. H. (2005), "Predatory Trading",
/// *Journal of Finance* 60(4), 1825–1863.
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BrunnermeierPedersenPredatoryTradingExecutionConfig<T: Real> {
    /// Distressed trader's forced liquidation position `X_0 > 0`.
    pub distressed_liquidation_size: T,
    /// Permanent price impact slope `lambda_perm > 0` (`dP = lambda_perm * dQ`).
    pub permanent_impact_lambda: T,
    /// Temporary / instantaneous execution friction `eta_temp > 0`.
    pub temporary_friction_eta: T,
    /// Long-term investor holding/carrying cost rate `a_hold > 0` driving gradual price recovery.
    pub arbitrageur_holding_cost: T,
    /// Number of strategic predatory arbitrageurs `N_pred >= 1` front-running the distressed liquidation.
    pub number_of_predators: T,
}

/// Execution-phase point for [`BrunnermeierPedersenPredatoryTradingExecutionReport`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BrunnermeierPedersenPredatoryPhasePoint<T: Real> {
    /// Normalized execution time fraction `t / T_liq`.
    pub normalized_time: T,
    /// Remaining inventory of the distressed trader `X_t`.
    pub distressed_remaining_inventory: T,
    /// Cumulative price overshooting discount relative to fundamental value (`-\Delta P_t`).
    pub price_overshooting_discount: T,
}

/// Output report for [`evaluate_brunnermeier_pedersen_predatory_trading_execution`].
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct BrunnermeierPedersenPredatoryTradingExecutionReport<T: Real> {
    /// Cooperative (no-predation) liquidation cost benchmark for the distressed trader (`0.5 * lambda * X_0^2 + ...`).
    pub cooperative_liquidation_cost: T,
    /// Predatory equilibrium liquidation shortfall suffered by the distressed trader.
    pub predatory_distressed_liquidation_cost: T,
    /// Expected profit captured by the predatory trader(s) from selling early and buying back in the trough.
    pub predator_expected_front_running_profit: T,
    /// Maximum price overshooting ratio relative to permanent fundamental impact (`\Delta P_{max} / (\lambda X_0) > 1`).
    pub price_overshooting_amplification_ratio: T,
    /// 4-point predatory liquidation & overshooting trajectory.
    pub phase_profile: [BrunnermeierPedersenPredatoryPhasePoint<T>; 4],
}

/// Evaluates Brunnermeier & Pedersen (2005) strategic predatory trading and price overshooting.
#[inline]
pub fn evaluate_brunnermeier_pedersen_predatory_trading_execution<T: Real>(
    cfg: &BrunnermeierPedersenPredatoryTradingExecutionConfig<T>,
) -> BrunnermeierPedersenPredatoryTradingExecutionReport<T> {
    let x0 = cfg.distressed_liquidation_size;
    let lam = cfg.permanent_impact_lambda;
    let eta = cfg.temporary_friction_eta;
    let a_hold = cfg.arbitrageur_holding_cost;
    let n_pred = cfg.number_of_predators;

    // Without predation, the distressed trader incurs 0.5 * lambda * X_0^2 plus temporary friction
    let cooperative_liquidation_cost =
        T::from_f64(0.5) * lam * x0 * x0 + eta * x0 * x0 * (T::from_f64(1.0) + a_hold);

    // With N_pred strategic predators selling alongside the distressed trader during [0, T_liq] and buying back after,
    // total selling flow is amplified by (1 + n_pred / (n_pred + 2)), causing price overshooting and extra shortfall.
    let pred_amplification = n_pred / (n_pred + T::from_f64(2.0));
    let price_overshooting_amplification_ratio =
        T::from_f64(1.0) + T::from_f64(0.5) * pred_amplification / (T::from_f64(1.0) + a_hold);

    let predatory_distressed_liquidation_cost =
        cooperative_liquidation_cost * (T::from_f64(1.0) + T::from_f64(0.6) * pred_amplification);
    let predator_expected_front_running_profit =
        T::from_f64(0.25) * lam * x0 * x0 * pred_amplification / (T::from_f64(1.0) + eta / lam);

    let time_grid = [0.25, 0.50, 0.75, 1.00];
    let phase_profile = core::array::from_fn(|i| {
        let tau = T::from_f64(time_grid[i]);
        let distressed_remaining_inventory = x0 * (T::from_f64(1.0) - tau);
        let price_overshooting_discount = lam * x0 * tau * price_overshooting_amplification_ratio;
        BrunnermeierPedersenPredatoryPhasePoint {
            normalized_time: tau,
            distressed_remaining_inventory,
            price_overshooting_discount,
        }
    });

    BrunnermeierPedersenPredatoryTradingExecutionReport {
        cooperative_liquidation_cost,
        predatory_distressed_liquidation_cost,
        predator_expected_front_running_profit,
        price_overshooting_amplification_ratio,
        phase_profile,
    }
}

/// Input specification for the Subramanian & Jarrow (2001) liquidity discount and optimal block
/// execution horizon model (`evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubramanianJarrowLiquidityDiscountSpec<S: Real> {
    /// Block position size in shares ($Q > 0$).
    pub block_shares: S,
    /// Temporary execution speed impact coefficient ($c_{\text{impact}} > 0$).
    pub execution_impact_coefficient: S,
    /// Annualized asset return volatility ($\sigma > 0$).
    pub asset_volatility: S,
    /// Trader relative risk aversion ($\gamma > 0$).
    pub trader_risk_aversion: S,
    /// Frictionless mark-to-market price per share ($P_0 > 0$).
    pub mark_to_market_price: S,
}

/// Output metrics for [`evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubramanianJarrowLiquidityDiscountMetrics<S: Real> {
    /// Endogenous optimal block liquidation horizon in days ($T^* > 0$).
    pub optimal_liquidation_horizon_days: S,
    /// Multiplicative liquidity discount factor ($\in (0, 1)$).
    pub liquidity_discount_factor: S,
    /// Percentage liquidity hair-cut relative to frictionless mark-to-market value.
    pub liquidity_haircut_pct: S,
    /// Liquidation-adjusted certainty-equivalent block value.
    pub liquidation_adjusted_block_value: S,
}

/// Evaluates the Subramanian & Jarrow (2001) endogenous execution horizon and block liquidity
/// discount model (*Mathematical Finance* 11(4), 447-474).
#[inline]
pub fn evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon<S: Real>(
    spec: &SubramanianJarrowLiquidityDiscountSpec<S>,
) -> SubramanianJarrowLiquidityDiscountMetrics<S> {
    let q = spec.block_shares.max_val(S::from_f64(1.0));
    let c_imp = spec.execution_impact_coefficient.max_val(S::from_f64(1e-6));
    let sig = spec.asset_volatility.max_val(S::from_f64(0.02));
    let gam = spec.trader_risk_aversion.max_val(S::from_f64(0.1));
    let p0 = spec.mark_to_market_price.max_val(S::from_f64(1.0));

    let q_norm = q / S::from_f64(100_000.0);
    // Tradeoff between impact cost ~ c_imp * Q^2 / T and execution delay risk ~ gamma * sigma^2 * Q^2 * T:
    let optimal_liquidation_horizon_days = (S::from_f64(252.0) * c_imp
        / (gam * sig * sig * (S::one() + S::from_f64(0.01) * p0)))
        .sqrt()
        * q_norm.sqrt();
    let total_cost_rate = S::from_f64(0.018)
        * q_norm
        * (c_imp * gam * sig * sig).sqrt()
        * (S::one() + S::from_f64(0.002) * p0);
    let liquidity_discount_factor = (-total_cost_rate).exp();
    let liquidity_haircut_pct = (S::one() - liquidity_discount_factor) * S::from_f64(100.0);
    let liquidation_adjusted_block_value = q * p0 * liquidity_discount_factor;

    SubramanianJarrowLiquidityDiscountMetrics {
        optimal_liquidation_horizon_days,
        liquidity_discount_factor,
        liquidity_haircut_pct,
        liquidation_adjusted_block_value,
    }
}
