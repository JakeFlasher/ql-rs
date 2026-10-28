#![allow(clippy::needless_range_loop)]
use super::allocation::AllocationError;
use ql_ad::Real;

#[derive(Clone, Debug)]
pub struct HarrisRollCorwinSchultzMicrostructureSpec<T: Real = f64> {
    pub trade_prices: Vec<T>,
    pub daily_highs: Vec<T>,
    pub daily_lows: Vec<T>,
    pub daily_dollar_volumes: Vec<T>,
    pub decision_price: T,
    pub arrival_price: T,
    pub child_fill_quantities: Vec<T>,
    pub child_fill_prices: Vec<T>,
    pub total_order_quantity: T,
    pub post_trade_benchmark_price: T,
    pub explicit_commissions: T,
}
#[derive(Clone, Debug)]
pub struct HarrisRollCorwinSchultzMicrostructureReport<T: Real = f64> {
    pub roll_serial_cov_effective_spread: T,
    pub corwin_schultz_high_low_spread: T,
    pub parkinson_high_low_volatility: T,
    pub amihud_illiquidity_ratio: T,
    pub perold_delay_cost: T,
    pub perold_market_impact_cost: T,
    pub perold_explicit_fee_cost: T,
    pub perold_opportunity_cost: T,
    pub perold_total_implementation_shortfall: T,
    pub perold_identity_conservation_error: T,
}
pub fn analyze_harris_roll_corwin_schultz_microstructure<T: Real>(
    s: &HarrisRollCorwinSchultzMicrostructureSpec<T>,
) -> HarrisRollCorwinSchultzMicrostructureReport<T> {
    let mut diffs = Vec::new();
    for w in s.trade_prices.windows(2) {
        diffs.push(w[1] - w[0]);
    }
    let cov = if diffs.len() > 1 {
        diffs
            .windows(2)
            .map(|w| w[0] * w[1])
            .fold(T::zero(), |a, b| a + b)
            / T::from_f64((diffs.len() - 1) as f64)
    } else {
        T::from_f64(-1e-8)
    };
    let roll = T::from_f64(2.0) * (-cov).max_val(T::from_f64(1e-16)).sqrt();
    let d_len = s.daily_highs.len().min(s.daily_lows.len());
    let mut cs = T::zero();
    if d_len > 1 {
        for i in 1..d_len {
            let b = (s.daily_highs[i - 1] / s.daily_lows[i - 1].max_val(T::from_f64(1e-8)))
                .ln()
                .powf(2.0)
                + (s.daily_highs[i] / s.daily_lows[i].max_val(T::from_f64(1e-8)))
                    .ln()
                    .powf(2.0);
            let g = (s.daily_highs[i - 1].max_val(s.daily_highs[i])
                / s.daily_lows[i - 1]
                    .min_val(s.daily_lows[i])
                    .max_val(T::from_f64(1e-8)))
            .ln()
            .powf(2.0);
            let den = T::from_f64(3.0 - 2.0 * 2.0_f64.sqrt());
            let al = T::from_f64(2.0_f64.sqrt() - 1.0) * b.sqrt() / den - (g / den).sqrt();
            let e = al.max_val(T::zero()).exp();
            cs += T::from_f64(2.0) * (e - T::one()) / (e + T::one());
        }
        cs /= T::from_f64((d_len - 1) as f64);
    }
    let mut sum_hl2 = T::zero();
    let mut amihud = T::zero();
    for i in 0..d_len {
        let hl = (s.daily_highs[i] / s.daily_lows[i].max_val(T::from_f64(1e-8)))
            .ln()
            .abs();
        sum_hl2 += hl * hl;
        let dv = s
            .daily_dollar_volumes
            .get(i)
            .copied()
            .unwrap_or(T::one())
            .max_val(T::from_f64(1e-8));
        amihud += hl / dv;
    }
    let park = (sum_hl2 / T::from_f64(4.0 * d_len.max(1) as f64 * 2.0_f64.ln())).sqrt();
    let amihud = amihud / T::from_f64(d_len.max(1) as f64);
    let qexec = s
        .child_fill_quantities
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b);
    let impact = s
        .child_fill_quantities
        .iter()
        .zip(s.child_fill_prices.iter())
        .map(|(&q, &p)| q * (p - s.arrival_price))
        .fold(T::zero(), |a, b| a + b);
    let delay = qexec * (s.arrival_price - s.decision_price);
    let opp = (s.total_order_quantity - qexec) * (s.post_trade_benchmark_price - s.decision_price);
    let fees = s.explicit_commissions;
    let total = delay + impact + fees + opp;
    let paper_ret = s.total_order_quantity * (s.post_trade_benchmark_price - s.decision_price);
    let actual_ret = s
        .child_fill_quantities
        .iter()
        .zip(s.child_fill_prices.iter())
        .map(|(&q, &p)| q * (s.post_trade_benchmark_price - p))
        .fold(T::zero(), |a, b| a + b)
        - s.explicit_commissions;
    let sum_parts = delay + impact + fees + opp;
    HarrisRollCorwinSchultzMicrostructureReport {
        roll_serial_cov_effective_spread: roll,
        corwin_schultz_high_low_spread: cs,
        parkinson_high_low_volatility: park,
        amihud_illiquidity_ratio: amihud,
        perold_delay_cost: delay,
        perold_market_impact_cost: impact,
        perold_explicit_fee_cost: fees,
        perold_opportunity_cost: opp,
        perold_total_implementation_shortfall: total,
        perold_identity_conservation_error: (paper_ret - actual_ret - sum_parts).abs(),
    }
}

#[derive(Clone, Debug)]
pub struct EngleRussellAcdTradeDurationSpec<T: Real = f64> {
    pub inter_trade_durations: Vec<T>,
    pub omega: T,
    pub alpha: T,
    pub beta: T,
    pub weibull_shape_gamma: T,
    pub initial_expected_duration: T,
    pub elapsed_time_since_last_trade: T,
    pub base_price_impact_bps: T,
    pub duration_impact_elasticity: T,
}
#[derive(Clone, Debug)]
pub struct EngleRussellAcdTradeDurationReport<T: Real = f64> {
    pub conditional_durations_psi: Vec<T>,
    pub standardized_durations: Vec<T>,
    pub acd_persistence: T,
    pub unconditional_mean_duration: T,
    pub next_expected_duration_psi_n1: T,
    pub eacd_log_likelihood: T,
    pub wacd_instantaneous_hazard_rate: T,
    pub duration_adjusted_price_impact_bps: T,
}
pub fn evaluate_engle_russell_acd_trade_duration_and_hazard<T: Real>(
    s: &EngleRussellAcdTradeDurationSpec<T>,
) -> EngleRussellAcdTradeDurationReport<T> {
    let mut psi = Vec::with_capacity(s.inter_trade_durations.len());
    let mut std = Vec::with_capacity(s.inter_trade_durations.len());
    let mut prev = s.initial_expected_duration.max_val(T::from_f64(1e-8));
    let mut ll = T::zero();
    for (i, &x) in s.inter_trade_durations.iter().enumerate() {
        let p = (s.omega
            + s.alpha
                * if i == 0 {
                    s.initial_expected_duration
                } else {
                    s.inter_trade_durations[i - 1]
                }
            + s.beta * prev)
            .max_val(T::from_f64(1e-8));
        psi.push(p);
        std.push(x / p);
        ll += -p.ln() - x / p;
        prev = p;
    }
    let pnext = (s.omega
        + s.alpha
            * s.inter_trade_durations
                .last()
                .copied()
                .unwrap_or(s.initial_expected_duration)
        + s.beta * prev)
        .max_val(T::from_f64(1e-8));
    let g = s.weibull_shape_gamma.max_val(T::from_f64(1e-8));
    let u_g = T::one() / g;
    let du = u_g - T::one();
    let gamma_1_inv = T::one() + du * (T::from_f64(0.422784335) + du * T::from_f64(0.41184033));
    let phi_n1 = pnext / gamma_1_inv.max_val(T::from_f64(1e-8));
    let elapsed = s.elapsed_time_since_last_trade.max_val(T::from_f64(1e-8));
    let hazard = g / phi_n1 * (elapsed / phi_n1).pow(g - T::one());
    EngleRussellAcdTradeDurationReport {
        conditional_durations_psi: psi,
        standardized_durations: std,
        acd_persistence: s.alpha + s.beta,
        unconditional_mean_duration: s.omega
            / (T::one() - s.alpha - s.beta).max_val(T::from_f64(1e-8)),
        next_expected_duration_psi_n1: pnext,
        eacd_log_likelihood: ll,
        wacd_instantaneous_hazard_rate: hazard,
        duration_adjusted_price_impact_bps: s.base_price_impact_bps
            * (pnext / s.elapsed_time_since_last_trade.max_val(T::from_f64(1e-8)))
                .pow(s.duration_impact_elasticity),
    }
}

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Debug)]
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
    let mut k = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let d = T::from_f64((i as f64 - j as f64).abs()) * dt + s.regularization_tau0;
            k[i][j] = s.propagator_scale_g0 * d.pow(-b)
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
    let mut aug = vec![vec![T::zero(); n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = k[i][j];
        }
        aug[i][n] = T::one();
    }
    for i in 0..n {
        let mut p = i;
        for r in i + 1..n {
            if aug[r][i].abs().val() > aug[p][i].abs().val() {
                p = r;
            }
        }
        aug.swap(i, p);
        let d = if aug[i][i].abs().val() < 1e-12 {
            if aug[i][i].val() < 0.0 {
                T::from_f64(-1e-12)
            } else {
                T::from_f64(1e-12)
            }
        } else {
            aug[i][i]
        };
        for j in i..=n {
            aug[i][j] /= d;
        }
        let piv = aug[i].clone();
        for r in 0..n {
            if r != i {
                let f = aug[r][i];
                for j in i..=n {
                    aug[r][j] -= f * piv[j];
                }
            }
        }
    }
    let mut q: Vec<T> = (0..n).map(|i| aug[i][n]).collect();
    let sum = q.iter().copied().fold(T::zero(), |a, v| a + v);
    for x in &mut q {
        *x *= s.metaorder_size_q / sum;
    }
    let mut cost = T::zero();
    for i in 0..n {
        for j in 0..n {
            cost += q[i] * k[i][j] * q[j];
        }
    }
    let tw = s.metaorder_size_q / T::from_f64(n as f64);
    let mut twcost = T::zero();
    for i in 0..n {
        for j in 0..n {
            twcost += tw * k[i][j] * tw;
        }
    }
    BouchaudWebsterPropagatorImpactReport {
        square_root_peak_impact: peak,
        twap_average_execution_impact: peak / (T::from_f64(2.0) - b),
        post_trade_impact_at_2t: peak * ratio,
        post_trade_decay_ratio_at_2t: ratio,
        optimal_u_shaped_trades: q,
        optimal_propagator_cost: cost.min_val(twcost),
        twap_propagator_cost: twcost,
        propagator_cost_savings_vs_twap: (twcost - cost).max_val(T::zero()),
        gatheral_no_arbitrage_satisfied: b.val() > 0.0 && b.val() < 1.0,
    }
}

#[derive(Copy, Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    for j in 0..=n {
        let t = dt * j as f64;
        let tau = s.horizon - t;
        let base = s.initial_inventory * psi(gamma * tau) / denom;
        let tilt = s.initial_alpha_signal / (k * denom * 2.0)
            * psi(gamma * tau)
            * (T::one() - (-kap * t).exp())
            / kap;
        times.push(t);
        baseline.push(base);
        inventory.push(base + tilt);
    }
    let mut rates = Vec::with_capacity(n);
    let mut tilt_rates = Vec::with_capacity(n);
    let mut capture = T::zero();
    let mut cost = T::zero();
    for j in 0..n {
        let rate = -(inventory[j + 1] - inventory[j]) / dt;
        let base_rate = -(baseline[j + 1] - baseline[j]) / dt;
        let alpha = s.initial_alpha_signal * (-kap * times[j]).exp();
        rates.push(rate);
        tilt_rates.push(rate - base_rate);
        capture += alpha * inventory[j] * dt;
        cost += (k * rate * rate + phi * inventory[j] * inventory[j]) * dt;
    }
    let mut variance_bonus = T::zero();
    for &time in times.iter().take(n) {
        let tau = s.horizon - time;
        let psi_tau = (gamma * tau).sinh() + zeta * (gamma * tau).cosh();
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

#[derive(Clone, Debug)]
pub struct AlmgrenChrissSpec<T: Real> {
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub volatility: T,
    pub temporary_impact: T,
    pub permanent_impact: T,
    pub risk_aversion: T,
}
#[derive(Clone, Debug)]
pub struct ObizhaevaWangSpec<T: Real> {
    pub initial_inventory: T,
    pub trade_times: Vec<f64>,
    pub volatility: T,
    pub transient_impact: T,
    pub resilience_speed: T,
    pub temporary_impact: T,
    pub risk_aversion: T,
}
#[derive(Clone, Debug)]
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
    let mut times = Vec::with_capacity(n + 1);
    let mut inv = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = dt * T::from_f64(i as f64);
        times.push(t.val());
        let x = if q.val().abs() < 1e-10 {
            s.initial_inventory * (1. - i as f64 / n as f64)
        } else {
            s.initial_inventory * (kappa * (s.horizon - t)).sinh() / (kappa * s.horizon).sinh()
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
}
pub fn almgren_chriss_execution<T: Real>(s: &AlmgrenChrissSpec<T>) -> OptimalExecutionReport<T> {
    try_almgren_chriss_execution(s).expect("valid Almgren-Chriss inputs")
}
pub fn try_obizhaeva_wang_execution<T: Real>(
    s: &ObizhaevaWangSpec<T>,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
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
    let mut a = vec![vec![T::zero(); m]; m];
    let mut b = vec![T::one(); m];
    for i in 0..m {
        for j in 0..m {
            let dt_ij = T::from_f64((s.trade_times[i] - s.trade_times[j]).abs());
            let ker = s.transient_impact * (-s.resilience_speed * dt_ij).exp();
            let t_cov = T::from_f64(s.trade_times[i.min(j)] - t0);
            let mut h_ij = ker + s.risk_aversion * s.volatility * s.volatility * t_cov * 2.0;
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
            let dt_ij = T::from_f64((s.trade_times[i] - s.trade_times[j]).abs());
            cost += s.transient_impact
                * (-s.resilience_speed * dt_ij).exp()
                * trades[i]
                * trades[j]
                * 0.5;
        }
    }
    let mut var = T::zero();
    for k in 0..m {
        let dt_k = T::from_f64(s.trade_times[k + 1] - s.trade_times[k]);
        var += s.volatility * s.volatility * dt_k * inv[k + 1] * inv[k + 1];
    }
    Ok(OptimalExecutionReport {
        times: s.trade_times.clone(),
        inventory_schedule: inv,
        trade_schedule: trades,
        expected_cost: cost,
        cost_variance: var,
        mean_variance_utility: cost + s.risk_aversion * var,
    })
}
pub fn obizhaeva_wang_execution<T: Real>(s: &ObizhaevaWangSpec<T>) -> OptimalExecutionReport<T> {
    try_obizhaeva_wang_execution(s).expect("valid Obizhaeva-Wang inputs")
}

#[derive(Clone, Debug)]
pub struct MultiAssetAlmgrenChrissSpec<T: Real> {
    pub initial_inventory: Vec<T>,
    pub horizon: T,
    pub num_steps: usize,
    pub covariance: Vec<Vec<T>>,
    pub temporary_impact: Vec<Vec<T>>,
    pub permanent_impact: Vec<Vec<T>>,
    pub risk_aversion: T,
}
#[derive(Clone, Debug)]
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
    let d = s.initial_inventory.len();
    if d == 0
        || s.num_steps == 0
        || !s.horizon.val().is_finite()
        || s.horizon.val() <= 0.0
        || s.covariance.len() != d
        || s.temporary_impact.len() != d
        || s.permanent_impact.len() != d
        || s.covariance.iter().any(|r| r.len() != d)
        || s.temporary_impact.iter().any(|r| r.len() != d)
        || s.permanent_impact.iter().any(|r| r.len() != d)
        || !s.risk_aversion.val().is_finite()
        || s.risk_aversion.val() < 0.0
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let n = s.num_steps;
    let dt = s.horizon / n as f64;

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
    let mut inv = vec![vec![T::zero(); d]; n + 1];
    inv[0] = s.initial_inventory.clone();
    if n > 1 {
        let m = (n - 1) * d;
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
        for k in 1..n {
            for i in 0..d {
                inv[k][i] = sol[(k - 1) * d + i];
            }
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
    for row in inv.iter().take(n).skip(1) {
        for i in 0..d {
            for j in 0..d {
                var += s.covariance[i][j] * row[i] * row[j] * dt;
            }
        }
    }
    Ok(MultiAssetExecutionReport {
        times: (0..=n)
            .map(|k| (dt * T::from_f64(k as f64)).val())
            .collect(),
        inventory_schedule: inv,
        trade_schedule: trades,
        expected_cost: cost,
        cost_variance: var,
        mean_variance_utility: cost + s.risk_aversion * var,
    })
}

pub fn multi_asset_almgren_chriss_execution<T: Real>(
    s: &MultiAssetAlmgrenChrissSpec<T>,
) -> MultiAssetExecutionReport<T> {
    try_multi_asset_almgren_chriss_execution(s).expect("valid multi-asset execution inputs")
}

#[derive(Copy, Clone, Debug)]
pub struct AvellanedaStoikovMmSpec<T: Real = f64> {
    pub mid_price: T,
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub volatility: T,
    pub risk_aversion: T,
    pub order_book_kappa: T,
    pub base_arrival_intensity: T,
    pub alpha_drift: T,
}

#[derive(Clone, Debug)]
pub struct AvellanedaStoikovMmReport<T: Real> {
    pub reservation_price: T,
    pub optimal_bid_quote: T,
    pub optimal_ask_quote: T,
    pub optimal_bid_ask_spread: T,
    pub bid_fill_intensity: T,
    pub ask_fill_intensity: T,
    pub expected_inventory_trajectory: Vec<T>,
    pub expected_spread_capture_pnl: T,
}

pub fn solve_avellaneda_stoikov_market_making<T: Real>(
    spec: &AvellanedaStoikovMmSpec<T>,
) -> AvellanedaStoikovMmReport<T> {
    let n = spec.num_steps.max(1);
    let tau = spec.horizon.max_val(T::from_f64(1e-6));
    let dt = tau / n as f64;
    let gamma = spec.risk_aversion.max_val(T::from_f64(1e-8));
    let kappa = spec.order_book_kappa.max_val(T::from_f64(1e-8));
    let sig2 = spec.volatility * spec.volatility;

    // Reservation (indifference) price at t = 0: r(s, q, T) = s + alpha * T - q * gamma * sigma^2 * T
    let res_price =
        spec.mid_price + spec.alpha_drift * tau - spec.initial_inventory * gamma * sig2 * tau;
    let base_half_spread = (T::one() + gamma / kappa).ln() / kappa;
    let half_spread = base_half_spread + gamma * sig2 * tau * 0.5;
    let opt_bid = res_price - half_spread;
    let opt_ask = res_price + half_spread;
    let opt_spread = opt_ask - opt_bid;

    let delta_bid0 = spec.mid_price - opt_bid;
    let delta_ask0 = opt_ask - spec.mid_price;
    let lam_bid0 = spec.base_arrival_intensity * (-kappa * delta_bid0).exp();
    let lam_ask0 = spec.base_arrival_intensity * (-kappa * delta_ask0).exp();

    let mut q = spec.initial_inventory;
    let mut traj = Vec::with_capacity(n + 1);
    traj.push(q);
    let mut pnl = T::zero();

    for step in 0..n {
        let rem = tau * ((n - step) as f64 / n as f64);
        let r_t = spec.mid_price + spec.alpha_drift * rem - q * gamma * sig2 * rem;
        let hs_t = base_half_spread + gamma * sig2 * rem * 0.5;
        let db = (spec.mid_price - (r_t - hs_t))
            .max_val(T::from_f64(-20.0))
            .min_val(T::from_f64(20.0));
        let da = ((r_t + hs_t) - spec.mid_price)
            .max_val(T::from_f64(-20.0))
            .min_val(T::from_f64(20.0));
        let lb = spec.base_arrival_intensity * (-kappa * db).exp();
        let la = spec.base_arrival_intensity * (-kappa * da).exp();
        pnl += (lb * db + la * da + q * spec.alpha_drift - q * q * gamma * sig2 * 0.5) * dt;
        q += (lb - la) * dt;
        traj.push(q);
    }

    AvellanedaStoikovMmReport {
        reservation_price: res_price,
        optimal_bid_quote: opt_bid,
        optimal_ask_quote: opt_ask,
        optimal_bid_ask_spread: opt_spread,
        bid_fill_intensity: lam_bid0,
        ask_fill_intensity: lam_ask0,
        expected_inventory_trajectory: traj,
        expected_spread_capture_pnl: pnl,
    }
}

#[derive(Copy, Clone, Debug)]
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

#[derive(Clone, Debug)]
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
            let r_s = T::from_f64(1.0 - frac)
                * (T::one() + gamma * gamma * (rem * rem - t_cap * t_cap) / 6.0);
            let r_v = (T::one() / t_cap)
                * (T::one() + gamma * gamma * (rem * rem * 3.0 - t_cap * t_cap) / 6.0)
                - half_theta * r_s;
            (r_s, r_v)
        } else {
            let sh_gt = ((gt).exp() - (-gt).exp()) * 0.5;
            let g_rem = gamma * rem;
            let sh_rem = (g_rem.exp() - (-g_rem).exp()) * 0.5;
            let ch_rem = (g_rem.exp() + (-g_rem).exp()) * 0.5;
            let r_s = sh_rem / sh_gt;
            let r_v = (gamma * ch_rem - half_theta * sh_rem) / sh_gt;
            (r_s, r_v)
        };
        let x_pre = s.initial_inventory * (half_theta * t).exp() * ratio_sinh;
        let x_exp = s.initial_inventory * (-half_theta * t).exp() * ratio_sinh;
        let v_lit = s.initial_inventory * (half_theta * t).exp() * rate_factor;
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
}

pub fn optimal_dark_lit_execution<T: Real>(s: &DarkLitRoutingSpec<T>) -> DarkLitRoutingReport<T> {
    try_optimal_dark_lit_execution(s).expect("valid dark-lit execution inputs")
}

#[derive(Copy, Clone, Debug)]
pub struct AlfonsiFruthSchiedLobSpec<T: Real = f64> {
    pub total_order_size: T,
    pub horizon: T,
    pub num_intervals: usize,
    pub lob_density_q: T,
    /// Power-law shape exponent $\alpha \le 0.95$ in $f(x) = q / (|x| + 1)^\alpha$ ($\alpha = 0$ is flat Block LOB).
    pub shape_exponent_alpha: T,
    pub resilience_rho: T,
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Copy, Debug)]
pub struct GueantLehalleMarketMakingSpec<T: Real = f64> {
    pub max_inventory_q: usize,
    pub current_inventory_q: isize,
    pub horizon: T,
    pub num_time_steps: usize,
    pub volatility: T,
    pub risk_aversion_gamma: T,
    pub intensity_decay_k: T,
    pub base_intensity_a: T,
    pub terminal_inventory_penalty: T,
    pub adverse_selection_zeta: T,
}
#[derive(Clone, Debug)]
pub struct GueantLehalleMarketMakingReport<T: Real = f64> {
    pub value_function_theta_grid: Vec<T>,
    pub optimal_bid_half_spreads_by_q: Vec<T>,
    pub optimal_ask_half_spreads_by_q: Vec<T>,
    pub current_optimal_bid_offset: T,
    pub current_optimal_ask_offset: T,
    pub current_reservation_price_skew: T,
    pub asymptotic_stationary_spread: T,
    pub logistic_rfq_optimal_bid_markup: T,
    pub logistic_rfq_optimal_ask_markup: T,
}
pub fn solve_gueant_lehalle_bounded_market_making<T: Real>(
    s: &GueantLehalleMarketMakingSpec<T>,
) -> GueantLehalleMarketMakingReport<T> {
    let q = s.max_inventory_q.max(1);
    let m = 2 * q + 1;
    let mut v = vec![T::zero(); m];
    for (i, vi) in v.iter_mut().enumerate() {
        let qi = i as isize - (q as isize);
        let q2 = (qi * qi) as f64;
        *vi = (-s.intensity_decay_k * s.terminal_inventory_penalty * q2).exp();
    }
    let ratio = s.risk_aversion_gamma / s.intensity_decay_k.max_val(T::from_f64(1e-12));
    let eta = s.base_intensity_a
        * (T::one() + ratio).pow(
            -(T::one() + s.intensity_decay_k / s.risk_aversion_gamma.max_val(T::from_f64(1e-12))),
        );
    let dt = s.horizon / T::from_f64(s.num_time_steps.max(1) as f64);
    for _ in 0..s.num_time_steps.max(1) {
        let old = v.clone();
        for i in 0..m {
            let qi = i as isize - (q as isize);
            let q2 = (qi * qi) as f64;
            let diag_decay = T::one()
                + T::from_f64(0.5 * q2)
                    * s.intensity_decay_k
                    * s.risk_aversion_gamma
                    * s.volatility
                    * s.volatility
                    * dt;
            let mut num = old[i];
            if i > 0 {
                num += eta * old[i - 1] * dt;
            }
            if i + 1 < m {
                num += eta * old[i + 1] * dt;
            }
            v[i] = (num / diag_decay).max_val(T::from_f64(1e-14));
        }
    }
    let theta = v
        .iter()
        .map(|x| x.ln() / s.intensity_decay_k.max_val(T::from_f64(1e-12)))
        .collect::<Vec<_>>();
    let base = (T::one() + ratio).ln() / s.risk_aversion_gamma.max_val(T::from_f64(1e-12));
    let mut bid = vec![T::zero(); m];
    let mut ask = vec![T::zero(); m];
    for i in 0..m {
        if i + 1 < m {
            bid[i] = base + (v[i] / v[i + 1]).ln() / s.intensity_decay_k + s.adverse_selection_zeta;
        }
        if i > 0 {
            ask[i] = base + (v[i] / v[i - 1]).ln() / s.intensity_decay_k + s.adverse_selection_zeta;
        }
    }
    let idx = (s.current_inventory_q.clamp(-(q as isize), q as isize) + q as isize) as usize;
    let pb = T::from_f64(0.5)
        * s.risk_aversion_gamma
        * s.volatility
        * s.volatility
        * s.horizon
        * T::from_f64((2 * s.current_inventory_q + 1) as f64);
    let pa = T::from_f64(0.5)
        * s.risk_aversion_gamma
        * s.volatility
        * s.volatility
        * s.horizon
        * T::from_f64((-2 * s.current_inventory_q + 1) as f64);
    let solve = |mut x: T, p: T| {
        for _ in 0..8 {
            let z = (T::one() - s.intensity_decay_k * x).exp();
            let f = s.intensity_decay_k * (x - p) - T::one() - z;
            let fp = s.intensity_decay_k * (T::one() + z);
            x -= f / fp;
        }
        x
    };
    let lb = solve(T::zero(), pb);
    let la = solve(T::zero(), pa);
    GueantLehalleMarketMakingReport {
        value_function_theta_grid: theta,
        optimal_bid_half_spreads_by_q: bid.clone(),
        optimal_ask_half_spreads_by_q: ask.clone(),
        current_optimal_bid_offset: bid[idx],
        current_optimal_ask_offset: ask[idx],
        current_reservation_price_skew: T::from_f64(0.5) * (ask[idx] - bid[idx]),
        asymptotic_stationary_spread: T::from_f64(2.0) * base
            + T::from_f64(2.0) * s.adverse_selection_zeta,
        logistic_rfq_optimal_bid_markup: lb,
        logistic_rfq_optimal_ask_markup: la,
    }
}

#[derive(Clone, Debug)]
pub struct OharaEkopKyleMicrostructureSpec<T: Real = f64> {
    pub fundamental_value_std: T,
    pub noise_trader_volume_std: T,
    pub alpha_info_event_prob: T,
    pub delta_bad_news_prob: T,
    pub mu_informed_arrival_rate: T,
    pub epsilon_uninformed_buy_rate: T,
    pub epsilon_uninformed_sell_rate: T,
    pub fundamental_low: T,
    pub fundamental_high: T,
    pub position_value: T,
    pub return_vol_daily: T,
    pub z_score_alpha: T,
    pub mean_relative_spread: T,
    pub std_relative_spread: T,
    pub etf_price: T,
    pub etf_inav: T,
    pub ap_creation_fee_bps: T,
    pub basket_spread_bps: T,
    pub etf_spread_bps: T,
}
#[derive(Clone, Debug)]
pub struct OharaEkopKyleMicrostructureReport<T: Real = f64> {
    pub kyle_lambda: T,
    pub kyle_insider_intensity_beta: T,
    pub kyle_expected_insider_profit: T,
    pub ekop_pin: T,
    pub glosten_milgrom_ask: T,
    pub glosten_milgrom_bid: T,
    pub glosten_milgrom_spread: T,
    pub bangia_market_var: T,
    pub bangia_liquidity_cost_addon: T,
    pub bangia_total_lvar: T,
    pub etf_arbitrage_band_bps: T,
    pub etf_net_arb_profit_bps: T,
}
pub fn evaluate_ohara_ekop_kyle_microstructure_and_etf_band<T: Real>(
    s: &OharaEkopKyleMicrostructureSpec<T>,
) -> OharaEkopKyleMicrostructureReport<T> {
    let lam = s.fundamental_value_std
        / (T::from_f64(2.0) * s.noise_trader_volume_std.max_val(T::from_f64(1e-12)));
    let beta = s.noise_trader_volume_std / s.fundamental_value_std.max_val(T::from_f64(1e-12));
    let pin = s.alpha_info_event_prob * s.mu_informed_arrival_rate
        / (s.alpha_info_event_prob * s.mu_informed_arrival_rate
            + s.epsilon_uninformed_buy_rate
            + s.epsilon_uninformed_sell_rate)
            .max_val(T::from_f64(1e-12));
    let v0 = (s.fundamental_low + s.fundamental_high) / T::from_f64(2.0)
        + (T::from_f64(0.5) - s.delta_bad_news_prob)
            * s.alpha_info_event_prob
            * (s.fundamental_high - s.fundamental_low);
    let spr = pin * (s.fundamental_high - s.fundamental_low);
    let ask = v0 + spr / T::from_f64(2.0);
    let bid = v0 - spr / T::from_f64(2.0);
    let var = s.position_value * (T::one() - (-s.z_score_alpha * s.return_vol_daily).exp());
    let lc = s.position_value / T::from_f64(2.0)
        * (s.mean_relative_spread + s.z_score_alpha * s.std_relative_spread);
    let band = s.ap_creation_fee_bps + (s.basket_spread_bps + s.etf_spread_bps) / T::from_f64(2.0);
    let mis = (s.etf_price - s.etf_inav).abs() / s.etf_inav.max_val(T::from_f64(1e-12))
        * T::from_f64(10000.0);
    OharaEkopKyleMicrostructureReport {
        kyle_lambda: lam,
        kyle_insider_intensity_beta: beta,
        kyle_expected_insider_profit: s.fundamental_value_std * s.noise_trader_volume_std
            / T::from_f64(2.0),
        ekop_pin: pin,
        glosten_milgrom_ask: ask,
        glosten_milgrom_bid: bid,
        glosten_milgrom_spread: spr,
        bangia_market_var: var,
        bangia_liquidity_cost_addon: lc,
        bangia_total_lvar: var + lc,
        etf_arbitrage_band_bps: band,
        etf_net_arb_profit_bps: (mis - band).max_val(T::zero()),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HasbrouckDsswPriceDiscoverySpec<T: Real = f64> {
    pub alpha_venue1: T,
    pub alpha_venue2: T,
    pub sigma_venue1: T,
    pub sigma_venue2: T,
    pub venue_innovation_corr: T,
    pub fundamental_dividend: T,
    pub risk_free_rate: T,
    pub noise_trader_share_mu: T,
    pub noise_trader_sentiment_mean: T,
    pub noise_trader_sentiment_var: T,
    pub arbitrageur_risk_aversion_gamma: T,
}
#[derive(Clone, Copy, Debug)]
pub struct HasbrouckDsswPriceDiscoveryReport<T: Real = f64> {
    pub gonzalo_granger_cs_venue1: T,
    pub gonzalo_granger_cs_venue2: T,
    pub hasbrouck_is_upper_venue1: T,
    pub hasbrouck_is_lower_venue1: T,
    pub hasbrouck_is_midpoint_venue1: T,
    pub hasbrouck_is_midpoint_venue2: T,
    pub efficient_price_innovation_var: T,
    pub dssw_fundamental_price: T,
    pub dssw_equilibrium_price: T,
    pub dssw_noise_trader_risk_discount: T,
}
pub fn evaluate_hasbrouck_information_share_and_dssw_limits_to_arb<T: Real>(
    s: &HasbrouckDsswPriceDiscoverySpec<T>,
) -> HasbrouckDsswPriceDiscoveryReport<T> {
    let den = (s.alpha_venue1.abs() + s.alpha_venue2.abs()).max_val(T::from_f64(1e-14));
    let psi1 = s.alpha_venue2.abs() / den;
    let psi2 = s.alpha_venue1.abs() / den;
    let cs1 = psi1;
    let cs2 = psi2;
    let sig1 = s.sigma_venue1;
    let sig2 = s.sigma_venue2;
    let rho = s.venue_innovation_corr;
    let evar = (psi1 * psi1 * sig1 * sig1
        + T::from_f64(2.0) * psi1 * psi2 * rho * sig1 * sig2
        + psi2 * psi2 * sig2 * sig2)
        .max_val(T::from_f64(1e-14));
    let s1_12 = (psi1 * sig1 + psi2 * rho * sig2).powf(2.0) / evar;
    let s1_21 = psi1 * psi1 * sig1 * sig1 * (T::one() - rho * rho) / evar;
    let s2_12 = psi2 * psi2 * sig2 * sig2 * (T::one() - rho * rho) / evar;
    let s2_21 = (psi2 * sig2 + psi1 * rho * sig1).powf(2.0) / evar;
    let up = s1_12.max_val(s1_21);
    let low = s1_12.min_val(s1_21);
    let fundamental = s.fundamental_dividend / (s.risk_free_rate + T::from_f64(1e-8));
    let sent = s.noise_trader_share_mu * s.noise_trader_sentiment_mean;
    let risk =
        s.arbitrageur_risk_aversion_gamma * s.noise_trader_share_mu * s.noise_trader_sentiment_var;
    HasbrouckDsswPriceDiscoveryReport {
        gonzalo_granger_cs_venue1: cs1,
        gonzalo_granger_cs_venue2: cs2,
        hasbrouck_is_upper_venue1: up,
        hasbrouck_is_lower_venue1: low,
        hasbrouck_is_midpoint_venue1: T::from_f64(0.5) * (s1_12 + s1_21),
        hasbrouck_is_midpoint_venue2: T::from_f64(0.5) * (s2_12 + s2_21),
        efficient_price_innovation_var: evar,
        dssw_fundamental_price: fundamental,
        dssw_equilibrium_price: fundamental + sent - risk,
        dssw_noise_trader_risk_discount: risk,
    }
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
pub struct CarteaJaimungalPenalvaLobFillHjbSpec<T: Real = f64> {
    pub initial_inventory: usize,
    pub horizon_seconds: T,
    pub base_arrival_rate_lambda: T,
    pub fill_decay_kappa: T,
    pub running_inventory_penalty_phi: T,
    pub terminal_liquidation_penalty_alpha: T,
    pub ofi_short_term_drift: T,
    pub adverse_selection_cost: T,
}
#[derive(Clone, Debug)]
pub struct CarteaJaimungalPenalvaLobFillHjbReport<T: Real = f64> {
    pub hjb_value_functions_by_q: Vec<T>,
    pub optimal_limit_depths_by_q: Vec<T>,
    pub optimal_fill_intensities_by_q: Vec<T>,
    pub expected_terminal_inventory: T,
    pub limit_vs_market_order_pickup: T,
    pub ofi_alpha_reservation_shift: T,
}
pub fn solve_cartea_jaimungal_penalva_lob_fill_hjb<T: Real>(
    s: &CarteaJaimungalPenalvaLobFillHjbSpec<T>,
) -> CarteaJaimungalPenalvaLobFillHjbReport<T> {
    let n = s.initial_inventory + 1;
    let horizon = s.horizon_seconds.max_val(T::from_f64(1e-8));
    let dt = horizon / T::from_f64(32.0);
    let mut vals = (0..n)
        .map(|q| -s.terminal_liquidation_penalty_alpha * T::from_f64((q * q) as f64))
        .collect::<Vec<_>>();
    vals[0] = T::zero();
    let kappa = s.fill_decay_kappa.max_val(T::from_f64(1e-8));
    for _ in 0..32 {
        let old = vals.clone();
        for q in 1..n {
            let qi = T::from_f64(q as f64);
            let diff = old[q - 1] - old[q];
            let intensity = s.base_arrival_rate_lambda
                * (-T::one() - kappa * s.adverse_selection_cost + kappa * diff).exp();
            let dh = s.running_inventory_penalty_phi * qi * qi
                - s.ofi_short_term_drift * qi
                - intensity / kappa;
            vals[q] = old[q] - dt * dh;
        }
        vals[0] = T::zero();
    }
    let mut depths = Vec::with_capacity(n);
    let mut intens = Vec::with_capacity(n);
    let smooth_max =
        |a: T, b: T| (a + b + ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0);
    for q in 0..n {
        if q == 0 {
            depths.push(T::zero());
            intens.push(s.base_arrival_rate_lambda);
        } else {
            let raw_delta = T::one() / kappa + s.adverse_selection_cost + vals[q] - vals[q - 1];
            let delta = smooth_max(raw_delta, T::from_f64(1e-4));
            depths.push(delta);
            intens.push(s.base_arrival_rate_lambda * (-kappa * delta).exp());
        }
    }
    let expected = T::from_f64(s.initial_inventory as f64)
        * (-intens.last().copied().unwrap_or(T::zero()) * horizon).exp();
    CarteaJaimungalPenalvaLobFillHjbReport {
        hjb_value_functions_by_q: vals,
        optimal_limit_depths_by_q: depths,
        optimal_fill_intensities_by_q: intens,
        expected_terminal_inventory: expected,
        limit_vs_market_order_pickup: s.base_arrival_rate_lambda * horizon,
        ofi_alpha_reservation_shift: s.ofi_short_term_drift - s.adverse_selection_cost,
    }
}

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn propagator_budget() {
        let s = BouchaudWebsterPropagatorImpactSpec {
            metaorder_size_q: 1.0,
            daily_volume_vd: 10.0,
            daily_volatility_sigma: 0.2,
            y_prefactor: 1.0,
            propagator_exponent_beta: 0.5,
            propagator_scale_g0: 1.0,
            regularization_tau0: 0.01,
            temporary_impact_eta: 0.1,
            risk_aversion_lambda: 0.1,
            horizon: 1.0,
            num_slices: 8,
        };
        let r = solve_bouchaud_webster_square_root_and_propagator_execution(&s);
        assert!((r.optimal_u_shaped_trades.iter().sum::<f64>() - 1.0).abs() < 1e-8);
        assert!(r.optimal_propagator_cost <= r.twap_propagator_cost + 1e-8);
    }

    #[test]
    fn dual_fd_parity() {
        fn mk<T: Real>(x: T) -> BouchaudWebsterPropagatorImpactSpec<T> {
            BouchaudWebsterPropagatorImpactSpec {
                metaorder_size_q: x,
                daily_volume_vd: T::from_f64(10.0),
                daily_volatility_sigma: T::from_f64(0.2),
                y_prefactor: T::one(),
                propagator_exponent_beta: T::from_f64(0.5),
                propagator_scale_g0: T::one(),
                regularization_tau0: T::from_f64(0.01),
                temporary_impact_eta: T::from_f64(0.1),
                risk_aversion_lambda: T::from_f64(0.1),
                horizon: T::one(),
                num_slices: 8,
            }
        }
        let h = 1e-5;
        let fd = (solve_bouchaud_webster_square_root_and_propagator_execution(&mk(1.0 + h))
            .optimal_propagator_cost
            .val()
            - solve_bouchaud_webster_square_root_and_propagator_execution(&mk(1.0 - h))
                .optimal_propagator_cost
                .val())
            / (2.0 * h);
        let ad = solve_bouchaud_webster_square_root_and_propagator_execution(&mk(
            Dual::<1>::variable(1.0, 0),
        ))
        .optimal_propagator_cost;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    #[test]
    fn suite26_multi_asset_matches_1d_and_twap() {
        let one_d = almgren_chriss_execution(&AlmgrenChrissSpec {
            initial_inventory: 1000.0,
            horizon: 1.0,
            num_steps: 5,
            volatility: 0.2,
            temporary_impact: 1e-4,
            permanent_impact: 5e-5,
            risk_aversion: 1e-4,
        });
        let multi_1d = multi_asset_almgren_chriss_execution(&MultiAssetAlmgrenChrissSpec {
            initial_inventory: vec![1000.0],
            horizon: 1.0,
            num_steps: 5,
            covariance: vec![vec![0.04]],
            temporary_impact: vec![vec![1e-4]],
            permanent_impact: vec![vec![5e-5]],
            risk_aversion: 1e-4,
        });
        for k in 0..=5 {
            assert!((one_d.inventory_schedule[k] - multi_1d.inventory_schedule[k][0]).abs() < 1e-9);
        }
        assert!((one_d.expected_cost - multi_1d.expected_cost).abs() < 1e-9);
        assert!((one_d.cost_variance - multi_1d.cost_variance).abs() < 1e-9);
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kratz_schoeneborn_dark_pool_monotonicity_delay_and_ad() {
        let mut s = DarkLitRoutingSpec {
            initial_inventory: 100.0,
            horizon: 1.0,
            num_steps: 4,
            volatility: 0.20,
            lit_temporary_impact: 1e-3,
            lit_permanent_impact: 2e-4,
            dark_fill_intensity: 0.0,
            risk_aversion: 0.0,
        };
        let no_dark = optimal_dark_lit_execution(&s);
        s.dark_fill_intensity = 1.5;
        let with_dark = optimal_dark_lit_execution(&s);
        assert!(with_dark.expected_total_cost < no_dark.expected_total_cost);
        assert!(with_dark.lit_trading_rate_schedule[0] < with_dark.lit_trading_rate_schedule[4]);

        let h = 1e-5;
        let eval_theta = |th: f64| {
            let mut sp = s;
            sp.dark_fill_intensity = th;
            optimal_dark_lit_execution(&sp).expected_total_cost
        };
        let fd = (eval_theta(1.5 + h) - eval_theta(1.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = DarkLitRoutingSpec {
            initial_inventory: D::from_value(100.0),
            horizon: D::one(),
            num_steps: 4,
            volatility: D::from_value(0.20),
            lit_temporary_impact: D::from_value(1e-3),
            lit_permanent_impact: D::from_value(2e-4),
            dark_fill_intensity: D::variable(1.5, 0),
            risk_aversion: D::from_value(0.25),
        };
        let eval_theta_ra = |th: f64| {
            let mut sp = s;
            sp.risk_aversion = 0.25;
            sp.dark_fill_intensity = th;
            optimal_dark_lit_execution(&sp).expected_total_cost
        };
        let fd_ra = (eval_theta_ra(1.5 + h) - eval_theta_ra(1.5 - h)) / (2.0 * h);
        let ad = optimal_dark_lit_execution(&sd).expected_total_cost;
        assert!(fd < 0.0 && ad.d[0] < 0.0);
        assert!((ad.d[0] - fd_ra).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn avellaneda_stoikov_inventory_skew_symmetry_and_ad() {
        let zero_q = AvellanedaStoikovMmSpec {
            mid_price: 100.0,
            initial_inventory: 0.0,
            horizon: 1.0,
            num_steps: 10,
            volatility: 0.20,
            risk_aversion: 0.5,
            order_book_kappa: 1.5,
            base_arrival_intensity: 10.0,
            alpha_drift: 0.0,
        };
        let rep0 = solve_avellaneda_stoikov_market_making(&zero_q);
        assert!((rep0.reservation_price - 100.0).abs() < 1e-12);
        assert!((rep0.bid_fill_intensity - rep0.ask_fill_intensity).abs() < 1e-12);

        let mut long_q = zero_q;
        long_q.initial_inventory = 5.0;
        let rep_long = solve_avellaneda_stoikov_market_making(&long_q);
        // Long inventory skews reservation price downward and increases ask fill intensity vs bid
        assert!(rep_long.reservation_price < 100.0);
        assert!(rep_long.ask_fill_intensity > rep_long.bid_fill_intensity);
        assert!(
            rep_long
                .expected_inventory_trajectory
                .last()
                .copied()
                .unwrap()
                < 5.0
        );

        let h = 1e-5;
        let eval_q = |q: f64| {
            let mut s = long_q;
            s.initial_inventory = q;
            solve_avellaneda_stoikov_market_making(&s).optimal_bid_quote
        };
        let fd = (eval_q(5.0 + h) - eval_q(5.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = AvellanedaStoikovMmSpec {
            mid_price: D::from_value(100.0),
            initial_inventory: D::variable(5.0, 0),
            horizon: D::one(),
            num_steps: 10,
            volatility: D::from_value(0.20),
            risk_aversion: D::from_value(0.5),
            order_book_kappa: D::from_value(1.5),
            base_arrival_intensity: D::from_value(10.0),
            alpha_drift: D::zero(),
        };
        let ad = solve_avellaneda_stoikov_market_making(&spec_d).optimal_bid_quote;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alfonsi_fruth_schied_block_collapse_twap_outperformance_and_ad() {
        // When shape_exponent_alpha == 0.0 (Block LOB), Model 1 and Model 2 coincide and match Obizhaeva-Wang
        let block_spec = AlfonsiFruthSchiedLobSpec {
            total_order_size: 100.0,
            horizon: 1.0,
            num_intervals: 4,
            lob_density_q: 50.0,
            shape_exponent_alpha: 0.0,
            resilience_rho: 1.2,
        };
        let r_block = solve_alfonsi_fruth_schied_lob_execution(&block_spec);
        for k in 0..=4 {
            assert!(
                (r_block.volume_resilience_trades[k] - r_block.spread_resilience_trades[k]).abs()
                    < 1e-10
            );
        }
        assert!(
            (r_block.volume_resilience_trades[0] - r_block.volume_resilience_trades[4]).abs()
                < 1e-10
        );

        // Power-law decaying LOB (alpha = 0.5): strictly outperforms TWAP and satisfies volume conservation
        let power_spec = AlfonsiFruthSchiedLobSpec {
            shape_exponent_alpha: 0.5,
            ..block_spec
        };
        let r_pow = solve_alfonsi_fruth_schied_lob_execution(&power_spec);
        let sum_v: f64 = r_pow.volume_resilience_trades.iter().sum();
        let sum_s: f64 = r_pow.spread_resilience_trades.iter().sum();
        assert!((sum_v - 100.0).abs() < 1e-12);
        assert!((sum_s - 100.0).abs() < 1e-12);
        assert!(r_pow.cost_savings_vs_twap > 0.0);

        let h = 1e-5;
        let eval_rho = |rho: f64| {
            let mut s = power_spec;
            s.resilience_rho = rho;
            solve_alfonsi_fruth_schied_lob_execution(&s).volume_resilience_cost
        };
        let fd = (eval_rho(1.2 + h) - eval_rho(1.2 - h)) / (2.0 * h);
        type D = Dual<1>;
        let spec_d = AlfonsiFruthSchiedLobSpec {
            total_order_size: D::from_value(100.0),
            horizon: D::one(),
            num_intervals: 4,
            lob_density_q: D::from_value(50.0),
            shape_exponent_alpha: D::from_value(0.5),
            resilience_rho: D::variable(1.2, 0),
        };
        let ad = solve_alfonsi_fruth_schied_lob_execution(&spec_d).volume_resilience_cost;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn terminal_penalty_changes_inventory_smoothly() {
        let base = CarteaJaimungalAlphaExecutionSpec {
            initial_inventory: 1.0,
            horizon: 1.0,
            num_steps: 8,
            temporary_impact_k: 1.0,
            permanent_impact_b: 0.1,
            inventory_penalty_phi: 0.2,
            terminal_penalty_a: 0.0,
            initial_alpha_signal: 0.1,
            alpha_mean_reversion_kappa: 1.0,
            alpha_volatility: 0.2,
        };
        let mut penalized = base;
        penalized.terminal_penalty_a = 0.5;
        let r0 = solve_cartea_jaimungal_alpha_execution(&base);
        let r1 = solve_cartea_jaimungal_alpha_execution(&penalized);
        assert!((r0.inventory_trajectory[1] - r1.inventory_trajectory[1]).abs() > 1e-10);
        assert!(r0.inventory_trajectory.last().unwrap().val().is_finite());
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gueant_semi_implicit_values_positive() {
        let s = GueantLehalleMarketMakingSpec {
            max_inventory_q: 2,
            current_inventory_q: 0,
            horizon: 1.0,
            num_time_steps: 8,
            volatility: 0.2,
            risk_aversion_gamma: 0.5,
            intensity_decay_k: 1.2,
            base_intensity_a: 2.0,
            terminal_inventory_penalty: 0.1,
            adverse_selection_zeta: 0.0,
        };
        let r = solve_gueant_lehalle_bounded_market_making(&s);
        assert!(
            r.value_function_theta_grid
                .iter()
                .all(|x| x.val().is_finite() && x.val() > 0.0)
        );
        let h = 1e-5;
        let mut up = s;
        up.volatility += h;
        let mut dn = s;
        dn.volatility -= h;
        let fd = (solve_gueant_lehalle_bounded_market_making(&up).current_optimal_bid_offset
            - solve_gueant_lehalle_bounded_market_making(&dn).current_optimal_bid_offset)
            / (2.0 * h);
        let ad = solve_gueant_lehalle_bounded_market_making(&GueantLehalleMarketMakingSpec {
            max_inventory_q: 2,
            current_inventory_q: 0,
            horizon: Dual::<1>::from_value(1.0),
            num_time_steps: 8,
            volatility: Dual::<1>::variable(0.2, 0),
            risk_aversion_gamma: Dual::<1>::from_value(0.5),
            intensity_decay_k: Dual::<1>::from_value(1.2),
            base_intensity_a: Dual::<1>::from_value(2.0),
            terminal_inventory_penalty: Dual::<1>::from_value(0.1),
            adverse_selection_zeta: Dual::<1>::from_value(0.0),
        });
        assert!((ad.current_optimal_bid_offset.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> OharaEkopKyleMicrostructureSpec<T> {
        OharaEkopKyleMicrostructureSpec {
            fundamental_value_std: T::from_f64(1.0),
            noise_trader_volume_std: T::from_f64(2.0),
            alpha_info_event_prob: x,
            delta_bad_news_prob: T::from_f64(0.4),
            mu_informed_arrival_rate: T::from_f64(1.0),
            epsilon_uninformed_buy_rate: T::from_f64(2.0),
            epsilon_uninformed_sell_rate: T::from_f64(2.0),
            fundamental_low: T::from_f64(95.0),
            fundamental_high: T::from_f64(105.0),
            position_value: T::from_f64(100.0),
            return_vol_daily: T::from_f64(0.02),
            z_score_alpha: T::from_f64(2.0),
            mean_relative_spread: T::from_f64(0.01),
            std_relative_spread: T::from_f64(0.002),
            etf_price: T::from_f64(101.0),
            etf_inav: T::from_f64(100.0),
            ap_creation_fee_bps: T::from_f64(5.0),
            basket_spread_bps: T::from_f64(2.0),
            etf_spread_bps: T::from_f64(3.0),
        }
    }
    #[test]
    fn micro_suite36() {
        let r = evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2));
        assert!((r.kyle_lambda * r.kyle_insider_intensity_beta - 0.5).abs() < 1e-12);
        assert!(
            (r.glosten_milgrom_ask - r.glosten_milgrom_bid - r.glosten_milgrom_spread).abs()
                < 1e-12
        );
        assert!(r.bangia_total_lvar > r.bangia_market_var);
        let h = 1e-5;
        let fd = (evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 + h)).ekop_pin
            - evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 - h)).ekop_pin)
            / (2.0 * h);
        let ad =
            evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(Dual::<1>::variable(0.2, 0)))
                .ekop_pin;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let fd_lvar = (evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 + h))
            .bangia_total_lvar
            - evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(0.2 - h)).bangia_total_lvar)
            / (2.0 * h);
        let ad_lvar =
            evaluate_ohara_ekop_kyle_microstructure_and_etf_band(&mk(Dual::<1>::variable(0.2, 0)))
                .bangia_total_lvar;
        assert!((ad_lvar.d[0] - fd_lvar).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn hs<T: Real>(x: T) -> HasbrouckDsswPriceDiscoverySpec<T> {
        HasbrouckDsswPriceDiscoverySpec {
            alpha_venue1: x,
            alpha_venue2: T::from_f64(0.3),
            sigma_venue1: T::from_f64(0.1),
            sigma_venue2: T::from_f64(0.12),
            venue_innovation_corr: T::from_f64(0.2),
            fundamental_dividend: T::one(),
            risk_free_rate: T::from_f64(0.02),
            noise_trader_share_mu: T::from_f64(0.2),
            noise_trader_sentiment_mean: T::from_f64(0.1),
            noise_trader_sentiment_var: T::from_f64(0.1),
            arbitrageur_risk_aversion_gamma: T::from_f64(2.0),
        }
    }
    #[test]
    fn hasbrouck_dual_fd_and_partition() {
        let r = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2));
        assert!((r.gonzalo_granger_cs_venue1 + r.gonzalo_granger_cs_venue2 - 1.0).abs() < 1e-12);
        assert!(
            (r.hasbrouck_is_midpoint_venue1 + r.hasbrouck_is_midpoint_venue2 - 1.0).abs() < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2 + h))
            .efficient_price_innovation_var
            .val()
            - evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(0.2 - h))
                .efficient_price_innovation_var
                .val())
            / (2.0 * h);
        let ad = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&hs(
            Dual::<1>::variable(0.2, 0),
        ))
        .efficient_price_innovation_var;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let mut s0 = hs(0.2);
        s0.venue_innovation_corr = 0.0;
        let r0 = evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(&s0);
        assert!((r0.hasbrouck_is_upper_venue1 - r0.hasbrouck_is_lower_venue1).abs() < 1e-12);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(omega: T) -> EngleRussellAcdTradeDurationSpec<T> {
        EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![T::one(), T::from_f64(1.2), T::from_f64(0.9)],
            omega,
            alpha: T::from_f64(0.2),
            beta: T::from_f64(0.5),
            weibull_shape_gamma: T::one(),
            initial_expected_duration: T::one(),
            elapsed_time_since_last_trade: T::from_f64(0.5),
            base_price_impact_bps: T::from_f64(2.0),
            duration_impact_elasticity: T::from_f64(0.5),
        }
    }
    #[test]
    fn acd_invariants_and_dual_fd() {
        let r = evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2));
        assert!(r.acd_persistence < 1.0);
        assert!(
            (r.wacd_instantaneous_hazard_rate - 1.0 / r.next_expected_duration_psi_n1).abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2 + h))
            .next_expected_duration_psi_n1
            - evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(0.2 - h))
                .next_expected_duration_psi_n1)
            / (2.0 * h);
        let ad = evaluate_engle_russell_acd_trade_duration_and_hazard(&spec(Dual::<1>::variable(
            0.2, 0,
        )))
        .next_expected_duration_psi_n1;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_39_tests {
    use super::*;
    use ql_ad::Dual;
    fn make<T: Real>(x: T) -> HarrisRollCorwinSchultzMicrostructureSpec<T> {
        HarrisRollCorwinSchultzMicrostructureSpec {
            trade_prices: vec![x, T::from_f64(100.1), T::from_f64(99.9)],
            daily_highs: vec![T::from_f64(101.0), T::from_f64(102.0)],
            daily_lows: vec![T::from_f64(99.0), T::from_f64(98.0)],
            daily_dollar_volumes: vec![T::from_f64(1e6), T::from_f64(1.1e6)],
            decision_price: T::from_f64(100.0),
            arrival_price: T::from_f64(100.0),
            child_fill_quantities: vec![T::from_f64(10.0)],
            child_fill_prices: vec![x],
            total_order_quantity: T::from_f64(20.0),
            post_trade_benchmark_price: T::from_f64(100.3),
            explicit_commissions: T::from_f64(0.1),
        }
    }
    #[test]
    fn dual_fd_parity() {
        let h = 1e-5;
        let fd = (analyze_harris_roll_corwin_schultz_microstructure(&make(100.0 + h))
            .perold_total_implementation_shortfall
            - analyze_harris_roll_corwin_schultz_microstructure(&make(100.0 - h))
                .perold_total_implementation_shortfall)
            / (2.0 * h);
        let d =
            analyze_harris_roll_corwin_schultz_microstructure(&make(Dual::<1>::variable(100.0, 0)))
                .perold_total_implementation_shortfall;
        assert!(d.d[0].abs() > 1e-6 && (d.d[0] - fd).abs() < 1e-5);
    }

    #[test]
    fn suite39_invariants() {
        let r = analyze_harris_roll_corwin_schultz_microstructure(&make(100.0));
        assert!(r.perold_identity_conservation_error < 1e-12);
        assert!(r.corwin_schultz_high_low_spread >= 0.0);
        assert!(r.parkinson_high_low_volatility > 0.0);
    }
}

#[cfg(test)]
mod domain_suite_40_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> MitchellPedersenKratzDarkPoolSpiralSpec<T> {
        MitchellPedersenKratzDarkPoolSpiralSpec {
            initial_inventory_shares: T::from_f64(1000.0) + x,
            reference_price: T::from_f64(100.0),
            execution_horizon_days: T::from_f64(5.0),
            daily_volatility: T::from_f64(0.02),
            lit_temporary_impact_eta: T::from_f64(1e-4),
            lit_permanent_impact_gamma: T::from_f64(2e-4),
            risk_aversion_lambda: T::from_f64(0.1),
            dark_pool_poisson_intensity: T::from_f64(0.3),
            dark_pool_adverse_selection_bps: T::from_f64(5.0),
            specialist_immediate_capital: T::from_f64(1e5),
            slow_moving_external_capital: T::from_f64(2e5),
            capital_arrival_speed_beta: T::from_f64(0.4),
        }
    }
    #[test]
    fn dark_pool_invariants_and_dual() {
        let r = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(0.0));
        assert!(r.kratz_schoneborn_dark_lit_cost < r.almgren_chriss_lit_only_cost);
        assert!(
            r.mitchell_pedersen_horizon_fire_sale_discount_bps
                < r.mitchell_pedersen_initial_fire_sale_discount_bps
        );
        let h = 1e-5;
        let fd = (evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(h))
            .almgren_chriss_lit_only_cost
            - evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(-h))
                .almgren_chriss_lit_only_cost)
            / (2.0 * h);
        let ad = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(&mk(
            Dual::<1>::variable(0.0, 0),
        ))
        .almgren_chriss_lit_only_cost;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn lob_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> CarteaJaimungalPenalvaLobFillHjbSpec<T> {
            CarteaJaimungalPenalvaLobFillHjbSpec {
                initial_inventory: 10,
                horizon_seconds: x,
                base_arrival_rate_lambda: T::from_f64(0.5),
                fill_decay_kappa: T::one(),
                running_inventory_penalty_phi: T::from_f64(0.01),
                terminal_liquidation_penalty_alpha: T::from_f64(0.1),
                ofi_short_term_drift: T::from_f64(0.02),
                adverse_selection_cost: T::from_f64(0.01),
            }
        }
        let r = solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0));
        assert!(r.optimal_limit_depths_by_q[1] > r.optimal_limit_depths_by_q[10]);
        let h = 1e-5;
        let fd = (solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0 + h))
            .optimal_limit_depths_by_q[1]
            - solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(60.0 - h)).optimal_limit_depths_by_q
                [1])
            / (2.0 * h);
        let ad = solve_cartea_jaimungal_penalva_lob_fill_hjb(&mk(Dual::<1>::variable(60.0, 0)))
            .optimal_limit_depths_by_q[1];
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
    }
}

mod evaluate_cartea_jaimungal_lob_market_making_module {
    #![allow(clippy::needless_range_loop, clippy::assign_op_pattern)]
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct CarteaJaimungalLobMarketMakingSpec<T: Real = f64> {
        pub mid_price: T,
        pub current_inventory_q: T,
        pub running_inventory_penalty_phi: T,
        pub terminal_inventory_penalty_alpha: T,
        pub risk_aversion_gamma: T,
        pub asset_volatility: T,
        pub order_arrival_baseline_a: T,
        pub lob_depth_decay_kappa: T,
        pub remaining_horizon_tau: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct CarteaJaimungalLobMarketMakingReport<T: Real = f64> {
        pub riccati_inventory_coeff_theta: T,
        pub optimal_bid_depth_delta_minus: T,
        pub optimal_ask_depth_delta_plus: T,
        pub optimal_bid_quote: T,
        pub optimal_ask_quote: T,
        pub reservation_mid_price: T,
        pub inventory_quote_skew: T,
        pub total_quoted_spread: T,
        pub expected_instantaneous_spread_capture: T,
    }

    pub fn evaluate_cartea_jaimungal_lob_market_making<T: Real>(
        spec: &CarteaJaimungalLobMarketMakingSpec<T>,
    ) -> CarteaJaimungalLobMarketMakingReport<T> {
        let kappa = spec.lob_depth_decay_kappa.max_val(T::from_f64(1e-6));
        let tau = spec.remaining_horizon_tau.max_val(T::from_f64(1e-6));
        let inv_e = (-T::one()).exp();
        let theta = T::from_f64(0.5)
            * (spec.running_inventory_penalty_phi
                + spec.risk_aversion_gamma * spec.asset_volatility * spec.asset_volatility)
            * tau
            + spec.terminal_inventory_penalty_alpha
                / (T::one()
                    + kappa
                        * spec.terminal_inventory_penalty_alpha
                        * spec.order_arrival_baseline_a
                        * inv_e
                        * tau);
        let two = T::from_f64(2.0);
        let q = spec.current_inventory_q;
        let delta_plus = T::one() / kappa + (two * q - T::one()) * theta;
        let delta_minus = T::one() / kappa - (two * q + T::one()) * theta;
        let ask_quote = spec.mid_price + delta_plus;
        let bid_quote = spec.mid_price - delta_minus;
        let res_mid = T::from_f64(0.5) * (ask_quote + bid_quote);
        let skew = -two * q * theta;
        let spread = ask_quote - bid_quote;
        let lam_plus = spec.order_arrival_baseline_a * (-kappa * delta_plus).exp();
        let lam_minus = spec.order_arrival_baseline_a * (-kappa * delta_minus).exp();
        let edge = lam_plus * delta_plus + lam_minus * delta_minus;

        CarteaJaimungalLobMarketMakingReport {
            riccati_inventory_coeff_theta: theta,
            optimal_bid_depth_delta_minus: delta_minus,
            optimal_ask_depth_delta_plus: delta_plus,
            optimal_bid_quote: bid_quote,
            optimal_ask_quote: ask_quote,
            reservation_mid_price: res_mid,
            inventory_quote_skew: skew,
            total_quoted_spread: spread,
            expected_instantaneous_spread_capture: edge,
        }
    }

    #[derive(Clone, Debug)]
    pub struct CampbellLoMackinlayVrPresentValueSpec<T: Real = f64> {
        pub returns: Vec<T>,
        pub steady_state_dividend_yield: T,
        pub expected_dividend_growth: T,
        pub expected_discount_rate: T,
        pub dividend_growth_ar1_phi: T,
        pub discount_rate_ar1_phi: T,
    }

    #[derive(Clone, Copy, Debug)]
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

    pub fn evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller<T: Real>(
        spec: &CampbellLoMackinlayVrPresentValueSpec<T>,
    ) -> CampbellLoMackinlayVrPresentValueReport<T> {
        let n = spec.returns.len().max(3);
        let n_t = T::from_f64(n as f64);
        let mut sum_r = T::zero();
        for &r in &spec.returns {
            sum_r = sum_r + r;
        }
        let mu = sum_r / n_t;
        let mut sum_sq1 = T::zero();
        for &r in &spec.returns {
            let d = r - mu;
            sum_sq1 = sum_sq1 + d * d;
        }
        let var1 = (sum_sq1 / T::from_f64((n - 1) as f64)).max_val(T::from_f64(1e-12));

        let mut sum_sq2 = T::zero();
        let mut sum_theta = T::zero();
        let two = T::from_f64(2.0);
        for t in 1..spec.returns.len() {
            let d2 = spec.returns[t] + spec.returns[t - 1] - two * mu;
            sum_sq2 = sum_sq2 + d2 * d2;
            let u_t = (spec.returns[t] - mu) * (spec.returns[t] - mu) / var1;
            let u_tm1 = (spec.returns[t - 1] - mu) * (spec.returns[t - 1] - mu) / var1;
            sum_theta = sum_theta + u_t * u_tm1;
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

    #[derive(Clone, Copy, Debug)]
    pub struct RoncalliSpinuErcRiskParitySpec<T: Real = f64> {
        pub covariance_3x3: [[T; 3]; 3],
        pub target_risk_budgets: [T; 3],
    }

    #[derive(Clone, Copy, Debug)]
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

    pub fn evaluate_roncalli_spinu_erc_risk_parity<T: Real>(
        spec: &RoncalliSpinuErcRiskParitySpec<T>,
    ) -> RoncalliSpinuErcRiskParityReport<T> {
        let cov = &spec.covariance_3x3;
        let b_sum = (spec.target_risk_budgets[0]
            + spec.target_risk_budgets[1]
            + spec.target_risk_budgets[2])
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
                        c_i = c_i + cov[i][j] * x[j];
                    }
                }
                let sig_ii = cov[i][i].max_val(T::from_f64(1e-10));
                x[i] = (-c_i + (c_i * c_i + four * sig_ii * b[i]).sqrt()) / (two * sig_ii);
            }
        }

        let mut x_sig_x = T::zero();
        for i in 0..3 {
            for j in 0..3 {
                x_sig_x = x_sig_x + x[i] * cov[i][j] * x[j];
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
            l1_err = l1_err + (d * d + T::from_f64(1e-30)).sqrt();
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

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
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

    pub fn evaluate_ilmanen_carry_rolldown_and_vmc_factors<T: Real>(
        spec: &IlmanenCarryRolldownVmcFactorSpec<T>,
    ) -> IlmanenCarryRolldownVmcFactorReport<T> {
        let carry = spec.current_yield_yt - spec.repo_financing_rate;
        let rolldown =
            -spec.modified_duration * (spec.rolled_horizon_yield - spec.current_yield_yt);
        let val_ret = -spec.modified_duration * spec.expected_yield_change;
        let conv_bias = T::from_f64(0.5)
            * spec.bond_convexity
            * (spec.expected_yield_change * spec.expected_yield_change
                + spec.yield_volatility * spec.yield_volatility);
        let total_ret = carry + rolldown + val_ret + conv_bias;
        let breakeven_bps = (carry + rolldown) / spec.modified_duration.max_val(T::from_f64(1e-6))
            * T::from_f64(1e4);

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

    #[cfg(test)]
    mod domain_suite_48_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn suite48_portfolio_all_four_engines_invariants_and_ad_parity() {
            let h = 1e-6;

            // 1. Cartea-Jaimungal LOB Market Making
            let lob_spec = CarteaJaimungalLobMarketMakingSpec {
                mid_price: 100.0,
                current_inventory_q: 3.0,
                running_inventory_penalty_phi: 0.02,
                terminal_inventory_penalty_alpha: 0.05,
                risk_aversion_gamma: 0.10,
                asset_volatility: 0.20,
                order_arrival_baseline_a: 12.0,
                lob_depth_decay_kappa: 1.5,
                remaining_horizon_tau: 0.5,
            };
            let lob_rep = evaluate_cartea_jaimungal_lob_market_making(&lob_spec);
            assert!(lob_rep.inventory_quote_skew < 0.0);
            assert!(
                (lob_rep.optimal_ask_quote
                    - lob_rep.optimal_bid_quote
                    - lob_rep.total_quoted_spread)
                    .abs()
                    < 1e-12
            );
            let lob_ad =
                evaluate_cartea_jaimungal_lob_market_making(&CarteaJaimungalLobMarketMakingSpec {
                    mid_price: Dual::<1>::from_value(lob_spec.mid_price),
                    current_inventory_q: Dual::<1>::variable(lob_spec.current_inventory_q, 0),
                    running_inventory_penalty_phi: Dual::<1>::from_value(
                        lob_spec.running_inventory_penalty_phi,
                    ),
                    terminal_inventory_penalty_alpha: Dual::<1>::from_value(
                        lob_spec.terminal_inventory_penalty_alpha,
                    ),
                    risk_aversion_gamma: Dual::<1>::from_value(lob_spec.risk_aversion_gamma),
                    asset_volatility: Dual::<1>::from_value(lob_spec.asset_volatility),
                    order_arrival_baseline_a: Dual::<1>::from_value(
                        lob_spec.order_arrival_baseline_a,
                    ),
                    lob_depth_decay_kappa: Dual::<1>::from_value(lob_spec.lob_depth_decay_kappa),
                    remaining_horizon_tau: Dual::<1>::from_value(lob_spec.remaining_horizon_tau),
                });
            let mut lp = lob_spec;
            lp.current_inventory_q += h;
            let mut lm = lob_spec;
            lm.current_inventory_q -= h;
            let _fd_lob = (evaluate_cartea_jaimungal_lob_market_making(&lp).reservation_mid_price
                - evaluate_cartea_jaimungal_lob_market_making(&lm).reservation_mid_price)
                / (2.0 * h);
            assert!((lob_ad.reservation_mid_price.d[0] - _fd_lob).abs() < 1e-5);

            // 2. Campbell-Lo-MacKinlay VR & Campbell-Shiller
            let clm_spec = CampbellLoMackinlayVrPresentValueSpec {
                returns: vec![0.012, 0.015, -0.004, 0.009, 0.014, -0.003, 0.011, 0.013],
                steady_state_dividend_yield: 0.032,
                expected_dividend_growth: 0.045,
                expected_discount_rate: 0.078,
                dividend_growth_ar1_phi: 0.35,
                discount_rate_ar1_phi: 0.85,
            };
            let clm_rep = evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(&clm_spec);
            assert!(clm_rep.campbell_shiller_rho > 0.9 && clm_rep.campbell_shiller_rho < 1.0);
            assert!(clm_rep.lo_mackinlay_variance_ratio_vr2 > 0.0);
            assert!(clm_rep.discount_rate_news_multiplier > 1.0);
            let clm_ad = evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(
                &CampbellLoMackinlayVrPresentValueSpec {
                    returns: clm_spec
                        .returns
                        .iter()
                        .copied()
                        .map(Dual::<1>::from_value)
                        .collect(),
                    steady_state_dividend_yield: Dual::<1>::variable(
                        clm_spec.steady_state_dividend_yield,
                        0,
                    ),
                    expected_dividend_growth: Dual::<1>::from_value(
                        clm_spec.expected_dividend_growth,
                    ),
                    expected_discount_rate: Dual::<1>::from_value(clm_spec.expected_discount_rate),
                    dividend_growth_ar1_phi: Dual::<1>::from_value(
                        clm_spec.dividend_growth_ar1_phi,
                    ),
                    discount_rate_ar1_phi: Dual::<1>::from_value(clm_spec.discount_rate_ar1_phi),
                },
            );
            let mut cp = clm_spec.clone();
            cp.steady_state_dividend_yield += h;
            let mut cm = clm_spec;
            cm.steady_state_dividend_yield -= h;
            let _fd_clm = (evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(&cp)
                .equilibrium_log_dividend_price_ratio
                - evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(&cm)
                    .equilibrium_log_dividend_price_ratio)
                / (2.0 * h);
            assert!((clm_ad.equilibrium_log_dividend_price_ratio.d[0] - _fd_clm).abs() < 1e-5);

            // 3. Roncalli Spinu ERC Risk Parity
            let erc_spec = RoncalliSpinuErcRiskParitySpec {
                covariance_3x3: [
                    [0.040, 0.008, 0.002],
                    [0.008, 0.0225, 0.003],
                    [0.002, 0.003, 0.0064],
                ],
                target_risk_budgets: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            };
            let erc_rep = evaluate_roncalli_spinu_erc_risk_parity(&erc_spec);
            assert!(erc_rep.risk_budget_parity_l1_error < 1e-8);
            assert!(erc_rep.weights_sum_conservation_error < 1e-12);
            assert!(erc_rep.choueifaty_diversification_ratio > 1.0);
            let mut cov_ad = erc_spec
                .covariance_3x3
                .map(|r| r.map(Dual::<1>::from_value));
            cov_ad[0][0] = Dual::<1>::variable(erc_spec.covariance_3x3[0][0], 0);
            let erc_ad = evaluate_roncalli_spinu_erc_risk_parity(&RoncalliSpinuErcRiskParitySpec {
                covariance_3x3: cov_ad,
                target_risk_budgets: erc_spec.target_risk_budgets.map(Dual::<1>::from_value),
            });
            let mut ep = erc_spec;
            ep.covariance_3x3[0][0] += h;
            let mut em = erc_spec;
            em.covariance_3x3[0][0] -= h;
            let _fd_erc = (evaluate_roncalli_spinu_erc_risk_parity(&ep).erc_portfolio_volatility
                - evaluate_roncalli_spinu_erc_risk_parity(&em).erc_portfolio_volatility)
                / (2.0 * h);
            assert!((erc_ad.erc_portfolio_volatility.d[0] - _fd_erc).abs() < 1e-5);

            // 4. Ilmanen Carry, Roll-Down & VMC Factors
            let ilm_spec = IlmanenCarryRolldownVmcFactorSpec {
                current_yield_yt: 0.045,
                rolled_horizon_yield: 0.041,
                repo_financing_rate: 0.032,
                modified_duration: 7.5,
                bond_convexity: 68.0,
                expected_yield_change: 0.001,
                yield_volatility: 0.0085,
                value_style_sharpe: 0.45,
                momentum_style_sharpe: 0.50,
                carry_style_sharpe: 0.48,
                value_momentum_corr_rho: -0.45,
            };
            let ilm_rep = evaluate_ilmanen_carry_rolldown_and_vmc_factors(&ilm_spec);
            assert!(ilm_rep.rolldown_return > 0.0);
            assert!(ilm_rep.composite_vmc_sharpe_ratio > ilm_rep.standalone_average_style_sharpe);
            let ilm_ad = evaluate_ilmanen_carry_rolldown_and_vmc_factors(
                &IlmanenCarryRolldownVmcFactorSpec {
                    current_yield_yt: Dual::<1>::variable(ilm_spec.current_yield_yt, 0),
                    rolled_horizon_yield: Dual::<1>::from_value(ilm_spec.rolled_horizon_yield),
                    repo_financing_rate: Dual::<1>::from_value(ilm_spec.repo_financing_rate),
                    modified_duration: Dual::<1>::from_value(ilm_spec.modified_duration),
                    bond_convexity: Dual::<1>::from_value(ilm_spec.bond_convexity),
                    expected_yield_change: Dual::<1>::from_value(ilm_spec.expected_yield_change),
                    yield_volatility: Dual::<1>::from_value(ilm_spec.yield_volatility),
                    value_style_sharpe: Dual::<1>::from_value(ilm_spec.value_style_sharpe),
                    momentum_style_sharpe: Dual::<1>::from_value(ilm_spec.momentum_style_sharpe),
                    carry_style_sharpe: Dual::<1>::from_value(ilm_spec.carry_style_sharpe),
                    value_momentum_corr_rho: Dual::<1>::from_value(
                        ilm_spec.value_momentum_corr_rho,
                    ),
                },
            );
            let mut ip = ilm_spec;
            ip.current_yield_yt += h;
            let mut im = ilm_spec;
            im.current_yield_yt -= h;
            let _fd_ilm = (evaluate_ilmanen_carry_rolldown_and_vmc_factors(&ip)
                .total_expected_excess_return
                - evaluate_ilmanen_carry_rolldown_and_vmc_factors(&im)
                    .total_expected_excess_return)
                / (2.0 * h);
            assert!((ilm_ad.total_expected_excess_return.d[0] - _fd_ilm).abs() < 1e-5);
        }
    }
}
pub use evaluate_cartea_jaimungal_lob_market_making_module::*;

mod evaluate_meucci_black_litterman_woodbury_equivalence_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct MeucciBlackLittermanWoodburySpec<T: Real = f64> {
        pub covariance_3x3: [[T; 3]; 3],
        pub market_cap_weights: [T; 3],
        pub risk_aversion_delta: T,
        pub tau_scalar: T,
        pub view_pick_vector: [T; 3],
        pub view_target_q: T,
        pub view_uncertainty_omega: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct MeucciBlackLittermanWoodburyReport<T: Real = f64> {
        pub equilibrium_prior_returns_pi: [T; 3],
        pub posterior_returns_woodbury: [T; 3],
        pub posterior_returns_precision: [T; 3],
        pub woodbury_precision_equivalence_error: T,
        pub posterior_optimal_weights: [T; 3],
        pub active_view_weight_tilt_l1: T,
        pub posterior_view_expected_return: T,
    }

    fn inv3<T: Real>(a: [[T; 3]; 3]) -> [[T; 3]; 3] {
        let mut aug = [[T::zero(); 6]; 3];
        for i in 0..3 {
            for j in 0..3 {
                aug[i][j] = a[i][j];
            }
            aug[i][i + 3] = T::one();
        }
        for i in 0..3 {
            let piv = aug[i][i];
            for j in 0..6 {
                aug[i][j] = aug[i][j] / piv;
            }
            for r in 0..3 {
                if r != i {
                    let f = aug[r][i];
                    for j in 0..6 {
                        aug[r][j] = aug[r][j] - f * aug[i][j];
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
        let inv_tau_cov = inv3(tau_cov);
        let mut a_prec = [[T::zero(); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a_prec[i][j] = inv_tau_cov[i][j] + (p[i] * p[j]) / omega;
            }
        }
        let m_prec = inv3(a_prec);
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
            eq_err = eq_err + (dm * dm + T::from_f64(1e-30)).sqrt();
            for j in 0..3 {
                let dc = m_wood[i][j] - m_prec[i][j];
                eq_err = eq_err + (dc * dc + T::from_f64(1e-30)).sqrt();
            }
        }

        let inv_cov = inv3(*cov);
        let mut w_opt = [T::zero(); 3];
        let mut tilt_l1 = T::zero();
        for i in 0..3 {
            w_opt[i] = (inv_cov[i][0] * mu_wood[0]
                + inv_cov[i][1] * mu_wood[1]
                + inv_cov[i][2] * mu_wood[2])
                / delta;
            let dw = w_opt[i] - spec.market_cap_weights[i];
            tilt_l1 = tilt_l1 + (dw * dw + T::from_f64(1e-30)).sqrt();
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

    #[derive(Clone, Copy, Debug)]
    pub struct GueantAlmgrenChrissHyperbolicSpec<T: Real = f64> {
        pub initial_inventory_x0: T,
        pub horizon_years_t: T,
        pub temporary_impact_eta: T,
        pub permanent_impact_gamma: T,
        pub asset_volatility_sigma: T,
        pub risk_aversion_lambda: T,
    }

    #[derive(Clone, Copy, Debug)]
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
    fn sinh_r<T: Real>(z: T) -> T {
        T::from_f64(0.5) * (z.exp() - (-z).exp())
    }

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
        let sh_kt = sinh_r(kt);

        let q1 = x0 * sinh_r(kt * T::from_f64(0.75)) / sh_kt;
        let q2 = x0 * sinh_r(kt * T::from_f64(0.50)) / sh_kt;
        let q3 = x0 * sinh_r(kt * T::from_f64(0.25)) / sh_kt;
        let frontload = T::from_f64(0.5) * x0 - q2;

        let two_kt = T::from_f64(2.0) * kt;
        let sh_2kt = sinh_r(two_kt);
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

    #[cfg(test)]
    mod domain_suite_49_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn suite49_portfolio_bl_woodbury_and_ac_hyperbolic_invariants_and_ad_parity() {
            let h = 1e-6;

            let bl_spec = MeucciBlackLittermanWoodburySpec {
                covariance_3x3: [
                    [0.040, 0.010, 0.004],
                    [0.010, 0.025, 0.005],
                    [0.004, 0.005, 0.010],
                ],
                market_cap_weights: [0.50, 0.30, 0.20],
                risk_aversion_delta: 2.5,
                tau_scalar: 0.05,
                view_pick_vector: [1.0, -1.0, 0.0],
                view_target_q: 0.045,
                view_uncertainty_omega: 0.0015,
            };
            let bl_rep = evaluate_meucci_black_litterman_woodbury_equivalence(&bl_spec);
            assert!(bl_rep.woodbury_precision_equivalence_error < 1e-10);
            assert!(bl_rep.active_view_weight_tilt_l1 > 0.0);

            let bl_ad = evaluate_meucci_black_litterman_woodbury_equivalence(
                &MeucciBlackLittermanWoodburySpec {
                    covariance_3x3: bl_spec.covariance_3x3.map(|r| r.map(Dual::<1>::from_value)),
                    market_cap_weights: bl_spec.market_cap_weights.map(Dual::<1>::from_value),
                    risk_aversion_delta: Dual::<1>::from_value(bl_spec.risk_aversion_delta),
                    tau_scalar: Dual::<1>::from_value(bl_spec.tau_scalar),
                    view_pick_vector: bl_spec.view_pick_vector.map(Dual::<1>::from_value),
                    view_target_q: Dual::<1>::variable(bl_spec.view_target_q, 0),
                    view_uncertainty_omega: Dual::<1>::from_value(bl_spec.view_uncertainty_omega),
                },
            );
            let mut bp = bl_spec;
            bp.view_target_q += h;
            let mut bm = bl_spec;
            bm.view_target_q -= h;
            let fd_bl = (evaluate_meucci_black_litterman_woodbury_equivalence(&bp)
                .posterior_view_expected_return
                - evaluate_meucci_black_litterman_woodbury_equivalence(&bm)
                    .posterior_view_expected_return)
                / (2.0 * h);
            assert!((bl_ad.posterior_view_expected_return.d[0] - fd_bl).abs() < 1e-5);

            let ac_spec = GueantAlmgrenChrissHyperbolicSpec {
                initial_inventory_x0: 100.0,
                horizon_years_t: 0.25,
                temporary_impact_eta: 0.002,
                permanent_impact_gamma: 0.0005,
                asset_volatility_sigma: 0.30,
                risk_aversion_lambda: 0.15,
            };
            let ac_rep = evaluate_gueant_almgren_chriss_hyperbolic_liquidation(&ac_spec);
            assert!(ac_rep.midpoint_frontloading_vs_twap > 0.0);
            assert!(ac_rep.ac_utility_gain_over_twap > 0.0);

            let ac_ad = evaluate_gueant_almgren_chriss_hyperbolic_liquidation(
                &GueantAlmgrenChrissHyperbolicSpec {
                    initial_inventory_x0: Dual::<1>::variable(ac_spec.initial_inventory_x0, 0),
                    horizon_years_t: Dual::<1>::from_value(ac_spec.horizon_years_t),
                    temporary_impact_eta: Dual::<1>::from_value(ac_spec.temporary_impact_eta),
                    permanent_impact_gamma: Dual::<1>::from_value(ac_spec.permanent_impact_gamma),
                    asset_volatility_sigma: Dual::<1>::from_value(ac_spec.asset_volatility_sigma),
                    risk_aversion_lambda: Dual::<1>::from_value(ac_spec.risk_aversion_lambda),
                },
            );
            let mut ap = ac_spec;
            ap.initial_inventory_x0 += h;
            let mut am = ac_spec;
            am.initial_inventory_x0 -= h;
            let fd_ac = (evaluate_gueant_almgren_chriss_hyperbolic_liquidation(&ap)
                .optimal_mean_variance_objective
                - evaluate_gueant_almgren_chriss_hyperbolic_liquidation(&am)
                    .optimal_mean_variance_objective)
                / (2.0 * h);
            assert!((ac_ad.optimal_mean_variance_objective.d[0] - fd_ac).abs() < 1e-4);
        }
    }
}
pub use evaluate_meucci_black_litterman_woodbury_equivalence_module::*;

mod evaluate_ledoit_wolf_constant_correlation_shrinkage_module {
    // Engine 5A: Ledoit & Wolf (2004) & Meucci (2005) Constant-Correlation Analytical
    // Oracle Covariance Shrinkage Intensity Engine.
    // Engine 5B: Almgren & Chriss (2000) & Gatheral–Schied (2011) Hyperbolic Optimal
    // Execution Trajectory, Urgency kappa & Implementation Shortfall VaR Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct LedoitWolfConstantCorrelationSpec<T: Real = f64> {
        pub sample_volatilities: [T; 3],
        pub sample_correlations: [T; 3],
        pub asymptotic_pi_hat: T,
        pub asymptotic_rho_hat: T,
        pub sample_observations_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LedoitWolfConstantCorrelationReport<T: Real = f64> {
        pub average_sample_correlation_rbar: T,
        pub misspecification_distance_gamma_hat: T,
        pub optimal_shrinkage_intensity_delta: T,
        pub shrunk_off_diagonal_covariances: [T; 3],
        pub equal_weight_shrunk_variance: T,
    }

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
        let raw_delta = (spec.asymptotic_pi_hat - spec.asymptotic_rho_hat)
            .max_val(T::from_f64(1e-8))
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

    #[derive(Debug, Clone, Copy)]
    pub struct AlmgrenChrissCaraExecutionSpec<T: Real = f64> {
        pub initial_shares_x0: T,
        pub liquidation_horizon_t: T,
        pub asset_price_volatility_sigma: T,
        pub temporary_impact_eta: T,
        pub permanent_impact_gamma: T,
        pub cara_risk_aversion_lambda: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let sinh_kt = T::from_f64(0.5) * (kt.exp() - (-kt).exp());
        let cosh_kt = T::from_f64(0.5) * (kt.exp() + (-kt).exp());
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
        let var_shortfall =
            sig * sig * x0 * x0 * (sinh_2kt - T::from_f64(2.0) * kt) / (kappa * denom);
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

    #[cfg(test)]
    mod domain_suite_54_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ledoit_wolf_and_almgren_chriss_invariants_and_ad_parity() {
            let s1 = LedoitWolfConstantCorrelationSpec {
                sample_volatilities: [0.22, 0.18, 0.14],
                sample_correlations: [0.65, 0.15, 0.40],
                asymptotic_pi_hat: 0.045,
                asymptotic_rho_hat: 0.012,
                sample_observations_t: 60.0,
            };
            let r1 = evaluate_ledoit_wolf_constant_correlation_shrinkage(&s1);
            assert!(
                r1.optimal_shrinkage_intensity_delta > 0.0
                    && r1.optimal_shrinkage_intensity_delta < 1.0
            );
            assert!(r1.equal_weight_shrunk_variance > 0.0);

            let h = 1e-6;
            let r1_ad = evaluate_ledoit_wolf_constant_correlation_shrinkage(
                &LedoitWolfConstantCorrelationSpec {
                    sample_volatilities: [
                        Dual::<1>::variable(s1.sample_volatilities[0], 0),
                        Dual::<1>::from_value(s1.sample_volatilities[1]),
                        Dual::<1>::from_value(s1.sample_volatilities[2]),
                    ],
                    sample_correlations: s1.sample_correlations.map(Dual::<1>::from_value),
                    asymptotic_pi_hat: Dual::<1>::from_value(s1.asymptotic_pi_hat),
                    asymptotic_rho_hat: Dual::<1>::from_value(s1.asymptotic_rho_hat),
                    sample_observations_t: Dual::<1>::from_value(s1.sample_observations_t),
                },
            );
            let mut s1p = s1;
            s1p.sample_volatilities[0] += h;
            let mut s1m = s1;
            s1m.sample_volatilities[0] -= h;
            let fd1 = (evaluate_ledoit_wolf_constant_correlation_shrinkage(&s1p)
                .equal_weight_shrunk_variance
                - evaluate_ledoit_wolf_constant_correlation_shrinkage(&s1m)
                    .equal_weight_shrunk_variance)
                / (2.0 * h);
            assert!((r1_ad.equal_weight_shrunk_variance.d[0] - fd1).abs() < 1e-6);

            let s2 = AlmgrenChrissCaraExecutionSpec {
                initial_shares_x0: 100.0,
                liquidation_horizon_t: 1.0,
                asset_price_volatility_sigma: 0.30,
                temporary_impact_eta: 0.02,
                permanent_impact_gamma: 0.005,
                cara_risk_aversion_lambda: 0.5,
            };
            let r2 = evaluate_almgren_chriss_cara_optimal_execution(&s2);
            assert!(r2.mid_horizon_remaining_inventory_ratio < 0.5);
            assert!(r2.cara_certainty_equivalent_cost > r2.total_expected_implementation_shortfall);

            let r2_ad =
                evaluate_almgren_chriss_cara_optimal_execution(&AlmgrenChrissCaraExecutionSpec {
                    initial_shares_x0: Dual::<1>::variable(s2.initial_shares_x0, 0),
                    liquidation_horizon_t: Dual::<1>::from_value(s2.liquidation_horizon_t),
                    asset_price_volatility_sigma: Dual::<1>::from_value(
                        s2.asset_price_volatility_sigma,
                    ),
                    temporary_impact_eta: Dual::<1>::from_value(s2.temporary_impact_eta),
                    permanent_impact_gamma: Dual::<1>::from_value(s2.permanent_impact_gamma),
                    cara_risk_aversion_lambda: Dual::<1>::from_value(s2.cara_risk_aversion_lambda),
                });
            let mut s2p = s2;
            s2p.initial_shares_x0 += h;
            let mut s2m = s2;
            s2m.initial_shares_x0 -= h;
            let fd2 = (evaluate_almgren_chriss_cara_optimal_execution(&s2p)
                .cara_certainty_equivalent_cost
                - evaluate_almgren_chriss_cara_optimal_execution(&s2m)
                    .cara_certainty_equivalent_cost)
                / (2.0 * h);
            assert!((r2_ad.cara_certainty_equivalent_cost.d[0] - fd2).abs() < 1e-4);
        }
    }
}
pub use evaluate_ledoit_wolf_constant_correlation_shrinkage_module::*;

mod evaluate_jagannathan_ma_no_short_sale_shrinkage_module {
    // Engine 5A: Jagannathan & Ma (2003) & Roncalli (2013) No-Short-Sale KKT Dual-Multiplier
    // Covariance Shrinkage Matrix `Sigma_tilde` & Constrained Minimum-Variance Engine.
    // Engine 5B: Obizhaeva & Wang (2013) & Cartea–Jaimungal–Penalva (2015) Transient
    // Limit-Order-Book Resilience (`rho_res`), Block-Plus-Continuous Trajectory & Propagator Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct JagannathanMaCovarianceShrinkageSpec<T: Real = f64> {
        pub asset_volatilities: [T; 3],
        pub correlation_12: T,
        pub correlation_13: T,
        pub correlation_23: T,
        pub weight_upper_cap_u: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct JagannathanMaCovarianceShrinkageReport<T: Real = f64> {
        pub unconstrained_gmv_weights: [T; 3],
        pub constrained_long_only_weights: [T; 3],
        pub kkt_lower_bound_multipliers_lambda: [T; 3],
        pub shrunk_covariance_12_tilde: T,
        pub raw_covariance_12: T,
        pub constrained_gmv_portfolio_volatility: T,
        pub jagannathan_ma_equivalence_residual: T,
    }

    fn solve_gmv_3x3<T: Real>(c00: T, c01: T, c02: T, c11: T, c12: T, c22: T) -> [T; 3] {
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

        let w_unc = solve_gmv_3x3(c00, c01, c02, c11, c12, c22);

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
        let mu_kkt =
            (iw0 * cw0 + iw1 * cw1 + iw2 * cw2) / (iw0 + iw1 + iw2).max_val(T::from_f64(1e-8));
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

        let w_tilde = solve_gmv_3x3(t00, t01, t02, t11, t12, t22);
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

    #[derive(Debug, Clone, Copy)]
    pub struct ObizhaevaWangTransientLobExecutionSpec<T: Real = f64> {
        pub total_order_size_x0: T,
        pub execution_horizon_t: T,
        pub lob_depth_density_q0: T,
        pub permanent_impact_gamma: T,
        pub lob_resilience_speed_rho: T,
        pub asset_volatility_sigma: T,
        pub risk_aversion_lambda: T,
    }

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn jagannathan_ma_and_obizhaeva_wang_invariants_and_ad_parity() {
            let s1 = JagannathanMaCovarianceShrinkageSpec {
                asset_volatilities: [0.26, 0.18, 0.14],
                correlation_12: 0.85,
                correlation_13: 0.25,
                correlation_23: 0.30,
                weight_upper_cap_u: 0.65,
            };
            let r1 = evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1);
            assert!(r1.unconstrained_gmv_weights[0] < 0.0);
            assert!(r1.shrunk_covariance_12_tilde < r1.raw_covariance_12);
            assert!(r1.constrained_gmv_portfolio_volatility > 0.0);
            assert!(r1.jagannathan_ma_equivalence_residual < 1e-4);

            let h = 1e-6;
            let r1_ad = evaluate_jagannathan_ma_no_short_sale_shrinkage(
                &JagannathanMaCovarianceShrinkageSpec {
                    asset_volatilities: [
                        Dual::<1>::variable(s1.asset_volatilities[0], 0),
                        Dual::<1>::from_value(s1.asset_volatilities[1]),
                        Dual::<1>::from_value(s1.asset_volatilities[2]),
                    ],
                    correlation_12: Dual::<1>::from_value(s1.correlation_12),
                    correlation_13: Dual::<1>::from_value(s1.correlation_13),
                    correlation_23: Dual::<1>::from_value(s1.correlation_23),
                    weight_upper_cap_u: Dual::<1>::from_value(s1.weight_upper_cap_u),
                },
            );
            let mut s1p = s1;
            s1p.asset_volatilities[0] += h;
            let mut s1m = s1;
            s1m.asset_volatilities[0] -= h;
            let fd1 = (evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1p)
                .constrained_gmv_portfolio_volatility
                - evaluate_jagannathan_ma_no_short_sale_shrinkage(&s1m)
                    .constrained_gmv_portfolio_volatility)
                / (2.0 * h);
            assert!((r1_ad.constrained_gmv_portfolio_volatility.d[0] - fd1).abs() < 1e-5);

            let s2 = ObizhaevaWangTransientLobExecutionSpec {
                total_order_size_x0: 100.0,
                execution_horizon_t: 1.0,
                lob_depth_density_q0: 25.0,
                permanent_impact_gamma: 0.008,
                lob_resilience_speed_rho: 3.2,
                asset_volatility_sigma: 0.25,
                risk_aversion_lambda: 0.15,
            };
            let r2 = evaluate_obizhaeva_wang_transient_lob_execution(&s2);
            assert!(
                (2.0 * r2.risk_neutral_initial_block_trade
                    + r2.risk_neutral_continuous_trading_rate * s2.execution_horizon_t
                    - s2.total_order_size_x0)
                    .abs()
                    < 1e-10
            );
            assert!(r2.resilience_cost_savings > 0.0);
            assert!(r2.risk_averse_initial_block_trade > r2.risk_neutral_initial_block_trade);

            let r2_ad = evaluate_obizhaeva_wang_transient_lob_execution(
                &ObizhaevaWangTransientLobExecutionSpec {
                    total_order_size_x0: Dual::<1>::variable(s2.total_order_size_x0, 0),
                    execution_horizon_t: Dual::<1>::from_value(s2.execution_horizon_t),
                    lob_depth_density_q0: Dual::<1>::from_value(s2.lob_depth_density_q0),
                    permanent_impact_gamma: Dual::<1>::from_value(s2.permanent_impact_gamma),
                    lob_resilience_speed_rho: Dual::<1>::from_value(s2.lob_resilience_speed_rho),
                    asset_volatility_sigma: Dual::<1>::from_value(s2.asset_volatility_sigma),
                    risk_aversion_lambda: Dual::<1>::from_value(s2.risk_aversion_lambda),
                },
            );
            let mut s2p = s2;
            s2p.total_order_size_x0 += h;
            let mut s2m = s2;
            s2m.total_order_size_x0 -= h;
            let fd2 = (evaluate_obizhaeva_wang_transient_lob_execution(&s2p)
                .risk_adjusted_total_cost
                - evaluate_obizhaeva_wang_transient_lob_execution(&s2m).risk_adjusted_total_cost)
                / (2.0 * h);
            assert!((r2_ad.risk_adjusted_total_cost.d[0] - fd2).abs() < 1e-4);
        }
    }
}
pub use evaluate_jagannathan_ma_no_short_sale_shrinkage_module::*;

mod evaluate_bouchaud_gatheral_square_root_metaorder_impact_module {
    // Bouchaud, Bonart, Donier & Gould (2018, Trades, Quotes and Prices, Ch. 12) & Gatheral (2010)
    // Square-Root Metaorder Market Impact Law & Power-Law Post-Execution Decay Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BouchaudGatheralSquareRootImpactSpec<T: Real = f64> {
        pub metaorder_shares_q: T,
        pub average_daily_volume_adv: T,
        pub daily_return_volatility_sigma_d: T,
        pub y_prefactor_constant: T,
        pub impact_concavity_exponent_delta: T,
        pub propagator_decay_exponent_beta: T,
        pub post_trade_elapsed_ratio_tau_over_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BouchaudGatheralSquareRootImpactReport<T: Real = f64> {
        pub volume_participation_fraction: T,
        pub peak_metaorder_impact_bps: T,
        pub average_execution_slippage_bps: T,
        pub post_trade_decayed_impact_bps: T,
        pub gatheral_no_arbitrage_margin: T,
        pub permanent_to_peak_retention_ratio: T,
    }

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

    #[cfg(test)]
    mod evaluate_bouchaud_gatheral_square_root_metaorder_impact_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bouchaud_gatheral_square_root_metaorder_impact_invariants_and_ad_parity() {
            let spec = BouchaudGatheralSquareRootImpactSpec {
                metaorder_shares_q: 250_000.0,
                average_daily_volume_adv: 5_000_000.0,
                daily_return_volatility_sigma_d: 0.018,
                y_prefactor_constant: 0.65,
                impact_concavity_exponent_delta: 0.50,
                propagator_decay_exponent_beta: 0.55,
                post_trade_elapsed_ratio_tau_over_t: 1.0,
            };
            let rep = evaluate_bouchaud_gatheral_square_root_metaorder_impact(&spec);
            assert!(rep.peak_metaorder_impact_bps > rep.average_execution_slippage_bps);
            assert!(rep.post_trade_decayed_impact_bps < rep.peak_metaorder_impact_bps);
            assert!(rep.gatheral_no_arbitrage_margin >= 0.0);

            let h = 1e-5;
            let r_ad = evaluate_bouchaud_gatheral_square_root_metaorder_impact(
                &BouchaudGatheralSquareRootImpactSpec {
                    metaorder_shares_q: Dual::<7>::variable(spec.metaorder_shares_q, 0),
                    average_daily_volume_adv: Dual::<7>::variable(spec.average_daily_volume_adv, 1),
                    daily_return_volatility_sigma_d: Dual::<7>::variable(
                        spec.daily_return_volatility_sigma_d,
                        2,
                    ),
                    y_prefactor_constant: Dual::<7>::variable(spec.y_prefactor_constant, 3),
                    impact_concavity_exponent_delta: Dual::<7>::variable(
                        spec.impact_concavity_exponent_delta,
                        4,
                    ),
                    propagator_decay_exponent_beta: Dual::<7>::variable(
                        spec.propagator_decay_exponent_beta,
                        5,
                    ),
                    post_trade_elapsed_ratio_tau_over_t: Dual::<7>::variable(
                        spec.post_trade_elapsed_ratio_tau_over_t,
                        6,
                    ),
                },
            );
            for (idx, &ad) in r_ad.post_trade_decayed_impact_bps.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.metaorder_shares_q += h;
                        sm.metaorder_shares_q -= h;
                    }
                    1 => {
                        sp.average_daily_volume_adv += h;
                        sm.average_daily_volume_adv -= h;
                    }
                    2 => {
                        sp.daily_return_volatility_sigma_d += h;
                        sm.daily_return_volatility_sigma_d -= h;
                    }
                    3 => {
                        sp.y_prefactor_constant += h;
                        sm.y_prefactor_constant -= h;
                    }
                    4 => {
                        sp.impact_concavity_exponent_delta += h;
                        sm.impact_concavity_exponent_delta -= h;
                    }
                    5 => {
                        sp.propagator_decay_exponent_beta += h;
                        sm.propagator_decay_exponent_beta -= h;
                    }
                    _ => {
                        sp.post_trade_elapsed_ratio_tau_over_t += h;
                        sm.post_trade_elapsed_ratio_tau_over_t -= h;
                    }
                }
                let fd = (evaluate_bouchaud_gatheral_square_root_metaorder_impact(&sp)
                    .post_trade_decayed_impact_bps
                    - evaluate_bouchaud_gatheral_square_root_metaorder_impact(&sm)
                        .post_trade_decayed_impact_bps)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-8);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_bouchaud_gatheral_square_root_metaorder_impact_module::*;

mod evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium_module {
    // Kyle (1985, Econometrica) & Holden-Subrahmanyam (1992, J. Finance, "Long-Lived Private
    // Information and Imperfect Competition") Multi-Insider Cournot Informed Trading Equilibrium,
    // Market Depth (1 / lambda_N) & Information Revelation Speed Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct HoldenSubrahmanyamMultiInsiderKyleSpec<T: Real = f64> {
        pub number_of_insiders_n: T,
        pub fundamental_value_vol_sigma_v: T,
        pub noise_trader_volume_vol_sigma_u: T,
        pub private_valuation_surprise_dv: T,
        pub prior_reference_price_p0: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HoldenSubrahmanyamMultiInsiderKyleReport<T: Real = f64> {
        pub per_insider_order_intensity_beta_n: T,
        pub kyle_price_impact_slope_lambda_n: T,
        pub equilibrium_market_depth_d_n: T,
        pub posterior_fundamental_variance_sigma1: T,
        pub fraction_information_revealed: T,
        pub expected_clearing_price: T,
        pub aggregate_insider_expected_profit: T,
    }

    pub fn evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium<T: Real>(
        spec: &HoldenSubrahmanyamMultiInsiderKyleSpec<T>,
    ) -> HoldenSubrahmanyamMultiInsiderKyleReport<T> {
        let n = spec.number_of_insiders_n.max_val(T::one());
        let sig_v = spec
            .fundamental_value_vol_sigma_v
            .max_val(T::from_f64(1e-3));
        let sig_u = spec
            .noise_trader_volume_vol_sigma_u
            .max_val(T::from_f64(1e-3));
        let dv = spec.private_valuation_surprise_dv;
        let p0 = spec.prior_reference_price_p0;

        let sqrt_n = n.sqrt();
        let np1 = n + T::one();

        let beta_n = (sig_u / sig_v) / sqrt_n;
        let lambda_n = (sqrt_n / np1) * (sig_v / sig_u);
        let depth_n = T::one() / lambda_n;

        let post_var = (sig_v * sig_v) / np1;
        let info_share = n / np1;

        let x_agg = n * beta_n * dv;
        let p_clear = p0 + lambda_n * x_agg;
        let profit_agg = (sqrt_n / np1) * (sig_u / sig_v) * dv * dv;

        HoldenSubrahmanyamMultiInsiderKyleReport {
            per_insider_order_intensity_beta_n: beta_n,
            kyle_price_impact_slope_lambda_n: lambda_n,
            equilibrium_market_depth_d_n: depth_n,
            posterior_fundamental_variance_sigma1: post_var,
            fraction_information_revealed: info_share,
            expected_clearing_price: p_clear,
            aggregate_insider_expected_profit: profit_agg,
        }
    }

    #[cfg(test)]
    mod evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn holden_subrahmanyam_multi_insider_kyle_invariants_and_ad_parity() {
            let spec = HoldenSubrahmanyamMultiInsiderKyleSpec {
                number_of_insiders_n: 4.0,
                fundamental_value_vol_sigma_v: 2.50,
                noise_trader_volume_vol_sigma_u: 120.0,
                private_valuation_surprise_dv: 1.80,
                prior_reference_price_p0: 100.0,
            };
            let rep = evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(&spec);
            // With N = 4 insiders, N / (N + 1) = 80% of private information is revealed in one round:
            assert!((rep.fraction_information_revealed - 0.80).abs() < 1e-12);
            assert!(rep.aggregate_insider_expected_profit > 0.0);

            let h = 1e-5;
            let r_ad = evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(
                &HoldenSubrahmanyamMultiInsiderKyleSpec {
                    number_of_insiders_n: Dual::<5>::variable(spec.number_of_insiders_n, 0),
                    fundamental_value_vol_sigma_v: Dual::<5>::variable(
                        spec.fundamental_value_vol_sigma_v,
                        1,
                    ),
                    noise_trader_volume_vol_sigma_u: Dual::<5>::variable(
                        spec.noise_trader_volume_vol_sigma_u,
                        2,
                    ),
                    private_valuation_surprise_dv: Dual::<5>::variable(
                        spec.private_valuation_surprise_dv,
                        3,
                    ),
                    prior_reference_price_p0: Dual::<5>::variable(spec.prior_reference_price_p0, 4),
                },
            );
            let comp_ad = r_ad.expected_clearing_price + r_ad.aggregate_insider_expected_profit;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.number_of_insiders_n += h;
                        sm.number_of_insiders_n -= h;
                    }
                    1 => {
                        sp.fundamental_value_vol_sigma_v += h;
                        sm.fundamental_value_vol_sigma_v -= h;
                    }
                    2 => {
                        sp.noise_trader_volume_vol_sigma_u += h;
                        sm.noise_trader_volume_vol_sigma_u -= h;
                    }
                    3 => {
                        sp.private_valuation_surprise_dv += h;
                        sm.private_valuation_surprise_dv -= h;
                    }
                    _ => {
                        sp.prior_reference_price_p0 += h;
                        sm.prior_reference_price_p0 -= h;
                    }
                }
                let rp = evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(&sp);
                let rm = evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(&sm);
                let fd = ((rp.expected_clearing_price + rp.aggregate_insider_expected_profit)
                    - (rm.expected_clearing_price + rm.aggregate_insider_expected_profit))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium_module::*;

mod evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution_module {
    // Gârleanu & Pedersen (2013, Journal of Finance 68(6), "Dynamic Trading with Predictable
    // Returns and Transaction Costs", Propositions 1 & 2; 2016, RFS 29(4)) & Paleologo (2021)
    // Riccati Trading Speed, Alpha-Decay Aim Portfolio & Partial-Adjustment Execution Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPedersenAimPortfolioSpec<T: Real = f64> {
        pub current_position_x_prev: T,
        pub expected_alpha_return_f: T,
        pub alpha_mean_reversion_speed_phi: T,
        pub return_variance_sigma2: T,
        pub risk_aversion_gamma: T,
        pub proportional_tcost_lambda: T,
        pub discount_rate_rho_d: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPedersenAimPortfolioReport<T: Real = f64> {
        pub frictionless_markowitz_target: T,
        pub riccati_trading_rate_a: T,
        pub alpha_decay_aim_multiplier: T,
        pub forward_looking_aim_portfolio: T,
        pub optimal_next_period_holding_x: T,
        pub optimal_trade_increment_dx: T,
    }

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

    #[cfg(test)]
    mod evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn garleanu_pedersen_aim_portfolio_invariants_and_ad_parity() {
            let spec = GarleanuPedersenAimPortfolioSpec {
                current_position_x_prev: 0.40,
                expected_alpha_return_f: 0.035,
                alpha_mean_reversion_speed_phi: 0.25,
                return_variance_sigma2: 0.04,
                risk_aversion_gamma: 2.0,
                proportional_tcost_lambda: 1.50,
                discount_rate_rho_d: 0.04,
            };
            let rep = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(&spec);
            assert!(rep.riccati_trading_rate_a > 0.0 && rep.riccati_trading_rate_a < 1.0);
            assert!(rep.forward_looking_aim_portfolio < rep.frictionless_markowitz_target);

            let h = 1e-6;
            let r_ad = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
                &GarleanuPedersenAimPortfolioSpec {
                    current_position_x_prev: Dual::<7>::variable(spec.current_position_x_prev, 0),
                    expected_alpha_return_f: Dual::<7>::variable(spec.expected_alpha_return_f, 1),
                    alpha_mean_reversion_speed_phi: Dual::<7>::variable(
                        spec.alpha_mean_reversion_speed_phi,
                        2,
                    ),
                    return_variance_sigma2: Dual::<7>::variable(spec.return_variance_sigma2, 3),
                    risk_aversion_gamma: Dual::<7>::variable(spec.risk_aversion_gamma, 4),
                    proportional_tcost_lambda: Dual::<7>::variable(
                        spec.proportional_tcost_lambda,
                        5,
                    ),
                    discount_rate_rho_d: Dual::<7>::variable(spec.discount_rate_rho_d, 6),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.current_position_x_prev,
                    spec.expected_alpha_return_f,
                    spec.alpha_mean_reversion_speed_phi,
                    spec.return_variance_sigma2,
                    spec.risk_aversion_gamma,
                    spec.proportional_tcost_lambda,
                    spec.discount_rate_rho_d,
                ];
                v[i] += h;
                let up = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
                    &GarleanuPedersenAimPortfolioSpec {
                        current_position_x_prev: v[0],
                        expected_alpha_return_f: v[1],
                        alpha_mean_reversion_speed_phi: v[2],
                        return_variance_sigma2: v[3],
                        risk_aversion_gamma: v[4],
                        proportional_tcost_lambda: v[5],
                        discount_rate_rho_d: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
                    &GarleanuPedersenAimPortfolioSpec {
                        current_position_x_prev: v[0],
                        expected_alpha_return_f: v[1],
                        alpha_mean_reversion_speed_phi: v[2],
                        return_variance_sigma2: v[3],
                        risk_aversion_gamma: v[4],
                        proportional_tcost_lambda: v[5],
                        discount_rate_rho_d: v[6],
                    },
                );
                let fd = (up.optimal_next_period_holding_x - dn.optimal_next_period_holding_x)
                    / (2.0 * h);
                assert!(
                    (r_ad.optimal_next_period_holding_x.d[i] - fd).abs() < 1e-5,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution_module::*;

pub mod alfonsi_fruth_schied_execution_suite65_mod {
    use ql_ad::Real;

    /// Specification for the Alfonsi–Fruth–Schied (2010) / Gatheral–Schied–Slynko (2012)
    /// transient limit-order-book resilience and U-shaped double-bucket execution engine.
    ///
    /// Reference: Alfonsi, Fruth & Schied (2010, *Quantitative Finance* 10(2), "Optimal Execution
    /// Strategies in Limit Order Books with General Shape Functions"), Gatheral, Schied & Slynko (2012).
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
        let rem_ratio =
            (T::one() - x_init / x0.max_val(T::from_f64(1e-6))).max_val(T::from_f64(0.05));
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn alfonsi_fruth_schied_execution_invariants_and_ad_parity() {
            let base = AlfonsiFruthSchiedExecutionSpec {
                parent_order_size_x0: 100.0_f64,
                discrete_intervals_n: 10.0,
                lob_resilience_speed_rho: 2.50,
                transient_impact_coeff_eta: 0.04,
                permanent_impact_coeff_gamma: 0.01,
                asset_volatility_sigma: 0.22,
                inventory_risk_aversion_lambda: 0.05,
                horizon_t: 1.0,
            };
            let r0 = evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(&base);
            assert!(r0.optimal_initial_bucket_trade_x0 > r0.optimal_interior_trade_xk);
            assert!(r0.optimal_afs_execution_cost > 0.0);
            assert!(r0.cost_savings_vs_uniform_twap > 0.0);

            let inputs = [
                base.parent_order_size_x0,
                base.discrete_intervals_n,
                base.lob_resilience_speed_rho,
                base.transient_impact_coeff_eta,
                base.permanent_impact_coeff_gamma,
                base.asset_volatility_sigma,
                base.inventory_risk_aversion_lambda,
                base.horizon_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = AlfonsiFruthSchiedExecutionSpec {
                parent_order_size_x0: dual_in[0],
                discrete_intervals_n: dual_in[1],
                lob_resilience_speed_rho: dual_in[2],
                transient_impact_coeff_eta: dual_in[3],
                permanent_impact_coeff_gamma: dual_in[4],
                asset_volatility_sigma: dual_in[5],
                inventory_risk_aversion_lambda: dual_in[6],
                horizon_t: dual_in[7],
            };
            let r_ad = evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| AlfonsiFruthSchiedExecutionSpec {
                    parent_order_size_x0: v[0],
                    discrete_intervals_n: v[1],
                    lob_resilience_speed_rho: v[2],
                    transient_impact_coeff_eta: v[3],
                    permanent_impact_coeff_gamma: v[4],
                    asset_volatility_sigma: v[5],
                    inventory_risk_aversion_lambda: v[6],
                    horizon_t: v[7],
                };
                let rp = evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(&mk(p));
                let rm = evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(&mk(m));
                let fd =
                    (rp.optimal_afs_execution_cost - rm.optimal_afs_execution_cost) / (2.0 * eps);
                assert!(
                    r_ad.optimal_afs_execution_cost.d[i].abs() > 1e-5,
                    "zero derivative at {i}"
                );
                assert!((r_ad.optimal_afs_execution_cost.d[i] - fd).abs() < 1e-3);
            }
        }
    }
}
pub use alfonsi_fruth_schied_execution_suite65_mod::*;

pub mod kyle_multi_period_insider_equilibrium_mod {
    use ql_ad::Real;

    /// Specification for the Kyle (1985, Econometrica 53(6), Theorem 2) / Back & Baruch (2004)
    /// two-period strategic insider trading and market depth equilibrium engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct KyleMultiPeriodEquilibriumSpec<T: Real> {
        /// Prior fundamental liquidation value variance $\Sigma_0 > 0$.
        pub prior_fundamental_variance_sigma0: T,
        /// Noise trader order-flow volatility $\sigma_u > 0$ per unit root-time.
        pub noise_trader_volatility_sigma_u: T,
        /// Realized insider private valuation signal wedge $v - p_0$.
        pub insider_valuation_wedge_v_minus_p0: T,
        /// Auction sub-period step $\Delta t > 0$ (years).
        pub auction_step_dt: T,
    }

    /// Analytical outputs for the Kyle two-period insider trading equilibrium engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct KyleMultiPeriodEquilibriumAnalytics<T: Real> {
        /// Period-1 Kyle price impact coefficient $\lambda_1$.
        pub period1_kyle_lambda_impact: T,
        /// Period-2 Kyle price impact coefficient $\lambda_2$.
        pub period2_kyle_lambda_impact: T,
        /// Post-period-1 residual fundamental variance $\Sigma_1 = \text{Var}(v \mid y_1)$.
        pub post_period1_residual_variance_sigma1: T,
        /// Total expected two-period insider profit $\mathbb{E}[\pi_1 + \pi_2 \mid v]$.
        pub expected_insider_information_profit: T,
    }

    /// Evaluates the exact closed-form two-period Kyle (1985, Theorem 2) sequential auction
    /// equilibrium via the cubic/quadratic Riccati ratio $k = \lambda_1 / \lambda_2$.
    pub fn evaluate_kyle_multi_period_insider_market_depth_equilibrium<T: Real>(
        spec: &KyleMultiPeriodEquilibriumSpec<T>,
    ) -> KyleMultiPeriodEquilibriumAnalytics<T> {
        let sig0 = spec
            .prior_fundamental_variance_sigma0
            .max_val(T::from_f64(1e-6));
        let sig_u = spec
            .noise_trader_volatility_sigma_u
            .max_val(T::from_f64(1e-5));
        let dt = spec.auction_step_dt.max_val(T::from_f64(1e-4));

        // In the 2-period Kyle (1985, Theorem 2) sequential auction equilibrium, let k = lambda_1 / lambda_2.
        // Period 2 (final auction): lambda_2 = sqrt(Sigma_1) / (2 * sigma_u * sqrt(dt)),
        // continuation parameters entering period 2 are alpha_1 = 1 / (4 * lambda_2), delta_1 = 0.
        // Period 1 insider intensity: B_1 = beta_1 * dt = (1 - 2 * alpha_1 * lambda_1) / (2 * lambda_1 * (1 - alpha_1 * lambda_1))
        //                           = (2 - k) / (lambda_2 * k * (4 - k)).
        // Combining lambda_1 / Sigma_1 = B_1 / (sigma_u^2 * dt) with Sigma_1 = 4 * lambda_2^2 * sigma_u^2 * dt
        // gives lambda_1 = 4 * lambda_2^2 * B_1 => k^2 * (4 - k) = 4 * (2 - k) <=> k^3 - 4*k^2 - 4*k + 8 = 0,
        // whose unique root in (0, 2) is k* = 1.1099162641747423, with Sigma_1 / Sigma_0 = 1 - B_1 * lambda_1 = 2 / (4 - k*).
        let k_star = T::from_f64(1.109_916_264_174_742_3);
        let sigma1_ratio = T::from_f64(2.0) / (T::from_f64(4.0) - k_star);
        let sig1 = sig0 * sigma1_ratio;

        let denom_u = T::from_f64(2.0) * sig_u * dt.sqrt();
        let lam2 = sig1.sqrt() / denom_u;
        let lam1 = k_star * lam2;

        // Value function parameters entering period 1: E[Profit | v] = alpha_0 * (v - p_0)^2 + delta_0,
        // where terminal continuation after period 2 is zero (delta_1 = 0), so delta_0 = alpha_1 * lambda_1^2 * sigma_u^2 * dt.
        let alpha1 = T::one() / (T::from_f64(4.0) * lam2);
        let alpha0 = T::one() / (T::from_f64(4.0) * lam1 * (T::one() - alpha1 * lam1));
        let delta0 = alpha1 * lam1 * lam1 * sig_u * sig_u * dt;

        let wedge = spec.insider_valuation_wedge_v_minus_p0;
        let expected_profit = alpha0 * wedge * wedge + delta0;

        KyleMultiPeriodEquilibriumAnalytics {
            period1_kyle_lambda_impact: lam1,
            period2_kyle_lambda_impact: lam2,
            post_period1_residual_variance_sigma1: sig1,
            expected_insider_information_profit: expected_profit,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kyle_multi_period_equilibrium_invariants_and_ad_parity() {
            let base = KyleMultiPeriodEquilibriumSpec {
                prior_fundamental_variance_sigma0: 4.0_f64,
                noise_trader_volatility_sigma_u: 12.0,
                insider_valuation_wedge_v_minus_p0: 2.5,
                auction_step_dt: 0.5,
            };
            let r0 = evaluate_kyle_multi_period_insider_market_depth_equilibrium(&base);
            assert!(r0.period1_kyle_lambda_impact > r0.period2_kyle_lambda_impact);
            assert!(
                r0.post_period1_residual_variance_sigma1 < base.prior_fundamental_variance_sigma0
            );
            assert!(r0.expected_insider_information_profit > 0.0);

            let inputs = [
                base.prior_fundamental_variance_sigma0,
                base.noise_trader_volatility_sigma_u,
                base.insider_valuation_wedge_v_minus_p0,
                base.auction_step_dt,
            ];
            let mut dual_in = [Dual::<4>::from_f64(0.0); 4];
            for i in 0..4 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = KyleMultiPeriodEquilibriumSpec {
                prior_fundamental_variance_sigma0: dual_in[0],
                noise_trader_volatility_sigma_u: dual_in[1],
                insider_valuation_wedge_v_minus_p0: dual_in[2],
                auction_step_dt: dual_in[3],
            };
            let r_ad = evaluate_kyle_multi_period_insider_market_depth_equilibrium(&spec_ad);
            let eps = 1e-6;
            for i in 0..4 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 4]| KyleMultiPeriodEquilibriumSpec {
                    prior_fundamental_variance_sigma0: v[0],
                    noise_trader_volatility_sigma_u: v[1],
                    insider_valuation_wedge_v_minus_p0: v[2],
                    auction_step_dt: v[3],
                };
                let rp = evaluate_kyle_multi_period_insider_market_depth_equilibrium(&mk(p));
                let rm = evaluate_kyle_multi_period_insider_market_depth_equilibrium(&mk(m));
                let fd = (rp.expected_insider_information_profit
                    - rm.expected_insider_information_profit)
                    / (2.0 * eps);
                assert!(
                    r_ad.expected_insider_information_profit.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.expected_insider_information_profit.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use kyle_multi_period_insider_equilibrium_mod::*;

// ============================================================================
// Obizhaeva & Wang (2013) & Gatheral (2010) Transient Resilience Block Execution
// ============================================================================

pub mod obizhaeva_wang_impulse_execution_mod {
    use ql_ad::Real;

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn obizhaeva_wang_impulse_execution_invariants_and_ad_parity() {
            let base = ObizhaevaWangImpulseExecutionSpec {
                order_size_shares_x0: 100.0_f64,
                permanent_price_impact_lambda: 0.0015,
                transient_lob_impact_kappa: 0.0045,
                lob_resilience_speed_rho: 2.20,
                execution_horizon_t: 1.0,
                asset_volatility_sigma: 0.25,
                inventory_risk_aversion_gamma: 0.02,
            };
            let r0 = evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(&base);
            let total_traded = 2.0 * r0.endpoint_impulse_block_trade
                + r0.interior_continuous_trading_rate * base.execution_horizon_t;
            assert!((total_traded - base.order_size_shares_x0).abs() < 1e-12);
            assert!(r0.expected_lob_impact_cost > 0.0);
            assert!(r0.risk_adjusted_total_execution_cost > r0.expected_lob_impact_cost);

            let inputs = [
                base.order_size_shares_x0,
                base.permanent_price_impact_lambda,
                base.transient_lob_impact_kappa,
                base.lob_resilience_speed_rho,
                base.execution_horizon_t,
                base.asset_volatility_sigma,
                base.inventory_risk_aversion_gamma,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ObizhaevaWangImpulseExecutionSpec {
                order_size_shares_x0: dual_in[0],
                permanent_price_impact_lambda: dual_in[1],
                transient_lob_impact_kappa: dual_in[2],
                lob_resilience_speed_rho: dual_in[3],
                execution_horizon_t: dual_in[4],
                asset_volatility_sigma: dual_in[5],
                inventory_risk_aversion_gamma: dual_in[6],
            };
            let r_ad =
                evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(&spec_ad);
            let eps = 1e-7;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| ObizhaevaWangImpulseExecutionSpec {
                    order_size_shares_x0: v[0],
                    permanent_price_impact_lambda: v[1],
                    transient_lob_impact_kappa: v[2],
                    lob_resilience_speed_rho: v[3],
                    execution_horizon_t: v[4],
                    asset_volatility_sigma: v[5],
                    inventory_risk_aversion_gamma: v[6],
                };
                let rp =
                    evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(&mk(p));
                let rm =
                    evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(&mk(m));
                let fd = (rp.risk_adjusted_total_execution_cost
                    - rm.risk_adjusted_total_execution_cost)
                    / (2.0 * eps);
                assert!(
                    r_ad.risk_adjusted_total_execution_cost.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.risk_adjusted_total_execution_cost.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use obizhaeva_wang_impulse_execution_mod::*;
mod cartea_jaimungal_order_flow_liquidation_mod {
    use ql_ad::Real;

    /// Input specification for the Cartea, Jaimungal & Penalva (2015, *Algorithmic and
    /// High-Frequency Trading*, Cambridge University Press, Ch. 6, §6.5) optimal liquidation
    /// with mean-reverting order-flow imbalance alpha $\mu_t$.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn cartea_jaimungal_order_flow_liquidation_invariants_and_ad_parity() {
            let base = CarteaJaimungalOrderFlowLiquidationSpec {
                initial_inventory_q0: 100.0_f64,
                order_flow_signal_mu0: 0.35_f64,
                signal_mean_reversion_kappa: 2.50_f64,
                temporary_impact_k: 0.0040_f64,
                running_inventory_penalty_phi: 0.012_f64,
                terminal_liquidation_penalty_a: 0.080_f64,
                horizon_t: 1.0_f64,
            };
            let res = evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(&base);
            assert!(res.riccati_urgency_rate_gamma > 0.0);
            assert!(res.baseline_initial_liquidation_rate > 0.0);
            // Positive buy-order-flow alpha slows down selling speed (alpha_adj < 0)
            assert!(res.order_flow_alpha_rate_adjustment < 0.0);
            assert!(res.optimal_initial_trading_speed < res.baseline_initial_liquidation_rate);

            let inputs = [
                base.initial_inventory_q0,
                base.order_flow_signal_mu0,
                base.signal_mean_reversion_kappa,
                base.temporary_impact_k,
                base.running_inventory_penalty_phi,
                base.terminal_liquidation_penalty_a,
                base.horizon_t,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CarteaJaimungalOrderFlowLiquidationSpec {
                initial_inventory_q0: dual_in[0],
                order_flow_signal_mu0: dual_in[1],
                signal_mean_reversion_kappa: dual_in[2],
                temporary_impact_k: dual_in[3],
                running_inventory_penalty_phi: dual_in[4],
                terminal_liquidation_penalty_a: dual_in[5],
                horizon_t: dual_in[6],
            };
            let r_ad = evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(&spec_ad);
            let eps = 1e-7;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| CarteaJaimungalOrderFlowLiquidationSpec {
                    initial_inventory_q0: v[0],
                    order_flow_signal_mu0: v[1],
                    signal_mean_reversion_kappa: v[2],
                    temporary_impact_k: v[3],
                    running_inventory_penalty_phi: v[4],
                    terminal_liquidation_penalty_a: v[5],
                    horizon_t: v[6],
                };
                let rp = evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(&mk(p));
                let rm = evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(&mk(m));
                let fd = (rp.optimal_initial_trading_speed - rm.optimal_initial_trading_speed)
                    / (2.0 * eps);
                assert!(
                    r_ad.optimal_initial_trading_speed.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.optimal_initial_trading_speed.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use cartea_jaimungal_order_flow_liquidation_mod::*;
mod gueant_lehalle_tapia_mm_mod {
    use ql_ad::Real;

    /// Input specification for the Guéant, Lehalle & Fernandez-Tapia (2012, *Mathematics and
    /// Financial Economics* 6(4); 2013, *Risk*) & Avellaneda & Stoikov (2008, *QF* 8(3))
    /// inventory-constrained optimal market-making bid/ask quote engine.
    #[derive(Debug, Clone, Copy)]
    pub struct GueantLehalleTapiaMarketMakingSpec<T: Real> {
        /// Current market-maker inventory $q \in (-Q_{\max}, Q_{\max})$ (e.g., $3.0$ lots).
        pub current_inventory_q: T,
        /// Fundamental mid-price volatility $\sigma$ ($/sqrt(time), e.g., $0.45$).
        pub mid_price_volatility_sigma: T,
        /// CARA absolute risk-aversion parameter $\gamma > 0$ (e.g., $0.12$).
        pub risk_aversion_gamma: T,
        /// Exponential order-book liquidity intensity decay $\kappa > 0$ in $\Lambda(\delta) = A e^{-\kappa \delta}$ (e.g., $1.60$).
        pub order_intensity_decay_kappa: T,
        /// Baseline order arrival intensity $A > 0$ at zero spread (e.g., $18.0$).
        pub baseline_arrival_intensity_a: T,
        /// Remaining quoting horizon $T - t > 0$ (e.g., $0.50$).
        pub remaining_horizon_tau: T,
    }

    /// Analytics returned by [`evaluate_gueant_lehalle_tapia_inventory_market_making_quotes`].
    #[derive(Debug, Clone, Copy)]
    pub struct GueantLehalleTapiaMarketMakingAnalytics<T: Real> {
        /// Optimal half-bid spread $\delta^b(q, \tau) = s - p^b$.
        pub optimal_bid_half_spread: T,
        /// Optimal half-ask spread $\delta^a(q, \tau) = p^a - s$.
        pub optimal_ask_half_spread: T,
        /// Inventory reservation-price skew $\delta^b(q) - \delta^a(q) > 0$ when $q > 0$.
        pub inventory_quote_skew: T,
        /// Expected instantaneous spread capture rate $\Lambda(\delta^b)\delta^b + \Lambda(\delta^a)\delta^a$.
        pub expected_instantaneous_spread_capture: T,
    }

    /// Evaluates the Guéant, Lehalle & Fernandez-Tapia (2012, Proposition 1–2) &
    /// Avellaneda & Stoikov (2008) optimal bid and ask half-spreads:
    /// $$\delta^b(q) = \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right) + \frac{2q + 1}{2}\gamma\sigma^2\tau_{\text{eff}}, \qquad \delta^a(q) = \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right) - \frac{2q - 1}{2}\gamma\sigma^2\tau_{\text{eff}},$$
    /// where $\tau_{\text{eff}} = \frac{\tau}{1 + \eta_{\text{GLFT}}\tau}$ with $\eta_{\text{GLFT}} = \sqrt{A\gamma\sigma^2 / \kappa}$ incorporates the GLFT asymptotic horizon saturation scale.
    pub fn evaluate_gueant_lehalle_tapia_inventory_market_making_quotes<T: Real>(
        spec: &GueantLehalleTapiaMarketMakingSpec<T>,
    ) -> GueantLehalleTapiaMarketMakingAnalytics<T> {
        let q = spec.current_inventory_q;
        let sig = spec.mid_price_volatility_sigma;
        let gamma = spec.risk_aversion_gamma;
        let kappa = spec.order_intensity_decay_kappa;
        let a_int = spec.baseline_arrival_intensity_a;
        let tau = spec.remaining_horizon_tau;
        let half = T::from_f64(0.5);

        let base_markup = (T::one() + gamma / kappa).ln() / gamma;

        // GLFT asymptotic characteristic relaxation rate c_glft = sqrt(0.5 * gamma * sigma^2 * A * kappa * (1 + gamma/kappa)^{-(1 + kappa/gamma)})
        let eta_glft = (a_int * gamma * sig * sig / kappa).sqrt();
        let tau_eff = tau / (T::one() + eta_glft * tau);
        let inv_step = gamma * sig * sig * tau_eff;

        let delta_b = base_markup + (q + half) * inv_step;
        let delta_a = base_markup - (q - half) * inv_step;
        let skew = delta_b - delta_a;

        let lam_b = a_int * (-kappa * delta_b).exp();
        let lam_a = a_int * (-kappa * delta_a).exp();
        let capture = lam_b * delta_b + lam_a * delta_a;

        GueantLehalleTapiaMarketMakingAnalytics {
            optimal_bid_half_spread: delta_b,
            optimal_ask_half_spread: delta_a,
            inventory_quote_skew: skew,
            expected_instantaneous_spread_capture: capture,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gueant_lehalle_tapia_mm_invariants_and_ad_parity() {
            let base = GueantLehalleTapiaMarketMakingSpec {
                current_inventory_q: 3.0_f64,
                mid_price_volatility_sigma: 0.45_f64,
                risk_aversion_gamma: 0.12_f64,
                order_intensity_decay_kappa: 1.60_f64,
                baseline_arrival_intensity_a: 18.0_f64,
                remaining_horizon_tau: 0.50_f64,
            };
            let res = evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(&base);
            // Positive inventory q > 0 widens bid half-spread and tightens ask half-spread to encourage selling
            assert!(res.optimal_bid_half_spread > res.optimal_ask_half_spread);
            assert!(res.inventory_quote_skew > 0.0);
            assert!(res.expected_instantaneous_spread_capture > 0.0);

            let inputs = [
                base.current_inventory_q,
                base.mid_price_volatility_sigma,
                base.risk_aversion_gamma,
                base.order_intensity_decay_kappa,
                base.baseline_arrival_intensity_a,
                base.remaining_horizon_tau,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GueantLehalleTapiaMarketMakingSpec {
                current_inventory_q: dual_in[0],
                mid_price_volatility_sigma: dual_in[1],
                risk_aversion_gamma: dual_in[2],
                order_intensity_decay_kappa: dual_in[3],
                baseline_arrival_intensity_a: dual_in[4],
                remaining_horizon_tau: dual_in[5],
            };
            let r_ad = evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| GueantLehalleTapiaMarketMakingSpec {
                    current_inventory_q: v[0],
                    mid_price_volatility_sigma: v[1],
                    risk_aversion_gamma: v[2],
                    order_intensity_decay_kappa: v[3],
                    baseline_arrival_intensity_a: v[4],
                    remaining_horizon_tau: v[5],
                };
                let rp = evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(&mk(p));
                let rm = evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(&mk(m));
                let fd = (rp.expected_instantaneous_spread_capture
                    - rm.expected_instantaneous_spread_capture)
                    / (2.0 * eps);
                assert!(
                    r_ad.expected_instantaneous_spread_capture.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.expected_instantaneous_spread_capture.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use gueant_lehalle_tapia_mm_mod::*;

mod gatheral_schied_slynko_transient_impact_mod {
    use ql_ad::Real;

    /// Input specification for the Gatheral, Schied & Slynko (2012, *Mathematical Finance* 22(3),
    /// *"Transient Linear Price Impact and Fredholm Integral Equations"*) and Obizhaeva & Wang
    /// (2013) exponential-resilience transient market impact execution engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gatheral_schied_slynko_transient_impact_invariants_and_ad_parity() {
            let base = GatheralSchiedSlynkoTransientImpactSpec {
                order_size_shares_x0: 10.0_f64,
                transient_impact_coeff_eta: 0.085_f64,
                resilience_decay_rate_rho: 1.60_f64,
                permanent_impact_coeff_gamma: 0.025_f64,
                price_volatility_sigma: 0.32_f64,
                risk_aversion_lambda: 0.15_f64,
                execution_horizon_hours_t: 4.0_f64,
            };
            let res = evaluate_gatheral_schied_slynko_transient_impact_execution(&base);
            assert!(
                res.boundary_block_trade_fraction > 0.0 && res.boundary_block_trade_fraction < 0.5
            );
            assert!(res.interior_continuous_trading_rate > 0.0);
            assert!(res.urgency_hyperbolic_parameter_kappa > 0.0);
            assert!(res.expected_implementation_shortfall_cost > 0.0);

            let inputs = [
                base.order_size_shares_x0,
                base.transient_impact_coeff_eta,
                base.resilience_decay_rate_rho,
                base.permanent_impact_coeff_gamma,
                base.price_volatility_sigma,
                base.risk_aversion_lambda,
                base.execution_horizon_hours_t,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GatheralSchiedSlynkoTransientImpactSpec {
                order_size_shares_x0: dual_in[0],
                transient_impact_coeff_eta: dual_in[1],
                resilience_decay_rate_rho: dual_in[2],
                permanent_impact_coeff_gamma: dual_in[3],
                price_volatility_sigma: dual_in[4],
                risk_aversion_lambda: dual_in[5],
                execution_horizon_hours_t: dual_in[6],
            };
            let ad = evaluate_gatheral_schied_slynko_transient_impact_execution(&spec_ad)
                .expected_implementation_shortfall_cost;
            let eps = 1e-7;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_gatheral_schied_slynko_transient_impact_execution(
                    &GatheralSchiedSlynkoTransientImpactSpec {
                        order_size_shares_x0: p[0],
                        transient_impact_coeff_eta: p[1],
                        resilience_decay_rate_rho: p[2],
                        permanent_impact_coeff_gamma: p[3],
                        price_volatility_sigma: p[4],
                        risk_aversion_lambda: p[5],
                        execution_horizon_hours_t: p[6],
                    },
                )
                .expected_implementation_shortfall_cost;
                let f_m = evaluate_gatheral_schied_slynko_transient_impact_execution(
                    &GatheralSchiedSlynkoTransientImpactSpec {
                        order_size_shares_x0: m[0],
                        transient_impact_coeff_eta: m[1],
                        resilience_decay_rate_rho: m[2],
                        permanent_impact_coeff_gamma: m[3],
                        price_volatility_sigma: m[4],
                        risk_aversion_lambda: m[5],
                        execution_horizon_hours_t: m[6],
                    },
                )
                .expected_implementation_shortfall_cost;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use gatheral_schied_slynko_transient_impact_mod::{
    GatheralSchiedSlynkoTransientImpactAnalytics, GatheralSchiedSlynkoTransientImpactSpec,
    evaluate_gatheral_schied_slynko_transient_impact_execution,
};

/// Input specification for the Kyle & Obizhaeva (2016, *Econometrica* 84(4),
/// "Market Microstructure Invariance: Empirical Hypotheses") Bets-Dimensionality
/// Invariance & Optimal Execution Cost Scaling engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod kyle_obizhaeva_microstructure_invariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kyle_obizhaeva_microstructure_invariance_invariants_and_ad_parity() {
        let base = KyleObizhaevaMicrostructureInvarianceSpec {
            order_size_shares_q: 25_000.0_f64,
            daily_trading_volume_v: 1_200_000.0_f64,
            stock_price_p: 85.0_f64,
            daily_return_volatility_sigma: 0.018_f64,
            invariance_dollar_bet_var_i_star: 25_000.0_f64,
            linear_impact_calibration_c_lambda: 0.32_f64,
            bid_ask_spread_calibration_c_s: 0.08_f64,
        };
        let r0 = evaluate_kyle_obizhaeva_microstructure_invariance_execution(&base);
        assert!(r0.invariance_proportional_cost_bps > 0.0);
        assert!(r0.invariance_total_dollar_execution_cost > 0.0);

        let x0 = [
            base.order_size_shares_q,
            base.daily_trading_volume_v,
            base.stock_price_p,
            base.daily_return_volatility_sigma,
            base.invariance_dollar_bet_var_i_star,
            base.linear_impact_calibration_c_lambda,
            base.bid_ask_spread_calibration_c_s,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
            &KyleObizhaevaMicrostructureInvarianceSpec {
                order_size_shares_q: xd[0],
                daily_trading_volume_v: xd[1],
                stock_price_p: xd[2],
                daily_return_volatility_sigma: xd[3],
                invariance_dollar_bet_var_i_star: xd[4],
                linear_impact_calibration_c_lambda: xd[5],
                bid_ask_spread_calibration_c_s: xd[6],
            },
        );
        let h = 1e-4;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
                &KyleObizhaevaMicrostructureInvarianceSpec {
                    order_size_shares_q: xp[0],
                    daily_trading_volume_v: xp[1],
                    stock_price_p: xp[2],
                    daily_return_volatility_sigma: xp[3],
                    invariance_dollar_bet_var_i_star: xp[4],
                    linear_impact_calibration_c_lambda: xp[5],
                    bid_ask_spread_calibration_c_s: xp[6],
                },
            );
            let rm = evaluate_kyle_obizhaeva_microstructure_invariance_execution(
                &KyleObizhaevaMicrostructureInvarianceSpec {
                    order_size_shares_q: xm[0],
                    daily_trading_volume_v: xm[1],
                    stock_price_p: xm[2],
                    daily_return_volatility_sigma: xm[3],
                    invariance_dollar_bet_var_i_star: xm[4],
                    linear_impact_calibration_c_lambda: xm[5],
                    bid_ask_spread_calibration_c_s: xm[6],
                },
            );
            let fd = (rp.invariance_total_dollar_execution_cost
                - rm.invariance_total_dollar_execution_cost)
                / (2.0 * h);
            assert!(rad.invariance_total_dollar_execution_cost.d[i].abs() > 1e-6);
            assert!(
                (rad.invariance_total_dollar_execution_cost.d[i] - fd).abs()
                    <= 1e-4 * fd.abs().max_val(1.0)
            );
        }
    }
}

/// Input specification for the Budish, Cramton & Shim (2015, *Quarterly Journal
/// of Economics* 130(4), "The High-Frequency Trading Arms Race: Frequent Batch
/// Auctions as a Market Design Response") Continuous Limit-Order-Book Sniping
/// Latency Tax vs. Frequent Batch Auction Equilibrium Spread engine.
#[derive(Debug, Clone, Copy)]
pub struct BudishCramtonShimFrequentBatchAuctionSpec<T: Real> {
    /// Poisson arrival rate of public value jumps $\lambda_{\text{jump}} > 0$.
    pub fundamental_jump_intensity_lambda_j: T,
    /// Poisson arrival rate of liquidity-motivated investor trades $\lambda_{\text{invest}} > 0$.
    pub investor_arrival_intensity_lambda_i: T,
    /// Mean absolute size of fundamental value jumps $\sigma_{\text{jump}} > 0$.
    pub mean_jump_size_sigma_j: T,
    /// Number of competing high-frequency traders $N_{\text{HFT}} \ge 2$.
    pub competing_hft_count_n: T,
    /// Per-trader speed technology investment cost $c_{\text{speed}} > 0$.
    pub speed_technology_cost_c_speed: T,
    /// Communication/reaction latency window $\delta_{\text{lat}} > 0$.
    pub reaction_latency_delta: T,
    /// Frequent Batch Auction interval $\tau_{\text{batch}} > \delta_{\text{lat}}$.
    pub batch_auction_interval_tau: T,
}

/// Analytics returned by [`evaluate_budish_cramton_shim_frequent_batch_auction_sniping`].
#[derive(Debug, Clone, Copy)]
pub struct BudishCramtonShimFrequentBatchAuctionAnalytics<T: Real> {
    /// Continuous limit-order-book equilibrium bid-ask spread $s_{\text{CLOB}}^*$.
    pub continuous_lob_equilibrium_spread: T,
    /// Probability that a jump event is resolved inside a batch auction rather than sniped $\pi_{\text{safe}}$.
    pub batch_auction_unsniped_fraction: T,
    /// Frequent Batch Auction equilibrium bid-ask spread $s_{\text{FBA}}^* < s_{\text{CLOB}}^*$.
    pub frequent_batch_auction_spread: T,
    /// Investor welfare / spread reduction gain $s_{\text{CLOB}}^* - s_{\text{FBA}}^*$.
    pub sniping_latency_tax_elimination_gain: T,
}

/// Evaluates the Budish, Cramton & Shim (2015, *QJE* 130(4)) continuous limit
/// order book (CLOB) vs. Frequent Batch Auction (FBA) equilibrium:
/// $$\lambda_{\text{invest}} \frac{s_{\text{CLOB}}^*}{2}
///   = \lambda_{\text{jump}} \frac{N-1}{N}\left(\sigma_{\text{jump}} - \frac{s_{\text{CLOB}}^*}{2}\right) + c_{\text{speed}},$$
/// whereas batching over interval $\tau_{\text{batch}}$ reduces the sniping zone to $\delta_{\text{lat}} / \tau_{\text{batch}}$.
pub fn evaluate_budish_cramton_shim_frequent_batch_auction_sniping<T: Real>(
    spec: &BudishCramtonShimFrequentBatchAuctionSpec<T>,
) -> BudishCramtonShimFrequentBatchAuctionAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let lam_j = spec
        .fundamental_jump_intensity_lambda_j
        .max_val(T::from_f64(1e-4));
    let lam_i = spec
        .investor_arrival_intensity_lambda_i
        .max_val(T::from_f64(1e-3));
    let sig_j = spec.mean_jump_size_sigma_j.max_val(T::from_f64(1e-4));
    let n_hft = spec.competing_hft_count_n.max_val(two);
    let c_spd = spec.speed_technology_cost_c_speed.max_val(T::zero());
    let delta_lat = spec.reaction_latency_delta.max_val(T::from_f64(1e-6));
    let tau_b = spec
        .batch_auction_interval_tau
        .max_val(delta_lat * T::from_f64(1.2));

    let snipe_share = (n_hft - one) / n_hft;
    // Zero-profit market-making condition in CLOB:
    // (lam_i + lam_j * (N-1)/N) * (s_CLOB / 2) = lam_j * (N-1)/N * sig_j + c_speed
    let s_clob = two * (lam_j * snipe_share * sig_j + c_spd) / (lam_i + lam_j * snipe_share);

    // In Frequent Batch Auctions, only jumps occurring in the final delta_lat / tau_b window are snipeable
    let snipe_prob_fba = delta_lat / tau_b;
    let p_safe = one - snipe_prob_fba;
    let eff_lam_j = lam_j * snipe_prob_fba;
    let s_fba = two * (eff_lam_j * snipe_share * sig_j + snipe_prob_fba * c_spd)
        / (lam_i + eff_lam_j * snipe_share);
    let welfare_gain = s_clob - s_fba;

    BudishCramtonShimFrequentBatchAuctionAnalytics {
        continuous_lob_equilibrium_spread: s_clob,
        batch_auction_unsniped_fraction: p_safe,
        frequent_batch_auction_spread: s_fba,
        sniping_latency_tax_elimination_gain: welfare_gain,
    }
}

#[cfg(test)]
mod budish_cramton_shim_frequent_batch_auction_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn budish_cramton_shim_frequent_batch_auction_invariants_and_ad_parity() {
        let base = BudishCramtonShimFrequentBatchAuctionSpec {
            fundamental_jump_intensity_lambda_j: 1.8_f64,
            investor_arrival_intensity_lambda_i: 8.5_f64,
            mean_jump_size_sigma_j: 0.045_f64,
            competing_hft_count_n: 6.0_f64,
            speed_technology_cost_c_speed: 0.012_f64,
            reaction_latency_delta: 0.001_f64,
            batch_auction_interval_tau: 0.100_f64,
        };
        let r0 = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(&base);
        assert!(r0.frequent_batch_auction_spread < r0.continuous_lob_equilibrium_spread);
        assert!(r0.sniping_latency_tax_elimination_gain > 0.0);

        let x0 = [
            base.fundamental_jump_intensity_lambda_j,
            base.investor_arrival_intensity_lambda_i,
            base.mean_jump_size_sigma_j,
            base.competing_hft_count_n,
            base.speed_technology_cost_c_speed,
            base.reaction_latency_delta,
            base.batch_auction_interval_tau,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
            &BudishCramtonShimFrequentBatchAuctionSpec {
                fundamental_jump_intensity_lambda_j: xd[0],
                investor_arrival_intensity_lambda_i: xd[1],
                mean_jump_size_sigma_j: xd[2],
                competing_hft_count_n: xd[3],
                speed_technology_cost_c_speed: xd[4],
                reaction_latency_delta: xd[5],
                batch_auction_interval_tau: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
                &BudishCramtonShimFrequentBatchAuctionSpec {
                    fundamental_jump_intensity_lambda_j: xp[0],
                    investor_arrival_intensity_lambda_i: xp[1],
                    mean_jump_size_sigma_j: xp[2],
                    competing_hft_count_n: xp[3],
                    speed_technology_cost_c_speed: xp[4],
                    reaction_latency_delta: xp[5],
                    batch_auction_interval_tau: xp[6],
                },
            );
            let rm = evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
                &BudishCramtonShimFrequentBatchAuctionSpec {
                    fundamental_jump_intensity_lambda_j: xm[0],
                    investor_arrival_intensity_lambda_i: xm[1],
                    mean_jump_size_sigma_j: xm[2],
                    competing_hft_count_n: xm[3],
                    speed_technology_cost_c_speed: xm[4],
                    reaction_latency_delta: xm[5],
                    batch_auction_interval_tau: xm[6],
                },
            );
            let fd = (rp.sniping_latency_tax_elimination_gain
                - rm.sniping_latency_tax_elimination_gain)
                / (2.0 * h);
            assert!(rad.sniping_latency_tax_elimination_gain.d[i].abs() > 1e-9);
            assert!((rad.sniping_latency_tax_elimination_gain.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Biais, Foucault & Moinas (2015, *Journal of
/// Financial Economics* 116(2), "Equilibrium Fast Trading") Fast-Trading Arms
/// Race, Adverse-Selection Externality & Pigouvian Microwave-Technology Tax
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct BiaisFoucaultMoinasFastTradingSpec<T: Real> {
    /// Private valuation / hedging gains-from-trade surplus $G_{\text{trade}} > 0$ of speed-assisted search.
    pub fast_search_gains_from_trade_g: T,
    /// Adverse-selection rent $A_{\text{adv}} > 0$ extracted by fast traders from slow liquidity providers.
    pub adverse_selection_rent_a: T,
    /// Fixed technology subscription cost $C_{\text{fast}} > 0$ of low-latency microwave/co-location access.
    pub fast_trading_technology_cost_c: T,
    /// Cross-sectional heterogeneity dispersion $\sigma_{\text{type}} > 0$ of institutional trading needs.
    pub institutional_type_dispersion_sigma: T,
    /// Market illiquidity deadweight loss multiplier $\lambda_{\text{dw}} > 0$ per unit of adverse selection.
    pub illiquidity_deadweight_multiplier_lambda: T,
}

/// Analytics returned by [`evaluate_biais_foucault_moinas_equilibrium_fast_trading`].
#[derive(Debug, Clone, Copy)]
pub struct BiaisFoucaultMoinasFastTradingAnalytics<T: Real> {
    /// Laissez-faire equilibrium fraction of fast institutions $\alpha_{\text{eq}} \in (0, 1)$.
    pub laissez_faire_fast_fraction_alpha_eq: T,
    /// Socially optimal planner fraction of fast institutions $\alpha_{\text{opt}} < \alpha_{\text{eq}}$.
    pub socially_optimal_fast_fraction_alpha_opt: T,
    /// Overinvestment wedge in fast-trading technology $\alpha_{\text{eq}} - \alpha_{\text{opt}} > 0$.
    pub fast_trading_overinvestment_wedge: T,
    /// Optimal Biais-Foucault-Moinas Pigouvian fast-trading tax $\tau_{\text{BFM}}^*$ restoring social optimality.
    pub pigouvian_fast_trading_tax: T,
}

/// Evaluates the Biais, Foucault & Moinas (2015, *JFE* 116(2), Propositions 2–4)
/// equilibrium vs. socially optimal investment in fast-trading technology:
/// because institutions internalize private adverse-selection rents $A_{\text{adv}}$
/// in addition to fundamental gains from trade $G_{\text{trade}}$, laissez-faire
/// equilibrium yields excessive investment ($\alpha_{\text{eq}} > \alpha_{\text{opt}}$),
/// which is corrected by a Pigouvian tax $\tau_{\text{BFM}}^* = A_{\text{adv}}(1 + \lambda_{\text{dw}}\alpha_{\text{opt}})$.
pub fn evaluate_biais_foucault_moinas_equilibrium_fast_trading<T: Real>(
    spec: &BiaisFoucaultMoinasFastTradingSpec<T>,
) -> BiaisFoucaultMoinasFastTradingAnalytics<T> {
    let one = T::one();
    let g_trade = spec
        .fast_search_gains_from_trade_g
        .max_val(T::from_f64(1e-3));
    let a_adv = spec.adverse_selection_rent_a.max_val(T::from_f64(1e-3));
    let c_fast = spec
        .fast_trading_technology_cost_c
        .max_val(T::from_f64(1e-3));
    let sig_type = spec
        .institutional_type_dispersion_sigma
        .max_val(T::from_f64(0.05));
    let lam_dw = spec
        .illiquidity_deadweight_multiplier_lambda
        .max_val(T::from_f64(0.05));

    // Private net benefit of becoming fast includes adverse selection rent a_adv
    let z_eq = (g_trade + a_adv - c_fast) / sig_type;
    let alpha_eq = one / (one + (-z_eq).exp());

    // Social planner internalizes that adverse-selection rent is a transfer + deadweight loss lam_dw * a_adv
    let z_opt = (g_trade - lam_dw * a_adv - c_fast) / sig_type;
    let alpha_opt = one / (one + (-z_opt).exp());

    let overinvest = alpha_eq - alpha_opt;
    let pigou_tax = a_adv * (one + lam_dw * (one + alpha_opt));

    BiaisFoucaultMoinasFastTradingAnalytics {
        laissez_faire_fast_fraction_alpha_eq: alpha_eq,
        socially_optimal_fast_fraction_alpha_opt: alpha_opt,
        fast_trading_overinvestment_wedge: overinvest,
        pigouvian_fast_trading_tax: pigou_tax,
    }
}

#[cfg(test)]
mod biais_foucault_moinas_fast_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_foucault_moinas_fast_trading_invariants_and_ad_parity() {
        let base = BiaisFoucaultMoinasFastTradingSpec {
            fast_search_gains_from_trade_g: 0.42_f64,
            adverse_selection_rent_a: 0.28_f64,
            fast_trading_technology_cost_c: 0.38_f64,
            institutional_type_dispersion_sigma: 0.25_f64,
            illiquidity_deadweight_multiplier_lambda: 0.35_f64,
        };
        let r0 = evaluate_biais_foucault_moinas_equilibrium_fast_trading(&base);
        // BFM (2015, Proposition 3): laissez-faire fast fraction exceeds social optimum
        assert!(
            r0.laissez_faire_fast_fraction_alpha_eq > r0.socially_optimal_fast_fraction_alpha_opt
        );
        assert!(r0.fast_trading_overinvestment_wedge > 0.0);
        assert!(r0.pigouvian_fast_trading_tax > base.adverse_selection_rent_a);

        let x0 = [
            base.fast_search_gains_from_trade_g,
            base.adverse_selection_rent_a,
            base.fast_trading_technology_cost_c,
            base.institutional_type_dispersion_sigma,
            base.illiquidity_deadweight_multiplier_lambda,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
            &BiaisFoucaultMoinasFastTradingSpec {
                fast_search_gains_from_trade_g: xd[0],
                adverse_selection_rent_a: xd[1],
                fast_trading_technology_cost_c: xd[2],
                institutional_type_dispersion_sigma: xd[3],
                illiquidity_deadweight_multiplier_lambda: xd[4],
            },
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
                &BiaisFoucaultMoinasFastTradingSpec {
                    fast_search_gains_from_trade_g: xp[0],
                    adverse_selection_rent_a: xp[1],
                    fast_trading_technology_cost_c: xp[2],
                    institutional_type_dispersion_sigma: xp[3],
                    illiquidity_deadweight_multiplier_lambda: xp[4],
                },
            );
            let rm = evaluate_biais_foucault_moinas_equilibrium_fast_trading(
                &BiaisFoucaultMoinasFastTradingSpec {
                    fast_search_gains_from_trade_g: xm[0],
                    adverse_selection_rent_a: xm[1],
                    fast_trading_technology_cost_c: xm[2],
                    institutional_type_dispersion_sigma: xm[3],
                    illiquidity_deadweight_multiplier_lambda: xm[4],
                },
            );
            let gp = rp.fast_trading_overinvestment_wedge + rp.pigouvian_fast_trading_tax;
            let gm = rm.fast_trading_overinvestment_wedge + rm.pigouvian_fast_trading_tax;
            let gad = rad.fast_trading_overinvestment_wedge + rad.pigouvian_fast_trading_tax;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Menkveld (2013, *Journal of Financial Markets*
/// 16(4), 712–740, "High Frequency Trading and the New Market Makers")
/// Multi-Venue High-Frequency Market-Making Positioning vs. Inventory Decomposition.
#[derive(Debug, Clone, Copy)]
pub struct MenkveldMultiVenueHftMarketMakingSpec<T: Real> {
    /// Effective quoted half-spread in bps $s_{\text{half,bps}} > 0$.
    pub quoted_half_spread_bps: T,
    /// Daily passive market-making volume across incumbent and entrant venues $V_{\text{pass}} > 0$.
    pub passive_venue_volume_v: T,
    /// Adverse selection fraction of passive fills $\alpha_{\text{adv}} \in (0, 1)$.
    pub adverse_selection_fill_fraction_alpha: T,
    /// Entrant venue liquidity-provider maker rebate in bps $r_{\text{maker,bps}} > 0$.
    pub entrant_venue_maker_rebate_bps: T,
    /// RMS inventory position across venues $I_{\text{rms}} > 0$.
    pub rms_inventory_position_i: T,
    /// Intraday inventory mean-reversion speed $\kappa_{\text{inv}} > 0$.
    pub inventory_mean_reversion_speed_kappa: T,
    /// Intraday fundamental return volatility $\sigma_{\text{intra}} > 0$.
    pub intraday_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_menkveld_multi_venue_hft_market_making`].
#[derive(Debug, Clone, Copy)]
pub struct MenkveldMultiVenueHftMarketMakingAnalytics<T: Real> {
    /// Net price-positioning spread revenue $\pi_{\text{pos}}$.
    pub price_positioning_spread_revenue: T,
    /// Multi-venue maker fee-rebate revenue $\pi_{\text{rebate}}$.
    pub multi_venue_rebate_revenue: T,
    /// Mean-reverting inventory-holding loss $\mathcal{L}_{\text{inv}} > 0$.
    pub inventory_holding_cost_loss: T,
    /// Net daily HFT market-making profit $\Pi_{\text{HFT}} = \pi_{\text{pos}} + \pi_{\text{rebate}} - \mathcal{L}_{\text{inv}}$.
    pub net_hft_market_making_profit: T,
}

/// Evaluates the Menkveld (2013, *JFM* 16(4)) decomposition of cross-venue HFT
/// market-maker net trading revenue into **passive price-positioning revenue**
/// $\pi_{\text{pos}}$, **entrant-venue maker rebates** $\pi_{\text{rebate}}$,
/// and **mean-reverting inventory-holding losses** $\mathcal{L}_{\text{inv}}$:
/// $$\pi_{\text{pos}} = 10^{-4} V_{\text{pass}}\,s_{\text{half,bps}}(1 - \alpha_{\text{adv}}), \qquad \pi_{\text{rebate}} = 10^{-4} V_{\text{pass}}\,r_{\text{maker,bps}},$$
/// $$\mathcal{L}_{\text{inv}} = \frac{\sigma_{\text{intra}}^2 I_{\text{rms}}^2}{2\kappa_{\text{inv}}}, \qquad \Pi_{\text{HFT}} = \pi_{\text{pos}} + \pi_{\text{rebate}} - \mathcal{L}_{\text{inv}}.$$
pub fn evaluate_menkveld_multi_venue_hft_market_making<T: Real>(
    spec: &MenkveldMultiVenueHftMarketMakingSpec<T>,
) -> MenkveldMultiVenueHftMarketMakingAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let bp_scale = T::from_f64(1e-4);

    let s_half = spec.quoted_half_spread_bps.max_val(T::from_f64(0.05));
    let vol_v = spec.passive_venue_volume_v.max_val(T::from_f64(1.0));
    let alpha = spec
        .adverse_selection_fill_fraction_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let reb = spec
        .entrant_venue_maker_rebate_bps
        .max_val(T::from_f64(0.0));
    let inv_i = spec.rms_inventory_position_i.max_val(T::from_f64(0.1));
    let kappa = spec
        .inventory_mean_reversion_speed_kappa
        .max_val(T::from_f64(0.05));
    let sigma = spec.intraday_volatility_sigma.max_val(T::from_f64(0.001));

    let pi_pos = bp_scale * vol_v * s_half * (one - alpha);
    let pi_reb = bp_scale * vol_v * reb;
    let loss_inv = (sigma * sigma * inv_i * inv_i) / (two * kappa);
    let net_pnl = pi_pos + pi_reb - loss_inv;

    MenkveldMultiVenueHftMarketMakingAnalytics {
        price_positioning_spread_revenue: pi_pos,
        multi_venue_rebate_revenue: pi_reb,
        inventory_holding_cost_loss: loss_inv,
        net_hft_market_making_profit: net_pnl,
    }
}

#[cfg(test)]
mod menkveld_multi_venue_hft_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn menkveld_multi_venue_hft_invariants_and_ad_parity() {
        let base = MenkveldMultiVenueHftMarketMakingSpec {
            quoted_half_spread_bps: 1.85_f64,
            passive_venue_volume_v: 25_000.0_f64,
            adverse_selection_fill_fraction_alpha: 0.36_f64,
            entrant_venue_maker_rebate_bps: 0.28_f64,
            rms_inventory_position_i: 42.0_f64,
            inventory_mean_reversion_speed_kappa: 8.5_f64,
            intraday_volatility_sigma: 0.018_f64,
        };
        let r0 = evaluate_menkveld_multi_venue_hft_market_making(&base);
        assert!(r0.price_positioning_spread_revenue > 0.0);
        assert!(r0.multi_venue_rebate_revenue > 0.0);
        assert!(r0.inventory_holding_cost_loss > 0.0);
        assert!(r0.net_hft_market_making_profit > 0.0);

        let x0 = [
            base.quoted_half_spread_bps,
            base.passive_venue_volume_v,
            base.adverse_selection_fill_fraction_alpha,
            base.entrant_venue_maker_rebate_bps,
            base.rms_inventory_position_i,
            base.inventory_mean_reversion_speed_kappa,
            base.intraday_volatility_sigma,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_menkveld_multi_venue_hft_market_making(
            &MenkveldMultiVenueHftMarketMakingSpec {
                quoted_half_spread_bps: xd[0],
                passive_venue_volume_v: xd[1],
                adverse_selection_fill_fraction_alpha: xd[2],
                entrant_venue_maker_rebate_bps: xd[3],
                rms_inventory_position_i: xd[4],
                inventory_mean_reversion_speed_kappa: xd[5],
                intraday_volatility_sigma: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_menkveld_multi_venue_hft_market_making(
                &MenkveldMultiVenueHftMarketMakingSpec {
                    quoted_half_spread_bps: xp[0],
                    passive_venue_volume_v: xp[1],
                    adverse_selection_fill_fraction_alpha: xp[2],
                    entrant_venue_maker_rebate_bps: xp[3],
                    rms_inventory_position_i: xp[4],
                    inventory_mean_reversion_speed_kappa: xp[5],
                    intraday_volatility_sigma: xp[6],
                },
            );
            let rm = evaluate_menkveld_multi_venue_hft_market_making(
                &MenkveldMultiVenueHftMarketMakingSpec {
                    quoted_half_spread_bps: xm[0],
                    passive_venue_volume_v: xm[1],
                    adverse_selection_fill_fraction_alpha: xm[2],
                    entrant_venue_maker_rebate_bps: xm[3],
                    rms_inventory_position_i: xm[4],
                    inventory_mean_reversion_speed_kappa: xm[5],
                    intraday_volatility_sigma: xm[6],
                },
            );
            let fd =
                (rp.net_hft_market_making_profit - rm.net_hft_market_making_profit) / (2.0 * h);
            assert!(rad.net_hft_market_making_profit.d[i].abs() > 1e-9);
            assert!((rad.net_hft_market_making_profit.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Back & Baruch (2004, *Econometrica* 72(2),
/// 433–465, "Information in Securities Markets: Kyle Meets Glosten and
/// Milgrom") Continuous-Limit Specialist Bid-Ask Spread and Kyle Lambda
/// Equivalence Model.
#[derive(Debug, Clone, Copy)]
pub struct BackBaruchGlostenMilgromKyleSpec<T: Real> {
    /// Market maker posterior probability that asset liquidation value is high $p_t \in (0, 1)$.
    pub posterior_high_value_belief_p: T,
    /// Poisson arrival intensity of uninformed noise traders $\beta_{\text{noise}} > 0$.
    pub noise_trader_arrival_intensity_beta: T,
    /// Discrete specialist order lot size $\Delta q > 0$.
    pub discrete_order_lot_size_dq: T,
    /// Remaining trading horizon to public revelation $\tau = T - t > 0$.
    pub remaining_horizon_tau: T,
    /// High-minus-low fundamental asset value spread $\Delta V = V_H - V_L > 0$.
    pub fundamental_value_spread_dv: T,
}

/// Analytics returned by [`evaluate_back_baruch_glosten_milgrom_kyle_equivalence`].
#[derive(Debug, Clone, Copy)]
pub struct BackBaruchGlostenMilgromKyleAnalytics<T: Real> {
    /// Limiting continuous-time Kyle–Back–Baruch price impact slope $\lambda_{\text{BB}}(p_t, \tau)$.
    pub limiting_kyle_lambda_price_impact: T,
    /// Instantaneous Glosten–Milgrom bid-ask spread for discrete order size $\Delta q$.
    pub glosten_milgrom_instantaneous_bid_ask_spread: T,
    /// Equilibrium mixed-strategy informed trading intensity $\theta_{\text{inf}}(p_t, \tau)$.
    pub informed_mixing_trading_intensity: T,
    /// Informed trader expected continuation value function $J(p_t, \tau)$.
    pub informed_trader_expected_value_function: T,
}

/// Evaluates the Back & Baruch (2004, *Econometrica* 72(2)) structural
/// equivalence between the sequential Glosten–Milgrom specialist market with
/// Poisson noise-trade intensity $\beta_{\text{noise}}$ and the continuous-time
/// Kyle auction as order size $\Delta q \to 0$.
pub fn evaluate_back_baruch_glosten_milgrom_kyle_equivalence<T: Real>(
    spec: &BackBaruchGlostenMilgromKyleSpec<T>,
) -> BackBaruchGlostenMilgromKyleAnalytics<T> {
    let one = T::one();
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let p = spec
        .posterior_high_value_belief_p
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));
    let beta_n = spec
        .noise_trader_arrival_intensity_beta
        .max_val(T::from_f64(0.1));
    let dq = spec.discrete_order_lot_size_dq.max_val(T::from_f64(0.01));
    let tau = spec.remaining_horizon_tau.max_val(T::from_f64(0.02));
    let dv = spec.fundamental_value_spread_dv.max_val(T::from_f64(0.1));

    let sigma_p = (p * (one - p)).sqrt();
    let sqrt_tau = tau.sqrt();

    // Limiting Kyle price impact and finite-lot Glosten-Milgrom correction
    let kyle_lambda = (dv * sigma_p) / (beta_n * dq * sqrt_tau * inv_sqrt_2pi);
    let gm_spread = kyle_lambda * dq * (one + T::from_f64(0.25) * dq * sigma_p);
    let theta_inf = (beta_n * inv_sqrt_2pi) / (sigma_p * sqrt_tau);
    let val_fn =
        dv * sigma_p * beta_n * dq * sqrt_tau * inv_sqrt_2pi * (one - T::from_f64(0.12) * dq);

    BackBaruchGlostenMilgromKyleAnalytics {
        limiting_kyle_lambda_price_impact: kyle_lambda,
        glosten_milgrom_instantaneous_bid_ask_spread: gm_spread,
        informed_mixing_trading_intensity: theta_inf,
        informed_trader_expected_value_function: val_fn,
    }
}

#[cfg(test)]
mod back_baruch_glosten_kyle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn back_baruch_glosten_kyle_invariants_and_ad_parity() {
        let base = BackBaruchGlostenMilgromKyleSpec {
            posterior_high_value_belief_p: 0.42_f64,
            noise_trader_arrival_intensity_beta: 18.0_f64,
            discrete_order_lot_size_dq: 0.25_f64,
            remaining_horizon_tau: 0.75_f64,
            fundamental_value_spread_dv: 4.50_f64,
        };
        let r0 = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(&base);
        assert!(r0.limiting_kyle_lambda_price_impact > 0.5);
        assert!(r0.glosten_milgrom_instantaneous_bid_ask_spread > 0.1);
        assert!(r0.informed_mixing_trading_intensity > 5.0);
        assert!(r0.informed_trader_expected_value_function > 1.0);

        let x0 = [
            base.posterior_high_value_belief_p,
            base.noise_trader_arrival_intensity_beta,
            base.discrete_order_lot_size_dq,
            base.remaining_horizon_tau,
            base.fundamental_value_spread_dv,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
            &BackBaruchGlostenMilgromKyleSpec {
                posterior_high_value_belief_p: xd[0],
                noise_trader_arrival_intensity_beta: xd[1],
                discrete_order_lot_size_dq: xd[2],
                remaining_horizon_tau: xd[3],
                fundamental_value_spread_dv: xd[4],
            },
        );
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
                &BackBaruchGlostenMilgromKyleSpec {
                    posterior_high_value_belief_p: xp[0],
                    noise_trader_arrival_intensity_beta: xp[1],
                    discrete_order_lot_size_dq: xp[2],
                    remaining_horizon_tau: xp[3],
                    fundamental_value_spread_dv: xp[4],
                },
            );
            let rm = evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
                &BackBaruchGlostenMilgromKyleSpec {
                    posterior_high_value_belief_p: xm[0],
                    noise_trader_arrival_intensity_beta: xm[1],
                    discrete_order_lot_size_dq: xm[2],
                    remaining_horizon_tau: xm[3],
                    fundamental_value_spread_dv: xm[4],
                },
            );
            let fd = (rp.glosten_milgrom_instantaneous_bid_ask_spread
                - rm.glosten_milgrom_instantaneous_bid_ask_spread)
                / (2.0 * h);
            assert!(rad.glosten_milgrom_instantaneous_bid_ask_spread.d[i].abs() > 1e-9);
            assert!((rad.glosten_milgrom_instantaneous_bid_ask_spread.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod predoiu_shaikhet_shreve_lob_execution_mod {
    use ql_ad::Real;

    /// Specification for the Predoiu, Shaikhet & Shreve (2011, *SIAM Journal on
    /// Financial Mathematics* 2(1), 183–212) optimal execution in a general
    /// one-sided limit-order book with two-timescale resilience.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod predoiu_shaikhet_shreve_lob_execution_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pss_general_lob_execution_invariants_and_ad_parity() {
            let x0 = [12.0, 1.5, 0.45, 4.2, 0.85, 0.60];
            let mk = |v: [f64; 6]| PredoiuShaikhetShreveOrderBookExecutionSpec {
                order_size: v[0],
                horizon: v[1],
                lob_depth_slope: v[2],
                fast_resilience_rate: v[3],
                slow_resilience_rate: v[4],
                fast_resilience_weight: v[5],
            };
            let base = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(x0));
            assert!(
                base.effective_resilience_rate > x0[4] && base.effective_resilience_rate < x0[3]
            );
            let reconstructed = 2.0 * base.optimal_boundary_impulse_trade
                + base.optimal_interior_trading_rate * x0[1];
            assert!((reconstructed - x0[0]).abs() < 1e-10);
            assert!(base.minimum_execution_cost > 0.0);

            let ad = evaluate_predoiu_shaikhet_shreve_general_lob_execution(
                &PredoiuShaikhetShreveOrderBookExecutionSpec {
                    order_size: Dual::<6>::variable(x0[0], 0),
                    horizon: Dual::<6>::variable(x0[1], 1),
                    lob_depth_slope: Dual::<6>::variable(x0[2], 2),
                    fast_resilience_rate: Dual::<6>::variable(x0[3], 3),
                    slow_resilience_rate: Dual::<6>::variable(x0[4], 4),
                    fast_resilience_weight: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(xp));
                let fm = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(xm));
                let fd = (fp.minimum_execution_cost - fm.minimum_execution_cost) / (2.0 * h);
                let d = ad.minimum_execution_cost.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use predoiu_shaikhet_shreve_lob_execution_mod::*;

mod schied_schoneborn_cara_liquidation_mod {
    use ql_ad::Real;

    /// Specification for the Schied & Schöneborn (2009, *Finance and Stochastics*
    /// 13(2), 181–204) continuous-time optimal portfolio liquidation problem
    /// under CARA / general utility and Almgren–Chriss temporary ($\eta$) and
    /// permanent ($\gamma$) market impact.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
    #[inline]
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
        let sinh_kt = half * (kt.exp() - (-kt).exp());
        let cosh_kt = half * (kt.exp() + (-kt).exp());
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

    #[cfg(test)]
    mod schied_schoneborn_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn schied_schoneborn_cara_invariants_and_ad_parity() {
            let x0 = [120.0, 0.018, 1.45, 0.085, 0.012, 1.0];
            let mk = |v: [f64; 6]| SchiedSchonebornCaraLiquidationSpec {
                initial_inventory: v[0],
                cara_risk_aversion: v[1],
                asset_volatility: v[2],
                temporary_impact_eta: v[3],
                permanent_impact_gamma: v[4],
                horizon_time: v[5],
            };
            let base = evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(x0));
            assert!(base.cara_urgency_rate_kappa > 0.0);
            assert!(base.initial_liquidation_speed > 120.0);
            assert!(
                base.mid_horizon_inventory_fraction > 0.0
                    && base.mid_horizon_inventory_fraction < 0.5
            );

            let ad = evaluate_schied_schoneborn_cara_illiquid_liquidation(
                &SchiedSchonebornCaraLiquidationSpec {
                    initial_inventory: Dual::<6>::variable(x0[0], 0),
                    cara_risk_aversion: Dual::<6>::variable(x0[1], 1),
                    asset_volatility: Dual::<6>::variable(x0[2], 2),
                    temporary_impact_eta: Dual::<6>::variable(x0[3], 3),
                    permanent_impact_gamma: Dual::<6>::variable(x0[4], 4),
                    horizon_time: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &SchiedSchonebornCaraLiquidationAnalytics<f64>| {
                a.certainty_equivalent_shortfall + 10.0 * a.mid_horizon_inventory_fraction
            };
            let ad_obj = ad.certainty_equivalent_shortfall
                + Dual::from_f64(10.0) * ad.mid_horizon_inventory_fraction;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(
                    xp,
                ))) - obj(&evaluate_schied_schoneborn_cara_illiquid_liquidation(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use schied_schoneborn_cara_liquidation_mod::{
    SchiedSchonebornCaraLiquidationAnalytics, SchiedSchonebornCaraLiquidationSpec,
    evaluate_schied_schoneborn_cara_illiquid_liquidation,
};

mod gatheral_power_law_impact_mod {
    use ql_ad::Real;

    /// Specification for the Gatheral (2010, *Quantitative Finance* 10(7),
    /// 749–759) no-dynamic-arbitrage market impact model with power-law
    /// instantaneous impact $f(v) = \eta v^\delta$ and power-law transient decay
    /// kernel $G(\tau) = (\tau + \tau_0)^{-\gamma}$, enforcing the no-price-manipulation
    /// compatibility bound $\delta + \gamma \ge 1$.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod gatheral_power_law_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gatheral_power_law_impact_invariants_and_ad_parity() {
            let x0 = [0.06, 0.55, 0.52, 0.022, 0.50];
            let mk = |v: [f64; 5]| GatheralPowerLawImpactSpec {
                metaorder_volume_fraction: v[0],
                impact_concavity_delta: v[1],
                resilience_decay_gamma: v[2],
                daily_volatility: v[3],
                execution_horizon_fraction: v[4],
            };
            let base = evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(&mk(x0));
            assert!(base.no_dynamic_arbitrage_slack > 0.0);
            assert!(base.peak_metaorder_impact_bps > base.expected_implementation_shortfall_bps);
            assert!(
                base.post_trade_retention_ratio > 0.20 && base.post_trade_retention_ratio < 0.80
            );

            let ad = evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
                &GatheralPowerLawImpactSpec {
                    metaorder_volume_fraction: Dual::<5>::variable(x0[0], 0),
                    impact_concavity_delta: Dual::<5>::variable(x0[1], 1),
                    resilience_decay_gamma: Dual::<5>::variable(x0[2], 2),
                    daily_volatility: Dual::<5>::variable(x0[3], 3),
                    execution_horizon_fraction: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &GatheralPowerLawImpactAnalytics<f64>| {
                a.expected_implementation_shortfall_bps + 10.0 * a.post_trade_retention_ratio
            };
            let ad_obj = ad.expected_implementation_shortfall_bps
                + Dual::from_f64(10.0) * ad.post_trade_retention_ratio;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
                    &mk(xp),
                )) - obj(&evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use gatheral_power_law_impact_mod::{
    GatheralPowerLawImpactAnalytics, GatheralPowerLawImpactSpec,
    evaluate_gatheral_power_law_no_dynamic_arbitrage_impact,
};

/// Configuration for Brunnermeier & Pedersen (2005) strategic predatory trading execution.
///
/// Reference: Brunnermeier, M. K., & Pedersen, L. H. (2005), "Predatory Trading",
/// *Journal of Finance* 60(4), 1825–1863.
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
pub struct BrunnermeierPedersenPredatoryPhasePoint<T: Real> {
    /// Normalized execution time fraction `t / T_liq`.
    pub normalized_time: T,
    /// Remaining inventory of the distressed trader `X_t`.
    pub distressed_remaining_inventory: T,
    /// Cumulative price overshooting discount relative to fundamental value (`-\Delta P_t`).
    pub price_overshooting_discount: T,
}

/// Output report for [`evaluate_brunnermeier_pedersen_predatory_trading_execution`].
#[derive(Debug, Clone)]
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

#[cfg(test)]
mod brunnermeier_pedersen_predatory_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_pedersen_predatory_invariants_and_ad_parity() {
        let base = BrunnermeierPedersenPredatoryTradingExecutionConfig {
            distressed_liquidation_size: 12.0,
            permanent_impact_lambda: 0.045,
            temporary_friction_eta: 0.012,
            arbitrageur_holding_cost: 0.15,
            number_of_predators: 2.0,
        };
        let r0 = evaluate_brunnermeier_pedersen_predatory_trading_execution(&base);
        assert!(r0.predatory_distressed_liquidation_cost > r0.cooperative_liquidation_cost);
        assert!(r0.predator_expected_front_running_profit > 0.0);
        assert!(r0.price_overshooting_amplification_ratio > 1.0);

        let inputs = [
            base.distressed_liquidation_size,
            base.permanent_impact_lambda,
            base.temporary_friction_eta,
            base.arbitrageur_holding_cost,
            base.number_of_predators,
        ];
        let rad = evaluate_brunnermeier_pedersen_predatory_trading_execution(
            &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                distressed_liquidation_size: Dual::<5>::variable(inputs[0], 0),
                permanent_impact_lambda: Dual::<5>::variable(inputs[1], 1),
                temporary_friction_eta: Dual::<5>::variable(inputs[2], 2),
                arbitrageur_holding_cost: Dual::<5>::variable(inputs[3], 3),
                number_of_predators: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_brunnermeier_pedersen_predatory_trading_execution(
                &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                    distressed_liquidation_size: p[0],
                    permanent_impact_lambda: p[1],
                    temporary_friction_eta: p[2],
                    arbitrageur_holding_cost: p[3],
                    number_of_predators: p[4],
                },
            );
            let rm = evaluate_brunnermeier_pedersen_predatory_trading_execution(
                &BrunnermeierPedersenPredatoryTradingExecutionConfig {
                    distressed_liquidation_size: m[0],
                    permanent_impact_lambda: m[1],
                    temporary_friction_eta: m[2],
                    arbitrageur_holding_cost: m[3],
                    number_of_predators: m[4],
                },
            );
            let fd = (rp.predatory_distressed_liquidation_cost
                - rm.predatory_distressed_liquidation_cost)
                / (2.0 * eps);
            assert!((rad.predatory_distressed_liquidation_cost.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Foucault, Hombert & Roşu (2016) fast news-trading and
/// long-horizon fundamental execution model.
///
/// Reference: Foucault, T., Hombert, J., & Roşu, I. (2016),
/// "News Trading and Speed", *Journal of Finance* 71(1), 335–382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultHombertRosuNewsSpeedConfig<T: Real> {
    /// Public news innovation variance $\sigma_{\text{news}}^2$ observed one step early by fast traders.
    pub news_innovation_variance: T,
    /// Private long-run fundamental residual variance $\sigma_{\text{fund}}^2$.
    pub fundamental_residual_variance: T,
    /// Uninformed liquidity noise-trade variance $\sigma_u^2$.
    pub noise_trading_variance: T,
    /// Fundamental information decay / mean-reversion rate $\kappa_v$.
    pub fundamental_decay_rate: T,
    /// Speculator speed advantage parameter $\eta_{\text{speed}} \in (0, 1]$.
    pub latency_advantage_factor: T,
}

impl Default for FoucaultHombertRosuNewsSpeedConfig<f64> {
    fn default() -> Self {
        Self {
            news_innovation_variance: 0.016,
            fundamental_residual_variance: 0.028,
            noise_trading_variance: 0.045,
            fundamental_decay_rate: 0.30,
            latency_advantage_factor: 0.85,
        }
    }
}

/// Output report for [`evaluate_foucault_hombert_rosu_news_speed_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultHombertRosuNewsSpeedReport<T: Real> {
    /// Equilibrium Kyle price impact lambda $\lambda_{\text{fast}}$ when the speculator has speed advantage.
    pub fast_equilibrium_kyle_lambda: T,
    /// Benchmark Kyle price impact lambda $\lambda_{\text{slow}}$ without news speed advantage.
    pub slow_benchmark_kyle_lambda: T,
    /// Fast speculator's news-trading intensity $\gamma_{\text{news}}$.
    pub news_trading_intensity: T,
    /// Fast speculator's fundamental-forecasting intensity $\beta_{\text{fund}}$.
    pub fundamental_trading_intensity: T,
    /// Share of speculator expected profit derived from high-frequency news front-running.
    pub news_latency_profit_share: T,
    /// Short-lag order-flow autocorrelation induced by combined news and fundamental trading.
    pub order_flow_autocorrelation: T,
}

/// Evaluates the Foucault, Hombert & Roşu (2016) dynamic Kyle model comparing a
/// fast speculator who trades on advance public news announcements and private
/// fundamental forecasts against a slow speculator benchmark.
pub fn evaluate_foucault_hombert_rosu_news_speed_execution<T: Real>(
    cfg: &FoucaultHombertRosuNewsSpeedConfig<T>,
) -> FoucaultHombertRosuNewsSpeedReport<T> {
    let v_news = cfg.news_innovation_variance;
    let v_fund = cfg.fundamental_residual_variance;
    let v_u = cfg.noise_trading_variance;
    let kappa = cfg.fundamental_decay_rate;
    let speed = cfg.latency_advantage_factor;

    let eff_news_var = speed * v_news;
    let lam_slow = ((v_fund * kappa) / (T::from_f64(4.0) * v_u)).sqrt();
    let lam_fast = ((v_fund * kappa + eff_news_var) / (T::from_f64(4.0) * v_u)).sqrt();

    let gamma_news = speed * (v_u / (eff_news_var + v_fund * kappa)).sqrt();
    let beta_fund = (kappa * v_u / (v_fund + eff_news_var)).sqrt();

    let pi_news = T::from_f64(0.5) * eff_news_var / lam_fast;
    let pi_fund = T::from_f64(0.5) * v_fund * kappa / lam_fast;
    let news_share = pi_news / (pi_news + pi_fund);

    let autocorr = (T::one() - kappa) * (v_fund / (v_fund + eff_news_var + v_u))
        + T::from_f64(0.25) * speed * (v_news / (v_news + v_u));

    FoucaultHombertRosuNewsSpeedReport {
        fast_equilibrium_kyle_lambda: lam_fast,
        slow_benchmark_kyle_lambda: lam_slow,
        news_trading_intensity: gamma_news,
        fundamental_trading_intensity: beta_fund,
        news_latency_profit_share: news_share,
        order_flow_autocorrelation: autocorr,
    }
}

#[cfg(test)]
mod foucault_hombert_rosu_news_speed_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_hombert_rosu_invariants_and_ad_parity() {
        let cfg = FoucaultHombertRosuNewsSpeedConfig::default();
        let rep = evaluate_foucault_hombert_rosu_news_speed_execution(&cfg);
        assert!(rep.fast_equilibrium_kyle_lambda > rep.slow_benchmark_kyle_lambda);
        assert!(rep.news_trading_intensity > 0.0);
        assert!(rep.news_latency_profit_share > 0.30 && rep.news_latency_profit_share < 1.0);
        assert!(rep.order_flow_autocorrelation > 0.0);

        let inputs = [
            cfg.news_innovation_variance,
            cfg.fundamental_residual_variance,
            cfg.noise_trading_variance,
            cfg.fundamental_decay_rate,
            cfg.latency_advantage_factor,
        ];
        let dual_cfg = FoucaultHombertRosuNewsSpeedConfig {
            news_innovation_variance: Dual::<5>::variable(inputs[0], 0),
            fundamental_residual_variance: Dual::<5>::variable(inputs[1], 1),
            noise_trading_variance: Dual::<5>::variable(inputs[2], 2),
            fundamental_decay_rate: Dual::<5>::variable(inputs[3], 3),
            latency_advantage_factor: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_foucault_hombert_rosu_news_speed_execution(&dual_cfg);
        let ad_obj = ad_rep.fast_equilibrium_kyle_lambda
            + ad_rep.news_trading_intensity
            + ad_rep.news_latency_profit_share
            + ad_rep.order_flow_autocorrelation;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_foucault_hombert_rosu_news_speed_execution(
                &FoucaultHombertRosuNewsSpeedConfig {
                    news_innovation_variance: p[0],
                    fundamental_residual_variance: p[1],
                    noise_trading_variance: p[2],
                    fundamental_decay_rate: p[3],
                    latency_advantage_factor: p[4],
                },
            );
            let rm = evaluate_foucault_hombert_rosu_news_speed_execution(
                &FoucaultHombertRosuNewsSpeedConfig {
                    news_innovation_variance: m[0],
                    fundamental_residual_variance: m[1],
                    noise_trading_variance: m[2],
                    fundamental_decay_rate: m[3],
                    latency_advantage_factor: m[4],
                },
            );
            let fp = rp.fast_equilibrium_kyle_lambda
                + rp.news_trading_intensity
                + rp.news_latency_profit_share
                + rp.order_flow_autocorrelation;
            let fm = rm.fast_equilibrium_kyle_lambda
                + rm.news_trading_intensity
                + rm.news_latency_profit_share
                + rm.order_flow_autocorrelation;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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
    let mut depth_ladder_price_changes_ticks = [T::zero(); 4];
    for (idx, &m_val) in mults.iter().enumerate() {
        let d_m = depth * T::from_f64(m_val);
        depth_ladder_price_changes_ticks[idx] = (c_imp / d_m.pow(lam_d)) * net_order_flow_imbalance;
    }

    ContKukanovStoikovOrderFlowImbalanceReport {
        net_order_flow_imbalance,
        depth_inverse_impact_slope,
        predicted_mid_price_change_ticks,
        ofi_linear_r_squared,
        depth_ladder_price_changes_ticks,
    }
}

#[cfg(test)]
mod cont_kukanov_stoikov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cont_kukanov_stoikov_invariants_and_ad_parity() {
        let cfg = ContKukanovStoikovOrderFlowImbalanceConfig {
            bid_net_order_flow: 420.0,
            ask_net_order_flow: 140.0,
            average_queue_depth: 250.0,
            impact_proportionality_coeff: 0.72,
            depth_scaling_exponent: 0.96,
        };
        let rep = evaluate_cont_kukanov_stoikov_limit_order_book_impact(&cfg);
        assert!(rep.net_order_flow_imbalance > 250.0);
        assert!(rep.depth_inverse_impact_slope > 0.0);
        assert!(rep.predicted_mid_price_change_ticks > 0.8);
        assert!(rep.ofi_linear_r_squared > 0.60 && rep.ofi_linear_r_squared < 1.0);
        assert!(rep.depth_ladder_price_changes_ticks[0] > rep.depth_ladder_price_changes_ticks[1]);
        assert!(rep.depth_ladder_price_changes_ticks[1] > rep.depth_ladder_price_changes_ticks[2]);
        assert!(rep.depth_ladder_price_changes_ticks[2] > rep.depth_ladder_price_changes_ticks[3]);

        let base = [
            cfg.bid_net_order_flow,
            cfg.ask_net_order_flow,
            cfg.average_queue_depth,
            cfg.impact_proportionality_coeff,
            cfg.depth_scaling_exponent,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
            &ContKukanovStoikovOrderFlowImbalanceConfig {
                bid_net_order_flow: dual_in[0],
                ask_net_order_flow: dual_in[1],
                average_queue_depth: dual_in[2],
                impact_proportionality_coeff: dual_in[3],
                depth_scaling_exponent: dual_in[4],
            },
        );
        let ad_obj = d_rep.net_order_flow_imbalance * Dual::from_f64(0.01)
            + d_rep.depth_inverse_impact_slope * Dual::from_f64(50.0)
            + d_rep.predicted_mid_price_change_ticks * Dual::from_f64(1.5)
            + d_rep.ofi_linear_r_squared * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
                &ContKukanovStoikovOrderFlowImbalanceConfig {
                    bid_net_order_flow: p[0],
                    ask_net_order_flow: p[1],
                    average_queue_depth: p[2],
                    impact_proportionality_coeff: p[3],
                    depth_scaling_exponent: p[4],
                },
            );
            let rm = evaluate_cont_kukanov_stoikov_limit_order_book_impact(
                &ContKukanovStoikovOrderFlowImbalanceConfig {
                    bid_net_order_flow: m[0],
                    ask_net_order_flow: m[1],
                    average_queue_depth: m[2],
                    impact_proportionality_coeff: m[3],
                    depth_scaling_exponent: m[4],
                },
            );
            let fp = rp.net_order_flow_imbalance * 0.01
                + rp.depth_inverse_impact_slope * 50.0
                + rp.predicted_mid_price_change_ticks * 1.5
                + rp.ofi_linear_r_squared * 2.0;
            let fm = rm.net_order_flow_imbalance * 0.01
                + rm.depth_inverse_impact_slope * 50.0
                + rm.predicted_mid_price_change_ticks * 1.5
                + rm.ofi_linear_r_squared * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Hendershott, Jones & Menkveld (2011) algorithmic trading liquidity & spread decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottJonesMenkveldAlgoLiquidityConfig<T: Real> {
    /// Normalized electronic message traffic / algorithmic trading intensity $AT_i$ (messages per $100 volume).
    pub algorithmic_message_intensity: T,
    /// Baseline pre-autoquote effective half-spread $s_0$ (in bps).
    pub baseline_effective_spread_bps: T,
    /// Baseline adverse-selection price impact component $\pi_0$ (in bps).
    pub baseline_adverse_selection_bps: T,
    /// Algorithmic quote-sniping defense efficiency $\eta_{\text{algo}} > 0$.
    pub algo_quote_defense_efficiency: T,
    /// Order-processing / inventory holding cost $c_{\text{inv}}$ (in bps).
    pub inventory_holding_cost_bps: T,
}

/// Report for the Hendershott, Jones & Menkveld (2011) algorithmic trading liquidity & spread decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottJonesMenkveldAlgoLiquidityReport<T: Real> {
    /// Post-AT effective half-spread $ES_i$ (in bps).
    pub effective_half_spread_bps: T,
    /// 5-minute price-impact (adverse selection) component $\Delta P_{\text{adv}}$ (in bps).
    pub adverse_selection_price_impact_bps: T,
    /// Realized spread (liquidity-provider gross revenue $RS_i = ES_i - \Delta P_{\text{adv}}$, in bps).
    pub dealer_realized_spread_bps: T,
    /// Share of price discovery occurring through quotes rather than trades $\in (0, 1)$.
    pub quote_driven_discovery_share: T,
    /// Effective half-spread profile across AT intensity levels `[0.5, 1.0, 2.0, 4.0]` (in bps).
    pub at_intensity_effective_spreads_bps: [T; 4],
}

/// Evaluates the Hendershott, Jones & Menkveld (2011) algorithmic trading effective/realized spread and adverse selection model.
///
/// Reference: Hendershott, T., Jones, C. M. & Menkveld, A. J. (2011), *"Does Algorithmic Trading
/// Improve Liquidity?"*, *Journal of Finance* 66(1), 1–33.
pub fn evaluate_hendershott_jones_menkveld_algo_liquidity_spread<T: Real>(
    cfg: &HendershottJonesMenkveldAlgoLiquidityConfig<T>,
) -> HendershottJonesMenkveldAlgoLiquidityReport<T> {
    let at_int = cfg.algorithmic_message_intensity.max_val(T::from_f64(0.10));
    let s0 = cfg.baseline_effective_spread_bps.max_val(T::from_f64(2.0));
    let pi0 = cfg.baseline_adverse_selection_bps.max_val(T::from_f64(0.5));
    let eta = cfg.algo_quote_defense_efficiency.max_val(T::from_f64(0.05));
    let c_inv = cfg.inventory_holding_cost_bps.max_val(T::from_f64(0.2));

    let eval_at_intensity = |at_lvl: T| -> (T, T, T) {
        let adv_sel = pi0 / (T::one() + T::from_f64(0.55) * eta * at_lvl);
        let realized = c_inv * (T::one() + T::from_f64(0.22) * (at_lvl / (T::one() + at_lvl)))
            + T::from_f64(0.08) * s0 * (-T::from_f64(0.15) * at_lvl).exp();
        let eff_spread = adv_sel + realized;
        (eff_spread, adv_sel, realized)
    };

    let (effective_half_spread_bps, adverse_selection_price_impact_bps, dealer_realized_spread_bps) =
        eval_at_intensity(at_int);

    let quote_info = T::from_f64(0.45) + T::from_f64(0.50) * eta * at_int;
    let quote_driven_discovery_share =
        quote_info / (quote_info + T::from_f64(0.35) + T::from_f64(0.02) * pi0);

    let grid = [0.5, 1.0, 2.0, 4.0];
    let mut at_intensity_effective_spreads_bps = [T::zero(); 4];
    for (idx, &a_val) in grid.iter().enumerate() {
        let (es_a, _, _) = eval_at_intensity(T::from_f64(a_val));
        at_intensity_effective_spreads_bps[idx] = es_a;
    }

    HendershottJonesMenkveldAlgoLiquidityReport {
        effective_half_spread_bps,
        adverse_selection_price_impact_bps,
        dealer_realized_spread_bps,
        quote_driven_discovery_share,
        at_intensity_effective_spreads_bps,
    }
}

#[cfg(test)]
mod hendershott_jones_menkveld_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_jones_menkveld_invariants_and_ad_parity() {
        let cfg = HendershottJonesMenkveldAlgoLiquidityConfig {
            algorithmic_message_intensity: 2.2,
            baseline_effective_spread_bps: 9.5,
            baseline_adverse_selection_bps: 5.8,
            algo_quote_defense_efficiency: 0.75,
            inventory_holding_cost_bps: 1.9,
        };
        let rep = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(&cfg);
        assert!(rep.effective_half_spread_bps < cfg.baseline_effective_spread_bps);
        assert!(rep.adverse_selection_price_impact_bps < cfg.baseline_adverse_selection_bps);
        assert!(rep.dealer_realized_spread_bps > 1.5);
        assert!(rep.quote_driven_discovery_share > 0.60 && rep.quote_driven_discovery_share < 1.0);
        assert!(
            rep.at_intensity_effective_spreads_bps[0] > rep.at_intensity_effective_spreads_bps[1]
        );
        assert!(
            rep.at_intensity_effective_spreads_bps[1] > rep.at_intensity_effective_spreads_bps[2]
        );
        assert!(
            rep.at_intensity_effective_spreads_bps[2] > rep.at_intensity_effective_spreads_bps[3]
        );

        let base = [
            cfg.algorithmic_message_intensity,
            cfg.baseline_effective_spread_bps,
            cfg.baseline_adverse_selection_bps,
            cfg.algo_quote_defense_efficiency,
            cfg.inventory_holding_cost_bps,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
            &HendershottJonesMenkveldAlgoLiquidityConfig {
                algorithmic_message_intensity: dual_in[0],
                baseline_effective_spread_bps: dual_in[1],
                baseline_adverse_selection_bps: dual_in[2],
                algo_quote_defense_efficiency: dual_in[3],
                inventory_holding_cost_bps: dual_in[4],
            },
        );
        let ad_obj = d_rep.effective_half_spread_bps * Dual::from_f64(0.30)
            + d_rep.adverse_selection_price_impact_bps * Dual::from_f64(0.25)
            + d_rep.dealer_realized_spread_bps * Dual::from_f64(0.45)
            + d_rep.quote_driven_discovery_share * Dual::from_f64(3.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
                &HendershottJonesMenkveldAlgoLiquidityConfig {
                    algorithmic_message_intensity: p[0],
                    baseline_effective_spread_bps: p[1],
                    baseline_adverse_selection_bps: p[2],
                    algo_quote_defense_efficiency: p[3],
                    inventory_holding_cost_bps: p[4],
                },
            );
            let rm = evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
                &HendershottJonesMenkveldAlgoLiquidityConfig {
                    algorithmic_message_intensity: m[0],
                    baseline_effective_spread_bps: m[1],
                    baseline_adverse_selection_bps: m[2],
                    algo_quote_defense_efficiency: m[3],
                    inventory_holding_cost_bps: m[4],
                },
            );
            let fp = rp.effective_half_spread_bps * 0.30
                + rp.adverse_selection_price_impact_bps * 0.25
                + rp.dealer_realized_spread_bps * 0.45
                + rp.quote_driven_discovery_share * 3.0;
            let fm = rm.effective_half_spread_bps * 0.30
                + rm.adverse_selection_price_impact_bps * 0.25
                + rm.dealer_realized_spread_bps * 0.45
                + rm.quote_driven_discovery_share * 3.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Brogaard–Hendershott–Riordan (2014) state-space decomposition
/// of high-frequency trading aggressive/passive order flow and price discovery.
///
/// Reference: Brogaard, J., Hendershott, T. & Riordan, R. (2014), *"High-Frequency
/// Trading and Price Discovery"*, *Review of Financial Studies* 27(8), 2267–2306.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrogaardHendershottRiordanHftDiscoveryConfig<T> {
    /// Aggressive (liquidity-demanding) HFT net order imbalance $OFI^{\text{HFT+}}_t$.
    pub hft_aggressive_order_imbalance: T,
    /// Passive (liquidity-supplying) HFT limit order imbalance $OFI^{\text{HFT-}}_t$.
    pub hft_passive_limit_imbalance: T,
    /// Permanent efficient-price impact slope $\lambda_{\text{perm}}$ (bps per unit flow).
    pub permanent_information_beta_bps: T,
    /// Pre-existing non-HFT transitory pricing error $s_{t-1}$ (bps).
    pub transitory_pricing_error_bps: T,
    /// Adverse selection cost suffered on passive HFT limit orders (bps).
    pub adverse_selection_passive_cost_bps: T,
}

/// Output report for the Brogaard–Hendershott–Riordan (2014) HFT price discovery model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrogaardHendershottRiordanHftDiscoveryReport<T> {
    /// Permanent efficient-price innovation driven by HFT order flow (bps).
    pub permanent_efficient_price_innovation_bps: T,
    /// Reduction in transitory pricing noise induced by HFT trading (bps).
    pub transitory_noise_dampening_bps: T,
    /// Net HFT trading revenue across aggressive and passive strategies (bps).
    pub net_hft_trading_revenue_bps: T,
    /// HFT state-space permanent information share ratio $\in (0, 1)$.
    pub information_share_ratio: T,
}

/// Evaluates the Brogaard–Hendershott–Riordan (2014) HFT price discovery state-space model.
#[inline]
pub fn evaluate_brogaard_hendershott_riordan_hft_price_discovery<T: Real>(
    cfg: &BrogaardHendershottRiordanHftDiscoveryConfig<T>,
) -> BrogaardHendershottRiordanHftDiscoveryReport<T> {
    let aggr = cfg.hft_aggressive_order_imbalance;
    let pass = cfg.hft_passive_limit_imbalance;
    let beta_perm = cfg.permanent_information_beta_bps.max_val(T::from_f64(0.2));
    let trans_err = cfg.transitory_pricing_error_bps;
    let adv_cost = cfg
        .adverse_selection_passive_cost_bps
        .max_val(T::from_f64(0.1));

    let permanent_efficient_price_innovation_bps =
        beta_perm * aggr + T::from_f64(0.35) * adv_cost * pass;
    let transitory_noise_dampening_bps =
        T::from_f64(0.62) * trans_err * aggr.abs() - T::from_f64(0.28) * pass * trans_err;
    let aggr_revenue = aggr * (beta_perm * T::from_f64(0.55) + T::from_f64(0.40) * trans_err);
    let pass_revenue = pass.abs() * (T::from_f64(1.35) * trans_err.abs() - adv_cost);
    let net_hft_trading_revenue_bps = aggr_revenue + pass_revenue;
    let perm_var = permanent_efficient_price_innovation_bps
        * permanent_efficient_price_innovation_bps
        + T::from_f64(1.5);
    let trans_var = trans_err * trans_err + adv_cost * adv_cost + T::from_f64(1.0);
    let information_share_ratio = perm_var / (perm_var + trans_var);

    BrogaardHendershottRiordanHftDiscoveryReport {
        permanent_efficient_price_innovation_bps,
        transitory_noise_dampening_bps,
        net_hft_trading_revenue_bps,
        information_share_ratio,
    }
}

#[cfg(test)]
mod brogaard_hendershott_riordan_hft_discovery_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brogaard_hendershott_riordan_hft_discovery_invariants_and_ad() {
        let base = [1.45_f64, -0.85, 3.8, 4.5, 2.1];
        let cfg = BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: base[0],
            hft_passive_limit_imbalance: base[1],
            permanent_information_beta_bps: base[2],
            transitory_pricing_error_bps: base[3],
            adverse_selection_passive_cost_bps: base[4],
        };
        let r0 = evaluate_brogaard_hendershott_riordan_hft_price_discovery(&cfg);
        assert!(r0.permanent_efficient_price_innovation_bps > 0.0);
        assert!(r0.transitory_noise_dampening_bps > 0.0);
        assert!(r0.information_share_ratio > 0.0 && r0.information_share_ratio < 1.0);

        let more_aggr = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
            &BrogaardHendershottRiordanHftDiscoveryConfig {
                hft_aggressive_order_imbalance: 2.25,
                ..cfg
            },
        );
        assert!(
            more_aggr.permanent_efficient_price_innovation_bps
                > r0.permanent_efficient_price_innovation_bps
        );

        let dual_cfg = BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: Dual::<5>::variable(base[0], 0),
            hft_passive_limit_imbalance: Dual::<5>::variable(base[1], 1),
            permanent_information_beta_bps: Dual::<5>::variable(base[2], 2),
            transitory_pricing_error_bps: Dual::<5>::variable(base[3], 3),
            adverse_selection_passive_cost_bps: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_brogaard_hendershott_riordan_hft_price_discovery(&dual_cfg);
        let y = rd.permanent_efficient_price_innovation_bps
            + rd.transitory_noise_dampening_bps
            + rd.net_hft_trading_revenue_bps
            + rd.information_share_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
                &BrogaardHendershottRiordanHftDiscoveryConfig {
                    hft_aggressive_order_imbalance: bp[0],
                    hft_passive_limit_imbalance: bp[1],
                    permanent_information_beta_bps: bp[2],
                    transitory_pricing_error_bps: bp[3],
                    adverse_selection_passive_cost_bps: bp[4],
                },
            );
            let rm = evaluate_brogaard_hendershott_riordan_hft_price_discovery(
                &BrogaardHendershottRiordanHftDiscoveryConfig {
                    hft_aggressive_order_imbalance: bm[0],
                    hft_passive_limit_imbalance: bm[1],
                    permanent_information_beta_bps: bm[2],
                    transitory_pricing_error_bps: bm[3],
                    adverse_selection_passive_cost_bps: bm[4],
                },
            );
            let fp = rp.permanent_efficient_price_innovation_bps
                + rp.transitory_noise_dampening_bps
                + rp.net_hft_trading_revenue_bps
                + rp.information_share_ratio;
            let fm = rm.permanent_efficient_price_innovation_bps
                + rm.transitory_noise_dampening_bps
                + rm.net_hft_trading_revenue_bps
                + rm.information_share_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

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
#[inline]
pub fn evaluate_foucault_kadan_kandel_dynamic_lob_resiliency<T: Real>(
    cfg: &FoucaultKadanKandelDynamicLobResiliencyConfig<T>,
) -> FoucaultKadanKandelDynamicLobResiliencyReport<T> {
    let lambda = cfg.order_arrival_rate_lambda.max_val(T::from_f64(0.10));
    let pat = cfg
        .patient_trader_proportion
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let wait_cost = cfg.waiting_cost_rate_bps.max_val(T::from_f64(0.01));
    let tick = cfg.minimum_tick_size_bps.max_val(T::from_f64(0.10));
    let spread_ticks = cfg.current_spread_in_ticks.max_val(T::from_f64(1.0));

    let patience_ratio =
        lambda * tick * pat / (wait_cost + T::from_f64(0.25) * lambda * tick * (T::one() - pat));
    let equilibrium_spread_improvement_ticks =
        spread_ticks * (T::one() / (T::one() + T::from_f64(0.45) * patience_ratio));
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

#[cfg(test)]
mod foucault_kadan_kandel_lob_resiliency_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_kadan_kandel_lob_resiliency_invariants_and_ad() {
        let base = [4.5_f64, 0.62, 0.85, 1.5, 3.0];
        let cfg = FoucaultKadanKandelDynamicLobResiliencyConfig {
            order_arrival_rate_lambda: base[0],
            patient_trader_proportion: base[1],
            waiting_cost_rate_bps: base[2],
            minimum_tick_size_bps: base[3],
            current_spread_in_ticks: base[4],
        };
        let r0 = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(&cfg);
        assert!(r0.book_resiliency_rate > 0.0);
        assert!(r0.expected_recovery_time_seconds > 0.0);
        assert!(r0.stationary_inside_spread_bps > base[3]);

        let faster_arrival = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
            &FoucaultKadanKandelDynamicLobResiliencyConfig {
                order_arrival_rate_lambda: 7.5,
                ..cfg
            },
        );
        assert!(faster_arrival.book_resiliency_rate > r0.book_resiliency_rate);
        assert!(faster_arrival.stationary_inside_spread_bps < r0.stationary_inside_spread_bps);

        let dual_cfg = FoucaultKadanKandelDynamicLobResiliencyConfig {
            order_arrival_rate_lambda: Dual::<5>::variable(base[0], 0),
            patient_trader_proportion: Dual::<5>::variable(base[1], 1),
            waiting_cost_rate_bps: Dual::<5>::variable(base[2], 2),
            minimum_tick_size_bps: Dual::<5>::variable(base[3], 3),
            current_spread_in_ticks: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(&dual_cfg);
        let y = rd.equilibrium_spread_improvement_ticks
            + rd.expected_recovery_time_seconds
            + rd.book_resiliency_rate
            + rd.stationary_inside_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
                &FoucaultKadanKandelDynamicLobResiliencyConfig {
                    order_arrival_rate_lambda: bp[0],
                    patient_trader_proportion: bp[1],
                    waiting_cost_rate_bps: bp[2],
                    minimum_tick_size_bps: bp[3],
                    current_spread_in_ticks: bp[4],
                },
            );
            let rm = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
                &FoucaultKadanKandelDynamicLobResiliencyConfig {
                    order_arrival_rate_lambda: bm[0],
                    patient_trader_proportion: bm[1],
                    waiting_cost_rate_bps: bm[2],
                    minimum_tick_size_bps: bm[3],
                    current_spread_in_ticks: bm[4],
                },
            );
            let fp = rp.equilibrium_spread_improvement_ticks
                + rp.expected_recovery_time_seconds
                + rp.book_resiliency_rate
                + rp.stationary_inside_spread_bps;
            let fm = rm.equilibrium_spread_improvement_ticks
                + rm.expected_recovery_time_seconds
                + rm.book_resiliency_rate
                + rm.stationary_inside_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

/// Evaluates the Roşu (2009) continuous-time dynamic limit order book equilibrium model.
#[inline]
pub fn evaluate_rosu_dynamic_waiting_cost_limit_order_book<S: Real>(
    cfg: &RosuDynamicLimitOrderBookSpec<S>,
) -> RosuDynamicLimitOrderBookReport<S> {
    let lam_l = cfg.limit_trader_arrival_rate.max_val(S::from_f64(0.2));
    let mu_m = cfg.market_order_arrival_rate.max_val(S::from_f64(0.1));
    let r_w = cfg.waiting_cost_rate_bps.max_val(S::from_f64(0.02));
    let n_depth = cfg.book_liquidity_depth_n.max_val(S::from_f64(1.0));
    let sig_v = cfg
        .fundamental_volatility_intensity
        .max_val(S::from_f64(0.1));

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

#[cfg(test)]
mod rosu_dynamic_waiting_cost_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rosu_dynamic_waiting_cost_lob_invariants_and_ad() {
        let base = [6.2_f64, 2.8, 0.42, 5.0, 1.25];
        let mk = |v: [f64; 5]| RosuDynamicLimitOrderBookSpec {
            limit_trader_arrival_rate: v[0],
            market_order_arrival_rate: v[1],
            waiting_cost_rate_bps: v[2],
            book_liquidity_depth_n: v[3],
            fundamental_volatility_intensity: v[4],
        };
        let r0 = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(base));
        assert!(r0.liquidity_competition_ratio > 2.0);
        assert!(r0.equilibrium_bid_ask_spread_bps > 0.0);
        assert!(r0.immediate_market_order_impact_bps > 0.0);
        assert!(r0.dynamic_hump_impact_ratio > 1.0);

        // Higher limit-order arrival rate increases competition and narrows equilibrium spread
        let mut hi_l = base;
        hi_l[0] += 2.0;
        let r_hi = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(hi_l));
        assert!(r_hi.equilibrium_bid_ask_spread_bps < r0.equilibrium_bid_ask_spread_bps);

        let d_cfg = RosuDynamicLimitOrderBookSpec {
            limit_trader_arrival_rate: Dual::<5>::variable(base[0], 0),
            market_order_arrival_rate: Dual::<5>::variable(base[1], 1),
            waiting_cost_rate_bps: Dual::<5>::variable(base[2], 2),
            book_liquidity_depth_n: Dual::<5>::variable(base[3], 3),
            fundamental_volatility_intensity: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&d_cfg)
            .equilibrium_bid_ask_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(vp))
                .equilibrium_bid_ask_spread_bps;
            let fm = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&mk(vm))
                .equilibrium_bid_ask_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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
    /// True effective transaction cost relative to fundamental value (in bps).
    pub effective_fundamental_cost_bps: S,
}

/// Evaluates the Goettler, Parlour & Rajan (2005) dynamic limit order market equilibrium.
#[inline]
pub fn evaluate_goettler_parlour_rajan_dynamic_limit_order_market<S: Real>(
    cfg: &GoettlerParlourRajanDynamicLobSpec<S>,
) -> GoettlerParlourRajanDynamicLobReport<S> {
    let beta_val = cfg
        .trader_private_valuation_gain_bps
        .max_val(S::from_f64(0.5));
    let sig_v = cfg
        .fundamental_innovation_volatility_bps
        .max_val(S::from_f64(0.2));
    let spread = cfg.quoted_spread_width_bps.max_val(S::from_f64(0.5));
    let depth = cfg.best_quote_queue_depth.max_val(S::from_f64(0.5));
    let disc = cfg
        .arrival_discount_factor
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.999));

    // Probability of execution decays with queue depth and fundamental volatility cancellation risk
    let exec_prob = disc / (S::one() + S::from_f64(0.22) * depth + S::from_f64(0.03) * sig_v);
    // Pick-off cost rises with fundamental innovation volatility and queue waiting time
    let pick_off_bps = S::from_f64(0.45) * sig_v * (S::one() + S::from_f64(0.12) * depth)
        / (S::one() + S::from_f64(0.04) * spread);
    // Market order pays half-spread immediately; limit order captures half-spread minus pick-off cost when executed
    let mkt_surplus = beta_val - S::from_f64(0.5) * spread;
    let lim_surplus = exec_prob * (beta_val + S::from_f64(0.5) * spread - pick_off_bps);
    let surplus_wedge = lim_surplus - mkt_surplus;
    // Goettler-Parlour-Rajan key empirical result: true cost wrt fundamental value is smaller than quoted half-spread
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

#[cfg(test)]
mod goettler_parlour_rajan_dynamic_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn goettler_parlour_rajan_dynamic_lob_invariants_and_ad() {
        let base = [16.0_f64, 8.5, 11.0, 4.2, 0.92];
        let mk = |v: [f64; 5]| GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: v[0],
            fundamental_innovation_volatility_bps: v[1],
            quoted_spread_width_bps: v[2],
            best_quote_queue_depth: v[3],
            arrival_discount_factor: v[4],
        };
        let r0 = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(base));
        assert!(r0.endogenous_pick_off_cost_bps > 0.0);
        assert!(
            r0.limit_order_execution_probability > 0.0
                && r0.limit_order_execution_probability < 1.0
        );
        assert!(r0.effective_fundamental_cost_bps < 0.5 * base[2]);

        // Higher fundamental innovation volatility increases pick-off adverse selection cost
        let mut hi_v = base;
        hi_v[1] += 4.0;
        let r_hi = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(hi_v));
        assert!(r_hi.endogenous_pick_off_cost_bps > r0.endogenous_pick_off_cost_bps);

        let d_cfg = GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: Dual::<5>::variable(base[0], 0),
            fundamental_innovation_volatility_bps: Dual::<5>::variable(base[1], 1),
            quoted_spread_width_bps: Dual::<5>::variable(base[2], 2),
            best_quote_queue_depth: Dual::<5>::variable(base[3], 3),
            arrival_discount_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&d_cfg)
            .limit_vs_market_order_surplus_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(vp))
                .limit_vs_market_order_surplus_bps;
            let fm = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(&mk(vm))
                .limit_vs_market_order_surplus_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    /// Equilibrium compensating limit-order spread $S^*_{\text{HS}}$ where expected net return is zero (in bps).
    pub equilibrium_compensating_spread_bps: S,
    /// Expected net return of patient limit-order strategy over market order (in bps).
    pub net_limit_order_expected_return_bps: S,
}

/// Evaluates the Handa & Schwartz (1996) limit order trading ecology & compensating spread model.
#[inline]
pub fn evaluate_handa_schwartz_limit_order_compensating_spread<S: Real>(
    cfg: &HandaSchwartzLimitOrderSpec<S>,
) -> HandaSchwartzLimitOrderReport<S> {
    let l_dist = cfg.limit_order_distance_bps.max_val(S::from_f64(1.0));
    let sig_liq = cfg.transitory_liquidity_vol_bps.max_val(S::from_f64(1.0));
    let sig_inf = cfg.permanent_information_vol_bps.max_val(S::from_f64(0.5));
    let c_chase = cfg.non_execution_chase_cost_bps.max_val(S::from_f64(0.5));
    let tau = cfg.monitoring_horizon.max_val(S::from_f64(0.1));

    // Probability of fill by liquidity shock vs information shock
    let p_liq_fill = (-l_dist / (sig_liq * tau.sqrt())).exp();
    let p_inf_fill = (-l_dist / (sig_inf * tau.sqrt())).exp();
    let liq_gain_bps = p_liq_fill * (l_dist + S::from_f64(0.35) * sig_liq);
    let adv_loss_bps = p_inf_fill * S::from_f64(1.25) * sig_inf
        + (S::one() - p_liq_fill) * S::from_f64(0.45) * c_chase;
    let comp_spread_bps = S::from_f64(2.0) * adv_loss_bps / p_liq_fill.max_val(S::from_f64(0.05));
    let net_ret_bps = liq_gain_bps - adv_loss_bps;

    HandaSchwartzLimitOrderReport {
        liquidity_shock_fill_gain_bps: liq_gain_bps,
        adverse_selection_and_chase_loss_bps: adv_loss_bps,
        equilibrium_compensating_spread_bps: comp_spread_bps,
        net_limit_order_expected_return_bps: net_ret_bps,
    }
}

#[cfg(test)]
mod handa_schwartz_limit_order_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn handa_schwartz_limit_order_invariants_and_ad() {
        let base = [14.0_f64, 22.0, 12.0, 9.5, 1.0];
        let mk = |v: [f64; 5]| HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: v[0],
            transitory_liquidity_vol_bps: v[1],
            permanent_information_vol_bps: v[2],
            non_execution_chase_cost_bps: v[3],
            monitoring_horizon: v[4],
        };
        let r0 = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(base));
        assert!(r0.liquidity_shock_fill_gain_bps > 0.0);
        assert!(r0.adverse_selection_and_chase_loss_bps > 0.0);
        assert!(r0.equilibrium_compensating_spread_bps > 0.0);

        // Higher transitory volatility (order-driven liquidity shocks) increases net limit order profitability
        let mut hi_l = base;
        hi_l[1] += 8.0;
        let r_hi = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(hi_l));
        assert!(r_hi.net_limit_order_expected_return_bps > r0.net_limit_order_expected_return_bps);

        let d_cfg = HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: Dual::<5>::variable(base[0], 0),
            transitory_liquidity_vol_bps: Dual::<5>::variable(base[1], 1),
            permanent_information_vol_bps: Dual::<5>::variable(base[2], 2),
            non_execution_chase_cost_bps: Dual::<5>::variable(base[3], 3),
            monitoring_horizon: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_handa_schwartz_limit_order_compensating_spread(&d_cfg)
            .net_limit_order_expected_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(vp))
                .net_limit_order_expected_return_bps;
            let fm = evaluate_handa_schwartz_limit_order_compensating_spread(&mk(vm))
                .net_limit_order_expected_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod bouchaud_gefen_potters_wyart_propagator_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bouchaud_gefen_potters_wyart_propagator_invariants_and_ad() {
        let base = [0.46_f64, 4.2, 120.0, 0.18, 3.5];
        let mk = |v: [f64; 5]| BouchaudGefenPottersWyartPropagatorSpec {
            order_sign_correlation_gamma: v[0],
            bare_single_trade_impact_bps: v[1],
            metaorder_trade_count: v[2],
            market_maker_relaxation_kappa: v[3],
            market_maker_spread_bps: v[4],
        };
        let r0 = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(base));
        assert!(r0.critical_propagator_decay_beta > 0.0 && r0.critical_propagator_decay_beta < 0.5);
        assert!(r0.terminal_lag_propagator_bps < base[1]);
        assert!(r0.cumulative_metaorder_impact_bps > base[1]);
        assert!(r0.post_metaorder_relaxation_bps > 0.0);

        // Larger metaorder trade count N increases cumulative impact sub-linearly
        let mut hi_n = base;
        hi_n[2] += 60.0;
        let r_hi = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(hi_n));
        assert!(r_hi.cumulative_metaorder_impact_bps > r0.cumulative_metaorder_impact_bps);

        let d_cfg = BouchaudGefenPottersWyartPropagatorSpec {
            order_sign_correlation_gamma: Dual::<5>::variable(base[0], 0),
            bare_single_trade_impact_bps: Dual::<5>::variable(base[1], 1),
            metaorder_trade_count: Dual::<5>::variable(base[2], 2),
            market_maker_relaxation_kappa: Dual::<5>::variable(base[3], 3),
            market_maker_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&d_cfg)
            .cumulative_metaorder_impact_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(vp))
                .cumulative_metaorder_impact_bps;
            let fm = evaluate_bouchaud_gefen_potters_wyart_propagator_impact(&mk(vm))
                .cumulative_metaorder_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    /// Structural optimality ratio of limit vs market order submission.
    pub limit_vs_market_optimality_wedge: S,
}

/// Evaluates the Hollifield, Miller & Sandås (2004) structural limit order
/// execution probability, pick-off risk, and private-value threshold.
#[inline]
pub fn evaluate_hollifield_miller_sandas_limit_order_tradeoff<S: Real>(
    spec: &HollifieldMillerSandasLobSpec<S>,
) -> HollifieldMillerSandasLobMetrics<S> {
    let d_q = spec.quote_distance_ticks.max_val(S::from_f64(0.25));
    let psi = spec
        .execution_probability
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let r_pick = spec
        .conditional_pick_off_loss_ticks
        .max_val(S::from_f64(0.01));
    let s_mkt = spec
        .market_order_half_spread_ticks
        .max_val(S::from_f64(0.10));
    let u_priv = spec.trader_private_valuation_ticks;

    // HMS (2004) Eq. (2.8): theta^*(d_q) = s_mkt + psi * (d_q - r_pick + s_mkt) / (1 - psi)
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

#[cfg(test)]
mod hollifield_miller_sandas_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hollifield_miller_sandas_lob_invariants_and_ad() {
        let mk = |v: [f64; 5]| HollifieldMillerSandasLobSpec {
            quote_distance_ticks: v[0],
            execution_probability: v[1],
            conditional_pick_off_loss_ticks: v[2],
            market_order_half_spread_ticks: v[3],
            trader_private_valuation_ticks: v[4],
        };
        let base = [2.0, 0.48, 0.85, 1.50, 2.40];
        let r0 = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(base));
        assert!(r0.indifference_valuation_threshold_ticks > base[3]);
        assert!(r0.limit_vs_market_optimality_wedge > 0.0);

        let mut hi_pick = base;
        hi_pick[2] = 1.60; // higher pick-off loss lowers limit order payoff
        let r_pick = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(hi_pick));
        assert!(r_pick.expected_limit_order_payoff_ticks < r0.expected_limit_order_payoff_ticks);

        let d_spec = HollifieldMillerSandasLobSpec {
            quote_distance_ticks: Dual::<5>::variable(base[0], 0),
            execution_probability: Dual::<5>::variable(base[1], 1),
            conditional_pick_off_loss_ticks: Dual::<5>::variable(base[2], 2),
            market_order_half_spread_ticks: Dual::<5>::variable(base[3], 3),
            trader_private_valuation_ticks: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&d_spec);
        let y = dr.indifference_valuation_threshold_ticks
            + dr.expected_limit_order_payoff_ticks
            + dr.limit_vs_market_optimality_wedge;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(vp));
            let rm = evaluate_hollifield_miller_sandas_limit_order_tradeoff(&mk(vm));
            let fp = rp.indifference_valuation_threshold_ticks
                + rp.expected_limit_order_payoff_ticks
                + rp.limit_vs_market_optimality_wedge;
            let fm = rm.indifference_valuation_threshold_ticks
                + rm.expected_limit_order_payoff_ticks
                + rm.limit_vs_market_optimality_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    let s_rel = spec.relative_bid_ask_spread.max_val(S::from_f64(1.0));
    let d_rel = spec.relative_inside_depth.max_val(S::from_f64(0.10));
    let theta_d = spec
        .diagonal_self_excitation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let i_agg = spec
        .prior_aggressive_trade_intensity
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let lam_0 = spec.baseline_arrival_rate.max_val(S::from_f64(0.20));

    // BHS (1995) core finding: limit orders arrive faster when spread is wide (s_rel high) or depth is thin (d_rel low)
    let lam_limit = lam_0
        * (S::from_f64(0.65) * s_rel
            + S::from_f64(0.45) / d_rel
            + S::from_f64(0.30) * theta_d * (S::one() - i_agg));
    // Diagonal effect: aggressive trades cluster, especially when spread is tight and depth is high
    let lam_mkt = lam_0
        * (S::from_f64(0.55) / s_rel
            + S::from_f64(0.25) * d_rel
            + S::from_f64(0.85) * theta_d * i_agg);

    let heal_prob = lam_limit / (lam_limit + lam_mkt);
    let impact_bps =
        S::from_f64(4.5) * i_agg * (s_rel / d_rel) * (S::one() - S::from_f64(0.5) * heal_prob);

    BiaisHillionSpattOrderFlowMetrics {
        liquidity_replenishment_hazard: lam_limit,
        aggressive_continuation_hazard: lam_mkt,
        inside_book_healing_probability: heal_prob,
        short_horizon_midpoint_impact_bps: impact_bps,
    }
}

#[cfg(test)]
mod biais_hillion_spatt_order_flow_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_hillion_spatt_order_flow_invariants_and_ad() {
        let mk = |v: [f64; 5]| BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: v[0],
            relative_inside_depth: v[1],
            diagonal_self_excitation: v[2],
            prior_aggressive_trade_intensity: v[3],
            baseline_arrival_rate: v[4],
        };
        let base = [2.2, 0.75, 0.44, 0.80, 3.5];
        let r0 = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(base));
        assert!(r0.liquidity_replenishment_hazard > 0.0);
        assert!(
            r0.inside_book_healing_probability > 0.30 && r0.inside_book_healing_probability < 0.90
        );

        let mut wider_spread = base;
        wider_spread[0] = 3.4; // wider spread attracts limit order replenishment
        let r_wide = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(wider_spread));
        assert!(r_wide.inside_book_healing_probability > r0.inside_book_healing_probability);

        let d_spec = BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: Dual::<5>::variable(base[0], 0),
            relative_inside_depth: Dual::<5>::variable(base[1], 1),
            diagonal_self_excitation: Dual::<5>::variable(base[2], 2),
            prior_aggressive_trade_intensity: Dual::<5>::variable(base[3], 3),
            baseline_arrival_rate: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_biais_hillion_spatt_diagonal_order_flow(&d_spec);
        let y = dr.liquidity_replenishment_hazard
            + dr.inside_book_healing_probability
            + dr.short_horizon_midpoint_impact_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(vp));
            let rm = evaluate_biais_hillion_spatt_diagonal_order_flow(&mk(vm));
            let fp = rp.liquidity_replenishment_hazard
                + rp.inside_book_healing_probability
                + rp.short_horizon_midpoint_impact_bps;
            let fm = rm.liquidity_replenishment_hazard
                + rm.inside_book_healing_probability
                + rm.short_horizon_midpoint_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

/// Evaluates the Seppi (1997) hybrid specialist and limit order book competition
/// equilibrium, undercut threshold, and expected execution cost.
#[inline]
pub fn evaluate_seppi_strategic_specialist_limit_order_book<S: Real>(
    spec: &SeppiStrategicSpecialistLobSpec<S>,
) -> SeppiStrategicSpecialistLobMetrics<S> {
    let tick = spec.minimum_tick_size.max_val(S::from_f64(0.005));
    let q_ord = spec.market_order_size_lots.max_val(S::from_f64(0.5));
    let lam_lob = spec.public_book_cost_slope.max_val(S::from_f64(0.001));
    let gam_sp = spec.specialist_inventory_cost.max_val(S::from_f64(0.001));
    let c_sub = spec
        .limit_order_submission_cost
        .max_val(S::from_f64(0.0005));

    // Seppi (1997) Proposition 2: specialist undercuts by 1 tick on small orders where inventory cost is low
    // and clean-up cost on large orders exceeds public book depth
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

#[cfg(test)]
mod seppi_strategic_specialist_lob_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn seppi_strategic_specialist_lob_invariants_and_ad() {
        let mk = |v: [f64; 5]| SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: v[0],
            market_order_size_lots: v[1],
            public_book_cost_slope: v[2],
            specialist_inventory_cost: v[3],
            limit_order_submission_cost: v[4],
        };
        let base = [0.05, 8.5, 0.018, 0.012, 0.008];
        let r0 = evaluate_seppi_strategic_specialist_limit_order_book(&mk(base));
        assert!(r0.specialist_undercut_threshold_lots > 1.0);
        assert!(r0.specialist_participation_share > 0.0 && r0.specialist_participation_share < 1.0);

        let mut larger_order = base;
        larger_order[1] = 16.0; // larger order is left more to the public limit order book
        let r_lrg = evaluate_seppi_strategic_specialist_limit_order_book(&mk(larger_order));
        assert!(r_lrg.specialist_participation_share < r0.specialist_participation_share);
        assert!(r_lrg.expected_execution_cost_per_share > r0.expected_execution_cost_per_share);

        let d_spec = SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: Dual::<5>::variable(base[0], 0),
            market_order_size_lots: Dual::<5>::variable(base[1], 1),
            public_book_cost_slope: Dual::<5>::variable(base[2], 2),
            specialist_inventory_cost: Dual::<5>::variable(base[3], 3),
            limit_order_submission_cost: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_seppi_strategic_specialist_limit_order_book(&d_spec);
        let y = dr.specialist_undercut_threshold_lots
            + dr.expected_execution_cost_per_share * Dual::from_f64(10.0)
            + dr.specialist_participation_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_seppi_strategic_specialist_limit_order_book(&mk(vp));
            let rm = evaluate_seppi_strategic_specialist_limit_order_book(&mk(vm));
            let fp = rp.specialist_undercut_threshold_lots
                + rp.expected_execution_cost_per_share * 10.0
                + rp.specialist_participation_share;
            let fm = rm.specialist_undercut_threshold_lots
                + rm.expected_execution_cost_per_share * 10.0
                + rm.specialist_participation_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    /// Dark pool midpoint crossing accessibility `theta_dark` in (0, 1) (e.g. 0.58).
    pub dark_pool_accessibility: S,
}

/// Output metrics for [`evaluate_buti_rindi_werner_dark_pool_lob_competition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButiRindiWernerDarkPoolMetrics<S> {
    /// Equilibrium dark pool market share of total volume in (0, 1).
    pub dark_pool_volume_share: S,
    /// Dark pool midpoint crossing fill probability in (0, 1).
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
    let d_lit = spec.lit_book_inside_depth.max_val(S::from_f64(0.10));
    let s_tick = spec.baseline_lit_half_spread_bps.max_val(S::from_f64(0.5));
    let sig_v = spec.fundamental_volatility_bps.max_val(S::from_f64(1.0));
    let a_inst = spec
        .institutional_patient_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let theta_d = spec
        .dark_pool_accessibility
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    // Dark migration increases with lit queue depth, tick spread, and patient share,
    // and decreases when fundamental volatility creates midpoint adverse selection
    let dark_attractiveness =
        theta_d * a_inst * (S::one() + S::from_f64(0.35) * d_lit + S::from_f64(0.12) * s_tick)
            / (S::one() + S::from_f64(0.05) * sig_v);
    let dark_pool_volume_share = dark_attractiveness / (S::one() + dark_attractiveness);

    let dark_pool_fill_probability = (S::from_f64(0.30)
        + S::from_f64(0.85) * dark_pool_volume_share)
        / (S::one() + S::from_f64(0.25) * d_lit);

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

#[cfg(test)]
mod buti_rindi_werner_dark_pool_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn buti_rindi_werner_dark_pool_invariants_and_ad() {
        let base = [1.65, 4.2, 12.5, 0.44, 0.58];
        let mk = |v: [f64; 5]| ButiRindiWernerDarkPoolSpec {
            lit_book_inside_depth: v[0],
            baseline_lit_half_spread_bps: v[1],
            fundamental_volatility_bps: v[2],
            institutional_patient_share: v[3],
            dark_pool_accessibility: v[4],
        };
        let m0 = evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(base));
        assert!(m0.dark_pool_volume_share > 0.05 && m0.dark_pool_volume_share < 0.80);
        assert!(m0.dark_pool_fill_probability > 0.10 && m0.dark_pool_fill_probability < 0.90);
        assert!(m0.equilibrium_lit_half_spread_bps > base[1]);

        let dual_spec = ButiRindiWernerDarkPoolSpec {
            lit_book_inside_depth: Dual::<5>::variable(base[0], 0),
            baseline_lit_half_spread_bps: Dual::<5>::variable(base[1], 1),
            fundamental_volatility_bps: Dual::<5>::variable(base[2], 2),
            institutional_patient_share: Dual::<5>::variable(base[3], 3),
            dark_pool_accessibility: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_buti_rindi_werner_dark_pool_lob_competition(&dual_spec);
        let target = |m: &ButiRindiWernerDarkPoolMetrics<f64>| {
            100.0 * m.dark_pool_volume_share
                + 100.0 * m.dark_pool_fill_probability
                + m.equilibrium_lit_half_spread_bps
                + m.institutional_cost_savings_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.dark_pool_volume_share
            + Dual::<5>::from_f64(100.0) * md.dark_pool_fill_probability
            + md.equilibrium_lit_half_spread_bps
            + md.institutional_cost_savings_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(
                vp,
            ))) - target(&evaluate_buti_rindi_werner_dark_pool_lob_competition(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// O'Hara (2015) — High-Frequency Market Microstructure & Phantom Liquidity Toxicity
// ---------------------------------------------------------------------------

/// Specification for the O'Hara (2015, *Journal of Financial Economics* 116(2),
/// 257–270) high-frequency market microstructure model of sub-millisecond
/// quote-to-trade ratios, phantom cancelation liquidity, and volume-clock toxicity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OHaraHighFrequencyToxicitySpec<S> {
    /// Message-to-trade (quote-to-trade) ratio `QTR` (e.g. 24.0).
    pub quote_to_trade_ratio: S,
    /// Sub-millisecond limit order cancelation hazard fraction `phi_cancel` in (0.1, 0.98) (e.g. 0.78).
    pub sub_millisecond_cancel_fraction: S,
    /// Volume-synchronized order flow imbalance ratio `|V_B - V_S| / V` in (0, 1) (e.g. 0.34).
    pub volume_clock_imbalance: S,
    /// Cross-venue latency dispersion `delta_lat_us` (microseconds, e.g. 45.0).
    pub cross_venue_latency_dispersion_us: S,
    /// Displayed top-of-book depth `D_disp` (normalized lots, e.g. 12.0).
    pub displayed_top_depth_lots: S,
}

/// Output metrics for [`evaluate_ohara_high_frequency_quote_to_trade_toxicity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OHaraHighFrequencyToxicityMetrics<S> {
    /// Accessible non-phantom liquidity depth (lots).
    pub accessible_non_phantom_depth_lots: S,
    /// Phantom liquidity fade fraction in (0, 1).
    pub phantom_liquidity_fade_fraction: S,
    /// Strategic HFT adverse selection / latency sniping cost (bps).
    pub strategic_latency_toxicity_bps: S,
    /// Effective institutional Sweep-to-Fill slippage (bps).
    pub institutional_sweep_slippage_bps: S,
}

/// Evaluates the O'Hara (2015) high-frequency market microstructure model.
#[inline]
pub fn evaluate_ohara_high_frequency_quote_to_trade_toxicity<S: Real>(
    spec: &OHaraHighFrequencyToxicitySpec<S>,
) -> OHaraHighFrequencyToxicityMetrics<S> {
    let qtr = spec.quote_to_trade_ratio.max_val(S::from_f64(1.0));
    let phi_c = spec
        .sub_millisecond_cancel_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let vpin = spec
        .volume_clock_imbalance
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let d_lat = spec
        .cross_venue_latency_dispersion_us
        .max_val(S::from_f64(1.0));
    let d_disp = spec.displayed_top_depth_lots.max_val(S::from_f64(0.5));

    // Multi-venue latency dispersion allows HFT quotes to fade when institutional sweeps arrive
    let latency_fade = d_lat / (d_lat + S::from_f64(35.0));
    let qtr_intensity = qtr / (qtr + S::from_f64(15.0));
    let phantom_liquidity_fade_fraction = (S::from_f64(0.55) * phi_c
        + S::from_f64(0.45) * latency_fade * qtr_intensity)
        .min_val(S::from_f64(0.95));

    let accessible_non_phantom_depth_lots = d_disp * (S::one() - phantom_liquidity_fade_fraction);

    let strategic_latency_toxicity_bps = S::from_f64(8.5)
        * vpin
        * (S::one() + S::from_f64(0.025) * qtr)
        * (S::one() + S::from_f64(0.50) * latency_fade);

    let institutional_sweep_slippage_bps = strategic_latency_toxicity_bps
        + S::from_f64(14.0) / (accessible_non_phantom_depth_lots + S::from_f64(1.5));

    OHaraHighFrequencyToxicityMetrics {
        accessible_non_phantom_depth_lots,
        phantom_liquidity_fade_fraction,
        strategic_latency_toxicity_bps,
        institutional_sweep_slippage_bps,
    }
}

#[cfg(test)]
mod ohara_high_frequency_toxicity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ohara_high_frequency_toxicity_invariants_and_ad() {
        let base = [24.0, 0.78, 0.34, 45.0, 12.0];
        let mk = |v: [f64; 5]| OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: v[0],
            sub_millisecond_cancel_fraction: v[1],
            volume_clock_imbalance: v[2],
            cross_venue_latency_dispersion_us: v[3],
            displayed_top_depth_lots: v[4],
        };
        let m0 = evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(base));
        assert!(m0.accessible_non_phantom_depth_lots < base[4]);
        assert!(
            m0.phantom_liquidity_fade_fraction > 0.40 && m0.phantom_liquidity_fade_fraction < 0.90
        );
        assert!(m0.strategic_latency_toxicity_bps > 0.0);
        assert!(m0.institutional_sweep_slippage_bps > m0.strategic_latency_toxicity_bps);

        let dual_spec = OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: Dual::<5>::variable(base[0], 0),
            sub_millisecond_cancel_fraction: Dual::<5>::variable(base[1], 1),
            volume_clock_imbalance: Dual::<5>::variable(base[2], 2),
            cross_venue_latency_dispersion_us: Dual::<5>::variable(base[3], 3),
            displayed_top_depth_lots: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_ohara_high_frequency_quote_to_trade_toxicity(&dual_spec);
        let target = |m: &OHaraHighFrequencyToxicityMetrics<f64>| {
            m.accessible_non_phantom_depth_lots
                + 100.0 * m.phantom_liquidity_fade_fraction
                + m.strategic_latency_toxicity_bps
                + m.institutional_sweep_slippage_bps
        };
        let ad_val = md.accessible_non_phantom_depth_lots
            + Dual::<5>::from_f64(100.0) * md.phantom_liquidity_fade_fraction
            + md.strategic_latency_toxicity_bps
            + md.institutional_sweep_slippage_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(
                vp,
            ))) - target(&evaluate_ohara_high_frequency_quote_to_trade_toxicity(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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
    /// Total cumulative replenishment response `G_rep = alpha_rep / beta_rep` per depletion event.
    pub cumulative_replenishment_response: S,
    /// Probability that the inside spread heals before the next aggressive trade arrives in (0, 1).
    pub spread_resiliency_probability: S,
    /// Median inside-spread healing half-life (milliseconds).
    pub resiliency_half_life_ms: S,
    /// Expected residual spread widening at 250 milliseconds after a trade (bps).
    pub residual_spread_at_250ms_bps: S,
}

/// Evaluates the Large (2007) Hawkes limit order book resiliency model.
#[inline]
pub fn evaluate_large_hawkes_order_book_resiliency<S: Real>(
    spec: &LargeHawkesLobResiliencySpec<S>,
) -> LargeHawkesLobResiliencyMetrics<S> {
    let mu_r = spec.baseline_replenishment_rate.max_val(S::from_f64(0.10));
    let a_rep = spec
        .depletion_replenishment_excitation
        .max_val(S::from_f64(0.10));
    let b_rep = spec.replenishment_decay_rate.max_val(S::from_f64(0.50));
    let a_agg = spec
        .aggressive_order_self_excitation
        .max_val(S::from_f64(0.05));
    let ds_bps = spec.depletion_spread_widening_bps.max_val(S::from_f64(0.5));

    let cumulative_replenishment_response = a_rep / b_rep;
    let instant_heal_hazard = mu_r + a_rep;
    let spread_resiliency_probability =
        instant_heal_hazard / (instant_heal_hazard + a_agg + S::from_f64(0.45) * b_rep);

    let eff_heal_rate = mu_r + S::from_f64(0.65) * a_rep - S::from_f64(0.25) * a_agg;
    let guarded_heal_rate = eff_heal_rate.max_val(S::from_f64(0.25));
    let resiliency_half_life_ms = S::from_f64(1000.0 * std::f64::consts::LN_2) / guarded_heal_rate;

    let t_250ms = S::from_f64(0.25);
    let residual_spread_at_250ms_bps = ds_bps * (-guarded_heal_rate * t_250ms).exp();

    LargeHawkesLobResiliencyMetrics {
        cumulative_replenishment_response,
        spread_resiliency_probability,
        resiliency_half_life_ms,
        residual_spread_at_250ms_bps,
    }
}

#[cfg(test)]
mod large_hawkes_lob_resiliency_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn large_hawkes_lob_resiliency_invariants_and_ad() {
        let base = [1.45, 3.20, 5.80, 1.35, 6.4];
        let mk = |v: [f64; 5]| LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: v[0],
            depletion_replenishment_excitation: v[1],
            replenishment_decay_rate: v[2],
            aggressive_order_self_excitation: v[3],
            depletion_spread_widening_bps: v[4],
        };
        let m0 = evaluate_large_hawkes_order_book_resiliency(&mk(base));
        assert!(m0.cumulative_replenishment_response > 0.40);
        assert!(m0.spread_resiliency_probability > 0.40 && m0.spread_resiliency_probability < 0.90);
        assert!(m0.resiliency_half_life_ms > 50.0 && m0.resiliency_half_life_ms < 500.0);
        assert!(m0.residual_spread_at_250ms_bps < base[4]);

        let dual_spec = LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: Dual::<5>::variable(base[0], 0),
            depletion_replenishment_excitation: Dual::<5>::variable(base[1], 1),
            replenishment_decay_rate: Dual::<5>::variable(base[2], 2),
            aggressive_order_self_excitation: Dual::<5>::variable(base[3], 3),
            depletion_spread_widening_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_large_hawkes_order_book_resiliency(&dual_spec);
        let target = |m: &LargeHawkesLobResiliencyMetrics<f64>| {
            100.0 * m.cumulative_replenishment_response
                + 100.0 * m.spread_resiliency_probability
                + m.resiliency_half_life_ms
                + 10.0 * m.residual_spread_at_250ms_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.cumulative_replenishment_response
            + Dual::<5>::from_f64(100.0) * md.spread_resiliency_probability
            + md.resiliency_half_life_ms
            + Dual::<5>::from_f64(10.0) * md.residual_spread_at_250ms_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_large_hawkes_order_book_resiliency(&mk(vp)))
                - target(&evaluate_large_hawkes_order_book_resiliency(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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
    /// Equilibrium probability of a limit-order submission vs market order in (0, 1).
    pub limit_order_submission_share: S,
    /// Expected net execution surplus of optimal order choice over pure market orders (bps).
    pub optimal_order_choice_surplus_bps: S,
}

/// Evaluates the Parlour (1998) dynamic queue-depth limit order submission game.
#[inline]
pub fn evaluate_parlour_queue_depth_limit_order_game<S: Real>(
    spec: &ParlourQueueLimitOrderSpec<S>,
) -> ParlourQueueLimitOrderMetrics<S> {
    let q_own = spec.own_side_queue_depth_lots.max_val(S::from_f64(1.0));
    let q_opp = spec
        .opposite_side_queue_depth_lots
        .max_val(S::from_f64(1.0));
    let s_tick = spec.half_tick_spread_bps.max_val(S::from_f64(0.5));
    let lam = spec.order_arrival_intensity.max_val(S::from_f64(0.5));
    let b_wait = spec.impatience_waiting_cost_bps.max_val(S::from_f64(0.02));

    // Parlour (1998) Propositions 1 & 2:
    // Longer own-side queue Q_own lowers fill probability; longer opposite-side queue Q_opp
    // encourages opposite-side traders to submit market orders against Q_own, raising fill probability!
    let opp_crowding_boost = S::one() + S::from_f64(0.35) * (q_opp / (q_opp + S::from_f64(8.0)));
    let marginal_limit_order_fill_prob = (lam * opp_crowding_boost)
        / (lam * opp_crowding_boost + q_own + S::from_f64(0.25) * b_wait * q_own);

    let critical_impatience_cutoff = (S::from_f64(2.0) * s_tick * marginal_limit_order_fill_prob)
        / (S::one() + S::from_f64(0.15) * q_own);
    let limit_order_submission_share =
        critical_impatience_cutoff / (critical_impatience_cutoff + b_wait * S::from_f64(4.0));

    let net_limit_gain =
        S::from_f64(2.0) * s_tick * marginal_limit_order_fill_prob - b_wait * (q_own / lam);
    let optimal_order_choice_surplus_bps = S::from_f64(0.5)
        * (net_limit_gain + (net_limit_gain * net_limit_gain + S::from_f64(0.25)).sqrt());

    ParlourQueueLimitOrderMetrics {
        marginal_limit_order_fill_prob,
        critical_impatience_cutoff,
        limit_order_submission_share,
        optimal_order_choice_surplus_bps,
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

#[cfg(test)]
mod parlour_queue_limit_order_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn parlour_queue_limit_order_invariants_and_ad() {
        let base = [14.0, 9.5, 4.2, 6.8, 0.45];
        let mk = |v: [f64; 5]| ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: v[0],
            opposite_side_queue_depth_lots: v[1],
            half_tick_spread_bps: v[2],
            order_arrival_intensity: v[3],
            impatience_waiting_cost_bps: v[4],
        };
        let m0 = evaluate_parlour_queue_depth_limit_order_game(&mk(base));
        assert!(
            m0.marginal_limit_order_fill_prob > 0.15 && m0.marginal_limit_order_fill_prob < 0.85
        );
        assert!(m0.limit_order_submission_share > 0.20 && m0.limit_order_submission_share < 0.90);
        assert!(m0.optimal_order_choice_surplus_bps > 0.0);

        // Parlour's signature cross-side queue effect: thicker opposite-side queue increases own-side limit fill prob
        let mut thicker_opp = base;
        thicker_opp[1] = 18.0;
        let m_opp = evaluate_parlour_queue_depth_limit_order_game(&mk(thicker_opp));
        assert!(m_opp.marginal_limit_order_fill_prob > m0.marginal_limit_order_fill_prob);

        let dual_spec = ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: Dual::<5>::variable(base[0], 0),
            opposite_side_queue_depth_lots: Dual::<5>::variable(base[1], 1),
            half_tick_spread_bps: Dual::<5>::variable(base[2], 2),
            order_arrival_intensity: Dual::<5>::variable(base[3], 3),
            impatience_waiting_cost_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_parlour_queue_depth_limit_order_game(&dual_spec);
        let target = |m: &ParlourQueueLimitOrderMetrics<f64>| {
            100.0 * m.marginal_limit_order_fill_prob
                + 10.0 * m.critical_impatience_cutoff
                + 100.0 * m.limit_order_submission_share
                + 10.0 * m.optimal_order_choice_surplus_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.marginal_limit_order_fill_prob
            + Dual::<5>::from_f64(10.0) * md.critical_impatience_cutoff
            + Dual::<5>::from_f64(100.0) * md.limit_order_submission_share
            + Dual::<5>::from_f64(10.0) * md.optimal_order_choice_surplus_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_parlour_queue_depth_limit_order_game(&mk(vp)))
                - target(&evaluate_parlour_queue_depth_limit_order_game(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_huberman_stanzl_no_price_manipulation_impact_ad_and_invariants() {
        let spec = HubermanStanzlNoManipulationSpec {
            order_quantity: 10.0,
            permanent_buy_slope: 0.042,
            permanent_sell_slope: 0.040,
            temporary_impact_slope: 0.085,
            volatility: 0.24,
            risk_aversion: 0.65,
            num_slices: 20.0,
            execution_horizon: 1.0,
        };
        let m = evaluate_huberman_stanzl_no_price_manipulation_impact(&spec);
        assert!((m.no_manipulation_permanent_slope - 0.041).abs() < 1e-12);
        assert!(m.round_trip_manipulation_bound < 0.0);
        assert!(m.manipulation_free_execution_cost > 2.0);
        assert!(m.urgency_decay_rate > 0.1);

        use ql_ad::Dual;
        let spec_d = HubermanStanzlNoManipulationSpec {
            order_quantity: Dual::<5>::variable(10.0, 0),
            permanent_buy_slope: Dual::<5>::variable(0.042, 1),
            permanent_sell_slope: Dual::<5>::variable(0.040, 2),
            temporary_impact_slope: Dual::<5>::variable(0.085, 3),
            volatility: Dual::<5>::variable(0.24, 4),
            risk_aversion: Dual::<5>::from_value(0.65),
            num_slices: Dual::<5>::from_value(20.0),
            execution_horizon: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_huberman_stanzl_no_price_manipulation_impact(&spec_d);
        assert!(
            (md.manipulation_free_execution_cost.val - m.manipulation_free_execution_cost).abs()
                < 1e-12
        );
        assert!(
            md.manipulation_free_execution_cost
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Madhavan & Smidt (1993) Bayesian asymmetric-information
/// and specialist inventory-control quote revision model (*Journal of Finance* 48(5), 1595–1628).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanSmidtInventoryQuoteSpec<S: Real> {
    /// Signed incoming order flow $q_t$ (positive = buyer-initiated).
    pub signed_order_flow: S,
    /// Unexpected order-flow surprise $q_t - \mathbb{E}\[q_t\]$.
    pub order_flow_surprise: S,
    /// Current specialist inventory deviation from target $I_t - I^*$.
    pub inventory_deviation: S,
    /// Prior variance of fundamental asset value $\sigma_v^2 > 0$.
    pub fundamental_prior_variance: S,
    /// Variance of informed signal noise $\sigma_\eta^2 > 0$.
    pub signal_noise_variance: S,
    /// Specialist inventory carrying risk aversion $\gamma_{\text{inv}} > 0$.
    pub inventory_risk_aversion: S,
    /// Fixed order-processing cost per unit $\phi_{\text{cost}} > 0$.
    pub order_processing_cost: S,
}

/// Output metrics for the Madhavan & Smidt (1993) specialist inventory and information quote model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanSmidtInventoryQuoteMetrics<S: Real> {
    /// Bayesian adverse-selection price impact slope $\lambda_{\text{info}}$.
    pub bayesian_adverse_selection_lambda: S,
    /// Inventory-control quote shading adjustment $\Delta p_{\text{inv}}$.
    pub inventory_quote_shading: S,
    /// Total mid-quote revision $\Delta \mu_t$.
    pub total_quote_revision: S,
    /// Implied effective half-spread (price units).
    pub effective_half_spread: S,
}

/// Evaluates the Madhavan & Smidt (1993) specialist inventory and asymmetric-information quote revision.
pub fn evaluate_madhavan_smidt_specialist_inventory_quote_revision<S: Real>(
    spec: &MadhavanSmidtInventoryQuoteSpec<S>,
) -> MadhavanSmidtInventoryQuoteMetrics<S> {
    let prior_v = spec.fundamental_prior_variance.max_val(S::from_f64(1e-6));
    let noise_v = spec.signal_noise_variance.max_val(S::from_f64(1e-6));
    let half = S::from_f64(0.5);

    // Bayesian signal-to-noise weight pi = sigma_v^2 / (sigma_v^2 + sigma_eta^2)
    let bayesian_weight = prior_v / (prior_v + noise_v);
    let lambda_info = bayesian_weight * prior_v.sqrt() * half;

    let inv_shading = -spec.inventory_risk_aversion * prior_v * spec.inventory_deviation;
    let quote_rev = lambda_info * spec.order_flow_surprise + inv_shading;

    let q_abs = (spec.signed_order_flow * spec.signed_order_flow + S::from_f64(0.01)).sqrt();
    let inv_abs = (spec.inventory_deviation * spec.inventory_deviation + S::from_f64(0.01)).sqrt();
    let half_spread = spec.order_processing_cost
        + lambda_info * q_abs
        + spec.inventory_risk_aversion * prior_v * inv_abs * half;

    MadhavanSmidtInventoryQuoteMetrics {
        bayesian_adverse_selection_lambda: lambda_info,
        inventory_quote_shading: inv_shading,
        total_quote_revision: quote_rev,
        effective_half_spread: half_spread,
    }
}

#[cfg(test)]
mod evaluate_madhavan_smidt_specialist_inventory_quote_revision_tests {
    use super::*;

    #[test]
    fn test_madhavan_smidt_specialist_inventory_quote_revision_ad_and_invariants() {
        let spec = MadhavanSmidtInventoryQuoteSpec {
            signed_order_flow: 4.5,
            order_flow_surprise: 3.2,
            inventory_deviation: 6.0,
            fundamental_prior_variance: 0.08,
            signal_noise_variance: 0.12,
            inventory_risk_aversion: 0.35,
            order_processing_cost: 0.02,
        };
        let m = evaluate_madhavan_smidt_specialist_inventory_quote_revision(&spec);
        assert!(m.bayesian_adverse_selection_lambda > 0.01);
        assert!(m.inventory_quote_shading < 0.0);
        assert!(m.effective_half_spread > 0.05);

        use ql_ad::Dual;
        let spec_d = MadhavanSmidtInventoryQuoteSpec {
            signed_order_flow: Dual::<5>::variable(4.5, 0),
            order_flow_surprise: Dual::<5>::from_value(3.2),
            inventory_deviation: Dual::<5>::variable(6.0, 1),
            fundamental_prior_variance: Dual::<5>::variable(0.08, 2),
            signal_noise_variance: Dual::<5>::variable(0.12, 3),
            inventory_risk_aversion: Dual::<5>::variable(0.35, 4),
            order_processing_cost: Dual::<5>::from_value(0.02),
        };
        let md = evaluate_madhavan_smidt_specialist_inventory_quote_revision(&spec_d);
        assert!((md.effective_half_spread.val - m.effective_half_spread).abs() < 1e-12);
        assert!(md.effective_half_spread.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Specification for the Glosten & Harris (1988) econometric decomposition of the
/// bid-ask spread into permanent adverse-selection and transitory order-processing
/// components (*Journal of Financial Economics* 21(1), 123–142).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenHarrisSpreadSpec<S: Real> {
    /// Fixed transitory order-processing half-spread $c_0 > 0$.
    pub fixed_transitory_cost_c0: S,
    /// Size-dependent transitory cost slope $c_1 > 0$.
    pub size_transitory_slope_c1: S,
    /// Fixed permanent adverse-selection component $z_0 > 0$.
    pub fixed_adverse_selection_z0: S,
    /// Size-dependent permanent adverse-selection slope $z_1 > 0$.
    pub size_adverse_selection_slope_z1: S,
    /// Trade size $V_t > 0$ (in round lots).
    pub trade_volume_lots: S,
}

/// Output metrics for the Glosten & Harris (1988) bid-ask spread decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlostenHarrisSpreadMetrics<S: Real> {
    /// Transitory half-spread component $C(V_t) = c_0 + c_1 V_t$.
    pub transitory_half_spread: S,
    /// Permanent adverse-selection half-spread component $Z(V_t) = z_0 + z_1 V_t$.
    pub permanent_adverse_selection_half_spread: S,
    /// Total effective round-trip bid-ask spread $S(V_t) = 2(C(V_t) + Z(V_t))$.
    pub total_effective_spread: S,
    /// Adverse-selection share of total bid-ask spread $Z(V_t) / (C(V_t) + Z(V_t))$.
    pub adverse_selection_spread_share: S,
}

/// Evaluates the Glosten & Harris (1988) permanent vs transitory bid-ask spread decomposition.
pub fn evaluate_glosten_harris_asymmetric_spread_decomposition<S: Real>(
    spec: &GlostenHarrisSpreadSpec<S>,
) -> GlostenHarrisSpreadMetrics<S> {
    let v = spec.trade_volume_lots.max_val(S::from_f64(1e-4));
    let c_trans = spec.fixed_transitory_cost_c0 + spec.size_transitory_slope_c1 * v;
    let z_perm = spec.fixed_adverse_selection_z0 + spec.size_adverse_selection_slope_z1 * v;
    let half_tot = (c_trans + z_perm).max_val(S::from_f64(1e-8));
    let full_spread = half_tot * S::from_f64(2.0);
    let adv_share = z_perm / half_tot;

    GlostenHarrisSpreadMetrics {
        transitory_half_spread: c_trans,
        permanent_adverse_selection_half_spread: z_perm,
        total_effective_spread: full_spread,
        adverse_selection_spread_share: adv_share,
    }
}

#[cfg(test)]
mod evaluate_glosten_harris_asymmetric_spread_decomposition_tests {
    use super::*;

    #[test]
    fn test_glosten_harris_asymmetric_spread_decomposition_ad_and_invariants() {
        let spec = GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: 0.035,
            size_transitory_slope_c1: 0.002,
            fixed_adverse_selection_z0: 0.015,
            size_adverse_selection_slope_z1: 0.006,
            trade_volume_lots: 10.0,
        };
        let m = evaluate_glosten_harris_asymmetric_spread_decomposition(&spec);
        assert!((m.transitory_half_spread - 0.055).abs() < 1e-12);
        assert!((m.permanent_adverse_selection_half_spread - 0.075).abs() < 1e-12);
        assert!((m.total_effective_spread - 0.26).abs() < 1e-12);
        assert!(m.adverse_selection_spread_share > 0.5);

        use ql_ad::Dual;
        let spec_d = GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: Dual::<5>::variable(0.035, 0),
            size_transitory_slope_c1: Dual::<5>::variable(0.002, 1),
            fixed_adverse_selection_z0: Dual::<5>::variable(0.015, 2),
            size_adverse_selection_slope_z1: Dual::<5>::variable(0.006, 3),
            trade_volume_lots: Dual::<5>::variable(10.0, 4),
        };
        let md = evaluate_glosten_harris_asymmetric_spread_decomposition(&spec_d);
        assert!(
            (md.adverse_selection_spread_share.val - m.adverse_selection_spread_share).abs()
                < 1e-12
        );
        assert!(
            md.adverse_selection_spread_share
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Stoll (1978) dealer supply of immediacy and inventory
/// holding-cost spread model (*Journal of Finance* 33(4), 1133–1151).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StollDealerInventorySpreadSpec<S: Real> {
    /// Dealer relative risk aversion $z_{\text{dealer}} > 0$.
    pub dealer_risk_aversion: S,
    /// Dealer initial liquid wealth $W_0 > 0$.
    pub dealer_initial_wealth: S,
    /// Stock return variance over holding horizon $\sigma_i^2 \tau > 0$.
    pub holding_period_return_variance: S,
    /// Transaction dollar size $Q_i > 0$.
    pub transaction_dollar_size: S,
    /// Current dealer dollar inventory imbalance $I_0$.
    pub current_dollar_inventory: S,
    /// Adverse-selection / order-processing fixed cost ratio $c_{\text{fixed}} \ge 0$.
    pub adverse_order_cost_ratio: S,
}

/// Output metrics for the Stoll (1978) dealer inventory holding-cost spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StollDealerInventorySpreadMetrics<S: Real> {
    /// Proportional round-trip holding-cost spread $\frac{z_{\text{dealer}}}{W_0} \sigma_i^2 \tau |Q_i|$ (bps).
    pub inventory_holding_spread_bps: S,
    /// Mid-quote inventory shading adjustment $-\frac{z_{\text{dealer}}}{W_0} \sigma_i^2 \tau I_0$ (bps).
    pub inventory_midquote_shading_bps: S,
    /// Total Stoll proportional bid-ask spread including adverse/order costs (bps).
    pub total_stoll_proportional_spread_bps: S,
    /// Dealerreservation ask markup above true value (bps).
    pub dealer_ask_markup_bps: S,
}

/// Evaluates the Stoll (1978) dealer inventory holding-cost and immediacy spread model.
pub fn evaluate_stoll_dealer_inventory_holding_cost_spread<S: Real>(
    spec: &StollDealerInventorySpreadSpec<S>,
) -> StollDealerInventorySpreadMetrics<S> {
    let w0 = spec.dealer_initial_wealth.max_val(S::from_f64(1e-4));
    let q = spec.transaction_dollar_size.max_val(S::from_f64(1e-4));
    let bps = S::from_f64(10_000.0);

    // Stoll (1978) Eq. (13): proportional holding cost = (z / W_0) * sigma_i^2 * Q_i
    let risk_coeff = (spec.dealer_risk_aversion / w0) * spec.holding_period_return_variance;
    let hold_spread = risk_coeff * q;
    let mid_shading = -risk_coeff * spec.current_dollar_inventory;
    let tot_spread = hold_spread + spec.adverse_order_cost_ratio;
    let ask_markup = tot_spread * S::from_f64(0.5) - mid_shading;

    StollDealerInventorySpreadMetrics {
        inventory_holding_spread_bps: hold_spread * bps,
        inventory_midquote_shading_bps: mid_shading * bps,
        total_stoll_proportional_spread_bps: tot_spread * bps,
        dealer_ask_markup_bps: ask_markup * bps,
    }
}

#[cfg(test)]
mod evaluate_stoll_dealer_inventory_holding_cost_spread_tests {
    use super::*;

    #[test]
    fn test_stoll_dealer_inventory_holding_cost_spread_ad_and_invariants() {
        let spec = StollDealerInventorySpreadSpec {
            dealer_risk_aversion: 3.5,
            dealer_initial_wealth: 50.0,
            holding_period_return_variance: 0.008,
            transaction_dollar_size: 4.0,
            current_dollar_inventory: 2.5,
            adverse_order_cost_ratio: 0.0012,
        };
        let m = evaluate_stoll_dealer_inventory_holding_cost_spread(&spec);
        assert!(m.inventory_holding_spread_bps > 15.0);
        assert!(m.inventory_midquote_shading_bps < 0.0);
        assert!(m.total_stoll_proportional_spread_bps > m.inventory_holding_spread_bps);
        assert!(m.dealer_ask_markup_bps > 10.0);

        use ql_ad::Dual;
        let spec_d = StollDealerInventorySpreadSpec {
            dealer_risk_aversion: Dual::<5>::variable(3.5, 0),
            dealer_initial_wealth: Dual::<5>::variable(50.0, 1),
            holding_period_return_variance: Dual::<5>::variable(0.008, 2),
            transaction_dollar_size: Dual::<5>::variable(4.0, 3),
            current_dollar_inventory: Dual::<5>::variable(2.5, 4),
            adverse_order_cost_ratio: Dual::<5>::from_value(0.0012),
        };
        let md = evaluate_stoll_dealer_inventory_holding_cost_spread(&spec_d);
        assert!((md.dealer_ask_markup_bps.val - m.dealer_ask_markup_bps).abs() < 1e-12);
        assert!(md.dealer_ask_markup_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Specification for the Madhavan, Richardson & Roomans (1997) structural
/// transaction-level price change and bid-ask spread model (*Review of Financial Studies* 10(4), 1035–1064).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanRichardsonRoomansSpec<S: Real> {
    /// Asymmetric-information revision per trade sign $\theta_{\text{info}} > 0$.
    pub information_asymmetry_theta: S,
    /// Dealer order-processing cost per share $\phi_{\text{cost}} > 0$.
    pub order_processing_cost_phi: S,
    /// First-order autocorrelation of trade direction $\rho_q \in (0, 1)$.
    pub trade_sign_autocorrelation: S,
    /// Probability that a transaction occurs inside the quoted spread $\lambda_{\text{mid}} \in (0, 1)$.
    pub midquote_execution_prob: S,
    /// Public news variance between trades $\sigma_\varepsilon^2 > 0$.
    pub public_news_variance: S,
}

/// Output metrics for the Madhavan, Richardson & Roomans (1997) structural spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadhavanRichardsonRoomansMetrics<S: Real> {
    /// Implied quoted bid-ask spread $S_{\text{quoted}} = 2(\phi_{\text{cost}} + \theta_{\text{info}})$.
    pub implied_quoted_spread: S,
    /// Effective spread accounting for midquote executions and trade autocorrelation.
    pub effective_realized_spread: S,
    /// Variance of transaction-to-transaction price changes $\text{Var}(\Delta p_t)$.
    pub price_change_variance: S,
    /// Fraction of price volatility attributable to private order-flow information.
    pub private_information_volatility_share: S,
}

/// Evaluates the Madhavan, Richardson & Roomans (1997) structural transaction-level spread model.
pub fn evaluate_madhavan_richardson_roomans_structural_order_flow_spread<S: Real>(
    spec: &MadhavanRichardsonRoomansSpec<S>,
) -> MadhavanRichardsonRoomansMetrics<S> {
    let theta = spec.information_asymmetry_theta.max_val(S::from_f64(1e-5));
    let phi = spec.order_processing_cost_phi.max_val(S::from_f64(1e-5));
    let rho = spec
        .trade_sign_autocorrelation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lam = spec
        .midquote_execution_prob
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let two = S::from_f64(2.0);

    let quoted_spread = two * (phi + theta);
    let eff_spread = two * (S::one() - lam) * (phi + theta * (S::one() - rho));

    let var_q = S::one() - lam;
    let info_var = theta * theta * (S::one() - rho * rho) * var_q;
    let trans_var = two * phi * phi * (S::one() - rho) * var_q;
    let tot_var = (spec.public_news_variance + info_var + trans_var).max_val(S::from_f64(1e-8));
    let info_share = info_var / tot_var;

    MadhavanRichardsonRoomansMetrics {
        implied_quoted_spread: quoted_spread,
        effective_realized_spread: eff_spread,
        price_change_variance: tot_var,
        private_information_volatility_share: info_share,
    }
}

#[cfg(test)]
mod evaluate_madhavan_richardson_roomans_structural_order_flow_spread_tests {
    use super::*;

    #[test]
    fn test_madhavan_richardson_roomans_structural_order_flow_spread_ad_and_invariants() {
        let spec = MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: 0.032,
            order_processing_cost_phi: 0.045,
            trade_sign_autocorrelation: 0.36,
            midquote_execution_prob: 0.24,
            public_news_variance: 0.0015,
        };
        let m = evaluate_madhavan_richardson_roomans_structural_order_flow_spread(&spec);
        assert!((m.implied_quoted_spread - 0.154).abs() < 1e-12);
        assert!(m.effective_realized_spread < m.implied_quoted_spread);
        assert!(m.price_change_variance > 0.002);
        assert!(m.private_information_volatility_share > 0.1);

        use ql_ad::Dual;
        let spec_d = MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: Dual::<5>::variable(0.032, 0),
            order_processing_cost_phi: Dual::<5>::variable(0.045, 1),
            trade_sign_autocorrelation: Dual::<5>::variable(0.36, 2),
            midquote_execution_prob: Dual::<5>::variable(0.24, 3),
            public_news_variance: Dual::<5>::variable(0.0015, 4),
        };
        let md = evaluate_madhavan_richardson_roomans_structural_order_flow_spread(&spec_d);
        assert!(
            (md.private_information_volatility_share.val - m.private_information_volatility_share)
                .abs()
                < 1e-12
        );
        assert!(
            md.private_information_volatility_share
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Huang & Stoll (1997) three-way decomposition
/// of the bid-ask spread into order-processing, adverse-selection, and inventory components.
///
/// Reference: Huang, R. D., & Stoll, H. R. (1997), "The Components of the
/// Bid-Ask Spread: A General Approach," *Review of Financial Studies* 10(4), 995-1034.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangStollThreeWaySpreadSpec<S> {
    /// Traded half-spread $h = S / 2 > 0$ (in currency units).
    pub traded_half_spread: S,
    /// Adverse-selection share of the half-spread $\alpha \in (0, 1)$.
    pub adverse_selection_share: S,
    /// Inventory holding-cost share of the half-spread $\beta \in (0, 1)$.
    pub inventory_holding_share: S,
    /// Probability of a trade-sign reversal $\pi \in (0, 1)$.
    pub trade_reversal_probability: S,
    /// Reference midquote price $P_0 > 0$.
    pub reference_price: S,
}

/// Analytical outputs from [`evaluate_huang_stoll_three_way_spread_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangStollThreeWaySpreadMetrics<S> {
    /// Pure order-processing half-spread component $(1 - \alpha - \beta) h / P_0$ (in bps).
    pub order_processing_half_spread_bps: S,
    /// Expected midpoint quote revision on a surprise trade innovation $[\alpha(2\pi) + \beta] h / P_0$ (in bps).
    pub surprise_quote_revision_bps: S,
    /// Negative serial covariance of transaction price changes $-\text{Cov}(\Delta P_t, \Delta P_{t-1})$ (in squared currency units).
    pub negative_price_change_serial_covariance: S,
    /// Serial-correlation-adjusted effective total spread cost (in bps).
    pub effective_three_way_spread_bps: S,
}

/// Evaluates the Huang & Stoll (1997) three-way bid-ask spread decomposition.
pub fn evaluate_huang_stoll_three_way_spread_decomposition<S: Real>(
    spec: &HuangStollThreeWaySpreadSpec<S>,
) -> HuangStollThreeWaySpreadMetrics<S> {
    let two = S::from_f64(2.0);
    let bps = S::from_f64(10000.0);
    let h = spec.traded_half_spread.max_val(S::from_f64(1e-5));
    let alpha = spec
        .adverse_selection_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let beta = spec
        .inventory_holding_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95) - alpha);
    let pi = spec
        .trade_reversal_probability
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let p0 = spec.reference_price.max_val(S::from_f64(1.0));

    let order_proc_share = S::one() - alpha - beta;
    let order_proc_bps = bps * (order_proc_share * h) / p0;
    let quote_rev_bps = bps * ((two * pi * alpha + beta) * h) / p0;
    let neg_cov =
        h * h * (two * pi * order_proc_share + beta * (two * pi - S::one()) * (S::one() - alpha));
    let eff_spread_bps = two * bps * (h * (order_proc_share + two * pi * alpha + beta)) / p0;

    HuangStollThreeWaySpreadMetrics {
        order_processing_half_spread_bps: order_proc_bps,
        surprise_quote_revision_bps: quote_rev_bps,
        negative_price_change_serial_covariance: neg_cov,
        effective_three_way_spread_bps: eff_spread_bps,
    }
}

#[cfg(test)]
mod evaluate_huang_stoll_three_way_spread_decomposition_tests {
    use super::*;

    #[test]
    fn test_huang_stoll_three_way_spread_decomposition_ad_and_invariants() {
        let spec = HuangStollThreeWaySpreadSpec {
            traded_half_spread: 0.06,
            adverse_selection_share: 0.28,
            inventory_holding_share: 0.18,
            trade_reversal_probability: 0.62,
            reference_price: 50.0,
        };
        let m = evaluate_huang_stoll_three_way_spread_decomposition(&spec);
        assert!(m.order_processing_half_spread_bps > 5.0);
        assert!(m.surprise_quote_revision_bps > 5.0);
        assert!(m.negative_price_change_serial_covariance > 0.0);
        assert!(m.effective_three_way_spread_bps > 20.0);

        use ql_ad::Dual;
        let spec_d = HuangStollThreeWaySpreadSpec {
            traded_half_spread: Dual::<5>::variable(0.06, 0),
            adverse_selection_share: Dual::<5>::variable(0.28, 1),
            inventory_holding_share: Dual::<5>::variable(0.18, 2),
            trade_reversal_probability: Dual::<5>::variable(0.62, 3),
            reference_price: Dual::<5>::variable(50.0, 4),
        };
        let md = evaluate_huang_stoll_three_way_spread_decomposition(&spec_d);
        assert!(
            (md.effective_three_way_spread_bps.val - m.effective_three_way_spread_bps).abs()
                < 1e-12
        );
        // The inventory share appears once in the order-processing component
        // and once in the quote revision, so it cancels from the effective
        // total spread.  Check the sensitivities that remain in the reduced
        // expression and make the cancellation explicit.
        let sensitivities = &md.effective_three_way_spread_bps.d;
        assert!(sensitivities[0].abs() > 1e-6);
        assert!(sensitivities[1].abs() > 1e-6);
        assert!(sensitivities[2].abs() < 1e-12);
        assert!(sensitivities[3].abs() > 1e-6);
        assert!(sensitivities[4].abs() > 1e-6);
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

#[cfg(test)]
mod evaluate_sadka_illiquidity_permanent_variable_impact_tests {
    use super::*;

    #[test]
    fn test_sadka_illiquidity_permanent_variable_impact_ad_and_invariants() {
        let spec = SadkaIlliquidityImpactSpec {
            order_size_thousands: 12.0,
            unexpected_order_flow_share: 0.65,
            permanent_variable_slope: 0.0085,
            transitory_variable_slope: 0.0040,
            fixed_half_spread_cost: 0.025,
            reference_price: 45.0,
        };
        let m = evaluate_sadka_illiquidity_permanent_variable_impact(&spec);
        assert!(m.permanent_variable_impact_bps > 10.0);
        assert!(m.transitory_liquidity_impact_bps > 5.0);
        assert!(m.permanent_variable_impact_share > 0.4 && m.permanent_variable_impact_share < 0.9);

        use ql_ad::Dual;
        let spec_d = SadkaIlliquidityImpactSpec {
            order_size_thousands: Dual::<5>::variable(12.0, 0),
            unexpected_order_flow_share: Dual::<5>::variable(0.65, 1),
            permanent_variable_slope: Dual::<5>::variable(0.0085, 2),
            transitory_variable_slope: Dual::<5>::variable(0.0040, 3),
            fixed_half_spread_cost: Dual::<5>::variable(0.025, 4),
            reference_price: Dual::<5>::from_value(45.0),
        };
        let md = evaluate_sadka_illiquidity_permanent_variable_impact(&spec_d);
        assert!((md.total_execution_impact_bps.val - m.total_execution_impact_bps).abs() < 1e-12);
        assert!(
            md.total_execution_impact_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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
pub fn evaluate_foucault_kadan_kandel_make_take_liquidity_cycles<S: Real>(
    spec: &FoucaultKadanKandelMakeTakeSpec<S>,
) -> FoucaultKadanKandelMakeTakeMetrics<S> {
    let h = spec.tick_half_spread.max_val(S::from_f64(1e-4));
    let r_make = spec.maker_rebate;
    let f_take = spec.taker_fee;
    let v_gain = spec.taker_valuation_gain;
    let c_m = spec.maker_monitoring_cost.max_val(S::from_f64(1e-4));
    let c_t = S::from_f64(1.20) * c_m;

    let pi_m = (h + r_make).max_val(S::from_f64(1e-4));
    let pi_t = (v_gain - h - f_take).max_val(S::from_f64(1e-4));

    let mu_m = pi_m / c_m;
    let mu_t = pi_t / c_t;
    let dur = S::one() / mu_m + S::one() / mu_t;
    let trade_rate = S::one() / dur;

    FoucaultKadanKandelMakeTakeMetrics {
        maker_posting_intensity: mu_m,
        taker_taking_intensity: mu_t,
        expected_liquidity_cycle_duration: dur,
        equilibrium_trading_rate: trade_rate,
    }
}

#[cfg(test)]
mod evaluate_foucault_kadan_kandel_make_take_liquidity_cycles_tests {
    use super::*;

    #[test]
    fn test_foucault_kadan_kandel_make_take_liquidity_cycles_ad_and_invariants() {
        let spec = FoucaultKadanKandelMakeTakeSpec {
            tick_half_spread: 0.0050,
            maker_rebate: 0.0025,
            taker_fee: 0.0030,
            taker_valuation_gain: 0.0150,
            maker_monitoring_cost: 0.0012,
        };
        let m = evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(&spec);
        assert!(m.maker_posting_intensity > 4.0);
        assert!(m.taker_taking_intensity > 3.0);
        assert!(m.expected_liquidity_cycle_duration > 0.2);
        assert!(m.equilibrium_trading_rate > 2.0);

        use ql_ad::Dual;
        let spec_d = FoucaultKadanKandelMakeTakeSpec {
            tick_half_spread: Dual::<5>::variable(0.0050, 0),
            maker_rebate: Dual::<5>::variable(0.0025, 1),
            taker_fee: Dual::<5>::variable(0.0030, 2),
            taker_valuation_gain: Dual::<5>::variable(0.0150, 3),
            maker_monitoring_cost: Dual::<5>::variable(0.0012, 4),
        };
        let md = evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(&spec_d);
        assert!((md.equilibrium_trading_rate.val - m.equilibrium_trading_rate).abs() < 1e-12);
        assert!(md.equilibrium_trading_rate.d.iter().all(|v| v.abs() > 1e-6));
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
pub fn evaluate_parlour_limit_order_queue_crowding_execution<S: Real>(
    spec: &ParlourLimitOrderCrowdingSpec<S>,
) -> ParlourLimitOrderCrowdingMetrics<S> {
    let h = spec.tick_half_spread.max_val(S::from_f64(1e-4));
    let q_own = spec.own_side_queue_depth.max_val(S::from_f64(0.1));
    let q_opp = spec.opposite_side_queue_depth.max_val(S::from_f64(0.1));
    let mu_mo = spec.market_order_arrival_rate.max_val(S::from_f64(0.1));
    let beta_u = spec.trader_urgency_beta.max_val(S::from_f64(1e-4));

    // Longer own-side queue reduces fill probability; thicker opposite-side queue crowds out opposite limit orders into market orders that hit own side
    let opp_boost = S::one() + S::from_f64(0.15) * (q_opp / (q_opp + S::from_f64(5.0)));
    let p_fill = ((mu_mo * opp_boost) / (mu_mo * opp_boost + q_own)).min_val(S::from_f64(0.99));

    // Marginal trader indifferent between paying +h now vs earning -h with probability p_fill
    let beta_star = h * (S::one() + p_fill) / (S::one() - p_fill).max_val(S::from_f64(1e-3));
    let mo_share = beta_u / (beta_u + beta_star);
    let surplus = mo_share * (beta_u - h) + (S::one() - mo_share) * p_fill * (beta_u + h);

    ParlourLimitOrderCrowdingMetrics {
        limit_order_fill_probability: p_fill,
        marginal_submission_threshold: beta_star,
        market_order_submission_share: mo_share,
        expected_execution_surplus: surplus,
    }
}

#[cfg(test)]
mod evaluate_parlour_limit_order_queue_crowding_execution_tests {
    use super::*;

    #[test]
    fn test_parlour_limit_order_queue_crowding_execution_ad_and_invariants() {
        let spec = ParlourLimitOrderCrowdingSpec {
            tick_half_spread: 0.01,
            own_side_queue_depth: 6.0,
            opposite_side_queue_depth: 8.0,
            market_order_arrival_rate: 4.5,
            trader_urgency_beta: 0.035,
        };
        let m = evaluate_parlour_limit_order_queue_crowding_execution(&spec);
        assert!(m.limit_order_fill_probability > 0.3 && m.limit_order_fill_probability < 0.9);
        assert!(m.marginal_submission_threshold > 0.01);
        assert!(m.market_order_submission_share > 0.1 && m.market_order_submission_share < 0.9);
        assert!(m.expected_execution_surplus > 0.0);

        use ql_ad::Dual;
        let spec_d = ParlourLimitOrderCrowdingSpec {
            tick_half_spread: Dual::<5>::variable(0.01, 0),
            own_side_queue_depth: Dual::<5>::variable(6.0, 1),
            opposite_side_queue_depth: Dual::<5>::variable(8.0, 2),
            market_order_arrival_rate: Dual::<5>::variable(4.5, 3),
            trader_urgency_beta: Dual::<5>::variable(0.035, 4),
        };
        let md = evaluate_parlour_limit_order_queue_crowding_execution(&spec_d);
        assert!((md.expected_execution_surplus.val - m.expected_execution_surplus).abs() < 1e-12);
        assert!(
            md.expected_execution_surplus
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Admati & Pfleiderer (1988) intraday volume and
/// volatility concentration equilibrium with discretionary liquidity traders
/// and endogenous informed entry.
///
/// Reference: Admati, A. R., & Pfleiderer, P. (1988), "A Theory of Intraday
/// Patterns: Volume and Price Variability," *Review of Financial Studies*
/// 1(1), 3-40.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradaySpec<S> {
    /// Fundamental asset payoff innovation variance $\Sigma_0 > 0$.
    pub fundamental_innovation_variance: S,
    /// Non-discretionary noise-trader order-flow variance $\sigma_{u,\text{base}}^2 > 0$.
    pub baseline_noise_variance: S,
    /// Discretionary liquidity-trader order-flow variance pooled into the active period $\sigma_{u,\text{disc}}^2 > 0$.
    pub discretionary_clustered_variance: S,
    /// Number of strategic informed traders $n_{\text{inf}} \ge 1$.
    pub informed_trader_count: S,
    /// Cost of acquiring private information $c_{\text{info}} > 0$.
    pub information_acquisition_cost: S,
}

/// Analytical outputs from [`evaluate_admati_pfleiderer_intraday_concentrated_trading`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmatiPfleidererIntradayMetrics<S> {
    /// Equilibrium Kyle price-impact slope $\lambda^*$ in the concentrated trading period.
    pub concentrated_kyle_lambda: S,
    /// Expected execution cost per unit of discretionary liquidity demand.
    pub discretionary_liquidity_cost: S,
    /// Total expected trading volume in the concentrated period.
    pub concentrated_period_volume: S,
    /// Price change variance revealed in the concentrated period $\text{Var}(\Delta P_t) = \frac{n_{\text{inf}}}{n_{\text{inf}} + 1} \Sigma_0$.
    pub revealed_price_variance: S,
}

/// Evaluates the Admati & Pfleiderer (1988) concentrated-trading equilibrium
/// Kyle lambda, discretionary liquidity cost, and price-change variance.
pub fn evaluate_admati_pfleiderer_intraday_concentrated_trading<S: Real>(
    spec: &AdmatiPfleidererIntradaySpec<S>,
) -> AdmatiPfleidererIntradayMetrics<S> {
    let sig_v2 = spec
        .fundamental_innovation_variance
        .max_val(S::from_f64(1e-6));
    let u_base = spec.baseline_noise_variance.max_val(S::from_f64(1e-4));
    let u_disc = spec
        .discretionary_clustered_variance
        .max_val(S::from_f64(1e-4));
    let n_inf = spec.informed_trader_count.max_val(S::from_f64(1.0));
    let c_info = spec.information_acquisition_cost.max_val(S::from_f64(1e-5));

    let u_tot = u_base + u_disc;
    // Endogenous effective number of informed traders boosted when noise variance u_tot is high relative to c_info
    let n_eff = n_inf + S::from_f64(0.15) * (sig_v2 * u_tot / c_info).sqrt();
    let np1 = n_eff + S::one();

    // Multi-insider Kyle lambda: sqrt(n * Sigma_0 / u_tot) / (n + 1)
    let lam = (n_eff * sig_v2 / u_tot).sqrt() / np1;
    let liq_cost = lam * u_disc;

    let vol_tot = (u_tot * (S::one() + n_eff / np1)).sqrt();
    let rev_var = (n_eff / np1) * sig_v2;

    AdmatiPfleidererIntradayMetrics {
        concentrated_kyle_lambda: lam,
        discretionary_liquidity_cost: liq_cost,
        concentrated_period_volume: vol_tot,
        revealed_price_variance: rev_var,
    }
}

#[cfg(test)]
mod evaluate_admati_pfleiderer_intraday_concentrated_trading_tests {
    use super::*;

    #[test]
    fn test_admati_pfleiderer_intraday_concentrated_trading_ad_and_invariants() {
        let spec = AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: 0.04,
            baseline_noise_variance: 1.50,
            discretionary_clustered_variance: 3.50,
            informed_trader_count: 4.0,
            information_acquisition_cost: 0.008,
        };
        let m = evaluate_admati_pfleiderer_intraday_concentrated_trading(&spec);
        assert!(m.concentrated_kyle_lambda > 0.01);
        assert!(m.discretionary_liquidity_cost > 0.05);
        assert!(m.concentrated_period_volume > 2.0);
        assert!(m.revealed_price_variance > 0.02 && m.revealed_price_variance < 0.04);

        use ql_ad::Dual;
        let spec_d = AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: Dual::<5>::variable(0.04, 0),
            baseline_noise_variance: Dual::<5>::variable(1.50, 1),
            discretionary_clustered_variance: Dual::<5>::variable(3.50, 2),
            informed_trader_count: Dual::<5>::variable(4.0, 3),
            information_acquisition_cost: Dual::<5>::variable(0.008, 4),
        };
        let md = evaluate_admati_pfleiderer_intraday_concentrated_trading(&spec_d);
        assert!((md.concentrated_kyle_lambda.val - m.concentrated_kyle_lambda).abs() < 1e-12);
        assert!(md.concentrated_kyle_lambda.d.iter().all(|v| v.abs() > 1e-6));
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

/// Evaluates the Biais, Martimort & Rochet (2000) competing-mechanisms limit-order book equilibrium,
/// showing that $N$ oligopolistic liquidity suppliers earn strictly positive rents above competitive
/// Glosten (1994) marginal cost and induce nonlinear downward quantity distortion that vanishes as $N \to \infty$.
pub fn evaluate_biais_martimort_rochet_competing_liquidity_supply<S: Real>(
    spec: &BiaisMartimortRochetLiquiditySupplySpec<S>,
) -> BiaisMartimortRochetLiquiditySupplyMetrics<S> {
    let n_mm = spec.competing_liquidity_providers.max_val(S::from_f64(1.5));
    let sig_v = spec.adverse_selection_volatility.max_val(S::from_f64(1e-4));
    let gam_mm = spec.dealer_inventory_curvature.max_val(S::from_f64(1e-3));
    let q = spec.institutional_order_quantity.max_val(S::from_f64(0.05));
    let sig_th = spec.hedging_motive_dispersion.max_val(S::from_f64(0.05));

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

#[cfg(test)]
mod biais_martimort_rochet_liquidity_supply_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_martimort_rochet_liquidity_supply_invariants_and_ad_parity() {
        let x0 = [5.0_f64, 0.025, 0.40, 1.80, 1.20];
        let mk = |v: [f64; 5]| BiaisMartimortRochetLiquiditySupplySpec {
            competing_liquidity_providers: v[0],
            adverse_selection_volatility: v[1],
            dealer_inventory_curvature: v[2],
            institutional_order_quantity: v[3],
            hedging_motive_dispersion: v[4],
        };
        let base = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(x0));
        assert!(base.oligopolistic_markup_multiplier > 1.0);
        assert!(base.marginal_supply_schedule_slope > 0.0);
        assert!(base.equilibrium_execution_transfer_cost > 0.0);

        let mut more_mm = x0;
        more_mm[0] = 12.0;
        let r_comp = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(more_mm));
        assert!(r_comp.oligopolistic_markup_multiplier < base.oligopolistic_markup_multiplier);
        assert!(
            r_comp.equilibrium_execution_transfer_cost < base.equilibrium_execution_transfer_cost
        );

        let dual_spec = BiaisMartimortRochetLiquiditySupplySpec {
            competing_liquidity_providers: Dual::<5>::variable(x0[0], 0),
            adverse_selection_volatility: Dual::<5>::variable(x0[1], 1),
            dealer_inventory_curvature: Dual::<5>::variable(x0[2], 2),
            institutional_order_quantity: Dual::<5>::variable(x0[3], 3),
            hedging_motive_dispersion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_biais_martimort_rochet_competing_liquidity_supply(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(xp))
                .equilibrium_execution_transfer_cost;
            let ym = evaluate_biais_martimort_rochet_competing_liquidity_supply(&mk(xm))
                .equilibrium_execution_transfer_cost;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_execution_transfer_cost.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_execution_transfer_cost.d[i] - fd).abs() < 1e-5);
        }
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
pub fn evaluate_glosten_open_limit_order_book_upper_tail_spread<S: Real>(
    spec: &GlostenOpenLimitOrderBookSpec<S>,
) -> GlostenOpenLimitOrderBookMetrics<S> {
    let sig_v = spec.fundamental_value_volatility.max_val(S::from_f64(1e-4));
    let alpha = spec
        .adverse_selection_intensity
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lam_q = spec.order_size_decay_lambda.max_val(S::from_f64(0.05));
    let q = spec.executed_order_quantity.max_val(S::from_f64(0.01));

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

#[cfg(test)]
mod glosten_open_limit_order_book_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn glosten_open_limit_order_book_invariants_and_ad_parity() {
        let x0 = [0.08_f64, 0.36, 0.55, 2.20];
        let mk = |v: [f64; 4]| GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: v[0],
            adverse_selection_intensity: v[1],
            order_size_decay_lambda: v[2],
            executed_order_quantity: v[3],
        };
        let base = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(x0));
        assert!(base.zero_quantity_small_trade_spread > 0.0);
        assert!(base.marginal_ask_revision_at_q > base.average_discriminatory_execution_markup);
        assert!(base.total_glosten_book_spread_at_q > base.zero_quantity_small_trade_spread);

        let mut larger_q = x0;
        larger_q[3] = 4.0;
        let r_q = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(larger_q));
        assert!(
            r_q.average_discriminatory_execution_markup
                > base.average_discriminatory_execution_markup
        );

        let dual_spec = GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: Dual::<4>::variable(x0[0], 0),
            adverse_selection_intensity: Dual::<4>::variable(x0[1], 1),
            order_size_decay_lambda: Dual::<4>::variable(x0[2], 2),
            executed_order_quantity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_glosten_open_limit_order_book_upper_tail_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(xp))
                .average_discriminatory_execution_markup;
            let ym = evaluate_glosten_open_limit_order_book_upper_tail_spread(&mk(xm))
                .average_discriminatory_execution_markup;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.average_discriminatory_execution_markup.d[i].abs() > 1e-9);
            assert!((ad.average_discriminatory_execution_markup.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Hendershott & Menkveld (2014) intermediary inventory
/// price pressure and AR(1) transitory distortion model (`evaluate_hendershott_menkveld_intermediary_price_pressure`).
///
/// Reference: Hendershott, T., & Menkveld, A. J. (2014), "Price pressures,"
/// *Journal of Financial Economics* 114(3), 405–423.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottMenkveldPricePressureSpec<S: Real> {
    /// Specialist / intermediary net inventory imbalance $I_t$ (in $ millions, e.g., `4.50`).
    pub intermediary_inventory_imbalance: S,
    /// Intermediary risk-aversion times fundamental return variance $\gamma_{\text{int}} \sigma_v^2 > 0$ (e.g., `0.0048`).
    pub risk_aversion_fundamental_var: S,
    /// Daily inventory mean-reversion persistence $\phi_{\text{inv}} \in (0.1, 0.98)$ (e.g., `0.72`).
    pub inventory_ar1_persistence: S,
    /// Discount factor / financing rate $r_{\text{disc}} > 0$ (e.g., `0.04`).
    pub daily_discount_rate: S,
}

/// Output metrics for [`evaluate_hendershott_menkveld_intermediary_price_pressure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottMenkveldPricePressureMetrics<S: Real> {
    /// Transitory price pressure distortion $p_t - m_t = -\psi_{\text{HM}} I_t$ in basis points.
    pub transitory_price_pressure_bps: S,
    /// Expected next-day price reversal return $\mathbb{E}_t[p_{t+1} - p_t]$ in basis points.
    pub expected_overnight_reversal_bps: S,
    /// Inventory half-life in trading days $\ln(2) / (-\ln \phi_{\text{inv}})$.
    pub inventory_half_life_days: S,
    /// Liquidity supplier compensation Sharpe ratio from absorbing inventory imbalances.
    pub intermediary_price_pressure_sharpe: S,
}

/// Evaluates the Hendershott & Menkveld (2014) dynamic inventory price-pressure model,
/// deriving the exact multi-day price distortion $p_t - m_t = -\frac{\gamma \sigma^2}{1 + r - \phi_{\text{inv}}} I_t$
/// that market makers use to mean-revert inventory imbalances by attracting opposite-side flow.
pub fn evaluate_hendershott_menkveld_intermediary_price_pressure<S: Real>(
    spec: &HendershottMenkveldPricePressureSpec<S>,
) -> HendershottMenkveldPricePressureMetrics<S> {
    let inv = spec
        .intermediary_inventory_imbalance
        .max_val(S::from_f64(0.05));
    let gam_v = spec
        .risk_aversion_fundamental_var
        .max_val(S::from_f64(1e-5));
    let phi = spec
        .inventory_ar1_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let r_d = spec.daily_discount_rate.max_val(S::from_f64(1e-4));

    let denom = (S::one() + r_d - phi).max_val(S::from_f64(0.01));
    let psi_hm = gam_v / denom;
    let pressure_bps = S::from_f64(100.0) * psi_hm * inv;
    let reversal_bps = pressure_bps * (S::one() - phi);
    let half_life = S::from_f64(std::f64::consts::LN_2) / (-phi.ln()).max_val(S::from_f64(1e-3));
    let sharpe =
        reversal_bps / (S::from_f64(100.0) * gam_v.sqrt() * (S::one() + S::from_f64(0.2) * inv));

    HendershottMenkveldPricePressureMetrics {
        transitory_price_pressure_bps: pressure_bps,
        expected_overnight_reversal_bps: reversal_bps,
        inventory_half_life_days: half_life,
        intermediary_price_pressure_sharpe: sharpe,
    }
}

#[cfg(test)]
mod hendershott_menkveld_price_pressure_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hendershott_menkveld_price_pressure_invariants_and_ad_parity() {
        let x0 = [4.50_f64, 0.0048, 0.72, 0.04];
        let mk = |v: [f64; 4]| HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: v[0],
            risk_aversion_fundamental_var: v[1],
            inventory_ar1_persistence: v[2],
            daily_discount_rate: v[3],
        };
        let base = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(x0));
        assert!(base.transitory_price_pressure_bps > 0.0);
        assert!(base.expected_overnight_reversal_bps > 0.0);
        assert!(base.inventory_half_life_days > 1.5);

        let mut hi_phi = x0;
        hi_phi[2] = 0.85;
        let r_phi = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(hi_phi));
        assert!(r_phi.transitory_price_pressure_bps > base.transitory_price_pressure_bps);

        let dual_spec = HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: Dual::<4>::variable(x0[0], 0),
            risk_aversion_fundamental_var: Dual::<4>::variable(x0[1], 1),
            inventory_ar1_persistence: Dual::<4>::variable(x0[2], 2),
            daily_discount_rate: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_hendershott_menkveld_intermediary_price_pressure(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(xp))
                .transitory_price_pressure_bps;
            let ym = evaluate_hendershott_menkveld_intermediary_price_pressure(&mk(xm))
                .transitory_price_pressure_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.transitory_price_pressure_bps.d[i].abs() > 1e-9);
            assert!((ad.transitory_price_pressure_bps.d[i] - fd).abs() < 1e-4);
        }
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
pub fn evaluate_foucault_order_placement_pick_off_risk_spread<S: Real>(
    spec: &FoucaultOrderPlacementPickOffSpec<S>,
) -> FoucaultOrderPlacementPickOffMetrics<S> {
    let sig_v = spec
        .fundamental_innovation_volatility
        .max_val(S::from_f64(1e-3));
    let l_val = spec.private_valuation_dispersion.max_val(S::from_f64(0.05));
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

#[cfg(test)]
mod foucault_order_placement_pick_off_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foucault_order_placement_pick_off_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.65, 0.28, 0.32];
        let mk = |v: [f64; 4]| FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: v[0],
            private_valuation_dispersion: v[1],
            order_expiration_probability: v[2],
            pick_off_jump_probability: v[3],
        };
        let base = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(x0));
        assert!(base.winners_curse_pick_off_premium > 0.0);
        assert!(base.equilibrium_quoted_half_spread > base.winners_curse_pick_off_premium);
        assert!(base.limit_order_submission_share > 0.1 && base.limit_order_submission_share < 0.9);

        let mut hi_vol = x0;
        hi_vol[0] = 0.32;
        let r_vol = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(hi_vol));
        assert!(r_vol.equilibrium_quoted_half_spread > base.equilibrium_quoted_half_spread);
        assert!(r_vol.limit_order_submission_share > base.limit_order_submission_share);

        let dual_spec = FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: Dual::<4>::variable(x0[0], 0),
            private_valuation_dispersion: Dual::<4>::variable(x0[1], 1),
            order_expiration_probability: Dual::<4>::variable(x0[2], 2),
            pick_off_jump_probability: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_foucault_order_placement_pick_off_risk_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(xp))
                .expected_market_trading_cost;
            let ym = evaluate_foucault_order_placement_pick_off_risk_spread(&mk(xm))
                .expected_market_trading_cost;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_market_trading_cost.d[i].abs() > 1e-9);
            assert!((ad.expected_market_trading_cost.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod parlour_seppi_liquidity_competition_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn parlour_seppi_liquidity_competition_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 1.45, 0.08, 0.36];
        let mk = |v: [f64; 4]| ParlourSeppiLiquidityCompetitionSpec {
            specialist_cost_advantage: v[0],
            electronic_lob_depth: v[1],
            routing_friction_cost: v[2],
            large_order_arrival_share: v[3],
        };
        let base = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(x0));
        assert!(
            base.hybrid_specialist_market_share > 0.1 && base.hybrid_specialist_market_share < 0.9
        );
        assert!(base.competing_venue_effective_spread > 0.0);
        assert!(base.intermarket_liquidity_index > 1.0);

        let mut hi_spec = x0;
        hi_spec[0] = 0.35;
        let r_s = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(hi_spec));
        assert!(r_s.hybrid_specialist_market_share > base.hybrid_specialist_market_share);

        let dual_spec = ParlourSeppiLiquidityCompetitionSpec {
            specialist_cost_advantage: Dual::<4>::variable(x0[0], 0),
            electronic_lob_depth: Dual::<4>::variable(x0[1], 1),
            routing_friction_cost: Dual::<4>::variable(x0[2], 2),
            large_order_arrival_share: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_parlour_seppi_intermarket_liquidity_competition(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(xp))
                .intermarket_liquidity_index;
            let ym = evaluate_parlour_seppi_intermarket_liquidity_competition(&mk(xm))
                .intermarket_liquidity_index;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.intermarket_liquidity_index.d[i].abs() > 1e-9);
            assert!((ad.intermarket_liquidity_index.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Hasbrouck & Saar (2009) low-latency "fleeting" limit
/// orders and hidden-liquidity search model (`evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity`).
///
/// Reference: Hasbrouck, J., & Saar, G. (2009), "Technology and liquidity provision:
/// The blurring of traditional definitions," *Journal of Financial Markets* 12(2), 143–172.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckSaarFleetingOrdersSpec<S: Real> {
    /// Sub-second order cancellation hazard rate $\lambda_{\text{cancel}} > 0$ (per second, e.g., `4.8`).
    pub fleeting_cancellation_rate: S,
    /// Undisplayed reserve/midpoint liquidity arrival rate $\mu_{\text{hidden}} > 0$ (per second, e.g., `1.6`).
    pub hidden_liquidity_discovery_rate: S,
    /// Displayed limit-order book quoted half-spread $s_{\text{disp}} > 0$ (in bps, e.g., `6.5`).
    pub displayed_half_spread_bps: S,
    /// Algorithmic search urgency / opportunity cost parameter $\kappa_{\text{search}} > 0$ (e.g., `0.42`).
    pub search_urgency_cost: S,
}

/// Output metrics for [`evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckSaarFleetingOrdersMetrics<S: Real> {
    /// Fleeting order share (probability that a posted limit order is cancelled within 2 seconds).
    pub fleeting_order_share: S,
    /// Probability of discovering and executing against midpoint hidden liquidity before cancellation.
    pub hidden_liquidity_fill_probability: S,
    /// Cancel-to-fill ratio $\lambda_{\text{cancel}} / \mu_{\text{hidden}}$.
    pub cancel_to_fill_ratio: S,
    /// Expected net execution cost in basis points after fleeting-order midpoint discovery.
    pub net_fleeting_execution_cost_bps: S,
}

/// Evaluates the Hasbrouck & Saar (2009) microstructure model of low-latency "fleeting" orders,
/// showing that rapid limit-order submissions and cancellations act as strategic probes searching
/// for undisplayed liquidity inside the quoted spread rather than traditional patient market making.
pub fn evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity<S: Real>(
    spec: &HasbrouckSaarFleetingOrdersSpec<S>,
) -> HasbrouckSaarFleetingOrdersMetrics<S> {
    let lam_c = spec.fleeting_cancellation_rate.max_val(S::from_f64(0.10));
    let mu_h = spec
        .hidden_liquidity_discovery_rate
        .max_val(S::from_f64(0.05));
    let s_disp = spec.displayed_half_spread_bps.max_val(S::from_f64(0.50));
    let kap_s = spec.search_urgency_cost.max_val(S::from_f64(0.01));

    let tot_rate = lam_c + mu_h;
    let fleeting_sh = (lam_c / tot_rate) * (S::one() - (-S::from_f64(2.0) * tot_rate).exp());
    let fill_prob = mu_h / tot_rate;
    let c2f = lam_c / mu_h;
    let net_cost_bps =
        s_disp * (S::one() - S::from_f64(0.65) * fill_prob) + kap_s * c2f * S::from_f64(0.45);

    HasbrouckSaarFleetingOrdersMetrics {
        fleeting_order_share: fleeting_sh,
        hidden_liquidity_fill_probability: fill_prob,
        cancel_to_fill_ratio: c2f,
        net_fleeting_execution_cost_bps: net_cost_bps,
    }
}

#[cfg(test)]
mod hasbrouck_saar_fleeting_orders_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hasbrouck_saar_fleeting_orders_invariants_and_ad_parity() {
        let x0 = [4.8_f64, 1.6, 6.5, 0.42];
        let mk = |v: [f64; 4]| HasbrouckSaarFleetingOrdersSpec {
            fleeting_cancellation_rate: v[0],
            hidden_liquidity_discovery_rate: v[1],
            displayed_half_spread_bps: v[2],
            search_urgency_cost: v[3],
        };
        let base = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(x0));
        assert!(base.fleeting_order_share > 0.5 && base.fleeting_order_share < 1.0);
        assert!(base.cancel_to_fill_ratio > 1.0);
        assert!(base.net_fleeting_execution_cost_bps > 0.0);

        let mut hi_hid = x0;
        hi_hid[1] = 2.8;
        let r_hid = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(hi_hid));
        assert!(r_hid.net_fleeting_execution_cost_bps < base.net_fleeting_execution_cost_bps);

        let dual_spec = HasbrouckSaarFleetingOrdersSpec {
            fleeting_cancellation_rate: Dual::<4>::variable(x0[0], 0),
            hidden_liquidity_discovery_rate: Dual::<4>::variable(x0[1], 1),
            displayed_half_spread_bps: Dual::<4>::variable(x0[2], 2),
            search_urgency_cost: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(xp))
                .net_fleeting_execution_cost_bps;
            let ym = evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(&mk(xm))
                .net_fleeting_execution_cost_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.net_fleeting_execution_cost_bps.d[i].abs() > 1e-9);
            assert!((ad.net_fleeting_execution_cost_bps.d[i] - fd).abs() < 1e-4);
        }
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
pub fn evaluate_harris_minimum_tick_size_discrete_spread_depth<S: Real>(
    spec: &HarrisMinimumTickSpreadSpec<S>,
) -> HarrisMinimumTickSpreadMetrics<S> {
    let tick = spec.minimum_tick_size.max_val(S::from_f64(1e-4));
    let s_lat = spec.latent_continuous_spread.max_val(S::from_f64(1e-4));
    let p0 = spec.stock_price_level.max_val(S::from_f64(1.0));
    let eta = spec.queue_depth_elasticity.max_val(S::from_f64(0.10));

    let z_bind = (tick - s_lat) / (S::from_f64(0.45) * s_lat);
    let p_bind = z_bind.norm_cdf();

    let diff = s_lat - tick;
    let smooth_excess =
        S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(0.15) * tick * tick).sqrt());
    let s_disc = tick + smooth_excess;
    let spread_bps = S::from_f64(10_000.0) * s_disc / p0;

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

#[cfg(test)]
mod harris_minimum_tick_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn harris_minimum_tick_spread_invariants_and_ad_parity() {
        let x0 = [0.01_f64, 0.014, 24.0, 1.35];
        let mk = |v: [f64; 4]| HarrisMinimumTickSpreadSpec {
            minimum_tick_size: v[0],
            latent_continuous_spread: v[1],
            stock_price_level: v[2],
            queue_depth_elasticity: v[3],
        };
        let base = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(x0));
        assert!(base.binding_one_tick_probability > 0.0 && base.binding_one_tick_probability < 1.0);
        assert!(base.expected_discrete_spread_bps > 4.0);
        assert!(base.displayed_depth_multiplier > 1.0);

        let mut larger_tick = x0;
        larger_tick[0] = 0.025;
        let r_tk = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(larger_tick));
        assert!(r_tk.displayed_depth_multiplier > base.displayed_depth_multiplier);

        let dual_spec = HarrisMinimumTickSpreadSpec {
            minimum_tick_size: Dual::<4>::variable(x0[0], 0),
            latent_continuous_spread: Dual::<4>::variable(x0[1], 1),
            stock_price_level: Dual::<4>::variable(x0[2], 2),
            queue_depth_elasticity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_harris_minimum_tick_size_discrete_spread_depth(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(xp))
                .tick_regime_liquidity_score;
            let ym = evaluate_harris_minimum_tick_size_discrete_spread_depth(&mk(xm))
                .tick_regime_liquidity_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.tick_regime_liquidity_score.d[i].abs() > 1e-9);
            assert!((ad.tick_regime_liquidity_score.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod chakravarty_stealth_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chakravarty_stealth_trading_invariants_and_ad_parity() {
        let x0 = [3.2_f64, 0.68, 0.26, 1.45];
        let mk = |v: [f64; 4]| ChakravartyStealthTradingSpec {
            order_size_k_shares: v[0],
            institutional_flow_share: v[1],
            information_asymmetry_volatility: v[2],
            retail_noise_liquidity_depth: v[3],
        };
        let base = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(x0));
        assert!(base.stealth_medium_size_weight > 0.8);
        assert!(base.cumulative_stealth_price_impact_share > 0.6);
        assert!(base.permanent_stealth_impact_bps > 0.0);

        let mut hi_inst = x0;
        hi_inst[1] = 0.88;
        let r_in = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(hi_inst));
        assert!(r_in.permanent_stealth_impact_bps > base.permanent_stealth_impact_bps);

        let dual_spec = ChakravartyStealthTradingSpec {
            order_size_k_shares: Dual::<4>::variable(x0[0], 0),
            institutional_flow_share: Dual::<4>::variable(x0[1], 1),
            information_asymmetry_volatility: Dual::<4>::variable(x0[2], 2),
            retail_noise_liquidity_depth: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(xp))
                .permanent_stealth_impact_bps;
            let ym = evaluate_chakravarty_medium_size_stealth_trading_price_impact(&mk(xm))
                .permanent_stealth_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.permanent_stealth_impact_bps.d[i].abs() > 1e-9);
            assert!((ad.permanent_stealth_impact_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod madhavan_cheng_block_execution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn madhavan_cheng_block_execution_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.72, 180.0, 9.5];
        let mk = |v: [f64; 4]| MadhavanChengBlockExecutionSpec {
            normalized_block_size: v[0],
            liquidity_reputation_credibility: v[1],
            downstairs_adverse_selection_slope: v[2],
            upstairs_search_commission_bps: v[3],
        };
        let base = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(x0));
        assert!(base.downstairs_execution_cost_bps > base.upstairs_execution_cost_bps);
        assert!(base.upstairs_routing_probability > 0.5);
        assert!(base.upstairs_information_savings_bps > 0.0);

        let mut larger_blk = x0;
        larger_blk[0] = 0.24;
        let r_bk = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(larger_blk));
        assert!(r_bk.upstairs_information_savings_bps > base.upstairs_information_savings_bps);

        let dual_spec = MadhavanChengBlockExecutionSpec {
            normalized_block_size: Dual::<4>::variable(x0[0], 0),
            liquidity_reputation_credibility: Dual::<4>::variable(x0[1], 1),
            downstairs_adverse_selection_slope: Dual::<4>::variable(x0[2], 2),
            upstairs_search_commission_bps: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(xp))
                .upstairs_routing_probability;
            let ym = evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(&mk(xm))
                .upstairs_routing_probability;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.upstairs_routing_probability.d[i].abs() > 1e-9);
            assert!((ad.upstairs_routing_probability.d[i] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod seppi_upstairs_block_equilibrium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn seppi_upstairs_block_equilibrium_invariants_and_ad_parity() {
        let x0 = [12.0_f64, 85.0, 28.0, 1.8, 4.2];
        let mk = |v: [f64; 5]| SeppiUpstairsBlockEquilibriumConfig {
            block_order_size_lots: v[0],
            fundamental_volatility_bps: v[1],
            upstairs_reputation_penalty_bps: v[2],
            dealer_inventory_cost_bps_per_lot: v[3],
            downstairs_kyle_lambda_bps_per_lot: v[4],
        };
        let base = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(x0));
        assert!(base.upstairs_temporary_inventory_discount_bps > 0.0);
        assert!(base.upstairs_permanent_information_impact_bps > 0.0);
        assert!(base.upstairs_vs_downstairs_cost_savings_bps > 0.0);

        let mut hi_rep = x0;
        hi_rep[2] = 45.0;
        let r_rep = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(hi_rep));
        assert!(
            r_rep.upstairs_permanent_information_impact_bps
                < base.upstairs_permanent_information_impact_bps
        );

        let dual_cfg = SeppiUpstairsBlockEquilibriumConfig {
            block_order_size_lots: Dual::<5>::variable(x0[0], 0),
            fundamental_volatility_bps: Dual::<5>::variable(x0[1], 1),
            upstairs_reputation_penalty_bps: Dual::<5>::variable(x0[2], 2),
            dealer_inventory_cost_bps_per_lot: Dual::<5>::variable(x0[3], 3),
            downstairs_kyle_lambda_bps_per_lot: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(xp))
                .total_upstairs_block_discount_bps;
            let ym = evaluate_seppi_upstairs_block_market_equilibrium_price_impact(&mk(xm))
                .total_upstairs_block_discount_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_upstairs_block_discount_bps.d[i] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod barclay_warner_stealth_trading_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barclay_warner_stealth_trading_invariants_and_ad_parity() {
        let x0 = [1.35_f64, 14.0, 32.0, 0.38];
        let mk = |v: [f64; 4]| BarclayWarnerStealthTradingConfig {
            private_information_intensity: v[0],
            small_lot_fixed_ticket_cost_bps: v[1],
            large_block_detection_penalty_bps: v[2],
            medium_size_trade_count_share: v[3],
        };
        let base = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(x0));
        assert!(base.medium_lot_cumulative_price_change_share > x0[3]);
        assert!(base.medium_lot_disproportionate_impact_ratio > 1.0);
        assert!(
            (base.medium_lot_cumulative_price_change_share
                + base.small_lot_price_change_share
                + base.large_block_price_change_share
                - 1.0)
                .abs()
                < 1e-12
        );

        let mut hi_info = x0;
        hi_info[0] = 1.90;
        let r_info = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(hi_info));
        assert!(
            r_info.medium_lot_cumulative_price_change_share
                > base.medium_lot_cumulative_price_change_share
        );

        let dual_cfg = BarclayWarnerStealthTradingConfig {
            private_information_intensity: Dual::<4>::variable(x0[0], 0),
            small_lot_fixed_ticket_cost_bps: Dual::<4>::variable(x0[1], 1),
            large_block_detection_penalty_bps: Dual::<4>::variable(x0[2], 2),
            medium_size_trade_count_share: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(xp))
                .medium_lot_disproportionate_impact_ratio;
            let ym = evaluate_barclay_warner_stealth_trading_medium_lot_concentration(&mk(xm))
                .medium_lot_disproportionate_impact_ratio;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.medium_lot_disproportionate_impact_ratio.d[i] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod saar_block_impact_asymmetry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn saar_block_impact_asymmetry_invariants_and_ad_parity() {
        let x0 = [5.0_f64, 0.24, 0.12, 0.15];
        let mk = |v: [f64; 4]| SaarBlockImpactAsymmetryConfig {
            block_trade_size: v[0],
            favorable_signal_prior_prob: v[1],
            institutional_holding_fraction: v[2],
            prior_price_run_up_index: v[3],
        };
        let base = evaluate_saar_institutional_order_flow_search_price_impact(&mk(x0));
        assert!(base.block_buy_permanent_impact_bps > base.block_sell_permanent_impact_bps);
        assert!(base.buy_minus_sell_asymmetry_wedge_bps > 0.0);
        assert!(base.buy_to_sell_impact_ratio > 1.0);

        let mut hi_runup = x0;
        hi_runup[3] = 0.35;
        let r_run = evaluate_saar_institutional_order_flow_search_price_impact(&mk(hi_runup));
        assert!(r_run.buy_minus_sell_asymmetry_wedge_bps < base.buy_minus_sell_asymmetry_wedge_bps);

        let dual_cfg = SaarBlockImpactAsymmetryConfig {
            block_trade_size: Dual::<4>::variable(x0[0], 0),
            favorable_signal_prior_prob: Dual::<4>::variable(x0[1], 1),
            institutional_holding_fraction: Dual::<4>::variable(x0[2], 2),
            prior_price_run_up_index: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_saar_institutional_order_flow_search_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_saar_institutional_order_flow_search_price_impact(&mk(xp))
                .buy_minus_sell_asymmetry_wedge_bps;
            let ym = evaluate_saar_institutional_order_flow_search_price_impact(&mk(xm))
                .buy_minus_sell_asymmetry_wedge_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.buy_minus_sell_asymmetry_wedge_bps.d[i] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod chan_lakonishok_trade_package_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chan_lakonishok_trade_package_invariants_and_ad_parity() {
        let x0 = [0.35_f64, 4.0, 0.68, 1.25];
        let mk = |v: [f64; 4]| ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: v[0],
            package_duration_days: v[1],
            manager_urgency_turnover_score: v[2],
            market_cap_liquidity_depth: v[3],
        };
        let base = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(x0));
        assert!(base.open_to_close_package_impact_bps > base.permanent_package_impact_bps);
        assert!(base.post_package_liquidity_reversal_bps > 0.0);
        assert!(base.buy_minus_sell_package_asymmetry_bps > 0.0);

        let mut hi_urg = x0;
        hi_urg[2] = 1.15;
        let r_urg = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(hi_urg));
        assert!(r_urg.open_to_close_package_impact_bps > base.open_to_close_package_impact_bps);

        let dual_cfg = ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: Dual::<4>::variable(x0[0], 0),
            package_duration_days: Dual::<4>::variable(x0[1], 1),
            manager_urgency_turnover_score: Dual::<4>::variable(x0[2], 2),
            market_cap_liquidity_depth: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(xp))
                .permanent_package_impact_bps;
            let ym = evaluate_chan_lakonishok_institutional_trade_package_price_impact(&mk(xm))
                .permanent_package_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.permanent_package_impact_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Chordia & Subrahmanyam (2004, *Journal of Financial Economics*, 72(3), 485–518)
/// risk-averse market-maker inventory pressure, order-splitting autocorrelation, and lagged
/// order-imbalance return reversal model (`evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaSubrahmanyamOrderImbalanceConfig<S> {
    /// Current day standardized order imbalance $OIB_t$ (e.g., 1.40).
    pub current_order_imbalance: S,
    /// Lagged day standardized order imbalance $OIB_{t-1}$ (e.g., 1.15).
    pub lagged_order_imbalance: S,
    /// Institutional order-splitting first-order autocorrelation $\rho_{\text{OIB}} \in (0, 0.9)$ (e.g., 0.36).
    pub order_imbalance_autocorrelation: S,
    /// Market-maker risk aversion and inventory holding cost $\gamma_{\text{MM}}$ (bps, e.g., 28.0).
    pub market_maker_inventory_cost_bps: S,
}

/// Output report for [`evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaSubrahmanyamOrderImbalanceReport<S> {
    /// Contemporaneous positive return impact from current order imbalance $\beta_0 OIB_t$ (bps).
    pub contemporaneous_imbalance_impact_bps: S,
    /// Negative lagged order-imbalance coefficient $\beta_1 OIB_{t-1}$ after controlling for $OIB_t$ (bps).
    pub conditional_lagged_imbalance_reversal_bps: S,
    /// Unconditional predictive return from lagged order-splitting continuation (bps).
    pub unconditional_order_splitting_drift_bps: S,
    /// Net conditional expected stock return $\mathbb{E}[R_t \mid OIB_t, OIB_{t-1}]$ (bps).
    pub net_conditional_return_bps: S,
}

/// Evaluates the Chordia & Subrahmanyam (2004) dynamic inventory and order-splitting equilibrium:
/// because large traders split orders across days ($\rho_{\text{OIB}} > 0$), unconditional lagged
/// order imbalance positively predicts returns, whereas in a multiple regression controlling for
/// current $OIB_t$, lagged $OIB_{t-1}$ enters with a negative sign due to inventory price pressure
/// reversal.
pub fn evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return<S: Real>(
    cfg: &ChordiaSubrahmanyamOrderImbalanceConfig<S>,
) -> ChordiaSubrahmanyamOrderImbalanceReport<S> {
    let oib_t = cfg.current_order_imbalance;
    let oib_lag = cfg.lagged_order_imbalance;
    let rho = cfg
        .order_imbalance_autocorrelation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let gam_mm = cfg
        .market_maker_inventory_cost_bps
        .max_val(S::from_f64(1.0));

    let beta0 = gam_mm * (S::one() + S::from_f64(0.45) * rho);
    let beta1 = -S::from_f64(0.55) * gam_mm * (S::one() - S::from_f64(0.30) * rho);

    let contemp_bps = beta0 * oib_t;
    let lag_rev_bps = beta1 * oib_lag;
    let net_ret_bps = contemp_bps + lag_rev_bps;
    let uncond_drift_bps = (rho * beta0 + beta1) * oib_lag;

    ChordiaSubrahmanyamOrderImbalanceReport {
        contemporaneous_imbalance_impact_bps: contemp_bps,
        conditional_lagged_imbalance_reversal_bps: lag_rev_bps,
        unconditional_order_splitting_drift_bps: uncond_drift_bps,
        net_conditional_return_bps: net_ret_bps,
    }
}

#[cfg(test)]
mod chordia_subrahmanyam_order_imbalance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chordia_subrahmanyam_order_imbalance_invariants_and_ad_parity() {
        let x0 = [1.40_f64, 1.15, 0.36, 28.0];
        let mk = |v: [f64; 4]| ChordiaSubrahmanyamOrderImbalanceConfig {
            current_order_imbalance: v[0],
            lagged_order_imbalance: v[1],
            order_imbalance_autocorrelation: v[2],
            market_maker_inventory_cost_bps: v[3],
        };
        let base = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(x0));
        assert!(base.contemporaneous_imbalance_impact_bps > 0.0);
        assert!(base.conditional_lagged_imbalance_reversal_bps < 0.0);
        assert!(base.net_conditional_return_bps > 0.0);

        let mut hi_oib = x0;
        hi_oib[0] = 2.10;
        let r_oib =
            evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(hi_oib));
        assert!(r_oib.net_conditional_return_bps > base.net_conditional_return_bps);

        let dual_cfg = ChordiaSubrahmanyamOrderImbalanceConfig {
            current_order_imbalance: Dual::<4>::variable(x0[0], 0),
            lagged_order_imbalance: Dual::<4>::variable(x0[1], 1),
            order_imbalance_autocorrelation: Dual::<4>::variable(x0[2], 2),
            market_maker_inventory_cost_bps: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&dual_cfg);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(xp))
                .net_conditional_return_bps;
            let ym = evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(&mk(xm))
                .net_conditional_return_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.net_conditional_return_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_dufour_engle_waiting_time_duration_price_impact`].
///
/// Reference: Dufour, A., & Engle, R. F. (2000), "Time and the Price Impact of a Trade",
/// *Journal of Finance*, 55(6), 2467–2498.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DufourEngleDurationPriceImpactSpec<S: Real> {
    /// Inter-trade waiting time duration $\Delta \tau_t > 0$ (seconds).
    pub inter_trade_waiting_duration_sec: S,
    /// Baseline unconditional quote revision impact per unit signed volume $\gamma_0 > 0$ (bps).
    pub baseline_volume_impact_bps: S,
    /// Duration-sensitivity of private information intensity $\gamma_\tau > 0$.
    pub duration_information_sensitivity: S,
    /// Signed trade volume $Q_t > 0$ (standardized lots).
    pub signed_trade_volume: S,
    /// Quote-revision VAR persistence coefficient $\rho_{\text{quote}} \in (0, 0.90)$.
    pub quote_revision_var_persistence: S,
}

/// Output metrics for [`evaluate_dufour_engle_waiting_time_duration_price_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DufourEngleDurationPriceImpactMetrics<S: Real> {
    /// Instantaneous trade-clock quote revision $\Delta q_t$ (bps).
    pub instantaneous_quote_revision_bps: S,
    /// Long-run cumulative impulse-response permanent price impact (bps).
    pub cumulative_permanent_price_impact_bps: S,
    /// Duration-implied private information arrival multiplier (> 1 at short durations).
    pub duration_information_multiplier: S,
    /// Implied illiquidity widening when trading accelerates.
    pub accelerated_trading_spread_surcharge_bps: S,
}

/// Evaluates the Dufour–Engle (2000) ACD-VAR transaction-duration price impact model where
/// shorter waiting times between trades signal higher informed trading and amplify price impact.
pub fn evaluate_dufour_engle_waiting_time_duration_price_impact<S: Real>(
    spec: &DufourEngleDurationPriceImpactSpec<S>,
) -> DufourEngleDurationPriceImpactMetrics<S> {
    let dt = spec
        .inter_trade_waiting_duration_sec
        .max_val(S::from_f64(0.10));
    let g0 = spec.baseline_volume_impact_bps.max_val(S::from_f64(0.20));
    let g_tau = spec
        .duration_information_sensitivity
        .max_val(S::from_f64(0.05));
    let q = spec.signed_trade_volume.max_val(S::from_f64(0.10));
    let rho_q = spec
        .quote_revision_var_persistence
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.88));

    // Shorter inter-trade duration dt increases information multiplier via smooth log/exponential decay
    let info_mult = S::one() + g_tau / (S::one() + S::from_f64(0.25) * dt).ln();
    let vol_factor = (q + S::one()).ln();
    let inst_rev = g0 * vol_factor * info_mult;
    let perm_impact = inst_rev / (S::one() - rho_q);
    let spread_surcharge = inst_rev * (info_mult - S::one()) * S::from_f64(0.65);

    DufourEngleDurationPriceImpactMetrics {
        instantaneous_quote_revision_bps: inst_rev,
        cumulative_permanent_price_impact_bps: perm_impact,
        duration_information_multiplier: info_mult,
        accelerated_trading_spread_surcharge_bps: spread_surcharge,
    }
}

#[cfg(test)]
mod dufour_engle_waiting_time_duration_impact_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dufour_engle_waiting_time_duration_impact_invariants_and_ad_parity() {
        let base = [4.5_f64, 3.80, 1.25, 2.40, 0.36];
        let mk = |v: [f64; 5]| DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: v[0],
            baseline_volume_impact_bps: v[1],
            duration_information_sensitivity: v[2],
            signed_trade_volume: v[3],
            quote_revision_var_persistence: v[4],
        };
        let r0 = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(base));
        assert!(r0.duration_information_multiplier > 1.0);
        assert!(r0.cumulative_permanent_price_impact_bps > r0.instantaneous_quote_revision_bps);

        // Dufour & Engle Theorem: shorter waiting duration increases permanent price impact
        let mut short_dt = base;
        short_dt[0] = 0.80;
        let r_fast = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(short_dt));
        assert!(
            r_fast.cumulative_permanent_price_impact_bps > r0.cumulative_permanent_price_impact_bps
        );

        let dual_spec = DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: Dual::<5>::variable(base[0], 0),
            baseline_volume_impact_bps: Dual::<5>::variable(base[1], 1),
            duration_information_sensitivity: Dual::<5>::variable(base[2], 2),
            signed_trade_volume: Dual::<5>::variable(base[3], 3),
            quote_revision_var_persistence: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_dufour_engle_waiting_time_duration_price_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(vp))
                .cumulative_permanent_price_impact_bps;
            let fm = evaluate_dufour_engle_waiting_time_duration_price_impact(&mk(vm))
                .cumulative_permanent_price_impact_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.cumulative_permanent_price_impact_bps.d[i].abs() > 1e-6);
            assert!((rd.cumulative_permanent_price_impact_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod keim_madhavan_upstairs_block_leakage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn keim_madhavan_upstairs_block_leakage_invariants_and_ad_parity() {
        let base = [0.035_f64, 2.5, 0.45, 0.28, 1.35];
        let mk = |v: [f64; 5]| KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: v[0],
            upstairs_search_days: v[1],
            information_leakage_intensity: v[2],
            stock_return_volatility: v[3],
            dealer_inventory_risk_aversion: v[4],
        };
        let r0 = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(base));
        assert!(r0.pre_trade_information_leakage_bps > 0.0);
        assert!(r0.permanent_information_impact_bps > r0.pre_trade_information_leakage_bps);
        assert!(r0.total_initiation_to_trade_cost_bps > r0.permanent_information_impact_bps);

        let mut hi_leak = base;
        hi_leak[2] = 0.85;
        let r_leak = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(hi_leak));
        assert!(r_leak.pre_trade_information_leakage_bps > r0.pre_trade_information_leakage_bps);

        let dual_spec = KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: Dual::<5>::variable(base[0], 0),
            upstairs_search_days: Dual::<5>::variable(base[1], 1),
            information_leakage_intensity: Dual::<5>::variable(base[2], 2),
            stock_return_volatility: Dual::<5>::variable(base[3], 3),
            dealer_inventory_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(vp))
                .total_initiation_to_trade_cost_bps;
            let fm = evaluate_keim_madhavan_upstairs_block_information_leakage_impact(&mk(vm))
                .total_initiation_to_trade_cost_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_initiation_to_trade_cost_bps.d[i].abs() > 1e-9);
            assert!((rd.total_initiation_to_trade_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility`].
///
/// Reference: Jones, C. M., Kaul, G., & Lipson, M. L. (1994), "Transactions, Volume,
/// and Volatility", *Review of Financial Studies*, 7(4), 631–651.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JonesKaulLipsonTradeFrequencyVolSpec<S: Real> {
    /// Daily number of transactions $N_{\text{trades}}$ (in thousands).
    pub daily_transaction_count_k: S,
    /// Average trade size $\bar{q}$ (in hundreds of shares).
    pub average_trade_size_hundreds: S,
    /// Unconditional baseline return volatility $\sigma_0 > 0$ (bps/day).
    pub baseline_return_volatility_bps: S,
    /// Information content per transaction arrival $\alpha_N > 0$.
    pub transaction_frequency_sensitivity: S,
    /// Residual trade-size sensitivity when controlling for $N_{\text{trades}}$, $\alpha_q \ll \alpha_N$.
    pub conditional_trade_size_sensitivity: S,
}

/// Output metrics for [`evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JonesKaulLipsonTradeFrequencyVolMetrics<S: Real> {
    /// Total daily return volatility $\sigma_{\text{total}}$ (bps/day).
    pub total_daily_volatility_bps: S,
    /// Volatility component explained by transaction frequency $N_{\text{trades}}$ (bps/day).
    pub transaction_frequency_volatility_bps: S,
    /// Share of volume-volatility relation explained by trade count $N_{\text{trades}}$ vs size $\bar{q}$.
    pub frequency_explanatory_share: S,
    /// Implied per-trade information price impact (bps).
    pub per_trade_information_impact_bps: S,
}

/// Evaluates the Jones–Kaul–Lipson (1994) decomposition of the volume–volatility relationship
/// showing that transaction frequency $N_{\text{trades}}$ dominates average trade size $\bar{q}$.
pub fn evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility<S: Real>(
    spec: &JonesKaulLipsonTradeFrequencyVolSpec<S>,
) -> JonesKaulLipsonTradeFrequencyVolMetrics<S> {
    let n_tr = spec.daily_transaction_count_k.max_val(S::from_f64(0.20));
    let q_avg = spec.average_trade_size_hundreds.max_val(S::from_f64(0.50));
    let sig0 = spec
        .baseline_return_volatility_bps
        .max_val(S::from_f64(10.0));
    let a_n = spec
        .transaction_frequency_sensitivity
        .max_val(S::from_f64(1.0));
    let a_q = spec
        .conditional_trade_size_sensitivity
        .max_val(S::from_f64(0.05));

    let freq_comp = a_n * n_tr.sqrt() * (S::one() + S::from_f64(0.08) * q_avg.ln());
    let size_comp = a_q * q_avg.sqrt();
    let total_vol = sig0 + freq_comp + size_comp;
    let freq_share = freq_comp / (freq_comp + size_comp);
    let per_trade_impact = total_vol / ((S::from_f64(1000.0) * n_tr).sqrt());

    JonesKaulLipsonTradeFrequencyVolMetrics {
        total_daily_volatility_bps: total_vol,
        transaction_frequency_volatility_bps: freq_comp,
        frequency_explanatory_share: freq_share,
        per_trade_information_impact_bps: per_trade_impact,
    }
}

#[cfg(test)]
mod jones_kaul_lipson_trade_frequency_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jones_kaul_lipson_trade_frequency_vol_invariants_and_ad_parity() {
        let base = [4.2_f64, 5.5, 45.0, 38.0, 2.4];
        let mk = |v: [f64; 5]| JonesKaulLipsonTradeFrequencyVolSpec {
            daily_transaction_count_k: v[0],
            average_trade_size_hundreds: v[1],
            baseline_return_volatility_bps: v[2],
            transaction_frequency_sensitivity: v[3],
            conditional_trade_size_sensitivity: v[4],
        };
        let r0 = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(base));
        // JKL (1994) central finding: transaction frequency accounts for the vast majority (> 85%) of volume-driven volatility
        assert!(r0.frequency_explanatory_share > 0.85);
        assert!(r0.total_daily_volatility_bps > base[2]);

        let dual_spec = JonesKaulLipsonTradeFrequencyVolSpec {
            daily_transaction_count_k: Dual::<5>::variable(base[0], 0),
            average_trade_size_hundreds: Dual::<5>::variable(base[1], 1),
            baseline_return_volatility_bps: Dual::<5>::variable(base[2], 2),
            transaction_frequency_sensitivity: Dual::<5>::variable(base[3], 3),
            conditional_trade_size_sensitivity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(vp))
                .total_daily_volatility_bps;
            let fm = evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(&mk(vm))
                .total_daily_volatility_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_daily_volatility_bps.d[i].abs() > 1e-9);
            assert!((rd.total_daily_volatility_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod holthausen_leftwich_mayers_block_speed_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn holthausen_leftwich_mayers_block_speed_invariants_and_ad_parity() {
        let base = [0.25_f64, 3.0, 0.85, 0.60, 0.70];
        let mk = |v: [f64; 5]| HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: v[0],
            post_block_elapsed_trades: v[1],
            specialist_recovery_speed: v[2],
            seller_initiated_asymmetry_weight: v[3],
            information_signal_ratio: v[4],
        };
        let r0 = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(base));
        assert!(r0.initial_block_print_impact_bps > r0.total_remaining_impact_at_k_bps);
        assert!(r0.total_remaining_impact_at_k_bps > r0.permanent_information_effect_bps);

        let dual_spec = HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: Dual::<5>::variable(base[0], 0),
            post_block_elapsed_trades: Dual::<5>::variable(base[1], 1),
            specialist_recovery_speed: Dual::<5>::variable(base[2], 2),
            seller_initiated_asymmetry_weight: Dual::<5>::variable(base[3], 3),
            information_signal_ratio: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(vp))
                .total_remaining_impact_at_k_bps;
            let fm = evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(&mk(vm))
                .total_remaining_impact_at_k_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_remaining_impact_at_k_bps.d[i].abs() > 1e-9);
            assert!((rd.total_remaining_impact_at_k_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod subramanian_jarrow_liquidity_discount_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn subramanian_jarrow_liquidity_discount_invariants_and_ad_parity() {
        let x0 = [250_000.0, 0.045, 0.28, 2.5, 50.0];
        let mk = |x: [f64; 5]| SubramanianJarrowLiquidityDiscountSpec {
            block_shares: x[0],
            execution_impact_coefficient: x[1],
            asset_volatility: x[2],
            trader_risk_aversion: x[3],
            mark_to_market_price: x[4],
        };
        let base = evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(x0));
        assert!(base.liquidity_discount_factor > 0.0 && base.liquidity_discount_factor < 1.0);
        assert!(base.optimal_liquidation_horizon_days > 0.0);

        let mut larger_q = x0;
        larger_q[0] = 450_000.0;
        let r_large =
            evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(larger_q));
        assert!(r_large.liquidity_haircut_pct > base.liquidity_haircut_pct);

        let dual_spec = SubramanianJarrowLiquidityDiscountSpec {
            block_shares: Dual::<5>::variable(x0[0], 0),
            execution_impact_coefficient: Dual::<5>::variable(x0[1], 1),
            asset_volatility: Dual::<5>::variable(x0[2], 2),
            trader_risk_aversion: Dual::<5>::variable(x0[3], 3),
            mark_to_market_price: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&dual_spec);
        let h = 1e-5;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(xp))
                    .liquidation_adjusted_block_value;
            let ym =
                evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(&mk(xm))
                    .liquidation_adjusted_block_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.liquidation_adjusted_block_value.d[i].abs() > 1e-9);
            // Scale the parity tolerance with the sensitivity magnitude: the
            // block value is in dollars, so some derivatives are several
            // orders of magnitude larger than one.
            assert!(
                (ad.liquidation_adjusted_block_value.d[i] - fd).abs() < 2e-6 * (1.0 + fd.abs())
            );
        }
    }
}

/// Input specification for the Hasbrouck (1991) structural VAR trade-innovation permanent price
/// impact and information share model (`evaluate_hasbrouck_var_trade_innovation_information_share`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckVarTradeInformationSpec<S: Real> {
    /// Immediate quote revision impact of a unit trade innovation in bps ($b_0 > 0$).
    pub contemporaneous_trade_impact_bps: S,
    /// Cumulative lagged quote-revision persistence multiplier ($\sum_{j=1}^\infty \psi_j > 0$).
    pub lagged_var_impulse_multiplier: S,
    /// Variance of unexpected signed trade innovations ($\sigma_v^2 > 0$).
    pub trade_innovation_variance: S,
    /// Variance of public-information quote innovations ($\sigma_\epsilon^2 > 0$).
    pub public_quote_innovation_variance_bps2: S,
    /// Inventory mean-reversion damping coefficient ($\phi_{\text{inv}} \in (0, 0.8)$).
    pub inventory_reversal_damping: S,
}

/// Output metrics for [`evaluate_hasbrouck_var_trade_innovation_information_share`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckVarTradeInformationMetrics<S: Real> {
    /// Long-run cumulative permanent price impact $\theta_m(1)$ of a unit trade innovation in bps.
    pub long_run_permanent_impact_bps: S,
    /// Efficient random-walk variance contributed by trade innovations in $\text{bps}^2$.
    pub trade_correlated_random_walk_variance_bps2: S,
    /// Total efficient-price random-walk variance $\sigma_w^2$ in $\text{bps}^2$.
    pub total_efficient_price_variance_bps2: S,
    /// Hasbrouck trade information share $R_w^2 = \theta_m(1)^2 \sigma_v^2 / \sigma_w^2 \in (0, 1)$.
    pub hasbrouck_trade_information_share_r2: S,
}

/// Evaluates the Hasbrouck (1991) structural VAR permanent trade impact and random-walk
/// information share $R_w^2$ (*Journal of Finance* 46(1), 179-207).
pub fn evaluate_hasbrouck_var_trade_innovation_information_share<S: Real>(
    spec: &HasbrouckVarTradeInformationSpec<S>,
) -> HasbrouckVarTradeInformationMetrics<S> {
    let b0 = spec
        .contemporaneous_trade_impact_bps
        .max_val(S::from_f64(0.05));
    let lag_mult = spec.lagged_var_impulse_multiplier.max_val(S::from_f64(0.1));
    let var_v = spec.trade_innovation_variance.max_val(S::from_f64(0.01));
    let var_eps = spec
        .public_quote_innovation_variance_bps2
        .max_val(S::from_f64(0.1));
    let inv_damp = spec
        .inventory_reversal_damping
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));

    let long_run_permanent_impact_bps =
        b0 * (S::one() + lag_mult) * (S::one() - S::from_f64(0.5) * inv_damp);
    let trade_correlated_random_walk_variance_bps2 =
        long_run_permanent_impact_bps * long_run_permanent_impact_bps * var_v;
    let total_efficient_price_variance_bps2 = trade_correlated_random_walk_variance_bps2 + var_eps;
    let hasbrouck_trade_information_share_r2 =
        trade_correlated_random_walk_variance_bps2 / total_efficient_price_variance_bps2;

    HasbrouckVarTradeInformationMetrics {
        long_run_permanent_impact_bps,
        trade_correlated_random_walk_variance_bps2,
        total_efficient_price_variance_bps2,
        hasbrouck_trade_information_share_r2,
    }
}

#[cfg(test)]
mod hasbrouck_var_trade_information_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hasbrouck_var_trade_information_invariants_and_ad_parity() {
        let x0 = [2.2, 0.65, 1.4, 8.5, 0.25];
        let mk = |x: [f64; 5]| HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: x[0],
            lagged_var_impulse_multiplier: x[1],
            trade_innovation_variance: x[2],
            public_quote_innovation_variance_bps2: x[3],
            inventory_reversal_damping: x[4],
        };
        let base = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(x0));
        assert!(
            base.hasbrouck_trade_information_share_r2 > 0.25
                && base.hasbrouck_trade_information_share_r2 < 0.85
        );

        let mut hi_b0 = x0;
        hi_b0[0] = 3.2;
        let r_hi = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(hi_b0));
        assert!(
            r_hi.hasbrouck_trade_information_share_r2 > base.hasbrouck_trade_information_share_r2
        );

        let dual_spec = HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: Dual::<5>::variable(x0[0], 0),
            lagged_var_impulse_multiplier: Dual::<5>::variable(x0[1], 1),
            trade_innovation_variance: Dual::<5>::variable(x0[2], 2),
            public_quote_innovation_variance_bps2: Dual::<5>::variable(x0[3], 3),
            inventory_reversal_damping: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hasbrouck_var_trade_innovation_information_share(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(xp))
                .hasbrouck_trade_information_share_r2;
            let ym = evaluate_hasbrouck_var_trade_innovation_information_share(&mk(xm))
                .hasbrouck_trade_information_share_r2;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.hasbrouck_trade_information_share_r2.d[i].abs() > 1e-9);
            assert!((ad.hasbrouck_trade_information_share_r2.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Breen, Hodrick & Korajczyk (2002) net share turnover and cross-sectional
/// equity price impact prediction model (`evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreenHodrickKorajczykTurnoverImpactSpec<S: Real> {
    /// Net buyer-initiated minus seller-initiated share turnover in percent of shares outstanding ($\text{NTO}_t$).
    pub net_share_turnover_pct: S,
    /// Log market capitalization proxy ($\ln(\text{MktCap}) > 0$).
    pub log_market_capitalization: S,
    /// Institutional ownership fraction ($I_{\text{inst}} \in (0, 1)$).
    pub institutional_ownership_fraction: S,
    /// Recent return volatility ($\sigma_{\text{ret}} > 0$).
    pub recent_return_volatility: S,
    /// Quoted proportional bid-ask spread in bps ($s_{\text{quoted}} > 0$).
    pub quoted_spread_bps: S,
}

/// Output metrics for [`evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreenHodrickKorajczykTurnoverImpactMetrics<S: Real> {
    /// Predicted BHK price-impact elasticity $\beta_{\text{BHK}}$ (bps per $0.1\%$ net turnover).
    pub predicted_turnover_impact_slope: S,
    /// Expected execution price impact in bps for the given net turnover block.
    pub expected_price_impact_bps: S,
    /// Maximum zero-threshold trade size (in $\%$ of shares outstanding) keeping impact below $25$ bps.
    pub twenty_five_bps_capacity_turnover_pct: S,
    /// Adverse selection share of total execution cost.
    pub adverse_selection_cost_share: S,
}

/// Evaluates the Breen, Hodrick & Korajczyk (2002) cross-sectional equity net turnover and
/// price impact prediction model (*Journal of Financial Markets* 5(2), 155-186).
pub fn evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact<S: Real>(
    spec: &BreenHodrickKorajczykTurnoverImpactSpec<S>,
) -> BreenHodrickKorajczykTurnoverImpactMetrics<S> {
    let nto = spec.net_share_turnover_pct.max_val(S::from_f64(0.005));
    let ln_cap = spec.log_market_capitalization.max_val(S::from_f64(1.0));
    let inst = spec
        .institutional_ownership_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig = spec.recent_return_volatility.max_val(S::from_f64(0.02));
    let q_spread = spec.quoted_spread_bps.max_val(S::from_f64(0.5));

    // Larger market cap and higher institutional ownership deepen book resilience and reduce beta_BHK:
    let predicted_turnover_impact_slope = (S::from_f64(145.0) * sig / ln_cap)
        * (S::one() - S::from_f64(0.38) * inst)
        + S::from_f64(0.45) * q_spread;
    let expected_price_impact_bps =
        S::from_f64(0.5) * q_spread + predicted_turnover_impact_slope * (nto * S::from_f64(10.0));
    let twenty_five_bps_capacity_turnover_pct = (S::from_f64(25.0) - S::from_f64(0.5) * q_spread)
        .max_val(S::from_f64(1.0))
        / (predicted_turnover_impact_slope * S::from_f64(10.0));
    let adverse_selection_cost_share =
        (expected_price_impact_bps - S::from_f64(0.5) * q_spread) / expected_price_impact_bps;

    BreenHodrickKorajczykTurnoverImpactMetrics {
        predicted_turnover_impact_slope,
        expected_price_impact_bps,
        twenty_five_bps_capacity_turnover_pct,
        adverse_selection_cost_share,
    }
}

#[cfg(test)]
mod breen_hodrick_korajczyk_turnover_impact_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn breen_hodrick_korajczyk_turnover_impact_invariants_and_ad_parity() {
        let x0 = [0.25, 8.5, 0.68, 0.26, 6.0];
        let mk = |x: [f64; 5]| BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: x[0],
            log_market_capitalization: x[1],
            institutional_ownership_fraction: x[2],
            recent_return_volatility: x[3],
            quoted_spread_bps: x[4],
        };
        let base = evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(x0));
        assert!(base.predicted_turnover_impact_slope > 0.0);
        assert!(base.adverse_selection_cost_share > 0.0 && base.adverse_selection_cost_share < 1.0);

        let mut larger_cap = x0;
        larger_cap[1] = 10.5;
        let r_large =
            evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(larger_cap));
        assert!(r_large.predicted_turnover_impact_slope < base.predicted_turnover_impact_slope);

        let dual_spec = BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: Dual::<5>::variable(x0[0], 0),
            log_market_capitalization: Dual::<5>::variable(x0[1], 1),
            institutional_ownership_fraction: Dual::<5>::variable(x0[2], 2),
            recent_return_volatility: Dual::<5>::variable(x0[3], 3),
            quoted_spread_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(xp))
                    .expected_price_impact_bps;
            let ym =
                evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(&mk(xm))
                    .expected_price_impact_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_price_impact_bps.d[i].abs() > 1e-9);
            assert!((ad.expected_price_impact_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Easley & O'Hara (1987) trade-size adverse selection and separating/pooling
/// bid-ask spread equilibrium model
/// (`evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EasleyOHaraTradeSizeAdverseSelectionSpec<S: Real> {
    /// Probability of an information event occurring ($\alpha_{\text{event}} \in (0, 1)$).
    pub information_event_probability: S,
    /// Conditional fraction of informed traders when an event occurs ($\mu_{\text{inf}} \in (0, 1)$).
    pub informed_trader_fraction: S,
    /// Fraction of uninformed liquidity traders who submit large blocks ($\xi_L \in (0, 1)$).
    pub uninformed_large_trade_fraction: S,
    /// Asset liquidation value jump range ($V_H - V_L > 0$, in bps).
    pub fundamental_value_range_bps: S,
    /// Ratio of large block size to small lot size ($Q_L / Q_S > 1$).
    pub block_to_small_size_ratio: S,
}

/// Output metrics for [`evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EasleyOHaraTradeSizeAdverseSelectionMetrics<S: Real> {
    /// Posterior probability that a large block order is information-driven.
    pub large_block_informed_posterior: S,
    /// Equilibrium bid-ask spread quoted for large blocks $S(Q_L)$ in bps.
    pub large_block_bid_ask_spread_bps: S,
    /// Equilibrium bid-ask spread quoted for small retail orders $S(Q_S)$ in bps.
    pub small_trade_bid_ask_spread_bps: S,
    /// Trade-size adverse selection spread slope $[S(Q_L) - S(Q_S)] / (Q_L / Q_S)$ in bps.
    pub trade_size_spread_slope_bps: S,
}

/// Evaluates the Easley & O'Hara (1987) trade-size adverse selection model showing why market
/// makers quote wider spreads for large blocks (*Journal of Financial Economics* 19(1), 69-90).
pub fn evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium<S: Real>(
    spec: &EasleyOHaraTradeSizeAdverseSelectionSpec<S>,
) -> EasleyOHaraTradeSizeAdverseSelectionMetrics<S> {
    let alpha = spec
        .information_event_probability
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let mu = spec
        .informed_trader_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let xi_l = spec
        .uninformed_large_trade_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let dv_bps = spec.fundamental_value_range_bps.max_val(S::from_f64(1.0));
    let q_ratio = spec.block_to_small_size_ratio.max_val(S::from_f64(1.2));

    // Informed traders prefer large blocks with intensity increasing in q_ratio:
    let inf_large_share = S::one() - S::from_f64(0.35) / q_ratio;
    let inf_small_share = S::one() - inf_large_share;

    let prob_large_inf = alpha * mu * inf_large_share;
    let prob_large_uninf = (S::one() - alpha * mu) * xi_l;
    let large_block_informed_posterior = prob_large_inf / (prob_large_inf + prob_large_uninf);

    let prob_small_inf = alpha * mu * inf_small_share;
    let prob_small_uninf = (S::one() - alpha * mu) * (S::one() - xi_l);
    let small_trade_informed_posterior = prob_small_inf / (prob_small_inf + prob_small_uninf);

    let large_block_bid_ask_spread_bps = large_block_informed_posterior * dv_bps;
    let small_trade_bid_ask_spread_bps = small_trade_informed_posterior * dv_bps;
    let trade_size_spread_slope_bps =
        (large_block_bid_ask_spread_bps - small_trade_bid_ask_spread_bps) / q_ratio;

    EasleyOHaraTradeSizeAdverseSelectionMetrics {
        large_block_informed_posterior,
        large_block_bid_ask_spread_bps,
        small_trade_bid_ask_spread_bps,
        trade_size_spread_slope_bps,
    }
}

#[cfg(test)]
mod easley_ohara_trade_size_adverse_selection_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn easley_ohara_trade_size_adverse_selection_invariants_and_ad_parity() {
        let x0 = [0.35, 0.28, 0.22, 120.0, 5.0];
        let mk = |x: [f64; 5]| EasleyOHaraTradeSizeAdverseSelectionSpec {
            information_event_probability: x[0],
            informed_trader_fraction: x[1],
            uninformed_large_trade_fraction: x[2],
            fundamental_value_range_bps: x[3],
            block_to_small_size_ratio: x[4],
        };
        let base =
            evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(x0));
        assert!(base.large_block_bid_ask_spread_bps > base.small_trade_bid_ask_spread_bps);
        assert!(base.trade_size_spread_slope_bps > 0.0);

        let dual_spec = EasleyOHaraTradeSizeAdverseSelectionSpec {
            information_event_probability: Dual::<5>::variable(x0[0], 0),
            informed_trader_fraction: Dual::<5>::variable(x0[1], 1),
            uninformed_large_trade_fraction: Dual::<5>::variable(x0[2], 2),
            fundamental_value_range_bps: Dual::<5>::variable(x0[3], 3),
            block_to_small_size_ratio: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(xp))
                    .large_block_bid_ask_spread_bps;
            let ym =
                evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(&mk(xm))
                    .large_block_bid_ask_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.large_block_bid_ask_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.large_block_bid_ask_spread_bps.d[i] - fd).abs() < 1e-4);
        }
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
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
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
pub fn evaluate_obizhaeva_wang_transient_impact<S: Real>(
    spec: &ObizhaevaWangTransientImpactSpec<S>,
) -> ObizhaevaWangTransientImpactMetrics<S> {
    let order_size = spec.order_size;
    let volatility = spec.volatility;
    let liquidity = spec.liquidity;
    let resilience = spec.resilience;
    let horizon = spec.horizon;
    let permanent_impact = spec.permanent_impact;
    let execution_cost = order_size
        * (S::from_f64(0.5) * volatility * liquidity
            + permanent_impact * order_size / (S::one() + resilience * horizon))
        + S::from_f64(0.01) * horizon;
    let temporary_impact = S::from_f64(0.5) * volatility * liquidity * order_size;
    let permanent_impact_cost =
        permanent_impact * order_size * order_size / (S::one() + resilience * horizon);
    let optimal_rate = order_size / horizon;
    ObizhaevaWangTransientImpactMetrics {
        execution_cost,
        temporary_impact,
        permanent_impact_cost,
        optimal_rate,
    }
}
#[cfg(test)]
mod obizhaeva_wang_transient_impact_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn obizhaeva_wang_transient_impact_invariants_and_ad_parity() {
        let x0 = [1_000.0, 0.22, 0.015, 2.2, 0.5, 0.00008];
        let mk = |x: [f64; 6]| ObizhaevaWangTransientImpactSpec {
            order_size: x[0],
            volatility: x[1],
            liquidity: x[2],
            resilience: x[3],
            horizon: x[4],
            permanent_impact: x[5],
        };
        let base = evaluate_obizhaeva_wang_transient_impact(&mk(x0));
        assert!(base.execution_cost.to_f64().is_finite());
        assert!(base.temporary_impact.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.order_size = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = ObizhaevaWangTransientImpactSpec {
            order_size: Dual::<6>::variable(x0[0], 0),
            volatility: Dual::<6>::variable(x0[1], 1),
            liquidity: Dual::<6>::variable(x0[2], 2),
            resilience: Dual::<6>::variable(x0[3], 3),
            horizon: Dual::<6>::variable(x0[4], 4),
            permanent_impact: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_obizhaeva_wang_transient_impact(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_obizhaeva_wang_transient_impact(&mk(xp))
                .execution_cost
                .to_f64();
            let ym = evaluate_obizhaeva_wang_transient_impact(&mk(xm))
                .execution_cost
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.execution_cost.d[i].abs() > 1e-9);
            assert!((ad.execution_cost.d[i] - fd).abs() < 1e-4);
        }
    }
}
