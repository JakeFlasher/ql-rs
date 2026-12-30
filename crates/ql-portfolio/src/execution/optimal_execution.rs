//! Optimal execution schedules, dark-lit routing, predatory trading, and dynamic portfolio execution models.

use crate::allocation::AllocationError;
use crate::execution::positive_or;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::{
    ou_moments::{decay_ratio, exponential_b, exponential_moments},
    quadrature::gauss_legendre,
};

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

// D(t) = cosh(γt) + (a/k) S(t), S(t) = sinh(γt)/γ. The finite
// terminal condition is k Q'(T) + a Q(T) = 0. Scale all four kernels by
// exp(-γt) away from zero so the ratios remain finite at long horizons.
struct FlowModel<T> {
    gamma_sq: T,
    terminal: T,
    reversion: T,
    scaling: T,
}

struct FlowTerms<T> {
    boundary: T,
    slope: T,
    sinh_per_time: T,
    future: T,
    past_per_time: T,
}

// Split off short boundary layers independently of the reporting grid.
fn time_panels<T: Real>(horizon: T, rates: [T; 3]) -> Vec<f64> {
    let mut cuts = vec![0., 1.];
    for rate in rates {
        let x = rate.val() * horizon.val();
        if x > 32. {
            cuts.extend([16. / x, 1. - 16. / x]);
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    cuts
}

impl<T: Real> FlowModel<T> {
    fn new(k: T, phi: T, a: T, reversion: T, horizon: T) -> Self {
        let gamma_sq = phi / k;
        let scaling = if gamma_sq.val() * horizon.val() * horizon.val() < 1e-4 {
            T::zero()
        } else {
            gamma_sq.sqrt()
        };
        Self {
            gamma_sq,
            terminal: a / k,
            reversion,
            scaling,
        }
    }

    fn at(&self, t: T) -> FlowTerms<T> {
        let k = self.reversion * t;
        let a = self.terminal;
        let (cosh, sinh_per_time, future, past_per_time) = if self.scaling.val() == 0. {
            // Expand in γ² for the derivatives at zero inventory penalty.
            // Taking successive differences turns E[u^n] into E[(1-u)^n].
            let x = self.gamma_sq * t * t;
            let moments = exponential_moments(k);
            let mut reflected = moments;
            let mut coefficient = T::one();
            let mut future = T::zero();
            let mut past = T::zero();
            for (n, &moment) in moments.iter().take(8).enumerate() {
                if n % 2 == 0 {
                    future += coefficient * reflected[0];
                } else {
                    future += coefficient * reflected[0] * a * t;
                    past += coefficient * moment;
                    coefficient *= x;
                }
                coefficient = coefficient / (n + 1) as f64;
                for i in 0..7 - n {
                    let next = reflected[i + 1];
                    reflected[i] -= next;
                }
            }
            (sinh_series(x, 0), sinh_series(x, 1), t * future, t * past)
        } else {
            let g = self.scaling * t;
            let discount = (-g).exp();
            let cosh = (T::one() + discount * discount) * 0.5;
            let sinh = decay_ratio(g * 2.);
            let plus = decay_ratio(k + g);
            // Past integrates S(u) exp(-κu), future integrates D(t-u)
            // exp(-κu). Both divided differences are regular at κ = γ.
            let past = if (k - g).val() >= -1. {
                t * discount * exponential_b(k - g, g * 2., 1.)
            } else {
                ((-k).exp() * decay_ratio(g - k) - discount * plus) / (self.scaling * 2.)
            };
            let future = t * (plus + (a - self.scaling) * (t * plus * sinh - discount * past));
            (cosh, sinh, future, past)
        };
        let sinh = t * sinh_per_time;
        FlowTerms {
            boundary: cosh + a * sinh,
            slope: self.gamma_sq * sinh + a * cosh,
            sinh_per_time,
            future,
            past_per_time,
        }
    }

    // Cartea–Jaimungal (11c). Integrate E[alpha²] = mean² + variance.
    fn signal_value(&self, s: &CarteaJaimungalAlphaExecutionSpec<T>, k: T) -> (T, T) {
        let cuts = time_panels(s.horizon, [self.reversion, self.terminal, self.scaling]);
        let rule = gauss_legendre(24);
        let mut mean = T::zero();
        let mut variance = T::zero();
        for panel in cuts.windows(2) {
            let half = (panel[1] - panel[0]) * 0.5;
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let fraction = panel[0] + half * (1. + node);
                let elapsed = s.horizon * fraction;
                let remaining = self.at(s.horizon * (1. - fraction));
                let response = remaining.future / remaining.boundary;
                let contribution = response * response * (weight * half) * s.horizon;
                let twice = self.reversion * elapsed * 2.;
                mean += contribution * (-twice).exp();
                variance += contribution * elapsed * decay_ratio(twice);
            }
        }
        let bonus = variance * s.alpha_volatility * s.alpha_volatility / (k * 4.);
        (
            mean * s.initial_alpha_signal * s.initial_alpha_signal / (k * 4.) + bonus,
            bonus,
        )
    }
}

/// Expected inventories and interval-average selling rates for a direct
/// price-drift signal. The effective terminal cost is a Q(T)² even at a=0,
/// so shares may remain. Permanent impact adds b Q(0)²/2 separately.
pub fn solve_cartea_jaimungal_alpha_execution<T: Real>(
    s: &CarteaJaimungalAlphaExecutionSpec<T>,
) -> CarteaJaimungalAlphaExecutionReport<T> {
    let n = s.num_steps.max(4);
    let dt = s.horizon / n as f64;
    let k = positive_or(s.temporary_impact_k, 1e-8);
    let model = FlowModel::new(
        k,
        s.inventory_penalty_phi.max_val(T::zero()),
        s.terminal_penalty_a.max_val(T::zero()),
        s.alpha_mean_reversion_kappa.max_val(T::zero()),
        s.horizon,
    );
    let x = s.initial_inventory;
    let alpha = s.initial_alpha_signal;
    let times: Vec<_> = (0..=n).map(|j| s.horizon * (j as f64 / n as f64)).collect();
    let terms: Vec<_> = times.iter().map(|&t| model.at(t)).collect();
    let full = &terms[n];
    let mut baseline = Vec::with_capacity(n + 1);
    let mut inventory = Vec::with_capacity(n + 1);
    let mut rates = Vec::with_capacity(n);
    let mut tilt_rates = Vec::with_capacity(n);
    // (D(r+dt)−D(r))/dt via cosh(z)−1 = 2 sinh²(z/2), also at dt=0.
    let half_sinh = if model.scaling.val() == 0. {
        sinh_series(model.gamma_sq * dt * dt * 0.25, 1)
    } else {
        decay_ratio(model.scaling * dt)
    };
    let cosh_increment = model.gamma_sq * dt * 0.5 * half_sinh * half_sinh;
    let mut previous_response = T::zero();
    for (j, &t) in times.iter().enumerate() {
        let left = &terms[j];
        let right = &terms[n - j];
        let discount = (-model.scaling * t).exp();
        let base = x * (discount * right.boundary / full.boundary);
        // Retain the Green function response per dt before adding it to
        // inventory. A small tilt can be below one ulp of the position.
        let response = (right.boundary * left.past_per_time
            + left.sinh_per_time * (-model.reversion * t).exp() * right.future)
            * j as f64
            / (k * 2. * full.boundary);
        if j > 0 {
            let tilt = alpha * (previous_response - response);
            tilt_rates.push(tilt);
            rates[j - 1] += tilt;
        }
        if j < n {
            let end = &terms[n - j - 1];
            let increment = cosh_increment * end.boundary + terms[1].sinh_per_time * end.slope;
            rates.push(x * (discount * increment / full.boundary));
        }
        previous_response = response;
        baseline.push(base);
        inventory.push(base + alpha * response * dt);
    }
    let linear = x * alpha * full.future / full.boundary;
    let (quadratic, bonus) = model.signal_value(s, k);
    let cost =
        (s.permanent_impact_b * 0.5 + k * full.slope / full.boundary) * x * x - linear - quadratic;
    CarteaJaimungalAlphaExecutionReport {
        times,
        inventory_trajectory: inventory,
        baseline_ac_inventory_trajectory: baseline,
        optimal_trading_rates: rates,
        alpha_speculative_tilt_rates: tilt_rates,
        // Scale the whole signal and differentiate the optimal value.
        expected_alpha_capture_pnl: linear + quadratic * 2.,
        expected_execution_cost_net_of_alpha: cost,
        value_function_h0_alpha_variance_bonus: bonus,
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

fn execution_report<T: Real>(
    times: Vec<f64>,
    inventory_schedule: Vec<T>,
    trade_schedule: Vec<T>,
    expected_cost: T,
    cost_variance: T,
    risk_aversion: T,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
    let mean_variance_utility = expected_cost + risk_aversion * cost_variance;
    if inventory_schedule
        .iter()
        .chain(&trade_schedule)
        .chain([&expected_cost, &cost_variance, &mean_variance_utility])
        .any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(OptimalExecutionReport {
        times,
        inventory_schedule,
        trade_schedule,
        expected_cost,
        cost_variance,
        mean_variance_utility,
    })
}

// Change share units only for extreme impact scales. Keep the coordinate
// change constant on the tape and its square within the normal float range.
fn share_unit<T: Real>(impact: T) -> f64 {
    crate::allocation::extreme_unit(impact.val().abs())
        .max(f64::MIN_POSITIVE)
        .sqrt()
}

/// Discrete trade list minimizing `E[cost] + λ Var[cost]`.
pub fn try_almgren_chriss_execution<T: Real>(
    s: &AlmgrenChrissSpec<T>,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.num_steps;
        if n == 0
            || !s.initial_inventory.all_lanes_finite()
            || [
                s.horizon,
                s.volatility,
                s.temporary_impact,
                s.permanent_impact,
                s.risk_aversion,
            ]
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let rows = n.checked_add(1).ok_or(AllocationError::InvalidDimensions)?;
        let dt = s.horizon / n as f64;
        let unit = share_unit(s.temporary_impact);
        let eta = s.temporary_impact / (unit * unit);
        let gamma = s.permanent_impact / (unit * unit);
        let sigma = s.volatility / unit;
        let eta_tilde = eta - gamma * dt * 0.5;
        if dt.val() <= 0.
            || s.temporary_impact.val() <= 0.
            || (n > 1 && (!eta_tilde.all_lanes_finite() || eta_tilde.val() <= 0.))
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let mut inv = Vec::new();
        inv.try_reserve_exact(rows)
            .map_err(|_| AllocationError::InvalidDimensions)?;
        inv.resize(rows, T::zero());
        inv[0] = s.initial_inventory;
        if n > 1 {
            let q = T::sum_products(&[(
                ScaledJetCoeff::from_f64(1.),
                [s.risk_aversion, sigma, sigma, dt, dt],
            )]) / eta_tilde;
            if !q.all_lanes_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            // Almgren–Chriss (16) gives r_i = x_i/x_{i-1} = 1/(2+q-r_{i+1}).
            // Propagating 1-r from the terminal boundary retains tiny q and its jets.
            let mut gap = T::one();
            for ratio in inv[1..n].iter_mut().rev() {
                let step = gap + q;
                *ratio = T::one() / (T::one() + step);
                gap = step * *ratio;
            }
            for i in 1..n {
                inv[i] = inv[i - 1] * inv[i];
            }
        }
        let trades: Vec<_> = inv.windows(2).map(|w| w[0] - w[1]).collect();
        let squares = |xs: &[T]| {
            xs.iter().fold(T::zero(), |a, &x| {
                let y = x * unit;
                a + y * y
            })
        };
        let sum = squares(&trades);
        let (cost, var) = if n == 1 {
            (eta / dt * sum, T::zero())
        } else {
            let x = s.initial_inventory * unit;
            let cost = gamma * x * x * 0.5 + eta_tilde / dt * sum;
            // The first remaining holding has the largest magnitude. If
            // either square loses its scale, contract the full period risk.
            let peak = (inv[1].val() * unit).powi(2);
            let variance = sigma.val() * sigma.val();
            let var = if peak.is_normal()
                && (peak * n as f64).is_finite()
                && variance.is_normal()
                && (variance * dt.val()).is_normal()
            {
                squares(&inv[1..n]) * (sigma * sigma * dt)
            } else {
                inv[1..n].iter().fold(T::zero(), |acc, &holding| {
                    acc + T::sum_products(&[(
                        ScaledJetCoeff::from_f64(1.),
                        [holding, holding, s.volatility, s.volatility, dt],
                    )])
                })
            };
            (cost, var)
        };
        let times = (0..n)
            .map(|k| dt.val() * k as f64)
            .chain([s.horizon.val()])
            .collect();
        execution_report(times, inv, trades, cost, var, s.risk_aversion)
    })
}

pub fn almgren_chriss_execution<T: Real>(s: &AlmgrenChrissSpec<T>) -> OptimalExecutionReport<T> {
    try_almgren_chriss_execution(s).expect("valid Almgren-Chriss inputs")
}

/// Execute on the left endpoint of each supplied interval, liquidating by the last date.
pub fn try_obizhaeva_wang_execution<T: Real>(
    s: &ObizhaevaWangSpec<T>,
) -> Result<OptimalExecutionReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let t = &s.trade_times;
        if t.len() < 2
            || t.iter().any(|x| !x.is_finite())
            || t.windows(2).any(|w| w[1] <= w[0])
            || !(t[t.len() - 1] - t[0]).is_finite()
            || !s.initial_inventory.all_lanes_finite()
            || s.resilience_speed.val() <= 0.
            || [
                s.volatility,
                s.transient_impact,
                s.resilience_speed,
                s.temporary_impact,
                s.risk_aversion,
            ]
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let m = t.len() - 1;
        let rho = s.resilience_speed;
        let kernel = |i: usize, j: usize| (-rho * (t[i] - t[j]).abs()).exp();
        let variance = s.volatility * s.volatility;
        let risk = s.risk_aversion * variance;
        let mut trades = vec![T::zero(); m];
        if m > 1 {
            if s.transient_impact.val() == 0. && s.temporary_impact.val() == 0. && risk.val() == 0.
            {
                // All schedules tie. Retain the uniform split for the zero-cost book.
                trades[1..].fill(s.initial_inventory / m as f64);
            } else {
                // Eliminate q_0 = X - sum(q_i) before solving. For i <= j the
                // reduced transient kernel is (1-exp(-rho*t_i))*(1+exp(-rho*(t_j-t_i))).
                // Divide through by rho only when slow transient impact dominates.
                // Otherwise this would introduce a spurious 1/rho in the risk terms.
                let span = t[m - 1] - t[0];
                let scaled = rho.val() * span < 0.05
                    && s.temporary_impact.val().max(risk.val() * span)
                        <= s.transient_impact.val() * (rho.val() * span);
                let divisor = if scaled { rho } else { T::one() };
                let eta = s.temporary_impact / divisor * 2.;
                let risk = risk / divisor * 2.;
                let mut a = vec![vec![T::zero(); m - 1]; m - 1];
                let mut rhs = vec![T::zero(); m - 1];
                for i in 1..m {
                    let dt = t[i] - t[0];
                    let decay = if scaled {
                        decay_ratio(rho * dt) * dt
                    } else {
                        -(-rho * dt).exp_m1()
                    };
                    let transient = s.transient_impact * decay;
                    rhs[i - 1] = transient + eta;
                    for j in i..m {
                        let h = transient * (T::one() + kernel(i, j))
                            + risk * dt
                            + if i == j { eta * 2. } else { eta };
                        a[i - 1][j - 1] = h;
                        a[j - 1][i - 1] = h;
                    }
                }
                let weights = crate::allocation::checked_dense_solve(&a, &rhs)
                    .map_err(|_| AllocationError::SingularCovariance)?;
                for (q, w) in trades[1..].iter_mut().zip(weights) {
                    *q = s.initial_inventory * w;
                }
            }
        }
        let mut inv = vec![T::zero(); m + 1];
        inv[0] = s.initial_inventory;
        for i in (1..m).rev() {
            inv[i] = trades[i] + inv[i + 1];
        }
        trades[0] = inv[0] - inv[1];
        let mut cost = T::zero();
        let mut var = T::zero();
        for i in 0..m {
            cost += s.temporary_impact * trades[i] * trades[i];
            for j in 0..m {
                cost += s.transient_impact * kernel(i, j) * trades[i] * trades[j] * 0.5;
            }
            var += variance * (t[i + 1] - t[i]) * inv[i + 1] * inv[i + 1];
        }
        execution_report(t.clone(), inv, trades, cost, var, s.risk_aversion)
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
    /// Entry (i,j) is the decrease in price i caused by selling a unit of asset j.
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

/// Multivariate discrete trade list minimizing `E[cost] + λ Var[cost]`.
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

    let units: Vec<_> = (0..d)
        .map(|i| share_unit(s.temporary_impact[i][i]))
        .collect();
    let initial = &s.initial_inventory;
    let scaled;
    let s = if units.iter().any(|&u| u != 1.) {
        // Xᵢ → uᵢ Xᵢ requires every quadratic form to transform by 1/(uᵢuⱼ).
        let mut book = s.clone();
        for (i, &u) in units.iter().enumerate() {
            book.initial_inventory[i] = initial[i] * u;
            for (j, &v) in units.iter().enumerate() {
                let scale = u * v;
                book.temporary_impact[i][j] = s.temporary_impact[i][j] / scale;
                book.permanent_impact[i][j] = s.permanent_impact[i][j] / scale;
                book.covariance[i][j] = s.covariance[i][j] / scale;
            }
        }
        scaled = book;
        &scaled
    } else {
        s
    };
    let mut h_tilde = vec![vec![T::zero(); d]; d];
    let mut g_sym = vec![vec![T::zero(); d]; d];
    let mut g_skew = vec![vec![T::zero(); d]; d];
    for i in 0..d {
        for j in 0..d {
            let hs = (s.temporary_impact[i][j] + s.temporary_impact[j][i]) * 0.5;
            if n == 1 {
                // There is no later execution on which permanent impact can act.
                h_tilde[i][j] = hs;
                continue;
            }
            let gs = (s.permanent_impact[i][j] + s.permanent_impact[j][i]) * 0.5;
            h_tilde[i][j] = hs - gs * dt * 0.5;
            g_sym[i][j] = gs;
            // AC Appendix A contracts xᵀ Γᵃ n. Our trade-first form needs its transpose.
            g_skew[i][j] = (s.permanent_impact[j][i] - s.permanent_impact[i][j]) * 0.5;
        }
        if h_tilde[i][i].val() <= 0.0 || s.covariance[i][i].val() < 0.0 {
            return Err(AllocationError::InvalidDimensions);
        }
    }
    crate::allocation::validate_covariance(&s.covariance, true)?;
    crate::allocation::validate_covariance(&h_tilde, true)?;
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
        // A skew permanent impact can make the full trajectory Hessian
        // indefinite even when every single-period impact is positive.
        if g_skew.iter().flatten().any(|x| x.val() != 0.) {
            crate::allocation::validate_covariance(&a, false)?;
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
    if units.iter().any(|&u| u != 1.) {
        inv[0].copy_from_slice(initial);
        for row in inv[1..].iter_mut().chain(&mut trades) {
            for (value, &unit) in row.iter_mut().zip(&units) {
                *value = *value / unit;
                if !value.all_lanes_finite() {
                    return Err(AllocationError::SingularCovariance);
                }
            }
        }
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

// Kratz–Schöneborn (12). E(u) = exp(−θu/2) sinh(γu)/γ in time to expiry.
// E and E' below both carry the same exp(−gap u) scaling.
struct DarkCurve<T> {
    theta: T,
    risk: T,
    gamma_sq: T,
    gamma: T,
    gap: T,
}

impl<T: Real> DarkCurve<T> {
    fn new(theta: T, risk: T, horizon: T) -> Self {
        let beta = theta * 0.5;
        let gamma_sq = beta * beta + risk;
        let (gamma, gap) = if gamma_sq.val() * horizon.val() * horizon.val() < 0.0025 {
            (T::zero(), T::zero())
        } else {
            let gamma = gamma_sq.sqrt();
            (gamma, risk / (gamma + beta))
        };
        Self {
            theta,
            risk,
            gamma_sq,
            gamma,
            gap,
        }
    }

    fn kernel(&self, t: T) -> (T, T) {
        if self.gamma.val() == 0. {
            let x = self.gamma_sq * t * t;
            let beta = self.theta * 0.5;
            let decay = (-beta * t).exp();
            let e = t * decay * sinh_series(x, 1);
            (e, decay * sinh_series(x, 0) - beta * e)
        } else {
            let z = self.gamma * t * 2.;
            let e = t * decay_ratio(z);
            (e, self.gap * e + (-z).exp())
        }
    }

    // Reciprocal lit-only speed per share. The minimum position left after
    // a dark fill is B(t) times the adverse selection charge divided by 2η.
    fn lit_time(&self, t: T) -> T {
        let x = self.risk * t * t;
        if x.val() < 0.0025 {
            t * sinh_series(x, 1) / sinh_series(x, 0)
        } else {
            let a = self.risk.sqrt();
            (a * t).tanh() / a
        }
    }

    // ∫E near zero. Expand only the hyperbolic sine in the integral.
    fn small_integral(&self, t: T) -> T {
        let m = exponential_moments(self.theta * t * 0.5);
        let x = self.gamma_sq * t * t;
        t * t
            * (1..=5).rev().fold(m[11], |v, j| {
                m[2 * j - 1] + v * x / (2 * j * (2 * j + 1)) as f64
            })
    }

    // Kratz (2012), (25)–(28). Until the first fill, in remaining time,
    // x'' + θ x' − risk x = θ b. Its basis E, F = E' + θ E, G = ∫F
    // has F' = risk E. All terms below are scaled as in kernel().
    fn basis(&self, t: T) -> [T; 3] {
        let (e, de) = self.kernel(t);
        let f = de + self.theta * e;
        let g = if self.gamma.val() == 0. {
            e + self.theta * self.small_integral(t)
        } else {
            let w = self.gap / (self.gamma * 2.);
            let z = self.gap * t;
            t * ((T::one() - w) * decay_ratio(z)
                + w * (-z).exp() * decay_ratio((self.gamma + self.theta * 0.5) * t))
        };
        [e, f, g]
    }

    fn at_first_fill<const N: usize>(&self, h: T, f: impl Fn(T) -> [T; N]) -> [T; N] {
        let cuts = time_panels(h, [self.theta, self.gamma, self.gap]);
        let rule = gauss_legendre(24);
        let mut total = [T::zero(); N];
        for panel in cuts.windows(2) {
            let half = (panel[1] - panel[0]) * 0.5;
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let elapsed = h * (panel[0] + half * (1. + node));
                let mass = (-self.theta * elapsed).exp() * (weight * half);
                for (sum, value) in total.iter_mut().zip(f(elapsed)) {
                    *sum += value * mass;
                }
            }
        }
        total.map(|sum| sum * self.theta * h)
    }

    // h is the time over which the unfilled strategy still uses the dark
    // pool. At h it joins the lit schedule at inventory b B(T−h), speed b.
    fn route(&self, x: T, t: T, b: T, lit: T) -> Option<(T, T)> {
        if self.theta.val() == 0. && !self.theta.has_nonzero_derivative_lanes()
            || x.val() <= (b * lit).val() && b.val() > 0.
        {
            return Some((x / lit, T::zero()));
        }
        let residual = |h: T| {
            let [_, f, g] = self.basis(h);
            x * (-self.gap * h).exp() - b * (g + self.lit_time(t - h) * f)
        };
        let full = b.val() == 0. || TapeScope::probe(|| residual(t).val()) >= 0.;
        let h = if full {
            t
        } else {
            let root =
                ql_math::brent_solve(|h| residual(T::from_f64(h)).val(), 0., t.val(), 0., 128)
                    .ok()?;
            let slope = TapeScope::probe(|| {
                let [e, f, _] = self.basis(T::from_f64(root));
                let u = self.lit_time(t - root);
                (-b * self.risk * u * (e + u * f)).val()
            });
            ql_ad::try_ift_lift_1d_iterated(root, slope, residual).ok()?
        };
        let end = if full {
            T::zero()
        } else {
            self.lit_time(t - h)
        };
        // Close to the no-submission boundary compute the savings directly.
        // Variation of constants gives the slowdown as the first-fill
        // expectation of the lit-only rate per share times the dark order.
        if !full && self.gap.val() * h.val() < 1. {
            let lit_curve = Self::new(T::zero(), self.risk, t);
            let denom = lit_curve.kernel(t).0;
            let [filled, gain] = self.at_first_fill(h, |elapsed| {
                let rem = h - elapsed;
                let [_, f, g] = self.basis(rem);
                let order =
                    b * ((self.gap * rem).exp() * (g + end * f) - self.lit_time(t - elapsed));
                let rate = x
                    * (-lit_curve.gap * elapsed).exp()
                    * (lit_curve.kernel(t - elapsed).1 / denom);
                [order, order * (rate - b)]
            });
            let filled = filled.max_val(T::zero());
            let rate = x / lit - (gain + b * filled) / x;
            return Some((rate, filled));
        }
        let (e, de) = self.kernel(h);
        let speed = de / e;
        // J = ∫ exp(−θs) E(h−s)/E(h) ds. At zero fees θJ is
        // the expected fill fraction, including in the rapid-decay limit.
        let a = self.gap;
        let c = self.theta + a;
        let small = self.gamma_sq.val() * h.val() * h.val() < 0.0025;
        let j = if small {
            e * (a * h).exp() - speed * self.small_integral(h)
        } else {
            h * (decay_ratio(c * h) - (-c * h).exp() * decay_ratio(a * h)) / (self.gamma * 2. * e)
        };
        let neutral_fill = x * (self.theta * j);
        if x.val() == 0. || b.val() == 0. && !b.has_nonzero_derivative_lanes() {
            return Some((x * speed, neutral_fill));
        }
        let rate = (x - b * end) * speed + b * (self.theta + self.risk * end) * j;
        // A fill leaves a lit-only position. Integrate only the adverse
        // selection correction against the first-arrival density.
        let [withheld] = self.at_first_fill(h, |elapsed| {
            let rem = h - elapsed;
            let left = (-a * elapsed).exp();
            let right = (-c * rem).exp();
            let v = right * (self.kernel(elapsed).0 / e);
            // Interpolate the two endpoints. Factor (1−u−v)/risk
            // to retain the response even at zero inventory penalty.
            let w = if small {
                let u = left * (self.kernel(rem).0 / e);
                u * self.small_integral(h) - self.small_integral(rem)
            } else {
                let diff = decay_ratio(a * elapsed) * decay_ratio(c * rem)
                    - left * right * decay_ratio(a * rem) * decay_ratio(c * elapsed);
                elapsed * rem * diff / (self.gamma * 2. * e)
            };
            [self.lit_time(t - elapsed) - end * v + self.theta * w]
        });
        Some((rate, neutral_fill - b * withheld))
    }
}

pub fn try_optimal_dark_lit_execution<T: Real>(
    s: &DarkLitRoutingSpec<T>,
) -> Result<DarkLitRoutingReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.num_steps;
        let rows = n.checked_add(1).ok_or(AllocationError::InvalidDimensions)?;
        std::alloc::Layout::array::<T>(rows).map_err(|_| AllocationError::InvalidDimensions)?;
        if n == 0
            || !s.initial_inventory.all_lanes_finite()
            || !s.lit_permanent_impact.all_lanes_finite()
            || s.horizon.val() <= 0.
            || s.lit_temporary_impact.val() <= 0.
            || [
                s.horizon,
                s.volatility,
                s.lit_temporary_impact,
                s.dark_fill_intensity,
                s.risk_aversion,
            ]
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let horizon = s.horizon;
        let eta = s.lit_temporary_impact;
        let theta = s.dark_fill_intensity;
        let risk = s.risk_aversion * s.volatility * s.volatility / eta;
        let curve = DarkCurve::new(theta, risk, horizon);
        let z = curve.gamma_sq * horizon * horizon;
        if !z.all_lanes_finite() {
            return Err(AllocationError::SingularCovariance);
        }
        let denom = curve.kernel(horizon).0;
        let mut times = Vec::with_capacity(rows);
        let mut pre_fill = Vec::with_capacity(rows);
        let mut exp_inv = Vec::with_capacity(rows);
        let mut lit_rate = Vec::with_capacity(rows);
        for k in 0..=n {
            let frac = k as f64 / n as f64;
            let t = horizon * frac;
            let rem = horizon * (1. - frac);
            let (e, de) = curve.kernel(rem);
            let decay = (-curve.gap * t).exp();
            let ratio = decay * (e / denom);
            let rate = decay * (de / denom);
            let x = s.initial_inventory * ratio;
            let expected = x * (-theta * t).exp();
            let speed = s.initial_inventory * rate;
            if [x, expected, speed].iter().any(|v| !v.all_lanes_finite()) {
                return Err(AllocationError::SingularCovariance);
            }
            times.push(t.val());
            pre_fill.push(x);
            exp_inv.push(expected);
            lit_rate.push(speed);
        }
        let perm_cost = s.lit_permanent_impact * s.initial_inventory * s.initial_inventory * 0.5;
        let expected_total_cost = eta * s.initial_inventory * lit_rate[0] + perm_cost;
        if !expected_total_cost.all_lanes_finite() {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(DarkLitRoutingReport {
            times,
            pre_fill_inventory_schedule: pre_fill.clone(),
            expected_inventory_schedule: exp_inv,
            lit_trading_rate_schedule: lit_rate,
            dark_pool_order_schedule: pre_fill,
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

/// Single-asset Kratz–Schöneborn liquidation with [Kratz (2012), Eq. 69](https://arxiv.org/pdf/1204.2498#page=19)
/// charging the stated basis points per dark fill. Impact coefficients and
/// daily volatility are in return units. The separate capital overlay is
/// illustrative. The fill fraction measures expected executed shares.
pub fn evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool<T: Real>(
    s: &MitchellPedersenKratzDarkPoolSpiralSpec<T>,
) -> MitchellPedersenKratzDarkPoolSpiralReport<T> {
    let t = positive_or(s.execution_horizon_days, 1e-8);
    let q = s.initial_inventory_shares;
    let sign = if q.val() < 0. { -1. } else { 1. };
    let x = q * sign;
    let eta = positive_or(s.lit_temporary_impact_eta, 1e-12);
    let risk =
        s.risk_aversion_lambda.max_val(T::zero()) * s.daily_volatility * s.daily_volatility / eta;
    let theta = s.dark_pool_poisson_intensity.max_val(T::zero());
    let psi = s.dark_pool_adverse_selection_bps.max_val(T::zero()) * 1e-4;
    let b = psi * 0.5 / eta;
    let curve = DarkCurve::new(theta, risk, t);
    let lit = curve.lit_time(t);
    let dark_size = if theta.val() > 0. {
        (x - b * lit).max_val(T::zero()) * sign
    } else {
        T::zero()
    };
    let (speed, filled) = TapeScope::rollback_on_err(|| curve.route(x, t, b, lit).ok_or(()))
        .unwrap_or_else(|_| {
            let nan = T::from_f64(f64::NAN);
            (nan, nan)
        });
    let fill = if x.val() > 0. { filled / x } else { T::zero() };
    let permanent = s.lit_permanent_impact_gamma * 0.5 * x * x;
    let lit_cost = s.reference_price * (permanent + eta * x * (x / lit));
    // Homogeneity in (x, ψ) and V_x = 2η v(0), V_ψ = E[dark shares]
    // give V = η x v(0) + ψ E[dark shares] / 2.
    let dark_cost = s.reference_price * (permanent + eta * x * speed + psi * 0.5 * filled);
    let reduction = if lit_cost.val() == 0. {
        T::zero()
    } else {
        (lit_cost - dark_cost) / lit_cost.abs() * 100.
    };
    let initial_discount =
        (s.risk_aversion_lambda * s.daily_volatility * s.initial_inventory_shares
            / s.specialist_immediate_capital.max_val(T::from_f64(1e-8)))
        .abs()
            * T::from_f64(1e4);
    let cap_arrival_frac = -(-s.capital_arrival_speed_beta * t).exp_m1();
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
        initial_lit_trading_rate: speed * sign,
        initial_dark_pool_submission_size: dark_size,
        mitchell_pedersen_initial_fire_sale_discount_bps: initial_discount,
        mitchell_pedersen_horizon_fire_sale_discount_bps: horizon_discount,
        dislocation_recovery_half_life_days: T::from_f64(2.0).ln()
            / s.capital_arrival_speed_beta.max_val(T::from_f64(1e-8)),
        total_spiral_adjusted_shortfall: dark_cost
            + horizon_discount * T::from_f64(1e-4) * x * s.reference_price,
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
    let n = spec.returns.len() as f64;
    let origin = spec.returns.first().copied().unwrap_or_else(T::zero);
    let scale = spec
        .returns
        .iter()
        .map(|r| (r.val() - origin.val()).abs())
        .fold(0., f64::max);
    let unit = if scale > 0. { scale } else { 1. };
    let mean = spec
        .returns
        .iter()
        .fold(T::zero(), |a, &r| a + (r - origin) / unit)
        / n;
    let mut previous = None;
    let (mut single, mut pairs, mut products) = (T::zero(), T::zero(), T::zero());
    for &r in &spec.returns {
        let d = (r - origin) / unit - mean;
        single += d * d;
        if let Some(last) = previous {
            let pair = d + last;
            pairs += pair * pair;
            products += d * d * last * last;
        }
        previous = Some(d);
    }
    // Lo & MacKinlay (1988): for q=2 and estimated drift, m is
    // 2(n−1)(1−2/n), and the sole robust lag has coefficient one.
    let one_period = single / (n - 1.);
    let overlapping = pairs / (2. * (n - 1.) * (1. - 2. / n));
    let vr2 = overlapping / one_period;
    let var1 = one_period * unit * unit;
    let var2 = overlapping * unit * unit;
    let z_homo = (vr2 - 1.) * n.sqrt();
    let theta_var = (products / single / single) * n;
    let z_star = z_homo / theta_var.sqrt();

    let dy = positive_or(spec.steady_state_dividend_yield, 1e-6);
    let rho = T::one() / (T::one() + dy);
    let multiplier = |phi: T| (T::one() + dy) / ((T::one() - phi) + dy);
    let cf_mult = multiplier(spec.dividend_growth_ar1_phi);
    let dr_mult = multiplier(spec.discount_rate_ar1_phi);
    let eq_dp =
        dy.ln() - dy.ln_1p() / dy * (T::one() + dy) - spec.expected_dividend_growth * cf_mult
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
    let cov = spec.covariance_3x3.map(|r| r.to_vec());
    let budgets = spec.target_risk_budgets;
    let solution = crate::allocation::try_risk_budgeting_weights(&cov, &budgets)
        .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); 3]);
    let w = [solution[0], solution[1], solution[2]];
    let (port_vol, rc) = crate::allocation::euler_risk_contributions(&cov, &w);
    let rrc = core::array::from_fn(|i| rc[i] / port_vol);
    let unit = budgets.iter().map(|b| b.val()).fold(0., f64::max);
    let raw = budgets.map(|b| b / unit);
    let sum = raw[0] + raw[1] + raw[2];
    let b = raw.map(|x| x / sum);
    let vols: [T; 3] = core::array::from_fn(|i| cov[i][i].sqrt());
    let inv = vols.map(|x| T::one() / x);
    let inv_vol_w = inv.map(|x| x / (inv[0] + inv[1] + inv[2]));
    // At the optimum x = w / sigma(w) and x' Sigma x = sum(b) = 1.
    let mut spinu_obj = T::from_f64(0.5);
    let mut l1_err = T::zero();
    let mut dr = T::zero();
    for i in 0..3 {
        spinu_obj -= b[i] * (w[i].ln() - port_vol.ln());
        l1_err += (rrc[i] - b[i]).abs();
        dr += w[i] * vols[i] / port_vol;
    }
    let w_err = (w[0] + w[1] + w[2] - T::one()).abs();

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

/// Single-view update. The posterior weights leave the residual cash implicit.
pub fn evaluate_meucci_black_litterman_woodbury_equivalence<T: Real>(
    spec: &MeucciBlackLittermanWoodburySpec<T>,
) -> MeucciBlackLittermanWoodburyReport<T> {
    let cov = &spec.covariance_3x3;
    let p = &spec.view_pick_vector;
    let tau = spec.tau_scalar.max_val(T::zero());
    let omega = spec.view_uncertainty_omega.max_val(T::zero());
    let delta = positive_or(spec.risk_aversion_delta, 1e-6);
    let dot = |x: &[T; 3], y: &[T; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let pi = cov.map(|row| delta * dot(&row, &spec.market_cap_weights));
    let prior = cov.map(|row| row.map(|x| x * tau));
    let cross = prior.map(|row| dot(&row, p));
    let scale = cross
        .iter()
        .fold(omega.val().abs(), |a, b| a.max(b.val().abs()));
    let scaled = cross.map(|v| v / scale);
    let variance = dot(p, &scaled) + omega / scale;
    let innovation = spec.view_target_q - dot(p, &pi);
    let gain = scaled.map(|v| v / variance);
    let mu_wood = core::array::from_fn(|i| pi[i] + gain[i] * innovation);
    let tilt = (innovation / scale) * tau / variance / delta;
    let w_opt = core::array::from_fn(|i| spec.market_cap_weights[i] + p[i] * tilt);
    let tilt_l1 = p.iter().fold(T::zero(), |a, &x| a + (x * tilt).abs());

    // Multiply the precision equations by the prior covariance and keep
    // the view multiplier as a fourth unknown. This also covers Ω=0.
    let mut system = vec![vec![T::zero(); 8]; 4];
    for i in 0..3 {
        system[i][i] = T::one();
        system[i][3] = -scaled[i];
        system[i][4] = pi[i];
        system[i][5..].copy_from_slice(&prior[i]);
    }
    system[3][..3].copy_from_slice(p);
    system[3][3] = omega / scale;
    system[3][4] = spec.view_target_q;
    let mut mu_prec = [T::from_f64(f64::NAN); 3];
    let mut eq_err = T::zero();
    if crate::allocation::reduce_augmented(&mut system, 0.).is_ok() {
        for i in 0..3 {
            mu_prec[i] = system[i][4];
            eq_err += (mu_wood[i] - mu_prec[i]).abs();
            for j in 0..3 {
                let posterior = prior[i][j] - gain[i] * cross[j];
                eq_err += (posterior - system[i][5 + j]).abs();
            }
        }
    } else {
        eq_err = T::from_f64(f64::NAN);
    }
    let post_view_ret = dot(p, &mu_wood);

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

// n=0 gives cosh(sqrt(x)), n=1 gives sinh(sqrt(x))/sqrt(x).
// n=3 evaluates the residual used by the integrated inventory variance.
pub(crate) fn sinh_series<T: Real>(x: T, n: usize) -> T {
    let mut p = T::one();
    for j in (1..=5).rev() {
        let k = 2 * j + n;
        p = T::one() + p * x / ((k - 1) * k) as f64;
    }
    p
}

struct ContinuousAc<T> {
    urgency: T,
    quartiles: [T; 3],
    initial_velocity: T,
    permanent: T,
    temporary: T,
    variance: T,
    objective: T,
    twap: T,
    gain: T,
}

// CARA with absolute risk aversion λ minimizes E[cost] + λ Var[cost]/2.
// The initial slope and minimized cost both use F = z coth z, z = κT.
fn continuous_ac<T: Real>(
    inventory: T,
    horizon: T,
    sigma: T,
    eta: T,
    gamma: T,
    lambda: T,
) -> ContinuousAc<T> {
    let lambda = lambda.max_val(T::zero());
    let eta = positive_or(eta, 1e-8);
    let horizon = positive_or(horizon, 1e-6);
    let unit = share_unit(eta);
    let eta = eta / (unit * unit);
    let gamma = gamma / (unit * unit);
    let sigma = sigma / unit;
    let urgency_sq = lambda * 0.5 * sigma * sigma / eta;
    let urgency = urgency_sq.sqrt();
    let x = urgency_sq * horizon * horizon;
    let remaining = [0.75, 0.5, 0.25];
    let (quartiles, f, v, gain) = if x.val() < 0.0025 {
        // Work in z² to keep the smooth zero-risk derivatives of the path
        // and costs, even though urgency itself has a square-root boundary.
        let s = sinh_series(x, 1);
        let q = remaining.map(|r| sinh_series(x * (r * r), 1) * r / s);
        let f = sinh_series(x, 0) / s;
        let v = sinh_series(x * 4., 3) / (s * s * 3.);
        let gain = x
            * x
            * (T::from_f64(1. / 45.)
                + x * (T::from_f64(1. / 630.) + x * (T::from_f64(1. / 22680.) + x / 1496880.)))
            / s;
        (q, f, v, gain)
    } else {
        let z = urgency * horizon;
        let decay = (-z * 2.).exp();
        let denominator = -(-z * 2.).exp_m1();
        let q =
            remaining.map(|r| (-z * (1. - r)).exp() * (-(-z * (2. * r)).exp_m1()) / denominator);
        let coth = (T::one() + decay) / denominator;
        let f = z * coth;
        let v = coth * 0.5 / z - decay * 2. / (denominator * denominator);
        (q, f, v, T::one() + x / 3. - f)
    };
    let exposure = inventory * unit;
    let square = exposure * exposure;
    let scale = eta * square / horizon;
    let permanent = gamma * square * 0.5;
    ContinuousAc {
        urgency,
        quartiles,
        initial_velocity: -inventory * f / horizon,
        permanent,
        temporary: scale * (f - x * v),
        variance: sigma * sigma * square * horizon * v,
        objective: permanent + scale * f,
        twap: permanent + scale * (T::one() + x / 3.),
        gain: scale * gain,
    }
}

/// Continuous-time liquidation with risk cost `λ Var[shortfall]/2`.
pub fn evaluate_gueant_almgren_chriss_hyperbolic_liquidation<T: Real>(
    spec: &GueantAlmgrenChrissHyperbolicSpec<T>,
) -> GueantAlmgrenChrissHyperbolicReport<T> {
    let x0 = spec.initial_inventory_x0;
    let ac = continuous_ac(
        x0,
        spec.horizon_years_t,
        spec.asset_volatility_sigma,
        spec.temporary_impact_eta,
        spec.permanent_impact_gamma,
        spec.risk_aversion_lambda,
    );
    let quartiles = ac.quartiles.map(|q| x0 * q);
    GueantAlmgrenChrissHyperbolicReport {
        urgency_parameter_kappa: ac.urgency,
        inventory_quartiles_q1_q2_q3: quartiles,
        midpoint_frontloading_vs_twap: x0 * 0.5 - quartiles[1],
        optimal_expected_shortfall: ac.permanent + ac.temporary,
        optimal_shortfall_variance: ac.variance,
        optimal_mean_variance_objective: ac.objective,
        twap_mean_variance_objective: ac.twap,
        ac_utility_gain_over_twap: ac.gain,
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
    let [v0, v1, v2] = spec.sample_volatilities.map(|v| v.max_val(T::zero()));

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
    let gamma_hat = T::from_f64(2.) * (d01 * d01 + d02 * d02 + d12 * d12);
    let delta = crate::allocation::ledoit_wolf_intensity(
        spec.asymptotic_pi_hat - spec.asymptotic_rho_hat,
        gamma_hat,
        spec.sample_observations_t.max_val(T::one()),
    );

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
    let ac = continuous_ac(
        spec.initial_shares_x0,
        spec.liquidation_horizon_t,
        spec.asset_price_volatility_sigma,
        spec.temporary_impact_eta,
        spec.permanent_impact_gamma.max_val(T::zero()),
        spec.cara_risk_aversion_lambda,
    );
    AlmgrenChrissCaraExecutionReport {
        urgency_parameter_kappa: ac.urgency,
        characteristic_half_life_tau: if ac.urgency.val() == 0. {
            T::from_f64(f64::INFINITY)
        } else {
            T::from_f64(std::f64::consts::LN_2) / ac.urgency
        },
        mid_horizon_remaining_inventory_ratio: ac.quartiles[1],
        permanent_impact_expected_cost: ac.permanent,
        temporary_impact_expected_cost: ac.temporary,
        total_expected_implementation_shortfall: ac.permanent + ac.temporary,
        implementation_shortfall_variance: ac.variance,
        cara_certainty_equivalent_cost: ac.objective,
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

// A unit-budget GMV is stationary along every pairwise transfer. Solve
// for the weight changes from the current gradient in two such directions.
// The least-volatile asset is the reference to preserve both small risks.
fn gmv_correction<T: Real>(cov: &[[T; 3]; 3], gradient: [T; 3]) -> [T; 3] {
    let k = (0..3)
        .min_by(|&i, &j| cov[i][i].val().total_cmp(&cov[j][j].val()))
        .unwrap();
    let (a, b) = ((k + 1) % 3, (k + 2) % 3);
    let h = |i: usize, j: usize| (cov[i][j] - cov[i][k]) + (cov[k][k] - cov[k][j]);
    let vol = [h(a, a).sqrt(), h(b, b).sqrt()];
    let corr = h(a, b) / vol[0] / vol[1];
    let rhs = [gradient[k] - gradient[a], gradient[k] - gradient[b]];
    let [x, y] = crate::allocation::solve_two_asset_covariance(vol, corr, rhs);
    let mut correction = [T::zero(); 3];
    correction[a] = x;
    correction[b] = y;
    correction[k] = -(x + y);
    correction
}

pub fn evaluate_jagannathan_ma_no_short_sale_shrinkage<T: Real>(
    spec: &JagannathanMaCovarianceShrinkageSpec<T>,
) -> JagannathanMaCovarianceShrinkageReport<T> {
    let [v0, v1, v2] = spec.asset_volatilities;
    let c01 = spec.correlation_12 * v0 * v1;
    let c02 = spec.correlation_13 * v0 * v2;
    let c12 = spec.correlation_23 * v1 * v2;
    let c = [
        [v0 * v0, c01, c02],
        [c01, v1 * v1, c12],
        [c02, c12, v2 * v2],
    ];
    let cap = spec.weight_upper_cap_u;
    let model = crate::allocation::BoxConstrainedMarkowitzSpec {
        covariance: c.map(|r| r.to_vec()).to_vec(),
        expected_returns: vec![T::zero(); 3],
        risk_aversion: T::one(),
        lower_bounds: vec![T::zero(); 3],
        upper_bounds: vec![cap; 3],
    };
    let solution = crate::allocation::try_box_constrained_markowitz_weights(&model)
        .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); 3]);
    let w = [solution[0], solution[1], solution[2]];
    let cw = c.map(|r| r[0] * w[0] + r[1] * w[1] + r[2] * w[2]);
    // Sigma w − lambda + nu = mu 1. At a vertex without a free
    // position, take the smallest mu consistent with the upper bounds.
    let mu = (0..3)
        .find(|&i| w[i].val() > 0. && w[i].val() < cap.val())
        .map(|i| cw[i])
        .unwrap_or_else(|| {
            (0..3)
                .filter(|&i| w[i].val() >= cap.val())
                .map(|i| cw[i])
                .reduce(T::max_val)
                .unwrap_or_else(|| T::from_f64(f64::NAN))
        });
    let lambda = core::array::from_fn(|i| {
        if w[i].val() <= 0. {
            (cw[i] - mu).max_val(T::zero())
        } else {
            T::zero()
        }
    });
    let adjustment: [T; 3] = core::array::from_fn(|i| {
        if w[i].val() >= cap.val() {
            (mu - cw[i]).max_val(T::zero())
        } else {
            -lambda[i]
        }
    });
    // Adding δ_i + δ_j to C_ij cancels from the transfer Hessian.
    // Recenter before adding δ to avoid losing small marginals to μ.
    let reduced = core::array::from_fn(|i| (cw[i] - mu) + adjustment[i]);
    let correction = gmv_correction(&c, reduced);
    let dist2 = correction.iter().fold(T::zero(), |a, &x| a + x * x);
    let unconstrained =
        crate::allocation::try_markowitz_minimum_variance_weights(&model.covariance)
            .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); 3]);
    let (vol, _) = crate::allocation::euler_risk_contributions(&model.covariance, &w);
    JagannathanMaCovarianceShrinkageReport {
        unconstrained_gmv_weights: core::array::from_fn(|i| unconstrained[i]),
        constrained_long_only_weights: w,
        kkt_lower_bound_multipliers_lambda: lambda,
        shrunk_covariance_12_tilde: c01 + adjustment[0] + adjustment[1],
        raw_covariance_12: c01,
        constrained_gmv_portfolio_volatility: vol,
        jagannathan_ma_equivalence_residual: if dist2.val() == 0. {
            T::zero()
        } else {
            dist2.sqrt()
        },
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
    /// Multiplier λ of the return variance in the quadratic cost.
    pub proportional_tcost_lambda: T,
    /// Simple interest rate with one-period discount factor 1/(1+r).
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
    let gamma = positive_or(spec.risk_aversion_gamma, 0.05);
    let variance = positive_or(spec.return_variance_sigma2, 1e-4);
    let x_markowitz = if (gamma.val() * variance.val()).is_normal() {
        alpha_f / (gamma * variance)
    } else {
        alpha_f / variance / gamma
    };
    let (a_rate, duration) = crate::allocation::aim_trading_rate(
        gamma,
        spec.proportional_tcost_lambda.max_val(T::zero()),
        spec.discount_rate_rho_d.max_val(T::zero()),
    );
    let phi = spec.alpha_mean_reversion_speed_phi.max_val(T::zero());
    let m_aim = T::one() / (T::one() + phi * duration);
    let x_aim = m_aim * x_markowitz;
    let dx = a_rate * (x_aim - x_prev);
    let x_next = (T::one() - a_rate) * x_prev + a_rate * x_aim;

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
    /// Effective terminal inventory penalty, including the zero-penalty limit.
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

/// Initial feedback control for [`solve_cartea_jaimungal_alpha_execution`].
/// The signal is expressed in price drift units, including its impact coefficient.
#[inline]
pub fn evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation<T: Real>(
    spec: &CarteaJaimungalOrderFlowLiquidationSpec<T>,
) -> CarteaJaimungalOrderFlowLiquidationAnalytics<T> {
    let k = spec.temporary_impact_k;
    let model = FlowModel::new(
        k,
        spec.running_inventory_penalty_phi,
        spec.terminal_liquidation_penalty_a,
        spec.signal_mean_reversion_kappa,
        spec.horizon_t,
    );
    let response = model.at(spec.horizon_t);
    let base = response.slope / response.boundary * spec.initial_inventory_q0;
    let adjustment = -spec.order_flow_signal_mu0 * response.future / (k * 2. * response.boundary);
    CarteaJaimungalOrderFlowLiquidationAnalytics {
        riccati_urgency_rate_gamma: model.gamma_sq.sqrt(),
        baseline_initial_liquidation_rate: base,
        order_flow_alpha_rate_adjustment: adjustment,
        optimal_initial_trading_speed: base + adjustment,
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
    let ac = continuous_ac(
        spec.initial_inventory,
        spec.horizon_time,
        spec.asset_volatility,
        spec.temporary_impact_eta,
        spec.permanent_impact_gamma,
        spec.cara_risk_aversion,
    );
    SchiedSchonebornCaraLiquidationAnalytics {
        cara_urgency_rate_kappa: ac.urgency,
        initial_liquidation_speed: ac.initial_velocity,
        certainty_equivalent_shortfall: ac.objective,
        mid_horizon_inventory_fraction: ac.quartiles[1],
    }
}

/// Inputs for an illustrative predatory trading scenario.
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
    /// Liquidation shortfall suffered by the distressed trader under predation.
    pub predatory_distressed_liquidation_cost: T,
    /// Expected profit captured by the predatory trader(s) from selling early and buying back in the trough.
    pub predator_expected_front_running_profit: T,
    /// Maximum price overshooting ratio relative to permanent fundamental impact (`\Delta P_{max} / (\lambda X_0) > 1`).
    pub price_overshooting_amplification_ratio: T,
    /// 4-point predatory liquidation & overshooting trajectory.
    pub phase_profile: [BrunnermeierPedersenPredatoryPhasePoint<T>; 4],
}

/// Applies local amplification factors to a linear liquidation schedule.
/// Brunnermeier & Pedersen's equilibrium also requires traders' positions and capacity.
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

/// Inputs for [the block-discount scenario](evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon).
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
    /// Scenario liquidation horizon in days ($T^* > 0$).
    pub optimal_liquidation_horizon_days: S,
    /// Multiplicative liquidity discount factor ($\in (0, 1)$).
    pub liquidity_discount_factor: S,
    /// Percentage liquidity hair-cut relative to frictionless mark-to-market value.
    pub liquidity_haircut_pct: S,
    /// Liquidation-adjusted certainty-equivalent block value.
    pub liquidation_adjusted_block_value: S,
}

/// Local block-discount scenario motivated by Subramanian & Jarrow (2001).
/// The horizon and discount use illustrative scales of 252 days and 100,000 shares.
#[inline]
pub fn evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon<S: Real>(
    spec: &SubramanianJarrowLiquidityDiscountSpec<S>,
) -> SubramanianJarrowLiquidityDiscountMetrics<S> {
    let q = spec.block_shares.max_val(S::zero());
    let c_imp = positive_or(spec.execution_impact_coefficient, 1e-6);
    let sig = positive_or(spec.asset_volatility, 0.02);
    let gam = positive_or(spec.trader_risk_aversion, 0.1);
    let p0 = spec.mark_to_market_price.max_val(S::zero());

    let q_norm = q / S::from_f64(100_000.0);
    let optimal_liquidation_horizon_days = (S::from_f64(252.0) * c_imp
        / (gam * sig * sig * (S::one() + S::from_f64(0.01) * p0)))
        .sqrt()
        * q_norm.sqrt();
    let total_cost_rate = S::from_f64(0.018)
        * q_norm
        * (c_imp * gam * sig * sig).sqrt()
        * (S::one() + S::from_f64(0.002) * p0);
    let liquidity_discount_factor = (-total_cost_rate).exp();
    let liquidity_haircut_pct = -(-total_cost_rate).exp_m1() * 100.;
    let liquidation_adjusted_block_value = q * p0 * liquidity_discount_factor;

    SubramanianJarrowLiquidityDiscountMetrics {
        optimal_liquidation_horizon_days,
        liquidity_discount_factor,
        liquidity_haircut_pct,
        liquidation_adjusted_block_value,
    }
}
