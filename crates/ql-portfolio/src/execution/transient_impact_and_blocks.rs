//! Transient market impact, propagator kernels, square-root laws, block execution, and stealth trading models.

use ql_ad::{Jet1, Real, ScaledJetCoeff};
use ql_math::ou_moments::{decay_moment2, decay_ratio, log_ratio};

// Compatibility defaults apply only outside the positive input domain.
pub(crate) fn positive_or<T: Real>(value: T, fallback: f64) -> T {
    if value.val() > 0. {
        value
    } else {
        T::from_f64(fallback)
    }
}

fn participation_power<T: Real>(order: T, volume: T, exponent: T) -> T {
    if order.val() > 0. && !(order.val() / volume.val()).is_normal() {
        ((order.ln() - volume.ln()) * exponent).exp()
    } else {
        (order / volume).pow(exponent)
    }
}

fn retention_at_twice_duration<T: Real>(decay: T) -> T {
    ((T::one() - decay) * std::f64::consts::LN_2).exp_m1()
}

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
    /// Symmetric concentration penalty per unit time. Each nested set of
    /// interior slices contributes λ Δt times its squared total to qᵀKq.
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

/// The legacy cost and savings convention is qᵀKq, twice the checked convention.
pub fn solve_bouchaud_webster_square_root_and_propagator_execution<T: Real>(
    s: &BouchaudWebsterPropagatorImpactSpec<T>,
) -> BouchaudWebsterPropagatorImpactReport<T> {
    bouchaud_webster_execution(s, false).expect("representable propagator matrix")
}

fn bouchaud_webster_execution<T: Real>(
    s: &BouchaudWebsterPropagatorImpactSpec<T>,
    checked: bool,
) -> Result<BouchaudWebsterPropagatorImpactReport<T>, &'static str> {
    let n = s.num_slices.max(2);
    // Include the augmented right-hand side in the dense storage check.
    n.checked_add(1)
        .and_then(|columns| n.checked_mul(columns))
        .and_then(|count| std::alloc::Layout::array::<T>(count).ok())
        .ok_or("invalid propagator dimensions")?;

    let b = s.propagator_exponent_beta;
    let dt = s.horizon / T::from_f64(n as f64);
    // At fixed total size the common rank-one term costs c Q² on every
    // schedule. Compute G(lag)−G(last) directly, even for near-flat kernels.
    let risk = s.risk_aversion_lambda * dt;
    let last = s.regularization_tau0 + dt * (n - 1) as f64;
    let common = s.propagator_scale_g0 * last.pow(-b) + risk;
    let mut prop_by_lag = vec![T::zero(); n];
    for (lag, value) in prop_by_lag[..n - 1].iter_mut().enumerate() {
        let d = s.regularization_tau0 + dt * lag as f64;
        let gap = dt * (n - 1 - lag) as f64;
        let log_ratio = if gap.val() > d.val() {
            last.ln() - d.ln()
        } else {
            (gap / d).ln_1p()
        };
        *value = -s.propagator_scale_g0 * d.pow(-b) * (-b * log_ratio).exp_m1();
    }
    let diagonal = prop_by_lag[0] + s.temporary_impact_eta * 2.;
    // When K = dI+B is close to diagonal, solve Ky = −B1. Then
    // K(1+y)=d1, and y retains departures below one ulp of a TWAP trade.
    let centered =
        (prop_by_lag[1].val() + risk.val() * (n / 2) as f64) * (n as f64) < diagonal.val() * 0.5;
    let mut rows = vec![vec![T::zero(); n]; n];
    let mut rhs = vec![if centered { T::zero() } else { T::one() }; n];
    for (i, row) in rows.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            let penalty = risk * i.min(j).min(n - 1 - i.max(j)) as f64;
            *entry = if i == j {
                diagonal
            } else {
                prop_by_lag[i.abs_diff(j)]
            } + penalty;
            if centered {
                rhs[i] -= if i == j { penalty } else { *entry };
            }
        }
    }
    let mut q = match crate::allocation::checked_dense_solve(&rows, &rhs) {
        Ok(q) => q,
        Err(e) if checked => return Err(e),
        Err(_) => vec![T::one(); n],
    };
    let raw = q.iter().copied().fold(T::zero(), |a, v| a + v);
    let mean = raw / n as f64;
    let sum = if centered { raw + n as f64 } else { raw };
    if checked && (!sum.all_lanes_finite() || sum.val() <= 0.) {
        return Err("invalid propagator normalization");
    }
    let unit = s.metaorder_size_q / sum;
    for (x, deviation) in q.iter_mut().zip(&mut rhs) {
        *deviation = (*x - mean) * unit;
        if centered {
            *x += T::one();
        }
        *x *= unit;
    }
    let mut cost = common * s.metaorder_size_q * s.metaorder_size_q;
    // Kq is constant and both schedules have the same size, so the cross
    // term vanishes. This retains small gains and their curvature at ties.
    let mut savings = T::zero();
    for (i, row) in rows.iter().enumerate() {
        for (j, &k) in row.iter().enumerate() {
            cost += q[i] * k * q[j];
            savings += rhs[i] * k * rhs[j];
        }
    }
    savings = savings.max_val(T::zero());
    if checked {
        cost *= T::from_f64(0.5);
        savings *= T::from_f64(0.5);
    }
    let volume = positive_or(s.daily_volume_vd, 1e-12);
    let power = participation_power(s.metaorder_size_q, volume, T::one() - b);
    let peak = s.y_prefactor * s.daily_volatility_sigma * power;
    let ratio = retention_at_twice_duration(b);
    Ok(BouchaudWebsterPropagatorImpactReport {
        square_root_peak_impact: peak,
        twap_average_execution_impact: peak / (T::from_f64(2.0) - b),
        post_trade_impact_at_2t: peak * ratio,
        post_trade_decay_ratio_at_2t: ratio,
        optimal_u_shaped_trades: q,
        optimal_propagator_cost: cost,
        twap_propagator_cost: cost + savings,
        propagator_cost_savings_vs_twap: savings,
        gatheral_no_arbitrage_satisfied: b.val() > 0.0 && b.val() < 1.0,
    })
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
        let report = bouchaud_webster_execution(s, true)?;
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

// L = -log(1 - m(1-exp(-u))), m=1-exp(-b). Keep its ratios L/(mu)
// and L/b continuous as either the trade or the resilience tends to zero.
fn afs_recovery<T: Real>(u: T, b: T, m: T) -> (T, T, T) {
    let r = -(-u).exp_m1();
    if (m * r).val() < 0.5 {
        let factor = log_ratio(-m * r);
        (
            m * r * factor,
            decay_ratio(u) * factor,
            decay_ratio(b) * r * factor,
        )
    } else {
        let h = u.val().min(b.val());
        let l = T::from_f64(h) - ((-b + h).exp() + m * (-u + h).exp()).ln();
        (l, l / (m * u), l / b)
    }
}

// Solve AFS (15), (21) in initial trade fraction f. At post-trade depth d
// with u=log(1+d), write the terminal target depth as d + (1+d)u*s.
// Applying F to both sides avoids a large inverse at trial positions.
fn afs_balance<T: Real>(f: T, [size, p, b]: [T; 3], n: f64, spread: bool) -> (T, T) {
    let u = (p * size * f).ln_1p() / p;
    let m = -(-b).exp_m1();
    let (step, s) = if spread {
        let (l, ratio, slope) = afs_recovery(u, b, m);
        let step = m * ratio * decay_ratio(p * l) / decay_ratio(p * u);
        // z = -log(a f_lob(ad)/f_lob(d)), with a=exp(-b).
        let z_over_b = T::one() - (T::one() - p) * slope;
        let z = b * z_over_b;
        let s = decay_ratio(u) * decay_ratio(b) * (-z).exp() / (z_over_b * decay_ratio(z));
        (step, s)
    } else {
        let (l, ratio, _) = afs_recovery(p * u, b, m);
        (m, (-b).exp() * ratio * decay_ratio(l / p))
    };
    let extra = s * log_ratio(u * s) * decay_ratio(-p * (u * s).ln_1p()) / decay_ratio(p * u);
    (f * (T::one() + extra + step * n) - T::one(), step)
}

fn afs_initial_fraction<T: Real>(params: [T; 3], n: f64, spread: bool) -> Option<T> {
    let values = params.map(|x| x.val());
    let root =
        ql_math::brent_solve(|f| afs_balance(f, values, n, spread).0, 0., 1., 0., 128).ok()?;
    if !params.iter().any(|x| x.has_nonzero_derivative_lanes()) {
        return Some(T::from_f64(root));
    }
    let slope = afs_balance(
        Jet1::<f64>::variable(root),
        values.map(Jet1::constant),
        n,
        spread,
    )
    .0
    .dv;
    ql_ad::try_ift_lift_1d_iterated(root, slope, |f| afs_balance(f, params, n, spread).0).ok()
}

// Integrate F⁻¹ from the retained volume to retained + order. Removing
// the constant and linear exponential terms preserves small block costs.
fn afs_cash<T: Real>(q: T, p: T, retained: T, order: T) -> (T, T) {
    let base = p * (retained / q);
    let z = (p * (order / q) / (T::one() + base)).ln_1p();
    let u = z / p;
    let average =
        u * (decay_moment2(-u) + p * decay_moment2(z)) / ((p + T::one()) * decay_ratio(z));
    let depth = (base.ln_1p() / p).exp_m1();
    let excess = order * ((T::one() + depth) * average);
    (order * depth + excess, excess)
}

/// Alfonsi, Fruth & Schied (2010), Theorems 4.1 and 5.1, with
/// $f(x) = q / (1 + |x|)^\alpha$. At zero resilience use the continuous
/// limit of the optimal trades. A failed implicit solve gives NaN diagnostics.
pub fn solve_alfonsi_fruth_schied_lob_execution<T: Real>(
    spec: &AlfonsiFruthSchiedLobSpec<T>,
) -> AlfonsiFruthSchiedLobReport<T> {
    let count = spec.num_intervals.max(1);
    let n = count as f64;
    let b = spec.resilience_rho.max_val(T::zero()) * (spec.horizon.max_val(T::zero()) / n);
    let q = positive_or(spec.lob_density_q, 1e-6);
    let p = T::one() - spec.shape_exponent_alpha.min_val(T::from_f64(0.95));
    let order = spec.total_order_size.max_val(T::zero());
    let params = [order / q, p, b];
    let schedule = |spread| {
        let f = afs_initial_fraction(params, n, spread).unwrap_or_else(|| T::from_f64(f64::NAN));
        let first = order * f;
        let step = first * afs_balance(f, params, n, spread).1;
        let mut trades = vec![step; count + 1];
        trades[0] = first;
        trades[count] = order - first - step * (n - 1.);
        let reset = afs_cash(q, p, (first - step).max_val(T::zero()), step).0 * n;
        let cost = reset + afs_cash(q, p, T::zero(), order - step * n).0;
        (trades, cost, step * n, reset)
    };
    let (vol_trades, vol_cost, replenished, reset) = schedule(false);
    let (spread_trades, spread_cost, _, _) = schedule(true);
    let d0 = ((p * (spread_trades[0] / q)).ln_1p() / p).exp_m1();
    let a = (-b).exp();
    let slice = order / (n + 1.);
    let mut retained = T::zero();
    let m = -(-b).exp_m1();
    let terminal = order - replenished;
    let savings = if b.val() < 0.5 {
        // Both costs telescope to the terminal block plus the replenished
        // slices. Integrate their terminal difference directly at slow recovery.
        let mut twap_replenished = T::zero();
        let mut twap_reset = T::zero();
        for _ in 0..count {
            let after = retained + slice;
            retained = a * after;
            twap_replenished += m * after;
            twap_reset += afs_cash(q, p, retained, m * after).0;
        }
        afs_cash(q, p, terminal, replenished - twap_replenished).0 + twap_reset - reset
    } else {
        // TWAP converges to the optimizer at fast recovery. The linear
        // terms cancel by (15), leaving only the convexity remainders.
        let first = vol_trades[0];
        let mut gap = T::zero();
        for _ in 0..count {
            let after = retained + slice;
            let diff = after - first;
            gap += afs_cash(q, p, first, diff).1 - afs_cash(q, p, a * first, a * diff).1;
            retained = a * after;
        }
        gap + afs_cash(q, p, terminal, retained + slice - terminal).1
    };

    AlfonsiFruthSchiedLobReport {
        volume_resilience_trades: vol_trades,
        spread_resilience_trades: spread_trades,
        volume_resilience_cost: vol_cost,
        spread_resilience_cost: spread_cost,
        twap_cost_volume_model: vol_cost + savings,
        cost_savings_vs_twap: savings,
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

struct NeutralBlocks<T> {
    fraction: T,
    block: T,
    rate: T,
    interior: T,
    permanent: T,
    temporary: T,
}

impl<T: Real> NeutralBlocks<T> {
    fn cost(&self) -> T {
        self.permanent + self.temporary
    }

    // Between the two blocks inventory is linear with average X/2
    // and range X ρT/(2+ρT). Evaluate λ Var[C]/2 on that schedule.
    fn objective(&self, x: T, t: T, lambda: T, sigma: T) -> T {
        let variance = T::from_f64(0.25) + self.interior * self.interior / 12.;
        self.cost()
            + T::sum_products(&[(
                ScaledJetCoeff::from_f64(0.5),
                [lambda, sigma, sigma, t, variance, x, x],
            )])
    }
}

// Keep a wide margin for the powers and products in the ordinary formulas.
fn ordinary_factor<T: Real>(value: &T) -> bool {
    let v = value.val().abs();
    v == 0. || (1e-40..=1e40).contains(&v)
}

fn neutral_blocks<T: Real>(x: T, t: T, rho: T, permanent: T, transient: T) -> NeutralBlocks<T> {
    let rt = rho.val() * t.val();
    let unit = ScaledJetCoeff::from_f64(1.);
    // Carry a common scale through the endpoint and its cash cost. Even
    // when the fraction underflows, both amounts can be representable.
    let ordinary = [x, t, rho, permanent, transient]
        .iter()
        .all(ordinary_factor);
    let (scale, inverse, fraction) = if ordinary || rt <= 1. {
        let fraction = T::one() / (rho * t + 2.);
        (unit, fraction, fraction)
    } else {
        let scale = unit / rho.val() / t.val();
        let denominator = T::sum_products(&[(scale, [rho, t]), (scale * 2., [T::one(), T::one()])]);
        let inverse = T::one() / denominator;
        (scale, inverse, T::sum_products(&[(scale, [inverse])]))
    };
    let weighted = |a: T, b: T, c: T| {
        if ordinary {
            return a * inverse * b * c;
        }
        if rt == 0. && (rho.has_nonzero_derivative_lanes() || t.has_nonzero_derivative_lanes()) {
            // At zero recovery the inverse has a finite geometric jet.
            // Keep each ρT next to its cash factors through differentiation.
            let mut product = vec![a, b, c];
            let mut weight = unit * 0.5;
            let mut terms = vec![(weight, product.clone())];
            for _ in 0..T::derivative_order() {
                product.extend([rho, t]);
                weight = weight * -0.5;
                terms.push((weight, product.clone()));
            }
            return T::sum_product_terms(&terms);
        }
        T::sum_products(&[(scale, [a, b, c, inverse])])
    };
    let interior = if rt > 1. {
        T::one() - fraction * 2.
    } else {
        rho * t * fraction
    };
    let rate = if rt > 1. {
        // Differentiating ρ/(2+ρT) directly cancels the ρ sensitivity.
        ql_math::scaled_math::mul_ratio(x, interior, t)
    } else {
        weighted(rho, x, T::one())
    };
    NeutralBlocks {
        fraction,
        block: weighted(x, T::one(), T::one()),
        rate,
        interior,
        permanent: if ordinary {
            permanent * 0.5 * x * x
        } else {
            T::sum_products(&[(unit * 0.5, [permanent, x, x])])
        },
        temporary: weighted(transient, x, x),
    }
}

/// Obizhaeva & Wang (2013), Propositions 3 and 4. With transient impact
/// κ=1/q−γ ≥ 0, the risk-adjusted schedule minimizes `E[C]+λ Var[C]/2`.
/// If all schedules tie, use the limit of the neutral block schedule.
#[inline]
pub fn evaluate_obizhaeva_wang_transient_lob_execution<T: Real>(
    spec: &ObizhaevaWangTransientLobExecutionSpec<T>,
) -> ObizhaevaWangTransientLobExecutionReport<T> {
    use super::optimal_execution::sinh_series;

    let x = spec.total_order_size_x0.max_val(T::zero());
    let t = spec.execution_horizon_t.max_val(T::zero());
    let q = positive_or(spec.lob_depth_density_q0, 0.1);
    let gamma = spec.permanent_impact_gamma.max_val(T::zero());
    let rho = spec.lob_resilience_speed_rho.max_val(T::zero());
    let sigma = spec.asset_volatility_sigma.max_val(T::zero());
    let lambda = spec.risk_aversion_lambda.max_val(T::zero());
    let k = (T::one() / q - gamma).max_val(T::zero());
    let neutral = neutral_blocks(x, t, rho, gamma, k);

    // In the continuous part of the optimum X'' = m ρ² X, where
    // m = λσ²/(2κρ+λσ²). Scale before forming the competing costs.
    let w = ScaledJetCoeff::from_f64;
    let unit = w(1.);
    let risk = w(lambda.val()) * sigma.val() * sigma.val();
    let total = w(k.val()) * rho.val() * 2. + risk;
    let (initial, terminal, optimum) = if total.is_zero() {
        (neutral.block, neutral.block, neutral.cost())
    } else {
        let scale = unit / total;
        let a = T::sum_products(&[(scale * 2., [k, rho])]);
        let b = T::sum_products(&[(scale, [lambda, sigma, sigma])]);
        let m = b / (a + b);
        let rt = w(rho.val()) * t.val();
        // z = ρT√m. Divide numerator and denominator by the same
        // scale, keeping z² active at zero risk for both derivative orders.
        let root = ql_math::scaled_math::scaled_sqrt(risk * scale);
        let z0 = (root * rt).to_f64();
        let (base, weight, flow, sech, decay) = if z0 < 0.05 {
            let z2 = T::sum_products(&[(scale, [lambda, sigma, sigma, rho, t, rho, t])]) / (a + b);
            let sech = T::one() / sinh_series(z2, 0);
            let weight = unit / (w(2.) + rt);
            let flow = T::sum_products(&[(weight, [rho, t, sinh_series(z2, 1), sech])]);
            (T::one(), weight, flow, sech, unit)
        } else {
            let weight = root;
            let base = ((lambda / lambda.val()) / (a + b)).sqrt() * (sigma / sigma.val());
            // Beyond the scaled exponential range even a maximum-size
            // position has zero terminal inventory in floating point.
            if z0 > 1e6 {
                (base, weight, T::one(), T::zero(), unit)
            } else {
                let z = T::sum_products(&[(weight, [base, rho, t])]);
                let discount = (-z).exp();
                let sech = (-z + z0).exp() / (T::one() + discount * discount);
                (
                    base,
                    weight,
                    z.tanh(),
                    sech,
                    ScaledJetCoeff::from_log_product(2., -z0),
                )
            }
        };
        let norm = T::sum_products(&[
            (weight * 2., [base, T::one()]),
            (unit, [T::one() + m, flow]),
        ]);
        let inv = T::one() / norm;
        let initial = T::sum_products(&[
            (weight, [x, T::one() + m, base, inv]),
            (unit * 2., [x, m, flow, inv]),
        ]);
        let terminal = T::sum_products(&[(
            weight * scale * 2. * decay,
            [x, k, rho, T::one() / (a + b), base, sech, inv],
        )]);
        let optimum = neutral.permanent
            + T::sum_products(&[
                (weight, [k, x, x, base, inv, T::one()]),
                (unit, [k, x, x, m, flow, inv]),
            ]);
        (initial, terminal, optimum)
    };
    ObizhaevaWangTransientLobExecutionReport {
        risk_neutral_initial_block_trade: neutral.block,
        risk_neutral_continuous_trading_rate: neutral.rate,
        risk_averse_initial_block_trade: initial,
        risk_averse_terminal_block_trade: terminal,
        transient_resilience_expected_cost: neutral.cost(),
        single_block_immediate_cost_benchmark: neutral.permanent
            + T::sum_products(&[(w(0.5), [k, x, x])]),
        resilience_cost_savings: if rho.val() * t.val() <= 1. {
            T::sum_products(&[(w(0.5), [k, rho, t, neutral.fraction, x, x])])
        } else {
            T::sum_products(&[(w(0.5), [k, neutral.interior, x, x])])
        },
        risk_adjusted_total_cost: optimum,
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

/// Empirical participation law, with a separate relaxation factor
/// (1+τ/T)^(−β) starting at the completion of the order.
#[inline]
pub fn evaluate_bouchaud_gatheral_square_root_metaorder_impact<T: Real>(
    spec: &BouchaudGatheralSquareRootImpactSpec<T>,
) -> BouchaudGatheralSquareRootImpactReport<T> {
    let q = spec.metaorder_shares_q.max_val(T::zero());
    let adv = positive_or(spec.average_daily_volume_adv, 100.);
    let sig = spec.daily_return_volatility_sigma_d.max_val(T::zero());
    let y = spec.y_prefactor_constant.max_val(T::zero());
    let delta = spec.impact_concavity_exponent_delta.max_val(T::zero());
    let beta = spec.propagator_decay_exponent_beta.max_val(T::zero());
    let elapsed = spec.post_trade_elapsed_ratio_tau_over_t.max_val(T::zero());
    let peak = y * sig * participation_power(q, adv, delta) * 10_000.;
    let decay = (-beta * elapsed.ln_1p()).exp();
    BouchaudGatheralSquareRootImpactReport {
        volume_participation_fraction: q / adv,
        peak_metaorder_impact_bps: peak,
        average_execution_slippage_bps: peak / (T::one() + delta),
        post_trade_decayed_impact_bps: peak * decay,
        gatheral_no_arbitrage_margin: delta + beta - T::one(),
        permanent_to_peak_retention_ratio: decay,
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

// C is the curvature of transient impact in the total interior fraction.
// C p₀² equals the difference between endpoint-only and neutral cost.
// At slow recovery that difference is cubic, proportional to
// n tanh(rt/(2n)) − tanh(rt/2). Evaluate its removable limit directly.
fn bucket_curvature<T: Real>(rt: T, n: T, m: T, g: T, denom: T, p0: T) -> T {
    if rt.val() >= 0.25 {
        return (n * m - g * (denom * 0.5)) / (denom * p0 * p0);
    }
    use super::optimal_execution::sinh_series;
    // (z-tanh(z))/z³
    let gap = |z: T| {
        let u = z * z;
        let s = sinh_series(u * 0.25, 1);
        (s * s * 0.5 - sinh_series(u, 3) / 6.) / sinh_series(u, 0)
    };
    let w = (T::one() - T::one() / n) * decay_ratio(rt / n);
    let two = T::from_f64(2.);
    denom * (two - m) * (two - g) * rt * (gap(rt * 0.5) - gap(rt * 0.5 / n) / n / n) / (w * w * 16.)
}

/// Minimize `E[C]+λ Var[C]/2` over nonnegative endpoint trades and equal
/// interior trades on N+1 dates under exponential impact. With zero risk
/// aversion this is Alfonsi, Fruth & Schied (2010), Corollary 6.1.
/// The terminal trade liquidates the remaining inventory. For N=1 there
/// is no interior trade. Costs include the permanent impact γ X²/2.
#[inline]
pub fn evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution<T: Real>(
    spec: &AlfonsiFruthSchiedExecutionSpec<T>,
) -> AlfonsiFruthSchiedExecutionAnalytics<T> {
    let x = spec.parent_order_size_x0;
    let n = spec.discrete_intervals_n.max_val(T::one());
    let t = spec.horizon_t.max_val(T::zero());
    let rt = spec.lob_resilience_speed_rho.max_val(T::zero()) * t;
    let eta = spec.transient_impact_coeff_eta.max_val(T::zero());
    let sigma = spec.asset_volatility_sigma;
    let risk = spec.inventory_risk_aversion_lambda.max_val(T::zero()) * sigma * sigma * t;
    let m = -(-rt / n).exp_m1();
    let g = -(-rt).exp_m1();
    let count = n - T::one();
    let denominator = count * m + 2.;
    let neutral = count * m / denominator;
    let impact = eta * ((T::from_f64(2.) - m) / denominator);

    // In p = sum(interior trades)/X and d = (first−last)/X the
    // transient kernel and integrated inventory square are diagonal:
    // kp(p−p₀)² + kd d² + bp p² + bd(1−d)², plus the neutral cost.
    let kd = eta * (g * 0.5);
    let bd = risk * 0.25;
    let (kp, bp) = if count.val() == 0. {
        (T::zero(), T::zero())
    } else {
        (
            eta * bucket_curvature(rt, n, m, g, denominator, neutral),
            risk * ((n + 1.) / count / 12.),
        )
    };
    // Keep the edge fraction even when the total interior fraction rounds to one.
    let edges = T::from_f64(2.) / denominator;
    let (mut p, combined) = if (kp + bp).val() == 0. {
        (neutral, edges)
    } else {
        (kp / (kp + bp) * neutral, (kp * edges + bp) / (kp + bp))
    };
    let (mut d, mut remaining) = if (kd + bd).val() == 0. {
        (T::zero(), T::one())
    } else {
        (bd / (kd + bd), kd / (kd + bd))
    };
    let mut first = (combined + d) * 0.5;
    let mut multiplier = T::zero();
    if p.val() > remaining.val() {
        // The unconstrained optimizer would buy back at the terminal date.
        p = (kp * neutral + kd) / (kp + bp + kd + bd);
        remaining = p;
        d = (kp * edges + bp + bd) / (kp + bp + kd + bd);
        first = d;
        multiplier = kp * neutral - (kp + bp) * p;
    }
    let premium =
        kp * (p - neutral) * (p - neutral) + kd * d * d + bp * p * p + bd * remaining * remaining;
    let uniform = count / (n + 1.);
    let savings = (kp + bp) * (uniform - p) * (uniform - p)
        + (kd + bd) * d * d
        + multiplier * (T::one() - uniform) * 2.;
    AlfonsiFruthSchiedExecutionAnalytics {
        optimal_initial_bucket_trade_x0: x * first,
        optimal_interior_trade_xk: if count.val() == 0. {
            T::zero()
        } else {
            x * (p / count)
        },
        optimal_afs_execution_cost: (spec.permanent_impact_coeff_gamma + impact + premium)
            * 0.5
            * x
            * x,
        cost_savings_vs_uniform_twap: savings * 0.5 * x * x,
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

/// Obizhaeva & Wang (2013, Proposition 3) neutral schedule with the
/// additional inventory risk charge `λ Var[C]/2` evaluated on that schedule.
#[inline]
pub fn evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution<T: Real>(
    spec: &ObizhaevaWangImpulseExecutionSpec<T>,
) -> ObizhaevaWangImpulseExecutionAnalytics<T> {
    let x = spec.order_size_shares_x0;
    let sigma = spec.asset_volatility_sigma.max_val(T::zero());
    let t = spec.execution_horizon_t.max_val(T::zero());
    let neutral = neutral_blocks(
        x,
        t,
        spec.lob_resilience_speed_rho.max_val(T::zero()),
        spec.permanent_price_impact_lambda.max_val(T::zero()),
        spec.transient_lob_impact_kappa.max_val(T::zero()),
    );
    ObizhaevaWangImpulseExecutionAnalytics {
        endpoint_impulse_block_trade: neutral.block,
        interior_continuous_trading_rate: neutral.rate,
        expected_lob_impact_cost: neutral.cost(),
        risk_adjusted_total_execution_cost: neutral.objective(
            x,
            t,
            spec.inventory_risk_aversion_gamma.max_val(T::zero()),
            sigma,
        ),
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
/// continuous rate $\dot{x}_{\text{int}} = \frac{\rho X_0}{2 + \rho T}$, and the cost including `λ Var[C]/2` on this schedule.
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

    let neutral = neutral_blocks(x0, t, rho, gamma, eta);
    GatheralSchiedSlynkoTransientImpactAnalytics {
        boundary_block_trade_fraction: neutral.fraction,
        interior_continuous_trading_rate: neutral.rate,
        urgency_hyperbolic_parameter_kappa: T::sum_products(&[(
            ScaledJetCoeff::from_f64(1.),
            [sig, lam.sqrt(), rho.sqrt(), T::one() / eta.sqrt()],
        )]),
        expected_implementation_shortfall_cost: neutral.objective(x0, t, lam, sig),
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

    let q = spec.order_size_shares_q.max_val(T::zero());
    let v = positive_or(spec.daily_trading_volume_v, 100.);
    let p = positive_or(spec.stock_price_p, 0.5);
    let sig = positive_or(spec.daily_return_volatility_sigma, 1e-4);
    let i_star = positive_or(spec.invariance_dollar_bet_var_i_star, 1.);
    let c_lam = spec.linear_impact_calibration_c_lambda.max_val(T::zero());
    let c_s = spec.bid_ask_spread_calibration_c_s.max_val(T::zero());

    let w = sig * p * v;
    let m_cbrt = participation_power(w, i_star, third);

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

/// Harmonic-rate approximation to the two-timescale book. The optimal
/// schedule and cost use the single effective exponential rate.
#[inline]
pub fn evaluate_predoiu_shaikhet_shreve_general_lob_execution<T: Real>(
    spec: &PredoiuShaikhetShreveOrderBookExecutionSpec<T>,
) -> PredoiuShaikhetShreveOrderBookExecutionAnalytics<T> {
    let x = spec.order_size.max_val(T::zero());
    let t = spec.horizon.max_val(T::zero());
    let kappa = spec.lob_depth_slope.max_val(T::zero());
    let fast = positive_or(spec.fast_resilience_rate, 0.1);
    let slow = positive_or(spec.slow_resilience_rate, 0.05);
    let w = spec
        .fast_resilience_weight
        .max_val(T::zero())
        .min_val(T::one());
    let other = T::one() - w;
    let mean = T::sum_products(&[
        (ScaledJetCoeff::from_f64(1.), [w, slow]),
        (ScaledJetCoeff::from_f64(1.), [other, fast]),
    ]);
    let rho = ql_math::scaled_math::mul_ratio(fast, slow, mean);
    let schedule = neutral_blocks(x, t, rho, T::zero(), kappa);
    PredoiuShaikhetShreveOrderBookExecutionAnalytics {
        effective_resilience_rate: rho,
        optimal_boundary_impulse_trade: schedule.block,
        optimal_interior_trading_rate: schedule.rate,
        minimum_execution_cost: schedule.cost(),
    }
}

/// Specification for the Gatheral (2010, *Quantitative Finance* 10(7),
/// 749–759) no-dynamic-arbitrage market impact model with power-law
/// instantaneous impact $f(v) = \eta v^\delta$ and power-law transient decay
/// kernel $G(\tau) = \tau^{-\gamma}$. The reported slack measures the
/// necessary compatibility bound $\delta + \gamma \ge 1$.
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

/// Constant-rate execution under power-law impact with prefactor 0.75
/// times daily volatility. Positive slack alone cannot exclude manipulation.
#[inline]
pub fn evaluate_gatheral_power_law_no_dynamic_arbitrage_impact<T: Real>(
    spec: &GatheralPowerLawImpactSpec<T>,
) -> GatheralPowerLawImpactAnalytics<T> {
    let q = spec.metaorder_volume_fraction.max_val(T::zero());
    let exponent = |x: T| {
        if x.val() > 0. && x.val() < 1. {
            x
        } else {
            x.max_val(T::from_f64(0.1)).min_val(T::from_f64(0.95))
        }
    };
    let delta = exponent(spec.impact_concavity_delta);
    let gamma = exponent(spec.resilience_decay_gamma);
    let sigma = spec.daily_volatility.max_val(T::zero());
    let t = positive_or(spec.execution_horizon_fraction, 0.05);
    let slack = delta - (T::one() - gamma);
    // Integrate f(Q/T) τ^(−γ) from 0 to T. The time average is
    // peak/(2−γ), independent of the compatibility test.
    let peak = if q.val() == 0. {
        T::zero()
    } else {
        let scale = (delta * q.ln() - slack * t.ln()).exp();
        sigma * scale / (T::one() - gamma) * 7500.
    };
    GatheralPowerLawImpactAnalytics {
        no_dynamic_arbitrage_slack: slack,
        peak_metaorder_impact_bps: peak,
        expected_implementation_shortfall_bps: peak / (T::from_f64(2.) - gamma),
        post_trade_retention_ratio: retention_at_twice_duration(gamma),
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
    /// Signal share under the model noise assumption of 0.18 plus
    /// 0.02 times the sum of squared flows in units of average depth.
    pub ofi_linear_r_squared: T,
    /// Predicted mid-price change across queue depths `[0.5 D, 1.0 D, 2.0 D, 4.0 D]` (in ticks).
    pub depth_ladder_price_changes_ticks: [T; 4],
}

// Keep the scale finite for products with zero volume, including beyond
// the log-product range. The endpoint already dominates any finite input.
fn impact_weight(log: ScaledJetCoeff) -> ScaledJetCoeff {
    if log.to_f64() > 1e6 {
        ScaledJetCoeff::from_log_product(1., 1e6)
    } else {
        ql_math::scaled_math::scaled_exp(log)
    }
}

fn impact_exponential<T: Real>(log: T) -> (ScaledJetCoeff, T) {
    if log.val().abs() < 600. {
        return (ScaledJetCoeff::from_f64(1.), log.exp());
    }
    let variation = if log.val().is_finite() {
        (log - log.val()).exp()
    } else {
        T::one()
    };
    (
        impact_weight(ScaledJetCoeff::from_f64(log.val())),
        variation,
    )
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
    let depth = positive_or(cfg.average_queue_depth, 10.);
    let c_imp = cfg.impact_proportionality_coeff.max_val(T::zero());
    let lam_d = cfg.depth_scaling_exponent.max_val(T::zero());

    let net_order_flow_imbalance = bid_flow - ask_flow;
    // Scale signal and noise by D / max(D, |bid|, |ask|) before squaring.
    let scale = depth
        .val()
        .max(bid_flow.val().abs())
        .max(ask_flow.val().abs());
    let [base, bid, ask] = [depth, bid_flow, ask_flow].map(|v| v / scale);
    let noise = base * base * 0.18 + (bid * bid + ask * ask) * 0.02;
    let ordinary = (depth.val().ln().abs() + 4f64.ln()) * lam_d.val() < 400.
        && [bid_flow, ask_flow, c_imp, depth]
            .iter()
            .all(ordinary_factor);
    let (depth_inverse_impact_slope, signal, depth_ladder_price_changes_ticks) = if ordinary {
        let slope = c_imp / depth.pow(lam_d);
        let price = slope * net_order_flow_imbalance;
        let ladder = [0.5, 1., 2., 4.].map(|m| price * T::from_f64(m).pow(-lam_d));
        (slope, price * base, ladder)
    } else {
        // Keep D^(-λ) scaled at each depth. Either a price or the depth
        // itself can be out of range at one level and finite at another.
        use ql_math::scaled_math::scaled_ln;
        let d = ScaledJetCoeff::from_f64(depth.val());
        let delta = depth.ln();
        let displacement = (delta - delta.val()) * lam_d;
        let power = |m: f64| {
            let log = scaled_ln(d * m);
            let weight = impact_weight(-log * lam_d.val());
            let variation = (-displacement - (lam_d - lam_d.val()) * log.to_f64()).exp();
            (weight, variation)
        };
        let powers = [0.5, 1., 2., 4.].map(power);
        let (w, v) = powers[1];
        let slope = T::sum_products(&[(w, [c_imp, v])]);
        let ladder = powers.map(|(weight, variation)| {
            T::sum_products(&[
                (weight, [c_imp, variation, bid_flow]),
                (-weight, [c_imp, variation, ask_flow]),
            ])
        });
        let signal = T::sum_products(&[
            (w / scale, [c_imp, v, bid_flow, depth]),
            (-w / scale, [c_imp, v, ask_flow, depth]),
        ]);
        (slope, signal, ladder)
    };
    let predicted_mid_price_change_ticks = depth_ladder_price_changes_ticks[1];
    let ofi_linear_r_squared = if signal.val().abs() > 1. {
        T::one() / (T::one() + noise / signal / signal)
    } else {
        let energy = signal * signal;
        energy / (energy + noise)
    };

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
    /// Metaorder participation trade count $N_{\text{trades}} \ge 1$ (e.g. 120.0).
    pub metaorder_trade_count: S,
    /// Relaxation rate of the temporary half-spread per post-trade event $\kappa_{\text{MM}}$ (e.g. 0.18).
    pub market_maker_relaxation_kappa: S,
    /// Quoted full spread $s_{\text{MM}}$ (in bps, e.g. 3.5).
    pub market_maker_spread_bps: S,
}

/// Output report for [`evaluate_bouchaud_gefen_potters_wyart_propagator_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouchaudGefenPottersWyartPropagatorReport<S> {
    /// Critical propagator decay exponent $\beta_c = (1 - \gamma_{\text{sign}}) / 2$ required for diffusive prices.
    pub critical_propagator_decay_beta: S,
    /// Propagator kernel value at lag $N_{\text{trades}}$: $G_0(N) = G_0(1) N^{-\beta_c}$ (in bps).
    pub terminal_lag_propagator_bps: S,
    /// Sum of N bare impacts plus the half-spread, in bps.
    pub cumulative_metaorder_impact_bps: S,
    /// Drop in impact over the subsequent N trades (in bps).
    pub post_metaorder_relaxation_bps: S,
}

// H(N) = ζ(β)−ζ(β,N+1), the sum of j^−β for integer N.
// Use the Euler–Maclaurin tail (DLMF 25.11.43) after 12 terms.
// Also compute 2 H(N)−H(2N) without subtracting nearly equal
// levels when β is small, including the zero-decay limit.
fn propagator_sums<S: Real>(n: S, beta: S) -> (S, S) {
    // At j, take the first and second differences at spacing N.
    let differences = |j: f64, exponent: S| {
        let log_retained = -exponent * (n / j).ln_1p();
        let start = -log_retained.exp_m1();
        let retained = log_retained.exp();
        let end = -(-exponent * (n / (n + j)).ln_1p()).exp_m1();
        (start, start - retained * end, retained, end)
    };
    let a = 13_f64;
    let factor = (-beta * a.ln()).exp();
    let (h, d, retained, end) = differences(a, beta);
    let power = S::one() - beta;
    let mut total = factor * ((n * retained - h * a) / power + h * 0.5);
    let mut drop = factor * ((n * (retained * (end * 2.)) - d * a) / power + d * 0.5);
    for j in 1..13 {
        let j = j as f64;
        let (h, d, _, _) = differences(j, beta);
        let value = (-beta * j.ln()).exp();
        total += value * h;
        drop += value * d;
    }
    let mut scale = factor * beta / a;
    let mut exponent = beta + 1.;
    for c in [
        1. / 12.,
        -1. / 720.,
        1. / 30240.,
        -1. / 1209600.,
        1. / 47900160.,
        -691. / 1307674368000.,
        1. / 74724249600.,
    ] {
        let (h, d, _, _) = differences(a, exponent);
        total += scale * c * h;
        drop += scale * c * d;
        scale *= exponent * (exponent + 1.) / (a * a);
        exponent += S::from_f64(2.);
    }
    (total, drop)
}

/// Equal-sign unit trades in [Bouchaud et al., equations 12 and 23](https://arxiv.org/pdf/cond-mat/0307332#page=14).
/// Use the stated unshifted power law and the smooth Hurwitz-zeta extension
/// of the discrete sum for fractional N. The quoted execution price also
/// includes a local half-spread that relaxes exponentially after completion.
#[inline]
pub fn evaluate_bouchaud_gefen_potters_wyart_propagator_impact<S: Real>(
    cfg: &BouchaudGefenPottersWyartPropagatorSpec<S>,
) -> BouchaudGefenPottersWyartPropagatorReport<S> {
    let gamma = cfg
        .order_sign_correlation_gamma
        .max_val(S::zero())
        .min_val(S::one());
    let g0 = cfg.bare_single_trade_impact_bps.max_val(S::zero());
    let n = cfg.metaorder_trade_count.max_val(S::one());
    let relaxation = cfg.market_maker_relaxation_kappa.max_val(S::zero());
    let half_spread = cfg.market_maker_spread_bps.max_val(S::zero()) * 0.5;
    let beta = (S::one() - gamma) * 0.5;
    let (sum, drop) = propagator_sums(n, beta);
    BouchaudGefenPottersWyartPropagatorReport {
        critical_propagator_decay_beta: beta,
        terminal_lag_propagator_bps: g0 * n.pow(-beta),
        cumulative_metaorder_impact_bps: g0 * sum + half_spread,
        post_metaorder_relaxation_bps: g0 * drop - half_spread * (-relaxation * n).exp_m1(),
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
    /// Temporary price impact per unit trading rate $\eta > 0$.
    pub temporary_impact_slope: S,
    /// Execution volatility $\sigma > 0$.
    pub volatility: S,
    /// Weight on the full shortfall variance $\lambda_{\text{risk}} > 0$.
    pub risk_aversion: S,
    /// Number of equal-rate slices per leg. It cancels with the slice duration.
    pub num_slices: S,
    /// One-way horizon $T > 0$. A round trip takes $2T$.
    pub execution_horizon: S,
}

/// Output metrics for the Huberman & Stanzl (2004) no-price-manipulation impact model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanStanzlNoManipulationMetrics<S: Real> {
    /// Symmetrized no-manipulation linear permanent impact slope $\bar{\gamma}$.
    pub no_manipulation_permanent_slope: S,
    /// Larger net profit of the two opposite constant-rate round trips.
    pub round_trip_manipulation_bound: S,
    /// Expected cash cost of the one-way optimum with symmetric permanent impact.
    pub manipulation_free_execution_cost: S,
    /// Risk-adjusted urgency decay rate $\kappa = \sqrt{\lambda \sigma^2 / \eta}$.
    pub urgency_decay_rate: S,
}

/// Reduced-form Huberman–Stanzl diagnostic for a fixed pair of constant-rate
/// legs. Each slice trades at its average permanent impact plus η times its
/// rate. A nonpositive result covers only these two round trips.
#[inline]
pub fn evaluate_huberman_stanzl_no_price_manipulation_impact<S: Real>(
    spec: &HubermanStanzlNoManipulationSpec<S>,
) -> HubermanStanzlNoManipulationMetrics<S> {
    use super::optimal_execution::{
        AlmgrenChrissCaraExecutionSpec, evaluate_almgren_chriss_cara_optimal_execution,
    };
    let q = spec.order_quantity.max_val(S::zero());
    let eta = positive_or(spec.temporary_impact_slope, 1e-6);
    let t = positive_or(spec.execution_horizon, 1e-4);
    let gamma_bar = spec.permanent_buy_slope * 0.5 + spec.permanent_sell_slope * 0.5;
    let gap = (spec.permanent_sell_slope - spec.permanent_buy_slope).abs();
    let rt_bound = (gap * 0.5 - eta / t * 2.) * q * q;
    // The shared CARA solver weights variance by half its risk parameter.
    let leg = evaluate_almgren_chriss_cara_optimal_execution(&AlmgrenChrissCaraExecutionSpec {
        initial_shares_x0: q,
        liquidation_horizon_t: t,
        temporary_impact_eta: eta,
        permanent_impact_gamma: gamma_bar,
        asset_price_volatility_sigma: spec.volatility,
        cara_risk_aversion_lambda: spec.risk_aversion * 2.,
    });
    HubermanStanzlNoManipulationMetrics {
        no_manipulation_permanent_slope: gamma_bar,
        round_trip_manipulation_bound: rt_bound,
        manipulation_free_execution_cost: leg.total_expected_implementation_shortfall,
        urgency_decay_rate: leg.urgency_parameter_kappa,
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
    /// Share of total price impact driven by permanent variable information $\in [0, 1]$.
    pub permanent_variable_impact_share: S,
}

/// [Sadka and Scherbina, equations 4 and 6](https://conference.nber.org/confer/2005/URCs05/sadka.pdf#page=24)
/// without a fixed permanent intercept. The innovation share affects only
/// the permanent component. The transitory quote applies to the whole trade.
/// A quote with zero total impact is assigned zero permanent share.
#[inline]
pub fn evaluate_sadka_illiquidity_permanent_variable_impact<S: Real>(
    spec: &SadkaIlliquidityImpactSpec<S>,
) -> SadkaIlliquidityImpactMetrics<S> {
    let v = spec.order_size_thousands.max_val(S::zero());
    let eta = spec
        .unexpected_order_flow_share
        .max_val(S::zero())
        .min_val(S::one());
    let lam_p = spec.permanent_variable_slope.max_val(S::zero());
    let lam_t = spec.transitory_variable_slope.max_val(S::zero());
    let psi = spec.fixed_half_spread_cost.max_val(S::zero());
    let price = positive_or(spec.reference_price, f64::NAN);
    let scale = ScaledJetCoeff::from_f64(10_000.) / price.val();
    let unit = price / price.val();
    let perm_var_bps = S::sum_products(&[(scale, [lam_p, eta, v])]) / unit;
    let trans_bps = S::sum_products(&[(scale, [psi, S::one()]), (scale, [lam_t, v])]) / unit;
    let tot_bps = perm_var_bps + trans_bps;
    let perm_share = if tot_bps.val() == 0. {
        S::zero()
    } else {
        perm_var_bps / tot_bps
    };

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
/// *Journal of Financial Economics* 61(2), 289–307.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChakravartyStealthTradingSpec<S: Real> {
    /// Trade order size in thousands of shares $Q_{\text{ksh}} > 0$ (e.g. `3.2`).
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
    /// Local size weight centered on a 3,000-share order.
    pub stealth_medium_size_weight: S,
    /// Unavailable (NaN). A cumulative share requires trade and price history.
    pub cumulative_stealth_price_impact_share: S,
    /// Per-trade permanent price impact in basis points.
    pub permanent_stealth_impact_bps: S,
    /// Unavailable (NaN). No execution objective or admissible schedule is specified.
    pub optimal_stealth_slice_k_shares: S,
}

/// Local impact illustration motivated by [Chakravarty (2001), table 1](https://econwpa.ub.uni-muenchen.de/econ-wp/fin/papers/0201/0201003.pdf#page=9).
/// The local size weight and basis-point coefficients describe a scenario.
/// The empirical share in the paper is a sample statistic.
#[inline]
pub fn evaluate_chakravarty_medium_size_stealth_trading_price_impact<S: Real>(
    spec: &ChakravartyStealthTradingSpec<S>,
) -> ChakravartyStealthTradingMetrics<S> {
    let q = spec.order_size_k_shares.max_val(S::zero());
    let share = spec
        .institutional_flow_share
        .max_val(S::zero())
        .min_val(S::one());
    let sigma = spec.information_asymmetry_volatility.max_val(S::zero());
    let depth = positive_or(spec.retail_noise_liquidity_depth, f64::NAN);
    let weight = if q.val() == 0. {
        S::zero()
    } else {
        let distance = ql_math::scaled_math::log_ratio(q, S::from_f64(3.));
        (-distance * distance * 0.55).exp()
    };
    let impact_bps = S::sum_products(&[(
        ScaledJetCoeff::from_f64(28.) / depth.val(),
        [sigma, share, S::one() + weight * 1.4, q.sqrt()],
    )]) / (depth / depth.val());
    ChakravartyStealthTradingMetrics {
        stealth_medium_size_weight: weight,
        cumulative_stealth_price_impact_share: S::from_f64(f64::NAN),
        permanent_stealth_impact_bps: impact_bps,
        optimal_stealth_slice_k_shares: S::from_f64(f64::NAN),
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
    /// Downstairs cost less upstairs cost, in basis points.
    pub upstairs_information_savings_bps: S,
}

/// Illustrative routing comparison after Madhavan and Cheng. The downstairs
/// fee (4 bps), screening coefficient (0.68) and routing noise (8 bps)
/// are local scenario choices.
#[inline]
pub fn evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity<S: Real>(
    spec: &MadhavanChengBlockExecutionSpec<S>,
) -> MadhavanChengBlockExecutionMetrics<S> {
    let q = spec.normalized_block_size.max_val(S::zero());
    let credibility = spec
        .liquidity_reputation_credibility
        .max_val(S::zero())
        .min_val(S::one());
    let slope = spec.downstairs_adverse_selection_slope.max_val(S::zero());
    let fee = spec.upstairs_search_commission_bps.max_val(S::zero());
    let cost_down = S::from_f64(4.) + slope * q;
    let cost_up = fee
        + S::sum_products(&[(
            ScaledJetCoeff::from_f64(1.),
            [slope, q, S::one() - credibility * 0.68],
        )]);
    let savings = S::sum_products(&[
        (ScaledJetCoeff::from_f64(0.68), [slope, q, credibility]),
        (ScaledJetCoeff::from_f64(4.), [S::one(); 3]),
        (ScaledJetCoeff::from_f64(-1.), [fee, S::one(), S::one()]),
    ]);
    let p_up = (savings / 8.).norm_cdf();

    MadhavanChengBlockExecutionMetrics {
        downstairs_execution_cost_bps: cost_down,
        upstairs_execution_cost_bps: cost_up,
        upstairs_routing_probability: p_up,
        upstairs_information_savings_bps: savings,
    }
}

/// Configuration for the Seppi (1990, *Journal of Finance*, 45(1), 73–94)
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

/// Local screening illustration after Seppi. The exponential reputation
/// discount and coefficient 0.35 are scenario assumptions. A deterministic
/// fundamental value carries no informational discount.
#[inline]
pub fn evaluate_seppi_upstairs_block_market_equilibrium_price_impact<S: Real>(
    cfg: &SeppiUpstairsBlockEquilibriumConfig<S>,
) -> SeppiUpstairsBlockEquilibriumReport<S> {
    let q = cfg.block_order_size_lots.max_val(S::zero());
    let sig_v = cfg.fundamental_volatility_bps.max_val(S::zero());
    let reputation = cfg.upstairs_reputation_penalty_bps.max_val(S::zero());
    let inventory = cfg.dealer_inventory_cost_bps_per_lot.max_val(S::zero());
    let slope = cfg.downstairs_kyle_lambda_bps_per_lot.max_val(S::zero());

    let temp_disc = S::sum_products(&[(ScaledJetCoeff::from_f64(0.5), [inventory, q])]);
    let (screen, variation) = if sig_v.val() == 0. {
        (ScaledJetCoeff::ZERO, S::zero())
    } else {
        impact_exponential(-reputation / sig_v)
    };
    let perm_up = S::sum_products(&[(screen * 0.35, [slope, q, variation])]);
    let total_up = temp_disc + perm_up;
    let savings = S::sum_products(&[
        (ScaledJetCoeff::from_f64(1.), [slope, q, S::one()]),
        (ScaledJetCoeff::from_f64(-0.5), [inventory, q, S::one()]),
        (screen * (-0.35), [slope, q, variation]),
    ]);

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

/// Local three-group weighting illustration after Barclay and Warner.
/// The medium group covers trades from 500 through 9,999 shares. The
/// other two groups split the residual count evenly before reweighting.
#[inline]
pub fn evaluate_barclay_warner_stealth_trading_medium_lot_concentration<S: Real>(
    cfg: &BarclayWarnerStealthTradingConfig<S>,
) -> BarclayWarnerStealthTradingReport<S> {
    let info = cfg.private_information_intensity.max_val(S::zero());
    let small = cfg.small_lot_fixed_ticket_cost_bps.max_val(S::zero());
    let large = cfg.large_block_detection_penalty_bps.max_val(S::zero());
    let medium = cfg
        .medium_size_trade_count_share
        .max_val(S::zero())
        .min_val(S::one());

    // Factor out the largest log weight. Without this shift the
    // shares can overflow even though every share is in [0,1].
    let advantage = info * 0.55 + small * 0.015 + large * 0.015;
    let other = (S::one() - medium) * 0.5;
    let spread = (small.val() / 25.).min(large.val() / 35.);
    let shift = (advantage.val() + spread).min(-medium.val().ln());
    let weight = ScaledJetCoeff::from_log_product(1., shift.min(1e6));
    let offset = (-medium.val().ln() - advantage.val()).min(spread);
    let residual = -(advantage - advantage.val()) + offset;
    let w_med = S::sum_products(&[(weight, [medium])]);
    let w_small = other * (residual - small / 25.).exp();
    let w_large = other * (residual - large / 35.).exp();
    let total = w_med + w_small + w_large;
    let sh_med = w_med / total;
    let sh_small = w_small / total;
    let sh_large = w_large / total;
    let disp_ratio = S::sum_products(&[(weight, [S::one() / total])]);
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

/// Local illustration of the effect of prior price run-up on asymmetry
/// after Saar (2001). Both sides have the same square-root size scaling.
/// The ratio reports its continuous limit at zero size or signal probability.
#[inline]
pub fn evaluate_saar_institutional_order_flow_search_price_impact<S: Real>(
    cfg: &SaarBlockImpactAsymmetryConfig<S>,
) -> SaarBlockImpactAsymmetryReport<S> {
    let q = cfg.block_trade_size.max_val(S::zero());
    let signal = cfg
        .favorable_signal_prior_prob
        .max_val(S::zero())
        .min_val(S::one());
    let holding = cfg
        .institutional_holding_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let exponent = -cfg.prior_price_run_up_index * 1.4;
    let buy = S::one() + (S::one() - holding) * 0.8;
    let sell = S::from_f64(0.45) + holding * 0.75;
    let amount = q.sqrt();
    let impact = |side: S, log: S| {
        let (weight, variation) = impact_exponential(log);
        S::sum_products(&[(weight * 18., [amount, signal, side, variation])])
    };
    let buy_imp = impact(buy, exponent);
    let sell_imp = impact(sell, -exponent);
    let asym_wedge = buy_imp - sell_imp;
    let (weight, variation) = impact_exponential(exponent * 2.);
    let ratio = S::sum_products(&[(weight, [buy / sell, variation])]);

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
    /// Unavailable (NaN). A principal-weighted difference requires signed packages and their values.
    pub buy_minus_sell_package_asymmetry_bps: S,
}

/// Illustrative package impact and reversal after [Chan and Lakonishok](https://www.lsvasset.com/pdf/research-papers/The-Behavior-of-Stock-Prices-Around-Institutional-Trades-1995.pdf#page=2).
/// The coefficients are scenario choices. Execution includes at least one trading day.
#[inline]
pub fn evaluate_chan_lakonishok_institutional_trade_package_price_impact<S: Real>(
    cfg: &ChanLakonishokTradePackageConfig<S>,
) -> ChanLakonishokTradePackageReport<S> {
    let q_adv = cfg.package_to_daily_volume_ratio.max_val(S::zero());
    let n_days = cfg.package_duration_days.max_val(S::one());
    let urg = cfg.manager_urgency_turnover_score.max_val(S::zero());
    let depth = positive_or(cfg.market_cap_liquidity_depth, f64::NAN);

    let tot_imp = S::sum_products(&[(
        ScaledJetCoeff::from_f64(64.) / depth.val(),
        [
            q_adv.sqrt(),
            S::one() + urg * 0.45,
            S::one() + n_days.ln() * 0.12,
        ],
    )]) / (depth / depth.val());
    let rev_share = S::from_f64(0.28) / (S::one() + S::from_f64(0.25) * n_days);
    let rev_bps = tot_imp * rev_share;
    let perm_bps = tot_imp - rev_bps;

    ChanLakonishokTradePackageReport {
        open_to_close_package_impact_bps: tot_imp,
        post_package_liquidity_reversal_bps: rev_bps,
        permanent_package_impact_bps: perm_bps,
        buy_minus_sell_package_asymmetry_bps: S::from_f64(f64::NAN),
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

/// Local search illustration after Keim and Madhavan. A Poisson leakage
/// event has probability 1−exp(−ηt), including at zero search time.
#[inline]
pub fn evaluate_keim_madhavan_upstairs_block_information_leakage_impact<S: Real>(
    spec: &KeimMadhavanUpstairsBlockLeakageSpec<S>,
) -> KeimMadhavanUpstairsBlockLeakageMetrics<S> {
    let q_frac = spec.block_fraction_shares_outstanding.max_val(S::zero());
    let t_srch = spec.upstairs_search_days.max_val(S::zero());
    let eta = spec.information_leakage_intensity.max_val(S::zero());
    let sig = spec.stock_return_volatility.max_val(S::zero());
    let gam_d = spec.dealer_inventory_risk_aversion.max_val(S::zero());

    let size_scale = q_frac.sqrt() * 10.;
    let event = -(-eta * t_srch).exp_m1();
    let leak_bps = S::sum_products(&[(ScaledJetCoeff::from_f64(48.), [size_scale, sig, event])]);
    let recovery = S::one() + t_srch * 0.2;
    let temp_bps = S::sum_products(&[(
        ScaledJetCoeff::from_f64(32.) / recovery.val(),
        [gam_d, sig, sig, size_scale],
    )]) / (recovery / recovery.val());
    let perm_bps =
        leak_bps + S::sum_products(&[(ScaledJetCoeff::from_f64(22.), [size_scale, sig])]);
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
    /// Block volume as a fraction of normal daily volume $V_{\text{block}} / ADV > 0$.
    pub block_to_adv_ratio: S,
    /// Elapsed trades since the block print. Zero denotes the print itself.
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

/// Illustrative exponential recovery after Holthausen, Leftwich and Mayers.
/// The coefficients are local assumptions. At the print all temporary
/// impact remains. Zero recovery speed preserves the initial impact.
#[inline]
pub fn evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary<S: Real>(
    spec: &HolthausenLeftwichMayersBlockSpeedSpec<S>,
) -> HolthausenLeftwichMayersBlockSpeedMetrics<S> {
    let q_adv = spec.block_to_adv_ratio.max_val(S::zero());
    let k_tr = spec.post_block_elapsed_trades.max_val(S::zero());
    let lam_r = spec.specialist_recovery_speed.max_val(S::zero());
    let om_sell = spec
        .seller_initiated_asymmetry_weight
        .max_val(S::zero())
        .min_val(S::one());
    let th_inf = spec.information_signal_ratio.max_val(S::zero());

    let sqrt_q = q_adv.sqrt();
    // Buyer-initiated blocks have larger permanent effect; seller-initiated blocks have larger temporary rebate
    let perm_bps =
        S::from_f64(42.0) * sqrt_q * th_inf * (S::one() + S::from_f64(0.45) * (S::one() - om_sell));
    let temp_0_bps = S::from_f64(36.0) * sqrt_q * (S::from_f64(0.50) + om_sell)
        / (S::one() + S::from_f64(0.25) * th_inf);
    let init_bps = perm_bps + temp_0_bps;

    let (weight, variation) = impact_exponential(-lam_r * k_tr);
    let residual_temp_bps = S::sum_products(&[(weight, [temp_0_bps, variation])]);
    let remaining_bps = perm_bps + residual_temp_bps;

    HolthausenLeftwichMayersBlockSpeedMetrics {
        initial_block_print_impact_bps: init_bps,
        permanent_information_effect_bps: perm_bps,
        residual_temporary_effect_at_k_bps: residual_temp_bps,
        total_remaining_impact_at_k_bps: remaining_bps,
    }
}

/// Risk-neutral execution against an exponentially recovering block book.
/// Both impact coefficients are price changes per traded unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientImpactSpec<S: Real = f64> {
    /// Signed parent order quantity Q.
    pub order_size: S,
    /// Fundamental price volatility. Validated but absent from the mean cost.
    pub volatility: S,
    /// Transient price impact κ, the inverse depth less permanent impact.
    pub liquidity: S,
    /// Recovery rate ρ in inverse horizon units.
    pub resilience: S,
    pub horizon: S,
    /// Permanent linear price impact γ.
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
        {
            return Err("invalid transient impact domain");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObizhaevaWangTransientImpactMetrics<S: Real = f64> {
    /// Expected cash cost over the unaffected quote, excluding spread.
    pub execution_cost: S,
    /// Cash cost due to transient impact.
    pub temporary_impact: S,
    pub permanent_impact_cost: S,
    /// Signed interior rate, excluding the two endpoint trades.
    pub optimal_rate: S,
}

/// [Obizhaeva and Wang, equation (31)](https://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf#page=17).
/// Trade Q/(2+ρT) at each endpoint and ρQ/(2+ρT) between them. The
/// expected impact cost is γQ²/2 + κQ²/(2+ρT), also at zero resilience.
#[inline]
pub fn evaluate_obizhaeva_wang_transient_impact<S: Real>(
    spec: &ObizhaevaWangTransientImpactSpec<S>,
) -> ObizhaevaWangTransientImpactMetrics<S> {
    let neutral = neutral_blocks(
        spec.order_size,
        spec.horizon,
        spec.resilience,
        spec.permanent_impact,
        spec.liquidity,
    );
    ObizhaevaWangTransientImpactMetrics {
        execution_cost: neutral.cost(),
        temporary_impact: neutral.temporary,
        permanent_impact_cost: neutral.permanent,
        optimal_rate: neutral.rate,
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
