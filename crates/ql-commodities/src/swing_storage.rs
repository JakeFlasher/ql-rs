use crate::CommodityFuturesCurve;
use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct WarinBaeuerleStorageRollingHedgeSpec<T: Real = f64> {
    pub forward_curve: Vec<T>,
    pub decision_times: Vec<T>,
    pub max_capacity: T,
    pub initial_inventory: T,
    pub max_injection_step: T,
    pub max_withdrawal_step: T,
    pub injection_loss_fraction: T,
    pub spot_ou_volatility: T,
    pub spot_ou_mean_reversion: T,
    pub discount_rate: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct WarinBaeuerleStorageRollingHedgeReport<T: Real = f64> {
    pub static_intrinsic_value: T,
    pub stochastic_total_storage_value: T,
    pub extrinsic_optionality_value: T,
    pub forward_pillar_deltas: Vec<T>,
    pub unhedged_pnl_variance: T,
    pub warin_delta_hedged_pnl_variance: T,
    pub hedge_variance_reduction_ratio: T,
}
pub fn evaluate_warin_baeuerle_storage_rolling_hedge<T: Real>(
    s: &WarinBaeuerleStorageRollingHedgeSpec<T>,
) -> WarinBaeuerleStorageRollingHedgeReport<T> {
    const Z_GH5: [f64; 5] = [
        -2.8569700138728056,
        -1.355626179974266,
        0.0,
        1.355626179974266,
        2.8569700138728056,
    ];
    const W_GH5: [f64; 5] = [
        0.01125741132772069,
        0.22207592200561266,
        0.5333333333333333,
        0.22207592200561266,
        0.01125741132772069,
    ];
    let n = s.forward_curve.len();
    let cap = s.max_capacity.max_val(T::from_f64(1e-8));
    let inv_step = cap / T::from_f64(10.0);
    let init_idx = (s.initial_inventory / inv_step)
        .val()
        .round()
        .clamp(0.0, 10.0) as usize;
    let tau = T::from_f64(0.05);
    let one_plus_loss = T::one() + s.injection_loss_fraction;
    let one_minus_loss = T::one() - s.injection_loss_fraction;
    let w_gh5: [T; 5] = W_GH5.map(T::from_f64);
    let grid_actions: [(T, T, usize, usize); 11] = std::array::from_fn(|g| {
        let inv = T::from_f64(g as f64) * inv_step;
        let inj = s.max_injection_step.min_val((cap - inv).max_val(T::zero()));
        let wd = s.max_withdrawal_step.min_val(inv.max_val(T::zero()));
        let gi = ((inv + inj) / inv_step).val().round().clamp(0.0, 10.0) as usize;
        let gw = ((inv - wd) / inv_step).val().round().clamp(0.0, 10.0) as usize;
        (inj, wd, gi, gw)
    });
    let dfs: Vec<T> = (0..n)
        .map(|i| {
            let t = s.decision_times.get(i).copied().unwrap_or(T::zero());
            let prev = if i == 0 {
                T::zero()
            } else {
                s.decision_times.get(i - 1).copied().unwrap_or(T::zero())
            };
            let dt = t - prev;
            (-s.discount_rate * dt).exp()
        })
        .collect();
    let softmax = |vals: &[T]| -> T {
        let m = vals
            .iter()
            .map(|v| v.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mm = T::from_f64(m);
        let sum = vals
            .iter()
            .fold(T::zero(), |acc, &v| acc + ((v - mm) / tau).exp());
        mm + tau * sum.ln()
    };
    let run_dp = |spots: &[T]| -> (T, Vec<T>) {
        let mut next = [T::zero(); 11];
        let mut initial_path = vec![T::zero(); n];
        for i in (0..n).rev() {
            let mut cur = [T::zero(); 11];
            let df = dfs[i];
            for g in 0..11 {
                let (inj, wd, gi, gw) = grid_actions[g];
                let hold = df * next[g];
                let inject = df * (next[gi] - spots[i] * inj * one_plus_loss);
                let withdraw = df * (next[gw] + spots[i] * wd * one_minus_loss);
                cur[g] = softmax(&[hold, inject, withdraw]);
            }
            initial_path[i] = cur[init_idx];
            next = cur;
        }
        (next[init_idx], initial_path)
    };
    let (static_value, _) = run_dp(&s.forward_curve);
    let mut spot_nodes = Vec::<[T; 5]>::with_capacity(n);
    let mut value_nodes = vec![[T::zero(); 5]; n];
    let kappa = s.spot_ou_mean_reversion;
    let two_kappa = T::from_f64(2.0) * kappa;
    let sig_abs = s.spot_ou_volatility.abs();
    for i in 0..n {
        let ti = s
            .decision_times
            .get(i)
            .copied()
            .unwrap_or(T::zero())
            .max_val(T::zero());
        let si = sig_abs
            * (ti * crate::schwartz_smith::decay_ratio(two_kappa * ti))
                .max_val(T::zero())
                .sqrt();
        let half_si2 = T::from_f64(0.5) * si * si;
        spot_nodes.push(std::array::from_fn(|q| {
            s.forward_curve[i] * (si * T::from_f64(Z_GH5[q]) - half_si2).exp()
        }));
    }
    let mut spots = vec![T::zero(); n];
    for q in 0..5 {
        for i in 0..n {
            spots[i] = spot_nodes[i][q];
        }
        let (_, path) = run_dp(&spots);
        for i in 0..n {
            value_nodes[i][q] = path[i];
        }
    }
    let stochastic_total = if n == 0 {
        static_value
    } else {
        (0..5).fold(T::zero(), |acc, q| acc + w_gh5[q] * value_nodes[0][q])
    };
    let mut deltas = vec![T::zero(); n];
    let mut unhedged = T::zero();
    let mut hedged = T::zero();
    for i in 0..n {
        let mean_v = (0..5).fold(T::zero(), |a, q| a + w_gh5[q] * value_nodes[i][q]);
        let mean_s = (0..5).fold(T::zero(), |a, q| a + w_gh5[q] * spot_nodes[i][q]);
        let cov = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (value_nodes[i][q] - mean_v) * (spot_nodes[i][q] - mean_s)
        });
        let var_s = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (spot_nodes[i][q] - mean_s) * (spot_nodes[i][q] - mean_s)
        });
        deltas[i] = cov / var_s.max_val(T::from_f64(1e-12));
        let var_v = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (value_nodes[i][q] - mean_v) * (value_nodes[i][q] - mean_v)
        });
        let var_h = (0..5).fold(T::zero(), |a, q| {
            let r = value_nodes[i][q] - deltas[i] * (spot_nodes[i][q] - s.forward_curve[i]);
            a + w_gh5[q] * (r - mean_v) * (r - mean_v)
        });
        unhedged += var_v;
        hedged += var_h;
    }
    let extr = (stochastic_total - static_value).max_val(T::zero());
    WarinBaeuerleStorageRollingHedgeReport {
        static_intrinsic_value: static_value,
        stochastic_total_storage_value: stochastic_total.max_val(static_value),
        extrinsic_optionality_value: extr,
        forward_pillar_deltas: deltas,
        unhedged_pnl_variance: unhedged,
        warin_delta_hedged_pnl_variance: hedged,
        hedge_variance_reduction_ratio: T::one() - hedged / unhedged.max_val(T::from_f64(1e-12)),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SwingOptionSpec<T: Real> {
    pub exercise_times: Vec<f64>,
    pub strike: T,
    pub unit_volume: T,
    pub min_exercises: usize,
    pub max_exercises: usize,
    pub is_call: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GasStorageSpec<T: Real> {
    pub decision_times: Vec<f64>,
    pub max_capacity: f64,
    pub initial_inventory: f64,
    pub max_injection_rate: f64,
    pub max_withdrawal_rate: f64,
    pub injection_loss: T,
    pub withdrawal_loss: T,
    pub injection_cost: T,
    pub withdrawal_cost: T,
    pub inventory_grid_points: usize,
}

#[derive(Clone, Debug)]
struct OuTree<T: Real> {
    times: Vec<f64>,
    dx: T,
    states: Vec<Vec<T>>,
    probs: Vec<Vec<T>>,
    j_bounds: Vec<isize>,
    kappa: T,
    sigma: T,
    j_max: isize,
    state_exp: Vec<T>,
}

fn ou_var<T: Real>(kappa: T, sigma: T, dt: f64) -> T {
    let dt_t = T::from_f64(dt);
    let u = kappa * dt_t;
    if u.val().abs() < 1e-6 {
        sigma
            * sigma
            * (dt_t - kappa * dt_t * dt_t + kappa * kappa * dt_t * dt_t * dt_t * (2.0 / 3.0))
    } else {
        sigma * sigma * (T::one() - (-kappa * 2.0 * dt_t).exp()) / (kappa * 2.0)
    }
}

fn make_times(raw: &[f64], steps_per_interval: usize) -> Vec<f64> {
    if raw.is_empty() {
        return vec![0.0];
    }
    let mut sorted = raw.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let mut times = vec![0.0];
    let mut prev = 0.0;
    let n = steps_per_interval.max(1);
    for &end in &sorted {
        if end <= prev + 1e-14 {
            continue;
        }
        for i in 1..=n {
            times.push(prev + (end - prev) * i as f64 / n as f64);
        }
        prev = end;
    }
    times
}

fn build_tree<T: Real>(times: Vec<f64>, kappa: T, sigma: T) -> OuTree<T> {
    let max_dt = times
        .windows(2)
        .map(|w| (w[1] - w[0]).max(0.0))
        .fold(0.0, f64::max)
        .max(1e-12);
    let dx = (ou_var(kappa, sigma, max_dt) * 3.0)
        .max_val(T::from_f64(1e-16))
        .sqrt()
        .max_val(T::from_f64(1e-8));
    let j_max = if kappa.val() * max_dt > 1e-4 {
        (0.184 / (kappa.val() * max_dt)).ceil() as isize
    } else {
        (times.len() - 1).max(1) as isize
    };
    let mut j_bounds = Vec::with_capacity(times.len());
    let mut states: Vec<Vec<T>> = Vec::with_capacity(times.len());
    let mut probs: Vec<Vec<T>> = Vec::with_capacity(times.len());
    for m in 0..times.len() {
        let jb = (m as isize).min(j_max);
        j_bounds.push(jb);
        states.push((-jb..=jb).map(|j| dx * T::from_f64(j as f64)).collect());
        probs.push(vec![T::zero(); (2 * jb + 1) as usize]);
    }
    probs[0][0] = T::one();
    let dx2 = dx * dx;
    for m in 0..times.len().saturating_sub(1) {
        let dt = (times[m + 1] - times[m]).max(1e-12);
        let v = ou_var(kappa, sigma, dt);
        let decay = (-kappa * T::from_f64(dt)).exp();
        let jbn = j_bounds[m + 1];
        let (current, next) = probs.split_at_mut(m + 1);
        let current = &current[m];
        let next = &mut next[0];
        for (idx, &q) in current.iter().enumerate() {
            if q.val() == 0.0 {
                continue;
            }
            let x = states[m][idx];
            let mu = x * decay;
            let k = ((mu / dx).val().round() as isize).clamp(-jbn + 1, jbn - 1);
            let e = mu - dx * T::from_f64(k as f64);
            let pd = (v + e * e - e * dx) / (dx2 * 2.0);
            let pm = T::one() - (v + e * e) / dx2;
            let pu = (v + e * e + e * dx) / (dx2 * 2.0);
            for (node, prob) in [(k - 1, q * pd), (k, q * pm), (k + 1, q * pu)] {
                let ii = (node + jbn).clamp(0, 2 * jbn) as usize;
                next[ii] += prob;
            }
        }
    }
    let state_exp = (-j_max..=j_max)
        .map(|j| (dx * T::from_f64(j as f64)).exp())
        .collect();
    OuTree {
        times,
        dx,
        states,
        probs,
        j_bounds,
        kappa,
        sigma,
        j_max,
        state_exp,
    }
}

type Transition<T> = (isize, T, T, T, T);

struct TransitionParams<T: Real> {
    dt: f64,
    v: T,
    decay: T,
    dx2: T,
    two_dx2: T,
}

fn transition_with_params<T: Real>(
    tree: &OuTree<T>,
    m: usize,
    j: isize,
    params: TransitionParams<T>,
) -> Transition<T> {
    let TransitionParams {
        dt,
        v,
        decay,
        dx2,
        two_dx2,
    } = params;
    let mu = tree.dx * T::from_f64(j as f64) * decay;
    let jbn = tree.j_bounds[m + 1];
    let k = ((mu / tree.dx).val().round() as isize).clamp(-jbn + 1, jbn - 1);
    let e = mu - tree.dx * T::from_f64(k as f64);
    let pd = (v + e * e - e * tree.dx) / two_dx2;
    let pm = T::one() - (v + e * e) / dx2;
    let pu = (v + e * e + e * tree.dx) / two_dx2;
    (k, pd, pm, pu, T::from_f64(dt))
}

fn step_transitions_into<T: Real>(tree: &OuTree<T>, m: usize, out: &mut [Transition<T>]) {
    let jb = tree.j_bounds[m];
    let dt = (tree.times[m + 1] - tree.times[m]).max(1e-12);
    let v = ou_var(tree.kappa, tree.sigma, dt);
    let decay = (-tree.kappa * T::from_f64(dt)).exp();
    let dx2 = tree.dx * tree.dx;
    let two_dx2 = dx2 * 2.0;
    for (idx, j) in (-jb..=jb).enumerate() {
        out[idx] = transition_with_params(
            tree,
            m,
            j,
            TransitionParams {
                dt,
                v,
                decay,
                dx2,
                two_dx2,
            },
        );
    }
}

fn node_spots_into<T: Real>(
    tree: &OuTree<T>,
    curve: &CommodityFuturesCurve<T>,
    m: usize,
    out: &mut [T],
) {
    let fwd = curve.futures_price(T::from_f64(tree.times[m].max(1e-8)));
    let den = tree.probs[m]
        .iter()
        .enumerate()
        .fold(T::zero(), |a, (idx, p)| {
            a + *p * tree.state_exp[(idx as isize - tree.j_bounds[m] + tree.j_max) as usize]
        })
        .max_val(T::from_f64(1e-14));
    let inv_den = T::one() / den;
    for (idx, (slot, _)) in out.iter_mut().zip(&tree.states[m]).enumerate() {
        *slot =
            fwd * tree.state_exp[(idx as isize - tree.j_bounds[m] + tree.j_max) as usize] * inv_den;
    }
}

pub fn price_swing_option<T: Real>(
    spec: &SwingOptionSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
    steps_per_interval: usize,
) -> T {
    if spec.exercise_times.is_empty() {
        return T::zero();
    }
    let mut exercise_times = spec.exercise_times.clone();
    exercise_times.sort_by(f64::total_cmp);
    exercise_times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if exercise_times.is_empty() {
        return T::zero();
    }
    let times = make_times(&exercise_times, steps_per_interval);
    let tree = build_tree(times, kappa, sigma);
    let mut ex_rank = vec![None; tree.times.len()];
    for (r, t) in exercise_times.iter().enumerate() {
        if let Some(m) = tree.times.iter().position(|x| (*x - *t).abs() < 1e-10) {
            ex_rank[m] = Some(r);
        }
    }
    let n = tree.times.len().saturating_sub(1);
    let umax = spec.max_exercises.min(exercise_times.len());
    let max_width = tree
        .j_bounds
        .iter()
        .map(|bound| (2 * bound + 1) as usize)
        .max()
        .unwrap_or(1);
    let mut values = vec![T::zero(); (umax + 1) * max_width];
    let mut next = vec![T::zero(); (umax + 1) * max_width];
    let mut transitions = vec![(0isize, T::zero(), T::zero(), T::zero(), T::zero()); max_width];
    let mut spots = vec![T::zero(); max_width];
    node_spots_into(&tree, curve, n, &mut spots);
    let final_remaining = 1usize;
    for u in 0..=umax {
        for (idx, spot) in spots
            .iter()
            .enumerate()
            .take((2 * tree.j_bounds[n] + 1) as usize)
        {
            if u == umax {
                continue;
            }
            let cf = spec.unit_volume
                * if spec.is_call {
                    *spot - spec.strike
                } else {
                    spec.strike - *spot
                };
            values[u * max_width + idx] = if u + final_remaining <= spec.min_exercises {
                cf
            } else {
                T::zero().max_val(cf)
            };
        }
    }
    for m in (0..n).rev() {
        let jb = tree.j_bounds[m];
        let jbn = tree.j_bounds[m + 1];
        next.fill(T::zero());
        step_transitions_into(&tree, m, &mut transitions);
        let dt = transitions.first().map(|x| x.4).unwrap_or(T::zero());
        let df = (-rate * dt).exp();
        for u in 0..=umax {
            for j in -jb..=jb {
                let idx = (j + jb) as usize;
                let (k, pd, pm, pu, _) = transitions[idx];
                let val =
                    |node: isize| values[u * max_width + (node + jbn).clamp(0, 2 * jbn) as usize];
                next[u * max_width + idx] = df * (pd * val(k - 1) + pm * val(k) + pu * val(k + 1));
            }
        }
        if let Some(rank) = ex_rank[m] {
            node_spots_into(&tree, curve, m, &mut spots);
            let remaining = exercise_times.len() - rank;
            for u in 0..=umax {
                for j in -jb..=jb {
                    let idx = (j + jb) as usize;
                    let cf = spec.unit_volume
                        * if spec.is_call {
                            spots[idx] - spec.strike
                        } else {
                            spec.strike - spots[idx]
                        };
                    if u == umax {
                        continue;
                    }
                    let take = cf + next[(u + 1) * max_width + idx];
                    next[u * max_width + idx] = if u + remaining <= spec.min_exercises {
                        take
                    } else {
                        next[u * max_width + idx].max_val(take)
                    };
                }
            }
        }
        std::mem::swap(&mut values, &mut next);
    }
    values[0]
}

fn interpolate<T: Real>(values: &[T], x: f64, dv: f64) -> T {
    if x <= 0.0 {
        return values[0];
    }
    let g = values.len() - 1;
    if x >= g as f64 * dv {
        return values[g];
    }
    let z = x / dv;
    let i = z.floor() as usize;
    let w = z - i as f64;
    values[i] * (1.0 - w) + values[i + 1] * w
}

pub fn price_gas_storage<T: Real>(
    spec: &GasStorageSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> T {
    if spec.decision_times.is_empty() || spec.max_capacity <= 0.0 {
        return T::zero();
    }
    let times = make_times(&spec.decision_times, 1);
    let tree = build_tree(times, kappa, sigma);
    let g = spec.inventory_grid_points.max(2);
    let dv = spec.max_capacity / g as f64;
    let n = tree.times.len().saturating_sub(1);
    let max_width = tree
        .j_bounds
        .iter()
        .map(|bound| (2 * bound + 1) as usize)
        .max()
        .unwrap_or(1);
    let mut values = vec![T::zero(); (g + 1) * max_width];
    let mut next = vec![T::zero(); (g + 1) * max_width];
    let mut cont_by_j = vec![T::zero(); max_width * (g + 1)];
    let mut spots = vec![T::zero(); max_width];
    let mut initial_values = vec![T::zero(); g + 1];
    let mut transitions = vec![(0isize, T::zero(), T::zero(), T::zero(), T::zero()); max_width];
    let mut decision = vec![false; tree.times.len()];
    for t in &spec.decision_times {
        if let Some(m) = tree.times.iter().position(|x| (*x - *t).abs() < 1e-10) {
            decision[m] = true;
        }
    }
    if n > 0 && decision[n] {
        let dt_n = (tree.times[n] - tree.times[n - 1]).max(1e-12);
        node_spots_into(&tree, curve, n, &mut spots);
        for gi in 0..=g {
            let inv = gi as f64 * dv;
            let max_withdraw = inv.min(spec.max_withdrawal_rate * dt_n);
            for (idx, spot) in spots
                .iter()
                .enumerate()
                .take((2 * tree.j_bounds[n] + 1) as usize)
            {
                let withdraw_cash = ((T::one() - spec.withdrawal_loss) * *spot
                    - spec.withdrawal_cost)
                    * max_withdraw;
                values[gi * max_width + idx] = T::zero().max_val(withdraw_cash);
            }
        }
    }
    for m in (0..tree.times.len().saturating_sub(1)).rev() {
        let jb = tree.j_bounds[m];
        let jbn = tree.j_bounds[m + 1];
        let width = (2 * jb + 1) as usize;
        if decision[m] {
            node_spots_into(&tree, curve, m, &mut spots);
        }
        next.fill(T::zero());
        let dt = (tree.times[m + 1] - tree.times[m]).max(1e-12);
        let df = (-rate * dt).exp();
        step_transitions_into(&tree, m, &mut transitions);
        for j in -jb..=jb {
            let idx = (j + jb) as usize;
            let (k, pd, pm, pu, _) = transitions[idx];
            for gp in 0..=g {
                let val =
                    |node: isize| values[gp * max_width + (node + jbn).clamp(0, 2 * jbn) as usize];
                cont_by_j[idx * (g + 1) + gp] =
                    df * (pd * val(k - 1) + pm * val(k) + pu * val(k + 1));
            }
        }
        for gi in 0..=g {
            if !decision[m] {
                for idx in 0..width {
                    next[gi * max_width + idx] = cont_by_j[idx * (g + 1) + gi];
                }
                continue;
            }
            let inv = gi as f64 * dv;
            let lo = (inv - spec.max_withdrawal_rate * dt).max(0.0);
            let hi = (inv + spec.max_injection_rate * dt).min(spec.max_capacity);
            for j in -jb..=jb {
                let idx = (j + jb) as usize;
                let cont = &cont_by_j[idx * (g + 1)..(idx + 1) * (g + 1)];
                let buy_unit = (T::one() + spec.injection_loss) * spots[idx] + spec.injection_cost;
                let sell_unit =
                    (T::one() - spec.withdrawal_loss) * spots[idx] - spec.withdrawal_cost;
                let mut best = T::from_f64(-1e100);
                for (gp, cont_value) in cont.iter().enumerate().take(g + 1) {
                    let vp = gp as f64 * dv;
                    if vp + 1e-12 < lo || vp - 1e-12 > hi {
                        continue;
                    }
                    let dvv = vp - inv;
                    let cash = if dvv > 0.0 {
                        -buy_unit * dvv
                    } else if dvv < 0.0 {
                        sell_unit * (-dvv)
                    } else {
                        T::zero()
                    };
                    best = best.max_val(cash + *cont_value);
                }
                for vp in [lo, hi] {
                    let dvv = vp - inv;
                    let cash = if dvv > 0.0 {
                        -buy_unit * dvv
                    } else if dvv < 0.0 {
                        sell_unit * (-dvv)
                    } else {
                        T::zero()
                    };
                    best = best.max_val(cash + interpolate(cont, vp, dv));
                }
                next[gi * max_width + idx] = best;
            }
        }
        std::mem::swap(&mut values, &mut next);
    }
    let initial = spec.initial_inventory.clamp(0.0, spec.max_capacity);
    for (gi, slot) in initial_values.iter_mut().enumerate() {
        *slot = values[gi * max_width];
    }
    interpolate(&initial_values, initial, dv)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TakeOrPayContractSpec<T: Real = f64> {
    pub decision_times: Vec<f64>,
    pub strike: T,
    pub daily_min_qty: f64,
    pub daily_max_qty: f64,
    pub cumulative_min_qty: f64,
    pub cumulative_max_qty: f64,
    pub shortfall_penalty_rate: T,
    pub daily_discretization_steps: usize,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TakeOrPayValuation<T: Real> {
    pub npv: T,
    pub min_take_swap_npv: T,
    pub swing_optionality_value: T,
}
pub fn price_take_or_pay_contract<T: Real>(
    spec: &TakeOrPayContractSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> TakeOrPayValuation<T> {
    if spec.decision_times.is_empty() || spec.daily_max_qty < spec.daily_min_qty {
        return TakeOrPayValuation {
            npv: T::zero(),
            min_take_swap_npv: T::zero(),
            swing_optionality_value: T::zero(),
        };
    }
    let mut decision_times = spec.decision_times.clone();
    decision_times.sort_by(f64::total_cmp);
    decision_times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    decision_times.retain(|&t| t >= 0.0);
    if decision_times.is_empty() {
        return TakeOrPayValuation {
            npv: T::zero(),
            min_take_swap_npv: T::zero(),
            swing_optionality_value: T::zero(),
        };
    }
    let times = make_times(&decision_times, 1);
    let tree = build_tree(times, kappa, sigma);
    let mut dec_rank = vec![None; tree.times.len()];
    for (r, &t) in decision_times.iter().enumerate() {
        if let Some(m) = tree.times.iter().position(|x| (*x - t).abs() < 1e-10) {
            dec_rank[m] = Some(r);
        }
    }
    let n_dec = decision_times.len();
    let m_steps = tree.times.len();
    let dq_span = (spec.daily_max_qty - spec.daily_min_qty).max(0.0);
    let l_sub = spec.daily_discretization_steps.max(1);
    let dq = if dq_span <= 1e-12 {
        1.0
    } else {
        dq_span / (l_sub as f64)
    };
    let max_width = tree
        .j_bounds
        .iter()
        .map(|bound| (2 * bound + 1) as usize)
        .max()
        .unwrap_or(1);
    let max_units = if dq_span <= 1e-12 { 0 } else { n_dec * l_sub };
    let n_last = m_steps.saturating_sub(1);
    let mut values = vec![T::zero(); (max_units + 1) * max_width];
    let mut next = vec![T::zero(); (max_units + 1) * max_width];
    let mut spots = vec![T::zero(); max_width];
    let mut transitions = vec![(0isize, T::zero(), T::zero(), T::zero(), T::zero()); max_width];

    if dec_rank[n_last].is_some() {
        node_spots_into(&tree, curve, n_last, &mut spots);
    }
    let prev_dec_last = n_dec.saturating_sub(1);
    let max_u_last = if dq_span <= 1e-12 {
        0
    } else {
        prev_dec_last * l_sub
    };
    for u in 0..=max_u_last {
        let q_cum_before = (prev_dec_last as f64) * spec.daily_min_qty + (u as f64) * dq;
        for (idx, &spot) in spots
            .iter()
            .enumerate()
            .take((2 * tree.j_bounds[n_last] + 1) as usize)
        {
            let mut best = T::from_f64(-1e100);
            let max_step = if dq_span <= 1e-12 { 0 } else { l_sub };
            for step_u in 0..=max_step {
                let q_take = spec.daily_min_qty + (step_u as f64) * dq;
                let q_tot = q_cum_before + q_take;
                if q_tot > spec.cumulative_max_qty + 1e-9 {
                    continue;
                }
                let shortfall = (spec.cumulative_min_qty - q_tot).max(0.0);
                let val = (spot - spec.strike) * q_take - spec.shortfall_penalty_rate * shortfall;
                best = best.max_val(val);
            }
            values[u * max_width + idx] = best;
        }
    }

    for m in (0..n_last).rev() {
        let jb = tree.j_bounds[m];
        let jbn = tree.j_bounds[m + 1];
        next.fill(T::zero());
        step_transitions_into(&tree, m, &mut transitions);
        let dt = transitions.first().map(|x| x.4).unwrap_or(T::zero());
        let df = (-rate * dt).exp();
        if let Some(r) = dec_rank[m] {
            node_spots_into(&tree, curve, m, &mut spots);
            let max_u_m = if dq_span <= 1e-12 { 0 } else { r * l_sub };
            for u in 0..=max_u_m {
                let q_cum_before = (r as f64) * spec.daily_min_qty + (u as f64) * dq;
                for j in -jb..=jb {
                    let idx = (j + jb) as usize;
                    let (k, pd, pm, pu, _) = transitions[idx];
                    let mut best = T::from_f64(-1e100);
                    let max_step = if dq_span <= 1e-12 { 0 } else { l_sub };
                    for step_u in 0..=max_step {
                        let q_take = spec.daily_min_qty + (step_u as f64) * dq;
                        if q_cum_before + q_take > spec.cumulative_max_qty + 1e-9 {
                            continue;
                        }
                        let u_next = (u + step_u).min(max_units);
                        let val_n = |node: isize| {
                            values[u_next * max_width + (node + jbn).clamp(0, 2 * jbn) as usize]
                        };
                        let cont = df * (pd * val_n(k - 1) + pm * val_n(k) + pu * val_n(k + 1));
                        let total = (spots[idx] - spec.strike) * q_take + cont;
                        best = best.max_val(total);
                    }
                    next[u * max_width + idx] = best;
                }
            }
        } else {
            for j in -jb..=jb {
                let idx = (j + jb) as usize;
                let (k, pd, pm, pu, _) = transitions[idx];
                let val_n = |node: isize| values[(node + jbn).clamp(0, 2 * jbn) as usize];
                next[idx] = df * (pd * val_n(k - 1) + pm * val_n(k) + pu * val_n(k + 1));
            }
        }
        std::mem::swap(&mut values, &mut next);
    }

    let min_per_step =
        (spec.cumulative_min_qty / (n_dec as f64)).clamp(spec.daily_min_qty, spec.daily_max_qty);
    let mut swap_npv = T::zero();
    for &t in &decision_times {
        let df = (-rate * t).exp();
        let fwd = curve.futures_price(T::from_f64(t));
        swap_npv += df * (fwd - spec.strike) * min_per_step;
    }
    let npv = values[0];
    TakeOrPayValuation {
        npv,
        min_take_swap_npv: swap_npv,
        swing_optionality_value: (npv - swap_npv).max_val(T::zero()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BessSpec<T: Real = f64> {
    pub decision_times: Vec<f64>,
    pub energy_capacity_mwh: f64,
    pub initial_soc_mwh: f64,
    pub max_charge_mw: f64,
    pub max_discharge_mw: f64,
    pub charge_efficiency: T,
    pub discharge_efficiency: T,
    pub cycle_degradation_cost: T,
    pub ancillary_reserve_rate: T,
    pub soc_grid_points: usize,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BessValuation<T: Real> {
    pub total_npv: T,
    pub intrinsic_npv: T,
    pub extrinsic_optionality: T,
}
fn solve_bess_tree<T: Real>(
    spec: &BessSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> T {
    if spec.decision_times.is_empty() || spec.energy_capacity_mwh <= 0.0 {
        return T::zero();
    }
    let times = make_times(&spec.decision_times, 1);
    let tree = build_tree(times, kappa, sigma);
    let mut decision = vec![false; tree.times.len()];
    for &t in &spec.decision_times {
        if let Some(m) = tree.times.iter().position(|x| (*x - t).abs() < 1e-10) {
            decision[m] = true;
        }
    }
    let g = spec.soc_grid_points.max(2);
    let de = spec.energy_capacity_mwh / (g as f64);
    let n = tree.times.len().saturating_sub(1);
    let max_width = tree
        .j_bounds
        .iter()
        .map(|bound| (2 * bound + 1) as usize)
        .max()
        .unwrap_or(1);
    let mut values = vec![T::zero(); (g + 1) * max_width];
    let mut next = vec![T::zero(); (g + 1) * max_width];
    let mut cont_by_j = vec![T::zero(); max_width * (g + 1)];
    let mut spots = vec![T::zero(); max_width];
    let mut transitions = vec![(0isize, T::zero(), T::zero(), T::zero(), T::zero()); max_width];
    let eta_c = spec
        .charge_efficiency
        .max_val(T::from_f64(0.1))
        .min_val(T::one());
    let eta_d = spec
        .discharge_efficiency
        .max_val(T::from_f64(0.1))
        .min_val(T::one());

    if n > 0 && decision[n] {
        let dt_n = (tree.times[n] - tree.times[n - 1]).max(1e-6);
        node_spots_into(&tree, curve, n, &mut spots);
        for gi in 0..=g {
            let soc = (gi as f64) * de;
            let max_dis = soc.min(spec.max_discharge_mw * dt_n);
            for (idx, &spot) in spots
                .iter()
                .enumerate()
                .take((2 * tree.j_bounds[n] + 1) as usize)
            {
                let cash = (eta_d * spot - spec.cycle_degradation_cost) * max_dis;
                values[gi * max_width + idx] = cash.max_val(T::zero());
            }
        }
    }

    for m in (0..n).rev() {
        let jb = tree.j_bounds[m];
        let jbn = tree.j_bounds[m + 1];
        next.fill(T::zero());
        step_transitions_into(&tree, m, &mut transitions);
        let dt = transitions.first().map(|x| x.4).unwrap_or(T::zero());
        let dt_val = dt.val().max(1e-6);
        let df = (-rate * dt).exp();
        for j in -jb..=jb {
            let idx = (j + jb) as usize;
            let (k, pd, pm, pu, _) = transitions[idx];
            for gp in 0..=g {
                let val =
                    |node: isize| values[gp * max_width + (node + jbn).clamp(0, 2 * jbn) as usize];
                cont_by_j[idx * (g + 1) + gp] =
                    df * (pd * val(k - 1) + pm * val(k) + pu * val(k + 1));
            }
        }
        if decision[m] {
            node_spots_into(&tree, curve, m, &mut spots);
        }
        for gi in 0..=g {
            let soc = (gi as f64) * de;
            let headroom = soc.min(spec.energy_capacity_mwh - soc).max(0.0);
            let lo = (soc - spec.max_discharge_mw * dt_val).max(0.0);
            let hi = (soc + spec.max_charge_mw * dt_val).min(spec.energy_capacity_mwh);
            let anc = spec.ancillary_reserve_rate * (headroom * dt_val);
            for j in -jb..=jb {
                let idx = (j + jb) as usize;
                if !decision[m] {
                    next[gi * max_width + idx] = cont_by_j[idx * (g + 1) + gi];
                    continue;
                }
                let cont = &cont_by_j[idx * (g + 1)..(idx + 1) * (g + 1)];
                let charge_unit = spots[idx] / eta_c + spec.cycle_degradation_cost;
                let dis_unit = eta_d * spots[idx] - spec.cycle_degradation_cost;
                let mut best = T::from_f64(-1e100);
                for (gp, continuation) in cont.iter().enumerate() {
                    let soc_next = (gp as f64) * de;
                    if soc_next + 1e-12 < lo || soc_next - 1e-12 > hi {
                        continue;
                    }
                    let d_soc = soc_next - soc;
                    let cash = if d_soc > 0.0 {
                        -charge_unit * d_soc
                    } else if d_soc < 0.0 {
                        dis_unit * (-d_soc)
                    } else {
                        T::zero()
                    };
                    best = best.max_val(cash + anc + *continuation);
                }
                for soc_next in [lo, hi] {
                    let d_soc = soc_next - soc;
                    let cash = if d_soc > 0.0 {
                        -charge_unit * d_soc
                    } else if d_soc < 0.0 {
                        dis_unit * (-d_soc)
                    } else {
                        T::zero()
                    };
                    let cont_value = interpolate(cont, soc_next, de);
                    best = best.max_val(cash + anc + cont_value);
                }
                next[gi * max_width + idx] = best;
            }
        }
        std::mem::swap(&mut values, &mut next);
    }
    let init_soc = spec.initial_soc_mwh.clamp(0.0, spec.energy_capacity_mwh);
    let mut initial_values = vec![T::zero(); g + 1];
    for gi in 0..=g {
        initial_values[gi] = values[gi * max_width];
    }
    interpolate(&initial_values, init_soc, de)
}

pub fn price_bess_arbitrage_dp<T: Real>(
    spec: &BessSpec<T>,
    power_curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> BessValuation<T> {
    let total = solve_bess_tree(spec, power_curve, kappa, sigma, rate);
    let intrinsic = solve_bess_tree(spec, power_curve, kappa, T::from_f64(1e-6), rate);
    BessValuation {
        total_npv: total,
        intrinsic_npv: intrinsic,
        extrinsic_optionality: (total - intrinsic).max_val(T::zero()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BessAnalyticalSdpDegradationStorageSpec<T: Real = f64> {
    pub energy_capacity_mwh: T,
    pub max_power_mw: T,
    pub initial_soc_fraction: T,
    pub min_soc_fraction: T,
    pub max_soc_fraction: T,
    pub charge_efficiency: T,
    pub discharge_efficiency: T,
    pub battery_capex_usd: T,
    pub rated_cycle_life: T,
    pub peak_mean_price_mwh: T,
    pub offpeak_mean_price_mwh: T,
    pub price_volatility_mwh: T,
    pub horizon_days: usize,
    pub discount_rate_annual: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BessAnalyticalSdpDegradationStorageReport<T: Real = f64> {
    pub round_trip_efficiency: T,
    pub marginal_degradation_cost_per_mwh: T,
    pub shadow_water_value_per_mwh: T,
    pub optimal_charge_threshold_price: T,
    pub optimal_discharge_threshold_price: T,
    pub hysteresis_deadband_width: T,
    pub negative_price_charge_probability: T,
    pub expected_daily_net_arbitrage_usd: T,
    pub expected_annual_equivalent_cycles: T,
    pub total_bess_npv_usd: T,
    pub gross_arbitrage_without_degradation_usd: T,
}

pub fn evaluate_bess_analytical_sdp_degradation_storage<T: Real>(
    s: &BessAnalyticalSdpDegradationStorageSpec<T>,
) -> BessAnalyticalSdpDegradationStorageReport<T> {
    let rt = s.charge_efficiency * s.discharge_efficiency;
    let delta_e = (s.max_power_mw * T::from_f64(4.0)).min_val(
        s.energy_capacity_mwh * (s.max_soc_fraction - s.min_soc_fraction).max_val(T::zero()),
    );
    let deg = s.battery_capex_usd
        / (T::from_f64(2.0)
            * s.rated_cycle_life.max_val(T::from_f64(1e-8))
            * delta_e.max_val(T::from_f64(1e-8)));
    let eta_c_safe = s.charge_efficiency.max_val(T::from_f64(1e-8));
    let midpoint = (s.min_soc_fraction + s.max_soc_fraction) * T::from_f64(0.5);
    let water = (s.discharge_efficiency * s.peak_mean_price_mwh
        + s.offpeak_mean_price_mwh / eta_c_safe)
        * T::from_f64(0.5)
        * (T::one() - T::from_f64(0.1) * (s.initial_soc_fraction - midpoint));
    let charge = s.charge_efficiency * water - deg;
    let discharge = (water + deg) / s.discharge_efficiency.max_val(T::from_f64(1e-8));
    let deadband = (discharge - charge).max_val(T::from_f64(1e-8));
    let neg_prob =
        (-s.offpeak_mean_price_mwh / s.price_volatility_mwh.max_val(T::from_f64(1e-8))).norm_cdf();
    let v_init = (s.initial_soc_fraction - s.min_soc_fraction).max_val(T::zero())
        * s.energy_capacity_mwh
        * s.discharge_efficiency
        * water;
    let daily = delta_e
        * (s.discharge_efficiency * s.peak_mean_price_mwh - s.offpeak_mean_price_mwh / eta_c_safe
            + T::from_f64(0.4) * s.price_volatility_mwh);
    let daily_deg = T::from_f64(2.0) * delta_e * deg;
    let annuity = crate::schwartz_smith::annuity(s.discount_rate_annual / 365.0, s.horizon_days);
    let gross = v_init + annuity * daily;
    let npv = gross - annuity * daily_deg;
    BessAnalyticalSdpDegradationStorageReport {
        round_trip_efficiency: rt,
        marginal_degradation_cost_per_mwh: deg,
        shadow_water_value_per_mwh: water,
        optimal_charge_threshold_price: charge,
        optimal_discharge_threshold_price: discharge,
        hysteresis_deadband_width: deadband,
        negative_price_charge_probability: neg_prob,
        expected_daily_net_arbitrage_usd: daily,
        expected_annual_equivalent_cycles: T::from_f64(365.0)
            * (delta_e / s.energy_capacity_mwh.max_val(T::from_f64(1e-8))),
        total_bess_npv_usd: npv,
        gross_arbitrage_without_degradation_usd: gross,
    }
}
// Geman (2005) & Working (1949) / Brennan (1958) Theory of Storage
// Inventory-Scarcity Convenience Yield Curve & Stock-Out Volatility Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanWorkingInventoryConvenienceSpec<T: Real = f64> {
    pub spot_commodity_price_s0: T,
    pub normalized_inventory_i_over_icrit: T,
    pub stockout_convenience_yield_y0: T,
    pub abundance_convenience_floor_yinf: T,
    pub working_curve_steepness_kappa: T,
    pub physical_storage_cost_rate_c: T,
    pub risk_free_rate_r: T,
    pub baseline_spot_vol_sigma0: T,
    pub scarcity_vol_amplification_eta: T,
    pub futures_maturity_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanWorkingInventoryConvenienceReport<T: Real = f64> {
    pub marginal_convenience_yield_y: T,
    pub net_cost_of_carry_rate: T,
    pub storage_equilibrium_futures_price: T,
    pub backwardation_yield_spread: T,
    pub critical_switch_inventory_ratio: T,
    pub inventory_conditioned_spot_volatility: T,
}

pub fn evaluate_geman_working_curve_inventory_convenience_yield<T: Real>(
    spec: &GemanWorkingInventoryConvenienceSpec<T>,
) -> GemanWorkingInventoryConvenienceReport<T> {
    let s0 = spec.spot_commodity_price_s0.max_val(T::from_f64(1e-4));
    let inv = spec
        .normalized_inventory_i_over_icrit
        .max_val(T::from_f64(0.05));
    let kap = spec.working_curve_steepness_kappa.max_val(T::from_f64(0.1));
    let t = spec.futures_maturity_t.max_val(T::from_f64(0.05));

    // Working (1949) / Geman (2005, Ch. 3) convex convenience yield curve:
    // y(I) = y_inf + (y_0 - y_inf) * exp(-kappa * (I / I_crit))
    let scarcity_factor = (-kap * inv).exp();
    let y_conv = spec.abundance_convenience_floor_yinf
        + (spec.stockout_convenience_yield_y0 - spec.abundance_convenience_floor_yinf)
            * scarcity_factor;

    let gross_carry = spec.risk_free_rate_r + spec.physical_storage_cost_rate_c;
    let net_carry = gross_carry - y_conv;
    let fut_price = s0 * (net_carry * t).exp();
    let back_spread = y_conv - gross_carry;

    // Critical inventory ratio I^* / I_crit where y(I^*) = r + c (contango/backwardation boundary):
    let num = (gross_carry - spec.abundance_convenience_floor_yinf).max_val(T::from_f64(1e-4));
    let den = (spec.stockout_convenience_yield_y0 - spec.abundance_convenience_floor_yinf)
        .max_val(num + T::from_f64(1e-4));
    let i_star = -(num / den).ln() / kap;

    // Samuelson / Geman inventory-dependent spot volatility amplification under low stocks:
    let spot_vol = spec.baseline_spot_vol_sigma0
        * (T::one() + spec.scarcity_vol_amplification_eta * scarcity_factor);

    GemanWorkingInventoryConvenienceReport {
        marginal_convenience_yield_y: y_conv,
        net_cost_of_carry_rate: net_carry,
        storage_equilibrium_futures_price: fut_price,
        backwardation_yield_spread: back_spread,
        critical_switch_inventory_ratio: i_star,
        inventory_conditioned_spot_volatility: spot_vol,
    }
}
// Eydeland & Wolyniec (2003) & Keppo (2004) Multi-Period Natural Gas Swing / Take-or-Pay
// Volume Flexibility & Make-Up Bank Bellman Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandGasSwingTakeOrPaySpec<T: Real = f64> {
    pub forward_gas_prices_f: [T; 3],
    pub contract_strike_price_k: T,
    pub min_period_volume_qmin: T,
    pub max_period_volume_qmax: T,
    pub min_cumulative_acq_qmin_tot: T,
    pub max_cumulative_acq_qmax_tot: T,
    pub shortfall_makeup_penalty_per_unit: T,
    pub spot_gas_volatility_sigma: T,
    pub risk_free_rate_r: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandGasSwingTakeOrPayReport<T: Real = f64> {
    pub flat_baseload_intrinsic_value: T,
    pub unconstrained_bang_bang_value: T,
    pub total_swing_contract_value: T,
    pub extrinsic_swing_flexibility_value: T,
    pub expected_optimal_cumulative_volume: T,
    pub acq_constraint_shadow_cost: T,
}

fn evaluate_eydeland_gas_swing_take_or_pay_smooth_pos<T: Real>(x: T) -> T {
    let eps = T::from_f64(0.02);
    T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
}

fn evaluate_eydeland_gas_swing_take_or_pay_soft_max2<T: Real>(a: T, b: T) -> T {
    let eps = T::from_f64(0.02);
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + eps * eps).sqrt())
}

pub fn evaluate_eydeland_gas_swing_take_or_pay<T: Real>(
    spec: &EydelandGasSwingTakeOrPaySpec<T>,
) -> EydelandGasSwingTakeOrPayReport<T> {
    let k = spec.contract_strike_price_k;
    let qmin = spec.min_period_volume_qmin.max_val(T::zero());
    let qmax = spec.max_period_volume_qmax.max_val(qmin + T::from_f64(0.1));
    let qmid = T::from_f64(0.5) * (qmin + qmax);
    let sig = spec.spot_gas_volatility_sigma.max_val(T::from_f64(0.05));
    let r = spec.risk_free_rate_r;
    let pen = spec.shortfall_makeup_penalty_per_unit.max_val(T::zero());

    let dt = T::from_f64(0.25);
    let mut flat_val = T::zero();
    let mut bang_val = T::zero();
    let mut opt_vol_acc = T::zero();
    let mut df_term = T::one();

    for (i, &f_raw) in spec.forward_gas_prices_f.iter().enumerate() {
        let tk = dt * T::from_f64((i + 1) as f64);
        let df = (-r * tk).exp();
        df_term = df;
        let fi = f_raw.max_val(T::from_f64(0.1));
        let sig_sqrt_tk = sig * tk.sqrt();
        let drift_tk = -T::from_f64(0.5) * sig * sig * tk;
        let u_mult = (sig_sqrt_tk + drift_tk).exp();
        let d_mult = (-sig_sqrt_tk + drift_tk).exp();
        let s_up = fi * u_mult;
        let s_dn = fi * d_mult;

        flat_val += df * qmid * (fi - k);

        // Bang-bang payoff in Up and Down states:
        let pay_up =
            evaluate_eydeland_gas_swing_take_or_pay_soft_max2(qmax * (s_up - k), qmin * (s_up - k));
        let pay_dn =
            evaluate_eydeland_gas_swing_take_or_pay_soft_max2(qmax * (s_dn - k), qmin * (s_dn - k));
        bang_val += df * T::from_f64(0.5) * (pay_up + pay_dn);

        // Smooth probability of taking qmax vs qmin:
        let w_up = T::one() / (T::one() + (-(s_up - k) * T::from_f64(5.0)).exp());
        let w_dn = T::one() / (T::one() + (-(s_dn - k) * T::from_f64(5.0)).exp());
        let w_avg = T::from_f64(0.5) * (w_up + w_dn);
        let eq_i = w_avg * qmax + (T::one() - w_avg) * qmin;
        opt_vol_acc += eq_i;
    }

    let shortfall = evaluate_eydeland_gas_swing_take_or_pay_smooth_pos(
        spec.min_cumulative_acq_qmin_tot - opt_vol_acc,
    );
    let overrun = evaluate_eydeland_gas_swing_take_or_pay_smooth_pos(
        opt_vol_acc - spec.max_cumulative_acq_qmax_tot,
    );
    let shadow_cost = df_term * pen * (shortfall + overrun);

    let swing_val = bang_val - shadow_cost;
    let extr_val = swing_val - flat_val;

    EydelandGasSwingTakeOrPayReport {
        flat_baseload_intrinsic_value: flat_val,
        unconstrained_bang_bang_value: bang_val,
        total_swing_contract_value: swing_val,
        extrinsic_swing_flexibility_value: extr_val,
        expected_optimal_cumulative_volume: opt_vol_acc,
        acq_constraint_shadow_cost: shadow_cost,
    }
}
