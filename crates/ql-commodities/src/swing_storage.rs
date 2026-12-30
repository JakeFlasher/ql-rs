use crate::CommodityFuturesCurve;
use ql_ad::Real;
use ql_math::sample_moments::{AntitheticMean, SampleError};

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
// Keep the raw path-order mean and count the final singleton once.
// For 2k+1 paths the variance numerator is (4k+1)Var(pair) + E[half_diff²].
// At zero sample dispersion choose zero risk for the nondifferentiable norm.
pub(super) fn antithetic_mean_and_se<T: Real>(vals: &[T]) -> Result<(T, T), SampleError> {
    if vals.len() < 2 {
        return Err(SampleError::TooFew);
    }
    let n = vals.len();
    let bound = vals.iter().map(|v| v.val().abs()).fold(0., f64::max);
    let scale = if bound > 0. && !(1e-80..=1e80).contains(&bound) {
        f64::from_bits(bound.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
    } else {
        1.
    };
    let scaled = |x: T| if scale == 1. { x } else { x / scale };
    let mut total = AntitheticMean::new(false);
    for &v in vals {
        total.push(v);
    }
    let mean = total.finish_with_reciprocal()?;
    let (draws, tail) = vals.as_chunks::<2>();
    let pair = |p: &[T; 2]| (scaled(p[0]) + scaled(p[1])) * 0.5;
    let k = draws.len();
    let first = pair(&draws[0]);
    let pairs = || draws.iter().map(pair);
    let diff2 = || {
        draws.iter().fold(T::zero(), |s, p| {
            let d = (scaled(p[0]) - scaled(p[1])) * 0.5;
            s + d * d
        })
    };
    let var = if k == 1 {
        if tail.is_empty() {
            T::zero()
        } else {
            // With a single pair use the independent singleton contrast
            // and the same conservative floor as AntitheticStats.
            let d = first - scaled(tail[0]);
            let (a, b) = (d * d, diff2());
            (a * 2.5 - b * 1.5).max_val((a + b) * 0.5) / 9.
        }
    } else {
        let k = k as f64;
        let center = first + pairs().fold(T::zero(), |s, v| s + (v - first)) / k;
        let ss = pairs().fold(T::zero(), |s, v| {
            let d = v - center;
            s + d * d
        });
        if tail.is_empty() {
            ss / (k * (k - 1.))
        } else {
            (ss * ((4. * k + 1.) / (k - 1.)) + diff2() / k) / (n as f64).powi(2)
        }
    };
    let se = if var.val() > 0. {
        var.sqrt() * scale
    } else {
        T::zero()
    };
    Ok((mean, se))
}

/// A concave piecewise-linear continuation value, represented by the value
/// at empty and successive (marginal price, volume) pairs. With constant
/// rate limits the Bellman step merges the two trading slopes into this list.
pub(super) struct InventoryValue<T: Real> {
    empty: T,
    segments: Vec<(T, T)>,
}

impl<T: Real> InventoryValue<T> {
    pub(super) fn new(cap: T, salvage: T) -> Self {
        Self {
            empty: T::zero(),
            segments: vec![(salvage, cap)],
        }
    }

    pub(super) fn exercise(
        &mut self,
        cap: T,
        (inject, withdraw): (T, T),
        (buy, sell): (T, T),
        hold_on_tie: bool,
    ) {
        // At equal prices place the injection allowance first. Filling the
        // empty store must never fund a simultaneous withdrawal, even for AD.
        for (price, volume, after) in [(sell, withdraw, hold_on_tie), (buy, inject, false)] {
            if volume.val() > 0. {
                let at = self.segments.partition_point(|(p, _)| {
                    p.val() > price.val() || (after && p.val() == price.val())
                });
                self.segments.insert(at, (price, volume));
            }
        }
        let mut fill = inject;
        let mut room = cap;
        self.segments.retain_mut(|(price, volume)| {
            let bought = fill.min_val(*volume);
            self.empty += (*price - buy) * bought;
            fill -= bought;
            *volume = (*volume - bought).min_val(room);
            if volume.val() <= 0. {
                return false;
            }
            room -= *volume;
            true
        });
    }

    fn reserve(&mut self, cap: T, amount: T) {
        // Reserve headroom min(I, cap-I) changes slope at half capacity.
        let mut remaining = cap * 0.5;
        let mut split = None;
        for (i, (price, volume)) in self.segments.iter_mut().enumerate() {
            if remaining.val() <= 0. {
                *price -= amount;
            } else {
                if remaining.val() < volume.val() {
                    split = Some((i + 1, (*price - amount, *volume - remaining)));
                    *volume = remaining;
                }
                *price += amount;
                remaining -= *volume;
            }
        }
        if let Some((i, part)) = split {
            self.segments.insert(i, part);
        }
    }

    pub(super) fn discount(&mut self, df: T) {
        self.empty *= df;
        for (price, _) in &mut self.segments {
            *price *= df;
        }
    }

    fn stock_value(&self, mut stock: T) -> T {
        let mut held = T::zero();
        for &(price, volume) in &self.segments {
            let used = stock.min_val(volume);
            held += price * used;
            stock -= used;
        }
        held
    }

    pub(super) fn value(&self, stock: T) -> T {
        self.empty + self.stock_value(stock)
    }
}

/// Rolling intrinsic approximation using five common Gaussian shocks.
/// Deltas are the per-date regression hedge ratios.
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
    let cap = s.max_capacity.max_val(T::zero());
    let initial = s.initial_inventory.max_val(T::zero()).min_val(cap);
    let inject = s.max_injection_step.max_val(T::zero()).min_val(cap);
    let withdraw = s.max_withdrawal_step.max_val(T::zero()).min_val(cap);
    let buy_rate = T::one() + s.injection_loss_fraction;
    let sell_rate = T::one() - s.injection_loss_fraction;
    let w_gh5 = W_GH5.map(T::from_f64);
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
    let run_dp = |spots: &[T]| {
        let mut path = vec![T::zero(); n];
        if spots
            .iter()
            .all(|p| p.val() * s.injection_loss_fraction.val() >= 0.)
        {
            let mut curve = InventoryValue::new(cap, T::zero());
            for i in (0..n).rev() {
                curve.exercise(
                    cap,
                    (inject, withdraw),
                    (spots[i] * buy_rate, spots[i] * sell_rate),
                    false,
                );
                let held = curve.stock_value(initial);
                curve.discount(dfs[i]);
                path[i] = curve.empty + held * dfs[i];
            }
            return path;
        }

        // Negative prices with physical losses can reverse the bid and ask.
        // Use the inventory grid to exclude simultaneous injection and withdrawal.
        let dv = cap / 10.;
        let grid: [T; 11] = std::array::from_fn(|i| dv * i as f64);
        let mut next = [T::zero(); 11];
        let mut held = T::zero();
        for i in (0..n).rev() {
            let buy = spots[i] * buy_rate;
            let sell = spots[i] * sell_rate;
            let best = |inv: T| {
                let lo = (inv - withdraw).max_val(T::zero());
                let hi = (inv + inject).min_val(cap);
                storage_value(&next, &grid, inv, (lo, hi), (buy, sell), T::zero())
            };
            // Include holding the actual initial inventory between dates,
            // even if it is not a node of the continuation grid.
            held = dfs[i] * held.max_val(best(initial));
            path[i] = held;
            next = std::array::from_fn(|g| dfs[i] * best(dv * g as f64));
        }
        path
    };
    let static_value = run_dp(&s.forward_curve)
        .first()
        .copied()
        .unwrap_or(T::zero());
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
        let path = run_dp(&spots);
        for i in 0..n {
            value_nodes[i][q] = path[i];
        }
    }
    let mean =
        |row: &[T; 5]| row[2] + (0..5).fold(T::zero(), |a, q| a + w_gh5[q] * (row[q] - row[2]));
    let stochastic_total = value_nodes.first().map_or(T::zero(), mean);
    let mut deltas = vec![T::zero(); n];
    let mut unhedged = T::zero();
    let mut hedged = T::zero();
    for i in 0..n {
        let mean_v = mean(&value_nodes[i]);
        let mean_s = mean(&spot_nodes[i]);
        let cov = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (value_nodes[i][q] - mean_v) * (spot_nodes[i][q] - mean_s)
        });
        let var_s = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (spot_nodes[i][q] - mean_s) * (spot_nodes[i][q] - mean_s)
        });
        if var_s.val() > 0. {
            deltas[i] = cov / var_s;
        }
        let var_v = (0..5).fold(T::zero(), |a, q| {
            a + w_gh5[q] * (value_nodes[i][q] - mean_v) * (value_nodes[i][q] - mean_v)
        });
        let var_h = (0..5).fold(T::zero(), |a, q| {
            let r = (value_nodes[i][q] - mean_v) - deltas[i] * (spot_nodes[i][q] - mean_s);
            a + w_gh5[q] * r * r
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
        hedge_variance_reduction_ratio: if unhedged.val() > 0. {
            T::one() - hedged / unhedged
        } else {
            T::one()
        },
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

struct OuTree<T: Real> {
    times: Vec<f64>,
    dx: T,
    inv_mean: Vec<T>,
    kappa: T,
    sigma: T,
    j_max: isize,
    state_exp: Vec<T>,
}

fn ou_var<T: Real>(kappa: T, sigma: T, dt: f64) -> T {
    sigma * sigma * (ql_math::ou_moments::decay_ratio(kappa * dt * 2.0) * dt)
}

// Assign exercise ranks as nodes are created. A later tolerance search can
// merge distinct decisions or select a nearby intermediate tree step.
fn decision_grid(raw: &[f64], steps_per_interval: usize) -> Option<(Vec<f64>, Vec<Option<usize>>)> {
    let mut sorted: Vec<_> = raw
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.)
        .collect();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    let mut times = vec![0.0];
    let mut ranks = vec![None];
    let mut prev = 0.0;
    let n = steps_per_interval.max(1);
    let intervals = sorted.len() - usize::from(sorted.first() == Some(&0.));
    let extra = intervals.checked_mul(n)?;
    times.try_reserve_exact(extra).ok()?;
    ranks.try_reserve_exact(extra).ok()?;
    for (rank, end) in sorted.into_iter().enumerate() {
        if end == 0. {
            ranks[0] = Some(rank);
            continue;
        }
        for i in 1..n {
            let t = prev + (end - prev) * i as f64 / n as f64;
            if t > *times.last().unwrap() && t < end {
                times.push(t);
                ranks.push(None);
            }
        }
        times.push(end);
        ranks.push(Some(rank));
        prev = end;
    }
    Some((times, ranks))
}

type Transition<T> = (usize, [T; 3]);

fn continuation<T: Real>((first, [down, mid, up]): Transition<T>, values: &[T]) -> T {
    down * values[first] + mid * values[first + 1] + up * values[first + 2]
}

impl<T: Real> OuTree<T> {
    fn new(times: Vec<f64>, ranks: &[Option<usize>], kappa: T, sigma: T) -> Self {
        let max_dt = times
            .windows(2)
            .map(|w| (w[1] - w[0]).max(0.0))
            .fold(0.0, f64::max)
            .max(1e-12);
        let dx = (ou_var(kappa, sigma, max_dt) * 3.0)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let n = (times.len() - 1) as isize;
        let j_max = if kappa.val() * max_dt > 1e-4 {
            // Even when kappa * max_dt overflows, the stencil needs both neighbours.
            n.min((0.184 / (kappa.val() * max_dt)).ceil().max(1.) as isize)
        } else {
            n
        };
        let mut tree = Self {
            dx,
            kappa,
            sigma,
            j_max,
            state_exp: (-j_max..=j_max).map(|j| (dx * j as f64).exp()).collect(),
            inv_mean: vec![T::one(); times.len()],
            times,
        };
        // Only the normalizer at each decision is needed on rollback.
        let mut current = vec![T::one()];
        let mut next = Vec::new();
        for m in 0..tree.times.len() - 1 {
            next.clear();
            next.resize(tree.width(m + 1), T::zero());
            let transition = tree.step(m);
            for (i, &q) in current.iter().enumerate() {
                if q.val() == 0. && !q.has_nonzero_derivative_lanes() {
                    continue;
                }
                let (start, weights) = transition(i);
                for (slot, p) in next[start..start + 3].iter_mut().zip(weights) {
                    *slot += q * p;
                }
            }
            if ranks[m + 1].is_some() {
                let mean = next
                    .iter()
                    .zip(tree.states(m + 1))
                    .fold(T::zero(), |a, (&p, &x)| a + p * x);
                tree.inv_mean[m + 1] = T::one() / mean;
            }
            std::mem::swap(&mut current, &mut next);
        }
        tree
    }

    fn bound(&self, m: usize) -> isize {
        self.j_max.min(m as isize)
    }

    fn width(&self, m: usize) -> usize {
        (2 * self.bound(m) + 1) as usize
    }

    fn states(&self, m: usize) -> &[T] {
        let start = (self.j_max - self.bound(m)) as usize;
        &self.state_exp[start..start + self.width(m)]
    }

    fn step(&self, m: usize) -> impl Fn(usize) -> Transition<T> + use<T> {
        let dx = self.dx;
        let bound = self.bound(m);
        let dt = self.times[m + 1] - self.times[m];
        let step = ql_math::ou_moments::trinomial_step(
            dx,
            (-self.kappa * dt).exp(),
            ou_var(self.kappa, self.sigma, dt),
            self.bound(m + 1),
        );
        move |i| step(dx * (i as isize - bound) as f64)
    }

    fn transitions(&self, m: usize, out: &mut [Transition<T>]) -> f64 {
        let step = self.step(m);
        for (i, slot) in out[..self.width(m)].iter_mut().enumerate() {
            *slot = step(i);
        }
        self.times[m + 1] - self.times[m]
    }

    fn spots(&self, curve: &CommodityFuturesCurve<T>, m: usize, out: &mut [T]) {
        let fwd = curve.futures_price(T::from_f64(self.times[m]));
        for (slot, &x) in out.iter_mut().zip(self.states(m)) {
            *slot = fwd * x * self.inv_mean[m];
        }
    }

    fn value_layers(&self, max_units: usize) -> Option<[Vec<T>; 2]> {
        let size = max_units
            .checked_add(1)?
            .checked_mul(self.state_exp.len())?;
        let layer = || {
            let mut values = Vec::new();
            values.try_reserve_exact(size).ok()?;
            values.resize(size, T::zero());
            Some(values)
        };
        Some([layer()?, layer()?])
    }
}

/// The exercise bounds apply to distinct non-negative dates. Returns NaN
/// when the minimum exceeds either the maximum or the available decisions.
pub fn price_swing_option<T: Real>(
    spec: &SwingOptionSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
    steps_per_interval: usize,
) -> T {
    let Some((times, ex_rank)) = decision_grid(&spec.exercise_times, steps_per_interval) else {
        return T::from_f64(f64::NAN);
    };
    let count = ex_rank.iter().flatten().count();
    let umax = spec.max_exercises.min(count);
    if spec.min_exercises > umax {
        return T::from_f64(f64::NAN);
    }
    if umax == 0 {
        return T::zero();
    }
    let tree = OuTree::new(times, &ex_rank, kappa, sigma);
    let width = tree.state_exp.len();
    let Some([mut values, mut next]) = tree.value_layers(umax) else {
        return T::from_f64(f64::NAN);
    };
    let mut transitions = vec![(0, [T::zero(); 3]); width];
    let mut spots = vec![T::zero(); width];
    for (m, &rank) in ex_rank.iter().enumerate().rev() {
        let nodes = tree.width(m);
        if m + 1 < tree.times.len() {
            let dt = tree.transitions(m, &mut transitions);
            let df = (-rate * dt).exp();
            for u in 0..umax {
                let base = u * width;
                for i in 0..nodes {
                    next[base + i] = df * continuation(transitions[i], &values[base..]);
                }
            }
        }
        if let Some(rank) = rank {
            tree.spots(curve, m, &mut spots);
            let remaining = count - rank;
            for (i, &spot) in spots[..nodes].iter().enumerate() {
                let cash = spec.unit_volume
                    * if spec.is_call {
                        spot - spec.strike
                    } else {
                        spec.strike - spot
                    };
                // Ascending usage keeps the continuation after taking untouched.
                for u in 0..umax {
                    let k = u * width + i;
                    let take = cash + next[k + width];
                    next[k] = if u + remaining <= spec.min_exercises {
                        take
                    } else {
                        next[k].max_val(take)
                    };
                }
            }
        }
        std::mem::swap(&mut values, &mut next);
    }
    values[0]
}

pub(super) fn interp_linear<Q: Real, T: Real + std::ops::Mul<Q, Output = T>>(
    grid: &[Q],
    values: &[T],
    x: Q,
) -> T {
    let n = grid.len();
    if n == 1 || x.val() <= grid[0].val() {
        return values[0];
    }
    if x.val() >= grid[n - 1].val() {
        return values[n - 1];
    }
    let i = grid
        .partition_point(|v| v.val() <= x.val())
        .saturating_sub(1)
        .min(n - 2);
    let w = (x - grid[i]) / (grid[i + 1] - grid[i]);
    values[i] * (Q::one() - w) + values[i + 1] * w
}

/// A continuation kink at x can move to x−in or x+out at the preceding
/// decision. Track these reachable states without letting incommensurate
/// rates grow the inventory dimension exponentially.
pub(super) fn include_rate_knots(
    anchors: &mut Vec<f64>,
    capacity: f64,
    rates: impl Iterator<Item = (f64, f64)>,
    budget: usize,
) {
    let mut knots = vec![0., capacity];
    knots.extend(anchors.iter().copied().filter(|&x| x > 0. && x < capacity));
    knots.sort_unstable_by(f64::total_cmp);
    knots.dedup();
    let mut previous = Vec::new();
    let start = anchors.len();
    for (inject, withdraw) in rates {
        if anchors.len() - start >= budget {
            break;
        }
        previous.clone_from(&knots);
        for &x in &previous {
            for y in [x - inject, x + withdraw] {
                if !(0. < y && y < capacity) {
                    continue;
                }
                let at = knots.partition_point(|&z| z < y);
                if (y - knots[at - 1]).min(knots[at] - y) <= 8. * f64::EPSILON * capacity {
                    continue;
                }
                knots.insert(at, y);
                anchors.push(y);
                if anchors.len() - start >= budget {
                    return;
                }
            }
        }
    }
}

/// Preserve the actual opening inventory and contractual payoff kinks.
/// Reserve room for these states when the solver is at its work limit.
pub(super) fn inventory_grid(
    capacity: f64,
    points: usize,
    anchors: &[f64],
    limit: usize,
) -> Option<Vec<f64>> {
    let n = points.min(limit.checked_sub(anchors.len())?);
    let step = capacity / (n.checked_sub(1)? as f64);
    if !step.is_finite() || step <= 0. {
        return None;
    }
    let mut grid = Vec::new();
    grid.try_reserve_exact(n.checked_add(anchors.len())?).ok()?;
    grid.extend((0..n - 1).map(|i| i as f64 * step));
    grid.push(capacity);
    for &x in anchors {
        if 0. < x && x < capacity {
            let at = grid.partition_point(|&v| v < x);
            if grid[at] != x {
                grid.insert(at, x);
            }
        }
    }
    grid.windows(2).all(|p| p[0] < p[1]).then_some(grid)
}

pub(super) fn storage_cashflow<Q: Real, T: Real + std::ops::Mul<Q, Output = T>>(
    buy: T,
    sell: T,
    shift: Q,
) -> T {
    if shift.val() > 0. {
        -buy * shift
    } else if shift.val() < 0. {
        sell * (-shift)
    } else {
        T::zero()
    }
}

// Cash and interpolated continuation are affine between the current inventory,
// grid nodes and rate limits. Quantities can be fixed or active AD inputs.
pub(super) fn storage_value<Q: Real, T: Real + std::ops::Mul<Q, Output = T>>(
    continuation: &[T],
    grid: &[Q],
    inv: Q,
    (lo, hi): (Q, Q),
    (buy, sell): (T, T),
    reserve: T,
) -> T {
    let value_at =
        |target: Q, future: T| storage_cashflow(buy, sell, target - inv) + reserve + future;
    let mut best = T::from_f64(f64::NEG_INFINITY);
    let start = grid.partition_point(|v| v.val() < lo.val());
    for i in start..grid.len() {
        if grid[i].val() > hi.val() {
            break;
        }
        best = best.max_val(value_at(grid[i], continuation[i]));
    }
    for target in [lo, hi, inv] {
        best = best.max_val(value_at(target, interp_linear(grid, continuation, target)));
    }
    best
}

// Gas and battery storage share the same inventory constraint. The contract
// supplies the buy and sell cash per unit moved and the reserve payment.
struct StorageGrid<'a, T> {
    times: &'a [f64],
    capacity: f64,
    initial: f64,
    max_in: f64,
    max_out: f64,
    points: usize,
    reserve_rate: T,
}

impl<T: Real> StorageGrid<'_, T> {
    fn price(
        &self,
        curve: &CommodityFuturesCurve<T>,
        kappa: T,
        sigma: T,
        rate: T,
        unit_prices: impl Fn(T) -> (T, T),
    ) -> T {
        if self.times.is_empty() || self.capacity <= 0. {
            return T::zero();
        }
        let Some((times, decision)) = decision_grid(self.times, 1) else {
            return T::from_f64(f64::NAN);
        };
        let n = times.len() - 1;
        if n == 0 {
            return T::zero();
        }
        let elapsed = |i: usize| {
            if i == 0 {
                times[1]
            } else {
                times[i] - times[i - 1]
            }
        };
        let limits = |dt: f64| {
            (
                (self.max_in * dt).min(self.capacity),
                (self.max_out * dt).min(self.capacity),
            )
        };
        if sigma.val() == 0.
            && !sigma.has_nonzero_derivative_lanes()
            && self.reserve_rate.val() >= 0.
            && self.max_in >= 0.
            && self.max_out >= 0.
        {
            let cap = T::from_f64(self.capacity);
            let mut value = InventoryValue::new(cap, T::zero());
            let mut concave = true;
            for m in (0..=n).rev() {
                if decision[m].is_none() {
                    continue;
                }
                let prices = unit_prices(curve.futures_price(T::from_f64(times[m])));
                if prices.0.val() < prices.1.val() {
                    concave = false;
                    break;
                }
                let (buy_limit, sell_limit) = limits(elapsed(m));
                value.exercise(
                    cap,
                    (T::from_f64(buy_limit), T::from_f64(sell_limit)),
                    prices,
                    m == n,
                );
                if m < n
                    && (self.reserve_rate.val() != 0.
                        || self.reserve_rate.has_nonzero_derivative_lanes())
                {
                    value.reserve(cap, self.reserve_rate * (times[m + 1] - times[m]));
                }
                if m > 0 {
                    value.discount((-rate * elapsed(m)).exp());
                }
            }
            if concave {
                return value.value(T::from_f64(self.initial.clamp(0., self.capacity)));
            }
        }
        let tree = OuTree::new(times, &decision, kappa, sigma);
        let width = tree.state_exp.len();
        let last_dt = tree.times[n] - tree.times[n - 1];
        let Some(points) = self.points.max(2).checked_add(1) else {
            return T::from_f64(f64::NAN);
        };
        let mut anchors = vec![self.max_out * last_dt];
        if self.reserve_rate.val() != 0. || self.reserve_rate.has_nonzero_derivative_lanes() {
            anchors.push(self.capacity * 0.5);
        }
        include_rate_knots(
            &mut anchors,
            self.capacity,
            (1..n)
                .rev()
                .map(|m| limits(tree.times[m] - tree.times[m - 1])),
            points.saturating_mul(4),
        );
        anchors.push(self.initial);
        let Some(grid) = inventory_grid(self.capacity, points, &anchors, usize::MAX) else {
            return T::from_f64(f64::NAN);
        };
        let g = grid.len() - 1;
        let Some([mut values, mut next]) = tree.value_layers(g) else {
            return T::from_f64(f64::NAN);
        };
        let mut continuation = vec![T::zero(); g + 1];
        let mut spots = vec![T::zero(); width];
        let mut transitions = vec![(0, [T::zero(); 3]); width];

        // At the last decision only a withdrawal can monetize inventory.
        tree.spots(curve, n, &mut spots);
        for (&spot, row) in spots.iter().zip(values.chunks_exact_mut(g + 1)) {
            let (_, sell) = unit_prices(spot);
            for (i, value) in row.iter_mut().enumerate() {
                let quantity = grid[i].min(self.max_out * last_dt);
                *value = T::zero().max_val(sell * quantity);
            }
        }
        for m in (0..n).rev() {
            let dt = tree.transitions(m, &mut transitions);
            // Each positive settlement consumes the elapsed interval. An
            // explicit opening decision keeps its first-interval allowance.
            let elapsed = if m == 0 {
                dt
            } else {
                tree.times[m] - tree.times[m - 1]
            };
            let df = (-rate * dt).exp();
            if decision[m].is_some() {
                tree.spots(curve, m, &mut spots);
            }
            for j in 0..tree.width(m) {
                let (first, [pd, pm, pu]) = transitions[j];
                let mid = (first + 1) * (g + 1);
                for (i, out) in continuation.iter_mut().enumerate() {
                    let center = mid + i;
                    *out = df
                        * (pd * values[center - (g + 1)]
                            + pm * values[center]
                            + pu * values[center + g + 1]);
                }
                let row = &mut next[j * (g + 1)..(j + 1) * (g + 1)];
                if decision[m].is_none() {
                    row.copy_from_slice(&continuation);
                    continue;
                }
                let (buy, sell) = unit_prices(spots[j]);
                for (i, out) in row.iter_mut().enumerate() {
                    let inv = grid[i];
                    let lo = (inv - self.max_out * elapsed).max(0.);
                    let hi = (inv + self.max_in * elapsed).min(self.capacity);
                    let headroom = inv.min(self.capacity - inv).max(0.);
                    let reserve = self.reserve_rate * (headroom * dt);
                    *out = storage_value(&continuation, &grid, inv, (lo, hi), (buy, sell), reserve);
                }
            }
            std::mem::swap(&mut values, &mut next);
        }
        interp_linear(&grid, &values[..=g], self.initial.clamp(0., self.capacity))
    }
}

pub fn price_gas_storage<T: Real>(
    spec: &GasStorageSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> T {
    let grid = StorageGrid {
        times: &spec.decision_times,
        capacity: spec.max_capacity,
        initial: spec.initial_inventory,
        max_in: spec.max_injection_rate,
        max_out: spec.max_withdrawal_rate,
        points: spec.inventory_grid_points,
        reserve_rate: T::zero(),
    };
    grid.price(curve, kappa, sigma, rate, |spot| {
        (
            (T::one() + spec.injection_loss) * spot + spec.injection_cost,
            (T::one() - spec.withdrawal_loss) * spot - spec.withdrawal_cost,
        )
    })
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

/// Daily minima are mandatory. The cumulative minimum incurs a shortfall
/// penalty and the cumulative maximum is a hard cap. An infeasible cap or
/// unrepresentable discretization produces a non-finite valuation.
pub fn price_take_or_pay_contract<T: Real>(
    spec: &TakeOrPayContractSpec<T>,
    curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> TakeOrPayValuation<T> {
    let flat = |x| TakeOrPayValuation {
        npv: x,
        min_take_swap_npv: x,
        swing_optionality_value: x,
    };
    let invalid = || flat(T::from_f64(f64::NAN));
    let Some((times, dec_rank)) = decision_grid(&spec.decision_times, 1) else {
        return invalid();
    };
    let n_dec = dec_rank.iter().flatten().count();
    if n_dec == 0 {
        return flat(T::zero());
    }
    if ![
        spec.daily_min_qty,
        spec.daily_max_qty,
        spec.cumulative_min_qty,
        spec.cumulative_max_qty,
    ]
    .iter()
    .all(|q| q.is_finite() && *q >= 0.)
        || spec.daily_max_qty < spec.daily_min_qty
    {
        return invalid();
    }

    // Reserve all daily minima up front. The state counts only optional units,
    // so the cumulative limit also holds after the remaining mandatory takes.
    let mandatory = n_dec as f64 * spec.daily_min_qty;
    let room = spec.cumulative_max_qty - mandatory;
    let roundoff = 4. * f64::EPSILON * mandatory.abs().max(spec.cumulative_max_qty.abs());
    let span = spec.daily_max_qty - spec.daily_min_qty;
    let steps = if span == 0. {
        0
    } else {
        spec.daily_discretization_steps.max(1)
    };
    let dq = span / steps.max(1) as f64;
    if !mandatory.is_finite() || room < -roundoff || (steps > 0 && dq == 0.) {
        return invalid();
    }
    let Some(units) = n_dec.checked_mul(steps) else {
        return invalid();
    };
    let cap = if steps == 0 {
        0
    } else {
        units.min(((room + roundoff) / dq) as usize)
    };
    let tree = OuTree::new(times, &dec_rank, kappa, sigma);
    let last = tree.times.len() - 1;
    let width = tree.state_exp.len();
    let Some([mut values, mut next]) = tree.value_layers(cap) else {
        return invalid();
    };
    let mut spots = vec![T::zero(); width];
    let mut transitions = vec![(0, [T::zero(); 3]); width];
    for (m, &rank) in dec_rank.iter().enumerate().rev() {
        let df = if m == last {
            T::one()
        } else {
            (-rate * tree.transitions(m, &mut transitions)).exp()
        };
        let Some(rank) = rank else {
            // With one step per interval only the initial time can lack a decision.
            values[0] = df * continuation(transitions[0], &values);
            break;
        };
        tree.spots(curve, m, &mut spots);
        for u in 0..=cap.min(rank * steps) {
            for i in 0..tree.width(m) {
                let spread = spots[i] - spec.strike;
                let value_at = |add: usize| {
                    let used = u + add;
                    let take = spec.daily_min_qty + add as f64 * dq;
                    let cash = spread * take;
                    if m == last {
                        let total = mandatory + used as f64 * dq;
                        let shortfall = (spec.cumulative_min_qty - total).max(0.);
                        cash - spec.shortfall_penalty_rate * shortfall
                    } else {
                        cash + df * continuation(transitions[i], &values[used * width..])
                    }
                };
                let mut best = value_at(0);
                for add in 1..=steps.min(cap - u) {
                    best = best.max_val(value_at(add));
                }
                next[u * width + i] = best;
            }
        }
        std::mem::swap(&mut values, &mut next);
    }

    let min_per_step =
        (spec.cumulative_min_qty / (n_dec as f64)).clamp(spec.daily_min_qty, spec.daily_max_qty);
    let mut swap_npv = T::zero();
    for (&t, rank) in tree.times.iter().zip(dec_rank) {
        if rank.is_none() {
            continue;
        }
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
/// Decision times and power limits use the same clock. Supply hours for MW,
/// or scale power to MWh per model year when using year fractions.
/// Limits apply to changes in stored energy. Efficiencies convert these
/// quantities into purchases from and sales to the grid.
pub fn price_bess_arbitrage_dp<T: Real>(
    spec: &BessSpec<T>,
    power_curve: &CommodityFuturesCurve<T>,
    kappa: T,
    sigma: T,
    rate: T,
) -> BessValuation<T> {
    let grid = StorageGrid {
        times: &spec.decision_times,
        capacity: spec.energy_capacity_mwh,
        initial: spec.initial_soc_mwh,
        max_in: spec.max_charge_mw,
        max_out: spec.max_discharge_mw,
        points: spec.soc_grid_points,
        reserve_rate: spec.ancillary_reserve_rate,
    };
    let efficiency = |x: T| {
        if x.val() > 0. {
            x.min_val(T::one())
        } else {
            T::from_f64(0.1)
        }
    };
    let charge = efficiency(spec.charge_efficiency);
    let discharge = efficiency(spec.discharge_efficiency);
    let prices = |spot: T| {
        (
            spot / charge + spec.cycle_degradation_cost,
            discharge * spot - spec.cycle_degradation_cost,
        )
    };
    let total = grid.price(power_curve, kappa, sigma, rate, prices);
    let intrinsic = if sigma.val() == 0. && !sigma.has_nonzero_derivative_lanes() {
        total
    } else {
        grid.price(power_curve, kappa, T::zero(), rate, prices)
    };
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

/// Four-hour dispatch proxy with at most one optional cycle per day.
/// A rated cycle moves the full nameplate capacity in both directions.
/// Water value is per MWh already in the battery.
pub fn evaluate_bess_analytical_sdp_degradation_storage<T: Real>(
    s: &BessAnalyticalSdpDegradationStorageSpec<T>,
) -> BessAnalyticalSdpDegradationStorageReport<T> {
    let rt = s.charge_efficiency * s.discharge_efficiency;
    let delta_e = (s.max_power_mw * T::from_f64(4.0))
        .min_val(
            s.energy_capacity_mwh * (s.max_soc_fraction - s.min_soc_fraction).max_val(T::zero()),
        )
        .max_val(T::zero());
    let capacity = s.energy_capacity_mwh;
    let deg = if capacity.val() > 0. {
        (s.battery_capex_usd / s.rated_cycle_life.max_val(T::from_f64(1e-8))) * 0.5 / capacity
    } else {
        T::zero()
    };
    let eta_c_safe = s.charge_efficiency.max_val(T::from_f64(1e-8));
    let midpoint = (s.min_soc_fraction + s.max_soc_fraction) * T::from_f64(0.5);
    let water = (s.discharge_efficiency * s.peak_mean_price_mwh
        + s.offpeak_mean_price_mwh / eta_c_safe)
        * T::from_f64(0.5)
        * (T::one() - T::from_f64(0.1) * (s.initial_soc_fraction - midpoint));
    let charge = s.charge_efficiency * (water - deg);
    let discharge = (water + deg) / s.discharge_efficiency.max_val(T::from_f64(1e-8));
    let deadband = (discharge - charge).max_val(T::zero());
    let neg_prob =
        (-s.offpeak_mean_price_mwh / s.price_volatility_mwh.max_val(T::from_f64(1e-8))).norm_cdf();
    let v_init =
        (s.initial_soc_fraction - s.min_soc_fraction).max_val(T::zero()) * capacity * water;
    let daily = (delta_e
        * (s.discharge_efficiency * s.peak_mean_price_mwh - s.offpeak_mean_price_mwh / eta_c_safe
            + T::from_f64(0.4) * s.price_volatility_mwh))
        .max_val(T::zero());
    let net = if s.rated_cycle_life.val() > 0. {
        (daily - delta_e * deg * 2.).max_val(T::zero())
    } else {
        T::zero()
    };
    let cycles = if net.val() > 0. && capacity.val() > 0. {
        (delta_e / capacity) * 365.
    } else {
        T::zero()
    };
    let annuity = crate::schwartz_smith::annuity(s.discount_rate_annual / 365.0, s.horizon_days);
    let gross = v_init + annuity * daily;
    let npv = v_init + annuity * net;
    BessAnalyticalSdpDegradationStorageReport {
        round_trip_efficiency: rt,
        marginal_degradation_cost_per_mwh: deg,
        shadow_water_value_per_mwh: water,
        optimal_charge_threshold_price: charge,
        optimal_discharge_threshold_price: discharge,
        hysteresis_deadband_width: deadband,
        negative_price_charge_probability: neg_prob,
        expected_daily_net_arbitrage_usd: net,
        expected_annual_equivalent_cycles: cycles,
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
