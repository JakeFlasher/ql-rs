//! Inventory market making, trading competition and latency scenarios.
//! Fixed response coefficients in the HFT examples are local assumptions.
//! Estimating trade-level revenue, impact or discovery would require data
//! on signed trades and quote updates.

use super::{optimal_execution::sinh_series, transient_impact_and_blocks::positive_or};
use ql_ad::{Dual, Dual2, Real, ScaledJetCoeff, TapeScope};
use ql_math::{
    AdaptiveRungeKuttaConfig, MathError, adaptive_runge_kutta, brent_solve, ou_moments::log_ratio,
};

// A state grid includes index zero. Check the largest work vector before
// recording any operations or constructing an impossible allocation.
fn grid_len<T: Real>(last: usize, components: usize) -> Option<usize> {
    let n = last.checked_add(1)?;
    std::alloc::Layout::array::<T>(n.checked_mul(components)?).ok()?;
    Some(n)
}

// Once gamma/k overflows, the omitted log(1+k/gamma) is below an
// ulp of log(gamma/k). Form the latter without computing the ratio.
fn wide_markup<T: Real>(gamma: T, k: T) -> Option<T> {
    (gamma.val() > 0. && k.val() > 0. && (gamma.val() / k.val()).is_infinite())
        .then(|| ql_math::scaled_math::log_ratio(gamma, k) / gamma)
}

fn quote_rate<T: Real>(arrival: T, k: T, offset: T) -> T {
    if arrival.val() == 0. && !arrival.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let exponent = -k * offset;
    if arrival.val() > 0. && exponent.val().abs() > 700. {
        (arrival.ln() + exponent).exp()
    } else {
        arrival * exponent.exp()
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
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

#[derive(Clone, Debug, PartialEq)]
pub struct AvellanedaStoikovMmReport<T: Real> {
    pub reservation_price: T,
    pub optimal_bid_quote: T,
    pub optimal_ask_quote: T,
    pub optimal_bid_ask_spread: T,
    pub bid_fill_intensity: T,
    pub ask_fill_intensity: T,
    /// Forward Euler path with rates evaluated at the mean inventory.
    pub expected_inventory_trajectory: Vec<T>,
    /// Fill cash relative to the contemporaneous mid, before inventory carry and risk.
    pub expected_spread_capture_pnl: T,
}

/// An unrepresentable trajectory gives an empty grid and NaN scalars.
pub fn solve_avellaneda_stoikov_market_making<T: Real>(
    spec: &AvellanedaStoikovMmSpec<T>,
) -> AvellanedaStoikovMmReport<T> {
    let n = spec.num_steps.max(1);
    let Some(points) = grid_len::<T>(n, 1) else {
        let missing = T::from_f64(f64::NAN);
        return AvellanedaStoikovMmReport {
            reservation_price: missing,
            optimal_bid_quote: missing,
            optimal_ask_quote: missing,
            optimal_bid_ask_spread: missing,
            bid_fill_intensity: missing,
            ask_fill_intensity: missing,
            expected_inventory_trajectory: Vec::new(),
            expected_spread_capture_pnl: missing,
        };
    };
    let tau = spec.horizon.max_val(T::zero());
    let dt = tau / n as f64;
    let gamma = if spec.risk_aversion.val() >= 0. {
        spec.risk_aversion
    } else {
        T::from_f64(1e-8)
    };
    let kappa = positive_or(spec.order_book_kappa, 1e-8);
    let risk = gamma * spec.volatility * spec.volatility;
    let base_half_spread =
        wide_markup(gamma, kappa).unwrap_or_else(|| log_ratio(gamma / kappa) / kappa);
    let quote = |q: T, rem: T| {
        let skew = (spec.alpha_drift - q * risk) * rem;
        let half = base_half_spread + risk * rem * 0.5;
        (skew, half, half - skew, half + skew)
    };
    let intensity = |offset: T| quote_rate(spec.base_arrival_intensity, kappa, offset);
    let (skew, half, db, da) = quote(spec.initial_inventory, tau);
    let res_price = spec.mid_price + skew;
    let opt_bid = res_price - half;
    let opt_ask = res_price + half;
    let opt_spread = half * 2.;
    let lam_bid0 = intensity(db);
    let lam_ask0 = intensity(da);

    let mut q = spec.initial_inventory;
    let mut traj = Vec::with_capacity(points);
    traj.push(q);
    let mut pnl = T::zero();
    for step in 0..n {
        let rem = tau * ((n - step) as f64 / n as f64);
        let (_, _, db, da) = quote(q, rem);
        let lb = intensity(db);
        let la = intensity(da);
        pnl += (lb * db + la * da) * dt;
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

#[derive(Clone, Copy, Debug, PartialEq)]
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
    /// Cash markout charged per fill, separate from the terminal inventory penalty.
    pub adverse_selection_zeta: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GueantLehalleMarketMakingReport<T: Real = f64> {
    pub value_function_theta_grid: Vec<T>,
    pub optimal_bid_half_spreads_by_q: Vec<T>,
    pub optimal_ask_half_spreads_by_q: Vec<T>,
    pub current_optimal_bid_offset: T,
    pub current_optimal_ask_offset: T,
    pub current_reservation_price_skew: T,
    /// Large-inventory-bound approximation. Positive risk with no arrivals gives +∞.
    pub asymptotic_stationary_spread: T,
    pub logistic_rfq_optimal_bid_markup: T,
    pub logistic_rfq_optimal_ask_markup: T,
}

// Both the finite-difference and spectral solvers use the GLFT intensity
// coefficient A (1+γ/k)^(-1-k/γ), whose zero-risk limit is A/e.
pub(crate) fn glft_coefficients<T: Real>(gamma: T, k: T, arrival: T) -> (T, T) {
    if let Some(markup) = wide_markup(gamma, k) {
        let eta = ql_math::scaled_math::mul_ratio(arrival, k, gamma) * (-k * markup).exp();
        return (markup, eta);
    }
    let ratio = gamma / k;
    let u = log_ratio(ratio);
    (u / k, arrival * (-u).exp() / (T::one() + ratio))
}

// R' = loss − feedback R², R(0) = terminal. Expand in z² near zero so
// risk-neutral and zero-arrival limits retain both derivative orders.
fn inventory_riccati<T: Real>(loss: T, feedback: T, terminal: T, tau: T) -> T {
    // Take roots before multiplying when the squared rate is out of
    // range. Work in elapsed activity for short intervals and at zero.
    let rate = loss.val().sqrt() * feedback.val().sqrt();
    let h = if rate * tau.val().abs() < 0.05 {
        let z2 = (loss * tau) * (feedback * tau);
        tau * sinh_series(z2, 1) / sinh_series(z2, 0)
    } else {
        let rate = if (loss.val() * feedback.val()).is_normal() {
            (loss * feedback).sqrt()
        } else {
            loss.sqrt() * feedback.sqrt()
        };
        (rate * tau).tanh() / rate
    };
    (terminal + loss * h) / (T::one() + feedback * h * terminal)
}

// k(x-p) = 1+exp(1-kx). Solve w exp(w) = exp(-kp) for the
// exponential term. Use log w when the right-hand side can overflow.
fn logistic_markup<T: Real>(k: T, p: T) -> T {
    let rhs = -k * p;
    if rhs.val() > 1. {
        let mut y = rhs.ln();
        for _ in 0..6 {
            let z = rhs - y;
            y -= (y - z.ln()) / (T::one() + T::one() / z);
        }
        (T::one() - y) / k
    } else {
        let mut w = T::zero();
        for _ in 0..7 {
            let z = (rhs - w).exp();
            w -= (w - z) / (T::one() + z);
        }
        p + (T::one() + w) / k
    }
}

/// An unrepresentable inventory grid gives empty vectors and NaN scalars.
pub fn solve_gueant_lehalle_bounded_market_making<T: Real>(
    s: &GueantLehalleMarketMakingSpec<T>,
) -> GueantLehalleMarketMakingReport<T> {
    let q = s.max_inventory_q.max(1);
    let Some(m) = q.checked_mul(2).and_then(|last| grid_len::<T>(last, 1)) else {
        let missing = T::from_f64(f64::NAN);
        return GueantLehalleMarketMakingReport {
            value_function_theta_grid: Vec::new(),
            optimal_bid_half_spreads_by_q: Vec::new(),
            optimal_ask_half_spreads_by_q: Vec::new(),
            current_optimal_bid_offset: missing,
            current_optimal_ask_offset: missing,
            current_reservation_price_skew: missing,
            asymptotic_stationary_spread: missing,
            logistic_rfq_optimal_bid_markup: missing,
            logistic_rfq_optimal_ask_markup: missing,
        };
    };
    let k = positive_or(s.intensity_decay_k, 1e-12);
    let gamma = s.risk_aversion_gamma.max_val(T::zero());
    // Both quotes widen by ζ and each coupling intensity falls by exp(−kζ).
    let arrival = quote_rate(s.base_intensity_a, k, s.adverse_selection_zeta);
    let (base, eta) = glft_coefficients(gamma, k, arrival);
    let markup = base + s.adverse_selection_zeta;
    let steps = s.num_time_steps.max(1);
    let dt = s.horizon / steps as f64;
    let eta_dt = eta * dt;
    let squared = (0..m).map(|i| (i as f64 - q as f64).powi(2));
    let risk = gamma * s.volatility * s.volatility;
    let diagonal: Vec<_> = squared
        .clone()
        .map(|q2| (k * risk * dt * (0.5 * q2)).ln_1p())
        .collect();
    // Work in log values to retain large terminal penalties. At each step
    // use a common offset for the three neighboring inventory states.
    let mut value: Vec<_> = squared
        .map(|q2| -k * s.terminal_inventory_penalty * q2)
        .collect();
    let mut next = vec![T::zero(); m];
    let offset = if eta_dt.val() > 0. {
        eta_dt.val().ln()
    } else {
        0.
    };
    let weight = if eta_dt.val() > 0. {
        eta_dt / eta_dt.val()
    } else {
        eta_dt
    };
    if dt.val() != 0. || dt.has_nonzero_derivative_lanes() {
        for _ in 0..steps {
            for i in 0..m {
                let mut shift = value[i].val();
                let neighbors = i.saturating_sub(1)..=(i + 1).min(m - 1);
                if eta_dt.val() > 0. {
                    for j in neighbors.clone().filter(|&j| j != i) {
                        shift = shift.max(value[j].val() + offset);
                    }
                }
                let mut sum = (value[i] - shift).exp();
                if weight.val() != 0. || weight.has_nonzero_derivative_lanes() {
                    for j in neighbors.filter(|&j| j != i) {
                        sum += weight * (value[j] + (offset - shift)).exp();
                    }
                }
                next[i] = sum.ln() + shift - diagonal[i];
            }
            std::mem::swap(&mut value, &mut next);
        }
    }
    let theta = value.into_iter().map(|x| x / k).collect::<Vec<_>>();
    let mut bid = vec![T::zero(); m];
    let mut ask = vec![T::zero(); m];
    for i in 0..m {
        if i + 1 < m {
            bid[i] = markup + (theta[i] - theta[i + 1]);
        }
        if i > 0 {
            ask[i] = markup + (theta[i] - theta[i - 1]);
        }
    }
    let current = s.current_inventory_q.clamp(-(q as isize), q as isize);
    let idx = (current + q as isize) as usize;
    let bid_idx = bid[idx];
    let ask_idx = ask[idx];
    let risk_cost = risk * s.horizon;
    let stationary_risk = if risk.val() == 0. {
        T::zero()
    } else if eta.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        (risk * 0.5 / (k * eta)).sqrt()
    };
    let lb = logistic_markup(k, risk_cost * (current as f64 + 0.5));
    let la = logistic_markup(k, risk_cost * (0.5 - current as f64));
    GueantLehalleMarketMakingReport {
        value_function_theta_grid: theta,
        optimal_bid_half_spreads_by_q: bid,
        optimal_ask_half_spreads_by_q: ask,
        current_optimal_bid_offset: bid_idx,
        current_optimal_ask_offset: ask_idx,
        current_reservation_price_skew: T::from_f64(0.5) * (ask_idx - bid_idx),
        asymptotic_stationary_spread: markup * 2. + stationary_risk,
        logistic_rfq_optimal_bid_markup: lb,
        logistic_rfq_optimal_ask_markup: la,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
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

#[derive(Clone, Debug, PartialEq)]
pub struct CarteaJaimungalPenalvaLobFillHjbReport<T: Real = f64> {
    pub hjb_value_functions_by_q: Vec<T>,
    pub optimal_limit_depths_by_q: Vec<T>,
    pub optimal_fill_intensities_by_q: Vec<T>,
    pub expected_terminal_inventory: T,
    /// Value advantage over immediately crossing at the terminal penalty.
    pub limit_vs_market_order_pickup: T,
    pub ofi_alpha_reservation_shift: T,
}

const MIN_DEPTH: f64 = 0.0001;

fn fill_quote<T: Real>(k: T, lambda: T, gain: T, binding: Option<bool>) -> (T, T) {
    let candidate = T::one() / k - gain;
    // At a switch the first and last RK stages need the derivative
    // from inside the segment, independent of the last bit of the root.
    let depth = match binding {
        Some(true) => T::from_f64(candidate.val().max(MIN_DEPTH)),
        Some(false) if candidate.val() < MIN_DEPTH => (candidate - candidate.val()) + MIN_DEPTH,
        _ => candidate.max_val(T::from_f64(MIN_DEPTH)),
    };
    (depth, lambda * (-k * depth).exp())
}

fn fill_rhs<T: Real>(params: [T; 7], state: &[T], binding: &[bool]) -> Vec<T> {
    let [horizon, lambda, k, phi, _, drift, cost] = params;
    let n = state.len() / 2;
    let mut out = vec![T::zero(); 2 * n];
    for q in 1..n {
        let gain = state[q - 1] - state[q] - cost;
        let (depth, rate) = fill_quote(k, lambda, gain, binding.get(q).copied());
        let holding = (drift - phi * q as f64) * q as f64;
        out[q] = horizon * (holding + rate * (depth + gain));
        // A terminal reward per remaining unit differentiates the value
        // through the same optimal one-lot generator.
        out[n + q] = horizon * rate * (state[n + q - 1] - state[n + q]);
    }
    out
}

fn fill_step<T: Real>(
    params: [T; 7],
    state: &[T],
    start: f64,
    end: f64,
    binding: &[bool],
) -> Result<Vec<T>, MathError> {
    adaptive_runge_kutta(
        |t, y| {
            fill_rhs(
                params,
                y,
                if t == start || t == end { binding } else { &[] },
            )
        },
        state,
        start,
        end,
        &AdaptiveRungeKuttaConfig {
            eps: 1e-12,
            h1: 1. / 32.,
            ..Default::default()
        },
    )
}

// If d_q is the gap to the depth bound, w_q = d'_q obeys
// w'_q = -λ_q w_q + λ_(q-1) w_(q-1). While w_(q-1) has fixed sign,
// an integrating factor makes w_q monotone. Bracket every turning point
// before finding the bound crossings, including short excursions.
fn depth_crossings(
    params: [f64; 7],
    initial: Vec<f64>,
    final_state: Vec<f64>,
) -> Result<Vec<(f64, usize)>, MathError> {
    let [_, _, k, _, _, _, cost] = params;
    let threshold = 1. / k + cost - MIN_DEPTH;
    let n = initial.len() / 2;

    let state = |t: f64| {
        if t == 0. {
            Ok(initial.clone())
        } else if t == 1. {
            Ok(final_state.clone())
        } else {
            fill_step(params, &initial, 0., t, &[])
        }
    };
    let crosses = |a: f64, b: f64| (a < 0. && b > 0.) || (a > 0. && b < 0.);
    let mut turns = vec![0., 1.];
    let mut events = Vec::new();
    for q in 1..n {
        let w = |t: f64| {
            state(t).map_or(f64::NAN, |x| {
                let f = fill_rhs(params, &x, &[]);
                f[q] - f[q - 1]
            })
        };
        let mut next = vec![0.];
        if q > 1 {
            for pair in turns.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let (left, right) = (w(a), w(b));
                if crosses(left, right) {
                    next.push(brent_solve(w, a, b, 1e-12, 64)?);
                }
            }
        }
        next.push(1.);
        let gap = |t: f64| state(t).map_or(f64::NAN, |x| threshold + x[q] - x[q - 1]);
        for pair in next.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            if crosses(gap(a), gap(b)) {
                events.push((brent_solve(gap, a, b, 1e-12, 64)?, q));
            }
        }
        turns = next;
    }
    events.sort_by(|x, y| x.0.total_cmp(&y.0));
    Ok(events)
}

fn fill_state<T: Real>(params: [T; 7], n: usize) -> Result<Vec<T>, MathError> {
    let [horizon, lambda, k, _, penalty, _, cost] = params;
    let mut state = vec![T::zero(); 2 * n];
    for q in 1..n {
        state[q] = -penalty * (q as f64).powi(2);
        state[n + q] = T::from_f64(q as f64);
    }
    let mut out = fill_step(params, &state, 0., 1., &[])?;
    let crossings = depth_crossings(
        params.map(Real::val),
        state.iter().map(|x| x.val()).collect(),
        out.iter().map(|x| x.val()).collect(),
    )?;
    if !crossings.is_empty() {
        let mut start = 0.;
        let mut binding = vec![false; n];
        for q in 1..n {
            binding[q] =
                1. / k.val() + cost.val() + state[q].val() - state[q - 1].val() < MIN_DEPTH;
        }
        for (t, q) in crossings {
            state = fill_step(params, &state, start, t, &binding)?;
            start = t;
            binding[q] = !binding[q];
            // A rate slope jump of -k λ adds the term
            // -k λ ΔE (d gap)² / |gap'| to the inventory Hessian.
            if !T::needs_second_order() {
                continue;
            }
            let rhs = fill_rhs(params, &state, &[]);
            let slope = (rhs[q].val() - rhs[q - 1].val()).abs();
            if slope > 0. {
                let gap = T::one() / k + cost + state[q] - state[q - 1];
                let dx = gap - gap.val();
                let rate = lambda.val() * (-k.val() * MIN_DEPTH).exp();
                let jump =
                    horizon.val() * k.val() * rate * (state[n + q].val() - state[n + q - 1].val())
                        / slope;
                state[n + q] += dx * dx * (0.5 * jump);
            }
        }
        out = fill_step(params, &state, start, 1., &binding)?;
    }
    out[n] = out[2 * n - 1];
    out.truncate(n + 1);
    Ok(out)
}

// The RK stages can dwarf the report. Record just the local jets for the
// seven scalar model inputs when the caller uses a reverse tape.
fn fill_values<T: Real>(params: [T; 7], n: usize) -> Result<Vec<T>, MathError> {
    if !params.iter().any(|x| x.shares_recorded_node(x)) {
        return fill_state(params, n);
    }
    if T::needs_second_order() {
        let seeded = std::array::from_fn(|i| Dual2::<7>::variable(params[i].val(), i));
        Ok(fill_state(seeded, n)?
            .iter()
            .map(|v| {
                T::lift_jet2_fn(
                    &params,
                    v.val,
                    |i| ScaledJetCoeff::from_f64(v.d1[i]),
                    |i, j| ScaledJetCoeff::from_f64(v.d2[i][j]),
                )
            })
            .collect())
    } else {
        let seeded = std::array::from_fn(|i| Dual::<7>::variable(params[i].val(), i));
        Ok(fill_state(seeded, n)?
            .iter()
            .map(|v| {
                T::lift_jet2_fn(
                    &params,
                    v.val,
                    |i| ScaledJetCoeff::from_f64(v.d[i]),
                    |_, _| ScaledJetCoeff::ZERO,
                )
            })
            .collect())
    }
}

/// One-unit fills with optimal depth constrained to at least 0.0001.
/// The terminal value is minus the supplied quadratic crossing cost.
/// A failed solve returns NaN values, including depths and fill rates.
/// An unrepresentable inventory grid also leaves the vectors empty.
pub fn solve_cartea_jaimungal_penalva_lob_fill_hjb<T: Real>(
    s: &CarteaJaimungalPenalvaLobFillHjbSpec<T>,
) -> CarteaJaimungalPenalvaLobFillHjbReport<T> {
    let unavailable = |n| {
        let missing = T::from_f64(f64::NAN);
        CarteaJaimungalPenalvaLobFillHjbReport {
            hjb_value_functions_by_q: vec![missing; n],
            optimal_limit_depths_by_q: vec![missing; n],
            optimal_fill_intensities_by_q: vec![missing; n],
            expected_terminal_inventory: missing,
            limit_vs_market_order_pickup: missing,
            ofi_alpha_reservation_shift: missing,
        }
    };
    let Some(n) = grid_len::<T>(s.initial_inventory, 2) else {
        return unavailable(0);
    };
    TapeScope::rollback_on_err(|| {
        let k = positive_or(s.fill_decay_kappa, 1e-8);
        let horizon = s.horizon_seconds.max_val(T::zero());
        let cost = s.adverse_selection_cost;
        let params = [
            horizon,
            s.base_arrival_rate_lambda,
            k,
            s.running_inventory_penalty_phi,
            s.terminal_liquidation_penalty_alpha,
            s.ofi_short_term_drift,
            cost,
        ];
        if !s.fill_decay_kappa.all_lanes_finite()
            || !s.horizon_seconds.all_lanes_finite()
            || params.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        let mut values = fill_values(params, n)?;
        let expected = values.pop().ok_or(MathError::NonFiniteEvaluation)?;
        let mut depths = vec![T::zero(); n];
        let mut intensities = vec![T::zero(); n];
        for q in 1..n {
            (depths[q], intensities[q]) = fill_quote(
                k,
                s.base_arrival_rate_lambda,
                values[q - 1] - values[q] - cost,
                None,
            );
        }
        let pickup = values[n - 1]
            + s.terminal_liquidation_penalty_alpha * (s.initial_inventory as f64).powi(2);
        let shift = s.ofi_short_term_drift * horizon - cost;
        if values
            .iter()
            .chain(&depths)
            .chain(&intensities)
            .chain([&expected, &pickup, &shift])
            .any(|x| !x.all_lanes_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        Ok(CarteaJaimungalPenalvaLobFillHjbReport {
            hjb_value_functions_by_q: values,
            optimal_limit_depths_by_q: depths,
            optimal_fill_intensities_by_q: intensities,
            expected_terminal_inventory: expected,
            limit_vs_market_order_pickup: pickup,
            ofi_alpha_reservation_shift: shift,
        })
    })
    .unwrap_or_else(|_| unavailable(n))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarteaJaimungalLobMarketMakingSpec<T: Real = f64> {
    pub mid_price: T,
    pub current_inventory_q: T,
    /// Running inventory charge φ q² per unit time, in addition to γ σ² q²/2.
    pub running_inventory_penalty_phi: T,
    pub terminal_inventory_penalty_alpha: T,
    pub risk_aversion_gamma: T,
    pub asset_volatility: T,
    pub order_arrival_baseline_a: T,
    pub lob_depth_decay_kappa: T,
    pub remaining_horizon_tau: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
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

/// Quadratic Hamiltonian approximation (Guéant, arXiv:1605.01862 §4.1).
/// Each side contributes (A/ek) exp(k ΔV) with V = const − θq², so
/// θ′ = φ + γσ²/2 − (4kA/e)θ² and θ(0) = α in time to expiry.
#[inline]
pub fn evaluate_cartea_jaimungal_lob_market_making<T: Real>(
    spec: &CarteaJaimungalLobMarketMakingSpec<T>,
) -> CarteaJaimungalLobMarketMakingReport<T> {
    let kappa = positive_or(spec.lob_depth_decay_kappa, 1e-6);
    let tau = spec.remaining_horizon_tau.max_val(T::zero());
    let loss = spec.running_inventory_penalty_phi
        + spec.risk_aversion_gamma * spec.asset_volatility * spec.asset_volatility * 0.5;
    let theta = inventory_riccati(
        loss,
        kappa * spec.order_arrival_baseline_a * (4. / std::f64::consts::E),
        spec.terminal_inventory_penalty_alpha,
        tau,
    );
    let two = T::from_f64(2.0);
    let q = spec.current_inventory_q;
    let delta_plus = T::one() / kappa - (two * q - T::one()) * theta;
    let delta_minus = T::one() / kappa + (two * q + T::one()) * theta;
    let ask_quote = spec.mid_price + delta_plus;
    let bid_quote = spec.mid_price - delta_minus;
    let skew = -two * q * theta;
    let res_mid = spec.mid_price + skew;
    let spread = two * (T::one() / kappa + theta);
    let lam_plus = quote_rate(spec.order_arrival_baseline_a, kappa, delta_plus);
    let lam_minus = quote_rate(spec.order_arrival_baseline_a, kappa, delta_minus);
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

/// Unit-lot Guéant, Lehalle & Fernandez-Tapia market-making inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Finite-horizon continuum approximation to GLFT (arXiv:1105.3115 §4).
/// The Gaussian solution with no terminal penalty gives bid and ask offsets
/// of log(1+γ/k)/γ + (½ ± q)R. Here R′ = γσ² − 2kη R², R(0) = 0.
/// This recovers the Avellaneda–Stoikov short-horizon expansion and the
/// GLFT stationary approximation. Use the spectral solver for inventory limits.
#[inline]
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

    let (base_markup, eta) = glft_coefficients(gamma, kappa, a_int);
    let inv_step = inventory_riccati(gamma * sig * sig, kappa * eta * 2., T::zero(), tau);
    let delta_b = base_markup + (q + half) * inv_step;
    let delta_a = base_markup - (q - half) * inv_step;
    let skew = q * inv_step * 2.;
    let lam_b = quote_rate(a_int, kappa, delta_b);
    let lam_a = quote_rate(a_int, kappa, delta_a);
    let capture = lam_b * delta_b + lam_a * delta_a;

    GueantLehalleTapiaMarketMakingAnalytics {
        optimal_bid_half_spread: delta_b,
        optimal_ask_half_spread: delta_a,
        inventory_quote_skew: skew,
        expected_instantaneous_spread_capture: capture,
    }
}

/// Input specification for the Budish, Cramton & Shim (2015, *Quarterly Journal
/// of Economics* 130(4), "The High-Frequency Trading Arms Race: Frequent Batch
/// Auctions as a Market Design Response") Continuous Limit-Order-Book Sniping
/// Latency Tax vs. Frequent Batch Auction Equilibrium Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[inline(always)]
pub fn evaluate_budish_cramton_shim_frequent_batch_auction_sniping<T: Real>(
    spec: &BudishCramtonShimFrequentBatchAuctionSpec<T>,
) -> BudishCramtonShimFrequentBatchAuctionAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let lam_j = spec.fundamental_jump_intensity_lambda_j.max_val(T::zero());
    let lam_i = positive_or(spec.investor_arrival_intensity_lambda_i, 1e-3);
    let sig_j = spec.mean_jump_size_sigma_j.max_val(T::zero());
    let n_hft = spec.competing_hft_count_n.max_val(two);
    let c_spd = spec.speed_technology_cost_c_speed.max_val(T::zero());
    let delta_lat = spec.reaction_latency_delta.max_val(T::zero());
    let tau_b = positive_or(spec.batch_auction_interval_tau, 1e-6).max_val(delta_lat);

    let exposed = lam_j * ((n_hft - one) / n_hft);
    // Zero-profit market-making condition in CLOB:
    // (lam_i + lam_j * (N-1)/N) * (s_CLOB / 2) = lam_j * (N-1)/N * sig_j + c_speed
    let numerator = two * (exposed * sig_j + c_spd);
    let s_clob = numerator / (lam_i + exposed);

    // In Frequent Batch Auctions, only jumps occurring in the final delta_lat / tau_b window are snipeable
    let snipe_prob_fba = delta_lat / tau_b;
    let p_safe = (tau_b - delta_lat) / tau_b;
    let denominator = lam_i + snipe_prob_fba * exposed;
    let s_fba = numerator * snipe_prob_fba / denominator;
    let welfare_gain = s_clob * (lam_i / denominator) * p_safe;

    BudishCramtonShimFrequentBatchAuctionAnalytics {
        continuous_lob_equilibrium_spread: s_clob,
        batch_auction_unsniped_fraction: p_safe,
        frequent_batch_auction_spread: s_fba,
        sniping_latency_tax_elimination_gain: welfare_gain,
    }
}

/// Input specification for the Biais, Foucault & Moinas (2015, *Journal of
/// Financial Economics* 116(2), "Equilibrium Fast Trading") Fast-Trading Arms
/// Race, Adverse-Selection Externality & Pigouvian Microwave-Technology Tax
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Reduced-form speed choice inspired by Biais, Foucault & Moinas (2015).
/// Logistic cost heterogeneity gives the private index (G+A−C)/σ. At fast
/// share α, the planner removes the transfer A and charges marginal external
/// cost λAα. The tax A(1+λα) then induces the planner's share, including
/// the zero-rent case where both choices coincide.
#[inline]
pub fn evaluate_biais_foucault_moinas_equilibrium_fast_trading<T: Real>(
    spec: &BiaisFoucaultMoinasFastTradingSpec<T>,
) -> BiaisFoucaultMoinasFastTradingAnalytics<T> {
    let one = T::one();
    let gain = spec.fast_search_gains_from_trade_g.max_val(T::zero());
    let rent = spec.adverse_selection_rent_a.max_val(T::zero());
    let cost = spec.fast_trading_technology_cost_c.max_val(T::zero());
    let sigma = positive_or(spec.institutional_type_dispersion_sigma, 0.05);
    let loss = spec
        .illiquidity_deadweight_multiplier_lambda
        .max_val(T::zero());
    let logistic = |z: T| {
        if z.val() < 0. {
            let e = z.exp();
            e / (one + e)
        } else {
            one / (one + (-z).exp())
        }
    };
    let alpha_eq = logistic((gain - cost + rent) / sigma);
    let intercept = (gain - cost) / sigma;
    let slope = loss * rent / sigma;
    let demand = |share: T| logistic(intercept - slope * share);
    // The residual has derivative 1 + slope p(1−p) ≥ 1 on [0,1].
    let alpha_opt = ql_math::brent_solve_ad_analytic(
        |share| share - demand(share),
        |root| {
            let p = demand(T::from_f64(root));
            let correction = slope * p * (one - p);
            (
                one + correction,
                -slope.val() * correction.val() * (1. - 2. * p.val()),
            )
        },
        0.,
        1.,
        0.,
        128,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN));
    let overinvest = alpha_eq - alpha_opt;
    let pigou_tax = rent * (one + loss * alpha_opt);

    BiaisFoucaultMoinasFastTradingAnalytics {
        laissez_faire_fast_fraction_alpha_eq: alpha_eq,
        socially_optimal_fast_fraction_alpha_opt: alpha_opt,
        fast_trading_overinvestment_wedge: overinvest,
        pigouvian_fast_trading_tax: pigou_tax,
    }
}

/// Input specification for the Menkveld (2013, *Journal of Financial Markets*
/// 16(4), 712–740, "High Frequency Trading and the New Market Makers")
/// Multi-Venue High-Frequency Market-Making Positioning vs. Inventory Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Local scenario inspired by Menkveld (2013, *JFM* 16(4)). It splits cross-venue HFT
/// market-maker net trading revenue into **passive price-positioning revenue**
/// $\pi_{\text{pos}}$, **entrant-venue maker rebates** $\pi_{\text{rebate}}$,
/// and **mean-reverting inventory-holding losses** $\mathcal{L}_{\text{inv}}$:
/// $$\pi_{\text{pos}} = 10^{-4} V_{\text{pass}}\,s_{\text{half,bps}}(1 - \alpha_{\text{adv}}), \qquad \pi_{\text{rebate}} = 10^{-4} V_{\text{pass}}\,r_{\text{maker,bps}},$$
/// $$\mathcal{L}_{\text{inv}} = \frac{\sigma_{\text{intra}}^2 I_{\text{rms}}^2}{2\kappa_{\text{inv}}}, \qquad \Pi_{\text{HFT}} = \pi_{\text{pos}} + \pi_{\text{rebate}} - \mathcal{L}_{\text{inv}}.$$
#[inline]
pub fn evaluate_menkveld_multi_venue_hft_market_making<T: Real>(
    spec: &MenkveldMultiVenueHftMarketMakingSpec<T>,
) -> MenkveldMultiVenueHftMarketMakingAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let bp_scale = T::from_f64(1e-4);

    let s_half = spec.quoted_half_spread_bps.max_val(T::zero());
    let vol_v = spec.passive_venue_volume_v.max_val(T::zero());
    let alpha = spec
        .adverse_selection_fill_fraction_alpha
        .max_val(T::zero())
        .min_val(one);
    let reb = spec.entrant_venue_maker_rebate_bps.max_val(T::zero());
    let inv_i = spec.rms_inventory_position_i.max_val(T::zero());
    let kappa = positive_or(spec.inventory_mean_reversion_speed_kappa, 0.05);
    let sigma = spec.intraday_volatility_sigma.max_val(T::zero());

    let pi_pos = bp_scale * vol_v * s_half * (one - alpha);
    let pi_reb = bp_scale * vol_v * reb;
    let exposure = sigma * inv_i;
    let loss_inv = exposure * exposure / (two * kappa);
    let net_pnl = pi_pos + pi_reb - loss_inv;

    MenkveldMultiVenueHftMarketMakingAnalytics {
        price_positioning_spread_revenue: pi_pos,
        multi_venue_rebate_revenue: pi_reb,
        inventory_holding_cost_loss: loss_inv,
        net_hft_market_making_profit: net_pnl,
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

/// Local dynamic Kyle scenario inspired by Foucault, Hombert and Roşu (2016), comparing a
/// fast speculator who trades on advance public news announcements and private
/// fundamental forecasts against a slow speculator benchmark.
#[inline]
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

/// Scenario with the [effective spread identity, equation 4](https://faculty.haas.berkeley.edu/hender/Algo.pdf#page=11).
/// At zero message intensity the realized half-spread is the supplied
/// effective half-spread less the baseline adverse-selection component.
#[inline]
pub fn evaluate_hendershott_jones_menkveld_algo_liquidity_spread<T: Real>(
    cfg: &HendershottJonesMenkveldAlgoLiquidityConfig<T>,
) -> HendershottJonesMenkveldAlgoLiquidityReport<T> {
    let at_int = cfg.algorithmic_message_intensity.max_val(T::zero());
    let s0 = cfg.baseline_effective_spread_bps.max_val(T::zero());
    let pi0 = cfg.baseline_adverse_selection_bps.max_val(T::zero());
    let eta = cfg.algo_quote_defense_efficiency.max_val(T::zero());
    let c_inv = cfg.inventory_holding_cost_bps.max_val(T::zero());
    let margin = s0 - pi0 - c_inv;

    let eval_at_intensity = |at_lvl: T| -> (T, T, T) {
        let adv_sel = pi0 / (T::one() + T::from_f64(0.55) * eta * at_lvl);
        let realized = (s0 - pi0)
            + c_inv * 0.22 * (at_lvl / (T::one() + at_lvl))
            + margin * (-at_lvl * 0.15).exp_m1();
        let eff_spread = adv_sel + realized;
        (eff_spread, adv_sel, realized)
    };

    let (effective_half_spread_bps, adverse_selection_price_impact_bps, dealer_realized_spread_bps) =
        eval_at_intensity(at_int);

    let quote_info = T::from_f64(0.45) + T::from_f64(0.50) * eta * at_int;
    let quote_driven_discovery_share =
        quote_info / (quote_info + T::from_f64(0.35) + T::from_f64(0.02) * pi0);

    let grid = [0.5, 1.0, 2.0, 4.0];
    let at_intensity_effective_spreads_bps = core::array::from_fn(|idx| {
        let a_val = grid[idx];
        let (es_a, _, _) = eval_at_intensity(T::from_f64(a_val));
        es_a
    });

    HendershottJonesMenkveldAlgoLiquidityReport {
        effective_half_spread_bps,
        adverse_selection_price_impact_bps,
        dealer_realized_spread_bps,
        quote_driven_discovery_share,
        at_intensity_effective_spreads_bps,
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
    /// Signed response to transitory pricing noise (bps).
    pub transitory_noise_dampening_bps: T,
    /// Net HFT trading revenue across aggressive and passive strategies (bps).
    pub net_hft_trading_revenue_bps: T,
    /// Scenario share from squared flows and local noise floors of 1.5 and 1 bps².
    pub information_share_ratio: T,
}

/// Uses [buy minus sell volume](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1602.pdf#page=12)
/// and [observed price minus efficient price](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1602.pdf#page=16).
/// The scenario pays a signed gain on reversion and applies per-unit
/// spread and adverse-selection amounts to absolute flow.
#[inline(always)]
pub fn evaluate_brogaard_hendershott_riordan_hft_price_discovery<T: Real>(
    cfg: &BrogaardHendershottRiordanHftDiscoveryConfig<T>,
) -> BrogaardHendershottRiordanHftDiscoveryReport<T> {
    let aggr = cfg.hft_aggressive_order_imbalance;
    let pass = cfg.hft_passive_limit_imbalance;
    let beta_perm = cfg.permanent_information_beta_bps.max_val(T::zero());
    let trans_err = cfg.transitory_pricing_error_bps;
    let adv_cost = cfg.adverse_selection_passive_cost_bps.max_val(T::zero());

    let permanent_efficient_price_innovation_bps =
        beta_perm * aggr + T::from_f64(0.35) * adv_cost * pass;
    let transitory_noise_dampening_bps = -(aggr * 0.62 + pass * 0.28) * trans_err.abs();
    let aggr_revenue = aggr.abs() * (beta_perm * 0.55) - aggr * (trans_err * 0.40);
    let pass_revenue = -pass * (trans_err * 1.35) - pass.abs() * adv_cost;
    let net_hft_trading_revenue_bps = aggr_revenue + pass_revenue;
    let peak = permanent_efficient_price_innovation_bps
        .val()
        .abs()
        .max(trans_err.val().abs())
        .max(adv_cost.val());
    let scale = if peak > 0.5 * f64::MAX.sqrt() {
        peak
    } else {
        1.
    };
    let square = |x: T| {
        let v = x / scale;
        v * v
    };
    let perm_var = square(permanent_efficient_price_innovation_bps) + 1.5 / scale / scale;
    let trans_var = square(trans_err) + square(adv_cost) + 1. / scale / scale;
    let information_share_ratio = perm_var / (perm_var + trans_var);

    BrogaardHendershottRiordanHftDiscoveryReport {
        permanent_efficient_price_innovation_bps,
        transitory_noise_dampening_bps,
        net_hft_trading_revenue_bps,
        information_share_ratio,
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

/// Local depth and imbalance scenario inspired by O'Hara (2015).
#[inline(always)]
pub fn evaluate_ohara_high_frequency_quote_to_trade_toxicity<S: Real>(
    spec: &OHaraHighFrequencyToxicitySpec<S>,
) -> OHaraHighFrequencyToxicityMetrics<S> {
    let qtr = spec.quote_to_trade_ratio.max_val(S::zero());
    let phi_c = spec
        .sub_millisecond_cancel_fraction
        .max_val(S::zero())
        .min_val(S::one());
    let vpin = spec
        .volume_clock_imbalance
        .max_val(S::zero())
        .min_val(S::one());
    let d_lat = spec.cross_venue_latency_dispersion_us.max_val(S::zero());
    let d_disp = spec.displayed_top_depth_lots.max_val(S::zero());

    // Multi-venue latency dispersion allows HFT quotes to fade when institutional sweeps arrive
    let latency_fade = d_lat / (d_lat + S::from_f64(35.0));
    let qtr_intensity = qtr / (qtr + S::from_f64(15.0));
    let phantom_liquidity_fade_fraction =
        S::from_f64(0.55) * phi_c + S::from_f64(0.45) * latency_fade * qtr_intensity;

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

/// Input specification for the Hendershott & Menkveld (2014) intermediary inventory
/// price pressure and AR(1) transitory distortion model (`evaluate_hendershott_menkveld_intermediary_price_pressure`).
///
/// Reference: Hendershott, T., & Menkveld, A. J. (2014), "Price pressures,"
/// *Journal of Financial Economics* 114(3), 405–423.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottMenkveldPricePressureSpec<S: Real> {
    /// Specialist / intermediary net inventory imbalance $I_t$ (in $ millions, e.g., `4.50`).
    pub intermediary_inventory_imbalance: S,
    /// Risk aversion times return variance in percentage points per $1m of inventory.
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
    /// Stylized compensation score. A realized Sharpe ratio would require a return series.
    pub intermediary_price_pressure_sharpe: S,
}

/// Evaluates the Hendershott & Menkveld (2014) dynamic inventory price-pressure model,
/// deriving the exact multi-day price distortion $p_t - m_t = -\frac{\gamma \sigma^2}{1 + r - \phi_{\text{inv}}} I_t$
/// that market makers use to mean-revert inventory imbalances by attracting opposite-side flow.
#[inline]
pub fn evaluate_hendershott_menkveld_intermediary_price_pressure<S: Real>(
    spec: &HendershottMenkveldPricePressureSpec<S>,
) -> HendershottMenkveldPricePressureMetrics<S> {
    let inv = spec.intermediary_inventory_imbalance;
    let gam_v = spec.risk_aversion_fundamental_var.max_val(S::zero());
    let phi = spec
        .inventory_ar1_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let r_d = spec.daily_discount_rate.max_val(S::zero());

    let reversion = S::one() - phi;
    let denom = reversion + r_d;
    let pressure_bps = -gam_v / denom * inv * 100.;
    let reversal_bps = -pressure_bps * reversion;
    let half_life = S::from_f64(std::f64::consts::LN_2) / -phi.ln();
    let size = inv.abs();
    let sharpe = gam_v.sqrt() / denom * reversion * size / (S::one() + size * 0.2);

    HendershottMenkveldPricePressureMetrics {
        transitory_price_pressure_bps: pressure_bps,
        expected_overnight_reversal_bps: reversal_bps,
        inventory_half_life_days: half_life,
        intermediary_price_pressure_sharpe: sharpe,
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

/// Competing cancellation and discovery clocks inspired by Hasbrouck and
/// Saar (2009). The savings and waiting-cost coefficients are local assumptions.
#[inline]
pub fn evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity<S: Real>(
    spec: &HasbrouckSaarFleetingOrdersSpec<S>,
) -> HasbrouckSaarFleetingOrdersMetrics<S> {
    let lam_c = spec.fleeting_cancellation_rate.max_val(S::zero());
    let mu_h = positive_or(spec.hidden_liquidity_discovery_rate, 0.05);
    let s_disp = spec.displayed_half_spread_bps.max_val(S::zero());
    let kap_s = spec.search_urgency_cost.max_val(S::zero());

    // A total hazard can overflow even though the cause probabilities
    // are both interior. The two-second survival is then exactly zero.
    let (fleeting_sh, fill_prob) = if (lam_c.val() + mu_h.val()).is_finite() {
        let tot_rate = lam_c + mu_h;
        (
            -(lam_c / tot_rate) * (-tot_rate * 2.).exp_m1(),
            mu_h / tot_rate,
        )
    } else {
        let scale = lam_c.val().max(mu_h.val());
        let (cancel, hidden) = (lam_c / scale, mu_h / scale);
        (cancel / (cancel + hidden), hidden / (cancel + hidden))
    };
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
