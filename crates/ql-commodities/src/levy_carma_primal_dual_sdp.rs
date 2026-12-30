//! Lévy–CARMA COS Fourier option pricing and primal/dual BESS storage optimization.
//!
//! - [`try_price_levy_carma_cos`]: genuine Fang–Oosterlee (2008) COS Fourier pricing
//!   over the martingale-compensated detrended OU + compound-Gaussian jump characteristic
//!   function, generic over `<T: Real>`.
//! - [`solve_primal_dual_bess_storage`] uses piecewise-linear Bellman rollback,
//!   including crossed bids at negative prices, with smooth-branch sensitivities.
//! - [`solve_stochastic_primal_dual_bess_storage`]: Brown–Smith–Sun (2010) stochastic
//!   primal-dual martingale BESS/storage SDP over simulated OU + jump price paths,
//!   estimating primal and dual bounds with pathwise Danskin sensitivities.

use crate::swing_storage::antithetic_mean_and_se;
use nalgebra::DMatrix;
use ql_ad::Real;
use ql_math::PhiloxRng;
use ql_math::ou_moments::decay_ratio;
use ql_math::sample_moments::AntitheticMean;
use ql_math::scaled_math::{forward_gap, mul_ratio};
use std::f64::consts::PI;
use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq)]
pub enum LevyCarmaStorageError {
    #[error("invalid Lévy-CARMA/storage input: {0}")]
    InvalidInput(&'static str),
    #[error("COS/storage solver failed: {0}")]
    SolverFailed(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevyCarmaCosSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub maturity: T,
    pub rate: T,
    pub convenience_yield: T,
    pub mean_reversion: T,
    pub long_run_mean: T,
    pub volatility: T,
    pub jump_intensity: T,
    pub jump_mean: T,
    pub jump_volatility: T,
    pub is_call: bool,
    pub cos_terms: usize,
    pub truncation_width: T,
}

impl<T: Real> Default for LevyCarmaCosSpec<T> {
    fn default() -> Self {
        Self {
            spot: T::one(),
            strike: T::one(),
            maturity: T::one(),
            rate: T::zero(),
            convenience_yield: T::zero(),
            mean_reversion: T::from_f64(1.0),
            long_run_mean: T::zero(),
            volatility: T::from_f64(0.2),
            jump_intensity: T::zero(),
            jump_mean: T::zero(),
            jump_volatility: T::zero(),
            is_call: true,
            cos_terms: 128,
            truncation_width: T::from_f64(10.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevyCarmaCosReport<T: Real = f64> {
    pub price: T,
    pub forward: T,
    pub characteristic_at_zero: T,
    pub truncation_lower: T,
    pub truncation_upper: T,
    pub cos_terms_used: usize,
    pub martingale_error: T,
}

/// Price a European option on a detrended OU + martingale-compensated compound-Gaussian
/// jump log-spot process using the Fang–Oosterlee (2008) COS Fourier expansion:
///
/// $$\ln S_T = (r - y) T + e^{-\kappa T}\ln S_0 + (1 - e^{-\kappa T})\theta
///   + \int_0^T e^{-\kappa(T-s)}\sigma\,dW_s + \sum_{k=1}^{N_T} J_k - \omega_J T,$$
///
/// where $J_k \sim \mathcal{N}(\mu_J, \sigma_J^2)$ and
/// $\omega_J = \lambda (e^{\mu_J + \frac{1}{2}\sigma_J^2} - 1)$ ensures
/// $\phi_{\ln S_T}(-i) = \mathbb{E}\[S_T\] = F$ identically.
///
/// The Put is priced on $[a, 0]$ (where $e^y \le 1$ prevents exponential overflow)
/// and the Call is recovered via exact put-call parity $C = P + e^{-rT}(F - K)$.
pub fn try_price_levy_carma_cos<T: Real>(
    spec: &LevyCarmaCosSpec<T>,
) -> Result<LevyCarmaCosReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if ![
            spec.spot,
            spec.strike,
            spec.maturity,
            spec.rate,
            spec.convenience_yield,
            spec.mean_reversion,
            spec.long_run_mean,
            spec.volatility,
            spec.jump_intensity,
            spec.jump_mean,
            spec.jump_volatility,
            spec.truncation_width,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.maturity.val() < 0.0
            || spec.mean_reversion.val() < 0.0
            || spec.volatility.val() < 0.0
            || spec.jump_intensity.val() < 0.0
            || spec.jump_volatility.val() < 0.0
        {
            return Err(LevyCarmaStorageError::InvalidInput(
                "positive finite market/model inputs required",
            ));
        }

        let t = spec.maturity;
        let kt = spec.mean_reversion * t;
        let one_minus_decay = kt * decay_ratio(kt);
        let variance = spec.volatility * spec.volatility * t * decay_ratio(kt * 2.0);
        let sig_j2 = spec.jump_volatility * spec.jump_volatility;
        let jump_exp_m1 = (spec.jump_mean + sig_j2 * 0.5).exp_m1();
        let compensator = spec.jump_intensity * jump_exp_m1;
        if !compensator.all_lanes_finite() {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite jump compensator",
            ));
        }

        let log_spot = spec.spot.ln();
        let log_forward = log_spot
            + (spec.rate - spec.convenience_yield) * t
            + (spec.long_run_mean - log_spot) * one_minus_decay
            + variance * 0.5;
        let forward = log_forward.exp();
        let df = (-spec.rate * t).exp();

        // Drift of X_T = ln(S_T) prior to zero-mean Gaussian OU and uncompensated Poisson jumps.
        let lam_t = spec.jump_intensity * t;
        let mu_0 = log_forward - variance * 0.5 - compensator * t;

        // Genuine characteristic function evaluations at u = 0 and u = -i.
        let phi_real_at = |u: T, shift: T| -> (T, T) {
            let u2 = u * u;
            let (j_re, j_im) = if lam_t.val() == 0.0 && !lam_t.has_nonzero_derivative_lanes() {
                (T::zero(), T::zero())
            } else {
                let jr = (-u2 * sig_j2 * 0.5).exp();
                let u_mj = u * spec.jump_mean;
                (jr * u_mj.cos() - T::one(), jr * u_mj.sin())
            };
            let log_re = -u2 * variance * 0.5 + lam_t * j_re;
            let log_im = u * shift + lam_t * j_im;
            (log_re, log_im)
        };

        let (re0, im0) = phi_real_at(T::zero(), mu_0);
        let characteristic_at_zero = re0.exp() * im0.cos();

        let phi_neg_i = (mu_0 + variance * 0.5 + lam_t * jump_exp_m1).exp();
        let martingale_error = (phi_neg_i - forward).abs() / forward;

        let n = spec.cos_terms.clamp(8, 4096);
        let width_l = spec.truncation_width.abs().max_val(T::from_f64(4.0));

        // Cumulants of log-moneyness Y = ln(S_T / K).
        let log_strike = spec.strike.ln();
        let mu_y = mu_0 - log_strike;
        let c1 = mu_y + lam_t * spec.jump_mean;
        let mu_j2 = spec.jump_mean * spec.jump_mean;
        let c2 = variance + lam_t * (mu_j2 + sig_j2);
        let c4 = lam_t * (mu_j2 * mu_j2 + mu_j2 * sig_j2 * 6.0 + sig_j2 * sig_j2 * 3.0);

        if t.val() == 0.0 || c2.val() <= 1e-30 {
            let put_price = (df * (spec.strike - forward)).max_val(T::zero());
            let call_price = (df * (forward - spec.strike)).max_val(T::zero());
            let price = if spec.is_call { call_price } else { put_price };
            if ![price, forward, characteristic_at_zero, martingale_error]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(LevyCarmaStorageError::SolverFailed(
                    "non-finite deterministic COS valuation",
                ));
            }
            return Ok(LevyCarmaCosReport {
                price,
                forward,
                characteristic_at_zero,
                truncation_lower: c1,
                truncation_upper: c1,
                cos_terms_used: n,
                martingale_error,
            });
        }

        let sqrt_c4 = if c4.val() > 1e-30 {
            c4.sqrt()
        } else {
            T::zero()
        };
        let half_box = width_l * (c2 + sqrt_c4).sqrt();
        let a = c1 - half_box;
        let b = c1 + half_box;

        let (put_price, call_price) = if a.val() >= 0.0 {
            (T::zero(), (df * (forward - spec.strike)).max_val(T::zero()))
        } else if b.val() <= 0.0 {
            ((df * (spec.strike - forward)).max_val(T::zero()), T::zero())
        } else {
            let b_minus_a = b - a;
            let two_over_ba = T::from_f64(2.0) / b_minus_a;
            let exp_a = a.exp();
            let shift_y = mu_y - a;

            // k = 0 term (halved in COS expansion):
            // psi_0(a, 0) - chi_0(a, 0) = (-a) - (1 - exp(a)) = exp_m1(a) - a.
            let v_0 = two_over_ba * spec.strike * (a.exp_m1() - a);
            let (re_zero, im_zero) = phi_real_at(T::zero(), shift_y);
            let mut cos_sum = (re_zero.exp() * im_zero.cos()) * v_0 * 0.5;

            for k in 1..n {
                let u = T::from_f64(k as f64 * PI) / b_minus_a;
                let (log_re, log_im) = phi_real_at(u, shift_y);
                if log_re.val() < -700.0 {
                    continue;
                }
                let re_phi = log_re.exp() * log_im.cos();
                let ua = -u * a;
                let sin_ua = ua.sin();
                let cos_ua = ua.cos();
                let chi_k = (cos_ua - exp_a + u * sin_ua) / (T::one() + u * u);
                let psi_k = sin_ua / u;
                let v_k = two_over_ba * spec.strike * (psi_k - chi_k);
                cos_sum += re_phi * v_k;
            }

            let put_raw = df * cos_sum;
            let put = put_raw.max_val(T::zero());
            let call = (put + df * (forward - spec.strike)).max_val(T::zero());
            (put, call)
        };

        let price = if spec.is_call { call_price } else { put_price };
        if ![
            price,
            forward,
            characteristic_at_zero,
            a,
            b,
            martingale_error,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite COS valuation",
            ));
        }

        Ok(LevyCarmaCosReport {
            price,
            forward,
            characteristic_at_zero,
            truncation_lower: a,
            truncation_upper: b,
            cos_terms_used: n,
            martingale_error,
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrimalDualBessStorageSpec<T: Real = f64> {
    /// Non-negative settlement times, one per price. Grid-side power
    /// and renewable generation apply over the preceding elapsed interval.
    pub decision_times: Vec<T>,
    pub prices: Vec<T>,
    pub initial_soc: T,
    pub min_soc: T,
    pub max_soc: T,
    pub max_charge: T,
    pub max_discharge: T,
    pub charge_efficiency: T,
    pub discharge_efficiency: T,
    pub degradation_cost: T,
    pub discount_rate: T,
    pub soc_grid_points: usize,
    /// Optional generation for a prefix of the dates. Omitted entries are zero.
    pub renewable_generation: Vec<T>,
    /// Reserve credits are 0.01 cash per unit on each specified date.
    pub reserve_capacity: Vec<T>,
}

impl<T: Real> Default for PrimalDualBessStorageSpec<T> {
    fn default() -> Self {
        Self {
            decision_times: Vec::new(),
            prices: Vec::new(),
            initial_soc: T::zero(),
            min_soc: T::zero(),
            max_soc: T::one(),
            max_charge: T::one(),
            max_discharge: T::one(),
            charge_efficiency: T::from_f64(0.95),
            discharge_efficiency: T::from_f64(0.95),
            degradation_cost: T::zero(),
            discount_rate: T::zero(),
            soc_grid_points: 64,
            renewable_generation: Vec::new(),
            reserve_capacity: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrimalDualBessStorageReport<T: Real = f64> {
    pub value: T,
    pub lower_bound: T,
    pub upper_bound: T,
    pub duality_gap: T,
    /// Centered continuation slopes, including infinite boundary sentinels.
    pub water_values: Vec<T>,
    pub charge_policy: Vec<T>,
    pub discharge_policy: Vec<T>,
    pub regimes: Vec<u8>,
    pub terminal_soc: T,
}

// Use the same allocation budget as the other power models.
fn workspace<T>(count: usize) -> Result<(), LevyCarmaStorageError> {
    crate::power_spike_processes::check_power_workspace(count.saturating_mul(size_of::<T>()))
        .map_err(|_| LevyCarmaStorageError::InvalidInput("storage workspace exceeds 256 MiB"))
}

/// Physical inventory changes and cash per unit of inventory, before discount.
#[derive(Clone, Copy)]
struct TradingStep<T> {
    charge: T,
    discharge: T,
    buy: T,
    sell: T,
}

impl<T: Real> TradingStep<T> {
    fn cash(self, change: T) -> T {
        if change.val() == 0. && !change.has_nonzero_derivative_lanes() {
            T::zero()
        } else if change.val() >= 0. {
            -self.buy * change
        } else {
            -self.sell * change
        }
    }
}

/// A piecewise-linear inventory value on strictly increasing knots.
#[derive(Clone, Debug)]
struct PwlValue<T: Real> {
    xs: Vec<T>,
    vs: Vec<T>,
}

impl<T: Real> PwlValue<T> {
    fn constant_zero(min: T, max: T) -> Self {
        Self {
            xs: vec![min, max],
            vs: vec![T::zero(), T::zero()],
        }
    }

    fn max_soc(&self) -> T {
        *self.xs.last().unwrap()
    }

    fn eval(&self, x: T) -> T {
        let hi = self.xs.partition_point(|p| p.val() <= x.val());
        if hi == 0 {
            self.vs[0]
        } else if hi == self.xs.len() {
            self.vs[hi - 1]
        } else {
            let lo = hi - 1;
            let alpha = (x - self.xs[lo]) / (self.xs[hi] - self.xs[lo]);
            self.vs[lo] + (self.vs[hi] - self.vs[lo]) * alpha
        }
    }

    fn water_value(&self, inventory: T, width: T) -> T {
        let lo = (inventory - width).max_val(self.xs[0]);
        let hi = (inventory + width).min_val(self.max_soc());
        if hi > lo {
            (self.eval(hi) - self.eval(lo)) / (hi - lo)
        } else {
            T::zero()
        }
    }

    fn slope(&self, i: usize) -> T {
        (self.vs[i + 1] - self.vs[i]) / (self.xs[i + 1] - self.xs[i])
    }

    // Maximize each affine-adjusted continuation directly. A rounded
    // slope on two nearly identical knots can give a false first crossing.
    // Keep the outermost targets and prefer charging on ties.
    fn targets(&self, step: TradingStep<T>) -> (T, T) {
        let gain = |i: usize, j: usize, price: T| {
            (self.vs[i].val() - self.vs[j].val())
                - price.val() * (self.xs[i].val() - self.xs[j].val())
        };
        let (mut c, mut d) = (0, 0);
        for i in 1..self.xs.len() {
            if gain(i, c, step.buy) >= 0. {
                c = i;
            }
            if gain(i, d, step.sell) > 0. {
                d = i;
            }
        }
        (self.xs[c], self.xs[d])
    }

    fn choose(&self, e: T, step: TradingStep<T>, targets: Option<(T, T)>) -> (T, T, T) {
        let eval = |target: T| {
            // Keep the rate-limited energy itself, even when adding it to
            // the state would round back to the same inventory.
            let requested = target - e;
            let (delta, next) = if requested > step.charge {
                (step.charge, e + step.charge)
            } else if requested < -step.discharge {
                (-step.discharge, e - step.discharge)
            } else {
                let limit = if requested.val() > 0. {
                    step.charge
                } else {
                    -step.discharge
                };
                let change = if requested.val() != 0. && e.val() + limit.val() == target.val() {
                    requested + (limit.val() - requested.val())
                } else {
                    requested
                };
                (change, target)
            };
            (step.cash(delta) + self.eval(next), next, delta)
        };
        if let Some((charge, sell)) = targets {
            let c = eval(charge.max_val(e));
            let d = eval(sell.min_val(e));
            return if c.0.val() >= d.0.val() { c } else { d };
        }

        // Without concavity the optimum is at rest, a rate limit or a reachable knot.
        let mut best = eval(e);
        let (lo, hi) = (e.val() - step.discharge.val(), e.val() + step.charge.val());
        for x in [self.xs[0], self.max_soc()].into_iter().chain(
            self.xs
                .iter()
                .copied()
                .filter(|x| x.val() > lo && x.val() < hi),
        ) {
            let candidate = eval(x);
            if candidate.0 > best.0 {
                best = candidate;
            }
        }
        best
    }

    fn shifted_knots(&self, charge: T, discharge: T) -> Vec<T> {
        let mut xs = self.xs.clone();
        let min = self.xs[0];
        let max = self.max_soc();
        for &x in &self.xs {
            for y in [shifted(x, -charge), shifted(x, discharge)] {
                if y > min && y < max {
                    xs.push(y);
                }
            }
        }
        xs.sort_by(|x, y| x.val().total_cmp(&y.val()));
        xs.dedup_by(|a, b| a.val() == b.val());
        xs
    }

    // On [a,b] between shifted knots each feasible choice is affine in
    // opening energy. All fixed targets on each side have the same slope,
    // leaving at most five lines including rest and the two rate limits.
    fn crossings(&self, [a, b]: [T; 2], step: TradingStep<T>, out: &mut Vec<T>) {
        let mut lines = [(T::zero(), T::zero()); 5];
        lines[0] = (self.eval(a), self.eval(b));
        let mut n = 1;
        let tol = (self.max_soc().val() - self.xs[0].val()) * (4. * f64::EPSILON);
        for (limit, price) in [(step.charge, step.buy), (-step.discharge, step.sell)] {
            if limit.val() == 0. {
                continue;
            }
            if a.val() + limit.val() >= self.xs[0].val() - tol
                && b.val() + limit.val() <= self.max_soc().val() + tol
            {
                let cash = -price * limit;
                lines[n] = (self.eval(a + limit) + cash, self.eval(b + limit) + cash);
                n += 1;
            }
            let (lo, hi) = if limit.val() > 0. {
                (b.val(), a.val() + limit.val())
            } else {
                (b.val() + limit.val(), a.val())
            };
            let mut best = None;
            let mut idx = self.xs.partition_point(|x| x.val() < lo - tol);
            while idx < self.xs.len() && self.xs[idx].val() <= hi + tol {
                let v = self.vs[idx] + price * (a - self.xs[idx]);
                if best.is_none_or(|(l, _)| v > l) {
                    best = Some((v, self.vs[idx] + price * (b - self.xs[idx])));
                }
                idx += 1;
            }
            if let Some(line) = best {
                lines[n] = line;
                n += 1;
            }
        }

        // Follow the upper envelope. Only a higher right endpoint can
        // overtake the current line. The first intersection is a new knot.
        let lines = &lines[..n];
        let mut left = lines[0];
        for &line in lines {
            if line.0 > left.0 || (line.0 == left.0 && line.1 > left.1) {
                left = line;
            }
        }
        loop {
            let mut t = T::one();
            let mut next = left;
            for &line in lines {
                if line.1 > left.1 && line.0 <= left.0 {
                    let dl = left.0 - line.0;
                    let dr = line.1 - left.1;
                    let cross = dl / (dl + dr);
                    if cross < t {
                        t = cross;
                        next = line;
                    }
                }
            }
            if t.val() >= 1. {
                break;
            }
            let knot = a + (b - a) * t;
            if knot > a && knot < b {
                out.push(knot);
            }
            left = next;
        }
    }

    fn rollback(
        &self,
        step: TradingStep<T>,
        df: T,
        concave: bool,
    ) -> Result<(Self, bool), LevyCarmaStorageError> {
        if self.xs.len() > 4096 {
            return Err(LevyCarmaStorageError::SolverFailed(
                "storage continuation exceeds 4096 knots",
            ));
        }
        let concave_step = concave && step.sell <= step.buy;
        let targets = concave.then(|| self.targets(step));
        let mut xs = if concave_step {
            let (charge, discharge) = targets.unwrap();
            let mut xs = vec![self.xs[0], self.max_soc(), charge, discharge];
            for &x in &self.xs {
                if x <= charge {
                    let y = shifted(x, -step.charge);
                    if y > self.xs[0] {
                        xs.push(y);
                    }
                }
                if x >= charge && x <= discharge {
                    xs.push(x);
                }
                if x >= discharge {
                    let y = shifted(x, step.discharge);
                    if y < self.max_soc() {
                        xs.push(y);
                    }
                }
            }
            xs
        } else {
            let mut xs = self.shifted_knots(step.charge, step.discharge);
            let len = xs.len();
            for i in 1..len {
                self.crossings([xs[i - 1], xs[i]], step, &mut xs);
            }
            xs
        };
        xs.sort_by(|a, b| a.val().total_cmp(&b.val()));
        xs.dedup_by(|a, b| a.val() == b.val());

        let mut result = Self {
            xs: Vec::with_capacity(xs.len()),
            vs: Vec::with_capacity(xs.len()),
        };
        for x in xs {
            let v = df * self.choose(x, step, targets).0;
            if !v.all_lanes_finite() {
                return Err(LevyCarmaStorageError::SolverFailed(
                    "non-finite storage continuation",
                ));
            }
            // Discard redundant collinear points, retaining genuine changes in slope.
            while result.xs.len() >= 2 {
                let i = result.xs.len() - 1;
                let x0 = result.xs[i - 1].val();
                let (v0, v1) = (result.vs[i - 1].val(), result.vs[i].val());
                let alpha = (result.xs[i].val() - x0) / (x.val() - x0);
                let predicted = (v.val() - v0).mul_add(alpha, v0);
                let scale = v0.abs().max(v1.abs()).max(v.val().abs());
                if (predicted - v1).abs() > 8. * f64::EPSILON * scale {
                    break;
                }
                result.xs.pop();
                result.vs.pop();
            }
            result.xs.push(x);
            result.vs.push(v);
        }
        let is_concave = concave_step
            || (1..result.xs.len() - 1).all(|i| {
                let slope = |k: usize| {
                    (result.vs[k + 1].val() - result.vs[k].val())
                        / (result.xs[k + 1].val() - result.xs[k].val())
                };
                slope(i - 1) >= slope(i)
            });
        Ok((result, is_concave))
    }
}

fn elapsed<T: Real>(times: &[T], step: usize) -> T {
    if step == 0 {
        times[0]
    } else {
        times[step] - times[step - 1]
    }
}

// A kink that rounds onto its parent must still separate the
// bound from the first interior floating-point inventory level.
fn shifted<T: Real>(x: T, delta: T) -> T {
    let y = x + delta;
    if y != x || delta.val() == 0. {
        return y;
    }
    let neighbor = if delta.val() > 0. {
        x.val().next_up()
    } else {
        x.val().next_down()
    };
    y + (neighbor - y.val())
}

/// Solve the deterministic five-regime BESS/storage optimization problem.
/// Uses exact piecewise-linear envelopes, including switches between charging
/// and discharging when negative prices cross the effective bid and ask.
///
/// - Preserves exact `<T: Real>` derivatives with respect to efficiencies, charge/discharge
///   rate limits, capacity bounds, prices, degradation cost, and discount rate.
/// - Credits renewable generation and reserve capacity consistently across charge, idle,
///   and discharge actions.
/// - Reports the forward policy and terminal state. The interval spans
///   the Bellman and rollout values, which agree up to rounding.
pub fn solve_primal_dual_bess_storage<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| solve_dispatch(spec, None))
}

fn solve_dispatch<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
    opening_water: Option<&mut T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    let n = spec.decision_times.len();
    if n == 0
        || n != spec.prices.len()
        || spec.renewable_generation.len() > n
        || spec.reserve_capacity.len() > n
        || spec.decision_times[0].val() < 0.
        || spec.max_soc <= spec.min_soc
        || spec.initial_soc < spec.min_soc
        || spec.initial_soc > spec.max_soc
        || spec.soc_grid_points < 2
        || spec.decision_times.iter().any(|x| !x.all_lanes_finite())
        || spec.decision_times.windows(2).any(|w| w[1] < w[0])
        || spec.prices.iter().any(|x| !x.all_lanes_finite())
        || spec
            .renewable_generation
            .iter()
            .any(|x| !x.all_lanes_finite())
        || spec.reserve_capacity.iter().any(|x| !x.all_lanes_finite())
        || ![
            spec.initial_soc,
            spec.min_soc,
            spec.max_soc,
            spec.max_charge,
            spec.max_discharge,
            spec.charge_efficiency,
            spec.discharge_efficiency,
            spec.degradation_cost,
            spec.discount_rate,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        || spec.max_charge.val() < 0.0
        || spec.max_discharge.val() < 0.0
        || spec.degradation_cost.val() < 0.0
    {
        return Err(LevyCarmaStorageError::InvalidInput(
            "non-empty schedule and valid SOC bounds required",
        ));
    }
    if spec.charge_efficiency.val() <= 0.0
        || spec.charge_efficiency.val() > 1.0
        || spec.discharge_efficiency.val() <= 0.0
        || spec.discharge_efficiency.val() > 1.0
    {
        return Err(LevyCarmaStorageError::InvalidInput(
            "efficiencies must lie in (0,1]",
        ));
    }

    let g = spec.soc_grid_points;
    let cells = n.saturating_mul(g);
    let mut workspace_count = cells.saturating_add(n.saturating_mul(12));
    workspace::<T>(workspace_count)?;
    let de_grid = (spec.max_soc - spec.min_soc) / T::from_f64((g - 1) as f64);
    if !de_grid.all_lanes_finite() || de_grid.val() <= 0. {
        return Err(LevyCarmaStorageError::InvalidInput(
            "unrepresentable SOC grid",
        ));
    }

    let steps: Vec<_> = (0..n)
        .map(|step| {
            let dt = elapsed(&spec.decision_times, step);
            let df = (-spec.discount_rate * dt).exp();
            let price = spec.prices[step];
            let renewable = spec
                .renewable_generation
                .get(step)
                .copied()
                .unwrap_or_else(T::zero);
            let reserve = spec
                .reserve_capacity
                .get(step)
                .copied()
                .unwrap_or_else(T::zero);
            let exo = renewable * price * dt + reserve * T::from_f64(0.01);
            let de_c = spec.max_charge * spec.charge_efficiency * dt;
            let de_d = mul_ratio(dt, spec.max_discharge, spec.discharge_efficiency);
            let m_c = (price + spec.degradation_cost) / spec.charge_efficiency;
            let m_d = spec.discharge_efficiency * (price - spec.degradation_cost);
            (
                dt,
                df,
                TradingStep {
                    charge: de_c,
                    discharge: de_d,
                    buy: m_c,
                    sell: m_d,
                },
                exo,
            )
        })
        .collect();

    // Backward exact piecewise-linear Bellman rollback.
    let mut continuations = Vec::with_capacity(n);
    let mut water = vec![T::zero(); cells];
    let mut next_val = PwlValue::constant_zero(spec.min_soc, spec.max_soc);
    let mut next_concave = true;
    let mut independent_cash = T::zero();

    for step in (0..n).rev() {
        let (_, df, trade, exo) = steps[step];

        // External credits are independent of every decision. Adding them to
        // the surface can erase marginal inventory values through rounding.
        independent_cash = df * (exo + independent_cash);

        // Store continuation value function V_{step+1} and water values on the SOC grid.
        for j in 0..g {
            water[step * g + j] = if j == 0 {
                T::from_f64(f64::INFINITY)
            } else if j + 1 == g {
                T::from_f64(f64::NEG_INFINITY)
            } else {
                let e_lo = spec.min_soc + de_grid * T::from_f64((j - 1) as f64);
                let e_hi = spec.min_soc + de_grid * T::from_f64((j + 1) as f64);
                (next_val.eval(e_hi) - next_val.eval(e_lo)) / (de_grid * 2.0)
            };
        }
        let (curr_val, curr_concave) = next_val.rollback(trade, df, next_concave)?;
        workspace_count = workspace_count.saturating_add(
            next_val
                .xs
                .capacity()
                .saturating_add(next_val.vs.capacity()),
        );
        workspace::<T>(workspace_count)?;
        continuations.push((next_val, next_concave));
        next_val = curr_val;
        next_concave = curr_concave;
    }

    let init_soc = spec.initial_soc;
    let bellman_value = next_val.eval(init_soc) + independent_cash;

    if let Some(result) = opening_water {
        *result = continuations
            .last()
            .unwrap()
            .0
            .water_value(init_soc, de_grid);
        if !result.all_lanes_finite() {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite marginal value",
            ));
        }
    }

    // Exact forward rollout from `initial_soc` to obtain optimal policies, regimes,
    // terminal SOC, and certified feasible primal value.
    let mut soc = init_soc;
    let mut policy_c = Vec::with_capacity(n);
    let mut policy_d = Vec::with_capacity(n);
    let mut regimes = Vec::with_capacity(n);
    let mut cum_df = T::one();
    let mut primal_rollout = T::zero();
    let soc_tol = 1e-11 * (spec.max_soc.val() - spec.min_soc.val());

    for ((dt, df, trade, _), (next, concave)) in
        steps.into_iter().zip(continuations.into_iter().rev())
    {
        cum_df *= df;
        let targets = concave.then(|| next.targets(trade));
        let (_, next_soc, delta) = next.choose(soc, trade, targets);

        let (c_rate, d_rate, regime) = if delta.val() > 0. {
            let c = delta / (spec.charge_efficiency * dt);
            let full = (c.val() - spec.max_charge.val()).abs() <= 1e-9 * spec.max_charge.val()
                || (spec.max_soc.val() - next_soc.val()).abs() <= soc_tol;
            (c, T::zero(), if full { 2 } else { 1 })
        } else if delta.val() < 0. {
            let d = mul_ratio(-delta, spec.discharge_efficiency, dt);
            let full = (d.val() - spec.max_discharge.val()).abs()
                <= 1e-9 * spec.max_discharge.val()
                || (next_soc.val() - spec.min_soc.val()).abs() <= soc_tol;
            (T::zero(), d, if full { 4 } else { 3 })
        } else {
            (T::zero(), T::zero(), 0)
        };

        primal_rollout += cum_df * trade.cash(delta);
        policy_c.push(c_rate);
        policy_d.push(d_rate);
        regimes.push(regime);
        soc = next_soc;
    }

    primal_rollout += independent_cash;
    let lower = primal_rollout.min_val(bellman_value);
    let upper = primal_rollout.max_val(bellman_value);
    let duality_gap = (upper - lower).max_val(T::zero());
    let interior_water_finite =
        (0..n).all(|step| (1..g.saturating_sub(1)).all(|j| water[step * g + j].all_lanes_finite()));
    if ![bellman_value, lower, upper, duality_gap, soc]
        .iter()
        .all(|x| x.all_lanes_finite())
        || policy_c.iter().any(|x| !x.all_lanes_finite())
        || policy_d.iter().any(|x| !x.all_lanes_finite())
        || !interior_water_finite
    {
        return Err(LevyCarmaStorageError::SolverFailed(
            "non-finite storage valuation",
        ));
    }

    Ok(PrimalDualBessStorageReport {
        value: bellman_value,
        lower_bound: lower,
        upper_bound: upper,
        duality_gap,
        water_values: water,
        charge_policy: policy_c,
        discharge_policy: policy_d,
        regimes,
        terminal_soc: soc,
    })
}

/// Specification for stochastic Brown–Smith–Sun primal-dual martingale BESS/storage SDP
/// over an OU + compound-Gaussian jump log-price process.
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticBessStorageSpec<T: Real = f64> {
    pub decision_times: Vec<T>,
    pub initial_price: T,
    pub mean_reversion: T,
    pub long_run_log_price: T,
    pub volatility: T,
    pub jump_intensity: T,
    pub jump_mean: T,
    pub jump_volatility: T,
    pub initial_soc: T,
    pub min_soc: T,
    pub max_soc: T,
    pub max_charge: T,
    pub max_discharge: T,
    pub charge_efficiency: T,
    pub discharge_efficiency: T,
    pub degradation_cost: T,
    pub discount_rate: T,
    pub soc_grid_points: usize,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub basis_degree: usize,
    pub seed: u64,
}

impl<T: Real> Default for StochasticBessStorageSpec<T> {
    fn default() -> Self {
        Self {
            decision_times: vec![
                T::from_f64(0.25),
                T::from_f64(0.5),
                T::from_f64(0.75),
                T::from_f64(1.0),
            ],
            initial_price: T::from_f64(50.0),
            mean_reversion: T::from_f64(2.0),
            long_run_log_price: T::from_f64(50.0_f64.ln()),
            volatility: T::from_f64(0.35),
            jump_intensity: T::zero(),
            jump_mean: T::zero(),
            jump_volatility: T::zero(),
            initial_soc: T::from_f64(5.0),
            min_soc: T::zero(),
            max_soc: T::from_f64(10.0),
            max_charge: T::from_f64(2.0),
            max_discharge: T::from_f64(2.0),
            charge_efficiency: T::from_f64(0.95),
            discharge_efficiency: T::from_f64(0.95),
            degradation_cost: T::zero(),
            discount_rate: T::zero(),
            soc_grid_points: 25,
            training_paths: 256,
            evaluation_paths: 256,
            basis_degree: 3,
            seed: 0xBE55_5D90_u64,
        }
    }
}

/// Estimated primal-dual bounds and antithetic sampling errors for [`solve_stochastic_primal_dual_bess_storage`].
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticBessStorageReport<T: Real = f64> {
    pub value: T,
    pub lower_bound: T,
    pub upper_bound: T,
    pub duality_gap: T,
    pub lower_bound_std_err: T,
    pub upper_bound_std_err: T,
    pub expected_terminal_soc: T,
    /// Centered slope of the first continuation at the initial price
    /// and inventory. Clip the one-cell stencil at the physical limits.
    pub water_value_at_initial_soc: T,
}

/// Keep the original Philox draws through arrival 32. Conditional on the
/// time of that arrival the remaining count is independent Poisson. Invert
/// its CDF with the next draw, staying within the same 64-counter block.
fn sample_poisson(
    rng: &PhiloxRng,
    path_id: u64,
    step: u32,
    lambda: f64,
) -> Result<usize, LevyCarmaStorageError> {
    if lambda <= 0. {
        return Ok(0);
    }
    let draw = |sub| rng.uniform4(path_id, step.wrapping_mul(64).wrapping_add(sub))[0].max(1e-16);
    let cutoff = (-lambda).exp();
    let mut p = 1.;
    for k in 0..32 {
        p *= draw(k);
        if p <= cutoff {
            return Ok(k as usize);
        }
    }
    let remaining = (lambda + p.ln()).max(0.);
    let u = draw(32);
    let (mut lo, mut hi) = (
        0,
        (remaining + 12. * remaining.sqrt() + 32.).ceil() as usize,
    );
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let cdf = ql_math::poisson_cdf(k as u64, remaining);
        if !cdf.is_finite() {
            return Err(LevyCarmaStorageError::SolverFailed(
                "Poisson inversion failed",
            ));
        }
        if u <= cdf {
            hi = k;
        } else {
            lo = k + 1;
        }
    }
    Ok(32 + lo)
}

/// Cover both the probability mass and the exponentially tilted mass
/// governing the first moment of the lognormal spot. Chernoff tails are
/// below binary64 precision. Keep the existing window for small means.
fn jump_weights<T: Real>(
    lambda: T,
    mark_log_mean: f64,
) -> Result<Vec<(usize, T)>, LevyCarmaStorageError> {
    if lambda.val() == 0. && !lambda.has_nonzero_derivative_lanes() {
        return Ok(vec![(0, T::one())]);
    }
    let rate = lambda.val();
    let tilted = if rate == 0. {
        0.
    } else {
        (rate.ln() + mark_log_mean).exp()
    };
    let upper = rate.max(tilted);
    let lower = rate.min(tilted);
    if !tilted.is_finite() || upper >= 2_f64.powi(52) {
        return Err(LevyCarmaStorageError::SolverFailed(
            "unrepresentable Poisson support",
        ));
    }
    let (start, end) = if upper <= 4. {
        (0, 32)
    } else {
        (
            (lower - 10. * lower.sqrt()).max(0.).floor() as usize,
            (upper + 10. * upper.sqrt() + 32.).ceil() as usize,
        )
    };
    workspace::<Component<T>>(end - start + 1)?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(end - start + 1)
        .map_err(|_| LevyCarmaStorageError::SolverFailed("Poisson support too large"))?;
    let mut total = T::zero();
    for k in start..=end {
        let mass = ql_math::poisson_pmf(k as u64, lambda);
        total += mass;
        weights.push((k, mass));
    }
    if total.val() <= 0. || !total.all_lanes_finite() {
        return Err(LevyCarmaStorageError::SolverFailed(
            "Poisson normalization failed",
        ));
    }
    for (_, w) in &mut weights {
        *w /= total;
    }
    Ok(weights)
}

/// A one-step integral of the log spot's conditional Gaussian mixture.
/// The observed state only translates the mixture in log space.
#[derive(Clone, Copy)]
struct Component<T> {
    log_forward: T,
    deviation: T,
    mass: T,
}

struct Period<T> {
    df: T,
    base: T,
    phi: T,
    shift: T,
    sigma: T,
    lambda: f64,
    jump_mean: T,
    jump_vol: T,
    components: Vec<Component<T>>,
    charge: T,
    discharge: T,
    eta_c: T,
    eta_d: T,
    cost: T,
}

impl<T: Real> Period<T> {
    fn new(
        spec: &StochasticBessStorageSpec<T>,
        index: usize,
    ) -> Result<Self, LevyCarmaStorageError> {
        let dt = elapsed(&spec.decision_times, index);
        let kdt = spec.mean_reversion * dt;
        let phi = (-kdt).exp();
        // Evolve log returns relative to the initial price to retain small
        // diffusion shocks at a strike equal to that price.
        let shift = (kdt * decay_ratio(kdt)) * (spec.long_run_log_price - spec.initial_price.ln());
        let sigma = if dt.val() == 0. {
            T::zero()
        } else {
            spec.volatility * (dt * decay_ratio(kdt * 2.)).sqrt()
        };
        let lambda = spec.jump_intensity * dt;
        if !lambda.all_lanes_finite() || lambda.val() >= 2_f64.powi(52) {
            return Err(LevyCarmaStorageError::SolverFailed(
                "unrepresentable jump count",
            ));
        }
        let mut components = Vec::new();
        if index > 0 {
            let mark = spec.jump_mean.val() + 0.5 * spec.jump_volatility.val().powi(2);
            for (nj, mass) in jump_weights(lambda, mark)? {
                let dev = if nj == 0 {
                    sigma
                } else {
                    ql_math::correlated_difference_std_dev(
                        sigma,
                        spec.jump_volatility * (nj as f64).sqrt(),
                        T::zero(),
                    )
                };
                let log_forward = spec.jump_mean * (nj as f64) + (dev * 0.5) * dev;
                components.push(Component {
                    log_forward,
                    deviation: dev,
                    mass,
                });
            }
        }
        Ok(Self {
            base: spec.initial_price,
            phi,
            shift,
            sigma,
            lambda: lambda.val(),
            jump_mean: spec.jump_mean,
            jump_vol: spec.jump_volatility,
            components,
            df: (-spec.discount_rate * dt).exp(),
            charge: spec.max_charge * spec.charge_efficiency * dt,
            discharge: mul_ratio(dt, spec.max_discharge, spec.discharge_efficiency),
            eta_c: spec.charge_efficiency,
            eta_d: spec.discharge_efficiency,
            cost: spec.degradation_cost,
        })
    }

    fn frozen(&self) -> Period<f64> {
        Period {
            df: self.df.val(),
            base: self.base.val(),
            phi: self.phi.val(),
            shift: self.shift.val(),
            sigma: self.sigma.val(),
            lambda: self.lambda,
            jump_mean: self.jump_mean.val(),
            jump_vol: self.jump_vol.val(),
            components: self
                .components
                .iter()
                .map(|c| Component {
                    log_forward: c.log_forward.val(),
                    deviation: c.deviation.val(),
                    mass: c.mass.val(),
                })
                .collect(),
            charge: self.charge.val(),
            discharge: self.discharge.val(),
            eta_c: self.eta_c.val(),
            eta_d: self.eta_d.val(),
            cost: self.cost.val(),
        }
    }

    fn price(&self, x: T) -> T {
        if x.val().abs() < 680. {
            self.base * x.exp()
        } else {
            (self.base.ln() + x).exp()
        }
    }

    fn trade(&self, x: T) -> TradingStep<T> {
        let p = self.price(x);
        TradingStep {
            charge: self.charge,
            discharge: self.discharge,
            buy: (p + self.cost) / self.eta_c,
            sell: self.eta_d * forward_gap(self.base, self.cost, x, p),
        }
    }

    fn mean(&self, x: T) -> T {
        self.phi * x + self.shift
    }

    fn draw(
        &self,
        x: T,
        rng: &PhiloxRng,
        path: usize,
        step: usize,
    ) -> Result<T, LevyCarmaStorageError> {
        let sign = if path % 2 == 1 { -1. } else { 1. };
        let id = (path / 2) as u64;
        // The arrival stream begins at counter 65,536. Keep its counters disjoint.
        let normal_id = if step < 32768 { id } else { id | (1 << 63) };
        let normal = |lane| rng.normal4(normal_id, step as u32 * 2 + lane)[0] * sign;
        let nj = sample_poisson(rng, id, step as u32 + 1024, self.lambda)?;
        let jump = if nj > 0 {
            self.jump_mean * (nj as f64) + self.jump_vol * ((nj as f64).sqrt() * normal(1))
        } else {
            T::zero()
        };
        let next = self.mean(x) + self.sigma * normal(0) + jump;
        if !next.all_lanes_finite() || !(self.base.val().ln() + next.val()).exp().is_finite() {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite storage path",
            ));
        }
        Ok(next)
    }

    fn option(&self, mu: T, strike: T, call: bool) -> T {
        self.components.iter().fold(T::zero(), |sum, c| {
            let x = mu + c.log_forward;
            let forward = self.price(x);
            let d = forward_gap(self.base, strike, x, forward);
            sum + c.mass
                * ql_vol::black76_with_difference(forward, strike, d, c.deviation, T::one(), call)
        })
    }

    // At the last decision an incremental unit can only be sold or left
    // unexercised. Retain the exact knot even on a two-point inventory grid.
    fn final_sale(&self, x: T, grid: &[T]) -> PwlValue<T> {
        let min = grid[0];
        let max = grid[grid.len() - 1];
        let mut continuation = PwlValue::constant_zero(min, max);
        if self.discharge.val() > 0. {
            let amount = self.discharge.min_val(max - min);
            let payoff = self.df * self.eta_d * amount * self.option(self.mean(x), self.cost, true);
            continuation.vs[1] = payoff;
            let kink = shifted(min, amount);
            if kink > min && kink < max {
                continuation.xs.insert(1, kink);
                continuation.vs.insert(1, payoff);
            }
        }
        continuation
    }

    // Freeze a concave future value at a forecast known before this draw.
    // On a slope m, charging earns a put on eta_c*m - cost and selling
    // earns a call on m/eta_d + cost. Integrating the centered spreads over
    // feasible inventory gives a conditionally mean-zero BSS penalty.
    fn penalty(&self, mu: T, realized: T, future: &PwlValue<T>) -> PwlValue<T> {
        let spot = self.price(realized);
        let gap = |strike| forward_gap(self.base, strike, realized, spot);
        let mut buy = PwlValue {
            xs: future.xs.clone(),
            vs: vec![T::zero()],
        };
        let mut sell = buy.clone();
        for j in 0..future.xs.len() - 1 {
            let width = future.xs[j + 1] - future.xs[j];
            let m = future.slope(j);
            let buy_strike = m * self.eta_c - self.cost;
            let sell_strike = m / self.eta_d + self.cost;
            let c = if buy_strike.val() > 0. && self.charge.val() > 0. {
                ((-gap(buy_strike)).max_val(T::zero()) - self.option(mu, buy_strike, false))
                    / self.eta_c
            } else {
                T::zero()
            };
            let d = if self.discharge.val() > 0. {
                self.eta_d
                    * (gap(sell_strike).max_val(T::zero()) - self.option(mu, sell_strike, true))
            } else {
                T::zero()
            };
            buy.vs.push(buy.vs[j] + width * c);
            sell.vs.push(sell.vs[j] + width * d);
        }
        let xs = future.shifted_knots(self.charge, self.discharge);
        let vs = xs
            .iter()
            .map(|&e| {
                let c = buy.eval(e + self.charge) - buy.eval(e);
                let d = sell.eval(e) - sell.eval(e - self.discharge);
                self.df * (c + d)
            })
            .collect();
        PwlValue { xs, vs }
    }
}

/// Upper concave hull of reported values, retaining the selected active knots.
fn concave_hull<T: Real>(xs: &[T], ys: &[T]) -> PwlValue<T> {
    let mut hull: Vec<usize> = Vec::with_capacity(xs.len());
    for i in 0..xs.len() {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let s1 = (ys[b].val() - ys[a].val()) / (xs[b].val() - xs[a].val());
            let s2 = (ys[i].val() - ys[b].val()) / (xs[i].val() - xs[b].val());
            if s2 <= s1 {
                break;
            }
            hull.pop();
        }
        hull.push(i);
    }
    PwlValue {
        xs: hull.iter().map(|&j| xs[j]).collect(),
        vs: hull.iter().map(|&j| ys[j]).collect(),
    }
}

fn basis<T: Real>(x: T, mean: f64, scale: f64, degree: usize) -> [T; 5] {
    let z = ((x - mean) / scale)
        .max_val(T::from_f64(-6.))
        .min_val(T::from_f64(6.));
    let mut b = [T::zero(); 5];
    b[0] = T::one();
    for j in 1..=degree {
        b[j] = b[j - 1] * z;
    }
    b
}

struct StepContinuationModel {
    mean: f64,
    scale: f64,
    coeffs: DMatrix<f64>,
}

impl StepContinuationModel {
    fn fit(
        step: usize,
        paths: &[Vec<f64>],
        values: &[Vec<f64>],
        degree: usize,
    ) -> Result<Self, LevyCarmaStorageError> {
        let count = paths.len() as f64;
        let mean = paths.iter().map(|path| path[step]).sum::<f64>() / count;
        let deviation = (paths
            .iter()
            .map(|path| (path[step] - mean).powi(2))
            .sum::<f64>()
            / count)
            .sqrt();
        let scale = if deviation > 0. { deviation } else { 1. };
        let k = degree + 1;
        let mut ata = DMatrix::<f64>::zeros(k, k);
        let mut aty = DMatrix::<f64>::zeros(k, values[0].len());
        for (path, y) in paths.iter().zip(values) {
            let b = basis(path[step], mean, scale, degree);
            for i in 0..k {
                for j in 0..=i {
                    ata[(i, j)] += b[i] * b[j];
                }
                for (j, &target) in y.iter().enumerate() {
                    aty[(i, j)] += b[i] * target;
                }
            }
        }
        for i in 0..k {
            ata[(i, i)] += 1e-8 * count;
        }
        let chol = ata.cholesky().ok_or(LevyCarmaStorageError::SolverFailed(
            "singular LSMC regression matrix",
        ))?;
        let coeffs = chol.solve(&aty);
        if coeffs.iter().any(|x| !x.is_finite()) {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite LSMC continuation",
            ));
        }
        Ok(Self {
            mean,
            scale,
            coeffs,
        })
    }

    fn eval<T: Real>(&self, x: T, xs: &[T]) -> PwlValue<T> {
        let k = self.coeffs.nrows();
        let b = basis(x, self.mean, self.scale, k - 1);
        let ys: Vec<_> = self
            .coeffs
            .column_iter()
            .map(|col| {
                col.iter()
                    .enumerate()
                    .fold(T::zero(), |v, (j, &a)| v + b[j] * a)
            })
            .collect();
        concave_hull(xs, &ys)
    }
}

fn continuation<T: Real>(
    step: usize,
    x: T,
    grid: &[T],
    periods: &[Period<T>],
    models: &[Option<StepContinuationModel>],
) -> PwlValue<T> {
    if step + 1 == periods.len() {
        PwlValue::constant_zero(grid[0], grid[grid.len() - 1])
    } else if step + 2 == periods.len() {
        periods[step + 1].final_sale(x, grid)
    } else {
        models[step].as_ref().unwrap().eval(x, grid)
    }
}

/// Estimates lower and upper storage values under OU log prices with
/// independent compound Gaussian jumps at the end of each interval.
///
/// The forward policy uses independently fitted continuation surfaces.
/// The last sale and its conditional value are analytic. Earlier decisions
/// use a Brown–Smith–Sun (2010, Proposition 2.2) martingale penalty, centered
/// with Black options conditional on the Poisson count. A concave majorant
/// of the penalized continuation bounds the perfect-information rollback.
///
/// The interval bounds the optimum in expectation, up to numerical errors
/// in the Poisson mixture and rollback. Sampling errors are reported separately.
/// Pathwise risk holds the fitted coefficients and sampled jump counts fixed.
pub fn solve_stochastic_primal_dual_bess_storage<T: Real>(
    spec: &StochasticBessStorageSpec<T>,
) -> Result<StochasticBessStorageReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = spec.decision_times.len();
        if n == 0
            || spec.decision_times.iter().any(|x| !x.all_lanes_finite())
            || spec.decision_times[0].val() < 0.0
            || spec.decision_times.windows(2).any(|w| w[1] < w[0])
            || ![
                spec.initial_price,
                spec.mean_reversion,
                spec.long_run_log_price,
                spec.volatility,
                spec.jump_intensity,
                spec.jump_mean,
                spec.jump_volatility,
                spec.initial_soc,
                spec.min_soc,
                spec.max_soc,
                spec.max_charge,
                spec.max_discharge,
                spec.charge_efficiency,
                spec.discharge_efficiency,
                spec.degradation_cost,
                spec.discount_rate,
            ]
            .iter()
            .all(|x| x.all_lanes_finite())
            || spec.initial_price.val() <= 0.0
            || spec.mean_reversion.val() < 0.0
            || spec.volatility.val() < 0.0
            || spec.jump_intensity.val() < 0.0
            || spec.jump_volatility.val() < 0.0
            || spec.max_soc.val() <= spec.min_soc.val()
            || spec.initial_soc.val() < spec.min_soc.val()
            || spec.initial_soc.val() > spec.max_soc.val()
            || spec.max_charge.val() < 0.0
            || spec.max_discharge.val() < 0.0
            || spec.degradation_cost.val() < 0.0
            || spec.charge_efficiency.val() <= 0.0
            || spec.charge_efficiency.val() > 1.0
            || spec.discharge_efficiency.val() <= 0.0
            || spec.discharge_efficiency.val() > 1.0
            || spec.soc_grid_points < 2
            || spec.training_paths < 2
            || spec.evaluation_paths < 2
        {
            return Err(LevyCarmaStorageError::InvalidInput(
                "invalid stochastic BESS storage specification",
            ));
        }

        let g = spec.soc_grid_points;
        let deg = spec.basis_degree.min(4);
        let k_basis = deg + 1;
        let m_train = spec.training_paths;
        let m_eval = spec.evaluation_paths;
        // Count the two training matrices, regression coefficients and
        // working paths before allocating. Account for all jump components.
        let train_cells = m_train
            .saturating_mul(n.saturating_add(g).saturating_add(6))
            .saturating_add(n.saturating_mul(g).saturating_mul(k_basis));
        workspace::<f64>(train_cells)?;
        let mut working = m_eval
            .saturating_mul(2)
            .saturating_add(g.saturating_mul(12))
            .saturating_add(n.saturating_mul(32));
        workspace::<T>(working)?;
        let mut periods = Vec::with_capacity(n);
        let mut work = if n > 2 {
            n.saturating_mul(g).saturating_mul(m_train)
        } else {
            0
        };
        for i in 0..n {
            let period = Period::new(spec, i)?;
            let nodes = period.components.len().max(1);
            working = working.saturating_add(nodes.saturating_mul(6));
            workspace::<T>(working)?;
            // Bound the path, state and conditional mixture products
            // independently of the size of each working array.
            let states = if i + 1 == n || n <= 2 { 1 } else { g };
            work = work.saturating_add(m_eval.saturating_mul(states).saturating_mul(nodes));
            if work > 250_000_000 {
                return Err(LevyCarmaStorageError::InvalidInput(
                    "storage path work limit exceeded",
                ));
            }
            periods.push(period);
        }
        let de_grid = (spec.max_soc - spec.min_soc) / T::from_f64((g - 1) as f64);
        if !de_grid.all_lanes_finite() || de_grid.val() <= 0. {
            return Err(LevyCarmaStorageError::InvalidInput(
                "unrepresentable SOC grid",
            ));
        }
        let mut soc_grid_real: Vec<T> = (0..g)
            .map(|j| spec.min_soc + de_grid * T::from_f64(j as f64))
            .collect();
        soc_grid_real[g - 1] = spec.max_soc;
        if soc_grid_real.windows(2).any(|w| w[0] >= w[1]) {
            return Err(LevyCarmaStorageError::InvalidInput(
                "unrepresentable SOC grid",
            ));
        }

        let init_soc = spec.initial_soc;

        let is_deterministic = spec.volatility.val() == 0.0
            && spec.jump_intensity.val() == 0.0
            && !spec.volatility.has_nonzero_derivative_lanes()
            && !spec.jump_intensity.has_nonzero_derivative_lanes();

        if is_deterministic {
            let mut det_prices = Vec::with_capacity(n);
            let mut x = T::zero();
            for step in &periods {
                x = step.mean(x);
                det_prices.push(step.price(x));
            }
            let mut w0 = T::zero();
            let det = solve_dispatch(
                &PrimalDualBessStorageSpec {
                    decision_times: spec.decision_times.clone(),
                    prices: det_prices,
                    initial_soc: init_soc,
                    min_soc: spec.min_soc,
                    max_soc: spec.max_soc,
                    max_charge: spec.max_charge,
                    max_discharge: spec.max_discharge,
                    charge_efficiency: spec.charge_efficiency,
                    discharge_efficiency: spec.discharge_efficiency,
                    degradation_cost: spec.degradation_cost,
                    discount_rate: spec.discount_rate,
                    soc_grid_points: g,
                    renewable_generation: Vec::new(),
                    reserve_capacity: Vec::new(),
                },
                Some(&mut w0),
            )?;
            return Ok(StochasticBessStorageReport {
                value: det.value,
                lower_bound: det.lower_bound,
                upper_bound: det.upper_bound,
                duality_gap: det.duality_gap,
                lower_bound_std_err: T::zero(),
                upper_bound_std_err: T::zero(),
                expected_terminal_soc: det.terminal_soc,
                water_value_at_initial_soc: w0,
            });
        }

        // Fit earlier decision rules on an independent stream. The last
        // exercise and its one-step conditional expectation are analytic.
        let mut models: Vec<Option<StepContinuationModel>> = (0..n).map(|_| None).collect();
        if n > 2 {
            let train_rng = PhiloxRng::new(spec.seed);
            let frozen: Vec<_> = periods.iter().map(Period::frozen).collect();
            let grid: Vec<_> = soc_grid_real.iter().map(|v| v.val()).collect();
            let mut paths = vec![vec![0.; n - 1]; m_train];
            for (path, row) in paths.iter_mut().enumerate() {
                let mut x = 0.;
                for (step, level) in row.iter_mut().enumerate() {
                    x = frozen[step].draw(x, &train_rng, path, step)?;
                    *level = x;
                }
            }
            let mut values = vec![vec![0.; g]; m_train];
            for step in (0..n - 1).rev() {
                if step + 2 < n {
                    models[step] = Some(StepContinuationModel::fit(step, &paths, &values, deg)?);
                }
                if step == 0 {
                    break;
                }
                for (path, row) in paths.iter().zip(&mut values) {
                    let x = path[step];
                    let next = continuation(step, x, &grid, &frozen, &models);
                    let trade = frozen[step].trade(x);
                    let targets = next.targets(trade);
                    for (&e, v) in grid.iter().zip(row) {
                        *v = frozen[step].df * next.choose(e, trade, Some(targets)).0;
                    }
                }
            }
        }

        let eval_rng = PhiloxRng::new(spec.seed ^ 0x9E37_79B9_7F4A_7C15_u64);
        let x0_real = T::zero();
        let mut lower_paths = Vec::with_capacity(m_eval);
        let mut upper_paths = Vec::with_capacity(m_eval);
        let mut terminal = AntitheticMean::new(false);
        let grid = &soc_grid_real;
        let mut log_returns = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        for path in 0..m_eval {
            log_returns.clear();
            positions.clear();
            let mut x = x0_real;
            let mut soc = init_soc;
            let mut dual = PwlValue::constant_zero(spec.min_soc, spec.max_soc);

            // Nonanticipative forward policy and the state selected by it.
            for (step, period) in periods.iter().enumerate() {
                x = period.draw(x, &eval_rng, path, step)?;
                log_returns.push(x);
                let next = continuation(step, x, grid, &periods, &models);
                let trade = period.trade(x);
                let (_, end, change) = next.choose(soc, trade, Some(next.targets(trade)));

                positions.push((end, trade.cash(change)));
                if step + 2 == n {
                    dual = next;
                }
                soc = end;
            }
            terminal.push(soc);
            if n == 1 {
                let value = periods[0].df * positions[0].1;
                lower_paths.push(value);
                upper_paths.push(value);
                continue;
            }

            // At the penultimate decision, realized terminal sale less its
            // penalty equals conditional sale exactly, even for an off-grid SOC.
            let mut lower = dual.eval(positions[n - 2].0);
            for step in (0..n - 1).rev() {
                let period = &periods[step];
                let (end, cash) = positions[step];
                if step + 2 < n {
                    let next = &periods[step + 1];
                    let mu = next.mean(log_returns[step]);
                    let forecast = mu + next.jump_mean * next.lambda;
                    let future = continuation(step + 1, forecast, grid, &periods, &models);
                    let dm = next.penalty(mu, log_returns[step + 1], &future);
                    lower -= dm.eval(end);
                    // The concave majorant bounds the relaxed continuation on
                    // each linear cell, avoiding exponential growth in the dual.
                    let mut xs = dual.xs.clone();
                    xs.extend_from_slice(&dm.xs);
                    xs.sort_by(|x, y| x.val().total_cmp(&y.val()));
                    xs.dedup_by(|a, b| a.val() == b.val());
                    let ys: Vec<_> = xs.iter().map(|&e| dual.eval(e) - dm.eval(e)).collect();
                    dual = concave_hull(&xs, &ys);
                }
                lower = (cash + lower) * period.df;
                dual = dual
                    .rollback(period.trade(log_returns[step]), period.df, true)?
                    .0;
            }
            lower_paths.push(lower);
            upper_paths.push(dual.eval(init_soc));
        }
        let failure = |_| LevyCarmaStorageError::SolverFailed("invalid evaluation sample");
        let (lower_bound, lower_bound_std_err) =
            antithetic_mean_and_se(&lower_paths).map_err(failure)?;
        let (upper_bound, upper_bound_std_err) =
            antithetic_mean_and_se(&upper_paths).map_err(failure)?;
        let value = lower_bound * 0.5 + upper_bound * 0.5;
        let duality_gap = (upper_bound - lower_bound).max_val(T::zero());
        let expected_terminal_soc = terminal.finish_with_reciprocal().map_err(failure)?;

        // Initial marginal water value from step-0 continuation surface at initial_price.
        let water_value_at_initial_soc =
            continuation(0, x0_real, grid, &periods, &models).water_value(init_soc, de_grid);

        if ![
            value,
            lower_bound,
            upper_bound,
            duality_gap,
            lower_bound_std_err,
            upper_bound_std_err,
            expected_terminal_soc,
            water_value_at_initial_soc,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(LevyCarmaStorageError::SolverFailed(
                "non-finite stochastic storage valuation",
            ));
        }

        Ok(StochasticBessStorageReport {
            value,
            lower_bound,
            upper_bound,
            duality_gap,
            lower_bound_std_err,
            upper_bound_std_err,
            expected_terminal_soc,
            water_value_at_initial_soc,
        })
    })
}

/// Alias using the terminology in the storage literature.
pub fn price_bess_primal_dual_sdp<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    solve_primal_dual_bess_storage(spec)
}

/// Short aliases retained for callers that use the terminology of the COS and
/// BESS papers directly.
pub type LevyCarmaSpec<T = f64> = LevyCarmaCosSpec<T>;
pub type LevyCarmaReport<T = f64> = LevyCarmaCosReport<T>;
pub type BessStorageSpec<T = f64> = PrimalDualBessStorageSpec<T>;
pub type BessStorageReport<T = f64> = PrimalDualBessStorageReport<T>;

pub fn try_price_levy_carma_spike_cos<T: Real>(
    spec: &LevyCarmaCosSpec<T>,
) -> Result<LevyCarmaCosReport<T>, LevyCarmaStorageError> {
    try_price_levy_carma_cos(spec)
}

pub fn solve_bess_primal_dual_sdp<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    solve_primal_dual_bess_storage(spec)
}
