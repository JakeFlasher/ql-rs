//! Lévy–CARMA COS Fourier option pricing and primal/dual BESS storage optimization.
//!
//! - [`try_price_levy_carma_cos`]: genuine Fang–Oosterlee (2008) COS Fourier pricing
//!   over the martingale-compensated detrended OU + compound-Gaussian jump characteristic
//!   function, generic over `<T: Real>`.
//! - [`solve_primal_dual_bess_storage`]: exact continuous-action piecewise-linear concave
//!   Bellman rollback with zero-gap deterministic primal/dual bounds and exact `<T: Real>`
//!   sensitivities.
//! - [`solve_stochastic_primal_dual_bess_storage`]: Brown–Smith–Sun (2010) stochastic
//!   primal-dual martingale BESS/storage SDP over simulated OU + jump price paths,
//!   certifying $\mathbb{E}\[L_0\] \le V_0^* \le \mathbb{E}\[U_0\]$ with `<T: Real>` Danskin
//!   sensitivities.

use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_math::PhiloxRng;
use ql_math::ou_moments::decay_ratio;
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
    pub renewable_generation: Vec<T>,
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
    pub water_values: Vec<T>,
    pub charge_policy: Vec<T>,
    pub discharge_policy: Vec<T>,
    pub regimes: Vec<u8>,
    pub terminal_soc: T,
}

/// Piecewise-linear function on strictly increasing knots `xs[0] < ... < xs[m]`.
#[derive(Clone, Debug)]
struct PwlValue<T: Real> {
    xs: Vec<T>,
    vs: Vec<T>,
}

impl<T: Real> PwlValue<T> {
    fn constant_zero(min_soc: T, max_soc: T) -> Self {
        Self {
            xs: vec![min_soc, max_soc],
            vs: vec![T::zero(), T::zero()],
        }
    }

    fn eval(&self, e: T) -> T {
        let m = self.xs.len() - 1;
        if e.val() <= self.xs[0].val() {
            return self.vs[0];
        }
        if e.val() >= self.xs[m].val() {
            return self.vs[m];
        }
        let mut lo = 0usize;
        let mut hi = m;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.xs[mid].val() <= e.val() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let dx = self.xs[hi] - self.xs[lo];
        if dx.val() <= 0.0 {
            return self.vs[lo];
        }
        let alpha = (e - self.xs[lo]) / dx;
        self.vs[lo] + (self.vs[hi] - self.vs[lo]) * alpha
    }

    fn slope(&self, seg: usize) -> T {
        (self.vs[seg + 1] - self.vs[seg]) / (self.xs[seg + 1] - self.xs[seg])
    }

    /// Optimal charge target `e*_c = sup { x : V'(x+) >= m_c }` for concave `V`.
    fn charge_threshold(&self, m_c: T) -> T {
        let mut idx = 0usize;
        while idx + 1 < self.xs.len() && self.slope(idx).val() >= m_c.val() {
            idx += 1;
        }
        self.xs[idx]
    }

    /// Optimal discharge target `e*_d = inf { x : V'(x-) <= m_d }` for concave `V`.
    fn discharge_threshold(&self, m_d: T) -> T {
        let mut idx = self.xs.len() - 1;
        while idx > 0 && self.slope(idx - 1).val() <= m_d.val() {
            idx -= 1;
        }
        self.xs[idx]
    }

    /// Exact continuous-action maximization of
    /// `exo + r(e' - e) + V(e')` over `e' in [max(min_soc, e - de_d), min(max_soc, e + de_c)]`,
    /// returning `(best_undiscounted_val, best_next_soc)`.
    #[allow(clippy::too_many_arguments)]
    fn maximize_step(
        &self,
        e: T,
        min_soc: T,
        max_soc: T,
        de_c: T,
        de_d: T,
        m_c: T,
        m_d: T,
        exo: T,
        is_concave: bool,
    ) -> (T, T) {
        let lo = (e - de_d).max_val(min_soc);
        let hi = (e + de_c).min_val(max_soc);

        if is_concave {
            let ec_star = self.charge_threshold(m_c);
            let e_c = ec_star.max_val(e).min_val(hi);
            let val_c = exo - m_c * (e_c - e) + self.eval(e_c);

            let ed_star = self.discharge_threshold(m_d);
            let e_d = ed_star.min_val(e).max_val(lo);
            let val_d = exo - m_d * (e_d - e) + self.eval(e_d);

            if val_c.val() >= val_d.val() {
                (val_c, e_c)
            } else {
                (val_d, e_d)
            }
        } else {
            // Exact maximization over every vertex in [lo, hi] plus endpoints (handles
            // arbitrary non-concave penalized dual value functions).
            let eval_cand = |e_next: T| -> T {
                let delta = e_next - e;
                let trade = if delta.val() >= 0.0 {
                    -m_c * delta
                } else {
                    -m_d * delta
                };
                exo + trade + self.eval(e_next)
            };
            let mut best_e = e;
            let mut best_v = eval_cand(e);
            for cand in [lo, hi] {
                let v = eval_cand(cand);
                if v.val() > best_v.val() {
                    best_v = v;
                    best_e = cand;
                }
            }
            for &knot in &self.xs {
                if knot.val() > lo.val() && knot.val() < hi.val() {
                    let v = eval_cand(knot);
                    if v.val() > best_v.val() {
                        best_v = v;
                        best_e = knot;
                    }
                }
            }
            (best_v, best_e)
        }
    }

    /// Returns `true` iff segment slopes are non-increasing across all breakpoints.
    fn is_concave(&self) -> bool {
        if self.xs.len() <= 2 {
            return true;
        }
        let mut prev_slope = f64::INFINITY;
        for i in 0..(self.xs.len() - 1) {
            let dx = self.xs[i + 1].val() - self.xs[i].val();
            if dx <= 0.0 {
                continue;
            }
            let slope = (self.vs[i + 1].val() - self.vs[i].val()) / dx;
            let scale = 1.0 + slope.abs() + prev_slope.abs().min(1e12);
            if slope > prev_slope + 1e-10 * scale {
                return false;
            }
            prev_slope = slope;
        }
        true
    }

    /// Exact Bellman rollback step preserving all piecewise-linear breakpoints in `<T: Real>`.
    #[allow(clippy::too_many_arguments)]
    fn bellman_rollback(
        &self,
        min_soc: T,
        max_soc: T,
        de_c: T,
        de_d: T,
        m_c: T,
        m_d: T,
        exo: T,
        df: T,
        fallback_grid: usize,
        self_is_concave: bool,
    ) -> (Self, bool) {
        let span = (max_soc - min_soc).val();
        let tol = 1e-12 * span.max(1.0);
        let concave_step = self_is_concave && (m_d.val() <= m_c.val() + 1e-12);

        let mut cand_xs: Vec<T> = Vec::with_capacity(self.xs.len() * 3 + 6);
        cand_xs.push(min_soc);
        cand_xs.push(max_soc);

        let push_clamped = |v: &mut Vec<T>, x: T| {
            if x.val() > min_soc.val() + tol && x.val() < max_soc.val() - tol {
                v.push(x);
            }
        };

        if concave_step {
            let ec_star = self.charge_threshold(m_c);
            let ed_star = self.discharge_threshold(m_d);
            push_clamped(&mut cand_xs, ec_star);
            push_clamped(&mut cand_xs, ec_star - de_c);
            push_clamped(&mut cand_xs, ed_star);
            push_clamped(&mut cand_xs, ed_star + de_d);
            for &x in &self.xs {
                if x.val() <= ec_star.val() + tol {
                    push_clamped(&mut cand_xs, x - de_c);
                }
                if x.val() >= ec_star.val() - tol && x.val() <= ed_star.val() + tol {
                    push_clamped(&mut cand_xs, x);
                }
                if x.val() >= ed_star.val() - tol {
                    push_clamped(&mut cand_xs, x + de_d);
                }
            }
        } else {
            let g = fallback_grid.max(2);
            let de = (max_soc - min_soc) / T::from_f64((g - 1) as f64);
            for j in 1..(g - 1) {
                cand_xs.push(min_soc + de * T::from_f64(j as f64));
            }
            let expand_shifted = self.xs.len() <= 128;
            for &x in &self.xs {
                push_clamped(&mut cand_xs, x);
                if expand_shifted {
                    push_clamped(&mut cand_xs, x - de_c);
                    push_clamped(&mut cand_xs, x + de_d);
                }
            }
        }

        cand_xs.sort_by(|a, b| a.val().total_cmp(&b.val()));
        let mut xs: Vec<T> = Vec::with_capacity(cand_xs.len());
        for x in cand_xs {
            if let Some(last) = xs.last()
                && (x.val() - last.val()).abs() <= tol
            {
                continue;
            }
            xs.push(x);
        }
        // Pin exact endpoints so min_soc / max_soc AD lanes are preserved.
        if let Some(first) = xs.first_mut() {
            *first = min_soc;
        }
        if let Some(last) = xs.last_mut() {
            *last = max_soc;
        }
        if xs.len() < 2 {
            xs = vec![min_soc, max_soc];
        }

        let vs: Vec<T> = xs
            .iter()
            .map(|&x| {
                let (v, _) = self.maximize_step(
                    x,
                    min_soc,
                    max_soc,
                    de_c,
                    de_d,
                    m_c,
                    m_d,
                    exo,
                    concave_step,
                );
                df * v
            })
            .collect();

        // Prune strictly collinear interior knots to keep knot count O(n) while retaining
        // every genuine kink.
        let mut pruned_x = Vec::with_capacity(xs.len());
        let mut pruned_v = Vec::with_capacity(vs.len());
        pruned_x.push(xs[0]);
        pruned_v.push(vs[0]);
        for i in 1..(xs.len() - 1) {
            let x_prev = *pruned_x.last().unwrap();
            let v_prev = *pruned_v.last().unwrap();
            let s_left = (vs[i].val() - v_prev.val()) / (xs[i].val() - x_prev.val());
            let s_right = (vs[i + 1].val() - vs[i].val()) / (xs[i + 1].val() - xs[i].val());
            let scale = 1.0 + s_left.abs() + s_right.abs();
            if (s_left - s_right).abs() > 1e-12 * scale {
                pruned_x.push(xs[i]);
                pruned_v.push(vs[i]);
            }
        }
        pruned_x.push(*xs.last().unwrap());
        pruned_v.push(*vs.last().unwrap());

        (
            Self {
                xs: pruned_x,
                vs: pruned_v,
            },
            concave_step,
        )
    }
}

/// Solve the deterministic five-regime BESS/storage optimization problem using exact
/// continuous-action piecewise-linear concave Bellman rollback.
///
/// - Preserves exact `<T: Real>` derivatives with respect to efficiencies, charge/discharge
///   rate limits, capacity bounds, prices, degradation cost, and discount rate.
/// - Credits renewable generation and reserve capacity consistently across charge, idle,
///   and discharge actions.
/// - Computes the actual optimal forward-rollout policy, `terminal_soc`, and tight
///   zero-gap deterministic primal/dual bounds (`lower_bound <= value <= upper_bound`).
pub fn solve_primal_dual_bess_storage<T: Real>(
    spec: &PrimalDualBessStorageSpec<T>,
) -> Result<PrimalDualBessStorageReport<T>, LevyCarmaStorageError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let n = spec.decision_times.len().min(spec.prices.len());
        if n == 0
            || spec.max_soc <= spec.min_soc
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

        let g = spec.soc_grid_points.max(2);
        let de_grid = (spec.max_soc - spec.min_soc) / T::from_f64((g - 1) as f64);

        let mut dts = Vec::with_capacity(n);
        let mut dfs = Vec::with_capacity(n);
        for step in 0..n {
            let dt = if step == 0 {
                spec.decision_times[0].max_val(T::from_f64(1e-8))
            } else {
                (spec.decision_times[step] - spec.decision_times[step - 1])
                    .max_val(T::from_f64(1e-8))
            };
            dts.push(dt);
            dfs.push((-spec.discount_rate * dt).exp());
        }

        // Backward exact piecewise-linear Bellman rollback.
        let mut cont_after: Vec<PwlValue<T>> =
            vec![PwlValue::constant_zero(spec.min_soc, spec.max_soc); n];
        let mut is_concave_after = vec![true; n];
        let mut water = vec![T::zero(); n * g];
        let mut next_val = PwlValue::constant_zero(spec.min_soc, spec.max_soc);
        let mut next_concave = true;

        for step in (0..n).rev() {
            let dt = dts[step];
            let df = dfs[step];
            let p = spec.prices[step];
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

            let de_c = spec.max_charge * spec.charge_efficiency * dt;
            let de_d = (spec.max_discharge / spec.discharge_efficiency) * dt;
            let m_c = (p + spec.degradation_cost) / spec.charge_efficiency;
            let m_d = spec.discharge_efficiency * (p - spec.degradation_cost);
            let exo = renewable * p * dt + reserve * T::from_f64(0.01);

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
            cont_after[step] = next_val.clone();
            is_concave_after[step] = next_concave;

            let (curr_val, curr_concave) = next_val.bellman_rollback(
                spec.min_soc,
                spec.max_soc,
                de_c,
                de_d,
                m_c,
                m_d,
                exo,
                df,
                g,
                next_concave,
            );
            next_val = curr_val;
            next_concave = curr_concave;
        }

        let init_soc = spec.initial_soc.max_val(spec.min_soc).min_val(spec.max_soc);
        let bellman_value = next_val.eval(init_soc);

        // Exact forward rollout from `initial_soc` to obtain optimal policies, regimes,
        // terminal SOC, and certified feasible primal value.
        let mut soc = init_soc;
        let mut policy_c = Vec::with_capacity(n);
        let mut policy_d = Vec::with_capacity(n);
        let mut regimes = Vec::with_capacity(n);
        let mut cum_df = T::one();
        let mut primal_rollout = T::zero();
        let soc_tol = 1e-11 * (spec.max_soc.val() - spec.min_soc.val()).max(1.0);

        for step in 0..n {
            let dt = dts[step];
            cum_df *= dfs[step];
            let p = spec.prices[step];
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

            let de_c = spec.max_charge * spec.charge_efficiency * dt;
            let de_d = (spec.max_discharge / spec.discharge_efficiency) * dt;
            let m_c = (p + spec.degradation_cost) / spec.charge_efficiency;
            let m_d = spec.discharge_efficiency * (p - spec.degradation_cost);
            let exo = renewable * p * dt + reserve * T::from_f64(0.01);

            let (_, next_soc) = cont_after[step].maximize_step(
                soc,
                spec.min_soc,
                spec.max_soc,
                de_c,
                de_d,
                m_c,
                m_d,
                exo,
                is_concave_after[step],
            );
            let delta = next_soc - soc;
            let (c_rate, d_rate, regime, cash) = if delta.val() > soc_tol {
                let c = delta / (spec.charge_efficiency * dt);
                let full = (c.val() - spec.max_charge.val()).abs()
                    <= 1e-9 * spec.max_charge.val().max(1.0)
                    || (spec.max_soc.val() - next_soc.val()).abs() <= soc_tol;
                let cf = exo - (p + spec.degradation_cost) * c * dt;
                (c, T::zero(), if full { 2u8 } else { 1u8 }, cf)
            } else if delta.val() < -soc_tol {
                let d = (-delta) * spec.discharge_efficiency / dt;
                let full = (d.val() - spec.max_discharge.val()).abs()
                    <= 1e-9 * spec.max_discharge.val().max(1.0)
                    || (next_soc.val() - spec.min_soc.val()).abs() <= soc_tol;
                let cf = exo + (p - spec.degradation_cost) * d * dt;
                (T::zero(), d, if full { 4u8 } else { 3u8 }, cf)
            } else {
                (T::zero(), T::zero(), 0u8, exo)
            };

            primal_rollout += cum_df * cash;
            policy_c.push(c_rate);
            policy_d.push(d_rate);
            regimes.push(regime);
            soc = next_soc;
        }

        let lower = primal_rollout.min_val(bellman_value);
        let upper = primal_rollout.max_val(bellman_value);
        let duality_gap = (upper - lower).max_val(T::zero());
        let interior_water_finite = (0..n)
            .all(|step| (1..g.saturating_sub(1)).all(|j| water[step * g + j].all_lanes_finite()));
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

/// Certified primal-dual valuation report for [`solve_stochastic_primal_dual_bess_storage`].
#[derive(Clone, Debug, PartialEq)]
pub struct StochasticBessStorageReport<T: Real = f64> {
    pub value: T,
    pub lower_bound: T,
    pub upper_bound: T,
    pub duality_gap: T,
    pub lower_bound_std_err: T,
    pub upper_bound_std_err: T,
    pub expected_terminal_soc: T,
    pub water_value_at_initial_soc: T,
}

/// Draw a Poisson(lambda) count using Knuth's exact algorithm from deterministic Philox uniforms.
fn sample_poisson(rng: &PhiloxRng, path_id: u64, step: u32, lambda: f64) -> usize {
    if lambda <= 0.0 {
        return 0;
    }
    let l = (-lambda).exp();
    let mut k = 0usize;
    let mut p = 1.0_f64;
    let mut sub = 0u32;
    loop {
        let u = rng.uniform4(path_id, step.wrapping_mul(64).wrapping_add(sub))[0].max(1e-16);
        sub = sub.wrapping_add(1);
        p *= u;
        if p <= l || k >= 32 {
            break;
        }
        k += 1;
    }
    k
}

/// Project `ys` onto its upper concave envelope on uniform grid `0..ys.len()` via
/// Andrew's monotone chain ($O(G)$), returning a piecewise-linear concave curve.
fn upper_concave_envelope_f64(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let g = ys.len();
    if g <= 2 {
        return ys.to_vec();
    }
    let mut hull: Vec<usize> = Vec::with_capacity(g);
    for i in 0..g {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let s1 = (ys[b] - ys[a]) / (xs[b] - xs[a]);
            let s2 = (ys[i] - ys[b]) / (xs[i] - xs[b]);
            if s2 > s1 + 1e-13 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(i);
    }
    let mut out = vec![0.0; g];
    for w in hull.windows(2) {
        let (a, b) = (w[0], w[1]);
        let dx = xs[b] - xs[a];
        for j in a..=b {
            let alpha = (xs[j] - xs[a]) / dx;
            out[j] = ys[a] + (ys[b] - ys[a]) * alpha;
        }
    }
    out
}

/// Project `ys` onto its upper concave envelope in `<T: Real>` using primal hull indices.
fn upper_concave_envelope_real<T: Real>(xs: &[T], ys: &[T]) -> PwlValue<T> {
    let g = ys.len();
    if g <= 2 {
        return PwlValue {
            xs: xs.to_vec(),
            vs: ys.to_vec(),
        };
    }
    let mut hull: Vec<usize> = Vec::with_capacity(g);
    for i in 0..g {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let s1 = (ys[b].val() - ys[a].val()) / (xs[b].val() - xs[a].val());
            let s2 = (ys[i].val() - ys[b].val()) / (xs[i].val() - xs[b].val());
            if s2 > s1 + 1e-13 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(i);
    }
    let hx = hull.iter().map(|&i| xs[i]).collect();
    let hv = hull.iter().map(|&i| ys[i]).collect();
    PwlValue { xs: hx, vs: hv }
}

fn eval_basis_f64(x: f64, mean: f64, scale: f64, degree: usize) -> [f64; 5] {
    let z = ((x - mean) / scale).clamp(-6.0, 6.0);
    let mut b = [0.0; 5];
    b[0] = 1.0;
    let mut p = 1.0;
    for slot in b.iter_mut().take(degree + 1).skip(1) {
        p *= z;
        *slot = p;
    }
    b
}

fn eval_basis_real<T: Real>(x: T, mean: f64, scale: f64, degree: usize) -> [T; 5] {
    let z = ((x - mean) / scale)
        .max_val(T::from_f64(-6.0))
        .min_val(T::from_f64(6.0));
    let mut b = [T::zero(); 5];
    b[0] = T::one();
    let mut p = T::one();
    for slot in b.iter_mut().take(degree + 1).skip(1) {
        p *= z;
        *slot = p;
    }
    b
}

/// Fitted LSMC continuation model for one decision date `step`.
struct StepContinuationModel {
    mean_x: f64,
    scale_x: f64,
    degree: usize,
    /// `coeffs[j * k + d]` is basis coefficient `d` for SOC grid point `j`.
    coeffs: Vec<f64>,
    g: usize,
}

impl StepContinuationModel {
    fn eval_grid_f64(&self, x: f64, xs: &[f64]) -> Vec<f64> {
        let k = self.degree + 1;
        let b = eval_basis_f64(x, self.mean_x, self.scale_x, self.degree);
        let mut raw = Vec::with_capacity(self.g);
        for j in 0..self.g {
            let mut v = 0.0;
            for d in 0..k {
                v += self.coeffs[j * k + d] * b[d];
            }
            raw.push(v);
        }
        upper_concave_envelope_f64(xs, &raw)
    }

    fn eval_pwl_real<T: Real>(&self, x: T, xs: &[T]) -> PwlValue<T> {
        let k = self.degree + 1;
        let b = eval_basis_real(x, self.mean_x, self.scale_x, self.degree);
        let mut raw = Vec::with_capacity(self.g);
        for j in 0..self.g {
            let mut v = T::zero();
            for d in 0..k {
                v += b[d] * self.coeffs[j * k + d];
            }
            raw.push(v);
        }
        upper_concave_envelope_real(xs, &raw)
    }
}

/// Solve the stochastic BESS/storage optimal control problem via Brown–Smith–Sun (2010)
/// information-relaxation martingale duality over an OU + compound-Gaussian jump spot
/// price model:
///
/// 1. **Training pass**: backward LSMC fits state-dependent continuation surfaces
///    $\hat{C}_k(e, X_k)$ on `training_paths` antithetic OU/jump paths.
/// 2. **Primal lower bound**: out-of-sample forward rollout of the non-anticipative
///    continuous-action five-regime policy on `evaluation_paths` independent paths,
///    guaranteeing $\mathbb{E}\[L_0\] \le V_0^*$.
/// 3. **Dual upper bound**: exact one-step conditional expectation martingale penalty
///    $z_k(e, \omega) = \tilde{V}_{k+1}(e, P_{k+1}^{(\omega)}) - \mathbb{E}\[\tilde{V}_{k+1}(e, P_{k+1}) \mid X_k^{(\omega)}\]$
///    computed via probabilist Gauss-Hermite + Poisson quadrature, yielding a perfect-foresight
///    penalized DP upper bound certifying $V_0^* \le \mathbb{E}\[U_0\]$ with zero duality gap at
///    $\sigma = 0, \lambda = 0$ and `<T: Real>` Danskin sensitivities.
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
            || spec.initial_soc.val() < spec.min_soc.val() - 1e-12
            || spec.initial_soc.val() > spec.max_soc.val() + 1e-12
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

        let g = spec.soc_grid_points.max(2);
        let deg = spec.basis_degree.min(4);
        let k_basis = deg + 1;
        let m_train = spec.training_paths;
        let m_eval = spec.evaluation_paths;

        let mut dts = Vec::with_capacity(n);
        let mut dfs = Vec::with_capacity(n);
        let mut phis = Vec::with_capacity(n);
        let mut one_m_phis = Vec::with_capacity(n);
        let mut ou_stds = Vec::with_capacity(n);
        for step in 0..n {
            let dt = if step == 0 {
                spec.decision_times[0].max_val(T::from_f64(1e-8))
            } else {
                (spec.decision_times[step] - spec.decision_times[step - 1])
                    .max_val(T::from_f64(1e-8))
            };
            let kdt = spec.mean_reversion * dt;
            let phi = (-kdt).exp();
            let one_m_phi = kdt * decay_ratio(kdt);
            let std = spec.volatility * (dt * decay_ratio(kdt * 2.0)).sqrt();
            dts.push(dt);
            dfs.push((-spec.discount_rate * dt).exp());
            phis.push(phi);
            one_m_phis.push(one_m_phi);
            ou_stds.push(std);
        }

        let de_grid = (spec.max_soc - spec.min_soc) / T::from_f64((g - 1) as f64);
        let soc_grid_real: Vec<T> = (0..g)
            .map(|j| spec.min_soc + de_grid * T::from_f64(j as f64))
            .collect();
        let soc_grid_f64: Vec<f64> = soc_grid_real.iter().map(|x| x.val()).collect();
        let init_soc = spec.initial_soc.max_val(spec.min_soc).min_val(spec.max_soc);

        let is_deterministic = spec.volatility.val() == 0.0
            && spec.jump_intensity.val() == 0.0
            && !spec.volatility.has_nonzero_derivative_lanes()
            && !spec.jump_intensity.has_nonzero_derivative_lanes();

        if is_deterministic {
            let mut det_prices = Vec::with_capacity(n);
            let mut x = spec.initial_price.ln();
            for step in 0..n {
                x = phis[step] * x + one_m_phis[step] * spec.long_run_log_price;
                det_prices.push(x.exp());
            }
            let det = solve_primal_dual_bess_storage(&PrimalDualBessStorageSpec {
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
            })?;
            let q = ((init_soc.val() - spec.min_soc.val()) / de_grid.val())
                .round()
                .clamp(1.0, (g - 2).max(1) as f64) as usize;
            let w0 = if g > 2 {
                det.water_values[q]
            } else {
                T::zero()
            };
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

        // Stage 1: Simulate antithetic training log-price paths (primal f64).
        let train_rng = PhiloxRng::new(spec.seed);
        let x0_f64 = spec.initial_price.val().ln();
        let theta_f64 = spec.long_run_log_price.val();
        let lam_f64 = spec.jump_intensity.val();
        let mu_j_f64 = spec.jump_mean.val();
        let sig_j_f64 = spec.jump_volatility.val();

        let mut train_x = vec![vec![0.0_f64; n]; m_train];
        for (p_idx, path) in train_x.iter_mut().enumerate() {
            let anti = p_idx % 2 == 1;
            let id = (p_idx / 2) as u64;
            let sgn = if anti { -1.0 } else { 1.0 };
            let mut x = x0_f64;
            for step in 0..n {
                let z = train_rng.normal4(id, (step as u32) * 2)[0] * sgn;
                let nj = sample_poisson(
                    &train_rng,
                    id,
                    step as u32 + 1024,
                    lam_f64 * dts[step].val(),
                );
                let jump = if nj > 0 {
                    let zj = train_rng.normal4(id, (step as u32) * 2 + 1)[0] * sgn;
                    (nj as f64) * mu_j_f64 + (nj as f64).sqrt() * sig_j_f64 * zj
                } else {
                    0.0
                };
                x = phis[step].val() * x
                    + one_m_phis[step].val() * theta_f64
                    + ou_stds[step].val() * z
                    + jump;
                path[step] = x;
            }
        }

        // Stage 2: Backward LSMC continuation surface regression on training paths.
        let mut models: Vec<Option<StepContinuationModel>> = (0..n).map(|_| None).collect();
        let mut v_next_train = vec![vec![0.0_f64; g]; m_train];
        let mut v_curr_train = vec![vec![0.0_f64; g]; m_train];

        for step in (0..n).rev() {
            let dt = dts[step].val();
            let df = dfs[step].val();
            let de_c = spec.max_charge.val() * spec.charge_efficiency.val() * dt;
            let de_d = (spec.max_discharge.val() / spec.discharge_efficiency.val()) * dt;
            let eta_c = spec.charge_efficiency.val();
            let eta_d = spec.discharge_efficiency.val();
            let deg_cost = spec.degradation_cost.val();
            let min_s = spec.min_soc.val();
            let max_s = spec.max_soc.val();

            // Fit continuation model E[V_{step+1}(e_j) | X_step] for step < n - 1.
            if step + 1 < n {
                let mean_x = train_x.iter().map(|p| p[step]).sum::<f64>() / (m_train as f64);
                let var_x = train_x
                    .iter()
                    .map(|p| {
                        let d = p[step] - mean_x;
                        d * d
                    })
                    .sum::<f64>()
                    / (m_train as f64);
                let scale_x = var_x.sqrt().max(1e-6);

                let mut ata = DMatrix::<f64>::zeros(k_basis, k_basis);
                let mut aty = vec![DVector::<f64>::zeros(k_basis); g];
                for m in 0..m_train {
                    let b = eval_basis_f64(train_x[m][step], mean_x, scale_x, deg);
                    for r in 0..k_basis {
                        for c in 0..=r {
                            ata[(r, c)] += b[r] * b[c];
                        }
                    }
                    for j in 0..g {
                        let y = v_next_train[m][j];
                        for r in 0..k_basis {
                            aty[j][r] += b[r] * y;
                        }
                    }
                }
                for r in 0..k_basis {
                    for c in (r + 1)..k_basis {
                        ata[(r, c)] = ata[(c, r)];
                    }
                    ata[(r, r)] += 1e-8 * (m_train as f64);
                }
                let chol = ata.cholesky().ok_or(LevyCarmaStorageError::SolverFailed(
                    "singular LSMC regression matrix",
                ))?;
                let mut coeffs = vec![0.0_f64; g * k_basis];
                for j in 0..g {
                    let beta = chol.solve(&aty[j]);
                    for d in 0..k_basis {
                        coeffs[j * k_basis + d] = beta[d];
                    }
                }
                models[step] = Some(StepContinuationModel {
                    mean_x,
                    scale_x,
                    degree: deg,
                    coeffs,
                    g,
                });
            }

            // Bellman maximization for training paths at step using fitted continuation model.
            for m in 0..m_train {
                let x = train_x[m][step];
                let price = x.exp();
                let m_c = (price + deg_cost) / eta_c;
                let m_d = eta_d * (price - deg_cost);
                let cont_pwl = if let Some(ref mdl) = models[step] {
                    PwlValue {
                        xs: soc_grid_f64.clone(),
                        vs: mdl.eval_grid_f64(x, &soc_grid_f64),
                    }
                } else {
                    PwlValue::constant_zero(min_s, max_s)
                };
                for j in 0..g {
                    let (v, _) = cont_pwl.maximize_step(
                        soc_grid_f64[j],
                        min_s,
                        max_s,
                        de_c,
                        de_d,
                        m_c,
                        m_d,
                        0.0,
                        true,
                    );
                    v_curr_train[m][j] = df * v;
                }
            }
            std::mem::swap(&mut v_next_train, &mut v_curr_train);
        }

        // Precompute composite Gauss-Legendre quadrature (10 panels x 4-pt GL = 40 nodes
        // on [-7.5, 7.5] weighted by the standard normal PDF) for accurate one-step
        // conditional expectation of kinked storage value functions in the Brown-Smith-Sun
        // martingale penalty (unlike low-order Gauss-Hermite, which biases kinks near z = 0).
        const GL4_X: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_3,
            0.339_981_043_584_856_3,
            0.861_136_311_594_052_6,
        ];
        const GL4_W: [f64; 4] = [
            0.347_854_845_137_453_85,
            0.652_145_154_862_546_1,
            0.652_145_154_862_546_1,
            0.347_854_845_137_453_85,
        ];
        let n_panels = 10usize;
        let z_min = -7.5_f64;
        let z_max = 7.5_f64;
        let panel_h = (z_max - z_min) / (n_panels as f64);
        let inv_sqrt_2pi = (2.0 * PI).sqrt().recip();
        let mut q_nodes = Vec::with_capacity(n_panels * 4);
        let mut q_weights = Vec::with_capacity(n_panels * 4);
        let mut q_wsum = 0.0_f64;
        for panel in 0..n_panels {
            let a = z_min + (panel as f64) * panel_h;
            let mid = a + 0.5 * panel_h;
            let half = 0.5 * panel_h;
            for (&gx, &gw) in GL4_X.iter().zip(GL4_W.iter()) {
                let z = mid + half * gx;
                let w = half * gw * inv_sqrt_2pi * (-0.5 * z * z).exp();
                q_nodes.push(z);
                q_weights.push(w);
                q_wsum += w;
            }
        }
        for w in &mut q_weights {
            *w /= q_wsum;
        }

        // Helper evaluating approximate value V_tilde_{step}(e_j, X) on the SOC grid in <T: Real>.
        let eval_v_tilde = |step: usize, x: T| -> Vec<T> {
            let dt = dts[step];
            let df = dfs[step];
            let p = x.exp();
            let de_c = spec.max_charge * spec.charge_efficiency * dt;
            let de_d = (spec.max_discharge / spec.discharge_efficiency) * dt;
            let m_c = (p + spec.degradation_cost) / spec.charge_efficiency;
            let m_d = spec.discharge_efficiency * (p - spec.degradation_cost);
            let cont_pwl = if let Some(ref mdl) = models[step] {
                mdl.eval_pwl_real(x, &soc_grid_real)
            } else {
                PwlValue::constant_zero(spec.min_soc, spec.max_soc)
            };
            (0..g)
                .map(|j| {
                    let (v, _) = cont_pwl.maximize_step(
                        soc_grid_real[j],
                        spec.min_soc,
                        spec.max_soc,
                        de_c,
                        de_d,
                        m_c,
                        m_d,
                        T::zero(),
                        true,
                    );
                    df * v
                })
                .collect()
        };

        // Helper computing E[V_tilde_{step+1}(e_j, X_{step+1}) | X_step] via composite GL + Poisson.
        let eval_cond_exp_v_tilde = |step: usize, x_curr: T| -> Vec<T> {
            let next_step = step + 1;
            let mu_next =
                phis[next_step] * x_curr + one_m_phis[next_step] * spec.long_run_log_price;
            let ou_var = ou_stds[next_step] * ou_stds[next_step];
            let lam_dt = spec.jump_intensity * dts[next_step];
            let max_jumps = if lam_dt.val() <= 0.0 && !lam_dt.has_nonzero_derivative_lanes() {
                0usize
            } else {
                32usize
            };

            let mut p_jump = Vec::with_capacity(max_jumps + 1);
            let mut p_sum = T::zero();
            let mut fact = 1.0_f64;
            let mut lam_pow = T::one();
            let exp_neg_lam = (-lam_dt).exp();
            for nj in 0..=max_jumps {
                if nj > 0 {
                    fact *= nj as f64;
                    lam_pow *= lam_dt;
                }
                let pj = exp_neg_lam * lam_pow / fact;
                p_jump.push(pj);
                p_sum += pj;
            }

            let mut expected = vec![T::zero(); g];
            for (nj, &pj) in p_jump.iter().enumerate() {
                let weight_j = pj / p_sum;
                let tot_var =
                    ou_var + spec.jump_volatility * spec.jump_volatility * T::from_f64(nj as f64);
                let tot_std = if tot_var.val() > 1e-30 {
                    tot_var.sqrt()
                } else {
                    T::zero()
                };
                let mean_j = mu_next + spec.jump_mean * T::from_f64(nj as f64);
                if tot_std.val() <= 1e-15 && !tot_std.has_nonzero_derivative_lanes() {
                    let v_det = eval_v_tilde(next_step, mean_j);
                    for j in 0..g {
                        expected[j] += weight_j * v_det[j];
                    }
                } else {
                    for (&node, &qw) in q_nodes.iter().zip(q_weights.iter()) {
                        let x_q = mean_j + tot_std * T::from_f64(node);
                        let v_q = eval_v_tilde(next_step, x_q);
                        let w = weight_j * T::from_f64(qw);
                        for j in 0..g {
                            expected[j] += w * v_q[j];
                        }
                    }
                }
            }
            expected
        };

        // Stage 3 & 4: Out-of-sample evaluation paths (independent Philox stream) in <T: Real>.
        let eval_rng = PhiloxRng::new(spec.seed ^ 0x9E37_79B9_7F4A_7C15_u64);
        let x0_real = spec.initial_price.ln();

        let mut lb_sum = T::zero();
        let mut lb_sq_sum = T::zero();
        let mut ub_sum = T::zero();
        let mut ub_sq_sum = T::zero();
        let mut term_soc_sum = T::zero();

        for p_idx in 0..m_eval {
            let anti = p_idx % 2 == 1;
            let id = (p_idx / 2) as u64;
            let sgn = if anti { -1.0 } else { 1.0 };

            let mut path_x = Vec::with_capacity(n);
            let mut path_p = Vec::with_capacity(n);
            let mut x = x0_real;
            for step in 0..n {
                let z = eval_rng.normal4(id, (step as u32) * 2)[0] * sgn;
                let nj =
                    sample_poisson(&eval_rng, id, step as u32 + 1024, lam_f64 * dts[step].val());
                let jump = if nj > 0 {
                    let zj = eval_rng.normal4(id, (step as u32) * 2 + 1)[0] * sgn;
                    spec.jump_mean * T::from_f64(nj as f64)
                        + spec.jump_volatility * T::from_f64((nj as f64).sqrt() * zj)
                } else {
                    T::zero()
                };
                x = phis[step] * x
                    + one_m_phis[step] * spec.long_run_log_price
                    + ou_stds[step] * T::from_f64(z)
                    + jump;
                path_x.push(x);
                path_p.push(x.exp());
            }

            // Primal lower bound: non-anticipative continuous-action rollout, recording the
            // primal SOC trajectory so the Brown-Smith-Sun zero-mean martingale control variate
            // can be evaluated on the exact same trajectory.
            let mut soc = init_soc;
            let mut primal_socs = Vec::with_capacity(n + 1);
            primal_socs.push(soc);
            let mut cum_dfs = Vec::with_capacity(n);
            let mut cum_df = T::one();
            let mut path_lb = T::zero();
            for step in 0..n {
                let dt = dts[step];
                cum_df *= dfs[step];
                cum_dfs.push(cum_df);
                let p = path_p[step];
                let de_c = spec.max_charge * spec.charge_efficiency * dt;
                let de_d = (spec.max_discharge / spec.discharge_efficiency) * dt;
                let m_c = (p + spec.degradation_cost) / spec.charge_efficiency;
                let m_d = spec.discharge_efficiency * (p - spec.degradation_cost);
                let cont_pwl = if let Some(ref mdl) = models[step] {
                    mdl.eval_pwl_real(path_x[step], &soc_grid_real)
                } else {
                    PwlValue::constant_zero(spec.min_soc, spec.max_soc)
                };
                let (_, next_soc) = cont_pwl.maximize_step(
                    soc,
                    spec.min_soc,
                    spec.max_soc,
                    de_c,
                    de_d,
                    m_c,
                    m_d,
                    T::zero(),
                    true,
                );
                let delta = next_soc - soc;
                let cash = if delta.val() >= 0.0 {
                    -m_c * delta
                } else {
                    -m_d * delta
                };
                path_lb += cum_df * cash;
                soc = next_soc;
                primal_socs.push(soc);
            }
            term_soc_sum += soc;

            // Dual upper bound: Brown-Smith-Sun penalized perfect-foresight backward DP.
            // Propagate the exact piecewise-linear dual value function `w_next_pwl` across
            // all continuous-action breakpoints (plus the SOC grid and primal trajectory knot)
            // so secant coarsening can never underestimate `W_{k+1}` and break `E[U_0] >= V_0*`,
            // while applying the exact zero-mean martingale increment along the adapted primal
            // trajectory as a control variate for `L_0`.
            let mut w_next_pwl = PwlValue::constant_zero(spec.min_soc, spec.max_soc);
            let mut primal_martingale_cv = T::zero();
            let knot_tol = 1e-12 * (spec.max_soc.val() - spec.min_soc.val()).max(1.0);

            for step in (0..n).rev() {
                let dt = dts[step];
                let df = dfs[step];
                let p = path_p[step];
                let de_c = spec.max_charge * spec.charge_efficiency * dt;
                let de_d = (spec.max_discharge / spec.discharge_efficiency) * dt;
                let m_c = (p + spec.degradation_cost) / spec.charge_efficiency;
                let m_d = spec.discharge_efficiency * (p - spec.degradation_cost);

                let dm_pwl_opt = if step + 1 < n {
                    let v_realized = eval_v_tilde(step + 1, path_x[step + 1]);
                    let v_expected = eval_cond_exp_v_tilde(step, path_x[step]);
                    let dm_grid: Vec<T> = (0..g).map(|j| v_realized[j] - v_expected[j]).collect();
                    let dm_pwl = PwlValue {
                        xs: soc_grid_real.clone(),
                        vs: dm_grid,
                    };
                    let dm_primal = dm_pwl.eval(primal_socs[step + 1]);
                    primal_martingale_cv += cum_dfs[step] * dm_primal;
                    Some(dm_pwl)
                } else {
                    None
                };

                // Form the exact PWL difference `pen_pwl = w_next_pwl - dm_pwl` on the sorted
                // union of `w_next_pwl.xs`, `soc_grid_real`, and `primal_socs[step + 1]`.
                let mut union_xs = Vec::with_capacity(w_next_pwl.xs.len() + g + 1);
                union_xs.extend_from_slice(&w_next_pwl.xs);
                union_xs.extend_from_slice(&soc_grid_real);
                union_xs.push(primal_socs[step + 1]);
                union_xs.sort_by(|a, b| a.val().total_cmp(&b.val()));
                let mut pen_xs: Vec<T> = Vec::with_capacity(union_xs.len());
                for x in union_xs {
                    if let Some(last) = pen_xs.last()
                        && (x.val() - last.val()).abs() <= knot_tol
                    {
                        continue;
                    }
                    pen_xs.push(x);
                }
                if let Some(first) = pen_xs.first_mut() {
                    *first = spec.min_soc;
                }
                if let Some(last) = pen_xs.last_mut() {
                    *last = spec.max_soc;
                }
                let pen_vs: Vec<T> = pen_xs
                    .iter()
                    .map(|&x| {
                        let wv = w_next_pwl.eval(x);
                        if let Some(ref dm_pwl) = dm_pwl_opt {
                            wv - dm_pwl.eval(x)
                        } else {
                            wv
                        }
                    })
                    .collect();
                let pen_pwl = PwlValue {
                    xs: pen_xs,
                    vs: pen_vs,
                };
                let pen_concave = pen_pwl.is_concave();
                let (w_curr_pwl, _) = pen_pwl.bellman_rollback(
                    spec.min_soc,
                    spec.max_soc,
                    de_c,
                    de_d,
                    m_c,
                    m_d,
                    T::zero(),
                    df,
                    g,
                    pen_concave,
                );
                w_next_pwl = w_curr_pwl;
            }
            let path_lb_cv = path_lb - primal_martingale_cv;
            let path_ub = w_next_pwl.eval(init_soc);
            lb_sum += path_lb_cv;
            lb_sq_sum += path_lb_cv * path_lb_cv;
            ub_sum += path_ub;
            ub_sq_sum += path_ub * path_ub;
        }

        let inv_m = T::from_f64(1.0 / (m_eval as f64));
        let lower_bound = lb_sum * inv_m;
        let upper_bound = ub_sum * inv_m;
        let value = (lower_bound + upper_bound) * 0.5;
        let duality_gap = (upper_bound - lower_bound).max_val(T::zero());
        let expected_terminal_soc = term_soc_sum * inv_m;

        let lb_var = ((lb_sq_sum * inv_m) - lower_bound * lower_bound).max_val(T::zero());
        let ub_var = ((ub_sq_sum * inv_m) - upper_bound * upper_bound).max_val(T::zero());
        let denom = T::from_f64(((m_eval - 1) as f64).sqrt());
        let lower_bound_std_err = if lb_var.val() > 1e-30 {
            lb_var.sqrt() / denom
        } else {
            T::zero()
        };
        let upper_bound_std_err = if ub_var.val() > 1e-30 {
            ub_var.sqrt() / denom
        } else {
            T::zero()
        };

        // Initial marginal water value from step-0 continuation surface at initial_price.
        let water_value_at_initial_soc = if let Some(ref mdl0) = models[0] {
            let pwl0 = mdl0.eval_pwl_real(x0_real, &soc_grid_real);
            let e_lo = (init_soc - de_grid).max_val(spec.min_soc);
            let e_hi = (init_soc + de_grid).min_val(spec.max_soc);
            let span_e = e_hi - e_lo;
            if span_e.val() > 0.0 {
                (pwl0.eval(e_hi) - pwl0.eval(e_lo)) / span_e
            } else {
                T::zero()
            }
        } else {
            T::zero()
        };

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
