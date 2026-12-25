//! Coupled Multi-Level Smooth-$C^2$ Andersen-QE Heston MLQMC Engine.
//!
//! Maps shared hierarchical variance increments $(\Delta W_v^{(f,1)}, \Delta W_v^{(f,2)})$
//! and $\Delta W_v^{(c)} = \Delta W_v^{(f,1)} + \Delta W_v^{(f,2)}$ through a
//! $C^2$-quintic-blended Andersen Quadratic-Exponential (QE-M) transition across
//! $\psi \in [1.2, 1.8]$ with cancellation-free right tail `norm_cdf(-z_v)` and
//! exact Simpson/trapezoidal integrated-variance log-spot coupling.
//!
//! Strictly preserves $V_t \ge 0$ in deeply Feller-violating regimes
//! ($2\kappa\theta < \sigma_v^2$) and maintains smooth pathwise AD derivatives
//! across `f64`, `Dual`, `Dual2`, `TapeVar`, and 8-lane `TapeVar8`.

use super::allocator::{MlqmcLevelEvaluator, adaptive_mlqmc};
use super::bridge::{
    HierarchicalSobolStream, HierarchicalSobolTree, derive_mlqmc_scramble_seed,
    shared_sobol_directions,
};
use super::{
    MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcReport, MlqmcScalar, RealScalar,
    any_active_lane_le,
};
use ql_ad::{Real, TapeScope};
use std::sync::Arc;

/// Center and half-width of the $C^2$ quintic QE blending interval $\psi \in [1.2, 1.8]$.
const QE_PSI_MID: f64 = 1.5;
const QE_PSI_HALF_WIDTH: f64 = 0.3;
const QE_PSI_QUAD_CLAMP: f64 = 1.9;
const QE_PSI_EXP_CLAMP: f64 = 1.1;
const QE_DEN_TOL: f64 = 1e-12;

/// Integrated-variance quadrature rule for the Heston log-spot transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HestonIntegratedVarRule {
    /// Exact-mean Simpson/CIR quadrature:
    /// $\int_t^{t+h} V_u\,du \approx c_0 + \gamma h (V_t + V_{t+h})$ with
    /// $\gamma = \frac{\tanh(\kappa h / 2)}{\kappa h}$ and
    /// $c_0 = \theta h (1 - 2\gamma) \ge 0$, reproducing the exact conditional
    /// CIR mean $\mathbb{E}[\int_t^{t+h} V_u\,du \mid V_t]$ to all orders in
    /// $\kappa h$ while keeping $\mathrm{IV}_\perp > 0$ strictly when $\theta, \kappa > 0$.
    ExactMeanSimpson,
    /// Standard Andersen trapezoidal rule $\gamma_1 = \gamma_2 = \frac{1}{2}, c_0 = 0$.
    Trapezoidal,
}

/// Payoffs supported by the Smooth-$C^2$ Andersen-QE Heston MLQMC engine.
#[derive(Clone, Debug, PartialEq)]
pub enum HestonMlqmcPayoff<T = f64> {
    EuropeanCall { strike: T },
    EuropeanPut { strike: T },
    DigitalCall { strike: T, payout: T },
    DigitalPut { strike: T, payout: T },
    ArithmeticAsianCall { strike: T },
    DownAndOutCall { strike: T, barrier: T },
    UpAndOutCall { strike: T, barrier: T },
}

/// Smooth-$C^2$ Andersen-QE Heston model specification for MLQMC pricing and AD.
#[derive(Clone, Debug, PartialEq)]
pub struct HestonMlqmcSpec<T = f64> {
    pub spot: T,
    pub rate: T,
    pub dividend: T,
    pub maturity: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
    /// Level-0 base time steps $M_0 \ge 1$.
    pub base_steps: usize,
    /// Integrated-variance quadrature rule (`ExactMeanSimpson` default).
    pub integrated_var_rule: HestonIntegratedVarRule,
    /// Analytically integrate out the orthogonal Brownian motion $W^{(\perp)}$
    /// via Romano–Touzi conditional Black–Scholes for European & Digital payoffs
    /// (cuts Sobol dimension in half and renders payoffs $C^\infty$-smooth).
    pub use_conditional_pre_integration: bool,
    /// Apply Giles–Szpruch antithetic swapping of consecutive fine half-steps
    /// $\frac{1}{2}(P_\ell^{(+)} + P_\ell^{(-)}) - P_{\ell-1}$.
    pub antithetic_fine_pair: bool,
}

impl<T: Real> HestonMlqmcSpec<T> {
    /// Construct a standard Heston MLQMC specification with exact-mean Simpson
    /// integrated variance, Romano–Touzi pre-integration, and antithetic fine coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spot: T,
        rate: T,
        dividend: T,
        maturity: T,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
        rho: T,
        base_steps: usize,
    ) -> Self {
        Self {
            spot,
            rate,
            dividend,
            maturity,
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
            base_steps,
            integrated_var_rule: HestonIntegratedVarRule::ExactMeanSimpson,
            use_conditional_pre_integration: true,
            antithetic_fine_pair: true,
        }
    }
}

/// Output of a single Smooth-$C^2$ Andersen-QE step (exposed for direct
/// smoothness, moment, positivity, and AD verification).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothQeStepResult<T = f64> {
    pub next_v: T,
    pub excess_log_return: T,
    pub orthogonal_integrated_var: T,
    pub psi: T,
    pub blend_weight: T,
}

// ---------------------------------------------------------------------------
// Generic Smooth-C^2 Andersen-QE Step Kernel (shared by <T: Real> & TapeVar8)
// ---------------------------------------------------------------------------

pub(crate) struct PreparedHeston<S: MlqmcScalar> {
    pub(crate) spot: S,
    pub(crate) log_spot: S,
    pub(crate) rate: S,
    pub(crate) div: S,
    pub(crate) maturity: S,
    pub(crate) df: S,
    pub(crate) v0: S,
    pub(crate) kappa: S,
    pub(crate) theta: S,
    pub(crate) sigma_v: S,
    pub(crate) rho: S,
    pub(crate) one_minus_rho2: S,
    pub(crate) base_steps: usize,
    pub(crate) rule: HestonIntegratedVarRule,
    pub(crate) use_cond_pre: bool,
    pub(crate) antithetic_fine_pair: bool,
    pub(crate) deterministic_vol: bool,
}

#[derive(Clone, Copy)]
struct QeTimeStepConstants<S: MlqmcScalar> {
    dt: S,
    decay: S,
    decay_integral: S,
    immigration: S,
    gamma: S,
    c0_iv: S,
    a_sigma: S,
}

impl<S: MlqmcScalar> PreparedHeston<S> {
    fn step_constants(&self, n_steps: usize) -> QeTimeStepConstants<S> {
        let dt = self.maturity.div_f64(n_steps as f64);
        let x = self.kappa * dt;
        let x_val = x.primal_lanes()[0];
        let decay = (-x).exp();
        let loss = -(-x).exp_m1();
        let decay_integral = if x_val < 1e-4 {
            // dt * (1 - x/2 + x^2/6 - x^3/24 + x^4/120)
            let p = S::one() - x.mul_f64(0.5) + (x * x).mul_f64(1.0 / 6.0)
                - (x * x * x).mul_f64(1.0 / 24.0)
                + (x * x * x * x).mul_f64(1.0 / 120.0);
            dt * p
        } else {
            loss / self.kappa
        };
        let immigration = self.theta * loss;

        let (gamma, c0_iv) = match self.rule {
            HestonIntegratedVarRule::Trapezoidal => (S::from_f64(0.5), S::zero()),
            HestonIntegratedVarRule::ExactMeanSimpson => {
                // gamma = tanh(x/2) / x = (1 - e^{-x}) / (x * (1 + e^{-x})).
                let gamma = if x_val < 1e-4 {
                    let x2 = x * x;
                    S::from_f64(0.5) - x2.mul_f64(1.0 / 24.0) + (x2 * x2).mul_f64(1.0 / 240.0)
                } else {
                    (x.mul_f64(0.5)).tanh() / x
                };
                // c0 = theta * dt * (1 - 2 * gamma) >= 0.
                let one_m_2g = if x_val < 1e-4 {
                    let x2 = x * x;
                    x2.mul_f64(1.0 / 12.0) - (x2 * x2).mul_f64(1.0 / 120.0)
                } else {
                    S::one() - gamma.mul_f64(2.0)
                };
                (gamma, self.theta * dt * one_m_2g)
            }
        };

        // Martingale coefficient A * sigma_v = rho * (1 + gamma * kappa * dt - 0.5 * gamma * rho * sigma_v * dt).
        let a_sigma = if self.deterministic_vol {
            S::zero()
        } else {
            self.rho * (S::one() + gamma * x - (gamma * self.rho * self.sigma_v * dt).mul_f64(0.5))
        };

        QeTimeStepConstants {
            dt,
            decay,
            decay_integral,
            immigration,
            gamma,
            c0_iv,
            a_sigma,
        }
    }
}

/// Cancellation-free `ln(Phi(-z))` using `Real::norm_cdf(-z)` in the normal domain
/// and a smooth asymptotic tail for extreme `z > 25.0`.
#[inline]
fn smooth_log_right_tail<S: MlqmcScalar>(z: S, valid_lanes: usize) -> S {
    let lanes = valid_lanes.min(S::LANES);
    let any_extreme = z.primal_lanes()[..lanes].iter().any(|&zv| zv > 25.0);
    if !any_extreme {
        return (-z).norm_cdf().ln();
    }
    let z_mid = z.min_val(S::from_f64(25.0));
    let exact_mid = (-z_mid).norm_cdf().ln();

    let z_hi = z.max_val(S::from_f64(25.0));
    let inv2 = S::one() / (z_hi * z_hi);
    let poly = S::one() - inv2 + (inv2 * inv2).mul_f64(3.0) - (inv2 * inv2 * inv2).mul_f64(15.0);
    let asymp =
        -(z_hi * z_hi).mul_f64(0.5) - S::from_f64(0.5 * std::f64::consts::TAU.ln()) - z_hi.ln()
            + poly.ln();
    (z - S::from_f64(25.0)).select_ge_zero(asymp, exact_mid)
}

/// Execute one $C^2$-quintic-blended Andersen QE-M variance and excess log-return step.
#[inline]
fn advance_smooth_qe_step<S: MlqmcScalar>(
    h: &PreparedHeston<S>,
    c: &QeTimeStepConstants<S>,
    v: S,
    z_v: S,
    valid_lanes: usize,
) -> Result<SmoothQeStepResult<S>, MlqmcError> {
    let start = v * c.decay;
    let m = start + c.immigration;
    if h.deterministic_vol || any_active_lane_le(m, 0.0, valid_lanes) {
        if h.deterministic_vol {
            let iv_total = c.c0_iv + c.gamma * c.dt * (v + m);
            let iv_perp = h.one_minus_rho2 * iv_total;
            return Ok(SmoothQeStepResult {
                next_v: m.max_val(S::zero()),
                excess_log_return: S::zero(),
                orthogonal_integrated_var: iv_perp.max_val(S::zero()),
                psi: S::zero(),
                blend_weight: S::zero(),
            });
        }
        return Err(MlqmcError::Numerical(
            "Heston conditional mean variance reached zero",
        ));
    }

    // s^2 = sigma_v^2 * decay_integral * (v * decay + 0.5 * theta * loss).
    // Normalize inside sqrt by m so scaled_sd / sqrt(m) = sqrt(psi) has zero cancellation.
    let half_ratio = S::from_f64(0.5) + (start / m).mul_f64(0.5);
    let t_factor = (c.decay_integral * half_ratio).sqrt();
    let scaled_sd = h.sigma_v * t_factor;
    let psi = (scaled_sd * scaled_sd) / m;

    // C^2 quintic blend weight on psi in [1.2, 1.8]: w = 0 for psi <= 1.2, w = 1 for psi >= 1.8.
    let w = psi.smooth_heaviside_c2(S::from_f64(QE_PSI_MID), QE_PSI_HALF_WIDTH);
    let one_m_w = S::one() - w;

    let lanes = valid_lanes.min(S::LANES);
    let psi_arr = psi.primal_lanes();
    let any_quad_active = psi_arr[..lanes]
        .iter()
        .any(|&p| p < QE_PSI_MID + QE_PSI_HALF_WIDTH);
    let any_exp_active = psi_arr[..lanes]
        .iter()
        .any(|&p| p > QE_PSI_MID - QE_PSI_HALF_WIDTH);

    // --- Quadratic branch (exact for psi <= 1.2, smooth on psi <= 1.8) ---
    let psi_q = psi.min_val(S::from_f64(QE_PSI_QUAD_CLAMP));
    let r = (S::one() - psi_q.mul_f64(0.5)).sqrt();
    let unit = t_factor / (S::one() + r).mul_f64(2.0).sqrt();
    let sa = h.sigma_v * unit;
    let mu = (m * r).sqrt();
    let amp = c.a_sigma * unit;
    let h_q = amp * sa;
    let beta_q = amp * mu;
    let den_q_raw = S::one() - h_q.mul_f64(2.0);
    if any_quad_active {
        let den_arr = den_q_raw.primal_lanes();
        for lane in 0..lanes {
            if psi_arr[lane] < QE_PSI_MID + QE_PSI_HALF_WIDTH
                && (!den_arr[lane].is_finite() || den_arr[lane] <= QE_DEN_TOL)
            {
                return Err(MlqmcError::Numerical(
                    "Heston QE-M quadratic exponential moment does not exist; increase base_steps",
                ));
            }
        }
    }
    let den_q = den_q_raw.max_val(S::from_f64(1e-6));
    let draw_q = mu + sa * z_v;
    let v_quad = draw_q * draw_q;
    let excess_quad =
        (beta_q * (z_v - beta_q / den_q)).mul_f64(2.0) + h_q * z_v * z_v + den_q.ln().mul_f64(0.5);

    // --- Exponential + point-mass branch (exact for psi >= 1.8, smooth on psi >= 1.2) ---
    let psi_e = psi.max_val(S::from_f64(QE_PSI_EXP_CLAMP));
    let scale = (m * (psi_e + S::one())).mul_f64(0.5);
    let q_prob = S::from_f64(2.0) / (psi_e + S::one());
    let log_tail = smooth_log_right_tail(z_v, valid_lanes);
    let draw_e = (q_prob.ln() - log_tail).max_val(S::zero());
    let v_exp = scale * draw_e;
    let rel_e = (c.a_sigma / h.sigma_v) * scale;
    let den_e_raw = S::one() - rel_e;
    if any_exp_active {
        let den_arr = den_e_raw.primal_lanes();
        for lane in 0..lanes {
            if psi_arr[lane] > QE_PSI_MID - QE_PSI_HALF_WIDTH
                && (!den_arr[lane].is_finite() || den_arr[lane] <= QE_DEN_TOL)
            {
                return Err(MlqmcError::Numerical(
                    "Heston QE-M exponential moment does not exist; increase base_steps",
                ));
            }
        }
    }
    let den_e = den_e_raw.max_val(S::from_f64(1e-6));
    let log_mgf_e = (q_prob * (rel_e / den_e)).ln_1p();
    let excess_exp = rel_e * draw_e - log_mgf_e;

    // C^2 quintic convex combination (guarantees next_v >= 0 everywhere).
    let next_v = one_m_w * v_quad + w * v_exp;
    let excess = one_m_w * excess_quad + w * excess_exp;

    // Integrated orthogonal variance over [t, t + dt].
    let iv_total = c.c0_iv + c.gamma * c.dt * (v + next_v);
    let iv_perp = (h.one_minus_rho2 * iv_total).max_val(S::zero());

    Ok(SmoothQeStepResult {
        next_v,
        excess_log_return: excess,
        orthogonal_integrated_var: iv_perp,
        psi,
        blend_weight: w,
    })
}

/// Evaluate Black–Scholes call/put or digital given forward `F_cond`, strike `K`,
/// total orthogonal variance `iv_total`, and discount factor `df`.
#[inline]
fn conditional_bs_payoff<S: MlqmcScalar>(
    df: S,
    f_cond: S,
    iv_total: S,
    payoff: &HestonMlqmcPayoff<S>,
) -> S {
    let eps_var = S::from_f64(1e-24);
    let var_safe = iv_total.max_val(eps_var);
    let std_dev = var_safe.sqrt();
    let has_vol = iv_total - S::from_f64(1e-20);

    match payoff {
        HestonMlqmcPayoff::EuropeanCall { strike } => {
            let d1 = ((f_cond / *strike).ln() + var_safe.mul_f64(0.5)) / std_dev;
            let d2 = d1 - std_dev;
            let bs = f_cond * d1.norm_cdf() - *strike * d2.norm_cdf();
            let det = (f_cond - *strike).max_val(S::zero());
            df * has_vol.select_ge_zero(bs, det)
        }
        HestonMlqmcPayoff::EuropeanPut { strike } => {
            let d1 = ((f_cond / *strike).ln() + var_safe.mul_f64(0.5)) / std_dev;
            let d2 = d1 - std_dev;
            let bs = *strike * (-d2).norm_cdf() - f_cond * (-d1).norm_cdf();
            let det = (*strike - f_cond).max_val(S::zero());
            df * has_vol.select_ge_zero(bs, det)
        }
        HestonMlqmcPayoff::DigitalCall { strike, payout } => {
            let d2 = ((f_cond / *strike).ln() - var_safe.mul_f64(0.5)) / std_dev;
            let bs = *payout * d2.norm_cdf();
            let det = (f_cond - *strike).select_ge_zero(*payout, S::zero());
            df * has_vol.select_ge_zero(bs, det)
        }
        HestonMlqmcPayoff::DigitalPut { strike, payout } => {
            let d2 = ((f_cond / *strike).ln() - var_safe.mul_f64(0.5)) / std_dev;
            let bs = *payout * (-d2).norm_cdf();
            let det = (*strike - f_cond).select_ge_zero(*payout, S::zero());
            df * has_vol.select_ge_zero(bs, det)
        }
        _ => unreachable!(),
    }
}

#[inline]
fn heston_uses_1factor<S: MlqmcScalar>(
    h: &PreparedHeston<S>,
    payoff: &HestonMlqmcPayoff<S>,
) -> bool {
    h.use_cond_pre
        && matches!(
            payoff,
            HestonMlqmcPayoff::EuropeanCall { .. }
                | HestonMlqmcPayoff::EuropeanPut { .. }
                | HestonMlqmcPayoff::DigitalCall { .. }
                | HestonMlqmcPayoff::DigitalPut { .. }
        )
}

#[allow(clippy::too_many_arguments)]
fn eval_heston_single_path<S: MlqmcScalar>(
    h: &PreparedHeston<S>,
    payoff: &HestonMlqmcPayoff<S>,
    unit_dw: &[S::Shock],
    n_steps: usize,
    factors: usize,
    swap_pairs: bool,
    valid_lanes: usize,
) -> Result<S, MlqmcError> {
    let c = h.step_constants(n_steps);
    let inv_sqrt_h_unit = (n_steps as f64).sqrt();
    let step_idx = |k: usize| -> usize { if swap_pairs { k ^ 1 } else { k } };

    if factors == 1 {
        // Romano–Touzi conditional Black–Scholes: drive variance with W^(v),
        // integrate W^(perp) out analytically.
        let mut v = h.v0;
        let mut sum_excess = S::zero();
        let mut sum_iv_perp = S::zero();
        for k in 0..n_steps {
            let idx = step_idx(k);
            let z_v = S::from_shock(unit_dw[idx]).mul_f64(inv_sqrt_h_unit);
            let step = advance_smooth_qe_step(h, &c, v, z_v, valid_lanes)?;
            v = step.next_v;
            sum_excess += step.excess_log_return;
            sum_iv_perp += step.orthogonal_integrated_var;
        }
        let f_cond = h.spot * ((h.rate - h.div) * h.maturity + sum_excess).exp();
        return Ok(conditional_bs_payoff(h.df, f_cond, sum_iv_perp, payoff));
    }

    // 2-factor pathwise simulation: factor 0 = W^(v), factor 1 = W^(perp).
    let mut v = h.v0;
    let mut log_s = h.log_spot;
    let carry_step = (h.rate - h.div) * c.dt;

    match payoff {
        HestonMlqmcPayoff::EuropeanCall { .. }
        | HestonMlqmcPayoff::EuropeanPut { .. }
        | HestonMlqmcPayoff::DigitalCall { .. }
        | HestonMlqmcPayoff::DigitalPut { .. } => {
            for k in 0..n_steps {
                let idx = step_idx(k);
                let z_v = S::from_shock(unit_dw[idx * 2]).mul_f64(inv_sqrt_h_unit);
                let z_p = S::from_shock(unit_dw[idx * 2 + 1]).mul_f64(inv_sqrt_h_unit);
                let step = advance_smooth_qe_step(h, &c, v, z_v, valid_lanes)?;
                let iv = step.orthogonal_integrated_var;
                let sqrt_iv = iv.max_val(S::zero()).sqrt();
                log_s += carry_step + step.excess_log_return - iv.mul_f64(0.5) + sqrt_iv * z_p;
                v = step.next_v;
            }
            let s_t = log_s.exp();
            let zero = S::zero();
            let raw = match payoff {
                HestonMlqmcPayoff::EuropeanCall { strike } => (s_t - *strike).max_val(zero),
                HestonMlqmcPayoff::EuropeanPut { strike } => (*strike - s_t).max_val(zero),
                HestonMlqmcPayoff::DigitalCall { strike, payout } => {
                    (s_t - *strike).select_ge_zero(*payout, zero)
                }
                HestonMlqmcPayoff::DigitalPut { strike, payout } => {
                    (*strike - s_t).select_ge_zero(*payout, zero)
                }
                _ => unreachable!(),
            };
            Ok(h.df * raw)
        }
        HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            let inv_n = 1.0 / (n_steps as f64);
            let mut avg = h.spot.mul_f64(0.5 * inv_n);
            for k in 0..n_steps {
                let idx = step_idx(k);
                let z_v = S::from_shock(unit_dw[idx * 2]).mul_f64(inv_sqrt_h_unit);
                let z_p = S::from_shock(unit_dw[idx * 2 + 1]).mul_f64(inv_sqrt_h_unit);
                let step = advance_smooth_qe_step(h, &c, v, z_v, valid_lanes)?;
                let iv = step.orthogonal_integrated_var;
                log_s += carry_step + step.excess_log_return - iv.mul_f64(0.5)
                    + iv.max_val(S::zero()).sqrt() * z_p;
                v = step.next_v;
                let w_k = if k + 1 == n_steps { 0.5 * inv_n } else { inv_n };
                avg += log_s.exp().mul_f64(w_k);
            }
            Ok(h.df * (avg - *strike).max_val(S::zero()))
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, barrier }
        | HestonMlqmcPayoff::UpAndOutCall { strike, barrier } => {
            let is_down = matches!(payoff, HestonMlqmcPayoff::DownAndOutCall { .. });
            let s0 = h.spot.primal_lanes()[0];
            let b0 = barrier.primal_lanes()[0];
            if (is_down && s0 <= b0) || (!is_down && s0 >= b0) {
                return Ok(S::zero());
            }
            let log_b = barrier.ln();
            let mut survival = S::one();
            for k in 0..n_steps {
                let idx = step_idx(k);
                let prev_log_s = log_s;
                let z_v = S::from_shock(unit_dw[idx * 2]).mul_f64(inv_sqrt_h_unit);
                let z_p = S::from_shock(unit_dw[idx * 2 + 1]).mul_f64(inv_sqrt_h_unit);
                let step = advance_smooth_qe_step(h, &c, v, z_v, valid_lanes)?;
                let iv_perp = step.orthogonal_integrated_var;
                let iv_total =
                    (c.c0_iv + c.gamma * c.dt * (v + step.next_v)).max_val(S::from_f64(1e-18));
                log_s += carry_step + step.excess_log_return - iv_perp.mul_f64(0.5)
                    + iv_perp.max_val(S::zero()).sqrt() * z_p;
                v = step.next_v;
                let d_prev = if is_down {
                    prev_log_s - log_b
                } else {
                    log_b - prev_log_s
                };
                let d_next = if is_down {
                    log_s - log_b
                } else {
                    log_b - log_s
                };
                let alive =
                    d_prev.select_ge_zero(d_next.select_ge_zero(S::one(), S::zero()), S::zero());
                let dp = d_prev.max_val(S::zero());
                let dn = d_next.max_val(S::zero());
                let expo = -(dp * dn).mul_f64(2.0) / iv_total;
                survival *= alive * (-expo.exp_m1());
            }
            Ok(h.df * survival * (log_s.exp() - *strike).max_val(S::zero()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_heston_coupled_sample<S: MlqmcScalar>(
    h: &PreparedHeston<S>,
    payoff: &HestonMlqmcPayoff<S>,
    level: usize,
    factors: usize,
    fine_unit_dw: &[S::Shock],
    coarse_unit_dw: Option<&[S::Shock]>,
    valid_lanes: usize,
) -> Result<S, MlqmcError> {
    let fine_steps = h.base_steps << level;
    if level == 0 {
        return eval_heston_single_path(
            h,
            payoff,
            fine_unit_dw,
            fine_steps,
            factors,
            false,
            valid_lanes,
        );
    }
    let coarse_steps = h.base_steps << (level - 1);
    let p_fine = if h.antithetic_fine_pair {
        let pos = eval_heston_single_path(
            h,
            payoff,
            fine_unit_dw,
            fine_steps,
            factors,
            false,
            valid_lanes,
        )?;
        let neg = eval_heston_single_path(
            h,
            payoff,
            fine_unit_dw,
            fine_steps,
            factors,
            true,
            valid_lanes,
        )?;
        (pos + neg).mul_f64(0.5)
    } else {
        eval_heston_single_path(
            h,
            payoff,
            fine_unit_dw,
            fine_steps,
            factors,
            false,
            valid_lanes,
        )?
    };
    let p_coarse = eval_heston_single_path(
        h,
        payoff,
        coarse_unit_dw.expect("coarse increments present at level >= 1"),
        coarse_steps,
        factors,
        false,
        valid_lanes,
    )?;
    Ok(p_fine - p_coarse)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_heston_generic<S: MlqmcScalar>(
    spot: S,
    rate: S,
    div: S,
    maturity: S,
    v0: S,
    kappa: S,
    theta: S,
    sigma_v: S,
    rho: S,
    base_steps: usize,
    rule: HestonIntegratedVarRule,
    use_cond_pre: bool,
    antithetic_fine_pair: bool,
    valid_lanes: usize,
) -> Result<PreparedHeston<S>, MlqmcError> {
    if base_steps == 0 {
        return Err(MlqmcError::InvalidInput("base_steps must be >= 1"));
    }
    if any_active_lane_le(spot, 0.0, valid_lanes)
        || any_active_lane_le(maturity, 0.0, valid_lanes)
        || !rate.all_lanes_finite(valid_lanes)
        || !div.all_lanes_finite(valid_lanes)
    {
        return Err(MlqmcError::InvalidInput(
            "Heston spot and maturity must be finite and positive; rate/div must be finite",
        ));
    }
    if any_active_lane_le(v0, -1e-15, valid_lanes)
        || v0.primal_lanes()[0] < 0.0
        || any_active_lane_le(kappa, 0.0, valid_lanes)
        || any_active_lane_le(theta, 0.0, valid_lanes)
        || any_active_lane_le(sigma_v, -1e-15, valid_lanes)
        || sigma_v.primal_lanes()[0] < 0.0
    {
        return Err(MlqmcError::InvalidInput(
            "Heston requires v0 >= 0, kappa > 0, theta > 0, sigma_v >= 0",
        ));
    }
    let rho0 = rho.primal_lanes()[0];
    if !rho.all_lanes_finite(valid_lanes) || !(-1.0..=1.0).contains(&rho0) {
        return Err(MlqmcError::InvalidInput(
            "Heston correlation rho must be finite and in [-1, 1]",
        ));
    }
    let deterministic_vol = sigma_v.primal_lanes()[0] <= 1e-15;
    let one_minus_rho2 = (S::one() - rho) * (S::one() + rho);
    Ok(PreparedHeston {
        spot,
        log_spot: spot.ln(),
        rate,
        div,
        maturity,
        df: (-rate * maturity).exp(),
        v0,
        kappa,
        theta,
        sigma_v,
        rho,
        one_minus_rho2,
        base_steps,
        rule,
        use_cond_pre,
        antithetic_fine_pair,
        deterministic_vol,
    })
}

pub(crate) fn validate_heston_payoff_generic<S: MlqmcScalar>(
    payoff: &HestonMlqmcPayoff<S>,
    valid_lanes: usize,
) -> Result<(), MlqmcError> {
    let check_pos = |x: S, msg: &'static str| -> Result<(), MlqmcError> {
        if any_active_lane_le(x, 0.0, valid_lanes) {
            Err(MlqmcError::InvalidInput(msg))
        } else {
            Ok(())
        }
    };
    match payoff {
        HestonMlqmcPayoff::EuropeanCall { strike }
        | HestonMlqmcPayoff::EuropeanPut { strike }
        | HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")
        }
        HestonMlqmcPayoff::DigitalCall { strike, payout }
        | HestonMlqmcPayoff::DigitalPut { strike, payout } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            if !payout.all_lanes_finite(valid_lanes) || payout.primal_lanes()[0] < 0.0 {
                return Err(MlqmcError::InvalidInput(
                    "digital payout must be finite and non-negative",
                ));
            }
            Ok(())
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, barrier }
        | HestonMlqmcPayoff::UpAndOutCall { strike, barrier } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            check_pos(*barrier, "barrier must be finite and strictly positive")
        }
    }
}

pub(crate) fn map_heston_payoff_real<T: Real>(
    p: &HestonMlqmcPayoff<T>,
) -> HestonMlqmcPayoff<RealScalar<T>> {
    match p {
        HestonMlqmcPayoff::EuropeanCall { strike } => HestonMlqmcPayoff::EuropeanCall {
            strike: RealScalar(*strike),
        },
        HestonMlqmcPayoff::EuropeanPut { strike } => HestonMlqmcPayoff::EuropeanPut {
            strike: RealScalar(*strike),
        },
        HestonMlqmcPayoff::DigitalCall { strike, payout } => HestonMlqmcPayoff::DigitalCall {
            strike: RealScalar(*strike),
            payout: RealScalar(*payout),
        },
        HestonMlqmcPayoff::DigitalPut { strike, payout } => HestonMlqmcPayoff::DigitalPut {
            strike: RealScalar(*strike),
            payout: RealScalar(*payout),
        },
        HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            HestonMlqmcPayoff::ArithmeticAsianCall {
                strike: RealScalar(*strike),
            }
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, barrier } => {
            HestonMlqmcPayoff::DownAndOutCall {
                strike: RealScalar(*strike),
                barrier: RealScalar(*barrier),
            }
        }
        HestonMlqmcPayoff::UpAndOutCall { strike, barrier } => HestonMlqmcPayoff::UpAndOutCall {
            strike: RealScalar(*strike),
            barrier: RealScalar(*barrier),
        },
    }
}

#[inline]
pub(crate) fn heston_level_sample_steps(
    base_steps: usize,
    level: usize,
    antithetic_fine_pair: bool,
) -> f64 {
    if level == 0 {
        base_steps as f64
    } else if antithetic_fine_pair {
        (5 * (base_steps << (level - 1))) as f64
    } else {
        (3 * (base_steps << (level - 1))) as f64
    }
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

struct HestonMlqmcEvaluator {
    heston: PreparedHeston<RealScalar<f64>>,
    payoff: HestonMlqmcPayoff<RealScalar<f64>>,
    factors: usize,
    cfg: MlqmcConfig,
    directions: Vec<Option<Arc<Vec<[u32; 32]>>>>,
    trees: Vec<Vec<Option<HierarchicalSobolTree>>>,
}

impl HestonMlqmcEvaluator {
    fn new(
        spec: &HestonMlqmcSpec<f64>,
        payoff: &HestonMlqmcPayoff<f64>,
        cfg: &MlqmcConfig,
    ) -> Result<Self, MlqmcError> {
        let heston = prepare_heston_generic(
            RealScalar(spec.spot),
            RealScalar(spec.rate),
            RealScalar(spec.dividend),
            RealScalar(spec.maturity),
            RealScalar(spec.v0),
            RealScalar(spec.kappa),
            RealScalar(spec.theta),
            RealScalar(spec.sigma_v),
            RealScalar(spec.rho),
            spec.base_steps,
            spec.integrated_var_rule,
            spec.use_conditional_pre_integration,
            spec.antithetic_fine_pair,
            1,
        )?;
        let payoff_s = map_heston_payoff_real(payoff);
        validate_heston_payoff_generic(&payoff_s, 1)?;
        let factors = if heston_uses_1factor(&heston, &payoff_s) {
            1
        } else {
            2
        };
        Ok(Self {
            heston,
            payoff: payoff_s,
            factors,
            cfg: cfg.clone(),
            directions: Vec::new(),
            trees: Vec::new(),
        })
    }

    fn ensure_tree(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
    ) -> Result<&mut HierarchicalSobolTree, MlqmcError> {
        let dim = MlqmcConfig::check_dimension(self.factors, self.heston.base_steps, level)?;
        if self.directions.len() <= level {
            self.directions.resize_with(level + 1, || None);
            self.trees.resize_with(level + 1, Vec::new);
        }
        let dirs = if let Some(existing) = &self.directions[level] {
            Arc::clone(existing)
        } else {
            let built = shared_sobol_directions(
                dim,
                self.cfg.sobol_family,
                self.cfg.direction_seed,
                self.cfg.scramble_mode,
            )?;
            self.directions[level] = Some(Arc::clone(&built));
            built
        };
        if self.trees[level].len() <= replicate {
            self.trees[level].resize_with(replicate + 1, || None);
        }
        if self.trees[level][replicate].is_none() {
            let stream = HierarchicalSobolStream::from_shared_directions(
                dirs,
                self.cfg.sobol_family,
                self.cfg.direction_seed,
                scramble_seed,
                self.cfg.scramble_mode,
            )?;
            let tree = HierarchicalSobolTree::from_stream(
                self.heston.base_steps,
                level,
                self.factors,
                1.0,
                stream,
            )?;
            self.trees[level][replicate] = Some(tree);
        }
        Ok(self.trees[level][replicate].as_mut().unwrap())
    }
}

impl MlqmcLevelEvaluator for HestonMlqmcEvaluator {
    fn eval_range(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(f64, f64), MlqmcError> {
        let cost_per = heston_level_sample_steps(
            self.heston.base_steps,
            level,
            self.heston.antithetic_fine_pair,
        );
        let _ = self.ensure_tree(level, replicate, scramble_seed)?;
        let tree = self.trees[level][replicate].as_mut().unwrap();
        let mut sum = 0.0;
        for i in 0..count {
            let inc = tree.sample_increments_at(start_ordinal + i)?;
            let y = eval_heston_coupled_sample(
                &self.heston,
                &self.payoff,
                level,
                self.factors,
                inc.fine_dw,
                inc.coarse_dw,
                1,
            )?
            .0;
            if !y.is_finite() {
                return Err(MlqmcError::Numerical("non-finite Heston MLQMC payoff"));
            }
            sum += y;
        }
        Ok((sum, cost_per * (count as f64)))
    }
}

/// Adaptive Giles–Waterhouse MLQMC pricer for the Smooth-$C^2$ Andersen-QE Heston model.
pub fn try_price_heston_mlqmc(
    spec: &HestonMlqmcSpec<f64>,
    payoff: &HestonMlqmcPayoff<f64>,
    cfg: &MlqmcConfig,
) -> Result<MlqmcReport, MlqmcError> {
    cfg.validate()?;
    let mut eval = HestonMlqmcEvaluator::new(spec, payoff, cfg)?;
    adaptive_mlqmc(cfg, &mut eval)
}

/// Generic `<T: Real>` fixed-allocation Smooth-$C^2$ Andersen-QE Heston MLQMC
/// pricer supporting `f64`, `Dual`, `Dual2`, and `TapeVar` with automatic
/// [`TapeScope::rollback_on_err`].
pub fn try_price_heston_mlqmc_real<T: Real>(
    spec: &HestonMlqmcSpec<T>,
    payoff: &HestonMlqmcPayoff<T>,
    alloc: &MlqmcFixedAllocation,
) -> Result<T, MlqmcError> {
    TapeScope::rollback_on_err(|| {
        alloc.validate()?;
        let heston = prepare_heston_generic(
            RealScalar(spec.spot),
            RealScalar(spec.rate),
            RealScalar(spec.dividend),
            RealScalar(spec.maturity),
            RealScalar(spec.v0),
            RealScalar(spec.kappa),
            RealScalar(spec.theta),
            RealScalar(spec.sigma_v),
            RealScalar(spec.rho),
            spec.base_steps,
            spec.integrated_var_rule,
            spec.use_conditional_pre_integration,
            spec.antithetic_fine_pair,
            1,
        )?;
        let payoff_s = map_heston_payoff_real(payoff);
        validate_heston_payoff_generic(&payoff_s, 1)?;
        let factors = if heston_uses_1factor(&heston, &payoff_s) {
            1
        } else {
            2
        };

        let mut total = RealScalar(T::zero());
        for (level, &m_l) in alloc.log2_points_per_level.iter().enumerate() {
            let dim = MlqmcConfig::check_dimension(factors, heston.base_steps, level)?;
            let dirs = shared_sobol_directions(
                dim,
                alloc.sobol_family,
                alloc.direction_seed,
                alloc.scramble_mode,
            )?;
            let n_points = 1_u32 << m_l;
            let mut level_sum = RealScalar(T::zero());
            for r in 0..alloc.replicates {
                let scramble_seed = derive_mlqmc_scramble_seed(alloc.seed, level, r);
                let stream = HierarchicalSobolStream::from_shared_directions(
                    Arc::clone(&dirs),
                    alloc.sobol_family,
                    alloc.direction_seed,
                    scramble_seed,
                    alloc.scramble_mode,
                )?;
                let mut tree = HierarchicalSobolTree::from_stream(
                    heston.base_steps,
                    level,
                    factors,
                    1.0,
                    stream,
                )?;
                let mut rep_sum = RealScalar(T::zero());
                for ordinal in 0..n_points {
                    let inc = tree.sample_increments_at(ordinal)?;
                    let y = eval_heston_coupled_sample(
                        &heston,
                        &payoff_s,
                        level,
                        factors,
                        inc.fine_dw,
                        inc.coarse_dw,
                        1,
                    )?;
                    if !y.all_lanes_finite(1) {
                        return Err(MlqmcError::Numerical(
                            "non-finite AD lane in Heston MLQMC evaluation",
                        ));
                    }
                    rep_sum += y;
                }
                level_sum += rep_sum.div_f64(n_points as f64);
            }
            total += level_sum.div_f64(alloc.replicates as f64);
        }

        if !total.all_lanes_finite(1) {
            return Err(MlqmcError::Numerical(
                "non-finite AD output in Heston MLQMC pricer",
            ));
        }
        Ok(total.0)
    })
}

/// Evaluate a single Smooth-$C^2$ Andersen-QE transition step generically over
/// `<T: Real>` (useful for verifying $C^2$ blending smoothness across
/// $\psi \in [1.2, 1.8]$ and positivity in Feller-violating regimes).
#[allow(clippy::too_many_arguments)]
pub fn try_evaluate_smooth_qe_step_real<T: Real>(
    v: T,
    z_v: T,
    dt: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
    rule: HestonIntegratedVarRule,
) -> Result<SmoothQeStepResult<T>, MlqmcError> {
    TapeScope::rollback_on_err(|| {
        if !v.all_lanes_finite()
            || v.val() < 0.0
            || !z_v.all_lanes_finite()
            || !dt.all_lanes_finite()
            || dt.val() <= 0.0
        {
            return Err(MlqmcError::InvalidInput(
                "invalid state, shock, or time step for Smooth-QE step",
            ));
        }
        let h = prepare_heston_generic(
            RealScalar(T::one()),
            RealScalar(T::zero()),
            RealScalar(T::zero()),
            RealScalar(dt),
            RealScalar(v),
            RealScalar(kappa),
            RealScalar(theta),
            RealScalar(sigma_v),
            RealScalar(rho),
            1,
            rule,
            true,
            false,
            1,
        )?;
        let c = h.step_constants(1);
        let res = advance_smooth_qe_step(&h, &c, RealScalar(v), RealScalar(z_v), 1)?;
        let out = SmoothQeStepResult {
            next_v: res.next_v.0,
            excess_log_return: res.excess_log_return.0,
            orthogonal_integrated_var: res.orthogonal_integrated_var.0,
            psi: res.psi.0,
            blend_weight: res.blend_weight.0,
        };
        if !out.next_v.all_lanes_finite()
            || !out.excess_log_return.all_lanes_finite()
            || !out.orthogonal_integrated_var.all_lanes_finite()
        {
            return Err(MlqmcError::Numerical(
                "non-finite AD lane in Smooth-QE step",
            ));
        }
        Ok(out)
    })
}
