//! Coupled Multi-Level Smooth-$C^2$ Andersen-QE Heston MLQMC Engine.
//!
//! Maps shared hierarchical variance increments $(\Delta W_v^{(f,1)}, \Delta W_v^{(f,2)})$
//! and $\Delta W_v^{(c)} = \Delta W_v^{(f,1)} + \Delta W_v^{(f,2)}$ through a
//! $C^2$-quintic-blended Andersen Quadratic-Exponential (QE-M) transition across
//! $\psi \in [1.2, 1.8]$ with cancellation-free right tail `norm_cdf(-z_v)` and
//! mean-matched or trapezoidal integrated-variance quadrature.
//!
//! The variance stays nonnegative. The blend weight is twice continuously
//! differentiable. The exponential branch retains its atom at zero and the
//! sampled transition has a kink at that atom's threshold.

use super::allocator::{BlockEvaluator, adaptive_blocks};
use super::bridge::{SobolLevelParams, SobolTreeCache};
use super::gbm_local_vol::bridge_survival_1d;
use super::{
    MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcReport, MlqmcScalar, RealScalar,
    any_active_lane_le,
};
use crate::MonteCarloMoments;
use ql_ad::{Real, TapeScope};

/// Center and half-width of the $C^2$ quintic QE blending interval $\psi \in [1.2, 1.8]$.
const QE_PSI_MID: f64 = 1.5;
const QE_PSI_HALF_WIDTH: f64 = 0.3;
const QE_PSI_QUAD_CLAMP: f64 = 1.9;
const QE_PSI_EXP_CLAMP: f64 = 1.1;

/// Integrated-variance quadrature rule for the Heston log-spot transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HestonIntegratedVarRule {
    /// Exact-mean Simpson/CIR quadrature:
    /// $\int_t^{t+h} V_u\,du \approx c_0 + \gamma h (V_t + V_{t+h})$ with
    /// $\gamma = \frac{\tanh(\kappa h / 2)}{\kappa h}$ and
    /// $c_0 = \theta h (1 - 2\gamma) \ge 0$, reproducing the exact conditional
    /// CIR mean $\mathbb{E}[\int_t^{t+h} V_u\,du \mid V_t]$ to all orders in
    /// $\kappa h$. Orthogonal variance vanishes at perfect correlation.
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
    /// via Romano–Touzi conditional Black–Scholes for European and digital payoffs.
    /// This halves the Sobol dimension and smooths the payoff for positive
    /// orthogonal variance. At zero width both sampled digital ties pay.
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

impl<S: MlqmcScalar> QeTimeStepConstants<S> {
    fn integral(&self, start: S, end: S) -> S {
        let w = self.gamma * self.dt;
        // A very short step can lose the half-step or overflow an
        // endpoint sum even though the integral itself fits.
        if w.primal_lanes()[0] < f64::MIN_POSITIVE {
            return self.c0_iv + (start.midpoint(end) * self.dt) * self.gamma.mul_f64(2.);
        }
        let endpoints = start + end;
        self.c0_iv
            + if endpoints.all_lanes_finite(S::LANES) {
                w * endpoints
            } else {
                w * start + w * end
            }
    }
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
        let a_sigma =
            self.rho * (S::one() + gamma * x - (gamma * self.rho * self.sigma_v * dt).mul_f64(0.5));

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
    if any_active_lane_le(m, 0.0, valid_lanes) {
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
    let w = psi
        .smooth_heaviside_c2(S::from_f64(QE_PSI_MID), QE_PSI_HALF_WIDTH)
        .max_val(S::zero())
        .min_val(S::one());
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
    // Scale the Gaussian part by the conditional integrated variance.
    // The projected CIR endpoint has variance (1 + gamma*kappa*dt)^2 vf,
    // which can differ materially from E[IV] even at sigma_v = 0.
    let expected_iv = c.integral(v, m);
    let adjust = (c.gamma * c.dt * h.rho * scaled_sd * m.sqrt()).mul_f64(0.5);
    let beta_q = h.rho * (expected_iv.sqrt() - adjust) * (r / (S::one() + r).mul_f64(2.)).sqrt();
    let den_q_raw = S::one() - h_q.mul_f64(2.0);
    if any_quad_active {
        let den_arr = den_q_raw.primal_lanes();
        for lane in 0..lanes {
            if psi_arr[lane] < QE_PSI_MID + QE_PSI_HALF_WIDTH
                && (!den_arr[lane].is_finite() || den_arr[lane] <= 0.)
            {
                return Err(MlqmcError::Numerical(
                    "Heston QE-M quadratic exponential moment does not exist; increase base_steps",
                ));
            }
        }
    }
    let den_q = (-den_q_raw).select_ge_zero(S::one(), den_q_raw);
    let draw_q = mu + sa * z_v;
    let v_quad = draw_q * draw_q;
    // At small variance scales 1−2h can round to one, losing a first-order
    // martingale correction. Keep the change separate in both logarithms.
    // Bound |2h| using only model and grid inputs, identically in every lane.
    let bound = c.a_sigma.primal_lanes()[0].abs()
        * h.sigma_v.primal_lanes()[0]
        * c.decay_integral.primal_lanes()[0];
    let small = bound > 0. && bound < 1e-5;
    let log_den = if small {
        h_q.mul_f64(-2.).ln_1p()
    } else {
        den_q.ln()
    };
    let excess_quad =
        (beta_q * (z_v - beta_q / den_q)).mul_f64(2.0) + h_q * z_v * z_v + log_den.mul_f64(0.5);

    // --- Exponential + point-mass branch (exact for psi >= 1.8, smooth on psi >= 1.2) ---
    // Guard `/ h.sigma_v` behind `any_exp_active` so `sigma_v -> 0+` and `sigma_v == 0.0`
    // flow smoothly through the cancellation-free quadratic branch without division by zero.
    let (next_v, excess) = if any_exp_active {
        let psi_e = psi.max_val(S::from_f64(QE_PSI_EXP_CLAMP));
        let scale = (m * (psi_e + S::one())).mul_f64(0.5);
        let q_prob = S::from_f64(2.0) / (psi_e + S::one());
        let log_tail = smooth_log_right_tail(z_v, valid_lanes);
        let draw_e = (q_prob.ln() - log_tail).max_val(S::zero());
        let v_exp = scale * draw_e;
        // A positive psi requires positive sigma_v, shared by every lane.
        let rel_e = (c.a_sigma / h.sigma_v) * scale;
        let den_e_raw = S::one() - rel_e;
        let den_arr = den_e_raw.primal_lanes();
        for lane in 0..lanes {
            if psi_arr[lane] > QE_PSI_MID - QE_PSI_HALF_WIDTH
                && (!den_arr[lane].is_finite() || den_arr[lane] <= 0.)
            {
                return Err(MlqmcError::Numerical(
                    "Heston QE-M exponential moment does not exist; increase base_steps",
                ));
            }
        }
        let den_e = (-den_e_raw).select_ge_zero(S::one(), den_e_raw);
        let log_mgf_e = (q_prob * (rel_e / den_e)).ln_1p();
        let excess_exp = rel_e * draw_e - log_mgf_e;

        // The weight is fixed before the shock. Blend the unit-mean stock
        // multipliers in cash to preserve the martingale. Exclude inactive
        // SIMD branches before taking the log-sum-exp pivot.
        let q = (-one_m_w).select_ge_zero(excess_exp, excess_quad);
        let e = (-w).select_ge_zero(excess_quad, excess_exp);
        let pivot = q.max_val(e);
        let excess = if small {
            pivot + (one_m_w * (q - pivot).exp_m1() + w * (e - pivot).exp_m1()).ln_1p()
        } else {
            pivot + (one_m_w * (q - pivot).exp() + w * (e - pivot).exp()).ln()
        };
        (one_m_w * v_quad + w * v_exp, excess)
    } else {
        (v_quad, excess_quad)
    };

    // Integrated orthogonal variance over [t, t + dt].
    let iv_total = c.integral(v, next_v);
    let iv_perp = (h.one_minus_rho2 * iv_total).max_val(S::zero());

    Ok(SmoothQeStepResult {
        next_v,
        excess_log_return: excess,
        orthogonal_integrated_var: iv_perp,
        psi,
        blend_weight: w,
    })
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
        let carry = (h.rate - h.div) * h.maturity + sum_excess;
        let (strike, is_call, payout) = match *payoff {
            HestonMlqmcPayoff::EuropeanCall { strike } => (strike, true, None),
            HestonMlqmcPayoff::EuropeanPut { strike } => (strike, false, None),
            HestonMlqmcPayoff::DigitalCall { strike, payout } => (strike, true, Some(payout)),
            HestonMlqmcPayoff::DigitalPut { strike, payout } => (strike, false, Some(payout)),
            _ => unreachable!(),
        };
        let cash = payout.map_or(h.df, |p| h.df * p);
        return Ok(S::conditional_black(
            [h.spot, strike, carry, sum_iv_perp.sqrt(), cash],
            is_call,
            payout.is_some(),
        ));
    }

    // With two sampled factors all payoffs share one stock path. For a
    // narrow law work in log(S/S₀), accumulating Asian moves from S₀.
    let s0 = h.spot.primal_lanes()[0];
    let centered = h.v0.primal_lanes()[0].max(h.theta.primal_lanes()[0])
        * h.maturity.primal_lanes()[0]
        <= 1e-8
        && (h.rate.primal_lanes()[0] - h.div.primal_lanes()[0]).abs()
            * h.maturity.primal_lanes()[0]
            <= 0.01;
    let barrier = match *payoff {
        HestonMlqmcPayoff::DownAndOutCall { barrier, .. }
        | HestonMlqmcPayoff::UpAndOutCall { barrier, .. } => {
            let down = matches!(payoff, HestonMlqmcPayoff::DownAndOutCall { .. });
            let b0 = barrier.primal_lanes()[0];
            if (down && s0 <= b0) || (!down && s0 >= b0) {
                return Ok(S::zero());
            }
            Some((
                super::log_level(barrier, h.spot, h.log_spot, centered),
                down,
            ))
        }
        _ => None,
    };
    let asian = matches!(payoff, HestonMlqmcPayoff::ArithmeticAsianCall { .. });
    let observation = |x: S| {
        if centered {
            h.spot * x.exp_m1()
        } else {
            x.exp()
        }
    };
    let inv_n = 1.0 / (n_steps as f64);
    let mut avg = if asian && !centered {
        h.spot.mul_f64(0.5 * inv_n)
    } else {
        S::zero()
    };
    let mut v = h.v0;
    let mut log_s = if centered { S::zero() } else { h.log_spot };
    let mut survival = S::one();
    let carry_step = (h.rate - h.div) * c.dt;

    for k in 0..n_steps {
        let idx = step_idx(k);
        let before = log_s;
        let z_v = S::from_shock(unit_dw[idx * 2]).mul_f64(inv_sqrt_h_unit);
        let z_p = S::from_shock(unit_dw[idx * 2 + 1]).mul_f64(inv_sqrt_h_unit);
        let step = advance_smooth_qe_step(h, &c, v, z_v, valid_lanes)?;
        let iv = step.orthogonal_integrated_var;
        log_s += carry_step + step.excess_log_return - iv.mul_f64(0.5)
            + iv.max_val(S::zero()).sqrt() * z_p;
        if asian {
            let w = if k + 1 == n_steps { 0.5 * inv_n } else { inv_n };
            avg += observation(log_s).mul_f64(w);
        }
        if let Some((b, down)) = barrier {
            survival *= bridge_survival_1d(before, log_s, b, c.integral(v, step.next_v), down);
        }
        v = step.next_v;
    }
    let value = if asian { avg } else { observation(log_s) };
    let residual = |k: S| if centered { k - h.spot } else { k };
    let zero = S::zero();
    let raw = match *payoff {
        HestonMlqmcPayoff::EuropeanCall { strike }
        | HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            (value - residual(strike)).max_val(zero)
        }
        HestonMlqmcPayoff::EuropeanPut { strike } => (residual(strike) - value).max_val(zero),
        HestonMlqmcPayoff::DigitalCall { strike, payout } => {
            (value - residual(strike)).select_ge_zero(payout, zero)
        }
        HestonMlqmcPayoff::DigitalPut { strike, payout } => {
            (residual(strike) - value).select_ge_zero(payout, zero)
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, .. }
        | HestonMlqmcPayoff::UpAndOutCall { strike, .. } => {
            return Ok(h.df * survival * (value - residual(strike)).max_val(zero));
        }
    };
    Ok(h.df * raw)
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
        pos.midpoint(neg)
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
    })
}

pub(crate) fn prepare_heston_payoff_generic<S: MlqmcScalar>(
    h: &mut PreparedHeston<S>,
    payoff: &mut HestonMlqmcPayoff<S>,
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
        HestonMlqmcPayoff::EuropeanCall { strike } | HestonMlqmcPayoff::EuropeanPut { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            if let Some((spot, k)) =
                super::discounted_european(h.spot, *strike, h.rate, h.div, h.maturity)
            {
                h.spot = spot;
                h.log_spot -= h.div * h.maturity;
                h.rate = S::zero();
                h.div = S::zero();
                h.df = S::one();
                *strike = k;
            }
            Ok(())
        }
        HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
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

pub(crate) fn map_heston_payoff<A: Copy, B>(
    p: &HestonMlqmcPayoff<A>,
    mut f: impl FnMut(A) -> B,
) -> HestonMlqmcPayoff<B> {
    match p {
        HestonMlqmcPayoff::EuropeanCall { strike } => {
            HestonMlqmcPayoff::EuropeanCall { strike: f(*strike) }
        }
        HestonMlqmcPayoff::EuropeanPut { strike } => {
            HestonMlqmcPayoff::EuropeanPut { strike: f(*strike) }
        }
        HestonMlqmcPayoff::DigitalCall { strike, payout } => HestonMlqmcPayoff::DigitalCall {
            strike: f(*strike),
            payout: f(*payout),
        },
        HestonMlqmcPayoff::DigitalPut { strike, payout } => HestonMlqmcPayoff::DigitalPut {
            strike: f(*strike),
            payout: f(*payout),
        },
        HestonMlqmcPayoff::ArithmeticAsianCall { strike } => {
            HestonMlqmcPayoff::ArithmeticAsianCall { strike: f(*strike) }
        }
        HestonMlqmcPayoff::DownAndOutCall { strike, barrier } => {
            HestonMlqmcPayoff::DownAndOutCall {
                strike: f(*strike),
                barrier: f(*barrier),
            }
        }
        HestonMlqmcPayoff::UpAndOutCall { strike, barrier } => HestonMlqmcPayoff::UpAndOutCall {
            strike: f(*strike),
            barrier: f(*barrier),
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

type HestonInputs<T> = (
    PreparedHeston<RealScalar<T>>,
    HestonMlqmcPayoff<RealScalar<T>>,
    usize,
);

fn prepare_heston<T: Real>(
    spec: &HestonMlqmcSpec<T>,
    payoff: &HestonMlqmcPayoff<T>,
) -> Result<HestonInputs<T>, MlqmcError> {
    let mut heston = prepare_heston_generic(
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
    let mut payoff_s = map_heston_payoff(payoff, RealScalar);
    prepare_heston_payoff_generic(&mut heston, &mut payoff_s, 1)?;
    let factors = if heston_uses_1factor(&heston, &payoff_s) {
        1
    } else {
        2
    };
    Ok((heston, payoff_s, factors))
}

struct HestonMlqmcEvaluator {
    heston: PreparedHeston<RealScalar<f64>>,
    payoff: HestonMlqmcPayoff<RealScalar<f64>>,
    factors: usize,
    tree_cache: SobolTreeCache,
}

impl HestonMlqmcEvaluator {
    fn new(
        spec: &HestonMlqmcSpec<f64>,
        payoff: &HestonMlqmcPayoff<f64>,
        cfg: &MlqmcConfig,
    ) -> Result<Self, MlqmcError> {
        let (heston, payoff_s, factors) = prepare_heston(spec, payoff)?;
        let tree_cache = SobolTreeCache::new(heston.base_steps, factors, cfg);
        Ok(Self {
            heston,
            payoff: payoff_s,
            factors,
            tree_cache,
        })
    }
}

impl BlockEvaluator for HestonMlqmcEvaluator {
    fn eval_block(
        &mut self,
        level: usize,
        _replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(MonteCarloMoments, f64), MlqmcError> {
        let cost_per = heston_level_sample_steps(
            self.heston.base_steps,
            level,
            self.heston.antithetic_fine_pair,
        );
        let tree = self.tree_cache.get_or_build(level, scramble_seed)?;
        let mut block = MonteCarloMoments::in_path_order();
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
            block.push(y)?;
        }
        Ok((block, cost_per * (count as f64)))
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
    MlqmcConfig::check_hierarchy(
        eval.factors,
        spec.base_steps,
        cfg.initial_max_level.clamp(1, cfg.max_level),
    )?;
    adaptive_blocks(cfg, &mut eval)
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
        let (heston, payoff_s, factors) = prepare_heston(spec, payoff)?;

        let params = SobolLevelParams::from_alloc(heston.base_steps, factors, alloc);
        super::fixed_price(alloc, params, |level, inc| {
            Ok(eval_heston_coupled_sample(
                &heston,
                &payoff_s,
                level,
                factors,
                inc.fine_dw,
                inc.coarse_dw,
                1,
            )?
            .0)
        })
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
            || !out.psi.all_lanes_finite()
            || !out.blend_weight.all_lanes_finite()
        {
            return Err(MlqmcError::Numerical(
                "non-finite AD lane in Smooth-QE step",
            ));
        }
        Ok(out)
    })
}
