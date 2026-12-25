//! 6-state `(x_1, x_2, y_11, y_12, y_22, V)` 8-lane SIMD (`F64x8`) smooth-QE Monte Carlo,
//! 2-pass out-of-sample LSMC, and Andersen-Broadie martingale dual upper-bound engines.

use super::adi_and_lsmc::{
    Qg2fSvBermudanSteepenerSpec, Qg2fSvBermudanSwaptionSpec, Qg2fSvCmsSpreadSpec, build_time_grid,
    map_events_to_grid,
};
use super::{DualCurveSwapLegs, Qg2fSvError, Qg2fSvModel, checked_df};
use nalgebra::{DMatrix, DVector};
use ql_ad::{F64x8, SimdReal, TapeVar8};
use ql_curves::YieldTermStructure;
use ql_mc::{MonteCarloMoments, PhiloxRng, SampleError};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::simd::num::SimdFloat;

// ---------------------------------------------------------------------------
// 3. 6-State 8-Lane SIMD Smooth-QE MC + 2-Pass LSMC + Andersen-Broadie + TapeVar8 AAD
// ---------------------------------------------------------------------------

/// Configuration for the 6-state `(x_1, x_2, y_11, y_12, y_22, V)` 8-lane SIMD smooth-QE
/// Monte Carlo, 2-pass out-of-sample LSMC, Andersen-Broadie dual, and `TapeVar8` AAD engines.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvMcConfig {
    /// Pass-1 antithetic LSMC training paths (rounded up to a multiple of 8).
    pub n_train_paths: usize,
    /// Pass-2 out-of-sample antithetic evaluation paths (rounded up to a multiple of 8).
    pub n_eval_paths: usize,
    /// Simulation time steps per year.
    pub steps_per_year: usize,
    /// Minimum total simulation time steps.
    pub min_steps: usize,
    /// Base Philox RNG seed.
    pub seed: u64,
    /// Outer paths for Andersen-Broadie martingale dual upper bound (`0` disables dual).
    pub ab_outer_paths: usize,
    /// Inner sub-paths per outer branch for Andersen-Broadie dual (rounded up to a multiple of 8).
    pub ab_inner_paths: usize,
    /// Explicit safety cap on total path-steps across primal and nested AB simulation.
    pub max_work_steps: usize,
}

impl Default for Qg2fSvMcConfig {
    fn default() -> Self {
        Self {
            n_train_paths: 8_192,
            n_eval_paths: 16_384,
            steps_per_year: 24,
            min_steps: 16,
            seed: 42,
            ab_outer_paths: 192,
            ab_inner_paths: 64,
            max_work_steps: 200_000_000,
        }
    }
}

impl Qg2fSvMcConfig {
    pub(super) fn validate(
        &self,
        n_steps: usize,
        n_exercises: usize,
    ) -> Result<(usize, usize, usize, usize), Qg2fSvError> {
        if self.n_train_paths < 8
            || self.n_eval_paths < 8
            || self.steps_per_year == 0
            || self.min_steps == 0
            || self.max_work_steps == 0
            || (self.ab_outer_paths == 1 && self.ab_inner_paths > 0)
        {
            return Err(Qg2fSvError::InvalidParameter("invalid Qg2fSvMcConfig"));
        }
        let n_train = self
            .n_train_paths
            .checked_next_multiple_of(8)
            .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("n_train_paths overflow".into()))?;
        let n_eval = self
            .n_eval_paths
            .checked_next_multiple_of(8)
            .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("n_eval_paths overflow".into()))?;
        let (ab_out, ab_in) = if self.ab_outer_paths > 0
            && self.ab_inner_paths > 0
            && n_exercises > 1
        {
            let abi = self
                .ab_inner_paths
                .checked_next_multiple_of(8)
                .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("ab_inner_paths overflow".into()))?;
            (self.ab_outer_paths, abi)
        } else {
            (0, 0)
        };
        let main_work = n_train
            .checked_add(n_eval)
            .and_then(|p| p.checked_mul(n_steps))
            .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("MC path-step overflow".into()))?;
        let ab_work = ab_out
            .checked_mul(ab_in)
            .and_then(|v| v.checked_mul(n_exercises.max(1)))
            .and_then(|v| v.checked_mul(n_steps))
            .ok_or_else(|| Qg2fSvError::WorkLimitExceeded("AB nested work overflow".into()))?;
        let total = main_work.saturating_add(ab_work);
        if total > self.max_work_steps {
            return Err(Qg2fSvError::WorkLimitExceeded(format!(
                "MC total path-steps ({total}) exceed max_work_steps ({})",
                self.max_work_steps
            )));
        }
        Ok((n_train, n_eval, ab_out, ab_in))
    }
}

/// Valuation report from [`price_qg2f_sv_cms_spread_qe_mc`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvCmsSpreadMcReport {
    pub cms_expected_rate_1: f64,
    pub cms_expected_rate_2: Option<f64>,
    pub convexity_adjustment_1: f64,
    pub convexity_adjustment_2: Option<f64>,
    pub cms_coupon_pv: f64,
    pub option_pv: f64,
    pub option_std_error: f64,
    pub discount_bond_pay: f64,
    pub exact_discount_bond_pay: f64,
}

/// Valuation report from [`price_qg2f_sv_bermudan_swaption_qe_mc`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvBermudanMcReport {
    pub lsmc_lower_bound: f64,
    pub lsmc_std_error: f64,
    pub ab_upper_bound: Option<f64>,
    pub ab_std_error: Option<f64>,
    pub duality_gap: Option<f64>,
    pub european_prices: Vec<f64>,
    pub european_std_errors: Vec<f64>,
    pub discount_bond_prices: Vec<f64>,
    pub exact_discount_bonds: Vec<f64>,
}

/// Valuation report from [`price_qg2f_sv_bermudan_steepener_qe_mc`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvSteepenerMcReport {
    pub non_callable_pv: f64,
    pub non_callable_std_error: f64,
    pub bermudan_option_lsmc_lower: f64,
    pub bermudan_option_lsmc_std_error: f64,
    pub bermudan_option_ab_upper: Option<f64>,
    pub bermudan_option_ab_std_error: Option<f64>,
    pub duality_gap: Option<f64>,
    pub callable_pv_upper: f64,
    pub callable_pv_lower: Option<f64>,
    pub european_option_prices: Vec<f64>,
    pub discount_bond_prices: Vec<f64>,
    pub exact_discount_bonds: Vec<f64>,
}

/// Per-pillar reverse-mode sensitivities from 8-lane `TapeVar8` SIMD AAD.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvPillarAdjoint {
    pub d_sigma_1: f64,
    pub d_sigma_2: f64,
    pub d_b_11: f64,
    pub d_b_12: f64,
    pub d_b_21: f64,
    pub d_b_22: f64,
}

/// Valuation & pathwise sensitivity report from 8-lane `TapeVar8` prefix-checkpointed SIMD AAD.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvSimdAadReport {
    pub price: f64,
    pub std_error: f64,
    pub d_kappa_1: f64,
    pub d_kappa_2: f64,
    pub d_theta_v: f64,
    pub d_epsilon_v: f64,
    pub d_rho_12: f64,
    pub d_rho_1v: f64,
    pub d_rho_2v: f64,
    pub d_v0: f64,
    pub d_pillars: Vec<Qg2fSvPillarAdjoint>,
    pub d_notional: f64,
    pub d_strike: f64,
    pub prefix_tape_ops: usize,
    pub peak_tape_ops: usize,
}

/// Unified 8-lane SIMD numeric trait bridging primal `F64x8` and reverse-mode `TapeVar8`.
pub(super) trait SimdScalar:
    Copy
    + Clone
    + SimdReal
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn splat(v: f64) -> Self;
    fn to_array(self) -> [f64; 8];
    fn max_val(self, o: Self) -> Self;
    fn min_val(self, o: Self) -> Self;
    fn smooth_heaviside_c2(self, threshold: f64, half_width: f64) -> Self;
}

impl SimdScalar for F64x8 {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        F64x8::splat(v)
    }
    #[inline(always)]
    fn to_array(self) -> [f64; 8] {
        F64x8::to_array(self)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        self.simd_max(o)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        self.simd_min(o)
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: f64, half_width: f64) -> Self {
        let u = ((self - F64x8::splat(threshold)) / F64x8::splat(half_width))
            .simd_clamp(F64x8::splat(-1.0), F64x8::splat(1.0));
        let u2 = u * u;
        F64x8::splat(0.5)
            + u * (F64x8::splat(15.0 / 16.0)
                + u2 * (F64x8::splat(-5.0 / 8.0) + u2 * F64x8::splat(3.0 / 16.0)))
    }
}

impl SimdScalar for TapeVar8 {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        TapeVar8::from_f64(v)
    }
    #[inline(always)]
    fn to_array(self) -> [f64; 8] {
        TapeVar8::to_array(self)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        TapeVar8::max_val(self, o)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        TapeVar8::min_val(self, o)
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: f64, half_width: f64) -> Self {
        TapeVar8::smooth_heaviside_c2(self, TapeVar8::from_f64(threshold), half_width)
    }
}

/// Smooth decay ratio `(1 - exp(-x)) / x` for splatted scalar prefix variables `S`.
#[inline]
fn simd_decay_ratio_scalar<S: SimdScalar>(x: S) -> S {
    let x0 = x.to_array()[0];
    if x0.abs() <= 0.5 {
        let mut p = S::splat(1.0);
        for n in (2..=20).rev() {
            p = S::splat(1.0) - x * p * S::splat(1.0 / n as f64);
        }
        p
    } else {
        (S::splat(1.0) - (-x).exp()) / x
    }
}

#[inline]
pub(super) fn simd_g_scalar<S: SimdScalar>(kappa: S, tau: f64) -> S {
    if tau <= 0.0 {
        S::splat(0.0)
    } else {
        simd_decay_ratio_scalar(kappa * S::splat(tau)) * S::splat(tau)
    }
}

#[inline]
fn simd_cir_gamma2_scalar<S: SimdScalar>(u: S) -> S {
    let u0 = u.to_array()[0];
    if u0 <= 0.0 {
        S::splat(0.5)
    } else if u0 < 1e-3 {
        let u2 = u * u;
        S::splat(0.5)
            + u * (S::splat(1.0 / 12.0)
                - u2 * (S::splat(1.0 / 720.0) - u2 * S::splat(1.0 / 30_240.0)))
    } else {
        (S::splat(1.0) - simd_decay_ratio_scalar(u)) / (S::splat(1.0) - (-u).exp())
    }
}

/// Precomputed step-level 8-lane SIMD coefficients (built once in tape prefix before `set_mark`).
#[derive(Copy, Clone)]
pub(super) struct SimdStepCoeff<S: SimdScalar> {
    dt: f64,
    e_v: S,
    d1_v: S,
    gamma1: S,
    gamma2: S,
    one_plus_ug2: S,
    e1: S,
    e2: S,
    e1_sq: S,
    e1_e2: S,
    e2_sq: S,
    d1_1: S,
    d1_2: S,
    d2_11: S,
    d2_12: S,
    d2_22: S,
    ou_scale_1: S,
    ou_scale_2: S,
    sig_1: S,
    sig_2: S,
    b_11: S,
    b_12: S,
    b_21: S,
    b_22: S,
}

#[derive(Copy, Clone)]
pub(super) struct SimdModelPrefix<S: SimdScalar> {
    theta_v: S,
    eps_v: S,
    eps2: S,
    rho_12: S,
    pub(super) v0: S,
    l10: S,
    l11: S,
    l20: S,
    l21: S,
    l22: S,
    use_small_eps: bool,
}

impl<S: SimdScalar> SimdModelPrefix<S> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(theta_v: S, eps_v: S, rho_12: S, rho_1v: S, rho_2v: S, v0: S) -> Self {
        let l10 = rho_1v;
        let rem1 = S::splat(1.0) - rho_1v * rho_1v;
        let (l11, l20, l21, l22) = if rem1.to_array()[0] <= 1e-15 {
            let rem2 = (S::splat(1.0) - rho_2v * rho_2v).max_val(S::splat(0.0));
            let l22 = if rem2.to_array()[0] <= 1e-15 {
                S::splat(0.0)
            } else {
                rem2.sqrt()
            };
            (S::splat(0.0), rho_2v, S::splat(0.0), l22)
        } else {
            let l11 = rem1.sqrt();
            let l20 = rho_2v;
            let l21 = (rho_12 - rho_1v * rho_2v) / l11;
            let rem2 = S::splat(1.0) - l20 * l20 - l21 * l21;
            let l22 = if rem2.to_array()[0] <= 1e-15 {
                S::splat(0.0)
            } else {
                rem2.sqrt()
            };
            (l11, l20, l21, l22)
        };
        Self {
            theta_v,
            eps_v,
            eps2: eps_v * eps_v,
            rho_12,
            v0,
            l10,
            l11,
            l20,
            l21,
            l22,
            use_small_eps: eps_v.to_array()[0] <= 1e-5,
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct SimdState6<S: SimdScalar> {
    pub(super) x1: S,
    pub(super) x2: S,
    pub(super) y11: S,
    pub(super) y12: S,
    pub(super) y22: S,
    pub(super) v: S,
    pub(super) int_x: S,
}

impl<S: SimdScalar> SimdState6<S> {
    pub(super) fn initial(v0: S) -> Self {
        let z = S::splat(0.0);
        Self {
            x1: z,
            x2: z,
            y11: z,
            y12: z,
            y22: z,
            v: v0,
            int_x: z,
        }
    }
}

/// One 6-state `(x_1, x_2, y_11, y_12, y_22, V)` 8-lane SIMD smooth-QE step with
/// $C^2$ quintic QE blending ($\psi \in [1.2, 1.8]$) and cancellation-free `norm_cdf(-z_v)` tail.
#[inline]
pub(super) fn qe_step_6state_simd<S: SimdScalar>(
    mp: &SimdModelPrefix<S>,
    sc: &SimdStepCoeff<S>,
    z_v: S,
    z_1: S,
    z_2: S,
    st: &mut SimdState6<S>,
) {
    let zero = S::splat(0.0);
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let two = S::splat(2.0);

    // 1. CIR variance step with smooth C^2 quintic QE blend on psi in [1.2, 1.8]
    //    and cancellation-free survival tail q_tail = norm_cdf(-z_v).
    let v_cur = st.v.max_val(zero);
    let m = (v_cur * sc.e_v + (one - sc.e_v)).max_val(S::splat(1e-16));
    let s_tilde_sq =
        (v_cur * sc.e_v * sc.d1_v + mp.theta_v * sc.d1_v * sc.d1_v * half).max_val(S::splat(1e-30));
    let s_tilde = s_tilde_sq.sqrt();
    let s2 = mp.eps2 * s_tilde_sq;
    let s = mp.eps_v * s_tilde;
    let psi = s2 / (m * m);

    // Cancellation-free quadratic branch valid all the way to psi = 0.
    let psi_q = psi.min_val(S::splat(1.9));
    let r = (one - psi_q * half).sqrt();
    let sqrt_mr = (m * r).sqrt();
    let sqrt_a = s / (m * (one + r) * two).sqrt();
    let root_q = sqrt_mr + sqrt_a * z_v;
    let v_quad = root_q * root_q;

    // Cancellation-free exponential tail branch using norm_cdf(-z_v).
    let psi_e = psi.max_val(S::splat(1.05));
    let one_minus_p = two / (psi_e + one);
    let beta = one_minus_p / m;
    let q_tail = (-z_v).norm_cdf().max_val(S::splat(1e-300));
    let ratio = (one_minus_p / q_tail).max_val(one);
    let v_exp = (one_minus_p - q_tail).select_ge_zero(ratio.ln() / beta, zero);

    // Smooth C^2 quintic blend over psi in [1.2, 1.8] (center 1.5, half-width 0.3).
    let w_blend = psi.smooth_heaviside_c2(1.5, 0.3);
    let v_next = (one - w_blend) * v_quad + w_blend * v_exp;

    // Exact zero-drift exponential-mean integrated variance & correlated increments.
    let v_bar = (sc.gamma1 * v_cur + sc.gamma2 * v_next).max_val(zero);
    let i_v = if mp.use_small_eps {
        let t1 = s_tilde * ((r * two) / (one + r)).sqrt() * z_v;
        let t2 = mp.eps_v * (s_tilde_sq / (m * (one + r) * two)) * (z_v * z_v - one);
        sc.one_plus_ug2 * (t1 + t2)
    } else {
        sc.one_plus_ug2 * (v_next - m) / mp.eps_v
    };
    let vbar_dt = v_bar * S::splat(sc.dt);
    let sqrt_vbar_dt = (v_bar - S::splat(1e-28)).select_ge_zero(
        (v_bar.max_val(S::splat(1e-28)) * S::splat(sc.dt)).sqrt(),
        zero,
    );
    let i_p1 = sqrt_vbar_dt * z_1;
    let i_p2 = sqrt_vbar_dt * z_2;
    let dm1 = mp.l10 * i_v + mp.l11 * i_p1;
    let dm2 = mp.l20 * i_v + mp.l21 * i_p1 + mp.l22 * i_p2;

    // 2. 2F displaced-skew local vols + Milstein + exponential integrator for (x_1, x_2, Y).
    let x1 = st.x1;
    let x2 = st.x2;
    let raw1_0 = one + sc.b_11 * x1 + sc.b_12 * x2;
    let raw2_0 = one + sc.b_21 * x1 + sc.b_22 * x2;
    let ind1 = raw1_0.select_ge_zero(one, zero);
    let ind2 = raw2_0.select_ge_zero(one, zero);
    let s1_0 = sc.sig_1 * raw1_0.max_val(zero);
    let s2_0 = sc.sig_2 * raw2_0.max_val(zero);

    let dm12_c = dm1 * dm2 - mp.rho_12 * vbar_dt;
    let dx1 = s1_0 * dm1
        + ind1
            * (sc.sig_1 * sc.b_11 * s1_0 * (dm1 * dm1 - vbar_dt) * half
                + sc.sig_1 * sc.b_12 * s2_0 * dm12_c * half);
    let dx2 = s2_0 * dm2
        + ind2
            * (sc.sig_2 * sc.b_22 * s2_0 * (dm2 * dm2 - vbar_dt) * half
                + sc.sig_2 * sc.b_21 * s1_0 * dm12_c * half);

    let x1_pred = sc.e1 * x1 + sc.d1_1 * (st.y11 + st.y12) + sc.ou_scale_1 * dx1;
    let x2_pred = sc.e2 * x2 + sc.d1_2 * (st.y12 + st.y22) + sc.ou_scale_2 * dx2;
    let s1_1 = sc.sig_1 * (one + sc.b_11 * x1_pred + sc.b_12 * x2_pred).max_val(zero);
    let s2_1 = sc.sig_2 * (one + sc.b_21 * x1_pred + sc.b_22 * x2_pred).max_val(zero);

    let y11_next = sc.e1_sq * st.y11
        + sc.d2_11 * (sc.gamma1 * v_cur * s1_0 * s1_0 + sc.gamma2 * v_next * s1_1 * s1_1);
    let y12_next = sc.e1_e2 * st.y12
        + sc.d2_12
            * mp.rho_12
            * (sc.gamma1 * v_cur * s1_0 * s2_0 + sc.gamma2 * v_next * s1_1 * s2_1);
    let y22_next = sc.e2_sq * st.y22
        + sc.d2_22 * (sc.gamma1 * v_cur * s2_0 * s2_0 + sc.gamma2 * v_next * s2_1 * s2_1);

    let x1_next =
        sc.e1 * x1 + sc.d1_1 * half * (st.y11 + st.y12 + y11_next + y12_next) + sc.ou_scale_1 * dx1;
    let x2_next =
        sc.e2 * x2 + sc.d1_2 * half * (st.y12 + st.y22 + y12_next + y22_next) + sc.ou_scale_2 * dx2;

    st.int_x = st.int_x + (x1 + x2 + x1_next + x2_next) * S::splat(0.5 * sc.dt);
    st.x1 = x1_next;
    st.x2 = x2_next;
    st.y11 = y11_next;
    st.y12 = y12_next;
    st.y22 = y22_next;
    st.v = v_next;
}

/// Builds precomputed SIMD step coefficients from generic `S: SimdScalar` model parameters.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_simd_step_coeffs<S: SimdScalar>(
    kappa_1: S,
    kappa_2: S,
    theta_v: S,
    pillar_times: &[f64],
    pillars_s: &[(S, S, S, S, S, S)],
    time_grid: &[f64],
) -> Vec<SimdStepCoeff<S>> {
    let find_pillar = |t_mid: f64| -> (S, S, S, S, S, S) {
        for (k, &pt) in pillar_times.iter().enumerate() {
            if t_mid <= pt {
                return pillars_s[k];
            }
        }
        *pillars_s.last().unwrap()
    };
    time_grid
        .windows(2)
        .map(|w| {
            let dt = w[1] - w[0];
            let (sig_1, sig_2, b_11, b_12, b_21, b_22) = find_pillar(0.5 * (w[0] + w[1]));
            let u_v = theta_v * S::splat(dt);
            let e_v = (-u_v).exp();
            let d1_v = simd_decay_ratio_scalar(u_v) * S::splat(dt);
            let gamma2 = simd_cir_gamma2_scalar(u_v);
            let gamma1 = S::splat(1.0) - gamma2;
            let one_plus_ug2 = S::splat(1.0) + u_v * gamma2;

            let e1 = (-kappa_1 * S::splat(dt)).exp();
            let e2 = (-kappa_2 * S::splat(dt)).exp();
            let d1_1 = simd_decay_ratio_scalar(kappa_1 * S::splat(dt)) * S::splat(dt);
            let d1_2 = simd_decay_ratio_scalar(kappa_2 * S::splat(dt)) * S::splat(dt);
            let d2_11 = simd_decay_ratio_scalar(kappa_1 * S::splat(2.0 * dt)) * S::splat(dt);
            let d2_12 = simd_decay_ratio_scalar((kappa_1 + kappa_2) * S::splat(dt)) * S::splat(dt);
            let d2_22 = simd_decay_ratio_scalar(kappa_2 * S::splat(2.0 * dt)) * S::splat(dt);
            let ou_scale_1 = (d2_11 / S::splat(dt)).sqrt();
            let ou_scale_2 = (d2_22 / S::splat(dt)).sqrt();

            SimdStepCoeff {
                dt,
                e_v,
                d1_v,
                gamma1,
                gamma2,
                one_plus_ug2,
                e1,
                e2,
                e1_sq: e1 * e1,
                e1_e2: e1 * e2,
                e2_sq: e2 * e2,
                d1_1,
                d1_2,
                d2_11,
                d2_12,
                d2_22,
                ou_scale_1,
                ou_scale_2,
                sig_1,
                sig_2,
                b_11,
                b_12,
                b_21,
                b_22,
            }
        })
        .collect()
}

/// Precomputed dual-curve swap leg data in `S: SimdScalar` for fast 8-lane evaluation.
pub(super) struct SimdSwapLegs<S: SimdScalar> {
    p_ratio_over_tf: Vec<f64>,
    float_coeffs: Vec<f64>,
    annuity_weights: Vec<f64>,
    g1: Vec<S>,
    g2: Vec<S>,
    g1_sq_half: Vec<S>,
    g1_g2: Vec<S>,
    g2_sq_half: Vec<S>,
}

impl<S: SimdScalar> SimdSwapLegs<S> {
    pub(super) fn build<
        D: YieldTermStructure<f64> + ?Sized,
        F: YieldTermStructure<f64> + ?Sized,
    >(
        kappa_1: S,
        kappa_2: S,
        discount_curve: &D,
        forward_curve: &F,
        t_fix: f64,
        p0_tf: f64,
        swap_times: &[f64],
    ) -> Result<Self, Qg2fSvError> {
        let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, swap_times)?;
        let n = swap_times.len();
        let mut p_ratio_over_tf = Vec::with_capacity(n);
        let mut g1 = Vec::with_capacity(n);
        let mut g2 = Vec::with_capacity(n);
        let mut g1_sq_half = Vec::with_capacity(n);
        let mut g1_g2 = Vec::with_capacity(n);
        let mut g2_sq_half = Vec::with_capacity(n);
        for (k, &tk) in swap_times.iter().enumerate() {
            p_ratio_over_tf.push(legs.p0_d[k] / p0_tf);
            let a1 = simd_g_scalar(kappa_1, (tk - t_fix).max(0.0));
            let a2 = simd_g_scalar(kappa_2, (tk - t_fix).max(0.0));
            g1.push(a1);
            g2.push(a2);
            g1_sq_half.push(a1 * a1 * S::splat(0.5));
            g1_g2.push(a1 * a2);
            g2_sq_half.push(a2 * a2 * S::splat(0.5));
        }
        Ok(Self {
            p_ratio_over_tf,
            float_coeffs: legs.float_coeffs,
            annuity_weights: legs.annuity_weights,
            g1,
            g2,
            g1_sq_half,
            g1_g2,
            g2_sq_half,
        })
    }

    #[inline]
    pub(super) fn floating_and_annuity(&self, st: &SimdState6<S>) -> (S, S) {
        let mut fl = S::splat(0.0);
        let mut ann = S::splat(0.0);
        for k in 0..self.g1.len() {
            let arg = -(self.g1[k] * st.x1
                + self.g2[k] * st.x2
                + self.g1_sq_half[k] * st.y11
                + self.g1_g2[k] * st.y12
                + self.g2_sq_half[k] * st.y22);
            let pk = S::splat(self.p_ratio_over_tf[k]) * arg.exp();
            fl = fl + S::splat(self.float_coeffs[k]) * pk;
            if self.annuity_weights[k] > 0.0 {
                ann = ann + S::splat(self.annuity_weights[k]) * pk;
            }
        }
        (fl, ann)
    }

    #[inline]
    pub(super) fn swap_rate(&self, st: &SimdState6<S>) -> S {
        let (fl, ann) = self.floating_and_annuity(st);
        fl / ann
    }
}

/// Generates 8-lane antithetic normal triples `(z_v, z_1, z_2)` for batch `batch_idx`
/// (4 antithetic pairs = 8 lanes: `[+p0, -p0, +p1, -p1, +p2, -p2, +p3, -p3]`).
#[inline]
pub(super) fn batch_antithetic_normals(
    rng: &PhiloxRng,
    batch_idx: usize,
    step: u32,
) -> (F64x8, F64x8, F64x8) {
    let mut zv = [0.0; 8];
    let mut z1 = [0.0; 8];
    let mut z2 = [0.0; 8];
    for p in 0..4 {
        let pair_id = (batch_idx * 4 + p) as u64;
        let n4 = rng.normal4(pair_id, step);
        zv[2 * p] = n4[0];
        zv[2 * p + 1] = -n4[0];
        z1[2 * p] = n4[1];
        z1[2 * p + 1] = -n4[1];
        z2[2 * p] = n4[2];
        z2[2 * p + 1] = -n4[2];
    }
    (
        F64x8::from_array(zv),
        F64x8::from_array(z1),
        F64x8::from_array(z2),
    )
}

pub(super) fn check_simd_finite<S: SimdScalar>(v: S, label: &str) -> Result<(), Qg2fSvError> {
    if v.to_array().iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Qg2fSvError::NumericalFailure(format!(
            "non-finite simulated {label}"
        )))
    }
}

pub(super) fn sample_err(e: SampleError) -> Qg2fSvError {
    Qg2fSvError::NumericalFailure(format!("Monte Carlo sample moment error: {e}"))
}

pub(super) fn pair_se(m: &MonteCarloMoments) -> Result<f64, Qg2fSvError> {
    m.estimate().map(|(_, se)| se).map_err(sample_err)
}

/// Fitted 12-term `(x_1, x_2, V)` or 16-term `(x_1, x_2, V, C_prev)` normalized LSMC regression policy.
#[derive(Clone)]
pub(super) struct LsmcPolicy2F {
    beta: Vec<f64>,
    mean: [f64; 4],
    inv_std: [f64; 4],
    has_memory: bool,
}

impl LsmcPolicy2F {
    fn basis(&self, x1: f64, x2: f64, v: f64, c_prev: f64, out: &mut [f64]) {
        let z1 = ((x1 - self.mean[0]) * self.inv_std[0]).clamp(-6.0, 6.0);
        let z2 = ((x2 - self.mean[1]) * self.inv_std[1]).clamp(-6.0, 6.0);
        let zv = ((v - self.mean[2]) * self.inv_std[2]).clamp(-6.0, 6.0);
        out[0] = 1.0;
        out[1] = z1;
        out[2] = z2;
        out[3] = zv;
        out[4] = z1 * z1;
        out[5] = z1 * z2;
        out[6] = z2 * z2;
        out[7] = z1 * zv;
        out[8] = z2 * zv;
        out[9] = zv * zv;
        out[10] = z1 * z1 * z1;
        out[11] = z2 * z2 * z2;
        if self.has_memory {
            let zc = ((c_prev - self.mean[3]) * self.inv_std[3]).clamp(-6.0, 6.0);
            out[12] = zc;
            out[13] = zc * zc;
            out[14] = zc * z1;
            out[15] = zc * z2;
        }
    }

    pub(super) fn eval(&self, x1: f64, x2: f64, v: f64, c_prev: f64) -> f64 {
        let mut phi = [0.0; 16];
        let k = self.beta.len();
        self.basis(x1, x2, v, c_prev, &mut phi[..k]);
        let mut acc = 0.0;
        for i in 0..k {
            acc += phi[i] * self.beta[i];
        }
        acc
    }

    pub(super) fn fit(
        x1s: &[f64],
        x2s: &[f64],
        vs: &[f64],
        cs: Option<&[f64]>,
        targets: &[f64],
        indices: &[usize],
    ) -> Option<Self> {
        let has_memory = cs.is_some();
        let k_dim = if has_memory { 16 } else { 12 };
        if indices.is_empty() {
            return Some(Self {
                beta: vec![0.0; k_dim],
                mean: [0.0; 4],
                inv_std: [0.0; 4],
                has_memory,
            });
        }
        if indices.len() < k_dim + 4 {
            let avg = indices.iter().map(|&p| targets[p]).sum::<f64>() / indices.len() as f64;
            if !avg.is_finite() {
                return None;
            }
            let mut beta = vec![0.0; k_dim];
            beta[0] = avg;
            return Some(Self {
                beta,
                mean: [0.0; 4],
                inv_std: [0.0; 4],
                has_memory,
            });
        }

        let inv_n = 1.0 / indices.len() as f64;
        let stats = |arr: &[f64]| -> (f64, f64) {
            let mu = indices.iter().map(|&p| arr[p]).sum::<f64>() * inv_n;
            let var = indices
                .iter()
                .map(|&p| {
                    let d = arr[p] - mu;
                    d * d
                })
                .sum::<f64>()
                * inv_n;
            let istd = if var > 1e-20 { 1.0 / var.sqrt() } else { 0.0 };
            (mu, istd)
        };
        let (m1, s1) = stats(x1s);
        let (m2, s2) = stats(x2s);
        let (mv, sv) = stats(vs);
        let (mc, sc) = cs.map(stats).unwrap_or((0.0, 0.0));
        let pol = Self {
            beta: vec![0.0; k_dim],
            mean: [m1, m2, mv, mc],
            inv_std: [s1, s2, sv, sc],
            has_memory,
        };
        let mut ata = DMatrix::zeros(k_dim, k_dim);
        let mut atb = DVector::<f64>::zeros(k_dim);
        let mut phi = [0.0; 16];
        for &p in indices {
            let y = targets[p];
            if !y.is_finite() {
                return None;
            }
            let c_val = cs.map(|arr| arr[p]).unwrap_or(0.0);
            pol.basis(x1s[p], x2s[p], vs[p], c_val, &mut phi[..k_dim]);
            for r in 0..k_dim {
                atb[r] += phi[r] * y;
                for c in 0..k_dim {
                    ata[(r, c)] += phi[r] * phi[c];
                }
            }
        }
        let svd = ata.svd(true, true);
        let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        let sol = svd.solve(&atb, 1e-10 * s_max).ok()?;
        if !sol.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self {
            beta: sol.iter().copied().collect(),
            ..pol
        })
    }
}

pub(super) fn build_primal_prefix_and_steps(
    model: &Qg2fSvModel<f64>,
    time_grid: &[f64],
) -> (SimdModelPrefix<F64x8>, Vec<SimdStepCoeff<F64x8>>) {
    let mp = SimdModelPrefix::new(
        F64x8::splat(model.theta_v),
        F64x8::splat(model.epsilon_v),
        F64x8::splat(model.rho_12),
        F64x8::splat(model.rho_1v),
        F64x8::splat(model.rho_2v),
        F64x8::splat(model.v0),
    );
    let p_times: Vec<f64> = model.pillars.iter().map(|p| p.time).collect();
    let p_s: Vec<(F64x8, F64x8, F64x8, F64x8, F64x8, F64x8)> = model
        .pillars
        .iter()
        .map(|p| {
            (
                F64x8::splat(p.sigma_1),
                F64x8::splat(p.sigma_2),
                F64x8::splat(p.b_11),
                F64x8::splat(p.b_12),
                F64x8::splat(p.b_21),
                F64x8::splat(p.b_22),
            )
        })
        .collect();
    let steps = build_simd_step_coeffs(
        F64x8::splat(model.kappa_1),
        F64x8::splat(model.kappa_2),
        F64x8::splat(model.theta_v),
        &p_times,
        &p_s,
        time_grid,
    );
    (mp, steps)
}

/// Prices a CMS or CMS-spread coupon/caplet/floorlet via 6-state 8-lane SIMD smooth-QE MC.
pub fn price_qg2f_sv_cms_spread_qe_mc<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvCmsSpreadSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvCmsSpreadMcReport, Qg2fSvError> {
    model.validate()?;
    spec.validate()?;

    let tf = spec.fixing_time;
    let tp = spec.payment_time;
    let p0_tf = checked_df(discount_curve, tf, "CMS MC fixing df")?;
    let p0_tp = checked_df(discount_curve, tp, "CMS MC payment df")?;
    let (s0_1, _) = model.swap_rate_and_annuity(
        discount_curve,
        forward_curve,
        0.0,
        &spec.swap_times_1,
        [0.0; 2],
        [0.0; 3],
    )?;
    let s0_2 = match spec.swap_times_2 {
        Some(ref st2) => Some(
            model
                .swap_rate_and_annuity(discount_curve, forward_curve, 0.0, st2, [0.0; 2], [0.0; 3])?
                .0,
        ),
        None => None,
    };

    let mut mandatory: Vec<f64> = model
        .pillars
        .iter()
        .map(|p| p.time)
        .filter(|&t| t < tf)
        .collect();
    mandatory.push(tf);
    let time_grid = build_time_grid(tf, &mandatory, cfg.steps_per_year, cfg.min_steps);
    let (_, n_eval, _, _) = cfg.validate(time_grid.len() - 1, 1)?;

    let (mp, steps) = build_primal_prefix_and_steps(model, &time_grid);
    let swap1 = SimdSwapLegs::<F64x8>::build(
        F64x8::splat(model.kappa_1),
        F64x8::splat(model.kappa_2),
        discount_curve,
        forward_curve,
        tf,
        p0_tf,
        &spec.swap_times_1,
    )?;
    let swap2 = spec
        .swap_times_2
        .as_deref()
        .map(|st2| {
            SimdSwapLegs::<F64x8>::build(
                F64x8::splat(model.kappa_1),
                F64x8::splat(model.kappa_2),
                discount_curve,
                forward_curve,
                tf,
                p0_tf,
                st2,
            )
        })
        .transpose()?;

    let [gp1, gp2] = model.g_factors(tf, tp);
    let gp1_s = F64x8::splat(gp1);
    let gp2_s = F64x8::splat(gp2);
    let gp1_sq_h = F64x8::splat(0.5 * gp1 * gp1);
    let gp12 = F64x8::splat(gp1 * gp2);
    let gp2_sq_h = F64x8::splat(0.5 * gp2 * gp2);

    let scale = spec.notional * spec.accrual_factor;
    let rng = PhiloxRng::new(cfg.seed);
    let n_batches = n_eval / 8;

    let mut bond_sum = 0.0;
    let mut s1_sum = 0.0;
    let mut s2_sum = 0.0;
    let mut opt_sum = 0.0;
    let mut opt_pairs = MonteCarloMoments::default();

    for b in 0..n_batches {
        let mut st = SimdState6::initial(mp.v0);
        for (step, sc) in steps.iter().enumerate() {
            let (zv, z1, z2) = batch_antithetic_normals(&rng, b, step as u32);
            qe_step_6state_simd(&mp, sc, zv, z1, z2, &mut st);
        }
        let arg_pay = -(st.int_x
            + gp1_s * st.x1
            + gp2_s * st.x2
            + gp1_sq_h * st.y11
            + gp12 * st.y12
            + gp2_sq_h * st.y22);
        let df_pay = F64x8::splat(p0_tp) * arg_pay.exp();
        let r1 = swap1.swap_rate(&st);
        let r2 = swap2.as_ref().map(|sw| sw.swap_rate(&st));
        check_simd_finite(df_pay, "CMS QE-MC payment df")?;
        check_simd_finite(r1, "CMS QE-MC swap rate 1")?;
        if let Some(v2) = r2 {
            check_simd_finite(v2, "CMS QE-MC swap rate 2")?;
        }
        let idx_rate = match r2 {
            Some(v2) => {
                F64x8::splat(spec.gearing_1) * r1 - F64x8::splat(spec.gearing_2) * v2
                    + F64x8::splat(spec.margin)
            }
            None => F64x8::splat(spec.gearing_1) * r1 + F64x8::splat(spec.margin),
        };
        check_simd_finite(idx_rate, "CMS QE-MC index rate")?;
        let payoff = if spec.is_cap {
            (idx_rate - F64x8::splat(spec.strike)).simd_max(F64x8::splat(0.0))
        } else {
            (F64x8::splat(spec.strike) - idx_rate).simd_max(F64x8::splat(0.0))
        };
        let opt_pv = F64x8::splat(scale) * df_pay * payoff;
        check_simd_finite(opt_pv, "CMS QE-MC option PV")?;
        let df_arr = df_pay.to_array();
        let r1_arr = r1.to_array();
        let r2_arr = r2.map(F64x8::to_array);
        let pv_arr = opt_pv.to_array();
        for lane in 0..8 {
            bond_sum += df_arr[lane];
            s1_sum += df_arr[lane] * r1_arr[lane];
            if let Some(arr2) = r2_arr {
                s2_sum += df_arr[lane] * arr2[lane];
            }
            opt_sum += pv_arr[lane];
        }
        for pair in 0..4 {
            opt_pairs
                .push(pv_arr[2 * pair].midpoint(pv_arr[2 * pair + 1]))
                .map_err(sample_err)?;
        }
    }

    let inv_n = 1.0 / n_eval as f64;
    let discount_bond_pay = bond_sum * inv_n;
    if !discount_bond_pay.is_finite() || discount_bond_pay <= 0.0 {
        return Err(Qg2fSvError::NumericalFailure(
            "invalid discount bond expectation in CMS QE-MC".into(),
        ));
    }
    let cms_expected_rate_1 = (s1_sum * inv_n) / discount_bond_pay;
    let cms_expected_rate_2 = s0_2.map(|_| (s2_sum * inv_n) / discount_bond_pay);
    let convexity_adjustment_1 = cms_expected_rate_1 - s0_1;
    let convexity_adjustment_2 = cms_expected_rate_2.zip(s0_2).map(|(e2, f2)| e2 - f2);
    let exp_idx = match cms_expected_rate_2 {
        Some(e2) => spec.gearing_1 * cms_expected_rate_1 - spec.gearing_2 * e2 + spec.margin,
        None => spec.gearing_1 * cms_expected_rate_1 + spec.margin,
    };
    let cms_coupon_pv = scale * p0_tp * exp_idx;
    let option_pv = opt_sum * inv_n;
    let option_std_error = pair_se(&opt_pairs)?;
    if !cms_expected_rate_1.is_finite()
        || !cms_expected_rate_2.is_none_or(f64::is_finite)
        || !convexity_adjustment_1.is_finite()
        || !convexity_adjustment_2.is_none_or(f64::is_finite)
        || !cms_coupon_pv.is_finite()
        || !option_pv.is_finite()
        || !option_std_error.is_finite()
    {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite expectation in CMS QE-MC report".into(),
        ));
    }
    Ok(Qg2fSvCmsSpreadMcReport {
        cms_expected_rate_1,
        cms_expected_rate_2,
        convexity_adjustment_1,
        convexity_adjustment_2,
        cms_coupon_pv,
        option_pv,
        option_std_error,
        discount_bond_pay,
        exact_discount_bond_pay: p0_tp,
    })
}

/// Pass-1 LSMC continuation policy trainer for Bermudan swaptions shared across QE-MC and SIMD AAD.
#[allow(clippy::too_many_arguments)]
pub(super) fn train_bermudan_lsmc_policies(
    spec: &Qg2fSvBermudanSwaptionSpec<f64>,
    mp: &SimdModelPrefix<F64x8>,
    steps: &[SimdStepCoeff<F64x8>],
    ex_at_step: &[Option<usize>],
    p0_ex: &[f64],
    swap_legs: &[SimdSwapLegs<F64x8>],
    n_train: usize,
    seed: u64,
) -> Result<Vec<Option<LsmcPolicy2F>>, Qg2fSvError> {
    let n_ex = spec.exercises.len();
    let mut policies: Vec<Option<LsmcPolicy2F>> = vec![None; n_ex];
    if n_ex <= 1 {
        return Ok(policies);
    }
    let omega = if spec.is_payer { 1.0 } else { -1.0 };
    let mut x1s = vec![vec![0.0; n_train]; n_ex];
    let mut x2s = vec![vec![0.0; n_train]; n_ex];
    let mut vs = vec![vec![0.0; n_train]; n_ex];
    let mut dfs = vec![vec![0.0; n_train]; n_ex];
    let mut pays = vec![vec![0.0; n_train]; n_ex];

    let rng_train = PhiloxRng::new(seed);
    for b in 0..(n_train / 8) {
        let mut st = SimdState6::initial(mp.v0);
        for (step, sc) in steps.iter().enumerate() {
            let (zv, z1, z2) = batch_antithetic_normals(&rng_train, b, step as u32);
            qe_step_6state_simd(mp, sc, zv, z1, z2, &mut st);
            if let Some(ei) = ex_at_step[step + 1] {
                let df = F64x8::splat(p0_ex[ei]) * (-st.int_x).exp();
                let (fl, ann) = swap_legs[ei].floating_and_annuity(&st);
                let raw_swap =
                    F64x8::splat(omega) * (fl - F64x8::splat(spec.exercises[ei].strike) * ann);
                check_simd_finite(df, "Bermudan LSMC training df")?;
                check_simd_finite(fl, "Bermudan LSMC training floating leg")?;
                check_simd_finite(ann, "Bermudan LSMC training annuity")?;
                check_simd_finite(raw_swap, "Bermudan LSMC training swap value")?;
                let imm = F64x8::splat(spec.notional) * raw_swap.simd_max(F64x8::splat(0.0));
                check_simd_finite(imm, "Bermudan LSMC training immediate payoff")?;
                let x1_a = st.x1.to_array();
                let x2_a = st.x2.to_array();
                let v_a = st.v.to_array();
                let df_a = df.to_array();
                let im_a = imm.to_array();
                for lane in 0..8 {
                    let p = 8 * b + lane;
                    x1s[ei][p] = x1_a[lane];
                    x2s[ei][p] = x2_a[lane];
                    vs[ei][p] = v_a[lane];
                    dfs[ei][p] = df_a[lane];
                    pays[ei][p] = im_a[lane];
                }
            }
        }
    }

    let mut cf_disc: Vec<f64> = (0..n_train)
        .map(|p| dfs[n_ex - 1][p] * pays[n_ex - 1][p])
        .collect();
    for ei in (0..n_ex - 1).rev() {
        let itm: Vec<usize> = (0..n_train).filter(|&p| pays[ei][p] > 0.0).collect();
        if !itm.is_empty() {
            let targets: Vec<f64> = (0..n_train).map(|p| cf_disc[p] / dfs[ei][p]).collect();
            let pol = LsmcPolicy2F::fit(&x1s[ei], &x2s[ei], &vs[ei], None, &targets, &itm)
                .ok_or_else(|| Qg2fSvError::NumericalFailure("LSMC regression failed".into()))?;
            for &p in &itm {
                let cont = pol.eval(x1s[ei][p], x2s[ei][p], vs[ei][p], 0.0);
                if pays[ei][p] >= cont {
                    cf_disc[p] = dfs[ei][p] * pays[ei][p];
                }
            }
            policies[ei] = Some(pol);
        }
    }
    Ok(policies)
}

/// Evaluates 2-pass out-of-sample LSMC + Andersen-Broadie martingale dual upper bound
/// for a 2F+SV co-terminal or mid-curve Bermudan swaption using 6-state 8-lane SIMD smooth-QE MC.
pub fn price_qg2f_sv_bermudan_swaption_qe_mc<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSwaptionSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvBermudanMcReport, Qg2fSvError> {
    model.validate()?;
    spec.validate()?;

    let n_ex = spec.exercises.len();
    let horizon = spec.exercises[n_ex - 1].exercise_time;
    let ex_times: Vec<f64> = spec.exercises.iter().map(|e| e.exercise_time).collect();
    let mut mandatory = ex_times.clone();
    for p in &model.pillars {
        if p.time < horizon {
            mandatory.push(p.time);
        }
    }
    let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
    let (n_train, n_eval, ab_out, ab_in) = cfg.validate(time_grid.len() - 1, n_ex)?;

    let (ex_step_idx, ex_at_step) = map_events_to_grid(
        &time_grid,
        &ex_times,
        "Bermudan exercise times collide or fall off the MC time grid",
    )?;

    let p0_ex: Vec<f64> = spec
        .exercises
        .iter()
        .map(|ex| checked_df(discount_curve, ex.exercise_time, "Bermudan exercise df"))
        .collect::<Result<_, _>>()?;
    let swap_legs: Vec<SimdSwapLegs<F64x8>> = spec
        .exercises
        .iter()
        .enumerate()
        .map(|(ei, ex)| {
            SimdSwapLegs::<F64x8>::build(
                F64x8::splat(model.kappa_1),
                F64x8::splat(model.kappa_2),
                discount_curve,
                forward_curve,
                ex.exercise_time,
                p0_ex[ei],
                &ex.swap_times,
            )
        })
        .collect::<Result<_, _>>()?;

    let (mp, steps) = build_primal_prefix_and_steps(model, &time_grid);
    let omega = if spec.is_payer { 1.0 } else { -1.0 };

    // Pass 1: Train LSMC continuation policies on `n_train` antithetic SIMD paths.
    let policies = train_bermudan_lsmc_policies(
        spec,
        &mp,
        &steps,
        &ex_at_step,
        &p0_ex,
        &swap_legs,
        n_train,
        cfg.seed,
    )?;

    // Pass 2: Out-of-sample evaluation on independent fresh paths for unbiased LSMC lower bound.
    let rng_eval = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut euro_sum = vec![0.0; n_ex];
    let mut euro_pairs = vec![MonteCarloMoments::default(); n_ex];
    let mut bond_sum = vec![0.0; n_ex];
    let mut berm_sum = 0.0;
    let mut berm_pairs = MonteCarloMoments::default();

    for b in 0..(n_eval / 8) {
        let mut st = SimdState6::initial(mp.v0);
        let mut stopped = [false; 8];
        let mut stopped_pv = [0.0; 8];
        for (step, sc) in steps.iter().enumerate() {
            let (zv, z1, z2) = batch_antithetic_normals(&rng_eval, b, step as u32);
            qe_step_6state_simd(&mp, sc, zv, z1, z2, &mut st);
            if let Some(ei) = ex_at_step[step + 1] {
                let df = F64x8::splat(p0_ex[ei]) * (-st.int_x).exp();
                let (fl, ann) = swap_legs[ei].floating_and_annuity(&st);
                let raw_swap =
                    F64x8::splat(omega) * (fl - F64x8::splat(spec.exercises[ei].strike) * ann);
                check_simd_finite(df, "Bermudan QE-MC df")?;
                check_simd_finite(fl, "Bermudan QE-MC floating leg")?;
                check_simd_finite(ann, "Bermudan QE-MC annuity")?;
                check_simd_finite(raw_swap, "Bermudan QE-MC swap value")?;
                let imm = F64x8::splat(spec.notional) * raw_swap.simd_max(F64x8::splat(0.0));
                let pv = df * imm;
                check_simd_finite(pv, "Bermudan QE-MC exercise PV")?;
                let x1_a = st.x1.to_array();
                let x2_a = st.x2.to_array();
                let v_a = st.v.to_array();
                let df_a = df.to_array();
                let im_a = imm.to_array();
                let pv_a = pv.to_array();
                for lane in 0..8 {
                    euro_sum[ei] += pv_a[lane];
                    bond_sum[ei] += df_a[lane];
                    if !stopped[lane] {
                        let do_ex = if ei + 1 == n_ex {
                            true
                        } else if im_a[lane] > 0.0 {
                            policies[ei].as_ref().is_some_and(|pol| {
                                im_a[lane] >= pol.eval(x1_a[lane], x2_a[lane], v_a[lane], 0.0)
                            })
                        } else {
                            false
                        };
                        if do_ex {
                            stopped[lane] = true;
                            stopped_pv[lane] = pv_a[lane];
                        }
                    }
                }
                for pair in 0..4 {
                    euro_pairs[ei]
                        .push(pv_a[2 * pair].midpoint(pv_a[2 * pair + 1]))
                        .map_err(sample_err)?;
                }
            }
        }
        for &spv in &stopped_pv {
            berm_sum += spv;
        }
        for pair in 0..4 {
            berm_pairs
                .push(stopped_pv[2 * pair].midpoint(stopped_pv[2 * pair + 1]))
                .map_err(sample_err)?;
        }
    }

    let inv_eval = 1.0 / n_eval as f64;
    let lsmc_lower_bound = berm_sum * inv_eval;
    let lsmc_std_error = pair_se(&berm_pairs)?;
    let european_prices: Vec<f64> = euro_sum.iter().map(|&s| s * inv_eval).collect();
    let european_std_errors: Vec<f64> = euro_pairs.iter().map(pair_se).collect::<Result<_, _>>()?;
    let discount_bond_prices: Vec<f64> = bond_sum.iter().map(|&s| s * inv_eval).collect();
    if !lsmc_lower_bound.is_finite()
        || !lsmc_std_error.is_finite()
        || !european_prices.iter().all(|v| v.is_finite())
        || !european_std_errors.iter().all(|v| v.is_finite())
        || !discount_bond_prices.iter().all(|v| v.is_finite())
    {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite expectation in Bermudan swaption QE-MC report".into(),
        ));
    }

    // Pass 3: Andersen-Broadie (2004) nested martingale dual upper bound.
    let (ab_upper_bound, ab_std_error, duality_gap) = if ab_out > 0 && ab_in > 0 && n_ex > 1 {
        let rng_outer = PhiloxRng::new(cfg.seed ^ 0xD1B5_4A32_D192_ED03);
        let rng_inner = PhiloxRng::new(cfg.seed ^ 0x94D0_49BB_1331_11EB);
        let inner_batches = ab_in / 8;
        let inv_inner = 1.0 / ab_in as f64;

        let mut gap_sum = 0.0;
        let mut gap_moments = MonteCarloMoments::default();

        for o in 0..ab_out {
            // Simulate one outer path (lane 0) and record Markov state & payoff at every exercise date.
            let mut st_o = SimdState6::initial(mp.v0);
            let mut outer_states = Vec::with_capacity(n_ex);
            let mut h_outer = vec![0.0; n_ex];
            let mut ex_ind = vec![false; n_ex];

            for (step, sc) in steps.iter().enumerate() {
                let n4 = rng_outer.normal4(o as u64, step as u32);
                qe_step_6state_simd(
                    &mp,
                    sc,
                    F64x8::splat(n4[0]),
                    F64x8::splat(n4[1]),
                    F64x8::splat(n4[2]),
                    &mut st_o,
                );
                if let Some(ei) = ex_at_step[step + 1] {
                    let df = p0_ex[ei] * (-st_o.int_x.to_array()[0]).exp();
                    let (fl, ann) = swap_legs[ei].floating_and_annuity(&st_o);
                    let fl0 = fl.to_array()[0];
                    let ann0 = ann.to_array()[0];
                    let raw0 = omega * (fl0 - spec.exercises[ei].strike * ann0);
                    if !df.is_finite() || !fl0.is_finite() || !ann0.is_finite() || !raw0.is_finite()
                    {
                        return Err(Qg2fSvError::NumericalFailure(
                            "non-finite Bermudan AB outer path payoff".into(),
                        ));
                    }
                    let imm = spec.notional * raw0.max(0.0);
                    let pv0 = df * imm;
                    if !pv0.is_finite() {
                        return Err(Qg2fSvError::NumericalFailure(
                            "non-finite Bermudan AB outer path PV".into(),
                        ));
                    }
                    let x1 = st_o.x1.to_array()[0];
                    let x2 = st_o.x2.to_array()[0];
                    let v = st_o.v.to_array()[0];
                    h_outer[ei] = pv0;
                    ex_ind[ei] = if ei + 1 == n_ex {
                        true
                    } else if imm > 0.0 {
                        policies[ei]
                            .as_ref()
                            .is_some_and(|pol| imm >= pol.eval(x1, x2, v, 0.0))
                    } else {
                        false
                    };
                    outer_states.push(st_o);
                }
            }

            // Nested inner sub-simulations from each outer state l < n_ex - 1 to estimate C_l.
            let mut c_hat = vec![0.0; n_ex];
            for l in 0..n_ex - 1 {
                let start_step = ex_step_idx[l];
                let mut cont_sum = 0.0;
                for ib in 0..inner_batches {
                    let mut st_i = outer_states[l];
                    let mut stopped = [false; 8];
                    let mut spv = [0.0; 8];
                    let batch_id = (o * n_ex + l) * inner_batches + ib;
                    for (step, sc) in steps.iter().enumerate().skip(start_step) {
                        let (zv, z1, z2) =
                            batch_antithetic_normals(&rng_inner, batch_id, step as u32);
                        qe_step_6state_simd(&mp, sc, zv, z1, z2, &mut st_i);
                        if let Some(ei) = ex_at_step[step + 1] {
                            let df = F64x8::splat(p0_ex[ei]) * (-st_i.int_x).exp();
                            let (fl, ann) = swap_legs[ei].floating_and_annuity(&st_i);
                            let raw_swap = F64x8::splat(omega)
                                * (fl - F64x8::splat(spec.exercises[ei].strike) * ann);
                            check_simd_finite(df, "Bermudan AB inner df")?;
                            check_simd_finite(fl, "Bermudan AB inner floating leg")?;
                            check_simd_finite(ann, "Bermudan AB inner annuity")?;
                            check_simd_finite(raw_swap, "Bermudan AB inner swap value")?;
                            let imm =
                                F64x8::splat(spec.notional) * raw_swap.simd_max(F64x8::splat(0.0));
                            let pv = df * imm;
                            check_simd_finite(pv, "Bermudan AB inner PV")?;
                            let x1_a = st_i.x1.to_array();
                            let x2_a = st_i.x2.to_array();
                            let v_a = st_i.v.to_array();
                            let im_a = imm.to_array();
                            let pv_a = pv.to_array();
                            for lane in 0..8 {
                                if !stopped[lane] {
                                    let do_ex = if ei + 1 == n_ex {
                                        true
                                    } else if im_a[lane] > 0.0 {
                                        policies[ei].as_ref().is_some_and(|pol| {
                                            im_a[lane]
                                                >= pol.eval(x1_a[lane], x2_a[lane], v_a[lane], 0.0)
                                        })
                                    } else {
                                        false
                                    };
                                    if do_ex {
                                        stopped[lane] = true;
                                        spv[lane] = pv_a[lane];
                                    }
                                }
                            }
                        }
                    }
                    cont_sum += spv.iter().sum::<f64>();
                }
                c_hat[l] = cont_sum * inv_inner;
            }

            // Cancellation-free Andersen-Broadie zero-mean martingale duality gap:
            //   M_l = L_0 + sum_{j=0}^{l-1} (L_{j+1} - C_j) = L_l + sum_{j=0}^{l-1} (L_j - C_j),
            // where L_j - C_j == 0 identically whenever ex_ind[j] == false.
            let l_val: Vec<f64> = (0..n_ex)
                .map(|l| if ex_ind[l] { h_outer[l] } else { c_hat[l] })
                .collect();
            let mut excess_sum = 0.0;
            let mut max_diff = h_outer[0] - l_val[0];
            if ex_ind[0] {
                excess_sum += l_val[0] - c_hat[0];
            }
            for l in 1..n_ex {
                let d = h_outer[l] - (l_val[l] + excess_sum);
                if d > max_diff {
                    max_diff = d;
                }
                if ex_ind[l] {
                    excess_sum += l_val[l] - c_hat[l];
                }
            }
            gap_sum += max_diff;
            gap_moments.push(max_diff).map_err(sample_err)?;
        }

        let gap = gap_sum / ab_out as f64;
        let gap_se = pair_se(&gap_moments)?;
        let up = lsmc_lower_bound + gap;
        let up_se = lsmc_std_error.hypot(gap_se);
        if !gap.is_finite() || !up.is_finite() || !up_se.is_finite() {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite Bermudan swaption AB dual estimate".into(),
            ));
        }
        (Some(up), Some(up_se), Some(gap))
    } else {
        (None, None, None)
    };

    Ok(Qg2fSvBermudanMcReport {
        lsmc_lower_bound,
        lsmc_std_error,
        ab_upper_bound,
        ab_std_error,
        duality_gap,
        european_prices,
        european_std_errors,
        discount_bond_prices,
        exact_discount_bonds: p0_ex,
    })
}

/// Precomputed steepener coupon simulation data in `S: SimdScalar`.
pub(super) struct SimdSteepenerCouponData<S: SimdScalar> {
    p0_tp: f64,
    gp1: S,
    gp2: S,
    gp1_sq_h: S,
    gp12: S,
    gp2_sq_h: S,
    swap1: SimdSwapLegs<S>,
    swap2: SimdSwapLegs<S>,
    scale_omega: f64,
    gearing_1: f64,
    gearing_2: f64,
    margin: f64,
    floor: f64,
    cap: f64,
    fixed_rate: f64,
}

impl SimdSteepenerCouponData<F64x8> {
    pub(super) fn build_all<
        D: YieldTermStructure<f64> + ?Sized,
        F: YieldTermStructure<f64> + ?Sized,
    >(
        model: &Qg2fSvModel<f64>,
        discount_curve: &D,
        forward_curve: &F,
        spec: &Qg2fSvBermudanSteepenerSpec<f64>,
        p0_tf_all: &[f64],
        p0_tp_all: &[f64],
    ) -> Result<Vec<Self>, Qg2fSvError> {
        let omega = if spec.is_receiver_of_steepener {
            1.0
        } else {
            -1.0
        };
        let mut cpn_data = Vec::with_capacity(spec.coupons.len());
        for (ci, c) in spec.coupons.iter().enumerate() {
            let [gp1, gp2] = model.g_factors(c.fixing_time, c.payment_time);
            cpn_data.push(Self {
                p0_tp: p0_tp_all[ci],
                gp1: F64x8::splat(gp1),
                gp2: F64x8::splat(gp2),
                gp1_sq_h: F64x8::splat(0.5 * gp1 * gp1),
                gp12: F64x8::splat(gp1 * gp2),
                gp2_sq_h: F64x8::splat(0.5 * gp2 * gp2),
                swap1: SimdSwapLegs::build(
                    F64x8::splat(model.kappa_1),
                    F64x8::splat(model.kappa_2),
                    discount_curve,
                    forward_curve,
                    c.fixing_time,
                    p0_tf_all[ci],
                    &c.swap_times_1,
                )?,
                swap2: SimdSwapLegs::build(
                    F64x8::splat(model.kappa_1),
                    F64x8::splat(model.kappa_2),
                    discount_curve,
                    forward_curve,
                    c.fixing_time,
                    p0_tf_all[ci],
                    &c.swap_times_2,
                )?,
                scale_omega: spec.notional * c.accrual_factor * omega,
                gearing_1: c.gearing_1,
                gearing_2: c.gearing_2,
                margin: c.margin,
                floor: c.floor,
                cap: c.cap,
                fixed_rate: c.fixed_rate,
            });
        }
        Ok(cpn_data)
    }

    #[inline]
    fn eval(
        &self,
        st: &SimdState6<F64x8>,
        memory_weight: f64,
        c_run: &mut F64x8,
    ) -> Result<(F64x8, F64x8), Qg2fSvError> {
        let arg_pay = -(st.int_x
            + self.gp1 * st.x1
            + self.gp2 * st.x2
            + self.gp1_sq_h * st.y11
            + self.gp12 * st.y12
            + self.gp2_sq_h * st.y22);
        let df_pay = F64x8::splat(self.p0_tp) * arg_pay.exp();
        let r1 = self.swap1.swap_rate(st);
        let r2 = self.swap2.swap_rate(st);
        check_simd_finite(df_pay, "steepener coupon payment df")?;
        check_simd_finite(r1, "steepener coupon swap rate 1")?;
        check_simd_finite(r2, "steepener coupon swap rate 2")?;
        let raw = F64x8::splat(memory_weight) * *c_run + F64x8::splat(self.gearing_1) * r1
            - F64x8::splat(self.gearing_2) * r2
            + F64x8::splat(self.margin);
        check_simd_finite(raw, "steepener coupon raw rate")?;
        let collared = raw
            .simd_max(F64x8::splat(self.floor))
            .simd_min(F64x8::splat(self.cap));
        *c_run = collared;
        let cf_pv =
            F64x8::splat(self.scale_omega) * (collared - F64x8::splat(self.fixed_rate)) * df_pay;
        check_simd_finite(cf_pv, "steepener coupon PV")?;
        Ok((cf_pv, df_pay))
    }
}

/// Pass-1 LSMC immediate & continuation policy trainer for Bermudan callable CMS steepeners
/// shared across QE-MC and SIMD AAD.
#[allow(clippy::too_many_arguments)]
pub(super) fn train_steepener_lsmc_policies(
    spec: &Qg2fSvBermudanSteepenerSpec<f64>,
    mp: &SimdModelPrefix<F64x8>,
    steps: &[SimdStepCoeff<F64x8>],
    cpn_at_step: &[Option<usize>],
    call_of_cpn: &[Option<usize>],
    p0_call: &[f64],
    cpn_data: &[SimdSteepenerCouponData<F64x8>],
    n_train: usize,
    seed: u64,
) -> Result<(Vec<LsmcPolicy2F>, Vec<Option<LsmcPolicy2F>>), Qg2fSvError> {
    let n_cpn = spec.coupons.len();
    let n_calls = spec.call_indices.len();
    let has_mem = spec.memory_weight > 0.0;

    let mut x1s = vec![vec![0.0; n_train]; n_calls];
    let mut x2s = vec![vec![0.0; n_train]; n_calls];
    let mut vs = vec![vec![0.0; n_train]; n_calls];
    let mut c_prevs = vec![vec![0.0; n_train]; n_calls];
    let mut call_dfs = vec![vec![0.0; n_train]; n_calls];
    let mut tail_z = vec![vec![0.0; n_train]; n_calls];

    let rng_train = PhiloxRng::new(seed);
    for b in 0..(n_train / 8) {
        let mut st = SimdState6::initial(mp.v0);
        let mut c_run = F64x8::splat(spec.initial_coupon_rate);
        let mut cf_per_cpn = vec![[0.0; 8]; n_cpn];
        for (step, sc) in steps.iter().enumerate() {
            let (zv, z1, z2) = batch_antithetic_normals(&rng_train, b, step as u32);
            qe_step_6state_simd(mp, sc, zv, z1, z2, &mut st);
            if let Some(ci) = cpn_at_step[step + 1] {
                if let Some(l) = call_of_cpn[ci] {
                    let df_call_v = F64x8::splat(p0_call[l]) * (-st.int_x).exp();
                    check_simd_finite(df_call_v, "steepener training call df")?;
                    let df_call = df_call_v.to_array();
                    let x1_a = st.x1.to_array();
                    let x2_a = st.x2.to_array();
                    let v_a = st.v.to_array();
                    let cp_a = c_run.to_array();
                    for lane in 0..8 {
                        let p = 8 * b + lane;
                        x1s[l][p] = x1_a[lane];
                        x2s[l][p] = x2_a[lane];
                        vs[l][p] = v_a[lane];
                        c_prevs[l][p] = cp_a[lane];
                        call_dfs[l][p] = df_call[lane];
                    }
                }
                let (cf_pv, _) = cpn_data[ci].eval(&st, spec.memory_weight, &mut c_run)?;
                cf_per_cpn[ci] = cf_pv.to_array();
            }
        }
        // Suffix-sum discounted realized cashflows Z_l = sum_{k >= k_l} cf_k.
        let mut suffix = [0.0; 8];
        for ci in (0..n_cpn).rev() {
            for lane in 0..8 {
                suffix[lane] += cf_per_cpn[ci][lane];
            }
            if let Some(l) = call_of_cpn[ci] {
                for lane in 0..8 {
                    tail_z[l][8 * b + lane] = suffix[lane];
                }
            }
        }
    }

    let all_idx: Vec<usize> = (0..n_train).collect();
    let mut imm_policies: Vec<LsmcPolicy2F> = Vec::with_capacity(n_calls);
    for l in 0..n_calls {
        let targets: Vec<f64> = (0..n_train)
            .map(|p| tail_z[l][p] / call_dfs[l][p])
            .collect();
        let cs_opt = has_mem.then_some(c_prevs[l].as_slice());
        let pol = LsmcPolicy2F::fit(&x1s[l], &x2s[l], &vs[l], cs_opt, &targets, &all_idx)
            .ok_or_else(|| {
                Qg2fSvError::NumericalFailure("steepener immediate-value regression failed".into())
            })?;
        imm_policies.push(pol);
    }

    // Backward LSMC continuation regression from call `n_calls - 2` down to `0`.
    let mut cont_policies: Vec<Option<LsmcPolicy2F>> = vec![None; n_calls];
    let mut cf_stopped = vec![0.0; n_train];
    let last_l = n_calls - 1;
    for p in 0..n_train {
        let h_hat = imm_policies[last_l].eval(
            x1s[last_l][p],
            x2s[last_l][p],
            vs[last_l][p],
            c_prevs[last_l][p],
        );
        if h_hat > 0.0 {
            cf_stopped[p] = tail_z[last_l][p];
        }
    }
    for l in (0..last_l).rev() {
        let targets: Vec<f64> = (0..n_train)
            .map(|p| cf_stopped[p] / call_dfs[l][p])
            .collect();
        let cs_opt = has_mem.then_some(c_prevs[l].as_slice());
        let pol = LsmcPolicy2F::fit(&x1s[l], &x2s[l], &vs[l], cs_opt, &targets, &all_idx)
            .ok_or_else(|| {
                Qg2fSvError::NumericalFailure("steepener continuation regression failed".into())
            })?;
        for p in 0..n_train {
            let h_hat = imm_policies[l].eval(x1s[l][p], x2s[l][p], vs[l][p], c_prevs[l][p]);
            let c_hat = pol.eval(x1s[l][p], x2s[l][p], vs[l][p], c_prevs[l][p]);
            if h_hat > 0.0 && h_hat >= c_hat {
                cf_stopped[p] = tail_z[l][p];
            }
        }
        cont_policies[l] = Some(pol);
    }
    Ok((imm_policies, cont_policies))
}

/// Prices a Bermudan Callable CMS Steepener (with optional snowball/memory feature) via
/// 6-state 8-lane SIMD smooth-QE MC, 2-pass out-of-sample LSMC, and Andersen-Broadie dual.
pub fn price_qg2f_sv_bermudan_steepener_qe_mc<
    D: YieldTermStructure<f64> + ?Sized,
    F: YieldTermStructure<f64> + ?Sized,
>(
    model: &Qg2fSvModel<f64>,
    discount_curve: &D,
    forward_curve: &F,
    spec: &Qg2fSvBermudanSteepenerSpec<f64>,
    cfg: &Qg2fSvMcConfig,
) -> Result<Qg2fSvSteepenerMcReport, Qg2fSvError> {
    model.validate()?;
    spec.validate()?;

    let n_cpn = spec.coupons.len();
    let n_calls = spec.call_indices.len();
    let horizon = spec.coupons[n_cpn - 1].fixing_time;
    let cpn_times: Vec<f64> = spec.coupons.iter().map(|c| c.fixing_time).collect();
    let mut mandatory = cpn_times.clone();
    for p in &model.pillars {
        if p.time < horizon {
            mandatory.push(p.time);
        }
    }
    let time_grid = build_time_grid(horizon, &mandatory, cfg.steps_per_year, cfg.min_steps);
    let (n_train, n_eval, ab_out, ab_in) = cfg.validate(time_grid.len() - 1, n_calls)?;

    let (cpn_step_idx, cpn_at_step) = map_events_to_grid(
        &time_grid,
        &cpn_times,
        "steepener coupon fixing_times collide or fall off the MC time grid",
    )?;
    let mut call_of_cpn: Vec<Option<usize>> = vec![None; n_cpn];
    for (l, &ci) in spec.call_indices.iter().enumerate() {
        call_of_cpn[ci] = Some(l);
    }

    let p0_tf_all: Vec<f64> = spec
        .coupons
        .iter()
        .map(|c| checked_df(discount_curve, c.fixing_time, "steepener fixing df"))
        .collect::<Result<_, _>>()?;
    let p0_cpn_pay: Vec<f64> = spec
        .coupons
        .iter()
        .map(|c| checked_df(discount_curve, c.payment_time, "steepener payment df"))
        .collect::<Result<_, _>>()?;
    let p0_call: Vec<f64> = spec.call_indices.iter().map(|&ci| p0_tf_all[ci]).collect();

    let cpn_data = SimdSteepenerCouponData::build_all(
        model,
        discount_curve,
        forward_curve,
        spec,
        &p0_tf_all,
        &p0_cpn_pay,
    )?;

    let (mp, steps) = build_primal_prefix_and_steps(model, &time_grid);
    let eval_coupon_simd = |ci: usize,
                            st: &SimdState6<F64x8>,
                            c_run: &mut F64x8|
     -> Result<(F64x8, F64x8), Qg2fSvError> {
        cpn_data[ci].eval(st, spec.memory_weight, c_run)
    };

    // Pass 1: Train LSMC regressions (immediate tail value H_l and continuation C_l) on `n_train`.
    let (imm_policies, cont_policies) = train_steepener_lsmc_policies(
        spec,
        &mp,
        &steps,
        &cpn_at_step,
        &call_of_cpn,
        &p0_call,
        &cpn_data,
        n_train,
        cfg.seed,
    )?;
    let last_l = n_calls - 1;

    let policy_exercises = |l: usize, x1: f64, x2: f64, v: f64, cp: f64| -> bool {
        let h_hat = imm_policies[l].eval(x1, x2, v, cp);
        if h_hat <= 0.0 {
            return false;
        }
        if l == last_l {
            true
        } else {
            cont_policies[l]
                .as_ref()
                .is_none_or(|cpol| h_hat >= cpol.eval(x1, x2, v, cp))
        }
    };

    // Pass 2: Out-of-sample evaluation on `n_eval` fresh antithetic paths.
    let rng_eval = PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut nc_sum = 0.0;
    let mut nc_pairs = MonteCarloMoments::default();
    let mut opt_sum = 0.0;
    let mut opt_pairs = MonteCarloMoments::default();
    let mut euro_sum = vec![0.0; n_calls];
    let mut bond_sum = vec![0.0; n_cpn];

    for b in 0..(n_eval / 8) {
        let mut st = SimdState6::initial(mp.v0);
        let mut c_run = F64x8::splat(spec.initial_coupon_rate);
        let mut cf_per_cpn = vec![[0.0; 8]; n_cpn];
        let mut stopped_at = [None::<usize>; 8];
        let mut eur_ex = vec![[false; 8]; n_calls];

        for (step, sc) in steps.iter().enumerate() {
            let (zv, z1, z2) = batch_antithetic_normals(&rng_eval, b, step as u32);
            qe_step_6state_simd(&mp, sc, zv, z1, z2, &mut st);
            if let Some(ci) = cpn_at_step[step + 1] {
                if let Some(l) = call_of_cpn[ci] {
                    let x1_a = st.x1.to_array();
                    let x2_a = st.x2.to_array();
                    let v_a = st.v.to_array();
                    let cp_a = c_run.to_array();
                    for lane in 0..8 {
                        if imm_policies[l].eval(x1_a[lane], x2_a[lane], v_a[lane], cp_a[lane]) > 0.0
                        {
                            eur_ex[l][lane] = true;
                        }
                        if stopped_at[lane].is_none()
                            && policy_exercises(l, x1_a[lane], x2_a[lane], v_a[lane], cp_a[lane])
                        {
                            stopped_at[lane] = Some(l);
                        }
                    }
                }
                let (cf_pv, df_pay) = eval_coupon_simd(ci, &st, &mut c_run)?;
                cf_per_cpn[ci] = cf_pv.to_array();
                let df_a = df_pay.to_array();
                for &d in &df_a {
                    bond_sum[ci] += d;
                }
            }
        }

        let mut suffix = [0.0; 8];
        let mut z_call = vec![[0.0; 8]; n_calls];
        for ci in (0..n_cpn).rev() {
            for lane in 0..8 {
                suffix[lane] += cf_per_cpn[ci][lane];
            }
            if let Some(l) = call_of_cpn[ci] {
                z_call[l] = suffix;
            }
        }
        let nc_arr = suffix;
        let mut opt_arr = [0.0; 8];
        for lane in 0..8 {
            nc_sum += nc_arr[lane];
            if let Some(l) = stopped_at[lane] {
                opt_arr[lane] = z_call[l][lane];
            }
            opt_sum += opt_arr[lane];
            for l in 0..n_calls {
                if eur_ex[l][lane] {
                    euro_sum[l] += z_call[l][lane];
                }
            }
        }
        for pair in 0..4 {
            nc_pairs
                .push(nc_arr[2 * pair].midpoint(nc_arr[2 * pair + 1]))
                .map_err(sample_err)?;
            opt_pairs
                .push(opt_arr[2 * pair].midpoint(opt_arr[2 * pair + 1]))
                .map_err(sample_err)?;
        }
    }

    let inv_eval = 1.0 / n_eval as f64;
    let non_callable_pv = nc_sum * inv_eval;
    let non_callable_std_error = pair_se(&nc_pairs)?;
    let bermudan_option_lsmc_lower = opt_sum * inv_eval;
    let bermudan_option_lsmc_std_error = pair_se(&opt_pairs)?;
    let european_option_prices: Vec<f64> = euro_sum.iter().map(|&s| s * inv_eval).collect();
    let discount_bond_prices: Vec<f64> = bond_sum.iter().map(|&s| s * inv_eval).collect();
    if !non_callable_pv.is_finite()
        || !non_callable_std_error.is_finite()
        || !bermudan_option_lsmc_lower.is_finite()
        || !bermudan_option_lsmc_std_error.is_finite()
        || !european_option_prices.iter().all(|v| v.is_finite())
        || !discount_bond_prices.iter().all(|v| v.is_finite())
    {
        return Err(Qg2fSvError::NumericalFailure(
            "non-finite expectation in Bermudan steepener QE-MC report".into(),
        ));
    }

    // Pass 3: Andersen-Broadie nested martingale dual upper bound on the Bermudan option.
    let (ab_upper, ab_se, duality_gap) = if ab_out > 0 && ab_in > 0 && n_calls > 1 {
        let rng_outer = PhiloxRng::new(cfg.seed ^ 0xD1B5_4A32_D192_ED03);
        let rng_inner = PhiloxRng::new(cfg.seed ^ 0x94D0_49BB_1331_11EB);
        let inner_batches = ab_in / 8;
        let inv_inner = 1.0 / ab_in as f64;

        let mut gap_sum = 0.0;
        let mut gap_moments = MonteCarloMoments::default();

        for o in 0..ab_out {
            let mut st_o = SimdState6::initial(mp.v0);
            let mut c_run_o = F64x8::splat(spec.initial_coupon_rate);
            let mut outer_states = Vec::with_capacity(n_calls);
            let mut outer_first_cf = vec![0.0; n_calls];
            let mut outer_c_after = Vec::with_capacity(n_calls);
            let mut ex_ind = vec![false; n_calls];

            for (step, sc) in steps.iter().enumerate() {
                let n4 = rng_outer.normal4(o as u64, step as u32);
                qe_step_6state_simd(
                    &mp,
                    sc,
                    F64x8::splat(n4[0]),
                    F64x8::splat(n4[1]),
                    F64x8::splat(n4[2]),
                    &mut st_o,
                );
                if let Some(ci) = cpn_at_step[step + 1] {
                    let c_before = c_run_o.to_array()[0];
                    let (cf_pv, _) = eval_coupon_simd(ci, &st_o, &mut c_run_o)?;
                    if let Some(l) = call_of_cpn[ci] {
                        let x1 = st_o.x1.to_array()[0];
                        let x2 = st_o.x2.to_array()[0];
                        let v = st_o.v.to_array()[0];
                        ex_ind[l] = policy_exercises(l, x1, x2, v, c_before);
                        outer_states.push(st_o);
                        outer_first_cf[l] = cf_pv.to_array()[0];
                        outer_c_after.push(c_run_o.to_array()[0]);
                    }
                }
            }

            // Nested inner sub-simulations from each outer call state l to estimate
            // both h_hat[l] = E_{T_l}[Z_l] and c_hat[l] = E_{T_l}[Q_{l+1}].
            let mut h_hat = vec![0.0; n_calls];
            let mut c_hat = vec![0.0; n_calls];
            for l in 0..n_calls {
                let start_cpn = spec.call_indices[l];
                let start_step = cpn_step_idx[start_cpn];
                let mut h_acc = 0.0;
                let mut c_acc = 0.0;
                for ib in 0..inner_batches {
                    let mut st_i = outer_states[l];
                    let mut c_run_i = F64x8::splat(outer_c_after[l]);
                    let mut cf_after = vec![[0.0; 8]; n_cpn];
                    cf_after[start_cpn] = [outer_first_cf[l]; 8];
                    let mut stopped_at = [None::<usize>; 8];

                    let batch_id = (o * n_calls + l) * inner_batches + ib;
                    for (step, sc) in steps.iter().enumerate().skip(start_step) {
                        let (zv, z1, z2) =
                            batch_antithetic_normals(&rng_inner, batch_id, step as u32);
                        qe_step_6state_simd(&mp, sc, zv, z1, z2, &mut st_i);
                        if let Some(ci) = cpn_at_step[step + 1] {
                            if let Some(ll) = call_of_cpn[ci]
                                && ll > l
                            {
                                let x1_a = st_i.x1.to_array();
                                let x2_a = st_i.x2.to_array();
                                let v_a = st_i.v.to_array();
                                let cp_a = c_run_i.to_array();
                                for lane in 0..8 {
                                    if stopped_at[lane].is_none()
                                        && policy_exercises(
                                            ll, x1_a[lane], x2_a[lane], v_a[lane], cp_a[lane],
                                        )
                                    {
                                        stopped_at[lane] = Some(ll);
                                    }
                                }
                            }
                            let (cf_pv, _) = eval_coupon_simd(ci, &st_i, &mut c_run_i)?;
                            cf_after[ci] = cf_pv.to_array();
                        }
                    }
                    let mut suffix = [0.0; 8];
                    let mut z_inner = vec![[0.0; 8]; n_calls];
                    for ci in (start_cpn..n_cpn).rev() {
                        for lane in 0..8 {
                            suffix[lane] += cf_after[ci][lane];
                        }
                        if let Some(ll) = call_of_cpn[ci] {
                            z_inner[ll] = suffix;
                        }
                    }
                    for lane in 0..8 {
                        h_acc += z_inner[l][lane];
                        if let Some(ll) = stopped_at[lane] {
                            c_acc += z_inner[ll][lane];
                        }
                    }
                }
                h_hat[l] = h_acc * inv_inner;
                c_hat[l] = if l + 1 < n_calls {
                    c_acc * inv_inner
                } else {
                    0.0
                };
            }

            if !h_hat.iter().all(|v| v.is_finite()) || !c_hat.iter().all(|v| v.is_finite()) {
                return Err(Qg2fSvError::NumericalFailure(
                    "non-finite Bermudan steepener AB conditional expectation".into(),
                ));
            }
            let h_pos: Vec<f64> = h_hat.iter().map(|&v| v.max(0.0)).collect();
            let l_val: Vec<f64> = (0..n_calls)
                .map(|l| if ex_ind[l] { h_hat[l] } else { c_hat[l] })
                .collect();
            let mut excess_sum = 0.0;
            let mut max_diff = h_pos[0] - l_val[0];
            if ex_ind[0] {
                excess_sum += l_val[0] - c_hat[0];
            }
            for l in 1..n_calls {
                let d = h_pos[l] - (l_val[l] + excess_sum);
                if d > max_diff {
                    max_diff = d;
                }
                if ex_ind[l] {
                    excess_sum += l_val[l] - c_hat[l];
                }
            }
            gap_sum += max_diff;
            gap_moments.push(max_diff).map_err(sample_err)?;
        }

        let gap = gap_sum / ab_out as f64;
        let gap_se = pair_se(&gap_moments)?;
        let up = bermudan_option_lsmc_lower + gap;
        let up_se = bermudan_option_lsmc_std_error.hypot(gap_se);
        if !gap.is_finite() || !up.is_finite() || !up_se.is_finite() {
            return Err(Qg2fSvError::NumericalFailure(
                "non-finite Bermudan steepener AB dual estimate".into(),
            ));
        }
        (Some(up), Some(up_se), Some(gap))
    } else {
        (None, None, None)
    };

    let callable_pv_upper = non_callable_pv - bermudan_option_lsmc_lower;
    let callable_pv_lower = ab_upper.map(|u| non_callable_pv - u);

    Ok(Qg2fSvSteepenerMcReport {
        non_callable_pv,
        non_callable_std_error,
        bermudan_option_lsmc_lower,
        bermudan_option_lsmc_std_error,
        bermudan_option_ab_upper: ab_upper,
        bermudan_option_ab_std_error: ab_se,
        duality_gap,
        callable_pv_upper,
        callable_pv_lower,
        european_option_prices,
        discount_bond_prices,
        exact_discount_bonds: p0_cpn_pay,
    })
}
