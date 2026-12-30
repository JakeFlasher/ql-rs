//! Exact Gaussian `LGM1F` + $C^2$-quintic Andersen–QE CIR variance + Broadie–Kaya
//! conditional orthogonal log-spot step propagator (`CrossAssetHestonPropagator<T>`)
//! under the domestic `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$.

use super::{
    CamEqComponent, CamFxComponent, CamResult, CrossAssetHestonModel, cfin, cnneg, cpos, cwin,
    passive_zero, req, smooth_quintic, smooth_softplus, smooth_sqrt_pos, smooth_upper_bound,
};
use crate::cev_gjr_clv::{ln_gamma_real, ln1p_minus_delta};
use crate::cross_asset_model::{
    CrossAssetCurveProvider, CrossAssetError, IntegrationNode, for_each_piecewise_gl16_node,
    pivoted_cholesky_psd,
};
use ql_ad::{Real, TapeScope};

#[inline]
fn neg_log_norm_cdf<T: Real>(x: T) -> T {
    if x.val() >= -8.0 {
        return -x.norm_cdf().ln();
    }
    x * 0.5 * x + 0.5 * std::f64::consts::TAU.ln() - ql_math::normal_mills_ratio_ad(-x).ln()
}

/// Shared by the cross-asset propagator and the SVJ simulation oracle.
/// Given the CIR mean m, variance sigma_v² vf, and a standard normal z,
/// return the variance and normalized correlated log spot factor.
/// The independent Gaussian log return and its drift are added by the caller.
#[doc(hidden)]
pub fn smooth_heston_qe_step<T: Real>(
    m: T,
    sigma_v: T,
    vf: T,
    z: T,
    rho_eta: T,
    expected_iv: T,
    dt: T,
) -> (T, T) {
    // At vanishing vol of vol, (v_next - m)/sigma_v tends to sqrt(vf) z.
    // Match the integrated variance even for coarse steps and fast reversion.
    let sd = if expected_iv.val() > 0. && !passive_zero(rho_eta) {
        rho_eta * expected_iv.sqrt()
    } else {
        T::zero()
    };
    if passive_zero(sigma_v) || vf.val() <= 0. || m.val() <= 0. {
        return (m.max_val(T::zero()), sd * (z - sd * 0.5));
    }
    let sqrt_vf = vf.sqrt();
    let sig_a = sd / sqrt_vf - rho_eta * rho_eta * (dt * 0.25) * sigma_v;
    smooth_cir_qe(m, sigma_v, sqrt_vf, z, sig_a)
}

// CIR transition and normalized log exponential moment with loading A.
// Taking sigma_v * A keeps the Heston and survival limits regular at zero.
pub(crate) fn smooth_cir_qe<T: Real>(m: T, sigma_v: T, sqrt_vf: T, z: T, sig_a: T) -> (T, T) {
    smooth_cir_qe_with_blend(m, sigma_v, sqrt_vf, z, sig_a, [1.2, 1.8])
}

/// One CIR draw and a log factor with unit conditional exponential mean.
/// The caller supplies positive moments and a validated 1 < lo < hi < 2
/// window for blending the quadratic and exponential laws.
#[doc(hidden)]
pub fn smooth_cir_qe_with_blend<T: Real>(
    m: T,
    sigma_v: T,
    sqrt_vf: T,
    z: T,
    sig_a: T,
    [lo, hi]: [f64; 2],
) -> (T, T) {
    let s_m_hat = sqrt_vf / m;
    let sm = sigma_v * s_m_hat;
    let psi = sm * sm;
    let mass = T::from_f64(2.0) / (psi + T::one());
    let exp_pole = sigma_v * mass / m;

    // The exponential moment must exist for each branch used in the blend.
    let capped = |pole: T| {
        let cap = pole * 0.85;
        if sig_a.val() <= 0.9 * cap.val() {
            sig_a
        } else {
            cap * smooth_upper_bound(sig_a / cap, T::one(), 0.1)
        }
    };
    let quadratic = || {
        // Factor sigma_v out before dividing, also for active sigma_v = 0.
        let tmp = T::from_f64(2.0) - psi;
        let r_hat = s_m_hat / (tmp + (tmp * 2.0).sqrt()).sqrt();
        let r = sigma_v * r_hat;
        let inv_1pr2 = T::one() / (T::one() + r * r);
        let u = T::one() + r * z;
        let next = (m * inv_1pr2) * u * u;
        if passive_zero(sig_a) {
            return (next, T::zero());
        }
        let dv_over_sig =
            (m * inv_1pr2) * (r_hat * z * 2.0 + sigma_v * r_hat * r_hat * (z * z - T::one()));
        let a_hat = m * r_hat * r_hat * inv_1pr2;
        let denom = a_hat * sigma_v * 2.0;
        // For windows extending close to psi=2 the quadratic pole is
        // tighter. The ratio is below 0.98 through psi=1.8.
        let joint_pole = if psi.val() > 1.8 {
            smooth_upper_bound(exp_pole * denom, T::one(), 0.02) / denom
        } else {
            exp_pole
        };
        let loading = if psi.val() >= lo {
            capped(joint_pole)
        } else if denom.val() > 0.0 {
            let w = smooth_quintic(psi, 0.8, lo);
            capped((T::one() - w) / denom + joint_pole * w)
        } else {
            sig_a
        };
        let aa = a_hat * sigma_v * loading;
        let x = aa * 2.0;
        // Center the quadratic log-MGF before taking the small-volatility limit.
        let remainder = -ln1p_minus_delta(-x) * 0.5;
        let log_mgf = (m * a_hat * loading * loading - aa * aa) * 2.0 / (T::one() - x) + remainder;
        (next, loading * dv_over_sig - log_mgf)
    };

    let exponential = || {
        // Keep the soft transition at least 95 widths from the lower
        // integration limit, including custom windows near psi=1.
        let eps = if lo < 1.2 { (lo - 1.) * 0.005 } else { 1e-3 };
        let x = std::f64::consts::PI * eps;
        let scale = m / mass * (x.sin() / x);
        let next = scale * smooth_softplus(mass.ln() + neg_log_norm_cdf(-z), eps);
        if passive_zero(sig_a) {
            return (next, T::zero());
        }
        // Softplus changes the exponential law. Integrating its MGF over
        // y = log(mass / U) gives a beta integral. The sinc factor above
        // restores E[v] = m. The omitted lower tail is below exp(-95).
        let a = capped(exp_pole) / sigma_v;
        let t = a * scale;
        let b = T::one() - t * eps;
        let log_ratio = ln_gamma_real(b + eps) - ln_gamma_real(b) + ln_gamma_real(1.0 - eps);
        let log_mgf = (mass * (t / (T::one() - t)) * log_ratio.exp()).ln_1p();
        (next, a * next - log_mgf)
    };

    if psi.val() <= lo {
        quadratic()
    } else if psi.val() >= hi {
        exponential()
    } else {
        let (vq, lq) = quadratic();
        let (ve, le) = exponential();
        let (wq, we) = if psi.val() <= lo.midpoint(hi) {
            let w = smooth_quintic(psi, lo, hi);
            (T::one() - w, w)
        } else {
            let w = smooth_quintic(-psi, -hi, -lo);
            (w, T::one() - w)
        };
        // Mix normalized spot multipliers. Averaging their logs loses
        // forward value even when each branch is a martingale.
        let (hi, lo, wh, wl) = if lq.val() >= le.val() {
            (lq, le, wq, we)
        } else {
            (le, lq, we, wq)
        };
        let diff = lo - hi;
        let log_factor = hi
            + if diff.val() > -0.5 {
                (wl * diff.exp_m1()).ln_1p()
            } else {
                (wh + wl * diff.exp()).ln()
            };
        (vq * wq + ve * we, log_factor)
    }
}

/// Conditional CIR moments shared by the cross-asset and jump-diffusion simulators.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonQeMoments<T: Real> {
    dt: T,
    decay: T,
    complement: T,
    initial_dt: T,
    target_dt: T,
}

impl<T: Real> HestonQeMoments<T> {
    pub fn new(kappa: T, dt: T) -> Self {
        let x = kappa * dt;
        let (initial, target) = crate::heston::mean_reverting_weights(x);
        Self {
            dt,
            decay: (-x).exp(),
            complement: -(-x).exp_m1(),
            initial_dt: initial * dt,
            target_dt: target * dt,
        }
    }

    pub fn dt(&self) -> T {
        self.dt
    }

    /// Mean, variance divided by vol-of-vol squared, and expected integrated variance.
    pub fn evaluate(&self, v: T, theta: T) -> (T, T, T) {
        let initial = v * self.decay;
        let mean = initial + theta * self.complement;
        let vf = self.initial_dt * (initial + theta * (self.complement * 0.5));
        let integral = v * self.initial_dt + theta * self.target_dt;
        (mean, vf, integral)
    }
}

/// Variance state, its Gaussian driver and the two linear Girsanov integrals.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CirStepCoeffs<T: Real> {
    state: usize,
    driver: usize,
    theta: T,
    sigma_v: T,
    rho: T,
    eta: T,
    moments: HestonQeMoments<T>,
    domestic: (T, T),
    quanto: (T, T),
}

// A BS driver already includes its volatility. Heston drivers are standard
// normals, with the step standard deviation supplied after sampling variance.
#[derive(Clone, Copy)]
struct SpotScale<T> {
    loading: T,
    start_vol: T,
    forecast_vol: T,
}

impl<T: Real> SpotScale<T> {
    fn unit() -> Self {
        Self {
            loading: T::one(),
            start_vol: T::one(),
            forecast_vol: T::one(),
        }
    }
}

impl<T: Real> CirStepCoeffs<T> {
    fn shifted_mean(&self, mean: T, start_vol: T, fx: SpotScale<T>) -> T {
        let w0 = self.domestic.0 + self.quanto.0 * fx.start_vol;
        let w1 = self.domestic.1 + self.quanto.1 * fx.forecast_vol;
        if mean.val() <= 0. || (passive_zero(w0) && passive_zero(w1)) {
            return mean;
        }
        // Keep the smoothing relative to the conditional variance. At zero
        // variance with zero immigration the process remains absorbed.
        let positive = |m: T| {
            let floor = mean.val() * 1e-12;
            let eps = mean.val() * 1e-4;
            if m.val() > 40. * eps {
                m
            } else if eps > 0. {
                smooth_softplus(m - floor, eps) + floor
            } else {
                m.max_val(T::zero())
            }
        };
        // A draw in its own predicted mean would invalidate the QE normalizer.
        let predicted = positive(mean + self.sigma_v * (w0 + w1) * start_vol);
        positive(mean + self.sigma_v * (w0 * start_vol + w1 * smooth_sqrt_pos(predicted)))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct SpotStep<T: Real> {
    state: usize,
    driver: usize,
    cir: Option<CirStepCoeffs<T>>,
    drift: T,
    cross: T,
}

impl<T: Real> SpotStep<T> {
    fn sample(
        &self,
        current: &[T],
        g: &[T],
        next: &mut [T],
        fx: SpotScale<T>,
    ) -> (T, SpotScale<T>) {
        let z_spot = g[self.driver];
        let Some(cir) = &self.cir else {
            return (self.drift + self.cross + z_spot, SpotScale::unit());
        };
        let v = current[cir.state];
        let z_var = g[cir.driver];
        let dt = cir.moments.dt;
        let (mean, vf, expected_iv) = cir.moments.evaluate(v, cir.theta);
        let start_vol = smooth_sqrt_pos(v);
        let shifted = cir.shifted_mean(mean, start_vol, fx);
        let (v_next, log_factor) = smooth_heston_qe_step(
            shifted,
            cir.sigma_v,
            vf,
            z_var,
            cir.rho * cir.eta,
            expected_iv,
            dt,
        );
        next[cir.state] = v_next;
        let integral = (expected_iv + (v_next - mean) * (dt * 0.5)).max_val(T::zero());
        let loading = cir.eta * smooth_sqrt_pos(integral);
        let z_orth = z_spot - cir.rho * z_var;
        let orthogonal = T::one() - cir.rho * cir.rho;
        let orth_var = if (cir.eta.val() * cir.eta.val()).is_normal() {
            orthogonal * cir.eta * cir.eta * integral
        } else {
            T::sum_products(&[(
                ql_ad::ScaledJetCoeff::from_f64(1.),
                [orthogonal, cir.eta, cir.eta, integral],
            )])
        };
        let increment = log_factor - orth_var * 0.5 + loading * z_orth;
        let scale = SpotScale {
            loading,
            start_vol,
            forecast_vol: smooth_sqrt_pos(shifted),
        };
        (self.drift + self.cross * loading + increment, scale)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FxStepKernel<T: Real> {
    spot: SpotStep<T>,
    foreign_ir_drift: T,
    foreign_ir_cov: T,
}

#[derive(Clone, Debug, PartialEq)]
struct EqStepKernel<T: Real> {
    currency: usize,
    spot: SpotStep<T>,
    fx_ir_cov: T,
    fx_eq_cov: T,
}

/// Precomputed single-step transition kernel on $[t_k, t_{k+1}]$ for [`CrossAssetHestonPropagator`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetHestonStep<T: Real = f64> {
    pub t_start: f64,
    pub t_end: f64,
    pub dt: f64,
    pub state_dim: usize,
    pub gauss_dim: usize,
    pub active_rank: usize,
    /// Row-major `gauss_dim x gauss_dim` exact Gaussian step covariance $C_k$.
    pub gauss_covariance: Vec<T>,
    /// Row-major `gauss_dim x gauss_dim` pivoted Cholesky factor $L_k$ ($L_k L_k^\top = C_k$).
    pub gauss_diffusion_sqrt: Vec<T>,
    num_currencies: usize,
    dh_ir: Vec<T>,
    fx_kernels: Vec<FxStepKernel<T>>,
    eq_kernels: Vec<EqStepKernel<T>>,
}

impl<T: Real> CrossAssetHestonStep<T> {
    /// Advances `current_state` over $[t_k, t_{k+1}]$ into `next_state` using `normal_draws`
    /// (length must be at least `active_rank`).
    pub fn advance(&self, current_state: &[T], normal_draws: &[T], next_state: &mut [T]) {
        assert_eq!(current_state.len(), self.state_dim);
        assert_eq!(next_state.len(), self.state_dim);
        assert!(normal_draws.len() >= self.active_rank);

        let g_dim = self.gauss_dim;
        let cols = self.active_rank;
        let mut g = vec![T::zero(); g_dim];
        for (r, slot) in g.iter_mut().enumerate().take(g_dim) {
            let row_off = r * g_dim;
            let mut acc = T::zero();
            for (c, &zc) in normal_draws.iter().enumerate().take(cols) {
                acc += self.gauss_diffusion_sqrt[row_off + c] * zc;
            }
            *slot = acc;
        }

        let n_ccy = self.num_currencies;
        // Layout of g:
        // [0..n_ccy]: G_{z, c} = int_s^t alpha_c(u) dW_{z_c}(u)
        // [n_ccy..2*n_ccy]: G_{I, c} = int_s^t (H_c(t) - H_c(u)) alpha_c(u) dW_{z_c}(u)
        // [2*n_ccy..]: FX & EQ spot/var Gaussians

        // 1. Domestic IR (exact Gaussian martingale under Q^{N_0}):
        let z0_s = current_state[0];
        next_state[0] = z0_s + g[0];
        let g_i0 = g[n_ccy];

        // Match the drift to the exposure actually simulated, including the
        // FX conversion in a foreign equity and the domestic numeraire.
        let mut fx_scale = vec![SpotScale::unit(); n_ccy];
        for (j, fx) in self.fx_kernels.iter().enumerate() {
            let c = j + 1;
            let x = fx.spot.state;
            let (increment, scale) =
                fx.spot
                    .sample(current_state, &g, next_state, SpotScale::unit());
            fx_scale[c] = scale;
            next_state[c] =
                current_state[c] + fx.foreign_ir_drift - fx.foreign_ir_cov * scale.loading + g[c];
            next_state[x] = current_state[x] + self.dh_ir[0] * z0_s
                - self.dh_ir[c] * current_state[c]
                + increment
                + g_i0
                - g[n_ccy + c];
        }
        for eq in &self.eq_kernels {
            let c = eq.currency;
            let s = eq.spot.state;
            let fx = fx_scale[c];
            let (increment, scale) = eq.spot.sample(current_state, &g, next_state, fx);
            let quanto = (eq.fx_ir_cov + eq.fx_eq_cov * scale.loading) * fx.loading;
            next_state[s] = current_state[s] + self.dh_ir[c] * current_state[c] + increment
                - quanto
                + g[n_ccy + c];
        }
    }

    /// Validate the step and publish the new state only on success.
    pub fn try_advance(
        &self,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            self.validate_factors()?;
            let mut candidate = vec![T::zero(); next_state.len()];
            self.checked_step(current_state, normal_draws, &mut candidate)?;
            next_state.copy_from_slice(&candidate);
            Ok(())
        })
    }

    fn spot_steps(&self) -> impl Iterator<Item = &SpotStep<T>> {
        self.fx_kernels
            .iter()
            .map(|fx| &fx.spot)
            .chain(self.eq_kernels.iter().map(|eq| &eq.spot))
    }

    // Only an individually owned step exposes mutable Gaussian matrices.
    // The path drivers use the propagator's private, prevalidated steps.
    fn validate_factors(&self) -> CamResult<()> {
        cwin(
            self.t_start,
            self.t_end,
            true,
            "invalid Heston step interval",
        )?;
        req(
            self.dt == self.t_end - self.t_start,
            CrossAssetError::InvalidTimeWindow("Heston step duration differs from interval"),
        )?;
        let state_dim = self.num_currencies
            + self.fx_kernels.len()
            + self.eq_kernels.len()
            + self.spot_steps().filter(|spot| spot.cir.is_some()).count();
        req(
            self.state_dim == state_dim
                && self.gauss_dim == state_dim + self.num_currencies
                && self.active_rank <= self.gauss_dim
                && self.gauss_dim.checked_mul(self.gauss_dim)
                    == Some(self.gauss_diffusion_sqrt.len())
                && self.gauss_covariance.len() == self.gauss_diffusion_sqrt.len(),
            CrossAssetError::ParameterLengthMismatch(
                "invalid Heston step or Gaussian factor dimensions",
            ),
        )?;
        let n = self.gauss_dim;
        let l = &self.gauss_diffusion_sqrt;
        let c = &self.gauss_covariance;
        req(
            l.iter().chain(c).all(Real::all_lanes_finite),
            CrossAssetError::NonFiniteInput("Gaussian covariance or diffusion factor"),
        )?;
        for j in 0..n {
            let active = l.chunks_exact(n).any(|row| row[j].val() != 0.);
            req(
                active == (j < self.active_rank),
                CrossAssetError::ParameterLengthMismatch("Gaussian rank does not match factor"),
            )?;
        }
        let trace = (0..n).map(|i| c[i * n + i].val().abs()).sum::<f64>();
        for i in 0..n {
            for j in 0..=i {
                let product = (0..self.active_rank)
                    .map(|k| l[i * n + k].val() * l[j * n + k].val())
                    .sum::<f64>();
                let scale = c[i * n + i].val().abs().sqrt() * c[j * n + j].val().abs().sqrt();
                let tol = 128. * f64::EPSILON * n as f64 * scale + 1e-28 * trace;
                req(
                    c[i * n + j].val() == c[j * n + i].val()
                        && (product - c[i * n + j].val()).abs() <= tol,
                    CrossAssetError::InvalidCorrelationMatrix(
                        "inconsistent Gaussian covariance and factor",
                    ),
                )?;
            }
        }
        Ok(())
    }

    // The path drivers already own scratch storage and a rollback scope.
    fn checked_step(
        &self,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) -> CamResult<()> {
        req(
            current_state.len() == self.state_dim && next_state.len() == self.state_dim,
            CrossAssetError::ParameterLengthMismatch("state slice length must equal state_dim"),
        )?;
        req(
            normal_draws.len() >= self.active_rank,
            CrossAssetError::ParameterLengthMismatch(
                "normal_draws.len() must be at least active_rank",
            ),
        )?;
        for &x in current_state {
            cfin(x, "current_state entry")?;
        }
        for &z in normal_draws {
            cfin(z, "normal draw")?;
        }
        for cir in self.spot_steps().filter_map(|s| s.cir.as_ref()) {
            cnneg(current_state[cir.state], "CIR variance >= 0")?;
        }
        self.advance(current_state, normal_draws, next_state);
        for &x in next_state.iter() {
            cfin(x, "propagated next_state entry")?;
        }
        Ok(())
    }

    /// Allocating convenience wrapper around [`Self::advance`].
    pub fn advance_vec(&self, current_state: &[T], normal_draws: &[T]) -> Vec<T> {
        let mut next = vec![T::zero(); self.state_dim];
        self.advance(current_state, normal_draws, &mut next);
        next
    }
}

/// Multi-step path propagator for [`CrossAssetHestonModel`] over a simulation time grid
/// $0 \le t_0 < t_1 < \dots < t_N$ under the domestic `LGM1F` numeraire $\mathbb{Q}^{N_0}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetHestonPropagator<T: Real = f64> {
    grid: Vec<f64>,
    state_dim: usize,
    gauss_dim: usize,
    initial_state: Vec<T>,
    steps: Vec<CrossAssetHestonStep<T>>,
}

impl<T: Real> CrossAssetHestonPropagator<T> {
    /// Precomputes exact Gaussian IR kernels, pivoted Cholesky factors, and predictor–corrector
    /// Heston transition weights across `grid` ($0 \le t_0 < t_1 < \dots < t_N$).
    pub fn try_new(
        model: &CrossAssetHestonModel<T>,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        grid: &[f64],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            req(
                curves.num_ir_curves() == model.num_currencies(),
                CrossAssetError::ComponentCountMismatch(
                    "curves.num_ir_curves() must equal model.num_currencies()",
                ),
            )?;
            req(
                grid.len() >= 2,
                CrossAssetError::InvalidTimeWindow(
                    "simulation grid requires at least two time points",
                ),
            )?;
            req(
                !grid.iter().any(|&t| !t.is_finite() || t < 0.0)
                    && !grid.windows(2).any(|w| w[1] <= w[0]),
                CrossAssetError::InvalidTimeWindow(
                    "simulation grid times must be finite, non-negative, and strictly increasing",
                ),
            )?;

            let state_dim = model.state_dim();
            let gauss_dim = state_dim + model.num_currencies();
            let knots = model.collect_all_knots();
            let rate = model.max_rate_scale();
            let mut steps = Vec::with_capacity(grid.len() - 1);
            for w in grid.windows(2) {
                steps.push(build_heston_step(model, curves, w[0], w[1], &knots, rate)?);
            }
            let initial_state = model.initial_state();
            for &x in &initial_state {
                cfin(x, "initial state")?;
            }
            Ok(Self {
                grid: grid.to_vec(),
                state_dim,
                gauss_dim,
                initial_state,
                steps,
            })
        })
    }

    #[inline]
    pub fn grid(&self) -> &[f64] {
        &self.grid
    }
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }
    #[inline]
    pub fn gauss_dim(&self) -> usize {
        self.gauss_dim
    }
    #[inline]
    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }
    #[inline]
    pub fn initial_state(&self) -> &[T] {
        &self.initial_state
    }
    #[inline]
    pub fn step(&self, step_idx: usize) -> &CrossAssetHestonStep<T> {
        &self.steps[step_idx]
    }
    #[inline]
    pub fn steps(&self) -> &[CrossAssetHestonStep<T>] {
        &self.steps
    }

    /// Advances a single step `step_idx` in place.
    #[inline]
    pub fn advance_step(
        &self,
        step_idx: usize,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) {
        self.steps[step_idx].advance(current_state, normal_draws, next_state);
    }

    /// Propagates a full path `[X(t_0), X(t_1), ..., X(t_N)]` across `grid`.
    pub fn propagate_path(&self, step_normals: &[Vec<T>]) -> CamResult<Vec<Vec<T>>> {
        TapeScope::rollback_on_err(|| {
            req(
                step_normals.len() == self.steps.len(),
                CrossAssetError::ParameterLengthMismatch(
                    "step_normals.len() must equal num_steps()",
                ),
            )?;
            let mut path = Vec::with_capacity(self.steps.len() + 1);
            path.push(self.initial_state.clone());
            for (k, step) in self.steps.iter().enumerate() {
                let mut next = vec![T::zero(); self.state_dim];
                step.checked_step(&path[k], &step_normals[k], &mut next)?;
                path.push(next);
            }
            Ok(path)
        })
    }

    /// Propagates from `initial_state` to $X(t_N)$ using a flat slice of length `num_steps() * gauss_dim()`.
    pub fn propagate_terminal(&self, flat_normals: &[T]) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let g_dim = self.gauss_dim;
            req(
                flat_normals.len() == self.steps.len() * g_dim,
                CrossAssetError::ParameterLengthMismatch(
                    "flat_normals.len() must equal num_steps() * gauss_dim()",
                ),
            )?;
            let mut curr = self.initial_state.clone();
            let mut next = vec![T::zero(); self.state_dim];
            for (k, step) in self.steps.iter().enumerate() {
                let draws = &flat_normals[(k * g_dim)..((k + 1) * g_dim)];
                step.checked_step(&curr, draws, &mut next)?;
                std::mem::swap(&mut curr, &mut next);
            }
            Ok(curr)
        })
    }
}

/// Integrates a function `f(u)` against trapezoidal weights `(t - u)/dt` and `(u - s)/dt` over `[s, t]`.
fn integrate_trap_pair<T: Real>(
    s: f64,
    t: f64,
    knots: &[f64],
    rate: f64,
    mut f: impl FnMut(IntegrationNode) -> T,
) -> (T, T) {
    let dt = t - s;
    if dt <= 0.0 {
        return (T::zero(), T::zero());
    }
    let (mut w0, mut w1) = (T::zero(), T::zero());
    for_each_piecewise_gl16_node(s, t, knots, rate, |u, weight| {
        let v = f(u);
        w0 += v * (u.until(t) / dt) * weight;
        w1 += v * (u.since(s) / dt) * weight;
    });
    (w0, w1)
}

fn build_heston_step<T: Real>(
    model: &CrossAssetHestonModel<T>,
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    s: f64,
    t: f64,
    knots: &[f64],
    rate: f64,
) -> CamResult<CrossAssetHestonStep<T>> {
    let dt = t - s;
    let inv_sqrt_dt = 1.0 / dt.sqrt();
    let n_ccy = model.num_currencies();
    let state_dim = model.state_dim();
    let gauss_dim = state_dim + n_ccy;

    // The Gaussian rows are [rate state shocks, integrated rate shocks,
    // other state shocks]. Each integrated rate reuses the state's driver.
    let row_factor = |row: usize| if row < n_ccy { row } else { row - n_ccy };
    let gauss_fx_spot = |j| n_ccy + model.fx_spot_state_idx(j);
    let gauss_eq_spot = |k| n_ccy + model.eq_spot_state_idx(k);
    let mut cov = vec![T::zero(); gauss_dim * gauss_dim];
    let rates: Vec<_> = model.ir.iter().map(|ir| ir.interval(s, t)).collect();

    let ir_loadings: Vec<_> = model.ir.iter().map(|ir| ir.bond_loading(t)).collect();
    // All Heston drivers remain standard normals across the step.
    let mut loads = vec![T::from_f64(inv_sqrt_dt); gauss_dim];
    for_each_piecewise_gl16_node(s, t, knots, rate, |node, w_eff| {
        let u = node.time;
        for c in 0..n_ccy {
            let ac = model.ir[c].alpha(u);
            loads[c] = ac;
            loads[n_ccy + c] = ir_loadings[c](node);
        }
        for (j, fx) in model.fx.iter().enumerate() {
            if let CamFxComponent::Bs(bs) = fx {
                loads[gauss_fx_spot(j)] = bs.sigma(u);
            }
        }
        for (k, eq) in model.eq.iter().enumerate() {
            if let CamEqComponent::Bs(bs) = eq {
                loads[gauss_eq_spot(k)] = bs.sigma(u);
            }
        }

        for r1 in 0..gauss_dim {
            let l1 = loads[r1];
            let f1 = row_factor(r1);
            for r2 in r1..gauss_dim {
                let f2 = row_factor(r2);
                let contrib = l1 * loads[r2] * model.corr[f1][f2] * w_eff;
                cov[r1 * gauss_dim + r2] += contrib;
            }
        }
    });
    for r1 in 0..gauss_dim {
        for r2 in (r1 + 1)..gauss_dim {
            cov[r2 * gauss_dim + r1] = cov[r1 * gauss_dim + r2];
        }
    }
    let (gauss_diffusion_sqrt, active_rank) = pivoted_cholesky_psd(&cov, gauss_dim)?;

    let dh_ir: Vec<T> = rates.iter().map(|r| r.dh).collect();
    let covariance = |i: usize, j: usize| cov[i * gauss_dim + j];
    // H_c(t) G_zc - G_Ic is the integral of H_c(u) alpha_c(u) dW_c.
    let rate_cov =
        |c: usize, i: usize| rates[c].h_end * covariance(c, i) - covariance(n_ccy + c, i);
    // Convexity and the foreign measure change share a term H_c(t)
    // Cov(z_c, I_c) of opposite sign. Cancel it before rounding.
    let conv_ir: Vec<_> = rates
        .iter()
        .enumerate()
        .map(|(c, r)| {
            let i = n_ccy + c;
            r.convexity + rate_cov(0, i) + covariance(i, i) * 0.5
        })
        .collect();
    let carries = super::super::currency_carries(curves, n_ccy, s, t)?;
    let make_cir =
        |state: usize, h: crate::HestonParams<T>, scales: &[T], times: &[f64], currency: usize| {
            let rho_dom = model.corr[model.ir_factor_idx(0)][state];
            let domestic = integrate_trap_pair(s, t, knots, rate, |u| {
                (-h.kappa * u.until(t)).exp()
                    * rho_dom
                    * model.ir[0].h(u.time)
                    * model.ir[0].alpha(u.time)
            });
            let quanto = if currency == 0 {
                (T::zero(), T::zero())
            } else {
                let j = currency - 1;
                let rho = model.corr[model.fx_spot_factor_idx(j)][state];
                integrate_trap_pair(s, t, knots, rate, |u| {
                    let vol = match &model.fx[j] {
                        CamFxComponent::Bs(bs) => bs.sigma(u.time),
                        CamFxComponent::Heston(fx) => fx.vol_scale(u.time),
                    };
                    -(-h.kappa * u.until(t)).exp() * rho * vol
                })
            };
            CirStepCoeffs {
                state,
                driver: n_ccy + state,
                theta: h.theta,
                sigma_v: h.sigma_v,
                rho: h.rho,
                eta: super::super::fx_eq_com::piecewise_rms(times, scales, s, t),
                moments: HestonQeMoments::new(h.kappa, T::from_f64(dt)),
                domestic,
                quanto,
            }
        };
    let spot = |driver: usize, cir: Option<CirStepCoeffs<T>>, drift: T, cross: T| {
        let drift = if cir.is_some() {
            drift
        } else {
            drift - covariance(driver, driver) * 0.5
        };
        SpotStep {
            state: row_factor(driver),
            driver,
            cir,
            drift,
            cross,
        }
    };

    let mut fx_kernels = Vec::with_capacity(model.fx.len());
    for (j, component) in model.fx.iter().enumerate() {
        let c = j + 1;
        let x = gauss_fx_spot(j);
        let cir = component.as_heston().map(|h| {
            let state = model.fx_var_state_idx(j).unwrap();
            make_cir(
                state,
                h.heston_params(model.corr[row_factor(x)][state]),
                h.vol_scales(),
                h.knot_times(),
                0,
            )
        });
        let drift = carries[0] - carries[c] + conv_ir[0] - conv_ir[c];
        fx_kernels.push(FxStepKernel {
            spot: spot(x, cir, drift, rate_cov(0, x) + covariance(n_ccy + c, x)),
            foreign_ir_drift: rate_cov(0, c) - rate_cov(c, c),
            foreign_ir_cov: covariance(c, x),
        });
    }

    let mut eq_kernels = Vec::with_capacity(model.eq.len());
    for (k, component) in model.eq.iter().enumerate() {
        let c = component.currency_idx();
        let e = gauss_eq_spot(k);
        let cir = component.as_heston().map(|h| {
            let state = model.eq_var_state_idx(k).unwrap();
            make_cir(
                state,
                h.heston_params(model.corr[row_factor(e)][state]),
                h.vol_scales(),
                h.knot_times(),
                c,
            )
        });
        let (fx_ir_cov, fx_eq_cov) = if c == 0 {
            (T::zero(), T::zero())
        } else {
            let x = gauss_fx_spot(c - 1);
            (covariance(n_ccy + c, x), covariance(x, e))
        };
        let dividends = match component {
            CamEqComponent::Bs(bs) => bs.dividend_curve().log_growth(s, t)?,
            CamEqComponent::Heston(h) => {
                let q = h.dividend_curve().log_growth(s, t)?;
                if let Some(repo) = h.repo_curve() {
                    cpos(component.dividend_discount(s), "equity Q(0, s)")?;
                    cpos(component.dividend_discount(t), "equity Q(0, t)")?;
                    q + repo.log_growth(s, t)?
                } else {
                    q
                }
            }
        };
        let drift = carries[c] - dividends + conv_ir[c];
        eq_kernels.push(EqStepKernel {
            currency: c,
            spot: spot(e, cir, drift, rate_cov(0, e)),
            fx_ir_cov,
            fx_eq_cov,
        });
    }

    Ok(CrossAssetHestonStep {
        t_start: s,
        t_end: t,
        dt,
        state_dim,
        gauss_dim,
        active_rank,
        gauss_covariance: cov,
        gauss_diffusion_sqrt,
        num_currencies: n_ccy,
        dh_ir,
        fx_kernels,
        eq_kernels,
    })
}
