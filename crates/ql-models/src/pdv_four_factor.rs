//! Gazzani & Guyon (`arXiv:2406.02319`) 10-parameter 4-Factor Path-Dependent Volatility
//! (`4FPDV`) joint SPX/VIX pricing and IFT calibration engine, plus Dugo, Giorgio & Pigato
//! (`arXiv:2412.14353`) multivariate rough Ornstein-Uhlenbeck (`mfOU`) cross-covariance and
//! high-frequency Diebold-Yilmaz volatility spillover analytics.

use crate::ModelsError;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, smooth_positive_part};
use ql_math::{PhiloxRng, levenberg_marquardt};

// ============================================================================
// Part 1: Gazzani & Guyon (arXiv:2406.02319) 10-Parameter 4FPDV SPX/VIX Engine
// ============================================================================

/// Ten structural parameters of the Gazzani-Guyon 4-factor path-dependent volatility (`4FPDV`) model.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FourFactorPdvParams<T: Real = f64> {
    /// Baseline volatility intercept `\beta_0 >= 0`.
    pub beta0: T,
    /// Return-trend leverage coefficient `\beta_1` (typically `< 0`).
    pub beta1: T,
    /// Historical activity (realized volatility) coefficient `\beta_2 >= 0`.
    pub beta2: T,
    /// Positive-trend quadratic VIX-skew coefficient `\beta_{1,2} >= 0`.
    pub beta12: T,
    /// Fast return-memory exponential decay rate `\lambda_{1,0} > 0`.
    pub lambda10: T,
    /// Slow return-memory exponential decay rate `\lambda_{1,1} > 0`.
    pub lambda11: T,
    /// Mixing weight `\theta_1` in `[0, 1]` for `R_1 = (1 - \theta_1) R_{1,0} + \theta_1 R_{1,1}`.
    pub theta1: T,
    /// Fast squared-return memory exponential decay rate `\lambda_{2,0} > 0`.
    pub lambda20: T,
    /// Slow squared-return memory exponential decay rate `\lambda_{2,1} > 0`.
    pub lambda21: T,
    /// Mixing weight `\theta_2` in `[0, 1]` for `R_2 = (1 - \theta_2) R_{2,0} + \theta_2 R_{2,1}`.
    pub theta2: T,
}

/// Markovian 4-factor memory state `(R_{1,0}, R_{1,1}, R_{2,0}, R_{2,1})` of `4FPDV`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FourFactorPdvState<T: Real = f64> {
    pub r10: T,
    pub r11: T,
    pub r20: T,
    pub r21: T,
}

/// Smooth `C^\infty` VIX-skew mollifier `h_\delta(x) = 0.5 * x * (x + sqrt(x^2 + \delta^2)) + \delta^2 / 4`
/// smoothing `(x_+)^2` across `x = 0` without second-derivative kinks.
#[inline]
pub fn pdv_vix_skew_mollifier<T: Real>(x: T, delta: f64) -> T {
    let tail = smooth_positive_part(x, delta.abs()).0;
    tail * tail
}

#[inline]
fn smooth_floor<T: Real>(x: T, floor: f64, eps: f64) -> T {
    let f = T::from_f64(floor);
    f + smooth_positive_part(x - f, eps).0
}

#[inline]
fn smooth_cap<T: Real>(x: T, cap: f64, eps: f64) -> T {
    let c = T::from_f64(cap);
    c - smooth_floor(c - x, 0.0, eps)
}

impl<T: Real> FourFactorPdvState<T> {
    /// Combined trend factor `R_1 = (1 - \theta_1) R_{1,0} + \theta_1 R_{1,1}`.
    #[inline]
    pub fn r1(&self, params: &FourFactorPdvParams<T>) -> T {
        (T::one() - params.theta1) * self.r10 + params.theta1 * self.r11
    }

    /// Combined activity factor `R_2 = (1 - \theta_2) R_{2,0} + \theta_2 R_{2,1}`.
    #[inline]
    pub fn r2(&self, params: &FourFactorPdvParams<T>) -> T {
        (T::one() - params.theta2) * self.r20 + params.theta2 * self.r21
    }

    /// Instantaneous `C^\infty` volatility `\sigma(R_1, R_2)` using [`pdv_vix_skew_mollifier`]
    /// and Gazzani-Guyon smooth non-explosion volatility cap.
    #[inline]
    pub fn instantaneous_vol(&self, params: &FourFactorPdvParams<T>, mollifier_delta: f64) -> T {
        let r1 = self.r1(params);
        let r2_pos = smooth_floor(self.r2(params), 0.0, 1e-8);
        let raw = params.beta0
            + params.beta1 * r1
            + params.beta2 * (r2_pos + T::from_f64(1e-12)).sqrt()
            + params.beta12 * pdv_vix_skew_mollifier(r1, mollifier_delta);
        smooth_cap(smooth_floor(raw, 1e-3, 5e-3), 2.5, 0.05)
    }
}

/// Initializes [`FourFactorPdvState`] from chronological excess returns `returns` (oldest to newest)
/// observed at time step `dt` using normalized exact exponential integrating-factor weights.
pub fn init_pdv_state_from_returns<T: Real>(
    params: &FourFactorPdvParams<T>,
    returns: &[T],
    dt: T,
) -> FourFactorPdvState<T> {
    if returns.is_empty() || dt.val() <= 0.0 {
        let base_var = params.beta0 * params.beta0;
        return FourFactorPdvState {
            r10: T::zero(),
            r11: T::zero(),
            r20: base_var,
            r21: base_var,
        };
    }

    let e10 = (-params.lambda10 * dt).exp();
    let e11 = (-params.lambda11 * dt).exp();
    let e20 = (-params.lambda20 * dt).exp();
    let e21 = (-params.lambda21 * dt).exp();

    // The common (1-exp(-lambda dt)) factor cancels between the
    // weighted history and its normalizer, even in the slow-decay limit.
    let mut r10 = T::zero();
    let mut r11 = T::zero();
    let mut r20 = T::zero();
    let mut r21 = T::zero();
    let mut norm10 = T::zero();
    let mut norm11 = T::zero();
    let mut norm20 = T::zero();
    let mut norm21 = T::zero();

    for &ret in returns {
        let rate_1 = ret / dt;
        let rate_2 = rate_1 * ret;
        r10 = e10 * r10 + rate_1;
        r11 = e11 * r11 + rate_1;
        r20 = e20 * r20 + rate_2;
        r21 = e21 * r21 + rate_2;

        norm10 = e10 * norm10 + T::one();
        norm11 = e11 * norm11 + T::one();
        norm20 = e20 * norm20 + T::one();
        norm21 = e21 * norm21 + T::one();
    }

    FourFactorPdvState {
        r10: r10 / norm10,
        r11: r11 / norm11,
        r20: r20 / norm20,
        r21: r21 / norm21,
    }
}

// The return second moments decay at up to twice the return-memory rates.
// Bound each RK4 decay step by 2 using a smooth upper bound on the fastest rate.
fn vix_ode_grid<T: Real>(
    params: &FourFactorPdvParams<T>,
    tau: f64,
) -> Result<(usize, T), ql_math::MathError> {
    const MAX_STEPS: usize = 1024;
    let square = |x: T| x * x;
    let radius2 = square(params.lambda10 * tau * 2.)
        + square(params.lambda11 * tau * 2.)
        + square(params.lambda20 * tau)
        + square(params.lambda21 * tau);
    if !radius2.val().is_finite() || radius2.val() > (2. * MAX_STEPS as f64).powi(2) {
        return Err(ql_math::MathError::MaxIterations);
    }
    let mut steps = 8;
    while steps < MAX_STEPS && radius2.val() >= (2. * steps as f64).powi(2) {
        steps *= 2;
    }
    // Blend adjacent grids with zero first and second derivatives at both ends.
    let step2 = radius2 / (steps * steps) as f64;
    let blend = if steps == MAX_STEPS || step2.val() <= 2.25 {
        T::zero()
    } else {
        let t = (step2 - 2.25) / (4. - 2.25);
        t * t * t * (t * (t * 6. - 15.) + 10.)
    };
    Ok((steps, blend))
}

/// Conditional `VIX_T^2` at zero skew, by RK4 integration of a moment closure.
/// The ODE is linear when `\beta_0 * \beta_2 = \beta_1 * \beta_2 = 0`.
/// It uses the uncapped volatility formula. Strong feedback can produce
/// much larger moments than the capped path simulation.
/// Returns NaN if the decay bound requires a grid finer than 1024 steps.
pub fn pdv_vix_var_analytical_ode_beta12_zero<T: Real>(
    params: &FourFactorPdvParams<T>,
    state: &FourFactorPdvState<T>,
    vix_window: f64,
) -> T {
    let tau = if vix_window > 0. { vix_window } else { 1e-6 };
    let Ok(grid) = ql_ad::TapeScope::rollback_on_err(|| vix_ode_grid(params, tau)) else {
        return T::from_f64(f64::NAN);
    };
    vix_ode_average(params, state, tau, grid)
}

fn vix_ode_average<T: Real>(
    params: &FourFactorPdvParams<T>,
    state: &FourFactorPdvState<T>,
    tau: f64,
    (steps, blend): (usize, T),
) -> T {
    let omt1 = T::one() - params.theta1;
    let omt2 = T::one() - params.theta2;
    let w00 = omt1 * omt1;
    let w01 = omt1 * params.theta1 * 2.0;
    let w11 = params.theta1 * params.theta1;

    let b0 = params.beta0;
    let b1 = params.beta1;
    let b2 = params.beta2;
    let l10 = params.lambda10;
    let l11 = params.lambda11;
    let l20 = params.lambda20;
    let l21 = params.lambda21;

    // State vector: [m10, m11, m20, m21, q00, q01, q11, int_v]
    let rhs = |y: [T; 8]| -> [T; 8] {
        let [m10, m11, m20, m21, q00, q01, q11, _] = y;
        let m1 = omt1 * m10 + params.theta1 * m11;
        let m2 = smooth_floor(omt2 * m20 + params.theta2 * m21, 0.0, 1e-10);
        let q1 = w00 * q00 + w01 * q01 + w11 * q11;
        let sqrt_m2 = (m2 + T::from_f64(1e-12)).sqrt();
        let v = smooth_floor(
            b0 * b0
                + b1 * b1 * q1
                + b2 * b2 * m2
                + b0 * b1 * m1 * 2.0
                + (b0 + b1 * m1) * b2 * sqrt_m2 * 2.0,
            1e-8,
            1e-8,
        );
        [
            -l10 * m10,
            -l11 * m11,
            l20 * (v - m20),
            l21 * (v - m21),
            -l10 * 2.0 * q00 + l10 * l10 * v,
            -(l10 + l11) * q01 + l10 * l11 * v,
            -l11 * 2.0 * q11 + l11 * l11 * v,
            v,
        ]
    };

    let initial = [
        state.r10,
        state.r11,
        state.r20,
        state.r21,
        state.r10 * state.r10,
        state.r10 * state.r11,
        state.r11 * state.r11,
        T::zero(),
    ];

    let integrate = |n: usize| {
        let h = T::from_f64(tau / n as f64);
        let mut y = initial;
        for _ in 0..n {
            let k1 = rhs(y);
            let k2 = rhs(std::array::from_fn(|i| y[i] + k1[i] * h * 0.5));
            let k3 = rhs(std::array::from_fn(|i| y[i] + k2[i] * h * 0.5));
            let k4 = rhs(std::array::from_fn(|i| y[i] + k3[i] * h));
            y = std::array::from_fn(|i| {
                y[i] + (k1[i] + k2[i] * 2.0 + k3[i] * 2.0 + k4[i]) * h / 6.0
            });
        }
        y[7] / tau
    };
    let mut v = integrate(steps);
    if blend.val() > 0. {
        v += blend * (integrate(steps * 2) - v);
    }
    smooth_floor(v, 1e-8, 1e-8)
}

/// Simulation and L2 projection configuration for [`price_pdv_spx_vix_joint`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PdvPricingConfig {
    /// Number of integrating-factor steps on `[0, T]` (default: `24`).
    pub n_steps: usize,
    /// Number of auxiliary continuation steps on `[T, T + vix_window]` for non-nested L2 projection (default: `6`).
    pub vix_steps: usize,
    /// Number of Monte Carlo paths (default: `1024`).
    pub n_paths: usize,
    /// CBOE VIX forward variance window in years (default: `30.0 / 365.0`).
    pub vix_window: f64,
    /// Smoothing parameter `\delta > 0` in [`pdv_vix_skew_mollifier`] (default: `0.01`).
    pub mollifier_delta: f64,
    /// Smooth payoff mollifier `\varepsilon >= 0` for `C^\infty` AD Hessians (default: `1e-4`).
    pub payoff_eps: f64,
    /// Nonnegative ridge regularization for polynomial L2 projection (default: `1e-4`).
    pub l2_ridge: f64,
    /// Apply multiplicative empirical martingale control on terminal `S_T` (default: `true`).
    pub martingale_control: bool,
    /// Deterministic Philox RNG seed.
    pub seed: u64,
}

impl Default for PdvPricingConfig {
    fn default() -> Self {
        Self {
            n_steps: 24,
            vix_steps: 6,
            n_paths: 1024,
            vix_window: 30.0 / 365.0,
            mollifier_delta: 0.01,
            payoff_eps: 1e-4,
            l2_ridge: 1e-4,
            martingale_control: true,
            seed: 0x3446_5044_565F_3234,
        }
    }
}

/// Joint SPX and VIX valuation report returned by [`price_pdv_spx_vix_joint`].
#[derive(Clone, Debug, PartialEq)]
pub struct PdvJointSpxVixReport<T: Real = f64> {
    /// Analytical risk-neutral SPX forward `F = S_0 * exp((r - q) * T)`.
    pub spx_forward: T,
    /// Unadjusted Monte Carlo mean of terminal `S_T` (before multiplicative martingale control).
    pub spx_raw_spot_mean: T,
    /// Controlled Monte Carlo mean of terminal `S_T`.
    pub spx_controlled_spot_mean: T,
    /// Discounted SPX European option prices matching `spx_options`.
    pub spx_prices: Vec<T>,
    /// Fair VIX future `E^Q[VIX_T]` (in decimal volatility units).
    pub vix_future: T,
    /// Fair forward variance swap strike `sqrt(E^Q[VIX_T^2])` (satisfies `vix_future <= vix_variance_swap_strike`).
    pub vix_variance_swap_strike: T,
    /// Discounted VIX European option prices matching `vix_options`.
    pub vix_prices: Vec<T>,
    /// Initial instantaneous volatility `\sigma_0`.
    pub instantaneous_vol_t0: T,
}

#[derive(Copy, Clone)]
struct IntegratingFactorStep<T: Real> {
    e10: T,
    e11: T,
    e20: T,
    e21: T,
    om_e20: T,
    om_e21: T,
    // Lower-triangular Cholesky of (dW, \int \lambda_{1,0} e^{-\lambda_{1,0}(dt-s)} dW_s, \int \lambda_{1,1} e^{-\lambda_{1,1}(dt-s)} dW_s)
    l00: T,
    l10: T,
    l11: T,
    l20: T,
    l21: T,
    l22: T,
}

// Cholesky coefficients of (exp(-x s), exp(-y s)) after projection
// onto the constant loading, for s uniform on [0,1].
fn centered_decay_loadings<T: Real>(x: T, y: T) -> (T, T, T) {
    use ql_math::ou_moments::{
        b_difference_moments, decay_moment2, decay_ratio, exponential_b, integrated_decay_square,
    };
    let gap = y - x;
    let low = x.val().min(y.val());
    if low > 40. {
        // Endpoint exponentials are below machine precision. The
        // determinant factors exactly by the squared rate difference.
        let ux = T::one() - T::from_f64(2.) / x;
        let l11 = (ux / x * 0.5).sqrt();
        let l21 = (T::one() / (x + y) - T::one() / x / y) / l11;
        let l22 = gap.abs() / (x + y) * ((ux - T::from_f64(2.) / y) / ux / y * 0.5).sqrt();
        return (l11, l21, l22);
    }
    if x.val().max(y.val()) <= 0.5 || gap.val().abs() <= 0.1 * (1. + low) {
        // B_x=(1-exp(-xs))/x and D=(B_x-B_y)/(y-x) remain independent
        // as the rates meet, even when both rates approach zero.
        let [m, n, a, c, d] = b_difference_moments(x, y, 1., |s| (0., s));
        let root = (a - m * m).sqrt();
        let proj = (c - m * n) / root;
        let rem = (d - n * n - proj * proj).max_val(T::zero()).sqrt();
        return (x * root, y * (root - gap * proj), y * gap.abs() * rem);
    }
    let variance = |k: T| {
        if k.val() < 0.5 {
            let z = decay_moment2(k);
            (k, integrated_decay_square(k) - z * z)
        } else {
            let z = decay_ratio(k);
            (T::one(), decay_ratio(k * 2.) - z * z)
        }
    };
    let (a, v1) = variance(x);
    let (b, v2) = variance(y);
    let c = if x.val() < 0.5 {
        decay_moment2(x) * decay_ratio(y) - exponential_b(y, x, 1.)
    } else if y.val() < 0.5 {
        decay_moment2(y) * decay_ratio(x) - exponential_b(x, y, 1.)
    } else {
        decay_ratio(x + y) - decay_ratio(x) * decay_ratio(y)
    };
    let l11 = v1.sqrt();
    let l21 = c / l11;
    (
        a * l11,
        b * l21,
        b * (v2 - l21 * l21).max_val(T::zero()).sqrt(),
    )
}

impl<T: Real> IntegratingFactorStep<T> {
    fn new(p: &FourFactorPdvParams<T>, dt: T) -> Self {
        let e10 = (-p.lambda10 * dt).exp();
        let e11 = (-p.lambda11 * dt).exp();
        let e20 = (-p.lambda20 * dt).exp();
        let e21 = (-p.lambda21 * dt).exp();

        let l00 = dt.sqrt();
        let (x, y) = (p.lambda10 * dt, p.lambda11 * dt);
        let (a, b) = (p.lambda10 * l00, p.lambda11 * l00);
        let (u, v, w) = centered_decay_loadings(x, y);
        let l10 = a * ql_math::ou_moments::decay_ratio(x);
        let l20 = b * ql_math::ou_moments::decay_ratio(y);
        Self {
            e10,
            e11,
            e20,
            e21,
            om_e20: -(-p.lambda20 * dt).exp_m1(),
            om_e21: -(-p.lambda21 * dt).exp_m1(),
            l00,
            l10,
            l11: a * u,
            l20,
            l21: b * v,
            l22: b * w,
        }
    }

    #[inline]
    fn advance_state(
        &self,
        state: FourFactorPdvState<T>,
        sig: T,
        z: [f64; 3],
    ) -> (FourFactorPdvState<T>, T) {
        let dw = self.l00 * z[0];
        let i10 = self.l10 * z[0] + self.l11 * z[1];
        let i11 = self.l20 * z[0] + self.l21 * z[1] + self.l22 * z[2];
        let sig2 = sig * sig;
        let next = FourFactorPdvState {
            r10: self.e10 * state.r10 + sig * i10,
            r11: self.e11 * state.r11 + sig * i11,
            r20: self.e20 * state.r20 + self.om_e20 * sig2,
            r21: self.e21 * state.r21 + self.om_e21 * sig2,
        };
        (next, dw)
    }
}

const L2_BASIS_DIM: usize = 7;

#[inline]
fn pdv_l2_basis<T: Real>(
    params: &FourFactorPdvParams<T>,
    st: &FourFactorPdvState<T>,
    delta: f64,
) -> [T; L2_BASIS_DIM] {
    let r1 = st.r1(params);
    let r2 = smooth_floor(st.r2(params), 0.0, 1e-8);
    let sqrt_r2 = (r2 + T::from_f64(1e-12)).sqrt();
    let h_r1 = pdv_vix_skew_mollifier(r1, delta);
    [T::one(), st.r10, st.r11, r2, sqrt_r2, r1 * r1, h_r1]
}

/// Branch-free Cholesky solver for SPD regularized normal equations `(X^T X + \lambda I) c = X^T y`.
fn solve_spd_cholesky<T: Real>(
    a: [[T; L2_BASIS_DIM]; L2_BASIS_DIM],
    b: [T; L2_BASIS_DIM],
) -> [T; L2_BASIS_DIM] {
    let mut l = [[T::zero(); L2_BASIS_DIM]; L2_BASIS_DIM];
    for i in 0..L2_BASIS_DIM {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][i] = smooth_floor(sum, 1e-12, 1e-14).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut y = [T::zero(); L2_BASIS_DIM];
    for i in 0..L2_BASIS_DIM {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [T::zero(); L2_BASIS_DIM];
    for i in (0..L2_BASIS_DIM).rev() {
        let mut s = y[i];
        for k in (i + 1)..L2_BASIS_DIM {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

#[inline]
fn smooth_option_payoff<T: Real>(gap: T, is_call: bool, eps: f64) -> T {
    let diff = if is_call { gap } else { -gap };
    if eps <= 0.0 {
        diff.max_val(T::zero())
    } else {
        smooth_positive_part(diff, eps).0
    }
}

// Polynomial projections can undershoot zero. Below the ODE's variance floor,
// use a positive continuation matching value, slope and curvature at the join.
fn positive_projection<T: Real>(variance: T) -> T {
    let floor = T::from_f64(1e-8);
    if variance >= floor {
        return variance;
    }
    let gap = (floor - variance) / floor;
    floor / (T::one() + gap * (T::one() + gap))
}

/// Checked joint SPX and VIX valuation in the 10-parameter `4FPDV` model (`arXiv:2406.02319`).
#[allow(clippy::too_many_arguments)]
pub fn try_price_pdv_spx_vix_joint<T: Real>(
    params: &FourFactorPdvParams<T>,
    initial_state: &FourFactorPdvState<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    spx_options: &[(T, bool)],
    vix_options: &[(T, bool)],
    config: &PdvPricingConfig,
) -> Result<PdvJointSpxVixReport<T>, ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            params.beta0,
            params.beta1,
            params.beta2,
            params.beta12,
            params.lambda10,
            params.lambda11,
            params.theta1,
            params.lambda20,
            params.lambda21,
            params.theta2,
            initial_state.r10,
            initial_state.r11,
            initial_state.r20,
            initial_state.r21,
            spot,
            rate,
            div,
            expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spx_options
                .iter()
                .chain(vix_options.iter())
                .any(|(k, _)| !k.all_lanes_finite())
            || spot.val() <= 0.0
            || expiry.val() <= 0.0
            || params.lambda10.val() <= 0.0
            || params.lambda11.val() <= 0.0
            || params.lambda20.val() <= 0.0
            || params.lambda21.val() <= 0.0
            || config.n_steps == 0
            || config.vix_steps == 0
            || config.n_paths < 4
            || !config.vix_window.is_finite()
            || config.vix_window <= 0.0
            || !config.mollifier_delta.is_finite()
            || config.mollifier_delta <= 0.0
            || !config.payoff_eps.is_finite()
            || config.payoff_eps < 0.
            || !config.l2_ridge.is_finite()
            || config.l2_ridge < 0.
        {
            return Err(ModelsError::InvalidInput(
                "valid 4FPDV parameters, positive spot/expiry/lambdas/mollifier_delta, finite nonnegative payoff_eps/l2_ridge and n_paths >= 4 required",
            ));
        }

        let tau = config.vix_window;
        let grid = vix_ode_grid(params, tau)?;
        let n_paths = config.n_paths;
        let dt_main = expiry / config.n_steps as f64;
        let dt_vix = T::from_f64(config.vix_window / config.vix_steps as f64);
        let step_main = IntegratingFactorStep::new(params, dt_main);

        let mut params_zero_b12 = *params;
        params_zero_b12.beta12 = T::zero();
        let step_vix = IntegratingFactorStep::new(&params_zero_b12, dt_vix);

        let rng = PhiloxRng::new(config.seed);
        let b12_all_zero = crate::cos::passive_zero(params.beta12);
        let continuation = if b12_all_zero { 0 } else { config.vix_steps };
        if config
            .n_steps
            .checked_add(continuation)
            .is_none_or(|steps| u32::try_from(steps - 1).is_err())
            || std::alloc::Layout::array::<[T; L2_BASIS_DIM]>(n_paths).is_err()
        {
            return Err(ModelsError::InvalidInput(
                "4FPDV simulation exceeds the Philox counter or addressable storage",
            ));
        }
        let mut returns = Vec::with_capacity(n_paths);
        let mut states_t = Vec::with_capacity(n_paths);
        let mut vix2_ode_vec = Vec::with_capacity(n_paths);
        let mut delta_vix2_realized = Vec::with_capacity(n_paths);

        for p_idx in 0..n_paths {
            let anti = if p_idx % 2 == 1 { -1.0 } else { 1.0 };
            let pair_id = (p_idx / 2) as u64;
            let mut log_s = T::zero();
            let mut st = *initial_state;

            for step_idx in 0..config.n_steps {
                let draws = rng.normal4(pair_id, step_idx as u32);
                let z = [draws[0] * anti, draws[1] * anti, draws[2] * anti];
                let sig = st.instantaneous_vol(params, config.mollifier_delta);
                let (st_next, dw) = step_main.advance_state(st, sig, z);
                log_s += sig * dw - sig * sig * (dt_main * 0.5);
                st = st_next;
            }

            returns.push(log_s);
            let v_ode = vix_ode_average(&params_zero_b12, &st, tau, grid);
            vix2_ode_vec.push(v_ode);

            if b12_all_zero {
                delta_vix2_realized.push(T::zero());
            } else {
                let mut st_full = st;
                let mut st_base = st;
                let mut acc_diff = T::zero();
                for v_step in 0..config.vix_steps {
                    let draws = rng.normal4(pair_id, (config.n_steps + v_step) as u32);
                    let z = [draws[0] * anti, draws[1] * anti, draws[2] * anti];
                    let sig_full = st_full.instantaneous_vol(params, config.mollifier_delta);
                    let sig_base =
                        st_base.instantaneous_vol(&params_zero_b12, config.mollifier_delta);
                    acc_diff += sig_full * sig_full - sig_base * sig_base;
                    st_full = step_vix.advance_state(st_full, sig_full, z).0;
                    st_base = step_vix.advance_state(st_base, sig_base, z).0;
                }
                delta_vix2_realized.push(acc_diff / config.vix_steps as f64);
            }
            states_t.push(st);
        }

        // Non-nested polynomial L2 Markovian projection of (Y_full - Y_base) onto basis(R_T),
        // added to the analytical beta12=0 ODE closure V_ode(R_T).
        let vix2_projected: Vec<T> = if b12_all_zero {
            vix2_ode_vec
        } else {
            let mut xtx = [[T::zero(); L2_BASIS_DIM]; L2_BASIS_DIM];
            let mut xty = [T::zero(); L2_BASIS_DIM];
            let mut basis_rows = Vec::with_capacity(n_paths);
            let inv_n = 1.0 / n_paths as f64;
            for m in 0..n_paths {
                let phi = pdv_l2_basis(params, &states_t[m], config.mollifier_delta);
                let y_m = delta_vix2_realized[m];
                for i in 0..L2_BASIS_DIM {
                    xty[i] += phi[i] * y_m * inv_n;
                    for j in i..L2_BASIS_DIM {
                        xtx[i][j] += phi[i] * phi[j] * inv_n;
                    }
                }
                basis_rows.push(phi);
            }
            for i in 0..L2_BASIS_DIM {
                for j in (i + 1)..L2_BASIS_DIM {
                    xtx[j][i] = xtx[i][j];
                }
                if i > 0 {
                    xtx[i][i] += T::from_f64(config.l2_ridge);
                } else {
                    xtx[i][i] += T::from_f64(1e-12);
                }
            }
            let coeffs = solve_spd_cholesky(xtx, xty);
            (0..n_paths)
                .map(|m| {
                    let mut delta_hat = T::zero();
                    for i in 0..L2_BASIS_DIM {
                        delta_hat += coeffs[i] * basis_rows[m][i];
                    }
                    positive_projection(vix2_ode_vec[m] + delta_hat)
                })
                .collect()
        };

        let growth = (rate - div) * expiry;
        let spx_forward = spot * growth.exp();
        let df_r = (-rate * expiry).exp();
        let (raw, near) = crate::rough::center_returns(&mut returns, config.martingale_control);
        let spx_raw_spot_mean = spx_forward * raw;
        // A large strike must not change another strike's cash unit.
        // Hoist the deterministic offsets out of the path loop.
        let payoffs: Vec<_> = spx_options
            .iter()
            .map(|&(strike, call)| {
                let unit =
                    crate::rough::payoff_unit(spx_forward.val().max(strike.val().abs()), n_paths);
                let offset = if near {
                    ql_math::scaled_math::forward_gap(spot, strike, growth, spx_forward)
                } else {
                    -strike
                };
                (unit, spx_forward / unit, offset / unit, call)
            })
            .collect();
        let mut spx_prices = vec![T::zero(); spx_options.len()];
        let mut controlled = T::zero();
        for &x in &returns {
            controlled += x;
            for (p, &(unit, f, b, call)) in spx_prices.iter_mut().zip(&payoffs) {
                *p += smooth_option_payoff(b + f * x, call, config.payoff_eps / unit);
            }
        }
        let mean = controlled / n_paths as f64;
        let spx_controlled_spot_mean = spx_forward * (if near { mean + T::one() } else { mean });
        for (p, (unit, ..)) in spx_prices.iter_mut().zip(payoffs) {
            *p = *p / n_paths as f64 * df_r * unit;
        }
        let mut vix_fut_sum = T::zero();
        let mut vix_var_sum = T::zero();
        let mut vix_prices = vec![T::zero(); vix_options.len()];
        for &v2 in &vix2_projected {
            let vix_t = v2.sqrt();
            vix_fut_sum += vix_t;
            vix_var_sum += v2;
            for (j, &(strike, is_call)) in vix_options.iter().enumerate() {
                vix_prices[j] += smooth_option_payoff(vix_t - strike, is_call, config.payoff_eps);
            }
        }
        for p in &mut vix_prices {
            *p = *p * df_r / n_paths as f64;
        }

        let vix_future = vix_fut_sum / n_paths as f64;
        let vix_variance_swap_strike = (vix_var_sum / n_paths as f64).sqrt();
        let instantaneous_vol_t0 = initial_state.instantaneous_vol(params, config.mollifier_delta);
        if ![
            spx_forward,
            spx_raw_spot_mean,
            spx_controlled_spot_mean,
            vix_future,
            vix_variance_swap_strike,
            instantaneous_vol_t0,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || !spx_prices.iter().all(Real::all_lanes_finite)
            || !vix_prices.iter().all(Real::all_lanes_finite)
        {
            return Err(ModelsError::SolverFailed(
                ql_math::MathError::NonFiniteEvaluation,
            ));
        }

        Ok(PdvJointSpxVixReport {
            spx_forward,
            spx_raw_spot_mean,
            spx_controlled_spot_mean,
            spx_prices,
            vix_future,
            vix_variance_swap_strike,
            vix_prices,
            instantaneous_vol_t0,
        })
    })
}

/// Joint SPX and VIX valuation in the 10-parameter `4FPDV` model (`arXiv:2406.02319`).
#[allow(clippy::too_many_arguments)]
pub fn price_pdv_spx_vix_joint<T: Real>(
    params: &FourFactorPdvParams<T>,
    initial_state: &FourFactorPdvState<T>,
    spot: T,
    rate: T,
    div: T,
    expiry: T,
    spx_options: &[(T, bool)],
    vix_options: &[(T, bool)],
    config: &PdvPricingConfig,
) -> PdvJointSpxVixReport<T> {
    try_price_pdv_spx_vix_joint(
        params,
        initial_state,
        spot,
        rate,
        div,
        expiry,
        spx_options,
        vix_options,
        config,
    )
    .expect("invalid 4FPDV pricing inputs; use try_price_pdv_spx_vix_joint")
}

// ============================================================================
// Joint SPX + VIX Calibration with Levenberg-Marquardt & IftSystemSensitivity
// ============================================================================

/// Instrument kind in [`PdvJointMarketQuote`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PdvJointQuoteKind {
    SpxOption { strike: f64, is_call: bool },
    VixFuture,
    VixOption { strike: f64, is_call: bool },
}

/// Market quote for joint SPX/VIX `4FPDV` calibration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PdvJointMarketQuote {
    pub kind: PdvJointQuoteKind,
    pub expiry: f64,
    pub market_price: f64,
    pub weight: f64,
}

/// Configuration for [`calibrate_pdv_spx_vix_ift`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PdvCalibrationConfig {
    pub pricing: PdvPricingConfig,
    /// Mask selecting which of the 10 `FourFactorPdvParams` coordinates are calibrated
    /// (`[beta0, beta1, beta2, beta12, lambda10, lambda11, theta1, lambda20, lambda21, theta2]`).
    pub active_params: [bool; 10],
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for PdvCalibrationConfig {
    fn default() -> Self {
        Self {
            pricing: PdvPricingConfig::default(),
            active_params: [true; 10],
            tol: 1e-10,
            max_iter: 80,
        }
    }
}

/// Calibrated `4FPDV` model and Implicit Function Theorem sensitivity operator.
#[derive(Clone, Debug)]
pub struct CalibratedFourFactorPdvModel {
    pub params: FourFactorPdvParams<f64>,
    pub active_indices: Vec<usize>,
    pub rmse: f64,
    /// IFT sensitivity mapping market quote perturbations `dq` (`quotes.len()`)
    /// to active calibrated parameter perturbations `d\theta^*` (`active_indices.len()`).
    pub sensitivity: IftSystemSensitivity,
}

fn params_to_array<T: Real>(p: &FourFactorPdvParams<T>) -> [T; 10] {
    [
        p.beta0, p.beta1, p.beta2, p.beta12, p.lambda10, p.lambda11, p.theta1, p.lambda20,
        p.lambda21, p.theta2,
    ]
}

fn array_to_params<T: Real>(a: [T; 10]) -> FourFactorPdvParams<T> {
    FourFactorPdvParams {
        beta0: a[0],
        beta1: a[1],
        beta2: a[2],
        beta12: a[3],
        lambda10: a[4],
        lambda11: a[5],
        theta1: a[6],
        lambda20: a[7],
        lambda21: a[8],
        theta2: a[9],
    }
}

// Only optimizer coordinates need the smooth bounds. Applying them to
// fixed inputs changes the model on every warm-started calibration.
fn fit_coordinate<T: Real>(index: usize, x: T) -> T {
    match index {
        0 => smooth_floor(x, 1e-4, 1e-5),
        2 | 3 => smooth_floor(x, 0., 1e-5),
        4 | 7 => smooth_floor(x, 0.1, 1e-4),
        5 | 8 => smooth_floor(x, 0.05, 1e-4),
        6 | 9 => {
            let lo = smooth_floor(x, 1e-3, 1e-4);
            let upper = T::from_f64(0.999);
            upper - smooth_floor(upper - lo, 0.0, 1e-4)
        }
        _ => x,
    }
}

fn evaluate_pdv_quote_vector<T: Real>(
    params: &FourFactorPdvParams<T>,
    initial_state_0: &FourFactorPdvState<f64>,
    spot: f64,
    rate: f64,
    div: f64,
    quotes: &[PdvJointMarketQuote],
    pricing: &PdvPricingConfig,
) -> Result<Vec<T>, ModelsError> {
    let st = FourFactorPdvState {
        r10: T::from_f64(initial_state_0.r10),
        r11: T::from_f64(initial_state_0.r11),
        r20: T::from_f64(initial_state_0.r20),
        r21: T::from_f64(initial_state_0.r21),
    };
    let spot_t = T::from_f64(spot);
    let rate_t = T::from_f64(rate);
    let div_t = T::from_f64(div);

    // Group quotes by unique expiry so every quote at maturity T shares a single MC simulation.
    let mut expiry_groups: Vec<(f64, Vec<usize>)> = Vec::new();
    for (idx, q) in quotes.iter().enumerate() {
        if let Some((_, indices)) = expiry_groups
            .iter_mut()
            .find(|(e, _)| (*e - q.expiry).abs() <= 1e-12)
        {
            indices.push(idx);
        } else {
            expiry_groups.push((q.expiry, vec![idx]));
        }
    }

    let mut out = vec![T::zero(); quotes.len()];
    for (exp_val, indices) in expiry_groups {
        let mut spx_opts = Vec::new();
        let mut spx_map = Vec::new();
        let mut vix_opts = Vec::new();
        let mut vix_map = Vec::new();
        let mut vix_fut_indices = Vec::new();

        for &q_idx in &indices {
            match quotes[q_idx].kind {
                PdvJointQuoteKind::SpxOption { strike, is_call } => {
                    spx_opts.push((T::from_f64(strike), is_call));
                    spx_map.push(q_idx);
                }
                PdvJointQuoteKind::VixFuture => {
                    vix_fut_indices.push(q_idx);
                }
                PdvJointQuoteKind::VixOption { strike, is_call } => {
                    vix_opts.push((T::from_f64(strike), is_call));
                    vix_map.push(q_idx);
                }
            }
        }

        let report = try_price_pdv_spx_vix_joint(
            params,
            &st,
            spot_t,
            rate_t,
            div_t,
            T::from_f64(exp_val),
            &spx_opts,
            &vix_opts,
            pricing,
        )?;
        for (local_i, &q_idx) in spx_map.iter().enumerate() {
            out[q_idx] = report.spx_prices[local_i];
        }
        for &q_idx in &vix_fut_indices {
            out[q_idx] = report.vix_future;
        }
        for (local_i, &q_idx) in vix_map.iter().enumerate() {
            out[q_idx] = report.vix_prices[local_i];
        }
    }
    Ok(out)
}

/// Calibrates the 10-parameter `4FPDV` model jointly to SPX options, VIX futures, and VIX options
/// via `levenberg_marquardt` and computes exact second-order Implicit Function Theorem sensitivities
/// [`IftSystemSensitivity`] (`d\theta^* / dq`). Inactive parameters retain their exact input
/// values. A singular or indefinite optimum cannot support the requested quote sensitivities.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_pdv_spx_vix_ift(
    spot: f64,
    rate: f64,
    div: f64,
    initial_params: FourFactorPdvParams<f64>,
    initial_state: FourFactorPdvState<f64>,
    quotes: &[PdvJointMarketQuote],
    config: &PdvCalibrationConfig,
) -> Result<CalibratedFourFactorPdvModel, ModelsError> {
    let base_arr = params_to_array(&initial_params);
    let active_indices: Vec<usize> = (0..10).filter(|&i| config.active_params[i]).collect();
    let n_active = active_indices.len();
    if n_active == 0 {
        return Err(ModelsError::InvalidInput(
            "at least one active 4FPDV parameter required for calibration",
        ));
    }
    if quotes.len() < n_active {
        return Err(ModelsError::InvalidInput(
            "number of market quotes must be at least the number of active calibrated parameters",
        ));
    }
    if ![spot, rate, div].iter().all(|x| x.is_finite())
        || spot <= 0.0
        || base_arr.iter().any(|x| !x.is_finite())
        || quotes.iter().any(|q| {
            !q.expiry.is_finite()
                || q.expiry <= 0.0
                || !q.market_price.is_finite()
                || q.market_price < 0.
                || !q.weight.is_finite()
                || q.weight <= 0.0
        })
    {
        return Err(ModelsError::InvalidInput(
            "finite positive spot, expiries, weights and nonnegative market prices required",
        ));
    }

    let x0 = DVector::from_iterator(n_active, active_indices.iter().map(|&idx| base_arr[idx]));

    // The shared LM callback cannot return a typed error. Retain the
    // pricing failure when the solver stops at a non-finite residual.
    let pricing_error = std::cell::Cell::new(None);
    let lm_fn = |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) {
        let mut full = base_arr.map(Dual::<10>::from_value);
        for (slot, &param_idx) in active_indices.iter().enumerate() {
            full[param_idx] = fit_coordinate(param_idx, Dual::<10>::variable(x[slot], slot));
        }
        let model = array_to_params(full);
        let preds = match evaluate_pdv_quote_vector(
            &model,
            &initial_state,
            spot,
            rate,
            div,
            quotes,
            &config.pricing,
        ) {
            Ok(values) => values,
            Err(error) => {
                pricing_error.set(Some(error));
                return (
                    DVector::from_element(quotes.len(), f64::NAN),
                    DMatrix::zeros(quotes.len(), n_active),
                );
            }
        };
        let mut r = DVector::zeros(quotes.len());
        let mut j = DMatrix::zeros(quotes.len(), n_active);
        for (i, q) in quotes.iter().enumerate() {
            r[i] = q.weight * (preds[i].val - q.market_price);
            for slot in 0..n_active {
                j[(i, slot)] = q.weight * preds[i].d[slot];
            }
        }
        (r, j)
    };

    let sol = levenberg_marquardt(x0, lm_fn, config.tol, config.max_iter)
        .map_err(|e| pricing_error.take().unwrap_or_else(|| e.into()))?;

    let mut sol_arr = base_arr;
    for (slot, &param_idx) in active_indices.iter().enumerate() {
        sol_arr[param_idx] = fit_coordinate(param_idx, sol[slot]);
    }
    let calibrated_params = array_to_params(sol_arr);

    // Seed Dual2<10> directly on the interior `calibrated_params` coordinates so H_opt
    // and J_q = d(\nabla_\theta L) / dq differentiate with respect to `params` directly.
    let mut direct_d2 = sol_arr.map(Dual2::<10>::from_value);
    for (slot, &param_idx) in active_indices.iter().enumerate() {
        direct_d2[param_idx] = Dual2::<10>::variable(sol_arr[param_idx], slot);
    }
    let model_d2 = array_to_params(direct_d2);
    let preds_d2 = evaluate_pdv_quote_vector(
        &model_d2,
        &initial_state,
        spot,
        rate,
        div,
        quotes,
        &config.pricing,
    )?;

    let mut unweighted_sq_err = 0.0_f64;
    let mut h_opt = DMatrix::<f64>::zeros(n_active, n_active);
    let mut j_q = DMatrix::<f64>::zeros(n_active, quotes.len());

    for (q_idx, q) in quotes.iter().enumerate() {
        let p2 = preds_d2[q_idx];
        let diff = p2.val - q.market_price;
        unweighted_sq_err += diff * diff;
        let w2 = q.weight * q.weight;
        for a in 0..n_active {
            j_q[(a, q_idx)] = -w2 * p2.d1[a];
            for b in a..n_active {
                let entry = w2 * (p2.d1[a] * p2.d1[b] + diff * p2.d2[a][b]);
                h_opt[(a, b)] += entry;
                if b != a {
                    h_opt[(b, a)] += entry;
                }
            }
        }
    }

    let rmse = (unweighted_sq_err / quotes.len() as f64).sqrt();
    if !rmse.is_finite() || j_q.iter().any(|x| !x.is_finite()) {
        return Err(ql_math::MathError::NonFiniteEvaluation.into());
    }
    crate::calibration::check_fit_hessian(&h_opt)?;
    let sensitivity = IftSystemSensitivity::new(h_opt, j_q);

    Ok(CalibratedFourFactorPdvModel {
        params: calibrated_params,
        active_indices,
        rmse,
        sensitivity,
    })
}

// ============================================================================
// Part 2: Dugo, Giorgio & Pigato (arXiv:2412.14353) Multivariate Rough OU (mfOU)
// ============================================================================

/// Parameters of the `d`-dimensional multivariate fractional Ornstein-Uhlenbeck (`mfOU`)
/// log-volatility process (`arXiv:2412.14353`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultivariateRoughOuParams<T: Real = f64> {
    /// Component Hurst exponents `H_i` in `(0, 1)` (rough regime: `H_i < 0.5`).
    pub hurst: Vec<T>,
    /// Mean-reversion speeds `\alpha_i > 0`.
    pub mean_reversion: Vec<T>,
    /// Vol-of-vol scales `\nu_i > 0`.
    pub vol_of_vol: Vec<T>,
    /// Long-run log-volatility means `\mu_i`.
    pub long_run_mean: Vec<T>,
    /// Symmetric contemporaneous `mfBm` correlation matrix `\rho_{i,j} = \rho_{j,i}`, `\rho_{i,i} = 1`.
    pub rho: Vec<Vec<T>>,
    /// Antisymmetric time-reversibility / lead-lag matrix `\eta_{i,j} = -\eta_{j,i}`, `\eta_{i,i} = 0`.
    pub eta: Vec<Vec<T>>,
}

/// Stationary cross-covariance and high-frequency Diebold-Yilmaz spillover analytics for `mfOU`.
#[derive(Clone, Debug, PartialEq)]
pub struct MfOuAnalytics<T: Real = f64> {
    /// Evaluated lag grid `\tau`.
    pub lags: Vec<f64>,
    /// Stationary cross-covariances `cross_covariances[lag_idx][i][j] = \gamma_{i,j}(\tau) = Cov(Y_{i, t+\tau}, Y_{j, t})`.
    pub cross_covariances: Vec<Vec<Vec<T>>>,
    /// Stationary zero-lag covariance matrix `\gamma_{i,j}(0)`.
    pub stationary_covariance: Vec<Vec<T>>,
    /// Normalized high-frequency Diebold-Yilmaz directional spillover matrix `\widetilde{\psi}_{i,j}` (`\sum_j \widetilde{\psi}_{i,j} = 1`).
    pub directional_spillover: Vec<Vec<T>>,
    /// Net pairwise directional spillover matrix `\widetilde{\psi}_{i,j} - \widetilde{\psi}_{j,i}`.
    pub net_pairwise_spillover: Vec<Vec<T>>,
    /// Total Diebold-Yilmaz off-diagonal spillover index `(1 / d) \sum_{i != j} \widetilde{\psi}_{i,j}`.
    pub total_spillover_index: T,
}

impl<T: Real> MfOuAnalytics<T> {
    /// Convenience accessor for `\gamma_{i,j}(\tau_{lag_idx})`.
    pub fn gamma(&self, lag_idx: usize, i: usize, j: usize) -> T {
        self.cross_covariances[lag_idx][i][j]
    }
}

// x exp(-x) sum_{m>=0} x^m / [m! (m+beta)(m+1)].
// Removing the constant from the integrand before integrating keeps
// the algebraic covariance tail at large lags, including beta near 1.
fn mfou_exponential_series<T: Real>(x: T, beta: T) -> T {
    if x.val() > 56. {
        let mut term = T::one() / x;
        let mut sum = term;
        for m in 1..=34 {
            term *= (T::from_f64((m + 1) as f64) - beta) / x;
            sum += term;
        }
        return sum;
    }
    let mut term = T::one();
    let mut sum = term / beta;
    for m in 1..=160 {
        term *= x / m as f64;
        let z = term / (beta + T::from_f64(m as f64)) / (m + 1) as f64;
        sum += z;
        if m > 8 && z.val().abs() < 1e-19 * sum.val().abs() {
            break;
        }
    }
    x * (-x).exp() * sum
}

// Scaled upper incomplete gamma exp(y) y^(-p) Gamma(p,y) for y>=1.5.
// The continued fraction also gives the scaled E1 when p=0.
fn mfou_forward_tail<T: Real>(y: T, p: T) -> T {
    let b = y + T::one() - p;
    let mut r = T::zero();
    let depth = if y.val() >= 8. { 24 } else { 80 };
    for m in (1..=depth).rev() {
        let i = T::from_f64(m as f64);
        r = (i - p) * i / (b + i * 2. - r);
    }
    T::one() / (b - r)
}

/// Dugo, Giorgio and Pigato, eq. (3), integrated by parts for nonnegative lags.
fn mfou_pair_covariance_nonneg<T: Real>(
    params: &MultivariateRoughOuParams<T>,
    i: usize,
    j: usize,
    tau: f64,
) -> T {
    let beta = params.hurst[i] + params.hurst[j];
    let ai = params.mean_reversion[i];
    let aj = params.mean_reversion[j];
    let rho = params.rho[i][j];
    let eta = params.eta[i][j];
    let half = if ai.val() + aj.val() == f64::INFINITY {
        0.5
    } else {
        1.
    };
    let scale = ql_math::scaled_math::mul_ratio(
        params.vol_of_vol[i],
        params.vol_of_vol[j],
        ai * half + aj * half,
    ) * half;
    let x = ai * tau;
    let y = aj * tau;
    let decay = (-x).exp();

    // At H_i+H_j=1 the asymmetric driver has a logarithmic covariance.
    // The skew's coefficient is exp(-x) Ei(x) + exp(y) E1(y).
    if beta.val() == 1. && (eta.val() != 0. || eta.has_nonzero_derivative_lanes()) {
        let log_ratio = ql_math::scaled_math::log_ratio(ai, aj);
        let kernel = if tau == 0. {
            log_ratio
        } else {
            use std::f64::consts::EULER_GAMMA;
            let back = mfou_exponential_series(x, T::one());
            if y.val() < 1.5 {
                let diff = (-(x + y)).exp_m1() * y.exp();
                decay * log_ratio + diff * (aj.ln() + T::from_f64(tau.ln() + EULER_GAMMA)) + back
                    - mfou_exponential_series(-y, T::one())
            } else {
                decay * (ai.ln() + T::from_f64(tau.ln() + EULER_GAMMA))
                    + back
                    + mfou_forward_tail(y, T::zero())
            }
        };
        return scale * (rho * decay - eta * kernel * 0.5);
    }
    if beta.val() == 1. && !beta.has_nonzero_derivative_lanes() {
        return scale * rho * decay;
    }

    let p = beta - T::one();
    let gamma = crate::cev_gjr_clv::ln_gamma_real(beta + T::one()).exp();
    let past = gamma * ai.pow(-p) * decay;
    let future = if tau == 0. {
        gamma * aj.pow(-p)
    } else {
        let t = beta * T::from_f64(tau).pow(p);
        let back = mfou_exponential_series(x, beta);
        if y.val() < 1.5 {
            let diff = (-(x + y)).exp_m1() * y.exp();
            gamma * aj.pow(-p) * y.exp()
                + t * (diff + p * (back - mfou_exponential_series(-y, beta)))
        } else {
            t * (decay + p * (back + mfou_forward_tail(y, p)))
        }
    };
    scale * ((rho + eta) * future + (rho - eta) * past) * 0.5
}

// Euler-Maclaurin sum of m^(-s) for m >= 17 and s > 1.
fn mfou_power_tail<T: Real>(s: T) -> T {
    let mut sum = T::from_f64(17.) / (s - T::one()) + T::from_f64(0.5);
    let mut term = s / 17.;
    for (j, c) in [
        1. / 12.,
        -1. / 720.,
        1. / 30_240.,
        -1. / 1_209_600.,
        1. / 47_900_160.,
        -691. / 1_307_674_368_000.,
    ]
    .into_iter()
    .enumerate()
    {
        sum += term * c;
        let z = s + T::from_f64((2 * j + 1) as f64);
        term *= z * (z + T::one()) / (17. * 17.);
    }
    sum * T::from_f64(17.).pow(-s)
}

// C(beta) = sum_{m>=1} [(m+1)^beta - 2 m^beta + (m-1)^beta]^2 / 4.
// Expand the centered second difference in even inverse powers beyond m=16.
fn mfou_high_freq_lag_weight<T: Real>(beta: T) -> T {
    let mut sum = T::zero();
    let mut left = T::zero();
    // Subtract m from each power so beta=1 is exact without losing curvature.
    let mut mid = T::zero();
    for m in 1..=16 {
        let n = (m + 1) as f64;
        let right = ((beta - T::one()) * n.ln()).exp_m1() * n;
        let d = right - mid * 2. + left;
        sum += d * d;
        left = mid;
        mid = right;
    }
    let mut a = [T::one(); 7];
    let mut tail = T::zero();
    for j in 0..a.len() {
        let k = 2 * j;
        if j != 0 {
            let u = beta - T::from_f64(k as f64);
            a[j] = a[j - 1] * u * (u - T::one()) / ((k + 1) * (k + 2)) as f64;
        }
        let mut coeff = T::zero();
        for l in 0..=j {
            coeff += a[l] * a[j - l];
        }
        tail += coeff * mfou_power_tail(T::from_f64((4 + k) as f64) - beta * 2.);
    }
    let lead = beta * (beta - T::one());
    (sum + lead * lead * tail) * 0.25
}

/// Checked multivariate fractional OU stationary cross-covariance and
/// directional spillovers. At H_i+H_j=1, nonzero or active skew uses the
/// logarithmic law with derivatives conditional on this Hurst sum.
///
/// The spillover convention uses the fractional *increments* above, with row
/// weights proportional to rho² + (rho+eta)² C(H_i+H_j). For H_i+H_j >= 1.5,
/// take a common lag cutoff to infinity after normalizing each row. Only the
/// largest divergent exponent with nonzero loading survives (logarithmic
/// growth at equality). Derivatives hold that set of columns fixed.
pub fn try_mfou_cross_covariance_and_spillover<T: Real>(
    params: &MultivariateRoughOuParams<T>,
    lags: &[f64],
) -> Result<MfOuAnalytics<T>, ModelsError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let d = params.hurst.len();
        if d == 0
            || params.mean_reversion.len() != d
            || params.vol_of_vol.len() != d
            || params.long_run_mean.len() != d
            || params.rho.len() != d
            || params.eta.len() != d
            || params.rho.iter().any(|r| r.len() != d)
            || params.eta.iter().any(|r| r.len() != d)
            || lags.iter().any(|tau| !tau.is_finite())
        {
            return Err(ModelsError::InvalidInput(
                "dimension mismatch or non-finite lags in MultivariateRoughOuParams",
            ));
        }

        for i in 0..d {
            let h_i = params.hurst[i].val();
            let a_i = params.mean_reversion[i].val();
            let nu_i = params.vol_of_vol[i].val();
            if !params.hurst[i].all_lanes_finite()
                || !(0.01..0.95).contains(&h_i)
                || !params.mean_reversion[i].all_lanes_finite()
                || a_i <= 0.0
                || !params.vol_of_vol[i].all_lanes_finite()
                || nu_i <= 0.0
                || !params.long_run_mean[i].all_lanes_finite()
                || !params.rho[i][i].all_lanes_finite()
                || !params.eta[i][i].all_lanes_finite()
                || (params.rho[i][i].val() - 1.0).abs() > 1e-10
                || params.eta[i][i].val().abs() > 1e-10
            {
                return Err(ModelsError::InvalidInput(
                    "mfOU requires H_i in (0.01, 0.95), alpha_i > 0, nu_i > 0, rho_{i,i} = 1, eta_{i,i} = 0",
                ));
            }
            for j in (i + 1)..d {
                let r_ij = params.rho[i][j].val();
                let r_ji = params.rho[j][i].val();
                let e_ij = params.eta[i][j].val();
                let e_ji = params.eta[j][i].val();
                if !params.rho[i][j].all_lanes_finite()
                    || !params.rho[j][i].all_lanes_finite()
                    || !params.eta[i][j].all_lanes_finite()
                    || !params.eta[j][i].all_lanes_finite()
                    || (r_ij - r_ji).abs() > 1e-10
                    || (e_ij + e_ji).abs() > 1e-10
                    || r_ij.abs() > 1.0
                {
                    return Err(ModelsError::InvalidInput(
                        "mfOU requires symmetric rho in [-1, 1] and antisymmetric eta (eta_{i,j} = -eta_{j,i})",
                    ));
                }
            }
        }

        let stationary_covariance: Vec<Vec<T>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| mfou_pair_covariance_nonneg(params, i, j, 0.0))
                    .collect()
            })
            .collect();

        let mut cross_covariances = Vec::with_capacity(lags.len());
        for &tau in lags {
            let mat: Vec<Vec<T>> = if tau == 0.0 {
                stationary_covariance.clone()
            } else if tau > 0.0 {
                (0..d)
                    .map(|i| {
                        (0..d)
                            .map(|j| mfou_pair_covariance_nonneg(params, i, j, tau))
                            .collect()
                    })
                    .collect()
            } else {
                // Exact stationarity identity: \gamma_{i,j}(\tau) == \gamma_{j,i}(-\tau).
                let abs_tau = -tau;
                (0..d)
                    .map(|i| {
                        (0..d)
                            .map(|j| mfou_pair_covariance_nonneg(params, j, i, abs_tau))
                            .collect()
                    })
                    .collect()
            };
            cross_covariances.push(mat);
        }

        // The common own-variance denominator cancels in row normalization.
        let mut directional_spillover = vec![vec![T::zero(); d]; d];
        for (i, row) in directional_spillover.iter_mut().enumerate() {
            let lead = |j: usize| params.rho[i][j] + params.eta[i][j];
            let h = |j: usize| params.hurst[i] + params.hurst[j];
            // The common cutoff leaves only the largest nonzero power.
            // Normalize those loadings before squaring, even if they are tiny.
            let dominant = (0..d)
                .map(|j| (h(j).val(), lead(j).val().abs()))
                .filter(|&(b, z)| b >= 1.5 && z != 0.)
                .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let mut sum = T::zero();
            for (j, w) in row.iter_mut().enumerate() {
                let rho = params.rho[i][j];
                let z = lead(j);
                *w = match dominant {
                    Some((b, scale)) if b == h(j).val() && z.val() != 0. => {
                        let unit = z / scale;
                        unit * unit
                    }
                    Some(_) => T::zero(),
                    None if h(j).val() >= 1.5 => rho * rho,
                    None => rho * rho + z * z * mfou_high_freq_lag_weight(h(j)),
                };
                sum += *w;
            }
            for w in row {
                *w /= sum;
            }
        }

        let mut net_pairwise_spillover = vec![vec![T::zero(); d]; d];
        let mut off_diag_sum = T::zero();
        for i in 0..d {
            for j in 0..d {
                net_pairwise_spillover[i][j] =
                    directional_spillover[i][j] - directional_spillover[j][i];
                if i != j {
                    off_diag_sum += directional_spillover[i][j];
                }
            }
        }
        let total_spillover_index = off_diag_sum / (d as f64);

        if stationary_covariance
            .iter()
            .chain(cross_covariances.iter().flatten())
            .chain(&directional_spillover)
            .chain(&net_pairwise_spillover)
            .flatten()
            .any(|v| !v.all_lanes_finite())
            || !total_spillover_index.all_lanes_finite()
        {
            return Err(ql_math::MathError::NonFiniteEvaluation.into());
        }

        Ok(MfOuAnalytics {
            lags: lags.to_vec(),
            cross_covariances,
            stationary_covariance,
            directional_spillover,
            net_pairwise_spillover,
            total_spillover_index,
        })
    })
}

/// Multivariate rough OU (`mfOU`, `arXiv:2412.14353`) stationary cross-covariance `\gamma_{i,j}(\tau)`
/// and closed-form high-frequency Diebold-Yilmaz directional spillover matrix `\widetilde{\psi}_{i,j}`.
pub fn mfou_cross_covariance_and_spillover<T: Real>(
    params: &MultivariateRoughOuParams<T>,
    lags: &[f64],
) -> MfOuAnalytics<T> {
    try_mfou_cross_covariance_and_spillover(params, lags)
        .expect("invalid mfOU parameters; use try_mfou_cross_covariance_and_spillover")
}
