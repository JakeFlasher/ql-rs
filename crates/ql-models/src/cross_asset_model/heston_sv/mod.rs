//! Multi-Currency Cross-Asset Heston Stochastic Volatility (`FxHestonComponent`,
//! `EqHestonComponent`, `CrossAssetHestonModel`) under the domestic `LGM1F` numeraire
//! measure $\mathbb{Q}^{N_0}$.
//!
//! This module extends [`CrossAssetModel`] with:
//! - Stochastic-volatility FX (`FxHestonComponent`) and Equity (`EqHestonComponent`) components
//!   with exact domestic-`LGM1F` and foreign-quanto $\sqrt{v}$ Girsanov shifts on both log-spots
//!   and CIR variances.
//! - [`CrossAssetHestonPropagator`] coupling exact Gaussian `LGM1F` transitions with
//!   positivity-preserving $C^2$-quintic-blended Andersen–QE CIR variance steps (predictor–corrector
//!   $\sqrt{v}$ Girsanov drift) and Broadie–Kaya conditional orthogonal log-spot transitions with
//!   martingale-preserving drift correction.
//! - Grzelak–Oosterlee (2011, 2012) affine-Riccati hybrid characteristic functions and certified
//!   COS/Lewis engines ([`AnalyticCcLgmFxHestonEngine`], [`AnalyticCrossAssetLgmEqHestonEngine`]
//!   across `Native`, `Composite`, and `Quanto` settlement modes), state-conditional implied smiles
//!   ([`CamImpliedFxHestonSmile`], [`CamImpliedEqHestonSmile`]), and Levenberg–Marquardt smile
//!   calibrators with exact `<T: Real>` optimality IFT lifts ([`calibrate_cam_fx_heston_smile`],
//!   [`calibrate_cam_eq_heston_smile`]).

pub mod analytic;
pub mod calibration;
pub mod propagator;

pub use analytic::*;
pub use calibration::*;
pub use propagator::*;

use super::fx_eq_com::{DividendYieldSpec, EqBsComponent, FxBsComponent};
use super::lgm1f::{
    IrLgm1fParametrization, eval_piecewise_at, normalize_piecewise_values, validate_knot_times,
};
use super::{CrossAssetError, CrossAssetModel, pivoted_cholesky_psd, validate_correlation_matrix};
use crate::HestonParams;
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;

pub(crate) type CamResult<R> = Result<R, CrossAssetError>;

#[inline]
pub(crate) fn req(ok: bool, err: CrossAssetError) -> CamResult<()> {
    if ok { Ok(()) } else { Err(err) }
}

#[inline]
pub(crate) fn cfin<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite(), CrossAssetError::NonFiniteInput(label)).map(|()| x)
}

#[inline]
pub(crate) fn cpos<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(
        x.all_lanes_finite() && x.val() > 0.0,
        CrossAssetError::NonFiniteInput(label),
    )
    .map(|()| x)
}

#[inline]
pub(crate) fn cnneg<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(
        x.all_lanes_finite() && x.val() >= 0.0,
        CrossAssetError::NonFiniteInput(label),
    )
    .map(|()| x)
}

#[inline]
pub(crate) fn cwin(t0: f64, t1: f64, strict: bool, msg: &'static str) -> CamResult<()> {
    let ok =
        t0.is_finite() && t1.is_finite() && t0 >= 0.0 && if strict { t1 > t0 } else { t1 >= t0 };
    req(ok, CrossAssetError::InvalidTimeWindow(msg))
}

#[inline]
pub(crate) fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0.0 && !x.has_nonzero_derivative_lanes()
}

#[inline]
pub(crate) fn smooth_softplus<T: Real>(x: T, eps: f64) -> T {
    let u = x / eps;
    match u.val() {
        v if v > 40.0 => x,
        v if v < -40.0 => T::zero(),
        v if v >= 0.0 => x + (-u).exp().ln_1p() * eps,
        _ => u.exp().ln_1p() * eps,
    }
}

#[inline]
pub(crate) fn smooth_quintic<T: Real>(x: T, lo: f64, hi: f64) -> T {
    if x.val() <= lo {
        return T::zero();
    }
    if x.val() >= hi {
        return T::one();
    }
    let u = (x - lo) / (hi - lo);
    let u2 = u * u;
    u2 * u * (T::from_f64(10.0) - u * 15.0 + u2 * 6.0)
}

#[inline]
pub(crate) fn smooth_sqrt_pos<T: Real>(v: T) -> T {
    const EPS_V: f64 = 1e-24;
    if v.val() > 1e-12 {
        v.sqrt()
    } else {
        (v.max_val(T::zero()) + EPS_V).sqrt()
    }
}

/// Cancellation-free $(1 - e^{-x})/x$ evaluated via direct Horner arithmetic in `T` for
/// $|x| \le 0.5$, preserving arbitrary nested AD orders (including 3rd-order mixed derivatives
/// in `ForwardJet<Dual2, P>`) to machine precision.
#[inline]
pub(crate) fn decay_ratio_exact<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let neg_x = -x;
        let mut acc = T::one();
        for k in (2..=18).rev() {
            acc = T::one() + acc * (neg_x / (k as f64));
        }
        acc
    } else {
        -(-x).exp_m1() / x
    }
}

/// $C^2$ quartic smooth lower bound: exact `x` for `x >= floor + delta`, exact hard floor
/// `floor` for `x <= floor - delta`, and strictly `>= max(x, floor)` on `(floor - delta, floor + delta)`.
#[inline]
pub(crate) fn smooth_lower_bound<T: Real>(x: T, floor: T, delta: f64) -> T {
    let diff = x - floor;
    if diff.val() >= delta {
        return x;
    }
    if diff.val() <= -delta {
        return floor;
    }
    let t = (diff + delta) / (2.0 * delta);
    let t2 = t * t;
    let t3 = t2 * t;
    floor + (t3 * 2.0 - t3 * t) * delta
}

/// $C^2$ quartic smooth upper bound: exact `x` for `x <= ceil - delta`, exact hard ceiling
/// `ceil` for `x >= ceil + delta`, and strictly `<= min(x, ceil)` on `(ceil - delta, ceil + delta)`.
#[inline]
pub(crate) fn smooth_upper_bound<T: Real>(x: T, ceil: T, delta: f64) -> T {
    let diff = ceil - x;
    if diff.val() >= delta {
        return x;
    }
    if diff.val() <= -delta {
        return ceil;
    }
    let t = (diff + delta) / (2.0 * delta);
    let t2 = t * t;
    let t3 = t2 * t;
    ceil - (t3 * 2.0 - t3 * t) * delta
}

/// Smoothly lower-bounded quanto linear tangent coefficient `quanto_lin` and compensating
/// constant drift rate `c0_rate` so that
/// $\sigma_v^2 q_{\mathrm{lin}} \ge -\frac{1}{2}(\kappa_{\mathrm{eff}} - \rho_{\mathrm{eff}}\eta_{\mathrm{eff}}\sigma_v)^2$
/// (preventing finite-time Riccati poles at $z = -i$ for all $T > 0$) while preserving the exact
/// mean quanto drift $-\eta q_s \bar{\Lambda}$ at $v = \bar{\Lambda}^2$.
#[inline]
pub(crate) fn bounded_quanto_lin_and_const<T: Real>(
    eta_avg: T,
    qs_avg: T,
    lam: T,
    kappa_eff: T,
    rho_eta_eff: T,
    sigma_v: T,
) -> (T, T) {
    if passive_zero(qs_avg) {
        return (T::zero(), T::zero());
    }
    if lam.val() <= 1e-12 {
        return (T::zero(), eta_avg * qs_avg * lam);
    }
    let q_raw = eta_avg * qs_avg / lam;
    let sig2 = sigma_v * sigma_v;
    let quanto_lin = if sig2.val() > 1e-16 {
        let xi_neg_i = kappa_eff - rho_eta_eff * sigma_v;
        let q_floor = -(xi_neg_i * xi_neg_i) * 0.5 / sig2;
        let delta = (0.1 * q_floor.val().abs()).max(1e-6);
        smooth_lower_bound(q_raw, q_floor, delta)
    } else {
        q_raw
    };
    let c0_rate = eta_avg * qs_avg * lam - quanto_lin * (lam * lam) * 0.5;
    (quanto_lin, c0_rate)
}

/// Lanczos log-gamma $\ln\Gamma(z)$ valid for all $z > 0$ over generic `T: Real`.
fn ln_gamma_pos<T: Real>(z: T) -> T {
    const COEFF: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    let mut zz = z;
    let mut shift_ln = T::zero();
    while zz.val() < 1.0 {
        shift_ln += zz.ln();
        zz += T::one();
    }
    let mut x = T::from_f64(COEFF[0]);
    for (i, &c) in COEFF.iter().enumerate().skip(1) {
        x += T::from_f64(c) / (zz + T::from_f64((i - 1) as f64));
    }
    let t = zz + T::from_f64(6.5);
    T::from_f64(0.5 * (2.0 * std::f64::consts::PI).ln()) + (zz - T::from_f64(0.5)) * t.ln() - t
        + x.ln()
        - shift_ln
}

/// Grzelak–Oosterlee $(a, b, c)$ square-root variance moment proxy
/// $\mathbb{E}[\sqrt{v_{t_0 + \tau}}] \approx a + b e^{-c \tau}$,
/// algebraically cancellation-free as $\sigma_v \to 0$ (retaining exact `Dual` and `Dual2`
/// derivatives at $\sigma_v = 0$!).
pub(crate) fn grzelak_oosterlee_sqrt_v_params<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
) -> (T, T, T) {
    let v0 = v0.max_val(T::zero());
    let theta = theta.max_val(T::zero());
    let gamma2 = sigma_v * sigma_v;

    if v0.val() == 0.0
        && theta.val() == 0.0
        && !v0.has_nonzero_derivative_lanes()
        && !theta.has_nonzero_derivative_lanes()
    {
        return (T::zero(), T::zero(), T::one());
    }

    if kappa.val() <= 1e-8 {
        // Near-zero mean reversion: E[v_t] ~ v0, Var(v_t) ~ sigma_v^2 * v0 * t.
        let a = v0.sqrt();
        return (a, T::zero(), T::one());
    }

    let eight_k_theta = kappa * theta * 8.0;
    if gamma2.val() == 0.0 || eight_k_theta.val() > gamma2.val() {
        // 8 * kappa * theta > sigma_v^2 (or sigma_v == 0): algebraically cancel sigma_v^2 so sigma_v = 0 is C^infty!
        let a = (theta - gamma2 / (kappa * 8.0)).max_val(T::zero()).sqrt();
        let sv0 = v0.sqrt();
        let b = sv0 - a;

        let exp_m_k = (-kappa).exp();
        let one_m_e = -(-kappa).exp_m1();
        let vbar_1 = v0 * exp_m_k + theta * one_m_e;
        let var_1 = gamma2 * (decay_ratio_exact(kappa) * (v0 * exp_m_k + theta * (one_m_e * 0.5)));
        let lam_sq = if vbar_1.val() > 1e-18 {
            vbar_1 - var_1 / (vbar_1 * 4.0)
        } else {
            vbar_1
        };
        let lam_1 = lam_sq.max_val(T::zero()).sqrt();

        // When b is tiny or ratio <= 0, fall back smoothly to kappa (or exact rationalized limit).
        let c = if b.val().abs() <= 1e-10 {
            kappa
        } else {
            let ratio = (lam_1 - a) / b;
            if ratio.val() <= 1e-10 {
                kappa
            } else {
                -ratio.ln()
            }
        };
        (a, b, c)
    } else {
        // 8 * kappa * theta <= sigma_v^2 with sigma_v > 0: exact noncentral chi-square series at t2 = 1/kappa.
        let d = kappa * theta * 4.0 / gamma2;
        let half_d = d * 0.5;
        let half_dp1 = (d + T::one()) * 0.5;
        let r0 = (ln_gamma_pos(half_dp1) - ln_gamma_pos(half_d + T::one())).exp();
        let ratio_gamma = half_d * r0;
        let a = if theta.val() == 0.0 && !theta.has_nonzero_derivative_lanes() {
            T::zero()
        } else {
            (gamma2 / (kappa * 2.0)).sqrt() * ratio_gamma
        };

        let e_m1 = (-1.0_f64).exp();
        let one_m_em1 = 1.0 - e_m1;
        let c_t2 = gamma2 * (one_m_em1 / 4.0) / kappa;
        let lam_t2 = kappa * v0 * (4.0 * e_m1 / one_m_em1) / gamma2;
        let half_lam = lam_t2 * 0.5;

        let lambda_t2 = if half_lam.val() > 40.0 {
            // Large noncentrality (lambda > 80): relative variance < 0.05, exact moment formula
            // avoids Poisson series overflow while matching E[sqrt(v_{1/kappa})] to < 2e-4.
            let vbar_t2 = v0 * e_m1 + theta * one_m_em1;
            let var_t2 =
                gamma2 * (T::from_f64(one_m_em1) / kappa) * (v0 * e_m1 + theta * (one_m_em1 * 0.5));
            let lam_sq = if vbar_t2.val() > 1e-18 {
                vbar_t2 - var_t2 / (vbar_t2 * 4.0)
            } else {
                vbar_t2
            };
            lam_sq.max_val(T::zero()).sqrt()
        } else {
            // Fold exp(-half_lam) into initial terms to keep all partial terms O(1) and overflow-free.
            let w0 = (-half_lam).exp();
            let mut sum = ratio_gamma * w0;
            let mut s_term = r0 * half_lam * half_dp1 * w0;
            for k in 1..1000 {
                sum += s_term;
                if s_term.val().abs() <= (f32::EPSILON as f64) * sum.val().abs().max(1.0)
                    && (k as f64) > half_lam.val()
                {
                    break;
                }
                let kf = T::from_f64(k as f64);
                s_term = s_term * half_lam * (half_dp1 + kf)
                    / (T::from_f64((k + 1) as f64) * (half_d + kf));
            }
            sum * (c_t2 * 2.0).sqrt()
        };
        let b = v0.sqrt() - a;
        let c = if b.val().abs() <= 1e-11 || ((lambda_t2 - a) / b).val() <= 1e-11 {
            kappa
        } else {
            -kappa * ((lambda_t2 - a) / b).ln()
        };
        (a, b, c)
    }
}

/// Evaluates $\bar{\Lambda}(\tau) = a + b e^{-c \tau} \ge 0$ for $\tau \ge 0$.
#[inline]
pub(crate) fn eval_go_sqrt_v<T: Real>(abc: (T, T, T), tau: f64) -> T {
    let (a, b, c) = abc;
    let raw = a + b * (-c * tau).exp();
    raw.max_val(T::zero())
}

/// Evaluates $\mathbb{E}[\sqrt{v_{t_0 + \tau}}]$ directly via the exact time-$\tau$ Grzelak–Oosterlee
/// moment formula $\sqrt{\bar{v}(\tau) - \mathrm{Var}(v(\tau))/(4\bar{v}(\tau))}$ whenever
/// $8\kappa\theta > \sigma_v^2$ or $\sigma_v = 0$ (smoothly exact at $\sigma_v = 0$ for all $\tau \ge 0$,
/// retaining exact `Dual` and `Dual2` derivatives with zero exponential curve-fit discontinuity at $\sigma_v = 0$),
/// using a smooth Padé $[1/1]$ variance-moment formula when $\kappa \le 10^{-8}$, and falling back
/// to the noncentral-$\chi^2$ exponential curve [`eval_go_sqrt_v`] when $8\kappa\theta \le \sigma_v^2$.
#[inline]
pub(crate) fn eval_go_sqrt_v_exact<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    go_abc: (T, T, T),
    tau: f64,
) -> T {
    if tau <= 0.0 {
        return v0.max_val(T::zero()).sqrt();
    }
    let gamma2 = sigma_v * sigma_v;
    let k_tau = kappa * tau;
    let e = (-k_tau).exp();
    let one_m_e = -(-k_tau).exp_m1();
    let vbar = v0 * e + theta * one_m_e;
    if kappa.val() <= 1e-8 {
        if vbar.val() <= 1e-18 {
            return T::zero();
        }
        let var_tau =
            gamma2 * (decay_ratio_exact(k_tau) * tau) * (v0 * e + theta * (one_m_e * 0.5));
        return (vbar / (T::one() + var_tau / (vbar * vbar * 4.0))).sqrt();
    }
    if gamma2.val() == 0.0 || (kappa * theta * 8.0).val() > gamma2.val() {
        if vbar.val() <= 1e-18 {
            return T::zero();
        }
        let var_tau =
            gamma2 * (decay_ratio_exact(k_tau) * tau) * (v0 * e + theta * (one_m_e * 0.5));
        let lam_sq = vbar - var_tau / (vbar * 4.0);
        if lam_sq.val() > 1e-18 {
            return lam_sq.sqrt();
        }
    }
    eval_go_sqrt_v(go_abc, tau)
}

/// Exact CIR mean variance $\mathbb{E}[v_{t_0 + \tau}] = \theta + (v_0 - \theta) e^{-\kappa \tau}$.
#[inline]
pub(crate) fn cir_mean_variance<T: Real>(v0: T, kappa: T, theta: T, tau: f64) -> T {
    let e = (-kappa * tau).exp();
    let one_m_e = -(-kappa * tau).exp_m1();
    v0 * e + theta * one_m_e
}

/// Linearized covariance $\mathrm{Cov}(\sqrt{v_1(t_0 + \tau)}, \sqrt{v_2(t_0 + \tau)}) \approx
/// \rho_{v_1, v_2} \frac{\sigma_{v,1}\sigma_{v,2}}{4}\,\tau\,\mathrm{decay\_ratio}((\kappa_1 + \kappa_2)\tau)$.
#[inline]
pub(crate) fn sqrt_v_pair_covariance<T: Real>(
    kappa1: T,
    sigma_v1: T,
    kappa2: T,
    sigma_v2: T,
    rho_v1_v2: T,
    tau: f64,
) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    rho_v1_v2 * sigma_v1 * sigma_v2 * (0.25 * tau) * decay_ratio_exact((kappa1 + kappa2) * tau)
}

fn build_cum_sq<T: Real>(times: &[f64], vals: &[T]) -> Vec<T> {
    let mut cum = Vec::with_capacity(times.len() + 1);
    let mut acc = T::zero();
    cum.push(acc);
    for (m, &t_end) in times.iter().enumerate() {
        let t_start = if m == 0 { 0.0 } else { times[m - 1] };
        let v = vals[m];
        acc += v * v * (t_end - t_start);
        cum.push(acc);
    }
    cum
}

pub(crate) fn avg_piecewise_sq<T: Real>(times: &[f64], vals: &[T], t0: f64, t1: f64) -> T {
    let dt = t1 - t0;
    if dt <= 0.0 {
        let s = eval_piecewise_at(times, vals, t0.max(0.0));
        return s * s;
    }
    let mut acc = T::zero();
    let first = times.partition_point(|&t| t <= t0);
    for m in first..=times.len() {
        let a = t0.max(if m == 0 { 0.0 } else { times[m - 1] });
        let b = t1.min(if m < times.len() {
            times[m]
        } else {
            f64::INFINITY
        });
        if b > a {
            let s = vals[m];
            acc += s * s * ((b - a) / dt);
        }
        if b == t1 {
            break;
        }
    }
    acc
}

// =============================================================================
// 1. FX & Equity Heston Components (`FxHestonComponent<T>`, `EqHestonComponent<T>`)
// =============================================================================

/// Heston stochastic-volatility FX component for foreign currency $c = j + 1 \ge 1$.
///
/// The FX spot $X_j(t) = e^{x_j(t)}$ (domestic units per 1 foreign unit) has instantaneous
/// volatility $\sigma_{\mathrm{FX}, j}(t, v_j) = \eta_j(t)\sqrt{v_j(t)}$, where $\eta_j(t) \ge 0$
/// is an optional piecewise-constant volatility scale (default $1$) and $v_j(t)$ is a CIR variance
/// process with parameters $(v_0, \kappa, \theta, \sigma_v)$.
///
/// Under the domestic `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$:
/// $$dv_j = \bigl[\kappa_j(\theta_j - v_j) + \sigma_{v,j}\rho_{z_0, v_j} H_0(t)\alpha_0(t)\sqrt{v_j}\bigr]\,dt + \sigma_{v,j}\sqrt{v_j}\,dW_{v_j}^{\mathbb{Q}^{N_0}},$$
/// $$dx_j = \bigl[r_0(t) - r_c(t) - \tfrac{1}{2}\eta_j(t)^2 v_j + \rho_{z_0, x_j} H_0(t)\alpha_0(t)\eta_j(t)\sqrt{v_j}\bigr]\,dt + \eta_j(t)\sqrt{v_j}\,dW_{x_j}^{\mathbb{Q}^{N_0}}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct FxHestonComponent<T: Real = f64> {
    spot0: T,
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    scale_times: Vec<f64>,
    vol_scales: Vec<T>,
    cum_scale_sq_at_knots: Vec<T>,
}

impl<T: Real> FxHestonComponent<T> {
    /// Validated Heston FX component with unit volatility scale $\eta(t) \equiv 1$.
    pub fn try_new(spot0: T, v0: T, kappa: T, theta: T, sigma_v: T) -> CamResult<Self> {
        Self::try_with_vol_scale(spot0, v0, kappa, theta, sigma_v, Vec::new(), vec![T::one()])
    }

    /// Validated Heston FX component with optional piecewise-constant volatility multiplier $\eta(t) \ge 0$.
    pub fn try_with_vol_scale(
        spot0: T,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
        scale_times: Vec<f64>,
        vol_scales: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cpos(spot0, "FX Heston spot0 must be finite and > 0")?;
            cnneg(v0, "FX Heston v0 must be finite and >= 0")?;
            cnneg(kappa, "FX Heston kappa must be finite and >= 0")?;
            cnneg(theta, "FX Heston theta must be finite and >= 0")?;
            req(
                cfin(sigma_v, "FX Heston sigma_v")?.val() >= 0.0,
                CrossAssetError::NegativeVolatility("FX Heston sigma_v must be >= 0"),
            )?;
            validate_knot_times(&scale_times)?;
            let vol_scales =
                normalize_piecewise_values(&scale_times, vol_scales, "FX Heston vol_scales")?;
            if vol_scales.iter().any(|s| s.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "FX Heston vol_scales must be >= 0",
                ));
            }
            let cum_scale_sq_at_knots = build_cum_sq(&scale_times, &vol_scales);
            Ok(Self {
                spot0,
                v0,
                kappa,
                theta,
                sigma_v,
                scale_times,
                vol_scales,
                cum_scale_sq_at_knots,
            })
        })
    }

    /// Deterministic-variance embedding of an [`FxBsComponent`] as a zero-vol-of-vol Heston component
    /// (`v0 = theta = 1, kappa = 1, sigma_v = 0, vol_scales = fx_bs.vols()`).
    pub fn from_fx_bs(fx_bs: &FxBsComponent<T>) -> CamResult<Self> {
        Self::try_with_vol_scale(
            fx_bs.spot0(),
            T::one(),
            T::one(),
            T::one(),
            T::zero(),
            fx_bs.knot_times().to_vec(),
            fx_bs.vols().to_vec(),
        )
    }

    #[inline]
    pub fn spot0(&self) -> T {
        self.spot0
    }
    #[inline]
    pub fn v0(&self) -> T {
        self.v0
    }
    #[inline]
    pub fn kappa(&self) -> T {
        self.kappa
    }
    #[inline]
    pub fn theta(&self) -> T {
        self.theta
    }
    #[inline]
    pub fn sigma_v(&self) -> T {
        self.sigma_v
    }
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.scale_times
    }
    #[inline]
    pub fn vol_scales(&self) -> &[T] {
        &self.vol_scales
    }

    /// Piecewise-constant volatility scale $\eta_{\mathrm{FX}}(t) \ge 0$ (right-continuous at knots).
    #[inline]
    pub fn vol_scale(&self, t: f64) -> T {
        eval_piecewise_at(&self.scale_times, &self.vol_scales, t.max(0.0))
    }

    /// Returns `true` iff $\eta_{\mathrm{FX}}(t) \equiv 1$ with no active derivative lanes on `vol_scales`.
    #[inline]
    pub fn has_unit_vol_scale(&self) -> bool {
        self.scale_times.is_empty()
            && self.vol_scales.len() == 1
            && (self.vol_scales[0].val() - 1.0).abs() == 0.0
            && !self.vol_scales[0].has_nonzero_derivative_lanes()
    }

    /// Integrated squared volatility scale $\int_0^t \eta_{\mathrm{FX}}(u)^2\,du$.
    #[inline]
    pub fn integrated_scale_sq(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let idx = self.scale_times.partition_point(|&k| k <= t);
        let start = if idx == 0 {
            0.0
        } else {
            self.scale_times[idx - 1]
        };
        let s = self.vol_scales[idx.min(self.vol_scales.len() - 1)];
        self.cum_scale_sq_at_knots[idx] + s * s * (t - start)
    }

    /// Instantaneous FX volatility $\sigma_{\mathrm{FX}}(t, v) = \eta_{\mathrm{FX}}(t)\sqrt{v}$.
    #[inline]
    pub fn instantaneous_vol(&self, t: f64, v: T) -> T {
        self.vol_scale(t) * smooth_sqrt_pos(v)
    }

    /// Standalone [`HestonParams`] using `rho_fx_var` (assumes unit scale if called directly).
    #[inline]
    pub fn heston_params(&self, rho_fx_var: T) -> HestonParams<T> {
        HestonParams {
            v0: self.v0,
            kappa: self.kappa,
            theta: self.theta,
            sigma_v: self.sigma_v,
            rho: rho_fx_var,
        }
    }

    /// Feller ratio $2\kappa\theta / \sigma_v^2$.
    #[inline]
    pub fn feller_ratio(&self) -> T {
        if self.sigma_v.val().abs() < 1e-14 {
            T::from_f64(f64::INFINITY)
        } else {
            self.kappa * self.theta * 2.0 / (self.sigma_v * self.sigma_v)
        }
    }

    /// Returns `true` iff the Feller condition $2\kappa\theta \ge \sigma_v^2$ holds.
    #[inline]
    pub fn feller_satisfied(&self) -> bool {
        2.0 * self.kappa.val() * self.theta.val() >= self.sigma_v.val() * self.sigma_v.val()
    }

    /// Reconstructs FX spot $X(t) = \exp(x_t)$.
    #[inline]
    pub fn spot_from_log(&self, log_spot: T) -> T {
        log_spot.exp()
    }

    /// Initial FX forward $F_{\mathrm{FX}}(0, t) = X(0) P_{\mathrm{for}}(0, t) / P_{\mathrm{dom}}(0, t)$.
    #[inline]
    pub fn fx_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t: f64,
    ) -> T {
        self.spot0 * for_curve.discount_factor(t) / dom_curve.discount_factor(t)
    }
}

/// Heston stochastic-volatility equity component denominated in currency `currency_idx` ($c \in \{0,\dots,C-1\}$).
///
/// The equity spot $S_k(t) = e^{s_k(t)}$ carries dividend discount curve $Q_{\mathrm{div}}(0, t)$
/// and optional repo/borrow-spread discount curve $Q_{\mathrm{repo}}(0, t)$ so that the equity forward
/// in currency $c$ is $F_{S, k}(0, t) = S_k(0)\,Q_{\mathrm{div}}(0, t)\,Q_{\mathrm{repo}}(0, t) / P_c(0, t)$.
/// Instantaneous equity volatility is $\sigma_{S, k}(t, v_k) = \eta_k(t)\sqrt{v_k(t)}$.
///
/// Under the domestic `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$:
/// $$dv_k = \Bigl[\kappa_k(\theta_k - v_k) + \sigma_{v,k}\bigl(\rho_{z_0, v_k} H_0(t)\alpha_0(t) - \mathbf{1}_{c \ge 1}\rho_{x_{c-1}, v_k}\sigma_{\mathrm{FX}, c-1}(t, v_{\mathrm{FX}, c-1})\bigr)\sqrt{v_k}\Bigr]\,dt + \sigma_{v,k}\sqrt{v_k}\,dW_{v_k}^{\mathbb{Q}^{N_0}},$$
/// $$ds_k = \Bigl[r_c(t) - q_{\mathrm{eff},k}(t) - \tfrac{1}{2}\eta_k(t)^2 v_k + \bigl(\rho_{z_0, s_k} H_0(t)\alpha_0(t) - \mathbf{1}_{c \ge 1}\rho_{x_{c-1}, s_k}\sigma_{\mathrm{FX}, c-1}(t, v_{\mathrm{FX}, c-1})\bigr)\eta_k(t)\sqrt{v_k}\Bigr]\,dt + \eta_k(t)\sqrt{v_k}\,dW_{s_k}^{\mathbb{Q}^{N_0}}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct EqHestonComponent<T: Real = f64> {
    currency_idx: usize,
    spot0: T,
    dividend_curve: DividendYieldSpec<T>,
    repo_curve: Option<DividendYieldSpec<T>>,
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    scale_times: Vec<f64>,
    vol_scales: Vec<T>,
    cum_scale_sq_at_knots: Vec<T>,
}

impl<T: Real> EqHestonComponent<T> {
    /// Validated Heston equity component with constant dividend yield `dividend_yield` and unit vol scale.
    pub fn try_new(
        currency_idx: usize,
        spot0: T,
        dividend_yield: T,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
    ) -> CamResult<Self> {
        Self::try_with_curves_and_scale(
            currency_idx,
            spot0,
            DividendYieldSpec::Flat(dividend_yield),
            None,
            v0,
            kappa,
            theta,
            sigma_v,
            Vec::new(),
            vec![T::one()],
        )
    }

    /// Validated Heston equity component with general dividend curve and optional repo/borrow curve.
    #[allow(clippy::too_many_arguments)]
    pub fn try_with_curves(
        currency_idx: usize,
        spot0: T,
        dividend_curve: DividendYieldSpec<T>,
        repo_curve: Option<DividendYieldSpec<T>>,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
    ) -> CamResult<Self> {
        Self::try_with_curves_and_scale(
            currency_idx,
            spot0,
            dividend_curve,
            repo_curve,
            v0,
            kappa,
            theta,
            sigma_v,
            Vec::new(),
            vec![T::one()],
        )
    }

    /// Full validated constructor with dividend curve, optional repo curve, and piecewise volatility scale.
    #[allow(clippy::too_many_arguments)]
    pub fn try_with_curves_and_scale(
        currency_idx: usize,
        spot0: T,
        dividend_curve: DividendYieldSpec<T>,
        repo_curve: Option<DividendYieldSpec<T>>,
        v0: T,
        kappa: T,
        theta: T,
        sigma_v: T,
        scale_times: Vec<f64>,
        vol_scales: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cpos(spot0, "EQ Heston spot0 must be finite and > 0")?;
            req(
                dividend_curve.is_valid(),
                CrossAssetError::NonFiniteInput("EQ Heston dividend_curve"),
            )?;
            if let Some(rc) = &repo_curve {
                req(
                    rc.is_valid(),
                    CrossAssetError::NonFiniteInput("EQ Heston repo_curve"),
                )?;
            }
            cnneg(v0, "EQ Heston v0 must be finite and >= 0")?;
            cnneg(kappa, "EQ Heston kappa must be finite and >= 0")?;
            cnneg(theta, "EQ Heston theta must be finite and >= 0")?;
            req(
                cfin(sigma_v, "EQ Heston sigma_v")?.val() >= 0.0,
                CrossAssetError::NegativeVolatility("EQ Heston sigma_v must be >= 0"),
            )?;
            validate_knot_times(&scale_times)?;
            let vol_scales =
                normalize_piecewise_values(&scale_times, vol_scales, "EQ Heston vol_scales")?;
            if vol_scales.iter().any(|s| s.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "EQ Heston vol_scales must be >= 0",
                ));
            }
            let cum_scale_sq_at_knots = build_cum_sq(&scale_times, &vol_scales);
            Ok(Self {
                currency_idx,
                spot0,
                dividend_curve,
                repo_curve,
                v0,
                kappa,
                theta,
                sigma_v,
                scale_times,
                vol_scales,
                cum_scale_sq_at_knots,
            })
        })
    }

    /// Deterministic-variance embedding of an [`EqBsComponent`].
    pub fn from_eq_bs(eq_bs: &EqBsComponent<T>) -> CamResult<Self> {
        Self::try_with_curves_and_scale(
            eq_bs.currency_idx(),
            eq_bs.spot0(),
            eq_bs.dividend_curve().clone(),
            None,
            T::one(),
            T::one(),
            T::one(),
            T::zero(),
            eq_bs.knot_times().to_vec(),
            eq_bs.vols().to_vec(),
        )
    }

    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.currency_idx
    }
    #[inline]
    pub fn spot0(&self) -> T {
        self.spot0
    }
    #[inline]
    pub fn dividend_curve(&self) -> &DividendYieldSpec<T> {
        &self.dividend_curve
    }
    #[inline]
    pub fn repo_curve(&self) -> Option<&DividendYieldSpec<T>> {
        self.repo_curve.as_ref()
    }
    #[inline]
    pub fn v0(&self) -> T {
        self.v0
    }
    #[inline]
    pub fn kappa(&self) -> T {
        self.kappa
    }
    #[inline]
    pub fn theta(&self) -> T {
        self.theta
    }
    #[inline]
    pub fn sigma_v(&self) -> T {
        self.sigma_v
    }
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.scale_times
    }
    #[inline]
    pub fn vol_scales(&self) -> &[T] {
        &self.vol_scales
    }

    /// Net cumulative dividend/repo carry discount $Q_{\mathrm{eff}}(0, t) = Q_{\mathrm{div}}(0, t)\,Q_{\mathrm{repo}}(0, t)$.
    #[inline]
    pub fn dividend_discount(&self, t: f64) -> T {
        let q_div = self.dividend_curve.discount_factor(t);
        match &self.repo_curve {
            Some(rc) => q_div * rc.discount_factor(t),
            None => q_div,
        }
    }

    /// Piecewise-constant volatility scale $\eta_{\mathrm{EQ}}(t) \ge 0$.
    #[inline]
    pub fn vol_scale(&self, t: f64) -> T {
        eval_piecewise_at(&self.scale_times, &self.vol_scales, t.max(0.0))
    }

    /// Returns `true` iff $\eta_{\mathrm{EQ}}(t) \equiv 1$ with no active derivative lanes.
    #[inline]
    pub fn has_unit_vol_scale(&self) -> bool {
        self.scale_times.is_empty()
            && self.vol_scales.len() == 1
            && (self.vol_scales[0].val() - 1.0).abs() == 0.0
            && !self.vol_scales[0].has_nonzero_derivative_lanes()
    }

    /// Integrated squared volatility scale $\int_0^t \eta_{\mathrm{EQ}}(u)^2\,du$.
    #[inline]
    pub fn integrated_scale_sq(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let idx = self.scale_times.partition_point(|&k| k <= t);
        let start = if idx == 0 {
            0.0
        } else {
            self.scale_times[idx - 1]
        };
        let s = self.vol_scales[idx.min(self.vol_scales.len() - 1)];
        self.cum_scale_sq_at_knots[idx] + s * s * (t - start)
    }

    /// Instantaneous equity volatility $\sigma_S(t, v) = \eta_{\mathrm{EQ}}(t)\sqrt{v}$.
    #[inline]
    pub fn instantaneous_vol(&self, t: f64, v: T) -> T {
        self.vol_scale(t) * smooth_sqrt_pos(v)
    }

    /// Standalone [`HestonParams`] using `rho_eq_var`.
    #[inline]
    pub fn heston_params(&self, rho_eq_var: T) -> HestonParams<T> {
        HestonParams {
            v0: self.v0,
            kappa: self.kappa,
            theta: self.theta,
            sigma_v: self.sigma_v,
            rho: rho_eq_var,
        }
    }

    /// Feller ratio $2\kappa\theta / \sigma_v^2$.
    #[inline]
    pub fn feller_ratio(&self) -> T {
        if self.sigma_v.val().abs() < 1e-14 {
            T::from_f64(f64::INFINITY)
        } else {
            self.kappa * self.theta * 2.0 / (self.sigma_v * self.sigma_v)
        }
    }

    /// Returns `true` iff $2\kappa\theta \ge \sigma_v^2$.
    #[inline]
    pub fn feller_satisfied(&self) -> bool {
        2.0 * self.kappa.val() * self.theta.val() >= self.sigma_v.val() * self.sigma_v.val()
    }

    /// Reconstructs equity spot $S(t) = \exp(s_t)$.
    #[inline]
    pub fn spot_from_log(&self, log_spot: T) -> T {
        log_spot.exp()
    }

    /// Initial equity forward $F_S(0, t) = S(0)\,Q_{\mathrm{eff}}(0, t) / P_c(0, t)$ in currency `currency_idx`.
    #[inline]
    pub fn equity_forward(&self, ccy_curve: &impl YieldTermStructure<T>, t: f64) -> T {
        self.spot0 * self.dividend_discount(t) / ccy_curve.discount_factor(t)
    }
}

// =============================================================================
// 2. Composite Cross-Asset Heston Model (`CrossAssetHestonModel<T>`)
// =============================================================================

/// FX component inside [`CrossAssetHestonModel`]: either deterministic Black–Scholes
/// (`FxBsComponent`) or stochastic-volatility Heston (`FxHestonComponent`).
#[derive(Clone, Debug, PartialEq)]
pub enum CamFxComponent<T: Real = f64> {
    Bs(FxBsComponent<T>),
    Heston(FxHestonComponent<T>),
}

impl<T: Real> CamFxComponent<T> {
    #[inline]
    pub fn spot0(&self) -> T {
        match self {
            Self::Bs(c) => c.spot0(),
            Self::Heston(c) => c.spot0(),
        }
    }

    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        match self {
            Self::Bs(c) => c.knot_times(),
            Self::Heston(c) => c.knot_times(),
        }
    }

    #[inline]
    pub fn is_heston(&self) -> bool {
        matches!(self, Self::Heston(_))
    }

    #[inline]
    pub fn as_bs(&self) -> Option<&FxBsComponent<T>> {
        match self {
            Self::Bs(c) => Some(c),
            Self::Heston(_) => None,
        }
    }

    #[inline]
    pub fn as_heston(&self) -> Option<&FxHestonComponent<T>> {
        match self {
            Self::Heston(c) => Some(c),
            Self::Bs(_) => None,
        }
    }
}

impl<T: Real> From<FxBsComponent<T>> for CamFxComponent<T> {
    fn from(c: FxBsComponent<T>) -> Self {
        Self::Bs(c)
    }
}

impl<T: Real> From<FxHestonComponent<T>> for CamFxComponent<T> {
    fn from(c: FxHestonComponent<T>) -> Self {
        Self::Heston(c)
    }
}

/// Equity component inside [`CrossAssetHestonModel`]: either deterministic Black–Scholes
/// (`EqBsComponent`) or stochastic-volatility Heston (`EqHestonComponent`).
#[derive(Clone, Debug, PartialEq)]
pub enum CamEqComponent<T: Real = f64> {
    Bs(EqBsComponent<T>),
    Heston(EqHestonComponent<T>),
}

impl<T: Real> CamEqComponent<T> {
    #[inline]
    pub fn currency_idx(&self) -> usize {
        match self {
            Self::Bs(c) => c.currency_idx(),
            Self::Heston(c) => c.currency_idx(),
        }
    }

    #[inline]
    pub fn spot0(&self) -> T {
        match self {
            Self::Bs(c) => c.spot0(),
            Self::Heston(c) => c.spot0(),
        }
    }

    #[inline]
    pub fn dividend_discount(&self, t: f64) -> T {
        match self {
            Self::Bs(c) => c.dividend_discount(t),
            Self::Heston(c) => c.dividend_discount(t),
        }
    }

    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        match self {
            Self::Bs(c) => c.knot_times(),
            Self::Heston(c) => c.knot_times(),
        }
    }

    #[inline]
    pub fn is_heston(&self) -> bool {
        matches!(self, Self::Heston(_))
    }

    #[inline]
    pub fn as_bs(&self) -> Option<&EqBsComponent<T>> {
        match self {
            Self::Bs(c) => Some(c),
            Self::Heston(_) => None,
        }
    }

    #[inline]
    pub fn as_heston(&self) -> Option<&EqHestonComponent<T>> {
        match self {
            Self::Heston(c) => Some(c),
            Self::Bs(_) => None,
        }
    }
}

impl<T: Real> From<EqBsComponent<T>> for CamEqComponent<T> {
    fn from(c: EqBsComponent<T>) -> Self {
        Self::Bs(c)
    }
}

impl<T: Real> From<EqHestonComponent<T>> for CamEqComponent<T> {
    fn from(c: EqHestonComponent<T>) -> Self {
        Self::Heston(c)
    }
}

/// Multi-currency Cross-Asset Heston Stochastic Volatility model under the domestic
/// `LGM1F` numeraire $N_0(t)$.
///
/// Factor and state vector ordering (1-to-1 between Brownian motions and state entries):
/// `[IR z_c (0..C), FX x_j (0..C-1), FX v_j (active Heston FX), EQ s_k (0..N_eq), EQ v_k (active Heston EQ)]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetHestonModel<T: Real = f64> {
    pub ir: Vec<IrLgm1fParametrization<T>>,
    pub fx: Vec<CamFxComponent<T>>,
    pub eq: Vec<CamEqComponent<T>>,
    pub corr: Vec<Vec<T>>,
}

impl<T: Real> CrossAssetHestonModel<T> {
    /// Constructs an identity correlation matrix of dimension `dim x dim`.
    pub fn identity_correlation(dim: usize) -> Vec<Vec<T>> {
        CrossAssetModel::identity_correlation(dim)
    }

    /// Validated full multi-currency Cross-Asset Heston model constructor.
    pub fn try_new(
        ir: Vec<IrLgm1fParametrization<T>>,
        fx: Vec<CamFxComponent<T>>,
        eq: Vec<CamEqComponent<T>>,
        corr: Vec<Vec<T>>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let model = Self { ir, fx, eq, corr };
            model.validate()?;
            Ok(model)
        })
    }

    /// Convenience constructor for multi-currency IR + Heston FX models (no equities).
    pub fn try_ir_fx_heston(
        ir: Vec<IrLgm1fParametrization<T>>,
        fx_heston: Vec<FxHestonComponent<T>>,
        corr: Vec<Vec<T>>,
    ) -> CamResult<Self> {
        let fx = fx_heston.into_iter().map(CamFxComponent::Heston).collect();
        Self::try_new(ir, fx, Vec::new(), corr)
    }

    /// Convenience constructor for multi-currency IR + FX (BS or Heston) + Heston Equity models.
    pub fn try_ir_fx_eq_heston(
        ir: Vec<IrLgm1fParametrization<T>>,
        fx: Vec<CamFxComponent<T>>,
        eq_heston: Vec<EqHestonComponent<T>>,
        corr: Vec<Vec<T>>,
    ) -> CamResult<Self> {
        let eq = eq_heston.into_iter().map(CamEqComponent::Heston).collect();
        Self::try_new(ir, fx, eq, corr)
    }

    /// Wraps a pure-BS IR/FX/EQ [`CrossAssetModel`] (with empty `inf`, `cr`, `com`) into a
    /// [`CrossAssetHestonModel`] with identical factor ordering and correlation matrix.
    pub fn try_from_bs_cam(cam: &CrossAssetModel<T>) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cam.validate()?;
            if !cam.inf.is_empty() || !cam.cr.is_empty() || !cam.com.is_empty() {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "CrossAssetHestonModel::try_from_bs_cam requires empty inf/cr/com components",
                ));
            }
            let fx = cam.fx.iter().cloned().map(CamFxComponent::Bs).collect();
            let eq = cam.eq.iter().cloned().map(CamEqComponent::Bs).collect();
            Self::try_new(cam.ir.clone(), fx, eq, cam.corr.clone())
        })
    }

    /// Validates component counts, currency references, correlation matrix symmetry/bounds, and
    /// positive semi-definiteness via both spectral and complete-pivoting Cholesky (`pivoted_cholesky_psd`).
    pub fn validate(&self) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            let n_ccy = self.ir.len();
            if n_ccy == 0 {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "CrossAssetHestonModel requires at least one IR currency (ir[0] = domestic)",
                ));
            }
            if self.fx.len() != n_ccy - 1 {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "fx.len() must equal ir.len() - 1",
                ));
            }
            for comp in &self.eq {
                if comp.currency_idx() >= n_ccy {
                    return Err(CrossAssetError::InvalidCurrencyIndex {
                        index: comp.currency_idx(),
                        count: n_ccy,
                    });
                }
            }
            let dim = self.num_brownians();
            validate_correlation_matrix(&self.corr, dim)?;
            let mut flat = Vec::with_capacity(dim * dim);
            for row in &self.corr {
                flat.extend_from_slice(row);
            }
            let (l_mat, _) = pivoted_cholesky_psd(&flat, dim)?;
            if l_mat.iter().any(|x| !x.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput(
                    "non-finite pivoted Cholesky factor of cross-asset Heston correlation matrix",
                ));
            }
            Ok(())
        })
    }

    /// Number of currencies $C \ge 1$ (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn num_currencies(&self) -> usize {
        self.ir.len()
    }

    /// Number of active Heston FX variance factors.
    #[inline]
    pub fn num_fx_heston(&self) -> usize {
        self.fx.iter().filter(|c| c.is_heston()).count()
    }

    /// Number of active Heston equity variance factors.
    #[inline]
    pub fn num_eq_heston(&self) -> usize {
        self.eq.iter().filter(|c| c.is_heston()).count()
    }

    /// Total number of correlated Brownian motions (dimension of `corr`).
    #[inline]
    pub fn num_brownians(&self) -> usize {
        self.ir.len() + self.fx.len() + self.num_fx_heston() + self.eq.len() + self.num_eq_heston()
    }

    /// Dimension of the propagated state vector (1-to-1 with `num_brownians()`).
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.num_brownians()
    }

    /// Correlation / state index for IR currency `ccy` ($z_c$).
    #[inline]
    pub fn ir_factor_idx(&self, ccy: usize) -> usize {
        debug_assert!(ccy < self.ir.len());
        ccy
    }

    /// State index for IR currency `ccy` ($z_c$).
    #[inline]
    pub fn ir_state_idx(&self, ccy: usize) -> usize {
        self.ir_factor_idx(ccy)
    }

    /// Correlation / state index for FX log-spot $x_j$ (foreign currency $c = j + 1$).
    #[inline]
    pub fn fx_spot_factor_idx(&self, fx_idx: usize) -> usize {
        debug_assert!(fx_idx < self.fx.len());
        self.ir.len() + fx_idx
    }

    /// State index for FX log-spot $x_j$.
    #[inline]
    pub fn fx_spot_state_idx(&self, fx_idx: usize) -> usize {
        self.fx_spot_factor_idx(fx_idx)
    }

    /// Correlation / state index for FX CIR variance $v_{\mathrm{FX}, j}$ (`None` if `fx[fx_idx]` is `Bs`).
    #[inline]
    pub fn fx_var_factor_idx(&self, fx_idx: usize) -> Option<usize> {
        debug_assert!(fx_idx < self.fx.len());
        if !self.fx[fx_idx].is_heston() {
            return None;
        }
        let prior = self.fx[..fx_idx].iter().filter(|c| c.is_heston()).count();
        Some(self.ir.len() + self.fx.len() + prior)
    }

    /// State index for FX CIR variance $v_{\mathrm{FX}, j}$.
    #[inline]
    pub fn fx_var_state_idx(&self, fx_idx: usize) -> Option<usize> {
        self.fx_var_factor_idx(fx_idx)
    }

    /// Correlation / state index for equity log-spot $s_k$.
    #[inline]
    pub fn eq_spot_factor_idx(&self, eq_idx: usize) -> usize {
        debug_assert!(eq_idx < self.eq.len());
        self.ir.len() + self.fx.len() + self.num_fx_heston() + eq_idx
    }

    /// State index for equity log-spot $s_k$.
    #[inline]
    pub fn eq_spot_state_idx(&self, eq_idx: usize) -> usize {
        self.eq_spot_factor_idx(eq_idx)
    }

    /// Correlation / state index for equity CIR variance $v_{\mathrm{EQ}, k}$ (`None` if `eq[eq_idx]` is `Bs`).
    #[inline]
    pub fn eq_var_factor_idx(&self, eq_idx: usize) -> Option<usize> {
        debug_assert!(eq_idx < self.eq.len());
        if !self.eq[eq_idx].is_heston() {
            return None;
        }
        let prior = self.eq[..eq_idx].iter().filter(|c| c.is_heston()).count();
        Some(self.ir.len() + self.fx.len() + self.num_fx_heston() + self.eq.len() + prior)
    }

    /// State index for equity CIR variance $v_{\mathrm{EQ}, k}$.
    #[inline]
    pub fn eq_var_state_idx(&self, eq_idx: usize) -> Option<usize> {
        self.eq_var_factor_idx(eq_idx)
    }

    /// Initial state vector $X(0)$ at $t = 0$.
    pub fn initial_state(&self) -> Vec<T> {
        let mut x0 = vec![T::zero(); self.state_dim()];
        for (j, fx_comp) in self.fx.iter().enumerate() {
            x0[self.fx_spot_state_idx(j)] = fx_comp.spot0().ln();
            if let CamFxComponent::Heston(h) = fx_comp {
                x0[self.fx_var_state_idx(j).unwrap()] = h.v0();
            }
        }
        for (k, eq_comp) in self.eq.iter().enumerate() {
            x0[self.eq_spot_state_idx(k)] = eq_comp.spot0().ln();
            if let CamEqComponent::Heston(h) = eq_comp {
                x0[self.eq_var_state_idx(k).unwrap()] = h.v0();
            }
        }
        x0
    }

    /// Evaluates the domestic LGM numeraire $N_0(t, z_0(t))$ from `state`.
    pub fn domestic_numeraire(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        t: f64,
        state: &[T],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                state.len() == self.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            cpos(dom_curve.discount_factor(t), "domestic discount factor > 0")?;
            let val = self.ir[0].try_numeraire(dom_curve, t, state[self.ir_state_idx(0)])?;
            cpos(val, "domestic numeraire")
        })
    }

    /// Evaluates the conditional zero-coupon bond $P_c(t, T; z_c(t))$ from `state`.
    pub fn discount_bond(
        &self,
        ccy: usize,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        state: &[T],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            req(
                ccy < self.num_currencies(),
                CrossAssetError::InvalidCurrencyIndex {
                    index: ccy,
                    count: self.num_currencies(),
                },
            )?;
            req(
                state.len() == self.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            cpos(curve.discount_factor(t), "discount factor P(0, t) > 0")?;
            cpos(curve.discount_factor(big_t), "discount factor P(0, T) > 0")?;
            let val =
                self.ir[ccy].try_discount_bond(curve, t, big_t, state[self.ir_state_idx(ccy)])?;
            cpos(val, "conditional discount bond")
        })
    }

    /// Reconstructs FX spot $X_j(t) = e^{x_j(t)}$ from `state`.
    #[inline]
    pub fn fx_spot(&self, fx_idx: usize, state: &[T]) -> T {
        state[self.fx_spot_state_idx(fx_idx)].exp()
    }

    /// Reads FX CIR variance $v_{\mathrm{FX}, j}(t)$ from `state` (`None` if `Bs`).
    #[inline]
    pub fn fx_variance(&self, fx_idx: usize, state: &[T]) -> Option<T> {
        self.fx_var_state_idx(fx_idx).map(|idx| state[idx])
    }

    /// Reconstructs equity spot $S_k(t) = e^{s_k(t)}$ from `state`.
    #[inline]
    pub fn eq_spot(&self, eq_idx: usize, state: &[T]) -> T {
        state[self.eq_spot_state_idx(eq_idx)].exp()
    }

    /// Reads equity CIR variance $v_{\mathrm{EQ}, k}(t)$ from `state` (`None` if `Bs`).
    #[inline]
    pub fn eq_variance(&self, eq_idx: usize, state: &[T]) -> Option<T> {
        self.eq_var_state_idx(eq_idx).map(|idx| state[idx])
    }

    /// Instantaneous FX volatility $\sigma_{\mathrm{FX}, j}(t, v_j)$ for either BS or Heston FX.
    #[inline]
    pub fn fx_instantaneous_vol(&self, fx_idx: usize, t: f64, state: &[T]) -> T {
        match &self.fx[fx_idx] {
            CamFxComponent::Bs(b) => b.sigma(t),
            CamFxComponent::Heston(h) => {
                h.instantaneous_vol(t, state[self.fx_var_state_idx(fx_idx).unwrap()])
            }
        }
    }

    /// Instantaneous equity volatility $\sigma_{S, k}(t, v_k)$ for either BS or Heston equity.
    #[inline]
    pub fn eq_instantaneous_vol(&self, eq_idx: usize, t: f64, state: &[T]) -> T {
        match &self.eq[eq_idx] {
            CamEqComponent::Bs(b) => b.sigma(t),
            CamEqComponent::Heston(h) => {
                h.instantaneous_vol(t, state[self.eq_var_state_idx(eq_idx).unwrap()])
            }
        }
    }

    pub(crate) fn collect_all_knots(&self) -> Vec<f64> {
        let mut knots = Vec::new();
        for comp in &self.ir {
            knots.extend_from_slice(comp.knot_times());
        }
        for comp in &self.fx {
            knots.extend_from_slice(comp.knot_times());
        }
        for comp in &self.eq {
            knots.extend_from_slice(comp.knot_times());
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-13 * (1.0 + a.abs().max(b.abs())));
        knots
    }

    pub(crate) fn max_rate_scale(&self) -> f64 {
        let mut max_rate = 1.0_f64;
        for comp in &self.ir {
            for seg in &comp.segments {
                max_rate = max_rate
                    .max(seg.kappa.val().abs() * 2.0)
                    .max(seg.alpha_rate.val().abs() * 2.0);
            }
        }
        for comp in &self.fx {
            if let CamFxComponent::Heston(h) = comp {
                max_rate = max_rate.max(h.kappa().val().abs() * 2.0);
            }
        }
        for comp in &self.eq {
            if let CamEqComponent::Heston(h) = comp {
                max_rate = max_rate.max(h.kappa().val().abs() * 2.0);
            }
        }
        max_rate
    }

    /// Helper to set a symmetric correlation entry `corr[i][j] = corr[j][i] = rho`.
    #[inline]
    pub fn set_corr(corr: &mut [Vec<T>], i: usize, j: usize, rho: T) {
        corr[i][j] = rho;
        corr[j][i] = rho;
    }
}
