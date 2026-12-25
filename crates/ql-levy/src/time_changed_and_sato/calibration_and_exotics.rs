//! Joint Multi-Slice Surface IFT Calibration (`calibrate_tclp_surface_ift`,
//! `calibrate_sato_surface_ift`) with 8-Lane `F64x8` SIMD Levenberg–Marquardt,
//! Exact `Dual2<P>` Newton Optimality Polish, and Exact 2nd-Order Optimality IFT
//! Pullbacks ($\partial V_{\mathrm{exotic}} / \partial \sigma_{\mathrm{mkt}}(T_k, K_j)$).

pub use super::nig_and_sato::{
    BarrierBermudanKind, BarrierBermudanReport, BarrierBermudanSpec, ExerciseStyle,
    ForwardStartCliquetKind, ForwardStartCliquetReport, ForwardStartCliquetSpec,
    price_sato_aproj_arithmetic_asian, price_sato_bproj_barrier_bermudan,
    price_sato_forward_start_cliquet,
};
pub use super::tclp_cir::{
    price_tclp_ctmc_bproj_barrier_bermudan, price_tclp_forward_start_cliquet,
};
use super::{
    CgmyCir, CgmySato, CirClockParams, Cx, KouCir, MomentCertifiedCosConfig, NigCir, NigSato,
    NormalInverseGaussian, SatoProcess, TimeChangedLevy, TimeChangedSatoError, VgCir, VgSato,
    certified_cos_half_width, cholesky_solve, cos_coeff_put, lu_factor, lu_solve_transpose_vec,
    lu_solve_vec, try_cos_sato_price_strip_simd, try_cos_tclp_price_strip_simd,
};
use crate::{BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyModel, VarianceGamma};
use ql_ad::{Dual2, Real};
use ql_instruments::OptionType;
use ql_vol::{black76_greeks, implied_black_vol};

/// Single maturity slice of market implied-volatility quotes for joint multi-slice calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionSurfaceSlice {
    pub expiry: f64,
    pub rate: f64,
    pub div_yield: f64,
    pub strikes: Vec<f64>,
    pub implied_vols: Vec<f64>,
    pub option_types: Vec<OptionType>,
    pub weights: Option<Vec<f64>>,
}

/// Configuration for joint multi-slice vega-weighted damped LM + exact `Dual2` Newton polish + IFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceCalibrationConfig {
    pub cos_config: MomentCertifiedCosConfig,
    pub max_lm_iters: usize,
    pub max_newton_polish_iters: usize,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub vega_floor: f64,
    pub use_vega_weighting: bool,
    pub tikhonov_ridge: f64,
}

impl Default for SurfaceCalibrationConfig {
    fn default() -> Self {
        Self {
            cos_config: MomentCertifiedCosConfig {
                tail_tolerance: 1.0e-5,
                series_tolerance: 1.0e-12,
                min_terms: 192,
                max_terms: 2048,
                fixed_terms: Some(256),
                fang_oosterlee_floor_l: 12.0,
            },
            max_lm_iters: 100,
            max_newton_polish_iters: 12,
            grad_tol: 1.0e-11,
            step_tol: 1.0e-12,
            vega_floor: 1.0e-4,
            use_vega_weighting: true,
            tikhonov_ridge: 0.0,
        }
    }
}

/// Exact 2nd-order optimality Implicit Function Theorem (IFT) sensitivity operator:
/// $$G_\theta = J_P^\top W J_P + \sum_{m=1}^M w_m r_m \nabla^2_{\theta\theta} P_m(\theta^*) + \lambda_{\text{ridge}} I,
///   \qquad \frac{\partial \theta^*}{\partial \sigma_{\mathrm{mkt}}} = -G_\theta^{-1}\frac{\partial F}{\partial \sigma_{\mathrm{mkt}}}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceCalibrationIftSensitivity {
    pub param_names: Vec<&'static str>,
    pub params: Vec<f64>,
    pub hessian_g_theta: Vec<f64>,
    pub jac_f_sigma: Vec<f64>,
    pub dtheta_dsigma: Vec<f64>,
}

impl SurfaceCalibrationIftSensitivity {
    /// Reverse-mode VJP pullback mapping $\nabla_\theta V_{\text{exotic}} \in \mathbb{R}^P$
    /// to exact market implied-vol sensitivities $\partial V_{\text{exotic}}/\partial \sigma_{\mathrm{mkt}} \in \mathbb{R}^M$.
    pub fn vjp(&self, d_exotic_d_theta: &[f64]) -> Result<Vec<f64>, TimeChangedSatoError> {
        let p = self.params.len();
        if p == 0 || d_exotic_d_theta.len() != p {
            return Err(TimeChangedSatoError::InvalidInput(
                "VJP adjoint length must be non-empty and match calibrated parameter dimension",
            ));
        }
        let m = self.jac_f_sigma.len() / p;
        let (lu, piv) = lu_factor(&self.hessian_g_theta, p)?;
        let lambda = lu_solve_transpose_vec(&lu, &piv, d_exotic_d_theta, p);
        let mut out = vec![0.0_f64; m];
        for j in 0..m {
            let mut acc = 0.0_f64;
            for i in 0..p {
                acc += self.jac_f_sigma[i * m + j] * lambda[i];
            }
            out[j] = -acc;
        }
        Ok(out)
    }

    /// Forward-mode JVP pushforward mapping market implied-vol shifts $\delta \sigma_{\mathrm{mkt}}$
    /// to calibrated parameter shifts $\delta \theta^*$.
    pub fn jvp(&self, d_sigma: &[f64]) -> Result<Vec<f64>, TimeChangedSatoError> {
        let p = self.params.len();
        if p == 0 {
            return Err(TimeChangedSatoError::InvalidInput(
                "JVP requires non-empty calibrated parameter vector",
            ));
        }
        let m = self.jac_f_sigma.len() / p;
        if d_sigma.len() != m {
            return Err(TimeChangedSatoError::InvalidInput(
                "JVP quote tangent length must match total surface quotes",
            ));
        }
        let mut rhs = vec![0.0_f64; p];
        for i in 0..p {
            let mut acc = 0.0_f64;
            for j in 0..m {
                acc += self.jac_f_sigma[i * m + j] * d_sigma[j];
            }
            rhs[i] = -acc;
        }
        let (lu, piv) = lu_factor(&self.hessian_g_theta, p)?;
        Ok(lu_solve_vec(&lu, &piv, &rhs, p))
    }
}

/// Supported Carr–Wu `TimeChangedLevy` families for multi-slice IFT surface calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TclpCalibrationFamily {
    NigCir(NigCir<f64>),
    NigCirLeveraged(NigCir<f64>),
    VgCir(VgCir<f64>),
    VgCirLeveraged(VgCir<f64>),
    CgmyCir(CgmyCir<f64>),
    CgmyCirLeveraged(CgmyCir<f64>),
    KouCir(KouCir<f64>),
    KouCirLeveraged(KouCir<f64>),
    Heston(TimeChangedLevy<f64, BlackScholesLevy<f64>>),
}

/// Supported self-decomposable `SatoProcess` families for multi-slice IFT surface calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SatoCalibrationFamily {
    NigSato(NigSato<f64>),
    VgSato(VgSato<f64>),
    CgmySato(CgmySato<f64>),
}

/// Result of [`calibrate_tclp_surface_ift`].
#[derive(Clone, Debug, PartialEq)]
pub struct TclpSurfaceCalibrationReport {
    pub calibrated: TclpCalibrationFamily,
    pub objective: f64,
    pub rmse_price: f64,
    pub rmse_iv: f64,
    pub max_abs_iv_error: f64,
    pub grad_norm_inf: f64,
    pub lm_iterations: usize,
    pub newton_polish_iterations: usize,
    pub converged: bool,
    pub model_prices: Vec<f64>,
    pub market_prices: Vec<f64>,
    pub ift: SurfaceCalibrationIftSensitivity,
}

/// Result of [`calibrate_sato_surface_ift`].
#[derive(Clone, Debug, PartialEq)]
pub struct SatoSurfaceCalibrationReport {
    pub calibrated: SatoCalibrationFamily,
    pub objective: f64,
    pub rmse_price: f64,
    pub rmse_iv: f64,
    pub max_abs_iv_error: f64,
    pub grad_norm_inf: f64,
    pub lm_iterations: usize,
    pub newton_polish_iterations: usize,
    pub converged: bool,
    pub model_prices: Vec<f64>,
    pub market_prices: Vec<f64>,
    pub ift: SurfaceCalibrationIftSensitivity,
}

#[derive(Clone, Debug)]
struct FlattenedMarketQuotes {
    market_prices: Vec<f64>,
    vegas: Vec<f64>,
    weights: Vec<f64>,
    dweight_dsigma: Vec<f64>,
    slice_offsets: Vec<usize>,
    max_expiry: f64,
}

fn flatten_surface_quotes(
    spot: f64,
    slices: &[OptionSurfaceSlice],
    cfg: &SurfaceCalibrationConfig,
) -> Result<FlattenedMarketQuotes, TimeChangedSatoError> {
    cfg.cos_config.validate()?;
    if !spot.is_finite() || spot <= 0.0 || slices.is_empty() {
        return Err(TimeChangedSatoError::InvalidInput(
            "surface calibration requires finite spot > 0 and at least one slice",
        ));
    }
    if !cfg.vega_floor.is_finite()
        || cfg.vega_floor <= 0.0
        || !cfg.tikhonov_ridge.is_finite()
        || cfg.tikhonov_ridge < 0.0
    {
        return Err(TimeChangedSatoError::InvalidInput(
            "invalid calibration vega_floor or tikhonov_ridge",
        ));
    }
    let (mut market_prices, mut vegas, mut weights, mut dweight_dsigma) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut slice_offsets = Vec::with_capacity(slices.len());
    let mut max_expiry = 0.0_f64;

    for slice in slices {
        if !slice.expiry.is_finite()
            || slice.expiry <= 0.0
            || !slice.rate.is_finite()
            || !slice.div_yield.is_finite()
        {
            return Err(TimeChangedSatoError::InvalidInput(
                "each slice requires finite expiry > 0, rate, and div_yield",
            ));
        }
        let m = slice.strikes.len();
        if m == 0 || slice.implied_vols.len() != m || slice.option_types.len() != m {
            return Err(TimeChangedSatoError::InvalidInput(
                "slice strikes, implied_vols, and option_types must be non-empty and equal length",
            ));
        }
        if let Some(ws) = &slice.weights
            && (ws.len() != m || ws.iter().any(|&w| !w.is_finite() || w < 0.0))
        {
            return Err(TimeChangedSatoError::InvalidInput(
                "slice weights must match strike count and be finite and >= 0",
            ));
        }
        max_expiry = max_expiry.max(slice.expiry);
        slice_offsets.push(market_prices.len());
        let fwd = spot * ((slice.rate - slice.div_yield) * slice.expiry).exp();
        let df = (-slice.rate * slice.expiry).exp();
        let vf2 = cfg.vega_floor * cfg.vega_floor;
        for j in 0..m {
            let (k, iv, is_call) = (
                slice.strikes[j],
                slice.implied_vols[j],
                slice.option_types[j].is_call(),
            );
            if !k.is_finite() || k <= 0.0 || !iv.is_finite() || iv <= 0.0 {
                return Err(TimeChangedSatoError::InvalidInput(
                    "strikes and implied vols must be finite and strictly positive",
                ));
            }
            let alpha_w = slice.weights.as_ref().map_or(1.0, |ws| ws[j]);
            let (p, _, _, vega, _, _, _, volga) =
                black76_greeks(fwd, k, iv, slice.expiry, df, is_call);
            if !p.is_finite() || !vega.is_finite() || !volga.is_finite() {
                return Err(TimeChangedSatoError::NumericalFailure(
                    "non-finite Black-76 quote price or Greeks",
                ));
            }
            let (w_m, dw_ds) = if cfg.use_vega_weighting {
                let denom = vega * vega + vf2;
                (
                    alpha_w / denom,
                    -2.0 * alpha_w * vega * volga / (denom * denom),
                )
            } else {
                (alpha_w, 0.0)
            };
            market_prices.push(p);
            vegas.push(vega);
            weights.push(w_m);
            dweight_dsigma.push(dw_ds);
        }
    }
    Ok(FlattenedMarketQuotes {
        market_prices,
        vegas,
        weights,
        dweight_dsigma,
        slice_offsets,
        max_expiry,
    })
}

#[inline]
fn sig_to_box(z: f64, lo: f64, hi: f64) -> f64 {
    let s = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    };
    lo + (hi - lo) * s
}

#[inline]
fn box_to_sig(x: f64, lo: f64, hi: f64) -> f64 {
    let u = ((x - lo) / (hi - lo)).clamp(1e-7, 1.0 - 1e-7);
    (u / (1.0 - u)).ln()
}

#[allow(clippy::too_many_arguments)]
fn cos_price_mixed_strip<T: Real, F>(
    spot: T,
    strikes: &[T],
    option_types: &[OptionType],
    rate: T,
    div_yield: T,
    expiry: T,
    cumulants: (T, T, T),
    cfg: &MomentCertifiedCosConfig,
    cf_eval: F,
) -> Result<Vec<T>, TimeChangedSatoError>
where
    F: Fn(T) -> Result<(T, T), TimeChangedSatoError>,
{
    let (c1, c2, c4) = cumulants;
    if ![c1, c2, c4].iter().all(|x| x.all_lanes_finite()) || c2.val() <= 1e-18 {
        return Err(TimeChangedSatoError::InvalidModel(
            "invalid COS cumulants during Dual2 evaluation",
        ));
    }
    let (_, width) = certified_cos_half_width(c2, c4, cfg);
    let (mut a, mut b) = (T::zero(), T::zero());
    for &k in strikes {
        let center = (spot / k).ln() + c1;
        a = a.min_val(center - width);
        b = b.max_val(center + width);
    }
    let w = b - a;
    let n_terms = cfg.fixed_terms.unwrap_or(256);
    let mut terms = Vec::with_capacity(n_terms);
    for n in 0..n_terms {
        let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
        let (pr, pi) = cf_eval(u)?;
        let cw = cos_coeff_put(a, b, n, u) * if n == 0 { 0.5 } else { 1.0 };
        terms.push((u, pr * cw, pi * cw));
    }
    let df_r = (-rate * expiry).exp();
    let spot_df_q = spot * (-div_yield * expiry).exp();
    let mut prices = Vec::with_capacity(strikes.len());
    for (&k, &opt_type) in strikes.iter().zip(option_types.iter()) {
        let x0 = (spot / k).ln();
        let delta = T::from_f64(std::f64::consts::PI) * (x0 - a) / w;
        let (d_re, d_im) = (delta.cos(), delta.sin());
        let (mut ph_re, mut ph_im, mut sum) = (T::one(), T::zero(), T::zero());
        for (n, &(u, cr, ci)) in terms.iter().enumerate() {
            if n != 0 {
                if n % 64 == 0 {
                    let phase = u * (x0 - a);
                    ph_re = phase.cos();
                    ph_im = phase.sin();
                } else {
                    let next_re = ph_re * d_re - ph_im * d_im;
                    ph_im = ph_re * d_im + ph_im * d_re;
                    ph_re = next_re;
                }
            }
            sum += cr * ph_re - ci * ph_im;
        }
        let put = k * df_r * sum;
        let price = if opt_type.is_call() {
            put + spot_df_q - k * df_r
        } else {
            put
        };
        if !price.all_lanes_finite() {
            return Err(TimeChangedSatoError::NumericalFailure(
                "non-finite Dual2 COS price",
            ));
        }
        prices.push(price);
    }
    Ok(prices)
}

struct CalibrationCoreResult<const P: usize> {
    theta: [f64; P],
    objective: f64,
    rmse_price: f64,
    rmse_iv: f64,
    max_iv_err: f64,
    grad_norm_inf: f64,
    lm_iters: usize,
    newton_iters: usize,
    converged: bool,
    model_prices: Vec<f64>,
    ift: SurfaceCalibrationIftSensitivity,
}

#[allow(clippy::too_many_arguments)]
fn run_surface_lm_and_ift<const P: usize, FPrimal, FDual2, FToTheta, FFromTheta, FValid>(
    spot: f64,
    slices: &[OptionSurfaceSlice],
    flat: &FlattenedMarketQuotes,
    cfg: &SurfaceCalibrationConfig,
    param_names: [&'static str; P],
    theta_init: [f64; P],
    z_to_theta: FToTheta,
    theta_to_z: FFromTheta,
    is_valid_theta: FValid,
    eval_primal_simd: FPrimal,
    eval_dual2: FDual2,
) -> Result<CalibrationCoreResult<P>, TimeChangedSatoError>
where
    FPrimal: Fn(&[f64; P]) -> Result<Vec<f64>, TimeChangedSatoError>,
    FDual2: Fn(&[Dual2<P>; P]) -> Result<Vec<Dual2<P>>, TimeChangedSatoError>,
    FToTheta: Fn(&[f64; P]) -> [f64; P],
    FFromTheta: Fn(&[f64; P]) -> [f64; P],
    FValid: Fn(&[f64; P]) -> bool,
{
    let m_total = flat.market_prices.len();
    let ridge = cfg.tikhonov_ridge;
    let objective_of = |prices: &[f64], theta: &[f64; P]| -> f64 {
        let mut obj = 0.0_f64;
        for m in 0..m_total {
            let r = prices[m] - flat.market_prices[m];
            obj += 0.5 * flat.weights[m] * r * r;
        }
        if ridge > 0.0 {
            for i in 0..P {
                let d = theta[i] - theta_init[i];
                obj += 0.5 * ridge * d * d;
            }
        }
        obj
    };

    // Stage 1: Damped Levenberg-Marquardt in unconstrained z-coordinates via 8-lane SIMD COS.
    let mut z = theta_to_z(&theta_init);
    let mut theta = z_to_theta(&z);
    let mut prices = eval_primal_simd(&theta)?;
    let mut obj = objective_of(&prices, &theta);
    let mut lambda_lm = 1.0e-3_f64;
    let mut lm_iters = 0usize;

    for iter in 0..cfg.max_lm_iters {
        lm_iters = iter + 1;
        let mut j_z = vec![0.0_f64; m_total * P];
        let mut dtheta_dz = [[0.0_f64; P]; P];
        let h_z = 1.0e-5_f64;
        for col in 0..P {
            let (mut zp, mut zm) = (z, z);
            zp[col] += h_z;
            zm[col] -= h_z;
            let (tp, tm) = (z_to_theta(&zp), z_to_theta(&zm));
            let (pp, pm) = (eval_primal_simd(&tp)?, eval_primal_simd(&tm)?);
            let inv_2h = 0.5 / h_z;
            for m in 0..m_total {
                j_z[m * P + col] = (pp[m] - pm[m]) * inv_2h;
            }
            for i in 0..P {
                dtheta_dz[i][col] = (tp[i] - tm[i]) * inv_2h;
            }
        }
        let (mut h_mat, mut g_vec) = (vec![0.0_f64; P * P], vec![0.0_f64; P]);
        for m in 0..m_total {
            let (w_m, r_m) = (flat.weights[m], prices[m] - flat.market_prices[m]);
            for i in 0..P {
                let ji = j_z[m * P + i];
                g_vec[i] += w_m * r_m * ji;
                for j in 0..P {
                    h_mat[i * P + j] += w_m * ji * j_z[m * P + j];
                }
            }
        }
        if ridge > 0.0 {
            for k in 0..P {
                let dk = theta[k] - theta_init[k];
                for i in 0..P {
                    g_vec[i] += ridge * dk * dtheta_dz[k][i];
                    for j in 0..P {
                        h_mat[i * P + j] += ridge * dtheta_dz[k][i] * dtheta_dz[k][j];
                    }
                }
            }
        }
        if g_vec.iter().fold(0.0_f64, |a, &b| a.max(b.abs())) < cfg.grad_tol {
            break;
        }
        let (mut accepted, mut max_step) = (false, 0.0_f64);
        for _ in 0..16 {
            let mut a_damp = h_mat.clone();
            for i in 0..P {
                a_damp[i * P + i] += lambda_lm * a_damp[i * P + i].max(1e-8);
            }
            let neg_g: Vec<f64> = g_vec.iter().map(|&v| -v).collect();
            if let Some(dz) = cholesky_solve(&a_damp, &neg_g, P) {
                let mut z_cand = z;
                let mut step_norm = 0.0_f64;
                for i in 0..P {
                    let s = dz[i].clamp(-2.5, 2.5);
                    z_cand[i] += s;
                    step_norm = step_norm.max(s.abs());
                }
                let t_cand = z_to_theta(&z_cand);
                if is_valid_theta(&t_cand)
                    && let Ok(p_cand) = eval_primal_simd(&t_cand)
                {
                    let obj_cand = objective_of(&p_cand, &t_cand);
                    if obj_cand < obj {
                        z = z_cand;
                        theta = t_cand;
                        prices = p_cand;
                        obj = obj_cand;
                        lambda_lm = (lambda_lm * 0.3).max(1e-12);
                        max_step = step_norm;
                        accepted = true;
                        break;
                    }
                }
            }
            lambda_lm = (lambda_lm * 5.0).min(1e12);
        }
        if !accepted || max_step < cfg.step_tol {
            break;
        }
    }

    // Stage 2: Exact Dual2<P> damped Newton polish in physical parameter space.
    let assemble_dual2 = |th: &[f64; P]| {
        let th_d2: [Dual2<P>; P] = core::array::from_fn(|i| Dual2::variable(th[i], i));
        let p_d2 = eval_dual2(&th_d2)?;
        let (mut p_val, mut grad, mut hess, mut jac_f_sigma) = (
            Vec::with_capacity(m_total),
            vec![0.0_f64; P],
            vec![0.0_f64; P * P],
            vec![0.0_f64; P * m_total],
        );
        let mut cur_obj = 0.0_f64;
        for m in 0..m_total {
            let pm = p_d2[m];
            let r_m = pm.val - flat.market_prices[m];
            let w_m = flat.weights[m];
            let coeff_s = -w_m * flat.vegas[m] + flat.dweight_dsigma[m] * r_m;
            cur_obj += 0.5 * w_m * r_m * r_m;
            p_val.push(pm.val);
            for i in 0..P {
                let d1_i = pm.d1[i];
                grad[i] += w_m * r_m * d1_i;
                jac_f_sigma[i * m_total + m] = coeff_s * d1_i;
                for j in 0..P {
                    hess[i * P + j] += w_m * (d1_i * pm.d1[j] + r_m * pm.d2[i][j]);
                }
            }
        }
        if ridge > 0.0 {
            for i in 0..P {
                let d = th[i] - theta_init[i];
                cur_obj += 0.5 * ridge * d * d;
                grad[i] += ridge * d;
                hess[i * P + i] += ridge;
            }
        }
        Ok::<_, TimeChangedSatoError>((cur_obj, p_val, grad, hess, jac_f_sigma))
    };

    let mut newton_iters = 0usize;
    let (mut cur_obj, mut cur_prices, mut grad, mut hess, mut jac_f_sigma) =
        assemble_dual2(&theta)?;
    for iter in 0..cfg.max_newton_polish_iters {
        let g_inf = grad.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        if g_inf <= cfg.grad_tol {
            break;
        }
        newton_iters = iter + 1;
        let neg_g: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let mut step_opt = cholesky_solve(&hess, &neg_g, P);
        if step_opt.is_none() {
            let mut shift = 1e-8_f64;
            for _ in 0..10 {
                let mut h_reg = hess.clone();
                for i in 0..P {
                    h_reg[i * P + i] += shift * h_reg[i * P + i].abs().max(1.0);
                }
                if let Some(s) = cholesky_solve(&h_reg, &neg_g, P) {
                    step_opt = Some(s);
                    break;
                }
                shift *= 10.0;
            }
        }
        let Some(d_th) = step_opt else { break };
        let (mut alpha_ls, mut moved) = (1.0_f64, false);
        for _ in 0..18 {
            let mut th_cand = theta;
            for i in 0..P {
                th_cand[i] += alpha_ls * d_th[i];
            }
            if is_valid_theta(&th_cand)
                && let Ok(res) = assemble_dual2(&th_cand)
            {
                let cand_g = res.2.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
                if res.0 <= cur_obj + 1e-15 * cur_obj.abs() || cand_g < g_inf {
                    theta = th_cand;
                    cur_obj = res.0;
                    cur_prices = res.1;
                    grad = res.2;
                    hess = res.3;
                    jac_f_sigma = res.4;
                    moved = true;
                    break;
                }
            }
            alpha_ls *= 0.5;
        }
        if !moved {
            break;
        }
    }

    let grad_norm_inf = grad.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let (lu, piv) = lu_factor(&hess, P)?;
    let mut dtheta_dsigma = vec![0.0_f64; P * m_total];
    for m in 0..m_total {
        let rhs: Vec<f64> = (0..P).map(|i| -jac_f_sigma[i * m_total + m]).collect();
        let col = lu_solve_vec(&lu, &piv, &rhs, P);
        for i in 0..P {
            dtheta_dsigma[i * m_total + m] = col[i];
        }
    }

    let (mut sq_price, mut sq_iv, mut max_iv_err) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (s_idx, slice) in slices.iter().enumerate() {
        let base_off = flat.slice_offsets[s_idx];
        let fwd = spot * ((slice.rate - slice.div_yield) * slice.expiry).exp();
        let df = (-slice.rate * slice.expiry).exp();
        for j in 0..slice.strikes.len() {
            let idx = base_off + j;
            let dp = cur_prices[idx] - flat.market_prices[idx];
            sq_price += dp * dp;
            let iv_mod = implied_black_vol(
                fwd,
                slice.strikes[j],
                slice.expiry,
                (cur_prices[idx] / df).max(0.0),
                slice.option_types[j].is_call(),
            )
            .unwrap_or_else(|_| (slice.implied_vols[j] + dp / flat.vegas[idx].max(1e-8)).max(1e-6));
            let div = (iv_mod - slice.implied_vols[j]).abs();
            sq_iv += div * div;
            max_iv_err = max_iv_err.max(div);
        }
    }
    Ok(CalibrationCoreResult {
        theta,
        objective: cur_obj,
        rmse_price: (sq_price / m_total as f64).sqrt(),
        rmse_iv: (sq_iv / m_total as f64).sqrt(),
        max_iv_err,
        grad_norm_inf,
        lm_iters,
        newton_iters,
        converged: grad_norm_inf <= cfg.grad_tol.max(1e-7),
        model_prices: cur_prices,
        ift: SurfaceCalibrationIftSensitivity {
            param_names: param_names.to_vec(),
            params: theta.to_vec(),
            hessian_g_theta: hess,
            jac_f_sigma,
            dtheta_dsigma,
        },
    })
}

fn eval_tclp_slices_simd<L: LevyModel<f64>>(
    model: &TimeChangedLevy<f64, L>,
    spot: f64,
    slices: &[OptionSurfaceSlice],
    cos_cfg: &MomentCertifiedCosConfig,
) -> Result<Vec<f64>, TimeChangedSatoError> {
    let mut all = Vec::new();
    for slice in slices {
        let (p, _) = try_cos_tclp_price_strip_simd(
            model,
            spot,
            &slice.strikes,
            &slice.option_types,
            slice.rate,
            slice.div_yield,
            slice.expiry,
            cos_cfg,
        )?;
        all.extend(p);
    }
    Ok(all)
}

fn eval_tclp_slices_dual2<const P: usize, L: LevyModel<Dual2<P>>>(
    model: &TimeChangedLevy<Dual2<P>, L>,
    spot: f64,
    slices: &[OptionSurfaceSlice],
    cos_cfg: &MomentCertifiedCosConfig,
) -> Result<Vec<Dual2<P>>, TimeChangedSatoError> {
    model.validate_domain()?;
    let omega_base = model.base.martingale_compensator();
    let spot_d = Dual2::from_value(spot);
    let mut all = Vec::new();
    for slice in slices {
        let (r, q, t) = (
            Dual2::from_value(slice.rate),
            Dual2::from_value(slice.div_yield),
            Dual2::from_value(slice.expiry),
        );
        let strikes: Vec<Dual2<P>> = slice
            .strikes
            .iter()
            .map(|&k| Dual2::from_value(k))
            .collect();
        let (c1, c2, _, c4) = model.cumulants(r, q, t)?;
        let carry_t = (r - q) * t;
        all.extend(cos_price_mixed_strip(
            spot_d,
            &strikes,
            &slice.option_types,
            r,
            q,
            t,
            (c1, c2, c4),
            cos_cfg,
            |u| {
                let (a_cir, b_cir) =
                    model.riccati_ab_shifted_unchecked(u, Dual2::zero(), t, omega_base)?;
                let val = Cx::new(
                    a_cir.re + b_cir.re * model.clock.v0,
                    u * carry_t + a_cir.im + b_cir.im * model.clock.v0,
                )
                .exp();
                Ok((val.re, val.im))
            },
        )?);
    }
    Ok(all)
}

fn eval_sato_slices_simd<L: LevyModel<f64>>(
    model: &SatoProcess<f64, L>,
    spot: f64,
    slices: &[OptionSurfaceSlice],
    cos_cfg: &MomentCertifiedCosConfig,
) -> Result<Vec<f64>, TimeChangedSatoError> {
    let mut all = Vec::new();
    for slice in slices {
        let (p, _) = try_cos_sato_price_strip_simd(
            model,
            spot,
            &slice.strikes,
            &slice.option_types,
            slice.rate,
            slice.div_yield,
            slice.expiry,
            cos_cfg,
        )?;
        all.extend(p);
    }
    Ok(all)
}

fn eval_sato_slices_dual2<const P: usize, L: LevyModel<Dual2<P>>>(
    model: &SatoProcess<Dual2<P>, L>,
    spot: f64,
    slices: &[OptionSurfaceSlice],
    cos_cfg: &MomentCertifiedCosConfig,
) -> Result<Vec<Dual2<P>>, TimeChangedSatoError> {
    let spot_d = Dual2::from_value(spot);
    let mut all = Vec::new();
    for slice in slices {
        let (r, q, t) = (
            Dual2::from_value(slice.rate),
            Dual2::from_value(slice.div_yield),
            Dual2::from_value(slice.expiry),
        );
        model.validate_at_expiry(t)?;
        let strikes: Vec<Dual2<P>> = slice
            .strikes
            .iter()
            .map(|&k| Dual2::from_value(k))
            .collect();
        let (c1, c2, _, c4) = model.cumulants(r, q, t)?;
        let s = model.time_scale(t);
        let omega = -model.base.char_exponent_shifted(Dual2::zero(), s).0;
        let drift = (r - q) * t + omega;
        all.extend(cos_price_mixed_strip(
            spot_d,
            &strikes,
            &slice.option_types,
            r,
            q,
            t,
            (c1, c2, c4),
            cos_cfg,
            |u| {
                let (re_psi, im_psi) = model.base.char_exponent(s * u);
                let amp = re_psi.exp();
                let ph = im_psi + u * drift;
                Ok((amp * ph.cos(), amp * ph.sin()))
            },
        )?);
    }
    Ok(all)
}

/// Apply independent box-sigmoid mapping over `N` coordinates.
fn box_forward<const N: usize>(z: &[f64; N], bounds: [(f64, f64); N]) -> [f64; N] {
    core::array::from_fn(|i| sig_to_box(z[i], bounds[i].0, bounds[i].1))
}

fn box_inverse<const N: usize>(th: &[f64; N], bounds: [(f64, f64); N]) -> [f64; N] {
    core::array::from_fn(|i| box_to_sig(th[i], bounds[i].0, bounds[i].1))
}

fn nig_ab_from_z(z0: f64, z1: f64, s_max: f64) -> (f64, f64) {
    let mp = sig_to_box(z0, 0.2, 80.0);
    let mm = sig_to_box(z1, 0.2, 80.0);
    (0.5 * (mp + mm + s_max), 0.5 * (mm - mp - s_max))
}

fn nig_z_from_ab(alpha: f64, beta: f64, s_max: f64) -> (f64, f64) {
    (
        box_to_sig((alpha - beta - s_max).max(0.25), 0.2, 80.0),
        box_to_sig((alpha + beta).max(0.25), 0.2, 80.0),
    )
}

fn vg_theta_bounds(sigma: f64, nu: f64, s_max: f64) -> (f64, f64) {
    let hi = ((1.0 / nu - 0.5 * sigma * sigma * s_max * s_max) / s_max - 0.05).min(2.0);
    ((-3.0_f64).min(hi - 0.5), hi)
}

fn make_tclp_report<const P: usize>(
    calibrated: TclpCalibrationFamily,
    r: CalibrationCoreResult<P>,
    market_prices: Vec<f64>,
) -> TclpSurfaceCalibrationReport {
    TclpSurfaceCalibrationReport {
        calibrated,
        objective: r.objective,
        rmse_price: r.rmse_price,
        rmse_iv: r.rmse_iv,
        max_abs_iv_error: r.max_iv_err,
        grad_norm_inf: r.grad_norm_inf,
        lm_iterations: r.lm_iters,
        newton_polish_iterations: r.newton_iters,
        converged: r.converged,
        model_prices: r.model_prices,
        market_prices,
        ift: r.ift,
    }
}

fn make_sato_report<const P: usize>(
    calibrated: SatoCalibrationFamily,
    r: CalibrationCoreResult<P>,
    market_prices: Vec<f64>,
) -> SatoSurfaceCalibrationReport {
    SatoSurfaceCalibrationReport {
        calibrated,
        objective: r.objective,
        rmse_price: r.rmse_price,
        rmse_iv: r.rmse_iv,
        max_abs_iv_error: r.max_iv_err,
        grad_norm_inf: r.grad_norm_inf,
        lm_iterations: r.lm_iters,
        newton_polish_iterations: r.newton_iters,
        converged: r.converged,
        model_prices: r.model_prices,
        market_prices,
        ift: r.ift,
    }
}

/// Calibrate a Carr–Wu [`TimeChangedLevy`] model (`NIG-CIR`, `VG-CIR`, `CGMY-CIR`, `Kou-CIR`,
/// or leveraged `Heston`) across multiple maturity slices $(T_k, K_{k, j})$ via vega-weighted
/// 8-lane `F64x8` SIMD damped Levenberg–Marquardt, exact `Dual2<P>` Newton polish, and exact
/// 2nd-order optimality Implicit Function Theorem sensitivities.
pub fn calibrate_tclp_surface_ift(
    spot: f64,
    slices: &[OptionSurfaceSlice],
    family: &TclpCalibrationFamily,
    cfg: &SurfaceCalibrationConfig,
) -> Result<TclpSurfaceCalibrationReport, TimeChangedSatoError> {
    let flat = flatten_surface_quotes(spot, slices, cfg)?;
    let cos_cfg = &cfg.cos_config;

    match *family {
        TclpCalibrationFamily::Heston(init) => {
            init.validate_domain()?;
            let bounds = [
                (1e-4, 2.0),
                (0.05, 25.0),
                (1e-4, 2.0),
                (1e-4, 4.0),
                (-0.99, 0.99),
            ];
            let th0 = [
                init.clock.v0,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
                init.rho,
            ];
            let mk = |th: &[f64; 5]| TimeChangedLevy::heston(th[0], th[1], th[2], th[3], th[4]);
            let r = run_surface_lm_and_ift::<5, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["v0", "kappa", "theta", "xi", "rho"],
                th0,
                |z| box_forward(z, bounds),
                |th| box_inverse(th, bounds),
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::heston(th[0], th[1], th[2], th[3], th[4]);
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::Heston(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::NigCir(init) => {
            init.validate_domain()?;
            let (v0_f, sig_f) = (init.clock.v0, init.base.sigma);
            let th0 = [
                init.base.alpha,
                init.base.beta,
                init.base.delta,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
            ];
            let tail_b = [(1e-3, 15.0), (0.05, 25.0), (0.05, 10.0), (1e-4, 5.0)];
            let mk = |th: &[f64; 6]| {
                TimeChangedLevy::unleveraged(
                    NormalInverseGaussian::new(th[0], th[1], th[2], sig_f),
                    CirClockParams::new(v0_f, th[3], th[4], th[5]),
                )
            };
            let r = run_surface_lm_and_ift::<6, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["alpha", "beta", "delta", "kappa", "theta", "xi"],
                th0,
                |z| {
                    let (a, b) = nig_ab_from_z(z[0], z[1], 1.0);
                    let t = box_forward(&[z[2], z[3], z[4], z[5]], tail_b);
                    [a, b, t[0], t[1], t[2], t[3]]
                },
                |th| {
                    let (z0, z1) = nig_z_from_ab(th[0], th[1], 1.0);
                    let t = box_inverse(&[th[2], th[3], th[4], th[5]], tail_b);
                    [z0, z1, t[0], t[1], t[2], t[3]]
                },
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::unleveraged(
                        NormalInverseGaussian::new(th[0], th[1], th[2], Dual2::from_value(sig_f)),
                        CirClockParams::new(Dual2::from_value(v0_f), th[3], th[4], th[5]),
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::NigCir(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::NigCirLeveraged(init) => {
            init.validate_domain()?;
            let (v0_f, sig_f) = (init.clock.v0, init.base.sigma);
            let th0 = [
                init.base.alpha,
                init.base.beta,
                init.base.delta,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
                init.sigma_diff,
                init.rho,
            ];
            let tail_b = [
                (1e-3, 15.0),
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
                (1e-4, 2.0),
                (-0.98, 0.98),
            ];
            let mk = |th: &[f64; 8]| {
                TimeChangedLevy::new(
                    NormalInverseGaussian::new(th[0], th[1], th[2], sig_f),
                    CirClockParams::new(v0_f, th[3], th[4], th[5]),
                    th[6],
                    th[7],
                )
            };
            let r = run_surface_lm_and_ift::<8, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                [
                    "alpha",
                    "beta",
                    "delta",
                    "kappa",
                    "theta",
                    "xi",
                    "sigma_diff",
                    "rho",
                ],
                th0,
                |z| {
                    let (a, b) = nig_ab_from_z(z[0], z[1], 1.0);
                    let t = box_forward(&[z[2], z[3], z[4], z[5], z[6], z[7]], tail_b);
                    [a, b, t[0], t[1], t[2], t[3], t[4], t[5]]
                },
                |th| {
                    let (z0, z1) = nig_z_from_ab(th[0], th[1], 1.0);
                    let t = box_inverse(&[th[2], th[3], th[4], th[5], th[6], th[7]], tail_b);
                    [z0, z1, t[0], t[1], t[2], t[3], t[4], t[5]]
                },
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::new(
                        NormalInverseGaussian::new(th[0], th[1], th[2], Dual2::from_value(sig_f)),
                        CirClockParams::new(Dual2::from_value(v0_f), th[3], th[4], th[5]),
                        th[6],
                        th[7],
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::NigCirLeveraged(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::VgCir(init) => {
            init.validate_domain()?;
            let v0_f = init.clock.v0;
            let th0 = [
                init.base.sigma,
                init.base.nu,
                init.base.theta,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
            ];
            let cir_b = [(0.05, 25.0), (0.05, 10.0), (1e-4, 5.0)];
            let mk = |th: &[f64; 6]| {
                TimeChangedLevy::unleveraged(
                    VarianceGamma {
                        sigma: th[0],
                        nu: th[1],
                        theta: th[2],
                    },
                    CirClockParams::new(v0_f, th[3], th[4], th[5]),
                )
            };
            let r = run_surface_lm_and_ift::<6, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["sigma", "nu", "theta_vg", "kappa", "theta_cir", "xi"],
                th0,
                |z| {
                    let (s, n) = (sig_to_box(z[0], 1e-3, 1.5), sig_to_box(z[1], 1e-3, 3.0));
                    let (lo, hi) = vg_theta_bounds(s, n, 1.0);
                    let c = box_forward(&[z[3], z[4], z[5]], cir_b);
                    [s, n, sig_to_box(z[2], lo, hi), c[0], c[1], c[2]]
                },
                |th| {
                    let (lo, hi) = vg_theta_bounds(th[0], th[1], 1.0);
                    let c = box_inverse(&[th[3], th[4], th[5]], cir_b);
                    [
                        box_to_sig(th[0], 1e-3, 1.5),
                        box_to_sig(th[1], 1e-3, 3.0),
                        box_to_sig(th[2], lo, hi),
                        c[0],
                        c[1],
                        c[2],
                    ]
                },
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::unleveraged(
                        VarianceGamma {
                            sigma: th[0],
                            nu: th[1],
                            theta: th[2],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[3], th[4], th[5]),
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::VgCir(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::VgCirLeveraged(init) => {
            init.validate_domain()?;
            let v0_f = init.clock.v0;
            let th0 = [
                init.base.sigma,
                init.base.nu,
                init.base.theta,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
                init.sigma_diff,
                init.rho,
            ];
            let cir_b = [
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
                (1e-4, 2.0),
                (-0.98, 0.98),
            ];
            let mk = |th: &[f64; 8]| {
                TimeChangedLevy::new(
                    VarianceGamma {
                        sigma: th[0],
                        nu: th[1],
                        theta: th[2],
                    },
                    CirClockParams::new(v0_f, th[3], th[4], th[5]),
                    th[6],
                    th[7],
                )
            };
            let r = run_surface_lm_and_ift::<8, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                [
                    "sigma",
                    "nu",
                    "theta_vg",
                    "kappa",
                    "theta_cir",
                    "xi",
                    "sigma_diff",
                    "rho",
                ],
                th0,
                |z| {
                    let (s, n) = (sig_to_box(z[0], 1e-3, 1.5), sig_to_box(z[1], 1e-3, 3.0));
                    let (lo, hi) = vg_theta_bounds(s, n, 1.0);
                    let c = box_forward(&[z[3], z[4], z[5], z[6], z[7]], cir_b);
                    [s, n, sig_to_box(z[2], lo, hi), c[0], c[1], c[2], c[3], c[4]]
                },
                |th| {
                    let (lo, hi) = vg_theta_bounds(th[0], th[1], 1.0);
                    let c = box_inverse(&[th[3], th[4], th[5], th[6], th[7]], cir_b);
                    [
                        box_to_sig(th[0], 1e-3, 1.5),
                        box_to_sig(th[1], 1e-3, 3.0),
                        box_to_sig(th[2], lo, hi),
                        c[0],
                        c[1],
                        c[2],
                        c[3],
                        c[4],
                    ]
                },
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::new(
                        VarianceGamma {
                            sigma: th[0],
                            nu: th[1],
                            theta: th[2],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[3], th[4], th[5]),
                        th[6],
                        th[7],
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::VgCirLeveraged(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::CgmyCir(init) => {
            init.validate_domain()?;
            let (v0_f, sig_f) = (init.clock.v0, init.base.sigma);
            let bounds = [
                (1e-3, 15.0),
                (0.2, 60.0),
                (1.2, 60.0),
                (0.05, 1.85),
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
            ];
            let th0 = [
                init.base.c,
                init.base.g,
                init.base.m,
                init.base.y,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
            ];
            let mk = |th: &[f64; 7]| {
                TimeChangedLevy::unleveraged(
                    CgmyProcess {
                        sigma: sig_f,
                        c: th[0],
                        g: th[1],
                        m: th[2],
                        y: th[3],
                    },
                    CirClockParams::new(v0_f, th[4], th[5], th[6]),
                )
            };
            let r = run_surface_lm_and_ift::<7, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["c", "g", "m", "y", "kappa", "theta_cir", "xi"],
                th0,
                |z| box_forward(z, bounds),
                |th| box_inverse(th, bounds),
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::unleveraged(
                        CgmyProcess {
                            sigma: Dual2::from_value(sig_f),
                            c: th[0],
                            g: th[1],
                            m: th[2],
                            y: th[3],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[4], th[5], th[6]),
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::CgmyCir(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::CgmyCirLeveraged(init) => {
            init.validate_domain()?;
            let (v0_f, sig_f) = (init.clock.v0, init.base.sigma);
            let bounds = [
                (1e-3, 15.0),
                (0.2, 60.0),
                (1.2, 60.0),
                (0.05, 1.85),
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
                (1e-4, 2.0),
                (-0.98, 0.98),
            ];
            let th0 = [
                init.base.c,
                init.base.g,
                init.base.m,
                init.base.y,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
                init.sigma_diff,
                init.rho,
            ];
            let mk = |th: &[f64; 9]| {
                TimeChangedLevy::new(
                    CgmyProcess {
                        sigma: sig_f,
                        c: th[0],
                        g: th[1],
                        m: th[2],
                        y: th[3],
                    },
                    CirClockParams::new(v0_f, th[4], th[5], th[6]),
                    th[7],
                    th[8],
                )
            };
            let r = run_surface_lm_and_ift::<9, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                [
                    "c",
                    "g",
                    "m",
                    "y",
                    "kappa",
                    "theta_cir",
                    "xi",
                    "sigma_diff",
                    "rho",
                ],
                th0,
                |z| box_forward(z, bounds),
                |th| box_inverse(th, bounds),
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::new(
                        CgmyProcess {
                            sigma: Dual2::from_value(sig_f),
                            c: th[0],
                            g: th[1],
                            m: th[2],
                            y: th[3],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[4], th[5], th[6]),
                        th[7],
                        th[8],
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::CgmyCirLeveraged(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::KouCir(init) => {
            init.validate_domain()?;
            let v0_f = init.clock.v0;
            let bounds = [
                (1e-3, 1.5),
                (1e-3, 15.0),
                (0.02, 0.98),
                (1.2, 60.0),
                (0.2, 60.0),
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
            ];
            let th0 = [
                init.base.sigma,
                init.base.lambda_j,
                init.base.p_up,
                init.base.eta1,
                init.base.eta2,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
            ];
            let mk = |th: &[f64; 8]| {
                TimeChangedLevy::unleveraged(
                    KouJumpDiffusion {
                        sigma: th[0],
                        lambda_j: th[1],
                        p_up: th[2],
                        eta1: th[3],
                        eta2: th[4],
                    },
                    CirClockParams::new(v0_f, th[5], th[6], th[7]),
                )
            };
            let r = run_surface_lm_and_ift::<8, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                [
                    "sigma",
                    "lambda_j",
                    "p_up",
                    "eta1",
                    "eta2",
                    "kappa",
                    "theta_cir",
                    "xi",
                ],
                th0,
                |z| box_forward(z, bounds),
                |th| box_inverse(th, bounds),
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::unleveraged(
                        KouJumpDiffusion {
                            sigma: th[0],
                            lambda_j: th[1],
                            p_up: th[2],
                            eta1: th[3],
                            eta2: th[4],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[5], th[6], th[7]),
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::KouCir(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        TclpCalibrationFamily::KouCirLeveraged(init) => {
            init.validate_domain()?;
            let v0_f = init.clock.v0;
            let bounds = [
                (1e-3, 1.5),
                (1e-3, 15.0),
                (0.02, 0.98),
                (1.2, 60.0),
                (0.2, 60.0),
                (0.05, 25.0),
                (0.05, 10.0),
                (1e-4, 5.0),
                (1e-4, 2.0),
                (-0.98, 0.98),
            ];
            let th0 = [
                init.base.sigma,
                init.base.lambda_j,
                init.base.p_up,
                init.base.eta1,
                init.base.eta2,
                init.clock.kappa,
                init.clock.theta,
                init.clock.xi,
                init.sigma_diff,
                init.rho,
            ];
            let mk = |th: &[f64; 10]| {
                TimeChangedLevy::new(
                    KouJumpDiffusion {
                        sigma: th[0],
                        lambda_j: th[1],
                        p_up: th[2],
                        eta1: th[3],
                        eta2: th[4],
                    },
                    CirClockParams::new(v0_f, th[5], th[6], th[7]),
                    th[8],
                    th[9],
                )
            };
            let r = run_surface_lm_and_ift::<10, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                [
                    "sigma",
                    "lambda_j",
                    "p_up",
                    "eta1",
                    "eta2",
                    "kappa",
                    "theta_cir",
                    "xi",
                    "sigma_diff",
                    "rho",
                ],
                th0,
                |z| box_forward(z, bounds),
                |th| box_inverse(th, bounds),
                |th| mk(th).validate_domain().is_ok(),
                |th| eval_tclp_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = TimeChangedLevy::new(
                        KouJumpDiffusion {
                            sigma: th[0],
                            lambda_j: th[1],
                            p_up: th[2],
                            eta1: th[3],
                            eta2: th[4],
                        },
                        CirClockParams::new(Dual2::from_value(v0_f), th[5], th[6], th[7]),
                        th[8],
                        th[9],
                    );
                    eval_tclp_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_tclp_report(
                TclpCalibrationFamily::KouCirLeveraged(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
    }
}

/// Calibrate a self-decomposable [`SatoProcess`] (`NIG-Sato`, `VG-Sato`, or `CGMY-Sato`) across
/// multiple maturity slices $(T_k, K_{k, j})$ via vega-weighted 8-lane `F64x8` SIMD damped
/// Levenberg–Marquardt, exact `Dual2<P>` Newton polish, and exact 2nd-order optimality IFT.
pub fn calibrate_sato_surface_ift(
    spot: f64,
    slices: &[OptionSurfaceSlice],
    family: &SatoCalibrationFamily,
    cfg: &SurfaceCalibrationConfig,
) -> Result<SatoSurfaceCalibrationReport, TimeChangedSatoError> {
    let flat = flatten_surface_quotes(spot, slices, cfg)?;
    let cos_cfg = &cfg.cos_config;
    let t_max = flat.max_expiry;

    match *family {
        SatoCalibrationFamily::NigSato(init) => {
            init.validate_at_expiry(t_max)?;
            let sig_f = init.base.sigma;
            let th0 = [init.base.alpha, init.base.beta, init.base.delta, init.gamma];
            let mk = |th: &[f64; 4]| {
                SatoProcess::new(
                    NormalInverseGaussian::new(th[0], th[1], th[2], sig_f),
                    th[3],
                )
            };
            let r = run_surface_lm_and_ift::<4, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["alpha", "beta", "delta", "gamma"],
                th0,
                |z| {
                    let g = sig_to_box(z[3], 0.1, 1.5);
                    let (a, b) = nig_ab_from_z(z[0], z[1], t_max.powf(g).max(1.0));
                    [a, b, sig_to_box(z[2], 1e-3, 15.0), g]
                },
                |th| {
                    let (z0, z1) = nig_z_from_ab(th[0], th[1], t_max.powf(th[3]).max(1.0));
                    [
                        z0,
                        z1,
                        box_to_sig(th[2], 1e-3, 15.0),
                        box_to_sig(th[3], 0.1, 1.5),
                    ]
                },
                |th| mk(th).validate_at_expiry(t_max).is_ok(),
                |th| eval_sato_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = SatoProcess::new(
                        NormalInverseGaussian::new(th[0], th[1], th[2], Dual2::from_value(sig_f)),
                        th[3],
                    );
                    eval_sato_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_sato_report(
                SatoCalibrationFamily::NigSato(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        SatoCalibrationFamily::VgSato(init) => {
            init.validate_at_expiry(t_max)?;
            let th0 = [init.base.sigma, init.base.nu, init.base.theta, init.gamma];
            let mk = |th: &[f64; 4]| {
                SatoProcess::new(
                    VarianceGamma {
                        sigma: th[0],
                        nu: th[1],
                        theta: th[2],
                    },
                    th[3],
                )
            };
            let r = run_surface_lm_and_ift::<4, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["sigma", "nu", "theta_vg", "gamma"],
                th0,
                |z| {
                    let (s, n, g) = (
                        sig_to_box(z[0], 1e-3, 1.5),
                        sig_to_box(z[1], 1e-3, 3.0),
                        sig_to_box(z[3], 0.1, 1.5),
                    );
                    let (lo, hi) = vg_theta_bounds(s, n, t_max.powf(g).max(1.0));
                    [s, n, sig_to_box(z[2], lo, hi), g]
                },
                |th| {
                    let (lo, hi) = vg_theta_bounds(th[0], th[1], t_max.powf(th[3]).max(1.0));
                    [
                        box_to_sig(th[0], 1e-3, 1.5),
                        box_to_sig(th[1], 1e-3, 3.0),
                        box_to_sig(th[2], lo, hi),
                        box_to_sig(th[3], 0.1, 1.5),
                    ]
                },
                |th| mk(th).validate_at_expiry(t_max).is_ok(),
                |th| eval_sato_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = SatoProcess::new(
                        VarianceGamma {
                            sigma: th[0],
                            nu: th[1],
                            theta: th[2],
                        },
                        th[3],
                    );
                    eval_sato_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_sato_report(
                SatoCalibrationFamily::VgSato(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
        SatoCalibrationFamily::CgmySato(init) => {
            init.validate_at_expiry(t_max)?;
            let sig_f = init.base.sigma;
            let th0 = [
                init.base.c,
                init.base.g,
                init.base.m,
                init.base.y,
                init.gamma,
            ];
            let mk = |th: &[f64; 5]| {
                SatoProcess::new(
                    CgmyProcess {
                        sigma: sig_f,
                        c: th[0],
                        g: th[1],
                        m: th[2],
                        y: th[3],
                    },
                    th[4],
                )
            };
            let r = run_surface_lm_and_ift::<5, _, _, _, _, _>(
                spot,
                slices,
                &flat,
                cfg,
                ["c", "g", "m", "y", "gamma"],
                th0,
                |z| {
                    let g = sig_to_box(z[4], 0.1, 1.5);
                    let m_lo = t_max.powf(g).max(1.0) + 0.2;
                    [
                        sig_to_box(z[0], 1e-3, 15.0),
                        sig_to_box(z[1], 0.2, 60.0),
                        sig_to_box(z[2], m_lo, m_lo + 60.0),
                        sig_to_box(z[3], 0.05, 1.85),
                        g,
                    ]
                },
                |th| {
                    let m_lo = t_max.powf(th[4]).max(1.0) + 0.2;
                    [
                        box_to_sig(th[0], 1e-3, 15.0),
                        box_to_sig(th[1], 0.2, 60.0),
                        box_to_sig(th[2], m_lo, m_lo + 60.0),
                        box_to_sig(th[3], 0.05, 1.85),
                        box_to_sig(th[4], 0.1, 1.5),
                    ]
                },
                |th| mk(th).validate_at_expiry(t_max).is_ok(),
                |th| eval_sato_slices_simd(&mk(th), spot, slices, cos_cfg),
                |th| {
                    let m = SatoProcess::new(
                        CgmyProcess {
                            sigma: Dual2::from_value(sig_f),
                            c: th[0],
                            g: th[1],
                            m: th[2],
                            y: th[3],
                        },
                        th[4],
                    );
                    eval_sato_slices_dual2(&m, spot, slices, cos_cfg)
                },
            )?;
            Ok(make_sato_report(
                SatoCalibrationFamily::CgmySato(mk(&r.theta)),
                r,
                flat.market_prices,
            ))
        }
    }
}
