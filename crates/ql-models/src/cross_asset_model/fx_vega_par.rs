//! Cross-Currency LGM FX Option Vega-Par Surface Conversion (`CcLgmFxOptionVegaParConverter`).
//!
//! Computes exact analytical/AD lower-triangular Jacobians
//! $J_{ij} = \partial \sigma_{\mathrm{imp}}(T_i) / \partial \sigma_{\mathrm{FX}, j}$
//! and their exact forward-substituted inverse $J^{-1} = \partial \sigma_{\mathrm{FX}} / \partial \sigma_{\mathrm{imp}}$
//! under [`AnalyticCcLgmFxOptionEngine`], converting between model instantaneous FX volatility
//! sensitivities $\delta_{\sigma}$ and par market ATMF implied-volatility vegas $\delta_{\mathrm{par}}$.

use super::calibration::AnalyticCcLgmFxOptionEngine;
use super::fx_eq_com::FxBsComponent;
use super::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use super::{CrossAssetError, CrossAssetModel, integrate_piecewise_1d};
use nalgebra::DMatrix;
use ql_ad::Real;

fn collect_knots<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
    fx_knots: &[f64],
) -> Vec<f64> {
    let ir_merged = merge_sorted_knots(ir_dom.knot_times(), ir_for.knot_times());
    merge_sorted_knots(&ir_merged, fx_knots)
}

fn max_ir_rate_scale<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
) -> f64 {
    let mut rate = 1.0_f64;
    for seg in ir_dom.segments.iter().chain(ir_for.segments.iter()) {
        rate = rate
            .max(seg.kappa.val().abs() * 2.0)
            .max(seg.alpha_rate.val().abs() * 2.0);
    }
    rate
}

/// Cross-Currency LGM FX option vega-par converter (`QuantExt::CcLgmFxOptionVegaParConverter`).
///
/// For strictly increasing option expiries $0 < T_1 < \dots < T_n$ with FX volatility buckets
/// $[0, T_1], [T_1, T_2], \dots, [T_{n-1}, T_n]$:
/// - `base_implied_vols[i]` is the exact coupled Black-Scholes ATMF implied volatility
///   $\sigma_{\mathrm{imp}}(T_i) = \sqrt{V_{\mathrm{FX}}(0, T_i) / T_i}$.
/// - `dpardzero[i][j]` is the exact analytical lower-triangular Jacobian
///   $J_{ij} = \frac{\partial \sigma_{\mathrm{imp}}(T_i)}{\partial \sigma_{\mathrm{FX}, j}} = \frac{1}{\sigma_{\mathrm{imp}}(T_i)\,T_i}\int_{T_{j-1}}^{T_j} [\sigma_x(u) + \rho_{z_d,x}(H_d(T_i)-H_d(u))\alpha_d(u) - \rho_{z_f,x}(H_f(T_i)-H_f(u))\alpha_f(u)]\,du$
///   for $j \le i$ (and $0$ for $j > i$, with $T_{-1} = 0$).
/// - `dzerodpar` is the exact lower-triangular forward-substituted inverse $J^{-1}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CcLgmFxOptionVegaParConverter<T: Real = f64> {
    pub option_times: Vec<f64>,
    pub base_implied_vols: Vec<T>,
    /// Row-major $n \times n$ lower-triangular Jacobian $J = \partial \sigma_{\mathrm{par}} / \partial \sigma_{\mathrm{FX}}$.
    pub dpardzero: Vec<Vec<T>>,
    /// Row-major $n \times n$ lower-triangular inverse $J^{-1} = \partial \sigma_{\mathrm{FX}} / \partial \sigma_{\mathrm{par}}$.
    pub dzerodpar: Vec<Vec<T>>,
}

impl<T: Real> CcLgmFxOptionVegaParConverter<T> {
    /// Builds the exact analytical/AD vega-par Jacobian and its lower-triangular inverse for
    /// coupled `(ir_dom, ir_for, fx)` and correlation block `(rho_dom_for, rho_dom_fx, rho_for_fx)`
    /// across strictly increasing positive option expiry pillars `option_times`.
    pub fn try_new(
        ir_dom: &IrLgm1fParametrization<T>,
        ir_for: &IrLgm1fParametrization<T>,
        fx: &FxBsComponent<T>,
        rho_dom_for: T,
        rho_dom_fx: T,
        rho_for_fx: T,
        option_times: &[f64],
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if option_times.is_empty() {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "CcLgmFxOptionVegaParConverter requires at least one option expiry",
                ));
            }
            for (i, &t) in option_times.iter().enumerate() {
                if !t.is_finite() || t <= 0.0 {
                    return Err(CrossAssetError::InvalidTimeWindow(
                        "option expiry times must be finite and strictly positive",
                    ));
                }
                if i > 0 && t <= option_times[i - 1] {
                    return Err(CrossAssetError::InvalidKnotTimes(
                        "option expiry times must be strictly increasing",
                    ));
                }
            }

            let engine = AnalyticCcLgmFxOptionEngine::try_new(
                ir_dom,
                ir_for,
                fx,
                rho_dom_for,
                rho_dom_fx,
                rho_for_fx,
            )?;

            let n = option_times.len();
            let knots = collect_knots(ir_dom, ir_for, fx.knot_times());
            let rate = max_ir_rate_scale(ir_dom, ir_for);

            let mut base_implied_vols = Vec::with_capacity(n);
            let mut dpardzero = vec![vec![T::zero(); n]; n];

            for i in 0..n {
                let ti = option_times[i];
                let imp_vol = engine.implied_volatility(ti)?;
                if !imp_vol.all_lanes_finite() || imp_vol.val() <= 0.0 {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: i,
                        reason: "zero or non-positive FX implied volatility in vega-par converter",
                    });
                }
                base_implied_vols.push(imp_vol);

                let h0_ti = ir_dom.h(ti);
                let hf_ti = ir_for.h(ti);
                let denom = imp_vol * ti;
                let mut row_max = 0.0_f64;

                for j in 0..=i {
                    let t_start = if j == 0 { 0.0 } else { option_times[j - 1] };
                    let t_end = option_times[j];
                    let half_dvar = integrate_piecewise_1d(t_start, t_end, &knots, rate, |u| {
                        let g0 = (h0_ti - ir_dom.h(u)) * ir_dom.alpha(u);
                        let gf = (hf_ti - ir_for.h(u)) * ir_for.alpha(u);
                        fx.sigma(u) + rho_dom_fx * g0 - rho_for_fx * gf
                    });
                    let entry = half_dvar / denom;
                    if !entry.all_lanes_finite() {
                        return Err(CrossAssetError::NonFiniteInput(
                            "non-finite FX vega-par Jacobian entry",
                        ));
                    }
                    row_max = row_max.max(entry.val().abs());
                    dpardzero[i][j] = entry;
                }

                if dpardzero[i][i].val().abs() <= 1e-14 * row_max.max(1.0) {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: i,
                        reason: "singular lower-triangular FX vega-par Jacobian",
                    });
                }
            }

            // Exact lower-triangular inversion by forward substitution:
            // L * M = I => M[j][j] = 1 / L[j][j], M[i][j] = -(sum_{k=j}^{i-1} L[i][k] * M[k][j]) / L[i][i].
            let mut dzerodpar = vec![vec![T::zero(); n]; n];
            for j in 0..n {
                let diag_inv = T::one() / dpardzero[j][j];
                if !diag_inv.all_lanes_finite() {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: j,
                        reason: "non-finite inverse diagonal in FX vega-par Jacobian",
                    });
                }
                dzerodpar[j][j] = diag_inv;
                for i in (j + 1)..n {
                    let mut acc = T::zero();
                    for k in j..i {
                        acc += dpardzero[i][k] * dzerodpar[k][j];
                    }
                    let inv_ij = -acc / dpardzero[i][i];
                    if !inv_ij.all_lanes_finite() {
                        return Err(CrossAssetError::CalibrationFailed {
                            step: i,
                            reason: "non-finite inverse entry in FX vega-par Jacobian",
                        });
                    }
                    dzerodpar[i][j] = inv_ij;
                }
            }

            Ok(Self {
                option_times: option_times.to_vec(),
                base_implied_vols,
                dpardzero,
                dzerodpar,
            })
        })
    }

    /// Convenience constructor extracting `(ir[0], ir[fx_idx + 1], fx[fx_idx])` and their
    /// 3x3 correlation block from a [`CrossAssetModel`].
    pub fn from_cam(
        cam: &CrossAssetModel<T>,
        fx_idx: usize,
        option_times: &[f64],
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            cam.validate()?;
            if fx_idx >= cam.fx.len() {
                return Err(CrossAssetError::InvalidComponentIndex {
                    index: fx_idx,
                    count: cam.fx.len(),
                });
            }
            let ccy = fx_idx + 1;
            let f0 = cam.ir_factor_idx(0);
            let fi = cam.ir_factor_idx(ccy);
            let fx_f = cam.fx_factor_idx(fx_idx);
            Self::try_new(
                &cam.ir[0],
                &cam.ir[ccy],
                &cam.fx[fx_idx],
                cam.corr[f0][fi],
                cam.corr[f0][fx_f],
                cam.corr[fi][fx_f],
                option_times,
            )
        })
    }

    /// Option expiry pillar times $0 < T_1 < \dots < T_n$.
    #[inline]
    pub fn option_times(&self) -> &[f64] {
        &self.option_times
    }

    /// Base coupled Black-Scholes ATMF implied volatilities $\sigma_{\mathrm{imp}}(T_i)$.
    #[inline]
    pub fn base_implied_vols(&self) -> &[T] {
        &self.base_implied_vols
    }

    /// Lower-triangular Jacobian $J = \partial \sigma_{\mathrm{par}} / \partial \sigma_{\mathrm{FX}}$.
    #[inline]
    pub fn dpardzero(&self) -> &[Vec<T>] {
        &self.dpardzero
    }

    /// Exact lower-triangular inverse $J^{-1} = \partial \sigma_{\mathrm{FX}} / \partial \sigma_{\mathrm{par}}$.
    #[inline]
    pub fn dzerodpar(&self) -> &[Vec<T>] {
        &self.dzerodpar
    }

    /// Primal `nalgebra::DMatrix<f64>` view of `dpardzero`.
    pub fn dpardzero_f64(&self) -> DMatrix<f64> {
        let n = self.option_times.len();
        DMatrix::from_fn(n, n, |i, j| self.dpardzero[i][j].val())
    }

    /// Primal `nalgebra::DMatrix<f64>` view of `dzerodpar`.
    pub fn dzerodpar_f64(&self) -> DMatrix<f64> {
        let n = self.option_times.len();
        DMatrix::from_fn(n, n, |i, j| self.dzerodpar[i][j].val())
    }

    /// Converts model instantaneous FX-sigma sensitivities $\delta_{\sigma} = \nabla_{\sigma_{\mathrm{FX}}} V$
    /// into par market implied-volatility vegas $\delta_{\mathrm{par}} = J^{-\top} \delta_{\sigma}$.
    pub fn convert_model_sigma_sensi_to_par_vega(
        &self,
        model_sigma_sensi: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.option_times.len();
            if model_sigma_sensi.len() != n {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "model_sigma_sensi length must equal option_times.len()",
                ));
            }
            if model_sigma_sensi.iter().any(|v| !v.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("model_sigma_sensi"));
            }
            let mut par_vega = vec![T::zero(); n];
            for (j, out) in par_vega.iter_mut().enumerate() {
                let mut acc = T::zero();
                for (k, &sens) in model_sigma_sensi.iter().enumerate().skip(j) {
                    acc += self.dzerodpar[k][j] * sens;
                }
                if !acc.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("par_vega output"));
                }
                *out = acc;
            }
            Ok(par_vega)
        })
    }

    /// Converts par market implied-volatility vegas $\delta_{\mathrm{par}} = \nabla_{\sigma_{\mathrm{par}}} V$
    /// into model instantaneous FX-sigma sensitivities $\delta_{\sigma} = J^\top \delta_{\mathrm{par}}$.
    pub fn convert_par_vega_to_model_sigma_sensi(
        &self,
        par_vega: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n = self.option_times.len();
            if par_vega.len() != n {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "par_vega length must equal option_times.len()",
                ));
            }
            if par_vega.iter().any(|v| !v.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("par_vega"));
            }
            let mut sigma_sensi = vec![T::zero(); n];
            for (k, out) in sigma_sensi.iter_mut().enumerate() {
                let mut acc = T::zero();
                for (i, &vega) in par_vega.iter().enumerate().skip(k) {
                    acc += self.dpardzero[i][k] * vega;
                }
                if !acc.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("model_sigma_sensi output"));
                }
                *out = acc;
            }
            Ok(sigma_sensi)
        })
    }
}
