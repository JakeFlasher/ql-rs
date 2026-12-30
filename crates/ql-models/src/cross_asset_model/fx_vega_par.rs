//! Cross-Currency LGM FX Option Vega-Par Surface Conversion (`CcLgmFxOptionVegaParConverter`).
//!
//! Computes exact analytical/AD lower-triangular Jacobians
//! $J_{ij} = \partial \sigma_{\mathrm{imp}}(T_i) / \partial \sigma_{\mathrm{FX}, j}$
//! and their exact forward-substituted inverse $J^{-1} = \partial \sigma_{\mathrm{FX}} / \partial \sigma_{\mathrm{imp}}$
//! under [`AnalyticCcLgmFxOptionEngine`], converting between model instantaneous FX volatility
//! sensitivities $\delta_{\sigma}$ and par market ATMF implied-volatility vegas $\delta_{\mathrm{par}}$.

use super::calibration::{
    AnalyticCcLgmFxOptionEngine, collect_cc_lgm_fx_knots, inverse_vega_jacobian,
    max_pair_rate_scale, vega_pullback,
};
use super::fx_eq_com::FxBsComponent;
use super::lgm1f::IrLgm1fParametrization;
use super::{CrossAssetError, CrossAssetModel, integrate_piecewise_1d};
use nalgebra::DMatrix;
use ql_ad::Real;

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
            let knots = collect_cc_lgm_fx_knots(ir_dom, ir_for, fx.knot_times());
            let rate = max_pair_rate_scale(ir_dom, ir_for);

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

                let dom = ir_dom.bond_loading(ti);
                let foreign = ir_for.bond_loading(ti);
                let projection = super::HwProjection::fx(
                    (ir_dom, rho_dom_fx, T::zero()),
                    (ir_for, rho_for_fx, T::zero()),
                    rho_dom_for,
                    0.,
                    ti,
                );
                let standalone =
                    ir_dom.is_passive_zero_on(0., ti) && ir_for.is_passive_zero_on(0., ti);
                for j in 0..=i {
                    let t_start = if j == 0 { 0.0 } else { option_times[j - 1] };
                    let t_end = option_times[j];
                    let entry = if standalone || projection.is_some() {
                        // Price and vega need the same endpoint layers. A late
                        // transient can be narrower than an ulp of expiry.
                        let mut result = T::zero();
                        let mut start = t_start;
                        for end in fx
                            .knot_times()
                            .iter()
                            .copied()
                            .filter(|&t| t > t_start && t < t_end)
                            .chain([t_end])
                        {
                            let sigma = fx.sigma(start);
                            let loading = if let Some(hw) = projection {
                                let m = hw.moments(start, end);
                                sigma + m.spot + m.spot_low
                            } else {
                                sigma
                            };
                            result += (loading / imp_vol) * ((end - start) / ti);
                            start = end;
                        }
                        result
                    } else {
                        let half_dvar = integrate_piecewise_1d(t_start, t_end, &knots, rate, |u| {
                            let g0 = dom(u);
                            let gf = foreign(u);
                            fx.sigma(u.time) + rho_dom_fx * g0 - rho_for_fx * gf
                        });
                        half_dvar / (imp_vol * ti)
                    };
                    if !entry.all_lanes_finite() {
                        return Err(CrossAssetError::NonFiniteInput(
                            "non-finite FX vega-par Jacobian entry",
                        ));
                    }
                    dpardzero[i][j] = entry;
                }

                if dpardzero[i][i].val() == 0. {
                    return Err(CrossAssetError::CalibrationFailed {
                        step: i,
                        reason: "singular lower-triangular FX vega-par Jacobian",
                    });
                }
            }

            let dzerodpar = inverse_vega_jacobian(
                &dpardzero,
                "non-finite inverse diagonal in FX vega-par Jacobian",
                "non-finite inverse entry in FX vega-par Jacobian",
            )?;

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
        vega_pullback(
            &self.dzerodpar,
            &self.option_times,
            model_sigma_sensi,
            "model_sigma_sensi length must equal option_times.len()",
            "model_sigma_sensi",
            "par_vega output",
        )
    }

    /// Converts par market implied-volatility vegas $\delta_{\mathrm{par}} = \nabla_{\sigma_{\mathrm{par}}} V$
    /// into model instantaneous FX-sigma sensitivities $\delta_{\sigma} = J^\top \delta_{\mathrm{par}}$.
    pub fn convert_par_vega_to_model_sigma_sensi(
        &self,
        par_vega: &[T],
    ) -> Result<Vec<T>, CrossAssetError> {
        vega_pullback(
            &self.dpardzero,
            &self.option_times,
            par_vega,
            "par_vega length must equal option_times.len()",
            "par_vega",
            "model_sigma_sensi output",
        )
    }
}
