//! 8-Lane Portable-SIMD Prefix-Checkpointed Reverse-Mode AAD XVA Engine (`ArenaTape<F64x8>`).
//!
//! Combines Pass 1 (`f64` primal simulation, Danskin Bermudan LSMC stopping times $\tau_p^*$,
//! and exact pathwise exposure/MVA cotangents including `mean_mva_g`) with an 8-lane SIMD
//! Pass 2 on [`ql_ad::ArenaTape<F64x8>`]:
//! - Records the multi-currency zero curves, hazard curves, discount-factor cache, and
//!   [`ql_models::CrossAssetStepPropagator`] prefix once via [`SimdTapeScope::input_splat`],
//!   then sets a single prefix checkpoint via [`SimdTapeScope::set_mark`].
//! - Streams Monte Carlo paths in 8-path SIMD chunks (`b = 0..n_paths.div_ceil(8)`),
//!   evaluating multi-currency `VanillaSwap`, `FxForward`, `ConstNotionalXccy`, and
//!   `BermudanSwaption` (with branchless lane-masked stopping times via
//!   [`TapeVar8::select_ge_zero`]) simultaneously across 8 lanes.
//! - Seeds tail-masked 8-lane cotangents into three [`SimdAdjointAccumulator`] buffers
//!   (`cva`, `total_xva`, `t0_mtm`), sweeps to the prefix mark via masked reverse sweeps,
//!   rewinds via [`SimdTapeScope::rewind_to_mark`], and reduces accumulated prefix lanes
//!   deterministically via [`SimdAdjointResult::reduce_lanes_to_f64`].

use crate::cam_amc_cube::{
    BermudanSettlement, CamAmcCubeError, CamVanillaSwap, FloatingCurve, XccyLegKind,
    nearest_time_index,
};
use crate::cg_xva_checkpoint::{
    CgXvaParPullback, CgXvaParQuoteSensitivities, PropagatorVolJacobians, lookup_ir_reset_state,
    lookup_state_at_time, run_cg_xva_pass1_ext, try_pullback_report_gradients_to_par_quotes,
};
use crate::cg_xva_extensions::{
    CgXvaExtendedGradientBundle, CgXvaExtendedSimdAadReport, CgXvaIrLgmGridSpec,
    CgXvaMarketExtensions, CgXvaParSwaptionVegaReport, CgXvaSwaptionVegaParCurrencySpec,
    LinearizedScalar, PrefixVolJacobiansExt, TradeEvalPrecomp, TradePrecompEntry, TradeVolJacEntry,
    VolParamLayout, compute_prefix_vol_jacobians_ext, try_convert_legacy_ir_par_swaption_vegas,
};
use crate::cg_xva_sensi::{
    CashflowWindow, CgXvaConfig, CgXvaEngine, CgXvaGradientBundle, CgXvaMarketInputs,
    CgXvaTradeSpec, CgXvaValuation, MvaDimMode, time_tol,
};
use ql_ad::{
    CONST_IDX, Dual, F64x8, SimdAdjointAccumulator, SimdAdjointResult, SimdTapeScope, TapeVar8,
};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_models::{CrossAssetModel, CrossAssetStepPropagator, IrLgm1fParametrization};

// Use the scalar Black implementation for narrow distributions and
// extreme leg values. The standard deviation is shared across lanes.
pub(crate) fn needs_scalar_black(f: TapeVar8, k: TapeVar8, std: TapeVar8) -> bool {
    let width = std.to_array()[0];
    width <= 1e-4
        || width > 12.
        || f.to_array()
            .into_iter()
            .chain(k.to_array())
            .any(|x| !(1e-75..=1e75).contains(&x))
}

/// Record the same scalar price or delta jets on the SIMD tape. Seeding
/// (F-K, K, std) avoids subtracting two rounded deltas for a common shift.
pub(crate) fn lift_fx_option<const N: usize>(
    f: TapeVar8,
    k: TapeVar8,
    std: TapeVar8,
    eval: impl Fn(Dual<3>, Dual<3>, Dual<3>) -> [Dual<3>; N],
) -> [TapeVar8; N] {
    let (fs, ks, ss) = (f.to_array(), k.to_array(), std.to_array());
    let jets: [_; 8] = std::array::from_fn(|i| {
        eval(
            Dual {
                val: fs[i],
                d: [1., 1., 0.],
            },
            Dual::variable(ks[i], 1),
            Dual::variable(ss[i], 2),
        )
    });
    let offsets = [f - k, k, std].map(|x| x - TapeVar8::from_simd(x.val));
    std::array::from_fn(|i| {
        let mut value = TapeVar8::from_array(jets.map(|row| row[i].val));
        for (j, &dx) in offsets.iter().enumerate() {
            value += dx * TapeVar8::from_array(jets.map(|row| row[i].d[j]));
        }
        value
    })
}

/// SIMD lane width of [`ql_ad::ArenaTape<F64x8>`].
pub const CG_XVA_SIMD_LANES: usize = 8;

// ---------------------------------------------------------------------------
// Public Diagnostics & Sensitivity Report
// ---------------------------------------------------------------------------

/// Tape and batching diagnostics for the 8-lane SIMD prefix-checkpointed CG-XVA engine,
/// confirming $O(1\text{-chunk})$ peak tape memory independent of `n_paths`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CgXvaSimdAadDiagnostics {
    /// Number of SIMD lanes per tape node (`8` for `ArenaTape<F64x8>`).
    pub simd_lanes: usize,
    /// Number of 8-path SIMD chunks streamed (`n_paths.div_ceil(8)`).
    pub n_simd_chunks: usize,
    /// Tape ops recorded in the reusable curve/credit/propagator prefix before `set_mark()`.
    pub prefix_tape_ops: usize,
    /// Peak `ArenaTape<F64x8>::len()` reached while streaming 8-path chunks ($O(N_{\text{prefix}} + N_{\text{steps}})$).
    pub peak_tape_ops: usize,
}

/// Complete valuation, AAD gradients, optional IFT par-quote sensitivities, and 8-lane SIMD
/// tape diagnostics returned by [`try_compute_cg_xva_simd_aad_greeks`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaSimdAadSensitivityReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaGradientBundle,
    pub total_xva_gradients: CgXvaGradientBundle,
    pub t0_mtm_gradients: CgXvaGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    pub diagnostics: CgXvaSimdAadDiagnostics,
}

impl CgXvaSimdAadSensitivityReport {
    /// Pulls back `cva`, `total_xva`, and `t0_mtm` gradients into par-quote sensitivities via
    /// [`ql_ad::IftSystemSensitivity::vjp`].
    pub fn try_pullback_to_par_quotes(
        &self,
        market: &CgXvaMarketInputs<f64>,
        pullback: CgXvaParPullback<'_>,
    ) -> Result<CgXvaParQuoteSensitivities, CamAmcCubeError> {
        try_pullback_report_gradients_to_par_quotes(
            &self.cva_gradients,
            &self.total_xva_gradients,
            &self.t0_mtm_gradients,
            market,
            pullback,
        )
    }

    /// Converts legacy 1-pillar constant Hull-White IR vegas into market par swaption vegas via
    /// [`ql_models::LgmSwaptionVegaParConverter`]. Scales `d_ir_vols[c]` by the exact Jacobian
    /// ratio $\frac{\sigma_{\mathrm{HW}, c} \int_0^{T_0} \alpha_c(u)\,du}{\zeta_c(T_0)}$ and
    /// rejects `pillars.len() != 1` with [`CamAmcCubeError::InvalidConfiguration`].
    pub fn try_convert_ir_par_swaption_vegas(
        &self,
        market: &CgXvaMarketInputs<f64>,
        specs: &[CgXvaSwaptionVegaParCurrencySpec],
    ) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
        try_convert_legacy_ir_par_swaption_vegas(
            market,
            &self.cva_gradients,
            &self.total_xva_gradients,
            &self.t0_mtm_gradients,
            specs,
        )
    }
}

impl CgXvaEngine {
    /// Computes exact `cva`, `total_xva`, and `t0_mtm` sensitivities via the 8-lane
    /// portable-SIMD prefix-checkpointed reverse-mode AAD engine (`ArenaTape<F64x8>`).
    pub fn try_compute_cg_xva_simd_aad_greeks(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_simd_aad_greeks(&self.config, market, trades, exposure_times)
    }

    /// Computes 8-lane SIMD prefix-checkpointed CG-XVA sensitivities with optional
    /// [`ql_ad::IftSystemSensitivity`] par-quote pullback.
    pub fn try_compute_cg_xva_simd_aad_greeks_with_ift(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_simd_aad_greeks_with_ift(
            &self.config,
            market,
            trades,
            exposure_times,
            pullback,
        )
    }
    /// Computes 8-lane SIMD prefix-checkpointed CG-XVA sensitivities with explicit
    /// IR/FX volatility vegas, configurable [`MvaDimMode`] (including
    /// [`MvaDimMode::ConditionalRegression`]), and optional par-quote IFT pullback.
    pub fn try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        dim_mode: MvaDimMode,
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
            &self.config,
            market,
            trades,
            exposure_times,
            dim_mode,
            pullback,
        )
    }
}

// ---------------------------------------------------------------------------
// 8-Lane SIMD Tape Inputs, Curves, Prefix Discount/Zeta Caches, and Propagator
// ---------------------------------------------------------------------------

pub(crate) struct SimdTapeInputHandles {
    pub(crate) zero_rates: Vec<Vec<TapeVar8>>,
    pub(crate) fx_spots: Vec<TapeVar8>,
    pub(crate) ir_vols: Vec<TapeVar8>,
    pub(crate) ir_lgm_alphas: Vec<Vec<TapeVar8>>,
    pub(crate) fx_vols: Vec<TapeVar8>,
    pub(crate) cpty_hazard_rates: Vec<TapeVar8>,
    pub(crate) own_hazard_rates: Vec<TapeVar8>,
    pub(crate) funding_borrow_spread: TapeVar8,
    pub(crate) funding_lend_spread: TapeVar8,
    pub(crate) im_funding_spread: TapeVar8,
    pub(crate) inf_zero_rates: Vec<Vec<TapeVar8>>,
    pub(crate) inf_vols: Vec<TapeVar8>,
    pub(crate) cr_hazard_rates: Vec<Vec<TapeVar8>>,
    pub(crate) cr_vols: Vec<TapeVar8>,
}

impl SimdTapeInputHandles {
    pub(crate) fn flat_vol_deltas(&self, layout: &VolParamLayout) -> Vec<TapeVar8> {
        let mut flat = Vec::with_capacity(layout.total_vols);
        for (c, alphas) in self.ir_lgm_alphas.iter().enumerate() {
            if alphas.is_empty() {
                flat.push(self.ir_vols[c]);
            } else {
                flat.extend_from_slice(alphas);
            }
        }
        flat.extend_from_slice(&self.fx_vols);
        flat.extend_from_slice(&self.inf_vols);
        flat.extend_from_slice(&self.cr_vols);
        flat.into_iter()
            .zip(&layout.primal_values)
            .map(|(v, &p)| v - TapeVar8::from_f64(p))
            .collect()
    }
}

pub(crate) fn register_simd_tape_inputs(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
) -> SimdTapeInputHandles {
    let mut ir_vols = Vec::with_capacity(market.ir_vols.len());
    let mut ir_lgm_alphas = Vec::with_capacity(market.zero_curves.len());
    for (c, &v) in market.ir_vols.iter().enumerate() {
        if let Some(grid) = extensions.ir_lgm_grid(c) {
            ir_vols.push(TapeVar8::from_f64(v));
            ir_lgm_alphas.push(
                grid.alphas
                    .iter()
                    .map(|&a| SimdTapeScope::input_splat(a))
                    .collect(),
            );
        } else {
            ir_vols.push(SimdTapeScope::input_splat(v));
            ir_lgm_alphas.push(Vec::new());
        }
    }
    SimdTapeInputHandles {
        zero_rates: market
            .zero_curves
            .iter()
            .map(|c| {
                c.zero_rates
                    .iter()
                    .map(|&r| SimdTapeScope::input_splat(r))
                    .collect()
            })
            .collect(),
        fx_spots: market
            .fx_spots
            .iter()
            .map(|&s| SimdTapeScope::input_splat(s))
            .collect(),
        ir_vols,
        ir_lgm_alphas,
        fx_vols: market
            .fx_vols
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect(),
        cpty_hazard_rates: market
            .cpty_hazard
            .hazard_rates
            .iter()
            .map(|&h| SimdTapeScope::input_splat(h))
            .collect(),
        own_hazard_rates: market
            .own_hazard
            .hazard_rates
            .iter()
            .map(|&h| SimdTapeScope::input_splat(h))
            .collect(),
        funding_borrow_spread: SimdTapeScope::input_splat(market.funding_borrow_spread),
        funding_lend_spread: SimdTapeScope::input_splat(market.funding_lend_spread),
        im_funding_spread: SimdTapeScope::input_splat(market.im_funding_spread),
        inf_zero_rates: extensions
            .inflation_factors
            .iter()
            .map(|inf| {
                inf.zero_curve
                    .zero_rates
                    .iter()
                    .map(|&r| SimdTapeScope::input_splat(r))
                    .collect()
            })
            .collect(),
        inf_vols: extensions
            .inflation_factors
            .iter()
            .map(|inf| SimdTapeScope::input_splat(inf.vol))
            .collect(),
        cr_hazard_rates: extensions
            .credit_factors
            .iter()
            .map(|cr| {
                cr.hazard_curve
                    .hazard_rates
                    .iter()
                    .map(|&h| SimdTapeScope::input_splat(h))
                    .collect()
            })
            .collect(),
        cr_vols: extensions
            .credit_factors
            .iter()
            .map(|cr| SimdTapeScope::input_splat(cr.vol))
            .collect(),
    }
}

/// Continuously-compounded linear-zero curve over 8-lane [`TapeVar8`], matching
/// [`ql_curves::ZeroCurve`] (including linear extrapolation outside endpoints).
pub(crate) struct SimdZeroCurve {
    pub(crate) times: Vec<f64>,
    pub(crate) zero_rates: Vec<TapeVar8>,
}

impl SimdZeroCurve {
    #[inline]
    pub(crate) fn zero_rate(&self, t: f64) -> TapeVar8 {
        let n = self.times.len().min(self.zero_rates.len());
        if n == 0 {
            return TapeVar8::zero();
        }
        if n == 1 {
            return self.zero_rates[0];
        }
        let (xs, ys) = (&self.times[..n], &self.zero_rates[..n]);
        let i = if t <= xs[0] {
            0
        } else if t >= xs[n - 1] {
            n - 2
        } else {
            xs.partition_point(|x| *x <= t).saturating_sub(1)
        };
        let w = (t - xs[i]) / (xs[i + 1] - xs[i]);
        ys[i] + (ys[i + 1] - ys[i]) * w
    }

    #[inline]
    pub(crate) fn discount_factor(&self, t: f64) -> TapeVar8 {
        if t == 0.0 {
            TapeVar8::one()
        } else {
            (-self.zero_rate(t) * t).exp()
        }
    }
}

/// Piecewise-constant hazard curve over 8-lane [`TapeVar8`], matching
/// [`crate::cg_xva_sensi::CgXvaHazardCurveSpec::survival_probability`].
pub(crate) struct SimdHazardCurve {
    pub(crate) pillar_times: Vec<f64>,
    pub(crate) hazard_rates: Vec<TapeVar8>,
}

impl SimdHazardCurve {
    pub(crate) fn survival_probability(&self, t: f64) -> TapeVar8 {
        let len = self.pillar_times.len().min(self.hazard_rates.len());
        if !t.is_finite() || t <= 0.0 || len == 0 {
            return TapeVar8::one();
        }
        (-self.integrated_hazard(0., t)).exp()
    }

    fn integrated_hazard(&self, start: f64, end: f64) -> TapeVar8 {
        crate::cg_xva_sensi::integrate_hazard(
            &self.pillar_times,
            &self.hazard_rates,
            start,
            end,
            TapeVar8::zero(),
        )
    }
}

/// Prefix-recorded cache of $P_c(0, t)$ across every simulation, exposure, exercise,
/// start, and payment time so curve interpolation & exponentiation are recorded once
/// before [`SimdTapeScope::set_mark`].
pub(crate) struct SimdDiscountCache {
    pub(crate) times: Vec<f64>,
    pub(crate) dfs: Vec<Vec<TapeVar8>>,
}

impl SimdDiscountCache {
    pub(crate) fn build_from_parts(
        curves: &[SimdZeroCurve],
        sim_times: &[f64],
        berm_policies: &[crate::cg_xva_sensi::FittedBermudanPolicy],
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Self {
        let mut times = Vec::with_capacity(sim_times.len() + exposure_times.len() + 32);
        let push = |buf: &mut Vec<f64>, t: f64| buf.push(if t == 0.0 { 0.0 } else { t });
        push(&mut times, 0.0);
        sim_times.iter().for_each(|&t| push(&mut times, t));
        exposure_times.iter().for_each(|&t| push(&mut times, t));
        for tr in trades {
            match tr {
                CgXvaTradeSpec::VanillaSwap(s) => {
                    push(&mut times, s.start_time);
                    s.payment_times.iter().for_each(|&tp| push(&mut times, tp));
                }
                CgXvaTradeSpec::FxForward(f) => push(&mut times, f.maturity),
                CgXvaTradeSpec::ConstNotionalXccy(x) => {
                    push(&mut times, x.start_time);
                    x.payment_times.iter().for_each(|&tp| push(&mut times, tp));
                }
                CgXvaTradeSpec::BermudanSwaption(b) => {
                    b.exercise_times.iter().for_each(|&te| push(&mut times, te));
                    if let Some(starts) = &b.swap_start_times {
                        starts.iter().for_each(|&ts| push(&mut times, ts));
                    }
                    b.payment_times.iter().for_each(|&tp| push(&mut times, tp));
                }
                CgXvaTradeSpec::FxOption(opt) => push(&mut times, opt.expiry),
                CgXvaTradeSpec::MtmResetXccy(x) => {
                    push(&mut times, x.start_time);
                    x.payment_times.iter().for_each(|&tp| push(&mut times, tp));
                }
                CgXvaTradeSpec::Zciis(z) => push(&mut times, z.maturity),
                CgXvaTradeSpec::Cds(c) => {
                    push(&mut times, c.start_time);
                    for (j, &tp) in c.payment_times.iter().enumerate() {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        push(&mut times, 0.5 * (s_j + tp));
                        push(&mut times, tp);
                    }
                }
            }
        }
        for pol in berm_policies {
            pol.ex_times.iter().for_each(|&te| push(&mut times, te));
            for sw in &pol.ex_swaps {
                push(&mut times, sw.start_time);
                sw.payment_times.iter().for_each(|&tp| push(&mut times, tp));
            }
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        let dfs = curves
            .iter()
            .map(|c| times.iter().map(|&t| c.discount_factor(t)).collect())
            .collect();
        Self { times, dfs }
    }

    #[inline]
    pub(crate) fn get(&self, curves: &[SimdZeroCurve], ccy_idx: usize, t: f64) -> TapeVar8 {
        let key = if t == 0.0 { 0.0 } else { t };
        match self.times.binary_search_by(|a| a.total_cmp(&key)) {
            Ok(idx) => self.dfs[ccy_idx][idx],
            Err(_) => curves[ccy_idx].discount_factor(key),
        }
    }
}

enum SimdZetaCurrency {
    HullWhiteConst {
        unit_ir: IrLgm1fParametrization<f64>,
        vol_sq: TapeVar8,
    },
    LgmPiecewise {
        grid: CgXvaIrLgmGridSpec,
        alpha_sq: Vec<TapeVar8>,
    },
}

impl SimdZetaCurrency {
    fn eval(&self, t: f64) -> TapeVar8 {
        if t <= 0.0 {
            return TapeVar8::zero();
        }
        match self {
            Self::HullWhiteConst { unit_ir, vol_sq } => *vol_sq * unit_ir.zeta(t),
            Self::LgmPiecewise { grid, alpha_sq } => {
                let mut acc = TapeVar8::zero();
                for (k, &a_sq) in alpha_sq.iter().enumerate() {
                    let ov = grid.bucket_overlap(k, t);
                    if ov > 0.0 {
                        let term = a_sq * ov;
                        acc = if acc.idx == CONST_IDX {
                            term
                        } else {
                            acc + term
                        };
                    }
                }
                acc
            }
        }
    }
}

/// Prefix-recorded cache of $\zeta_c(t)$ supporting both legacy constant Hull-White
/// ($\zeta_c(t) = (\sigma^{\mathrm{IR}}_c)^2 \tilde{\zeta}_c(t)$) and multi-bucket
/// piecewise-constant LGM1F ($\zeta_c(t) = \sum_{k=0}^{n_c - 1} \alpha_{c, k}^2 \Delta_{c, k}(t)$)
/// with pure-`f64` bucket overlaps recorded once before [`SimdTapeScope::set_mark`].
pub(crate) struct SimdZetaCache {
    times: Vec<f64>,
    currencies: Vec<SimdZetaCurrency>,
    zetas: Vec<Vec<TapeVar8>>,
}

impl SimdZetaCache {
    pub(crate) fn build(
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        handles: &SimdTapeInputHandles,
        times: &[f64],
    ) -> Result<Self, CamAmcCubeError> {
        let n_ccy = market.zero_curves.len();
        let mut currencies = Vec::with_capacity(n_ccy);
        let mut zetas = Vec::with_capacity(n_ccy);
        for c in 0..n_ccy {
            let cur = if let Some(grid) = extensions.ir_lgm_grid(c) {
                let alpha_sq: Vec<TapeVar8> =
                    handles.ir_lgm_alphas[c].iter().map(|&a| a * a).collect();
                SimdZetaCurrency::LgmPiecewise {
                    grid: grid.clone(),
                    alpha_sq,
                }
            } else {
                let unit_ir =
                    IrLgm1fParametrization::from_hull_white_constant(market.ir_reversions[c], 1.0)?;
                let vol_sq = handles.ir_vols[c] * handles.ir_vols[c];
                SimdZetaCurrency::HullWhiteConst { unit_ir, vol_sq }
            };
            let row = times.iter().map(|&t| cur.eval(t)).collect();
            currencies.push(cur);
            zetas.push(row);
        }
        Ok(Self {
            times: times.to_vec(),
            currencies,
            zetas,
        })
    }

    #[inline]
    pub(crate) fn get(&self, ccy_idx: usize, t: f64) -> TapeVar8 {
        if t <= 0.0 {
            return TapeVar8::zero();
        }
        let key = if t == 0.0 { 0.0 } else { t };
        match self.times.binary_search_by(|a| a.total_cmp(&key)) {
            Ok(idx) => self.zetas[ccy_idx][idx],
            Err(_) => self.currencies[ccy_idx].eval(key),
        }
    }
}

/// Exact Gaussian transition step over 8-lane [`TapeVar8`] mirroring
/// [`ql_models::CrossAssetStep`]. Curve-dependent FX carry drifts and vol-dependent
/// drifts/Cholesky diffusion factors carry active prefix `TapeVar8` nodes; IR transition
/// matrices $A_k$ remain pure `f64` constants.
pub(crate) struct SimdCrossAssetStep {
    state_dim: usize,
    active_rank: usize,
    a_matrix: Vec<f64>,
    drift: Vec<TapeVar8>,
    diffusion_sqrt: Vec<TapeVar8>,
}

impl SimdCrossAssetStep {
    #[inline]
    pub(crate) fn advance(&self, curr: &[TapeVar8], draws: &[TapeVar8], next: &mut [TapeVar8]) {
        let d = self.state_dim;
        let cols = self.active_rank.min(draws.len());
        let acc_add = |acc: TapeVar8, term: TapeVar8| {
            if acc.idx == CONST_IDX {
                term
            } else {
                acc + term
            }
        };
        for (r, next_slot) in next.iter_mut().enumerate().take(d) {
            let row_off = r * d;
            let (mut active_acc, mut const_acc) = if self.drift[r].idx == CONST_IDX {
                (TapeVar8::zero(), self.drift[r].val())
            } else {
                (self.drift[r], F64x8::splat(0.0))
            };
            for (c, &s) in curr.iter().enumerate().take(d) {
                let a_rc = self.a_matrix[row_off + c];
                if a_rc != 0.0 {
                    if s.idx == CONST_IDX {
                        const_acc += s.val() * F64x8::splat(a_rc);
                    } else if a_rc == 1.0 {
                        active_acc = acc_add(active_acc, s);
                    } else {
                        active_acc = acc_add(active_acc, s * a_rc);
                    }
                }
            }
            for (c, &z) in draws.iter().enumerate().take(cols) {
                let l_rc = self.diffusion_sqrt[row_off + c];
                if l_rc.idx != CONST_IDX {
                    active_acc = acc_add(active_acc, l_rc * z.val());
                } else {
                    let l_val = l_rc.val();
                    if l_val.to_array()[0] != 0.0 {
                        if z.idx == CONST_IDX {
                            const_acc += z.val() * l_val;
                        } else {
                            active_acc = acc_add(active_acc, z * l_val);
                        }
                    }
                }
            }
            *next_slot = if active_acc.idx == CONST_IDX {
                TapeVar8::from_simd(const_acc)
            } else {
                active_acc + const_acc
            };
        }
    }
}

pub(crate) struct SimdCrossAssetPropagator {
    steps: Vec<SimdCrossAssetStep>,
}

impl SimdCrossAssetPropagator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_f64_propagator_with_params(
        prop_f64: &CrossAssetStepPropagator<f64>,
        cam_f64: &CrossAssetModel<f64>,
        curves_f64: &[ql_curves::ZeroCurve<f64>],
        sim_times: &[f64],
        curves_8: &[SimdZeroCurve],
        df_cache: &SimdDiscountCache,
        vol_deltas: &[TapeVar8],
        vol_jacs: &PropagatorVolJacobians,
    ) -> Self {
        let n_ccy = cam_f64.num_currencies();
        let n_vol = vol_jacs.n_vol;
        let mut steps = Vec::with_capacity(prop_f64.num_steps());
        for (k, step_f64) in prop_f64.steps().iter().enumerate() {
            let (s, t) = (sim_times[k], sim_times[k + 1]);
            let d = step_f64.state_dim;
            let mut drift: Vec<TapeVar8> = step_f64
                .drift
                .iter()
                .map(|&v| TapeVar8::from_f64(v))
                .collect();
            if n_ccy > 1 {
                let dom_ratio_8 = df_cache.get(curves_8, 0, s) / df_cache.get(curves_8, 0, t);
                let dom_ratio_f =
                    curves_f64[0].discount_factor(s) / curves_f64[0].discount_factor(t);
                for j in 0..(n_ccy - 1) {
                    let ccy = j + 1;
                    let p_fx = cam_f64.fx_state_idx(j);
                    let carry_8 = (dom_ratio_8
                        * (df_cache.get(curves_8, ccy, t) / df_cache.get(curves_8, ccy, s)))
                    .ln();
                    let carry_f = (dom_ratio_f
                        * (curves_f64[ccy].discount_factor(t)
                            / curves_f64[ccy].discount_factor(s)))
                    .ln();
                    drift[p_fx] = carry_8 + (step_f64.drift[p_fx] - carry_f);
                }
            }
            for r in 0..d {
                let mut acc = drift[r];
                for v in 0..n_vol {
                    let dv = vol_jacs.d_drift[k][v * d + r];
                    if dv != 0.0 {
                        acc += vol_deltas[v] * dv;
                    }
                }
                drift[r] = acc;
            }
            let mut diffusion_sqrt: Vec<TapeVar8> = step_f64
                .diffusion_sqrt
                .iter()
                .map(|&v| TapeVar8::from_f64(v))
                .collect();
            for r in 0..d {
                for c in 0..step_f64.active_rank {
                    let idx = r * d + c;
                    let mut acc = diffusion_sqrt[idx];
                    for v in 0..n_vol {
                        let dl = vol_jacs.d_l[k][v * d * d + idx];
                        if dl != 0.0 {
                            acc += vol_deltas[v] * dl;
                        }
                    }
                    diffusion_sqrt[idx] = acc;
                }
            }
            steps.push(SimdCrossAssetStep {
                state_dim: d,
                active_rank: step_f64.active_rank,
                a_matrix: step_f64.a_matrix.clone(),
                drift,
                diffusion_sqrt,
            });
        }
        Self { steps }
    }

    #[inline]
    pub(crate) fn step(&self, k: usize) -> &SimdCrossAssetStep {
        &self.steps[k]
    }
}

// ---------------------------------------------------------------------------
// 8-Lane SIMD Trade Valuation Context under Q^{N_0}
// ---------------------------------------------------------------------------

pub(crate) struct SimdPricingCtx<'a> {
    pub(crate) cam: &'a CrossAssetModel<f64>,
    pub(crate) curves: &'a [SimdZeroCurve],
    pub(crate) df_cache: &'a SimdDiscountCache,
    pub(crate) zeta_cache: &'a SimdZetaCache,
    pub(crate) precomp: &'a TradeEvalPrecomp<TapeVar8>,
}

impl FloatingCurve<TapeVar8> for (&SimdPricingCtx<'_>, usize) {
    fn bond(&self, t: f64, end: f64, z: TapeVar8) -> TapeVar8 {
        self.0.discount_bond(self.1, t, end, z)
    }
    fn growth(&self, t: f64, z: TapeVar8, start: f64, end: f64) -> TapeVar8 {
        if start == end {
            return TapeVar8::zero();
        }
        let &(ctx, c) = self;
        let ir = &ctx.cam.ir[c];
        let curve = &ctx.curves[c];
        let b = curve.zero_rate(end);
        let carry = if start == 0. {
            b * end
        } else {
            let a = curve.zero_rate(start);
            (b - a) * end + a * (end - start)
        };
        let dh = ir.h_increment(start, end);
        let convex = ctx.zeta_cache.get(c, t) * (0.5 * dh * (ir.h(start) + ir.h(end)));
        (carry + z * dh + convex).exp_m1()
    }
    fn difference(gap: TapeVar8, base: TapeVar8, precise: impl FnOnce() -> TapeVar8) -> TapeVar8 {
        let (x, y) = (gap.to_array(), base.to_array());
        let mask: [bool; 8] =
            std::array::from_fn(|i| x[i].abs() <= crate::cube::SMALL_INTEREST * y[i].abs());
        if !mask.contains(&true) {
            return gap;
        }
        let stable = precise();
        if !mask.contains(&false) {
            return stable;
        }
        TapeVar8::from_array(mask.map(|m| if m { 1. } else { -1. })).select_ge_zero(stable, gap)
    }
}
impl SimdPricingCtx<'_> {
    #[inline]
    pub(crate) fn discount_bond(
        &self,
        ccy_idx: usize,
        t: f64,
        big_t: f64,
        z_t: TapeVar8,
    ) -> TapeVar8 {
        if big_t == t {
            return TapeVar8::one();
        }
        let ir = &self.cam.ir[ccy_idx];
        let (ht, h_big_t) = (ir.h(t), ir.h(big_t));
        let dh = ir.h_increment(t, big_t);
        let convex = self.zeta_cache.get(ccy_idx, t) * (-0.5 * dh * (h_big_t + ht));
        let df_big_t = self.df_cache.get(self.curves, ccy_idx, big_t);
        let stoch = (z_t * (-dh) + convex).exp();
        if t == 0.0 {
            df_big_t * stoch
        } else {
            (df_big_t / self.df_cache.get(self.curves, ccy_idx, t)) * stoch
        }
    }

    #[inline]
    pub(crate) fn fx_spot(&self, state: &[TapeVar8], ccy_idx: usize) -> TapeVar8 {
        if ccy_idx == 0 {
            TapeVar8::one()
        } else {
            state[self.cam.fx_state_idx(ccy_idx - 1)].exp()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn floating_leg_unit_pv(
        &self,
        ccy_idx: usize,
        start_time: f64,
        payment_times: &[f64],
        accruals: &[f64],
        spread: f64,
        t_m: f64,
        z_now: TapeVar8,
        z_at_reset: impl FnMut(f64) -> Option<TapeVar8>,
    ) -> TapeVar8 {
        let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
            return TapeVar8::zero();
        };
        let s_first = if first_idx == 0 {
            start_time
        } else {
            payment_times[first_idx - 1]
        };
        let t_first = payment_times[first_idx];
        let Some(&t_last) = payment_times.last() else {
            return TapeVar8::zero();
        };
        let mut pv = (self, ccy_idx)
            .leg(t_m, z_now, s_first, t_first, t_last, z_at_reset)
            .value;
        if spread != 0.0 {
            let mut spread_pv = TapeVar8::zero();
            for j in first_idx..payment_times.len() {
                spread_pv +=
                    self.discount_bond(ccy_idx, t_m, payment_times[j], z_now) * accruals[j];
            }
            pv += spread_pv * spread;
        }
        pv
    }

    fn fixed_leg_unit_pv(
        &self,
        ccy_idx: usize,
        payment_times: &[f64],
        accruals: &[f64],
        fixed_rate: f64,
        t_m: f64,
        z_now: TapeVar8,
    ) -> TapeVar8 {
        let mut fixed_pv = TapeVar8::zero();
        for (&tp, &tau) in payment_times.iter().zip(accruals) {
            if tp > t_m + time_tol(tp) {
                fixed_pv += self.discount_bond(ccy_idx, t_m, tp, z_now) * tau;
            }
        }
        fixed_pv * fixed_rate
    }

    #[allow(clippy::too_many_arguments)]
    fn xccy_leg_pv(
        &self,
        ccy_idx: usize,
        notional: f64,
        start_time: f64,
        payment_times: &[f64],
        accruals: &[f64],
        leg: XccyLegKind<f64>,
        exchange_initial: bool,
        exchange_final: bool,
        t_m: f64,
        z_now: TapeVar8,
        z_at_reset: impl FnMut(f64) -> Option<TapeVar8>,
    ) -> TapeVar8 {
        let Some(&t_last) = payment_times.last() else {
            return TapeVar8::zero();
        };
        if t_m >= t_last - time_tol(t_last) {
            return TapeVar8::zero();
        }
        let mut unit_pv = match leg {
            XccyLegKind::Fixed { rate } => {
                self.fixed_leg_unit_pv(ccy_idx, payment_times, accruals, rate, t_m, z_now)
            }
            XccyLegKind::Floating { spread } => self.floating_leg_unit_pv(
                ccy_idx,
                start_time,
                payment_times,
                accruals,
                spread,
                t_m,
                z_now,
                z_at_reset,
            ),
        };
        if exchange_final {
            unit_pv += self.discount_bond(ccy_idx, t_m, t_last, z_now);
        }
        if exchange_initial && t_m < start_time - time_tol(start_time) {
            unit_pv -= self.discount_bond(ccy_idx, t_m, start_time, z_now);
        }
        unit_pv * notional
    }

    pub(crate) fn eval_vanilla_swap(
        &self,
        s: &CamVanillaSwap<f64>,
        t_m: f64,
        state: &[TapeVar8],
        mut z_at_reset: impl FnMut(usize, f64) -> Option<TapeVar8>,
    ) -> TapeVar8 {
        let Some(&t_last) = s.payment_times.last() else {
            return TapeVar8::zero();
        };
        if t_m >= t_last - time_tol(t_last) {
            return TapeVar8::zero();
        }
        let z_c = state[self.cam.ir_state_idx(s.ccy_idx)];
        let float_pv = self.floating_leg_unit_pv(
            s.ccy_idx,
            s.start_time,
            &s.payment_times,
            &s.accruals,
            0.0,
            t_m,
            z_c,
            |ts| z_at_reset(s.ccy_idx, ts),
        );
        let fixed_pv = self.fixed_leg_unit_pv(
            s.ccy_idx,
            &s.payment_times,
            &s.accruals,
            s.fixed_rate,
            t_m,
            z_c,
        );
        let ccy_pv = (if s.is_payer {
            float_pv - fixed_pv
        } else {
            fixed_pv - float_pv
        }) * s.notional;
        ccy_pv * self.fx_spot(state, s.ccy_idx)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_trade(
        &self,
        trade_idx: usize,
        trade: &CgXvaTradeSpec,
        eval_idx: usize,
        t_m: f64,
        state: &[TapeVar8],
        mut state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    ) -> TapeVar8 {
        match (trade, &self.precomp.entries[trade_idx]) {
            (CgXvaTradeSpec::VanillaSwap(s), _) => {
                self.eval_vanilla_swap(s, t_m, state, |ccy, ts| {
                    state_at_time(self.cam.ir_state_idx(ccy), ts)
                })
            }
            (CgXvaTradeSpec::FxForward(f), _) => {
                if t_m >= f.maturity - time_tol(f.maturity) {
                    return TapeVar8::zero();
                }
                let z0 = state[self.cam.ir_state_idx(0)];
                let zf = state[self.cam.ir_state_idx(f.foreign_ccy_idx)];
                let s_fx = self.fx_spot(state, f.foreign_ccy_idx);
                let p0 = self.discount_bond(0, t_m, f.maturity, z0);
                let pf = self.discount_bond(f.foreign_ccy_idx, t_m, f.maturity, zf);
                let raw = s_fx * pf * f.foreign_notional - p0 * f.domestic_notional;
                if f.receive_foreign { raw } else { -raw }
            }
            (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
                let z0 = state[self.cam.ir_state_idx(0)];
                let zf = state[self.cam.ir_state_idx(x.foreign_ccy_idx)];
                let s_fx = self.fx_spot(state, x.foreign_ccy_idx);
                let dom_pv = self.xccy_leg_pv(
                    0,
                    x.domestic_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.domestic_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    t_m,
                    z0,
                    |ts| state_at_time(self.cam.ir_state_idx(0), ts),
                );
                let for_pv = self.xccy_leg_pv(
                    x.foreign_ccy_idx,
                    x.foreign_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    t_m,
                    zf,
                    |ts| state_at_time(self.cam.ir_state_idx(x.foreign_ccy_idx), ts),
                );
                let diff = s_fx * for_pv - dom_pv;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
                if t_m >= opt.expiry - time_tol(opt.expiry) {
                    return TapeVar8::zero();
                }
                let z0 = state[self.cam.ir_state_idx(0)];
                let zf = state[self.cam.ir_state_idx(opt.foreign_ccy_idx)];
                let s_fx = self.fx_spot(state, opt.foreign_ccy_idx);
                let d_dom = self.discount_bond(0, t_m, opt.expiry, z0);
                let d_for = self.discount_bond(opt.foreign_ccy_idx, t_m, opt.expiry, zf);
                let s_df = s_fx * d_for;
                let k_dd = d_dom * opt.strike;
                let std = std_per_eval[eval_idx].unwrap_or_else(TapeVar8::zero);
                let unit_pv = if needs_scalar_black(s_df, k_dd, std) {
                    lift_fx_option(s_df, k_dd, std, |f, k, s| {
                        [crate::cg_xva_extensions::fx_option_value(
                            f,
                            k,
                            s,
                            opt.is_call,
                        )]
                    })[0]
                } else {
                    let d1 = ((s_df / k_dd).ln() + std * std * 0.5) / std;
                    let d2 = d1 - std;
                    if opt.is_call {
                        s_df * d1.norm_cdf() - k_dd * d2.norm_cdf()
                    } else {
                        k_dd * (-d2).norm_cdf() - s_df * (-d1).norm_cdf()
                    }
                };
                let signed_notional = if opt.is_long {
                    opt.foreign_notional
                } else {
                    -opt.foreign_notional
                };
                unit_pv * signed_notional
            }
            (
                CgXvaTradeSpec::MtmResetXccy(x),
                TradePrecompEntry::MtmResetXccy { conv_per_eval },
            ) => {
                let n_periods = x.payment_times.len();
                let Some(&t_last) = x.payment_times.last() else {
                    return TapeVar8::zero();
                };
                if t_m >= t_last - time_tol(t_last) {
                    return TapeVar8::zero();
                }
                let f_ccy = x.foreign_ccy_idx;
                let z0 = state[self.cam.ir_state_idx(0)];
                let zf = state[self.cam.ir_state_idx(f_ccy)];
                let s_fx = self.fx_spot(state, f_ccy);
                let for_pv = self.xccy_leg_pv(
                    f_ccy,
                    x.foreign_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    t_m,
                    zf,
                    |ts| state_at_time(self.cam.ir_state_idx(f_ccy), ts),
                );
                let for_dom_pv = s_fx * for_pv;

                let Some(first_idx) = x
                    .payment_times
                    .iter()
                    .position(|&tp| tp > t_m + time_tol(tp))
                else {
                    return TapeVar8::zero();
                };
                let conv = &conv_per_eval[eval_idx];
                let mut dom_pv = TapeVar8::zero();
                if x.exchange_initial_notional && t_m < x.start_time - time_tol(x.start_time) {
                    dom_pv -= s_fx
                        * self.discount_bond(f_ccy, t_m, x.start_time, zf)
                        * x.foreign_notional;
                }
                let z0_idx = self.cam.ir_state_idx(0);
                let fx_idx = self.cam.fx_state_idx(f_ccy - 1);
                for j in first_idx..n_periods {
                    let s_j = if j == 0 {
                        x.start_time
                    } else {
                        x.payment_times[j - 1]
                    };
                    let t_j = x.payment_times[j];
                    let tau_j = x.accruals[j];
                    let returns_principal = x.returns_principal(j);
                    if s_j <= t_m + time_tol(t_m) {
                        let z0_s = state_at_time(z0_idx, s_j).unwrap_or(z0);
                        let fx_s = state_at_time(fx_idx, s_j).map_or(s_fx, |v| v.exp());
                        let p0_now_tj = self.discount_bond(0, t_m, t_j, z0);
                        let coupon_plus_ret = match x.domestic_leg {
                            XccyLegKind::Fixed { rate } => {
                                let principal = if returns_principal { 1.0 } else { 0.0 };
                                p0_now_tj * (rate * tau_j + principal)
                            }
                            XccyLegKind::Floating { spread } => {
                                let p0_s_tj = self.discount_bond(0, s_j, t_j, z0_s);
                                let extra = if returns_principal { 0.0 } else { -1.0 };
                                (TapeVar8::one() / p0_s_tj + (spread * tau_j + extra)) * p0_now_tj
                            }
                        };
                        dom_pv += fx_s * coupon_plus_ret * x.foreign_notional;
                    } else {
                        let pf_sj = self.discount_bond(f_ccy, t_m, s_j, zf);
                        let p0_sj = self.discount_bond(0, t_m, s_j, z0);
                        let p0_tj = self.discount_bond(0, t_m, t_j, z0);
                        let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * conv[j];
                        match x.domestic_leg {
                            XccyLegKind::Fixed { rate } => {
                                let mult = if returns_principal {
                                    1.0 + rate * tau_j
                                } else {
                                    rate * tau_j
                                };
                                dom_pv += a_j * (x.foreign_notional * mult);
                            }
                            XccyLegKind::Floating { spread } => {
                                dom_pv += s_fx * pf_sj * x.foreign_notional;
                                let a_mult = if returns_principal {
                                    spread * tau_j
                                } else {
                                    spread * tau_j - 1.0
                                };
                                if a_mult != 0.0 {
                                    dom_pv += a_j * (x.foreign_notional * a_mult);
                                }
                            }
                        }
                    }
                    if j + 1 < n_periods {
                        dom_pv -=
                            s_fx * self.discount_bond(f_ccy, t_m, t_j, zf) * x.foreign_notional;
                    }
                }
                let diff = for_dom_pv - dom_pv;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            (
                CgXvaTradeSpec::Zciis(z),
                TradePrecompEntry::Zciis {
                    g0,
                    delta_v_per_eval,
                    ..
                },
            ) => {
                if t_m >= z.maturity - time_tol(z.maturity) {
                    return TapeVar8::zero();
                }
                let inf_comp = &self.cam.inf[z.inf_idx];
                let ccy = inf_comp.currency_idx();
                let (z_inf_idx, y_inf_idx) = self.cam.inf_state_indices(z.inf_idx);
                let z_c = state[self.cam.ir_state_idx(ccy)];
                let nom_bond = self.discount_bond(ccy, t_m, z.maturity, z_c);
                let h_inf_t = inf_comp.h(z.maturity);
                let cpi_bond = *g0
                    * (state[z_inf_idx] * h_inf_t - state[y_inf_idx] + delta_v_per_eval[eval_idx])
                        .exp()
                    * nom_bond;
                let fixed_factor = ((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp();
                let fixed_pv = nom_bond * fixed_factor;
                let ccy_pv = (if z.receive_inflation {
                    cpi_bond - fixed_pv
                } else {
                    fixed_pv - cpi_bond
                }) * z.notional;
                ccy_pv * self.fx_spot(state, ccy)
            }
            (
                CgXvaTradeSpec::Cds(c),
                TradePrecompEntry::Cds {
                    hazards,
                    dv_s_per_eval,
                    dv_s_at_start,
                    dv_t_mid_per_eval,
                    dv_t_pay_per_eval,
                    ..
                },
            ) => {
                let Some(&t_last) = c.payment_times.last() else {
                    return TapeVar8::zero();
                };
                if t_m >= t_last - time_tol(t_last) {
                    return TapeVar8::zero();
                }
                let ccy = c.ccy_idx;
                let cr_comp = &self.cam.cr[c.cr_idx];
                let (z_cr_idx, y_cr_idx) = self.cam.cr_state_indices(c.cr_idx);
                let z_cr = state[z_cr_idx];
                let y_cr = state[y_cr_idx];
                let z_c = state[self.cam.ir_state_idx(ccy)];
                let lgd = 1.0 - c.recovery_rate;
                let dv_s = &dv_s_per_eval[eval_idx];
                let dv_t_mid = &dv_t_mid_per_eval[eval_idx];
                let dv_t_pay = &dv_t_pay_per_eval[eval_idx];
                let mut raw_ccy_pv = TapeVar8::zero();
                for (j, (&t_j, &tau_j)) in c.payment_times.iter().zip(&c.accruals).enumerate() {
                    if t_m >= t_j - time_tol(t_j) {
                        continue;
                    }
                    let s_j = if j == 0 {
                        c.start_time
                    } else {
                        c.payment_times[j - 1]
                    };
                    let m_j = 0.5 * (s_j + t_j);
                    let h_tj = cr_comp.h(t_j);
                    let q_pay = (z_cr * (-h_tj) + y_cr + dv_t_pay[j] - hazards[j].pay).exp();
                    let p_pay = self.discount_bond(ccy, t_m, t_j, z_c);
                    raw_ccy_pv -= q_pay * p_pay * (c.spread * tau_j);
                    if t_m < m_j - time_tol(m_j) {
                        let h_sj = cr_comp.h(s_j);
                        let a = if s_j <= t_m + time_tol(t_m) {
                            let z_s = state_at_time(z_cr_idx, s_j).unwrap_or(z_cr);
                            let y_s = state_at_time(y_cr_idx, s_j).unwrap_or(y_cr);
                            z_s * (-h_sj) + y_s + dv_s_at_start[j]
                        } else {
                            z_cr * (-h_sj) + y_cr + dv_s[j]
                        };
                        let b = z_cr * (-h_tj) + y_cr + dv_t_mid[j];
                        let (_, _, mass) = hazards[j].project(
                            a,
                            b,
                            TapeVar8::exp,
                            TapeVar8::exp_m1,
                            TapeVar8::select_ge_zero,
                        );
                        let p_mid = self.discount_bond(ccy, t_m, m_j, z_c);
                        raw_ccy_pv += mass * p_mid * (lgd - 0.5 * c.spread * tau_j);
                    }
                }
                let signed_notional = if c.buy_protection {
                    c.notional
                } else {
                    -c.notional
                };
                raw_ccy_pv * signed_notional * self.fx_spot(state, ccy)
            }
            _ => TapeVar8::zero(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_vanilla_swap_cashflows_in_interval(
        &self,
        s: &CamVanillaSwap<f64>,
        window: CashflowWindow,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        if window.is_empty() {
            return TapeVar8::zero();
        }
        let dim = self.cam.state_dim();
        let mut total = TapeVar8::zero();
        for (j, (&tp, &tau)) in s.payment_times.iter().zip(&s.accruals).enumerate() {
            if !window.contains(tp) {
                continue;
            }
            let Some(pk) = nearest_time_index(sim_grid, tp) else {
                continue;
            };
            let state_tp = &states[pk * dim..(pk + 1) * dim];
            let s_j = if j == 0 {
                s.start_time
            } else {
                s.payment_times[j - 1]
            };
            let z_reset = nearest_time_index(sim_grid, s_j)
                .map(|rk| states[rk * dim + self.cam.ir_state_idx(s.ccy_idx)])
                .unwrap_or_else(|| state_tp[self.cam.ir_state_idx(s.ccy_idx)]);
            let cf_float = (self, s.ccy_idx)
                .coupon(s_j, tp, z_reset, TapeVar8::one())
                .0;
            let cf_fixed = TapeVar8::from_f64(s.fixed_rate * tau);
            let cf_ccy = (if s.is_payer {
                cf_float - cf_fixed
            } else {
                cf_fixed - cf_float
            }) * s.notional;
            let cf_dom = cf_ccy * self.fx_spot(state_tp, s.ccy_idx);
            if window.needs_carry(tp) {
                total += cf_dom * (n0_hi / numeraires[pk]);
            } else {
                total += cf_dom;
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_xccy_leg_cashflows_in_interval(
        &self,
        ccy_idx: usize,
        notional: f64,
        start_time: f64,
        payment_times: &[f64],
        accruals: &[f64],
        leg: XccyLegKind<f64>,
        exchange_initial: bool,
        exchange_final: bool,
        window: CashflowWindow,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        let dim = self.cam.state_dim();
        let mut total = TapeVar8::zero();
        let last_idx = payment_times.len().checked_sub(1);

        if exchange_initial
            && window.contains(start_time)
            && let Some(pk) = nearest_time_index(sim_grid, start_time)
        {
            let state_tp = &states[pk * dim..(pk + 1) * dim];
            let cf_dom = self.fx_spot(state_tp, ccy_idx) * (-notional);
            if window.needs_carry(start_time) {
                total += cf_dom * (n0_hi / numeraires[pk]);
            } else {
                total += cf_dom;
            }
        }

        for (j, (&tp, &tau)) in payment_times.iter().zip(accruals).enumerate() {
            if !window.contains(tp) {
                continue;
            }
            let Some(pk) = nearest_time_index(sim_grid, tp) else {
                continue;
            };
            let state_tp = &states[pk * dim..(pk + 1) * dim];
            let mut unit_cf = match leg {
                XccyLegKind::Fixed { rate } => TapeVar8::from_f64(rate * tau),
                XccyLegKind::Floating { spread } => {
                    let s_j = if j == 0 {
                        start_time
                    } else {
                        payment_times[j - 1]
                    };
                    let z_reset = nearest_time_index(sim_grid, s_j)
                        .map(|rk| states[rk * dim + self.cam.ir_state_idx(ccy_idx)])
                        .unwrap_or_else(|| state_tp[self.cam.ir_state_idx(ccy_idx)]);
                    (self, ccy_idx).coupon(s_j, tp, z_reset, TapeVar8::one()).0 + spread * tau
                }
            };
            if exchange_final && Some(j) == last_idx {
                unit_cf += TapeVar8::one();
            }
            let cf_dom = unit_cf * notional * self.fx_spot(state_tp, ccy_idx);
            if window.needs_carry(tp) {
                total += cf_dom * (n0_hi / numeraires[pk]);
            } else {
                total += cf_dom;
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_trade_cashflows_in_interval(
        &self,
        trade_idx: usize,
        trade: &CgXvaTradeSpec,
        window: CashflowWindow,
        sim_grid: &[f64],
        states: &[TapeVar8],
        numeraires: &[TapeVar8],
        n0_hi: TapeVar8,
    ) -> TapeVar8 {
        if window.is_empty() {
            return TapeVar8::zero();
        }
        let dim = self.cam.state_dim();
        match (trade, &self.precomp.entries[trade_idx]) {
            (CgXvaTradeSpec::VanillaSwap(s), _) => self.eval_vanilla_swap_cashflows_in_interval(
                s, window, sim_grid, states, numeraires, n0_hi,
            ),
            (CgXvaTradeSpec::FxForward(f), _) => {
                if !window.contains(f.maturity) {
                    return TapeVar8::zero();
                }
                let Some(pk) = nearest_time_index(sim_grid, f.maturity) else {
                    return TapeVar8::zero();
                };
                let state_tp = &states[pk * dim..(pk + 1) * dim];
                let s_fx = self.fx_spot(state_tp, f.foreign_ccy_idx);
                let raw = s_fx * f.foreign_notional - f.domestic_notional;
                let cf_dom = if f.receive_foreign { raw } else { -raw };
                if window.needs_carry(f.maturity) {
                    cf_dom * (n0_hi / numeraires[pk])
                } else {
                    cf_dom
                }
            }
            (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
                let dom_cf = self.eval_xccy_leg_cashflows_in_interval(
                    0,
                    x.domestic_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.domestic_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    window,
                    sim_grid,
                    states,
                    numeraires,
                    n0_hi,
                );
                let for_cf = self.eval_xccy_leg_cashflows_in_interval(
                    x.foreign_ccy_idx,
                    x.foreign_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    window,
                    sim_grid,
                    states,
                    numeraires,
                    n0_hi,
                );
                let diff = for_cf - dom_cf;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            (CgXvaTradeSpec::FxOption(opt), _) => {
                if !window.contains(opt.expiry) {
                    return TapeVar8::zero();
                }
                let Some(pk) = nearest_time_index(sim_grid, opt.expiry) else {
                    return TapeVar8::zero();
                };
                let state_tp = &states[pk * dim..(pk + 1) * dim];
                let s_fx = self.fx_spot(state_tp, opt.foreign_ccy_idx);
                let diff = s_fx - opt.strike;
                let payoff = if opt.is_call {
                    diff.select_ge_zero(diff, TapeVar8::zero())
                } else {
                    diff.select_ge_zero(TapeVar8::zero(), -diff)
                };
                let signed_notional = if opt.is_long {
                    opt.foreign_notional
                } else {
                    -opt.foreign_notional
                };
                let cf_dom = payoff * signed_notional;
                if window.needs_carry(opt.expiry) {
                    cf_dom * (n0_hi / numeraires[pk])
                } else {
                    cf_dom
                }
            }
            (CgXvaTradeSpec::MtmResetXccy(x), _) => {
                let f_ccy = x.foreign_ccy_idx;
                let for_cf = self.eval_xccy_leg_cashflows_in_interval(
                    f_ccy,
                    x.foreign_notional,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    window,
                    sim_grid,
                    states,
                    numeraires,
                    n0_hi,
                );
                let z0_idx = self.cam.ir_state_idx(0);
                let n_periods = x.payment_times.len();
                let mut dom_cf = TapeVar8::zero();
                if x.exchange_initial_notional
                    && window.contains(x.start_time)
                    && let Some(pk) = nearest_time_index(sim_grid, x.start_time)
                {
                    let st_tp = &states[pk * dim..(pk + 1) * dim];
                    let cf = self.fx_spot(st_tp, f_ccy) * (-x.foreign_notional);
                    if window.needs_carry(x.start_time) {
                        dom_cf += cf * (n0_hi / numeraires[pk]);
                    } else {
                        dom_cf += cf;
                    }
                }
                for (j, (&tp, &tau)) in x.payment_times.iter().zip(&x.accruals).enumerate() {
                    if !window.contains(tp) {
                        continue;
                    }
                    let Some(pk) = nearest_time_index(sim_grid, tp) else {
                        continue;
                    };
                    let st_tp = &states[pk * dim..(pk + 1) * dim];
                    let s_j = if j == 0 {
                        x.start_time
                    } else {
                        x.payment_times[j - 1]
                    };
                    let (z0_s, fx_s) = if let Some(rk) = nearest_time_index(sim_grid, s_j) {
                        let st_r = &states[rk * dim..(rk + 1) * dim];
                        (st_r[z0_idx], self.fx_spot(st_r, f_ccy))
                    } else {
                        (st_tp[z0_idx], self.fx_spot(st_tp, f_ccy))
                    };
                    let returns_principal = x.returns_principal(j);
                    let mut cf_j = match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let principal = if returns_principal { 1.0 } else { 0.0 };
                            fx_s * (x.foreign_notional * (rate * tau + principal))
                        }
                        XccyLegKind::Floating { spread } => {
                            let p0_s_tp = self.discount_bond(0, s_j, tp, z0_s);
                            let extra = if returns_principal { 0.0 } else { -1.0 };
                            fx_s * (TapeVar8::one() / p0_s_tp + (spread * tau + extra))
                                * x.foreign_notional
                        }
                    };
                    if j + 1 < n_periods {
                        cf_j -= self.fx_spot(st_tp, f_ccy) * x.foreign_notional;
                    }
                    if window.needs_carry(tp) {
                        dom_cf += cf_j * (n0_hi / numeraires[pk]);
                    } else {
                        dom_cf += cf_j;
                    }
                }
                let diff = for_cf - dom_cf;
                if x.receive_foreign_leg { diff } else { -diff }
            }
            (
                CgXvaTradeSpec::Zciis(z),
                TradePrecompEntry::Zciis {
                    g0, delta_v_mat, ..
                },
            ) => {
                if !window.contains(z.maturity) {
                    return TapeVar8::zero();
                }
                let Some(pk) = nearest_time_index(sim_grid, z.maturity) else {
                    return TapeVar8::zero();
                };
                let st_tp = &states[pk * dim..(pk + 1) * dim];
                let inf_comp = &self.cam.inf[z.inf_idx];
                let ccy = inf_comp.currency_idx();
                let (z_inf_idx, y_inf_idx) = self.cam.inf_state_indices(z.inf_idx);
                let index_ratio = *g0
                    * (st_tp[z_inf_idx] * inf_comp.h(z.maturity) - st_tp[y_inf_idx] + *delta_v_mat)
                        .exp();
                let fixed_factor = ((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp();
                let cf_ccy = (if z.receive_inflation {
                    index_ratio - fixed_factor
                } else {
                    TapeVar8::from_f64(fixed_factor) - index_ratio
                }) * z.notional;
                let cf_dom = cf_ccy * self.fx_spot(st_tp, ccy);
                if window.needs_carry(z.maturity) {
                    cf_dom * (n0_hi / numeraires[pk])
                } else {
                    cf_dom
                }
            }
            (
                CgXvaTradeSpec::Cds(c),
                TradePrecompEntry::Cds {
                    hazards,
                    dv_s_at_start,
                    dv_t_mid_at_mid,
                    dv_t_pay_at_pay,
                    ..
                },
            ) => {
                let ccy = c.ccy_idx;
                let cr_comp = &self.cam.cr[c.cr_idx];
                let (z_cr_idx, y_cr_idx) = self.cam.cr_state_indices(c.cr_idx);
                let lgd = 1.0 - c.recovery_rate;
                let signed_notional = if c.buy_protection {
                    c.notional
                } else {
                    -c.notional
                };
                let mut total = TapeVar8::zero();
                for (j, (&t_j, &tau_j)) in c.payment_times.iter().zip(&c.accruals).enumerate() {
                    let s_j = if j == 0 {
                        c.start_time
                    } else {
                        c.payment_times[j - 1]
                    };
                    let m_j = 0.5 * (s_j + t_j);
                    let h_sj = cr_comp.h(s_j);
                    let h_tj = cr_comp.h(t_j);
                    if window.contains(m_j)
                        && let Some(pk_mid) = nearest_time_index(sim_grid, m_j)
                    {
                        let st_mid = &states[pk_mid * dim..(pk_mid + 1) * dim];
                        let (z_s, y_s) = if let Some(rk) = nearest_time_index(sim_grid, s_j) {
                            let st_s = &states[rk * dim..(rk + 1) * dim];
                            (st_s[z_cr_idx], st_s[y_cr_idx])
                        } else {
                            (st_mid[z_cr_idx], st_mid[y_cr_idx])
                        };
                        let a = z_s * (-h_sj) + y_s + dv_s_at_start[j];
                        let b = st_mid[z_cr_idx] * (-h_tj) + st_mid[y_cr_idx] + dv_t_mid_at_mid[j];
                        let (_, _, mass) = hazards[j].project(
                            a,
                            b,
                            TapeVar8::exp,
                            TapeVar8::exp_m1,
                            TapeVar8::select_ge_zero,
                        );
                        let cf_dom = mass
                            * (signed_notional * (lgd - 0.5 * c.spread * tau_j))
                            * self.fx_spot(st_mid, ccy);
                        if window.needs_carry(m_j) {
                            total += cf_dom * (n0_hi / numeraires[pk_mid]);
                        } else {
                            total += cf_dom;
                        }
                    }
                    if window.contains(t_j)
                        && let Some(pk_pay) = nearest_time_index(sim_grid, t_j)
                    {
                        let st_pay = &states[pk_pay * dim..(pk_pay + 1) * dim];
                        let q_pay =
                            (st_pay[z_cr_idx] * (-h_tj) + st_pay[y_cr_idx] + dv_t_pay_at_pay[j]
                                - hazards[j].pay)
                                .exp();
                        let cf_dom = q_pay
                            * (-signed_notional * c.spread * tau_j)
                            * self.fx_spot(st_pay, ccy);
                        if window.needs_carry(t_j) {
                            total += cf_dom * (n0_hi / numeraires[pk_pay]);
                        } else {
                            total += cf_dom;
                        }
                    }
                }
                total
            }
            _ => TapeVar8::zero(),
        }
    }
}

#[inline]
pub(crate) fn eval_numeraire_simd(
    ht: f64,
    half_h2_z: TapeVar8,
    df_t: TapeVar8,
    t: f64,
    z_t: TapeVar8,
) -> TapeVar8 {
    if t <= 0.0 {
        TapeVar8::one()
    } else {
        (z_t * ht + half_h2_z).exp() / df_t
    }
}

// ---------------------------------------------------------------------------
// Per-Chunk Masked Adjoint Propagation & Deterministic Lane Reduction
// ---------------------------------------------------------------------------

pub(crate) struct ChunkSweepCtx {
    pub(crate) chunk_base_len: usize,
    pub(crate) mark: usize,
    pub(crate) base_path: usize,
    pub(crate) valid_lanes: usize,
    pub(crate) n_paths: usize,
    pub(crate) active_seed: F64x8,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_chunk_metric(
    acc: &mut SimdAdjointAccumulator,
    ctx: &ChunkSweepCtx,
    peak_tape_ops: &mut usize,
    v_chunk: &[TapeVar8],
    cf_chunk: &[TapeVar8],
    n0_chunk: &[TapeVar8],
    states_chunk: &[TapeVar8],
    exp_to_sim: &[usize],
    state_dim: usize,
    alpha_beta: Option<(&[f64], &[f64])>,
    cf_cot: Option<&[f64]>,
    extra_pairs: &[(&[TapeVar8], &[f64])],
    gamma_state: Option<&[f64]>,
    berm_seeds: &[(TapeVar8, F64x8)],
) -> Result<(), CamAmcCubeError> {
    let mut lin = TapeVar8::zero();
    let mut any_nonzero = false;
    let push_term = |lin: &mut TapeVar8, term: TapeVar8| {
        *lin = if lin.idx == CONST_IDX {
            term
        } else {
            *lin + term
        };
    };

    if let Some((al, be)) = alpha_beta {
        for m in 0..v_chunk.len() {
            let mut a_arr = [0.0_f64; CG_XVA_SIMD_LANES];
            let mut b_arr = [0.0_f64; CG_XVA_SIMD_LANES];
            for lane in 0..ctx.valid_lanes {
                let idx = m * ctx.n_paths + ctx.base_path + lane;
                let (a, b) = (al[idx], be[idx]);
                a_arr[lane] = a;
                b_arr[lane] = b;
                if a != 0.0 || b != 0.0 {
                    any_nonzero = true;
                }
            }
            if v_chunk[m].idx != CONST_IDX {
                push_term(&mut lin, v_chunk[m] * F64x8::from_array(a_arr));
            }
            if n0_chunk[m].idx != CONST_IDX {
                push_term(&mut lin, n0_chunk[m] * F64x8::from_array(b_arr));
            }
        }
    }
    if let Some(cf_w) = cf_cot {
        for (m, &cf_var) in cf_chunk.iter().enumerate() {
            let mut c_arr = [0.0_f64; CG_XVA_SIMD_LANES];
            for lane in 0..ctx.valid_lanes {
                let c = cf_w[m * ctx.n_paths + ctx.base_path + lane];
                c_arr[lane] = c;
                if c != 0.0 {
                    any_nonzero = true;
                }
            }
            if cf_var.idx != CONST_IDX {
                push_term(&mut lin, cf_var * F64x8::from_array(c_arr));
            }
        }
    }
    for &(vars, wts) in extra_pairs {
        if vars.is_empty() || wts.is_empty() {
            continue;
        }
        for (m, &var) in vars.iter().enumerate() {
            if var.idx == CONST_IDX {
                continue;
            }
            let mut w_arr = [0.0_f64; CG_XVA_SIMD_LANES];
            let mut nz = false;
            for lane in 0..ctx.valid_lanes {
                let w = wts[m * ctx.n_paths + ctx.base_path + lane];
                w_arr[lane] = w;
                nz |= w != 0.0;
            }
            if nz {
                any_nonzero = true;
                push_term(&mut lin, var * F64x8::from_array(w_arr));
            }
        }
    }
    if let Some(gs) = gamma_state
        && !gs.is_empty()
    {
        for (m, &sim_k) in exp_to_sim.iter().enumerate() {
            let s_off = sim_k * state_dim;
            for d in 0..state_dim {
                let mut g_arr = [0.0_f64; CG_XVA_SIMD_LANES];
                for lane in 0..ctx.valid_lanes {
                    let g = gs[(m * ctx.n_paths + ctx.base_path + lane) * state_dim + d];
                    g_arr[lane] = g;
                    if g != 0.0 {
                        any_nonzero = true;
                    }
                }
                let st_var = states_chunk[s_off + d];
                if st_var.idx != CONST_IDX {
                    push_term(&mut lin, st_var * F64x8::from_array(g_arr));
                }
            }
        }
    }
    for &(y_ex, w) in berm_seeds {
        if y_ex.idx != CONST_IDX {
            any_nonzero = true;
            push_term(&mut lin, y_ex * w);
        }
    }

    SimdTapeScope::with_active(|tape| -> Result<(), CamAmcCubeError> {
        *peak_tape_ops = (*peak_tape_ops).max(tape.len());
        if any_nonzero && lin.idx != CONST_IDX {
            acc.try_propagate_to_mark_with_seed(tape, lin, ctx.active_seed)
                .map_err(|e| CamAmcCubeError::InvalidConfiguration(e.to_string()))?;
        }
        tape.truncate_to(ctx.chunk_base_len, ctx.mark);
        Ok(())
    })
}

pub(crate) fn extract_extended_gradient_bundle_from_simd(
    adj: &SimdAdjointResult,
    handles: &SimdTapeInputHandles,
) -> Result<CgXvaExtendedGradientBundle, CamAmcCubeError> {
    let grad = |v: TapeVar8| adj.reduce_lanes_to_f64(v.idx);
    let d_zero_rates: Vec<Vec<f64>> = handles
        .zero_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_fx_spots: Vec<f64> = handles.fx_spots.iter().map(|&v| grad(v)).collect();
    let mut d_ir_vols: Vec<f64> = Vec::with_capacity(handles.ir_vols.len());
    let mut d_ir_lgm_alphas: Vec<Vec<f64>> = Vec::with_capacity(handles.ir_lgm_alphas.len());
    for (c, alphas) in handles.ir_lgm_alphas.iter().enumerate() {
        if alphas.is_empty() {
            d_ir_vols.push(grad(handles.ir_vols[c]));
            d_ir_lgm_alphas.push(Vec::new());
        } else {
            let row: Vec<f64> = alphas.iter().map(|&v| grad(v)).collect();
            d_ir_vols.push(row.iter().sum());
            d_ir_lgm_alphas.push(row);
        }
    }
    let d_fx_vols: Vec<f64> = handles.fx_vols.iter().map(|&v| grad(v)).collect();
    let d_cpty_hazard_rates: Vec<f64> =
        handles.cpty_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_own_hazard_rates: Vec<f64> = handles.own_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_funding_borrow_spread = grad(handles.funding_borrow_spread);
    let d_funding_lend_spread = grad(handles.funding_lend_spread);
    let d_im_funding_spread = grad(handles.im_funding_spread);
    let d_inf_zero_rates: Vec<Vec<f64>> = handles
        .inf_zero_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_inf_vols: Vec<f64> = handles.inf_vols.iter().map(|&v| grad(v)).collect();
    let d_cr_hazard_rates: Vec<Vec<f64>> = handles
        .cr_hazard_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_cr_vols: Vec<f64> = handles.cr_vols.iter().map(|&v| grad(v)).collect();

    let all_finite = d_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_fx_spots.iter().all(|x| x.is_finite())
        && d_ir_vols.iter().all(|x| x.is_finite())
        && d_ir_lgm_alphas.iter().flatten().all(|x| x.is_finite())
        && d_fx_vols.iter().all(|x| x.is_finite())
        && d_cpty_hazard_rates.iter().all(|x| x.is_finite())
        && d_own_hazard_rates.iter().all(|x| x.is_finite())
        && d_funding_borrow_spread.is_finite()
        && d_funding_lend_spread.is_finite()
        && d_im_funding_spread.is_finite()
        && d_inf_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_inf_vols.iter().all(|x| x.is_finite())
        && d_cr_hazard_rates.iter().flatten().all(|x| x.is_finite())
        && d_cr_vols.iter().all(|x| x.is_finite());
    if !all_finite {
        return Err(CamAmcCubeError::NonFiniteValue(
            "non-finite AAD gradient in 8-lane SIMD CG XVA sensitivity sweep".into(),
        ));
    }

    Ok(CgXvaExtendedGradientBundle {
        base: CgXvaGradientBundle {
            d_zero_rates,
            d_fx_spots,
            d_ir_vols,
            d_fx_vols,
            d_cpty_hazard_rates,
            d_own_hazard_rates,
            d_funding_borrow_spread,
            d_funding_lend_spread,
            d_im_funding_spread,
        },
        d_ir_lgm_alphas,
        d_inf_zero_rates,
        d_inf_vols,
        d_cr_hazard_rates,
        d_cr_vols,
    })
}

pub(crate) struct SimdTapeCurves {
    pub(crate) curves: Vec<SimdZeroCurve>,
    pub(crate) inf_curves: Vec<SimdZeroCurve>,
    pub(crate) cr_hazards: Vec<SimdHazardCurve>,
    pub(crate) cpty_hazard: SimdHazardCurve,
    pub(crate) own_hazard: SimdHazardCurve,
}

impl SimdTapeCurves {
    pub(crate) fn build(
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        handles: &SimdTapeInputHandles,
    ) -> Self {
        Self {
            curves: market
                .zero_curves
                .iter()
                .zip(&handles.zero_rates)
                .map(|(spec, vars)| SimdZeroCurve {
                    times: spec.pillar_times.clone(),
                    zero_rates: vars.clone(),
                })
                .collect(),
            inf_curves: extensions
                .inflation_factors
                .iter()
                .zip(&handles.inf_zero_rates)
                .map(|(inf, vars)| SimdZeroCurve {
                    times: inf.zero_curve.pillar_times.clone(),
                    zero_rates: vars.clone(),
                })
                .collect(),
            cr_hazards: extensions
                .credit_factors
                .iter()
                .zip(&handles.cr_hazard_rates)
                .map(|(cr, vars)| SimdHazardCurve {
                    pillar_times: cr.hazard_curve.pillar_times.clone(),
                    hazard_rates: vars.clone(),
                })
                .collect(),
            cpty_hazard: SimdHazardCurve {
                pillar_times: market.cpty_hazard.pillar_times.clone(),
                hazard_rates: handles.cpty_hazard_rates.clone(),
            },
            own_hazard: SimdHazardCurve {
                pillar_times: market.own_hazard.pillar_times.clone(),
                hazard_rates: handles.own_hazard_rates.clone(),
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_simd_chunk_states(
    prop_8: Option<&SimdCrossAssetPropagator>,
    grid: &crate::cg_xva_sensi::CgSimulationGrid<f64>,
    step_offsets: &[usize],
    x0_8: &[TapeVar8],
    h0_sim: &[f64],
    half_h2_z0_sim: &[TapeVar8],
    df0_sim: &[TapeVar8],
    z0_idx: usize,
    base_path: usize,
    valid_lanes: usize,
    curr_8: &mut [TapeVar8],
    next_8: &mut [TapeVar8],
    z_8: &mut [TapeVar8],
    states_chunk: &mut [TapeVar8],
    num_chunk: &mut [TapeVar8],
) {
    let state_dim = x0_8.len();
    states_chunk[..state_dim].copy_from_slice(x0_8);
    num_chunk[0] = TapeVar8::one();
    if let Some(prop) = prop_8 {
        curr_8.copy_from_slice(x0_8);
        for (k, &rank) in grid.step_ranks.iter().enumerate() {
            let step_off = step_offsets[k];
            for (r, z_slot) in z_8.iter_mut().enumerate().take(rank) {
                let mut lanes = [0.0_f64; CG_XVA_SIMD_LANES];
                for (lane, lane_slot) in lanes.iter_mut().enumerate().take(valid_lanes) {
                    *lane_slot = grid.draws[(base_path + lane) * grid.total_dim + step_off + r];
                }
                *z_slot = TapeVar8::from_simd(F64x8::from_array(lanes));
            }
            prop.step(k).advance(curr_8, &z_8[..rank], next_8);
            states_chunk[(k + 1) * state_dim..(k + 2) * state_dim].copy_from_slice(next_8);
            num_chunk[k + 1] = eval_numeraire_simd(
                h0_sim[k + 1],
                half_h2_z0_sim[k + 1],
                df0_sim[k + 1],
                grid.times[k + 1],
                next_8[z0_idx],
            );
            curr_8.swap_with_slice(next_8);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_berm_physical_simd_step(
    pricing: &SimdPricingCtx<'_>,
    berm_policies: &[crate::cg_xva_sensi::FittedBermudanPolicy],
    sim_times: &[f64],
    states_chunk: &[TapeVar8],
    num_chunk: &[TapeVar8],
    sim_k: usize,
    base_path: usize,
    valid_lanes: usize,
    window: CashflowWindow,
    n0_m: TapeVar8,
    v: &mut TapeVar8,
    cf: &mut TapeVar8,
    mut cfd: Option<&mut TapeVar8>,
) {
    let t_m = window.end;
    if t_m <= time_tol(0.0) || berm_policies.is_empty() {
        return;
    }
    let state_dim = pricing.cam.state_dim();
    let st = &states_chunk[sim_k * state_dim..(sim_k + 1) * state_dim];
    let reset_state =
        |ccy, ts| lookup_ir_reset_state(sim_times, states_chunk, state_dim, pricing.cam, ccy, ts);
    for pol in berm_policies {
        if !matches!(pol.settlement, BermudanSettlement::Physical) {
            continue;
        }
        for j in 0..pol.ex_times.len() {
            if pol.ex_sim_indices[j] > sim_k {
                continue;
            }
            let mut cond_arr = [-1.0_f64; CG_XVA_SIMD_LANES];
            let mut any_lane = false;
            for (lane, cond_slot) in cond_arr.iter_mut().enumerate().take(valid_lanes) {
                if pol.tau_star[base_path + lane] == Some(j) {
                    *cond_slot = 1.0;
                    any_lane = true;
                }
            }
            if any_lane {
                let cond_mask = TapeVar8::from_array(cond_arr);
                let swap_j = pricing.eval_vanilla_swap(&pol.ex_swaps[j], t_m, st, reset_state);
                *v += cond_mask.select_ge_zero(swap_j, TapeVar8::zero());
                let cash = |period| {
                    let cf_j = pricing.eval_vanilla_swap_cashflows_in_interval(
                        &pol.ex_swaps[j],
                        period,
                        sim_times,
                        states_chunk,
                        num_chunk,
                        n0_m,
                    );
                    cond_mask.select_ge_zero(cf_j, TapeVar8::zero())
                };
                let period = window.after(pol.ex_times[j]);
                *cf += cash(period);
                if let Some(dst) = cfd.as_deref_mut() {
                    *dst += cash(period.on_date());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_berm_exercise_seeds_simd(
    pricing: &SimdPricingCtx<'_>,
    berm_policies: &[crate::cg_xva_sensi::FittedBermudanPolicy],
    omega_cva: &[Vec<f64>],
    omega_tot: &[Vec<f64>],
    omega_t0: &[Vec<f64>],
    n_paths: usize,
    base_path: usize,
    valid_lanes: usize,
    states_chunk: &[TapeVar8],
    num_chunk: &[TapeVar8],
    seeds_cva: &mut Vec<(TapeVar8, F64x8)>,
    seeds_tot: &mut Vec<(TapeVar8, F64x8)>,
    seeds_t0: &mut Vec<(TapeVar8, F64x8)>,
) {
    let state_dim = pricing.cam.state_dim();
    seeds_cva.clear();
    seeds_tot.clear();
    seeds_t0.clear();
    for (bi, pol) in berm_policies.iter().enumerate() {
        for j in 0..pol.ex_times.len() {
            let (mut wc_arr, mut wt_arr, mut w0_arr) = (
                [0.0_f64; CG_XVA_SIMD_LANES],
                [0.0_f64; CG_XVA_SIMD_LANES],
                [0.0_f64; CG_XVA_SIMD_LANES],
            );
            let (mut any_c, mut any_t, mut any_0) = (false, false, false);
            for lane in 0..valid_lanes {
                let idx = j * n_paths + base_path + lane;
                let (wc, wt, w0) = (omega_cva[bi][idx], omega_tot[bi][idx], omega_t0[bi][idx]);
                if wc != 0.0 {
                    wc_arr[lane] = wc;
                    any_c = true;
                }
                if wt != 0.0 {
                    wt_arr[lane] = wt;
                    any_t = true;
                }
                if w0 != 0.0 {
                    w0_arr[lane] = w0;
                    any_0 = true;
                }
            }
            if any_c || any_t || any_0 {
                let sk = pol.ex_sim_indices[j];
                let pv = pricing.eval_vanilla_swap(
                    &pol.ex_swaps[j],
                    pol.ex_times[j],
                    &states_chunk[sk * state_dim..(sk + 1) * state_dim],
                    |_, _| None,
                );
                let y_ex = pv / num_chunk[sk];
                if any_c {
                    seeds_cva.push((y_ex, F64x8::from_array(wc_arr)));
                }
                if any_t {
                    seeds_tot.push((y_ex, F64x8::from_array(wt_arr)));
                }
                if any_0 {
                    seeds_t0.push((y_ex, F64x8::from_array(w0_arr)));
                }
            }
        }
    }
}

pub(crate) struct SimdPass2Prefix {
    pub(crate) handles: SimdTapeInputHandles,
    pub(crate) tc: SimdTapeCurves,
    pub(crate) extra_vars: Vec<TapeVar8>,
    pub(crate) p_deltas: Vec<TapeVar8>,
    pub(crate) df_cache: SimdDiscountCache,
    pub(crate) zeta_cache: SimdZetaCache,
    pub(crate) precomp_8: TradeEvalPrecomp<TapeVar8>,
    pub(crate) x0_8: Vec<TapeVar8>,
    pub(crate) prop_8: Option<SimdCrossAssetPropagator>,
    pub(crate) df0_8: Vec<TapeVar8>,
    pub(crate) sc_8: Vec<TapeVar8>,
    pub(crate) sb_8: Vec<TapeVar8>,
    pub(crate) t0_8: TapeVar8,
    pub(crate) h0_sim: Vec<f64>,
    pub(crate) half_h2_z0_sim: Vec<TapeVar8>,
    pub(crate) df0_sim: Vec<TapeVar8>,
    pub(crate) step_offsets: Vec<usize>,
}

impl SimdPass2Prefix {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        cam: &CrossAssetModel<f64>,
        curves: &[ZeroCurve<f64>],
        layout: &VolParamLayout,
        grid: &crate::cg_xva_sensi::CgSimulationGrid<f64>,
        trades: &[CgXvaTradeSpec],
        berm_policies: &[crate::cg_xva_sensi::FittedBermudanPolicy],
        exposure_times: &[f64],
        extra_primals: &[f64],
        prop_jacs: &PropagatorVolJacobians,
        trade_jacs: &[crate::cg_xva_extensions::TradeVolJacEntry],
        pairs: Option<&crate::cg_xva_sensi::OffsetPairs>,
    ) -> Result<Self, CamAmcCubeError> {
        let handles = register_simd_tape_inputs(market, extensions);
        let tc = SimdTapeCurves::build(market, extensions, &handles);
        let extra_vars: Vec<TapeVar8> = extra_primals
            .iter()
            .map(|&v| SimdTapeScope::input_splat(v))
            .collect();
        let mut p_deltas = handles.flat_vol_deltas(layout);
        for (&ev, &v) in extra_vars.iter().zip(extra_primals) {
            p_deltas.push(ev - TapeVar8::from_f64(v));
        }
        let df_cache = SimdDiscountCache::build_from_parts(
            &tc.curves,
            &grid.times,
            berm_policies,
            trades,
            exposure_times,
        );
        let zeta_cache = SimdZetaCache::build(market, extensions, &handles, &df_cache.times)?;
        let pext = PrefixVolJacobiansExt {
            prop: PropagatorVolJacobians {
                n_vol: 0,
                d_drift: Vec::new(),
                d_l: Vec::new(),
            },
            trade_jacs: trade_jacs.to_vec(),
        };
        let precomp_8 = pext.build_simd_precomp(
            trades,
            |i, t| TapeVar8::one() / tc.inf_curves[i].discount_factor(t),
            |k, s, t| tc.cr_hazards[k].integrated_hazard(s, t),
            &p_deltas,
        );
        let mut x0_8 = vec![TapeVar8::zero(); cam.state_dim()];
        for (j, &s) in handles.fx_spots.iter().enumerate() {
            x0_8[cam.fx_state_idx(j)] = s.ln();
        }
        let prop_8 = grid.propagator.as_ref().map(|pf| {
            SimdCrossAssetPropagator::from_f64_propagator_with_params(
                pf,
                cam,
                curves,
                &grid.times,
                &tc.curves,
                &df_cache,
                &p_deltas,
                prop_jacs,
            )
        });
        let df0_8: Vec<_> = exposure_times
            .iter()
            .map(|&t| df_cache.get(&tc.curves, 0, t))
            .collect();
        let sc_8: Vec<_> = exposure_times
            .iter()
            .map(|&t| tc.cpty_hazard.survival_probability(t))
            .collect();
        let sb_8: Vec<_> = exposure_times
            .iter()
            .map(|&t| tc.own_hazard.survival_probability(t))
            .collect();
        let pricing = SimdPricingCtx {
            cam,
            curves: &tc.curves,
            df_cache: &df_cache,
            zeta_cache: &zeta_cache,
            precomp: &precomp_8,
        };
        let mut t0_8 = TapeVar8::zero();
        for (ti, tr) in trades.iter().enumerate() {
            if pairs.is_some_and(|p| !p.keep(ti)) {
                continue;
            }
            t0_8 += pricing.eval_trade(ti, tr, 0, 0.0, &x0_8, |idx, _| Some(x0_8[idx]));
        }
        let h0_sim: Vec<f64> = grid.times.iter().map(|&t| cam.ir[0].h(t)).collect();
        let half_h2_z0_sim: Vec<TapeVar8> = grid
            .times
            .iter()
            .zip(&h0_sim)
            .map(|(&t, &ht)| zeta_cache.get(0, t) * (0.5 * ht * ht))
            .collect();
        let df0_sim: Vec<_> = grid
            .times
            .iter()
            .map(|&t| df_cache.get(&tc.curves, 0, t))
            .collect();
        let mut step_offsets = Vec::with_capacity(grid.step_ranks.len());
        let mut running_off = 0usize;
        for &rank in &grid.step_ranks {
            step_offsets.push(running_off);
            running_off += rank;
        }
        Ok(Self {
            handles,
            tc,
            extra_vars,
            p_deltas,
            df_cache,
            zeta_cache,
            precomp_8,
            x0_8,
            prop_8,
            df0_8,
            sc_8,
            sb_8,
            t0_8,
            h0_sim,
            half_h2_z0_sim,
            df0_sim,
            step_offsets,
        })
    }

    pub(crate) fn pricing<'a>(&'a self, cam: &'a CrossAssetModel<f64>) -> SimdPricingCtx<'a> {
        SimdPricingCtx {
            cam,
            curves: &self.tc.curves,
            df_cache: &self.df_cache,
            zeta_cache: &self.zeta_cache,
            precomp: &self.precomp_8,
        }
    }
}

pub(crate) struct SimdChunkScratch {
    pub(crate) states: Vec<TapeVar8>,
    pub(crate) nums: Vec<TapeVar8>,
    curr: Vec<TapeVar8>,
    next: Vec<TapeVar8>,
    z: Vec<TapeVar8>,
}

impl SimdChunkScratch {
    pub(crate) fn new(n_sim: usize, state_dim: usize, max_rank: usize) -> Self {
        Self {
            states: vec![TapeVar8::zero(); n_sim * state_dim],
            nums: vec![TapeVar8::one(); n_sim],
            curr: vec![TapeVar8::zero(); state_dim],
            next: vec![TapeVar8::zero(); state_dim],
            z: vec![TapeVar8::zero(); max_rank],
        }
    }

    pub(crate) fn advance(
        &mut self,
        prefix: &SimdPass2Prefix,
        grid: &crate::cg_xva_sensi::CgSimulationGrid<f64>,
        z0_idx: usize,
        base_path: usize,
        valid_lanes: usize,
    ) {
        advance_simd_chunk_states(
            prefix.prop_8.as_ref(),
            grid,
            &prefix.step_offsets,
            &prefix.x0_8,
            &prefix.h0_sim,
            &prefix.half_h2_z0_sim,
            &prefix.df0_sim,
            z0_idx,
            base_path,
            valid_lanes,
            &mut self.curr,
            &mut self.next,
            &mut self.z,
            &mut self.states,
            &mut self.nums,
        );
    }
}

pub(crate) struct SimdPass2MetricWeights<'a> {
    pub(crate) alpha_v: &'a [f64],
    pub(crate) beta_n0: &'a [f64],
    pub(crate) cf_cot: Option<&'a [f64]>,
    pub(crate) cf_date_cot: &'a [f64],
    pub(crate) d_sc_path: &'a [f64],
    pub(crate) d_sb_path: &'a [f64],
    pub(crate) gamma_state: &'a [f64],
    pub(crate) d_df0: &'a [f64],
    pub(crate) d_sc0: &'a [f64],
    pub(crate) d_sb0: &'a [f64],
    pub(crate) alpha_t0: f64,
    pub(crate) d_borrow: f64,
    pub(crate) d_lend: f64,
    pub(crate) d_im: f64,
    pub(crate) d_fx_addon: &'a [f64],
}

pub(crate) struct SimdPass2CoreConfig<'a> {
    pub(crate) market: &'a CgXvaMarketInputs<f64>,
    pub(crate) extensions: &'a CgXvaMarketExtensions<f64>,
    pub(crate) cam: &'a CrossAssetModel<f64>,
    pub(crate) curves: &'a [ZeroCurve<f64>],
    pub(crate) layout: &'a VolParamLayout,
    pub(crate) grid: &'a crate::cg_xva_sensi::CgSimulationGrid<f64>,
    pub(crate) trades: &'a [CgXvaTradeSpec],
    pub(crate) berm_policies: &'a [crate::cg_xva_sensi::FittedBermudanPolicy],
    pub(crate) exposure_times: &'a [f64],
    pub(crate) n_paths: usize,
    pub(crate) prop_jacs: &'a PropagatorVolJacobians,
    pub(crate) trade_jacs: &'a [TradeVolJacEntry],
    pub(crate) omega_cva: &'a [Vec<f64>],
    pub(crate) omega_tot: &'a [Vec<f64>],
    pub(crate) omega_t0: &'a [Vec<f64>],
    pub(crate) corr_dim: usize,
    pub(crate) corr_pairs: &'a [(usize, usize)],
    pub(crate) corr_primals: &'a [f64],
    pub(crate) cpty_cr_idx: Option<usize>,
    pub(crate) own_cr_idx: Option<usize>,
    pub(crate) v_dom_c: &'a [LinearizedScalar],
    pub(crate) v_dom_b: &'a [LinearizedScalar],
    pub(crate) need_cf_date: bool,
}

pub(crate) struct SimdPass2CoreOutput {
    pub(crate) cva: CgXvaExtendedGradientBundle,
    pub(crate) tot: CgXvaExtendedGradientBundle,
    pub(crate) t0: CgXvaExtendedGradientBundle,
    pub(crate) d_corr_cva: Vec<Vec<f64>>,
    pub(crate) d_corr_tot: Vec<Vec<f64>>,
    pub(crate) d_corr_t0: Vec<Vec<f64>>,
    pub(crate) diagnostics: CgXvaSimdAadDiagnostics,
}

pub(crate) fn run_pass2_simd_core(
    cfg: &SimdPass2CoreConfig<'_>,
    w_cva: &SimdPass2MetricWeights<'_>,
    w_tot: &SimdPass2MetricWeights<'_>,
) -> Result<SimdPass2CoreOutput, CamAmcCubeError> {
    let guard = SimdTapeScope::guard();
    let res = SimdTapeScope::rollback_on_err(|| {
        let (grid, times, cam) = (cfg.grid, cfg.exposure_times, cfg.cam);
        let n_chunks = cfg.n_paths.div_ceil(CG_XVA_SIMD_LANES);
        let (n_sim, nt, state_dim, z0_idx) = (
            grid.times.len(),
            times.len(),
            cam.state_dim(),
            cam.ir_state_idx(0),
        );

        let pairs = crate::cg_xva_sensi::OffsetPairs::new(cfg.trades);
        let pfx = SimdPass2Prefix::build(
            cfg.market,
            cfg.extensions,
            cam,
            cfg.curves,
            cfg.layout,
            grid,
            cfg.trades,
            cfg.berm_policies,
            times,
            cfg.corr_primals,
            cfg.prop_jacs,
            cfg.trade_jacs,
            Some(&pairs),
        )?;
        let pricing = pfx.pricing(cam);
        let vc_8: Vec<TapeVar8> = cfg
            .v_dom_c
            .iter()
            .map(|l| l.to_tape_var8(&pfx.p_deltas))
            .collect();
        let vb_8: Vec<TapeVar8> = cfg
            .v_dom_b
            .iter()
            .map(|l| l.to_tape_var8(&pfx.p_deltas))
            .collect();
        let cr_h = |o: Option<usize>| -> Vec<f64> {
            o.map_or_else(Vec::new, |k| {
                times.iter().map(|&t| cam.cr[k].h(t)).collect()
            })
        };
        let (hc_c, hc_b) = (cr_h(cfg.cpty_cr_idx), cr_h(cfg.own_cr_idx));

        // 2. Prefix checkpoint mark and three SimdAdjointAccumulator buffers.
        SimdTapeScope::set_mark();
        let prefix_tape_ops = SimdTapeScope::with_active(|tape| tape.mark());
        let mut peak_tape_ops = prefix_tape_ops;

        let [mut acc_cva, mut acc_tot, mut acc_t0] = [0; 3].map(|_| SimdAdjointAccumulator::new());
        SimdTapeScope::with_active(|tape| {
            acc_cva.reset_for_mark(tape);
            acc_tot.reset_for_mark(tape);
            acc_t0.reset_for_mark(tape);
        });

        // 3. Stream paths in 8-path SIMD chunks with rewind_to_mark() after each chunk.
        let mut scratch = SimdChunkScratch::new(n_sim, state_dim, grid.max_rank);
        let [mut v_chunk, mut cf_chunk] = [0; 2].map(|_| vec![TapeVar8::zero(); nt]);
        let mut n0_chunk = vec![TapeVar8::one(); nt];
        let mut cfd_chunk = vec![TapeVar8::zero(); if cfg.need_cf_date { nt } else { 0 }];
        let mut sc_chunk = vec![TapeVar8::one(); if cfg.cpty_cr_idx.is_some() { nt } else { 0 }];
        let mut sb_chunk = vec![TapeVar8::one(); if cfg.own_cr_idx.is_some() { nt } else { 0 }];
        let [mut seeds_cva, mut seeds_tot, mut seeds_t0] = [0; 3].map(|_| Vec::new());

        for b in 0..n_chunks {
            let base_path = b * CG_XVA_SIMD_LANES;
            let valid_lanes = (cfg.n_paths - base_path).min(CG_XVA_SIMD_LANES);
            let mut active_seed_arr = [0.0_f64; CG_XVA_SIMD_LANES];
            active_seed_arr[..valid_lanes].fill(1.0);
            let active_seed = F64x8::from_array(active_seed_arr);

            scratch.advance(&pfx, grid, z0_idx, base_path, valid_lanes);
            let (states_chunk, num_chunk) = (&scratch.states, &scratch.nums);
            let state_at =
                |idx, ts| lookup_state_at_time(&grid.times, states_chunk, state_dim, idx, ts);
            let mut prev_t_chunk = 0.0_f64;
            for (m, (&t_m, &sim_k)) in times.iter().zip(&grid.exp_to_sim).enumerate() {
                let dt = t_m - prev_t_chunk;
                let n0_m = num_chunk[sim_k];
                n0_chunk[m] = n0_m;
                let st = &states_chunk[sim_k * state_dim..(sim_k + 1) * state_dim];
                if let Some(k) = cfg.cpty_cr_idx {
                    let (zi, yi) = cam.cr_state_indices(k);
                    sc_chunk[m] = pfx.sc_8[m] * (st[zi] * (-hc_c[m]) + st[yi] - vc_8[m]).exp();
                }
                if let Some(k) = cfg.own_cr_idx {
                    let (zi, yi) = cam.cr_state_indices(k);
                    sb_chunk[m] = pfx.sb_8[m] * (st[zi] * (-hc_b[m]) + st[yi] - vb_8[m]).exp();
                }
                let window = CashflowWindow::new(prev_t_chunk, t_m);
                let (mut v, mut cf, mut cfd) =
                    (TapeVar8::zero(), TapeVar8::zero(), TapeVar8::zero());
                for (ti, tr) in cfg.trades.iter().enumerate() {
                    if !pairs.keep(ti) {
                        continue;
                    }
                    v += pricing.eval_trade(ti, tr, m + 1, t_m, st, state_at);
                    let cf_at = |period| {
                        pricing.eval_trade_cashflows_in_interval(
                            ti,
                            tr,
                            period,
                            &grid.times,
                            states_chunk,
                            num_chunk,
                            n0_m,
                        )
                    };
                    if dt > 0.0 {
                        cf += cf_at(window);
                    }
                    if cfg.need_cf_date {
                        cfd += cf_at(window.on_date());
                    }
                }
                eval_berm_physical_simd_step(
                    &pricing,
                    cfg.berm_policies,
                    &grid.times,
                    states_chunk,
                    num_chunk,
                    sim_k,
                    base_path,
                    valid_lanes,
                    window,
                    n0_m,
                    &mut v,
                    &mut cf,
                    cfg.need_cf_date.then_some(&mut cfd),
                );
                v_chunk[m] = v;
                cf_chunk[m] = cf;
                if cfg.need_cf_date {
                    cfd_chunk[m] = cfd;
                }
                prev_t_chunk = t_m;
            }

            collect_berm_exercise_seeds_simd(
                &pricing,
                cfg.berm_policies,
                cfg.omega_cva,
                cfg.omega_tot,
                cfg.omega_t0,
                cfg.n_paths,
                base_path,
                valid_lanes,
                states_chunk,
                num_chunk,
                &mut seeds_cva,
                &mut seeds_tot,
                &mut seeds_t0,
            );

            let chunk_base_len = SimdTapeScope::with_active(|tape| tape.len());
            peak_tape_ops = peak_tape_ops.max(chunk_base_len);
            let sweep_ctx = ChunkSweepCtx {
                chunk_base_len,
                mark: prefix_tape_ops,
                base_path,
                valid_lanes,
                n_paths: cfg.n_paths,
                active_seed,
            };
            let xc = [
                (&cfd_chunk[..], w_cva.cf_date_cot),
                (&sc_chunk[..], w_cva.d_sc_path),
                (&sb_chunk[..], w_cva.d_sb_path),
            ];
            let xt = [
                (&cfd_chunk[..], w_tot.cf_date_cot),
                (&sc_chunk[..], w_tot.d_sc_path),
                (&sb_chunk[..], w_tot.d_sb_path),
            ];
            let mut prop = |acc, ab, cf, ex, g, bm| {
                propagate_chunk_metric(
                    acc,
                    &sweep_ctx,
                    &mut peak_tape_ops,
                    &v_chunk,
                    &cf_chunk,
                    &n0_chunk,
                    states_chunk,
                    &grid.exp_to_sim,
                    state_dim,
                    ab,
                    cf,
                    ex,
                    g,
                    bm,
                )
            };
            prop(
                &mut acc_cva,
                Some((w_cva.alpha_v, w_cva.beta_n0)),
                w_cva.cf_cot,
                &xc,
                (!w_cva.gamma_state.is_empty()).then_some(w_cva.gamma_state),
                &seeds_cva,
            )?;
            prop(
                &mut acc_tot,
                Some((w_tot.alpha_v, w_tot.beta_n0)),
                w_tot.cf_cot,
                &xt,
                (!w_tot.gamma_state.is_empty()).then_some(w_tot.gamma_state),
                &seeds_tot,
            )?;
            if !seeds_t0.is_empty() {
                prop(&mut acc_t0, None, None, &[], None, &seeds_t0)?;
            }
            SimdTapeScope::rewind_to_mark();
        }

        // 4. Add scalar prefix-level cotangents in lane 0, sweep mark-to-start, and reduce lanes.
        let lane0_seed = |w: f64| F64x8::from_array([w, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        SimdTapeScope::with_active(|tape| -> Result<(), CamAmcCubeError> {
            let seed_prefix = |acc: &mut SimdAdjointAccumulator, var: TapeVar8, w: f64| {
                if w != 0.0 && var.idx != CONST_IDX {
                    acc.try_propagate_to_mark_with_seed(tape, var, lane0_seed(w))
                        .map_err(|e| CamAmcCubeError::InvalidConfiguration(e.to_string()))?;
                }
                Ok::<(), CamAmcCubeError>(())
            };
            for m in 0..nt {
                if let Some(&w) = w_cva.d_df0.get(m) {
                    seed_prefix(&mut acc_cva, pfx.df0_8[m], w)?;
                }
                seed_prefix(&mut acc_cva, pfx.sc_8[m], w_cva.d_sc0[m])?;
                seed_prefix(&mut acc_cva, pfx.sb_8[m], w_cva.d_sb0[m])?;
                if let Some(&w) = w_tot.d_df0.get(m) {
                    seed_prefix(&mut acc_tot, pfx.df0_8[m], w)?;
                }
                seed_prefix(&mut acc_tot, pfx.sc_8[m], w_tot.d_sc0[m])?;
                seed_prefix(&mut acc_tot, pfx.sb_8[m], w_tot.d_sb0[m])?;
            }
            for (v, w) in [
                (pfx.t0_8, w_tot.alpha_t0),
                (pfx.handles.funding_borrow_spread, w_tot.d_borrow),
                (pfx.handles.funding_lend_spread, w_tot.d_lend),
                (pfx.handles.im_funding_spread, w_tot.d_im),
            ] {
                seed_prefix(&mut acc_tot, v, w)?;
            }
            for (f, &w) in w_tot.d_fx_addon.iter().enumerate() {
                seed_prefix(&mut acc_tot, pfx.handles.fx_spots[f], w)?;
            }
            seed_prefix(&mut acc_cva, pfx.t0_8, w_cva.alpha_t0)?;
            seed_prefix(&mut acc_t0, pfx.t0_8, 1.0)?;

            acc_cva.propagate_mark_to_start(tape);
            acc_tot.propagate_mark_to_start(tape);
            acc_t0.propagate_mark_to_start(tape);
            Ok(())
        })?;

        let extract_corr = |adj: &SimdAdjointResult| -> Result<Vec<Vec<f64>>, CamAmcCubeError> {
            if cfg.corr_pairs.is_empty() {
                return Ok(Vec::new());
            }
            let mut dc = vec![vec![0.0; cfg.corr_dim]; cfg.corr_dim];
            for (&(i, j), &var) in cfg.corr_pairs.iter().zip(&pfx.extra_vars) {
                let g = adj.reduce_lanes_to_f64(var.idx);
                if !g.is_finite() {
                    return Err(CamAmcCubeError::NonFiniteValue(
                        "non-finite corr adjoint".into(),
                    ));
                }
                (dc[i][j], dc[j][i]) = (g, g);
            }
            Ok(dc)
        };
        let (res_cva, res_tot, res_t0) = (
            acc_cva.into_result(),
            acc_tot.into_result(),
            acc_t0.into_result(),
        );
        Ok(SimdPass2CoreOutput {
            cva: extract_extended_gradient_bundle_from_simd(&res_cva, &pfx.handles)?,
            tot: extract_extended_gradient_bundle_from_simd(&res_tot, &pfx.handles)?,
            t0: extract_extended_gradient_bundle_from_simd(&res_t0, &pfx.handles)?,
            d_corr_cva: extract_corr(&res_cva)?,
            d_corr_tot: extract_corr(&res_tot)?,
            d_corr_t0: extract_corr(&res_t0)?,
            diagnostics: CgXvaSimdAadDiagnostics {
                simd_lanes: CG_XVA_SIMD_LANES,
                n_simd_chunks: n_chunks,
                prefix_tape_ops,
                peak_tape_ops,
            },
        })
    });
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
    res
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Computes exact `cva`, `total_xva`, and `t0_mtm` sensitivities via the 8-lane
/// portable-SIMD prefix-checkpointed reverse-mode AAD engine (`ArenaTape<F64x8>`).
pub fn try_compute_cg_xva_simd_aad_greeks(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
    try_compute_cg_xva_simd_aad_greeks_with_ift(config, market, trades, exposure_times, None)
}

/// Computes 8-lane portable-SIMD prefix-checkpointed CG-XVA sensitivities with explicit
/// IR/FX volatility vegas, configurable [`MvaDimMode`] (including pathwise conditional
/// regression-DIM), and optional [`ql_ad::IftSystemSensitivity`] par-quote pullback.
pub fn try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    dim_mode: MvaDimMode,
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
    let cfg = config.clone().with_dim_mode(dim_mode);
    try_compute_cg_xva_simd_aad_greeks_with_ift(&cfg, market, trades, exposure_times, pullback)
}

/// Computes 8-lane portable-SIMD prefix-checkpointed CG-XVA sensitivities with optional
/// [`ql_ad::IftSystemSensitivity`] par-quote pullback.
///
/// Wraps execution in [`SimdTapeScope::rollback_on_err`] and isolates Pass 2 inside a
/// scoped [`ql_ad::SimdTapeGuard`], guaranteeing zero leaked SIMD tape ops on both
/// success and error paths.
pub fn try_compute_cg_xva_simd_aad_greeks_with_ift(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaSimdAadSensitivityReport, CamAmcCubeError> {
    let ext_report = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        config,
        market,
        &CgXvaMarketExtensions::default(),
        trades,
        exposure_times,
        pullback,
    )?;
    Ok(CgXvaSimdAadSensitivityReport {
        valuation: ext_report.valuation,
        cva_gradients: ext_report.cva_gradients.base,
        total_xva_gradients: ext_report.total_xva_gradients.base,
        t0_mtm_gradients: ext_report.t0_mtm_gradients.base,
        par_quote_sensitivities: ext_report.par_quote_sensitivities,
        diagnostics: ext_report.diagnostics,
    })
}

/// Computes 8-lane portable-SIMD prefix-checkpointed CG-XVA sensitivities with optional
/// [`CgXvaMarketExtensions`] (piecewise LGM1F IR grids, `InfDk` inflation, `CrLgm1f` credit),
/// [`ql_ad::IftSystemSensitivity`] par-quote pullback, and
/// [`ql_models::LgmSwaptionVegaParConverter`] par swaption vegas.
///
/// Wraps execution in [`SimdTapeScope::rollback_on_err`] and isolates Pass 2 inside a
/// scoped [`ql_ad::SimdTapeGuard`], guaranteeing zero leaked SIMD tape ops on both
/// success and error paths.
pub fn try_compute_cg_xva_simd_aad_greeks_with_extensions(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    pullback: Option<CgXvaParPullback<'_>>,
) -> Result<CgXvaExtendedSimdAadReport, CamAmcCubeError> {
    SimdTapeScope::rollback_on_err(|| {
        let pass1 =
            run_cg_xva_pass1_ext(config, market, extensions, trades, exposure_times, pullback)?;
        let prefix_jacs = compute_prefix_vol_jacobians_ext(
            market,
            extensions,
            &pass1.layout,
            &pass1.cam_f64,
            trades,
            &pass1.grid.times,
            exposure_times,
        )?;
        let pass2 = run_pass2_simd_core(
            &SimdPass2CoreConfig {
                market,
                extensions,
                cam: &pass1.cam_f64,
                curves: &pass1.curves_f64,
                layout: &pass1.layout,
                grid: &pass1.grid,
                trades,
                berm_policies: &pass1.berm_policies,
                exposure_times,
                n_paths: config.n_paths,
                prop_jacs: &prefix_jacs.prop,
                trade_jacs: &prefix_jacs.trade_jacs,
                omega_cva: &pass1.omega_cva,
                omega_tot: &pass1.omega_tot,
                omega_t0: &pass1.omega_t0,
                corr_dim: 0,
                corr_pairs: &[],
                corr_primals: &[],
                cpty_cr_idx: None,
                own_cr_idx: None,
                v_dom_c: &[],
                v_dom_b: &[],
                need_cf_date: false,
            },
            &SimdPass2MetricWeights {
                alpha_v: &pass1.alpha_cva,
                beta_n0: &pass1.beta_cva,
                cf_cot: None,
                cf_date_cot: &[],
                d_sc_path: &[],
                d_sb_path: &[],
                gamma_state: &[],
                d_df0: &[],
                d_sc0: &pass1.d_sc_cva,
                d_sb0: &pass1.d_sb_cva,
                alpha_t0: 0.0,
                d_borrow: 0.0,
                d_lend: 0.0,
                d_im: 0.0,
                d_fx_addon: &[],
            },
            &SimdPass2MetricWeights {
                alpha_v: &pass1.alpha_tot,
                beta_n0: &pass1.beta_tot,
                cf_cot: Some(&pass1.cf_tot),
                cf_date_cot: &[],
                d_sc_path: &[],
                d_sb_path: &[],
                gamma_state: &pass1.gamma_state_tot,
                d_df0: &pass1.d_df0_tot,
                d_sc0: &pass1.d_sc_tot,
                d_sb0: &pass1.d_sb_tot,
                alpha_t0: 0.0,
                d_borrow: pass1.d_borrow_tot,
                d_lend: pass1.d_lend_tot,
                d_im: pass1.d_im_tot,
                d_fx_addon: &[],
            },
        )?;

        let mut report = CgXvaExtendedSimdAadReport {
            valuation: pass1.valuation,
            cva_gradients: pass2.cva,
            total_xva_gradients: pass2.tot,
            t0_mtm_gradients: pass2.t0,
            par_quote_sensitivities: None,
            par_swaption_vegas: None,
            diagnostics: pass2.diagnostics,
        };
        report.attach_pullbacks(market, extensions, pullback)?;
        Ok(report)
    })
}
